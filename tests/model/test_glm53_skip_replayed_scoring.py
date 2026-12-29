# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ARCTIC_GLM53_SKIP_REPLAYED_SCORING: queries the replay covers are not scored and select the same."""

import tempfile
import types
import warnings
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.glm53 import context_parallel as cp
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import set_seed

HEADS, DIM, KPOOL, SELECT_K = 2, 32, 4, 4  # Triton's FP8 dot needs DIM >= 32

require_flashinfer = pytest.mark.skipif(
    cp.fp8_indexer._flashinfer_top_k is None, reason="needs FlashInfer: without it the switch scores no subset"
)


class _OnCuda(torch.Tensor):
    """A CPU tensor that reports CUDA, so ``_select_sparse_indices`` takes the fused path."""

    is_cuda = True


def _relu_scores(q, k, k_scales, w, ks, ke, width):
    """The fused scorer's contract in torch: one query at a time, because a CPU matmul may round a query differently
    with the number of queries and threads, and the subset check compares bits."""
    keys = k[:width].float()
    products = torch.cat([torch.einsum("hmd,nd->mhn", query, keys) for query in q.float().split(1, dim=1)])
    scores = (products.relu() * w[..., None]).sum(1)
    columns = torch.arange(width)
    return (scores * k_scales[:width]).masked_fill((columns < ks[:, None]) | (columns >= ke[:, None]), float("-inf"))


def _small_ties_topk(scores, k, *, sorted, deterministic, tie_break):
    """FlashInfer's contract in torch, as ``topk_indices`` calls it: ties go to the smaller column."""
    assert deterministic and tie_break == "small"
    values, columns = scores.sort(dim=-1, descending=True, stable=True)
    return values[:, :k], columns[:, :k]


def _stub_flashinfer(patcher):
    patcher.setattr(cp.fp8_indexer, "_flashinfer_top_k", _small_ties_topk)
    patcher.setattr(cp.fp8_indexer, "TopKTieBreak", types.SimpleNamespace(SMALL="small"), raising=False)


def _indexer(tail=True, device="cpu"):
    modeling = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    config = types.SimpleNamespace(
        hidden_size=32,
        index_n_heads=HEADS,
        index_head_dim=DIM,
        qk_rope_head_dim=0,
        index_topk=SELECT_K * KPOOL,
        q_lora_rank=8,
        index_kpool=KPOOL,
        index_kpool_always_select_tail=tail,
    )
    set_seed(3)
    indexer = modeling.Glm5NextTextIndexer(config, layer_idx=0)
    with torch.no_grad():
        for parameter in indexer.parameters():
            parameter.normal_(std=0.5)
    return indexer.to(device, torch.bfloat16)


def _captured(length, seed=5):
    """A sampler selection for every query of a row: random distinct visible pools, -1 unused."""
    generator = torch.Generator().manual_seed(seed)
    replay = torch.full((length, SELECT_K), -1, dtype=torch.int32)
    for t in range(length):
        pools = torch.randperm((t + 1) // KPOOL, generator=generator)[:SELECT_K]
        replay[t, : len(pools)] = pools.to(torch.int32)
    return replay


def _run(
    monkeypatch, replay, *, switch, tail=True, fp8=False, chunk=None, boundaries=None, device="cpu", tied=False,
    flashinfer=True,
):  # fmt: skip
    """The selected indices and, for each scorer call, its queries, weights and visible pool counts."""
    length = replay.shape[0]
    indexer = _indexer(tail, device)
    set_seed(7)
    hidden = torch.randn(1, length, 32, dtype=torch.bfloat16)
    if tied:  # equal pool keys
        hidden = hidden[:, :KPOOL].repeat(1, length // KPOOL + 1, 1)[:, :length]
    hidden = hidden.to(device)
    residual = torch.randn(1, length, 8, dtype=torch.bfloat16).to(device)
    mask = torch.ones(1, length, dtype=torch.bool, device=device)
    boundaries = torch.tensor(boundaries or [0, length], dtype=torch.int32, device=device)
    scored, score = [], _relu_scores if device == "cpu" else cp.fp8_indexer.weighted_relu_scores

    def recorded(q, k, k_scales, w, ks, ke, width):
        scored.append([x.as_subclass(torch.Tensor).float() for x in (q.permute(1, 0, 2), w, ke)])
        return score(q, k, k_scales, w, ks, ke, width)

    if switch is None:
        monkeypatch.delenv(cp.SKIP_REPLAYED_SCORING_ENV, raising=False)
    else:
        monkeypatch.setenv(cp.SKIP_REPLAYED_SCORING_ENV, switch)
    if not flashinfer:
        monkeypatch.setattr(cp.fp8_indexer, "_flashinfer_top_k", None)
    elif device == "cpu":
        _stub_flashinfer(monkeypatch)
    budget = cp._SCORE_BUDGET_BYTES if chunk is None else 4 * (length // KPOOL) * chunk
    with (
        patch.object(cp.fp8_indexer, "weighted_relu_scores", recorded),
        patch.object(cp, "_SCORE_BUDGET_BYTES", budget),
    ):
        indices = cp._select_sparse_indices(
            indexer,
            hidden if device != "cpu" else hidden.as_subclass(_OnCuda),
            residual,
            mask,
            boundaries,
            cp_group=None,
            cp_rank=0,
            replay=replay.to(device),
            fp8=fp8,
        )
    return indices.as_subclass(torch.Tensor), scored


def _check_switch(monkeypatch, replay, expected_scored, **options):
    """Equal indices with the switch on and off, and scorer calls for exactly the expected query positions."""
    off, off_scored = _run(monkeypatch, replay, switch=None, **options)
    on, on_scored = _run(monkeypatch, replay, switch="1", **options)
    assert torch.equal(on, off) and on.dtype == off.dtype
    every = [torch.cat(parts) for parts in zip(*off_scored, strict=True)]
    assert len(every[0]) == replay.shape[0]  # off: every query is scored
    assert [len(call[0]) for call in on_scored] == [len(positions) for positions in expected_scored]
    for call, positions in zip(on_scored, expected_scored, strict=True):
        for seen, whole in zip(call, every, strict=True):
            assert torch.equal(seen, whole[positions])


def _without(replay, positions):
    replay = replay.clone()
    replay[positions] = -1
    return replay


def _cases():
    """name: (replay, rows per chunk, row boundaries, query positions of each scorer call with the switch on)."""
    full = _captured(40)
    none = torch.full_like(full, -1)
    partly = full.clone()
    partly[8:, 0] = 9  # visible to the last query only
    partly[8:, 1] = 1000  # beyond the row's pools
    partly[8:, 2] = torch.arange(8, 40) % 2  # still usable
    unusable = full.clone()
    unusable[20] = torch.tensor([6, 9, 1000, -2])  # query 20 sees pools 0 to 4
    late = torch.full_like(full, -1)
    late[:, 3] = 0  # usable only where the chunk is at least four pools wide
    blind = full.clone()
    blind[: KPOOL - 1] = torch.tensor([0, 5, -1, -2])  # nothing is visible to these queries
    rows = torch.cat([_captured(2), _captured(9), _captured(5), _captured(23), _captured(1)])
    chunks = [list(range(start, start + 8)) for start in range(0, 40, 8)]
    one = none.clone()
    one[20] = full[20]
    return {
        "all": (full, None, None, []),
        "all-chunks": (full, 8, None, []),
        "none": (none, 8, None, chunks),
        "one": (_without(full, [17]), None, None, [[17]]),
        "one-per-chunk": (_without(full, [17, 25]), 8, None, [[17], [25]]),
        "first": (_without(full, [8, 16, 24, 32]), 8, None, [[8], [16], [24], [32]]),
        "last": (_without(full, [7, 15, 23, 31, 39]), 8, None, [[7], [15], [23], [31], [39]]),
        "last-one-chunk": (_without(full, [39]), None, None, [[39]]),
        "scattered": (_without(full, [4, 9, 12, 14, 22, 31, 38]), 8, None, [[4], [9, 12, 14], [22], [31], [38]]),
        "scattered-one-chunk": (_without(full, [5, 6, 19, 30, 39]), None, None, [[5, 6, 19, 30, 39]]),
        "half": (_without(full, [8, 10, 13, 15]), 8, None, [[8, 10, 13, 15]]),
        "over-half": (_without(full, [8, 10, 12, 13, 15]), 8, None, [chunks[1]]),
        "all-but-one": (one, 8, None, chunks),
        "all-but-one-one-chunk": (one, None, None, [list(range(40))]),
        "partly-visible": (partly, 8, None, []),
        "unusable-query": (unusable, 8, None, [[20]]),
        "beyond-chunk-width": (late, 8, None, [chunks[0]]),
        "no-visible-pool": (blind, 8, None, []),
        "no-visible-pool-only": (none, 3, None, [list(range(s, min(s + 3, 40))) for s in range(3, 40, 3)]),
        "short-rows": (rows, None, [0, 2, 11, 16, 39, 40], []),
        "row-ends": (_without(rows, [1, 10, 15, 38, 39]), None, [0, 2, 11, 16, 39, 40], [[10], [15], [38]]),
    }


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("case", list(_cases()))
def test_indices_are_unchanged_and_covered_queries_are_not_scored(case, tail, fp8, monkeypatch):
    replay, chunk, boundaries, expected_scored = _cases()[case]
    _check_switch(monkeypatch, replay, expected_scored, tail=tail, fp8=fp8, chunk=chunk, boundaries=boundaries)


@pytest.mark.parametrize("fp8", [False, True])
def test_tied_scores_select_the_same(fp8, monkeypatch):
    replay = _without(_captured(40), [9, 30, 39])
    _check_switch(monkeypatch, replay, [[9, 30, 39]], fp8=fp8, tied=True)


def test_without_flashinfer_a_chunk_with_an_uncovered_query_is_scored_whole(monkeypatch):
    replay = _without(_captured(40), [17])
    _check_switch(monkeypatch, replay, [list(range(16, 24))], chunk=8, flashinfer=False)


@pytest.mark.parametrize("columns", [2, 3])
def test_a_replay_narrower_than_the_top_k_is_accepted(columns, monkeypatch):
    # The first of two ranks holds eight queries of a 16-token row: four pools, of which its queries see at most two.
    monkeypatch.setattr(cp, "_gather_sequence_no_grad", lambda local, group: torch.cat((local, local), dim=1))
    replay = _captured(8)[:, :columns]
    _check_switch(monkeypatch, replay, [], boundaries=[0, 16])
    _check_switch(monkeypatch, _without(replay, [7]), [[7]], boundaries=[0, 16])


@pytest.mark.parametrize("switch", ["", "0", "true"])
def test_other_values_leave_it_off(switch, monkeypatch):
    scored = _run(monkeypatch, _captured(40), switch=switch, chunk=8)[1]
    assert [len(call[0]) for call in scored] == [8] * 5


def test_the_switch_adds_no_host_read(monkeypatch):
    reads = []

    def counted(name):
        original = getattr(torch.Tensor, name)

        def read(self, *args):
            reads.append(name)
            return original(self, *args)

        return read

    def count(switch, replay):
        reads.clear()
        with monkeypatch.context() as patched:
            for name in ("__int__", "__bool__", "tolist", "item"):
                patched.setattr(torch.Tensor, name, counted(name))
            _run(patched, replay, switch=switch, chunk=8)
        return len(reads)

    full = _captured(40)
    for replay in (full, _without(full, [17, 25, 39]), torch.full_like(full, -1)):
        assert count("1", replay) == count(None, replay) > 0


def _sparse_layer(fp8, cp_size=1, cp_group=None):
    configuration = pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")
    modeling = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    config = configuration.Glm5NextTextConfig(
        vocab_size=64,
        pad_token_id=0,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=8,
        q_lora_rank=8,
        qk_rope_head_dim=0,
        qk_nope_head_dim=4,
        v_head_dim=4,
        layer_types=["indexed_attention"],
        indexer_types=["full"],
        mlp_layer_types=["dense"],
        index_topk=SELECT_K * KPOOL,
        index_head_dim=DIM,
        index_n_heads=HEADS,
        index_kpool=KPOOL,
        index_kpool_always_select_tail=True,
    )
    set_seed(11)
    model = types.SimpleNamespace(config=types.SimpleNamespace(fp8_indexer=fp8, model_type="test"))
    backbone = modeling.Glm5NextTextModel(config).to(torch.bfloat16).train()
    with patch.object(cp, "get_language_model", lambda _: backbone):
        cp.apply_context_parallelism(model, cp_size, cp_group)
    return backbone.layers[0].self_attn


_select = cp._select_sparse_indices


def _fused_select(indexer, hidden_states, *args, **kwargs):
    """``_select_sparse_indices`` on its fused path, on the CPU."""
    return _select(indexer, hidden_states.as_subclass(_OnCuda), *args, **kwargs).as_subclass(torch.Tensor)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("uncovered", [[], [11, 39]])
def test_layer_output_and_gradients_are_bit_identical(uncovered, fp8, monkeypatch):
    attention = _sparse_layer(fp8)
    hidden = torch.randn(1, 40, 32, dtype=torch.bfloat16)
    scored = []

    def counted(q, *args):
        scored.append(q.shape[1])
        return _relu_scores(q, *args)

    def run(switch, pools):
        monkeypatch.setenv(cp.SKIP_REPLAYED_SCORING_ENV, switch)
        scored.clear()
        attention.zero_grad(set_to_none=True)
        leaf = hidden.clone().requires_grad_()
        output = attention(leaf, None, indexer_pools=pools)[0]
        output.float().square().mean().backward()
        gradients = {name: p.grad.clone() for name, p in attention.named_parameters() if p.grad is not None}
        return output.detach(), {"input": leaf.grad, **gradients}, list(scored)

    replay = _without(_captured(40), uncovered)
    with (
        patch.object(cp, "_select_sparse_indices", _fused_select),
        patch.object(cp.fp8_indexer, "weighted_relu_scores", counted),
        monkeypatch.context() as patched,
    ):
        _stub_flashinfer(patched)
        off, off_gradients, off_scored = run("0", replay[None] + 1)
        on, on_gradients, on_scored = run("1", replay[None] + 1)
        own, _, _ = run("0", None)
    assert off_scored == [40] and on_scored == ([len(uncovered)] if uncovered else [])
    assert torch.equal(on, off)
    assert not torch.equal(off, own)  # the replay chose other pools than the layer does
    assert on_gradients.keys() == off_gradients.keys()
    assert not any(name.startswith("indexer.") for name in on_gradients)
    assert len(on_gradients) > 1 and off_gradients["input"].abs().sum() > 0
    for name, gradient in on_gradients.items():
        assert torch.equal(gradient, off_gradients[name]), name


@pytest.mark.parametrize("fp8", [False, True])
def test_a_checkpoint_recompute_selects_the_same(fp8, monkeypatch):
    attention = _sparse_layer(fp8)
    hidden = torch.randn(1, 40, 32, dtype=torch.bfloat16)
    pools = _without(_captured(40), [11, 39])[None] + 1
    selected, scored = [], []

    def recorded(*args, **kwargs):
        selected.append(_fused_select(*args, **kwargs))
        return selected[-1]

    def counted(q, *args):
        scored.append(q.shape[1])
        return _relu_scores(q, *args)

    _stub_flashinfer(monkeypatch)
    monkeypatch.setattr(cp, "_select_sparse_indices", recorded)
    monkeypatch.setattr(cp.fp8_indexer, "weighted_relu_scores", counted)

    def run(switch):
        monkeypatch.setenv(cp.SKIP_REPLAYED_SCORING_ENV, switch)
        selected.clear(), scored.clear()
        leaf = hidden.clone().requires_grad_()
        output = checkpoint(lambda x: attention(x, None, indexer_pools=pools)[0], leaf, use_reentrant=False)
        assert len(selected) == 1
        output.float().square().mean().backward()
        first, recomputed = selected
        assert torch.equal(first, recomputed)
        return first, leaf.grad, list(scored)

    off, off_gradient, off_scored = run("0")
    on, on_gradient, on_scored = run("1")
    assert (off_scored, on_scored) == ([40, 40], [2, 2])
    assert torch.equal(on, off) and torch.equal(on_gradient, off_gradient)


_COLLECTIVES = (
    "all_gather", "all_gather_into_tensor", "all_reduce", "all_to_all", "all_to_all_single", "barrier", "broadcast",
    "reduce_scatter", "reduce_scatter_tensor",
)  # fmt: skip


def _two_rank_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    calls, scored = [], []

    def record(name):
        original = getattr(dist, name)

        def collective(*args, **kwargs):
            shapes = [tuple(x.shape) for x in args if torch.is_tensor(x)]
            calls.append((name, shapes))
            return original(*args, **kwargs)

        return collective

    def counted(q, *args):
        scored.append(q.shape[1])
        return _relu_scores(q, *args)

    with pytest.MonkeyPatch.context() as patched:
        for name in _COLLECTIVES:
            patched.setattr(dist, name, record(name))
        _stub_flashinfer(patched)
        patched.setattr(cp, "_select_sparse_indices", _fused_select)
        patched.setattr(cp.fp8_indexer, "weighted_relu_scores", counted)
        attention = _sparse_layer(False, 2, dist.group.WORLD)
        hidden = torch.randn(1, 40, 32, dtype=torch.bfloat16)[:, rank * 20 : (rank + 1) * 20]
        # Rank 0 is always covered. Rank 1 has one uncovered query, then only uncovered queries.
        for uncovered, expected_scored in (([39], [[], [1]]), (list(range(20, 40)), [[], [20]])):
            pools = _without(_captured(40), uncovered)[None, rank * 20 : (rank + 1) * 20] + 1

            def run(switch):
                patched.setenv(cp.SKIP_REPLAYED_SCORING_ENV, switch)
                calls.clear(), scored.clear()
                attention.zero_grad(set_to_none=True)
                leaf = hidden.clone().requires_grad_()
                output = attention(leaf, None, indexer_pools=pools)[0]
                output.float().square().mean().backward()
                return output.detach(), leaf.grad, list(calls), list(scored)

            off, off_gradient, off_calls, off_scored = run("0")
            on, on_gradient, on_calls, on_scored = run("1")
            assert off_scored == [20] and on_scored == expected_scored[rank]
            assert torch.equal(on, off) and torch.equal(on_gradient, off_gradient)
            by_rank = [None, None]
            dist.all_gather_object(by_rank, on_calls)
            assert by_rank[0] == by_rank[1] == off_calls and off_calls
    dist.destroy_process_group()


def test_ranks_with_different_coverage_run_the_same_collectives():
    pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_two_rank_worker, args=(f"file://{directory}/rendezvous",), nprocs=2, join=True)


def _subset_inputs(length, width, tied, fp8, device):
    """Queries, keys, key scales, weights and visible counts as the fused path passes them; ``tied`` repeats keys,
    and gives a third of the queries no positive score at all, so that every visible column ties at zero."""
    heads, dim = 32, 128
    query = torch.randn(length, heads, dim, device=device, dtype=torch.bfloat16)
    keys = torch.randn(width, dim, device=device, dtype=torch.bfloat16)
    weights = torch.randn(length, heads, device=device)
    if tied:
        keys = keys[torch.randint(max(width // 50, 1), (width,), device=device)]
        weights[::3] = 0
    visible = torch.randint(1, width + 1, (length,), device=device).sort().values.to(torch.int32)
    visible[-1] = width
    scales = torch.ones(width, device=device)
    if fp8:
        (query, query_scales), (keys, scales) = cp._hadamard_fp8(query), cp._hadamard_fp8(keys)
        weights, scales = weights * query_scales.squeeze(-1), scales.squeeze(-1).contiguous()
    return query, keys, scales, weights, visible


def _check_subsets(fp8, device, widths, length=777, k=512):
    """Scores (as bits) and picks of row subsets equal those of the whole batch, for random and tied inputs."""

    def run(inputs, rows):
        query, keys, scales, weights, visible = inputs
        visible = visible[rows]
        first = torch.zeros_like(visible)
        scores = cp.fp8_indexer.weighted_relu_scores(
            query[rows].permute(1, 0, 2), keys, scales, weights[rows], first, visible, keys.shape[0]
        )
        picks = cp.fp8_indexer.topk_indices(scores, min(k, keys.shape[0]))
        return scores.view(torch.int32), picks.masked_fill(picks >= visible[:, None], -1).sort(-1).values

    for seed, width in enumerate(widths):
        for tied in (False, True):
            set_seed(100 + seed)
            inputs = _subset_inputs(length, width, tied, fp8, device)
            scores, picks = run(inputs, slice(None))
            order = torch.randperm(length, device=device)
            subsets = [order[:count].sort().values for count in (1, 1, 2, 16, 63, 64, 65, 129, length // 2)]
            subsets += [torch.tensor([row], device=device) for row in (0, 64, length - 1)]
            for rows in subsets:
                subset_scores, subset_picks = run(inputs, rows)
                where = f"width {width}, tied {tied}, rows {rows[:4].tolist()} of {len(rows)}"
                assert torch.equal(subset_scores, scores[rows]), f"scores: {where}"
                assert torch.equal(subset_picks, picks[rows]), f"picks: {where}"


@pytest.mark.parametrize("fp8", [False, True])
def test_subset_check_passes_on_the_stub_kernels(fp8, monkeypatch):
    class OnCuda(torch.Tensor):
        is_cuda = True

    _stub_flashinfer(monkeypatch)
    monkeypatch.setattr(cp.fp8_indexer, "weighted_relu_scores", lambda *args: _relu_scores(*args).as_subclass(OnCuda))
    _check_subsets(fp8, "cpu", [1, 65, 700], length=131, k=32)


SUBSET_WIDTHS = [64, 65, 512, 513, 4096, 13000, 20001]


@require_torch_gpu
@require_flashinfer
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("config", range(6))
def test_real_kernels_pick_the_same_for_a_subset_of_queries(config, fp8, monkeypatch):
    tuner = cp.fp8_indexer._triton_fp8_indexer_kernel
    assert len(tuner.configs) == 6
    monkeypatch.setattr(tuner, "configs", [tuner.configs[config]])  # one config: no autotuning
    _check_subsets(fp8, "cuda", SUBSET_WIDTHS)


@require_torch_gpu
@pytest.mark.parametrize("fp8", [False, True])
def test_real_scorer_configs_agree(fp8, monkeypatch):
    """A subset call may be the one that autotunes a width bucket, so the configs must score the same bits."""
    tuner = cp.fp8_indexer._triton_fp8_indexer_kernel
    configs = list(tuner.configs)
    for width in SUBSET_WIDTHS:
        for tied in (False, True):
            set_seed(width)
            query, keys, scales, weights, visible = _subset_inputs(777, width, tied, fp8, "cuda")
            scores = []
            for config in configs:
                monkeypatch.setattr(tuner, "configs", [config])
                arguments = (query.permute(1, 0, 2), keys, scales, weights, torch.zeros_like(visible), visible, width)
                scores.append(cp.fp8_indexer.weighted_relu_scores(*arguments).view(torch.int32))
            for config, other in zip(configs, scores, strict=True):
                assert torch.equal(other, scores[0]), f"width {width}, tied {tied}: {config}"


@require_torch_gpu
@require_flashinfer
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("case", list(_cases()))
def test_real_scorer_indices_are_unchanged(case, fp8, monkeypatch):
    replay, chunk, boundaries, expected_scored = _cases()[case]
    _check_switch(monkeypatch, replay, expected_scored, fp8=fp8, chunk=chunk, boundaries=boundaries, device="cuda")


@require_torch_gpu
@pytest.mark.parametrize("fp8", [False, True])
def test_real_scorer_without_flashinfer_scores_the_whole_chunk(fp8, monkeypatch):
    replay = _without(_captured(40), [17])
    _check_switch(monkeypatch, replay, [list(range(16, 24))], fp8=fp8, chunk=8, device="cuda", flashinfer=False)


@require_torch_gpu
def test_the_switch_adds_no_cuda_synchronization(monkeypatch):
    replay = _without(_captured(40), [17, 25, 39])

    def count(switch):
        _run(monkeypatch, replay, switch=switch, chunk=8, device="cuda")  # compile first
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                _run(monkeypatch, replay, switch=switch, chunk=8, device="cuda")
            finally:
                torch.cuda.set_sync_debug_mode("default")
        # The full phrase: torch's one-time notice that this mode is a prototype also says "synchronizing".
        return sum("called a synchronizing CUDA operation" in str(warning.message) for warning in caught)

    assert 0 < count("1") <= count(None)
