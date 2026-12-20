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
"""The vLLM-aligned GLM-5 exact path scores constrained positions under the sampler's action masks (grammar), as the
stock LM head does. On CPU: vLLM's batch-invariant matmul, RMSNorm and token-logprob kernels are replaced by their
plain torch equivalents, and the exact forward's layers by fixed final hidden rows."""

import types

import pytest
import torch

VOCAB, HIDDEN = 100, 8


def _cpu_kernels(ops, patch=setattr) -> None:
    patch(ops, "_batch_invariant", lambda: types.SimpleNamespace(linear_batch_invariant=lambda x, w: x @ w.t()))
    patch(ops, "_token_logprobs_kernel",
          lambda logits, ids: torch.log_softmax(logits.float(), -1).gather(1, ids[:, None])[:, 0])  # fmt: skip
    patch(ops, "rms_norm", lambda x, weight, eps, *, fused: x)


def _masks(entries: dict[int, tuple[bool, tuple[int, ...]]]) -> dict | None:
    """The trainer's packed action masks for ``{source position: (allow, token ids)}`` (a target position is its
    source position + 1)."""
    from arctic_platform.model.implementations.gpu.action_masks import action_masks_from_entries

    width = max(entries, default=0) + 2
    return action_masks_from_entries(seq_len=width, vocab_size=VOCAB,
                                     entries=[(p + 1, allow, ids) for p, (allow, ids) in entries.items()])  # fmt: skip


def _reference(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, entries: dict) -> torch.Tensor:
    """log_softmax of the masked logits at ``labels`` (0 at -100), the stock head's math in plain torch."""
    logits = hidden @ weight.t()
    keep = torch.ones_like(logits, dtype=torch.bool)
    for p, (allow, ids) in entries.items():
        if labels[p] == -100:
            continue
        hit = torch.zeros(VOCAB, dtype=torch.bool)
        hit[list(ids)] = True
        keep[p] = hit if allow else ~hit
    logprobs = torch.log_softmax(logits.masked_fill(~keep, float("-inf")), -1)
    return torch.where(labels >= 0, logprobs.gather(1, labels.clamp(min=0)[:, None])[:, 0], 0.0)


def test_lm_head_logprobs_score_each_constrained_position_under_its_action_mask(monkeypatch):
    from arctic_platform.model.implementations.vllm_aligned import ops

    _cpu_kernels(ops, monkeypatch.setattr)
    monkeypatch.setattr(ops, "_LM_HEAD_VOCAB_CHUNK", 16)  # several vocabulary slices, most masked out at a forced row
    torch.manual_seed(0)
    hidden = torch.randn(6, HIDDEN, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, requires_grad=True)
    labels = torch.tensor([40, 7, 12, 63, -100, 88])
    entries = {
        0: (True, (40,)),  # grammar-forced: one allowed token
        1: (True, (7, 9, 55)),
        2: (False, (3, 4, 5, 6)),  # a deny set
        4: (True, (11,)),  # at an ignored label: dropped
    }
    got = ops.lm_head_logprobs(hidden, weight, labels, token_chunk_size=4, action_masks=_masks(entries))
    assert got[0].item() == 0.0  # the sampler's logprob at a forced token is exactly 0
    assert got[4].item() == 0.0
    ref_hidden, ref_weight = hidden.detach().clone().requires_grad_(), weight.detach().clone().requires_grad_()
    want = _reference(ref_hidden, ref_weight, labels, entries)
    assert torch.allclose(got, want, atol=1e-6)
    assert not torch.allclose(got, _reference(hidden.detach(), weight.detach(), labels, {}), atol=1e-3)
    got.sum().backward()
    want.sum().backward()
    assert torch.isfinite(hidden.grad).all() and torch.isfinite(weight.grad).all()
    assert torch.allclose(hidden.grad, ref_hidden.grad, atol=1e-5)
    assert torch.allclose(weight.grad, ref_weight.grad, atol=1e-5)

    with pytest.raises(ValueError, match="action mask rejected sampled token id 63"):
        ops.lm_head_logprobs(hidden.detach(), weight.detach(), labels, action_masks=_masks({3: (False, (63,))}))


def _model(weight: torch.Tensor, embed: torch.nn.Embedding | None = None) -> types.SimpleNamespace:
    backbone = types.SimpleNamespace(layers=[], config=types.SimpleNamespace(hc_mult=2), embed_tokens=embed,
                                     norm=types.SimpleNamespace(weight=None, variance_epsilon=1e-6))  # fmt: skip
    return types.SimpleNamespace(model=types.SimpleNamespace(language_model=backbone),
                                 lm_head=types.SimpleNamespace(weight=weight), _vllm_aligned_lm_head_fp32=False,
                                 _vllm_aligned_token_chunk_size=4)  # fmt: skip


def _exact_ckpt(glm5_next, patch, weight: torch.Tensor, expanded: torch.Tensor, index: torch.Tensor | None,
                call_labels: torch.Tensor, local: int, rank: int, chunk: int, group, masks: dict | None,
                embed: torch.nn.Embedding | None = None):  # fmt: skip
    """``_checkpointed_logprobs`` for one rank, with the exact forward's final hidden rows ``expanded`` (the call's
    expanded spans; the packed call itself without a plan). Its row graph is a leaf (the window's exact rows, two
    identical streams), or with ``embed`` the real ``_RowGraph`` of a model without layers: the window's embeddings.
    Returns the logprobs and the leaf (None with ``embed``)."""
    window = slice(rank * local, (rank + 1) * local)
    planned = index is not None
    shard = slice(rank * chunk, (rank + 1) * chunk) if planned and group is not None else None
    at = torch.arange(call_labels.numel()) if index is None else index
    rows = torch.where((at[window] >= 0)[:, None], expanded[at[window].clamp(min=0)], 0.0)
    leaf = rows.unsqueeze(1).expand(-1, 2, -1).clone().requires_grad_()

    class RowGraph:
        def __init__(self, *args):
            self.streams = leaf

        def step(self, layer, streams):
            raise AssertionError("no layers")

    if embed is None:
        patch(glm5_next, "_RowGraph", RowGraph)
    patch(glm5_next, "_stock_layer_runner", lambda *args, **kwargs: None)
    patch(glm5_next, "aligned_hidden", lambda *args, **kwargs: expanded if shard is None else expanded[shard])
    labels = call_labels if index is None else torch.full((expanded.shape[0],), -100, dtype=torch.long)
    if planned:
        labels[index[index >= 0]] = call_labels[index >= 0]
    ctx = types.SimpleNamespace(sp_group=group, turns=types.SimpleNamespace(output_index=index) if planned else None,
                                shard=shard, sp_chunk=chunk if group is not None else 0,
                                sp_tokens=expanded.shape[0], tp=1, replay={})  # fmt: skip
    ids = torch.arange(call_labels.numel()) + 10
    rows_of_call = (ids, torch.arange(call_labels.numel()), call_labels, None)
    kwargs = {} if masks is None else {"action_masks": masks}
    got = glm5_next._checkpointed_logprobs(_model(weight, embed), ctx, None, labels, rows_of_call, local, kwargs, 1.0)
    return got, None if embed is not None else leaf


@pytest.mark.parametrize("planned", [True, False])
def test_exact_ckpt_scores_the_window_under_its_action_masks_in_value_and_gradient(planned, monkeypatch):
    from arctic_platform.model.implementations.vllm_aligned import glm5_next
    from arctic_platform.model.implementations.vllm_aligned import ops

    _cpu_kernels(ops, monkeypatch.setattr)
    torch.manual_seed(1)
    weight = torch.randn(VOCAB, HIDDEN)
    call_labels = torch.tensor([40, 7, 12, 63, 21, 30])
    # With a plan the six packed positions are scored at expanded rows 1, 2, 4, 5 and 7 of 8; position 5 by none.
    index = torch.tensor([1, 2, 4, 5, 7, -1]) if planned else None
    expanded = torch.randn(8 if planned else 6, HIDDEN)
    entries = {0: (True, (40,)), 1: (True, (7, 9)), 2: (False, (3, 4, 5)), 4: (True, (21,))}
    got, leaf = _exact_ckpt(glm5_next, monkeypatch.setattr, weight, expanded, index, call_labels, 6, 0, 0, None,
                            _masks(entries))  # fmt: skip

    window_hidden = leaf.detach().mean(dim=1)
    scored = call_labels if index is None else torch.where(index >= 0, call_labels, -100)
    want = _reference(window_hidden, weight, scored, entries)
    assert got[0].item() == 0.0 and got[4].item() == 0.0  # forced tokens: exactly 0, as the sampler reports them
    assert torch.allclose(got, want, atol=1e-6)
    got.sum().backward()
    ref_leaf = leaf.detach().clone().requires_grad_()
    _reference(ref_leaf.mean(dim=1), weight, scored, entries).sum().backward()
    assert torch.allclose(leaf.grad, ref_leaf.grad, atol=1e-5)


def _gloo_sp_call(rank: int, size: int, port: int, failures, case: str) -> None:
    """One SP rank of a planned 2-rank call whose rank 0 alone holds action masks (DSS hands rank 1 none). ``case``:
    ``values`` (exact_ckpt values, and the gradient through the real ``_RowGraph``), ``rejected`` (rank 0's mask
    rejects its label: both ranks raise ValueError) or ``refusal`` (a gradient forward outside exact_ckpt: both raise
    NotImplementedError). A rank that waits in a collective its peer never makes times out after 20 s."""
    import datetime
    import os

    from arctic_platform.model.implementations.vllm_aligned import glm5_next
    from arctic_platform.model.implementations.vllm_aligned import ops

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=size, timeout=datetime.timedelta(seconds=20))
    group = torch.distributed.group.WORLD
    try:
        _cpu_kernels(ops)  # a fresh spawned process: plain setattr
        torch.manual_seed(2)
        weight = torch.randn(VOCAB, HIDDEN, requires_grad=True)
        embed = torch.nn.Embedding(32, HIDDEN)
        expanded = torch.randn(10, HIDDEN)  # the call's expanded spans, 5 rows per rank
        call_labels = torch.tensor([40, 7, 12, 63, 21, 30, 50, 60])
        index = torch.tensor([5, 6, 0, 1, 7, 8, 9, -1])  # rank 0's window takes rows 5 and 6 from rank 1's shard
        entries = {} if rank else {0: (False, (40,))} if case == "rejected" else {0: (True, (40,)), 2: (False, (3,))}
        masks = _masks(entries) if entries else None
        if case == "refusal":
            ids = torch.zeros(1, 4, dtype=torch.long)
            model = types.SimpleNamespace(_vllm_aligned_sp_group=group, model=types.SimpleNamespace(
                language_model=types.SimpleNamespace(config=types.SimpleNamespace())))  # fmt: skip
            with torch.enable_grad(), pytest.raises(NotImplementedError, match="exact_ckpt"):
                glm5_next.aligned_logprobs(model, ids, torch.arange(4)[None], ids, torch.ones(1, 4, dtype=torch.bool),
                                           None, 1.0, {} if masks is None else {"action_masks": masks},
                                           plan=torch.zeros(1, 4, 1, 3))  # fmt: skip
            return
        def run():
            return _exact_ckpt(glm5_next, setattr, weight, expanded, index, call_labels, 4, rank, 5, group, masks,
                               embed)[0]  # fmt: skip

        if case == "rejected":
            with pytest.raises(ValueError):
                run()
            return
        got = run()
        window = slice(rank * 4, (rank + 1) * 4)
        scored = torch.where(index[window] >= 0, call_labels[window], -100)
        want = _reference(torch.where((index[window] >= 0)[:, None], expanded[index[window].clamp(min=0)], 0.0),
                          weight.detach(), scored, entries)  # fmt: skip
        if not torch.allclose(got, want, atol=1e-6) or (rank == 0 and got[0].item() != 0.0):
            failures.put((rank, "value", got.tolist(), want.tolist()))
        # The gradient is the real row graph's: here the window's embeddings under the masked LM head.
        got.sum().backward()
        ref_embed = embed.weight.detach().clone().requires_grad_()
        ref_weight = weight.detach().clone().requires_grad_()
        ids = torch.arange(8)[window] + 10
        _reference(ref_embed[ids], ref_weight, scored, entries).sum().backward()
        for name, a, b in (("embed", embed.weight.grad, ref_embed.grad), ("lm_head", weight.grad, ref_weight.grad)):
            if not torch.allclose(a, b, atol=1e-5):
                failures.put((rank, name, (a - b).abs().max().item()))
    except BaseException as error:  # noqa: BLE001  (pytest.raises fails with a BaseException subclass)
        failures.put((rank, case, repr(error)))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("case", ["values", "rejected", "refusal"])
def test_the_sequence_parallel_ranks_of_a_planned_call_whose_masks_only_one_rank_holds(case):
    import socket

    import torch.multiprocessing as mp

    if not torch.distributed.is_gloo_available():
        pytest.skip("no gloo backend")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    failures = mp.get_context("spawn").SimpleQueue()
    mp.start_processes(_gloo_sp_call, args=(2, port, failures, case), nprocs=2, start_method="spawn")
    assert failures.empty(), failures.get()
