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

"""``ARCTIC_GLM53_BATCH_ONE_TOKEN_ROWS`` selects for one-token rows at once and returns the row-by-row loop's tensor."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from arctic_platform.model.implementations.glm53 import context_parallel as cp
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal
from tests.model.test_glm53_indexer_chunking import _relu_scores

RANKS, LOCAL = 4, 8
TOKENS = RANKS * LOCAL
# Row lengths before ``_normalize_cu_seqlens`` gives every remaining token its own row.
LAYOUTS = {
    "no padding": (9, 14, 9),
    "padding on the last rank": (9, 14, 6),
    "padding fills ranks 2 and 3 and part of 1": (5, 6),
    "one-token rows between long rows": (1, 7, 1, 1, 9, 1, 10, 1, 1),
    "one-token and two-token rows and padding": (10, 1, 7, 1, 2, 6),
}


def _boundaries(lengths, device="cpu"):
    boundaries = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return cp._normalize_cu_seqlens(boundaries, sequence_length=TOKENS, device=torch.device(device))


def _is_one_token(boundaries):
    lengths = boundaries.diff()
    return torch.repeat_interleave(lengths == 1, lengths)


def _replay(kind, boundaries, pools):
    """``[tokens, pools]`` zero-based pool IDs as the attention passes them: -1 is an empty slot, -2 no capture."""
    if kind is None:
        return None
    replay = torch.randint(-1, 5, (TOKENS, pools), dtype=torch.int32, device=boundaries.device)
    replay[::3] = -2
    if kind == "without captures":
        replay.fill_(-2)
    elif kind == "padding -1":
        replay[_is_one_token(boundaries)] = -1
    return replay


def _select(monkeypatch, switch, indexer, hidden, residual, mask, boundaries, replay, fp8):
    """Every rank's selection, with the gather stubbed by the tensor all ranks would build."""
    if switch is None:
        monkeypatch.delenv(cp.BATCH_ONE_TOKEN_ROWS_ENV, raising=False)
    else:
        monkeypatch.setenv(cp.BATCH_ONE_TOKEN_ROWS_ENV, switch)
    with torch.no_grad():
        key = indexer.k_norm(indexer.wk(hidden))
        gates = F.linear(hidden, indexer.index_kpool_compress_gate)
        packed = torch.cat((key, gates, mask[..., None].to(key.dtype)), dim=-1)
    selected, pooled = [], []
    pool = indexer.get_pooled_states

    def counted(packed_states):
        pooled.append(packed_states.shape[1])
        return pool(packed_states=packed_states)

    with (
        patch.object(cp, "_gather_sequence_no_grad", return_value=packed) as gather,
        patch.object(indexer, "get_pooled_states", counted),
    ):
        for rank in range(RANKS):
            local = slice(rank * LOCAL, (rank + 1) * LOCAL)
            selected.append(
                cp._select_sparse_indices(
                    indexer,
                    hidden[:, local],
                    residual[:, local],
                    mask[:, local],
                    boundaries,
                    cp_group=None,
                    cp_rank=rank,
                    replay=None if replay is None else replay[local],
                    fp8=fp8,
                )
            )
    assert gather.call_count == RANKS
    return torch.stack(selected), pooled


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    ("batch", "replayed"),  # a replayed selection comes with one packed row
    [(1, None), (1, "with captures"), (1, "without captures"), (1, "padding -1"), (2, None)],
)
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_batched_rows_equal_the_loop(layout, tail, masked, batch, replayed, fp8, tiny_glm_sparse_model, monkeypatch):
    set_seed(43)
    indexer = tiny_glm_sparse_model().model.layers[0].self_attn.indexer
    indexer.index_kpool_always_select_tail = tail
    boundaries = _boundaries(LAYOUTS[layout])
    one_token = _is_one_token(boundaries)
    hidden = torch.randn(batch, TOKENS, 16, dtype=torch.bfloat16)
    residual = torch.randn(batch, TOKENS, 8, dtype=torch.bfloat16)
    mask = torch.ones(batch, TOKENS, dtype=torch.bool)
    if masked:
        mask[0, one_token] = False
        mask[-1, 4] = False
        if batch == 2:
            mask[1, one_token.nonzero()[::2, 0]] = False
    replay = _replay(replayed, boundaries, indexer.index_topk // indexer.index_kpool)
    inputs = (indexer, hidden, residual, mask, boundaries, replay, fp8)

    expected, looped = _select(monkeypatch, None, *inputs)
    actual, batched = _select(monkeypatch, "1", *inputs)

    assert actual.dtype == expected.dtype == torch.int32
    assert torch.equal(actual, expected)
    # Off pools once per one-token row; on, only the longer rows reach the per-row path.
    assert looped.count(1) == int(one_token.sum())
    assert batched == [length for length in looped if length > 1]


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("code", [None, -2, -1, 0, 3])
@pytest.mark.parametrize("tail", [False, True])
def test_batched_row_equals_the_fused_path(tail, code, fp8, tiny_glm_sparse_model, monkeypatch):
    """The fused path runs on CUDA only, so its one-token row is taken from the function itself, scorer in torch."""
    set_seed(61)
    indexer = tiny_glm_sparse_model().model.layers[0].self_attn.indexer
    indexer.index_kpool_always_select_tail = tail
    hidden, residual = torch.randn(1, TOKENS, 16).bfloat16(), torch.randn(1, TOKENS, 8).bfloat16()
    mask, boundaries = torch.ones(1, TOKENS, dtype=torch.bool), _boundaries((TOKENS - 1,))
    actual, _ = _select(monkeypatch, "1", indexer, hidden, residual, mask, boundaries, None, fp8)
    with torch.no_grad(), patch.object(cp.fp8_indexer, "weighted_relu_scores", _relu_scores):
        key = indexer.k_norm(indexer.wk(hidden[:, -1:]))
        gates = F.linear(hidden[:, -1:], indexer.index_kpool_compress_gate)
        row = cp._unpadded_segment_indices(
            indexer,
            indexer.wq_b(residual[0, -1:]).view(1, -1, indexer.head_dim),
            indexer.weights_proj(hidden[0, -1:]).float(),
            torch.cat((key, gates, torch.ones_like(key[..., :1])), dim=-1),
            torch.zeros(1, dtype=torch.long),
            actual.shape[-1],
            None if code is None else torch.full((1, 2), code, dtype=torch.int32),
            fp8,
        )
    assert torch.equal(actual[-1, 0, -1:], torch.where(row >= 0, row + TOKENS - 1, row))


def test_other_values_leave_the_loop(tiny_glm_sparse_model, monkeypatch):
    set_seed(43)
    indexer = tiny_glm_sparse_model().model.layers[0].self_attn.indexer
    hidden, residual = torch.randn(1, TOKENS, 16).bfloat16(), torch.randn(1, TOKENS, 8).bfloat16()
    mask, boundaries = torch.ones(1, TOKENS, dtype=torch.bool), _boundaries((9, 14))
    for value in ("", "0"):
        _, pooled = _select(monkeypatch, value, indexer, hidden, residual, mask, boundaries, None, False)
        assert pooled.count(1) == int(_is_one_token(boundaries).sum())


@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("kpool", [1, 3, 4])
def test_batched_rows_equal_the_loop_for_other_pool_sizes(kpool, tail, tiny_glm_sparse_model, monkeypatch):
    """A pool of one token is complete, so those rows keep the loop; larger pools leave the tail in column 0."""
    set_seed(47)
    indexer = tiny_glm_sparse_model().model.layers[0].self_attn.indexer
    indexer.index_kpool, indexer.index_topk, indexer.index_kpool_always_select_tail = kpool, 2 * kpool, tail
    indexer.index_kpool_compress_ape = torch.nn.Parameter(torch.randn(kpool, indexer.head_dim).bfloat16())
    hidden, residual = torch.randn(1, TOKENS, 16).bfloat16(), torch.randn(1, TOKENS, 8).bfloat16()
    mask, boundaries = torch.ones(1, TOKENS, dtype=torch.bool), _boundaries((10, 1, 7, 1, 8))
    inputs = (indexer, hidden, residual, mask, boundaries, None, False)
    expected, _ = _select(monkeypatch, None, *inputs)
    actual, _ = _select(monkeypatch, "1", *inputs)
    assert torch.equal(actual, expected)


def test_tokens_past_the_last_boundary_select_nothing(tiny_glm_sparse_model, monkeypatch):
    set_seed(47)
    indexer = tiny_glm_sparse_model().model.layers[0].self_attn.indexer
    indexer.index_kpool_always_select_tail = True
    hidden, residual = torch.randn(1, TOKENS, 16).bfloat16(), torch.randn(1, TOKENS, 8).bfloat16()
    mask, boundaries = torch.ones(1, TOKENS, dtype=torch.bool), torch.tensor([0, 9, 10, 23], dtype=torch.int32)
    inputs = (indexer, hidden, residual, mask, boundaries, None, False)
    expected, _ = _select(monkeypatch, None, *inputs)
    actual, _ = _select(monkeypatch, "1", *inputs)
    assert (expected.flatten(0, 2)[23:] == -1).all()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("tail", [False, True])
def test_model_outputs_and_gradients_are_bit_identical(tail, fp8, tiny_glm_sparse_model, monkeypatch):
    set_seed(53)
    model = tiny_glm_sparse_model().train()
    attention = model.model.layers[0].self_attn
    attention._fp8_indexer, attention.indexer.index_kpool_always_select_tail = fp8, tail
    tokens = torch.arange(1, 17)[None]
    # A six-token row, a one-token row, a five-token row, then four padding tokens, each at position zero.
    positions = torch.tensor([[*range(6), 0, *range(5), 0, 0, 0, 0]])

    def run():
        model.zero_grad(set_to_none=True)
        pad, seen = cp._pad_sparse_indices, []
        with patch.object(cp, "_pad_sparse_indices", lambda indices: seen.append(indices) or pad(indices)):
            output = model(input_ids=tokens, position_ids=positions, use_cache=False).last_hidden_state
        output.float().square().mean().backward()
        return output.detach(), seen, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    monkeypatch.delenv(cp.BATCH_ONE_TOKEN_ROWS_ENV, raising=False)
    expected, expected_indices, expected_gradients = run()
    monkeypatch.setenv(cp.BATCH_ONE_TOKEN_ROWS_ENV, "1")
    with patch.object(cp, "_select_one_token_rows", wraps=cp._select_one_token_rows) as batched:
        actual, actual_indices, actual_gradients = run()

    assert batched.call_count == 1
    assert torch.equal(actual_indices[0], expected_indices[0])
    assert torch.equal(actual, expected)
    assert actual_gradients.keys() == expected_gradients.keys() and expected_gradients
    for name, gradient in actual_gradients.items():
        torch_assert_equal(gradient, expected_gradients[name], msg=name)


@require_torch_gpu
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("replayed", [None, "padding -1"])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_cuda_batched_rows_equal_the_fused_loop(layout, tail, replayed, fp8, monkeypatch):
    from tests.model.test_glm53_indexer_sampler_numerics import _indexer

    indexer = _indexer().cuda()
    indexer.index_kpool_always_select_tail = tail
    boundaries = _boundaries(LAYOUTS[layout], "cuda")
    set_seed(59)
    hidden = torch.randn(1, TOKENS, 64, device="cuda").bfloat16()
    residual = torch.randn(1, TOKENS, 32, device="cuda").bfloat16()
    mask = torch.ones(1, TOKENS, dtype=torch.bool, device="cuda")
    replay = _replay(replayed, boundaries, indexer.index_topk // indexer.index_kpool)
    inputs = (indexer, hidden, residual, mask, boundaries, replay, fp8)
    with patch.object(cp, "_unpadded_segment_indices", wraps=cp._unpadded_segment_indices) as fused:
        expected, _ = _select(monkeypatch, None, *inputs)
        assert fused.call_count
        actual, _ = _select(monkeypatch, "1", *inputs)
    assert torch.equal(actual, expected)


def test_boundaries_past_this_calls_tokens_select_as_in_the_loop(tiny_glm_sparse_model, monkeypatch):
    """A checkpoint recompute that runs after another, longer call's forward sees that call's boundaries."""
    set_seed(47)
    indexer = tiny_glm_sparse_model().model.layers[0].self_attn.indexer
    indexer.index_kpool_always_select_tail = True
    hidden, residual = torch.randn(1, TOKENS, 16).bfloat16(), torch.randn(1, TOKENS, 8).bfloat16()
    mask = torch.ones(1, TOKENS, dtype=torch.bool)
    boundaries = torch.tensor([0, 9, 10, TOKENS, TOKENS + 8, TOKENS + 9], dtype=torch.int32)
    inputs = (indexer, hidden, residual, mask, boundaries, None, False)
    expected, _ = _select(monkeypatch, None, *inputs)
    actual, _ = _select(monkeypatch, "1", *inputs)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.long])
def test_the_mask_may_be_boolean_or_integer(dtype):
    """The fused path takes an integer mask, so the batched rows do too."""
    selected = torch.full((1, 4, 7), -1, dtype=torch.int32)
    longer = cp._select_one_token_rows(
        selected,
        torch.tensor([[1, 1, 0, 1]], dtype=dtype),
        torch.tensor([0, 5, 6, 7, 8], dtype=torch.int32),
        global_length=8,
        query_offset=4,
        select_tail=True,
    )
    assert longer == [(0, 5)]
    assert selected[0, :, 0].tolist() == [-1, 5, -1, 7]
    assert (selected[..., 1:] == -1).all()
