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
"""Virtual hosts: an expert group inside one host reproduces, bit for bit, the group that spans V hosts.

The exchange runs over gloo with the arithmetic of the EP kernels, level by level (``_HostBuffer``), under the real
``ucclep`` module and MoE layer. Eight ranks are one group over 4 hosts of 2 GPUs, or 4 groups of 2 ranks with 4
virtual hosts each; a rank's tokens are the same in both. The CUDA cases run the real kernels."""

import datetime
import functools
import gc
import importlib
import os
import sys
import types
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.moe import expert_placement as placement
from arctic_platform.model.implementations.moe import token_combine

HOSTS, GPUS, PER_RANK, TOPK, DIM, FFN = 4, 2, 4, 8, 32, 48
WORLD = HOSTS * GPUS
EXPERTS = WORLD * PER_RANK
BF16 = torch.bfloat16


def _bits(t):
    """The stored bits: torch.equal takes -0 for +0."""
    return t.detach().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


# --- the arithmetic, in plain torch ---------------------------------------------------------------------------------


def _reference_fold(rows, tokens, experts, num_tokens, per_rank, gpus, hosts):
    """Each token's rows over a rank's experts, then a host's ranks, then the hosts: from +0, FP32, one rounding."""

    def fold(parts):
        total = torch.zeros(rows.shape[1], dtype=torch.float32, device=rows.device)
        for part in parts:
            total = total + part.float()
        return total.to(rows.dtype)

    by_token = [[] for _ in range(num_tokens)]
    for row, token, expert in zip(rows, tokens.tolist(), experts.tolist()):
        by_token[token].append((expert, row))
    out = []
    for held in by_token:
        levels = {}
        for expert, row in sorted(held, key=lambda item: item[0]):
            host, gpu = divmod(expert // per_rank, gpus)
            levels.setdefault(host, {}).setdefault(gpu, []).append(row)
        out.append(fold([fold([fold(r) for r in ranks.values()]) for _, ranks in sorted(levels.items())]))
    return torch.stack(out)


# --- a CPU exchange with the kernels' arithmetic --------------------------------------------------------------------


class _Event:
    """An unfinished kernel: its outputs hold NaN until the stream waits for it."""

    def __init__(self, outputs=()):
        # ``.data``: like a kernel's, these writes are invisible to autograd.
        self.outputs = [(t.data, t.data.clone()) for t in outputs if t is not None]
        for t, _ in self.outputs:
            t.fill_(float("nan"))

    def current_stream_wait(self):
        for t, value in self.outputs:
            t.copy_(value)
        self.outputs = []


def _exchange(rows, send, recv, group):
    raw = rows.contiguous()
    if raw.element_size() == 2:
        raw = raw.view(torch.uint8)  # gloo has no BF16 all-to-all
    out = raw.new_empty((sum(recv), *raw.shape[1:]))
    dist.all_to_all_single(out, raw, recv, send, group=group)
    return out.view(rows.dtype) if out.dtype != rows.dtype else out


class _HostBuffer:
    created = []
    combines = []

    def __init__(self, group, num_nvl_bytes, num_rdma_bytes):
        self.group, self.num_nvl_bytes, self.num_rdma_bytes = group, num_nvl_bytes, num_rdma_bytes
        _HostBuffer.created.append(num_nvl_bytes)

    @staticmethod
    def capture():
        return _Event()

    @staticmethod
    def get_dispatch_config(ranks, hidden_bytes):
        return types.SimpleNamespace(
            num_sms=20,
            num_max_nvl_chunked_recv_tokens=256,
            get_nvl_buffer_size_hint=lambda row_bytes, n: n * row_bytes,
            get_rdma_buffer_size_hint=lambda row_bytes, n: 0,
        )

    get_combine_config = get_dispatch_config

    def _check_ring(self, x):
        assert x.shape[1] * x.element_size() * self.group.size() <= self.num_nvl_bytes, "undersized buffer"

    def get_dispatch_layout(self, topk_idx, num_experts):
        ranks = self.group.size()
        owner = torch.where(topk_idx >= 0, topk_idx // (num_experts // ranks), -1)
        held = torch.stack([(owner == r).any(dim=1) for r in range(ranks)], dim=1)
        counts = torch.bincount(topk_idx[topk_idx >= 0], minlength=num_experts)
        return held.sum(0), None, counts, held, _Event()

    def dispatch(self, x, handle=None, topk_idx=None, topk_weights=None, is_token_in_rank=None, **kwargs):
        self._check_ring(x)
        ranks, rank = self.group.size(), self.group.rank()
        if handle is None:
            send = is_token_in_rank.sum(0)
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, group=self.group)
            handle = (is_token_in_rank, send.tolist(), recv.tolist())
        held, send, recv = handle
        order = torch.cat([held[:, r].nonzero().flatten() for r in range(ranks)])
        recv_x = _exchange(x[order], send, recv, self.group)
        indices = weights = counts = None
        if topk_idx is not None:
            per = kwargs["num_tokens_per_expert"].numel() // ranks
            indices = _exchange(topk_idx[order], send, recv, self.group)
            indices = torch.where((indices >= 0) & (indices // per == rank), indices % per, -1)
            weights = _exchange(topk_weights[order], send, recv, self.group)
            counts = torch.bincount(indices[indices >= 0], minlength=per).tolist()
        return recv_x, indices, weights, counts, handle, _Event((recv_x, weights))

    def combine(self, x, handle, topk_weights=None, **kwargs):
        self._check_ring(x)
        _HostBuffer.combines.append(x.shape[1])
        out = self._fold(x, handle)
        weights = None if topk_weights is None else self._fold(topk_weights, handle)
        return out, weights, _Event((out, weights))

    def _fold(self, rows, handle):
        held, send, recv = handle
        parts = _exchange(rows, recv, send, self.group).split(send)
        hosts = []
        for first in range(0, len(parts), GPUS):
            total = torch.zeros(held.shape[0], rows.shape[1])
            for r in range(first, first + GPUS):
                total[held[:, r]] += parts[r].float()
            hosts.append((held[:, first : first + GPUS].any(dim=1), total.to(rows.dtype)))
        if len(hosts) == 1:
            return hosts[0][1]
        total = torch.zeros(held.shape[0], rows.shape[1])
        for present, part in hosts:
            total[present] += part[present].float()
        return total.to(rows.dtype)


def _cuda_embedding_bag(bags, rows, offsets, mode):
    """The CUDA kernel's sum: a bag's rows in order, from zero in FP32, rounded once. (CPU's BF16 kernel is not.)"""
    assert mode == "sum"
    bag = torch.searchsorted(offsets, torch.arange(len(bags)), right=True) - 1
    total = torch.zeros(len(offsets), rows.shape[1])
    for i, row in zip(bag.tolist(), rows[bags].float()):
        total[i] += row
    return total.to(rows.dtype)


def _cpu_ucclep():
    ep = types.SimpleNamespace(Config=object, EventHandle=object)
    sys.modules["uccl"], sys.modules["uccl.ep"] = types.SimpleNamespace(ep=ep), ep
    ucclep = importlib.import_module("arctic_platform.model.implementations.moe.distributed.ucclep")
    ucclep.Buffer = _HostBuffer
    torch.library.impl(ucclep._ucclep_cuda_lib, "dispatch", "CPU")(ucclep._dispatch_op_impl)
    moe_layers = importlib.import_module("arctic_platform.model.implementations.moe.layers.moe")
    moe_layers.HOST_RANKS = GPUS
    # The rank-level folds as on CUDA.
    token_combine.F = types.SimpleNamespace(embedding_bag=_cuda_embedding_bag)
    ucclep.gather_token_rows = token_combine._GatherTokenRows.apply
    token_combine._gather_sum_rows_by_token = token_combine.sum_rows_by_token
    return ucclep


def _row_neutral_cpu_matmul():
    """CPU GEMMs may round a row by how many rows share the call: oneDNN's BF16 one, and MKL's FP32 one for a few
    rows. The exchange is under test here, not they, so BF16 takes the native kernel and FP32 calls are padded."""
    torch.backends.mkldnn.set_flags(False)
    matmul = torch.Tensor.__matmul__

    def padded(a, b):
        if a.dtype != torch.float32 or a.ndim != 2 or a.requires_grad or a.is_cuda:
            return matmul(a, b)
        return matmul(torch.cat([a, a.new_zeros(8, a.shape[1])]), b)[: a.shape[0]]

    torch.Tensor.__matmul__ = padded


def _entry(rank, worker, world, store, args, results):
    os.environ["LOCAL_RANK"] = str(rank)
    cuda = worker.__name__.startswith("_cuda")
    if cuda:
        torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    if not cuda:
        _row_neutral_cpu_matmul()
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        store=dist.FileStore(store, world),
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=600 if cuda else 60),  # a rank that skips an exchange fails its peers
    )
    try:
        results[rank] = worker(rank, *args)
    finally:
        dist.destroy_process_group()


def _spawn(worker, tmp_path, *args, world=WORLD):
    results = mp.Manager().dict()
    mp.spawn(_entry, args=(worker, world, str(tmp_path / "store"), args, results), nprocs=world, join=True)
    return [results[r] for r in range(world)]


# --- the layer ------------------------------------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, x):
        return x + self.mlp(x)


class _Stack(nn.Module):
    def __init__(self, layers, num_experts, **overrides):
        from arctic_platform.model.implementations.moe.layers.moe import MoE
        from arctic_platform.model.implementations.moe.layers.moe import MoEArgs

        super().__init__()
        torch.manual_seed(1)
        fields = dict(num_experts=num_experts, top_k=TOPK, score_before_experts=False, route_norm=True)
        fields |= dict(use_grouped_mm=True, route_scale=2.5, num_shared_experts=1)
        self.layers = nn.ModuleList(
            _Block(MoE(MoEArgs(**(fields | overrides)), dim=DIM, hidden_dim=FFN)) for _ in range(layers)
        )
        for block in self.layers:
            block.mlp.init_weights(0.02, torch.device("cpu"))
            block.mlp.set_ep_comm_backend("uccl")
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.normal_(0.0, 0.3)


def _shard(model, group, virtual_hosts, device="cpu", spec=None):
    """This rank's contiguous experts, then the slot order and fold of ``virtual_hosts``."""
    per = model.layers[0].mlp.experts.num_experts // group.size()
    for block in model.layers:
        experts = block.mlp.experts
        experts._ep_group = group
        for name in ("w1", "w2", "w3"):
            full = getattr(experts, name).data
            setattr(experts, name, nn.Parameter(full[group.rank() * per : (group.rank() + 1) * per].clone()))
    model.to(device)
    placement.configure_from_options(spec)
    placement.configure_virtual_hosts(virtual_hosts)
    try:
        assert placement.apply_expert_placement(model) == (len(model.layers) if spec or virtual_hosts > 1 else 0)
    finally:
        placement.configure_from_options(None)
        placement.configure_virtual_hosts(1)
    for parameter in model.parameters():
        parameter.data = parameter.data.to(BF16)
    return model


def _weight_grads(model):
    """Every expert's weight gradients in logical order, one entry per rank (zero where a rank lacks the expert)."""
    out = []
    for block in model.layers:
        experts = block.mlp.experts
        rank, per = experts._ep_group.rank(), experts.w1.shape[0]
        ids = torch.arange(rank * per, (rank + 1) * per)
        if block.mlp.slot_expert is not None:
            ids = block.mlp.slot_expert.cpu()[ids]
        for name in ("w1", "w2", "w3"):
            grad = getattr(experts, name).grad.cpu().double()
            mine = torch.zeros(experts.num_experts, *grad.shape[1:], dtype=torch.float64)
            mine[ids] = grad
            every = [torch.empty_like(mine) for _ in range(dist.get_world_size())]
            dist.all_gather(every, mine)
            out.append(torch.stack(every))
    return out


def _check_weight_grads(ours, spanning, chunked=False):
    """Per host copy the same BF16 rows are summed in FP32 and rounded once, so the sum over the copies may differ
    from the single owner's by each rounding (2^-8 of the value rounded) and by FP32 accumulation. Dispatch chunks
    round once more each, on parts not seen here; unrelated tokens' parts add in norm, so the norm bounds those."""
    for copies, owner in zip(ours, spanning):
        owner = owner.sum(0)
        if chunked:
            error, norm = (copies.sum(0) - owner).flatten(1).norm(dim=1), owner.flatten(1).norm(dim=1)
            assert norm.any() and (error <= 2**-7 * norm).all(), (error / norm).max()
            continue
        rounding = 2**-8 * (owner.abs() + copies.abs().sum(0))
        accumulation = 2**-20 * copies.abs().sum(0).amax()
        assert ((copies.sum(0) - owner).abs() <= rounding + accumulation).all()
        assert owner.any()


def _check_each_copy(ours, from_my_tokens):
    """Each host copy of the experts has the gradient of its own ranks' tokens, not of another copy's."""
    for ranks, mine in zip(ours, from_my_tokens, strict=True):
        every = [torch.empty_like(mine) for _ in range(WORLD)]
        dist.all_gather(every, mine)
        copies = ranks.unflatten(0, (HOSTS, GPUS)).sum(1)
        parts = torch.stack(every).unflatten(0, (HOSTS, GPUS))
        rounding = 2**-8 * (copies.abs() + parts.abs().sum(1))
        bound = rounding + 2**-20 * parts.abs().amax()
        assert ((copies - parts.sum(1)).abs() <= bound).all()
        assert not ((copies.roll(1, 0) - parts.sum(1)).abs() <= bound).all()  # copies swapped whole


def _routing(num_tokens, num_experts, per_rank, gpus, generator, one_host=False):
    """Random choices, with every special case in the first tokens."""
    host = per_rank * gpus
    idx = torch.stack([torch.randperm(num_experts, generator=generator)[:TOPK] for _ in range(num_tokens)])
    scores = 10 ** (4 * torch.rand(idx.shape, generator=generator) - 2)
    idx[0:4] = torch.arange(TOPK)  # the same experts for every rank's first tokens: hot, several per rank
    idx[4:8] = torch.arange(TOPK) + num_experts - TOPK  # the last host only: no rows from the other hosts
    idx[8] = torch.tensor([h * host + e for e in range(2) for h in range(4)])  # two experts of a rank on every host
    scores[9] = 0.0  # no expert at all
    scores[10:14, ::2] = 0.0  # top-k entries without weight
    scores[14:18] *= -1.0  # with zero inputs below: rows of -0
    # L, s, -L, s' over a rank's experts, a host's ranks and the hosts (the weights of _twins cancel): any other order
    # or precision of that level shows.
    for token, step in ((18, 1), (19, per_rank), (20, host)):
        used = torch.arange(4) * step
        others = [e for e in range(num_experts) if e not in used.tolist()][: TOPK - 4]
        idx[token] = torch.tensor(used.tolist() + others)
        scores[token] = torch.tensor([2.0**20, 1.0, -(2.0**20), 1.0] + [0.0] * (TOPK - 4))
    # The witness against a flat one-host fold: r and r/512 on two ranks of a host round to r, and -r on the next host
    # leaves zero. In one group -r cancels r first, on its rank, and r/512 is left.
    idx[21, :3] = torch.tensor([0, per_rank, host])
    scores[21] = torch.tensor([1.0, 2.0**-9, -1.0] + [0.0] * (TOPK - 3))
    idx[22] = torch.tensor([1, 1, 1, host, host, 2, 2, 1])  # repeated choices
    idx[23, ::3], scores[23, 3] = -1, 0.0  # masked choices, two of them with a weight
    if one_host:
        idx = torch.where(idx < 0, idx, idx % host)
    return idx, scores


def _twins(model, per_rank, gpus):
    """Give the experts that cancel in ``_routing`` the weights of expert 0."""
    experts = model.layers[0].mlp.experts
    with torch.no_grad():
        for weight in (experts.w1, experts.w2, experts.w3):
            weight[[2, per_rank, 2 * per_rank, per_rank * gpus, 2 * per_rank * gpus]] = weight[0].clone()
    return model


def _wide(shape, generator):
    """BF16 values over a wide range of magnitudes, where the order of a sum shows."""
    return (torch.randn(shape, generator=generator) * 10 ** (3 * torch.rand(shape, generator=generator) - 1.5)).to(
        BF16
    )


def _routed_case(rank, group, virtual_hosts, num_tokens, num_experts, device="cpu", spans=None, one_host=False):
    """One dispatch, experts and combine under given routing; the outputs and every gradient."""
    spanning_ranks = group.size() * (virtual_hosts if spans is None else spans)
    model = _twins(_Stack(1, num_experts, num_shared_experts=0), num_experts // spanning_ranks, spanning_ranks // 4)
    _shard(model, group, virtual_hosts, device)
    moe = model.layers[0].mlp
    idx, scores, x, grad = _inputs(rank, num_tokens, num_experts, spanning_ranks, device, one_host)
    slots, _ = moe._to_expert_slots(idx, torch.zeros(num_experts, device=device))
    out = moe._run_deepep_routed_experts(x, slots, scores)
    out.backward(grad)
    return model, (out.detach(), x.grad, scores.grad)


def _inputs(rank, num_tokens, num_experts, spanning_ranks, device, one_host):
    g = torch.Generator().manual_seed(20 + rank)
    hosts = 4
    idx, scores = _routing(
        num_tokens, num_experts, num_experts // spanning_ranks, spanning_ranks // hosts, g, one_host
    )
    x, grad = _wide((num_tokens, DIM), g), _wide((num_tokens, DIM), g)
    x[14:18] = 0.0
    grad[16:18] = -0.0
    scores = scores.to(device).requires_grad_()
    return idx.to(device), scores, x.to(device).requires_grad_(), grad.to(device)


def _reference_case(rank, num_tokens, num_experts, spanning_ranks, device="cpu", one_host=False):
    """The same case from the plain-torch fold, with all experts on this rank."""
    model = _twins(_Stack(1, num_experts, num_shared_experts=0), num_experts // spanning_ranks, spanning_ranks // 4)
    experts = model.layers[0].mlp.experts.to(device).to(BF16)
    idx, scores, x, grad = _inputs(rank, num_tokens, num_experts, spanning_ranks, device, one_host)
    tokens, choice = ((scores != 0) & (idx >= 0)).nonzero(as_tuple=True)
    order = torch.argsort(idx[tokens, choice], stable=True)
    tokens, choice = tokens[order], choice[order]
    chosen = idx[tokens, choice]
    rows = x.detach()[tokens].requires_grad_()
    weights = scores.detach()[tokens, choice].requires_grad_()
    out_rows = experts(rows, torch.bincount(chosen, minlength=num_experts), weights)
    out_rows.backward(grad[tokens])
    shape = (num_tokens, num_experts // spanning_ranks, spanning_ranks // 4, 4)
    grad_scores = torch.zeros_like(scores)
    grad_scores[tokens, choice] = weights.grad
    exact = (
        _reference_fold(out_rows.detach(), tokens, chosen, *shape),
        _reference_fold(rows.grad, tokens, chosen, *shape),
        grad_scores,
    )
    return exact, [w.grad.cpu().double() for w in (experts.w1, experts.w2, experts.w3)]


def _routed_worker(rank, virtual_hosts, one_host):
    _cpu_ucclep()
    pairs = [dist.new_group([2 * h, 2 * h + 1]) for h in range(HOSTS)]
    num_tokens = 24 + 8 * rank
    spanning_model, spanning = _routed_case(rank, dist.group.WORLD, 1, num_tokens, EXPERTS, one_host=one_host)
    model, ours = _routed_case(
        rank, pairs[rank // GPUS], virtual_hosts, num_tokens, EXPERTS, spans=HOSTS, one_host=one_host
    )
    reference, from_my_tokens = _reference_case(rank, num_tokens, EXPERTS, WORLD, one_host=one_host)
    # The -0 rows and the token without experts reach home as +0.
    assert not _bits(spanning[0][[9, 14, 15, 16, 17]]).any()
    if virtual_hosts > 1:
        ours_by_rank = _weight_grads(model)
        _check_weight_grads(ours_by_rank, _weight_grads(spanning_model))
        _check_each_copy(ours_by_rank, from_my_tokens)
    assert one_host or not spanning[0][21].any()
    return [[_same(a, b) for a, b in zip(run, reference)] for run in (spanning, ours)] + [bool(ours[0][21].any())]


@pytest.mark.parametrize("one_host", [False, True])  # True: the exchanges of three virtual hosts are empty
def test_virtual_hosts_reproduce_the_spanning_group(tmp_path, one_host):
    for spanning, ours, _ in _spawn(_routed_worker, tmp_path, HOSTS, one_host):
        assert spanning == [True, True, True]  # the CPU exchange is the reference fold
        assert ours == [True, True, True]  # output, input gradient, routing-weight gradient


def test_a_plain_one_host_group_does_not(tmp_path):
    for _, ours, witness in _spawn(_routed_worker, tmp_path, 1, False):
        assert not ours[0] and not ours[1]
        assert witness  # the spanning group's output for that token is zero


def _spy_on_weights():
    """Counts the weight gradients added in FP32 over chunks; checks each weight's way back to its Parameter."""
    import arctic_platform.model.implementations.moe.layers.moe as moe_layers

    chunk_grads, sliced = [], []
    add, run = moe_layers._AddChunkGrad.backward, moe_layers._run_experts_grouped_mm_impl

    def counted_add(ctx, grad):
        chunk_grads.append(grad.dtype)
        return add(ctx, grad)

    def checked_run(w1, w2, w3, *args):
        for weight in (w1, w2, w3):
            param, first = getattr(weight, "_arctic_expert_slice", (None, 0))
            if param is not None:
                assert isinstance(param, nn.Parameter) and param[first].data_ptr() == weight.data_ptr()
                sliced.append(first)
        return run(w1, w2, w3, *args)

    moe_layers._AddChunkGrad.backward = staticmethod(counted_add)
    moe_layers._run_experts_grouped_mm_impl = checked_run
    return chunk_grads, sliced


def _layer_worker(rank, chunk_size, fp32_routed_weighting, checkpoint_chunks):
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu
    from arctic_platform.model.implementations.moe.layers.moe import install_combine_replay

    ucclep = _cpu_ucclep()
    chunk_grads, sliced = _spy_on_weights()
    pairs = [dist.new_group([2 * h, 2 * h + 1]) for h in range(HOSTS)]
    # A placement fitted for the spanning group: the one-host group must follow it, not replace it.
    perm = torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(3)).tolist()
    spec = {"ep_size": WORLD, "layers": {"0": perm}}
    runs = []
    for group, virtual_hosts in ((dist.group.WORLD, 1), (pairs[rank // GPUS], HOSTS)):
        torch.manual_seed(1)
        model = _Stack(2, EXPERTS, fp32_routed_weighting=fp32_routed_weighting)
        full = [block.mlp.experts.w1.detach().clone() for block in model.layers]
        if virtual_hosts == 1:
            spec["layers"]["1"] = list(range(EXPERTS))
        else:
            del spec["layers"]["1"]  # unplaced layers still take the slot order of the virtual hosts
        _shard(model, group, virtual_hosts, spec=spec)
        if not checkpoint_chunks:
            install_combine_replay(model)
        g = torch.Generator().manual_seed(10 + rank)
        num_tokens = 20 + 3 * rank
        x = _wide((1, num_tokens, DIM), g).requires_grad_()
        for ledger in (_HostBuffer.combines, chunk_grads, sliced):
            ledger.clear()
        h = x
        with _integer_histc_on_cpu():  # the router's histc has no CPU integer kernel
            for block in model.layers:
                block.mlp.set_deepep_token_chunk_size(chunk_size)
                block.mlp.checkpoint_dispatch_chunks = checkpoint_chunks
                h = block(h) if checkpoint_chunks else checkpoint(block, h, use_reentrant=False, early_stop=False)
            h.backward(_wide(h.shape, g))
        longest = 20 + 3 * (WORLD - 1 if virtual_hosts == 1 else rank | 1)  # of the ranks in this group
        chunks = 1 if chunk_size is None else -(-longest // chunk_size)
        # Per layer and chunk: forward, dispatch gradient and, unless it replays the folded output, recompute.
        assert _HostBuffer.combines == [DIM] * (virtual_hosts * 2 * chunks * (3 if checkpoint_chunks else 2))
        assert not ucclep._handle_cache and not ucclep._pending_combine_events
        # Three weights in two layers: a chunk's gradients meet in FP32, and every call names its block of experts.
        assert len(chunk_grads) == (0 if chunks == 1 else 6 * chunks * virtual_hosts)
        firsts = [] if virtual_hosts == 1 else [v * PER_RANK for v in range(HOSTS) for _ in range(12 * chunks)]
        assert sorted(sliced) == firsts
        for block, want, row in zip(model.layers, full, (perm, list(range(EXPERTS)))):
            # Every weight row, all distinct, where the exchange looks for its expert.
            w1, g = block.mlp.experts.w1, group.rank()
            stride = (virtual_hosts, group.size(), PER_RANK)
            held = [row[(v * stride[1] + g) * PER_RANK + e] for v in range(stride[0]) for e in range(PER_RANK)]
            assert torch.equal(w1.detach(), want[held].to(BF16))
            slots = block.mlp._to_expert_slots(torch.tensor(held), torch.zeros(EXPERTS))[0]
            assert slots.tolist() == list(range(g * len(held), (g + 1) * len(held)))
            # The export's gather returns the experts in logical order.
            shards = [torch.empty_like(w1, dtype=torch.float32) for _ in range(group.size())]
            dist.all_gather(shards, w1.detach().float(), group=group)
            assert torch.equal(placement.cat_expert_shards(w1, shards), want.to(BF16).float())
        exact = [h.detach(), x.grad]
        for block in model.layers:
            exact += [block.mlp.router.gate.weight.grad, block.mlp.tokens_per_expert]
            exact += [p.grad for p in block.mlp.shared_expert.parameters()]
        runs.append((exact, _weight_grads(model)))
    (spanning, spanning_weights), (ours, our_weights) = runs
    _check_weight_grads(our_weights, spanning_weights, chunked=chunk_size is not None)
    return [_same(a, b) for a, b in zip(ours, spanning, strict=True)]


@pytest.mark.parametrize(
    "chunk_size,fp32_routed_weighting,checkpoint_chunks", [(None, False, False), (16, True, False), (16, False, True)]
)
def test_a_checkpointed_stack_is_bit_identical(tmp_path, chunk_size, fp32_routed_weighting, checkpoint_chunks):
    for same in _spawn(_layer_worker, tmp_path, chunk_size, fp32_routed_weighting, checkpoint_chunks):
        assert all(same), same


# --- pieces ---------------------------------------------------------------------------------------------------------


def test_each_level_rounds_and_orders_as_the_reference():
    g = torch.Generator().manual_seed(0)
    partials = _wide((512, HOSTS, DIM), g)
    partials[::7, 1] = -0.0
    partials[::14] = -0.0
    partials[1::7, 0] = 2.0**20
    partials[1::7, 2] = -(2.0**20)
    folded = token_combine.fold_hosts(partials.unbind(1))
    tokens = torch.arange(512).repeat_interleave(HOSTS)
    experts = torch.arange(HOSTS).repeat(512)
    want = _reference_fold(partials.flatten(0, 1), tokens, experts, 512, 1, 1, HOSTS)
    assert _same(folded, want)
    assert not _bits(folded[::14]).any()  # -0 + -0 from +0 is +0
    assert not _same(token_combine.fold_hosts(partials.flip(1).unbind(1)), want)


def _trace_launches():
    """Every collective launch, named by its kind and by the dispatch, in launch order, whose handle it uses."""
    trace, handles = [], []
    dispatch, combine = _HostBuffer.dispatch, _HostBuffer.combine

    def number(handle):
        return next(i for i, known in enumerate(handles) if known is handle)

    def traced_dispatch(self, *args, handle=None, **kwargs):
        out = dispatch(self, *args, handle=handle, **kwargs)
        if handle is None:
            handles.append(out[4])
        trace.append(("dispatch" if handle is None else "output grad", number(out[4])))
        return out

    def traced_combine(self, *args, handle, topk_weights=None, **kwargs):
        trace.append(("combine" if topk_weights is None else "input grad", number(handle)))
        return combine(self, *args, handle=handle, topk_weights=topk_weights, **kwargs)

    _HostBuffer.dispatch, _HostBuffer.combine = traced_dispatch, traced_combine
    return trace


def _launch_worker(rank, chunk_size, detached_host, receivers, only_weights):
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu
    from arctic_platform.model.implementations.moe.layers.moe import install_combine_replay

    ucclep = _cpu_ucclep()
    moe_layers = importlib.import_module("arctic_platform.model.implementations.moe.layers.moe")
    ranks = moe_layers.HOST_RANKS = dist.get_world_size()
    if receivers > 1:
        # debug.full_determinism's fold: for a rank without rows, zeros outside any graph.
        from arctic_platform.model.implementations.debug.token_combine import fixed_order_sum_rows_by_token

        ucclep.sum_rows_by_token = functools.partial(fixed_order_sum_rows_by_token, top_k=TOPK)
    trace = _trace_launches()
    model = _shard(_Stack(1, EXPERTS), dist.group.WORLD, HOSTS)
    install_combine_replay(model)
    moe = model.layers[0].mlp
    moe.set_deepep_token_chunk_size(chunk_size)
    # Experts of the first ranks only, so the others never receive a row. With one, the others' tokens skip host 2.
    per = EXPERTS // (ranks * HOSTS)
    owned = [e for e in range(EXPERTS) if e // per % ranks < receivers]
    if receivers == 1 and rank:
        owned = [e for e in owned if e // per // ranks != 2]
    g = torch.Generator().manual_seed(rank)
    routed = torch.stack([torch.tensor(owned)[torch.randperm(len(owned), generator=g)[:TOPK]] for _ in range(20)])
    received, run = [], moe._run_local_routed_experts
    waited, wait = [], ucclep.HostExchanges.wait_output_grad

    def counted_wait(self, host):
        if self.output_events[host] is not None:
            waited.append(host)
        wait(self, host)

    ucclep.HostExchanges.wait_output_grad = counted_wait

    def experts(rows, *args):
        out = run(rows, *args)
        received.append(rows.shape[0])
        # On rank 0, one virtual host's rows get no gradient at all.
        return out.detach() if rank == 0 and (len(received) - 1) % HOSTS == detached_host else out

    moe._run_local_routed_experts = experts
    x = _wide((1, 20, DIM), g).requires_grad_(not only_weights)
    moe.router.requires_grad_(not only_weights)
    with _integer_histc_on_cpu():
        out = checkpoint(moe, x, routed[None], use_reentrant=False, early_stop=False)
        out.backward(torch.ones_like(out))
    assert (sum(received) == 0) == (rank >= receivers)
    for grad in (x.grad, moe.router.gate.weight.grad):
        assert grad is None if only_weights else torch.isfinite(grad).all()
    grads = [weight.grad for weight in moe.experts.parameters()]
    if rank < receivers:
        assert all(torch.isfinite(grad).all() and grad.any() for grad in grads)
    else:  # no rows on any virtual host: zeros, so that the optimizer sees every weight; the other fold has no edge
        assert all(grad is None if receivers > 1 else not grad.any() for grad in grads)
    assert not ucclep._handle_cache and not ucclep._pending_combine_events
    return trace, waited


@pytest.mark.parametrize(
    "chunk_size,detached_host,receivers,only_weights,ranks",
    [(None, None, 1, False, 2), (16, None, 1, False, 2), (None, 1, 1, False, 2)]
    + [(None, None, 2, False, 8), (None, None, 2, True, 8)],
)
def test_every_rank_launches_the_same_exchanges_in_the_same_order(
    tmp_path, chunk_size, detached_host, receivers, only_weights, ranks
):
    """Also a rank that receives no rows, one whose tokens skip a virtual host, one without a host's gradient, and a
    layer in which only the experts' weights have a gradient, as above frozen layers."""
    chunks = 1 if chunk_size is None else 2
    first = [HOSTS * c for c in range(2 * chunks)]  # of each chunk's dispatches, in forward and then in recompute
    forward = [("dispatch", 0), ("dispatch", 1), ("combine", 0), ("dispatch", 2), ("combine", 1)]
    forward += [("dispatch", 3), ("combine", 2), ("combine", 3)]
    want = [(kind, c + v) for c in first[:chunks] for kind, v in forward]
    want += [("dispatch", c + v) for c in first[chunks:] for v in range(HOSTS)]
    for c in reversed(first[:chunks]):
        # The hosts' backward runs last host first, so its rows are sent first.
        want += [("output grad", c + v) for v in reversed(range(HOSTS))]
        want += [] if only_weights else [("input grad", c + v) for v in range(HOSTS)]
    for trace, waited in _spawn(
        _launch_worker, tmp_path, chunk_size, detached_host, receivers, only_weights, world=ranks
    ):
        assert trace == want
        # Each host's rows are waited for once, also where nothing reads them.
        assert sorted(waited) == sorted(list(range(HOSTS)) * chunks)
        if detached_host is None and receivers == 1:
            assert waited == list(reversed(range(HOSTS))) * chunks


def _one_host_worker(rank):
    import arctic_platform.model.implementations.moe.layers.moe as moe_layers
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu

    ucclep = _cpu_ucclep()
    trace, routed = [], []

    def refused(*args, **kwargs):
        raise AssertionError("one virtual host took the virtual hosts' path")

    for owner, name in (
        (moe_layers.MoE, "_run_virtual_host_experts"),
        (moe_layers, "_split_hosts"),
        (ucclep, "HostExchanges"),
        (ucclep, "fold_hosts"),
    ):
        assert hasattr(owner, name)
        setattr(owner, name, refused)
    for name in ("get_dispatch_layout", "dispatch", "combine"):
        original = getattr(_HostBuffer, name)

        def traced(self, *args, _name=name, _original=original, **kwargs):
            trace.append(_name + ("_cached" if _name == "dispatch" and kwargs.get("handle") is not None else ""))
            if _name == "get_dispatch_layout":
                routed.append(kwargs["topk_idx"].clone())
            return _original(self, *args, **kwargs)

        setattr(_HostBuffer, name, traced)

    model = _shard(_Stack(1, EXPERTS), dist.group.WORLD, 1)  # as configured: configure_virtual_hosts(1), then placed
    moe = model.layers[0].mlp
    assert moe.virtual_hosts == 1 and moe.expert_slot is None and moe.slot_expert is None
    natural = _Stack(1, EXPERTS).layers[0].mlp.experts.w1[rank * EXPERTS // 2 : (rank + 1) * EXPERTS // 2]
    assert torch.equal(moe.experts.w1, natural.to(BF16))
    moe_layers.install_combine_replay(model)
    chosen = []
    moe.router.register_forward_hook(lambda module, args, out: chosen.append(out[1].clone()))
    x = _wide((1, 20, DIM), torch.Generator().manual_seed(rank)).requires_grad_()
    with _integer_histc_on_cpu():
        out = checkpoint(model.layers[0], x, use_reentrant=False, early_stop=False)
        out.backward(torch.ones_like(out))
    assert all(torch.equal(sent, picked) for sent, picked in zip(routed, chosen, strict=True))
    return trace


def test_one_virtual_host_is_the_ordinary_exchange(tmp_path):
    """One exchange on the router's own choices and the natural placement; nothing masked, split or folded."""
    forward, recompute = ["get_dispatch_layout", "dispatch", "combine"], ["get_dispatch_layout", "dispatch"]
    backward = ["dispatch_cached", "combine"]
    for trace in _spawn(_one_host_worker, tmp_path, world=2):
        assert trace == forward + recompute + backward


def _aborted_worker(rank, aborted_call):
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu
    from arctic_platform.model.implementations.moe.layers.moe import install_combine_replay

    ucclep = _cpu_ucclep()
    pairs = [dist.new_group([2 * h, 2 * h + 1]) for h in range(HOSTS)]
    model = _shard(_Stack(1, EXPERTS), pairs[rank // GPUS], HOSTS)
    install_combine_replay(model)
    moe = model.layers[0].mlp
    run, calls, exchanges = moe._run_local_routed_experts, [], []
    init = ucclep.HostExchanges.__init__

    def tracked(self, hosts):
        init(self, hosts)
        exchanges.append(weakref.ref(self))

    ucclep.HostExchanges.__init__ = tracked

    def aborting(*args):
        calls.append(1)
        if len(calls) == aborted_call:
            raise RuntimeError("aborted experts")
        return run(*args)

    def step():
        x = _wide((1, 20, DIM), torch.Generator().manual_seed(rank)).requires_grad_()
        with _integer_histc_on_cpu():
            out = checkpoint(model.layers[0], x, use_reentrant=False, early_stop=False)
            out.backward(torch.ones_like(out))
        return out.detach(), x.grad

    want = step()
    moe._run_local_routed_experts = aborting
    try:
        step()
    except RuntimeError as error:
        assert "aborted experts" in str(error)
    else:
        raise AssertionError("the step ran to its end")
    queued = len(ucclep._pending_combine_events)
    # Autograd's queue keeps the nodes a failed backward did not reach until the next backward, any backward.
    torch.ones(1, requires_grad=True).sum().backward()
    gc.collect()
    left = len(ucclep._handle_cache), len(ucclep._pending_dispatch_events), queued
    left += (sum(ref() is not None for ref in exchanges),)
    return left, [_same(a, b) for a, b in zip(step(), want)]


@pytest.mark.parametrize("aborted_call", [3, HOSTS + 3])  # in the forward, in its recompute
def test_an_aborted_call_leaves_nothing_behind(tmp_path, aborted_call):
    for left, same in _spawn(_aborted_worker, tmp_path, aborted_call):
        assert left == (0, 0, 0, 0)  # handles, dispatch and combine events, exchanges of any graph
        assert same == [True, True]


def test_slots_interleave_the_spanning_ranks():
    # Rank g of 8 holds the 9 experts each of ranks g, g + 8, g + 16, g + 24 of 32.
    slots = placement.virtual_host_slots(288, 8, 4)
    assert sorted(slots) == list(range(288))
    assert all(slots[g * 36 + v * 9 + e] == (v * 8 + g) * 9 + e for g in range(8) for v in range(4) for e in range(9))
    with pytest.raises(ValueError, match="do not split"):
        placement.virtual_host_slots(288, 8, 5)


def test_unsupported_combinations_are_refused(monkeypatch):
    from arctic_platform.model.implementations.moe import expert_replicas
    from arctic_platform.model.implementations.moe import ultraep_replicas

    moe, group = _Stack(1, EXPERTS).layers[0].mlp, types.SimpleNamespace(size=lambda: 8)
    moe.set_virtual_hosts(4, group)
    moe.set_use_sonicmoe(True)
    with pytest.raises(NotImplementedError, match="SonicMoE"):
        moe.set_virtual_hosts(4, group)
    moe.set_virtual_hosts(1, group)  # off: nothing to refuse
    moe.set_use_sonicmoe(False)
    for module, name in ((expert_replicas, "replica_spares"), (ultraep_replicas, "ultraep_spares")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, lambda: 1)
            with pytest.raises(NotImplementedError, match="owner"):
                moe.set_virtual_hosts(4, group)
    moe.experts.fp8_block_size = 128
    with pytest.raises(NotImplementedError, match="BF16"):
        moe.set_virtual_hosts(4, group)
    moe.experts.fp8_block_size = None
    # Hosts of another size round elsewhere; five hosts do not divide the experts.
    for hosts, ranks in ((8, 4), (2, 16), (5, 8)):
        with pytest.raises(ValueError, match="do not fit"):
            moe.set_virtual_hosts(hosts, types.SimpleNamespace(size=lambda: ranks))
    moe.set_ep_comm_backend("deepep")
    with pytest.raises(NotImplementedError, match="uccl"):
        moe.set_virtual_hosts(4, group)
    monkeypatch.setattr(placement, "_virtual_hosts", 4)
    with pytest.raises(NotImplementedError, match="MoE layers"):
        placement.apply_expert_placement(nn.Linear(2, 2))


def test_the_aligned_forward_is_refused():
    from arctic_platform.model.implementations.vllm_aligned.glm5_next import apply_vllm_aligned_glm5_next

    model = _Stack(1, EXPERTS)
    model.layers[0].mlp.set_virtual_hosts(4, types.SimpleNamespace(size=lambda: 8))
    with pytest.raises(NotImplementedError, match="no virtual hosts"):
        apply_vllm_aligned_glm5_next(model, token_chunk_size=16)


def _fp32_rows_worker(rank):
    _cpu_ucclep()
    trace = _trace_launches()
    moe = _shard(_Stack(1, EXPERTS), dist.group.WORLD, HOSTS).layers[0].mlp
    try:
        moe._run_deepep_routed_experts(
            torch.zeros(2, DIM), torch.zeros(2, TOPK, dtype=torch.long), torch.ones(2, TOPK)
        )
    except NotImplementedError as error:
        return "BF16 rows" in str(error) and not trace


def test_rows_wider_than_bf16_are_refused_before_any_exchange(tmp_path):
    assert _spawn(_fp32_rows_worker, tmp_path, world=2) == [True, True]


# --- one expert's rows, whatever shares the call --------------------------------------------------------------------


def _grouped_run(weights, counts, x, scores, grad, weighted_down):
    from arctic_platform.model.implementations.moe.layers.moe import _run_experts_grouped_mm_impl
    from arctic_platform.model.implementations.moe.routing_weights import apply_routing_weights

    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()
    local = [w.clone().requires_grad_() for w in weights]
    counts = torch.tensor(counts, device=x.device)
    if weighted_down:
        out = _run_experts_grouped_mm_impl(*local, x, counts, None, scores)
    else:
        out = apply_routing_weights(_run_experts_grouped_mm_impl(*local, x, counts), scores)
    out.backward(grad)
    return out.detach(), x.grad, scores.grad


def _check_row_neutral(device, dim, ffn, rows_per_expert, weighted_down):
    """The same bits for a row in a call of 36 experts and of 9, and with all or a quarter of its expert's rows."""
    g = torch.Generator().manual_seed(0)
    shapes = ((36, ffn, dim), (36, dim, ffn), (36, ffn, dim))
    weights = [torch.randn(shape, generator=g).mul(0.05).to(device, BF16) for shape in shapes]
    counts = torch.randint(0, rows_per_expert, (36,), generator=g)
    counts[[3, 20]] = torch.tensor([0, 1])
    ends = torch.cumsum(counts, 0).tolist()
    total = int(counts.sum())
    x, grad = _wide((total, dim), g).to(device), _wide((total, dim), g).to(device)
    scores = torch.rand(total, generator=g).to(device)
    full = _grouped_run(weights, counts.tolist(), x, scores, grad, weighted_down)
    for host in range(4):
        few = slice(9 * host, 9 * host + 9)
        # A quarter of each expert's rows, as when four copies share the tokens, then all of them.
        for part in (4, 1):
            kept = [torch.arange(end - count, end, part) for end, count in zip(ends[few], counts[few].tolist())]
            index = torch.cat(kept).to(device)
            rows = x[index], scores[index], grad[index]
            got = _grouped_run([w[few] for w in weights], [len(k) for k in kept], *rows, weighted_down)
            for a, b in zip(got, full):
                assert _same(a, b[index]), (host, part)


def test_an_experts_rows_do_not_depend_on_the_rest_of_the_call_cpu():
    enabled = torch.backends.mkldnn.set_flags(False)
    try:
        _check_row_neutral("cpu", 64, 48, 40, weighted_down=False)
    finally:
        torch.backends.mkldnn.set_flags(*enabled)


@pytest.mark.integration
@pytest.mark.gpu_serial
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("weighted_down", [False, True])
@pytest.mark.parametrize("dim,ffn,rows_per_expert", [(4096, 2048, 3000), (4096, 2048, 40), (4096, 1408, 700)])
def test_an_experts_rows_do_not_depend_on_the_rest_of_the_call_cuda(dim, ffn, rows_per_expert, weighted_down):
    _check_row_neutral("cuda", dim, ffn, rows_per_expert, weighted_down)


def _cuda_routed_worker(rank):
    ours = _routed_case(rank, dist.group.WORLD, HOSTS, 512, 288, "cuda")[1]
    reference, _ = _reference_case(rank, 512, 288, 32, "cuda")
    return [_same(a, b) for a, b in zip(ours, reference, strict=True)]


@pytest.mark.integration
@pytest.mark.gpu_serial
@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs one host of 8 GPUs")
def test_virtual_hosts_through_the_intranode_kernels(tmp_path):
    pytest.importorskip("uccl")
    for same in _spawn(_cuda_routed_worker, tmp_path, world=8):
        assert same == [True, True, True]
