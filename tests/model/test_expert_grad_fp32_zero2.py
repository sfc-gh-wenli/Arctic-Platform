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
"""FP32 expert weight gradients from the experts' own backward to ZeRO-2's FP32 partition.

Eight gloo ranks run a checkpointed MoE layer, DeepSpeed ZeRO-2 and the request gradient accumulator. ``split``: four
expert groups of two ranks, so every expert has four copies that see different rows. ``unsplit``: one expert group of
eight, whose single owner of an expert sees all its rows. Both see the same tokens and output gradients. A row's
products do not depend on the rank that computes them, so the expert weight gradients of both are FP32 sums of the same
products. (Groups of other sizes round the layer's output differently, hence one layer and a given gradient there.)"""

import os
import types
from datetime import timedelta
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from arctic_platform.common import request_gradient_accumulator as accumulation
from arctic_platform.model.implementations.moe import expert_grad_fp32

from . import test_expert_placement as exchange
from .test_expert_grad_fp32 import _watch

pytest.importorskip("deepspeed")

WORLD, COPIES, EXPERTS, TOPK, DIM, FFN = 8, 4, 32, 8, 32, 48
SPLIT_EP = WORLD // COPIES
NAMES = ("w1", "w2", "w3")
PACKS, LR = 5, 1e-3
UNUSED = 13  # an expert no token ever chooses
IDLE_PACK = 1  # split rank 7 and unsplit rank 5 receive no row of this pack
# An expert weight holds 6144 elements on an unsplit rank and 24576 on a split one; dense weights at most 1536.
SMALL, LARGE = 4000, 1 << 20
IN_TURN = ("F0 B0 F1 B1 F2 B2", "F3 B3 F4 B4")
OUTSTANDING = ("F0 F1 B0 B1 F2 B2", "F3 F4 B3 B4")


def _scenario(split=True, fp32=True, bucket=SMALL, chunk=16, requests=IN_TURN, inject=False):
    return dict(split=split, fp32=fp32, bucket=bucket, chunk=chunk, requests=requests, inject=inject)


SCENARIOS = dict(
    unsplit=_scenario(split=False),
    oversized=_scenario(),
    bucketed=_scenario(bucket=LARGE),
    unchunked=_scenario(chunk=None),
    small_chunks=_scenario(chunk=8),
    outstanding=_scenario(requests=OUTSTANDING),
    bf16=_scenario(fp32=False),
    bf16_bucketed=_scenario(fp32=False, bucket=LARGE),
    inject_fp32=_scenario(inject=True),
    inject_fp32_bucketed=_scenario(inject=True, bucket=LARGE),
    inject_bf16=_scenario(inject=True, fp32=False),
    inject_bf16_bucketed=_scenario(inject=True, fp32=False, bucket=LARGE),
)
SPLIT_FP32 = ["oversized", "bucketed", "unchunked", "small_chunks", "outstanding"]


def _exchange():
    """``test_expert_placement``'s dispatch and combine for BF16 rows: gloo carries them in FP32, which is exact."""

    def dispatch(x, *args, **kwargs):
        return exchange._fake_dispatch(x.float(), *args, **kwargs)

    def finalize(pending):
        rows, counts, state = exchange._fake_finalize(pending)
        return rows.bfloat16(), counts, state

    def combine(rows, state):
        return exchange._fake_combine(rows.float(), state).bfloat16()

    return types.SimpleNamespace(
        dispatch_tokens_async=dispatch,
        finalize_dispatch_tokens=finalize,
        combine_tokens=combine,
        sync_combine=lambda: None,
    )


def _row_neutral_cpu_matmul():
    """CPU GEMMs may round a row by how many rows share the call, which differs between the groups: oneDNN's BF16 one,
    and MKL's FP32 one for a few rows. BF16 takes the native kernel here and FP32 calls are padded."""
    torch.backends.mkldnn.set_flags(False)
    matmul = torch.Tensor.__matmul__

    def padded(a, b):
        if a.dtype != torch.float32 or a.ndim != 2 or a.requires_grad:
            return matmul(a, b)
        return matmul(torch.cat([a, a.new_zeros(8, a.shape[1])]), b)[: a.shape[0]]

    torch.Tensor.__matmul__ = padded


def _wide(shape, generator):
    """BF16 values over a wide range of magnitudes."""
    return (torch.randn(shape, generator=generator) * 10 ** (3 * torch.rand(shape, generator=generator) - 1.5)).to(
        torch.bfloat16
    )


class _Net(nn.Module):
    """A checkpointed MoE block under given routes; the loss's gradient at the output is ``cotangent``."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, x, routes, cotangent):
        def run(h):
            return h + self.mlp(h, routed_experts=routes)

        x = checkpoint(run, x, use_reentrant=False, early_stop=False)
        return (x.float() * cotangent.float()).sum()


def _routes(pack, rank, tokens, generator):
    """Distinct experts per token. In ``IDLE_PACK`` the last two ranks choose only experts that the first of them holds
    in the split run, and nobody those of unsplit rank 5."""
    allowed = [e for e in range(EXPERTS) if e != UNUSED]
    if pack == IDLE_PACK:
        allowed = [e for e in allowed if e // (EXPERTS // WORLD) != 5]
        if rank // SPLIT_EP == COPIES - 1:
            allowed = [e for e in allowed if e // (EXPERTS // SPLIT_EP) == 0]
    ids = torch.tensor(allowed)
    return torch.stack([ids[torch.randperm(len(ids), generator=generator)[:TOPK]] for _ in range(tokens)])[None]


def _tokens(pack, rank):
    """Around one chunk of 16, so that chunk counts differ between copies in one call and between calls of one copy."""
    return 12 + 3 * ((rank + pack) % 5)


def _inputs(pack, rank):
    generator = torch.Generator().manual_seed(100 * pack + rank)
    tokens = _tokens(pack, rank)
    x, cotangent = (_wide((1, tokens, DIM), generator) for _ in range(2))
    return x, _routes(pack, rank, tokens, generator), cotangent


def _injection(rank):
    """One token per rank through experts 0 to 7. Output gradients: 1 and 2**-8 on the first copy, -1 on the second."""
    value = {0: 1.0, 1: 2.0**-8, 2: -1.0}.get(rank, 0.0)
    ones = torch.ones(1, 1, DIM, dtype=torch.bfloat16)
    return ones, torch.arange(TOPK).view(1, 1, TOPK), ones * value


def _engine(scenario, rank):
    from deepspeed.utils import groups

    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.model.implementations.moe.deepspeed_integration import patch_deepspeed_moe_detection
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.implementations.moe.layers.moe import MoEArgs

    ep = SPLIT_EP if scenario["split"] else WORLD
    name = f"ep_size_{ep}"
    fields = dict(num_experts=EXPERTS, top_k=TOPK, num_shared_experts=1, use_grouped_mm=True, load_balance_coeff=None)
    fields |= dict(score_before_experts=False, route_norm=True, fp32_routed_weighting=True)
    mlp = MoE(MoEArgs(**fields), dim=DIM, hidden_dim=FFN)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for param in mlp.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.3)
        if scenario["inject"]:
            # Every factor is a power of two: scores 1/8, gate 16 (there silu is the identity in BF16), up 1,
            # hidden 16.
            mlp.router.gate.weight.zero_()
            mlp.experts.w1.fill_(0.5)
            mlp.experts.w3.fill_(1 / 32)
            mlp.experts.w2.fill_(1.0)
    mlp.set_ep_comm_backend("deepep")
    mlp.set_deepep_token_chunk_size(scenario["chunk"])
    mlp.experts._ep_group = groups._get_expert_parallel_group(name)
    for weight in NAMES:
        shard = getattr(mlp.experts, weight).data.chunk(ep)[rank % ep].clone()
        setattr(mlp.experts, weight, nn.Parameter(shard))
        param = getattr(mlp.experts, weight)
        param.allreduce, param.group_name = False, name
    mlp.to(torch.bfloat16)
    patch_deepspeed_moe_detection()
    bucket = scenario["bucket"]
    zero = {"stage": 2, "reduce_bucket_size": bucket, "allgather_bucket_size": bucket}
    # Clipping off (left out, it is 1.0): a step then depends on its own weight's gradient alone.
    spec = TrainingEngineSpec(
        world_size=WORLD, gradient_clipping=0.0, fp32_masters=True, ds_overrides={"zero_optimization": zero}
    )
    settings = OptimizerSettings(name="torch_adamw", lr=LR)
    engine, _, _ = initialize_training_engine(
        _Net(mlp), build_deepspeed_config(spec), optimizer=settings, ep_size=ep, mpu=None, model_path="", rank=rank
    )
    return engine, mlp


def _run(scenario, rank):
    from deepspeed.utils import safe_get_full_fp32_param
    from deepspeed.utils import safe_get_full_grad

    env = {accumulation.ENV: "host", expert_grad_fp32.ENV: str(int(scenario["fp32"]))}
    host = mock.patch.object(accumulation, "_host_name", lambda: f"host{rank // SPLIT_EP}")
    scales, pack_scales, rows, now = {}, {}, {}, {}
    near_autograd, staged, nodes = [], {}, []  # nodes: only kept alive
    add = expert_grad_fp32.Fp32GradSink.add

    def spy(sink, grad_out, inputs, saved_counts):
        """Sums |grad_out| * |input| per weight element, the scale of FP32 summation error, and counts rows."""
        scale = pack_scales.setdefault(id(sink.param), torch.zeros(sink.param.shape, dtype=torch.float64))
        start = 0
        for expert, count in enumerate(sink.counts, sink.first_expert):
            span = slice(start, start + count)
            scale[expert] += grad_out[span].double().abs().t() @ inputs[span].double().abs()
            start += count
        rows[now["pack"]] = rows.get(now["pack"], 0) + start
        return add(sink, grad_out, inputs, saved_counts)

    def compare(grad, param):
        """On this copy and pack: autograd's gradient is the same sums rounded to BF16, once per expert call and once
        for the chunks' total, each by at most 2**-8 of a partial sum or half of BF16's smallest number, 2**-133."""
        scale = pack_scales.pop(id(param))
        scales[id(param)] = scales.get(id(param), 0) + scale
        error = (getattr(param, accumulation.FP32_GRAD_ATTR).double() - grad.double()).abs()
        near_autograd.append(bool((error <= 2.0**-7 * scale + 2.0**-20 * scale + 2.0**-131).all()))

    stage_slices = accumulation.RequestGradientAccumulator._stage_slices

    def watched(accumulator, chunk, sources, outputs):
        """Per exchange of a weight larger than the bucket: the elements and owner flags of its slices, their dtypes,
        and whether the FP32 gradient still exists once they are staged."""
        stage_slices(accumulator, chunk, sources, outputs)
        for param in accumulator.optimizer.extra_large_param_to_reduce.values():
            if getattr(param, "allreduce", True) is False:
                kept = hasattr(param, accumulation.FP32_GRAD_ATTR)
                slices = [(source.numel(), out is not None) for source, out in zip(sources, outputs, strict=True)]
                staged.setdefault((now["pack"], id(param)), []).append((slices, {s.dtype for s in sources}, kept))

    watch = mock.patch.object(accumulation.RequestGradientAccumulator, "_stage_slices", watched)
    with mock.patch.dict(os.environ, env), host, watch, mock.patch.object(expert_grad_fp32.Fp32GradSink, "add", spy):
        engine, mlp = _engine(scenario, rank)
        accumulator = engine.optimizer.step.__self__  # it wraps the optimizer's methods
        accumulator.auto_drain = False
        params = dict(engine.module.named_parameters())
        if scenario["fp32"]:
            for name, param in params.items():
                if ".experts." in name:
                    nodes.append(_watch(param, lambda grad, param=param: compare(grad, param)))
        initial = {name: safe_get_full_fp32_param(param).clone() for name, param in params.items()}
        losses, calls = {}, []
        for request in ("F0 B0",) if scenario["inject"] else scenario["requests"]:
            for step in request.split():
                pack = now["pack"] = int(step[1:])
                engine.set_gradient_accumulation_boundary(False)
                if step[0] == "F":
                    inputs = _injection(rank) if scenario["inject"] else _inputs(pack, rank)
                    losses[pack] = engine(*inputs)
                    continue
                engine.backward(losses.pop(pack))
                assert not any(hasattr(p, accumulation.FP32_GRAD_ATTR) for p in params.values())  # consumed
            calls.append(accumulator.calls)
            accumulator.drain()
        grads = {name: safe_get_full_grad(param).clone() for name, param in params.items()}
        engine.set_gradient_accumulation_boundary(True)
        engine.step()
        masters = {name: safe_get_full_fp32_param(param).clone() for name, param in params.items()}
    held = mlp.experts.w1.shape[0]
    first = rank % (EXPERTS // held)
    return dict(
        ids=torch.arange(first * held, (first + 1) * held),
        grads=grads,
        initial=initial,
        masters=masters,
        scales={name: scales[id(param)] for name, param in params.items() if id(param) in scales},
        rows=rows,
        near_autograd=near_autograd,
        staged=list(staged.values()),
        calls=calls,
        step_eps=engine.optimizer.param_groups[0]["eps"],
        expert_elements=mlp.experts.w1.numel(),
    )


def _worker(rank, root):
    import deepspeed
    from deepspeed.utils import groups

    import arctic_platform.model.implementations.moe.layers.moe as moe_layers
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu

    torch.set_num_threads(1)
    _row_neutral_cpu_matmul()
    moe_layers.get_ep_comm_module = lambda backend: _exchange()
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(WORLD))
    dist.init_process_group(
        "gloo", store=dist.FileStore(f"{root}/store", WORLD), rank=rank, world_size=WORLD, timeout=timedelta(minutes=2)
    )
    try:
        deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
        for size in (SPLIT_EP, WORLD):
            groups._create_expert_and_data_parallel(size)
        with _integer_histc_on_cpu():
            for name, scenario in SCENARIOS.items():
                torch.save(_run(scenario, rank), f"{root}/{name}.{rank}")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("expert_grad_fp32_accumulated")
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        torch.multiprocessing.spawn(_worker, args=(str(root),), nprocs=WORLD, join=True)
    return {name: [torch.load(root / f"{name}.{rank}") for rank in range(WORLD)] for name in SCENARIOS}


def _by_expert(ranks, field, *, add=False):
    """Every expert weight as ``[logical expert, ...]``; the copies must agree, or are added."""
    out = {}
    for name in (name for name in ranks[0][field] if ".experts." in name):
        shape = ranks[0][field][name].shape[1:]
        whole = torch.full((EXPERTS, *shape), 0.0 if add else torch.nan, dtype=ranks[0][field][name].dtype)
        for result in ranks:
            if add:
                whole[result["ids"]] += result[field][name]
                continue
            known = whole[result["ids"]]
            assert (known.isnan() | (known == result[field][name])).all(), f"copies of {name} differ"
            whole[result["ids"]] = result[field][name]
        assert not whole.isnan().any()
        out[name] = whole
    assert len(out) == 3
    return out


def _bounds(unsplit):
    """How far two FP32 sums of the same terms may lie apart: 2 (N - 1) 2**-24 times the sum of the terms' magnitudes.
    An expert has at most one term per token; joining expert calls, copies and packs adds zeros and partial sums, one
    per chunk, copy and pack at most. ZeRO divides every term by the eight data-parallel ranks, exactly.
    """
    tokens = sum(_tokens(pack, rank) for rank in range(WORLD) for pack in range(PACKS))
    terms = tokens + PACKS * WORLD * (3 + 1)
    return {
        name: 2 * terms * 2.0**-24 * scale / WORLD for name, scale in _by_expert(unsplit, "scales", add=True).items()
    }


def test_the_scenarios_cover_what_they_name(runs):
    split, unsplit = runs["oversized"], runs["unsplit"]
    assert split[0]["expert_elements"] == 4 * unsplit[0]["expert_elements"] == 24576
    assert SMALL < unsplit[0]["expert_elements"] and 3 * split[0]["expert_elements"] < LARGE
    assert [result["calls"] for result in split] == [[3, 2]] * WORLD
    assert split[7]["rows"][IDLE_PACK] == 0 and unsplit[5]["rows"][IDLE_PACK] == 0
    assert split[6]["rows"][IDLE_PACK] > 0 and split[7]["rows"][0] > 0


@pytest.mark.parametrize("name", ["oversized", "unchunked", "small_chunks", "outstanding", "bf16"])
def test_dense_gradients_are_the_unsplit_runs(runs, name):
    """What the comparison of the expert gradients stands on: the router's and the shared expert's are bit-equal. (The
    order of gloo's sums over a host depends on a value's place in the bucket, so these runs have equal buckets.)"""
    for ours, reference in zip(runs[name], runs["unsplit"]):
        for param, grad in reference["grads"].items():
            if ".experts." not in param:
                assert grad.dtype == torch.float32 and torch.equal(ours["grads"][param], grad), param


@pytest.mark.parametrize("chunk, counts", [(16, {1, 2}), (8, {2, 3})])
def test_the_runs_mix_chunk_counts(chunk, counts):
    """The count is agreed within an expert group. Both differences below occur in the chunked split runs."""
    ep = SPLIT_EP
    agreed = [
        [max(-(-_tokens(pack, rank) // chunk) for rank in range(first, first + ep)) for first in range(0, WORLD, ep)]
        for pack in range(PACKS)
    ]
    assert any(set(copies) == counts for copies in agreed)  # in one call
    assert all(set(calls) == counts for calls in zip(*agreed))  # of one copy over the calls


@pytest.mark.parametrize("name", SPLIT_FP32)
def test_split_gradients_are_the_unsplit_ones_to_fp32_accuracy(runs, name):
    ours, reference = _by_expert(runs[name], "grads"), _by_expert(runs["unsplit"], "grads")
    bounds = _bounds(runs["unsplit"])
    for param, grad in reference.items():
        assert grad.dtype == ours[param].dtype == torch.float32
        assert ((ours[param].double() - grad.double()).abs() <= bounds[param]).all(), param
        assert (grad[UNUSED] == 0).all() and (ours[param][UNUSED] == 0).all()
        used = torch.arange(EXPERTS) != UNUSED
        assert (grad[used].flatten(1).abs().sum(1) > 0).all()


@pytest.mark.parametrize("name", ["bf16", "bf16_bucketed"])
def test_bf16_gradients_miss_that_bound(runs, name):
    ours, reference = _by_expert(runs[name], "grads"), _by_expert(runs["unsplit"], "grads")
    bounds = _bounds(runs["unsplit"])
    for param, grad in reference.items():
        assert ((ours[param].double() - grad.double()).abs() > bounds[param]).double().mean() > 0.5, param


@pytest.mark.parametrize("name", SPLIT_FP32)
def test_masters_after_the_step(runs, name):
    """AdamW's first step moves a weight by ``f(g) = lr g / (|g| + eps)``, which grows with ``g``: gradients within a
    bound ``d`` of ``g`` give steps at most ``f(g + d) - f(g - d)`` apart. FP32 rounds the step and the new weight."""
    unsplit = runs["unsplit"]
    bounds, eps = _bounds(unsplit), unsplit[0]["step_eps"]
    grads, initial = _by_expert(unsplit, "grads"), _by_expert(unsplit, "initial")
    ours, reference = _by_expert(runs[name], "masters"), _by_expert(unsplit, "masters")

    def step(grad):
        return LR * grad / (grad.abs() + eps)

    for param, master in reference.items():
        assert master.dtype == torch.float32
        grad, bound = grads[param].double(), bounds[param]
        rounding = 2.0**-20 * LR + 2.0**-23 * master.double().abs()
        # The formula is the optimizer's: it gives the unsplit masters.
        assert ((initial[param].double() - step(grad) - master.double()).abs() <= rounding).all(), param
        limit = step(grad + bound) - step(grad - bound) + 2 * rounding
        assert ((ours[param].double() - master.double()).abs() <= limit).all(), param
        assert not torch.equal(master, initial[param])


def test_outstanding_packs_give_the_bits_of_packs_in_turn(runs):
    """F0 F1 B0 B1: neither pack's FP32 gradients reach the other's."""
    for ours, reference in zip(runs["outstanding"], runs["oversized"]):
        for field in ("grads", "masters"):
            for param, value in reference[field].items():
                assert torch.equal(ours[field][param], value), (field, param)


@pytest.mark.parametrize("bucketed", ["", "_bucketed"])
def test_a_small_gradient_beside_cancelling_copies_reaches_the_partition(runs, bucketed):
    """1 + 2**-8 on one copy, -1 on another. The units are the other factors of each gradient: score 1/8, then for
    ``w2`` hidden 16; for ``w1`` the 32 output columns and up 1; for ``w3`` the columns and silu(gate) 16."""
    fp32, bf16 = (_by_expert(runs[f"inject_{kind}{bucketed}"], "grads") for kind in ("fp32", "bf16"))
    for name, unit in (("w1", 4.0), ("w2", 2.0), ("w3", 64.0)):
        param = f"mlp.experts.{name}"
        assert (fp32[param][:TOPK] == unit * 2.0**-8 / WORLD).all(), (name, fp32[param][:TOPK].unique())
        assert (fp32[param][TOPK:] == 0).all()
        assert (bf16[param] == 0).all()


@pytest.mark.parametrize("value", [None, "", "0", "1", " 1", "0 ", " ", "2", "true", "01", "on", "1 1"])
def test_both_sides_read_the_switch_alike(monkeypatch, value):
    assert expert_grad_fp32.ENV == accumulation.FP32_GRAD_ENV
    assert expert_grad_fp32.GRAD_ATTR == accumulation.FP32_GRAD_ATTR
    monkeypatch.delenv(expert_grad_fp32.ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(expert_grad_fp32.ENV, value)

    def read(function):
        try:
            return function()
        except ValueError as error:
            assert expert_grad_fp32.ENV in str(error)
            return "refused"

    assert read(expert_grad_fp32.enabled) == read(accumulation.expert_grad_fp32_from_env)


@pytest.mark.parametrize("name", ["unsplit"] + SPLIT_FP32)
def test_every_copy_matches_its_own_autograd_gradient(runs, name):
    """Before any sum over the copies: rows credited to another copy, or to another expert, show here."""
    for result in runs[name]:
        assert result["near_autograd"] == [True] * (3 * PACKS)


@pytest.mark.parametrize("name", ["oversized", "outstanding", "bf16"])
def test_an_oversized_weight_keeps_its_fp32_gradient_until_its_last_slice(runs, name):
    """Four owners hold 18432 elements each of three weights of 24576, so every weight has two owners, whose slices are
    exchanged one after the other. ``_run`` asserts that the attribute is gone after each backward."""
    fp32 = SCENARIOS[name]["fp32"]
    for result in runs[name]:
        assert len(result["staged"]) == 3 * PACKS
        assert sum(len(exchanges) == 2 for exchanges in result["staged"]) == 3 * PACKS
        for exchanges in result["staged"]:
            assert sum(numel for slices, _, _ in exchanges for numel, _ in slices) == result["expert_elements"]
            for _, dtypes, kept in exchanges:
                assert dtypes == {torch.float32 if fp32 else torch.bfloat16} and kept == fp32
