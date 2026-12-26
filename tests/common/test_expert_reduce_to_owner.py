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
"""``ARCTIC_EXPERT_REDUCE_TO_OWNER`` on real DeepSpeed ZeRO-2 engines: 8 CPU gloo ranks, expert parallelism 2, so
every expert has 4 copies. Each scenario builds an engine through ``initialize_training_engine`` and runs the
server's loop (model calls, the accumulation boundary on a request's last call, then ``step()``); the tests compare
what the ranks recorded with the switch on against off: every all-reduce and reduce, the FP32 gradients before the
step and the stepped weights."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest import mock

import pytest
import torch
from test_universal_checkpoint_resize import _ep_ranks
from test_universal_checkpoint_resize import _Experts
from test_universal_checkpoint_resize import _init

from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_equal

pytestmark = pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")

_ENV = "ARCTIC_EXPERT_REDUCE_TO_OWNER"
_WORLD, _EP = 8, 2
_COPIES = _WORLD // _EP
_GROUP = f"ep_size_{_EP}"
# A second expert-parallel size, for a parameter tagged as a dense shard: its copies are the 2 ranks 4 apart.
_SHARD_EP = 4
_SHARD_COPIES = _WORLD // _SHARD_EP
_DIM, _HIDDEN, _LOCAL = 8, 6, 2
# Parameters are 64 (dense), 8 (bias) and 96 (expert) elements: a backward fills several buckets, dense and expert
# slices share buckets, and the expert partitions (one per copy) start inside parameters.
_BUCKET = 200


def _scenario(
    env, kind="net", requests=(3,), steps=False, checkpoint=False, overlap=False, deferred=None, shard=False
):
    return dict(
        env=env,
        kind=kind,
        requests=requests,
        steps=steps,
        checkpoint=checkpoint,
        overlap=overlap,
        deferred=deferred,
        shard=shard,
    )


_SCENARIOS = dict(
    net_off=_scenario(None),
    net_on=_scenario("1"),
    zero=_scenario("0"),
    dyadic_off=_scenario(None, kind="dyadic", requests=(3, 2), steps=True),
    dyadic_on=_scenario("1", kind="dyadic", requests=(3, 2), steps=True),
    checkpoint_off=_scenario(None, checkpoint=True),
    checkpoint_on=_scenario("1", checkpoint=True),
    shard_off=_scenario(None, kind="dyadic", shard=True),
    shard_on=_scenario("1", kind="dyadic", shard=True),
    wire_on=_scenario("1", kind="wire"),
    small_on=_scenario("1", kind="small"),
    bad=_scenario("2", requests=()),
    overlap_on=_scenario("1", requests=(), overlap=True),
    deferred_on=_scenario("1", requests=(), deferred="request"),
)


class _Net(torch.nn.Module):
    """Dense weights around two stacks of experts. ``coefficients`` replaces the loss by ``sum(param * c)``, whose
    gradient is ``c``."""

    def __init__(self, ep_rank: int, checkpoint: bool):
        from arctic_platform.model.implementations.moe.layers.moe import MoE

        super().__init__()
        torch.manual_seed(0)
        self.checkpoint = checkpoint
        self.proj = torch.nn.Linear(_DIM, _DIM, bias=False)
        self.layers = torch.nn.ModuleList()
        for layer in range(2):
            block = torch.nn.Module()
            block.mix = torch.nn.Linear(_DIM, _DIM)
            block.mlp = MoE.__new__(MoE)
            torch.nn.Module.__init__(block.mlp)
            block.mlp.num_experts = _LOCAL * _EP
            block.mlp.experts = _Experts(_LOCAL, seed=100 * layer + ep_rank, dim=_DIM, hidden=_HIDDEN)
            self.layers.append(block)
        self.head = torch.nn.Linear(_DIM, _DIM, bias=False)

    def forward(self, x, coefficients=None):
        if coefficients is not None:
            params = dict(self.named_parameters())
            loss = sum((params[name].float() * c).sum() for name, c in coefficients.items())
            return loss, loss.detach()
        h = self.proj(x)
        for block in self.layers:

            def run(h, block=block):
                return h + block.mlp.experts(block.mix(h))

            # The reentrant form runs the block's backward, and with it the gradient hooks, inside the recompute.
            h = torch.utils.checkpoint.checkpoint(run, h, use_reentrant=True) if self.checkpoint else run(h)
        out = self.head(h)
        return out.float().pow(2).mean(), out.detach()


def _coefficients(kind: str, call: int, rank: int, copy: int, name: str, shape) -> torch.Tensor:
    """The gradient a rank feeds a parameter in a model call. Every value is exact in bf16, and so is the division by
    the data-parallel size of 8 that DeepSpeed applies to the bucket."""
    if kind == "dyadic" or (kind != "net" and ".experts." not in name):
        # Eighths in [-1, 1]: every partial sum over calls and ranks is exact in FP32, in any order.
        generator = torch.Generator().manual_seed(7919 * call + 104729 * rank + sum(map(ord, name)))
        return torch.randint(-8, 9, tuple(shape), generator=generator).float() / 8
    if kind == "wire":
        # One call's copies feed 256, 1, 1, 1: their FP32 sum is 259, which bf16 cannot hold (its step at 256 is 2).
        return torch.full(tuple(shape), (256.0, 1.0, 1.0, 1.0)[copy])
    # "small": the owner's partition must keep 2**-20 beside 1 (even elements) and 1 beside 256 (odd elements).
    even, odd = (1.0, 2.0**-20, 0.0)[call], (256.0, 1.0, -256.0)[call]
    index = torch.arange(int(torch.tensor(shape).prod()))
    return torch.where(index % 2 == 0, even, odd).reshape(tuple(shape))


def _build(scenario: dict, rank: int):
    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.model.implementations.moe.deepspeed_integration import patch_deepspeed_moe_detection

    model = _Net(_ep_ranks(_GROUP)[0], scenario["checkpoint"])
    for block in model.layers:
        for param in block.mlp.experts.parameters():
            param.allreduce = False
            param.group_name = _GROUP
    if scenario["shard"]:
        from arctic_platform.model.implementations.moe.dense_shard import DENSE_SHARD_ATTR

        model.head.weight.allreduce = False
        model.head.weight.group_name = f"ep_size_{_SHARD_EP}"
        setattr(model.head.weight, DENSE_SHARD_ATTR, True)
    patch_deepspeed_moe_detection()
    zero = {"stage": 2, "reduce_bucket_size": _BUCKET, "allgather_bucket_size": _BUCKET}
    if scenario["overlap"]:
        zero["overlap_comm"] = True
    # bf16 weights, FP32 masters and optimizer state, FP32 gradient accumulation and FP32 reduction.
    ds_config = build_deepspeed_config(
        TrainingEngineSpec(
            dtype="bfloat16", world_size=_WORLD, fp32_masters=True, ds_overrides={"zero_optimization": zero}
        )
    )
    assert ds_config["data_types"]["grad_accum_dtype"] == "fp32" and ds_config["communication_data_type"] == "fp32"
    engine, _, _ = initialize_training_engine(
        model,
        ds_config,
        optimizer=OptimizerSettings(name="torch_adamw", lr=1e-3),
        ep_size=_EP,
        mpu=None,
        model_path="",
        rank=rank,
    )
    return engine


def _inputs(kind: str, engine, call: int, rank: int, copy: int) -> tuple:
    generator = torch.Generator().manual_seed(1000 * call + rank)
    # Scales from 2**-6 to 2**6 by call and rank: the terms of one sum span more than FP32's 24 bits.
    scale = 2.0 ** ((3 * call + 5 * rank) % 13 - 6)
    x = (torch.randn(5, _DIM, generator=generator) * scale).to(torch.bfloat16)
    if kind == "net":
        return (x,)
    return x, {n: _coefficients(kind, call, rank, copy, n, p.shape) for n, p in engine.module.named_parameters()}


def _local_abs_gradients(module, inputs: tuple) -> dict:
    """|gradient| this rank's backward produces, from a second graph over copies of the weights (no ZeRO hooks)."""
    params = {name: param.detach().clone().requires_grad_() for name, param in module.named_parameters()}
    with mock.patch.object(module, "checkpoint", False):
        loss, _ = torch.func.functional_call(module, params, inputs)
    grads = torch.autograd.grad(loss, list(params.values()))
    return {name: grad.double().abs() for name, grad in zip(params, grads)}


def _run(scenario: dict, rank: int, phase: list, collectives: list) -> dict:
    from deepspeed.utils import safe_get_full_grad

    result = dict(error=None, collectives=collectives, abs={}, steps=[])
    env = {
        key: value
        for key, value in ((_ENV, scenario["env"]), ("ARCTIC_EXPERT_REDUCE_INTERVAL", scenario["deferred"]))
        if value
    }
    with mock.patch.dict(os.environ, env):
        for key in (_ENV, "ARCTIC_EXPERT_REDUCE_INTERVAL"):
            if key not in env:
                os.environ.pop(key, None)
        try:
            engine = _build(scenario, rank)
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            return result
        result["wrapped"] = sorted(name for name, value in vars(engine.optimizer).items() if callable(value))
        copy = _ep_ranks(_GROUP)[1]
        call = 0
        for count in scenario["requests"]:
            for index in range(count):
                phase[:] = ["call", call]
                inputs = _inputs(scenario["kind"], engine, call, rank, copy)
                if scenario["kind"] == "net":
                    for name, grad in _local_abs_gradients(engine.module, inputs).items():
                        result["abs"][name] = result["abs"].get(name, 0) + grad
                engine.set_gradient_accumulation_boundary(index == count - 1)
                loss, _ = engine(*inputs)
                engine.backward(loss)
                call += 1
            phase[:] = ["read"]
            # Collective: each rank contributes the slices of its own FP32 partition.
            grads = {name: safe_get_full_grad(param).clone() for name, param in engine.module.named_parameters()}
            if not scenario["steps"]:
                result["grads"] = grads
                break
            phase[:] = ["step"]
            engine.step()
            after = {name: param.detach().clone() for name, param in engine.module.named_parameters()}
            result["steps"].append(dict(grads=grads, after=after))
    return result


def _rank_main(rank: int, world: int, port: int, root: str) -> None:
    import torch.distributed as dist
    from deepspeed.utils import groups

    torch.set_num_threads(1)
    _init(rank, world, port)
    try:
        groups._create_expert_and_data_parallel(_EP)
        groups._create_expert_and_data_parallel(_SHARD_EP)
        phase, results, collectives = ["build"], {}, []
        all_reduce, reduce = dist.all_reduce, dist.reduce

        def spy_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            size = world if group is None else dist.get_world_size(group)
            collectives.append((*phase, "all_reduce", size, None, str(tensor.dtype), tensor.numel()))
            return all_reduce(tensor, op=op, group=group, async_op=async_op)

        def spy_reduce(tensor, dst=None, op=dist.ReduceOp.SUM, group=None, async_op=False, group_dst=None):
            size = world if group is None else dist.get_world_size(group)
            collectives.append((*phase, "reduce", size, dst, str(tensor.dtype), tensor.numel()))
            return reduce(tensor, dst, op=op, group=group, async_op=async_op)

        with mock.patch.object(dist, "all_reduce", spy_all_reduce), mock.patch.object(dist, "reduce", spy_reduce):
            for name, scenario in _SCENARIOS.items():
                phase[:] = ["build"]
                collectives = []
                results[name] = _run(scenario, rank, phase, collectives)
        torch.save(dict(copy=_ep_ranks(_GROUP)[1], results=results), Path(root) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    root = tmp_path_factory.mktemp("expert_reduce_to_owner")
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        context = torch.multiprocessing.spawn(_rank_main, args=(_WORLD, port, str(root)), nprocs=_WORLD, join=False)
        deadline = time.monotonic() + 240
        try:
            while not context.join(timeout=5):
                assert time.monotonic() < deadline, "the ranks did not finish: a collective is waiting for a peer"
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
    return [torch.load(root / f"rank{rank}.pt", weights_only=False) for rank in range(_WORLD)]


def _calls(result: dict, kind: str, size: int, call=None) -> list:
    rows = result["collectives"]
    return [c[2:] for c in rows if c[0] == "call" and c[2] == kind and c[3] == size and call in (None, c[1])]


def test_off_installs_nothing(ranks):
    for rank in ranks:
        for name in ("net_off", "zero"):
            assert rank["results"][name]["error"] is None
            assert "allreduce_and_scatter" not in rank["results"][name]["wrapped"]
        assert "allreduce_and_scatter" in rank["results"]["net_on"]["wrapped"]


@pytest.mark.parametrize("pair", [("net_off", "net_on"), ("checkpoint_off", "checkpoint_on")])
def test_expert_slices_go_to_their_owner_by_fp32_reduce_and_dense_keeps_its_all_reduce(ranks, pair):
    for rank in ranks:
        off, on = (rank["results"][name] for name in pair)
        assert on["error"] is None
        for call in range(3):
            assert _calls(off, "all_reduce", _COPIES, call) and not _calls(off, "reduce", _COPIES, call)
            assert not _calls(on, "all_reduce", _COPIES, call)
            reduces = _calls(on, "reduce", _COPIES, call)
            assert reduces and {c[3] for c in reduces} == {"torch.float32"}
            # Every expert element still crosses once per call; only the collective differs.
            assert sum(c[4] for c in reduces) == sum(c[4] for c in _calls(off, "all_reduce", _COPIES, call))
            assert _calls(on, "all_reduce", _WORLD, call) == _calls(off, "all_reduce", _WORLD, call)
            assert not _calls(on, "reduce", _WORLD, call)


def test_dense_shards_keep_their_all_reduce(ranks):
    for rank in ranks:
        off, on = rank["results"]["shard_off"], rank["results"]["shard_on"]
        assert on["error"] is None and off["error"] is None
        assert _calls(off, "all_reduce", _SHARD_COPIES)
        assert _calls(on, "all_reduce", _SHARD_COPIES) == _calls(off, "all_reduce", _SHARD_COPIES)
        assert not _calls(on, "reduce", _SHARD_COPIES) and _calls(on, "reduce", _COPIES)
        for name in off["grads"]:
            torch_assert_equal(on["grads"][name], off["grads"][name])


@pytest.mark.parametrize("pair", [("net_off", "net_on"), ("checkpoint_off", "checkpoint_on")])
def test_dense_gradients_are_bit_identical_and_expert_gradients_within_the_fp32_order_bound(ranks, pair):
    u, terms = (2.0**-24, _COPIES + 3)  # per element: one reduce of 4 copies, then 3 calls folded into the partition
    gamma = terms * u / (1 - terms * u)
    off_name, on_name = pair
    abs_sum = {
        name: sum(rank["results"][off_name]["abs"][name] for rank in ranks)
        for name in ranks[0]["results"][off_name]["abs"]
    }
    for rank in ranks:
        assert rank["results"][on_name]["error"] is None
        off, on = rank["results"][off_name]["grads"], rank["results"][on_name]["grads"]
        for name in off:
            if ".experts." not in name:
                torch_assert_equal(on[name], off[name])
                continue
            # abs_sum spans every rank's experts at this position; a copy's sum includes only its own group's.
            bound = 2 * gamma * abs_sum[name] / _WORLD
            assert ((on[name].double() - off[name].double()).abs() <= bound).all(), name


def test_dyadic_gradients_and_stepped_weights_equal_the_all_reduce_bit_for_bit_over_two_steps(ranks):
    for rank in ranks:
        off, on = rank["results"]["dyadic_off"], rank["results"]["dyadic_on"]
        assert off["error"] is None and on["error"] is None
        assert len(on["steps"]) == len(off["steps"]) == 2
        for a, b in zip(off["steps"], on["steps"]):
            for name in a["grads"]:
                torch_assert_equal(b["grads"][name], a["grads"][name])
                torch_assert_equal(b["after"][name], a["after"][name])


def test_the_reduce_keeps_a_sum_bf16_cannot_hold(ranks):
    # Copies feed 256, 1, 1, 1 in each of 3 calls; DeepSpeed divides by the data-parallel size 8 first.
    for rank in ranks:
        grads = rank["results"]["wire_on"]["grads"]
        for name, grad in grads.items():
            if ".experts." in name:
                torch_assert_equal(grad, torch.full_like(grad, 3 * 259.0 / 8))


def test_the_owner_partition_keeps_small_terms_across_calls(ranks):
    for rank in ranks:
        grads = rank["results"]["small_on"]["grads"]
        for name, grad in grads.items():
            if ".experts." not in name:
                continue
            index = torch.arange(grad.numel()).reshape(grad.shape)
            # Four copies of (1 + 2**-20 + 0) and of (256 + 1 - 256), each divided by 8.
            expected = torch.where(index % 2 == 0, (1 + 2.0**-20) * _COPIES / 8, 1.0 * _COPIES / 8)
            torch_assert_equal(grad, expected.to(grad.dtype))


def test_refusals(ranks):
    for rank in ranks:
        results = rank["results"]
        assert "must be unset" in results["bad"]["error"]
        assert "overlap_comm=False" in results["overlap_on"]["error"]
        assert "ARCTIC_EXPERT_REDUCE_INTERVAL unset" in results["deferred_on"]["error"]
