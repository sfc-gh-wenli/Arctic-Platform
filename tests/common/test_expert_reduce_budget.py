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
"""``ARCTIC_EXPERT_REDUCE_DEFER_GIB`` on real DeepSpeed ZeRO-2 engines: 8 CPU gloo ranks, expert parallelism 2, so
every expert has 4 copies. Each scenario builds an engine through ``initialize_training_engine`` and runs the server's
loop (model calls, the accumulation boundary on a request's last call, ``step()`` after each request); the tests
compare budgets that defer every expert chunk, some of them and none of them against the switch off: every all-reduce
and reduce, the accumulators held, the FP32 gradients before each step and the stepped weights."""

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

_ENV = "ARCTIC_EXPERT_REDUCE_DEFER_GIB"
_WORLD, _EP = 8, 2
_COPIES = _WORLD // _EP
_GROUP = f"ep_size_{_EP}"
_SHARD_EP = 4
_DIM, _HIDDEN, _LOCAL = 8, 6, 2
_BUCKET = 200
_GIB = 1 << 30
# Budgets in bytes of FP32 accumulators: every chunk (the 576 expert elements per rank cost at most 2,304), some (a
# little under half of that), none (below the smallest chunk).
_ALL, _SOME, _NONE = 1.0, 1000 / _GIB, 1 / _GIB


def _scenario(budget, kind="dyadic", requests=(3, 2), boundary=True, others=None, checkpoint=False):
    env = {} if budget is None else {_ENV: repr(budget)}
    return dict(env=env | (others or {}), kind=kind, requests=requests, boundary=boundary, checkpoint=checkpoint,
                overlap=False, shard=False)  # fmt: skip


_SCENARIOS = dict(
    off=_scenario(None),
    every=_scenario(_ALL),
    some=_scenario(_SOME),
    none=_scenario(_NONE),
    wire_some=_scenario(_SOME, kind="wire", requests=(3,)),
    small_some=_scenario(_SOME, kind="small", requests=(3,)),
    pending_some=_scenario(_SOME, requests=(3,), boundary=False),
    pending_none=_scenario(_NONE, requests=(3,), boundary=False),
    checkpoint_off=_scenario(None, kind="net", checkpoint=True),
    checkpoint_some=_scenario(_SOME, kind="net", checkpoint=True),
    bad_zero=_scenario(None, requests=(), others={_ENV: "0"}),
    bad_text=_scenario(None, requests=(), others={_ENV: "abc"}),
    with_interval=_scenario(_SOME, requests=(), others={"ARCTIC_EXPERT_REDUCE_INTERVAL": "request"}),
    with_owner=_scenario(_SOME, requests=(), others={"ARCTIC_EXPERT_REDUCE_TO_OWNER": "1"}),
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


def _held(engine) -> int:
    """Bytes of FP32 accumulators the budget mode holds now."""
    mode = getattr(vars(engine.optimizer).get("step"), "__self__", None)
    if mode is None:
        return 0
    return sum(t.numel() * t.element_size() for chunk in mode.chunks for t in chunk.sums if t is not None)


def _run(scenario: dict, rank: int, phase: list) -> dict:
    from deepspeed.utils import safe_get_full_grad

    result = dict(error=None, steps=[], held=[], dtypes=set(), step_error=None)
    keys = (_ENV, "ARCTIC_EXPERT_REDUCE_INTERVAL", "ARCTIC_EXPERT_REDUCE_TO_OWNER")
    with mock.patch.dict(os.environ, scenario["env"]):
        for key in keys:
            if key not in scenario["env"]:
                os.environ.pop(key, None)
        try:
            engine = _build(scenario, rank)
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            return result
        copy = _ep_ranks(_GROUP)[1]
        mode = getattr(vars(engine.optimizer).get("step"), "__self__", None)
        call = 0
        for count in scenario["requests"]:
            for index in range(count):
                last = scenario["boundary"] and index == count - 1
                phase[:] = ["call", call, last]
                engine.set_gradient_accumulation_boundary(last)
                loss, _ = engine(*_inputs(scenario["kind"], engine, call, rank, copy))
                engine.backward(loss)
                result["held"].append(_held(engine))
                if mode is not None:
                    result["dtypes"] |= {str(t.dtype) for chunk in mode.chunks for t in chunk.sums if t is not None}
                    result["deferred"] = [chunk.deferred for chunk in mode.chunks] or result.get("deferred")
                call += 1
            phase[:] = ["read"]
            grads = {name: safe_get_full_grad(param).clone() for name, param in engine.module.named_parameters()}
            phase[:] = ["step"]
            if not scenario["boundary"]:
                engine.set_gradient_accumulation_boundary(True)
                try:
                    engine.step()
                except Exception as e:
                    result["step_error"] = f"{type(e).__name__}: {e}"
                return result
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
            collectives.append((*phase, "all_reduce", size, str(tensor.dtype), tensor.numel()))
            return all_reduce(tensor, op=op, group=group, async_op=async_op)

        def spy_reduce(tensor, dst=None, op=dist.ReduceOp.SUM, group=None, async_op=False, group_dst=None):
            size = world if group is None else dist.get_world_size(group)
            collectives.append((*phase, "reduce", size, str(tensor.dtype), tensor.numel()))
            return reduce(tensor, dst, op=op, group=group, async_op=async_op)

        with mock.patch.object(dist, "all_reduce", spy_all_reduce), mock.patch.object(dist, "reduce", spy_reduce):
            for name, scenario in _SCENARIOS.items():
                collectives.clear()
                results[name] = _run(scenario, rank, phase) | dict(collectives=list(collectives))
        torch.save(results, Path(root) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    root = tmp_path_factory.mktemp("expert_reduce_budget")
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


def _expert(result: dict, kind: str, last=None) -> list:
    """Gradient collectives over the copies (the copies' 8-integer agreement check at a flush is not one)."""
    rows = result["collectives"]
    return [
        c
        for c in rows
        if c[0] == "call" and c[3] == kind and c[4] == _COPIES and c[5] != "torch.int64" and last in (None, c[2])
    ]


def _per_call(result: dict, call: int) -> int:
    return len([c for c in _expert(result, "reduce") if c[1] == call])


def _sent(result: dict) -> int:
    return sum(c[6] for c in _expert(result, "reduce"))


def _dense(result: dict) -> list:
    return [c[3:] for c in result["collectives"] if c[0] == "call" and c[4] == _WORLD]


@pytest.mark.parametrize("budget", ["every", "some", "none"])
def test_gradients_and_stepped_weights_equal_the_switch_off_bit_for_bit_over_two_steps(ranks, budget):
    for rank in ranks:
        off, on = rank["off"], rank[budget]
        assert off["error"] is None and on["error"] is None
        assert len(on["steps"]) == len(off["steps"]) == 2
        for a, b in zip(off["steps"], on["steps"]):
            for name in a["grads"]:
                torch_assert_equal(b["grads"][name], a["grads"][name])
                torch_assert_equal(b["after"][name], a["after"][name])


def test_the_budget_decides_which_chunks_are_deferred_and_bounds_the_accumulators(ranks):
    for rank in ranks:
        every, some, none = (rank[name] for name in ("every", "some", "none"))
        assert all(every["deferred"]) and not any(none["deferred"])
        assert any(some["deferred"]) and not all(some["deferred"])
        assert max(some["held"]) <= int(_SOME * _GIB) and max(some["held"]) > 0
        assert max(none["held"]) == 0 and max(every["held"]) > max(some["held"])
        # Released at each request's last call: nothing held after a boundary.
        assert some["held"][2] == 0 and some["held"][4] == 0
        assert every["dtypes"] == some["dtypes"] == {"torch.float32"}


def test_no_expert_all_reduce_and_reduces_carry_fp32_on_the_calls_the_budget_says(ranks):
    for rank in ranks:
        every, some, none, off = (rank[name] for name in ("every", "some", "none", "off"))
        assert _expert(off, "all_reduce") and not _expert(off, "reduce")
        for result in (every, some, none):
            assert not _expert(result, "all_reduce")
            assert {c[5] for c in _expert(result, "reduce")} == {"torch.float32"}
        # Every chunk deferred: reduces only at a request's last call (the flush); none deferred: on every call, and
        # the last call no more than the others; some: on every call, and more at the last.
        assert not _expert(every, "reduce", last=False) and _expert(every, "reduce", last=True)
        assert all(_per_call(none, call) == _per_call(none, 0) > 0 for call in range(5))
        assert 0 < _per_call(some, 0) < _per_call(some, 2)
        # Every expert element still reaches its owner: the same elements as the switch off's all-reduces, per request.
        assert _sent(none) == sum(c[6] for c in _expert(off, "all_reduce"))
        assert _dense(every) == _dense(some) == _dense(none) == _dense(off)


def test_the_deferred_sums_and_the_flush_keep_terms_bf16_cannot_hold(ranks):
    for rank in ranks:
        for name, grad in rank["wire_some"]["steps"][0]["grads"].items():
            if ".experts." in name:
                torch_assert_equal(grad, torch.full_like(grad, 3 * 259.0 / 8))
        for name, grad in rank["small_some"]["steps"][0]["grads"].items():
            if ".experts." not in name:
                continue
            index = torch.arange(grad.numel()).reshape(grad.shape)
            expected = torch.where(index % 2 == 0, (1 + 2.0**-20) * _COPIES / 8, 1.0 * _COPIES / 8)
            torch_assert_equal(grad, expected.to(grad.dtype))


def test_step_with_deferred_calls_not_exchanged_raises_and_without_any_deferred_does_not(ranks):
    for rank in ranks:
        assert "not exchanged across copies" in (rank["pending_some"]["step_error"] or "")
        assert rank["pending_none"]["step_error"] is None


def test_reentrant_activation_checkpointing(ranks):
    # Gradients through the checkpointed blocks: dense bit-identical, experts equal up to one call's reduce order.
    for rank in ranks:
        off, on = rank["checkpoint_off"], rank["checkpoint_some"]
        assert off["error"] is None and on["error"] is None
        assert any(on["deferred"]) and not all(on["deferred"])
        for a, b in zip(off["steps"], on["steps"]):
            for name in a["grads"]:
                if ".experts." in name:
                    assert torch.allclose(b["grads"][name], a["grads"][name], rtol=1e-5, atol=1e-7), name
                else:
                    torch_assert_equal(b["grads"][name], a["grads"][name])


def test_refusals(ranks):
    for rank in ranks:
        assert "must be unset or a number of GiB > 0" in rank["bad_zero"]["error"]
        assert "must be unset or a number of GiB > 0" in rank["bad_text"]["error"]
        assert "replaces" in rank["with_interval"]["error"]
        assert "replaces" in rank["with_owner"]["error"]
