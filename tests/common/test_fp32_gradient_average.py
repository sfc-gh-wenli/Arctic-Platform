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
"""``ARCTIC_FP32_GRADIENT_AVERAGE`` on real DeepSpeed ZeRO-2 engines over CPU gloo ranks, at 4 data-parallel groups
(a power of two: bit-identical to the switch off) and at 5 and 6 (against an FP64 reference, which the switch off
misses by bf16 rounding). Each scenario builds an engine through ``initialize_training_engine`` and runs the server's
loop (model calls, the accumulation boundary on a request's last call, ``step()`` after each request), alone and with
the deferred expert exchange, its budget mode and the reduce-to-owner switch, with bucketed gradients and with
gradients too large for the bucket."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest import mock

import pytest
import torch
from test_universal_checkpoint_resize import _Experts
from test_universal_checkpoint_resize import _init

from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_equal

pytestmark = pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")

_ENV = "ARCTIC_FP32_GRADIENT_AVERAGE"
_SWITCHES = (_ENV, "ARCTIC_EXPERT_REDUCE_INTERVAL", "ARCTIC_EXPERT_REDUCE_TO_OWNER", "ARCTIC_EXPERT_REDUCE_DEFER_GIB")
# World size -> expert parallelism: 2 copies per expert at 4 ranks, 1 at 5, 3 at 6. One sequence-parallel rank, so
# the data-parallel groups DeepSpeed divides by are the ranks.
_WORLDS = {4: 2, 5: 5, 6: 2}
_DIM, _HIDDEN, _LOCAL = 8, 6, 2
_BUCKET, _SMALL_BUCKET = 200, 40  # every parameter fits the first; none of the weights fits the second
_OTHERS = dict(
    plain={},
    interval={"ARCTIC_EXPERT_REDUCE_INTERVAL": "request"},
    owner={"ARCTIC_EXPERT_REDUCE_TO_OWNER": "1"},
    budget={"ARCTIC_EXPERT_REDUCE_DEFER_GIB": repr(1000 / (1 << 30))},  # defers some expert chunks, not all
)


def _scenarios() -> dict:
    scenarios = {}
    for on in (False, True):
        for kind in ("dyadic", "net"):
            for bucket in (_BUCKET, _SMALL_BUCKET):
                for others, env in _OTHERS.items():
                    name = f"{'on' if on else 'off'}_{kind}_{bucket}_{others}"
                    scenarios[name] = dict(env=env | ({_ENV: "1"} if on else {}), kind=kind, bucket=bucket)
    scenarios["bad_value"] = dict(env={_ENV: "2"}, kind="dyadic", bucket=_BUCKET)
    return scenarios


_SCENARIOS = _scenarios()
_REQUESTS = (3, 2)


class _Net(torch.nn.Module):
    """Dense weights around two stacks of experts. ``coefficients`` replaces the loss by ``sum(param * c)``, whose
    gradient is ``c``."""

    def __init__(self, ep: int, ep_rank: int):
        from arctic_platform.model.implementations.moe.layers.moe import MoE

        super().__init__()
        torch.manual_seed(0)
        self.proj = torch.nn.Linear(_DIM, _DIM, bias=False)
        self.layers = torch.nn.ModuleList()
        for layer in range(2):
            block = torch.nn.Module()
            block.mix = torch.nn.Linear(_DIM, _DIM)
            block.mlp = MoE.__new__(MoE)
            torch.nn.Module.__init__(block.mlp)
            block.mlp.num_experts = _LOCAL * ep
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
            h = h + block.mlp.experts(block.mix(h))
        out = self.head(h)
        return out.float().pow(2).mean(), out.detach()


def _coefficients(call: int, rank: int, name: str, shape) -> torch.Tensor:
    """Eighths in [-1, 1], exact in bf16: what a rank feeds a parameter in a model call. Divided by 5 or 6, most are
    not exact in bf16; every FP32 sum of them is exact."""
    generator = torch.Generator().manual_seed(7919 * call + 104729 * rank + sum(map(ord, name)))
    return torch.randint(-8, 9, tuple(shape), generator=generator).float() / 8


def _build(scenario: dict, rank: int, world: int, ep: int):
    import torch.distributed as dist
    from deepspeed.utils import groups

    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.model.implementations.moe.deepspeed_integration import patch_deepspeed_moe_detection

    group = f"ep_size_{ep}"
    model = _Net(ep, dist.get_rank(groups._get_expert_parallel_group(group)))
    for block in model.layers:
        for param in block.mlp.experts.parameters():
            param.allreduce = False
            param.group_name = group
    patch_deepspeed_moe_detection()
    zero = {"stage": 2, "reduce_bucket_size": scenario["bucket"], "allgather_bucket_size": scenario["bucket"]}
    ds_config = build_deepspeed_config(
        TrainingEngineSpec(
            dtype="bfloat16", world_size=world, fp32_masters=True, ds_overrides={"zero_optimization": zero}
        )
    )
    assert ds_config["data_types"]["grad_accum_dtype"] == "fp32" and ds_config["communication_data_type"] == "fp32"
    engine, _, _ = initialize_training_engine(
        model,
        ds_config,
        optimizer=OptimizerSettings(name="torch_adamw", lr=1e-3),
        ep_size=ep,
        mpu=None,
        model_path="",
        rank=rank,
    )
    return engine


def _reference(engine, world: int, ep: int, calls: range) -> dict:
    """Each parameter's gradient over ``calls`` in FP64 and the sum of its terms' magnitudes: the coefficients of every
    rank it is reduced over, divided by the data-parallel groups, as DeepSpeed averages (the expert copies' sum over
    the world size)."""
    import torch.distributed as dist
    from deepspeed.utils import groups

    expert_ranks = dist.get_process_group_ranks(groups._get_expert_data_parallel_group(f"ep_size_{ep}"))
    reference = {}
    for name, param in engine.module.named_parameters():
        ranks = expert_ranks if ".experts." in name else range(world)
        terms = [_coefficients(c, r, name, param.shape).double() / world for c in calls for r in ranks]
        reference[name] = (sum(terms), sum(term.abs() for term in terms))
    return reference


def _run(scenario: dict, rank: int, world: int, ep: int) -> dict:
    from deepspeed.utils import safe_get_full_grad

    result = dict(error=None, steps=[], installed=False)
    with mock.patch.dict(os.environ, scenario["env"]):
        for key in _SWITCHES:
            if key not in scenario["env"]:
                os.environ.pop(key, None)
        try:
            engine = _build(scenario, rank, world, ep)
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            return result
        result["installed"] = "average_tensor" in vars(engine.optimizer)
        call = 0
        for count in _REQUESTS:
            first = call
            for index in range(count):
                engine.set_gradient_accumulation_boundary(index == count - 1)
                generator = torch.Generator().manual_seed(1000 * call + rank)
                x = (torch.randn(5, _DIM, generator=generator) * 2.0 ** ((3 * call + 5 * rank) % 13 - 6)).to(
                    torch.bfloat16
                )
                coefficients = None
                if scenario["kind"] == "dyadic":
                    coefficients = {
                        n: _coefficients(call, rank, n, p.shape) for n, p in engine.module.named_parameters()
                    }
                loss, _ = engine(x, coefficients) if coefficients is not None else engine(x)
                engine.backward(loss)
                call += 1
            grads = {name: safe_get_full_grad(param).clone() for name, param in engine.module.named_parameters()}
            reference = _reference(engine, world, ep, range(first, call)) if scenario["kind"] == "dyadic" else None
            engine.step()
            after = {name: param.detach().clone() for name, param in engine.module.named_parameters()}
            result["steps"].append(dict(grads=grads, after=after, reference=reference))
    return result


def _rank_main(rank: int, world: int, port: int, root: str) -> None:
    import torch.distributed as dist
    from deepspeed.utils import groups

    torch.set_num_threads(1)
    _init(rank, world, port)
    try:
        groups._create_expert_and_data_parallel(_WORLDS[world])
        results = {name: _run(scenario, rank, world, _WORLDS[world]) for name, scenario in _SCENARIOS.items()}
        torch.save(results, Path(root) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    runs = {}
    for offset, world in enumerate(_WORLDS):
        root = tmp_path_factory.mktemp(f"fp32_average_{world}")
        port = reserve_free_port(get_unique_port_number() + 1 + offset, span=7 - offset, reuse_addr=True)
        with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
            context = torch.multiprocessing.spawn(_rank_main, args=(world, port, str(root)), nprocs=world, join=False)
            deadline = time.monotonic() + 300
            try:
                while not context.join(timeout=5):
                    assert time.monotonic() < deadline, "the ranks did not finish: a collective is waiting for a peer"
            finally:
                for process in context.processes:
                    if process.is_alive():
                        process.kill()
        runs[world] = [torch.load(root / f"rank{rank}.pt", weights_only=False) for rank in range(world)]
    return runs


def _pairs(kind: str):
    for bucket in (_BUCKET, _SMALL_BUCKET):
        for others in _OTHERS:
            yield f"off_{kind}_{bucket}_{others}", f"on_{kind}_{bucket}_{others}"


def _worst(result: dict) -> float:
    """The largest error against the FP64 reference over every parameter and step, in units of the sum of the terms'
    magnitudes, the scale of rounding in a sum (n FP32 roundings stay within about n * 2**-24 of it)."""
    worst = 0.0
    for step in result["steps"]:
        for name, grad in step["grads"].items():
            reference, magnitude = step["reference"][name]
            error = (grad.double() - reference).abs() / magnitude.clamp(min=2.0**-10)
            worst = max(worst, float(error.nan_to_num(nan=float("inf")).max()))
    return worst


def test_installed_only_when_asked(worlds):
    for ranks in worlds.values():
        for rank in ranks:
            for name in _SCENARIOS:
                if name.startswith(("on_", "off_")):
                    assert rank[name]["error"] is None, (name, rank[name]["error"])
                    assert rank[name]["installed"] == name.startswith("on_"), name


def test_a_power_of_two_groups_is_bit_identical_to_the_switch_off(worlds):
    # Random gradients through the model and dyadic ones; alone and beside every other switch; bucketed and oversized.
    for rank in worlds[4]:
        for kind in ("net", "dyadic"):
            for off, on in _pairs(kind):
                for a, b in zip(rank[off]["steps"], rank[on]["steps"], strict=True):
                    for name in a["grads"]:
                        torch_assert_equal(b["grads"][name], a["grads"][name])
                        torch_assert_equal(b["after"][name], a["after"][name])


@pytest.mark.parametrize("world", [5, 6])
def test_other_group_counts_match_the_fp64_reference_where_the_switch_off_rounds_to_bf16(worlds, world):
    # Every path: the bucket and gradients too large for it, the per-call reduce, the deferred exchange's own adds and
    # flush, its budget mode, reduce-to-owner. A path that skipped the division would be off by a factor of `world`;
    # one that divided in bf16 by up to 2**-8 of a term; the at most 18 FP32 roundings of these sums stay below
    # 2**-19 of the terms' magnitude.
    for rank in worlds[world]:
        for off, on in _pairs("dyadic"):
            assert _worst(rank[on]) < 2.0**-19, (on, _worst(rank[on]))
            assert _worst(rank[off]) > 2.0**-12, (off, _worst(rank[off]))


def test_four_groups_match_the_fp64_reference_exactly(worlds):
    for rank in worlds[4]:
        for off, on in _pairs("dyadic"):
            assert _worst(rank[on]) == 0.0 and _worst(rank[off]) == 0.0, on


def test_refusals(worlds):
    from types import SimpleNamespace

    from arctic_platform.common import fp32_gradient_average

    for rank in worlds[4]:
        assert "must be unset, 0 or 1" in rank["bad_value"]["error"]
    # Without reduce-scatter or contiguous gradients, ZeRO-2 averages on paths that skipping the in-place division
    # would leave undivided. (DeepSpeed refuses both with experts, so they are not reachable through the engine.)
    with pytest.raises(ValueError, match="reduce_scatter"):
        fp32_gradient_average.install(SimpleNamespace(partition_gradients=True, reduce_scatter=False))
    with pytest.raises(ValueError, match="contiguous_gradients"):
        fp32_gradient_average.install(
            SimpleNamespace(partition_gradients=True, reduce_scatter=True, contiguous_gradients=False)
        )
    # FP32 weights stage FP32 gradients, so DeepSpeed's own division is already FP32: nothing is wrapped.
    fields = dict(partition_gradients=True, reduce_scatter=True, contiguous_gradients=True, gradient_average=True)
    fp32 = SimpleNamespace(**fields, dtype=torch.float32)
    fp32_gradient_average.install(fp32)
    assert vars(fp32) == dict(fields, dtype=torch.float32)
