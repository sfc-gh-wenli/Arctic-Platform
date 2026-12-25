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
"""``ARCTIC_EXPERT_REDUCE_INTERVAL`` on real DeepSpeed ZeRO-2 engines: 8 CPU gloo ranks, expert parallelism 2, so
every expert has 4 copies and the data-parallel group has 8 ranks.

One spawn runs every scenario in each rank: an engine built by ``initialize_training_engine`` with the variable set
as a trainer worker has it, then the server's loop (model calls with the accumulation boundary on a request's last
call, then ``step()``). The tests compare what the ranks recorded: forward outputs, every all-reduce, the FP32
gradient partitions before ``step()`` and the stepped weights.
"""

from __future__ import annotations

import importlib.util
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

_ENV = "ARCTIC_EXPERT_REDUCE_INTERVAL"
_WORLD, _EP = 8, 2
_COPIES = _WORLD // _EP
_GROUP = f"ep_size_{_EP}"
# A second expert-parallel size, for a parameter tagged as a dense shard: its copies are the 2 ranks 4 apart.
_SHARD_EP = 4
_SHARD_COPIES = _WORLD // _SHARD_EP
_DIM, _HIDDEN, _LOCAL = 8, 6, 2
# Parameters are 64 (dense), 8 (bias) and 96 (expert) elements: a backward fills several buckets, and the dense
# weights between the expert stacks share buckets with them.
_BUCKET = 200
_HAS_PHASE_TIMER = importlib.util.find_spec("arctic_platform.debug.phase_timer") is not None


def _scenario(env, kind="net", requests=(5,), boundary=True, checkpoint=False, overlap=False, timer=False, **more):
    """``steps``: ``step()`` after every request. ``swap``: the calls whose backward reaches the first stack's two
    same-size expert weights in the other order; ``"copies"`` in it: every call of every other copy of an expert does.
    ``order``: record the order the backward buckets the parameters in. ``shard``: the head weight is a dense shard.
    ``reinstall``: install a second time on the built engine. ``interrupt``: the call whose backward raises once an
    expert gradient is in a bucket, after which the caller steps anyway. ``autocast``: the worker's default
    ``torch_autocast`` block."""
    scenario = dict(
        env=env, kind=kind, requests=requests, boundary=boundary, checkpoint=checkpoint, overlap=overlap, timer=timer
    )
    defaults = dict(steps=False, swap=(), order=False, shard=False, reinstall=False, interrupt=None, autocast=False)
    return scenario | defaults | more


_SCENARIOS = dict(
    unset=_scenario(None),
    one=_scenario("1"),
    request=_scenario("request"),
    k2=_scenario("2"),
    two_unset=_scenario(None, requests=(5, 3)),
    two_request=_scenario("request", requests=(5, 3)),
    dyadic_unset=_scenario(None, kind="dyadic"),
    dyadic_request=_scenario("request", kind="dyadic"),
    dyadic_k2=_scenario("2", kind="dyadic"),
    small_unset=_scenario(None, kind="small", requests=(3,)),
    small_request=_scenario("request", kind="small", requests=(3,)),
    small_k2=_scenario("2", kind="small", requests=(3,)),
    checkpoint_unset=_scenario(None, checkpoint=True),
    checkpoint_request=_scenario("request", checkpoint=True),
    timer_request=_scenario("request", timer=True),
    pending_unset=_scenario(None, requests=(3,), boundary=False),
    pending_request=_scenario("request", requests=(3,), boundary=False),
    overlap_unset=_scenario(None, requests=(), overlap=True),
    overlap_request=_scenario("request", requests=(), overlap=True),
    **{f"bad_{value}": _scenario(value, requests=()) for value in ("0", "-3", "abc")},
    # The second request buckets the expert weights in another order than the first, the same on every rank.
    steps_unset=_scenario(None, kind="dyadic", requests=(3, 2), steps=True, swap=(3, 4), order=True),
    steps_request=_scenario("request", kind="dyadic", requests=(3, 2), steps=True, swap=(3, 4), order=True),
    shard_unset=_scenario(None, requests=(3,), shard=True),
    shard_request=_scenario("request", requests=(3,), shard=True),
    reinstall_request=_scenario("request", requests=(), reinstall=True),
    # Last: the refused backward leaves its engine unusable.
    swap_unset=_scenario(None, kind="dyadic", requests=(3,), swap=(1,), order=True),
    swap_request=_scenario("request", kind="dyadic", requests=(3,), swap=(1,), order=True),
    copies_request=_scenario("request", kind="dyadic", requests=(3,), swap=("copies",), order=True),
    interrupt_request=_scenario("request", kind="dyadic", requests=(3, 2), order=True, interrupt=3),
    # Last of all: DeepSpeed's autocast initialization is global to the process.
    autocast_unset=_scenario(None, requests=(), autocast=True),
    autocast_request=_scenario("request", requests=(), autocast=True),
)
_SWAPPED = ("layers.0.mlp.experts.w1", "layers.0.mlp.experts.w3")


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
            # AP's MoE type, so AP's MoE detection handles these experts as in a job.
            block.mlp = MoE.__new__(MoE)
            torch.nn.Module.__init__(block.mlp)
            block.mlp.num_experts = _LOCAL * _EP
            block.mlp.experts = _Experts(_LOCAL, seed=100 * layer + ep_rank, dim=_DIM, hidden=_HIDDEN)
            self.layers.append(block)
        self.head = torch.nn.Linear(_DIM, _DIM, bias=False)

    def forward(self, x, coefficients=None, swap=False):
        if coefficients is not None:
            params = dict(self.named_parameters())
            # The backward reaches the parameters in the reverse of the order their terms are added in.
            other = dict(zip(_SWAPPED, reversed(_SWAPPED))) if swap else {}
            names = [other.get(name, name) for name in params]
            loss = sum((params[name].float() * coefficients[name]).sum() for name in names)
            return loss, loss.detach()
        h = self.proj(x)
        for block in self.layers:

            def run(h, block=block):
                return h + block.mlp.experts(block.mix(h))

            # The reentrant form runs the block's backward, and with it the gradient hooks, inside the recompute.
            h = torch.utils.checkpoint.checkpoint(run, h, use_reentrant=True) if self.checkpoint else run(h)
        out = self.head(h)
        return out.float().pow(2).mean(), out.detach()


def _coefficients(kind: str, call: int, rank: int, name: str, shape) -> torch.Tensor:
    """The gradient a rank feeds a parameter in a model call. Every value is exact in bf16."""
    if kind == "dyadic":
        # Eighths in [-1, 1]: every partial sum over calls and ranks is exact in FP32, in any order.
        generator = torch.Generator().manual_seed(7919 * call + 104729 * rank + sum(map(ord, name)))
        return torch.randint(-8, 9, tuple(shape), generator=generator).float() / 8
    # "small". Even elements: 1, then 2**-20, which bf16 drops beside the 1. Odd elements: 256, 1, -256, where bf16
    # drops the 1 beside the 256. Every copy feeds the same terms, so each copy's own running sum needs FP32.
    even = (1.0, 2.0**-20, 0.0)[call]
    odd = (256.0, 1.0, -256.0)[call]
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
    # deepspeed_worker's default, with which this DeepSpeed takes each parameter's own dtype to communicate in.
    autocast = {"torch_autocast": {"enabled": True, "dtype": "bfloat16"}} if scenario["autocast"] else {}
    # bf16 weights and masters, FP32 gradient accumulation and FP32 reduction, as the builder gives a bf16 job.
    ds_config = build_deepspeed_config(
        TrainingEngineSpec(dtype="bfloat16", world_size=_WORLD, ds_overrides={"zero_optimization": zero, **autocast})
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


def _inputs(scenario: dict, engine, call: int, rank: int) -> tuple:
    if scenario["kind"] == "net":
        generator = torch.Generator().manual_seed(1000 * call + rank)
        # Scales from 2**-6 to 2**6 by call and rank: the terms of one sum then span more than FP32's 24 bits, so
        # the order they are added in shows in the last bits.
        scale = 2.0 ** ((3 * call + 5 * rank) % 13 - 6)
        return ((torch.randn(5, _DIM, generator=generator) * scale).to(torch.bfloat16),)
    coefficients = {
        name: _coefficients(scenario["kind"], call, rank, name, param.shape)
        for name, param in engine.module.named_parameters()
    }
    swap = call in scenario["swap"] or ("copies" in scenario["swap"] and (rank // _EP) % 2 == 1)
    return torch.zeros(1), coefficients, swap


def _local_abs_gradients(module, inputs: tuple) -> dict:
    """|gradient| this rank's backward produces, from a second graph over copies of the weights (no ZeRO hooks)."""
    params = {name: param.detach().clone().requires_grad_() for name, param in module.named_parameters()}
    # Without the checkpoint: its recompute runs after functional_call has put the module's own weights back.
    with mock.patch.object(module, "checkpoint", False):
        loss, _ = torch.func.functional_call(module, params, inputs)
    grads = torch.autograd.grad(loss, list(params.values()))
    return {name: grad.double().abs() for name, grad in zip(params, grads)}


def _wrapped_methods(optimizer) -> list:
    return sorted(
        name for name, value in vars(optimizer).items() if callable(value) and hasattr(type(optimizer), name)
    )


def _held_tensor_dtypes(optimizer) -> list:
    """Dtypes of the tensors the installed mechanism holds between calls: everything reachable from the object
    behind the wrapped ``step`` except the optimizer itself."""
    found, seen = [], set()

    def walk(value):
        if id(value) in seen or value is optimizer:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            found.append(str(value.dtype))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                walk(item)
        elif type(value).__module__.startswith("arctic_platform."):
            walk(vars(value))

    walk(getattr(vars(optimizer).get("step"), "__self__", None))
    return found


def _run(scenario: dict, rank: int, phase: list, reduces: list) -> dict:
    from deepspeed.utils import safe_get_full_grad

    result = dict(error=None, built=False, outputs=[], reduces=reduces, held=[], abs={})
    result.update(held_after_boundary=[], steps=[], order=[], failed_call=None, reinstall_error=None)
    result["step_error"] = None
    env = {} if scenario["env"] is None else {_ENV: scenario["env"]}
    with mock.patch.dict(os.environ, env):
        if scenario["env"] is None:
            os.environ.pop(_ENV, None)
        try:
            engine = _build(scenario, rank)
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            return result
        result["built"] = True
        result["wrapped"] = _wrapped_methods(engine.optimizer)
        if scenario["reinstall"]:
            from arctic_platform.common import deferred_expert_reduce

            try:
                deferred_expert_reduce.install(engine.optimizer, 0)
            except Exception as e:
                result["reinstall_error"] = f"{type(e).__name__}: {e}"
            result["wrapped_after_reinstall"] = _wrapped_methods(engine.optimizer)
        if scenario["order"]:
            names = {id(param): name for name, param in engine.module.named_parameters()}
            bucket_param = engine.optimizer.reduce_independent_p_g_buckets_and_remove_grads

            def recording(param, i):
                result["order"].append((phase[1], names[id(param)]))
                bucket_param(param, i)
                if phase[1] == scenario["interrupt"] and _is_expert(names[id(param)]):
                    raise RuntimeError("interrupted with an expert gradient in a bucket")

            engine.optimizer.reduce_independent_p_g_buckets_and_remove_grads = recording
        if scenario["timer"]:
            from arctic_platform.debug import phase_timer

            os.environ[phase_timer.PROFILE_ENV] = "all"
        call = 0
        for count in scenario["requests"]:
            for index in range(count):
                phase[:] = ["call", call]
                inputs = _inputs(scenario, engine, call, rank)
                if scenario["env"] is None and scenario["kind"] == "net":
                    for name, grad in _local_abs_gradients(engine.module, inputs).items():
                        result["abs"][name] = result["abs"].get(name, 0) + grad
                engine.set_gradient_accumulation_boundary(scenario["boundary"] and index == count - 1)
                if scenario["timer"]:
                    own = vars(engine.optimizer).get("reduce_ipg_grads")
                    phase_timer.begin_call(engine)
                    result["timed"] = vars(engine.optimizer).get("reduce_ipg_grads") is not own
                loss, output = engine(*inputs)
                result["outputs"].append((loss.detach().clone(), output.clone()))
                try:
                    engine.backward(loss)
                except RuntimeError as e:
                    result.update(error=f"{type(e).__name__}: {e}", failed_call=call)
                    if scenario["interrupt"] is not None:
                        # A caller that catches the failed backward and sends the step request anyway.
                        result["before"] = {name: p.detach().clone() for name, p in engine.module.named_parameters()}
                        phase[:] = ["step"]
                        engine.set_gradient_accumulation_boundary(True)
                        try:
                            engine.step()
                        except Exception as step_error:
                            result["step_error"] = f"{type(step_error).__name__}: {step_error}"
                        result["after"] = {name: p.detach().clone() for name, p in engine.module.named_parameters()}
                    return result
                if scenario["timer"]:
                    phase_timer.end_call()
                if call == 0:
                    result["held"] = _held_tensor_dtypes(engine.optimizer)
                call += 1
            if scenario["boundary"]:
                result["held_after_boundary"].append(_held_tensor_dtypes(engine.optimizer))
            if scenario["steps"]:
                phase[:] = ["read"]
                grads = {name: safe_get_full_grad(param).clone() for name, param in engine.module.named_parameters()}
                phase[:] = ["step"]
                engine.step()
                after = {name: param.detach().clone() for name, param in engine.module.named_parameters()}
                result["steps"].append(dict(grads=grads, after=after, held=_held_tensor_dtypes(engine.optimizer)))
        if len(scenario["requests"]) == 0 or scenario["steps"]:
            return result
        result["wrapped_after_calls"] = _wrapped_methods(engine.optimizer)
        phase[:] = ["read"]
        if scenario["boundary"]:
            # Collective: each rank contributes the slices of its own FP32 partition.
            result["grads"] = {
                name: safe_get_full_grad(param).clone() for name, param in engine.module.named_parameters()
            }
        result["before"] = {name: param.detach().clone() for name, param in engine.module.named_parameters()}
        phase[:] = ["step"]
        # A request that ended without its last call's flag, then the step request.
        engine.set_gradient_accumulation_boundary(True)
        try:
            engine.step()
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
        result["after"] = {name: param.detach().clone() for name, param in engine.module.named_parameters()}
    return result


def _rank_main(rank: int, world: int, port: int, root: str) -> None:
    import torch.distributed as dist
    from deepspeed.utils import groups

    torch.set_num_threads(1)
    _init(rank, world, port)
    try:
        groups._create_expert_and_data_parallel(_EP)
        groups._create_expert_and_data_parallel(_SHARD_EP)
        phase, results = ["build"], {}
        all_reduce = dist.all_reduce

        def spy(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            size = world if group is None else dist.get_world_size(group)
            reduces.append((*phase, size, str(tensor.dtype), tensor.numel()))
            return all_reduce(tensor, op=op, group=group, async_op=async_op)

        with mock.patch.object(dist, "all_reduce", spy):
            for name, scenario in _SCENARIOS.items():
                if scenario["timer"] and not _HAS_PHASE_TIMER:
                    continue
                phase[:] = ["build"]
                reduces = []
                results[name] = _run(scenario, rank, phase, reduces)
        ep_rank, _ = _ep_ranks(_GROUP)
        torch.save(dict(ep_rank=ep_rank, results=results), Path(root) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    """Per rank: its expert-parallel rank and what it recorded in each scenario."""
    root = tmp_path_factory.mktemp("deferred_expert_reduce")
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


def _is_expert(name: str) -> bool:
    return ".experts." in name


def _calls(result: dict, size: int, dtype: str = "torch.float32") -> dict:
    """Elements of ``dtype`` all-reduced over groups of ``size`` ranks in each model call: FP32 for gradients, int64
    for the deferral's agreement check between the copies of an expert."""
    calls = {}
    for kind, *rest in result["reduces"]:
        if kind == "call" and rest[1] == size and rest[2] == dtype:
            calls[rest[0]] = calls.get(rest[0], 0) + rest[3]
    return calls


def _dtypes(result: dict) -> set:
    return {entry[3] for entry in result["reduces"] if entry[0] == "call"}


def _gamma(terms: int) -> float:
    unit = 2.0**-24
    return terms * unit / (1 - terms * unit)


def _assert_same_partitions(ranks, name: str, baseline: str, windows: int | None) -> None:
    """Every rank's FP32 gradients before ``step()`` against the per-call exchange's: dense ones bit for bit, expert
    ones bit for bit when ``windows`` is None, else within the bound of the summation-order contract."""
    calls = sum(_SCENARIOS[name]["requests"])
    for rank, record in enumerate(ranks):
        new, old = record["results"][name], record["results"][baseline]
        assert new["error"] is None and old["error"] is None, (new["error"], old["error"])
        for param, grad in new["grads"].items():
            assert grad.dtype == torch.float32
            if windows is None or not _is_expert(param):
                torch_assert_equal(grad, old["grads"][param], msg=f"rank {rank} {param}")
                continue
            # A = sum over calls and copies of |term|; a term is the local gradient divided by the data-parallel
            # size (exact, a power of two). The two orders differ by at most (gamma(R+T-2) + gamma(T+R+W-3)) * A.
            total = sum(
                peer["results"][baseline]["abs"][param] for peer in ranks if peer["ep_rank"] == record["ep_rank"]
            )
            bound = (_gamma(_COPIES + calls - 2) + _gamma(calls + _COPIES + windows - 3)) * total / _WORLD
            excess = (grad.double() - old["grads"][param].double()).abs() - bound
            assert excess.max() <= 0, f"rank {rank} {param}: {excess.max()} over the bound {bound.max()}"
            assert old["grads"][param].abs().max() > 1e3 * bound.max(), "the bound would pass a missing gradient"


def test_off_installs_nothing_and_changes_nothing(ranks):
    for record in ranks:
        unset, one, request = (record["results"][name] for name in ("unset", "one", "request"))
        assert unset["wrapped"] == one["wrapped"] == [] and unset["held"] == one["held"] == []
        assert request["wrapped"] != [], "the switch installed nothing, so the off case proves nothing"
        assert one["reduces"] == unset["reduces"]
        for name in unset["after"]:
            torch_assert_equal(one["grads"][name], unset["grads"][name], msg=name)
            torch_assert_equal(one["after"][name], unset["after"][name], msg=name)
            assert not torch.equal(unset["after"][name], unset["before"][name]), f"{name} was not trained"


@pytest.mark.parametrize(
    "name,baseline",
    [
        ("request", "unset"),
        ("k2", "unset"),
        ("two_request", "two_unset"),
        ("checkpoint_request", "checkpoint_unset"),
        ("dyadic_request", "dyadic_unset"),
        ("small_request", "small_unset"),
    ],
)
def test_forward_is_unchanged_on_every_call(ranks, name, baseline):
    for record in ranks:
        new, old = record["results"][name]["outputs"], record["results"][baseline]["outputs"]
        assert len(new) == len(old) == sum(_SCENARIOS[name]["requests"])
        for call, ((loss, output), (old_loss, old_output)) in enumerate(zip(new, old)):
            torch_assert_equal(loss, old_loss, msg=f"loss of call {call}")
            torch_assert_equal(output, old_output, msg=f"output of call {call}")


@pytest.mark.parametrize(
    "name,baseline,windows",
    [
        ("request", "unset", 1),
        ("k2", "unset", 3),
        ("two_request", "two_unset", 2),
        ("checkpoint_request", "checkpoint_unset", 1),
    ],
)
def test_partitions_match_the_per_call_exchange_within_the_fp32_bound(ranks, name, baseline, windows):
    _assert_same_partitions(ranks, name, baseline, windows)
    reordered = 0
    for record in ranks:
        new, old = record["results"][name], record["results"][baseline]
        reordered += sum(int((grad != old["grads"][param]).sum()) for param, grad in new["grads"].items())
        for param, weight in new["after"].items():
            assert not torch.equal(weight, new["before"][param]), f"{param} was not trained"
    assert reordered > 0, "no element differs: these inputs sum exactly in FP32, so the bound was not exercised"


@pytest.mark.parametrize("name", ["dyadic_request", "dyadic_k2"])
def test_exactly_summable_gradients_give_identical_partitions_and_weights(ranks, name):
    _assert_same_partitions(ranks, name, "dyadic_unset", None)
    for rank, record in enumerate(ranks):
        new, old = record["results"][name], record["results"]["dyadic_unset"]
        for param, weight in new["after"].items():
            torch_assert_equal(weight, old["after"][param], msg=param)
            peers = [peer for peer in range(_WORLD) if not _is_expert(param) or peer % _EP == rank % _EP]
            expected = sum(
                _coefficients("dyadic", call, peer, param, weight.shape).double()
                for call in range(5)
                for peer in peers
            )
            torch_assert_equal(new["grads"][param].double(), expected / _WORLD, msg=f"rank {rank} {param}")


@pytest.mark.parametrize("name", ["small_unset", "small_request", "small_k2"])
def test_a_term_bf16_cannot_hold_beside_the_running_sum_survives(ranks, name):
    for rank, record in enumerate(ranks):
        result = record["results"][name]
        for param, grad in result["grads"].items():
            copies = _COPIES if _is_expert(param) else _WORLD
            index = torch.arange(grad.numel())
            # Per copy: 1 + 2**-20 on even elements, 256 + 1 - 256 on odd ones.
            expected = torch.where(index % 2 == 0, 1.0 + 2.0**-20, 1.0).double() * copies / _WORLD
            torch_assert_equal(grad.double().flatten(), expected, msg=f"rank {rank} {param}")


@pytest.mark.parametrize("name", ["request", "k2", "small_request", "small_k2"])
def test_sums_held_between_calls_and_the_exchange_are_fp32(ranks, name):
    for record in ranks:
        result = record["results"][name]
        assert len(result["held"]) > 0, "nothing is held after a call that is not a request's last"
        assert set(result["held"]) == {"torch.float32"}, result["held"]
        # Gradients cross ranks in FP32 only; the int64 all-reduces are the copies' agreement checks.
        assert _dtypes(result) == {"torch.float32", "torch.int64"} and len(_calls(result, _COPIES)) > 0
        assert _dtypes(record["results"][name.replace("request", "unset").replace("k2", "unset")]) == {"torch.float32"}


@pytest.mark.parametrize(
    "name,baseline,flushes",
    [
        ("request", "unset", {4}),
        ("k2", "unset", {1, 3, 4}),
        ("two_request", "two_unset", {4, 7}),
        ("checkpoint_request", "checkpoint_unset", {4}),
    ],
)
def test_expert_exchange_runs_only_at_the_flushes(ranks, name, baseline, flushes):
    for record in ranks:
        new, old = record["results"][name], record["results"][baseline]
        per_call = _calls(old, _COPIES)
        assert sorted(per_call) == list(range(sum(_SCENARIOS[name]["requests"]))) and min(per_call.values()) > 0
        # A flush exchanges each expert element once, as one call does today; no other call exchanges any.
        assert _calls(new, _COPIES) == {call: per_call[call] for call in flushes}
        assert _calls(new, _WORLD) == _calls(old, _WORLD) and min(_calls(old, _WORLD).values()) > 0
        # Before each flush the copies of an expert compare what they are about to exchange: one all-reduce of 8
        # integers over the one deferred group, and no other integer all-reduce in a call.
        assert _calls(new, _COPIES, "torch.int64") == {call: 8 for call in flushes}
        assert _calls(new, _WORLD, "torch.int64") == _calls(old, _COPIES, "torch.int64") == {}
        sizes = [entry[2] for entry in old["reduces"] if entry[:2] == ("call", 0)]
        switches = sum(1 for size, following in zip(sizes, sizes[1:]) if size != following)
        assert switches >= 3, f"dense and expert all-reduces do not alternate bucket by bucket: {sizes}"


def test_step_with_calls_not_exchanged_raises_and_leaves_the_weights(ranks):
    for record in ranks:
        unset, request = record["results"]["pending_unset"], record["results"]["pending_request"]
        assert unset["error"] is None
        assert any(not torch.equal(unset["after"][name], unset["before"][name]) for name in unset["after"])
        assert request["error"] is not None and "3 whole model calls" in request["error"], request["error"]
        assert _calls(request, _COPIES) == {}
        for name, weight in request["after"].items():
            torch_assert_equal(weight, request["before"][name], msg=name)


@pytest.mark.skipif(not _HAS_PHASE_TIMER, reason="this branch has no arctic_platform.debug.phase_timer")
def test_deferral_with_the_phase_timer_wrapping_the_same_reduce(ranks):
    _assert_same_partitions(ranks, "timer_request", "unset", 1)
    for record in ranks:
        timed, plain = record["results"]["timer_request"], record["results"]["request"]
        assert timed["timed"] and timed["wrapped"] != [], "the phase timer or the deferral was not installed"
        assert _calls(timed, _COPIES) == _calls(plain, _COPIES)
        assert timed["wrapped_after_calls"] == timed["wrapped"] == plain["wrapped"]


@pytest.mark.parametrize("value", ["0", "-3", "abc"])
def test_bad_switch_values_fail_the_engine_build(ranks, value):
    for record in ranks:
        result = record["results"][f"bad_{value}"]
        assert not result["built"]
        for needed in ("ValueError", _ENV, '"request"', "integer >= 2", repr(value)):
            assert needed in result["error"], result["error"]


def test_overlap_comm_is_refused_only_with_the_switch_on(ranks):
    for record in ranks:
        assert record["results"]["overlap_unset"]["built"]
        refused = record["results"]["overlap_request"]
        assert not refused["built"]
        assert "ValueError" in refused["error"] and "overlap_comm=False" in refused["error"], refused["error"]


def test_two_requests_each_followed_by_a_step(ranks):
    first_call = 0
    for step, count in enumerate(_SCENARIOS["steps_request"]["requests"]):
        for rank, record in enumerate(ranks):
            new, old = record["results"]["steps_request"], record["results"]["steps_unset"]
            assert new["error"] is None and old["error"] is None and len(new["steps"]) == len(old["steps"]) == 2
            for param, grad in new["steps"][step]["grads"].items():
                peers = [peer for peer in range(_WORLD) if not _is_expert(param) or peer % _EP == rank % _EP]
                expected = sum(
                    _coefficients("dyadic", call, peer, param, grad.shape).double()
                    for call in range(first_call, first_call + count)
                    for peer in peers
                )
                # A flush into the first step's partition, or a sum kept across the step, would show here.
                torch_assert_equal(grad.double(), expected / _WORLD, msg=f"step {step} rank {rank} {param}")
                torch_assert_equal(new["steps"][step]["after"][param], old["steps"][step]["after"][param], msg=param)
            assert new["steps"][step]["held"] == [], f"tensors held after step {step}: {new['steps'][step]['held']}"
            assert _calls(new, _COPIES).keys() == {2, 4}
        first_call += count
    for record in ranks:
        old = record["results"]["steps_unset"]["steps"]
        assert any(not torch.equal(old[0]["after"][name], old[1]["after"][name]) for name in old[0]["after"])
        for result in (record["results"]["steps_unset"], record["results"]["steps_request"]):
            first, second = (
                [name for call, name in result["order"] if call == index and _is_expert(name)] for index in (0, 3)
            )
            assert sorted(first) == sorted(second) and first != second, "the second request kept the order"


@pytest.mark.parametrize("name", ["request", "k2", "two_request", "checkpoint_request", "steps_request"])
def test_nothing_is_held_after_a_request_s_last_call(ranks, name):
    for record in ranks:
        result = record["results"][name]
        assert len(result["held"]) > 0, "nothing was held inside the request either: the check proves nothing"
        assert len(result["held_after_boundary"]) == len(_SCENARIOS[name]["requests"])
        # Neither a sum nor a view of the FP32 partition: a view would keep the whole partition past step().
        assert all(held == [] for held in result["held_after_boundary"]), result["held_after_boundary"]


def test_expert_parameters_reaching_the_buckets_in_another_order_are_refused(ranks):
    for record in ranks:
        unset, request = record["results"]["swap_unset"], record["results"]["swap_request"]
        order = [[name for call, name in unset["order"] if call == index and _is_expert(name)] for index in range(3)]
        a, b = (order[0].index(name) for name in _SWAPPED)
        swapped = list(order[0])
        swapped[a], swapped[b] = swapped[b], swapped[a]
        assert order[1] == swapped != order[0] == order[2], "the backward of call 1 did not swap the two weights"
        # The per-call exchange adds each call's sums by parameter: any order is right there.
        assert unset["error"] is None
        assert request["failed_call"] == 1, request["error"]
        for needed in (_ENV, "order"):
            assert needed in request["error"], request["error"]
        assert _calls(request, _COPIES) == {}
    # Every rank refuses the same parameters at the same flush, whatever it owns: none is left in a collective.
    assert len({record["results"]["swap_request"]["error"] for record in ranks}) == 1


def test_dense_shard_gradients_are_exchanged_on_every_call(ranks):
    _assert_same_partitions(ranks, "shard_request", "shard_unset", 1)
    for record in ranks:
        new, old = record["results"]["shard_request"], record["results"]["shard_unset"]
        shard = _calls(old, _SHARD_COPIES)
        assert sorted(shard) == [0, 1, 2] and min(shard.values()) >= 64, shard
        assert _calls(new, _SHARD_COPIES) == shard
        assert _calls(new, _COPIES) == {2: _calls(old, _COPIES)[2]}
        assert new["held_after_boundary"] == [[]]


def test_a_second_install_is_refused(ranks):
    for record in ranks:
        result = record["results"]["reinstall_request"]
        assert result["built"] and result["wrapped"] != []
        assert result["reinstall_error"] is not None and "ValueError" in result["reinstall_error"], result
        assert _ENV in result["reinstall_error"] and "already" in result["reinstall_error"], result["reinstall_error"]
        assert result["wrapped_after_reinstall"] == result["wrapped"]


def test_copies_bucketing_expert_parameters_in_different_orders_are_refused_together(ranks):
    # Each rank keeps its own order on every call, so nothing differs between its calls; the copies' sums are of
    # different parameters position by position. (The fixture's deadline bounds a rank left waiting in a collective.)
    orders = set()
    for record in ranks:
        result = record["results"]["copies_request"]
        orders.add(tuple(name for call, name in result["order"] if call == 0 and _is_expert(name)))
        calls = [[name for call, name in result["order"] if call == index] for index in range(3)]
        assert calls[0] == calls[1] == calls[2] != []
        assert result["failed_call"] == 2, result["error"]
        for needed in (_ENV, "copies", "parameter order"):
            assert needed in result["error"], result["error"]
        # The copies compared before exchanging: no gradient crossed between them.
        assert _calls(result, _COPIES) == {} and _calls(result, _COPIES, "torch.int64") == {2: 8}
    assert len(orders) == 2, "the copies bucketed the expert weights in the same order"


def test_step_after_a_backward_interrupted_before_its_first_reduce_raises(ranks):
    for record in ranks:
        result = record["results"]["interrupt_request"]
        assert result["failed_call"] == 3 and "interrupted" in result["error"], result["error"]
        bucketed = [name for call, name in result["order"] if call == 3]
        assert _is_expert(bucketed[-1]) and len(bucketed) < len([1 for call, _ in result["order"] if call == 0])
        # Nothing of the interrupted call was reduced: its expert gradient is still in the bucket.
        assert not any(entry[:2] == ("call", 3) for entry in result["reduces"])
        # The first request was whole and exchanged: without the interrupted call this step would be allowed.
        assert _calls(result, _COPIES).keys() == {2}
        assert result["step_error"] is not None, "step() used the first request's gradients alone"
        for needed in ("RuntimeError", _ENV, "bucket"):
            assert needed in result["step_error"], result["step_error"]
        for name, weight in result["after"].items():
            torch_assert_equal(weight, result["before"][name], msg=name)


def test_autocast_that_makes_the_per_call_exchange_bf16_is_refused_only_with_the_switch_on(ranks):
    for record in ranks:
        assert record["results"]["autocast_unset"]["built"], record["results"]["autocast_unset"]["error"]
        refused = record["results"]["autocast_request"]
        assert not refused["built"]
        for needed in ("ValueError", _ENV, "torch.bfloat16", "autocast", "sequence_parallel_size"):
            assert needed in refused["error"], refused["error"]
