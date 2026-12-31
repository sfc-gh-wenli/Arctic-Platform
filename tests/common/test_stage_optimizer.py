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
"""ZeRO-2 on the groups of a stage pipeline, on gloo ranks: 2 and 3 pipelines of 2 stages (as many copies of every
expert) and 1 pipeline of 4 stages (1 copy). A mean over 3 is not exact in binary.

Every stage has the same layer count and shapes, so a gradient or a broadcast that crossed stages would raise nothing;
each rank therefore starts from, and feeds, values that name the global layer they belong to. The results are compared
with sums written out here and with an unstaged engine that holds every layer. A step is two requests, with the
accumulation boundary on each request's last call.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from test_universal_checkpoint_resize import _init

from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

pytestmark = pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")

_LAYERS, _SP, _EP, _NODE, _DIM = 4, 2, 2, 2, 8
_SHAPES = {"2x2": (2, 2), "1x4": (1, 4), "3x2": (3, 2)}  # pipelines, stages
_REQUESTS = (2, 1)  # model calls in each request of a step
_CLIP = 1.0
# The gradient of an FP32 parameter carries a term that BF16 cannot hold, so a change of rounding shows.
_FP32_TERM = 1 + 2.0**-16
# What goes wrong in the first of the two steps, in the first request, on one rank, in one layer.
_FAULTS = {"clean": None, "nonfinite": float("inf"), "norm_overflow": 2.0**120}
_FAULTY = "layers.2.mix.weight"


class _Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.zeros(2, _DIM, _DIM))


class _Net(torch.nn.Module):
    """Holds ``layers`` under their global names, and the ends of the model where the stage has them."""

    def __init__(self, layers, first: bool, last: bool):
        from arctic_platform.model.implementations.moe.layers.moe import MoE

        super().__init__()
        if first:
            self.embed = torch.nn.Linear(_DIM, _DIM, bias=False)
        self.layers = torch.nn.ModuleDict()
        for number in layers:
            block = torch.nn.Module()
            block.mix = torch.nn.Linear(_DIM, _DIM)
            block.scale = torch.nn.Parameter(torch.zeros(3))
            block.mlp = MoE.__new__(MoE)
            torch.nn.Module.__init__(block.mlp)
            block.mlp.num_experts = 2 * _EP
            block.mlp.experts = _Experts()
            for param in block.mlp.experts.parameters():
                param.allreduce = False
                param.group_name = f"ep_size_{_EP}"
            self.layers[str(number)] = block
        if last:
            self.head = torch.nn.Linear(_DIM, _DIM, bias=False)

    @classmethod
    def keeps_fp32_parameter(cls, name: str) -> bool:
        return name.endswith(".scale")

    def forward(self, coefficients):
        """A loss whose gradient is ``coefficients``."""
        return sum((param.float() * coefficients[name]).sum() for name, param in self.named_parameters())


def _tag(name: str, shard: int) -> float:
    """A different number for every parameter of every global layer, and for every expert shard."""
    names = ["embed.weight", "head.weight"]
    for number in range(_LAYERS):
        names += [f"layers.{number}.{leaf}" for leaf in ("mix.weight", "mix.bias", "scale", "mlp.experts.w1")]
    return 1 + names.index(name) + (32 * shard if ".experts." in name else 0)


def _coefficients(name: str, shape, shard: int, member: int, call: int, fault: float | None) -> torch.Tensor:
    """The gradient that ``member`` of the group reducing this parameter feeds it. Every sum is exact in FP32."""
    seed = 1009 * int(_tag(name, shard)) + 31 * member + call
    grad = torch.randint(-8, 9, tuple(shape), generator=torch.Generator().manual_seed(seed)).float() / 8
    if name.endswith(".scale"):
        grad = grad * _FP32_TERM
    if fault is not None and name == _FAULTY and member == 1 and call == 0:
        grad.view(-1)[5] = fault
    return grad


def _build(num_stages: int, world: int, rank: int):
    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.model.implementations.moe.deepspeed_integration import patch_deepspeed_moe_detection
    from arctic_platform.model.parallel import stages

    layout = stages.current_layout()
    layers = range(_LAYERS) if layout is None else layout.layers
    model = _Net(layers, layout is None or layout.is_first, layout is None or layout.is_last)
    import deepspeed.utils.groups as ds_groups

    group = f"ep_size_{_EP}"
    shard, copy = ds_groups._get_expert_parallel_rank(group), ds_groups._get_expert_data_parallel_rank(group)
    replica = torch.distributed.get_rank(ds_groups._get_sequence_data_parallel_group())
    with torch.no_grad():
        for name, param in model.named_parameters():
            # Every member starts elsewhere: the engine's first broadcast must bring member 0's value.
            param.fill_(_tag(name, shard) + 0.25 * (copy if ".experts." in name else replica))
    patch_deepspeed_moe_detection()
    zero = {"stage": 2, "reduce_bucket_size": 150, "allgather_bucket_size": 150}
    ds_config = build_deepspeed_config(
        TrainingEngineSpec(
            dtype="bfloat16",
            world_size=world,
            sequence_parallel=_SP,
            fp32_masters=True,
            gradient_clipping=_CLIP,
            ds_overrides={
                "zero_optimization": zero,
                "scheduler": {
                    "type": "WarmupLR",
                    "params": {"warmup_min_lr": 0.05, "warmup_max_lr": 0.1, "warmup_num_steps": 4},
                },
            },
        )
    )
    from deepspeed.runtime.config import DeepSpeedConfig

    sizes = [DeepSpeedConfig(dict(ds_config)).world_size]  # as built without the mpu
    # Some DeepSpeed releases take this key, next to an mpu, as a request for their own sequence parallelism.
    ds_config.pop("sequence_parallel_size")
    engine, _, _ = initialize_training_engine(
        model,
        ds_config,
        # A large eps makes Adam's step depend on the gradient's scale, and so on the clip.
        optimizer=OptimizerSettings(name="torch_adamw", lr=0.1, eps=1.0, weight_decay=0.01),
        ep_size=_EP,
        mpu=ds_groups.mpu,
        model_path="",
        rank=rank,
    )
    sizes += [engine._config.world_size, engine.train_batch_size()]
    return engine, shard, copy, replica, sizes


def _run(num_stages: int, world: int, rank: int, fault: float | None) -> dict:
    from deepspeed.utils import safe_get_full_fp32_param
    from deepspeed.utils import safe_get_full_grad
    from deepspeed.utils import safe_get_full_optimizer_state

    engine, shard, copy, replica, sizes = _build(num_stages, world, rank)
    params = dict(engine.module.named_parameters())
    result = dict(
        shard=shard,
        sizes=sizes,
        steps=[],
        start={name: param.detach().float().clone() for name, param in params.items()},
        optimizer_dtype=engine.optimizer.dtype,
        dtypes={name: param.dtype for name, param in params.items()},
    )
    for step in range(2):
        call = 0
        for count in _REQUESTS:
            for index in range(count):
                engine.set_gradient_accumulation_boundary(index == count - 1)
                coefficients = {
                    name: _coefficients(
                        name,
                        param.shape,
                        shard,
                        copy if ".experts." in name else replica,
                        call + 10 * step,
                        fault,
                    )
                    for name, param in params.items()
                }
                engine.backward(engine(coefficients))
                call += 1
        grads = {name: safe_get_full_grad(param).clone() for name, param in params.items()}
        engine.step()
        if engine.skipped_steps <= step:  # DeepSpeed links the state after the first group's step, without the others
            engine.optimizer._relink_hp_params_optimizer_state()
        result["steps"].append(
            dict(
                grads=grads,
                norm=float(engine.get_global_grad_norm()),
                skipped=engine.skipped_steps,
                moments=(
                    {
                        (name, key): safe_get_full_optimizer_state(param, key).clone()
                        for name, param in params.items()
                        for key in ("exp_avg", "exp_avg_sq")
                    }
                    if engine.skipped_steps <= step
                    else {}
                ),
                schedule=(engine.lr_scheduler.state_dict(), engine.get_lr()[0]),
                after={name: safe_get_full_fp32_param(param).clone() for name, param in params.items()},
            )
        )
    return result


def _rank_main(rank: int, world: int, num_stages: int, port: int, root: str) -> None:
    from arctic_platform.model.parallel import stages
    from arctic_platform.model.parallel.groups import setup_parallel_groups

    torch.set_num_threads(1)
    if num_stages > 1:
        os.environ[stages.STAGES_ENV] = str(num_stages)
        stages.SUPPORTED_EP_SIZE = _EP
    _init(rank, world, port)
    try:
        setup_parallel_groups(_SP, _EP, world_size=world, gpus_per_node=_NODE, num_layers=_LAYERS)
        torch.save({name: _run(num_stages, world, rank, fault) for name, fault in _FAULTS.items()}, f"{root}/{rank}")
    finally:
        torch.distributed.destroy_process_group()


def _spawn(world: int, num_stages: int, root) -> list[dict]:
    port = reserve_free_port(get_unique_port_number() + 1, span=7, reuse_addr=True)
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        args = (world, num_stages, port, str(root))
        context = torch.multiprocessing.spawn(_rank_main, args=args, nprocs=world, join=False)
        deadline = time.monotonic() + 180
        try:
            while not context.join(timeout=5):
                assert time.monotonic() < deadline, "the ranks did not finish: a collective is waiting for a peer"
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
    return [torch.load(root / str(rank)) for rank in range(world)]


@pytest.fixture(scope="module", params=list(_SHAPES))
def runs(request, tmp_path_factory):
    pipelines, num_stages = _SHAPES[request.param]
    whole = _spawn(pipelines * _SP, 1, tmp_path_factory.mktemp("whole"))
    staged = _spawn(pipelines * num_stages * _SP, num_stages, tmp_path_factory.mktemp("staged"))
    return pipelines, num_stages, whole, staged


def test_every_layer_starts_from_its_own_stage(runs):
    *_, staged = runs
    names = set()
    for rank in staged:
        for name, value in rank["clean"]["start"].items():
            torch_assert_equal(value, torch.full_like(value, _tag(name, rank["clean"]["shard"])))
        names |= set(rank["clean"]["start"])
    assert len(names) == 2 + 4 * _LAYERS


def test_gradients_are_the_layers_own_and_divided_once_by_the_pipelines(runs):
    # Dense gradients come from pipelines x sp ranks, an expert's from one in every _EP of them.
    pipelines, _, whole, staged = runs
    for rank in whole + staged:
        run = rank["clean"]
        for number, step in enumerate(run["steps"]):
            for name, grad in step["grads"].items():
                if name.endswith(".scale"):
                    continue  # test_fp32_parameters_get_the_unstaged_gradients
                calls = [call + 10 * number for call in range(sum(_REQUESTS))]
                expected = sum(
                    _coefficients(name, grad.shape, run["shard"], member, call, None)
                    for member in range(pipelines * _SP // (_EP if ".experts." in name else 1))
                    for call in calls
                )
                assert grad.dtype == torch.float32
                # ZeRO-2 divides each call's gradient in BF16: exact, unless the divisor is 3.
                size = float(expected.abs().max()) + sum(_REQUESTS) * pipelines * _SP
                torch_assert_close(grad, expected / pipelines, rtol=0, atol=size * 2**-8 if pipelines == 3 else 0)


def test_config_counts_one_copy_of_the_model_per_pipeline(runs):
    pipelines, _, whole, staged = runs
    for rank in whole + staged:
        assert rank["clean"]["sizes"] == [pipelines] * 3


def test_fp32_parameters_get_the_unstaged_gradients(runs):
    """ZeRO-2 copies every gradient into a buffer of its first parameter's dtype before the FP32 reduction. A stage
    must not choose another dtype than the whole model does: the gradients of FP32 parameters are the same bits."""
    *_, whole, staged = runs
    reference = whole[0]["clean"]
    for rank in staged:
        run = rank["clean"]
        scales = [name for name in run["dtypes"] if name.endswith(".scale")]
        assert scales
        assert {run["dtypes"][name] for name in scales} == {torch.float32}
        assert run["optimizer_dtype"] == reference["optimizer_dtype"]
        for name in scales:
            for step, expected in zip(run["steps"], reference["steps"], strict=True):
                assert step["grads"][name].dtype == torch.float32
                if len(whole) == 3 * _SP:  # rounded terms, which gloo adds in another order
                    torch_assert_close(step["grads"][name], expected["grads"][name], rtol=2**-20, atol=2**-20)
                else:
                    torch_assert_equal(step["grads"][name], expected["grads"][name])


def test_an_engine_without_the_stage_groups_or_with_lora_is_refused(monkeypatch):
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.model.parallel import stages

    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setattr(stages, "_LAYOUT", stages.rank_layout(0, 2, 1, 1, 1, 2, num_stages=2))
    model = torch.nn.Module()
    model.lora_A = torch.nn.Linear(2, 2)
    given = dict(optimizer=None, ep_size=1, model_path="", rank=0)
    with pytest.raises(ValueError, match="needs the mpu"):
        initialize_training_engine(model, {}, mpu=None, **given)
    with pytest.raises(NotImplementedError, match="LoRA"):
        initialize_training_engine(model, {}, mpu=object(), **given)


@pytest.mark.parametrize(
    "attribute, value, setting",
    [
        ("cpu_offload", True, "zero_optimization.offload_optimizer"),
        ("ignore_unused_parameters", False, "zero_optimization.ignore_unused_parameters"),
        ("check_grad_overflow", False, "bf16.check_grad_overflow"),
        ("gradient_average", False, "gradient_allreduce_op"),
    ],
)
def test_optimizer_settings_that_stages_cannot_take_are_refused(attribute, value, setting):
    from arctic_platform.common import stage_optimizer
    from arctic_platform.model.parallel.stages import rank_layout

    settings = dict(
        partition_gradients=True,
        model_parallel_group=None,
        cpu_offload=False,
        ignore_unused_parameters=True,
        check_grad_overflow=True,
        gradient_average=True,
    )
    with pytest.raises(ValueError, match=setting):
        stage_optimizer.install(
            SimpleNamespace(**settings | {attribute: value}), rank_layout(0, 2, 1, 1, 1, 2, num_stages=2)
        )


def test_a_learning_rate_per_parameter_group_is_refused(monkeypatch):
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.model.parallel import stages

    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setattr(stages, "_LAYOUT", stages.rank_layout(0, 2, 1, 1, 1, 2, num_stages=2))
    config = {"scheduler": {"type": "WarmupLR", "params": {"warmup_max_lr": [1e-6, 2e-6], "warmup_num_steps": 2}}}
    with pytest.raises(ValueError, match=r"scheduler.params\['warmup_max_lr'\]"):
        initialize_training_engine(
            torch.nn.Linear(2, 2), config, optimizer=None, ep_size=1, mpu=object(), model_path="", rank=0
        )


def test_two_stages_under_one_host_name_are_refused(monkeypatch):
    from arctic_platform.common import stage_optimizer
    from arctic_platform.model.parallel.stages import rank_layout

    others = [("a", 1)]
    world = SimpleNamespace(
        get_world_size=lambda: 1 + len(others),
        all_gather_object=lambda output, mine: output.__setitem__(slice(None), [mine, *others]),
    )
    monkeypatch.setattr(stage_optimizer, "dist", world)
    layout = rank_layout(0, 2, 1, 1, 1, 2, num_stages=2)
    with pytest.raises(ValueError, match=r"DSS_RANK_HOST.*'a': \[0, 1\]"):
        stage_optimizer.refuse_shared_hosts(layout, "a")
    others[:] = [("b", 1), ("a", 0)]  # the same stage of two pipelines may share one
    stage_optimizer.refuse_shared_hosts(layout, "a")


def test_a_failed_start_without_stages_can_be_tried_again(monkeypatch):
    """It must release the router-replay trace that it opened: a second one is refused while the first is active."""
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.debug import training

    monkeypatch.setattr(training, "RouterReplayTrace", lambda model: mock.MagicMock())
    monkeypatch.setenv("ARCTIC_FP32_GRADIENT_AVERAGE", "bad")
    config = {training.TRAINING_OPTION: {"request_id": "r", "output_dir": "/data-fast/unused"}}
    for _ in range(2):
        with pytest.raises(ValueError, match="ARCTIC_FP32_GRADIENT_AVERAGE"):
            initialize_training_engine(
                torch.nn.Linear(2, 2), config, optimizer=None, ep_size=1, mpu=None, model_path="", rank=0
            )
        assert training.active() is None


@pytest.mark.parametrize("norm", [-1.0, float("inf"), float("nan")])
def test_an_invalid_norm_of_one_stage_never_reaches_the_sum(monkeypatch, norm):
    """-1 is DeepSpeed's mark for an invalid norm in some releases; squared, it would pass for a norm of 1."""
    from arctic_platform.common import stage_optimizer
    from arctic_platform.model.parallel.stages import rank_layout

    class Optimizer:
        partition_gradients, model_parallel_group, dp_process_group = True, None, None
        cpu_offload, ignore_unused_parameters, check_grad_overflow, gradient_average = False, True, True, True
        dtype = compute_grad_norm = clip_grad = loss_scale = None

        def scaled_global_norm(self, norm_type=2):
            return torch.tensor(norm)

        def has_overflow(self, partition_gradients=True):
            return False

    def gather(output, value):
        output[:] = [value] * len(output)

    world = SimpleNamespace(
        get_process_group_ranks=lambda _group: [0],
        get_world_size=lambda: 2,
        get_rank=lambda: 0,
        all_gather_object=gather,
        all_reduce=lambda slots: slots.add_(torch.tensor([0.0, 9.0, 0.0])),  # the other stage's norm is 3
    )
    monkeypatch.setattr(stage_optimizer, "dist", world)
    monkeypatch.setattr(stage_optimizer, "_communication_device", lambda: "cpu")
    optimizer = Optimizer()
    stage_optimizer.install(optimizer, rank_layout(0, 2, 1, 1, 1, 2, num_stages=2))
    assert optimizer.scaled_global_norm() == float("inf")
    norm = 4.0
    assert optimizer.scaled_global_norm() == 5.0


@pytest.mark.parametrize("fault", list(_FAULTS))
def test_norm_clip_and_skip_equal_the_unstaged_engine(runs, fault):
    """Every rank of every stage takes the same decision, and the step after a skipped one is clean. The optimizer's
    moments and the learning-rate schedule are the unstaged engine's too."""
    *_, whole, staged = runs
    skips = [0, 0] if fault == "clean" else [1, 1]
    references = {}
    for rank in whole:
        for number, step in enumerate(rank[fault]["steps"]):
            values = step["after"] | step["moments"]
            references.update({(number, rank[fault]["shard"], name): value for name, value in values.items()})
    for number in range(2):
        norms = {rank[fault]["steps"][number]["norm"] for rank in staged}
        assert len(norms) == 1  # the same bits everywhere
        expected = whole[0][fault]["steps"][number]["norm"]
        # FP32 rounding: the unstaged engine takes the root once per parameter group and has other groups.
        assert norms.pop() == pytest.approx(expected, rel=1e-6, abs=0)
        assert expected > _CLIP
        for rank in whole + staged:
            assert rank[fault]["steps"][number]["skipped"] == skips[number]
            assert rank[fault]["steps"][number]["schedule"] == whole[0][fault]["steps"][number]["schedule"]
        for rank in staged:
            assert bool(rank[fault]["steps"][number]["moments"]) == (number >= skips[number])
            for name, value in rank[fault]["steps"][number]["moments"].items():
                reference = references[number, rank[fault]["shard"], name]
                torch_assert_close(value, reference, rtol=0, atol=float(reference.abs().max()) * 1e-5)
            for name, value in rank[fault]["steps"][number]["after"].items():
                reference = references[number, rank[fault]["shard"], name]
                # The clip factor carries the norm's rounding into a step of at most 0.1.
                torch_assert_close(value, reference, rtol=0, atol=float(reference.abs().max()) * 2**-23 + 1e-7)
                start = rank[fault]["start"][name]
                assert torch.equal(value, start) == (number < skips[number])
