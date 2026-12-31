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
"""The stage schedule against the same packs without stages: order, transfers, loss, outputs and gradients. CPU, gloo."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import weakref
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from arctic_platform.common import stage_schedule
from arctic_platform.common.stage_schedule import StageCall
from arctic_platform.common.stage_schedule import run_stage_schedule
from arctic_platform.common.stage_schedule import stage_steps
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_equal

_DEADLINE_SECONDS = 90  # for all ranks together, several times what they need; below the groups' own timeout
_WORLD, _LAYERS, _STREAMS, _HIDDEN, _VOCAB = 4, 8, 4, 16, 32
_LENGTHS = (5, 9, 2, 7, 12, 1, 6)
_SLOW = 3  # the pack whose forward takes longer on stage 0 in the timing test
_PADDING = 4  # the pack whose loss is scaled by zero
_REQUESTS = (False, True, True)  # under DeepSpeed: whether a step follows the request
_WEIGHT = 1e-12  # gradients far below fp16's range, so a narrower format on the way back changes bits
_LOSS_SCALE = 3.0  # not a power of two, so a scale applied twice or dropped changes bits
_ZERO_CASES = {"reduced every call": False, "drained every request": True}
_CASES = {"4 stages": (4, 1), "2 stages, 2 pipelines": (2, 1), "2 stages, 2 ranks each": (2, 2), "1 stage": (1, 1)}


@dataclass(frozen=True)
class _Layout:
    """The fields of the pipeline's layout that the schedule reads."""

    num_stages: int
    stage: int
    num_pipelines: int
    pipeline: int
    sp_size: int
    prev_rank: int | None
    next_rank: int | None


def _layout(rank: int, num_stages: int, sp_size: int) -> _Layout:
    pipeline, stage = divmod(rank // sp_size, num_stages)
    return _Layout(
        num_stages=num_stages,
        stage=stage,
        num_pipelines=_WORLD // sp_size // num_stages,
        pipeline=pipeline,
        sp_size=sp_size,
        prev_rank=rank - sp_size if stage > 0 else None,
        next_rank=rank + sp_size if stage < num_stages - 1 else None,
    )


# --- the order of steps ---


def _messages(stage: int, step: tuple) -> tuple[list, list]:
    """The ``(source stage, target stage, pack)`` messages a step sends and receives. Steps that compute have none."""
    if step[0] not in ("previous", "next"):
        return [], []
    side, send, receive = step
    other = stage + (1 if side == "next" else -1)
    sends = [] if send is None else [(stage, other, send)]
    receives = [] if receive is None else [(other, stage, receive)]
    return sends, receives


def _finishes(sequences) -> bool:
    """Run every stage's steps with rendezvous transfers. False when no stage can move.

    A stage posts all transfers of its current step and stays there until each has met its other half: nothing is
    buffered. A send meets the receive that the other stage has posted at the same time, and both must name the same
    pack.
    """
    position = [0] * len(sequences)
    posted: dict[int, tuple[list, list]] = {}
    while any(position[stage] < len(steps) for stage, steps in enumerate(sequences)):
        moved = False
        for stage, steps in enumerate(sequences):
            if stage not in posted and position[stage] < len(steps):
                sends, receives = _messages(stage, steps[position[stage]])
                posted[stage] = list(sends), list(receives)
                moved = True
        for stage, (sends, _) in posted.items():
            for source, target, pack in list(sends):
                for message in list(posted.get(target, ([], []))[1]):
                    if message[0] == source:
                        assert message[2] == pack, "a stage receives another pack than it expects"
                        sends.remove(message)
                        posted[target][1].remove(message)
                        moved = True
        for stage in [stage for stage, halves in posted.items() if halves == ([], [])]:
            del posted[stage]
            position[stage] += 1
        if not moved:
            return False
    return True


@pytest.mark.parametrize("num_stages", range(1, 5))
@pytest.mark.parametrize("num_calls", range(0, 13))
def test_steps_finish_within_the_limit(num_stages, num_calls):
    sequences = [stage_steps(num_stages, stage, num_calls) for stage in range(num_stages)]
    assert _finishes(sequences)
    for stage, steps in enumerate(sequences):
        for kind in ("forward", "backward"):
            assert [step[1] for step in steps if step[0] == kind] == list(range(num_calls))
        in_flight = most = 0
        for step in steps:
            in_flight += {"forward": 1, "backward": -1}.get(step[0], 0)
            assert in_flight >= 0
            most = max(most, in_flight)
        assert most == min(num_stages - stage, num_calls)


@pytest.mark.parametrize("num_stages", range(2, 5))
@pytest.mark.parametrize("num_calls", range(0, 13))
def test_neighbours_run_the_same_exchanges(num_stages, num_calls):
    """One group carries both directions of a pair, so both ranks must issue the same exchanges in the same order."""
    for stage in range(num_stages - 1):
        upper = [step[1:] for step in stage_steps(num_stages, stage, num_calls) if step[0] == "next"]
        lower = [step[1:] for step in stage_steps(num_stages, stage + 1, num_calls) if step[0] == "previous"]
        assert upper == [(receive, send) for send, receive in lower]


def test_simulator_finds_deadlocks():
    # The same order with the two halves of every exchange one after the other, sends first.
    def halves(step):
        if step[0] in ("previous", "next") and None not in step:
            return [(step[0], step[1], None), (step[0], None, step[2])]
        return [step]

    sequences = [[half for step in stage_steps(4, stage, 5) for half in halves(step)] for stage in range(4)]
    assert not _finishes(sequences)


def test_return_gradient_ignores_the_scale_and_frees_the_output():
    source = torch.ones(3, dtype=torch.bfloat16, requires_grad=True)
    output = source * 1
    received: list = []
    start = stage_schedule._ReturnGradient.apply(output, received)
    alive = weakref.ref(output)
    del output
    assert alive() is None
    gradient = torch.tensor([1.0, 2.0**-130, -3.0], dtype=torch.bfloat16)
    received.append(gradient)
    (start * 7.0).backward()
    torch_assert_equal(source.grad, gradient)
    assert start.dtype == torch.float32 and not received


# --- four processes ---


class _Layer(torch.nn.Module):
    def __init__(self, number):
        super().__init__()
        generator = torch.Generator().manual_seed(100 + number)
        self.weight = torch.nn.Parameter(torch.randn(_HIDDEN, _HIDDEN, generator=generator).bfloat16() / 4)
        self.mix = torch.nn.Parameter(torch.randn(_STREAMS, _STREAMS, generator=generator).bfloat16() / 4)

    def forward(self, streams):
        update = torch.tanh(streams.float() @ self.weight.float()).to(streams.dtype)
        return streams + (self.mix.float() @ update.float()).to(streams.dtype)


class _Model(torch.nn.Module):
    """``layers`` of an 8-layer model under their global names, every layer checkpointed. ``failing_length`` is the
    pack length at which the forward raises."""

    failing_length = None

    def __init__(self, layers=range(_LAYERS)):
        super().__init__()
        generator = torch.Generator().manual_seed(7)
        embedding = torch.randn(_VOCAB, _STREAMS * _HIDDEN, generator=generator).bfloat16()
        head = torch.randn(_HIDDEN, _VOCAB, generator=generator).bfloat16() / 4
        self.layers = torch.nn.ModuleDict({str(number): _Layer(number) for number in layers})
        self.embedding = torch.nn.Parameter(embedding) if 0 in layers else None
        self.head = torch.nn.Parameter(head) if _LAYERS - 1 in layers else None

    def forward(self, input_ids, stage_input=None):
        if input_ids.shape[1] == self.failing_length:
            raise ValueError("injected failure")
        streams = stage_input
        if self.embedding is not None:
            assert stage_input is None
            streams = self.embedding[input_ids].unflatten(-1, (_STREAMS, _HIDDEN))
        for layer in self.layers.values():
            streams = checkpoint(layer, streams, use_reentrant=False)
        if self.head is None:
            return {"stage_output": streams}
        return {"logits": streams.float().mean(-2) @ self.head.float()}


class _Engine:
    """What the schedule uses of a DeepSpeed engine, with a loss scale as an fp16 engine applies it."""

    device = torch.device("cpu")
    optimizer = None

    def __init__(self, model):
        self.module = model
        self.boundary = None
        self.boundaries = []
        self.in_flight = self.most_in_flight = 0
        self.events = []

    def __call__(self, **kwargs):
        self.events.append(("forward", kwargs["input_ids"].shape[1]))
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        return self.module(**kwargs)

    def set_gradient_accumulation_boundary(self, boundary):
        self.boundary = boundary

    def backward(self, loss, scale_wrt_gas=True):
        assert scale_wrt_gas is False
        self.events.append(("backward",))
        (loss * _LOSS_SCALE).backward()
        self.boundaries.append(self.boundary)
        self.in_flight -= 1


def _calls(row_rank: int, outputs: list, sp_size: int = 1) -> list[StageCall]:
    """Packs of ``_LENGTHS`` tokens. ``outputs`` receives the loss and logits of each."""
    calls = []
    for index, length in enumerate(_LENGTHS):
        ids = torch.randint(_VOCAB, (1, length + 1), generator=torch.Generator().manual_seed(31 * row_rank + index))

        def loss(result, ids=ids, index=index):
            nll = torch.nn.functional.cross_entropy(result["logits"][0], ids[0, 1:], reduction="sum")
            outputs.append((nll.detach().clone(), result["logits"].detach().clone()))
            return nll * (0.0 if index == _PADDING else _WEIGHT)

        calls.append(
            StageCall(
                index=index,
                key=(row_rank // sp_size, index),  # pipelines run different packs
                tokens=length * sp_size,
                boundary=index == len(_LENGTHS) - 1,
                padding=index == _PADDING,
                forward_kwargs=lambda ids=ids: {"input_ids": ids[:, :-1]},
                loss=loss,
            )
        )
    return calls


def _without_stages(engine, calls):
    for call in calls:
        loss = call.loss(engine(**call.forward_kwargs()))
        engine.set_gradient_accumulation_boundary(call.boundary)
        engine.backward(loss, scale_wrt_gas=False)


def _stage_layers(layout) -> range:
    size = _LAYERS // layout.num_stages
    return range(layout.stage * size, (layout.stage + 1) * size)


def _recorded(engine, forward_kwargs):
    def recorded():
        kwargs = forward_kwargs()
        engine.events.append(("kwargs", kwargs["input_ids"].shape[1]))
        return kwargs

    return recorded


def _gradients(model) -> dict:
    return {name: parameter.grad.clone() for name, parameter in model.named_parameters()}


def _plain_case(rank, num_stages, sp_size) -> dict:
    layout = _layout(rank, num_stages, sp_size)
    row_rank = layout.pipeline * sp_size + rank % sp_size
    result = {"layout": layout}
    for name, layers in (("whole", range(_LAYERS)), ("staged", _stage_layers(layout))):
        outputs: list = []
        engine = _Engine(_Model(layers))
        calls = _calls(row_rank, outputs, sp_size)
        if name == "whole":
            _without_stages(engine, calls)
        else:
            for call in calls:
                call.forward_kwargs = _recorded(engine, call.forward_kwargs)
                call.completed = lambda engine=engine, index=call.index: engine.events.append(("completed", index))
            run_stage_schedule(engine, calls, layout)
        result[name] = dict(
            events=engine.events,
            outputs=outputs,
            gradients=_gradients(engine.module),
            boundaries=engine.boundaries,
            most_in_flight=engine.most_in_flight,
        )
    return result


def _deepspeed_builder(rank, layout, once_per_request: bool):
    """``build(layers) -> (engine, drain)``: a real ZeRO-2 engine with FP32 gradient accumulation, whose data-parallel
    group is the stage. With ``once_per_request`` gradients are summed on their rank, on two hosts, until ``drain``;
    else ``drain`` is None."""
    import deepspeed

    from arctic_platform.common import request_gradient_accumulator as accumulator

    pairs = [dist.new_group([stage, stage + 2]) for stage in range(2)]
    solo = [dist.new_group([r]) for r in range(_WORLD)]
    mpu = SimpleNamespace(
        get_data_parallel_group=lambda: pairs[layout.stage],
        get_data_parallel_rank=lambda: layout.pipeline,
        get_data_parallel_world_size=lambda: 2,
        get_model_parallel_group=lambda: solo[rank],
        get_model_parallel_rank=lambda: 0,
        get_model_parallel_world_size=lambda: 1,
    )
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": len(_LENGTHS),
        "bf16": {"enabled": True},
        "data_types": {"grad_accum_dtype": "fp32"},
        # The norm over all stages is not part of the schedule; a clip by one stage's norm would change the step.
        "gradient_clipping": 0.0,
        "zero_optimization": {"stage": 2, "overlap_comm": False},
        "zero_allow_untested_optimizer": True,
    }

    def build(layers):
        model = _Model(layers)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1 / _WEIGHT)
        engine, *_ = deepspeed.initialize(model=model, optimizer=optimizer, config=config, mpu=mpu)
        if not once_per_request:
            return engine, None
        with (
            mock.patch.dict(os.environ, {accumulator.ENV: "host"}),
            mock.patch.object(accumulator, "_host_name", lambda: f"host{layout.pipeline}"),
        ):
            installed = accumulator.install(engine.optimizer, auto_drain=False)
            engine.optimizer.request_gradient_accumulator = installed
            return engine, installed.drain

    return build


def _deepspeed_case(rank, once_per_request: bool) -> dict:
    """Two pipelines of two stages for three requests. The model without stages reduces over the same pairs of
    ranks."""
    from deepspeed.utils import safe_get_full_grad

    layout = _layout(rank, 2, 1)
    build = _deepspeed_builder(rank, layout, once_per_request)
    result = {"layout": layout}
    for name, layers in (("whole", range(_LAYERS)), ("staged", _stage_layers(layout))):
        outputs: list = []
        engine, drain = build(layers)
        seen, native = [], engine.backward

        def backward(loss, engine=engine, seen=seen, native=native, **kwargs):
            seen.append(engine.optimizer._backward_seen_this_step)
            native(loss, **kwargs)

        engine.backward = backward
        gradients, weights = {}, {}
        weights["start"] = {n: p.detach().clone() for n, p in engine.module.named_parameters()}
        for request, steps in enumerate(_REQUESTS):
            calls = _calls(layout.pipeline + 2 * request, outputs)
            if name == "whole":
                _without_stages(engine, calls)
            else:
                run_stage_schedule(engine, calls, layout)
            if drain is not None:
                drain()
            for n, p in engine.module.named_parameters():
                gradients[f"{n} of request {request}"] = safe_get_full_grad(p).clone()
            if steps:
                engine.step()
            weights[request] = {n: p.detach().clone() for n, p in engine.module.named_parameters()}
        result[name] = dict(outputs=outputs, gradients=gradients, weights=weights, seen=seen)
    return result


def _late_failure_case(rank, once_per_request: bool) -> dict:
    """Rank 0's last ``completed`` raises: every transfer of the request is done, and no other rank has a step left. A
    caller drains when the schedule returns, so it must not return anywhere."""
    layout = _layout(rank, 2, 1)
    engine, _drain = _deepspeed_builder(rank, layout, once_per_request)(_stage_layers(layout))
    calls = _calls(layout.pipeline, [])

    def fail():
        raise ValueError("injected failure")

    if rank == 0:
        calls[-1].completed = fail
    message, seconds = _refusal(engine, calls, layout)
    # Not entered here when the schedule returned by mistake: it would wait for rank 0 until the timeout.
    return dict(message=message, seconds=seconds, latched=stage_schedule._failure is not None)


def _host_add_case(rank) -> dict:
    """Rank 0 cannot add the last pack's gradients to its sums on the host. A thread adds them, so the backward returns
    before."""
    from arctic_platform.common import request_gradient_accumulator as accumulator

    layout = _layout(rank, 2, 1)
    engine, _drain = _deepspeed_builder(rank, layout, True)(_stage_layers(layout))
    calls = _calls(layout.pipeline, [])
    kwargs, native, broken = calls[-1].forward_kwargs, accumulator._accumulate, threading.Event()

    def last_kwargs():
        if rank == 0:
            engine.optimizer.request_gradient_accumulator.adder.wait()
            broken.set()
        return kwargs()

    def accumulate(*args):
        if broken.is_set():
            time.sleep(1)
            raise ValueError("injected failure")
        native(*args)

    calls[-1].forward_kwargs = last_kwargs
    with mock.patch.object(accumulator, "_accumulate", accumulate):
        message, seconds = _refusal(engine, calls, layout)
    return dict(message=message, seconds=seconds, latched=stage_schedule._failure is not None)


class _SlowToLook:
    """The store of a rank that is at its deadline, and that others overtake while it asks how many are missing."""

    def __init__(self, store, outcome_key):
        self.store, self.outcome_key = store, outcome_key

    def __getattr__(self, name):
        return getattr(self.store, name)

    def add(self, key, value):
        while value == 0 and not self.store.check([self.outcome_key]):
            time.sleep(0.01)
        return self.store.add(key, value)


def _deadline_case(rank, overtaken: bool) -> tuple[str, float, bool]:
    """Rank 3 completes its calls after rank 0's deadline: before rank 0 publishes that (``overtaken``), or after."""
    layout, wait = _layout(rank, 2, 1), stage_schedule._Runner._wait_for_all
    store = dist.distributed_c10d._get_default_store()
    before = store.timeout

    def wait_for_all(runner):
        if rank == 3:
            time.sleep(3)
        if rank == 0:
            store.set_timeout(timedelta(seconds=1))
            if overtaken:
                runner.store = _SlowToLook(store, runner.outcome_key)
        wait(runner)

    with mock.patch.object(stage_schedule._Runner, "_wait_for_all", wait_for_all):
        result = _refusal(_Engine(_Model(_stage_layers(layout))), _calls(0, []), layout)
    store.set_timeout(before)
    return (*result, stage_schedule._failure is not None)


def _absent_case(rank) -> tuple[str, float]:
    """Rank 1 completes its calls but never says so, like a rank that hangs. The others give up."""
    layout = _layout(rank, 2, 1)
    store = dist.distributed_c10d._get_default_store()
    before = store.timeout
    wait = stage_schedule._Runner._wait_for_all
    silent = (lambda _runner: time.sleep(4)) if rank == 1 else wait
    store.set_timeout(timedelta(seconds=2))
    with mock.patch.object(stage_schedule._Runner, "_wait_for_all", silent):
        result = _refusal(_Engine(_Model(_stage_layers(layout))), _calls(0, []), layout)
    store.set_timeout(before)
    return result


def _phase_case(rank, slow: bool) -> list[dict]:
    layout, lines = _layout(rank, 4, 1), []

    class Lines(logging.Handler):
        def emit(self, record):
            lines.append(json.loads(record.args[0]))

    logger, handler = logging.getLogger("arctic_platform.debug.phase_timer"), Lines()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    with mock.patch.dict(os.environ, ARCTIC_PHASE_PROFILE="all"):
        model = _Model(_stage_layers(layout))
        if slow and layout.stage == 0:
            model.register_forward_pre_hook(
                lambda _module, _args, kwargs: time.sleep(kwargs["input_ids"].shape[1] == _LENGTHS[_SLOW]),
                with_kwargs=True,
            )
        run_stage_schedule(_Engine(model), _calls(0, []), layout)
    logger.removeHandler(handler)
    return lines


def _refusal(engine, calls, layout) -> tuple[str, float]:
    start = time.monotonic()
    try:
        run_stage_schedule(engine, calls, layout)
    except RuntimeError as error:
        return f"{type(error).__name__}: {error}", time.monotonic() - start
    return "", time.monotonic() - start


def _failure_case(rank) -> dict:
    """Stage 2 fails in the forward of call 3. No process exits, so only the report can release the others."""
    layout = _layout(rank, 4, 1)
    model = _Model(_stage_layers(layout))
    model.failing_length = _LENGTHS[3] if layout.stage == 2 else None
    first = _refusal(_Engine(model), _calls(0, []), layout)
    model.failing_length = None
    if rank == 0:
        stage_schedule._failure = None  # as on a rank that was done before the failure and never heard of it
    return {"first": first, "again": _refusal(_Engine(model), _calls(0, []), layout)}


def _disagreement_cases(rank) -> dict:
    """Requests that some ranks cannot run or that differ between ranks, then one that is fine, without a reset."""
    from arctic_platform.model.implementations.moe.distributed import combine_replay

    layout, second = _layout(rank, 2, 1), rank % 2 == 1

    def swapped(calls):
        calls[0], calls[1] = calls[1], calls[0]

    def other(**fields):
        return lambda calls: [setattr(calls[1], name, value) for name, value in fields.items()]

    def shorter(count):
        return lambda calls: calls.__delitem__(slice(count, None))

    # name -> (the ranks that differ, their change to the calls)
    changes = {
        "no calls": ({1}, shorter(0)),
        "fewer calls": ({1, 3}, shorter(4)),
        "fewer calls in a pipeline": ({2, 3}, shorter(4)),
        "other order": ({1}, swapped),
        "other pack": ({3}, other(key="another")),
        "other width": ({2}, other(tokens=1000)),
        "padding": ({1}, other(padding=True)),
        "boundary": ({1}, other(boundary=True)),
        "no step in a pipeline": ({2, 3}, lambda calls: setattr(calls[-1], "boundary", False)),
        "evaluation": ({3}, None),
        "no frames": ({2}, None),
    }
    results = {}
    for name, (ranks, change) in changes.items():
        calls, model = _calls(0, []), _Model(_stage_layers(layout))
        model.combine_replay = combine_replay.CombineReplay()
        if rank in ranks and change is not None:
            change(calls)
        model.train(not (name == "evaluation" and rank in ranks))
        lost = name == "no frames" and rank in ranks
        with mock.patch.object(
            combine_replay, "_checkpoint_frame", (lambda: None) if lost else combine_replay._checkpoint_frame
        ):
            engine = _Engine(model)
            results[name] = (*_refusal(engine, calls, layout), len(stage_schedule._groups), len(engine.events))
    results["then"] = _refusal(_Engine(_Model(_stage_layers(layout))), _calls(0, []), layout)[0]
    _reset()
    calls = _calls(0, [])
    if second:  # the same announcement, but another tensor
        calls[2].forward_kwargs = calls[3].forward_kwargs
    results["not what was announced"] = _refusal(_Engine(_Model(_stage_layers(layout))), calls, layout)[0]
    return results


def _reset() -> None:
    """Forget the groups and the failure, as a new process would."""
    dist.barrier()
    stage_schedule._groups.clear()
    stage_schedule._failure = None


def _rank_main(rank, port, root):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(_WORLD), MASTER_ADDR="127.0.0.1")
    os.environ.update(MASTER_PORT=str(port))
    if is_deepspeed_available():
        import deepspeed.comm

        deepspeed.comm.init_distributed(dist_backend="gloo", auto_mpi_discovery=False, timeout=timedelta(seconds=120))
    else:
        dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    results = {}

    def run(name, case, *args, **kwargs):
        with open(f"{root}/at{rank}", "w") as f:
            f.write(str(name))
        results[name] = case(rank, *args, **kwargs)
        _reset()

    for name, (num_stages, sp_size) in _CASES.items():
        run(name, _plain_case, num_stages, sp_size)
    if is_deepspeed_available():
        for name, once_per_request in _ZERO_CASES.items():
            run(name, _deepspeed_case, once_per_request)
            run(("late failure", name), _late_failure_case, once_per_request)
        run("host add", _host_add_case)
    for overtaken in (True, False):
        run(("deadline", overtaken), _deadline_case, overtaken)
    run("phases", _phase_case, slow=False)
    run("slow", _phase_case, slow=True)
    run("disagreement", _disagreement_cases)
    run("absent", _absent_case)
    run("failure", _failure_case)
    torch.save(results, f"{root}/rank{rank}.pt")
    dist.barrier()
    os._exit(0)  # transfers left by the failure cases hold gloo's threads


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage_schedule")
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        context = torch.multiprocessing.spawn(_rank_main, args=(port, str(root)), nprocs=_WORLD, join=False)
        deadline = time.monotonic() + _DEADLINE_SECONDS
        try:
            while not context.join(timeout=5):
                if time.monotonic() > deadline:
                    at = [path.read_text() for path in sorted(root.glob("at*"))]
                    pytest.fail(f"the ranks hang; rank by rank they are in the case {at}")
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
    return [torch.load(root / f"rank{rank}.pt", weights_only=False) for rank in range(_WORLD)]


def _assert_same_bits(result) -> None:
    layout, whole, staged = result["layout"], result["whole"], result["staged"]
    last = layout.stage == layout.num_stages - 1
    assert len(staged["outputs"]) == (len(whole["outputs"]) if last else 0) and len(whole["outputs"]) >= len(_LENGTHS)
    for (loss, logits), (want_loss, want_logits) in zip(staged["outputs"], whole["outputs"]):
        torch_assert_equal(loss, want_loss)
        torch_assert_equal(logits, want_logits)
    # The parameters of this stage's layers, plus the embedding or the head.
    ends = (layout.stage == 0) + last
    requests = len(whole["outputs"]) // len(_LENGTHS)
    assert len(staged["gradients"]) == (2 * len(_stage_layers(layout)) + ends) * requests
    for name, tensor in staged["gradients"].items():
        assert tensor.dtype == whole["gradients"][name].dtype
        torch_assert_equal(tensor, whole["gradients"][name], msg=f"gradient {name}")
    assert any(gradient.any() for gradient in staged["gradients"].values())


@pytest.mark.parametrize("case", _CASES)
def test_stages_give_the_same_bits(ranks, case):
    for result in ranks:
        _assert_same_bits(result[case])


@pytest.mark.parametrize("case", _CASES)
def test_boundary_flag_and_packs_in_flight(ranks, case):
    for result in ranks:
        layout, staged = result[case]["layout"], result[case]["staged"]
        assert staged["boundaries"] == [False] * (len(_LENGTHS) - 1) + [True]
        assert staged["most_in_flight"] == layout.num_stages - layout.stage


@pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")
@pytest.mark.parametrize("case", _ZERO_CASES)
def test_stages_give_the_same_bits_under_zero2(ranks, case):
    for result in ranks:
        _assert_same_bits(result[case])
        whole, staged = result[case]["whole"], result[case]["staged"]
        # DeepSpeed sees every backward as the first after a forward, as it does without stages.
        assert whole["seen"] == staged["seen"] == [False] * len(_LENGTHS) * len(_REQUESTS)
        # The sums need more than bf16's bits: they were accumulated in FP32.
        assert any((g.bfloat16().float() != g).any() for g in staged["gradients"].values())
        previous = "start"
        for request, steps in enumerate(_REQUESTS):
            for name, weight in staged["weights"][request].items():
                torch_assert_equal(weight, whole["weights"][request][name], msg=f"weight {name}")
                assert torch.equal(weight, staged["weights"][previous][name]) != steps, name
            previous = request


@pytest.mark.parametrize("case", _CASES)
def test_a_forward_follows_its_own_kwargs(ranks, case):
    for result in ranks:
        events = result[case]["staged"]["events"]
        assert [event[1] for event in events if event[0] == "kwargs"] == list(_LENGTHS)
        for event, after in zip(events, events[1:]):
            if event[0] == "kwargs":
                assert after == ("forward", event[1])
        assert [event[1] for event in events if event[0] == "completed"] == list(range(len(_LENGTHS)))
        assert all((event[0] == "backward") == (after[0] == "completed") for event, after in zip(events, events[1:]))


def test_phase_lines(ranks):
    """A line per cycle: a forward, the backward after it, and the exchanges that brought both what they waited for."""
    for stage, result in enumerate(ranks):
        lines, ahead, count = result["phases"], 3 - stage, len(_LENGTHS)
        assert len(lines) == count + ahead
        assert len({line["request"] for line in lines}) == 1
        for number, line in enumerate(lines):
            assert {"call_s", "idle_s", "transfer_s"} <= line.keys()
            assert ("fwd_s" in line) == (number < count)
            assert ("bwd_s" in line) == (number >= ahead)
            forward, backward = line.get("fwd_call"), line.get("bwd_call")
            assert forward == (number if number < count else None)
            assert backward == (number - ahead if number >= ahead else None)
            assert line.get("fwd_tokens") == (None if forward is None else _LENGTHS[forward])
            assert line.get("bwd_tokens") == (None if backward is None else _LENGTHS[backward])
            # The previous stage's side: this forward's input, and the gradient that the backward before it left. The
            # next stage's: this forward's output, and this backward's gradient.
            assert ("previous" in line["transfer"]) == (stage > 0)
            assert ("next" in line["transfer"]) == (stage < 3)


def test_the_slow_pack_is_on_its_own_line(ranks):
    """Stage 0 is slow in the forward of one pack: stage 1 waits for it in that pack's line."""
    waits = [line["transfer"]["previous"] for line in ranks[1]["slow"]]
    assert waits.index(max(waits)) == _SLOW and max(waits) > 0.5
    assert ranks[0]["slow"][_SLOW]["fwd_s"] > 0.5


def _refused(match, module=None):
    layout = _layout(0, 1, 1)
    model = _Model() if module is None else module
    with pytest.raises(NotImplementedError, match=match):
        run_stage_schedule(_Engine(model), [], layout)


def test_unsupported_features_are_refused(monkeypatch):
    from arctic_platform.debug import training
    from arctic_platform.model.implementations.gpu.activation_offload import install_activation_offload
    from arctic_platform.model.implementations.moe.distributed import combine_replay

    run_stage_schedule(_Engine(_Model()), [], _layout(0, 1, 1))
    with torch.no_grad():
        _refused("forward-only")
    _refused("forward-only", _Model().eval())
    offloaded = _Model()
    install_activation_offload(offloaded)
    _refused("activation offload", offloaded)
    replaying = _Model()
    replaying.combine_replay = combine_replay.CombineReplay()
    run_stage_schedule(_Engine(replaying), [], _layout(0, 1, 1))
    with mock.patch.object(combine_replay, "_checkpoint_frame", lambda: None):
        with pytest.raises(RuntimeError, match="does not expose checkpoint frames"):
            run_stage_schedule(_Engine(replaying), [], _layout(0, 1, 1))
    with mock.patch.object(training, "_active", object()):
        _refused("router-replay trace")
    monkeypatch.setenv("ARCTIC_PHASE_PROFILE", "1")
    monkeypatch.setenv("ARCTIC_PHASE_PROFILE_DETAIL", "1")
    _refused("ARCTIC_PHASE_PROFILE_DETAIL")


def test_a_failure_reaches_every_rank(ranks):
    for rank, result in enumerate(ranks):
        message, seconds = result["failure"]["first"]
        assert "failed in forward of call 3, stage 2, rank 2: ValueError: injected failure" in message
        assert (f"stage {rank}, rank {rank}, because another rank failed" in message) == (rank != 2)
        assert seconds < 30 and message.startswith("StageRequestError: ")
        again = result["failure"]["again"][0]  # also on the rank that did not hear of the failure
        assert "StageAgreementError: 3 rank(s) cannot run" in again and "an earlier schedule failed" in again


@pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")
@pytest.mark.parametrize("case", _ZERO_CASES)
def test_no_rank_returns_when_the_last_call_fails_elsewhere(ranks, case):
    """Else it would enter the exchange of the accumulated gradients and wait there for the failed rank."""
    for result in ranks:
        failure = result["late failure", case]
        assert failure["message"].startswith("StageRequestError: ")
        assert "failed in backward of call 6, stage 0, rank 0: ValueError: injected failure" in failure["message"]
        assert failure["seconds"] < 30 and failure["latched"]


@pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")
def test_a_failed_add_on_the_host_reaches_every_stage(ranks):
    """The exchange after the schedule tells only the ranks of one stage; the others would then wait in the step."""
    for result in ranks:
        failure = result["host add"]
        assert "failed in the end of the request, stage 0, rank 0: RuntimeError: " in failure["message"]
        assert "a host gradient add failed" in failure["message"]
        assert failure["seconds"] < 30 and failure["latched"]


def test_ranks_agree_on_a_request_that_ends_at_the_deadline(ranks):
    """The outcome published first holds on every rank, also on the one that gave up."""
    for result in ranks:
        assert result["deadline", True][::2] == ("", False)
        message, _, latched = result["deadline", False]
        assert "TimeoutError: 1 of 4 ranks have neither completed their calls nor failed" in message and latched


def test_the_last_wait_ends_when_a_rank_never_reports(ranks):
    for rank, result in enumerate(ranks):
        message, seconds = result["absent"]
        assert ("1 of 4 ranks have neither completed their calls nor failed" in message) == (rank != 1)
        assert message.startswith("StageRequestError: ") == (rank != 1) and seconds < 30


_DISAGREEMENTS = {
    "no calls": "different numbers of calls: 0 on ranks [1]; 7 on ranks [0, 2, 3]",
    "fewer calls": "different numbers of calls: 4 on ranks [1, 3]; 7 on ranks [0, 2]",
    "fewer calls in a pipeline": "different numbers of calls: 4 on ranks [2, 3]; 7 on ranks [0, 1]",
    "other order": "ranks 0 and 1 of pipeline 0 run different packs at position 0",
    "other pack": "ranks 2 and 3 of pipeline 1 run different packs at position 1",
    "other width": "ranks 2 and 3 of pipeline 1 run different packs at position 1",
    "padding": "ranks 0 and 1 of pipeline 0 run different packs at position 1",
    "boundary": "ranks 0 and 1 of pipeline 0 run different packs at position 1",
    "no step in a pipeline": "a step follows on ranks [0, 1] but not on ranks [2, 3]",
    "evaluation": "1 rank(s) cannot run the stage schedule: rank 3: NotImplementedError: stages do not support",
    "no frames": "1 rank(s) cannot run the stage schedule: rank 2: RuntimeError: combine replay: this PyTorch",
}


@pytest.mark.parametrize("name", _DISAGREEMENTS)
def test_all_ranks_refuse_a_request_they_do_not_agree_on(ranks, name):
    messages = {result["disagreement"][name][0] for result in ranks}
    assert len(messages) == 1 and messages.pop().startswith("StageAgreementError: ")
    for result in ranks:
        message, seconds, groups, computed = result["disagreement"][name]
        assert _DISAGREEMENTS[name] in message and seconds < 30
        assert groups == computed == 0  # no group was created and nothing ran


def test_a_disagreement_does_not_end_the_engine(ranks):
    assert all(result["disagreement"]["then"] == "" for result in ranks)


def test_a_pack_must_have_the_width_it_announced(ranks):
    for result in ranks:
        assert "tokens on each of 1 ranks; the call announced 2" in result["disagreement"]["not what was announced"]
