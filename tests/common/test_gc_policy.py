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

"""The opt-in garbage-collection policy and the phase timer's collector counts, entered through the worker's request
methods: full collections leave the model calls and run between requests, and the logged lines show where they ran."""

import gc
import json
import logging
import types
import weakref

import pytest
import torch

from arctic_platform.common import gc_policy
from arctic_platform.common.deepspeed_engine import OptimizerSettings
from arctic_platform.common.deepspeed_engine import initialize_training_engine
from arctic_platform.common.deepspeed_worker import DeepSpeedWorker
from arctic_platform.debug import phase_timer


@pytest.fixture(autouse=True)
def _collector(monkeypatch):
    """Restores the collector, the policy and the timers after each test."""
    threshold, frozen = gc.get_threshold(), gc.get_freeze_count()
    for env in (gc_policy.ENV, phase_timer.PROFILE_ENV, phase_timer.PROFILE_GC_ENV, phase_timer.PROFILE_DETAIL_ENV):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(phase_timer, "_ON", False)
    monkeypatch.setattr(phase_timer, "_CALL", dict(phase_timer._CALL, index=-1, end=None, open=[]))
    phase_timer._GC.clear()
    yield
    if phase_timer._gc_callback in gc.callbacks:
        gc.callbacks.remove(phase_timer._gc_callback)
    phase_timer._GC.clear()
    gc_policy._ON = False
    if gc.get_freeze_count() > frozen:
        gc.unfreeze()
    gc.set_threshold(*threshold)


class _Cycle:
    def __init__(self):
        self.me = self


def _allocate() -> list:
    """Container objects that outlive the younger generations, as a long call's do: more than a quarter of the
    collected heap, which starts a full collection under the default thresholds."""
    return [[i] for i in range(len(gc.get_objects()) // 2 + 100_000)]


def _full_collections(fn) -> int:
    runs = []

    def count(when, info):
        if when == "stop" and info["generation"] == 2:
            runs.append(1)

    gc.callbacks.append(count)
    try:
        fn()
    finally:
        gc.callbacks.remove(count)
    return len(runs)


def _worker() -> DeepSpeedWorker:
    """A worker whose request runs one profiled model call that allocates like a long call."""
    worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)

    def request(batch, backward):
        phase_timer.begin_call()
        with phase_timer.phase("fwd"):
            kept = _allocate()
        phase_timer.end_call()
        return dict(kept=len(kept))

    worker._forward_maybe_backward = request
    return worker


def _lines(caplog) -> list[dict]:
    prefix = "phase profile: "
    return [json.loads(r.getMessage().removeprefix(prefix)) for r in caplog.records if r.name == phase_timer.__name__]


@pytest.mark.parametrize("value", [None, "0"])
def test_off_leaves_the_collector_as_configured(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(gc_policy.ENV, value)
    threshold, frozen = gc.get_threshold(), gc.get_freeze_count()
    gc_policy.after_startup()
    assert gc.get_threshold() == threshold and gc.get_freeze_count() == frozen
    assert _full_collections(gc_policy.after_request) == 0
    gc.collect()  # the long-lived count that gates the next full collection is the one this records
    assert _full_collections(lambda: _allocate()) > 0  # the default collector runs full collections itself


def test_on_moves_full_collections_out_of_requests_and_frees_cycles_between_them(monkeypatch):
    monkeypatch.setenv(gc_policy.ENV, "1")
    (young, middle, _), frozen = gc.get_threshold(), gc.get_freeze_count()
    gc_policy.after_startup()
    assert gc.get_freeze_count() > frozen and gc.get_threshold() == (young, middle, gc_policy._FULL_THRESHOLD)
    cycle = _Cycle()
    dead = weakref.ref(cycle)
    del cycle
    kept = []
    assert _full_collections(lambda: kept.append(_allocate())) == 0
    assert _full_collections(lambda: _allocate()) == 0
    assert _full_collections(gc_policy.after_request) == 1 and dead() is None


@pytest.mark.parametrize("value", ["2", "true", ""])
def test_a_value_other_than_0_or_1_raises_at_start_up(monkeypatch, value):
    monkeypatch.setenv(gc_policy.ENV, value)
    with pytest.raises(ValueError, match=gc_policy.ENV):
        gc_policy.after_startup()


@pytest.mark.parametrize("policy", ["0", "1"])
def test_the_lines_show_where_the_full_collections_ran(monkeypatch, caplog, policy):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    monkeypatch.setenv(phase_timer.PROFILE_GC_ENV, "1")
    monkeypatch.setenv(gc_policy.ENV, policy)
    gc_policy.after_startup()
    gc.collect()
    worker = _worker()
    for _ in range(3):
        worker.forward_backward({})
    lines = _lines(caplog)
    assert len(lines) == 3
    for line in lines:
        for runs in (line.get("gc", {}) | line.get("gc_idle", {})).values():
            assert runs[0] >= 1 and 0 <= runs[2] <= runs[1]
    in_calls = sum(line.get("gc", {}).get("2", [0])[0] for line in lines)
    between = [line.get("gc_idle", {}).get("2", [0])[0] for line in lines[1:]]
    if policy == "1":
        assert in_calls == 0 and between == [1, 1]
    else:
        assert in_calls > 0


def test_a_collection_while_the_line_is_built_counts_towards_the_next_call(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    monkeypatch.setenv(phase_timer.PROFILE_GC_ENV, "1")

    def rounding(value, digits=None):
        if digits == 4:  # only the collector counts round to 4 digits: collect while the line reads them
            gc.collect(0)
        return round(value, digits)

    phase_timer.begin_call()
    gc.collect(0)
    phase_timer._GC.pop("gc_idle", None)
    monkeypatch.setattr(phase_timer, "round", rounding, raising=False)
    phase_timer.end_call()
    monkeypatch.undo()
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    phase_timer.begin_call()
    phase_timer.end_call()
    first, second = _lines(caplog)
    assert first["gc"]["0"][0] >= 1 and "gc_idle" not in first and second["gc_idle"]["0"][0] >= 1


@pytest.mark.parametrize("request_method", ["forward_backward", "forward_no_grad", "compute_log_probs"])
def test_every_request_runs_one_full_collection_after_it(monkeypatch, request_method):
    monkeypatch.setenv(gc_policy.ENV, "1")
    gc_policy.after_startup()
    worker = _worker()
    worker.engine = lambda **kwargs: types.SimpleNamespace(logits=torch.randn(1, kwargs["input_ids"].shape[1], 8))
    worker._device = "cpu"
    batch = dict(batch=dict(input_ids=torch.randint(0, 8, (1, 5))), meta={}, processing={})
    assert _full_collections(lambda: getattr(worker, request_method)(batch)) == 1


def test_a_collection_during_the_calls_closing_synchronization_counts_towards_that_call(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    monkeypatch.setenv(phase_timer.PROFILE_GC_ENV, "1")

    class Event:
        def record(self):
            pass

        def elapsed_time(self, end):
            return 0.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing: Event())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: gc.collect(1))  # the host waits inside the call's time
    for _ in range(2):
        phase_timer.begin_call()
        phase_timer.end_call()
    first, second = _lines(caplog)
    assert first["gc"]["1"][0] == 1 and "1" not in second.get("gc_idle", {})


def test_without_the_switch_the_line_has_no_collector_counts(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    callbacks = len(gc.callbacks)
    _worker().forward_backward({})
    (line,) = _lines(caplog)
    assert "gc" not in line and "gc_idle" not in line and len(gc.callbacks) == callbacks


class _Engine:
    """Stands in for the DeepSpeed engine that a server gets from initialize_training_engine and steps itself."""

    def __init__(self, fail=False, micro_batches=1):
        self.steps, self.fail, self.micro_batches, self.micro_steps = [], fail, micro_batches, 0

    def is_gradient_accumulation_boundary(self):
        return (self.micro_steps + 1) % self.micro_batches == 0

    def step(self, *args, **kwargs):
        self.micro_steps += 1
        if self.fail:
            raise RuntimeError("step")
        self.steps.append((args, kwargs))
        return "stepped"


def _initialize(monkeypatch, engine, optimizer=True):
    # DeepSpeed returns an optimizer object for a job without one too
    monkeypatch.setattr("deepspeed.initialize", lambda *, optimizer="dummy", **kwargs: (engine, optimizer, None, None))
    return initialize_training_engine(
        torch.nn.Linear(1, 1),
        {"train_micro_batch_size_per_gpu": 1},
        optimizer=OptimizerSettings(name="torch_adamw", fused=False) if optimizer else None,
        ep_size=1,
        mpu=None,
        model_path="unused",
        rank=0,
    )[0]


def test_an_engine_a_server_drives_itself_collects_after_each_step_and_not_in_calls(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    monkeypatch.setenv(phase_timer.PROFILE_GC_ENV, "1")
    monkeypatch.setenv(gc_policy.ENV, "1")
    frozen = gc.get_freeze_count()
    engine = _initialize(monkeypatch, _Engine())
    assert gc.get_freeze_count() > frozen
    assert [r.name for r in caplog.records if "start-up objects" in r.getMessage()] == [gc_policy.__name__]
    kept = []
    for _ in range(3):  # requests of two calls and a step
        for _ in range(2):
            phase_timer.begin_call()
            with phase_timer.phase("fwd"):
                kept.append(_allocate())
            phase_timer.end_call()
        assert engine.step(1, closure=None) == "stepped"
    assert engine.steps == [((1,), {"closure": None})] * 3
    lines = _lines(caplog)
    assert len(lines) == 6 and not any("2" in line.get("gc", {}) for line in lines)
    assert [line.get("gc_idle", {}).get("2", [0])[0] for line in lines[1:]] == [0, 1, 0, 1, 0]


@pytest.mark.parametrize("value, optimizer", [(None, True), ("0", True), ("1", False)])
def test_the_policy_off_or_no_optimizer_leaves_the_engine_and_the_collector_alone(monkeypatch, value, optimizer):
    if value is not None:
        monkeypatch.setenv(gc_policy.ENV, value)
    threshold, frozen = gc.get_threshold(), gc.get_freeze_count()
    engine = _initialize(monkeypatch, _Engine(), optimizer)
    assert "step" not in vars(engine) and gc.get_threshold() == threshold and gc.get_freeze_count() == frozen


def test_a_failed_step_raises_its_own_error_and_still_collects(monkeypatch):
    monkeypatch.setenv(gc_policy.ENV, "1")
    engine = _initialize(monkeypatch, _Engine(fail=True))

    def step():
        with pytest.raises(RuntimeError, match="step"):
            engine.step()

    assert _full_collections(step) == 1


def test_only_the_step_that_ends_the_accumulation_collects(monkeypatch):
    monkeypatch.setenv(gc_policy.ENV, "1")
    engine = _initialize(monkeypatch, _Engine(micro_batches=3))
    assert [_full_collections(engine.step) for _ in range(6)] == [0, 0, 1, 0, 0, 1]


def test_a_dropped_engine_is_freed_before_the_next_one_is_built(monkeypatch):
    monkeypatch.setenv(gc_policy.ENV, "1")
    last, alive = [lambda: None], []

    def build(**kwargs):
        alive.append(last[0]() is not None)
        engine = _Engine()
        last[0] = weakref.ref(engine)
        return engine, None, None, None

    monkeypatch.setattr("deepspeed.initialize", build)
    for _ in range(2):
        initialize_training_engine(
            torch.nn.Linear(1, 1),
            {"train_micro_batch_size_per_gpu": 1},
            optimizer=OptimizerSettings(name="torch_adamw", fused=False),
            ep_size=1,
            mpu=None,
            model_path="unused",
            rank=0,
        )
        gc.collect()
        assert last[0]() is not None  # frozen, although nothing outside its own cycle holds it
    assert alive == [False, False]


def test_an_engine_built_with_the_policy_off_gets_the_configured_collector_back(monkeypatch):
    threshold = gc.get_threshold()
    monkeypatch.setenv(gc_policy.ENV, "1")
    for _ in range(2):  # the second one must not take the first one's threshold for the configured one
        _initialize(monkeypatch, _Engine())
    raised, frozen = gc.get_threshold(), gc.get_freeze_count()
    monkeypatch.setenv(gc_policy.ENV, "0")
    engine = _initialize(monkeypatch, _Engine())
    assert "step" not in vars(engine) and gc.get_threshold() == threshold != raised
    assert gc.get_freeze_count() < frozen / 10  # CPython 3.12 keeps its own immortal objects frozen
