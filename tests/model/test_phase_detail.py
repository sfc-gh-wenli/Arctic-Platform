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
"""The phase timers' detail line, on the same tiny GLM-5.3 call as test_phase_timer.py."""

import contextlib
import json
import logging
import sys
import threading
import time
import types

import pytest
import torch

from arctic_platform.debug import phase_detail
from arctic_platform.debug import phase_timer
from arctic_platform.model.implementations.glm53 import context_parallel as cp
from tests.model.test_phase_timer import FORWARD
from tests.model.test_phase_timer import _call
from tests.model.test_phase_timer import _cpu_kernels  # noqa: F401  # an autouse fixture
from tests.model.test_phase_timer import _Engine
from tests.model.test_phase_timer import fake_cuda

BACKWARD = dict(hc_grad=8, kda_grad=1, kda_kernel_grad=1, attn_grad=1, mlp_grad=2, experts_grad=2)
PROFILE, DETAIL = "phase profile: ", "phase detail: "


@pytest.fixture
def detail_on(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "all")
    monkeypatch.setenv(phase_timer.PROFILE_DETAIL_ENV, "1")


def _messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == phase_timer.__name__]


def _lines(caplog, prefix: str = DETAIL) -> list[dict]:
    return [json.loads(m.removeprefix(prefix)) for m in _messages(caplog) if m.startswith(prefix + "{")]


def _same(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in first)


@pytest.fixture
def clock(monkeypatch):
    """The host clock, moved by hand, without CUDA: ``clock[0] += seconds``."""
    now = [100.0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    return now


@pytest.mark.parametrize("checkpointing", [True, False])
def test_the_detail_adds_a_line_and_no_synchronization_and_changes_no_value(monkeypatch, caplog, checkpointing):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    plain = _call(_Engine(checkpointing))
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    engine = _Engine(checkpointing)
    syncs = fake_cuda(monkeypatch)
    profiled = _call(engine)
    assert len(syncs) == 1
    monkeypatch.setenv(phase_timer.PROFILE_DETAIL_ENV, "1")
    detailed = _call(engine)
    assert len(syncs) == 2  # the one that ends every profiled call
    assert _same(plain, profiled) and _same(plain, detailed)
    assert vars(engine.optimizer) == dict(reduces=2) and phase_timer._DETAIL is None and not phase_timer.DETAIL_ON

    (first, second), (detail,) = _lines(caplog, PROFILE), _lines(caplog)
    assert list(first) == list(second) and all(list(first[top]) == list(second[top]) for top in ("fwd", "bwd"))
    assert (detail["call"], detail["rank"], detail["incomplete"]) == (1, 0, 0)
    model = {"experts", "kda_kernel"}
    assert detail["fwd"].keys() == FORWARD | model | {"total", "unnamed"}
    recompute = FORWARD - {"lm_head"} | model if checkpointing else set()
    assert detail["bwd"].keys() == recompute | BACKWARD.keys() | {"lm_head_grad", "zero_reduce", "total", "unnamed"}
    assert {name: detail["bwd"][name][0] for name in BACKWARD} == BACKWARD
    for top in ("fwd", "bwd"):
        totals = [detail[top].pop(name) for name in ("total", "unnamed")]
        assert all(len(some) == 3 and min(some) >= 0 for some in detail[top].values())
        assert all(0 <= unnamed <= total for total, unnamed in zip(*totals, strict=True))
        assert totals[0][0] == pytest.approx(second[f"{top}_s"], abs=0.005)


def test_an_unprofiled_call_makes_no_detail_call(monkeypatch):
    def refuse(*_):
        raise AssertionError("called with the detail off")

    for name in ("open_detail", "backward_parts", "_begin_detail"):
        monkeypatch.setattr(phase_timer, name, refuse)
    _call(_Engine())
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    _call(_Engine())


def test_host_and_device_seconds_tell_a_busy_host_from_a_wait(monkeypatch, caplog, detail_on, clock):
    """On a device clock beside the host's, where queued work runs in order after the host issued it."""
    device = [100.0]

    class Event:
        def __init__(self, enable_timing):
            pass

        def record(self):
            self.at = device[0] = max(device[0], clock[0])

        def elapsed_time(self, end):
            return (end.at - self.at) * 1000

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        device[0] += 3  # work no span names
        with phase_timer.phase("block"):
            clock[0] += 0.5  # only a block names it
            with phase_timer.phase("moe"):
                clock[0] += 7  # the host is busy, and the device runs dry
        with phase_timer.phase("moe_combine_grad"):
            device[0] += 2  # the device waits, and the host goes on
    phase_timer.end_call()
    line = _lines(caplog)[0]["bwd"]
    assert line["moe"] == [1, 4.5, 7] and line["moe_combine_grad"] == [1, 2, 0]
    assert line["total"] == [9.5, 7.5] and line["unnamed"] == [3, 0.5]


def test_unnamed_counts_nested_time_once_and_only_time_inside_the_phase(caplog, detail_on, clock):
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        clock[0] += 8
        late = phase_timer.open_detail("mlp_grad")
        with phase_timer.phase("moe"):
            clock[0] += 2
    clock[0] += 5
    late.close()
    phase_timer.end_call()
    line = _lines(caplog)[0]["bwd"]
    assert line["mlp_grad"] == [1, 7, 7] and line["total"] == [10, 10] and line["unnamed"] == [8, 8]


def test_a_full_call_keeps_its_enclosing_phase_and_is_marked_incomplete(monkeypatch, caplog, detail_on, clock):
    monkeypatch.setattr(phase_detail, "MAX_SPANS", 3)
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        with phase_timer.phase("block"):
            for _ in range(10):
                with phase_timer.phase("moe"):
                    clock[0] += 1
        assert len(phase_timer._DETAIL.done) == 2
    with phase_timer.phase("loss"):
        clock[0] += 1
    phase_timer.end_call()
    line = _lines(caplog)[0]
    assert line["incomplete"] == 9 and line["bwd"]["block"] == [1, 10, 10] and line["bwd"]["moe"] == [1, 1, 1]
    assert line["bwd"]["total"] == [10, 10] and line["loss"]["total"] == [1, 1]


def test_a_long_line_loses_its_shortest_spans_and_is_marked_incomplete(caplog, detail_on, clock):
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        for index in range(400):
            with phase_timer.phase(f"a_part_{index}"):
                clock[0] += index + 1
    phase_timer.end_call()
    line = _lines(caplog)[0]
    assert len(_messages(caplog)[1]) <= phase_detail.MAX_LINE
    assert line["incomplete"] == 400 - (len(line["bwd"]) - 2) > 0
    assert "a_part_399" in line["bwd"] and "a_part_0" not in line["bwd"]


def test_consecutive_one_token_rows_are_one_span(caplog, detail_on):
    indexer = _Engine().module.model.language_model.layers[1].self_attn.indexer
    hidden, residual = torch.randn(1, 12, indexer.wk.in_features), torch.randn(1, 12, indexer.wq_b.in_features)
    boundaries = torch.tensor([0, 1, 9, 10, 11, 12], dtype=torch.int32)
    arguments = indexer, hidden, residual, torch.ones(1, 12, dtype=torch.bool), boundaries
    plain = cp._select_sparse_indices(*arguments, cp_group=None, cp_rank=0)
    phase_timer.begin_call()
    with phase_timer.phase("fwd"):
        assert torch.equal(cp._select_sparse_indices(*arguments, cp_group=None, cp_rank=0), plain)
        assert [entry[1] for entry in phase_timer._DETAIL.done].count("indexer_row1") == 2
    phase_timer.end_call()
    line = _lines(caplog)[0]
    assert line["fwd"]["indexer_row1"][0] == 4 and line["incomplete"] == 0


def test_the_reload_span_holds_the_wait_for_the_copy(monkeypatch, caplog, detail_on, clock):
    from arctic_platform.model.implementations.gpu import activation_offload

    manager = activation_offload.ActivationOffloadManager()
    slot = types.SimpleNamespace()
    manager._next_id, manager._order, manager._slots, manager.keep_last_n = 0, [], {}, 0
    monkeypatch.setattr(manager, "_eligible", lambda tensor: tensor.is_floating_point())
    monkeypatch.setattr(manager, "_ensure_streams", lambda device: None)
    monkeypatch.setattr(manager, "_append_order", manager._order.append)
    monkeypatch.setattr(manager, "_start_offload", lambda slot: clock.__setitem__(0, clock[0] + 2))
    monkeypatch.setattr(manager, "_pull", lambda slot_id: clock.__setitem__(0, clock[0] + 3) or slot)
    phase_timer.begin_call()
    with phase_timer.phase("fwd"):
        packed, resident = manager.pack(torch.ones(2)), manager.pack(torch.arange(2))
    with phase_timer.phase("bwd"):
        assert manager.unpack(packed) is slot and manager.unpack(resident) is resident[1]
    phase_timer.end_call()
    line = _lines(caplog)[0]
    assert line["fwd"]["offload"] == [1, 2, 2] and line["bwd"]["reload"] == [1, 3, 3]


@pytest.mark.parametrize("backend", ["ucclep", "deepep"])
def test_dispatch_and_combine_name_what_the_caller_submits_and_consumes(monkeypatch, caplog, detail_on, backend):
    from tests.model.test_glm53_fp32_math import _import_ep_backend

    ep = _import_ep_backend(backend)
    monkeypatch.setattr(ep, "_sync_dispatch", lambda handle_id: None)
    pending = types.SimpleNamespace(
        hidden_states=1, dispatched_indices=2, dispatched_scores=3, handle_id=torch.tensor(0)
    )
    phase_timer.begin_call()
    with phase_timer.phase("fwd"):
        assert ep.finalize_dispatch_rows(pending) == (1, 2, 3)
        ep.sync_combine()
    phase_timer.end_call()
    assert _lines(caplog, PROFILE)[0]["fwd"].keys() == {"moe_dispatch", "moe_combine"}
    assert _lines(caplog)[0]["fwd"].keys() == {"dispatch_consume", "combine_consume", "total", "unnamed"}


def test_configurations_autotuned_during_the_call_are_counted(monkeypatch, caplog, detail_on):
    """``triton.autotune`` makes module-level objects, which ``triton.heuristics`` may wrap; a config has no ``fn``."""

    class Autotuner:
        def __init__(self, fn=None):
            self.fn, self.cache = fn, {"seen": 1}

    Autotuner.__module__ = "triton.runtime.autotuner"
    config, heuristics = (type(name, (), {"__module__": Autotuner.__module__})() for name in ("Config", "Heuristics"))
    library, kernels = types.ModuleType(Autotuner.__module__), types.ModuleType("kernels_for_this_test")
    library.Autotuner, kernels.config, kernels.chunk = Autotuner, config, heuristics
    heuristics.fn = kernels.alias = tuner = Autotuner()
    monkeypatch.setitem(sys.modules, library.__name__, library)
    monkeypatch.setitem(sys.modules, kernels.__name__, kernels)
    for new in (2, 0):
        phase_timer.begin_call()
        tuner.cache.update((len(tuner.cache) + index, 1) for index in range(new))
        phase_timer.end_call()
    assert [line["autotuned"] for line in _lines(caplog)] == [2, 0]


class _Unprintable(Exception):
    def __str__(self):
        raise RuntimeError("unprintable")


OPERATIONS = [
    (phase_detail, "_stamp"),
    (phase_detail, "_covered"),
    (phase_detail, "tuned_configs"),
    (phase_detail.CallDetail, "_start"),
    (phase_detail.CallDetail, "_open"),
    (phase_detail.CallDetail, "_close"),
    (phase_detail.CallDetail, "_report"),
    (phase_detail.CallDetail, "_bounded"),
    (phase_detail.BackwardParts, "_register"),
    (phase_detail.BackwardParts, "_reached"),
]


def _fail_after(monkeypatch, owner, name: str, calls: int) -> list:
    """Makes ``owner.name`` raise from its call number ``calls`` on; returns the failures it had."""
    plain, seen, failures = getattr(owner, name), [], []

    def failing(*args):
        seen.append(1)
        if len(seen) > calls:
            failures.append(1)
            raise _Unprintable
        return plain(*args)

    monkeypatch.setattr(owner, name, staticmethod(failing) if name == "_bounded" else failing)
    return failures


@pytest.mark.parametrize("calls", [0, 1, 40])
@pytest.mark.parametrize("owner, name", OPERATIONS, ids=[name for _, name in OPERATIONS])
def test_a_failure_in_any_operation_ends_the_detail_and_nothing_else(
    monkeypatch, caplog, detail_on, owner, name, calls
):
    engine, plain = _Engine(), _call(_Engine())
    caplog.clear()
    with monkeypatch.context() as patch:
        failures = _fail_after(patch, owner, name, calls)
        assert _same(plain, _call(engine))
    if failures:
        assert len(failures) == 1 and _lines(caplog) == [] and len(_lines(caplog, PROFILE)) == 1
        assert _messages(caplog)[1] == "phase detail: dropped for call 1 after its own _Unprintable"
    else:
        assert calls > 0 and len(_lines(caplog)) == 1
    assert phase_timer._CALL["open"] == [] and not phase_timer.DETAIL_ON
    _call(engine)
    assert _lines(caplog)[-1]["call"] == 2 and _lines(caplog)[-1]["incomplete"] == 0


@pytest.mark.parametrize("owner, name", OPERATIONS, ids=[name for _, name in OPERATIONS])
def test_a_failure_in_any_operation_leaves_the_trainings_own_exception(monkeypatch, caplog, detail_on, owner, name):
    engine = _Engine()
    engine.fail = error = RuntimeError("out of memory")
    _fail_after(monkeypatch, owner, name, 0)
    with pytest.raises(RuntimeError) as raised:
        _call(engine)
    assert raised.value is error and _messages(caplog) == []
    assert phase_timer._DETAIL is None and phase_timer._CALL["open"] == []

    phase_timer.begin_call()
    if name not in ("_start", "tuned_configs", "_stamp"):
        # The span's own close fails while the exception passes through it.
        monkeypatch.setattr(phase_detail, "_stamp", lambda: 1 / 0)
    with pytest.raises(RuntimeError) as raised, phase_timer.phase("fwd"):
        raise error
    assert raised.value is error


def test_a_failed_call_logs_and_keeps_nothing(monkeypatch, caplog, detail_on):
    engine, details = _Engine(), []
    begin = phase_timer._begin_detail
    monkeypatch.setattr(phase_timer, "_begin_detail", lambda o: begin(o) or details.append(phase_timer._DETAIL))
    engine.fail = RuntimeError("out of memory")
    with pytest.raises(RuntimeError):
        _call(engine)
    assert _messages(caplog) == [] and details[0].closed
    assert (details[0].open, details[0].done, details[0].base) == ({}, [], None)


def test_a_call_that_begins_inside_another_gets_no_detail_and_harms_none(caplog, detail_on):
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        with phase_timer.phase("moe"):
            pass
        phase_timer.begin_call()  # the profile line's own behaviour: it ends the first call
        assert not phase_timer.DETAIL_ON
        with phase_timer.phase("fwd"):
            pass
        phase_timer.end_call()
    phase_timer.begin_call()
    phase_timer.end_call()
    first, third = _lines(caplog)
    assert (first["call"], first["incomplete"], third["call"], third["incomplete"]) == (0, 1, 2, 0)
    assert "total" not in first["bwd"] and "bwd" not in third
    assert (
        sum(m == "phase detail: none for a call that began before the last one ended" for m in _messages(caplog)) == 1
    )


def test_a_graph_that_outlives_its_call_reports_into_no_other_and_keeps_nothing(caplog, detail_on):
    x = torch.ones(2, requires_grad=True)
    phase_timer.begin_call()
    detail = phase_timer._DETAIL
    with phase_timer.phase("fwd"):
        middle = x * 2
        out = middle * 3
        parts = phase_timer.backward_parts()
        parts.cross(out, "mlp_grad")
        parts.cross(middle, None)
    phase_timer.end_call()
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        out.sum().backward()
    phase_timer.end_call()
    assert x.grad.tolist() == [6, 6] and _lines(caplog)[1]["bwd"].keys() == {"total", "unnamed"}
    assert (detail.open, detail.done, detail.base, parts.span) == ({}, [], None, None)


def test_a_hook_caught_in_the_middle_by_the_calls_end_keeps_nothing(monkeypatch, detail_on):
    phase_timer.begin_call()
    detail, stamp = phase_timer._DETAIL, phase_detail._stamp
    inside, resume = threading.Event(), threading.Event()

    def slow_stamp():
        inside.set()
        resume.wait(10)
        return stamp()

    monkeypatch.setattr(phase_detail, "_stamp", slow_stamp)
    hook = threading.Thread(target=phase_timer.open_detail, args=("mlp_grad",))
    hook.start()
    inside.wait(10)
    end = threading.Thread(target=detail.close)
    end.start()
    resume.set()
    hook.join(10)
    end.join(10)
    assert detail.closed and (detail.open, detail.done) == ({}, [])


def test_a_backward_on_another_thread_reports_under_the_backward(caplog, detail_on):
    engine, plain = _Engine(), _call(_Engine())
    backward = engine.backward

    def on_a_thread(loss, scale_wrt_gas=True):
        thread = threading.Thread(target=backward, args=(loss,))
        thread.start()
        thread.join()

    engine.backward = on_a_thread
    caplog.clear()
    assert _same(plain, _call(engine))
    assert BACKWARD.keys() <= _lines(caplog)[0]["bwd"].keys() and "outside" not in _lines(caplog)[0]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_events_time_the_device_and_not_the_host(caplog, detail_on):
    value = torch.randn(4096, 4096, device="cuda")
    for _ in range(2):  # the first call warms the kernels up
        phase_timer.begin_call()
        with phase_timer.phase("bwd"), phase_timer.phase("moe"):
            for _ in range(20):
                value @ value
        phase_timer.end_call()
    count, device, host = _lines(caplog)[-1]["bwd"]["moe"]
    assert count == 1 and device > host > 0


class _RaisingHandler(logging.Handler):
    def emit(self, record):
        if record.getMessage().startswith(DETAIL):
            raise OSError("disk full")


def test_a_log_handler_that_raises_and_a_failed_construction_end_no_step(monkeypatch, caplog, detail_on):
    engine, plain, handler = _Engine(), _call(_Engine()), _RaisingHandler()
    caplog.clear()
    phase_timer.logger.addHandler(handler)
    try:
        assert _same(plain, _call(engine))
        phase_timer.begin_call()
        phase_timer.begin_call()  # inside the open one: a warning
        phase_timer.end_call()
        monkeypatch.setattr(phase_timer, "CallDetail", lambda names: 1 / 0)
        assert _same(plain, _call(engine))  # a warning too
    finally:
        phase_timer.logger.removeHandler(handler)
    assert not phase_timer.DETAIL_ON and phase_timer._CALL["open"] == []
    _call(engine)
    assert _messages(caplog)[-2:][0] == "phase detail: none for this call after its own ZeroDivisionError"


def test_a_synchronized_phase_does_not_own_the_work_queued_before_it(monkeypatch, caplog, detail_on, clock):
    span = phase_timer._TIMER.span

    @contextlib.contextmanager
    def synchronizing(key, sync=False):
        clock[0] += 5  # what the timer's synchronization at the phase's start waits for
        with span(key):
            yield

    monkeypatch.setattr(phase_timer._TIMER, "span", synchronizing)
    phase_timer.begin_call()
    with phase_timer.phase("bwd"), phase_timer.phase("moe"):
        clock[0] += 1
    phase_timer.end_call()
    line = _lines(caplog)[0]["bwd"]
    assert line["moe"] == [1, 1, 1] and line["total"] == [6, 6] and line["unnamed"] == [5, 5]


@pytest.mark.parametrize("fails", [False, True])
def test_a_hook_during_the_last_synchronization_records_nothing(monkeypatch, caplog, detail_on, fails):
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        pass
    detail = phase_timer._DETAIL
    parts = phase_timer.backward_parts()

    def late(_detail):
        parts._hook("mlp_grad", None)
        assert parts.span is None and detail.open == {}
        if fails:
            raise RuntimeError("device lost")
        return log_call(_detail)

    log_call = phase_timer._log_call
    monkeypatch.setattr(phase_timer, "_log_call", late)
    if fails:
        with pytest.raises(RuntimeError, match="device lost"):
            phase_timer.end_call()
    else:
        phase_timer.end_call()
        assert "outside" not in _lines(caplog)[0] and _lines(caplog)[0]["incomplete"] == 0
    assert detail.closed and (detail.open, detail.done, detail.base) == ({}, [], None)


def test_a_one_token_row_span_ends_before_rows_of_other_ranks(monkeypatch, caplog, detail_on, clock):
    indexer = _Engine().module.model.language_model.layers[1].self_attn.indexer
    hidden, residual = torch.randn(1, 4, indexer.wk.in_features), torch.randn(1, 4, indexer.wq_b.in_features)
    monkeypatch.setattr(cp, "_gather_sequence_no_grad", lambda x, *a, **k: torch.cat([x, x], 1))

    class Boundary(int):  # converting a boundary that the span must not cover takes a second
        def __int__(self):
            clock[0] += int.__gt__(self, 5)
            return int.__add__(self, 0)

    boundaries = [Boundary(v) for v in (0, 3, 4, 5, 6, 7, 8)]
    phase_timer.begin_call()
    with phase_timer.phase("fwd"):
        rows = [(s, e) for s, e in zip(boundaries[:-1], boundaries[1:], strict=True)]
        assert len(rows) == 6
        cp._select_sparse_indices(
            indexer, hidden, residual, torch.ones(1, 4, dtype=torch.bool), boundaries, cp_group=object(), cp_rank=0
        )
    phase_timer.end_call()
    line = _lines(caplog)[0]
    assert line["fwd"]["indexer_row1"] == [1, 0, 0] and line["incomplete"] == 0


def test_a_cut_name_counts_its_spans_and_not_their_rows(caplog, detail_on, clock):
    phase_timer.begin_call()
    with phase_timer.phase("bwd"):
        phase_timer.open_detail("a_run_of_rows").close(32)
        for index in range(400):
            with phase_timer.phase(f"a_part_{index}"):
                clock[0] += index + 1
    phase_timer.end_call()
    line = _lines(caplog)[0]
    assert "a_run_of_rows" not in line["bwd"] and line["incomplete"] == 401 - (len(line["bwd"]) - 2)
    assert line["bwd"]["unnamed"] == [0, 0]


def test_a_renamed_phase_at_the_top_is_a_phase(monkeypatch, caplog, detail_on, clock):
    monkeypatch.setattr(phase_detail, "MAX_SPANS", 0)

    @phase_timer.timed("moe_dispatch", "dispatch_submit")
    def submit():
        clock[0] += 2

    phase_timer.begin_call()
    submit()
    phase_timer.end_call()
    assert _lines(caplog)[0]["moe_dispatch"] == dict(total=[2, 2], unnamed=[2, 2])
