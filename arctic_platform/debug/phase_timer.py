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

"""Per-phase timers for a training model call.

:class:`PhaseTimer` times named spans with CUDA events (no device synchronization) and the host clock; the
vLLM-aligned GLM-5.3 forward's profiler is built on it too. The functions below it time the stock path: one model
call runs from :func:`begin_call` (``run_pipeline``) to :func:`end_call` (after ``engine.backward``), which logs one
JSON line of seconds per phase. The timers only observe: they change no tensor, stream order or collective.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import json
import logging
import os
import time

import torch

from arctic_platform.debug.phase_detail import BackwardParts
from arctic_platform.debug.phase_detail import CallDetail
from arctic_platform.debug.phase_detail import Span

# "1": rank 0 times every model call and logs one "phase profile" line for it ("all": every rank logs its own).
PROFILE_ENV = "ARCTIC_PHASE_PROFILE"
# "1" (debug, with PROFILE_ENV): synchronize the device around every timed phase, so each phase owns its collectives'
# waits; slows the call.
PROFILE_SYNC_ENV = "ARCTIC_PHASE_PROFILE_SYNC"
# "1" (debug, with PROFILE_ENV): each call also logs a "phase detail" line: device and host seconds of the phases'
# parts, and what no part names (phase_detail.py). It adds no device synchronization.
PROFILE_DETAIL_ENV = "ARCTIC_PHASE_PROFILE_DETAIL"
# "1" (debug, with PROFILE_ENV): the line also counts the garbage collector's runs per generation as [runs, seconds,
# longest run's seconds]: "gc" inside the call, "gc_idle" between the previous call's end and this call's start.
PROFILE_GC_ENV = "ARCTIC_PHASE_PROFILE_GC"

logger = logging.getLogger(__name__)


class PhaseTimer:
    """Sums spans by key: seconds between two CUDA events on the current stream (the host clock without CUDA), and
    host seconds."""

    def __init__(self) -> None:
        self.spans: list = []
        self.host: dict[str, float] = {}

    @contextlib.contextmanager
    def span(self, key: str, sync: bool = False):
        cuda = torch.cuda.is_available()
        if cuda:
            # NCCL runs on its own stream: without a device sync a collective's wait shows in the next kernel reading it.
            if sync:
                torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        host_start = time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                if sync:
                    torch.cuda.synchronize()
                end.record()
                self.spans.append((key, start, end))
            self.host[key] = self.host.get(key, 0.0) + time.perf_counter() - host_start

    def totals(self) -> tuple[dict[str, float], dict[str, float]]:
        """Device and host seconds per key since the last read. The caller synchronizes the device first."""
        host, self.host = self.host, {}
        if not torch.cuda.is_available():
            return dict(host), host
        device: dict[str, float] = {}
        for key, start, end in self.spans:
            device[key] = device.get(key, 0.0) + start.elapsed_time(end) / 1000
        self.spans.clear()
        return device, host


_TIMER = PhaseTimer()
_NO_PHASE = contextlib.nullcontext()
# True from begin_call to end_call on a rank that logs: the one check an unprofiled call pays per phase.
_ON = False
# True while the open call has a detail line: the one check each part's site makes.
DETAIL_ON = False
_DETAIL: CallDetail | None = None
# The open call: its index, the names of its open phases (outermost first), the host times it began and the previous
# one ended, the forwards merged into it, their (tokens, row boundaries), and the optimizer whose reduce it times.
_CALL: dict = dict(
    index=-1,
    open=[],
    sync=False,
    start=0.0,
    end=None,
    idle=None,
    calls=0,
    merge=False,
    shapes=[],
    labels={},
    reduce=None,
)


# The collector's runs per bucket ("gc", "gc_idle") and generation, the host time the running one started, and whether
# a call is open from its start to its end timestamp (which is later than _ON's reset).
_GC: dict[str, dict[str, list]] = {}
_GC_START = [0.0]
_GC_IN_CALL = [False]


def _gc_callback(when: str, info: dict) -> None:
    if when == "start":
        _GC_START[0] = time.perf_counter()
        return
    seconds = time.perf_counter() - _GC_START[0]
    runs = _GC.setdefault("gc" if _GC_IN_CALL[0] else "gc_idle", {}).setdefault(str(info["generation"]), [0, 0.0, 0.0])
    runs[0], runs[1], runs[2] = runs[0] + 1, runs[1] + seconds, max(runs[2], seconds)


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def begin_call(engine=None) -> None:
    """Starts a model call's timers when :data:`PROFILE_ENV` selects this rank."""
    global _ON
    if _ON and _CALL["merge"]:
        _CALL["calls"] += 1
        return
    overlaps = _ON or len(_CALL["open"]) > 0
    end_call()
    mode = os.environ.get(PROFILE_ENV)
    if mode != "all" and (mode != "1" or _rank() != 0):
        return
    if os.environ.get(PROFILE_DETAIL_ENV) == "1":
        _begin_detail(overlaps)
    if os.environ.get(PROFILE_GC_ENV) == "1" and _gc_callback not in gc.callbacks:
        gc.callbacks.append(_gc_callback)
    _ON = _GC_IN_CALL[0] = True
    now = time.perf_counter()
    idle = None if _CALL["end"] is None else now - _CALL["end"]
    sync = os.environ.get(PROFILE_SYNC_ENV) == "1"
    _CALL.update(index=_CALL["index"] + 1, sync=sync, start=now, idle=idle, calls=1, shapes=[], labels={})
    # DeepSpeed ZeRO reduces gradients inside engine.backward, bucket by bucket; _close puts its method back.
    optimizer = getattr(engine, "optimizer", None)
    if optimizer is not None and hasattr(optimizer, "reduce_ipg_grads"):
        _CALL["reduce"] = optimizer, vars(optimizer).get("reduce_ipg_grads")
        optimizer.reduce_ipg_grads = timed("zero_reduce")(optimizer.reduce_ipg_grads)


def _begin_detail(overlaps: bool) -> None:
    global _DETAIL, DETAIL_ON
    try:
        if overlaps:
            logger.warning("phase detail: none for a call that began before the last one ended")
            return
        try:
            detail = CallDetail(_CALL["open"])
        except Exception as error:
            logger.warning("phase detail: none for this call after its own %s", type(error).__name__)
            return
    except Exception:  # a log handler that raises must not end the training step
        return
    detail.run(detail._start)
    _DETAIL, DETAIL_ON = detail, True


def open_detail(name: str, top: bool = False) -> Span | None:
    """Starts the part ``name`` of the open phase, or with ``top`` that phase itself. Call it only while
    :data:`DETAIL_ON`, and ``close()`` the result unless it is ``None``. A part that an exception leaves open is
    counted as missing."""
    detail = _DETAIL
    return None if detail is None else detail.run(detail._open, name, top)


def backward_parts() -> BackwardParts | None:
    """Times parts of the backward between tensors of the forward that runs now; ``None`` in a checkpoint's recompute,
    whose graph never runs backward. Call it only while :data:`DETAIL_ON`."""
    detail = _DETAIL
    return None if detail is None or _CALL["open"][:1] == ["bwd"] else BackwardParts(detail)


def merge_calls(merge: bool) -> None:
    """While set, each :func:`begin_call` continues the open call (its line counts them in ``calls``): for forwards
    whose losses are summed into one backward."""
    if merge:
        end_call()
    _CALL["merge"] = merge


def describe_call(tokens: int, cu_seqlens: torch.Tensor) -> None:
    """The open call's packed tokens over its sequence-parallel group and its rows' boundaries."""
    if _ON:
        _CALL["shapes"].append((tokens, cu_seqlens))  # read in end_call, after its device synchronization


def label_call(**labels) -> None:
    """Adds ``labels`` to the open call's line as they are."""
    if _ON:
        _CALL["labels"].update(labels)


def phase(name: str):
    """Times the block in a profiled call: as ``name`` at the top level, as ``<top-level phase>.<name>`` inside one
    (a nested phase counts in its parents too). A forward function that the backward's recompute reruns therefore
    reports under both ``fwd`` and ``bwd``."""
    return _phase(name) if _ON else _NO_PHASE


@contextlib.contextmanager
def _phase(name: str, part: str | None = None):
    names = _CALL["open"]
    names.append(name)
    span = None
    try:
        with _TIMER.span(name if len(names) == 1 else f"{names[0]}.{name}", _CALL["sync"]):
            if DETAIL_ON:  # after the timer's own synchronization: work queued before the phase is not the phase's
                span = open_detail(part or name, top=len(names) == 1)
            yield
    finally:
        names.pop()
        if span is not None:
            span.close()


def timed(name: str, part: str | None = None):
    """:func:`phase` as a decorator. ``part``: its name on the detail line, if another."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not _ON:
                return fn(*args, **kwargs)
            with _phase(name, part):
                return fn(*args, **kwargs)

        return wrapper

    return decorate


def aborts_call(fn):
    """Decorator of a call boundary: an exception leaving it drops the open call unlogged, and is raised unchanged."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except BaseException:
            if _ON:
                detail = _close()
                if detail is not None:
                    detail.close()
                _TIMER.spans.clear()
                _TIMER.host.clear()
                _GC_IN_CALL[0] = False
                _GC.clear()
                _CALL["end"] = None
            raise

    return wrapper


def _close() -> CallDetail | None:
    global _DETAIL, _ON, DETAIL_ON
    detail, _DETAIL, _ON, DETAIL_ON = _DETAIL, None, False, False
    if detail is not None:
        detail.seal()
    _CALL["merge"] = False
    if _CALL["reduce"] is not None:
        optimizer, own = _CALL["reduce"]
        _CALL["reduce"] = None
        if own is None:
            del optimizer.reduce_ipg_grads
        else:
            optimizer.reduce_ipg_grads = own
    return detail


def end_call() -> None:
    """Logs the open call: ``<phase>_s`` per top-level phase and ``{<phase>: {<nested>: s}}``, in seconds between
    CUDA events; ``call_s`` (the call) and ``idle_s`` (since the previous call ended) on the host clock; the forwards
    it merged (``calls``), their packed ``tokens`` and ``rows`` in total and the longest row (``max_row``); with
    :data:`PROFILE_GC_ENV`, the garbage collector's runs (``gc``, ``gc_idle``)."""
    if not _ON:
        return
    detail = _close()
    try:
        _log_call(detail)
    finally:
        if detail is not None:
            detail.close()


def _log_call(detail: CallDetail | None) -> None:
    global _GC
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _CALL["end"] = time.perf_counter()
    # Detached here: a collection while the line is built counts towards the next call and cannot resize these.
    _GC_IN_CALL[0], collected, _GC = False, _GC, {}
    line = dict(call=_CALL["index"], rank=_rank(), sync=int(_CALL["sync"]), calls=_CALL["calls"], **_CALL["labels"])
    if len(_CALL["shapes"]) > 0:
        rows = torch.cat([cu_seqlens.diff() for _, cu_seqlens in _CALL["shapes"]])
        line.update(tokens=sum(tokens for tokens, _ in _CALL["shapes"]), rows=rows.numel(), max_row=int(rows.max()))
        _CALL["shapes"] = []
    line.update(idle_s=_CALL["idle"], call_s=_CALL["end"] - _CALL["start"])
    nested: dict[str, dict[str, float]] = {}
    for key, seconds in _TIMER.totals()[0].items():
        top, _, name = key.partition(".")
        if name:
            nested.setdefault(top, {})[name] = round(seconds, 3)
        else:
            line[f"{top}_s"] = seconds
    line = {k: round(v, 3) if isinstance(v, float) else v for k, v in line.items()}
    runs = {key: {g: [n, round(s, 4), round(m, 4)] for g, (n, s, m) in v.items()} for key, v in collected.items()}
    logger.info("phase profile: %s", json.dumps({**line, **nested, **runs}, separators=(",", ":")))
    if detail is not None:
        detail.log(logger, line["call"], line["rank"])
