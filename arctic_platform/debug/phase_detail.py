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
"""Named parts of one timed model call (``ARCTIC_PHASE_PROFILE_DETAIL=1``, see ``phase_timer``).

The line's fields: ``call`` and ``rank`` as on the profile line; per top-level phase ``{<span>: [count, device seconds,
host seconds]}`` with ``total`` and ``unnamed`` as ``[device, host]`` seconds; ``incomplete``, the spans the line lacks:
never recorded (over :data:`MAX_SPANS`) or never closed, which make ``unnamed`` too large, or cut to fit the line; and ``autotuned``, the configurations Triton's
autotuners chose during the call, absent without Triton. Spans nest, so do not add them up. ``unnamed`` is the phase's
time inside no span but ``block``, which only holds the others.

Device seconds run between two CUDA events on the compute stream: they hold its waits, not another stream's work.
"""

from __future__ import annotations

import functools
import json
import sys
import threading
import time

import torch

# Spans one call may open, each two CUDA events. A top-level phase is always admitted, and an open span always closes.
MAX_SPANS = 16384
# Characters of the logged line, its prefix included.
MAX_LINE = 8000
PREFIX = "phase detail: "


class Span:
    """An open span. It holds no event, so whatever keeps it alive keeps nothing of the device."""

    __slots__ = ("detail", "key")

    def __init__(self, detail: CallDetail, key: int):
        self.detail, self.key = detail, key

    def close(self, count: int = 1) -> None:
        self.detail.run(self.detail._close, self.key, count)


class BackwardParts:
    """Divides a backward at tensors of its forward. Tensor hooks that return nothing mark the moments: the graph, its
    order and every gradient stay as they are."""

    __slots__ = ("detail", "span")

    def __init__(self, detail: CallDetail):
        self.detail, self.span = detail, None

    def cross(self, tensor: torch.Tensor, name: str | None) -> None:
        """When the backward reaches ``tensor``, ends the open part and starts ``name``, the backward of what computed
        ``tensor`` (``None`` starts none)."""
        self.detail.run(self._register, tensor, name)

    def _register(self, tensor: torch.Tensor, name: str | None) -> None:
        if tensor.requires_grad:
            tensor.register_hook(functools.partial(self._hook, name))

    def _hook(self, name: str | None, _grad) -> None:
        self.detail.run(self._reached, name)

    def _reached(self, name: str | None) -> None:
        if self.span is not None:
            self.detail._close(self.span.key, 1)
        self.span = None if name is None else self.detail._open(name)


class CallDetail:
    """One model call's spans. Training code reaches them only through :meth:`run`, :meth:`seal`, :meth:`log` and
    :meth:`close`, none of which raises."""

    def __init__(self, names: list[str]):
        self.names = names  # the open phases, outermost first
        self.lock = threading.RLock()  # hooks fire on autograd's threads
        self.closed, self.failed = False, None
        self.opened = self.refused = 0
        self.base = self.tuned = None
        self.open: dict[int, tuple] = {}
        self.done: list[tuple] = []

    def run(self, operation, *args):
        """``operation(*args)`` while the call is open. An error in it ends this call's detail and goes no further."""
        try:
            with self.lock:
                return None if self.closed else operation(*args)
        except Exception as error:
            self.failed = type(error).__name__
            self.close()
            return None

    def seal(self) -> None:
        """Nothing is recorded from here on; what was recorded can still be logged."""
        with self.lock:
            self.closed = True

    def log(self, logger, call: int, rank: int) -> None:
        """Logs the line of a sealed call, or a warning that it is lost. The caller has synchronized the device."""
        try:
            if self.failed is None:
                try:
                    text = self._report(call, rank)
                except Exception as error:
                    self.failed = type(error).__name__
                else:
                    logger.info("%s%s", PREFIX, text)
                    return
            logger.warning("%sdropped for call %d after its own %s", PREFIX, call, self.failed)
        except Exception:  # a log handler that raises must not end the training step
            pass

    def close(self) -> None:
        """Nothing is recorded, or kept, from here on."""
        with self.lock:
            self.closed = True
            self.open, self.done, self.base = {}, [], None

    def _start(self) -> None:
        self.tuned = tuned_configs()
        self.base = _stamp()

    def _open(self, name: str, top: bool = False) -> Span | None:
        if self.opened >= MAX_SPANS and not top:
            self.refused += 1
            return None
        self.opened += 1
        self.open[self.opened] = (self.names[0] if self.names else "outside", "" if top else name, _stamp())
        return Span(self, self.opened)

    def _close(self, key: int, count: int) -> None:
        self.done.append((*self.open.pop(key), _stamp(), count))

    def _report(self, call: int, rank: int) -> str:
        """The line."""

        def at(stamp) -> tuple[float, float]:
            host = stamp[0] - self.base[0]
            return (host if stamp[1] is None else self.base[1].elapsed_time(stamp[1]) / 1000), host

        spans: dict[str, dict[str, list]] = {}  # top-level phase -> name -> [(start, end, count)]
        for top, name, start, end, count in self.done:
            spans.setdefault(top, {}).setdefault(name, []).append((at(start), at(end), count))
        line = dict(call=call, rank=rank, incomplete=self.refused + len(self.open))
        tuned = tuned_configs()
        if tuned is not None:
            line["autotuned"] = tuned - (self.tuned or 0)
        for top, names in spans.items():
            whole = names.pop("", [])
            line[top] = {
                name: [sum(count for *_, count in some), *(sum(b[c] - a[c] for a, b, _ in some) for c in (0, 1))]
                for name, some in names.items()
            }
            if whole:
                total, unnamed = [], []
                for c in (0, 1):  # the device's clock, the host's
                    phase = [(a[c], b[c]) for a, b, _ in whole]
                    named = [(a[c], b[c]) for name, some in names.items() if name != "block" for a, b, _ in some]
                    inside = [(max(a, s), min(b, e)) for a, b in named for s, e in phase if min(b, e) > max(a, s)]
                    total.append(_covered(phase))
                    unnamed.append(total[-1] - _covered(inside))
                line[top].update(total=total, unnamed=unnamed)
        return self._bounded(line, spans)

    @staticmethod
    def _bounded(line: dict, spans: dict) -> str:
        """``line`` as JSON that fits :data:`MAX_LINE`: the names with the shortest spans go first. ``unnamed`` keeps
        counting their time as named."""
        for top in spans:
            line[top] = {name: [round(value, 4) for value in some] for name, some in line[top].items()}
        shortest = sorted((max(line[top][name][1:]), top, name) for top, names in spans.items() for name in names)
        for _, top, name in [*shortest, (None, None, None)]:
            text = json.dumps(line, separators=(",", ":"))
            if len(PREFIX) + len(text) <= MAX_LINE:
                return text
            if name is not None:
                line["incomplete"] += len(spans[top][name])
                del line[top][name]
        raise ValueError("the line's fixed fields pass its limit")


def _stamp() -> tuple[float, torch.cuda.Event | None]:
    host, event = time.perf_counter(), None
    if torch.cuda.is_available():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
    return host, event


def _covered(intervals: list[tuple[float, float]]) -> float:
    """The length of the intervals' union."""
    total, reached = 0.0, float("-inf")
    for start, end in sorted(intervals):
        if end > reached:
            total += end - max(start, reached)
            reached = end
    return total


def tuned_configs() -> int | None:
    """How many configurations the loaded modules' Triton autotuners hold, read from their own caches."""
    triton = sys.modules.get("triton.runtime.autotuner")
    if triton is None:
        return None
    found = {}
    for module in list(sys.modules.values()):
        for value in list(vars(module).values()) if type(module) is type(sys) else ():
            while type(value).__module__ == triton.__name__:  # an autotuner, or triton.heuristics around one
                if type(value) is triton.Autotuner:
                    found[id(value)] = len(value.cache)
                value = getattr(value, "fn", None)
    return sum(found.values())
