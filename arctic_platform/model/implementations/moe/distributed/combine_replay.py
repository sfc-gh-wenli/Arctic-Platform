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
"""Replay a checkpointed MoE block's combine on its recompute instead of running it again.

A whole-block recompute that runs to the end of the block (no early stop) repeats the block's EP combine, an
all-to-all over the EP group, only to rebuild the tensors saved after it. The backward never reaches that
second combine: non-reentrant checkpointing runs the backward through the original forward's graph, so the
recompute's combine node is discarded once its output has been consumed. Its output only has to equal the
original one, which the original forward already produced. A ``CombineReplay`` keeps each combined output of a
graph-building forward under that forward's checkpoint frame and hands it back, chunk by chunk, to that
frame's recompute. A later forward does not discard an earlier one that has not been recomputed.
"""

from __future__ import annotations

import logging
import weakref
from collections import deque
from typing import Callable

import torch
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.gpu.router_replay_recompute import _checkpoint_context
from arctic_platform.model.implementations.gpu.router_replay_recompute import _in_recompute
from arctic_platform.model.implementations.gpu.router_replay_recompute import _install_recompute_detector

logger = logging.getLogger(__name__)
_OUTSIDE = object()
_frame_lookup_failed = False
_frame_miss_warned = False


def _warn_checkpoint_frame_missing() -> None:
    """One warning when the private checkpoint-frame lookup misses and forwards share one queue."""
    global _frame_miss_warned
    if _frame_miss_warned:
        return
    _frame_miss_warned = True
    logger.warning(
        "combine replay could not find the checkpoint frame in PyTorch's saved-tensor hooks. One checkpointed "
        "forward still replays its combine. A second forward before that backward is refused, because those "
        "forwards can no longer be told apart."
    )


def _saved_tensor_hooks_active() -> bool:
    top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if top is None:
        return False
    try:
        hooks = top(False)
    except (AttributeError, TypeError):
        return False
    return bool(hooks)


def _mark_frame_lookup_failed() -> None:
    global _frame_lookup_failed
    _frame_lookup_failed = True


def _checkpoint_frame() -> object | None:
    """The non-reentrant checkpoint frame whose forward or recompute is running, if there is one.

    The frame is the closure of the saved-tensor hook ``checkpoint`` installs for that call. Forward and
    recompute of one call share it, and two calls get two frames, so interleaved forwards do not share a queue.
    When that lookup fails, the recompute detector names the frame.
    """
    frame, missed = _frame_of_top_hook()
    if frame is None:
        context = _checkpoint_context()
        frame = None if context is None else context[0]
        if frame is None and missed:
            _mark_frame_lookup_failed()
    return frame


def require_checkpoint_frames() -> None:
    """Raise unless two checkpointed forwards that wait together each find their own frame again in the recompute."""
    _install_recompute_detector()
    seen = []

    def probe(x):
        seen.append(_checkpoint_frame())
        return x.sin()

    x = torch.ones(1, requires_grad=True)
    outputs = [checkpoint(probe, x, use_reentrant=False) for _ in range(2)]
    for output in outputs:
        output.backward()
    if None in seen or len(seen) != 4 or seen[0] is seen[1] or seen[2] is not seen[0] or seen[3] is not seen[1]:
        raise RuntimeError(
            "combine replay: this PyTorch does not expose checkpoint frames, so several forwards "
            "cannot wait for their backwards"
        )


def _frame_of_top_hook() -> tuple[object | None, bool]:
    """The frame in the innermost saved-tensor hook, and whether the lookup failed: a hook without one, or no API."""
    top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if top is None:
        return None, True
    try:
        hooks = top(False)
    except (AttributeError, TypeError):
        return None, True
    if not hooks:
        return None, False
    frame = _frame_in_closure(hooks[0], set())
    return frame, frame is None


def _frame_in_closure(fn: object, seen: set[int]) -> object | None:
    closure = getattr(fn, "__closure__", None)
    if not closure or id(fn) in seen:
        return None
    seen.add(id(fn))
    for cell in closure:
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if type(value).__name__ == "_CheckpointFrame":
            return value
        if isinstance(value, weakref.ref):
            target = value()
            if target is not None and type(target).__name__ == "_CheckpointFrame":
                return target
        if getattr(value, "__closure__", None):
            found = _frame_in_closure(value, seen)
            if found is not None:
                return found
    return None


class CombineReplay:
    """Combined outputs of one MoE layer, one queue per checkpointed forward, oldest chunk first."""

    def __init__(self) -> None:
        _install_recompute_detector()
        self._by_forward: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._outside: deque[tuple[torch.Tensor, int]] | None = None
        self._writing: object | None = None

    def start(self) -> None:
        """Begin a graph-building forward. Its recompute reads this queue; other forwards keep theirs."""
        if not torch.is_grad_enabled() or _in_recompute():
            return
        frame = _checkpoint_frame()
        bucket: deque[tuple[torch.Tensor, int]] = deque()
        if frame is None:
            if _frame_lookup_failed or _saved_tensor_hooks_active():
                _warn_checkpoint_frame_missing()
            if self._outside:
                raise RuntimeError(
                    "combine replay: the checkpoint frame was not found, so this forward cannot be kept "
                    "apart from an earlier one that has not been recomputed"
                )
            self._outside = bucket
            self._writing = _OUTSIDE
            return
        self._by_forward[frame] = bucket
        self._writing = None

    def _queue(self, *, reading: bool) -> deque[tuple[torch.Tensor, int]] | None:
        frame = _checkpoint_frame()
        if frame is not None:
            return self._by_forward.get(frame)
        if reading:
            return self._outside
        if self._writing is _OUTSIDE:
            return self._outside
        return None

    def run(
        self,
        combine: Callable[[], torch.Tensor],
        replayed: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """``combine()`` on a forward, keeping its output when the forward builds a graph; on the recompute,
        ``replayed(output)``: a node that stands in for the combine without communicating."""
        if _in_recompute():
            if _checkpoint_frame() is None and (_frame_lookup_failed or _saved_tensor_hooks_active()):
                _warn_checkpoint_frame_missing()
            queue = self._queue(reading=True)
            if not queue:
                raise RuntimeError("combine replay: a recompute found no combined output from its forward")
            combined, version = queue.popleft()
            if combined._version != version:
                raise RuntimeError("combine replay: the combined output was modified in place after its forward")
            return replayed(combined)
        combined = combine()
        if torch.is_grad_enabled():
            queue = self._queue(reading=False)
            if queue is None:
                raise RuntimeError("combine replay: run() before start() on a graph-building forward")
            # Detached: with its graph, the kept output would keep its own frame alive when no recompute takes it.
            # ``detach`` shares the version counter, so an in-place write is still found.
            kept = combined.detach()
            queue.append((kept, kept._version))
        return combined
