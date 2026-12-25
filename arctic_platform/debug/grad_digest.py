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

"""Digests of the gradient ZeRO has accumulated, logged after each backward of a model call.

With DeepSpeed's ZeRO optimizer (stage 2, or stage 1 with an offloaded optimizer), each backward adds its reduced
gradients into this rank's partition of every optimizer parameter group, and the partition keeps the running sum until
the optimizer step. :func:`log_digest` hashes that sum per group, so two jobs given the same requests can be compared
exactly from their logs: equal digests on every rank and group mean bit-identical accumulated gradients. It only
reads: no step, no write to any tensor.

The loss pipeline calls it wherever it runs ``engine.backward``: ``run_pipeline(backward=True)`` and
``apply_packed_loss_reduction(backward=True)`` (rl/processors). A request of several model calls logs one line per
call, each a digest of the sum so far; compare the line whose ``boundary`` is true, the request's last call.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os

import torch

# "1": rank 0 logs one "grad digest" line after every backward of a model call ("all": every rank logs its own).
DIGEST_ENV = "ARCTIC_GRAD_DIGEST"
# Bytes of a partition on the host at a time.
_CHUNK_BYTES = 64 << 20

logger = logging.getLogger(__name__)
# Lines this process has logged: the next line's ``call``.
_CALLS = 0


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def accumulated_gradient(optimizer, group: int) -> tuple[str | None, torch.Tensor | None]:
    """Where ZeRO holds this rank's accumulated gradient of a parameter group, and that flat tensor.

    ``partition``: the flat buffer each reduction adds into (accumulation dtype other than the parameters').
    ``host``: the host gradient of the group's master partition, once an offloaded optimizer moved the flat buffer's
    exact sum there and freed the buffer.
    ``None``: no such sum is held: no backward since the last step, or a group without the flat buffer, whose staged
    tensors exist only at a boundary and may be the optimizer's transformed update, not the gradient.
    """
    flat = getattr(optimizer.averaged_gradients.get(group), "flat_partition", None)
    if flat is not None:
        return "partition", flat
    if group in getattr(optimizer, "_host_owned_compact_partitions", ()):
        return "host", optimizer.single_partition_of_fp32_groups[group].grad
    return None, None


def digest(flat: torch.Tensor) -> dict:
    """SHA-256 of a flat tensor's raw bytes, with its element count, dtype, and L2 norm and largest magnitude in
    float64 (a string where not finite). It reaches the host as copies of one chunk at a time."""
    sha = hashlib.sha256()
    squares, peak = 0.0, 0.0
    step = max(1, _CHUNK_BYTES // flat.element_size())
    for start in range(0, flat.numel(), step):
        # A copy even on the host: numpy() marks the storage it aliases as not resizable.
        chunk = flat.detach()[start : start + step].to("cpu", copy=True)
        sha.update(chunk.view(torch.uint8).numpy())
        wide = chunk.double()
        squares += float(torch.dot(wide, wide))
        largest = float(wide.abs_().max())
        peak = largest if largest > peak or math.isnan(largest) else peak
    l2, peak = (value if math.isfinite(value) else str(value) for value in (math.sqrt(squares), peak))
    dtype = str(flat.dtype).removeprefix("torch.")
    return dict(dtype=dtype, numel=flat.numel(), sha256=sha.hexdigest(), l2=l2, max_abs=peak)


def log_digest(engine) -> None:
    """Logs one line of per-group digests of the accumulated gradient when :data:`DIGEST_ENV` selects this rank; call
    it once ``engine.backward`` has returned. ``boundary`` is the engine's accumulation-boundary flag, which callers
    set on a request's last model call. ``sha256`` is ``None`` for a group that holds nothing, and ``groups`` is empty
    for an optimizer that is not DeepSpeed's ZeRO optimizer."""
    global _CALLS
    mode = os.environ.get(DIGEST_ENV)
    if mode != "all" and (mode != "1" or _rank() != 0):
        return
    optimizer = engine.optimizer
    # Reductions may add into the partition on another stream, and host copies may be in flight.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    groups = []
    param_groups = optimizer.optimizer.param_groups if hasattr(optimizer, "averaged_gradients") else ()
    for index, group in enumerate(param_groups):
        source, flat = accumulated_gradient(optimizer, index)
        described = dict(group=index, name=group.get("name"), moe=bool(group.get("moe")), source=source)
        groups.append({**described, **(digest(flat) if source else dict(sha256=None))})
    line = dict(call=_CALLS, rank=_rank(), boundary=bool(engine.is_gradient_accumulation_boundary()), groups=groups)
    _CALLS += 1
    logger.info("grad digest: %s", json.dumps(line, separators=(",", ":")))


def after_backward(fn):
    """Decorator of ``fn(engine, ..., backward=)``: :func:`log_digest` once a call with ``backward=True`` returns."""

    @functools.wraps(fn)
    def wrapper(engine, *args, backward, **kwargs):
        result = fn(engine, *args, backward=backward, **kwargs)
        if backward is True:
            log_digest(engine)
        return result

    return wrapper
