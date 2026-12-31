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

"""Sum every gradient across a request's model calls in FP32 and exchange it once per request.

DeepSpeed ZeRO-2 reduces every gradient bucket on every backward: each slice goes to its owner's FP32 partition through
an all-reduce over the parameter group's process group, so every rank of that group waits for the slowest one on
every call. With :data:`ENV` set to ``host``, :func:`install` wraps methods of one optimizer instance so that no call
runs a collective across hosts:

- In a process group whose members sit on several hosts with the same number on each (the dense data-parallel group),
  each chunk is summed in FP32 by the members on the same host (one reduce-scatter there), and each member adds its
  segment to an FP32 accumulator in host memory.
- In any other group (an expert's copies, one per host), an owner adds its own term into its FP32 partition on every
  call, as before, and every other slice is copied as its raw gradient values to host memory and added there in FP32.

:meth:`RequestGradientAccumulator.drain` exchanges the accumulators once per request: per group, an FP32 all-reduce
over the group (or over the members with the same position on every host, then a gather on the host), and the owner
adds the result into its FP32 partition. It runs by itself at the gradient accumulation boundary, or when the caller
asks (``auto_drain=False``). ``step()`` refuses while anything is not drained. Every contribution is converted to
FP32, scaled by the reciprocal of the averaging divisor and summed in FP32 (the in-place division of the bf16 staging
tensor is skipped through :mod:`fp32_gradient_average`), so the partition at ``step()`` equals the per-call path's up
to FP32 summation order, bit for bit when the divisor is a power of two and the terms sum exactly.

Assumptions, as for the per-call path: every member of a process group holds the same optimizer groups in the same
order and reduces the same parameters in the same order on every call (a parameter that never gets a gradient is
fine; one that gets it in some calls only is refused); groups that play the same role on a host produce the same
chunks; every rank of a data-parallel group calls ``drain()`` at the same point (it ends with one flag over that
group); restores happen between requests; a rank's calls run on one stream; the averaging divisor is a
power of two for bit equality with the per-call path (another divisor scales by its FP32 reciprocal, which can differ
from a division by one unit in the last place per term). Any refusal latches: ``drain()`` and ``step()`` then raise
until a restore (``load_state_dict``).
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import os
import queue
import socket
import threading
import time
import weakref
from dataclasses import dataclass
from dataclasses import field
from typing import Any

import torch

from arctic_platform.common import fp32_gradient_average

ENV = "ARCTIC_REQUEST_GRADIENT_ACCUMULATE"
# "1": expert weight gradients come in FP32 from their backward, as ``param._arctic_fp32_grad`` beside the bf16
# ``param.grad`` (which keeps hooks and bucket order unchanged); the accumulator takes the FP32 values in its place.
FP32_GRAD_ENV = "ARCTIC_EXPERT_WEIGHT_GRAD_FP32"
FP32_GRAD_ATTR = "_arctic_fp32_grad"
_EXCLUSIVE = ("ARCTIC_EXPERT_REDUCE_INTERVAL", "ARCTIC_EXPERT_REDUCE_DEFER_GIB", "ARCTIC_EXPERT_REDUCE_TO_OWNER")
_STAGING_SLOTS = 3  # a call waits for a free slot when the host adds fall behind: bounded, never growing
_ADD_TILE = 1 << 20  # elements per host-add tile: the FP32 copy of the source stays in cache

_SIGNATURES = dict(
    allreduce_and_copy_with_multiple_ranks=(
        "small_bucket",
        "communication_data_type",
        "log",
        "divide",
        "process_group",
        "bucket_ranks",
        "output_bucket",
    ),
    reduce_ipg_grads=("comm_dtype",),
    independent_gradient_partition_epilogue=(),
    step=("closure",),
    load_state_dict=(
        "state_dict_list",
        "load_optimizer_states",
        "load_from_fp32_weights",
        "checkpoint_folder",
        "load_serial",
        "param_shapes",
    ),
    is_gradient_accumulation_boundary=(),
    _use_compact_grad_partition_buffer=("group_idx",),
)
_WRAPPED = (
    "allreduce_and_copy_with_multiple_ranks",
    "reduce_ipg_grads",
    "independent_gradient_partition_epilogue",
    "step",
    "load_state_dict",
)
_ATTRIBUTES = (
    "real_dp_process_group",
    "bit16_groups",
    "ipg_buckets",
    "partition_size",
    "reduce_bucket_size",
    "device",
    "dtype",
    "gradient_average",
    "overlap_comm",
    "cpu_offload",
    "contiguous_gradients",
    "reduce_scatter",
    "use_multi_rank_bucket_allreduce",
)

logger = logging.getLogger(__name__)


def enabled_from_env() -> bool:
    value = os.environ.get(ENV, "").strip()
    if value not in ("", "host"):
        raise ValueError(f'{ENV} must be unset or "host"; got {value!r}')
    return value == "host"


def expert_grad_fp32_from_env() -> bool:
    value = os.environ.get(FP32_GRAD_ENV, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{FP32_GRAD_ENV} must be unset, 0 or 1; got {value!r}")
    return value == "1"


def _is_expert_weight(param) -> bool:
    from arctic_platform.model.implementations.moe.dense_shard import is_dense_shard

    return getattr(param, "allreduce", True) is False and not is_dense_shard(param)


def _host_name() -> str:
    """The host a rank runs on: the DSS server names it per rank (a container's own host name may not be unique)."""
    return os.environ.get("DSS_RANK_HOST") or socket.gethostname()


def _digest(items: Any) -> int:
    return int.from_bytes(hashlib.blake2b(repr(items).encode(), digest_size=8).digest(), "big") >> 2


def _to_fp32(source: torch.Tensor, scale: float) -> torch.Tensor:
    """``source`` in FP32 times ``scale`` (the reciprocal of the averaging divisor): one arithmetic for every term, on
    the GPU and on the host alike; exact when the divisor is a power of two."""
    converted = source.to(torch.float32, copy=True)
    return converted if scale == 1.0 else converted.mul_(scale)


class _HostAdder:
    """One thread that adds staged gradient pieces into host FP32 accumulators, in submission order."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._error: BaseException | None = None
        self._tile = torch.empty(_ADD_TILE, dtype=torch.float32)  # allocated here: a failure raises at install
        self._thread = threading.Thread(target=self._run, name="request-gradient-host-add", daemon=True)
        self._thread.start()
        self.waited = 0.0  # seconds drain() waited for adds still queued

    def submit(self, target, source, scale, write, event, release) -> None:
        self._queue.put((target, source, scale, write, event, release))

    def wait(self) -> None:
        begin = time.perf_counter()
        self._queue.join()
        self.waited += time.perf_counter() - begin
        if self._error is not None:  # kept: sums after a failed add are incomplete until a restore
            raise RuntimeError(f"{ENV}: a host gradient add failed") from self._error

    def close(self) -> None:
        self._queue.put(None)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            target, source, scale, write, event, release = item
            try:
                if event is not None:
                    event.synchronize()  # the copy into the staging slot has landed, error or not
                if self._error is None:
                    _accumulate(target, source, scale, write, self._tile)
            except BaseException as error:  # reported by wait(); later items are not added
                self._error = error
            finally:
                release()
                del item, target, source, event, release  # nothing held between jobs
                self._queue.task_done()


def _accumulate(target: torch.Tensor, source: torch.Tensor, scale: float, write: bool, tile: torch.Tensor) -> None:
    """``target`` (FP32) += or = ``source`` x ``scale`` in FP32. An FP32 source with a power-of-two scale is added in
    one pass; otherwise tile by tile, so the FP32 conversion of a tile stays in cache, which is several times faster
    than a mixed-dtype in-place add and gives the same bits."""
    if source.dtype == torch.float32 and math.frexp(scale)[0] == 0.5:
        if write:
            target.copy_(source)
            if scale != 1.0:
                target.mul_(scale)
        else:
            target.add_(source, alpha=scale)
        return
    for start in range(0, source.numel(), tile.numel()):
        count = min(tile.numel(), source.numel() - start)
        piece = tile[:count]
        piece.copy_(source[start : start + count])
        if scale != 1.0:
            piece.mul_(scale)
        if write:
            target[start : start + count].copy_(piece)
        else:
            target[start : start + count].add_(piece)


class _Stager:
    """Moves a device tensor to host memory in slot-sized pieces without blocking the compute stream.

    On a GPU: a copy into a device slot on the compute stream (where the bucket is read before it is reused), then a
    non-blocking copy into a pinned host slot on a copy stream that waits for it. A slot is reused once the host add of
    its contents has finished; waiting for one is the only point where a backward can block (``waited`` seconds)."""

    def __init__(self, slot_bytes: int, device: torch.device) -> None:
        self.device = device
        self.cuda = device.type == "cuda"
        self.slot_bytes = slot_bytes
        self.host = [torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=self.cuda) for _ in range(_STAGING_SLOTS)]
        self.gpu = (
            [torch.empty(slot_bytes, dtype=torch.uint8, device=device) for _ in range(_STAGING_SLOTS)]
            if self.cuda
            else []
        )
        self.copy_stream: Any = torch.cuda.Stream(device=device) if self.cuda else None
        self.free: queue.Queue = queue.Queue()
        for index in range(_STAGING_SLOTS):
            self.free.put(index)
        self.waited = 0.0

    def pieces(self, source: torch.Tensor):
        """Yields (host view, offset, event or None, release) for consecutive slot-sized pieces of ``source``."""
        source = source.reshape(-1)
        per_slot = self.slot_bytes // source.element_size()
        for start in range(0, source.numel(), per_slot):
            count = min(per_slot, source.numel() - start)
            begin = time.perf_counter()
            slot = self.free.get()
            self.waited += time.perf_counter() - begin
            host = self.host[slot][: count * source.element_size()].view(source.dtype)
            release = lambda index=slot: self.free.put(index)  # noqa: E731
            if not self.cuda:
                host.copy_(source[start : start + count])
                yield host, start, None, release
                continue
            compute = torch.cuda.current_stream(self.device)
            device = self.gpu[slot][: count * source.element_size()].view(source.dtype)
            device.copy_(source[start : start + count])
            ready = torch.cuda.Event()
            ready.record(compute)
            self.copy_stream.wait_event(ready)
            with torch.cuda.stream(self.copy_stream):
                host.copy_(device, non_blocking=True)
                landed = torch.cuda.Event()
                landed.record(self.copy_stream)
            yield host, start, landed, release


@dataclass
class _Chunk:
    """One exchange of a model call: its slices (elements, owned here) and the host FP32 accumulators."""

    layout: tuple[tuple[int, bool], ...]
    total: int
    sums: list[torch.Tensor | None]  # per slice (per window in a host-summed group)
    outputs: list[torch.Tensor | None] = field(default_factory=list)  # owned slices' FP32 partition views, latest call
    fresh: bool = True  # the next call writes the sums instead of adding
    window: int = 0  # elements per window, fixed when the chunk is first seen


@dataclass
class _Group:
    """The state of one process group whose gradients this rank holds."""

    process_group: Any
    ranks: tuple[int, ...]
    role: int  # the lowest optimizer group index reduced over it: the same group plays the same role on every rank
    host: Any = None  # this group's members on this rank's host (host-summed groups only)
    host_size: int = 1
    host_rank: int = 0
    column: Any = None  # this group's members at this rank's position on every host (None: one host)
    chunks: list[_Chunk] = field(default_factory=list)
    params: list[tuple[int, int, int]] = field(default_factory=list)  # (group index, index in group, elements)
    sealed: bool = False
    position: int = 0
    bucketed: int = 0


class RequestGradientAccumulator:
    def __init__(
        self, optimizer: Any, groups: list[_Group], host_world: Any, auto_drain: bool, expert_grad_fp32: bool = False
    ) -> None:
        self.optimizer = optimizer
        self.auto_drain = auto_drain
        self.expert_grad_fp32 = expert_grad_fp32
        self.groups = sorted(groups, key=lambda group: (group.ranks, group.role))  # the same order on every rank
        self.by_process_group = {id(group.process_group): group for group in groups}
        self.host_world = host_world  # every rank on this host: the per-call checks run over it, one communicator
        self.window = int(optimizer.reduce_bucket_size)
        self.device = torch.device(optimizer.device)
        self.stager = _Stager(4 * self.window, self.device)
        self.adder = _HostAdder()
        weakref.finalize(self, self.adder.close)
        self.calls = 0
        self.failed: str | None = None  # a refusal: latched until a restore
        self.in_epilogue = False
        self.drains = 0
        self.host_bytes = 0
        self.last_call: torch.cuda.Event | None = None
        self._exchange = optimizer.allreduce_and_copy_with_multiple_ranks
        self._reduce = optimizer.reduce_ipg_grads
        self._epilogue = optimizer.independent_gradient_partition_epilogue
        self._step = optimizer.step
        self._load_state_dict = optimizer.load_state_dict
        optimizer.allreduce_and_copy_with_multiple_ranks = self.allreduce_and_copy_with_multiple_ranks
        optimizer.reduce_ipg_grads = self.reduce_ipg_grads
        optimizer.independent_gradient_partition_epilogue = self.independent_gradient_partition_epilogue
        optimizer.step = self.step
        optimizer.load_state_dict = self.load_state_dict

    def _error(self, what: str) -> RuntimeError:
        """Latches: a later drain or step raises too, until a restore."""
        self.failed = self.failed or what
        return RuntimeError(f"{what} ({ENV} is on: gradients are exchanged once per request)")

    def _scale(self) -> float:
        divisor = getattr(self.optimizer, fp32_gradient_average._PENDING, None)
        return 1.0 if divisor is None else 1.0 / divisor

    # Per call -------------------------------------------------------------------------------------------------------

    def allreduce_and_copy_with_multiple_ranks(
        self,
        small_bucket,
        communication_data_type,
        log=None,
        divide=True,
        process_group=None,
        bucket_ranks=None,
        output_bucket=None,
    ):
        group = self.by_process_group.get(id(process_group))
        if group is None:
            raise self._error(f"a gradient exchange over a process group this rank did not register: {process_group}")
        if divide:  # average_tensor passes divide=False; a dividing caller is unknown
            raise self._error("a gradient exchange asked to divide by the group size")
        if self.optimizer.gradient_average and self.optimizer.dtype != torch.float32:
            # The FP32 average turns this off while average_tensor runs: on here, the bucket was divided in bf16.
            raise self._error("a gradient bucket divided in place below FP32 reached the exchange")
        output_bucket = list(output_bucket) if output_bucket is not None else [None] * len(small_bucket)
        layout = tuple(
            (buf.numel(), output is not None) for buf, output in zip(small_bucket, output_bucket, strict=True)
        )
        total = sum(numel for numel, _ in layout)
        if not group.sealed and group.position == len(group.chunks):
            count = len(layout) if group.host is None else len(self._windows(total, group.host_size, self.window))
            group.chunks.append(_Chunk(layout, total, [None] * count, window=self.window))
        if group.position >= len(group.chunks) or group.chunks[group.position].layout != layout:
            known = group.chunks[group.position].layout if group.position < len(group.chunks) else None
            raise self._error(
                f"gradient chunk {group.position} of process group {group.ranks[:4]}... has slices (elements, owned) "
                f"{layout}, an earlier call had {known}: the bucket layout changed between calls"
            )
        chunk = group.chunks[group.position]
        group.position += 1
        chunk.outputs = output_bucket
        if self.expert_grad_fp32:
            small_bucket = self._fp32_sources(small_bucket, communication_data_type)
        if group.host is not None:
            self._sum_on_host(group, chunk, small_bucket)
        else:
            self._stage_slices(chunk, small_bucket, output_bucket)
        chunk.fresh = False

    def _fp32_sources(self, small_bucket, comm_dtype) -> list[torch.Tensor]:
        """Each slice with the FP32 expert weight gradients in place of their bf16 values. A slice is a view of the
        bucket buffer (or of an oversized parameter's own gradient); its offset there finds the parameters it covers.
        """
        optimizer = self.optimizer
        bucket = optimizer.ipg_buckets[comm_dtype]
        oversized = optimizer.extra_large_param_to_reduce.get(comm_dtype)
        if oversized is not None:
            base = optimizer.get_gradient_for_reduction(oversized).view(-1)
            spans = [(oversized, 0, oversized.numel())]
        else:
            base = bucket.buffer[bucket.index]
            spans, start = [], 0
            for group_index, index, _ in bucket.params:
                param = optimizer.bit16_groups[group_index][index]
                spans.append((param, start, param.numel()))
                start += param.numel()
        sources = []
        for buf in small_bucket:
            flat = buf.reshape(-1)
            offset = buf.storage_offset() - base.storage_offset()
            pieces, fp32 = [], False
            for param, start, numel in spans:
                low, high = max(start, offset), min(start + numel, offset + flat.numel())
                if low >= high:
                    continue
                exact = getattr(param, FP32_GRAD_ATTR, None)
                if exact is not None:
                    pieces.append(exact.view(-1)[low - start : high - start])
                    fp32 = True
                elif _is_expert_weight(param):
                    raise self._error(
                        f"{FP32_GRAD_ENV}=1, and an expert weight ({tuple(param.shape)}) reached the exchange without "
                        f"its FP32 gradient {FP32_GRAD_ATTR}"
                    )
                else:
                    pieces.append(flat[low - offset : high - offset])
            if sum(piece.numel() for piece in pieces) != flat.numel():
                raise self._error(
                    f"a gradient slice of {flat.numel()} elements maps onto {len(pieces)} parameter pieces"
                )
            if not fp32:
                sources.append(buf)
            elif len(pieces) == 1:
                sources.append(pieces[0])
            else:  # some of the slice's parameters have no FP32 gradient: their values convert exactly
                sources.append(torch.cat([piece.to(torch.float32) for piece in pieces]))
        return sources

    def _release_fp32(self, params) -> None:
        """Drops the FP32 gradients of parameters whose bucket was reduced: every slice is staged or added by now (a
        device copy queued on this stream keeps the storage until it has run)."""
        for param in params:
            if hasattr(param, FP32_GRAD_ATTR):
                delattr(param, FP32_GRAD_ATTR)

    def _stage_slices(self, chunk, small_bucket, output_bucket) -> None:
        scale = self._scale()
        for index, (buf, output) in enumerate(zip(small_bucket, output_bucket, strict=True)):
            flat = buf.reshape(-1)
            if output is not None:
                target = output.view(-1)
                for start in range(0, flat.numel(), chunk.window):  # bounded GPU temporaries for oversized slices
                    stop = min(start + chunk.window, flat.numel())
                    target[start:stop].add_(_to_fp32(flat[start:stop], scale))
                continue
            if chunk.sums[index] is None:
                chunk.sums[index] = torch.empty(flat.numel(), dtype=torch.float32, pin_memory=self.stager.cuda)
            self._to_host(chunk.sums[index], flat, scale, chunk.fresh)

    def _sum_on_host(self, group, chunk, small_bucket) -> None:
        """Every slice, owned or not, in FP32 and scaled; summed over this host's members window by window; this
        rank's segment to host memory. A tiny check over every rank of the host comes first, so members that
        disagree raise together instead of waiting for each other."""
        import torch.distributed as dist

        mine = [group.role, group.position - 1, chunk.window]
        self._agree(mine, self.host_world, ("group role", "chunk position", "window"), "this host's ranks")
        self._agree([chunk.total], group.host, ("chunk elements",), "this group's members on the host")
        flats = [buf.reshape(-1) for buf in small_bucket]
        offsets = [0]
        for flat in flats:
            offsets.append(offsets[-1] + flat.numel())
        scale = self._scale()
        for window, (start, length, segment) in enumerate(self._windows(chunk.total, group.host_size, chunk.window)):
            padded = torch.zeros(segment * group.host_size, dtype=torch.float32, device=self.device)
            for flat, offset in zip(flats, offsets, strict=False):
                low, high = max(offset, start), min(offset + flat.numel(), start + length)
                if low < high:
                    padded[low - start : high - start].copy_(_to_fp32(flat[low - offset : high - offset], scale))
            if dist.get_backend(group.host) == "nccl":
                summed = torch.empty(segment, dtype=torch.float32, device=self.device)
                dist.reduce_scatter_tensor(summed, padded, group=group.host)
            else:  # gloo has no reduce-scatter
                dist.all_reduce(padded, group=group.host)
                summed = padded[group.host_rank * segment : (group.host_rank + 1) * segment]
            if chunk.sums[window] is None:
                chunk.sums[window] = torch.empty(segment, dtype=torch.float32, pin_memory=self.stager.cuda)
            self._to_host(chunk.sums[window], summed, 1.0, chunk.fresh)

    def _to_host(self, target: torch.Tensor, source: torch.Tensor, scale: float, write: bool) -> None:
        for host, start, event, release in self.stager.pieces(source):
            self.adder.submit(target[start : start + host.numel()], host, scale, write, event, release)

    @staticmethod
    def _windows(total: int, members: int, window: int):
        """(start, length, segment) of the windows a chunk is reduced in: lengths at most ``window``, segments a padded
        1/``members`` of each."""
        return [
            (start, min(window, total - start), -(-min(window, total - start) // members))
            for start in range(0, total, window)
        ]

    def _agree(self, mine: list[int], process_group, names: tuple[str, ...], who: str) -> None:
        import torch.distributed as dist

        values = torch.tensor(mine, dtype=torch.int64, device=self.device)
        extremes = torch.cat([values, -values])
        dist.all_reduce(extremes, op=dist.ReduceOp.MAX, group=process_group)
        count = len(mine)
        differing = [
            f"{name} (this rank {int(own)}, {who} {int(low)} to {int(high)})"
            for name, own, low, high in zip(names, values, -extremes[count:], extremes[:count], strict=True)
            if low != high
        ]
        if differing:
            raise self._error(
                f"{who} are about to exchange different gradients, they differ in " + "; ".join(differing)
            )

    def independent_gradient_partition_epilogue(self):
        self.in_epilogue = True
        try:
            self._epilogue()
        finally:
            self.in_epilogue = False

    def reduce_ipg_grads(self, comm_dtype=None):
        self._check_order(comm_dtype)
        flushed = []
        if self.expert_grad_fp32:
            optimizer = self.optimizer
            dtypes = sorted(optimizer.ipg_buckets, key=str) if comm_dtype is None else [comm_dtype]
            flushed = [
                optimizer.bit16_groups[group_index][index]
                for dtype in dtypes
                for group_index, index, _ in optimizer.ipg_buckets[dtype].params
            ]
        self._reduce(comm_dtype=comm_dtype)
        self._release_fp32(flushed)
        if self.in_epilogue:  # the epilogue's reduce is the last of a model call
            self._end_call()

    def _bucketed(self, comm_dtype=None) -> dict[int, list[tuple[int, int, int]]]:
        optimizer = self.optimizer
        dtypes = sorted(optimizer.ipg_buckets, key=str) if comm_dtype is None else [comm_dtype]
        out: dict[int, list[tuple[int, int, int]]] = {}
        for dtype in dtypes:
            for group_index, index, _ in optimizer.ipg_buckets[dtype].params:
                process_group = optimizer.real_dp_process_group[group_index]
                numel = optimizer.bit16_groups[group_index][index].numel()
                out.setdefault(id(process_group), []).append((group_index, index, numel))
        return out

    def _check_order(self, comm_dtype) -> None:
        """Raises before a bucket is reduced unless its parameters continue the first call's sequence for their group:
        sums are kept by position."""
        for key, flushed in self._bucketed(comm_dtype).items():
            group = self.by_process_group[key]
            if not group.sealed:
                group.params.extend(flushed)
            elif group.params[group.bucketed : group.bucketed + len(flushed)] != flushed:
                raise self._error(
                    f"parameters (group, index, elements) {flushed} reached the gradient buckets of process group "
                    f"{group.ranks[:4]}... where earlier calls had "
                    f"{group.params[group.bucketed : group.bucketed + len(flushed)]}: the order changed between calls"
                )
            group.bucketed += len(flushed)

    def _end_call(self) -> None:
        self.in_epilogue = False
        for group in self.groups:  # every group checked before any is reset
            if group.sealed and (group.bucketed, group.position) != (len(group.params), len(group.chunks)):
                raise self._error(
                    f"this model call reduced {group.bucketed} parameters in {group.position} chunks for process group"
                    f" {group.ranks[:4]}..., earlier calls {len(group.params)} in {len(group.chunks)}"
                )
        for group in self.groups:  # sealed after one call: a group first seen later is refused, not appended
            group.sealed = True
            group.bucketed = group.position = 0
        self.calls += 1
        if self.stager.cuda:  # owners' partition writes of this call, for a drain issued on another stream
            self.last_call = torch.cuda.Event()
            self.last_call.record(torch.cuda.current_stream(self.device))
        if self.auto_drain and self.optimizer.is_gradient_accumulation_boundary():
            self.drain()

    # Once per request -----------------------------------------------------------------------------------------------

    def drain(self) -> None:
        """Exchanges the accumulated sums and adds them to the owners' FP32 partitions; every member of every group
        this rank holds must call it at the same point. A no-op with no call since the last drain."""
        if self.failed is not None:
            raise self._error(f"drain() after a refusal: {self.failed}")
        if any(group.position or group.bucketed for group in self.groups):
            raise self._error("drain() inside a model call: some gradient buckets of this call are not reduced yet")
        if self.calls == 0:
            return
        if self.expert_grad_fp32:
            left = [p for params in self.optimizer.bit16_groups for p in params if hasattr(p, FP32_GRAD_ATTR)]
            if left:
                raise self._error(f"{len(left)} FP32 expert weight gradients were never exchanged before this drain")
        arrived = time.time()
        try:
            self._drain(arrived)
        except BaseException as error:  # a drain that stopped part way leaves partitions partly added: latched
            self.failed = self.failed or f"a drain failed part way: {error}"
            raise

    def _drain(self, arrived: float) -> None:
        refusal: RuntimeError | None = None
        try:
            self.adder.wait()
        except RuntimeError as error:  # this rank's sums are incomplete; it still joins the checks below
            refusal = error
        if self.last_call is not None:
            torch.cuda.current_stream(self.device).wait_event(self.last_call)
        exchanged = [group for group in self.groups if len(group.ranks) > 1]  # a group of one holds all its slices
        for group in exchanged:
            mine = [
                group.role,
                self.calls,
                len(group.chunks),
                self.window,
                _digest([(chunk.total, chunk.window) for chunk in group.chunks]),
                _digest(group.params),
            ]
            names = ("group role", "calls", "chunks", "window", "chunk sizes", "parameters")
            try:
                self._agree(mine, group.process_group, names, "the group's members")
            except RuntimeError as error:  # every member of this group raised; the other groups must hear of it
                refusal = refusal or error
        self._agree_world(refusal)
        host_bytes = 0
        for group in self.groups:
            for chunk in group.chunks:
                host_bytes += sum(4 * total.numel() for total in chunk.sums if total is not None)
                if group in exchanged and group.host is None:
                    self._drain_slices(group, chunk)
                elif group in exchanged:
                    self._drain_host_summed(group, chunk)
                chunk.fresh, chunk.outputs = True, []  # views of the partition must not outlive step()
        if self.stager.cuda:
            torch.cuda.current_stream(self.device).synchronize()  # host-to-device reads done before sums are rewritten
        if self.drains == 0:
            logger.info(
                "request gradient accumulation: first drain after %d model calls, %d process groups, %d bytes of host "
                "FP32 sums on this rank",
                self.calls,
                len(self.groups),
                host_bytes,
            )
        logger.info(
            "request gradient accumulation: drain %d at %.3f after %d calls, staging waits %.3f s, host add waits at "
            "the drain %.3f s, drain %.3f s",
            self.drains,
            arrived,
            self.calls,
            self.stager.waited,
            self.adder.waited,
            time.time() - arrived,
        )
        self.drains += 1
        self.calls = 0
        self.stager.waited = self.adder.waited = 0.0

    def _agree_world(self, refusal: RuntimeError | None) -> None:
        """One flag over the optimizer's data-parallel group (every rank that holds this optimizer's dense weights: the
        world, or one pipeline stage) before any sum is exchanged: a refusal in one group stops every group there."""
        import torch.distributed as dist

        flag = torch.tensor([int(refusal is not None)], dtype=torch.int64, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.optimizer.dp_process_group)
        if refusal is not None:
            raise refusal
        if int(flag) != 0:
            raise self._error("another rank refused this drain: its group's members disagree on what to exchange")

    def _device_copy(self, host: torch.Tensor) -> torch.Tensor:
        return host.to(self.device, non_blocking=True)

    @staticmethod
    def _offsets(chunk: _Chunk) -> list[int]:
        offsets, start = [], 0
        for numel, _ in chunk.layout:
            offsets.append(start)
            start += numel
        return offsets

    def _drain_slices(self, group: _Group, chunk: _Chunk) -> None:
        """Window by window: this rank's sums of the slices it does not own, an FP32 all-reduce over the group (an owner
        contributes zeros: its own terms are in its partition), the owner adds the result."""
        import torch.distributed as dist

        offsets = self._offsets(chunk)
        for begin, length, _ in self._windows(chunk.total, 1, chunk.window):
            exchanged = torch.zeros(length, dtype=torch.float32, device=self.device)
            for index, ((numel, owned), offset) in enumerate(zip(chunk.layout, offsets, strict=True)):
                low, high = max(offset, begin), min(offset + numel, begin + length)
                if owned or low >= high:
                    continue
                total = chunk.sums[index]
                assert total is not None  # every call staged this slice: its sum exists
                exchanged[low - begin : high - begin].copy_(self._device_copy(total[low - offset : high - offset]))
            dist.all_reduce(exchanged, group=group.process_group)
            self._add_owned(chunk, offsets, begin, exchanged)

    def _drain_host_summed(self, group: _Group, chunk: _Chunk) -> None:
        """Window by window: this rank's segment of its host's sums, an FP32 all-reduce over the members at the same
        position on every host, a gather over the host's members, the owner adds its slices."""
        import torch.distributed as dist

        offsets = self._offsets(chunk)
        for window, (begin, length, _) in enumerate(self._windows(chunk.total, group.host_size, chunk.window)):
            summed = self._device_copy(chunk.sums[window])
            if group.column is not None:
                dist.all_reduce(summed, group=group.column)
            gathered = [torch.empty_like(summed) for _ in range(group.host_size)]
            dist.all_gather(gathered, summed, group=group.host)
            self._add_owned(chunk, offsets, begin, torch.cat(gathered)[:length])

    @staticmethod
    def _add_owned(chunk: _Chunk, offsets: list[int], begin: int, totals: torch.Tensor) -> None:
        for (numel, owned), offset, output in zip(chunk.layout, offsets, chunk.outputs, strict=True):
            low, high = max(offset, begin), min(offset + numel, begin + totals.numel())
            if owned and low < high:
                assert output is not None  # DeepSpeed hands an owned slice its partition view
                output.view(-1)[low - offset : high - offset].add_(totals[low - begin : high - begin])

    def step(self, closure=None):
        if self.failed is not None:
            raise self._error(f"step() after a refusal, before a restore: {self.failed}")
        pending = sum(len(params) for params in self._bucketed().values())
        if self.calls > 0 or pending > 0 or any(group.position for group in self.groups):
            raise self._error(
                f"step() with gradients of {self.calls} model calls not drained and {pending} parameters still in a "
                "gradient bucket: drain() has not run since the last call (with auto_drain, no call since was a "
                "request's last)"
            )
        return self._step(closure)

    def load_state_dict(self, *args, **kwargs):
        """A restore starts with nothing accumulated: sums of calls before it are dropped, not drained (after a failed
        operation no collective may start). The server restores at engine build or between requests; inside a request
        the FP32 partitions would keep the owners' own terms of the dropped calls, as the per-call path keeps all of
        them: DeepSpeed's ``zero_grad`` clears neither."""
        try:
            self.adder.wait()
        except RuntimeError:
            pass  # the restore drops what the failed add left
        loaded = self._load_state_dict(*args, **kwargs)
        for params in self.optimizer.bit16_groups:  # FP32 expert gradients a failed backward left behind
            for param in params:
                if hasattr(param, FP32_GRAD_ATTR):
                    delattr(param, FP32_GRAD_ATTR)
        self.adder._error = None  # cleared only once the restore has succeeded
        self.failed = None
        self.calls = 0
        for group in self.groups:
            group.position = group.bucketed = 0
            if not group.sealed:  # a first call that stopped part way: its layout is relearned
                group.chunks, group.params = [], []
            for chunk in group.chunks:
                chunk.fresh, chunk.outputs = True, []
        return loaded


def log_arrival(accumulator: RequestGradientAccumulator | None) -> None:
    """One line on every rank at engine build, with the switch on or off, so a job can show it arrived. Off, it reads
    nothing of the engine (its group fields are 0)."""
    dense_ranks = expert_copies = host_bytes = 0
    if accumulator is not None:
        import torch.distributed as dist

        dense = accumulator.optimizer.dp_process_group
        dense_ranks = dist.get_world_size(group=dense)
        expert_copies = max((len(g.ranks) for g in accumulator.groups if g.process_group is not dense), default=0)
        host_bytes = accumulator.host_bytes
    logger.info(
        "request gradient accumulator: mode=%s auto_drain=%s dense_ranks=%d expert_copies=%d host_bytes=%d "
        "expert_grad_fp32=%d",
        "host" if accumulator is not None else "off",
        accumulator.auto_drain if accumulator is not None else False,
        dense_ranks,
        expert_copies,
        host_bytes,
        int(accumulator.expert_grad_fp32) if accumulator is not None else int(expert_grad_fp32_from_env()),
    )


def install(optimizer: Any, auto_drain: bool = True) -> RequestGradientAccumulator:
    """Wraps ``optimizer`` so its gradients are exchanged once per request. Collective over the world: every rank calls
    it once, at engine build, before any model call. Raises when the optimizer is not the ZeRO-2 configuration this
    was written against."""
    import torch.distributed as dist

    def refuse(condition: str) -> ValueError:
        return ValueError(f"{ENV} is set, and exchanging gradients once per request needs {condition}")

    others = [
        name
        for name in _EXCLUSIVE
        if os.environ.get(name, "").strip() not in ("", "0", "1" if "INTERVAL" in name else "")
    ]
    if others:
        raise refuse(f"none of {_EXCLUSIVE} (it replaces them); set: {others}")
    replaced = [name for name in _WRAPPED if name in getattr(optimizer, "__dict__", {})]
    if replaced:
        raise refuse(f"to wrap {_WRAPPED} of an optimizer nobody has wrapped; {replaced} are already replaced")
    if not getattr(optimizer, "partition_gradients", False):
        raise refuse(f"a ZeRO stage 2 optimizer (partition_gradients); got {type(optimizer).__name__}")
    for name, expected in _SIGNATURES.items():
        method = getattr(optimizer, name, None)
        found = tuple(inspect.signature(method).parameters) if method is not None else None
        if found != expected:
            raise refuse(f"{type(optimizer).__name__}.{name}{expected}; this DeepSpeed has {found}")
    missing = [attribute for attribute in _ATTRIBUTES if not hasattr(optimizer, attribute)]
    if missing:
        raise refuse(f"{type(optimizer).__name__} attributes {missing}, which this DeepSpeed does not have")
    if getattr(optimizer, "zenflow", False):
        raise refuse("zero_optimization without zenflow")
    if type(getattr(optimizer, "optimizer", None)).__name__ == "MuonWithAuxAdam":
        raise refuse("an optimizer other than Muon (it copies reduced gradients back to the staging tensor)")
    for attribute, needed in dict(
        overlap_comm=False,
        cpu_offload=False,
        contiguous_gradients=True,
        reduce_scatter=True,
        use_multi_rank_bucket_allreduce=True,
    ).items():
        if getattr(optimizer, attribute) != needed:
            raise refuse(f"zero_optimization {attribute}={needed}; it is {getattr(optimizer, attribute)}")
    for index in range(len(optimizer.bit16_groups)):
        if not optimizer._use_compact_grad_partition_buffer(index):
            raise refuse(
                f"an FP32 gradient partition for parameter group {index} (data_types.grad_accum_dtype fp32 with bf16 "
                "or fp16 parameters)"
            )
    # The averaging divide in FP32 after the conversion, instead of on the bf16 staging tensor: this switch's own, or
    # nothing to do when the optimizer does not divide below FP32. Any other wrapper of average_tensor is refused.
    divides_below_fp32 = optimizer.gradient_average and optimizer.dtype != torch.float32
    if divides_below_fp32 and not getattr(optimizer, fp32_gradient_average.INSTALLED, False):
        if "average_tensor" in getattr(optimizer, "__dict__", {}):
            raise refuse(
                "average_tensor unwrapped or wrapped by ARCTIC_FP32_GRADIENT_AVERAGE; something else wraps it"
            )
        fp32_gradient_average.install(optimizer)

    world = dist.get_world_size()
    me = dist.get_rank()
    expert_grad_fp32 = expert_grad_fp32_from_env()
    gathered: list = [None] * world
    dist.all_gather_object(gathered, (_host_name(), expert_grad_fp32))
    hosts = [host for host, _ in gathered]
    # Every rank must take FP32 expert gradients, or none: a rank without them would add bf16-rounded terms silently.
    if len({fp32 for _, fp32 in gathered}) != 1:
        on = [rank for rank, (_, fp32) in enumerate(gathered) if fp32]
        raise refuse(f"{FP32_GRAD_ENV} set alike on every rank; it is 1 on ranks {on[:8]} only")
    roles: dict[int, int] = {}
    for index, pg in enumerate(optimizer.real_dp_process_group):
        roles.setdefault(id(pg), index)
    mine = {id(pg): pg for pg in optimizer.real_dp_process_group}
    my_keys = {key: (tuple(dist.get_process_group_ranks(pg)), roles[key]) for key, pg in mine.items()}
    every: list = [None] * world
    dist.all_gather_object(every, sorted(set(my_keys.values())))
    all_groups = sorted({key for per_rank in every for key in per_rank})
    # Every member of every group must hold it, or a drain would wait for a rank that never comes.
    absent = [(key, rank) for key in all_groups for rank in key[0] if key not in every[rank]]
    if absent:
        raise refuse(
            f"every member of a process group to reduce over it; missing (group ranks, role, rank): {absent[:3]}"
        )
    # Per group: summed on the host when every host holds the same number (>1) of its members. Its host and column
    # subgroups are its own; every rank creates every subgroup, in the same order.
    plans: dict[tuple, tuple[dict[int, tuple[int, ...]], dict[int, tuple[int, ...]]]] = {}
    for key in all_groups:
        by_host: dict[str, list[int]] = {}
        for rank in key[0]:
            by_host.setdefault(hosts[rank], []).append(rank)
        sizes = {len(members) for members in by_host.values()}
        if len(sizes) != 1 or sizes == {1}:
            continue
        members_per_host = [sorted(members) for members in sorted(by_host.values(), key=min)]
        host_of = {rank: tuple(members) for members in members_per_host for rank in members}
        column_of = {}
        if len(members_per_host) > 1:
            for position in range(len(members_per_host[0])):
                column = tuple(members[position] for members in members_per_host)
                column_of.update({rank: column for rank in column})
        plans[key] = (host_of, column_of)
    created: dict[tuple, Any] = {}
    for key in sorted(plans):
        host_of, column_of = plans[key]
        for ranks in sorted(set(host_of.values())) + sorted(set(column_of.values())):
            handle = dist.new_group(list(ranks))
            if me in ranks:
                created[key, ranks] = handle
    # One communicator over every rank of each host, for the per-call checks; the host-summed roles must match on it.
    host_sets = sorted({tuple(rank for rank in range(world) if hosts[rank] == name) for name in set(hosts)})
    host_world = None
    for ranks in host_sets:
        handle = dist.new_group(list(ranks))
        if me in ranks:
            host_world = handle
    summed_roles = [sorted(key[1] for key in every[rank] if key in plans) for rank in range(world)]
    uneven = [
        name for name in set(hosts) if len({tuple(summed_roles[r]) for r in range(world) if hosts[r] == name}) > 1
    ]
    if uneven:
        raise refuse(f"every rank of a host to sum the same groups on it; hosts {sorted(uneven)[:3]} differ")
    groups = []
    for key, pg in mine.items():
        ranks, role = my_keys[key]
        group = _Group(process_group=pg, ranks=ranks, role=role)
        if (ranks, role) in plans:
            host_of, column_of = plans[ranks, role]
            group.host = created[(ranks, role), host_of[me]]
            group.host_size, group.host_rank = len(host_of[me]), host_of[me].index(me)
            group.column = created[(ranks, role), column_of[me]] if me in column_of else None
        groups.append(group)
    host_bytes = 0
    for index, params in enumerate(optimizer.bit16_groups):
        group = next(g for g in groups if g.process_group is optimizer.real_dp_process_group[index])
        local = sum(param.numel() for param in params)
        own = int(optimizer.partition_size[index])
        host_bytes += 4 * (local // group.host_size if group.host is not None else max(0, local - own))
    accumulator = RequestGradientAccumulator(optimizer, groups, host_world, auto_drain, expert_grad_fp32)
    accumulator.host_bytes = host_bytes
    logger.info(
        "request gradient accumulation installed: %s=host, %d ranks on %d hosts, %d process groups (%d summed on the "
        "host first), about %d bytes of host FP32 sums on this rank (allocated at the first call), staging %d x %d "
        "bytes, auto_drain=%s",
        ENV,
        world,
        len(host_sets),
        len(groups),
        sum(group.host is not None for group in groups),
        host_bytes,
        _STAGING_SLOTS,
        accumulator.stager.slot_bytes,
        auto_drain,
    )
    return accumulator
