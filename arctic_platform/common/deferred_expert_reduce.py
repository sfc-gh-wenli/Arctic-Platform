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

"""Exchange expert gradients across an expert's copies once per several model calls instead of on every call.

DeepSpeed ZeRO-2 all-reduces every flushed gradient bucket: expert slices over the copies of that expert, and the
slice's owner adds the FP32 sum into its FP32 gradient partition. With :data:`INTERVAL_ENV` set, :func:`install`
wraps methods of one optimizer instance so that the owner adds its own FP32 term on every call, every other copy sums
its terms in an FP32 accumulator, and the accumulators are all-reduced once per interval and at the last call of a
request (the gradient accumulation boundary). The same FP32 terms are summed in another association, so the
partition at ``step()`` equals the per-call exchange up to FP32 rounding. Dense gradients, and those of dense shards
(moe/dense_shard.py), are reduced on every call as before.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
from dataclasses import dataclass
from typing import Any

import torch

# Unset, "" or "1": off, nothing is installed. "request": exchange at the last call of a request. An integer k >= 2:
# exchange every k calls and at the last call of a request.
INTERVAL_ENV = "ARCTIC_EXPERT_REDUCE_INTERVAL"
_REQUEST = 0

# The DeepSpeed methods wrapped or relied on, with the parameter names this module was written against.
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
    is_gradient_accumulation_boundary=(),
    _use_compact_grad_partition_buffer=("group_idx",),
    _get_compact_grad_partition_slice=("group_idx", "partition_id", "param_id", "num_elements"),
    get_param_comm_dtype=("param",),
)
_ATTRIBUTES = (
    "expert_dp_process_group",
    "dp_process_group",
    "real_dp_process_group",
    "bit16_groups",
    "ipg_buckets",
    "sequence_parallel_size",
    "partition_size",
    "gradient_accumulation_dtype",
    "dtype",
    "device",
    "overlap_comm",
    "cpu_offload",
    "contiguous_gradients",
    "reduce_scatter",
    "use_multi_rank_bucket_allreduce",
)

_WRAPPED = (
    "allreduce_and_copy_with_multiple_ranks",
    "reduce_ipg_grads",
    "independent_gradient_partition_epilogue",
    "step",
)

logger = logging.getLogger(__name__)


def interval_from_env() -> int | None:
    """The interval :data:`INTERVAL_ENV` asks for: ``None`` when off, 0 for ``request``, else k."""
    value = os.environ.get(INTERVAL_ENV, "").strip()
    if value in ("", "1"):
        return None
    if value == "request":
        return _REQUEST
    if value.isdecimal() and int(value) >= 2:
        return int(value)
    raise ValueError(f'{INTERVAL_ENV} must be unset, "1" (off), "request" or an integer >= 2; got {value!r}')


@dataclass
class _Chunk:
    """One deferred all-reduce: its slices as (elements, owned) and the FP32 sums of the slices this rank does not
    own."""

    layout: tuple[tuple[int, bool], ...]
    sums: list[torch.Tensor | None]
    outputs: list[torch.Tensor | None]  # the owned slices' views of the FP32 partition, as of the latest call


class DeferredExpertReduce:
    """The deferred exchange of one optimizer: chunks are matched by their position in a model call."""

    def __init__(self, optimizer: Any, interval: int, group: Any) -> None:
        self.optimizer = optimizer
        self.interval = interval
        self.group = group  # the process group of the copies of this rank's experts
        # The chunks and the deferred parameters as (group, parameter id), in the order the first whole call since
        # a request's last exchange bucketed them. The chunks' slices differ between copies by what a rank owns; the
        # parameter sequence does not.
        self.chunks: list[_Chunk] = []
        self.params: list[tuple[int, int]] = []
        self.sealed = False  # a whole call has fixed the parameter order and the number of chunks
        self.bucketed = 0  # deferred parameters reduced in the open call
        self.position = 0  # chunks deferred in the open call
        self.calls = 0  # whole calls accumulated and not exchanged
        self.logged = False
        self.in_epilogue = False
        self._exchange = optimizer.allreduce_and_copy_with_multiple_ranks
        self._reduce = optimizer.reduce_ipg_grads
        self._epilogue = optimizer.independent_gradient_partition_epilogue
        self._step = optimizer.step
        optimizer.allreduce_and_copy_with_multiple_ranks = self.allreduce_and_copy_with_multiple_ranks
        optimizer.reduce_ipg_grads = self.reduce_ipg_grads
        optimizer.independent_gradient_partition_epilogue = self.independent_gradient_partition_epilogue
        optimizer.step = self.step

    def _error(self, what: str) -> RuntimeError:
        return RuntimeError(f"{what} ({INTERVAL_ENV} is on: expert gradients are exchanged at intervals)")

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
        if process_group != self.group:
            self._exchange(
                small_bucket,
                communication_data_type,
                log=log,
                divide=divide,
                process_group=process_group,
                bucket_ranks=bucket_ranks,
                output_bucket=output_bucket,
            )
            return
        if divide:  # average_tensor divides the bucket itself and passes divide=False; a dividing caller is unknown
            raise self._error("an expert gradient exchange asked to divide by the group size; deferral does not")
        slices = zip(small_bucket, output_bucket, strict=True)
        layout = tuple((buf.numel(), output is not None) for buf, output in slices)
        if self.position == len(self.chunks) and not self.sealed:
            self.chunks.append(_Chunk(layout, [None] * len(layout), []))
        if self.position >= len(self.chunks) or layout != self.chunks[self.position].layout:
            known = self.chunks[self.position].layout if self.position < len(self.chunks) else None
            raise self._error(
                f"expert gradient chunk {self.position} of this model call has slices (elements, owned) {layout}, "
                f"an earlier call had {known}: the bucket layout changed between calls, so their sums cannot be added"
            )
        chunk = self.chunks[self.position]
        self.position += 1
        chunk.outputs = list(output_bucket)
        # No stream event: overlap_comm is refused, so these reads are queued on the current stream where the
        # replaced all-reduce read the bucket, after its producers' events and before the bucket is reused.
        for index, (buf, output) in enumerate(zip(small_bucket, output_bucket, strict=True)):
            if output is not None:
                output.add_(buf.to(torch.float32))  # cast first, as the per-call path does before its reduce
                continue
            if chunk.sums[index] is None:
                chunk.sums[index] = torch.zeros(buf.numel(), dtype=torch.float32, device=buf.device)
            chunk.sums[index].add_(buf.to(torch.float32))

    def independent_gradient_partition_epilogue(self):
        self.in_epilogue = True
        try:
            self._epilogue()
        finally:
            self.in_epilogue = False

    def reduce_ipg_grads(self, comm_dtype=None):
        self._check_order(comm_dtype)
        self._reduce(comm_dtype=comm_dtype)
        # The epilogue's reduce is the last of a model call; exchanging here books the time to the reduce.
        if self.in_epilogue:
            self._end_call()

    def _check_order(self, comm_dtype) -> None:
        """Raises, before the buckets about to be flushed are reduced, unless their deferred parameters continue the
        first call's sequence: sums are kept by position, so another order would add different parameters."""
        flushed = self._bucketed_params(comm_dtype)
        if not self.sealed:
            self.params.extend(flushed)
        elif self.params[self.bucketed : self.bucketed + len(flushed)] != flushed:
            expected = self.params[self.bucketed : self.bucketed + len(flushed)]
            raise self._error(
                f"expert parameters (group, id) {flushed} reached the gradient buckets where earlier calls had "
                f"{expected} (from index {self.bucketed} of {len(self.params)}): the order changed between calls, so "
                "their sums cannot be added"
            )
        self.bucketed += len(flushed)

    def _bucketed_params(self, comm_dtype=None) -> list[tuple[int, int]]:
        """The deferred parameters, as (group, parameter id), in the buckets of ``comm_dtype`` (None: of all)."""
        optimizer = self.optimizer
        # The original's order of buckets (sort_dtypes).
        dtypes = sorted(optimizer.ipg_buckets, key=str) if comm_dtype is None else [comm_dtype]
        return [
            (group, param)
            for dtype in dtypes
            for group, _, param in optimizer.ipg_buckets[dtype].params
            if optimizer.real_dp_process_group[group] == self.group
        ]

    def _end_call(self) -> None:
        self.in_epilogue = False
        if self.sealed and (self.bucketed, self.position) != (len(self.params), len(self.chunks)):
            raise self._error(
                f"this model call reduced {self.bucketed} expert parameters in {self.position} chunks, earlier calls "
                f"{len(self.params)} in {len(self.chunks)}: the order changed between calls, so their sums cannot "
                "be added"
            )
        self.sealed = self.sealed or self.bucketed > 0
        self.bucketed = self.position = 0
        self.calls += 1
        boundary = self.optimizer.is_gradient_accumulation_boundary()
        if boundary or self.calls == self.interval:
            self._flush(release=boundary)
        # Views of the FP32 partition, used only by the flush above: kept, they would hold it past step().
        for chunk in self.chunks:
            chunk.outputs = []

    def _flush(self, release: bool) -> None:
        """Every copy all-reduces every chunk, in order. ``release`` drops the sums and the layout (a request ended:
        step, save and export get the memory back, and the next request may bucket in another order) where a flush
        inside a request zeroes the sums."""
        self._check_copies_agree()
        if not self.logged:  # once per process, after logging is set up: shows a job that the switch is active
            self.logged = True
            elements = sum(numel for chunk in self.chunks for numel, _ in chunk.layout)
            logger.info(
                "deferred expert gradient exchange: first exchange after %d model calls, %d chunks, %d elements",
                self.calls,
                len(self.chunks),
                elements,
            )
        for chunk in self.chunks:
            self._exchange_chunk(chunk, release)  # its exchange tensor is freed before the next one is allocated
        self.calls = 0
        if release:
            self.chunks, self.params, self.sealed = [], [], False

    def _check_copies_agree(self) -> None:
        """Raises on every copy of an expert, before any of them exchanges a gradient, unless all are about to
        exchange the same chunks of the same parameters: each rank checked its calls against its own first only."""
        from deepspeed import comm as dist

        def digest(items: list) -> int:
            return int.from_bytes(hashlib.blake2b(repr(items).encode(), digest_size=8).digest(), "big") >> 2

        names = ("chunks", "whole calls", "parameter order", "chunk sizes")
        sizes = [sum(numel for numel, _ in chunk.layout) for chunk in self.chunks]
        mine = torch.tensor([len(sizes), self.calls, digest(self.params), digest(sizes)], device=self.optimizer.device)
        extremes = torch.cat([mine, -mine])
        dist.all_reduce(extremes, op=dist.ReduceOp.MAX, group=self.group)
        differing = [
            f"{name} (this rank {int(own)}, the copies {int(low)} to {int(high)})"
            for name, own, low, high in zip(names, mine, -extremes[4:], extremes[:4], strict=True)
            if low != high
        ]
        if differing:
            raise self._error(
                "the copies of an expert are about to exchange different gradients, they differ in "
                + "; ".join(differing)
                + " (parameter order and chunk sizes as digests): their sums cannot be added"
            )

    def _exchange_chunk(self, chunk: _Chunk, release: bool) -> None:
        from deepspeed import comm as dist

        sizes = [numel for numel, _ in chunk.layout]
        exchanged = torch.zeros(sum(sizes), dtype=torch.float32, device=self.optimizer.device)
        pieces = exchanged.split(sizes)
        # An owner sends zeros: its own terms are already in its partition.
        for piece, total in zip(pieces, chunk.sums, strict=True):
            if total is not None:
                piece.copy_(total)
                if not release:
                    total.zero_()
                elif total.is_cuda:
                    # Freed next, and maybe allocated on a gradient hook's stream: keep it until this copy has run.
                    total.record_stream(torch.cuda.current_stream())
        if release:
            chunk.sums = [None] * len(chunk.sums)
        dist.all_reduce(exchanged, group=self.group)
        for piece, output in zip(pieces, chunk.outputs, strict=True):
            if output is not None:
                output.add_(piece)

    def step(self, closure=None):
        pending = len(self._bucketed_params())  # of a backward that raised before it reduced them
        if self.calls > 0 or self.bucketed > 0 or self.position > 0 or pending > 0:
            raise self._error(
                f"step() with expert gradients of {self.calls} whole model calls, {self.position} chunks of an "
                f"unfinished one and {pending} parameters still in a gradient bucket not exchanged across copies: "
                "no call since the last exchange was a request's last (gradient accumulation boundary)"
            )
        return self._step(closure)


def install(optimizer: Any, interval: int) -> DeferredExpertReduce | None:
    """Defers ``optimizer``'s expert exchanges to every ``interval`` calls (0: a request's last call only). Raises
    when the optimizer is not the ZeRO-2 configuration this was written against; returns ``None`` when no expert has
    more than one copy."""
    from deepspeed import comm as dist

    from arctic_platform.model.implementations.moe.dense_shard import is_dense_shard

    def refuse(condition: str) -> ValueError:
        return ValueError(f"{INTERVAL_ENV} is set, and deferring the expert gradient exchange needs {condition}")

    # A per-call wrapper that restores what it found (a timer) would put back the method from before this install.
    replaced = [name for name in _WRAPPED if name in getattr(optimizer, "__dict__", {})]
    if replaced:
        raise refuse(
            f"to wrap {_WRAPPED} of an optimizer nobody has wrapped; {replaced} are already replaced on this one "
            "(install once, at engine build, before any model call)"
        )
    if not getattr(optimizer, "partition_gradients", False):
        raise refuse(f"a ZeRO stage 2 optimizer (partition_gradients); got {type(optimizer).__name__}")
    for name, expected in _SIGNATURES.items():
        method = getattr(optimizer, name, None)
        if method is None:
            raise refuse(f"DeepSpeed's {type(optimizer).__name__}.{name}, which this DeepSpeed does not have")
        found = tuple(inspect.signature(method).parameters)
        if found != expected:
            raise refuse(f"{type(optimizer).__name__}.{name}{expected}; this DeepSpeed has {found}")
    missing = [attribute for attribute in _ATTRIBUTES if not hasattr(optimizer, attribute)]
    if missing:
        raise refuse(f"{type(optimizer).__name__} attributes {missing}, which this DeepSpeed does not have")
    # ZenFlow orders its own reduction: the bucket would be read without the producers' events.
    if getattr(optimizer, "zenflow", False):
        raise refuse("zero_optimization without zenflow")
    for attribute, needed in dict(
        overlap_comm=False,
        cpu_offload=False,
        contiguous_gradients=True,
        reduce_scatter=True,
        use_multi_rank_bucket_allreduce=True,
    ).items():
        if getattr(optimizer, attribute) != needed:
            raise refuse(f"zero_optimization {attribute}={needed}; it is {getattr(optimizer, attribute)}")
    # The groups this optimizer reduces routed experts over. A dense shard (moe/dense_shard.py) is expert-parallel
    # to DeepSpeed too, over its node's group; it is reduced on every call, like dense gradients.
    groups, shard_groups, accumulator_bytes = [], set(), 0
    for index, params in enumerate(optimizer.bit16_groups):
        group = optimizer.real_dp_process_group[index]
        if group is optimizer.dp_process_group or dist.get_world_size(group=group) == 1:
            continue
        shards = sum(is_dense_shard(param) for param in params)
        if shards == len(params):
            shard_groups.add(group)
            continue
        if shards > 0:
            raise refuse(f"parameter group {index} to hold experts or dense shards, not both")
        # Without the FP32 partition buffer the owner's gradient is the bucket slice the all-reduce writes back.
        if not optimizer._use_compact_grad_partition_buffer(index):
            raise refuse(
                f"an FP32 gradient partition for expert parameter group {index}: gradient accumulation dtype is "
                f"{optimizer.gradient_accumulation_dtype} and the parameter dtype {optimizer.dtype} (needs "
                "data_types.grad_accum_dtype fp32 with bf16 or fp16 parameters, and no Muon group)"
            )
        if group not in groups:
            groups.append(group)
        # What the per-call exchange sends these in: allreduce_bucket's dtype for them.
        sent = {
            torch.float32 if optimizer.sequence_parallel_size > 1 else optimizer.get_param_comm_dtype(param)
            for param in params
        }
        if sent != {torch.float32}:
            raise refuse(
                f"the per-call exchange of expert parameter group {index} to be FP32; it is {sorted(map(str, sent))}: "
                "with torch autocast initialised and sequence_parallel_size 1, DeepSpeed communicates a parameter in "
                "its own dtype, whatever communication_data_type says, so the deferred FP32 sums would not equal it"
            )
        accumulator_bytes += 4 * max(0, sum(param.numel() for param in params) - int(optimizer.partition_size[index]))
    if shard_groups.intersection(groups):
        raise refuse(
            "experts and dense shards reduced over different process groups; both are reduced over "
            f"{sorted(map(str, shard_groups.intersection(groups)))}, which is routed by group alone"
        )
    if len(groups) == 0:
        logger.info("%s is set, but no expert has more than one copy: nothing to defer or install", INTERVAL_ENV)
        return None
    # Chunks are exchanged in bucket order: two groups could wait on each other across ranks that bucket differently.
    if len(groups) > 1:
        raise refuse(f"this rank's experts to have one group of copies; they have {sorted(map(str, groups))}")
    logger.info(
        "deferred expert gradient exchange installed: %s=%s, experts with %d copies, "
        "%d bytes of FP32 accumulators on this rank (allocated at the first deferred call)",
        INTERVAL_ENV,
        interval or "request",
        dist.get_world_size(group=groups[0]),
        accumulator_bytes,
    )
    return DeferredExpertReduce(optimizer, interval, groups[0])
