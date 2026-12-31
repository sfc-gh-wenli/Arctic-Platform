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
"""Opt-in: average ZeRO-2 gradients across data-parallel groups in FP32 (``ARCTIC_FP32_GRADIENT_AVERAGE=1``).

ZeRO-2's reduce-scatter path divides the gradient staging tensor in place by the number of data-parallel groups
(``average_tensor``: ``tensor.div_(dp_world_size / sequence_parallel_size)``) before the reduce converts it to the
communication dtype. The staging tensor is in the parameter dtype, so with bf16 weights the division rounds to bf16
whenever the divisor is not a power of two. This switch skips that division and divides the FP32 tensor instead,
inside ``allreduce_bucket``, where every reduction route of the reduce-scatter path converts (directly through
``allreduce_and_copy_with_multiple_ranks`` and through ``allreduce_no_retain``): bucketed gradients and gradients too
large for the bucket alike. Code that converts a staged gradient itself during the reduction (the deferred expert
exchange) divides with :func:`to_fp32`. The averaging reduces are communicated in FP32 whatever the configured
communication dtype. With FP32 communication and a power-of-two divisor the result is bit-identical to the switch off,
except for terms the bf16 division would have pushed below bf16's normal range, which keep more bits. Muon groups still
receive their averaged gradient in the parameter dtype: DeepSpeed copies their reduce result back to the staging slice.
"""

from __future__ import annotations

import inspect
import logging
import os
from typing import Any

import torch

ENV = "ARCTIC_FP32_GRADIENT_AVERAGE"
_PENDING = "_arctic_fp32_average_divisor"
INSTALLED = "_arctic_fp32_average_installed"  # set on an optimizer once this switch wraps it
_SIGNATURES = dict(
    average_tensor=("tensor", "communication_data_type"),
    allreduce_bucket=("bucket", "communication_data_type", "rank", "log", "divide", "process_group"),
)

logger = logging.getLogger(__name__)


def enabled_from_env() -> bool:
    value = os.environ.get(ENV, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{ENV} must be unset, 0 or 1; got {value!r}")
    return value == "1"


def to_fp32(optimizer: Any, staged: torch.Tensor) -> torch.Tensor:
    """``staged`` in FP32, divided by the data-parallel groups when this switch is averaging ``optimizer``'s
    gradients (while ``average_tensor`` runs); a new tensor either way."""
    converted = staged.to(torch.float32, copy=True)
    divisor = getattr(optimizer, _PENDING, None)
    return converted if divisor is None else converted.div_(divisor)


def install(optimizer: Any) -> None:
    from deepspeed import comm as dist

    def refuse(condition: str) -> ValueError:
        return ValueError(f"{ENV}=1 needs {condition}")

    replaced = [name for name in _SIGNATURES if name in getattr(optimizer, "__dict__", {})]
    if replaced:
        raise refuse(
            f"to wrap {tuple(_SIGNATURES)} of an optimizer nobody has wrapped; {replaced} are already replaced"
        )
    if not getattr(optimizer, "partition_gradients", False) or not getattr(optimizer, "reduce_scatter", False):
        raise refuse(
            f"a ZeRO stage 2 optimizer with reduce_scatter (the path that divides in place); got {optimizer!r}"
        )
    # Without contiguous gradients ZeRO-2 averages in its fallback reduce, which never calls average_tensor.
    if not optimizer.contiguous_gradients:
        raise refuse("zero_optimization contiguous_gradients=True")
    if not optimizer.gradient_average or optimizer.dtype == torch.float32:
        logger.info("%s=1, but this optimizer does not divide gradients below FP32: nothing to change", ENV)
        return
    for name, expected in _SIGNATURES.items():
        found = tuple(inspect.signature(getattr(optimizer, name)).parameters)
        if found != expected:
            raise refuse(f"DeepSpeed's {type(optimizer).__name__}.{name}{expected}; this DeepSpeed has {found}")
    divisor = dist.get_world_size(group=optimizer.dp_process_group) / float(optimizer.sequence_parallel_size)
    average_tensor, allreduce_bucket = optimizer.average_tensor, optimizer.allreduce_bucket

    def fp32_average_tensor(tensor, communication_data_type):
        optimizer.gradient_average = False  # skips its in-place division of the staging tensor
        setattr(optimizer, _PENDING, divisor)
        try:
            return average_tensor(tensor, communication_data_type)
        finally:
            optimizer.gradient_average = True
            setattr(optimizer, _PENDING, None)

    def fp32_allreduce_bucket(bucket, communication_data_type, rank=None, log=None, divide=True, process_group=None):
        pending = getattr(optimizer, _PENDING, None)
        if pending is not None:
            # One FP32 copy, divided, in place of DeepSpeed's flatten and conversion; a one-tensor bucket is reduced
            # as it is (flattening it makes no copy).
            sizes = [tensor.numel() for tensor in bucket]
            flat = torch.empty(sum(sizes), dtype=torch.float32, device=bucket[0].device)
            for piece, tensor in zip(flat.split(sizes), bucket, strict=True):
                piece.copy_(tensor.view(-1))
            bucket, communication_data_type = [flat.div_(pending)], torch.float32
        return allreduce_bucket(
            bucket, communication_data_type, rank=rank, log=log, divide=divide, process_group=process_group
        )

    optimizer.average_tensor = fp32_average_tensor
    setattr(optimizer, INSTALLED, True)
    optimizer.allreduce_bucket = fp32_allreduce_bucket
    logger.info("%s=1: gradients are divided by %s in FP32, after the conversion to FP32", ENV, divisor)
