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

"""Send each expert gradient slice to the copy that owns it, instead of all-reducing it to every copy.

With ``use_multi_rank_bucket_allreduce`` (DeepSpeed's default) ZeRO-2 all-reduces the expert part of every flushed
bucket over the expert's copies, and every copy but the slice's owner drops the sum
(``allreduce_and_copy_with_multiple_ranks``). A ring all-reduce sends 2(R-1)/R of the bucket over each link, a ring
reduce to one root sends it once. ZeRO-2 partitions a flattened parameter group into contiguous ranges, so nearly
every bucket's expert slices have one owner. With :data:`ENV` set to ``1``, :func:`install` routes those slices
through DeepSpeed's own reduce-to-owner path (``allreduce_no_retain`` with ``rank=owner``), the path the optimizer
takes for every gradient when ``use_multi_rank_bucket_allreduce`` is off. Dense gradients keep the all-reduce. The
dtypes are those of the all-reduce it replaces; the owner adds the reduced slice into its partition as before.
"""

from __future__ import annotations

import inspect
import logging
import os
from typing import Any

ENV = "ARCTIC_EXPERT_REDUCE_TO_OWNER"
# The deferred exchange (Arctic-Platform deferred_expert_reduce) wraps the all-reduce this module bypasses.
_DEFERRED_ENV = "ARCTIC_EXPERT_REDUCE_INTERVAL"
_BUDGET_ENV = "ARCTIC_EXPERT_REDUCE_DEFER_GIB"

# The DeepSpeed methods wrapped or called, with the parameter names this module was written against.
_SIGNATURES = dict(
    allreduce_and_scatter=("bucket", "communication_data_type", "numel_per_bucket", "log", "divide", "process_group"),
    allreduce_no_retain=(
        "bucket",
        "communication_data_type",
        "numel_per_bucket",
        "rank",
        "log",
        "divide",
        "process_group",
        "output_bucket",
    ),
)
_ATTRIBUTES = (
    "bit16_groups",
    "real_dp_process_group",
    "dp_process_group",
    "overlap_comm",
    "cpu_offload",
    "reduce_scatter",
    "use_multi_rank_bucket_allreduce",
)

logger = logging.getLogger(__name__)


def enabled_from_env() -> bool:
    value = os.environ.get(ENV, "").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f'{ENV} must be unset, "0" (off) or "1"; got {value!r}')


def install(optimizer: Any) -> bool:
    """Reduces ``optimizer``'s expert slices to their owners from now on. Raises when the optimizer is not the
    ZeRO-2 configuration this was written against; returns False when no expert has more than one copy.
    """
    from deepspeed import comm as dist

    from arctic_platform.model.implementations.moe.dense_shard import is_dense_shard

    def refuse(condition: str) -> ValueError:
        return ValueError(f"{ENV}=1 needs {condition}")

    if os.environ.get(_DEFERRED_ENV, "").strip() not in ("", "1"):
        raise refuse(f"{_DEFERRED_ENV} unset: the deferred exchange wraps the all-reduce this switch bypasses")
    if os.environ.get(_BUDGET_ENV, "").strip():
        raise refuse(f"{_BUDGET_ENV} unset: it sends expert slices to their owner itself")
    if "allreduce_and_scatter" in getattr(optimizer, "__dict__", {}):
        raise refuse("an optimizer whose allreduce_and_scatter nobody has replaced (install once, at engine build)")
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
    # With overlap_comm the reduce path synchronizes the whole device before every reduce (allreduce_and_copy).
    for attribute, needed in dict(
        overlap_comm=False, cpu_offload=False, reduce_scatter=True, use_multi_rank_bucket_allreduce=True
    ).items():
        if getattr(optimizer, attribute) != needed:
            raise refuse(f"zero_optimization {attribute}={needed}; it is {getattr(optimizer, attribute)}")
    # The process groups routed experts are reduced over. Dense shards (moe/dense_shard.py) are expert-parallel to
    # DeepSpeed too; they keep the all-reduce, like dense gradients.
    groups, shard_groups = [], []
    for index, params in enumerate(optimizer.bit16_groups):
        group = optimizer.real_dp_process_group[index]
        if group is optimizer.dp_process_group or dist.get_world_size(group=group) == 1:
            continue
        target = shard_groups if all(is_dense_shard(param) for param in params) else groups
        if not any(group is known for known in target):
            target.append(group)
    if any(group is shard for group in groups for shard in shard_groups):
        raise refuse("routed experts and dense shards reduced over different process groups (routing is by group)")
    if not groups:
        logger.info("%s=1, but no expert has more than one copy: nothing to install", ENV)
        return False
    original = optimizer.allreduce_and_scatter

    def allreduce_and_scatter(
        bucket, communication_data_type, numel_per_bucket=500000000, log=None, divide=True, process_group=None
    ):
        # average_tensor hands over (copy_ranks, slice, partition_output); a slice with several consumers (a split
        # Muon matrix) needs the all-reduce.
        if not any(process_group is group for group in groups) or any(len(item[0]) != 1 for item in bucket):
            return original(bucket, communication_data_type, numel_per_bucket, log, divide, process_group)
        owners: dict[int, tuple[list, list]] = {}
        for copy_ranks, grad_slice, output in bucket:
            (owner,) = copy_ranks
            slices, outputs = owners.setdefault(owner, ([], []))
            slices.append(grad_slice)
            outputs.append(output)
        # In owner order, not bucket order: copies whose backward presents two owners' slices in different orders
        # still issue the same reduces in the same order.
        for owner in sorted(owners):
            slices, outputs = owners[owner]
            optimizer.allreduce_no_retain(
                slices,
                communication_data_type,
                numel_per_bucket=numel_per_bucket,
                rank=owner,
                divide=divide,
                process_group=process_group,
                output_bucket=outputs,
            )

    optimizer.allreduce_and_scatter = allreduce_and_scatter
    logger.info(
        "expert gradient exchange: reduce to the owner over %d expert group(s) of %s copies (%s=1)",
        len(groups),
        sorted({dist.get_world_size(group=group) for group in groups}),
        ENV,
    )
    return True
