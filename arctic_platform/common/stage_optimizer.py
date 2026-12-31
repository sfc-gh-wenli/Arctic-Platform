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
"""One gradient norm and one overflow decision for the whole model when its layers are split into stages.

DeepSpeed computes both over a stage's own groups. Left alone, every stage would clip with its own norm, and one stage
could skip a step that the others take. ``install`` wraps the optimizer's ``scaled_global_norm`` and ``has_overflow``
once each, so the number of parameter groups, which differs between stages, never decides how many collectives a rank
runs. ZeRO's ``model_parallel_group`` stays unset: it reduces once per parameter group.

Limit: the stages agree on whether to step, not on whether the step finished. An exception inside the optimizer's own
step on one rank leaves other ranks updated, so the job must stay failed and restart from a checkpoint.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Any

import torch
import torch.distributed as dist

from arctic_platform.model.parallel.stages import STAGES_ENV

if TYPE_CHECKING:
    from arctic_platform.model.parallel.stages import StageLayout

logger = logging.getLogger(__name__)

# Settings that decide which collectives ``step`` runs and how it scales gradients: they must agree over the stages.
_SHARED_SETTINGS = ("dtype", "check_grad_overflow", "compute_grad_norm", "clip_grad", "loss_scale")


def _refuse(reason: str) -> ValueError:
    return ValueError(f"{STAGES_ENV} {reason}")


def install(optimizer: Any, layout: StageLayout) -> None:
    """Make ``optimizer`` use the norm and the overflow flag of all stages. Collective over the world."""
    if not getattr(optimizer, "partition_gradients", False):
        raise _refuse(f"needs a ZeRO stage 2 optimizer; got {type(optimizer).__name__}")
    if optimizer.model_parallel_group is not None:
        raise _refuse("needs an optimizer without a model-parallel group")
    if optimizer.cpu_offload:
        raise _refuse("does not support zero_optimization.offload_optimizer")
    if not optimizer.ignore_unused_parameters:
        raise _refuse("needs zero_optimization.ignore_unused_parameters=true: some parameters never get a gradient")
    if not optimizer.check_grad_overflow:
        raise _refuse("needs bf16.check_grad_overflow=true: without it a step with an infinite gradient is applied")
    if not optimizer.gradient_average:
        raise _refuse("needs gradient_allreduce_op=mean")
    dense_ranks = sorted(dist.get_process_group_ranks(optimizer.dp_process_group))
    if dense_ranks != layout.stage_ranks:
        raise _refuse(f"needs dense gradients reduced over the stage's ranks {layout.stage_ranks}, not {dense_ranks}")
    # A stage with a different answer would run other collectives than its neighbours, or scale its gradients
    # differently.
    settings = {name: str(getattr(optimizer, name)) for name in _SHARED_SETTINGS}
    everywhere: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(everywhere, settings)
    if any(other != settings for other in everywhere):
        raise _refuse(f"needs the same optimizer settings in every stage; got {everywhere}")

    stage_norm, stage_overflow = optimizer.scaled_global_norm, optimizer.has_overflow
    reports = dist.get_rank() == layout.stage_ranks[0]

    def model_norm(norm_type=2):
        norm = stage_norm(norm_type)
        # DeepSpeed reports an invalid norm as -1 or inf. Neither may be squared into the sum.
        valid = bool(torch.isfinite(norm)) and bool(norm >= 0)
        # One slot per stage, filled by one rank, then the count of ranks with an invalid norm. Every rank adds the
        # same FP64 squares in the same order, so every rank clips by the same bits.
        slots = torch.zeros(layout.num_stages + 1, dtype=torch.float64, device=norm.device)
        if not valid:
            slots[-1] = 1
        elif reports:
            slots[layout.stage] = norm.double() ** 2
        slots = slots.to(_communication_device())
        dist.all_reduce(slots)
        if slots[-1] > 0:
            return torch.full_like(norm, float("inf"))
        return slots[:-1].sum().sqrt().to(device=norm.device, dtype=norm.dtype)

    def model_overflow(partition_gradients=True):
        flag = torch.tensor([int(stage_overflow(partition_gradients))], device=_communication_device())
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    optimizer.scaled_global_norm = model_norm
    optimizer.has_overflow = model_overflow
    logger.info("gradient norm and overflow are combined over %d stages", layout.num_stages)


def refuse_shared_hosts(layout: StageLayout, host: str) -> None:
    """Refuse two stages under one host name. The request gradient accumulator checks every model call over the ranks of
    a host, and the stages do not run their calls at the same time. Collective over the world."""
    everywhere: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(everywhere, (host, layout.stage))
    stages_on: dict[str, set[int]] = {}
    for name, stage in everywhere:
        stages_on.setdefault(name, set()).add(stage)
    if shared := {name: sorted(held) for name, held in stages_on.items() if len(held) > 1}:
        raise _refuse(f"with request gradient accumulation needs a host name (DSS_RANK_HOST) per node; got {shared}")


def _communication_device() -> torch.device | str:
    from deepspeed.accelerator import get_accelerator

    return get_accelerator().current_device_name()
