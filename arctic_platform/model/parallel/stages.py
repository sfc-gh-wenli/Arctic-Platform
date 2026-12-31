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
"""Layout of a stage pipeline: consecutive ranks hold consecutive decoder layers.

The world is ``num_pipelines`` pipelines of ``num_stages`` stages of ``sp`` ranks each::

    rank = pipeline * (num_stages * sp) + stage * sp + sp_rank

A stage's ranks hold only that stage's layers. So every group that sums or partitions gradients stays inside one
stage: the dense group is the stage's ranks over all pipelines, and the copies of an expert are the ranks of that
group with the same ``rank % ep``. An expert-parallel group is a block of ``ep`` consecutive ranks inside one node.

``ARCTIC_STAGE_PIPELINE=<number of stages>`` switches it on; unset, empty or 1 is off. ``ARCTIC_STAGE_LAYERS=a,b,...``
gives the layers per stage. Without it the layers are split evenly, and the stages after the first take one more each
until the remainder is used up. This module does not import torch.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

STAGES_ENV = "ARCTIC_STAGE_PIPELINE"
LAYERS_ENV = "ARCTIC_STAGE_LAYERS"
VIRTUAL_OWNERS_ENV = "ARCTIC_STAGE_VIRTUAL_OWNERS"

# The only expert-parallel degree a training job may combine with stages (``refuse_unsupported_groups``).
SUPPORTED_EP_SIZE = 8
# The expert-parallel degree whose summation order the expert exchange reproduces by default.
DEFAULT_VIRTUAL_OWNERS = 32


@dataclass(frozen=True)
class StageLayout:
    num_stages: int
    stage: int
    num_pipelines: int
    pipeline: int
    layers: range  # global numbers of the layers held here
    sp_rank: int
    sp_size: int
    prev_rank: int | None  # global rank with the same sp_rank in the neighbour stage of this pipeline
    next_rank: int | None
    stage_ranks: list[int]  # every rank of this stage over all pipelines: the dense group
    num_layers: int  # of all stages

    @property
    def is_first(self) -> bool:
        return self.stage == 0

    @property
    def is_last(self) -> bool:
        return self.stage == self.num_stages - 1


def _positive_int(name: str, text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{name} takes positive integers; got {os.environ.get(name)!r}")
    return value


def requested_stages() -> int:
    """The number of stages ``ARCTIC_STAGE_PIPELINE`` asks for; 1 is off."""
    text = os.environ.get(STAGES_ENV, "").strip()
    return _positive_int(STAGES_ENV, text) if text else 1


def requested_layers_per_stage() -> list[int] | None:
    """``ARCTIC_STAGE_LAYERS`` as a list, or None when it is unset."""
    text = os.environ.get(LAYERS_ENV, "").strip()
    return [_positive_int(LAYERS_ENV, part) for part in text.split(",")] if text else None


def virtual_hosts(ep: int) -> int:
    """How many ranks of the reproduced expert-parallel degree one rank stands for in the expert exchange."""
    text = os.environ.get(VIRTUAL_OWNERS_ENV, "").strip()
    owners = _positive_int(VIRTUAL_OWNERS_ENV, text) if text else DEFAULT_VIRTUAL_OWNERS
    if owners % ep:
        raise ValueError(f"the expert-parallel degree to reproduce ({owners}) must be a multiple of ep_size={ep}")
    return owners // ep


def split_layers(num_layers: int, num_stages: int, layers_per_stage: list[int] | None = None) -> list[range]:
    """The global layer numbers of each stage."""
    if layers_per_stage is None:
        base, extra = divmod(num_layers, num_stages)
        if base == 0:
            raise ValueError(f"{num_layers} layers cannot fill {num_stages} stages")
        layers_per_stage = [base + (1 <= stage <= extra) for stage in range(num_stages)]
    if len(layers_per_stage) != num_stages or sum(layers_per_stage) != num_layers or min(layers_per_stage) < 1:
        raise ValueError(
            f"{LAYERS_ENV} must give {num_stages} positive layer counts that sum to {num_layers}; "
            f"got {layers_per_stage}"
        )
    stops = [sum(layers_per_stage[: stage + 1]) for stage in range(num_stages)]
    return [range(stop - count, stop) for stop, count in zip(stops, layers_per_stage)]


def rank_layout(
    rank: int,
    world: int,
    sp: int,
    ep: int,
    gpus_per_node: int,
    num_layers: int,
    *,
    num_stages: int | None = None,
    layers_per_stage: list[int] | None = None,
) -> StageLayout:
    """Where ``rank`` stands. ``num_stages`` and ``layers_per_stage`` default to the two environment variables."""
    if num_stages is None:
        num_stages = requested_stages()
    if layers_per_stage is None:
        layers_per_stage = requested_layers_per_stage()
    if min(world, sp, ep, gpus_per_node) < 1 or not 0 <= rank < world:
        raise ValueError(f"bad layout: rank={rank}, world={world}, sp={sp}, ep={ep}, gpus_per_node={gpus_per_node}")
    if sp % gpus_per_node:
        raise ValueError(f"a stage must fill whole nodes: sp_size={sp} is not a multiple of {gpus_per_node} GPUs")
    if gpus_per_node % ep:
        raise ValueError(f"an expert group must stay in one node: ep_size={ep} does not divide {gpus_per_node} GPUs")
    ranks_per_pipeline = num_stages * sp
    if world % ranks_per_pipeline:
        raise ValueError(
            f"world size {world} is not a whole number of pipelines of {num_stages} stages x sp_size={sp}"
        )
    pipeline, in_pipeline = divmod(rank, ranks_per_pipeline)
    stage, sp_rank = divmod(in_pipeline, sp)
    return StageLayout(
        num_stages=num_stages,
        stage=stage,
        num_pipelines=world // ranks_per_pipeline,
        pipeline=pipeline,
        layers=split_layers(num_layers, num_stages, layers_per_stage)[stage],
        sp_rank=sp_rank,
        sp_size=sp,
        prev_rank=rank - sp if stage > 0 else None,
        next_rank=rank + sp if stage < num_stages - 1 else None,
        stage_ranks=stage_ranks(stage, world, sp, num_stages),
        num_layers=num_layers,
    )


def stage_ranks(stage: int, world: int, sp: int, num_stages: int) -> list[int]:
    """Every rank of ``stage`` over all pipelines, in rank order."""
    return [rank for rank in range(world) if rank // sp % num_stages == stage]


def expert_copy_groups(world: int, sp: int, ep: int, num_stages: int) -> list[list[int]]:
    """The ranks that hold the same experts: the same ``rank % ep`` inside one stage."""
    return [
        [rank for rank in stage_ranks(stage, world, sp, num_stages) if rank % ep == position]
        for stage in range(num_stages)
        for position in range(ep)
    ]


def refuse_unsupported_groups(ep: int, ep_group_layout: str) -> None:
    if ep != SUPPORTED_EP_SIZE:
        raise ValueError(f"{STAGES_ENV} supports ep_size={SUPPORTED_EP_SIZE} only; got ep_size={ep}")
    if ep_group_layout == "mesh":
        raise ValueError(f"{STAGES_ENV} places experts inside a node; it cannot follow ep_group_layout='mesh'")


_LAYOUT: StageLayout | None = None


def set_current_layout(layout: StageLayout | None) -> None:
    global _LAYOUT
    _LAYOUT = layout


def current_layout() -> StageLayout | None:
    """This rank's layout, or None when stages are off. Raises when they are on but no groups were built for them."""
    if requested_stages() == 1:
        return None
    if _LAYOUT is None:
        raise RuntimeError(f"{STAGES_ENV} is set, but setup_parallel_groups has not built the stage groups")
    return _LAYOUT
