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
"""Rank layout and process groups of a stage pipeline (``parallel/stages.py``).

The rank lists are checked against sets written out from pipeline, stage and sp coordinates, first for every rank of
simulated worlds, then on 16 gloo processes, where each registered group sums one-hot rank vectors so the
communicator itself says who is in it.
"""

from __future__ import annotations

import datetime
import os
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

import arctic_platform.model.parallel.groups as parallel_groups
from arctic_platform.model.parallel import stages
from arctic_platform.model.parallel.groups import ep_group_name
from arctic_platform.model.parallel.groups import setup_parallel_groups
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import reserve_free_port
from tests.model.test_expert_replica_groups import SubstituteCollectives

LAYERS = [11, 12, 12, 10]
LAYERS_OF = {4: LAYERS, 2: [6, 6]}  # by number of stages
# world, sp, ep, gpus_per_node, stages, copies of an expert
SHAPES = [(256, 32, 8, 8, 4, 8), (64, 16, 8, 8, 4, 2), (32, 8, 8, 8, 4, 1), (16, 8, 8, 8, 2, 1)]


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    for name in (stages.STAGES_ENV, stages.LAYERS_ENV, stages.VIRTUAL_OWNERS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(stages, "_LAYOUT", None)


def expected_groups(world, sp, ep, num_stages):
    """Per rank: its sequence-parallel, dense, expert and expert-copy group, enumerated from the coordinates."""
    pipelines = world // (num_stages * sp)

    def at(pipeline, stage, sp_rank):
        return pipeline * num_stages * sp + stage * sp + sp_rank

    expected = {}
    for pipeline in range(pipelines):
        for stage in range(num_stages):
            dense = [at(p, stage, r) for p in range(pipelines) for r in range(sp)]
            for sp_rank in range(sp):
                block, position = sp_rank // ep, sp_rank % ep
                expected[at(pipeline, stage, sp_rank)] = dict(
                    sp=[at(pipeline, stage, r) for r in range(sp)],
                    dense=dense,
                    ep=[at(pipeline, stage, block * ep + r) for r in range(ep)],
                    copies=[at(p, stage, b * ep + position) for p in range(pipelines) for b in range(sp // ep)],
                )
    assert sorted(expected) == list(range(world))
    return expected


@pytest.mark.parametrize("world,sp,ep,node,num_stages,copies", SHAPES)
def test_rank_layout(world, sp, ep, node, num_stages, copies):
    layers = LAYERS_OF[num_stages]
    layouts = [
        stages.rank_layout(rank, world, sp, ep, node, sum(layers), num_stages=num_stages, layers_per_stage=layers)
        for rank in range(world)
    ]
    expected = expected_groups(world, sp, ep, num_stages)
    for rank, layout in enumerate(layouts):
        assert rank == layout.pipeline * (num_stages * sp) + layout.stage * sp + layout.sp_rank
        assert layout.stage_ranks == expected[rank]["dense"]
        assert layout.is_first == (layout.prev_rank is None) == (layout.stage == 0)
        assert layout.is_last == (layout.next_rank is None) == (layout.stage == num_stages - 1)
        if not layout.is_last:
            neighbour = layouts[layout.next_rank]
            assert neighbour.prev_rank == rank
            assert (neighbour.pipeline, neighbour.stage, neighbour.sp_rank) == (
                layout.pipeline,
                layout.stage + 1,
                layout.sp_rank,
            )
            assert neighbour.layers.start == layout.layers.stop
    by_stage = {layout.stage: layout.layers for layout in layouts}
    ranges = {4: [range(0, 11), range(11, 23), range(23, 35), range(35, 45)], 2: [range(0, 6), range(6, 12)]}
    assert [by_stage[stage] for stage in range(num_stages)] == ranges[num_stages]


class StageWorld(SubstituteCollectives):
    """One rank of a stage pipeline, driven in-process. DeepSpeed's sequence-parallel state is a plain namespace."""

    def install(self, monkeypatch):
        super().install(monkeypatch)
        self.sp_mpu = type("Mpu", (), {})()
        self.sp_mpu.get_sequence_parallel_group = lambda: self.sp_mpu._SEQUENCE_PARALLEL_GROUP
        self.sp_mpu.get_sequence_data_parallel_group = lambda: self.sp_mpu._SEQUENCE_DATA_PARALLEL_GROUP
        self.sp_mpu.get_sequence_parallel_world_size = lambda: len(self.sp_mpu._SEQUENCE_PARALLEL_GROUP.ranks)
        self.sp_mpu.get_sequence_parallel_rank = lambda: self.sp_mpu._SEQUENCE_PARALLEL_GROUP.ranks.index(self.rank)
        monkeypatch.setattr(parallel_groups, "sp_mpu", self.sp_mpu)


def _switch_on(monkeypatch, num_stages=4, layers=None):
    monkeypatch.setenv(stages.STAGES_ENV, str(num_stages))
    monkeypatch.setenv(stages.LAYERS_ENV, ",".join(map(str, layers or LAYERS_OF[num_stages])))


@pytest.mark.parametrize("ep_group_layout", ["auto", "packed"])
@pytest.mark.parametrize("world,sp,ep,node,num_stages,copies", SHAPES)
def test_registered_groups(world, sp, ep, node, num_stages, copies, ep_group_layout, monkeypatch):
    """Every rank registers the expected four groups, and all ranks create the same groups in the same order."""
    _switch_on(monkeypatch, num_stages)
    expected, name, calls = expected_groups(world, sp, ep, num_stages), ep_group_name(ep), []
    for rank in range(world):
        simulated = StageWorld(world, rank, {peer: peer % ep for peer in range(world)})
        with monkeypatch.context() as patched:
            simulated.install(patched)
            result = setup_parallel_groups(sp, ep, world, node, ep_group_layout, num_layers=45)
        want, registered = expected[rank], simulated.ds_groups
        assert result.sp_group.ranks == want["sp"]
        assert (result.sp_world_size, result.sp_rank) == (sp, want["sp"].index(rank))
        assert simulated.sp_mpu._SEQUENCE_DATA_PARALLEL_GROUP.ranks == want["dense"]
        assert registered._EXPERT_PARALLEL_GROUP[name].ranks == want["ep"]
        assert registered._EXPERT_PARALLEL_GROUP_RANKS[name] == want["ep"]
        assert registered._EXPERT_DATA_PARALLEL_GROUP[name].ranks == want["copies"]
        assert registered._EXPERT_DATA_PARALLEL_GROUP_RANKS[name] == want["copies"]
        assert len(want["copies"]) == copies
        assert registered.mpu is simulated.sp_mpu
        assert stages.current_layout().stage_ranks == want["dense"]
        calls.append(simulated.new_group_calls)
    assert calls.count(calls[0]) == world
    # Four families of groups, each covering every rank exactly once.
    assert sorted(rank for ranks in calls[0] for rank in ranks) == sorted(list(range(world)) * 4)


def test_the_data_parallel_size_follows_a_later_mesh_without_stages(monkeypatch):
    _switch_on(monkeypatch, 2)
    world = StageWorld(32, 0, {peer: peer % 8 for peer in range(32)})
    with monkeypatch.context() as patched:
        world.install(patched)
        setup_parallel_groups(8, 8, 32, 8, num_layers=45)
        patched.setattr(parallel_groups.dist, "get_world_size", lambda group: len(group.ranks))
        assert world.sp_mpu.get_data_parallel_world_size() == 2
        world.sp_mpu._SEQUENCE_DATA_PARALLEL_GROUP = SimpleNamespace(ranks=list(range(32)))
        assert world.sp_mpu.get_data_parallel_world_size() == 4


def test_the_replica_check_refuses_copies_from_other_stages(monkeypatch):
    _switch_on(monkeypatch)
    world = StageWorld(64, 0, {peer: peer % 8 for peer in range(64)})
    with monkeypatch.context() as patched:
        world.install(patched)
        setup_parallel_groups(16, 8, 64, 8, num_layers=45)
        world.ds_groups._EXPERT_DATA_PARALLEL_GROUP_RANKS[ep_group_name(8)] = list(range(0, 64, 8))
        with pytest.raises(RuntimeError, match="is not the set of ranks"):
            parallel_groups.assert_expert_data_parallel_group_holds_every_replica(ep_group_name(8))


@pytest.mark.parametrize("value", [None, "", "1"])
def test_switch_off_takes_the_existing_path(value, monkeypatch):
    if value is not None:
        monkeypatch.setenv(stages.STAGES_ENV, value)
    monkeypatch.setenv(stages.LAYERS_ENV, "not read when off")
    monkeypatch.setattr(parallel_groups, "setup_stage_groups", None)
    monkeypatch.setattr(parallel_groups, "setup_node_local_groups", lambda *args: args)
    assert setup_parallel_groups(32, 8, 256, 8) == (32, 8, 256, 8)
    assert stages.current_layout() is None


def test_layer_split():
    assert [len(r) for r in stages.split_layers(45, 4)] == [11, 12, 11, 11]
    assert [len(r) for r in stages.split_layers(47, 4)] == [11, 12, 12, 12]
    for bad in ([11, 12, 12], [11, 12, 12, 11], [0, 12, 23, 10]):
        with pytest.raises(ValueError, match=stages.LAYERS_ENV):
            stages.split_layers(45, 4, bad)
    with pytest.raises(ValueError, match="cannot fill"):
        stages.split_layers(3, 4)


@pytest.mark.parametrize("rank,layers", [(3, range(0, 6)), (11, range(6, 12))])
def test_the_explicit_cut_decides_for_a_truncated_model(rank, layers, monkeypatch):
    """The caller passes the checkpoint's layer count, not the truncated model's."""
    _switch_on(monkeypatch, 2)
    StageWorld(16, rank, {peer: peer % 8 for peer in range(16)}).install(monkeypatch)
    setup_parallel_groups(8, 8, 16, 8, num_layers=45)
    assert stages.current_layout().layers == layers


def test_virtual_hosts(monkeypatch):
    assert stages.virtual_hosts(8) == 4
    monkeypatch.setenv(stages.VIRTUAL_OWNERS_ENV, "8")
    assert stages.virtual_hosts(8) == 1
    monkeypatch.setenv(stages.VIRTUAL_OWNERS_ENV, "12")
    with pytest.raises(ValueError, match="multiple of ep_size=8"):
        stages.virtual_hosts(8)


@pytest.mark.parametrize(
    "sp,ep,world,node,ep_group_layout,message",
    [
        (32, 4, 256, 8, "auto", "ep_size=8 only"),
        (32, 8, 256, 8, "mesh", "mesh"),
        (12, 8, 192, 8, "auto", "whole nodes"),
        (1, 8, 64, 8, "auto", "whole nodes"),
        (16, 8, 96, 8, "auto", "whole number of pipelines"),
        (32, 8, 256, 4, "auto", "stay in one node"),
        (32, 8, 256, None, "auto", "gpus_per_node"),
    ],
)
def test_refusals(sp, ep, world, node, ep_group_layout, message, monkeypatch):
    _switch_on(monkeypatch)
    simulated = StageWorld(world, 0, {})
    simulated.install(monkeypatch)
    with pytest.raises(ValueError, match=message):
        setup_parallel_groups(sp, ep, world, node, ep_group_layout, num_layers=45)
    assert simulated.new_group_calls == []
    assert stages._LAYOUT is None


def test_incomplete_requests_raise(monkeypatch):
    for bad in ("0", "-2", "four"):
        monkeypatch.setenv(stages.STAGES_ENV, bad)
        with pytest.raises(ValueError, match=stages.STAGES_ENV):
            stages.requested_stages()
    monkeypatch.setenv(stages.STAGES_ENV, "4")
    with pytest.raises(RuntimeError, match="has not built"):
        stages.current_layout()
    world = StageWorld(64, 0, {})
    world.install(monkeypatch)
    for cut in (None, "11,12,12,10"):  # a caller that knows nothing of stages passes no num_layers, whatever the cut
        if cut is not None:
            monkeypatch.setenv(stages.LAYERS_ENV, cut)
        with pytest.raises(ValueError, match="passed no num_layers"):
            setup_parallel_groups(16, 8, 64, 8)
    assert world.new_group_calls == [] and stages._LAYOUT is None


def test_activation_offload_is_refused(monkeypatch):
    from arctic_platform.model.implementations.gpu.activation_offload import install_activation_offload

    install_activation_offload(torch.nn.Linear(2, 2), use_streams=False, pin_memory_enabled=False)
    _switch_on(monkeypatch)
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match=f"activation offload.*{stages.STAGES_ENV}"):
        install_activation_offload(model, use_streams=False, pin_memory_enabled=False)
    assert "forward" not in vars(model)


def test_a_block_may_not_cross_stages(monkeypatch):
    _switch_on(monkeypatch, 2, [4, 4])
    monkeypatch.setattr(stages, "_LAYOUT", stages.rank_layout(0, 32, 8, 8, 8, 8))
    with pytest.raises(ValueError, match="would cross stages"):
        parallel_groups._consecutive_replica_groups(32, 16)


# --- Real process groups on nodes of 4 ------------------------------------------------------------------------------

SP, NODE, STAGES = 4, 4, 2


def _members(group) -> list[int]:
    """Who takes part in an all-reduce over ``group``."""
    seen = torch.zeros(torch.distributed.get_world_size())
    seen[torch.distributed.get_rank()] = 1
    torch.distributed.all_reduce(seen, group=group)
    assert seen.max() == 1
    return seen.nonzero().flatten().tolist()


def _gloo_rank(rank: int, world: int, ep: int, port: int, out: str) -> None:
    torch.set_num_threads(1)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        DS_ACCELERATOR="cpu",
        ARCTIC_STAGE_PIPELINE=str(STAGES),
    )
    import deepspeed.comm
    from deepspeed.utils import groups as ds_groups

    deepspeed.comm.init_distributed(
        dist_backend="gloo", auto_mpi_discovery=False, verbose=False, timeout=datetime.timedelta(seconds=120)
    )
    stages.SUPPORTED_EP_SIZE = ep
    result = setup_parallel_groups(SP, ep, gpus_per_node=NODE, num_layers=8)
    parallel_groups.log_topology(rank, SP, result.sp_rank, result.sp_group, ep, gpus_per_node=NODE)
    node_group = parallel_groups.setup_consecutive_expert_groups(NODE)
    mine = dict(
        sp=_members(result.sp_group),
        dense=_members(result.mpu.get_sequence_data_parallel_group()),
        ep=_members(ds_groups._get_expert_parallel_group(ep_group_name(ep))),
        copies=_members(ds_groups._get_expert_data_parallel_group(ep_group_name(ep))),
        node=_members(node_group),
        node_copies=_members(ds_groups._get_expert_data_parallel_group(ep_group_name(NODE))),
        layers=list(stages.current_layout().layers),
    )
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, mine)
    if rank == 0:
        torch.save(gathered, out)
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "world,ep",
    [(16, 2), (8, 4)],
    ids=["two pipelines, four copies", "one node per stage, one copy"],
)
def test_gloo_groups(world, ep, tmp_path):
    out = str(tmp_path / "groups.pt")
    port = reserve_free_port(get_unique_port_number() + 1, span=7, reuse_addr=True)
    mp.spawn(_gloo_rank, args=(world, ep, port, out), nprocs=world, join=True)
    expected = expected_groups(world, SP, ep, STAGES)
    nodes = expected_groups(world, SP, NODE, STAGES)
    for rank, got in enumerate(torch.load(out)):
        stage = rank // SP % STAGES
        assert got == dict(
            expected[rank],
            node=nodes[rank]["ep"],
            node_copies=nodes[rank]["copies"],
            layers=list(range(stage * 4, stage * 4 + 4)),
        )
