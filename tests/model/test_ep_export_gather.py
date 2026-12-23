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

"""The HF export of an expert-parallel model over real process groups (three EP ranks, two data-parallel replicas),
with and without the staged host copy."""

import logging
import os
import time
import weakref
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

pytest.importorskip("deepspeed")

_EP, _DP = 3, 2
_LOCAL_EXPERTS = 2
_LAYERS = 2
# Layer 1's experts sit in placement slots: slot order differs from logical order.
_SLOTS = [3, 0, 5, 1, 4, 2]
_PREFIX = "model.language_model.layers"
_SLEEP_S = 0.002


def _values(shape: tuple[int, ...], dtype: torch.dtype, *key: int) -> torch.Tensor:
    """Bytes that differ for every (tensor, EP rank, replica), so a misplaced or foreign shard never compares equal."""
    generator = torch.Generator().manual_seed(sum(value * 1009**index for index, value in enumerate(key, 1)))
    raw = torch.randint(0, 256, (*shape, torch.empty((), dtype=dtype).element_size()), generator=generator)
    return raw.to(torch.uint8).view(dtype).view(shape)


def _expert(layer: int, index: int, ep_rank: int, replica: int) -> torch.Tensor:
    # 2 * 5 * 3 bf16 values per rank: 60 bytes, so 16-byte pieces end on a short one.
    return _values((_LOCAL_EXPERTS, 5, 3), torch.bfloat16, layer, index, ep_rank, replica)


def _table(layer: int, ep_rank: int, replica: int) -> torch.Tensor:
    return _values((_LOCAL_EXPERTS, 3), torch.int64, layer, 7, ep_rank, replica)


def _dense(layer: int, index: int) -> torch.Tensor:
    return _values((4, 3), torch.float32, layer, 10 + index)


class _Model(nn.Module):
    @staticmethod
    def convert_layer_to_hf(layer_state, index):
        from arctic_platform.model.implementations.glm53.converting_glm5_next import convert_prime_layer_to_hf

        return convert_prime_layer_to_hf(layer_state, index)

    def __init__(self, ep_rank: int, replica: int, group_name: str):
        from arctic_platform.model.implementations.moe.expert_placement import _SLOT_ATTR

        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        layers = []
        for index in range(_LAYERS):
            layer = nn.Module()
            layer.input_layernorm = nn.Linear(3, 4, bias=False)
            layer.input_layernorm.weight.data = _dense(index, 0)
            layer.mlp = nn.Module()
            layer.mlp.router = nn.Module()
            layer.mlp.router.gate = nn.Linear(3, 4, bias=False)
            layer.mlp.router.gate.weight.data = _dense(index, 1)
            layer.mlp.experts = nn.Module()
            sharded = []
            for which, name in enumerate(("w1", "w2", "w3")):
                parameter = nn.Parameter(_expert(index, which, ep_rank, replica))
                layer.mlp.experts.register_parameter(name, parameter)
                sharded.append(parameter)
            # Frozen checkpoint state a weight sync skips: the export gathers it with the rank-0 gather.
            layer.mlp.table = nn.Parameter(_table(index, ep_rank, replica), requires_grad=False)
            layer.mlp.table._dss_skip_weight_sync = True
            sharded.append(layer.mlp.table)
            for parameter in sharded:
                parameter.group_name = group_name
                parameter.allreduce = False
                if index == 1 and parameter is not layer.mlp.table:
                    setattr(parameter, _SLOT_ATTR, torch.tensor(_SLOTS))
            layers.append(layer)
        self.model.language_model.layers = nn.ModuleList(layers)


def _expected() -> list[tuple[str, torch.Tensor]]:
    """Replica 0's export, built without the export code: names in order, each tensor whole."""
    expected = []
    for layer in range(_LAYERS):
        prefix = f"{_PREFIX}.{layer}"
        expected.append((f"{prefix}.input_layernorm.weight", _dense(layer, 0)))
        expected.append((f"{prefix}.mlp.table", torch.cat([_table(layer, rank, 0) for rank in range(_EP)])))
        stacks = [torch.cat([_expert(layer, which, rank, 0) for rank in range(_EP)]) for which in range(3)]
        if layer == 1:
            stacks = [stack[torch.tensor(_SLOTS)] for stack in stacks]
        for expert in range(_EP * _LOCAL_EXPERTS):
            for stack, name in zip(stacks, ("gate_proj", "down_proj", "up_proj"), strict=True):
                expected.append((f"{prefix}.mlp.experts.{expert}.{name}.weight", stack[expert]))
        # The conversion renames the router after it splits the experts.
        expected.append((f"{prefix}.mlp.gate.weight", _dense(layer, 1)))
    return expected


def _assert_same_export(actual: list[tuple[str, torch.Tensor]], expected: list[tuple[str, torch.Tensor]]) -> None:
    assert [name for name, _ in actual] == [name for name, _ in expected]
    for (name, got), (_, wanted) in zip(actual, expected, strict=True):
        assert got.device.type == "cpu", name
        assert got.dtype == wanted.dtype and got.shape == wanted.shape, name
        assert torch.equal(got.contiguous().view(torch.uint8), wanted.contiguous().view(torch.uint8)), name


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _export(model: nn.Module) -> tuple[list[tuple[str, torch.Tensor]], tuple, float]:
    """Drain one export as a slow consumer; returns its tensors, the arguments of its timing record and the seconds
    the drain took by this function's own clock."""
    import arctic_platform.model.implementations.moe.deepspeed_integration as integration

    handler = _Records()
    integration.get_logger().addHandler(handler)
    try:
        exported = []
        export = integration.build_iter_full_hf_weights(model)(include_skipped=True)
        begun = time.perf_counter()
        for item in export:
            time.sleep(_SLEEP_S)
            exported.append(item)
        drained = time.perf_counter() - begun
    finally:
        integration.get_logger().removeHandler(handler)
    records = [record for record in handler.records if record.msg.startswith("HF weight export:")]
    return exported, (records[0].args if records else ()), drained


def _drain_checking_release(model: nn.Module) -> None:
    """Drain one export keeping nothing: when a layer's gathers start, no earlier tensor is alive any more."""
    import arctic_platform.model.implementations.moe.deepspeed_integration as integration

    yielded = []
    gather = integration._gather_ep_weight_to_cpu

    def gather_after_release(*args, **kwargs):
        assert not any(tensor() is not None for tensor in yielded), "the export holds a tensor of an earlier layer"
        return gather(*args, **kwargs)

    integration._gather_ep_weight_to_cpu = gather_after_release
    try:
        for _, tensor in integration.build_iter_full_hf_weights(model)(include_skipped=True):
            yielded.append(weakref.ref(tensor))
            del tensor
    finally:
        integration._gather_ep_weight_to_cpu = gather


def _worker(rank: int, rendezvous: str, out_dir: str) -> None:
    import deepspeed.utils.groups as ds_groups
    from safetensors.torch import save

    import arctic_platform.model.implementations.moe.deepspeed_integration as integration

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=_EP * _DP, timeout=timedelta(seconds=120)
    )
    group_name = f"ep_size_{_EP}"
    previous_gather_bytes = integration._EXPORT_GATHER_BYTES
    try:
        groups = [dist.new_group(list(range(replica * _EP, (replica + 1) * _EP))) for replica in range(_DP)]
        ds_groups._EXPERT_PARALLEL_GROUP[group_name] = groups[rank // _EP]
        integration._EXPORT_GATHER_BYTES = 48
        model = _Model(rank % _EP, rank // _EP, group_name)

        exports = {}
        for staged in ("0", "1"):
            # Only the exporting rank reads the switch: its peers run the same collectives either way.
            os.environ[integration._STAGED_HOST_COPY_ENV] = staged if rank == 0 else "0"
            exported, timing, drained = _export(model)
            if rank != 0:
                assert exported == [] and timing == ()
                continue
            _assert_same_export(exported, _expected())
            exports[staged] = exported

            gathered_bytes, wall, collective, to_host, host_wait, reorder, consumer, other = timing
            assert gathered_bytes == _LAYERS * _EP * _LOCAL_EXPERTS * (3 * 5 * 3 * 2 + 3 * 8)
            assert min(collective, to_host, reorder) > 0
            assert host_wait > 0 if staged == "1" else host_wait == 0
            assert consumer >= 0.9 * _SLEEP_S * len(exported)
            # The stages are disjoint stretches of the exporting thread, so they never add up to more than the window.
            assert other > -1e-6
            # The window is the whole drain: this function's clock started just before it and stopped just after.
            assert drained - 0.25 < wall <= drained
        _drain_checking_release(model)
        if rank == 0:
            _assert_same_export(exports["1"], exports["0"])
            # One writer given either export writes the same file.
            assert save(dict(exports["1"])) == save(dict(exports["0"]))
            open(os.path.join(out_dir, "ok"), "w").close()
    finally:
        ds_groups._EXPERT_PARALLEL_GROUP.pop(group_name, None)
        integration._EXPORT_GATHER_BYTES = previous_gather_bytes
        dist.destroy_process_group()


def test_ep_export_over_replicated_ep_groups_is_whole_ordered_and_timed(tmp_path) -> None:
    """Both host copy paths export replica 0's tensors, bit for bit and in order, and account for their window."""
    mp.spawn(_worker, args=(f"file://{tmp_path}/rendezvous", str(tmp_path)), nprocs=_EP * _DP, join=True)
    assert os.path.exists(tmp_path / "ok")


@pytest.mark.parametrize("ep_size", [1, 3, 4, 7])
@pytest.mark.parametrize("staged", ["0", "1"])
@pytest.mark.parametrize("inference", [False, True])
def test_ep_gather_files_every_rank_piece_once_in_place(
    monkeypatch, ep_size: int, staged: str, inference: bool
) -> None:
    """A gather in pieces (the last one short) over more ranks than copy threads: each rank's bytes land in its rows,
    and the exporting rank and its peers issue the same collectives whichever host copy path is on. Under inference
    mode too, which the copy threads do not inherit."""
    import arctic_platform.model.implementations.moe.deepspeed_integration as integration

    shards = [_values((3, 7), torch.bfloat16, 3, rank) for rank in range(ep_size)]
    flat = [shard.view(torch.uint8).view(-1) for shard in shards]
    sent: list[int] = []

    def all_gather(outputs, local, *, group=None):
        offset = sum(sent)
        assert torch.equal(local, flat[0][offset : offset + local.numel()])
        for output, shard in zip(outputs, flat, strict=True):
            output.copy_(shard[offset : offset + local.numel()])
        sent.append(local.numel())

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: ep_size)
    monkeypatch.setattr(dist, "all_gather", all_gather)
    monkeypatch.setenv(integration._STAGED_HOST_COPY_ENV, staged)
    results, pieces = [], []  # results stay alive: freed memory must not come back holding the right bytes
    for is_master in (True, False):
        sent.clear()
        with torch.inference_mode(inference):
            results.append(
                integration._gather_ep_weight_to_cpu(
                    shards[0], object(), is_master=is_master, max_gather_bytes=10 * ep_size
                )
            )
        pieces.append(list(sent))

    assert pieces[0] == pieces[1] == ([] if ep_size == 1 else [10, 10, 10, 10, 2])
    assert results[1] is None
    assert results[0].dtype == torch.bfloat16 and results[0].shape == (3 * ep_size, 7)
    assert results[0].is_inference() == inference
    assert torch.equal(results[0].view(torch.uint8), torch.cat(shards).view(torch.uint8))


def _fake_group(monkeypatch, shards: list[torch.Tensor]) -> None:
    flat = [shard.view(torch.uint8).view(-1) for shard in shards]
    offset = [0]

    def all_gather(outputs, local, *, group=None):
        for output, shard in zip(outputs, flat, strict=True):
            output.copy_(shard[offset[0] : offset[0] + local.numel()])
        offset[0] += local.numel()

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: len(shards))
    monkeypatch.setattr(dist, "all_gather", all_gather)


def test_staged_host_copy_keeps_a_piece_until_slow_threads_have_filed_it(monkeypatch) -> None:
    import arctic_platform.model.implementations.moe.deepspeed_integration as integration

    shards = [_values((3, 7), torch.bfloat16, 5, rank) for rank in range(3)]
    _fake_group(monkeypatch, shards)
    file_rows = integration._file_rows

    def slow_file_rows(*args):
        time.sleep(0.02)
        file_rows(*args)

    monkeypatch.setattr(integration, "_file_rows", slow_file_rows)
    monkeypatch.setenv(integration._STAGED_HOST_COPY_ENV, "1")

    result = integration._gather_ep_weight_to_cpu(shards[0], object(), is_master=True, max_gather_bytes=12)

    assert torch.equal(result.view(torch.uint8), torch.cat(shards).view(torch.uint8))


def test_staged_host_copy_raises_what_a_filing_thread_raised(monkeypatch) -> None:
    import arctic_platform.model.implementations.moe.deepspeed_integration as integration

    shards = [_values((3, 7), torch.bfloat16, 6, rank) for rank in range(3)]
    _fake_group(monkeypatch, shards)

    def failing_file_rows(full_shards, piece, ranks, offset):
        if offset == 40:  # the last piece: nothing but the final join can report it
            raise RuntimeError("injected filing failure")

    monkeypatch.setattr(integration, "_file_rows", failing_file_rows)
    monkeypatch.setenv(integration._STAGED_HOST_COPY_ENV, "1")

    with pytest.raises(RuntimeError, match="injected filing failure"):
        integration._gather_ep_weight_to_cpu(shards[0], object(), is_master=True, max_gather_bytes=12)
