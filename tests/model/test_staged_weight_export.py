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

"""Full-weight export of a tiny GLM-5.3 whose layers are split over pipeline stages, over real (gloo) process groups:
rank 0 yields the stream the unstaged model yields, or every rank raises."""

import copy
import itertools
import os
import time
import traceback
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from arctic_platform.model.parallel import stages as stage_layouts

pytest.importorskip("deepspeed")
pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")

_LAYERS, _EXPERTS, _EP = 6, 8, 2
_OWNERS = 8  # each of the two EP ranks stands for four owners of one expert


def _whole_model():
    from transformers.models.glm5_next import configuration_glm5_next as configuration

    from arctic_platform.model.implementations.glm53.modeling_glm5_next import Glm5NextForConditionalGenerationPrimeRL

    text = configuration.Glm5NextTextConfig(
        vocab_size=16, pad_token_id=0, eos_token_id=1, hidden_size=8, intermediate_size=16, moe_intermediate_size=4,
        num_hidden_layers=_LAYERS, num_attention_heads=2, num_key_value_heads=2, n_shared_experts=1,
        n_routed_experts=_EXPERTS, num_experts_per_tok=2, q_lora_rank=4, kv_lora_rank=4, qk_rope_head_dim=0,
        qk_nope_head_dim=4, v_head_dim=4, index_n_heads=2, index_head_dim=4, index_topk=16, index_kpool=4,
        linear_num_heads=2, linear_head_dim=4, hc_mult=2, layer_types=["linear_attention", "indexed_attention"] * 3,
        mlp_layer_types=["dense"] * 2 + ["sparse"] * 4,
    )  # fmt: skip
    vision = configuration.Glm5NextVisionConfig(
        depth=1, hidden_size=8, intermediate_size=8, num_heads=2, out_hidden_size=8, projection_intermediate_size=8,
        image_size=14, patch_size=14,
    )  # fmt: skip
    config = configuration.Glm5NextConfig(
        text_config=text.to_dict(), vision_config=vision.to_dict(), image_token_id=2, video_token_id=3,
        image_start_token_id=4, image_end_token_id=5, video_start_token_id=6, video_end_token_id=7,
    )  # fmt: skip
    model = Glm5NextForConditionalGenerationPrimeRL(config).to(torch.bfloat16)
    generator = torch.Generator().manual_seed(0)
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        if tensor.is_floating_point():
            dtype = torch.float32 if model.keeps_fp32_parameter(name) else tensor.dtype
            tensor.data = torch.randn(tensor.shape, generator=generator).to(dtype)
    # Frozen expert-parallel rows a weight sync skips: a checkpoint gathers them on the exporting rank alone.
    table = nn.Parameter(torch.randn(2 * _EP, 3, generator=generator), requires_grad=False)
    model.model.language_model.layers[-1].mlp.table = table
    model._ap_weights_random_initialized = True  # no source checkpoint to copy the prediction layers from
    return model


def _shard_experts(model, ep_rank, experts_of_rank):
    for module in model.modules():
        if hasattr(module, "table"):
            table = module.table
            table.data = table.data[2 * ep_rank : 2 * ep_rank + 2].clone()
            table.allreduce, table.group_name = False, f"ep_size_{_EP}"
            table._dss_skip_weight_sync = True  # a copied parameter loses its marks
        if hasattr(module, "w1") and hasattr(module, "w3") and module.w1.shape[0] == _EXPERTS:
            for name in ("w1", "w2", "w3"):
                shard = nn.Parameter(getattr(module, name).data[experts_of_rank].clone())
                shard.allreduce, shard.group_name = False, f"ep_size_{_EP}"
                setattr(module, name, shard)
    return model


def _stage_model(whole, layout, ep_rank, keep=None):
    """The model ``keep_stage`` leaves on one stage; ``keep`` then overrides which layers it holds."""
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage
    from arctic_platform.model.implementations.moe import expert_placement

    model = copy.deepcopy(whole)
    keep_stage(model, layout)
    if keep is not None:
        layers = copy.deepcopy(whole.model.language_model.layers)
        model.model.language_model.layers._modules = {str(index): layers[index] for index in keep}
    if layout.pipeline > 0:  # an export that reads another pipeline's copy shows
        for tensor in model.parameters():
            tensor.data = tensor.data + 1
    owners = _EXPERTS // _OWNERS
    held = [e for owner in range(ep_rank, _OWNERS, _EP) for e in range(owner * owners, (owner + 1) * owners)]
    _shard_experts(model, ep_rank, held)
    # The order apply_expert_placement records when it loads such a stage.
    slots = expert_placement.inverse(torch.tensor(expert_placement.virtual_host_slots(_EXPERTS, _EP, _OWNERS // _EP)))
    for name, tensor in model.named_parameters():
        if ".experts." in name:
            setattr(tensor, expert_placement._SLOT_ATTR, slots)
    return model


def _layout(rank, cuts, sp):
    os.environ[stage_layouts.LAYERS_ENV] = ",".join(map(str, cuts))
    return stage_layouts.rank_layout(rank, dist.get_world_size(), sp, _EP, _EP, _LAYERS, num_stages=len(cuts))


def _register(model):
    from arctic_platform.model import weight_export
    from arctic_platform.model.implementations.glm53.deepspeed_integration import (
        _build_iter_full_hf_weights_with_auxiliary,
    )
    from arctic_platform.model.implementations.moe.vllm_weights import build_iter_full_vllm_weights

    weight_export.register_weight_export(
        model,
        weight_export.WeightExportContract(
            hf=_build_iter_full_hf_weights_with_auxiliary, vllm=build_iter_full_vllm_weights
        ),
    )
    return model


def _stream(model, weight_format, *, slow=False):
    from arctic_platform.model.weight_export import iter_model_weights

    checkpoint = dict(include_skipped=True) if weight_format == "hf" else {}
    for name, tensor in iter_model_weights(
        model, weight_format, is_master=dist.get_rank() == 0, is_zero3=False, **checkpoint
    ):
        if slow and name.endswith("norm.weight"):
            time.sleep(0.05)
        yield name, tensor
        del tensor


def _assert_same(actual, expected):
    assert [name for name, _ in actual] == [name for name, _ in expected]
    for (name, got), (_, wanted) in zip(actual, expected, strict=True):
        assert (got.dtype, got.shape, got.device) == (wanted.dtype, wanted.shape, wanted.device), name
        assert torch.equal(
            got.contiguous().view(-1).view(torch.uint8), wanted.contiguous().view(-1).view(torch.uint8)
        ), name


def _entry(rank, world, worker, args, tmp, results, timeout=60):
    import deepspeed.utils.groups as ds_groups

    torch.set_num_threads(1)
    os.environ.update(GLOO_SOCKET_IFNAME="lo")
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(f"{tmp}/store", world),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=timeout),
    )
    try:
        groups = [dist.new_group(list(range(start, start + _EP))) for start in range(0, world, _EP)]
        ds_groups._EXPERT_PARALLEL_GROUP[f"ep_size_{_EP}"] = groups[rank // _EP]
        stages = SimpleNamespace(layout=None)
        stage_layouts.current_layout = lambda: stages.layout
        results[rank] = worker(rank, stages, *args)
        dist.barrier()  # a rank that leaves first would close its connections under the others
    except BaseException:
        results.setdefault("first failure", traceback.format_exc())  # the others fail on its closed connections
        raise
    finally:
        dist.destroy_process_group()


def _run(worker, tmp_path, world, *args, entry=_entry):
    results = mp.Manager().dict()
    try:
        mp.spawn(entry, args=(world, worker, args, str(tmp_path), results), nprocs=world, join=True)
    except mp.ProcessRaisedException:
        pytest.fail(results["first failure"])
    return dict(results)


def _watch_memory(model):
    """Record in ``held`` each unit start and each receive at which an earlier exported tensor is alive."""
    import arctic_platform.model.implementations.moe.deepspeed_integration as integration
    from arctic_platform.model.implementations.moe import expert_placement
    from arctic_platform.model.implementations.moe import stage_export

    own = {p.untyped_storage().data_ptr() for p in [*model.parameters(), *model.buffers()]}
    live, seen = [], dict(gathered=0, sent=0, received=0, held=[])

    def track(tensor):
        if tensor is not None and tensor.untyped_storage().data_ptr() not in own:
            live.append(StorageWeakRef(tensor.untyped_storage()))

    def check(what):
        live[:] = [ref for ref in live if not ref.expired()]
        if live:
            seen["held"].append(f"{what} holding {len(live)} earlier tensors")

    def wrap(owner, name, kind, before, result):
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            before(*args)
            seen[kind] += 1
            value = original(*args, **kwargs)
            if result:
                track(value)
            return value

        setattr(owner, name, wrapped)

    export = stage_export.iter_staged_export

    def staged(model, layout, by_layer, export_layer):
        def one_layer(index, tensors):
            check(f"starts unit {index}")
            yield from export_layer(index, tensors)

        return export(model, layout, by_layer, one_layer)

    integration.iter_staged_export = stage_export.iter_staged_export = staged
    wrap(expert_placement, "cat_expert_shards", "gathered", lambda *_: None, True)
    wrap(integration, "_gather_ep_weight_to_cpu", "gathered", lambda *_: None, True)
    wrap(stage_export, "_send", "sent", track, False)

    wrap(stage_export, "_receive", "received", lambda *_: check("receives a tensor"), True)
    return seen


def _compare(rank, stages, cuts, sp, piece_bytes):
    from arctic_platform.model.implementations.moe import stage_export

    stage_export._PIECE_BYTES = piece_bytes
    whole = _whole_model()
    per, ep_rank = _EXPERTS // _EP, rank % _EP
    contiguous = list(range(ep_rank * per, (ep_rank + 1) * per))
    unstaged = _register(_shard_experts(copy.deepcopy(whole), ep_rank, contiguous))
    layout = _layout(rank, cuts, sp)
    staged = _register(_stage_model(whole, layout, rank % _EP))
    counts = {}
    for weight_format in ("vllm", "hf"):
        stages.layout = None
        expected = list(_stream(unstaged, weight_format))
        stages.layout = layout
        actual = list(_stream(staged, weight_format, slow=True))
        if rank == 0:
            assert len({tensor.dtype for _, tensor in expected}) > 1
            _assert_same(actual, expected)
        else:
            assert actual == expected == []
        counts[weight_format] = len(actual)
    seen = _watch_memory(staged)
    for weight_format in ("vllm", "hf"):
        for _, tensor in _stream(staged, weight_format, slow=True):
            del tensor
    return counts, seen


@pytest.mark.parametrize(
    "world, cuts, sp, piece_bytes",
    [(6, (3, 1, 2), 2, 1 << 26), (8, (4, 2), 2, 1 << 26), (8, (1, 5), 4, 24)],
    ids=["three stages", "two pipelines", "stages wider than an expert group, sent in pieces"],
)
def test_staged_export_is_the_unstaged_stream_one_unit_at_a_time(tmp_path, world, cuts, sp, piece_bytes):
    results = _run(_compare, tmp_path, world, cuts, sp, piece_bytes)
    masters = [stage * sp for stage in range(len(cuts))]
    assert min(results[0][0].values()) > _LAYERS
    assert results[0][1]["received"] > 0
    for rank, (_, seen) in results.items():
        assert (seen["sent"] > 0) == (rank in masters[1:]), rank
        assert seen["held"] == [], rank


def _failure(rank, stages, monkeypatch, kind, weight_format):
    from arctic_platform.model.weight_export import CollectiveWeightExportError

    layout = stages.layout = _layout(rank, (2, 3, 1), 2)
    keep = {
        "missing middle": {1: [2, 4]},
        "missing tail": {2: []},
        "duplicate layer": {2: [4, 5]},
        "layer of the next stage": {0: [0, 1, 2], 1: [3, 4]},
        "one rank lacks a layer": {1: [2, 4]} if rank == 3 else {},
    }.get(kind, {})
    whole = _whole_model()
    model = _stage_model(whole, layout, rank % _EP, keep.get(layout.stage))
    if kind == "duplicate name" and layout.stage == 1:
        model.model.language_model.norm = copy.deepcopy(whole.model.language_model.norm)
    if kind == "no head" and layout.stage == 2:
        del model.model.language_model.norm, model.model.language_model.hc_head, model.lm_head
    if kind in ("no lm_head", "lm_head on the first stage") and layout.stage == 2:
        model.lm_head = None
    if kind == "lm_head on the first stage" and layout.stage == 0:
        model.lm_head = copy.deepcopy(whole.lm_head)
    if kind == "one rank lists experts in another order" and rank == 3:
        experts = next(iter(model.model.language_model.layers)).mlp.experts
        experts._parameters = dict(reversed(experts._parameters.items()))
    if kind == "live prediction layer":
        from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm

        # Rank 0 keeps the layer after the last from the source checkpoint; the last stage holds a live copy too.
        monkeypatch.setattr(glm, "preserved_auxiliary_names", lambda _model: (_PREDICTION,))
        monkeypatch.setattr(glm, "iter_preserved_auxiliary_weights", lambda _: iter([(_PREDICTION, torch.ones(8))]))
        if layout.stage == 2:
            layer = nn.Module()
            layer.input_layernorm = copy.deepcopy(whole.model.language_model.layers[5].input_layernorm)
            model.model.language_model.layers._modules[str(_LAYERS)] = layer
    if kind == "short layout":  # every stage delivers what the layout says, but the layout misses the last layer
        layout = stages.layout = replace(layout, layers=range(min(layout.layers.start, 5), min(layout.layers.stop, 5)))
        if layout.stage == 2:
            model.model.language_model.layers = nn.ModuleList()
    if kind in ("conversion", "repeated output") and layout.stage == 1:
        from arctic_platform.model.implementations.glm53 import vllm_weights

        def broken(layer_sd, layer_idx, **_):
            if kind == "conversion":
                raise RuntimeError(f"cannot convert {layer_idx}")
            layer_sd["lm_head.weight"] = torch.zeros(1)

        monkeypatch.setattr(vllm_weights, "convert_glm5_next_layer_to_vllm", broken)
        monkeypatch.setattr(type(model), "convert_layer_to_hf", staticmethod(broken))
    names = []
    try:
        for name, _ in _stream(_register(model), weight_format):
            names.append(name)
    except CollectiveWeightExportError as exc:
        return names, str(exc)
    return names, None


_PREDICTION = f"model.language_model.layers.{_LAYERS}.input_layernorm.weight"
_FAILURES = {
    "missing middle": "no stage holds layers [3]",
    "missing tail": "no stage holds layers [5]",
    "short layout": "no stage holds layers [5]",
    "no head": "stage 2 lacks ['lm_head.weight', 'model.language_model.",
    "no lm_head": "stage 2 lacks ['lm_head.weight']",
    "lm_head on the first stage": "stage 0 holds ['lm_head.weight'] outside its cut",
    "duplicate layer": "stage 2 holds layers [4] outside its cut",
    "layer of the next stage": "stage 0 holds layers [2] outside its cut",
    "live prediction layer": "stage 2 holds layers [6] outside its cut",
    "duplicate name": "stage 1 holds ['model.language_model.norm.weight'] outside its cut",
    "one rank lacks a layer": "rank 3 lists other tensors than rank 2",
    "one rank lists experts in another order": "rank 3 lists other tensors than rank 2",
    "conversion": "stage 1, layer 2: RuntimeError: cannot convert 2",
    "repeated output": "stage 1, layer 2: exported twice: [",
}


def _failures(rank, stages):
    # One set of processes: each refusal must leave the group usable for the next export.
    results = {}
    for kind in _FAILURES:
        for weight_format in ("vllm", "hf"):
            with pytest.MonkeyPatch.context() as monkeypatch:
                results[kind, weight_format] = _failure(rank, stages, monkeypatch, kind, weight_format)
    return results


def test_staged_export_fails_on_every_rank_and_names_the_layer(tmp_path):
    results = _run(_failures, tmp_path, 6)
    for (kind, weight_format), (names, error) in results[0].items():
        assert _FAILURES[kind] in (error or "no error"), (kind, weight_format)
        if kind not in ("conversion", "repeated output"):  # refused before any live tensor
            preserved = kind == "live prediction layer" and weight_format == "hf"
            assert names == ([_PREDICTION] if preserved else []), kind
        for rank in range(1, 6):
            # A checkpoint's peers return, to reach the writer's status barrier; a weight sync's raise.
            expected = ([], error if weight_format == "vllm" else None)
            assert results[rank][kind, weight_format] == expected, (kind, weight_format, rank)


_GROUP_TIMEOUT = 15


def _interrupted(rank, stages, kind, weight_format):
    """Error and seconds of an export that one rank leaves while the others are still in it."""
    layout = stages.layout = _layout(rank, (2, 2, 2), 2)
    model = _stage_model(_whole_model(), layout, rank % _EP)
    _register(model)
    if kind == "last header" and rank == 5:
        from arctic_platform.model.implementations.moe import stage_export

        last = stage_export._agree_on_units  # the units, in stream order
        units, original_unit = [], stage_export._export_unit

        def agree(*args):
            units.extend(last(*args))
            return units

        def fails_after_the_last_gather(*args):
            yield from original_unit(*args)
            if args[5:7] == units[-1]:
                raise MemoryError("no memory for the header")

        stage_export._agree_on_units, stage_export._export_unit = agree, fails_after_the_last_gather
    if kind == "gather" and rank == 2:
        calls, original = [], dist.all_gather

        def fails_between_two_gathers(*args, **kwargs):
            calls.append(None)
            if len(calls) == 2:
                raise RuntimeError("no memory for a shard")
            return original(*args, **kwargs)

        dist.all_gather = fails_between_two_gathers
    started = time.monotonic()
    try:
        for name, _ in _stream(model, weight_format):
            if kind in name:
                raise RuntimeError("the sampler is gone")
    except Exception as exc:
        return str(exc), time.monotonic() - started
    return None, time.monotonic() - started


def _interrupted_entry(rank, world, worker, args, tmp, results):
    try:
        _entry(rank, world, worker, args, tmp, results, timeout=_GROUP_TIMEOUT)
    except RuntimeError:
        if rank not in results:  # else only the closing barrier failed, on the transfers the export left
            raise


@pytest.mark.parametrize("weight_format", ["vllm", "hf"])
@pytest.mark.parametrize(
    "kind, blocked, reason",
    [
        ("layers.0.", [1], "stage 0, layer 0: rank 0's caller stopped reading"),
        ("layers.2.", [2, 3], "stage 1, layer 2: rank 0's caller stopped reading"),
        ("gather", [3], "stage 1, layer 2: RuntimeError: no memory for a shard"),
        ("last header", [4], "MemoryError: no memory for the header"),
    ],
    ids=[
        "reader of its own stage",
        "reader of another stage",
        "master between two gathers",
        "peer after its last unit",
    ],
)
def test_a_rank_that_leaves_the_export_ends_it_on_every_rank(tmp_path, kind, blocked, reason, weight_format):
    """``blocked`` ranks may sit in a CPU collective or transfer, which only the group's timeout ends."""
    results = _run(_interrupted, tmp_path, 6, kind, weight_format, entry=_interrupted_entry)
    for rank in range(6):
        error, seconds = results[rank]
        assert seconds < (2 * _GROUP_TIMEOUT if rank in blocked else _GROUP_TIMEOUT / 2), rank
        if rank == 0:
            assert (reason if kind in ("gather", "last header") else "the sampler is gone") in (error or "no error")
        elif weight_format == "hf":
            assert error is None, rank  # a checkpoint's peers return, to reach the writer's status barrier
        elif rank not in blocked and kind not in ("layers.2.", "last header"):
            assert reason in error, rank
        elif rank not in blocked:  # tensors this small need no receiver: a rank may be through before rank 0 stops
            assert error is None or reason in error, rank
    if kind == "gather" and weight_format == "vllm":
        assert reason in results[2][0]


def test_a_wait_for_a_gpu_transfer_ends_on_a_failure_and_on_the_timeout(monkeypatch):
    from arctic_platform.model.implementations.moe import stage_export
    from arctic_platform.model.weight_export import CollectiveWeightExportError
    from arctic_platform.model.weight_export import wait_for_export_collective

    store = dist.HashStore()
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_store", lambda: store)
    monkeypatch.setattr(stage_export, "_FAILURE_CHECK_SECONDS", 0.01)
    synchronized, finished = [], []
    stream = SimpleNamespace(query=lambda: bool(finished), synchronize=lambda: synchronized.append(True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    tensor = SimpleNamespace(is_cuda=True, device="cuda:0")

    wait_for_export_collective(tensor)
    assert synchronized == [True]  # not a staged export: as before
    failures = stage_export._Failures(1)
    monkeypatch.setattr(stage_export, "_running", failures)
    store.set_timeout(timedelta(seconds=0.05))
    with pytest.raises(CollectiveWeightExportError, match="no answer within"):
        wait_for_export_collective(tensor)
    with monkeypatch.context() as patch:
        clock = itertools.count()  # every look at the clock is past the timeout
        patch.setattr(
            stage_export, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _seconds: None)
        )
        answers = iter([False, True])  # the answer comes in as the time runs out, and is not asked for again
        failures.wait(lambda: next(answers), poll_seconds=0.1)
    failures.publish("the first failure")
    failures.publish("a later failure")
    with pytest.raises(CollectiveWeightExportError, match="the first failure"):
        wait_for_export_collective(tensor)
    finished.append(True)
    wait_for_export_collective(tensor)
    assert synchronized == [True]


@pytest.mark.parametrize("own", ["no answer in time", "no memory"])
@pytest.mark.parametrize("peer_first", [True, False])
def test_a_rank_that_fails_later_reports_the_first_failure(monkeypatch, own, peer_first):
    from arctic_platform.model.implementations.moe import stage_export
    from arctic_platform.model.weight_export import CollectiveWeightExportError

    store = dist.HashStore()
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_store", lambda: store)
    monkeypatch.setattr(stage_export, "_agree_on_units", lambda *_args: [])

    def finish(failures):
        if peer_first:
            failures.publish("a peer's failure")
        raise CollectiveWeightExportError(own) if own == "no answer in time" else MemoryError(own)

    monkeypatch.setattr(stage_export._Failures, "finish", finish)
    with pytest.raises(CollectiveWeightExportError, match="a peer's failure" if peer_first else own):
        list(stage_export.iter_staged_export(None, None, {}, None))


def _dense_shards(rank, stages, cuts, sp):
    import deepspeed.utils.groups as ds_groups

    from arctic_platform.model.implementations.moe.dense_shard import install_dense_shards

    whole = _whole_model()
    layout = stages.layout = _layout(rank, cuts, sp)
    streams = []
    for sharded in (False, True):
        model = _register(_stage_model(whole, layout, rank % _EP))
        if sharded:
            stages.layout = None  # the groups of the shards are not under test
            ds_groups._EXPERT_PARALLEL_GROUP.clear()  # registered again, with their ranks
            layers = [layer.mlp for layer in model.model.language_model.layers]
            assert install_dense_shards(model, layers, group_size=_EP)
            stages.layout = layout
        streams.append(list(_stream(model, "vllm")))
    if rank == 0:
        _assert_same(streams[1], streams[0])
    return len(streams[1])


def test_staged_export_reads_node_shards_of_dense_weights(tmp_path):
    assert _run(_dense_shards, tmp_path, 4, (4, 2), 2)[0] > _LAYERS


def test_exports_that_see_one_stage_are_refused_before_any_collective(monkeypatch, tmp_path):
    from arctic_platform.debug.weight_sync import VERIFY_ENV
    from arctic_platform.model import weight_export

    # No process group exists: a collective before the refusal raises something else.
    monkeypatch.setenv(stage_layouts.LAYERS_ENV, "4,2")
    layout = stage_layouts.rank_layout(0, 4, 2, 2, 2, _LAYERS, num_stages=2)
    monkeypatch.setattr(stage_layouts, "current_layout", lambda: layout)
    generic, family = nn.Linear(2, 2), nn.Linear(2, 2)
    contract = weight_export.WeightExportContract(hf=lambda _: list, vllm=lambda _: list)  # yields nothing
    weight_export.register_weight_export(family, contract)

    def export(model, weight_format, is_master, **checkpoint):
        return list(
            weight_export.iter_model_weights(model, weight_format, is_master=is_master, is_zero3=False, **checkpoint)
        )

    for model, verify, reason in ((generic, "0", "Linear has no staged"), (family, "1", VERIFY_ENV)):
        monkeypatch.setenv(VERIFY_ENV, verify)
        for is_master in (True, False):
            for weight_format in ("vllm", "hf"):
                with pytest.raises(weight_export.CollectiveWeightExportError, match=reason):
                    export(model, weight_format, is_master)
        with pytest.raises(weight_export.CollectiveWeightExportError, match=reason):
            export(model, "hf", True, include_skipped=True)
        assert export(model, "hf", False, include_skipped=True) == []  # on to the writer's status barrier
    with pytest.raises(NotImplementedError, match="save_hf_pretrained .* one stage"):
        weight_export.save_hf_pretrained(family, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def _export_loaded(path, world, num_stages, rank, groups, pipeline, ep, case):
    from tests.model import test_glm53_stage_model as loaded

    model = loaded._load(path, groups, ep, case)
    return {
        weight_format: [(name, tensor.clone()) for name, tensor in _stream(model, weight_format)]
        for weight_format in ("vllm", "hf")
    }


def _loaded_rank_main(*args):
    from tests.model import test_glm53_stage_model as loaded

    loaded._run = _export_loaded
    loaded._rank_main(*args)


def test_the_loaders_stages_export_the_loaded_whole_model(monkeypatch, tmp_path):
    """The training loader's cut, expert placement and virtual hosts, from a checkpoint on disk."""
    from tests.model import test_glm53_stage_model as loaded

    case = loaded._CASES["ep4"]
    (tmp_path / "checkpoint").mkdir()
    loaded._write_checkpoint(tmp_path / "checkpoint", case.checkpoint_layers)
    monkeypatch.setattr(loaded, "_rank_main", _loaded_rank_main)
    whole = loaded._spawn(tmp_path, "whole", case.sp, 1, case)
    staged = loaded._spawn(tmp_path, "staged", 2 * case.sp, 2, case)
    for weight_format, expected in whole[0].items():
        assert len(expected) > case.layers
        _assert_same(staged[0][weight_format], expected)
        assert all(run[weight_format] == [] for run in [*whole[1:], *staged[1:]])
