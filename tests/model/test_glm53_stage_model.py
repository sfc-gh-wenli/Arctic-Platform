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
"""GLM-5.3-Flash cut into stages against the whole model, from a checkpoint on disk through the training loader.

16 gloo ranks (most cases: 2 pipelines x 2 stages x SP 4, EP 2, nodes of 4 ranks) run a tiny model under ZeRO-2 and
the stage schedule. A step is two requests. The whole model runs each pipeline's packs on ranks of its own, which
groups the experts as a stage does. CPU stand-ins replace the kernels that need a GPU (KDA, the causal convolution,
the expert exchange); both runs use the same ones.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sys
import time
import types
from dataclasses import dataclass
from dataclasses import replace
from datetime import timedelta
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from arctic_platform.model.implementations.moe.expert_placement import virtual_host_slots
from arctic_platform.model.parallel import stages
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

pytest.importorskip("transformers.models.glm5_next")
pytestmark = pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")

_LAYERS, _EP = 8, 2
_PER_STAGE = [5, 3]
_TOKENS = 32  # per rank
_REQUESTS = (2, 1)  # packs in each request of the step
_PACKS = sum(_REQUESTS)
_CLIP, _LR = 1.0, 0.1


@dataclass(frozen=True)
class _Case:
    owners: int  # the whole model's expert-parallel degree, which the stages reproduce
    per_stage: tuple[int, ...] = (5, 3)
    checkpoint_layers: int = 8  # more than the stages hold: a debug option truncates the model
    accumulate: bool = False  # gradients are exchanged once per request, by a drain() the caller issues
    fp32: bool = False  # expert weight gradients leave their backward in FP32; the whole model accumulates as well
    pipelines: int = 2
    sp: int = 4  # also the ranks of a node

    @property
    def layers(self) -> int:
        return sum(self.per_stage)


_CASES = {
    "ep2": _Case(owners=2),
    "ep4": _Case(owners=4),
    "truncated-accumulated": _Case(owners=2, per_stage=(6, 6), checkpoint_layers=14, accumulate=True),
    "ep4-fp32": _Case(owners=4, accumulate=True, fp32=True),
    "ep8-fp32": _Case(owners=8, accumulate=True, fp32=True, pipelines=1, sp=8),
    # The first stage holds the two dense layers only.
    "four-stages": _Case(owners=4, per_stage=(2, 1, 4, 1), accumulate=True, fp32=True, pipelines=1),
}
_EXPERTS, _TOPK = 8, 2
_PREFIX = "model.language_model."
# One layer of each stage. The layers left out stay in logical order.
_PLACED = {"3": [5, 0, 7, 2, 1, 6, 3, 4], "6": [2, 4, 6, 0, 7, 5, 3, 1]}


def _config(layers: int = _LAYERS, **text_overrides):
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

    text = dict(
        vocab_size=64,
        pad_token_id=0,
        eos_token_id=1,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=_TOPK,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_rope_head_dim=0,
        qk_nope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=16,
        index_kpool=4,
        linear_num_heads=8,
        linear_head_dim=8,
        hc_mult=2,
        layer_types=["linear_attention", "indexed_attention"] * (layers // 2),
        mlp_layer_types=["dense", "dense"] + ["sparse"] * (layers - 2),
    )
    vision = dict(
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=32,
        projection_intermediate_size=16,
        image_size=14,
        patch_size=14,
    )
    tokens = ("image", "video", "image_start", "image_end", "video_start", "video_end")
    config = Glm5NextConfig(
        text_config=text | text_overrides,
        vision_config=vision,
        **{f"{name}_token_id": 2 + i for i, name in enumerate(tokens)},
    )
    config.use_grouped_mm = False
    return config


def _whole_model(config, dtype=torch.bfloat16, device="meta"):
    from arctic_platform.model.implementations.glm53.modeling_glm5_next import Glm5NextForConditionalGenerationPrimeRL

    with torch.device(device):
        return Glm5NextForConditionalGenerationPrimeRL.from_config(config, dtype=dtype)


def _layout(stage: int, per_stage=_PER_STAGE):
    return stages.rank_layout(
        stage, len(per_stage), 1, 1, 1, sum(per_stage), num_stages=len(per_stage), layers_per_stage=per_stage
    )


def _write_checkpoint(path, layers: int) -> None:
    from safetensors.torch import save_file

    config = _config(layers)
    config.save_pretrained(path)
    torch.manual_seed(0)
    model = _whole_model(config, device="cpu")
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim > 1:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.2)
    state = model.convert_to_hf(dict(model.state_dict()))
    save_file({name: value.contiguous().clone() for name, value in state.items()}, path / "model.safetensors")


# --- without processes: what a stage holds, and what is refused ---


@pytest.mark.parametrize("per_stage", ([5, 3], [2, 1, 4, 1]))
def test_stages_partition_the_parameters_under_their_global_names(monkeypatch, per_stage):
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage

    monkeypatch.setenv(stages.LAYERS_ENV, ",".join(map(str, per_stage)))
    whole = _whole_model(_config())
    shapes = {name: (value.shape, value.dtype) for name, value in whole.state_dict().items()}
    seen: dict = {}
    for stage in range(len(per_stage)):
        model, layout = _whole_model(_config()), _layout(stage, per_stage)
        keep_stage(model, layout)
        mine = {name: (value.shape, value.dtype) for name, value in model.state_dict().items()}
        assert not seen.keys() & mine.keys()
        seen |= mine
        layers = model.model.language_model.layers
        assert [int(name) for name, _ in layers.named_children()] == list(layout.layers)
        for number, layer in zip(layout.layers, layers, strict=True):
            original = whole.model.language_model.layers[number]
            for field in ("_replay_layer_idx", "_replay_layers", "_replay_layers_with_pools", "_indexer_pool_rows"):
                assert getattr(layer, field) == getattr(original, field)
            assert layer.self_attn.layer_idx == number
        assert ("lm_head.weight" in mine) == (f"{_PREFIX}norm.weight" in mine) == layout.is_last
        assert (f"{_PREFIX}embed_tokens.weight" in mine) == layout.is_first
        assert any(".visual." in name for name in mine) == layout.is_first
    assert seen == shapes


def test_checkpointing_and_placement_name_layers_globally(monkeypatch):
    from arctic_platform.model.config import ActivationCheckpointConfig
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage
    from arctic_platform.model.implementations.moe.expert_placement import _moe_layers
    from arctic_platform.model.implementations.qwen35.model_builder import apply_ac

    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")
    for stage, wrapped in ((0, [0, 3]), (1, [6])):
        model, layout = _whole_model(_config()), _layout(stage)
        monkeypatch.setattr(stages, "_LAYOUT", layout)
        keep_stage(model, layout)
        apply_ac(model, ActivationCheckpointConfig(layers=[0, 3, 6]))
        layers = dict(model.model.language_model.layers.named_children())
        assert list(layers) == [str(number) for number in layout.layers]
        assert [int(name) for name, layer in layers.items() if type(layer).__name__ == "CheckpointWrapper"] == wrapped
        assert [number for number, _ in _moe_layers(model)] == [number for number in layout.layers if number >= 2]


def test_cuts_the_model_cannot_take_are_refused(monkeypatch):
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage

    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")
    tied = _config()
    tied.tie_word_embeddings = True
    for stage in range(2):
        with pytest.raises(ValueError, match="separate embedding and LM head"):
            keep_stage(types.SimpleNamespace(config=tied), _layout(stage))
        # Layer 5 (sparse) takes the selection of layer 4, on the other side of the cut.
        types_ = ["linear_attention"] * 4 + ["indexed_attention"] * 4
        shared = _config(layer_types=types_, indexer_types=["full"] * 5 + ["shared"] + ["full"] * 2)
        with pytest.raises(ValueError, match="cannot start at layer 5"):
            keep_stage(_whole_model(shared), _layout(stage))
    with pytest.raises(NotImplementedError, match="BF16 model only"):
        keep_stage(_whole_model(_config(), dtype=torch.float32), _layout(0))
    with pytest.raises(ValueError, match="laid out with 9 layers"):
        monkeypatch.setenv(stages.LAYERS_ENV, "5,4")
        keep_stage(_whole_model(_config()), _layout(0, [5, 4]))
    monkeypatch.delenv(stages.LAYERS_ENV)
    with pytest.raises(ValueError, match="stage 0 was laid out with"):  # the switch changed since
        keep_stage(_whole_model(_config()), _layout(0))
    for stage in range(3):  # 2, 3 and 3 layers, of which stage 0 would find its own in a model cut down to 6
        with pytest.raises(ValueError, match="laid out with 8 layers, but the model has 6"):
            keep_stage(_whole_model(_config(6)), _layout(stage, [2, 3, 3]))


def test_the_cut_is_checked_against_the_truncated_model(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm
    from arctic_platform.model.loaders.flash_moe import _FlashLoadOptions

    _config().save_pretrained(tmp_path)
    options = _FlashLoadOptions(debug={"num_layers": 4})
    config = glm._build_model_config(str(tmp_path), _EP, 1, "bfloat16", "sparse_mla", options)

    def build():
        return glm._get_model(config, torch.device("meta"), torch.bfloat16)

    monkeypatch.setenv(stages.LAYERS_ENV, "3,1")
    for stage in range(2):
        model, layout = build(), _layout(stage, [3, 1])
        glm._adapter().keep_stage(model, layout)
        kept = [int(name) for name, _ in model.model.language_model.layers.named_children()]
        assert kept == list(layout.layers) == [[0, 1, 2], [3]][stage]
    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")  # the cut of the untruncated model
    with pytest.raises(ValueError, match="laid out with 8 layers, but the model has 4"):
        glm._adapter().keep_stage(build(), _layout(0))


def test_a_stage_without_moe_layers_and_a_placement_of_other_stages(monkeypatch):
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage
    from arctic_platform.model.implementations.moe import expert_placement

    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setenv(stages.LAYERS_ENV, "2,6")
    layout = _layout(0, [2, 6])
    monkeypatch.setattr(stages, "_LAYOUT", layout)
    monkeypatch.setattr(expert_placement, "_virtual_hosts", 4)
    model = _whole_model(_config())
    keep_stage(model, layout)
    row = list(range(_EXPERTS))
    another = None  # what rank 1 reports, when it is not what this rank does

    def gather(output, mine):
        output[:] = [mine, another or mine]

    monkeypatch.setattr(expert_placement.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(expert_placement.dist, "all_gather_object", gather)

    def place(layers, **spec):
        monkeypatch.setattr(expert_placement, "_configured", layers and {"layers": layers} | spec)
        return expert_placement.apply_expert_placement(model, ep_size=_EP)

    assert place(None) == place({"3": row, "7": row}) == 0
    for layer in (1, 8):  # a dense layer of this stage, and a layer the model does not have
        with pytest.raises(ValueError, match=rf"places layers \[{layer}\]"):
            place({str(layer): row, "3": row})
    # What only another stage would notice when it places its own layers.
    with pytest.raises(ValueError, match="row of layer 5 is not a permutation"):
        place({"5": [0, 0, *range(2, _EXPERTS)]})
    with pytest.raises(ValueError, match="fitted for EP 4, the job runs EP 8"):
        place({"5": row}, ep_size=4)
    another = ("", "FileNotFoundError: gone")
    with pytest.raises(ValueError, match="1 ranks refuse the expert placement; rank 1: FileNotFoundError"):
        place({"5": row})
    another = ("another digest", "")
    with pytest.raises(ValueError, match=r"differs between rank 0 and ranks \[1\]"):
        place({"5": row})


def test_the_placement_digest_covers_every_layer(monkeypatch):
    from arctic_platform.model.implementations.moe import expert_placement

    digests = []

    def gather(output, mine):
        digests.append(mine)
        output[:] = [mine]

    monkeypatch.setattr(expert_placement.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(expert_placement.dist, "all_gather_object", gather)
    row = list(range(_EXPERTS))
    swapped = [1, 0, *row[2:]]
    files: list[dict] = [{"layers": layers} for layers in ({}, {"3": row}, {"3": swapped}, {"4": swapped})]
    files.append(files[3] | {"gpus_per_node": 4})  # which adds a gather
    for virtual_hosts in (1, 2):
        digests.clear()
        for file in files:
            expert_placement._agree_on_placement(file, {3: _EXPERTS, 4: _EXPERTS}, _EP, virtual_hosts)
        assert all(error == "" for _, error in digests)
        # A layer in logical order is exchanged when the file lists it, and with virtual hosts also when it does not.
        assert (digests[0] == digests[1]) == (virtual_hosts > 1)
        assert len({digest for digest, _ in digests}) == (4 if virtual_hosts > 1 else 5)


def test_a_stage_places_what_the_ranks_agreed_on(monkeypatch, tmp_path):
    """The file changes right after the ranks compared it, as on a shared file system."""
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage
    from arctic_platform.model.implementations.moe import expert_placement
    from arctic_platform.model.implementations.moe.distributed import expert_parallel

    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")
    monkeypatch.setattr(stages, "_LAYOUT", _layout(1))
    model = _whole_model(_config())
    keep_stage(model, _layout(1))
    file = tmp_path / "placement.json"
    file.write_text(json.dumps({"layers": _PLACED, "gpus_per_node": 4}))

    def gather(output, mine):
        output[:] = [mine]
        file.write_text(json.dumps({"layers": {"5": _PLACED["3"]}}))

    moved, checked = [], []
    monkeypatch.setattr(expert_placement, "_configured", str(file))
    monkeypatch.setattr(expert_placement, "_permute_rows", lambda _t, slots, _group: moved.append(slots.tolist()))
    monkeypatch.setattr(expert_placement, "_check_nodes", lambda spec, *_: checked.append(spec["gpus_per_node"]))
    monkeypatch.setattr(expert_parallel, "get_ep_group", lambda _experts: "one rank")
    monkeypatch.setattr(expert_placement.dist, "get_world_size", lambda *_: 1)
    monkeypatch.setattr(expert_placement.dist, "all_gather_object", gather)
    assert expert_placement.apply_expert_placement(model, ep_size=1) == 1
    assert moved == [_PLACED["6"]] * 3  # w1, w2 and w3 of the one layer that this stage holds and the file listed
    assert checked == [4]


def test_a_backend_without_virtual_hosts_is_refused_before_the_weights_are_read(monkeypatch):
    from arctic_platform.model.implementations.moe import deepspeed_integration as integration

    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setenv(stages.VIRTUAL_OWNERS_ENV, "4")
    monkeypatch.setattr(stages, "_LAYOUT", _layout(0))
    adapter = mock.MagicMock(dtype_map={"bfloat16": torch.bfloat16})
    config = types.SimpleNamespace(optimization_dtype="bfloat16", ep=_EP, ep_comm_backend="deepep")
    with pytest.raises(NotImplementedError, match="ep_comm_backend='uccl' only; got 'deepep'"):
        integration.setup_model_local_no_train(adapter, config, None, None)
    adapter.keep_stage.assert_not_called()
    adapter.load_dcp_from_hf.assert_not_called()


def _stage_on_cpu(stage: int):
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage
    from arctic_platform.model.implementations.moe.layers.lm_head import inject_prime_lm_head

    model = _whole_model(_config())
    keep_stage(model, _layout(stage))
    inject_prime_lm_head(model, chunk_size=16)
    return model.to_empty(device="cpu")


def test_inputs_a_stage_cannot_take_are_refused(monkeypatch):
    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")
    monkeypatch.setattr(stages, "_LAYOUT", _layout(0))
    ids = torch.zeros(1, 8, dtype=torch.long)
    streams = torch.zeros(1, 8, 2, 32, dtype=torch.bfloat16)
    first, last = _stage_on_cpu(0), _stage_on_cpu(1)
    with pytest.raises(ValueError, match="takes no stage_input"):
        first(input_ids=ids, stage_input=streams)
    with pytest.raises(ValueError, match="needs the previous stage's output"):
        last(input_ids=ids)
    with pytest.raises(ValueError, match="input_ids or position_ids beside stage_input"):
        last(stage_input=streams)
    with pytest.raises(TypeError, match="must be torch.bfloat16"):
        last(input_ids=ids, stage_input=streams.float())
    with pytest.raises(ValueError, match="must be .1, tokens"):
        last(input_ids=ids, stage_input=streams[:, :, 0])
    with pytest.raises(ValueError, match="8 tokens, input_ids 4"):
        last(input_ids=ids[:, :4], stage_input=streams)
    for model, given in ((first, {}), (last, {"stage_input": streams})):
        with pytest.raises(NotImplementedError, match="vision input"):
            model(input_ids=ids, pixel_values=torch.zeros(1), **given)
        with pytest.raises(NotImplementedError, match="router balance loss"):
            model(input_ids=ids, moe_balance_rows=(torch.zeros(1), 1), **given)
        with pytest.raises(ValueError, match="use_cache"):
            model(input_ids=ids, use_cache=True, **given)


def test_options_and_families_without_stages_are_refused(monkeypatch):
    from arctic_platform.model import factory
    from arctic_platform.model.config import ModelSpec
    from arctic_platform.model.config import ParallelismConfig
    from arctic_platform.model.config import Patches
    from arctic_platform.model.implementations.debug import token_combine
    from arctic_platform.model.implementations.moe.distributed import token_permute
    from arctic_platform.model.implementations.moe.token_combine import sum_rows_by_token
    from arctic_platform.model.implementations.vllm_aligned.glm5_next import apply_vllm_aligned_glm5_next
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders import flash_moe

    monkeypatch.setenv(stages.STAGES_ENV, "2")

    def spec(options=None, **fields):
        fields = {"parallelism": ParallelismConfig(expert_parallel=8)} | fields
        return ModelSpec(model_path_or_name="x", loader_options=options or {}, **fields)

    for option in ("vllm_aligned", "moe_use_sonicmoe", "expert_replicas", "ultraep_spares"):
        with pytest.raises(NotImplementedError, match=option):
            value = 1 if option in ("expert_replicas", "ultraep_spares") else True
            flash_moe.load_glm5_next(LoaderContext(spec=types.SimpleNamespace(loader_options={option: value})))
    # Its fold leaves the weights of an expert group's rank without rows outside the graph.
    deterministic = types.SimpleNamespace(loader_options={"debug": {"full_determinism": True}})
    with pytest.raises(NotImplementedError, match="full_determinism"):
        flash_moe.load_glm5_next(LoaderContext(spec=deterministic))
    # Nor may a staged load inherit that fold from an earlier load in the process.
    token_combine.bind_row_sum(functools.partial(token_combine.fixed_order_sum_rows_by_token, top_k=2))
    monkeypatch.setattr(flash_moe, "_load", mock.Mock(side_effect=InterruptedError))
    with pytest.raises(InterruptedError):
        flash_moe.load_glm5_next(LoaderContext(spec=types.SimpleNamespace(loader_options={})))
    assert token_permute.sum_rows_by_token is sum_rows_by_token
    family = mock.PropertyMock(return_value="glm5_next")
    monkeypatch.setattr(LoaderContext, "hf_model_family", family)
    with pytest.raises(NotImplementedError, match="vLLM-aligned forward"):
        apply_vllm_aligned_glm5_next(None, token_chunk_size=1)
    with pytest.raises(NotImplementedError, match="LoRA"):
        factory.build_model(spec(patches=Patches(peft={"peft_type": "LORA"})))
    with pytest.raises(NotImplementedError, match="GLM-5.3-Flash only"):
        factory.build_model(spec(parallelism=ParallelismConfig()))
    family.return_value = "qwen4_exp"
    with pytest.raises(NotImplementedError, match="GLM-5.3-Flash only"):
        factory.build_model(spec())


# --- 16 ranks against the whole model ---


def _stand_ins():
    """CPU versions of the GPU kernels. Returns the modules to install."""
    from arctic_platform.model.implementations.qwen35 import model_builder
    from tests.model import test_glm53_kda_state_chain as chain
    from tests.model import test_virtual_hosts as exchange

    exchange._cpu_ucclep().Buffer.set_num_sms = lambda _num: None
    exchange._row_neutral_cpu_matmul()
    model_builder._move_buffers_to_cuda = lambda _model, _config: None

    kda = types.ModuleType("fla.ops.kda")
    fla, ops, conv = types.ModuleType("fla"), types.ModuleType("fla.ops"), types.ModuleType("causal_conv1d")
    kda.chunk_kda, fla.ops, ops.kda, conv.causal_conv1d_fn = chain._chunk_kda, ops, kda, chain._causal_conv1d_fn

    def all_to_all(outputs, inputs, group=None, async_op=False):  # gloo has no list form
        rows = torch.empty((len(inputs), *inputs[0].shape), dtype=inputs[0].dtype)
        ones = [1] * len(inputs)
        dist.all_to_all_single(rows, torch.stack([x.contiguous() for x in inputs]), ones, ones, group=group)
        for output, row in zip(outputs, rows):
            output.copy_(row)

    dist.all_to_all = all_to_all
    return {"fla": fla, "fla.ops": ops, "fla.ops.kda": kda, "causal_conv1d": conv}


def _load(path: str, groups, ep: int, case: _Case):
    """The training loader, on the CPU."""
    from torch.distributed.device_mesh import DeviceMesh

    from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm
    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen
    from arctic_platform.model.loaders.flash_moe import _FlashLoadOptions
    from arctic_platform.model.parallel.groups import expert_parallel_group

    class CpuMesh:
        @staticmethod
        def from_group(group, device_type, mesh_dim_names):
            return DeviceMesh.from_group(group=group, device_type="cpu", mesh_dim_names=mesh_dim_names)

    def model_config(*args):
        return replace(glm._build_model_config(*args), fsdp_cpu_offload=True)

    options = _FlashLoadOptions(
        ac_config={},
        ep_comm_backend="uccl",
        moe_use_grouped_mm=True,
        fused_cross_entropy=False,
        expert_placement={"layers": _PLACED, "ep_size": case.owners},
        debug={"num_layers": case.layers} if case.layers != case.checkpoint_layers else None,
        fused_lm_head_token_chunk_size=16,
    )
    return qwen._load_moe_model(
        replace(glm._adapter(), build_model_config=model_config),
        glm.load_glm5_next_model_for_deepspeed,
        model_name=path,
        optimization_dtype="bfloat16",
        attn_implementation="sparse_mla",
        ep_size=ep,
        sp_size=case.sp,
        sp_group=groups.sp_group,
        ep_group=expert_parallel_group(ep),
        options=options,
        device_mesh_type=CpuMesh,
    )


def _replayed_experts(layer: int) -> list[int]:
    """The experts that take every token of ``layer`` in pack 1: another pair in neighbouring layers, and in some
    layer two experts of one rank, so that the other ranks of its expert group get no rows from any virtual host."""
    return [layer % _EXPERTS, (layer + (1, 2, 4)[layer % 3]) % _EXPERTS]


def _pack(index: int, pipeline: int, sp_rank: int, case: _Case) -> tuple[dict, torch.Tensor]:
    """The rank's slice of one pack, and the gradient of its log-probabilities."""
    length = case.sp * _TOKENS
    generator = torch.Generator().manual_seed(100 * index + pipeline)
    ids = torch.randint(8, 64, (1, length), generator=generator)
    first_row = length // 2 + 7
    positions = torch.cat([torch.arange(first_row), torch.arange(length - first_row)])[None]
    cotangent = torch.randn((1, length), generator=generator)
    mine = slice(sp_rank * _TOKENS, (sp_rank + 1) * _TOKENS)
    kwargs = dict(input_ids=ids[:, mine], position_ids=positions[:, mine], labels=ids.roll(-1, 1)[:, mine])
    if index == 1:
        routes = torch.tensor([_replayed_experts(layer) for layer in range(case.layers)])
        kwargs["routed_experts"] = routes.expand(1, _TOKENS, case.layers, _TOPK).contiguous()
    return kwargs, cotangent[:, mine]


def _experts_of(moe, rank: int, ep: int) -> list[int]:
    """The logical numbers of the experts whose rows ``rank`` of the expert group stores, in order."""
    order = list(range(_EXPERTS)) if moe.slot_expert is None else moe.slot_expert.tolist()
    return order[rank * _EXPERTS // ep : (rank + 1) * _EXPERTS // ep]


class _TermsOfExpertGradients:
    """What bounds the rounding of the FP32 expert weight gradients: per weight element the sum of ``|g * x|`` over the
    rows, and per expert the number of rows. Empty with the FP32 gradients off."""

    def __init__(self, params: dict):
        from arctic_platform.model.implementations.moe import expert_grad_fp32

        self.magnitude: dict = {}
        self.rows: dict = {}
        names = {id(param): name for name, param in params.items()}
        add = expert_grad_fp32.Fp32GradSink.add

        def recording(sink, grad_out, inputs, *rest):
            assert (grad_out.dtype, inputs.dtype) == (torch.bfloat16, torch.bfloat16)  # so FP32 holds g * x exactly
            name, start = names[id(sink.param)], 0
            magnitude = self.magnitude.setdefault(name, torch.zeros(sink.param.shape, dtype=torch.float64))
            rows = self.rows.setdefault(name, torch.zeros(sink.param.shape[0], dtype=torch.float64))
            for expert, count in enumerate(sink.counts, sink.first_expert):
                span = slice(start, start + count)
                magnitude[expert] += grad_out[span].double().abs().t() @ inputs[span].double().abs()
                rows[expert] += count
                start += count
            return add(sink, grad_out, inputs, *rest)

        expert_grad_fp32.Fp32GradSink.add = recording


class _ReplaceGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, replacement):
        ctx.replacement = replacement
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad):
        return ctx.replacement(grad), None


_SMALL = 2.0**-8  # 1 + 2^-8 is 1 in BF16


def _step_with_cancelling_rows(step, model, layout, case: _Case) -> list[torch.Tensor]:
    """A step in which one expert per virtual host, in the stage's last MoE layer, gets chosen rows and gradients.

    Its first two rows are the unit vector 0, so ``w1[expert, i, 0]`` gets the sum of those rows' gradients at output
    ``i``. Output 0: one copy gets 1 and 2^-8 in the same call, another copy gets -1 in the other request. Output 1: the
    same three terms in three calls. Everything between those rows and the optimizer's partition is the staged
    backward. Returns ``[output 0, output 1]`` of the reduced gradient per expert, on the ranks that hold one.
    """
    from arctic_platform.model.implementations.moe.expert_grad_fp32 import EXPERT_SLICE_ATTR
    from arctic_platform.model.implementations.moe.layers import moe as moe_layers
    from arctic_platform.model.loader import canonical_parameter_name

    held = [(name, param) for name, param in model.named_parameters() if name.endswith(".mlp.experts.w1")]
    weight = held[-1][1] if held and layout.sp_rank % _EP == 0 else None
    copy, copies = layout.pipeline * (case.sp // _EP) + layout.sp_rank // _EP, case.pipelines * case.sp // _EP
    rows = {(0, 0): [(0, 0, 1.0), (1, 0, _SMALL), (0, 1, 1.0)], (1, 2): [(0, 0, -1.0), (0, 1, -1.0)]}
    rows.setdefault((copies - 1, 0), []).append((1, 1, _SMALL))
    calls: dict[int, int] = {}  # backwards so far, by first expert: the packs in order
    run, swiglu = moe_layers._run_experts_grouped_mm_impl, moe_layers._apply_swiglu
    span = None

    def run_with_chosen_rows(w1, w2, w3, x, counts, *args):
        nonlocal span
        param, first = getattr(w1, EXPERT_SLICE_ATTR, (w1, 0))
        if weight is None or param is not weight or not torch.is_grad_enabled():
            return run(w1, w2, w3, x, counts, *args)
        count = int(counts[0])
        chosen = (torch.arange(x.shape[0]) < min(count, 2))[:, None]
        x = torch.where(chosen, torch.nn.functional.one_hot(torch.tensor(0), x.shape[1]).to(x), x)
        span = first, count
        try:
            return run(w1, w2, w3, x, counts, *args)
        finally:
            span = None

    def swiglu_with_chosen_gradient(gate, up, limit):
        if span is not None:
            first, count = span

            def replacement(grad):
                pack = calls[first] = calls.get(first, -1) + 1
                grad = grad.clone()
                grad[:count] = 0
                for row, output, value in rows.get((copy, pack), []):
                    assert row < count
                    grad[row, output] = value
                return grad

            gate = _ReplaceGradient.apply(gate, replacement)
        return swiglu(gate, up, limit)

    with (
        mock.patch.object(moe_layers, "_run_experts_grouped_mm_impl", run_with_chosen_rows),
        mock.patch.object(moe_layers, "_apply_swiglu", swiglu_with_chosen_gradient),
    ):
        reduced = step()["reduced"]
    if weight is None:
        return []
    assert len(calls) == case.owners // _EP and set(calls.values()) == {_PACKS - 1}
    return [reduced[canonical_parameter_name(held[-1][0])][first, :2, 0].clone() for first in sorted(calls)]


def _export(model) -> dict[str, list]:
    """``{format: [(name, tensor)]}`` as rank 0 writes them; collective."""
    from arctic_platform.model.weight_export import iter_model_weights

    return {
        weight_format: [
            (name, tensor.clone())
            for name, tensor in iter_model_weights(
                model, weight_format, is_master=dist.get_rank() == 0, is_zero3=False, **options
            )
        ]
        for weight_format, options in (("vllm", {}), ("hf", {"include_skipped": True}))
    }


def _run(path: str, world: int, num_stages: int, rank: int, groups, whole_pipeline: int, ep: int, case: _Case) -> dict:
    from deepspeed.utils import groups as ds_groups
    from deepspeed.utils import safe_get_full_fp32_param
    from deepspeed.utils import safe_get_full_grad

    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.common.stage_schedule import StageCall
    from arctic_platform.common.stage_schedule import run_stage_schedule
    from arctic_platform.model.implementations.moe import expert_placement
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.implementations.moe.logging_utils import get_logger
    from arctic_platform.model.loader import canonical_parameter_name

    layout = stages.current_layout()
    ds_config = build_deepspeed_config(
        TrainingEngineSpec(
            dtype="bfloat16", world_size=world, sequence_parallel=case.sp, fp32_masters=True, gradient_clipping=_CLIP
        )
    )
    ds_config["zero_optimization"] = {"stage": 2}
    ds_config.pop("sequence_parallel_size")  # some DeepSpeed releases take it as their own sequence parallelism
    expert_placement.configure_virtual_hosts(4)  # as an earlier load in this process left it
    lines: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    get_logger().addHandler(handler)
    model = _load(path, groups, ep, case)
    get_logger().removeHandler(handler)
    engine, _, _ = initialize_training_engine(
        model,
        ds_config,
        optimizer=OptimizerSettings(name="torch_adamw", lr=_LR, eps=1.0, weight_decay=0.0),
        ep_size=ep,
        mpu=ds_groups.mpu,
        model_path=path,
        rank=rank,
    )
    params = {canonical_parameter_name(name): param for name, param in model.named_parameters()}
    start = {name: param.detach().clone() for name, param in params.items()}
    outputs: list = []  # (layer, streams) in the order the layers ran forward
    grads: dict = {name: [] for name in params}
    for name, layer in model.model.language_model.layers.named_children():
        # On the checkpoint wrapper: it runs once per pack, its recompute does not pass here.
        layer.register_forward_hook(lambda _m, _a, out, name=name: outputs.append((int(name), out[0].detach())))
    nodes = []  # the parameters do not keep these; a tensor hook on an expert weight is refused with FP32 gradients
    for name, param in params.items():
        nodes.append(param.expand_as(param).grad_fn.next_functions[0][0])
        nodes[-1].register_prehook(lambda grad, name=name: grads[name].append(grad[0].detach().clone()))

    pipeline = whole_pipeline if layout is None else layout.pipeline
    layout = layout or stages.rank_layout(rank, world, case.sp, _EP, case.sp, case.layers, num_stages=1)
    sp_rank = dist.get_rank(groups.sp_group)
    assert sp_rank == layout.sp_rank
    ends = [sum(_REQUESTS[: request + 1]) for request in range(len(_REQUESTS))]
    packs = [_pack(index, pipeline, sp_rank, case) for index in range(_PACKS)]
    logprobs = []

    def loss(output, cotangent):
        logprobs.append(output["logprobs"].detach())
        return (output["logprobs"] * cotangent).sum()

    calls = [
        StageCall(
            index=index,
            key=(pipeline, index),
            tokens=kwargs["input_ids"].shape[1] * layout.sp_size,
            boundary=index + 1 in ends,
            padding=False,
            forward_kwargs=lambda kwargs=kwargs: dict(kwargs),
            loss=(lambda output, cotangent=cotangent: loss(output, cotangent)) if layout.is_last else None,
        )
        for index, (kwargs, cotangent) in enumerate(packs)
    ]
    accumulator = getattr(engine.optimizer, "request_gradient_accumulator", None)
    assert (accumulator is not None) == (case.accumulate and (num_stages > 1 or case.fp32))

    def step(fault=None) -> dict:
        """One optimizer step of ``_REQUESTS``. ``fault`` acts in the first request only."""
        for request, end in enumerate(ends):
            hook = fault() if fault is not None and request == 0 else None
            run_stage_schedule(engine, calls[end - _REQUESTS[request] : end], layout)
            if accumulator is not None and num_stages > 1:
                accumulator.drain()
            if hook is not None:
                hook.remove()
        reduced = {name: safe_get_full_grad(param).clone() for name, param in params.items()}
        engine.step()
        return dict(
            reduced=reduced,
            norm=float(engine.get_global_grad_norm()),
            skipped=engine.skipped_steps,
            after={name: safe_get_full_fp32_param(param).clone() for name, param in params.items()},
        )

    def nonfinite():
        """An infinite gradient on one rank of the last stage."""
        if rank == world - 1:
            name = next(name for name in params if name.endswith("self_attn.o_proj.weight"))
            return params[name].register_hook(lambda grad: torch.full_like(grad, float("inf")))

    terms = _TermsOfExpertGradients(params) if num_stages == 1 else None
    first = step()
    recorded = dict(outputs=list(outputs), grads={name: list(value) for name, value in grads.items()})
    recorded["logprobs"] = list(logprobs)
    exported = _export(model) if case.pipelines == 1 else {}
    later = [step(nonfinite), step()] if num_stages > 1 else []
    cancelled = _step_with_cancelling_rows(step, model, layout, case) if num_stages > 1 else []
    refusals = []
    for method in (engine.save_checkpoint, engine.load_checkpoint, engine.save_16bit_model) if num_stages > 1 else ():
        with pytest.raises(NotImplementedError) as refusal:
            method("unused")
        refusals.append(str(refusal.value))
    return dict(
        at=(pipeline, sp_rank),
        start=start,
        **recorded,
        **first,
        exported=exported,
        later=later,
        cancelled=cancelled,
        magnitude=terms and terms.magnitude,
        rows=terms and terms.rows,
        refusals=refusals,
        held={
            canonical_parameter_name(name): _experts_of(module, dist.get_rank(module.experts._ep_group), ep)
            for name, module in model.named_modules()
            if isinstance(module, MoE)
        },
        arrival=[line for line in lines if line.startswith("stage pipeline: ")],
        warned=sum("rounds its weight gradient to BF16" in line for line in lines),
        virtual_hosts={m.virtual_hosts for m in model.modules() if hasattr(m, "virtual_hosts")},
    )


def _rank_main(
    rank: int, world: int, num_stages: int, port: int, root: str, name: str, pipeline: int, case: _Case
) -> None:
    import deepspeed

    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu
    from arctic_platform.model.parallel.groups import setup_parallel_groups

    torch.set_num_threads(1)
    if num_stages > 1:
        os.environ[stages.STAGES_ENV] = str(num_stages)
        os.environ[stages.LAYERS_ENV] = ",".join(map(str, case.per_stage))
        os.environ[stages.VIRTUAL_OWNERS_ENV] = str(case.owners)
        stages.SUPPORTED_EP_SIZE = _EP
    if case.accumulate and (num_stages > 1 or case.fp32):
        os.environ["ARCTIC_EXPERT_WEIGHT_GRAD_FP32"] = str(int(case.fp32))
        os.environ["ARCTIC_REQUEST_GRADIENT_ACCUMULATE"] = "host"
    os.environ["DSS_RANK_HOST"] = f"node{rank // case.sp}"
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world)
    )
    deepspeed.init_distributed(dist_backend="gloo", timeout=timedelta(minutes=5))
    try:
        ep = _EP if num_stages > 1 else case.owners
        # The checkpoint's layer count, as a caller that does not know of the truncation passes it.
        groups = setup_parallel_groups(
            case.sp, ep, world_size=world, gpus_per_node=case.sp, num_layers=case.checkpoint_layers
        )
        with mock.patch.dict(sys.modules, _stand_ins()), _integer_histc_on_cpu():
            run = _run(f"{root}/checkpoint", world, num_stages, rank, groups, pipeline, ep, case)
        torch.save(run, f"{root}/{name}-{rank}")
    finally:
        dist.destroy_process_group()


def _spawn(root, name: str, world: int, num_stages: int, case: _Case, pipeline: int = 0) -> list[dict]:
    port = reserve_free_port(get_unique_port_number() + 1, span=7, reuse_addr=True)
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        args = (world, num_stages, port, str(root), name, pipeline, case)
        context = torch.multiprocessing.spawn(_rank_main, args=args, nprocs=world, join=False)
        deadline = time.monotonic() + 300
        try:
            while not context.join(timeout=5):
                assert time.monotonic() < deadline, "the ranks did not finish: a collective is waiting for a peer"
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
    return [torch.load(root / f"{name}-{rank}") for rank in range(world)]


@pytest.fixture(scope="module", params=list(_CASES))
def runs(request, tmp_path_factory):
    """``{(pipeline, sp_rank): whole run}``, ``{(pipeline, sp_rank): [run of each stage]}``, ``shard`` and the case.

    The whole model runs at expert-parallel degree 2, the stages' own, or at one that they reproduce with virtual
    hosts. ``shard(name, tensors, sp_rank)`` picks, from the whole model's shards, the experts a stage's rank holds.
    """
    case = _CASES[request.param]
    owners = case.owners
    slots = virtual_host_slots(_EXPERTS, _EP, owners // _EP)

    def shard(name: str, tensors: dict, sp_rank: int) -> torch.Tensor:
        if ".mlp.experts." not in name:
            return tensors[sp_rank]
        if owners == _EP:
            return tensors[sp_rank]  # also right before the reduction over the copies of an expert
        per_rank, first = _EXPERTS // _EP, sp_rank % _EP
        return torch.cat([tensors[rank] for rank in range(owners)])[slots[first * per_rank : (first + 1) * per_rank]]

    root = tmp_path_factory.mktemp("stages")
    (root / "checkpoint").mkdir()
    _write_checkpoint(root / "checkpoint", case.checkpoint_layers)
    whole = {}
    for pipeline in range(case.pipelines):
        whole |= {run["at"]: run for run in _spawn(root, f"whole{pipeline}", case.sp, 1, case, pipeline)}
    staged: dict = {}
    for run in _spawn(root, "staged", case.pipelines * len(case.per_stage) * case.sp, len(case.per_stage), case):
        staged.setdefault(run["at"], []).append(run)
    return whole, staged, shard, case


def _assert_same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Also apart: 0 and -0, which compare equal as numbers."""
    assert actual.dtype == expected.dtype
    integer = {1: torch.int8, 2: torch.int16, 4: torch.int32}[actual.dtype.itemsize]
    torch_assert_equal(actual.contiguous().view(integer), expected.contiguous().view(integer))


def _of_whole(runs, pipeline: int, sp_rank: int, field: str, name: str, *index) -> torch.Tensor:
    whole, _, shard, case = runs

    def get(rank):
        value = whole[pipeline, rank][field][name]
        return value[index[0]] if index else value

    return shard(name, {rank: get(rank) for rank in range(case.sp)}, sp_rank)


def test_stages_load_the_whole_models_weights(runs):
    whole, staged, _, case = runs
    for at, parts in staged.items():
        names = [name for part in parts for name in part["start"]]
        assert sorted(names) == sorted(whole[at]["start"])
        for part in parts:
            for name, value in part["start"].items():
                _assert_same_bits(value, _of_whole(runs, *at, "start", name))


def test_the_loader_sets_the_virtual_hosts_and_reports_what_the_layers_hold(runs):
    whole, staged, _, case = runs
    hosts = case.owners // _EP
    split = case.layers, len(case.per_stage), list(case.per_stage)
    for run in whole.values():
        assert (run["virtual_hosts"], run["arrival"]) == ({1}, [])
    warned = [part["warned"] for parts in staged.values() for part in parts]
    assert sum(warned) == staged[0, 0][0]["warned"] == int(hosts > 1 and not case.fp32)
    for (pipeline, _), parts in staged.items():
        for stage, (part, layers) in enumerate(zip(parts, stages.split_layers(*split), strict=True)):
            held = {hosts} if layers[-1] >= 2 else set()  # layers 0 and 1 are dense
            assert part["virtual_hosts"] == held
            assert part["arrival"] == [
                f"stage pipeline: stage={stage}/{len(parts)} pipeline={pipeline}/{case.pipelines}"
                f" layers={layers[0]}-{layers[-1]} sp={case.sp} ep=2 virtual_hosts={max(held, default=0)}"
            ]


def test_every_layers_output_has_the_whole_models_bits(runs):
    whole, staged, _, case = runs
    layers = sorted({layer for layer, _ in whole[0, 0]["outputs"]})
    assert layers == list(range(len(layers)))
    for at, parts in staged.items():
        for number in layers:
            expected = [streams for layer, streams in whole[at]["outputs"] if layer == number]
            actual = [streams for part in parts for layer, streams in part["outputs"] if layer == number]
            assert len(actual) == _PACKS
            for ours, theirs in zip(actual, expected, strict=True):
                assert ours.dtype == torch.bfloat16
                assert ours.abs().max() > 0
                _assert_same_bits(ours, theirs)
        assert not any(part["logprobs"] for part in parts[:-1])
        for ours, theirs in zip(parts[-1]["logprobs"], whole[at]["logprobs"], strict=True):
            _assert_same_bits(ours, theirs)


def test_every_packs_gradients_have_the_whole_models_bits(runs):
    """An expert at degree 4 has one gradient over the rows of both its copies; those are compared once reduced."""
    whole, staged, _, case = runs
    compared = 0
    for at, parts in staged.items():
        for part in parts:
            for name, grads in part["grads"].items():
                if ".mlp.experts." in name and grads[0].shape != whole[at]["grads"][name][0].shape:
                    continue
                for ours, theirs in zip(grads, whole[at]["grads"][name], strict=True):
                    _assert_same_bits(ours, theirs)
                    compared += 1
    assert compared


def test_every_pack_gives_every_used_parameter_one_gradient(runs):
    """Gradients are matched over packs by position, so none may be skipped, also not an expert's without rows: in
    pack 1 two experts take every token, and some ranks of a stage hold neither, for any virtual host. The vision tower
    and the sparse-attention indexers take no gradient in any pack, with or without stages. The rows also show that a
    stage replays the routes of its layers' global numbers."""
    whole, staged, _, case = runs
    idle = 0
    for at, parts in staged.items():
        for part in [whole[at], *parts]:
            for name, grads in part["grads"].items():
                unused = ".visual." in name or ".self_attn.indexer." in name
                assert len(grads) == (0 if unused else _PACKS), name
                if ".mlp.experts." in name:
                    moe = name.split(".experts.")[0]
                    replayed = _replayed_experts(int(moe.split(".layers.")[1].split(".")[0]))
                    experts = part["held"][moe]
                    assert [bool(row.any()) for row in grads[1]] == [expert in replayed for expert in experts], name
                    idle += part is not whole[at] and not grads[1].any()
    assert idle


_LARGEST_SHARE = 0.05  # of the bound below, which allows 1; a little above what the test model shows


def _share_of_bound(ours, theirs, terms: float | torch.Tensor, size: torch.Tensor) -> float:
    """The largest difference of two FP32 sums of the same ``terms`` numbers in other orders, as a share of its bound.

    A sum of N terms is off by at most (N - 1) u / (1 - (N - 1) u), u = 2^-24, times ``size``, the sum of the terms'
    magnitudes, whatever its order. ``theirs`` may also be the exact mean of such sums over a part of the terms each.
    """
    count = torch.as_tensor(terms, dtype=torch.float64)
    gamma = (count - 1).clamp(min=0) * 2.0**-24
    bound = (2 * gamma / (1 - gamma)).reshape(-1, *[1] * (size.ndim - 1)).expand_as(size) * size
    difference = (ours.double() - theirs).abs()
    assert not difference[bound == 0].any()
    return float((difference / bound.clamp(min=torch.finfo(torch.float64).tiny)).max())


def test_reduced_gradients_are_the_mean_over_pipelines_and_the_norm_covers_the_model(runs):
    whole, staged, _, case = runs
    shards_differ = case.owners != _EP and not case.fp32
    squares = {}
    shares: dict = {"dense": {}, "expert": {}}
    sizes: dict = {}  # of the terms that every pack and rank adds to a gradient

    def terms_of(name, sp_rank):
        """The packs' gradients, which have the whole model's bits: how many, and the sum of their magnitudes."""
        copies = range(sp_rank % _EP, case.sp, _EP) if ".mlp.experts." in name else range(case.sp)
        if (key := (name, copies[0])) not in sizes:
            packs = [grad for p in range(case.pipelines) for r in copies for grad in whole[p, r]["grads"][name]]
            sizes[key] = len(packs), sum(grad.double().abs() for grad in packs)
        return sizes[key]

    for (pipeline, sp_rank), parts in staged.items():
        for part in parts:
            for name, ours in part["reduced"].items():
                theirs = sum(_of_whole(runs, p, sp_rank, "reduced", name).double() for p in range(case.pipelines))
                theirs = theirs / case.pipelines
                # Two copies of an expert round their gradients to BF16 where one owner rounds once.
                expert = ".mlp.experts." in name
                if expert and shards_differ:
                    torch_assert_close(ours.double(), theirs, rtol=0, atol=float(theirs.abs().max()) * 2**-7)
                else:
                    if expert and case.fp32:  # the terms are the products g * x of the expert's rows, exact in FP32
                        count = sum(_of_whole(runs, p, sp_rank, "rows", name) for p in range(case.pipelines))
                        size = sum(_of_whole(runs, p, sp_rank, "magnitude", name) for p in range(case.pipelines))
                    else:
                        count, size = terms_of(name, sp_rank)
                    if not isinstance(size, torch.Tensor):
                        assert not ours.any() and not theirs.any(), name  # no pack gives it a gradient
                    else:
                        share = _share_of_bound(ours, theirs, count, size / case.pipelines)
                        shares["expert" if expert else "dense"][name, pipeline, sp_rank] = share
                squares[name, sp_rank % _EP if ".experts." in name else 0] = float(theirs.square().sum())
    for kind, seen in shares.items():
        if seen:
            print(f"{kind}: the largest difference is {max(seen.values()):.3f} of its bound")
            assert max(seen.values()) <= _LARGEST_SHARE, kind
    assert shares["dense"] and bool(shares["expert"]) != shards_differ
    norms = {run["norm"] for parts in staged.values() for run in parts}
    assert len(norms) == 1
    norm = sum(squares.values()) ** 0.5
    assert norms.pop() == pytest.approx(norm, rel=2**-9 if shards_differ else 1e-5, abs=0)

    # The first AdamW step from those gradients, clipped by that norm: lr * g / (|g| + eps), with eps 1.
    assert norm > 2 * _CLIP
    for (_, sp_rank), parts in staged.items():
        for part in parts:
            assert part["skipped"] == 0
            for name, after in part["after"].items():
                grad = sum(_of_whole(runs, p, sp_rank, "reduced", name).double() for p in range(case.pipelines))
                grad = grad / case.pipelines * _CLIP / norm
                expected = part["start"][name].double() - _LR * grad / (grad.abs() + 1)
                split = ".mlp.experts." in name and shards_differ
                atol = _LR * float(grad.abs().max()) * (2**-7 if split else 3e-5) + 2.0**-23 * float(
                    expected.abs().max()
                )
                torch_assert_close(after.double(), expected, rtol=0, atol=atol)


def test_the_export_after_a_clipped_update_is_the_whole_models(runs):
    """The weights are placed (``_PLACED``), and each rank's experts come from several virtual hosts."""
    whole, staged, _, case = runs
    if case.pipelines > 1:
        pytest.skip("each whole run trains on the packs of one pipeline")
    for weight_format, expected in whole[0, 0]["exported"].items():
        actual = staged[0, 0][0]["exported"][weight_format]
        assert [(name, t.shape, t.dtype) for name, t in actual] == [(name, t.shape, t.dtype) for name, t in expected]
        for (name, ours), (_, theirs) in zip(actual, expected, strict=True):
            if ours.dtype == torch.float32:  # shows the order of the gradients' sums
                torch_assert_close(ours, theirs, rtol=0, atol=2.0**-22 * float(theirs.abs().max()), msg=name)
            else:
                _assert_same_bits(ours, theirs)
    for part in staged[0, 0]:
        for name, value in part["after"].items():
            if ".mlp.experts." in name:
                assert not torch.equal(value, part["start"][name].float()), name


def test_a_non_finite_gradient_of_one_rank_and_one_request_skips_the_step_everywhere(runs):
    _, staged, _, case = runs
    for parts in staged.values():
        for part in parts:
            faulty, clean = part["later"]
            assert (faulty["skipped"], clean["skipped"]) == (1, 1)
            assert faulty["norm"] == float("inf")
            assert 0 < clean["norm"] < float("inf")
            for name, value in faulty["after"].items():
                torch_assert_equal(value, part["after"][name])
            assert any(not torch.equal(value, clean["after"][name]) for name, value in faulty["after"].items())


def test_a_small_gradient_beside_two_that_cancel_reaches_the_partition(runs):
    """1 + 2^-8 in one call of one expert copy and -1 in a call of another leave 2^-8, or nothing when a call's sum is
    rounded to BF16. Terms of different calls add in FP32 either way."""
    _, staged, _, case = runs
    seen = 0
    for parts in staged.values():
        for part in parts:
            for same_call, other_calls in part["cancelled"]:
                assert same_call * case.pipelines == (_SMALL if case.fp32 else 0)
                if case.accumulate:
                    assert other_calls * case.pipelines == _SMALL
                seen += 1
    stages_with_experts = sum(sum(case.per_stage[: stage + 1]) > 2 for stage in range(len(case.per_stage)))
    copies = case.pipelines * case.sp // _EP
    assert seen == copies * stages_with_experts * (case.owners // _EP)


def test_the_engines_own_checkpoints_are_refused(runs):
    _, staged, _, case = runs
    for parts in staged.values():
        for part in parts:
            assert len(part["refusals"]) == 3
