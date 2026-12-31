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
"""One stage of GLM-5.3-Flash: the model of a rank that holds a contiguous range of decoder layers.

``keep_stage`` cuts a whole model down while it is still on the meta device, so the other stages' parameters are never
allocated. What stays keeps its global parameter names: ``model.language_model.layers`` holds the kept layers under
their global numbers, and iterating it yields those layers only. The input embedding and the vision tower (weights
only: vision input is refused) stay on the first stage, the final norm and the LM head on the last.

The hyper-connection streams cross a cut, ``[1, tokens, hc_mult, hidden]`` in BF16. A later stage
takes them as ``stage_input``, and every stage but the last returns ``{"stage_output": streams}``.

Limits: the router statistics' gate drift is taken on global rank 0, so it covers the first stage's layers only. With
virtual hosts and FP32 expert weight gradients, the copies of an expert add the same terms as one owner would, but in
another FP32 order.
"""

from __future__ import annotations

import types

import torch
from torch import nn
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.glm5_next import modeling_glm5_next as hf

from arctic_platform.model.implementations.moe.expert_placement import _moe_layers
from arctic_platform.model.parallel.stages import LAYERS_ENV
from arctic_platform.model.parallel.stages import StageLayout
from arctic_platform.model.parallel.stages import requested_layers_per_stage
from arctic_platform.model.parallel.stages import split_layers

_VISION_INPUTS = ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "mm_encoder_outputs")


def _check_cuts(config, layout: StageLayout) -> None:
    text = config.text_config
    if config.tie_word_embeddings or text.tie_word_embeddings:
        raise ValueError("stages need separate embedding and LM head weights; this model ties them")
    if layout.num_layers != text.num_hidden_layers:  # the same answer on every rank
        raise ValueError(
            f"the stages were laid out with {layout.num_layers} layers, but the model has {text.num_hidden_layers}; "
            f"set {LAYERS_ENV} for a truncated model"
        )
    ranges = split_layers(text.num_hidden_layers, layout.num_stages, requested_layers_per_stage())
    if ranges[layout.stage] != layout.layers:
        raise ValueError(
            f"stage {layout.stage} was laid out with {layout.layers}, but the model's {text.num_hidden_layers} layers "
            f"give it {ranges[layout.stage]}"
        )
    for layers in ranges[1:]:
        first = layers.start
        if text.layer_types[first] == "indexed_attention" and text.indexer_types[first] == "shared":
            raise ValueError(
                f"a stage cannot start at layer {first}: it reuses the sparse-attention selection of layer"
                f" {first - 1}, and only the hidden streams cross a cut"
            )


def keep_stage(model: nn.Module, layout: StageLayout) -> None:
    """Drop every layer and end piece that ``layout`` places on another stage. Call it before anything reads the layer
    list or allocates parameters."""
    _check_cuts(model.config, layout)
    backbone = model.model
    text = backbone.language_model
    text._stage_layout = layout
    text._stage_dtype = text.embed_tokens.weight.dtype
    if text._stage_dtype != torch.bfloat16:
        raise NotImplementedError(f"stages support a BF16 model only; got {text._stage_dtype}")

    # Every rank checks the placement of every layer (apply_expert_placement).
    model._whole_model_moe_layers = {number: block.experts.num_experts for number, block in _moe_layers(model)}
    first_stage = ("model.language_model.embed_tokens.", "model.visual.")
    model._stage_of_end_tensor = {  # for the weight export: every parameter outside the layers
        name: 0 if name.startswith(first_stage) else layout.num_stages - 1
        for name, _ in model.named_parameters()
        if not name.startswith("model.language_model.layers.")
    }
    for number in range(len(text.layers)):
        if number not in layout.layers:
            del text.layers._modules[str(number)]  # ModuleList's own del would renumber the layers after it
    if not layout.is_first:
        text.embed_tokens = None
        backbone.visual = None
    if not layout.is_last:
        text.norm = None
        text.hc_head = None
        model.lm_head = None
    text.forward = types.MethodType(_text_forward, text)
    backbone.forward = types.MethodType(_backbone_forward, backbone)


def _check_streams(text: nn.Module, streams: torch.Tensor, what: str) -> None:
    streams_and_width = (text.config.hc_mult, text.config.hidden_size)
    if streams.ndim != 4 or streams.shape[0] != 1 or tuple(streams.shape[2:]) != streams_and_width:
        raise ValueError(f"{what} must be [1, tokens, {streams_and_width}]; got {tuple(streams.shape)}")
    if streams.dtype != text._stage_dtype:
        raise TypeError(f"{what} must be {text._stage_dtype}; got {streams.dtype}")


def _backbone_forward(self, input_ids=None, inputs_embeds=None, stage_input=None, use_cache=None, **kwargs):
    """``Glm5NextModel.forward`` without vision: this stage's entry streams, then its layers."""
    text = self.language_model
    layout = text._stage_layout
    given = [name for name in _VISION_INPUTS if kwargs.pop(name, None) is not None]
    if given:
        raise NotImplementedError(f"stages do not support vision input; got {given}")
    if use_cache or kwargs.pop("past_key_values", None) is not None:
        raise NotImplementedError("stages do not support a key-value cache")
    if layout.is_first:
        if stage_input is not None:
            raise ValueError("the first stage starts from the tokens; it takes no stage_input")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("the first stage needs exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = text.embed_tokens(input_ids)
        streams = inputs_embeds.unsqueeze(2).expand(-1, -1, text.config.hc_mult, -1).contiguous()
    else:
        if stage_input is None:
            raise ValueError(f"stage {layout.stage} needs the previous stage's output as stage_input")
        streams = stage_input
    _check_streams(text, streams, "the input of a stage")
    if input_ids is not None and input_ids.shape[1] != streams.shape[1]:
        raise ValueError(f"stage_input has {streams.shape[1]} tokens, input_ids {input_ids.shape[1]}")
    return text(inputs_embeds=streams, **kwargs)


def _text_forward(self, inputs_embeds, attention_mask=None, position_ids=None, **kwargs) -> MoeModelOutputWithPast:
    """``Glm5NextTextModel.forward`` over this stage's layers, from streams to streams (or to the final norm)."""
    streams = inputs_embeds
    if position_ids is None:
        position_ids = torch.arange(streams.shape[1], device=streams.device).unsqueeze(0)
    attention_mask = hf.create_recurrent_attention_mask(
        config=self.config, inputs_embeds=streams[:, :, 0], attention_mask=attention_mask, past_key_values=None
    )
    if attention_mask is None:
        attention_mask = torch.ones(streams.shape[:2], device=streams.device)

    topk_indices = None  # no cut separates a layer from the selection it reuses (_check_cuts)
    for layer in self.layers:
        streams, topk_indices = layer(
            streams,
            attention_mask=attention_mask.bool(),
            position_ids=position_ids,
            position_embeddings=None,
            input_ids=None,
            past_key_values=None,
            prev_topk_indices=topk_indices,
            **kwargs,
        )
    if self._stage_layout.is_last:
        return MoeModelOutputWithPast(last_hidden_state=self.norm(self.hc_head(streams)))
    streams = streams.contiguous()
    _check_streams(self, streams, "the output of a stage")
    return MoeModelOutputWithPast(last_hidden_state=streams)
