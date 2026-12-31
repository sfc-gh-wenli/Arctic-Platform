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
"""GLM-5.3 with several packs between their forward and their backward: 4 gloo ranks, sequence- and expert-parallel.

Every layer is checkpointed, so its backward runs its forward again, after other packs' forwards. The packs have equal
shapes and differ in where rows start, padding, routes and replayed sparse selections: a recompute that reads another
pack's state changes values, not shapes. Each pack must give the bits it gives alone.
"""

import sys
import types
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch import nn

from tests.model import test_expert_placement as placement
from tests.model import test_glm53_kda_state_chain as kernels

pytest.importorskip("transformers.models.glm5_next")
pytest.importorskip("deepspeed")

WORLD, SP, EP, LENGTH, HIDDEN, LAYERS, EXPERTS, TOP_K, KPOOL, POOLS = 4, 2, 2, 100, 32, 4, 8, 2, 4, 4
# local length, row lengths over the whole line (the rest is padding), what the call replays
PACKS = {
    "one row": (LENGTH, (200,), None),
    "rows, routes and selections": (LENGTH, (70, 90), "pools"),
    "other rows": (LENGTH, (33, 120, 20), None),  # in flight with the first pack, which also picks its own experts
    "edge row, routes": (LENGTH, (100, 100), "routes"),
    "shorter than a chain slice": (60, (50, 41), "pools"),
}
PADDING = "other rows"  # kept out of the expert counts
ORDER = "F0 F1 F2 B0 F3 B1 F4 B2 B3 B4".split()


def _config():
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig

    text = Glm5NextTextConfig(
        vocab_size=64,
        pad_token_id=0,
        eos_token_id=1,
        hidden_size=HIDDEN,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_rope_head_dim=0,
        qk_nope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=KPOOL * POOLS,
        index_kpool=KPOOL,
        linear_num_heads=4,
        linear_head_dim=8,
        hc_mult=2,
        layer_types=["linear_attention", "indexed_attention"] * (LAYERS // 2),
        mlp_layer_types=["dense"] + ["sparse"] * (LAYERS - 1),
    )
    vision = Glm5NextVisionConfig(
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=HIDDEN,
        projection_intermediate_size=16,
        image_size=14,
        patch_size=14,
    )
    config = Glm5NextConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=2,
        video_token_id=3,
        image_start_token_id=4,
        image_end_token_id=5,
        video_start_token_id=6,
        video_end_token_id=7,
    )
    config.use_cache = config.text_config.use_cache = False
    config.use_grouped_mm = False
    return config


class _Replayed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, _out, combined):
        return combined.clone()

    @staticmethod
    def backward(ctx, _grad):
        raise RuntimeError("the recompute's graph is discarded")


def _build(sp_group, ep_group):
    """The production wiring: context parallelism, router and combine replay, a checkpoint around every layer."""
    from arctic_platform.model.config import ActivationCheckpointConfig
    from arctic_platform.model.implementations.glm53.context_parallel import apply_context_parallelism
    from arctic_platform.model.implementations.glm53.modeling_glm5_next import Glm5NextForConditionalGenerationPrimeRL
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.implementations.qwen35.model_builder import apply_ac

    torch.manual_seed(0)
    model = Glm5NextForConditionalGenerationPrimeRL(_config()).float().train()
    generator, rank = torch.Generator().manual_seed(1), dist.get_rank(ep_group)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim > 1 or ".experts." in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)
    moes = [module for module in model.modules() if isinstance(module, MoE)]
    for moe in moes:
        moe.expert_bias.zero_()
        moe.experts._ep_group = ep_group
        for name in ("w1", "w2", "w3"):
            shard = getattr(moe.experts, name).data.chunk(EP)[rank]
            setattr(moe.experts, name, nn.Parameter(shard.clone()))
    apply_context_parallelism(model, SP, sp_group, attn_implementation="sparse_mla")
    apply_ac(model, ActivationCheckpointConfig(combine_replay=True))
    return model, moes


def _pack(name: str, index: int, replica: int, sp_rank: int) -> dict:
    """The backbone's arguments on this rank, and the gradient that starts its backward."""
    length, rows, replay = PACKS[name]
    total = SP * length
    generator = torch.Generator().manual_seed(100 * replica + index)
    positions = torch.cat([torch.arange(row) for row in rows] + [torch.zeros(total - sum(rows), dtype=torch.long)])
    mask = torch.arange(total) < sum(rows)
    routes = None
    if replay is not None:
        routes = torch.rand(total, LAYERS, EXPERTS, generator=generator).argsort(-1)[..., :TOP_K]
    if replay == "pools":
        count = (positions + 1) // KPOOL * mask  # the whole pools a token sees, numbered from its row's start
        codes = torch.zeros(total, LAYERS // 2, POOLS, dtype=torch.long)
        for t in torch.nonzero(count).flatten().tolist():
            for layer in range(LAYERS // 2):
                pools = torch.randperm(int(count[t]), generator=generator)[:POOLS].sort().values
                codes[t, layer, : len(pools)] = pools + 1
        routes = torch.cat([routes, codes.reshape(total, -1, TOP_K)], 1)
    part = slice(sp_rank * length, (sp_rank + 1) * length)
    kwargs = dict(
        inputs_embeds=torch.randn(1, total, HIDDEN, generator=generator)[:, part],
        position_ids=positions[None, part],
        attention_mask=mask[None, part].long(),
        routed_experts=None if routes is None else routes[None, part],
    )
    return kwargs, torch.randn(1, total, HIDDEN, generator=generator)[:, part]


def _rows_on_the_module(attention, args, kwargs):
    from arctic_platform.model.implementations.glm53 import context_parallel as cp

    rows = kwargs.pop("packed_rows")
    setattr(attention, cp._GLOBAL_CU_SEQLENS, rows.cu_seqlens)
    setattr(attention, cp._KDA_CHAIN_SLICE, rows.chain_slice)
    return args, kwargs


def _run(model, packs: list, order: list[str], callback, poison: bool = True) -> dict:
    """Runs ``order``; per pack the output, the input's gradient and every parameter's gradient. A caller's own row
    boundaries (``cu_seq_lens_q``) are overwritten after the forward, as by a caller that reuses its buffer."""
    from arctic_platform.model.implementations.glm53 import context_parallel as cp

    backbone, live, results = model.model.language_model, {}, {}
    names = list(PACKS)
    for step in order:
        index = int(step[1:])
        kwargs, cotangent = packs[index]
        if step[0] == "F":
            callback.pre_fwd_bwd_microbatch(None, names[index] == PADDING)
            leaf = kwargs["inputs_embeds"].clone().requires_grad_()
            output = backbone(**{**kwargs, "inputs_embeds": leaf}).last_hidden_state
            live[index] = leaf, output
            if "cu_seq_lens_q" in kwargs:
                kwargs["cu_seq_lens_q"][1] -= 10
            continue
        for layer in (
            backbone.layers if poison else ()
        ):  # nothing may read what a caller or another pack left on the modules
            setattr(layer.self_attn, cp._GLOBAL_CU_SEQLENS, torch.tensor([0, 3, 4, 2 * LENGTH], dtype=torch.int32))
            setattr(layer.self_attn, cp._KDA_CHAIN_SLICE, "stale")
        model.zero_grad(set_to_none=True)
        leaf, output = live.pop(index)
        output.backward(cotangent)
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        results[index] = dict(output=output.detach().clone(), leaf=leaf.grad.clone(), gradients=gradients)
        for layer in backbone.layers if poison else ():
            delattr(layer.self_attn, cp._GLOBAL_CU_SEQLENS)
            delattr(layer.self_attn, cp._KDA_CHAIN_SLICE)
    return results


def _case(rank: int, chained: bool, groups, combined: list) -> dict:
    from arctic_platform.model.implementations.glm53 import kda_state_chain as chain
    from arctic_platform.model.implementations.moe.distributed import combine_replay
    from arctic_platform.model.implementations.moe.expert_bias import RATE_KEY
    from arctic_platform.model.implementations.moe.expert_bias import ExpertLoadCallback

    with mock.patch.dict("os.environ", {chain.STATE_CHAIN_ENV: str(int(chained))}):
        model, moes = _build(*groups)
    callback = ExpertLoadCallback({RATE_KEY: 1e-3})
    callback.post_init(SimpleNamespace(model=model))
    replica, sp_rank = divmod(rank, SP)
    packs = [_pack(name, index, replica, sp_rank) for index, name in enumerate(PACKS)]
    alone_order = [f"{kind}{index}" for index in range(len(PACKS)) for kind in "FB"]
    out = {}
    with mock.patch.object(chain, "chained_kda", wraps=chain.chained_kda) as calls:
        for name, order in (("alone", alone_order), ("together", ORDER)):
            callback.pre_fwd_bwd(None)
            before = calls.call_count
            combines = len(combined)
            out[name] = _run(model, packs, order, callback)
            out[name, "combines"] = len(combined) - combines
            out[name, "counts"] = [counts.clone() for _, counts in callback._layers]
            out[name, "chained"] = calls.call_count - before
        # One pack at a time, with the rows on the attention modules instead of in the layer's arguments.
        hooks = [
            layer.self_attn.register_forward_pre_hook(_rows_on_the_module, with_kwargs=True)
            for layer in model.model.language_model.layers
        ]
        out["attributes"] = _run(model, packs, alone_order, callback, poison=False)
        for hook in hooks:
            hook.remove()
        index = list(PACKS).index("edge row, routes")  # no padding, so the caller's tensor needs no change
        rows = torch.tensor([0, LENGTH, 2 * LENGTH], dtype=torch.int32)
        reused = {index: (dict(packs[index][0], cu_seq_lens_q=rows), packs[index][1])}
        out["reused"] = _run(model, reused, [f"F{index}", f"B{index}"], callback)
        out["reused rows"] = rows.tolist()
        # Without its replayed selections, then also without its routes, a pack gives other values.
        backbone = model.model.language_model
        with torch.no_grad():
            for index, (kwargs, _) in enumerate(packs):
                routes = kwargs["routed_experts"]
                length = kwargs["inputs_embeds"].shape[1]
                variants = [] if routes is None else [None]
                if routes is not None and routes.shape[2] > LAYERS:
                    variants.append(routes[:, :, :LAYERS])
                assert length == PACKS[list(PACKS)[index]][0]
                out["without", index] = [
                    backbone(**{**kwargs, "routed_experts": variant}).last_hidden_state for variant in variants
                ]
    out["frame lookup failed"] = combine_replay._frame_lookup_failed
    out["outside a frame"] = any(moe.combine_replay._outside is not None for moe in moes)
    out["left"] = sum(len(queue) for moe in moes for queue in moe.combine_replay._by_forward.values())
    return out


def _worker(rank, store, results):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=WORLD, timeout=timedelta(seconds=120))
    import arctic_platform.model.implementations.moe.layers.moe as moe_layers
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu
    from arctic_platform.model.implementations.glm53 import kda_state_chain as chain

    def all_to_all(outputs, inputs, group=None, async_op=False):  # gloo has no list form
        received = torch.empty((len(inputs), *inputs[0].shape), dtype=inputs[0].dtype)
        dist.all_to_all_single(received, torch.stack([x.contiguous() for x in inputs]), group=group)
        for output, value in zip(outputs, received):
            output.copy_(value)

    combined: list = []  # one entry per combine that ran, replayed ones excluded

    def combine_tokens(out, state, replay=None, **_):
        if replay is None:
            combined.append(1)
            return placement._fake_combine(out, state)

        def combine():  # like the real one, it saves nothing in the checkpoint: a replayed combine would not match
            combined.append(1)
            with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, lambda tensor: tensor):
                return placement._fake_combine(out, state)

        return replay.run(combine, lambda kept: _Replayed.apply(out, kept))

    exchange = SimpleNamespace(**{**vars(placement._FAKE_EP), "combine_tokens": combine_tokens})
    sp_groups = [dist.new_group([first, first + 1]) for first in (0, 2)]
    ep_groups = [dist.new_group([first, first + 2]) for first in (0, 1)]
    groups = sp_groups[rank // SP], ep_groups[rank % SP]
    kda, conv = types.ModuleType("fla.ops.kda"), types.ModuleType("causal_conv1d")
    kda.chunk_kda, conv.causal_conv1d_fn = kernels._chunk_kda, kernels._causal_conv1d_fn
    fla, ops = types.ModuleType("fla"), types.ModuleType("fla.ops")
    fla.ops, ops.kda = ops, kda
    modules = {"fla": fla, "fla.ops": ops, "fla.ops.kda": kda, "causal_conv1d": conv}
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(dist, "all_to_all", all_to_all),
        mock.patch.object(moe_layers, "get_ep_comm_module", lambda _backend: exchange),
        mock.patch.object(chain, "_kernels", lambda: kernels._Stages),
        _integer_histc_on_cpu(),
    ):
        torch.save(
            {chained: _case(rank, chained, groups, combined) for chained in (False, True)}, f"{results}/{rank}.pt"
        )
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    path = tmp_path_factory.mktemp("packs_in_flight")
    torch.multiprocessing.spawn(_worker, args=(f"file://{path}/store", str(path)), nprocs=WORLD, join=True)
    return [torch.load(path / f"{rank}.pt") for rank in range(WORLD)]


@pytest.mark.parametrize("chained", [False, True])
@pytest.mark.parametrize("pack", PACKS)
def test_a_pack_gives_the_same_bits_among_others(ranks, pack, chained):
    index = list(PACKS).index(pack)
    for result in ranks:
        alone, together = result[chained]["alone"][index], result[chained]["together"][index]
        assert torch.equal(together["output"], alone["output"])
        assert torch.equal(together["leaf"], alone["leaf"])
        assert alone["leaf"].any() and together["gradients"].keys() == alone["gradients"].keys()
        for name, gradient in alone["gradients"].items():
            assert torch.equal(together["gradients"][name], gradient), name


@pytest.mark.parametrize("chained", [False, True])
@pytest.mark.parametrize("pack", PACKS)
def test_one_pack_at_a_time_equals_rows_read_from_the_modules(ranks, pack, chained):
    index = list(PACKS).index(pack)
    for result in ranks:
        argument, attribute = result[chained]["alone"][index], result[chained]["attributes"][index]
        assert torch.equal(argument["output"], attribute["output"])
        assert torch.equal(argument["leaf"], attribute["leaf"])
        assert argument["gradients"].keys() == attribute["gradients"].keys()
        for name, gradient in attribute["gradients"].items():
            assert torch.equal(argument["gradients"][name], gradient), name


@pytest.mark.parametrize("chained", [False, True])
def test_a_caller_may_reuse_its_row_boundaries(ranks, chained):
    index = list(PACKS).index("edge row, routes")
    for result in ranks:
        assert result[chained]["reused rows"] == [0, LENGTH - 10, 2 * LENGTH]
        reused, alone = result[chained]["reused"][index], result[chained]["alone"][index]
        assert torch.equal(reused["output"], alone["output"]) and torch.equal(reused["leaf"], alone["leaf"])
        for name, gradient in alone["gradients"].items():
            assert torch.equal(reused["gradients"][name], gradient), name


@pytest.mark.parametrize("chained", [False, True])
def test_replayed_routes_and_selections_are_used(ranks, chained):
    for index, (_, _, replay) in enumerate(PACKS.values()):
        for result in ranks:
            others = result[chained]["without", index]
            assert len(others) == {None: 0, "routes": 1, "pools": 2}[replay]
            for other in others:
                assert not torch.equal(other, result[chained]["alone"][index]["output"])


def test_the_packs_use_and_skip_the_chain(ranks):
    linear = LAYERS // 2
    for result in ranks:
        for name in ("alone", "together"):
            assert result[False][name, "chained"] == 0
            # Forward and recompute of every pack but the short one.
            assert result[True][name, "chained"] == 2 * linear * (len(PACKS) - 1)


@pytest.mark.parametrize("chained", [False, True])
def test_combine_replay_finds_every_frame_and_ends_empty(ranks, chained):
    for result in ranks:
        # Only the forwards combined: as many for packs in flight as for packs alone.
        assert result[chained]["together", "combines"] == result[chained]["alone", "combines"] > 0
        assert result[chained]["alone", "combines"] % (len(PACKS) * (LAYERS - 1)) == 0
        assert not result[chained]["frame lookup failed"]
        assert not result[chained]["outside a frame"]
        assert result[chained]["left"] == 0


@pytest.mark.parametrize("chained", [False, True])
def test_expert_counts_skip_padding_and_recomputes(ranks, chained):
    for result in ranks:
        for alone, together in zip(result[chained]["alone", "counts"], result[chained]["together", "counts"]):
            tokens = sum(length for name, (length, _, _) in PACKS.items() if name != PADDING)
            assert int(alone.sum()) == tokens * TOP_K
            assert torch.equal(together, alone)
