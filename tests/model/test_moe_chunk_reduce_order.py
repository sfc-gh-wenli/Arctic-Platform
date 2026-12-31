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
"""With a dispatch chunk size set, expert weights reach ZeRO in one order, however many chunks a call has.

ZeRO reduces gradients in the order the backward finishes them and matches the ranks of a reduction by position. The
chunk count is agreed within an expert group only, so two copies of an expert, which are in different expert groups,
can run different counts in the same call."""

import os
import types
from datetime import timedelta
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.moe.distributed import expert_parallel
from arctic_platform.model.implementations.moe.layers import moe
from arctic_platform.model.implementations.moe.layers.checkpointing import checkpoint_method

from . import test_expert_placement as exchange
from .test_moe_chunk_grad_sum import _OneRankDispatch

DIM, FFN, EXPERTS, CHUNK = 16, 24, 8, 16
WORLD, EP = 4, 2  # ranks 0 and 1 hold one copy of the experts, ranks 2 and 3 the other
NAMES = ("w1", "w2", "w3")


def _gated():
    fields = dict(num_experts=EXPERTS, top_k=2, num_shared_experts=1, use_grouped_mm=True, load_balance_coeff=None)
    fields |= dict(score_before_experts=False, fp32_routed_weighting=True)
    return moe.MoE(moe.MoEArgs(**fields), dim=DIM, hidden_dim=FFN)


def _latent():
    return moe.LatentMoE(
        dim=DIM,
        latent_dim=8,
        moe_intermediate_size=FFN,
        shared_expert_intermediate_size=FFN,
        num_experts=EXPERTS,
        top_k=2,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        use_grouped_mm=True,
        load_balance_coeff=None,
    )


class _Net(nn.Module):
    """MoE layers, each a residual block, optionally recomputed as a whole."""

    def __init__(self, layers, recompute=True):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.recompute = recompute
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for param in self.parameters():
                param.copy_(torch.randn(param.shape, generator=generator) * 0.3)
        self.to(torch.bfloat16)

    def forward(self, x):
        for layer in self.layers:

            def block(h, layer=layer):
                return h + layer(h)

            x = checkpoint(block, x, use_reentrant=False, early_stop=False) if self.recompute else block(x)
        return x.float().square().sum()


@pytest.fixture
def one_rank(monkeypatch):
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda values, *args, **kwargs: histc(values.float(), *args, **kwargs))
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(expert_parallel, "get_ep_group", lambda experts: None)
    monkeypatch.setattr(moe, "get_ep_comm_module", lambda backend: _OneRankDispatch())


def _backward(net, tokens, chunk):
    """The order in which the parameters' gradients are finished, and the gradients."""
    for layer in net.layers:
        layer.set_ep_comm_backend("deepep")
        layer.set_deepep_token_chunk_size(chunk)
    net.zero_grad(set_to_none=True)
    order = []
    hooks = [
        param.register_post_accumulate_grad_hook(lambda _, name=name: order.append(name))
        for name, param in net.named_parameters()
    ]
    x = torch.randn(1, tokens, DIM, generator=torch.Generator().manual_seed(tokens)).bfloat16()
    net(x).backward()
    for hook in hooks:
        hook.remove()
    return order, {name: param.grad for name, param in net.named_parameters() if param.grad is not None}


@pytest.mark.parametrize("recompute", ["none", "routed_experts", "dispatch_chunks", "full"])
@pytest.mark.parametrize("build", [_gated, _latent])
def test_the_order_does_not_depend_on_the_chunk_count(one_rank, build, recompute):
    if build is _latent and recompute == "dispatch_chunks":
        pytest.skip("LatentMoE has no recompute per dispatch chunk")
    net = _Net([build(), build()], recompute=recompute == "full")
    for layer in net.layers:
        layer.checkpoint_dispatch_chunks = recompute == "dispatch_chunks"
        if recompute == "routed_experts":
            checkpoint_method(layer, "_run_local_routed_experts")
    orders = {tokens: _backward(net, tokens, CHUNK)[0] for tokens in (1, CHUNK, CHUNK + 1, 3 * CHUNK)}
    assert {name.split(".")[-1] for name in orders[1]} >= {"w1", "w2"}
    assert all(order == orders[1] for order in orders.values()), orders


@pytest.mark.parametrize("build", [_gated, _latent])
def test_one_chunk_has_the_gradients_of_an_unchunked_call(one_rank, build):
    net = _Net([build(), build()])
    unchunked, chunked = (_backward(net, CHUNK, chunk)[1] for chunk in (None, CHUNK))
    assert unchunked.keys() == chunked.keys()
    assert all(torch.equal(grad, chunked[name]) for name, grad in unchunked.items())


@pytest.mark.parametrize("build", [_gated, _latent])
def test_without_a_chunk_size_the_experts_are_called_as_they_are(one_rank, build):
    net, seen = _Net([build()], recompute=False), []
    experts = net.layers[0].experts
    params = [id(getattr(experts, name)) for name in NAMES]
    experts.register_forward_pre_hook(lambda module, _: seen.append([id(getattr(module, name)) for name in NAMES]))
    _backward(net, 2 * CHUNK, None)
    assert seen == [params]


# --- two copies of the experts through DeepSpeed ZeRO-2 --------------------------------------------------------------


def _exchange():
    """``test_expert_placement``'s dispatch and combine for BF16 rows."""

    def finalize(pending):
        rows, counts, state = exchange._fake_finalize(pending)
        return rows.bfloat16(), counts, state

    return types.SimpleNamespace(
        dispatch_tokens_async=lambda x, *args, **kwargs: exchange._fake_dispatch(x.float(), *args, **kwargs),
        finalize_dispatch_tokens=finalize,
        combine_tokens=lambda rows, state: exchange._fake_combine(rows.float(), state).bfloat16(),
        sync_combine=lambda: None,
    )


def _mark(layer, name, copy):
    """A gradient value no other weight, copy or layer has; sums of two identify both."""
    return 2.0 ** (NAMES.index(name) + 3 * copy + 6 * layer)


def _zero2_worker(rank, root, layers, bucket):
    import deepspeed
    from deepspeed.utils import groups
    from deepspeed.utils import safe_get_full_grad

    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu
    from arctic_platform.model.implementations.moe.deepspeed_integration import patch_deepspeed_moe_detection

    torch.set_num_threads(1)
    moe.get_ep_comm_module = lambda backend: _exchange()
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(WORLD))
    store = dist.FileStore(f"{root}/store", WORLD)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=WORLD, timeout=timedelta(seconds=60))
    try:
        deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
        groups._create_expert_and_data_parallel(EP)
        net = _Net([_gated() for _ in range(layers)])
        for layer in net.layers:
            layer.set_ep_comm_backend("deepep")
            layer.set_deepep_token_chunk_size(CHUNK)
            layer.experts._ep_group = groups._get_expert_parallel_group(f"ep_size_{EP}")
            for name in NAMES:
                param = nn.Parameter(getattr(layer.experts, name).data.chunk(EP)[rank % EP].clone())
                param.allreduce, param.group_name = False, f"ep_size_{EP}"
                setattr(layer.experts, name, param)
        patch_deepspeed_moe_detection()
        zero = {"stage": 2, "reduce_bucket_size": bucket, "allgather_bucket_size": bucket}
        spec = TrainingEngineSpec(world_size=WORLD, fp32_masters=True, ds_overrides={"zero_optimization": zero})
        engine, _, _ = initialize_training_engine(
            net,
            build_deepspeed_config(spec),
            optimizer=OptimizerSettings(name="torch_adamw", lr=1e-3),
            ep_size=EP,
            mpu=None,
            model_path="",
            rank=rank,
        )
        copy = rank // EP
        weights = {(i, name): getattr(layer.experts, name) for i, layer in enumerate(net.layers) for name in NAMES}
        for (i, name), param in weights.items():
            param.register_hook(lambda grad, mark=_mark(i, name, copy): torch.full_like(grad, mark))
        engine.set_gradient_accumulation_boundary(False)
        with _integer_histc_on_cpu():
            # One copy has one chunk and the other two; both ranks of a copy agree on the count.
            engine.backward(engine(torch.ones(1, CHUNK * (1 + copy), DIM, dtype=torch.bfloat16)))
        torch.save({key: safe_get_full_grad(param).unique() for key, param in weights.items()}, f"{root}/{rank}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("bucket", [100, 1 << 20], ids=["one_weight_per_reduction", "all_in_one_bucket"])
@pytest.mark.parametrize("layers", [2, 1], ids=["whole_weights_per_owner", "a_weight_with_two_owners"])
def test_copies_with_other_chunk_counts_reduce_the_same_weights(tmp_path, layers, bucket):
    pytest.importorskip("deepspeed")
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        torch.multiprocessing.spawn(_zero2_worker, args=(str(tmp_path), layers, bucket), nprocs=WORLD, join=True)
    for rank in range(WORLD):
        for (layer, name), values in torch.load(tmp_path / str(rank)).items():
            # ZeRO averages over all data-parallel ranks, for experts too.
            expected = (_mark(layer, name, 0) + _mark(layer, name, 1)) / WORLD
            assert values.tolist() == [expected], (rank, layer, name)
