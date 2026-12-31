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
"""FP32 expert weight gradients through the four exchanges per layer of virtual hosts, on eight gloo ranks."""

import os
import types

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.moe import expert_grad_fp32
from arctic_platform.model.implementations.moe.layers import moe

from . import test_virtual_hosts as virtual
from .test_expert_grad_fp32 import NAMES
from .test_expert_grad_fp32 import _take
from .test_expert_grad_fp32 import _watch


def _by_logical_expert(model, tensors):
    """``tensors``, shaped as this rank's expert weights, as ``[rank, logical expert, ...]`` in FP64."""
    mlp = model.layers[0].mlp
    stand_ins = {name: types.SimpleNamespace(grad=tensors[name], shape=tensors[name].shape) for name in NAMES}
    experts = types.SimpleNamespace(_ep_group=mlp.experts._ep_group, num_experts=mlp.experts.num_experts, **stand_ins)
    block = types.SimpleNamespace(mlp=types.SimpleNamespace(experts=experts, slot_expert=mlp.slot_expert))
    return virtual._weight_grads(types.SimpleNamespace(layers=[block]))


def _virtual_host_worker(rank, chunk_size, fold, checkpoint_chunks):
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu

    virtual._cpu_ucclep()
    scales, sinks = {}, []
    add = expert_grad_fp32.Fp32GradSink.add

    def spy(sink, grad_out, inputs, saved_counts):
        sinks.append(sink.first_expert)
        scale = scales.setdefault(id(sink.param), torch.zeros(sink.param.shape, dtype=torch.float64))
        start = 0
        for expert, count in enumerate(sink.counts, sink.first_expert):
            rows = slice(start, start + count)
            scale[expert] += grad_out[rows].double().abs().t() @ inputs[rows].double().abs()
            start += count
        return add(sink, grad_out, inputs, saved_counts)

    expert_grad_fp32.Fp32GradSink.add = spy
    pairs = [dist.new_group([2 * h, 2 * h + 1]) for h in range(virtual.HOSTS)]
    num_tokens = 20 + 3 * rank

    def run(group, hosts, on):
        os.environ[expert_grad_fp32.ENV] = "1" if on else "0"
        torch.manual_seed(1)
        model = virtual._shard(virtual._Stack(1, virtual.EXPERTS, fp32_routed_weighting=fold), group, hosts)
        block = model.layers[0]
        if not checkpoint_chunks:
            moe.install_combine_replay(model)
        block.mlp.set_deepep_token_chunk_size(chunk_size)
        block.mlp.checkpoint_dispatch_chunks = checkpoint_chunks
        experts, seen, nodes = block.mlp.experts, {}, []
        for name in NAMES:
            param = getattr(experts, name)
            if on:
                nodes.append(
                    _watch(param, lambda g, name=name, p=param: seen.update({name: p._arctic_fp32_grad.clone()}))
                )
        scales.clear()
        sinks.clear()
        g = torch.Generator().manual_seed(10 + rank)
        x = virtual._wide((1, num_tokens, virtual.DIM), g).requires_grad_()
        with _integer_histc_on_cpu():
            out = block(x) if checkpoint_chunks else checkpoint(block, x, use_reentrant=False, early_stop=False)
            assert not any(hasattr(p, "_arctic_fp32_grad") for p in model.parameters())
            out.backward(virtual._wide(out.shape, g))
        results = [out.detach(), x.grad, *(p.grad for p in model.parameters())]
        if not on:
            assert not sinks and not any(hasattr(p, "_arctic_fp32_grad") for p in model.parameters())
            return results
        fp32 = _take(experts)
        assert all(torch.equal(seen[name], fp32[name]) for name in NAMES)  # finished when the hook ran
        # Every virtual host's block of experts, once per projection and dispatch chunk; nothing from the recompute.
        longest = 20 + 3 * (virtual.WORLD - 1 if hosts == 1 else rank | 1)
        chunks = 1 if chunk_size is None else -(-longest // chunk_size)
        assert sorted(sinks) == [h * virtual.PER_RANK for h in range(hosts) for _ in range(3 * chunks)]
        scale = {name: scales[id(getattr(experts, name))] for name in NAMES}
        bf16 = {name: getattr(experts, name).grad for name in NAMES}
        return results, *(_by_logical_expert(model, tensors) for tensors in (fp32, bf16, scale))

    _, owner, _, owner_scale = run(dist.group.WORLD, 1, True)
    results, copies, copies_bf16, copies_scale = run(pairs[rank // virtual.GPUS], virtual.HOSTS, True)
    off = run(pairs[rank // virtual.GPUS], virtual.HOSTS, False)
    unchanged = all(virtual._same(a, b) for a, b in zip(results, off, strict=True))
    # An expert has at most one row per token. Both sides sum the same products, each in FP32 with one addition per
    # row and at most one more per chunk; the sum over the copies here is in FP64.
    rows = sum(20 + 3 * r for r in range(virtual.WORLD))
    bound = 2 * (2 * rows) * 2.0**-24
    close, bf16_close = [], []
    for want, got, rounded, scale, other in zip(owner, copies, copies_bf16, owner_scale, copies_scale, strict=True):
        assert want.any()
        # The same products: any row lost, doubled or given to another expert shows here.
        torch.testing.assert_close(other.sum(0), scale.sum(0), rtol=1e-12, atol=0)
        limit = bound * scale.sum(0)
        close.append(bool(((got.sum(0) - want.sum(0)).abs() <= limit).all()))
        bf16_close.append(bool(((rounded.sum(0) - want.sum(0)).abs() <= limit).all()))
    return unchanged, close, bf16_close


@pytest.mark.parametrize(
    "chunk_size,fold,checkpoint_chunks",
    [(None, False, False), (None, True, False), (16, True, False), (16, True, True)],
)
def test_four_exchanges_on_virtual_hosts_give_the_spanning_groups_gradient(
    tmp_path, chunk_size, fold, checkpoint_chunks
):
    """Eight ranks as one expert group, and as four groups of two whose ranks run four exchanges on slices of their
    weights. The FP32 gradients summed over the copies equal the single owner's to FP32 accuracy; the BF16 ones do
    not. The layer's output and every BF16 gradient are bit-equal with the switch on and off."""
    for unchanged, close, bf16_close in virtual._spawn(
        _virtual_host_worker, tmp_path, chunk_size, fold, checkpoint_chunks
    ):
        assert unchanged
        assert close == [True, True, True]
        assert bf16_close == [False, False, False]
