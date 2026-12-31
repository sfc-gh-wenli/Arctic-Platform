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

"""``ARCTIC_GLM53_KDA_STATE_CHAIN`` gives the bits of the whole line on one process: 4 gloo ranks, CPU, no fla.

fla's kernels need a GPU, so ``_Stages`` stands in for them: the same recurrence, split at the same places, computed
chunk by chunk with FP32 states and with the other tensors stored in the inputs' dtype. The tests show that slicing,
transfers and gradients are exact, not that the GPU kernels round alike for every shape.
"""

import sys
import types
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.glm53 import context_parallel as cp
from arctic_platform.model.implementations.glm53 import kda_state_chain as chain
from arctic_platform.model.implementations.gpu.core_replay import CoreReplay

WORLD, HEADS, DIM, HIDDEN = 4, 4, 8, 16
LN2 = 0.6931471805599453
# slice length, then row lengths; tokens left over are one-token padding rows
LAYOUTS = {
    "one row, edges cut chunks": (100, (400,)),
    "one row, edges on chunks": (128, (512,)),
    "rows end on the edges": (100, (100, 100, 100, 100)),
    "row ends inside the borrowed tokens": (100, (110, 290)),
    "row starts inside a slice": (100, (150, 250)),
    "tail, two whole rows, head in one slice": (100, (110, 20, 30, 240)),
    "row starts on the last token of a slice": (100, (99, 301)),
    "rows shorter than the convolution around an edge": (100, (98, 1, 1, 1, 299)),
    "padding over two slices": (100, (170,)),
}


def _gate(x):
    """Stands in for sigmoid. CPU sigmoid and silu round an array's last elements differently from the others, so a
    slice's values would differ from the line's; plain arithmetic does not."""
    return 0.5 + 0.5 * x / (1 + x.abs())


def _chunks(cu_seqlens, chunk_indices=None, **_):
    """``(row, start, stop)`` of the chunks the caller names, or of every chunk."""
    rows = cu_seqlens.tolist()
    if chunk_indices is None:
        return [
            (row, a, min(a + 64, rows[row + 1]))
            for row in range(len(rows) - 1)
            for a in range(*rows[row : row + 2], 64)
        ]
    return [
        (row, rows[row] + 64 * i, min(rows[row] + 64 * i + 64, rows[row + 1])) for row, i in chunk_indices.tolist()
    ]


def _heads_first(tensor, a, b):
    return tensor[0, a:b].transpose(0, 1).float()


class _Stages:
    """CPU versions of the kernels ``kda_state_chain._kernels`` names, for equal query and value heads."""

    RCP_LN2 = 1 / LN2

    @staticmethod
    def l2norm_fwd(x):
        rstd = 1 / torch.sqrt(x.float().square().sum(-1) + 1e-6)
        return (x.float() * rstd[..., None]).to(x.dtype), rstd

    @staticmethod
    def l2norm_bwd(y, rstd, dy):
        y, dy, rstd = y.float(), dy.float(), rstd[..., None]
        return dy * rstd - (dy * y).sum(-1, keepdim=True) * y * rstd

    @staticmethod
    def chunk_local_cumsum(g, scale=1.0, reverse=False, **where):
        out = torch.empty_like(g, dtype=torch.float32)
        for _row, a, b in _chunks(**where):
            piece = g[:, a:b].float() * scale
            out[:, a:b] = piece.flip(1).cumsum(1).flip(1) if reverse else piece.cumsum(1)
        return out

    @staticmethod
    def _pairs(x, k, g):
        decay = torch.exp2((g[:, :, None] - g[:, None]).clamp(max=0))
        return (x[:, :, None] * decay * k[:, None]).sum(-1)

    @classmethod
    def _inverse(cls, k, g, beta):
        eye = torch.eye(k.shape[1]).expand(k.shape[0], -1, -1)
        lower = eye + (cls._pairs(k, k, g) * beta[..., None]).tril(-1)
        return torch.linalg.solve_triangular(lower, eye, upper=False, unitriangular=True)

    @classmethod
    def chunk_kda_fwd_intra(cls, q, k, v, gk, beta, scale, **where):
        a_qk, a_kk = (k.new_zeros(*k.shape[:3], 64) for _ in range(2))
        for _row, a, b in _chunks(**where):
            qc, kc, gc, bc = (_heads_first(t, a, b) for t in (q, k, gk, beta))
            a_qk[0, a:b, :, : b - a] = (cls._pairs(qc, kc, gc).tril() * scale).transpose(0, 1).to(k.dtype)
            a_kk[0, a:b, :, : b - a] = cls._inverse(kc, gc, bc).transpose(0, 1).to(k.dtype)
        w, u, _qg, kg = cls.recompute_w_u_fwd(k=k, v=v, beta=beta, A=a_kk, gk=gk, **where)
        return w, u, None, kg, a_qk, a_kk

    @staticmethod
    def recompute_w_u_fwd(k, v, beta, A, gk, q=None, **where):
        w, u, kg, qg = torch.empty_like(k), torch.empty_like(v), torch.empty_like(k), torch.empty_like(k)
        for _row, a, b in _chunks(**where):
            kc, vc, gc, bc, inverse = (_heads_first(t, a, b) for t in (k, v, gk, beta, A[..., : b - a]))
            w[0, a:b] = (inverse @ (kc * torch.exp2(gc) * bc[..., None])).transpose(0, 1).to(k.dtype)
            u[0, a:b] = (inverse @ (vc * bc[..., None])).transpose(0, 1).to(k.dtype)
            kg[0, a:b] = (kc * torch.exp2(gc[:, -1:] - gc)).transpose(0, 1).to(k.dtype)
            if q is not None:
                qg[0, a:b] = (_heads_first(q, a, b) * torch.exp2(gc)).transpose(0, 1).to(k.dtype)
        return w, u, qg if q is not None else None, kg

    @staticmethod
    def chunk_gated_delta_rule_fwd_h(k, w, u, gk, initial_state, output_final_state, cu_seqlens, **where):
        chunks, v_new = _chunks(cu_seqlens, **where), torch.empty_like(u)
        h = k.new_empty(1, len(chunks), k.shape[2], k.shape[3], u.shape[3])
        states = torch.zeros(len(cu_seqlens) - 1, *h.shape[2:])
        if initial_state is not None:
            states += initial_state
        for index, (row, a, b) in enumerate(chunks):
            h[0, index] = states[row].to(k.dtype)
            kc, wc, uc, gc = (_heads_first(t, a, b) for t in (k, w, u, gk))
            new = uc - wc @ h[0, index].float()
            v_new[0, a:b] = new.transpose(0, 1).to(u.dtype)
            states[row] = states[row] * torch.exp2(gc[:, -1])[..., None] + kc.mT @ new
        return h, v_new, states if output_final_state else None

    @staticmethod
    def chunk_gla_fwd_o_gk(q, v, g, A, h, scale, **where):
        o = torch.empty_like(v)
        for index, (_row, a, b) in enumerate(_chunks(**where)):
            qc, vc, gc, pairs = (_heads_first(t, a, b) for t in (q, v, g, A[..., : b - a]))
            o[0, a:b] = (scale * (qc * torch.exp2(gc)) @ h[0, index].float() + pairs @ vc).transpose(0, 1).to(o.dtype)
        return o

    @staticmethod
    def chunk_kda_bwd_dAv(q, k, v, do, A, scale, **where):
        d_pairs, dv = torch.zeros(*k.shape[:3], 64), torch.empty_like(do)
        for _row, a, b in _chunks(**where):
            vc, dc, pairs = (_heads_first(t, a, b) for t in (v, do, A[..., : b - a]))
            d_pairs[0, a:b, :, : b - a] = (scale * dc @ vc.mT).transpose(0, 1)
            dv[0, a:b] = (pairs.mT @ dc).transpose(0, 1).to(do.dtype)
        return d_pairs, dv

    @staticmethod
    def chunk_gated_delta_rule_bwd_dhu(q, k, w, gk, h0, dht, do, dv, scale, cu_seqlens, **where):
        chunks, dv_new = _chunks(cu_seqlens, **where), torch.empty_like(dv)
        dh = k.new_empty(1, len(chunks), k.shape[2], k.shape[3], dv.shape[3])
        states = torch.zeros(len(cu_seqlens) - 1, *dh.shape[2:])
        if dht is not None:
            states += dht
        for index, (row, a, b) in reversed(list(enumerate(chunks))):
            dh[0, index] = states[row].to(k.dtype)
            qc, kc, wc, gc, dc, dvc = (_heads_first(t, a, b) for t in (q, k, w, gk, do, dv))
            new = dvc + kc @ states[row]
            dv_new[0, a:b] = new.transpose(0, 1).to(dv.dtype)
            states[row] = states[row] * torch.exp2(gc[:, -1])[..., None] + scale * qc.mT @ dc - wc.mT @ new
        return dh, states if h0 is not None else None, dv_new

    @classmethod
    def chunk_kda_bwd_wy_dqkg_fused(cls, q, k, v, v_new, g, beta, A, h, do, dh, dv, scale, **where):
        out = [torch.zeros_like(t, dtype=torch.float32) for t in (q, k, v, beta, g, A)]
        for index, (_row, a, b) in enumerate(_chunks(**where)):
            leaves = [_heads_first(t, a, b).requires_grad_() for t in (q, k, v, beta, g * LN2, A[..., : b - a])]
            hc, dhc = h[0, index].float(), dh[0, index].float()
            vc, dc, dvc = (_heads_first(t, a, b) for t in (v_new, do, dv))
            with torch.enable_grad():
                qc, kc, uc, bc, gc, inverse = leaves
                w, u = inverse @ (kc * gc.exp() * bc[..., None]), inverse @ (uc * bc[..., None])
                last = gc[:, -1:]
                total = ((scale * (qc * gc.exp()) @ hc) * dc).sum() + ((u - w @ hc) * dvc).sum()
                total = total + (((kc * (last - gc).exp()).mT @ vc + last.exp().mT * hc) * dhc).sum()
            *gradients, d_inverse = torch.autograd.grad(total, leaves)
            for target, gradient in zip(out, gradients):
                target[0, a:b] = gradient.transpose(0, 1)
            out[-1][0, a:b, :, : b - a] = d_inverse.transpose(0, 1)
        out[2] = out[2].to(v.dtype)
        return tuple(out)

    @classmethod
    def chunk_kda_bwd_intra(cls, q, k, g, beta, dAqk, dAkk, dq, dk, db, dg, **where):
        dq, dk, db, dg = (t.clone() for t in (dq, dk, db, dg))
        for _row, a, b in _chunks(**where):
            leaves = [_heads_first(t, a, b).requires_grad_() for t in (q, k, beta, g * LN2)]
            with torch.enable_grad():
                qc, kc, bc, gc = leaves
                pairs = cls._pairs(qc, kc, gc / LN2).tril(), cls._inverse(kc, gc / LN2, bc)
            cotangents = tuple(_heads_first(t, a, b)[..., : b - a] for t in (dAqk, dAkk))
            for target, gradient in zip((dq, dk, db, dg), torch.autograd.grad(pairs, leaves, cotangents), strict=True):
                target[0, a:b] += gradient.transpose(0, 1)
        return dq, dk, db, dg


class _WholeLineKDA(torch.autograd.Function):
    """The order in which ``fla``'s ``ChunkKDAFunction`` runs the stages."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, boundaries, normalize):
        s, scale, where = _Stages, k.shape[-1] ** -0.5, dict(cu_seqlens=boundaries)
        ctx.saved = [q.dtype, None, None, normalize, where, g.dtype, beta.dtype]
        if normalize:
            (q, ctx.saved[1]), (k, ctx.saved[2]) = s.l2norm_fwd(q), s.l2norm_fwd(k)
        gk = s.chunk_local_cumsum(g, s.RCP_LN2, **where)
        w, u, _qg, kg, a_qk, a_kk = s.chunk_kda_fwd_intra(q, k, v, gk, beta, scale, **where)
        h, v_new, _final = s.chunk_gated_delta_rule_fwd_h(kg, w, u, gk, None, False, **where)
        ctx.save_for_backward(q, k, v, gk, beta, a_qk, a_kk)
        return s.chunk_gla_fwd_o_gk(q, v_new, gk, a_qk, h, scale, **where)

    @staticmethod
    def backward(ctx, do):
        q, k, v, gk, beta, a_qk, a_kk = ctx.saved_tensors
        dtype, q_rstd, k_rstd, normalize, where, g_dtype, beta_dtype = ctx.saved
        s, scale = _Stages, k.shape[-1] ** -0.5
        w, u, qg, kg = s.recompute_w_u_fwd(k, v, beta, a_kk, gk, q, **where)
        h, v_new, _final = s.chunk_gated_delta_rule_fwd_h(kg, w, u, gk, None, False, **where)
        d_pairs, dv = s.chunk_kda_bwd_dAv(q, k, v_new, do, a_qk, scale, **where)
        dh, _dh0, dv = s.chunk_gated_delta_rule_bwd_dhu(qg, kg, w, gk, None, None, do, dv, scale, **where)
        dq, dk, dv, db, dg, d_inverse = s.chunk_kda_bwd_wy_dqkg_fused(
            q, k, v, v_new, gk, beta, a_kk, h, do, dh, dv, scale, **where
        )
        dq, dk, db, dg = s.chunk_kda_bwd_intra(q, k, gk, beta, d_pairs, d_inverse, dq, dk, db, dg, **where)
        dg = s.chunk_local_cumsum(dg, reverse=True, **where)
        if normalize:
            dq, dk = s.l2norm_bwd(q, q_rstd, dq), s.l2norm_bwd(k, k_rstd, dk)
        return dq.to(dtype), dk.to(dtype), dv, dg.to(g_dtype), db.to(beta_dtype), None, None


def _chunk_kda(q, k, v, g, beta, use_qk_l2norm_in_kernel, cu_seqlens):
    return _WholeLineKDA.apply(q, k, v, g, beta, cu_seqlens, use_qk_l2norm_in_kernel), None


def _causal_conv1d_fn(x, weight, bias, activation, seq_idx):
    """Sums an output's, and in the backward an input's, 4 terms in FP32 and rounds once. Like the CUDA extension, takes
    packed rows only with adjacent channels, for the input and for the output's gradient."""

    def check_layout(tensor):
        assert tensor.stride(1) == 1 and tensor.stride(2) % 8 == 0, tensor.stride()

    check_layout(x)
    assert seq_idx.dtype == torch.int32 and seq_idx.is_contiguous() and seq_idx.shape == (x.shape[0], x.shape[2])
    wide = x.float()
    out = wide * weight[None, :, -1:].float()
    for back in range(1, 4):
        same = seq_idx[:, back:] == seq_idx[:, :-back]
        moved = torch.nn.functional.pad(wide[..., :-back] * same[:, None], (back, 0))
        out = out + moved * weight[None, :, -1 - back, None].float()
    if bias is not None:
        out = out + bias[None, :, None].float()
    out = (out * _gate(out)).to(x.dtype).transpose(1, 2).contiguous().transpose(1, 2)
    if out.requires_grad:
        out.register_hook(check_layout)
    return out


class _Sliced(torch.nn.Module):
    """A projection applied slice by slice: BLAS may round a longer product differently."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(outputs, inputs) * inputs**-0.5)
        self.cut = None

    def forward(self, x):
        pieces = x.split(self.cut or x.shape[1], 1)
        return torch.cat([(p.float() @ self.weight.float().mT).to(x.dtype) for p in pieces], 1)


class _Attention(torch.nn.Module):
    """The parts of the GLM-5.3 linear-attention layer both forwards use."""

    def __init__(self, fp32_kda, bias):
        super().__init__()
        width = HEADS * DIM
        self.num_heads, self.head_dim, self.qkv_dim, self.activation = HEADS, DIM, width, "silu"
        for name in ("q_proj", "k_proj", "v_proj", "g_a_proj", "f_proj"):
            setattr(self, name, _Sliced(HIDDEN, width))
        self.g_b_proj, self.o_proj, self.b_proj = _Sliced(width, width), _Sliced(width, HIDDEN), _Sliced(HIDDEN, HEADS)
        self.conv1d = torch.nn.Conv1d(3 * width, 3 * width, 4, groups=3 * width, bias=bias)
        self.to(torch.bfloat16)
        self._fp32_parity, self._fp32_kda = True, fp32_kda
        self._kda_state_replay = CoreReplay()

    def forget_gate(self, hidden_states):
        return -0.05 * _gate(self.f_proj(hidden_states).float()).unflatten(-1, (HEADS, DIM))

    def o_norm(self, output, gate):
        return output * _gate(gate)


def _boundaries(length, rows):
    boundaries = torch.tensor([0, *torch.tensor(rows).cumsum(0).tolist()], dtype=torch.int32)
    return cp._normalize_cu_seqlens(boundaries, sequence_length=WORLD * length, device=torch.device("cpu"))


def _run(attention, forward, hidden, gradient, checkpointed):
    """Output, input gradient, weight gradients, and the order in which the weights got theirs."""
    order, hooks = [], []
    for name, parameter in attention.named_parameters():
        hooks.append(parameter.register_post_accumulate_grad_hook(lambda _p, name=name: order.append(name)))
    attention.zero_grad(set_to_none=True)
    hidden = hidden.detach().clone().requires_grad_()
    if checkpointed:
        output = checkpoint(forward, attention, hidden, use_reentrant=False, early_stop=False)
    else:
        output = forward(attention, hidden)
    output.backward(gradient)
    for hook in hooks:
        hook.remove()
    return output.detach(), hidden.grad, {n: p.grad.float() for n, p in attention.named_parameters()}, order


def _compare(length, rows, *, fp32_kda=False, bias=False, checkpointed=False, seed=0):
    """This rank's slice of a chained run against the whole line's run on this process."""
    rank = dist.get_rank()
    torch.manual_seed(seed)
    attention = _Attention(fp32_kda, bias)
    hidden = torch.randn(1, WORLD * length, HIDDEN, dtype=torch.bfloat16)
    gradient = torch.randn_like(hidden)
    boundaries, part = _boundaries(length, rows), slice(rank * length, (rank + 1) * length)
    setattr(attention, cp._GLOBAL_CU_SEQLENS, boundaries)
    for module in attention.children():
        module.cut = length
    whole = _run(attention, cp._local_linear_attention_forward, hidden, gradient, False)
    attention._cp_group, attention._cp_world_size = dist.group.WORLD, WORLD
    setattr(attention, cp._KDA_CHAIN_SLICE, chain.plan_slice(boundaries, length, dist.group.WORLD))
    runs, original = [], chain._run_states

    def counted(*args, **kwargs):
        runs.append(kwargs["chain"])
        return original(*args, **kwargs)

    posted, send, receive = [], chain._Messages.send, chain._Messages.receive

    def sending(self, tensors, offset):
        posted.append(("send", rank + offset, sum(t.numel() * t.element_size() for t in tensors)))
        return send(self, tensors, offset)

    def receiving(self, like, offset, device):
        posted.append(("receive", rank + offset, sum(shape.numel() * dtype.itemsize for shape, dtype in like)))
        return receive(self, like, offset, device)

    with (
        mock.patch.object(chain, "_run_states", counted),
        mock.patch.object(chain._Messages, "send", sending),
        mock.patch.object(chain._Messages, "receive", receiving),
    ):
        output, input_gradient, weights, order = _run(
            attention, cp._linear_attention_forward, hidden[:, part], gradient[:, part], checkpointed
        )
    worst = {}
    for name, value in weights.items():
        dist.all_reduce(value)
        worst[name] = float((value - whole[2][name]).norm() / whole[2][name].norm())
    steps = {}  # between bf16 neighbours, per element of the convolution's gradients
    for name in weights.keys() & {"conv1d.weight", "conv1d.bias"}:
        chained, default = (t.bfloat16().view(torch.int16).int() for t in (weights[name], whole[2][name]))
        steps[name] = (chained - default).abs().flatten().tolist()
    return dict(
        output=torch.equal(output, whole[0][:, part]),
        gradient=torch.equal(input_gradient, whole[1][:, part]),
        finite=bool(output.isfinite().all() and input_gradient.any()),
        weights=worst,
        steps=steps,
        order=order,
        chained=runs,
        posted=posted,
    )


def _two_forwards():
    """Two checkpointed forwards with different rows, then their backwards: each recompute needs its own slice."""
    rank, length, results = dist.get_rank(), 100, []
    torch.manual_seed(3)
    attention = _Attention(False, False)
    attention._cp_group, attention._cp_world_size = dist.group.WORLD, WORLD
    hidden = torch.randn(1, length, HIDDEN, dtype=torch.bfloat16) + rank
    layouts = [_boundaries(length, rows) for rows in ((400,), (110, 20, 30, 240))]

    def forward(boundaries):
        setattr(attention, cp._GLOBAL_CU_SEQLENS, boundaries)
        setattr(attention, cp._KDA_CHAIN_SLICE, chain.plan_slice(boundaries, length, dist.group.WORLD))
        leaf = hidden.clone().requires_grad_()
        return leaf, checkpoint(cp._linear_attention_forward, attention, leaf, use_reentrant=False)

    alone = []
    for boundaries in layouts:
        leaf, output = forward(boundaries)
        output.backward(torch.ones_like(output))
        alone.append(leaf.grad)
    together = [forward(boundaries) for boundaries in layouts]
    for (leaf, output), expected in zip(together, alone, strict=True):
        output.backward(torch.ones_like(output))
        results.append(torch.equal(leaf.grad, expected))
    return results


class _Backbone(torch.nn.Module):
    """One linear-attention layer behind the hook that gives layers their rows; the sparse layer is never called."""

    def __init__(self):
        super().__init__()
        linear, sparse = torch.nn.Module(), torch.nn.Module()
        linear.self_attn, linear.block_type = _Attention(False, False), "linear_attention"
        sparse.self_attn, sparse.block_type = torch.nn.Module(), "indexed_attention"
        self.layers = torch.nn.ModuleList([linear, sparse])

    def forward(self, input_ids=None, position_ids=None, *, inputs_embeds, cu_seq_lens_q, packed_rows):
        return self.layers[0].self_attn(inputs_embeds, packed_rows=packed_rows)


def _installed(switch, length):
    """``apply_context_parallelism`` under the switch: its forward's output, and whether the layer chained."""
    torch.manual_seed(4)
    model = _Backbone()
    hidden = torch.randn(1, WORLD * length, HIDDEN, dtype=torch.bfloat16)
    part = slice(dist.get_rank() * length, (dist.get_rank() + 1) * length)
    rows = torch.tensor([0, length + 9, WORLD * length], dtype=torch.int32)
    with (
        mock.patch.dict("os.environ", {chain.STATE_CHAIN_ENV: switch}),
        mock.patch.object(chain, "chained_kda", wraps=chain.chained_kda) as chained,
        mock.patch.object(cp, "_pack_and_exchange_head_tensors", side_effect=NotImplementedError),
    ):
        cp.apply_context_parallelism(SimpleNamespace(model=model, config=SimpleNamespace()), WORLD, dist.group.WORLD)
        try:
            output = model(inputs_embeds=hidden[:, part], cu_seq_lens_q=rows).detach()
        except NotImplementedError:  # gloo has no all-to-all: reaching the default's exchange is enough
            output = None
    return output, chained.call_count, hidden, rows, model


def _wiring():
    output, calls, hidden, rows, model = _installed("1", 100)
    attention = model.layers[0].self_attn
    for module in attention.children():
        module.cut = 100
    whole = cp._local_linear_attention_forward(attention, hidden, packed_rows=cp.PackedRows(rows))
    rank = dist.get_rank()
    return dict(
        on=calls == 1 and torch.equal(output, whole[:, rank * 100 : (rank + 1) * 100]),
        off=_installed("0", 100)[:2] == (None, 0),
        short=_installed("1", 63)[:2] == (None, 0),
    )


def _mutants():
    """Each breaks one thing the exactness rests on."""
    receive, plan, add_halo = chain._Messages.receive, chain.plan_slice, chain._AddHalo.backward
    indices = chain._chunk_indices

    def rounded(self, like, offset, device):
        got = receive(self, like, offset, device)
        return [
            t.bfloat16().float() if t.ndim == 4 and t.shape[0] == 1 and t.shape[-1] == t.shape[-2] else t for t in got
        ]

    def lost(self, like, offset, device):
        got = receive(self, like, offset, device)
        return [
            torch.zeros_like(t) if offset == 1 and t.dtype == torch.float32 and t.shape[-2:] == (DIM, DIM) else t
            for t in got
        ]

    def off_grid(boundaries, length, group):
        def on_grid(rows):
            with mock.patch.object(chain, "CHUNK", 64):
                return indices(rows)

        with mock.patch.object(chain, "CHUNK", 32), mock.patch.object(chain, "_chunk_indices", on_grid):
            return plan(boundaries, length, group)

    def partial(ctx, grad):
        gradients = add_halo(ctx, grad)
        gradients[0][:, -3:] = grad[:, -3:]
        return gradients

    return {
        "state rounded to bf16": mock.patch.object(chain._Messages, "receive", rounded),
        "state gradient lost": mock.patch.object(chain._Messages, "receive", lost),
        "slices cut inside chunks": mock.patch.object(chain, "plan_slice", off_grid),
        "edge inputs miss the next outputs": mock.patch.object(chain._AddHalo, "backward", staticmethod(partial)),
    }


def _worker(rank, store, results):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=WORLD, timeout=timedelta(seconds=120))
    kda, conv = types.ModuleType("fla.ops.kda"), types.ModuleType("causal_conv1d")
    kda.chunk_kda, conv.causal_conv1d_fn = _chunk_kda, _causal_conv1d_fn
    fla, ops = types.ModuleType("fla"), types.ModuleType("fla.ops")
    fla.ops, ops.kda = ops, kda
    modules = {"fla": fla, "fla.ops": ops, "fla.ops.kda": kda, "causal_conv1d": conv}
    out = {}
    sigmoid, stages = mock.patch.object(torch, "sigmoid", _gate), mock.patch.object(chain, "_kernels", lambda: _Stages)
    with mock.patch.dict(sys.modules, modules), sigmoid, stages:
        for name, (length, rows) in LAYOUTS.items():
            for checkpointed in (False, True):
                out[name, checkpointed] = _compare(length, rows, checkpointed=checkpointed)
        for name, options in dict(fp32=dict(fp32_kda=True), bias=dict(bias=True)).items():
            out[name] = _compare(100, (110, 20, 30, 240), **options)
        generator = torch.Generator().manual_seed(5)
        for seed in range(12):
            length, rows = int(torch.randint(64, 140, (1,), generator=generator)), []
            while sum(rows) < WORLD * length and len(rows) < 9:
                most = min(WORLD * length - sum(rows), 220)
                rows.append(int(torch.randint(1, most + 1, (1,), generator=generator)))
            out["random", seed] = _compare(length, rows, seed=seed)
        with mock.patch.object(chain, "_PART_CHUNKS", 7):
            out["many parts"] = _compare(100, (110, 20, 30, 70))
        out["two forwards"] = _two_forwards()
        out["wiring"] = _wiring()
        for name, mutant in _mutants().items():
            with mutant:
                out["mutant", name] = _compare(100, (400,))
    torch.save(out, f"{results}/{rank}.pt")
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    path = tmp_path_factory.mktemp("kda_state_chain")
    torch.multiprocessing.spawn(_worker, args=(f"file://{path}/store", str(path)), nprocs=WORLD, join=True)
    return [torch.load(path / f"{rank}.pt") for rank in range(WORLD)]


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_chain_gives_the_whole_lines_bits(ranks, layout, checkpointed):
    for rank, results in enumerate(ranks):
        result = results[layout, checkpointed]
        assert result["output"] and result["gradient"] and result["finite"], f"rank {rank}: {result}"


@pytest.mark.parametrize("case", ["fp32", "bias", "many parts", *(("random", seed) for seed in range(12))])
def test_options_and_random_rows_give_the_whole_lines_bits(ranks, case):
    assert all(results[case]["output"] and results[case]["gradient"] for results in ranks)


def test_recompute_does_not_repeat_the_chain(ranks):
    for results in ranks:
        for layout in LAYOUTS:
            parts = results[layout, False]["chained"].count(True)
            assert results[layout, False]["chained"] == parts * [True] + parts * [False]  # the backward's own rerun
            assert results[layout, True]["chained"] == parts * [True] + 2 * parts * [False]


def test_a_recompute_uses_its_own_forwards_rows(ranks):
    assert all(results["two forwards"] == [True, True] for results in ranks)


def test_the_switch_selects_the_chain_and_short_slices_the_default(ranks):
    assert all(results["wiring"] == dict(on=True, off=True, short=True) for results in ranks)


def test_both_ends_of_a_pair_post_their_transfers_in_the_same_order(ranks):
    """NCCL runs a pair's transfers in posting order, so ends that both send first would wait for each other."""
    opposite, seen = {"send": "receive", "receive": "send"}, 0
    for case in ranks[0].keys() - {"two forwards", "wiring"}:
        for rank in range(WORLD - 1):
            ours = [(kind, size) for kind, peer, size in ranks[rank][case]["posted"] if peer == rank + 1]
            theirs = [(opposite[kind], size) for kind, peer, size in ranks[rank + 1][case]["posted"] if peer == rank]
            assert ours == theirs, (case, rank)
            seen += len(ours)
    assert seen


def test_weight_gradients_differ_by_rounding_only(ranks):
    for results in ranks:
        for case, result in results.items():
            if case[0] != "mutant" and case not in ("two forwards", "wiring"):
                assert max(result["weights"].values()) < 2**-7, (case, result["weights"])


def test_convolution_gradients_are_summed_in_fp32_and_rounded_once(ranks):
    """Another FP32 order moves a sum across a bf16 rounding boundary rarely, and then by one step. Rounding each GPU's
    own sum first moves most elements, and small ones by many steps."""
    steps = torch.tensor([s for case in LAYOUTS for s in ranks[0][case, False]["steps"]["conv1d.weight"]])
    bias = torch.tensor(ranks[0]["bias"]["steps"]["conv1d.bias"])
    for elements in (steps, bias):
        assert elements.max() <= 1 and (elements > 0).float().mean() < 0.02


def test_weights_get_their_gradients_in_the_same_order_for_every_layout(ranks):
    for results in ranks:
        orders = {tuple(results[layout, True]["order"]) for layout in LAYOUTS}
        assert len(orders) == 1


@pytest.mark.parametrize("name", _mutants())
def test_a_broken_chain_changes_the_bits(ranks, name):
    results = [results["mutant", name] for results in ranks]
    assert not all(result["output"] and result["gradient"] for result in results)


def test_stages_compute_the_recurrence():
    """``_Stages`` against the token-by-token definition and autograd, so that the comparison above means something."""
    torch.manual_seed(1)
    length, boundaries = 150, torch.tensor([0, 90, 150], dtype=torch.int32)
    q, k, v, g = (torch.randn(1, length, HEADS, DIM) for _ in range(4))
    leaves = [t.requires_grad_() for t in (q, k, v, -0.1 * torch.sigmoid(g), torch.rand(1, length, HEADS))]
    gradient = torch.randn(1, length, HEADS, DIM)
    output, _state = _chunk_kda(*leaves, True, boundaries)
    got = [output, *torch.autograd.grad(output, leaves, gradient)]
    q, k = (x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in leaves[:2])
    outputs = []
    for start, stop in ((0, 90), (90, 150)):
        state = torch.zeros(HEADS, DIM, DIM)
        for t in range(start, stop):
            state = state * leaves[3][0, t].exp()[..., None]
            error = leaves[2][0, t] - (k[0, t][..., None] * state).sum(-2)
            state = state + leaves[4][0, t][:, None, None] * k[0, t][..., None] * error[:, None]
            outputs.append((q[0, t][..., None] * state).sum(-2) * DIM**-0.5)
    expected = torch.stack(outputs)[None]
    for a, b in zip(got, [expected, *torch.autograd.grad(expected, leaves, gradient)], strict=True):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("value, enabled", [(None, False), ("0", False), ("1", True)])
def test_switch(monkeypatch, value, enabled):
    monkeypatch.delenv(chain.STATE_CHAIN_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "causal_conv1d", types.ModuleType("causal_conv1d"))
    if value is not None:
        monkeypatch.setenv(chain.STATE_CHAIN_ENV, value)
    assert chain.state_chain_enabled() is enabled


def test_switch_rejects_other_values(monkeypatch):
    monkeypatch.setenv(chain.STATE_CHAIN_ENV, "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        chain.state_chain_enabled()


def test_slices_shorter_than_a_chunk_use_the_default():
    assert chain.plan_slice(torch.tensor([0, 252]), 63, SimpleNamespace()) is None


def test_switch_needs_the_convolution_extension(monkeypatch):
    monkeypatch.setenv(chain.STATE_CHAIN_ENV, "1")
    monkeypatch.setitem(sys.modules, "causal_conv1d", None)
    with pytest.raises(ImportError):
        chain.state_chain_enabled()


@pytest.mark.parametrize("rank", [1, 2])
def test_a_slice_of_padding_runs_in_bounded_parts(monkeypatch, rank):
    """16384 one-token rows of 64 heads pass CUDA's 65535 launch limit and would hold 16384 states of all heads."""
    monkeypatch.setattr(dist, "get_rank", lambda _group: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda _group: 3)
    length = 16384
    boundaries = torch.cat([torch.tensor([0]), torch.arange(length + 5000, 3 * length + 1)])
    line = chain.plan_slice(boundaries, length, None)
    assert max(len(part.chunk_indices) for part in line.parts) <= 256
    assert [part.tokens.start for part in line.parts[1:]] == [part.tokens.stop for part in line.parts[:-1]]
    assert (line.parts[0].tokens.start, line.parts[-1].tokens.stop) == (0, length - line.lead)
