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
"""FP32 weight gradients for BF16 grouped experts, beside autograd's BF16 ones.

``torch._grouped_mm`` sums a weight gradient in FP32 and writes BF16. When an expert's rows are split over several
copies, each part is rounded alone, and a small gradient beside large parts that cancel is lost. With
``ARCTIC_EXPERT_WEIGHT_GRAD_FP32=1`` the backward of each projection also computes ``grad_out_e.T @ input_e`` per
expert with FP32 output and adds it to ``param._arctic_fp32_grad`` (the parameter's shape, FP32, contiguous).

- Autograd's own nodes, and so the output, the input and score gradients and ``param.grad``, are left as they are.
- Every contribution is added in a node that the backward runs before the weight's gradient node, so the tensor is
  complete when the parameter's hooks and its ``AccumulateGrad`` run. The forward stores nothing on the parameter, so
  a checkpoint's recompute adds nothing.
- The consumer deletes the attribute. One left by an earlier backward raises at the next contribution to that weight.
  With reentrant checkpointing every checkpoint is a backward of its own, so experts used in two can raise. A backward that
  fails can leave some: whoever catches the error and goes on with the same parameters calls ``discard`` on them
  first. That is not enough to retry with the same ZeRO optimizer: a bucket that the failed
  backward queued stays queued. Build a new engine.
- The consumer takes the tensor in place of the whole gradient, so a tensor hook (``register_hook``) on the parameter
  or on the view that the experts compute with, which could change that gradient, raises. One post-accumulate hook may
  be there, ZeRO's; a second one raises. Both are looked up as each product is added: a later hook is not seen.
- A recompute that gives the experts other row counts than the forward did raises before its product is added. Equal
  counts of other rows are not detected, nor any difference with reentrant checkpointing: the routing must be replayed.
- A weight that is a view of the parameter names it in the attribute ``EXPERT_SLICE_ATTR``. An unnamed one raises, and
  so does one that names another view. That the view holds consecutive experts is not checked.
- The switch is read at each forward and when the accumulator is installed. It must not change in between: products of
  a forward without it would be missing from the FP32 tensor, and nothing detects that.

Limits. Only the accumulation of the products is FP32: their operands hold the BF16 values autograd uses, among them the
down projection's output gradient times the routing weight, rounded to BF16. The experts' input must not be changed in
place before the backward. A backward for inputs alone
(``torch.autograd.grad`` of ``x``) runs these nodes without the parameters' hooks, so it leaves the attribute behind:
call ``discard`` after it. Only the experts' products are recorded: a loss term that uses an expert weight in
another way (a penalty on the weight) reaches ``param.grad`` but not the FP32 tensor, and nothing detects it. The same
holds for a gradient changed by a hook on an autograd node of the experts or of the weight, or by a tensor hook on a view
between the parameter and the view that the experts compute with.

Memory, if a forward uses each expert layer once. A tensor lives from its weight's first contribution until its consumer deletes it. ZeRO's consumer does so when
the weight's bucket is reduced, so at most these exist at once: the weights that wait in the bucket and the three of the
expert layer in backward, four bytes per element. That is four weights if a bucket has room for one of them but not for
two. The FP32 totals of a call with several dispatch chunks come on top.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from collections.abc import Sequence

import torch
from torch import nn

ENV = "ARCTIC_EXPERT_WEIGHT_GRAD_FP32"
GRAD_ATTR = "_arctic_fp32_grad"
# On a view of an expert weight, ``(parameter, first)``: the view is ``parameter[first : first + len(view)]``.
EXPERT_SLICE_ATTR = "_arctic_expert_slice"
_BACKWARD_ATTR = "_arctic_backward_id"  # on the FP32 gradient: the backward that is filling it


def enabled() -> bool:
    value = os.environ.get(ENV, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f'{ENV} must be unset, "0" or "1"; got {value!r}')
    return value == "1"


def recording() -> bool:
    """The switch is on and this forward builds a graph."""
    return enabled() and torch.is_grad_enabled()


def _source(weight: torch.Tensor) -> tuple[nn.Parameter, int]:
    if isinstance(weight, nn.Parameter):
        return weight, 0
    param, first = getattr(weight, EXPERT_SLICE_ATTR, (None, 0))
    if param is None:
        raise RuntimeError(
            f"{ENV}=1: a {tuple(weight.shape)} expert weight is neither an expert parameter nor a view that names one "
            f"in {EXPERT_SLICE_ATTR}, so its FP32 gradient has no parameter to go to"
        )
    if not isinstance(param, nn.Parameter):  # its products would go to the view, where no consumer looks
        raise RuntimeError(f"{ENV}=1: {EXPERT_SLICE_ATTR} names a view of an expert weight, not the parameter")
    if first < 0 or first + weight.shape[0] > param.shape[0] or weight.shape[1:] != param.shape[1:]:
        raise ValueError(
            f"{EXPERT_SLICE_ATTR} puts a {tuple(weight.shape)} expert weight at expert {first} of a "
            f"{tuple(param.shape)} parameter"
        )
    return param, first


def discard(params: Iterable[nn.Parameter]) -> None:
    """Drop the FP32 gradients that a failed backward left on ``params``, so that the next backward can run."""
    if torch._C._current_graph_task_id() != -1:  # a contribution of the outer backward could be among them
        raise RuntimeError("discard only after the outermost backward has ended")
    for param in params:
        if hasattr(param, GRAD_ATTR):
            delattr(param, GRAD_ATTR)


def refuse(what: str) -> None:
    raise NotImplementedError(f"{ENV}=1 does not support {what}")


def check_supported(experts: nn.Module, *, sonic: bool) -> None:
    """Refuse the expert paths whose weight gradients do not come from the BF16 grouped GEMMs."""
    from .expert_replicas import replica_spares
    from .ultraep_replicas import ultraep_spares

    reason = None
    if sonic:
        reason = "SonicMoE experts (use_sonicmoe)"
    elif experts.fp8_block_size is not None or experts.packed4 is not None:
        reason = "quantized experts (block FP8 or packed 4-bit)"
    elif (
        getattr(experts, "parametrizations", None)
        or getattr(experts, "_ap_lora_ab", None)
        or getattr(experts, "_dss_lora_ab", None)
    ):
        reason = "LoRA on the experts"
    elif (
        ultraep_spares()
        or replica_spares()
        or getattr(experts, "_arl_replica_call", None) is not None
        or getattr(experts, "_arl_ultraep_call", None) is not None
    ):
        reason = "expert replicas (ultraep_spares, expert_replicas)"
    elif not experts.use_grouped_mm:
        reason = "the for-loop experts (use_grouped_mm=False)"
    elif not all(getattr(experts, name).requires_grad for name in ("w1", "w2", "w3")):
        reason = "frozen experts"
    if reason is not None:
        refuse(reason)


class Fp32GradSink:
    """Where one projection of one expert call adds its FP32 weight gradient."""

    def __init__(self, weight: torch.Tensor, counts: Sequence[int]):
        self.param, self.first_expert = _source(weight)
        self.weight = weight  # the parameter, or a view of it with hooks of its own
        self.counts = counts
        # On the host, for the backward node to save: a checkpoint gives the node its recompute's counts instead.
        self.saved_counts = torch.tensor(counts, dtype=torch.int64, device="cpu")
        if len(counts) != weight.shape[0]:
            raise ValueError(f"{len(counts)} expert row counts for a weight of {weight.shape[0]} experts")

    def _total(self, device: torch.device) -> torch.Tensor:
        backward = torch._C._current_graph_task_id()
        total = getattr(self.param, GRAD_ATTR, None)
        if total is None:
            total = torch.zeros(self.param.shape, dtype=torch.float32, device=device)
            setattr(total, _BACKWARD_ATTR, backward)
            setattr(self.param, GRAD_ATTR, total)
        elif getattr(total, _BACKWARD_ATTR, None) != backward:
            raise RuntimeError(
                f"{GRAD_ATTR} of a {tuple(self.param.shape)} expert parameter is left over from an earlier backward: "
                "its consumer must take and delete it before the next one"
            )
        return total

    @torch.no_grad()
    def add(self, grad_out: torch.Tensor, inputs: torch.Tensor, saved_counts: torch.Tensor) -> None:
        """Add ``grad_out_e.T @ inputs_e``, the gradient of ``w[e]`` in ``out_e = inputs_e @ w[e].T``, per expert.

        Rows are packed by expert; rows past the counts are padding. One expert's FP32 product exists at a time.
        ``saved_counts`` belongs to ``inputs``: after a checkpoint, both are the recompute's.
        """
        if saved_counts.tolist() != list(self.counts):
            raise RuntimeError(
                f"{ENV}=1: a recompute gave the experts {saved_counts.tolist()} rows, the forward "
                f"{list(self.counts)}: its rows belong to other experts than the gradients do (the recompute must "
                "replay the routing)"
            )
        if (
            self.param._backward_hooks or self.weight._backward_hooks
        ):  # looked up here: a hook may be registered after the forward
            raise RuntimeError(
                f"{ENV}=1: a {tuple(self.param.shape)} expert parameter, or a view of it, has a tensor hook, which can"
                f" change its gradient, but {GRAD_ATTR} is used in place of that gradient: remove the hook or unset"
                " the switch"
            )
        if len(self.param._post_accumulate_grad_hooks or ()) > 1:
            raise RuntimeError(
                f"{ENV}=1: a {tuple(self.param.shape)} expert parameter has more than one post-accumulate hook. ZeRO's"
                " is one; another could change the gradient that is not used: remove it or unset the switch"
            )
        total = self._total(grad_out.device)
        start = 0
        with torch.autocast(device_type=grad_out.device.type, enabled=False):
            for expert, count in enumerate(self.counts, self.first_expert):
                if count:
                    lhs = grad_out[start : start + count].t()
                    rhs = inputs[start : start + count].to(grad_out.dtype)
                    # mm's out_dtype is CUDA-only.
                    if grad_out.is_cuda:
                        total[expert].add_(torch.mm(lhs, rhs, out_dtype=torch.float32))
                    else:
                        total[expert].add_(lhs.float() @ rhs.float())
                start += count


def open_sinks(weights: Sequence[torch.Tensor], num_tokens_per_expert: torch.Tensor) -> list[Fp32GradSink]:
    """One sink per weight of an expert call, sharing one device-to-host read of the row counts."""
    counts = num_tokens_per_expert.long().tolist()
    return [Fp32GradSink(weight, counts) for weight in weights]


class _Record(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, inputs: torch.Tensor, sink: Fp32GradSink) -> torch.Tensor:
        ctx.sink = sink
        ctx.save_for_backward(inputs, sink.saved_counts)
        ctx.mark_dirty(out)  # returned as it is; a view made here could not be changed in place
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        ctx.sink.add(grad, *ctx.saved_tensors)
        return grad, None, None


def record(out: torch.Tensor, inputs: torch.Tensor, sink: Fp32GradSink) -> torch.Tensor:
    """``out``, the grouped GEMM of ``inputs`` with the sink's weight, unchanged; its backward also fills the sink.

    BF16 ``inputs`` are the tensor the GEMM saves already, so this keeps no further activation.
    """
    return _Record.apply(out, inputs.detach(), sink)
