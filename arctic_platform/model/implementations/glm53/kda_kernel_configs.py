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
"""Opt-in fixed Triton configs for the FLA kernels of GLM-5.3 linear attention (KDA).

Triton times every config of these kernels at their first call, on each GPU by itself, and keeps the fastest. A GPU that
measures badly keeps a slow config for the whole job, and the other GPUs then wait for it in every backward. With
``ARCTIC_GLM53_PIN_KDA_KERNELS=1`` every GPU takes the config below instead: the one that most GPUs chose for that
kernel in a job where all of them ran at the same speed. A call that matches no entry is still timed, and so is
``chunk_kda_bwd_kernel_wy_dqkg_fused``, which runs only where TileLang, whose kernel has one config, is not installed.

The configs of some kernels round differently, so setting the switch can change the last bits of a result.
"""

from __future__ import annotations

import importlib
import os
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

PIN_KERNELS_ENV = "ARCTIC_GLM53_PIN_KDA_KERNELS"


@dataclass(frozen=True)
class _Choice:
    config: dict[str, int]  # the config's constants, num_warps and num_stages
    when: Callable[[dict[str, Any]], bool] = lambda arguments: True


# Measured with fla 0.5.0 and Triton 3.6.0 on H200, 128-wide heads and 64-token chunks.
_CHOICES = {
    "fla.ops.kda.chunk_intra_token_parallel.chunk_kda_fwd_kernel_intra_token_parallel": (
        _Choice(dict(BH=1, num_warps=1, num_stages=3), lambda a: a["HV"] == 1),
        _Choice(dict(BH=2, num_warps=1, num_stages=3), lambda a: a["HV"] == 2),
    ),
    "fla.ops.kda.chunk_intra.chunk_kda_fwd_kernel_inter_solve_fused": (
        _Choice(dict(BK=32, num_warps=1, num_stages=3)),
    ),
    "fla.ops.kda.chunk_intra.chunk_kda_bwd_kernel_intra": (_Choice(dict(num_warps=1, num_stages=2)),),
    "fla.ops.kda.chunk_bwd.chunk_kda_bwd_kernel_dAv": (_Choice(dict(num_warps=4, num_stages=2)),),
    "fla.ops.kda.wy_fast.recompute_w_u_fwd_kda_kernel": (
        _Choice(dict(num_warps=4, num_stages=2), lambda a: a["qg"] is None),  # the forward's call
        _Choice(dict(num_warps=4, num_stages=4)),
    ),
    "fla.ops.common.chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64": (
        _Choice(dict(BV=32, num_warps=4, num_stages=4)),
    ),
    "fla.ops.common.chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64": (
        _Choice(dict(BV=32, num_warps=4, num_stages=3)),
    ),
    "fla.ops.gla.chunk.chunk_gla_fwd_kernel_o": (_Choice(dict(BK=64, BV=128, num_warps=4, num_stages=4)),),
    "fla.ops.utils.cumsum.chunk_local_cumsum_vector_kernel": (
        _Choice(dict(BS=32, num_warps=2, num_stages=3), lambda a: a["REVERSE"]),
        _Choice(dict(BS=64, num_warps=2, num_stages=3)),
    ),
    "fla.modules.l2norm.l2norm_bwd_kernel": (_Choice(dict(BT=8, num_warps=8, num_stages=3)),),
    "fla.modules.fused_norm_gate.layer_norm_gated_bwd_kernel": (_Choice(dict(BT=32, num_warps=16, num_stages=3)),),
}


def pin_kernels_enabled() -> bool:
    value = os.environ.get(PIN_KERNELS_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{PIN_KERNELS_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def _autotuner(name: str):
    from triton.runtime.autotuner import Autotuner

    module, kernel = name.rsplit(".", 1)
    tuner = getattr(importlib.import_module(module), kernel)
    while not isinstance(tuner, Autotuner):  # triton.heuristics wraps some of them
        tuner = tuner.fn
    return tuner


def _find(tuner, wanted: dict[str, int], name: str):
    for config in tuner.configs:
        if {**config.kwargs, "num_warps": config.num_warps, "num_stages": config.num_stages} == wanted:
            return config
    raise ValueError(f"{PIN_KERNELS_ENV}=1: {name} has no config {wanted} in this fla on this GPU")


def pin_kda_kernels() -> int:
    """Fix the config of every kernel in the table; returns how many. ValueError if ``fla`` lacks one of them."""
    pinned = [
        (_autotuner(name), [(_find(_autotuner(name), c.config, name), c.when) for c in choices])
        for name, choices in _CHOICES.items()
    ]
    for tuner, choices in pinned:

        def prune(self, kwargs, choices=choices):
            arguments = {**self.nargs, **kwargs}
            for config, when in choices:
                if when(arguments):
                    return [config]
            return type(self).prune_configs(self, kwargs)

        tuner.prune_configs = types.MethodType(prune, tuner)
        tuner.cache.clear()
    return len(pinned)
