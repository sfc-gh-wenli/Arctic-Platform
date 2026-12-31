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
"""ARCTIC_GLM53_PIN_KDA_KERNELS: every GPU runs the same config of GLM-5.3's FLA kernels, chosen by name, not by time."""

from __future__ import annotations

import subprocess
import sys
import types

import pytest


class _Stop(Exception):
    pass


@pytest.mark.parametrize(("value", "pins"), [(None, 0), ("0", 0), ("1", 1)])
def test_the_loader_pins_only_with_the_switch_and_before_the_model_loads(monkeypatch, value, pins):
    from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm53_ds
    from arctic_platform.model.implementations.kernels import flashinfer_top_k
    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen_ds

    monkeypatch.delenv(glm53_ds.PIN_KERNELS_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(glm53_ds.PIN_KERNELS_ENV, value)
    calls = []
    monkeypatch.setattr(flashinfer_top_k, "prepare_flashinfer_top_k", lambda: None)
    monkeypatch.setattr(glm53_ds, "pin_kda_kernels", lambda: calls.append("pin") or 1)

    def load(*args, **kwargs):
        calls.append("load")
        raise _Stop

    monkeypatch.setattr(qwen_ds, "_load_moe_model", load)
    with pytest.raises(_Stop):
        glm53_ds.load_glm5_next_model(
            model_name="m",
            optimization_dtype="bfloat16",
            attn_implementation="sparse_mla",
            ep_size=1,
            options=types.SimpleNamespace(),
        )
    assert calls == ["pin"] * pins + ["load"]


def test_the_switch_refuses_other_values(monkeypatch):
    from arctic_platform.model.implementations.glm53 import kda_kernel_configs as configs

    monkeypatch.setenv(configs.PIN_KERNELS_ENV, "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        configs.pin_kernels_enabled()


# fla builds its config lists at import from the GPU's shared memory, so this runs in a process of its own that tells
# fla it is on an H200, with the kernels and the timer replaced.
_ON_AN_H200 = """
import importlib, sys
import torch
import fla.utils
# fla 0.5.2 defines these in fla/utils/_device.py, where check_shared_mem reads them; 0.5.0 in fla/utils.py itself.
for module in {fla.utils, sys.modules.get("fla.utils._device", fla.utils)}:
    module.get_all_max_shared_mem = lambda: [232448]
    module.IS_NVIDIA_HOPPER = True
    module.IS_NVIDIA_BLACKWELL = False  # 0.5.2 limits one kernel's warps on Blackwell
fla.utils.check_shared_mem.cache_clear()
from arctic_platform.model.implementations.glm53 import kda_kernel_configs as configs
for module in dict.fromkeys(name.rsplit(".", 1)[0] for name in configs._CHOICES):
    importlib.reload(importlib.import_module(module))

def used(name, slow, **arguments):
    '''The config a GPU runs when its timer finds the configs in ``slow`` the fastest.'''
    tuner, ran = configs._autotuner(name), []
    tuner.fn = type("Kernel", (), {"run": lambda self, **kwargs: ran.append(kwargs)})()
    tuner.cache_results = False
    def bench(kernel_call, quantiles):
        kernel_call()
        last = ran.pop()
        return [0.0 if all(last[k] == v for k, v in slow.items()) else 1.0] * 3
    tuner._do_bench = bench
    tuner.__dict__.pop("do_bench", None)
    tuner.run(**{key: 1 for key in tuner.keys if key not in tuner.configs[0].kwargs} | arguments)
    [config] = ran
    return {k: config[k] for k in ("BH", "BK", "BV", "BS", "BT", "num_warps", "num_stages") if k in config}

DHU = "fla.ops.common.chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"
CUMSUM = "fla.ops.utils.cumsum.chunk_local_cumsum_vector_kernel"
WU = "fla.ops.kda.wy_fast.recompute_w_u_fwd_kda_kernel"
HEADS = "fla.ops.kda.chunk_intra_token_parallel.chunk_kda_fwd_kernel_intra_token_parallel"
slow = dict(num_warps=2, num_stages=2)
"""

_CHECKS = {
    "a_bad_measurement_no_longer_picks_the_config": """
before = used(DHU, slow, BT=64)
assert (before["num_warps"], before["num_stages"]) == (2, 2), before
assert configs.pin_kda_kernels() == len(configs._CHOICES)
after = used(DHU, slow, BT=64)
assert (after["BV"], after["num_warps"], after["num_stages"]) == (32, 4, 3), after
""",
    "the_entry_follows_the_call": """
configs.pin_kda_kernels()
assert used(HEADS, dict(BH=8, num_warps=4), HV=2)["BH"] == 2
assert used(CUMSUM, slow, REVERSE=False)["BS"] == 64
assert used(CUMSUM, slow, REVERSE=True)["BS"] == 32
assert used(WU, slow, qg=None)["num_stages"] == 2
assert used(WU, dict(num_warps=8), qg=torch.zeros(1))["num_stages"] == 4
""",
    "a_call_without_an_entry_is_still_timed": """
configs.pin_kda_kernels()
assert used(HEADS, dict(BH=8, num_warps=4), HV=1)["BH"] == 1
assert used(HEADS, dict(BH=8, num_warps=4), HV=3) == dict(BH=8, num_warps=4, num_stages=3)
""",
    "a_config_fla_does_not_have_stops_the_job_before_any_kernel_changes": """
configs._CHOICES[DHU] = (configs._Choice(dict(BV=3, num_warps=4, num_stages=3)),)
try:
    configs.pin_kda_kernels()
except ValueError as error:
    assert "has no config" in str(error)
else:
    raise AssertionError("accepted")
assert not any("prune_configs" in vars(configs._autotuner(name)) for name in configs._CHOICES)
""",
}


@pytest.mark.parametrize("check", _CHECKS)
def test_pinned_kernels(check):
    pytest.importorskip("fla")
    run = subprocess.run([sys.executable, "-c", _ON_AN_H200 + _CHECKS[check]], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
