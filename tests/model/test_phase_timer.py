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

"""The stock path's per-phase timers: every test enters at ``run_pipeline`` with one packed call on a two-layer
GLM-5.3 (one KDA and one sparse-attention layer, both MoE, whole blocks checkpointed) and reads the logged line."""

import functools
import json
import logging
import sys
import time
import types

import pytest
import torch

from arctic_platform.debug import phase_timer
from arctic_platform.model.config import ActivationCheckpointConfig
from arctic_platform.model.implementations.glm52 import model_builder
from arctic_platform.model.implementations.glm53 import context_parallel as cp
from arctic_platform.model.implementations.gpu.sp.collectives import gather_sequence
from arctic_platform.model.implementations.gpu.sp.collectives import sequence_head_all_to_all
from arctic_platform.model.implementations.moe.layers.lm_head import inject_prime_lm_head
from arctic_platform.rl.processors import apply_packed_loss_reduction
from arctic_platform.rl.processors import run_pipeline
from arctic_platform.testing_utils import set_seed
from tests.model.test_glm5_next import _tiny_config
from tests.model.test_glm53_fp32_math import _import_ep_backend

ROWS = (9, 5)
FORWARD = {"block", "kda", "attn", "indexer", "sp_gather", "moe", "lm_head"}
_HISTC = torch.histc


def fake_cuda(monkeypatch) -> list:
    """Makes the timers take their CUDA-event path on a CPU host; returns the list each device sync appends to."""
    syncs: list = []

    class Event:
        """``torch.cuda.Event`` on the host clock: timed only if asked, read only after a later device sync."""

        def __init__(self, enable_timing=False):
            assert enable_timing

        def record(self):
            self.at, self.syncs = time.perf_counter(), len(syncs)

        def elapsed_time(self, end):
            assert len(syncs) > end.syncs >= self.syncs
            return (end.at - self.at) * 1000

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: syncs.append(1))
    return syncs


@pytest.fixture(autouse=True)
def _cpu_kernels(monkeypatch):
    """Stands in for the kernels only CUDA runs (FLA's KDA, causal_conv1d, an int64 histc) and restarts the timers."""
    monkeypatch.setattr(torch, "histc", lambda values, *a, **kw: _HISTC(values.float(), *a, **kw).to(values.dtype))
    kda = types.SimpleNamespace(chunk_kda=lambda query, key, value, **_: (value + query * key, None))
    monkeypatch.setitem(sys.modules, "fla.ops.kda", kda)
    conv = types.SimpleNamespace(causal_conv1d_fn=lambda x, weight, **_: torch.tanh(x * weight.sum(-1)[None, :, None]))
    monkeypatch.setitem(sys.modules, "causal_conv1d", conv)
    monkeypatch.setattr(phase_timer, "_ON", False)
    monkeypatch.setattr(phase_timer, "_CALL", dict(phase_timer._CALL, index=-1, end=None, open=[]))
    monkeypatch.delenv(phase_timer.PROFILE_ENV, raising=False)
    monkeypatch.delenv(phase_timer.PROFILE_SYNC_ENV, raising=False)
    monkeypatch.delenv(phase_timer.PROFILE_DETAIL_ENV, raising=False)
    monkeypatch.setattr(phase_timer, "DETAIL_ON", False)
    monkeypatch.setattr(phase_timer, "_DETAIL", None)


class _Engine:
    global_rank = 0

    def __init__(self, checkpointing: bool = True):
        from arctic_platform.model.implementations.glm53.modeling_glm5_next import (
            Glm5NextForConditionalGenerationPrimeRL,
        )

        config = _tiny_config()
        text = config.text_config
        text.num_hidden_layers, text.use_cache = 2, False
        text.layer_types, text.mlp_layer_types = ["linear_attention", "indexed_attention"], ["sparse", "sparse"]
        config.use_grouped_mm = False
        set_seed(0)
        self.module = Glm5NextForConditionalGenerationPrimeRL(config)
        with torch.no_grad():
            for parameter in self.module.parameters():
                parameter.normal_(std=0.5)
        for layer in self.module.model.language_model.layers:
            layer.mlp.ep_comm_backend = "local"
        cp.apply_context_parallelism(self.module, 1, None)
        inject_prime_lm_head(self.module, chunk_size=8)
        if checkpointing:
            ac = ActivationCheckpointConfig(mode="full", freq=1, router_replay_recompute=False)
            model_builder.apply_ac(self.module, ac)
        self.optimizer = _Optimizer()
        self.fail = None

    def train(self):
        self.module.train()

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def backward(self, loss, scale_wrt_gas=True):
        loss.backward()
        self.optimizer.reduce_ipg_grads()  # ZeRO reduces inside the engine's backward
        if self.fail is not None:
            raise self.fail


def _logged(fn):
    return functools.wraps(fn)(lambda *args: fn(*args))


class _Optimizer:
    reduces = 0

    @_logged  # a decorator of its own does not hide the reduce from the timer
    def reduce_ipg_grads(self):
        self.reduces += 1


def _call(engine: _Engine) -> dict:
    """One packed training call as the worker makes it: forward and loss, then the scaled backward."""
    tokens = sum(ROWS)
    set_seed(1)
    input_ids = torch.randint(8, 32, (1, tokens))
    cu_seqlens = torch.tensor([0, *torch.tensor(ROWS).cumsum(0).tolist()], dtype=torch.int32)
    batch = dict(
        input_ids=input_ids,
        position_ids=torch.cat([torch.arange(length) for length in ROWS])[None],
        cu_seq_lens_q=cu_seqlens,
        labels=torch.roll(input_ids, -1, 1),
        dss_compute_logprobs=True,
    )
    trained = torch.cat([torch.arange(length) < length - 1 for length in ROWS])
    meta = dict(cu_seqlens=cu_seqlens, loss_mask=trained, advantages=torch.linspace(-1.0, 1.0, tokens))
    config = dict(batch_num_tokens=float(tokens - len(ROWS)), dp_size=1, global_batch_size=len(ROWS))
    processing = dict(loss_fn="ap_grpo", post=["compute_logprobs"], config=config)
    engine.module.zero_grad(set_to_none=True)
    result = run_pipeline(
        engine, (), batch, meta, processing, "cpu", backward="loss_only", pack=False, return_tensors=True
    )
    apply_packed_loss_reduction(engine, result["loss_tensor"], 0.5, backward=True)
    grads = {name: p.grad.clone() for name, p in engine.module.named_parameters() if p.grad is not None}
    return dict(logprobs=result["batch"]["logprobs"].detach(), loss=result["loss_tensor"].detach(), **grads)


def _lines(caplog) -> list[dict]:
    prefix = "phase profile: "
    messages = [r.getMessage() for r in caplog.records if r.name == phase_timer.__name__]
    assert all(m.startswith(prefix) and len(m) < 1024 for m in messages)
    return [json.loads(m.removeprefix(prefix)) for m in messages]


def test_an_unprofiled_call_times_nothing_and_logs_nothing(caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    engine = _Engine()
    _call(engine)
    assert phase_timer.phase("fwd") is phase_timer._NO_PHASE and not phase_timer._ON
    assert vars(engine.optimizer) == dict(reduces=1)
    assert phase_timer._TIMER.host == {} and _lines(caplog) == []


@pytest.mark.parametrize("sync", ["0", "1"])
def test_a_profiled_call_logs_every_phase_and_changes_no_value(monkeypatch, caplog, sync):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    plain = _call(_Engine())
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    monkeypatch.setenv(phase_timer.PROFILE_SYNC_ENV, sync)
    engine = _Engine()
    syncs = fake_cuda(monkeypatch)
    profiled = _call(engine)
    # CUDA events time the phases: the device synchronizes once, to read them. The sync mode adds two per phase.
    assert len(syncs) == 1 if sync == "0" else len(syncs) > 40 and len(syncs) % 2 == 1
    time.sleep(0.05)
    _call(engine)

    assert plain.keys() == profiled.keys() and all(torch.equal(plain[name], profiled[name]) for name in plain)
    first, second = _lines(caplog)
    assert (first["call"], second["call"]) == (0, 1)
    # The reduce is timed inside a profiled call only: the optimizer is left as it was.
    assert vars(engine.optimizer) == dict(reduces=2)
    assert first["idle_s"] is None and 0.05 <= second["idle_s"] < 5
    for line in (first, second):
        assert (line["rank"], line["sync"], line["calls"]) == (0, int(sync), 1)
        assert (line["tokens"], line["rows"], line["max_row"]) == (14, 2, 9)
        assert line["fwd"].keys() == FORWARD
        # The recompute reruns the blocks' forward inside the backward; the LM head is outside them.
        assert line["bwd"].keys() == FORWARD - {"lm_head"} | {"lm_head_grad", "zero_reduce"}
        seconds = [line["fwd_s"], line["loss_s"], line["bwd_s"], *line["fwd"].values(), *line["bwd"].values()]
        assert min(seconds) >= 0
        assert line["fwd_s"] + line["loss_s"] + line["bwd_s"] <= line["call_s"] + 0.002  # each rounded to 1 ms
        assert line["fwd"]["block"] <= line["fwd_s"] + 0.001 and line["bwd"]["block"] <= line["bwd_s"] + 0.001


@pytest.mark.parametrize("checkpointing", [True, False])
def test_the_recomputes_phases_count_under_the_backward(monkeypatch, caplog, checkpointing):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    spans = []
    span = phase_timer.PhaseTimer.span
    monkeypatch.setattr(
        phase_timer.PhaseTimer, "span", lambda self, key, sync=False: spans.append(key) or span(self, key)
    )
    _call(_Engine(checkpointing))

    (line,) = _lines(caplog)
    layers = 2
    assert spans.count("fwd.block") == layers and spans.count("fwd.moe") == layers
    assert spans.count("bwd.block") == spans.count("bwd.moe") == (layers if checkpointing else 0)
    assert spans.count("bwd.kda") == spans.count("bwd.indexer") == int(checkpointing)
    assert ("block" in line["bwd"]) == checkpointing and line["bwd"].keys() >= {"lm_head_grad", "zero_reduce"}
    assert not any(key.startswith("loss.") for key in spans)


def test_spans_of_a_key_sum_in_device_seconds_and_host_seconds(monkeypatch):
    syncs = fake_cuda(monkeypatch)
    ticks = iter(range(100))
    monkeypatch.setattr(time, "perf_counter", lambda: float(next(ticks)))
    timer = phase_timer.PhaseTimer()
    with timer.span("a"):  # events at 0 and 6, host clock 1 to 7
        with timer.span("b", sync=True):  # events at 2 and 4, host clock 3 to 5
            pass
    with timer.span("b"):  # events at 8 and 10, host clock 9 to 11
        pass
    torch.cuda.synchronize()
    assert len(syncs) == 3
    assert timer.totals() == ({"a": 6.0, "b": 4.0}, {"a": 6.0, "b": 4.0})
    assert timer.totals() == ({}, {})


def test_the_idle_gap_runs_from_the_previous_calls_end_to_this_calls_start(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    for _ in range(2):
        phase_timer.begin_call()
        with phase_timer.phase("fwd"):
            time.sleep(0.2)
        phase_timer.end_call()
        time.sleep(0.05)

    first, second = _lines(caplog)
    assert first["idle_s"] is None and 0.05 <= second["idle_s"] < 0.2 <= second["fwd_s"] <= second["call_s"]


@pytest.mark.parametrize("mode, logs", [("1", False), ("all", True)])
def test_a_rank_other_than_zero_logs_only_when_every_rank_does(monkeypatch, caplog, mode, logs):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, mode)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    hidden = torch.randn(1, 4, 2, requires_grad=True)

    phase_timer.begin_call()
    assert phase_timer._ON == logs
    with phase_timer.phase("fwd"):
        exchanged = sequence_head_all_to_all(None, hidden, scatter_dim=2, gather_dim=1)
    with phase_timer.phase("bwd"):
        exchanged.sum().backward()
    phase_timer.end_call()

    lines = _lines(caplog)
    assert len(lines) == int(logs)
    if logs:
        assert (
            lines[0]["rank"] == 3
            and lines[0]["fwd"].keys() == {"sp_a2a"}
            and lines[0]["bwd"].keys() == {"sp_a2a_grad"}
        )


def test_a_failed_call_is_dropped_and_the_next_call_starts_clean(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    engine = _Engine()
    engine.fail = RuntimeError("out of memory")
    with pytest.raises(RuntimeError) as raised:
        _call(engine)
    assert raised.value is engine.fail and not phase_timer._ON
    assert (
        phase_timer._TIMER.spans == [] and phase_timer._TIMER.host == {} and vars(engine.optimizer) == dict(reduces=1)
    )
    assert sequence_head_all_to_all(None, torch.ones(1, 2, 2), scatter_dim=2, gather_dim=1) is not None
    assert phase_timer._TIMER.host == {} and _lines(caplog) == []

    engine.fail = None
    _call(engine)
    (line,) = _lines(caplog)
    assert line["idle_s"] is None and line["calls"] == 1 and line["fwd"].keys() == FORWARD


def test_micro_batches_whose_summed_loss_takes_one_backward_log_one_call(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    engine = _Engine()
    lengths = torch.tensor(ROWS)
    width = int(lengths.max())
    set_seed(1)
    mask = torch.arange(width)[None] < lengths[:, None]
    input_ids = torch.randint(8, 32, (len(ROWS), width)) * mask
    batch = dict(input_ids=input_ids, attention_mask=mask.long(), labels=torch.roll(input_ids, -1, 1))
    meta = dict(
        loss_mask=mask & (torch.arange(width)[None] < lengths[:, None] - 1), advantages=torch.ones(len(ROWS), width)
    )
    config = dict(batch_num_tokens=float(sum(ROWS) - len(ROWS)), dp_size=1, global_batch_size=len(ROWS))
    processing = dict(loss_fn="ap_grpo", post=["compute_logprobs"], config=config)

    # One row per micro-batch: two forwards, then the caller's one backward of their summed loss.
    result = run_pipeline(engine, (), batch, meta, processing, "cpu", backward="loss_only", max_tokens_per_mb=width)
    assert _lines(caplog) == []
    apply_packed_loss_reduction(engine, result["loss_tensor"], 1.0, backward=True)

    (line,) = _lines(caplog)
    assert (line["calls"], line["tokens"], line["rows"], line["max_row"]) == (2, sum(ROWS), 2, 9)
    assert line["fwd"].keys() == FORWARD and {"block", "zero_reduce"} <= line["bwd"].keys()


def test_the_calls_rows_are_read_after_its_device_synchronization(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "1")
    syncs = fake_cuda(monkeypatch)

    class Boundaries:  # a CUDA tensor: reading a value from it synchronizes the device
        def diff(self):
            assert len(syncs) == 1
            return torch.tensor([9, 5])

    phase_timer.begin_call()
    with phase_timer.phase("fwd"):
        phase_timer.describe_call(14, Boundaries())
    phase_timer.end_call()
    assert (_lines(caplog)[0]["rows"], _lines(caplog)[0]["max_row"]) == (2, 9)


def _profiled(monkeypatch, caplog, forward, backward):
    """``forward()`` then ``backward(its result)``, unprofiled and profiled: both results and the profiled line."""
    caplog.set_level(logging.INFO, logger=phase_timer.__name__)
    plain = backward(forward())
    monkeypatch.setenv(phase_timer.PROFILE_ENV, "all")
    phase_timer.begin_call()
    with phase_timer.phase("fwd"):
        value = forward()
    with phase_timer.phase("bwd"):
        profiled = backward(value)
    phase_timer.end_call()
    return plain, profiled, _lines(caplog)[0]


def test_profiled_sequence_parallel_exchanges_return_the_same_values_and_gradients(monkeypatch, caplog):
    # Two ranks that hold the same tensors: each collective returns what rank 0 would receive.
    def all_to_all(outputs, inputs, group=None):
        for index, (output, tensor) in enumerate(zip(outputs, inputs, strict=True)):
            output.copy_(tensor * (index + 1))

    def all_gather(parts, tensor, group=None):
        for index, part in enumerate(parts):
            part.copy_(tensor * (index + 1))

    def reduce_scatter(output, packed, group=None):
        output.copy_(packed.unflatten(0, (2, -1)).sum(0).view_as(output) * 1.5)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_to_all", all_to_all)
    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", reduce_scatter)
    set_seed(0)
    hidden = torch.randn(1, 4, 6)
    weights = torch.randn(1, 4, 6)

    def forward():
        leaf = hidden.clone().requires_grad_(True)
        heads = sequence_head_all_to_all("sp", leaf.view(1, 4, 2, 3), scatter_dim=2, gather_dim=1)
        return leaf, gather_sequence(heads.reshape(1, 4, 6), "sp")

    def backward(value):
        leaf, out = value
        (out * weights.repeat(1, 2, 1)).sum().backward()
        return out.detach(), leaf.grad

    plain, profiled, line = _profiled(monkeypatch, caplog, forward, backward)
    assert all(torch.equal(a, b) for a, b in zip(plain, profiled, strict=True)) and plain[1].abs().sum() > 0
    assert line["fwd"].keys() == {"sp_a2a", "sp_gather"} and line["bwd"].keys() == {"sp_a2a_grad", "sp_gather_grad"}


@pytest.mark.parametrize("backend", ["ucclep", "deepep"])
def test_profiled_expert_exchanges_return_the_same_values_and_gradients(monkeypatch, caplog, backend):
    ep = _import_ep_backend(backend)
    event = types.SimpleNamespace(current_stream_wait=lambda: None)
    buffer = types.SimpleNamespace(
        combine=lambda x, handle, topk_weights=None, **_: (x * 2, topk_weights, event),
        dispatch=lambda x, handle, **_: (x * 3, None, None, None, None, event),
    )
    monkeypatch.setattr(ep, "_buffer", buffer)
    monkeypatch.setattr(ep, "_new_event_overlap", lambda: None)
    set_seed(0)
    received, scores = torch.randn(3, 4), torch.tensor([[0.5, 0.0], [0.25, 0.75], [1.0, 0.0]])

    def forward():
        leaf = received.clone().requires_grad_(True)
        handle_id = torch.tensor([7])
        monkeypatch.setitem(ep._handle_cache, 7, object())
        pending = ep._PendingDispatchState(
            hidden_states=leaf,
            dispatched_indices=torch.tensor([[0, -1], [1, 0], [1, -1]]),
            dispatched_scores=scores,
            num_tokens_per_expert=torch.tensor([2, 2], dtype=torch.int32),
            handle_id=handle_id,
            score_before_experts=False,
        )
        hidden, _, state = ep.finalize_dispatch_tokens(pending)
        combined = ep.combine_tokens(hidden, state)
        ep.sync_combine()
        return leaf, combined

    def backward(value):
        leaf, combined = value
        combined.square().sum().backward()
        context = types.SimpleNamespace(input_dtype=torch.float32, saved_handle=object())
        dispatched = ep._dispatch_backward(context, leaf.grad, None, scores, None, None)
        return combined.detach(), leaf.grad, dispatched[0], dispatched[2]

    plain, profiled, line = _profiled(monkeypatch, caplog, forward, backward)
    assert all(torch.equal(a, b) for a, b in zip(plain, profiled, strict=True)) and plain[1].abs().sum() > 0
    assert line["fwd"].keys() == {"moe_dispatch", "moe_combine"}
    assert line["bwd"].keys() == {"moe_combine_grad", "moe_dispatch_grad"}
