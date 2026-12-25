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

"""The accumulated-gradient digest on a real single-rank DeepSpeed ZeRO-2 engine (BF16 parameters, FP32 masters and
accumulation). The engine tests enter where a trainer does: at ``run_pipeline`` and ``apply_packed_loss_reduction``
called per model call, as a serving worker calls them, and at the on-prem worker's ``forward_backward``."""

import hashlib
import json
import logging
import types

import pytest
import torch

from arctic_platform.common.deepspeed_engine import OptimizerSettings
from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
from arctic_platform.common.deepspeed_engine import build_deepspeed_config
from arctic_platform.common.deepspeed_engine import initialize_training_engine
from arctic_platform.debug import grad_digest
from arctic_platform.rl.processors import BaseLoss
from arctic_platform.rl.processors import apply_packed_loss_reduction
from arctic_platform.rl.processors import resolve_loss
from arctic_platform.rl.processors import run_pipeline
from arctic_platform.testing_utils import require_deepspeed
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import single_rank_process_group

ZERO = dict(
    partition=dict(stage=2),
    overlap=dict(stage=2, overlap_comm=True),
    host=dict(stage=2, offload_optimizer=dict(device="cpu", pin_memory=False)),
)
INPUT_IDS = torch.tensor([[1, 5, 9, 3], [2, 2, 7, 11]])
LABELS = torch.tensor([[0.5, -1.0, 2.0, 0.25], [1.5, 0.0, -0.75, 3.0]])


class _SquaredError(BaseLoss):
    name = "_grad_digest_squared_error"

    def model_forward_callback(self, model_kwargs, context, config, output_keys):
        output_keys.append("objective_score")

    def loss(self, model_outputs, batch, meta, config, device):
        labels = batch["labels"] if "labels" in batch else meta["labels"]
        return (model_outputs["objective_score"].float() - labels).square().mean(), {}

    def output_callback(self, model_outputs):
        model_outputs.pop("objective_score")


class _Scorer(torch.nn.Module):
    def __init__(self, nudge: float = 0.0):
        super().__init__()
        set_seed(0)
        self.embed = torch.nn.Embedding(16, 8)
        self.out = torch.nn.Linear(8, 1)
        with torch.no_grad():
            self.embed.weight[5, 0] += nudge

    def forward(self, input_ids, **_):
        return {"objective_score": self.out(torch.tanh(self.embed(input_ids))).squeeze(-1)}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, caplog):
    monkeypatch.setattr(grad_digest, "_CALLS", 0)
    monkeypatch.delenv(grad_digest.DIGEST_ENV, raising=False)
    caplog.set_level(logging.INFO, logger=grad_digest.__name__)
    with single_rank_process_group():
        yield


def _engine(zero: str, nudge: float = 0.0):
    spec = TrainingEngineSpec(
        dtype="bfloat16",
        world_size=1,
        fp32_masters=True,
        ds_overrides={"zero_optimization": ZERO[zero], "zero_force_ds_cpu_optimizer": False},
    )
    engine, _, _ = initialize_training_engine(
        _Scorer(nudge),
        build_deepspeed_config(spec),
        optimizer=OptimizerSettings(name="torch_adamw", lr=1e-3),
        ep_size=1,
        mpu=None,
        model_path="tiny",
        rank=0,
    )
    return engine


def _worker(zero: str, nudge: float = 0.0):
    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)
    worker.rank, worker.world_size, worker.sp_size = 0, 1, 1
    worker.cpu_device = torch.device("cpu")
    worker.engine = _engine(zero, nudge)
    worker._device = torch.device(worker.engine.device)
    return worker


def _model_call(engine, labels: torch.Tensor, last: bool, caplog) -> None:
    """One model call of a request as a serving worker makes it: the boundary flag, one packed [1, T] window through
    ``run_pipeline`` for the loss only, then the scaled backward."""
    device = torch.device(engine.device)
    engine.set_gradient_accumulation_boundary(last)
    meta = dict(
        labels=labels.reshape(1, -1).to(device),
        cu_seqlens=torch.tensor([0, 4, 8], dtype=torch.int32, device=device),
        packed_loss_scale_factor=8,
    )
    lines = len(_lines(caplog))
    result = run_pipeline(
        engine=engine,
        args=(),
        batch=dict(input_ids=INPUT_IDS.reshape(1, -1).to(device)),
        meta=meta,
        processing=dict(loss_fn=_SquaredError.name, config={}),
        device=device,
        backward="loss_only",
        pack=False,
        return_tensors=True,
        validate_loss_callback=True,
        loss_object=resolve_loss(_SquaredError.name),
    )
    assert len(_lines(caplog)) == lines  # no backward yet
    apply_packed_loss_reduction(engine=engine, loss_tensor=result.pop("loss_tensor"), scale=0.5, backward=True)


def _request(labels: torch.Tensor = LABELS) -> dict:
    batch = dict(input_ids=INPUT_IDS, attention_mask=torch.ones_like(INPUT_IDS), labels=labels)
    return dict(batch=batch, meta=dict(pad_token_id=0), processing=dict(loss_fn=_SquaredError.name, config={}))


def _held(worker) -> list[torch.Tensor]:
    """Each group's accumulated gradient, read from DeepSpeed without the module under test."""
    optimizer = getattr(worker, "engine", worker).optimizer
    held = []
    for index, master in enumerate(optimizer.single_partition_of_fp32_groups):
        group = optimizer.averaged_gradients.get(index)
        held.append((master.grad if group is None else group.flat_partition).cpu().clone())
    return held


def _sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.clone().numpy().tobytes()).hexdigest()


def _lines(caplog) -> list[dict]:
    prefix = "grad digest: "
    messages = [r.getMessage() for r in caplog.records if r.name == grad_digest.__name__]
    assert all(m.startswith(prefix) for m in messages)
    return [json.loads(m.removeprefix(prefix)) for m in messages]


def _shas(line: dict) -> list[str]:
    return [group["sha256"] for group in line["groups"]]


@require_deepspeed
@pytest.mark.parametrize("zero", list(ZERO))
def test_each_model_call_of_a_request_logs_the_sum_so_far_and_changes_no_gradient(monkeypatch, caplog, zero):
    relabeled = LABELS.flip(0)
    off = _engine(zero)
    _model_call(off, LABELS, False, caplog)
    _model_call(off, relabeled, True, caplog)
    assert _lines(caplog) == []

    monkeypatch.setenv(grad_digest.DIGEST_ENV, "1")
    on = _engine(zero)
    _model_call(on, LABELS, False, caplog)
    first = _held(on)
    _model_call(on, relabeled, True, caplog)
    only_second = _engine(zero)
    _model_call(only_second, relabeled, True, caplog)

    one, two, _ = _lines(caplog)
    assert [(line["call"], line["boundary"]) for line in (one, two)] == [(0, False), (1, True)]
    # Before the boundary the sum is on the device even with an offloaded optimizer.
    assert [group["source"] for group in one["groups"]] == ["partition"] * 2
    assert [group["source"] for group in two["groups"]] == ["host" if zero == "host" else "partition"] * 2
    assert _shas(one) == [_sha(gradient) for gradient in first] != _shas(two)
    assert _shas(two) == [_sha(gradient) for gradient in _held(off)] == [_sha(gradient) for gradient in _held(on)]
    assert _shas(two) == [_sha(a + b) for a, b in zip(first, _held(only_second), strict=True)]
    on.step()


@require_deepspeed
@pytest.mark.parametrize("pack", [False, True])
def test_a_backward_inside_run_pipeline_logs_one_line(monkeypatch, caplog, pack):
    monkeypatch.setenv(grad_digest.DIGEST_ENV, "1")
    engine = _engine("partition")
    request = _request()
    batch = {key: value.to(engine.device) for key, value in request["batch"].items()}
    run_pipeline(engine, (), batch, request["meta"], request["processing"], engine.device, backward=True, pack=pack)
    (line,) = _lines(caplog)
    assert _shas(line) == [_sha(gradient) for gradient in _held(engine)]


@require_deepspeed
@pytest.mark.parametrize("zero", list(ZERO))
def test_an_unset_switch_logs_nothing_and_a_set_one_changes_no_value(monkeypatch, caplog, zero):
    never_called = _worker(zero)
    plain_result = never_called._forward_maybe_backward(_request(), backward=True)
    off = _worker(zero)
    off_result = off.forward_backward(_request())
    assert _lines(caplog) == []
    monkeypatch.setenv(grad_digest.DIGEST_ENV, "1")
    on = _worker(zero)
    on_result = on.forward_backward(_request())

    assert plain_result["avg_loss"] == off_result["avg_loss"] == on_result["avg_loss"] != 0
    plain, unset, logged = _held(never_called), _held(off), _held(on)
    assert len(plain) == 2 and all(gradient.abs().sum() > 0 for gradient in plain)
    for a, b, c in zip(plain, unset, logged, strict=True):
        assert a.dtype == torch.float32 and _sha(a) == _sha(b) == _sha(c)
    (line,) = _lines(caplog)
    assert _shas(line) == [_sha(gradient) for gradient in plain]
    # The optimizer step consumes the gradient the digest read, and moves the weights as it does unread.
    before = {name: parameter.detach().clone() for name, parameter in on.engine.module.named_parameters()}
    stepped = []
    for worker in (never_called, on):
        worker.engine.step()
        stepped.append({name: parameter.detach() for name, parameter in worker.engine.module.named_parameters()})
    assert all(torch.equal(stepped[0][name], stepped[1][name]) for name in before)
    assert any(not torch.equal(before[name], stepped[1][name]) for name in before)


@require_deepspeed
@pytest.mark.parametrize("zero", list(ZERO))
def test_a_call_logs_one_line_whose_digests_follow_the_request_and_the_weights(monkeypatch, caplog, zero):
    monkeypatch.setenv(grad_digest.DIGEST_ENV, "1")
    first = _worker(zero)
    first.forward_backward(_request())
    _worker(zero).forward_backward(_request())
    relabeled = LABELS.clone()
    relabeled[1, 2] += 0.5
    _worker(zero).forward_backward(_request(relabeled))
    _worker(zero, nudge=0.25).forward_backward(_request())

    same, again, other_label, other_weight = _lines(caplog)
    held = _held(first)
    assert (same["call"], again["call"], same["rank"], same["boundary"]) == (0, 1, 0, True)
    for group, gradient in zip(same["groups"], held, strict=True):
        assert group["sha256"] == _sha(gradient) and group["numel"] == gradient.numel()
        assert (group["dtype"], group["source"]) == ("float32", "host" if zero == "host" else "partition")
        assert (group["name"], group["moe"]) == (None, False)
        assert group["l2"] == float(gradient.double().norm()) and group["max_abs"] == float(gradient.abs().max())
    assert [group["group"] for group in same["groups"]] == [0, 1]
    assert _shas(again) == _shas(same)
    assert all(a != b for a, b in zip(_shas(other_label), _shas(same), strict=True))
    assert _shas(other_weight)[0] != _shas(same)[0]


@require_deepspeed
@pytest.mark.parametrize("zero", list(ZERO))
def test_a_second_call_without_a_step_digests_the_sum_of_both(monkeypatch, caplog, zero):
    monkeypatch.setenv(grad_digest.DIGEST_ENV, "1")
    relabeled = LABELS.flip(0)
    both = _worker(zero)
    both.forward_backward(_request())
    first = _held(both)
    both.forward_backward(_request(relabeled))
    only_second = _worker(zero)
    only_second.forward_backward(_request(relabeled))

    one, two, _ = _lines(caplog)
    assert (one["call"], two["call"]) == (0, 1)
    assert _shas(one) == [_sha(gradient) for gradient in first]
    assert _shas(two) == [_sha(a + b) for a, b in zip(first, _held(only_second), strict=True)]
    assert all(a != b for a, b in zip(_shas(one), _shas(two), strict=True))


def _fake_engine(optimizer):
    return types.SimpleNamespace(optimizer=optimizer, is_gradient_accumulation_boundary=lambda: True)


def _compact(flat: torch.Tensor) -> list:
    """A group's views as ZeRO holds them when every reduction adds into one flat buffer."""
    group = type("Group", (list,), {})(flat.split(3))
    group.flat_partition = flat
    return group


def _optimizer(*groups, host=()):
    """What :func:`grad_digest.log_digest` reads of a ZeRO optimizer: a tensor is a group's flat buffer, a list its
    staged tensors, and ``host`` gradients are the groups' exact sums."""
    groups = [_compact(group) if torch.is_tensor(group) else group for group in groups]
    return types.SimpleNamespace(
        averaged_gradients=dict(enumerate(groups)),
        _host_owned_compact_partitions={index for index, grad in enumerate(host) if grad is not None},
        optimizer=types.SimpleNamespace(param_groups=[dict(name=f"g{i}", moe=i > 0) for i in range(len(groups))]),
        single_partition_of_fp32_groups=[types.SimpleNamespace(grad=grad) for grad in host],
    )


@pytest.mark.parametrize(
    "mode, rank, logs",
    [(None, 0, False), ("", 0, False), ("0", 0, False), ("1", 0, True), ("1", 3, False), ("all", 3, True)],
)
def test_one_selects_rank_zero_and_all_selects_every_rank(monkeypatch, caplog, mode, rank, logs):
    if mode is not None:
        monkeypatch.setenv(grad_digest.DIGEST_ENV, mode)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    grad_digest.log_digest(_fake_engine(_optimizer(torch.ones(3))))
    assert [line["rank"] for line in _lines(caplog)] == [rank] * logs


def test_a_sign_flip_or_one_ulp_changes_the_digest_but_not_the_norm():
    gradient = torch.tensor([1.0, -2.0, 1e-20, 0.5])
    flipped = gradient * torch.tensor([1.0, 1.0, -1.0, 1.0])
    nudged = gradient.clone()
    nudged[2] = torch.nextafter(gradient[2], torch.tensor(1.0))
    assert nudged[2] != gradient[2]
    base, sign, ulp = (grad_digest.digest(tensor) for tensor in (gradient, flipped, nudged))
    assert base["l2"] == sign["l2"] == ulp["l2"] and base["max_abs"] == sign["max_abs"] == ulp["max_abs"] == 2.0
    assert len({base["sha256"], sign["sha256"], ulp["sha256"]}) == 3


def test_a_gradient_that_is_not_finite_reports_it_in_strict_json(monkeypatch, caplog):
    monkeypatch.setenv(grad_digest.DIGEST_ENV, "1")
    gradients = torch.tensor([1.0, float("nan"), 2.0]), torch.tensor([float("-inf"), 3.0])
    grad_digest.log_digest(_fake_engine(_optimizer(*gradients)))
    (message,) = [record.getMessage() for record in caplog.records]
    line = json.loads(message.removeprefix("grad digest: "), parse_constant=pytest.fail)
    assert [(group["l2"], group["max_abs"]) for group in line["groups"]] == [("nan", "nan"), ("inf", "inf")]


def test_a_partition_read_in_chunks_hashes_as_its_bytes(monkeypatch):
    set_seed(0)
    flat = torch.randn(12)
    expected = _sha(flat)
    monkeypatch.setattr(grad_digest, "_CHUNK_BYTES", 20)  # five float32 elements
    sha, sizes = hashlib.sha256(), []
    update = lambda chunk: sizes.append(chunk.nbytes) or sha.update(chunk)  # noqa: E731
    hashed = types.SimpleNamespace(update=update, hexdigest=sha.hexdigest)
    monkeypatch.setattr(grad_digest.hashlib, "sha256", lambda: hashed)
    read = grad_digest.digest(flat)
    assert sizes == [20, 20, 8] and read["sha256"] == expected
    assert (read["numel"], read["dtype"], read["l2"]) == (12, "float32", float(flat.double().norm()))


def test_each_group_is_read_where_zero_holds_it_and_the_device_is_synchronized_first(monkeypatch, caplog):
    monkeypatch.setenv(grad_digest.DIGEST_ENV, "1")
    syncs = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    flat, staged, host = torch.arange(6.0), [torch.ones(2, 2), torch.zeros(3)], torch.full((5,), -3.0)
    # A reduction still pending on the device lands in the partition when the device synchronizes.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: syncs.append(1) or flat.add_(1.0))
    optimizer = _optimizer(flat, staged, None, None, host=[None, None, host, None])
    optimizer.single_partition_of_fp32_groups[3].grad = torch.zeros(4)  # allocated, but not the group's sum
    before = [flat + 1.0, host.clone()]

    grad_digest.log_digest(_fake_engine(optimizer))
    assert len(syncs) == 1
    (line,) = _lines(caplog)
    # Staged tensors may be the optimizer's transformed update: they are not read as the gradient.
    assert [group["source"] for group in line["groups"]] == ["partition", None, "host", None]
    assert _shas(line) == [_sha(flat), None, _sha(host), None]
    assert [(group["name"], group["moe"]) for group in line["groups"]] == [
        ("g0", False),
        ("g1", True),
        ("g2", True),
        ("g3", True),
    ]
    assert line["groups"][1].keys() == line["groups"][3].keys() == {"group", "name", "moe", "source", "sha256"}
    assert torch.equal(flat, before[0]) and torch.equal(host, before[1])
    host.resize_(6)  # the read left the gradient's storage as it was

    # An optimizer without ZeRO's partitions has no groups to digest.
    grad_digest.log_digest(_fake_engine(torch.optim.SGD([torch.nn.Parameter(flat)], lr=1.0)))
    assert _lines(caplog)[1] == dict(call=1, rank=0, boundary=True, groups=[])
    monkeypatch.delenv(grad_digest.DIGEST_ENV)
    grad_digest.log_digest(None)  # off: the engine is not touched
    assert len(syncs) == 2 and len(_lines(caplog)) == 2
