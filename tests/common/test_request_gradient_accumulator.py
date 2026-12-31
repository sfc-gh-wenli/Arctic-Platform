"""``ARCTIC_REQUEST_GRADIENT_ACCUMULATE=host`` on real DeepSpeed ZeRO-2 engines: 8 CPU gloo ranks on two simulated
hosts of 4, expert parallelism 2, so the data-parallel group (8 ranks, 4 per host) and the copies of an expert (4
ranks, 2 per host) are summed on the host first. A head weight tagged as a dense shard over 4 or 8 is exchanged slice
by slice (2 copies, one per host) or not at all (one copy).

One spawn runs every scenario in each rank: an engine built by ``initialize_training_engine`` with the variable set as
a trainer worker has it, then the server's loop (model calls with the accumulation boundary on a request's last call,
then ``step()``). The baseline is the per-call exchange with the FP32 average (``ARCTIC_FP32_GRADIENT_AVERAGE=1``), so
the two differ only in FP32 summation order.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from unittest import mock

import pytest
import torch
from test_deferred_expert_reduce import _coefficients
from test_deferred_expert_reduce import _local_abs_gradients
from test_deferred_expert_reduce import _Net
from test_universal_checkpoint_resize import _ep_ranks
from test_universal_checkpoint_resize import _init

from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_equal

pytestmark = pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")

_ENV = "ARCTIC_REQUEST_GRADIENT_ACCUMULATE"
_WORLD, _EP, _HOST = 8, 2, 4
_COPIES = _WORLD // _EP
_GROUP = f"ep_size_{_EP}"
_DIM = 8
_BUCKET = 200


def _scenario(env, kind="net", requests=(5,), boundary=True, **more):
    """``shard``: the head weight is a dense shard over that expert-parallel size. ``explicit``: auto_drain off and
    ``drain()`` after each request. ``restore``: the optimizer's state saved and loaded between the requests (the
    server restores at engine build or between requests, never inside one), and in the second request the state saved
    again after its first call, as an export would be, which must neither drain nor change anything. ``interrupt``: the call whose backward
    raises once an expert gradient is in a bucket, then ``step()``. ``owner``/``overlap``: the switch combined with
    reduce-to-owner or overlap_comm."""
    scenario = dict(env=env, kind=kind, requests=requests, boundary=boundary)
    defaults = dict(
        shard=None,
        explicit=False,
        restore=False,
        interrupt=None,
        owner=False,
        overlap=False,
        window=None,
        host=_HOST,
        bucket=_BUCKET,
        unused=False,
        fp32grad=False,
        stub=True,
        plant=False,
    )
    return scenario | defaults | more


_SCENARIOS = dict(
    base=_scenario(None),
    host=_scenario("host"),
    two_base=_scenario(None, requests=(5, 3)),
    two_host=_scenario("host", requests=(5, 3)),
    explicit_host=_scenario("host", requests=(5, 3), explicit=True),
    dyadic_base=_scenario(None, kind="dyadic"),
    dyadic_host=_scenario("host", kind="dyadic"),
    # Windows of 37 elements: chunks split across windows, padded segments, slices across window edges.
    window_host=_scenario("host", window=37),
    dyadic_window_host=_scenario("host", kind="dyadic", window=37, shard=4),
    dyadic_shard_base=_scenario(None, kind="dyadic", shard=4),
    # Four hosts of 2, as production: dense summed on the host (2 per host, columns of 4), every expert's 4 copies one
    # per host, exchanged slice by slice.
    host2=_scenario("host", host=2),
    dyadic_host2=_scenario("host", kind="dyadic", host=2),
    # A trainable weight that never gets a gradient (as weights used under no_grad): not refused, stepped as today.
    unused_base=_scenario(None, kind="dyadic", unused=True),
    unused_host=_scenario("host", kind="dyadic", unused=True),
    # Expert terms 1 + 2**-12 (bf16 keeps 1) and -1 in equal numbers: the bf16 path sums them to 0, FP32 keeps 2**-12s.
    precise_base=_scenario(None, kind="precise", requests=(4,)),
    precise_host=_scenario("host", kind="precise", requests=(4,)),
    precise_fp32=_scenario("host", kind="precise", requests=(4,), fp32grad=True),
    precise_fp32_oversized=_scenario("host", kind="precise", requests=(4,), fp32grad=True, bucket=50, host=2),
    fp32_without_accumulator=_scenario(None, requests=(), fp32grad=True),
    # An FP32 expert gradient left behind (as by a failed backward), then a restore between the requests: dropped.
    fp32_restore=_scenario("host", kind="precise", requests=(2, 2), fp32grad=True, restore=True, plant=True),
    # The FP32 switch on rank 0 only: refused on every rank at build, not mixed silently.
    fp32_one_rank=_scenario("host", requests=(), fp32grad="rank0"),
    # A bucket of 50 elements: every expert and dense weight is larger and bypasses the bucket, over two requests.
    oversized_base=_scenario(None, requests=(4, 3), bucket=50),
    oversized_host=_scenario("host", requests=(4, 3), bucket=50),
    oversized_host2=_scenario("host", requests=(4, 3), bucket=50, host=2),
    empty_base=_scenario(None, kind="empty"),
    empty_host=_scenario("host", kind="empty"),
    small_base=_scenario(None, kind="small", requests=(3,)),
    small_host=_scenario("host", kind="small", requests=(3,)),
    shard_base=_scenario(None, shard=4),
    shard_host=_scenario("host", shard=4),
    single_base=_scenario(None, kind="dyadic", shard=8),
    single_host=_scenario("host", kind="dyadic", shard=8),
    restore_base=_scenario(None, requests=(2, 3), restore=True),
    restore_host=_scenario("host", requests=(2, 3), restore=True),
    pending_host=_scenario("host", requests=(3,), boundary=False),
    owner_host=_scenario("host", requests=(), owner=True),
    overlap_host=_scenario("host", requests=(), overlap=True),
    bad_value=_scenario("yes", requests=()),
    # Last: the refused backward leaves its engine unusable.
    fp32_missing=_scenario("host", kind="precise", requests=(2,), fp32grad=True, stub=False),
    interrupt_host=_scenario("host", kind="dyadic", requests=(3, 2), interrupt=3),
)


class _NetWithUnused(_Net):
    """``_Net`` with one more trainable weight that no loss uses."""

    def __init__(self, ep_rank: int, checkpoint: bool):
        super().__init__(ep_rank, checkpoint)
        self.unused = torch.nn.Parameter(torch.full((_DIM, _DIM), 0.5))

    def forward(self, x, coefficients=None, swap=False):
        if coefficients is None:
            return super().forward(x)
        params = {name: param for name, param in self.named_parameters() if name != "unused"}
        loss = sum((param.float() * coefficients[name]).sum() for name, param in params.items())
        return loss, loss.detach()


def _inputs(scenario: dict, engine, call: int, rank: int) -> tuple:
    if scenario["kind"] == "net":
        generator = torch.Generator().manual_seed(1000 * call + rank)
        # Scales from 2**-6 to 2**6: the terms of one sum span more than FP32's 24 bits, so the order shows.
        scale = 2.0 ** ((3 * call + 5 * rank) % 13 - 6)
        return ((torch.randn(5, _DIM, generator=generator) * scale).to(torch.bfloat16),)
    if scenario["kind"] == "precise":
        coefficients = {}
        for name, param in engine.module.named_parameters():
            if ".experts." in name:
                value = 1.0 + 2.0**-12 if (call + rank) % 2 == 0 else -1.0
                coefficients[name] = torch.full(param.shape, value)
            else:
                coefficients[name] = _coefficients("dyadic", call, rank, name, param.shape)
        return torch.zeros(1), coefficients, False
    kind = "dyadic" if scenario["kind"] == "empty" else scenario["kind"]
    coefficients = {}
    for name, param in engine.module.named_parameters():
        coefficients[name] = _coefficients(kind, call, rank, name, param.shape)
        if scenario["kind"] == "empty" and ".experts." in name and (call + rank) % 2 == 0:
            coefficients[name] = torch.zeros(param.shape)  # experts that received no token in this call
    return torch.zeros(1), coefficients, False


def _build(scenario: dict, rank: int):
    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.model.implementations.moe.deepspeed_integration import patch_deepspeed_moe_detection

    model = (_NetWithUnused if scenario["unused"] else _Net)(_ep_ranks(_GROUP)[0], checkpoint=False)
    for block in model.layers:
        for param in block.mlp.experts.parameters():
            param.allreduce = False
            param.group_name = _GROUP
    if scenario["shard"] is not None:
        from arctic_platform.model.implementations.moe.dense_shard import DENSE_SHARD_ATTR

        model.head.weight.allreduce = False
        model.head.weight.group_name = f"ep_size_{scenario['shard']}"
        setattr(model.head.weight, DENSE_SHARD_ATTR, True)
    patch_deepspeed_moe_detection()
    zero = {"stage": 2, "reduce_bucket_size": scenario["bucket"], "allgather_bucket_size": scenario["bucket"]}
    if scenario["overlap"]:
        zero["overlap_comm"] = True
    ds_config = build_deepspeed_config(
        TrainingEngineSpec(dtype="bfloat16", world_size=_WORLD, ds_overrides={"zero_optimization": zero})
    )
    engine, _, _ = initialize_training_engine(
        model,
        ds_config,
        optimizer=OptimizerSettings(name="torch_adamw", lr=1e-3),
        ep_size=_EP,
        mpu=None,
        model_path="",
        rank=rank,
    )
    return engine


def _held(accumulator) -> list:
    """Dtypes of the sums the accumulator holds (staging slots excluded: they hold bytes in flight, not sums)."""
    return sorted({str(t.dtype) for g in accumulator.groups for c in g.chunks for t in c.sums if t is not None})


def _run(scenario: dict, rank: int, phase: list, reduces: list) -> dict:
    from deepspeed.utils import safe_get_full_grad

    from arctic_platform.common import request_gradient_accumulator

    result = dict(error=None, built=False, outputs=[], reduces=reduces, abs={}, log=[], held=[], step_error=None)
    env = {"ARCTIC_FP32_GRADIENT_AVERAGE": "1"} if scenario["env"] is None else {_ENV: scenario["env"]}
    if scenario["owner"]:
        env["ARCTIC_EXPERT_REDUCE_TO_OWNER"] = "1"
    if scenario["fp32grad"] is True or (scenario["fp32grad"] == "rank0" and rank == 0):
        env[request_gradient_accumulator.FP32_GRAD_ENV] = "1"
    handler = logging.Handler()
    handler.emit = lambda record: result["log"].append(record.getMessage())
    module_logger = logging.getLogger(request_gradient_accumulator.__name__)
    module_logger.addHandler(handler)
    module_logger.setLevel(logging.INFO)
    hosts = mock.patch.object(request_gradient_accumulator, "_host_name", lambda: f"host{rank // scenario['host']}")
    try:
        with mock.patch.dict(os.environ, env), hosts:
            names = (
                _ENV,
                "ARCTIC_FP32_GRADIENT_AVERAGE",
                "ARCTIC_EXPERT_REDUCE_TO_OWNER",
                "ARCTIC_EXPERT_WEIGHT_GRAD_FP32",
            )
            for name in names:
                if name not in env:
                    os.environ.pop(name, None)
            try:
                engine = _build(scenario, rank)
            except Exception as e:
                result["error"] = f"{type(e).__name__}: {e}"
                return result
            result["built"] = True
            accumulator = getattr(vars(engine.optimizer).get("step"), "__self__", None)
            installed = isinstance(accumulator, request_gradient_accumulator.RequestGradientAccumulator)
            if installed and scenario["explicit"]:
                accumulator.auto_drain = False
            current = {}
            if scenario["fp32grad"] is True and scenario["stub"]:
                # The FP32 backward's stand-in: the exact gradient (the loss's coefficient), set before DeepSpeed's hook.
                for name, param in engine.module.named_parameters():
                    if ".experts." in name:

                        def stub(grad, param=param, name=name):
                            setattr(param, request_gradient_accumulator.FP32_GRAD_ATTR, current[name].clone())
                            return grad

                        param.register_hook(stub)
            if installed:
                result["stepped"] = 0
                underlying = accumulator._step

                def counting(closure=None):
                    result["stepped"] += 1
                    return underlying(closure)

                accumulator._step = counting
            if installed and scenario["window"] is not None:
                accumulator.window = scenario["window"]
            if installed:
                result["groups"] = [
                    (len(g.ranks), g.host is not None, g.host_size, g.column is not None) for g in accumulator.groups
                ]
            if scenario["interrupt"] is not None:
                names = {id(param): name for name, param in engine.module.named_parameters()}
                bucket_param = engine.optimizer.reduce_independent_p_g_buckets_and_remove_grads

                def interrupting(param, i):
                    bucket_param(param, i)
                    if phase[1] == scenario["interrupt"] and ".experts." in names[id(param)]:
                        raise RuntimeError("interrupted with an expert gradient in a bucket")

                engine.optimizer.reduce_independent_p_g_buckets_and_remove_grads = interrupting
            call = 0
            for number, count in enumerate(scenario["requests"]):
                if scenario["restore"] and number == 1:
                    import torch.distributed as dist

                    phase[:] = ["restore"]
                    if scenario["plant"]:
                        expert = next(p for n, p in engine.module.named_parameters() if ".experts." in n)
                        setattr(expert, request_gradient_accumulator.FP32_GRAD_ATTR, torch.ones(expert.shape))
                    states = [None] * _WORLD  # ZeRO-2 loads the partitions of every rank
                    dist.all_gather_object(states, engine.optimizer.state_dict())
                    engine.optimizer.load_state_dict(states, load_optimizer_states=True)
                    result["left_after_restore"] = sum(
                        hasattr(p, request_gradient_accumulator.FP32_GRAD_ATTR) for p in engine.module.parameters()
                    )
                for index in range(count):
                    if scenario["restore"] and number == 1 and index == 1:
                        phase[:] = ["export"]
                        pending = accumulator.calls if installed else None
                        engine.optimizer.state_dict()
                        result["export"] = (pending, accumulator.calls if installed else None)
                    phase[:] = ["call", call]
                    inputs = _inputs(scenario, engine, call, rank)
                    if len(inputs) > 1:
                        current.update(inputs[1])
                    if scenario["env"] is None and scenario["kind"] == "net":
                        for name, grad in _local_abs_gradients(engine.module, inputs).items():
                            result["abs"][name] = result["abs"].get(name, 0) + grad
                    last = index == count - 1
                    engine.set_gradient_accumulation_boundary(scenario["boundary"] and last)
                    loss, output = engine(*inputs)
                    result["outputs"].append((loss.detach().clone(), output.clone()))
                    try:
                        engine.backward(loss)
                    except RuntimeError as e:
                        result["error"] = f"{type(e).__name__}: {e}"
                        result["before"] = {n: p.detach().clone() for n, p in engine.module.named_parameters()}
                        phase[:] = ["step"]
                        engine.set_gradient_accumulation_boundary(True)  # the step request: DeepSpeed steps only then
                        try:
                            engine.step()
                        except Exception as step_error:
                            result["step_error"] = f"{type(step_error).__name__}: {step_error}"
                        result["after"] = {n: p.detach().clone() for n, p in engine.module.named_parameters()}
                        return result
                    if installed and scenario["explicit"] and last:
                        result.setdefault("before_drain", []).append(accumulator.calls)
                        phase[:] = ["drain", call]
                        accumulator.drain()
                    if installed and not last:
                        result["held"] = _held(accumulator)
                    call += 1
            if len(scenario["requests"]) == 0:
                return result
            phase[:] = ["read"]
            if scenario["boundary"]:
                grads = {n: safe_get_full_grad(p) for n, p in engine.module.named_parameters()}
                result["grads"] = {n: g.clone() for n, g in grads.items() if g is not None}
            result["before"] = {n: p.detach().clone() for n, p in engine.module.named_parameters()}
            phase[:] = ["step"]
            engine.set_gradient_accumulation_boundary(True)
            try:
                engine.step()
            except Exception as e:
                result["step_error"] = f"{type(e).__name__}: {e}"
            result["after"] = {n: p.detach().clone() for n, p in engine.module.named_parameters()}
            if installed:
                result["sums_by_group"] = [
                    (len(g.ranks), sum(t is not None for c in g.chunks for t in c.sums)) for g in accumulator.groups
                ]
    finally:
        module_logger.removeHandler(handler)
    return result


def _rank_main(rank: int, world: int, port: int, root: str) -> None:
    import torch.distributed as dist
    from deepspeed.utils import groups

    torch.set_num_threads(1)
    _init(rank, world, port)
    try:
        for size in (_EP, 4, 8):
            groups._create_expert_and_data_parallel(size)
        phase, results = ["build"], {}
        all_reduce = dist.all_reduce

        def spy(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            members = tuple(range(world)) if group is None else tuple(dist.get_process_group_ranks(group))
            reduces.append((*phase, members, str(tensor.dtype), tensor.numel()))
            return all_reduce(tensor, op=op, group=group, async_op=async_op)

        all_gather = dist.all_gather

        def gather_spy(tensor_list, tensor, group=None, async_op=False):
            members = tuple(range(world)) if group is None else tuple(dist.get_process_group_ranks(group))
            reduces.append((*phase, members, "gather:" + str(tensor.dtype), tensor.numel()))
            return all_gather(tensor_list, tensor, group=group, async_op=async_op)

        with mock.patch.object(dist, "all_reduce", spy), mock.patch.object(dist, "all_gather", gather_spy):
            for name, scenario in _SCENARIOS.items():
                phase[:] = ["build"]
                reduces = []
                results[name] = _run(scenario, rank, phase, reduces)
        ep_rank, _ = _ep_ranks(_GROUP)
        torch.save(dict(ep_rank=ep_rank, results=results), Path(root) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    root = tmp_path_factory.mktemp("request_gradient_accumulator")
    port = reserve_free_port(get_unique_port_number() + 3, span=7)
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        context = torch.multiprocessing.spawn(_rank_main, args=(_WORLD, port, str(root)), nprocs=_WORLD, join=False)
        deadline = time.monotonic() + 300
        try:
            while not context.join(timeout=5):
                assert time.monotonic() < deadline, "the ranks did not finish: a collective is waiting for a peer"
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
    return [torch.load(root / f"rank{rank}.pt", weights_only=False) for rank in range(_WORLD)]


def _is_expert(name: str) -> bool:
    return ".experts." in name


def _peers(rank: int, param: str, shard: int | None) -> list[int]:
    """The ranks whose gradients a parameter's partition sums."""
    if _is_expert(param):
        return [peer for peer in range(_WORLD) if peer % _EP == rank % _EP]
    if shard is not None and param == "head.weight":
        return [peer for peer in range(_WORLD) if peer % shard == rank % shard]
    return list(range(_WORLD))


def _gamma(terms: int) -> float:
    unit = 2.0**-24
    return terms * unit / (1 - terms * unit)


def _assert_within_order_bound(ranks, name: str, baseline: str) -> None:
    """FP32 gradients before ``step()`` against the per-call path's. Both are FP32 sums of the same terms (local
    gradient / 8) in different orders, so they differ by at most 2 gamma(N - 1) times the sum of |term| (N terms)."""
    scenario = _SCENARIOS[name]
    calls = sum(scenario["requests"])
    for rank, record in enumerate(ranks):
        new, old = record["results"][name], record["results"][baseline]
        assert new["error"] is None and old["error"] is None, (new["error"], old["error"])
        for param, grad in new["grads"].items():
            assert grad.dtype == torch.float32
            peers = _peers(rank, param, scenario["shard"])
            total = sum(ranks[peer]["results"][baseline]["abs"][param] for peer in peers) / _WORLD
            bound = 2 * _gamma(len(peers) * calls - 1) * total
            excess = (grad.double() - old["grads"][param].double()).abs() - bound
            assert excess.max() <= 0, f"rank {rank} {param}: {excess.max()} over the bound {bound.max()}"
            assert old["grads"][param].abs().max() > 1e3 * bound.max(), "the bound would pass a missing gradient"


def test_every_rank_logs_the_arrival_line_on_and_off(ranks):
    for record in ranks:
        on = [line for line in record["results"]["host"]["log"] if line.startswith("request gradient accumulator:")]
        off = [line for line in record["results"]["base"]["log"] if line.startswith("request gradient accumulator:")]
        assert len(on) == 1 and "mode=host auto_drain=True dense_ranks=8 expert_copies=4 host_bytes=" in on[0], on
        assert off == [
            "request gradient accumulator: mode=off auto_drain=False dense_ranks=0 expert_copies=0 host_bytes=0"
            " expert_grad_fp32=0"
        ]


def test_groups_are_summed_on_the_host_where_members_share_one(ranks):
    for record in ranks:
        # Sorted by member ranks: the 4 copies of an expert (2 per host), the 8-rank data-parallel group (4 per host).
        assert sorted(record["results"]["host"]["groups"]) == [(4, True, 2, True), (8, True, 4, True)]
        # The dense shard over 4: 2 copies, one per host, exchanged slice by slice.
        assert (2, False, 1, False) in record["results"]["shard_host"]["groups"]
        # Four hosts of 2: the expert copies one per host (slice by slice), dense 2 per host with columns of 4.
        assert sorted(record["results"]["host2"]["groups"]) == [(4, False, 1, False), (8, True, 2, True)]


@pytest.mark.parametrize(
    "name,baseline",
    [("host", "base"), ("two_host", "two_base"), ("explicit_host", "two_base"), ("shard_host", "shard_base")],
)
def test_forward_is_unchanged_on_every_call(ranks, name, baseline):
    for record in ranks:
        new, old = record["results"][name]["outputs"], record["results"][baseline]["outputs"]
        assert len(new) == len(old) == sum(_SCENARIOS[name]["requests"])
        for call, ((loss, output), (old_loss, old_output)) in enumerate(zip(new, old)):
            torch_assert_equal(loss, old_loss, msg=f"loss of call {call}")
            torch_assert_equal(output, old_output, msg=f"output of call {call}")


@pytest.mark.parametrize(
    "name,baseline",
    [
        ("host", "base"),
        ("two_host", "two_base"),
        ("shard_host", "shard_base"),
        ("restore_host", "restore_base"),
        ("window_host", "base"),
        ("host2", "base"),
        ("oversized_host", "oversized_base"),
        ("oversized_host2", "oversized_base"),
    ],
)
def test_partitions_match_the_per_call_exchange_within_the_fp32_order_bound(ranks, name, baseline):
    _assert_within_order_bound(ranks, name, baseline)
    reordered = 0
    for record in ranks:
        new, old = record["results"][name], record["results"][baseline]
        assert new["step_error"] is None, new["step_error"]
        reordered += sum(int((grad != old["grads"][param]).sum()) for param, grad in new["grads"].items())
        for param, weight in new["after"].items():
            assert not torch.equal(weight, new["before"][param]), f"{param} was not trained"
    assert reordered > 0, "no element differs: these inputs sum exactly in FP32, so the bound was not exercised"


def test_two_requests_then_one_step_keep_both_requests(ranks):
    """One optimizer boundary per step across two drains: the first request's gradients survive the second."""
    _assert_within_order_bound(ranks, "two_host", "two_base")
    for record in ranks:
        two, one = record["results"]["two_host"], record["results"]["host"]
        assert any(
            not torch.equal(two["grads"][p], one["grads"][p]) for p in two["grads"]
        ), "the second request added nothing"


def test_explicit_drain_gives_the_same_bits_as_the_automatic_one(ranks):
    for record in ranks:
        explicit, auto = record["results"]["explicit_host"], record["results"]["two_host"]
        for param, grad in explicit["grads"].items():
            torch_assert_equal(grad, auto["grads"][param], msg=param)
            torch_assert_equal(explicit["after"][param], auto["after"][param], msg=param)


@pytest.mark.parametrize(
    "name,baseline",
    [
        ("dyadic_host", "dyadic_base"),
        ("empty_host", "empty_base"),
        ("single_host", "single_base"),
        ("dyadic_window_host", "dyadic_shard_base"),
        ("dyadic_host2", "dyadic_base"),
        ("unused_host", "unused_base"),
    ],
)
def test_exactly_summable_gradients_give_identical_partitions_and_weights(ranks, name, baseline):
    """Eighths in [-1, 1] sum exactly in FP32 in any order, so the two paths agree bit for bit; ``empty``: experts
    with no token in some calls; ``single``: a parameter with one copy."""
    shard = _SCENARIOS[name]["shard"]
    for rank, record in enumerate(ranks):
        new, old = record["results"][name], record["results"][baseline]
        assert new["error"] is None and new["step_error"] is None, (new["error"], new["step_error"])
        for param, grad in new["grads"].items():
            torch_assert_equal(grad, old["grads"][param], msg=f"rank {rank} {param}")
            torch_assert_equal(new["after"][param], old["after"][param], msg=f"rank {rank} {param}")
            if name == "dyadic_host":
                expected = sum(
                    _coefficients("dyadic", call, peer, param, grad.shape).double()
                    for call in range(5)
                    for peer in _peers(rank, param, shard)
                )
                torch_assert_equal(grad.double(), expected / _WORLD, msg=f"rank {rank} {param}")


def test_a_parameter_with_one_copy_gets_no_host_sums(ranks):
    for record in ranks:
        sums = dict(record["results"]["single_host"]["sums_by_group"])
        assert sums[1] == 0, sums


def test_a_term_bf16_cannot_hold_beside_the_running_sum_survives(ranks):
    for rank, record in enumerate(ranks):
        result = record["results"]["small_host"]
        assert result["error"] is None, result["error"]
        for param, grad in result["grads"].items():
            copies = len(_peers(rank, param, None))
            index = torch.arange(grad.numel())
            # Per contributing rank: 1 + 2**-20 on even elements, 256 + 1 - 256 on odd ones.
            expected = torch.where(index % 2 == 0, 1.0 + 2.0**-20, 1.0).double() * copies / _WORLD
            torch_assert_equal(grad.double().flatten(), expected, msg=f"rank {rank} {param}")


@pytest.mark.parametrize("name", ["host", "small_host", "shard_host"])
def test_sums_held_between_calls_are_fp32(ranks, name):
    for record in ranks:
        assert record["results"][name]["held"] == ["torch.float32"], record["results"][name]["held"]


@pytest.mark.parametrize("name", ["two_host", "oversized_host", "oversized_host2", "explicit_host"])
def test_no_call_but_a_request_s_last_all_reduces_beyond_a_host(ranks, name):
    """Calls other than a request's last exchange only among ranks of one host (the gloo stand-in for the
    reduce-scatter is an all-reduce over the host's members, plus their int64 check); the drain crosses hosts."""
    scenario = _SCENARIOS[name]
    requests = scenario["requests"]
    lasts = {sum(requests[: i + 1]) - 1 for i in range(len(requests))}

    def one_host(members):
        return len({member // scenario["host"] for member in members}) == 1

    for record in ranks:
        entries = [e for e in record["results"][name]["reduces"] if e[0] in ("call", "drain")]
        inside = [e for e in entries if e[0] == "call" and (scenario["explicit"] or e[1] not in lasts)]
        assert inside and all(one_host(e[2]) for e in inside), sorted({e[2] for e in inside if not one_host(e[2])})
        assert {e[3] for e in inside} == {"torch.float32", "torch.int64"}, "a gather or another dtype in a call"
        drained = [e for e in entries if (e[0] == "drain" or e[1] in lasts) and not one_host(e[2])]
        assert drained and {e[3] for e in drained} >= {"torch.float32"}, "the drain exchanged nothing across hosts"


def test_explicit_drain_finds_every_call_of_the_request_undrained(ranks):
    for record in ranks:
        assert record["results"]["explicit_host"]["before_drain"] == list(_SCENARIOS["explicit_host"]["requests"])


def test_step_without_a_drain_raises_and_leaves_the_weights(ranks):
    for record in ranks:
        result = record["results"]["pending_host"]
        assert result["step_error"] is not None and "not drained" in result["step_error"], result["step_error"]
        assert result["stepped"] == 0, "the underlying optimizer step ran over undrained gradients"
        for param, weight in result["after"].items():
            torch_assert_equal(weight, result["before"][param], msg=param)


def test_step_after_an_interrupted_backward_raises_and_leaves_the_weights(ranks):
    for record in ranks:
        result = record["results"]["interrupt_host"]
        assert "interrupted" in (result["error"] or ""), result["error"]
        assert "not drained" in (result["step_error"] or ""), result["step_error"]
        assert result["stepped"] == 0, "the underlying optimizer step ran over the failed request"
        for param, weight in result["after"].items():
            torch_assert_equal(weight, result["before"][param], msg=param)


@pytest.mark.parametrize(
    "name,text",
    [
        ("owner_host", "ARCTIC_EXPERT_REDUCE_TO_OWNER"),
        ("overlap_host", "overlap_comm"),
        ("bad_value", "must be unset or"),
    ],
)
def test_refused_combinations_fail_the_engine_build(ranks, name, text):
    for record in ranks:
        result = record["results"][name]
        assert not result["built"] and text in (result["error"] or ""), result["error"]


def test_an_export_inside_a_request_neither_drains_nor_runs_a_collective(ranks):
    for record in ranks:
        result = record["results"]["restore_host"]
        assert result["export"] == (1, 1), result["export"]
        assert not [entry for entry in result["reduces"] if entry[0] == "export"]


def test_a_weight_that_never_gets_a_gradient_is_stepped_as_on_the_per_call_path(ranks):
    for record in ranks:
        new, old = record["results"]["unused_host"], record["results"]["unused_base"]
        assert new["error"] is None and new["step_error"] is None, (new["error"], new["step_error"])
        # Weight decay alone moves it below bf16's resolution here: the check is equality with the per-call path.
        torch_assert_equal(new["after"]["unused"], old["after"]["unused"], msg="unused")
        assert "unused" not in new["grads"] or not new["grads"]["unused"].any()


def _precise_expected(rank: int, param: str, shape, fp32: bool) -> torch.Tensor:
    """The partition of a "precise" run: expert terms summed exactly (FP32) or as bf16 rounded them."""
    total = torch.zeros(shape, dtype=torch.float64)
    for call in range(4):
        for peer in _peers(rank, param, None):
            if ".experts." in param:
                value = 1.0 + 2.0**-12 if (call + peer) % 2 == 0 else -1.0
                total += (value if fp32 else float(torch.tensor(value).to(torch.bfloat16))) / _WORLD
            else:
                total += _coefficients("dyadic", call, peer, param, shape).double() / _WORLD
    return total


@pytest.mark.parametrize(
    "name,fp32",
    [
        ("precise_base", False),
        ("precise_host", False),
        ("precise_fp32", True),
        ("precise_fp32_oversized", True),
        ("fp32_restore", True),
    ],
)
def test_fp32_expert_gradients_keep_what_bf16_drops(ranks, name, fp32):
    for rank, record in enumerate(ranks):
        result = record["results"][name]
        assert result["error"] is None and result["step_error"] is None, (result["error"], result["step_error"])
        for param, grad in result["grads"].items():
            expected = _precise_expected(rank, param, grad.shape, fp32)
            torch_assert_equal(grad.double(), expected, msg=f"rank {rank} {param}")
            if ".experts." in param:
                assert bool(expected.abs().min() > 0) == fp32, "the experts' terms should vanish only on the bf16 path"


def test_fp32_expert_gradients_are_refused_without_the_accumulator_or_the_tensor(ranks):
    for record in ranks:
        without = record["results"]["fp32_without_accumulator"]
        assert not without["built"] and "ARCTIC_REQUEST_GRADIENT_ACCUMULATE=host" in (without["error"] or "")
        missing = record["results"]["fp32_missing"]
        assert "without its FP32 gradient" in (missing["error"] or ""), missing["error"]


def test_the_fp32_switch_set_on_some_ranks_only_is_refused_on_every_rank(ranks):
    for record in ranks:
        result = record["results"]["fp32_one_rank"]
        assert not result["built"], "an engine built with the FP32 switch on one rank only"
        assert "set alike on every rank; it is 1 on ranks [0] only" in (result["error"] or ""), result["error"]


def test_a_restore_drops_fp32_expert_gradients_a_failed_backward_left_behind(ranks):
    """A stale FP32 tensor must not outlive a restore: a later backward that failed to produce one would otherwise
    have it taken silently in place of raising."""
    for record in ranks:
        assert record["results"]["fp32_restore"]["left_after_restore"] == 0
