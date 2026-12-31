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
"""``begin_packed_call`` / ``finish_packed_call`` give the forward inputs, loss and gradient of one ``run_pipeline``."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import arctic_platform.rl.processors as processors
from arctic_platform.rl.processors import functional
from arctic_platform.rl.processors import packed_reduction

LOSS = "_packed_call_split_loss"
POST = "_packed_call_split_post"
LOGITS_POST = "_packed_call_split_logits_post"
LOGITS_LOSS = "_packed_call_split_logits_loss"


@processors.register_post_processor(POST)
def _post(outputs, batch, meta, device):
    return {"logprobs": outputs["logits"].log_softmax(-1).gather(-1, batch["labels"][..., None])[..., 0]}


@processors.register_loss_fn(
    LOSS,
    packed_loss_reduction=lambda mbs, _config, _name: packed_reduction.local_mean_packed_loss_reduction([1.0]),
)
def _loss(outputs, batch, meta, config, device):
    loss = -(outputs["logprobs"].squeeze(0) * meta["loss_mask"] * meta["logprobs"].detach().squeeze(0)).sum()
    return loss * config["weight"], {"tokens": meta["loss_mask"].sum()}


@processors.register_post_processor(LOGITS_POST)
def _logits_post(outputs, batch, meta, device):
    return {"logits": outputs["logits"] * 2}


@processors.register_loss_fn(
    LOGITS_LOSS,
    packed_loss_reduction=lambda mbs, _config, _name: packed_reduction.local_mean_packed_loss_reduction([1.0]),
)
def _logits_loss(outputs, batch, meta, config, device):
    return outputs["logits"].sum() * config["weight"], {}


class _Engine:
    global_rank = 0

    def __init__(self, weight):
        self.weight, self.seen = torch.nn.Parameter(weight.clone()), None

    def train(self):
        pass

    def __call__(self, **kwargs):
        self.seen = kwargs
        return {"logits": self.weight[kwargs["input_ids"]]}


def _inputs():
    ids = torch.tensor([[1, 2, 3, 0, 2]])
    batch = {"input_ids": ids, "position_ids": torch.arange(5)[None], "labels": ids.roll(-1, 1), "use_cache": False}
    meta = {
        "loss_mask": torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0]),
        "cu_seqlens": torch.tensor([0, 3, 5]),
        "calculate_entropy": True,
        "actor_config": {"entropy_coeff": 0.0},
    }
    return batch, meta, {"loss_fn": LOSS, "post": [POST], "config": {"weight": 0.37}}


@pytest.mark.parametrize("loss, post", [(LOSS, POST), (LOGITS_LOSS, LOGITS_POST)])  # the second returns only logits
def test_the_split_call_matches_run_pipeline_bit_for_bit(loss, post):
    weight = torch.randn(4, 7, generator=torch.Generator().manual_seed(0))
    batch, meta, processing = _inputs()
    processing.update(loss_fn=loss, post=[post])
    loss_object = processors.resolve_loss(loss)

    whole = _Engine(weight)
    expected = processors.run_pipeline(
        whole, (), batch, meta, processing, "cpu", backward="loss_only", pack=False, return_tensors=True,
        loss_object=loss_object,
    )
    expected["loss_tensor"].backward()

    split = _Engine(weight)
    call = processors.begin_packed_call(batch, meta, processing, loss_object=loss_object)
    result = processors.finish_packed_call(
        split(**call.fwd_kwargs), call, processing, "cpu", loss_object=loss_object
    )
    result["loss_tensor"].backward()

    assert split.seen.keys() == whole.seen.keys()
    assert all(split.seen[key] is whole.seen[key] or split.seen[key] == whole.seen[key] for key in whole.seen)
    assert torch.equal(result["loss_tensor"], expected["loss_tensor"])
    assert result["avg_loss"] == expected["avg_loss"] and result["metrics"] == expected["metrics"]
    assert result["batch"].keys() == expected["batch"].keys() != set()
    assert all(torch.equal(result["batch"][key], expected["batch"][key]) for key in expected["batch"])
    assert torch.equal(split.weight.grad, whole.weight.grad)


def test_a_window_that_is_not_packed_is_refused():
    batch, meta, processing = _inputs()
    del meta["cu_seqlens"]
    with pytest.raises(ValueError, match="cu_seqlens"):
        processors.begin_packed_call(batch, meta, processing, loss_object=processors.resolve_loss(LOSS))


@pytest.mark.parametrize("change", [lambda p: p.pop("loss_fn"), lambda p: p.update(loss_fn=None)])
def test_the_split_call_names_a_missing_loss_like_run_pipeline(change):
    batch, meta, processing = _inputs()
    loss_object = processors.resolve_loss(LOSS)
    change(processing)
    messages = []
    engine, kwargs = _Engine(torch.ones(4, 7)), dict(backward="loss_only", pack=False, loss_object=loss_object)
    for call in (
        lambda: processors.run_pipeline(engine, (), batch, meta, processing, "cpu", **kwargs),
        lambda: processors.begin_packed_call(batch, meta, processing, loss_object=loss_object),
    ):
        with pytest.raises(ValueError, match="loss_fn") as error:
            call()
        messages.append(str(error.value))
    assert messages[0] == messages[1]


def _loss_rank(rank, store):
    """Ranks 2 and 3 compute the loss; ranks 0 and 1 never call it, as the earlier stages of a split model."""
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=4, timeout=timedelta(seconds=15)
    )
    try:
        last = dist.new_group([2, 3])
        if rank < 2:
            return
        functional._get_sequence_parallel_group = lambda: None
        functional.set_loss_group(last)
        ones, mask = torch.ones(1, 4), torch.ones(1, 4, dtype=torch.bool)
        reduce = functional.agg_loss
        assert reduce(ones, ~mask, "token-mean", batch_num_tokens=0).item() == 0.0
        with pytest.raises(ValueError, match="at least one rank"):  # rank 3 alone has tokens; rank 2 must hear of it
            reduce(ones, mask & (rank == 3), "token-mean", batch_num_tokens=0)
        # Two ranks with one prompt each: a mean of 1 per prompt, over 2 prompts, times dp_size 2.
        prompt = reduce(ones, mask, "prompt-mean", dp_size=2, prompt_group_ids=torch.zeros(1))
        assert prompt.item() == 1.0
        pre, kept = torch.tensor(4.0), torch.tensor(4.0 if rank == 2 else 2.0)
        mass = {f"ratio_mask_{sign}_{name}_mass_sum": value for sign in ("pos", "neg")
                for name, value in (("pre", pre), ("kept", kept))}
        scaled, _ = functional._rebalance_ratio_mask_mass(ones, mass)
        assert torch.equal(scaled, ones * (8.0 / 6.0))
    finally:
        dist.destroy_process_group()


def test_the_loss_reduces_over_the_ranks_that_compute_it(tmp_path):
    mp.spawn(_loss_rank, args=(tmp_path / "store",), nprocs=4)
