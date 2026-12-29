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
"""CPU tests of which staging buffers activation offload keeps between model calls. Plain memory stands in for pinned."""

from __future__ import annotations

import pytest
import torch

from arctic_platform.model.implementations.gpu.activation_offload import ActivationOffloadManager

BUCKET = 1 << 20
TENSORS = 3


@pytest.fixture
def manager(monkeypatch):
    real_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: real_empty(*args, **kwargs))
    monkeypatch.setattr(ActivationOffloadManager, "_eligible", lambda self, tensor: True)
    manager = ActivationOffloadManager()
    manager.configure(keep_last_n=0, use_streams=False, pin_memory_bucket_size_mib=1)
    return manager


def _call(manager, buckets: int) -> int:
    """One forward and backward that offload TENSORS tensors of ``buckets`` buckets. Returns the new allocations."""
    before = manager.stats.pinned_allocations
    with manager.step_hooks():
        saved = [manager.pack(torch.full((buckets * BUCKET,), i, dtype=torch.uint8)) for i in range(TENSORS)]
    for i in reversed(range(TENSORS)):
        assert (manager.unpack(saved[i]) == i).all()
    return manager.stats.pinned_allocations - before


def _cached(manager) -> list[int]:
    return sorted(entry.capacity_bytes // BUCKET for entry in manager.pinned_cache.fifo_entries)


def test_a_call_reuses_the_buffer_the_same_call_just_allocated(manager):
    for buckets in (3, 1, 2):
        _call(manager, buckets)
    assert _call(manager, 2) == 1  # the automatic cap shrank and dropped a larger buffer
    assert _call(manager, 2) == 0


def test_starting_a_forward_keeps_every_cached_buffer(manager):
    for buckets in (4, 3, 3, 3, 2, 2, 2):
        _call(manager, buckets)
        cached = _cached(manager)
        manager.reset_pending()
        assert _cached(manager) == cached, f"the forward after a call of {buckets} buckets dropped buffers"


def test_slots_dropped_by_a_forward_are_still_finalized(manager):
    """A forward whose backward never ran: its buffers go back to the cache and the step is closed."""
    with manager.step_hooks():
        for _ in range(TENSORS):
            manager.pack(torch.zeros(2 * BUCKET, dtype=torch.uint8))
    manager.reset_pending()
    assert manager.stats.stale_slots_dropped == TENSORS
    assert _cached(manager) == [2] * TENSORS
    assert manager.pinned_cache.auto_max_size_bytes == 2 * BUCKET * TENSORS
    assert _call(manager, 2) == 0
