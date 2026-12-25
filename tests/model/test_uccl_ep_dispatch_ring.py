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

"""EP32 EFA rings: the default dispatch and combine configs, with CPU tensors and a stand-in for the uccl runtime."""

import logging
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

INT32_MAX = (1 << 31) - 1


class _Config:
    def __init__(self, num_sms, nvl_send, nvl_recv, rdma_send, rdma_recv):
        self.num_sms = num_sms
        self.nvl_send = nvl_send
        self.nvl_recv = nvl_recv
        self.slots = rdma_recv
        self.send = rdma_send

    def get_rdma_buffer_size_hint(self, hidden_bytes, num_ranks):
        # Normal-mode uccl::Config hint with eight NVL peers.
        size = (self.num_sms // 2) * (num_ranks // 8) * (144 + self.slots * (2 * hidden_bytes + 4144))
        return (size + 127) // 128 * 128


RING_ENV = "ARCTIC_EP32_EFA_COMBINE_RING"
PREVIOUS_EP32_EFA, RING_EP32_EFA = (1, 288, 8, 512), (1, 288, 64, 1024)


def _numbers(config):
    return config.nvl_send, config.nvl_recv, config.send, config.slots


def _buffer(monkeypatch, num_ranks=32, efa=True, ring=None):
    if ring is None:
        monkeypatch.delenv(RING_ENV, raising=False)
    else:
        monkeypatch.setenv(RING_ENV, ring)
    distributed = Path(__file__).resolve().parents[2] / "arctic_platform/model/implementations/moe/distributed"
    monkeypatch.syspath_prepend(str(distributed))
    ep = SimpleNamespace(Config=_Config, EventHandle=object)
    with patch.dict(sys.modules, {"uccl": SimpleNamespace(ep=ep), "uccl.ep": ep}):
        buffer_type = import_module("uccl_ep").Buffer
    # A process that has not read the switch yet.
    monkeypatch.setitem(buffer_type.get_combine_config.__globals__, "_ep32_efa_combine_ring_on", None)
    monkeypatch.setitem(buffer_type.get_combine_config.__globals__, "_ep32_efa_combine_ring_logged", False)
    monkeypatch.setattr(buffer_type, "_is_efa", staticmethod(lambda: efa))
    buffer = object.__new__(buffer_type)
    buffer.group_size = num_ranks
    buffer.proxies = []
    buffer.runtime = Mock()
    buffer.runtime.get_num_rdma_ranks.return_value = 4
    buffer._ll_compute_stream_ptr = lambda device: 0
    buffer.get_comm_stream = lambda: None
    return buffer


def _combine_config(buffer, hidden=4096):
    rows = torch.empty((0, hidden), dtype=torch.bfloat16)
    buffer.combine(rows, handle=(rows,) * 12)
    return next(arg for arg in buffer.runtime.internode_combine.call_args.args if isinstance(arg, _Config))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_ep32_efa_dispatch_ring_holds_a_channels_stream(monkeypatch, dtype):
    buffer = _buffer(monkeypatch)

    def dispatch(hidden):
        rows = torch.empty((0, hidden), dtype=dtype)
        x = (rows, torch.empty((0, hidden // 128))) if rows.element_size() == 1 else rows
        handle = (rows,) * 7 + (0, 0) + (rows,) * 3
        buffer.dispatch(x, handle=handle)
        config = next(arg for arg in buffer.runtime.internode_dispatch.call_args.args if isinstance(arg, _Config))
        assert config.get_rdma_buffer_size_hint(2 * hidden, 32) <= INT32_MAX
        return config

    narrow = dispatch(4096)
    # 1,024 rows per SM per rank fit without wrapping, and a full ring spans at most 16 EFA tail updates.
    assert narrow.slots * (narrow.num_sms // 2) >= 1024 * narrow.num_sms
    assert narrow.slots % narrow.send == 0 and narrow.slots // narrow.send <= 16
    dispatch(7168)


def test_ep32_efa_combine_ring_switch_writes_many_rows_inside_a_16_write_ring(monkeypatch):
    buffer = _buffer(monkeypatch, ring="1")
    config = _combine_config(buffer)
    assert _numbers(config) == RING_EP32_EFA and config.num_sms == 20
    hosts, forwarder_warps, rows_per_channel_host = 4, 16, 1637
    # uccl's combine launch: nvl_recv splits over the hosts and each share exceeds a chunk; a chunk feeds every warp.
    assert config.nvl_recv % hosts == 0 and config.nvl_recv // hosts > max(config.send, config.nvl_send)
    assert forwarder_warps // hosts <= config.send <= config.slots // 2
    # The EFA tail update: its count rides in 8 bits, and a full ring stays within its 16 sequence numbers.
    assert config.send <= 255
    assert config.slots % config.send == 0 and config.slots // config.send <= 16
    # A 1,637-row stream to one host wraps the ring at most once, where 512 slots took four ring-fulls.
    assert -(-rows_per_channel_host // config.slots) <= 2
    assert config.get_rdma_buffer_size_hint(2 * 4096, 32) <= INT32_MAX
    # Past int32 bytes (hidden 7168 at 32 SMs) combine keeps the previous ring, which fits.
    monkeypatch.setattr(type(buffer), "num_sms", 32)
    fallback = _combine_config(buffer, 7168)
    assert _numbers(fallback) == PREVIOUS_EP32_EFA
    assert fallback.get_rdma_buffer_size_hint(2 * 7168, 32) <= INT32_MAX


# (ranks, EFA) -> the (nvl_send, nvl_recv, rdma_send, rdma_recv) handed to Config before EP32 EFA combine branched.
_PREVIOUS_COMBINE_CONFIGS = {
    (2, True): (10, 256, 6, 128),
    (4, True): (9, 256, 6, 128),
    (8, True): (4, 256, 6, 128),
    (16, True): (4, 288, 12, 512),
    (24, True): (1, 288, 8, 128),
    (32, True): PREVIOUS_EP32_EFA,
    (64, True): (1, 288, 20, 128),
    (128, True): (1, 560, 12, 128),
    (144, True): (2, 720, 8, 128),
    (160, True): (2, 720, 8, 128),
    (2, False): (10, 256, 6, 128),
    (4, False): (9, 256, 6, 128),
    (8, False): (4, 256, 6, 128),
    (16, False): (4, 288, 12, 128),
    (24, False): (1, 288, 8, 128),
    (32, False): (1, 288, 8, 128),
    (64, False): (1, 288, 20, 128),
    (128, False): (1, 560, 12, 128),
    (144, False): (2, 720, 8, 128),
    (160, False): (2, 720, 8, 128),
}


@pytest.mark.parametrize("ring", [None, "", "0"])
@pytest.mark.parametrize("case", sorted(_PREVIOUS_COMBINE_CONFIGS))
def test_combine_config_with_the_switch_off_is_the_previous_one(monkeypatch, caplog, case, ring):
    with caplog.at_level(logging.DEBUG):
        config = _combine_config(_buffer(monkeypatch, *case, ring=ring))
    assert _numbers(config) == _PREVIOUS_COMBINE_CONFIGS[case]
    assert config.num_sms == 20
    assert RING_ENV not in caplog.text


@pytest.mark.parametrize("case", sorted(set(_PREVIOUS_COMBINE_CONFIGS) - {(32, True)}))
def test_combine_ring_switch_leaves_other_cases_unchanged(monkeypatch, caplog, case):
    with caplog.at_level(logging.DEBUG):
        config = _combine_config(_buffer(monkeypatch, *case, ring="1"))
    assert _numbers(config) == _PREVIOUS_COMBINE_CONFIGS[case]
    assert RING_ENV not in caplog.text


def test_combine_ring_switch_is_read_once_per_process(monkeypatch):
    buffer = _buffer(monkeypatch, ring="1")
    sized = type(buffer).get_combine_config(32, 2 * 4096)
    monkeypatch.setenv(RING_ENV, "0")
    assert _numbers(_combine_config(buffer)) == _numbers(sized) == RING_EP32_EFA
    monkeypatch.setenv(RING_ENV, "typo")
    assert _numbers(_combine_config(buffer)) == RING_EP32_EFA
    # A new process reads its own environment.
    monkeypatch.setitem(type(buffer).get_combine_config.__globals__, "_ep32_efa_combine_ring_on", None)
    monkeypatch.setenv(RING_ENV, "0")
    assert _numbers(_combine_config(buffer)) == PREVIOUS_EP32_EFA
    monkeypatch.setenv(RING_ENV, "1")
    assert _numbers(_combine_config(buffer)) == PREVIOUS_EP32_EFA


@pytest.mark.parametrize("value", ["true", "on", "2", " 1", "1 "])
def test_combine_ring_switch_refuses_an_unknown_value(monkeypatch, value):
    buffer = _buffer(monkeypatch, ring=value)
    for _ in range(2):
        with pytest.raises(ValueError, match=RING_ENV):
            _combine_config(buffer)
    # The switch does not apply outside EP32 on EFA, so it is not read there.
    assert _numbers(_combine_config(_buffer(monkeypatch, 16, ring=value))) == _PREVIOUS_COMBINE_CONFIGS[(16, True)]


@pytest.mark.parametrize(
    "num_sms, hidden, numbers, fallback",
    [
        (20, 4096, RING_EP32_EFA, "not applied"),
        (32, 4096, RING_EP32_EFA, "not applied"),
        (32, 7168, PREVIOUS_EP32_EFA, "applied"),
    ],
)
def test_combine_ring_switch_logs_once_at_first_use(monkeypatch, caplog, num_sms, hidden, numbers, fallback):
    def lines():
        return [record for record in caplog.records if RING_ENV in record.getMessage()]

    with caplog.at_level(logging.DEBUG):
        buffer = _buffer(monkeypatch, ring="1")
        monkeypatch.setattr(type(buffer), "num_sms", num_sms)
        assert not lines()
        # Buffer sizing is the first use.
        assert _numbers(type(buffer).get_combine_config(32, 2 * hidden)) == numbers
        (line,) = lines()
        for _ in range(3):
            assert _numbers(_combine_config(buffer, hidden)) == numbers
        assert lines() == [line]
    assert line.levelno == logging.WARNING
    assert str(numbers) in line.getMessage() and line.getMessage().endswith(f"int32 fallback {fallback}")
