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
"""Static expert placement for expert parallelism (EPLB-style, after prime-rl's ``expert_placement.py``).

EP shards each MoE layer's experts contiguously: EP rank ``r`` owns the physical slots ``[r * L, (r + 1) * L)``
(``L = E / ep``), and the dispatch backends and both replica planners (``expert_replicas.py``, ``ultraep_replicas.py``)
take that owner layout as given. A placement relabels which logical expert each slot holds, ``perm[slot] = logical
expert``, so that every node and rank receives about the same routed load. Only the dispatch target changes:

- the router (scores, top-k, routing weights, ``expert_bias``) and the ``tokens_per_expert`` buffer (router metrics,
  load-balancing bias) stay in logical ids;
- ``MoE`` maps the router's choices and per-expert counts to slots (``MoE._to_expert_slots``) before any replica
  planner and the dispatch, so those see contiguous owners in slot space, and combine returns rows to their tokens
  as before;
- the loader moves the expert rows into slot order once, right after the checkpoint load and before DeepSpeed builds
  its ZeRO partitions (one all-to-all over the EP group per tensor), so gradients and optimizer state are in slot
  order too;
- every export of EP-sharded expert tensors gathers them back into logical order (``cat_expert_shards``,
  ``expert_export_rows``). Resumable checkpoints keep slot order and resume only under the same placement.

The placement is the job's ``loader_options.expert_placement``: a JSON file path, the JSON itself, or the parsed
object: ``{"ep_size": ep, "gpus_per_node": g
(optional), "layers": {"<decoder layer index>": perm, ...}}``, fitted offline from router histograms (DSS
``debug.router_tokens_per_expert``). Layers the file omits keep the contiguous placement; a listed layer that is not a
``MoE`` layer of the model is an error. With ``gpus_per_node`` the loader checks that EP rank ``r`` sits on node
``r // gpus_per_node``, the layout a node-balanced placement was fitted for.
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
import zlib
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from arctic_platform.model.parallel.stages import current_layout

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# Set on every placed expert tensor (and expert LoRA factor): logical expert id -> slot, on the CPU, for the exports.
_SLOT_ATTR = "_arl_expert_slot"


# The job's ``loader_options.expert_placement`` (``runtime_options.apply_moe_runtime_options``); None: contiguous.
_configured: str | dict | None = None


def configure_from_options(value: str | dict | None) -> None:
    """Set this process's placement from the job's loader options; None keeps the contiguous placement."""
    global _configured
    _configured = value


def placement_value() -> str | dict | None:
    """The placement this process applies: the configured one, else None."""
    return _configured


# V > 1: this process's one-host expert group stands for the group of V hosts (``configure_virtual_hosts``).
_virtual_hosts = 1


def configure_virtual_hosts(virtual_hosts: int) -> None:
    """Make every MoE layer that ``apply_expert_placement`` sees next reproduce an expert group of ``virtual_hosts``
    times its ranks: the slot order here and the exchange's fold (``MoE.set_virtual_hosts``). 1 turns it off."""
    global _virtual_hosts
    if virtual_hosts < 1:
        raise ValueError(f"virtual_hosts must be at least 1, got {virtual_hosts}")
    _virtual_hosts = virtual_hosts


def virtual_host_slots(num_experts: int, ep_size: int, virtual_hosts: int) -> list[int]:
    """``out[slot]`` = the slot in the group of ``ep_size * virtual_hosts`` ranks: rank ``g`` holds, in order, the
    slots of that group's ranks ``g, g + ep_size, g + 2 * ep_size, ...``"""
    per_rank, rest = divmod(num_experts, ep_size * virtual_hosts)
    if rest:
        raise ValueError(f"{num_experts} experts do not split over {virtual_hosts} x {ep_size} ranks")
    return [
        (host * ep_size + rank) * per_rank + expert
        for rank in range(ep_size)
        for host in range(virtual_hosts)
        for expert in range(per_rank)
    ]


def read_placement(value: str | dict) -> dict:
    """The placement object of ``value``: a JSON file path, the JSON text, or the object itself."""
    if isinstance(value, dict):
        spec = value
    else:
        text = value if value.lstrip().startswith("{") else Path(value).read_text()
        spec = json.loads(text)
    if not isinstance(spec, dict) or not isinstance(spec.get("layers"), dict):
        raise ValueError(f"an expert placement must hold {{'layers': {{layer: perm}}}}, got {type(spec).__name__}")
    return spec


def inverse(perm: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(perm)
    out[perm] = torch.arange(perm.numel(), dtype=perm.dtype, device=perm.device)
    return out


def _moe_layers(model: nn.Module) -> list[tuple[int, nn.Module]]:
    from .layers.moe import MoE

    layers = []
    for name, module in model.named_modules():
        if isinstance(module, MoE):
            match = _LAYER_RE.search(name + ".")
            if match is not None:
                layers.append((int(match.group(1)), module))
    return layers


def _expert_tensors(experts: nn.Module, local_experts: int) -> list[torch.Tensor]:
    """Every parameter and buffer of ``experts`` stored one row per local expert."""
    tensors = [t for _, t in experts.named_parameters(recurse=True)] + [t for _, t in experts.named_buffers()]
    return [t for t in tensors if t is not None and t.ndim >= 1 and t.shape[0] == local_experts]


def _permute_rows(local: torch.Tensor, slot_expert: torch.Tensor, group) -> None:
    """Move logical experts so that slot ``s`` of the EP-sharded ``local`` holds logical expert ``slot_expert[s]``.
    The rows start in contiguous logical order (slot == logical id)."""
    ep, rank = dist.get_world_size(group), dist.get_rank(group)
    per = local.shape[0]
    owner = slot_expert // per  # the rank holding each slot's expert now
    send_rows, send_sizes, recv_slots, recv_sizes = [], [], [], []
    for dst in range(ep):
        wanted = slot_expert[dst * per : (dst + 1) * per]
        mine = owner[dst * per : (dst + 1) * per] == rank
        send_rows.append(wanted[mine] % per)
        send_sizes.append(int(mine.sum()))
    my_owner = owner[rank * per : (rank + 1) * per]
    for src in range(ep):
        from_src = my_owner == src
        recv_slots.append(torch.nonzero(from_src).flatten())
        recv_sizes.append(int(from_src.sum()))
    data = local.data
    wire = data.view(torch.uint8) if data.element_size() == 1 else data  # NCCL has no float8 all-to-all
    send = wire[torch.cat(send_rows).to(wire.device)].contiguous()
    recv = torch.empty_like(wire)
    dist.all_to_all_single(recv, send, recv_sizes, send_sizes, group=group)
    wire[torch.cat(recv_slots).to(wire.device)] = recv


def _check_nodes(spec: dict, group, device: torch.device, logger) -> None:
    gpus = spec.get("gpus_per_node")
    if not gpus:
        return
    ep = dist.get_world_size(group)
    host = torch.tensor([zlib.crc32(socket.gethostname().encode())], dtype=torch.int64, device=device)
    hosts = [torch.empty_like(host) for _ in range(ep)]
    dist.all_gather(hosts, host, group=group)
    ids: dict[int, int] = {}
    node_of = [ids.setdefault(int(h), len(ids)) for h in hosts]
    if node_of != [r // int(gpus) for r in range(ep)] and logger is not None:
        logger.warning(
            f"the expert placement balances nodes of {gpus} consecutive EP ranks, but the EP ranks' nodes are "
            f"{node_of}: the placement is still exact, but its node balance does not hold"
        )


def _slot_order(layer: int, row: list[int], num_experts: int, ep: int, spec: dict, virtual_hosts: int) -> list[int]:
    """The logical expert of every slot of ``layer``, from its checked placement row."""
    if sorted(row) != list(range(num_experts)):
        raise ValueError(f"expert placement row of layer {layer} is not a permutation of {num_experts} experts")
    if int(spec.get("ep_size", ep * virtual_hosts)) != ep * virtual_hosts:
        raise ValueError(
            f"the expert placement was fitted for EP {spec['ep_size']}, the job runs EP {ep * virtual_hosts}"
        )
    if virtual_hosts > 1:
        # ``row`` is the reproduced group's placement; each rank here holds that of several of its ranks.
        row = [row[slot] for slot in virtual_host_slots(num_experts, ep, virtual_hosts)]
    return row


def _agree_on_placement(value, moe_layers: dict[int, int], ep: int, virtual_hosts: int) -> dict:
    """The placement of the whole model, resolved once: ``layers`` holds the slot order of every layer whose rows are
    exchanged, ``gpus_per_node`` is set when the nodes are gathered. Every rank of every stage checks it, then all
    compare it, before any row moves: a rank that failed alone or skipped a layer would leave the others in a
    collective, and copies of an expert placed by different files would share a slot. ``moe_layers`` is
    ``{layer: experts}``. Collective over the world."""
    plan: dict = {}
    digest, error = "", ""
    try:
        spec = read_placement(value) if value else {"layers": {}}
        rows = {int(layer): row for layer, row in spec["layers"].items()}
        if unknown := sorted(rows.keys() - moe_layers.keys()):
            raise ValueError(f"the expert placement places layers {unknown}, which are not MoE layers of this model")
        order = {
            layer: _slot_order(layer, rows.get(layer, list(range(count))), count, ep, spec, virtual_hosts)
            for layer, count in moe_layers.items()
            if layer in rows or virtual_hosts > 1
        }
        plan = {"layers": order, "gpus_per_node": int(spec.get("gpus_per_node") or 0)}
        digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    except Exception as failure:  # reported below, on every rank
        error = f"{type(failure).__name__}: {failure}"
    everywhere: list = [None] * dist.get_world_size()
    dist.all_gather_object(everywhere, (digest, error))
    if failures := [(rank, text) for rank, (_, text) in enumerate(everywhere) if text]:
        raise ValueError(f"{len(failures)} ranks refuse the expert placement; rank {failures[0][0]}: {failures[0][1]}")
    if differ := [rank for rank, (other, _) in enumerate(everywhere) if other != everywhere[0][0]]:
        raise ValueError(f"the expert placement differs between rank 0 and ranks {differ[:8]}")
    return plan


@torch.no_grad()
def apply_expert_placement(model: nn.Module, logger=None, *, ep_size: int | None = None) -> int:
    """Install the job's placement (``placement_value``) on the loaded model; returns the number of MoE layers placed.

    Runs after the expert weights are loaded (contiguous, local tensors) and before PEFT adapters or the optimizer
    exist, on every rank in lockstep (the weight moves are EP-group collectives). ``ep_size`` is needed with stages
    only: a stage may hold no MoE layer that names it."""
    value, virtual_hosts = placement_value(), _virtual_hosts
    layout, agreed = current_layout(), None
    if layout is not None:
        if ep_size is None:
            raise ValueError("a stage needs ep_size to place its experts")
        agreed = _agree_on_placement(value, model._whole_model_moe_layers, ep_size, virtual_hosts)
    if not value and virtual_hosts == 1:
        return 0
    from .distributed.expert_parallel import get_ep_group
    from .layers.moe import _unwrap_experts

    # A stage places the layers it holds, in the agreed slot order; the file may have changed since.
    spec = agreed or (read_placement(value) if value else {"layers": {}})
    rows = {int(layer): row for layer, row in spec["layers"].items()}
    layers = _moe_layers(model)
    unknown = sorted(set(rows) - {layer for layer, _ in layers})
    if unknown and agreed is None:
        raise ValueError(f"the expert placement places layers {unknown}, which are not MoE layers of this model")
    if virtual_hosts > 1 and not layers and layout is None:
        raise NotImplementedError("virtual hosts need MoE layers of the shared MoE class; this model has none")
    placed, group, device = 0, None, None
    for layer, block in layers:
        row = rows.get(layer)
        if row is None and virtual_hosts > 1:
            row = list(range(_unwrap_experts(block.experts).num_experts))
        if row is None:
            continue
        if block.expert_slot is not None:
            raise RuntimeError(f"layer {layer} is already placed; its rows are no longer in logical order")
        experts = _unwrap_experts(block.experts)
        num_experts = experts.num_experts
        group = get_ep_group(experts)
        if group is None:
            raise ValueError(f"an expert placement needs expert parallelism; layer {layer} has no EP group")
        ep = dist.get_world_size(group)
        if agreed is None:
            row = _slot_order(layer, row, num_experts, ep, spec, virtual_hosts)
        if virtual_hosts > 1:
            block.set_virtual_hosts(virtual_hosts, group)
        slot_expert = torch.tensor(row, dtype=torch.long)
        expert_slot = inverse(slot_expert)
        tensors = _expert_tensors(experts, num_experts // ep)
        if not tensors:
            raise RuntimeError(f"layer {layer}: no expert tensors hold {num_experts // ep} local experts")
        for tensor in tensors:
            _permute_rows(tensor, slot_expert, group)
            setattr(tensor, _SLOT_ATTR, expert_slot)
        device = tensors[0].device
        block.expert_slot = expert_slot.to(device)
        block.slot_expert = slot_expert.to(device)
        placed += 1
    if group is not None:
        _check_nodes(spec, group, device, logger)
    if logger is not None:
        logger.info(f"Expert placement: {placed} MoE layers placed")
    return placed


def tag_expert_adapter(parameter: torch.Tensor, block: nn.Module) -> None:
    """Expert LoRA factors created after placement are stored in slot order too; tag them for the export."""
    expert_slot = getattr(block, "expert_slot", None)
    if expert_slot is not None:
        setattr(parameter, _SLOT_ATTR, expert_slot.cpu())


def cat_expert_shards(tensor: torch.Tensor, shards: list[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """``torch.cat(shards, dim)`` of the EP group's shards (in EP rank order) of ``tensor``, with the experts in
    logical order when ``tensor`` carries a placement. Along ``dim`` each shard holds its local experts, expert-major,
    with the same number of entries each."""
    expert_slot = getattr(tensor, _SLOT_ATTR, None)
    if expert_slot is None:
        return torch.cat(shards, dim=dim)
    per = expert_slot.numel() // len(shards)
    k = shards[0].shape[dim] // per
    return torch.cat([shards[s // per].narrow(dim, (s % per) * k, k) for s in expert_slot.tolist()], dim=dim)


def expert_export_rows(tensor: torch.Tensor, num_rows: int) -> torch.Tensor | None:
    """For each of the ``num_rows`` rows of ``tensor`` gathered over its EP group in rank (slot) order, its row in
    logical expert order; None without a placement."""
    expert_slot = getattr(tensor, _SLOT_ATTR, None)
    if expert_slot is None:
        return None
    k = num_rows // expert_slot.numel()
    return (inverse(expert_slot).unsqueeze(1) * k + torch.arange(k)).flatten()
