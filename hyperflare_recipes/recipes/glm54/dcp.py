# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-Pad Decode Context Parallelism (DCP=3) geometry, top-k exchange, and slot filtering for GLM-5.4."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.owner_topk import PreparedOwnerTopK
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.triton import warmup_triton

from .contract import PAGE_RECORDS
from .sharding import align_dcp_context, layer_attention_head_widths

GROUP_TOKENS: int = 4
LOCAL_PAGE_RECORDS: int = PAGE_RECORDS
SUPPORTED_DCP_DEGREES: tuple[int, ...] = (1, 3)
DCP_SLICE_ROWS: int = 2048
DCP_TOPK_MAX_ROWS: int = 2048


def subgroup_head_widths(
    world_size: int,
    layer_index: int,
    rank: int,
    dcp_degree: int = 3,
    total_heads: int = 64,
) -> tuple[int, ...]:
    """Return per-DCP-rank attention head counts for ``rank``'s contiguous DCP subgroup."""
    if world_size % dcp_degree != 0:
        raise ValueError(f"world_size ({world_size}) must be divisible by dcp_degree ({dcp_degree})")
    all_widths = layer_attention_head_widths(world_size, layer_index, total_heads)
    subgroup_start = (rank // dcp_degree) * dcp_degree
    return all_widths[subgroup_start : subgroup_start + dcp_degree]


@dataclass(frozen=True)
class DCPShards:
    """Per-subgroup token interleaving geometry for GLM-5.4 unpooled DCP.

    Each logical superpage of ``PAGE_RECORDS * world`` tokens (192 for ``world=3``)
    is partitioned into 4-token groups (``GROUP_TOKENS = 4``, giving 16-byte-aligned
    528 B index chunks and 2,624 B latent chunks) assigned round-robin across DCP
    ranks ``0 .. world - 1``. Each rank stores exactly ``64`` contiguous records
    per logical superpage in its rank-local ``(pages, 64, record_bytes)`` cache.
    """

    rank: int
    world: int = 1
    index: torch.Tensor | None = None
    global_rank: int | None = None
    tp_world: int | None = None

    def __post_init__(self) -> None:
        if self.world not in SUPPORTED_DCP_DEGREES:
            raise ValueError(f"GLM-5.4 DCP degree must be in {SUPPORTED_DCP_DEGREES}, got {self.world!r}")
        if not 0 <= self.rank < self.world:
            raise ValueError(f"DCP rank ({self.rank}) must be in [0, {self.world})")

    @classmethod
    def on(
        cls,
        rank: int,
        world: int,
        device,
        *,
        global_rank: int | None = None,
        tp_world: int | None = None,
    ) -> DCPShards:
        dev = torch.device(device)
        if world <= 1:
            return cls(rank=0, world=1, index=None, global_rank=global_rank, tp_world=tp_world)
        rank_tensor = torch.tensor([rank], dtype=torch.int64, device=dev)
        index = persistent_copy(rank_tensor) if dev.type == "cuda" else rank_tensor
        return cls(
            rank=rank,
            world=world,
            index=index,
            global_rank=global_rank,
            tp_world=tp_world,
        )

    @property
    def owner(self) -> torch.Tensor | int:
        return self.index[0] if self.index is not None else self.rank

    @property
    def page_tokens(self) -> int:
        return LOCAL_PAGE_RECORDS * self.world

    def token_slots(
        self,
        positions: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
    ) -> torch.Tensor:
        """Map global positions to rank-local 64-record physical cache slots, or -1 if unowned/inactive."""
        live = positions >= 0
        safe_pos = positions.clamp_min(0).to(torch.int64)
        if self.world <= 1:
            page_idx = safe_pos // LOCAL_PAGE_RECORDS
            local_off = safe_pos - page_idx * LOCAL_PAGE_RECORDS
            is_owner = live
        else:
            pt = self.page_tokens
            page_idx = safe_pos // pt
            within = safe_pos - page_idx * pt
            group_in_super = within // GROUP_TOKENS
            owner = group_in_super % self.world
            local_off = (group_in_super // self.world) * GROUP_TOKENS + (within % GROUP_TOKENS)
            is_owner = live & (owner == self.owner)
        max_blocks = block_table.shape[1]
        in_bounds = is_owner & (page_idx < max_blocks)
        safe_req = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
        safe_col = page_idx.clamp_max(max_blocks - 1)
        physical_page = block_table[safe_req, safe_col].to(torch.int64)
        return torch.where(
            in_bounds & (physical_page >= 0),
            physical_page * LOCAL_PAGE_RECORDS + local_off,
            -1,
        )

    def local_tokens(self, lengths: torch.Tensor) -> torch.Tensor:
        """Return count of tokens owned by this DCP rank in prefixes ``[0, lengths)``."""
        gl = lengths.clamp_min(0).to(torch.int64)
        if self.world <= 1:
            return gl.to(torch.int32)
        span = GROUP_TOKENS * self.world
        rem = (gl % span) - self.owner * GROUP_TOKENS
        return ((gl // span) * GROUP_TOKENS + rem.clamp(0, GROUP_TOKENS)).to(torch.int32)


@triton.jit
def _filter_global_to_local_physical_kernel(
    GlobalIds,
    Requests,
    BlockTable,
    OwnerRank,
    OutPhysical,
    OutCounts,
    global_stride,
    table_stride,
    out_stride,
    table_cols,
    WORLD: tl.constexpr,
    GROUP_RECS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_width = cols < WIDTH

    tok = tl.load(GlobalIds + row * global_stride + cols, mask=in_width, other=-1).to(tl.int64)
    req = tl.load(Requests + row).to(tl.int64)
    my_rank = tl.load(OwnerRank).to(tl.int64)

    valid = in_width & (tok >= 0)
    safe_tok = tl.where(valid, tok, 0)
    grp = safe_tok // GROUP_RECS
    owner = grp % WORLD
    local_idx = (grp // WORLD) * GROUP_RECS + (safe_tok - grp * GROUP_RECS)
    page_idx = local_idx // PAGE_SIZE
    page_off = local_idx - page_idx * PAGE_SIZE

    owned = valid & (owner == my_rank) & (page_idx < table_cols)
    safe_page_idx = tl.where(owned, page_idx, 0)
    phys_page = tl.load(
        BlockTable + req * table_stride + safe_page_idx,
        mask=owned,
        other=-1,
    ).to(tl.int64)
    live = owned & (phys_page >= 0)

    dst = tl.cumsum(live.to(tl.int32), 0) - 1
    count = tl.sum(live.to(tl.int32), 0)
    phys_slot = (phys_page * PAGE_SIZE + page_off).to(tl.int32)

    # Clear row to -1, barrier, then scatter compacted physical slots to the front.
    tl.store(OutPhysical + row * out_stride + cols, tl.full((BLOCK,), -1, dtype=tl.int32), mask=in_width)
    tl.debug_barrier()
    tl.store(OutPhysical + row * out_stride + dst.to(tl.int64), phys_slot, mask=live)
    tl.store(OutCounts + row, count)


def _launch_triton(kernel, grid, args, **meta) -> None:
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


def warmup_filter_global_to_local_physical(device, world: int, *, width: int = 2048) -> None:
    """Pre-compile the global-to-local physical slot filter before CUDA graph capture."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    block = max(32, triton.next_power_of_2(width))
    global_ids = torch.full((1, width), -1, dtype=torch.int32, device=dev)
    requests = torch.zeros((1,), dtype=torch.int32, device=dev)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    owner_rank = torch.zeros((1,), dtype=torch.int64, device=dev)
    out_phys = torch.full((1, width), -1, dtype=torch.int32, device=dev)
    out_counts = torch.zeros((1,), dtype=torch.int32, device=dev)
    with torch.cuda.device(dev):
        warmup_triton(
            _filter_global_to_local_physical_kernel,
            (
                global_ids,
                requests,
                block_table,
                owner_rank,
                out_phys,
                out_counts,
                global_ids.stride(0),
                block_table.stride(0),
                out_phys.stride(0),
                block_table.shape[1],
            ),
            (1,),
            WORLD=world,
            GROUP_RECS=GROUP_TOKENS,
            PAGE_SIZE=LOCAL_PAGE_RECORDS,
            WIDTH=width,
            BLOCK=block,
            num_warps=4,
        )


def filter_global_to_local_physical(
    global_indices: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    shards: DCPShards,
    *,
    out_physical: torch.Tensor | None = None,
    out_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter global top-k indices to rank-owned compacted 64-record physical cache slots."""
    rows, width = int(global_indices.shape[0]), int(global_indices.shape[1])
    device = global_indices.device
    phys = (
        torch.full((rows, width), -1, dtype=torch.int32, device=device)
        if out_physical is None
        else out_physical
    )
    counts = (
        torch.zeros((rows,), dtype=torch.int32, device=device)
        if out_counts is None
        else out_counts
    )
    if rows == 0:
        return phys, counts

    if global_indices.is_cuda:
        owner_rank = (
            shards.index
            if shards.index is not None
            else torch.tensor([shards.rank], dtype=torch.int64, device=device)
        )
        block = max(32, triton.next_power_of_2(width))
        _launch_triton(
            _filter_global_to_local_physical_kernel,
            (rows,),
            (
                global_indices,
                requests,
                block_table,
                owner_rank,
                phys,
                counts,
                global_indices.stride(0),
                block_table.stride(0),
                phys.stride(0),
                int(block_table.shape[1]),
            ),
            WORLD=shards.world,
            GROUP_RECS=GROUP_TOKENS,
            PAGE_SIZE=LOCAL_PAGE_RECORDS,
            WIDTH=width,
            BLOCK=block,
            num_warps=4,
        )
        return phys, counts

    # Pure PyTorch reference path for CPU unit testing.
    phys.fill_(-1)
    tok = global_indices.to(torch.int64)
    valid = tok >= 0
    safe_tok = tok.clamp_min(0)
    grp = safe_tok // GROUP_TOKENS
    owner = grp % shards.world
    local_idx = (grp // shards.world) * GROUP_TOKENS + (safe_tok % GROUP_TOKENS)
    page_idx = local_idx // LOCAL_PAGE_RECORDS
    page_off = local_idx % LOCAL_PAGE_RECORDS
    table_cols = int(block_table.shape[1])
    owned = valid & (owner == shards.rank) & (page_idx < table_cols)
    req_idx = requests.to(torch.int64).clamp(0, block_table.shape[0] - 1)
    gathered_pages = block_table[req_idx[:, None], page_idx.clamp(0, max(0, table_cols - 1))].to(torch.int64)
    live = owned & (gathered_pages >= 0)
    slots = (gathered_pages * LOCAL_PAGE_RECORDS + page_off).to(torch.int32)
    for r in range(rows):
        row_slots = slots[r][live[r]]
        n = int(row_slots.numel())
        if n > 0:
            phys[r, :n] = row_slots
        counts[r] = n
    return phys, counts


class _DeclarationBuffers:
    """Shared declaration-only tensor cache for PreparedOwnerTopK across all layers and graphs.

    Each call within one operator advances ``_seq`` so distinct operands of a single
    operator never alias, while every layer and graph with the same ``prefix`` reuses
    the exact same backing storage (keeping total declaration memory ~12 MiB instead
    of scaling with ``layers * graphs``).
    """

    def __init__(
        self,
        device,
        *,
        examples: dict[tuple[object, ...], torch.Tensor] | None = None,
        prefix: str = "",
    ) -> None:
        self.device = torch.device(device)
        self._examples = examples
        self._prefix = prefix
        self._seq = 0

    def zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        seq = self._seq
        self._seq += 1
        if self._examples is None:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        key = (self._prefix, seq, tuple(shape), dtype)
        buf = self._examples.get(key)
        if buf is None:
            buf = torch.zeros(shape, dtype=dtype, device=self.device)
            self._examples[key] = buf
        return buf


class PreparedGlm54DCPTopK:
    """Global top-2048 selection across a 3-GPU DCP subgroup via fused owner-routed exchange."""

    def __init__(
        self,
        rows: int,
        topk: int,
        *,
        group_records: int = GROUP_TOKENS,
        dcp: Glm54DCPContext,
        session,
        name: str,
        device,
    ) -> None:
        self.rows = int(rows)
        self.topk = int(topk)
        self.group_records = int(group_records)
        self.shards = dcp.shards
        owner_runtime = dcp.topk_2048
        allgather_runtime = dcp.topk_allgather
        if self.shards.world <= 1 or self.shards.index is None:
            raise ValueError("PreparedGlm54DCPTopK requires enabled DCPShards (world > 1)")
        self.tile_rows = min(self.rows, int(owner_runtime.max_rows))
        buffers = _DeclarationBuffers(
            device,
            examples=dcp.declaration_examples,
            prefix=f"dcp_topk.{self.tile_rows}.{self.topk}",
        )
        local_ids = buffers.zeros((self.tile_rows, self.topk), torch.int32)
        local_scores = buffers.zeros((self.tile_rows, self.topk), torch.float32)
        active = buffers.zeros((self.tile_rows,), torch.bool)
        output = buffers.zeros((self.tile_rows, self.topk), torch.int32)
        self.owner = PreparedOwnerTopK(
            local_ids,
            local_scores,
            active,
            self.shards.index,
            output,
            owner_runtime=owner_runtime,
            reduction_runtime=None,
            allgather_runtime=allgather_runtime,
            fused=True,
            group_records=self.group_records,
            session=session,
            coordinator=dcp.coordinator,
            name=name,
            buffers=buffers,
        ).functional(session=session)

    def __call__(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        active: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        rows = int(local_indices.shape[0])
        if rows == 0:
            return out if out is not None else torch.empty((0, self.topk), dtype=torch.int32, device=local_indices.device)
        in_ids = local_indices.contiguous()
        in_scores = local_scores.contiguous()
        active_c = active.contiguous()
        if rows == self.tile_rows:
            return self.owner(in_ids, in_scores, active_c, out=out, dependencies=dependencies)
        use_out = out is not None
        parts = None if use_out else []
        prev_dep: torch.Tensor | None = None
        for start in range(0, rows, self.tile_rows):
            end = min(rows, start + self.tile_rows)
            chunk_n = end - start
            tile_deps = dependencies if prev_dep is None else (*dependencies, prev_dep)
            if chunk_n == self.tile_rows:
                part = self.owner(
                    in_ids[start:end].contiguous(),
                    in_scores[start:end].contiguous(),
                    active_c[start:end].contiguous(),
                    out=out[start:end] if use_out else None,
                    dependencies=tile_deps,
                )
            else:
                pad = self.tile_rows - chunk_n
                pad_ids = torch.full((pad, self.topk), -1, dtype=torch.int32, device=in_ids.device)
                pad_sc = torch.full((pad, self.topk), -float("inf"), dtype=torch.float32, device=in_scores.device)
                pad_act = torch.zeros((pad,), dtype=torch.bool, device=active_c.device)
                part = self.owner(
                    torch.cat((in_ids[start:end], pad_ids), dim=0).contiguous(),
                    torch.cat((in_scores[start:end], pad_sc), dim=0).contiguous(),
                    torch.cat((active_c[start:end], pad_act), dim=0).contiguous(),
                    dependencies=tile_deps,
                )[:chunk_n]
                if use_out:
                    out[start:end].copy_(part)
                    part = out[start:end]
            prev_dep = part
            if parts is not None:
                parts.append(part)
        if use_out:
            return out
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


class ProcessGroupCloser:
    """Destroy recipe-created torch.distributed DCP subgroup ProcessGroups on teardown."""

    def __init__(self, groups=()) -> None:
        self._groups: list[object] = [g for g in groups if g is not None]
        self._closed = False

    def add(self, pg) -> None:
        if pg is not None:
            self._groups.append(pg)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        import torch.distributed as _dist

        destroy = getattr(_dist, "destroy_process_group", None)
        if not callable(destroy):
            return
        for pg in self._groups:
            try:
                destroy(pg)
            except Exception:
                pass


@dataclass(frozen=True)
class Glm54DCPContext:
    """Per-rank DCP=3 subgroup runtime bundle for GLM-5.4 Zero-Pad TP6."""

    shards: DCPShards
    subgroup_index: int
    topk_2048: object
    topk_allgather: object
    head_allgather: object
    coordinator: object
    subgroup_closer: ProcessGroupCloser | None = None
    declaration_examples: dict[tuple[object, ...], torch.Tensor] = field(
        default_factory=dict, compare=False, repr=False
    )

    def shared_declaration_tensor(
        self,
        key: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device,
        *,
        max_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Return a contiguous view of a shared declaration-only staging tensor.

        Reused across all 78 layers and all 74 graphs during declaration and tuning,
        then released via ``release_declaration_examples()`` after ``session.tune()``.
        """
        import math

        backing_shape = shape if max_shape is None else max_shape
        need = math.prod(shape)
        cap = math.prod(backing_shape)
        if need > cap:
            raise ValueError(f"shared declaration tensor {key!r}: shape {shape} exceeds max_shape {backing_shape}")
        cache_key = ("decl", key, dtype, str(torch.device(device)))
        backing = self.declaration_examples.get(cache_key)
        if backing is None or backing.numel() < need:
            backing = torch.zeros((max(cap, need),), dtype=dtype, device=device)
            self.declaration_examples[cache_key] = backing
        return backing[:need].view(shape)

    def release_declaration_examples(self) -> None:
        """Drop shared declaration-only tensors once kernel tuning has finished."""
        self.declaration_examples.clear()

    @property
    def degree(self) -> int:
        return self.shards.world

    @property
    def global_rank(self) -> int:
        return self.shards.rank if self.shards.global_rank is None else self.shards.global_rank

    @property
    def tp_world(self) -> int:
        return self.shards.world if self.shards.tp_world is None else self.shards.tp_world

    def capture_collectives(self) -> tuple[object, ...]:
        """DCP subgroup SM-P2P runtimes that must enter ``capture()`` during CUDA graph recording.

        ``PCIeDCPTopKOwnerExchange`` (``topk_2048``) requires a per-plan ``capture(plan=...)``
        context managed internally rather than a runtime-wide capture scope.
        """
        return (self.topk_allgather, self.head_allgather)

    def close_resources(self) -> tuple[object, ...]:
        """Close subgroup collectives before destroying the underlying ProcessGroup."""
        items: list[object] = [self.topk_2048, self.topk_allgather, self.head_allgather]
        if self.subgroup_closer is not None:
            items.append(self.subgroup_closer)
        return tuple(items)


__all__ = [
    "DCP_SLICE_ROWS",
    "DCP_TOPK_MAX_ROWS",
    "DCPShards",
    "GROUP_TOKENS",
    "Glm54DCPContext",
    "LOCAL_PAGE_RECORDS",
    "PreparedGlm54DCPTopK",
    "ProcessGroupCloser",
    "SUPPORTED_DCP_DEGREES",
    "align_dcp_context",
    "filter_global_to_local_physical",
    "subgroup_head_widths",
    "warmup_filter_global_to_local_physical",
]
