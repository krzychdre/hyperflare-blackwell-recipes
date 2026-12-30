# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-Pad Decode Context Parallelism (DCP=3) geometry, top-k exchange, and slot filtering for GLM-5.4."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

import itertools
import weakref

from hyperflare_recipes.components.collectives import (
    _capture_accepts_stream,
    _runtime_in_capture_context,
    enter_runtime_capture,
)
from hyperflare_recipes.components.owner_topk import PreparedOwnerTopK
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.triton import warmup_triton
from ignition.preparation.tuning import declare, register_finalizer

from .contract import INDEX_RECORD_BYTES, LATENT_RECORD_BYTES, PAGE_RECORDS
from .sharding import align_dcp_context, layer_attention_head_widths

GROUP_TOKENS: int = 4
LOCAL_PAGE_RECORDS: int = PAGE_RECORDS
SUPPORTED_DCP_DEGREES: tuple[int, ...] = (1, 3)
# Prefill DCP=3 now uses active-KV / active-index reconstruction; these bounds size decode-only IPC slabs.
DCP_SLICE_ROWS: int = 64
DCP_TOPK_MAX_ROWS: int = 64
# Small-M fused P2P DCP Top-K merge threshold (flashinfer#821): hardware-gated on TP6 (GPU 3 Gen5 x4):
# rows=1 is 1.03x faster (23.8->23.4 us), whereas rows>=2 regresses (0.93x..0.56x) vs PreparedOwnerTopK.
DCP_FUSED_TOPK_MAX_ROWS: int = 1
# Zero-scatter deduplicated DCP KV gather slab capacity (flashinfer#822): 32 * 2048 = 65,536 unique tokens
# (~41.0 MiB/slot, ~82.0 MiB ping-pong Memory::Peer), with zero-overflow fallback to full KV recon.
DCP_KV_GATHER_MAX_ROWS: int = 32
DCP_KV_GATHER_MAX_UNIQUE: int = DCP_KV_GATHER_MAX_ROWS * 2048
# Covers prefill 64/128/256/512/1024 + both halves of pipelined prefill 2048 (1024) and 4096 (2048).
DCP_DEDUP_MAX_ROWS: int = 2048
_DEDUP_SINGLE_TILE_ROWS: int = 512

# GLM-5.4 index page layout: 64 records/page, planar [64*128 B FP8 data | 64*4 B FP32 scales].
_INDEX_DATA_BYTES_PER_REC: int = 128
_INDEX_SCALE_BYTES_PER_REC: int = 4
_INDEX_DATA_PAGE_BYTES: int = LOCAL_PAGE_RECORDS * _INDEX_DATA_BYTES_PER_REC  # 8192
_INDEX_DATA_GROUP_BYTES: int = GROUP_TOKENS * _INDEX_DATA_BYTES_PER_REC        # 512
_INDEX_SCALE_GROUP_BYTES: int = GROUP_TOKENS * _INDEX_SCALE_BYTES_PER_REC      # 16
_INDEX_PAGE_BYTES: int = LOCAL_PAGE_RECORDS * INDEX_RECORD_BYTES               # 8448
_INDEX_CYCLES_PER_SP: int = LOCAL_PAGE_RECORDS // GROUP_TOKENS                 # 16
_LATENT_PAGE_BYTES: int = LOCAL_PAGE_RECORDS * LATENT_RECORD_BYTES             # 41984
_LATENT_GROUP_BYTES: int = GROUP_TOKENS * LATENT_RECORD_BYTES                  # 2624
_LATENT_RECORD_U64: int = LATENT_RECORD_BYTES // 8                             # 82

_RECON_OWNERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
_RECON_HANDLES = itertools.count(1)
_FUSED_TOPK_OWNERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
_FUSED_TOPK_HANDLES = itertools.count(1)
_GATHER_OWNERS: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
_GATHER_HANDLES = itertools.count(1)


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
    if global_indices.is_cuda:
        # _filter_global_to_local_physical_kernel unconditionally overwrites every element
        # of OutPhysical (-1 then compacted scatter) and OutCounts; avoid 2 extra fill kernels.
        phys = (
            torch.empty((rows, width), dtype=torch.int32, device=device)
            if out_physical is None
            else out_physical
        )
        counts = (
            torch.empty((rows,), dtype=torch.int32, device=device)
            if out_counts is None
            else out_counts
        )
    else:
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


@torch.library.custom_op("flare::glm54_dcp_topk_fused_merge", mutates_args=("out",))
def _glm54_dcp_topk_fused_merge_op(
    local_indices: torch.Tensor,
    local_scores: torch.Tensor,
    active: torch.Tensor,
    out: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    op = _FUSED_TOPK_OWNERS[handle]
    runtime = op.owner_runtime
    if local_indices.is_cuda:
        capture = getattr(runtime, "capture", None)
        if (
            torch.cuda.is_current_stream_capturing()
            and callable(capture)
            and not _runtime_in_capture_context(runtime)
        ):
            with enter_runtime_capture(
                runtime,
                stream=torch.cuda.current_stream(local_indices.device),
                accepts_stream=op._accepts_stream,
            ):
                runtime.fused_merge(
                    local_indices,
                    local_scores,
                    active,
                    out,
                    group_records=op.group_records,
                    plan=None,
                )
        else:
            runtime.fused_merge(
                local_indices,
                local_scores,
                active,
                out,
                group_records=op.group_records,
                plan=None,
            )
    else:
        runtime.fused_merge(
            local_indices,
            local_scores,
            active,
            out,
            group_records=op.group_records,
            plan=None,
        )


@_glm54_dcp_topk_fused_merge_op.register_fake
def _glm54_dcp_topk_fused_merge_fake(
    local_indices, local_scores, active, out, dependencies, handle
):
    pass


def _supports_fused_small_m_topk(owner_runtime, rows: int) -> bool:
    if rows <= 0 or rows > DCP_FUSED_TOPK_MAX_ROWS:
        return False
    if not callable(getattr(owner_runtime, "fused_merge", None)):
        return False
    cap_fn = getattr(owner_runtime, "fused_row_capacity", None)
    if callable(cap_fn):
        try:
            return rows <= int(cap_fn(DCP_FUSED_TOPK_MAX_ROWS))
        except Exception:
            return False
    return False


class PreparedGlm54DCPTopK:
    """Global top-2048 selection across a 3-GPU DCP subgroup.

    Uses ``PCIeDCPTopKOwnerExchange.fused_merge`` (single-launch P2P merge,
    flashinfer#821) for small decode batches ``rows <= 16``, falling back to
    ``PreparedOwnerTopK`` (stage + Triton radix + SmP2PAllGather) for larger batches.
    """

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
        self.owner_runtime = owner_runtime
        self._use_fused_merge = _supports_fused_small_m_topk(owner_runtime, self.rows)
        self.owner = None
        self.handle: int | None = None
        self._accepts_stream = False
        dev = torch.device(device)
        if self._use_fused_merge:
            self.tile_rows = self.rows
            cap_fn = getattr(owner_runtime, "capture", None)
            self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False
            self.handle = next(_FUSED_TOPK_HANDLES)
            _FUSED_TOPK_OWNERS[self.handle] = self
            prep_fn = getattr(owner_runtime, "prepare_fused_merge_kernel", None)
            if dev.type == "cuda" and callable(prep_fn):
                register_finalizer(
                    session,
                    lambda fn=prep_fn, l2g=(self.group_records > 0): fn(
                        convert_l2g=l2g, emit_owner_counts=False
                    ),
                )
            return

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
        if self._use_fused_merge:
            assert self.handle is not None
            dst = (
                torch.empty((rows, self.topk), dtype=torch.int32, device=in_ids.device)
                if out is None
                else out
            )
            _glm54_dcp_topk_fused_merge_op(
                in_ids,
                in_scores,
                active_c,
                dst,
                [*dependencies, in_ids, in_scores, active_c],
                self.handle,
            )
            return dst
        assert self.owner is not None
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


# ---------------------------------------------------------------------------
# Prefill DCP Active-KV & Active-Index Reconstruction (Zero-DMA SM-P2P)
# ---------------------------------------------------------------------------


@torch.library.custom_op("flare::glm54_dcp_kv_reconstruct", mutates_args=("dst",))
def _glm54_dcp_kv_reconstruct_op(
    cache: torch.Tensor,
    page_table: torch.Tensor,
    dst: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    op = _RECON_OWNERS[handle]
    cache_2d = cache.view(int(cache.shape[0]), -1) if cache.ndim == 3 else cache
    dst_2d = dst.view(int(dst.shape[0]), -1) if dst.ndim == 3 else dst
    capture = getattr(op.runtime, "capture", None)
    kwargs = dict(
        max_superpages=op.max_superpages,
        local_page_bytes=op.local_page_bytes,
        group_bytes=op.group_bytes,
        planar_index=False,
    )
    if op.plan is not None:
        kwargs["plan"] = op.plan
    if (
        cache_2d.is_cuda
        and torch.cuda.is_current_stream_capturing()
        and callable(capture)
        and not _runtime_in_capture_context(op.runtime)
    ):
        with enter_runtime_capture(
            op.runtime,
            stream=torch.cuda.current_stream(cache_2d.device),
            accepts_stream=op._accepts_stream,
        ):
            op.runtime.reconstruct(cache_2d, page_table, dst_2d, start_sp, end_sp, **kwargs)
    else:
        op.runtime.reconstruct(cache_2d, page_table, dst_2d, start_sp, end_sp, **kwargs)


@_glm54_dcp_kv_reconstruct_op.register_fake
def _glm54_dcp_kv_reconstruct_fake(
    cache, page_table, dst, start_sp, end_sp, dependencies, handle
):
    pass


def _compute_sp_bounds(
    positions: torch.Tensor,
    *,
    page_tokens: int,
    max_superpages: int,
    prev_end_sp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = positions.device
    has_live = (positions >= 0).any()
    max_pos = positions.clamp_min(0).to(torch.int64).amax()
    end_sp = torch.where(
        has_live,
        (torch.div(max_pos, page_tokens, rounding_mode="trunc") + 1).clamp(0, max_superpages),
        torch.zeros((), dtype=torch.int64, device=dev),
    ).to(torch.int32).view(1)
    if prev_end_sp is None:
        start_sp = torch.zeros((1,), dtype=torch.int32, device=dev)
    else:
        # Overlap by 1 superpage because Half A may end mid-superpage and Half B writes the rest.
        # When Half B has no live tokens (positions == -1), start_sp == end_sp == 0.
        overlap_start = (prev_end_sp.view(1).to(torch.int32) - 1).clamp(0, max_superpages)
        start_sp = torch.where(has_live.view(1), overlap_start, end_sp)
    return start_sp, end_sp


def _compute_end_sp(
    positions: torch.Tensor,
    *,
    page_tokens: int,
    max_superpages: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _compute_sp_bounds(
        positions,
        page_tokens=page_tokens,
        max_superpages=max_superpages,
        prev_end_sp=None,
    )


class PreparedGlm54DCPKVReconstruct:
    """Dynamic SM-P2P active-KV reconstructor for GLM-5.4 ``DCP=3`` prefill.

    Gathers only active superpages ``[0, end_sp)`` into a flat linear uint8 buffer
    where global token index ``g`` maps directly to physical slot ``g``.
    """

    def __init__(
        self,
        *,
        max_superpages: int,
        world_size: int = 3,
        local_page_bytes: int = _LATENT_PAGE_BYTES,
        group_bytes: int = _LATENT_GROUP_BYTES,
        dcp: Glm54DCPContext,
        session,
        name: str,
        device,
    ) -> None:
        from b12x.comm import pcie

        self.max_superpages = int(max_superpages)
        self.world_size = int(world_size)
        self.page_tokens = LOCAL_PAGE_RECORDS * self.world_size
        self.local_page_bytes = int(local_page_bytes)
        self.group_bytes = int(group_bytes)
        self.runtime = dcp.kv_reconstruct
        if self.runtime is None:
            raise ValueError("PreparedGlm54DCPKVReconstruct requires dcp.kv_reconstruct runtime")
        if self.local_page_bytes % 16 != 0 or self.group_bytes % 16 != 0:
            raise ValueError("DCP KV reconstruct byte sizes must be 16-byte aligned")
        self.dst_shape = (self.max_superpages * self.world_size, self.local_page_bytes)
        cap_fn = getattr(self.runtime, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False
        dev = torch.device(device)
        buffers = _DeclarationBuffers(
            dev,
            examples=dcp.declaration_examples,
            prefix=f"glm54_dcp_recon.{self.local_page_bytes}.{self.group_bytes}",
        )
        cache = buffers.zeros((1, self.local_page_bytes), torch.uint8)
        pt = buffers.zeros((1, self.max_superpages), torch.int32)
        import math

        dst_bytes = math.prod(self.dst_shape)
        backing = (
            dcp.index_recon_buffer
            if (self.local_page_bytes == _INDEX_PAGE_BYTES and dcp.index_recon_buffer is not None)
            else dcp.recon_buffer
        )
        if backing is not None and backing.numel() >= dst_bytes:
            dst = backing.view(-1)[:dst_bytes].view(self.dst_shape)
        else:
            dst = buffers.zeros(self.dst_shape, torch.uint8)
        start_sp = buffers.zeros((1,), torch.int32)
        end_sp = buffers.zeros((1,), torch.int32)
        call = dict(
            cache=cache,
            page_table=pt,
            dst=dst,
            start_sp=start_sp,
            end_sp=end_sp,
            max_superpages=self.max_superpages,
            local_page_bytes=self.local_page_bytes,
            group_bytes=self.group_bytes,
            planar_index=False,
        )
        query = pcie.owner_query_from_runtime(
            self.runtime, surface="DcpKvReconstruct.reconstruct", call=call
        )
        self.plan = pcie.owner_plan(query, runtime=self.runtime)
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state, c=call: pcie.owner_prepared_call(state, **c),
                    collective=pcie.owner_collective(self.runtime, key=name),
                ),
            ),
            coordinator=dcp.coordinator,
        )
        self.handle = next(_RECON_HANDLES)
        _RECON_OWNERS[self.handle] = self

    def _reconstruct_range(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        positions: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
        start_sp: torch.Tensor | None = None,
        end_sp: torch.Tensor | None = None,
        prev_end_sp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct ``[start_sp, end_sp)`` into linear ``dst`` and return ``(dst, start_sp, end_sp)``."""
        pt = page_table[:1] if int(page_table.shape[0]) > 1 else page_table
        if positions.numel() == 0:
            z = torch.zeros((1,), dtype=torch.int32, device=cache.device)
            return dst, (z if start_sp is None else start_sp), (z if end_sp is None else end_sp)
        if end_sp is not None:
            start_t = torch.zeros((1,), dtype=torch.int32, device=cache.device) if start_sp is None else start_sp
            end_t = end_sp
        else:
            start_t, end_t = _compute_sp_bounds(
                positions,
                page_tokens=self.page_tokens,
                max_superpages=self.max_superpages,
                prev_end_sp=prev_end_sp,
            )
            if start_sp is not None:
                start_t = start_sp
        _glm54_dcp_kv_reconstruct_op(
            cache,
            pt,
            dst,
            start_t,
            end_t,
            [*dependencies, cache, pt, start_t, end_t],
            self.handle,
        )
        return dst, start_t, end_t

    def reconstruct_full(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        positions: torch.Tensor,
        dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
        start_sp: torch.Tensor | None = None,
        end_sp: torch.Tensor | None = None,
        prev_end_sp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct ``[start_sp, end_sp)`` into linear ``dst`` and return ``(dst, end_sp)``."""
        dst_out, _, end_t = self._reconstruct_range(
            cache,
            page_table,
            positions,
            dst,
            dependencies=dependencies,
            start_sp=start_sp,
            end_sp=end_sp,
            prev_end_sp=prev_end_sp,
        )
        return dst_out, end_t


@triton.jit
def _uninterleave_glm54_planar_index_kernel(
    RawSrc,
    PlanarDst,
    StartSp,
    EndSp,
    WORLD: tl.constexpr,
    CYCLES: tl.constexpr,
    PAGE_U32: tl.constexpr,
    DATA_PAGE_U32: tl.constexpr,
    DATA_GRP_U32: tl.constexpr,
    SCALE_GRP_U32: tl.constexpr,
    DATA_BLOCK: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    """Un-interleave raw gathered [max_sp, world, 8448] planar index pages into linear [max_sp * world, 8448]."""
    sp_pid = tl.program_id(0).to(tl.int64)
    rank = tl.program_id(1).to(tl.int64)
    gdim = tl.num_programs(0).to(tl.int64)
    start_sp = tl.load(StartSp).to(tl.int64)
    end_sp = tl.load(EndSp).to(tl.int64)

    d_off = tl.arange(0, DATA_BLOCK)
    s_off = tl.arange(0, SCALE_BLOCK)
    d_mask = d_off < DATA_GRP_U32
    s_mask = s_off < SCALE_GRP_U32

    src_u32 = RawSrc.to(tl.pointer_type(tl.uint32))
    dst_u32 = PlanarDst.to(tl.pointer_type(tl.uint32))

    sp = start_sp + sp_pid
    while sp < end_sp:
        src_page_base = (sp * WORLD + rank) * PAGE_U32
        for cycle in tl.static_range(CYCLES):
            global_grp = cycle * WORLD + rank
            out_page = sp * WORLD + (global_grp // CYCLES)
            out_cycle = global_grp % CYCLES
            dst_page_base = out_page * PAGE_U32

            d_vals = tl.load(src_u32 + src_page_base + cycle * DATA_GRP_U32 + d_off, mask=d_mask)
            tl.store(dst_u32 + dst_page_base + out_cycle * DATA_GRP_U32 + d_off, d_vals, mask=d_mask)

            s_vals = tl.load(
                src_u32 + src_page_base + DATA_PAGE_U32 + cycle * SCALE_GRP_U32 + s_off,
                mask=s_mask,
            )
            tl.store(
                dst_u32 + dst_page_base + DATA_PAGE_U32 + out_cycle * SCALE_GRP_U32 + s_off,
                s_vals,
                mask=s_mask,
            )
        sp += gdim


_WARMED_INDEX_UNINTERLEAVE: set[tuple[object, ...]] = set()


def warmup_uninterleave_glm54_planar_index(device, world: int = 3) -> None:
    """Pre-compile the planar index un-interleave kernel under FileLock before capture."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    import os
    from pathlib import Path
    from filelock import FileLock

    spec_key = (str(dev), int(world))
    if spec_key in _WARMED_INDEX_UNINTERLEAVE:
        return
    raw = torch.empty((world, _INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev)
    planar = torch.empty((world, _INDEX_PAGE_BYTES), dtype=torch.uint8, device=dev)
    start_sp = torch.zeros((1,), dtype=torch.int32, device=dev)
    end_sp = torch.zeros((1,), dtype=torch.int32, device=dev)
    cache_root = Path(os.environ.get("TRITON_CACHE_DIR") or (Path.home() / ".triton" / "cache"))
    cache_root.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / ".glm54_index_uninterleave_warmup.lock"
    with FileLock(str(lock_path)), torch.cuda.device(dev):
        warmup_triton(
            _uninterleave_glm54_planar_index_kernel,
            (raw, planar, start_sp, end_sp),
            (1, world),
            WORLD=world,
            CYCLES=_INDEX_CYCLES_PER_SP,
            PAGE_U32=_INDEX_PAGE_BYTES // 4,
            DATA_PAGE_U32=_INDEX_DATA_PAGE_BYTES // 4,
            DATA_GRP_U32=_INDEX_DATA_GROUP_BYTES // 4,
            SCALE_GRP_U32=_INDEX_SCALE_GROUP_BYTES // 4,
            DATA_BLOCK=_INDEX_DATA_GROUP_BYTES // 4,
            SCALE_BLOCK=max(32, triton.next_power_of_2(_INDEX_SCALE_GROUP_BYTES // 4)),
            num_warps=4,
        )
    _WARMED_INDEX_UNINTERLEAVE.add(spec_key)


@torch.library.custom_op("flare::glm54_uninterleave_planar_index", mutates_args=("planar_dst",))
def _glm54_uninterleave_planar_index_op(
    raw_src: torch.Tensor,
    planar_dst: torch.Tensor,
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    world: int,
    max_superpages: int,
) -> None:
    grid_sp = min(int(max_superpages), 256)
    with torch.cuda.device(raw_src.device):
        _uninterleave_glm54_planar_index_kernel[(grid_sp, int(world))](
            raw_src,
            planar_dst,
            start_sp,
            end_sp,
            WORLD=int(world),
            CYCLES=_INDEX_CYCLES_PER_SP,
            PAGE_U32=_INDEX_PAGE_BYTES // 4,
            DATA_PAGE_U32=_INDEX_DATA_PAGE_BYTES // 4,
            DATA_GRP_U32=_INDEX_DATA_GROUP_BYTES // 4,
            SCALE_GRP_U32=_INDEX_SCALE_GROUP_BYTES // 4,
            DATA_BLOCK=_INDEX_DATA_GROUP_BYTES // 4,
            SCALE_BLOCK=max(32, triton.next_power_of_2(_INDEX_SCALE_GROUP_BYTES // 4)),
            num_warps=4,
        )


@_glm54_uninterleave_planar_index_op.register_fake
def _glm54_uninterleave_planar_index_fake(raw_src, planar_dst, start_sp, end_sp, world, max_superpages):
    pass


def uninterleave_glm54_planar_index_reference(
    raw_pages: torch.Tensor,
    *,
    world: int = 3,
    start_superpage: int = 0,
    active_superpages: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch reference matching ``_uninterleave_glm54_planar_index_kernel`` bit-for-bit."""
    total_pages = int(raw_pages.shape[0])
    if total_pages % world != 0 or int(raw_pages.shape[1]) != _INDEX_PAGE_BYTES:
        raise ValueError(
            f"raw_pages must have shape (max_sp * {world}, {_INDEX_PAGE_BYTES}), got {tuple(raw_pages.shape)}"
        )
    max_sp = total_pages // world
    start = max(0, int(start_superpage))
    limit = max_sp if active_superpages is None else min(max_sp, int(active_superpages))
    raw_3d = raw_pages.view(max_sp, world, _INDEX_PAGE_BYTES)
    dst = (
        torch.zeros((total_pages, _INDEX_PAGE_BYTES), dtype=torch.uint8, device=raw_pages.device)
        if out is None
        else out
    )
    for sp in range(start, limit):
        for r in range(world):
            src_page = raw_3d[sp, r]
            for cycle in range(_INDEX_CYCLES_PER_SP):
                global_grp = cycle * world + r
                out_page = sp * world + (global_grp // _INDEX_CYCLES_PER_SP)
                out_cycle = global_grp % _INDEX_CYCLES_PER_SP
                d0 = cycle * _INDEX_DATA_GROUP_BYTES
                dd0 = out_cycle * _INDEX_DATA_GROUP_BYTES
                dst[out_page, dd0 : dd0 + _INDEX_DATA_GROUP_BYTES].copy_(
                    src_page[d0 : d0 + _INDEX_DATA_GROUP_BYTES]
                )
                s0 = _INDEX_DATA_PAGE_BYTES + cycle * _INDEX_SCALE_GROUP_BYTES
                ds0 = _INDEX_DATA_PAGE_BYTES + out_cycle * _INDEX_SCALE_GROUP_BYTES
                dst[out_page, ds0 : ds0 + _INDEX_SCALE_GROUP_BYTES].copy_(
                    src_page[s0 : s0 + _INDEX_SCALE_GROUP_BYTES]
                )
    return dst


class PreparedGlm54DCPIndexReconstruct:
    """Gather raw GLM-5.4 planar index pages over SM-P2P and un-interleave into linear pages."""

    def __init__(
        self,
        *,
        max_superpages: int,
        world_size: int = 3,
        dcp: Glm54DCPContext,
        session,
        name: str,
        device,
    ) -> None:
        self.max_superpages = int(max_superpages)
        self.world_size = int(world_size)
        self.gather = PreparedGlm54DCPKVReconstruct(
            max_superpages=self.max_superpages,
            world_size=self.world_size,
            local_page_bytes=_INDEX_PAGE_BYTES,
            group_bytes=_INDEX_PAGE_BYTES,
            dcp=dcp,
            session=session,
            name=name,
            device=device,
        )
        dev = torch.device(device)
        if dev.type == "cuda":
            register_finalizer(
                session,
                lambda d=dev, w=self.world_size: warmup_uninterleave_glm54_planar_index(d, w),
            )

    def reconstruct_full(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        positions: torch.Tensor,
        raw_dst: torch.Tensor,
        planar_dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
        prev_end_sp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raw_2d, start_sp, end_sp = self.gather._reconstruct_range(
            cache,
            page_table,
            positions,
            raw_dst,
            dependencies=dependencies,
            prev_end_sp=prev_end_sp,
        )
        planar_2d = planar_dst.view(int(planar_dst.shape[0]), -1) if planar_dst.ndim == 3 else planar_dst
        if raw_2d.is_cuda:
            _glm54_uninterleave_planar_index_op(
                raw_2d,
                planar_2d,
                start_sp,
                end_sp,
                self.world_size,
                self.max_superpages,
            )
        else:
            start = int(start_sp.item()) if start_sp.numel() > 0 else 0
            active = int(end_sp.item()) if end_sp.numel() > 0 else 0
            uninterleave_glm54_planar_index_reference(
                raw_2d,
                world=self.world_size,
                start_superpage=start,
                active_superpages=active,
                out=planar_2d,
            )
        return planar_2d


# ---------------------------------------------------------------------------
# Prefill DCP Zero-Scatter Deduplicated Sparse KV Gather (flashinfer#822)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DCPDedupBundle:
    """Per-full-indexer-layer deduplicated physical-key bundle reused across shared & cycle-1 layers."""

    unique_keys: torch.Tensor      # int64 [max_unique]
    rank_offsets: torch.Tensor     # int32 [world + 1]
    unique_count: torch.Tensor     # int32 [1] (0 on overflow)
    overflow: torch.Tensor         # bool [1]
    effective_topk: torch.Tensor   # int32 [rows, topk] (scratch_indices if !overflow else global topk)


@triton.jit
def _copy_dedup_kv_to_recon_kernel(
    SrcU64,
    DstU64,
    UniqueCount,
    RECORD_U64: tl.constexpr,
    BLOCK_U64: tl.constexpr,
):
    """Copy ``UniqueCount[0]`` contiguous 656 B latent records from peer gather slab into recon_buffer."""
    pid = tl.program_id(0).to(tl.int64)
    gdim = tl.num_programs(0).to(tl.int64)
    n = tl.load(UniqueCount).to(tl.int64)
    offs = tl.arange(0, BLOCK_U64)
    mask = offs < RECORD_U64
    idx = pid
    while idx < n:
        base = idx * RECORD_U64
        vals = tl.load(SrcU64 + base + offs, mask=mask)
        tl.store(DstU64 + base + offs, vals, mask=mask)
        idx += gdim


_WARMED_COPY_DEDUP_KV: set[str] = set()
_WARMED_COMPACT_DEDUP: set[tuple[object, ...]] = set()


def warmup_copy_dedup_kv_to_recon(device) -> None:
    """Pre-compile ``_copy_dedup_kv_to_recon_kernel`` under FileLock before CUDA graph capture."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    key = str(dev)
    if key in _WARMED_COPY_DEDUP_KV:
        return
    import os
    from pathlib import Path
    from filelock import FileLock

    src = torch.empty((1, _LATENT_RECORD_U64), dtype=torch.int64, device=dev)
    dst = torch.empty((1, _LATENT_RECORD_U64), dtype=torch.int64, device=dev)
    cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
    cache_root = Path(os.environ.get("TRITON_CACHE_DIR") or (Path.home() / ".triton" / "cache"))
    cache_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache_root / ".glm54_copy_dedup_kv_warmup.lock")), torch.cuda.device(dev):
        warmup_triton(
            _copy_dedup_kv_to_recon_kernel,
            (src, dst, cnt),
            (1,),
            RECORD_U64=_LATENT_RECORD_U64,
            BLOCK_U64=max(128, triton.next_power_of_2(_LATENT_RECORD_U64)),
            num_warps=4,
        )
    _WARMED_COPY_DEDUP_KV.add(key)


def _compact_keys_single_or_hierarchical(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    max_unique: int,
    group_records: int = GROUP_TOKENS,
    local_page_records: int = LOCAL_PAGE_RECORDS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync GPU/CPU physical key compaction supporting arbitrary ``rows`` via 512-row tiles."""
    from b12x.comm.pcie._dcp_kv_dedup_compact import (
        compact_dcp_physical_keys_gpu,
        compact_encoded_dcp_keys_gpu,
    )

    rows, topk = int(global_indices.shape[0]), int(global_indices.shape[1])
    pt = page_table[:1].contiguous() if int(page_table.shape[0]) > 1 else page_table.contiguous()
    if rows <= _DEDUP_SINGLE_TILE_ROWS:
        res = compact_dcp_physical_keys_gpu(
            global_indices.contiguous(),
            pt,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            max_unique=max_unique,
            fill_invalid_tail=True,
            sort_free=True,
        )
        return (
            res.unique_keys,
            res.rank_offsets,
            res.unique_count,
            res.overflow,
            res.scratch_indices,
        )

    # Hierarchical 2-stage compaction for rows > 512 (e.g. rows=1024 in pipelined prefill2048):
    # each 512-row tile stays within GPU multi-CTA block limits (<= 1,048,576 elements, 0 host sync).
    tile_u: list[torch.Tensor] = []
    tile_s: list[torch.Tensor] = []
    tile_ov: list[torch.Tensor] = []
    for start in range(0, rows, _DEDUP_SINGLE_TILE_ROWS):
        end = min(rows, start + _DEDUP_SINGLE_TILE_ROWS)
        r_tile = compact_dcp_physical_keys_gpu(
            global_indices[start:end].contiguous(),
            pt,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            max_unique=max_unique,
            fill_invalid_tail=True,
            sort_free=True,
        )
        tile_u.append(r_tile.unique_keys)
        tile_s.append(r_tile.scratch_indices)
        tile_ov.append(r_tile.overflow)

    num_tiles = len(tile_u)
    merged_keys_in = torch.cat(tile_u, dim=0)
    r_merge = compact_encoded_dcp_keys_gpu(
        merged_keys_in,
        rows=num_tiles,
        topk=max_unique,
        world_size=world_size,
        max_unique=max_unique,
        fill_invalid_tail=True,
    )
    any_ov = r_merge.overflow
    for ov in tile_ov:
        any_ov = any_ov | ov
    zero_cnt = torch.zeros_like(r_merge.unique_count)
    zero_off = torch.zeros_like(r_merge.rank_offsets)
    final_count = torch.where(any_ov, zero_cnt, r_merge.unique_count)
    final_offsets = torch.where(any_ov, zero_off, r_merge.rank_offsets)
    neg1 = torch.full((), -1, dtype=torch.int32, device=global_indices.device)
    remapped_tiles: list[torch.Tensor] = []
    for t_idx, s_tile in enumerate(tile_s):
        remap_row = r_merge.scratch_indices[t_idx]
        valid = (s_tile >= 0) & (~any_ov)
        safe_idx = s_tile.clamp(0, max(0, max_unique - 1)).to(torch.int64)
        remapped_tiles.append(torch.where(valid, remap_row[safe_idx], neg1))
    final_scratch = torch.cat(remapped_tiles, dim=0)
    return r_merge.unique_keys, final_offsets, final_count, any_ov, final_scratch


def warmup_dcp_compact_keys(
    device,
    *,
    rows: int,
    topk: int,
    world_size: int,
    max_unique: int,
    max_superpages: int,
) -> None:
    """Pre-compile CuTe hash / Triton compaction kernels for ``(rows, topk, max_unique)`` before capture."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    spec = (str(dev), int(rows), int(topk), int(world_size), int(max_unique))
    if spec in _WARMED_COMPACT_DEDUP:
        return
    import os
    from pathlib import Path
    from filelock import FileLock

    g_ids = torch.full((rows, topk), -1, dtype=torch.int32, device=dev)
    pt = torch.zeros((1, max(1, int(max_superpages))), dtype=torch.int32, device=dev)
    cache_root = Path(os.environ.get("TRITON_CACHE_DIR") or (Path.home() / ".triton" / "cache"))
    cache_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache_root / ".glm54_dcp_compact_warmup.lock")), torch.cuda.device(dev):
        _compact_keys_single_or_hierarchical(
            g_ids,
            pt,
            world_size=int(world_size),
            max_unique=int(max_unique),
        )
    _WARMED_COMPACT_DEDUP.add(spec)


@torch.library.custom_op(
    "flare::glm54_dcp_compact_keys",
    mutates_args=("unique_keys", "rank_offsets", "unique_count", "overflow", "effective_topk"),
)
def _glm54_dcp_compact_keys_op(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    unique_keys: torch.Tensor,
    rank_offsets: torch.Tensor,
    unique_count: torch.Tensor,
    overflow: torch.Tensor,
    effective_topk: torch.Tensor,
    world_size: int,
    max_unique: int,
) -> None:
    uk, ro, uc, ov, scratch = _compact_keys_single_or_hierarchical(
        global_indices,
        page_table,
        world_size=int(world_size),
        max_unique=int(max_unique),
    )
    unique_keys.copy_(uk)
    rank_offsets.copy_(ro)
    unique_count.copy_(uc)
    overflow.copy_(ov)
    effective_topk.copy_(torch.where(ov, global_indices, scratch))


@_glm54_dcp_compact_keys_op.register_fake
def _glm54_dcp_compact_keys_fake(
    global_indices,
    page_table,
    unique_keys,
    rank_offsets,
    unique_count,
    overflow,
    effective_topk,
    world_size,
    max_unique,
):
    pass


@torch.library.custom_op("flare::glm54_dcp_kv_gather_dedup_to_recon", mutates_args=("recon_dst",))
def _glm54_dcp_kv_gather_dedup_to_recon_op(
    cache: torch.Tensor,
    unique_keys: torch.Tensor,
    rank_offsets: torch.Tensor,
    unique_count: torch.Tensor,
    recon_dst: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    op = _GATHER_OWNERS[handle]
    runtime = op.runtime
    cache_2d = cache.view(int(cache.shape[0]), -1) if cache.ndim == 3 else cache
    if cache_2d.is_cuda:
        capture = getattr(runtime, "capture", None)
        if (
            torch.cuda.is_current_stream_capturing()
            and callable(capture)
            and not _runtime_in_capture_context(runtime)
        ):
            with enter_runtime_capture(
                runtime,
                stream=torch.cuda.current_stream(cache_2d.device),
                accepts_stream=op._accepts_stream,
            ):
                gathered = runtime.gather_dedup(
                    unique_keys,
                    rank_offsets,
                    unique_count,
                    cache_2d,
                )
        else:
            gathered = runtime.gather_dedup(
                unique_keys,
                rank_offsets,
                unique_count,
                cache_2d,
            )
        src_u64 = gathered.view(-1, _LATENT_RECORD_U64) if gathered.dtype == torch.int64 else gathered.view(torch.uint8).view(-1).view(torch.int64).view(-1, _LATENT_RECORD_U64)
        dst_u64 = recon_dst.view(torch.uint8).view(-1).view(torch.int64).view(-1, _LATENT_RECORD_U64)
        grid = (min(int(op.max_unique), 512),)
        with torch.cuda.device(cache_2d.device):
            _copy_dedup_kv_to_recon_kernel[grid](
                src_u64,
                dst_u64,
                unique_count,
                RECORD_U64=_LATENT_RECORD_U64,
                BLOCK_U64=max(128, triton.next_power_of_2(_LATENT_RECORD_U64)),
                num_warps=4,
            )
    else:
        gathered = runtime.gather_dedup(
            unique_keys,
            rank_offsets,
            unique_count,
            cache_2d,
        )
        cnt = int(unique_count.reshape(()).item())
        if cnt > 0:
            recon_dst.view(-1, LATENT_RECORD_BYTES)[:cnt].copy_(
                gathered.view(-1, LATENT_RECORD_BYTES)[:cnt]
            )


@_glm54_dcp_kv_gather_dedup_to_recon_op.register_fake
def _glm54_dcp_kv_gather_dedup_to_recon_fake(
    cache, unique_keys, rank_offsets, unique_count, recon_dst, dependencies, handle
):
    pass


class PreparedGlm54DCPKVGather:
    """Zero-overflow deduplicated sparse DCP KV gather for GLM-5.4 prefill (flashinfer#822).

    At each full-indexer layer (21 layers), ``compact()`` deduplicates ``topk_indices``
    into at most ``max_unique`` physical KV records (zero host sync). At every attention
    layer (all 106 effective layers), ``gather_to_recon()`` pushes ONLY those unique
    records over PCIe SM-P2P and copies them locally into ``recon_buffer[:unique_count]``.
    If ``total_unique > max_unique``, ``overflow[0] == True``, ``gather_to_recon()``
    transfers 0 bytes, and the caller's conditional ``dcp_kv_recon`` falls back cleanly
    to full ``[0, end_sp)`` reconstruction — guaranteeing 0-ULP bit-exact output.
    """

    def __init__(
        self,
        *,
        rows: int,
        topk: int = 2048,
        max_superpages: int,
        world_size: int = 3,
        dcp: Glm54DCPContext,
        session,
        device,
    ) -> None:
        self.rows = int(rows)
        self.topk = int(topk)
        self.max_superpages = int(max_superpages)
        self.world_size = int(world_size)
        self.runtime = dcp.kv_gather
        if self.runtime is None:
            raise ValueError("PreparedGlm54DCPKVGather requires dcp.kv_gather runtime")
        self.max_unique = int(self.runtime.max_rows) * int(self.runtime.topk)
        cap_fn = getattr(self.runtime, "capture", None)
        self._accepts_stream = _capture_accepts_stream(cap_fn) if callable(cap_fn) else False
        self.handle = next(_GATHER_HANDLES)
        _GATHER_OWNERS[self.handle] = self

        dev = torch.device(device)
        if dev.type == "cuda":
            prep_fn = getattr(self.runtime, "prepare_dedup_kernel", None)
            if callable(prep_fn):
                register_finalizer(session, lambda fn=prep_fn: fn())
            register_finalizer(session, lambda d=dev: warmup_copy_dedup_kv_to_recon(d))
            register_finalizer(
                session,
                lambda d=dev, r=self.rows, k=self.topk, w=self.world_size, mu=self.max_unique, sp=self.max_superpages: (
                    warmup_dcp_compact_keys(
                        d,
                        rows=r,
                        topk=k,
                        world_size=w,
                        max_unique=mu,
                        max_superpages=sp,
                    )
                ),
            )

    def compact(
        self,
        global_indices: torch.Tensor,
        page_table: torch.Tensor,
    ) -> DCPDedupBundle:
        dev = global_indices.device
        unique_keys = torch.empty((self.max_unique,), dtype=torch.int64, device=dev)
        rank_offsets = torch.empty((self.world_size + 1,), dtype=torch.int32, device=dev)
        unique_count = torch.empty((1,), dtype=torch.int32, device=dev)
        overflow = torch.empty((1,), dtype=torch.bool, device=dev)
        effective_topk = torch.empty_like(global_indices)
        _glm54_dcp_compact_keys_op(
            global_indices.contiguous(),
            page_table[:1].contiguous() if int(page_table.shape[0]) > 1 else page_table.contiguous(),
            unique_keys,
            rank_offsets,
            unique_count,
            overflow,
            effective_topk,
            self.world_size,
            self.max_unique,
        )
        return DCPDedupBundle(
            unique_keys=unique_keys,
            rank_offsets=rank_offsets,
            unique_count=unique_count,
            overflow=overflow,
            effective_topk=effective_topk,
        )

    def gather_to_recon(
        self,
        cache: torch.Tensor,
        bundle: DCPDedupBundle,
        recon_dst: torch.Tensor,
        *,
        dependencies: tuple[torch.Tensor, ...] = (),
    ) -> torch.Tensor:
        _glm54_dcp_kv_gather_dedup_to_recon_op(
            cache,
            bundle.unique_keys,
            bundle.rank_offsets,
            bundle.unique_count,
            recon_dst,
            [*dependencies, cache, bundle.unique_keys, bundle.rank_offsets, bundle.unique_count],
            self.handle,
        )
        return recon_dst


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
    kv_reconstruct: object | None = None
    kv_gather: object | None = None
    recon_buffer: torch.Tensor | None = None
    index_recon_buffer: torch.Tensor | None = None
    declaration_examples: dict[tuple[object, ...], torch.Tensor] = field(
        default_factory=dict, compare=False, repr=False
    )

    def latent_recon_view(self, max_superpages: int) -> torch.Tensor:
        """Return contiguous ``[max_sp * degree, 64, 656]`` uint8 view into shared ``recon_buffer``."""
        if self.recon_buffer is None:
            raise ValueError("Glm54DCPContext.recon_buffer is not allocated")
        pages = int(max_superpages) * self.shards.world
        need = pages * _LATENT_PAGE_BYTES
        flat = self.recon_buffer.view(-1)
        if need > flat.numel():
            raise ValueError(
                f"recon_buffer ({flat.numel()} B) too small for {max_superpages} latent superpages ({need} B)"
            )
        return flat[:need].view(pages, LOCAL_PAGE_RECORDS, LATENT_RECORD_BYTES)

    def index_recon_views(self, max_superpages: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return two disjoint ``[max_sp * degree, 8448]`` uint8 views (raw, planar) in ``index_recon_buffer``."""
        backing = self.index_recon_buffer if self.index_recon_buffer is not None else self.recon_buffer
        if backing is None:
            raise ValueError("Glm54DCPContext index_recon_buffer / recon_buffer is not allocated")
        pages = int(max_superpages) * self.shards.world
        need = pages * _INDEX_PAGE_BYTES
        flat = backing.view(-1)
        if 2 * need > flat.numel():
            raise ValueError(
                f"index_recon_buffer ({flat.numel()} B) too small for raw+planar index ({2 * need} B)"
            )
        return (
            flat[:need].view(pages, _INDEX_PAGE_BYTES),
            flat[need : 2 * need].view(pages, _INDEX_PAGE_BYTES),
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
        """DCP subgroup SM-P2P runtimes that must enter ``capture()`` during CUDA graph recording."""
        items: list[object] = [self.topk_allgather, self.head_allgather]
        if (
            self.topk_2048 is not None
            and callable(getattr(self.topk_2048, "fused_merge", None))
            and callable(getattr(self.topk_2048, "capture", None))
        ):
            items.append(self.topk_2048)
        if self.kv_reconstruct is not None:
            items.append(self.kv_reconstruct)
        if self.kv_gather is not None:
            items.append(self.kv_gather)
        return tuple(items)

    def close_resources(self) -> tuple[object, ...]:
        """Close subgroup collectives before destroying the underlying ProcessGroup."""
        items: list[object] = [self.topk_2048, self.topk_allgather, self.head_allgather]
        if self.kv_reconstruct is not None:
            items.append(self.kv_reconstruct)
        if self.kv_gather is not None:
            items.append(self.kv_gather)
        if self.subgroup_closer is not None:
            items.append(self.subgroup_closer)
        return tuple(items)


__all__ = [
    "DCPDedupBundle",
    "DCP_DEDUP_MAX_ROWS",
    "DCP_FUSED_TOPK_MAX_ROWS",
    "DCP_KV_GATHER_MAX_ROWS",
    "DCP_KV_GATHER_MAX_UNIQUE",
    "DCP_SLICE_ROWS",
    "DCP_TOPK_MAX_ROWS",
    "DCPShards",
    "GROUP_TOKENS",
    "Glm54DCPContext",
    "LOCAL_PAGE_RECORDS",
    "PreparedGlm54DCPIndexReconstruct",
    "PreparedGlm54DCPKVGather",
    "PreparedGlm54DCPKVReconstruct",
    "PreparedGlm54DCPTopK",
    "ProcessGroupCloser",
    "SUPPORTED_DCP_DEGREES",
    "align_dcp_context",
    "filter_global_to_local_physical",
    "subgroup_head_widths",
    "uninterleave_glm54_planar_index_reference",
    "warmup_copy_dedup_kv_to_recon",
    "warmup_dcp_compact_keys",
    "warmup_filter_global_to_local_physical",
    "warmup_uninterleave_glm54_planar_index",
]
