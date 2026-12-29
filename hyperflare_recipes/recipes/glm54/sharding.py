# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 tensor-parallel geometry kept free of PyTorch imports (imported by ``recipe.py``)."""

from __future__ import annotations

SUPPORTED_WORLD_SIZES: tuple[int, ...] = (1, 2, 4, 6, 8)
# On TP6 PCIe (with GPU 3 temporarily Gen5 x4) + flashinfer b81d2bd2d at HIDDEN=6144,
# PCIeTwoShotBF16 beats fused one-shot Add/RMSNorm at EVERY T >= 1 (including T=1: 1.55 vs 2.04 ms
# across 106L, T=2: 1.81 vs 3.27 ms, T=4: 2.39 vs 5.46 ms) and eliminates oneshot BF16 norm drift.
TP6_FUSED_REDUCE_MAX_ROWS: int = 0

# Period-3 exact zero-padding partitions for TP6 (6 = 2 * 3, 75 MoE = 25 * 3, 78 Attn = 26 * 3).
_TP6_MOE_CYCLE_64: tuple[int, ...] = (384, 320, 320, 384, 320, 320)    # sum = 2048, % 64 == 0
_TP6_MOE_CYCLE_128: tuple[int, ...] = (384, 384, 256, 384, 384, 256)   # sum = 2048, % 128 == 0
_TP6_SHARED_CYCLE: tuple[int, ...] = (256, 384, 384, 256, 384, 384)    # sum = 2048, % 128 == 0 (counter-phase)
_TP6_HEAD_CYCLE: tuple[int, ...] = (16, 8, 8, 16, 8, 8)                # sum = 64,   % 8 == 0
_TP6_MTP_HEADS: tuple[int, ...] = (8, 16, 8, 8, 16, 8)                 # sum = 64, counter-phase to MTP routed MoE


def _rotated_widths(cycle: tuple[int, ...], phase: int) -> tuple[int, ...]:
    n = len(cycle)
    return tuple(cycle[(r + phase) % n] for r in range(n))


def _slice_from_widths(widths: tuple[int, ...], rank: int) -> tuple[int, int]:
    start = sum(widths[:rank])
    return start, start + widths[rank]


def max_local_attention_heads(world_size: int, total_heads: int = 64) -> int:
    if world_size in (1, 2, 4, 8):
        return total_heads // world_size
    if world_size == 6 and total_heads == 64:
        return 16
    raise ValueError(f"unsupported GLM-5.4 world_size={world_size} for total_heads={total_heads}")


def max_local_moe_intermediate_size(world_size: int, intermediate_size: int = 2048) -> int:
    if world_size in (1, 2, 4, 8):
        return intermediate_size // world_size
    if world_size == 6 and intermediate_size == 2048:
        return 384
    raise ValueError(f"unsupported GLM-5.4 world_size={world_size} for intermediate_size={intermediate_size}")


def layer_attention_head_widths(world_size: int, layer_index: int, total_heads: int = 64) -> tuple[int, ...]:
    if world_size in (1, 2, 4, 8):
        return (total_heads // world_size,) * world_size
    if world_size == 6 and total_heads == 64:
        if layer_index == 78:
            return _TP6_MTP_HEADS
        # Phase shifted by +1 relative to MoE so heavy attention & heavy MoE sit on different GPUs.
        return _rotated_widths(_TP6_HEAD_CYCLE, (layer_index + 1) % 3)
    raise ValueError(f"unsupported GLM-5.4 world_size={world_size} for total_heads={total_heads}")


def layer_attention_head_range(
    rank: int, world_size: int, layer_index: int, total_heads: int = 64
) -> tuple[int, int]:
    widths = layer_attention_head_widths(world_size, layer_index, total_heads)
    return _slice_from_widths(widths, rank)


def layer_moe_intermediate_range(
    rank: int,
    world_size: int,
    layer_index: int,
    intermediate_size: int = 2048,
    *,
    align128: bool = False,
) -> tuple[int, int]:
    if world_size in (1, 2, 4, 8):
        local = intermediate_size // world_size
        return rank * local, (rank + 1) * local
    if world_size == 6 and intermediate_size == 2048:
        cycle = _TP6_MOE_CYCLE_128 if align128 else _TP6_MOE_CYCLE_64
        phase = (layer_index - 3) % 3 if 3 <= layer_index < 78 else 0
        return _slice_from_widths(_rotated_widths(cycle, phase), rank)
    raise ValueError(f"unsupported GLM-5.4 world_size={world_size} for intermediate_size={intermediate_size}")


def layer_shared_intermediate_range(
    rank: int, world_size: int, layer_index: int, intermediate_size: int = 2048
) -> tuple[int, int]:
    if world_size in (1, 2, 4, 8):
        local = intermediate_size // world_size
        return rank * local, (rank + 1) * local
    if world_size == 6 and intermediate_size == 2048:
        phase = (layer_index - 3) % 3 if 3 <= layer_index < 78 else 0
        return _slice_from_widths(_rotated_widths(_TP6_SHARED_CYCLE, phase), rank)
    raise ValueError(f"unsupported GLM-5.4 world_size={world_size} for intermediate_size={intermediate_size}")


def tp6_phase_variant(rank: int, world_size: int) -> str | None:
    """Period-3 rank cohort tag: pairs (0,3), (1,4), (2,5) share identical compiled graphs."""
    return f"tp6p{rank % 3}" if world_size == 6 else None


def append_phase_variant(base: str, rank: int, world_size: int) -> str:
    tag = tp6_phase_variant(rank, world_size)
    return base if tag is None else f"{base}.{tag}"


def align_dcp_context(context: int, page_tokens: int) -> int:
    """Round ``context`` down to the largest multiple of ``page_tokens``."""
    if type(context) is not int or context <= 0:
        raise ValueError(f"context must be a positive integer, got {context!r}")
    if type(page_tokens) is not int or page_tokens <= 0:
        raise ValueError(f"page_tokens must be a positive integer, got {page_tokens!r}")
    return (context // page_tokens) * page_tokens
