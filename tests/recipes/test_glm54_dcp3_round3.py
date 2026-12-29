# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for GLM-5.4 Zero-Pad TP6 Round 3 optimizations."""

from __future__ import annotations

import torch

from hyperflare_recipes.recipes.glm54.dcp import (
    DCP_SLICE_ROWS,
    DCP_TOPK_MAX_ROWS,
    DCPShards,
    Glm54DCPContext,
    _INDEX_DATA_GROUP_BYTES,
    _INDEX_DATA_PAGE_BYTES,
    _INDEX_PAGE_BYTES,
    _INDEX_SCALE_GROUP_BYTES,
    _LATENT_PAGE_BYTES,
    uninterleave_glm54_planar_index_reference,
)
from hyperflare_recipes.recipes.glm54.sharding import TP6_FUSED_REDUCE_MAX_ROWS


def test_tp6_round3_constants_and_decode_bounds():
    assert TP6_FUSED_REDUCE_MAX_ROWS == 0
    assert DCP_SLICE_ROWS == 64
    assert DCP_TOPK_MAX_ROWS == 64


def test_uninterleave_glm54_planar_index_reference_bijection():
    world = 3
    max_sp = 4
    # Build synthetic global tokens: token g has data plane bytes = (g % 251) and scale byte = (g % 199).
    global_tokens = max_sp * world * 64
    raw = torch.zeros((max_sp, world, _INDEX_PAGE_BYTES), dtype=torch.uint8)
    for g in range(global_tokens):
        sp = g // 192
        within = g % 192
        grp = within // 4
        r = grp % world
        cyc = grp // world
        tok_in_grp = within % 4
        local_rec = cyc * 4 + tok_in_grp
        raw[sp, r, local_rec * 128 : (local_rec + 1) * 128] = g % 251
        raw[sp, r, _INDEX_DATA_PAGE_BYTES + local_rec * 4 : _INDEX_DATA_PAGE_BYTES + (local_rec + 1) * 4] = g % 199

    planar = uninterleave_glm54_planar_index_reference(raw.view(max_sp * world, _INDEX_PAGE_BYTES), world=world)
    assert planar.shape == (max_sp * world, _INDEX_PAGE_BYTES)
    for g in range(global_tokens):
        p = g // 64
        off = g % 64
        assert torch.all(planar[p, off * 128 : (off + 1) * 128] == (g % 251))
        assert torch.all(
            planar[p, _INDEX_DATA_PAGE_BYTES + off * 4 : _INDEX_DATA_PAGE_BYTES + (off + 1) * 4] == (g % 199)
        )


def test_dcp_context_recon_views_disjoint_and_sized():
    max_sp = 5461
    degree = 3
    recon_buf = torch.empty((max_sp * degree, 64, 656), dtype=torch.uint8)
    ctx = Glm54DCPContext(
        shards=DCPShards.on(0, degree, "cpu", global_rank=0, tp_world=6),
        subgroup_index=0,
        topk_2048=object(),
        topk_allgather=object(),
        head_allgather=object(),
        coordinator=object(),
        kv_reconstruct=object(),
        recon_buffer=recon_buf,
    )
    lat = ctx.latent_recon_view(max_sp)
    assert lat.shape == (max_sp * degree, 64, 656)
    assert lat.numel() == max_sp * degree * _LATENT_PAGE_BYTES

    raw_i, planar_i = ctx.index_recon_views(max_sp)
    assert raw_i.shape == (max_sp * degree, _INDEX_PAGE_BYTES)
    assert planar_i.shape == (max_sp * degree, _INDEX_PAGE_BYTES)
    # Disjoint byte ranges inside shared recon_buffer.
    assert raw_i.storage_offset() + raw_i.numel() <= planar_i.storage_offset()
    assert planar_i.storage_offset() + planar_i.numel() <= recon_buf.numel()
    assert ctx.kv_reconstruct in ctx.capture_collectives()
    assert ctx.kv_reconstruct in ctx.close_resources()
