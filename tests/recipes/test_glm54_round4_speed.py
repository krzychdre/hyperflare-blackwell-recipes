# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for GLM-5.4 TP6 Round 4 speed optimizations."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from hyperflare_recipes.recipes.glm54.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm54.dcp import (
    Glm54DCPContext,
    DCPShards,
    _compute_sp_bounds,
    uninterleave_glm54_planar_index_reference,
)
from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata
from hyperflare_recipes.recipes.glm54.stack import (
    _compute_shared_ring_layer_offsets_u64,
    _slice_prefill_index_metadata,
)


def test_compute_sp_bounds_overlap_and_empty_half_b():
    page_tokens = 192
    max_sp = 64
    # Half A ends mid-superpage (pos=4159 -> 4159 // 192 + 1 = 22)
    pos_a = torch.arange(64, 64 + 4096, dtype=torch.int64)
    start_a, end_a = _compute_sp_bounds(pos_a, page_tokens=page_tokens, max_superpages=max_sp)
    assert int(start_a.item()) == 0
    assert int(end_a.item()) == 22

    # Active Half B overlaps by 1 superpage (prev_end_sp - 1 = 21)
    pos_b = torch.arange(64 + 4096, 64 + 6000, dtype=torch.int64)
    start_b, end_b = _compute_sp_bounds(
        pos_b, page_tokens=page_tokens, max_superpages=max_sp, prev_end_sp=end_a
    )
    assert int(start_b.item()) == 21
    assert int(end_b.item()) == (6063 // 192) + 1

    # Entirely inactive Half B (all positions == -1) -> start_sp == end_sp == 0
    pos_empty = torch.full((4096,), -1, dtype=torch.int64)
    start_e, end_e = _compute_sp_bounds(
        pos_empty, page_tokens=page_tokens, max_superpages=max_sp, prev_end_sp=end_a
    )
    assert int(start_e.item()) == 0
    assert int(end_e.item()) == 0


def test_slice_prefill_index_metadata_mrope_contiguous():
    T = 8192
    H = 4096
    mrope = torch.arange(3 * T, dtype=torch.int64).view(3, T)
    idx = IndexMetadata(
        positions=torch.arange(T, dtype=torch.int64),
        mrope_positions=mrope,
        token_slots=torch.arange(T, dtype=torch.int64),
        swa_token_slots=None,
        requests=torch.zeros((T,), dtype=torch.int32),
        state_slots=torch.ones((1,), dtype=torch.int64),
        query_start_loc=torch.tensor([0, 6000], dtype=torch.int32),
        block_table=torch.zeros((1, 48), dtype=torch.int32),
        swa_block_table=None,
        num_tokens=torch.tensor([6000], dtype=torch.int32),
        num_seqs=torch.tensor([1], dtype=torch.int32),
    )
    half_a = _slice_prefill_index_metadata(idx, 0, H, H)
    half_b = _slice_prefill_index_metadata(idx, H, T, H)

    assert half_a.mrope_positions.is_contiguous()
    assert half_b.mrope_positions.is_contiguous()
    assert half_a.mrope_positions.stride() == (H, 1)
    assert half_b.mrope_positions.stride() == (H, 1)
    assert int(half_a.num_tokens.item()) == 4096
    assert int(half_b.num_tokens.item()) == 1904
    assert half_b.query_start_loc.tolist() == [0, 1904]


def test_dcp_context_separate_index_recon_buffer():
    lat_buf = torch.zeros((12, 64, 656), dtype=torch.uint8)
    idx_buf = torch.zeros((24, 64 * 132), dtype=torch.uint8)
    ctx = Glm54DCPContext(
        shards=DCPShards.on(0, 3, torch.device("cpu")),
        subgroup_index=0,
        topk_2048=None,
        topk_allgather=None,
        head_allgather=None,
        coordinator=None,
        recon_buffer=lat_buf,
        index_recon_buffer=idx_buf,
    )
    lat_v = ctx.latent_recon_view(4)
    raw_v, planar_v = ctx.index_recon_views(4)
    assert lat_v.untyped_storage().data_ptr() != raw_v.untyped_storage().data_ptr()
    assert raw_v.data_ptr() != planar_v.data_ptr()


def test_uninterleave_reference_start_superpage_matches_full():
    max_sp = 6
    world = 3
    page_bytes = 64 * 132
    raw = torch.randint(0, 256, (max_sp * world, page_bytes), dtype=torch.uint8)
    full = uninterleave_glm54_planar_index_reference(raw, world=world, active_superpages=max_sp)
    inc = uninterleave_glm54_planar_index_reference(raw, world=world, active_superpages=3)
    uninterleave_glm54_planar_index_reference(
        raw, world=world, start_superpage=2, active_superpages=max_sp, out=inc
    )
    assert torch.equal(inc, full)


def test_prefill_capacities_and_speculative_widths_round4():
    from hyperflare_recipes.recipes.glm54.recipe import RECIPE
    from ignition.parameters import SpeculationParameters

    class _Stub:
        prefill_chunk_size = 8192

    caps = PreparationConfig.prefill_capacities.fget(_Stub())
    assert 64 in caps and 128 in caps
    assert caps[:2] == (64, 128)

    mock_cfg = object.__new__(PreparationConfig)
    object.__setattr__(
        mock_cfg,
        "parameters",
        dataclasses.replace(
            RECIPE.parameters,
            prefill_chunk=8192,
            speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=128),
        ),
    )
    assert mock_cfg.speculative_widths == (1, 2, 3, 4, 5, 6, 8)


def test_shared_ring_layer_offsets_validation():
    pool = torch.zeros((4, 3, 128, 656), dtype=torch.uint8)
    rings = [pool[:, i] for i in range(3)]
    offsets = _compute_shared_ring_layer_offsets_u64(rings)
    assert offsets is not None and len(offsets) == 3
    assert offsets == (0, 128 * 82, 2 * 128 * 82)
    # Disjoint storage returns None
    assert _compute_shared_ring_layer_offsets_u64([torch.zeros((4, 128, 656), dtype=torch.uint8) for _ in range(3)]) is None


def test_dcp_mla_no_forward_time_sp_attr_pins():
    from pathlib import Path

    from hyperflare_recipes.recipes.glm54 import dcp as dcp_mod
    from hyperflare_recipes.recipes.glm54 import mla as mla_mod

    assert hasattr(dcp_mod.PreparedGlm54DCPKVReconstruct, "_reconstruct_range")
    for mod in (dcp_mod, mla_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        for forbidden in ("self.last_start_sp", "self.last_end_sp", "self._last_end_sp"):
            assert forbidden not in src, f"unexpected forward-time attribute pin {forbidden!r} in {mod.__file__}"
