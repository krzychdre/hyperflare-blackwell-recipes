# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit tests for GLM-5.4 prefill/decode hoisting and chunk=16384 geometry."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyperflare_recipes.recipes.glm54.contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    PAGE_RECORDS,
)
from hyperflare_recipes.recipes.glm54.dcp_tp6 import DCPDedupBundle, DCPShards
from hyperflare_recipes.recipes.glm54.indexer import INDEX_TOPK
from hyperflare_recipes.recipes.glm54.mla import ABSORBED_HEAD_DIM, DCPTailPad, PreparedGlm54MLA
from hyperflare_recipes.recipes.glm54.sharding import (
    max_local_attention_heads,
    max_local_moe_intermediate_size,
)
from ignition.components.capacity import prefill_capacities


def test_prefill_chunk_16384_and_12288_capacities_and_dcp_geometry():
    for chunk in (8192, 12288, 16384):
        caps = prefill_capacities(chunk)
        small = tuple(c for c in (64, 128) if c < chunk and c not in caps)
        all_caps = (*small, *caps)
        assert all_caps[-1] == chunk
        assert all(c % 64 == 0 for c in all_caps)
        half = chunk // 2
        assert half % 64 == 0
    assert max_local_attention_heads(6) == 16
    assert max_local_moe_intermediate_size(6) == 384
    assert LATENT_RECORD_BYTES == 656
    assert INDEX_RECORD_BYTES == 132
    assert PAGE_RECORDS * 3 == 192


def test_dcp_tail_pad_allocate_and_exact_parity():
    rows = 96
    step = 64
    pad = step - (rows % step)
    dev = torch.device("cpu")
    tail_pad = DCPTailPad.allocate(
        pad,
        head_counts=(16, 8, 8, 16, 8, 8),
        topk=INDEX_TOPK,
        swa_width=LOOP_SWA_WINDOW,
        device=dev,
    )
    assert len(tail_pad.q_zeros_by_heads) == 2
    assert tail_pad.q_zeros(8).shape == (pad, 8, ABSORBED_HEAD_DIM)
    assert tail_pad.q_zeros(16).shape == (pad, 16, ABSORBED_HEAD_DIM)
    assert torch.count_nonzero(tail_pad.q_zeros(8)) == 0
    assert torch.count_nonzero(tail_pad.q_zeros(16)) == 0
    assert torch.equal(tail_pad.idx_neg1, torch.full((pad, INDEX_TOPK), -1, dtype=torch.int32))
    assert torch.equal(tail_pad.zero_1d, torch.zeros((pad,), dtype=torch.int32))
    assert tail_pad.swa_neg1 is not None
    assert torch.equal(tail_pad.swa_neg1, torch.full((pad, LOOP_SWA_WINDOW), -1, dtype=torch.int32))


def _make_stub_dcp_mla(*, heads: int, dual_bank: bool, slice_rows: int = 64):
    obj = PreparedGlm54MLA.__new__(PreparedGlm54MLA)
    obj.heads = heads
    obj.dual_bank = dual_bank
    obj.dcp_slice_rows = slice_rows
    obj.dcp = SimpleNamespace(shards=DCPShards(rank=0, world=3))
    obj.cache = torch.empty((1, 1), dtype=torch.uint8)
    recorded_calls: list[tuple[torch.Tensor, ...]] = []

    def _q_gather(q_chunk):
        # Simple deterministic 3x expansion for CPU parity check.
        return q_chunk.repeat(1, 3, 1)[:, :32, :]

    def _attention(q_32, idx_chunk, vis_chunk, sel_chunk, **kwargs):
        recorded_calls.append(
            (
                q_32.clone(),
                idx_chunk.clone(),
                vis_chunk.clone(),
                sel_chunk.clone(),
                kwargs.get("extra_selected").clone() if kwargs.get("extra_selected") is not None else torch.empty(0),
                kwargs.get("extra_selected_lengths").clone()
                if kwargs.get("extra_selected_lengths") is not None
                else torch.empty(0),
            )
        )
        out = q_32[:, :heads, :4].float() + sel_chunk[:, None, None].float() * 0.01
        lse = torch.zeros((q_32.shape[0], 32), dtype=torch.float32)
        return out, lse

    _attention.output = None

    def _lse_combine(partial_32, lse_32):
        return partial_32

    _lse_combine._use_fused = False

    obj.dcp_q_gather = _q_gather
    obj.attention = _attention
    obj.dcp_lse_combine = _lse_combine
    return obj, recorded_calls


def test_attend_dcp_functional_pads_tail_slice_from_template():
    torch.manual_seed(0)
    rows = 96
    step = 64
    count = rows % step
    pad = step - count
    for dual_bank in (False, True):
        for heads in (8, 16):
            mla, calls = _make_stub_dcp_mla(heads=heads, dual_bank=dual_bank, slice_rows=step)
            q = torch.randn((rows, heads, ABSORBED_HEAD_DIM), dtype=torch.bfloat16)
            idx = torch.randint(0, 1024, (rows, INDEX_TOPK), dtype=torch.int32)
            vis = torch.randint(1, 2000, (rows,), dtype=torch.int32)
            sel = torch.randint(1, INDEX_TOPK, (rows,), dtype=torch.int32)
            swa_i = torch.randint(0, 128, (rows, LOOP_SWA_WINDOW), dtype=torch.int32) if dual_bank else None
            swa_l = torch.randint(0, LOOP_SWA_WINDOW, (rows,), dtype=torch.int32) if dual_bank else None
            tail_pad = DCPTailPad.allocate(
                pad,
                head_counts=(heads,),
                topk=INDEX_TOPK,
                swa_width=(LOOP_SWA_WINDOW if dual_bank else None),
                device=torch.device("cpu"),
            )

            mla._attend_dcp_functional(
                q,
                idx,
                vis,
                sel,
                resolved_extra_cache=None,
                swa_indices=swa_i,
                swa_lengths=swa_l,
                dcp_tail_pad=tail_pad,
            )

            assert len(calls) == 2
            full_slice, tail_slice = calls
            assert full_slice[0].shape[0] == step
            assert torch.equal(tail_slice[0][:count], q[step:].repeat(1, 3, 1)[:, :32, :])
            assert torch.equal(tail_slice[1][:count], idx[step:])
            assert torch.equal(tail_slice[2][:count], vis[step:])
            assert torch.equal(tail_slice[3][:count], sel[step:])
            assert torch.count_nonzero(tail_slice[0][count:]) == 0
            assert torch.equal(tail_slice[1][count:], torch.full((pad, INDEX_TOPK), -1, dtype=torch.int32))
            assert torch.equal(tail_slice[2][count:], torch.zeros((pad,), dtype=torch.int32))
            assert torch.equal(tail_slice[3][count:], torch.zeros((pad,), dtype=torch.int32))
            if dual_bank:
                assert torch.equal(
                    tail_slice[4][count:], torch.full((pad, LOOP_SWA_WINDOW), -1, dtype=torch.int32)
                )
                assert torch.equal(tail_slice[5][count:], torch.zeros((pad,), dtype=torch.int32))
            else:
                assert tail_slice[4].numel() == 0
                assert tail_slice[5].numel() == 0


def test_mla_dedup_prefill_hoists_zero_sp_and_end_sp_override():
    # Minimal check of the hoisted zero_sp / end_sp_override contract in mla.forward() dedup branch.
    for overflow_flag in (False, True):
        captured: list[tuple[torch.Tensor, torch.Tensor]] = []
        obj = PreparedGlm54MLA.__new__(PreparedGlm54MLA)
        obj._functional = True
        obj.cache_only = False
        obj.dual_bank = False
        obj.mode = "prefill"
        obj.heads = 8
        obj.dcp_slice_rows = 64
        obj._dcp_recon_prefill = True
        obj._dcp_dedup_prefill = True
        obj._recon_max_superpages = 16
        obj.mrope_section = (16, 24, 24)
        obj.position_axes = (0, 1, 2)
        obj.q_a_eps = 1e-6
        obj.kv_a_eps = 1e-6
        obj.q_a_layernorm_weight = torch.ones(2048, dtype=torch.bfloat16)
        obj.kv_a_layernorm_weight = torch.ones(512, dtype=torch.bfloat16)
        obj.inv_freq = torch.ones(32, dtype=torch.float32)
        obj.cache = torch.empty((1, 64, LATENT_RECORD_BYTES), dtype=torch.uint8)
        obj.extra_cache = None
        obj.indexer = None
        obj.swa_slot_builder = None
        recon_buf = torch.empty((16 * 3 * 64 * LATENT_RECORD_BYTES,), dtype=torch.uint8)
        obj.dcp = SimpleNamespace(
            shards=DCPShards(rank=0, world=3),
            latent_recon_view=lambda sp: recon_buf[: sp * 3 * 64 * LATENT_RECORD_BYTES].view(
                sp * 3, 64, LATENT_RECORD_BYTES
            ),
        )
        obj.dcp_kv_gather = SimpleNamespace(gather_to_recon=lambda *a, **kw: None)

        def _recon_full(*a, start_sp=None, end_sp=None, **kw):
            captured.append((start_sp, end_sp))
            return recon_buf, end_sp

        obj.dcp_kv_recon = SimpleNamespace(page_tokens=192, reconstruct_full=_recon_full)
        rows = 8
        q_proj = torch.zeros((rows, 2048 + 512 + 64), dtype=torch.bfloat16)
        obj.projections = {
            "qkv_a_proj": lambda x: q_proj,
            "q_b_proj": lambda x: torch.zeros((rows, 8 * 256), dtype=torch.bfloat16),
            "o_proj": lambda x: torch.zeros((rows, 6144), dtype=torch.bfloat16),
        }
        obj.query_absorption = lambda x, output=None: output.zero_()
        obj.writer = lambda *a, **kw: None

        class _Attn:
            output = None
            return_lse = False

            def attend_and_expand(self, *a, **kw):
                return torch.zeros((rows, 8, 256), dtype=torch.bfloat16)

        obj.attention = _Attn()
        obj.value_expansion = SimpleNamespace(weight=torch.zeros((8, 256, 512), dtype=torch.bfloat16))
        meta = SimpleNamespace(
            positions=torch.arange(rows, dtype=torch.int64),
            block_table=torch.zeros((1, 16), dtype=torch.int32),
            token_slots=torch.arange(rows, dtype=torch.int64),
        )
        bundle = DCPDedupBundle(
            unique_keys=torch.zeros((8,), dtype=torch.int64),
            rank_offsets=torch.zeros((4,), dtype=torch.int32),
            unique_count=torch.tensor([8], dtype=torch.int32),
            overflow=torch.tensor([overflow_flag], dtype=torch.bool),
            effective_topk=torch.zeros((rows, INDEX_TOPK), dtype=torch.int32),
        )
        hoisted_zero = torch.zeros((1,), dtype=torch.int32)
        hoisted_end = torch.tensor([5], dtype=torch.int32)
        with (
            patch(
                "hyperflare_recipes.recipes.glm54.mla.glm54_fused_qkv_rms_norm",
                lambda *a, **kw: (
                    torch.zeros((rows, 2048), dtype=torch.bfloat16),
                    torch.zeros((rows, 512), dtype=torch.bfloat16),
                ),
            ),
            patch("hyperflare_recipes.recipes.glm54.mla.glm54_mrope_qk", lambda *a, **kw: None),
            patch(
                "hyperflare_recipes.recipes.glm54.mla._compute_sp_bounds",
                side_effect=AssertionError("_compute_sp_bounds must not run when end_sp_override is hoisted"),
            ),
        ):
            obj.forward(
                torch.zeros((rows, 6144), dtype=torch.bfloat16),
                meta,
                prev_topk_indices=torch.zeros((rows, INDEX_TOPK), dtype=torch.int32),
                prev_selected_lengths=torch.full((rows,), 8, dtype=torch.int32),
                prev_dedup=bundle,
                end_sp_override=hoisted_end,
                zero_sp=hoisted_zero,
            )
        assert len(captured) == 1
        start_sp, end_sp = captured[0]
        assert start_sp is hoisted_zero
        expected_end = torch.tensor([5 if overflow_flag else 0], dtype=torch.int32)
        assert torch.equal(end_sp, expected_end)
