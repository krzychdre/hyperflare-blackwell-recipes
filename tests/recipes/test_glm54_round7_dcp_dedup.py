# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for GLM-5.4 TP6 Round 7 (dedup sparse KV gather, fused small-M Top-K, 0-ULP norms)."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from hyperflare_recipes.recipes.glm54.dcp_tp6 import (
    DCP_DEDUP_MAX_ROWS,
    DCP_FUSED_TOPK_MAX_ROWS,
    DCP_KV_GATHER_MAX_ROWS,
    DCP_KV_GATHER_MAX_UNIQUE,
    DCPShards,
    GROUP_TOKENS,
    Glm54DCPContext,
    LOCAL_PAGE_RECORDS,
    PreparedGlm54DCPKVGather,
    PreparedGlm54DCPTopK,
    _compact_keys_single_or_hierarchical,
    _glm54_dcp_compact_keys_op,
)


def _decode_i64_key(key: int) -> tuple[int, int, int, int]:
    """Decode canonical 64-bit physical key into (owner, oob, phys_page, off_in_page)."""
    off = key & ((1 << 10) - 1)
    page = (key >> 10) & ((1 << 47) - 1)
    oob = (key >> 57) & 1
    owner = (key >> 58) & 0x1F
    return owner, oob, page, off


def _expected_key(global_tok: int, page_table_row: list[int], world: int = 3) -> tuple[int, int, int, int]:
    grp = global_tok // GROUP_TOKENS
    owner = grp % world
    local_idx = (grp // world) * GROUP_TOKENS + (global_tok % GROUP_TOKENS)
    lpage = local_idx // LOCAL_PAGE_RECORDS
    off = local_idx % LOCAL_PAGE_RECORDS
    phys = page_table_row[lpage]
    return owner, 0, phys, off


def test_round7_constants_and_context_lifecycle():
    assert DCP_FUSED_TOPK_MAX_ROWS == 1
    assert DCP_KV_GATHER_MAX_ROWS == 32
    assert DCP_KV_GATHER_MAX_UNIQUE == 32 * 2048
    assert DCP_DEDUP_MAX_ROWS == 2048

    class _FusedTopKStub:
        def fused_merge(self, *a, **kw):
            pass

        def capture(self, *a, **kw):
            return nullcontext(self)

    t_topk = _FusedTopKStub()
    t_ag, t_head, t_recon, t_gather = object(), object(), object(), object()
    ctx = Glm54DCPContext(
        shards=DCPShards.on(0, 3, "cpu", global_rank=0, tp_world=6),
        subgroup_index=0,
        topk_2048=t_topk,
        topk_allgather=t_ag,
        head_allgather=t_head,
        coordinator=None,
        kv_reconstruct=t_recon,
        kv_gather=t_gather,
    )
    caps = ctx.capture_collectives()
    assert t_topk in caps
    assert t_recon in caps
    assert t_gather in caps
    closes = ctx.close_resources()
    assert t_gather in closes
    assert t_recon in closes


def test_round7_compact_keys_single_tile_hierarchical_and_overflow():
    world = 3
    page_table_list = [10 + i * 2 for i in range(64)]
    pt = torch.tensor([page_table_list], dtype=torch.int32)

    # 1. Single-tile (rows=8, topk=32): shared keys + padded -1 entries
    g_ids = torch.full((8, 32), -1, dtype=torch.int32)
    for r in range(8):
        for k in range(20):
            g_ids[r, k] = (r * 3 + k * 7) % 192
    uk, ro, uc, ov, scratch = _compact_keys_single_or_hierarchical(
        g_ids, pt, world_size=world, max_unique=256
    )
    assert not bool(ov.item())
    cnt = int(uc.item())
    assert cnt > 0
    assert int(ro[0].item()) == 0 and int(ro[world].item()) == cnt
    for r in range(8):
        for k in range(32):
            g = int(g_ids[r, k].item())
            s = int(scratch[r, k].item())
            if g < 0:
                assert s == -1
            else:
                assert 0 <= s < cnt
                assert _decode_i64_key(int(uk[s].item())) == _expected_key(g, page_table_list, world)

    # 2. Overflow on single-tile (max_unique=4 < actual unique) -> unique_count=0, effective_topk=global_ids
    uk2 = torch.empty((4,), dtype=torch.int64)
    ro2 = torch.empty((world + 1,), dtype=torch.int32)
    uc2 = torch.empty((1,), dtype=torch.int32)
    ov2 = torch.empty((1,), dtype=torch.bool)
    eff2 = torch.empty_like(g_ids)
    _glm54_dcp_compact_keys_op(g_ids, pt, uk2, ro2, uc2, ov2, eff2, world, 4)
    assert bool(ov2.item()) is True
    assert int(uc2.item()) == 0
    assert ro2.tolist() == [0, 0, 0, 0]
    assert torch.equal(eff2, g_ids)

    # 3. 2-stage hierarchical compaction (rows=600 > 512, topk=16)
    g_big = torch.full((600, 16), -1, dtype=torch.int32)
    for r in range(600):
        for k in range(12):
            g_big[r, k] = (r + k * 13) % 300
    uk_h, ro_h, uc_h, ov_h, scratch_h = _compact_keys_single_or_hierarchical(
        g_big, pt, world_size=world, max_unique=512
    )
    assert not bool(ov_h.item())
    cnt_h = int(uc_h.item())
    assert cnt_h == 300
    assert int(ro_h[0].item()) == 0 and int(ro_h[world].item()) == cnt_h
    for r in (0, 255, 511, 512, 599):
        for k in range(16):
            g = int(g_big[r, k].item())
            s = int(scratch_h[r, k].item())
            if g < 0:
                assert s == -1
            else:
                assert 0 <= s < cnt_h
                assert _decode_i64_key(int(uk_h[s].item())) == _expected_key(g, page_table_list, world)

    # 4. Hierarchical overflow (max_unique=64 < 300)
    uk_ho = torch.empty((64,), dtype=torch.int64)
    ro_ho = torch.empty((world + 1,), dtype=torch.int32)
    uc_ho = torch.empty((1,), dtype=torch.int32)
    ov_ho = torch.empty((1,), dtype=torch.bool)
    eff_ho = torch.empty_like(g_big)
    _glm54_dcp_compact_keys_op(g_big, pt, uk_ho, ro_ho, uc_ho, ov_ho, eff_ho, world, 64)
    assert bool(ov_ho.item()) is True
    assert int(uc_ho.item()) == 0
    assert ro_ho.tolist() == [0, 0, 0, 0]
    assert torch.equal(eff_ho, g_big)

    # 5. All-padded (-1) empty Half B
    g_empty = torch.full((64, 16), -1, dtype=torch.int32)
    _, ro_e, uc_e, ov_e, s_e = _compact_keys_single_or_hierarchical(
        g_empty, pt, world_size=world, max_unique=64
    )
    assert not bool(ov_e.item())
    assert int(uc_e.item()) == 0
    assert ro_e.tolist() == [0, 0, 0, 0]
    assert torch.all(s_e == -1)


def test_round7_fused_small_m_topk_selection():
    calls = []

    class _FakeOwnerRuntime:
        world_size = 3
        rank = 0
        max_rows = 64
        max_owner_rows = 22

        def fused_row_capacity(self, max_fused_rows: int = 16) -> int:
            return min(max_fused_rows, self.max_owner_rows)

        def fused_merge(self, local_indices, local_scores, active, out, *, group_records=0, plan=None):
            calls.append((tuple(local_indices.shape), group_records, plan))
            out.copy_(local_indices)
            return out

        def capture(self, *a, **kw):
            return nullcontext(self)

    ctx = Glm54DCPContext(
        shards=DCPShards.on(0, 3, "cpu", global_rank=0, tp_world=6),
        subgroup_index=0,
        topk_2048=_FakeOwnerRuntime(),
        topk_allgather=None,
        head_allgather=None,
        coordinator=None,
    )
    op = PreparedGlm54DCPTopK(
        rows=1,
        topk=32,
        group_records=GROUP_TOKENS,
        dcp=ctx,
        session=None,
        name="test.dcp_topk",
        device="cpu",
    )
    assert op._use_fused_merge is True
    ids = torch.arange(32, dtype=torch.int32).view(1, 32)
    scores = torch.zeros((1, 32), dtype=torch.float32)
    active = torch.ones((1,), dtype=torch.bool)
    out = op(ids, scores, active)
    assert torch.equal(out, ids)
    assert calls == [((1, 32), GROUP_TOKENS, None)]


def test_round7_kv_gather_cpu_end_to_end():
    class _FakeGatherRuntime:
        max_rows = 4
        topk = 16

        def gather_dedup(self, unique_keys, rank_offsets, unique_count, cache_2d):
            n = int(unique_count.item())
            out = torch.zeros((self.max_rows * self.topk, 656), dtype=torch.uint8)
            for i in range(n):
                out[i] = (i + 7) % 251
            return out

    ctx = Glm54DCPContext(
        shards=DCPShards.on(0, 3, "cpu", global_rank=0, tp_world=6),
        subgroup_index=0,
        topk_2048=None,
        topk_allgather=None,
        head_allgather=None,
        coordinator=None,
        kv_gather=_FakeGatherRuntime(),
    )
    gather = PreparedGlm54DCPKVGather(
        rows=4,
        topk=16,
        max_superpages=4,
        world_size=3,
        dcp=ctx,
        session=None,
        device="cpu",
    )
    pt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    g_ids = torch.tensor([[0, 1, 2, -1] + [-1] * 12] * 4, dtype=torch.int32)
    bundle = gather.compact(g_ids, pt)
    assert not bool(bundle.overflow.item())
    assert int(bundle.unique_count.item()) == 3
    recon = torch.zeros((12, 64, 656), dtype=torch.uint8)
    cache = torch.zeros((4, 64, 656), dtype=torch.uint8)
    gather.gather_to_recon(cache, bundle, recon)
    flat = recon.view(-1, 656)
    for i in range(3):
        assert torch.all(flat[i] == (i + 7) % 251)
    assert torch.all(flat[3] == 0)


def test_round7_norms_cpu_and_tp6_fused_reduce_threshold():
    from hyperflare_recipes.recipes.glm54.norms import (
        glm54_add_rms_norm,
        glm54_fused_qkv_rms_norm,
        glm54_rms_norm,
    )
    from hyperflare_recipes.recipes.glm54.sharding import TP6_FUSED_REDUCE_MAX_ROWS

    assert TP6_FUSED_REDUCE_MAX_ROWS == 0

    def _ref_rbw(x, w, eps):
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return ((xf * rms).to(x.dtype).float() * w.float()).to(x.dtype)

    x = torch.randn(4, 6144, dtype=torch.bfloat16)
    d = torch.randn(4, 6144, dtype=torch.bfloat16)
    w = torch.randn(6144, dtype=torch.bfloat16)
    assert torch.equal(glm54_rms_norm(x, w, 1e-5), _ref_rbw(x, w, 1e-5))
    r_out, n_out = glm54_add_rms_norm(x, d, w, 1e-5)
    r_ref = (x.float() + d.float()).to(torch.bfloat16)
    assert torch.equal(r_out, r_ref)
    assert torch.equal(n_out, _ref_rbw(r_ref, w, 1e-5))

    proj = torch.randn(4, 2624, dtype=torch.bfloat16)
    wq = torch.randn(2048, dtype=torch.bfloat16)
    wkv = torch.randn(512, dtype=torch.bfloat16)
    oq, okv = glm54_fused_qkv_rms_norm(proj, wq, wkv, 1e-5, 1e-5)
    assert torch.equal(oq, _ref_rbw(proj[:, :2048], wq, 1e-5))
    assert torch.equal(okv, _ref_rbw(proj[:, 2048:2560], wkv, 1e-5))
