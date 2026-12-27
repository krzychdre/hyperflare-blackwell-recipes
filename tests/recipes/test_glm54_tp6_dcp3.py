# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU and optional 1-GPU CUDA unit tests for GLM-5.4 TP6 Zero-Pad DCP=3 (Round 2 Phase 6A)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components import head_exchange
from hyperflare_recipes.components.head_exchange import (
    PreparedVariableHeadGather,
    PreparedVariableLseReduceScatter,
    variable_pack_width,
)
from hyperflare_recipes.recipes.glm54.batch import compute_token_slots
from hyperflare_recipes.recipes.glm54.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm54.contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    PAGE_RECORDS,
    mla_history_regions,
)
from hyperflare_recipes.recipes.glm54.dcp import (
    GROUP_TOKENS,
    DCPShards,
    Glm54DCPContext,
    ProcessGroupCloser,
    align_dcp_context,
    filter_global_to_local_physical,
    subgroup_head_widths,
)
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.glm54.mtp import DraftMetadata
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.glm54.recipe import RECIPE
from hyperflare_recipes.recipes.glm54.state import continuation_layout, resolve_page_geometry
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from tests.recipes.test_glm54_recipe import GIB, SM120_96G_BYTES, _gpu


class _FakeSubgroupAllGather:
    """In-process 3-rank all-gather simulator sharing one list of rank send tensors."""

    def __init__(self, shared_sends: list[torch.Tensor | None], my_rank: int):
        self.shared_sends = shared_sends
        self.my_rank = my_rank
        self.output = None

    def functional(self, *, session):
        del session
        self.output = None
        return self

    def __call__(self, send: torch.Tensor) -> torch.Tensor:
        self.shared_sends[self.my_rank] = send.clone()
        return torch.stack([t for t in self.shared_sends], dim=0)


def test_dcp3_geometry_partition_bijection_and_local_tokens():
    shards = [DCPShards.on(r, 3, "cpu", global_rank=r, tp_world=6) for r in range(3)]
    assert all(s.page_tokens == 192 for s in shards)

    # Every position 0..4095 belongs to exactly one DCP rank and maps cleanly into [0, 64) per superpage.
    positions = torch.arange(4096, dtype=torch.int64)
    # Non-identity page table to verify physical page lookup.
    block_table = torch.tensor([[10 + p * 2 for p in range(32)]], dtype=torch.int32)
    requests = torch.zeros(4096, dtype=torch.int32)

    all_slots = [s.token_slots(positions, block_table, requests) for s in shards]
    owned_counts = sum((sl >= 0).to(torch.int64) for sl in all_slots)
    assert torch.all(owned_counts == 1)

    for r, sl in enumerate(all_slots):
        valid_pos = positions[sl >= 0]
        valid_slots = sl[sl >= 0]
        # Verify superpage -> physical page and local_off in [0, 64).
        superpages = valid_pos // 192
        phys_pages = valid_slots // PAGE_RECORDS
        local_offs = valid_slots % PAGE_RECORDS
        assert torch.equal(phys_pages, block_table[0, superpages].to(torch.int64))
        assert torch.all((local_offs >= 0) & (local_offs < PAGE_RECORDS))
        # Verify inverse matches owner_topk L2G formula: ((group * 3 + r) * 4 + rem).
        local_idx = superpages * PAGE_RECORDS + local_offs
        reconstructed = ((local_idx // GROUP_TOKENS) * 3 + r) * GROUP_TOKENS + (local_idx % GROUP_TOKENS)
        assert torch.equal(reconstructed, valid_pos)

    # Inactive positions (-1) always produce -1 on all ranks.
    neg_pos = torch.tensor([-1, -5, 0, 4, 8], dtype=torch.int64)
    neg_req = torch.zeros(5, dtype=torch.int32)
    for r, s in enumerate(shards):
        out = s.token_slots(neg_pos, block_table, neg_req)
        assert out[0] == -1 and out[1] == -1
        assert (out[2 + r] >= 0) and all(out[2 + k] == -1 for k in range(3) if k != r)

    # Sum of local_tokens across all 3 ranks equals global length for every length 0..1024.
    lengths = torch.arange(1025, dtype=torch.int64)
    per_rank = [s.local_tokens(lengths) for s in shards]
    assert torch.equal(sum(t.to(torch.int64) for t in per_rank), lengths)
    # Check small edge cases (pos < 12): length 5 -> (4, 1, 0), length 192 -> (64, 64, 64).
    assert [int(t[5]) for t in per_rank] == [4, 1, 0]
    assert [int(t[192]) for t in per_rank] == [64, 64, 64]

    # compute_token_slots delegates to dcp_shards.
    assert torch.equal(
        compute_token_slots(positions, block_table, requests, page_tokens=192, dcp_shards=shards[1]),
        all_slots[1],
    )


def test_dcp3_filter_global_to_local_physical_cpu():
    shards = [DCPShards.on(r, 3, "cpu") for r in range(3)]
    block_table = torch.tensor(
        [
            [5, 9, 13, -1],
            [2, 7, 11, 15],
        ],
        dtype=torch.int32,
    )
    # Row 0: short sequence pos 0..4 (rank 2 gets 0 tokens!).
    # Row 1: crosses superpage boundary 191 -> 192 -> 384.
    row0 = [0, 1, 2, 3, 4] + [-1] * 2043
    row1 = list(range(180, 400)) + [-1] * (2048 - 220)
    global_ids = torch.tensor([row0, row1], dtype=torch.int32)
    requests = torch.tensor([0, 1], dtype=torch.int32)

    total_kept_row0 = 0
    total_kept_row1 = 0
    for r, s in enumerate(shards):
        phys, counts = filter_global_to_local_physical(global_ids, requests, block_table, s)
        assert phys.shape == (2, 2048)
        assert counts.shape == (2,)
        c0, c1 = int(counts[0]), int(counts[1])
        total_kept_row0 += c0
        total_kept_row1 += c1
        # Compacted front + -1 tail.
        assert torch.all(phys[0, :c0] >= 0) and torch.all(phys[0, c0:] == -1)
        assert torch.all(phys[1, :c1] >= 0) and torch.all(phys[1, c1:] == -1)
        if r == 2:
            assert c0 == 0
        # Compare against DCPShards.token_slots on each row's non-negative ids.
        for row_idx, raw_row in enumerate((row0, row1)):
            raw_t = torch.tensor(raw_row, dtype=torch.int64)
            expected = s.token_slots(raw_t, block_table, torch.full_like(raw_t, row_idx, dtype=torch.int32))
            expected_valid = expected[expected >= 0].to(torch.int32)
            assert int(counts[row_idx]) == int(expected_valid.numel())
            assert torch.equal(phys[row_idx, : int(counts[row_idx])], expected_valid)
    assert total_kept_row0 == 5
    assert total_kept_row1 == 220


@pytest.mark.parametrize("widths", [(16, 8, 8), (8, 16, 8), (8, 8, 16)])
@pytest.mark.parametrize("functional_mode", [False, True])
def test_variable_head_gather_and_lse_reduce_scatter_cpu(monkeypatch, widths, functional_mode):
    import hyperflare_recipes.components.collectives as col

    torch.manual_seed(42)
    rows, q_dim, v_dim = 6, 576, 512
    total_heads = sum(widths)
    assert total_heads == 32
    assert variable_pack_width(widths, v_dim) == 24 * (v_dim + 2)

    # 1. Test PreparedVariableHeadGather across all 3 ranks.
    q_sends: list[torch.Tensor | None] = [None, None, None]
    q_local = [torch.randn((rows, h, q_dim), dtype=torch.bfloat16) for h in widths]
    q_ops = []
    for r in range(3):
        def _make_fake_ag(*args, r=r, **kwargs):
            return _FakeSubgroupAllGather(q_sends, r)

        monkeypatch.setattr(col, "PreparedAllGather", _make_fake_ag)
        op = PreparedVariableHeadGather(
            q_local[r],
            torch.zeros((rows, total_heads, q_dim), dtype=torch.bfloat16),
            head_widths=widths,
            my_rank=r,
            runtime=None,
            session=None,
            coordinator=None,
            name=f"test.q.{r}",
        )
        if functional_mode:
            op.functional(session=None)
        q_ops.append(op)

    # Pre-populate shared_sends before reading on each rank (simulating collective barrier).
    max_h = max(widths)
    for r in range(3):
        s = torch.zeros((rows, max_h, q_dim), dtype=torch.bfloat16)
        s[:, : widths[r], :] = q_local[r]
        q_sends[r] = s
    expected_q = torch.cat(q_local, dim=1)
    for r in range(3):
        gathered = q_ops[r](q_local[r])
        assert torch.equal(gathered, expected_q)

    # 2. Test PreparedVariableLseReduceScatter across all 3 ranks including -inf empty rows!
    partials = [torch.randn((rows, total_heads, v_dim), dtype=torch.bfloat16) for _ in range(3)]
    lses = [torch.randn((rows, total_heads), dtype=torch.float32) * 2.0 for _ in range(3)]
    # Row 1: rank 1 and rank 2 have no keys (-inf) — only rank 0 contributes.
    lses[1][1, :] = -float("inf")
    lses[2][1, :] = -float("inf")
    # Row 2: ALL ranks have -inf (inactive row) -> must produce exact 0.0 with zero NaN.
    for r in range(3):
        lses[r][2, :] = -float("inf")
    # Row 3: rank 0 has -inf, ranks 1 & 2 contribute.
    lses[0][3, :] = -float("inf")

    lse_sends: list[torch.Tensor | None] = [None, None, None]
    lse_ops = []
    for r in range(3):
        def _make_fake_lse_ag(*args, r=r, **kwargs):
            return _FakeSubgroupAllGather(lse_sends, r)

        monkeypatch.setattr(col, "PreparedAllGather", _make_fake_lse_ag)
        op = PreparedVariableLseReduceScatter(
            partials[r],
            lses[r],
            torch.zeros((rows, widths[r], v_dim), dtype=torch.bfloat16),
            head_widths=widths,
            my_rank=r,
            runtime=None,
            session=None,
            coordinator=None,
            name=f"test.lse.{r}",
        )
        if functional_mode:
            op.functional(session=None)
        lse_ops.append(op)

    # First pass packs into lse_sends; second pass reads all 3 peers' packed sends.
    for r in range(3):
        lse_sends[r] = torch.zeros((rows, lse_ops[r].width), dtype=torch.bfloat16)
    for r in range(3):
        lse_ops[r](partials[r], lses[r])
    outputs = [lse_ops[r](partials[r], lses[r]) for r in range(3)]

    # Reference exact FP32 LSE merge.
    stacked_lse = torch.stack(lses, dim=0)  # [3, rows, 32]
    stacked_val = torch.stack([p.float() for p in partials], dim=0)  # [3, rows, 32, 512]
    max_lse = stacked_lse.amax(dim=0, keepdim=True)
    safe_base = torch.where(max_lse > -float("inf"), max_lse, torch.zeros_like(max_lse))
    weights = torch.exp(stacked_lse - safe_base)
    denom = weights.sum(dim=0, keepdim=True)
    ref = torch.where(
        denom.unsqueeze(-1) > 0,
        (weights.unsqueeze(-1) * stacked_val).sum(dim=0, keepdim=True) / denom.unsqueeze(-1),
        torch.zeros_like(stacked_val[:1]),
    )[0].to(torch.bfloat16)

    combined = torch.cat(outputs, dim=1)
    assert torch.isfinite(combined).all()
    assert torch.equal(combined[2], torch.zeros_like(combined[2]))
    assert torch.allclose(combined.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_dcp3_pool_layout_contract_and_alignment():
    assert align_dcp_context(1_048_576, 192) == 1_048_512
    assert 1_048_512 % 192 == 0

    # blocks_per_page MUST stay 1 for page_tokens=192, dcp_degree=3.
    blocks_per_page, _, _ = resolve_page_geometry(192, dcp_degree=3)
    assert blocks_per_page == 1

    # Continuation layout and per-rank page bytes are identical to DCP=1 (page_tokens=64).
    layout_d1 = continuation_layout(page_tokens=64, mtp=True, dcp_degree=1)
    layout_d3 = continuation_layout(page_tokens=192, mtp=True, dcp_degree=3)
    assert layout_d3.row_bytes == layout_d1.row_bytes
    assert page_bytes(page_tokens=192, mtp=True, dcp_degree=3) == page_bytes(page_tokens=64, mtp=True, dcp_degree=1)

    # Contract registers replicated=False and tokens_per_record=3.
    pool = ContinuationPool.allocate(None, slots=4, pages=8, device="cpu", page_tokens=192, mtp=True, dcp_degree=3)
    assert pool.blocks_per_page == 1
    assert pool.dcp_degree == 3
    assert pool.decoder.layers[0].cache.shape == (8, PAGE_RECORDS, LATENT_RECORD_BYTES)
    assert pool.decoder.layers[0].index is not None
    assert pool.decoder.layers[0].index.cache.shape == (8, PAGE_RECORDS, INDEX_RECORD_BYTES)

    buffers: dict[str, torch.Tensor] = {}
    regions = pool.history_regions(buffers, replicated=False)
    assert len(regions) == 78 + 21 + 2  # 78 latent + 21 full-indexer + 2 MTP
    assert all(r["replicated"] is False for r in regions)
    assert all(r["tokens_per_record"] == 3 for r in regions)

    # Rejects mismatched replicated=True with dcp_degree=3.
    with pytest.raises(ValueError, match="replicated"):
        mla_history_regions({}, pool.decoder.layers, page_tokens=192, replicated=True, dcp_degree=3)


def test_dcp3_draft_metadata_uses_dcp_slots():
    shards = [DCPShards.on(r, 3, "cpu") for r in range(3)]
    tables = torch.tensor([[3, 7, 11]], dtype=torch.int32)
    state_rows = torch.tensor([[1]], dtype=torch.int64)
    tokens = torch.arange(12, dtype=torch.int64)
    hidden = torch.zeros((12, 6144), dtype=torch.bfloat16)

    slots_per_rank = []
    for r, s in enumerate(shards):
        md = DraftMetadata.pack(
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([12], dtype=torch.int64),
            torch.tensor([186], dtype=torch.int64),  # crosses 191 -> 192 superpage boundary!
            tokens,
            hidden,
            tables,
            capacity=12,
            state_rows=state_rows,
            page_tokens=192,
            dcp_shards=s,
        )
        slots_per_rank.append(md.indexed.token_slots)
    owned = sum((sl >= 0).to(torch.int64) for sl in slots_per_rank)
    assert torch.all(owned == 1)
    # Position 192 (index 6) belongs to rank 0 at physical page 7, offset 0 -> 7 * 64 = 448.
    assert int(slots_per_rank[0][6]) == 7 * 64
    assert int(slots_per_rank[1][6]) == -1
    assert int(slots_per_rank[2][6]) == -1


def test_dcp3_subgroup_head_widths_and_parameter_validation():
    for layer_idx in (*range(78), 78):
        w_sub0 = subgroup_head_widths(6, layer_idx, rank=0, dcp_degree=3)
        w_sub1 = subgroup_head_widths(6, layer_idx, rank=3, dcp_degree=3)
        assert w_sub0 == w_sub1
        assert sum(w_sub0) == 32
        assert sorted(w_sub0) == [8, 8, 16]

    model = resolve("glm-5.4-nvfp4")
    gpus6 = tuple(_gpu(i, SM120_96G_BYTES, total_bytes=96 * GIB) for i in range(6))
    gpus8 = tuple(_gpu(i, SM120_96G_BYTES, total_bytes=96 * GIB) for i in range(8))

    params_d3 = replace(RECIPE.parameters, dcp_degree=3)
    planned = planning.plan(
        model.recipe,
        model.checkpoint,
        gpus6,
        selected=tuple(range(6)),
        parameters=params_d3,
        reserve_bytes=0,
    )
    assert planned.world_size == 6
    assert planned.parameters.dcp_degree == 3

    # Rejects DCP=3 on TP8 / TP4, with paged_swa, or multi_host.
    ctx8 = ParameterContext(gpus=gpus8, world_size=8, explicit_flags=frozenset({"--dcp-degree"}))
    with pytest.raises(UsageError, match="TP6"):
        params_d3.validate(ctx8)
    ctx6 = ParameterContext(gpus=gpus6, world_size=6, explicit_flags=frozenset({"--dcp-degree"}))
    with pytest.raises(UsageError, match="paged-swa"):
        replace(params_d3, paged_swa=True).validate(ctx6)
    with pytest.raises(UsageError, match="single-host"):
        replace(params_d3, multi_host=True).validate(ctx6)

    # PreparationConfig accepts aligned 1_048_512 and rejects unaligned 1_048_576 for DCP=3.
    params_d3_8k = replace(params_d3, prefill_chunk=8192)
    cfg = PreparationConfig(
        parameters=params_d3_8k,
        devices=(0, 1, 2, 3, 4, 5),
        context=1_048_512,
    )
    assert cfg.page_tokens == 192
    assert cfg.preparation_pages >= (8192 + 191) // 192 + 2 * cfg.request_capacity
    with pytest.raises(ValueError, match="192-aligned"):
        PreparationConfig(
            parameters=params_d3_8k,
            devices=(0, 1, 2, 3, 4, 5),
            context=1_048_576,
        )

    # Glm54DCPContext excludes topk_2048 (per-plan capture) from runtime-wide capture_collectives,
    # while still releasing topk_2048 in close_resources before ProcessGroupCloser.
    t_owner, t_ag, t_head, pg_closer = object(), object(), object(), ProcessGroupCloser()
    ctx_obj = Glm54DCPContext(
        shards=DCPShards.on(0, 3, "cpu", global_rank=0, tp_world=6),
        subgroup_index=0,
        topk_2048=t_owner,
        topk_allgather=t_ag,
        head_allgather=t_head,
        coordinator=None,
        subgroup_closer=pg_closer,
    )
    assert ctx_obj.capture_collectives() == (t_ag, t_head)
    assert ctx_obj.close_resources() == (t_owner, t_ag, t_head, pg_closer)

    # Shared declaration staging reuses one backing allocation across layers and graph sizes.
    b256 = ctx_obj.shared_declaration_tensor("mla.dcp_lse_rec", (3, 256, 128), torch.bfloat16, "cpu", max_shape=(3, 256, 128))
    b64 = ctx_obj.shared_declaration_tensor("mla.dcp_lse_rec", (3, 64, 128), torch.bfloat16, "cpu", max_shape=(3, 256, 128))
    assert b64.is_contiguous() and b64.shape == (3, 64, 128)
    assert b64.data_ptr() == b256.data_ptr()
    ctx_obj.release_declaration_examples()
    assert len(ctx_obj.declaration_examples) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel and b12x checks")
def test_dcp3_filter_kernel_and_variable_exchange_cuda(monkeypatch):
    import hyperflare_recipes.components.collectives as col

    device = torch.device("cuda:0")
    shards_gpu = [DCPShards.on(r, 3, device) for r in range(3)]
    shards_cpu = [DCPShards.on(r, 3, "cpu") for r in range(3)]

    block_table = torch.tensor([[3, 8, 12, 20], [1, 4, 9, 14]], dtype=torch.int32)
    row0 = [0, 1, 2, 3, 4] + [-1] * 2043
    row1 = list(range(150, 420)) + [-1] * (2048 - 270)
    gids = torch.tensor([row0, row1], dtype=torch.int32)
    reqs = torch.tensor([0, 1], dtype=torch.int32)

    for r in range(3):
        ref_phys, ref_cnt = filter_global_to_local_physical(gids, reqs, block_table, shards_cpu[r])
        got_phys, got_cnt = filter_global_to_local_physical(
            gids.to(device), reqs.to(device), block_table.to(device), shards_gpu[r]
        )
        assert torch.equal(got_cnt.cpu(), ref_cnt)
        assert torch.equal(got_phys.cpu(), ref_phys)

    # Verify Triton _unpack_variable_q_kernel and _pack/_merge_variable_lse_kernel on CUDA.
    rows, q_dim, v_dim = 8, 576, 512
    widths = (16, 8, 8)
    partials = [torch.randn((rows, 32, v_dim), dtype=torch.bfloat16, device=device) for _ in range(3)]
    lses = [torch.randn((rows, 32), dtype=torch.float32, device=device) for _ in range(3)]
    lses[1][0, :] = -float("inf")
    lses[2][0, :] = -float("inf")
    for r in range(3):
        lses[r][1, :] = -float("inf")

    sends: list[torch.Tensor | None] = [None, None, None]
    ops = []
    for r in range(3):
        def _make_ag(*args, r=r, **kwargs):
            return _FakeSubgroupAllGather(sends, r)

        monkeypatch.setattr(col, "PreparedAllGather", _make_ag)
        op = PreparedVariableLseReduceScatter(
            partials[r],
            lses[r],
            torch.zeros((rows, widths[r], v_dim), dtype=torch.bfloat16, device=device),
            head_widths=widths,
            my_rank=r,
            runtime=None,
            session=None,
            coordinator=None,
            name=f"cuda.lse.{r}",
        )
        ops.append(op)

    for r in range(3):
        sends[r] = torch.zeros((rows, ops[r].width), dtype=torch.bfloat16, device=device)
    for r in range(3):
        ops[r](partials[r], lses[r])
    out_gpu = torch.cat([ops[r](partials[r], lses[r]) for r in range(3)], dim=1)
    assert torch.isfinite(out_gpu).all()
    assert torch.equal(out_gpu[1], torch.zeros_like(out_gpu[1]))
