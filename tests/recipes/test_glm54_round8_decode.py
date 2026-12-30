# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity, graph-elision, and contract tests for GLM-5.4 Round 8 decode optimizations."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.expert_overlap import (
    ALL_SHARED_EXPERT_SCHEDULES,
    BASE_SHARED_EXPERT_SCHEDULES,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE,
    candidate_shared_expert_schedules,
    make_shared_expert_schedule_key,
)
from hyperflare_recipes.components.head_exchange import PreparedVariableLseReduceScatter
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection
from hyperflare_recipes.components.moe import RouterScratch
from hyperflare_recipes.recipes.glm54.dcp_tp6 import DCPShards, filter_global_to_local_physical
from hyperflare_recipes.recipes.glm54.fused_router import (
    PreparedGlm54FusedRouter,
    _cpu_fused_router_topk,
    supports_glm54_fused_router,
)
from hyperflare_recipes.recipes.glm54.mla import ABSORBED_HEAD_DIM, KV_LORA_RANK, QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM
from hyperflare_recipes.recipes.glm54.model import DEFAULT_MROPE_SECTION, DEFAULT_TEXT_ROPE_THETA
from hyperflare_recipes.recipes.glm54.mtp import _draft_inputs
from hyperflare_recipes.recipes.glm54.norms import (
    glm54_fused_mtp_input_norm,
    glm54_mrope_k,
    glm54_mrope_qk,
    glm54_rms_norm,
    pack_mrope_axes_mask,
)
from hyperflare_recipes.recipes.glm54.recipe import (
    RECIPE,
    Glm54Parameters,
    _Glm54SpeculationParameters,
)
from ignition.parameters import SpeculationParameters


def _reference_mrope_interleaved(
    x: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
) -> torch.Tensor:
    """Bit-exact BF16 reference matching b12x._mrope_qk_kernel + zeroing inactive pos < 0 rows."""
    half = x.shape[-1] // 2
    rows = x.shape[0]
    if pos_ids.ndim == 1:
        inactive = pos_ids < 0
        pos = pos_ids.to(torch.float32)[:, None].expand(rows, half)
    else:
        inactive = (pos_ids[0] < 0) | (pos_ids[1] < 0) | (pos_ids[2] < 0)
        mask = pack_mrope_axes_mask(section)
        axes = torch.tensor([(mask >> (2 * p)) & 3 for p in range(half)], dtype=torch.int64)
        pos = torch.where(
            axes[None, :] == 0,
            pos_ids[0].to(torch.float32)[:, None],
            torch.where(
                axes[None, :] == 1,
                pos_ids[1].to(torch.float32)[:, None],
                pos_ids[2].to(torch.float32)[:, None],
            ),
        )
    angles = pos * inv_freq.to(torch.float32)[None, :]
    c = torch.cos(angles).to(torch.bfloat16).to(torch.float32)
    s = torch.sin(angles).to(torch.bfloat16).to(torch.float32)
    is_3d = x.ndim == 3
    if is_3d:
        c = c[:, None, :]
        s = s[:, None, :]
    x0 = x[..., 0::2].to(torch.float32)
    x1 = x[..., 1::2].to(torch.float32)
    y0 = ((x0 * c).to(torch.bfloat16).to(torch.float32) - (x1 * s).to(torch.bfloat16).to(torch.float32)).to(
        torch.bfloat16
    )
    y1 = ((x1 * c).to(torch.bfloat16).to(torch.float32) + (x0 * s).to(torch.bfloat16).to(torch.float32)).to(
        torch.bfloat16
    )
    out = torch.cat((y0, y1), dim=-1)
    mask_in = inactive[:, None, None] if is_3d else inactive[:, None]
    return torch.where(mask_in, torch.zeros_like(out), out)


@pytest.mark.parametrize("position_axes", (1, 3))
@pytest.mark.parametrize("heads", (8, 10, 11, 16))
def test_glm54_mrope_qk_and_k_0ulp_parity_and_inactive_zeroing(position_axes: int, heads: int) -> None:
    torch.manual_seed(42 + heads + position_axes)
    rows = 5
    inv_freq = 1.0 / (
        DEFAULT_TEXT_ROPE_THETA ** (torch.arange(0, QK_ROPE_HEAD_DIM, 2, dtype=torch.float32) / QK_ROPE_HEAD_DIM)
    )
    q_in = torch.randn((rows, heads, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
    k_in = torch.randn((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
    if position_axes == 1:
        pos_ids = torch.tensor([0, 17, 1024, -1, 513], dtype=torch.int64)
    else:
        pos_ids = torch.tensor(
            [
                [0, 17, 1024, -1, 513],
                [0, 18, 1025, -1, 514],
                [0, 19, 1026, -1, 515],
            ],
            dtype=torch.int64,
        )

    # Pre-fill destination with NaNs to guarantee every active & inactive element is overwritten!
    absorbed = torch.full((rows, heads, ABSORBED_HEAD_DIM), float("nan"), dtype=torch.bfloat16)
    prefix = torch.randn((rows, heads, KV_LORA_RANK), dtype=torch.bfloat16)
    absorbed[:, :, :KV_LORA_RANK].copy_(prefix)
    k_out = torch.full((rows, QK_ROPE_HEAD_DIM), float("nan"), dtype=torch.bfloat16)

    glm54_mrope_qk(
        q_in,
        k_in,
        pos_ids,
        inv_freq,
        absorbed,
        k_out,
        q_col_offset=KV_LORA_RANK,
        mrope_section=DEFAULT_MROPE_SECTION,
    )
    ref_q = _reference_mrope_interleaved(q_in, pos_ids, inv_freq)
    ref_k = _reference_mrope_interleaved(k_in, pos_ids, inv_freq)

    assert torch.equal(absorbed[:, :, :KV_LORA_RANK], prefix)
    assert torch.equal(absorbed[:, :, KV_LORA_RANK:], ref_q)
    assert torch.equal(k_out, ref_k)
    assert (absorbed[3, :, KV_LORA_RANK:] == 0).all()
    assert (k_out[3] == 0).all()

    k_only = glm54_mrope_k(k_in, pos_ids, inv_freq, mrope_section=DEFAULT_MROPE_SECTION)
    assert torch.equal(k_only, ref_k)


def test_direct_write_absorbed_query_compiles_without_cat_or_zeros() -> None:
    """Verify AOTAutograd traces bmm_out + glm54_mrope_qk with zero cat and zero zeros kernels."""
    torch.manual_seed(7)
    rows, heads = 4, 11
    q = torch.randn((rows, heads, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
    k_in = torch.randn((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16)
    w_abs = torch.randn((heads, QK_NOPE_HEAD_DIM, KV_LORA_RANK), dtype=torch.bfloat16) * 0.05
    pos = torch.tensor([[0, 5, 12, -1], [0, 5, 12, -1], [0, 5, 12, -1]], dtype=torch.int64)
    inv_freq = 1.0 / (
        DEFAULT_TEXT_ROPE_THETA ** (torch.arange(0, QK_ROPE_HEAD_DIM, 2, dtype=torch.float32) / QK_ROPE_HEAD_DIM)
    )

    dummy_in = torch.empty((heads, rows, QK_NOPE_HEAD_DIM), dtype=torch.bfloat16)
    dummy_out = torch.empty((rows, heads, ABSORBED_HEAD_DIM), dtype=torch.bfloat16)
    proj = BatchedUnquantizedProjection(
        dummy_in, w_abs, dummy_out[:, :, :KV_LORA_RANK].transpose(0, 1), major="n", session=None, name="q_abs"
    ).functional(session=None)

    captured_ops: list[str] = []

    def _inspect_backend(gm, example_inputs):
        captured_ops.extend(str(node.target) for node in gm.graph.nodes if node.op == "call_function")
        return gm

    def _fn(q_t, k_t, pos_t):
        aq = torch.empty((rows, heads, ABSORBED_HEAD_DIM), dtype=torch.bfloat16, device=q_t.device)
        proj(q_t[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous(), output=aq[:, :, :KV_LORA_RANK].transpose(0, 1))
        kp = torch.empty((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=q_t.device)
        glm54_mrope_qk(q_t[:, :, QK_NOPE_HEAD_DIM:], k_t, pos_t, inv_freq, aq, kp, q_col_offset=KV_LORA_RANK)
        return aq, kp

    compiled = torch.compile(_fn, backend=_inspect_backend, fullgraph=True)
    aq_c, kp_c = compiled(q, k_in, pos)
    aq_ref = torch.cat(
        (
            torch.bmm(q[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous(), w_abs).transpose(0, 1),
            _reference_mrope_interleaved(q[:, :, QK_NOPE_HEAD_DIM:], pos, inv_freq),
        ),
        dim=-1,
    )
    kp_ref = _reference_mrope_interleaved(k_in, pos, inv_freq)

    assert torch.equal(aq_c, aq_ref)
    assert torch.equal(kp_c, kp_ref)
    assert not any("cat" in op or "zeros" in op or "full" in op for op in captured_ops), (
        f"unexpected cat/zeros/full op in compiled graph: {captured_ops}"
    )
    assert any("bmm_out" in op for op in captured_ops)
    assert any("glm54_mrope_qk" in op for op in captured_ops)


@pytest.mark.parametrize("mask_pos_zero", (True, False))
def test_glm54_fused_mtp_input_norm_0ulp_parity(mask_pos_zero: bool) -> None:
    torch.manual_seed(123)
    rows, hidden = 6, 128
    emb = torch.randn((rows, hidden), dtype=torch.bfloat16)
    prev = torch.randn((rows, hidden), dtype=torch.bfloat16)
    pos = torch.tensor([0, 1, 0, 5, -1, 12], dtype=torch.int64)
    we = torch.randn((hidden,), dtype=torch.bfloat16)
    wh = torch.randn((hidden,), dtype=torch.bfloat16)

    out = glm54_fused_mtp_input_norm(emb, prev, pos, we, wh, 1e-5, mask_position_zero=mask_pos_zero)
    emb_ref = emb.masked_fill((pos == 0)[:, None], 0) if mask_pos_zero else emb
    ref = torch.cat((glm54_rms_norm(emb_ref, we, 1e-5), glm54_rms_norm(prev, wh, 1e-5)), dim=-1)
    assert torch.equal(out, ref)

    # Also verify _draft_inputs functional path uses fused norm cleanly.
    out_helper = _draft_inputs(emb, prev, pos, we, wh, 1e-5, mask_position_zero=mask_pos_zero)
    assert torch.equal(out_helper, ref)


@pytest.mark.parametrize("bias_dtype", (torch.float32, torch.bfloat16, None))
@pytest.mark.parametrize("has_valid", (False, True))
def test_prepared_glm54_fused_router_cpu_exact_parity(bias_dtype: torch.dtype | None, has_valid: bool) -> None:
    torch.manual_seed(99)
    rows, hidden, experts, top_k = 4, 64, 32, 8
    scale = 2.5
    x = torch.randn((rows, hidden), dtype=torch.bfloat16) * 0.25
    w = torch.randn((experts, hidden), dtype=torch.bfloat16) * 0.1
    bias = None if bias_dtype is None else (torch.randn((experts,), dtype=bias_dtype) * 0.1)
    valid = torch.tensor([2], dtype=torch.int32) if has_valid else None

    r_logits = torch.empty((rows, experts), dtype=torch.float32)
    scratch = RouterScratch.allocate(rows, torch.device("cpu"), experts=experts, top_k=top_k)

    router = PreparedGlm54FusedRouter(
        x,
        w,
        r_logits,
        scratch,
        session=None,
        name="test.fused_router",
        routed_scaling_factor=scale,
        correction_bias=bias,
        num_valid_tokens=valid,
    )
    bound_out = router(x)

    # Functional mode should match bound mode bit-for-bit.
    router.functional(session=None)
    func_out = router(x, num_valid_tokens=valid)
    assert torch.equal(func_out.ids, bound_out.ids)
    assert torch.equal(func_out.weights, bound_out.weights)
    assert torch.equal(func_out.selected_logits, bound_out.selected_logits)

    # Verify against explicit FP32 sigmoid + bias + renormalize reference.
    ref_logits = x.float() @ w.float().t()
    ref_scores = torch.sigmoid(ref_logits)
    ref_sel = ref_scores if bias is None else ref_scores + bias.float().unsqueeze(0)
    valid_n = rows if valid is None else int(valid.item())
    for r in range(rows):
        if r >= valid_n:
            assert (func_out.ids[r] == -1).all()
            assert (func_out.weights[r] == 0).all()
            assert (func_out.selected_logits[r] == 0).all()
        else:
            ref_top = torch.topk(ref_sel[r], top_k, largest=True, sorted=True).indices.to(torch.int32)
            assert torch.equal(func_out.ids[r], ref_top)
            s = ref_scores[r, ref_top.long()]
            expected_w = (s / (s.sum() + 1e-20)) * scale
            torch.testing.assert_close(func_out.weights[r], expected_w, rtol=1e-6, atol=1e-6)


def test_fused_router_descending_id_tie_breaking_and_device_support() -> None:
    """Identical selection scores must break ties toward larger expert IDs, matching b12x routing.py."""
    rows, hidden, experts, top_k = 1, 64, 16, 4
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    w = torch.zeros((experts, hidden), dtype=torch.bfloat16)
    r_logits = torch.empty((rows, experts), dtype=torch.float32)
    tk_logits = torch.empty((rows, top_k), dtype=torch.float32)
    tk_ids = torch.empty((rows, top_k), dtype=torch.int32)
    tk_weights = torch.empty((rows, top_k), dtype=torch.float32)
    _cpu_fused_router_topk(
        x,
        w,
        None,
        None,
        r_logits,
        tk_logits,
        tk_ids,
        tk_weights,
        top_k=top_k,
        routed_scaling_factor=2.5,
    )
    assert tk_ids[0].tolist() == [15, 14, 13, 12]
    torch.testing.assert_close(tk_weights[0], torch.full((top_k,), 2.5 / top_k))
    assert not supports_glm54_fused_router(torch.device("cpu"), 4, 6144, 256, 8)
    assert not supports_glm54_fused_router(torch.device("cuda", 0), 16, 6144, 256, 8)
    assert not supports_glm54_fused_router(torch.device("cuda", 0), 32, 6144, 256, 8)


def test_filter_global_to_local_physical_cpu_exactness() -> None:
    shards = DCPShards.on(rank=1, world=3, device=torch.device("cpu"))
    # GROUP_TOKENS=4: rank 1 owns [4..7], [16..19], ..., [196..199], ...
    # Superpage 0 (0..191) -> local page 10 (phys 640..703); superpage 1 (192..383) -> local page 20 (phys 1280..1343).
    block_table = torch.tensor([[10, 20], [30, -1]], dtype=torch.int32)
    requests = torch.tensor([0, 1, 0], dtype=torch.int32)
    global_ids = torch.tensor(
        [
            [0, 1, 4, 7, 16, -1, 196, -1],
            [0, 2, 3, 8, 9, -1, -1, -1],
            [196, 199, -1, -1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    out_phys, out_counts = filter_global_to_local_physical(global_ids, requests, block_table, shards)
    # Row 0: pos 4 -> 640, pos 7 -> 643, pos 16 -> 644, pos 196 -> 1280
    assert out_counts.tolist() == [4, 0, 2]
    assert out_phys[0, :4].tolist() == [640, 643, 644, 1280]
    assert (out_phys[0, 4:] == -1).all()
    assert (out_phys[1] == -1).all()
    assert out_phys[2, :2].tolist() == [1280, 1283]
    assert (out_phys[2, 2:] == -1).all()


@pytest.mark.parametrize(
    ("draft_tokens", "expected"),
    [
        (1, (1, 2)),
        (2, (1, 2, 3)),
        (3, (1, 2, 3, 4)),
        (4, (1, 2, 3, 4, 5)),
        (5, (1, 2, 3, 4, 5, 6)),
        (6, (1, 2, 3, 4, 5, 6, 7)),
        (7, (1, 2, 3, 4, 5, 6, 8)),
    ],
)
def test_glm54_speculation_widths_include_w3_w5_w6(draft_tokens: int, expected: tuple[int, ...]) -> None:
    params = Glm54Parameters(
        speculation=SpeculationParameters(draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=128)
    )
    assert isinstance(params.speculation, _Glm54SpeculationParameters)
    assert params.speculation.widths == expected

    # Non-adaptive (--no-mtp-adaptive-verification) and packed verification must remain unchanged.
    fixed = Glm54Parameters(
        speculation=SpeculationParameters(
            draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=128, adaptive=False
        )
    )
    assert fixed.speculation.widths == SpeculationParameters(
        draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=128, adaptive=False
    ).widths

    packed = Glm54Parameters(
        speculation=SpeculationParameters(
            draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=128, packed_verification=True
        )
    )
    assert packed.speculation.widths == SpeculationParameters(
        draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=128, packed_verification=True
    ).widths


def test_glm54_recipe_default_speculation_is_glm54_subclass() -> None:
    assert isinstance(RECIPE.parameters.speculation, _Glm54SpeculationParameters)
    assert RECIPE.parameters.speculation.widths == (1, 2, 3, 4, 5, 6)
    d7 = replace(RECIPE.parameters.speculation, draft_tokens=7)
    assert d7.widths == (1, 2, 3, 4, 5, 6, 8)


def test_split_down_schedule_key_candidates_contract() -> None:
    key_decode = make_shared_expert_schedule_key(
        hidden=6144,
        sh_intermediate=384,
        routed_signature={"recipe": "glm54", "fused_router": True},
        rows=4,
        active_sms=188,
        split_down=True,
    )
    key_prefill = make_shared_expert_schedule_key(
        hidden=6144,
        sh_intermediate=384,
        routed_signature={"recipe": "glm54", "fused_router": False},
        rows=256,
        active_sms=188,
        split_down=False,
    )
    assert candidate_shared_expert_schedules(split_down=key_decode.split_down) == ALL_SHARED_EXPERT_SCHEDULES
    assert SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE in ALL_SHARED_EXPERT_SCHEDULES
    assert SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE in ALL_SHARED_EXPERT_SCHEDULES
    assert candidate_shared_expert_schedules(split_down=key_prefill.split_down) == BASE_SHARED_EXPERT_SCHEDULES


def test_variable_lse_rs_has_key_counts_validation() -> None:
    rows, widths, dim = 4, (11, 11, 10), 512
    total = sum(widths)
    partial = torch.zeros((rows, total, dim), dtype=torch.bfloat16)
    lse = torch.zeros((rows, total), dtype=torch.float32)
    out = torch.zeros((rows, widths[0], dim), dtype=torch.bfloat16)
    dummy_rt = SimpleNamespace(world_size=3, threads=256)

    with pytest.raises(ValueError, match="has_swa_counts=True requires has_key_counts=True"):
        PreparedVariableLseReduceScatter(
            partial,
            lse,
            out,
            head_widths=widths,
            my_rank=0,
            runtime=dummy_rt,
            session=None,
            coordinator=None,
            name="bad",
            has_key_counts=False,
            has_swa_counts=True,
        )
