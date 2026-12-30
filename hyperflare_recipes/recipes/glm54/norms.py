# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""0-ULP single-pass Blackwell-PDL Triton RMSNorm kernels for GLM-5.4 (ROUND_BEFORE_WEIGHT=True)."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from b12x.attention._shared.mrope import pack_mrope_axes_mask
from hyperflare_recipes.components.pdl_compile import supports_triton_pdl
from ignition.preparation.triton import warmup_triton

_WARMED_NORMS: set[tuple[object, ...]] = set()
_Q_LORA_RANK = 2048
_KV_LORA_RANK = 512
_ROPE_DIM = 64
_DEFAULT_MROPE_SECTION = (11, 11, 10)


def _rms_num_warps(block_size: int) -> int:
    """Match flashinfer.triton.norm.rms_norm warp reduction tree for guaranteed 0-ULP parity."""
    return max(8, min(32, block_size // 256))


@triton.jit
def _glm54_rms_norm_kernel(
    X,
    W,
    Out,
    x_stride,
    o_stride,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    normed = (x * rms).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * o_stride + offs, (w * normed).to(tl.bfloat16), mask=mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _glm54_add_rms_norm_kernel(
    Res,
    Delta,
    W,
    ResOut,
    NormOut,
    r_stride,
    d_stride,
    ro_stride,
    no_stride,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    r = tl.load(Res + row * r_stride + offs, mask=mask, other=0.0)
    d = tl.load(Delta + row * d_stride + offs, mask=mask, other=0.0)
    sum_bf16 = (r.to(tl.float32) + d.to(tl.float32)).to(tl.bfloat16)
    tl.store(ResOut + row * ro_stride + offs, sum_bf16, mask=mask)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    x = sum_bf16.to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    normed = (x * rms).to(tl.bfloat16).to(tl.float32)
    tl.store(NormOut + row * no_stride + offs, (w * normed).to(tl.bfloat16), mask=mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _glm54_fused_qkv_norm_2d_kernel(
    Proj,
    Wq,
    Wkv,
    OutQ,
    OutKV,
    p_stride,
    oq_stride,
    okv_stride,
    Q_EPS: tl.constexpr,
    KV_EPS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    if which == 0:
        offs_q = tl.arange(0, 2048)
        xq = tl.load(Proj + row * p_stride + offs_q).to(tl.float32)
        wq = tl.load(Wq + offs_q).to(tl.float32)
        rmsq = tl.rsqrt(tl.sum(xq * xq, axis=0) / 2048.0 + Q_EPS)
        nq = (xq * rmsq).to(tl.bfloat16).to(tl.float32)
        tl.store(OutQ + row * oq_stride + offs_q, (wq * nq).to(tl.bfloat16))
    else:
        offs_k = tl.arange(0, 512)
        xk = tl.load(Proj + row * p_stride + 2048 + offs_k).to(tl.float32)
        wk = tl.load(Wkv + offs_k).to(tl.float32)
        rmsk = tl.rsqrt(tl.sum(xk * xk, axis=0) / 512.0 + KV_EPS)
        nk = (xk * rmsk).to(tl.bfloat16).to(tl.float32)
        tl.store(OutKV + row * okv_stride + offs_k, (wk * nk).to(tl.bfloat16))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _glm54_fused_qkv_norm_1d_kernel(
    Proj,
    Wq,
    Wkv,
    OutQ,
    OutKV,
    p_stride,
    oq_stride,
    okv_stride,
    Q_EPS: tl.constexpr,
    KV_EPS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    offs_q = tl.arange(0, 2048)
    xq = tl.load(Proj + row * p_stride + offs_q).to(tl.float32)
    wq = tl.load(Wq + offs_q).to(tl.float32)
    rmsq = tl.rsqrt(tl.sum(xq * xq, axis=0) / 2048.0 + Q_EPS)
    nq = (xq * rmsq).to(tl.bfloat16).to(tl.float32)
    tl.store(OutQ + row * oq_stride + offs_q, (wq * nq).to(tl.bfloat16))

    offs_k = tl.arange(0, 512)
    xk = tl.load(Proj + row * p_stride + 2048 + offs_k).to(tl.float32)
    wk = tl.load(Wkv + offs_k).to(tl.float32)
    rmsk = tl.rsqrt(tl.sum(xk * xk, axis=0) / 512.0 + KV_EPS)
    nk = (xk * rmsk).to(tl.bfloat16).to(tl.float32)
    tl.store(OutKV + row * okv_stride + offs_k, (wk * nk).to(tl.bfloat16))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _round_fp32_to_bf16(value):
    """Exact bit-for-bit match to b12x.attention._shared.mrope._round_fp32_to_bf16."""
    bits = value.to(tl.uint32, bitcast=True)
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded_bits = (bits + rounding_bias) & 0xFFFF0000
    return rounded_bits.to(tl.float32, bitcast=True)


@triton.jit
def _glm54_mrope_qk_kernel(
    QIn,
    QOut,
    KIn,
    KOut,
    Pos,
    InvFreq,
    q_in_row_stride,
    q_in_head_stride,
    q_out_row_stride,
    q_out_head_stride,
    k_in_row_stride,
    k_out_row_stride,
    pos_axis_stride,
    pos_tok_stride,
    NUM_Q_HEADS: tl.constexpr,
    HAS_Q: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    AXES_MASK_LO: tl.constexpr,
    AXES_MASK_HI: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """0-ULP Blackwell-PDL interleaved 1D/3D MRoPE writing directly to Q/K destinations.

    Unlike b12x._mrope_qk_kernel (which leaves inactive pos < 0 rows untouched and forces
    callers to pre-zero outputs), this kernel explicitly stores BF16 0.0 on inactive rows,
    allowing callers to write directly into uninitialized absorbed_query[:, :, 512:] and k_pe
    without torch.zeros or torch.cat.
    """
    HALF: tl.constexpr = 32
    tok = tl.program_id(0).to(tl.int64)
    block_y = tl.program_id(1)
    p = tl.arange(0, HALF)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if POSITION_AXES == 1:
        pos0 = tl.load(Pos + tok * pos_tok_stride).to(tl.int64)
        inactive = pos0 < 0
        pos = tl.full((HALF,), 0.0, tl.float32) + pos0.to(tl.float32)
    else:
        pos_t = tl.load(Pos + tok * pos_tok_stride).to(tl.int64)
        pos_h = tl.load(Pos + pos_axis_stride + tok * pos_tok_stride).to(tl.int64)
        pos_w = tl.load(Pos + 2 * pos_axis_stride + tok * pos_tok_stride).to(tl.int64)
        inactive = (pos_t < 0) | (pos_h < 0) | (pos_w < 0)
        pair_shift = (2 * (p & 15)).to(tl.int64)
        lo_i64 = tl.full((), AXES_MASK_LO, tl.int64)
        hi_i64 = tl.full((), AXES_MASK_HI, tl.int64)
        axis = tl.where(p < 16, (lo_i64 >> pair_shift) & 3, (hi_i64 >> pair_shift) & 3).to(tl.int32)
        pos = tl.where(
            axis == 0,
            pos_t.to(tl.float32),
            tl.where(axis == 1, pos_h.to(tl.float32), pos_w.to(tl.float32)),
        )

    is_q = HAS_Q and (block_y < NUM_Q_HEADS)
    if inactive:
        zeros = tl.zeros((HALF,), dtype=tl.bfloat16)
        if is_q:
            dst = QOut + tok * q_out_row_stride + block_y.to(tl.int64) * q_out_head_stride
            tl.store(dst + p, zeros)
            tl.store(dst + HALF + p, zeros)
        else:
            dst = KOut + tok * k_out_row_stride
            tl.store(dst + p, zeros)
            tl.store(dst + HALF + p, zeros)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    inv_f = tl.load(InvFreq + p).to(tl.float32)
    angle = pos * inv_f
    c = _round_fp32_to_bf16(libdevice.cos(angle))
    s = _round_fp32_to_bf16(libdevice.sin(angle))

    if is_q:
        h64 = block_y.to(tl.int64)
        src = QIn + tok * q_in_row_stride + h64 * q_in_head_stride
        dst = QOut + tok * q_out_row_stride + h64 * q_out_head_stride
    else:
        src = KIn + tok * k_in_row_stride
        dst = KOut + tok * k_out_row_stride

    x0 = tl.load(src + 2 * p).to(tl.float32)
    x1 = tl.load(src + 2 * p + 1).to(tl.float32)
    y0 = _round_fp32_to_bf16(_round_fp32_to_bf16(x0 * c) - _round_fp32_to_bf16(x1 * s)).to(tl.bfloat16)
    y1 = _round_fp32_to_bf16(_round_fp32_to_bf16(x1 * c) + _round_fp32_to_bf16(x0 * s)).to(tl.bfloat16)
    tl.store(dst + p, y0)
    tl.store(dst + HALF + p, y1)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _glm54_fused_mtp_input_norm_kernel(
    Emb,
    PrevH,
    Pos,
    We,
    Wh,
    OutJoined,
    e_stride,
    h_stride,
    o_stride,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK_POS_ZERO: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Fused 2D single-pass PDL enorm(6144) + hnorm(6144) -> joined[tokens, 12288]."""
    row = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    if which == 0:
        x = tl.load(Emb + row * e_stride + offs, mask=mask, other=0.0).to(tl.float32)
        if MASK_POS_ZERO:
            pos = tl.load(Pos + row).to(tl.int64)
            x = tl.where(pos == 0, 0.0, x)
        w = tl.load(We + offs, mask=mask, other=0.0).to(tl.float32)
        rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
        normed = (x * rms).to(tl.bfloat16).to(tl.float32)
        tl.store(OutJoined + row * o_stride + offs, (w * normed).to(tl.bfloat16), mask=mask)
    else:
        x = tl.load(PrevH + row * h_stride + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(Wh + offs, mask=mask, other=0.0).to(tl.float32)
        rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
        normed = (x * rms).to(tl.bfloat16).to(tl.float32)
        tl.store(OutJoined + row * o_stride + N + offs, (w * normed).to(tl.bfloat16), mask=mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _cpu_rms_norm_rbw(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (xf * rms).to(x.dtype).float()
    return (normed * weight.float()).to(x.dtype)


@torch.library.custom_op("flare::glm54_rms_norm", mutates_args=())
def _glm54_rms_norm_op(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rows, n = int(x.shape[0]), int(x.shape[1])
    if not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return _cpu_rms_norm_rbw(x, weight, eps)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    if rows == 0:
        return out
    block = triton.next_power_of_2(n)
    nw = _rms_num_warps(block)
    pdl = supports_triton_pdl(x.device)
    kwargs = {"launch_pdl": True} if pdl else {}
    _glm54_rms_norm_kernel[(rows,)](
        x,
        weight,
        out,
        x.stride(0),
        out.stride(0),
        N=n,
        EPS=eps,
        BLOCK=block,
        ENABLE_PDL=pdl,
        num_warps=nw,
        **kwargs,
    )
    return out


@_glm54_rms_norm_op.register_fake
def _glm54_rms_norm_fake(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("flare::glm54_add_rms_norm", mutates_args=())
def _glm54_add_rms_norm_op(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, n = int(residual.shape[0]), int(residual.shape[1])
    if (
        not residual.is_cuda
        or residual.dtype != torch.bfloat16
        or delta.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        new_res = (residual.float() + delta.float()).to(residual.dtype)
        return new_res, _cpu_rms_norm_rbw(new_res, weight, eps)
    res_out = torch.empty((rows, n), dtype=torch.bfloat16, device=residual.device)
    norm_out = torch.empty((rows, n), dtype=torch.bfloat16, device=residual.device)
    if rows == 0:
        return res_out, norm_out
    block = triton.next_power_of_2(n)
    nw = _rms_num_warps(block)
    pdl = supports_triton_pdl(residual.device)
    kwargs = {"launch_pdl": True} if pdl else {}
    _glm54_add_rms_norm_kernel[(rows,)](
        residual,
        delta,
        weight,
        res_out,
        norm_out,
        residual.stride(0),
        delta.stride(0),
        res_out.stride(0),
        norm_out.stride(0),
        N=n,
        EPS=eps,
        BLOCK=block,
        ENABLE_PDL=pdl,
        num_warps=nw,
        **kwargs,
    )
    return res_out, norm_out


@_glm54_add_rms_norm_op.register_fake
def _glm54_add_rms_norm_fake(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((residual.shape[0], residual.shape[1]), dtype=residual.dtype, device=residual.device),
        torch.empty((residual.shape[0], residual.shape[1]), dtype=residual.dtype, device=residual.device),
    )


@torch.library.custom_op("flare::glm54_fused_qkv_rms_norm", mutates_args=())
def _glm54_fused_qkv_rms_norm_op(
    projected: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_eps: float,
    kv_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = int(projected.shape[0])
    if (
        not projected.is_cuda
        or projected.dtype != torch.bfloat16
        or q_weight.dtype != torch.bfloat16
        or kv_weight.dtype != torch.bfloat16
        or int(q_weight.shape[0]) != _Q_LORA_RANK
        or int(kv_weight.shape[0]) != _KV_LORA_RANK
    ):
        q_norm = _cpu_rms_norm_rbw(projected[:, :_Q_LORA_RANK], q_weight, q_eps)
        kv_norm = _cpu_rms_norm_rbw(projected[:, _Q_LORA_RANK : _Q_LORA_RANK + _KV_LORA_RANK], kv_weight, kv_eps)
        return q_norm, kv_norm
    out_q = torch.empty((rows, _Q_LORA_RANK), dtype=torch.bfloat16, device=projected.device)
    out_kv = torch.empty((rows, _KV_LORA_RANK), dtype=torch.bfloat16, device=projected.device)
    if rows == 0:
        return out_q, out_kv
    pdl = supports_triton_pdl(projected.device)
    kwargs = {"launch_pdl": True} if pdl else {}
    if rows <= 256:
        _glm54_fused_qkv_norm_2d_kernel[(rows, 2)](
            projected,
            q_weight,
            kv_weight,
            out_q,
            out_kv,
            projected.stride(0),
            out_q.stride(0),
            out_kv.stride(0),
            Q_EPS=q_eps,
            KV_EPS=kv_eps,
            ENABLE_PDL=pdl,
            num_warps=8,
            **kwargs,
        )
    else:
        _glm54_fused_qkv_norm_1d_kernel[(rows,)](
            projected,
            q_weight,
            kv_weight,
            out_q,
            out_kv,
            projected.stride(0),
            out_q.stride(0),
            out_kv.stride(0),
            Q_EPS=q_eps,
            KV_EPS=kv_eps,
            ENABLE_PDL=pdl,
            num_warps=8,
            **kwargs,
        )
    return out_q, out_kv


@_glm54_fused_qkv_rms_norm_op.register_fake
def _glm54_fused_qkv_rms_norm_fake(
    projected: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_eps: float,
    kv_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((projected.shape[0], _Q_LORA_RANK), dtype=projected.dtype, device=projected.device),
        torch.empty((projected.shape[0], _KV_LORA_RANK), dtype=projected.dtype, device=projected.device),
    )


def _cpu_mrope_qk(
    q_in: torch.Tensor | None,
    k_in: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int],
    position_axes: int,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Exact BF16/FP32 CPU reference matching b12x._mrope_qk_kernel + zeroing inactive pos < 0 rows."""
    rows = int(k_in.shape[0])
    half = _ROPE_DIM // 2
    if position_axes == 1:
        pos0 = pos_ids.reshape(rows).to(torch.int64)
        inactive = pos0 < 0
        pos = pos0.to(torch.float32).unsqueeze(-1).expand(rows, half)
    else:
        pos_t = pos_ids[0].to(torch.int64)
        pos_h = pos_ids[1].to(torch.int64)
        pos_w = pos_ids[2].to(torch.int64)
        inactive = (pos_t < 0) | (pos_h < 0) | (pos_w < 0)
        mask = pack_mrope_axes_mask(mrope_section)
        axes = torch.tensor([(mask >> (2 * p)) & 3 for p in range(half)], dtype=torch.int64, device=pos_ids.device)
        pos = torch.where(
            axes[None, :] == 0,
            pos_t.to(torch.float32)[:, None],
            torch.where(axes[None, :] == 1, pos_h.to(torch.float32)[:, None], pos_w.to(torch.float32)[:, None]),
        )
    angles = pos * inv_freq.to(torch.float32)[None, :]
    c = torch.cos(angles).to(torch.bfloat16).to(torch.float32)
    s = torch.sin(angles).to(torch.bfloat16).to(torch.float32)

    def _rot(x: torch.Tensor, is_3d: bool) -> torch.Tensor:
        x0 = x[..., 0::2].to(torch.float32)
        x1 = x[..., 1::2].to(torch.float32)
        cc = c[:, None, :] if is_3d else c
        ss = s[:, None, :] if is_3d else s
        y0 = ((x0 * cc).to(torch.bfloat16).to(torch.float32) - (x1 * ss).to(torch.bfloat16).to(torch.float32)).to(
            torch.bfloat16
        )
        y1 = ((x1 * cc).to(torch.bfloat16).to(torch.float32) + (x0 * ss).to(torch.bfloat16).to(torch.float32)).to(
            torch.bfloat16
        )
        out = torch.cat((y0, y1), dim=-1)
        mask_in = inactive[:, None, None] if is_3d else inactive[:, None]
        return torch.where(mask_in, torch.zeros_like(out), out)

    k_out = _rot(k_in, False)
    q_out = None if q_in is None else _rot(q_in, True)
    return q_out, k_out


@torch.library.custom_op("flare::glm54_mrope_qk", mutates_args=("absorbed_query", "k_out"))
def _glm54_mrope_qk_op(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    absorbed_query: torch.Tensor,
    k_out: torch.Tensor,
    q_col_offset: int,
    position_axes: int,
    axes_mask_lo: int,
    axes_mask_hi: int,
) -> None:
    rows, heads = int(q_in.shape[0]), int(q_in.shape[1])
    if rows == 0:
        return
    if not q_in.is_cuda or q_in.dtype != torch.bfloat16 or k_in.dtype != torch.bfloat16:
        section = _DEFAULT_MROPE_SECTION
        axes_mask = (int(axes_mask_lo) & 0xFFFFFFFF) | ((int(axes_mask_hi) & 0xFFFFFFFF) << 32)
        if position_axes == 3 and axes_mask != pack_mrope_axes_mask(section):
            # Reconstruct per-pair axes from axes_mask directly on CPU.
            half = _ROPE_DIM // 2
            pos_t, pos_h, pos_w = pos_ids[0].to(torch.int64), pos_ids[1].to(torch.int64), pos_ids[2].to(torch.int64)
            inactive = (pos_t < 0) | (pos_h < 0) | (pos_w < 0)
            axes = torch.tensor([(axes_mask >> (2 * p)) & 3 for p in range(half)], dtype=torch.int64)
            pos = torch.where(
                axes[None, :] == 0,
                pos_t.to(torch.float32)[:, None],
                torch.where(axes[None, :] == 1, pos_h.to(torch.float32)[:, None], pos_w.to(torch.float32)[:, None]),
            )
            angles = pos * inv_freq.to(torch.float32)[None, :]
            c = torch.cos(angles).to(torch.bfloat16).to(torch.float32)
            s = torch.sin(angles).to(torch.bfloat16).to(torch.float32)
            for src, dst, is_3d in ((q_in, absorbed_query[:, :, q_col_offset : q_col_offset + _ROPE_DIM], True), (k_in, k_out, False)):
                x0, x1 = src[..., 0::2].float(), src[..., 1::2].float()
                cc = c[:, None, :] if is_3d else c
                ss = s[:, None, :] if is_3d else s
                y0 = ((x0 * cc).bfloat16().float() - (x1 * ss).bfloat16().float()).bfloat16()
                y1 = ((x1 * cc).bfloat16().float() + (x0 * ss).bfloat16().float()).bfloat16()
                out = torch.cat((y0, y1), dim=-1)
                m = inactive[:, None, None] if is_3d else inactive[:, None]
                dst.copy_(torch.where(m, torch.zeros_like(out), out))
            return
        q_rot, k_rot = _cpu_mrope_qk(
            q_in, k_in, pos_ids, inv_freq, mrope_section=section, position_axes=position_axes
        )
        assert q_rot is not None
        absorbed_query[:, :, q_col_offset : q_col_offset + _ROPE_DIM].copy_(q_rot)
        k_out.copy_(k_rot)
        return
    q_dst = absorbed_query[:, :, q_col_offset : q_col_offset + _ROPE_DIM]
    pos_axis_stride = int(pos_ids.stride(0)) if position_axes == 3 else 0
    pos_tok_stride = int(pos_ids.stride(1)) if position_axes == 3 else int(pos_ids.stride(0))
    pdl = supports_triton_pdl(q_in.device)
    kwargs = {"launch_pdl": True} if pdl else {}
    _glm54_mrope_qk_kernel[(rows, heads + 1)](
        q_in,
        q_dst,
        k_in,
        k_out,
        pos_ids,
        inv_freq,
        int(q_in.stride(0)),
        int(q_in.stride(1)),
        int(q_dst.stride(0)),
        int(q_dst.stride(1)),
        int(k_in.stride(0)),
        int(k_out.stride(0)),
        pos_axis_stride,
        pos_tok_stride,
        NUM_Q_HEADS=heads,
        HAS_Q=True,
        POSITION_AXES=position_axes,
        AXES_MASK_LO=int(axes_mask_lo),
        AXES_MASK_HI=int(axes_mask_hi),
        ENABLE_PDL=pdl,
        num_warps=1,
        **kwargs,
    )


@_glm54_mrope_qk_op.register_fake
def _glm54_mrope_qk_fake(
    q_in, k_in, pos_ids, inv_freq, absorbed_query, k_out, q_col_offset, position_axes, axes_mask_lo, axes_mask_hi
) -> None:
    pass


@torch.library.custom_op("flare::glm54_mrope_k", mutates_args=())
def _glm54_mrope_k_op(
    k_in: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    position_axes: int,
    axes_mask_lo: int,
    axes_mask_hi: int,
) -> torch.Tensor:
    rows = int(k_in.shape[0])
    out = torch.empty((rows, _ROPE_DIM), dtype=k_in.dtype, device=k_in.device)
    if rows == 0:
        return out
    if not k_in.is_cuda or k_in.dtype != torch.bfloat16:
        _, k_rot = _cpu_mrope_qk(
            None, k_in, pos_ids, inv_freq, mrope_section=_DEFAULT_MROPE_SECTION, position_axes=position_axes
        )
        return k_rot
    pos_axis_stride = int(pos_ids.stride(0)) if position_axes == 3 else 0
    pos_tok_stride = int(pos_ids.stride(1)) if position_axes == 3 else int(pos_ids.stride(0))
    pdl = supports_triton_pdl(k_in.device)
    kwargs = {"launch_pdl": True} if pdl else {}
    _glm54_mrope_qk_kernel[(rows, 1)](
        k_in,
        out,
        k_in,
        out,
        pos_ids,
        inv_freq,
        int(k_in.stride(0)),
        0,
        int(out.stride(0)),
        0,
        int(k_in.stride(0)),
        int(out.stride(0)),
        pos_axis_stride,
        pos_tok_stride,
        NUM_Q_HEADS=0,
        HAS_Q=False,
        POSITION_AXES=position_axes,
        AXES_MASK_LO=int(axes_mask_lo),
        AXES_MASK_HI=int(axes_mask_hi),
        ENABLE_PDL=pdl,
        num_warps=1,
        **kwargs,
    )
    return out


@_glm54_mrope_k_op.register_fake
def _glm54_mrope_k_fake(k_in, pos_ids, inv_freq, position_axes, axes_mask_lo, axes_mask_hi) -> torch.Tensor:
    return torch.empty((k_in.shape[0], _ROPE_DIM), dtype=k_in.dtype, device=k_in.device)


@torch.library.custom_op("flare::glm54_fused_mtp_input_norm", mutates_args=())
def _glm54_fused_mtp_input_norm_op(
    embedded: torch.Tensor,
    prev_hidden: torch.Tensor,
    positions: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    mask_position_zero: bool,
) -> torch.Tensor:
    rows, n = int(embedded.shape[0]), int(embedded.shape[1])
    if (
        not embedded.is_cuda
        or embedded.dtype != torch.bfloat16
        or prev_hidden.dtype != torch.bfloat16
        or enorm_weight.dtype != torch.bfloat16
        or hnorm_weight.dtype != torch.bfloat16
    ):
        emb = embedded.masked_fill((positions == 0)[:, None], 0) if mask_position_zero else embedded
        return torch.cat(
            (_cpu_rms_norm_rbw(emb, enorm_weight, eps), _cpu_rms_norm_rbw(prev_hidden, hnorm_weight, eps)),
            dim=-1,
        )
    out = torch.empty((rows, 2 * n), dtype=torch.bfloat16, device=embedded.device)
    if rows == 0:
        return out
    block = triton.next_power_of_2(n)
    nw = _rms_num_warps(block)
    pdl = supports_triton_pdl(embedded.device)
    kwargs = {"launch_pdl": True} if pdl else {}
    _glm54_fused_mtp_input_norm_kernel[(rows, 2)](
        embedded,
        prev_hidden,
        positions,
        enorm_weight,
        hnorm_weight,
        out,
        int(embedded.stride(0)),
        int(prev_hidden.stride(0)),
        int(out.stride(0)),
        N=n,
        EPS=eps,
        BLOCK=block,
        MASK_POS_ZERO=bool(mask_position_zero),
        ENABLE_PDL=pdl,
        num_warps=nw,
        **kwargs,
    )
    return out


@_glm54_fused_mtp_input_norm_op.register_fake
def _glm54_fused_mtp_input_norm_fake(
    embedded, prev_hidden, positions, enorm_weight, hnorm_weight, eps, mask_position_zero
) -> torch.Tensor:
    return torch.empty((embedded.shape[0], 2 * embedded.shape[1]), dtype=embedded.dtype, device=embedded.device)


def glm54_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _glm54_rms_norm_op(x, weight, float(eps))


def glm54_add_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _glm54_add_rms_norm_op(residual, delta, weight, float(eps))


def glm54_fused_qkv_rms_norm(
    projected: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_eps: float,
    kv_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _glm54_fused_qkv_rms_norm_op(projected, q_weight, kv_weight, float(q_eps), float(kv_eps))


def glm54_mrope_qk(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    absorbed_query: torch.Tensor,
    k_out: torch.Tensor,
    *,
    q_col_offset: int = _KV_LORA_RANK,
    mrope_section: tuple[int, int, int] = _DEFAULT_MROPE_SECTION,
    position_axes: int | None = None,
) -> None:
    resolved_axes = (1 if pos_ids.ndim == 1 else 3) if position_axes is None else int(position_axes)
    axes_mask = pack_mrope_axes_mask(mrope_section) if resolved_axes == 3 else 0
    _glm54_mrope_qk_op(
        q_in,
        k_in,
        pos_ids,
        inv_freq,
        absorbed_query,
        k_out,
        int(q_col_offset),
        resolved_axes,
        int(axes_mask & 0xFFFFFFFF),
        int((axes_mask >> 32) & 0xFFFFFFFF),
    )


def glm54_mrope_k(
    k_in: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = _DEFAULT_MROPE_SECTION,
    position_axes: int | None = None,
) -> torch.Tensor:
    resolved_axes = (1 if pos_ids.ndim == 1 else 3) if position_axes is None else int(position_axes)
    axes_mask = pack_mrope_axes_mask(mrope_section) if resolved_axes == 3 else 0
    return _glm54_mrope_k_op(
        k_in,
        pos_ids,
        inv_freq,
        resolved_axes,
        int(axes_mask & 0xFFFFFFFF),
        int((axes_mask >> 32) & 0xFFFFFFFF),
    )


def glm54_fused_mtp_input_norm(
    embedded: torch.Tensor,
    prev_hidden: torch.Tensor,
    positions: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    mask_position_zero: bool = True,
) -> torch.Tensor:
    return _glm54_fused_mtp_input_norm_op(
        embedded, prev_hidden, positions, enorm_weight, hnorm_weight, float(eps), bool(mask_position_zero)
    )


def warmup_glm54_norms(
    device,
    *,
    hidden_size: int = 6144,
    eps: float = 1e-5,
    q_eps: float = 1e-5,
    kv_eps: float = 1e-5,
) -> None:
    """Pre-compile all GLM-5.4 single-pass PDL Triton norm kernels under FileLock before capture."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    pdl = supports_triton_pdl(dev)
    key = (str(dev), int(hidden_size), float(eps), float(q_eps), float(kv_eps), pdl)
    if key in _WARMED_NORMS:
        return
    from filelock import FileLock

    cache_root = Path(os.environ.get("TRITON_CACHE_DIR") or (Path.home() / ".triton" / "cache"))
    cache_root.mkdir(parents=True, exist_ok=True)
    kwargs = {"launch_pdl": True} if pdl else {}
    with FileLock(str(cache_root / ".glm54_pdl_norms_warmup.lock")), torch.cuda.device(dev):
        for dim in (int(hidden_size), _KV_LORA_RANK):
            block = triton.next_power_of_2(dim)
            nw = _rms_num_warps(block)
            x = torch.empty((1, dim), dtype=torch.bfloat16, device=dev)
            w = torch.empty((dim,), dtype=torch.bfloat16, device=dev)
            o = torch.empty((1, dim), dtype=torch.bfloat16, device=dev)
            warmup_triton(
                _glm54_rms_norm_kernel,
                (x, w, o, dim, dim),
                (1,),
                N=dim,
                EPS=float(eps if dim == hidden_size else kv_eps),
                BLOCK=block,
                ENABLE_PDL=pdl,
                num_warps=nw,
                **kwargs,
            )
        block_h = triton.next_power_of_2(int(hidden_size))
        nw_h = _rms_num_warps(block_h)
        r = torch.empty((1, int(hidden_size)), dtype=torch.bfloat16, device=dev)
        d = torch.empty((1, int(hidden_size)), dtype=torch.bfloat16, device=dev)
        wh = torch.empty((int(hidden_size),), dtype=torch.bfloat16, device=dev)
        ro = torch.empty((1, int(hidden_size)), dtype=torch.bfloat16, device=dev)
        no = torch.empty((1, int(hidden_size)), dtype=torch.bfloat16, device=dev)
        warmup_triton(
            _glm54_add_rms_norm_kernel,
            (r, d, wh, ro, no, int(hidden_size), int(hidden_size), int(hidden_size), int(hidden_size)),
            (1,),
            N=int(hidden_size),
            EPS=float(eps),
            BLOCK=block_h,
            ENABLE_PDL=pdl,
            num_warps=nw_h,
            **kwargs,
        )
        proj = torch.empty((1, _Q_LORA_RANK + _KV_LORA_RANK + 64), dtype=torch.bfloat16, device=dev)
        wq = torch.empty((_Q_LORA_RANK,), dtype=torch.bfloat16, device=dev)
        wkv = torch.empty((_KV_LORA_RANK,), dtype=torch.bfloat16, device=dev)
        oq = torch.empty((1, _Q_LORA_RANK), dtype=torch.bfloat16, device=dev)
        okv = torch.empty((1, _KV_LORA_RANK), dtype=torch.bfloat16, device=dev)
        warmup_triton(
            _glm54_fused_qkv_norm_2d_kernel,
            (proj, wq, wkv, oq, okv, proj.stride(0), _Q_LORA_RANK, _KV_LORA_RANK),
            (1, 2),
            Q_EPS=float(q_eps),
            KV_EPS=float(kv_eps),
            ENABLE_PDL=pdl,
            num_warps=8,
            **kwargs,
        )
        warmup_triton(
            _glm54_fused_qkv_norm_1d_kernel,
            (proj, wq, wkv, oq, okv, proj.stride(0), _Q_LORA_RANK, _KV_LORA_RANK),
            (1,),
            Q_EPS=float(q_eps),
            KV_EPS=float(kv_eps),
            ENABLE_PDL=pdl,
            num_warps=8,
            **kwargs,
        )
        axes_mask = pack_mrope_axes_mask(_DEFAULT_MROPE_SECTION)
        axes_mask_lo = int(axes_mask & 0xFFFFFFFF)
        axes_mask_hi = int((axes_mask >> 32) & 0xFFFFFFFF)
        k_in = torch.empty((1, _ROPE_DIM), dtype=torch.bfloat16, device=dev)
        k_out = torch.empty((1, _ROPE_DIM), dtype=torch.bfloat16, device=dev)
        inv_freq = torch.empty((_ROPE_DIM // 2,), dtype=torch.float32, device=dev)
        pos_3d = torch.zeros((3, 1), dtype=torch.int64, device=dev)
        pos_1d = torch.zeros((1,), dtype=torch.int64, device=dev)
        for pos_axes, pos_buf, ax_stride, tok_stride in (
            (3, pos_3d, int(pos_3d.stride(0)), int(pos_3d.stride(1))),
            (1, pos_1d, 0, int(pos_1d.stride(0))),
        ):
            m_lo = axes_mask_lo if pos_axes == 3 else 0
            m_hi = axes_mask_hi if pos_axes == 3 else 0
            for num_q_heads in (8, 10, 11, 16):
                q_in = torch.empty((1, num_q_heads, _ROPE_DIM), dtype=torch.bfloat16, device=dev)
                q_out = torch.empty((1, num_q_heads, _ROPE_DIM), dtype=torch.bfloat16, device=dev)
                warmup_triton(
                    _glm54_mrope_qk_kernel,
                    (
                        q_in,
                        q_out,
                        k_in,
                        k_out,
                        pos_buf,
                        inv_freq,
                        int(q_in.stride(0)),
                        int(q_in.stride(1)),
                        int(q_out.stride(0)),
                        int(q_out.stride(1)),
                        int(k_in.stride(0)),
                        int(k_out.stride(0)),
                        ax_stride,
                        tok_stride,
                    ),
                    (1, num_q_heads + 1),
                    NUM_Q_HEADS=num_q_heads,
                    HAS_Q=True,
                    POSITION_AXES=pos_axes,
                    AXES_MASK_LO=m_lo,
                    AXES_MASK_HI=m_hi,
                    ENABLE_PDL=pdl,
                    num_warps=1,
                    **kwargs,
                )
            warmup_triton(
                _glm54_mrope_qk_kernel,
                (
                    k_in,
                    k_out,
                    k_in,
                    k_out,
                    pos_buf,
                    inv_freq,
                    0,
                    0,
                    0,
                    0,
                    int(k_in.stride(0)),
                    int(k_out.stride(0)),
                    ax_stride,
                    tok_stride,
                ),
                (1, 1),
                NUM_Q_HEADS=0,
                HAS_Q=False,
                POSITION_AXES=pos_axes,
                AXES_MASK_LO=m_lo,
                AXES_MASK_HI=m_hi,
                ENABLE_PDL=pdl,
                num_warps=1,
                **kwargs,
            )
        joined = torch.empty((1, 2 * int(hidden_size)), dtype=torch.bfloat16, device=dev)
        pos_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        for mask_pos_zero in (True, False):
            warmup_triton(
                _glm54_fused_mtp_input_norm_kernel,
                (
                    r,
                    d,
                    pos_i32,
                    wh,
                    wh,
                    joined,
                    int(r.stride(0)),
                    int(d.stride(0)),
                    int(joined.stride(0)),
                ),
                (1, 2),
                N=int(hidden_size),
                EPS=float(eps),
                BLOCK=block_h,
                MASK_POS_ZERO=mask_pos_zero,
                ENABLE_PDL=pdl,
                num_warps=nw_h,
                **kwargs,
            )
    _WARMED_NORMS.add(key)


__all__ = [
    "glm54_add_rms_norm",
    "glm54_fused_mtp_input_norm",
    "glm54_fused_qkv_rms_norm",
    "glm54_mrope_k",
    "glm54_mrope_qk",
    "glm54_rms_norm",
    "pack_mrope_axes_mask",
    "warmup_glm54_norms",
]
