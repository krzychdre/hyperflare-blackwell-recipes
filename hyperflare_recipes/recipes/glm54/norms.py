# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""0-ULP single-pass Blackwell-PDL Triton RMSNorm kernels for GLM-5.4 (ROUND_BEFORE_WEIGHT=True)."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.pdl_compile import supports_triton_pdl
from ignition.preparation.triton import warmup_triton

_WARMED_NORMS: set[tuple[object, ...]] = set()
_Q_LORA_RANK = 2048
_KV_LORA_RANK = 512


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
    _WARMED_NORMS.add(key)


__all__ = [
    "glm54_add_rms_norm",
    "glm54_fused_qkv_rms_norm",
    "glm54_rms_norm",
    "warmup_glm54_norms",
]
