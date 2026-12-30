# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused SM-P2P CuTe DSL kernels reusing ``PCIeSmP2PAllGather`` peer staging slabs.

Provides three zero-DMA, CUDA-graph-safe kernels built on ``b12x``'s
``block_pair_barrier`` and ``Memory::Peer`` slab layout:
  1. ``_Dcp3VarHeadGatherLaunch`` — unpadded asymmetric 3-rank variable-head Q gather
     (eliminates 2x padding for 8-head ranks and removes the trailing unpack kernel).
  2. ``_Dcp3VarLseReduceScatterLaunch`` — fused peer-specific 3-rank LSE reduce-scatter
     (each rank sends each peer only its own 8 or 16 heads instead of 24 to both, cutting
     LSE PCIe traffic 2-3x and eliminating pack/merge Triton kernels).
  3. ``_GatedRowMajorSmP2PAllGatherLaunch`` — direct row-major ``[rows, world * cols]``
     all-gather with optional device-side ``gate[0] == 0`` early return BEFORE the
     entry barrier (skips all PCIe traffic and barriers when inactive).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_cg_v4_u32,
    ld_global_nc_v4_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import pack_f32x2_to_bf16x2, unpack_bf16x2
from b12x.comm.pcie._dcp_cute_common import block_pair_barrier, pad_ptrs
from b12x.comm.pcie._sm_allgather_cute import _MAX_BLOCKS, _MAX_PEERS


@dsl_user_op
def _ld_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_f32(addr: Int64, value: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 1. Fused Unpadded Asymmetric 3-Rank Variable-Head Q Gather
# ---------------------------------------------------------------------------


class _Dcp3VarHeadGatherLaunch:
    """Gather variable-width BF16 queries ``(H0, H1, H2) -> [rows, H0+H1+H2, D]`` in one SM-P2P kernel."""

    def __init__(self, rank: int, h0: int, h1: int, h2: int, dim: int, threads: int = 256) -> None:
        if not 0 <= rank < 3:
            raise ValueError(f"rank must be in [0, 3), got {rank}")
        if any(h <= 0 for h in (h0, h1, h2)) or dim <= 0 or (dim * 2) % 16 != 0:
            raise ValueError(f"invalid head geometry {(h0, h1, h2)} dim={dim}")
        self._rank = int(rank)
        self._widths = (int(h0), int(h1), int(h2))
        self._offsets = (0, int(h0), int(h0) + int(h1))
        self._total_heads = int(h0) + int(h1) + int(h2)
        self._dim = int(dim)
        self._head_vec16 = (self._dim * 2) >> 4
        if self._head_vec16 <= 0:
            raise ValueError(f"head_vec16 must be positive for dim={dim}")
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        dst: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        rows: Int64,
        shard_capacity: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            src, dst, staging0, staging1, staging2, signal0, signal1, signal2, rows, shard_capacity
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        dst: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        rows: Int64,
        shard_capacity: Int64,
    ) -> None:
        stagings = (staging0, staging1, staging2)
        signals = (signal0, signal1, signal2)

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        vec_start = Int64(bidx_u) * Int64(self._threads) + Int64(tidx_u)
        vec_stride = Int64(gdim_u) * Int64(self._threads)

        head_vec16 = Int64((self._dim * 2) >> 4)
        total_row_bytes = Int64(self._total_heads * self._dim * 2)
        my_heads = Int64(self._widths[self._rank])
        my_off_bytes = Int64(self._offsets[self._rank] * self._dim * 2)
        my_row_vec16 = my_heads * head_vec16
        my_total_vec16 = rows * my_row_vec16

        src_base = Int64(src.toint())
        dst_base = Int64(dst.toint())

        # Entry barrier before overwriting peer staging slots.
        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=3,
            max_blocks=_MAX_BLOCKS,
        )

        # Phase 1: push ONLY my_heads (unpadded!) to both peers and write own slice directly into dst.
        p0 = (self._rank + 1) % 3
        p1 = (self._rank + 2) % 3
        r0_slot = self._rank if self._rank < p0 else (self._rank - 1)
        r1_slot = self._rank if self._rank < p1 else (self._rank - 1)
        r0_base = Int64(stagings[p0].toint()) + Int64(r0_slot) * shard_capacity
        r1_base = Int64(stagings[p1].toint()) + Int64(r1_slot) * shard_capacity

        v = vec_start
        while v < my_total_vec16:
            row = v // my_row_vec16
            in_row = v - row * my_row_vec16
            in_row_bytes = in_row << Int64(4)
            v0, v1, v2, v3 = ld_global_nc_v4_u32(src_base + (v << Int64(4)))
            st_global_v4_u32(r0_base + (v << Int64(4)), v0, v1, v2, v3)
            st_global_v4_u32(r1_base + (v << Int64(4)), v0, v1, v2, v3)
            st_global_v4_u32(dst_base + row * total_row_bytes + my_off_bytes + in_row_bytes, v0, v1, v2, v3)
            v += vec_stride

        # Mid barrier: flush posted PCIe writes and acquire peer writes.
        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=3,
            max_blocks=_MAX_BLOCKS,
        )

        # Phase 2: read each peer's exact unpadded head slice directly into dst.
        my_stage_base = Int64(stagings[self._rank].toint())
        for step in cutlass.range_constexpr(1, 3):
            peer = (self._rank + step) % 3
            local_slot = peer if peer < self._rank else (peer - 1)
            peer_stage_base = my_stage_base + Int64(local_slot) * shard_capacity
            peer_row_vec16 = Int64(self._widths[peer]) * head_vec16
            peer_off_bytes = Int64(self._offsets[peer] * self._dim * 2)
            peer_total_vec16 = rows * peer_row_vec16
            v = vec_start
            while v < peer_total_vec16:
                row = v // peer_row_vec16
                in_row = v - row * peer_row_vec16
                v0, v1, v2, v3 = ld_global_cg_v4_u32(peer_stage_base + (v << Int64(4)))
                st_global_v4_u32(
                    dst_base + row * total_row_bytes + peer_off_bytes + (in_row << Int64(4)),
                    v0, v1, v2, v3,
                )
                v += vec_stride


@program_cache
def get_compiled_dcp3_var_q_gather(
    rank: int,
    head_widths: tuple[int, int, int],
    dim: int,
    threads: int = 256,
    device_index: int = 0,
) -> Callable:
    del device_index
    h0, h1, h2 = (int(h) for h in head_widths)
    launch = _Dcp3VarHeadGatherLaunch(rank, h0, h1, h2, int(dim), int(threads))
    key = (int(rank), h0, h1, h2, int(dim), int(threads))
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    raw = b12x_compile(
        launch,
        u8_ptr, u8_ptr,
        u8_ptr, u8_ptr, u8_ptr,
        u32_ptr, u32_ptr, u32_ptr,
        1, 256, 1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "flare.dcp3_var_q_gather", 1, key, labels=("rank", "h0", "h1", "h2", "dim", "threads")
        ),
    )

    def run(
        src_ptr: int,
        dst_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        rows: int,
        shard_capacity: int,
        blocks: int,
    ) -> None:
        launch_stream = current_cuda_stream()
        require_min_compute_sms(int(blocks), stream=launch_stream, owner="flare dcp3_var_q_gather")
        raw(
            make_ptr(Uint8, int(src_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(dst_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(staging_ptrs[0]), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(staging_ptrs[1]), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(staging_ptrs[2]), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, int(signal_ptrs[0]), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, int(signal_ptrs[1]), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, int(signal_ptrs[2]), cute.AddressSpace.gmem, assumed_align=4),
            int(rows),
            int(shard_capacity),
            int(blocks),
            launch_stream,
        )

    return attach_programs(run, raw)


# ---------------------------------------------------------------------------
# 2. Fused Peer-Specific 3-Rank Variable-Head LSE Reduce-Scatter
# ---------------------------------------------------------------------------


class _Dcp3VarLseReduceScatterLaunch:
    """Peer-specific 3-rank LSE combine: sends each peer ONLY its own heads (+ FP32 LSE)."""

    def __init__(
        self,
        rank: int,
        h0: int,
        h1: int,
        h2: int,
        dim: int,
        threads: int = 256,
        has_key_counts: bool = False,
        has_swa_counts: bool = False,
    ) -> None:
        if not 0 <= rank < 3:
            raise ValueError(f"rank must be in [0, 3), got {rank}")
        if any(h <= 0 for h in (h0, h1, h2)) or dim <= 0 or (dim * 2) % 16 != 0:
            raise ValueError(f"invalid head geometry {(h0, h1, h2)} dim={dim}")
        if has_swa_counts and not has_key_counts:
            raise ValueError("has_swa_counts=True requires has_key_counts=True")
        self._rank = int(rank)
        self._widths = (int(h0), int(h1), int(h2))
        self._offsets = (0, int(h0), int(h0) + int(h1))
        self._total_heads = int(h0) + int(h1) + int(h2)
        self._dim = int(dim)
        self._head_vec16 = (self._dim * 2) >> 4
        if self._head_vec16 <= 0:
            raise ValueError(f"head_vec16 must be positive for dim={dim}")
        self._threads = int(threads)
        self._has_key_counts = bool(has_key_counts)
        self._has_swa_counts = bool(has_swa_counts)

    @cute.jit
    def __call__(
        self,
        partial: cute.Pointer,
        lse: cute.Pointer,
        dst: cute.Pointer,
        sel_len: cute.Pointer,
        swa_len: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        rows: Int64,
        shard_capacity: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            partial,
            lse,
            dst,
            sel_len,
            swa_len,
            staging0,
            staging1,
            staging2,
            signal0,
            signal1,
            signal2,
            rows,
            shard_capacity,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial: cute.Pointer,
        lse: cute.Pointer,
        dst: cute.Pointer,
        sel_len: cute.Pointer,
        swa_len: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        rows: Int64,
        shard_capacity: Int64,
    ) -> None:
        stagings = (staging0, staging1, staging2)
        signals = (signal0, signal1, signal2)

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()

        head_vec16 = Int64(self._head_vec16)
        head_bytes = Int64(self._dim * 2)
        total_heads_i = Int64(self._total_heads)
        total_row_bytes = total_heads_i * head_bytes
        my_heads_i = Int64(self._widths[self._rank])
        my_off_heads = Int64(self._offsets[self._rank])
        my_row_bytes = my_heads_i * head_bytes
        my_total_items = rows * my_heads_i

        partial_base = Int64(partial.toint())
        lse_base = Int64(lse.toint())
        dst_base = Int64(dst.toint())
        sel_len_base = Int64(sel_len.toint())
        swa_len_base = Int64(swa_len.toint())

        # Entry barrier before overwriting peer staging slots.
        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=3,
            max_blocks=_MAX_BLOCKS,
        )

        # Assign work strictly by (row, head) item per block so the exact same
        # blockIdx.x that writes both partial vectors and FP32 LSE in Phase 1
        # reads them in Phase 2 (block_pair_barrier is strictly per-block).
        if cutlass.const_expr(self._threads >= self._head_vec16 and self._threads % self._head_vec16 == 0):
            heads_per_cta = self._threads // self._head_vec16
            sub_id = Int64(tidx_u) // head_vec16
            lane = Int64(tidx_u) - sub_id * head_vec16
            item_start = Int64(bidx_u) * Int64(heads_per_cta) + sub_id
            item_stride = Int64(gdim_u) * Int64(heads_per_cta)

            # Phase 1: send each peer ONLY its own heads (partial BF16 + FP32 LSE).
            for step in cutlass.range_constexpr(1, 3):
                peer = (self._rank + step) % 3
                remote_slot = self._rank if self._rank < peer else (self._rank - 1)
                remote_base = Int64(stagings[peer].toint()) + Int64(remote_slot) * shard_capacity
                peer_heads_i = Int64(self._widths[peer])
                peer_off_heads = Int64(self._offsets[peer])
                peer_total_items = rows * peer_heads_i
                peer_lse_base = remote_base + ((peer_total_items * head_vec16) << Int64(4))

                item = item_start
                while item < peer_total_items:
                    row = item // peer_heads_i
                    h = item - row * peer_heads_i
                    vec_off = (item * head_vec16 + lane) << Int64(4)
                    src_off = row * total_row_bytes + (peer_off_heads + h) * head_bytes + (lane << Int64(4))
                    v0, v1, v2, v3 = ld_global_nc_v4_u32(partial_base + src_off)
                    st_global_v4_u32(remote_base + vec_off, v0, v1, v2, v3)
                    if lane == Int64(0):
                        val = _ld_nc_f32(lse_base + ((row * total_heads_i + peer_off_heads + h) << Int64(2)))
                        if cutlass.const_expr(self._has_key_counts):
                            kc = _ld_nc_i32(sel_len_base + (row << Int64(2)))
                            if cutlass.const_expr(self._has_swa_counts):
                                kc = kc + _ld_nc_i32(swa_len_base + (row << Int64(2)))
                            if kc <= Int32(0):
                                val = Float32(float("-inf"))
                        _st_f32(peer_lse_base + (item << Int64(2)), val)
                    item += item_stride

            # Mid barrier: flush posted PCIe writes and acquire peer writes.
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=3,
                max_blocks=_MAX_BLOCKS,
            )

            # Phase 2: online-softmax merge of (own, peer0, peer1) in FP32 and store BF16 directly.
            my_stage_base = Int64(stagings[self._rank].toint())
            p0 = (self._rank + 1) % 3
            p1 = (self._rank + 2) % 3
            s0_slot = p0 if p0 < self._rank else (p0 - 1)
            s1_slot = p1 if p1 < self._rank else (p1 - 1)
            rec0_base = my_stage_base + Int64(s0_slot) * shard_capacity
            rec1_base = my_stage_base + Int64(s1_slot) * shard_capacity
            lse_off_bytes = (my_total_items * head_vec16) << Int64(4)
            rec0_lse_base = rec0_base + lse_off_bytes
            rec1_lse_base = rec1_base + lse_off_bytes

            item = item_start
            while item < my_total_items:
                row = item // my_heads_i
                h = item - row * my_heads_i
                vec_off = (item * head_vec16 + lane) << Int64(4)
                own_lse = _ld_nc_f32(lse_base + ((row * total_heads_i + my_off_heads + h) << Int64(2)))
                if cutlass.const_expr(self._has_key_counts):
                    kc = _ld_nc_i32(sel_len_base + (row << Int64(2)))
                    if cutlass.const_expr(self._has_swa_counts):
                        kc = kc + _ld_nc_i32(swa_len_base + (row << Int64(2)))
                    if kc <= Int32(0):
                        own_lse = Float32(float("-inf"))
                lse0 = _ld_cg_f32(rec0_lse_base + (item << Int64(2)))
                lse1 = _ld_cg_f32(rec1_lse_base + (item << Int64(2)))

                # Match _merge_variable_lse_kernel semantics including all -inf rows.
                largest = own_lse
                if lse0 > largest:
                    largest = lse0
                if lse1 > largest:
                    largest = lse1
                base = largest if largest > Float32(float("-inf")) else Float32(0.0)
                w_own = cute.math.exp(own_lse - base, fastmath=False) if cute.math.isfinite(own_lse) else Float32(0.0)
                w0 = cute.math.exp(lse0 - base, fastmath=False) if cute.math.isfinite(lse0) else Float32(0.0)
                w1 = cute.math.exp(lse1 - base, fastmath=False) if cute.math.isfinite(lse1) else Float32(0.0)
                total = w_own + w0 + w1
                inv_total = (Float32(1.0) / total) if total > Float32(0.0) else Float32(0.0)

                o0 = Uint32(0)
                o1 = Uint32(0)
                o2 = Uint32(0)
                o3 = Uint32(0)
                if w_own > Float32(0.0):
                    src_off = row * total_row_bytes + (my_off_heads + h) * head_bytes + (lane << Int64(4))
                    o0, o1, o2, o3 = ld_global_nc_v4_u32(partial_base + src_off)
                a0 = Uint32(0)
                a1 = Uint32(0)
                a2 = Uint32(0)
                a3 = Uint32(0)
                if w0 > Float32(0.0):
                    a0, a1, a2, a3 = ld_global_cg_v4_u32(rec0_base + vec_off)
                b0 = Uint32(0)
                b1 = Uint32(0)
                b2 = Uint32(0)
                b3 = Uint32(0)
                if w1 > Float32(0.0):
                    b0, b1, b2, b3 = ld_global_cg_v4_u32(rec1_base + vec_off)

                # Unpack 4 x bf16x2 -> 8 x f32, combine guarded by w > 0 to avoid 0.0 * NaN, repack.
                r0 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                r1 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                r2 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                r3 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                if total > Float32(0.0):
                    acc0l = Float32(0.0)
                    acc0h = Float32(0.0)
                    acc1l = Float32(0.0)
                    acc1h = Float32(0.0)
                    acc2l = Float32(0.0)
                    acc2h = Float32(0.0)
                    acc3l = Float32(0.0)
                    acc3h = Float32(0.0)
                    if w_own > Float32(0.0):
                        o0l, o0h = unpack_bf16x2(o0)
                        o1l, o1h = unpack_bf16x2(o1)
                        o2l, o2h = unpack_bf16x2(o2)
                        o3l, o3h = unpack_bf16x2(o3)
                        acc0l = acc0l + w_own * o0l
                        acc0h = acc0h + w_own * o0h
                        acc1l = acc1l + w_own * o1l
                        acc1h = acc1h + w_own * o1h
                        acc2l = acc2l + w_own * o2l
                        acc2h = acc2h + w_own * o2h
                        acc3l = acc3l + w_own * o3l
                        acc3h = acc3h + w_own * o3h
                    if w0 > Float32(0.0):
                        a0l, a0h = unpack_bf16x2(a0)
                        a1l, a1h = unpack_bf16x2(a1)
                        a2l, a2h = unpack_bf16x2(a2)
                        a3l, a3h = unpack_bf16x2(a3)
                        acc0l = acc0l + w0 * a0l
                        acc0h = acc0h + w0 * a0h
                        acc1l = acc1l + w0 * a1l
                        acc1h = acc1h + w0 * a1h
                        acc2l = acc2l + w0 * a2l
                        acc2h = acc2h + w0 * a2h
                        acc3l = acc3l + w0 * a3l
                        acc3h = acc3h + w0 * a3h
                    if w1 > Float32(0.0):
                        b0l, b0h = unpack_bf16x2(b0)
                        b1l, b1h = unpack_bf16x2(b1)
                        b2l, b2h = unpack_bf16x2(b2)
                        b3l, b3h = unpack_bf16x2(b3)
                        acc0l = acc0l + w1 * b0l
                        acc0h = acc0h + w1 * b0h
                        acc1l = acc1l + w1 * b1l
                        acc1h = acc1h + w1 * b1h
                        acc2l = acc2l + w1 * b2l
                        acc2h = acc2h + w1 * b2h
                        acc3l = acc3l + w1 * b3l
                        acc3h = acc3h + w1 * b3h
                    r0 = pack_f32x2_to_bf16x2(acc0l * inv_total, acc0h * inv_total)
                    r1 = pack_f32x2_to_bf16x2(acc1l * inv_total, acc1h * inv_total)
                    r2 = pack_f32x2_to_bf16x2(acc2l * inv_total, acc2h * inv_total)
                    r3 = pack_f32x2_to_bf16x2(acc3l * inv_total, acc3h * inv_total)

                st_global_v4_u32(dst_base + row * my_row_bytes + h * head_bytes + (lane << Int64(4)), r0, r1, r2, r3)
                item += item_stride
        else:
            # Fallback when head_vec16 does not evenly divide threads: one (row, head) per CTA step.
            item_start = Int64(bidx_u)
            item_stride = Int64(gdim_u)
            for step in cutlass.range_constexpr(1, 3):
                peer = (self._rank + step) % 3
                remote_slot = self._rank if self._rank < peer else (self._rank - 1)
                remote_base = Int64(stagings[peer].toint()) + Int64(remote_slot) * shard_capacity
                peer_heads_i = Int64(self._widths[peer])
                peer_off_heads = Int64(self._offsets[peer])
                peer_total_items = rows * peer_heads_i
                peer_lse_base = remote_base + ((peer_total_items * head_vec16) << Int64(4))

                item = item_start
                while item < peer_total_items:
                    row = item // peer_heads_i
                    h = item - row * peer_heads_i
                    if Int64(tidx_u) == Int64(0):
                        val = _ld_nc_f32(lse_base + ((row * total_heads_i + peer_off_heads + h) << Int64(2)))
                        if cutlass.const_expr(self._has_key_counts):
                            kc = _ld_nc_i32(sel_len_base + (row << Int64(2)))
                            if cutlass.const_expr(self._has_swa_counts):
                                kc = kc + _ld_nc_i32(swa_len_base + (row << Int64(2)))
                            if kc <= Int32(0):
                                val = Float32(float("-inf"))
                        _st_f32(peer_lse_base + (item << Int64(2)), val)
                    lane = Int64(tidx_u)
                    while lane < head_vec16:
                        vec_off = (item * head_vec16 + lane) << Int64(4)
                        src_off = row * total_row_bytes + (peer_off_heads + h) * head_bytes + (lane << Int64(4))
                        v0, v1, v2, v3 = ld_global_nc_v4_u32(partial_base + src_off)
                        st_global_v4_u32(remote_base + vec_off, v0, v1, v2, v3)
                        lane += Int64(self._threads)
                    item += item_stride

            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=3,
                max_blocks=_MAX_BLOCKS,
            )

            my_stage_base = Int64(stagings[self._rank].toint())
            p0 = (self._rank + 1) % 3
            p1 = (self._rank + 2) % 3
            s0_slot = p0 if p0 < self._rank else (p0 - 1)
            s1_slot = p1 if p1 < self._rank else (p1 - 1)
            rec0_base = my_stage_base + Int64(s0_slot) * shard_capacity
            rec1_base = my_stage_base + Int64(s1_slot) * shard_capacity
            lse_off_bytes = (my_total_items * head_vec16) << Int64(4)
            rec0_lse_base = rec0_base + lse_off_bytes
            rec1_lse_base = rec1_base + lse_off_bytes

            item = item_start
            while item < my_total_items:
                row = item // my_heads_i
                h = item - row * my_heads_i
                own_lse = _ld_nc_f32(lse_base + ((row * total_heads_i + my_off_heads + h) << Int64(2)))
                if cutlass.const_expr(self._has_key_counts):
                    kc = _ld_nc_i32(sel_len_base + (row << Int64(2)))
                    if cutlass.const_expr(self._has_swa_counts):
                        kc = kc + _ld_nc_i32(swa_len_base + (row << Int64(2)))
                    if kc <= Int32(0):
                        own_lse = Float32(float("-inf"))
                lse0 = _ld_cg_f32(rec0_lse_base + (item << Int64(2)))
                lse1 = _ld_cg_f32(rec1_lse_base + (item << Int64(2)))
                largest = own_lse
                if lse0 > largest:
                    largest = lse0
                if lse1 > largest:
                    largest = lse1
                base = largest if largest > Float32(float("-inf")) else Float32(0.0)
                w_own = cute.math.exp(own_lse - base, fastmath=False) if cute.math.isfinite(own_lse) else Float32(0.0)
                w0 = cute.math.exp(lse0 - base, fastmath=False) if cute.math.isfinite(lse0) else Float32(0.0)
                w1 = cute.math.exp(lse1 - base, fastmath=False) if cute.math.isfinite(lse1) else Float32(0.0)
                total = w_own + w0 + w1
                inv_total = (Float32(1.0) / total) if total > Float32(0.0) else Float32(0.0)

                lane = Int64(tidx_u)
                while lane < head_vec16:
                    vec_off = (item * head_vec16 + lane) << Int64(4)
                    o0 = Uint32(0)
                    o1 = Uint32(0)
                    o2 = Uint32(0)
                    o3 = Uint32(0)
                    if w_own > Float32(0.0):
                        src_off = row * total_row_bytes + (my_off_heads + h) * head_bytes + (lane << Int64(4))
                        o0, o1, o2, o3 = ld_global_nc_v4_u32(partial_base + src_off)
                    a0 = Uint32(0)
                    a1 = Uint32(0)
                    a2 = Uint32(0)
                    a3 = Uint32(0)
                    if w0 > Float32(0.0):
                        a0, a1, a2, a3 = ld_global_cg_v4_u32(rec0_base + vec_off)
                    b0 = Uint32(0)
                    b1 = Uint32(0)
                    b2 = Uint32(0)
                    b3 = Uint32(0)
                    if w1 > Float32(0.0):
                        b0, b1, b2, b3 = ld_global_cg_v4_u32(rec1_base + vec_off)
                    r0 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                    r1 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                    r2 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                    r3 = pack_f32x2_to_bf16x2(Float32(0.0), Float32(0.0))
                    if total > Float32(0.0):
                        acc0l = Float32(0.0)
                        acc0h = Float32(0.0)
                        acc1l = Float32(0.0)
                        acc1h = Float32(0.0)
                        acc2l = Float32(0.0)
                        acc2h = Float32(0.0)
                        acc3l = Float32(0.0)
                        acc3h = Float32(0.0)
                        if w_own > Float32(0.0):
                            o0l, o0h = unpack_bf16x2(o0)
                            o1l, o1h = unpack_bf16x2(o1)
                            o2l, o2h = unpack_bf16x2(o2)
                            o3l, o3h = unpack_bf16x2(o3)
                            acc0l = acc0l + w_own * o0l
                            acc0h = acc0h + w_own * o0h
                            acc1l = acc1l + w_own * o1l
                            acc1h = acc1h + w_own * o1h
                            acc2l = acc2l + w_own * o2l
                            acc2h = acc2h + w_own * o2h
                            acc3l = acc3l + w_own * o3l
                            acc3h = acc3h + w_own * o3h
                        if w0 > Float32(0.0):
                            a0l, a0h = unpack_bf16x2(a0)
                            a1l, a1h = unpack_bf16x2(a1)
                            a2l, a2h = unpack_bf16x2(a2)
                            a3l, a3h = unpack_bf16x2(a3)
                            acc0l = acc0l + w0 * a0l
                            acc0h = acc0h + w0 * a0h
                            acc1l = acc1l + w0 * a1l
                            acc1h = acc1h + w0 * a1h
                            acc2l = acc2l + w0 * a2l
                            acc2h = acc2h + w0 * a2h
                            acc3l = acc3l + w0 * a3l
                            acc3h = acc3h + w0 * a3h
                        if w1 > Float32(0.0):
                            b0l, b0h = unpack_bf16x2(b0)
                            b1l, b1h = unpack_bf16x2(b1)
                            b2l, b2h = unpack_bf16x2(b2)
                            b3l, b3h = unpack_bf16x2(b3)
                            acc0l = acc0l + w1 * b0l
                            acc0h = acc0h + w1 * b0h
                            acc1l = acc1l + w1 * b1l
                            acc1h = acc1h + w1 * b1h
                            acc2l = acc2l + w1 * b2l
                            acc2h = acc2h + w1 * b2h
                            acc3l = acc3l + w1 * b3l
                            acc3h = acc3h + w1 * b3h
                        r0 = pack_f32x2_to_bf16x2(acc0l * inv_total, acc0h * inv_total)
                        r1 = pack_f32x2_to_bf16x2(acc1l * inv_total, acc1h * inv_total)
                        r2 = pack_f32x2_to_bf16x2(acc2l * inv_total, acc2h * inv_total)
                        r3 = pack_f32x2_to_bf16x2(acc3l * inv_total, acc3h * inv_total)
                    st_global_v4_u32(dst_base + row * my_row_bytes + h * head_bytes + (lane << Int64(4)), r0, r1, r2, r3)
                    lane += Int64(self._threads)
                item += item_stride


@program_cache
def get_compiled_dcp3_var_lse_rs(
    rank: int,
    head_widths: tuple[int, int, int],
    dim: int,
    threads: int = 256,
    device_index: int = 0,
    has_key_counts: bool = False,
    has_swa_counts: bool = False,
) -> Callable:
    del device_index
    h0, h1, h2 = (int(h) for h in head_widths)
    hk = bool(has_key_counts)
    hs = bool(has_swa_counts)
    launch = _Dcp3VarLseReduceScatterLaunch(rank, h0, h1, h2, int(dim), int(threads), hk, hs)
    key = (int(rank), h0, h1, h2, int(dim), int(threads), hk, hs)
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    i32_ptr = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    f32_ptr = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    raw = b12x_compile(
        launch,
        u8_ptr, f32_ptr, u8_ptr, i32_ptr, i32_ptr,
        u8_ptr, u8_ptr, u8_ptr,
        u32_ptr, u32_ptr, u32_ptr,
        1, 256, 1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "flare.dcp3_var_lse_rs",
            2,
            key,
            labels=("rank", "h0", "h1", "h2", "dim", "threads", "has_key_counts", "has_swa_counts"),
        ),
    )

    def run(
        partial_ptr: int,
        lse_ptr: int,
        dst_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        rows: int,
        shard_capacity: int,
        blocks: int,
        sel_len_ptr: int = 16,
        swa_len_ptr: int = 16,
    ) -> None:
        launch_stream = current_cuda_stream()
        require_min_compute_sms(int(blocks), stream=launch_stream, owner="flare dcp3_var_lse_rs")
        raw(
            make_ptr(Uint8, int(partial_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, int(lse_ptr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, int(dst_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, int(sel_len_ptr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, int(swa_len_ptr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, int(staging_ptrs[0]), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(staging_ptrs[1]), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(staging_ptrs[2]), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, int(signal_ptrs[0]), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, int(signal_ptrs[1]), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, int(signal_ptrs[2]), cute.AddressSpace.gmem, assumed_align=4),
            int(rows),
            int(shard_capacity),
            int(blocks),
            launch_stream,
        )

    return attach_programs(run, raw)


# ---------------------------------------------------------------------------
# 3. Gated Row-Major SM-P2P AllGather (VP-Sampling & Logprobs)
# ---------------------------------------------------------------------------


class _GatedRowMajorSmP2PAllGatherLaunch:
    """Gather ``[rows, cols]`` directly into row-major ``[rows, world * cols]`` with optional gate."""

    def __init__(self, world_size: int, rank: int, has_gate: bool, threads: int = 256) -> None:
        if world_size < 2 or world_size > _MAX_PEERS:
            raise ValueError(f"world_size must be in [2, {_MAX_PEERS}], got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._has_gate = bool(has_gate)
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        dst: cute.Pointer,
        gate: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int64,
        row_bytes: Int64,
        shard_capacity: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            src, dst, gate,
            staging0, staging1, staging2, staging3, staging4, staging5, staging6, staging7,
            staging8, staging9, staging10, staging11, staging12, staging13, staging14, staging15,
            signal0, signal1, signal2, signal3, signal4, signal5, signal6, signal7,
            signal8, signal9, signal10, signal11, signal12, signal13, signal14, signal15,
            rows, row_bytes, shard_capacity,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        dst: cute.Pointer,
        gate: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int64,
        row_bytes: Int64,
        shard_capacity: Int64,
    ) -> None:
        # Check rank-agreed device gate BEFORE entering any barrier or issuing PCIe writes.
        active = True
        if cutlass.const_expr(self._has_gate):
            gate_val = Int32(cute.arch.load(gate, Int32))
            if gate_val == Int32(0):
                active = False

        if active:
            stagings = (
                staging0, staging1, staging2, staging3, staging4, staging5, staging6, staging7,
                staging8, staging9, staging10, staging11, staging12, staging13, staging14, staging15,
            )
            signals = (
                signal0, signal1, signal2, signal3, signal4, signal5, signal6, signal7,
                signal8, signal9, signal10, signal11, signal12, signal13, signal14, signal15,
            )

            tidx_u, _, _ = cute.arch.thread_idx()
            bidx_u, _, _ = cute.arch.block_idx()
            gdim_u, _, _ = cute.arch.grid_dim()
            vec_start = Int64(bidx_u) * Int64(self._threads) + Int64(tidx_u)
            vec_stride = Int64(gdim_u) * Int64(self._threads)

            row_vec16 = row_bytes >> Int64(4)
            num_vec16 = rows * row_vec16
            dst_row_bytes = Int64(self._world_size) * row_bytes
            own_off_bytes = Int64(self._rank) * row_bytes
            src_base = Int64(src.toint())
            dst_base = Int64(dst.toint())

            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

            # Phase 1: push contiguous shard to peers and write own shard directly row-major.
            vec_idx = vec_start
            while vec_idx < num_vec16:
                byte_off = vec_idx << Int64(4)
                row = vec_idx // row_vec16
                in_row_bytes = (vec_idx - row * row_vec16) << Int64(4)
                v0, v1, v2, v3 = ld_global_nc_v4_u32(src_base + byte_off)
                for step in cutlass.range_constexpr(1, self._world_size):
                    peer = (self._rank + step) % self._world_size
                    remote_slot = self._rank if self._rank < peer else (self._rank - 1)
                    remote_base = Int64(stagings[peer].toint()) + Int64(remote_slot) * shard_capacity
                    st_global_v4_u32(remote_base + byte_off, v0, v1, v2, v3)
                st_global_v4_u32(dst_base + row * dst_row_bytes + own_off_bytes + in_row_bytes, v0, v1, v2, v3)
                vec_idx += vec_stride

            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

            # Phase 2: write each peer's shard directly into row-major dst (no transpose kernel!).
            my_stage_base = Int64(stagings[self._rank].toint())
            for step in cutlass.range_constexpr(1, self._world_size):
                peer = (self._rank + step) % self._world_size
                local_slot = peer if peer < self._rank else (peer - 1)
                peer_stage_base = my_stage_base + Int64(local_slot) * shard_capacity
                peer_off_bytes = Int64(peer) * row_bytes
                vec_idx = vec_start
                while vec_idx < num_vec16:
                    byte_off = vec_idx << Int64(4)
                    row = vec_idx // row_vec16
                    in_row_bytes = (vec_idx - row * row_vec16) << Int64(4)
                    v0, v1, v2, v3 = ld_global_cg_v4_u32(peer_stage_base + byte_off)
                    st_global_v4_u32(dst_base + row * dst_row_bytes + peer_off_bytes + in_row_bytes, v0, v1, v2, v3)
                    vec_idx += vec_stride


@program_cache
def get_compiled_row_major_sm_p2p_all_gather(
    world_size: int,
    rank: int,
    has_gate: bool,
    threads: int = 256,
    device_index: int = 0,
) -> Callable:
    del device_index
    launch = _GatedRowMajorSmP2PAllGatherLaunch(int(world_size), int(rank), bool(has_gate), int(threads))
    key = (int(world_size), int(rank), bool(has_gate), int(threads))
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    i32_ptr = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    raw = b12x_compile(
        launch,
        u8_ptr, u8_ptr, i32_ptr,
        *(u8_ptr for _ in range(_MAX_PEERS)),
        *(u32_ptr for _ in range(_MAX_PEERS)),
        1, 256, 256, 1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "flare.row_major_sm_p2p_all_gather", 1, key, labels=("world_size", "rank", "has_gate", "threads")
        ),
    )

    def run(
        src_ptr: int,
        dst_ptr: int,
        gate_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        rows: int,
        row_bytes: int,
        shard_capacity: int,
        blocks: int,
    ) -> None:
        stagings = pad_ptrs(staging_ptrs, world_size, max_peers=_MAX_PEERS)
        signals = pad_ptrs(signal_ptrs, world_size, max_peers=_MAX_PEERS)
        launch_stream = current_cuda_stream()
        require_min_compute_sms(int(blocks), stream=launch_stream, owner="flare row_major_sm_p2p_all_gather")
        raw(
            make_ptr(Uint8, int(src_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(dst_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, int(gate_ptr), cute.AddressSpace.gmem, assumed_align=4),
            *(make_ptr(Uint8, ptr, cute.AddressSpace.gmem, assumed_align=16) for ptr in stagings),
            *(make_ptr(Uint32, ptr, cute.AddressSpace.gmem, assumed_align=4) for ptr in signals),
            int(rows),
            int(row_bytes),
            int(shard_capacity),
            int(blocks),
            launch_stream,
        )

    return attach_programs(run, raw)


__all__ = [
    "get_compiled_dcp3_var_lse_rs",
    "get_compiled_dcp3_var_q_gather",
    "get_compiled_row_major_sm_p2p_all_gather",
]
