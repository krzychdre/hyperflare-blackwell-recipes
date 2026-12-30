# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head-sharded GLM-5.4 absorbed MLA with IndexShare and cycle-1 dual-bank SWA attention."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from dataclasses import dataclass

from b12x.attention import sparse_mla
from b12x.attention._shared.mrope import compute_inv_freq, plan_mrope, run_mrope
from b12x.attention.dsa_indexer import glm_unpooled
from b12x.gemm.blockscaled import NVFP4LinearWeight
from b12x.preparation import PreparedCall
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.head_exchange import (
    PreparedVariableHeadGather,
    PreparedVariableLseReduceScatter,
    variable_pack_width,
)
from hyperflare_recipes.components.linear import BatchedUnquantizedProjection, prepare_projection
from hyperflare_recipes.components.sparse_mla import PreparedGlmNsaLatentCacheWriter, PreparedSparseMLA
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .contract import LATENT_RECORD_BYTES, LOOP_SWA_WINDOW, PAGE_RECORDS
from .dcp_tp6 import (
    DCPDedupBundle,
    DCP_DEDUP_MAX_ROWS,
    DCP_SLICE_ROWS,
    PreparedGlm54DCPKVGather,
    PreparedGlm54DCPKVReconstruct,
    _compute_sp_bounds,
    subgroup_head_widths,
)
from .indexer import (
    INDEX_HEAD_DIM,
    INDEX_K_NORM_EPS,
    INDEX_ROPE_DIM,
    INDEX_TOPK,
    IndexMetadata,
    IndexScratch,
    PreparedGlm54Indexer,
)
from .model import DEFAULT_MROPE_SECTION, DEFAULT_TEXT_ROPE_THETA
from .norms import glm54_fused_qkv_rms_norm, glm54_mrope_k, glm54_mrope_qk, glm54_rms_norm, warmup_glm54_norms
from .state import MLAState

HIDDEN_SIZE = 6144
NUM_HEADS = 64
Q_LORA_RANK = 2048
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
V_HEAD_DIM = 256
ABSORBED_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
QKV_A_WIDTH = Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM
SUPPORTED_LOCAL_HEADS = (8, 16, 32, 64)


@dataclass(frozen=True)
class DCPTailPad:
    """Per-step hoisted padding templates for TP6 DCP slice tails (``rows % dcp_slice_rows != 0``).

    Avoids re-allocating identical zero/``-1`` pad tensors in every attention layer.
    """

    q_zeros_by_heads: tuple[tuple[int, torch.Tensor], ...]
    idx_neg1: torch.Tensor
    zero_1d: torch.Tensor
    swa_neg1: torch.Tensor | None = None

    def q_zeros(self, heads: int) -> torch.Tensor:
        for h, tensor in self.q_zeros_by_heads:
            if h == heads:
                return tensor
        raise KeyError(f"DCPTailPad missing q_zeros for local head count {heads}")

    @classmethod
    def allocate(
        cls,
        pad: int,
        *,
        head_counts: tuple[int, ...],
        topk: int,
        swa_width: int | None,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> DCPTailPad:
        unique_heads = tuple(sorted(set(head_counts)))
        return cls(
            q_zeros_by_heads=tuple(
                (h, torch.zeros((pad, h, ABSORBED_HEAD_DIM), dtype=dtype, device=device))
                for h in unique_heads
            ),
            idx_neg1=torch.full((pad, topk), -1, dtype=torch.int32, device=device),
            zero_1d=torch.zeros((pad,), dtype=torch.int32, device=device),
            swa_neg1=(
                None
                if swa_width is None
                else torch.full((pad, swa_width), -1, dtype=torch.int32, device=device)
            ),
        )


def _output_width(weight) -> int:
    """Return output row count of a BF16 tensor or packed projection weight."""
    return int(weight.shape[0]) if isinstance(weight, torch.Tensor) else int(weight.out_features)


def _projection_activation_mode(weight) -> str:
    """Select A16 activations for uncalibrated NVFP4 projections and auto otherwise."""
    parts = getattr(weight, "parts", (weight,))
    for part in parts:
        if isinstance(part, NVFP4LinearWeight) and getattr(part, "activation_global_scale", None) is None:
            return "a16"
    return "auto"


def _validate_blocks_per_page(page_tokens: int, *, dcp_degree: int = 1) -> int:
    if type(dcp_degree) is not int or dcp_degree <= 0:
        raise ValueError(f"GLM-5.4 dcp_degree must be a positive integer, got {dcp_degree!r}")
    unit = PAGE_RECORDS * dcp_degree
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % unit != 0:
        raise ValueError(f"GLM-5.4 page_tokens must be a positive multiple of {unit}, got {page_tokens!r}")
    return (page_tokens // dcp_degree) // PAGE_RECORDS


@dataclass(frozen=True)
class MLAScratch:
    """Caller-owned intermediate and selection buffers for one GLM-5.4 MLA layer."""

    projected_input: torch.Tensor
    query_input: torch.Tensor
    query_residual: torch.Tensor
    latent_input: torch.Tensor
    k_pe_input: torch.Tensor
    latent: torch.Tensor
    k_pe: torch.Tensor
    query: torch.Tensor
    absorbed_query: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    output: torch.Tensor
    visible: torch.Tensor
    index: IndexScratch | None
    selected_indices: torch.Tensor
    selected_lengths: torch.Tensor
    swa_selected_indices: torch.Tensor | None = None
    swa_selected_lengths: torch.Tensor | None = None
    dcp_q_all: torch.Tensor | None = None
    dcp_attended_all: torch.Tensor | None = None
    dcp_lse_all: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        heads: int,
        blocks: int,
        mode: str,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        loop_swa_window: int = LOOP_SWA_WINDOW,
        has_indexer: bool = True,
        has_swa: bool = True,
        dcp_size: int = 1,
        dcp_degree: int | None = None,
        empty: bool = False,
        buffers=None,
    ) -> MLAScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"GLM-5.4 MLA scratch requires positive token capacity, got {tokens!r}")
        if heads not in SUPPORTED_LOCAL_HEADS:
            raise ValueError(
                f"GLM-5.4 MLA requires local head count in {SUPPORTED_LOCAL_HEADS}, got {heads!r}"
            )
        if type(blocks) is not int or blocks <= 0:
            raise ValueError(f"GLM-5.4 MLA scratch requires positive block capacity, got {blocks!r}")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA scratch requires mode 'decode' or 'prefill', got {mode!r}")
        if buffers is not None and empty:
            raise ValueError("GLM-5.4 MLA scratch cannot combine GraphBuffers with empty=True")
        eff_dcp = dcp_size if dcp_degree is None else dcp_degree
        _validate_blocks_per_page(page_tokens, dcp_degree=eff_dcp)

        alloc = torch.empty if empty else torch.zeros

        def buf(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            if buffers is not None:
                return buffers.zeros(shape, dtype)
            return alloc(shape, dtype=dtype, device=device)

        projected = buf(tokens, QKV_A_WIDTH)
        index = (
            IndexScratch.allocate(
                tokens,
                blocks,
                mode,
                device,
                page_tokens=page_tokens,
                dcp_size=eff_dcp,
                empty=empty,
                buffers=buffers,
            )
            if has_indexer
            else None
        )
        selected_indices = (
            index.topk_indices if index is not None else buf(tokens, INDEX_TOPK, dtype=torch.int32)
        )
        selected_lengths = (
            index.selected_lengths if index is not None else buf(tokens, dtype=torch.int32)
        )
        swa_width = loop_swa_window // eff_dcp if (eff_dcp == 4 and mode == "decode") else loop_swa_window
        swa_selected_indices = buf(tokens, swa_width, dtype=torch.int32) if has_swa else None
        swa_selected_lengths = buf(tokens, dtype=torch.int32) if has_swa else None
        dcp_decode = eff_dcp == 4 and mode == "decode"
        dcp_q_all = buf(tokens, NUM_HEADS, ABSORBED_HEAD_DIM) if dcp_decode else None
        dcp_attended_all = buf(tokens, NUM_HEADS, KV_LORA_RANK) if dcp_decode else None
        dcp_lse_all = buf(tokens, NUM_HEADS, dtype=torch.float32) if dcp_decode else None
        return cls(
            projected_input=projected,
            query_input=projected[:, :Q_LORA_RANK],
            query_residual=buf(tokens, Q_LORA_RANK),
            latent_input=projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
            k_pe_input=projected[:, Q_LORA_RANK + KV_LORA_RANK :],
            # plan_glm_nsa_cache_writer captures kv_c and k_pe in Plan._materialize
            # for the lifetime of the plan. Keep these two small buffers outside
            # GraphBufferPool so they cannot pin shared BF16 chunks across retire().
            latent=alloc((tokens, KV_LORA_RANK), dtype=torch.bfloat16, device=device),
            k_pe=alloc((tokens, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device),
            query=buf(tokens, heads, QK_HEAD_DIM),
            absorbed_query=buf(tokens, heads, ABSORBED_HEAD_DIM),
            attended=buf(tokens, heads, KV_LORA_RANK),
            expanded=buf(tokens, heads, V_HEAD_DIM),
            output=buf(tokens, HIDDEN_SIZE),
            visible=buf(tokens, dtype=torch.int32),
            index=index,
            selected_indices=selected_indices,
            selected_lengths=selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
            dcp_q_all=dcp_q_all,
            dcp_attended_all=dcp_attended_all,
            dcp_lse_all=dcp_lse_all,
        )

    def rows(self, tokens: int, mode: str) -> MLAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("GLM-5.4 MLA rows exceed scratch capacity")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA rows require mode 'decode' or 'prefill', got {mode!r}")
        index = None if self.index is None else self.index.rows(tokens, mode)
        return MLAScratch(
            projected_input=self.projected_input[:tokens],
            query_input=self.query_input[:tokens],
            query_residual=self.query_residual[:tokens],
            latent_input=self.latent_input[:tokens],
            k_pe_input=self.k_pe_input[:tokens],
            latent=self.latent[:tokens],
            k_pe=self.k_pe[:tokens],
            query=self.query[:tokens],
            absorbed_query=self.absorbed_query[:tokens],
            attended=self.attended[:tokens],
            expanded=self.expanded[:tokens],
            output=self.output[:tokens],
            visible=self.visible[:tokens],
            index=index,
            selected_indices=index.topk_indices if index is not None else self.selected_indices[:tokens],
            selected_lengths=index.selected_lengths if index is not None else self.selected_lengths[:tokens],
            swa_selected_indices=None if self.swa_selected_indices is None else self.swa_selected_indices[:tokens],
            swa_selected_lengths=None if self.swa_selected_lengths is None else self.swa_selected_lengths[:tokens],
            dcp_q_all=None if self.dcp_q_all is None else self.dcp_q_all[:tokens],
            dcp_attended_all=None if self.dcp_attended_all is None else self.dcp_attended_all[:tokens],
            dcp_lse_all=None if self.dcp_lse_all is None else self.dcp_lse_all[:tokens],
        )

    def for_heads(self, local_heads: int) -> MLAScratch:
        """Shrink the head-indexed workspace to ``local_heads`` heads without copying.

        ``tensor[:, :local_heads, :]`` is not contiguous for more than one token and
        sparse MLA rejects it, so each buffer is cut as a flat prefix of the storage:
        a self-consistent workspace, not a logical head slice of the parent.
        """
        if local_heads == self.query.shape[1]:
            return self
        if local_heads not in SUPPORTED_LOCAL_HEADS or local_heads > self.query.shape[1]:
            raise ValueError(
                f"GLM-5.4 MLA scratch view requires local head count in {SUPPORTED_LOCAL_HEADS} "
                f"not above {self.query.shape[1]}, got {local_heads!r}"
            )
        tokens = int(self.query.shape[0])

        def prefix(tensor: torch.Tensor, width: int) -> torch.Tensor:
            return tensor.reshape(-1)[: tokens * local_heads * width].view(tokens, local_heads, width)

        return replace(
            self,
            query=prefix(self.query, QK_HEAD_DIM),
            absorbed_query=prefix(self.absorbed_query, ABSORBED_HEAD_DIM),
            attended=prefix(self.attended, KV_LORA_RANK),
            expanded=prefix(self.expanded, V_HEAD_DIM),
        )


def _validate_cache_tensor(
    cache: torch.Tensor,
    device: torch.device,
    label: str,
    *,
    expected_page_size: int = PAGE_RECORDS,
) -> None:
    if (
        not isinstance(cache, torch.Tensor)
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or tuple(cache.shape[1:]) != (expected_page_size, LATENT_RECORD_BYTES)
        or cache.device != device
    ):
        raise ValueError(
            f"{label} must be uint8 [blocks, {expected_page_size}, {LATENT_RECORD_BYTES}] on {device}"
        )
    min_block_stride = expected_page_size * LATENT_RECORD_BYTES
    if (
        cache.stride(2) != 1
        or cache.stride(1) != LATENT_RECORD_BYTES
        or cache.stride(0) < min_block_stride
        or cache.stride(0) % 16 != 0
        or cache.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"{label} must have packed 656-byte records and 16-byte-aligned block stride >= {min_block_stride}, "
            f"got strides {tuple(cache.stride())}"
        )


def _declare_mrope_plan(
    *,
    session,
    name: str,
    device: torch.device,
    position_axes: int,
    mrope_section: tuple[int, int, int],
    pos_tensor: torch.Tensor,
    inv_freq: torch.Tensor,
    example_q_rot: torch.Tensor,
    example_k_rot: torch.Tensor | None,
    example_q_out: torch.Tensor,
    example_k_out: torch.Tensor | None,
):
    plan = plan_mrope(
        device=device,
        rope_dim=QK_ROPE_HEAD_DIM,
        position_axes=position_axes,
        mrope_section=mrope_section,
        mrope_interleaved=True,
        dtype=torch.bfloat16,
        position_dtype=pos_tensor.dtype,
    )
    declare(
        session,
        (
            plan.request(
                name=f"{name}.mrope",
                prepare_call=lambda plan_state: PreparedCall(
                    run=lambda: plan_state.run(
                        example_q_rot,
                        example_k_rot,
                        pos_tensor,
                        inv_freq,
                        q_out=example_q_out,
                        k_out=example_k_out,
                    )
                ),
            ),
        ),
    )
    return plan


class PreparedGlm54MLA:
    """Head-sharded absorbed GLM-5.4 MLA for single-bank, IndexShare, and cycle-1 dual-bank execution.

    In single-bank mode (``dual_bank=False``, used by prelude layers 0..25,
    loop cycle 0 layers 26..53, coda layers 54..77, and MTP layer 78), the
    operator writes 656-byte FP8 latent plus BF16 interleaved 3D MRoPE records
    into ``state.cache`` at ``metadata.token_slots``. Full-indexer layers run
    ``PreparedGlm54Indexer`` to select physical top-k slots; shared layers reuse
    the preceding full-indexer layer's ``(prev_topk_indices, prev_selected_lengths)``.

    In dual-bank mode (``dual_bank=True``, used by loop cycle 1 layers 26..53),
    the operator writes cycle 1's latent records into ``state.loop.cache`` at
    ``metadata.swa_token_slots``, skips indexing, and runs single-softmax
    dual-bank ``PreparedSparseMLA`` over cycle 0's ``state.cache`` (indexed by
    cycle 0's top-k slots) concatenated with cycle 1's ``state.loop.cache``
    (indexed by causal SWA=128 slots). Physical loop layers share all projection,
    absorption, expansion, and normalization weights between cycle 0 and cycle 1
    by constructing cycle 1 through ``prepare_cycle1(...)``.

    Output projection returns this rank's partial ``[tokens, 6144]`` contribution
    before the decoder layer's tensor-parallel reduction.
    """

    def __init__(
        self,
        module,
        weights: dict[str, object],
        source: torch.Tensor,
        scratch: MLAScratch,
        state: MLAState,
        metadata: IndexMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        page_tokens: int = PAGE_RECORDS,
        max_cache_pages: int | None = None,
        dual_bank: bool = False,
        cache_only: bool = False,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        position_axes: int = 3,
        mrope_section: tuple[int, int, int] | None = None,
        rope_theta: float | None = None,
        inv_freq: torch.Tensor | None = None,
        dcp=None,
        layer_index: int | None = None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA mode must be 'decode' or 'prefill', got {mode!r}")
        if position_axes not in (1, 3):
            raise ValueError(f"GLM-5.4 MLA position_axes must be 1 or 3, got {position_axes!r}")
        if dual_bank and cache_only:
            raise ValueError("GLM-5.4 MLA cannot combine dual_bank=True with cache_only=True")

        dcp_size = 1 if dcp is None else int(getattr(dcp, "dcp_size", getattr(dcp, "degree", 1)))
        dcp_degree = dcp_size
        blocks_per_page = _validate_blocks_per_page(page_tokens, dcp_degree=dcp_size)
        rows = int(scratch.query.shape[0])
        heads = int(weights["kv_b_proj"].shape[0])
        scratch = scratch.for_heads(heads)
        device = source.device
        if heads not in SUPPORTED_LOCAL_HEADS:
            raise ValueError(
                f"GLM-5.4 MLA requires local head count in {SUPPORTED_LOCAL_HEADS}, got {heads!r}"
            )
        if (
            source.ndim != 2
            or source.shape != (rows, HIDDEN_SIZE)
            or source.dtype != torch.bfloat16
            or scratch.query.device != device
            or scratch.projected_input.shape != (rows, QKV_A_WIDTH)
            or scratch.query_residual.shape != (rows, Q_LORA_RANK)
            or scratch.latent.shape != (rows, KV_LORA_RANK)
            or scratch.k_pe.shape != (rows, QK_ROPE_HEAD_DIM)
            or scratch.absorbed_query.shape != (rows, heads, ABSORBED_HEAD_DIM)
            or scratch.attended.shape != (rows, heads, KV_LORA_RANK)
            or scratch.expanded.shape != (rows, heads, V_HEAD_DIM)
            or scratch.output.shape != (rows, HIDDEN_SIZE)
        ):
            raise ValueError(
                f"GLM-5.4 MLA requires BF16 [{rows}, {HIDDEN_SIZE}] source and matching scratch on {device}"
            )
        if (
            module.hidden_size,
            module.num_heads,
            module.q_lora_rank,
            module.kv_lora_rank,
            module.qk_nope_head_dim,
            module.qk_rope_head_dim,
            module.qk_head_dim,
            module.v_head_dim,
        ) != (
            HIDDEN_SIZE,
            NUM_HEADS,
            Q_LORA_RANK,
            KV_LORA_RANK,
            QK_NOPE_HEAD_DIM,
            QK_ROPE_HEAD_DIM,
            QK_HEAD_DIM,
            V_HEAD_DIM,
        ):
            raise ValueError("GLM-5.4 MLA module geometry does not match canonical GLM-5.4 dimensions")
        _validate_cache_tensor(state.cache, device, "GLM-5.4 main latent cache")
        extra_page_size = 0
        if dual_bank:
            if state.loop is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires state.loop to be allocated")
            extra_page_size = (
                int(state.loop.window_tokens) if state.loop.ring_capacity > 0 else PAGE_RECORDS
            )
            _validate_cache_tensor(
                state.loop.cache,
                device,
                "GLM-5.4 cycle-1 SWA latent cache",
                expected_page_size=extra_page_size,
            )
            if scratch.swa_selected_indices is None or scratch.swa_selected_lengths is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires scratch SWA selection buffers")

        config = getattr(module, "config", None)
        resolved_section = (
            tuple(mrope_section)
            if mrope_section is not None
            else (tuple(config.mrope_section) if config is not None else DEFAULT_MROPE_SECTION)
        )
        resolved_theta = (
            float(rope_theta)
            if rope_theta is not None
            else (float(config.rope_theta) if config is not None else DEFAULT_TEXT_ROPE_THETA)
        )

        self.module = module
        self.state = state
        self.cache = state.cache
        self.extra_cache: torch.Tensor | None = state.loop.cache if dual_bank else None
        self.scratch: MLAScratch | None = scratch
        self.metadata: IndexMetadata | None = metadata
        self.mode = mode
        self.rows = rows
        self.heads = heads
        self.device = device
        self.page_tokens = page_tokens
        self.blocks_per_page = blocks_per_page
        self.dcp = dcp
        self._dcp_recon_prefill = bool(
            mode == "prefill"
            and dcp is not None
            and getattr(dcp, "kv_reconstruct", None) is not None
            and getattr(dcp, "recon_buffer", None) is not None
        )
        self._dcp_dedup_prefill = bool(
            self._dcp_recon_prefill
            and getattr(dcp, "kv_gather", None) is not None
            and rows <= DCP_DEDUP_MAX_ROWS
        )
        self._recon_max_superpages: int = int(metadata.block_table.shape[1]) if self._dcp_recon_prefill else 0
        self.dcp_kv_recon: PreparedGlm54DCPKVReconstruct | None = None
        self.dcp_kv_gather: PreparedGlm54DCPKVGather | None = None
        self.layer_index = layer_index
        self.dcp_head_widths: tuple[int, ...] | None = None
        self.dcp_total_heads: int = heads
        self.dcp_slice_rows: int = rows
        self.dcp_q_gather: PreparedVariableHeadGather | None = None
        self.dcp_lse_combine: PreparedVariableLseReduceScatter | None = None
        self._dcp_q_buf: torch.Tensor | None = None
        self._dcp_partial_buf: torch.Tensor | None = None
        self._dcp_lse_buf: torch.Tensor | None = None
        self.dual_bank = bool(dual_bank)
        self.cache_only = bool(cache_only)
        self._extra_page_size = extra_page_size
        self.position_axes = position_axes
        self.mrope_section = resolved_section
        self.rope_theta = resolved_theta
        self._functional = False
        self._max_cache_pages = max_cache_pages
        self.dcp = dcp
        self.dcp_size = dcp_size

        q_a_norm = weights["q_a_layernorm.weight"]
        kv_a_norm = weights["kv_a_layernorm.weight"]
        if not isinstance(q_a_norm, torch.Tensor) or not isinstance(kv_a_norm, torch.Tensor):
            raise TypeError("q_a_layernorm.weight and kv_a_layernorm.weight must be tensors")
        record_numeric_tensor(q_a_norm)
        record_numeric_tensor(kv_a_norm)
        module.q_a_layernorm.weight = torch.nn.Parameter(q_a_norm, requires_grad=False)
        module.kv_a_layernorm.weight = torch.nn.Parameter(kv_a_norm, requires_grad=False)
        self.q_a_layernorm_weight = q_a_norm
        self.kv_a_layernorm_weight = kv_a_norm
        self.q_a_eps = float(module.q_a_layernorm.variance_epsilon)
        self.kv_a_eps = float(module.kv_a_layernorm.variance_epsilon)

        if inv_freq is None:
            self.inv_freq = persistent_copy(
                compute_inv_freq(QK_ROPE_HEAD_DIM, resolved_theta, device=device)
            )
        else:
            if (
                inv_freq.shape != (QK_ROPE_HEAD_DIM // 2,)
                or inv_freq.dtype != torch.float32
                or inv_freq.device != device
                or not inv_freq.is_contiguous()
            ):
                raise ValueError(
                    f"inv_freq must be contiguous float32 ({QK_ROPE_HEAD_DIM // 2},) on {device}"
                )
            self.inv_freq = inv_freq

        pos_tensor = metadata.mrope_positions if position_axes == 3 else metadata.positions
        self.mrope_plan = _declare_mrope_plan(
            session=session,
            name=name,
            device=device,
            position_axes=position_axes,
            mrope_section=resolved_section,
            pos_tensor=pos_tensor,
            inv_freq=self.inv_freq,
            example_q_rot=scratch.k_pe_input if cache_only else scratch.query[:, :, QK_NOPE_HEAD_DIM:],
            example_k_rot=None if cache_only else scratch.k_pe_input,
            example_q_out=scratch.k_pe if cache_only else scratch.absorbed_query[:, :, KV_LORA_RANK:],
            example_k_out=None if cache_only else scratch.k_pe,
        )

        self.projections: dict[str, object] = {}
        qkv_a_weight = weights["qkv_a_proj"]
        if _output_width(qkv_a_weight) != QKV_A_WIDTH:
            raise ValueError(f"GLM-5.4 qkv_a_proj requires output width {QKV_A_WIDTH}, got {_output_width(qkv_a_weight)}")
        self.projections["qkv_a_proj"] = prepare_projection(
            source,
            qkv_a_weight,
            scratch.projected_input,
            session=session,
            name=f"{name}.qkv_a_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(qkv_a_weight),
            staging=scratch.output,
        )

        writer_cache = state.loop.cache if dual_bank else state.cache
        writer_slots = metadata.swa_token_slots if dual_bank else metadata.token_slots
        self.writer = PreparedGlmNsaLatentCacheWriter(
            scratch.latent,
            scratch.k_pe,
            writer_cache,
            writer_slots,
            session=session,
            name=f"{name}.cache_write",
        )

        self.indexer: PreparedGlm54Indexer | None = None
        self._absorb_key_projection = None
        self._absorb_key_plan = None
        self._absorb_k_norm_weight: torch.Tensor | None = None
        self._absorb_k_norm_bias: torch.Tensor | None = None
        self._absorb_k_norm_eps: float = INDEX_K_NORM_EPS
        self._absorb_index_cache: torch.Tensor | None = None

        if cache_only:
            self.query_absorption = None
            self.value_expansion = None
            self.absorb_weights = None
            self.expand_weights = None
            self.attention = None
            self.swa_slot_builder = None
            if module.indexer is not None and not module.skip_topk:
                if state.index is None:
                    raise ValueError("cache_only GLM-5.4 full-indexer layer requires state.index")
                k_norm_weight = weights["indexer.k_norm.weight"]
                k_norm_bias = weights["indexer.k_norm.bias"]
                if not isinstance(k_norm_weight, torch.Tensor) or not isinstance(k_norm_bias, torch.Tensor):
                    raise TypeError("indexer.k_norm.weight and indexer.k_norm.bias must be tensors")
                record_numeric_tensor(k_norm_weight)
                record_numeric_tensor(k_norm_bias)
                key_buf = (
                    scratch.index.key
                    if scratch.index is not None
                    else torch.zeros((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
                )
                self._absorb_key_projection = prepare_projection(
                    source,
                    weights["indexer.wk"],
                    key_buf,
                    session=session,
                    name=f"{name}.indexer.wk",
                    workspace=workspace,
                    activation_mode="auto",
                )
                self._absorb_k_norm_weight = k_norm_weight
                self._absorb_k_norm_bias = k_norm_bias
                self._absorb_k_norm_eps = float(getattr(module.indexer.k_norm, "eps", INDEX_K_NORM_EPS))
                self._absorb_index_cache = state.index.cache
                section_arg = resolved_section if position_axes == 3 else None
                self._absorb_key_plan = glm_unpooled.plan_write_keys(
                    device,
                    head_dim=INDEX_HEAD_DIM,
                    rope_dim=INDEX_ROPE_DIM,
                    page_size=PAGE_RECORDS,
                    hadamard=True,
                    apply_mrope=True,
                    position_axes=position_axes,
                    mrope_section=section_arg,
                    power_of_two_scale=True,
                    norm_dtype=k_norm_weight.dtype,
                )
                eps_val = self._absorb_k_norm_eps
                inv_freq_ref = self.inv_freq
                declare(
                    session,
                    (
                        self._absorb_key_plan.request(
                            name=f"{name}.indexer.write_keys",
                            prepare_call=lambda plan_state: PreparedCall(
                                run=lambda: plan_state.write_keys(
                                    key_buf,
                                    k_norm_weight,
                                    k_norm_bias,
                                    state.index.cache,
                                    metadata.token_slots,
                                    position_ids=pos_tensor,
                                    inv_freq=inv_freq_ref,
                                    eps=eps_val,
                                )
                            ),
                        ),
                    ),
                )
            return

        q_b_weight = weights["q_b_proj"]
        o_weight = weights["o_proj"]
        if _output_width(q_b_weight) != heads * QK_HEAD_DIM:
            raise ValueError(
                f"GLM-5.4 q_b_proj requires output width {heads * QK_HEAD_DIM}, got {_output_width(q_b_weight)}"
            )
        if _output_width(o_weight) != HIDDEN_SIZE:
            raise ValueError(f"GLM-5.4 o_proj requires output width {HIDDEN_SIZE}, got {_output_width(o_weight)}")
        self.projections["q_b_proj"] = prepare_projection(
            scratch.query_residual,
            q_b_weight,
            scratch.query.view(rows, heads * QK_HEAD_DIM),
            session=session,
            name=f"{name}.q_b_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(q_b_weight),
        )
        self.projections["o_proj"] = prepare_projection(
            scratch.expanded.view(rows, heads * V_HEAD_DIM),
            o_weight,
            scratch.output,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(o_weight),
        )

        kv_b = weights["kv_b_proj"]
        if not isinstance(kv_b, torch.Tensor) or kv_b.dtype != torch.bfloat16 or kv_b.device != device:
            raise ValueError("GLM-5.4 absorbed kv_b_proj must be a BF16 tensor on the MLA device")
        kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM
        if kv_b.shape == (heads * kv_head_width, KV_LORA_RANK):
            kv_b = kv_b.view(heads, kv_head_width, KV_LORA_RANK)
        elif kv_b.shape != (heads, kv_head_width, KV_LORA_RANK):
            raise ValueError(
                f"GLM-5.4 kv_b_proj must have shape ({heads}, {kv_head_width}, {KV_LORA_RANK}), "
                f"got {tuple(kv_b.shape)}"
            )
        self.absorb_weights = kv_b[:, :QK_NOPE_HEAD_DIM, :]
        self.expand_weights = kv_b[:, QK_NOPE_HEAD_DIM:, :]
        self.query_absorption = BatchedUnquantizedProjection(
            scratch.query.reshape(-1)[: heads * rows * QK_NOPE_HEAD_DIM].view(heads, rows, QK_NOPE_HEAD_DIM),
            self.absorb_weights,
            scratch.absorbed_query[:, :, :KV_LORA_RANK].transpose(0, 1),
            major="n",
            session=session,
            name=f"{name}.absorb_query",
        )
        self.value_expansion = BatchedUnquantizedProjection(
            scratch.attended.transpose(0, 1),
            self.expand_weights,
            scratch.expanded.transpose(0, 1),
            major="k",
            session=session,
            name=f"{name}.expand_value",
        )

        if not dual_bank and module.indexer is not None and not module.skip_topk:
            if state.index is None:
                raise ValueError("GLM-5.4 full-indexer MLA layer requires state.index")
            if scratch.index is None:
                raise ValueError("GLM-5.4 full-indexer MLA layer requires scratch.index")
            self.indexer = PreparedGlm54Indexer(
                module.indexer,
                weights,
                source,
                scratch.query_residual,
                scratch.index,
                state.index,
                metadata,
                mode=mode,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                page_tokens=page_tokens,
                position_axes=position_axes,
                mrope_section=resolved_section,
                rope_theta=resolved_theta,
                inv_freq=self.inv_freq,
                dcp=dcp,
            )

        if device.type == "cuda" and session is not None:
            register_finalizer(
                session,
                lambda d=device, qe=self.q_a_eps, ke=self.kv_a_eps: warmup_glm54_norms(
                    d, hidden_size=HIDDEN_SIZE, q_eps=qe, kv_eps=ke
                ),
            )
        if dcp is not None and hasattr(dcp, 'shards') and self._dcp_recon_prefill:
            resolved_layer = getattr(module, "layer_idx", None) if layer_index is None else layer_index
            if resolved_layer is None:
                raise ValueError("DCP-enabled GLM-5.4 MLA requires layer_index")
            self.layer_index = int(resolved_layer)
            self.dcp_kv_recon = PreparedGlm54DCPKVReconstruct(
                max_superpages=self._recon_max_superpages,
                world_size=dcp.shards.world,
                dcp=dcp,
                session=session,
                name=f"{name}.dcp_kv_recon",
                device=device,
            )
            if self._dcp_dedup_prefill:
                self.dcp_kv_gather = PreparedGlm54DCPKVGather(
                    rows=rows,
                    topk=INDEX_TOPK,
                    max_superpages=self._recon_max_superpages,
                    world_size=dcp.shards.world,
                    dcp=dcp,
                    session=session,
                    device=device,
                )
        elif dcp is not None and hasattr(dcp, 'shards'):
            resolved_layer = getattr(module, "layer_idx", None) if layer_index is None else layer_index
            if resolved_layer is None:
                raise ValueError("DCP-enabled GLM-5.4 MLA requires layer_index")
            self.layer_index = int(resolved_layer)
            self.dcp_head_widths = subgroup_head_widths(
                dcp.tp_world, self.layer_index, dcp.global_rank, dcp.degree
            )
            if self.dcp_head_widths[dcp.shards.rank] != self.heads:
                raise ValueError(
                    f"GLM-5.4 DCP subgroup head width {self.dcp_head_widths[dcp.shards.rank]} "
                    f"disagrees with loaded kv_b_proj heads {self.heads} at layer {self.layer_index}"
                )
            self.dcp_total_heads = sum(self.dcp_head_widths)
            self.dcp_slice_rows = min(rows, DCP_SLICE_ROWS)
            max_h = max(self.dcp_head_widths)
            lse_w = variable_pack_width(self.dcp_head_widths, KV_LORA_RANK)
            self._dcp_q_buf = dcp.shared_declaration_tensor(
                "mla.dcp_q",
                (self.dcp_slice_rows, self.dcp_total_heads, ABSORBED_HEAD_DIM),
                torch.bfloat16,
                device,
                max_shape=(DCP_SLICE_ROWS, self.dcp_total_heads, ABSORBED_HEAD_DIM),
            )
            self._dcp_partial_buf = dcp.shared_declaration_tensor(
                "mla.dcp_partial",
                (self.dcp_slice_rows, self.dcp_total_heads, KV_LORA_RANK),
                torch.bfloat16,
                device,
                max_shape=(DCP_SLICE_ROWS, self.dcp_total_heads, KV_LORA_RANK),
            )
            self._dcp_lse_buf = dcp.shared_declaration_tensor(
                "mla.dcp_lse",
                (self.dcp_slice_rows, self.dcp_total_heads),
                torch.float32,
                device,
                max_shape=(DCP_SLICE_ROWS, self.dcp_total_heads),
            )
            q_send_buf = (
                None
                if self.heads == max_h
                else dcp.shared_declaration_tensor(
                    "mla.dcp_q_send",
                    (self.dcp_slice_rows, max_h, ABSORBED_HEAD_DIM),
                    torch.bfloat16,
                    device,
                    max_shape=(DCP_SLICE_ROWS, max_h, ABSORBED_HEAD_DIM),
                )
            )
            q_rec_buf = dcp.shared_declaration_tensor(
                "mla.dcp_q_rec",
                (3, self.dcp_slice_rows, max_h, ABSORBED_HEAD_DIM),
                torch.bfloat16,
                device,
                max_shape=(3, DCP_SLICE_ROWS, max_h, ABSORBED_HEAD_DIM),
            )
            lse_send_buf = dcp.shared_declaration_tensor(
                "mla.dcp_lse_send",
                (self.dcp_slice_rows, lse_w),
                torch.bfloat16,
                device,
                max_shape=(DCP_SLICE_ROWS, lse_w),
            )
            lse_rec_buf = dcp.shared_declaration_tensor(
                "mla.dcp_lse_rec",
                (3, self.dcp_slice_rows, lse_w),
                torch.bfloat16,
                device,
                max_shape=(3, DCP_SLICE_ROWS, lse_w),
            )
            self.dcp_q_gather = PreparedVariableHeadGather(
                scratch.absorbed_query[: self.dcp_slice_rows],
                self._dcp_q_buf,
                head_widths=self.dcp_head_widths,
                my_rank=dcp.shards.rank,
                runtime=dcp.head_allgather,
                session=session,
                coordinator=dcp.coordinator,
                name=f"{name}.dcp_q",
                staging=(q_send_buf, q_rec_buf),
            )
            self.dcp_lse_combine = PreparedVariableLseReduceScatter(
                self._dcp_partial_buf,
                self._dcp_lse_buf,
                scratch.attended[: self.dcp_slice_rows],
                head_widths=self.dcp_head_widths,
                my_rank=dcp.shards.rank,
                runtime=dcp.head_allgather,
                session=session,
                coordinator=dcp.coordinator,
                name=f"{name}.dcp_lse",
                staging=(lse_send_buf, lse_rec_buf),
                has_key_counts=True,
                has_swa_counts=dual_bank,
            )

        self.attention, self.swa_slot_builder = self._init_attention(
            scratch=scratch,
            state=state,
            metadata=metadata,
            session=session,
            name=name,
            workspace=workspace,
            dual_bank=dual_bank,
            swa_slot_builder=swa_slot_builder,
            max_cache_pages=max_cache_pages,
        )

    def _init_attention(
        self,
        *,
        scratch: MLAScratch,
        state: MLAState,
        metadata: IndexMetadata,
        session,
        name: str,
        workspace,
        dual_bank: bool,
        swa_slot_builder: PreparedSwaSlotBuilder | None,
        max_cache_pages: int | None,
    ) -> tuple[PreparedSparseMLA, PreparedSwaSlotBuilder | None]:
        tp6_dcp = self.dcp is not None and hasattr(self.dcp, "shards")
        dcp_decode = self.dcp is not None and not tp6_dcp and self.mode == "decode"
        dcp_prefill = self.dcp is not None and not tp6_dcp and self.mode == "prefill"
        if dcp_prefill:
            max_kv_rows = max(
                int(state.cache.shape[0]),
                int(self.dcp.max_superpages) * self.dcp_size,
            ) * PAGE_RECORDS
        else:
            max_kv_rows = max(state.cache.shape[0], self.blocks_per_page * (max_cache_pages or 0)) * PAGE_RECORDS
        sparse_mode = "decode" if self.mode == "decode" else "extend"
        use_dcp_exchange = tp6_dcp and not self._dcp_recon_prefill
        if dcp_decode:
            attn_heads = NUM_HEADS
            attn_rows = self.rows
            q_in = scratch.dcp_q_all
            out_in = scratch.dcp_attended_all
            lse_in = scratch.dcp_lse_all
            assert q_in is not None and out_in is not None
            self.dcp.head_exchange.declare_rows(
                self.rows,
                session=session,
                coordinator=self.dcp.coordinator,
                examples=self.dcp.examples,
                natural_log=False,
            )
            sel_in = scratch.selected_indices
            vis_in = scratch.visible
            sel_len_in = scratch.selected_lengths
            lse_kwargs = {}
            attn_cache = state.cache
        else:
            attn_heads = self.dcp_total_heads if use_dcp_exchange else self.heads
            attn_rows = self.dcp_slice_rows if use_dcp_exchange else self.rows
            q_in = self._dcp_q_buf if use_dcp_exchange else scratch.absorbed_query
            out_in = self._dcp_partial_buf if use_dcp_exchange else scratch.attended
            lse_in = self._dcp_lse_buf if use_dcp_exchange else None
            sel_in = scratch.selected_indices[:attn_rows] if use_dcp_exchange else scratch.selected_indices
            vis_in = scratch.visible[:attn_rows] if use_dcp_exchange else scratch.visible
            sel_len_in = scratch.selected_lengths[:attn_rows] if use_dcp_exchange else scratch.selected_lengths
            lse_kwargs = dict(lse_scale="natural") if use_dcp_exchange else {}
            if getattr(self, "_dcp_recon_prefill", False):
                assert self.dcp is not None
                attn_cache = self.dcp.latent_recon_view(self._recon_max_superpages)
                max_kv_rows = self._recon_max_superpages * self.dcp.shards.world * PAGE_RECORDS
            else:
                attn_cache = state.cache
        if not dual_bank:
            caps = sparse_mla.Caps(
                device=self.device,
                num_q_heads=attn_heads,
                max_q_rows=attn_rows,
                max_width=INDEX_TOPK,
                softmax_scale=self.module.scaling,
                max_batch=attn_rows,
                max_kv_rows=max_kv_rows,
                kv_dtype=torch.uint8,
                head_dim=ABSORBED_HEAD_DIM,
                v_head_dim=KV_LORA_RANK,
                page_size=PAGE_RECORDS,
                model_type=sparse_mla.ModelType.GLM_NSA,
                cache_record_bytes=LATENT_RECORD_BYTES,
                has_extra_cache=False,
                return_lse=(dcp_decode or use_dcp_exchange),
                mode=sparse_mode,
                **lse_kwargs,
            )
            attention = PreparedSparseMLA(
                q_in,
                attn_cache,
                sel_in,
                vis_in,
                sel_len_in,
                out_in,
                caps=caps,
                session=session,
                name=f"{name}.attention",
                workspace=workspace,
                lse=lse_in,
            )
            return attention, None

        assert state.loop is not None
        assert scratch.swa_selected_indices is not None and scratch.swa_selected_lengths is not None
        window_tokens = int(state.loop.window_tokens)
        extra_page_size = self._extra_page_size
        max_extra_width = window_tokens // self.dcp_size if (dcp_decode and not tp6_dcp) else window_tokens
        swa_sel_in = scratch.swa_selected_indices[:attn_rows] if use_dcp_exchange else scratch.swa_selected_indices
        swa_len_in = scratch.swa_selected_lengths[:attn_rows] if use_dcp_exchange else scratch.swa_selected_lengths
        caps = sparse_mla.Caps(
            device=self.device,
            num_q_heads=attn_heads,
            max_q_rows=attn_rows,
            max_width=INDEX_TOPK,
            softmax_scale=self.module.scaling,
            max_batch=attn_rows,
            max_kv_rows=max_kv_rows,
            kv_dtype=torch.uint8,
            head_dim=ABSORBED_HEAD_DIM,
            v_head_dim=KV_LORA_RANK,
            page_size=PAGE_RECORDS,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=LATENT_RECORD_BYTES,
            has_extra_cache=True,
            max_extra_width=max_extra_width,
            extra_page_size=extra_page_size,
            return_lse=(dcp_decode or use_dcp_exchange),
            mode=sparse_mode,
            **lse_kwargs,
        )
        attention = PreparedSparseMLA(
            q_in,
            attn_cache,
            sel_in,
            vis_in,
            sel_len_in,
            out_in,
            caps=caps,
            session=session,
            name=f"{name}.attention",
            workspace=workspace,
            lse=lse_in,
            extra_cache=state.loop.cache,
            extra_selected=swa_sel_in,
            extra_selected_lengths=swa_len_in,
        )
        builder = (
            None
            if dcp_decode
            else (
                swa_slot_builder
                if swa_slot_builder is not None
                else PreparedSwaSlotBuilder(
                    page_size=extra_page_size if state.loop.ring_capacity > 0 else self.page_tokens,
                    window_size=window_tokens,
                    max_window=int(scratch.swa_selected_indices.shape[1]),
                    ring_capacity=int(state.loop.ring_capacity),
                    device=self.device,
                    positions_dtype=metadata.positions.dtype,
                    requests_dtype=metadata.requests.dtype,
                    extra_selected_indices=scratch.swa_selected_indices,
                    extra_selected_lengths=scratch.swa_selected_lengths,
                )
            )
        )
        return attention, builder

    def prepare_cycle1(
        self,
        *,
        session,
        name: str,
        workspace,
        scratch: MLAScratch | None = None,
        metadata: IndexMetadata | None = None,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        max_cache_pages: int | None = None,
    ) -> PreparedGlm54MLA:
        """Build a dual-bank cycle-1 view sharing all projection, BMM, norm, and MRoPE state.

        Only the cycle-1 SWA cache writer, dual-bank ``PreparedSparseMLA`` plan,
        and optional ``PreparedSwaSlotBuilder`` are declared; physical layer
        weights and linear plans are reused without duplication.
        """
        if self.dual_bank:
            raise RuntimeError("prepare_cycle1 requires a single-bank cycle-0 PreparedGlm54MLA")
        if self.cache_only:
            raise RuntimeError("prepare_cycle1 is not supported for cache_only PreparedGlm54MLA")
        if self._functional:
            raise RuntimeError("prepare_cycle1 must be called before functional()")
        if self.state.loop is None:
            raise ValueError("prepare_cycle1 requires state.loop to be allocated on this layer")

        cycle1_scratch = self.scratch if scratch is None else scratch
        cycle1_metadata = self.metadata if metadata is None else metadata
        if cycle1_scratch is None or cycle1_metadata is None:
            raise ValueError("prepare_cycle1 requires active scratch and metadata")
        cycle1_scratch = cycle1_scratch.for_heads(self.heads)
        if cycle1_scratch.swa_selected_indices is None or cycle1_scratch.swa_selected_lengths is None:
            raise ValueError("prepare_cycle1 requires scratch SWA selection buffers")
        if int(cycle1_scratch.query.shape[0]) != self.rows or int(cycle1_scratch.query.shape[1]) != self.heads:
            raise ValueError("prepare_cycle1 scratch rows and heads must match cycle 0")

        extra_page_size = (
            int(self.state.loop.window_tokens) if self.state.loop.ring_capacity > 0 else PAGE_RECORDS
        )
        _validate_cache_tensor(
            self.state.loop.cache,
            self.device,
            "GLM-5.4 cycle-1 SWA latent cache",
            expected_page_size=extra_page_size,
        )

        view = object.__new__(PreparedGlm54MLA)
        view.module = self.module
        view.state = self.state
        view.cache = self.state.cache
        view.extra_cache = self.state.loop.cache
        view.scratch = cycle1_scratch
        view.metadata = cycle1_metadata
        view.mode = self.mode
        view.rows = self.rows
        view.heads = self.heads
        view.device = self.device
        view.page_tokens = self.page_tokens
        view.blocks_per_page = self.blocks_per_page
        view.dcp = self.dcp
        view._dcp_recon_prefill = self._dcp_recon_prefill
        view._dcp_dedup_prefill = self._dcp_dedup_prefill
        view._recon_max_superpages = self._recon_max_superpages
        view.dcp_kv_recon = self.dcp_kv_recon
        view.dcp_kv_gather = self.dcp_kv_gather
        view.layer_index = self.layer_index
        view.dcp_head_widths = self.dcp_head_widths
        view.dcp_total_heads = self.dcp_total_heads
        view.dcp_slice_rows = self.dcp_slice_rows
        view.dcp_q_gather = self.dcp_q_gather
        view.dcp_lse_combine = self.dcp_lse_combine
        view._dcp_q_buf = self._dcp_q_buf
        view._dcp_partial_buf = self._dcp_partial_buf
        view._dcp_lse_buf = self._dcp_lse_buf
        view.dual_bank = True
        view.cache_only = False
        view._extra_page_size = extra_page_size
        view.position_axes = self.position_axes
        view.mrope_section = self.mrope_section
        view.rope_theta = self.rope_theta
        view._functional = False
        view._max_cache_pages = self._max_cache_pages if max_cache_pages is None else max_cache_pages
        view.dcp = self.dcp
        view.dcp_size = self.dcp_size

        view.q_a_layernorm_weight = self.q_a_layernorm_weight
        view.kv_a_layernorm_weight = self.kv_a_layernorm_weight
        view.q_a_eps = self.q_a_eps
        view.kv_a_eps = self.kv_a_eps
        view.inv_freq = self.inv_freq
        view.mrope_plan = self.mrope_plan
        view.projections = self.projections
        view.absorb_weights = self.absorb_weights
        view.expand_weights = self.expand_weights
        view.query_absorption = self.query_absorption
        view.value_expansion = self.value_expansion
        view.indexer = None
        view._absorb_key_projection = None
        view._absorb_key_plan = None
        view._absorb_k_norm_weight = None
        view._absorb_k_norm_bias = None
        view._absorb_k_norm_eps = INDEX_K_NORM_EPS
        view._absorb_index_cache = None

        view.writer = PreparedGlmNsaLatentCacheWriter(
            cycle1_scratch.latent,
            cycle1_scratch.k_pe,
            self.state.loop.cache,
            cycle1_metadata.swa_token_slots,
            session=session,
            name=f"{name}.cache_write",
        )
        if view.dcp_lse_combine is not None and getattr(view.dcp_lse_combine, "_use_fused", False):
            if session is not None:
                register_finalizer(
                    session,
                    lambda c=view.dcp_lse_combine: c.warmup_fused_variant(
                        has_key_counts=True, has_swa_counts=True
                    ),
                )
            else:
                view.dcp_lse_combine.warmup_fused_variant(has_key_counts=True, has_swa_counts=True)
        view.attention, view.swa_slot_builder = view._init_attention(
            scratch=cycle1_scratch,
            state=self.state,
            metadata=cycle1_metadata,
            session=session,
            name=name,
            workspace=workspace,
            dual_bank=True,
            swa_slot_builder=swa_slot_builder,
            max_cache_pages=view._max_cache_pages,
        )
        return view

    def _position_ids(self, metadata: IndexMetadata) -> torch.Tensor:
        return metadata.mrope_positions if self.position_axes == 3 else metadata.positions

    def rebind_cache(self, cache: torch.Tensor) -> None:
        """Bind replacement main-bank latent storage before CUDA graph capture."""
        _validate_cache_tensor(cache, self.device, "replacement main latent cache")
        self.cache = cache
        if not self.dual_bank:
            self.writer.rebind_cache(cache)
        if self.attention is not None and not self._dcp_recon_prefill:
            self.attention.rebind_cache(cache)

    def rebind_extra_cache(self, extra_cache: torch.Tensor) -> None:
        """Bind replacement cycle-1 SWA latent storage before CUDA graph capture."""
        if not self.dual_bank:
            raise ValueError("rebind_extra_cache requires dual-bank GLM-5.4 MLA")
        _validate_cache_tensor(
            extra_cache,
            self.device,
            "replacement cycle-1 SWA latent cache",
            expected_page_size=self._extra_page_size,
        )
        self.extra_cache = extra_cache
        self.writer.rebind_cache(extra_cache)
        if self.attention is not None:
            self.attention.rebind_extra_cache(extra_cache)

    def rebind_pages(self) -> None:
        """Rebind cache writers, indexer, and sparse attention to ``self.state`` after pool resize."""
        self.rebind_cache(self.state.cache)
        if self.dual_bank:
            if self.state.loop is None:
                raise ValueError("dual-bank GLM-5.4 MLA state is missing loop SWA storage")
            self.rebind_extra_cache(self.state.loop.cache)
        if self.indexer is not None:
            self.indexer.rebind_pages()
        if self._absorb_key_plan is not None and self.state.index is not None:
            self._absorb_index_cache = self.state.index.cache

    def functional(self, *, session) -> PreparedGlm54MLA:
        """Release declaration scratch so forward invocations allocate intermediates locally."""
        if self._functional:
            return self
        for projection in self.projections.values():
            projection.functional(session=session)
        if self.query_absorption is not None:
            self.query_absorption.functional(session=session)
        if self.value_expansion is not None:
            self.value_expansion.functional(session=session)
        self.writer.functional(session=session)
        if self.indexer is not None:
            self.indexer.functional(session=session)
        if self._absorb_key_projection is not None:
            self._absorb_key_projection.functional(session=session)
        if self.attention is not None:
            self.attention.functional(session=session)
        if self.dcp_q_gather is not None:
            self.dcp_q_gather.functional(session=session)
        if self.dcp_lse_combine is not None:
            self.dcp_lse_combine.functional(session=session)
        if self.swa_slot_builder is not None:
            self.swa_slot_builder.functional()
        self.scratch = None
        self.metadata = None
        self._dcp_q_buf = None
        self._dcp_partial_buf = None
        self._dcp_lse_buf = None
        self._functional = True
        return self

    def absorb(self, source: torch.Tensor, metadata: IndexMetadata) -> None:
        """Write latent KV records (with MRoPE) and optional unpooled index keys without attention."""
        rows = int(source.shape[0])
        pos_ids = self._position_ids(metadata)
        slots = metadata.swa_token_slots if self.dual_bank else metadata.token_slots

        if self._functional:
            projected = self.projections["qkv_a_proj"](source)
            latent = glm54_rms_norm(
                projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
                self.kv_a_layernorm_weight,
                self.kv_a_eps,
            )
            k_pe = glm54_mrope_k(
                projected[:, Q_LORA_RANK + KV_LORA_RANK :],
                pos_ids,
                self.inv_freq,
                mrope_section=self.mrope_section,
                position_axes=self.position_axes,
            )
            self.writer(latent, k_pe, slots)
            if self.indexer is not None:
                self.indexer.write_keys(source, metadata)
            elif self._absorb_key_projection is not None and self._absorb_key_plan is not None:
                k_proj = self._absorb_key_projection(source)
                glm_unpooled.write_unpooled_keys(
                    k_proj,
                    self._absorb_k_norm_weight,
                    self._absorb_k_norm_bias,
                    self._absorb_index_cache,
                    metadata.token_slots,
                    position_ids=pos_ids,
                    inv_freq=self.inv_freq,
                    eps=self._absorb_k_norm_eps,
                    plan=self._absorb_key_plan,
                )
            return

        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54MLA requires active MLAScratch")
        projected = self.projections["qkv_a_proj"](source)
        if projected is not s.projected_input:
            s.projected_input.copy_(projected)
        rms_norm(
            s.latent_input,
            self.kv_a_layernorm_weight,
            s.latent,
            self.kv_a_eps,
            round_before_weight=True,
        )
        s.k_pe.zero_()
        run_mrope(
            self.mrope_plan,
            s.k_pe_input,
            None,
            pos_ids,
            self.inv_freq,
            q_out=s.k_pe,
        )
        self.writer(s.latent, s.k_pe, slots)
        if self.indexer is not None:
            self.indexer.write_keys(source, metadata)
        elif self._absorb_key_projection is not None and self._absorb_key_plan is not None:
            k_proj = self._absorb_key_projection(source)
            glm_unpooled.write_unpooled_keys(
                k_proj,
                self._absorb_k_norm_weight,
                self._absorb_k_norm_bias,
                self._absorb_index_cache,
                metadata.token_slots,
                position_ids=pos_ids,
                inv_freq=self.inv_freq,
                eps=self._absorb_k_norm_eps,
                plan=self._absorb_key_plan,
            )

    def __call__(
        self,
        source: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        prev_end_sp: torch.Tensor | None = None,
        end_sp_override: torch.Tensor | None = None,
        skip_kv_recon: bool = False,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        return_global_topk: bool = False,
        prev_dedup: DCPDedupBundle | None = None,
        extra_deps: tuple[torch.Tensor, ...] = (),
        return_dedup: bool = False,
        dcp_visible: torch.Tensor | None = None,
        indexer_page_table: torch.Tensor | None = None,
        eff_swa_lengths: torch.Tensor | None = None,
        zero_sp: torch.Tensor | None = None,
        dcp_tail_pad: DCPTailPad | None = None,
    ):
        return self.forward(
            source,
            metadata,
            prev_topk_indices=prev_topk_indices,
            prev_selected_lengths=prev_selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
            reuse_topk=reuse_topk,
            extra_cache=extra_cache,
            extra_slots=extra_slots,
            prev_end_sp=prev_end_sp,
            end_sp_override=end_sp_override,
            skip_kv_recon=skip_kv_recon,
            linear_latent_cache=linear_latent_cache,
            linear_index_cache=linear_index_cache,
            return_global_topk=return_global_topk,
            prev_dedup=prev_dedup,
            extra_deps=extra_deps,
            return_dedup=return_dedup,
            dcp_visible=dcp_visible,
            indexer_page_table=indexer_page_table,
            eff_swa_lengths=eff_swa_lengths,
            zero_sp=zero_sp,
            dcp_tail_pad=dcp_tail_pad,
        )

    def forward(
        self,
        source: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        prev_end_sp: torch.Tensor | None = None,
        end_sp_override: torch.Tensor | None = None,
        skip_kv_recon: bool = False,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        return_global_topk: bool = False,
        prev_dedup: DCPDedupBundle | None = None,
        extra_deps: tuple[torch.Tensor, ...] = (),
        return_dedup: bool = False,
        dcp_visible: torch.Tensor | None = None,
        indexer_page_table: torch.Tensor | None = None,
        eff_swa_lengths: torch.Tensor | None = None,
        zero_sp: torch.Tensor | None = None,
        dcp_tail_pad: DCPTailPad | None = None,
    ):
        if self.cache_only:
            raise RuntimeError("cache_only PreparedGlm54MLA only supports absorb()")
        if not self._functional and self.dcp is not None and not hasattr(self.dcp, "shards"):
            raise RuntimeError(
                "DCP PreparedGlm54MLA requires functional() execution; bound forward() is unsupported"
            )
        if not self._functional and (linear_latent_cache is not None or linear_index_cache is not None):
            raise ValueError(
                "linear_latent_cache and linear_index_cache overrides require functional() execution"
            )
        if self.dcp is not None and not hasattr(self.dcp, "shards") and self.mode == "prefill":
            if linear_latent_cache is None or (
                self.indexer is not None and linear_index_cache is None
            ):
                raise ValueError(
                    "DCP prefill PreparedGlm54MLA requires reconstructed linear_latent_cache "
                    "(and linear_index_cache when indexed)"
                )
        if not self.dual_bank and (extra_cache is not None or extra_slots is not None):
            raise ValueError("extra_cache and extra_slots require dual-bank GLM-5.4 MLA")
        if (swa_selected_indices is None) != (swa_selected_lengths is None):
            raise ValueError("swa_selected_indices and swa_selected_lengths must both be provided or both be None")
        if reuse_topk is not None:
            if prev_topk_indices is not None or prev_selected_lengths is not None:
                raise ValueError("pass either reuse_topk or prev_topk_indices/prev_selected_lengths, not both")
            prev_topk_indices, prev_selected_lengths = reuse_topk
        if (prev_topk_indices is None) != (prev_selected_lengths is None):
            raise ValueError("prev_topk_indices and prev_selected_lengths must both be provided or both be None")

        rows = int(source.shape[0])
        device = source.device
        pos_ids = self._position_ids(metadata)

        if self._functional:
            projected = self.projections["qkv_a_proj"](source)
            query_residual, latent = glm54_fused_qkv_rms_norm(
                projected,
                self.q_a_layernorm_weight,
                self.kv_a_layernorm_weight,
                self.q_a_eps,
                self.kv_a_eps,
            )
            query = self.projections["q_b_proj"](query_residual).view(rows, self.heads, QK_HEAD_DIM)
            # Direct-write absorbed_query: BMM populates [:, :, :512], fused PDL MRoPE populates [:, :, 512:576] + k_pe.
            # Contiguous [heads, rows, 192] input avoids cuBLAS 13.2 strided-BMM segment-end overread on SM120.
            absorbed_query = torch.empty((rows, self.heads, ABSORBED_HEAD_DIM), dtype=torch.bfloat16, device=device)
            self.query_absorption(
                query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous(),
                output=absorbed_query[:, :, :KV_LORA_RANK].transpose(0, 1),
            )
            k_pe = torch.empty((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device)
            glm54_mrope_qk(
                query[:, :, QK_NOPE_HEAD_DIM:],
                projected[:, Q_LORA_RANK + KV_LORA_RANK :],
                pos_ids,
                self.inv_freq,
                absorbed_query,
                k_pe,
                q_col_offset=KV_LORA_RANK,
                mrope_section=self.mrope_section,
                position_axes=self.position_axes,
            )

            resolved_extra_cache = self.extra_cache if extra_cache is None else extra_cache
            if self.dual_bank:
                slots = metadata.swa_token_slots if extra_slots is None else extra_slots
                self.writer(latent, k_pe, slots, cache=resolved_extra_cache)
            else:
                self.writer(latent, k_pe, metadata.token_slots)
                if linear_latent_cache is not None:
                    linear_slots = torch.where(metadata.positions >= 0, metadata.positions, -1)
                    self.writer(latent, k_pe, linear_slots, cache=linear_latent_cache)

            dcp_decode = self.dcp is not None and not hasattr(self.dcp, "shards") and self.mode == "decode"
            if dcp_decode:
                from .dcp import build_dcp_swa_indices, compute_dcp_local_visible

                visible = compute_dcp_local_visible(
                    metadata.positions,
                    dcp_rank=self.dcp.rank_tensor,
                    dcp_size=self.dcp_size,
                )
                if self.dual_bank:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    return_topk_indices, return_selected_lengths = topk_indices, selected_lengths
                    if swa_selected_indices is None:
                        assert self.state.loop is not None
                        swa_indices, swa_lengths = build_dcp_swa_indices(
                            metadata.positions,
                            metadata.requests,
                            metadata.state_slots,
                            dcp_rank=self.dcp.rank_tensor,
                            dcp_size=self.dcp_size,
                            window_size=int(self.state.loop.window_tokens),
                            ring_capacity=int(self.state.loop.ring_capacity),
                        )
                    else:
                        swa_indices, swa_lengths = swa_selected_indices, swa_selected_lengths
                elif reuse_topk is not None:
                    from .dcp import dcp_filter_global_topk_op

                    global_topk, global_lengths = reuse_topk
                    out_phys = torch.empty(
                        (rows, int(global_topk.shape[1])), dtype=torch.int32, device=device
                    )
                    out_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
                    dcp_filter_global_topk_op(
                        global_topk,
                        metadata.positions,
                        metadata.requests,
                        metadata.block_table,
                        self.dcp.rank_tensor,
                        out_phys,
                        out_lengths,
                        self.dcp_size,
                    )
                    topk_indices, selected_lengths = out_phys, out_lengths
                    return_topk_indices, return_selected_lengths = global_topk, global_lengths
                    swa_indices = swa_lengths = None
                elif self.indexer is not None:
                    local_ids, local_scores = self.indexer.score_local_dcp(
                        source, query_residual, metadata, dcp_visible=visible
                    )
                    if return_global_topk:
                        (
                            topk_indices,
                            selected_lengths,
                            return_topk_indices,
                            return_selected_lengths,
                        ) = self.indexer.merge_dcp(
                            local_ids, local_scores, metadata, return_global=True
                        )
                    else:
                        topk_indices, selected_lengths = self.indexer.merge_dcp(
                            local_ids, local_scores, metadata
                        )
                        return_topk_indices, return_selected_lengths = topk_indices, selected_lengths
                    swa_indices = swa_lengths = None
                else:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError(
                            "shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)"
                        )
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    return_topk_indices, return_selected_lengths = topk_indices, selected_lengths
                    swa_indices = swa_lengths = None

                assert self.attention is not None and self.value_expansion is not None
                q_all = self.dcp.head_exchange.q_ag(
                    absorbed_query, dependencies=(topk_indices, selected_lengths)
                )
                p_out, p_lse = self.attention(
                    q_all,
                    topk_indices,
                    visible,
                    selected_lengths,
                    cache=self.cache,
                    extra_cache=resolved_extra_cache if self.dual_bank else None,
                    extra_selected=swa_indices if self.dual_bank else None,
                    extra_selected_lengths=swa_lengths if self.dual_bank else None,
                )
                attended = self.dcp.head_exchange.lse_reduce_scatter(
                    p_out, p_lse, natural_log=False
                )
                expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
                topk_indices, selected_lengths = return_topk_indices, return_selected_lengths
            else:
                tp6_dcp = self.dcp is not None and hasattr(self.dcp, "shards")
                if self.dual_bank:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    if swa_selected_indices is None:
                        assert self.swa_slot_builder is not None
                        swa_indices, swa_lengths = self.swa_slot_builder(
                            metadata.positions,
                            metadata.requests,
                            metadata.swa_block_table,
                        )
                    else:
                        swa_indices, swa_lengths = swa_selected_indices, swa_selected_lengths
                elif self.indexer is not None and reuse_topk is None:
                    topk_indices, selected_lengths = self.indexer(
                        source,
                        query_residual,
                        metadata,
                        prev_end_sp=prev_end_sp,
                        linear_index_cache=linear_index_cache,
                        linear_page_table=(
                            None if (self.dcp is None or tp6_dcp) else self.dcp.identity_page_table
                        ),
                        dcp_visible=dcp_visible,
                        page_table_override=indexer_page_table,
                    )
                    swa_indices = swa_lengths = None
                else:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError(
                            "shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)"
                        )
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    swa_indices = swa_lengths = None

                if tp6_dcp and not self._dcp_recon_prefill:
                    visible = (
                        dcp_visible
                        if dcp_visible is not None
                        else self.dcp.shards.local_tokens(metadata.positions + 1)
                    )
                else:
                    visible = (metadata.positions + 1).clamp_min(0).to(torch.int32)
                dedup_bundle: DCPDedupBundle | None = None
                attn_topk_indices = topk_indices
                if self._dcp_dedup_prefill:
                    assert self.dcp is not None and self.dcp_kv_recon is not None and self.dcp_kv_gather is not None
                    if prev_dedup is not None and (self.dual_bank or self.indexer is None or reuse_topk is not None):
                        dedup_bundle = prev_dedup
                    else:
                        dedup_bundle = self.dcp_kv_gather.compact(topk_indices, metadata.block_table[:1])
                    recon_view = self.dcp.latent_recon_view(self._recon_max_superpages)
                    if not skip_kv_recon:
                        self.dcp_kv_gather.gather_to_recon(
                            self.cache,
                            dedup_bundle,
                            recon_view,
                            dependencies=(
                                *extra_deps,
                                latent,
                                k_pe,
                                dedup_bundle.effective_topk,
                                selected_lengths,
                            ),
                        )
                        zero_sp_t = (
                            zero_sp
                            if zero_sp is not None
                            else torch.zeros((1,), dtype=torch.int32, device=device)
                        )
                        if end_sp_override is not None:
                            full_end = end_sp_override
                        else:
                            _, full_end = _compute_sp_bounds(
                                metadata.positions,
                                page_tokens=self.dcp_kv_recon.page_tokens,
                                max_superpages=self._recon_max_superpages,
                            )
                        cond_end = torch.where(dedup_bundle.overflow, full_end, zero_sp_t)
                        self.dcp_kv_recon.reconstruct_full(
                            self.cache,
                            metadata.block_table[:1],
                            metadata.positions,
                            recon_view,
                            dependencies=(recon_view, dedup_bundle.overflow, cond_end),
                            start_sp=zero_sp_t,
                            end_sp=cond_end,
                        )
                    resolved_main_cache = recon_view
                    attn_topk_indices = dedup_bundle.effective_topk
                elif self._dcp_recon_prefill:
                    assert self.dcp is not None and self.dcp_kv_recon is not None
                    recon_view = self.dcp.latent_recon_view(self._recon_max_superpages)
                    if not skip_kv_recon:
                        self.dcp_kv_recon.reconstruct_full(
                            self.cache,
                            metadata.block_table[:1],
                            metadata.positions,
                            recon_view,
                            dependencies=(*extra_deps, topk_indices, selected_lengths),
                            end_sp=end_sp_override,
                            prev_end_sp=prev_end_sp,
                        )
                    resolved_main_cache = recon_view
                elif linear_latent_cache is not None:
                    resolved_main_cache = linear_latent_cache
                else:
                    resolved_main_cache = self.cache
                assert self.attention is not None and self.value_expansion is not None
                if tp6_dcp and not self._dcp_recon_prefill:
                    attended = self._attend_dcp_functional(
                        absorbed_query,
                        attn_topk_indices,
                        visible,
                        selected_lengths,
                        resolved_extra_cache=resolved_extra_cache,
                        swa_indices=swa_indices,
                        swa_lengths=swa_lengths,
                        eff_swa_lengths_override=eff_swa_lengths,
                        dcp_tail_pad=dcp_tail_pad,
                    )
                    expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
                elif self.attention.output is None and not self.attention.return_lse:
                    if self.dual_bank:
                        expanded = self.attention.attend_and_expand(
                            absorbed_query,
                            attn_topk_indices,
                            visible,
                            selected_lengths,
                            self.value_expansion.weight,
                            cache=resolved_main_cache,
                            extra_cache=resolved_extra_cache,
                            extra_selected=swa_indices,
                            extra_selected_lengths=swa_lengths,
                        )
                    else:
                        expanded = self.attention.attend_and_expand(
                            absorbed_query,
                            attn_topk_indices,
                            visible,
                            selected_lengths,
                            self.value_expansion.weight,
                            cache=resolved_main_cache,
                        )
                else:
                    if self.dual_bank:
                        attended = self.attention(
                            absorbed_query,
                            attn_topk_indices,
                            visible,
                            selected_lengths,
                            cache=resolved_main_cache,
                            extra_cache=resolved_extra_cache,
                            extra_selected=swa_indices,
                            extra_selected_lengths=swa_lengths,
                        )
                    else:
                        attended = self.attention(
                            absorbed_query,
                            attn_topk_indices,
                            visible,
                            selected_lengths,
                            cache=resolved_main_cache,
                        )
                    expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)

            output = self.projections["o_proj"](expanded.reshape(rows, self.heads * V_HEAD_DIM))
            if return_dedup:
                return output, topk_indices, selected_lengths, dedup_bundle
            return output, topk_indices, selected_lengths

        # Bound (non-functional) execution writes into caller-owned MLAScratch.
        if extra_cache is not None:
            raise ValueError("bound PreparedGlm54MLA does not support per-call extra_cache override; call functional()")
        if linear_latent_cache is not None or linear_index_cache is not None:
            raise ValueError(
                "bound PreparedGlm54MLA does not support per-call linear_latent_cache/linear_index_cache overrides; "
                "call functional()"
            )
        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54MLA requires active MLAScratch")
        projected = self.projections["qkv_a_proj"](source)
        if projected is not s.projected_input:
            s.projected_input.copy_(projected)
        rms_norm(
            s.query_input,
            self.q_a_layernorm_weight,
            s.query_residual,
            self.q_a_eps,
            round_before_weight=True,
        )
        rms_norm(
            s.latent_input,
            self.kv_a_layernorm_weight,
            s.latent,
            self.kv_a_eps,
            round_before_weight=True,
        )
        q_flat = self.projections["q_b_proj"](s.query_residual)
        if q_flat.data_ptr() != s.query.data_ptr():
            s.query.view(rows, -1).copy_(q_flat)
        q_abs_nope = self.query_absorption(
            s.query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous()
        ).transpose(0, 1)
        if q_abs_nope.data_ptr() != s.absorbed_query[:, :, :KV_LORA_RANK].data_ptr():
            s.absorbed_query[:, :, :KV_LORA_RANK].copy_(q_abs_nope)
        s.absorbed_query[:, :, KV_LORA_RANK:].zero_()
        s.k_pe.zero_()
        run_mrope(
            self.mrope_plan,
            s.query[:, :, QK_NOPE_HEAD_DIM:],
            s.k_pe_input,
            pos_ids,
            self.inv_freq,
            q_out=s.absorbed_query[:, :, KV_LORA_RANK:],
            k_out=s.k_pe,
        )

        if self.dual_bank:
            slots = metadata.swa_token_slots if extra_slots is None else extra_slots
        else:
            slots = metadata.token_slots
        self.writer(s.latent, s.k_pe, slots)

        if self.dual_bank:
            if prev_topk_indices is None or prev_selected_lengths is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
            if prev_topk_indices is not s.selected_indices:
                s.selected_indices.copy_(prev_topk_indices)
            if prev_selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(prev_selected_lengths)
            topk_indices, selected_lengths = s.selected_indices, s.selected_lengths
            if swa_selected_indices is None:
                assert self.swa_slot_builder is not None
                self.swa_slot_builder(
                    metadata.positions,
                    metadata.requests,
                    metadata.swa_block_table,
                    extra_selected_indices=s.swa_selected_indices,
                    extra_selected_lengths=s.swa_selected_lengths,
                )
            else:
                assert s.swa_selected_indices is not None and s.swa_selected_lengths is not None
                if swa_selected_indices is not s.swa_selected_indices:
                    s.swa_selected_indices.copy_(swa_selected_indices)
                if swa_selected_lengths is not s.swa_selected_lengths:
                    s.swa_selected_lengths.copy_(swa_selected_lengths)
        elif self.indexer is not None and reuse_topk is None:
            topk_indices, selected_lengths = self.indexer(source, s.query_residual, metadata, s.index)
            if topk_indices is not s.selected_indices:
                s.selected_indices.copy_(topk_indices)
            if selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(selected_lengths)
        else:
            if prev_topk_indices is None or prev_selected_lengths is None:
                raise ValueError("shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)")
            if prev_topk_indices is not s.selected_indices:
                s.selected_indices.copy_(prev_topk_indices)
            if prev_selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(prev_selected_lengths)
            topk_indices, selected_lengths = s.selected_indices, s.selected_lengths

        if self.dcp is not None and not self._dcp_recon_prefill:
            visible = self.dcp.shards.local_tokens(metadata.positions + 1)
            s.visible.copy_(visible)
            assert self.attention is not None and self.value_expansion is not None
            attended = self._attend_dcp_bound(
                s.absorbed_query,
                topk_indices,
                s.visible,
                selected_lengths,
                swa_indices=s.swa_selected_indices if self.dual_bank else None,
                swa_lengths=s.swa_selected_lengths if self.dual_bank else None,
            )
            if attended is not s.attended:
                s.attended.copy_(attended)
            expanded = self.value_expansion(s.attended.transpose(0, 1)).transpose(0, 1)
            if expanded is not s.expanded:
                s.expanded.copy_(expanded)
            output = self.projections["o_proj"](s.expanded.view(rows, self.heads * V_HEAD_DIM))
            return output, topk_indices, selected_lengths

        if self._dcp_recon_prefill:
            assert self.dcp is not None and self.dcp_kv_recon is not None
            recon_view = self.dcp.latent_recon_view(self._recon_max_superpages)
            self.dcp_kv_recon.reconstruct_full(
                self.cache,
                metadata.block_table[:1],
                metadata.positions,
                recon_view,
                dependencies=(topk_indices, selected_lengths),
            )
        s.visible.copy_((metadata.positions + 1).clamp_min(0).to(torch.int32))
        assert self.attention is not None and self.value_expansion is not None
        attended = self.attention()
        expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
        if expanded is not s.expanded:
            s.expanded.copy_(expanded)
        output = self.projections["o_proj"](s.expanded.view(rows, self.heads * V_HEAD_DIM))
        return output, topk_indices, selected_lengths

    def _attend_dcp_functional(
        self,
        absorbed_query: torch.Tensor,
        topk_indices: torch.Tensor,
        visible: torch.Tensor,
        selected_lengths: torch.Tensor,
        *,
        resolved_extra_cache: torch.Tensor | None,
        swa_indices: torch.Tensor | None,
        swa_lengths: torch.Tensor | None,
        eff_swa_lengths_override: torch.Tensor | None = None,
        dcp_tail_pad: DCPTailPad | None = None,
    ) -> torch.Tensor:
        assert self.dcp is not None
        assert self.dcp_q_gather is not None and self.dcp_lse_combine is not None
        assert self.attention is not None
        rows = int(absorbed_query.shape[0])
        step = self.dcp_slice_rows
        if eff_swa_lengths_override is not None:
            eff_swa_lengths = eff_swa_lengths_override
        elif self.dual_bank and swa_lengths is not None:
            eff_swa_lengths = (
                swa_lengths if int(self.dcp.shards.rank) == 0 else torch.zeros_like(swa_lengths)
            )
        else:
            eff_swa_lengths = swa_lengths
        use_fused_attend_rs = bool(
            getattr(self.dcp_lse_combine, "_use_fused", False) and self.attention.output is None
        )
        chunks: list[torch.Tensor] = []
        for start in range(0, rows, step):
            end = min(rows, start + step)
            count = end - start
            q_chunk = absorbed_query[start:end]
            idx_chunk = topk_indices[start:end]
            vis_chunk = visible[start:end]
            sel_chunk = selected_lengths[start:end]
            swa_i_chunk = None if swa_indices is None else swa_indices[start:end]
            swa_l_chunk = None if eff_swa_lengths is None else eff_swa_lengths[start:end]
            if count < step:
                pad = step - count
                dev = absorbed_query.device
                if (
                    dcp_tail_pad is not None
                    and dcp_tail_pad.zero_1d.shape == (pad,)
                    and dcp_tail_pad.idx_neg1.shape == (pad, idx_chunk.shape[1])
                ):
                    q_pad = dcp_tail_pad.q_zeros(self.heads)
                    idx_pad = dcp_tail_pad.idx_neg1
                    zero_pad = dcp_tail_pad.zero_1d
                    swa_pad = dcp_tail_pad.swa_neg1
                else:
                    q_pad = torch.zeros((pad, self.heads, ABSORBED_HEAD_DIM), dtype=q_chunk.dtype, device=dev)
                    idx_pad = torch.full((pad, idx_chunk.shape[1]), -1, dtype=idx_chunk.dtype, device=dev)
                    zero_pad = torch.zeros((pad,), dtype=vis_chunk.dtype, device=dev)
                    swa_pad = None
                q_chunk = torch.cat((q_chunk, q_pad), dim=0)
                idx_chunk = torch.cat((idx_chunk, idx_pad), dim=0)
                vis_chunk = torch.cat((vis_chunk, zero_pad), dim=0)
                sel_chunk = torch.cat((sel_chunk, zero_pad), dim=0)
                if swa_i_chunk is not None and swa_l_chunk is not None:
                    if swa_pad is None or swa_pad.shape != (pad, swa_i_chunk.shape[1]):
                        swa_pad = torch.full((pad, swa_i_chunk.shape[1]), -1, dtype=swa_i_chunk.dtype, device=dev)
                    swa_i_chunk = torch.cat((swa_i_chunk, swa_pad), dim=0)
                    swa_l_chunk = torch.cat((swa_l_chunk, zero_pad), dim=0)
            q_32 = self.dcp_q_gather(q_chunk)
            if use_fused_attend_rs:
                if self.dual_bank:
                    combined = self.attention.attend_and_dcp3_lse_rs(
                        q_32,
                        idx_chunk,
                        vis_chunk,
                        sel_chunk,
                        self.dcp_lse_combine,
                        cache=self.cache,
                        extra_cache=resolved_extra_cache,
                        extra_selected=swa_i_chunk,
                        extra_selected_lengths=swa_l_chunk,
                    )
                else:
                    combined = self.attention.attend_and_dcp3_lse_rs(
                        q_32,
                        idx_chunk,
                        vis_chunk,
                        sel_chunk,
                        self.dcp_lse_combine,
                        cache=self.cache,
                    )
            else:
                if self.dual_bank:
                    partial_32, lse_32 = self.attention(
                        q_32,
                        idx_chunk,
                        vis_chunk,
                        sel_chunk,
                        cache=self.cache,
                        extra_cache=resolved_extra_cache,
                        extra_selected=swa_i_chunk,
                        extra_selected_lengths=swa_l_chunk,
                    )
                    assert swa_l_chunk is not None
                    has_keys = (sel_chunk + swa_l_chunk) > 0
                else:
                    partial_32, lse_32 = self.attention(
                        q_32,
                        idx_chunk,
                        vis_chunk,
                        sel_chunk,
                        cache=self.cache,
                    )
                    has_keys = sel_chunk > 0
                lse_32 = torch.where(has_keys[:, None], lse_32, -float("inf"))
                combined = self.dcp_lse_combine(partial_32, lse_32)
            chunks.append(combined if count == step else combined[:count])
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _attend_dcp_bound(
        self,
        absorbed_query: torch.Tensor,
        topk_indices: torch.Tensor,
        visible: torch.Tensor,
        selected_lengths: torch.Tensor,
        *,
        swa_indices: torch.Tensor | None,
        swa_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.dcp is not None and self.scratch is not None
        assert self.dcp_q_gather is not None and self.dcp_lse_combine is not None
        assert self.attention is not None and self.attention.lse is not None
        rows = int(absorbed_query.shape[0])
        step = self.dcp_slice_rows
        eff_swa_lengths = (
            torch.where(self.dcp.shards.owner == 0, swa_lengths, 0)
            if self.dual_bank and swa_lengths is not None
            else swa_lengths
        )
        chunks: list[torch.Tensor] = []
        for start in range(0, rows, step):
            end = min(rows, start + step)
            count = end - start
            q_chunk = absorbed_query[start:end]
            idx_chunk = topk_indices[start:end]
            vis_chunk = visible[start:end]
            sel_chunk = selected_lengths[start:end]
            swa_i_chunk = None if swa_indices is None else swa_indices[start:end]
            swa_l_chunk = None if eff_swa_lengths is None else eff_swa_lengths[start:end]
            if count < step:
                pad = step - count
                dev = absorbed_query.device
                q_chunk = torch.cat(
                    (q_chunk, torch.zeros((pad, self.heads, ABSORBED_HEAD_DIM), dtype=q_chunk.dtype, device=dev)),
                    dim=0,
                )
                idx_chunk = torch.cat(
                    (idx_chunk, torch.full((pad, idx_chunk.shape[1]), -1, dtype=idx_chunk.dtype, device=dev)),
                    dim=0,
                )
                vis_chunk = torch.cat((vis_chunk, torch.zeros((pad,), dtype=vis_chunk.dtype, device=dev)), dim=0)
                sel_chunk = torch.cat((sel_chunk, torch.zeros((pad,), dtype=sel_chunk.dtype, device=dev)), dim=0)
                if swa_i_chunk is not None and swa_l_chunk is not None:
                    swa_i_chunk = torch.cat(
                        (swa_i_chunk, torch.full((pad, swa_i_chunk.shape[1]), -1, dtype=swa_i_chunk.dtype, device=dev)),
                        dim=0,
                    )
                    swa_l_chunk = torch.cat(
                        (swa_l_chunk, torch.zeros((pad,), dtype=swa_l_chunk.dtype, device=dev)),
                        dim=0,
                    )
            self.dcp_q_gather(q_chunk)
            self.attention.inputs["selected_indices"].copy_(idx_chunk)
            self.attention.inputs["cache_lengths"].copy_(vis_chunk)
            self.attention.inputs["selected_lengths"].copy_(sel_chunk)
            if self.dual_bank:
                assert swa_i_chunk is not None and swa_l_chunk is not None
                self.attention.inputs["extra_selected_indices"].copy_(swa_i_chunk)
                self.attention.inputs["extra_selected_lengths"].copy_(swa_l_chunk)
                has_keys = (sel_chunk + swa_l_chunk) > 0
            else:
                has_keys = sel_chunk > 0
            partial_32 = self.attention()
            lse_32 = torch.where(has_keys[:, None], self.attention.lse, -float("inf"))
            combined = self.dcp_lse_combine(partial_32, lse_32)
            chunks.append(combined.clone() if count == step else combined[:count].clone())
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)


__all__ = [
    "ABSORBED_HEAD_DIM",
    "HIDDEN_SIZE",
    "KV_LORA_RANK",
    "NUM_HEADS",
    "QK_HEAD_DIM",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "QKV_A_WIDTH",
    "Q_LORA_RANK",
    "SUPPORTED_LOCAL_HEADS",
    "V_HEAD_DIM",
    "DCPTailPad",
    "MLAScratch",
    "PreparedGlm54MLA",
]
