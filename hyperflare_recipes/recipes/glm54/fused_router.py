# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 single-launch fused BF16 Router GEMV + Sigmoid Top-K wrapper for GLM-5.4."""

from __future__ import annotations

from itertools import count
from types import SimpleNamespace

import torch
from b12x.moe._fused_router_topk import (
    FusedRouterTopKQuery,
    fused_router_topk_counter_shape,
    plan_fused_router_topk,
    supports_fused_router_topk,
)
from b12x.preparation.types import plan_from_handle

from hyperflare_recipes.components.moe import RouterScratch
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

_FUSED_ROUTER_HANDLES = count(1)
_FUSED_ROUTER_OWNERS: dict[int, PreparedGlm54FusedRouter] = {}
# Hardware-calibrated on RTX PRO 6000 Blackwell (H=6144, E=256, K=8, 103L cold L2):
# FusedRouterTopK beats or matches unfused UnquantizedProjection+PreparedRouter for T<=8
# (T=4 -0.054 ms, T=5 -0.216 ms), while regressing at T=16 (+0.197 ms) and T=32 (+0.180 ms).
GLM54_FUSED_ROUTER_MAX_ROWS: int = 8


def supports_glm54_fused_router(
    device: torch.device,
    tokens: int,
    hidden: int,
    experts: int,
    top_k: int,
    *,
    weight_dtype: torch.dtype = torch.bfloat16,
    bias_dtype: torch.dtype | None = torch.float32,
) -> bool:
    """Return True when SM120 single-launch fused Router GEMV + Sigmoid Top-K applies."""
    if int(tokens) <= 0 or int(tokens) > GLM54_FUSED_ROUTER_MAX_ROWS:
        return False
    if weight_dtype != torch.bfloat16:
        return False
    if bias_dtype is not None and bias_dtype not in (torch.float32, torch.bfloat16):
        return False
    return bool(supports_fused_router_topk(device, tokens, hidden, experts, top_k))


def _cpu_fused_router_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
) -> None:
    """Exact FP32 CPU fallback matching FusedRouterTopKKernel + routing.route_topk."""
    rows, experts = int(x.shape[0]), int(weight.shape[0])
    logits = torch.matmul(x.float(), weight.float().t())
    router_logits.copy_(logits)
    scores = torch.sigmoid(logits)
    sel = scores if correction_bias is None else scores + correction_bias.float().unsqueeze(0)

    valid_rows = rows if num_valid_tokens is None else int(num_valid_tokens.reshape(-1)[0].item())
    valid_rows = max(0, min(rows, valid_rows))

    # Pack IEEE-754 order-preserving uint32 key << 16 | expert_id for exact descending-ID tie-breaking.
    qnan = float("nan")
    for r in range(rows):
        if r >= valid_rows:
            topk_logits[r].zero_()
            topk_ids[r].fill_(-1)
            topk_weights[r].zero_()
            continue
        row_sel = sel[r]
        row_logits = logits[r]
        row_scores = scores[r]
        # Build sortable keys matching FusedRouterTopKKernel's bit-exact uint64 packing.
        keys: list[tuple[int, int]] = []
        raw_bits = (row_sel + 0.0).view(torch.int32).tolist()
        sel_vals = row_sel.tolist()
        for e in range(experts):
            v = sel_vals[e]
            if v != v:  # NaN excluded
                continue
            bits = raw_bits[e] & 0xFFFFFFFF
            key_u32 = (~bits & 0xFFFFFFFF) if (bits & 0x80000000) else (bits | 0x80000000)
            keys.append(((key_u32 << 16) | e, e))
        keys.sort(key=lambda pair: pair[0], reverse=True)
        chosen = keys[:top_k]
        ids_r = [pair[1] for pair in chosen]
        while len(ids_r) < top_k:
            ids_r.append(-1)
        ids_t = torch.tensor(ids_r, dtype=torch.int32, device=x.device)
        filled = ids_t >= 0
        safe_ids = ids_t.clamp_min(0).long()
        sel_l = torch.where(filled, row_logits[safe_ids], torch.full_like(ids_t, qnan, dtype=torch.float32))
        sel_s = torch.where(filled, row_scores[safe_ids], torch.zeros_like(ids_t, dtype=torch.float32))
        denom = sel_s.sum() + 1e-20
        weights_r = torch.where(filled, (sel_s / denom) * float(routed_scaling_factor), torch.zeros_like(sel_s))
        topk_logits[r].copy_(sel_l)
        topk_ids[r].copy_(ids_t)
        topk_weights[r].copy_(weights_r)


@torch.library.custom_op(
    "flare::glm54_fused_router_topk",
    mutates_args=("partials", "router_logits", "topk_logits", "topk_ids", "topk_weights"),
)
def _glm54_fused_router_topk_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    partials: torch.Tensor,
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor: float,
    plan_handle: int,
    owner_handle: int,
) -> None:
    owner = _FUSED_ROUTER_OWNERS[owner_handle]
    if not x.is_cuda or plan_handle == 0:
        _cpu_fused_router_topk(
            x,
            weight,
            correction_bias,
            num_valid_tokens,
            router_logits,
            topk_logits,
            topk_ids,
            topk_weights,
            top_k=owner.top_k,
            routed_scaling_factor=routed_scaling_factor,
        )
        return
    prepared = plan_from_handle(plan_handle).prepared.state
    prepared.run(
        x,
        weight,
        partials,
        owner.arrive_counter,
        topk_logits,
        topk_ids,
        topk_weights,
        router_logits=router_logits,
        correction_bias=correction_bias,
        num_valid_tokens=num_valid_tokens,
        routed_scaling_factor=routed_scaling_factor,
    )


@_glm54_fused_router_topk_op.register_fake
def _glm54_fused_router_topk_fake(
    x,
    weight,
    correction_bias,
    num_valid_tokens,
    partials,
    router_logits,
    topk_logits,
    topk_ids,
    topk_weights,
    routed_scaling_factor,
    plan_handle,
    owner_handle,
) -> None:
    pass


class PreparedGlm54FusedRouter:
    """Single-launch SM120 fused BF16 Router GEMV + Sigmoid Top-K operator for GLM-5.4.

    Replaces ``UnquantizedProjection(router)`` + ``PreparedRouter(route_topk)`` for
    decode/verify/draft batches (``1 <= tokens <= 32``) on SM120 GPUs. Prefetches
    immutable BF16 router weights over idle GDDR7 before ``griddepcontrol.wait``
    (overlapping with the preceding PDL RMSNorm/AllReduceRMSNorm) and emits
    ``griddepcontrol.launch_dependents`` for downstream routed experts.
    """

    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        router_logits: torch.Tensor,
        output: RouterScratch,
        *,
        session,
        name: str,
        routed_scaling_factor: float,
        correction_bias: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        rows, hidden = int(source.shape[0]), int(source.shape[1])
        experts = int(weight.shape[0])
        top_k = int(output.ids.shape[1])
        if weight.ndim != 2 or tuple(weight.shape) != (experts, hidden) or weight.dtype != torch.bfloat16:
            raise ValueError(
                f"PreparedGlm54FusedRouter requires BF16 weight [{experts}, {hidden}], got {tuple(weight.shape)} {weight.dtype}"
            )
        if source.dtype != torch.bfloat16 or source.device != weight.device:
            raise ValueError("PreparedGlm54FusedRouter requires BF16 source on the router weight device")
        if router_logits.shape != (rows, experts) or router_logits.dtype != torch.float32:
            raise ValueError(f"PreparedGlm54FusedRouter requires FP32 router_logits [{rows}, {experts}]")
        if correction_bias is not None and (
            tuple(correction_bias.shape) != (experts,)
            or correction_bias.dtype not in (torch.float32, torch.bfloat16)
            or correction_bias.device != weight.device
        ):
            raise ValueError("PreparedGlm54FusedRouter correction_bias must be FP32/BF16 [experts] on weight device")
        record_numeric_tensor(weight)
        if correction_bias is not None:
            record_numeric_tensor(correction_bias)

        self.rows = rows
        self.hidden = hidden
        self.experts = experts
        self.top_k = top_k
        self.device = source.device
        self.weight = weight
        self.correction_bias = correction_bias
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.num_valid_tokens = num_valid_tokens
        self.has_valid_tokens = num_valid_tokens is not None
        self.router_logits: torch.Tensor | None = router_logits
        self.output: RouterScratch | None = output
        self._functional = False
        self._partials_shape: tuple[int, ...] = (4,)
        self._bound_partials: torch.Tensor | None = None

        counter = torch.zeros(
            fused_router_topk_counter_shape(experts), dtype=torch.int32, device=self.device
        )
        self.arrive_counter = persistent_copy(counter)
        record_numeric_tensor(self.arrive_counter)

        self._owner_handle = next(_FUSED_ROUTER_HANDLES)
        _FUSED_ROUTER_OWNERS[self._owner_handle] = self

        # Lightweight scaling adapter for ExpertBenchmarkInputs (fixtures/fused_moe.py).
        self.scaling_plan = SimpleNamespace(
            query=SimpleNamespace(routed_scaling_factor=self.routed_scaling_factor)
        )

        self.plan = None
        if self.device.type == "cuda":
            bias_dtype_str = (
                "bfloat16"
                if (correction_bias is not None and correction_bias.dtype == torch.bfloat16)
                else "float32"
            )
            query = FusedRouterTopKQuery(
                hidden=hidden,
                experts=experts,
                top_k=top_k,
                max_rows=rows,
                score_func="sigmoid",
                renormalize=True,
                has_correction_bias=correction_bias is not None,
                has_image_bias=False,
                has_valid_tokens=self.has_valid_tokens,
                bias_dtype=bias_dtype_str,
                use_pdl=True,
            )
            self.plan = plan_fused_router_topk(query)
            scaling = self.routed_scaling_factor
            counter_ref = self.arrive_counter
            bias_ref = correction_bias
            valid_ref = num_valid_tokens

            def _prepare(state):
                p_shape = state.partials_shape
                partials_buf = torch.empty(
                    p_shape if p_shape != (0,) else (4,),
                    dtype=torch.float32,
                    device=self.device,
                )
                return state.prepare_call(
                    source,
                    weight,
                    partials_buf,
                    counter_ref,
                    output.selected_logits,
                    output.ids,
                    output.weights,
                    router_logits=router_logits,
                    correction_bias=bias_ref,
                    num_valid_tokens=valid_ref,
                    routed_scaling_factor=scaling,
                )

            declare(session, (self.plan.request(name=name, prepare_call=_prepare),))

            def _finalize() -> None:
                if self.plan is not None and self.plan.prepared is not None:
                    p_shape = self.plan.prepared.state.partials_shape
                    self._partials_shape = p_shape if p_shape != (0,) else (4,)
                    if not self._functional:
                        self._bound_partials = torch.empty(
                            self._partials_shape, dtype=torch.float32, device=self.device
                        )

            register_finalizer(session, _finalize)

    def functional(self, *, session) -> PreparedGlm54FusedRouter:
        del session
        if not self._functional:
            self.router_logits = None
            self.output = None
            self._bound_partials = None
            self._functional = True
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> RouterScratch:
        valid = self.num_valid_tokens if num_valid_tokens is None else num_valid_tokens
        if self.has_valid_tokens and valid is None:
            raise ValueError("PreparedGlm54FusedRouter compiled with has_valid_tokens=True requires num_valid_tokens")
        if not self.has_valid_tokens and valid is not None:
            raise ValueError("PreparedGlm54FusedRouter compiled with has_valid_tokens=False cannot accept num_valid_tokens")
        plan_handle = 0 if self.plan is None else self.plan.handle
        if self._functional:
            dev = source.device
            partials = torch.empty(self._partials_shape, dtype=torch.float32, device=dev)
            router_logits = torch.empty((self.rows, self.experts), dtype=torch.float32, device=dev)
            topk_logits = torch.empty((self.rows, self.top_k), dtype=torch.float32, device=dev)
            topk_ids = torch.empty((self.rows, self.top_k), dtype=torch.int32, device=dev)
            topk_weights = torch.empty((self.rows, self.top_k), dtype=torch.float32, device=dev)
            _glm54_fused_router_topk_op(
                source,
                self.weight,
                self.correction_bias,
                valid,
                partials,
                router_logits,
                topk_logits,
                topk_ids,
                topk_weights,
                self.routed_scaling_factor,
                plan_handle,
                self._owner_handle,
            )
            return RouterScratch(selected_logits=topk_logits, ids=topk_ids, weights=topk_weights)

        assert self.output is not None and self.router_logits is not None
        if self._bound_partials is None:
            self._bound_partials = torch.empty(self._partials_shape, dtype=torch.float32, device=source.device)
        _glm54_fused_router_topk_op(
            source,
            self.weight,
            self.correction_bias,
            valid,
            self._bound_partials,
            self.router_logits,
            self.output.selected_logits,
            self.output.ids,
            self.output.weights,
            self.routed_scaling_factor,
            plan_handle,
            self._owner_handle,
        )
        return self.output


__all__ = [
    "GLM54_FUSED_ROUTER_MAX_ROWS",
    "PreparedGlm54FusedRouter",
    "supports_glm54_fused_router",
]
