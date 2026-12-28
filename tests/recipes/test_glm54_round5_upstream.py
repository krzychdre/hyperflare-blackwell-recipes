# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for GLM-5.4 TP6 Round 5 upstream sync."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention.dsa_indexer import fp8_prefill_fused
from ignition.errors import UsageError
from ignition import planning
from ignition.parameters import ParameterContext

from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.glm54.indexer import (
    IndexMetadata,
    _supports_32h_prefill_fused,
    compute_active_width,
)
from hyperflare_recipes.recipes.glm54.recipe import Glm54Parameters

GIB = 1 << 30
SM120_96G = 96 * GIB


def _sm120_gpu(index: int) -> planning.Gpu:
    return planning.Gpu(index, "RTX PRO 6000 Blackwell", f"GPU-{index:04d}", SM120_96G, SM120_96G - GIB, (12, 0))


def test_round5_32h_prefill_fused_and_active_width():
    assert fp8_prefill_fused._FP8_PREFILL_FUSED_MAX_HEADS == 32
    assert _supports_32h_prefill_fused() is True

    active = compute_active_width(torch.tensor([0, 12, 511, -1], dtype=torch.int64))
    assert active.shape == (1,)
    assert active.dtype == torch.int32
    assert active.is_contiguous()
    assert int(active.item()) == 512

    empty_half_b = compute_active_width(torch.full((64,), -1, dtype=torch.int64))
    assert empty_half_b.shape == (1,)
    assert empty_half_b.dtype == torch.int32
    assert empty_half_b.is_contiguous()
    assert int(empty_half_b.item()) == 0

    meta = IndexMetadata.allocate(4, 4, 4, "cpu")
    assert meta.active_width is None
    meta_with_w = replace(meta, active_width=active)
    assert meta_with_w.active_width is active


def test_round5_full_vision_remains_enabled_by_default():
    params = Glm54Parameters()
    assert getattr(params, "language_model_only", False) is False
    model = resolve("glm-5.4-nvfp4")
    gpus_6 = tuple(_sm120_gpu(i) for i in range(6))
    plan = planning.plan(model.recipe, model.checkpoint, gpus_6, parameters=params, reserve_bytes=0)
    assert plan.world_size == 6
    assert plan.fits
    assert plan.weights_bytes > 0
    ctx_6 = ParameterContext(world_size=6, gpus=gpus_6, explicit_flags=frozenset())
    assert "--language-model-only" not in params.reproduction_args(ctx_6)


def test_round5_dcp3_and_dcp4_coexist_and_are_mutually_exclusive():
    gpus_4 = tuple(_sm120_gpu(i) for i in range(4))
    gpus_6 = tuple(_sm120_gpu(i) for i in range(6))

    p_dcp4 = Glm54Parameters(dcp=True)
    ctx_4 = ParameterContext(world_size=4, gpus=gpus_4, explicit_flags=frozenset({"--dcp"}))
    p_dcp4.validate(ctx_4)
    assert p_dcp4.filter_world_sizes((4, 6, 8), ctx_4) == (4,)

    p_dcp3 = Glm54Parameters(dcp_degree=3)
    ctx_6 = ParameterContext(world_size=6, gpus=gpus_6, explicit_flags=frozenset({"--dcp-degree"}))
    p_dcp3.validate(ctx_6)
    assert p_dcp3.filter_world_sizes((4, 6, 8), ctx_6) == (6,)

    p_both = Glm54Parameters(dcp=True, dcp_degree=3)
    with pytest.raises(UsageError, match="mutually exclusive"):
        p_both.validate(ctx_6)
