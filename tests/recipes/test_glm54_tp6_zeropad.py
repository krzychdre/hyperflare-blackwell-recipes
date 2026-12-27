# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the GLM-5.4 period-3 zero-padding tensor-parallel size 6."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.errors import UsageError

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.glm54 import bootstrap as glm54_bootstrap
from hyperflare_recipes.recipes.glm54 import decoder as glm54_decoder
from hyperflare_recipes.recipes.glm54 import moe as glm54_moe
from hyperflare_recipes.recipes.glm54 import mtp as glm54_mtp
from hyperflare_recipes.recipes.glm54 import recipe as glm54_recipe
from hyperflare_recipes.recipes.glm54.decoder import LayerScratch, PreparedGlm54DecoderLayer
from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata
from hyperflare_recipes.recipes.glm54.mla import MLAScratch
from hyperflare_recipes.recipes.glm54.model import Glm54Config
from hyperflare_recipes.recipes.glm54.moe import MoeScratch, PreparedGlm54Moe
from hyperflare_recipes.recipes.glm54.mtp import DraftMetadata, MTPScratch, PreparedGlm54MTP
from hyperflare_recipes.recipes.glm54.sharding import (
    TP6_FUSED_REDUCE_MAX_ROWS,
    append_phase_variant,
    layer_attention_head_range,
    layer_moe_intermediate_range,
    layer_shared_intermediate_range,
    max_local_moe_intermediate_size,
)
from hyperflare_recipes.recipes.glm54.weights import LayerWeights, MoEWeights, _slice_scale_scratch
from tests.recipes.test_glm54_recipe import GIB, MIB, SM120_96G_BYTES, _gpu

ATTENTION_LAYERS = tuple(range(79))
CYCLE_LAYERS = tuple(range(78))
MOE_LAYERS = tuple(range(3, 78))


def _widths(partition, layers) -> dict[int, list[int]]:
    """Local width of every rank on every layer."""
    return {
        layer: [partition(rank, 6, layer)[1] - partition(rank, 6, layer)[0] for rank in range(6)]
        for layer in layers
    }


def _routed128(rank, world_size, layer):
    return layer_moe_intermediate_range(rank, world_size, layer, align128=True)


@pytest.mark.parametrize(
    ("partition", "layers", "extent"),
    [
        (layer_attention_head_range, ATTENTION_LAYERS, 64),
        (layer_moe_intermediate_range, ATTENTION_LAYERS, 2048),
        (_routed128, ATTENTION_LAYERS, 2048),
        (layer_shared_intermediate_range, ATTENTION_LAYERS, 2048),
    ],
)
def test_tp6_partition_covers_each_layer_exactly_once(partition, layers, extent):
    for layer in layers:
        start = 0
        for rank in range(6):
            low, high = partition(rank, 6, layer)
            assert low == start, (layer, rank)
            assert high > low, (layer, rank)
            start = high
        assert start == extent, layer


@pytest.mark.parametrize(
    ("partition", "layers", "total"),
    [
        (layer_attention_head_range, CYCLE_LAYERS, 64 * 78),
        (layer_moe_intermediate_range, MOE_LAYERS, 2048 * 75),
        (layer_shared_intermediate_range, MOE_LAYERS, 2048 * 75),
    ],
)
def test_tp6_each_rank_carries_an_equal_share_over_the_cycle(partition, layers, total):
    widths = _widths(partition, layers)
    assert [sum(widths[layer][rank] for layer in layers) for rank in range(6)] == [total // 6] * 6


def test_tp6_uneven_layers_split_evenly_between_the_two_rank_groups():
    for partition, layers in (
        (layer_attention_head_range, ATTENTION_LAYERS),
        (layer_moe_intermediate_range, MOE_LAYERS),
        (layer_shared_intermediate_range, MOE_LAYERS),
    ):
        for layer, per_rank in _widths(partition, layers).items():
            assert sum(per_rank[:3]) == sum(per_rank[3:]), (partition.__name__, layer)


def test_tp6_heavy_attention_and_heavy_routed_experts_never_share_a_rank():
    for layer in MOE_LAYERS:
        heads = _widths(layer_attention_head_range, [layer])[layer]
        routed = _widths(layer_moe_intermediate_range, [layer])[layer]
        shared = _widths(layer_shared_intermediate_range, [layer])[layer]
        for rank in range(6):
            assert not (heads[rank] == 16 and routed[rank] == 384), (layer, rank)
            assert not (routed[rank] == 384 and shared[rank] == 384), (layer, rank)


@pytest.mark.parametrize("layer", [3, 4, 5, 6, 74])
def test_tp6_phase_repeats_every_three_layers(layer):
    for rank in range(6):
        for partition in (layer_attention_head_range, layer_moe_intermediate_range, layer_shared_intermediate_range):
            assert partition(rank, 6, layer + 3) == partition(rank, 6, layer), (rank, partition.__name__)


def test_tp6_layer_widths_and_alignment():
    assert _widths(layer_attention_head_range, [3])[3] == [8, 8, 16, 8, 8, 16]
    assert _widths(layer_moe_intermediate_range, [3])[3] == [384, 320, 320, 384, 320, 320]
    assert _widths(_routed128, [3])[3] == [384, 384, 256, 384, 384, 256]
    assert _widths(layer_shared_intermediate_range, [3])[3] == [256, 384, 384, 256, 384, 384]
    for layer in MOE_LAYERS:
        for width in _widths(layer_moe_intermediate_range, [layer])[layer]:
            assert width % 64 == 0
        for partition in (_routed128, layer_shared_intermediate_range):
            for width in _widths(partition, [layer])[layer]:
                assert width % 128 == 0


def test_tp6_mtp_layer_has_its_own_head_cycle():
    assert _widths(layer_attention_head_range, [78])[78] == [8, 16, 8, 8, 16, 8]
    assert _widths(layer_attention_head_range, [77])[77] == [16, 8, 8, 16, 8, 8]
    for partition in (layer_moe_intermediate_range, layer_shared_intermediate_range):
        assert _widths(partition, [78])[78] == _widths(partition, [3])[3]


@pytest.mark.parametrize("rank", range(6))
def test_tp6_phase_variant_groups_ranks_three_apart(rank):
    assert append_phase_variant("sample", rank, 6) == f"sample.tp6p{rank % 3}"
    assert append_phase_variant("sample", rank, 4) == "sample"


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_other_world_sizes_keep_the_even_split(world_size):
    local_heads = 64 // world_size
    local_moe = TensorParallelShard(0, world_size).partition(2048, alignment=32)[1]
    assert max_local_moe_intermediate_size(world_size) == local_moe
    for layer in (0, 3, 4, 78):
        for rank in range(world_size):
            assert layer_attention_head_range(rank, world_size, layer) == (rank * local_heads, (rank + 1) * local_heads)
            for partition in (layer_moe_intermediate_range, layer_shared_intermediate_range):
                assert partition(rank, world_size, layer) == (rank * local_moe, (rank + 1) * local_moe)


@pytest.mark.parametrize("local_intermediate", [384, 320, 256])
def test_scale_scratch_views_are_contiguous_and_zero_copy(local_intermediate):
    hidden = 6144
    w13_buf = torch.arange(2 * 768 * (hidden // 16), dtype=torch.float32)
    w2_buf = torch.arange(2 * hidden * 24, dtype=torch.float32)
    w13, w2 = _slice_scale_scratch(
        (w13_buf, w2_buf), expert_count=2, hidden_size=hidden, local_intermediate=local_intermediate
    )
    assert w13.shape == (2, 2 * local_intermediate, hidden // 16)
    assert w2.shape == (2, hidden, local_intermediate // 16)
    for view, parent, count in ((w13, w13_buf, w13.numel()), (w2, w2_buf, w2.numel())):
        assert view.is_contiguous()
        assert view.untyped_storage().data_ptr() == parent.untyped_storage().data_ptr()
        assert torch.equal(view.reshape(-1), parent[:count])
    assert _slice_scale_scratch(None, expert_count=2, hidden_size=hidden, local_intermediate=local_intermediate) is None


def test_mla_scratch_view_covers_the_first_heads_without_copy():
    scratch = MLAScratch.allocate(5, 16, 1, "decode", "cpu")
    for name in ("query", "absorbed_query", "attended", "expanded"):
        buffer = getattr(scratch, name)
        buffer.copy_(torch.arange(buffer.numel(), dtype=torch.float32).reshape(buffer.shape))
    view = scratch.for_heads(8)
    for name in ("query", "absorbed_query", "attended", "expanded"):
        buffer = getattr(scratch, name)
        narrowed = getattr(view, name)
        assert narrowed.shape == (5, 8, buffer.shape[2])
        assert narrowed.is_contiguous()
        assert narrowed.flatten()[0].data_ptr() == buffer.flatten()[0].data_ptr()
        assert torch.equal(narrowed.reshape(-1), buffer.reshape(-1)[: narrowed.numel()])
    assert scratch.for_heads(16) is scratch
    with pytest.raises(ValueError):
        scratch.for_heads(7)


def test_moe_scratch_view_covers_the_first_shared_columns_without_copy():
    scratch = MoeScratch.allocate(4, 6, "cpu")
    for name in ("gate_up", "intermediate"):
        buffer = getattr(scratch.shared, name)
        buffer.copy_(torch.arange(buffer.numel(), dtype=torch.float32).reshape(buffer.shape))
    for shared_inter in (320, 256):
        view = scratch.for_shared_intermediate(shared_inter)
        width = 2 * shared_inter
        assert view.shared.gate_up.shape == (4, width)
        assert view.shared.intermediate.shape == (4, shared_inter)
        for name, columns in (("gate_up", width), ("intermediate", shared_inter)):
            buffer = getattr(scratch.shared, name)
            narrowed = getattr(view.shared, name)
            assert narrowed.is_contiguous()
            assert narrowed.flatten()[0].data_ptr() == buffer.flatten()[0].data_ptr()
            assert torch.equal(narrowed.reshape(-1), buffer.reshape(-1)[: narrowed.numel()])
    assert scratch.for_shared_intermediate(384) is scratch
    with pytest.raises(ValueError):
        scratch.for_shared_intermediate(512)


@pytest.mark.parametrize("world_size", [1, 2, 4, 6, 8])
def test_moe_scratch_is_sized_by_the_widest_local_expert_width(world_size):
    scratch = MoeScratch.allocate(1, world_size, "cpu")
    assert scratch.shared.intermediate.shape[1] == max_local_moe_intermediate_size(world_size)


def test_tp6_schedule_catalog_excludes_heterogeneous_mtp(monkeypatch):
    class _Op:
        def __init__(self, *args, **kwargs):
            self.plan = None
            self.supports_residual = False

    for name in (
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedMLP",
        "PreparedRoutedExperts",
        "ConcurrentSharedExpert",
    ):
        monkeypatch.setattr(glm54_moe, name, lambda *args, **kwargs: _Op())
    for name in (
        "PreparedEmbedding",
        "prepare_projection",
        "PreparedGlm54MLA",
        "PreparedAllReduce",
        "PreparedVocabularyProjection",
    ):
        monkeypatch.setattr(glm54_mtp, name, lambda *args, **kwargs: _Op())
    monkeypatch.setattr(glm54_mtp.PreparedAllReduceRMSNorm, "fits", lambda *args, **kwargs: False)

    source = torch.zeros((1, 6144), dtype=torch.bfloat16)
    valid = torch.zeros(1, dtype=torch.int32)
    router = torch.zeros((256, 6144), dtype=torch.bfloat16)
    correction = torch.zeros(256)
    norm = torch.ones(6144, dtype=torch.bfloat16)
    workspace = SimpleNamespace(overlap=True)
    weight_cache = {}

    def _weights(routed, shared):
        key = (routed, shared)
        if key not in weight_cache:
            weight_cache[key] = SimpleNamespace(
                router=router,
                correction=correction,
                experts=SimpleNamespace(num_experts=256, hidden_size=6144, intermediate_size=routed),
                shared=MLPWeights(
                    gate_up=torch.zeros((2 * shared, 6144), dtype=torch.bfloat16),
                    down=torch.zeros((6144, shared), dtype=torch.bfloat16),
                ),
                experts_a4_prefill=False,
            )
        return weight_cache[key]

    gate = SimpleNamespace(
        num_experts=256,
        top_k=8,
        routed_scaling_factor=2.5,
        num_group=1,
        topk_group=1,
        norm_topk_prob=True,
    )
    catalogs = []
    for rank in range(6):
        session = SimpleNamespace(prepare=lambda batch: None, autotune=True, autotune_effort="default")
        scratch = MoeScratch.allocate(1, 6, "cpu")
        layers = list(range(3, 78))
        layers = layers[rank % 3 :] + layers[: rank % 3]
        for layer in layers:
            routed = layer_moe_intermediate_range(rank, 6, layer)[1] - layer_moe_intermediate_range(rank, 6, layer)[0]
            shared = layer_shared_intermediate_range(rank, 6, layer)[1] - layer_shared_intermediate_range(rank, 6, layer)[0]
            PreparedGlm54Moe(
                SimpleNamespace(gate=gate),
                source,
                _weights(routed, shared),
                scratch,
                session=session,
                name=f"layer{layer}",
                workspace=workspace,
                num_valid_tokens=valid,
                combine_output=False,
                world_size=6,
            )

        shared = 256 if rank in (0, 3) else 384
        tensors = {name: norm for name in (
            "enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "shared_head.norm"
        )}
        tensors["eh_proj"] = SimpleNamespace(out_features=12288)
        weights = SimpleNamespace(
            config=Glm54Config(),
            shard=TensorParallelShard(rank, 6),
            host_embedding=False,
            embedding=source,
            head=SimpleNamespace(out_features=256),
            mtp=SimpleNamespace(
                mlp=_weights(384, shared),
                attention={},
                tensors=tensors,
                draft_head=None,
            ),
        )
        mtp = PreparedGlm54MTP(
            weights,
            SimpleNamespace(),
            DraftMetadata(1, 1, 1, "cpu"),
            mode="decode",
            session=session,
            name="mtp",
            workspace=workspace,
            scratch=MTPScratch.allocate(1, 6, 1, "decode", "cpu"),
        )
        assert mtp.moe._schedule_handle is None
        assert mtp.moe.concurrent_shared is not None

        entries = session._shared_expert_schedule_tuning._entries
        assert len(entries) == 75
        catalogs.append([
            (key, plan_sig)
            for key, plan_sig, _ in session._shared_expert_schedule_tuning._grouped_entries()
        ])

    assert all(catalog == catalogs[0] for catalog in catalogs)


def test_tp6_plan_fits_six_96gib_gpus():
    model = resolve("glm-5.4-nvfp4")
    gpus = tuple(_gpu(index, SM120_96G_BYTES, total_bytes=96 * GIB) for index in range(6))
    plan = planning.plan(model.recipe, model.checkpoint, gpus, parameters=model.recipe.parameters, reserve_bytes=0)
    assert plan.world_size == 6
    assert plan.fits
    assert 67 * GIB < plan.weights_bytes < 70 * GIB
    assert glm54_recipe._expert_scale_scratch_bytes(6) == 108 * MIB
    assert glm54_recipe._expert_scale_scratch_bytes(4) == 144 * MIB
    assert glm54_recipe._expert_scale_scratch_bytes(8) == 72 * MIB


@pytest.mark.parametrize(
    ("world_size", "rows", "expected_fused"),
    [
        (6, TP6_FUSED_REDUCE_MAX_ROWS, True),
        (6, TP6_FUSED_REDUCE_MAX_ROWS + 64, False),
        (4, TP6_FUSED_REDUCE_MAX_ROWS + 64, True),
    ],
)
@pytest.mark.parametrize("sparse", [True, False])
def test_tp6_decoder_fused_reduce_cutoff(monkeypatch, world_size, rows, expected_fused, sparse):
    class _Op:
        def __init__(self, *args, **kwargs):
            self.plan = None
            self.fused_addend = False

    for name in (
        "PreparedGlm54MLA",
        "PreparedGlm54Moe",
        "PreparedMLP",
        "PreparedAllReduce",
        "PreparedAllReduceAdd",
        "PreparedAllReduceRMSNorm",
    ):
        monkeypatch.setattr(glm54_decoder, name, lambda *args, **kwargs: _Op())
    monkeypatch.setattr(glm54_decoder.PreparedAllReduceRMSNorm, "fits", staticmethod(lambda *a, **k: True), raising=False)
    monkeypatch.setattr(glm54_decoder.PreparedAllReduceAdd, "fits", staticmethod(lambda *a, **k: True), raising=False)

    norm = torch.ones(6144, dtype=torch.bfloat16)
    module = SimpleNamespace(
        input_layernorm=SimpleNamespace(variance_epsilon=1e-5, weight=None),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-5, weight=None),
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(),
    )
    mlp_weights = (
        MoEWeights(
            router=torch.zeros((256, 6144), dtype=torch.bfloat16),
            correction=torch.zeros(256),
            experts=SimpleNamespace(num_experts=256, hidden_size=6144, intermediate_size=384),
            shared=MLPWeights(
                gate_up=torch.zeros((512, 6144), dtype=torch.bfloat16),
                down=torch.zeros((6144, 256), dtype=torch.bfloat16),
            ),
        )
        if sparse
        else MLPWeights(
            gate_up=torch.zeros((2 * (12288 // world_size), 6144), dtype=torch.bfloat16),
            down=torch.zeros((6144, 12288 // world_size), dtype=torch.bfloat16),
        )
    )
    layer_weights = LayerWeights(
        attention={},
        mlp=mlp_weights,
        input_layernorm=norm,
        post_attention_layernorm=norm,
    )
    scratch = LayerScratch.allocate(rows, world_size, "cpu", sparse=sparse, blocks=1, mode="decode")
    layer = PreparedGlm54DecoderLayer(
        module,
        layer_weights,
        scratch.residual,
        scratch,
        SimpleNamespace(),
        IndexMetadata.allocate(rows, 1, 1, "cpu"),
        mode="decode",
        runtime=object(),
        coordinator=None,
        session=SimpleNamespace(),
        name="layer",
        workspace=None,
        world_size=world_size,
    )
    assert layer.fused_attention_reduce is expected_fused
    assert layer.fused_mlp_reduce is expected_fused


@pytest.mark.parametrize(
    ("world_size", "rows", "expected_fused"),
    [
        (6, TP6_FUSED_REDUCE_MAX_ROWS, True),
        (6, TP6_FUSED_REDUCE_MAX_ROWS + 64, False),
        (4, TP6_FUSED_REDUCE_MAX_ROWS + 64, True),
    ],
)
def test_tp6_mtp_fused_reduce_cutoff(monkeypatch, world_size, rows, expected_fused):
    class _Op:
        def __init__(self, *args, **kwargs):
            self.plan = None
            self.fused_addend = False

    for name in (
        "PreparedEmbedding",
        "prepare_projection",
        "PreparedGlm54MLA",
        "PreparedGlm54Moe",
        "PreparedAllReduce",
        "PreparedAllReduceRMSNorm",
        "PreparedVocabularyProjection",
    ):
        monkeypatch.setattr(glm54_mtp, name, lambda *args, **kwargs: _Op())
    monkeypatch.setattr(glm54_mtp.PreparedAllReduceRMSNorm, "fits", staticmethod(lambda *a, **k: True), raising=False)

    norm = torch.ones(6144, dtype=torch.bfloat16)
    tensors = {
        k: norm for k in ("enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "shared_head.norm")
    }
    tensors["eh_proj"] = SimpleNamespace(out_features=12288)
    weights = SimpleNamespace(
        config=Glm54Config(),
        shard=TensorParallelShard(0, world_size),
        host_embedding=False,
        embedding=torch.zeros((1, 6144), dtype=torch.bfloat16),
        head=SimpleNamespace(out_features=256),
        mtp=SimpleNamespace(mlp=SimpleNamespace(), attention={}, tensors=tensors, draft_head=None),
    )
    mtp = PreparedGlm54MTP(
        weights,
        SimpleNamespace(),
        DraftMetadata(rows, 1, 1, "cpu"),
        mode="decode",
        session=SimpleNamespace(),
        name="mtp",
        workspace=None,
        runtime=object(),
        scratch=MTPScratch.allocate(rows, world_size, 1, "decode", "cpu"),
    )
    assert mtp.fused_attention_reduce is expected_fused
    assert mtp.fused_mlp_reduce is expected_fused


def test_tp6_prompt_logprobs_guard_and_device_count_message():
    model = resolve("glm-5.4-nvfp4")
    base = model.recipe.parameters
    prompt_lp_params = replace(base, prompt_logprobs=replace(base.prompt_logprobs, enabled=True))

    gpus_6 = tuple(_gpu(i, SM120_96G_BYTES, total_bytes=96 * GIB) for i in range(6))
    with pytest.raises(UsageError, match="prompt-logprobs.*TP6"):
        planning.plan(
            model.recipe,
            model.checkpoint,
            gpus_6,
            selected=tuple(range(6)),
            parameters=prompt_lp_params,
            reserve_bytes=0,
        )

    # On 8x96 GiB without explicit selection, --prompt-logprobs skips TP6 and selects TP8.
    gpus_8 = tuple(_gpu(i, SM120_96G_BYTES, total_bytes=96 * GIB) for i in range(8))
    plan_8 = planning.plan(
        model.recipe,
        model.checkpoint,
        gpus_8,
        parameters=prompt_lp_params,
        reserve_bytes=0,
    )
    assert plan_8.world_size == 8
    assert plan_8.fits

    with pytest.raises(ValueError, match="prompt-logprobs.*TP6"):
        glm54_bootstrap.PreparationConfig(parameters=prompt_lp_params, devices=tuple(range(6)))

    with pytest.raises(ValueError, match="one, two, four, six, or eight"):
        glm54_bootstrap.PreparationConfig(parameters=base, devices=(0, 1, 2, 3, 4))
