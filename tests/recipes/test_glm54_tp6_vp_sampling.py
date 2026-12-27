# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for GLM-5.4 TP6 vocabulary-parallel sampling (Round 2 Phase 5)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import PreparedRowMajorSmP2PAllGather
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary_sampling import _make_exchange
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.glm54.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.glm54.recipe import RECIPE
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from tests.recipes.test_glm54_recipe import GIB, SM120_96G_BYTES, _gpu


class _FakeSmP2PRuntime:
    """Minimal stand-in for PCIeSmP2PAllGather exercising PreparedRowMajorSmP2PAllGather on CPU."""

    def __init__(self, world_size: int = 6):
        self.world_size = world_size
        self.calls: list[tuple[tuple[int, ...], torch.dtype]] = []


class _FakeInnerAllGather:
    """Deterministic rank-major gather: fills rank r's slice with source + (r + 1) * 100."""

    def __init__(self, source, output, *, runtime, session, coordinator, name, dependencies=(), has_gate=False):
        assert has_gate is False, "SM-P2P inner gather must never receive has_gate=True"
        assert tuple(output.shape) == (runtime.world_size, *source.shape)
        self.runtime = runtime
        self.output = output
        self.plan = object()
        self._functional = False
        self._shape = tuple(output.shape)
        self._dtype = output.dtype

    def functional(self, *, session):
        del session
        self._functional = True
        self.output = None
        return self

    def _fill(self, source, dst):
        self.runtime.calls.append((tuple(source.shape), source.dtype))
        for r in range(self.runtime.world_size):
            dst[r].copy_(source + (r + 1) * 100)
        return dst

    def __call__(self, source, output=None, *, dependencies=()):
        del dependencies
        dst = output if output is not None else self.output
        if dst is None:
            dst = torch.empty(self._shape, dtype=self._dtype, device=source.device)
        return self._fill(source, dst)

    def run_eager(self, source, output=None):
        return self(source, output=output)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_gate", [False, True])
def test_row_major_sm_p2p_all_gather_bound_and_functional(monkeypatch, dtype, has_gate):
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: isinstance(rt, _FakeSmP2PRuntime))
    monkeypatch.setattr(collectives, "PreparedAllGather", _FakeInnerAllGather)

    world, rows, cols = 6, 4, 8
    rt = _FakeSmP2PRuntime(world_size=world)
    src = torch.arange(rows * cols, dtype=dtype).reshape(rows, cols)
    out = torch.zeros((rows, world * cols), dtype=dtype)

    op = PreparedRowMajorSmP2PAllGather(
        src,
        out,
        runtime=rt,
        session=None,
        coordinator=None,
        name="vp.test",
        has_gate=has_gate,
    )
    gate = torch.ones((1,), dtype=torch.int32)
    bound_res = op(src, gate=gate)
    assert bound_res is out
    for r in range(world):
        expected = src + (r + 1) * 100
        assert torch.equal(bound_res[:, r * cols : (r + 1) * cols], expected)

    op.functional(session=None)
    func_res = op(src, gate=gate)
    assert func_res.shape == (rows, world * cols)
    assert func_res.is_contiguous()
    for r in range(world):
        expected = src + (r + 1) * 100
        assert torch.equal(func_res[:, r * cols : (r + 1) * cols], expected)

    explicit = torch.zeros((rows, world * cols), dtype=dtype)
    explicit_res = op(src, output=explicit, gate=gate)
    assert explicit_res is explicit
    assert torch.equal(explicit_res, func_res)


def test_make_exchange_selects_row_major_sm_p2p(monkeypatch):
    monkeypatch.setattr(collectives, "_sm_p2p_all_gather", lambda rt: isinstance(rt, _FakeSmP2PRuntime))
    monkeypatch.setattr(collectives, "PreparedAllGather", _FakeInnerAllGather)

    import hyperflare_recipes.components.vocabulary_sampling as vs

    monkeypatch.setattr(vs, "_sm_p2p_all_gather", lambda rt: isinstance(rt, _FakeSmP2PRuntime))
    rt = _FakeSmP2PRuntime(world_size=6)
    src = torch.zeros((8, 32), dtype=torch.float32)
    dst = torch.zeros((8, 6 * 32), dtype=torch.float32)
    ex = _make_exchange(src, dst, runtime=rt, session=None, coordinator=None, name="vp.ex", has_gate=True)
    assert isinstance(ex, PreparedRowMajorSmP2PAllGather)


def test_glm54_vp_sampling_parameter_validation_and_planning():
    model = resolve("glm-5.4-nvfp4")
    gpus6 = tuple(_gpu(i, SM120_96G_BYTES, total_bytes=96 * GIB) for i in range(6))

    # Accepts TP6 with positive learned draft depth.
    params_ok = replace(
        RECIPE.parameters,
        vocabulary_parallel_sampling=True,
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=128),
    )
    planned = planning.plan(
        model.recipe,
        model.checkpoint,
        gpus6,
        selected=tuple(range(6)),
        parameters=params_ok,
        reserve_bytes=0,
    )
    assert planned.world_size == 6
    assert planned.parameters.vocabulary_parallel_sampling is True
    assert planned.parameters.to_dict()["speculation"]["vocabulary_parallel_sampling"] is True

    # Rejects without speculation.
    params_no_spec = replace(RECIPE.parameters.without_speculation(), vocabulary_parallel_sampling=True)
    ctx6 = ParameterContext(gpus=gpus6, world_size=6, explicit_flags=frozenset({"--vocabulary-parallel-sampling"}))
    with pytest.raises(UsageError, match="positive learned draft depth"):
        params_no_spec.validate(ctx6)

    # Rejects world_size == 1.
    ctx1 = ParameterContext(gpus=gpus6[:1], world_size=1, explicit_flags=frozenset({"--vocabulary-parallel-sampling"}))
    with pytest.raises(UsageError, match="world_size > 1"):
        params_ok.validate(ctx1)

    # without_speculation clears vocabulary_parallel_sampling.
    cleared = params_ok.without_speculation()
    assert cleared.vocabulary_parallel_sampling is False
    assert all(k != "speculation.vocabulary_parallel_sampling" for k, _, _ in cleared.manifest_parameters(ctx6))

    # PreparationConfig enforces matching invariants.
    with pytest.raises(ValueError, match="positive learned draft depth"):
        PreparationConfig(parameters=params_no_spec, devices=(0, 1, 2, 3, 4, 5), context=4096)
    with pytest.raises(ValueError, match="world_size > 1"):
        PreparationConfig(parameters=params_ok, devices=(0,), context=4096)
    cfg = PreparationConfig(parameters=params_ok, devices=(0, 1, 2, 3, 4, 5), context=4096)
    assert cfg.vocabulary_parallel_sampling is True


def test_tp6_uniform_padded_vocab_shard_satisfies_vp_logprobs_contract():
    vocab = 154_880
    world = 6
    widths = []
    offsets = []
    for rank in range(world):
        start, end = TensorParallelShard(rank, world).padded_partition(vocab, alignment=64)
        widths.append(end - start)
        offsets.append(start)
    assert len(set(widths)) == 1
    local = widths[0]
    assert local == 25_856
    assert offsets == [r * local for r in range(world)]
    assert world * local >= vocab
    assert (world - 1) * local < vocab
    # Rank 5 owns [129280, 154880) with 256 tail padding rows [154880, 155136).
    assert offsets[5] == 129_280
    assert offsets[5] + local - vocab == 256


def test_warmup_filter_scores_is_noop_on_cpu_and_validates_contract():
    from hyperflare_recipes.components.vocabulary_filter import warmup_filter_scores

    b, w, local, world, vocab, cap = 4, 4, 512, 6, 3000, 8
    rows = b * w
    scores = torch.zeros((b, w, local), dtype=torch.float32)
    partials = torch.zeros((rows, 5, 2), dtype=torch.float32)
    records = torch.zeros((rows, world * 32), dtype=torch.float32)
    slots = torch.zeros((b,), dtype=torch.int32)
    params = torch.zeros((cap, 6), dtype=torch.float32)
    top_k = torch.zeros((cap,), dtype=torch.int32)
    # CPU tensors return cleanly without attempting CUDA Triton compilation.
    warmup_filter_scores(
        scores, None, partials, records, slots, params, top_k, width=w, vocabulary=vocab, world=world, block=256
    )
