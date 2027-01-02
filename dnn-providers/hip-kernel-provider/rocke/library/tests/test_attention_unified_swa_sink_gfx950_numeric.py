# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Sliding-window and sink prefill on the gfx950 single-batch transposed combo.

Single-sequence D64/D128 prefill with a sliding window and/or attention sinks
routes to the transposed 32x32 combo. Sinks seed the per-row running max, which
only the scalar-state layout maps to the right rows, so every sink request takes
it. D64 windows with little work (query rows x query heads <= 2^15) take the
narrow 16x16 body instead.

The routing assertions run on CPU; the numeric ones need a gfx950 GPU, launch on
``rocke.runtime`` device arrays and compare against the FP64 numpy paged
reference.
"""

from __future__ import annotations

import numpy as np
import pytest
from builders.common.attention_spec_builder import _tiled_spec_from_problem
from builders.gfx950.attention.prefill.unified_attention_cases import Scenario
from kernels.common.attention_unified import UnifiedAttentionProblem
from rocke.tests.gpu import current_device_arch_in

from ._attention_paged_cases import case_reference, make_inputs, run_case

# (name, head_size, seq_len, num_query_heads, num_kv_heads, block_size, dtype,
#  window, sinks)
_CASES = [
    ("d128_fp16_w128_sinks", 128, 1024, 64, 8, 64, "fp16", 128, True),
    ("d128_bf16_w256_sinks", 128, 1024, 64, 8, 64, "bf16", 256, True),
    ("d128_bf16_w512_bs16", 128, 1024, 32, 8, 16, "bf16", 512, False),
    ("d128_fp16_w512_bs32", 128, 1024, 32, 8, 32, "fp16", 512, False),
    ("d128_bf16_sinks", 128, 512, 64, 8, 64, "bf16", 0, True),
    ("d64_bf16_w128_sinks", 64, 2048, 64, 8, 64, "bf16", 128, True),
    ("d64_bf16_w128_sinks_short", 64, 512, 64, 8, 64, "bf16", 128, True),
    ("d64_fp16_w256", 64, 512, 64, 8, 64, "fp16", 256, False),
    ("d64_bf16_sinks", 64, 2048, 64, 8, 64, "bf16", 0, True),
    ("d64_bf16_sinks_small", 64, 512, 64, 8, 64, "bf16", 0, True),
]

# D64 small-work windows: two narrow warps on the 64-key tile.
_NARROW = {"d64_bf16_w128_sinks_short", "d64_fp16_w256"}
# D64 small-work sinks without a window: one warp, waves_per_eu 4.
_SINK_SMALL = {"d64_bf16_sinks_small"}


def _problem(d, seq, hq, hkv, bs, dtype, window, sinks) -> UnifiedAttentionProblem:
    return UnifiedAttentionProblem(
        total_q=seq,
        num_seqs=1,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        max_seqlen_q=seq,
        max_seqlen_k=seq,
        dtype=dtype,
        sliding_window=window,
        use_sinks=sinks,
    )


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c[0])
def test_routes_to_transposed_combo(case):
    name, d, seq, hq, hkv, bs, dtype, window, sinks = case
    spec = _tiled_spec_from_problem(
        _problem(d, seq, hq, hkv, bs, dtype, window, sinks), "gfx950"
    )
    if name in _NARROW:
        assert not spec.use_mfma_32x32 and not spec.use_transposed_qk_32x32
        assert (spec.num_warps, spec.block_m_per_warp, spec.tile_size) == (2, 16, 64)
        return
    assert spec.use_mfma_32x32 and spec.use_transposed_qk_32x32
    assert spec.block_m_per_warp == 32
    if name in _SINK_SMALL:
        assert (spec.num_warps, spec.waves_per_eu) == (1, 4)
        assert not spec.use_v_double_buffer
    if window and d == 128:
        assert spec.tile_size == 64
    if sinks:
        assert spec.use_transposed_scalar_state


@pytest.mark.gpu
@pytest.mark.parametrize("path", ["2d", "auto"])
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c[0])
def test_matches_reference(case, path):
    current_device_arch_in(("gfx950",), "the gfx950 transposed combo")
    name, d, seq, hq, hkv, bs, dtype, window, sinks = case
    scenario = Scenario(
        name=name,
        seq_lens=[(seq, seq)],
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        dtype=dtype,
        sliding_window=window or None,
        use_sinks=sinks,
        num_blocks=seq // bs + 8,
    )
    inputs = make_inputs(scenario)
    out = run_case(scenario, inputs, path)
    assert not np.isnan(out).any(), "NaN in kernel output"
    err = float(np.abs(out - case_reference(scenario, inputs)).max())
    tol = 2e-2 if dtype == "fp16" else 4e-2
    assert err < tol, f"{name}/{path}: max_abs={err:.3e}"


# Multi-batch sinks without a window: (name, sequences, head_size, num_query_heads,
# num_kv_heads, dtype). Four warps on the 64-key tile with the invariant hoist and
# the mode-2 softmax/MFMA interleave.
_MULTIBATCH = [
    ("mb_d128_bf16_sinks_b4", [(512, 512)] * 4, 128, 128, 8, "bf16"),
    ("mb_d64_fp16_sinks_b4", [(512, 512)] * 4, 64, 64, 8, "fp16"),
    (
        "mb_d128_fp16_sinks_ragged_b3",
        [(300, 300), (257, 640), (513, 513)],
        128,
        64,
        8,
        "fp16",
    ),
]


def _multibatch_problem(seqs, d, hq, hkv, dtype) -> UnifiedAttentionProblem:
    return UnifiedAttentionProblem(
        total_q=sum(q for q, _ in seqs),
        num_seqs=len(seqs),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=64,
        max_seqlen_q=max(q for q, _ in seqs),
        max_seqlen_k=max(k for _, k in seqs),
        dtype=dtype,
        use_sinks=True,
    )


@pytest.mark.parametrize("case", _MULTIBATCH, ids=lambda c: c[0])
def test_multibatch_sinks_route_to_their_cohort(case):
    from kernels.common import attention_unified as au

    _, seqs, d, hq, hkv, dtype = case
    problem = _multibatch_problem(seqs, d, hq, hkv, dtype)
    assert au._gfx950_multibatch_sink_prefill(problem, "gfx950")
    spec = _tiled_spec_from_problem(problem, "gfx950")
    assert spec.use_mfma_32x32 and spec.use_transposed_qk_32x32
    assert spec.use_transposed_scalar_state and spec.use_transposed_invariant_hoist
    assert (spec.num_warps, spec.tile_size) == (4, 64)
    assert spec.use_softmax_mfma_interleave and spec.softmax_interleave_mode == 2


@pytest.mark.gpu
@pytest.mark.parametrize("path", ["2d", "auto"])
@pytest.mark.parametrize("case", _MULTIBATCH, ids=lambda c: c[0])
def test_multibatch_sinks_match_reference(case, path):
    current_device_arch_in(("gfx950",), "the gfx950 multi-batch sink cohort")
    name, seqs, d, hq, hkv, dtype = case
    scenario = Scenario(
        name=name,
        seq_lens=seqs,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=64,
        dtype=dtype,
        use_sinks=True,
        num_blocks=sum(-(-k // 64) for _, k in seqs) + 8,
    )
    inputs = make_inputs(scenario)
    out = run_case(scenario, inputs, path)
    assert not np.isnan(out).any(), "NaN in kernel output"
    err = float(np.abs(out - case_reference(scenario, inputs)).max())
    tol = 2e-2 if dtype == "fp16" else 4e-2
    assert err < tol, f"{name}/{path}: max_abs={err:.3e}"
