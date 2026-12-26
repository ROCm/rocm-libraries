# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Sliding-window and sink prefill defaults on gfx942.

GQA sliding-window prefill without sinks (head size 64 with windows up to 4096,
head size 128 up to 512) runs the transposed-x8 body with the conflict-free V
store and the depth-2 sliced-K ring. Sink prefill runs the transposed-x8 body
with the scalar softmax state, on the ring above 2^21 query elements (rows x
query heads x head size) and on two warps at or below it.

The routing assertions run on CPU and pin each case to its cohort's body; the
numeric ones need a gfx942 GPU, launch on ``rocke.runtime`` device arrays and
compare against the FP64 numpy paged reference.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from builders.common.attention_spec_builder import _tiled_spec_from_problem
from builders.gfx950.attention.prefill.unified_attention_cases import Scenario
from kernels.common import attention_unified as au
from kernels.common.attention_unified import UnifiedAttentionProblem
from rocke.tests.gpu import current_device_arch_in

from ._attention_paged_cases import case_reference, make_inputs, run_case

# (name, sequences, head_size, num_query_heads, num_kv_heads, block_size, dtype,
#  window, sinks, ring)
_CASES = [
    # Sinks at the ring threshold (512 x 64 x 64 = 2^21) stay on two warps.
    ("d64_bf16_sinks_two_warp", [(512, 512)], 64, 64, 8, 64, "bf16", 0, True, False),
    ("d64_bf16_sinks_ring", [(1024, 1024)], 64, 64, 8, 64, "bf16", 0, True, True),
    ("d128_fp16_sinks_two_warp", [(128, 128)], 128, 128, 8, 64, "fp16", 0, True, False),
    (
        "d128_bf16_w128_sinks_ring",
        [(1024, 1024)],
        128,
        128,
        8,
        32,
        "bf16",
        128,
        True,
        True,
    ),
    (
        "d64_fp16_w256_sinks_bs16",
        [(2048, 2048)],
        64,
        64,
        8,
        16,
        "fp16",
        256,
        True,
        True,
    ),
    ("d128_bf16_sinks_b4", [(512, 512)] * 4, 128, 128, 8, 64, "bf16", 0, True, True),
    (
        "d64_bf16_sinks_ragged_b3",
        [(300, 300), (77, 640), (513, 513)],
        64,
        64,
        8,
        16,
        "bf16",
        0,
        True,
        True,
    ),
    # Window ring without sinks.
    ("d64_fp16_w256_bs16", [(2048, 2048)], 64, 64, 8, 16, "fp16", 256, False, True),
    ("d64_bf16_w4096", [(4096, 4096)], 64, 32, 8, 32, "bf16", 4096, False, True),
    ("d128_bf16_w512_bs32", [(1024, 1024)], 128, 32, 8, 32, "bf16", 512, False, True),
    (
        "d128_fp16_w128_ragged_b3",
        [(300, 300), (77, 640), (513, 513)],
        128,
        32,
        8,
        64,
        "fp16",
        128,
        False,
        True,
    ),
]


def _problem(seqs, d, hq, hkv, bs, dtype, window, sinks) -> UnifiedAttentionProblem:
    return UnifiedAttentionProblem(
        total_q=sum(q for q, _ in seqs),
        num_seqs=len(seqs),
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        max_seqlen_q=max(q for q, _ in seqs),
        max_seqlen_k=max(k for _, k in seqs),
        dtype=dtype,
        sliding_window=window,
        use_sinks=sinks,
    )


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c[0])
def test_routes_to_the_cohort_body(case):
    _, seqs, d, hq, hkv, bs, dtype, window, sinks, ring = case
    problem = _problem(seqs, d, hq, hkv, bs, dtype, window, sinks)
    if sinks:
        assert au._gfx942_sink_prefill(problem, "gfx942")
        assert au._gfx942_sink_ring(problem) == ring
    else:
        assert au._gfx942_window_ring_prefill(problem, "gfx942")
    spec = _tiled_spec_from_problem(problem, "gfx942")
    assert spec.use_mfma_32x32x8 and spec.use_transposed_qk_32x32
    assert spec.use_k_sliced_ring == ring
    if ring:
        assert (spec.ring_depth, spec.k_slice_hd) == (2, 32)
        assert spec.use_conflict_free_v_store
    if sinks:
        assert spec.use_transposed_scalar_state


@pytest.mark.gpu
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c[0])
def test_matches_reference(case):
    """The production route (``backend="auto"``) from empty launch caches, so the
    kernel it builds is the case's own."""
    current_device_arch_in(("gfx942",), "the gfx942 window and sink cohorts")
    name, seqs, d, hq, hkv, bs, dtype, window, sinks, ring = case
    scenario = Scenario(
        name=name,
        seq_lens=seqs,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        dtype=dtype,
        sliding_window=window or None,
        use_sinks=sinks,
        num_blocks=sum(-(-k // bs) for _, k in seqs) + 8,
    )
    inputs = make_inputs(scenario)
    with mock.patch.dict(au._ATTN_TILED_CACHE, clear=True), mock.patch.dict(
        au._ATTN_3D_TILED_CACHE, clear=True
    ):
        out = run_case(scenario, inputs, "auto")
        names = {kernel_name for _, kernel_name in au._ATTN_TILED_CACHE.values()}
        assert not au._ATTN_3D_TILED_CACHE and len(names) == 1, names
    assert ("ksring" in names.pop()) == ring
    assert not np.isnan(out).any(), "NaN in kernel output"
    err = float(np.abs(out - case_reference(scenario, inputs)).max())
    tol = 2e-2 if dtype == "fp16" else 4e-2
    assert err < tol, f"{name}: max_abs={err:.3e}"
