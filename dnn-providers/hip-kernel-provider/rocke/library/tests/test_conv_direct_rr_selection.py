# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A narrow 3x1 output is a selection preference of the sweep, not a validity
rule of the rr forward: the validator takes it (the kernel computes it), and the
sweep does not offer the plain rr binary for it (the unfold form serves it)."""

from __future__ import annotations

from benchmarks.common.direct_kernel_sweep import rr_narrow_output_reason
from kernels.common.conv_direct_fwd_rr_mfma import FwdRrMfmaSpec, fwd_rr_mfma_reason
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv.direct_variants import DIRECT_FWD_RR_MFMA


def _problem(W: int) -> DirectConvProblem:
    return DirectConvProblem(
        N=4, H=32, W=W, groups=1, cpg=128, kpg=128, KH=3, KW=1, PAD=1,
        pad_w=0, stride=1, dtype="bf16",
    )  # fmt: skip


def test_a_narrow_3x1_output_is_valid():
    assert fwd_rr_mfma_reason(FwdRrMfmaSpec(problem=_problem(W=8))) is None


def test_the_sweep_does_not_offer_plain_rr_for_a_narrow_output():
    narrow, wide = _problem(W=8), _problem(W=9)
    assert "idle" in rr_narrow_output_reason(DIRECT_FWD_RR_MFMA, narrow, {})
    assert rr_narrow_output_reason(DIRECT_FWD_RR_MFMA, narrow, {"unfold": True}) == ""
    assert rr_narrow_output_reason(DIRECT_FWD_RR_MFMA, wide, {}) == ""
    assert rr_narrow_output_reason("direct_fwd_flex_mfma", narrow, {}) == ""
