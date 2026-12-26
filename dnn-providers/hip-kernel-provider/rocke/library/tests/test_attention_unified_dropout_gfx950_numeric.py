# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dropout of the gfx950 unified tiled 2D kernel on the GPU: the mask bit for
bit, O and LSE (checks in ``_unified_dropout_gpu``) on the transposed 32x32
body and the 16x16 body with P in registers or read back from LDS, for the
Philox mask and the explicit mask tensor.
"""

from __future__ import annotations

import pytest
from rocke.tests.gpu import current_device_arch_in

from ._unified_dropout_gpu import (
    Case,
    MaskCase,
    check_bias_with_dropout,
    check_explicit_mask,
    check_mask,
    check_output_and_lse,
)

pytestmark = pytest.mark.gpu

_ARCH = "gfx950"


@pytest.fixture
def gfx950():
    current_device_arch_in((_ARCH,), "the gfx950 tiled 2D dropout kernels")


# V = identity: non-causal, every kv_len <= head_size.
_MASK_CASES = [
    Case("t32_llvm", (300, 40, 260), (128, 100, 128), False, "bf16", 128, "t32", 0.5, "value", "llvm"),
    Case("t32_hipcc", (300, 40, 260), (128, 100, 128), False, "bf16", 128, "t32", 0.5, "device", "hipcc"),
    Case("regpv", (200, 33, 77), (128, 77, 120), False, "bf16", 128, "regpv", 0.5, "mixed"),
    Case("plds_fp16", (200, 33, 77), (128, 77, 120), False, "fp16", 128, "plds", 0.5, "value"),
]  # fmt: skip
_OUTPUT_CASES = [
    Case("t32_causal", (300, 77, 513), (300, 500, 600), True, "bf16", 128, "t32", 0.1, "device"),
    Case("regpv", (200, 33, 128), (256, 700, 128), False, "bf16", 128, "regpv", 0.5, "mixed"),
    Case("plds_fp16_d64_causal", (64, 5, 90), (64, 90, 200), True, "fp16", 64, "plds", 0.3, "value"),
]  # fmt: skip

# Explicit mask; max kv_len % 4 != 0 in most cases (the last 4-key run of a row
# crosses Skv); broadcast = (sequence, head). A window takes the transposed body
# only for one long sequence, and never the register-PV body.
_EXPLICIT_CASES = [
    MaskCase("t32_binary_causal", (300, 77, 513), (300, 500, 603), "bf16", 128, "t32", "binary", "value", right_bound=0),
    MaskCase("t32_real_bcast_bh", (300, 40, 260), (128, 100, 203), "bf16", 128, "t32", "real", "device", broadcast=(True, True)),
    MaskCase("t32_window_causal_padded", (2000,), (2003,), "bf16", 128, "t32", "real", "value", right_bound=0, sliding_window=96, row_pad=5),
    MaskCase("t32_hipcc_bcast_h", (300, 40, 260), (128, 100, 127), "bf16", 128, "t32", "binary", "device", broadcast=(False, True), compile_backend="hipcc"),
    MaskCase("regpv_real", (200, 33, 128), (256, 701, 128), "bf16", 128, "regpv", "real", "value"),
    MaskCase("regpv_binary_causal_bcast_b", (200, 33, 77), (256, 77, 203), "bf16", 128, "regpv", "binary", "device", broadcast=(True, False), right_bound=0),
    MaskCase("plds_window_padded", (200, 33, 128), (256, 301, 128), "bf16", 128, "plds", "real", "device", sliding_window=64, row_pad=3),
    MaskCase("plds_fp16_d64_causal", (64, 5, 90), (64, 90, 201), "fp16", 64, "plds", "real", "device", right_bound=0),
    MaskCase("plds_fp16_window_bcast_bh", (100, 33, 77), (128, 77, 122), "fp16", 128, "plds", "binary", "value", broadcast=(True, True), right_bound=0, sliding_window=48),
]  # fmt: skip


def _ids(cases):
    return [pytest.param(c, id=c.name) for c in cases]


@pytest.mark.parametrize("case", _ids(_MASK_CASES))
def test_mask_bit_exact(gfx950, case):
    check_mask(case, _ARCH)


@pytest.mark.parametrize("case", _ids(_OUTPUT_CASES))
def test_output_and_lse(gfx950, case):
    check_output_and_lse(case, _ARCH)


@pytest.mark.parametrize("case", _ids(_EXPLICIT_CASES))
def test_explicit_mask(gfx950, case):
    check_explicit_mask(case, _ARCH)


# Bias with dropout on the bodies that add a bias (the register-PV body has no bias
# score site: a bias problem goes to the LDS body). (case, explicit mask, head
# broadcast bias).
_BIAS_CASES = [
    (Case("t32_causal", (300, 77, 260), (300, 200, 303), True, "bf16", 128, "t32", 0.3, "device"), False, False),
    (Case("t32_mask", (300, 40, 260), (128, 100, 203), False, "bf16", 128, "t32", 0.0, "value"), True, True),
    (Case("plds_fp16_d64", (64, 5, 90), (64, 90, 201), False, "fp16", 64, "plds", 0.2, "mixed"), False, True),
    (Case("plds_mask_causal", (200, 33, 128), (256, 301, 128), True, "bf16", 128, "plds", 0.0, "device"), True, False),
]  # fmt: skip


@pytest.mark.parametrize(
    "case, explicit, bcast_head",
    [pytest.param(*c, id=c[0].name) for c in _BIAS_CASES],
)
def test_bias_with_dropout(gfx950, case, explicit, bcast_head):
    check_bias_with_dropout(case, _ARCH, explicit=explicit, bcast_head=bcast_head)
