# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The carried direct kernels move to an image (or a split-C slab) in 64 bits.

The rr forward, the flex forward's split-C slabs and the tiled wgrad's L64
segments rebase a buffer descriptor with ``global_ptr_offset(ptr, n * bytes)``:
``bytes`` (one image, one slab) is an i32 product, which the kernel's validator
bounds to the i32 buffer range and the run side re-checks on the real problem
(``direct_spec_for_problem``), but ``n * bytes`` reaches past 2^31 once the
batch does. Each such offset must be an i64 multiply of two zero-extended i32
values, never an i32 product widened afterwards. CPU only: the specs are built
for problems whose tensors exceed 2^31 bytes and their IR is inspected.
"""

from __future__ import annotations

import pytest

from kernels.common.conv_direct_fwd_flex_mfma import build_fwd_flex_mfma
from kernels.common.conv_direct_fwd_rr_mfma import build_fwd_rr_mfma
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_tiled import build_direct_wgrad_tiled
from kernels.conv.direct_variants import direct_spec_for_problem

from ._dense_ir_integer_walk import walk_ops

_I32_MAX = (1 << 31) - 1

# A batch whose input / output tensors pass 2^31 bytes; each image is small.
_WIDE = DirectConvProblem(
    N=2048, H=56, W=56, groups=1, cpg=256, kpg=256, KH=3, KW=3, PAD=1, stride=1,
    dtype="bf16",
)  # fmt: skip
# The rr unfold forward of a width-1 layer: a tile spans 32 images, and the
# image offset n * img is past 2^31 once the batch is.
_WIDE_UNFOLD = DirectConvProblem(
    N=4096, H=4096, W=1, groups=1, cpg=128, kpg=128, KH=3, KW=1, PAD=1, pad_w=0,
    stride=1, dtype="bf16",
)  # fmt: skip
# The flex split-C workspace must fit the i32 byte-count kernarg as a whole,
# so its slab offsets stay below 2^31; the widening is still checked.
_FLEX = DirectConvProblem(
    N=64, H=56, W=56, groups=1, cpg=256, kpg=256, KH=3, KW=3, PAD=1, stride=1,
    dtype="bf16",
)  # fmt: skip

_CASES = [
    ("direct_fwd_rr_mfma", _WIDE, {}, build_fwd_rr_mfma, True),
    (
        "direct_fwd_rr_mfma_unfold",
        _WIDE_UNFOLD,
        {"unfold": True},
        build_fwd_rr_mfma,
        True,
    ),
    ("direct_wgrad_tiled", _WIDE, {"l64": True}, build_direct_wgrad_tiled, True),
    (
        "direct_fwd_flex_mfma",
        _FLEX,
        {"bk": 256, "split_c": 2},
        build_fwd_flex_mfma,
        False,
    ),
    # The cs 2 / cs 4 chunk sweeps rebase their split-C slabs on their own paths.
    (
        "direct_fwd_flex_mfma_cs2",
        _FLEX,
        {"bk": 256, "bx": 128, "cs": 2, "split_c": 2},
        build_fwd_flex_mfma,
        False,
    ),
    (
        "direct_fwd_flex_mfma_cs4",
        _FLEX,
        {"bk": 128, "bx": 128, "cs": 4, "split_c": 2},
        build_fwd_flex_mfma,
        False,
    ),
]


def _type_name(v) -> str:
    return str(v.type)


@pytest.mark.parametrize(
    "variant, problem, knobs, build, wide", _CASES, ids=[c[0] for c in _CASES]
)
def test_rebased_offsets_multiply_in_64_bits(variant, problem, knobs, build, wide):
    tensor_bytes = problem.N * problem.H * problem.W * problem.total_c * 2
    assert (tensor_bytes > _I32_MAX) == wide
    kernel_variant = variant
    for case_suffix in ("_unfold", "_cs2", "_cs4"):
        kernel_variant = kernel_variant.removesuffix(case_suffix)
    spec, why = direct_spec_for_problem(kernel_variant, problem, knobs, "gfx950")
    assert spec is not None, why
    kernel = build(spec, arch="gfx950")
    rebases = [
        op for op in walk_ops(kernel.body) if op.name == "tile.global_ptr_offset"
    ]
    assert rebases, f"{variant}: no global_ptr_offset"
    for op in rebases:
        off = op.operands[1]
        assert _type_name(off) == "i64", (variant, off.name, _type_name(off))
        assert off.op is not None and off.op.name == "arith.mul", (variant, off.name)
        for factor in off.op.operands:
            assert factor.op is not None and factor.op.name == "arith.zext", (
                variant,
                off.name,
                factor.name,
            )
            assert _type_name(factor.op.operands[0]) == "i32", (variant, factor.name)


def test_rr_unfold_refuses_32_output_images_past_i32():
    """The unfold store range ``ncol * img_d`` is an i32 product over up to 32
    output images, so a layer whose one output image fits but 32 do not is
    refused (32 input images are bounded the same way)."""
    from kernels.common.conv_direct_fwd_rr_mfma import fwd_rr_mfma_reason

    problem = DirectConvProblem(
        N=64, H=65536, W=1, groups=1, cpg=128, kpg=1024, KH=3, KW=1, PAD=1,
        pad_w=0, stride=1, dtype="bf16",
    )  # fmt: skip
    assert 2 * problem.Ho * problem.Wo * problem.total_k <= _I32_MAX
    assert 32 * 2 * problem.Ho * problem.Wo * problem.total_k > _I32_MAX
    spec, why = direct_spec_for_problem(
        "direct_fwd_rr_mfma", problem, {"unfold": True}, "gfx950"
    )
    assert spec is None
    assert "32 output images exceed the i32 buffer range" in why
    from kernels.common.conv_direct_fwd_rr_mfma import FwdRrMfmaSpec

    assert fwd_rr_mfma_reason(FwdRrMfmaSpec(problem=problem, unfold=True)) == (
        "unfold: 32 output images exceed the i32 buffer range"
    )
