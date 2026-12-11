# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 f16/bf16 cshuffle GEMM tiles that fit only with the aliased C staging,
run on gfx950 hardware.

``gemm.cshuffle_lds_aliased`` in the gfx950 arch data charges a cshuffle
kernel ``max(A/B, C)`` bytes of LDS instead of ``A/B + C``, because the pool
packer places the C staging tile over the A/B bytes. The tiles below are the
ones that flag admits: each is rejected with the summed budget
(``cshuffle_no_alias``). Each runs a multi-tile, multi-K-step problem, so C
staging reuses A/B bytes that every K step has read, against a float64
reference on the rounded operands.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from rocke.instances.common.gemm_universal import (
    DataSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    is_valid_spec,
)
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.numeric.compare import assert_within_tolerance
from rocke.numeric.tolerance import sum_of_products_tolerance
from rocke.tests.arch_marks import arch_specific
from rocke.tests.engines import available_builder_engines
from rocke.tests.gpu import current_device_arch_in
from rocke.tests.universal_gemm import launch_universal_gemm, lower_universal_gemm

pytestmark = pytest.mark.gpu


def _aliased_spec(tile, warp_tile, pipeline, dtype):
    tile_m, tile_n, tile_k, warp_m, warp_n = tile
    return UniversalGemmSpec(
        name="cshuffle_aliased",
        tile=TileSpec(tile_m, tile_n, tile_k, warp_m, warp_n, 1, *warp_tile),
        trait=TraitSpec(pipeline=pipeline, epilogue="cshuffle"),
        data=DataSpec(dtype, dtype, dtype, "fp32"),
    )


def _operands(dtype, rows, cols, rng):
    """A ``rows x cols`` operand in ``dtype`` storage and its float64 values."""
    values = rng.standard_normal((rows, cols)).astype(np.float32)
    if dtype == "bf16":
        stored = f32_to_bf16(values)
        return stored, bf16_to_f32(stored).astype(np.float64)
    stored = values.astype(np.float16)
    return stored, stored.astype(np.float64)


# The 16 (tile_m, tile_n, tile_k) shapes the flag admitted, for fp16 and bf16 on
# gfx950, over tile sizes 16 to 512 and 1, 2 or 4 warps a side when the flag was
# set; each case asserts that only the aliased budget admits it. The dtypes,
# pipelines and warp tiles alternate across the cases.
@arch_specific(
    ("gfx950",),
    reason="gemm.cshuffle_lds_aliased is set for gfx950; the tiles it admits run there",
)
@pytest.mark.parametrize(
    "tile, warp_tile, pipeline, dtype",
    [
        ((32, 128, 512, 1, 2), (32, 32, 16), "compv4", "fp16"),
        ((32, 512, 128, 1, 2), (16, 16, 32), "compv4", "bf16"),
        ((64, 256, 256, 2, 2), (16, 16, 16), "compv3", "fp16"),
        ((64, 512, 128, 1, 2), (32, 32, 8), "compv3", "bf16"),
        ((128, 32, 512, 2, 1), (32, 32, 16), "compv4", "fp16"),
        ((128, 512, 32, 2, 2), (16, 16, 32), "compv4", "bf16"),
        ((128, 512, 64, 2, 2), (16, 16, 16), "compv3", "fp16"),
        ((128, 512, 128, 2, 2), (32, 32, 8), "compv3", "bf16"),
        ((256, 64, 256, 1, 2), (32, 32, 16), "compv4", "fp16"),
        ((256, 256, 64, 2, 2), (16, 16, 32), "compv4", "bf16"),
        ((256, 256, 128, 2, 2), (16, 16, 16), "compv3", "fp16"),
        ((512, 32, 128, 2, 1), (32, 32, 8), "compv3", "bf16"),
        ((512, 64, 128, 1, 2), (32, 32, 16), "compv4", "fp16"),
        ((512, 128, 32, 2, 2), (16, 16, 32), "compv4", "bf16"),
        ((512, 128, 64, 2, 2), (16, 16, 16), "compv3", "fp16"),
        ((512, 128, 128, 2, 2), (32, 32, 8), "compv3", "bf16"),
    ],
)
def test_gfx950_gemm_cshuffle_aliased_numeric(tile, warp_tile, pipeline, dtype):
    spec = _aliased_spec(tile, warp_tile, pipeline, dtype)
    assert is_valid_spec(spec, arch="gfx950") == (True, "ok")
    summed = dataclasses.replace(
        spec, trait=dataclasses.replace(spec.trait, cshuffle_no_alias=True)
    )
    admitted, reason = is_valid_spec(summed, arch="gfx950")
    assert not admitted and reason.startswith("LDS budget"), reason

    arch = current_device_arch_in(("gfx950",))
    tile_m, tile_n, tile_k = tile[:3]
    m, n, k = 2 * tile_m, 3 * tile_n, 4 * tile_k
    rng = np.random.default_rng(tile_m + 7 * tile_n + 13 * tile_k)
    a, a64 = _operands(dtype, m, k, rng)
    bt, bt64 = _operands(dtype, n, k, rng)
    expected = a64 @ bt64.T
    tolerance = sum_of_products_tolerance(dtype, np.abs(a64) @ np.abs(bt64).T)
    for engine in available_builder_engines():
        llvm_ir = lower_universal_gemm(spec, engine, arch=arch)
        result = launch_universal_gemm(llvm_ir, spec, a, bt, arch=arch)
        got = bf16_to_f32(result) if dtype == "bf16" else result
        assert_within_tolerance(got, expected, tolerance, context=f"{engine} engine")
