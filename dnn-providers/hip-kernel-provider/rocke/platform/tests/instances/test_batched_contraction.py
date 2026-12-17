# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only checks of the batched N-D contraction instance (no GPU, no C++ engine).

The C++ twin is held to the same reject reasons by the parity driver
parity/batched_contraction_emit.{py,c}, whose rejected configs print the reason
on both sides; these tests pin the Python reasons that comparison relies on. They
are NOT a bridge test (test_batched_contraction_cpp_bridge.py is).
"""

from __future__ import annotations

import pytest

from rocke.core.verify import verify
from rocke.instances.common.batched_contraction import (
    BatchedContractionSpec,
    batched_contraction_grid,
    build_batched_contraction,
    flatten_batch_strides,
    is_valid_spec,
)
from rocke.instances.common.gemm_universal import TileSpec, TraitSpec

_T64 = TileSpec(
    tile_m=64,
    tile_n=64,
    tile_k=32,
    warp_m=2,
    warp_n=2,
    warp_tile_m=32,
    warp_tile_n=32,
    warp_tile_k=16,
)
_T16 = TileSpec(
    tile_m=64,
    tile_n=64,
    tile_k=32,
    warp_m=2,
    warp_n=2,
    warp_tile_m=16,
    warp_tile_n=16,
    warp_tile_k=16,
)


@pytest.mark.parametrize(
    "spec, arch",
    [
        (BatchedContractionSpec(tile=_T64, batch_shape=(2, 3)), "gfx950"),
        (BatchedContractionSpec(tile=_T64, batch_shape=()), "gfx950"),
        (
            BatchedContractionSpec(
                tile=_T16,
                batch_shape=(4,),
                trait=TraitSpec(pipeline="mem", epilogue="cshuffle"),
            ),
            "gfx942",
        ),
    ],
)
def test_valid_spec_builds_clean(spec, arch):
    assert is_valid_spec(spec, arch) == (True, "ok")
    kernel = build_batched_contraction(spec, arch)
    assert kernel.name == spec.kernel_name()
    assert verify(kernel) == []


@pytest.mark.parametrize(
    "spec, arch, reason",
    [
        (
            BatchedContractionSpec(tile=_T64, batch_shape=(0, 3)),
            "gfx950",
            "batch_shape must be all positive, got [0, 3]",
        ),
        (
            BatchedContractionSpec(tile=_T64, batch_shape=(2, -3)),
            "gfx950",
            "batch_shape must be all positive, got [2, -3]",
        ),
        (
            BatchedContractionSpec(tile=_T64, batch_shape=(2, 3)),
            "gfx942",
            "base batched_gemm spec invalid: unsupported fp16 warp_tile (32, 32, 16) on gfx942",
        ),
        (
            BatchedContractionSpec(tile=_T64, batch_shape=(2, 3), block_size=999),
            "gfx950",
            "base batched_gemm spec invalid: block_size 999 != warp_m*warp_n*wave_size = 256",
        ),
        (
            BatchedContractionSpec(tile=_T64, batch_shape=(2, 3), wave_size=32),
            "gfx950",
            "base batched_gemm spec invalid: spec wave_size 32 != gfx950 wave_size 64",
        ),
    ],
)
def test_reject_reason(spec, arch, reason):
    ok, why = is_valid_spec(spec, arch)
    assert not ok
    assert why.startswith(reason)
    with pytest.raises(ValueError, match="invalid batched_contraction spec for"):
        build_batched_contraction(spec, arch)


def test_unknown_arch_reason_is_key_error_text():
    ok, why = is_valid_spec(
        BatchedContractionSpec(tile=_T64, batch_shape=(2,)), "gfx000"
    )
    assert not ok
    assert why.startswith(
        "base batched_gemm spec invalid: \"unknown gfx target 'gfx000'; known: ["
    )


def test_batch_count_is_the_product_and_names_the_kernel():
    spec = BatchedContractionSpec(tile=_T64, batch_shape=(2, 3, 2), name="bc")
    assert spec.batch_count == 12
    assert spec.kernel_name().startswith("bc_b2x3x2_")
    assert (
        BatchedContractionSpec(tile=_T64)
        .kernel_name()
        .startswith("rocke_batched_contraction_bscalar_")
    )
    assert BatchedContractionSpec(tile=_T64).batch_count == 1


def test_grid_is_n_tiles_m_tiles_batch():
    spec = BatchedContractionSpec(tile=_T64, batch_shape=(2, 3))
    assert batched_contraction_grid(spec, 100, 200) == (4, 2, 6)


@pytest.mark.parametrize(
    "shape, inner, expected",
    [((), 7, 7), ((2, 3), 7, 7), ((2, 0), 7, 0), ((2, -1), 7, 0)],
)
def test_flatten_batch_strides(shape, inner, expected):
    assert flatten_batch_strides(shape, inner) == expected
