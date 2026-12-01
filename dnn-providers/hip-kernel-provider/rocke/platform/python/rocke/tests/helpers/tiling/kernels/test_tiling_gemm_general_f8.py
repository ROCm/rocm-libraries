# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Bit-exact tests for the f8 (E4M3) general GEMM on gfx950.

Inputs are small integers, so the f32 accumulation is exact. M, N and K differ in every shape so an
operand read with swapped axes cannot pass by symmetry. GPU-gated: skips where no gfx950 exists.
"""

from __future__ import annotations

import pytest

pytest.importorskip("rocke.helpers.compile", reason="rocke substrate required")
_hip = pytest.importorskip(
    "rocke.runtime.hip_module", reason="rocke HIP runtime required"
)

try:
    _device_arch = _hip.get_device_arch(0)
except Exception as exc:  # noqa: BLE001 - any HIP failure means no usable GPU
    pytest.skip(f"no GPU available: {exc}", allow_module_level=True)
if _device_arch != "gfx950":
    pytest.skip(
        f"the f8 GEMM test runs on gfx950, not {_device_arch}", allow_module_level=True
    )

from rocke.helpers.tiling.kernels.tiling_gemm_general_f8 import (
    e4m3_table,
    encode_e4m3,
    run_general_f8,
    select_config,
)


def test_e4m3_round_trip_of_small_integers():
    import numpy as np

    values = np.arange(-8, 9, dtype=np.float32)
    assert (e4m3_table()[encode_e4m3(values)] == values).all()


@pytest.mark.parametrize(
    "shape",
    [
        (512, 384, 256),
        (500, 300, 256),
        (1000, 1500, 384),
        (130, 70, 128),
        (1024, 1024, 1024),
        (2048, 1024, 512),
        (1536, 1536, 2048),
        (3000, 1000, 1024),
    ],
)
def test_auto_config_is_bit_exact(shape):
    assert run_general_f8(*shape, auto=True, bench=False)["max_abs_diff"] == 0.0


@pytest.mark.parametrize(
    "cfg",
    [
        dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, group_m=8),
        dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, group_m=4, dma_waves=4),
        dict(
            tile_m=256,
            tile_n=256,
            waves_m=4,
            waves_n=2,
            group_m=4,
            dma_waves=4,
            epilogue="lds",
        ),
        dict(
            tile_m=256,
            tile_n=256,
            waves_m=4,
            waves_n=2,
            group_m=4,
            dma_waves=4,
            dma_pos="mix",
            dma_spread=1.0,
        ),
        dict(
            tile_m=256,
            tile_n=256,
            waves_m=4,
            waves_n=2,
            group_m=4,
            dma_waves=4,
            dma_pos="post",
        ),
        dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, epilogue="wide_nt"),
        dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, epilogue="frag"),
        dict(tile_m=128, tile_n=128, waves_m=2, waves_n=4, group_m=8),
        dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2, stages=3),
        dict(tile_m=64, tile_n=64, waves_m=2, waves_n=2, stages=3, dma_waves=2),
        dict(tile_m=64, tile_n=64, waves_m=1, waves_n=4, stages=4),
    ],
)
def test_variants_are_bit_exact(cfg):
    assert run_general_f8(1024, 768, 1152, bench=False, **cfg)["max_abs_diff"] == 0.0


def test_k_not_multiple_of_128_is_rejected():
    with pytest.raises(ValueError):
        select_config(1024, 1024, 100)
