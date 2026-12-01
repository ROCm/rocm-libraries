# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Bit-exact tests for the general GEMM (`tiling_gemm_general`) on gfx950.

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
        f"the general GEMM test runs on gfx950, not {_device_arch}",
        allow_module_level=True,
    )

from rocke.helpers.tiling.kernels.tiling_gemm_general import run_general, select_config


@pytest.mark.parametrize(
    "shape",
    [
        (512, 384, 256),
        (500, 300, 200),
        (1000, 1500, 333),
        (130, 70, 64),
        (1024, 1024, 1024),
        (2048, 1024, 512),
        (1536, 1536, 2048),
    ],
)
def test_auto_config_is_bit_exact(shape):
    result = run_general(*shape, auto=True, bench=False)
    assert result["max_abs_diff"] == 0.0


@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            dma=True, tile_m=256, tile_n=256, tile_k=64, waves_m=4, waves_n=2, group_m=8
        ),
        dict(dma=True, tile_m=128, tile_n=128, tile_k=64, waves_m=2, waves_n=2),
        dict(
            dma=True, tile_m=128, tile_n=256, tile_k=32, waves_m=2, waves_n=4, stages=3
        ),
        dict(
            dma=True, tile_m=256, tile_n=256, tile_k=64, waves_m=2, waves_n=2, plr=True
        ),
        dict(
            dma=True,
            tile_m=256,
            tile_n=256,
            tile_k=64,
            waves_m=4,
            waves_n=2,
            group_m=4,
            epilogue="wide",
            schedule="plr2",
        ),
        dict(
            dma=True,
            tile_m=256,
            tile_n=256,
            tile_k=64,
            waves_m=2,
            waves_n=2,
            group_m=4,
            epilogue="wide",
            schedule="plr2",
            pin=True,
            mac_prio=1,
        ),
        dict(
            dma=True,
            tile_m=256,
            tile_n=256,
            tile_k=64,
            waves_m=4,
            waves_n=2,
            group_m=4,
            epilogue="wide",
            dma_waves=4,
        ),
        dict(
            dma=True,
            tile_m=256,
            tile_n=256,
            tile_k=64,
            waves_m=4,
            waves_n=2,
            group_m=8,
            epilogue="wide",
            pingpong=True,
            pp_dma="g0",
            dma_waves=4,
            pp_order="read_first",
        ),
        dict(
            dma=True,
            tile_m=256,
            tile_n=256,
            tile_k=64,
            waves_m=4,
            waves_n=2,
            dma_waves=4,
            warp_m_dma=64,
            epilogue="wide",
            dma_spread=0.5,
            pin=True,
        ),
        dict(plr3=True, tile_m=256, tile_n=256, waves_m=4, waves_n=2, group_m=8),
        dict(
            dma=True,
            tile_m=128,
            tile_n=64,
            tile_k=64,
            waves_m=2,
            waves_n=2,
            group_m=8,
            epilogue="wide",
        ),
        dict(
            dma=True,
            tile_m=64,
            tile_n=64,
            tile_k=64,
            waves_m=2,
            waves_n=2,
            epilogue="wide",
        ),
    ],
)
def test_direct_to_lds_variants_are_bit_exact(cfg):
    assert run_general(1024, 768, 512, bench=False, **cfg)["max_abs_diff"] == 0.0
    assert run_general(500, 300, 256, bench=False, **cfg)["max_abs_diff"] == 0.0


def test_select_config_falls_back_for_ragged_k():
    assert select_config(1000, 1000, 333)["dma"] is False
    assert select_config(4096, 4096, 4096)["dma"] is True
    assert select_config(4096, 4096, 4096)["schedule"] == "plr2"
    assert select_config(8192, 8192, 8192)["dma_waves"] == 4
