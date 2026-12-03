# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Bit-exact tests for the gfx942 f16 and f8 GEMM (`tiling_gemm_gfx942`).

The f8 kernel is the f16 kernel on a byte view (E4M3 FNUZ in, f16 out). Inputs are small integers, so the f32 accumulation is exact. M, N and K differ in every shape so an
operand read with swapped axes cannot pass by symmetry. GPU-gated: skips where no gfx942 exists.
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
if _device_arch != "gfx942":
    pytest.skip(
        f"the gfx942 GEMM test runs on gfx942, not {_device_arch}",
        allow_module_level=True,
    )

from rocke.helpers.tiling.kernels.tiling_gemm_general import run_general
from rocke.helpers.tiling.kernels.tiling_gemm_gfx942 import run_gfx942_f8


@pytest.mark.parametrize(
    "shape",
    [
        (1024, 1024, 1024),
        (2048, 1024, 512),
        (1008, 1520, 320),
        (4112, 4128, 192),
        (512, 384, 256),
        (500, 300, 200),
        (130, 70, 64),
        (1536, 1536, 1536),
        (2560, 1280, 640),
        (3072, 1024, 256),
    ],
)
def test_auto_config_is_bit_exact(shape):
    result = run_general(*shape, auto=True, bench=False, arch="gfx942")
    assert result["max_abs_diff"] == 0.0


@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            k64=True,
            tile_m=256,
            tile_n=224,
            waves_m=4,
            waves_n=2,
            group_m=2,
            ld_span=0.9,
        ),
        dict(
            k64=True,
            tile_m=256,
            tile_n=224,
            waves_m=2,
            waves_n=2,
            group_m=2,
            ld_span=0.9,
        ),
        dict(
            k64=True,
            tile_m=256,
            tile_n=224,
            waves_m=4,
            waves_n=2,
            ld_span=0.0,
            epilogue="direct",
        ),
        dict(
            k64=True,
            tile_m=128,
            tile_n=128,
            waves_m=2,
            waves_n=2,
            group_m=8,
            ld_span=0.9,
        ),
        dict(
            k64=True,
            tile_m=128,
            tile_n=64,
            waves_m=2,
            waves_n=2,
            group_m=8,
            ld_span=0.9,
        ),
        dict(
            k64=True, tile_m=64, tile_n=64, waves_m=2, waves_n=2, group_m=0, ld_span=0.9
        ),
        dict(
            gfx942=True, tile_m=256, tile_n=224, waves_m=4, waves_n=1, schedule="pipe"
        ),
        dict(
            gfx942=True,
            tile_m=256,
            tile_n=256,
            waves_m=4,
            waves_n=2,
            schedule="pipe",
            depth=2,
        ),
        dict(gfx942=True, tile_m=128, tile_n=128, waves_m=2, waves_n=2),
        dict(
            k64=True,
            tile_m=256,
            tile_n=256,
            waves_m=4,
            waves_n=2,
            group_m=4,
            ld_span=0.9,
        ),
        dict(
            k64=True,
            tile_m=256,
            tile_n=192,
            waves_m=4,
            waves_n=2,
            group_m=8,
            ld_span=0.9,
        ),
        dict(
            k64=True,
            tile_m=192,
            tile_n=192,
            waves_m=4,
            waves_n=2,
            group_m=8,
            ld_span=0.9,
            depth=2,
        ),
        dict(
            k64=True,
            tile_m=192,
            tile_n=128,
            waves_m=4,
            waves_n=2,
            group_m=8,
            ld_span=0.9,
            depth=2,
        ),
        dict(
            k64=True,
            tile_m=128,
            tile_n=192,
            waves_m=2,
            waves_n=2,
            group_m=8,
            ld_span=0.9,
            depth=2,
        ),
        dict(
            k64=True,
            tile_m=128,
            tile_n=128,
            waves_m=4,
            waves_n=2,
            group_m=8,
            ld_span=0.9,
            depth=2,
        ),
        dict(
            k64=True,
            tile_m=64,
            tile_n=64,
            waves_m=2,
            waves_n=2,
            tile_k=128,
            group_m=8,
            ld_span=0.9,
            depth=2,
        ),
        dict(
            k64=True,
            tile_m=128,
            tile_n=112,
            waves_m=4,
            waves_n=1,
            tile_k=128,
            group_m=8,
            ld_span=0.9,
        ),
        dict(
            k64=True,
            tile_m=128,
            tile_n=64,
            waves_m=2,
            waves_n=2,
            tile_k=128,
            group_m=8,
            ld_span=0.9,
        ),
    ],
)
def test_gfx942_variants_are_bit_exact(cfg):
    for shape in ((1024, 1536, 640), (1008, 1520, 384)):
        result = run_general(*shape, bench=False, arch="gfx942", **cfg)
        assert result["max_abs_diff"] == 0.0, (shape, cfg)


# ---- f8 (E4M3 FNUZ) -------------------------------------------------------------------------------
# The f8 kernel needs M % 16 == 0, N % 16 == 0 and K % 128 == 0 with K >= 256. `tile_k` counts f8 elements.


@pytest.mark.parametrize(
    "shape",
    [
        (1024, 1024, 1024),
        (2048, 1024, 512),
        (1008, 1520, 384),
        (4112, 4128, 256),
        (512, 384, 256),
        (1536, 1536, 1536),
        (3072, 1024, 256),
        (2560, 1280, 640),
        (1024, 2048, 4096),
    ],
)
def test_f8_auto_config_is_bit_exact(shape):
    result = run_gfx942_f8(*shape, auto=True, bench=False)
    assert result["max_abs_diff"] == 0.0


@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            tile_m=256,
            tile_n=224,
            waves_m=4,
            waves_n=2,
            group_m=2,
            ld_span=0.9,
            tile_k=128,
        ),
        dict(
            tile_m=256,
            tile_n=224,
            waves_m=2,
            waves_n=2,
            group_m=2,
            ld_span=0.9,
            tile_k=128,
        ),
        dict(
            tile_m=128,
            tile_n=64,
            waves_m=2,
            waves_n=2,
            tile_k=256,
            group_m=8,
            ld_span=0.9,
        ),
    ],
)
def test_f8_variants_are_bit_exact(cfg):
    for shape in ((1024, 1536, 768), (1008, 1520, 512)):
        result = run_gfx942_f8(*shape, bench=False, **cfg)
        assert result["max_abs_diff"] == 0.0, (shape, cfg)


@pytest.mark.parametrize(
    "shape",
    [(1000, 1024, 512), (1024, 1000, 512), (1024, 1024, 192), (1024, 1024, 128)],
)
def test_f8_selector_refuses_unsupported_shapes(shape):
    from rocke.helpers.tiling.kernels.tiling_gemm_gfx942 import select_config_gfx942_f8

    with pytest.raises(ValueError):
        select_config_gfx942_f8(*shape)
