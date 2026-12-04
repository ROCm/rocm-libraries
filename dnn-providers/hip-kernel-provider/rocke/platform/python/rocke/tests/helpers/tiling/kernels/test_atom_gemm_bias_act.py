# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_gemm_bias_act` (AICK-3607, WP8 held-out kernel): four layouts, bias, relu and gelu.

The exposure check runs everywhere. The GPU check needs gfx950 (the transpose read `L2RT`): integer
data; `none` and `relu` must be bit-exact, `gelu` within the f16 rounding of an f32 reference.
"""

from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("rocke.helpers.compile", reason="rocke substrate required")

from rocke.analysis.exposure import exposure
from rocke.kernels.gemm.atom_gemm_bias_act import (
    LAYOUTS,
    build_atom_gemm_bias_act,
    run_atom_gemm_bias_act,
)

SRC = (
    pathlib.Path(__file__).resolve().parents[4]
    / "kernels"
    / "gemm"
    / "atom_gemm_bias_act.py"
)
BIG = dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, group_m=4)


def test_the_kernel_exposes_no_instruction_detail():
    m = exposure(SRC.read_text())
    assert (m.e1, m.e2, m.e3, m.e4) == (0, 0, 0, 0), m.where


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_the_kernel_builds_for_every_layout(layout):
    from rocke.tiling.device import DeviceProfile

    a, b = LAYOUTS[layout]
    for sched in ("", "plr2"):
        build_atom_gemm_bias_act(
            4096,
            4096,
            4096,
            a_major=a,
            b_major=b,
            act="gelu",
            device=DeviceProfile(256, 8),
            schedule=sched,
            **BIG,
        )


def _gpu_arch():
    hip = pytest.importorskip(
        "rocke.runtime.hip_module", reason="rocke HIP runtime required"
    )
    try:
        return hip.get_device_arch(0)
    except Exception:  # noqa: BLE001 - any HIP failure means no usable GPU
        return None


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize(
    "shape,act,bias,cfg",
    [
        ((1024, 1024, 512), "none", True, {}),
        ((1024, 1024, 512), "relu", True, dict(BIG)),
        ((1024, 1024, 512), "relu", True, dict(BIG, schedule="plr2")),
        ((1024, 1024, 512), "gelu", True, dict(BIG, schedule="plr2", dma_waves=4)),
        ((1008, 944, 256), "relu", True, dict(epilogue="frag")),
        ((512, 512, 256), "none", False, {}),
    ],
    ids=lambda v: str(v)[:24],
)
def test_atom_gemm_bias_act_is_exact(layout, shape, act, bias, cfg):
    if _gpu_arch() != "gfx950":
        pytest.skip("needs a gfx950 device")
    r = run_atom_gemm_bias_act(*shape, layout=layout, act=act, bias=bias, **cfg)
    if act == "gelu":
        assert r["max_rel_diff"] < 2e-3
    else:
        assert r["max_abs_diff"] == 0.0
