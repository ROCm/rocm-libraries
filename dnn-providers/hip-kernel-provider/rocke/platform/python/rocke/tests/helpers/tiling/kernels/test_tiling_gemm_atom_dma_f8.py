# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_dma_f8` (AICK-3607, WP7): the gfx950 f8 LDS-DMA GEMM from atoms vs `build_dma_gemm_f8`.

Build check (gfx950 code, any host): the hot loop has the same instructions as the control in the
same order, with register operands removed (the register allocation differs: the setup code before
the loop is not the same), and the kernel uses the same VGPR, AGPR, SGPR and LDS amounts.
GPU check (gfx950 only): bit-exact on integer data.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("rocke.helpers.compile", reason="rocke substrate required")

from rocke.helpers.tiling.kernels.tiling_gemm_atom_dma_f8 import build_atom_dma_f8
from rocke.helpers.tiling.kernels.tiling_gemm_general_f8 import (
    build_dma_gemm_f8,
    select_config,
)
from rocke.tiling.device import DeviceProfile

REG = re.compile(r"\b([vsa])(?:\[(\d+):(\d+)\]|(\d+)\b)")
BASE = dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2, group_m=8)
# (shape, cfg, level): "regs" = equal after a consistent register renaming (keeps which value feeds
# which instruction); "instrs" = equal with register operands removed (the ragged kernel's operand
# halves land in other registers, so only this level holds).
CONFIGS = [
    ((4096, 4096, 4096), select_config(4096, 4096, 4096), "regs"),
    ((2048, 2048, 2048), select_config(2048, 2048, 2048), "regs"),
    ((2048, 2048, 2048), dict(BASE, stages=4, dma_waves=2), "regs"),
    (
        (2048, 2048, 2048),
        dict(BASE, dma_pos="mix", dma_spread=0.5, dma_waves=2),
        "regs",
    ),
    ((2000, 1936, 1024), dict(BASE), "instrs"),
]


def _canon(lines):
    names = {}

    def sub(m):
        key = m.group(0)
        if key not in names:
            names[key] = f"{m.group(1)}#{sum(1 for k in names if k[0] == m.group(1))}"
        return names[key]

    return [REG.sub(sub, x) for x in lines]


def _build(builder, shape, cfg, tmp_path, name):
    from rocke.analysis import analyze_hsaco
    from rocke.analysis.hot_loop import _find_tool, hot_loop_of_hsaco
    from rocke.helpers.compile import compile_kernel

    M, N, K = shape
    extra = {"device": DeviceProfile(256, 8)} if builder is build_atom_dma_f8 else {}
    kernel, _ = builder(N, M, K, arch="gfx950", **cfg, **extra)
    art = compile_kernel(kernel, arch="gfx950")
    data = art.hsaco if isinstance(art.hsaco, bytes) else open(art.hsaco, "rb").read()
    path = tmp_path / f"{name}.hsaco"
    path.write_bytes(data)
    r = analyze_hsaco(
        path, objdump=_find_tool("llvm-objdump"), readelf=_find_tool("llvm-readelf")
    ).resources
    return hot_loop_of_hsaco(path), (
        r.vgpr_count,
        r.agpr_count,
        r.sgpr_count,
        r.lds_bytes,
    )


@pytest.mark.parametrize("shape,cfg,level", CONFIGS, ids=lambda v: str(v)[:48])
def test_atom_dma_f8_keeps_the_hot_loop_and_the_resources(shape, cfg, level, tmp_path):
    try:
        loop_c, res_c = _build(build_dma_gemm_f8, shape, cfg, tmp_path, "ctl")
        loop_a, res_a = _build(build_atom_dma_f8, shape, cfg, tmp_path, "atom")
    except FileNotFoundError as exc:  # no llvm-objdump on this host
        pytest.skip(str(exc))
    assert loop_c is not None and loop_a is not None
    if level == "regs":
        assert _canon(loop_a.lines) == _canon(loop_c.lines)
    else:
        assert [REG.sub("r", x) for x in loop_a.lines] == [
            REG.sub("r", x) for x in loop_c.lines
        ]
    assert res_a == res_c


def test_atom_dma_f8_needs_a_device_profile():
    with pytest.raises(ValueError, match="DeviceProfile"):
        build_atom_dma_f8(1024, 1024, 1024)


def _gpu_arch():
    hip = pytest.importorskip(
        "rocke.runtime.hip_module", reason="rocke HIP runtime required"
    )
    try:
        return hip.get_device_arch(0)
    except Exception:  # noqa: BLE001 - any HIP failure means no usable GPU
        return None


@pytest.mark.parametrize(
    "shape,cfg",
    [
        ((2048, 2048, 2048), dict(auto=True)),
        ((1024, 1024, 1024), dict(auto=True)),
        ((2048, 2048, 2048), dict(BASE, stages=4, dma_waves=2)),
        ((2048, 2048, 2048), dict(BASE, dma_pos="mix", dma_spread=0.5, dma_waves=2)),
        ((2000, 1936, 1024), dict(BASE)),
        ((1024, 1024, 128), dict(BASE, stages=3)),
    ],
    ids=lambda v: str(v)[:48],
)
def test_atom_dma_f8_is_bit_exact(shape, cfg):
    if _gpu_arch() != "gfx950":
        pytest.skip("needs a gfx950 device (OCP f8, LDS-DMA)")
    from rocke.helpers.tiling.kernels.tiling_gemm_general_f8 import run_general_f8

    result = run_general_f8(*shape, verify=True, bench=False, atom=True, **cfg)
    assert result["max_abs_diff"] == 0.0
