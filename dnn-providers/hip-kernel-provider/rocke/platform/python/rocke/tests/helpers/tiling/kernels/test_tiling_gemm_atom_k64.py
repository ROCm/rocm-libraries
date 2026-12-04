# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_k64` (AICK-3607, WP2b): the K64 kernel with its swizzle and LDS index math from `LdsTile`.

Two checks. The build check compiles the control (`build_gfx942_gemm_k64`) and `atom_k64` for gfx942
and gfx950 and compares their instructions: they must be equal, so the atoms add no VALU instruction.
The GPU check runs `atom_k64` on integer data on a gfx942 or gfx950 device: the result must be bit-exact.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("rocke.helpers.compile", reason="rocke substrate required")

from rocke.helpers.tiling.kernels.tiling_gemm_atom_k64 import build_atom_k64
from rocke.helpers.tiling.kernels.tiling_gemm_gfx942 import build_gfx942_gemm_k64

CONFIGS = [
    (4096, dict(tile_m=256, tile_n=224, waves_m=4, waves_n=2)),
    (4608, dict(tile_m=192, tile_n=192, waves_m=4, waves_n=2, depth=2)),
    (2048, dict(tile_m=128, tile_n=112, waves_m=4, waves_n=1, tile_k=128)),
    (1024, dict(tile_m=64, tile_n=64, waves_m=2, waves_n=2, group_m=0)),
]


def _instructions(builder, size, arch, cfg):
    from rocke.analysis.hot_loop import _objdump_text
    from rocke.helpers.compile import compile_kernel

    kernel, _ = builder(size, size, 4096, arch=arch, **cfg)
    art = compile_kernel(kernel, arch=arch)
    path = art.hsaco if not isinstance(art.hsaco, bytes) else None
    if path is None:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".hsaco") as fh:
            fh.write(art.hsaco)
            fh.flush()
            text = _objdump_text(fh.name)
    else:
        text = _objdump_text(path)
    out = []
    for line in text.splitlines():
        if "file format" in line or re.match(r"^[0-9a-f]+ <", line) or "\t" not in line:
            continue
        out.append(re.sub(r"//.*$", "", line).strip())
    return out


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("size,cfg", CONFIGS, ids=lambda v: str(v)[:40])
def test_atom_k64_has_the_instructions_of_the_control(arch, size, cfg):
    try:
        control = _instructions(build_gfx942_gemm_k64, size, arch, cfg)
        atom = _instructions(build_atom_k64, size, arch, cfg)
    except FileNotFoundError as exc:  # no llvm-objdump on this host
        pytest.skip(str(exc))
    control = [re.sub(r"tiling_gemm_gfx942_k64\w*", "K", s) for s in control]
    atom = [re.sub(r"tiling_atom_k64\w*", "K", s) for s in atom]
    assert atom == control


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
        ((1024, 1024, 1024), dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2)),
        (
            (1024, 1024, 1024),
            dict(tile_m=64, tile_n=64, waves_m=2, waves_n=2, group_m=0),
        ),
        (
            (1040, 1056, 512),
            dict(tile_m=128, tile_n=112, waves_m=4, waves_n=1, tile_k=128),
        ),
        (
            (1536, 1536, 1024),
            dict(tile_m=192, tile_n=192, waves_m=4, waves_n=2, depth=2),
        ),
        ((1008, 1008, 1024), dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2)),
    ],
)
def test_atom_k64_is_bit_exact(shape, cfg):
    arch = _gpu_arch()
    if arch not in ("gfx942", "gfx950"):
        pytest.skip(f"needs a gfx942 or gfx950 device, found {arch}")
    from rocke.helpers.tiling.kernels.tiling_gemm_general import run_general

    result = run_general(*shape, bench=False, arch=arch, atom_k64=True, **cfg)
    assert result["max_abs_diff"] == 0.0
