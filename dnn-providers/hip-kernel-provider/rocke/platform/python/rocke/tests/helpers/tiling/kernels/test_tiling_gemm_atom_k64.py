# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_k64` (AICK-3607, WP2b): the K64 kernel with its swizzle and LDS index math from `LdsTile`.

Two checks. The build check compiles the control (`build_gfx942_gemm_k64`) and `atom_k64` for gfx942
and gfx950. The hot loops must be the same instruction list, and the kernels the same instructions.
The GPU check runs `atom_k64` on integer data on a gfx942 or gfx950 device: the result must be bit-exact.
"""

from __future__ import annotations

import collections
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
    (4096, dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, f8=True)),
    (4096, dict(tile_m=256, tile_n=224, waves_m=4, waves_n=2, ld_span=0.9)),
    (
        4096,
        dict(
            tile_m=256,
            tile_n=256,
            waves_m=4,
            waves_n=2,
            ld_span=0.5,
            dsw_at=4,
            split=20,
        ),
    ),
    (1024, dict(tile_m=64, tile_n=64, waves_m=2, waves_n=2, group_m=0, fence=False)),
    # three phase-A streams (tile_k=128) with the global loads split over them
    (2048, dict(tile_m=128, tile_n=112, waves_m=4, waves_n=1, tile_k=128, ld_span=0.9)),
    (2048, dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2, epilogue="direct")),
]


def _code_object(builder, size, arch, cfg, tmp_path, name):
    from rocke.helpers.compile import compile_kernel
    from rocke.tiling.device import DeviceProfile

    if builder is build_atom_k64:
        dev = DeviceProfile(304, 8) if arch == "gfx942" else DeviceProfile(256, 8)
        cfg = dict(cfg, device=dev)
    kernel, _ = builder(
        size, size, 4096 if not cfg.get("f8") else 2048, arch=arch, **cfg
    )
    art = compile_kernel(kernel, arch=arch)
    data = art.hsaco if isinstance(art.hsaco, bytes) else open(art.hsaco, "rb").read()
    path = tmp_path / f"{name}.hsaco"
    path.write_bytes(data)
    return path


def _mnemonics(path):
    from rocke.analysis.hot_loop import _objdump_text

    out = collections.Counter()
    for line in _objdump_text(path).splitlines():
        if "file format" in line or re.match(r"^[0-9a-f]+ <", line) or "\t" not in line:
            continue
        text = re.sub(r"//.*$", "", line).strip()
        if text:
            out[text.split()[0]] += 1
    return out


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("size,cfg", CONFIGS, ids=lambda v: str(v)[:40])
def test_atom_k64_keeps_the_hot_loop_of_the_control(arch, size, cfg, tmp_path):
    """The hot loop is the same instruction list; the whole kernel has the same instructions (the
    address setup before the loop may differ in register numbers and order)."""
    from rocke.analysis.hot_loop import hot_loop_of_hsaco

    try:
        control = _code_object(build_gfx942_gemm_k64, size, arch, cfg, tmp_path, "ctl")
        atom = _code_object(build_atom_k64, size, arch, cfg, tmp_path, "atom")
        loop_c, loop_a = hot_loop_of_hsaco(control), hot_loop_of_hsaco(atom)
    except FileNotFoundError as exc:  # no llvm-objdump on this host
        pytest.skip(str(exc))
    assert loop_c is not None and loop_a is not None
    assert loop_a.lines == loop_c.lines
    assert _mnemonics(atom) == _mnemonics(control)


def test_atom_k64_needs_a_device_profile():
    with pytest.raises(ValueError, match="DeviceProfile"):
        build_atom_k64(1024, 1024, 1024, arch="gfx942", tile_m=64, tile_n=64)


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
        (
            (1008, 1008, 1024),
            dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2, epilogue="direct"),
        ),
        (
            (1040, 1056, 512),
            dict(tile_m=128, tile_n=112, waves_m=4, waves_n=1, tile_k=128, ld_span=0.9),
        ),
        (
            (2048, 2048, 1024),
            dict(tile_m=256, tile_n=224, waves_m=4, waves_n=2, ld_span=0.9),
        ),
        (
            (2048, 2048, 1024),
            dict(
                tile_m=256,
                tile_n=256,
                waves_m=4,
                waves_n=2,
                ld_span=0.5,
                dsw_at=4,
                split=20,
            ),
        ),
    ],
)
def test_atom_k64_is_bit_exact(shape, cfg):
    arch = _gpu_arch()
    if arch not in ("gfx942", "gfx950"):
        pytest.skip(f"needs a gfx942 or gfx950 device, found {arch}")
    from rocke.helpers.tiling.kernels.tiling_gemm_general import run_general

    result = run_general(*shape, bench=False, arch=arch, atom_k64=True, **cfg)
    assert result["max_abs_diff"] == 0.0


def _op_names(kernel):
    out = []

    def walk(ops):
        for op in ops:
            out.append(op.name)
            for region in op.regions:
                walk(region.ops)

    walk(kernel.body.ops)
    return out


def test_the_die_count_reaches_the_tile_order():
    from rocke.tiling.device import DeviceProfile

    cfg = dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, group_m=8)
    eight, _ = build_atom_k64(
        4096, 4096, 4096, arch="gfx942", device=DeviceProfile(304, 8), **cfg
    )
    four, _ = build_atom_k64(
        4096, 4096, 4096, arch="gfx942", device=DeviceProfile(152, 4), **cfg
    )
    one, _ = build_atom_k64(
        4096, 4096, 4096, arch="gfx942", device=DeviceProfile(38, 1), **cfg
    )

    def consts(kernel):
        return sorted(
            str(op.attrs.get("value"))
            for op in kernel.body.ops
            if op.name.startswith("arith.const")
        )

    # one die: no remap, so fewer operations than with 8 dies
    assert len(_op_names(one)) < len(_op_names(eight))
    # 4 and 8 dies: the same operations, different constants (xcds and total / xcds)
    assert _op_names(four) == _op_names(eight)
    assert consts(four) != consts(eight)
    # Equality with the control (xcds=8) is checked on the code object: the IR has a few duplicate
    # index operations (lane % 16, lane / 16, the K offset) that LLVM merges.
