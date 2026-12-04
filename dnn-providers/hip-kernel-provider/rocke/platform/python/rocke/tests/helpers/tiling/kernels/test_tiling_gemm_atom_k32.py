# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_k32` (AICK-3607, WP7): the gfx942 K32 kernel from atoms.

The build check compiles the control (`build_gfx942_gemm`) and `atom_k32`. The hot loops must be the
same instruction list, and the kernels the same instructions. The GPU check runs `atom_k32` on
integer data on a gfx942 device (f16 and f8): the result must be bit-exact.
"""

from __future__ import annotations

import collections
import re

import pytest

pytest.importorskip("rocke.helpers.compile", reason="rocke substrate required")

from rocke.helpers.tiling.kernels.tiling_gemm_atom_k32 import build_atom_k32
from rocke.helpers.tiling.kernels.tiling_gemm_gfx942 import build_gfx942_gemm

W42 = dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2)
CONFIGS = [
    (4096, 4096, dict(W42)),
    (4096, 4096, dict(tile_m=256, tile_n=256, waves_m=2, waves_n=2)),
    (2048, 2048, dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2)),
    (4096, 4096, dict(W42, prio=1)),
    (4096, 4096, dict(W42, fence=False)),
    (1024, 1024, dict(tile_m=64, tile_n=64, waves_m=2, waves_n=2, group_m=0)),
    (4096, 4096, dict(tile_m=256, tile_n=224, waves_m=4, waves_n=1, schedule="pipe")),
    (4096, 4096, dict(W42, schedule="pipe", depth=2)),
    (2048, 2048, dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2, schedule="pipe")),
    # ragged: partial load pass and the clipped epilogue
    (4000, 2048, dict(tile_m=256, tile_n=224, waves_m=4, waves_n=1, schedule="pipe")),
    (4096, 2048, dict(W42, f8=True)),
    (4096, 2048, dict(W42, schedule="pipe", depth=2, f8=True)),
]


def _code_object(builder, size, k, arch, cfg, tmp_path, name):
    from rocke.helpers.compile import compile_kernel
    from rocke.tiling.device import DeviceProfile

    if builder is build_atom_k32:
        dev = DeviceProfile(304, 8) if arch == "gfx942" else DeviceProfile(256, 8)
        cfg = dict(cfg, device=dev)
    kernel, _ = builder(size, size, k, arch=arch, **cfg)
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
@pytest.mark.parametrize("size,k,cfg", CONFIGS, ids=lambda v: str(v)[:48])
def test_atom_k32_keeps_the_hot_loop_of_the_control(arch, size, k, cfg, tmp_path):
    from rocke.analysis.hot_loop import hot_loop_of_hsaco

    try:
        control = _code_object(build_gfx942_gemm, size, k, arch, cfg, tmp_path, "ctl")
        atom = _code_object(build_atom_k32, size, k, arch, cfg, tmp_path, "atom")
        loop_c, loop_a = hot_loop_of_hsaco(control), hot_loop_of_hsaco(atom)
    except FileNotFoundError as exc:  # no llvm-objdump on this host
        pytest.skip(str(exc))
    assert loop_c is not None and loop_a is not None
    assert loop_a.lines == loop_c.lines
    assert _mnemonics(atom) == _mnemonics(control)


def test_atom_k32_needs_a_device_profile():
    with pytest.raises(ValueError, match="DeviceProfile"):
        build_atom_k32(1024, 1024, 1024, arch="gfx942", tile_m=64, tile_n=64)


def test_atom_k32_refuses_pipe_with_one_slab():
    from rocke.tiling.device import DeviceProfile

    with pytest.raises(ValueError, match="K >= 64"):
        build_atom_k32(
            1024, 1024, 32, device=DeviceProfile(304, 8), schedule="pipe", **W42
        )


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
        ((1024, 1024, 1024), dict(W42)),
        ((1024, 1024, 1024), dict(tile_m=256, tile_n=256, waves_m=2, waves_n=2)),
        ((1008, 1008, 1024), dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2)),
        ((1024, 1024, 32), dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2)),
        ((1024, 1024, 1024), dict(W42, prio=1, fence=False)),
        (
            (1024, 1024, 1024),
            dict(tile_m=64, tile_n=64, waves_m=2, waves_n=2, group_m=0),
        ),
        (
            (1008, 1040, 1024),
            dict(tile_m=256, tile_n=224, waves_m=4, waves_n=1, schedule="pipe"),
        ),
        ((2048, 2048, 1024), dict(W42, schedule="pipe", depth=2)),
        ((1024, 1024, 64), dict(W42, schedule="pipe", depth=2)),
        (
            (1024, 1024, 96),
            dict(
                tile_m=128, tile_n=128, waves_m=2, waves_n=2, schedule="pipe", depth=3
            ),
        ),
    ],
)
def test_atom_k32_is_bit_exact(shape, cfg):
    if _gpu_arch() != "gfx942":
        pytest.skip("needs a gfx942 device")
    from rocke.helpers.tiling.kernels.tiling_gemm_general import run_general

    result = run_general(*shape, bench=False, arch="gfx942", atom_k32=True, **cfg)
    assert result["max_abs_diff"] == 0.0


@pytest.mark.parametrize(
    "shape,cfg",
    [
        ((1024, 1536, 768), dict(W42)),
        ((1008, 1520, 512), dict(W42, schedule="pipe", depth=2)),
    ],
)
def test_atom_k32_f8_is_bit_exact(shape, cfg, monkeypatch):
    """f8 is the f16 kernel on a byte view; `build_gfx942_gemm_f8(k64=False)` calls the K32 builder.
    gfx942 only: its f8 is E4M3 FNUZ."""
    if _gpu_arch() != "gfx942":
        pytest.skip("needs a gfx942 device")
    from rocke.dispatch.device_profile import device_profile
    from rocke.helpers.tiling.kernels import tiling_gemm_gfx942 as G

    dev = device_profile("gfx942")
    monkeypatch.setattr(
        G, "build_gfx942_gemm", lambda *a, **k: build_atom_k32(*a, device=dev, **k)
    )
    result = G.run_gfx942_f8(*shape, bench=False, k64=False, tile_k=64, **cfg)
    assert result["max_abs_diff"] == 0.0
