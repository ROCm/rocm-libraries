# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_dma` (AICK-3607, WP7 part 2): the gfx950 f16 LDS-DMA GEMM from atoms vs `build_dma_gemm`.

Build check (gfx950 code, any host): the hot loop equals the control's under a consistent register
renaming (it keeps which value feeds which instruction), and the kernel uses the same VGPR, AGPR,
SGPR and LDS amounts. Both loop forms: the ring and `schedule="plr2"`.
GPU check (gfx950 only): bit-exact on integer data.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("rocke.helpers.compile", reason="rocke substrate required")

from rocke.helpers.tiling.kernels.tiling_gemm_atom_dma import build_atom_dma
from rocke.helpers.tiling.kernels.tiling_gemm_general import (
    build_dma_gemm,
    select_config,
)
from rocke.tiling.device import DeviceProfile

REG = re.compile(r"\b([vsa])(?:\[(\d+):(\d+)\]|(\d+)\b)")
BASE = dict(tile_m=128, tile_n=128, waves_m=2, waves_n=2, group_m=8, epilogue="wide")
BIG = dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, group_m=4, epilogue="wide")


def _sel(M, N, K):
    cfg = dict(select_config(M, N, K))
    cfg.pop("dma")
    return cfg


# (shape, cfg): every select_config loop form, and the knobs of both pipelines.
CONFIGS = [
    ((2048, 2048, 2048), _sel(2048, 2048, 2048)),  # ring, 128x64
    ((4096, 4096, 4096), _sel(4096, 4096, 4096)),  # plr2, 256x256
    ((8192, 8192, 8192), _sel(8192, 8192, 8192)),  # ring, 4 of 8 waves issue DMA
    ((2048, 2048, 2048), dict(BASE, stages=4, dma_waves=2)),
    # The loop wait needs vmcnt(64): the ledger clamps it to 63, as the control's encoder does.
    ((2048, 2048, 2048), dict(BASE, stages=4, dma_waves=1)),
    ((2048, 2048, 2048), dict(BASE, tile_k=32, stages=3)),
    ((4096, 4096, 4096), dict(BIG, schedule="plr2", peel=True)),
    ((4096, 4096, 4096), dict(BIG, schedule="plr2", dma_waves=4)),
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
    extra = {"device": DeviceProfile(256, 8)} if builder is build_atom_dma else {}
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


@pytest.mark.parametrize("shape,cfg", CONFIGS, ids=lambda v: str(v)[:48])
def test_atom_dma_keeps_the_hot_loop_and_the_resources(shape, cfg, tmp_path):
    try:
        loop_c, res_c = _build(build_dma_gemm, shape, cfg, tmp_path, "ctl")
        loop_a, res_a = _build(build_atom_dma, shape, cfg, tmp_path, "atom")
    except FileNotFoundError as exc:  # no llvm-objdump on this host
        pytest.skip(str(exc))
    assert loop_c is not None and loop_a is not None
    assert _canon(loop_a.lines) == _canon(loop_c.lines)
    assert res_a == res_c


# (shape, control cfg, atom cfg): the knobs whose names differ (control `pace` -> atom `dma_pos`).
PAIRS = [
    (
        (2048, 2048, 2048),
        dict(BASE, pace="end", mac_prio=2),
        dict(BASE, dma_pos="post", mac_prio=2),
    ),
    (
        (2048, 2048, 2048),
        dict(BASE, pace="mix", dma_spread=0.3, dma_waves=2, mac_prio=1),
        dict(BASE, dma_pos="mix", dma_spread=0.3, dma_waves=2, mac_prio=1),
    ),
    (
        (2048, 2048, 2048),
        dict(BASE, dma_waves=2, mac_prio=2),
        dict(BASE, dma_waves=2, mac_prio=2),
    ),
]


@pytest.mark.parametrize("shape,ctl,atom", PAIRS, ids=lambda v: str(v)[:48])
def test_atom_dma_keeps_the_hot_loop_of_the_placements(shape, ctl, atom, tmp_path):
    try:
        loop_c, res_c = _build(build_dma_gemm, shape, ctl, tmp_path, "ctl")
        loop_a, res_a = _build(build_atom_dma, shape, atom, tmp_path, "atom")
    except FileNotFoundError as exc:  # no llvm-objdump on this host
        pytest.skip(str(exc))
    assert _canon(loop_a.lines) == _canon(loop_c.lines)
    assert res_a == res_c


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
        ((4096, 4096, 4096), dict(auto=True)),
        ((4096, 4096, 1024), dict(auto=True)),
        ((2048, 2048, 2048), dict(BASE, stages=4, dma_waves=2)),
        ((2048, 2048, 2048), dict(BASE, stages=4, dma_waves=1)),  # clamped wait
        ((2048, 2048, 2048), dict(BASE, tile_k=32, stages=3)),
        ((2000, 1936, 1024), dict(BASE, epilogue="frag")),
        ((2000, 1936, 1024), dict(BASE, schedule="plr2", epilogue="frag")),
        ((2048, 2048, 128), dict(BASE, schedule="plr2", peel=True)),
        # Fewer K slabs than stages - 1: the control is wrong here (short prologue).
        ((1024, 1024, 64), dict(BASE, stages=3)),
    ],
    ids=lambda v: str(v)[:48],
)
def test_atom_dma_is_bit_exact(shape, cfg):
    if _gpu_arch() != "gfx950":
        pytest.skip("needs a gfx950 device (LDS-DMA)")
    from rocke.helpers.tiling.kernels.tiling_gemm_general import run_general

    result = run_general(*shape, verify=True, bench=False, atom_dma=True, **cfg)
    assert result["max_abs_diff"] == 0.0


# -- pingpong: two wave groups, two loops ----------------------------------------------------------
PP = dict(tile_m=256, tile_n=256, waves_m=4, waves_n=2, group_m=8, epilogue="wide")
PP_CONFIGS = [
    ((4096, 4096, 4096), dict(PP)),
    ((4096, 4096, 4096), dict(PP, mac_prio=1, pp_order="read_first")),
    ((4096, 4096, 4096), dict(PP, tile_n=128, stages=3)),
    ((4096, 4096, 4096), dict(PP, tile_m=128, tile_n=128, stages=4)),
    ((4096, 4096, 4096), dict(PP, tile_n=128, tile_k=32, stages=3)),
]


def _matrix_loops(path):
    """Every innermost loop with matrix instructions, in address order (lead and lag group)."""
    from rocke.analysis.hot_loop import _matrix_count, _objdump_text, _symbols

    insts = next(iter(_symbols(_objdump_text(path)).values()))
    latest = {}
    for last, inst in enumerate(insts):
        if inst.target is not None and inst.target <= inst.address:
            first = next(
                (k for k, j in enumerate(insts) if j.address >= inst.target), None
            )
            if first is not None:
                latest[first] = max(latest.get(first, -1), last)
    cand = [
        (f, la) for f, la in sorted(latest.items()) if _matrix_count(insts[f : la + 1])
    ]
    inner = [
        (f, la)
        for f, la in cand
        if not any((g, lb) != (f, la) and f <= g and lb <= la for g, lb in cand)
    ]
    return [[i.text for i in insts[f : la + 1]] for f, la in inner]


@pytest.mark.parametrize("shape,cfg", PP_CONFIGS, ids=lambda v: str(v)[:48])
def test_atom_dma_pingpong_keeps_both_loops(shape, cfg, tmp_path):
    from rocke.helpers.compile import compile_kernel

    M, N, K = shape
    loops = []
    for name, builder, extra in (
        ("ctl", build_dma_gemm, dict(pingpong=True)),
        (
            "atom",
            build_atom_dma,
            dict(schedule="pingpong", device=DeviceProfile(256, 8)),
        ),
    ):
        kernel, _ = builder(N, M, K, arch="gfx950", **cfg, **extra)
        art = compile_kernel(kernel, arch="gfx950")
        data = (
            art.hsaco if isinstance(art.hsaco, bytes) else open(art.hsaco, "rb").read()
        )
        path = tmp_path / f"{name}.hsaco"
        path.write_bytes(data)
        try:
            loops.append(_matrix_loops(path))
        except FileNotFoundError as exc:  # no llvm-objdump on this host
            pytest.skip(str(exc))
    ctl, atom = loops
    assert len(ctl) == len(atom) == 2
    for c_loop, a_loop in zip(ctl, atom):
        assert _canon(a_loop) == _canon(c_loop)


@pytest.mark.parametrize(
    "shape,cfg",
    [
        ((4096, 4096, 2048), dict(PP, mac_prio=1, pp_order="read_first")),
        ((4096, 4096, 2048), dict(PP, dma_waves=4)),
        ((4096, 4096, 2048), dict(PP, tile_n=128, stages=3, dma_waves=4)),
        ((2000, 1936, 1024), dict(PP, epilogue="frag")),
        ((1024, 1024, 128), dict(PP, tile_m=128, tile_n=128, stages=4)),
    ],
    ids=lambda v: str(v)[:48],
)
def test_atom_dma_pingpong_is_bit_exact(shape, cfg):
    if _gpu_arch() != "gfx950":
        pytest.skip("needs a gfx950 device (LDS-DMA)")
    from rocke.helpers.tiling.kernels.tiling_gemm_general import run_general

    result = run_general(
        *shape, verify=True, bench=False, atom_dma=True, schedule="pingpong", **cfg
    )
    assert result["max_abs_diff"] == 0.0


def test_atom_dma_pingpong_lead_only_loops(tmp_path):
    """Lead-only DMA: the lead loops are equal; the lag loop lacks only the control's vmcnt, which
    waits for nothing (the lag waves issue no VMEM)."""
    from rocke.helpers.compile import compile_kernel

    M = N = K = 4096
    cfg = dict(PP, dma_waves=4)
    loops = []
    for name, builder, extra in (
        ("ctl", build_dma_gemm, dict(pingpong=True, pp_dma="lead")),
        (
            "atom",
            build_atom_dma,
            dict(schedule="pingpong", device=DeviceProfile(256, 8)),
        ),
    ):
        kernel, _ = builder(N, M, K, arch="gfx950", **cfg, **extra)
        art = compile_kernel(kernel, arch="gfx950")
        data = (
            art.hsaco if isinstance(art.hsaco, bytes) else open(art.hsaco, "rb").read()
        )
        path = tmp_path / f"{name}.hsaco"
        path.write_bytes(data)
        try:
            loops.append(_matrix_loops(path))
        except FileNotFoundError as exc:  # no llvm-objdump on this host
            pytest.skip(str(exc))
    (ctl_lead, ctl_lag), (atom_lead, atom_lag) = loops
    assert _canon(atom_lead) == _canon(ctl_lead)
    no_vm = [re.sub(r"vmcnt\(\d+\) ", "", x) for x in ctl_lag]
    assert any("vmcnt" in x for x in ctl_lag) and not any(
        "vmcnt" in x for x in atom_lag
    )
    assert _canon(atom_lag) == _canon(no_vm)


def test_plr2_loop_starts_8_byte_aligned(tmp_path):
    """`block_align` (default 8 for plr2): the hot loop start is 8-byte aligned, as the control's
    happens to be. At offset 4 mod 8 the atom kernel measured 0.990 of the control (4096^3).
    """
    from rocke.analysis.hot_loop import hot_loop_of_hsaco
    from rocke.helpers.compile import compile_kernel

    kernel, _ = build_atom_dma(
        4096,
        4096,
        4096,
        arch="gfx950",
        device=DeviceProfile(256, 8),
        **_sel(4096, 4096, 4096),
    )
    assert kernel.attrs["block_align"] == 8
    art = compile_kernel(kernel, arch="gfx950")
    assert "-align-all-blocks=3" in " ".join(art.options)
    path = tmp_path / "k.hsaco"
    path.write_bytes(
        art.hsaco if isinstance(art.hsaco, bytes) else open(art.hsaco, "rb").read()
    )
    try:
        loop = hot_loop_of_hsaco(path)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    assert loop.start % 8 == 0


def test_block_align_option():
    from rocke.helpers.compile import _comgr_options_for_kernel

    class K:
        attrs = {"block_align": 64}

    assert _comgr_options_for_kernel(K()) == ["-O3", "-mllvm", "-align-all-blocks=6"]
    K.attrs = {"block_align": 12}
    with pytest.raises(ValueError, match="power of two"):
        _comgr_options_for_kernel(K())
