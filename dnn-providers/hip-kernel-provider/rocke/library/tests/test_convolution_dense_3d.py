# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The 3-D dense kernel's launch geometry and its AOT catalog (CPU only)."""

import dataclasses

import pytest

from builders.common import convolution_dense_3d as d3
from kernels.common import conv_direct3d_rr_mfma as rr

BUILDERS = {
    "conv": d3.build_gfx950_conv3d_dense_aot,
    "fmt": d3.build_gfx950_conv3d_dense_aot_fmt,
    "stack": d3.build_gfx950_conv3d_dense_aot_stack,
    "fold": d3.build_gfx950_conv3d_dense_aot_fold,
}
SUPPORTS = {
    "conv": d3.supports_gfx950_conv3d_dense_aot,
    "fmt": d3.supports_gfx950_conv3d_dense_aot_fmt,
    "stack": d3.supports_gfx950_conv3d_dense_aot_stack,
    "fold": d3.supports_gfx950_conv3d_dense_aot_fold,
}

# (direction, forward-equivalent N, Di, Hi, Wi, C, K) -> (items, weight bytes,
# partial bytes) of each LABELS entry of the direction (None: refused): the numbers
# TestConv3dDenseGeometry.cpp holds the engines' planner to.
PLANS = {
    ("fwd", 1, 6, 162, 162, 192, 192): [
        None,
        None,
        None,
        None,
        None,
        (720, 1990656, 0),
        None,
        (460, 1990656, 0),
        None,
        None,
        None,
        None,
        None,
        (960, 1990656, 0),
    ],
    ("fwd", 2, 3, 42, 42, 384, 384): [
        (36, 7962624, 0),
        (72, 7962624, 9830400),
        (216, 7962624, 29491200),
        (180, 7962624, 14745600),
        (48, 7962624, 0),
        (72, 7962624, 0),
        (432, 7962624, 29491200),
        (48, 7962624, 0),
        None,
        None,
        None,
        None,
        (84, 7962624, 0),
        (96, 7962624, 0),
    ],
    ("fwd", 1, 6, 322, 322, 96, 96): [
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        (920, 552960, 0),
        None,
        None,
        None,
        None,
        None,
    ],
    ("fwd", 1, 6, 322, 322, 96, 3): [
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        (920, 184320, 0),
        (800, 184320, 0),
        (800, 92160, 0),
        None,
        None,
    ],
    ("dgrad", 1, 4, 160, 160, 192, 192): [
        None,
        (756, 1990656, 0),
        (972, 1990656, 0),
        None,
        (1296, 1990656, 0),
        None,
        None,
        None,
        None,
        (1512, 1990656, 0),
    ],
    ("dgrad", 2, 2, 80, 80, 384, 384): [
        None,
        (528, 7962624, 0),
        (672, 7962624, 0),
        (648, 7962624, 0),
        (864, 7962624, 0),
        (1728, 7962624, 165249024),
        None,
        None,
        (1008, 7962624, 0),
        (1008, 7962624, 0),
    ],
    ("dgrad", 1, 4, 320, 320, 96, 96): [
        (1518, 552960, 0),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ],
    ("dgrad", 1, 4, 320, 320, 3, 96): [
        None,
        None,
        None,
        None,
        None,
        None,
        (1518, 110592, 0),
        None,
        None,
        None,
    ],
    ("dgrad", 1, 1, 40, 40, 384, 16): [
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        (90, 663552, 1016064),
        None,
        None,
    ],
}


def plan(label, shape):
    spec = d3.Gfx950Conv3dDenseAotSpec(label)
    base = spec.rr_spec()
    n, di, hi, wi, c, k = shape
    pad = base.problem.pad
    p = rr.Rr3dProblem(n, di, hi, wi, c, k, pad=pad)
    if base.problem.kz == 1:
        if (3 * c + 7) // 8 * 8 != d3.STACK_CHANNELS:
            return None
        p = rr.Rr3dProblem(n, p.Do, hi, wi, d3.STACK_CHANNELS, k, pad=pad, kz=1)
    s = dataclasses.replace(base, problem=p)
    if rr.rr3d_reason(s):
        return None
    return s.items(), s.weight_bytes(), s.partial_bytes()


def plans(direction, shape):
    return [plan(x, shape) for x in d3.LABELS if f"-g1-{direction}-" in x]


@pytest.mark.parametrize("shape", list(PLANS))
def test_launch_plan(shape):
    assert plans(shape[0], shape[1:]) == PLANS[shape]


def test_format_launch():
    """The filter's 16-byte granules, four a lane."""
    p = rr.Rr3dProblem(1, 6, 162, 162, 192, 192)
    grid, group = rr.Rr3dWfmtSpec("bf16", 3, 4).launch_geometry(p)
    assert (grid, group) == ((122, 1, 1), (256, 1, 1))


def test_catalog_builds_unique_symbols(monkeypatch):
    monkeypatch.setattr(d3, "require_packaged_flavor", lambda *a: None)
    symbols, want = set(), 0
    for label in d3.LABELS:
        spec = d3.Gfx950Conv3dDenseAotSpec(label)
        launches = spec.launches()
        for launch, build in BUILDERS.items():
            assert SUPPORTS[launch](spec)[0] == (launch in launches), (label, launch)
            if launch in launches:
                symbols.add(build(spec).name)
                want += 1
            else:
                with pytest.raises(ValueError):
                    build(spec)
    assert len(symbols) == want


@pytest.mark.parametrize(
    "old,new",
    [
        ("bf16", "fp16"),
        ("wp=10", "wp=12"),
        ("fwd", "wgrad"),
        ("k4w=true", "k4w=false"),
        ("k4w=true", "nope=1"),
        ("kw16=2", "kw16=2-kw16=2"),
        ("kw16=2-", ""),
    ],
)
def test_foreign_labels_are_refused(old, new):
    spec = d3.Gfx950Conv3dDenseAotSpec(d3.LABELS[0].replace(old, new))
    assert not d3.supports_gfx950_conv3d_dense_aot(spec)[0]


@pytest.mark.parametrize(
    "shape,knobs",
    [
        ((1, 6, 34, 34, 100, 128), {"kw16": 2, "k4w": True}),  # C not in 32s
        ((1, 6, 34, 34, 96, 128), {"kw16": 2, "k4w": True}),  # odd halves, no c32
        ((1, 6, 34, 34, 64, 100), {"kw16": 2, "k4w": True}),  # K not in tiles
        ((1, 6, 34, 34, 64, 96), {"kw16": 3, "wp": 8}),  # registers
        ((1, 6, 34, 34, 64, 128), {"kw16": 2, "k4w": True, "split": 6}),
        ((8, 40, 2002, 2002, 64, 128), {"kw16": 2, "k4w": True}),  # i32 bytes
        # one K wave holds at most 16 channels
        ((1, 6, 34, 34, 64, 128), {"kw16": 2, "wp": 7, "k1w": True}),
        # partials of fewer than 16 channels
        ((1, 6, 34, 34, 384, 12), {"kw16": 1, "k_small": True, "split": 3}),
    ],
)
def test_kernel_refusals(shape, knobs):
    assert rr.rr3d_reason(rr.Rr3dSpec(rr.Rr3dProblem(*shape), **knobs))
