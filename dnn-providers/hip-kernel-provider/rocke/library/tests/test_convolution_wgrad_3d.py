# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The 3-D (``kd``) form of the tiled direct wgrad and its AOT catalog (CPU only)."""

import dataclasses

import pytest

from builders.common import convolution_wgrad_3d as w3
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_wgrad_tiled import (
    DirectWgradTiledSpec,
    build_direct_wgrad_tiled,
    is_valid_wgrad_tiled_spec,
)
from rocke.core.ir_print import print_ir


def _problem(n=4, hw=162, c=192, k=192):
    return DirectConvProblem(
        N=n, H=hw, W=hw, groups=1, cpg=c, kpg=k, PAD=0, dtype="bf16"
    )


# (dY planes, H = W, C, K) -> (channel tiles, splits) of each LABELS entry, the
# numbers TestConv3dWgradGeometry.cpp holds the engine's planner to (which also
# refuses the 16-channel blocks, the last three, on more input channels).
PLANS = {
    (4, 162, 192, 192): [(54, 4), (54, 9), (27, 9), (54, 1), (54, 1), (54, 18), None]
    + [(432, 1), (432, 1), (432, 3)],
    (8, 322, 96, 96): [(18, 14), (18, 14), (12, 21), (18, 1), (18, 1), (18, 56), None]
    + [(108, 1), (108, 1), (108, 10)],
    (1, 42, 384, 384): [
        (216, 1),
        (216, 1),
        (108, 2),
        (216, 1),
        (216, 1),
        (216, 2),
        None,
        (1728, 1),
        (1728, 1),
        (1728, 1),
    ],
    (1, 42, 16, 384): [None, None, None, (18, 1), (18, 1), (18, 2), None]
    + [(72, 1), (72, 1), (72, 6)],
    (4, 322, 96, 3): [None] * 6 + [(9, 114)] + [None] * 3,
}

# The slab instances of EVEN_LABELS.
EVEN_PLANS = {
    (4, 162, 192, 192): [(36, 7), (36, 7), (27, 9), (27, 8), (54, 4), (54, 4)],
    (8, 322, 96, 96): [(9, 28), (9, 28), (12, 16), (12, 18), (18, 12), (18, 12)],
    (1, 42, 384, 384): [(144, 2), (144, 1), (108, 2), (108, 2), (216, 1), (216, 1)],
    (1, 42, 16, 384): [(12, 2), (12, 1), None, None, None, None],
    (4, 322, 96, 3): [None, None, None, None, None, None],
}


@pytest.mark.parametrize("shape", list(PLANS))
def test_launch_plan(shape):
    n, hw, c, k = shape
    for label, want in zip(w3.LABELS, PLANS[shape] + EVEN_PLANS[shape], strict=True):
        spec = dataclasses.replace(
            w3.Gfx950Conv3dWgradAotSpec(label).tiled_spec(),
            problem=_problem(n, hw, c, k),
        )
        ok, _why = is_valid_wgrad_tiled_spec(spec)
        assert ok == (want is not None), label
        if ok:
            assert (spec.n_channel_tiles(), spec.n_splits()) == want, label


def test_kd_is_a_plane_factor_of_the_grid():
    flat = DirectWgradTiledSpec(problem=_problem(), slab=True, rows_per_seg=0)
    deep = dataclasses.replace(flat, kd=3)
    assert deep.n_channel_tiles() == 3 * flat.n_channel_tiles()
    assert deep.kernel_name() == flat.kernel_name() + "_kd3"
    names = [p.name for p in build_direct_wgrad_tiled(flat).params]
    assert [p.name for p in build_direct_wgrad_tiled(deep).params] == names + ["p_Do"]


@pytest.mark.parametrize(
    "knobs",
    [
        {"kd": 9},
        {"kd": 3, "l64": True},
        {"kd": 3, "problem": dataclasses.replace(_problem(), groups=2)},
        {"kpk": True, "kpad": True, "waves_k": 1, "wave_k16": 1},
        {"kd": 3, "kpk": True},
        {"wave_k16": 3, "q_groups": 4, "waves_k": 1},
        {"wave_k16": 3, "wave_c16": 3},
    ],
)
def test_refusals(knobs):
    spec = DirectWgradTiledSpec(problem=knobs.pop("problem", _problem()), **knobs)
    assert not is_valid_wgrad_tiled_spec(spec)[0]


def test_catalog_builds_and_refuses_foreign_labels(monkeypatch):
    monkeypatch.setattr(w3, "require_packaged_flavor", lambda *a: None)
    symbols = set()
    for label in w3.LABELS:
        spec = w3.Gfx950Conv3dWgradAotSpec(label)
        assert w3.supports_gfx950_conv3d_wgrad_aot(spec) == (True, "ok")
        kernel = w3.build_gfx950_conv3d_wgrad_aot(spec)
        assert kernel.params[-1].name == "p_Do"
        symbols.add(kernel.name)
        assert w3.supports_gfx950_conv3d_wgrad_aot_fold(spec)[0] == spec.is_slab
        if spec.is_slab:
            symbols.add(w3.build_gfx950_conv3d_wgrad_aot_fold2(spec).name)
            symbols.add(w3.build_gfx950_conv3d_wgrad_aot_fold8(spec).name)
    assert len(symbols) == 4 + 3 * (6 + len(w3.EVEN_LABELS))
    for bad in (
        w3.LABELS[0].replace("kd", "x").replace("bf16", "fp16"),
        w3.LABELS[0].replace("prefetch=2", "prefetch=2-kd=3"),
        w3.LABELS[0].replace("prefetch=2", "prefetch=2-nope=1"),
    ):
        assert not w3.supports_gfx950_conv3d_wgrad_aot(
            w3.Gfx950Conv3dWgradAotSpec(bad)
        )[0]


def test_2d_kernel_unchanged_by_the_default():
    spec = DirectWgradTiledSpec(problem=_problem())
    assert "kd" not in spec.kernel_name()
    ir = print_ir(build_direct_wgrad_tiled(spec))
    assert "p_Do" not in ir


def test_48_channel_wave_tile_stages_power_of_two_rows():
    spec = DirectWgradTiledSpec(
        problem=_problem(c=96, k=96), wave_k16=3, wave_c16=1, waves_k=2, waves_c=2
    )
    assert is_valid_wgrad_tiled_spec(spec) == (True, "ok")
    assert (spec.block_k, spec.block_c) == (96, 32)
    # 32 columns x 16 chunks (12 of them the tile's), over 4 waves of 64 lanes.
    assert spec.dma_instrs()[0] == 2
