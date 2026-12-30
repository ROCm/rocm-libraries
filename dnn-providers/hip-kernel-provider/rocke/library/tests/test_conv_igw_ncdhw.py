# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The native-NCDHW implicit-GEMM backward-weight kernel: launches, refusals and its AOT
catalog (CPU only)."""

import dataclasses
import json
from pathlib import Path

import pytest

from builders.common.convolution3d_ncdhw_igw import (
    INSTANCES,
    INSTANCES_GFX942,
    INSTANCES_GFX942_V2,
    INSTANCES_V2,
    Gfx950Conv3dIgwAotSpec,
    build_gfx950_conv3d_ncdhw_igw_aot,
    build_gfx950_conv3d_ncdhw_igw_aot_fold,
    supports_gfx950_conv3d_ncdhw_igw_aot,
    supports_gfx950_conv3d_ncdhw_igw_aot_fold,
)
from kernels.common.conv_igw_ncdhw import (
    IgwFoldSpec,
    IgwProblem,
    IgwSpec,
    igw_arg_names,
    igw_arg_values,
    igw_fold_arg_names,
    igw_fold_arg_values,
    igw_fold_reason,
    igw_pieces,
    igw_reason,
)

_DESCRIPTORS = (
    Path(__file__).resolve().parents[3]
    / "src/engines/kernel_ingestor_engine/descriptors/rocKE"
)
_CATALOG = [("gfx950", label) for label in INSTANCES + INSTANCES_V2] + [
    ("gfx942", label) for label in INSTANCES_GFX942 + INSTANCES_GFX942_V2
]

# (instance, (N, C, K, Di, Hi, Wi, Z, Y, X, sD, sH), grid, threads, int kernargs, the fold's
# grid and int kernargs): the numbers TestConvIgw3dGeometry.cpp holds the engine's planner to.
# fmt: off
LAUNCHES = (
    (
        "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split",
        (2, 230, 128, 8, 27, 29, 3, 1, 1, 1, 1),
        (2, 6, 24),
        512,
        (5762880, 3207168, 8478720, 230, 128, 1440720, 0, 6264, 783, 801792, 0, 6264, 783, 2, 8, 8, 783, 783, 52, 1, 2, 13, 24, 2, 6, 1, 0, 1, 1, 991146300, 4, 1431655766, 5, 1, 1, 1431655766, 4),
        (44, 1, 1),
        (88320, 24),
    ),
    (
        "conv3d_igw-fp16-f3x1-s2x1-t32x32-k2x64-w2x2-a16-pg1-single",
        (1, 45, 65, 7, 14, 13, 3, 1, 1, 2, 1),
        (3, 2, 1),
        256,
        (114660, 94640, 17550, 45, 65, 57330, 0, 1274, 182, 47320, 0, 728, 182, 1, 7, 4, 182, 182, 6, 1, 2, 3, 1, 3, 2, 1, 0, 1, 1, 1431655766, 2, 1, 0, 1431655766, 2, 1431655766, 3),
        None,
        (),
    ),
    (
        "conv3d_igw-fp16-f3x3-s2x2-t14x128-k4x16-w2x4-a32-pg1-split",
        (3, 128, 230, 9, 55, 56, 1, 3, 3, 2, 2),
        (2, 10, 16),
        512,
        (21288960, 5409600, 16957440, 128, 230, 3548160, 6160, 27720, 56, 901600, 784, 3920, 28, 3, 55, 28, 56, 28, 210, 5, 7, 2, 16, 2, 10, -1717986918, 3, 613566757, 3, 1, 1, 1, 4, 1, 1, -1717986918, 5),
        (130, 1, 1),
        (264960, 16),
    ),
    (
        "conv3d_igw-fp16-f1x1-s2x2-t64x64-k8x8-w2x2-a16-pg2-single",
        (1, 256, 512, 5, 13, 14, 1, 1, 1, 2, 2),
        (8, 4, 1),
        256,
        (465920, 150528, 262144, 256, 512, 232960, 364, 910, 14, 75264, 49, 147, 7, 1, 13, 7, 14, 7, 3, 3, 1, 1, 1, 8, 4, 1431655766, 2, 1, 0, 1, 0, 1, 0, 1, 3, 1, 5),
        None,
        (),
    ),
    (
        "conv3d_igw-fp16-f3x3-s1x1-t16x64-k8x8-w2x2-a16-pg1-single",
        (1, 65, 130, 1, 14, 14, 1, 3, 3, 1, 1),
        (3, 5, 1),
        256,
        (25480, 50960, 152100, 65, 130, 12740, 196, 196, 14, 25480, 196, 196, 14, 1, 14, 14, 14, 14, 4, 1, 2, 2, 1, 3, 5, 1, 0, 1, 1, 1, 1, 1, 0, 1431655766, 2, 286331154, 4),
        None,
        (),
    ),
    (
        "conv3d_igw-fp16-f3x7x7-s2x2-t9x64-k8x8-w2x2-a16-pg2-split-u16b256y4",
        (2, 3, 65, 5, 55, 56, 3, 7, 7, 1, 2),
        (2, 1, 128),
        256,
        (184800, 1019200, 14676480, 9, 65, 46200, 3080, 15400, 56, 254800, 784, 3920, 28, 2, 55, 28, 56, 28, 160, 5, 4, 4, 128, 2, 1, -1717986918, 3, 1, 2, 1, 2, 1, 7, 1, 1, 1, 1),
        (56, 1, 1),
        (28665, 128),
    ),
    (
        "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split-u16b256y4",
        (1, 45, 64, 16, 56, 56, 3, 1, 1, 1, 1),
        (1, 2, 128),
        512,
        (4515840, 6422528, 4423680, 45, 64, 2257920, 0, 50176, 3136, 3211264, 0, 50176, 3136, 1, 16, 16, 3136, 3136, 196, 1, 4, 49, 128, 1, 2, 1, 0, 1, 2, 1314785907, 6, 1, 7, 1, 0, 1, 1),
        (17, 1, 1),
        (8640, 128),
    ),
)
LAUNCHES_GFX942 = (
    (
        "conv3d_igw-fp16-f3x1-s1x1-t21x32-k4x112-w2x2-a16-pg1-single",
        (2, 460, 256, 8, 14, 14, 3, 1, 1, 1, 1),
        (8, 22, 1),
        256,
        (2885120, 1605632, 706560, 460, 256, 721280, 0, 1568, 196, 401408, 0, 1568, 196, 2, 8, 8, 196, 196, 8, 1, 2, 2, 1, 8, 22, 1, 0, 1, 1, 1, 1, 1, 0, 1, 3, 1952257862, 8),
        None,
        (),
    ),
    (
        "conv3d_igw-fp16-f3x1-s1x1-t32x64-k4x32-w2x2-a16-pg2-split-u8b256y8",
        (2, 230, 128, 16, 28, 28, 3, 1, 1, 1, 1),
        (2, 8, 16),
        256,
        (11540480, 6422528, 5652480, 230, 128, 2885120, 0, 12544, 784, 1605632, 0, 12544, 784, 2, 16, 16, 784, 784, 200, 1, 4, 25, 16, 2, 8, 1, 0, 1, 2, 1202590843, 5, 1, 4, 1, 1, 1, 4),
        (345, 1, 1),
        (88320, 16),
    ),
    (
        "conv3d_igw-fp16-f3x3-s1x1-t7x64-k4x32-w2x2-a32-pg1-split",
        (2, 128, 230, 16, 28, 28, 1, 3, 3, 1, 1),
        (4, 19, 8),
        256,
        (6422528, 11540480, 8478720, 128, 230, 1605632, 784, 12544, 28, 2885120, 784, 12544, 28, 2, 28, 28, 28, 28, 224, 16, 7, 1, 8, 4, 19, 1, 4, 613566757, 3, 1, 0, 1, 3, 1, 2, -1356305461, 7),
        (130, 1, 1),
        (264960, 8),
    ),
    (
        "conv3d_igw-fp16-f3x3-s2x2-t7x128-k8x8-w2x2-a16-pg2-split",
        (3, 128, 460, 9, 27, 28, 1, 3, 3, 2, 2),
        (4, 19, 8),
        256,
        (5225472, 2704800, 16957440, 128, 460, 870912, 1512, 6804, 28, 450800, 196, 980, 14, 3, 27, 14, 28, 14, 60, 5, 2, 2, 8, 4, 19, -1717986918, 3, 1, 1, 1, 1, 1, 3, 1, 2, -1356305461, 7),
        (259, 1, 1),
        (529920, 8),
    ),
    (
        "conv3d_igw-fp16-f7x7-s2x2-t3x32-k8x16-w2x2-a16-pg2-split-u8b256y8",
        (1, 3, 45, 16, 111, 112, 1, 7, 7, 1, 2),
        (2, 1, 152),
        256,
        (1193472, 4515840, 4021920, 3, 45, 596736, 12432, 198912, 112, 2257920, 3136, 50176, 56, 1, 111, 56, 112, 56, 448, 16, 7, 4, 152, 2, 1, 1, 4, 613566757, 3, 1, 2, -1356305461, 8, 1, 1, 1, 1),
        (26, 1, 1),
        (6615, 152),
    ),
    (
        "conv3d_igw-fp16-f3x7x7-s2x2-t3x64-k8x8-w2x2-a16-pg2-split-u16b256y4",
        (2, 3, 65, 5, 55, 56, 3, 7, 7, 1, 2),
        (2, 3, 48),
        256,
        (184800, 1019200, 5503680, 9, 65, 46200, 3080, 15400, 56, 254800, 784, 3920, 28, 2, 55, 28, 56, 28, 160, 5, 4, 4, 48, 2, 3, -1717986918, 3, 1, 2, 1, 2, 1431655766, 6, 1, 1, 1431655766, 3),
        (56, 1, 1),
        (28665, 48),
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "arch, label, extents, grid, threads, args, fold_grid, fold_args",
    [("gfx950", *launch) for launch in LAUNCHES]
    + [("gfx942", *launch) for launch in LAUNCHES_GFX942],
)
def test_launch(arch, label, extents, grid, threads, args, fold_grid, fold_args):
    spec = Gfx950Conv3dIgwAotSpec(label).kernel_spec()
    problem = IgwProblem(*extents)
    assert igw_reason(spec, problem, arch) is None
    pieces = igw_pieces(spec, problem, arch)
    assert spec.grid(problem, pieces) == grid
    assert spec.threads == threads
    values = igw_arg_values(spec, problem, pieces)
    assert tuple(values.values()) == args
    assert list(values) == [n for n, _ in igw_arg_names()[3:]]
    if spec.split:
        elements = problem.K * problem.C * spec.tz * spec.taps
        fold_spec = Gfx950Conv3dIgwAotSpec(label).fold_spec()
        assert fold_spec.grid(elements) == fold_grid
        fold = igw_fold_arg_values(problem, pieces)
        assert tuple(fold.values()) == fold_args
        assert list(fold) == [n for n, _ in igw_fold_arg_names()[2:]]


@pytest.mark.parametrize("arch, label", _CATALOG)
def test_builds(arch, label):
    spec = Gfx950Conv3dIgwAotSpec(label)
    split = spec.kernel_spec().split
    assert supports_gfx950_conv3d_ncdhw_igw_aot(spec, arch=arch) == (True, "ok")
    kernel = build_gfx950_conv3d_ncdhw_igw_aot(spec, arch=arch)
    assert [p.name for p in kernel.params] == [n for n, _ in igw_arg_names()]
    assert supports_gfx950_conv3d_ncdhw_igw_aot_fold(spec, arch=arch)[0] == split
    if split:
        fold = build_gfx950_conv3d_ncdhw_igw_aot_fold(spec, arch=arch)
        assert [p.name for p in fold.params] == [n for n, _ in igw_fold_arg_names()]


@pytest.mark.parametrize(
    "arch, kinds, instances",
    (
        (
            "gfx950",
            ("single", "split", "single_v2", "split_v2"),
            INSTANCES + INSTANCES_V2,
        ),
        (
            "gfx942",
            ("single", "split", "split_v2"),
            INSTANCES_GFX942 + INSTANCES_GFX942_V2,
        ),
    ),
)
def test_catalog_is_the_descriptors(arch, kinds, instances):
    packed = {}
    bundle = f"{arch}_conv_wgrad_aot"
    for kind in kinds:
        path = _DESCRIPTORS / bundle / f"{bundle}_ncdhw_igw_{kind}_fp16.kdp.json"
        kind = kind.removesuffix("_v2")
        for kernel in json.loads(path.read_text())["kernelDescriptors"]:
            launches = kernel.get("sources") or {"conv": kernel["kernel_source"]}
            assert len(launches) == (2 if kind == "split" else 1)
            for launch in launches.values():
                spec = Gfx950Conv3dIgwAotSpec(**launch["spec"])
                assert spec.kernel_spec().split == (kind == "split")
                packed[spec.instance_id] = kernel["metadata"]["threads"]
    assert tuple(sorted(packed, key=packed.get)) == instances


def test_shared_gradient_launch():
    names = {
        build_gfx950_conv3d_ncdhw_igw_aot(Gfx950Conv3dIgwAotSpec(i)).name
        for i in INSTANCES + INSTANCES_V2
    }
    # One of them is a shipped gradient launch with another fold.
    assert len(names) == len(INSTANCES + INSTANCES_V2) - 1


def test_refuses_rows_that_reach_past_an_odd_tensor():
    """Every row before the last of X's tile must end inside X when its element count is
    odd: the last dword holds an element that is not X's, and dY's zeros keep an Inf or a
    NaN there alive."""
    why = "a row's tiles reach past the end of an odd tensor"
    short = IgwProblem(1, 3, 64, 9, 1, 9, 3, 1, 1)
    for label in INSTANCES[:2]:
        spec = Gfx950Conv3dIgwAotSpec(label).kernel_spec()
        assert spec.ct == 64
        assert igw_reason(spec, short) == why
        assert igw_reason(spec, dataclasses.replace(short, Wi=31)) == why
        # A second row still inside X, or an even count.
        assert igw_reason(spec, dataclasses.replace(short, Wi=33)) is None
        for even in ({"N": 2}, {"C": 2}, {"Di": 8}, {"Wi": 10}):
            assert igw_reason(spec, dataclasses.replace(short, **even)) is None
    for label in INSTANCES_GFX942[:4]:
        spec = Gfx950Conv3dIgwAotSpec(label).kernel_spec()
        problem = dataclasses.replace(short, Wi=spec.ct // 2 - 1)
        assert igw_reason(spec, problem, "gfx942") == why
        assert igw_reason(spec, dataclasses.replace(problem, N=2), "gfx942") is None
    # The other filters mask a row's end, or never use the element.
    image = Gfx950Conv3dIgwAotSpec(INSTANCES[4]).kernel_spec()
    assert igw_reason(image, IgwProblem(1, 3, 64, 9, 3, 3, 1, 3, 3)) is None
    strided = Gfx950Conv3dIgwAotSpec(INSTANCES[6]).kernel_spec()
    assert igw_reason(strided, IgwProblem(1, 3, 64, 9, 3, 3, sD=2, sH=2)) is None


def test_filter_planes_and_folds():
    planes = Gfx950Conv3dIgwAotSpec(INSTANCES_V2[1]).kernel_spec()
    image = Gfx950Conv3dIgwAotSpec(INSTANCES_V2[0]).kernel_spec()
    assert (planes.tz, planes.taps, image.tz, image.taps) == (3, 49, 1, 49)
    stem = IgwProblem(2, 3, 64, 16, 112, 112, 3, 7, 7, 1, 2)
    assert igw_reason(planes, stem) is None
    assert igw_reason(planes, dataclasses.replace(stem, sD=2)) is None
    assert igw_reason(planes, dataclasses.replace(stem, Z=1)) == "another filter"
    assert igw_reason(image, stem) == "another filter"
    assert igw_reason(image, dataclasses.replace(stem, Z=1)) is None
    # Three planes of a single column, or one output row to a tile, are not built.
    assert igw_reason(IgwSpec(tz=3)) == "filter planes"
    assert "first input row" in igw_reason(IgwSpec(tr=7, tc=7, nc=3, rt=1, ct=64))
    assert IgwFoldSpec().kernel_name() == "igw_fold_u8_b256"
    assert IgwFoldSpec(16, 256, ways=4).grid(8640) == (17, 1, 1)
    assert igw_fold_reason(IgwFoldSpec(16, 256, ways=4)) is None
    for bad in (IgwFoldSpec(0), IgwFoldSpec(ways=3), IgwFoldSpec(threads=2048)):
        assert igw_fold_reason(bad)
    for label in (
        INSTANCES_V2[5] + "-u16b256y4",
        INSTANCES[1] + "-u16b256y3",
        INSTANCES[1] + "-u64b256y4",
        INSTANCES[1].replace("f3x1", "f3x3x1"),
    ):
        assert not supports_gfx950_conv3d_ncdhw_igw_aot(Gfx950Conv3dIgwAotSpec(label))[
            0
        ], label


def test_refusals():
    depth = Gfx950Conv3dIgwAotSpec(LAUNCHES[0][0]).kernel_spec()
    good = IgwProblem(*LAUNCHES[0][1])
    for change in (
        {"Z": 1},
        {"Z": 1, "Y": 3, "X": 3},
        {"Y": 3},
        {"sH": 2},
        {"sD": 2},
        {"dtype": "bf16"},
        {"C": 0},
        {"N": 1 << 12, "Hi": 512},
    ):
        assert igw_reason(depth, dataclasses.replace(good, **change)), change
    strided = Gfx950Conv3dIgwAotSpec(LAUNCHES[2][0]).kernel_spec()
    problem = IgwProblem(*LAUNCHES[2][1])
    assert igw_reason(strided, dataclasses.replace(problem, sH=1)) == "stride"
    assert igw_reason(strided, dataclasses.replace(problem, sD=1)) is None
    # A piece needs a K tile, and every chiplet a piece.
    few = IgwProblem(1, 64, 64, 1, 28, 28, 1, 3, 3, 1, 2)
    assert strided.tiles(few) < 8 and igw_pieces(strided, few) == 0
    # The last tile's shifted columns must start inside the row.
    wide = IgwSpec(tr=7, tc=7, nc=3, rt=8, ct=8)
    assert igw_reason(wide, IgwProblem(1, 3, 64, 1, 10, 10, 1, 7, 7)) == (
        "a filter column leaves the row before its last tile"
    )
    for label in (
        "",
        INSTANCES[0] + "-x",
        INSTANCES[0].replace("fp16", "bf16"),
        INSTANCES[0].replace("x64-k", "x72-k"),
    ):
        assert not supports_gfx950_conv3d_ncdhw_igw_aot(Gfx950Conv3dIgwAotSpec(label))[
            0
        ]
    other = Gfx950Conv3dIgwAotSpec(INSTANCES[0])
    assert not supports_gfx950_conv3d_ncdhw_igw_aot(other, arch="gfx90a")[0]


def test_gfx942_fills_one_round():
    """At most one round of workgroups on the 38 units of a chiplet, unless it leaves over a
    third of them idle; gfx950 rounds to the nearest."""
    spec = Gfx950Conv3dIgwAotSpec(INSTANCES_GFX942[-2]).kernel_spec()
    assert spec.split and (spec.nc, spec.tile_n) == (3, 32)
    for tiles, gfx942, gfx950 in (
        (1, 38, 32),
        (8, 4, 4),
        (12, 3, 3),
        (13, 2, 2),
        (15, 2, 2),
        (20, 2, 2),
        (24, 2, 1),
        (25, 2, 1),
        (26, 1, 1),
        (40, 1, 1),
    ):
        problem = IgwProblem(8, 3, 32 * tiles, 16, 112, 112, 1, 7, 7, 1, 2)
        assert igw_pieces(spec, problem, "gfx942") == 8 * gfx942, tiles
        assert igw_pieces(spec, problem) == 8 * gfx950, tiles
