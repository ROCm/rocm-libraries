# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The native-NCDHW implicit-GEMM 1x3x3 kernel: launches, refusals and its AOT catalog
(CPU only)."""

import dataclasses
import json
from pathlib import Path

import pytest

from builders.common.convolution3d_ncdhw_ig2 import (
    INSTANCES,
    INSTANCES_GFX942,
    Gfx950Conv3dIg2AotSpec,
    build_gfx950_conv3d_ncdhw_ig2_aot,
    supports_gfx950_conv3d_ncdhw_ig2_aot,
)
from kernels.common.conv_ig2_ncdhw import (
    Ig2NcdhwProblem,
    ig2_ncdhw_arg_names,
    ig2_ncdhw_arg_values,
    ig2_ncdhw_reason,
)

_DESCRIPTORS = (
    Path(__file__).resolve().parents[3]
    / "src/engines/kernel_ingestor_engine/descriptors/rocKE"
)

CATALOGS = {"gfx950": INSTANCES, "gfx942": INSTANCES_GFX942}

# (instance, (N, C, K, D, Hi, Wi, stride), grid, threads, int kernargs): the numbers
# TestConvIg3dSpatialGeometry.cpp holds the engines' planner to.
# fmt: off
LAUNCHES = (
    (
        "conv3d_ig2-fwd-fp16-s1-t9x14x32x64-w4x1-a32-q2-p1-pg1",
        (2, 64, 45, 4, 14, 28, 1),
        (2, 26, 1),
        256,
        (401408, 51840, 282240, 64, 45, 14, 28, 14, 28, 28, 112, 8, 2, 14, 15, 4, 1, 1, 613566757, 4, 286331154, 4, 1, 2),
    ),
    (
        "conv3d_ig2-fwd-fp16-s2-t8x7x32x64-w4x1-a16-q2-p1-pg1",
        (1, 256, 921, 8, 13, 14, 2),
        (29, 7, 1),
        256,
        (745472, 4243968, 722064, 256, 921, 13, 14, 7, 7, 7, 56, 8, 1, 7, 14, 8, 1, 0, 613566757, 3, 613566757, 4, 1, 3),
    ),
    (
        "conv3d_ig2-dgrad-fp16-s1-t16x7x16x64-w4x1-a16-q1-p2-pg1",
        (2, 256, 461, 3, 9, 7, 1),
        (16, 4, 1),
        256,
        (348516, 2124288, 193536, 461, 256, 9, 7, 9, 7, 7, 54, 6, 1, 9, 10, 3, 1, 0, -954437176, 4, -1717986918, 4, 1431655766, 2),
    ),
    (
        "conv3d_ig2-dgrad-fp16-s2-t8x14x16x64-w4x1-a16-q2-p1-pg1",
        (2, 128, 460, 8, 27, 28, 2),
        (8, 28, 1),
        256,
        (2885120, 1059840, 3096576, 460, 128, 14, 14, 27, 28, 14, 224, 16, 1, 14, 15, 8, 1, 0, 613566757, 4, 286331154, 4, 1, 3),
    ),
)
# fmt: on


@pytest.mark.parametrize("label, extents, grid, threads, args", LAUNCHES)
def test_launch(label, extents, grid, threads, args):
    spec = Gfx950Conv3dIg2AotSpec(label).kernel_spec()
    problem = Ig2NcdhwProblem(*extents, dgrad=spec.dgrad)
    assert ig2_ncdhw_reason(spec, problem) is None
    assert spec.grid(problem) == grid
    assert spec.threads == threads
    values = ig2_ncdhw_arg_values(spec, problem)
    assert tuple(values.values()) == args
    assert list(values) == [n for n, _ in ig2_ncdhw_arg_names()[3:]]


@pytest.mark.parametrize(
    "arch, label", [(arch, label) for arch in CATALOGS for label in CATALOGS[arch]]
)
def test_builds(arch, label):
    spec = Gfx950Conv3dIg2AotSpec(label)
    assert supports_gfx950_conv3d_ncdhw_ig2_aot(spec, arch=arch) == (True, "ok")
    kernel = build_gfx950_conv3d_ncdhw_ig2_aot(spec, arch=arch)
    assert [p.name for p in kernel.params] == [n for n, _ in ig2_ncdhw_arg_names()]


@pytest.mark.parametrize("arch", CATALOGS)
def test_catalog_is_the_descriptors(arch):
    packed = []
    for direction in ("fwd", "dgrad"):
        bundle = f"{arch}_conv_{direction}_aot"
        path = _DESCRIPTORS / bundle / f"{bundle}_ncdhw_ig2_fp16.kdp.json"
        for kernel in json.loads(path.read_text())["kernelDescriptors"]:
            spec = Gfx950Conv3dIg2AotSpec(**kernel["kernel_source"]["spec"])
            assert spec.kernel_spec().dgrad == (direction == "dgrad")
            packed.append(spec.instance_id)
    assert tuple(packed) == CATALOGS[arch]
    names = {
        build_gfx950_conv3d_ncdhw_ig2_aot(Gfx950Conv3dIg2AotSpec(i), arch=arch).name
        for i in CATALOGS[arch]
    }
    assert len(names) == len(CATALOGS[arch])


def test_refusals():
    spec = Gfx950Conv3dIg2AotSpec(LAUNCHES[0][0]).kernel_spec()
    good = Ig2NcdhwProblem(*LAUNCHES[0][1])
    for change in (
        {"dgrad": True},
        {"sH": 2},
        {"C": 60},
        {"Wi": 13},
        {"Hi": 7},  # nine rows cross two planes of seven
        {"dtype": "bf16"},
        {"N": 1 << 14, "Hi": 512},
    ):
        assert ig2_ncdhw_reason(spec, dataclasses.replace(good, **change)), change
    # One read of eight pixels covers a tile of seven only next to an image edge.
    narrow = Gfx950Conv3dIg2AotSpec(
        "conv3d_ig2-fwd-fp16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1"
    ).kernel_spec()
    assert ig2_ncdhw_reason(narrow, dataclasses.replace(good, Wi=14)) is None
    assert ig2_ncdhw_reason(narrow, dataclasses.replace(good, Wi=21))
    cells = Gfx950Conv3dIg2AotSpec(LAUNCHES[3][0]).kernel_spec()
    layer = Ig2NcdhwProblem(*LAUNCHES[3][1], dgrad=True)
    assert ig2_ncdhw_reason(cells, dataclasses.replace(layer, Wi=29))
    for label in (
        "",
        INSTANCES[0] + "-x",
        INSTANCES[0].replace("fp16", "bf16"),
        INSTANCES[0].replace("x16x64", "x24x64"),
    ):
        assert not supports_gfx950_conv3d_ncdhw_ig2_aot(Gfx950Conv3dIg2AotSpec(label))[
            0
        ]
    other = Gfx950Conv3dIg2AotSpec(INSTANCES[0])
    assert not supports_gfx950_conv3d_ncdhw_ig2_aot(other, arch="gfx90a")[0]
