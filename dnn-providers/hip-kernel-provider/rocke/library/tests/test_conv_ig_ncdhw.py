# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The native-NCDHW implicit-GEMM 3x1x1 / 1x1x1 kernel: launches, refusals and its AOT
catalog (CPU only)."""

import dataclasses
import json
from pathlib import Path

import pytest

from builders.common.convolution3d_ncdhw_ig import (
    INSTANCES,
    INSTANCES_GFX942,
    Gfx950Conv3dIgAotSpec,
    build_gfx950_conv3d_ncdhw_ig_aot,
    supports_gfx950_conv3d_ncdhw_ig_aot,
)
from kernels.common.conv_ig_ncdhw import (
    IgNcdhwProblem,
    build_ig_ncdhw,
    ig_ncdhw_arg_names,
    ig_ncdhw_arg_values,
    ig_ncdhw_reason,
)

from ._dense_ir_integer_walk import walk_ops

_DESCRIPTORS = (
    Path(__file__).resolve().parents[3]
    / "src/engines/kernel_ingestor_engine/descriptors/rocKE"
)

CATALOGS = {"gfx950": INSTANCES, "gfx942": INSTANCES_GFX942}

# (instance, (N, C, K, Di, Hi, Wi, Z, sD, sH, pD), grid, threads, int kernargs): the numbers
# TestConvIg3dGeometry.cpp holds the engines' planner to.
# fmt: off
LAUNCHES = (
    (
        "conv3d_ig-fwd-fp16-z3-s1-t64x64x192-w2x2-a16-mv8-akv6-pg1",
        (2, 144, 64, 16, 55, 55, 3, 2, 1, 1),
        (1, 758, 1),
        256,
        (27878400, 55296, 6195200, 144, 64, 16, 8, 1, 3025, 16, 55, 55, 2, 1, 6064, 379, 1507204883, 9, 1, 0, 1, 3, 1, 758),
    ),
    (
        "conv3d_ig-fwd-fp16-z1-s2-t32x64x128-w2x4-a16-mv4-akv2-pg1",
        (1, 256, 512, 8, 14, 13, 1, 2, 2, 0),
        (8, 7, 1),
        512,
        (745472, 262144, 200704, 256, 512, 8, 4, 7, 7, 8, 14, 13, 2, 0, 56, 2, 1, 1, 613566757, 3, 1, 2, 8, 7),
    ),
    (
        "conv3d_ig-dgrad-fp16-z3-s1-t128x64x96-w2x1-a32-mv8-akv12-pg1",
        (1, 45, 64, 16, 56, 56, 3, 1, 1, 1),
        (1, 392, 1),
        128,
        (6422528, 17280, 4515840, 64, 45, 16, 16, 1, 3136, 16, 56, 56, 1, 1, 6272, 392, 1314785907, 9, 1, 0, 1, 4, 1, 392),
    ),
    (
        "conv3d_ig-dgrad-fp16-z1-s2-t64x64x64-w2x4-a16-mv4-akv2-pg1",
        (2, 64, 128, 15, 55, 55, 1, 2, 2, 0),
        (1, 196, 1),
        512,
        (3211264, 16384, 11616000, 128, 64, 8, 8, 28, 28, 15, 55, 55, 2, 0, 3136, 7, 613566757, 3, 613566757, 5, 1, 3, 1, 196),
    ),
)
# fmt: on


@pytest.mark.parametrize("label, extents, grid, threads, args", LAUNCHES)
def test_launch(label, extents, grid, threads, args):
    spec = Gfx950Conv3dIgAotSpec(label).kernel_spec()
    problem = IgNcdhwProblem(*extents, dgrad=spec.dgrad)
    assert ig_ncdhw_reason(spec, problem) is None
    assert spec.grid(problem) == grid
    assert spec.threads == threads
    values = ig_ncdhw_arg_values(spec, problem)
    assert tuple(values.values()) == args
    assert list(values) == [n for n, _ in ig_ncdhw_arg_names()[3:]]


@pytest.mark.parametrize(
    "arch, label", [(arch, label) for arch in CATALOGS for label in CATALOGS[arch]]
)
def test_builds(arch, label):
    spec = Gfx950Conv3dIgAotSpec(label)
    assert supports_gfx950_conv3d_ncdhw_ig_aot(spec, arch=arch) == (True, "ok")
    kernel = build_gfx950_conv3d_ncdhw_ig_aot(spec, arch=arch)
    assert [p.name for p in kernel.params] == [n for n, _ in ig_ncdhw_arg_names()]


@pytest.mark.parametrize("arch", CATALOGS)
def test_catalog_is_the_descriptors(arch):
    packed = []
    for direction in ("fwd", "dgrad"):
        bundle = f"{arch}_conv_{direction}_aot"
        path = _DESCRIPTORS / bundle / f"{bundle}_ncdhw_ig_fp16.kdp.json"
        for kernel in json.loads(path.read_text())["kernelDescriptors"]:
            spec = Gfx950Conv3dIgAotSpec(**kernel["kernel_source"]["spec"])
            assert spec.kernel_spec().dgrad == (direction == "dgrad")
            packed.append(spec.instance_id)
    assert tuple(packed) == CATALOGS[arch]
    names = {
        build_gfx950_conv3d_ncdhw_ig_aot(Gfx950Conv3dIgAotSpec(i), arch=arch).name
        for i in CATALOGS[arch]
    }
    assert len(names) == len(CATALOGS[arch])


def test_refusals():
    spec = Gfx950Conv3dIgAotSpec(LAUNCHES[0][0]).kernel_spec()
    good = IgNcdhwProblem(*LAUNCHES[0][1])
    for change in (
        {"dgrad": True},
        {"Z": 1, "pD": 0},
        {"sH": 2},
        {"sD": 3},
        {"pD": 2},
        {"Hi": 1, "Wi": 7},
        {"dtype": "bf16"},
        {"N": 1 << 12, "Hi": 512},
    ):
        assert ig_ncdhw_reason(spec, dataclasses.replace(good, **change)), change
    strided = Gfx950Conv3dIgAotSpec(LAUNCHES[1][0]).kernel_spec()
    odd = dataclasses.replace(IgNcdhwProblem(*LAUNCHES[1][1]), Di=7, Hi=13)
    assert ig_ncdhw_reason(strided, odd) == "s2: every extent is odd"
    for label in (
        "",
        INSTANCES[0] + "-x",
        INSTANCES[0].replace("fp16", "bf16"),
        INSTANCES[0].replace("t32", "t24"),
    ):
        assert not supports_gfx950_conv3d_ncdhw_ig_aot(Gfx950Conv3dIgAotSpec(label))[0]
    other = Gfx950Conv3dIgAotSpec(INSTANCES[0])
    assert not supports_gfx950_conv3d_ncdhw_ig_aot(other, arch="gfx90a")[0]


@pytest.mark.parametrize(
    "atom, half", [((32, 32, 16), "32x32x8"), ((16, 16, 32), "16x16x16")]
)
def test_an_arch_without_the_wide_atom_runs_two_half_ones(atom, half) -> None:
    spec = next(
        s
        for s in (Gfx950Conv3dIgAotSpec(i).kernel_spec() for i in INSTANCES)
        if s.atom == atom and ig_ncdhw_reason(s, None, "gfx942") is None
    )

    def mfmas(arch):
        ops = (op for op in walk_ops(build_ig_ncdhw(spec, arch=arch).body))
        names = [str(op.attrs.get("op_id", op.name)) for op in ops]
        return [name for name in names if "mfma_" in name]

    wide, split = mfmas("gfx950"), mfmas("gfx942")
    assert wide and len(split) == 2 * len(wide)
    assert all("%dx%dx%d" % atom in name for name in wide)
    assert all(half in name for name in split)
