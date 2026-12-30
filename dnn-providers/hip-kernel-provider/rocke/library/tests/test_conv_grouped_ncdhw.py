# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The native-NCDHW grouped 3x3x3 kernels: launches, refusals and their AOT catalog (CPU
only)."""

import dataclasses
import json
from pathlib import Path

import pytest

from builders.common.convolution_grouped_3d_ncdhw import (
    INSTANCES,
    INSTANCES_GFX942,
    Gfx950Conv3dGroupedNcdhwAotSpec,
    build_gfx950_conv3d_grouped_ncdhw_aot,
    direction_of,
    supports_gfx950_conv3d_grouped_ncdhw_aot,
)
from kernels.common.conv_grouped_ncdhw import (
    GroupedNcdhwProblem,
    grouped_ncdhw_arg_names,
    grouped_ncdhw_arg_values,
    grouped_ncdhw_reason,
)
from kernels.common.conv_grouped_ncdhw_wgrad import (
    grouped_ncdhw_wgrad_arg_names,
    grouped_ncdhw_wgrad_arg_values,
    grouped_ncdhw_wgrad_reason,
)

_DESCRIPTORS = (
    Path(__file__).resolve().parents[3]
    / "src/engines/kernel_ingestor_engine/descriptors/rocKE"
)

# (instance, (N, G, channels per group, Di, Hi, Wi), grid, threads, int kernargs): the
# numbers TestConv3dGroupedNcdhwGeometry.cpp holds the engines' planner to.
# fmt: off
LAUNCHES = (
    (
        "conv3d_grp-fwd-fp16-c4-s1-t8x7x14-w8x1-np1", (1, 32, 4, 8, 56, 55), (32, 32, 1), 512,
        (6307840, 27648, 6307840, 1, 32, 8, 56, 55, 8, 56, 55, 4, 1, 2, 1, 1, 0),
    ),
    (
        "conv3d_grp-fwd-fp16-c8-s2-t1x7x14-w1x1-np1", (2, 32, 8, 8, 29, 28), (32, 3, 8), 64,
        (6651904, 110592, 860160, 2, 32, 8, 29, 28, 4, 15, 14, 1, 1, 0, 4, 1, 2),
    ),
    (
        "conv3d_grp-dgrad-fp16-c8-s2-t4x7x14-w4x1-np1", (1, 32, 8, 15, 27, 28), (32, 2, 2), 256,
        (802816, 110592, 5806080, 1, 32, 8, 14, 14, 15, 27, 28, 1, 1, 0, 2, 1, 1),
    ),
    (
        "conv3d_grp-dgrad-fp16-c32-s1-t2x4x4-w1x1-np2", (3, 8, 32, 5, 8, 9), (16, 6, 9), 64,
        (552960, 442368, 552960, 3, 8, 5, 8, 9, 5, 8, 9, 3, 1431655766, 2, 3, 1431655766, 2),
    ),
    (
        "conv3d_grp-wgrad-fp16-c8-s1-r2x14-p1-w5-sp8", (2, 32, 8, 8, 14, 13), (96, 8, 1), 320,
        (1490944, 1490944, 1769472, 2, 32, 8, 14, 13, 8, 14, 13, 2),
    ),
    (
        "conv3d_grp-wgrad-fp16-c32-s2-r1x4-p4-w9-sp0", (1, 32, 32, 8, 8, 7), (96, 1, 1), 576,
        (917504, 131072, 1769472, 1, 32, 8, 8, 7, 4, 4, 4, 4),
    ),
)
# fmt: on


def _launch(label, extents):
    """``(spec, problem, refusal, grid, int kernargs, argument names)``."""
    aot = Gfx950Conv3dGroupedNcdhwAotSpec(label)
    spec = aot.kernel_spec()
    problem = GroupedNcdhwProblem(*extents, spec.s, direction_of(label) == "dgrad")
    if direction_of(label) == "wgrad":
        wanted = max(aot.splits, 1)
        return (
            spec,
            problem,
            grouped_ncdhw_wgrad_reason(spec, problem),
            spec.grid(problem, wanted),
            grouped_ncdhw_wgrad_arg_values(spec, problem, wanted),
            grouped_ncdhw_wgrad_arg_names(),
        )
    return (
        spec,
        problem,
        grouped_ncdhw_reason(spec, problem),
        spec.grid(problem),
        grouped_ncdhw_arg_values(spec, problem),
        grouped_ncdhw_arg_names(),
    )


@pytest.mark.parametrize("label, extents, grid, threads, args", LAUNCHES)
def test_launch(label, extents, grid, threads, args):
    spec, _, why, got, values, names = _launch(label, extents)
    assert why is None
    assert (got, spec.threads) == (grid, threads)
    assert tuple(values.values()) == args
    assert list(values) == [n for n, _ in names[3:]]


CATALOGS = {"gfx950": INSTANCES, "gfx942": INSTANCES_GFX942}


@pytest.mark.parametrize(
    "arch, label", [(arch, label) for arch, c in CATALOGS.items() for label in c]
)
def test_builds(arch, label):
    spec = Gfx950Conv3dGroupedNcdhwAotSpec(label)
    assert supports_gfx950_conv3d_grouped_ncdhw_aot(spec, arch=arch) == (True, "ok")
    kernel = build_gfx950_conv3d_grouped_ncdhw_aot(spec, arch=arch)
    names = (
        grouped_ncdhw_wgrad_arg_names()
        if direction_of(label) == "wgrad"
        else grouped_ncdhw_arg_names()
    )
    assert [p.name for p in kernel.params] == [n for n, _ in names]


@pytest.mark.parametrize("arch", CATALOGS)
def test_catalog_is_the_descriptors(arch):
    packed = []
    for direction in ("fwd", "dgrad", "wgrad"):
        bundle = f"{arch}_conv_{direction}_aot"
        path = _DESCRIPTORS / bundle / f"{bundle}_ncdhw_grouped_fp16.kdp.json"
        for kernel in json.loads(path.read_text())["kernelDescriptors"]:
            spec = Gfx950Conv3dGroupedNcdhwAotSpec(**kernel["kernel_source"]["spec"])
            assert direction_of(spec.instance_id) == direction
            packed.append(spec.instance_id)
    assert tuple(packed) == CATALOGS[arch]


@pytest.mark.parametrize("label, extents", [x[:2] for x in LAUNCHES])
def test_refuses_problems(label, extents):
    spec, good, *_ = _launch(label, extents)
    wgrad = direction_of(label) == "wgrad"
    reason = grouped_ncdhw_wgrad_reason if wgrad else grouped_ncdhw_reason
    changes = [
        {"s": 3 - good.s},
        {"cg": 4 if good.cg != 4 else 16},
        {"dtype": "bf16"},
        {"N": 1 << 14},
        {"Hi": 512} if wgrad else {"Wi": 3},
        {"dgrad": not good.dgrad},
    ]
    for change in changes:
        assert reason(spec, dataclasses.replace(good, **change)), change


def test_refuses_labels():
    for label in (
        "",
        INSTANCES[0] + "-x",
        INSTANCES[0].replace("fp16", "bf16"),
        INSTANCES[0].replace("-c4", "-c5"),
        INSTANCES[0].replace("-s1", "-s3"),
        INSTANCES[-1].replace("-w9", "-w17"),
    ):
        spec = Gfx950Conv3dGroupedNcdhwAotSpec(label)
        assert not supports_gfx950_conv3d_grouped_ncdhw_aot(spec)[0], label
    good = Gfx950Conv3dGroupedNcdhwAotSpec(INSTANCES[0])
    assert not supports_gfx950_conv3d_grouped_ncdhw_aot(good, arch="gfx90a")[0]
    other = dataclasses.replace(good, wave_size=32)
    assert not supports_gfx950_conv3d_grouped_ncdhw_aot(other)[0]
