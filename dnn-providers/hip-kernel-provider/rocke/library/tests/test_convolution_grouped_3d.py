# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The 3-D grouped AOT catalog and its kernels' 3-D form (CPU only)."""

import dataclasses

import pytest

from builders.common import convolution_grouped_3d as g3
from kernels.common import conv_direct_grouped as cdg
from rocke.core.ir_print import print_ir


def test_catalog_builds(monkeypatch):
    monkeypatch.setattr(g3, "require_packaged_flavor", lambda *a: None)
    symbols = set()
    for label in g3.LABELS:
        spec = g3.Gfx950Conv3dGroupedAotSpec(label)
        assert g3.supports_gfx950_conv3d_grouped_aot(spec) == (True, "ok")
        kernel = g3.build_gfx950_conv3d_grouped_aot(spec)
        depths = ["Di", "Do"] if "-wgrad-" in label else ["p_Di", "p_Do"]
        assert [p.name for p in kernel.params[-2:]] == depths
        symbols.add(kernel.name)
    assert len(symbols) == len(g3.LABELS)


@pytest.mark.parametrize(
    "bad",
    [
        g3.LABELS[0].replace("fp16", "bf16"),
        g3.LABELS[0].replace("-t64-", "-t128-"),
        g3.LABELS[0].replace("-cg4-", "-cg5-"),
        g3.LABELS[0].replace("-s1-", "-s2-"),
        g3.LABELS[0] + "x",
    ],
)
def test_refuses_foreign_labels(bad):
    spec = g3.Gfx950Conv3dGroupedAotSpec(bad)
    assert not g3.supports_gfx950_conv3d_grouped_aot(spec)[0]


def test_refuses_fields_the_label_does_not_name():
    spec = dataclasses.replace(
        g3.Gfx950Conv3dGroupedAotSpec(g3.LABELS[0]), dtype="bf16"
    )
    assert not g3.supports_gfx950_conv3d_grouped_aot(spec)[0]


def test_2d_kernels_unchanged_by_the_default():
    problem = cdg.DirectConvProblem(N=2, H=14, W=14, groups=32, cpg=8, kpg=8)
    spec = cdg.DirectConv8cSpec(problem=problem, block_groups=8, block_q=16)
    assert "_th" not in spec.kernel_name()
    ir = print_ir(cdg.build_direct_conv_8c(spec))
    assert "p_Do" not in ir


def test_2d_only_kernels_refuse_a_depth():
    problem = cdg.DirectConvProblem3d(N=2, H=14, W=14, D=4, groups=32, cpg=1, kpg=1)
    assert cdg.problem_dims_reason(problem)
