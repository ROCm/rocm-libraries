# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The baked-filter 3-D implicit-GEMM forward kernel and its AOT catalog (CPU only)."""

import dataclasses

import pytest

from builders.common import convolution_ig_3d as ig
from kernels.common import conv_implicit_gemm as cg
from kernels.common.conv_abi import conv_arg_names
from rocke.core.ir_print import print_ir


def _spec(**changes):
    return dataclasses.replace(
        ig.Gfx950Conv3dIgAotSpec(ig.LABELS[0]).igemm_spec(), **changes
    )


def test_catalog_builds_and_refuses_foreign_labels(monkeypatch):
    monkeypatch.setattr(ig, "require_packaged_flavor", lambda *a: None)
    names = [name for name, _ in conv_arg_names(direction="fwd", is_3d=True)]
    symbols = set()
    for label in ig.LABELS:
        spec = ig.Gfx950Conv3dIgAotSpec(label)
        assert ig.supports_gfx950_conv3d_ig_aot(spec) == (True, "ok")
        kernel = ig.build_gfx950_conv3d_ig_aot(spec)
        assert [p.name for p in kernel.params] == names
        symbols.add(kernel.name)
    assert len(symbols) == len(ig.LABELS)
    for bad in (
        ig.LABELS[0].replace("bf16", "fp16"),
        ig.LABELS[0].replace("c16", "c12"),
        ig.LABELS[0].replace("w2x2", "w3x2"),
        ig.LABELS[0].replace("t64", "t64x"),
    ):
        assert not ig.supports_gfx950_conv3d_ig_aot(ig.Gfx950Conv3dIgAotSpec(bad))[0]


def test_fixed_filter_names_the_filter_and_defaults_off():
    spec = _spec()
    assert spec.kernel_name().endswith("_ff3x3x3c16")
    plain = _spec(fixed_filter=False)
    assert "_ff" not in plain.kernel_name()
    ir = print_ir(cg.build_implicit_gemm_conv(spec))
    assert ir != print_ir(cg.build_implicit_gemm_conv(plain))


@pytest.mark.parametrize(
    "changes",
    [
        {"problem": {"pH": 1}},
        {"problem": {"sD": 2}},
        {"problem": {"dW": 2}},
        {"problem": {"groups": 2}},
        {"async_dma": True, "prefetch_global_regs": False},
        {"split_k": 2},
    ],
)
def test_refusals(changes):
    changes = dict(changes)
    problem = dataclasses.replace(_spec().problem, **changes.pop("problem", {}))
    ok, why = cg.is_valid_spec(_spec(problem=problem, **changes))
    assert not ok, why


def test_fixed_filter_is_3d_only():
    problem = cg.ConvProblem(N=1, Hi=42, Wi=42, C=16, K=384, Y=3, X=3)
    assert not cg.is_valid_spec(_spec(problem=problem))[0]


@pytest.mark.parametrize("c", [8, 16, 24, 48, 96])
def test_k_decode_reciprocals_are_exact(c):
    spec = _spec(problem=dataclasses.replace(_spec().problem, C=c))
    for d, top in cg._fixed_filter_divisors(spec):
        mult, shift = cg._reciprocal(d, top)
        assert all(v * mult >> shift == v // d for v in range(top))
