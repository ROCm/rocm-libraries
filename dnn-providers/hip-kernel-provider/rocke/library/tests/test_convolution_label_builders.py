# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The refusals of the label-carried conv AOT builders: the generic direct label
family and its ordinal-tagged catalog instances
(``builders/common/convolution_direct_label.py``), the implicit-GEMM label
instances (``builders/common/convolution_implicit_label.py``) and the flex
transpose launch of the native-NCHW builder
(``builders/common/convolution_nchw_native.py``).

One case per rule, each through the builder's public predicate (``supports_*``)
and, for a sample, its ``build_*`` entry, on an otherwise packageable instance.
Host-only (no build)."""

from __future__ import annotations

import dataclasses
from dataclasses import replace

import pytest

from builders.common import convolution_backward_data as bwd
from builders.common import convolution_direct_label as dl
from builders.common import convolution_forward as fwd
from builders.common import convolution_implicit_label as il
from builders.common import convolution_nchw_native as cn
from kernels.conv import direct_aot_jobs as daj
from kernels.conv.kernel_identity import KernelIdentity

_RR = (
    "fwd-direct_fwd_rr_mfma-bf16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-c64=true-chunk=true"
    "-k4w=true-kw16=2-wave64-gfx950-llvm24"
)
_DW = (
    "dgrad-direct_depthwise_dgrad_win-bf16-2d-f3x3-p1x1-s1x1-d1x1-c16k16"
    "-block_h=14-block_waves=8-mfma=true-prefetch_rows=2-w_fold=2-wave64-gfx950-llvm24"
)
_IG_FWD = (
    "fwd-implicit_gemm-fp16-2d-t128x128x32-w4x2-a32x32x16-v8x8x8-compv4-cshuffle"
    "-grp-wave64-gfx950-llvm24"
)
_IG_DGRAD = (
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w1x2-a16x16x32-v8x8x8-compv3-cshuffle"
    "-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24"
)
_FLEX = (
    "dgrad-direct_dgrad_flex_mfma-bf16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-bk=256-split_c=1"
    "-wave64-gfx950-llvm24"
)
_FLEX_WT = _FLEX.replace("-split_c=1-", "-split_c=1-wt=true-")
_RR_WT8 = (
    "fwd-direct_fwd_rr_mfma-bf16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-chunk=true-k4w=true"
    "-kw16=3-wt8=true-wave64-gfx950-llvm24"
)
_FLEX_FWD = (
    "fwd-direct_fwd_flex_mfma-bf16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-bk=256-split_c=1"
    "-wave64-gfx950-llvm24"
)


def _label_spec(label: str, **fields) -> dl.Gfx950ConvDirectLabelAotSpec:
    kw = dict(fields)
    if "dtype" not in kw:
        kw["dtype"] = KernelIdentity.from_label(label).dtype_a
    return dl.Gfx950ConvDirectLabelAotSpec(instance_id=label, **kw)


def test_the_packageable_samples_are_accepted():
    for label in (_RR, _DW):
        assert dl.direct_label_reason(label) is None, label
        assert dl.supports_gfx950_conv_direct_label_aot(_label_spec(label)) == (
            True,
            "ok",
        )
    assert dl.supports_gfx950_conv_direct_label_aot_rr_wfmt(_label_spec(_RR)) == (
        True,
        "ok",
    )


@pytest.mark.parametrize(
    "label, reason",
    [
        ("garbage", "not a rocKE label"),
        (_RR.replace("-gfx950-", "-gfx942-"), "not a gfx950 wave64 identity"),
        (_RR.replace("-wave64-", "-wave32-"), "not a gfx950 wave64 identity"),
        (_IG_FWD, "implicit_gemm is not a packaged label family"),
        (_RR.replace("-bf16-", "-fp32-"), "fp16 or bf16 operands only"),
        (
            replace(KernelIdentity.from_label(_RR), dtype_b="fp16").label(),
            "fp16 or bf16 operands only",
        ),
    ],
)
def test_direct_label_refusals(label, reason):
    assert dl.direct_label_reason(label).startswith(reason)
    ok, why = dl.supports_gfx950_conv_direct_label_aot(_label_spec(label, dtype="bf16"))
    assert not ok and why.startswith(reason), why


@pytest.mark.parametrize(
    "fields, arch, reason",
    [
        ({}, "gfx942", "label instances are packaged for gfx950"),
        (dict(layout="NCHW"), "gfx950", "layout / kernel_family must be 'NHWC' / 3"),
        (dict(kernel_family=2), "gfx950", "layout / kernel_family must be 'NHWC' / 3"),
        (dict(dtype="fp16"), "gfx950", "dtype / wave size disagree with the label"),
        (dict(wave_size=32), "gfx950", "dtype / wave size disagree with the label"),
    ],
)
def test_direct_label_spec_refusals(fields, arch, reason):
    spec = _label_spec(_RR, **fields)
    ok, why = dl.supports_gfx950_conv_direct_label_aot(spec, arch=arch)
    assert not ok and why.startswith(reason), why
    with pytest.raises(ValueError, match="invalid label instance"):
        dl.build_gfx950_conv_direct_label_aot(spec, arch=arch)


def test_direct_label_refuses_another_type():
    ok, why = dl.supports_gfx950_conv_direct_label_aot(object())
    assert not ok and why == "expected Gfx950ConvDirectLabelAotSpec"


@pytest.mark.parametrize(
    "supports, build",
    [
        (
            dl.supports_gfx950_conv_direct_label_aot_rr_wfmt,
            dl.build_gfx950_conv_direct_label_aot_rr_wfmt,
        ),
        (
            dl.supports_gfx950_conv_direct_label_aot_rr_wfmt_dg,
            dl.build_gfx950_conv_direct_label_aot_rr_wfmt_dg,
        ),
    ],
)
def test_only_an_rr_label_has_a_weight_format_launch(supports, build):
    spec = _label_spec(_DW)
    assert supports(spec) == (False, "only an rr instance has a weight-format launch")
    with pytest.raises(ValueError, match="invalid rr instance"):
        build(spec)
    assert supports(_label_spec(_RR, layout="NCHW"))[0] is False


# ---- ordinal-tagged catalog instances (the engine's own specs) ----


def _fwd_spec(label: str = _IG_FWD):
    _, base = il.label_identities(label, "fwd")
    spec, why = il.gfx950_conv_fwd_aot_base_spec(base)
    assert spec is not None, why
    return replace(spec, instance_id=label)


def _dgrad_spec(label: str = _IG_DGRAD, **changes):
    _, base = il.label_identities(label, "dgrad")
    fields = {f.name for f in dataclasses.fields(bwd.Gfx950ConvDgradAotSpec)}
    kw = {n: getattr(base, n) for n in fields if hasattr(base, n) and n != "layout"}
    kw = {k: (int(v) if isinstance(v, bool) else v) for k, v in kw.items()}
    kw = {k: v for k, v in kw.items() if v is not None}
    kw.update(dtype=base.dtype_a, instance_id=label, block_q=1)
    kw.update(changes)
    return bwd.Gfx950ConvDgradAotSpec(**kw)


@pytest.mark.parametrize(
    "make, supports, build",
    [
        (
            _fwd_spec,
            dl.supports_gfx950_conv_fwd_aot_fx,
            dl.build_gfx950_conv_fwd_aot_fx,
        ),
        (
            _fwd_spec,
            dl.supports_gfx950_conv_fwd_aot_fx_split_reduce,
            dl.build_gfx950_conv_fwd_aot_fx_split_reduce,
        ),
        (
            _dgrad_spec,
            dl.supports_gfx950_conv_dgrad_aot_fx,
            dl.build_gfx950_conv_dgrad_aot_fx,
        ),
    ],
)
def test_an_ordinal_tagged_instance_needs_a_valid_ordinal(make, supports, build):
    spec = make()
    # 1..n: block_q 0 is an untagged instance (the engine's own builder), and a
    # bool or a float is not an ordinal
    for bad in (-1, 0, True, 1.0):
        assert supports(replace(spec, block_q=bad)) == (
            False,
            "block_q must be an ordinal >= 1",
        ), bad
        with pytest.raises(ValueError, match="block_q must be an ordinal >= 1"):
            build(replace(spec, block_q=bad))


@pytest.mark.parametrize(
    "make, supports, variant",
    [
        (_fwd_spec, dl.supports_gfx950_conv_fwd_aot_fx, "grouped"),
        (_dgrad_spec, dl.supports_gfx950_conv_dgrad_aot_fx, "grouped_dgrad_mfma"),
    ],
)
def test_a_variant_that_reads_block_q_cannot_carry_an_ordinal(make, supports, variant):
    ok, why = supports(replace(make(), direct_variant=variant))
    assert not ok and why == f"direct variant {variant!r} reads block_q", why


def test_an_rr_wt8_label_runs_in_the_dgrad_engine_only():
    """wt8 is the dgrad-only weight format (the dgrad's own filter): the forward
    engine's plan refuses it, so its packs must not take the label."""
    assert dl.direct_label_reason(_RR_WT8) is None
    assert dl.label_engines(KernelIdentity.from_label(_RR_WT8)) == ("dgrad",)
    assert dl.label_engines(KernelIdentity.from_label(_RR)) == ("fwd", "dgrad")


def test_the_label_and_flex_families_share_kernel_family_3_by_layout():
    """One kernel_family value, two families: the engines match on (kernel_family,
    layout), so the layouts must differ."""
    assert dl.KERNEL_FAMILY_DIRECT_LABEL == cn.KERNEL_FAMILY_FLEX == 3
    assert dl.LABEL_LAYOUT == "NHWC" and cn.NATIVE_LAYOUT == "NCHW"


# ---- implicit-GEMM label instances ----


@pytest.mark.parametrize(
    "label, direction, reason",
    [
        (_IG_DGRAD, "fwd", "is not a fwd implicit-GEMM label"),
        (_IG_FWD, "dgrad", "is not a dgrad implicit-GEMM label"),
        (_IG_FWD.replace("-gfx950-", "-gfx942-"), "fwd", "is not a gfx950 fwd"),
        (
            replace(KernelIdentity.from_label(_IG_FWD), dtype_b="bf16").label(),
            "fwd",
            "mixed operand dtypes are not packaged",
        ),
    ],
)
def test_label_identities_refusals(label, direction, reason):
    with pytest.raises(ValueError, match=reason):
        il.label_identities(label, direction)


def test_the_implicit_samples_are_accepted():
    assert il.supports_gfx950_conv_fwd_aot_label(replace(_fwd_spec(), block_q=1)) == (
        True,
        "ok",
    )
    assert il.supports_gfx950_conv_dgrad_aot_label(_dgrad_spec()) == (True, "ok")


@pytest.mark.parametrize("arch", ["gfx942", "gfx90a"])
def test_implicit_adapters_are_gfx950_only(arch):
    reason = f"this adapter requires arch=gfx950, got {arch!r}"
    spec = replace(_fwd_spec(), block_q=1)
    assert il.supports_gfx950_conv_fwd_aot_label(spec, arch=arch) == (False, reason)
    assert il.supports_gfx950_conv_dgrad_aot_label(_dgrad_spec(), arch=arch) == (
        False,
        reason,
    )
    with pytest.raises(ValueError, match="invalid label-carried AOT forward"):
        il.build_gfx950_conv_fwd_aot_label(spec, arch=arch)
    with pytest.raises(ValueError, match="invalid label-carried AOT dgrad"):
        il.build_gfx950_conv_dgrad_aot_label(_dgrad_spec(), arch=arch)


def test_implicit_adapters_refuse_another_type():
    assert il.supports_gfx950_conv_fwd_aot_label(object()) == (
        False,
        "expected Gfx950ConvFwdAotSpec",
    )
    assert il.supports_gfx950_conv_dgrad_aot_label(object()) == (
        False,
        "expected Gfx950ConvDgradAotSpec",
    )


def test_implicit_adapters_need_the_catalog_ordinal():
    reason = "block_q must hold the catalog ordinal (>= 1)"
    assert il.supports_gfx950_conv_fwd_aot_label(_fwd_spec()) == (False, reason)
    assert il.supports_gfx950_conv_dgrad_aot_label(_dgrad_spec(block_q=0)) == (
        False,
        reason,
    )


def test_implicit_fwd_split_c_holds_the_split_k_degree_exactly_for_a_split_k_label():
    spec = replace(_fwd_spec(), block_q=1, split_c=2)
    ok, why = il.supports_gfx950_conv_fwd_aot_label(spec)
    assert not ok and why.startswith("split_c holds the split-K degree"), why


def test_implicit_fwd_split_reduce_belongs_to_a_split_k_label():
    spec = replace(_fwd_spec(), block_q=1)
    assert il.supports_gfx950_conv_fwd_aot_label_split_reduce(spec) == (
        False,
        "Stage 2 belongs to a split-K label only",
    )
    with pytest.raises(ValueError, match="invalid split-K Stage 2"):
        il.build_gfx950_conv_fwd_aot_label_split_reduce(spec)


def test_implicit_dgrad_instance_must_match_its_label():
    spec = _dgrad_spec(tile_k=_dgrad_spec().tile_k * 2)
    ok, why = il.supports_gfx950_conv_dgrad_aot_label(spec)
    assert not ok and why == "the instance fields are not the base identity's spec", why


# ---- the flex transpose launch of the native-NCHW builder ----


def _native(label: str) -> cn.Gfx950ConvNchwNativeAotSpec:
    identity = KernelIdentity.from_label(label)
    return cn.Gfx950ConvNchwNativeAotSpec(
        instance_id=label,
        dtype=identity.dtype_a,
        kernel_family=(
            cn.KERNEL_FAMILY_FLEX
            if cn.is_flex_algorithm(identity.algorithm)
            else cn.KERNEL_FAMILY_NATIVE_NCHW
        ),
    )


def test_a_flex_instance_without_wt_has_a_transpose_launch():
    assert cn.supports_gfx950_conv_nchw_native_aot_flex_transpose(_native(_FLEX)) == (
        True,
        "ok",
    )


def test_a_forward_flex_instance_without_wt_has_a_transpose_launch_too():
    """The predicate does not know the engine: the dgrad engine runs a forward flex
    label without wt as the stride-1 dgrad after the transpose (the forward
    engine's packs list no transpose launch for it)."""
    assert cn.supports_gfx950_conv_nchw_native_aot_flex_transpose(
        _native(_FLEX_FWD)
    ) == (True, "ok")


def test_a_flex_transpose_is_refused_off_gfx950():
    """A flex label is a gfx950 kernel: its transpose launch is refused on gfx942, with
    the reason of the arch check (and the builder raises)."""
    spec = _native(_FLEX)
    assert cn.supports_gfx950_conv_nchw_native_aot_flex_transpose(spec) == (True, "ok")
    ok, why = cn.supports_gfx950_conv_nchw_native_aot_flex_transpose(
        spec, arch="gfx942"
    )
    assert not ok and "gfx942" in why
    with pytest.raises(ValueError, match="invalid flex transpose instance"):
        cn.build_gfx950_conv_nchw_native_aot_flex_transpose(spec, arch="gfx942")


def _first_native_dgrad_label() -> str:
    direction, rows = daj.DIRECT_NCHW_CAPABILITIES["direct_nchw_dgrad"]
    _, cell = daj._caps_jobs(
        "gfx950", 64, "direct_nchw_dgrad", direction, rows[0], "fp16"
    )
    return next(iter(cell))[1].identity.label()


@pytest.mark.parametrize(
    "label",
    [
        _FLEX_WT,  # wt: the engine's own filter prep, no transpose launch
        _first_native_dgrad_label(),  # a native algorithm that is not a flex family
    ],
)
def test_only_a_flex_instance_without_wt_has_a_transpose_launch(label):
    spec = _native(label)
    assert cn.supports_gfx950_conv_nchw_native_aot_flex_transpose(spec) == (
        False,
        "only a flex instance without wt reads the transposed filter",
    )
    with pytest.raises(ValueError, match="invalid flex transpose instance"):
        cn.build_gfx950_conv_nchw_native_aot_flex_transpose(spec)
