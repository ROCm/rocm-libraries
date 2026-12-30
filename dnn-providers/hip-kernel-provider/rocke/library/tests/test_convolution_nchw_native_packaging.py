# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The packaging predicates of the native-NCHW conv AOT instances
(``builders/common/convolution_nchw_native.py``): each refusal of
``nchw_native_label_reason``, the spec checks of
``supports_gfx950_conv_nchw_native_aot`` and the split-C reduction predicate,
one case per rule, each tripping only its own rule on an otherwise packageable
label. Host-only (no build)."""

from __future__ import annotations

import importlib
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from builders.common import convolution_nchw_native as cn
from kernels.conv import direct_aot_jobs as daj

#: The Python / C++ byte-identity emitters of the native-NCHW families an arch
#: other than gfx950 caches (``_NCHW_ARCH_PORTED`` in direct_aot_jobs.py).
_PARITY = Path(__file__).resolve().parent / "parity"
_NATIVE_PARITY_EMITTERS = (
    "conv_direct_nchw_fwd_emit",
    "conv_direct_nchw_dgrad_emit",
    "conv_direct_nchw_dw_emit",
    "conv_direct_nchw_patch_emit",
    "conv_direct_nchw_wgrad_emit",
    "conv_nchw_stem_wgrad_emit",
    "conv_nchw_phase_emit",
)

#: The C++ side of the native-NCHW packs (hip-kernel-provider's ingestor engine).
_PACKS = (
    Path(__file__).resolve().parents[3] / "src/engines/kernel_ingestor_engine/packs"
)


def _first_label(variant: str) -> str:
    """The first label rocKE's direct grid enrolls for ``variant`` (fp16)."""
    direction, rows = daj.DIRECT_NCHW_CAPABILITIES[variant]
    _, cell = daj._caps_jobs("gfx950", 64, variant, direction, rows[0], "fp16")
    return next(iter(cell))[1].identity.label()


@pytest.fixture(scope="module")
def fwd() -> str:
    return _first_label("direct_nchw_fwd")


@pytest.fixture(scope="module")
def dgrad() -> str:
    return _first_label("direct_nchw_dgrad")


def test_grid_labels_are_packageable(fwd, dgrad):
    for label in (fwd, dgrad, cn.mirror_label(fwd), cn.mirror_label(dgrad)):
        assert cn.nchw_native_label_reason(label) is None, label
        spec = cn.Gfx950ConvNchwNativeAotSpec(
            instance_id=label, dtype=cn.KernelIdentity.from_label(label).dtype_a
        )
        assert cn.supports_gfx950_conv_nchw_native_aot(spec) == (True, "ok")
    assert cn.mirror_label(cn.mirror_label(fwd)) == fwd


@pytest.mark.parametrize(
    "edit, reason",
    [
        (lambda label: "garbage", "not a KernelIdentity label"),
        (lambda label: label.replace("-gfx950-", "-gfx942-"), "arch 'gfx942' is not"),
        (
            lambda label: label.replace("fwd-direct_nchw_fwd", "fwd-direct_nchw_wgrad"),
            "direct_fwd/direct_nchw_wgrad is not a packaged native family",
        ),
        (
            lambda label: replace(
                cn.KernelIdentity.from_label(label), dtype_b="bf16"
            ).label(),
            "mixed operand dtypes",
        ),
        (lambda label: label.replace("-fp16-", "-fp32-"), "dtype 'fp32' is not"),
        (lambda label: label.replace("-wave64-", "-wave32-"), "wave size 32 is not 64"),
        (
            lambda label: label.replace("tile_i=4-", "tile_i=5-"),
            "rocKE's direct grid does not build it",
        ),
    ],
)
def test_label_refusals(fwd, edit, reason):
    label = edit(fwd)
    assert label != fwd
    why = cn.nchw_native_label_reason(label)
    assert why is not None and why.startswith(reason), why


def test_label_refused_when_the_spec_does_not_validate(fwd, monkeypatch):
    monkeypatch.setattr(cn, "validate_direct_spec", lambda *a: (False, "no"))
    assert cn.nchw_native_label_reason(fwd) == "spec does not validate: no"


@pytest.mark.parametrize(
    "fields, arch, reason",
    [
        ({}, "gfx1250", "native-NCHW instances are packaged for"),
        ({}, "gfx942", "arch 'gfx950' is not 'gfx942'"),
        (dict(layout="NHWC"), "gfx950", "layout 'NHWC' / kernel_family 2 is not"),
        (dict(kernel_family=1), "gfx950", "layout 'NCHW' / kernel_family 1 is not"),
        (dict(dtype="bf16"), "gfx950", "dtype 'bf16' / wave size 64 disagree"),
        (dict(wave_size=32), "gfx950", "dtype 'fp16' / wave size 32 disagree"),
    ],
)
def test_spec_refusals(fwd, fields, arch, reason):
    spec = cn.Gfx950ConvNchwNativeAotSpec(instance_id=fwd, **fields)
    ok, why = cn.supports_gfx950_conv_nchw_native_aot(spec, arch=arch)
    assert not ok and why.startswith(reason), why
    with pytest.raises(ValueError, match="invalid native-NCHW instance"):
        cn.build_gfx950_conv_nchw_native_aot(spec, arch=arch)


def test_spec_refuses_another_type():
    ok, why = cn.supports_gfx950_conv_nchw_native_aot(object())
    assert not ok and why == "expected Gfx950ConvNchwNativeAotSpec"


def test_split_reduce_refusals(fwd, dgrad):
    def reason(label):
        spec = cn.Gfx950ConvNchwNativeAotSpec(instance_id=label)
        return cn.supports_gfx950_conv_nchw_native_aot_split_reduce(spec)

    assert reason(fwd) == (False, "only a split-C instance has a split reduction")
    assert reason(dgrad) == (False, "only a split-C instance has a split reduction")
    assert reason(_first_label("direct_nchw_dw_fwd")) == (
        False,
        "only a native forward, dgrad or flex kernel has a split-C reduction",
    )
    assert reason(fwd.replace("-gfx950-", "-gfx942-"))[0] is False


def _first_split_label(variant: str) -> str:
    """The first split-C label rocKE's direct grid enrolls for ``variant`` (fp16)."""
    direction, rows = daj.DIRECT_NCHW_CAPABILITIES[variant]
    for row in rows:
        _, cell = daj._caps_jobs("gfx950", 64, variant, direction, row, "fp16")
        for _, job in cell:
            label = job.identity.label()
            if "-split_c=" in label:
                return label
    raise LookupError(f"no split-C {variant} label in the grid")


@pytest.mark.parametrize(
    "variant",
    sorted(v for algorithms in cn.NATIVE_ALGORITHMS.values() for v in algorithms),
)
def test_every_packaged_algorithm_has_a_packageable_grid_label(variant):
    label = _first_label(variant)
    for instance_id in (label, cn.mirror_label(label)):
        assert cn.nchw_native_label_reason(instance_id) is None, instance_id
        spec = cn.Gfx950ConvNchwNativeAotSpec(
            instance_id=instance_id,
            dtype=cn.KernelIdentity.from_label(instance_id).dtype_a,
        )
        assert cn.supports_gfx950_conv_nchw_native_aot(spec) == (True, "ok")


@pytest.mark.parametrize("variant", ["direct_nchw_fwd", "direct_nchw_dgrad_fprop"])
def test_a_split_c_instance_packages_its_reduction(variant):
    label = _first_split_label(variant)
    spec = cn.Gfx950ConvNchwNativeAotSpec(
        instance_id=label, dtype=cn.KernelIdentity.from_label(label).dtype_a
    )
    assert spec.split_c > 1
    assert cn.supports_gfx950_conv_nchw_native_aot(spec) == (True, "ok")
    assert cn.supports_gfx950_conv_nchw_native_aot_split_reduce(spec) == (True, "ok")
    reduce = cn.split_reduce_identity(spec)
    assert reduce.algorithm == "direct_split_reduce"
    assert reduce.dtype_a == spec.identity().dtype_a


VOLUME_LABELS = [
    "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=64-lds_pad=8-"
    "split_c=4-stage_group=4-tile_i=8-tile_j=16-tile_k=32-volume=true-w_kcyx=true-"
    "w_tail=true-waves_m=2-waves_n=2-wave64-gfx950-llvm24",
    "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-"
    "c_mask=true-ck=64-lds_pad=8-split_c=4-stage_group=4-tile_i=8-tile_j=16-tile_k=64-"
    "volume=true-w_kcyx=true-w_tail=true-waves_m=2-waves_n=2-wave64-gfx950-llvm24",
    "dgrad-direct_nchw_dgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-atom=16x16x32-c_mask=true-"
    "ck=32-lds_pad=8-split_c=4-stage_group=4-tile_c=32-tile_i=8-tile_j=16-volume=true-"
    "w_kcyx=true-w_tail=true-waves_m=1-waves_n=4-wave64-gfx950-llvm24",
]


@pytest.mark.parametrize("label", VOLUME_LABELS)
def test_a_split_c_volume_instance_packages_both_launches(label):
    spec = cn.Gfx950ConvNchwNativeAotSpec(instance_id=label)
    assert cn.supports_gfx950_conv_nchw_native_aot(spec) == (True, "ok")
    assert cn.supports_gfx950_conv_nchw_native_aot_split_reduce(spec) == (True, "ok")
    assert "vol" in cn.build_gfx950_conv_nchw_native_aot(spec).name


def test_the_cpp_decoders_serve_the_packaged_archs():
    """conv_nchw_native::ARCHES (ConvNchwNativeGeometry.hpp) lists the archs of
    ARCHES in the same order: an arch packaged here but missing there ships packs
    its decoders refuse."""
    geometry = _PACKS / "ConvNchwNativeGeometry.hpp"
    if not geometry.is_file():
        pytest.skip(
            "hip-kernel-provider's ingestor engine sources are not beside rocKE"
        )
    targets = dict(
        re.findall(
            r'inline constexpr Target (\w+)\{"(\w+)"',
            (_PACKS / "ConvAotGeometryCommon.hpp").read_text(),
        )
    )
    match = re.search(
        r"std::array<std::string_view,\s*\d+>\s*ARCHES\{([^}]*)\}", geometry.read_text()
    )
    assert match, "no ARCHES array in ConvNchwNativeGeometry.hpp"
    names = re.findall(r"conv_aot::(\w+)\.arch", match.group(1))
    assert names, match.group(1)
    assert tuple(targets[name] for name in names) == cn.ARCHES


def test_flex_labels_are_gfx950_only():
    # rocKE's grid builds the flex families on gfx942 too, but the gfx942 engines
    # decode no flex label (ConvFlexGeometry.hpp is gfx950 only).
    label = (
        "dgrad-direct_dgrad_flex_mfma-bf16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-bk=256-split_c=1"
        "-wave64-gfx942-llvm24"
    )
    assert cn.nchw_native_label_reason(label.replace("-gfx942-", "-gfx950-")) is None
    why = cn.nchw_native_label_reason(label, "gfx942")
    assert why is not None and why.endswith("are packaged for gfx950 only"), why


@pytest.mark.parametrize(
    "label",
    [
        "wgrad-direct_nchw_patch_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-wave64-gfx942-llvm24",
        "wgrad-direct_nchw_dw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c1k1-planes=4-rows=2-"
        "target_blocks=2048-tile_h=16-tile_w=32-vec=4-wave64-gfx942-llvm24",
        "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-pp=true-tile_c=64-"
        "tile_h=0-tile_m=64-tile_w=32-two_stage=true-waves_c=2-waves_m=2-wave64-gfx942-"
        "llvm24",
        "pw:wgrad-direct_nchw_wgrad-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-tile_c=32-tile_h=8-"
        "tile_m=64-tile_w=16-two_stage=true-waves_c=1-wave64-gfx942-llvm24",
        "stem:wgrad-direct_nchw_wgrad-fp16-2d-f2x2-p1x1-s1x1-d1x1-c0k0-c_mask=true-"
        "epilogue=lds-tile_c=16-tile_h=4-tile_m=16-two_stage=true-waves_c=1-waves_m=1-"
        "waves_t=2-wave64-gfx942-llvm24",
    ],
)
def test_native_wgrad_labels_package_for_gfx942(label):
    """The native wgrad families package for gfx942 (its engine decodes them,
    Gfx942ConvWgradNative.cpp), each label for the arch it names only."""
    assert cn.nchw_native_label_reason(label, "gfx942") is None
    why = cn.nchw_native_label_reason(label, "gfx950")
    assert why == "arch 'gfx942' is not 'gfx950'", why


def test_a_wgrad_window_past_gfx942_lds_is_refused_there():
    """gfx942 has 64 KiB of LDS: a gfx950 wgrad row whose X window outgrows it
    (the default tile at stride 2) packages for gfx950 only."""
    label = (
        "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-lds_pad=8-"
        "stage_group=4-wave64-gfx950-llvm24"
    )
    assert cn.nchw_native_label_reason(label) is None
    why = cn.nchw_native_label_reason(label.replace("-gfx950-", "-gfx942-"), "gfx942")
    assert why is not None and "LDS" in why and "65536" in why, why


@pytest.mark.parametrize("arch", cn.ARCHES)
def test_every_packaged_arch_caches_native_nchw_grids(arch):
    """ARCHES is spelled out, not derived from the atom remap table: each arch
    it packages must still have forward and dgrad native-NCHW grids cached by
    rocKE's direct grid, or its bundle would ship no native instance."""
    for variant in ("direct_nchw_fwd", "direct_nchw_dgrad", "direct_nchw_wgrad"):
        _, rows = daj.DIRECT_NCHW_CAPABILITIES[variant]
        assert any(
            True for caps in rows for _ in daj._knob_grid(variant, arch, "fp16", caps)
        ), (arch, variant)


@pytest.mark.parametrize("emitter", _NATIVE_PARITY_EMITTERS)
def test_the_native_nchw_parity_configs_cover_every_packaged_arch(emitter):
    """Every arch ARCHES packages has byte-identity configs in each native-NCHW
    parity emitter, so the rows rocKE caches for it are compared against the
    C++ mirror."""
    if str(_PARITY) not in sys.path:
        sys.path.insert(0, str(_PARITY))
    module = importlib.import_module(emitter)
    archs = {module._spec(i)[1] for i in range(len(module._CONFIGS))}
    assert archs, emitter
    missing = [arch for arch in cn.ARCHES if arch not in archs]
    assert not missing, f"{emitter}: no parity config for {', '.join(missing)}"
