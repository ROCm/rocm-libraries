# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Label-carried NHWC direct conv instances for the gfx950 conv AOT engines.

Two kinds of instance, both added next to the engines' catalogs without changing any
existing descriptor:

* **Ordinal-tagged catalog instances.** An instance of the engine's own spec
  (``Gfx950Conv{Fwd,Dgrad}AotSpec``) whose enrolled knob tuple another instance already
  takes (they differ only in baked capabilities) carries a 1..n ordinal in
  ``block_q``, a knob its direct variant does not read; the engine resets it to 0
  before decoding. :func:`build_gfx950_conv_fwd_aot_fx` /
  :func:`build_gfx950_conv_dgrad_aot_fx` build such an instance as the engine's own
  builder builds the untagged spec.
* **Generic label family** (``kernel_family`` :data:`KERNEL_FAMILY_DIRECT_LABEL`, layout
  NHWC): a rocKE direct kernel the engines' specs do not describe (tap1d, small-C /
  small-K, row-stream, pp, ...). ``instance_id`` is the rocKE label, the whole build
  recipe; the engine parses it (``ConvDirectLabelGeometry.hpp``), restates rocKE's
  ``plan_for`` for the family and launches it on NHWC tensors (the engine's NCHW
  transposes stage NCHW graphs, as for its own NHWC kernels).
  :func:`build_gfx950_conv_direct_label_aot` is what rocKE's AOT cache builds for the
  label (``direct_kernel_for_job``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from kernels.conv.direct_aot_jobs import (
    DirectCaps,
    direct_job_for_identity,
    direct_kernel_for_job,
    probe_problem,
    rr_wfmt_identity,
)
from kernels.conv.direct_variants import make_direct_spec, validate_direct_spec
from kernels.conv.kernel_identity import KernelIdentity
from rocke.core.ir import KernelDef

from builders.common import convolution_backward_data as _dgrad
from builders.common import convolution_forward as _fwd
from builders.common.convolution_nchw_native import KERNEL_FAMILY_FLEX

_ARCH = "gfx950"
_WAVE_SIZE = 64
_DTYPES = ("fp16", "bf16")

#: ``kernel_family`` of a generic label instance (layout NHWC). 0 implicit GEMM,
#: 1 the engines' NHWC direct variants, 2 native NCHW, 3 this family and the flex
#: family (``convolution_nchw_native.KERNEL_FAMILY_FLEX``, layout NCHW): one value
#: the two share, told apart by ``layout``; 4 Winograd.
KERNEL_FAMILY_DIRECT_LABEL = KERNEL_FAMILY_FLEX
LABEL_LAYOUT = "NHWC"

#: Algorithms of the generic family, by the engine direction that runs them. The
#: dgrad engine runs a forward kernel over the transposed problem when the algorithm
#: reads the dgrad's own filter (direct_dgrad_pp_mfma: the dgrad ABI is the forward one).
LABEL_ALGORITHMS = {
    "fwd": (
        "direct_fwd_tap1d_mfma",
        "direct_fwd_smallc_mfma",
        "direct_fwd_smallk_mfma",
        "direct_fwd_rowstream_mfma",
        "direct_fwd_pp_mfma",
        # the windowed forms whose knobs or grouped channels the engines' specs do not carry
        "direct_depthwise_win",
        # two launches: the weight format (into the workspace), then the conv
        "direct_fwd_rr_mfma",
    ),
    "dgrad": (
        "direct_dgrad_pp_mfma",
        # small-C stride-1 dgrad: GEMM over (r, s, c) + col2im in LDS (dgrad ABI)
        "direct_dgrad_smallc_mfma",
        "direct_depthwise_dgrad_win",
        # the stride-1 dgrad as the rr forward over dY: its weight format reads the
        # dgrad's own filter (``dg``), no transpose
        "direct_fwd_rr_mfma",
        # the 1-D stride-1 dgrad as the tap1d forward over dY, reading the filter the
        # engine's prep launch flips (taps reversed, C and K swapped): from KCYX on NCHW
        # graphs, from KYXC (FLIP_SWAP) on all-NHWC graphs
        "direct_fwd_tap1d_mfma",
        # the stride-1 dgrad as the pp forward over dY, reading the filter the engine's prep
        # launch flips from KYXC (all-NHWC graphs only; NCHW graphs keep their candidates)
        "direct_fwd_pp_mfma",
    ),
}

#: Direct variants whose launch reads block_q, so it cannot carry an ordinal.
_ORDINAL_USERS = {
    "fwd": ("grouped",),
    "dgrad": (
        "grouped_dgrad_mfma",
        "dgrad_mfma_rtc",
        "grouped_dgrad_fused",
        "grouped_dgrad_4c",
        "mfma",
        "mfma_rtc",
        "fused",
        "4c",
    ),
}


# ---- ordinal-tagged catalog instances ----


def _untagged(spec, direction: str):
    """The untagged spec of an ordinal-tagged instance (block_q reset to 0), or
    (None, why). The ordinal is 1..n: an untagged instance (block_q 0) is built by
    the engine's own builder, never by these."""
    if spec.direct_variant in _ORDINAL_USERS[direction]:
        return None, f"direct variant {spec.direct_variant!r} reads block_q"
    if type(spec.block_q) is not int or spec.block_q < 1:
        return None, "block_q must be an ordinal >= 1"
    return replace(spec, block_q=0), ""


def supports_gfx950_conv_fwd_aot_fx(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_fwd_aot_fx`."""
    base, why = _untagged(spec, "fwd")
    if base is None:
        return False, why
    return _fwd.supports_gfx950_conv_fwd_aot(base, arch=arch)


def build_gfx950_conv_fwd_aot_fx(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of an ordinal-tagged forward instance: the untagged spec's."""
    base, why = _untagged(spec, "fwd")
    if base is None:
        raise ValueError(f"invalid ordinal-tagged forward instance: {why}")
    return _fwd.build_gfx950_conv_fwd_aot(base, arch=arch)


def supports_gfx950_conv_fwd_aot_fx_split_reduce(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_fwd_aot_fx_split_reduce`."""
    base, why = _untagged(spec, "fwd")
    if base is None:
        return False, why
    return _fwd.supports_gfx950_conv_fwd_aot_split_reduce(base, arch=arch)


def build_gfx950_conv_fwd_aot_fx_split_reduce(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The split-C fold of an ordinal-tagged forward instance."""
    base, why = _untagged(spec, "fwd")
    if base is None:
        raise ValueError(f"invalid ordinal-tagged forward instance: {why}")
    return _fwd.build_gfx950_conv_fwd_aot_split_reduce(base, arch=arch)


def supports_gfx950_conv_dgrad_aot_fx(
    spec: _dgrad.Gfx950ConvDgradAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_dgrad_aot_fx`."""
    base, why = _untagged(spec, "dgrad")
    if base is None:
        return False, why
    return _dgrad.supports_gfx950_conv_dgrad_aot(base, arch=arch)


def build_gfx950_conv_dgrad_aot_fx(
    spec: _dgrad.Gfx950ConvDgradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of an ordinal-tagged backward-data instance: the untagged spec's."""
    base, why = _untagged(spec, "dgrad")
    if base is None:
        raise ValueError(f"invalid ordinal-tagged dgrad instance: {why}")
    return _dgrad.build_gfx950_conv_dgrad_aot(base, arch=arch)


# ---- generic label family ----


@dataclass(frozen=True)
class Gfx950ConvDirectLabelAotSpec:
    """One generic label instance of a gfx950 conv AOT engine: ``instance_id`` is the
    rocKE ``KernelIdentity.label()``; the other fields restate what the engine's
    matcher reads and must agree with the label."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = _WAVE_SIZE
    layout: str = LABEL_LAYOUT
    kernel_family: int = KERNEL_FAMILY_DIRECT_LABEL

    def identity(self) -> KernelIdentity:
        return KernelIdentity.from_label(self.instance_id)


def label_engine_direction(identity: KernelIdentity) -> str | None:
    """The engine direction (fwd / dgrad) of ``identity``'s own cache direction that
    runs its algorithm, or None."""
    own = identity.direction.removeprefix("direct_")
    if identity.algorithm in LABEL_ALGORITHMS.get(own, ()):
        return own
    for direction, algorithms in LABEL_ALGORITHMS.items():
        if identity.algorithm in algorithms:
            return direction
    return None


def label_engines(identity: KernelIdentity) -> tuple:
    """Every engine direction whose packs take ``identity``'s algorithm. An rr
    label with ``wt8`` (the dgrad-only weight format of the dgrad's own filter)
    runs in the dgrad engine only: the forward engine's plan refuses it, so a
    forward pack would carry a dead binary."""
    engines = tuple(
        d
        for d, algorithms in LABEL_ALGORITHMS.items()
        if identity.algorithm in algorithms
    )
    if identity.algorithm == RR_ALGORITHM and _knobs(identity).get("wt8"):
        engines = tuple(d for d in engines if d != "fwd")
    return engines


def _knobs(identity: KernelIdentity) -> dict:
    return json.loads(identity.knobs) if identity.knobs else {}


def direct_label_reason(label: str, arch: str = _ARCH) -> str | None:
    """Why ``label`` is not a packageable generic label instance (None when it is):
    a gfx950 wave64 fp16/bf16 direct identity of a :data:`LABEL_ALGORITHMS` family that
    rocKE's direct grid builds and whose spec validates on the grid's probe problem."""
    try:
        identity = KernelIdentity.from_label(label)
    except Exception as exc:  # noqa: BLE001 - the reason is the point
        return f"not a rocKE label: {exc}"
    if identity.arch != arch or identity.wave_size != _WAVE_SIZE:
        return f"not a {arch} wave64 identity"
    if label_engine_direction(identity) is None:
        return f"{identity.algorithm} is not a packaged label family"
    if (
        not identity.dtype_a == identity.dtype_b == identity.dtype_d
        or identity.dtype_a not in _DTYPES
    ):
        return "fp16 or bf16 operands only"
    try:
        spec = probe_spec(label)
    except Exception as exc:  # noqa: BLE001
        return f"the direct grid does not build it: {exc}"
    ok, why = validate_direct_spec(identity.algorithm, spec, arch)
    return None if ok else f"spec does not validate on the grid probe: {why}"


def probe_spec(label: str):
    """The spec of ``label``'s kernel on the problem the direct grid builds it for."""
    identity = KernelIdentity.from_label(label)
    job = direct_job_for_identity(identity)
    probe = probe_problem(
        DirectCaps(**job.caps), identity.dtype_a, identity.algorithm, job.spec_kwargs
    )
    return make_direct_spec(
        identity.algorithm, probe, job.spec_kwargs, identity.wave_size
    )


def _label_spec_reason(spec: Gfx950ConvDirectLabelAotSpec, arch: str) -> str | None:
    if not isinstance(spec, Gfx950ConvDirectLabelAotSpec):
        return "expected Gfx950ConvDirectLabelAotSpec"
    if arch != _ARCH:
        return f"label instances are packaged for {_ARCH}, not {arch!r}"
    if spec.layout != LABEL_LAYOUT or spec.kernel_family != KERNEL_FAMILY_DIRECT_LABEL:
        return f"layout / kernel_family must be {LABEL_LAYOUT!r} / {KERNEL_FAMILY_DIRECT_LABEL}"
    why = direct_label_reason(spec.instance_id, arch)
    if why is not None:
        return why
    identity = spec.identity()
    if identity.dtype_a != spec.dtype or identity.wave_size != spec.wave_size:
        return "dtype / wave size disagree with the label"
    return None


def supports_gfx950_conv_direct_label_aot(
    spec: Gfx950ConvDirectLabelAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_direct_label_aot`."""
    why = _label_spec_reason(spec, arch)
    return (False, why) if why else (True, "ok")


def build_gfx950_conv_direct_label_aot(
    spec: Gfx950ConvDirectLabelAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a generic label instance: what rocKE's AOT cache builds for its
    identity (``direct_kernel_for_job``)."""
    why = _label_spec_reason(spec, arch)
    if why:
        raise ValueError(f"invalid label instance: {why}")
    identity = spec.identity()
    kernel, _meta = direct_kernel_for_job(
        direct_job_for_identity(identity), arch, identity.dtype_a
    )
    return kernel


#: The algorithm whose instances launch twice ({"wfmt", "conv"}): the per-call weight
#: format (``direct_fwd_rr_wfmt``) into the workspace, then the conv reading it.
RR_ALGORITHM = "direct_fwd_rr_mfma"
RR_LAUNCHES = ("wfmt", "conv")


def rr_wfmt_label_identity(label: str, dg: bool = False) -> KernelIdentity:
    """The weight-format helper an rr instance launches first (plan_for's rr branch;
    ``dg``: the dgrad-via-forward form reading the dgrad's own filter, _rr_dg_plan)."""
    identity = KernelIdentity.from_label(label)
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    nwk = 4 if knobs.get("k4w") else 2
    return replace(
        rr_wfmt_identity(
            identity.arch,
            identity.wave_size,
            identity.dtype_a,
            int(knobs.get("kw16", 4)),
            identity.filter_w,
            nwk,
            dg,
            dg and bool(knobs.get("wt8")),
        ),
        llvm_flavor=identity.llvm_flavor,
    )


def supports_gfx950_conv_direct_label_aot_rr_wfmt(
    spec: Gfx950ConvDirectLabelAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_direct_label_aot_rr_wfmt`."""
    why = _label_spec_reason(spec, arch)
    if why is None and spec.identity().algorithm != RR_ALGORITHM:
        why = "only an rr instance has a weight-format launch"
    return (False, why) if why else (True, "ok")


def build_gfx950_conv_direct_label_aot_rr_wfmt(
    spec: Gfx950ConvDirectLabelAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The first launch of an rr instance: its weight format (same spec as the conv)."""
    ok, why = supports_gfx950_conv_direct_label_aot_rr_wfmt(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid rr instance: {why}")
    helper = rr_wfmt_label_identity(spec.instance_id)
    kernel, _meta = direct_kernel_for_job(
        direct_job_for_identity(helper), arch, helper.dtype_a
    )
    return kernel


def supports_gfx950_conv_direct_label_aot_rr_wfmt_dg(
    spec: Gfx950ConvDirectLabelAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_direct_label_aot_rr_wfmt_dg`."""
    return supports_gfx950_conv_direct_label_aot_rr_wfmt(spec, arch=arch)


def build_gfx950_conv_direct_label_aot_rr_wfmt_dg(
    spec: Gfx950ConvDirectLabelAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The first launch of an rr instance in the dgrad engine: the weight format that
    reads the dgrad's own filter (flipped, C and K swapped)."""
    ok, why = supports_gfx950_conv_direct_label_aot_rr_wfmt_dg(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid rr instance: {why}")
    helper = rr_wfmt_label_identity(spec.instance_id, dg=True)
    kernel, _meta = direct_kernel_for_job(
        direct_job_for_identity(helper), arch, helper.dtype_a
    )
    return kernel


def label_knobs(label: str) -> dict:
    identity = KernelIdentity.from_label(label)
    return json.loads(identity.knobs) if identity.knobs else {}


def mirror_label(label: str) -> str:
    """``label`` with fp16 and bf16 swapped."""
    for a, b in (("-fp16-", "-bf16-"), ("-bf16-", "-fp16-")):
        if a in label:
            return label.replace(a, b, 1)
    return label
