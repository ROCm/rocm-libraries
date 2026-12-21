# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native-NCHW and flex direct conv instances for the gfx950 conv AOT engines.

The engines ``hipkernel:Gfx950Conv{Fwd,Dgrad,Wgrad}Aot`` serve NCHW graphs by
transposing every NCHW operand into an NHWC copy around their NHWC kernels.
This module packages rocKE direct kernels next to those plans by their label:
the native-NCHW families (the ``direct_nchw_*`` families of
``kernels/conv/direct_variants.py``: X, dY and Y stay NCHW, only the filter is
re-staged per call; see ``ConvNchwNativeGeometry.hpp``) and the flex families
(``direct_fwd_flex_mfma`` / ``direct_dgrad_flex_mfma``, rocKE's NHWC
flattened-pixel MFMA kernels, which the engines run between their NCHW
transposes, or on an NHWC graph's own tensors; see ``ConvFlexGeometry.hpp``).

One instance is one rocKE direct ``KernelIdentity``. Its descriptor carries the
identity's label as ``instance_id``; the label is the whole build recipe, so
the spec here holds only what the packer needs to find and check it. The
descriptor's other metadata fields are matcher-only: they exist for the KMD
of the engine (whose fields this module does not change) and as ranking
features.

* :class:`Gfx950ConvNchwNativeAotSpec` -- the spec every builder here takes.
* :func:`build_gfx950_conv_nchw_native_aot` -- the kernel of the instance:
  ``direct_kernel_for_job`` of its identity's job, as rocKE's AOT cache builds it.
* :func:`build_gfx950_conv_nchw_native_aot_split_reduce` -- the second launch
  of a split-C instance (rocKE's ``direct_split_reduce`` for the instance's
  dtype and ``split_c``), also of the stride-1 dgrad through the native
  forward kernel.
* :func:`build_gfx950_conv_nchw_native_aot_flex_transpose` -- the first launch
  of a flex dgrad instance that reads the transposed filter (no ``wt``).
* :func:`build_gfx950_conv_nchw_native_aot_subsample2` -- the first launch of
  a ``pw:`` instance (1x1 stride-2 forward as ``Xs = X[:, :, ::2, ::2]``, then
  the 1x1 stride-1 kernel of the label over the flat subsampled image).
* :func:`build_gfx950_conv_nchw_native_aot_scatter2` -- the second launch of a
  ``dpw:`` instance (1x1 stride-2 dgrad as the label's 1x1 stride-1 forward
  over the flat dY, then ``dX[:, :, ::2, ::2] = dXs`` with the rest zeroed).
* :func:`nchw_native_label_reason` -- why a label cannot be packaged (None
  when it can); the catalog tool drops such labels (for example an invalid
  fp16/bf16 mirror).

An ``instance_id`` is a label, or ``<recipe>:<label>`` for a multi-launch
recipe whose main kernel is the label's (:data:`RECIPES`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from kernels.conv.direct_aot_jobs import (
    DirectCaps,
    _caps_of,
    _split_reduce_identity,
    direct_job_for_identity,
    direct_kernel_for_job,
    probe_problem,
)
from kernels.conv.direct_variants import make_direct_spec, validate_direct_spec
from kernels.conv.kernel_identity import KernelIdentity
from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_WAVE_SIZE = 64
_DTYPES = ("fp16", "bf16")

#: The ``kernel_family`` value of a native-NCHW instance in the conv AOT KMDs
#: (0 implicit GEMM, 1 NHWC direct).
KERNEL_FAMILY_NATIVE_NCHW = 2
#: ``layout`` of a native-NCHW instance.
NATIVE_LAYOUT = "NCHW"
#: The ``kernel_family`` value of a flex instance (layout NCHW too): rocKE's NHWC
#: flattened-pixel MFMA kernel, run by the engines between their NCHW transposes
#: (``ConvFlexGeometry.hpp``).
KERNEL_FAMILY_FLEX = 3
#: Packaged flex algorithms, by the cache direction of their identity (the dgrad
#: engine also runs a forward one with ``wt``: the stride-1 dgrad as a forward
#: over dY reading the dgrad's own filter).
FLEX_ALGORITHMS = {
    "direct_fwd": ("direct_fwd_flex_mfma",),
    "direct_dgrad": ("direct_dgrad_flex_mfma",),
}


def is_flex_algorithm(algorithm: str) -> bool:
    """Whether ``algorithm`` is a packaged flex family (:data:`FLEX_ALGORITHMS`)."""
    return any(algorithm in algs for algs in FLEX_ALGORITHMS.values())


#: Packaged native algorithms, by the cache direction of their identity.
NATIVE_ALGORITHMS = {
    "direct_fwd": (
        "direct_nchw_fwd",
        "direct_nchw_dw_fwd",
        "direct_nchw_patch_fwd",
    ),
    "direct_dgrad": (
        "direct_nchw_dgrad",
        "direct_nchw_dgrad_fprop",
        "direct_nchw_dw_dgrad",
        "direct_nchw_patch_dgrad",
    ),
    "direct_wgrad": (
        "direct_nchw_wgrad",
        "direct_nchw_dw_wgrad",
        "direct_nchw_patch_wgrad",
    ),
}


#: Multi-launch recipes: the prefix of the instance_id, and the algorithm its
#: main kernel must have.
#: "pw:": a 1x1 stride-2 unpadded forward as subsample2 (Xs = X[:, :, ::2, ::2])
#: and the label's 1x1 stride-1 kernel over the flat Xs (pw_s2_problem(p,
#: flat=True) in conv_direct_nchw_phase.py).
#: "dpw:": a 1x1 stride-2 unpadded dgrad as the label's 1x1 stride-1 forward kernel
#: over the flat dY with the filter transposed (dXs = W^T dY), then
#: ``direct_nchw_scatter2`` writing all of dX (pw_s2_dgrad_problem).
RECIPES: dict[str, str] = {"pw": "direct_nchw_fwd", "dpw": "direct_nchw_fwd"}
#: A recipe whose main kernel has another algorithm in another direction.
RECIPE_ALGORITHMS: dict[tuple[str, str], str] = {}


def recipe_algorithm(recipe: str, direction: str) -> str:
    """The algorithm the main kernel of ``recipe`` has in cache ``direction``."""
    return RECIPE_ALGORITHMS.get((recipe, direction), RECIPES[recipe])


def split_recipe(instance_id: str) -> tuple[str, str]:
    """``(recipe, label)`` of an instance_id ("" for a plain label)."""
    head, sep, tail = instance_id.partition(":")
    if sep and head in RECIPES:
        return head, tail
    return "", instance_id


@dataclass(frozen=True)
class Gfx950ConvNchwNativeAotSpec:
    """One native-NCHW instance of a gfx950 conv AOT engine.

    ``instance_id`` is the rocKE ``KernelIdentity.label()`` of the kernel;
    ``dtype``, ``wave_size``, ``layout`` and ``kernel_family`` restate what the
    engine's matcher reads and must agree with it.
    """

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = _WAVE_SIZE
    layout: str = NATIVE_LAYOUT
    kernel_family: int = KERNEL_FAMILY_NATIVE_NCHW

    @property
    def recipe(self) -> str:
        return split_recipe(self.instance_id)[0]

    @property
    def label(self) -> str:
        return split_recipe(self.instance_id)[1]

    def identity(self) -> KernelIdentity:
        return KernelIdentity.from_label(self.label)

    def knobs(self) -> dict:
        identity = self.identity()
        return json.loads(identity.knobs) if identity.knobs else {}

    @property
    def split_c(self) -> int:
        return int(self.knobs().get("split_c", 1))


def nchw_native_label_reason(instance_id: str, arch: str = _ARCH) -> str | None:
    """Why ``label`` is not a packageable native-NCHW instance, or None.

    Packageable: a direct identity of ``arch`` whose algorithm is one of
    :data:`NATIVE_ALGORITHMS`, in fp16 or bf16, that rocKE's direct grid builds
    (``direct_job_for_identity``) and whose spec passes the kernel's own
    validator on the grid's probe problem (what ``direct_kernel_for_job``
    checks before it builds).
    """
    recipe, label = split_recipe(instance_id)
    try:
        identity = KernelIdentity.from_label(label)
    except (KeyError, ValueError, TypeError) as exc:
        return f"not a KernelIdentity label: {exc}"
    if recipe and identity.algorithm != recipe_algorithm(recipe, identity.direction):
        return (
            f"recipe {recipe} runs {recipe_algorithm(recipe, identity.direction)}, "
            f"not {identity.algorithm}"
        )
    if recipe in ("pw", "dpw") and (
        (identity.filter_h, identity.filter_w, identity.stride_h, identity.stride_w)
        != (1, 1, 1, 1)
        or identity.pad_h
        or identity.pad_w
        or identity.cpg
        or identity.kpg
    ):
        return (
            f"recipe {recipe} runs a 1x1 stride-1 unpadded kernel of runtime channels"
        )
    if identity.arch != arch:
        return f"arch {identity.arch!r} is not {arch!r}"
    if identity.algorithm not in NATIVE_ALGORITHMS.get(
        identity.direction, ()
    ) + FLEX_ALGORITHMS.get(identity.direction, ()):
        return (
            f"{identity.direction}/{identity.algorithm} is not a packaged native family"
        )
    if recipe and is_flex_algorithm(identity.algorithm):
        return "a flex instance runs no recipe"
    if not identity.dtype_a == identity.dtype_b == identity.dtype_d:
        return "mixed operand dtypes"
    if identity.dtype_a not in _DTYPES:
        return f"dtype {identity.dtype_a!r} is not fp16 or bf16"
    if identity.wave_size != _WAVE_SIZE:
        return f"wave size {identity.wave_size} is not {_WAVE_SIZE}"
    try:
        job = direct_job_for_identity(identity)
    except (LookupError, ValueError, TypeError, KeyError) as exc:
        return f"rocKE's direct grid does not build it: {exc}"
    try:
        caps = DirectCaps(**job.caps)
        probe = probe_problem(
            caps, identity.dtype_a, identity.algorithm, job.spec_kwargs
        )
        spec = make_direct_spec(
            identity.algorithm, probe, job.spec_kwargs, identity.wave_size
        )
        ok, why = validate_direct_spec(identity.algorithm, spec, arch)
    except (ValueError, TypeError, KeyError) as exc:
        return f"spec does not validate: {exc}"
    if not ok:
        return f"spec does not validate: {why}"
    return None


def _spec_reason(spec: Gfx950ConvNchwNativeAotSpec, arch: str) -> str | None:
    if not isinstance(spec, Gfx950ConvNchwNativeAotSpec):
        return "expected Gfx950ConvNchwNativeAotSpec"
    if arch != _ARCH:
        return f"native-NCHW instances are packaged for {_ARCH}, not {arch!r}"
    why = nchw_native_label_reason(spec.instance_id, arch)
    if why is not None:
        return why
    identity = spec.identity()
    family = (
        KERNEL_FAMILY_FLEX
        if is_flex_algorithm(identity.algorithm)
        else KERNEL_FAMILY_NATIVE_NCHW
    )
    if spec.layout != NATIVE_LAYOUT or spec.kernel_family != family:
        return (
            f"layout {spec.layout!r} / kernel_family {spec.kernel_family} is not "
            f"{NATIVE_LAYOUT!r} / {family}"
        )
    if identity.dtype_a != spec.dtype or identity.wave_size != spec.wave_size:
        return (
            f"dtype {spec.dtype!r} / wave size {spec.wave_size} disagree with the "
            f"label ({identity.dtype_a!r}, {identity.wave_size})"
        )
    return None


def supports_gfx950_conv_nchw_native_aot(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_nchw_native_aot`."""
    why = _spec_reason(spec, arch)
    return (False, why) if why else (True, "ok")


def build_gfx950_conv_nchw_native_aot(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a native-NCHW instance: what rocKE's AOT cache builds for
    its identity (``direct_kernel_for_job``)."""
    why = _spec_reason(spec, arch)
    if why:
        raise ValueError(f"invalid native-NCHW instance: {why}")
    identity = spec.identity()
    kernel, _meta = direct_kernel_for_job(
        direct_job_for_identity(identity), arch, identity.dtype_a
    )
    return kernel


def split_reduce_identity(spec: Gfx950ConvNchwNativeAotSpec) -> KernelIdentity:
    """The ``direct_split_reduce`` identity a split-C forward instance folds with
    (``plan_for`` in ``benchmarks/common/direct_kernel_sweep.py``)."""
    identity = spec.identity()
    return _split_reduce_identity(
        identity.arch,
        identity.wave_size,
        spec.split_c,
        identity.dtype_a,
        llvm_flavor=identity.llvm_flavor,
    )


def supports_gfx950_conv_nchw_native_aot_split_reduce(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for
    :func:`build_gfx950_conv_nchw_native_aot_split_reduce`: a packageable
    split-C instance (native forward or the dgrad through it, flex forward or
    flex dgrad)."""
    why = _spec_reason(spec, arch)
    if why:
        return False, why
    if spec.recipe:
        return False, f"a {spec.recipe}: instance has no split-C reduction"
    if spec.identity().algorithm not in (
        "direct_nchw_fwd",
        "direct_nchw_dgrad_fprop",
        "direct_fwd_flex_mfma",
        "direct_dgrad_flex_mfma",
    ):
        return False, "only a native forward or a flex kernel has a split-C reduction"
    if spec.split_c < 2:
        return False, "only a split-C instance has a split reduction"
    return True, "ok"


def build_gfx950_conv_nchw_native_aot_split_reduce(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The ``reduce`` launch of a split-C instance's ``sources``."""
    ok, why = supports_gfx950_conv_nchw_native_aot_split_reduce(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid native-NCHW split-C instance: {why}")
    identity = split_reduce_identity(spec)
    kernel, _meta = direct_kernel_for_job(
        direct_job_for_identity(identity), arch, identity.dtype_a
    )
    return kernel


def supports_gfx950_conv_nchw_native_aot_subsample2(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for
    :func:`build_gfx950_conv_nchw_native_aot_subsample2`: a packageable ``pw:``
    instance."""
    why = _spec_reason(spec, arch)
    if why:
        return False, why
    if spec.recipe != "pw":
        return False, "only a pw: instance subsamples its input"
    return True, "ok"


def build_gfx950_conv_nchw_native_aot_subsample2(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The ``subsample`` launch of a ``pw:`` instance:
    ``kernels.common.conv_direct_nchw_phase.build_subsample`` in its dtype."""
    from kernels.common.conv_direct_nchw_phase import SubsampleSpec, build_subsample

    ok, why = supports_gfx950_conv_nchw_native_aot_subsample2(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid native-NCHW pw instance: {why}")
    return build_subsample(SubsampleSpec(dtype=spec.dtype), arch)


def supports_gfx950_conv_nchw_native_aot_scatter2(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for
    :func:`build_gfx950_conv_nchw_native_aot_scatter2`: a packageable ``dpw:``
    instance."""
    why = _spec_reason(spec, arch)
    if why:
        return False, why
    if spec.recipe != "dpw":
        return False, "only a dpw: instance scatters its output"
    return True, "ok"


def build_gfx950_conv_nchw_native_aot_scatter2(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The ``scatter`` launch of a ``dpw:`` instance (after its ``conv``):
    ``kernels.common.conv_direct_nchw_phase.build_scatter`` in its dtype, which
    writes ``dX[:, :, ::2, ::2] = dXs`` and zeroes the rest of dX."""
    from kernels.common.conv_direct_nchw_phase import ScatterSpec, build_scatter

    ok, why = supports_gfx950_conv_nchw_native_aot_scatter2(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid native-NCHW dpw instance: {why}")
    return build_scatter(ScatterSpec(dtype=spec.dtype), arch)


def native_caps(label: str) -> DirectCaps:
    """The capabilities the label's binary bakes (filter, stride, padding,
    dilation, channel counts; 0 = runtime)."""
    return _caps_of(KernelIdentity.from_label(label))


def mirror_label(instance_id: str) -> str:
    """``instance_id`` with the other 16-bit dtype (fp16 <-> bf16)."""
    recipe, label = split_recipe(instance_id)
    identity = KernelIdentity.from_label(label)
    other = {"fp16": "bf16", "bf16": "fp16"}[identity.dtype_a]
    mirrored = replace(identity, dtype_a=other, dtype_b=other, dtype_d=other).label()
    return f"{recipe}:{mirrored}" if recipe else mirrored


def probe_spec(instance_id: str, arch: str = _ARCH):
    """The spec of ``instance_id``'s main kernel on the problem it is built for
    (the direct grid's probe)."""
    identity = KernelIdentity.from_label(split_recipe(instance_id)[1])
    job = direct_job_for_identity(identity)
    probe = probe_problem(
        DirectCaps(**job.caps), identity.dtype_a, identity.algorithm, job.spec_kwargs
    )
    return make_direct_spec(
        identity.algorithm, probe, job.spec_kwargs, identity.wave_size
    )


# ---------------------------------------------------------------------------
# Flex dgrad helpers
# ---------------------------------------------------------------------------


def flex_transpose_identity(spec: Gfx950ConvNchwNativeAotSpec) -> KernelIdentity:
    """The runtime-channel filter transpose a flex dgrad instance without ``wt``
    launches first (``_dgrad_flex_plan`` / ``dgrad_via_fwd_plans`` in
    ``benchmarks/common/direct_kernel_sweep.py``, the tiled form): the flipped,
    C/K-swapped filter its kernel reads. It bakes the filter alone."""
    from types import SimpleNamespace

    from kernels.conv.direct_aot_jobs import _helper_identity, dgrad_transpose_rtc_caps
    from kernels.conv.direct_variants import DIRECT_DGRAD_TRANSPOSE_RTC

    identity = spec.identity()
    caps = dgrad_transpose_rtc_caps(
        SimpleNamespace(KH=identity.filter_h, KW=identity.filter_w)
    )
    return _helper_identity(
        identity.arch,
        64,
        DIRECT_DGRAD_TRANSPOSE_RTC,
        caps,
        {"tiled": True},
        identity.dtype_a,
        llvm_flavor=identity.llvm_flavor,
    )


def supports_gfx950_conv_nchw_native_aot_flex_transpose(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for
    :func:`build_gfx950_conv_nchw_native_aot_flex_transpose`: a flex instance
    that reads the transposed filter (no ``wt``)."""
    why = _spec_reason(spec, arch)
    if why:
        return False, why
    if not is_flex_algorithm(spec.identity().algorithm) or spec.knobs().get("wt"):
        return False, "only a flex instance without wt reads the transposed filter"
    return True, "ok"


def build_gfx950_conv_nchw_native_aot_flex_transpose(
    spec: Gfx950ConvNchwNativeAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The ``transpose`` launch of a flex dgrad instance without ``wt``."""
    ok, why = supports_gfx950_conv_nchw_native_aot_flex_transpose(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid flex transpose instance: {why}")
    identity = flex_transpose_identity(spec)
    kernel, _meta = direct_kernel_for_job(
        direct_job_for_identity(identity), arch, identity.dtype_a
    )
    return kernel
