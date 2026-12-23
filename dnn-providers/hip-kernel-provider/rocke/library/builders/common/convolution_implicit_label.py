# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Label-carried implicit-GEMM instances of the gfx950 forward and backward-data AOT engines.

The forward and backward-data AOT specs carry a fixed set of implicit-GEMM identity fields;
an identity with another field off its default is refused (``lds_k_pad=16 is not packaged``).
Some of those fields select code only: no launch function reads them (``_extras_and_grid``,
``_grid_for``, ``identity_supports_problem``, ``ConvArgs`` and the engine's C++ launch read
the tiles, warps, vector widths, async chunks, grouped, group merge, split-K, two-stage,
patch and the dgrad sub-GEMM fields). Those fields are :data:`LAUNCH_NEUTRAL`.

A label-carried instance is the engine's own spec of the identity with the launch-neutral
fields reset (the *base* identity), except that

* ``instance_id`` holds the full rocKE label (the kernel the AOT cache builds), and
* ``block_q`` holds a catalog ordinal >= 1, so two instances with one base never share an
  enrolled knob tuple (``block_q`` is no implicit-GEMM field; the engine reads it as 0).

The engine launches it exactly as the base instance; the code is the label's.

One field changes the launch only in where the output goes: ``out_nchw`` (:data:`OUTPUT_NCHW`,
tagged ``onchw<v>``) stores Y (fwd) / dX (dgrad) NCHW with the base's kernel arguments. The
engine reads the width from the label: it serves the instance only on an NCHW output whose
H*W is a multiple of it (dgrad: stride 1) and binds the graph's output tensor in place of
its NHWC copy, so the output transpose is not run.
A forward ``patch`` label (the width-folded patch-embedding GEMM) is no launch-neutral
field either: its base also resets ``patch``; the engine launches it on the width-folded
problem (``fold_width``, as rocKE's dispatcher does) and serves only the problems
``is_fwd_patch_problem`` admits after the fold, with B's width along ``Y * C``.

Split-K forward (a label with ``split_k > 1`` and ``two_stage``) is no launch-neutral field:
its base also resets ``split_k`` / ``two_stage``, ``split_c`` carries the launch degree
(``ks_count``; the binary takes it as a kernarg, so the catalog holds one entry per degree
its rows need), and the engine launches Stage 1 with the base's kernargs plus ``ws_ptr``,
``ws_bytes``, ``ks``, ``ks_count`` into an fp32 ``[degree][M][K]`` workspace, then Stage 2
(:func:`build_gfx950_conv_fwd_aot_label_split_reduce`, the AOT cache's
``conv_fwd_split_k_reduce`` unrolled for the degree, 4 elements per thread) into Y.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

from rocke.core.ir import KernelDef

from builders.common import convolution_backward_data as _bwd_data
from builders.common import convolution_forward as _fwd

_ARCH = "gfx950"

#: Identity fields that select code but no launch value, with the value the base holds.
#: chiplet_swizzle remaps the workgroup id in-kernel from the p_num_pid_m/n kernargs the
#: base passes too (same grid, same kernargs).
LAUNCH_NEUTRAL = {
    "lds_k_pad": 0,
    "prefetch_global_regs": False,
    "chiplet_swizzle": False,
    "dtl": False,
}

#: The output-layout field and the value the base holds (NHWC output).
OUTPUT_NCHW = {"out_nchw": 0}

#: The instance_id prefix of a label-carried instance, per direction.
LABEL_PREFIX = {"fwd": "fwd-implicit_gemm-", "dgrad": "dgrad-implicit_gemm-"}


def label_identities(label: str, direction: str):
    """``(full, base)`` identities of a label-carried ``direction`` instance; ``ValueError``
    when the label is no gfx950 implicit-GEMM identity of that direction whose fields off
    the default are all carried by the spec or launch-neutral (checked by the callers).
    """
    from kernels.conv.kernel_identity import KernelIdentity

    if not isinstance(label, str) or not label.startswith(LABEL_PREFIX[direction]):
        raise ValueError(
            f"instance_id {label!r} is not a {direction} implicit-GEMM label"
        )
    full = KernelIdentity.from_label(label)
    if (
        full.arch != _ARCH
        or full.direction != direction
        or full.algorithm != "implicit_gemm"
    ):
        raise ValueError(
            f"{label!r} is not a {_ARCH} {direction} implicit-GEMM identity"
        )
    if not full.dtype_a == full.dtype_b == full.dtype_d:
        raise ValueError("mixed operand dtypes are not packaged")
    base = replace(full, **LAUNCH_NEUTRAL, **OUTPUT_NCHW)
    if direction == "fwd" and full.split_k > 1:
        if not full.two_stage or full.split_k_cluster:
            raise ValueError(
                f"{label!r}: only the two-stage split-K forward is packaged"
            )
        base = replace(base, split_k=1, two_stage=False)
    if direction == "fwd" and full.patch:
        base = replace(base, patch=False)
    return full, base


#: Elements per thread of the split-K forward Stage 2 binary (fwd_split_k_reduce_vec).
SPLIT_REDUCE_VEC = 4


def kernel_symbol(label: str, direction: str) -> str:
    """The launch symbol of a label-carried instance (unique per label)."""
    digest = hashlib.sha1(label.encode()).hexdigest()[:24]
    return f"hkp_conv_{direction}_aot_{_ARCH}_ig_{digest}"


#: The sweep refusal of a base identity: a label-carried instance's base need not be a
#: sweep identity itself (the label is; ``_job_reason``), only a launch the engine models.
_SWEEP_REFUSALS = (
    "not an identity of rocKE's",
    "the AOT grid",
    "no job",
    "not produced",
)


def _sweep_only(why: str) -> bool:
    return any(token in why for token in _SWEEP_REFUSALS)


def _fwd_base_spec(base):
    """The engine's spec of the base identity, built as ``conv_fwd_aot_spec_for_identity``
    builds an implicit one, without requiring the base to be a sweep identity."""
    values = {name: getattr(base, name) for name in _fwd.AOT_IMPLICIT_GEMM_CARRIED}
    for name in ("unroll_k", "async_dma", "grouped"):
        values[name] = int(values[name])
    return _fwd.Gfx950ConvFwdAotSpec(
        dtype=base.dtype_a,
        instance_id=base.stable_hash(),
        group_merge=base.group_merge,
        **values,
    )


def gfx950_conv_fwd_aot_base_spec(base):
    """``(spec, "")`` of a forward base identity (see :func:`_fwd_base_spec`), else
    ``(None, reason)``."""
    spec, why = _fwd.gfx950_conv_fwd_aot_spec_for_identity(base)
    if spec is None and _sweep_only(why):
        return _fwd_base_spec(base), ""
    return spec, why


def _ordinal_reason(spec) -> str:
    if type(spec.block_q) is not int or spec.block_q < 1:
        return "block_q must hold the catalog ordinal (>= 1)"
    return ""


def _job_reason(full) -> str:
    from kernels.conv.aot_jobs import job_for_identity

    try:
        job_for_identity(full)
    except (LookupError, ValueError) as exc:
        return f"not an identity of rocKE's {_ARCH} AOT sweep: {exc}"
    return ""


def _build(full, direction: str) -> KernelDef:
    """What rocKE's AOT cache builds for ``full`` (``kernel_for_job`` of its sweep job);
    only the kernel symbol differs."""
    from kernels.conv.aot_jobs import job_for_identity, kernel_for_job

    kernel, _ = kernel_for_job(job_for_identity(full), _ARCH, full.dtype_a)
    return replace(kernel, name=kernel_symbol(full.label(), direction))


# ---- forward ----


def gfx950_conv_fwd_aot_label_base(spec: _fwd.Gfx950ConvFwdAotSpec):
    """``(base spec, "")`` of a label-carried forward instance, else ``(None, reason)``:
    the engine's own spec of the base identity, which the instance must equal up to
    ``instance_id`` and the ordinal."""
    try:
        full, base = label_identities(spec.instance_id, "fwd")
    except ValueError as exc:
        return None, str(exc)
    base_spec, why = gfx950_conv_fwd_aot_base_spec(base)
    if base_spec is None:
        return None, f"base identity not packageable: {why}"
    if (
        replace(spec, instance_id=base_spec.instance_id, block_q=0, split_c=1)
        != base_spec
    ):
        return None, "the instance fields are not the base identity's spec"
    if (full.split_k > 1) != (spec.split_c > 1):
        return (
            None,
            "split_c holds the split-K degree (> 1) exactly for a split-K label",
        )
    return base_spec, ""


def supports_gfx950_conv_fwd_aot_label(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """The hkp_pack predicate of :func:`build_gfx950_conv_fwd_aot_label`."""
    if arch != _ARCH:
        return False, f"this adapter requires arch={_ARCH}, got {arch!r}"
    if not isinstance(spec, _fwd.Gfx950ConvFwdAotSpec):
        return False, "expected Gfx950ConvFwdAotSpec"
    why = _ordinal_reason(spec)
    if why:
        return False, why
    base_spec, why = gfx950_conv_fwd_aot_label_base(spec)
    if base_spec is None:
        return False, why
    ok, why = _fwd.supports_gfx950_conv_fwd_aot(base_spec, arch=arch)
    if not ok and not _sweep_only(why):
        return False, why
    why = _job_reason(label_identities(spec.instance_id, "fwd")[0])
    return (False, why) if why else (True, "ok")


def build_gfx950_conv_fwd_aot_label(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a label-carried ``hipkernel:Gfx950ConvFwdAot`` instance."""
    ok, why = supports_gfx950_conv_fwd_aot_label(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid label-carried AOT forward instance: {why}")
    return _build(label_identities(spec.instance_id, "fwd")[0], "fwd")


def _split_reduce_spec(spec):
    from kernels.common.conv_fwd_split_k_reduce import FwdSplitKReduceSpec

    return FwdSplitKReduceSpec(
        dtype_d=spec.dtype,
        vec=SPLIT_REDUCE_VEC,
        degree=spec.split_c,
        name=f"hkp_conv_fwd_aot_{_ARCH}_ig_sk_reduce",
    )


def supports_gfx950_conv_fwd_aot_label_split_reduce(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """The hkp_pack predicate of :func:`build_gfx950_conv_fwd_aot_label_split_reduce`."""
    ok, why = supports_gfx950_conv_fwd_aot_label(spec, arch=arch)
    if not ok:
        return False, why
    if spec.split_c < 2:
        return False, "Stage 2 belongs to a split-K label only"
    try:
        _split_reduce_spec(spec).validate()
    except ValueError as exc:
        return False, str(exc)
    return True, "ok"


def build_gfx950_conv_fwd_aot_label_split_reduce(
    spec: _fwd.Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """Stage 2 of a split-K label-carried forward instance (same spec as Stage 1)."""
    from kernels.common.conv_fwd_split_k_reduce import build_conv_fwd_split_k_reduce

    ok, why = supports_gfx950_conv_fwd_aot_label_split_reduce(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid split-K Stage 2: {why}")
    return build_conv_fwd_split_k_reduce(_split_reduce_spec(spec), arch=arch)


# ---- backward data ----


def gfx950_conv_dgrad_aot_label_base(spec: _bwd_data.Gfx950ConvDgradAotSpec):
    """``(base spec, "")`` of a label-carried backward-data instance, else ``(None,
    reason)``. The base is hashed in the catalog's LLVM flavor, as the engine's own
    instances are (the code is lowered by the packing process either way)."""
    try:
        full, base = label_identities(spec.instance_id, "dgrad")
    except ValueError as exc:
        return None, str(exc)
    base = replace(base, llvm_flavor=spec.target().llvm_flavor)
    base_spec = replace(spec, instance_id=base.stable_hash(), block_q=0)
    if base_spec.is_direct:
        return None, "a label-carried instance is implicit GEMM"
    if base_spec.to_identity() != base:
        return None, "the instance fields are not the base identity's spec"
    return base_spec, ""


def supports_gfx950_conv_dgrad_aot_label(
    spec: _bwd_data.Gfx950ConvDgradAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """The hkp_pack predicate of :func:`build_gfx950_conv_dgrad_aot_label`."""
    if arch != _ARCH:
        return False, f"this adapter requires arch={_ARCH}, got {arch!r}"
    if not isinstance(spec, _bwd_data.Gfx950ConvDgradAotSpec):
        return False, "expected Gfx950ConvDgradAotSpec"
    why = _ordinal_reason(spec)
    if why:
        return False, why
    base_spec, why = gfx950_conv_dgrad_aot_label_base(spec)
    if base_spec is None:
        return False, why
    try:
        ok, why = _bwd_data.supports_gfx950_conv_dgrad_aot(base_spec, arch=arch)
    except LookupError as exc:
        ok, why = False, f"not an identity of rocKE's sweep: {exc}"
    if not ok and not _sweep_only(why):
        return False, why
    why = _job_reason(label_identities(spec.instance_id, "dgrad")[0])
    return (False, why) if why else (True, "ok")


def build_gfx950_conv_dgrad_aot_label(
    spec: _bwd_data.Gfx950ConvDgradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a label-carried ``hipkernel:Gfx950ConvDgradAot`` instance."""
    ok, why = supports_gfx950_conv_dgrad_aot_label(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid label-carried AOT dgrad instance: {why}")
    return _build(label_identities(spec.instance_id, "dgrad")[0], "dgrad")
