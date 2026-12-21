"""Label-carried direct instances of the gfx950 backward-weight AOT engine.

The wgrad AOT spec (:class:`Gfx950ConvWgradAotSpec`) carries the knobs of
``direct_wgrad_tiled`` / ``direct_wgrad_gather`` / ``direct_wgrad_grouped_mfma``
of its own catalog. rocKE's tiled wgrad has thirteen more:

* ``pp_sched`` selects code only (scheduling fences): launched as its base;
* ``pk16`` adds packed 16-bit pairs straight into dW: one launch bound to dW,
  which the engine zeroes first (no fp32 workspace, no cast);
* ``slab`` stores one fp32 slab per split into a ``[n_splits][dW]`` scratch,
  which ``direct_wgrad_slab_fold`` sums into dW (no zeroing);
* ``kpad`` launches as its base, admitted only where kpg is below the wave
  tile's K (ungrouped): the small-K rows the plain tile refuses;
* ``cw`` (with ``slab``) plans the split count from the runtime shape, so the
  (channel tile, split) cells fill whole rounds of the device's block slots;
* ``nhw_cap`` / ``nhw_floor`` launch as their base, admitted only where
  N * Ho * Wo is at most the cap and above the floor (0: no bound).
* ``acc2`` / ``lds_acc`` / ``sflush`` select code only (two-level
  accumulation in registers / in LDS / in the slab, numerics knobs):
  launched as their base.
* q2t selects code only (the tight q_groups 2 ping-pong schedule):
  launched as its base.
* sf_rot (with slab) selects code only (a rotating partial flush of the
  accumulators into the block's own slab, a numerics knob): launched as its
  base.
* sf_per (with sf_rot) selects code only (the flush runs on every sf_per-th
  row-loop iteration): launched as its base.

A label-carried instance is the engine's own spec of the *base* identity (the
label with those knobs removed), except that

* ``instance_id`` holds the full rocKE label (the kernel the AOT cache builds);
* ``threads`` holds a catalog ordinal >= 1 (no tiled / gather / grouped-MFMA
  knob; the engine's parser ignores it for those variants and for helpers), so
  the metadata tuple never equals another instance's. The helpers copied into
  the pack carry an ordinal too (the engine drops a pack whose metadata tuple
  repeats one of another pack).

The engine reads the label's ``pk16`` / ``slab`` / ``cw`` / ``nhw_cap`` /
``nhw_floor`` tokens for the launch plan (``ConvWgradAotGeometry.hpp``). A slab-fold helper is packaged as a fold helper
whose ``instance_id`` is its rocKE label (``taps`` = its slices); the engine
files it as the slab fold, never as a tap fold.

Helpers the pack's main instances need (the tap fold, the fp32 cast) are his
own specs, rebuilt with a pack-unique kernel symbol.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

from rocke.core.ir import KernelDef

from builders.common import convolution_backward_filter as _cbf

_ARCH = "gfx950"

#: Knobs a label may carry beyond the engine's spec, and their off value.
LABEL_CARRIED = {
    "pp_sched": False,
    "pk16": False,
    "slab": False,
    "kpad": False,
    "cw": False,
    "nhw_cap": 0,
    "nhw_floor": 0,
    "acc2": False,
    "lds_acc": False,
    "sflush": False,
    "seg_tail": False,
    "ndy": False,
    "ndyw": 0,
    "q2t": False,
    "sf_rot": 0,
    "sf_per": 0,
}
#: Direct algorithms served label-carried.
LABEL_ALGORITHMS = (
    _cbf.DIRECT_VARIANT_WGRAD_TILED,
    _cbf.DIRECT_VARIANT_WGRAD_GATHER,
    _cbf.DIRECT_VARIANT_WGRAD_GROUPED_MFMA,
)
LABEL_PREFIX = "wgrad-direct_wgrad_"
SLAB_FOLD_ALGORITHM = "direct_wgrad_slab_fold"
#: The instance_id prefix of a packaged slab fold (its rocKE helper label).
SLAB_FOLD_PREFIX = "wgrad_helper-direct_wgrad_slab_fold-"
ORDINAL_FIELD = "threads"


def _identity(label: str):
    from kernels.conv.kernel_identity import KernelIdentity

    return KernelIdentity.from_label(label)


def label_identities(label: str):
    """``(full, base)`` of a label-carried main instance; ``ValueError`` when
    the label is no gfx950 tiled / gather / grouped-MFMA wgrad identity."""
    full = _identity(label)
    if full.arch != _ARCH or full.algorithm not in LABEL_ALGORITHMS:
        raise ValueError(f"not a gfx950 label-carried wgrad identity: {label}")
    knobs = json.loads(full.knobs) if full.knobs else {}
    if full.algorithm != _cbf.DIRECT_VARIANT_WGRAD_TILED and set(knobs) & set(
        LABEL_CARRIED
    ):
        raise ValueError(f"{full.algorithm} takes no {sorted(LABEL_CARRIED)}")
    base_knobs = {k: v for k, v in knobs.items() if k not in LABEL_CARRIED}
    base = dataclasses.replace(
        full, knobs=json.dumps(base_knobs, sort_keys=True) if base_knobs else ""
    )
    if base.label().split("-wave")[0] != _strip(label).split("-wave")[0]:
        # The knobs JSON spelling must round-trip (kernel_label encodes sorted keys).
        base = _identity(_strip(label))
    return full, base


def _strip(label: str) -> str:
    """``label`` without its label-carried knob tokens."""
    return "-".join(t for t in label.split("-") if t.split("=")[0] not in LABEL_CARRIED)


def carried(label: str) -> dict:
    """The label-carried knobs ``label`` sets (true values only)."""
    out = {}
    for t in label.split("-"):
        k, _, v = t.partition("=")
        if k in LABEL_CARRIED and v == "true":
            out[k] = True
    return out


def base_spec(label: str, dtype: str | None = None) -> _cbf.Gfx950ConvWgradAotSpec:
    """The engine's own spec of ``label``'s base identity (``instance_id`` = its
    stable hash in the packaged flavor)."""
    _full, base = label_identities(label)
    fields = _cbf.aot_wgrad_direct_instance_fields(base)
    spec = _cbf.Gfx950ConvWgradAotSpec(
        dtype=dtype or base.dtype_a,
        instance_id="0" * 40,
        wave_size=base.wave_size,
        **{k: v for k, v in fields.items()},
        **_cbf._DIRECT_PLACEHOLDERS,
    )
    return dataclasses.replace(spec, instance_id=spec.to_identity().stable_hash())


def label_spec(label: str, ordinal: int) -> _cbf.Gfx950ConvWgradAotSpec:
    """The label-carried instance of ``label`` at catalog ``ordinal`` (>= 1)."""
    return dataclasses.replace(base_spec(label), instance_id=label, threads=ordinal)


def slab_fold_label(dtype: str, slices: int, flavor: str) -> str:
    from kernels.conv.direct_aot_jobs import wgrad_slab_fold_identity

    return wgrad_slab_fold_identity(
        _ARCH, 64, dtype, slices, dtype, llvm_flavor=flavor
    ).label()


def kernel_symbol(spec: _cbf.Gfx950ConvWgradAotSpec) -> str:
    """A kernel symbol unique per pack entry."""
    key = f"{spec.instance_id}|{spec.dtype}|{spec.direct_variant}|{spec.taps}|{spec.reduce_ws_replicas}"
    return (
        "hkp_conv_wgrad_aot_gfx950_c2b_"
        + hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:24]
    )


def _is_label(spec) -> bool:
    return isinstance(spec.instance_id, str) and spec.instance_id.startswith(
        (LABEL_PREFIX, SLAB_FOLD_PREFIX)
    )


def _label_reason(spec, arch: str) -> str:
    """Why a label-carried ``spec`` is not packageable, or ``""``."""
    full = _identity(spec.instance_id)
    if full.dtype_a != spec.dtype or full.arch != arch:
        return "label dtype/arch differs from the instance's"
    if full.algorithm == SLAB_FOLD_ALGORITHM:
        if (spec.kernel_family, spec.direct_variant) != (
            _cbf.KERNEL_FAMILY_WGRAD_HELPER,
            _cbf.HELPER_VARIANT_FOLD,
        ):
            return "a slab fold is packaged as a fold helper"
        knobs = json.loads(full.knobs) if full.knobs else {}
        if spec.taps != knobs.get("slices"):
            return "a slab fold's taps field holds its slices"
        return ""
    if spec.threads < 1:
        return "a label-carried instance needs an ordinal >= 1 in threads"
    try:
        expect = base_spec(spec.instance_id, spec.dtype)
    except ValueError as e:
        return str(e)
    if dataclasses.replace(spec, instance_id=expect.instance_id, threads=0) != expect:
        return "fields differ from the base identity's spec"
    ok, why = _cbf.supports_gfx950_conv_wgrad_aot(expect, arch=arch)
    if not ok:
        return f"base: {why}"
    c = carried(spec.instance_id)
    if c.get("pk16") and spec.dtype != "fp16":
        return "pk16 is fp16 only"
    return ""


def supports_gfx950_conv_wgrad_aot_c2b(
    spec: _cbf.Gfx950ConvWgradAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack predicate of :func:`build_gfx950_conv_wgrad_aot_c2b`."""
    if arch != _ARCH:
        return False, f"arch {arch} is not {_ARCH}"
    if not isinstance(spec, _cbf.Gfx950ConvWgradAotSpec):
        return False, "expected Gfx950ConvWgradAotSpec"
    if _is_label(spec):
        try:
            why = _label_reason(spec, arch)
        except Exception as e:  # noqa: BLE001 - a refusal, not a crash
            why = f"{type(e).__name__}: {e}"
        return (not why), (why or "ok")
    if not spec.is_helper:
        return False, "only helpers keep a hash instance_id"
    if spec.threads < 1:
        return False, "a copied helper needs an ordinal >= 1 in threads"
    return _cbf.supports_gfx950_conv_wgrad_aot(
        dataclasses.replace(spec, threads=0), arch=arch
    )


def build_gfx950_conv_wgrad_aot_c2b(
    spec: _cbf.Gfx950ConvWgradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The kernel of a pack entry: the label's (what rocKE's AOT cache builds),
    or the engine's helper; the symbol is unique per entry."""
    ok, why = supports_gfx950_conv_wgrad_aot_c2b(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid label-carried wgrad instance: {why}")
    if _is_label(spec):
        from kernels.conv.direct_aot_jobs import (
            direct_job_for_identity,
            direct_kernel_for_job,
        )

        full = _identity(spec.instance_id)
        kernel, _meta = direct_kernel_for_job(
            direct_job_for_identity(full), arch, full.dtype_a
        )
    else:
        kernel = _cbf.build_gfx950_conv_wgrad_aot(
            dataclasses.replace(spec, threads=0), arch=arch
        )
    return dataclasses.replace(kernel, name=kernel_symbol(spec))
