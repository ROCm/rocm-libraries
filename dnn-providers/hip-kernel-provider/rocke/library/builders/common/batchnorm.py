# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Packaging adapter for the shape-generic AOT batchnorm engines.

Three engines share it, one per operation, per architecture (:data:`TARGETS`):
``hipkernel:Gfx950BatchnormInferAot`` (both hipDNN inference node types),
``hipkernel:Gfx950BatchnormFwdTrainAot`` and ``hipkernel:Gfx950BatchnormBwdAot``
(wave64). Each has one flat descriptor spec per operation
(:class:`BatchnormInferAotSpec`, :class:`BatchnormFwdTrainAotSpec`,
:class:`BatchnormBwdAotSpec`, and their ``Gfx950...`` subclasses; every field an ``int``
or ``str``). A spec names ONE compiled kernel of rocKE's batchnorm family
(``rocke.instances.common.batchnorm2d`` / ``batchnorm2d_ro``): the packaged IR is the
dispatcher's kernel byte for byte. The kernels are used as they are (ABI
:data:`~rocke.dispatch.families.batchnorm.BATCHNORM_ABI_VERSION`): statistics and
per-channel parameters are f32, running statistics and saved statistics are optional
at run time, ``Y`` / ``dY`` may be f32 beside a 16-bit ``X`` (``out_dtype``), the
inference kernels serve both statistic forms.

The contract is what a hipDNN graph gives (:class:`BatchnormAotProblem`): a packed
channel-first or channel-last tensor of rank 3, 4 or 5 whose spatial extents fold into
``(h, w)`` (leading extents into ``h``, the last into ``w``), fp16 / bf16 / fp32 ``X``,
f32 statistics, biased normalisation variance, an unbiased running variance.

Kernel families (``kernel_family``): ``dyn`` (one CTA per channel group, any N / H / W),
``flat`` (element-wise inference), ``split`` (cross-CTA reduction, two launches),
``nhwc`` (channel-last: ``infer`` / ``fused`` / ``reduce`` + ``apply``), ``mcw``
(several channels per wave, small tensors), ``ro`` (read-once persistent grid with a
global exchange; co-residency checked at run time) and ``bwd`` (single-launch backward).

An instance is ``helper`` when the plan of another instance launches it and it never
serves a problem on its own: the ``reduce`` half of a two-launch kernel (the
``apply`` half, the one that writes ``Y`` / ``dX``, is the primary) and, in the backward
engine, the training kernels of the statistics pre-pass that a backward problem without
saved statistics runs first (:func:`~rocke.dispatch.families.batchnorm.bwd_recompute_plan`).

A split, NHWC (not ``fused``) or read-once kernel is offered as ``GEOM_RANKS`` catalog
instances (:func:`batchnorm_aot_catalog`), the same compiled code run with its best, second
and third best launch geometry for the problem (``geom_rank``, :func:`pick_plan`); which
instance an engine runs first when nothing else decides is the static default order
(:func:`batchnorm_aot_default_order`, ``dispatch/batchnorm_default_order``).

:func:`batchnorm_aot_plan` is the launch of one instance on one problem -- rocKE's own
admission and launch geometry, the plan choice inside the kernel, then its steps (kernel,
grid, block, kernel arguments in ABI order), workspace regions and memsets -- and is what the
native pack ports; the two are compared by :meth:`BatchnormAotPlan.digest`.

``instance_id`` is :func:`instance_id_for` (SHA-1 hex of the arch, operation, LLVM
flavor, ABI version and kernel label).
"""

from __future__ import annotations

import bisect
import functools
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import ClassVar

from dispatch import batchnorm_default_order as _order
from dispatch.batchnorm_instances import (
    DEFAULT_LLVM_FLAVORS,
    registered_instance_records,
)
from rocke.core.ir import KernelDef
from rocke.dispatch.families import batchnorm as _dsp
from rocke.instances.common import batchnorm2d as _bn
from rocke.instances.common import batchnorm2d_ro as _ro


OPS = ("infer", "fwd_train", "bwd")
_DTYPES = ("fp16", "bf16", "fp32")
#: ``out_dtype`` values: the ``Y`` / ``dY`` stream equals ``X`` ("same") or is f32 beside
#: a 16-bit ``X``.
OUT_SAME = "same"
OUT_F32 = "fp32"
_OUT_DTYPES = (OUT_SAME, OUT_F32)
_LAYOUTS = ("NCHW", "NHWC")
_INSTANCE_ID_LENGTH = 40

KERNEL_FAMILIES = ("dyn", "flat", "split", "nhwc", "mcw", "ro", "bwd")
#: The rocKE kind of the kernel a spec builds ("main" where the family has one kernel).
ROLE_MAIN = "main"
ROLE_INFER = "infer"
ROLE_FUSED = "fused"
ROLE_REDUCE = "reduce"
ROLE_APPLY = "apply"
_MODES = ("infer", "train", "bwd")

#: Bytes the scratch and read-once exchange regions start at a multiple of (the statistics
#: pair of a backward pre-pass is packed: the mean at 0, the inverse std at 4 * C).
WORKSPACE_ALIGN = 256
#: ``MaxSpin`` kernel argument of a read-once launch.
RO_MAX_SPIN = 500_000
#: Epsilon of a backward statistics pre-pass (the backward node has no epsilon operand).
BWD_RECOMPUTE_EPS = 1e-5
#: Co-resident CTA capacity assumed where a plan is built without a device query.
DEFAULT_RO_RESIDENT_CTAS = 2048


@dataclass(frozen=True)
class BatchnormAotTarget:
    """One architecture's packaged batchnorm engines."""

    arch: str
    wave_size: int
    llvm_flavor: str
    #: Engine name per operation (:data:`OPS`).
    engines: dict

    def engine(self, op: str) -> str:
        return self.engines[op]


#: The packaged engines, by architecture.
TARGETS = {
    "gfx950": BatchnormAotTarget(
        arch="gfx950",
        wave_size=64,
        llvm_flavor=DEFAULT_LLVM_FLAVORS["gfx950"],
        engines={
            "infer": "hipkernel:Gfx950BatchnormInferAot",
            "fwd_train": "hipkernel:Gfx950BatchnormFwdTrainAot",
            "bwd": "hipkernel:Gfx950BatchnormBwdAot",
        },
    ),
}

#: Which (kernel_family, mode, role) triples exist, per operation, as primary kernels.
#: The statistics pre-pass helpers of the backward engine are the ``train`` kernels
#: of :data:`_TRAIN_PRIMARY`.
_INFER_PRIMARY = (
    ("dyn", "infer", ROLE_MAIN),
    ("flat", "infer", ROLE_MAIN),
    ("nhwc", "infer", ROLE_INFER),
)
_TRAIN_PRIMARY = (
    ("dyn", "train", ROLE_MAIN),
    ("split", "train", ROLE_APPLY),
    ("nhwc", "train", ROLE_FUSED),
    ("nhwc", "train", ROLE_APPLY),
    ("mcw", "train", ROLE_MAIN),
    ("ro", "train", ROLE_MAIN),
)
_BWD_PRIMARY = (
    ("bwd", "bwd", ROLE_MAIN),
    ("split", "bwd", ROLE_APPLY),
    ("nhwc", "bwd", ROLE_FUSED),
    ("nhwc", "bwd", ROLE_APPLY),
    ("mcw", "bwd", ROLE_MAIN),
    ("ro", "bwd", ROLE_MAIN),
)
_PRIMARY_KINDS = {
    "infer": _INFER_PRIMARY,
    "fwd_train": _TRAIN_PRIMARY,
    "bwd": _BWD_PRIMARY,
}
#: The helper kinds of an engine: the reduce halves, plus (backward) the statistics kernels.
_HELPER_KINDS = {
    "infer": (),
    "fwd_train": (("split", "train", ROLE_REDUCE), ("nhwc", "train", ROLE_REDUCE)),
    "bwd": (
        ("split", "bwd", ROLE_REDUCE),
        ("nhwc", "bwd", ROLE_REDUCE),
    )
    + _TRAIN_PRIMARY
    + (("split", "train", ROLE_REDUCE), ("nhwc", "train", ROLE_REDUCE)),
}


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


def _f(dtype: str) -> str:
    """rocKE's dtype token of a descriptor dtype."""
    return {"fp16": "f16", "fp32": "f32"}.get(dtype, dtype)


def _out_token(out_dtype: str) -> str:
    """rocKE's ``out_dtype`` ("" = same as ``dtype``)."""
    return "f32" if out_dtype == OUT_F32 else ""


@dataclass(frozen=True)
class BatchnormAotSpec:
    """One shape-generic batchnorm kernel of the engine of :attr:`OP` on :attr:`ARCH`.

    Booleans are ints (0/1), so every field is a descriptor ``int`` or ``string``.
    The leading fields say which kernel and what it is for; the geometry fields after
    them are the rocKE spec's own (a field its family does not use holds 0).

    Instantiate an engine's subclass (:data:`SPEC_CLASSES`), not this one.
    """

    #: The architecture and the operation of the engine the spec packages for.
    ARCH: ClassVar[str] = ""
    OP: ClassVar[str] = ""

    dtype: str
    kernel_family: str
    mode: str
    role: str
    helper: int
    layout: str
    out_dtype: str
    wave_size: int
    instance_id: str
    block_size: int = 0
    vec: int = 0
    channels_per_block: int = 0
    n_groups: int = 0
    fast_reduce: int = 0
    unroll: int = 0
    aligned: int = 0
    tx: int = 0
    regs: int = 0
    waves: int = 0
    cpw: int = 0
    npw: int = 0
    slots: int = 0
    #: Which of the kernel's best geometries the instance runs (:func:`pick_plan`): 0 is the
    #: plan a kernel always ran. A primary split / NHWC / read-once kernel is offered at
    #: ``GEOM_RANKS`` ranks (:func:`geom_rank_count`); the compiled code is the same, the
    #: instances differ in the plan the engine runs it with.
    geom_rank: int = 0
    #: Backward and one-block training families. ``reg_chunks`` > 0: the register-cached
    #: single-pass kernel (each thread holds that many vector chunks of the CTA's channel; a
    #: training kernel of the ``dyn`` family or a ``bwd`` kernel). ``recompute_stats`` 1 (bwd):
    #: the fused kernel that computes the channel's statistics itself (serves the backward
    #: without saved statistics in one launch; it has no ``Mean`` / ``InvStd`` arguments).
    #: ``ragged`` 1 (with ``reg_chunks``): the kernel also serves an ``H*W`` that is not a
    #: multiple of ``vec`` (end-aligned last chunk of a row).
    reg_chunks: int = 0
    recompute_stats: int = 0
    ragged: int = 0

    # -- identity -----------------------------------------------------------

    @classmethod
    def target(cls) -> BatchnormAotTarget:
        return TARGETS[cls.ARCH]

    @classmethod
    def engine(cls) -> str:
        return cls.target().engine(cls.OP)

    @property
    def is_helper(self) -> bool:
        return bool(self.helper)

    @property
    def label(self) -> str:
        """The rocKE kernel name: what the dispatcher and the sweeps call the kernel."""
        return kernel_label(self)

    def with_instance_id(self) -> "BatchnormAotSpec":
        return replace(self, instance_id=instance_id_for(self))

    # -- rocKE views --------------------------------------------------------

    def rocke_spec(self):
        """The rocKE spec dataclass the kernel is built from."""
        return _rocke_spec(self)

    def candidate(self):
        """The dispatcher's candidate (or candidate record) of the kernel family."""
        return _candidate(self)

    def to_field_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class BatchnormInferAotSpec(BatchnormAotSpec):
    """An instance of the inference engine (both hipDNN inference node types)."""

    OP: ClassVar[str] = "infer"


@dataclass(frozen=True)
class BatchnormFwdTrainAotSpec(BatchnormAotSpec):
    """An instance of the training forward engine."""

    OP: ClassVar[str] = "fwd_train"


@dataclass(frozen=True)
class BatchnormBwdAotSpec(BatchnormAotSpec):
    """An instance of the backward engine (saved statistics, or recomputed ones)."""

    OP: ClassVar[str] = "bwd"


@dataclass(frozen=True)
class Gfx950BatchnormInferAotSpec(BatchnormInferAotSpec):
    """An instance of hipkernel:Gfx950BatchnormInferAot: exactly the shared fields."""

    ARCH: ClassVar[str] = "gfx950"


@dataclass(frozen=True)
class Gfx950BatchnormFwdTrainAotSpec(BatchnormFwdTrainAotSpec):
    """An instance of hipkernel:Gfx950BatchnormFwdTrainAot."""

    ARCH: ClassVar[str] = "gfx950"


@dataclass(frozen=True)
class Gfx950BatchnormBwdAotSpec(BatchnormBwdAotSpec):
    """An instance of hipkernel:Gfx950BatchnormBwdAot."""

    ARCH: ClassVar[str] = "gfx950"


#: The spec class of each packaged engine, by operation then architecture.
SPEC_CLASSES: dict[str, dict[str, type[BatchnormAotSpec]]] = {
    "infer": {"gfx950": Gfx950BatchnormInferAotSpec},
    "fwd_train": {"gfx950": Gfx950BatchnormFwdTrainAotSpec},
    "bwd": {"gfx950": Gfx950BatchnormBwdAotSpec},
}

#: Every field of the spec, in descriptor order.
SPEC_ORDER = tuple(f.name for f in fields(BatchnormAotSpec))
#: The geometry fields (everything after ``instance_id``).
GEOMETRY_FIELDS = SPEC_ORDER[SPEC_ORDER.index("instance_id") + 1 :]
#: Which geometry fields each family states (the others stay 0).
FAMILY_GEOMETRY = {
    "dyn": (
        "block_size",
        "vec",
        "channels_per_block",
        "n_groups",
        "fast_reduce",
        "reg_chunks",
        "ragged",
    ),
    "flat": ("block_size", "vec", "unroll", "aligned"),
    "split": ("block_size", "vec", "fast_reduce", "geom_rank"),
    "nhwc": ("block_size", "tx", "vec", "unroll", "geom_rank"),
    "mcw": ("waves", "cpw", "npw", "slots", "vec"),
    "ro": ("block_size", "vec", "regs", "fast_reduce", "geom_rank"),
    "bwd": (
        "block_size",
        "vec",
        "channels_per_block",
        "n_groups",
        "fast_reduce",
        "reg_chunks",
        "recompute_stats",
        "ragged",
    ),
}


def spec_class(op: str, arch: str) -> type[BatchnormAotSpec]:
    return SPEC_CLASSES[op][arch]


def make_spec(
    op: str,
    arch: str,
    *,
    dtype: str,
    kernel_family: str,
    mode: str,
    role: str = ROLE_MAIN,
    helper: int = 0,
    out_dtype: str = OUT_SAME,
    **geometry,
) -> BatchnormAotSpec:
    """The spec (with its ``instance_id``) of one kernel of engine ``op`` on ``arch``."""
    layout = "NHWC" if kernel_family == "nhwc" else "NCHW"
    unknown = set(geometry) - set(FAMILY_GEOMETRY[kernel_family])
    if unknown:
        raise ValueError(f"{kernel_family} has no field(s) {sorted(unknown)}")
    cls = spec_class(op, arch)
    spec = cls(
        dtype=dtype,
        kernel_family=kernel_family,
        mode=mode,
        role=role,
        helper=int(helper),
        layout=layout,
        out_dtype=out_dtype,
        wave_size=TARGETS[arch].wave_size,
        instance_id="",
        **{k: int(v) for k, v in geometry.items()},
    )
    return spec.with_instance_id()


# ---------------------------------------------------------------------------
# rocKE views of a spec
# ---------------------------------------------------------------------------


def _rocke_spec(spec: BatchnormAotSpec):
    fam, mode, dt, out = (
        spec.kernel_family,
        spec.mode,
        _f(spec.dtype),
        _out_token(spec.out_dtype),
    )
    wave = spec.wave_size
    if fam == "dyn":
        # n / c / h / w are capacity placeholders of the shape-generic kernel (the
        # dispatcher's ``_make_dynamic_candidate`` placeholder spec).
        return _bn.BatchNorm2DSpec(
            n=max(spec.n_groups, 1),
            c=max(spec.channels_per_block, 1),
            h=1,
            w=1,
            block_size=spec.block_size,
            vec=spec.vec,
            dtype=dt,
            out_dtype=out,
            training=mode == "train",
            channels_per_block=spec.channels_per_block,
            n_groups=spec.n_groups,
            fast_reduce=bool(spec.fast_reduce),
            wave_size=wave,
            dynamic=True,
            reg_chunks=spec.reg_chunks,
            ragged=bool(spec.ragged),
        )
    if fam == "flat":
        return _bn.BatchNorm2DFlatInferSpec(
            block_size=spec.block_size,
            vec=spec.vec,
            unroll=spec.unroll,
            aligned=bool(spec.aligned),
            dtype=dt,
            out_dtype=out,
            wave_size=wave,
        )
    if fam == "split":
        cls = (
            _bn.BatchNorm2DBwdSplitSpec
            if mode == "bwd"
            else _bn.BatchNorm2DSplitDynSpec
        )
        return cls(
            block_size=spec.block_size,
            vec=spec.vec,
            dtype=dt,
            out_dtype=out,
            fast_reduce=bool(spec.fast_reduce),
            wave_size=wave,
        )
    if fam == "nhwc":
        return _bn.BatchNorm2DNhwcSpec(
            mode=mode,
            block_size=spec.block_size,
            tx=spec.tx,
            vec=spec.vec,
            unroll=spec.unroll,
            dtype=dt,
            out_dtype=out,
            wave_size=wave,
        )
    if fam == "mcw":
        return _bn.BatchNorm2DMcwSpec(
            mode=mode,
            waves=spec.waves,
            cpw=spec.cpw,
            npw=spec.npw,
            slots=spec.slots,
            vec=spec.vec,
            dtype=dt,
            out_dtype=out,
            wave_size=wave,
        )
    if fam == "ro":
        return _ro.BatchNorm2DRoSpec(
            block_size=spec.block_size,
            vec=spec.vec,
            regs=spec.regs,
            dtype=dt,
            out_dtype=out,
            fast_reduce=bool(spec.fast_reduce),
            wave_size=wave,
        )
    if fam == "bwd":
        return _bn.BatchNorm2DBwdSpec(
            block_size=spec.block_size,
            vec=spec.vec,
            dtype=dt,
            out_dtype=out,
            channels_per_block=spec.channels_per_block,
            n_groups=spec.n_groups,
            fast_reduce=bool(spec.fast_reduce),
            wave_size=wave,
            reg_chunks=spec.reg_chunks,
            recompute_stats=bool(spec.recompute_stats),
            ragged=bool(spec.ragged),
        )
    raise ValueError(f"unknown kernel_family {fam!r}")


@functools.lru_cache(maxsize=None)
def kernel_label(spec: BatchnormAotSpec) -> str:
    """The rocKE kernel name of ``spec``."""
    rs = _rocke_spec(spec)
    fam = spec.kernel_family
    if fam == "split" or fam == "nhwc":
        return rs.kernel_name(spec.role)
    if fam == "ro":
        return rs.kernel_name(spec.mode)
    return rs.kernel_name()


def instance_id_for(spec: BatchnormAotSpec) -> str:
    """SHA-1 hex digest naming an instance: arch, operation, LLVM flavor, ABI, label, and the
    geometry rank when it is not 0 (so the ids of rank 0 are those the instances had before
    the rank existed)."""
    target = spec.target()
    parts = (
        spec.ARCH,
        spec.OP,
        target.llvm_flavor,
        _dsp.BATCHNORM_ABI_VERSION,
        kernel_label(replace(spec, instance_id="")),
    )
    if spec.geom_rank:
        parts += (f"rank{spec.geom_rank}",)
    text = "|".join(parts)
    return hashlib.sha1(text.encode()).hexdigest()


@functools.lru_cache(maxsize=None)
def _dyn_candidates() -> dict:
    """spec_id -> dispatcher candidate of the one-block (with the register-cached training
    ones), flat and single-backward kernels (the backward ones: loop, fused-statistics and
    register-cached forms)."""
    out = {c.spec_id: c for c in _dsp.dynamic_batchnorm_candidates()}
    out.update({c.spec_id: c for c in _dsp.dynamic_batchnorm_train_cached_candidates()})
    for cands in _single_bwd_candidate_sets():
        out.update({c.spec_id: c for c in cands})
    return out


def _single_bwd_candidate_sets() -> tuple:
    """The dispatcher's single-launch backward candidates: the loop kernels, the fused
    no-saved-statistics loop kernels, both register-cached forms and their ragged forms (only
    the fused one ships kernels)."""
    return (
        _dsp.dynamic_batchnorm_bwd_candidates(),
        _dsp.dynamic_batchnorm_bwd_recompute_candidates(),
        _dsp.dynamic_batchnorm_bwd_cached_candidates(False),
        _dsp.dynamic_batchnorm_bwd_cached_candidates(True),
        _dsp.dynamic_batchnorm_bwd_ragged_candidates(True),
        _dsp.dynamic_batchnorm_bwd_ragged_candidates(False),
    )


def _candidate(spec: BatchnormAotSpec):
    """The dispatcher's candidate of ``spec``'s family (the one that admits problems)."""
    fam = spec.kernel_family
    fr = "_fr" if spec.fast_reduce else ""
    cpb = f"_cpb{spec.channels_per_block}" if spec.channels_per_block != 1 else ""
    ng = f"_ng{spec.n_groups}" if spec.n_groups != 1 else ""
    k = f"_k{spec.reg_chunks}" if spec.reg_chunks else ""
    rg = "_rg" if spec.ragged else ""
    if fam == "dyn":
        sid = f"batchnorm_dyn_b{spec.block_size}_v{spec.vec}{cpb}{ng}{k}{rg}{fr}"
        return _dyn_candidates().get(sid)
    if fam == "bwd":
        stem = "batchnorm_bwd_rs_dyn" if spec.recompute_stats else "batchnorm_bwd_dyn"
        sid = f"{stem}_b{spec.block_size}_v{spec.vec}{cpb}{ng}{k}{rg}{fr}"
        return _dyn_candidates().get(sid)
    if fam == "flat":
        al = "_al" if spec.aligned else ""
        sid = f"batchnorm_flat_b{spec.block_size}_v{spec.vec}_u{spec.unroll}{al}"
        return _dyn_candidates().get(sid)
    if fam == "split":
        return _dsp.BatchNormSplitCandidate(
            spec.block_size, spec.vec, bool(spec.fast_reduce), spec.mode == "bwd"
        )
    if fam == "nhwc":
        variant = {ROLE_INFER: "infer", ROLE_FUSED: "fused"}.get(spec.role, "split")
        return _dsp.BatchNormNhwcCandidate(
            spec.mode,
            variant,
            spec.block_size,
            spec.tx,
            spec.vec,
            spec.unroll,
        )
    if fam == "mcw":
        return _dsp.BatchNormMcwCandidate(
            spec.mode, spec.waves, spec.cpw, spec.npw, spec.slots, spec.vec
        )
    if fam == "ro":
        return _dsp.BatchNormRoCandidate(
            spec.block_size,
            spec.vec,
            spec.regs,
            bool(spec.fast_reduce),
            spec.mode == "bwd",
        )
    return None


# ---------------------------------------------------------------------------
# Support predicate and build
# ---------------------------------------------------------------------------


def _expected_kind(spec: BatchnormAotSpec) -> tuple:
    return (spec.kernel_family, spec.mode, spec.role)


def supports_batchnorm_aot(
    spec: BatchnormAotSpec, *, arch: str | None = None
) -> tuple[bool, str]:
    """Whether ``spec`` is a packageable instance of its engine (on ``arch``, by
    default the spec's own); rocKE's validators decide last."""
    if (
        not isinstance(spec, BatchnormAotSpec)
        or spec.ARCH not in TARGETS
        or not spec.OP
    ):
        return (
            False,
            "expected one of "
            f"{sorted(c.__name__ for ops in SPEC_CLASSES.values() for c in ops.values())}",
        )
    if arch is not None and arch != spec.ARCH:
        return False, f"a {type(spec).__name__} requires arch={spec.ARCH}, got {arch!r}"
    if spec.dtype not in _DTYPES:
        return False, "the packaged batchnorm contract supports fp16, bf16 or fp32 only"
    if spec.out_dtype not in _OUT_DTYPES:
        return False, f"out_dtype must be one of {_OUT_DTYPES}"
    if spec.out_dtype == OUT_F32 and spec.dtype == "fp32":
        return False, "out_dtype fp32 is the upcast of a 16-bit X: same is fp32"
    if spec.kernel_family not in KERNEL_FAMILIES:
        return False, f"kernel_family must be one of {KERNEL_FAMILIES}"
    if spec.mode not in _MODES:
        return False, f"mode must be one of {_MODES}"
    if spec.layout != ("NHWC" if spec.kernel_family == "nhwc" else "NCHW"):
        return False, "layout does not match the kernel family"
    if spec.wave_size != spec.target().wave_size:
        return False, f"wave_size must be {spec.target().wave_size}"
    if (
        type(spec.instance_id) is not str
        or len(spec.instance_id) != _INSTANCE_ID_LENGTH
        or any(c not in "0123456789abcdef" for c in spec.instance_id)
    ):
        return False, "instance_id must be a SHA-1 hex digest (40 hex)"
    allowed = set(FAMILY_GEOMETRY[spec.kernel_family])
    for name in GEOMETRY_FIELDS:
        if name not in allowed and getattr(spec, name) != 0:
            return False, f"{spec.kernel_family} kernels do not take {name}"
    if spec.fast_reduce not in (0, 1) or spec.aligned not in (0, 1):
        return False, "fast_reduce and aligned are 0 or 1"
    if (
        spec.recompute_stats not in (0, 1)
        or spec.ragged not in (0, 1)
        or spec.reg_chunks < 0
    ):
        return (
            False,
            "recompute_stats and ragged are 0 or 1 and reg_chunks is not negative",
        )
    if not 0 <= spec.geom_rank < geom_rank_count(spec):
        return False, "geom_rank is outside the geometry ranks the kernel is offered at"
    if (
        spec.out_dtype == OUT_F32
        and spec.kernel_family in ("split", "nhwc")
        and spec.mode == "train"
        and spec.role == ROLE_REDUCE
    ):
        return False, "a forward statistics-reduce kernel reads no Y: out_dtype is same"
    kind = _expected_kind(spec)
    primary = kind in _PRIMARY_KINDS[spec.OP]
    helper_kind = kind in _HELPER_KINDS[spec.OP]
    if not (primary or helper_kind):
        return False, f"engine {spec.OP} has no {kind} kernel"
    if bool(spec.helper) != (not primary):
        return (
            False,
            "helper must be 1 exactly for the kernels the engine only launches",
        )
    ok, why = _rocke_valid(spec)
    if not ok:
        return False, why
    if spec.instance_id != instance_id_for(spec):
        return (
            False,
            f"instance {spec.instance_id} is not the id its fields describe "
            f"({instance_id_for(spec)}): the catalog and this adapter disagree",
        )
    return True, ""


def _rocke_valid(spec: BatchnormAotSpec) -> tuple[bool, str]:
    fam, arch = spec.kernel_family, spec.ARCH
    try:
        rs = _rocke_spec(spec)
    except (TypeError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if fam == "dyn":
        return _bn.is_valid_spec(rs, arch)
    if fam == "flat":
        return _bn.is_valid_flat_infer_spec(rs, arch)
    if fam == "split":
        return _bn.is_valid_split_dyn_spec(rs, arch)
    if fam == "nhwc":
        return _bn.is_valid_nhwc_spec(rs, arch)
    if fam == "mcw":
        return _bn.is_valid_mcw_spec(rs, arch)
    if fam == "ro":
        return _ro.is_valid_ro_spec(rs, arch)
    return _bn.is_valid_bwd_spec(rs, arch)


def _flavor_rank(flavor: str) -> int:
    return int(flavor.removeprefix("llvm"))


def _require_packaged_flavor(target: BatchnormAotTarget) -> None:
    """Refuse to package under an LLVM older than the catalog's (see the conv
    adapters: an older COMGR compiles the same IR to different, slower code)."""
    from kernels.conv.kernel_identity import current_llvm_flavor

    flavor = current_llvm_flavor()
    if _flavor_rank(flavor) < _flavor_rank(target.llvm_flavor):
        raise ValueError(
            f"{target.arch} batchnorm engines package {target.llvm_flavor} kernels, but "
            f"this process lowers to {flavor} (an older COMGR): set "
            f"HIPKERNELPROVIDER_ROCKE_COMGR_LIB to a COMGR of LLVM "
            f"{_flavor_rank(target.llvm_flavor)} or newer"
        )


def _build_batchnorm_aot(spec: BatchnormAotSpec, arch: str) -> KernelDef:
    ok, reason = supports_batchnorm_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT batchnorm instance: {reason}")
    _require_packaged_flavor(spec.target())
    return _construct(spec)


def _construct(spec: BatchnormAotSpec) -> KernelDef:
    """The rocKE kernel of ``spec``, with no packaging checks."""
    rs = _rocke_spec(spec)
    fam, role = spec.kernel_family, spec.role
    if fam == "dyn":
        return _bn.build_batchnorm2d(rs)
    if fam == "flat":
        return _bn.build_batchnorm2d_flat_infer(rs)
    if fam == "split":
        if spec.mode == "bwd":
            build = (
                _bn.build_batchnorm2d_bwd_split_reduce
                if role == ROLE_REDUCE
                else _bn.build_batchnorm2d_bwd_split_apply
            )
        else:
            build = (
                _bn.build_batchnorm2d_split_dyn_reduce
                if role == ROLE_REDUCE
                else _bn.build_batchnorm2d_split_dyn_apply
            )
        return build(rs)
    if fam == "nhwc":
        return _bn.build_batchnorm2d_nhwc(rs, role)
    if fam == "mcw":
        return _bn.build_batchnorm2d_mcw(rs)
    if fam == "ro":
        return (
            _ro.build_batchnorm2d_ro_bwd(rs)
            if spec.mode == "bwd"
            else _ro.build_batchnorm2d_ro_train(rs)
        )
    return _bn.build_batchnorm2d_bwd_dynamic(rs)


def supports_gfx950_batchnorm_infer_aot(
    spec: Gfx950BatchnormInferAotSpec, *, arch: str = "gfx950"
) -> tuple[bool, str]:
    """The support predicate hkp_pack resolves for :func:`build_gfx950_batchnorm_infer_aot`."""
    return _supports_op(spec, "infer", arch)


def supports_gfx950_batchnorm_fwd_train_aot(
    spec: Gfx950BatchnormFwdTrainAotSpec, *, arch: str = "gfx950"
) -> tuple[bool, str]:
    """The support predicate hkp_pack resolves for :func:`build_gfx950_batchnorm_fwd_train_aot`."""
    return _supports_op(spec, "fwd_train", arch)


def supports_gfx950_batchnorm_bwd_aot(
    spec: Gfx950BatchnormBwdAotSpec, *, arch: str = "gfx950"
) -> tuple[bool, str]:
    """The support predicate hkp_pack resolves for :func:`build_gfx950_batchnorm_bwd_aot`."""
    return _supports_op(spec, "bwd", arch)


def _supports_op(spec, op: str, arch: str) -> tuple[bool, str]:
    if isinstance(spec, BatchnormAotSpec) and spec.OP != op:
        return (
            False,
            f"a {type(spec).__name__} belongs to the {spec.OP} engine, not {op}",
        )
    return supports_batchnorm_aot(spec, arch=arch)


def build_gfx950_batchnorm_infer_aot(
    spec: Gfx950BatchnormInferAotSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """The typed ``(spec, *, arch)`` entry point hkp_pack calls for an instance of
    hipkernel:Gfx950BatchnormInferAot."""
    return _build_batchnorm_aot(spec, arch)


def build_gfx950_batchnorm_fwd_train_aot(
    spec: Gfx950BatchnormFwdTrainAotSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """The typed ``(spec, *, arch)`` entry point hkp_pack calls for an instance of
    hipkernel:Gfx950BatchnormFwdTrainAot."""
    return _build_batchnorm_aot(spec, arch)


def build_gfx950_batchnorm_bwd_aot(
    spec: Gfx950BatchnormBwdAotSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """The typed ``(spec, *, arch)`` entry point hkp_pack calls for an instance of
    hipkernel:Gfx950BatchnormBwdAot."""
    return _build_batchnorm_aot(spec, arch)


# ---------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------

STAT_FORMS = _dsp.STAT_FORMS


@dataclass(frozen=True)
class BatchnormAotProblem:
    """What a hipDNN batchnorm node gives an engine.

    ``op``: ``infer`` (inference, either node type), ``fwd_train`` (forward training)
    or ``bwd`` (backward). ``layout``: ``NCHW`` (channel-first, rank 3 / 4 / 5) or
    ``NHWC`` (channel-last); the spatial extents fold into ``h`` (every leading one) and
    ``w`` (the last one; ``h = 1`` for rank 3). ``dtype`` is the ``X`` dtype, ``out_dtype``
    the ``Y`` (infer, fwd_train) or ``dY`` (bwd) stream: ``same`` or ``fp32`` (f32 beside a
    16-bit ``X``). Statistics, scale and bias are always f32.

    ``stat_form`` (infer only): ``var_eps`` for ``BatchnormInferenceAttributesVarianceExt``
    (variance + epsilon operands), ``inv_var`` for ``BatchnormInferenceAttributes``
    (inverse standard deviation, no epsilon). ``running`` (fwd_train): the previous
    and next running statistics (and momentum) are present, all four or none. ``saved``:
    for fwd_train the saved mean / inverse standard deviation outputs are requested; for
    bwd the saved mean and inverse standard deviation are inputs (when ``False`` the
    engine recomputes them, one extra statistics pass).
    """

    op: str
    layout: str
    n: int
    c: int
    h: int
    w: int
    dtype: str
    out_dtype: str = OUT_SAME
    stat_form: str = "var_eps"
    running: bool = False
    saved: bool = True


def fold_spatial(spatial: Sequence[int]) -> tuple[int, int]:
    """``(h, w)`` of a graph's spatial extents (rank 3: one, 4: two, 5: three)."""
    spatial = tuple(int(s) for s in spatial)
    if not 1 <= len(spatial) <= 3:
        raise ValueError("batchnorm tensors have 1 to 3 spatial extents")
    h = 1
    for s in spatial[:-1]:
        h *= s
    return h, spatial[-1]


#: Refusal reasons (the native pack states the same text).
REASON_HELPER = "a helper kernel is launched only by the plan of another instance"
REASON_RO_CAPACITY = "read-once kernels need the device's co-resident CTA capacity"
REASON_NO_STATISTICS_KERNEL = "no statistics kernel for this backward instance: its training twin is not a valid kernel"


def _problem_error(problem: BatchnormAotProblem) -> str:
    """Why ``problem`` is outside the engine contract, else ``""``."""
    if problem.op not in OPS:
        return f"op must be one of {OPS}"
    if problem.layout not in _LAYOUTS:
        return f"layout must be one of {_LAYOUTS}"
    if problem.dtype not in _DTYPES:
        return f"unsupported dtype {problem.dtype!r}; fp16/bf16/fp32 only"
    if problem.out_dtype not in _OUT_DTYPES:
        return f"out_dtype must be one of {_OUT_DTYPES}"
    if problem.stat_form not in STAT_FORMS:
        return f"stat_form {problem.stat_form!r} must be one of {STAT_FORMS}"
    if problem.op != "infer" and problem.stat_form != "var_eps":
        return "stat_form applies to inference only"
    if problem.running and problem.op != "fwd_train":
        return "running statistics belong to forward training"
    for name in ("n", "c", "h", "w"):
        if int(getattr(problem, name)) <= 0:
            return f"{name} must be positive"
    why = _bn.bn_out_dtype_error(_f(problem.dtype), _out_token(problem.out_dtype))
    if why:
        return why
    if problem.out_dtype == OUT_F32 and problem.dtype == "fp32":
        return "out_dtype fp32 is the upcast of a 16-bit X"
    return ""


def _request(problem: BatchnormAotProblem, arch: str) -> "_dsp.BatchNormRequest":
    return _dsp.BatchNormRequest(
        n=int(problem.n),
        c=int(problem.c),
        h=int(problem.h),
        w=int(problem.w),
        arch=arch,
        training=problem.op == "fwd_train",
        dtype=problem.dtype,
        backward=problem.op == "bwd",
        layout=problem.layout.lower(),
        stat_form=problem.stat_form,
        running=bool(problem.running),
        saved=bool(problem.saved),
        out_dtype=_out_token(problem.out_dtype),
    )


def problem_refusal(problem: BatchnormAotProblem, arch: str = "gfx950") -> str:
    """Why no instance serves ``problem`` (the contract's refusals: element count
    >= 2**31, training with one value per channel, unsupported dtype combinations),
    else ``""``."""
    error = _problem_error(problem)
    if error:
        return error
    errors = _dsp.batchnorm_request_errors(_request(problem, arch))
    return "; ".join(errors)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

#: Kernel argument kinds (``BatchnormAotStep.args``).
ARG_BUF = "buf"  # a graph tensor's device pointer, by name
ARG_NULL = "null"  # a null pointer (an absent optional operand)
ARG_WS = "ws"  # a workspace region's device pointer, by region name
ARG_INT = "int"  # an i32 value
ARG_SCALAR = "scalar"  # a graph scalar operand, by name ("eps", "momentum"), as f32
ARG_FLOAT = "float"  # an f32 literal
ARG_KINDS = (ARG_BUF, ARG_NULL, ARG_WS, ARG_INT, ARG_SCALAR, ARG_FLOAT)

#: Graph tensors a step binds (``ARG_BUF`` values).
BUFFERS = (
    "x",
    "y",
    "scale",
    "bias",
    "mean",
    "variance",
    "inv_variance",
    "running_mean_in",
    "running_var_in",
    "running_mean_out",
    "running_var_out",
    "saved_mean",
    "saved_inv_variance",
    "dy",
    "dx",
    "dscale",
    "dbias",
)

#: Kernel argument order per (kernel_family, mode, role): the parameter names of the
#: rocKE kernel's signature, which :func:`kernel_arg_names` rebuilds for the checks.
_STAT_FWD = (
    "RunningMeanIn",
    "RunningVarIn",
    "RunningMeanOut",
    "RunningVarOut",
    "SavedMean",
    "SavedInvStd",
)
_DIMS = ("N", "C", "H", "W")
_SPLIT_GEOM = ("NChunk", "HwChunk", "SplitHw", "SplitN")
_RO_TAIL = ("SyncI", "SyncF", "Err")
_RO_GEOM = _SPLIT_GEOM + ("Grid", "Epoch", "MaxSpin")
_BWD_BUFS = ("X", "dY", "Scale", "Mean", "InvStd", "dX", "dScale", "dBias")
ARG_ORDER = {
    ("dyn", "infer", ROLE_MAIN): (
        ("X", "Gamma", "Beta", "Y", "Mean", "VarOrInvVar") + _DIMS + ("eps", "inv_var")
    ),
    ("flat", "infer", ROLE_MAIN): (
        ("X", "Gamma", "Beta", "Y", "Mean", "VarOrInvVar") + _DIMS + ("eps", "inv_var")
    ),
    ("dyn", "train", ROLE_MAIN): (
        ("X", "Gamma", "Beta", "Y") + _STAT_FWD + _DIMS + ("eps", "momentum")
    ),
    ("split", "train", ROLE_REDUCE): ("X", "Workspace") + _DIMS + _SPLIT_GEOM,
    ("split", "train", ROLE_APPLY): (
        ("X", "Workspace", "Gamma", "Beta", "Y")
        + _STAT_FWD
        + _DIMS
        + ("eps", "momentum")
        + _SPLIT_GEOM
    ),
    ("nhwc", "infer", ROLE_INFER): (
        ("X", "Gamma", "Beta", "Y", "Mean", "VarOrInvVar")
        + _DIMS
        + ("eps", "inv_var", "RowsPerCta")
    ),
    ("nhwc", "train", ROLE_FUSED): (
        ("X", "Gamma", "Beta", "Y") + _STAT_FWD + _DIMS + ("eps", "momentum")
    ),
    ("nhwc", "train", ROLE_REDUCE): ("X", "Workspace") + _DIMS + ("RowsPerCta",),
    ("nhwc", "train", ROLE_APPLY): (
        ("X", "Workspace", "Gamma", "Beta", "Y")
        + _STAT_FWD
        + _DIMS
        + ("eps", "momentum", "RowsPerCta", "Splits")
    ),
    ("mcw", "train", ROLE_MAIN): (
        ("X", "Gamma", "Beta", "Y") + _STAT_FWD + _DIMS + ("eps", "momentum")
    ),
    ("ro", "train", ROLE_MAIN): (
        ("X", "Gamma", "Beta", "Y")
        + _STAT_FWD
        + _RO_TAIL
        + _DIMS
        + ("eps", "momentum")
        + _RO_GEOM
    ),
    ("bwd", "bwd", ROLE_MAIN): _BWD_BUFS + _DIMS,
    ("split", "bwd", ROLE_REDUCE): (
        ("X", "dY", "Mean", "InvStd", "Workspace") + _DIMS + _SPLIT_GEOM
    ),
    ("split", "bwd", ROLE_APPLY): (
        ("X", "dY", "Scale", "Mean", "InvStd", "Workspace", "dX", "dScale", "dBias")
        + _DIMS
        + _SPLIT_GEOM
    ),
    ("nhwc", "bwd", ROLE_FUSED): _BWD_BUFS + _DIMS,
    ("nhwc", "bwd", ROLE_REDUCE): (
        ("X", "dY", "Mean", "InvStd", "Workspace") + _DIMS + ("RowsPerCta",)
    ),
    ("nhwc", "bwd", ROLE_APPLY): (
        ("X", "dY", "Scale", "Mean", "InvStd", "Workspace", "dX", "dScale", "dBias")
        + _DIMS
        + ("RowsPerCta", "Splits")
    ),
    ("mcw", "bwd", ROLE_MAIN): _BWD_BUFS + _DIMS,
    ("ro", "bwd", ROLE_MAIN): (
        _BWD_BUFS + _RO_TAIL + _DIMS + _SPLIT_GEOM + ("Grid", "Epoch", "MaxSpin")
    ),
}


#: Argument order of the fused no-saved-statistics backward kernel (``recompute_stats``): no
#: ``Mean`` / ``InvStd``, the statistics epsilon after ``W``.
ARG_ORDER_FUSED_STATS = ("X", "dY", "Scale", "dX", "dScale", "dBias") + _DIMS + ("eps",)


def arg_order(spec: BatchnormAotSpec) -> tuple[str, ...]:
    """The kernel argument names of ``spec`` in ABI order (:data:`ARG_ORDER` by kind; the
    fused-statistics backward kernel has its own)."""
    if spec.kernel_family == "bwd" and spec.recompute_stats:
        return ARG_ORDER_FUSED_STATS
    return ARG_ORDER[(spec.kernel_family, spec.mode, spec.role)]


def kernel_arg_names(spec: BatchnormAotSpec) -> tuple[str, ...]:
    """The argument names (ABI order) of the kernel ``spec`` builds, read from the
    built kernel itself."""
    return tuple(p.name for p in _construct(spec).params)


@dataclass(frozen=True)
class BatchnormAotStep:
    """One kernel launch of a plan.

    ``kernel`` is the rocKE label of the instance launched (the primary's own, or a
    helper's); ``args`` the kernel arguments in ABI order, each ``(name, kind, value)``
    (:data:`ARG_KINDS`; a null pointer's value is ``0``). The workgroup is
    ``(block, 1, 1)``.
    """

    kernel: str
    grid: tuple[int, int, int]
    block: int
    args: tuple[tuple[str, str, object], ...]


@dataclass(frozen=True)
class BatchnormAotPlan:
    """Everything a batchnorm AOT engine does to run one instance on one problem, in
    order: zero the ``memsets`` regions, then launch ``steps`` on one stream.

    ``workspaces`` are ``(name, offset, bytes)`` regions of the one workspace;
    ``memsets`` the names of the regions zeroed before the first launch (the
    read-once exchange words and error counters).
    """

    steps: tuple[BatchnormAotStep, ...]
    workspaces: tuple[tuple[str, int, int], ...] = ()
    memsets: tuple[str, ...] = ()
    #: Number of recomputation (statistics) launches at the start of ``steps``.
    stats_launches: int = 0

    @property
    def workspace_bytes(self) -> int:
        return max((offset + size for _, offset, size in self.workspaces), default=0)

    @property
    def launches(self) -> int:
        return len(self.steps)

    def region(self, name: str) -> tuple[int, int]:
        for region, offset, size in self.workspaces:
            if region == name:
                return offset, size
        raise KeyError(f"the plan has no workspace region {name!r}")

    def memset_spans(self) -> tuple[tuple[int, int], ...]:
        """The zero-fills the executor issues, ``(offset, bytes)`` in launch order: regions
        of ``memsets`` that follow each other in the workspace are one fill, so a
        read-once plan costs one memset launch, not one per exchange region."""
        spans: list[list[int]] = []
        for name in self.memsets:
            offset, size = self.region(name)
            if spans and spans[-1][0] + spans[-1][1] == offset:
                spans[-1][1] += size
            else:
                spans.append([offset, size])
        return tuple((offset, size) for offset, size in spans)

    def serialize(self) -> list[int]:
        """The plan as one integer sequence, the native pack's format."""
        out = [self.workspace_bytes, len(self.workspaces)]
        for name, offset, size in self.workspaces:
            out += [_name_code(name), offset, size]
        out.append(len(self.memsets))
        out += [_name_code(name) for name in self.memsets]
        out += [self.stats_launches, len(self.steps)]
        for step in self.steps:
            out += [_name_code(step.kernel), *step.grid, step.block, len(step.args)]
            for name, kind, value in step.args:
                out += [_name_code(name), ARG_KINDS.index(kind)]
                out.append(_arg_word(kind, value))
        return out

    def digest(self) -> int:
        """FNV-1a 64 over :meth:`serialize`, each value as 8 little-endian bytes."""
        h = _FNV_OFFSET
        for value in self.serialize():
            for byte in (value & _U64).to_bytes(8, "little"):
                h = ((h ^ byte) * _FNV_PRIME) & _U64
        return h


_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U64 = (1 << 64) - 1


def _name_code(name: str) -> int:
    """FNV-1a 64 of a name: labels and region names enter a digest by hash."""
    h = _FNV_OFFSET
    for byte in name.encode():
        h = ((h ^ byte) * _FNV_PRIME) & _U64
    return h


def _arg_word(kind: str, value) -> int:
    if kind == ARG_NULL:
        return 0
    if kind in (ARG_BUF, ARG_WS, ARG_SCALAR):
        return _name_code(str(value))
    if kind == ARG_INT:
        return int(value)
    import struct

    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _align(value: int, alignment: int = WORKSPACE_ALIGN) -> int:
    return -(-int(value) // alignment) * alignment


def _dims(problem: BatchnormAotProblem) -> dict:
    return {
        "N": (ARG_INT, int(problem.n)),
        "C": (ARG_INT, int(problem.c)),
        "H": (ARG_INT, int(problem.h)),
        "W": (ARG_INT, int(problem.w)),
    }


_NULL = (ARG_NULL, 0)


def _buf(name: str) -> tuple:
    return (ARG_BUF, name)


def _fwd_values(problem: BatchnormAotProblem, *, y: bool = True) -> dict:
    """Arguments of a training forward kernel's statistics-and-output block."""
    if problem.running:
        stats = {
            "RunningMeanIn": _buf("running_mean_in"),
            "RunningVarIn": _buf("running_var_in"),
            "RunningMeanOut": _buf("running_mean_out"),
            "RunningVarOut": _buf("running_var_out"),
        }
        momentum = (ARG_SCALAR, "momentum")
    else:
        stats = {k: _NULL for k in _STAT_FWD[:4]}
        momentum = (ARG_FLOAT, 0.0)
    saved = (
        {"SavedMean": _buf("saved_mean"), "SavedInvStd": _buf("saved_inv_variance")}
        if problem.saved
        else {"SavedMean": _NULL, "SavedInvStd": _NULL}
    )
    return {
        "X": _buf("x"),
        "Gamma": _buf("scale"),
        "Beta": _buf("bias"),
        "Y": _buf("y") if y else _NULL,
        **stats,
        **saved,
        **_dims(problem),
        "eps": (ARG_SCALAR, "eps"),
        "momentum": momentum,
    }


def _stats_values(problem: BatchnormAotProblem) -> dict:
    """Arguments of the statistics pre-pass (a training kernel with ``Y`` and the running
    update off): the recomputed statistics land in the workspace; ``Gamma`` / ``Beta``
    are loaded, never used, so the backward ``scale`` stands in for both."""
    return {
        "X": _buf("x"),
        "Gamma": _buf("scale"),
        "Beta": _buf("scale"),
        "Y": _NULL,
        **{k: _NULL for k in _STAT_FWD[:4]},
        "SavedMean": (ARG_WS, "stats_mean"),
        "SavedInvStd": (ARG_WS, "stats_inv_variance"),
        **_dims(problem),
        "eps": (ARG_FLOAT, BWD_RECOMPUTE_EPS),
        "momentum": (ARG_FLOAT, 0.0),
    }


def _bwd_values(problem: BatchnormAotProblem) -> dict:
    if problem.saved:
        mean, inv = _buf("saved_mean"), _buf("saved_inv_variance")
    else:
        mean, inv = (ARG_WS, "stats_mean"), (ARG_WS, "stats_inv_variance")
    return {
        "X": _buf("x"),
        "dY": _buf("dy"),
        "Scale": _buf("scale"),
        "Mean": mean,
        "InvStd": inv,
        "dX": _buf("dx"),
        "dScale": _buf("dscale"),
        "dBias": _buf("dbias"),
        **_dims(problem),
    }


def _fused_stats_bwd_values(problem: BatchnormAotProblem) -> dict:
    """Arguments of the fused no-saved-statistics backward kernel: the statistics come from
    ``X`` inside the kernel, with the pre-pass epsilon."""
    values = _bwd_values(problem)
    del values["Mean"], values["InvStd"]
    values["eps"] = (ARG_FLOAT, BWD_RECOMPUTE_EPS)
    return values


def _infer_values(problem: BatchnormAotProblem) -> dict:
    inv = problem.stat_form == "inv_var"
    return {
        "X": _buf("x"),
        "Gamma": _buf("scale"),
        "Beta": _buf("bias"),
        "Y": _buf("y"),
        "Mean": _buf("mean"),
        "VarOrInvVar": _buf("inv_variance" if inv else "variance"),
        **_dims(problem),
        "eps": (ARG_FLOAT, _dsp.BatchNormRequest.eps) if inv else (ARG_SCALAR, "eps"),
        "inv_var": (ARG_INT, 1 if inv else 0),
    }


def _step(
    spec: BatchnormAotSpec, grid, block: int, values: dict, order=None
) -> BatchnormAotStep:
    order = order or arg_order(spec)
    missing = [name for name in order if name not in values]
    if missing:
        raise KeyError(f"no value for kernel argument(s) {missing} of {spec.label}")
    args = tuple((name, *values[name]) for name in order)
    return BatchnormAotStep(spec.label, tuple(int(g) for g in grid), int(block), args)


# -- helper specs ---------------------------------------------------------


def _same(spec: BatchnormAotSpec, **changes) -> BatchnormAotSpec:
    return replace(spec, **changes).with_instance_id()


def reduce_helper(spec: BatchnormAotSpec) -> BatchnormAotSpec | None:
    """The ``reduce`` kernel an ``apply`` instance of a two-launch family launches first.

    A forward ``reduce`` reads no ``Y`` (always the same-dtype kernel); a backward one
    reads ``dY`` (the instance's own ``out_dtype``)."""
    if spec.role != ROLE_APPLY or spec.kernel_family not in ("split", "nhwc"):
        return None
    out = spec.out_dtype if spec.mode == "bwd" else OUT_SAME
    return _same(spec, role=ROLE_REDUCE, out_dtype=out, helper=1, geom_rank=0)


def stats_helpers(spec: BatchnormAotSpec) -> tuple[BatchnormAotSpec, ...]:
    """The training kernels (in launch order) of the statistics pre-pass of backward
    instance ``spec``: its training twin (``bwd_recompute_plan``), same geometry, same-dtype
    ``X`` stream. Empty for a spec that is not a backward primary, and for the fused and
    register-cached backward kernels (the fused one computes its statistics itself; the
    register-cached one has no training twin)."""
    if (
        spec.OP != "bwd"
        or spec.mode != "bwd"
        or spec.helper
        or spec.role == ROLE_REDUCE
        or spec.reg_chunks
        or spec.recompute_stats
    ):
        return ()
    fam = spec.kernel_family
    twin = replace(spec, mode="train", out_dtype=OUT_SAME, helper=1, geom_rank=0)
    if fam == "bwd":
        twin = replace(
            twin,
            kernel_family="dyn",
            role=ROLE_MAIN,
            unroll=0,
            aligned=0,
        )
        return (twin.with_instance_id(),)
    if fam == "split":
        return (
            _same(twin, role=ROLE_REDUCE),
            _same(twin, role=ROLE_APPLY),
        )
    if fam == "nhwc":
        if spec.role == ROLE_FUSED:
            return (_same(twin, role=ROLE_FUSED),)
        return (
            _same(twin, role=ROLE_REDUCE),
            _same(twin, role=ROLE_APPLY),
        )
    return (twin.with_instance_id(),)


def helper_specs(spec: BatchnormAotSpec) -> tuple[BatchnormAotSpec, ...]:
    """Every helper instance the plans of ``spec`` may launch."""
    out = []
    reduce = reduce_helper(spec)
    if reduce is not None:
        out.append(reduce)
    for stats in stats_helpers(spec):
        out.append(stats)
        reduce = reduce_helper(replace(stats, helper=0))
        if reduce is not None and reduce.label not in {h.label for h in out}:
            out.append(replace(reduce, helper=1))
    seen, unique = set(), []
    for h in out:
        if h.label not in seen:
            seen.add(h.label)
            unique.append(h)
    return tuple(unique)


# -- plan choice ----------------------------------------------------------
#
# Inside one kernel the launch geometry (split counts, rows per CTA, read-once grid) is
# a run-time choice among rocKE's admissible plans. The native pack ports these rules.

#: Tuning constants of the plan-choice rules (:func:`pick_plan`).
SPLIT_MIN_CTAS = 1024
SPLIT_TARGET_ITERS = 6
NHWC_CTAS_PER_WAVE = 512


def _split_iters(plan, spec: BatchnormAotSpec, hw: int) -> int:
    """Vector sweeps one CTA of a split launch makes over its chunk."""
    elems = plan.n_chunk * min(plan.hw_chunk, hw)
    return -(-elems // (spec.block_size * spec.vec))


def _nhwc_iters(plan, spec: BatchnormAotSpec) -> int:
    """Row sweeps one CTA of an NHWC launch makes (rows per CTA over the block's row
    lanes times the unroll)."""
    base = (spec.block_size // spec.tx) * spec.unroll
    return plan.rows_per_cta // base if plan.rows_per_cta >= base else 1


#: Geometries one kernel is offered with: its ``GEOM_RANKS`` best admissible plans under the
#: ranking key of :func:`pick_plan` (rank 0 is the plan the kernel always ran). A catalog
#: instance of a split / NHWC / read-once kernel names its rank, so one compiled kernel is
#: offered up to this many times and the choice among geometries is the engine's
#: (a heuristic, or the autotune sweep).
GEOM_RANKS = 3


def geom_rank_count(spec: BatchnormAotSpec) -> int:
    """How many catalog instances ``spec`` is offered as: one per geometry rank for a primary
    split, NHWC (not ``fused``, whose plan is unique) or read-once kernel, else one."""
    if spec.helper or spec.kernel_family not in ("split", "nhwc", "ro"):
        return 1
    return 1 if spec.role == ROLE_FUSED else GEOM_RANKS


def plan_rank_key(spec: BatchnormAotSpec, problem: BatchnormAotProblem):
    """The sort key of ``spec``'s plans for ``problem`` (smaller is better; all integer
    arithmetic), or ``None`` for a kernel family with no plan choice.

    * split: fewer CTAs than ``SPLIT_MIN_CTAS`` last, then the sweeps per CTA nearest
      ``SPLIT_TARGET_ITERS``, then the fewest splits, then the most batch splits;
    * NHWC: waves of ``NHWC_CTAS_PER_WAVE`` CTAs times the sweeps per CTA, then the
      fewest splits;
    * read-once: the fewest work items per channel, then the largest grid, then the most
      batch splits (a batch split is preferred to a spatial one).
    """
    c, hw = int(problem.c), int(problem.h) * int(problem.w)
    if spec.kernel_family == "split":
        return lambda p: (
            c * p.splits < SPLIT_MIN_CTAS,
            abs(_split_iters(p, spec, hw) - SPLIT_TARGET_ITERS),
            p.splits,
            -p.sn,
        )
    if spec.kernel_family == "nhwc":
        return lambda p: (
            -(-p.ctas // NHWC_CTAS_PER_WAVE) * _nhwc_iters(p, spec),
            p.splits,
        )
    if spec.kernel_family == "ro":
        return lambda p: (p.sn * p.sh, -p.grid, -p.sn)
    return None


def pick_plan(
    spec: BatchnormAotSpec,
    plans: Sequence,
    problem: BatchnormAotProblem,
    rank: int = 0,
):
    """The geometry of ``spec`` for ``problem`` among ``plans`` (rocKE's admissible
    geometries, in rocKE's enumeration order): the ``rank``-th best under
    :func:`plan_rank_key` (0 = the best, the first of the minimal key wins a tie), ``None``
    when there are not that many plans."""
    if not 0 <= rank < len(plans):
        return None
    key = plan_rank_key(spec, problem)
    return sorted(plans, key=key)[rank]


# -- group admission and steps --------------------------------------------


class _Cursor:
    """Workspace allocator of one plan."""

    def __init__(self) -> None:
        self.regions: list[tuple[str, int, int]] = []
        self.end = 0

    def add(self, name: str, size: int, *, at: int | None = None) -> int:
        offset = self.end if at is None else at
        self.regions.append((name, offset, int(size)))
        self.end = max(self.end, offset + int(size))
        return offset


_SINGLE_FAMILIES = ("dyn", "flat", "bwd", "mcw")


def _capacity(max_resident, label: str) -> int | None:
    if max_resident is None:
        return None
    return int(max_resident(label)) if callable(max_resident) else int(max_resident)


REASON_GEOM_RANK = "the kernel has no such geometry rank"
REASON_GEOM_RANK_PLANS = "the kernel has fewer admissible geometries than the rank"


def _ranked(spec, plans, problem, geom_rank: int):
    plan = pick_plan(spec, plans, problem, geom_rank)
    return (plan, "") if plan is not None else (None, REASON_GEOM_RANK_PLANS)


def _admit(
    spec: BatchnormAotSpec,
    req,
    problem: BatchnormAotProblem,
    arch: str,
    max_resident,
):
    """Admission and plan choice of one kernel group: ``(geometry, why)``.

    ``geometry`` is the ``spec.geom_rank``-th best split / NHWC / read-once plan, ``None``
    for one-launch kernels (``why`` is non-empty when the kernel does not serve ``req``).
    """
    n, c, h, w = (int(getattr(problem, k)) for k in "nchw")
    fam = spec.kernel_family
    geom_rank = spec.geom_rank
    if not 0 <= geom_rank < geom_rank_count(spec):
        return None, REASON_GEOM_RANK
    cand = spec.candidate()
    rs = spec.rocke_spec()
    if fam in ("dyn", "flat", "bwd"):
        if cand is None:
            return None, f"no dispatcher candidate for {spec.label}"
        ok, why = cand.admits(req)
        return None, "" if ok else why
    if fam == "mcw":
        ok, why = _bn.mcw_admits(rs, n, c, h, w)
        return None, "" if ok else why
    if fam == "split":
        plans = cand.plans(req)
        if not plans:
            return None, "no valid split plan"
        return _ranked(spec, plans, problem, geom_rank)
    if fam == "nhwc":
        plans = cand.plans(
            n, c, h, w, problem.dtype, arch, out_dtype=_out_token(problem.out_dtype)
        )
        if not plans:
            return None, "no valid NHWC plan"
        return _ranked(spec, plans, problem, geom_rank)
    cap = _capacity(max_resident, spec.label)
    if cap is None:
        return None, REASON_RO_CAPACITY
    plans = cand.plans(
        problem.dtype, n, c, h, w, cap, out_dtype=_out_token(problem.out_dtype)
    )
    if not plans:
        return None, "no admissible read-once plan"
    return _ranked(spec, plans, problem, geom_rank)


def _phase(
    spec: BatchnormAotSpec,
    problem: BatchnormAotProblem,
    geom,
    values: dict,
    *,
    sync: tuple[str, str] | None,
) -> tuple[list[BatchnormAotStep], int]:
    """The launches of one kernel group (``spec`` and its ``reduce`` helper) on ``geom``:
    ``(steps, scratch bytes)``. ``sync`` names the read-once exchange and error regions.
    """
    c = int(problem.c)
    fam = spec.kernel_family
    rs = spec.rocke_spec()
    if fam in _SINGLE_FAMILIES:
        grid, block = _launch_single(spec, rs, problem)
        return [_step(spec, grid, block, values)], 0
    if fam == "ro":
        plan = geom
        vals = {
            **values,
            "SyncI": (ARG_WS, sync[0]),
            "SyncF": (ARG_WS, sync[0]),
            "Err": (ARG_WS, sync[1]),
            "NChunk": (ARG_INT, plan.n_chunk),
            "HwChunk": (ARG_INT, plan.hw_chunk),
            "SplitHw": (ARG_INT, plan.sh),
            "SplitN": (ARG_INT, plan.sn),
            "Grid": (ARG_INT, plan.grid),
            "Epoch": (ARG_INT, 0),
            "MaxSpin": (ARG_INT, RO_MAX_SPIN),
        }
        return [_step(spec, (plan.grid, 1, 1), spec.block_size, vals)], 0
    cand = spec.candidate()
    if fam == "split":
        vals = {
            **values,
            "Workspace": (ARG_WS, "scratch"),
            "NChunk": (ARG_INT, geom.n_chunk),
            "HwChunk": (ARG_INT, geom.hw_chunk),
            "SplitHw": (ARG_INT, geom.sh),
            "SplitN": (ARG_INT, geom.sn),
        }
        grid = _bn.batchnorm2d_split_dyn_grid(c, geom)
        reduce = reduce_helper(spec)
        steps = [
            _step(reduce, grid, reduce.block_size, vals),
            _step(spec, grid, spec.block_size, vals),
        ]
        return steps, 4 * cand.workspace_floats(c, geom)
    # nhwc
    grid = _bn.batchnorm2d_nhwc_grid(c, geom)
    vals = {
        **values,
        "RowsPerCta": (ARG_INT, geom.rows_per_cta),
        "Splits": (ARG_INT, geom.splits),
        "Workspace": (ARG_WS, "scratch"),
    }
    if spec.role == ROLE_APPLY:
        reduce = reduce_helper(spec)
        steps = [
            _step(reduce, grid, reduce.block_size, vals),
            _step(spec, grid, spec.block_size, vals),
        ]
        return steps, 4 * cand.workspace_floats(c, geom)
    return [_step(spec, grid, spec.block_size, vals)], 0


def _launch_single(spec, rs, problem: BatchnormAotProblem):
    """``(grid, block)`` of a one-launch kernel (dyn / flat / bwd / mcw)."""
    n, c, h, w = (int(getattr(problem, k)) for k in "nchw")
    fam = spec.kernel_family
    if fam == "dyn":
        grid = _bn.batchnorm2d_grid(c, rs, n=n, h=h, w=w)
    elif fam == "flat":
        grid = _bn.batchnorm2d_flat_infer_grid(n, c, h, w, rs)
    elif fam == "bwd":
        grid = _bn.batchnorm2d_bwd_grid(c, rs)
    else:
        grid = _bn.batchnorm2d_mcw_grid(c, rs)
    block = spec.waves * spec.wave_size if fam == "mcw" else spec.block_size
    return grid, block


def _stats_capacity_error(stats: BatchnormAotSpec, geom, max_resident) -> str:
    """Why the read-once statistics kernel ``stats`` cannot run the backward plan ``geom``
    (the twin has its own register use, hence its own co-resident capacity), else ``""``.
    """
    cap = _capacity(max_resident, stats.label)
    if cap is None:
        return REASON_RO_CAPACITY
    if geom.grid > cap:
        return (
            f"plan grid {geom.grid} exceeds the co-resident capacity {cap} of the "
            "statistics kernel"
        )
    return ""


def batchnorm_aot_plan(
    spec: BatchnormAotSpec,
    problem: BatchnormAotProblem,
    *,
    max_resident=None,
) -> tuple[BatchnormAotPlan | None, str]:
    """The launch of instance ``spec`` on ``problem``, or ``(None, why)`` when the
    instance does not compute it. A split / NHWC / read-once instance runs the
    ``spec.geom_rank``-th best of its kernel's geometries (see :func:`pick_plan`).

    The served predicate is rocKE's own offer (the dispatcher's candidate admission, plan
    enumeration and launch geometry) on top of the engine contract
    (:func:`problem_refusal`). ``max_resident`` is the co-resident CTA capacity of a
    read-once kernel: an int, or a callable of the kernel label (the occupancy query of the
    compiled kernel); None refuses read-once kernels. The plan is what the native pack runs;
    it ports this function.
    """
    ok, why = supports_batchnorm_aot(spec)
    if not ok:
        return None, why
    if spec.helper:
        return None, REASON_HELPER
    arch = spec.ARCH
    error = problem_refusal(problem, arch)
    if error:
        return None, error
    if problem.op != spec.OP:
        return None, f"problem op {problem.op} != engine operation {spec.OP}"
    if problem.dtype != spec.dtype:
        return None, f"dtype {problem.dtype} != instance dtype {spec.dtype}"
    if problem.out_dtype != spec.out_dtype:
        return (
            None,
            f"out_dtype {problem.out_dtype} != instance out_dtype {spec.out_dtype}",
        )
    if problem.layout != spec.layout:
        return None, f"layout {problem.layout} != instance layout {spec.layout}"
    try:
        geom, why = _admit(spec, _request(problem, arch), problem, arch, max_resident)
        if why:
            return None, why
        if spec.OP == "infer":
            values = _infer_values(problem)
        elif spec.OP == "fwd_train":
            values = _fwd_values(problem)
        else:
            values = _bwd_values(problem)
        c = int(problem.c)
        cursor = _Cursor()
        steps: list[BatchnormAotStep] = []
        memsets: list[str] = []
        stats_steps: list[BatchnormAotStep] = []
        scratch = 0
        if spec.recompute_stats:
            # fused: the kernel computes the statistics itself (it admits no saved ones)
            values = _fused_stats_bwd_values(problem)
        elif spec.OP == "bwd" and not problem.saved:
            rplan = _dsp.bwd_recompute_plan(
                spec.candidate(),
                c,
                geom,
                dtype=problem.dtype,
                arch=arch,
                out_dtype=_out_token(problem.out_dtype),
            )
            helpers = stats_helpers(spec)
            if rplan is None or not helpers:
                return None, REASON_NO_STATISTICS_KERNEL
            stats_primary = helpers[-1]
            if spec.kernel_family == "ro":
                why = _stats_capacity_error(stats_primary, geom, max_resident)
                if why:
                    return None, why
            cursor.add("stats_mean", 4 * c, at=0)
            cursor.add("stats_inv_variance", 4 * c, at=4 * c)
            cursor.end = 4 * rplan.stats_floats
            scratch = 4 * rplan.scratch_floats
            stats_steps, stats_scratch = _phase(
                stats_primary,
                problem,
                geom,
                _stats_values(problem),
                sync=("sync_stats", "err_stats"),
            )
            scratch = max(scratch, stats_scratch)
        main_steps, main_scratch = _phase(
            spec, problem, geom, values, sync=("sync", "err")
        )
        scratch = max(scratch, main_scratch)
        if scratch:
            cursor.add("scratch", scratch, at=cursor.end)
        if spec.kernel_family == "ro":
            sync_bytes = _align(4 * (_ro.batchnorm2d_ro_sync_ints(c) + 64))
            for sync, err in ((("sync_stats", "err_stats"),) if stats_steps else ()) + (
                ("sync", "err"),
            ):
                cursor.add(sync, sync_bytes, at=_align(cursor.end))
                cursor.add(err, WORKSPACE_ALIGN, at=_align(cursor.end))
                memsets += [sync, err]
        steps = stats_steps + main_steps
        return (
            BatchnormAotPlan(
                tuple(steps),
                tuple(cursor.regions),
                tuple(memsets),
                stats_launches=len(stats_steps),
            ),
            "",
        )
    except (AssertionError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def batchnorm_aot_serves(
    spec: BatchnormAotSpec,
    problem: BatchnormAotProblem,
    *,
    max_resident=DEFAULT_RO_RESIDENT_CTAS,
) -> tuple[bool, str]:
    """Whether instance ``spec`` computes ``problem`` (a plan exists), assuming
    ``max_resident`` co-resident CTAs for a read-once kernel."""
    plan, why = batchnorm_aot_plan(spec, problem, max_resident=max_resident)
    return plan is not None, why


def batchnorm_aot_runtime_candidates(
    problem: BatchnormAotProblem,
    specs: Sequence[BatchnormAotSpec],
    *,
    max_resident=DEFAULT_RO_RESIDENT_CTAS,
) -> list[BatchnormAotSpec]:
    """The instances of ``specs`` their engine offers for ``problem``: every serving
    one, in the order of ``specs``. The catalog is small, so there is no filter beyond
    serving; the ranker chooses."""
    return [
        s
        for s in specs
        if batchnorm_aot_serves(s, problem, max_resident=max_resident)[0]
    ]


def batchnorm_aot_catalog(specs: Sequence[BatchnormAotSpec]) -> list[BatchnormAotSpec]:
    """The catalog instances of the kernels ``specs``: each kernel once per geometry rank it
    is offered at (:func:`geom_rank_count`), rank 0 first, in the order of ``specs``. Rank 0
    is the spec itself."""
    out = []
    for spec in specs:
        out.append(spec)
        out += [
            replace(spec, geom_rank=rank).with_instance_id()
            for rank in range(1, geom_rank_count(spec))
        ]
    return out


def batchnorm_aot_default_scores(
    problem: BatchnormAotProblem,
    catalog: Sequence[BatchnormAotSpec],
    *,
    max_resident=DEFAULT_RO_RESIDENT_CTAS,
    priority: int = 0,
) -> list[float | None]:
    """The engine's score of each instance of ``catalog`` (one pack: one dtype) on
    ``problem``, ``None`` when the instance does not serve it. Higher runs first.

    ``priority`` + the static order model (:mod:`dispatch.batchnorm_default_order`) +
    ``TIE_WEIGHT`` times the catalog order: one minus the place of the instance's label among
    the sorted labels of the pack's primaries over their count plus one."""
    labels = sorted(s.label for s in catalog if not s.helper)
    out: list[float | None] = []
    for spec in catalog:
        plan, _ = batchnorm_aot_plan(spec, problem, max_resident=max_resident)
        if plan is None:
            out.append(None)
            continue
        model = _order.load_model(spec.ARCH, spec.OP)
        features = _order.order_features(spec, problem, plan)
        place = bisect.bisect_left(labels, spec.label)
        order = 1.0 - place / (len(labels) + 1)
        out.append(
            float(priority)
            + _order.order_score(model, features)
            + _order.TIE_WEIGHT * order
        )
    return out


def batchnorm_aot_default_order(
    problem: BatchnormAotProblem,
    catalog: Sequence[BatchnormAotSpec],
    *,
    max_resident=DEFAULT_RO_RESIDENT_CTAS,
) -> list[BatchnormAotSpec]:
    """The instances of ``catalog`` that serve ``problem``, the one the engine runs by
    default first (:func:`batchnorm_aot_default_scores`; a tie keeps catalog order)."""
    scores = batchnorm_aot_default_scores(problem, catalog, max_resident=max_resident)
    served = [(sc, i) for i, sc in enumerate(scores) if sc is not None]
    served.sort(key=lambda p: (-p[0], p[1]))
    return [catalog[i] for _, i in served]


def _typed(engine_op: str):
    def plan(spec, problem, *, max_resident=None):
        if problem.op != engine_op:
            return None, f"problem op {problem.op} != engine operation {engine_op}"
        return batchnorm_aot_plan(spec, problem, max_resident=max_resident)

    def serves(spec, problem, *, max_resident=DEFAULT_RO_RESIDENT_CTAS):
        plan_, why = plan(spec, problem, max_resident=max_resident)
        return plan_ is not None, why

    return plan, serves


batchnorm_infer_aot_plan, batchnorm_infer_aot_serves = _typed("infer")
batchnorm_fwd_train_aot_plan, batchnorm_fwd_train_aot_serves = _typed("fwd_train")
batchnorm_bwd_aot_plan, batchnorm_bwd_aot_serves = _typed("bwd")


# ---------------------------------------------------------------------------
# The instance space
# ---------------------------------------------------------------------------

_DYN_ID = re.compile(
    r"batchnorm_(?P<bwd>bwd_)?(?P<rs>rs_)?dyn_b(?P<bs>\d+)_v(?P<v>\d+)"
    r"(?:_cpb(?P<cpb>\d+))?(?:_ng(?P<ng>\d+))?(?:_k(?P<k>\d+))?(?P<rg>_rg)?(?P<fr>_fr)?$"
)
_FLAT_ID = re.compile(
    r"batchnorm_flat_b(?P<bs>\d+)_v(?P<v>\d+)_u(?P<u>\d+)(?P<al>_al)?$"
)


def _geometry_variants():
    """Every kernel of rocKE's batchnorm family as ``(family, mode, roles, geometry)``:
    the dispatcher's one-block, flat, split, NHWC, multi-channel and read-once candidates
    (the same for every architecture: the dispatcher's candidate lists take none).
    """
    for cand in _dsp.dynamic_batchnorm_candidates():
        m = _DYN_ID.fullmatch(cand.spec_id)
        if m:
            geom = dict(
                block_size=int(m["bs"]),
                vec=int(m["v"]),
                channels_per_block=int(m["cpb"] or 1),
                n_groups=int(m["ng"] or 1),
                fast_reduce=int(bool(m["fr"])),
            )
            yield "dyn", ("infer", "train"), (ROLE_MAIN,), geom
            continue
        m = _FLAT_ID.fullmatch(cand.spec_id)
        if m:
            geom = dict(
                block_size=int(m["bs"]),
                vec=int(m["v"]),
                unroll=int(m["u"]),
                aligned=int(bool(m["al"])),
            )
            yield "flat", ("infer",), (ROLE_MAIN,), geom
    for cand in _dsp.dynamic_batchnorm_train_cached_candidates():
        m = _DYN_ID.fullmatch(cand.spec_id)
        geom = dict(
            block_size=int(m["bs"]),
            vec=int(m["v"]),
            channels_per_block=1,
            n_groups=1,
            fast_reduce=int(bool(m["fr"])),
            reg_chunks=int(m["k"]),
            ragged=int(bool(m["rg"])),
        )
        yield "dyn", ("train",), (ROLE_MAIN,), geom
    for cand in (c for cands in _single_bwd_candidate_sets() for c in cands):
        m = _DYN_ID.fullmatch(cand.spec_id)
        geom = dict(
            block_size=int(m["bs"]),
            vec=int(m["v"]),
            channels_per_block=int(m["cpb"] or 1),
            n_groups=int(m["ng"] or 1),
            fast_reduce=int(bool(m["fr"])),
        )
        if m["k"]:
            geom["reg_chunks"] = int(m["k"])
        if m["rg"]:
            geom["ragged"] = 1
        if m["rs"]:
            geom["recompute_stats"] = 1
        yield "bwd", ("bwd",), (ROLE_MAIN,), geom
    for cands in (
        _dsp.dynamic_batchnorm_split_candidates(),
        _dsp.dynamic_batchnorm_bwd_split_candidates(),
    ):
        for cand in cands:
            geom = dict(
                block_size=cand.block_size,
                vec=cand.vec,
                fast_reduce=int(cand.fast_reduce),
            )
            mode = "bwd" if cand.backward else "train"
            yield "split", (mode,), (ROLE_REDUCE, ROLE_APPLY), geom
    for mode in ("infer", "train", "bwd"):
        for cand in _dsp.dynamic_batchnorm_nhwc_candidates(mode):
            geom = dict(
                block_size=cand.block_size, tx=cand.tx, vec=cand.vec, unroll=cand.unroll
            )
            roles = {
                "infer": (ROLE_INFER,),
                "fused": (ROLE_FUSED,),
                "split": (ROLE_REDUCE, ROLE_APPLY),
            }[cand.variant]
            yield "nhwc", (mode,), roles, dict(geom, _f32_only=cand.f32_only)
    for mode in ("train", "bwd"):
        for cand in _dsp.dynamic_batchnorm_mcw_candidates(mode):
            geom = dict(
                waves=cand.waves,
                cpw=cand.cpw,
                npw=cand.npw,
                slots=cand.slots,
                vec=cand.vec,
            )
            yield "mcw", (mode,), (ROLE_MAIN,), geom
    for backward in (False, True):
        for dtype in ("f16", "f32"):
            for cand in _dsp.dynamic_batchnorm_ro_candidates(backward, dtype):
                geom = dict(
                    block_size=cand.block_size,
                    vec=cand.vec,
                    regs=cand.regs,
                    fast_reduce=int(cand.fast_reduce),
                )
                yield "ro", ("bwd" if backward else "train",), (ROLE_MAIN,), geom


def enumerate_specs(op: str, arch: str = "gfx950") -> list[BatchnormAotSpec]:
    """Every kernel engine ``op`` of ``arch`` can package: each (family, geometry, dtype,
    out_dtype) of rocKE's batchnorm family whose kind the engine launches
    (:data:`_PRIMARY_KINDS` and :data:`_HELPER_KINDS`) and that :func:`supports_batchnorm_aot`
    accepts, in a deterministic order, each once (plus the helpers of the primaries)."""
    kinds = {k: 0 for k in _PRIMARY_KINDS[op]}
    kinds.update({k: 1 for k in _HELPER_KINDS[op]})
    out: dict[str, BatchnormAotSpec] = {}
    for family, modes, roles, geom in _geometry_variants():
        if op == "bwd" and family == "dyn" and geom.get("reg_chunks"):
            continue  # a register-cached training kernel is no statistics twin
        f32_only = geom.pop("_f32_only", False)
        for mode in modes:
            for role in roles:
                kind = (family, mode, role)
                if kind not in kinds:
                    continue
                for dtype in _DTYPES:
                    if f32_only and dtype != "fp32":
                        continue
                    for out_dtype in _OUT_DTYPES:
                        spec = make_spec(
                            op,
                            arch,
                            dtype=dtype,
                            kernel_family=family,
                            mode=mode,
                            role=role,
                            helper=kinds[kind],
                            out_dtype=out_dtype,
                            **geom,
                        )
                        ok, _ = supports_batchnorm_aot(spec)
                        if ok:
                            out.setdefault(spec.instance_id, spec)
    # The statistics twin of a backward kernel is the training kernel of the same geometry,
    # whether or not the training engine's geometry table lists it.
    for spec in list(out.values()):
        if spec.helper:
            continue
        for helper in helper_specs(spec):
            if supports_batchnorm_aot(helper)[0]:
                out.setdefault(helper.instance_id, helper)
    return list(out.values())


# ---------------------------------------------------------------------------
# Registered lists
# ---------------------------------------------------------------------------


def spec_from_record(op: str, arch: str, record: dict) -> BatchnormAotSpec:
    """The spec of one registered record (``dispatch/batchnorm_instances``), checked
    against the label it names."""
    geometry = {
        k: v
        for k, v in record.items()
        if k
        not in (
            "label",
            "dtype",
            "kernel_family",
            "mode",
            "role",
            "out_dtype",
            "helper",
        )
    }
    spec = make_spec(
        op,
        arch,
        dtype=record["dtype"],
        kernel_family=record["kernel_family"],
        mode=record["mode"],
        role=record.get("role", ROLE_MAIN),
        helper=record.get("helper", 0),
        out_dtype=record.get("out_dtype", OUT_SAME),
        **geometry,
    )
    if spec.label != record["label"]:
        raise ValueError(
            f"record names {record['label']!r}, its fields build {spec.label!r}"
        )
    return spec


def spec_to_record(spec: BatchnormAotSpec) -> dict:
    """The registered-list record of ``spec`` (defaults filled; the list writer is sparse)."""
    record = {
        "label": spec.label,
        "dtype": spec.dtype,
        "kernel_family": spec.kernel_family,
        "mode": spec.mode,
        "role": spec.role,
        "out_dtype": spec.out_dtype,
        "helper": spec.helper,
    }
    for name in FAMILY_GEOMETRY[spec.kernel_family]:
        record[name] = getattr(spec, name)
    return record


@functools.lru_cache(maxsize=None)
def registered_batchnorm_aot_specs(op: str, arch: str = "gfx950") -> tuple:
    """The specs of the registered list of ``(arch, op)``, in the list's order (a set
    sorted by ``(dtype, label)``); every one supported."""
    specs = []
    for record in registered_instance_records(arch, op):
        spec = spec_from_record(op, arch, record)
        ok, why = supports_batchnorm_aot(spec)
        if not ok:
            raise ValueError(f"registered instance {record['label']}: {why}")
        specs.append(spec)
    return tuple(specs)
