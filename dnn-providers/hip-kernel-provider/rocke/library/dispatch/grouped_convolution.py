# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Grouped convolution dispatcher over a registered list of AOT instances.

WHAT IS REGISTERED
------------------
Exactly the instances in the per-arch, per-direction lists under
``grouped_convolution_instances/`` (``<arch>_<direction>.json``) -- currently
forward and backward-data (dgrad) convolutions on gfx950, gfx942 and gfx1250,
and backward-weight (wgrad) convolutions on gfx950 and gfx942. gfx1250 wgrad
has no list: it is not yet ported to the instance-list machinery, so it is an
explicit, declared gap rather than a silent regression -- a request for it is
rejected with a reason, not routed to a default.

wgrad binds dY to A and X to B (the opposite of fwd's X/W), and D is dW -- see
:mod:`kernels.common.conv_abi`. Its implicit-GEMM instances resolve their
split-K *launch* degree from the request's shape at dispatch time, the same
cost model
:func:`kernels.common.conv_implicit_gemm_wgrad.build_implicit_gemm_conv_wgrad`
calls on ``split_k=-1`` (see :func:`kernels.conv.kernel_label.strip_launch_suffix`'s
``@split_k=N`` launch-time convention) -- but the catalog's own baked
``split_k`` (1, or > 1 recorded as 2) is not a placeholder: it is whether the
binary was built with an atomic-accumulate epilogue at all
(``WgradConvSpec``'s ``_needs_atomic``), so an instance baked ``split_k == 1``
is held to degree 1 regardless of the resolved shape (:func:`_wgrad_split_k`).
A ``two_stage`` instance instead runs Stage 1 (itself, f32-atomic-adding into
a scratch workspace) then Stage 2 (``direct_wgrad_reduce``, folding the
workspace's replicas and casting into ``dW`` --
:mod:`kernels.common.conv_wgrad_workspace_reduce`,
:func:`kernels.conv.direct_aot_jobs.wgrad_reduce_identity`); the caller must
zero the workspace before every launch
(:attr:`ConvLaunchPlan.zero_workspaces`). Five of its seven direct families
instead store one partial dW slot per block and need a second kernel,
``direct_wgrad_fold``, to sum the partitions -- wired the same way the MFMA
dgrad's weight-transform helpers are
(:data:`kernels.conv.direct_variants.DIRECT_WGRAD_FOLDED`).

gfx942's wgrad list is the catalog of the packaged ``hipkernel:Gfx942ConvWgradAot``
engine, and its instances launch as that engine's adapter
(:mod:`builders.common.convolution_backward_filter_gfx942`) plans them, a test
pinning the two together: admission adds the bounds of the engine's 32-bit
launch (:func:`gfx942_wgrad_launch_reason`) and its long-reduction numerics rule
(:func:`gfx942_wgrad_refused_on_long_reduction`); the split-K degree comes from
:func:`resolve_wgrad_split_k`, under which gfx942's CK formula can resolve a
two-stage instance to degree 1, still launched through its scratch; Stage 2 is
``direct_wgrad_ws_reduce``
(:func:`kernels.conv.direct_aot_jobs.wgrad_ws_reduce_identity`); and a 16-bit
direct wgrad casts its fp32 dW into the request's dW with that same kernel, so
``dw`` is always in the request's dtype (:func:`_gfx942_direct_wgrad_plan`).

One forward candidate is not an instance: ``conv_winograd_fwd``, the
Winograd forward on gfx1250 (:mod:`dispatch.conv_winograd_plan`). It is
opt-in -- ``algorithm="auto"`` never picks it, so it displaces no default --
and a request reaches it by pinning ``algorithm="winograd"``; the sweep entry
points list every safe Winograd plan of an eligible request. Its kernels are
built per problem (no AOT binary), its eligibility and plan come from
:mod:`kernels.common.conv_winograd_select`, and its :class:`ConvLaunchPlan`
runs the transform, GEMM and output kernels in order over named workspaces.
Its AOT twin, ``conv_winograd_fwd_aot`` (``algorithm="winograd_aot"``, also
opt-in), runs the same 3x3 plans on the shape-generic transform binaries of
:mod:`kernels.common.conv_winograd_fwd_rt` (plan kind ``unfused2d_rt``):
every kernel of its plans is compiled once and named by its kernel name.

Every
record there spells the :class:`KernelIdentity` of one AOT kernel (format:
:class:`InstanceList`; edit with
``benchmarks/common/grouped_conv/instance_list.py``) and becomes one
:class:`KernelCandidate` of its direction's registry, whose ``name`` and
``spec_id`` are the identity's lossless name (:meth:`KernelIdentity.label`,
format in :mod:`kernels.conv.kernel_label`) and whose ``algorithm`` is
the kernel family (``implicit_gemm``, ``direct_nongrouped``,
``direct_depthwise_dgrad``, ...). So a request can pin one family
(``algorithm=``) or one instance (``spec_id=<name>``).

A dgrad request describes the same convolution as the forward one (its
``Hi``/``Wi`` are dX's extents, ``Ho``/``Wo`` dY's); the instance computes dX
from dY and the filter.

WHAT DISPATCH DECIDES
---------------------
*Whether* an instance can run a request -- and, when several can, which one.

* **Admission** is the AOT binary's own rule,
  :func:`kernels.conv.kernel_identity.identity_supports_problem` (the
  one the AOT cache applies before it offers a binary), plus, for the direct
  families, a re-validation of the instance's tuning knobs against the real
  shape (:func:`kernels.conv.direct_variants.direct_spec_for_problem`).
  The instances are shape-generic binaries built against a probe problem, so
  admission never builds a kernel. The LLVM flavor is part of an instance's
  name, and admission checks it against ``ConvGroupedRequest.llvm_flavor``
  (default: the (arch, direction)'s :data:`DEFAULT_LLVM_FLAVORS_BY_DIRECTION`
  entry if it has one, else the arch's :data:`DEFAULT_LLVM_FLAVORS` entry --
  the flavor its registered lists are built for): a request for another flavor admits none
  of them. Selection is
  a pure function of the request -- it never probes the process
  (``ROCKE_LLVM_FLAVOR``, COMGR) for a flavor.
* **Selection** among admitted instances, with no ``ranker``, is the first one
  in the direction's list order. dgrad's and wgrad's lists are sets
  (:func:`instance_list_is_set`): the first by a deterministic key (the
  instance's label, sorted; see ``_instance_sort_key``), its on-disk position
  carrying no meaning. fwd's list is a priority order: the first in the
  file's own hand-tuned order. That is a placeholder policy until measured
  rankings exist; the ``ranker`` hook of :func:`dispatch_conv_grouped` is
  where one plugs in.

Compiling the instances is not done here: their binaries come from the AOT
build (``benchmarks/common/grouped_conv/benchmark_grouped_conv.py
--compile-all``), keyed by the same identity. Every candidate can still build
its kernel IR (``DispatchResult.build()``): from the job ``--compile-all``
builds its identity from (:func:`kernels.conv.aot_jobs.job_for_identity`,
:func:`kernels.conv.direct_aot_jobs.direct_job_for_identity`), so it is
the IR of the cached binary. What dispatch hands a launcher is
a :class:`ConvLaunchPlan` (:func:`launch_plan_for`): the kernels to launch in
order -- each one's identity, launch geometry, kernarg signature and buffers
-- plus the scratch and host tables they need. Most instances are one kernel;
the MFMA direct dgrad first runs the weight transforms named in its spec's
``helpers``, a split-C direct forward instance runs the reduction named there
after it (into ``y`` from an fp32 workspace), and implicit-GEMM dgrad reads a
tilde sub-GEMM table the caller uploads and, where its records leave dX rows
or columns unwritten, has the caller zero dX first
(:attr:`ConvLaunchPlan.zero_outputs`). Implicit-GEMM instances run a
convolution whose width folds into its channels (a patch embedding) folded.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

from rocke.core.arch import ArchTarget
from kernels.conv.aot_jobs import (
    job_for_identity,
    kernel_for_job,
    spec_for_job,
    spec_launch_block_size,
)
from kernels.conv.direct_aot_jobs import (
    direct_job_for_identity,
    direct_kernel_for_job,
)
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.conv.direct_variants import (
    DIRECT_MFMA_DGRAD,
    DIRECT_WGRAD_FOLD,
    DIRECT_WGRAD_FOLDED,
    direct_dgrad_kernarg_direction,
    direct_dgrad_weight_transforms,
    direct_dgrad_workspaces,
    direct_spec_for_problem,
    direct_wgrad_fold_knobs,
    make_direct_spec,
)
from kernels.common.conv_implicit_gemm import ConvProblem
from kernels.common.conv_implicit_gemm_dgrad import fold_width
from kernels.common.conv_implicit_gemm_wgrad import wgrad_launch_grid
from kernels.common.conv_wgrad_abi import INT32_MAX, grid_reason, wgrad_abi_errors
from kernels.conv.kernel_identity import (
    KernelIdentity,
    dgrad_sub_gemms,
    identity_supports_problem,
)
from kernels.conv.kernel_label import field_baseline
from kernels.common.conv_winograd_select import (
    WinogradCostModel,
    select_winograd,
    winograd_ineligible_reason,
    winograd_plans,
)
from rocke.helpers.split_k import num_cus as arch_num_cus
from rocke.core.lower_llvm import LLVM_FLAVORS
from .conv_winograd_plan import (
    ConvWinogradSpec,
    winograd_flavor_reason,
    winograd_launch_plan,
    winograd_steps,
)
from rocke.dispatch.core import (
    Capability,
    CandidateRegistry,
    DispatchResult,
    KernelCandidate,
    KernelId,
    OperatorRequest,
    Ranker,
    make_dispatch_result,
    make_kernel_id,
    normalize_selector,
    selector_matches,
)

__all__ = [
    "CONV_DGRAD_EXECUTION_REGISTRY",
    "CONV_DGRAD_REGISTRY",
    "CONV_DIRECT_ABI_VERSION",
    "CONV_FWD_EXECUTION_REGISTRY",
    "CONV_FWD_REGISTRY",
    "CONV_WGRAD_EXECUTION_REGISTRY",
    "CONV_WGRAD_REGISTRY",
    "CONV_GROUPED_ABI_VERSION",
    "CONV_WINOGRAD_ABI_VERSION",
    "DEFAULT_LLVM_FLAVOR",
    "DEFAULT_LLVM_FLAVORS",
    "DEFAULT_LLVM_FLAVORS_BY_DIRECTION",
    "DIRECT_WGRAD_CAST_WS_REPLICAS",
    "default_llvm_flavor",
    "ConvGroupedRequest",
    "ConvInstanceSpec",
    "ConvLaunchPlan",
    "ConvLaunchStep",
    "ConvWinogradSpec",
    "InstanceList",
    "InstanceListError",
    "conv_grouped_candidates",
    "conv_grouped_sweep_space",
    "dispatch_conv_grouped",
    "direct_geometry",
    "dispatch_conv_grouped_all",
    "format_instance_list",
    "gfx942_wgrad_launch_reason",
    "gfx942_wgrad_refused_on_long_reduction",
    "implicit_wgrad_grid",
    "instance_list_is_set",
    "iter_dispatch_conv_grouped_all",
    "launch_plan_for",
    "load_instance_list",
    "registered_conv_grouped_combos",
    "registered_conv_grouped_instances",
    "resolve_wgrad_split_k",
    "wgrad_clears_dw",
]

# ---------------------------------------------------------------------------
# Family / ABI constants
# ---------------------------------------------------------------------------

# Registry family of each direction that has registered instances.
_FAMILIES = {"fwd": "conv_fwd", "dgrad": "conv_dgrad", "wgrad": "conv_wgrad"}

# Kernarg layouts: implicit GEMM takes the conv_args_signature ABI, every
# direct variant the conv_direct_args_signature one.
CONV_GROUPED_ABI_VERSION = "hipkg-conv-grouped/v1"
CONV_DIRECT_ABI_VERSION = "hipkg-conv-direct/v1"
# Winograd forward plans: per-kernel signatures, kernargs named per step.
CONV_WINOGRAD_ABI_VERSION = "hipkg-conv-winograd/v1"

# The registered instance lists, by (arch, direction). Relative to this file.
_INSTANCE_DIR = Path(__file__).resolve().with_name("grouped_convolution_instances")
_INSTANCE_LISTS: dict[tuple[str, str], str] = {
    ("gfx950", "fwd"): "gfx950_fwd.json",
    ("gfx950", "dgrad"): "gfx950_dgrad.json",
    # Every wgrad family, direct_wgrad_dw_cols included: the provider's KDPs
    # hold that one back until a ranker trained on a shape it serves codes it
    # (builders.common.convolution_backward_filter.PROVIDER_HELD_DIRECT_VARIANTS),
    # so on a shape only it serves this dispatcher answers and the provider
    # does not, by design (pinned in test_convolution_backward_filter_aot_packaging).
    ("gfx950", "wgrad"): "gfx950_wgrad.json",
    ("gfx1250", "dgrad"): "gfx1250_dgrad.json",
    ("gfx1250", "fwd"): "gfx1250_fwd.json",
    ("gfx942", "dgrad"): "gfx942_dgrad.json",
    ("gfx942", "fwd"): "gfx942_fwd.json",
    ("gfx942", "wgrad"): "gfx942_wgrad.json",
}

# The LLVM flavor a request is admitted against unless it names its own: per
# arch, the one its registered lists are built for, unless a direction's list is
# built for another (DEFAULT_LLVM_FLAVORS_BY_DIRECTION; both pinned by
# test_default_llvm_flavor_is_the_registered_one); DEFAULT_LLVM_FLAVOR for an
# arch with no list. Read through default_llvm_flavor.
DEFAULT_LLVM_FLAVOR = "llvm22"
DEFAULT_LLVM_FLAVORS: dict[str, str] = {
    "gfx950": "llvm22",
    "gfx1250": "llvm24",
    "gfx942": "llvm22",
}
# Per-(arch, direction) overrides of DEFAULT_LLVM_FLAVORS: gfx950 wgrad's v2
# catalog and gfx942's wgrad list (the packaged gfx942 wgrad engine's catalog,
# its ranker trained on it) were built at a newer flavor than their arch's
# fwd/dgrad lists, which still ship llvm22. Checked before DEFAULT_LLVM_FLAVORS,
# so every other (arch, direction) combination is unaffected.
DEFAULT_LLVM_FLAVORS_BY_DIRECTION: dict[tuple[str, str], str] = {
    ("gfx950", "wgrad"): "llvm24",
    ("gfx942", "wgrad"): "llvm24",
}


def default_llvm_flavor(arch: str, direction: str) -> str:
    """The LLVM flavor ``arch``'s ``direction`` list is built for: the one a
    request that names none is admitted against."""
    return DEFAULT_LLVM_FLAVORS_BY_DIRECTION.get(
        (arch, direction.lower()), DEFAULT_LLVM_FLAVORS.get(arch, DEFAULT_LLVM_FLAVOR)
    )


# The buffers bound to an instance's A, B and D operands, by direction. wgrad
# binds dY to A and X to B (conv_abi.conv_arg_names: "direction='wgrad' binds
# dY (NHWK) to A and X (NHWC) to B"), D is dW.
_OPERANDS = {
    "fwd": ("x", "w", "y"),
    "dgrad": ("dy", "w", "dx"),
    "wgrad": ("dy", "x", "dw"),
}

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvGroupedRequest(OperatorRequest):
    """Normalized grouped convolution request (NHWC activations, KYXC filter)."""

    N: int
    C: int
    K: int
    Hi: int
    Wi: int
    Y: int
    X: int
    arch: str
    G: int = 1
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    dilation_h: int = 1
    dilation_w: int = 1
    dtype: str = "fp16"
    layout: str = "NHWC"
    # "fwd", "dgrad" or "wgrad" (the directions with registered instances).
    direction: str = "fwd"
    # 3D depth fields -- all must be set together or all left as None (2D).
    Di: int | None = None
    Z: int | None = None
    stride_d: int | None = None
    pad_d: int | None = None
    dilation_d: int | None = None
    op: str = "conv_grouped"
    algorithm: str = "auto"
    spec_id: str = "auto"
    # LLVM flavor the caller lowers to; instances built for another flavor are
    # not admitted. Part of the request, never read from the process. None (the
    # default) stays None in the field and means the (arch, direction)'s
    # DEFAULT_LLVM_FLAVORS_BY_DIRECTION entry, else the arch's
    # DEFAULT_LLVM_FLAVORS entry, resolved where it is read
    # (resolved_llvm_flavor), so dataclasses.replace(req, arch=...) follows the
    # new arch's default.
    llvm_flavor: str | None = None
    # Whether a wgrad request admits the single-stage split-K implicit-GEMM
    # instances, which reduce through the packed 16-bit atomic (every catalog
    # dtype is fp16 or bf16). False refuses them and only them: two-stage
    # instances still split, through their fp32 workspace. The provider
    # engine states the same setting as its atomic_16bit_split_k knob (an
    # engine config pinning it to 0 drops the same instances); here it is part
    # of the request, never read from the process.
    allow_16bit_atomic_split_k: bool = True

    def __post_init__(self) -> None:
        # Checked here, not in the lru_cached _request_errors: the request
        # hashes and compares 0 == False and 1 == True, so a cached verdict for
        # the bool would be served to the int (or the reverse). Runs under
        # dataclasses.replace too, so a non-bool request cannot be built.
        if type(self.allow_16bit_atomic_split_k) is not bool:
            raise ValueError(
                "allow_16bit_atomic_split_k must be a bool, got "
                f"{self.allow_16bit_atomic_split_k!r}"
            )

    def resolved_llvm_flavor(self) -> str:
        """``llvm_flavor``, or the (arch, direction)'s default when the
        request names none (:data:`DEFAULT_LLVM_FLAVORS_BY_DIRECTION`, else
        the arch's own :data:`DEFAULT_LLVM_FLAVORS` entry)."""
        if self.llvm_flavor is not None:
            return self.llvm_flavor
        return default_llvm_flavor(self.arch, self.direction)

    def normalized(self) -> dict:
        d = asdict(self)
        d["llvm_flavor"] = self.resolved_llvm_flavor()
        # Stated only on a wgrad request that sets it to False (off its
        # default, True): only wgrad reads it (it narrows the candidate set
        # there, whichever instance is picked), so every other request keeps
        # the hash it had before the field existed, whatever it sets.
        if d["allow_16bit_atomic_split_k"] or d["direction"].lower() != "wgrad":
            del d["allow_16bit_atomic_split_k"]
        d["dtype"] = d["dtype"].lower()
        d["layout"] = d["layout"].upper()
        d["direction"] = d["direction"].lower()
        return d

    def dims(self) -> dict[str, int]:
        d = {
            name: int(getattr(self, name))
            for name in (
                "N",
                "C",
                "K",
                "Hi",
                "Wi",
                "Y",
                "X",
                "G",
                "stride_h",
                "stride_w",
                "pad_h",
                "pad_w",
                "dilation_h",
                "dilation_w",
            )
        }
        if self.Di is not None:
            for name in ("Di", "Z", "stride_d", "pad_d", "dilation_d"):
                v = getattr(self, name)
                if v is not None:
                    d[name] = int(v)
        p = _conv_problem(self)
        if p is not None:
            d.update(Ho=int(p.Ho), Wo=int(p.Wo))
            if p.is_3d:
                d["Do"] = int(p.Do)
        return d


# ---------------------------------------------------------------------------
# Request -> problem
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _conv_problem(req: ConvGroupedRequest) -> ConvProblem | None:
    """The implicit-GEMM view of ``req``, or ``None`` when it is not a shape.

    Memoised: every registered candidate asks for it on every request.
    """
    try:
        return ConvProblem(
            N=int(req.N),
            Hi=int(req.Hi),
            Wi=int(req.Wi),
            C=int(req.C),
            K=int(req.K),
            Y=int(req.Y),
            X=int(req.X),
            sH=int(req.stride_h),
            sW=int(req.stride_w),
            pH=int(req.pad_h),
            pW=int(req.pad_w),
            dH=int(req.dilation_h),
            dW=int(req.dilation_w),
            groups=int(req.G),
            Di=int(req.Di) if req.Di is not None else None,
            Z=int(req.Z) if req.Z is not None else None,
            sD=int(req.stride_d) if req.stride_d is not None else None,
            pD=int(req.pad_d) if req.pad_d is not None else None,
            dD=int(req.dilation_d) if req.dilation_d is not None else None,
        )
    except (ValueError, ZeroDivisionError):
        return None


@functools.lru_cache(maxsize=256)
def _gemm_problem(req: ConvGroupedRequest) -> ConvProblem | None:
    """The problem the implicit-GEMM instances run for ``req``.

    A convolution whose width folds into its channels
    (:func:`kernels.common.conv_implicit_gemm_dgrad.fold_width`: a patch
    embedding, say) runs folded -- the same bytes in all three tensors. A
    dgrad runs fewer and wider tilde sub-GEMMs; a forward pass reads the
    ``X * C`` contiguous input of a patch row as one channel run, so a
    3-channel stem loads vector-wide. Admission, grid and kernargs all read
    this problem, so an instance is admitted for the shape it actually runs.
    """
    p = _conv_problem(req)
    if p is None:
        return p
    return fold_width(p)


@functools.lru_cache(maxsize=256)
def _direct_problem(req: ConvGroupedRequest) -> tuple[DirectConvProblem | None, str]:
    """The direct-conv view of ``req``: ``(problem, "ok")`` or ``(None, why)``.

    Direct conv describes a 2-D convolution with one stride for both axes, so
    a request outside that has no direct view at all. A column padding of its
    own rides ``pad_w`` (as the direct benchmark builds it); only the
    variants of ``PER_AXIS_PAD_VARIANTS`` take one, the others refuse it in
    :func:`direct_spec_for_problem`.
    """
    if req.Di is not None:
        return None, "direct conv is 2-D only"
    if req.stride_h != req.stride_w:
        return None, (
            f"direct conv takes one stride (got {req.stride_h}x{req.stride_w})"
        )
    return (
        DirectConvProblem(
            N=int(req.N),
            H=int(req.Hi),
            W=int(req.Wi),
            groups=int(req.G),
            cpg=int(req.C) // int(req.G),
            kpg=int(req.K) // int(req.G),
            KH=int(req.Y),
            KW=int(req.X),
            PAD=int(req.pad_h),
            stride=int(req.stride_h),
            dtype=req.dtype.lower(),
            dil_h=int(req.dilation_h),
            dil_w=int(req.dilation_w),
            pad_w=-1 if req.pad_w == req.pad_h else int(req.pad_w),
        ),
        "ok",
    )


def _request_errors(req: OperatorRequest) -> tuple[str, ...]:
    """Why ``req`` is not a well-formed grouped convolution (empty if it is).

    Cached on the request *and* the type of each field: a frozen request
    hashes and compares ``Hi=28.0`` equal to ``Hi=28`` (and ``True`` to
    ``1``), so a verdict cached on the request alone would serve the strict
    wgrad type check's answer for one to the other."""
    field_types = (
        tuple(type(getattr(req, f.name)) for f in fields(req))
        if is_dataclass(req)
        else ()
    )
    return _request_errors_typed(req, field_types)


@functools.lru_cache(maxsize=256)
def _request_errors_typed(
    req: OperatorRequest, field_types: tuple[type, ...]
) -> tuple[str, ...]:
    """:func:`_request_errors`, keyed by ``field_types`` too."""
    del field_types  # part of the cache key only
    if not isinstance(req, ConvGroupedRequest):
        return (f"expected ConvGroupedRequest, got {type(req).__name__}",)
    errors: list[str] = []
    if req.op != "conv_grouped":
        errors.append(f"unsupported op {req.op!r}")
    if req.direction.lower() not in _FAMILIES:
        errors.append(
            f"no {req.direction!r} instances are registered "
            f"(directions: {', '.join(_FAMILIES)})"
        )
    if req.direction.lower() == "wgrad" and req.Di is None:
        # A 2-D wgrad is held to the packaged kernels' signed 32-bit ABI, the
        # adapter's own rules (kernels.common.conv_wgrad_abi): every extent an
        # int -- 2.0, "1" or True are refused here, never coerced by the
        # int() checks below into a shape the adapter would refuse. The cache
        # is keyed by field type (_request_errors), so a refused 28.0 and an
        # admitted 28 never share a verdict.
        abi = _wgrad_abi_errors(req)
        if abi:
            return tuple(errors + abi)
    for field_name in ("N", "C", "K", "Hi", "Wi", "Y", "X", "G"):
        if int(getattr(req, field_name)) <= 0:
            errors.append(f"{field_name} must be positive")
    for pad_name in ("pad_h", "pad_w"):
        if int(getattr(req, pad_name)) < 0:
            errors.append(f"{pad_name}={getattr(req, pad_name)} must be non-negative")
    if req.dtype.lower() not in ("fp16", "bf16"):
        errors.append(f"unsupported dtype {req.dtype!r}; fp16 or bf16 only")
    if req.layout.upper() != "NHWC":
        errors.append(f"unsupported layout {req.layout!r}; NHWC only")
    flavor = req.resolved_llvm_flavor()
    if flavor not in LLVM_FLAVORS:
        errors.append(
            f"unknown llvm_flavor {flavor!r}; one of {', '.join(LLVM_FLAVORS)}"
        )
    try:
        ArchTarget.from_gfx(req.arch)
    except KeyError as e:
        errors.append(str(e))
    fields_3d = {
        "Di": req.Di,
        "Z": req.Z,
        "stride_d": req.stride_d,
        "pad_d": req.pad_d,
        "dilation_d": req.dilation_d,
    }
    set_3d = {k for k, v in fields_3d.items() if v is not None}
    if set_3d and set_3d != set(fields_3d):
        missing = sorted(set(fields_3d) - set_3d)
        errors.append(f"3D fields must all be set or all be None; missing: {missing}")
    if errors:
        return tuple(errors)
    if req.C % req.G or req.K % req.G:
        return (f"C={req.C} and K={req.K} must both be divisible by G={req.G}",)
    p = _conv_problem(req)
    if p is None:
        return ("not a valid convolution shape",)
    if p.Ho <= 0 or p.Wo <= 0:
        errors.append(
            f"degenerate output spatial dims Ho={p.Ho} Wo={p.Wo} "
            "(filter larger than padded input)"
        )
    if p.is_3d and p.Do <= 0:
        errors.append(
            f"degenerate output depth Do={p.Do} (filter larger than padded input depth)"
        )
    return tuple(errors)


def _wgrad_abi_errors(req: ConvGroupedRequest) -> list[str]:
    """:func:`kernels.common.conv_wgrad_abi.wgrad_abi_errors` of a 2-D wgrad
    request: the one copy of the rules the gfx950 wgrad adapter's
    ``_problem_error`` applies and the provider's deriveGeometry mirrors."""
    return wgrad_abi_errors(
        N=req.N,
        Hi=req.Hi,
        Wi=req.Wi,
        C=req.C,
        K=req.K,
        Y=req.Y,
        X=req.X,
        sH=req.stride_h,
        sW=req.stride_w,
        pH=req.pad_h,
        pW=req.pad_w,
        dH=req.dilation_h,
        dW=req.dilation_w,
        groups=req.G,
    )


# ---------------------------------------------------------------------------
# Selected spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvInstanceSpec:
    """A registered instance, selected for a request.

    ``name`` is the instance's lossless kernel name and ``identity`` the AOT
    identity it decodes to -- the key its binary is built and cached under.
    ``block`` is the workgroup size the binary is launched with; it is a
    function of the instance's tuning alone, never of the shape. ``helpers``
    are the other binaries a run launches -- before it, the MFMA dgrad's
    weight transforms; after it, a split-C instance's reduction -- built and
    cached alongside it.
    """

    name: str
    identity: KernelIdentity
    block: tuple[int, int, int]
    helpers: tuple[KernelIdentity, ...] = ()

    @property
    def algorithm(self) -> str:
        return self.identity.algorithm

    @property
    def direction(self) -> str:
        """``fwd`` or ``dgrad``, for implicit GEMM and direct conv alike."""
        return self.identity.direction.removeprefix("direct_")

    @property
    def dtype(self) -> str:
        return self.identity.dtype_a

    @property
    def is_direct(self) -> bool:
        return self.identity.is_direct

    def kernel_name(self) -> str:
        return self.name


def _instance_knobs(identity: KernelIdentity) -> dict:
    return json.loads(identity.knobs) if identity.knobs else {}


@functools.lru_cache(maxsize=4096)
def _direct_launch_spec(
    identity: KernelIdentity, req: ConvGroupedRequest
) -> tuple[object | None, str]:
    """The direct kernel spec of ``identity`` on ``req``'s shape, or ``(None, why)``."""
    problem, why = _direct_problem(req)
    if problem is None:
        return None, why
    try:
        return direct_spec_for_problem(
            identity.algorithm,
            problem,
            _instance_knobs(identity),
            identity.arch,
            identity.wave_size,
        )
    except (ValueError, ZeroDivisionError) as e:
        # A spec constructor that refuses the shape outright is a refusal too,
        # not a reason to fail the whole dispatch.
        return None, str(e)


#: The direct wgrad knobs that change what the kernel writes into its output
#: (a 16-bit dW: dw16 / pk16; per-split fp32 slabs to fold: slab; a
#: channel-packed or one-split layout: gpack / one_split). gfx942's direct wgrad
#: plans (:func:`_gfx942_direct_wgrad_plan`) launch an fp32 dW or fp32 scratch
#: and a cast, which would misread such an output, so a gfx942 identity
#: spelling one is not offered (the packaged gfx942 adapter refuses the same
#: knobs by name).
_UNPLANNED_GFX942_DIRECT_WGRAD_KNOBS = ("dw16", "pk16", "slab", "gpack", "one_split")


def _admits(identity: KernelIdentity, req: ConvGroupedRequest) -> tuple[bool, str]:
    """Can the AOT binary of ``identity`` run ``req``? rocKE's offer
    (:func:`_offers`), and for a gfx942 wgrad instance also the bounds of its
    32-bit launch (:func:`gfx942_wgrad_launch_reason`)."""
    ok, why = _offers(identity, req)
    if ok and _is_gfx942_wgrad(identity):
        why = gfx942_wgrad_launch_reason(identity, req)
        if why:
            return False, why
        return True, "ok"
    return ok, why


def _offers(identity: KernelIdentity, req: ConvGroupedRequest) -> tuple[bool, str]:
    """Does rocKE offer the AOT binary of ``identity`` for ``req``?"""
    if _is_gfx942_wgrad(identity) and identity.is_direct and identity.knobs:
        knobs = json.loads(identity.knobs)
        spelled = [k for k in _UNPLANNED_GFX942_DIRECT_WGRAD_KNOBS if knobs.get(k)]
        if spelled:
            return False, (
                f"direct wgrad knob(s) {', '.join(spelled)} have no launch plan "
                "here (the plans launch an fp32 dW or an fp32 scratch and a cast)"
            )
    if not identity.is_direct:
        if identity.out_nchw:
            # An NCHW-output twin stores Y / dX channels-first; a request here
            # is NHWC (ConvGroupedRequest.layout).
            return False, "out_nchw kernels store NCHW; dispatch is NHWC only"
        if identity.direction == "wgrad":
            # WgradConvSpec runs the unfolded problem (see _gemm_problem's
            # docstring: every other problem, and wgrad, launches as it is),
            # so admission is checked against it, not the fwd/dgrad
            # width-folded view. A two_stage instance is admitted the same
            # way as any other -- Stage 2 (direct_wgrad_reduce) is wired into
            # _instance_helpers/launch_plan_for below, not a declared gap.
            from kernels.common.conv_split_k import wgrad_uses_packed_16bit_atomic

            if not req.allow_16bit_atomic_split_k and wgrad_uses_packed_16bit_atomic(
                identity
            ):
                return False, (
                    "the request refuses the packed 16-bit atomic split-K "
                    "(allow_16bit_atomic_split_k=False)"
                )
            ok, why = identity_supports_problem(
                identity, _conv_problem(req), req.resolved_llvm_flavor()
            )
            if not ok:
                return ok, why
            # The launch degree _grid/launch_plan_for resolve must exist too:
            # a two-stage instance refuses a shape it cannot split (one K
            # tile, no z budget) or whose workspace overflows the i32
            # ws_bytes kernarg, as the C++ engine and the AOT adapter do.
            try:
                _wgrad_split_k(identity, req)
            except ValueError as e:
                if _is_gfx942_wgrad(identity):
                    return False, f"two-stage wgrad: {e}"
                return False, str(e)
            # The packaged engine's candidate filter drops these on numerics
            # grounds: the binary runs, its dW can miss the 16-bit tolerance.
            if _is_gfx942_wgrad(identity) and gfx942_wgrad_refused_on_long_reduction(
                identity, _conv_problem(req)
            ):
                return False, (
                    "the gfx942 long-reduction numerics rule offers another "
                    "accumulator form at this N * Ho * Wo"
                )
            grid_why = grid_reason(
                _wgrad_implicit_grid(identity, req),
                math.prod(_instance_block(identity)),
                INT32_MAX,
            )
            if grid_why:
                return False, grid_why
            if identity.two_stage:
                # Stage 2's grid y is ceil((K / groups) / tile_m): a wide K
                # passes 65535 there although Stage 1 fits, and the adapter's
                # _reduce_step and the C++ reduceStep refuse it.
                reduce_why = _wgrad_reduce_grid_reason(identity, req)
                if reduce_why:
                    return False, f"wgrad reduce grid: {reduce_why}"
            return True, why
        return identity_supports_problem(
            identity, _gemm_problem(req), req.resolved_llvm_flavor()
        )
    if identity.algorithm == "direct_nongrouped" and req.G != 1:
        # The non-grouped family only exists for one group (the AOT run path,
        # direct_kernel_sweep.direct_plans, applies the same rule).
        return False, "direct_nongrouped serves groups == 1 only"
    problem, why = _direct_problem(req)
    if problem is None:
        return False, why
    ok, why = identity_supports_problem(identity, problem, req.resolved_llvm_flavor())
    if not ok:
        return False, why
    spec, why = _direct_launch_spec(identity, req)
    if spec is None:
        return False, why
    if identity.direction.removeprefix("direct_") == "wgrad":
        # The adapter's and the C++ directPlan's launch limits (65535 grid
        # y/z, 1024-thread blocks, 2^32 work-items in x): a long input can
        # push a direct wgrad's grid past them, which only fails at launch.
        grid, block = direct_geometry(spec)
        grid_why = grid_reason(grid, math.prod(block), INT32_MAX)
        if grid_why:
            return False, grid_why
        # A folded family's partial-slot scratch is addressed through the
        # i32 ws_bytes kernarg, as the adapter and the C++ directPlan refuse.
        if (
            identity.algorithm in DIRECT_WGRAD_FOLDED
            and spec.workspace_bytes() > INT32_MAX
        ):
            return (
                False,
                "the fold workspace exceeds the signed 32-bit ws_bytes kernarg",
            )
    return True, why


#: The arch whose wgrad instances are the packaged hipkernel:Gfx942ConvWgradAot
#: catalog, launched through 32-bit kernargs.
_GFX942_WGRAD_ARCH = "gfx942"


def _is_gfx942_wgrad(identity: KernelIdentity) -> bool:
    return identity.arch == _GFX942_WGRAD_ARCH and identity.direction in (
        "wgrad",
        "direct_wgrad",
    )


def gfx942_wgrad_launch_reason(
    identity: KernelIdentity, req: ConvGroupedRequest
) -> str:
    """Why the 32-bit launch of gfx942 wgrad instance ``identity`` cannot run
    ``req`` (which rocKE offers it), or ``""``.

    The bounds the packaged gfx942 wgrad engine holds the same instance to
    (``builders.common.convolution_backward_filter_gfx942.gfx942_conv_wgrad_aot_plan``;
    a test pins the two verdicts together): dY and X (16-bit, over the whole
    batch) and dW at the widest (fp32) element in signed 32-bit byte counts;
    every grid within HIP's limits; every by-value kernarg in i32; a direct
    pass's LDS within gfx942's; and a folded pass's partial slots plus the fp32
    dW its cast reads in one i32-addressed scratch.
    """
    from rocke.helpers.spec import align_up

    from kernels.common.conv_args import ConvArgs
    from kernels.common.launch_limits import (
        HIP_GRID_YZ_MAX,
        INT32_MAX,
        fits_i32,
        grid_reason,
    )

    p = _conv_problem(req)
    if p is None:
        return "not a convolution shape"
    if req.G > HIP_GRID_YZ_MAX:
        return f"groups must be at most {HIP_GRID_YZ_MAX} (grid z)"
    cpg = req.C // req.G
    dy_bytes = p.N * p.Ho * p.Wo * req.K * 2
    x_bytes = p.N * req.Hi * req.Wi * req.C * 2
    dw_bytes = req.K * req.Y * req.X * cpg * 2
    for label, size in (("dY", dy_bytes), ("X", x_bytes), ("dW", 2 * dw_bytes)):
        if size > INT32_MAX:
            return f"{label} byte count exceeds the signed 32-bit kernel ABI"
    tensors = (dy_bytes, x_bytes, dw_bytes)

    if not identity.is_direct:
        try:
            split_k = _wgrad_split_k(identity, req)
        except ValueError as e:
            return f"two-stage wgrad: {e}"
        threads = identity.warp_m * identity.warp_n * identity.wave_size
        why = grid_reason(implicit_wgrad_grid(identity, p, split_k), threads, INT32_MAX)
        if why:
            return f"wgrad tile grid: {why}"
        args = ConvArgs.from_problem(
            p,
            direction="wgrad",
            tile_m=identity.tile_m,
            tile_n=identity.tile_n,
            tile_k=identity.tile_k,
        )
        extra = {}
        if identity.needs_stage2:
            from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
                wgrad_workspace_nbytes,
            )
            from kernels.common.conv_wgrad_workspace_reduce import (
                WgradReduceSpec,
                wgrad_reduce_grid,
            )

            replicas = _ws_replicas(identity)
            extra = {"ws_ptr": 0, "ws_bytes": wgrad_workspace_nbytes(p, replicas)}
            reduce_spec = WgradReduceSpec(
                problem=p,
                dtype_d=identity.dtype_d,
                groups=p.groups,
                ws_replicas=replicas,
            )
            why = grid_reason(
                wgrad_reduce_grid(reduce_spec), reduce_spec.block_size, INT32_MAX
            )
            if why:
                return f"Stage 2: {why}"
        values = args.to_launch_values(0, 0, 0, *tensors, split_k=split_k, **extra)
        if not fits_i32(v for v in values.values() if isinstance(v, int)):
            return "a launch value leaves the signed 32-bit kernel ABI"
        return ""

    launch_spec, why = _direct_launch_spec(identity, req)
    if launch_spec is None:
        return why
    # rocKE's direct validators budget 160 KiB of LDS on every arch.
    capacity = ArchTarget.from_gfx(identity.arch).lds_capacity_bytes
    try:
        lds = launch_spec.lds_bytes()
    except (AttributeError, ValueError):
        return f"{type(launch_spec).__name__} reports no LDS size"
    if lds > capacity:
        return f"LDS of {lds} B exceeds {identity.arch}'s {capacity} B"
    grid, block = direct_geometry(launch_spec)
    why = grid_reason(grid, block[0], INT32_MAX)
    if why:
        return why
    direct, _ = _direct_problem(req)
    dw32_bytes = 2 * dw_bytes
    if _direct_wgrad_casts_dw(identity):
        from rocke.helpers.spec import ceil_div

        from kernels.common.conv_wgrad_workspace_reduce import wgrad_reduce_aot_spec

        cast = wgrad_reduce_aot_spec(identity.dtype_d, DIRECT_WGRAD_CAST_WS_REPLICAS)
        wg_n = direct.KH * direct.KW * direct.cpg
        cast_grid = (
            ceil_div(wg_n, cast.tile_n),
            ceil_div(direct.total_k, cast.tile_m),
            1,
        )
        why = grid_reason(cast_grid, cast.block_size, INT32_MAX)
        if why:
            return f"cast: {why}"
    if identity.algorithm in DIRECT_WGRAD_FOLDED:
        from kernels.common.conv_direct_dw_wgrad import DwWgradFoldSpec

        taps = direct_wgrad_fold_knobs(
            identity.algorithm, direct.KH, direct.KW, direct.cpg
        )["taps"]
        channels = (
            launch_spec.fold_channels()
            if hasattr(launch_spec, "fold_channels")
            else direct.groups
        )
        fold_grid, fold_block = DwWgradFoldSpec(taps=taps).launch_geometry(channels)
        why = grid_reason(fold_grid, fold_block[0], INT32_MAX)
        if why:
            return f"fold: {why}"
        workspace = launch_spec.workspace_bytes()
        scratch = workspace
        if _direct_wgrad_casts_dw(identity):
            # The adapter lays the cast's fp32 dW out past the partial slots.
            scratch = align_up(workspace, 256) + dw32_bytes
        if scratch > INT32_MAX:
            return "the workspace exceeds the signed 32-bit kernel ABI"
        tensors = (dy_bytes, x_bytes, workspace)
    else:
        tensors = (dy_bytes, x_bytes, dw32_bytes)
    values = ConvArgs.from_problem(direct, direction="wgrad").to_launch_values(
        0, 0, 0, *tensors
    )
    if not fits_i32(v for v in values.values() if isinstance(v, int)):
        return "a launch value leaves the signed 32-bit kernel ABI"
    return ""


def direct_geometry(spec) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """``(grid, block)`` of a built direct spec, mirroring the AOT run path's
    own dispatch (:func:`benchmarks.common.direct_kernel_sweep._conv_step`):
    a few spec classes carry ``grid()`` + ``threads_per_block`` as two
    separate members, most direct wgrad/fwd-WMMA specs carry one
    ``launch_geometry()`` that returns both at once, and everything else is
    matched by :func:`~kernels.common.conv_direct_grouped.direct_launch_geometry`'s
    isinstance table. One place to ask, so the dispatcher's grid/block can
    never disagree with what the AOT cache's run path would launch. Every
    wgrad direct spec class (``DirectWgradTiledSpec``, ``WgradGatherSpec``,
    ``DwWgradMfmaSpec``, ``GroupedWgradMfmaSpec``, ``DwWgradLdsSpec``,
    ``DwWgradColsSpec``) carries ``launch_geometry()``; only
    ``DirectWgradTiledSpec`` also exposes a plain ``threads_per_block``.
    """
    from kernels.common.conv_dgrad_patch_wmma import DgradPatchWmmaSpec
    from kernels.common.conv_dgrad_smallc_wmma import DgradSmallcWmmaSpec
    from kernels.common.conv_direct_dgrad_wmma import DirectDgradWmmaSpec
    from kernels.common.conv_direct_grouped import direct_launch_geometry
    from kernels.common.conv_direct_nongrouped import DirectNongroupedConvSpec

    if isinstance(
        spec,
        (
            DirectNongroupedConvSpec,
            DirectDgradWmmaSpec,
            DgradPatchWmmaSpec,
            DgradSmallcWmmaSpec,
        ),
    ):
        return spec.grid(), (spec.threads_per_block, 1, 1)
    if hasattr(spec, "launch_geometry"):
        return spec.launch_geometry()
    return direct_launch_geometry(spec)


def _instance_block(identity: KernelIdentity) -> tuple[int, int, int]:
    """Workgroup size of an instance, from its tuning alone."""
    if not identity.is_direct:
        if identity.pipeline != "wavelet":
            return (identity.warp_m * identity.warp_n * identity.wave_size, 1, 1)
        # Wavelet appends load waves to the workgroup; the spec knows how many.
        spec = spec_for_job(job_for_identity(identity), identity.dtype_a)
        return (spec_launch_block_size(spec), 1, 1)
    # The block a spec launches at reads only the knobs, so any shape the
    # spec accepts at construction answers it -- the probe's grid (computed
    # along the way by direct_geometry) is discarded.
    probe = DirectConvProblem(
        N=1,
        H=16,
        W=16,
        groups=1,
        cpg=max(1, identity.cpg),
        kpg=max(1, identity.kpg),
        KH=identity.filter_h,
        KW=identity.filter_w,
        PAD=identity.pad_h,
        pad_w=identity.pad_w,
        stride=identity.stride_h,
        dtype=identity.dtype_a,
        dil_h=identity.dilation_h,
        dil_w=identity.dilation_w,
    )
    spec = make_direct_spec(
        identity.algorithm, probe, _instance_knobs(identity), identity.wave_size
    )
    return direct_geometry(spec)[1]


def _split_c(identity: KernelIdentity) -> int:
    """The C-split degree of a forward direct instance (1: not split)."""
    if not identity.is_direct or identity.direction != "direct_fwd":
        return 1
    return int(_instance_knobs(identity).get("split_c", 1))


def _ws_replicas(identity: KernelIdentity) -> int:
    """Scratch slabs per group of a two-stage wgrad binary. Identities that
    predate the field were all built with the default count."""
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas

    return wgrad_ws_replicas(identity.ws_replicas)


#: The ``ws_replicas`` of the Stage 2 fold (``direct_wgrad_ws_reduce``) a gfx942
#: direct wgrad instance launches as the cast of its fp32 dW into the request's
#: 16-bit dW: one slab, so the fold is a single load and a convert. The gfx942
#: wgrad AOT adapter's cast is the same binary.
DIRECT_WGRAD_CAST_WS_REPLICAS = 1


def _direct_wgrad_casts_dw(identity: KernelIdentity) -> bool:
    """Whether a gfx942 direct wgrad instance's fp32 dW is cast into a 16-bit
    one: every direct wgrad pipeline accumulates fp32, the request's dW is in
    its activation dtype."""
    return identity.direction == "direct_wgrad" and identity.dtype_a != "fp32"


def _gfx942_wgrad_helpers(identity: KernelIdentity) -> tuple[KernelIdentity, ...]:
    """The helpers a gfx942 wgrad instance launches, as the packaged gfx942
    engine's adapter plans them: a two-stage implicit-GEMM instance's Stage 2
    (``direct_wgrad_ws_reduce``, baking only the dtype and the slab count); a
    direct instance's fold of its partial slots for a folded family, then the
    cast of its fp32 dW into a 16-bit one (the same Stage 2 kernel at
    :data:`DIRECT_WGRAD_CAST_WS_REPLICAS`)."""
    from kernels.conv.direct_aot_jobs import wgrad_ws_reduce_identity

    if not identity.is_direct:
        if not identity.needs_stage2:
            return ()
        reduce_id = wgrad_ws_reduce_identity(
            identity.arch,
            identity.wave_size,
            _ws_replicas(identity),
            identity.dtype_d,
        )
        return (dataclasses.replace(reduce_id, llvm_flavor=identity.llvm_flavor),)
    helpers = []
    if identity.algorithm in DIRECT_WGRAD_FOLDED:
        from kernels.conv.direct_aot_jobs import _caps_of, _helper_identity

        caps = _caps_of(identity)
        fold_knobs = direct_wgrad_fold_knobs(
            identity.algorithm, caps.KH, caps.KW, caps.cpg
        )
        helpers.append(
            _helper_identity(
                identity.arch,
                identity.wave_size,
                DIRECT_WGRAD_FOLD,
                caps,
                fold_knobs,
                identity.dtype_a,
            )
        )
    if _direct_wgrad_casts_dw(identity):
        helpers.append(
            wgrad_ws_reduce_identity(
                identity.arch,
                identity.wave_size,
                DIRECT_WGRAD_CAST_WS_REPLICAS,
                identity.dtype_a,
            )
        )
    return tuple(
        dataclasses.replace(h, llvm_flavor=identity.llvm_flavor) for h in helpers
    )


def _instance_helpers(identity: KernelIdentity) -> tuple[KernelIdentity, ...]:
    """The helper binaries an instance launches besides its own kernel.

    An MFMA dgrad instance launches its weight transforms first. They read the
    filter and channel counts alone, so the AOT cache keys them with padding
    and stride zeroed: every instance sharing a filter shares them. A split-C
    forward instance launches the reduction that folds its fp32 partial sums
    into the output after it; it bakes no shape, only the degree. A folded
    wgrad direct instance (:data:`kernels.conv.direct_variants.DIRECT_WGRAD_FOLDED`)
    launches ``direct_wgrad_fold`` after it, keyed by the ``taps`` its filter
    and channel count fold. A ``two_stage`` implicit-GEMM wgrad instance
    launches ``direct_wgrad_reduce`` after it, keyed by its replica count and
    dtype (:func:`~kernels.conv.direct_aot_jobs.wgrad_reduce_identity`) --
    the Stage 2 fold does not depend on the problem shape at all (its kernel
    reads ``wg_M``/``wg_N``/``groups`` as kernargs), only on how many
    replicas Stage 1 wrote and what dtype it folds into. A gfx942 wgrad
    instance launches the helpers its packaged engine does
    (:func:`_gfx942_wgrad_helpers`).
    """
    if _is_gfx942_wgrad(identity):
        return _gfx942_wgrad_helpers(identity)
    split_c = _split_c(identity)
    if split_c > 1:
        from kernels.conv.direct_aot_jobs import _split_reduce_identity

        return (
            _split_reduce_identity(
                identity.arch,
                identity.wave_size,
                split_c,
                identity.dtype_a,
                llvm_flavor=identity.llvm_flavor,
            ),
        )
    if not identity.is_direct and identity.direction == "wgrad" and identity.two_stage:
        from kernels.conv.direct_aot_jobs import wgrad_launched_reduce_identity

        return (wgrad_launched_reduce_identity(identity),)
    if identity.algorithm in DIRECT_WGRAD_FOLDED:
        from kernels.conv.direct_aot_jobs import _caps_of, _helper_identity

        caps = _caps_of(identity)
        fold_knobs = direct_wgrad_fold_knobs(
            identity.algorithm, caps.KH, caps.KW, caps.cpg
        )
        return (
            _helper_identity(
                identity.arch,
                identity.wave_size,
                DIRECT_WGRAD_FOLD,
                caps,
                fold_knobs,
                identity.dtype_a,
                llvm_flavor=identity.llvm_flavor,
            ),
        )
    if identity.algorithm not in DIRECT_MFMA_DGRAD:
        return ()
    return tuple(
        dataclasses.replace(
            identity,
            algorithm=helper,
            direction="direct_dgrad_helper",
            pad_h=0,
            pad_w=0,
            stride_h=0,
            stride_w=0,
            knobs=json.dumps(helper_knobs, sort_keys=True),
        )
        for helper, helper_knobs, _, _ in direct_dgrad_weight_transforms(
            _instance_knobs(identity), identity.algorithm
        )
    )


# ---------------------------------------------------------------------------
# Launch contract
# ---------------------------------------------------------------------------


def _signature(spec: ConvInstanceSpec) -> tuple[dict, ...]:
    from kernels.common.conv_abi import (
        conv_args_signature,
        conv_direct_args_signature,
    )

    if not spec.is_direct:
        return tuple(
            conv_args_signature(
                spec.dtype,
                direction=spec.direction,
                is_3d=spec.identity.is_3d,
                two_stage=spec.identity.two_stage,
            )
        )
    # The MFMA dgrad's own kernel, and the FPROP_SINGLE dgrad variants
    # (direct_grouped_dgrad_4c / _fused, built by dc.build_direct_conv[_4c] --
    # the forward builder, reused for dgrad over the transposed problem), are
    # both a forward pass. Gated on the MFMA set explicitly (not on
    # ``spec.helpers`` being non-empty): a split-C forward instance and a
    # folded wgrad instance (direct_wgrad_dw, _gather, ...) both carry helpers
    # too, but their own kernel keeps its own direction's ABI -- the helper
    # runs after it, not instead of it. See direct_dgrad_kernarg_direction for
    # the FPROP_SINGLE half of this check, shared with launch_plan_for, the
    # AOT adapter and the benchmark sweep.
    direction = (
        "fwd"
        if spec.identity.algorithm in DIRECT_MFMA_DGRAD
        or direct_dgrad_kernarg_direction(spec.identity.algorithm) == "fwd"
        else spec.direction
    )
    return tuple(conv_direct_args_signature(spec.dtype, direction=direction))


@functools.lru_cache(maxsize=4096)
def _sub_gemms(identity: KernelIdentity, req: ConvGroupedRequest) -> tuple:
    return tuple(dgrad_sub_gemms(identity, _gemm_problem(req)))


#: Each Stage 1 slice of a gfx942 two-stage wgrad instance sums its share of the reduction
#: (N * Ho * Wo) in fp32 before adding it into the workspace. On a long reduction a dW
#: element near zero is the difference of running sums far larger than itself, and a long
#: slice rounds them past the 16-bit tolerance of a float64 reference. Measured on gfx942:
#: slices of at most this many reduction rows leave a passing candidate on every validated
#: problem (not every kernel passes; the packaged engine refuses the rest per problem) ...
GFX942_TWO_STAGE_NUMERICS_CHAIN = 2048
#: ... up to this many slices (more slices add their own rounding in the workspace).
GFX942_TWO_STAGE_NUMERICS_MAX_SPLIT_K = 1024


def gfx942_two_stage_numerics_floor(problem: ConvProblem) -> int:
    """The smallest gfx942 two-stage wgrad degree whose slices sum at most
    :data:`GFX942_TWO_STAGE_NUMERICS_CHAIN` rows of ``problem``'s reduction,
    capped at :data:`GFX942_TWO_STAGE_NUMERICS_MAX_SPLIT_K`. The C++ geometry
    (``Gfx942ConvWgradGeometry.hpp``'s ``twoStageNumericsFloor``) restates both
    constants and reads ``N * Ho * Wo``: the gfx942 wgrad engine serves 2-D problems
    only, whose ``Do`` is ``None`` here."""
    reduction = problem.N * (problem.Do or 1) * problem.Ho * problem.Wo
    chain = GFX942_TWO_STAGE_NUMERICS_CHAIN
    return min(GFX942_TWO_STAGE_NUMERICS_MAX_SPLIT_K, max(1, -(-reduction // chain)))


#: The long-reduction numerics rule of the gfx942 wgrad engine
#: (``wgrad::refusedOnLongReduction`` of its native pack). On a long reduction
#: (N * Ho * Wo) a dW element near zero can land outside the strict 16-bit tolerance of a
#: float64 reference, and the (problem, kernel) pairs that do change with the input data,
#: so beyond these lengths the engine does not offer the kernels that sum the reduction in
#: one f32 chain (single-stage instances; every measured failure starts at 73728 terms)
#: nor, from :data:`GFX942_ACC_F64_REDUCTION` on, any two-stage instance whose slices sum
#: in f32 (measured failures on every such kernel of the 4718592-term reductions, and
#: kernels within a few percent of the tolerance on 4194304 and 7372800). From that length
#: on only the f64-accumulator instances (``acc_f64``) serve, and, slower, they are
#: offered nowhere else.
#:
#: Only the implicit-GEMM half of the engine's rule is mirrored. Its other half
#: (``wgrad::nativeRefusedOnLongReduction``) covers the native NCHW dense kernels, which
#: this dispatcher neither registers nor offers (``ConvGroupedRequest`` is NHWC only), so
#: it has no Python counterpart.
GFX942_SINGLE_STAGE_NUMERICS_REDUCTION = 49152
GFX942_ACC_F64_REDUCTION = 2097152


def gfx942_wgrad_refused_on_long_reduction(
    identity: KernelIdentity, problem: ConvProblem
) -> bool:
    """Whether the gfx942 wgrad engine refuses the implicit-GEMM ``identity`` on
    ``problem``'s reduction (see :data:`GFX942_SINGLE_STAGE_NUMERICS_REDUCTION`): an
    f64-accumulator instance below :data:`GFX942_ACC_F64_REDUCTION`, a single-stage one
    from the single-stage limit, and a two-stage one with f32 slice sums from the f64
    limit.
    """
    reduction = problem.N * (problem.Do or 1) * problem.Ho * problem.Wo
    if identity.acc_f64:
        return reduction < GFX942_ACC_F64_REDUCTION
    if not identity.two_stage:
        return reduction >= GFX942_SINGLE_STAGE_NUMERICS_REDUCTION
    return reduction >= GFX942_ACC_F64_REDUCTION


def resolve_wgrad_split_k(identity: KernelIdentity, problem: ConvProblem) -> int:
    """The split-K degree a gfx942 implicit-GEMM wgrad instance runs
    ``problem`` at: the rule the packaged gfx942 wgrad engine
    (:mod:`builders.common.convolution_backward_filter_gfx942` and its native
    pack) launches it by.

    Resolved from the real problem shape by the same cost model
    :func:`~kernels.common.conv_implicit_gemm_wgrad.build_implicit_gemm_conv_wgrad`
    calls on ``split_k=-1``. ``identity.split_k`` is *not* an un-resolved
    placeholder the dispatcher is free to override: a binary baked
    ``split_k == 1`` has no atomic-accumulate epilogue compiled in at all
    (``WgradConvSpec.__post_init__``'s ``_needs_atomic`` gate) -- only
    ``split_k > 1`` (recorded canonically as ``2``; the real degree is a
    launch-time kernarg) built the atomic epilogue in. Handing such a binary
    a dynamically resolved ``split_k > 1`` makes each grid-z block overwrite
    ``dW`` instead of accumulating into it -- silently wrong, not a crash.

    Unlike :func:`kernels.common.conv_split_k.resolve_wgrad_identity_split_k`
    (every other arch's rule), a two-stage instance may resolve to degree 1
    (gfx942's CK formula does on some shapes), which still launches through
    its scratch, and on a long reduction it runs at least at
    :func:`gfx942_two_stage_numerics_floor`. Raises ``ValueError`` for a
    two-stage instance on a problem it cannot launch (it has no unsplit form to
    fall back to), or whose numerics floor exceeds the grid's z budget (slices
    within the budget would be longer than the floor's chain).
    """
    if identity.split_k == 1:
        return 1
    from kernels.common.conv_split_k import resolve_conv_split_k

    resolved = resolve_conv_split_k(
        "wgrad",
        problem,
        arch=identity.arch,
        dtype=identity.dtype_d,
        tile_m=identity.tile_m,
        tile_n=identity.tile_n,
        tile_k=identity.tile_k,
        block_size=identity.warp_m * identity.warp_n * identity.wave_size,
        group_merge=identity.group_merge,
        ws_replicas=identity.ws_replicas,
        reduction="workspace" if identity.two_stage else "atomic",
        epilogue=None if identity.two_stage else identity.epilogue,
        allow_unsplit=not identity.two_stage,
    )
    if not identity.two_stage or identity.acc_f64:
        # An f64-accumulator instance rounds each slice's sum to f32 once, so the
        # length of a slice does not bound its error: no numerics floor.
        return resolved.split_k
    # A long reduction runs at least at the numerics floor, within the grid's z budget.
    from kernels.common.conv_split_k import MAX_GRID_DIM_Z

    grid_groups = max(1, problem.groups // max(1, identity.group_merge))
    floor = gfx942_two_stage_numerics_floor(problem)
    z_cap = MAX_GRID_DIM_Z // grid_groups
    if floor > z_cap:
        # Clamping the floor to the z budget would run slices longer than the chain the
        # floor exists to bound: refuse the instance instead.
        raise ValueError(
            f"the two-stage numerics floor ({floor} slices) exceeds the grid's z budget "
            f"({z_cap} slices for {grid_groups} groups)"
        )
    return max(1, min(max(resolved.split_k, floor), z_cap))


@functools.lru_cache(maxsize=4096)
def _wgrad_split_k(identity: KernelIdentity, req: ConvGroupedRequest) -> int:
    """The split-K degree an implicit-GEMM wgrad instance runs ``req`` at.

    A gfx942 instance: :func:`resolve_wgrad_split_k`, its packaged engine's
    rule. Every other: :func:`kernels.common.conv_split_k.resolve_wgrad_identity_split_k`
    -- the one function every AOT-cache reader resolves a cached wgrad
    instance's launch degree through, so this dispatcher and the benchmark's
    own cache-side launch path (``benchmarks.common.benchmark_implicit_gemm_conv._extras_and_grid``)
    never disagree.
    """
    if _is_gfx942_wgrad(identity):
        return resolve_wgrad_split_k(identity, _conv_problem(req))
    from kernels.common.conv_split_k import resolve_wgrad_identity_split_k

    return resolve_wgrad_identity_split_k(identity, _conv_problem(req))


def implicit_wgrad_grid(
    identity: KernelIdentity, problem: ConvProblem, split_k: int
) -> tuple[int, int, int]:
    """The grid an implicit-GEMM wgrad instance launches on ``problem`` at the
    split-K degree ``split_k``.

    WgradConvSpec runs its own (unfolded) problem -- no width-folding
    patch-embedding trick, unlike fwd/dgrad (see _gemm_problem). Mirrors
    benchmarks.common.benchmark_implicit_gemm_conv._grid_for("wgrad"):
    ConvArgs.grid()'s own z (groups * split_k) does not know about
    group_merge, so the z axis is recomputed here instead (a merged kernel
    runs one workgroup per Gm groups, sharing z with the split-K slice);
    gx/gy are unaffected by it.
    """
    from kernels.common.conv_args import ConvArgs

    gx, gy, _ = ConvArgs.from_problem(
        problem,
        direction="wgrad",
        tile_m=identity.tile_m,
        tile_n=identity.tile_n,
        tile_k=identity.tile_k,
    ).grid()
    grid_groups = max(1, problem.groups) // max(1, identity.group_merge)
    return (gx, gy, grid_groups * split_k)


def wgrad_clears_dw(identity: KernelIdentity) -> bool:
    """Whether a one-stage implicit-GEMM wgrad instance needs dW cleared
    before every launch.

    A binary baked ``split_k > 1`` has the packed-atomic epilogue compiled in,
    which adds into dW at every launch degree -- including a resolved degree
    of 1 -- so dW is cleared whenever the binary is atomic, not only when the
    resolved degree splits (as the AOT sweep times it:
    benchmark_implicit_gemm_conv._cached_bind). A binary baked ``split_k == 1``
    stores dW whole."""
    return identity.split_k > 1


def _wgrad_implicit_grid(
    ident: KernelIdentity, req: ConvGroupedRequest
) -> tuple[int, int, int]:
    """The grid of an implicit-GEMM wgrad instance on ``req``."""
    from kernels.common.conv_args import ConvArgs

    gx, gy, _ = ConvArgs.from_problem(
        _conv_problem(req),
        direction="wgrad",
        tile_m=ident.tile_m,
        tile_n=ident.tile_n,
        tile_k=ident.tile_k,
    ).grid()
    split_k = _wgrad_split_k(ident, req)
    return wgrad_launch_grid(gx, gy, req.G, ident.group_merge, split_k)


def _wgrad_reduce_spec(ident: KernelIdentity, req: ConvGroupedRequest):
    """The Stage 2 (``direct_wgrad_reduce``) spec of a two-stage wgrad
    instance on ``req``: the one ``_admits`` checks and ``launch_plan_for``
    launches."""
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas
    from kernels.common.conv_wgrad_workspace_reduce import WgradReduceSpec

    p = _conv_problem(req)
    return WgradReduceSpec(
        problem=p,
        dtype_d=ident.dtype_d,
        groups=p.groups,
        ws_replicas=wgrad_ws_replicas(ident.ws_replicas),
    )


def _wgrad_reduce_grid_reason(ident: KernelIdentity, req: ConvGroupedRequest) -> str:
    """Why Stage 2 of two-stage ``ident`` cannot launch on ``req``, or ``""``
    (:func:`~kernels.common.conv_wgrad_workspace_reduce.wgrad_reduce_grid_reason`,
    the check the gfx950 adapter's ``_reduce_step`` makes)."""
    from kernels.common.conv_wgrad_workspace_reduce import wgrad_reduce_grid_reason

    return wgrad_reduce_grid_reason(_wgrad_reduce_spec(ident, req))


def _grid(spec: ConvInstanceSpec, req: OperatorRequest) -> tuple[int, int, int]:
    assert isinstance(req, ConvGroupedRequest)
    if spec.is_direct:
        launch_spec, why = _direct_launch_spec(spec.identity, req)
        if launch_spec is None:
            raise ValueError(f"{spec.name} cannot run this request: {why}")
        return direct_geometry(launch_spec)[0]
    ident = spec.identity
    from kernels.common.conv_args import ConvArgs

    if spec.direction == "dgrad":
        # One workgroup per tile of every tilde sub-GEMM (the kernel finds its
        # sub-GEMM by binary search over the table); the group rides y.
        tiles = sum(
            -(-sg.gemm_m // ident.tile_m) * -(-sg.gemm_n // ident.tile_n)
            for sg in _sub_gemms(ident, req)
        )
        return (tiles, max(1, req.G), max(1, ident.split_k))
    if spec.direction == "wgrad":
        # WgradConvSpec runs its own (unfolded) problem -- no width-folding
        # patch-embedding trick, unlike fwd/dgrad (see _gemm_problem).
        # ConvArgs.grid()'s own z (groups * split_k) does not know about
        # group_merge, so the z axis is recomputed here instead (a merged
        # kernel runs one workgroup per Gm groups, sharing z with the
        # split-K slice); gx/gy are unaffected by it.
        return _wgrad_implicit_grid(ident, req)
    gx, gy, gz = ConvArgs.from_problem(
        _gemm_problem(req), tile_m=ident.tile_m, tile_n=ident.tile_n
    ).grid()
    # A group-merged instance's one workgroup covers group_merge conv groups
    # (_group_merge_fits in kernel_identity.py), so there are group_merge times
    # fewer z-slices than the unmerged grid() above computes; admission already
    # requires group_merge to divide the group count.
    return (gx, gy, gz // max(1, ident.group_merge))


def _block(spec: ConvInstanceSpec) -> tuple[int, int, int]:
    return spec.block


@dataclass(frozen=True)
class ConvLaunchStep:
    """One kernel launch of a :class:`ConvLaunchPlan`.

    ``identity`` is the binary to launch (its AOT cache key). ``buffers``
    names the buffers bound to its A, B and D kernarg slots; the weight
    transforms take no B and no extents (``args`` is ``None``), a convolution
    kernel takes its extents from ``args``. ``scalars`` are the trailing
    ``(name, value)`` kernargs of a weight transform: the runtime-channel
    (``_rtc``) ones take the per-group channel counts.

    A kernel built per problem (the Winograd forward) has no AOT identity:
    ``identity`` is ``None``, ``kernel`` holds its ``name`` and
    ``build(arch) -> KernelDef``, and ``kernargs`` spells every kernarg of
    ``signature`` in order: ``("buf", buffer, byte_offset)``,
    ``("bytes", buffer)`` (its size) or ``("i32", value)``.
    """

    identity: KernelIdentity | None
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    signature: tuple[dict, ...]
    buffers: tuple[str, str | None, str]
    args: object = None
    scalars: tuple[tuple[str, int], ...] = ()
    kernel: object = None
    kernargs: tuple = ()
    #: A two-stage wgrad Stage 1 step's f32 scratch workspace: ``ws_ptr``/
    #: ``ws_bytes`` bind to it, selecting the two-stage ABI
    #: (``ConvArgs.to_launch_values``'s ``ws_ptr``/``ws_bytes`` kwargs). The
    #: step's own ``D`` buffer (``dw``) is still bound (the ABI always
    #: declares it) but is not written -- Stage 1 atomic-adds into the
    #: workspace instead. ``None`` everywhere else.
    ws_buffer: str | None = None


@dataclass(frozen=True)
class ConvLaunchPlan:
    """Everything a launcher needs to run one instance on one request.

    The steps run in order on one stream; the last is the instance's own
    kernel, except for a split-C forward instance, whose fp32 partial sums the
    reduction after it folds into ``y``, or a folded/two-stage wgrad
    instance, whose fold/reduce step runs after it. Buffers are named: the
    operands ``x``/``w``/``y`` (fwd), ``dy``/``w``/``dx`` (dgrad) or
    ``dy``/``x``/``dw`` (wgrad), the caller-allocated scratch in
    ``workspaces`` (name -> bytes, no initial contents; ``zero_workspaces``
    names which of them must be zeroed before this plan's first launch -- a
    two-stage wgrad Stage 1 accumulates into its workspace, so it must start
    at zero, unlike a folded direct wgrad's partial-slot scratch, which its
    own fold step overwrites whole), and for implicit-GEMM dgrad
    ``sub_gemms``, a device copy of the i32 table ``sub_gemm_table``
    (``num_sub_gemms`` records).
    """

    steps: tuple[ConvLaunchStep, ...]
    workspaces: Mapping[str, int] = field(default_factory=dict)
    sub_gemm_table: tuple[int, ...] = ()
    num_sub_gemms: int = 0
    zero_workspaces: tuple[str, ...] = ()
    #: The output buffers a plan does not write whole, which the caller must
    #: zero before its first launch, like ``zero_workspaces``. One it
    #: accumulates into: ``dw`` of an implicit-GEMM wgrad instance built with
    #: the atomic split-K epilogue (catalog ``split_k > 1``) or launched at a
    #: degree above 1, and of an unfolded direct wgrad kernel that adds fp32
    #: into it. One it stores only part of: ``dx`` of an implicit-GEMM dgrad
    #: instance on a problem whose sub-GEMM records leave dX rows or columns
    #: out (:func:`kernels.common.conv_implicit_gemm_dgrad.dgrad_dx_fully_written`:
    #: a stride past the filter, a patch embedding with gaps or an edge),
    #: where the gradient is zero. Every other plan writes its outputs whole.
    zero_outputs: tuple[str, ...] = ()
    #: The resolved split-K degree of an implicit-GEMM wgrad plan (a runtime
    #: value, never baked into an instance's binary identity, so it rides on
    #: the plan rather than the spec -- see :func:`_wgrad_split_k`). 1
    #: everywhere else -- the default ``to_launch_values`` already assumes,
    #: so it is only threaded through when it would change anything.
    split_k: int = 1
    #: The element dtype of each output buffer a wgrad plan writes, where the
    #: plans of one direction disagree: ``dw`` is the native dtype for an
    #: implicit-GEMM instance (its epilogue or Stage 2 casts) but fp32 for a
    #: folded direct instance (this dispatcher's fold writes fp32) and for an
    #: unfolded one that adds into dW (direct_wgrad_tiled at dw16=0 included),
    #: and a dw16 direct_wgrad_tiled kernel writes ``dw16`` at the native
    #: dtype. A
    #: launcher sizes each buffer from here, never from the request's dtype.
    buffer_dtypes: Mapping[str, str] = field(default_factory=dict)

    def values(
        self, step: ConvLaunchStep, ptrs: Mapping[str, int], sizes: Mapping[str, int]
    ) -> dict:
        """The full kernarg ``values`` of ``step``, its buffers at ``ptrs``."""
        if step.kernargs:
            out = {}
            for arg, spelled in zip(step.signature, step.kernargs):
                kind = spelled[0]
                if kind == "buf":
                    out[arg["name"]] = ptrs[spelled[1]] + int(spelled[2])
                elif kind == "bytes":
                    out[arg["name"]] = sizes[spelled[1]]
                elif kind == "i32":
                    out[arg["name"]] = int(spelled[1])
                else:
                    raise ValueError(f"unknown kernarg kind {kind!r}")
            return out
        a, b, d = step.buffers
        if step.args is None:
            return {
                "A": ptrs[a],
                "D": ptrs[d],
                "A_bytes": sizes[a],
                "D_bytes": sizes[d],
                **dict(step.scalars),
            }
        extras = {}
        if self.num_sub_gemms:
            extras = {
                "sub_gemm_buf": ptrs["sub_gemms"],
                "num_sub_gemms": self.num_sub_gemms,
            }
        if step.ws_buffer is not None:
            extras["ws_ptr"] = ptrs[step.ws_buffer]
            extras["ws_bytes"] = sizes[step.ws_buffer]
        if self.split_k != 1:
            extras["split_k"] = self.split_k
        return step.args.to_launch_values(
            ptrs[a], ptrs[b], ptrs[d], sizes[a], sizes[b], sizes[d], **extras
        )


def launch_plan_for(req: ConvGroupedRequest, spec: ConvInstanceSpec) -> ConvLaunchPlan:
    """How to run the admitted instance ``spec`` on ``req``.

    A = dY / activation (NHWK / NHWC), B = filter (KYXC, per-group channels),
    D = dX / output. Implicit GEMM takes its tile counts as kernargs (the
    chiplet-swizzle path decodes the workgroup id against them), so the
    instance's tile is part of the extents.
    """
    from kernels.common.conv_args import ConvArgs

    if isinstance(spec, ConvWinogradSpec):
        return winograd_launch_plan(spec.problem, spec.dtype, spec.plan, spec.arch)
    ident = spec.identity
    step = functools.partial(
        ConvLaunchStep,
        ident,
        _grid(spec, req),
        spec.block,
        _signature(spec),
        _OPERANDS[spec.direction],
    )
    if _is_gfx942_wgrad(ident):
        return _gfx942_wgrad_plan(req, spec, step)
    if not ident.is_direct:
        if spec.direction == "wgrad":
            # WgradConvSpec runs the raw (unfolded) problem -- see _grid.
            split_k = _wgrad_split_k(ident, req)
            args = ConvArgs.from_problem(
                _conv_problem(req),
                direction="wgrad",
                tile_m=ident.tile_m,
                tile_n=ident.tile_n,
                tile_k=ident.tile_k,
            )
            native_dw = {"dw": ident.dtype_d}
            if not ident.two_stage:
                # A binary built with the atomic epilogue (catalog split_k > 1)
                # accumulates into dW even when the resolver launches it at 1.
                atomic = split_k > 1 or ident.split_k > 1
                return ConvLaunchPlan(
                    (step(args),),
                    split_k=split_k,
                    buffer_dtypes=native_dw,
                    zero_outputs=("dw",) if atomic else (),
                )
            # Two-stage: Stage 1 (this instance, f32-atomic-adding into a
            # scratch workspace) + Stage 2 (direct_wgrad_reduce, folding the
            # workspace's replicas and casting into dW). Mirrors
            # kernels.common.conv_implicit_gemm_wgrad_two_stage's own pipeline
            # shape, through the dispatcher's own plan/step types instead.
            from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
                wgrad_workspace_nbytes,
            )
            from kernels.common.conv_wgrad_workspace_reduce import (
                wgrad_reduce_grid,
                wgrad_reduce_signature,
            )

            (reduce_id,) = spec.helpers
            p = _conv_problem(req)
            reduce_spec = _wgrad_reduce_spec(ident, req)
            ws_bytes = wgrad_workspace_nbytes(p, reduce_spec.ws_replicas)
            s1 = dataclasses.replace(step(args), ws_buffer="ws")
            s2 = ConvLaunchStep(
                identity=reduce_id,
                grid=wgrad_reduce_grid(reduce_spec),
                block=(reduce_spec.block_size, 1, 1),
                signature=tuple(wgrad_reduce_signature(reduce_spec)),
                buffers=("ws", None, "dw"),
                kernargs=(
                    ("buf", "ws", 0),
                    ("buf", "dw", 0),
                    ("i32", reduce_spec.wg_M),
                    ("i32", reduce_spec.wg_N),
                    ("bytes", "ws"),
                    ("bytes", "dw"),
                    ("i32", p.groups),
                ),
            )
            return ConvLaunchPlan(
                (s1, s2),
                workspaces={"ws": ws_bytes},
                zero_workspaces=("ws",),
                split_k=split_k,
                buffer_dtypes=native_dw,
            )
        args = ConvArgs.from_problem(
            _gemm_problem(req),
            direction=spec.direction,
            tile_m=ident.tile_m,
            tile_n=ident.tile_n,
        )
        if spec.direction != "dgrad":
            return ConvLaunchPlan((step(args),))
        from kernels.common.conv_implicit_gemm_dgrad import (
            dgrad_dx_fully_written,
            pack_sub_gemm_buffer,
        )

        sub_gemms = list(_sub_gemms(ident, req))
        # The records store the dX rows and columns they map to and no others:
        # a strided problem whose filter misses a residue, or a patch kernel
        # whose patches leave gaps or an edge, leaves the rest for the caller
        # to zero -- the packaged plan's ``zero_dx``
        # (builders.common.convolution_backward_data), decided by the same rule.
        whole = dgrad_dx_fully_written(_gemm_problem(req), sub_gemms, ident.patch)
        return ConvLaunchPlan(
            (step(args),),
            sub_gemm_table=tuple(
                pack_sub_gemm_buffer(sub_gemms, ident.tile_m, ident.tile_n)
            ),
            num_sub_gemms=len(sub_gemms),
            zero_outputs=() if whole else ("dx",),
        )
    problem, _ = _direct_problem(req)
    if not spec.helpers:
        # See direct_dgrad_kernarg_direction: which problem orientation a
        # FPROP_SINGLE instance's kernargs come from must agree with the AOT
        # adapter's copy of this same decision.
        if direct_dgrad_kernarg_direction(ident.algorithm) == "fwd":
            launch_spec, _ = _direct_launch_spec(ident, req)
            args = ConvArgs.from_problem(launch_spec.problem, direction="fwd")
        else:
            args = ConvArgs.from_problem(problem, direction=spec.direction)
        conv = step(args)
        if spec.direction == "wgrad" and _instance_knobs(ident).get("dw16"):
            # direct_wgrad_tiled's dw16 kernel stores dW whole, natively (2
            # bytes), never the fp32 atomic a dw16=false instance adds --
            # same buffer-role split benchmarks.common.direct_kernel_sweep's
            # own "dw"/"dw16" naming already makes, so a dw16 kernel is never
            # bound against a buffer sized for the other kernel's dtype.
            conv = dataclasses.replace(conv, buffers=("dy", "x", "dw16"))
            return ConvLaunchPlan((conv,), buffer_dtypes={"dw16": ident.dtype_a})
        if spec.direction == "wgrad":
            # Every other unfolded direct wgrad kernel adds fp32 into dW
            # (direct_wgrad_tiled at dw16=0 included: this dispatcher, like
            # the AOT sweep's run path it matches step for step, binds it to
            # an fp32 dW; the provider, which allocates dW at its native
            # width, casts through a workspace instead -- see
            # builders.common.convolution_backward_filter._tiled_cast_plan).
            return ConvLaunchPlan(
                (conv,), buffer_dtypes={"dw": "fp32"}, zero_outputs=("dw",)
            )
        return ConvLaunchPlan((conv,))
    split_c = _split_c(ident)
    if split_c > 1:
        # Split-C: the conv pass writes fp32 partial sums into a workspace and
        # the reduction folds them into y. Both take the forward ABI and the
        # same extents (as benchmarks/common/direct_kernel_sweep.direct_plan).
        (reduce_id,) = spec.helpers
        launch_spec, _ = _direct_launch_spec(ident, req)
        reduce_spec = make_direct_spec(
            reduce_id.algorithm, problem, {"split_c": split_c}
        )
        args = ConvArgs.from_problem(problem, direction="fwd")
        conv = dataclasses.replace(step(args), buffers=("x", "w", "ws_split"))
        fold = ConvLaunchStep(
            reduce_id,
            reduce_spec.grid(problem),
            (reduce_spec.threads, 1, 1),
            conv.signature,
            ("ws_split", "w", "y"),
            args,
        )
        return ConvLaunchPlan((conv, fold), {"ws_split": launch_spec.workspace_bytes})
    if ident.algorithm in DIRECT_WGRAD_FOLDED:
        # The pass stores one partial slot per partition into the scratch
        # ``ws``; the fold sums them into dW (written whole, no zeroing), as
        # benchmarks/common/direct_kernel_sweep.direct_plan's wgrad-fold leg.
        from kernels.common.conv_direct_dw_wgrad import (
            DW_WGRAD_FOLD_ARGS,
            dw_wgrad_fold_signature,
        )

        (fold_id,) = spec.helpers
        launch_spec, _ = _direct_launch_spec(ident, req)
        args = ConvArgs.from_problem(problem, direction="wgrad")
        conv = dataclasses.replace(step(args), buffers=("dy", "x", "ws"))
        fold_spec = make_direct_spec(
            DIRECT_WGRAD_FOLD, problem, _instance_knobs(fold_id)
        )
        channels = (
            launch_spec.fold_channels()
            if hasattr(launch_spec, "fold_channels")
            else problem.groups
        )
        grid, block = fold_spec.launch_geometry(channels)
        fold = ConvLaunchStep(
            fold_id,
            grid,
            block,
            tuple(dw_wgrad_fold_signature(fold_spec)),
            ("ws", None, "dw"),
            scalars=tuple(
                zip(DW_WGRAD_FOLD_ARGS, (launch_spec.n_partitions(), channels))
            ),
        )
        return ConvLaunchPlan(
            (conv, fold),
            workspaces={"ws": launch_spec.workspace_bytes()},
            buffer_dtypes={"dw": fold_spec.out},
        )

    # MFMA dgrad: the weight transforms, then a forward pass over the
    # transposed problem reading the transformed weights.
    from kernels.common.conv_abi import conv_direct_transform_signature
    from kernels.common.conv_direct_grouped import (
        DIRECT_WEIGHT_TRANSFORM_RTC_ARGS,
        direct_launch_geometry,
    )

    knobs = _instance_knobs(ident)
    transforms = direct_dgrad_weight_transforms(knobs, ident.algorithm)
    # The runtime-channel transforms take the per-group channel counts as
    # kernargs (as benchmarks/common/direct_kernel_sweep.direct_plan does).
    runtime_channels = ident.algorithm == "direct_dgrad_mfma_rtc"
    scalars = (
        tuple(zip(DIRECT_WEIGHT_TRANSFORM_RTC_ARGS, (problem.cpg, problem.kpg)))
        if runtime_channels
        else ()
    )
    steps = []
    for helper, (variant, helper_knobs, src, dst) in zip(spec.helpers, transforms):
        grid, block = direct_launch_geometry(
            make_direct_spec(variant, problem, helper_knobs)
        )
        steps.append(
            ConvLaunchStep(
                helper,
                grid,
                block,
                tuple(conv_direct_transform_signature(spec.dtype, runtime_channels)),
                (src, None, dst),
                scalars=scalars,
            )
        )
    launch_spec, _ = _direct_launch_spec(ident, req)
    steps.append(
        dataclasses.replace(
            step(ConvArgs.from_problem(launch_spec.problem, direction="fwd")),
            buffers=("dy", transforms[-1][3], "dx"),
        )
    )
    return ConvLaunchPlan(tuple(steps), direct_dgrad_workspaces(problem, knobs))


def _gfx942_wgrad_plan(
    req: ConvGroupedRequest, spec: ConvInstanceSpec, step
) -> ConvLaunchPlan:
    """A gfx942 wgrad instance's launch, as the packaged gfx942 engine's
    adapter plans it (``dw`` always in the request's dtype)."""
    from kernels.common.conv_args import ConvArgs

    ident = spec.identity
    why = gfx942_wgrad_launch_reason(ident, req)
    if why:
        raise ValueError(f"{spec.name} cannot launch this request: {why}")
    if ident.is_direct:
        problem, _ = _direct_problem(req)
        return _gfx942_direct_wgrad_plan(req, spec, problem, step)
    # WgradConvSpec runs the raw (unfolded) problem -- see _grid.
    split_k = _wgrad_split_k(ident, req)
    problem = _conv_problem(req)
    args = ConvArgs.from_problem(
        problem,
        direction="wgrad",
        tile_m=ident.tile_m,
        tile_n=ident.tile_n,
        tile_k=ident.tile_k,
    )
    native_dw = {"dw": ident.dtype_d}
    if not ident.needs_stage2:
        return ConvLaunchPlan(
            (step(args),),
            split_k=split_k,
            buffer_dtypes=native_dw,
            zero_outputs=("dw",) if wgrad_clears_dw(ident) else (),
        )
    return _gfx942_wgrad_two_stage_plan(spec, problem, step(args), split_k)


def _gfx942_direct_wgrad_plan(
    req: ConvGroupedRequest,
    spec: ConvInstanceSpec,
    problem: DirectConvProblem,
    step,
) -> ConvLaunchPlan:
    """A gfx942 direct wgrad instance's launch: its pass, the fold of its
    partial slots for a folded family, then the cast of its fp32 dW into the
    request's 16-bit ``dw``.

    Every direct wgrad pipeline accumulates an fp32 dW
    (:func:`kernels.common.conv_abi.conv_direct_output_dtype`), so on a 16-bit
    request that dW is a scratch (``ws``; ``ws_dw`` past a folded family's
    partial slots in ``ws``) and the Stage 2 fold at
    :data:`DIRECT_WGRAD_CAST_WS_REPLICAS` -- a pure fp32 -> dtype cast over dW
    as one ``[K, KH*KW*cpg]`` slab -- writes ``dw`` from it, as the gfx942
    wgrad AOT adapter's plan does. The unfolded pipelines atomic-add into the
    fp32 dW, which is cleared first; a folded one's pass stores one partial
    slot per partition into the scratch ``ws`` and the fold sums them into the
    fp32 dW, written whole (as
    benchmarks/common/direct_kernel_sweep.direct_plan's wgrad-fold leg).
    """
    from kernels.common.conv_args import ConvArgs

    ident = spec.identity
    casts = _direct_wgrad_casts_dw(ident)
    folded = ident.algorithm in DIRECT_WGRAD_FOLDED
    # The fp32 dW: the request's own dw, or on a 16-bit request the scratch
    # the cast reads -- named as the adapter's plan names it.
    dw32 = ("ws_dw" if folded else "ws") if casts else "dw"
    args = ConvArgs.from_problem(problem, direction="wgrad")
    workspaces: dict[str, int] = {}
    zero: tuple[str, ...] = ()
    if folded:
        from kernels.common.conv_direct_dw_wgrad import (
            DW_WGRAD_FOLD_ARGS,
            dw_wgrad_fold_signature,
        )

        fold_id = spec.helpers[0]
        launch_spec, _ = _direct_launch_spec(ident, req)
        fold_spec = make_direct_spec(
            DIRECT_WGRAD_FOLD, problem, _instance_knobs(fold_id)
        )
        channels = (
            launch_spec.fold_channels()
            if hasattr(launch_spec, "fold_channels")
            else problem.groups
        )
        grid, block = fold_spec.launch_geometry(channels)
        fold = ConvLaunchStep(
            fold_id,
            grid,
            block,
            tuple(dw_wgrad_fold_signature(fold_spec)),
            ("ws", None, dw32),
            scalars=tuple(
                zip(DW_WGRAD_FOLD_ARGS, (launch_spec.n_partitions(), channels))
            ),
        )
        steps = [dataclasses.replace(step(args), buffers=("dy", "x", "ws")), fold]
        workspaces["ws"] = launch_spec.workspace_bytes()
    else:
        steps = [dataclasses.replace(step(args), buffers=("dy", "x", dw32))]
        zero = (dw32,)
    if casts:
        cast, dw32_bytes = _gfx942_direct_wgrad_cast_step(
            spec.helpers[-1], problem, dw32
        )
        steps.append(cast)
        workspaces[dw32] = dw32_bytes
    return ConvLaunchPlan(
        tuple(steps),
        workspaces,
        zero_workspaces=tuple(b for b in zero if b in workspaces),
        zero_outputs=tuple(b for b in zero if b not in workspaces),
        buffer_dtypes={"dw": ident.dtype_a},
    )


def _gfx942_direct_wgrad_cast_step(
    cast_id: KernelIdentity, problem: DirectConvProblem, src: str
) -> tuple[ConvLaunchStep, int]:
    """The cast of a gfx942 direct wgrad instance's fp32 dW (scratch ``src``)
    into the 16-bit ``dw``, and the fp32 dW's byte size: the shape-generic
    Stage 2 fold at :data:`DIRECT_WGRAD_CAST_WS_REPLICAS` over dW as one
    ``[K, KH*KW*cpg]`` slab (elementwise, so the group split is moot)."""
    from rocke.helpers.spec import ceil_div

    from kernels.common.conv_wgrad_workspace_reduce import (
        wgrad_reduce_aot_spec,
        wgrad_reduce_signature,
    )

    reduce_spec = wgrad_reduce_aot_spec(cast_id.dtype_d, DIRECT_WGRAD_CAST_WS_REPLICAS)
    wg_m = problem.total_k
    wg_n = problem.KH * problem.KW * problem.cpg
    step = ConvLaunchStep(
        cast_id,
        (ceil_div(wg_n, reduce_spec.tile_n), ceil_div(wg_m, reduce_spec.tile_m), 1),
        (reduce_spec.block_size, 1, 1),
        tuple(wgrad_reduce_signature(reduce_spec)),
        (src, None, "dw"),
        kernargs=(
            ("buf", src, 0),
            ("buf", "dw", 0),
            ("i32", wg_m),
            ("i32", wg_n),
            ("bytes", src),
            ("bytes", "dw"),
            ("i32", 1),
        ),
    )
    return step, 4 * wg_m * wg_n


def _gfx942_wgrad_two_stage_plan(
    spec: ConvInstanceSpec, problem: ConvProblem, conv: ConvLaunchStep, split_k: int
) -> ConvLaunchPlan:
    """Stage 1 f32-atomic-adds its slices into the zeroed scratch ``ws``;
    Stage 2 (``direct_wgrad_ws_reduce``) folds the scratch's slabs into dW,
    written whole (as
    :func:`kernels.common.conv_implicit_gemm_wgrad_two_stage.build_implicit_gemm_conv_wgrad_two_stage`
    pipelines them)."""
    from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
        wgrad_workspace_nbytes,
    )
    from kernels.common.conv_wgrad_workspace_reduce import (
        WgradReduceSpec,
        wgrad_reduce_grid,
        wgrad_reduce_signature,
    )

    (reduce_id,) = spec.helpers
    reduce_spec = WgradReduceSpec(
        problem=problem,
        dtype_d=reduce_id.dtype_d,
        groups=problem.groups,
        ws_replicas=_ws_replicas(spec.identity),
    )
    fold = ConvLaunchStep(
        reduce_id,
        wgrad_reduce_grid(reduce_spec),
        (reduce_spec.block_size, 1, 1),
        tuple(wgrad_reduce_signature(reduce_spec)),
        ("ws", None, "dw"),
        kernargs=(
            ("buf", "ws", 0),
            ("buf", "dw", 0),
            ("i32", reduce_spec.wg_M),
            ("i32", reduce_spec.wg_N),
            ("bytes", "ws"),
            ("bytes", "dw"),
            ("i32", problem.groups),
        ),
    )
    ws_bytes = wgrad_workspace_nbytes(problem, _ws_replicas(spec.identity))
    return ConvLaunchPlan(
        (dataclasses.replace(conv, ws_buffer="ws"), fold),
        workspaces={"ws": ws_bytes},
        zero_workspaces=("ws",),
        split_k=split_k,
        buffer_dtypes={"dw": spec.identity.dtype_d},
    )


# ---------------------------------------------------------------------------
# Instance candidates
# ---------------------------------------------------------------------------


def _build_instance(spec: ConvInstanceSpec, arch: str):
    """``build(spec, arch)`` of every instance candidate: its kernel IR.

    Built from the job ``--compile-all`` builds the identity from, so this is
    the IR of the cached binary. Only the instance's own kernel: the helpers a
    run launches before it (``spec.helpers``) are binaries of their own.
    """
    identity = spec.identity
    if arch != identity.arch:
        raise ValueError(f"{spec.name} is a {identity.arch} instance, not {arch}")
    if identity.is_direct:
        job = direct_job_for_identity(identity)
        return direct_kernel_for_job(job, arch, identity.dtype_a)[0]
    return kernel_for_job(job_for_identity(identity), arch, identity.dtype_a)[0]


def _make_instance_candidate(spec: ConvInstanceSpec, priority: int) -> KernelCandidate:
    name, identity = spec.name, spec.identity

    def support(req: OperatorRequest) -> tuple[bool, str]:
        errors = _request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, ConvGroupedRequest)
        ok, why = selector_matches(req, candidate)
        if not ok:
            return False, why
        return _admits(identity, req)

    def select(req: OperatorRequest) -> ConvInstanceSpec:
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        return spec

    candidate = KernelCandidate(
        name=name,
        family=_FAMILIES[spec.direction],
        algorithm=identity.algorithm,
        spec_id=name,
        abi_version=(
            CONV_DIRECT_ABI_VERSION if identity.is_direct else CONV_GROUPED_ABI_VERSION
        ),
        priority=priority,
        capability=Capability(
            arches=(identity.arch,),
            dtypes=(identity.dtype_a,),
            layouts=("NHWC",),
        ),
        _supports=support,
        select_spec=select,
        signature=_signature,
        grid=_grid,
        block=_block,
        sweep_space=lambda req: (spec,) if candidate.admits(req)[0] else (),
        build=_build_instance,
    )
    return candidate


# ---------------------------------------------------------------------------
# Instance list files
# ---------------------------------------------------------------------------

# Record keys that spell several identity fields as one JSON array, in the
# order the fields are listed. ``dtype`` is also a plain string when all
# three operands share it.
_RECORD_GROUPS: dict[str, tuple[str, ...]] = {
    "dtype": ("dtype_a", "dtype_b", "dtype_d"),
    "tile": ("tile_m", "tile_n", "tile_k"),
    "warps": ("warp_m", "warp_n"),
    "warp_tile": ("warp_tile_m", "warp_tile_n", "warp_tile_k"),
    "vector": ("vector_size_a", "vector_size_b", "vector_size_c"),
    "filter": ("filter_h", "filter_w"),
    "pad": ("pad_h", "pad_w"),
    "stride": ("stride_h", "stride_w"),
    "dilation": ("dilation_h", "dilation_w"),
    "async_chunk": ("async_chunk_a", "async_chunk_b"),
}
_GROUP_OF = {f: key for key, fields in _RECORD_GROUPS.items() for f in fields}

# Spelled in every record of the family, even at the baseline -- the head of
# the kernel's name (kernels.conv.kernel_label), and for direct conv
# every one of them is baked into the binary.
_RECORD_HEAD = {
    False: ("tile", "warps", "warp_tile", "vector", "pipeline", "epilogue"),
    True: ("filter", "pad", "stride", "dilation", "cpg", "kpg"),
}

_LIST_KEYS = ("comment", "arch", "direction", "defaults", "instances")

# Python type of every identity field's JSON value ("int | None" admits null).
_FIELD_TYPES: dict[str, tuple[type, ...]] = {
    f.name: {
        "int": (int,),
        "bool": (bool,),
        "str": (str,),
        "int | None": (int, type(None)),
    }[str(f.type)]
    for f in fields(KernelIdentity)
}


class InstanceListError(ValueError):
    """An instance list file that does not hold a valid list."""


@dataclass(frozen=True)
class InstanceList:
    """One instance list file: ``grouped_convolution_instances/<arch>_<dir>.json``.

    ``identities`` are a set for a direction where
    :func:`instance_list_is_set` (dgrad, wgrad), no position meaning carried, stored
    sorted by label (:func:`_instance_sort_key`) for diff stability; for any
    other direction (fwd) they are a priority order, the file's own order
    deciding the default pick. ``defaults`` are field values every
    record shares unless it spells its own (``llvm_flavor``, ``wave_size``);
    a record spells only the fields that leave the family's baseline
    (:func:`kernels.conv.kernel_label.field_baseline`) or ``defaults``,
    plus its head. ``direction`` is the list's; a direct-conv record's identity
    carries ``direct_<direction>``.
    """

    arch: str
    direction: str
    identities: tuple[KernelIdentity, ...]
    defaults: dict = field(default_factory=dict)
    comment: tuple[str, ...] = ()

    def identity_direction(self, is_direct: bool) -> str:
        return f"direct_{self.direction}" if is_direct else self.direction

    def record(self, identity: KernelIdentity) -> dict:
        """The sparse JSON record of ``identity`` in this list."""
        direction = self.identity_direction(identity.is_direct)
        if (identity.arch, identity.direction) != (self.arch, direction):
            raise InstanceListError(
                f"{identity.label()} is not a {self.arch} {direction} instance"
            )
        values = asdict(identity)
        baseline = field_baseline(identity.algorithm)
        baseline.update(self.defaults)
        baseline["arch"] = self.arch
        baseline["direction"] = direction
        head = _RECORD_HEAD[identity.is_direct]

        def at_baseline(f: str) -> bool:
            return (
                f in baseline
                and values[f] == baseline[f]
                and type(values[f]) is type(baseline[f])
            )

        record: dict = {"algorithm": identity.algorithm}
        dtypes = [values[f] for f in _RECORD_GROUPS["dtype"]]
        record["dtype"] = dtypes[0] if len(set(dtypes)) == 1 else dtypes
        # The head first, in name order; then the rest in field order.
        for key in (*head, *(_GROUP_OF.get(f, f) for f in values)):
            if key in record:
                continue
            if key in _RECORD_GROUPS:
                group = _RECORD_GROUPS[key]
                if key in head or not all(at_baseline(g) for g in group):
                    record[key] = [values[g] for g in group]
            elif key == "knobs":
                if not at_baseline(key):
                    record[key] = json.loads(values[key])
            elif key in head or not at_baseline(key):
                record[key] = values[key]
        if self.identity(record, "record") != identity:
            raise InstanceListError(f"{identity.label()} has no lossless record")
        return record

    def identity(self, record: object, where: str) -> KernelIdentity:
        """The identity ``record`` spells; ``where`` prefixes every error."""
        if not isinstance(record, dict):
            raise InstanceListError(
                f"{where}: a record is a JSON object, got {record!r}"
            )
        algorithm = record.get("algorithm")
        if not isinstance(algorithm, str):
            raise InstanceListError(f"{where}: record has no algorithm")
        values = field_baseline(algorithm)
        values.update(self.defaults)
        values["arch"] = self.arch
        values["direction"] = self.identity_direction(algorithm.startswith("direct"))
        for key, value in record.items():
            if key == "dtype" and isinstance(value, str):
                value = [value] * 3
            if key in _RECORD_GROUPS:
                group = _RECORD_GROUPS[key]
                if not isinstance(value, list) or len(value) != len(group):
                    raise InstanceListError(
                        f"{where}: {key} is a list of {len(group)} "
                        f"({', '.join(group)}), got {value!r}"
                    )
                values.update(zip(group, value))
            elif key == "knobs":
                if not isinstance(value, dict):
                    raise InstanceListError(
                        f"{where}: knobs is an object, got {value!r}"
                    )
                values[key] = json.dumps(value, sort_keys=True)
            elif key in ("arch", "direction"):
                raise InstanceListError(f"{where}: {key} is the list's, not a record's")
            elif key in _FIELD_TYPES:
                values[key] = value
            else:
                raise InstanceListError(f"{where}: unknown key {key!r}")
        for f, value in values.items():
            if f not in _FIELD_TYPES:
                raise InstanceListError(f"{where}: unknown field {f!r}")
            types = _FIELD_TYPES[f]
            # bool is an int to isinstance; a count spelled true is a typo.
            if type(value) not in types:
                names = " or ".join(
                    "null" if t is type(None) else t.__name__ for t in types
                )
                raise InstanceListError(f"{where}: {f} must be {names}, got {value!r}")
        missing = sorted(set(_FIELD_TYPES) - set(values))
        if missing:
            raise InstanceListError(
                f"{where}: {algorithm} record lacks {', '.join(missing)}"
            )
        return KernelIdentity(**values)


def load_instance_list(path: Path) -> InstanceList:
    """The instance list in ``path``: its identities in on-disk order, never
    re-sorted on load. For a set direction (:func:`instance_list_is_set`,
    dgrad, wgrad) that order carries no meaning (a canonically written file is
    sorted by :func:`_instance_sort_key`); for fwd it is the priority order.

    Fails on a broken list rather than skipping an entry: a record that does
    not spell an identity of the list's arch and direction, or one that repeats an
    earlier record's kernel, is an error naming its position.
    """
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise InstanceListError(f"{path.name}: not JSON: {e}") from None
    if not isinstance(doc, dict):
        raise InstanceListError(f"{path.name}: expected a JSON object")
    unknown = sorted(set(doc) - set(_LIST_KEYS))
    if unknown:
        raise InstanceListError(f"{path.name}: unknown keys {unknown}")
    for key in ("arch", "direction"):
        if not isinstance(doc.get(key), str):
            raise InstanceListError(f"{path.name}: {key} must be a string")
    records = doc.get("instances")
    if not isinstance(records, list):
        raise InstanceListError(f"{path.name}: instances must be a list")
    defaults = doc.get("defaults", {})
    if not isinstance(defaults, dict) or not set(defaults) <= set(_FIELD_TYPES):
        raise InstanceListError(
            f"{path.name}: defaults must map identity fields to values"
        )
    for key in ("arch", "direction"):
        if key in defaults:
            raise InstanceListError(f"{path.name}: {key} is the list's, not a default")
    comment = doc.get("comment", [])
    if not isinstance(comment, list) or not all(isinstance(c, str) for c in comment):
        raise InstanceListError(f"{path.name}: comment must be a list of strings")
    lst = InstanceList(
        arch=doc["arch"],
        direction=doc["direction"],
        identities=(),
        defaults=dict(defaults),
        comment=tuple(comment),
    )
    identities: list[KernelIdentity] = []
    seen: dict[KernelIdentity, int] = {}
    for i, record in enumerate(records):
        where = f"{path.name}: instances[{i}]"
        identity = lst.identity(record, where)
        if identity in seen:
            raise InstanceListError(
                f"{where}: {identity.label()} is already instances[{seen[identity]}]"
            )
        seen[identity] = i
        identities.append(identity)
    return dataclasses.replace(lst, identities=tuple(identities))


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _instance_sort_key(identity: KernelIdentity) -> str:
    """The deterministic key a set direction's instances are ordered by.

    In a set direction (:func:`instance_list_is_set`, dgrad, wgrad) a list's
    ``identities`` carry no selection meaning by position; a record's file
    order is irrelevant. (fwd's list is a priority order and is never sorted
    by this key.) ``label()`` is already the canonical,
    unique, lossless name every identity has (used for dedup in
    :func:`load_instance_list`), so it doubles as the sort key that makes the
    on-disk file -- and the default (no ``ranker``) pick among admitted
    candidates -- reproducible regardless of edit/append order.
    """
    return identity.label()


def format_instance_list(lst: InstanceList) -> str:
    """``lst`` as its file's text: canonical records, one per line.

    For a direction in :data:`_SET_SEMANTICS_DIRECTIONS` (dgrad, wgrad), sorted by
    :func:`_instance_sort_key` -- a set, not the order ``lst.identities`` happens
    to hold (insertion/append order is not preserved). Any other direction
    (fwd) keeps ``lst.identities``'s own order: its hand-tuned on-disk
    priority (see :func:`_read_instance_list`) is meaning this formatter must
    not erase."""
    identities = (
        sorted(lst.identities, key=_instance_sort_key)
        if instance_list_is_set(lst.direction)
        else lst.identities
    )
    lines = ["{"]
    if lst.comment:
        lines.append('  "comment": [')
        lines += [f"    {_json(c)}," for c in lst.comment]
        lines[-1] = lines[-1].rstrip(",")
        lines.append("  ],")
    lines.append(f'  "arch": {_json(lst.arch)},')
    lines.append(f'  "direction": {_json(lst.direction)},')
    if lst.defaults:
        lines.append(f'  "defaults": {_json(lst.defaults)},')
    if identities:
        lines.append('  "instances": [')
        lines += [f"    {_json(lst.record(i))}," for i in identities]
        lines[-1] = lines[-1].rstrip(",")
        lines.append("  ]")
    else:
        lines.append('  "instances": []')
    lines.append("}")
    return "\n".join(lines) + "\n"


#: Directions whose default (no-``ranker``) pick is the deterministic
#: sorted-by-label order :func:`_instance_sort_key` defines, rather than the
#: list file's on-disk order. Scoped to dgrad and wgrad: fwd's default pick is
#: a hand-tuned family preference (e.g. the windowed depthwise kernel sorting
#: first in its catalog) that label order does not reproduce, and
#: re-deriving it needs fresh measurement this change does not make. wgrad's
#: catalogs (``gfx942_wgrad.json``, ``gfx950_wgrad.json``) are the output of
#: a generation sweep, not a curated priority list, so they default to the same
#: unordered-set treatment as dgrad rather than inventing one.
_SET_SEMANTICS_DIRECTIONS = frozenset({"dgrad", "wgrad"})


def instance_list_is_set(direction: str) -> bool:
    """Whether ``direction``'s instance lists are a set rather than a
    priority order.

    True (dgrad, wgrad): file position carries no meaning; the lists are written and
    read sorted by label (:func:`_instance_sort_key`). False (fwd): the file's
    own order is the default-pick priority, which every reader and writer
    keeps.
    """
    return direction in _SET_SEMANTICS_DIRECTIONS


def _read_instance_list(arch: str, direction: str) -> tuple[KernelIdentity, ...]:
    """The registered instances of ``(arch, direction)``.

    For a direction in :data:`_SET_SEMANTICS_DIRECTIONS`, a set sorted by
    :func:`_instance_sort_key` for a deterministic default order; otherwise
    the list file's own on-disk order (its unwritten priority table).

    Fails at import rather than at a first request: a list that does not
    load, or that declares another arch or direction than it is registered
    under, is a broken list, not a missing kernel.
    """
    path = _INSTANCE_DIR / _INSTANCE_LISTS[(arch, direction)]
    lst = load_instance_list(path)
    if (lst.arch, lst.direction) != (arch, direction):
        raise InstanceListError(
            f"{path.name}: declares {lst.arch} {lst.direction}, "
            f"registered as {arch} {direction}"
        )
    if instance_list_is_set(direction):
        return tuple(sorted(lst.identities, key=_instance_sort_key))
    return tuple(lst.identities)


_CONV_DIM_VOCABULARY = (
    "N",
    "C",
    "K",
    "Hi",
    "Wi",
    "Y",
    "X",
    "G",
    "stride_h",
    "stride_w",
    "pad_h",
    "pad_w",
    "dilation_h",
    "dilation_w",
    "Ho",
    "Wo",
    # 3D depth dims (absent when 2D)
    "Di",
    "Z",
    "stride_d",
    "pad_d",
    "dilation_d",
    "Do",
)

_REGISTRIES = {
    direction: CandidateRegistry(family, dim_vocabulary=_CONV_DIM_VOCABULARY)
    for direction, family in _FAMILIES.items()
}
CONV_FWD_REGISTRY = _REGISTRIES["fwd"]
CONV_DGRAD_REGISTRY = _REGISTRIES["dgrad"]
CONV_WGRAD_REGISTRY = _REGISTRIES["wgrad"]

# A second registry per direction, holding the same candidates as the route
# registry above but meant for sweeping/benchmarking rather than production
# routing (see :func:`iter_dispatch_conv_grouped_all`). Kept distinct from
# ``_REGISTRIES`` so routing policy (e.g. a future ranker) can diverge from
# what a sweep walks, mirroring ``ATTENTION_ROUTE_REGISTRY`` /
# ``ATTENTION_EXECUTION_REGISTRY`` (:mod:`dispatch.attention`). Like
# attention's, it refuses a candidate without a ``build``, so everything a
# sweep walks can be built (:func:`_build_instance`).
_EXECUTION_REGISTRIES = {
    direction: CandidateRegistry(
        family, dim_vocabulary=_CONV_DIM_VOCABULARY, require_build=True
    )
    for direction, family in _FAMILIES.items()
}
CONV_FWD_EXECUTION_REGISTRY = _EXECUTION_REGISTRIES["fwd"]
CONV_DGRAD_EXECUTION_REGISTRY = _EXECUTION_REGISTRIES["dgrad"]
CONV_WGRAD_EXECUTION_REGISTRY = _EXECUTION_REGISTRIES["wgrad"]

# Registered instances by name; a candidate's spec does not depend on the request.
# ``priority`` here is the index in _read_instance_list's order: sorted by
# label for a set direction (dgrad, wgrad; see _instance_sort_key), the file's own
# order for fwd.
_INSTANCE_SPECS: dict[str, ConvInstanceSpec] = {}
for (_arch, _direction), _ in _INSTANCE_LISTS.items():
    for _priority, _identity in enumerate(_read_instance_list(_arch, _direction)):
        _spec = ConvInstanceSpec(
            name=_identity.label(),
            identity=_identity,
            block=_instance_block(_identity),
            helpers=_instance_helpers(_identity),
        )
        _INSTANCE_SPECS[_spec.name] = _spec
        _candidate = _make_instance_candidate(_spec, _priority)
        _REGISTRIES[_direction].register(_candidate)
        _EXECUTION_REGISTRIES[_direction].register(_candidate)


# ---------------------------------------------------------------------------
# Winograd forward (gfx1250, opt-in)
# ---------------------------------------------------------------------------

_WINOGRAD_NAME = "conv_winograd_fwd"
_WINOGRAD_ARCHES = ("gfx1250",)


def _winograd_model(arch: str) -> WinogradCostModel:
    return WinogradCostModel(num_cus=arch_num_cus(arch))


def _winograd_spec(
    req: ConvGroupedRequest, plan, name: str = _WINOGRAD_NAME
) -> ConvWinogradSpec:
    """The spec of ``plan`` on ``req``; raises ``ValueError`` when a kernel of
    the plan cannot run the problem or does not lower at the request's LLVM
    flavor (the K3 GEMM lowers at llvm23 only)."""
    problem = _conv_problem(req)
    dtype = req.dtype.lower()
    steps, _ = winograd_steps(problem, dtype, plan)
    why = winograd_flavor_reason(problem, dtype, plan, req.resolved_llvm_flavor())
    if why is not None:
        raise ValueError(f"{name}:{plan.label}: {why}")
    return ConvWinogradSpec(
        name=f"{name}:{plan.label}",
        plan=plan,
        problem=problem,
        dtype=dtype,
        arch=req.arch,
        block=steps[-1].block,
    )


def _winograd_problem_reason(req: ConvGroupedRequest) -> str | None:
    if req.direction.lower() != "fwd":
        return "Winograd runs the forward direction only"
    problem = _conv_problem(req)
    return winograd_ineligible_reason(problem, req.dtype.lower())


@functools.lru_cache(maxsize=256)
def _winograd_sweep(req: ConvGroupedRequest) -> tuple[ConvWinogradSpec, ...]:
    """Every safe Winograd plan of ``req`` whose kernels can run it, in model
    cost order."""
    if _winograd_problem_reason(req) is not None:
        return ()
    dtype = req.dtype.lower()
    out = []
    for plan in winograd_plans(
        _conv_problem(req), dtype, model=_winograd_model(req.arch)
    ):
        try:
            out.append(_winograd_spec(req, plan))
        except ValueError:
            continue
    return tuple(out)


@functools.lru_cache(maxsize=256)
def _winograd_selection(
    req: ConvGroupedRequest,
) -> tuple[ConvWinogradSpec | None, str]:
    """The selector's plan for ``req`` (the next safe one when a kernel of the
    selected plan cannot run the problem), or ``(None, why)``."""
    why = _winograd_problem_reason(req)
    if why is not None:
        return None, why
    dtype = req.dtype.lower()
    sel = select_winograd(
        _conv_problem(req),
        dtype,
        model=_winograd_model(req.arch),
    )
    if sel.kind == "none":
        return None, sel.reason
    try:
        return _winograd_spec(req, sel), "ok"
    except ValueError as e:
        rest = _winograd_sweep(req)
        if rest:
            return rest[0], "ok"
        return None, str(e)


# The same 3x3 plans on the shape-generic transform binaries
# (:mod:`kernels.common.conv_winograd_fwd_rt`): every kernel of the pipeline is
# compiled once, ahead of time, and named by its kernel name.
_WINOGRAD_AOT_NAME = "conv_winograd_fwd_aot"


def _as_aot(plan):
    """The ``unfused2d_rt`` twin of a 3x3 ``unfused2d`` plan, else ``None``
    (the 1-D and generalized plans have no shape-generic kernels)."""
    if plan.kind != "unfused2d":
        return None
    return dataclasses.replace(plan, kind="unfused2d_rt", merge="")


@functools.lru_cache(maxsize=256)
def _winograd_aot_sweep(req: ConvGroupedRequest) -> tuple[ConvWinogradSpec, ...]:
    """Every safe 3x3 Winograd plan of ``req`` on the AOT binaries, in model
    cost order."""
    if _winograd_problem_reason(req) is not None:
        return ()
    dtype = req.dtype.lower()
    out = []
    for plan in winograd_plans(
        _conv_problem(req), dtype, model=_winograd_model(req.arch)
    ):
        aot = _as_aot(plan)
        if aot is None:
            continue
        try:
            out.append(_winograd_spec(req, aot, _WINOGRAD_AOT_NAME))
        except ValueError:
            continue
    return tuple(out)


@functools.lru_cache(maxsize=256)
def _winograd_aot_selection(
    req: ConvGroupedRequest,
) -> tuple[ConvWinogradSpec | None, str]:
    """The selector's plan for ``req`` on the AOT binaries (the cheapest safe
    3x3 plan when the selector picks a 1-D / generalized one, or when a
    binary of its plan cannot run the problem), or ``(None, why)``."""
    why = _winograd_problem_reason(req)
    if why is not None:
        return None, why
    sel = select_winograd(
        _conv_problem(req), req.dtype.lower(), model=_winograd_model(req.arch)
    )
    if sel.kind == "none":
        return None, sel.reason
    aot = _as_aot(sel)
    if aot is not None:
        try:
            return _winograd_spec(req, aot, _WINOGRAD_AOT_NAME), "ok"
        except ValueError as e:
            why = str(e)
    else:
        why = f"the selected {sel.label} plan has no AOT kernels"
    rest = _winograd_aot_sweep(req)
    if rest:
        return rest[0], "ok"
    return None, why


def _winograd_last_step(spec: ConvWinogradSpec):
    steps, _ = winograd_steps(spec.problem, spec.dtype, spec.plan)
    return steps[-1]


def _make_winograd_candidate(
    name: str = _WINOGRAD_NAME,
    algorithm: str = "winograd",
    selection=_winograd_selection,
    sweep=_winograd_sweep,
) -> KernelCandidate:
    def support(req: OperatorRequest) -> tuple[bool, str]:
        errors = _request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, ConvGroupedRequest)
        ok, why = selector_matches(req, candidate)
        if not ok:
            return False, why
        spec, why = selection(req)
        return spec is not None, why

    def select(req: OperatorRequest) -> ConvWinogradSpec:
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        assert isinstance(req, ConvGroupedRequest)
        spec, why = selection(req)
        if spec is None:
            raise ValueError(f"{name} does not support request: {why}")
        return spec

    def build(spec: ConvWinogradSpec, arch: str):
        return _winograd_last_step(spec).kernel.build(arch)

    candidate = KernelCandidate(
        name=name,
        family=_FAMILIES["fwd"],
        algorithm=algorithm,
        spec_id=name,
        abi_version=CONV_WINOGRAD_ABI_VERSION,
        # After every listed instance; opt-in, so never picked under "auto".
        priority=1_000_000,
        capability=Capability(
            arches=_WINOGRAD_ARCHES,
            dtypes=("fp16", "bf16"),
            layouts=("NHWC",),
        ),
        _supports=support,
        select_spec=select,
        signature=lambda spec: _winograd_last_step(spec).signature,
        grid=lambda spec, req: _winograd_last_step(spec).grid,
        block=lambda spec: _winograd_last_step(spec).block,
        sweep_space=lambda req: (sweep(req) if candidate.admits(req)[0] else ()),
        build=build,
        opt_in=True,
    )
    return candidate


_WINOGRAD_CANDIDATE = _make_winograd_candidate()
_REGISTRIES["fwd"].register(_WINOGRAD_CANDIDATE)
_EXECUTION_REGISTRIES["fwd"].register(_WINOGRAD_CANDIDATE)
_WINOGRAD_AOT_CANDIDATE = _make_winograd_candidate(
    _WINOGRAD_AOT_NAME,
    "winograd_aot",
    _winograd_aot_selection,
    _winograd_aot_sweep,
)
_REGISTRIES["fwd"].register(_WINOGRAD_AOT_CANDIDATE)
_EXECUTION_REGISTRIES["fwd"].register(_WINOGRAD_AOT_CANDIDATE)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _kernel_id(
    req: OperatorRequest, candidate: KernelCandidate, spec: ConvInstanceSpec
) -> KernelId:
    return make_kernel_id(req, candidate, spec, op=_FAMILIES[spec.direction])


def _registry(req: ConvGroupedRequest) -> CandidateRegistry:
    """The registry of a request :func:`_request_errors` accepted."""
    return _REGISTRIES[req.direction.lower()]


def conv_grouped_candidates(direction: str = "fwd") -> tuple[KernelCandidate, ...]:
    """Every registered candidate of ``direction``, in deterministic (sorted-label) order."""
    registry = _REGISTRIES.get(direction)
    return registry.candidates() if registry is not None else ()


def registered_conv_grouped_instances(
    arch: str | None = None, direction: str = "fwd"
) -> tuple[ConvInstanceSpec, ...]:
    """Every registered instance (optionally of one ``arch``), in deterministic (sorted-label) order.

    What an AOT build compiles: request-independent, no GPU needed.
    """
    return tuple(
        _INSTANCE_SPECS[c.name]
        for c in conv_grouped_candidates(direction)
        if c.name in _INSTANCE_SPECS and (arch is None or arch in c.capability.arches)
    )


def registered_conv_grouped_combos(
    req: OperatorRequest,
) -> tuple[tuple[KernelCandidate, ConvInstanceSpec], ...]:
    """Every registered ``(candidate, spec)`` that can run ``req``, in deterministic (sorted-label) order."""
    if _request_errors(req):
        return ()
    return _registry(req).combos(req)


def conv_grouped_sweep_space(req: OperatorRequest) -> Sequence[ConvInstanceSpec]:
    """Every registered instance that can run ``req``, in deterministic (sorted-label) order."""
    if _request_errors(req):
        return ()
    return _registry(req).sweep_space(req, spec_key=lambda spec: spec.name)


def dispatch_conv_grouped_all(req: ConvGroupedRequest) -> tuple[DispatchResult, ...]:
    """A :class:`DispatchResult` for every instance that can run ``req``.

    In deterministic (sorted-label) order, each with its own launch geometry and signature -- the
    benchmark primitive.
    """
    if _request_errors(req):
        return ()
    return _registry(req).dispatch_all(req, kernel_id=_kernel_id)


def iter_dispatch_conv_grouped_all(req: ConvGroupedRequest) -> Iterable[DispatchResult]:
    """Stream a :class:`DispatchResult` for every instance that can run ``req``.

    Reads :data:`CONV_FWD_EXECUTION_REGISTRY` / :data:`CONV_DGRAD_EXECUTION_REGISTRY`
    rather than the production route registries -- the home for sweep/tuning
    consumers, mirroring :func:`dispatch.attention.iter_dispatch_attention_all`.
    Every result builds (``result.build()`` is the instance's kernel IR, see
    :func:`_build_instance`); today the candidates are the same as
    :func:`dispatch_conv_grouped_all`'s.
    """
    if _request_errors(req):
        return
    yield from _EXECUTION_REGISTRIES[req.direction.lower()].iter_dispatch_all(
        req, kernel_id=_kernel_id
    )


def _no_instance_reason(req: ConvGroupedRequest) -> str:
    """Why no registered instance admits ``req``, summarised.

    The registry's own message lists every candidate's refusal, which for a
    list of a thousand instances is unreadable; the distinct reasons with
    their counts say the same thing.
    """
    errors = _request_errors(req)
    if errors:
        return "; ".join(errors)
    reasons: dict[str, int] = {}
    opt_in = []
    # A pinned request: only the candidates the pin names say why (the rest
    # refuse for the pin alone).
    pinned = (req.algorithm, req.spec_id) != ("auto", "auto")
    for candidate in _registry(req).candidates():
        if pinned and not selector_matches(req, candidate)[0]:
            continue
        ok, why = candidate.admits(req)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
        elif candidate.opt_in:
            opt_in.append(candidate.algorithm)
    if opt_in:
        note = (
            "only opt-in candidates admit it (pin algorithm="
            + ", ".join(repr(a) for a in sorted(set(opt_in)))
            + ")"
        )
        reasons[note] = reasons.get(note, 0) + 1
    if not reasons:
        if pinned:
            return (
                f"no candidate matches algorithm={req.algorithm!r}, "
                f"spec_id={req.spec_id!r}"
            )
        return "no instances registered"
    top = sorted(reasons.items(), key=lambda kv: -kv[1])[:5]
    return "; ".join(f"{n}x {why}" for why, n in top) + (
        f" (+{len(reasons) - len(top)} more reasons)" if len(reasons) > len(top) else ""
    )


def dispatch_conv_grouped(
    req: ConvGroupedRequest, *, ranker: Ranker | None = None
) -> DispatchResult:
    """The instance that runs ``req``: the first admitted one, unless ``ranker``
    reorders them.

    Raises ``ValueError`` when no registered instance can run ``req`` (a
    ``PinRefused`` when ``spec_id`` pins one that cannot).
    """
    if _request_errors(req):
        raise ValueError(
            f"no registered grouped-convolution instance can run the request: "
            f"{'; '.join(_request_errors(req))}"
        )
    registry = _registry(req)
    if not registry.supported(req):
        if normalize_selector(getattr(req, "spec_id", "auto")) != "auto":
            # The registry's pin refusal names the pinned instance's reason.
            registry.select(req, ranker=ranker)
        raise ValueError(
            f"no registered grouped-convolution instance can run the request: "
            f"{_no_instance_reason(req)}"
        )
    candidate = registry.select(req, ranker=ranker)
    spec = candidate.select_spec(req)
    return make_dispatch_result(
        req,
        candidate,
        spec,
        kernel_id=_kernel_id(req, candidate, spec),
        headline=f"selected {candidate.name} on {req.arch}",
    )
