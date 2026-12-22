# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dispatcher for the scalar-FMA implicit-GEMM forward convolution.

WHAT IS REGISTERED
------------------
The binaries of :mod:`kernels.common.conv_fwd_fma_igemm`. One binary is fixed
by the element type, the layout, the fused tail and the output-channel tile
(``tile_n``); the request names the first three, so the candidates differ only
in how they choose the tile:

* ``conv_fwd_fma_igemm`` (``algorithm="fma_igemm"``) takes the narrowest tile
  that holds one group's output channels or, on an arch the kernel was timed
  on, keeps the launch within as many workgroups as the device of the request
  has multiprocessors (:func:`_fitted_tile`). It is the only candidate
  ``algorithm="auto"`` selects.
* ``conv_fwd_fma_igemm_n32`` / ``_n64`` / ``_n128``
  (``algorithm="fma_igemm_pinned_tile"``, ``spec_id`` ``n32`` / ``n64`` /
  ``n128``) run one tile width whatever the channel count. They are opt-in:
  a request reaches one by pinning both selectors, and the sweep entry points
  list all three. There is one candidate per width, not one candidate with
  three specs, so that the pinned request of a sweep result selects the binary
  that ran.

The family has its own request rather than a candidate in
:mod:`dispatch.grouped_convolution`: that request carries fp16 / bf16 NHWC
problems with no fused tail, and this kernel also serves fp32, the
channels-first layout and a fused bias, activation and residual.

WHAT DISPATCH DECIDES
---------------------
Whether the family runs a request, and the tile. The capability declares the
architectures (the wave32 gfx103x, gfx11 and gfx12 targets), element types and layouts;
the kernel's own predicate (:func:`supports_conv_fwd_fma_igemm`) decides the
fused-tail flags; :func:`_refusal` holds the limits that depend on the shape.
A result carries the launch grid, block and signature;
:func:`conv_fwd_fma_igemm_kernargs` gives the problem scalars of that
signature.
"""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass

from kernels.common.conv_fwd_fma_igemm import (
    BLOCK_SIZE,
    TILE_C,
    TILE_M,
    TILE_N_CHOICES,
    ConvFwdFmaIgemmSpec,
    build_conv_fwd_fma_igemm,
    conv_fwd_fma_igemm_grid,
    conv_fwd_fma_igemm_signature,
    supports_conv_fwd_fma_igemm,
)
from kernels.common.conv_implicit_gemm import ConvProblem
from rocke.core.arch import ArchTarget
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
    selector_matches,
)
from rocke.helpers.spec import ceil_div

__all__ = [
    "CONV_FWD_FMA_IGEMM_ABI_VERSION",
    "CONV_FWD_FMA_IGEMM_REGISTRY",
    "FITTED_TILE_ALGORITHM",
    "PINNED_TILE_ALGORITHM",
    "ConvFwdFmaIgemmRequest",
    "conv_fwd_fma_igemm_candidates",
    "conv_fwd_fma_igemm_kernargs",
    "conv_fwd_fma_igemm_sweep_space",
    "dispatch_conv_fwd_fma_igemm",
    "dispatch_conv_fwd_fma_igemm_all",
    "registered_conv_fwd_fma_igemm_combos",
]

# ---------------------------------------------------------------------------
# Family / ABI constants
# ---------------------------------------------------------------------------

_FAMILY = "conv_fwd_fma_igemm"
CONV_FWD_FMA_IGEMM_ABI_VERSION = "hipkg-conv-fwd-fma-igemm/v1"

FITTED_TILE_ALGORITHM = "fma_igemm"
PINNED_TILE_ALGORITHM = "fma_igemm_pinned_tile"

# The generic targets cover the supported wave32 processors.
_ARCHES = ("gfx10-3-generic", "gfx11-generic", "gfx12-generic")
_DTYPES = ("fp32", "fp16", "bf16")
# "NHWC" stands for channels last (N[D]HWC input, K[Z]YXC filter) and "NCHW"
# for channels first (NC[D]HW, KC[Z]YX), at every rank.
_CHANNELS_LAST_LAYOUT = "NHWC"
_CHANNELS_FIRST_LAYOUT = "NCHW"

# Shape limits of the family. The native pack that serves these binaries
# applies the same ones.
#
# A group with fewer output channels leaves most of the (at least 32 wide)
# channel tile idle; such a convolution belongs to a depthwise kernel.
_MIN_OUT_CHANNELS_PER_GROUP = 16
_INT32_MAX = 2**31 - 1
_MAX_GRID_X = _INT32_MAX // BLOCK_SIZE
_MAX_GRID_Y = 65535

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvFwdFmaIgemmRequest(OperatorRequest):
    """Normalized forward convolution request, with its fused tail.

    A 1-D problem is a 2-D one with ``Hi=1`` and ``Y=1``.
    """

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
    dtype: str = "fp32"
    layout: str = _CHANNELS_LAST_LAYOUT
    # Fused tail: a bias, then an activation chosen at launch, then a residual.
    has_bias: bool = False
    has_act: bool = False
    has_residual: bool = False
    # 3D depth fields -- all must be set together or all left as None (2D).
    Di: int | None = None
    Z: int | None = None
    stride_d: int | None = None
    pad_d: int | None = None
    dilation_d: int | None = None
    # Compute units of the device the kernel runs on, 0 when the caller does
    # not know them. HIP reports the multiprocessors of these targets, two
    # compute units each. The count only moves the fitted tile.
    num_cus: int = 0
    op: str = "conv_fwd_fma_igemm"
    algorithm: str = "auto"
    spec_id: str = "auto"

    def normalized(self) -> dict:
        d = asdict(self)
        d["dtype"] = d["dtype"].lower()
        d["layout"] = d["layout"].upper()
        return d

    def dims(self) -> dict[str, int]:
        d = {name: int(getattr(self, name)) for name in _DIMS_2D}
        if self.Di is not None:
            for name in _DIMS_DEPTH:
                v = getattr(self, name)
                if v is not None:
                    d[name] = int(v)
        p = _conv_problem(self)
        if p is not None:
            d.update(Ho=int(p.Ho), Wo=int(p.Wo))
            if p.is_3d:
                d["Do"] = int(p.Do)
        return d


_EXTENTS = ("N", "C", "K", "Hi", "Wi", "Y", "X", "G")
_STEPS_2D = ("stride_h", "stride_w", "dilation_h", "dilation_w")
_PADS_2D = ("pad_h", "pad_w")
_DIMS_2D = _EXTENTS + _STEPS_2D + _PADS_2D
_DIMS_DEPTH = ("Di", "Z", "stride_d", "pad_d", "dilation_d")
_DIM_VOCABULARY = _DIMS_2D + _DIMS_DEPTH + ("Ho", "Wo", "Do")

# ---------------------------------------------------------------------------
# Request -> problem
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _conv_problem(req: ConvFwdFmaIgemmRequest) -> ConvProblem | None:
    """The implicit-GEMM view of ``req``, or ``None`` when it is not a shape.

    Memoised: every registered candidate asks for it on every request.
    """
    strides = (req.stride_h, req.stride_w, req.stride_d)
    if any(s is not None and int(s) <= 0 for s in strides):
        return None  # no output extent to speak of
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
    except ValueError:
        return None


@functools.lru_cache(maxsize=256)
def _request_errors(req: OperatorRequest) -> tuple[str, ...]:
    """Why ``req`` is not a well-formed request of this family (empty if it is).

    The element type and the layout are the capability's to check.
    """
    if not isinstance(req, ConvFwdFmaIgemmRequest):
        return (f"expected ConvFwdFmaIgemmRequest, got {type(req).__name__}",)
    errors: list[str] = []
    if req.op != "conv_fwd_fma_igemm":
        errors.append(f"unsupported op {req.op!r}")
    fields_3d = {name: getattr(req, name) for name in _DIMS_DEPTH}
    set_3d = {k for k, v in fields_3d.items() if v is not None}
    if set_3d and set_3d != set(fields_3d):
        missing = sorted(set(fields_3d) - set_3d)
        errors.append(f"3D fields must all be set or all be None; missing: {missing}")
    positive = _EXTENTS + _STEPS_2D
    non_negative = _PADS_2D + ("num_cus",)
    if set_3d == set(fields_3d):
        positive += ("Di", "Z", "stride_d", "dilation_d")
        non_negative += ("pad_d",)
    for field_name in positive:
        if int(getattr(req, field_name)) <= 0:
            errors.append(f"{field_name} must be positive")
    for field_name in non_negative:
        if int(getattr(req, field_name)) < 0:
            errors.append(f"{field_name} must not be negative")
    try:
        ArchTarget.from_gfx(req.arch)
    except KeyError as e:
        errors.append(str(e))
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


# ---------------------------------------------------------------------------
# Tile and shape limits
# ---------------------------------------------------------------------------


# The arches the kernel was timed on. There the time of a launch does not grow
# with its workgroups while there are no more of them than the device has
# multiprocessors, so such a launch runs faster over more workgroups of a
# narrower channel tile. Any other arch fits the tile to the channel count
# alone. The native gfx1151 pack applies the same rule.
_FLAT_TIME_ARCHES = ("gfx1100", "gfx1151", "gfx1201")


def _fitted_tile(problem: ConvProblem, arch: str, num_cus: int) -> int:
    """The narrowest tile that holds one group's output channels or, on an arch
    of ``_FLAT_TIME_ARCHES``, keeps the launch within as many workgroups as a
    device of ``num_cus`` compute units has multiprocessors, else the widest.

    An unknown count (0) fits the tile to the channel count alone.
    """
    # Two compute units per multiprocessor.
    multiprocessors = num_cus // 2 if arch in _FLAT_TIME_ARCHES else 0
    grid_x = ceil_div(problem.M, TILE_M)
    for tile_n in TILE_N_CHOICES[:-1]:
        workgroups = grid_x * problem.groups * ceil_div(problem.kpg, tile_n)
        if problem.kpg <= tile_n or workgroups <= multiprocessors:
            return tile_n
    return TILE_N_CHOICES[-1]


def _refusal(problem: ConvProblem, tile_n: int) -> str | None:
    """Why the family does not run ``problem`` at ``tile_n`` (``None`` if it does)."""
    if problem.groups > 1 and problem.kpg < _MIN_OUT_CHANNELS_PER_GROUP:
        return (
            f"{problem.kpg} output channels per group; a grouped convolution "
            f"needs at least {_MIN_OUT_CHANNELS_PER_GROUP}"
        )
    grid_x = ceil_div(problem.M, TILE_M)
    if grid_x > _MAX_GRID_X:
        return f"grid x {grid_x} exceeds the launch limit {_MAX_GRID_X}"
    grid_y = problem.groups * ceil_div(problem.kpg, tile_n)
    if grid_y > _MAX_GRID_Y:
        return f"grid y {grid_y} exceeds the launch limit {_MAX_GRID_Y}"
    # The kernel counts its reduction steps (filter taps x channel steps of one
    # group) in a signed 32-bit integer.
    taps = (problem.Z if problem.is_3d else 1) * problem.Y * problem.X
    steps = taps * ceil_div(problem.cpg, TILE_C)
    if steps > _INT32_MAX:
        return f"{steps} reduction steps exceed the kernel's 32-bit counter"
    return None


def _spec(req: ConvFwdFmaIgemmRequest, tile_n: int) -> ConvFwdFmaIgemmSpec:
    return ConvFwdFmaIgemmSpec(
        dtype=req.dtype.lower(),
        channels_last=req.layout.upper() == _CHANNELS_LAST_LAYOUT,
        tile_n=tile_n,
        has_bias=bool(req.has_bias),
        has_act=bool(req.has_act),
        has_residual=bool(req.has_residual),
    )


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def _make_candidate(
    *,
    name: str,
    algorithm: str,
    spec_id: str,
    priority: int,
    pinned_tile: int | None = None,
) -> KernelCandidate:
    """One candidate; ``pinned_tile`` of ``None`` fits the tile to the request."""

    def spec_for(req: ConvFwdFmaIgemmRequest, problem: ConvProblem):
        if pinned_tile is None:
            tile_n = _fitted_tile(problem, req.arch, int(req.num_cus))
        else:
            tile_n = pinned_tile
        return _spec(req, tile_n)

    def support(req: OperatorRequest) -> tuple[bool, str]:
        errors = _request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, ConvFwdFmaIgemmRequest)
        ok, why = selector_matches(req, candidate)
        if not ok:
            return False, why
        problem = _conv_problem(req)
        spec = spec_for(req, problem)
        ok, why = supports_conv_fwd_fma_igemm(spec, arch=req.arch)
        if not ok:
            return False, why
        why = _refusal(problem, spec.tile_n)
        if why is not None:
            return False, why
        return True, "ok"

    def select(req: OperatorRequest) -> ConvFwdFmaIgemmSpec:
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        assert isinstance(req, ConvFwdFmaIgemmRequest)
        return spec_for(req, _conv_problem(req))

    def sweep(req: OperatorRequest) -> tuple[ConvFwdFmaIgemmSpec, ...]:
        return (select(req),) if candidate.admits(req)[0] else ()

    candidate = KernelCandidate(
        name=name,
        family=_FAMILY,
        algorithm=algorithm,
        spec_id=spec_id,
        abi_version=CONV_FWD_FMA_IGEMM_ABI_VERSION,
        priority=priority,
        capability=Capability(
            arches=_ARCHES,
            dtypes=_DTYPES,
            layouts=(_CHANNELS_LAST_LAYOUT, _CHANNELS_FIRST_LAYOUT),
        ),
        _supports=support,
        select_spec=select,
        signature=conv_fwd_fma_igemm_signature,
        grid=_grid,
        block=_block,
        sweep_space=sweep,
        build=_build,
        opt_in=pinned_tile is not None,
    )
    return candidate


def _grid(spec: ConvFwdFmaIgemmSpec, req: OperatorRequest) -> tuple[int, int, int]:
    assert isinstance(req, ConvFwdFmaIgemmRequest)
    problem = _conv_problem(req)
    return conv_fwd_fma_igemm_grid(spec, problem.M, problem.kpg, problem.groups)


def _block(_spec: ConvFwdFmaIgemmSpec) -> tuple[int, int, int]:
    return (BLOCK_SIZE, 1, 1)


def _build(spec: ConvFwdFmaIgemmSpec, arch: str):
    return build_conv_fwd_fma_igemm(spec, arch=arch)


def _build_registry() -> CandidateRegistry:
    reg = CandidateRegistry(_FAMILY, dim_vocabulary=_DIM_VOCABULARY, require_build=True)
    # Multi-arch generic band (ARCHITECTURE.md 5.3).
    reg.register(
        _make_candidate(
            name="conv_fwd_fma_igemm",
            algorithm=FITTED_TILE_ALGORITHM,
            spec_id="fitted_tile",
            priority=50,
        )
    )
    # Opt-in band, narrowest tile first.
    for priority, tile_n in enumerate(TILE_N_CHOICES, start=1):
        reg.register(
            _make_candidate(
                name=f"conv_fwd_fma_igemm_n{tile_n}",
                algorithm=PINNED_TILE_ALGORITHM,
                spec_id=f"n{tile_n}",
                priority=priority,
                pinned_tile=tile_n,
            )
        )
    return reg


CONV_FWD_FMA_IGEMM_REGISTRY = _build_registry()

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _kernel_id(
    req: OperatorRequest, candidate: KernelCandidate, spec: ConvFwdFmaIgemmSpec
) -> KernelId:
    return make_kernel_id(req, candidate, spec, op=_FAMILY)


def conv_fwd_fma_igemm_candidates() -> tuple[KernelCandidate, ...]:
    """Every registered candidate, in priority order."""
    return CONV_FWD_FMA_IGEMM_REGISTRY.candidates()


def registered_conv_fwd_fma_igemm_combos(
    req: OperatorRequest,
) -> tuple[tuple[KernelCandidate, object], ...]:
    """Every ``(candidate, spec)`` that can launch ``req``, pinned tiles included."""
    if _request_errors(req):
        return ()
    return CONV_FWD_FMA_IGEMM_REGISTRY.combos(req)


def conv_fwd_fma_igemm_sweep_space(req: OperatorRequest) -> tuple[object, ...]:
    """The distinct specs that can launch ``req``: one per tile width."""
    if _request_errors(req):
        return ()
    return tuple(CONV_FWD_FMA_IGEMM_REGISTRY.sweep_space(req))


def dispatch_conv_fwd_fma_igemm_all(
    req: ConvFwdFmaIgemmRequest,
) -> tuple[DispatchResult, ...]:
    """A :class:`DispatchResult` for every candidate that can launch ``req``.

    Each result's request is pinned to its candidate, so dispatching it again
    selects the same binary.
    """
    if _request_errors(req):
        return ()
    return CONV_FWD_FMA_IGEMM_REGISTRY.dispatch_all(req, kernel_id=_kernel_id)


def dispatch_conv_fwd_fma_igemm(
    req: ConvFwdFmaIgemmRequest, *, ranker: Ranker | None = None
) -> DispatchResult:
    """The binary that runs ``req``.

    Raises ``ValueError`` when the family cannot run ``req`` (a ``PinRefused``
    when ``spec_id`` pins a candidate that cannot).
    """
    errors = _request_errors(req)
    if errors:
        raise ValueError(
            f"conv_fwd_fma_igemm cannot run the request: {'; '.join(errors)}"
        )
    candidate = CONV_FWD_FMA_IGEMM_REGISTRY.select(req, ranker=ranker)
    spec = candidate.select_spec(req)
    return make_dispatch_result(
        req,
        candidate,
        spec,
        kernel_id=_kernel_id(req, candidate, spec),
        headline=f"selected {candidate.name} on {req.arch}",
    )


def conv_fwd_fma_igemm_kernargs(req: ConvFwdFmaIgemmRequest) -> dict[str, int]:
    """The problem scalars of the kernel signature for ``req``.

    A 2-D request passes the depth axis as extent 1, stride 1, padding 0 and
    dilation 1. The fused-tail scalars (``p_act`` and the ones after it) are
    the caller's.
    """
    errors = _request_errors(req)
    if errors:
        raise ValueError(
            f"conv_fwd_fma_igemm cannot run the request: {'; '.join(errors)}"
        )
    p = _conv_problem(req)
    is_3d = p.is_3d
    return {
        "p_N": p.N,
        "p_C": p.C,
        "p_Di": p.Di if is_3d else 1,
        "p_Hi": p.Hi,
        "p_Wi": p.Wi,
        "p_K": p.K,
        "p_Z": p.Z if is_3d else 1,
        "p_Y": p.Y,
        "p_X": p.X,
        "p_Do": p.Do if is_3d else 1,
        "p_Ho": p.Ho,
        "p_Wo": p.Wo,
        "p_sD": p.sD if is_3d else 1,
        "p_sH": p.sH,
        "p_sW": p.sW,
        "p_pD": p.pD if is_3d else 0,
        "p_pH": p.pH,
        "p_pW": p.pW,
        "p_dD": p.dD if is_3d else 1,
        "p_dH": p.dH,
        "p_dW": p.dW,
        "p_groups": p.groups,
    }
