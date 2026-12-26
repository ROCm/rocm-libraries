# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Packaging adapter for the gfx950, gfx942 and gfx1250 forward convolution.

Three shape-generic AOT-instance engines share it, one per architecture
(:data:`TARGETS`): ``hipkernel:Gfx950ConvFwdAot`` and ``hipkernel:Gfx942ConvFwdAot``
(wave64) and ``hipkernel:Gfx1250ConvFwdAot`` (wave32). Each has one flat descriptor
spec (:class:`Gfx950ConvFwdAotSpec`, :class:`Gfx942ConvFwdAotSpec`,
:class:`Gfx1250ConvFwdAotSpec`) per rocKE ``KernelIdentity`` of its forward sweeps;
the gfx942 spec is exactly the gfx950 one under gfx950's rules (it packages gfx950's
direct algorithms except the windowed depthwise), and the gfx1250 spec is the gfx950
one plus the knobs of its WMMA direct pipelines. Everything below the exact-shape spec
is written for all of them; what differs per architecture is the target's table.

The descriptor spec is flat, while the original builder takes nested problem
and data specs plus optional fusion callbacks. :class:`Gfx950ConvFwdSpec`
holds one packaged kernel's build problem and resolved tuning; the
shape-generic AOT-instance packaging below (:class:`Gfx950ConvFwdAotSpec`)
builds against it without callbacks. Neither changes the kernel body or
introduces a runtime Python dependency.

The initial contract is 2D cross-correlation, dense NHWC input, KYXC filter,
NHWK output, uniform fp16/bf16, and fp32 accumulation. Padding is symmetric.
Grouped convolution (including depthwise) is supported: the filter is
``[K, Y, X, C/groups]``, each group owns a contiguous ``C/groups`` input and
``K/groups`` output channel slab, and the group rides on grid z. Grouped
pointwise (1x1, stride 1, no padding) is declined because the kernel's flat
pointwise shortcut does not select the group's slabs. Forward needs no
workspace; pointers must be 16-byte aligned and non-aliasing.

The kernels are rocKE's AOT builds: the ABI is ``(A, B, D, A_bytes:i32,
B_bytes:i32, D_bytes:i32)`` followed by the problem block of
``kernels.common.conv_abi`` (extents, strides, magic divisors and tile counts as
i32 kernel arguments). A packaged kernel is built for one problem, but it
computes every problem its build-time capabilities admit, and the native pack
matches it to all of them. :func:`conv_fwd_aot_capabilities` reports
what a binary keeps from its build problem (grouped and pointwise code paths,
load and store widths; for the direct kernels the filter, stride and padding)
and :func:`conv_fwd_aot_serves` decides a
runtime problem against it. :meth:`Gfx950ConvFwdSpec.launch_signature` and
:meth:`Gfx950ConvFwdSpec.launch_values` give the launch through rocKE's own
``ConvArgs``; the native pack mirrors them.

A second kernel family, rocKE's direct depthwise kernels
(``kernels.common.conv_direct_grouped``), packages through the same flat spec
when ``kernel_family`` is ``KERNEL_FAMILY_DIRECT_DEPTHWISE``. They serve pure
depthwise (``groups == C == K``) with one stride, one padding and no dilation,
take the direct-conv ABI (the same six leading arguments, then a shorter
problem block), use no LDS and no workspace, and launch over their own grid.
Their implicit-GEMM tuning fields hold fixed placeholders (``tile_k`` is 0, so
a forced ``tile_k`` of 64 or 128 never selects one). rocKE itself refuses any
forward direct shape without an odd filter and "same" padding, because the row
stream then writes wrong rows. :func:`_direct_error` additionally requires the
last input column to feed the last output column, which a rectangular filter
can break.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import ClassVar

from dispatch.grouped_convolution import (
    DEFAULT_LLVM_FLAVORS,
    ConvGroupedRequest,
    ConvInstanceSpec,
    launch_plan_for,
)

# The dispatcher's admission rule for one AOT identity (``_admits``) has no
# public per-identity entry point; it is imported so that "serves" here is the
# dispatcher's own verdict rather than a copy of it.
from dispatch.grouped_convolution import _admits as _dispatcher_admits
from kernels.common import conv_direct_grouped as _direct
from kernels.common import conv_direct_nongrouped as _nongrouped
from kernels.common import conv_implicit_gemm as _conv
from kernels.common.conv_abi import conv_args_signature, conv_direct_args_signature
from kernels.common.conv_args import MUL24_REDUCTION_LIMIT, ConvArgs
from kernels.common.conv_implicit_gemm_dgrad import fold_width
from kernels.conv.aot_jobs import _probe_problem as _aot_probe_problem
from kernels.conv.aot_jobs import job_for_identity, spec_launch_block_size
from kernels.conv.direct_aot_jobs import DirectCaps, direct_job_for_identity
from kernels.conv.direct_aot_jobs import probe_problem as _direct_probe_problem
from kernels.conv.direct_variants import (
    DIRECT_GROUPED_HALO,
    DIRECT_SPLIT_REDUCE,
    make_direct_spec,
    select_direct_kernel_builder,
    validate_direct_spec,
)
from kernels.conv.kernel_identity import KernelIdentity
from rocke.core.ir import KernelDef
from rocke.core.lower_llvm import LLVM_FLAVORS
from rocke.helpers.spec import require_bool
from kernels.common.launch_limits import HIP_GRID_YZ_MAX

_ARCH = "gfx950"
_INT32_MAX = (1 << 31) - 1
_MAX_GRID_DIM_Z = HIP_GRID_YZ_MAX
# rocKE's grid bounds for the direct kernels: every axis at most the y/z cap.
_MAX_GRID_DIM = HIP_GRID_YZ_MAX
_PACKAGED_PIPELINES = ("mem", "compv3", "compv4", "basic")

#: ``kernel_family`` values; the metadata field is also an integer engine knob.
KERNEL_FAMILY_IMPLICIT_GEMM = 0
KERNEL_FAMILY_DIRECT_DEPTHWISE = 1
#: ``direct_variant`` values: implicit GEMM carries "none"; ``std`` is
#: DirectDepthwiseSpec (one channel per lane, block_w output columns per block);
#: ``spatial`` is DirectDepthwiseSpatialSpec (groups < 64 channels and
#: 64 // groups output columns per wave).
DIRECT_VARIANT_NONE = "none"
DIRECT_VARIANT_STD = "std"
DIRECT_VARIANT_SPATIAL = "spatial"
_DIRECT_VARIANTS = (DIRECT_VARIANT_STD, DIRECT_VARIANT_SPATIAL)
_DIRECT_WAVE_SIZE = 64
_DIRECT_MAX_BLOCK_WAVES = 16
#: Implicit-GEMM fields a direct kernel does not read; each holds exactly this.
_DIRECT_PLACEHOLDERS = {
    "tile_m": 0,
    "tile_n": 0,
    "tile_k": 0,
    "warp_m": 0,
    "warp_n": 0,
    "warp_tile_m": 0,
    "warp_tile_n": 0,
    "warp_tile_k": 0,
    "wave_size": _DIRECT_WAVE_SIZE,
    "pipeline": "none",
    "epilogue": "none",
}
#: Family fields appended after the original 27; at these values an
#: implicit-GEMM spec hashes exactly as it did before they existed.
_FAMILY_DEFAULTS = {
    "kernel_family": KERNEL_FAMILY_IMPLICIT_GEMM,
    "direct_variant": DIRECT_VARIANT_NONE,
    "block_w": 0,
    "block_waves": 0,
}


@dataclass(frozen=True)
class Gfx950ConvFwdSpec:
    """Serializable problem and resolved tuning values for one packaged kernel.

    Direct construction is useful for descriptor hydration; the AOT-instance
    packaging and validators below use it for the build problem, while the
    kernel takes the runtime problem as AOT arguments (see
    :func:`conv_fwd_aot_serves`).

    The trailing family fields default to the implicit-GEMM family, so a spec
    serialized before they existed hydrates and hashes unchanged.
    """

    N: int
    Hi: int
    Wi: int
    C: int
    K: int
    Y: int
    X: int
    sH: int = 1
    sW: int = 1
    pH: int = 0
    pW: int = 0
    dH: int = 1
    dW: int = 1
    dtype: str = "fp16"
    layout: str = "NHWC"
    groups: int = 1
    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 64
    warp_m: int = 2
    warp_n: int = 2
    warp_tile_m: int = 32
    warp_tile_n: int = 32
    warp_tile_k: int = 16
    wave_size: int = 64
    pipeline: str = "mem"
    epilogue: str = "cshuffle"
    kernel_family: int = KERNEL_FAMILY_IMPLICIT_GEMM
    direct_variant: str = DIRECT_VARIANT_NONE
    block_w: int = 0
    block_waves: int = 0

    @property
    def is_direct(self) -> bool:
        return self.kernel_family == KERNEL_FAMILY_DIRECT_DEPTHWISE

    def _name_suffix(self) -> str:
        values = asdict(self)
        if not self.is_direct and all(
            values[name] == default for name, default in _FAMILY_DEFAULTS.items()
        ):
            # Existing implicit-GEMM symbols predate the family fields; leaving
            # them out at their defaults keeps every shipped symbol unchanged.
            for name in _FAMILY_DEFAULTS:
                del values[name]
        payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def to_problem(self) -> _conv.ConvProblem:
        """Reconstruct the original problem without dropping geometry fields."""
        return _conv.ConvProblem(
            N=self.N,
            Hi=self.Hi,
            Wi=self.Wi,
            C=self.C,
            K=self.K,
            Y=self.Y,
            X=self.X,
            sH=self.sH,
            sW=self.sW,
            pH=self.pH,
            pW=self.pW,
            dH=self.dH,
            dW=self.dW,
            groups=self.groups,
        )

    def to_instance_spec(self) -> _conv.ImplicitGemmConvSpec:
        """Reconstruct the original builder spec; optional fusion stays disabled."""
        if self.is_direct:
            raise ValueError("a direct depthwise spec has no implicit-GEMM instance")
        # ConvProblem.short() omits stride, padding and dilation, and the
        # original kernel name omits dtype. Hash every flat field so otherwise
        # identical shape/tile labels cannot collide in the packaged catalog.
        return _conv.ImplicitGemmConvSpec(
            problem=self.to_problem(),
            name=f"hkp_conv_fwd_gfx950_{self._name_suffix()}",
            data=_conv.ConvDataSpec(
                dtype_a=self.dtype,
                dtype_b=self.dtype,
                dtype_d=self.dtype,
                dtype_acc="fp32",
            ),
            tile_m=self.tile_m,
            tile_n=self.tile_n,
            tile_k=self.tile_k,
            warp_m=self.warp_m,
            warp_n=self.warp_n,
            warp_tile_m=self.warp_tile_m,
            warp_tile_n=self.warp_tile_n,
            warp_tile_k=self.warp_tile_k,
            wave_size=self.wave_size,
            pipeline=self.pipeline,
            epilogue=self.epilogue,
            groups=self.groups,
        )

    def to_direct_problem(self) -> _direct.DirectConvProblem:
        """The direct kernels' problem: one stride and one padding for H and W."""
        return _direct.DirectConvProblem(
            N=self.N,
            H=self.Hi,
            W=self.Wi,
            groups=self.groups,
            cpg=self.C // self.groups,
            kpg=self.K // self.groups,
            KH=self.Y,
            KW=self.X,
            PAD=self.pH,
            stride=self.sH,
            dtype=self.dtype,
        )

    def to_direct_spec(
        self,
    ) -> _direct.DirectDepthwiseSpec | _direct.DirectDepthwiseSpatialSpec:
        """Reconstruct the direct depthwise builder spec under a unique name."""
        if not self.is_direct:
            raise ValueError("an implicit-GEMM spec has no direct depthwise instance")
        # The direct kernels' own names omit the filter size, padding and
        # stride, so distinct kernels would share a symbol. Hash every field.
        name = f"hkp_conv_fwd_dw_gfx950_{self._name_suffix()}"
        if self.direct_variant == DIRECT_VARIANT_SPATIAL:
            return _direct.DirectDepthwiseSpatialSpec(
                problem=self.to_direct_problem(),
                name=name,
                block_waves=self.block_waves,
                wave_size=self.wave_size,
            )
        return _direct.DirectDepthwiseSpec(
            problem=self.to_direct_problem(),
            name=name,
            block_w=self.block_w,
            block_waves=self.block_waves,
            wave_size=self.wave_size,
        )

    def kernel_name(self) -> str:
        """The actual launch symbol emitted by the original builder."""
        if self.is_direct:
            return self.to_direct_spec().kernel_name()
        return self.to_instance_spec().kernel_name()

    def direct_block_w(self) -> int:
        """Output columns per direct workgroup; spatial derives it from groups."""
        if self.direct_variant == DIRECT_VARIANT_SPATIAL:
            return self.block_waves * (self.wave_size // self.groups)
        return self.block_w

    def grid(self) -> tuple[int, int, int]:
        """Grid in workgroups.

        Implicit GEMM: N-tiles over K/groups, M-tiles, groups. Direct std:
        ``(ceil(Wo/block_w), ceil(groups/(64*block_waves)), N)``. Direct
        spatial: ``(ceil(Wo/(block_waves*(64//groups))), 1, N)``. Both direct
        grids mirror ``benchmarks/common/benchmark_direct_conv.py``.
        """
        if not self.is_direct:
            return _conv.implicit_gemm_conv_grid(self.to_instance_spec())
        wo = self.to_direct_problem().Wo
        q_tiles = -(-wo // self.direct_block_w())
        if self.direct_variant == DIRECT_VARIANT_SPATIAL:
            return q_tiles, 1, self.N
        block_ch = self.block_waves * self.wave_size
        return q_tiles, -(-self.groups // block_ch), self.N

    def block(self) -> tuple[int, int, int]:
        if self.is_direct:
            return self.block_waves * self.wave_size, 1, 1
        return self.warp_m * self.warp_n * self.wave_size, 1, 1

    def _conv_args(self) -> ConvArgs:
        if self.is_direct:
            return ConvArgs.from_problem(self.to_direct_problem())
        return ConvArgs.from_problem(
            self.to_problem(), tile_m=self.tile_m, tile_n=self.tile_n
        )

    def launch_signature(self) -> list[dict]:
        """The kernel's launch signature in ``kernels.common.conv_abi`` order."""
        if self.is_direct:
            return conv_direct_args_signature(self.dtype)
        return conv_args_signature(self.dtype)

    def launch_values(
        self,
        a_ptr: int,
        b_ptr: int,
        d_ptr: int,
        a_bytes: int,
        b_bytes: int,
        d_bytes: int,
    ) -> dict[str, int]:
        """Every kernel argument, keyed by :meth:`launch_signature`'s names.

        Computed by rocKE's ``ConvArgs``, which checks the result against the ABI.
        """
        return self._conv_args().to_launch_values(
            a_ptr, b_ptr, d_ptr, a_bytes, b_bytes, d_bytes
        )


def _problem_error(
    spec: Gfx950ConvFwdSpec, *, decline_grouped_pointwise: bool = True
) -> str:
    """The packaged contract's problem checks; "" when accepted.

    A kernel is never built for a grouped pointwise problem (rocKE's pointwise
    shortcut ignores groups), so that is declined by default. A runtime problem
    passes ``decline_grouped_pointwise=False``: grouped binaries built against
    a non-pointwise problem compute it through their descriptors.
    """
    for name in ("N", "Hi", "Wi", "C", "K", "Y", "X", "sH", "sW", "dH", "dW"):
        value = getattr(spec, name)
        if type(value) is not int or not 0 < value <= _INT32_MAX:
            return f"{name} must be a positive signed 32-bit integer"
    for name in ("pH", "pW"):
        value = getattr(spec, name)
        if type(value) is not int or not 0 <= value <= _INT32_MAX:
            return f"{name} must be a nonnegative signed 32-bit integer"
    # Checked before to_problem(): ConvProblem raises on non-divisible channels,
    # and callers expect a declined reason rather than an exception.
    if type(spec.groups) is not int or not 0 < spec.groups <= _MAX_GRID_DIM_Z:
        return f"groups must be an integer in [1, {_MAX_GRID_DIM_Z}] (grid z)"
    if spec.C % spec.groups != 0:
        return f"C={spec.C} is not divisible by groups={spec.groups}"
    if spec.K % spec.groups != 0:
        return f"K={spec.K} is not divisible by groups={spec.groups}"
    if spec.layout != "NHWC":
        return "the packaged forward contract requires dense NHWC storage"
    if spec.dtype not in ("fp16", "bf16"):
        return "the packaged forward contract supports fp16 or bf16 only"
    # Mirrors the 2D ConvProblem.is_pointwise predicate. That flat shortcut
    # indexes A and D as per-group matrices with no group slab offset, so
    # grouped pointwise computes wrong results.
    pointwise = (
        spec.Y == spec.X == 1 and spec.sH == spec.sW == 1 and spec.pH == spec.pW == 0
    )
    if decline_grouped_pointwise and spec.groups > 1 and pointwise:
        return (
            "grouped pointwise convolution (1x1 filter, stride 1, no padding) "
            "is not supported: the kernel's pointwise shortcut ignores groups"
        )

    problem = spec.to_problem()
    for label, value in (
        ("padded height", spec.Hi + 2 * spec.pH),
        ("padded width", spec.Wi + 2 * spec.pW),
        ("effective filter height", spec.dH * (spec.Y - 1) + 1),
        ("effective filter width", spec.dW * (spec.X - 1) + 1),
    ):
        if value > _INT32_MAX:
            return f"{label} exceeds signed 32-bit descriptor arithmetic"
    if problem.Ho <= 0 or problem.Wo <= 0:
        return "convolution has nonpositive output spatial dimensions"
    for label, elements in (
        ("input", spec.N * spec.Hi * spec.Wi * spec.C),
        ("filter", spec.K * spec.Y * spec.X * (spec.C // spec.groups)),
        ("output", spec.N * problem.Ho * problem.Wo * spec.K),
    ):
        if elements * 2 > _INT32_MAX:
            return f"{label} byte count exceeds the signed 32-bit kernel ABI"
    return ""


def _direct_rows_covered(
    extent: int, padding: int, filter_size: int, stride: int
) -> bool:
    """Whether the direct kernels' input stream reaches the last output row.

    Both kernels stream ``extent + filter_size - 1`` input rows and flush
    output row ``p // stride`` for input row ``p < extent``, so the last row
    they write is ``(extent - 1) // stride``. Fewer output rows than that
    makes the runtime H loop write into the next image; more leaves rows
    unwritten. The same rule is applied to the width.
    """
    output = (extent + 2 * padding - filter_size) // stride + 1
    return (extent - 1) // stride == output - 1


def _direct_error(spec: Gfx950ConvFwdSpec) -> str:
    """Integration guard for the direct depthwise family; "" when accepted.

    Runs after :func:`_problem_error`, so geometry is already positive and
    byte counts fit the ABI. rocKE's own validators are not run on this path; the
    coverage rule here guards the width.
    """
    if not (spec.groups == spec.C == spec.K):
        return (
            "the direct depthwise family requires groups == C == K "
            f"(got groups={spec.groups}, C={spec.C}, K={spec.K})"
        )
    if spec.sH != spec.sW:
        return "the direct depthwise family requires sH == sW"
    if spec.pH != spec.pW:
        return "the direct depthwise family requires pH == pW"
    if spec.dH != 1 or spec.dW != 1:
        return "the direct depthwise family requires dH == dW == 1"
    for label, extent, filter_size in (
        ("height", spec.Hi, spec.Y),
        ("width", spec.Wi, spec.X),
    ):
        if not _direct_rows_covered(extent, spec.pH, filter_size, spec.sH):
            return (
                f"direct depthwise output {label} is not covered by its input "
                "stream: floor((in-1)/stride) must equal out-1 (rocKE writes "
                "wrong rows otherwise)"
            )
    for name, value in _DIRECT_PLACEHOLDERS.items():
        actual = getattr(spec, name)
        if actual != value or type(actual) is not type(value):
            return (
                f"a direct depthwise spec must set {name} to {value!r}, got {actual!r}"
            )
    if spec.direct_variant not in _DIRECT_VARIANTS:
        return (
            f"direct_variant must be one of {_DIRECT_VARIANTS} for the direct "
            f"depthwise family, got {spec.direct_variant!r}"
        )
    if (
        type(spec.block_waves) is not int
        or not 1 <= spec.block_waves <= _DIRECT_MAX_BLOCK_WAVES
    ):
        return f"block_waves must be an integer in [1, {_DIRECT_MAX_BLOCK_WAVES}]"
    if spec.direct_variant == DIRECT_VARIANT_SPATIAL:
        if spec.groups >= _DIRECT_WAVE_SIZE:
            return (
                f"the spatial direct variant requires groups < {_DIRECT_WAVE_SIZE}, "
                f"got {spec.groups}"
            )
        if type(spec.block_w) is not int or spec.block_w != 0:
            return "the spatial direct variant derives block_w; it must be 0"
    elif type(spec.block_w) is not int or not 0 < spec.block_w <= _INT32_MAX:
        return "block_w must be a positive signed 32-bit integer"
    for axis, extent in zip("xyz", spec.grid()):
        if extent > _MAX_GRID_DIM:
            return f"direct grid {axis} = {extent} exceeds {_MAX_GRID_DIM}"
    return ""


def _base_spec_for_request(
    request: ConvGroupedRequest,
    *,
    decline_grouped_pointwise: bool = True,
    arches: tuple[str, ...] = (_ARCH,),
) -> Gfx950ConvFwdSpec:
    """The request's problem fields under the packaged contract's request checks;
    the request's arch must be one of ``arches``."""
    if not isinstance(request, ConvGroupedRequest):
        raise TypeError("expected ConvGroupedRequest")
    if request.arch not in arches:
        if len(arches) == 1:
            raise ValueError(f"this adapter requires arch={arches[0]}")
        raise ValueError(f"this adapter requires arch in {list(arches)}")
    if request.direction != "fwd":
        raise ValueError("the packaged contract supports forward convolution only")
    if any(
        value is not None
        for value in (
            request.Di,
            request.Z,
            request.stride_d,
            request.pad_d,
            request.dilation_d,
        )
    ):
        raise ValueError("the packaged forward contract supports 2D convolution only")
    base = Gfx950ConvFwdSpec(
        N=request.N,
        Hi=request.Hi,
        Wi=request.Wi,
        C=request.C,
        K=request.K,
        Y=request.Y,
        X=request.X,
        sH=request.stride_h,
        sW=request.stride_w,
        pH=request.pad_h,
        pW=request.pad_w,
        dH=request.dilation_h,
        dW=request.dilation_w,
        groups=request.G,
        dtype=request.dtype,
        layout=request.layout,
    )
    error = _problem_error(base, decline_grouped_pointwise=decline_grouped_pointwise)
    if error:
        raise ValueError(error)
    return base


# ---------------------------------------------------------------------------
# What a packaged binary computes at runtime
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gfx950ConvFwdCapabilities:
    """What a packaged binary keeps from the problem it was built for.

    Implicit GEMM: ``load_width`` (A and B, along C/groups), ``store_width``
    (the cshuffle store along K/groups; 1 for the scalar default epilogue),
    and the ``pointwise`` and ``grouped`` code paths. Direct depthwise: the
    compiled filter, stride and padding; batch, image and group count are
    kernel arguments for both variants.
    """

    load_width: int = 0
    store_width: int = 0
    pointwise: bool = False
    grouped: bool = False
    filter_hw: tuple[int, int] = (0, 0)
    stride_hw: tuple[int, int] = (0, 0)
    pad_hw: tuple[int, int] = (0, 0)


def _direct_serves(
    caps: Gfx950ConvFwdCapabilities, runtime: Gfx950ConvFwdSpec
) -> tuple[bool, str]:
    """Whether a direct depthwise binary with ``caps`` computes ``runtime``: the
    runtime problem on the binary's direct tuning, which already passed the problem
    checks. It must pass the direct guard and have the compiled filter, stride and
    padding (the guard already pins dilation to 1).

    Used by :func:`conv_fwd_aot_serves`.
    """
    error = _direct_error(runtime)
    if error:
        return False, error
    for label, baked, actual in (
        ("filter", caps.filter_hw, (runtime.Y, runtime.X)),
        ("stride", caps.stride_hw, (runtime.sH, runtime.sW)),
        ("padding", caps.pad_hw, (runtime.pH, runtime.pW)),
    ):
        if baked != actual:
            return (
                False,
                f"direct kernel compiled for {label} {baked}, problem has {actual}",
            )
    return True, "ok"


# ---------------------------------------------------------------------------
# Shape-generic AOT instances
# ---------------------------------------------------------------------------
#
# rocKE's AOT conv kernels take the problem as kernel arguments, so one binary
# serves every problem its build-time capabilities admit. An instance is one
# forward rocKE ``KernelIdentity`` (``kernels/conv/kernel_identity.py``):
# tuning and capability fields, no problem extents. Two families are packaged:
# the implicit-GEMM identities of the AOT sweep (``kernels/conv/aot_jobs.py``)
# and the forward identities of the direct sweep
# (``kernels/conv/direct_aot_jobs.py``), one direct variant per direct
# algorithm (``AOT_DIRECT_ALGORITHMS``). ``instance_id`` is the identity's
# ``stable_hash()``.
#
# Everything rocKE decides is delegated to rocKE: an instance is built from the
# job the sweep builds its identity from (``job_for_identity``,
# ``direct_job_for_identity``), it serves what the grouped-convolution
# dispatcher admits for that identity, and it launches with the dispatcher's
# launch plan. This module adds only the packaged contract: which identities
# the native launch models (:func:`gfx950_conv_fwd_aot_spec_for_identity`
# refuses the others with a reason) and the launch bounds the native pack
# enforces on top of rocKE's.

#: Vector widths rocKE's AOT sweep builds (``CACHE_VECS``).
_AOT_VECTOR_WIDTHS = (1, 2, 4, 8)
#: Pipelines with the packaged launch (see ``_PACKAGED_PIPELINES``).
_AOT_PIPELINES = _PACKAGED_PIPELINES
#: ``KernelIdentity.stable_hash()`` is a SHA-1 hex digest.
_AOT_INSTANCE_ID_LENGTH = 40
#: The implicit-GEMM fields of a direct instance hold exactly what the direct
#: sweep writes into a direct identity (``direct_aot_jobs._identity``).
_AOT_DIRECT_PLACEHOLDERS = {
    "tile_m": 0,
    "tile_n": 0,
    "tile_k": 0,
    "warp_m": 0,
    "warp_n": 0,
    "warp_tile_m": 0,
    "warp_tile_n": 0,
    "warp_tile_k": 0,
    "pipeline": "direct",
    "epilogue": "direct",
    "vector_size_a": 0,
    "vector_size_b": 0,
    "vector_size_c": 0,
    "unroll_k": 0,
    "async_dma": 0,
    "async_chunk_a": 0,
    "async_chunk_b": 0,
    "grouped": 0,
}

# The direct variants only the AOT engine packages.
#: DirectDepthwiseTiledSpec: an output-stationary block_h x block_w tile per block.
DIRECT_VARIANT_TILED = "tiled"
#: DirectDepthwiseColSpec: the filter-column loop outermost; it bounds its rows by
#: the runtime Ho, so it also serves "valid" padding.
DIRECT_VARIANT_COL = "col"
#: DirectConvSpec: cpg == kpg in {4, 8, 16, 32}, one wave per group.
DIRECT_VARIANT_GROUPED = "grouped"
#: DirectNongroupedConvSpec: groups == 1, C and K runtime. With ``split_c`` > 1
#: it writes fp32 partial sums into a workspace and ``direct_split_reduce`` folds
#: them into the output (two launches).
DIRECT_VARIANT_NONGROUPED = "nongrouped"
#: DirectNongroupedConvSpec with ``grouped=True``: groups > 1, the per-group
#: channel counts runtime, ``group_merge`` groups per workgroup.
DIRECT_VARIANT_GROUPED_HALO = "grouped_halo"
#: DirectDepthwiseDgradWindowedSpec(fwd=True): the windowed dgrad kernel's
#: Toeplitz MFMA form run forward on the rotated filter -- depthwise or
#: grouped (cpg = kpg, 8..64 channels), stride 1 or 2.
DIRECT_VARIANT_WIN = "win"
#: Each forward algorithm of ``direct_aot_jobs.DIRECT_CAPABILITIES`` the packaged
#: launch runs, and the ``direct_variant`` an instance of it carries.
AOT_DIRECT_ALGORITHMS = {
    "direct_depthwise": DIRECT_VARIANT_STD,
    "direct_depthwise_spatial": DIRECT_VARIANT_SPATIAL,
    "direct_depthwise_tiled": DIRECT_VARIANT_TILED,
    "direct_depthwise_col": DIRECT_VARIANT_COL,
    "direct_grouped": DIRECT_VARIANT_GROUPED,
    "direct_nongrouped": DIRECT_VARIANT_NONGROUPED,
    DIRECT_GROUPED_HALO: DIRECT_VARIANT_GROUPED_HALO,
    "direct_depthwise_win": DIRECT_VARIANT_WIN,
}
#: The variants built from DirectNongroupedConvSpec: C and K (per group) are
#: runtime, so they bake no channel counts and compute dilated problems.
_AOT_HALO_VARIANTS = (DIRECT_VARIANT_NONGROUPED, DIRECT_VARIANT_GROUPED_HALO)
_AOT_DIRECT_VARIANTS = tuple(AOT_DIRECT_ALGORITHMS.values())
_AOT_ALGORITHM_OF_VARIANT = {v: a for a, v in AOT_DIRECT_ALGORITHMS.items()}
#: The block knobs after ``block_w``/``block_waves`` and the value each holds
#: where its variant does not use it (the KMD default). ``cpg``/``kpg`` are the
#: grouped kernel's compiled channel counts, ``block_h`` also its row tile;
#: ``tile_k_out`` is DirectNongroupedConvSpec.tile_k (output channels per
#: block), renamed so it cannot be the implicit-GEMM ``tile_k``. ``iglp`` -1
#: and ``waves_per_eu`` 0 stand for rocKE's ``None``. ``group_merge`` is the
#: grouped LDS-halo kernel's groups per workgroup (an implicit-GEMM instance
#: carries its own merge degree in the same field), ``split_c`` the non-grouped
#: kernel's channel split.
_AOT_DIRECT_KNOB_DEFAULTS = {
    "block_h": 0,
    "unroll_rows": 0,
    "block_q": 0,
    "block_groups": 0,
    "double_buffer": 0,
    "cpg": 0,
    "kpg": 0,
    "tile_h": 0,
    "tile_w": 0,
    "tile_k_out": 0,
    "ck": 0,
    "waves_m": 0,
    "waves_n": 0,
    "atom": "none",
    "swizzle_wgm": 0,
    "iglp": -1,
    "waves_per_eu": 0,
    "group_merge": 1,
    "split_c": 1,
    "prefetch_rows": 0,
    "w_fold": 0,
}
#: Per variant, the direct identity's knob keys (``KernelIdentity.knobs``) and
#: the instance field each one is carried in.
AOT_DIRECT_KNOBS = {
    DIRECT_VARIANT_STD: {"block_w": "block_w", "block_waves": "block_waves"},
    DIRECT_VARIANT_SPATIAL: {"block_waves": "block_waves"},
    DIRECT_VARIANT_TILED: {
        "block_w": "block_w",
        "block_h": "block_h",
        "block_waves": "block_waves",
        "unroll_rows": "unroll_rows",
    },
    DIRECT_VARIANT_COL: {
        "block_w": "block_w",
        "block_h": "block_h",
        "block_waves": "block_waves",
    },
    DIRECT_VARIANT_GROUPED: {
        "block_q": "block_q",
        "block_groups": "block_groups",
        "double_buffer": "double_buffer",
    },
    DIRECT_VARIANT_NONGROUPED: {
        "tile_h": "tile_h",
        "tile_w": "tile_w",
        "tile_k": "tile_k_out",
        "ck": "ck",
        "waves_m": "waves_m",
        "waves_n": "waves_n",
        "atom": "atom",
        "swizzle_wgm": "swizzle_wgm",
        "iglp": "iglp",
        "waves_per_eu": "waves_per_eu",
    },
    DIRECT_VARIANT_GROUPED_HALO: {
        "tile_h": "tile_h",
        "tile_w": "tile_w",
        "tile_k": "tile_k_out",
        "ck": "ck",
        "waves_m": "waves_m",
        "waves_n": "waves_n",
        "atom": "atom",
        "swizzle_wgm": "swizzle_wgm",
        "iglp": "iglp",
        "waves_per_eu": "waves_per_eu",
        "group_merge": "group_merge",
    },
    DIRECT_VARIANT_WIN: {
        "block_h": "block_h",
        "block_waves": "block_waves",
        "prefetch_rows": "prefetch_rows",
        "w_fold": "w_fold",
    },
}
#: Knobs a variant's identity always spells with one value, which no field
#: carries: the grouped LDS-halo kernel is DirectNongroupedConvSpec(grouped=True).
_AOT_DIRECT_CONSTANT_KNOBS = {DIRECT_VARIANT_GROUPED_HALO: {"grouped": True}}
#: Knobs a variant's identity spells only off their default, the field that
#: carries each and that default: the direct sweep writes ``split_c`` into a
#: non-grouped identity only for a split-C kernel.
_AOT_DIRECT_OPTIONAL_KNOBS = {DIRECT_VARIANT_NONGROUPED: {"split_c": ("split_c", 1)}}
#: Fields a variant states beyond its knobs: the grouped kernel's compiled
#: channel counts and its row tile, which the direct sweep leaves at
#: DirectConvSpec's default (see :func:`aot_direct_grouped_block_h`), and the
#: non-grouped kernel's split degree.
_AOT_DIRECT_EXTRA_FIELDS = {
    DIRECT_VARIANT_GROUPED: ("cpg", "kpg", "block_h"),
    DIRECT_VARIANT_NONGROUPED: ("split_c",),
    DIRECT_VARIANT_WIN: ("cpg", "kpg"),
}
#: Knobs rocKE spells as a bool, and as None: the descriptor holds an int.
_AOT_DIRECT_BOOL_KNOBS = ("unroll_rows", "double_buffer")
_AOT_DIRECT_NONE_KNOBS = {"iglp": -1, "waves_per_eu": 0}
#: Direct fields appended after the implicit-GEMM ones. An implicit-GEMM
#: instance leaves each at this value (the KMD default), so its descriptor and
#: spec stay as they were before the direct family existed; a direct instance
#: leaves the knobs its variant does not use at it.
_AOT_FAMILY_DEFAULTS = {
    "kernel_family": KERNEL_FAMILY_IMPLICIT_GEMM,
    "direct_variant": DIRECT_VARIANT_NONE,
    "filter_h": 0,
    "filter_w": 0,
    "stride_h": 0,
    "stride_w": 0,
    "pad_h": 0,
    "pad_w": 0,
    "dilation_h": 0,
    "dilation_w": 0,
    "block_w": 0,
    "block_waves": 0,
    **_AOT_DIRECT_KNOB_DEFAULTS,
}
#: Every axis of a direct grid but the non-grouped kernel's flat one is held to
#: this, as for std and spatial (``_MAX_GRID_DIM``). The non-grouped kernel
#: decodes a flat 1-D block id in i32, and a dispatch's x extent in work-items
#: is 32-bit.
_AOT_NONGROUPED_MAX_GRID_X = _INT32_MAX
_AOT_MAX_DISPATCH_ITEMS = (1 << 32) - 1

#: Implicit-GEMM identity fields an instance carries (the identity's own value).
#: Every other field of a forward implicit-GEMM identity must hold its
#: ``KernelIdentity`` default: it selects code the packaged launch does not model.
AOT_IMPLICIT_GEMM_CARRIED = (
    "tile_m",
    "tile_n",
    "tile_k",
    "warp_m",
    "warp_n",
    "warp_tile_m",
    "warp_tile_n",
    "warp_tile_k",
    "wave_size",
    "pipeline",
    "epilogue",
    "vector_size_a",
    "vector_size_b",
    "vector_size_c",
    "unroll_k",
    "async_dma",
    "async_chunk_a",
    "async_chunk_b",
    "grouped",
)
#: Identity fields every instance states but no instance field carries.
_AOT_IDENTITY_KEYS = (
    "arch",
    "direction",
    "algorithm",
    "dtype_a",
    "dtype_b",
    "dtype_d",
    "llvm_flavor",
)
#: ``KernelIdentity`` fields with a plain default and that default.
_IDENTITY_DEFAULTS = {
    f.name: f.default
    for f in dataclasses.fields(KernelIdentity)
    if f.default is not dataclasses.MISSING
}

#: The split-C fold (``direction`` ``direct_fwd_helper``) is not an instance:
#: it ships as the second launch of each split-C non-grouped instance.
AOT_REFUSED_SPLIT_REDUCE = (
    "'direct_split_reduce' is not packaged as an instance: it is the second "
    "launch of a split-C non-grouped instance, not a convolution"
)

# The gfx1250 direct variants: rocKE's wave32 WMMA forward pipelines, the
# Toeplitz WMMA depthwise kernel, and the four VALU depthwise kernels of gfx950.
#: DwFwdWmmaSpec: Toeplitz WMMA depthwise (one-hot weights x 8 channels).
DIRECT_VARIANT_DW_WMMA = "dw_wmma"
#: DirectFwdWmmaSpec: dense and grouped WMMA + TDM forward.
DIRECT_VARIANT_WMMA = "wmma"
#: The tiny-channel WMMA forms: C <= 4 stems and K <= 8 layers.
DIRECT_VARIANT_SMALLC_WMMA = "smallc_wmma"
DIRECT_VARIANT_SMALLK_WMMA = "smallk_wmma"
#: FwdGstreamWmmaSpec: grouped WMMA forward for 8..64 channels per group.
DIRECT_VARIANT_GSTREAM_WMMA = "gstream_wmma"
#: DirectFwdTapOuterSpec: large dilations, taps as shifted 1x1 GEMMs.
DIRECT_VARIANT_TAPOUTER_WMMA = "tapouter_wmma"
#: Each forward algorithm of gfx1250's direct sweep the packaged launch runs,
#: and the ``direct_variant`` an instance of it carries.
GFX1250_DIRECT_ALGORITHMS = {
    "direct_depthwise": DIRECT_VARIANT_STD,
    "direct_depthwise_spatial": DIRECT_VARIANT_SPATIAL,
    "direct_depthwise_tiled": DIRECT_VARIANT_TILED,
    "direct_depthwise_col": DIRECT_VARIANT_COL,
    "direct_dw_fwd_wmma": DIRECT_VARIANT_DW_WMMA,
    "direct_fwd_wmma": DIRECT_VARIANT_WMMA,
    "direct_fwd_smallc_wmma": DIRECT_VARIANT_SMALLC_WMMA,
    "direct_fwd_smallk_wmma": DIRECT_VARIANT_SMALLK_WMMA,
    "direct_fwd_gstream_wmma": DIRECT_VARIANT_GSTREAM_WMMA,
    "direct_fwd_tapouter_wmma": DIRECT_VARIANT_TAPOUTER_WMMA,
}
#: The WMMA pipelines' common knobs. ``tile_n`` (output-channel tiles per wave)
#: is carried in ``tile_n_out``, so it cannot be the implicit-GEMM ``tile_n``.
_GFX1250_WMMA_KNOBS = {
    "ck": "ck",
    "stages": "stages",
    "tile_w": "tile_w",
    "tiles_k": "tiles_k",
    "tiles_p": "tiles_p",
    "waves_k": "waves_k",
    "waves_p": "waves_p",
    "prefetch": "prefetch",
}
#: Per gfx1250 variant, the direct identity's knob keys and the instance field
#: each one is carried in. Every one is optional: rocKE's grid writes a knob
#: only where the kernel uses it off its default, so the field holds its
#: absent value (:data:`_GFX1250_ABSENT`) where the identity leaves it out.
GFX1250_DIRECT_KNOBS = {
    DIRECT_VARIANT_STD: {
        "block_w": "block_w",
        "block_waves": "block_waves",
        "cpl": "cpl",
    },
    DIRECT_VARIANT_SPATIAL: {"block_waves": "block_waves"},
    DIRECT_VARIANT_TILED: {
        "block_w": "block_w",
        "block_h": "block_h",
        "block_waves": "block_waves",
        "cpl": "cpl",
        "unroll_rows": "unroll_rows",
    },
    DIRECT_VARIANT_COL: {
        "block_w": "block_w",
        "block_h": "block_h",
        "block_waves": "block_waves",
        "max_live_f32": "max_live_f32",
    },
    DIRECT_VARIANT_DW_WMMA: {
        "block_h": "block_h",
        "block_waves": "block_waves",
        "prefetch_rows": "prefetch_rows",
        "w_fold": "w_fold",
    },
    DIRECT_VARIANT_WMMA: {
        **_GFX1250_WMMA_KNOBS,
        "tile_n": "tile_n_out",
        "pack_groups": "pack_groups",
        "pp_group": "pp_group",
        "sched": "sched",
        "split_barrier": "split_barrier",
        "wave_epilogue": "wave_epilogue",
        "phase_split": "phase_split",
        "row_ring": "row_ring",
        "tap_ring": "tap_ring",
        "pingpong": "pingpong",
        "tap_reuse": "tap_reuse",
        "tap_shift": "tap_shift",
        "strided_view": "strided_view",
        "fold_n": "fold_n",
        "poly_view": "poly_view",
    },
    DIRECT_VARIANT_GSTREAM_WMMA: {
        **_GFX1250_WMMA_KNOBS,
        "walk": "walk",
        "pf_depth": "pf_depth",
        "sched": "sched",
        "phase_split": "phase_split",
    },
    DIRECT_VARIANT_TAPOUTER_WMMA: {**_GFX1250_WMMA_KNOBS, "tdm_split": "tdm_split"},
    DIRECT_VARIANT_SMALLC_WMMA: {
        **_GFX1250_WMMA_KNOBS,
        "out_h": "out_h",
        "out_w": "out_w",
        "tiles_per_block": "tiles_per_block",
        "tdm_store": "tdm_store",
    },
    DIRECT_VARIANT_SMALLK_WMMA: {
        **_GFX1250_WMMA_KNOBS,
        "out_h": "out_h",
        "out_w": "out_w",
        "tiles_c": "tiles_c",
        "waves_c": "waves_c",
        "sched": "sched",
    },
}
#: The gfx1250 fields rocKE spells as a bool: 0 when the identity leaves the
#: knob out, 1 for ``True`` and 2 for ``False`` (an identity may state it), so
#: no value of the field stands for two identities. (gfx950's ``unroll_rows``,
#: which its grid always states, is 0 or 1.)
_GFX1250_BOOL_FIELDS = (
    "unroll_rows",
    "prefetch",
    "split_barrier",
    "wave_epilogue",
    "phase_split",
    "row_ring",
    "tap_ring",
    "pingpong",
    "tap_reuse",
    "tap_shift",
    "strided_view",
    "fold_n",
    "poly_view",
    "tdm_store",
)
_GFX1250_TRUE, _GFX1250_FALSE = 1, 2
_GFX1250_STRING_FIELDS = ("sched",)
#: Fields the gfx1250 spec adds to the gfx950 one; the value each holds where
#: its variant does not use it or the identity leaves the knob out (the KMD
#: default). Every rocKE int knob of these pipelines is positive, so 0 is free
#: to mean absent.
_GFX1250_KNOB_DEFAULTS = {
    "stages": 0,
    "tiles_k": 0,
    "tiles_p": 0,
    "waves_k": 0,
    "waves_p": 0,
    "prefetch": 0,
    "tile_n_out": 0,
    "pack_groups": 0,
    "pp_group": 0,
    "sched": "none",
    "split_barrier": 0,
    "wave_epilogue": 0,
    "phase_split": 0,
    "row_ring": 0,
    "tap_ring": 0,
    "pingpong": 0,
    "tap_reuse": 0,
    "tap_shift": 0,
    "strided_view": 0,
    "fold_n": 0,
    "poly_view": 0,
    "walk": 0,
    "pf_depth": 0,
    "tdm_split": 0,
    "out_h": 0,
    "out_w": 0,
    "tiles_per_block": 0,
    "tdm_store": 0,
    "tiles_c": 0,
    "waves_c": 0,
    "cpl": 0,
    "max_live_f32": 0,
}
#: A gfx1250 field's absent value: the gfx950 knobs it shares keep their
#: :data:`_AOT_FAMILY_DEFAULTS` value (``unroll_rows`` 0, the bools' absent value).
_GFX1250_ABSENT = {
    "block_w": 0,
    "block_waves": 0,
    **_AOT_DIRECT_KNOB_DEFAULTS,
    **_GFX1250_KNOB_DEFAULTS,
}
#: The gfx1250 variants whose compiled ``cpg``/``kpg`` the identity records
#: (0 where that count is runtime); the VALU and Toeplitz depthwise kernels
#: compile 1 and 1.
_GFX1250_RECORDED_CAPS = (
    DIRECT_VARIANT_WMMA,
    DIRECT_VARIANT_SMALLC_WMMA,
    DIRECT_VARIANT_SMALLK_WMMA,
    DIRECT_VARIANT_GSTREAM_WMMA,
    DIRECT_VARIANT_TAPOUTER_WMMA,
)


@dataclass(frozen=True)
class ConvFwdAotTarget:
    """One architecture's AOT-instance engine and what its sweeps build.

    ``direct_algorithms`` maps each direct algorithm with a packaged launch to
    the ``direct_variant`` its instances carry, ``direct_knobs`` each variant's
    knob keys to their fields. The direct contract itself lives in each target's
    spec class: gfx950's is square filters, one stride and one padding, required
    knobs, and std and spatial instances on the exact-shape engine's direct rule
    (:func:`_direct_serves`); on gfx1250 the WMMA pipelines compile per-axis
    geometry, every knob is optional (:data:`_GFX1250_ABSENT`), and every direct
    instance serves what the dispatcher admits.
    """

    arch: str
    engine: str
    wave_size: int
    #: The LLVM flavor the catalog's instances were swept, hashed and measured under
    #: (the dispatcher's ``DEFAULT_LLVM_FLAVORS`` entry of the arch); an instance's
    #: identity is spelled with it when no flavor reproduces its ``instance_id``.
    llvm_flavor: str
    pipelines: tuple[str, ...]
    direct_algorithms: dict
    direct_knobs: dict
    #: The value each field after the implicit-GEMM ones holds where unused.
    family_defaults: dict
    #: Whether the engine's widest-vector policy reads the width-folded channel run
    #: of the problem its implicit-GEMM instances run (the dispatcher's
    #: ``_gemm_problem``, :func:`conv_fwd_aot_runtime_candidates`); the native pack's
    #: candidate filter mirrors it per engine.
    width_folded_selection: bool = False

    def algorithm_of_variant(self, variant: str) -> str:
        for algorithm, value in self.direct_algorithms.items():
            if value == variant:
                return algorithm
        raise KeyError(variant)


def aot_direct_grouped_block_h() -> int:
    """The row tile a grouped direct instance compiles: DirectConvSpec's default,
    since the direct sweep's grouped grid does not vary it."""
    return _direct.DirectConvSpec.__dataclass_fields__["block_h"].default


def aot_direct_fields_from_knobs(variant: str, knobs: dict, arch: str = _ARCH) -> dict:
    """The instance fields a direct identity's ``knobs`` of ``variant`` set.

    Raises ``ValueError`` when the keys are not exactly the variant's (its
    optional knobs may be absent), a constant knob holds another value, or a
    knob rocKE spells as a bool is not exactly a bool. On gfx1250 every knob is
    optional (:func:`_gfx1250_fields_from_knobs`).
    """
    spec_class = SPEC_CLASSES.get(arch)
    if spec_class is None:
        raise ValueError(f"no forward AOT engine for arch {arch!r}")
    return spec_class.fields_from_knobs(variant, knobs)


def _gfx950_fields_from_knobs(variant: str, knobs: dict) -> dict:
    """gfx950's knob contract: exactly the variant's keys (see
    :func:`aot_direct_fields_from_knobs`)."""
    mapping = AOT_DIRECT_KNOBS[variant]
    constants = _AOT_DIRECT_CONSTANT_KNOBS.get(variant, {})
    optional = _AOT_DIRECT_OPTIONAL_KNOBS.get(variant, {})
    keys = set(knobs) - set(optional)
    if keys != set(mapping) | set(constants):
        raise ValueError(
            f"knobs {sorted(knobs)} are not {sorted(set(mapping) | set(constants))}"
            + (f" (optional: {sorted(optional)})" if optional else "")
        )
    for key, value in constants.items():
        if knobs[key] != value or type(knobs[key]) is not type(value):
            raise ValueError(f"knob {key} must be {value!r}, got {knobs[key]!r}")
    values = {}
    for key, field_name in mapping.items():
        value = knobs[key]
        if field_name in _AOT_DIRECT_NONE_KNOBS and value is None:
            value = _AOT_DIRECT_NONE_KNOBS[field_name]
        elif field_name in _AOT_DIRECT_BOOL_KNOBS:
            require_bool(key, value, what="aot_direct_fields_from_knobs")
            value = int(value)
        values[field_name] = value
    for key, (field_name, default) in optional.items():
        values[field_name] = knobs.get(key, default)
    return values


def _gfx1250_fields_from_knobs(variant: str, knobs: dict) -> dict:
    """The fields a gfx1250 direct identity's ``knobs`` set: every field of the
    variant, at its absent value (:data:`_GFX1250_ABSENT`) for a knob the
    identity leaves out. ``ValueError`` for a key the variant does not take or a
    value of the wrong kind (a bool, a non-empty string, a positive int)."""
    mapping = GFX1250_DIRECT_KNOBS[variant]
    unknown = sorted(set(knobs) - set(mapping))
    if unknown:
        raise ValueError(
            f"knobs {unknown} are not the {variant} variant's (it takes {sorted(mapping)})"
        )
    values = {name: _GFX1250_ABSENT[name] for name in mapping.values()}
    for key, value in knobs.items():
        field_name = mapping[key]
        if field_name in _GFX1250_BOOL_FIELDS:
            if type(value) is not bool:
                raise ValueError(f"knob {key} must be a bool, got {value!r}")
            value = _GFX1250_TRUE if value else _GFX1250_FALSE
        elif field_name in _GFX1250_STRING_FIELDS:
            if type(value) is not str or value in ("", _GFX1250_ABSENT[field_name]):
                raise ValueError(f"knob {key} must be a name, got {value!r}")
        elif type(value) is not int or not 0 < value <= _INT32_MAX:
            raise ValueError(f"knob {key} must be a positive integer, got {value!r}")
        values[field_name] = value
    return values


def _gfx950_recorded_fields(identity: KernelIdentity, variant: str) -> dict:
    """The channel counts (and row tile) gfx950's grouped and windowed variants record."""
    if variant == DIRECT_VARIANT_GROUPED:
        return {
            "cpg": identity.cpg,
            "kpg": identity.kpg,
            "block_h": aot_direct_grouped_block_h(),
        }
    if variant == DIRECT_VARIANT_WIN:
        return {"cpg": identity.cpg, "kpg": identity.kpg}
    return {}


def _gfx1250_recorded_fields(identity: KernelIdentity, variant: str) -> dict:
    """The channel counts gfx1250's capped variants record."""
    if variant in _GFX1250_RECORDED_CAPS:
        return {"cpg": identity.cpg, "kpg": identity.kpg}
    return {}


TARGETS = {
    "gfx950": ConvFwdAotTarget(
        arch="gfx950",
        engine="hipkernel:Gfx950ConvFwdAot",
        wave_size=_DIRECT_WAVE_SIZE,
        llvm_flavor=DEFAULT_LLVM_FLAVORS["gfx950"],
        pipelines=_AOT_PIPELINES,
        direct_algorithms=AOT_DIRECT_ALGORITHMS,
        direct_knobs=AOT_DIRECT_KNOBS,
        family_defaults=_AOT_FAMILY_DEFAULTS,
        width_folded_selection=True,
    ),
    "gfx942": ConvFwdAotTarget(
        arch="gfx942",
        engine="hipkernel:Gfx942ConvFwdAot",
        wave_size=_DIRECT_WAVE_SIZE,
        llvm_flavor=DEFAULT_LLVM_FLAVORS["gfx942"],
        pipelines=_AOT_PIPELINES,
        # gfx950's direct algorithms except the windowed depthwise, whose Toeplitz form
        # is the 16x16x32 MFMA gfx942 does not have (its direct sweep builds none);
        # its instances leave every other gfx950-only instruction (16x16x32 and
        # 32x32x16 MFMA atoms, ds_read_tr) off.
        direct_algorithms={
            algorithm: variant
            for algorithm, variant in AOT_DIRECT_ALGORITHMS.items()
            if algorithm != "direct_depthwise_win"
        },
        direct_knobs=AOT_DIRECT_KNOBS,
        family_defaults=_AOT_FAMILY_DEFAULTS,
        width_folded_selection=True,
    ),
    "gfx1250": ConvFwdAotTarget(
        arch="gfx1250",
        engine="hipkernel:Gfx1250ConvFwdAot",
        wave_size=32,
        llvm_flavor=DEFAULT_LLVM_FLAVORS["gfx1250"],
        # wavelet adds load waves to the workgroup (spec_launch_block_size).
        pipelines=("mem", "wavelet"),
        direct_algorithms=GFX1250_DIRECT_ALGORITHMS,
        direct_knobs=GFX1250_DIRECT_KNOBS,
        family_defaults={**_AOT_FAMILY_DEFAULTS, **_GFX1250_KNOB_DEFAULTS},
    ),
}


def aot_direct_instance_fields(identity: KernelIdentity) -> dict:
    """The direct fields of the instance packaged from a forward direct identity.

    Reads the identity's ``algorithm``, compiled filter, stride, padding,
    dilation and channel counts, and ``knobs`` JSON. Raises ``ValueError`` for
    an algorithm without a packaged launch or knobs that are not exactly its
    variant's. The caller states the placeholders (``_AOT_DIRECT_PLACEHOLDERS``)
    and checks the result with :func:`supports_conv_fwd_aot`.
    """
    target = TARGETS.get(identity.arch)
    if target is None:
        raise ValueError(f"no forward AOT engine for arch {identity.arch!r}")
    variant = target.direct_algorithms.get(identity.algorithm)
    if variant is None:
        raise ValueError(
            f"direct algorithm {identity.algorithm!r} has no packaged launch "
            f"(supported: {sorted(target.direct_algorithms)})"
        )
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    fields_ = {
        "kernel_family": KERNEL_FAMILY_DIRECT_DEPTHWISE,
        "direct_variant": variant,
        "filter_h": identity.filter_h,
        "filter_w": identity.filter_w,
        "stride_h": identity.stride_h,
        "stride_w": identity.stride_w,
        "pad_h": identity.pad_h,
        "pad_w": identity.pad_w,
        "dilation_h": identity.dilation_h,
        "dilation_w": identity.dilation_w,
    }
    fields_.update(aot_direct_fields_from_knobs(variant, knobs, target.arch))
    fields_.update(SPEC_CLASSES[identity.arch].recorded_fields(identity, variant))
    return fields_


@dataclass(frozen=True)
class ConvFwdAotSpec:
    """One shape-generic forward instance of :attr:`TARGET`'s engine; use
    :class:`Gfx950ConvFwdAotSpec` or :class:`Gfx1250ConvFwdAotSpec`.

    Booleans are ints (0/1) so every field is a descriptor ``int`` or
    ``string``. ``async_chunk_a``/``async_chunk_b`` are the async loaders'
    chunk widths, a capability of an ``async_dma`` binary (0 otherwise).

    The trailing fields describe a direct instance (``kernel_family`` is
    ``KERNEL_FAMILY_DIRECT_DEPTHWISE``, which every direct variant shares): the
    compiled filter, stride, padding and dilation, and the variant's block
    knobs (``AOT_DIRECT_KNOBS``; ``block_w`` is 0 for spatial, which derives it
    from the runtime group count). Its implicit-GEMM fields hold
    ``_AOT_DIRECT_PLACEHOLDERS``, and the knobs of other variants their
    ``_AOT_FAMILY_DEFAULTS``. An implicit-GEMM instance leaves every trailing
    field at ``_AOT_FAMILY_DEFAULTS``, except ``group_merge``: an implicit-GEMM
    instance with ``group_merge`` > 1 is a depthwise kernel in which one
    workgroup owns that many groups, and records its builder-derived vector
    widths as 0, as rocKE's sweep does.

    :meth:`identity` is the rocKE ``KernelIdentity`` the fields spell; a
    packageable instance's ``instance_id`` is its ``stable_hash()``.
    """

    TARGET: ClassVar[ConvFwdAotTarget]

    @staticmethod
    def fields_from_knobs(variant: str, knobs: dict) -> dict:
        """The instance fields a direct identity's ``knobs`` of ``variant`` set (the
        target's knob contract; see :func:`aot_direct_fields_from_knobs`)."""
        raise NotImplementedError

    @staticmethod
    def recorded_fields(identity: KernelIdentity, variant: str) -> dict:
        """The extra channel counts (and row tile) the target's variants record."""
        raise NotImplementedError

    def _target_direct_knobs(self) -> dict:
        """The target's spelling of :meth:`direct_knobs`."""
        raise NotImplementedError

    def direct_contract_error(self) -> str:
        """The target's direct-instance contract beyond the shared checks; "" when
        accepted. Each target's spec class states its own rule set."""
        raise NotImplementedError

    def direct_serves(self, query: _AotServesQuery) -> tuple[bool, str]:
        """Whether a direct instance computes ``query``'s problem, which already
        passed the problem checks. Each target's spec class states its own rule
        set."""
        raise NotImplementedError

    dtype: str
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_tile_m: int
    warp_tile_n: int
    warp_tile_k: int
    wave_size: int
    pipeline: str
    epilogue: str
    vector_size_a: int
    vector_size_b: int
    vector_size_c: int
    unroll_k: int
    async_dma: int
    async_chunk_a: int
    async_chunk_b: int
    grouped: int
    instance_id: str
    layout: str = "NHWC"
    kernel_family: int = KERNEL_FAMILY_IMPLICIT_GEMM
    direct_variant: str = DIRECT_VARIANT_NONE
    filter_h: int = 0
    filter_w: int = 0
    stride_h: int = 0
    stride_w: int = 0
    pad_h: int = 0
    pad_w: int = 0
    dilation_h: int = 0
    dilation_w: int = 0
    block_w: int = 0
    block_waves: int = 0
    block_h: int = 0
    unroll_rows: int = 0
    block_q: int = 0
    block_groups: int = 0
    double_buffer: int = 0
    cpg: int = 0
    kpg: int = 0
    tile_h: int = 0
    tile_w: int = 0
    tile_k_out: int = 0
    ck: int = 0
    waves_m: int = 0
    waves_n: int = 0
    atom: str = "none"
    swizzle_wgm: int = 0
    iglp: int = -1
    waves_per_eu: int = 0
    group_merge: int = 1
    split_c: int = 1
    prefetch_rows: int = 0
    w_fold: int = 0

    @property
    def is_direct(self) -> bool:
        return self.kernel_family == KERNEL_FAMILY_DIRECT_DEPTHWISE

    @property
    def is_merged(self) -> bool:
        """A group-merged depthwise implicit-GEMM instance: one workgroup owns
        ``group_merge`` groups, and the builder derives its vector widths from
        the merged problem (recorded as 0)."""
        return not self.is_direct and self.group_merge > 1

    @property
    def is_split_c(self) -> bool:
        """A split-C non-grouped direct instance: two launches, the conv pass
        into an fp32 workspace and ``direct_split_reduce``."""
        return self.is_direct and self.split_c > 1

    @property
    def algorithm(self) -> str:
        """rocKE's ``KernelIdentity.algorithm`` of this instance."""
        if not self.is_direct:
            return "implicit_gemm"
        return self.TARGET.algorithm_of_variant(self.direct_variant)

    def identity(self) -> KernelIdentity:
        """The rocKE identity these fields spell.

        Its ``llvm_flavor`` is the one whose ``stable_hash()`` is ``instance_id``;
        when none is, the dispatcher lists' flavor. The fields must already be
        consistent (:func:`supports_gfx950_conv_fwd_aot` checks them first).
        """
        return self._identity

    @functools.cached_property
    def _identity(self) -> KernelIdentity:
        """:meth:`identity`, kept on the instance: a catalog scan asks it of every
        instance for every problem, and reaching the shared ``_aot_identity``
        cache hashes every field of the spec on each ask."""
        return _aot_identity(self)

    def _direct_caps(self) -> tuple[int, int]:
        """``(cpg, kpg)`` the direct kernel compiles: 1 for the depthwise variants,
        the recorded counts for grouped, 0 (runtime) for non-grouped and
        grouped-halo; gfx1250's WMMA pipelines record theirs, 0 where runtime."""
        if self.direct_variant in _AOT_HALO_VARIANTS:
            return 0, 0
        if self.direct_variant in (
            DIRECT_VARIANT_GROUPED,
            DIRECT_VARIANT_WIN,
            *_GFX1250_RECORDED_CAPS,
        ):
            return self.cpg, self.kpg
        return 1, 1

    def _direct_rocke_caps(self) -> DirectCaps:
        cpg, kpg = self._direct_caps()
        return DirectCaps(
            KH=self.filter_h,
            PAD=self.pad_h,
            stride=self.stride_h,
            cpg=cpg,
            kpg=kpg,
            dil_h=self.dilation_h,
            dil_w=self.dilation_w,
            # A non-square filter or per-axis padding (gfx1250's per-axis rows),
            # spelled as rocKE's direct sweep does.
            kw=0 if self.filter_w == self.filter_h else self.filter_w,
            pad_w=-1 if self.pad_w == self.pad_h else self.pad_w,
        )

    def probe_problem(self) -> _conv.ConvProblem | _direct.DirectConvProblem:
        """The problem rocKE's sweep builds this instance against.

        rocKE's own probe: ``_probe_problem("fwd", caps)`` of
        ``kernels/conv/aot_jobs.py`` for implicit GEMM, ``probe_problem(caps,
        dtype, variant, knobs)`` of ``kernels/conv/direct_aot_jobs.py`` for a
        direct instance. The emitted code does not depend on the probe's
        extents, only on its capability axes.
        """
        if self.is_direct:
            return _direct_probe_problem(
                self._direct_rocke_caps(),
                self.dtype,
                self.algorithm,
                self.direct_knobs(),
            )
        caps = {"grouped": bool(self.grouped)}
        if self.is_merged:
            caps["group_merge"] = self.group_merge
        return _aot_probe_problem("fwd", caps)

    def _field_instance_spec(self) -> _conv.ImplicitGemmConvSpec:
        """The rocKE builder spec these fields spell, without the sweep lookup
        (to report rocKE's own reason for a spec the sweep does not build)."""
        return _conv.ImplicitGemmConvSpec(
            problem=self.probe_problem(),
            name=self.kernel_symbol_prefix(),
            data=_conv.ConvDataSpec(
                dtype_a=self.dtype, dtype_b=self.dtype, dtype_d=self.dtype
            ),
            tile_m=self.tile_m,
            tile_n=self.tile_n,
            tile_k=self.tile_k,
            warp_m=self.warp_m,
            warp_n=self.warp_n,
            warp_tile_m=self.warp_tile_m,
            warp_tile_n=self.warp_tile_n,
            warp_tile_k=self.warp_tile_k,
            pipeline=self.pipeline,
            epilogue=self.epilogue,
            wave_size=self.wave_size,
            # A recorded 0 is a width the builder derives (a merged instance's),
            # passed as None, as the sweep's job does.
            vector_size_a=self.vector_size_a or None,
            vector_size_b=self.vector_size_b or None,
            vector_size_c=self.vector_size_c or None,
            unroll_k=bool(self.unroll_k),
            async_dma=bool(self.async_dma),
            group_merge=self.group_merge,
        )

    def to_instance_spec(self) -> _conv.ImplicitGemmConvSpec:
        """The rocKE builder spec ``aot_jobs.kernel_for_job`` builds this
        instance's sweep job with: the job's spec kwargs on the job's probe.
        Only the name differs. Raises ``ValueError`` for an instance the sweep
        does not build."""
        if self.is_direct:
            raise ValueError("a direct instance has no implicit-GEMM spec")
        job = _aot_sweep_job(self)
        return _conv.ImplicitGemmConvSpec(
            problem=_aot_probe_problem(job.direction, job.caps),
            data=_conv.ConvDataSpec(
                dtype_a=self.dtype, dtype_b=self.dtype, dtype_d=self.dtype
            ),
            name=self.kernel_symbol_prefix(),
            **job.spec_kwargs,
        )

    def direct_knobs(self) -> dict:
        """The direct identity's knobs (``KernelIdentity.knobs``) this instance
        carries, in rocKE's spelling: the inverse of
        :func:`aot_direct_fields_from_knobs`."""
        if not self.is_direct:
            raise ValueError("an implicit-GEMM instance has no direct knobs")
        return self._target_direct_knobs()

    def rocke_direct_spec(self, problem: _direct.DirectConvProblem):
        """The rocKE kernel spec of this direct instance on ``problem``, as
        ``direct_variants.make_direct_spec`` makes it; only the name differs."""
        if not self.is_direct:
            raise ValueError("an implicit-GEMM instance has no direct spec")
        spec = make_direct_spec(
            self.algorithm, problem, self.direct_knobs(), self.wave_size
        )
        return replace(spec, name=self.kernel_symbol_prefix())

    def to_direct_spec(self):
        """The rocKE builder spec ``direct_aot_jobs.direct_kernel_for_job``
        builds this instance's sweep job with: the job's knobs on the job's
        probe. Only the name differs. Raises ``ValueError`` for an instance the
        sweep does not build."""
        if not self.is_direct:
            raise ValueError("an implicit-GEMM instance has no direct spec")
        job = _aot_sweep_job(self)
        probe = _direct_probe_problem(
            DirectCaps(**job.caps), self.dtype, self.algorithm, job.spec_kwargs
        )
        spec = make_direct_spec(
            self.algorithm, probe, job.spec_kwargs, job.identity.wave_size
        )
        return replace(spec, name=self.kernel_symbol_prefix())

    def kernel_symbol_prefix(self) -> str:
        # rocKE appends the probe problem and tuning to this; the instance id
        # alone already makes the symbol unique.
        arch = self.TARGET.arch
        if self.is_direct:
            return f"hkp_conv_fwd_dw_aot_{arch}_{self.instance_id[:24]}"
        return f"hkp_conv_fwd_aot_{arch}_{self.instance_id[:24]}"

    def kernel_name(self) -> str:
        if self.is_direct:
            return self.to_direct_spec().kernel_name()
        return self.to_instance_spec().kernel_name()

    def runtime_spec(self, problem: Gfx950ConvFwdSpec) -> Gfx950ConvFwdSpec:
        """The exact-shape direct spec of a std or spatial instance on
        ``problem``'s geometry.

        The exact-shape direct guard reads only the problem plus
        ``direct_variant``/``block_w``/``block_waves``, so a std or spatial
        instance reuses it unchanged through this. The other direct variants
        have no exact-shape spec; see :meth:`runtime_direct_spec`.
        """
        if not self.is_direct or self.direct_variant not in _DIRECT_VARIANTS:
            raise ValueError("only a std or spatial direct instance has a runtime spec")
        return replace(
            problem,
            **_DIRECT_PLACEHOLDERS,
            kernel_family=KERNEL_FAMILY_DIRECT_DEPTHWISE,
            direct_variant=self.direct_variant,
            block_w=self.block_w,
            block_waves=self.block_waves,
        )

    def runtime_direct_spec(self, problem: Gfx950ConvFwdSpec):
        """rocKE's kernel spec of this direct instance on ``problem``: what
        ``direct_variants.direct_spec_for_problem`` re-validates and launches."""
        return self.rocke_direct_spec(aot_direct_problem(problem))

    def block(self) -> tuple[int, int, int]:
        """Workgroup size; a function of the tuning alone, never of the shape."""
        if self.is_direct:
            spec = self.rocke_direct_spec(self.probe_problem())
            return spec.threads_per_block, 1, 1
        if self.pipeline == "wavelet":
            # Wavelet appends load waves to the workgroup; the spec knows how many.
            return spec_launch_block_size(self.to_instance_spec()), 1, 1
        return self.warp_m * self.warp_n * self.wave_size, 1, 1

    def request(self, problem: Gfx950ConvFwdSpec) -> ConvGroupedRequest:
        """``problem`` as a request to rocKE's grouped-convolution dispatcher, for
        this instance's LLVM flavor (:func:`_dispatcher_request`)."""
        return _dispatcher_request(
            problem, self.identity().llvm_flavor, self.TARGET.arch
        )

    def launch_step(self, problem: Gfx950ConvFwdSpec):
        """The dispatcher's launch (``launch_plan_for``) of this instance's own
        kernel on ``problem``, which it must serve.

        A merged instance tiles the merged GEMM N, ``K/groups * group_merge``,
        and launches ``groups / group_merge`` z slices
        (``implicit_gemm_conv_grid``), with the true problem's kernel
        arguments; the dispatcher's plan does not merge, so the grid is
        replaced here. A split-C instance's step is its conv pass, whose D is
        the fp32 workspace (``ws_split``) that :meth:`split_reduce_step` folds.
        """
        plan = launch_plan_for(self.request(problem), _aot_instance(self))
        if len(plan.steps) != 1 or plan.workspaces or plan.num_sub_gemms:
            raise ValueError("the packaged launch runs one kernel and no workspace")
        step = plan.steps[0]
        if self.is_merged:
            merged_n = (problem.K // problem.groups) * self.group_merge
            step = replace(
                step,
                grid=(
                    -(-merged_n // self.tile_n),
                    step.grid[1],
                    problem.groups // self.group_merge,
                ),
            )
        if self.is_split_c:
            step = replace(step, buffers=(step.buffers[0], step.buffers[1], "ws_split"))
        return step

    def launch_plan(self, problem: Gfx950ConvFwdSpec):
        """The dispatcher's launch plan of this instance on ``problem`` with the
        packaged launch's steps: :meth:`launch_step`, and a split-C instance's
        fold (:meth:`split_reduce_step`). The plan's workspaces are the
        dispatcher's (none for a single-step instance)."""
        plan = launch_plan_for(self.request(problem), _aot_instance(self))
        steps = (self.launch_step(problem),)
        if self.is_split_c:
            steps += (self.split_reduce_step(problem),)
        return replace(plan, steps=steps)

    def split_reduce_spec(self):
        """The ``direct_split_reduce`` spec a split-C instance launches second:
        rocKE's fold of ``split_c`` fp32 slabs, as the direct sweep builds it for
        this dtype (``_split_reduce_job``); only the name differs."""
        if not self.is_split_c:
            raise ValueError("only a split-C instance has a split reduction")
        spec = make_direct_spec(
            DIRECT_SPLIT_REDUCE,
            self.probe_problem(),
            {"split_c": self.split_c},
        )
        return replace(
            spec, name=f"hkp_conv_fwd_sr_aot_{self.TARGET.arch}_{self.instance_id[:24]}"
        )

    def split_workspace_bytes(self, problem: Gfx950ConvFwdSpec) -> int:
        """Bytes of the fp32 ``[split_c, N, Ho, Wo, K]`` workspace a split-C
        instance's conv pass writes on ``problem``; 0 for any other instance."""
        if not self.is_split_c:
            return 0
        return self.runtime_direct_spec(problem).workspace_bytes

    def split_reduce_step(self, problem: Gfx950ConvFwdSpec):
        """The second launch of a split-C instance on ``problem``: the fold reads
        the workspace (A), ignores B and writes the output (D), with the
        forward direct-conv arguments of the conv pass, as rocKE's direct sweep
        runs it (``direct_kernel_sweep.plan_for``)."""
        conv = self.launch_step(problem)
        reduce_spec = self.split_reduce_spec()
        return replace(
            conv,
            grid=reduce_spec.grid(aot_direct_problem(problem)),
            block=(reduce_spec.threads, 1, 1),
            buffers=("ws_split", conv.buffers[1], "y"),
        )

    def grid(self, problem: Gfx950ConvFwdSpec) -> tuple[int, int, int]:
        """The launch grid of this instance's own kernel for ``problem``:
        ``(K/groups tiles, N*Ho*Wo tiles, groups)`` for implicit GEMM (over the
        merged GEMM N and ``groups / group_merge`` for a merged instance),
        rocKE's direct launch geometry for a direct instance."""
        return tuple(self.launch_step(problem).grid)

    def launch_signature(self) -> list[dict]:
        if self.is_direct:
            return conv_direct_args_signature(self.dtype)
        return conv_args_signature(self.dtype)

    def launch_values(
        self,
        problem: Gfx950ConvFwdSpec,
        a_ptr: int,
        b_ptr: int,
        d_ptr: int,
        a_bytes: int,
        b_bytes: int,
        d_bytes: int,
    ) -> dict[str, int]:
        """Every kernel argument for ``problem``: the dispatcher's launch plan,
        computed by rocKE's ``ConvArgs``."""
        step = self.launch_step(problem)
        return step.args.to_launch_values(
            a_ptr, b_ptr, d_ptr, a_bytes, b_bytes, d_bytes
        )


@dataclass(frozen=True)
class _Gfx9ConvFwdAotSpec(ConvFwdAotSpec):
    """The rules the wave64 engines share (gfx950 and gfx942): exactly the shared
    fields, gfx950's knob contract and direct rules. Instantiate
    :class:`Gfx950ConvFwdAotSpec` or :class:`Gfx942ConvFwdAotSpec`, which differ only
    in :attr:`TARGET`, so a gfx950 and a gfx942 instance of one identity differ only
    in the identity's ``arch``, hence in ``instance_id``."""

    @staticmethod
    def fields_from_knobs(variant: str, knobs: dict) -> dict:
        return _gfx950_fields_from_knobs(variant, knobs)

    @staticmethod
    def recorded_fields(identity: KernelIdentity, variant: str) -> dict:
        return _gfx950_recorded_fields(identity, variant)

    def _target_direct_knobs(self) -> dict:
        """gfx950: every knob the variant states, constants included."""
        knobs = {}
        for key, field_name in AOT_DIRECT_KNOBS[self.direct_variant].items():
            value = getattr(self, field_name)
            if field_name in _AOT_DIRECT_BOOL_KNOBS:
                value = bool(value)
            elif (
                field_name in _AOT_DIRECT_NONE_KNOBS
                and value == _AOT_DIRECT_NONE_KNOBS[field_name]
            ):
                value = None
            knobs[key] = value
        knobs.update(_AOT_DIRECT_CONSTANT_KNOBS.get(self.direct_variant, {}))
        optional = _AOT_DIRECT_OPTIONAL_KNOBS.get(self.direct_variant, {})
        for key, (field_name, default) in optional.items():
            if getattr(self, field_name) != default:
                knobs[key] = getattr(self, field_name)
        return knobs

    def direct_contract_error(self) -> str:
        """gfx950's direct contract (:func:`_gfx950_direct_contract_error`)."""
        return _gfx950_direct_contract_error(self)

    def direct_serves(self, query: _AotServesQuery) -> tuple[bool, str]:
        """std and spatial instances serve on the exact-shape engine's direct rule
        (:func:`_direct_serves`); the others on :func:`_gfx950_direct_launch_serves`."""
        if self.direct_variant in _DIRECT_VARIANTS:
            caps = conv_fwd_aot_capabilities(self)
            return _direct_serves(caps, self.runtime_spec(query.problem))
        return _gfx950_direct_launch_serves(self, query)


@dataclass(frozen=True)
class Gfx950ConvFwdAotSpec(_Gfx9ConvFwdAotSpec):
    """One shape-generic instance of ``hipkernel:Gfx950ConvFwdAot``."""

    TARGET: ClassVar[ConvFwdAotTarget] = TARGETS["gfx950"]


@dataclass(frozen=True)
class Gfx942ConvFwdAotSpec(_Gfx9ConvFwdAotSpec):
    """One shape-generic instance of ``hipkernel:Gfx942ConvFwdAot``: the gfx950 fields
    and rules on gfx942's target."""

    TARGET: ClassVar[ConvFwdAotTarget] = TARGETS["gfx942"]


@dataclass(frozen=True)
class Gfx1250ConvFwdAotSpec(ConvFwdAotSpec):
    """One shape-generic instance of ``hipkernel:Gfx1250ConvFwdAot``: the gfx950
    fields, then the knobs of gfx1250's direct pipelines
    (:data:`GFX1250_DIRECT_KNOBS`), each at its absent value
    (:data:`_GFX1250_KNOB_DEFAULTS`) where the instance's variant does not use it
    or its identity leaves it out. A bool knob is 0 when left out, 1 for true and
    2 for false (:data:`_GFX1250_BOOL_FIELDS`); that includes ``unroll_rows``,
    which the gfx1250 tiled grid may leave out, where gfx950 states it as 0 or 1.
    """

    TARGET: ClassVar[ConvFwdAotTarget] = TARGETS["gfx1250"]

    @staticmethod
    def fields_from_knobs(variant: str, knobs: dict) -> dict:
        return _gfx1250_fields_from_knobs(variant, knobs)

    @staticmethod
    def recorded_fields(identity: KernelIdentity, variant: str) -> dict:
        return _gfx1250_recorded_fields(identity, variant)

    def _target_direct_knobs(self) -> dict:
        """gfx1250: each knob its variant uses that is not absent."""
        return {
            key: (
                getattr(self, name) == _GFX1250_TRUE
                if name in _GFX1250_BOOL_FIELDS
                else getattr(self, name)
            )
            for key, name in GFX1250_DIRECT_KNOBS[self.direct_variant].items()
            if getattr(self, name) != _GFX1250_ABSENT[name]
        }

    def direct_contract_error(self) -> str:
        """gfx1250's direct contract: every knob is optional
        (:func:`_gfx1250_direct_knob_error`)."""
        return _gfx1250_direct_knob_error(self)

    def direct_serves(self, query: _AotServesQuery) -> tuple[bool, str]:
        """Every direct instance serves what the dispatcher admits, within the launch
        bounds (:func:`_gfx1250_direct_launch_serves`)."""
        return _gfx1250_direct_launch_serves(self, query)

    stages: int = 0
    tiles_k: int = 0
    tiles_p: int = 0
    waves_k: int = 0
    waves_p: int = 0
    prefetch: int = 0
    tile_n_out: int = 0
    pack_groups: int = 0
    pp_group: int = 0
    sched: str = "none"
    split_barrier: int = 0
    wave_epilogue: int = 0
    phase_split: int = 0
    row_ring: int = 0
    tap_ring: int = 0
    pingpong: int = 0
    tap_reuse: int = 0
    tap_shift: int = 0
    strided_view: int = 0
    fold_n: int = 0
    poly_view: int = 0
    walk: int = 0
    pf_depth: int = 0
    tdm_split: int = 0
    out_h: int = 0
    out_w: int = 0
    tiles_per_block: int = 0
    tdm_store: int = 0
    tiles_c: int = 0
    waves_c: int = 0
    cpl: int = 0
    max_live_f32: int = 0


#: Each target's spec class, by arch.
SPEC_CLASSES: dict[str, type[ConvFwdAotSpec]] = {
    "gfx950": Gfx950ConvFwdAotSpec,
    "gfx942": Gfx942ConvFwdAotSpec,
    "gfx1250": Gfx1250ConvFwdAotSpec,
}


def _aot_identity_fields(spec: ConvFwdAotSpec) -> dict:
    """The ``KernelIdentity`` fields ``spec`` spells, all but ``llvm_flavor``."""
    values = dict(
        arch=spec.TARGET.arch,
        dtype_a=spec.dtype,
        dtype_b=spec.dtype,
        dtype_d=spec.dtype,
        **{name: getattr(spec, name) for name in AOT_IMPLICIT_GEMM_CARRIED},
    )
    for name in ("unroll_k", "async_dma", "grouped"):
        values[name] = bool(values[name])
    if not spec.is_direct:
        # A direct kernel's merge degree is a knob (``group_merge`` in its
        # knobs JSON); only implicit GEMM carries it as the identity field.
        return dict(
            values,
            direction="fwd",
            algorithm="implicit_gemm",
            group_merge=spec.group_merge,
        )
    cpg, kpg = spec._direct_caps()
    return dict(
        values,
        direction="direct_fwd",
        algorithm=spec.algorithm,
        filter_h=spec.filter_h,
        filter_w=spec.filter_w,
        stride_h=spec.stride_h,
        stride_w=spec.stride_w,
        pad_h=spec.pad_h,
        pad_w=spec.pad_w,
        dilation_h=spec.dilation_h,
        dilation_w=spec.dilation_w,
        cpg=cpg,
        kpg=kpg,
        knobs=json.dumps(spec.direct_knobs(), sort_keys=True),
    )


@functools.lru_cache(maxsize=1 << 18)
def _aot_identity(spec: ConvFwdAotSpec) -> KernelIdentity:
    values = _aot_identity_fields(spec)
    for flavor in LLVM_FLAVORS:
        identity = KernelIdentity(**values, llvm_flavor=flavor)
        if identity.stable_hash() == spec.instance_id:
            return identity
    return KernelIdentity(**values, llvm_flavor=spec.TARGET.llvm_flavor)


@functools.lru_cache(maxsize=1 << 14)
def _aot_sweep_job(spec: ConvFwdAotSpec):
    """The job rocKE's sweep builds ``spec``'s identity from; ``ValueError`` when
    the sweep does not build it."""
    identity = spec.identity()
    try:
        if spec.is_direct:
            return direct_job_for_identity(identity)
        return job_for_identity(identity)
    except LookupError as exc:
        raise ValueError(
            f"not an identity of rocKE's {spec.TARGET.arch} forward AOT sweep: {exc}"
        ) from None


@functools.lru_cache(maxsize=1 << 14)
def _aot_instance(spec: ConvFwdAotSpec) -> ConvInstanceSpec:
    """``spec`` as the dispatcher's instance, for its launch plan."""
    identity = spec.identity()
    return ConvInstanceSpec(
        name=identity.label(), identity=identity, block=spec.block()
    )


def aot_direct_problem(problem: Gfx950ConvFwdSpec) -> _direct.DirectConvProblem:
    """``problem`` as rocKE's direct kernels see it, dilation included. They take
    one stride, so the caller has checked sH == sW; the column padding is
    ``pad_w`` where it differs (gfx1250's per-axis rows; gfx950's kernels take one
    padding, which the caller has checked)."""
    return _direct.DirectConvProblem(
        N=problem.N,
        H=problem.Hi,
        W=problem.Wi,
        groups=problem.groups,
        cpg=problem.C // problem.groups,
        kpg=problem.K // problem.groups,
        KH=problem.Y,
        KW=problem.X,
        PAD=problem.pH,
        stride=problem.sH,
        dtype=problem.dtype,
        dil_h=problem.dH,
        dil_w=problem.dW,
        pad_w=-1 if problem.pW == problem.pH else problem.pW,
    )


#: The family fields that are no knob: the family, the variant and the compiled
#: geometry.
_AOT_GEOMETRY_FIELDS = (
    "kernel_family",
    "direct_variant",
    "filter_h",
    "filter_w",
    "stride_h",
    "stride_w",
    "pad_h",
    "pad_w",
    "dilation_h",
    "dilation_w",
)


def _family_defaults(target: ConvFwdAotTarget) -> dict:
    """The value each field after the implicit-GEMM ones holds where an instance
    does not use it: :data:`_AOT_FAMILY_DEFAULTS`, and on gfx1250 also its
    pipelines' knobs at their absent values."""
    return target.family_defaults


def _gfx1250_direct_knob_error(spec: ConvFwdAotSpec) -> str:
    """The knobs of a gfx1250 direct instance: each one its variant uses has its
    kind (a bool 0, 1 or 2, a name, an int with 0 for absent; ``cpg``/``kpg``
    0 where runtime), every other one holds its absent value; "" when accepted.
    rocKE's validators and sweep decide the values further."""
    variant = spec.direct_variant
    used = set(GFX1250_DIRECT_KNOBS[variant].values())
    if variant in _GFX1250_RECORDED_CAPS:
        used |= {"cpg", "kpg"}
    for name, default in _family_defaults(spec.TARGET).items():
        if name in _AOT_GEOMETRY_FIELDS:
            continue
        value = getattr(spec, name)
        if name not in used:
            if value != default or type(value) is not type(default):
                return (
                    f"the {variant} direct variant does not use {name}; it must be "
                    f"{default!r}, got {value!r}"
                )
            continue
        if name in _GFX1250_BOOL_FIELDS:
            if type(value) is not int or value not in (
                0,
                _GFX1250_TRUE,
                _GFX1250_FALSE,
            ):
                return f"{name} must be 0 (unset), 1 (true) or 2 (false)"
        elif name in _GFX1250_STRING_FIELDS:
            if type(value) is not str or not value:
                return f"{name} must be a name"
        elif type(value) is not int or not 0 <= value <= _INT32_MAX:
            return f"{name} must be 0 (unset) or a positive signed 32-bit integer"
    return ""


def _aot_direct_knob_error(spec: ConvFwdAotSpec) -> str:
    """The block knobs of a direct instance other than std or spatial: each used
    one has its type and a sane range (rocKE's validators bound it further), every
    other one holds its ``_AOT_FAMILY_DEFAULTS`` value; "" when accepted."""
    variant = spec.direct_variant
    used = set(AOT_DIRECT_KNOBS[variant].values()) | set(
        _AOT_DIRECT_EXTRA_FIELDS.get(variant, ())
    )
    for name in ("block_w", "block_waves", *_AOT_DIRECT_KNOB_DEFAULTS):
        value = getattr(spec, name)
        default = _AOT_FAMILY_DEFAULTS[name]
        if name not in used:
            if value != default or type(value) is not type(default):
                return (
                    f"the {variant} direct variant does not use {name}; it must be "
                    f"{default!r}, got {value!r}"
                )
            continue
        if name == "atom":
            if value not in _nongrouped._ATOMS:
                return (
                    f"atom must be one of {sorted(_nongrouped._ATOMS)}, got {value!r}"
                )
        elif type(value) is not int:
            return f"{name} must be an integer, got {value!r}"
        elif name in _AOT_DIRECT_BOOL_KNOBS:
            if value not in (0, 1):
                return f"{name} must be 0 or 1"
        elif name == "iglp":
            if not -1 <= value <= _INT32_MAX:
                return "iglp must be -1 (unset) or a nonnegative level"
        elif name == "waves_per_eu":
            if not 0 <= value <= _INT32_MAX:
                return "waves_per_eu must be 0 (unset) or positive"
        elif name in ("block_waves", "block_groups"):
            # One wave per channel block or group: at most 1024 threads.
            if not 1 <= value <= _DIRECT_MAX_BLOCK_WAVES:
                return f"{name} must be an integer in [1, {_DIRECT_MAX_BLOCK_WAVES}]"
        elif not 0 < value <= _INT32_MAX:
            return f"{name} must be a positive signed 32-bit integer"
    if (
        variant == DIRECT_VARIANT_GROUPED
        and spec.block_h != aot_direct_grouped_block_h()
    ):
        return (
            f"a grouped direct instance compiles the direct sweep's row tile "
            f"block_h={aot_direct_grouped_block_h()}, got {spec.block_h}"
        )
    return ""


def _gfx950_direct_contract_error(spec: ConvFwdAotSpec) -> str:
    """gfx950's direct contract after the checks both targets share: one stride and
    one padding, square filters, required knobs; "" when accepted."""
    if spec.direct_variant not in _AOT_HALO_VARIANTS and (
        spec.dilation_h != 1 or spec.dilation_w != 1
    ):
        return "the direct depthwise kernels have no dilation (dilation_h == dilation_w == 1)"
    if spec.stride_h != spec.stride_w or spec.pad_h != spec.pad_w:
        return "the direct depthwise kernels compile one stride and one padding"
    if spec.filter_h != spec.filter_w:
        return "the direct sweep builds square filters only"
    if spec.direct_variant not in _DIRECT_VARIANTS:
        return _aot_direct_knob_error(spec)
    for name, default in _AOT_DIRECT_KNOB_DEFAULTS.items():
        value = getattr(spec, name)
        if value != default or type(value) is not type(default):
            return (
                f"the {spec.direct_variant} direct variant does not use {name}; it "
                f"must be {default!r}, got {value!r}"
            )
    if (
        type(spec.block_waves) is not int
        or not 1 <= spec.block_waves <= _DIRECT_MAX_BLOCK_WAVES
    ):
        return f"block_waves must be an integer in [1, {_DIRECT_MAX_BLOCK_WAVES}]"
    if spec.direct_variant == DIRECT_VARIANT_SPATIAL:
        if type(spec.block_w) is not int or spec.block_w != 0:
            return "the spatial direct variant derives block_w; it must be 0"
    elif type(spec.block_w) is not int or not 0 < spec.block_w <= _INT32_MAX:
        return "block_w must be a positive signed 32-bit integer"
    return ""


def _aot_direct_error(spec: ConvFwdAotSpec) -> str:
    """The direct instance contract, before rocKE's validators; "" when accepted.

    On gfx950, rocKE's direct kernels compile one stride and one padding (they
    read neither ``sW`` nor ``pW``), and the direct sweep builds square filters
    only; the per-axis fields state that without a convention. Only the
    non-grouped and grouped-halo kernels compute a dilated convolution. gfx1250's
    WMMA pipelines compile per-axis filters, padding and dilation, which rocKE's
    validators and sweep decide; only the knob fields are checked here.
    """
    for name, value in _AOT_DIRECT_PLACEHOLDERS.items():
        actual = getattr(spec, name)
        if actual != value or type(actual) is not type(value):
            return f"a direct depthwise instance must set {name} to {value!r}, got {actual!r}"
    target = spec.TARGET
    if spec.wave_size != target.wave_size:
        return f"wave_size must be {target.wave_size} on {target.arch}"
    variants = tuple(target.direct_algorithms.values())
    if spec.direct_variant not in variants:
        return (
            f"direct_variant must be one of {variants} for a direct "
            f"instance, got {spec.direct_variant!r}"
        )
    for name in (
        "filter_h",
        "filter_w",
        "stride_h",
        "stride_w",
        "dilation_h",
        "dilation_w",
    ):
        value = getattr(spec, name)
        if type(value) is not int or not 0 < value <= _INT32_MAX:
            return f"{name} must be a positive signed 32-bit integer"
    for name in ("pad_h", "pad_w"):
        value = getattr(spec, name)
        if type(value) is not int or not 0 <= value <= _INT32_MAX:
            return f"{name} must be a nonnegative signed 32-bit integer"
    return spec.direct_contract_error()


def _aot_sweep_error(spec: ConvFwdAotSpec) -> tuple[bool, str]:
    """``spec`` must be an identity of rocKE's sweep, and ``instance_id`` its hash."""
    try:
        _aot_sweep_job(spec)
    except ValueError as exc:
        return False, str(exc)
    if spec.identity().stable_hash() != spec.instance_id:
        return False, (
            f"instance_id {spec.instance_id} is not the stable_hash() of the "
            f"identity the instance's fields spell ({spec.identity().label()})"
        )
    return True, "ok"


def supports_conv_fwd_aot(
    spec: ConvFwdAotSpec, *, arch: str | None = None
) -> tuple[bool, str]:
    """Whether ``spec`` is a packageable instance of its target's engine
    (``arch``, when given, must be that target's).

    The packaged contract's field checks, then rocKE's validators on the
    sweep's probe, then rocKE's sweep itself: the fields must spell an identity
    the sweep builds (``job_for_identity`` / ``direct_job_for_identity``), whose
    ``stable_hash()`` is ``instance_id``.
    """
    if not isinstance(spec, tuple(SPEC_CLASSES.values())):
        return (
            False,
            f"expected one of {sorted(c.__name__ for c in SPEC_CLASSES.values())}",
        )
    target = spec.TARGET
    if arch is None:
        arch = target.arch
    if arch != target.arch:
        return False, f"this adapter requires arch={target.arch}, got {arch!r}"
    if spec.dtype not in ("fp16", "bf16"):
        return False, "the packaged forward contract supports fp16 or bf16 only"
    if spec.layout != "NHWC":
        return False, "the packaged forward contract requires dense NHWC storage"
    if (
        type(spec.instance_id) is not str
        or len(spec.instance_id) != _AOT_INSTANCE_ID_LENGTH
        or any(c not in "0123456789abcdef" for c in spec.instance_id)
    ):
        return False, "instance_id must be a KernelIdentity.stable_hash() (40 hex)"
    if type(spec.kernel_family) is not int or spec.kernel_family not in (
        KERNEL_FAMILY_IMPLICIT_GEMM,
        KERNEL_FAMILY_DIRECT_DEPTHWISE,
    ):
        return False, (
            f"kernel_family must be {KERNEL_FAMILY_IMPLICIT_GEMM} (implicit GEMM) or "
            f"{KERNEL_FAMILY_DIRECT_DEPTHWISE} (direct depthwise), "
            f"got {spec.kernel_family!r}"
        )
    if spec.is_direct:
        error = _aot_direct_error(spec)
        if error:
            return False, error
        try:
            ok, why = validate_direct_spec(
                spec.algorithm, spec.rocke_direct_spec(spec.probe_problem()), arch
            )
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            return False, str(exc)
        if not ok:
            return False, why
        return _aot_sweep_error(spec)
    for name, default in _family_defaults(target).items():
        value = getattr(spec, name)
        if name == "group_merge":
            if type(value) is not int or not 1 <= value <= _MAX_GRID_DIM:
                return False, "group_merge must be a positive integer"
            continue
        if value != default or type(value) is not type(default):
            return False, (
                f"an implicit-GEMM instance must leave {name} at {default!r}, "
                f"got {value!r}"
            )
    for name in (
        "tile_m",
        "tile_n",
        "tile_k",
        "warp_m",
        "warp_n",
        "warp_tile_m",
        "warp_tile_n",
        "warp_tile_k",
    ):
        value = getattr(spec, name)
        if type(value) is not int or not 0 < value <= _INT32_MAX:
            return False, f"{name} must be a positive signed 32-bit integer"
    if spec.wave_size != target.wave_size:
        return False, f"wave_size must be {target.wave_size} on {target.arch}"
    if spec.pipeline not in target.pipelines:
        return False, (
            f"the packaged forward contract supports pipelines {target.pipelines}, "
            f"got {spec.pipeline!r}"
        )
    if spec.epilogue not in ("default", "cshuffle"):
        return False, "epilogue must be 'default' or 'cshuffle'"
    widths = (spec.vector_size_a, spec.vector_size_b, spec.vector_size_c)
    if spec.is_merged:
        # The builder derives a merged instance's widths from the merged problem.
        if widths != (0, 0, 0) or spec.grouped != 1:
            return False, (
                "a merged instance records derived vector widths (0, 0, 0) and is "
                "built on the grouped code path"
            )
    else:
        for name in ("vector_size_a", "vector_size_b", "vector_size_c"):
            if getattr(spec, name) not in _AOT_VECTOR_WIDTHS:
                return False, f"{name} must be one of {_AOT_VECTOR_WIDTHS}"
    for name in ("unroll_k", "async_dma", "grouped"):
        value = getattr(spec, name)
        if type(value) is not int or value not in (0, 1):
            return False, f"{name} must be 0 or 1"
    if spec.unroll_k and spec.async_dma:
        return False, "unroll_k and async_dma are separate K-loop drivers"
    if not spec.async_dma and (spec.async_chunk_a or spec.async_chunk_b):
        return False, "async_chunk_a/async_chunk_b are 0 without async_dma"
    try:
        # A wavelet spec's load waves come from the sweep's job, so it is the
        # job's spec (which raises for an identity the sweep does not build).
        instance = (
            spec.to_instance_spec()
            if spec.pipeline == "wavelet"
            else spec._field_instance_spec()
        )
        instance.validate()
        ok, reason = _conv.is_valid_spec_for_problem(
            instance, instance.problem, arch=arch
        )
        if not ok:
            return False, reason
        if spec.async_dma:
            a_loader, b_loader = _conv.async_tile_loaders(instance, arch)
            chunks = (a_loader.elems_per_chunk, b_loader.elems_per_chunk)
            if chunks != (spec.async_chunk_a, spec.async_chunk_b):
                return False, (
                    f"async chunk widths {chunks} differ from the recorded "
                    f"({spec.async_chunk_a}, {spec.async_chunk_b})"
                )
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        return False, str(exc)
    return _aot_sweep_error(spec)


def supports_gfx950_conv_fwd_aot(
    spec: ConvFwdAotSpec, *, arch: str = "gfx950"
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_fwd_aot`:
    :func:`supports_conv_fwd_aot` of a :class:`Gfx950ConvFwdAotSpec`."""
    if not isinstance(spec, Gfx950ConvFwdAotSpec):
        return False, "expected Gfx950ConvFwdAotSpec"
    return supports_conv_fwd_aot(spec, arch=arch)


def supports_gfx942_conv_fwd_aot(
    spec: ConvFwdAotSpec, *, arch: str = "gfx942"
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx942_conv_fwd_aot`:
    :func:`supports_conv_fwd_aot` of a :class:`Gfx942ConvFwdAotSpec`."""
    if not isinstance(spec, Gfx942ConvFwdAotSpec):
        return False, "expected Gfx942ConvFwdAotSpec"
    return supports_conv_fwd_aot(spec, arch=arch)


def supports_gfx1250_conv_fwd_aot(
    spec: ConvFwdAotSpec, *, arch: str = "gfx1250"
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx1250_conv_fwd_aot`:
    :func:`supports_conv_fwd_aot` of a :class:`Gfx1250ConvFwdAotSpec`."""
    if not isinstance(spec, Gfx1250ConvFwdAotSpec):
        return False, "expected Gfx1250ConvFwdAotSpec"
    return supports_conv_fwd_aot(spec, arch=arch)


def conv_fwd_aot_spec_for_identity(
    identity: KernelIdentity, *, arch: str | None = None
) -> tuple[ConvFwdAotSpec | None, str]:
    """``(instance, "")`` for a packageable rocKE identity, else ``(None, reason)``;
    with ``arch``, only an identity of that engine's arch is packageable.

    Packageable: a forward identity of a :data:`TARGETS` arch in fp16 or bf16 of
    rocKE's sweeps, with no feature the packaged launch does not model; the
    instance is that target's spec class. Refused, each with its reason:

    * implicit GEMM with any identity field off its ``KernelIdentity`` default
      that the instance does not carry (``AOT_IMPLICIT_GEMM_CARRIED`` and
      ``group_merge``);
    * the direct algorithms without a packaged launch: any one outside the
      target's ``direct_algorithms``, and ``direct_split_reduce``, which ships as the
      second launch of each split-C instance (``AOT_REFUSED_SPLIT_REDUCE``);
    * anything :func:`supports_conv_fwd_aot` declines.
    """
    if not isinstance(identity, KernelIdentity):
        return None, "expected a KernelIdentity"
    kind = f"({identity.arch}, {identity.direction}, {identity.algorithm})"
    if arch is not None and identity.arch != arch:
        return None, f"not a {arch} forward implicit-GEMM or direct identity {kind}"
    spec_class = SPEC_CLASSES.get(identity.arch)
    if spec_class is None:
        return (
            None,
            f"no forward AOT engine for {kind}: arch is not one of {sorted(TARGETS)}",
        )
    if not identity.dtype_a == identity.dtype_b == identity.dtype_d:
        return None, "mixed operand dtypes are not packaged"
    if identity.direction == "direct_fwd_helper":
        if identity.algorithm == DIRECT_SPLIT_REDUCE:
            return None, AOT_REFUSED_SPLIT_REDUCE
        return None, f"forward helper {identity.algorithm!r} is not packaged"
    if identity.direction == "direct_fwd":
        # The packaged variant and knobs first, then the direct sweep's own
        # round trip: every other field must be what the grid writes for these
        # capabilities and knobs, and the kernel's validator must take them.
        try:
            fields_ = aot_direct_instance_fields(identity)
            direct_job_for_identity(identity)
        except (KeyError, LookupError, TypeError, ValueError) as exc:
            return None, str(exc)
        spec = spec_class(
            dtype=identity.dtype_a,
            wave_size=identity.wave_size,
            instance_id=identity.stable_hash(),
            **_AOT_DIRECT_PLACEHOLDERS,
            **fields_,
        )
    elif (identity.direction, identity.algorithm) == ("fwd", "implicit_gemm"):
        for name, default in _IDENTITY_DEFAULTS.items():
            if (
                name in AOT_IMPLICIT_GEMM_CARRIED
                or name in _AOT_IDENTITY_KEYS
                or name == "group_merge"
            ):
                continue
            if getattr(identity, name) != default:
                return None, (
                    f"{name}={getattr(identity, name)!r} is not packaged (only "
                    f"{default!r}): it selects code the packaged launch does not model"
                )
        values = {name: getattr(identity, name) for name in AOT_IMPLICIT_GEMM_CARRIED}
        for name in ("unroll_k", "async_dma", "grouped"):
            values[name] = int(values[name])
        spec = spec_class(
            dtype=identity.dtype_a,
            instance_id=identity.stable_hash(),
            group_merge=identity.group_merge,
            **values,
        )
    else:
        return None, (
            f"not a {identity.arch} forward implicit-GEMM or direct identity {kind}"
        )
    ok, reason = supports_conv_fwd_aot(spec)
    if not ok:
        return None, reason
    if spec.identity() != identity:
        return None, (
            f"the instance spells {spec.identity().label()}, not {identity.label()}"
        )
    return spec, ""


def gfx950_conv_fwd_aot_spec_for_identity(
    identity: KernelIdentity,
) -> tuple[Gfx950ConvFwdAotSpec | None, str]:
    """:func:`conv_fwd_aot_spec_for_identity` for a gfx950 identity only."""
    return conv_fwd_aot_spec_for_identity(identity, arch=_ARCH)


def gfx942_conv_fwd_aot_spec_for_identity(
    identity: KernelIdentity,
) -> tuple[Gfx942ConvFwdAotSpec | None, str]:
    """:func:`conv_fwd_aot_spec_for_identity` for hipkernel:Gfx942ConvFwdAot."""
    return conv_fwd_aot_spec_for_identity(identity, arch="gfx942")


def conv_fwd_aot_capabilities(
    spec: ConvFwdAotSpec,
) -> Gfx950ConvFwdCapabilities:
    """What instance ``spec`` bakes in, as a :class:`Gfx950ConvFwdCapabilities`.

    The widths are the identity's own, not derived from a build problem. A and B
    both run along C/groups, so both divide it exactly when their lcm does. The
    probe problem is 3x3, so an instance is never the pointwise GEMM. A direct
    instance reports its compiled filter, stride and padding.
    """
    if spec.is_direct:
        return Gfx950ConvFwdCapabilities(
            filter_hw=(spec.filter_h, spec.filter_w),
            stride_hw=(spec.stride_h, spec.stride_w),
            pad_hw=(spec.pad_h, spec.pad_w),
        )
    if spec.is_merged:
        # Derived by the builder on the merged channel run, which every problem a
        # merged instance serves shares (cpg = kpg = 1): 1 divides every run.
        return Gfx950ConvFwdCapabilities(
            load_width=1, store_width=1, pointwise=False, grouped=True
        )
    return Gfx950ConvFwdCapabilities(
        load_width=math.lcm(spec.vector_size_a, spec.vector_size_b),
        store_width=spec.vector_size_c,
        pointwise=False,
        grouped=bool(spec.grouped),
    )


def _aot_admits(spec: ConvFwdAotSpec, request: ConvGroupedRequest) -> tuple[bool, str]:
    """rocKE's grouped-convolution dispatcher's admission of ``spec``'s identity
    for ``request`` (:meth:`ConvFwdAotSpec.request` of the problem):
    ``identity_supports_problem``, and for a direct identity the per-shape
    re-validation of its knobs (``direct_spec_for_problem``)."""
    ok, why = _dispatcher_admits(spec.identity(), request)
    return (True, "ok") if ok else (False, why)


def _gfx1250_direct_launch_serves(
    spec: ConvFwdAotSpec, query: _AotServesQuery
) -> tuple[bool, str]:
    """Whether a gfx1250 direct instance computes ``problem``, which already passed
    the problem checks: the admission alone decides what the problem must have (the
    WMMA pipelines bake per-axis geometry and some channel counts), then the launch
    has to fit: grid y and z 65535, grid x a 32-bit dispatch (its WMMA kernels walk
    output columns or tiles along x).
    """
    problem = query.problem
    ok, why = _aot_admits(spec, query.request(spec))
    if not ok:
        return False, why
    step = spec.launch_step(problem)
    grid = step.grid
    if (
        grid[0] > _AOT_NONGROUPED_MAX_GRID_X
        or grid[0] * step.block[0] > _AOT_MAX_DISPATCH_ITEMS
    ):
        return False, f"direct grid x = {grid[0]} does not fit one dispatch"
    for axis, extent in zip("yz", grid[1:]):
        if extent > _MAX_GRID_DIM:
            return False, f"direct grid {axis} = {extent} exceeds {_MAX_GRID_DIM}"
    return True, "ok"


def _gfx950_direct_launch_serves(
    spec: ConvFwdAotSpec, query: _AotServesQuery
) -> tuple[bool, str]:
    """Whether a gfx950 direct instance other than std or spatial computes ``problem``,
    which already passed the problem checks.

    rocKE's dispatcher admission (:func:`_aot_admits`), after naming the first
    compiled capability the problem does not have; the kernels compile one
    stride and one padding, so both axes must agree. The non-grouped kernel
    serves groups == 1 only and the grouped-halo kernel groups > 1 only, as
    rocKE's ``direct_plans`` offers them. Then the launch has to fit: every grid
    axis 65535, the flat grid of the non-grouped and grouped-halo kernels (and
    of a split-C instance's fold) a 32-bit dispatch.

    """
    problem = query.problem
    variant = spec.direct_variant
    if problem.sH != problem.sW or problem.pH != problem.pW:
        return False, "the direct kernels compile one stride and one padding"
    for label, baked, actual in (
        ("filter", (spec.filter_h, spec.filter_w), (problem.Y, problem.X)),
        ("stride", (spec.stride_h, spec.stride_w), (problem.sH, problem.sW)),
        ("padding", (spec.pad_h, spec.pad_w), (problem.pH, problem.pW)),
        ("dilation", (spec.dilation_h, spec.dilation_w), (problem.dH, problem.dW)),
    ):
        if baked != actual:
            return (
                False,
                f"direct kernel compiled for {label} {baked}, problem has {actual}",
            )
    cpg, kpg = problem.C // problem.groups, problem.K // problem.groups
    if variant == DIRECT_VARIANT_NONGROUPED:
        if problem.groups != 1:
            return False, "the non-grouped direct kernel serves groups == 1 only"
    elif variant == DIRECT_VARIANT_GROUPED_HALO:
        if problem.groups == 1:
            return False, "the grouped-halo direct kernel serves groups > 1 only"
    elif (cpg, kpg) != spec._direct_caps():
        return False, (
            f"direct kernel compiled for cpg, kpg = {spec._direct_caps()}, "
            f"problem has {(cpg, kpg)}"
        )
    ok, why = _aot_admits(spec, query.request(spec))
    if not ok:
        return False, why
    steps = [spec.launch_step(problem)]
    if spec.is_split_c:
        steps.append(spec.split_reduce_step(problem))
    if variant in _AOT_HALO_VARIANTS:
        for step in steps:
            grid = step.grid
            if (
                grid[0] > _AOT_NONGROUPED_MAX_GRID_X
                or grid[0] * step.block[0] > _AOT_MAX_DISPATCH_ITEMS
            ):
                return False, f"flat direct grid {grid[0]} does not fit one dispatch"
        return True, "ok"
    grid = steps[0].grid
    for axis, extent in zip("xyz", grid):
        if extent > _MAX_GRID_DIM:
            return False, f"direct grid {axis} = {extent} exceeds {_MAX_GRID_DIM}"
    return True, "ok"


def conv_fwd_aot_batch_chunks(problem: Gfx950ConvFwdSpec) -> list[int] | None:
    """Images per launch of a non-grouped or grouped-halo kernel on ``problem``, or
    None when one launch serves it: rocKE's ``direct_kernel_sweep._batch_chunks``.

    Those kernels address every operand through one 32-bit buffer resource and
    redirect masked accesses past ``_OOB_BASE``, so no operand may reach it. The
    images are independent, so a batch whose activation or output does is split
    into launches whose windows each fit, balanced rather than greedy. None too
    when not even one image fits. The native pack's ``conv::nongroupedBatchChunks``
    is the same rule.
    """
    runtime = problem.to_problem()
    if runtime.Ho <= 0 or runtime.Wo <= 0:
        return None
    in_img = 2 * problem.Hi * problem.Wi * problem.C
    out_img = 2 * runtime.Ho * runtime.Wo * problem.K
    per_launch = _nongrouped._OOB_BASE // max(in_img, out_img)
    if problem.N <= per_launch or per_launch < 1:
        return None
    n_steps = -(-problem.N // per_launch)
    base, extra = divmod(problem.N, n_steps)
    return [base + (i < extra) for i in range(n_steps)]


def conv_fwd_aot_serves(
    spec: ConvFwdAotSpec, problem: Gfx950ConvFwdSpec
) -> tuple[bool, str]:
    """Whether instance ``spec`` computes ``problem`` (only its problem fields).

    Implicit GEMM: rocKE's dispatcher admission of the identity
    (``identity_supports_problem``: the vector widths and async chunks divide
    the contiguous per-group runs, a grouped problem needs a grouped binary,
    every grid axis fits 65535), plus the reduction extent the kernel's 24-bit
    products bound. A grouped binary was not built as pointwise, so grouped
    pointwise problems are served.

    Direct std and spatial: the exact-shape engine's direct rule
    (:func:`_direct_serves`) on the instance's compiled filter, stride and
    padding, which the native pack shares with the exact-shape engine. The
    other direct variants: rocKE's dispatcher admission plus the packaged
    launch bounds (``spec.direct_serves``). Batch, image and group count
    are kernel arguments, and for non-grouped the channel counts too.

    A non-grouped or grouped-halo instance runs a batch rocKE splits in pieces
    (:func:`conv_fwd_aot_batch_chunks`) one launch per chunk, as
    ``direct_kernel_sweep._batch_split_plan`` does: it serves when it serves each
    chunk as a problem of its own, and a split-C one, whose workspace would span
    the whole batch, never does. Every other instance needs the whole problem in
    one launch.
    """
    return _AotServesQuery(problem).serves(spec)


def _dispatcher_request(
    problem: Gfx950ConvFwdSpec, llvm_flavor: str, arch: str
) -> ConvGroupedRequest:
    """``problem`` as a request to rocKE's grouped-convolution dispatcher at
    ``llvm_flavor`` for ``arch``. It reads nothing else, which is what lets
    :class:`_AotServesQuery` build one request per (arch, flavor) for a whole
    catalog."""
    return ConvGroupedRequest(
        N=problem.N,
        C=problem.C,
        K=problem.K,
        Hi=problem.Hi,
        Wi=problem.Wi,
        Y=problem.Y,
        X=problem.X,
        arch=arch,
        G=problem.groups,
        stride_h=problem.sH,
        stride_w=problem.sW,
        pad_h=problem.pH,
        pad_w=problem.pW,
        dilation_h=problem.dH,
        dilation_w=problem.dW,
        dtype=problem.dtype,
        layout=problem.layout,
        direction="fwd",
        llvm_flavor=llvm_flavor,
    )


class _AotServesQuery:
    """One runtime problem asked of many instances.

    :meth:`serves` is :func:`conv_fwd_aot_serves` of an instance and this
    problem. What depends on the problem alone, its contract checks and its
    dispatcher request (one per target arch and LLVM flavor), is computed once
    and reused for every instance asked, which is what lets
    :func:`conv_fwd_aot_runtime_candidates` scan a whole catalog.
    """

    def __init__(self, problem: Gfx950ConvFwdSpec) -> None:
        self.problem = problem
        self._requests: dict[tuple[str, str], ConvGroupedRequest] = {}

    @functools.cached_property
    def problem_error(self) -> str:
        """The problem's contract checks for a runtime problem; "" when accepted."""
        return _problem_error(self.problem, decline_grouped_pointwise=False)

    def request(self, spec: ConvFwdAotSpec) -> ConvGroupedRequest:
        """``spec.request(problem)``, built once per target arch and LLVM flavor:
        the request is :func:`_dispatcher_request` of the problem, the flavor and
        the arch, so those are all it reads of the instance."""
        arch, flavor = spec.TARGET.arch, spec.identity().llvm_flavor
        request = self._requests.get((arch, flavor))
        if request is None:
            request = _dispatcher_request(self.problem, flavor, arch)
            self._requests[(arch, flavor)] = request
        return request

    def serves(self, spec: ConvFwdAotSpec) -> tuple[bool, str]:
        """Whether instance ``spec`` computes the problem, and why not."""
        problem = self.problem
        if (
            spec.is_direct
            and spec.direct_variant in _AOT_HALO_VARIANTS
            and problem.dtype == spec.dtype
        ):
            chunks = conv_fwd_aot_batch_chunks(problem)
            if chunks is not None:
                if spec.is_split_c:
                    return False, "a batch-split launch does not take split-C kernels"
                for images in sorted(set(chunks)):
                    ok, why = conv_fwd_aot_serves(spec, replace(problem, N=images))
                    if not ok:
                        return False, f"batch chunk of {images} image(s): {why}"
                return True, "ok"
        if self.problem_error:
            return False, self.problem_error
        if problem.dtype != spec.dtype:
            return False, f"dtype {problem.dtype} != instance dtype {spec.dtype}"
        if spec.is_direct:
            return spec.direct_serves(self)
        if (
            problem.Y * problem.X * (problem.C // problem.groups)
            >= MUL24_REDUCTION_LIMIT
        ):
            return False, "the reduction extent Y*X*C/groups must stay below 2**23"
        return _aot_admits(spec, self.request(spec))


def conv_fwd_aot_runtime_candidates(
    problem: Gfx950ConvFwdSpec, specs: Sequence[ConvFwdAotSpec]
) -> list[ConvFwdAotSpec]:
    """The instances of ``specs`` a packaged forward engine selects for ``problem``.

    "Serves" (:func:`conv_fwd_aot_serves`) is what a binary can compute;
    this is what the engine then runs, so it depends on the whole catalog ``specs``,
    not on one instance. The problem's widest combination is the widest load width
    C/groups admits (on gfx950 and gfx942 of the width-folded problem the instances
    run, :attr:`ConvFwdAotTarget.width_folded_selection`: a patch embedding's folded
    channel run) and the widest store width K/groups admits (the largest of 8, 4,
    2 and 1 dividing each). When some serving implicit-GEMM instance bakes exactly
    that combination, only those run, of either epilogue: in a catalog that builds
    every width this is ``--run-from-cache`` in
    ``benchmarks/common/benchmark_implicit_gemm_conv.py`` with its default policy
    (``_widest_vector_sizes``). The shipped catalog builds only some combinations,
    so when none serving bakes the problem's widest, every serving instance runs.
    rocKE's direct benchmark runs every direct kernel that serves, so direct
    instances are all kept, and so are group-merged ones: they record derived
    widths (0), so no width comparison applies to them. The native pack's
    ``conv::widestVectorSelection`` is the same policy; the result keeps the order
    of ``specs``.
    """
    query = _AotServesQuery(problem)
    serving = [spec for spec in specs if query.serves(spec)[0]]
    if not serving:
        return serving
    load = _widest_vector_width(problem.C // problem.groups)
    # The implicit-GEMM instances run the width-folded problem (_gemm_problem), whose
    # channel run is X-folded * C long: a 3-channel patch embedding loads 8-wide.
    folded = fold_width(problem.to_problem())
    folded_load = _widest_vector_width(folded.C // folded.groups)
    store = _widest_vector_width(problem.K // problem.groups)
    widest = [
        spec
        for spec in serving
        if not spec.is_direct
        and not spec.is_merged
        and (spec.vector_size_a, spec.vector_size_b, spec.vector_size_c)
        == (
            (folded_load, folded_load, store)
            if spec.TARGET.width_folded_selection
            else (load, load, store)
        )
    ]
    if not widest:
        return serving
    selected = {id(spec) for spec in widest}
    return [
        spec
        for spec in serving
        if spec.is_direct or spec.is_merged or id(spec) in selected
    ]


def _widest_vector_width(channels: int) -> int:
    """The largest of 8, 4, 2 and 1 that divides ``channels``."""
    return next(width for width in (8, 4, 2, 1) if channels % width == 0)


def build_conv_fwd_aot(spec: ConvFwdAotSpec, *, arch: str | None = None) -> KernelDef:
    """The kernel of an instance of either target.

    Builds what rocKE's AOT build builds for the identity: ``kernel_for_job`` of
    its sweep job for implicit GEMM, ``direct_kernel_for_job`` (the variant's
    builder, ``select_direct_kernel_builder``) for a direct one. Only the kernel
    symbol differs.
    """
    ok, reason = supports_conv_fwd_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT forward instance: {reason}")
    arch = spec.TARGET.arch
    if spec.is_direct:
        return select_direct_kernel_builder(spec.algorithm, spec.to_direct_spec(), arch)
    return _conv.build_implicit_gemm_conv(spec.to_instance_spec(), arch=arch)


def build_gfx950_conv_fwd_aot(
    spec: Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The typed ``(spec, *, arch)`` entry point hkp_pack calls for a
    ``hipkernel:Gfx950ConvFwdAot`` instance (:func:`build_conv_fwd_aot`)."""
    ok, reason = supports_gfx950_conv_fwd_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT forward instance: {reason}")
    return build_conv_fwd_aot(spec, arch=arch)


def build_gfx1250_conv_fwd_aot(
    spec: Gfx1250ConvFwdAotSpec, *, arch: str = "gfx1250"
) -> KernelDef:
    """The typed ``(spec, *, arch)`` entry point hkp_pack calls for a
    ``hipkernel:Gfx1250ConvFwdAot`` instance (:func:`build_conv_fwd_aot`)."""
    ok, reason = supports_gfx1250_conv_fwd_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT forward instance: {reason}")
    return build_conv_fwd_aot(spec, arch=arch)


def build_gfx942_conv_fwd_aot(
    spec: Gfx942ConvFwdAotSpec, *, arch: str = "gfx942"
) -> KernelDef:
    """The typed ``(spec, *, arch)`` entry point hkp_pack calls for a
    ``hipkernel:Gfx942ConvFwdAot`` instance (:func:`build_conv_fwd_aot`)."""
    ok, reason = supports_gfx942_conv_fwd_aot(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT forward instance: {reason}")
    return build_conv_fwd_aot(spec, arch=arch)


def supports_conv_fwd_aot_split_reduce(
    spec: ConvFwdAotSpec, *, arch: str | None = None
) -> tuple[bool, str]:
    """Whether ``spec`` is a packageable split-C instance, whose second launch
    :func:`build_conv_fwd_aot_split_reduce` builds."""
    ok, reason = supports_conv_fwd_aot(spec, arch=arch)
    if not ok:
        return False, reason
    if not spec.is_split_c:
        return False, "only a split-C instance has a split reduction"
    return True, "ok"


def build_conv_fwd_aot_split_reduce(
    spec: ConvFwdAotSpec, *, arch: str | None = None
) -> KernelDef:
    """The second launch of a split-C instance, the ``reduce`` entry of its
    descriptor's ``sources``: rocKE's ``direct_split_reduce`` fold for the
    instance's dtype and ``split_c`` (:meth:`ConvFwdAotSpec.split_reduce_spec`).
    """
    ok, reason = supports_conv_fwd_aot_split_reduce(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT forward instance: {reason}")
    return select_direct_kernel_builder(
        DIRECT_SPLIT_REDUCE, spec.split_reduce_spec(), spec.TARGET.arch
    )


def supports_gfx950_conv_fwd_aot_split_reduce(
    spec: Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx950_conv_fwd_aot_split_reduce`: a
    packageable split-C :class:`Gfx950ConvFwdAotSpec`."""
    ok, reason = supports_gfx950_conv_fwd_aot(spec, arch=arch)
    if not ok:
        return False, reason
    return supports_conv_fwd_aot_split_reduce(spec, arch=arch)


def supports_gfx942_conv_fwd_aot_split_reduce(
    spec: Gfx942ConvFwdAotSpec, *, arch: str = "gfx942"
) -> tuple[bool, str]:
    """hkp_pack's predicate for :func:`build_gfx942_conv_fwd_aot_split_reduce`: a
    packageable split-C :class:`Gfx942ConvFwdAotSpec`."""
    ok, reason = supports_gfx942_conv_fwd_aot(spec, arch=arch)
    if not ok:
        return False, reason
    return supports_conv_fwd_aot_split_reduce(spec, arch=arch)


def build_gfx950_conv_fwd_aot_split_reduce(
    spec: Gfx950ConvFwdAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """The split-C fold of a ``hipkernel:Gfx950ConvFwdAot`` instance
    (:func:`build_conv_fwd_aot_split_reduce`)."""
    ok, reason = supports_gfx950_conv_fwd_aot_split_reduce(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT forward instance: {reason}")
    return build_conv_fwd_aot_split_reduce(spec, arch=arch)


def build_gfx942_conv_fwd_aot_split_reduce(
    spec: Gfx942ConvFwdAotSpec, *, arch: str = "gfx942"
) -> KernelDef:
    """The split-C fold of a ``hipkernel:Gfx942ConvFwdAot`` instance
    (:func:`build_conv_fwd_aot_split_reduce`)."""
    ok, reason = supports_gfx942_conv_fwd_aot_split_reduce(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid packaged AOT forward instance: {reason}")
    return build_conv_fwd_aot_split_reduce(spec, arch=arch)


def conv_fwd_aot_problem_for_request(
    request: ConvGroupedRequest, *, arch: str | None = None
) -> Gfx950ConvFwdSpec:
    """The problem the AOT engine of ``request.arch`` (with ``arch``, only that
    engine) would match for ``request``.

    Instances are chosen per problem by capability, so there is no single spec
    to resolve; this is the graph side of that match (the profile's
    ``dispatch``). Raises ``ValueError`` outside the graph contract, which
    unlike the exact-shape one includes grouped pointwise.
    """
    return _base_spec_for_request(
        request,
        decline_grouped_pointwise=False,
        arches=tuple(TARGETS) if arch is None else (arch,),
    )


def gfx950_conv_fwd_aot_problem_for_request(
    request: ConvGroupedRequest,
) -> Gfx950ConvFwdSpec:
    """The problem hipkernel:Gfx950ConvFwdAot would match for ``request``."""
    return _base_spec_for_request(request, decline_grouped_pointwise=False)


def gfx942_conv_fwd_aot_problem_for_request(
    request: ConvGroupedRequest,
) -> Gfx950ConvFwdSpec:
    """The problem hipkernel:Gfx942ConvFwdAot would match for ``request``."""
    return conv_fwd_aot_problem_for_request(request, arch="gfx942")


def supports_conv_fwd_aot_problem(
    problem: Gfx950ConvFwdSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """The graph contract of the AOT engine of ``arch`` (the profile's
    predicate); the same for every target."""
    if arch not in TARGETS:
        return False, f"this adapter requires arch in {sorted(TARGETS)}, got {arch!r}"
    if not isinstance(problem, Gfx950ConvFwdSpec):
        return False, "expected Gfx950ConvFwdSpec"
    error = _problem_error(problem, decline_grouped_pointwise=False)
    return (False, error) if error else (True, "ok")


def supports_gfx950_conv_fwd_aot_problem(
    problem: Gfx950ConvFwdSpec, *, arch: str = _ARCH
) -> tuple[bool, str]:
    """The graph contract of hipkernel:Gfx950ConvFwdAot (the profile's predicate)."""
    if arch != _ARCH:
        return False, f"this adapter requires arch={_ARCH}, got {arch!r}"
    return supports_conv_fwd_aot_problem(problem, arch=arch)


def supports_gfx942_conv_fwd_aot_problem(
    problem: Gfx950ConvFwdSpec, *, arch: str = "gfx942"
) -> tuple[bool, str]:
    """The graph contract of hipkernel:Gfx942ConvFwdAot (the profile's predicate)."""
    if arch != "gfx942":
        return False, f"this adapter requires arch=gfx942, got {arch!r}"
    return supports_conv_fwd_aot_problem(problem, arch=arch)


# ---------------------------------------------------------------------------
# Per-engine views of the shared rules
# ---------------------------------------------------------------------------
# Each takes an instance of its own engine only: another arch's instance serves
# nothing, is never a candidate, and has no capabilities here.


def _arch_mismatch(spec, arch: str) -> str:
    """Why ``spec`` is not an instance of the ``arch`` engine, or ``""``."""
    target = getattr(spec, "TARGET", None)
    if target is not None and target.arch == arch:
        return ""
    return f"a {type(spec).__name__} is not a {arch} instance"


def gfx950_conv_fwd_aot_capabilities(
    spec: Gfx950ConvFwdAotSpec,
) -> Gfx950ConvFwdCapabilities:
    """:func:`conv_fwd_aot_capabilities` of a hipkernel:Gfx950ConvFwdAot instance;
    another arch's instance raises ``TypeError``."""
    mismatch = _arch_mismatch(spec, "gfx950")
    if mismatch:
        raise TypeError(mismatch)
    return conv_fwd_aot_capabilities(spec)


def gfx942_conv_fwd_aot_capabilities(
    spec: Gfx942ConvFwdAotSpec,
) -> Gfx950ConvFwdCapabilities:
    """:func:`conv_fwd_aot_capabilities` of a hipkernel:Gfx942ConvFwdAot instance;
    another arch's instance raises ``TypeError``."""
    mismatch = _arch_mismatch(spec, "gfx942")
    if mismatch:
        raise TypeError(mismatch)
    return conv_fwd_aot_capabilities(spec)


def gfx950_conv_fwd_aot_batch_chunks(problem: Gfx950ConvFwdSpec) -> list[int] | None:
    """:func:`conv_fwd_aot_batch_chunks` on hipkernel:Gfx950ConvFwdAot."""
    return conv_fwd_aot_batch_chunks(problem)


def gfx942_conv_fwd_aot_batch_chunks(problem: Gfx950ConvFwdSpec) -> list[int] | None:
    """:func:`conv_fwd_aot_batch_chunks` on hipkernel:Gfx942ConvFwdAot."""
    return conv_fwd_aot_batch_chunks(problem)


def gfx950_conv_fwd_aot_serves(
    spec: Gfx950ConvFwdAotSpec, problem: Gfx950ConvFwdSpec
) -> tuple[bool, str]:
    """:func:`conv_fwd_aot_serves` for a hipkernel:Gfx950ConvFwdAot instance; another
    arch's instance serves nothing."""
    mismatch = _arch_mismatch(spec, "gfx950")
    if mismatch:
        return False, mismatch
    return conv_fwd_aot_serves(spec, problem)


def gfx942_conv_fwd_aot_serves(
    spec: Gfx942ConvFwdAotSpec, problem: Gfx950ConvFwdSpec
) -> tuple[bool, str]:
    """:func:`conv_fwd_aot_serves` for a hipkernel:Gfx942ConvFwdAot instance; another
    arch's instance serves nothing."""
    mismatch = _arch_mismatch(spec, "gfx942")
    if mismatch:
        return False, mismatch
    return conv_fwd_aot_serves(spec, problem)


def gfx950_conv_fwd_aot_runtime_candidates(
    problem: Gfx950ConvFwdSpec, specs: Sequence[Gfx950ConvFwdAotSpec]
) -> list[Gfx950ConvFwdAotSpec]:
    """:func:`conv_fwd_aot_runtime_candidates`: what hipkernel:Gfx950ConvFwdAot
    selects for ``problem``; another arch's instances are never candidates."""
    return conv_fwd_aot_runtime_candidates(
        problem, [spec for spec in specs if not _arch_mismatch(spec, "gfx950")]
    )


def gfx942_conv_fwd_aot_runtime_candidates(
    problem: Gfx950ConvFwdSpec, specs: Sequence[Gfx942ConvFwdAotSpec]
) -> list[Gfx942ConvFwdAotSpec]:
    """:func:`conv_fwd_aot_runtime_candidates`: what hipkernel:Gfx942ConvFwdAot
    selects for ``problem``; another arch's instances are never candidates."""
    return conv_fwd_aot_runtime_candidates(
        problem, [spec for spec in specs if not _arch_mismatch(spec, "gfx942")]
    )
