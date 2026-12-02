# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Depth-fold helpers for a single-channel 3x3x3 dgrad and forward convolution.

A 3-D dgrad of a one-channel input (``C == 1``, a 3-wide depth filter, unit
depth stride and dilation, depth padding 1) is, plane by plane, the 2-D stem
dgrad of a 3-channel image: with ``W'[k, y, x, d] = W[k, d, y, x, 0]`` (the
depth tap becomes the channel) the 2-D dgrad of ``dY[n, e]`` writes
``Z[n * D + e, h, w, d]``, the contribution of output plane ``e`` through depth
tap ``d`` to input plane ``e + d - 1``. The input gradient then is the overlap-add

    dX[n, p, h, w] = sum_d Z[n * D + p + 1 - d, h, w, d]

over the taps whose plane lies in ``[0, D)``. The dense 2-D stem kernel does
the arithmetic; the two kernels here are the passes around it:

``weights``     ``W[K, Z, Y, X]`` -> ``W'[K, Y, X, Z]`` (a transpose of the
                two inner axes of ``[K, Z, Y*X]``; ``C == 1`` makes the
                channel axis vanish).
``overlap_add`` ``Z`` -> ``dX`` (above); grid ``(ceil(H*W / block), D, N)``,
                one thread per input pixel, every ``dX`` element written.

Both are fp32 (an fp32 or TF32 problem's storage type); the TF32 path
accumulates ``Z`` in fp32 as well.

The forward pass folds the same way: the depth taps of the input are stacked
into channels, ``X'[n * D + d, h, w, t] = X[n, d + t - 1, h, w]`` (zero outside
``[0, D)``), and with the same ``W'`` the 2-D stem forward over ``N * D`` planes
is ``y`` itself (``y[n * D + d]`` is output plane ``d``). The ``gather`` kernel
builds ``X'``; ``weights`` builds ``W'`` as above.

``gather``      ``X[N, D, H, W]`` -> ``X'[N * D, H, W, Z]``; grid
                ``(ceil(H*W / block), D, N)``, one thread per pixel, all
                ``Z`` taps of it.

Kernel signatures::

    weights:      w_ptr f32 ro, wt_ptr f32 wo, elems i32 (K*Z*Y*X), taps i32 (Z),
                  yx i32 (Y*X), w_bytes i32, wt_bytes i32
    overlap_add:  z_ptr f32 ro, dx_ptr f32 wo, pix i32 (H*W), depth i32 (D),
                  z_bytes i32, dx_bytes i32
    gather:       x_ptr f32 ro, xs_ptr f32 wo, pix i32 (H*W), depth i32 (D),
                  x_bytes i32, xs_bytes i32
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Optional, Tuple

from rocke.core.ir import F32, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

from kernels.common._conv_implicit_gemm_common import ConvProblem

DEPTH_FOLD_KINDS = ("weights", "overlap_add", "gather")
# The depth filter the fold is built for.
DEPTH_FOLD_TAPS = 3
DEPTH_FOLD_BLOCK_SIZES = (64, 128, 256, 512, 1024)
# The block the benchmarks launch the helpers with.
DEPTH_FOLD_BLOCK = 256


def dgrad_depth_fold_reason(p: ConvProblem) -> Optional[str]:
    """Why ``p`` does not run as a depth-folded dgrad, or ``None`` when it does.

    The fold is exact for a one-channel, ungrouped 3-D problem with a
    :data:`DEPTH_FOLD_TAPS`-deep filter, unit depth stride and dilation and
    depth padding 1 (so ``Do == Di`` and the overlap-add spans one plane each
    way). Height and width are untouched: the 2-D problem keeps their filter,
    stride, padding and dilation.
    """
    if not p.is_3d:
        return "not a 3-D problem"
    if p.groups != 1 or p.C != 1:
        return f"needs one input channel and one group (C={p.C}, groups={p.groups})"
    if p.Z != DEPTH_FOLD_TAPS:
        return f"needs a {DEPTH_FOLD_TAPS}-deep filter (Z={p.Z})"
    if p.sD != 1 or p.dD != 1 or p.pD != 1:
        return f"needs depth stride 1, dilation 1, padding 1 ({p.sD}, {p.dD}, {p.pD})"
    return None


def compile_depth_fold(kind: str, arch: str = "gfx950"):
    """The compiled helper ``kind`` (``rocke.compile_kernel``'s artefact: ``hsaco``,
    ``kernel_name``), built once per process."""
    from rocke import compile_kernel

    key = (kind, arch)
    if key not in _COMPILED:
        spec = DgradDepthFoldSpec(kind=kind, block_size=DEPTH_FOLD_BLOCK)
        _COMPILED[key] = compile_kernel(build_conv_dgrad_depth_fold(spec), arch=arch)
    return _COMPILED[key]


_COMPILED: dict = {}


def dgrad_depth_fold_problem(p: ConvProblem) -> ConvProblem:
    """The 2-D problem whose dgrad is ``p``'s per depth plane: ``N * D`` planes
    of ``Z`` input channels (the depth taps), same filter, stride, padding and
    dilation in height and width. Raises ``ValueError`` if ``p`` does not fold."""
    why = dgrad_depth_fold_reason(p)
    if why is not None:
        raise ValueError(f"cannot depth-fold the dgrad of {p.short()}: {why}")
    return dc_replace(
        p,
        N=p.N * p.Di,
        C=p.Z,
        Di=None,
        Z=None,
        sD=None,
        pD=None,
        dD=None,
    )


# The forward pass folds under the same gate onto the same 2-D problem.
fwd_depth_fold_reason = dgrad_depth_fold_reason
fwd_depth_fold_problem = dgrad_depth_fold_problem


@dataclass(frozen=True)
class DgradDepthFoldSpec:
    """One depth-fold helper binary."""

    kind: str = "overlap_add"
    block_size: int = 256
    name: str = "conv_dgrad_depth_fold"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, self.kind, f"b{self.block_size}", "fp32")

    def validate(self) -> None:
        if self.kind not in DEPTH_FOLD_KINDS:
            raise ValueError(
                f"kind must be one of {DEPTH_FOLD_KINDS} (got {self.kind})"
            )
        if self.block_size not in DEPTH_FOLD_BLOCK_SIZES:
            raise ValueError(
                f"block_size must be one of {DEPTH_FOLD_BLOCK_SIZES} "
                f"(got {self.block_size})"
            )


def _build_weights(spec: DgradDepthFoldSpec, b: IRBuilder) -> None:
    w_ptr = b.param(
        "w_ptr", PtrType(F32, "global"), noalias=True, readonly=True, align=4
    )
    wt_ptr = b.param(
        "wt_ptr", PtrType(F32, "global"), noalias=True, writeonly=True, align=4
    )
    elems = b.param("elems", I32)
    taps = b.param("taps", I32)
    yx = b.param("yx", I32)
    _w_bytes = b.param("w_bytes", I32)  # ABI boundary
    _wt_bytes = b.param("wt_bytes", I32)  # ABI boundary

    # One thread per destination element o = (k * YX + yx_i) * Z + d.
    o = b.add(b.mul(b.block_id_x(), b.const_i32(spec.block_size)), b.thread_id_x())
    with b.scf_if(b.cmp_lt(o, elems)):
        d = b.mod(o, taps)
        t = b.div(o, taps)
        yx_i = b.mod(t, yx)
        k = b.div(t, yx)
        src = b.add(b.mul(b.add(b.mul(k, taps), d), yx), yx_i)
        b.global_store(wt_ptr, o, b.global_load_f32(w_ptr, src), align=4)


def _build_overlap_add(spec: DgradDepthFoldSpec, b: IRBuilder) -> None:
    z_ptr = b.param(
        "z_ptr", PtrType(F32, "global"), noalias=True, readonly=True, align=4
    )
    dx_ptr = b.param(
        "dx_ptr", PtrType(F32, "global"), noalias=True, writeonly=True, align=4
    )
    pix = b.param("pix", I32)
    depth = b.param("depth", I32)
    _z_bytes = b.param("z_bytes", I32)  # ABI boundary
    _dx_bytes = b.param("dx_bytes", I32)  # ABI boundary

    # Grid (pixel blocks, depth planes, batch).
    p = b.add(b.mul(b.block_id_x(), b.const_i32(spec.block_size)), b.thread_id_x())
    d = b.block_id_y()
    n = b.block_id_z()
    with b.scf_if(b.cmp_lt(p, pix)):
        plane = b.add(b.mul(n, depth), d)
        zero = b.const_i32(0)
        acc = None
        for tap in range(DEPTH_FOLD_TAPS):
            # Output plane e = d + 1 - tap feeds input plane d through tap.
            e = b.sub(b.add(d, b.const_i32(1)), b.const_i32(tap))
            valid = b.land(b.cmp_ge(e, zero), b.cmp_lt(e, depth))
            # Past the volume the load is clamped onto plane d and masked.
            e_ok = b.select(valid, e, d)
            z_idx = b.add(
                b.mul(
                    b.add(b.mul(n, depth), e_ok),
                    b.mul(pix, b.const_i32(DEPTH_FOLD_TAPS)),
                ),
                b.add(b.mul(p, b.const_i32(DEPTH_FOLD_TAPS)), b.const_i32(tap)),
            )
            v = b.select(valid, b.global_load_f32(z_ptr, z_idx), b.const_f32(0.0))
            acc = v if acc is None else b.fadd(acc, v)
        b.global_store(dx_ptr, b.add(b.mul(plane, pix), p), acc, align=4)


def _build_gather(spec: DgradDepthFoldSpec, b: IRBuilder) -> None:
    x_ptr = b.param(
        "x_ptr", PtrType(F32, "global"), noalias=True, readonly=True, align=4
    )
    xs_ptr = b.param(
        "xs_ptr", PtrType(F32, "global"), noalias=True, writeonly=True, align=4
    )
    pix = b.param("pix", I32)
    depth = b.param("depth", I32)
    _x_bytes = b.param("x_bytes", I32)  # ABI boundary
    _xs_bytes = b.param("xs_bytes", I32)  # ABI boundary

    # Grid (pixel blocks, depth planes, batch).
    p = b.add(b.mul(b.block_id_x(), b.const_i32(spec.block_size)), b.thread_id_x())
    d = b.block_id_y()
    n = b.block_id_z()
    with b.scf_if(b.cmp_lt(p, pix)):
        plane = b.add(b.mul(n, depth), d)
        zero = b.const_i32(0)
        out_base = b.mul(
            b.add(b.mul(plane, pix), p), b.const_i32(DEPTH_FOLD_TAPS)
        )
        for tap in range(DEPTH_FOLD_TAPS):
            # Tap ``tap`` of output plane d reads input plane e = d + tap - 1.
            e = b.sub(b.add(d, b.const_i32(tap)), b.const_i32(1))
            valid = b.land(b.cmp_ge(e, zero), b.cmp_lt(e, depth))
            # Past the volume the load is clamped onto plane d and masked.
            e_ok = b.select(valid, e, d)
            src = b.add(b.mul(b.add(b.mul(n, depth), e_ok), pix), p)
            v = b.select(valid, b.global_load_f32(x_ptr, src), b.const_f32(0.0))
            b.global_store(xs_ptr, b.add(out_base, b.const_i32(tap)), v, align=4)


def build_conv_dgrad_depth_fold(
    spec: DgradDepthFoldSpec,
    *,
    arch: str = "gfx950",  # noqa: ARG001 -- reserved for future arch dispatch
) -> KernelDef:
    spec.validate()
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.block_size
    if spec.kind == "weights":
        _build_weights(spec, b)
    elif spec.kind == "gather":
        _build_gather(spec, b)
    else:
        _build_overlap_add(spec, b)
    return b.kernel


def depth_fold_weights_grid(
    spec: DgradDepthFoldSpec, elems: int
) -> Tuple[int, int, int]:
    """Grid of the weight transpose over ``elems`` = ``K * Z * Y * X`` elements."""
    return (max(1, ceil_div(elems, spec.block_size)), 1, 1)


def depth_fold_overlap_add_grid(
    spec: DgradDepthFoldSpec, n: int, depth: int, pixels: int
) -> Tuple[int, int, int]:
    """Grid of the overlap-add and of the gather: pixel blocks, depth planes,
    batch."""
    return (max(1, ceil_div(pixels, spec.block_size)), depth, n)


def depth_fold_signature(spec: DgradDepthFoldSpec) -> list:
    """Kernel signature list for :class:`KernelLauncher`."""
    sb = SignatureBuilder()
    if spec.kind == "weights":
        return (
            sb.ptr("w_ptr", "fp32")
            .ptr("wt_ptr", "fp32")
            .scalar("elems", "i32")
            .scalar("taps", "i32")
            .scalar("yx", "i32")
            .scalar("w_bytes", "i32")
            .scalar("wt_bytes", "i32")
            .build()
        )
    if spec.kind == "gather":
        return (
            sb.ptr("x_ptr", "fp32")
            .ptr("xs_ptr", "fp32")
            .scalar("pix", "i32")
            .scalar("depth", "i32")
            .scalar("x_bytes", "i32")
            .scalar("xs_bytes", "i32")
            .build()
        )
    return (
        sb.ptr("z_ptr", "fp32")
        .ptr("dx_ptr", "fp32")
        .scalar("pix", "i32")
        .scalar("depth", "i32")
        .scalar("z_bytes", "i32")
        .scalar("dx_bytes", "i32")
        .build()
    )
