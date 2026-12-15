# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Polyphase native-NCHW wgrad for the small-channel stride-2 stems (gfx950).

A stride-2 stem (``C`` <= 4 input channels, an odd ``R x R`` filter, padding
``P``) runs badly through :mod:`kernels.common.conv_direct_nchw_wgrad`: the
input channels are the MFMA N operand, so ``C = 3`` pads every atom to 16
and 13/16 of the matrix work is wasted on each of the ``R * R`` taps.

This module rewrites the stem as a stride-1 problem over the 2 x 2 input
phases: with ``X_ab[n, c, i, j] = X[n, c, 2i + a, 2j + b]`` (a, b in {0, 1})
the tap ``(y, x)`` of output ``(ho, wo)`` reads phase
``(a, b) = ((y - P) mod 2, (x - P) mod 2)`` at ``(ho + ty - pad, wo + tx -
pad)``, ``ty = (y - P + 2 * pad) // 2`` -- a ``T x T`` stride-1 filter
(``T = (R + 1) / 2`` taps per axis after the phase offset, ``pad = ceil(P /
2)``) over ``4 * C`` channels. The 7x7 stride-2 stem becomes a 4x4
stride-1 wgrad over 12 channels: 16 instead of 49 taps per channel tile and
12 of 16 MFMA columns used.

The plan (:func:`stem_plan_steps`) has three launches:

1. :func:`build_stem_phase_split` -- one pass over ``X`` writing the phase
   image ``Xp [N][4C][H/2][W/2]`` (16-byte loads and stores) and zeroing the
   phase-domain ``dW'`` the atomics of step 2 accumulate into;
2. the existing ``direct_nchw_wgrad`` binary of the ``T x T`` / pad ``pad`` /
   stride 1 filter on :class:`StemPhaseProblem` (``Ho = H``, ``Wo = W`` of
   the phase image: the phase filter's padding is one-sided, so its output
   extent is pinned to the original ``Ho x Wo``, an extent the binary takes
   as a kernarg);
3. :func:`build_stem_gather` -- ``dW[k][c][y][x] = dW'[k][4c + 2a + b][ty][tx]``
   (the phase taps outside the ``R x R`` filter are dropped).

The patch wgrad (``KH = KW = stride = F`` in {4, 8, 16}, no padding) takes
the same split with ``factor = F`` (a space-to-depth into ``C * F * F``
channels in KCYX order): its wgrad is then the 1x1 stride-1
``direct_nchw_wgrad`` over the ``H/F x W/F`` image, whose KC dW is the patch
filter's KCYX dW element for element -- two launches, no gather, dY and the
split image both read along unit-stride rows (:func:`patch_s2d_problem`).

Default-off: nothing in the existing grids or labels changes; the cells are
listed by :func:`stem_wgrad_cells` / :func:`patch_wgrad_cells`, the split
degrees served by :func:`stem_splits` / :func:`patch_splits`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from rocke.core.ir import BF16, F16, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

from kernels.common.conv_direct_grouped import DirectConvProblem

_BLOCK = 256
_VEC = 16  # input elements per phase-split thread (two 8-element outputs)
_DTYPES = ("fp16", "bf16")


@dataclass(frozen=True)
class StemPhaseProblem(DirectConvProblem):
    """The phase-domain problem: ``H x W`` is the phase image and the output
    extent equals it (the phase filter's padding is one-sided)."""

    @property
    def Ho(self) -> int:  # type: ignore[override]
        return self.H

    @property
    def Wo(self) -> int:  # type: ignore[override]
        return self.W


def stem_phase_geometry(R: int, P: int) -> Tuple[int, int]:
    """``(T, pad)``: phase-filter taps per axis and its leading padding."""
    pad = (P + 1) // 2
    lo = -pad
    hi = (R - 1 - P) // 2
    return hi - lo + 1, pad


def stem_reason(p: DirectConvProblem) -> Optional[str]:
    """Why ``p`` is not a polyphase stem row, or ``None``."""
    if p.groups != 1:
        return "groups must be 1"
    if p.stride != 2:
        return "stride 2 only"
    if p.KH != p.KW or p.KH % 2 == 0 or p.PAD != p.PAD_W:
        return "square odd filter, one padding"
    if p.is_dilated:
        return "no dilation"
    if p.total_c > 4:
        return "C <= 4 only"
    if p.dtype not in _DTYPES:
        return f"dtype {p.dtype}"
    if p.H % 2 or p.W % 16:
        return "even H and W % 16 (16-element phase-split runs, phase Wo % 8)"
    if p.Ho != p.H // 2 or p.Wo != p.W // 2:
        return "the output extent must be the phase image's"
    return None


def stem_phase_problem(p: DirectConvProblem) -> StemPhaseProblem:
    """The ``T x T`` stride-1 phase problem of stem row ``p``."""
    T, pad = stem_phase_geometry(p.KH, p.PAD)
    return StemPhaseProblem(
        N=p.N,
        H=p.H // 2,
        W=p.W // 2,
        groups=1,
        cpg=4 * p.total_c,
        kpg=p.total_k,
        KH=T,
        KW=T,
        PAD=pad,
        stride=1,
        dtype=p.dtype,
    )


# ---------------------------------------------------------------------------
# Step 1: phase split (+ zero the phase-domain dW')
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StemPhaseSplitSpec:
    """``factor`` x ``factor`` space-to-depth of NCHW ``X``: 2 for the
    stride-2 stems, the stride of a patch filter (4, 8, 16) for the patch
    wgrad (:func:`patch_s2d_problem`)."""

    dtype: str = "fp16"
    factor: int = 2
    name: str = "conv_nchw_stem_phase_split"

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name,
            f"f{self.factor}" if self.factor != 2 else "",
            "bf16" if self.dtype == "bf16" else "",
        )

    @staticmethod
    def grid(p: DirectConvProblem) -> Tuple[int, int, int]:
        n16 = p.N * p.total_c * p.H * p.W // _VEC
        return (ceil_div(n16, _BLOCK), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def stem_phase_split_signature(spec: StemPhaseSplitSpec) -> list:
    dt = "bf16" if spec.dtype == "bf16" else "f16"
    return (
        SignatureBuilder()
        .ptr("X", dt)
        .ptr("Xp", dt)
        .ptr("Z", dt)
        .scalar("n16", "i32")
        .scalar("H", "i32")
        .scalar("W", "i32")
        .scalar("z8", "i32")
        .build()
    )


def stem_phase_split_values(
    X_ptr, Xp_ptr, Z_ptr, p: DirectConvProblem, z_elems: int
) -> dict:
    return {
        "X": int(X_ptr),
        "Xp": int(Xp_ptr),
        "Z": int(Z_ptr),
        "n16": p.N * p.total_c * p.H * p.W // _VEC,
        "H": p.H,
        "W": p.W,
        "z8": z_elems // 8,
    }


def build_stem_phase_split(spec: StemPhaseSplitSpec, arch: str = "gfx950") -> KernelDef:
    """``Xp[n][(c*F + a)*F + b][i][j] = X[n][c][F*i + a][F*j + b]`` (``F`` =
    ``factor``); threads below ``z8`` also zero eight elements of ``Z`` each.

    One thread: 16 consecutive elements of one input row (one 32-byte load)
    -> ``F`` runs of ``16 / F`` columns (one store each). Needs ``W % 16 ==
    0`` and ``H % F == 0`` (:func:`stem_reason`, :func:`patch_reason`).
    """
    if spec.dtype not in _DTYPES:
        raise ValueError(f"dtype {spec.dtype!r}")
    F = spec.factor
    if F not in (2, 4, 8, 16):
        raise ValueError(f"factor {F} must be 2, 4, 8 or 16")
    nv = _VEC // F
    et = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    x = b.param("X", PtrType(et, "global"), noalias=True, readonly=True, align=16)
    xp = b.param("Xp", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    z = b.param("Z", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    n16 = b.param("n16", I32)
    H = b.param("H", I32)
    W = b.param("W", I32)
    z8 = b.param("z8", I32)

    def ci(v):
        return b.const_i32(v)

    g = b.add(b.mul(b.block_id_x(), ci(_BLOCK)), b.thread_id_x())
    with b.scf_if(b.cmp_lt(g, z8)):
        b.global_store_vN(z, b.mul(g, ci(8)), b.zero_vec(et, 8), 8, align=16)
    with b.scf_if(b.cmp_lt(g, n16)):
        e0 = b.mul(g, ci(_VEC))
        row = b.div(e0, W)
        w0 = b.sub(e0, b.mul(row, W))
        nc = b.div(row, H)
        h = b.sub(row, b.mul(nc, H))
        a = b.mod(h, ci(F))
        i2 = b.div(h, ci(F))
        H2 = b.div(H, ci(F))
        W2 = b.div(W, ci(F))
        plane = b.mul(H2, W2)
        v = b.global_load_vN(x, e0, et, _VEC, align=32)
        ch = b.mul(b.add(b.mul(nc, ci(F)), a), ci(F))
        o = b.add(
            b.add(b.mul(ch, plane), b.mul(i2, W2)),
            b.div(w0, ci(F)),
        )
        for q in range(F):
            oq = b.add(o, b.mul(ci(q), plane)) if q else o
            if nv == 1:
                b.global_store(xp, oq, b.vec_extract(v, q), align=2)
            else:
                run = b.vec_pack([b.vec_extract(v, q + F * j) for j in range(nv)], et)
                b.global_store_vN(xp, oq, run, nv, align=2 * nv)
    return b.kernel


def patch_reason(p: DirectConvProblem) -> Optional[str]:
    """Why ``p`` is not a patch row the space-to-depth plan serves, or ``None``."""
    F = p.stride
    if p.groups != 1 or p.is_dilated:
        return "groups 1, no dilation"
    if F not in (4, 8, 16) or p.KH != F or p.KW != F or p.PAD or p.PAD_W:
        return "KH == KW == stride in {4, 8, 16}, no padding"
    if p.dtype not in _DTYPES:
        return f"dtype {p.dtype}"
    if p.H % F or p.W % 16:
        return "H % stride and W % 16"
    return None


def patch_s2d_problem(p: DirectConvProblem) -> DirectConvProblem:
    """The 1x1 stride-1 wgrad over the ``C * F * F`` space-to-depth channels
    of patch row ``p``: its KC dW is ``p``'s KCYX dW, element for element."""
    F = p.stride
    return DirectConvProblem(
        N=p.N,
        H=p.H // F,
        W=p.W // F,
        groups=1,
        cpg=p.total_c * F * F,
        kpg=p.total_k,
        KH=1,
        KW=1,
        PAD=0,
        stride=1,
        dtype=p.dtype,
    )


# ---------------------------------------------------------------------------
# Step 3: gather dW from the phase-domain dW'
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StemGatherSpec:
    R: int = 7
    P: int = 3
    dtype: str = "fp16"
    name: str = "conv_nchw_stem_wgrad_gather"

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name, f"r{self.R}p{self.P}", "bf16" if self.dtype == "bf16" else ""
        )

    def grid(self, p: DirectConvProblem) -> Tuple[int, int, int]:
        n = p.total_k * p.total_c * self.R * self.R
        return (ceil_div(n, _BLOCK), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def stem_gather_signature(spec: StemGatherSpec) -> list:
    dt = "bf16" if spec.dtype == "bf16" else "f16"
    return (
        SignatureBuilder()
        .ptr("Wp", dt)
        .ptr("dW", dt)
        .scalar("n", "i32")
        .scalar("C", "i32")
        .build()
    )


def stem_gather_values(
    Wp_ptr, dW_ptr, spec: StemGatherSpec, p: DirectConvProblem
) -> dict:
    return {
        "Wp": int(Wp_ptr),
        "dW": int(dW_ptr),
        "n": p.total_k * p.total_c * spec.R * spec.R,
        "C": p.total_c,
    }


def build_stem_gather(spec: StemGatherSpec, arch: str = "gfx950") -> KernelDef:
    """``dW[k][c][y][x] = dW'[k][4c + 2a + b][ty][tx]`` (see the module doc)."""
    if spec.dtype not in _DTYPES:
        raise ValueError(f"dtype {spec.dtype!r}")
    et = BF16 if spec.dtype == "bf16" else F16
    R, P = spec.R, spec.P
    T, pad = stem_phase_geometry(R, P)
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    wp = b.param("Wp", PtrType(et, "global"), noalias=True, readonly=True, align=2)
    dw = b.param("dW", PtrType(et, "global"), noalias=True, writeonly=True, align=2)
    n = b.param("n", I32)
    C = b.param("C", I32)

    def ci(v):
        return b.const_i32(v)

    o = b.add(b.mul(b.block_id_x(), ci(_BLOCK)), b.thread_id_x())
    with b.scf_if(b.cmp_lt(o, n)):
        t = b.mod(o, ci(R * R))
        kc = b.div(o, ci(R * R))
        y = b.div(t, ci(R))
        xx = b.mod(t, ci(R))
        uy = b.add(y, ci(2 * pad - P))
        ux = b.add(xx, ci(2 * pad - P))
        c = b.mod(kc, C)
        k = b.div(kc, C)
        ch = b.add(
            b.add(b.mul(k, b.mul(C, ci(4))), b.mul(c, ci(4))),
            b.add(b.mul(b.mod(uy, ci(2)), ci(2)), b.mod(ux, ci(2))),
        )
        src = b.add(
            b.mul(b.add(b.mul(ch, ci(T)), b.div(uy, ci(2))), ci(T)),
            b.div(ux, ci(2)),
        )
        b.global_store(dw, o, b.global_load(wp, src, et, align=2), align=2)
    return b.kernel


# ---------------------------------------------------------------------------
# AOT cells of the phase-domain direct_nchw_wgrad binary
# ---------------------------------------------------------------------------

_CM = dict(tile_c=16, waves_c=1, c_mask=True)


def stem_wgrad_cells(R: int = 7) -> List[dict]:
    """Knob dicts of the ``direct_nchw_wgrad`` phase binaries of the ``R x
    R`` stride-2 stems: 7x7 -> 4x4 / pad 2 and 3x3 -> 2x2 / pad 1, stride 1,
    over 4C = 12 channels (the cells that won a corpus stem row out of a
    wider tile / wave / epilogue sweep; all "lds" epilogue)."""
    if R == 7:
        rows = (
            (64, 1, 2, 4, {}),
            (64, 1, 4, 4, {}),
            (64, 2, 2, 4, {}),
            (32, 1, 4, 4, {}),
        )
    elif R == 3:
        rows = (
            (16, 1, 2, 4, {}),
            (16, 1, 2, 8, {}),
            (32, 1, 2, 8, {}),
            (64, 2, 2, 4, {}),
            (32, 1, 2, 4, {"lds_buffers": 2}),
        )
    else:
        rows = ()
    return [
        dict(_CM, tile_m=tm, waves_m=wm, waves_t=wt, tile_h=th, epilogue="lds", **x)
        for tm, wm, wt, th, x in rows
    ]


def patch_wgrad_cells() -> List[dict]:
    """Knob dicts of the 1x1 / stride-1 ``direct_nchw_wgrad`` binaries the
    patch rows' space-to-depth problem takes (``C * F * F`` = 48 or 768
    channels: wide channel tiles, whole-row spatial tiles; ``w_tail`` for an
    output width that is not a multiple of 8)."""
    return [
        dict(tile_m=64, tile_c=64, tile_h=8, tile_w=16),
        dict(tile_m=64, tile_c=64, tile_h=8, tile_w=16, w_tail=True),
        dict(tile_m=128, tile_c=128, tile_h=4, tile_w=32),
        # The 4x4 stride-4 patches: C * 16 = 48 channels (one 48-wide tile).
        dict(tile_m=64, waves_m=2, tile_c=48, waves_c=1, tile_h=4, tile_w=32),
        dict(tile_m=64, waves_m=2, tile_c=48, waves_c=1, tile_h=8, tile_w=32),
        dict(tile_m=64, waves_m=2, tile_c=48, waves_c=1, tile_h=4, tile_w=64),
    ]


# Split degrees worth timing (the ``split`` kernarg of the phase / 1x1
# binary): 128 .. 4096 workgroups. The stem's phase binaries add one 16-bit
# partial per split into dW' (packed atomics): capped at 1024 for fp16
# (measured rel. error 0.008 at 1024 vs 0.019 at 4096 on the 1024^2 stem,
# tolerance 0.05) and 128 for bf16 (0.03 - 0.09 at 512 - 1024 on the 480 x
# 640 3x3 stem).
_STEM_SPLITS = (32, 64, 128, 256, 512, 1024)
_STEM_MAX_SPLIT = {"fp16": 1024, "bf16": 128}
_PATCH_SPLITS = (1, 2, 4, 8, 16, 32, 64, 128)


def stem_splits(spec) -> List[int]:
    gx, gy, _ = spec.grid(1)
    cap = _STEM_MAX_SPLIT[spec.problem.dtype]
    return [
        d
        for d in _STEM_SPLITS
        if d <= min(cap, spec.n_tiles) and 128 <= gx * gy * d <= 4096
    ] or [min(cap, max(d for d in _STEM_SPLITS if d <= spec.n_tiles))]


def patch_splits(spec) -> List[int]:
    gx, gy, _ = spec.grid(1)
    return [
        d for d in _PATCH_SPLITS if d <= spec.n_tiles and 128 <= gx * gy * d <= 4096
    ] or [1]
