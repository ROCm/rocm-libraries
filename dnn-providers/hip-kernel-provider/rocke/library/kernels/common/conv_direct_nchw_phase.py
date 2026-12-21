# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Phase-split native-NCHW plans for stride-2 rows (gfx950).

Two stride-2 shapes lose MFMA or bandwidth in the direct native-NCHW
families; both become stride-1 problems of the existing emitters over a
rearranged input:

* **Stem forward** (``C`` <= 4, odd ``R x R`` filter, stride 2; the 7x7 /
  pad 3 stems): with the 2 x 2 input phases ``X_ab[n, c, i, j] = X[n, c,
  2i + a, 2j + b]`` the stride-2 forward is the ``T x T`` stride-1 forward
  over ``4 * C`` phase channels (:mod:`kernels.common.conv_direct_nchw_stem_wgrad`
  derives the geometry: 7x7 / pad 3 -> 4x4 / pad 2, 16 instead of 49 taps
  per channel chunk and 12 of 16 reduction lanes used instead of 3 of 8).
  The plan is the stem-wgrad phase split (``z8 = 0``: nothing zeroed) and the
  existing ``direct_nchw_fwd`` binary of the phase filter on
  :class:`~kernels.common.conv_direct_nchw_stem_wgrad.StemPhaseProblem`
  (output extent pinned to the original ``Ho x Wo``; the extents are
  kernargs, :func:`pin_out_extent` rewrites them). The weights take a
  plan-time repack (:func:`stem_fwd_phase_weights`, like the family's KRSC
  repack): ``W'[k][4c + 2a + b][ty][tx] = W[k][c][2ty + a + P - 2pad][2tx +
  b + P - 2pad]`` (zero outside the filter).
* **Pointwise stride 2** (1x1, no padding): only phase ``(0, 0)`` is read.
  :func:`build_subsample` writes ``Xs[n][c][i][j] = X[n][c][2i][2j]`` (any
  ``H x W``) and the 1x1 stride-1 problem :func:`pw_s2_problem` over ``Ho x
  Wo`` runs on the existing forward / wgrad binaries: the forward stages
  whole unit-stride rows instead of every other column, the wgrad reads both
  operands along unit-stride rows.

Default-off: new cells and one new helper kernel only; no existing knob,
label or binary changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from rocke.core.ir import BF16, F16, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.magic_division import (
    calculate_magic_numbers,
    do_magic_division_dynamic,
)
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_stem_wgrad import (
    stem_phase_geometry,
    stem_phase_problem,
    stem_reason,
)

_BLOCK = 256
_SS_E = 8  # subsample: elements per thread (block-strided: every load / store of a wave is one contiguous run)
_DTYPES = ("fp16", "bf16")

__all__ = [
    "SubsampleSpec",
    "build_subsample",
    "pin_out_extent",
    "pw_s2_problem",
    "pw_s2_reason",
    "pw_s2_fwd_cells",
    "pw_s2_wgrad_cells",
    "stem_fwd_cells",
    "stem_fwd_phase_problem",
    "stem_fwd_phase_weights",
    "stem_fwd_reason",
    "subsample_signature",
    "subsample_values",
]


# ---------------------------------------------------------------------------
# Stem forward
# ---------------------------------------------------------------------------


def stem_fwd_reason(p: DirectConvProblem) -> Optional[str]:
    """Why ``p`` is not a polyphase stem forward row, or ``None``."""
    return stem_reason(p)


def stem_fwd_phase_problem(p: DirectConvProblem):
    """The ``T x T`` stride-1 forward problem over the phase image."""
    return stem_phase_problem(p)


def stem_fwd_phase_weights(W, R: int, P: int):
    """Numpy ``[K][C][R][R]`` -> the phase filter ``[K][4C][T][T]`` (plan
    time, untimed like the family's KRSC repack)."""
    import numpy as np

    T, pad = stem_phase_geometry(R, P)
    K, C = W.shape[0], W.shape[1]
    out = np.zeros((K, 4 * C, T, T), dtype=W.dtype)
    for y in range(R):
        uy = y + 2 * pad - P
        for x in range(R):
            ux = x + 2 * pad - P
            for c in range(C):
                out[:, 4 * c + 2 * (uy % 2) + (ux % 2), uy // 2, ux // 2] = W[
                    :, c, y, x
                ]
    return out


def pin_out_extent(vals: dict, natural: dict) -> dict:
    """Launch values of a phase problem with its output extent pinned:
    ``vals`` = the phase problem's (natural ``Ho``), ``natural`` = those of a
    problem with the same input / filter whose geometry gives the pinned
    ``Ho x Wo``; the output-extent keys are taken from ``natural``."""
    out = dict(vals)
    for k, v in natural.items():
        if k in ("p_Ho", "p_Wo") or (
            k.startswith("p_magic_") and ("Ho" in k or "Wo" in k)
        ):
            out[k] = v
    return out


_FWD_CM8 = dict(atom="32x32x8", ck=8, stage_group=4, lds_pad=0, c_mask=True)
_FWD_CM16 = dict(atom="32x32x16", ck=16, stage_group=4, lds_pad=0, c_mask=True)


def stem_fwd_cells() -> List[dict]:
    """Knob dicts of the ``direct_nchw_fwd`` binaries of the 7x7 / pad 3
    stem's phase filter (4x4 / pad 2 / stride 1 over 12 channels, c_mask):
    the cells that won a corpus stem row out of a 9-cell atom / ck / tile
    sweep: one 16-deep chunk on 32x32x16)."""
    return [dict(_FWD_CM16, lds_pad=8)]


# ---------------------------------------------------------------------------
# Pointwise stride 2: subsample + 1x1 stride 1
# ---------------------------------------------------------------------------


def pw_s2_reason(p: DirectConvProblem) -> Optional[str]:
    """Why ``p`` is not a 1x1 stride-2 row the subsample plan serves."""
    if p.groups != 1 or p.is_dilated:
        return "groups 1, no dilation"
    if p.KH != 1 or p.KW != 1 or p.PAD or p.PAD_W or p.stride != 2:
        return "1x1, no padding, stride 2"
    if p.dtype not in _DTYPES:
        return f"dtype {p.dtype}"
    return None


def pw_s2_problem(p: DirectConvProblem, flat: bool = False) -> DirectConvProblem:
    """The 1x1 stride-1 problem over the subsampled ``Ho x Wo`` image; with
    ``flat`` the image is viewed as one ``1 x Ho*Wo`` row (a 1x1 stride-1
    conv does not see the spatial shape): whole 32-multiple position tiles
    along the flat axis instead of ``Wo``-wide rows that waste the tail of
    every row's last tile (65 -> 96 columns)."""
    H, W = (1, p.Ho * p.Wo) if flat else (p.Ho, p.Wo)
    return DirectConvProblem(
        N=p.N,
        H=H,
        W=W,
        groups=1,
        cpg=p.total_c,
        kpg=p.total_k,
        KH=1,
        KW=1,
        PAD=0,
        stride=1,
        dtype=p.dtype,
    )


@dataclass(frozen=True)
class SubsampleSpec:
    dtype: str = "fp16"
    name: str = "conv_nchw_subsample2"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, "bf16" if self.dtype == "bf16" else "")

    @staticmethod
    def grid(p: DirectConvProblem) -> Tuple[int, int, int]:
        return (ceil_div(p.N * p.total_c * p.Ho * p.Wo, _BLOCK * _SS_E), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def subsample_signature(spec: SubsampleSpec) -> list:
    dt = "bf16" if spec.dtype == "bf16" else "f16"
    return (
        SignatureBuilder()
        .ptr("X", dt)
        .ptr("Xs", dt)
        .ptr("Z", dt)
        .scalar("n", "i32")
        .scalar("H", "i32")
        .scalar("W", "i32")
        .scalar("Ho", "i32")
        .scalar("Wo", "i32")
        .scalar("z8", "i32")
        .scalar("mWo", "i32")
        .scalar("sWo", "i32")
        .scalar("mHo", "i32")
        .scalar("sHo", "i32")
        .build()
    )


def _magic(name: str, d: int) -> dict:
    m, sh = calculate_magic_numbers(d)
    return {f"m{name}": m - (1 << 32) if m >= (1 << 31) else m, f"s{name}": sh}


def subsample_values(
    X_ptr, Xs_ptr, Z_ptr, p: DirectConvProblem, z_elems: int = 0
) -> dict:
    return {
        "X": int(X_ptr),
        "Xs": int(Xs_ptr),
        "Z": int(Z_ptr),
        "z8": z_elems // 8,
        **_magic("Wo", p.Wo),
        **_magic("Ho", p.Ho),
        "n": p.N * p.total_c * p.Ho * p.Wo,
        "H": p.H,
        "W": p.W,
        "Ho": p.Ho,
        "Wo": p.Wo,
    }


def build_subsample(spec: SubsampleSpec, arch: str = "gfx950") -> KernelDef:
    """``Xs[n][c][i][j] = X[n][c][2i][2j]``: ``_SS_E`` elements per thread,
    block-strided (the lanes of a wave read every other element of one or two
    rows and store a contiguous run; all loads issued before the stores);
    element slots below ``z8`` also zero eight elements of ``Z``
    each (the wgrad's atomic dW, as the stem phase split)."""
    if spec.dtype not in _DTYPES:
        raise ValueError(f"dtype {spec.dtype!r}")
    et = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    x = b.param("X", PtrType(et, "global"), noalias=True, readonly=True, align=2)
    xs = b.param("Xs", PtrType(et, "global"), noalias=True, writeonly=True, align=2)
    z = b.param("Z", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    n = b.param("n", I32)
    H = b.param("H", I32)
    W = b.param("W", I32)
    Ho = b.param("Ho", I32)
    Wo = b.param("Wo", I32)
    z8 = b.param("z8", I32)
    mWo, sWo = b.param("mWo", I32), b.param("sWo", I32)
    mHo, sHo = b.param("mHo", I32), b.param("sHo", I32)

    def ci(v):
        return b.const_i32(v)

    g0 = b.add(b.mul(b.block_id_x(), ci(_BLOCK * _SS_E)), b.thread_id_x())
    gs = [b.add(g0, ci(q * _BLOCK)) if q else g0 for q in range(_SS_E)]
    last = b.sub(n, ci(1))
    vals = []
    for g in gs:  # all loads first (clamped in range), then the guarded stores
        gc = b.smin(g, last)
        # Magic-number divides (host pairs): the flat index -> (plane, i, j).
        row = do_magic_division_dynamic(b, gc, mWo, sWo)
        j = b.sub(gc, b.mul(row, Wo))
        nc = do_magic_division_dynamic(b, row, mHo, sHo)
        i = b.sub(row, b.mul(nc, Ho))
        src = b.add(
            b.mul(b.add(b.mul(nc, H), b.mul(i, ci(2))), W),
            b.mul(j, ci(2)),
        )
        vals.append(b.global_load(x, src, et, align=2))
    for g, v in zip(gs, vals):
        with b.scf_if(b.cmp_lt(g, n)):
            b.global_store(xs, g, v, align=2)
        with b.scf_if(b.cmp_lt(g, z8)):
            b.global_store_vN(z, b.mul(g, ci(8)), b.zero_vec(et, 8), 8, align=16)
    return b.kernel


def pw_s2_fwd_cells() -> List[dict]:
    """``direct_nchw_fwd`` 1x1 / stride-1 binaries for the flat subsampled
    image (:func:`pw_s2_problem` ``flat``: one row, ``tile_i`` 1, wide
    position and output-channel tiles; ``w_tail`` for ``Ho*Wo % 8 != 0``)
    and the flat dgrad view: the winners of a 14-cell tile_j / tile_k / ck
    sweep."""
    base = dict(atom="32x32x16", ck=32, stage_group=4, lds_pad=8, tile_i=1, waves_n=1)
    return [
        dict(base, tile_j=128, tile_k=256, waves_m=4),
        dict(base, tile_j=128, tile_k=256, waves_m=4, w_tail=True),
        dict(base, tile_j=64, tile_k=256, waves_m=4, w_tail=True),
    ]


def pw_s2_wgrad_cells() -> List[dict]:
    """``direct_nchw_wgrad`` 1x1 / stride-1 binaries for the subsampled
    image: 2-D tiles (``Wo % 8 == 0``) and one-row tiles of the flat view
    (:func:`pw_s2_problem` ``flat``); the winners of a 9-cell sweep."""
    return [
        dict(tile_m=128, tile_c=64, tile_h=8, tile_w=16),
        dict(tile_m=64, tile_c=64, tile_h=8, tile_w=16),
        dict(tile_m=64, tile_c=32, waves_c=1, tile_h=8, tile_w=16),
        dict(tile_m=128, tile_c=64, tile_h=1, tile_w=64),
        dict(tile_m=64, tile_c=64, tile_h=1, tile_w=128),
        dict(tile_m=64, tile_c=32, waves_c=1, tile_h=1, tile_w=128),
    ]


# ---------------------------------------------------------------------------
# Pointwise stride 2, dgrad: 1x1 stride-1 dgrad + scatter into phase (0, 0)
# ---------------------------------------------------------------------------


def pw_s2_dgrad_reason(p: DirectConvProblem) -> Optional[str]:
    """Why ``p`` is not a 1x1 stride-2 dgrad row the scatter plan serves."""
    why = pw_s2_reason(p)
    if why:
        return why
    if p.W % 2:
        return "even W (pair stores)"
    return None


def pw_s2_dgrad_problem(p: DirectConvProblem) -> DirectConvProblem:
    """The 1x1 stride-1 dgrad of ``p`` as a forward problem: ``dXs =
    W^T dY`` over the flat ``1 x Ho*Wo`` image (reduction ``K``, outputs
    ``C``; the weights take the plan-time transpose ``[C][K]``)."""
    return DirectConvProblem(
        N=p.N,
        H=1,
        W=p.Ho * p.Wo,
        groups=1,
        cpg=p.total_k,
        kpg=p.total_c,
        KH=1,
        KW=1,
        PAD=0,
        stride=1,
        dtype=p.dtype,
    )


@dataclass(frozen=True)
class ScatterSpec:
    dtype: str = "fp16"
    name: str = "conv_nchw_scatter2"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, "bf16" if self.dtype == "bf16" else "")

    @staticmethod
    def grid(p: DirectConvProblem) -> Tuple[int, int, int]:
        return (ceil_div(p.N * p.total_c * p.H * p.W // 2, _BLOCK * _SS_E), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def scatter_signature(spec: ScatterSpec) -> list:
    dt = "bf16" if spec.dtype == "bf16" else "f16"
    return (
        SignatureBuilder()
        .ptr("Xs", dt)
        .ptr("dX", dt)
        .scalar("n", "i32")
        .scalar("H", "i32")
        .scalar("W2", "i32")
        .scalar("Ho", "i32")
        .scalar("Wo", "i32")
        .scalar("mW2", "i32")
        .scalar("sW2", "i32")
        .scalar("mH", "i32")
        .scalar("sH", "i32")
        .build()
    )


def scatter_values(Xs_ptr, dX_ptr, p: DirectConvProblem) -> dict:
    return {
        "Xs": int(Xs_ptr),
        "dX": int(dX_ptr),
        "n": p.N * p.total_c * p.H * p.W // 2,
        "H": p.H,
        "W2": p.W // 2,
        "Ho": p.Ho,
        "Wo": p.Wo,
        **_magic("W2", p.W // 2),
        **_magic("H", p.H),
    }


def build_scatter(spec: ScatterSpec, arch: str = "gfx950") -> KernelDef:
    """``dX[n][c][h][w] = Xs[n][c][h/2][w/2]`` at even ``(h, w)``, zero
    elsewhere: the whole ``dX`` (the zero fill included) as column pairs
    ``(2j, 2j + 1)`` -- one dword store each, ``(Xs value, 0)`` on even rows
    and ``(0, 0)`` on odd ones; ``_SS_E`` pairs per thread, block-strided,
    loads before stores. Needs an even ``W``."""
    if spec.dtype not in _DTYPES:
        raise ValueError(f"dtype {spec.dtype!r}")
    et = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    xs = b.param("Xs", PtrType(et, "global"), noalias=True, readonly=True, align=2)
    dx = b.param("dX", PtrType(et, "global"), noalias=True, writeonly=True, align=4)
    n = b.param("n", I32)
    H = b.param("H", I32)
    W2 = b.param("W2", I32)
    Ho = b.param("Ho", I32)
    Wo = b.param("Wo", I32)
    mW2, sW2 = b.param("mW2", I32), b.param("sW2", I32)
    mH, sH = b.param("mH", I32), b.param("sH", I32)

    def ci(v):
        return b.const_i32(v)

    zero2 = b.zero_vec(et, 2)
    zero = b.vec_extract(zero2, 0)
    g0 = b.add(b.mul(b.block_id_x(), ci(_BLOCK * _SS_E)), b.thread_id_x())
    gs = [b.add(g0, ci(q * _BLOCK)) if q else g0 for q in range(_SS_E)]
    last = b.sub(n, ci(1))
    vals = []
    for g in gs:
        gc = b.smin(g, last)
        row = do_magic_division_dynamic(b, gc, mW2, sW2)
        j = b.sub(gc, b.mul(row, W2))
        nc = do_magic_division_dynamic(b, row, mH, sH)
        h = b.sub(row, b.mul(nc, H))
        even = b.cmp_eq(b.land(h, ci(1)), ci(0))
        src = b.add(b.mul(b.add(b.mul(nc, Ho), b.lshr(h, ci(1))), Wo), j)
        src = b.select(even, src, ci(0))
        v = b.global_load(xs, src, et, align=2)
        vals.append(b.select(even, v, zero))
    for g, v in zip(gs, vals):
        with b.scf_if(b.cmp_lt(g, n)):
            b.global_store_vN(
                dx, b.mul(g, ci(2)), b.vec_pack([v, zero], et), 2, align=4
            )
    return b.kernel


def pw_s2_dgrad_cells() -> List[dict]:
    """``direct_nchw_fwd`` 1x1 / stride-1 binaries of the flat dgrad view
    (shared with :func:`pw_s2_fwd_cells`)."""
    return pw_s2_fwd_cells()
