# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Implicit-GEMM 1x3x3 convolution on native NCDHW tensors (gfx950, gfx942).

Forward and backward-data in one launch: the activations are read and written in
place (NCDHW) and so is the filter (KCZYX), no layout copy before or after. The
depth planes are independent images.

* **Free axis M = ``rt`` image rows x ``ct`` pixels.** Rows are numbered through
  the planes and the batch, so a tile goes on in the next plane and small images
  leave no part of a tile empty. The last tile of a row is moved back to end with
  it (its pixels are then computed twice, with the same result).
* **Reduction K = (tap, channel)**, the channel fastest, ``ck`` channels per tile.
  A lane's eight reduction elements are eight channels of one pixel.
* **The input is staged once per pixel, not once per tap.** The LDS tile holds the
  input rows and columns the output tile's window reaches, channels last, and a
  tap is a constant offset into it. Neighbouring planes share one row of zeros.
  Rows and columns outside the image are never written and keep their initial
  zeros. With a stride of 2 the tile's even and odd columns are kept apart, so
  neighbouring output pixels stay neighbours in LDS.
* **Loads.** A thread reads eight pixels of eight channels into registers,
  transposes them there and stores eight whole 16-byte columns; the filter is
  handled the same way.
* **Backward-data, stride 2.** An output pixel uses the taps of its row's and
  column's parity. M counts 2 x 2 cells of output pixels: one accumulator per
  parity pair, and every tap adds to one of them.
* **K loop.** The global reads of the next ``ahead`` K tiles are in flight under a
  tile's MFMAs.

AOT: batch, extents, C and K are kernargs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F16, I32, IRBuilder, KernelDef, PtrType, Value
from rocke.helpers.atoms import MfmaAtom, mfma_atom
from rocke.helpers.geometry import WarpGrid
from rocke.helpers.magic_division import calculate_magic_numbers
from rocke.helpers.mfma_gemm_inner import decode_mfma_lanes
from rocke.helpers.spec import ceil_div, kernel_name_join
from rocke.helpers.spec import require_annotated_bool_fields

from kernels.common._conv_implicit_gemm_common import magic_divmod
from kernels.common.conv_direct_nchw_common import WideKMfma, ncdhw_arch_reason

__all__ = [
    "Ig2NcdhwProblem",
    "Ig2NcdhwSpec",
    "build_ig2_ncdhw",
    "ig2_ncdhw_arg_names",
    "ig2_ncdhw_arg_values",
    "ig2_ncdhw_reason",
]

_WAVE = 64
_RUN = 8  # elements of a 16-byte access
_TAPS = 3  # filter rows and columns
_OOB = (1 << 31) - 1
I32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class Ig2NcdhwProblem:
    """The layer: X ``[N][C][D][Hi][Wi]``, W ``[K][C][1][3][3]``, Y
    ``[N][K][D][Ho][Wo]``, in-plane pad 1."""

    N: int
    C: int
    K: int
    D: int
    Hi: int
    Wi: int
    sH: int = 1  # rows and columns
    dgrad: bool = False
    dtype: str = "fp16"

    @property
    def Ho(self) -> int:
        return (self.Hi - 1) // self.sH + 1

    @property
    def Wo(self) -> int:
        return (self.Wi - 1) // self.sH + 1


@dataclass(frozen=True)
class Ig2NcdhwSpec:
    dgrad: bool = False
    stride: int = 1
    rt: int = 8  # rows and pixels of a tile (cells of 2 x 2 for backward-data, s2)
    ct: int = 14
    tile_n: int = 64
    ck: int = 32  # reduction channels of a K tile
    warp_m: int = 1
    warp_n: int = 2
    atom: Tuple[int, int, int] = (16, 16, 32)
    nq: int = 2  # 8-pixel reads that cover an input row of the tile
    planes: int = 1  # plane borders a tile may cross
    ahead: int = 1  # K tiles whose global reads are in flight
    dtype: str = "fp16"
    name: str = "ig2_ncdhw"

    def __post_init__(self) -> None:
        require_annotated_bool_fields(self)

    @property
    def threads(self) -> int:
        return self.warp_m * self.warp_n * _WAVE

    @property
    def cells(self) -> bool:
        """An M element is a 2 x 2 cell of output pixels."""
        return self.dgrad and self.stride == 2

    @property
    def step(self) -> int:
        """Input pixels between neighbouring M elements."""
        return 1 if self.dgrad else self.stride

    @property
    def lead(self) -> int:
        """Input rows and columns the window reaches before its M element."""
        return 0 if self.cells else 1

    @property
    def tile_m(self) -> int:
        """``rt * ct`` rounded up to whole atoms; the extra rows are dropped."""
        g = self.warp_m * self.atom[0]
        return ceil_div(self.rt * self.ct, g) * g

    @property
    def patch_rows(self) -> int:
        return self.step * (self.rt - 1) + 2 + self.lead + self.planes

    @property
    def patch_cols(self) -> int:
        return self.step * (self.ct - 1) + 2 + self.lead

    def mfma(self) -> MfmaAtom:
        return mfma_atom(self.dtype, *self.atom)

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name,
            "dgrad" if self.dgrad else "fwd",
            f"s{self.stride}",
            f"t{self.rt}x{self.ct}x{self.tile_n}x{self.ck}",
            f"w{self.warp_m}x{self.warp_n}",
            f"a{self.atom[0]}",
            f"q{self.nq}",
            f"p{self.planes}",
            f"pg{self.ahead}",
            flags={"bf16": self.dtype == "bf16"},
        )

    def walk(self, p: Ig2NcdhwProblem) -> Tuple[int, int]:
        """Rows and pixels of a plane, as M counts them."""
        return (p.Ho, p.Wo) if self.cells or not self.dgrad else (p.Hi, p.Wi)

    def grid(self, p: Ig2NcdhwProblem) -> Tuple[int, int, int]:
        h, w = self.walk(p)
        rows = ceil_div(p.N * p.D * h, self.rt)
        return (
            ceil_div(p.C if self.dgrad else p.K, self.tile_n),
            rows * ceil_div(w, self.ct),
            1,
        )


@lru_cache(maxsize=None)
def _strides(rt: int, ct: int, cols: int, step: int, rows: int, k: int):
    """``(row, pixel)`` strides of the input tile in 16-byte columns: an odd pixel
    stride, and the row stride for which the eight lanes an LDS cycle serves
    (eight neighbouring M elements) meet the fewest shared banks."""
    pix = k | 1
    best = None
    for row in range(cols * pix, cols * pix + 8):
        hits = 0
        for g in range(0, rt * ct - 7, 8):
            at = {(m // ct * step * row + m % ct * pix) % 8 for m in range(g, g + 8)}
            hits += 8 - len(at)
        stores = 8 - len({r * row % 8 for r in range(min(8, rows))})
        if best is None or (hits + stores, row) < best[0]:
            best = (hits + stores, row), (row, pix)
    return best[1]


def _a_strides(spec: Ig2NcdhwSpec) -> Tuple[int, int]:
    """Elements between two rows, and two pixels, of the input tile."""
    row, pix = _strides(
        spec.rt, spec.ct, spec.patch_cols, spec.step, spec.patch_rows, spec.ck // _RUN
    )
    return row * _RUN, pix * _RUN


def _a_elems(spec: Ig2NcdhwSpec) -> int:
    """The input tile, and one column for what is stored nowhere."""
    return spec.patch_rows * _a_strides(spec)[0] + _RUN


def _b_row(spec: Ig2NcdhwSpec) -> int:
    """Elements of a filter row in LDS: an odd number of 16-byte columns."""
    return (_TAPS * _TAPS * spec.ck // _RUN | 1) * _RUN


def _c_shape(spec: Ig2NcdhwSpec) -> Tuple[int, int, int]:
    """``(output channel, class, output row)`` strides of the staged output."""
    line = ceil_div(spec.ct, _RUN) * _RUN
    part = line * spec.rt
    return part * (4 if spec.cells else 1) + _RUN, part, line


def ig2_ncdhw_reason(spec: Ig2NcdhwSpec, p=None, arch: str = "gfx950") -> "str | None":
    """Why ``spec`` cannot be built, or cannot serve ``p``; None when it can."""
    why = ncdhw_arch_reason(arch)
    if why:
        return why
    if spec.dtype not in ("fp16", "bf16"):
        return "fp16/bf16 only"
    if spec.atom not in ((32, 32, 16), (16, 16, 32)):
        return "atom must be 32x32x16 or 16x16x32"
    if spec.stride not in (1, 2):
        return "strides 1 and 2"
    if spec.rt < 1 or spec.ct < 4:
        return "empty tile"
    if spec.tile_n < 1 or spec.tile_n % (spec.warp_n * spec.atom[1]):
        return "tile_n does not divide into the waves' atoms"
    if spec.ck < 1 or spec.ck % spec.atom[2]:
        return "ck must be a multiple of the atom's K"
    if spec.threads > 1024 or not 1 <= spec.ahead <= 4:
        return "threads or ahead"
    if spec.nq < 1 or spec.planes < 0:
        return "nq or planes"
    lds = 2 * max(
        _a_elems(spec) + spec.tile_n * _b_row(spec),
        spec.tile_n * _c_shape(spec)[0] + _RUN,
    )
    if not ArchTarget.from_gfx(arch).fits_lds(lds):
        return "LDS too small"
    if p is None:
        return None
    if (p.dgrad, p.sH, p.dtype) != (spec.dgrad, spec.stride, spec.dtype):
        return "another direction, stride or data type"
    if min(p.N, p.C, p.K, p.D, p.Hi, p.Wi) < 1:
        return "empty tensor"
    if p.C % _RUN:  # the filter is read in blocks of eight C
        return "C must be a multiple of 8"
    if spec.cells and p.Wi % 2:
        return "s2 backward-data: odd width"
    h, w = spec.walk(p)
    if w < spec.ct:
        return "the row is shorter than the tile's"
    if ceil_div(spec.rt - 1, h) > spec.planes:
        return "the tile crosses too many planes"
    aw = p.Wo if p.dgrad else p.Wi
    # The longest stretch of an input row a tile reads.
    reach = 0
    for t in range(ceil_div(w, spec.ct)):
        first = min(t * spec.ct, w - spec.ct) * spec.step - spec.lead
        reach = max(reach, min(first + spec.patch_cols, aw) - max(first, 0))
    if reach > _RUN * spec.nq:
        return "nq reads do not cover an input row"
    x = p.N * p.C * p.D * p.Hi * p.Wi
    y = p.N * p.K * p.D * p.Ho * p.Wo
    if 2 * max(x, y, p.K * p.C * 9) > I32_MAX - 64:
        return "a tensor exceeds the i32 buffer range"
    return None


_DIVS = ("p_Tw", "p_Mh", "p_Av", "p_Dd")
_INTS = (
    "A_bytes B_bytes D_bytes p_Cr p_Cn p_Ah p_Aw p_Dh p_Dw p_Mw p_rows p_pln "
    "p_Tw p_Mh p_Av p_Dd"
).split() + [f"{d}_{s}" for d in _DIVS for s in ("mult", "shift")]


def ig2_ncdhw_arg_names() -> List[Tuple[str, str]]:
    return [("A", "a"), ("B", "b"), ("D", "d")] + [(n, "i32") for n in _INTS]


def ig2_ncdhw_arg_values(spec: Ig2NcdhwSpec, p: Ig2NcdhwProblem) -> Dict[str, int]:
    """The int kernargs of ``spec`` on ``p`` (the host mirrors this)."""
    x, y = (p.C, p.Hi, p.Wi), (p.K, p.Ho, p.Wo)
    (cr, ah, aw), (cn, dh, dw) = (y, x) if spec.dgrad else (x, y)
    h, w = spec.walk(p)
    planes = p.N * p.D
    out = dict(
        A_bytes=2 * planes * cr * ah * aw, B_bytes=2 * p.K * p.C * 9,
        D_bytes=2 * planes * cn * dh * dw, p_Cr=cr, p_Cn=cn, p_Ah=ah, p_Aw=aw,
        p_Dh=dh, p_Dw=dw, p_Mw=w, p_rows=planes * h, p_pln=planes,
        p_Tw=ceil_div(w, spec.ct), p_Mh=h, p_Av=ah + 1, p_Dd=p.D,
    )  # fmt: skip
    for name in _DIVS:
        mult, shift = calculate_magic_numbers(out[name])
        out[name + "_mult"] = mult - (1 << 32) if mult >= 1 << 31 else mult
        out[name + "_shift"] = shift
    return out


def build_ig2_ncdhw(spec: Ig2NcdhwSpec, *, arch: str = "gfx950") -> KernelDef:
    why = ig2_ncdhw_reason(spec, None, arch)
    if why:
        raise ValueError(f"ig2_ncdhw: {why}")
    ty = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    ptr = PtrType(ty, "global")
    A = b.param("A", ptr, noalias=True, readonly=True, align=16)
    Bp = b.param("B", ptr, noalias=True, readonly=True, align=16)
    D = b.param("D", ptr, noalias=True, writeonly=True, align=16)
    P = {n: b.param(n, I32) for n in _INTS}
    ci = b.const_i32
    c0, c1, c2, oob = ci(0), ci(1), ci(2), ci(_OOB)
    RT, CT, TN, CK = spec.rt, spec.ct, spec.tile_n, spec.ck
    ST, LEAD, T2 = spec.step, spec.lead, _TAPS * _TAPS
    threads, atom = spec.threads, spec.mfma()
    mma = WideKMfma(arch, atom)
    grid = WarpGrid.from_atom(
        atom, tile_m=spec.tile_m, tile_n=TN, tile_k=CK * T2,
        warp_m=spec.warp_m, warp_n=spec.warp_n,
    ).bind(b)  # fmt: skip
    tid, lane = grid.tid, grid.lane

    def dm(v: Value, n: str) -> Tuple[Value, Value]:
        return magic_divmod(b, v, P[n + "_mult"], P[n + "_shift"], P[n])

    def split(v: Value, d: int) -> Tuple[Value, Value]:
        if d == 1:
            return v, c0
        q = b.div(v, ci(d))
        return q, b.sub(v, b.mul(q, ci(d)))

    n0 = b.mul(b.block_id_x(), ci(TN))
    tr, tw = dm(b.block_id_y(), "p_Tw")
    row0 = b.mul(tr, ci(RT))
    w0 = b.smin(b.mul(tw, ci(CT)), b.sub(P["p_Mw"], ci(CT)))
    ra, rb = b.buffer_rsrc(A, P["A_bytes"]), b.buffer_rsrc(Bp, P["B_bytes"])
    rd = b.buffer_rsrc(D, P["D_bytes"])

    a_pln = b.mul(P["p_Ah"], P["p_Aw"])
    a_ch = b.mul(P["p_Dd"], a_pln)
    d_pln = b.mul(P["p_Dh"], P["p_Dw"])
    d_ch = b.mul(P["p_Dd"], d_pln)

    s_row, s_pix = _a_strides(spec)
    s_n = _b_row(spec)
    n_a = _a_elems(spec)
    A_lds = b.smem_alloc(ty, [1, n_a], name_hint="A_smem")
    B_lds = b.smem_alloc(ty, [1, TN * s_n], name_hint="B_smem")
    trash = ci(n_a - _RUN)
    ODD = (spec.patch_cols + 1) // 2  # s2: the odd columns follow the even ones

    def col_at(v: Value) -> Value:
        """LDS offset of a column of the input tile."""
        if ST == 2:
            half = b.lshr(v, c1)
            v = b.select(b.cmp_eq(b.land(v, c1), c0), half, b.add(half, ci(ODD)))
        return b.mul(v, ci(s_pix))

    def tap_at(row: int, col: int) -> int:
        return row * s_row + (col // 2 + col % 2 * ODD if ST == 2 else col) * s_pix

    # ---- input loader ----------------------------------------------------------
    # Input row h of plane p is virtual row p * (H + 1) + lead + h; the one left
    # over is the row of zeros between p and a neighbour. v0 and left are the
    # virtual row and the column the tile's window starts at.
    pl0, h0 = dm(row0, "p_Mh")
    v0 = b.add(b.mul(pl0, P["p_Av"]), b.mul(h0, ci(ST)))
    left = b.sub(b.mul(w0, ci(ST)), ci(LEAD))
    from_col = b.smax(left, c0)
    last_run = b.smax(b.sub(P["p_Aw"], ci(_RUN)), c0)
    CB = CK // _RUN
    jobs = CB * spec.nq * spec.patch_rows
    a_slots = []
    for e in range(ceil_div(jobs, threads)):
        i = b.add(tid, ci(e * threads))
        q, r = split(i, spec.patch_rows)
        cb, q = split(q, spec.nq)
        cb = b.mul(cb, ci(_RUN))
        pl, hv = dm(b.add(v0, r), "p_Av")
        h = b.sub(hv, ci(LEAD))
        ok = b.land(b.cmp_ult(h, P["p_Ah"]), b.cmp_lt(pl, P["p_pln"]))
        if (e + 1) * threads > jobs:
            ok = b.land(ok, b.cmp_lt(i, ci(jobs)))
        px = b.smin(b.add(from_col, b.mul(q, ci(_RUN))), last_run)
        n, d = dm(pl, "p_Dd")
        off = b.add(b.mul(n, b.mul(P["p_Cr"], a_ch)), b.mul(d, a_pln))
        off = b.add(off, b.add(b.mul(h, P["p_Aw"]), px))
        off = b.add(off, b.mul(cb, a_ch))
        base = b.add(b.mul(r, ci(s_row)), cb)
        at = []
        for j in range(_RUN):
            x = b.add(px, ci(j))
            v = b.sub(x, left)
            inside = b.land(b.cmp_lt(x, P["p_Aw"]), b.cmp_ult(v, ci(spec.patch_cols)))
            at.append(b.select(b.land(ok, inside), b.add(base, col_at(v)), trash))
        # A row shorter than the read: the range is checked per dword, so the read
        # that runs past the tensor's end can lose its last element. The threads
        # that stored its place store it again.
        end = b.sub(P["p_Aw"], c1)
        v = b.sub(end, left)
        own = b.land(ok, b.cmp_eq(h, b.sub(P["p_Ah"], c1)))
        own = b.land(own, b.cmp_eq(pl, b.sub(P["p_pln"], c1)))
        own = b.land(own, b.cmp_ult(v, ci(spec.patch_cols)))
        tail = b.add(b.mul(r, ci(s_row)), col_at(v))
        a_slots.append((b.mul(off, c2), cb, ok, at, own, tail))
    a_ch2 = b.mul(a_ch, c2)
    a_last = b.buffer_load(ra, b.sub(P["A_bytes"], c2), c0, ty)

    def load_a(k0: Value) -> List[Value]:
        room = b.sub(P["p_Cr"], k0)
        step = b.mul(k0, a_ch2)
        out = []
        for off, cb, ok, *_ in a_slots:
            v = b.select(b.land(ok, b.cmp_lt(cb, room)), off, oob)
            for j in range(_RUN):
                o = v
                if spec.dgrad and j:  # K may end inside a block of eight
                    o = b.select(b.cmp_lt(b.add(cb, ci(j)), room), v, oob)
                s = b.add(step, b.mul(a_ch2, ci(j))) if j else step
                out.append(b.buffer_load_vN(ra, o, s, ty, _RUN))
        return out

    def transpose(vals: List[Value]) -> List[Value]:
        return [
            b.vec_pack([b.vec_extract(v, i) for v in vals], ty) for i in range(_RUN)
        ]

    def store_a(k0: Value, vals: List[Value]) -> None:
        for s, (_o, _cb, _ok, at, *_) in enumerate(a_slots):
            for i, v in enumerate(transpose(vals[s * _RUN : (s + 1) * _RUN])):
                b.smem_store_vN(A_lds, [c0, at[i]], v, _RUN)
        last = b.sub(b.sub(P["p_Cr"], c1), k0)
        short = b.cmp_lt(P["p_Aw"], ci(_RUN))
        with b.scf_if(b.land(short, b.cmp_lt(last, ci(CK)))):
            for _o, cb, _ok, _at, own, tail in a_slots:
                with b.scf_if(b.land(own, b.cmp_ult(b.sub(last, cb), ci(_RUN)))):
                    b.smem_store_vN(A_lds, [c0, b.add(tail, last)], a_last, 1)

    # ---- filter loader ---------------------------------------------------------
    b_slots = []
    jobs_b = CB * (TN // _RUN) * T2 if spec.dgrad else CB * TN
    w_row2 = b.mul(b.mul(P["p_Cn"], ci(T2)), c2)
    for e in range(ceil_div(jobs_b, threads)):
        i = b.add(tid, ci(e * threads))
        mine = b.cmp_lt(i, ci(jobs_b)) if (e + 1) * threads > jobs_b else None
        if spec.dgrad:
            # W [K][C][9]: eight K of eight neighbours on the (C, tap) line
            q, s = split(i, T2 * (TN // _RUN))
            line, kb = b.mul(s, ci(_RUN)), b.mul(q, ci(_RUN))
            live = b.cmp_lt(b.add(n0, b.div(line, ci(T2))), P["p_Cn"])
            at = []
            for j in range(_RUN):
                nn, t = split(b.add(line, ci(j)), T2)
                at.append(b.add(b.add(b.mul(nn, ci(s_n)), b.mul(t, ci(CK))), kb))
            off = b.mul(b.add(b.mul(n0, ci(T2)), line), c2)
            off = b.add(off, b.mul(kb, w_row2))
        else:
            # W [K][C][9]: the taps of eight C of one K
            nn, q = split(i, CB)
            kb = b.mul(q, ci(_RUN))
            live = b.cmp_lt(b.add(n0, nn), P["p_Cn"])
            off = b.add(b.mul(b.add(n0, nn), P["p_Cr"]), kb)
            off = b.mul(off, ci(2 * T2))
            at = b.add(b.mul(nn, ci(s_n)), kb)
            at = [b.add(at, ci(t * CK)) if t else at for t in range(T2)]
        live = live if mine is None else b.land(live, mine)
        b_slots.append((off, kb, live, at, mine))

    def load_b(k0: Value) -> List[Value]:
        room, out = b.sub(P["p_Cr"], k0), []
        step = b.mul(k0, w_row2 if spec.dgrad else ci(2 * T2))
        for off, kb, live, _at, _mine in b_slots:
            v = b.select(b.land(live, b.cmp_lt(kb, room)), off, oob)
            for j in range(_RUN if spec.dgrad else T2):
                o, s = v, step
                if spec.dgrad and j:
                    o = b.select(b.cmp_lt(b.add(kb, ci(j)), room), v, oob)
                    s = b.add(step, b.mul(w_row2, ci(j)))
                elif j:
                    o = b.add(v, ci(16 * j))
                out.append(b.buffer_load_vN(rb, o, s, ty, _RUN))
        return out

    def store_b(vals: List[Value]) -> None:
        per = len(vals) // len(b_slots)
        for s, (_off, _kb, _live, at, mine) in enumerate(b_slots):
            vs = vals[s * per : (s + 1) * per]
            if spec.dgrad:
                rows = transpose(vs)
            else:
                flat = [b.vec_extract(v, i) for v in vs for i in range(_RUN)]
                rows = [
                    b.vec_pack([flat[c * T2 + t] for c in range(_RUN)], ty)
                    for t in range(T2)
                ]
            if mine is None:
                for a, v in zip(at, rows):
                    b.smem_store_vN(B_lds, [c0, a], v, _RUN)
                continue
            with b.scf_if(mine):
                for a, v in zip(at, rows):
                    b.smem_store_vN(B_lds, [c0, a], v, _RUN)

    # ---- MFMAs -----------------------------------------------------------------
    MM, NN = grid.mfmas_per_warp_m, grid.mfmas_per_warp_n
    dec = decode_mfma_lanes(b, atom, lane)
    wm, wn = grid.warp_m_off(b), grid.warp_n_off(b)
    kb = b.mul(dec.k_blk, ci(_RUN))
    tail_m = spec.tile_m != RT * CT

    def pixel(m: Value) -> Tuple[Value, Value]:
        return split(b.smin(m, ci(RT * CT - 1)) if tail_m else m, CT)

    # The window of an M row starts one row later for every plane border before it.
    fa_at = []
    for x in range(MM):
        r, c = pixel(b.add(b.add(wm, dec.m_in_atom), ci(x * atom.m)))
        pl, h = dm(b.add(row0, r), "p_Mh")
        v = b.sub(b.add(b.mul(pl, P["p_Av"]), b.mul(h, ci(ST))), v0)
        fa_at.append(b.add(b.add(b.mul(v, ci(s_row)), b.mul(c, ci(s_pix))), kb))
    fb_at = [
        b.add(b.mul(b.add(b.add(wn, dec.n_in_atom), ci(x * atom.n)), ci(s_n)), kb)
        for x in range(NN)
    ]

    def tap(ty_: int, tx: int) -> Tuple[int, int]:
        """``(accumulator class, offset in the input tile)`` of a filter tap."""
        if not spec.dgrad:
            return 0, tap_at(ty_, tx)
        if spec.stride == 1:
            return 0, tap_at(2 - ty_, 2 - tx)
        return 2 * (ty_ != 1) + (tx != 1), tap_at(int(ty_ == 0), int(tx == 0))

    CLS = 4 if spec.cells else 1

    def mfma_phase(accs: List[Value]) -> List[Value]:
        accs = list(accs)
        for t in range(T2):
            cls, shift = tap(t // _TAPS, t % _TAPS)
            for k in range(0, CK, atom.k):
                fa, fb = (
                    [
                        b.smem_load_vN(src, c0, b.add(a, ci(o + k)), dtype=ty, n=_RUN)
                        for a in starts
                    ]
                    for src, starts, o in (
                        (A_lds, fa_at, shift),
                        (B_lds, fb_at, t * CK),
                    )
                )
                for x in range(MM * NN):
                    y = cls * MM * NN + x
                    accs[y] = mma.emit(b, fa[x // NN], fb[x % NN], accs[y])
        return accs

    ahead = spec.ahead
    first = [load_a(ci(q * CK)) + load_b(ci(q * CK)) for q in range(ahead)]

    # The zeros outside the image, once.
    z8 = b.zero_vec(ty, _RUN)
    lines = n_a // _RUN
    for e in range(ceil_div(lines, threads)):
        i = b.add(tid, ci(e * threads))
        i = b.smin(i, ci(lines - 1)) if (e + 1) * threads > lines else i
        b.smem_store_vN(A_lds, [c0, b.mul(i, ci(_RUN))], z8, _RUN)
    b.sync_lds_only()

    zero = b.zero_vec_f32(atom.c_per_lane)
    nx = MM * NN * CLS
    per, na = len(first[0]), len(a_slots) * _RUN
    names = [f"acc{i}" for i in range(nx)] + [f"pg{i}" for i in range(ahead * per)]
    init = [zero] * nx + [v for tile in first for v in tile]
    # One phase per tile in flight: every tile keeps its registers, so none of
    # the pending reads is moved (a move would wait for it).
    loop = b.scf_for_iter(
        c0, P["p_Cr"], ci(ahead * CK), list(zip(names, init)), iv_name="k0"
    )
    with loop as (k0, it):
        accs, pending = list(it[:nx]), []
        for q in range(ahead):
            kq = b.add(k0, ci(q * CK)) if q else k0
            tile = it[nx + q * per : nx + (q + 1) * per]
            store_a(kq, tile[:na])
            store_b(tile[na:])
            b.sync_lds_only()
            nxt = b.add(kq, ci(ahead * CK))
            pending += load_a(nxt) + load_b(nxt)
            accs = mfma_phase(accs)
            b.sync_lds_only()
        b.scf_yield(*accs, *pending)
    accs = list(loop.results)[:nx]

    # ---- output ----------------------------------------------------------------
    c_row, c_cls, c_line = _c_shape(spec)
    C_lds = b.smem_alloc(ty, [1, TN * c_row + _RUN], name_hint="C_smem")
    b.sync()
    for y, acc in enumerate(accs):
        cls, x = divmod(y, MM * NN)
        half = (
            b.vec_trunc_f32_to_bf16(acc) if ty is BF16 else b.vec_trunc_f32_to_f16(acc)
        )
        for i in range(atom.c_per_lane):
            am, an = atom.lane_to_output(b, lane, i)
            m = b.add(wm, b.add(ci(x // NN * atom.m), am))
            n = b.add(wn, b.add(ci(x % NN * atom.n), an))
            r, c = pixel(m)
            at = b.add(b.mul(n, ci(c_row)), b.add(b.mul(r, ci(c_line)), c))
            at = b.add(at, ci(cls * c_cls)) if cls else at
            if tail_m:
                at = b.select(b.cmp_lt(m, ci(RT * CT)), at, ci(TN * c_row))
            b.smem_store_vN(C_lds, [c0, at], b.vec_extract(half, i), 1)
    b.sync()

    # A thread stores one row of one output channel, in runs of ``run`` pixels.
    run = 4 if spec.cells or CT < _RUN else _RUN
    starts = [min(s, CT - run) for s in range(0, CT, run)]

    def store_row(i: Value, mine: "Value | None") -> None:
        nn, r = split(i, RT)
        pl, h = dm(b.add(row0, r), "p_Mh")
        n, d = dm(pl, "p_Dd")
        ch = b.add(n0, nn)
        ok = b.land(b.cmp_lt(b.add(row0, r), P["p_rows"]), b.cmp_lt(ch, P["p_Cn"]))
        ok = b.land(ok, mine) if mine is not None else ok
        base = b.add(b.mul(n, b.mul(P["p_Cn"], d_ch)), b.mul(ch, d_ch))
        base = b.add(base, b.mul(d, d_pln))
        at = b.add(b.mul(nn, ci(c_row)), b.mul(r, ci(c_line)))

        def line(cls: int) -> List[Value]:
            o = b.add(at, ci(cls * c_cls)) if cls else at
            got = [
                b.smem_load_vN(C_lds, c0, b.add(o, ci(s)) if s else o, dtype=ty, n=_RUN)
                for s in range(0, CT, _RUN)
            ]
            return [b.vec_extract(v, j) for v in got for j in range(_RUN)]

        k = 2 if spec.cells else 1
        for pa in range(k):
            hh, live = h, ok
            if spec.cells:
                hh = b.add(b.mul(h, c2), ci(pa))
                live = b.land(ok, b.cmp_lt(hh, P["p_Dh"])) if pa else ok
                pairs = zip(line(2 * pa), line(2 * pa + 1))
                el = [v for pair in pairs for v in pair]
            else:
                el = line(0)
            off = b.add(b.add(base, b.mul(hh, P["p_Dw"])), b.mul(w0, ci(k)))
            off = b.select(live, b.mul(off, c2), oob)
            for s in starts:
                v = b.vec_pack(el[k * s : k * (s + run)], ty)
                b.buffer_store_vN(rd, off, ci(2 * k * s), v)

    total = TN * RT
    for e in range(ceil_div(total, threads)):
        i = b.add(tid, ci(e * threads))
        mine = None
        if (e + 1) * threads > total:
            mine = b.cmp_lt(i, ci(total))
            i = b.smin(i, ci(total - 1))
        store_row(i, mine)
    b.ret()
    return b.kernel
