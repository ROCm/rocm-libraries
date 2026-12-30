# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Implicit-GEMM 3x1x1 and 1x1x1 convolution on native NCDHW tensors (gfx950, gfx942).

Forward and backward-data in one launch: the activations are read and written in
place (NCDHW) and so is the filter (KCZYX), no layout copy before or after.

* **Free axis M = runs of pixels.** With no in-plane filter extent and in-plane
  stride 1, the pixels of one channel of one depth plane are one contiguous
  line, whatever the filter's depth taps do. M counts runs of ``mv`` pixels of
  such a line, ``ceil(line / mv)`` per line; the last run of a line is moved
  back to end with the line (its pixels are then computed twice, with the same
  result), so a run never leaves its line and every access is ``mv`` wide.
  With ``s2`` (1x1x1, stride 2 on every axis) the line is a row of the smaller
  image and a run covers ``2 * mv`` pixels of the larger one.
* **Reduction K = (channel, depth tap)**, the tap fastest, as the filter stores
  it: a forward filter row is one contiguous run of ``C * Z`` elements. A tap
  outside the image reads zero. ``tile_k`` is a multiple of the taps, so a
  loader slot keeps its tap and moves by whole channels from K tile to K tile.
* **Loads.** A thread reads ``akv`` runs of ``mv`` pixels (one per reduction
  index) into registers, transposes them there and writes K-contiguous pieces
  into the LDS tile. A backward-data filter ``[K][C][Z]`` has its free axis (C)
  inside the reduction axis (K) and is read the same way, ``bcv`` channels with
  their taps per reduction channel.
* **K loop.** The global reads of the next ``ahead`` K tiles are in flight
  under a tile's MFMAs: a small layer has few tiles, each as long as a read's
  latency.
* **Stores.** The output tile is staged transposed in LDS and stored in runs of
  ``mv`` pixels; an ``s2`` backward-data store also writes the zeros between.

AOT: batch, extents, C, K, the depth stride and pad are kernargs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F16, I32, IRBuilder, KernelDef, PtrType, Value
from rocke.helpers.atoms import MfmaAtom, mfma_atom
from rocke.helpers.geometry import WarpGrid
from rocke.helpers.magic_division import calculate_magic_numbers
from rocke.helpers.mfma_gemm_inner import decode_mfma_lanes
from rocke.helpers.spec import ceil_div, require_annotated_bool_fields

from kernels.common._conv_implicit_gemm_common import magic_divmod
from kernels.common.conv_direct_nchw_common import WideKMfma, ncdhw_arch_reason

__all__ = [
    "IgNcdhwProblem",
    "IgNcdhwSpec",
    "build_ig_ncdhw",
    "ig_ncdhw_arg_names",
    "ig_ncdhw_arg_values",
    "ig_ncdhw_reason",
]

_WAVE = 64
_LDS_PAD = 8  # elements past each LDS row: neighbouring rows start on other banks
_OOB = (1 << 31) - 1
I32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class IgNcdhwProblem:
    """The layer: X ``[N][C][Di][Hi][Wi]``, W ``[K][C][Z]``, Y ``[N][K][Do]..``."""

    N: int
    C: int
    K: int
    Di: int
    Hi: int
    Wi: int
    Z: int = 3
    sD: int = 1
    sH: int = 1  # rows and columns
    pD: int = 1
    dgrad: bool = False
    dtype: str = "fp16"

    @property
    def Do(self) -> int:
        return (self.Di + 2 * self.pD - self.Z) // self.sD + 1

    @property
    def Ho(self) -> int:
        return (self.Hi - 1) // self.sH + 1

    @property
    def Wo(self) -> int:
        return (self.Wi - 1) // self.sH + 1


@dataclass(frozen=True)
class IgNcdhwSpec:
    dgrad: bool = False
    kz: int = 3  # depth taps of the filter
    s2: bool = False  # 1x1x1, stride 2 on every axis
    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 96
    warp_m: int = 2
    warp_n: int = 2
    atom: Tuple[int, int, int] = (32, 32, 16)
    mv: int = 8  # pixels of a run
    akv: int = 3  # reduction indices a thread's activation read covers
    bcv: int = 8  # backward-data filter read: output channels
    ahead: int = 1  # K tiles whose global reads are in flight
    dtype: str = "fp16"
    swizzle: bool = False  # chiplet-aware tile order
    name: str = "ig_ncdhw"

    def __post_init__(self) -> None:
        require_annotated_bool_fields(self)

    @property
    def threads(self) -> int:
        return self.warp_m * self.warp_n * _WAVE

    def mfma(self) -> MfmaAtom:
        return mfma_atom(self.dtype, *self.atom)

    @property
    def bkc(self) -> int:
        """Reduction channels of a thread's backward-data filter read."""
        return self.tile_n * (self.tile_k // self.kz) // (self.threads * self.bcv)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        return kernel_name_join(
            self.name,
            "dgrad" if self.dgrad else "fwd",
            f"z{self.kz}",
            f"t{self.tile_m}x{self.tile_n}x{self.tile_k}",
            f"w{self.warp_m}x{self.warp_n}",
            "a%dx%dx%d" % self.atom,
            f"mv{self.mv}",
            f"akv{self.akv}",
            flags={
                f"bcv{self.bcv}": self.dgrad,
                f"pg{self.ahead}": self.ahead > 1,
                "s2": self.s2,
                "swz": self.swizzle,
                "bf16": self.dtype == "bf16",
            },
        )

    def line(self, p: IgNcdhwProblem) -> Tuple[int, int, int]:
        """``(planes, rows, line)`` of the M axis of one image: the output's
        planes, one row per plane unless ``s2``, whose rows are the lines."""
        if self.s2:
            return p.Do, p.Ho, p.Wo
        planes = p.Di if self.dgrad else p.Do
        if self.kz == 1:  # every plane of a channel is one line
            return 1, 1, planes * p.Ho * p.Wo
        return planes, 1, p.Ho * p.Wo

    def runs(self, p: IgNcdhwProblem) -> int:
        d, h, line = self.line(p)
        return p.N * d * h * ceil_div(line, self.mv)

    def grid(self, p: IgNcdhwProblem) -> Tuple[int, int, int]:
        n = p.C if self.dgrad else p.K
        return (
            ceil_div(n, self.tile_n),
            ceil_div(self.runs(p) * self.mv, self.tile_m),
            1,
        )


def _lds_elems(rows: int, cols: int, run: int) -> int:
    """Elements of an LDS tile: every row is padded by one 16-byte column, and so
    is every ``run`` rows. The lanes of a wave write rows ``run`` apart, which
    the row pad alone puts on the same bank."""
    return rows * (cols + _LDS_PAD) + ceil_div(rows, run) * _LDS_PAD


def ig_ncdhw_reason(spec: IgNcdhwSpec, p=None, arch: str = "gfx950") -> "str | None":
    """Why ``spec`` cannot be built, or cannot serve ``p``; None when it can."""
    why = ncdhw_arch_reason(arch)
    if why:
        return why
    if spec.dtype not in ("fp16", "bf16"):
        return "fp16/bf16 only"
    if spec.kz not in (1, 3) or (spec.s2 and spec.kz != 1):
        return "3x1x1, or 1x1x1 with an optional stride of 2"
    m, n, k = spec.atom
    if (m, n, k) not in ((32, 32, 16), (16, 16, 32)):
        return "atom must be 32x32x16 or 16x16x32"
    if spec.tile_m % (spec.warp_m * m) or spec.tile_n % (spec.warp_n * n):
        return "the tile does not divide into the waves' atoms"
    if spec.tile_k % k or spec.tile_k % spec.kz:
        return "tile_k must be a multiple of the atom's K and of the depth taps"
    if spec.threads > 1024:
        return "more than 1024 threads"
    if not 1 <= spec.ahead <= 4:
        return "ahead must be 1..4"
    if spec.mv not in (4, 8):
        return "mv must be 4 or 8"
    if spec.akv < 1 or (spec.akv % spec.kz and spec.kz > 1):
        return "akv must hold whole channels"
    if spec.tile_k % spec.akv or (spec.kz == 1 and spec.akv not in (1, 2, 4, 8)):
        return "akv does not divide tile_k"
    if spec.tile_m * spec.tile_k % (spec.threads * spec.mv * spec.akv):
        return "the activation tile does not divide over the threads"
    if spec.dgrad:
        if spec.bcv not in (4, 8) or spec.tile_n % spec.bcv:
            return "bcv must be 4 or 8"
        if spec.bkc < 1 or spec.bkc * spec.threads * spec.bcv != (
            spec.tile_n * (spec.tile_k // spec.kz)
        ):
            return "the filter tile does not divide over the threads"
        if spec.tile_k // spec.kz % spec.bkc:
            return "the filter read does not divide the tile's channels"
    elif spec.tile_n * spec.tile_k // 8 % spec.threads:
        return "the filter tile does not divide over the threads"
    if spec.tile_m * spec.tile_n // spec.mv % 64:
        return "the output tile does not divide over a wave"
    lds = 2 * max(
        _lds_elems(spec.tile_m, spec.tile_k, spec.mv)
        + _lds_elems(spec.tile_n, spec.tile_k, spec.bcv),
        spec.tile_n * (spec.tile_m + _LDS_PAD),
    )
    if not ArchTarget.from_gfx(arch).fits_lds(lds):
        return "LDS too small"
    if p is None:
        return None
    if (p.dgrad, p.Z, p.dtype) != (spec.dgrad, spec.kz, spec.dtype):
        return "another direction, filter or data type"
    if (p.sH == 2) != spec.s2 or p.sH not in (1, 2):
        return "in-plane stride"
    if spec.s2 and p.sD != 2:
        return "s2 needs stride 2 on every axis"
    if p.Z == 1 and p.sH == 1 and p.sD != 1:  # no line to fold
        return "1x1x1 needs one stride on every axis"
    if spec.s2 and not spec.dgrad and p.Di % 2 and p.Hi % 2 and p.Wi % 2:
        # the read of X's last pixel is one element past its end
        return "s2: every extent is odd"
    if p.sD not in (1, 2) or p.pD not in (0, 1) or (p.Z == 1 and p.pD):
        return "depth stride or pad"
    if min(p.N, p.C, p.K, p.Di, p.Hi, p.Wi, p.Do) < 1:
        return "empty tensor"
    if spec.line(p)[2] < spec.mv:
        return "the line is shorter than a run"
    x = p.N * p.C * p.Di * p.Hi * p.Wi
    y = p.N * p.K * p.Do * p.Ho * p.Wo
    if 2 * max(x, y, p.K * p.C * p.Z) > I32_MAX - 64:
        return "a tensor exceeds the i32 buffer range"
    return None


_INTS = (
    "A_bytes B_bytes D_bytes p_Cr p_Cn p_Da p_Dm p_Hm p_L p_Db p_Hb p_Wb p_sD p_pD "
    "p_runs p_Rl p_Rl_mult p_Rl_shift p_Hm_mult p_Hm_shift p_Dm_mult p_Dm_shift p_gn p_gm"
).split()


def ig_ncdhw_arg_names() -> List[Tuple[str, str]]:
    return [("A", "a"), ("B", "b"), ("D", "d")] + [(n, "i32") for n in _INTS]


def ig_ncdhw_arg_values(spec: IgNcdhwSpec, p: IgNcdhwProblem) -> Dict[str, int]:
    """The int kernargs of ``spec`` on ``p`` (the host mirrors this)."""
    dm, hm, line = spec.line(p)
    fold = spec.kz == 1 and not spec.s2
    small = (1 if fold else p.Do), p.Ho, p.Wo
    x = 2 * p.N * p.C * p.Di * p.Hi * p.Wi
    y = 2 * p.N * p.K * p.Do * p.Ho * p.Wo
    a, d = (y, x) if spec.dgrad else (x, y)
    da = small[0] if spec.dgrad or fold else p.Di
    out = dict(
        A_bytes=a, B_bytes=2 * p.K * p.C * p.Z, D_bytes=d,
        p_Cr=p.K if spec.dgrad else p.C, p_Cn=p.C if spec.dgrad else p.K,
        p_Da=da, p_Dm=dm, p_Hm=hm, p_L=line, p_Db=p.Di, p_Hb=p.Hi, p_Wb=p.Wi,
        p_sD=p.sD, p_pD=p.pD, p_runs=spec.runs(p), p_Rl=ceil_div(line, spec.mv),
    )  # fmt: skip
    for name in ("p_Rl", "p_Hm", "p_Dm"):
        mult, shift = calculate_magic_numbers(out[name])
        out[name + "_mult"] = mult - (1 << 32) if mult >= 1 << 31 else mult
        out[name + "_shift"] = shift
    out["p_gn"], out["p_gm"], _ = spec.grid(p)
    return out


def build_ig_ncdhw(spec: IgNcdhwSpec, *, arch: str = "gfx950") -> KernelDef:
    why = ig_ncdhw_reason(spec, None, arch)
    if why:
        raise ValueError(f"ig_ncdhw: {why}")
    ty = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    ptr = PtrType(ty, "global")
    A = b.param("A", ptr, noalias=True, readonly=True, align=16)
    Bp = b.param("B", ptr, noalias=True, readonly=True, align=16)
    D = b.param("D", ptr, noalias=True, writeonly=True, align=16)
    P = {n: b.param(n, I32) for n in _INTS}
    ci = b.const_i32
    c0, c1, c2, oob = ci(0), ci(1), ci(2), ci(_OOB)
    TM, TN, TK, MV, KZ = spec.tile_m, spec.tile_n, spec.tile_k, spec.mv, spec.kz
    threads = spec.threads
    atom = spec.mfma()
    mma = WideKMfma(arch, atom)
    grid = WarpGrid.from_atom(
        atom, tile_m=TM, tile_n=TN, tile_k=TK, warp_m=spec.warp_m, warp_n=spec.warp_n
    ).bind(b)  # fmt: skip
    tid, lane = grid.tid, grid.lane
    if spec.swizzle:
        from rocke.helpers.grid import chiplet_aware_super_tile_dynamic

        s = chiplet_aware_super_tile_dynamic(
            b,
            b.add(b.mul(b.block_id_y(), P["p_gn"]), b.block_id_x()),
            num_pid_m=P["p_gm"],
            num_pid_n=P["p_gn"],
            num_xcds=8,
        )
        tile_y, tile_x = s.row, s.col
    else:
        tile_y, tile_x = b.block_id_y(), b.block_id_x()
    run0 = b.mul(tile_y, ci(TM // MV))
    n0 = b.mul(tile_x, ci(TN))

    ra, rb = b.buffer_rsrc(A, P["A_bytes"]), b.buffer_rsrc(Bp, P["B_bytes"])
    rd = b.buffer_rsrc(D, P["D_bytes"])

    # ---- tensor strides (elements) ---------------------------------------------
    small = b.mul(P["p_Hm"], P["p_L"])  # a plane of the image M walks
    big = b.mul(P["p_Hb"], P["p_Wb"]) if spec.s2 else small
    pln_a = big if spec.s2 and not spec.dgrad else small
    pln_d = big if spec.s2 and spec.dgrad else small
    da_ext = P["p_Db"] if spec.s2 and not spec.dgrad else P["p_Da"]
    dd_ext = P["p_Db"] if spec.s2 and spec.dgrad else P["p_Dm"]
    ch_a, ch_d = b.mul(da_ext, pln_a), b.mul(dd_ext, pln_d)
    img_a, img_d = b.mul(P["p_Cr"], ch_a), b.mul(P["p_Cn"], ch_d)

    def run_decode(run: Value) -> Tuple[Value, Value, Value, Value]:
        """run -> (image, plane, row, first pixel)."""

        def dm(v, n):
            return magic_divmod(b, v, P[n + "_mult"], P[n + "_shift"], P[n])

        q, r = dm(run, "p_Rl")
        h = c0
        if spec.s2:
            q, h = dm(q, "p_Hm")
        n, d = dm(q, "p_Dm")
        w = b.smin(b.mul(r, ci(MV)), b.sub(P["p_L"], ci(MV)))
        return n, d, h, w

    # ---- activation loader -----------------------------------------------------
    # slot: (LDS row of the run, first column, [per column: byte offset at K
    # tile 0, channel in tile, valid without the channel bound])
    A_lds = b.smem_alloc(ty, [1, _lds_elems(TM, TK, MV)], name_hint="A_smem")
    B_lds = b.smem_alloc(ty, [1, _lds_elems(TN, TK, spec.bcv)], name_hint="B_smem")

    def lds_row(row: Value, run: int) -> Value:
        """LDS element a tile row starts at (_lds_elems)."""
        return b.add(
            b.mul(row, ci(TK + _LDS_PAD)), b.mul(b.div(row, ci(run)), ci(_LDS_PAD))
        )

    ch_a2 = b.mul(ch_a, c2)
    a_slots = []
    m_chunks = TM // MV
    for e in range(TM * TK // (threads * MV * spec.akv)):
        i = b.add(tid, ci(e * threads))
        g = b.div(i, ci(m_chunks))
        mc = b.sub(i, b.mul(g, ci(m_chunks)))
        run = b.add(run0, mc)
        n, d, h, w = run_decode(run)
        live = b.cmp_lt(run, P["p_runs"])
        base = b.add(b.mul(n, img_a), w)
        if spec.s2:
            base = b.add(base, b.mul(h, P["p_L"]))
            if not spec.dgrad:
                base = b.add(b.mul(n, img_a), b.mul(c2, b.add(b.mul(h, P["p_Wb"]), w)))
        cg = b.mul(g, ci(spec.akv // KZ))  # first channel in the tile
        cols = []
        for j in range(spec.akv):
            cj, z = b.add(cg, ci(j // KZ)), ci(j % KZ)
            if spec.dgrad and KZ > 1:
                # X plane d collects Y plane (d + pad - z) / stride, if whole
                t = b.sub(b.add(d, P["p_pD"]), z)
                da = b.lshr(t, b.sub(P["p_sD"], c1))  # t = -1: past the extent
                ok = b.cmp_eq(b.land(t, b.sub(P["p_sD"], c1)), c0)
                ok = b.land(ok, b.cmp_ult(da, da_ext))
            elif KZ > 1:
                da = b.add(b.sub(b.mul(d, P["p_sD"]), P["p_pD"]), z)
                ok = b.cmp_ult(da, da_ext)
            else:
                da = b.mul(d, c2) if spec.s2 and not spec.dgrad else d
                ok = None
            ok = live if ok is None else b.land(live, ok)
            off = b.add(base, b.add(b.mul(da, pln_a), b.mul(cj, ch_a)))
            cols.append((b.mul(off, c2), cj, ok))
        row, col = b.mul(mc, ci(MV)), b.mul(g, ci(spec.akv))
        a_slots.append(
            ([b.add(lds_row(b.add(row, ci(q)), MV), col) for q in range(MV)], cols)
        )

    def load_a(k0: Value) -> List[Value]:
        ch0 = b.div(k0, ci(KZ)) if KZ > 1 else k0
        left = b.sub(P["p_Cr"], ch0)
        step = b.mul(ch0, ch_a2)
        out = []
        for _at, cols in a_slots:
            for off, cj, ok in cols:
                v = b.select(b.land(ok, b.cmp_lt(cj, left)), b.add(off, step), oob)
                if spec.s2 and not spec.dgrad:  # every other pixel
                    parts = [
                        b.buffer_load_vN(ra, b.add(v, ci(16 * q)), c0, ty, 8)
                        for q in range(MV // 4)
                    ]
                    out.append(
                        b.vec_pack(
                            [b.vec_extract(x, 2 * q) for x in parts for q in range(4)],
                            ty,
                        )
                    )
                else:
                    out.append(b.buffer_load_vN(ra, v, c0, ty, MV))
        return out

    def put(dst: Value, at: Value, vals: List[Value], unit: int) -> None:
        """K-contiguous LDS store in pieces of ``unit`` elements (the alignment
        every piece start has)."""
        for j in range(0, len(vals), unit):
            v = vals[j] if unit == 1 else b.vec_pack(vals[j : j + unit], ty)
            b.smem_store_vN(dst, [c0, b.add(at, ci(j)) if j else at], v, unit)

    def unit_of(n: int) -> int:
        return n if KZ == 1 else (2 if n % 2 == 0 else 1)

    def store_a(vals: List[Value]) -> None:
        for s, (at, _cols) in enumerate(a_slots):
            vs = vals[s * spec.akv : (s + 1) * spec.akv]
            for i in range(MV):
                elems = [b.vec_extract(v, i) for v in vs]
                put(A_lds, at[i], elems, unit_of(spec.akv))

    # ---- filter loader ---------------------------------------------------------
    b_slots = []
    kg = b.mul(P["p_Cr"], ci(KZ))
    if spec.dgrad:
        # W [Cr][Cn][Z]: per reduction channel a run of bcv output channels
        w_row = b.mul(P["p_Cn"], ci(KZ))
        w_row2 = b.mul(w_row, c2)
        BKC, BCV = spec.bkc, spec.bcv
        n_chunks = TN // BCV
        q = b.div(tid, ci(n_chunks))
        nc = b.sub(tid, b.mul(q, ci(n_chunks)))
        nn = b.add(n0, b.mul(nc, ci(BCV)))
        kc = b.mul(q, ci(BKC))
        for j in range(BKC):
            cj = b.add(kc, ci(j))
            off = b.add(b.mul(cj, w_row), b.mul(nn, ci(KZ)))
            b_slots.append((b.mul(off, c2), cj, b.cmp_lt(nn, P["p_Cn"])))
        b_row, b_col = b.mul(nc, ci(BCV)), b.mul(kc, ci(KZ))
        b_at = [b.add(lds_row(b.add(b_row, ci(q)), BCV), b_col) for q in range(BCV)]
    else:
        per = TK // 8
        for e in range(TN * per // threads):
            i = b.add(tid, ci(e * threads))
            r = b.div(i, ci(per))
            col = b.mul(b.sub(i, b.mul(r, ci(per))), ci(8))
            nn = b.add(n0, r)
            off = b.add(b.mul(nn, kg), col)
            at = b.add(lds_row(r, spec.bcv), col)
            b_slots.append((b.mul(off, c2), col, b.cmp_lt(nn, P["p_Cn"]), r, at))

    def load_b(k0: Value) -> List[Value]:
        out = []
        if spec.dgrad:
            ch0 = b.div(k0, ci(KZ)) if KZ > 1 else k0
            left, step = b.sub(P["p_Cr"], ch0), b.mul(ch0, w_row2)
            for off, cj, ok in b_slots:
                v = b.select(b.land(ok, b.cmp_lt(cj, left)), b.add(off, step), oob)
                n, at = BCV * KZ, 0
                while n:
                    w = 8 if n >= 8 else 4
                    o = b.add(v, ci(2 * at)) if at else v
                    out.append(b.buffer_load_vN(rb, o, c0, ty, w))
                    at, n = at + w, n - w
            return out
        left, step = b.sub(kg, k0), b.mul(k0, c2)
        for off, col, ok, _r, _at in b_slots:
            v = b.select(b.land(ok, b.cmp_lt(col, left)), b.add(off, step), oob)
            out.append(b.buffer_load_vN(rb, v, c0, ty, 8))
        return out

    # A read past the end of the filter returns zeros for the first dword that is
    # not all inside: the filter's last element is lost when it is the first half
    # of that dword (possible with an odd reduction or free extent only). In the
    # tile that holds it, the thread that stored its place stores it again.
    w_last = b.buffer_load(rb, b.sub(P["B_bytes"], c2), c0, ty)
    last_row = b.sub(b.sub(P["p_Cn"], c1), n0)

    def store_last(k0: Value) -> None:
        last_col = b.sub(b.sub(kg, c1), k0)
        if spec.dgrad:
            mine = [(b_row, BCV, b_col, BKC * KZ)]
        else:
            mine = [(r, 1, col, 8) for _off, col, _ok, r, _at in b_slots]
        with b.scf_if(b.cmp_lt(last_col, ci(TK))):
            at = b.add(lds_row(last_row, spec.bcv), last_col)
            for row, rows, col, cols in mine:
                own = b.land(
                    b.cmp_ult(b.sub(last_row, row), ci(rows)),
                    b.cmp_ult(b.sub(last_col, col), ci(cols)),
                )
                with b.scf_if(own):
                    b.smem_store_vN(B_lds, [c0, at], w_last, 1)

    def store_b(k0: Value, vals: List[Value]) -> None:
        if not spec.dgrad:
            for (*_, at), v in zip(b_slots, vals):
                b.smem_store_vN(B_lds, [c0, at], v, 8)
        else:
            per = len(vals) // BKC
            flat = [
                [b.vec_extract(v, i) for v in vals[j * per : (j + 1) * per]
                 for i in range(v.type.count)]
                for j in range(BKC)
            ]  # fmt: skip
            for i in range(BCV):
                row = [flat[j][i * KZ + z] for j in range(BKC) for z in range(KZ)]
                put(B_lds, b_at[i], row, unit_of(BKC * KZ))
        store_last(k0)

    # ---- MFMAs -----------------------------------------------------------------
    MM, NN = grid.mfmas_per_warp_m, grid.mfmas_per_warp_n
    dec = decode_mfma_lanes(b, atom, lane)
    wm, wn = grid.warp_m_off(b), grid.warp_n_off(b)

    kb = b.mul(dec.k_blk, ci(atom.a_per_lane))

    def frag_at(off: Value, step: int, count: int, run: int) -> List[Value]:
        """LDS element of the lane's first fragment in each of its atoms."""
        rows = [b.add(off, ci(i * step)) for i in range(count)]
        return [b.add(lds_row(r, run), kb) for r in rows]

    fa_at = frag_at(b.add(wm, dec.m_in_atom), atom.m, MM, MV)
    fb_at = frag_at(b.add(wn, dec.n_in_atom), atom.n, NN, spec.bcv)

    def mfma_phase(accs: List[Value]) -> List[Value]:
        accs = list(accs)
        for kk in range(TK // atom.k):
            fa, fb = (
                [
                    b.smem_load_vN(
                        src, c0, b.add(at, ci(kk * atom.k)), dtype=ty, n=atom.a_per_lane
                    )
                    for at in starts
                ]
                for src, starts in ((A_lds, fa_at), (B_lds, fb_at))
            )
            for x in range(MM * NN):
                accs[x] = mma.emit(b, fa[x // NN], fb[x % NN], accs[x])
        return accs

    zero = b.zero_vec_f32(atom.c_per_lane)
    nx, ahead = MM * NN, spec.ahead
    first = [load_a(ci(q * TK)) + load_b(ci(q * TK)) for q in range(ahead)]
    per = len(first[0])
    na = len(a_slots) * spec.akv
    names = [f"acc{i}" for i in range(nx)] + [f"pg{i}" for i in range(ahead * per)]
    init = [zero] * nx + [v for tile in first for v in tile]
    # One phase per tile in flight: every tile keeps its registers, so none of
    # the pending reads is moved (a move would wait for it).
    loop = b.scf_for_iter(c0, kg, ci(ahead * TK), list(zip(names, init)), iv_name="k0")
    with loop as (k0, it):
        accs, pending = list(it[:nx]), []
        for q in range(ahead):
            kq = b.add(k0, ci(q * TK)) if q else k0
            tile = it[nx + q * per : nx + (q + 1) * per]
            store_a(tile[:na])
            store_b(kq, tile[na:])
            b.sync_lds_only()
            nxt = b.add(kq, ci(ahead * TK))
            pending += load_a(nxt) + load_b(nxt)
            accs = mfma_phase(accs)
            b.sync_lds_only()
        b.scf_yield(*accs, *pending)
    accs = list(loop.results)[:nx]

    # ---- output ----------------------------------------------------------------
    C_lds = b.smem_alloc(ty, [TN, TM + _LDS_PAD], name_hint="C_smem")
    b.sync()
    for x, acc in enumerate(accs):
        half = (
            b.vec_trunc_f32_to_bf16(acc) if ty is BF16 else b.vec_trunc_f32_to_f16(acc)
        )
        for i in range(atom.c_per_lane):
            r, c = atom.lane_to_output(b, lane, i)
            row = b.add(wn, b.add(ci(x % NN * atom.n), c))
            col = b.add(wm, b.add(ci(x // NN * atom.m), r))
            b.smem_store_vN(C_lds, [row, col], b.vec_extract(half, i), 1)
    b.sync()

    def out(off: Value, ok: Value, v: Value) -> None:
        b.buffer_store_vN(rd, b.select(ok, b.mul(off, c2), oob), c0, v)

    def store_runs(i: Value) -> None:
        r = b.div(i, ci(m_chunks))
        mc = b.sub(i, b.mul(r, ci(m_chunks)))
        run, nn = b.add(run0, mc), b.add(n0, r)
        n, d, h, w = run_decode(run)
        ok = b.land(b.cmp_lt(run, P["p_runs"]), b.cmp_lt(nn, P["p_Cn"]))
        v = b.smem_load_vN(C_lds, r, b.mul(mc, ci(MV)), dtype=ty, n=MV)
        base = b.add(b.mul(n, img_d), b.mul(nn, ch_d))
        if not (spec.s2 and spec.dgrad):
            off = b.add(base, b.add(b.mul(d, pln_d), w))
            if spec.s2:
                off = b.add(off, b.mul(h, P["p_L"]))
            out(off, ok, v)
            return
        # the pixel, then the zeros between: even columns of even rows of even
        # planes hold values. An odd row ends on a value: its last run stops
        # there, one element short of the full width.
        z1 = b.vec_extract(b.zero_vec(ty, 1), 0)
        d2, h2, w2 = b.mul(d, c2), b.mul(h, c2), b.mul(w, c2)
        whole = b.cmp_le(b.add(w2, ci(2 * MV)), P["p_Wb"])
        for dz in range(2):
            for hz in range(2):
                dd, hh = b.add(d2, ci(dz)), b.add(h2, ci(hz))
                live = ok
                if dz:
                    live = b.land(live, b.cmp_lt(dd, P["p_Db"]))
                if hz:
                    live = b.land(live, b.cmp_lt(hh, P["p_Hb"]))
                off = b.add(base, b.add(b.mul(dd, pln_d), b.mul(hh, P["p_Wb"])))
                off = b.add(off, w2)
                val = [z1 if dz or hz else b.vec_extract(v, q) for q in range(MV)]
                el = [x for q in val for x in (q, z1)]
                for q in range(0, 2 * MV, 8):
                    o = b.add(off, ci(q))
                    if q + 8 < 2 * MV:
                        out(o, live, b.vec_pack(el[q : q + 8], ty))
                        continue
                    out(o, b.land(live, whole), b.vec_pack(el[q : q + 8], ty))
                    cut = b.land(live, b.cmp_gt(b.add(w2, ci(2 * MV)), P["p_Wb"]))
                    with b.scf_if(cut):
                        out(o, cut, b.vec_pack(el[q : q + 4], ty))
                        out(b.add(o, ci(4)), cut, b.vec_pack(el[q + 4 : q + 6], ty))
                        out(b.add(o, ci(6)), cut, b.vec_pack(el[q + 6 : q + 7], ty))

    total = TN * m_chunks
    for e in range(total // threads):
        store_runs(b.add(tid, ci(e * threads)))
    if total % threads:
        i = b.add(tid, ci(total // threads * threads))
        with b.scf_if(b.cmp_lt(i, ci(total))):
            store_runs(i)
    b.ret()
    return b.kernel
