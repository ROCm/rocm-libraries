# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Grouped 3x3x3 convolution on native NCDHW tensors (gfx950, gfx942), forward and dgrad.

One launch and one workgroup barrier: the activations are read and written in place
(NCDHW) and so is the filter (KCZYX). A layer of 4 / 8 / 16 / 32 channels per group is
too small for its MFMAs to matter; what it waits for is memory latency, so a workgroup
issues every read it needs at once.

* **Workgroup** = one group (``n_parts`` slices of its output channels), one image and a
  box of ``tile`` = (planes, rows, pixels) output pixels. With ``up`` (dgrad, stride 2)
  the box counts the pixels of the small image and every one stands for the 2x2x2
  output pixels it lands on.
* **Input box.** The box of input pixels under all taps is read in runs of 8 pixels per
  channel, transposed in registers and staged channel-last in LDS, zero outside the
  image, so a tap is a constant offset from its pixel.
* **Filter.** A lane reads the filter elements of its own MFMA operands straight into
  registers: ``u`` numbers the tap groups of a lane, each a contiguous run of the filter
  where the taps are regular.
* **Output.** An accumulator column holds runs of 4 consecutive pixels of a channel, which
  the lane stores where they belong (8 with ``up``). The last run of a line is moved back
  to end with the line; its pixels are computed twice, with the same result.

AOT: batch, groups and extents are kernargs.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F16, I32, IRBuilder, KernelDef, PtrType, Value
from rocke.helpers.atoms import mfma_atom
from rocke.helpers.magic_division import calculate_magic_numbers
from rocke.helpers.spec import ceil_div, kernel_name_join

from kernels.common._conv_implicit_gemm_common import magic_divmod
from kernels.common.conv_direct_nchw_common import WideKMfma, ncdhw_arch_reason

__all__ = [
    "GroupedNcdhwProblem",
    "GroupedNcdhwSpec",
    "build_grouped_ncdhw",
    "grouped_ncdhw_arg_names",
    "grouped_ncdhw_arg_values",
    "grouped_ncdhw_reason",
]

_WAVE = 64
_OOB = (1 << 31) - 1
I32_MAX = (1 << 31) - 1
_TAPS = tuple(itertools.product(range(3), repeat=3))


@dataclass(frozen=True)
class GroupedNcdhwProblem:
    """The layer: X ``[N][G*cg][Di][Hi][Wi]``, W ``[G*cg][cg][3][3][3]``, Y; pad 1."""

    N: int
    G: int
    cg: int
    Di: int
    Hi: int
    Wi: int
    s: int = 1
    dgrad: bool = False
    dtype: str = "fp16"

    @property
    def big(self) -> Tuple[int, int, int]:
        return self.Di, self.Hi, self.Wi

    @property
    def small(self) -> Tuple[int, int, int]:
        return tuple((v - 1) // self.s + 1 for v in self.big)


@dataclass(frozen=True)
class GroupedNcdhwSpec:
    cg: int = 8
    s: int = 1
    dgrad: bool = False
    tile: Tuple[int, int, int] = (4, 4, 8)  # planes, rows, pixels
    waves: Tuple[int, int] = (4, 1)  # over the pixels, over the output channels
    n_parts: int = 1  # workgroups per group, over the output channels
    dtype: str = "fp16"
    name: str = "grp_ncdhw"

    @property
    def up(self) -> bool:
        return self.dgrad and self.s == 2

    @property
    def threads(self) -> int:
        return self.waves[0] * self.waves[1] * _WAVE

    @property
    def cv(self) -> int:
        """Channels of an LDS column."""
        return min(self.cg, 8)

    @property
    def box(self) -> Tuple[int, int, int]:
        """Input pixels under the taps of the tile."""
        if self.up:
            return tuple(t + 1 for t in self.tile)
        step = 1 if self.dgrad else self.s
        return tuple(step * (t - 1) + 3 for t in self.tile)

    @property
    def cols(self) -> int:
        return ceil_div(self.box[2], 8) * 8

    @property
    def lds_elems(self) -> int:
        bd, bh, _ = self.box
        return self.cg * bd * bh * self.cols

    @property
    def m_atoms(self) -> int:
        """MFMA blocks of 16 pixels of a wave."""
        d, h, w = self.tile
        return ceil_div(d * h * ceil_div(w, 4), 4 * self.waves[0])

    @property
    def n_atoms(self) -> int:
        """MFMA column blocks (16 output channels) of a wave."""
        return ceil_div(self.cg, 16) // self.n_parts // self.waves[1]

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name,
            "dgrad" if self.dgrad else "fwd",
            f"c{self.cg}",
            f"s{self.s}",
            "t%dx%dx%d" % self.tile,
            "w%dx%d" % self.waves,
            f"np{self.n_parts}",
            flags={
                "bf16": self.dtype == "bf16",
            },
        )

    def grid(self, p: GroupedNcdhwProblem) -> Tuple[int, int, int]:
        d, h, w = (ceil_div(e, t) for e, t in zip(self.extents(p), self.tile))
        return p.G * self.n_parts, h * w, p.N * d

    def extents(self, p: GroupedNcdhwProblem) -> Tuple[int, int, int]:
        """The image the tiles walk: the output, or the small image with ``up``."""
        return p.big if self.dgrad and self.s == 1 else p.small


def grouped_ncdhw_reason(
    spec: GroupedNcdhwSpec, p: Optional[GroupedNcdhwProblem] = None, arch="gfx950"
) -> Optional[str]:
    """Why ``spec`` cannot be built, or cannot serve ``p``; None when it can."""
    why = ncdhw_arch_reason(arch)
    if why:
        return why
    if spec.dtype not in ("fp16", "bf16"):
        return "fp16/bf16 only"
    if spec.cg not in (4, 8, 16, 32) or spec.s not in (1, 2):
        return "4, 8, 16 or 32 channels per group, stride 1 or 2"
    if min(spec.tile) < 1 or spec.tile[2] < 4:
        return "a tile holds runs of 4 pixels"
    if ceil_div(spec.cg, 16) % (spec.n_parts * spec.waves[1]):
        return "the output channels do not divide into the waves' atoms"
    if spec.threads > 1024:
        return "more than 1024 threads"
    if not ArchTarget.from_gfx(arch).fits_lds(2 * spec.lds_elems):
        return "LDS too small"
    if p is None:
        return None
    if (p.dgrad, p.s, p.cg, p.dtype) != (spec.dgrad, spec.s, spec.cg, spec.dtype):
        return "another direction, stride, group width or data type"
    if min(p.N, p.G, p.Di, p.Hi) < 1 or p.small[2] < 4:
        return "empty tensor, or a line shorter than a run"
    x = p.N * p.G * p.cg * p.Di * p.Hi * p.Wi
    if 2 * max(x, p.G * p.cg * p.cg * 27) > I32_MAX - 64:
        return "a tensor exceeds the i32 buffer range"
    return None


_INTS = (
    "A_bytes B_bytes D_bytes p_N p_G p_Da p_Ha p_Wa p_Dd p_Hd p_Wd "
    "p_nw p_nw_mult p_nw_shift p_nd p_nd_mult p_nd_shift"
).split()


def grouped_ncdhw_arg_names() -> List[Tuple[str, str]]:
    return [("A", "a"), ("B", "b"), ("D", "d")] + [(n, "i32") for n in _INTS]


def grouped_ncdhw_arg_values(
    spec: GroupedNcdhwSpec, p: GroupedNcdhwProblem
) -> Dict[str, int]:
    """The int kernargs of ``spec`` on ``p`` (the host mirrors this)."""
    a, d = (p.small, p.big) if p.dgrad else (p.big, p.small)
    ch = 2 * p.N * p.G * p.cg
    nd, _, nw = (ceil_div(e, t) for e, t in zip(spec.extents(p), spec.tile))
    out = dict(
        A_bytes=ch * a[0] * a[1] * a[2],
        B_bytes=2 * p.G * p.cg * p.cg * 27,
        D_bytes=ch * d[0] * d[1] * d[2],
        p_N=p.N, p_G=p.G,
        p_Da=a[0], p_Ha=a[1], p_Wa=a[2], p_Dd=d[0], p_Hd=d[1], p_Wd=d[2],
        p_nw=nw, p_nd=nd,
    )  # fmt: skip
    for name in ("p_nw", "p_nd"):
        mult, shift = calculate_magic_numbers(out[name])
        out[name + "_mult"] = mult - (1 << 32) if mult >= 1 << 31 else mult
        out[name + "_shift"] = shift
    return {name: out[name] for name in _INTS}


@dataclass(frozen=True)
class _TapClass:
    """The taps of the output pixels at ``at`` (parity per axis; all 0 unless ``up``)."""

    at: Tuple[int, int, int]
    taps: Tuple[Tuple[int, Tuple[int, int, int]], ...]  # (filter tap, box offset)


def _tap_classes(spec: GroupedNcdhwSpec) -> List[_TapClass]:
    def index(t):
        return 9 * t[0] + 3 * t[1] + t[2]

    if not spec.dgrad:
        return [_TapClass((0, 0, 0), tuple((index(t), t) for t in _TAPS))]
    if spec.s == 1:
        flip = tuple((index(t), tuple(2 - v for v in t)) for t in _TAPS)
        return [_TapClass((0, 0, 0), flip)]
    # output 2p + a collects input p + o through tap z = a + 1 - 2 * o
    axis = {0: ((1, 0),), 1: ((0, 1), (2, 0))}
    return [
        _TapClass(
            at,
            tuple(
                sorted(
                    (index([z for z, _ in t]), tuple(o for _, o in t))
                    for t in itertools.product(*(axis[a] for a in at))
                )
            ),
        )
        for at in itertools.product((0, 1), repeat=3)
    ]


def _tap_slots(cls: _TapClass, units: int, subs: int):
    """``slots[mfma][unit]`` = position in the class's taps, or None. A lane (``subs``
    units) only takes taps of its own stretch of the filter (:func:`_region`), whatever
    the class, so it reads that stretch only."""
    lanes = units // subs
    own: List[List[int]] = [[] for _ in range(lanes)]
    for pos, (tap, _at) in enumerate(cls.taps):
        own[tap // _region(lanes)].append(pos)
    per = max(ceil_div(len(o), subs) for o in own)
    return [
        [
            (
                own[u // subs][j + u % subs * per]
                if j + u % subs * per < len(own[u // subs])
                else None
            )
            for u in range(units)
        ]
        for j in range(per)
    ]


def _region(lanes: int) -> int:
    """Filter taps a lane reads, of 27 over ``lanes`` lanes."""
    return ceil_div(27, lanes)


def build_grouped_ncdhw(spec: GroupedNcdhwSpec, *, arch: str = "gfx950") -> KernelDef:
    why = grouped_ncdhw_reason(spec, None, arch)
    if why:
        raise ValueError(f"grouped_ncdhw: {why}")
    ty = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    ptr = PtrType(ty, "global")
    A = b.param("A", ptr, noalias=True, readonly=True, align=16)
    Bp = b.param("B", ptr, noalias=True, readonly=True, align=16)
    D = b.param("D", ptr, noalias=True, writeonly=True, align=16)
    P = {n: b.param(n, I32) for n in _INTS}
    ci = b.const_i32
    c0, c1, c2, oob = ci(0), ci(1), ci(2), ci(_OOB)
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    TD, TH, TW = spec.tile
    BD, BH, BW = spec.box
    CG, CV, NC, COLS = spec.cg, spec.cv, spec.cg // spec.cv, spec.cols
    threads, up = spec.threads, spec.up
    step = 1 if spec.dgrad else spec.s  # input pixels per tile pixel
    edge = 0 if up else 1  # input pixels before the tile's first

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(_WAVE))
    wave = b.div(tid, ci(_WAVE))
    wave_n = b.mod(wave, ci(spec.waves[1]))
    wave_m = b.div(wave, ci(spec.waves[1]))

    # ---- the workgroup's tile --------------------------------------------------
    group, part = b.block_id_x(), c0
    if spec.n_parts > 1:
        part = b.mod(group, ci(spec.n_parts))
        group = b.div(group, ci(spec.n_parts))

    def dm(v, n):
        return magic_divmod(b, v, P[n + "_mult"], P[n + "_shift"], P[n])

    th, tw = dm(b.block_id_y(), "p_nw")
    image, td = dm(b.block_id_z(), "p_nd")
    d0, h0, w0 = b.mul(td, ci(TD)), b.mul(th, ci(TH)), b.mul(tw, ci(TW))
    # the line the tiles walk; the last tile is moved back to end with it
    line = P["p_Wa"] if up else P["p_Wd"]
    w0 = b.smin(w0, b.smax(b.sub(line, ci(TW)), c0))

    ra, rb = b.buffer_rsrc(A, P["A_bytes"]), b.buffer_rsrc(Bp, P["B_bytes"])
    rd = b.buffer_rsrc(D, P["D_bytes"])
    pln_a = b.mul(P["p_Ha"], P["p_Wa"])
    ch_a = b.mul(P["p_Da"], pln_a)
    pln_d = b.mul(P["p_Hd"], P["p_Wd"])
    ch_d = b.mul(P["p_Dd"], pln_d)
    # first channel of the group in the image, both tensors: groups are square
    ch0 = b.mul(b.add(b.mul(image, P["p_G"]), group), ci(CG))
    a_grp, d_grp = b.mul(ch0, ch_a), b.mul(ch0, ch_d)

    # ---- filter: the lane's operand elements -----------------------------------
    atom = mfma_atom(spec.dtype, 16, 16, 32)
    mma = WideKMfma(arch, atom)
    m_in, k_blk = b.mod(lane, ci(16)), b.div(lane, ci(16))
    n_in = m_in
    # a lane holds 8 consecutive reduction elements: 8 channels of one tap, or 4 of two
    subs = 8 // CV
    units = 4 * subs // NC  # taps side by side in an MFMA
    chunk = b.mod(k_blk, ci(NC)) if NC > 1 else c0
    unit = b.div(k_blk, ci(NC)) if NC > 1 else k_blk
    # taps of a lane: units unit * subs + (0 .. subs - 1)
    classes = _tap_classes(spec)
    lane_units = units // subs  # distinct values of ``unit``
    slots = [_tap_slots(c, units, subs) for c in classes]

    def by_unit(values: List[int]) -> Value:
        """The constant of the lane's unit."""
        out = ci(values[-1])
        for i in range(len(values) - 2, -1, -1):
            if values[i] != values[-1]:
                out = b.select(b.cmp_eq(unit, ci(i)), ci(values[i]), out)
        return ci(values[0]) if len(set(values)) == 1 else out

    n0 = b.mul(b.add(b.mul(part, ci(spec.waves[1])), wave_n), ci(16 * spec.n_atoms))
    first_ch = b.mul(group, ci(CG))
    red0 = b.mul(chunk, ci(CV))

    # A lane reads ``per`` taps from unit * per on, 8 a time; the last read of a unit is
    # moved back to end with its taps, or with the filter.
    per = _region(lane_units)
    starts = [min(q, max(per - 8, 0)) for q in range(0, per, 8)]
    reads = [[min(u * per + q, 19) for u in range(lane_units)] for q in starts]
    read_off = [by_unit([2 * v for v in at]) for at in reads]
    # local tap -> (read, its element per unit)
    local = {}
    for q, at in enumerate(reads):
        for i in range(starts[q], min(starts[q] + 8, per)):
            local.setdefault(i, (q, [u * per + i - at[u] for u in range(lane_units)]))

    def load_filter(na: int) -> List[List[Value]]:
        """``reads[channel][read]`` of the lane's column."""
        col = b.add(n0, b.add(n_in, ci(16 * na)))
        out = []
        for ch in range(CV):
            red = b.add(red0, ci(ch))
            k, c = (red, col) if spec.dgrad else (col, red)
            off = b.mul(b.add(b.mul(b.add(first_ch, k), ci(CG)), c), ci(54))
            if CG < 16:
                off = b.select(b.cmp_lt(n_in, ci(CG)), off, oob)
            out.append(
                [b.buffer_load_vN(rb, b.add(off, o), c0, ty, 8) for o in read_off]
            )
        return out

    zero_cv = b.zero_vec(ty, CV)

    def tap_channels(rows, tap: int) -> Value:
        """The ``CV`` channels of a lane's local tap."""
        q, elems = local[tap]
        out = None
        for e in sorted({e for e in elems if e < 8}, key=elems.count):
            v = b.vec_pack([b.vec_extract(row[q], e) for row in rows], ty)
            if out is None:
                out = v
                continue
            mine = [b.cmp_eq(unit, ci(u)) for u in range(lane_units) if elems[u] == e]
            cond = mine[0]
            for m in mine[1:]:
                cond = b.lor(cond, m)
            out = b.select(cond, v, out)
        return out

    def operands(rows) -> List[List[Value]]:
        """Per class and MFMA the lane's 8 filter elements."""
        cache: Dict[int, Value] = {}

        def tap_vec(tap):
            if tap not in cache:
                cache[tap] = tap_channels(rows, tap)
            return cache[tap]

        out = []
        for cls, sl in zip(classes, slots):
            mf = []
            for row in sl:
                halves = []
                for sub in range(subs):
                    vals = [
                        zero_cv if pos is None else tap_vec(cls.taps[pos][0] - u * per)
                        for u, pos in enumerate(row[sub::subs])
                    ]
                    v = vals[-1]
                    for i in range(lane_units - 2, -1, -1):
                        if vals[i] is not v:
                            v = b.select(b.cmp_eq(unit, ci(i)), vals[i], v)
                    halves.append(v)
                mf.append(halves[0] if subs == 1 else b.vec_concat(*halves))
            out.append(mf)
        return out

    w_rows = [load_filter(na) for na in range(spec.n_atoms)]

    # ---- input box -------------------------------------------------------------
    lds = b.smem_alloc(ty, [1, spec.lds_elems], name_hint="A_smem")
    row_e = COLS * CV  # LDS elements of a row, a plane, a channel chunk
    pln_e = BH * row_e
    chk_e = BD * pln_e
    NR = ceil_div(BW, 8)
    xs = b.sub(b.mul(w0, ci(step)), ci(edge))
    ys = b.sub(b.mul(h0, ci(step)), ci(edge))
    zs = b.sub(b.mul(d0, ci(step)), ci(edge))
    n_slots = NC * BD * BH * NR
    x_last = b.sub(P["p_Wa"], c1)
    # A read past the end of a buffer returns zeros for a dword that is not all
    # inside: the last element of A is read on its own.
    a_last = b.buffer_load(ra, b.sub(P["A_bytes"], c2), c0, ty)
    last_ch = b.land(
        b.cmp_eq(image, b.sub(P["p_N"], c1)), b.cmp_eq(group, b.sub(P["p_G"], c1))
    )

    def slot_loads(e: int):
        i = b.add(tid, ci(e * threads))
        live = None if (e + 1) * threads <= n_slots else b.cmp_lt(i, ci(n_slots))

        def split(v, n):
            if n == 1:
                return v, c0
            q = b.div(v, ci(n))
            return q, b.sub(v, b.mul(q, ci(n)))

        q, r = split(i, NR)
        q, y = split(q, BH)
        ck, z = split(q, BD)
        yy, zz, xx = b.add(ys, y), b.add(zs, z), b.add(xs, b.mul(r, ci(8)))
        ok = b.land(b.cmp_ult(yy, P["p_Ha"]), b.cmp_ult(zz, P["p_Da"]))
        ok = b.land(ok, b.cmp_lt(xx, P["p_Wa"]))
        if live is not None:
            ok = b.land(ok, live)
        row = b.add(b.mul(zz, pln_a), b.mul(yy, P["p_Wa"]))
        base = b.add(a_grp, b.add(row, b.mul(b.mul(ck, ci(CV)), ch_a)))
        el = b.add(base, xx)
        # the buffer's first element has nothing before it
        first = b.land(ok, b.cmp_lt(el, c0)) if edge else None
        off = b.select(ok, b.mul(b.smax(el, c0) if edge else el, c2), oob)
        vals = [
            b.buffer_load_vN(
                ra, b.add(off, b.mul(b.mul(ch_a, c2), ci(j))) if j else off, c0, ty, 8
            )
            for j in range(CV)
        ]
        return i, live, r, y, z, ck, yy, zz, xx, first, vals

    def slot_stores(slot) -> None:
        i, live, r, y, z, ck, yy, zz, xx, first, vals = slot
        at = b.add(
            b.add(b.mul(ck, ci(chk_e)), b.mul(z, ci(pln_e))),
            b.add(b.mul(y, ci(row_e)), b.mul(r, ci(8 * CV))),
        )

        def body():
            cols = [
                b.vec_pack([b.vec_extract(v, q) for v in vals], ty) for q in range(8)
            ]
            for q, v in enumerate(cols):
                inside = b.cmp_ult(b.add(xx, ci(q)), P["p_Wa"])
                b.smem_store_vN(
                    lds, [c0, b.add(at, ci(q * CV))], b.select(inside, v, zero_cv), CV
                )
            if first is not None:
                with b.scf_if(first):
                    b.smem_store_vN(lds, [c0, at], zero_cv, CV)
                    for q in range(1, 8):
                        inside = b.cmp_ult(ci(q - 1), P["p_Wa"])
                        b.smem_store_vN(
                            lds,
                            [c0, b.add(at, ci(q * CV))],
                            b.select(inside, cols[q - 1], zero_cv),
                            CV,
                        )
            q = b.sub(x_last, xx)
            own = b.land(last_ch, b.cmp_ult(q, ci(8)))
            own = b.land(own, b.cmp_eq(yy, b.sub(P["p_Ha"], c1)))
            own = b.land(own, b.cmp_eq(zz, b.sub(P["p_Da"], c1)))
            if NC > 1:
                own = b.land(own, b.cmp_eq(ck, ci(NC - 1)))
            with b.scf_if(own):
                b.smem_store_vN(
                    lds, [c0, b.add(at, b.add(b.mul(q, ci(CV)), ci(CV - 1)))], a_last, 1
                )

        if live is None:
            body()
        else:
            with b.scf_if(live):
                body()

    loads = [slot_loads(e) for e in range(ceil_div(n_slots, threads))]
    for slot in loads:
        slot_stores(slot)
    b.sync_lds_only()
    weights = [operands(rows) for rows in w_rows]

    # ---- MFMAs -----------------------------------------------------------------
    RW = ceil_div(TW, 4)

    def run_at(run: Value) -> Tuple[Value, Value, Value]:
        """run -> (plane, row, first pixel) in the tile's image."""
        if TD * TH * RW % (4 * spec.waves[0]):
            run = b.smin(run, ci(TD * TH * RW - 1))  # computed twice
        q, r = b.div(run, ci(RW)), b.mod(run, ci(RW))
        if RW == 1:
            q, r = run, c0
        d, h = (q, c0) if TH == 1 else (b.div(q, ci(TH)), b.mod(q, ci(TH)))
        at = b.mul(r, ci(4))
        if TW % 4:
            at = b.smin(at, ci(TW - 4))
        px = b.smin(b.add(w0, at), b.sub(line, ci(4)))
        return d, h, px

    tap_at = []  # per class and MFMA: LDS element offset of the lane's taps
    for cls, sl in zip(classes, slots):
        mf = []
        for row in sl:
            halves = []
            for sub in range(subs):
                offs = []
                for pos in row[sub::subs]:
                    if pos is None:  # its weights are zero
                        offs.append(None)
                        continue
                    z, y, x = cls.taps[pos][1]
                    offs.append(z * pln_e + y * row_e + x * CV)
                known = [o for o in offs if o is not None] or [0]
                offs = [known[0] if o is None else o for o in offs]
                halves.append(offs[0] if len(set(offs)) == 1 else by_unit(offs))
            mf.append(halves)
        tap_at.append(mf)

    chunk_e = b.mul(chunk, ci(chk_e))
    zero = b.zero_vec_f32(atom.c_per_lane)

    def emit_atom(run0: Value) -> None:
        # A: the lane's pixel
        d, h, px = run_at(b.add(run0, b.div(m_in, ci(4))))
        x = b.sub(b.add(px, b.mod(m_in, ci(4))), w0)
        pix = b.add(
            b.add(chunk_e, b.mul(b.mul(d, ci(step)), ci(pln_e))),
            b.add(b.mul(b.mul(h, ci(step)), ci(row_e)), b.mul(x, ci(step * CV))),
        )
        accs = []
        for ic in range(len(classes)):
            acc = [zero] * spec.n_atoms
            for j, halves in enumerate(tap_at[ic]):
                parts = [
                    b.smem_load_vN(
                        lds,
                        c0,
                        b.add(pix, ci(o) if isinstance(o, int) else o),
                        dtype=ty,
                        n=CV,
                    )
                    for o in halves
                ]
                fa = parts[0] if subs == 1 else b.vec_concat(*parts)
                for na in range(spec.n_atoms):
                    acc[na] = mma.emit(b, fa, weights[na][ic][j], acc[na])
            accs.append(acc)
        # C: rows 4 * k_blk .. + 3 of column n_in: one run
        d, h, px = run_at(b.add(run0, k_blk))
        d, h = b.add(d, d0), b.add(h, h0)
        for na in range(spec.n_atoms):
            col = b.add(n0, b.add(n_in, ci(16 * na)))
            base = b.add(d_grp, b.mul(col, ch_d))
            half = [
                (b.vec_trunc_f32_to_bf16 if ty is BF16 else b.vec_trunc_f32_to_f16)(
                    acc[na]
                )
                for acc in accs
            ]
            pairs = range(0, len(classes), 2) if up else [0]
            for ic in pairs:
                a_d, a_h, _ = classes[ic].at
                dd, hh, ww = d, h, px
                if up:
                    dd = b.add(b.mul(d, c2), ci(a_d))
                    hh = b.add(b.mul(h, c2), ci(a_h))
                    ww = b.mul(px, c2)
                ok = b.land(b.cmp_lt(dd, P["p_Dd"]), b.cmp_lt(hh, P["p_Hd"]))
                if CG < 16:
                    ok = b.land(ok, b.cmp_lt(n_in, ci(CG)))
                el = b.add(b.add(b.mul(dd, pln_d), b.mul(hh, P["p_Wd"])), ww)
                el = b.add(base, el)

                def out(q, v, cond):
                    o = b.select(cond, b.mul(b.add(el, ci(q)) if q else el, c2), oob)
                    b.buffer_store_vN(rd, o, c0, v)

                if not up:
                    out(0, half[ic], ok)
                    continue
                el8 = [b.vec_extract(half[ic + q % 2], q // 2) for q in range(8)]
                whole = b.cmp_le(b.add(ww, ci(8)), P["p_Wd"])
                out(0, b.vec_pack(el8, ty), b.land(ok, whole))
                cut = b.land(ok, b.cmp_gt(b.add(ww, ci(8)), P["p_Wd"]))
                with b.scf_if(cut):  # an odd width: all but the last pixel
                    out(0, b.vec_pack(el8[:4], ty), cut)
                    out(4, b.vec_pack(el8[4:6], ty), cut)
                    out(6, b.vec_pack(el8[6:7], ty), cut)

    first_run = b.mul(wave_m, ci(4 * spec.m_atoms))
    if spec.m_atoms <= 4:
        for ma in range(spec.m_atoms):
            emit_atom(b.add(first_run, ci(4 * ma)))
    else:
        with b.scf_for(c0, ci(4 * spec.m_atoms), ci(4), iv_name="run") as run:
            emit_atom(b.add(first_run, run))
    b.ret()
    return b.kernel
