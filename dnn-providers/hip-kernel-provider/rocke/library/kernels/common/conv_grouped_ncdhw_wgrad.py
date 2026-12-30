# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward-weight of the grouped 3x3x3 convolution on native NCDHW tensors (gfx950, gfx942).

A group's gradient is one small matrix product, dW[k][c, tap] = sum over the output
pixels of dY[k][pixel] * X[c][pixel under tap], and in NCDHW the reduction axis -- the
pixels -- is the contiguous one of both operands.

* **Workgroup** = one group and one depth tap of the filter (and one split), so its input
  planes are as many as its output planes. ``waves`` waves share the 9 in-plane taps: an
  MFMA holds 16 / cg of them.
* **K tile** = ``planes`` output planes of ``rows`` x ``8 * runs`` pixels. dY is staged
  once, X as three copies, one per column tap, each already shifted (and strided) onto
  the output pixels, so every MFMA operand is an aligned run of 8 pixels. The reads of
  the next tile are in flight under a tile's MFMAs.
* **Epilogue.** The taps of a channel pair are gathered in LDS and stored together: fp16 dW in the filter's own layout; with ``split`` the planes are shared
  out over the workgroups' y axis and each writes a slab of fp32 partial sums.

AOT: batch, groups and extents are kernargs, up to ``rows`` x ``8 * runs`` output pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F16, F32, I32, IRBuilder, KernelDef, PtrType, VectorType
from rocke.core.ir import Value
from rocke.helpers.atoms import mfma_atom
from rocke.helpers.spec import ceil_div, kernel_name_join

from kernels.common.conv_direct_nchw_common import WideKMfma, ncdhw_arch_reason
from kernels.common.conv_grouped_ncdhw import GroupedNcdhwProblem, I32_MAX

__all__ = [
    "GroupedNcdhwWgradSpec",
    "build_grouped_ncdhw_wgrad",
    "grouped_ncdhw_wgrad_arg_names",
    "grouped_ncdhw_wgrad_arg_values",
    "grouped_ncdhw_wgrad_reason",
]

_WAVE = 64
_OOB = (1 << 31) - 1
_PLANE_TAPS = 9
_DW_ROW = 12  # staged elements of a (dY channel, X channel) pair's 9 taps
_LDS_PAD = (
    8  # elements past a channel's tile: neighbouring channels start on other banks
)


@dataclass(frozen=True)
class GroupedNcdhwWgradSpec:
    cg: int = 8
    s: int = 1
    runs: int = 2  # runs of 8 pixels of an output row: 1, 2 or 4
    rows: int = 14  # output rows served
    planes: int = 4  # output planes of a K tile
    waves: int = 4  # per workgroup
    split: bool = False  # fp32 slabs, one per split
    dtype: str = "fp16"
    name: str = "grp_ncdhw_wgrad"

    @property
    def tap_set(self) -> int:
        """In-plane taps of an MFMA."""
        return max(1, 16 // self.cg)

    @property
    def parts(self) -> int:
        """MFMAs per tap set: 16-wide blocks of X channels by blocks of dY channels."""
        return ceil_div(self.cg, 16) ** 2

    @property
    def units(self) -> int:
        """MFMAs of a workgroup per 32 pixels."""
        return ceil_div(_PLANE_TAPS, self.tap_set) * self.parts

    @property
    def units_per_wave(self) -> int:
        return ceil_div(self.units, self.waves)

    @property
    def rows_per_step(self) -> int:
        return 4 // self.runs

    @property
    def steps(self) -> int:
        """MFMA steps of an output plane."""
        return ceil_div(self.rows, self.rows_per_step)

    @property
    def rows_in(self) -> int:
        return self.s * (self.y_rows - 1) + 3

    @property
    def threads(self) -> int:
        return self.waves * _WAVE

    @property
    def x_chan(self) -> int:
        """LDS elements of an X channel of one copy."""
        return self.planes * self.rows_in * 8 * self.runs + _LDS_PAD

    @property
    def x_copy(self) -> int:
        return self.cg * self.x_chan

    @property
    def y_rows(self) -> int:
        return self.steps * self.rows_per_step

    @property
    def y_chan(self) -> int:
        return self.planes * self.y_rows * 8 * self.runs + _LDS_PAD

    @property
    def lds_bytes(self) -> int:
        dw = (4 if self.split else 2) * self.cg**2 * _DW_ROW
        return 2 * (3 * self.x_copy + self.cg * self.y_chan) + dw

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name,
            f"c{self.cg}",
            f"s{self.s}",
            f"r{self.runs}x{self.rows}",
            f"p{self.planes}",
            f"w{self.waves}",
            flags={"split": self.split, "bf16": self.dtype == "bf16"},
        )

    def splits(self, p: GroupedNcdhwProblem, wanted: int = 1) -> Tuple[int, int]:
        """``(splits, planes of a split)``; every split owns a plane."""
        planes = p.N * p.small[0]
        per = ceil_div(planes, min(wanted, planes) if self.split else 1)
        return ceil_div(planes, per), per

    def grid(self, p: GroupedNcdhwProblem, wanted: int = 1) -> Tuple[int, int, int]:
        return p.G * 3, self.splits(p, wanted)[0], 1


def grouped_ncdhw_wgrad_reason(
    spec: GroupedNcdhwWgradSpec,
    p: Optional[GroupedNcdhwProblem] = None,
    arch: str = "gfx950",
) -> Optional[str]:
    """Why ``spec`` cannot be built, or cannot serve ``p``; None when it can."""
    why = ncdhw_arch_reason(arch)
    if why:
        return why
    if spec.dtype not in ("fp16", "bf16"):
        return "fp16/bf16 only"
    if spec.cg not in (4, 8, 16, 32) or spec.s not in (1, 2):
        return "4, 8, 16 or 32 channels per group, stride 1 or 2"
    if spec.runs not in (1, 2, 4) or spec.rows < 1 or spec.planes < 1:
        return "runs must be 1, 2 or 4"
    if not 1 <= spec.waves <= min(16, spec.units):
        return "1..16 waves, each with a tap set"
    if not ArchTarget.from_gfx(arch).fits_lds(spec.lds_bytes):
        return "LDS too small"
    if p is None:
        return None
    if (p.s, p.cg, p.dtype) != (spec.s, spec.cg, spec.dtype) or p.dgrad:
        return "another stride, group width or data type"
    if min(p.N, p.G, *p.big) < 1:
        return "empty tensor"
    if p.small[1] > spec.rows or p.small[2] > 8 * spec.runs:
        return "the output image is larger than the kernel's"
    x = p.N * p.G * p.cg * p.Di * p.Hi * p.Wi
    if 2 * max(x, p.G * p.cg * p.cg * 27) > I32_MAX - 64:
        return "a tensor exceeds the i32 buffer range"
    return None


_INTS = "X_bytes Y_bytes W_bytes p_N p_G p_Di p_Hi p_Wi p_Do p_Ho p_Wo p_per".split()


def grouped_ncdhw_wgrad_arg_names() -> List[Tuple[str, str]]:
    return [("X", "x"), ("dY", "y"), ("dW", "w")] + [(n, "i32") for n in _INTS]


def grouped_ncdhw_wgrad_arg_values(
    spec: GroupedNcdhwWgradSpec, p: GroupedNcdhwProblem, wanted: int = 1
) -> Dict[str, int]:
    """The int kernargs of ``spec`` on ``p`` (the host mirrors this)."""
    ch = 2 * p.N * p.G * p.cg
    do, ho, wo = p.small
    splits, per = spec.splits(p, wanted)
    slab = p.G * p.cg * p.cg * 27
    return dict(
        X_bytes=ch * p.Di * p.Hi * p.Wi,
        Y_bytes=ch * do * ho * wo,
        W_bytes=4 * splits * slab if spec.split else 2 * slab,
        p_N=p.N, p_G=p.G, p_Di=p.Di, p_Hi=p.Hi, p_Wi=p.Wi,
        p_Do=do, p_Ho=ho, p_Wo=wo, p_per=per,
    )  # fmt: skip


def build_grouped_ncdhw_wgrad(
    spec: GroupedNcdhwWgradSpec, *, arch: str = "gfx950"
) -> KernelDef:
    why = grouped_ncdhw_wgrad_reason(spec, None, arch)
    if why:
        raise ValueError(f"grouped_ncdhw_wgrad: {why}")
    ty = BF16 if spec.dtype == "bf16" else F16
    b = IRBuilder(spec.kernel_name())
    ptr = PtrType(ty, "global")
    X = b.param("X", ptr, noalias=True, readonly=True, align=16)
    Y = b.param("dY", ptr, noalias=True, readonly=True, align=16)
    W = b.param(
        "dW", PtrType(F32 if spec.split else ty, "global"), noalias=True, align=16
    )
    P = {n: b.param(n, I32) for n in _INTS}
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    ci = b.const_i32
    c0, c1, c2, oob = ci(0), ci(1), ci(2), ci(_OOB)
    CG, S, NR, RPS, J = spec.cg, spec.s, spec.runs, spec.rows_per_step, spec.steps
    TP, PB, BH, YH, COLS = spec.tap_set, spec.planes, spec.rows_in, spec.y_rows, 8 * NR
    threads = spec.threads
    i32x4, half8 = VectorType(I32, 4), VectorType(ty, 8)

    rx, ry = b.buffer_rsrc(X, P["X_bytes"]), b.buffer_rsrc(Y, P["Y_bytes"])
    rw = b.buffer_rsrc(W, P["W_bytes"])
    tid = b.thread_id_x()
    lane, wave = b.mod(tid, ci(_WAVE)), b.div(tid, ci(_WAVE))
    group = b.div(b.block_id_x(), ci(3))
    z_tap = b.sub(b.block_id_x(), b.mul(group, ci(3)))
    split = b.block_id_y() if spec.split else c0

    pln_x, pln_y = b.mul(P["p_Hi"], P["p_Wi"]), b.mul(P["p_Ho"], P["p_Wo"])
    vol_x, vol_y = b.mul(P["p_Di"], pln_x), b.mul(P["p_Do"], pln_y)
    first_ch = b.mul(group, ci(CG))
    img_ch = b.mul(P["p_G"], ci(CG))
    grp_x, grp_y = b.mul(first_ch, vol_x), b.mul(first_ch, vol_y)
    img_x, img_y = b.mul(img_ch, vol_x), b.mul(img_ch, vol_y)
    plane0 = b.mul(split, P["p_per"])
    plane_end = b.smin(b.add(plane0, P["p_per"]), b.mul(P["p_N"], P["p_Do"]))

    x_lds = b.smem_alloc(ty, [1, 3 * spec.x_copy], name_hint="X_smem")
    y_lds = b.smem_alloc(ty, [1, CG * spec.y_chan], name_hint="Y_smem")

    # ---- loads: slots of one run of 8 output pixels -------------------------------
    def split_ids(v: Value, *extents: int) -> List[Value]:
        """``v`` in mixed radix, the first extent fastest; the last digit is open."""
        out = []
        for n in extents:
            if n == 1:
                out.append(c0)
                continue
            q = b.div(v, ci(n))
            out.append(b.sub(v, b.mul(q, ci(n))))
            v = q
        return out + [v]

    def dword_mask(first: Value, extent: Value) -> List[Value]:
        """Per dword of a run from pixel ``first``: the bits of pixels in the row."""
        left = b.sub(extent, first)
        out = []
        for i in range(0, 8, 2):
            half = b.select(b.cmp_gt(left, ci(i)), ci(0xFFFF), c0)
            out.append(b.select(b.cmp_gt(left, ci(i + 1)), ci(-1), half))
        return out

    def masked(v: Value, m: List[Value]) -> Value:
        d = b.vec_bitcast(v, i32x4)
        d = b.vec_pack([b.land(b.vec_extract(d, i), m[i]) for i in range(4)], I32)
        return b.vec_bitcast(d, half8)

    # A read past the end of a buffer returns zeros for a dword that is not all inside:
    # the last elements are read on their own.
    x_last = b.buffer_load(rx, b.sub(P["X_bytes"], c2), c0, ty)
    y_last = b.buffer_load(ry, b.sub(P["Y_bytes"], c2), c0, ty)
    last_group = b.cmp_eq(group, b.sub(P["p_G"], c1))
    last_plane = b.sub(b.mul(P["p_N"], P["p_Do"]), c1)

    def slots(total: int):
        for e in range(ceil_div(total, threads)):
            i = b.add(tid, ci(e * threads)) if e else tid
            whole = (e + 1) * threads <= total
            yield i, None if whole else b.cmp_lt(i, ci(total))

    x_slots, y_slots = [], []
    n_x, n_y = CG * PB * BH * NR, CG * PB * YH * NR
    for i, live in slots(n_x):
        r, row, d, c = split_ids(i, NR, BH, PB)
        xx, hh = b.mul(r, ci(8 * S)), b.sub(row, c1)
        ok = b.land(b.cmp_ult(hh, P["p_Hi"]), b.cmp_lt(xx, P["p_Wi"]))
        ok = ok if live is None else b.land(ok, live)
        at = b.add(b.mul(c, ci(spec.x_chan)), b.mul(r, ci(8)))
        at = b.add(at, b.add(b.mul(d, ci(BH * COLS)), b.mul(row, ci(COLS))))
        el = b.add(b.add(grp_x, b.mul(c, vol_x)), b.add(b.mul(hh, P["p_Wi"]), xx))
        masks = [dword_mask(b.add(xx, ci(8 * q)), P["p_Wi"]) for q in range(S)]
        inner = b.land(ok, b.cmp_gt(xx, c0))
        right = b.land(ok, b.cmp_lt(b.add(xx, ci(8)), P["p_Wi"])) if S == 1 else None
        x_slots.append((i, live, d, hh, c, xx, ok, inner, right, el, at, masks))
    for i, live in slots(n_y):
        r, row, d, c = split_ids(i, NR, YH, PB)
        ww = b.mul(r, ci(8))
        ok = b.land(b.cmp_lt(row, P["p_Ho"]), b.cmp_lt(ww, P["p_Wo"]))
        ok = ok if live is None else b.land(ok, live)
        at = b.add(b.mul(c, ci(spec.y_chan)), ww)
        at = b.add(at, b.add(b.mul(d, ci(YH * COLS)), b.mul(row, ci(COLS))))
        el = b.add(b.add(grp_y, b.mul(c, vol_y)), b.add(b.mul(row, P["p_Wo"]), ww))
        y_slots.append((i, live, d, row, c, ww, ok, el, at, dword_mask(ww, P["p_Wo"])))

    def plane_of(plane: Value) -> Tuple[Value, Value, Value]:
        n = b.div(plane, P["p_Do"])
        return n, b.sub(plane, b.mul(n, P["p_Do"])), b.cmp_lt(plane, plane_end)

    def load_tile(plane: Value) -> List[Value]:
        """The tile's reads; ``plane`` is its first output plane."""
        out = []
        for _i, _l, d, _h, _c, _x, ok, inner, right, el, _at, _m in x_slots:
            n, dd, live = plane_of(b.add(plane, d))
            zz = b.sub(b.add(b.mul(dd, ci(S)), z_tap), c1)
            live = b.land(live, b.cmp_ult(zz, P["p_Di"]))
            e = b.add(el, b.add(b.mul(n, img_x), b.mul(zz, pln_x)))
            off = b.mul(e, c2)
            v = b.select(b.land(ok, live), off, oob)
            for q in range(S):
                o = b.add(v, ci(16 * q)) if q else v
                out.append(b.buffer_load_vN(rx, o, c0, ty, 8))
            left = b.select(b.land(inner, live), b.sub(off, c2), oob)
            out.append(b.buffer_load(rx, left, c0, ty))
            if S == 1:
                o = b.select(b.land(right, live), b.add(off, ci(16)), oob)
                out.append(b.buffer_load(rx, o, c0, ty))
        for _i, _l, d, _r, _c, _w, ok, el, _at, _m in y_slots:
            n, dd, live = plane_of(b.add(plane, d))
            e = b.add(el, b.add(b.mul(n, img_y), b.mul(dd, pln_y)))
            v = b.select(b.land(ok, live), b.mul(e, c2), oob)
            out.append(b.buffer_load_vN(ry, v, c0, ty, 8))
        return out

    n_xl = S + 1 + (S == 1)

    def guarded(live, body) -> None:
        if live is None:
            body()
        else:
            with b.scf_if(live):
                body()

    def store_tile(plane: Value, vals: List[Value]) -> None:
        for k, slot in enumerate(x_slots):
            _i, live, d, hh, c, xx, _ok, _in, _right, _el, at, masks = slot
            vs = vals[k * n_xl : (k + 1) * n_xl]

            def body():
                w = [masked(vs[q], masks[q]) for q in range(S)]
                # pixels xx - 1 .. xx + 8 * S (the last one only without a stride)
                px = [vs[S]] + [b.vec_extract(v, j) for v in w for j in range(8)]
                if S == 1:
                    px.append(vs[S + 1])
                for x in range(3):
                    v = b.vec_pack([px[x + S * j] for j in range(8)], ty)
                    b.smem_store_vN(x_lds, [c0, b.add(at, ci(x * spec.x_copy))], v, 8)
                pos = b.sub(b.sub(P["p_Wi"], c1), xx)
                n, dd, _ = plane_of(b.add(plane, d))
                zz = b.sub(b.add(b.mul(dd, ci(S)), z_tap), c1)
                own = b.land(last_group, b.cmp_ult(pos, ci(8 * S)))
                own = b.land(own, b.cmp_eq(c, ci(CG - 1)))
                own = b.land(own, b.cmp_eq(hh, b.sub(P["p_Hi"], c1)))
                own = b.land(own, b.cmp_eq(zz, b.sub(P["p_Di"], c1)))
                own = b.land(own, b.cmp_eq(n, b.sub(P["p_N"], c1)))
                with b.scf_if(own):
                    for x in range(3):
                        i = b.sub(b.add(pos, c1), ci(x))
                        here = b.cmp_ult(i, ci(8 * S))
                        if S == 2:
                            here = b.land(here, b.cmp_eq(b.mod(i, c2), c0))
                            i = b.div(i, c2)
                        with b.scf_if(here):
                            e = b.add(b.add(at, ci(x * spec.x_copy)), i)
                            b.smem_store_vN(x_lds, [c0, e], x_last, 1)

            guarded(live, body)
        base = len(x_slots) * n_xl
        for k, slot in enumerate(y_slots):
            _i, live, d, row, c, ww, _ok, _el, at, mask = slot

            def body():
                b.smem_store_vN(y_lds, [c0, at], masked(vals[base + k], mask), 8)
                pos = b.sub(b.sub(P["p_Wo"], c1), ww)
                own = b.land(last_group, b.cmp_ult(pos, ci(8)))
                own = b.land(own, b.cmp_eq(c, ci(CG - 1)))
                own = b.land(own, b.cmp_eq(row, b.sub(P["p_Ho"], c1)))
                own = b.land(own, b.cmp_eq(b.add(plane, d), last_plane))
                own = b.land(own, b.cmp_lt(last_plane, plane_end))
                with b.scf_if(own):
                    b.smem_store_vN(y_lds, [c0, b.add(at, pos)], y_last, 1)

            guarded(live, body)

    # ---- MFMAs ---------------------------------------------------------------------
    atom = mfma_atom(spec.dtype, 16, 16, 32)
    mma = WideKMfma(arch, atom)
    row_a, k_blk = b.mod(lane, ci(16)), b.div(lane, ci(16))
    q_row, q_run = b.div(k_blk, ci(NR)), b.mod(k_blk, ci(NR))
    UPW, side = spec.units_per_wave, ceil_div(CG, 16)
    units = []  # per unit: tap set, X block, dY block, LDS elements of its operands
    for u in range(UPW):
        uid = b.add(b.mul(wave, ci(UPW)), ci(u))
        bx = by = c0
        if side > 1:
            taps = b.div(uid, ci(side * side))
            part = b.sub(uid, b.mul(taps, ci(side * side)))
            bx, by = b.mod(part, ci(side)), b.div(part, ci(side))
        else:
            taps = uid
        # A row: channel, then tap of the set
        t = b.mod(row_a, ci(TP)) if TP > 1 else c0
        tap = b.add(b.mul(taps, ci(TP)), t)
        tap = b.smin(tap, ci(_PLANE_TAPS - 1))  # a row past the taps is not stored
        y = b.div(tap, ci(3))
        x = b.sub(tap, b.mul(y, ci(3)))
        c = b.add(b.mul(bx, ci(16)), b.div(row_a, ci(TP)))
        k = b.add(b.mul(by, ci(16)), row_a)
        ea = b.add(b.mul(x, ci(spec.x_copy)), b.mul(c, ci(spec.x_chan)))
        ea = b.add(ea, b.mul(b.add(y, b.mul(q_row, ci(S))), ci(COLS)))
        ea = b.add(ea, b.mul(q_run, ci(8)))
        if CG < 16:
            k = b.smin(k, ci(CG - 1))  # not stored
        eb = b.add(b.mul(k, ci(spec.y_chan)), b.mul(q_row, ci(COLS)))
        units.append((taps, bx, by, ea, b.add(eb, b.mul(q_run, ci(8)))))

    def mfma_tile(accs: List[Value]) -> List[Value]:
        accs = list(accs)
        for u, (_t, _bx, _by, ea, eb) in enumerate(units):
            for d in range(PB):
                for j in range(J):
                    oa = d * BH * COLS + j * RPS * S * COLS
                    ob = d * YH * COLS + j * RPS * COLS
                    fa = b.smem_load_vN(x_lds, c0, b.add(ea, ci(oa)), dtype=ty, n=8)
                    fb = b.smem_load_vN(y_lds, c0, b.add(eb, ci(ob)), dtype=ty, n=8)
                    accs[u] = mma.emit(b, fa, fb, accs[u])
        return accs

    zero4 = b.zero_vec_f32(atom.c_per_lane)
    first = load_tile(plane0)
    names = [f"acc{i}" for i in range(UPW)] + [f"v{i}" for i in range(len(first))]
    loop = b.scf_for_iter(
        plane0, plane_end, ci(PB), list(zip(names, [zero4] * UPW + first)), iv_name="p"
    )
    with loop as (iv, it):
        store_tile(iv, list(it[UPW:]))
        b.sync_lds_only()
        nxt = load_tile(b.add(iv, ci(PB)))
        accs = mfma_tile(list(it[:UPW]))
        b.sync_lds_only()
        b.scf_yield(*accs, *nxt)
    accs = list(loop.results)[:UPW]

    # ---- output ----------------------------------------------------------------------
    # C: rows 4 * k_blk .. + 3 (X channel, tap) of column row_a (dY channel)
    # The 9 taps of a channel pair are staged side by side and stored together.
    size, out_ty = (4, F32) if spec.split else (2, ty)
    out_lds = b.smem_alloc(out_ty, [1, CG * CG * _DW_ROW], name_hint="W_smem")
    for (taps, bx, by, _ea, _eb), acc in zip(units, accs):
        half = acc
        if not spec.split:
            half = (b.vec_trunc_f32_to_bf16 if ty is BF16 else b.vec_trunc_f32_to_f16)(
                acc
            )
        k = b.add(b.mul(by, ci(16)), row_a)
        ok0 = b.cmp_lt(k, ci(CG))
        if spec.units % UPW:
            ok0 = b.land(ok0, b.cmp_lt(taps, ci(ceil_div(_PLANE_TAPS, TP))))
        for r in range(4):
            row = b.add(b.mul(k_blk, ci(4)), ci(r))
            c = b.add(b.mul(bx, ci(16)), b.div(row, ci(TP)))
            tap = b.add(b.mul(taps, ci(TP)), b.mod(row, ci(TP)) if TP > 1 else c0)
            ok = b.land(ok0, b.cmp_lt(tap, ci(_PLANE_TAPS)))
            at = b.add(b.mul(b.add(b.mul(k, ci(CG)), c), ci(_DW_ROW)), tap)
            with b.scf_if(ok):
                b.smem_store_vN(out_lds, [c0, at], b.vec_extract(half, r), 1)
    b.sync_lds_only()
    base = b.add(b.mul(b.mul(first_ch, ci(CG)), ci(27)), b.mul(z_tap, ci(9)))
    if spec.split:
        base = b.add(base, b.mul(split, b.mul(b.mul(img_ch, ci(CG)), ci(27))))
    for i, live in slots(CG * CG):
        pair = i if live is None else b.select(live, i, c0)
        at, e = b.mul(pair, ci(_DW_ROW)), b.add(base, b.mul(pair, ci(27)))
        for t in range(0, _PLANE_TAPS, 4):
            n = min(4, _PLANE_TAPS - t)
            v = b.smem_load_vN(out_lds, c0, b.add(at, ci(t)), dtype=out_ty, n=n)
            off = b.mul(b.add(e, ci(t)), ci(size))
            off = off if live is None else b.select(live, off, oob)
            if n == 1 and not isinstance(v.type, VectorType):
                v = b.vec_pack([v], out_ty)
            b.buffer_store_vN(rw, off, c0, v)
    b.ret()
    return b.kernel
