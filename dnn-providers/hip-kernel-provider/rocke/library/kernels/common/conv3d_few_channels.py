# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""3x3x3 convolution of a wide NDHWC tensor with a three-channel one (MFMA, bf16).

With ``K = 3`` output channels a filter has only ``27 * 3 = 81`` values per input
channel, so all three directions are one dense GEMM over (pixel, input channel,
filter column), a filter column being a (tap, output channel) pair:

* **fwd**: ``P[q, col] = sum_c X[q, c] W[col, c]`` for every input pixel ``q``, then
  ``Y[q - tap, k] += P[q, (tap, k)]``. A workgroup owns a box of Y, reads the box of X
  it depends on once and adds the partial sums up in LDS (fp32).
* **dgrad**: ``dX[q, c] = sum_col Y[q - tap, k] W[col, c]``. A workgroup owns a box of
  dX; the window of Y sits in LDS.
* **wgrad**: ``dW[col, c] = sum_q Y[q - tap, k] X[q, c]``. A workgroup sums over several
  boxes of X in registers (the window of Y in LDS), adds its waves up in LDS and stores
  one fp32 slab; the fold kernel (:func:`build_few_channels_fold`) adds the slabs.

The three-channel tensor is only read and written element by element (2 bytes), never
past its last element. Unit strides and dilations, no padding; every extent is a launch
argument except the channel counts. All partial sums are fp32.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from rocke.core.ir import (
    BF16,
    F32,
    I32,
    IRBuilder,
    KernelDef,
    PtrType,
    Value,
    VectorType,
)

DIRECTIONS = ("fwd", "dgrad", "wgrad")
K = 3
TAPS = 27
COLS = TAPS * K
WAVE = 64
ATOM = 16
#: Groups of ATOM filter columns.
COL_GROUPS = (COLS + ATOM - 1) // ATOM
MAX_LDS_DWORDS = 65536 // 4
#: Slab shares a fold workgroup sums side by side.
FOLD_PARTS = 4

#: The kernarg block of the convolution kernels: these pointers, then SCALARS. X / W / Y
#: keep their forward role in every direction; the wgrad stores to the slabs S, not to W.
POINTERS = {"fwd": "XWY", "dgrad": "XWY", "wgrad": "XYS"}
#: X's extents, the depth and height of the box a workgroup owns (of Y for the fwd, of X
#: or dX otherwise), the boxes of the problem and the launch's workgroups.
SCALARS: Tuple[str, ...] = ("Di", "Hi", "Wi", "box_z", "box_y", "boxes", "wgs")


@dataclass(frozen=True)
class FewChannelsSpec:
    """``channels``: of the wide tensor, 32, 64 or 96. ``waves`` per workgroup;
    ``blocks_x`` 16-pixel runs along w in a box; ``lds_dwords`` the LDS a launch's box may
    fill; ``xcds`` > 1 keeps neighbouring boxes on one chiplet."""

    direction: str
    channels: int = 96
    waves: int = 8
    blocks_x: int = 2
    lds_dwords: int = 15872
    xcds: int = 1

    def check(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction {self.direction!r} not in {DIRECTIONS}")
        if self.channels not in (32, 64, 96):
            raise ValueError("channels must be 32, 64 or 96")
        if self.waves not in (1, 2, 4, 8, 16) or not 1 <= self.blocks_x <= 8:
            raise ValueError("waves or blocks_x out of range")
        if not 0 < self.lds_dwords <= MAX_LDS_DWORDS:
            raise ValueError("lds_dwords exceeds the workgroup's LDS")
        if self.direction == "wgrad" and (
            self.lds_dwords < ATOM * self.channels * self.waves
        ):
            raise ValueError("the wgrad reduction does not fit lds_dwords")
        if self.xcds < 1:
            raise ValueError("xcds must be positive")

    @property
    def threads(self) -> int:
        return self.waves * WAVE

    @property
    def box_x(self) -> int:
        """The owned box's w extent: whole runs of X, less the fwd's two halo pixels."""
        return ATOM * self.blocks_x - (2 if self.direction == "fwd" else 0)

    def kernel_name(self) -> str:
        return (
            f"rocke_conv3d_few_channels_{self.direction}_c{self.channels}"
            f"_w{self.waves}_b{self.blocks_x}_l{self.lds_dwords}_x{self.xcds}"
        )


def is_valid_few_channels_spec(spec: FewChannelsSpec, arch: str) -> Tuple[bool, str]:
    if arch != "gfx942":
        return False, f"arch {arch} is not gfx942"
    try:
        spec.check()
    except ValueError as e:
        return False, str(e)
    return True, "ok"


def _column(col: int) -> Tuple[int, int, int, int]:
    """Filter column (W's row order) -> (tz, ty, tx, k)."""
    k, tap = divmod(col, TAPS)
    return tap // 9, tap // 3 % 3, tap % 3, k


#: Slots of the columns of one tap along w (_fwd_columns).
FWD_SLOTS = (9 * K + 3) // 4


def _fwd_columns() -> List[List[int]]:
    """The forward's filter columns as 24 slots of four (-1: none). The columns of a slot
    differ in their output row or channel and share the tap along w, so the 64 sums a slot
    holds go to 64 places."""
    out = []
    for tx in range(3):
        cols = [k * TAPS + 3 * t + tx for t in range(9) for k in range(K)] + [-1]
        out += [cols[i : i + 4] for i in range(0, len(cols), 4)]
    return out + [[-1] * 4] * (4 * COL_GROUPS - len(out))


class _Emitter:
    def __init__(self, b: IRBuilder, spec: FewChannelsSpec) -> None:
        self.b, self.s = b, spec
        c = self.c = b.const_i32
        b.kernel.attrs["max_workgroup_size"] = spec.threads
        stored = {"fwd": "Y", "dgrad": "X", "wgrad": "S"}[spec.direction]
        self.ptr = {}
        for name in POINTERS[spec.direction]:
            self.ptr[name] = b.param(
                name,
                PtrType(F32 if name == "S" else BF16, "global"),
                noalias=True,
                readonly=name != stored,
                writeonly=name == stored,
                align=2 if name == "Y" else 16,
            )
        for name in SCALARS:
            setattr(self, name, b.param(name, I32))
        self.Do, self.Ho, self.Wo = (
            b.sub(v, c(2)) for v in (self.Di, self.Hi, self.Wi)
        )
        self.tid = b.thread_id_x()
        self.wave = b.lshr(self.tid, c(6))
        lane = b.land(self.tid, c(63))
        #: An MFMA operand's lane holds row / column ``n`` and depth quarter ``q``; an
        #: accumulator's register r (A row 4 q + r, B column n).
        self.n, self.q = b.land(lane, c(15)), b.lshr(lane, c(4))
        self.zero = c(0)
        self.lds = b.smem_alloc(I32, [spec.lds_dwords], name_hint="lds")
        #: ATOM-wide groups of the wide tensor's channels.
        self.rows = spec.channels // ATOM

    # ---- small helpers -------------------------------------------------------
    def sums(self, *terms: Value) -> Value:
        out = terms[0]
        for t in terms[1:]:
            out = self.b.add(out, t)
        return out

    def by_quarter(self, values: Sequence[int]) -> Value:
        """The constant ``values[q]`` of the lane's depth quarter."""
        b, c = self.b, self.c
        if len(set(values)) == 1:
            return c(values[0])
        lo = b.select(b.cmp_eq(self.q, c(0)), c(values[0]), c(values[1]))
        hi = b.select(b.cmp_eq(self.q, c(2)), c(values[2]), c(values[3]))
        return b.select(b.cmp_lt(self.q, c(2)), lo, hi)

    def table(self, values: Sequence[int]) -> Value:
        """The constant ``values[n]`` of the lane's row, each from -1 to 126."""
        b, c = self.b, self.c
        out = None
        for i in range(0, ATOM, 4):
            word = c(sum((v + 1) << 8 * j for j, v in enumerate(values[i : i + 4])))
            hit = b.cmp_eq(b.lshr(self.n, c(2)), c(i // 4))
            out = word if out is None else b.select(hit, word, out)
        at = b.shl(b.land(self.n, c(3)), c(3))
        return b.sub(b.land(b.lshr(out, at), c(0xFF)), c(1))

    def ceil_div(self, v: Value, d: Value) -> Value:
        b = self.b
        return b.div(b.sub(b.add(v, d), self.c(1)), d)

    def frag(self, lo: Value, hi: Value) -> Value:
        """Two dwords as an MFMA operand."""
        b = self.b
        return b.vec_bitcast(b.vec_pack([lo, hi], I32), VectorType(BF16, 4))

    def pair(self, lo: Value, hi: Value) -> Value:
        """Two zero-extended halves as a dword."""
        return self.b.lor(lo, self.b.shl(hi, self.c(16)))

    def load_channels(self, name: str, idx: Value, count: int) -> List[Value]:
        """``count`` dwords (2 ``count`` channels) at element ``idx``."""
        b, out, at = self.b, [], 0
        while at < count:
            n = min(4, count - at)
            src = b.add(idx, self.c(2 * at))
            if n == 1:
                v = b.global_load_vN(self.ptr[name], src, BF16, 2, align=4)
                out.append(b.bitcast(v, I32))
            else:
                kind = VectorType(I32, n)
                v = b.global_load_vN(self.ptr[name], src, BF16, 2 * n, align=4)
                v = b.vec_bitcast(v, kind)
                out += [b.vec_extract(v, i) for i in range(n)]
            at += n
        return out

    def interleave(self, a: Value, d: Value) -> Tuple[Value, Value]:
        """((a0, a1), (d0, d1)) -> (a0, d0), (a1, d1), halves of dwords."""
        b, c = self.b, self.c
        lo = b.lor(b.land(a, c(0xFFFF)), b.shl(d, c(16)))
        hi = b.lor(b.lshr(a, c(16)), b.land(d, c(-65536)))
        return lo, hi

    def lds_dword(self, at: Value) -> Value:
        b = self.b
        return b.vec_extract(b.smem_load_vN(self.lds, at, dtype=I32, n=1), 0)

    def box_counts(self, extents: Sequence[Value]) -> List[Value]:
        """The boxes per axis of the owned tensor of ``extents`` (d, h, w)."""
        sizes = (self.box_z, self.box_y, self.c(self.s.box_x))
        return [self.ceil_div(e, s) for e, s in zip(extents, sizes)]

    def box_origin(self, index: Value, counts: Sequence[Value]) -> List[Value]:
        """Box ``index`` -> (n, z0, y0, x0); w fastest."""
        b = self.b
        nz, ny, nx = counts
        rest, ix = b.div(index, nx), b.mod(index, nx)
        rest, iy = b.div(rest, ny), b.mod(rest, ny)
        n, iz = b.div(rest, nz), b.mod(rest, nz)
        return [
            n,
            b.mul(iz, self.box_z),
            b.mul(iy, self.box_y),
            b.mul(ix, self.c(self.s.box_x)),
        ]

    def workgroup(self) -> Value:
        """This workgroup's rank; with ``xcds`` the ranks of a chiplet are consecutive
        (the hardware deals the ids to the chiplets in turn)."""
        b, c, x = self.b, self.c, self.s.xcds
        wg = b.block_id_x()
        if x == 1:
            return wg
        chip, at = b.mod(wg, c(x)), b.div(wg, c(x))
        each, extra = b.div(self.wgs, c(x)), b.mod(self.wgs, c(x))
        return self.sums(at, b.mul(chip, each), b.smin(chip, extra))

    def trips(self, nz: Value, ny: Value) -> Value:
        """The runs of a box of ``nz`` x ``ny`` rows, shared out to the waves."""
        total = self.b.mul(self.b.mul(nz, ny), self.c(self.s.blocks_x))
        return self.ceil_div(total, self.c(self.s.waves))

    def run(self, trip: Value, ny: Value) -> Tuple[Value, Value, Value]:
        """The wave's run ``trip`` in box coordinates: (z, y, first x)."""
        b, c = self.b, self.c
        i = b.add(b.mul(trip, c(self.s.waves)), self.wave)
        rest, bx = b.div(i, c(self.s.blocks_x)), b.mod(i, c(self.s.blocks_x))
        return b.div(rest, ny), b.mod(rest, ny), b.mul(bx, c(ATOM))

    def pixel(self, n: Value, z: Value, y: Value, x: Value) -> Value:
        """The pixel index of X."""
        b = self.b
        return b.add(
            b.mul(b.add(b.mul(b.add(b.mul(n, self.Di), z), self.Hi), y), self.Wi), x
        )

    def inside(self, z: Value, y: Value, x: Value) -> Value:
        b = self.b
        return b.land(
            b.land(b.cmp_lt(z, self.Di), b.cmp_lt(y, self.Hi)), b.cmp_lt(x, self.Wi)
        )

    def mfma(self, a: Value, x: Value, acc: Value) -> Value:
        return self.b.mfma_f32_16x16x16_bf16(a, x, acc)

    # ---- the window of Y in LDS ----------------------------------------------
    def stage_window(self, origin, nz: Value, ny: Value, nx: int, dwords) -> None:
        """LDS pixel (z, y, x) = the words ``dwords(load)`` of Y pixel ``origin - 2 +
        (z, y, x)``, zero outside Y; ``load(dx, k)`` reads channel ``k`` of the pixel
        ``dx`` further along w."""
        b, c = self.b, self.c
        total = b.mul(b.mul(nz, ny), c(nx))
        z0, y0, x0 = (b.sub(v, c(2)) for v in origin[1:])
        with b.scf_for(
            self.zero, self.ceil_div(total, c(self.s.threads)), c(1), iv_name="st"
        ) as j:
            i = b.add(b.mul(j, c(self.s.threads)), self.tid)
            with b.scf_if(b.cmp_lt(i, total)):
                rest, dx = b.div(i, c(nx)), b.mod(i, c(nx))
                z, y = b.add(z0, b.div(rest, ny)), b.add(y0, b.mod(rest, ny))
                x = b.add(x0, dx)
                row = b.add(b.mul(b.add(b.mul(origin[0], self.Do), z), self.Ho), y)
                row = b.mul(row, self.Wo)
                rows_in = b.land(
                    b.land(b.cmp_ge(z, self.zero), b.cmp_lt(z, self.Do)),
                    b.land(b.cmp_ge(y, self.zero), b.cmp_lt(y, self.Ho)),
                )

                def load(step: int, k: int) -> Value:
                    xs = b.add(x, c(step))
                    ok = b.land(b.cmp_ge(xs, self.zero), b.cmp_lt(xs, self.Wo))
                    ok = b.land(rows_in, ok)
                    at = b.add(b.mul(b.add(row, xs), c(K)), c(k))
                    v = b.global_load_i16(self.ptr["Y"], b.select(ok, at, self.zero))
                    return b.select(ok, b.zext(v, I32), self.zero)

                values = dwords(load)
                base = b.mul(i, c(len(values)))
                for w, v in enumerate(values):
                    b.smem_store_vN(self.lds, [b.add(base, c(w))], v, 1)
        b.sync(fence="workgroup")

    # ---- forward -------------------------------------------------------------
    def fwd(self) -> None:
        b, c, s = self.b, self.c, self.s
        dw = s.channels // 8  # dwords a lane holds of a pixel or a filter column
        n0, z0, y0, x0 = origin = self.box_origin(
            self.workgroup(), self.box_counts((self.Do, self.Ho, self.Wo))
        )
        # LDS: the sums of the box's rows of Y, two pixels of margin at both ends, then a
        # spare row for the sums of other boxes' rows.
        line = c((s.box_x + 4) * K)
        spare = b.mul(self.box_z, self.box_y)
        words = b.mul(b.add(spare, c(1)), line)
        zeros = b.zero_vec(I32, 4)
        with b.scf_for(
            self.zero, self.ceil_div(words, c(4 * s.threads)), c(1), iv_name="zf"
        ) as j:
            at = b.mul(b.add(b.mul(j, c(s.threads)), self.tid), c(4))
            with b.scf_if(b.cmp_lt(at, words)):
                b.smem_store_vN(self.lds, [at], zeros, 4)
        # The filter: row n = 4 q' + r of group g holds column order[4 g + r][q'].
        order = _fwd_columns()
        filt = []
        for g in range(COL_GROUPS):
            col = self.table([order[4 * g + n % 4][n // 4] for n in range(ATOM)])
            ok = b.cmp_ge(col, self.zero)
            at = b.add(
                b.mul(b.select(ok, col, self.zero), c(s.channels)),
                b.mul(self.q, c(2 * dw)),
            )
            v = self.load_channels("W", at, dw)
            if min(min(x) for x in order[4 * g : 4 * g + 4]) < 0:
                v = [b.select(ok, x, self.zero) for x in v]
            filt.append([self.frag(v[2 * i], v[2 * i + 1]) for i in range(dw // 2)])
        # Per slot of a tap along w: the taps along d and h and the output channel.
        taps = []
        for cols in order[:FWD_SLOTS]:
            tz, ty, _, k = zip(*(_column(max(x, 0)) for x in cols))
            # No column: a row of the box above the first, whose sums go to the spare row.
            tz = [t if x >= 0 else self.s.lds_dwords for t, x in zip(tz, cols)]
            taps.append([self.by_quarter(v) for v in (tz, ty, k)])

        # The X box's rows: a wave owns every third row group, so the waves never add to
        # the same row of Y between two barriers.
        nz, ny = b.add(self.box_z, c(2)), b.add(self.box_y, c(2))
        depth = b.mul(nz, c(s.blocks_x))
        trips = b.mul(self.ceil_div(ny, c(3 * s.waves)), depth)

        def load(phase: Value, trip: Value) -> List[Value]:
            """Run ``trip`` of the phase: its pixels, then its box row and column."""
            group, rest = b.div(trip, depth), b.mod(trip, depth)
            z, x = b.div(rest, c(s.blocks_x)), b.mod(rest, c(s.blocks_x))
            y = b.add(b.mul(group, c(s.waves)), self.wave)
            y = b.add(b.mul(y, c(3)), phase)
            x = b.add(b.mul(x, c(ATOM)), self.n)
            gz, gy, gx = b.add(z0, z), b.add(y0, y), b.add(x0, x)
            ok = b.land(self.inside(gz, gy, gx), b.cmp_lt(y, ny))
            at = b.add(
                b.mul(
                    b.select(ok, self.pixel(n0, gz, gy, gx), self.zero), c(s.channels)
                ),
                b.mul(self.q, c(2 * dw)),
            )
            v = self.load_channels("X", at, dw)
            return [b.select(ok, e, self.zero) for e in v] + [z, y, x]

        first = load(self.zero, self.zero)
        names = [f"x{i}" for i in range(len(first))]
        outer = b.scf_for_iter(
            self.zero, c(3), c(1), list(zip(names, first)), iv_name="phase"
        )
        with outer as (phase, held):
            b.sync_lds_only(fence="workgroup")
            inner = b.scf_for_iter(
                self.zero,
                trips,
                c(1),
                [("r" + n, v) for n, v in zip(names, held)],
                iv_name="trip",
            )
            with inner as (trip, cur):
                after = b.add(trip, c(1))
                wrap = b.cmp_ge(after, trips)
                nxt = load(
                    b.select(wrap, b.add(phase, c(1)), phase),
                    b.select(wrap, self.zero, after),
                )
                self._add_run(cur, filt, taps, dw, line, spare)
                b.scf_yield(*nxt)
            b.scf_yield(*inner.results)
        b.sync(fence="workgroup")
        self._store_sums(origin, line)

    def _add_run(self, cur, filt, taps, dw: int, line: Value, spare: Value) -> None:
        """The products of 16 pixels of X, added to their rows of Y."""
        b, c = self.b, self.c
        z, y, x = cur[dw:]
        px = [self.frag(cur[2 * i], cur[2 * i + 1]) for i in range(dw // 2)]
        sums = []
        for g in range(COL_GROUPS):
            acc = b.zero_vec_f32(4)
            for w, p in zip(filt[g], px):
                acc = self.mfma(w, p, acc)
            sums += [b.vec_extract(acc, r) for r in range(4)]
        at = []
        for tz, ty, k in taps:
            oz, oy = b.sub(z, tz), b.sub(y, ty)
            ok = b.land(
                b.land(b.cmp_ge(oz, self.zero), b.cmp_lt(oz, self.box_z)),
                b.land(b.cmp_ge(oy, self.zero), b.cmp_lt(oy, self.box_y)),
            )
            row = b.select(ok, b.add(b.mul(oz, self.box_y), oy), spare)
            at.append(self.sums(b.mul(row, line), b.mul(x, c(K)), k))
        for tx in range(3):
            place = [b.add(a, c((2 - tx) * K)) for a in at]
            old = [b.bitcast(self.lds_dword(p), F32) for p in place]
            for i, (p, v) in enumerate(zip(place, old)):
                v = b.fadd(v, sums[tx * FWD_SLOTS + i])
                b.smem_store_vN(self.lds, [p], b.bitcast(v, I32), 1)
            # The next reads take what other lanes of the wave stored here: an order the
            # compiler does not see.
            b.fence(scope="workgroup")

    def _store_sums(self, origin, line: Value) -> None:
        """The box's sums, rounded once, to Y."""
        b, c, s = self.b, self.c, self.s
        n0, z0, y0, x0 = origin
        row = s.box_x * K
        wide = b.mul(self.Wo, c(K))
        total = b.mul(b.mul(self.box_z, self.box_y), c(row))
        with b.scf_for(
            self.zero, self.ceil_div(total, c(s.threads)), c(1), iv_name="ep"
        ) as j:
            i = b.add(b.mul(j, c(s.threads)), self.tid)
            rest, e = b.div(i, c(row)), b.mod(i, c(row))
            z, y = b.div(rest, self.box_y), b.mod(rest, self.box_y)
            gz, gy = b.add(z0, z), b.add(y0, y)
            ge = b.add(b.mul(x0, c(K)), e)
            ok = b.land(
                b.land(b.cmp_lt(i, total), b.cmp_lt(gz, self.Do)),
                b.land(b.cmp_lt(gy, self.Ho), b.cmp_lt(ge, wide)),
            )
            with b.scf_if(ok):
                at = self.sums(b.mul(rest, line), e, c(2 * K))
                v = b.bitcast(self.lds_dword(at), F32)
                rows = b.add(b.mul(b.add(b.mul(n0, self.Do), gz), self.Ho), gy)
                b.global_store(
                    self.ptr["Y"],
                    b.add(b.mul(rows, wide), ge),
                    b.trunc_f32_to_bf16(v),
                    align=2,
                )

    # ---- backward data -------------------------------------------------------
    def wide_filter(self, slots) -> List[List[Value]]:
        """``[channel group][depth group]`` operands: row m of group g is channel
        ``rows * m + g``; ``slots[4 i + q]`` the two filter columns of depth dword ``i`` of
        quarter ``q`` (-1: zero)."""
        b, c, rows = self.b, self.c, self.rows
        words = []
        for i in range(len(slots) // 4):
            half = []
            for h in range(2):
                cols = [slots[4 * i + q][h] for q in range(4)]
                at = b.add(
                    self.by_quarter([max(x, 0) * self.s.channels for x in cols]),
                    b.mul(self.n, c(rows)),
                )
                v = self.load_channels("W", at, rows // 2)
                if min(cols) < 0:
                    ok = b.cmp_ne(self.by_quarter([int(x >= 0) for x in cols]), c(0))
                    v = [b.select(ok, x, self.zero) for x in v]
                half.append(v)
            words.append([e for lo, hi in zip(*half) for e in self.interleave(lo, hi)])
        return [
            [self.frag(lo[g], hi[g]) for lo, hi in zip(words[::2], words[1::2])]
            for g in range(rows)
        ]

    def dgrad(self) -> None:
        b, c, s, rows = self.b, self.c, self.s, self.rows
        n0, z0, y0, x0 = origin = self.box_origin(
            self.workgroup(), self.box_counts((self.Di, self.Hi, self.Wi))
        )
        nz, ny, nx = b.add(self.box_z, c(2)), b.add(self.box_y, c(2)), s.box_x + 2
        # LDS words of a pixel: channels (0, 1), and channel 2 of it and of the next.
        self.stage_window(
            origin,
            nz,
            ny,
            nx,
            lambda load: [
                self.pair(load(0, 0), load(0, 1)),
                self.pair(load(0, 2), load(1, 2)),
            ],
        )
        # Depth dwords: the filter columns of the halves, the window word (planes, lines,
        # words from the pixel's own less two) and its mask.
        slots = []
        for t in range(9):
            dz, dy, col = 2 - t // 3, 2 - t % 3, 3 * t
            for tx in range(3):
                cols = (col + tx, TAPS + col + tx)
                slots.append((cols, (dz, dy, 2 * (2 - tx)), -1))
            cols = (2 * TAPS + col + 1, 2 * TAPS + col)
            slots.append((cols, (dz, dy, 3), -1))
        for t in range(9):
            dz, dy = 2 - t // 3, 2 - t % 3
            slots.append(((2 * TAPS + 3 * t + 2, -1), (dz, dy, 1), 0xFFFF))
        while len(slots) % 8:
            slots.append(((-1, -1), (0, 0, 0), 0))
        filt = self.wide_filter([e[0] for e in slots])
        line = c(2 * nx)
        plane = b.mul(ny, line)
        place = []
        for i in range(0, len(slots), 4):
            tz, ty, e = zip(*(x[1] for x in slots[i : i + 4]))
            at = self.sums(
                b.mul(self.by_quarter(tz), plane),
                b.mul(self.by_quarter(ty), line),
                self.by_quarter(e),
            )
            m = [x[2] for x in slots[i : i + 4]]
            place.append((at, None if set(m) == {-1} else self.by_quarter(m)))
        with b.scf_for(
            self.zero, self.trips(self.box_z, self.box_y), c(1), iv_name="trip"
        ) as trip:
            z, y, x = self.run(trip, self.box_y)
            x = b.add(x, self.n)
            gz, gy, gx = b.add(z0, z), b.add(y0, y), b.add(x0, x)
            in_box = b.cmp_lt(z, self.box_z)
            ok = b.land(self.inside(gz, gy, gx), in_box)
            z = b.select(in_box, z, self.zero)
            home = self.sums(b.mul(z, plane), b.mul(y, line), b.mul(x, c(2)))
            v = [self.lds_dword(b.add(home, p)) for p, _ in place]
            v = [e if m is None else b.land(e, m) for e, (_, m) in zip(v, place)]
            ops = [self.frag(lo, hi) for lo, hi in zip(v[::2], v[1::2])]
            accs = []
            for g in range(rows):
                acc = b.zero_vec_f32(4)
                for w, y_op in zip(filt[g], ops):
                    acc = self.mfma(w, y_op, acc)
                accs.append(acc)
            # Row 4 q + r of group g is channel rows (4 q + r) + g.
            out = [b.vec_extract(accs[g], r) for r in range(4) for g in range(rows)]
            with b.scf_if(ok):
                at = b.add(
                    b.mul(self.pixel(n0, gz, gy, gx), c(s.channels)),
                    b.mul(self.q, c(4 * rows)),
                )
                for i in range(0, len(out), 8):
                    part = b.vec_pack(
                        [b.trunc_f32_to_bf16(o) for o in out[i : i + 8]], BF16
                    )
                    b.global_store_vN(self.ptr["X"], b.add(at, c(i)), part, 8, align=16)

    # ---- backward weight -----------------------------------------------------
    def wgrad(self) -> None:
        b, c, s, rows = self.b, self.c, self.s, self.rows
        counts = self.box_counts((self.Di, self.Hi, self.Wi))
        nz, ny, nx = b.add(self.box_z, c(2)), b.add(self.box_y, c(2)), s.box_x + 2
        line = c(K * nx)
        plane = b.mul(ny, line)
        rank = self.workgroup()
        # Column 16 h + n: its tap's place and channel in the window, plus the pixel of
        # the lane's depth quarter.
        place = []
        for h in range(COL_GROUPS):
            col = b.smin(b.add(self.n, c(ATOM * h)), c(COLS - 1))
            k, tap = b.div(col, c(TAPS)), b.mod(col, c(TAPS))
            tz, rest = b.div(tap, c(9)), b.mod(tap, c(9))
            ty, tx = b.div(rest, c(3)), b.mod(rest, c(3))
            place.append(
                self.sums(
                    b.mul(b.sub(c(2), tz), plane),
                    b.mul(b.sub(c(2), ty), line),
                    b.mul(b.sub(c(2), tx), c(K)),
                    k,
                    b.mul(self.q, c(4 * K)),
                )
            )
        half = rows // 2

        def load(origin, trip: Value) -> List[Value]:
            """A run's 4 pixels of the lane, then its place in the window."""
            n0, z0, y0, x0 = origin
            z, y, x = self.run(trip, self.box_y)
            gz, gy = b.add(z0, z), b.add(y0, y)
            gx = self.sums(x0, x, b.mul(self.q, c(4)))
            in_box = b.cmp_lt(z, self.box_z)
            first = self.pixel(n0, gz, gy, gx)
            out = []
            for i in range(4):
                ok = b.land(in_box, self.inside(gz, gy, b.add(gx, c(i))))
                at = b.select(ok, b.add(first, c(i)), self.zero)
                at = b.add(b.mul(at, c(s.channels)), b.mul(self.n, c(rows)))
                v = self.load_channels("X", at, half)
                out += [b.select(ok, e, self.zero) for e in v]
            z = b.select(in_box, z, self.zero)
            return out + [self.sums(b.mul(z, plane), b.mul(y, line), b.mul(x, c(K)))]

        def dwords(load_y):
            now, after = ([load_y(dx, k) for k in range(K)] for dx in (0, 1))
            return [self.pair(lo, hi) for lo, hi in zip(now, after)]

        zero = b.zero_vec_f32(4)
        names = [f"s{g}h{h}" for h in range(COL_GROUPS) for g in range(rows)]
        outer = b.scf_for_iter(
            rank, self.boxes, self.wgs, [(n, zero) for n in names], iv_name="box"
        )
        with outer as (box, totals):
            origin = self.box_origin(box, counts)
            b.sync(fence="workgroup")  # every wave is done with the last window
            self.stage_window(origin, nz, ny, nx, dwords)
            first = load(origin, self.zero)
            inner = b.scf_for_iter(
                self.zero,
                self.trips(self.box_z, self.box_y),
                c(1),
                [(f"x{i}", v) for i, v in enumerate(first)]
                + [("a" + n, v) for n, v in zip(names, totals)],
                iv_name="trip",
            )
            with inner as (trip, state):
                cur, accs = state[: len(first)], list(state[len(first) :])
                nxt = load(origin, b.add(trip, c(1)))
                px = [cur[half * i : half * (i + 1)] for i in range(4)]
                lo = [e for u, v in zip(px[0], px[1]) for e in self.interleave(u, v)]
                hi = [e for u, v in zip(px[2], px[3]) for e in self.interleave(u, v)]
                xs = [self.frag(u, v) for u, v in zip(lo, hi)]
                for h in range(COL_GROUPS):
                    at = b.add(cur[-1], place[h])
                    y = self.frag(
                        self.lds_dword(at), self.lds_dword(b.add(at, c(2 * K)))
                    )
                    for g in range(rows):
                        i = h * rows + g
                        accs[i] = self.mfma(xs[g], y, accs[i])
                b.scf_yield(*nxt, *accs)
            b.scf_yield(*inner.results[len(first) :])
        self._reduce(rank, outer.results)

    def _reduce(self, rank: Value, totals) -> None:
        """The waves' sums, added up in LDS in wave order, to the workgroup's slab: one
        group of columns at a time."""
        b, c, s, rows = self.b, self.c, self.s, self.rows
        slab, size, vec = COLS * s.channels, ATOM * s.channels, 4
        chans = 4 * rows  # consecutive channels of a lane
        base = self.sums(
            b.mul(self.wave, c(size)),
            b.mul(self.n, c(s.channels)),
            b.mul(self.q, c(chans)),
        )
        b.sync(fence="workgroup")
        for h in range(COL_GROUPS):
            accs = totals[h * rows : (h + 1) * rows]
            vals = [b.vec_extract(accs[g], r) for r in range(4) for g in range(rows)]
            for i in range(0, chans, vec):
                part = b.vec_pack(vals[i : i + vec], F32)
                b.smem_store_vN(self.lds, [b.add(base, c(i))], part, vec)
            b.sync(fence="workgroup")
            used = min(size, slab - h * size) // vec
            for j in range(-(-used // s.threads)):
                t = b.add(self.tid, c(j * s.threads))
                with b.scf_if(b.cmp_lt(t, c(used))):
                    e, tot = b.mul(t, c(vec)), None
                    for w in range(s.waves):
                        v = b.smem_load_vN(
                            self.lds, b.add(e, c(w * size)), dtype=F32, n=vec
                        )
                        tot = v if tot is None else b.vector_add(tot, v)
                    at = self.sums(b.mul(rank, c(slab)), c(h * size), e)
                    b.global_store_vN(self.ptr["S"], at, tot, vec, align=16)
            b.sync(fence="workgroup")


def build_few_channels(spec: FewChannelsSpec, *, arch: str = "gfx942") -> KernelDef:
    ok, why = is_valid_few_channels_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid few-channels conv spec: {why}")
    b = IRBuilder(spec.kernel_name())
    getattr(_Emitter(b, spec), spec.direction)()
    b.ret()
    return b.kernel


def build_few_channels_fold(
    spec: FewChannelsSpec, *, arch: str = "gfx942"
) -> KernelDef:
    """dW = the sum of ``wgs`` slabs, in a fixed order. Arguments: S, W, wgs; one
    workgroup per ``fold_elements()`` elements of dW."""
    ok, why = is_valid_few_channels_spec(spec, arch)
    if not ok or spec.direction != "wgrad":
        raise ValueError(f"invalid few-channels fold spec: {why}")
    b = IRBuilder(spec.kernel_name() + "_fold")
    b.kernel.attrs["max_workgroup_size"] = WAVE
    c = b.const_i32
    src = b.param("S", PtrType(F32, "global"), noalias=True, readonly=True, align=16)
    dst = b.param("W", PtrType(BF16, "global"), noalias=True, writeonly=True, align=16)
    wgs = b.param("wgs", I32)
    slab, vec, par = COLS * spec.channels, 4, FOLD_PARTS
    each = WAVE // par
    # Lane: slab share p, element group e.
    tid = b.thread_id_x()
    p, e = b.div(tid, c(each)), b.mod(tid, c(each))
    at = b.mul(b.add(b.mul(b.block_id_x(), c(each)), e), c(vec))
    ok = b.cmp_lt(at, c(slab))
    zero = b.zero_vec_f32(vec)
    safe = b.select(ok, at, c(0))
    loop = b.scf_for_iter(c(0), wgs, c(4 * par), [("sum", zero)], iv_name="r")
    with loop as (r, (acc,)):
        parts = []
        for i in range(4):
            w = b.add(b.add(r, p), c(i * par))
            here = b.cmp_lt(w, wgs)
            row = b.mul(b.select(here, w, c(0)), c(slab))
            parts.append((here, b.global_load_vN(src, b.add(row, safe), F32, vec)))
        for here, v in parts:
            acc = b.vector_add(acc, b.select(here, v, zero))
        b.scf_yield(acc)
    lds = b.smem_alloc(F32, [WAVE * vec], name_hint="parts")
    b.smem_store_vN(lds, [b.mul(tid, c(vec))], loop.results[0], vec)
    b.sync(fence="workgroup")
    with b.scf_if(b.land(ok, b.cmp_eq(p, c(0)))):
        tot = None
        for i in range(par):
            v = b.smem_load_vN(
                lds, b.mul(b.add(e, c(each * i)), c(vec)), dtype=F32, n=vec
            )
            tot = v if tot is None else b.vector_add(tot, v)
        b.global_store_vN(dst, at, b.vec_trunc_f32_to_bf16(tot), vec, align=8)
    b.ret()
    return b.kernel


def fold_elements() -> int:
    """The elements of dW a fold workgroup stores."""
    return WAVE // FOLD_PARTS * 4
