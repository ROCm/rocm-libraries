# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``pipeline="pp8n"``: the narrow-tile 8-wave ping-pong body (128 x 128 or 256 x 128 output tiles).

Not the 256 x 256 schedule with quadrants dropped (``half_n`` / ``half_m`` on ``pp8``): a schedule of its own.

- **One compute phase per quadrant and K tile.** Both M slices of a quadrant run inside one barrier pair (8 MFMAs per
  wave per phase), so a 128 x 128 tile has one phase per K tile and a 256 x 128 tile two.
- **Only the DMAs the tile needs.** There are no out-of-range B-right / A-bottom DMAs and no descriptors for them.
- **An LDS ring of ``nstages`` K tiles** (128 x 128 tiles: 2-4 stages in the eight 16.5 KiB slots; 256 x 128: 2).
  The DMAs of K tile T + nstages are issued right after the phase of tile T. The slots that phase read are free by
  then: every wave of the other group finished its reads before the barrier that closed the phase.
- **Generated, then checked.** The schedule is an event program. Its vmcnt waits are derived from the program:
  before the barrier that precedes a read by two barrier phases, so the lagging group is covered too. The whole
  program (prologue, loop trips, drain), for both groups, then goes through the generic LDS hazard verifier
  (``_PP8.verify_program``) before any IR is emitted.

Work-group, M-slice and wave layout are the pp8 ones: each wave owns a 64 x 32 piece of each 128 x 128 quadrant, and
group g (waves 4g..4g+3) runs one barrier phase behind group 0. The retire, epilogue and split-K fix-up are the
pp8 code. Python engine only.

Runtime tuning arguments (``rtp=1``, see :mod:`.gemm`): G (persistent grid stride), GM (group_m) and KR (K rotation
mode of a krot != 0 build, chosen per tile in ``_tile_vals``); R1 is ignored.

Schedule knobs (default off; each one is a change of the event program, so the waits are derived and the result is
verified like the default schedule):

- ``ndist``: prefetch distance ``nstages - 1`` with the DMAs left in the memory interval after the phase (needs
  ``nstages >= 3``). The DMAs of tile T + d - 1 go to the slot tile T - 1 used, read before phase T - 1 began, so
  every slot is free one phase before it is refilled. A 4-slot ring at distance 3.
- ``nbarl``: a phase begins with its barrier, then ``lgkmcnt(0)``. The memory interval's LDS reads may complete under
  the barrier wait; the wait after the barrier still comes before every use. A read is then complete only at the
  phase's end barrier, so the slot a DMA overwrites must have been read a phase earlier (``ndist`` / ``nspread``, or
  every DMA in the prologue).
- ``nwend``: each vmcnt wait moves into the previous phase, after its MFMAs and before its end barrier (one barrier
  earlier) when the DMAs it waits for are issued by then. The wait overlaps the MFMA tail instead of the memory
  interval.
- ``nsb0``: tile 0's B scales (SMEM) are issued right after tile 0's DMAs in the prologue, so their cold latency
  overlaps the DMAs instead of the prologue's last ``lgkmcnt(0)``.
- ``sa_pack`` (the pp8 field) applies too: 2 reads both M slices' A scales with one ``ds_read_b128``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from rocke.core.ir import F32

from rocke.core.ir import I32, I64

from .gemm import _PP8, TILE_K, lds_bytes

#: VMEM instructions per DMA op (per thread)
_NINST = {"at": 2, "ab": 2, "bl": 2, "sa": 1}


def pp8n_geometry(spec) -> Dict[str, object]:
    """Quadrants, per-tick event template and LDS buffer map of a pp8n spec."""
    q = bool(spec.half_m)  # 128 x 128 (half_m + half_n); else 256 x 128 (half_n)
    d = spec.nstages
    pd = d - 1 if spec.ndist else d  # tick DMA distance (ndist: one tile closer, same interval)
    if q:
        phases = ["tl"]
        bufs = {"A_t": ["a_t0", "a_t1", "a_b0", "a_b1"][:d], "B": ["b_l0", "b_l1", "b_r0", "b_r1"][:d]}
        # tick u (tile T): phase tl(T); DMAs of T + d into the freed slots; reads of T + 1 for the next phase
        tick = [("phase", "tl"), ("dma", "at", pd), ("dma", "bl", pd), ("dma", "sa", pd),
                ("rdB", 1), ("rdA", "t", 0, 1), ("rdA", "t", 1, 1), ("sb", 1)]
    else:
        phases = ["tl", "bl"]
        # 3 stages: the B-right slots hold the third A stage, a ninth slot the third B stage
        bufs = {"A_t": ["a_t0", "a_t1", "b_r0"][:d], "A_b": ["a_b0", "a_b1", "b_r1"][:d], "B": ["b_l0", "b_l1", "x_b2"][:d]}
        tick = [("phase", "tl"), ("dma", "at", pd), ("dma", "bl", pd), ("rdA", "b", 0, 0), ("rdA", "b", 1, 0),
                ("phase", "bl"), ("dma", "ab", pd), ("dma", "sa", pd),
                ("rdB", 1), ("rdA", "t", 0, 1), ("rdA", "t", 1, 1), ("sb", 1)]
    if spec.nord:  # reads first in every memory interval: their LDS latency overlaps the DMA issue
        out, i = [], 0
        while i < len(tick):
            if tick[i][0] == "phase":
                out.append(tick[i])
                i += 1
                continue
            j = i
            while j < len(tick) and tick[j][0] != "phase":
                j += 1
            seg = tick[i:j]
            out += [e for e in seg if e[0] != "dma"] + [e for e in seg if e[0] == "dma"]
            i = j
        tick = out
    first = [("rdB", 0), ("rdA", "t", 0, 0), ("rdA", "t", 1, 0)] + ([] if spec.nsb0 else [("sb", 0)])
    if spec.mrows == 64:  # rows 64..127 of the 128-row tile are dead (M <= 64): no M slice 1 reads or MFMAs
        tick = [e for e in tick if not (e[0] == "rdA" and e[2] == 1)]
        first = [e for e in first if not (e[0] == "rdA" and e[2] == 1)]
    if spec.nspread:  # each phase's following DMAs move inside it, between its M-slice MFMA groups, one tile closer
        out = []
        for i, e in enumerate(tick):
            if e[0] == "phase":
                j = i + 1
                dm = []
                while j < len(tick) and tick[j][0] != "phase":
                    if tick[j][0] == "dma":
                        dm.append((tick[j][0], tick[j][1], tick[j][2] - 1))
                    j += 1
                out.append(("phase", e[1], tuple(dm)))
            elif e[0] != "dma":
                out.append(e)
        tick = out
    dma_order = [x[1] for e in tick for x in ([e] if e[0] == "dma" else list(e[2]) if e[0] == "phase" and len(e) > 2
                                              else [])]
    return {"q": q, "d": d, "phases": phases, "bufs": bufs, "tick": tick, "first": first, "dma_order": dma_order}


def _slot(geo, op: str, tile: int) -> str:
    """The LDS buffer of op's data for (absolute) K tile ``tile``."""
    s = tile % geo["d"]
    if op == "at":
        return geo["bufs"]["A_t"][s]
    if op == "ab":
        return geo["bufs"]["A_b"][s]
    if op == "bl":
        return geo["bufs"]["B"][s]
    return f"sa{s}"


def pp8n_program(spec, ntiles: int) -> List[tuple]:
    """The exact canonical (group 0) linear program of a split's ``ntiles`` K tiles: the prologue, then one tick per
    K tile. Nothing is issued or read past the last K tile. Events: ("dma", op, tile) / ("rd", what, tile, sl) /
    ("sb", tile) / ("lgkm",) / ("bar", kind) / ("mfma", q, tile) / ("tick", T) markers."""
    geo = pp8n_geometry(spec)
    d = geo["d"]
    prog: List[tuple] = []
    dist = d - 1 if spec.nspread or spec.ndist else d  # prefetch distance: tile T + dist is issued in tick T
    for t in range(min(dist, ntiles)):  # prologue: K tiles 0 .. dist-1 in the steady-state op order
        for op in geo["dma_order"]:
            prog.append(("dma", op, t))
        if t == 0 and spec.nsb0:  # tile 0's B scales right behind tile 0's DMAs
            prog.append(("sb", 0))
    prog.append(("bar", "pro"))
    for e in geo["first"]:
        prog.append(_rd_event(e, 0))
    begin = [("bar", "begin"), ("lgkm",)] if spec.nbarl else [("lgkm",), ("bar", "begin")]
    for T in range(ntiles):
        prog.append(("tick", T))
        for e in geo["tick"]:
            if e[0] == "phase":
                nsl = 1 if spec.mrows == 64 else 2
                prog += begin + [("mfma", e[1], T, 0)]
                for x in (e[2] if len(e) > 2 else ()):
                    if T + x[2] < ntiles:
                        prog.append(("dma", x[1], T + x[2]))
                if nsl == 2:
                    prog.append(("mfma", e[1], T, 1))
                prog.append(("bar", "end"))
            elif e[0] == "dma":
                if T + e[2] < ntiles:
                    prog.append(("dma", e[1], T + e[2]))
            else:
                ev = _rd_event(e, T)
                if (ev[2] if ev[0] == "rd" else ev[1]) < ntiles:
                    prog.append(ev)
    prog.append(("tick", ntiles))
    return prog


def _shift(ev: tuple, dt: int) -> tuple:
    if ev[0] in ("dma", "rd", "mfma"):
        return ev[:2] + (ev[2] + dt,) + ev[3:]
    if ev[0] in ("sb", "tick"):
        return (ev[0], ev[1] + dt)
    return ev


def pp8n_layout(spec, ntiles: int):
    """(prologue, loop body of one trip (tiles 0 .. d-1), loop trips, static rest): the leading trips of d ticks
    whose events (waits included) are the same up to the tile shift run as a loop; the rest is emitted as is."""
    d = spec.nstages
    prog = pp8n_waited(spec, ntiles)
    marks = {e[1]: i for i, e in enumerate(prog) if e[0] == "tick"}
    pro = prog[:marks[0]]
    trips = ntiles // d

    def trip(k):
        return [_shift(e, -k * d) for e in prog[marks[k * d]:marks[(k + 1) * d]]]

    body = trip(0) if trips else []
    m = 0
    while m < trips and trip(m) == body:
        m += 1
    rest = prog[marks[m * d]:marks[ntiles]]
    return pro, body, m, rest


def pp8n_rt_layout(spec, res=None):
    """rt (runtime K): (prologue, loop body of one trip, rest tiles R, rest). The runtime program of n tiles
    (n = R (mod d), n >= R) is prologue + (n - R) / d loop trips + the rest, with the rest's tiles shifted by
    n - R - (canonical rest start). The canonical program is the shortest whose leading trips include one loop trip
    (with ``res``: the shortest of tile count = res (mod d)); the decomposition is checked event for event (waits
    included) against the exact programs of R + j d tiles."""
    d = spec.nstages
    first = 2 * d if res is None else 2 * d + (res - 2 * d) % d
    for nc in range(first, 16 * d + 1, d):
        pro, body, m, rest = pp8n_layout(spec, nc)
        if m >= 1:
            break
    else:
        raise ValueError("pp8n rt: no steady loop trip")
    R = nc - m * d
    for j in range(4):
        n = R + j * d
        exact = pp8n_waited(spec, n)
        built = list(pro) + [_shift(e, t * d) for t in range(j) for e in body] + [_shift(e, j * d - m * d) for e in rest]
        if [e for e in exact if e[0] != "tick"] != [e for e in built if e[0] != "tick"]:
            raise ValueError(f"pp8n rt: the runtime decomposition differs from the exact program at {n} tiles")
    return pro, body, R, m * d, rest


def pp8n_rt_layouts(spec):
    """rt_res: {r: pp8n_rt_layout(spec, r)} for every residue r of the tile count mod d; the prologue and the loop
    body are the same for every residue (one prologue, d loop + rest tails)."""
    lay = {r: pp8n_rt_layout(spec, r) for r in range(spec.nstages)}
    p0, b0 = lay[0][0], lay[0][1]
    for r, (pro, body, R, _, _) in lay.items():
        if pro != p0 or body != b0 or R % spec.nstages != r:
            raise ValueError(f"pp8n rt_res: residue {r} has another prologue / loop body")
    return lay


def _rd_event(e, T):
    if e[0] == "rdB":
        return ("rd", "B", T + e[1], 0)
    if e[0] == "rdA":
        return ("rd", "A" + e[1], T + e[3], e[2])
    return ("sb", T + e[1])


def _deps(what: str) -> List[str]:
    return {"B": ["bl"], "At": ["at", "sa"], "Ab": ["ab", "sa"]}[what]


def insert_waits(prog: List[tuple], ninst=None, deps=None, wend: bool = False, wend_ref=None) -> List[tuple]:
    """vmcnt waits for every LDS read: each wave's DMAs of the read's (op, tile) complete before the barrier two
    barriers before the read (the lagging group passes the reader's last barrier as its own previous one). A read
    behind the first barrier waits before that barrier. Waits at one position merge (min count). ``wend``: the wait
    goes one barrier earlier, before the previous phase's end barrier (after its MFMAs; the prologue barrier for the
    first tick), for every read of a class (read, slice, op, tile relative to its tick) whose DMA is issued by then in
    every tick of ``wend_ref`` (a long program of the same schedule; default ``prog``), so every program length and
    every loop trip makes the same choice."""
    ninst = _NINST if ninst is None else ninst
    deps = _deps if deps is None else deps

    def scan(p):
        """(bar positions, reads as (position, read, target barrier index, tick))"""
        bars = [i for i, e in enumerate(p) if e[0] == "bar"]
        rds, tick = [], None
        for i, e in enumerate(p):
            if e[0] == "tick":
                tick = e[1]
            if e[0] != "rd":
                continue
            before = [j for j, bp in enumerate(bars) if bp < i]
            if not before:
                raise ValueError(f"pp8n: read {e} before any barrier")
            rds.append((i, e, max(before[-1] - 1, 0), tick))
        return bars, rds

    def issued_in(p, op, tile, pos):
        return [j for j, x in enumerate(p[:pos]) if x[0] == "dma" and x[1] == op and x[2] == tile]

    def key(e, op, tk):
        return e[1], e[3], op, None if tk is None else e[2] - tk

    bar_pos, reads = scan(prog)
    need: Dict[int, int] = {}
    movable: Dict[tuple, bool] = {}
    if wend:
        ref = prog if wend_ref is None else wend_ref
        rbars, rreads = scan(ref)
        for i, e, tgt, tk in rreads:
            for op in deps(e[1]):
                ok = (tk is not None and tgt >= 1 and ref[rbars[tgt - 1]][1] in ("end", "pro")
                      and bool(issued_in(ref, op, e[2], rbars[tgt - 1])))
                movable[key(e, op, tk)] = movable.get(key(e, op, tk), True) and ok

    def issued(op, tile, pos):
        return issued_in(prog, op, tile, pos)

    for i, e, tgt, tk in reads:
        wpos0 = bar_pos[tgt]
        if wpos0 > 0 and prog[wpos0 - 1][0] == "lgkm":
            wpos0 -= 1
        for op in deps(e[1]):
            wpos = wpos0
            if (movable.get(key(e, op, tk)) and prog[bar_pos[tgt - 1]][1] in ("end", "pro")
                    and issued(op, e[2], bar_pos[tgt - 1])):
                wpos = bar_pos[tgt - 1]
            dpos = issued(op, e[2], wpos)
            if not dpos:
                raise ValueError(f"pp8n: the DMA of {op} tile {e[2]} is not issued before the wait for {e}")
            n = sum(ninst[x[1]] for x in prog[dpos[-1] + 1:wpos] if x[0] == "dma")
            need[wpos] = min(need.get(wpos, 1 << 30), n)
    out = []
    for i, e in enumerate(prog):
        if i in need:
            out.append(("wait", need[i]))
        out.append(e)
    return out


def pp8n_waited(spec, ntiles: int) -> List[tuple]:
    """The program of ``ntiles`` K tiles with its derived vmcnt waits (nwend: the moved read classes are those of a
    program with several loop trips, the same for every length)."""
    if not spec.nwend:
        return insert_waits(pp8n_program(spec, ntiles))
    ref = pp8n_program(spec, max(ntiles, 6 * spec.nstages))
    return insert_waits(pp8n_program(spec, ntiles), wend=True, wend_ref=ref)


def verify_pp8n(spec, ntiles: int, prog=None) -> None:
    """Both groups' programs through the generic LDS hazard verifier (group 1 one barrier behind: an extra barrier
    before its first one; group 0 an extra barrier after the drain). ``prog``: a waited program to check instead of
    the spec's own (the must-fail mutant checks)."""
    geo = pp8n_geometry(spec)
    prog = pp8n_waited(spec, ntiles) if prog is None else prog
    progs = {}
    for g in (0, 1):
        p = []
        first_bar = True
        for e in prog:
            k = e[0]
            if k == "dma":
                p.append(("dma", _slot(geo, e[1], e[2]), e[2], _NINST[e[1]]))
            elif k == "rd":
                for op in _deps(e[1]):
                    p.append(("rd", _slot(geo, op, e[2]), e[2]))
            elif k == "wait":
                p.append(("wait", e[1]))
            elif k == "lgkm":
                p.append(("lgkm",))
            elif k == "bar":
                if first_bar and g == 1:
                    p.append(("bar", False))
                first_bar = False
                p.append(("bar", e[1] == "begin"))
        if g == 0:
            p.append(("bar", False))
        p += [("wait", 0), ("lgkm",), ("bar", True)]
        progs[g] = p
    _PP8.verify_program(progs)


class _PP8N(_PP8):
    """pipeline="pp8n" (see the module docstring)."""

    def __init__(self, spec):
        super().__init__(spec)
        self.geo = pp8n_geometry(spec)

    def _setup_static(self) -> None:
        super()._setup_static()
        b = self.b
        d = self.spec.nstages
        for i in range(2, d):
            self.lds_sa.append(b.smem_alloc(F32, [512], name_hint=f"sa{i}"))
        if not self.geo["q"] and d == 3:
            tile = (lds_bytes(self.spec) - 4096) // 8
            self.lds["x_b2"] = b.smem_alloc(I32, [tile // 4], name_hint="x_b2")
        if self.spec.nocc == 2:  # C staged through the ring's own slots (free after the K loop): 4 slots + scales
            self.c_slots = [self.lds[nm] for nm in ("a_t0", "a_t1", "b_l0", "b_l1")]

    # ---------------------------------------------------------------- K rotation
    def _tile_vals(self, lin) -> None:
        super()._tile_vals(lin)
        if self.spec.krot:
            b, c = self.b, self.c32
            nt = self.num_tiles
            kr = getattr(self, "_rtKR", None)
            if kr is not None:  # rtp: the KR argument picks the rotation per tile (KR 1 / 2; any other value: none)
                r1 = self.s(b.mod(self.pid_n, c(nt)))
                r2 = self.s(b.div(b.mul(b.mod(b.block_id_x(), c(8)), c(nt)), c(8)))
                r = b.select(b.cmp_eq(kr, c(1)), r1, b.select(b.cmp_eq(kr, c(2)), r2, c(0)))
            elif self.spec.krot == 1:  # by N tile: neighbouring work-groups start their K walk at different K tiles
                r = b.mod(self.pid_n, c(nt))
            else:  # by XCD: every work-group of one XCD starts at the same K tile, the 8 XCDs spread over K
                r = b.div(b.mul(b.mod(b.block_id_x(), c(8)), c(nt)), c(8))
            self._krot = self.s(r)

    def _kk(self, ki):
        """krot: the split-local K tile ki maps to (ki + rot) mod tiles (accumulation order changes, deterministic)."""
        if self.spec.krot:
            b, c = self.b, self.c32
            x = b.add(ki, self._krot)
            ki = self.s(b.select(b.cmp_ge(x, c(self.num_tiles)), b.sub(x, c(self.num_tiles)), x))
        return super()._kk(ki)

    # ---------------------------------------------------------------- emission helpers
    def _soff_g2s(self, rsrc, smem, half: int, aux: int, soff, ps_quadrant=None) -> None:
        """nsoff: the A / B DMA from the work-group's fixed tile descriptor with the K offset in SOFFSET (valid rows
        stay in range either way: every K offset stays inside its row)."""
        b = self.b
        if ps_quadrant is None:
            base = b.smem_ptr_add(b.smem_addr_of(smem), b.zext(self.a_wave_off, I64))
            for chunk in range(2):
                dst = b.smem_ptr_add(base, b.const_i64(chunk * self.dst_stride)) if chunk else base
                b.async_buffer_load_lds_addr(rsrc, dst, self.src_off[half][chunk], soff, 4, aux)
        else:
            base = b.smem_ptr_add(b.smem_addr_of(smem), b.zext(self.ps_lds_off, I64))
            for ch in range(2):
                dst = b.smem_ptr_add(base, b.const_i64(ch * 8192)) if ch else base
                b.async_buffer_load_lds_addr(rsrc, dst, self.ps_src[ps_quadrant][ch], soff, 4, aux)

    def _dma(self, op: str, tile_rel: int, kt):
        b, c = self.b, self.c32
        ki = self.s(b.add(kt, c(tile_rel))) if tile_rel else kt
        s = tile_rel % self.geo["d"]  # kt is a multiple of nstages
        if op == "sa":
            self.copy_sa(s, ki)
            return
        buf = self.lds[_slot(self.geo, op, tile_rel)]
        if self.spec.nsoff:
            if not hasattr(self, "_a_rs0"):
                self._a_rs0 = b.buffer_rsrc(self.a_tile, self.a_nbytes)
                self._b_rs0 = b.buffer_rsrc(self.b_tile, self.b_nbytes)
            kk = self._kk(ki)
            if op in ("at", "ab"):
                self._soff_g2s(self._a_rs0, buf, 0 if op == "at" else 1, self._aux_a(),
                               self.s(b.mul(kk, c(TILE_K))))
            elif self.spec.preshuffle_b:
                self._soff_g2s(self._b_rs0, buf, 0, self._aux_b(), self.s(b.mul(kk, c(TILE_K * 16))), 0)
            else:
                self._soff_g2s(self._b_rs0, buf, 0, self._aux_b(), self.s(b.mul(kk, c(TILE_K))))
            return
        if op in ("at", "ab"):
            self._raw_g2s(self._a_rsrc(ki), buf, 0 if op == "at" else 1, self._aux_a())
        elif self.spec.preshuffle_b:
            self._ps_g2s(self._b_rsrc(ki), buf, 0, self._aux_b())
        else:
            self._raw_g2s(self._b_rsrc(ki), buf, 0, self._aux_b())

    def _rd(self, what: str, tile_rel: int, sl: int):
        d = self.geo["d"]
        if what == "B":
            self.cur["B"] = self.rd_b(self.lds[_slot(self.geo, "bl", tile_rel)])
            return
        half = what[1]
        op = "at" if half == "t" else "ab"
        self.cur[("A", half, sl)] = self.rd_a(self.lds[_slot(self.geo, op, tile_rel)], sl)
        self.cur[("sa", half, sl)] = self.rd_sa(tile_rel % d, 0 if half == "t" else 1, sl)

    def _slice_mfma(self, q: str, sl: int) -> None:
        """One M slice of a phase: retire the pending partial, issue this slice's 4 MFMAs."""
        half = "t" if q in ("tl", "tr") else "b"
        sb = self.cur["sb"]
        tgt, tsl = self._pend_target
        self.do_gemm(self.C[tgt], self.cur["B"], self.cur[("A", half, sl)], self.fifo1[0], self.fifo1[1], tsl)
        self.fifo1 = (self.cur[("sa", half, sl)], sb[0])
        self._pend_target = (q, sl)

    def _sk_accs(self):
        """mrows=64: the partials carry M slice 0 only (ci = n0 * 4 + slice * 2 + m0); slice 1 is never computed."""
        accs = super()._sk_accs()
        if self.spec.mrows == 64:
            accs = [(q, i) for q, i in accs if not (i >> 1) & 1]
        return accs

    # carried state: C, P, fifo1, and the next phase's operands (B, A top s0/s1, A-top scales, B scales)
    def _nstate(self) -> List:
        st = []
        for q, _, _ in self._quads():
            st += self.C[q]
        st += self.P + list(self.fifo1[0]) + [self.fifo1[1]]
        sls = (0,) if self.spec.mrows == 64 else (0, 1)
        st += self.cur["B"]
        for sl in sls:
            st += self.cur[("A", "t", sl)]
        for sl in sls:
            st += self.cur[("sa", "t", sl)]
        st += list(self.cur["sb"])
        return st

    def _set_nstate(self, st) -> None:
        st = list(st)
        i = 0
        for q, _, _ in self._quads():
            self.C[q] = st[i:i + 8]
            i += 8
        self.P = st[i:i + 4]
        i += 4
        self.fifo1 = (st[i:i + 2], st[i + 2])
        i += 3
        self.cur = {}
        sls = (0,) if self.spec.mrows == 64 else (0, 1)
        self.cur["B"] = st[i:i + 2]
        i += 2
        for sl in sls:
            self.cur[("A", "t", sl)] = st[i:i + 2]
            i += 2
        for sl in sls:
            self.cur[("sa", "t", sl)] = st[i:i + 2]
            i += 2
        self.cur["sb"] = st[i:i + 2]

    def _emit(self, events: List[tuple], kt, base_tile: int) -> None:
        """Emit program events; tiles are absolute in the program, ``base_tile`` is the trip's first tile (kt)."""
        b = self.b
        nowait = self.spec.mutant == "race_nowait"
        for e in events:
            k = e[0]
            if k == "dma":
                self.sched()
                self._dma(e[1], e[2] - base_tile, kt)
            elif k == "rd":
                self._rd(e[1], e[2] - base_tile, e[3])
            elif k == "sb":
                rel = e[1] - base_tile
                ki = self.s(b.add(kt, self.c32(rel))) if rel else kt
                self.cur["sb"] = self.ld_sb(ki)
            elif k == "wait":
                if not nowait:
                    b.s_waitcnt(vmcnt=e[1])
            elif k == "lgkm":
                self.sched()
                if self.spec.mutant != "no_lgkm":
                    b.s_waitcnt(lgkmcnt=0)
            elif k == "bar":
                self.sched()
                b.s_barrier_bare()
                self.sched()
            elif k == "mfma":
                self._slice_mfma(e[1], e[3])

    # ---------------------------------------------------------------- build
    def build(self):
        b, spec = self.b, self.spec
        k = b.kernel
        k.attrs["max_workgroup_size"] = 512
        k.attrs["waves_per_eu"] = 2 * self.spec.nocc  # nocc=2: two work-groups per CU (128 VGPRs, <= 80 KiB LDS)
        if spec.dlevers:
            k.attrs["dlevers"] = spec.dlevers
        from rocke.core.ir import BF16, I8, I32, PtrType
        self.pa = b.param("a", PtrType(I8, "global"))
        self.pb = b.param("b", PtrType(I8, "global"))
        self.pc = b.param("c", PtrType(I8 if spec.epi_op == "fp8q" else self.out_t, "global"))
        self.psa = b.param("sa", PtrType(F32, "global"))
        self.psb = b.param("sb", PtrType(F32, "global"))
        self.M = b.param("M", I32)
        if spec.rt:  # runtime shape: N, K kernel arguments; K tiles per split = (K / 128) / splitk
            self.N = b.param("N", I32)
            self.K = b.param("K", I32)
            self.KB = self.s(b.lshr(self.K, self.c32(7)))
            S = spec.splitk
            self.num_tiles = (self.KB if S == 1 else
                              self.s(b.lshr(self.KB, self.c32(S.bit_length() - 1))) if S & (S - 1) == 0 else
                              self.s(b.div(self.KB, self.c32(S))))
            if spec.rtp:  # G, GM, R1 (ignored), KR: see _PP8._rtp_params
                self._rtp_params()
                if not isinstance(self._gm(), int):  # the group order's multipliers, at the top level
                    self._hoisting = True
                    self._rtp_group_hoist()
                    self._hoisting = False
        if spec.splitk > 1:
            self.p_ws = b.param("ws", PtrType(F32, "global"))
            self.p_cnt = b.param("cnt", PtrType(I32, "global"))
        if spec.epi_op == "bias":
            self.p_bias = b.param("bias", PtrType(BF16, "global"))
        elif spec.epi_op == "res":
            self.p_res = b.param("res", PtrType(BF16, "global"))
        elif spec.epi_op == "fp8q":
            self.p_cs = b.param("cs", PtrType(F32, "global"))
        if spec.rt:
            for _, _, R, _, _ in (pp8n_rt_layouts(spec).values() if getattr(spec, "rt_res", 0)
                                  else [pp8n_rt_layout(spec)]):
                for j in range(3):
                    verify_pp8n(spec, R + j * spec.nstages)
        else:
            verify_pp8n(spec, self.num_tiles)
        self._setup()
        if spec.persist:
            self._npersist()
            b.ret()
            return k
        self._nbody(self._ntail)
        b.ret()
        return k

    def _ntail(self) -> None:
        """Everything after the drain of a non-persistent tile: split-K fix-up / epilogue."""
        b, spec = self.b, self.spec
        if spec.splitk > 1:
            last = self._splitk_fixup()
            with b.scf_if(last):
                self._splitk_reduce()
                self._epilogue()
        else:
            self._epilogue()
        self._warm_consume()

    def _nbody(self, tail) -> None:
        """Prologue, K loop, rest, drain, then ``tail`` (the epilogue). rt_res: after the prologue one branch per
        residue of the K-tile count mod d, each with its loop, rest, drain and tail."""
        b, c, spec = self.b, self.c32, self.spec
        d = self.geo["d"]
        res = bool(spec.rt and getattr(spec, "rt_res", 0))
        if res:
            lays = pp8n_rt_layouts(spec)
            pro, body = lays[0][0], lays[0][1]
        elif spec.rt:
            pro, body, R, rest0, rest = pp8n_rt_layout(spec)
            ub = self.s(b.sub(self.num_tiles, c(R)))  # loop trips cover tiles 0 .. n - R - 1
        else:
            pro, body, trips, rest = pp8n_layout(spec, self.num_tiles)
            ub, rest0 = None, trips * d
        zero = b.zero_vec_f32(4)
        self.C = {q: [zero] * 8 for q in ("tl", "tr", "bl", "br")}
        self.P = [zero] * 4
        self.fifo1 = ([b.const_f32(0.0)] * 2, b.const_f32(0.0))
        self.cur = {}
        last_q = self.geo["phases"][-1]
        # the pending partial at every trip start is the last phase's last M slice (the loop body is emitted once)
        self._pend_target = (last_q, 0 if spec.mrows == 64 else 1)
        # prologue: group 1 runs one barrier behind (an extra barrier before its first)
        bar0 = next(i for i, e in enumerate(pro) if e[0] == "bar")
        self._emit(pro[:bar0], c(0), 0)
        with b.scf_if(b.cmp_ge(self.wave, c(4))):
            b.s_barrier_bare()
        self._emit(pro[bar0:], c(0), 0)
        if spec.race_wait and spec.mutant != "race_nowait":
            b.s_waitcnt(lgkmcnt=0)
        if res:
            self._nres(lays, tail)
            return
        self._nloop_rest(body, rest, rest0, ub, None if spec.rt else trips)
        self._ndrain()
        tail()

    def _nres(self, lays, tail) -> None:
        """rt_res: nested uniform branches on n mod d (n = K tiles per split); each runs its residue's loop + rest."""
        b, c, d = self.b, self.c32, self.geo["d"]
        st0, pend0 = self._nstate(), self._pend_target
        n = self.num_tiles
        rmod = self.s(b.land(n, c(d - 1)) if d & (d - 1) == 0 else b.mod(n, c(d)))

        def emit(r):
            _, body, R, rest0, rest = lays[r]
            self._set_nstate(st0)
            self._pend_target = pend0
            ub = self.s(b.sub(n, c(R)))
            self._nloop_rest(body, rest, rest0, ub, None)
            self._ndrain()
            tail()

        def chain(rs):
            if len(rs) == 1:
                emit(rs[0])
                return
            br = b.scf_if_else(b.cmp_eq(rmod, c(rs[0])))
            with br as (then_ctx, else_ctx):
                with then_ctx:
                    emit(rs[0])
                with else_ctx:
                    chain(rs[1:])

        chain(list(range(d)))

    def _nloop_rest(self, body, rest, rest0, ub, trips) -> None:
        b, c, spec, d = self.b, self.c32, self.spec, self.geo["d"]
        if trips is None or trips:
            init = self._nstate()
            names = [f"st{i}" for i in range(len(init))]
            loop = b.scf_for_iter(c(0), ub if trips is None else c(trips * d), c(d), list(zip(names, init)),
                                  iv_name="kt", elide_trailing_barrier=False)
            pend0 = self._pend_target
            with loop as (kt, carried):
                self._set_nstate(carried)
                self._emit([e for e in body if e[0] != "tick"], kt, 0)
                if self._pend_target != pend0:  # the retire target is static: every trip must end where it began
                    raise ValueError(f"pp8n: trip ends with pending {self._pend_target}, began with {pend0}")
                b.scf_yield(*self._nstate())
            self._set_nstate(loop.results)
        self._emit([e for e in rest if e[0] != "tick"], ub if trips is None else c(trips * d), rest0)

    def _npersist(self) -> None:
        """persist=G: grid min(tiles, G); work-group w walks tiles w, w + G, ... Each tile is the whole pp8n body
        (prologue, K loop, drain, LDS-staged epilogue). The next tile's prologue DMAs are issued right after this
        tile's C stores, so the stores' acknowledgement latency overlaps the next tile's first loads instead of
        holding the CU at s_endpgm. Between tiles every wave finishes its staging reads (lgkmcnt(0)) and passes a
        barrier before the next tile's DMAs overwrite the ring slots the staging used."""
        b = self.b
        self.ntiles_all = self.ntiles  # the tile count, defined at the top level by _setup's _tile_vals
        with b.scf_for(b.block_id_x(), self.ntiles_all, self._gstride(), iv_name="pt") as t:
            self._tile_vals(t)
            self._nbody(self._ptail)

    def _ptail(self) -> None:
        """Everything after the drain of a persistent tile: the epilogue, then the staging reads finish and a barrier
        before the next tile's DMAs reuse the ring slots."""
        self._epilogue()
        self.b.s_waitcnt(lgkmcnt=0)
        self.b.sync()

    def _ndrain(self) -> None:
        b, c = self.b, self.c32
        q, sl = self._pend_target
        last = self.C[q]
        if self.spec.mutant != "k_skip_last":
            for m0 in range(2):
                for n0 in range(2):
                    ci = n0 * 4 + sl * 2 + m0
                    sc = b.fmul(self.fifo1[0][m0], self.fifo1[1])
                    part, acc = self.P[n0 * 2 + m0], last[ci]
                    last[ci] = b.vec_pack([b.fma(b.vec_extract(part, e), sc, b.vec_extract(acc, e))
                                          for e in range(4)], F32)
        with b.scf_if(b.cmp_lt(self.wave, c(4))):
            b.s_barrier_bare()


def validate_pp8n(spec) -> Tuple[bool, str]:
    from .gemm import _props
    if not _props(spec)["half_n"]:
        return False, "pp8n: 128-column tiles (half_n=1)"
    if spec.scale_mode != "fp32" or spec.merge != "none" or spec.tail != "none" or spec.epi != "lds":
        return False, "pp8n: fp32 scales, no merge / tail, LDS epilogue"
    if spec.persist and (spec.splitk != 1 or spec.persist_mode != "tile" or spec.nocc != 1):
        return False, "pp8n persist: no split-K, persist_mode tile (the canonical value), one work-group per CU"
    if spec.mfma_order != "rows" or spec.setprio or spec.retire_form not in ("elems", "vector"):
        return False, "pp8n: rows MFMA order, no setprio"
    if spec.sa_pack not in (0, 1, 2):
        return False, "pp8n: sa_pack 0 | 1 | 2"
    if any(getattr(spec, f) not in (0, 1) for f in ("ndist", "nbarl", "nwend", "nsb0")):
        return False, "pp8n: ndist / nbarl / nwend / nsb0 are 0 | 1"
    if spec.ndist and (spec.nstages < 3 or spec.nspread):
        return False, "pp8n: ndist needs nstages >= 3 and no nspread (nspread already runs at distance nstages - 1)"
    if spec.nbarl and not (spec.ndist or spec.nspread) and (spec.rt or spec.k // TILE_K // spec.splitk > spec.nstages):
        return False, ("pp8n: nbarl needs the slot a DMA refills read a phase earlier: ndist / nspread, or a "
                       "compile-time K whose tiles all load in the prologue")
    if spec.nstages not in (2, 3, 4) or (not spec.half_m and spec.nstages == 4):
        return False, "pp8n: nstages 2-4 (128 x 128), 2-3 (256 x 128)"
    if (spec.k // TILE_K) % spec.splitk:
        return False, "pp8n: the K tiles split evenly"
    if spec.mutant not in ("none", "drop_retire", "scale_b_swap", "k_skip_last", "c_col_swap", "race_nowait",
                           "sk_order", "sk_noreset", "no_lgkm", "no_store"):
        return False, f"pp8n: mutant {spec.mutant!r}"
    if spec.warm:
        return False, "pp8n: no warm"
    if spec.nspread and spec.nstages < 3:
        return False, "pp8n: nspread needs nstages >= 3 (the in-phase DMAs run one tile closer)"
    if spec.nocc == 2 and (not spec.half_m or spec.nstages != 2 or spec.lds_kib_align):
        return False, "pp8n: nocc=2 needs 128 x 128 tiles, nstages 2 and no KiB LDS alignment (two work-groups in 160 KiB)"
    if spec.mrows and not spec.half_m:
        return False, "pp8n: mrows needs 128-row tiles (M <= mrows at launch)"
    if spec.nwend:  # one config per kernel: a schedule whose DMAs land too late to move any wait is the nwend=0 kernel
        from dataclasses import replace
        n = 6 * spec.nstages
        try:
            if pp8n_waited(spec, n) == pp8n_waited(replace(spec, nwend=0), n):
                return False, "pp8n: nwend moves no wait in this schedule (the DMAs issue after the earlier end barrier)"
        except ValueError as ex:
            return False, str(ex)
    return True, ""
