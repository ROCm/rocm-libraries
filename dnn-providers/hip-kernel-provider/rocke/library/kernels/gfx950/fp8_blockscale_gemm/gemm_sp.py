# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 FP8 block-scale GEMM, pipeline "sp": all eight waves compute in lockstep with ONE barrier per 128-K tile.

Same tile (256 x 256, eight waves, 64 x 32 wave pieces per quadrant), LDS layouts, DMA, MFMA atom, retire arithmetic
and epilogue as the pp8 body of :mod:`.gemm` (it subclasses it), but no ping-pong: every wave runs the eight compute
groups of a K tile back to back, (tl,0) (tr,0) (bl,0) (br,0) (tl,1) (tr,1) (bl,1) (br,1), with its own LDS fragment
reads issued one group ahead (software pipelined inside the wave), so the matrix core of a SIMD is fed by both of its
waves at once instead of one per barrier phase.

One barrier per tick, after group ``bar_after`` (default 5): by then every read of tile ki is issued and waited
(lgkmcnt(0)), so after the barrier its LDS slots take the DMAs of tile ki + 2, and tile ki + 1 (DMA'd one tick
earlier, waited vmcnt(0) before the barrier) is readable: its first fragments (A top slice 0, then B left, B right)
are read during groups 6 and 7. The build-time hazard verifier of :mod:`.gemm` checks the whole program.

Kernel arguments and grid are those of the pp8 kernel (:func:`.gemm.kernarg_layout`, :func:`.gemm.grid_of` on
``spec.base()``). Full 256 x 256 tiles, no split-K / persist.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from typing import Dict, List, Tuple

from rocke.core.ir import KernelDef

from .gemm import Fp8BsSpec, _PP8, validate_spec

SP_KNOBS = {
    "bar_after": (4, 5),  # the per-tick barrier sits after this compute group (4 needs ahead=2)
    "ahead": (1, 2),  # LDS fragment reads issued this many groups before their compute group
    "b_late": (0, 1),  # 1: read the next tile's B left / right after groups 6 / 7 (no extra registers); 0: both
    #   right after the barrier (two more fragment registers)
}


@dataclass(frozen=True)
class SpSpec:
    """An sp-pipeline kernel: ``fp8`` holds the :class:`Fp8BsSpec` fields it shares (n, k, layouts, retire form, ...)."""

    fp8: Tuple[Tuple[str, object], ...]
    bar_after: int = 5
    ahead: int = 1
    b_late: int = 1
    mutant: str = "none"  # "no_bar": the per-tick barrier dropped (must-fail race control, built unverified)

    @staticmethod
    def make(bar_after: int = 5, ahead: int = 1, b_late: int = 1, mutant: str = "none", **fp8) -> "SpSpec":
        return SpSpec(tuple(sorted(fp8.items())), bar_after, ahead, b_late, mutant)

    def base(self) -> Fp8BsSpec:
        d = dict(self.fp8)
        d["past_k_zero"] = 1  # the DMAs of tiles past K are zero-size
        return Fp8BsSpec(**d)


def validate_sp(spec: SpSpec) -> Tuple[bool, str]:
    base = spec.base()
    ok, why = validate_spec(base)
    if not ok:
        return ok, why
    if base.splitk != 1 or base.persist or base.half_m or base.merge != "none" or base.scale_mode != "fp32" \
            or base.tail != "none" or base.epi != "lds":
        return False, "sp: full tiles, fp32 scales, no split-K / persist / merge / tail, LDS epilogue"
    if base.n <= 128:
        return False, "sp: N > 128 (no half-N body)"
    for f, vals in SP_KNOBS.items():
        if getattr(spec, f) not in vals:
            return False, f"{f}={getattr(spec, f)!r} not in {vals}"
    if spec.bar_after == 4 and spec.ahead < 2:
        return False, "bar_after=4 needs ahead=2 (A bottom slice 1 read before group 4)"
    return True, ""


def sp_kernel_name(spec: SpSpec) -> str:
    d = {"fp8": list(spec.fp8), **{f.name: getattr(spec, f.name) for f in fields(spec) if f.name != "fp8"}}
    h = hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]
    base = spec.base()
    return f"rocke_fp8bs_sp_n{base.n}_k{base.k}_{'ps' if base.preshuffle_b else 'pl'}_{h}"


def build_sp_gemm(spec: SpSpec) -> KernelDef:
    ok, why = validate_sp(spec)
    if not ok:
        raise ValueError(f"invalid SpSpec: {why}")
    return _SP(spec).build()


# the eight compute groups of a tick: (quadrant, slice)
GROUPS = [("tl", 0), ("tr", 0), ("bl", 0), ("br", 0), ("tl", 1), ("tr", 1), ("bl", 1), ("br", 1)]


class _SP(_PP8):
    def __init__(self, spec: SpSpec):
        super().__init__(spec.base())
        from rocke.core.ir import IRBuilder
        self.sp = spec
        self.b = IRBuilder(sp_kernel_name(spec))

    # ------------------------------------------------------------------ schedule (events)
    def tick_events(self) -> List[tuple]:
        """One tick (K tile ki, slot u = ki % 2) in program order. Events: ("rdA", half, sl) / ("rdB", side) of
        tile ki; ("rdAn",) / ("rdBn", side) of tile ki + 1 (slot 1 - u); ("g", i) compute group i; ("bar",) =
        lgkmcnt(0) + vmcnt(0) + s_barrier; ("dma",) the five DMAs of tile ki + 2 into slot u; ("sb",) B scales of ki."""
        sp = self.sp
        need = {2: ("rdA", "b", 0), 4: ("rdA", "t", 1), 6: ("rdA", "b", 1)}  # reads first needed by group i
        ev: List[tuple] = [("sb",)]
        for i in range(8):
            for j, r in need.items():  # issue the read for group j `ahead` groups early
                if j - sp.ahead == i:
                    ev.append(r)
            ev.append(("g", i))
            if i == sp.bar_after:
                ev.append(("bar",))
                ev.append(("dma",))
                ev.append(("rdAn",))
                if not sp.b_late:
                    ev += [("rdBn", "l"), ("rdBn", "r")]
            if sp.b_late and i == 6:
                ev.append(("rdBn", "l"))
            if sp.b_late and i == 7:
                ev.append(("rdBn", "r"))
        return ev

    def verify_sp(self, trips: int = 3) -> None:
        nbytes = {"at": 2, "ab": 2, "bl": 2, "br": 2, "sa": 1}
        prog: List[tuple] = []
        for op in ("sa", "at", "bl", "br", "ab"):
            prog.append(("dma", (op, 0), 0, nbytes[op]))
        for op in ("sa", "at", "bl", "br", "ab"):
            prog.append(("dma", (op, 1), 1, nbytes[op]))
        prog += [("wait", 9), ("bar", False), ("rd", ("at", 0), 0), ("rd", ("sa", 0), 0), ("rd", ("bl", 0), 0),
                 ("rd", ("br", 0), 0)]
        nk = 2 * trips
        for ki in range(nk):
            u = ki % 2
            for e in self.tick_events():
                if e[0] == "rdA":
                    op = "at" if e[1] == "t" else "ab"
                    prog += [("rd", (op, u), ki), ("rd", ("sa", u), ki)]
                elif e[0] == "rdAn" and ki + 1 < nk:
                    prog += [("rd", ("at", 1 - u), ki + 1), ("rd", ("sa", 1 - u), ki + 1)]
                elif e[0] == "rdBn" and ki + 1 < nk:
                    prog.append(("rd", ("bl" if e[1] == "l" else "br", 1 - u), ki + 1))
                elif e[0] == "bar":
                    prog += [("lgkm",), ("wait", 0), ("bar", True)]
                elif e[0] == "dma":
                    for op in ("sa", "at", "bl", "br", "ab"):
                        prog.append(("dma", (op, u), ki + 2, nbytes[op]))
        prog += [("wait", 0), ("lgkm",), ("bar", True)]
        prog = [e for e in prog if not (e[0] == "rd" and e[2] > nk - 1)]
        if self.sp.mutant == "no_bar":
            return
        _PP8.verify_program({0: prog, 1: list(prog)})

    # ------------------------------------------------------------------ body
    def build(self) -> KernelDef:
        from rocke.core.ir import F32, I8, I32, PtrType
        b, spec = self.b, self.spec
        k = b.kernel
        k.attrs["max_workgroup_size"] = 512
        k.attrs["waves_per_eu"] = 2
        self.pa = b.param("a", PtrType(I8, "global"))
        self.pb = b.param("b", PtrType(I8, "global"))
        self.pc = b.param("c", PtrType(self.out_t, "global"))
        self.psa = b.param("sa", PtrType(F32, "global"))
        self.psb = b.param("sb", PtrType(F32, "global"))
        self.M = b.param("M", I32)
        self._setup()
        self.verify_sp()
        self._sp_prologue()
        self._sp_mainloop()
        self._sp_drain()
        self._epilogue()
        b.ret()
        return k

    def _issue_tile(self, slot: int, ki) -> None:
        for fn in (self.copy_sa, self.copy_at, self.copy_bl, self.copy_br, self.copy_ab):
            self.sched()
            fn(slot, ki)
        self.sched()

    def _sp_prologue(self) -> None:
        b, c = self.b, self.c32
        self._issue_tile(0, c(0))
        self._issue_tile(1, c(1))
        zero = b.zero_vec_f32(4)
        self.C = {q: [zero] * 8 for q in ("tl", "tr", "bl", "br")}
        b.s_waitcnt(vmcnt=9)
        b.s_barrier_bare()
        self.sched()
        self.An = self.rd_a(self.a_t[0], 0)
        self.sAn = self.rd_sa(0, 0, 0)
        self.Bl = self.rd_b(self.b_l[0])
        self.Br = self.rd_b(self.b_r[0])
        self.P = [zero] * 4
        self.fifo1 = ([b.const_f32(0.0)] * 2, b.const_f32(0.0))
        self._pend_target = ("br", 1)

    def _sp_state(self) -> list:
        st = []
        for q in ("tl", "tr", "bl", "br"):
            st += self.C[q]
        return st + self.P + self.Bl + self.Br + self.An + list(self.sAn) + list(self.fifo1[0]) + [self.fifo1[1]]

    def _sp_set_state(self, st) -> None:
        st = list(st)
        i = 0
        for q in ("tl", "tr", "bl", "br"):
            self.C[q] = st[i:i + 8]
            i += 8
        self.P = st[i:i + 4]
        i += 4
        self.Bl = st[i:i + 2]
        i += 2
        self.Br = st[i:i + 2]
        i += 2
        self.An = st[i:i + 2]
        i += 2
        self.sAn = st[i:i + 2]
        i += 2
        self.fifo1 = (st[i:i + 2], st[i + 2])

    def _tick(self, ki, u: int) -> None:
        b, c = self.b, self.c32
        A = {("t", 0): (self.An, self.sAn)}
        Bn: Dict[str, list] = {}
        sB = None
        for e in self.tick_events():
            kind = e[0]
            if kind == "sb":
                sB = self.ld_sb(ki)
            elif kind == "rdA":
                half, sl = e[1], e[2]
                A[(half, sl)] = (self.rd_a((self.a_t if half == "t" else self.a_b)[u], sl),
                                 self.rd_sa(u, 0 if half == "t" else 1, sl))
            elif kind == "rdAn":
                self.An = self.rd_a(self.a_t[1 - u], 0)
                self.sAn = self.rd_sa(1 - u, 0, 0)
            elif kind == "rdBn":
                Bn[e[1]] = self.rd_b((self.b_l if e[1] == "l" else self.b_r)[1 - u])
            elif kind == "bar":
                self.sched()
                if self.sp.mutant != "no_bar":
                    b.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    b.s_barrier_bare()
                self.sched()
            elif kind == "dma":
                self._issue_tile(u, self.s(b.add(ki, c(2))))
            elif kind == "g":
                q, sl = GROUPS[e[1]]
                half = "t" if q in ("tl", "tr") else "b"
                Af, sA = A[(half, sl)]
                left = q in ("tl", "bl")
                tgt, tsl = self._pend_target
                self.sched()
                self.do_gemm(self.C[tgt], self.Bl if left else self.Br, Af, self.fifo1[0], self.fifo1[1], tsl)
                self.fifo1 = (sA, sB[0] if left else sB[1])
                self._pend_target = (q, sl)
                self.sched()
        # tile ki + 1's B fragments become current for the next tick
        self.Bl, self.Br = Bn["l"], Bn["r"]

    def _sp_mainloop(self) -> None:
        b, c = self.b, self.c32
        nt = self.num_tiles
        init = self._sp_state()
        names = [f"st{i}" for i in range(len(init))]
        loop = b.scf_for_iter(c(0), c(nt), c(2), list(zip(names, init)), iv_name="kt", elide_trailing_barrier=False)
        with loop as (kt, carried):
            self._sp_set_state(carried)
            self._tick(kt, 0)
            self._tick(self.s(b.add(kt, c(1))), 1)
            b.scf_yield(*self._sp_state())
        self._sp_set_state(loop.results)

    def _sp_drain(self) -> None:
        from rocke.core.ir import F32
        b = self.b
        q, sl = self._pend_target
        last = self.C[q]
        for m0 in range(2):
            for n0 in range(2):
                ci = n0 * 4 + sl * 2 + m0
                sc = b.fmul(self.fifo1[0][m0], self.fifo1[1])
                part, acc = self.P[n0 * 2 + m0], last[ci]
                last[ci] = b.vec_pack([b.fma(b.vec_extract(part, e), sc, b.vec_extract(acc, e)) for e in range(4)],
                                      F32)
