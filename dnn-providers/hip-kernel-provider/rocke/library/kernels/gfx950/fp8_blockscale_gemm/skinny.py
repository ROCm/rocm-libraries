# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 FP8 block-scale GEMM for small M (decode / skinny shapes): no LDS, direct fragment loads, split-K.

``C[M, N] = sum_kb sa[m, kb] sb[n / 128, kb] (A[m, kb] . B[n, kb])`` with the contracts of :mod:`.gemm` (A ``[M, K]``
fp8, B plain or aiter-preshuffled ``(16, 16)``, ``sa`` ``[M, K/128]`` row major (``sa_layout="mk"``) or ``[K/128, M]``
(``"km"``), ``sb`` ``[ceil(N/128), K/128]``, bf16 / f16 out).

Each wave owns ``16 mt`` rows x ``16 nt`` columns (``mt`` M tiles, ``nt`` N tiles inside one 128-column scale block)
and a K range (split ``s`` of ``splitk``, K slice ``j`` of ``kw``: ``kw`` waves of a work-group share one output tile
along K and sum their partials through LDS, in K-slice order). It streams its A and B fragments for 128-K tile ``k + depth`` straight from
global memory into VGPRs while it computes tile ``k`` (no LDS, no barrier): ``v_mfma_f32_16x16x128_f8f6f4`` with B as
source A (a lane's four results share one row and one scale), every MFMA from a zero accumulator, its partial retired
one K tile later with fp32 FMAs scaled by ``sa * sb``. Waves of a work-group own neighbouring column blocks of the
same rows. Split-K partials go to a workspace; per wave, the last of the ``splitk`` waves of a block (atomic counter,
self-resetting) sums them in split order and stores C (deterministic). C is stored straight from the accumulators.

Kernel arguments: ``a, b, c, sa, sb, M`` (+ ``ws, cnt`` with split-K). Grid ``ceil(M / (16 mt)) x ceil(N / (16 nt
waves)) x splitk`` work-groups (flattened) of ``64 waves`` threads.

Runtime shape (``rt=1``, spec ``n = k = 0``): nothing shape-specific is compiled in; the variant knobs (mt, nt,
waves, wm, splitk, kw, lds, stages, depth, unroll, ...) stay compile time. Kernel arguments ``a, b, c, sa, sb, M, N, K``
(i32 M, N, K after the five pointers; + ``ws, cnt`` with split-K). Launch grid ``(splitk * gn, gm, 1)``, ``gm = ceil(M /
(16 mt wm))``, ``gn = ceil(N / (16 nt waves))``, block ``64 waves kw wm`` (:func:`skinny_launch`); split-K workspace
from :func:`skinny_workspace` with the runtime N. The K loop runs ``unroll`` (U) tiles per trip, trip count runtime:
two issue streams, the LDS DMA stream (lds 1 / 2: ``stages - 1`` tiles ahead, slots rotating with the tile: static
when U is a multiple of ``stages``, else carried SGPR offsets) and the register stream (direct fragments for lds 0,
``depth`` tiles ahead; B fragments / scales for lds 1 / 2, the smallest divisor of U >= min(stages - 1, U) ahead; a
divisor of U, so its carried FIFO never moves); a static prologue fills both, a static epilogue of E tiles (the larger
FIFO rounded up to U, :func:`rt_epilogue`) drains them. The steady body carries the K offsets as SGPRs (the A / B
byte offset is the loop counter; B / mk A scale and km A scale offsets advance by one ``s_add`` per tile; the tile
offset in SOFFSET of whole-K descriptors with ``dlean`` / ``lean`` bit 1), no per-tile multiplies; scale offsets are
always strength-reduced (``lean`` bit 4 implied). DMA waits come from a simulation of the issue order.
Dispatch rule (:func:`skinny_rt_rule` / :func:`skinny_rt_ok`): ``K`` a multiple of ``128 splitk kw U`` and at least
``128 splitk kw E``; ``N`` a multiple of 8 (16 preshuffled), ``N K < 2^32``. lds 0 needs U a multiple of ``depth``.
Not with ``pf``, ``pp`` or ``lean`` bit 2.

Straight-line fast paths (``kfast``, rt, bit mask): for K = 256 << i (bit i) one uniform branch on the K argument at
the kernel's top runs the unroll=0 body of :func:`_kfast_spec` with that K compiled in (runtime N, the same 2-D grid,
the same results bit for bit); other K values run the rt loop body. :func:`skinny_rt_ok` accepts the fast K values
too.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, fields, replace
from typing import Dict, List, Optional, Tuple

from rocke.core.ir import BF16, F16, F32, I8, I32, I64, IRBuilder, KernelDef, PtrType, Value, VectorType

ARCH = "gfx950"
CACHE_NT = 2
CP_WT = 1 | 16  # sc0 | sc1: write-through partial stores / coherent partial loads
SK_MUTANTS = ("none", "sk_order", "sk_noreset", "drop_retire", "scale_b_swap", "k_skip_last", "lds_nowait")


@dataclass(frozen=True)
class SkinnySpec:
    n: int
    k: int
    preshuffle_b: bool = False
    out_dtype: str = "bf16"
    mt: int = 1  # 16-row M tiles per wave
    nt: int = 2  # 16-column N tiles per wave (16 nt <= 128, inside one scale block)
    waves: int = 4  # waves per work-group (neighbouring column blocks)
    splitk: int = 1
    depth: int = 4  # 128-K tiles of fragment loads in flight ahead of the MFMAs
    kmap: str = "native"  # MFMA K assignment per lane: "native" (16 B at 16 g and 64 + 16 g) | "lane32" (32 B at 32 g)
    sa_layout: str = "mk"
    nt_b: int = 0  # non-temporal B loads
    nt_c: int = 0
    unroll: int = 0  # K tiles per loop trip; 0 = the split's K loop fully unrolled (straight line, no carried FIFO)
    kw: int = 1  # waves sharing one output tile along K inside the work-group (partials summed through LDS)
    lds: int = 0  # 1: A and B tiles staged through LDS by the work-group (buffer_load ... lds DMA, 1 KiB coalesced
    #   chunks, XOR-swizzled rows), fragments read with ds_read_b128 (K map lane32); 2: A staged per wave through a
    #   private LDS region (no barrier), B direct; 0: direct fragment loads
    stages: int = 2  # LDS stages (lds=1): tiles t+1 .. t+stages-1 in flight while tile t computes
    mutant: str = "none"
    dlevers: str = ""
    wm: int = 1  # lds=1: waves along M (the work-group tile is 16 mt wm rows x 16 nt waves columns; A staged once)
    pf: int = 0  # lds=1: fragments of tile t + 1 read from LDS while tile t's MFMAs issue (register double buffer)
    spread: int = 0  # lds=1: the next tile's DMA instructions interleaved one per MFMA instead of a burst
    rgroup: int = 0  # lds=1: retire the previous tile's partials in one block before the MFMAs (no VALU behind MFMAs)
    cepi: int = 0  # lds=1: C staged through LDS (bf16), then stored as whole contiguous row segments with dwordx4
    lean: int = 0  # lds=1 bit mask: 1 = one A / B descriptor for the whole K, the tile offset in soffset (no per-tile
    #   rebase); 2 = scales of 4 K tiles per dwordx4 load (mk layout, K a multiple of 512, no split-K); 4 = scale
    #   offsets strength-reduced (one s_add per tile, the K offset in soffset: no per-tile s_mul / VALU add)
    bline: int = 0  # lds=0, plain B, straight-line K: B loaded as whole 128-byte row lines (8 rows per instruction)
    #   and rearranged into the MFMA fragment layout with ds_bpermute when the tile is consumed
    dlean: int = 0  # direct loads (lds 0 / 2, straight-line K): one whole-K A / B descriptor per work-group, the
    #   tile's K offset in SOFFSET (rows past M / N stay out of range by their voffset), not two rebased descriptors
    #   per K tile
    pp: int = 0  # lds=1: wave-group ping-pong. The waves split into two halves one barrier apart; each K tile is a
    #   barrier-bracketed MFMA phase followed by a memory interval (the next tile's fragment reads, the DMAs of tile
    #   t + stages), so one half's MFMAs overlap the other half's LDS reads and DMA issue. The schedule is an event
    #   program with derived vmcnt waits, checked by the generic LDS hazard verifier at build time
    rt: int = 0  # runtime shape: M, N, K kernel arguments, n = k = 0 in the spec, looped K (unroll >= 1); see the
    #   module docstring for the ABI and skinny_rt_rule for the K / N dispatch rule
    kfast: int = 0  # rt: straight-line fast paths (bit mask; same results bit for bit): bit i = for K = 256 << i a
    #   uniform branch on the K argument at the kernel's top runs the unroll=0 body with that K compiled in (N runtime,
    #   same 2-D grid); every other K runs the rt loop body
    # --- v12 small-M knobs (0 = off; same results bit for bit) ---
    skx: int = 0  # split-K partial protocol (bit mask): 1 = agent-scope partial stores / fold loads (sc1, not sc0 sc1);
    #   2 = bulk fold: the partial loads of a group of accumulators (at most 16) issued before its fold arithmetic;
    #   4 = the folder's own slot is not loaded (out-of-range offset; its value comes from the registers as before);
    #   8 = one counter per 128-byte line (index 32 block; skinny_workspace counts 128 bytes a block)
    kwr: int = 0  # kw > 1 K-slice reduction (bit mask): 1 = only the K-slice-0 waves read and sum the partials (the
    #   others write theirs and are done); 2 = no barrier before the partial writes (lds=0: no other LDS buffer the
    #   reduction buffer could alias), one barrier in all
    scb: int = 0  # rt: batched scales: every 4th tile one A-scale load per M tile (lane 16 p + r: row r of tile + p)
    #   and one B-scale load (lane p: tile + p) cover 4 tiles; tile p reads its scales with ds_bpermute / v_readlane
    #   (needs unroll and the register FIFO a multiple of 4)
    perm: int = 0  # rt, lds=0, kmap native: coalesced fragment loads (bit mask): 1 = B (plain), 2 = A. Lane 4 r + g
    #   loads 16 bytes of row r at 16 g (and 64 + 16 g): four lanes cover 64 contiguous bytes of a row instead of one
    #   row per lane; 4 ds_bpermute per 16-byte load bring lane 4 r + g's data to MFMA lane r + 16 g
    kstride: int = 0  # rt, kw > 1: the kw K slices interleave tile by tile (wave slice j takes tiles k0 + j, + kw,
    #   ...) instead of contiguous K ranges (at one step the work-group's waves read kw adjacent 128-byte columns)


SK_KNOBS: Dict[str, Tuple] = {
    "mt": (1, 2, 4),
    "nt": (1, 2, 4, 8),
    "waves": (1, 2, 4, 8),
    "splitk": tuple(range(1, 65)),
    "depth": (1, 2, 3, 4, 6, 8),
    "kmap": ("native", "lane32"),
    "sa_layout": ("mk", "km"),
    "nt_b": (0, 1),
    "nt_c": (0, 1),
    "unroll": (0, 1, 2, 4, 8),
    "kw": (1, 2, 4, 8),
    "lds": (0, 1, 2),
    "stages": (2, 3, 4),
    "wm": (1, 2, 4),
    "pf": (0, 1),
    "lean": (0, 1, 2, 3, 4, 5, 6, 7),
    "spread": (0, 1),
    "rgroup": (0, 1),
    "cepi": (0, 1),
    "pp": (0, 1),
    "dlean": (0, 1),
    "bline": (0, 1),
    "rt": (0, 1),
    "kfast": tuple(range(8)),
    "skx": tuple(range(16)),
    "kwr": (0, 1, 2, 3),
    "scb": (0, 1),
    "perm": (0, 1, 2, 3),
    "kstride": (0, 1),
}
_NAME_DEFAULT_SKIP = {"wm": 1, "pf": 0, "lean": 0, "spread": 0, "rgroup": 0, "cepi": 0, "pp": 0, "dlean": 0, "bline": 0,
                      "rt": 0, "skx": 0, "kwr": 0, "scb": 0, "perm": 0,
                      "kstride": 0, "kfast": 0}  # fields added after names were published: out of the name hash at their default
#: v12 must-fail mutants of the new knobs (bypass the validation / break the result; never in presets): scb_phase
#: reads tile p's scales from lane group p + 1 (wrong scales); scb_vm counts the batched scale loads on every tile in
#: the DMA waits (vmcnt too large: the schedule check must refuse it); perm_swap swaps the ds_bpermute source lanes'
#: groups (wrong fragments); kst_step advances the B-scale cursor one tile per step under kstride (wrong scales: the
#: schedule check's cursor test must refuse it); kwr_alias drops the pre-write barrier with an LDS-staged K loop
SK_MUTANTS_V12 = ("scb_phase", "scb_vm", "perm_swap", "kst_step", "kwr_alias")


def kfast_ks(spec: SkinnySpec) -> List[int]:
    """kfast: the K values with a straight-line fast path (bit i: K = 256 << i)."""
    return [256 << i for i in range(3) if spec.kfast >> i & 1]


def _kfast_spec(spec: SkinnySpec, k: int) -> SkinnySpec:
    """The straight-line (unroll=0) spec of the kfast body for K = k (N stays a runtime argument; n here is any legal
    placeholder for the validation; the fragment prefetch depth is capped at the K tiles per wave: same products in
    the same order, only the issue distance differs)."""
    tw = max(1, k // 128 // (spec.splitk * spec.kw))
    return replace(spec, rt=0, kfast=0, unroll=0, n=16, k=k, depth=min(spec.depth, tw))


def validate_skinny(spec: SkinnySpec) -> Tuple[bool, str]:
    if spec.kfast:
        if not spec.rt or spec.kfast not in SK_KNOBS["kfast"] or spec.kstride or spec.scb or spec.perm:
            return False, "kfast: 1..7, rt only (not with kstride / scb / perm)"
        for kf in kfast_ks(spec):
            ok, why = validate_skinny(_kfast_spec(spec, kf))
            if not ok:
                return False, f"kfast K={kf} straight-line body: {why}"
    if spec.rt:
        if spec.n or spec.k:
            return False, "rt: n = k = 0 (N and K are kernel arguments)"
        if spec.unroll == 0 or spec.pf or spec.pp or spec.lean & 2:
            return False, "rt: looped K (unroll >= 1), no pf / pp / lean 2"
        if spec.lds == 0 and spec.unroll % spec.depth:
            return False, "rt lds=0: unroll a multiple of depth (the register FIFO maps onto itself every trip)"
    elif spec.k % 128:
        return False, "K must be a multiple of 128"
    for f, vals in SK_KNOBS.items():
        if getattr(spec, f) not in vals:
            return False, f"{f}={getattr(spec, f)!r} not in {vals}"
    if not spec.rt:  # rt: the K rules are the dispatcher's (skinny_rt_rule)
        kt = spec.k // 128
        if kt % (spec.splitk * spec.kw):
            return False, "K tiles must split evenly over splitk x kw"
        tw = kt // spec.splitk // spec.kw  # K tiles per wave
        if spec.unroll and tw % spec.unroll:
            return False, "K tiles per wave must be a multiple of unroll"
        if spec.unroll == 0 and tw > 64:
            return False, "full unroll: at most 64 K tiles per wave"
        if tw < spec.depth:
            return False, "depth > K tiles per wave"
    sline = spec.unroll == 0 or spec.rt  # straight-line K, or the rt loop (the ports below run in both)
    if spec.waves * spec.kw > 16:
        return False, "at most 16 waves per work-group"
    if spec.lds == 2:
        if spec.kmap != "lane32" or not sline:
            return False, "lds=2: kmap lane32, straight-line K (unroll 0)"
    elif spec.lds:
        if spec.kmap != "lane32" or spec.kw != 1 or not sline:
            return False, "lds=1: kmap lane32, kw 1, straight-line K (unroll 0)"
        if (2 * spec.mt * spec.wm) % (spec.waves * spec.wm):
            return False, "lds=1: the A chunks (2 mt wm) must split evenly over the waves"
        if (2 * spec.nt * spec.waves) % (spec.waves * spec.wm):
            return False, "lds=1: the B chunks (2 nt waves) must split evenly over the waves"
    if spec.cepi and (spec.lds != 1 or spec.splitk != 1 or spec.kw != 1 or spec.out_dtype != "bf16"
                      or (16 * spec.nt * spec.waves) % 128):
        return False, "cepi: lds=1, no split-K / kw, bf16, work-group N tile a multiple of 128 columns"
    if spec.cepi and (16 * spec.mt * spec.wm) % ((64 // (2 * spec.nt * spec.waves)) * spec.waves * spec.wm):
        return False, "cepi: the work-group rows must split into whole store rounds (rows per dwordx4 x waves)"
    if spec.rgroup and spec.lds != 1:
        return False, "rgroup: lds=1"
    if spec.spread and spec.lds != 1:
        return False, "spread: lds=1"
    if spec.lean and spec.lds != 1:
        return False, "lean: lds=1"
    if spec.lean & 4 and (spec.splitk != 1 or spec.kw != 1 or spec.lean & 2):
        return False, "lean 4: no split-K / kw (tiles issued in order from 0), not with lean 2"
    if spec.lean & 2 and (spec.sa_layout != "mk" or (spec.k // 128) % 4 or spec.splitk != 1 or spec.kw != 1):
        return False, "lean 2: mk scales, K a multiple of 512, no split-K / kw (static tile index)"
    if spec.pf and (spec.lds != 1 or spec.stages < 3):
        return False, "pf: lds=1 with at least 3 stages (tile t + 1 must be resident while tile t computes)"
    if spec.wm > 1 and (spec.lds != 1 or spec.kw != 1 or spec.waves * spec.wm > 16):
        return False, "wm > 1: lds=1, no kw, at most 16 waves"
    if lds_bytes_skinny(spec) + (spec.waves * spec.kw * spec.mt * spec.nt * 1024 if spec.kw > 1 else 0) > 160 * 1024:
        return False, "LDS (stages + K-slice reduction) exceeds 160 KiB"
    if 16 * spec.nt > 128:
        return False, "a wave's columns must sit in one 128-column scale block"
    if spec.n % 8 or (spec.preshuffle_b and spec.n % 16):
        return False, "N must be a multiple of 8 (16 preshuffled)"
    if spec.bline and (spec.lds != 0 or not sline or spec.preshuffle_b):
        return False, "bline: lds=0, plain B, straight-line K (unroll 0)"
    if spec.dlean and (spec.lds == 1 or not sline):
        return False, "dlean: direct-load paths (lds 0 / 2), straight-line K (unroll 0)"
    if spec.pp and (spec.lds != 1 or spec.pf or spec.spread or spec.lean & 2 or (spec.waves * spec.wm) % 2):
        return False, "pp: lds=1, no pf / spread / lean 2, an even number of waves (two groups)"
    ok, why = _validate_v12(spec)
    if not ok:
        return False, why
    if spec.mutant not in SK_MUTANTS + SK_MUTANTS_V12:
        return False, f"mutant {spec.mutant!r}"
    return True, ""


def _validate_v12(spec: SkinnySpec) -> Tuple[bool, str]:
    """The v12 knobs (skx, kwr, scb, perm, kstride) and their mutants."""
    if spec.skx and spec.splitk == 1:
        return False, "skx: split-K only (the partial protocol)"
    if spec.kwr:
        if spec.kw == 1:
            return False, "kwr: kw > 1 (the K-slice reduction)"
        if spec.kwr & 2 and spec.lds != 0 and spec.mutant != "kwr_alias":
            return False, "kwr bit 2 (no pre-write barrier): lds=0 only (no K-loop LDS buffer to alias)"
    if spec.scb:
        if not spec.rt or spec.unroll % 4 or rt_fifos(spec)[1] % 4:
            return False, "scb: rt, unroll and the register FIFO (depth / rt_fifos) multiples of 4"
    if spec.perm:
        if not spec.rt or spec.lds != 0 or spec.kmap != "native" or spec.bline:
            return False, "perm: rt, lds=0, kmap native, not bline"
        if spec.perm & 1 and spec.preshuffle_b:
            return False, "perm bit 1: plain B (preshuffled B loads are already 1 KiB contiguous)"
    if spec.kstride and (not spec.rt or spec.kw == 1):
        return False, "kstride: rt, kw > 1"
    need = {"scb_phase": spec.scb, "scb_vm": spec.scb and spec.lds, "perm_swap": spec.perm,
            "kst_step": spec.kstride, "kwr_alias": spec.kwr & 2 and spec.lds}
    if spec.mutant in need and not need[spec.mutant]:
        return False, f"mutant {spec.mutant}: needs its knob (scb_vm / kwr_alias: with an LDS-staged loop)"
    return True, ""


def lds_bytes_skinny(spec: SkinnySpec) -> int:
    """LDS of the staged tiles (lds=1): per stage 2 KiB per 16 rows of A and per 16 columns of B."""
    if not spec.lds:
        return 0
    if spec.lds == 2:
        return spec.stages * 2048 * spec.mt * spec.waves * spec.kw
    return spec.stages * 2048 * (spec.mt * spec.wm + spec.nt * spec.waves)


def skinny_name(spec: SkinnySpec) -> str:
    d = {f.name: getattr(spec, f.name) for f in fields(spec)
         if not (f.name in _NAME_DEFAULT_SKIP and getattr(spec, f.name) == _NAME_DEFAULT_SKIP[f.name])}
    h = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]
    if spec.rt:
        return f"rocke_fp8bs_skrt_{'ps' if spec.preshuffle_b else 'pl'}_{h}"
    return f"rocke_fp8bs_sk_n{spec.n}_k{spec.k}_{'ps' if spec.preshuffle_b else 'pl'}_{h}"


def rt_fifos(spec: SkinnySpec) -> Tuple[int, int]:
    """rt: tiles in flight of the DMA stream (LDS staging, lds 1 / 2) and of the register stream (direct loads and
    scales: ``depth`` for lds 0, else the smallest divisor of unroll >= min(stages - 1, unroll)). The register stream
    divides unroll, so its carried FIFO maps onto itself every trip (no register moves)."""
    u = spec.unroll
    if spec.lds == 0:
        return 0, spec.depth
    return spec.stages - 1, min(d for d in range(1, u + 1) if u % d == 0 and d >= min(spec.stages - 1, u))


def rt_epilogue(spec: SkinnySpec) -> int:
    """rt: the static drain (tiles), max(fifos) rounded up to unroll."""
    u = spec.unroll
    return u * -(-max(rt_fifos(spec)) // u)


def _rt_vmcnt(fd: int, fv: int, nd: int, nv: int, u: int, e: int) -> Dict:
    """rt: the vmcnt of each wait site (("l", loop position) / ("e", epilogue position)) for its tile's DMA: the VMEM
    instructions issued after that DMA, minimised over the runtime trip counts (the simulated issue order of the
    prologue, the loop trips and the epilogue; loads return in order)."""
    res: Dict = {}
    if not fd:
        return res
    nvf = nv if callable(nv) else (lambda _t: nv)  # scb: the register issue's VMEM count depends on the tile
    for n in range(0, -(-16 // u) + 3):
        T = e + u * n
        seq = []
        for j in range(max(fd, fv)):
            if j < fd:
                seq.append(("d", j, nd))
            if j < fv:
                seq.append(("v", j, nvf(j)))
        for t in range(T):
            site = ("l", t % u) if t < T - e else ("e", t - (T - e))
            last = max(i for i, x in enumerate(seq) if x[:2] == ("d", t))
            res[site] = min(res.get(site, 1 << 30), sum(x[2] for x in seq[last + 1:]))
            if t + fd < T:
                seq.append(("d", t + fd, nd))
            if t + fv < T:
                seq.append(("v", t + fv, nvf(t + fv)))
    return res


def skinny_rt_rule(spec: SkinnySpec) -> Tuple[int, int]:
    """rt: (K multiple, K minimum) of the dispatch rule: the K tiles per wave a multiple of unroll and at least the
    static epilogue (zero loop trips allowed). N must be a multiple of 8 (16 preshuffled), N K < 2^32."""
    q = 128 * spec.splitk * spec.kw
    return q * spec.unroll, q * rt_epilogue(spec)


def skinny_rt_ok(spec: SkinnySpec, n: int, k: int) -> bool:
    mult, kmin = skinny_rt_rule(spec)
    kok = (k % mult == 0 and k >= kmin) or k in kfast_ks(spec)  # kfast: its K values run the straight-line bodies
    return kok and n > 0 and n % (16 if spec.preshuffle_b else 8) == 0 and n * k < 2 ** 32


def skinny_grid(spec: SkinnySpec, m: int, n: Optional[int] = None) -> Tuple[int, int, int]:
    """(work-groups, gm, gn); rt: pass the runtime N."""
    gm = -(-m // (16 * spec.mt * spec.wm))
    gn = -(-(n if spec.rt else spec.n) // (16 * spec.nt * spec.waves))
    return gm * gn * spec.splitk, gm, gn


def skinny_launch(spec: SkinnySpec, m: int,
                  n: Optional[int] = None) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """(grid, block) of a launch: flattened 1-D grid, or for rt (splitk gn, gm, 1)."""
    tot, gm, gn = skinny_grid(spec, m, n)
    block = (64 * spec.waves * spec.kw * spec.wm, 1, 1)
    return ((spec.splitk * gn, gm, 1) if spec.rt else (tot, 1, 1)), block


def skinny_workspace(spec: SkinnySpec, m: int, n: Optional[int] = None) -> Tuple[int, int]:
    if spec.splitk == 1:
        return 0, 0
    _, gm, gn = skinny_grid(spec, m, n)
    blocks = gm * gn * spec.waves * spec.wm
    return blocks * spec.splitk * spec.mt * spec.nt * 1024, blocks * (128 if spec.skx & 8 else 4)


def build_skinny(spec: SkinnySpec, *, arch: str = ARCH) -> KernelDef:
    ok, why = validate_skinny(spec)
    if not ok:
        raise ValueError(f"invalid SkinnySpec: {why}")
    return _Skinny(spec).build()


class _Skinny:
    def __init__(self, spec: SkinnySpec):
        self.spec = spec
        self.b = IRBuilder(skinny_name(spec))
        self.N, self.K = spec.n, spec.k
        self.KB = spec.k // 128
        self.S = spec.splitk
        self.KW = spec.kw
        self.T = self.KB // self.S // self.KW  # K tiles per wave
        self.koff = self.S > 1 or self.KW > 1  # a wave's K range starts past 0
        self.out_t = BF16 if spec.out_dtype == "bf16" else F16
        self.rt = spec.rt  # N, K, KB, T become kernel-argument values in build
        self.rtn = spec.rt  # runtime N, 2-D grid (kfast: also the straight-line bodies, whose rt is 0)
        if self.rt and type(self) is not _Skinny:  # subclass hooks (skinny_q / skinny_warm) are not in the rt loop
            raise ValueError("rt: the base skinny builder only")

    def c32(self, v) -> Value:
        if isinstance(v, Value):  # rt: a runtime shape quantity is already a value
            return v
        return self.b.const_i32(int(v))

    def mulc(self, x, k: int):
        """x * k for an int (compile time) or a runtime value (rt)."""
        return x * k if isinstance(x, int) else self.s(self.b.mul(x, self.c32(k)))

    def mulv(self, x, y):
        if isinstance(x, int) and isinstance(y, int):
            return x * y
        return self.s(self.b.mul(self.c32(x), self.c32(y)))

    def divc(self, x, d: int):
        """x // d (x >= 0) for an int or a runtime value."""
        if isinstance(x, int):
            return x // d
        if d == 1:
            return x
        if d & (d - 1) == 0:
            return self.s(self.b.lshr(x, self.c32(d.bit_length() - 1)))
        return self.s(self.b.div(x, self.c32(d)))

    def ceil_div(self, x, d: int):
        return -(-x // d) if isinstance(x, int) else self.divc(self.s(self.b.add(x, self.c32(d - 1))), d)

    def k64(self) -> Value:
        """K as an i64 row stride."""
        return self.b.const_i64(self.K) if isinstance(self.K, int) else self.b.zext(self.K, I64)

    def s(self, v: Value) -> Value:
        return self.b.to_sgpr_u32(v)

    def build(self) -> KernelDef:
        b, spec = self.b, self.spec
        k = b.kernel
        nw = spec.waves
        k.attrs["max_workgroup_size"] = 64 * nw * spec.kw * spec.wm
        if spec.dlevers:
            k.attrs["dlevers"] = spec.dlevers
        self.pa = b.param("a", PtrType(I8, "global"))
        self.pb = b.param("b", PtrType(I8, "global"))
        self.pc = b.param("c", PtrType(self.out_t, "global"))
        self.psa = b.param("sa", PtrType(F32, "global"))
        self.psb = b.param("sb", PtrType(F32, "global"))
        self.M = b.param("M", I32)
        if self.rt:
            self.N = b.param("N", I32)
            self.K = b.param("K", I32)
            self.KB = self.s(b.lshr(self.K, self.c32(7)))
            self.T = self.divc(self.KB, self.S * self.KW)
        if self.S > 1:
            self.p_ws = b.param("ws", PtrType(F32, "global"))
            self.p_cnt = b.param("cnt", PtrType(I32, "global"))
        if self.rt and spec.kfast:
            self._build_kfast(kfast_ks(spec))
        else:
            self._body()
        b.ret()
        return k

    def _build_kfast(self, ks: List[int]) -> None:
        """kfast: a uniform branch on the K argument per fast K (K compiled in, the straight-line unroll=0 body of
        :func:`_kfast_spec` with the runtime N and the rt 2-D grid), the rt loop body for every other K. Each body
        does its own setup inside its branch (no setup cost added outside the K test)."""
        b = self.b
        fast = []
        for kf in ks:  # bodies are copies of this builder taken before any setup
            o = copy.copy(self)
            o.spec = replace(_kfast_spec(self.spec, kf), n=0)
            o.rt = 0  # straight-line K; rtn keeps the runtime N / 2-D grid paths
            o.K, o.KB = kf, kf // 128
            o.T = o.KB // o.S // o.KW
            fast.append((kf, o))

        def chain(i):
            if i == len(fast):
                self._body()
                return
            kf, o = fast[i]
            br = b.scf_if_else(b.cmp_eq(self.K, self.c32(kf)))
            with br as (then_ctx, else_ctx):
                with then_ctx:
                    o._body()
                with else_ctx:
                    chain(i + 1)

        chain(0)

    def _body(self) -> None:
        """Setup, K loop, K-slice reduction / split-K fix-up and C stores at the current insertion point."""
        b, spec = self.b, self.spec
        self._setup()
        if spec.lds == 2:
            self._setup_lds2()
            self._rt_mainloop_lds2() if self.rt else self._mainloop_lds2()
        elif spec.lds:
            self._setup_lds()
            self._rt_mainloop_lds() if self.rt else self._mainloop_lds()
        else:
            self._rt_mainloop() if self.rt else self._mainloop()
        if self.KW > 1 and spec.kwr & 1:  # the K-slice-0 waves alone read and sum the partials
            self._kw_reduce("write")
            with b.scf_if(b.cmp_eq(self.kslice, self.c32(0))):
                self._kw_reduce("sum")
                self._fixup() if self.S > 1 else self._store()
        elif self.KW > 1:
            self._kw_reduce()
            with b.scf_if(b.cmp_eq(self.kslice, self.c32(0))):
                self._fixup() if self.S > 1 else self._store()
        elif self.S > 1:
            self._fixup()
        else:
            self._store()

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, nw = spec.mt, spec.nt, spec.waves
        K, N = self.K, self.N
        tid = b.thread_id_x()
        wraw = self.s(b.lshr(tid, c(6))) if nw * spec.kw * spec.wm > 1 else c(0)
        self.wflat = wraw
        if spec.kw > 1:
            self.wave = self.s(b.mod(wraw, c(nw))) if nw > 1 else c(0)
            self.kslice = self.s(b.div(wraw, c(nw))) if nw > 1 else wraw
        elif spec.wm > 1:
            self.wave = self.s(b.mod(wraw, c(nw))) if nw > 1 else c(0)
            self.wave_m = self.s(b.div(wraw, c(nw))) if nw > 1 else wraw
        else:
            self.wave = wraw
        self.lane = b.land(tid, c(63))
        if self.rtn:  # grid (splitk gn, gm): no runtime division
            bid = b.block_id_x()
            if self.S > 1:
                self.split = self.s(b.mod(bid, c(self.S)))
                self.bn = self.s(b.div(bid, c(self.S)))
            else:
                self.bn = bid
            self.bm = b.block_id_y()
            self.blk = self.s(b.add(b.mul(self.bm, c(self.ceil_div(N, 16 * nt * nw))), self.bn))
        else:
            gn = -(-N // (16 * nt * nw))
            bid = b.block_id_x()
            if self.S > 1:
                self.split = self.s(b.mod(bid, c(self.S)))
                blk = self.s(b.div(bid, c(self.S)))
            else:
                blk = bid
            self.bm = self.s(b.div(blk, c(gn)))
            self.bn = self.s(b.mod(blk, c(gn)))
            self.blk = blk
        self.row0 = self.s(b.mul(self.bm, c(16 * mt)))
        if spec.wm > 1:
            self.row_wg = self.s(b.mul(self.bm, c(16 * mt * spec.wm)))
            self.row0 = self.s(b.add(self.row_wg, b.mul(self.wave_m, c(16 * mt))))
        self.col0 = self.s(b.mul(b.add(b.mul(self.bn, c(nw)), self.wave), c(16 * nt)))
        k0 = b.mul(self.split, c(self.mulc(self.T, self.KW))) if self.S > 1 else c(0)
        kst = self.rt and spec.kstride  # the rt loop only (a straight-line body walks contiguous slices)
        if self.KW > 1 and kst:  # interleaved K slices: slice j starts at tile j, steps kw tiles
            k0 = b.add(k0, self.kslice)
        elif self.KW > 1:
            k0 = b.add(k0, b.mul(self.kslice, c(self.T)))
        self.k0 = self.s(k0)
        self.kst = spec.kw if kst else 1  # rt cursor tiles per wave-local tile
        l16 = b.land(self.lane, c(15))
        g = b.lshr(self.lane, c(4))
        self.l16, self.g = l16, g
        # per-lane byte offsets of the two 16-byte halves of a fragment inside one 128-K tile of a row-major row
        if spec.kmap == "native":
            self.koff = [b.mul(g, c(16)), b.add(b.mul(g, c(16)), c(64))]
        else:
            self.koff = [b.mul(g, c(32)), b.add(b.mul(g, c(32)), c(16))]
        self._setup_a()
        # B: columns col0 + 16 j + l16
        b_rows_left = self.s(b.sub(c(N), self.col0))
        self.b_base = b.global_ptr_add(self.pb, b.mul(b.zext(self.col0, I64), self.k64()))
        self.b_nrec = self.s(b.mul(b.select(b.cmp_gt(b_rows_left, c(0)), b_rows_left, c(0)), c(K)))
        if spec.preshuffle_b:
            # (n//16)*16K + (k//16)*256 + (n%16)*16 + k%16, relative to the wave's 16-row group base
            if spec.kmap == "native":
                ch = [g, b.add(g, c(4))]
            else:
                ch = [b.mul(g, c(2)), b.add(b.mul(g, c(2)), c(1))]
            k16 = self.mulc(K, 16)
            self.b_lane = [b.add(b.add(b.mul(c(k16), c(j)), b.mul(ch[h], c(256))), b.mul(l16, c(16)))
                           for j in range(nt) for h in range(2)]
        else:
            self.b_lane = [b.add(b.mul(b.add(l16, c(16 * j)), c(K)), self.koff[h]) for j in range(nt) for h in range(2)]
            if spec.bline:  # whole lines: lane L reads row 8 h + (L >> 3) of the 16-row group, bytes 16 (L & 7) ..
                lr, lk = b.lshr(self.lane, c(3)), b.mul(b.land(self.lane, c(7)), c(16))
                self.bl_lane = [[b.add(b.mul(b.add(lr, c(16 * j + 8 * h)), c(K)), lk) for h in range(2)]
                                for j in range(nt)]
                # fragment half q of lane L (row r = L & 15) is 16-byte chunk ch_q of row r: in load h = r >> 3 at
                # source lane 8 (r & 7) + ch_q (ds_bpermute byte addresses)
                r7 = b.land(l16, c(7))
                ch = [g, b.add(g, c(4))] if spec.kmap == "native" else [b.mul(g, c(2)), b.add(b.mul(g, c(2)), c(1))]
                self.bl_addr = [b.mul(b.add(b.mul(r7, c(8)), ch[q]), c(4)) for q in range(2)]
                self.bl_hi = b.cmp_ge(l16, c(8))
        self._setup_sa()
        nbk = self.ceil_div(N, 128)
        self.sb_bytes = self.mulv(nbk, self.mulc(self.KB, 4))
        self.sb_rsrc = b.buffer_rsrc(self.psb, c(self.sb_bytes))
        sb_blk = b.lshr(self.col0, c(7))
        if spec.mutant == "scale_b_swap":  # must-fail: the next 128-column block's B scales (wrapping)
            sb_blk = b.mod(b.add(sb_blk, c(1)), c(nbk))
        self.sb_row = self.s(b.mul(sb_blk, c(self.mulc(self.KB, 4))))
        # output
        self.c_rsrc = b.buffer_rsrc(self.pc, self.s(b.mul(b.mul(self.M, c(N)), c(2))))

    def _setup_a(self) -> None:
        """A: rows row0 + 16 i + l16 (rows past M read 0: the descriptor ends at row M)."""
        b, spec, c = self.b, self.spec, self.c32
        K, l16 = self.K, self.l16
        a_rows_left = self.s(b.sub(self.M, self.row0))
        self.a_base = b.global_ptr_add(self.pa, b.mul(b.zext(self.row0, I64), self.k64()))
        self.a_nrec = self.s(b.mul(b.select(b.cmp_gt(a_rows_left, c(0)), a_rows_left, c(0)), c(K)))
        self.a_lane = [b.add(b.mul(b.add(l16, c(16 * i)), c(K)), self.koff[h]) for i in range(spec.mt) for h in range(2)]

    def _setup_sa(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        mt, l16 = spec.mt, self.l16
        if spec.sa_layout == "mk":
            self.sa_rsrc = b.buffer_rsrc(self.psa, self.s(b.mul(b.mul(self.M, c(self.KB)), c(4))))
            self.sa_lane = [b.mul(b.add(b.add(self.row0, l16), c(16 * i)), c(self.mulc(self.KB, 4))) for i in range(mt)]
        else:
            self.sa_rsrc = b.buffer_rsrc(self.psa, self.s(b.mul(b.mul(self.M, c(self.KB)), c(4))))
            self.sa_lane = [b.mul(b.add(b.add(self.row0, l16), c(16 * i)), c(4)) for i in range(mt)]

    # ------------------------------------------------------------------ loads
    def _rebased(self, base: Value, nrec: Value, off: Value, ok) -> Value:
        """A descriptor rebased by ``off`` bytes with shrinking bounds (zero size when ``ok`` is false: no fetch)."""
        b, c = self.b, self.c32
        rem = b.sub(nrec, off)
        rem = b.select(b.cmp_gt(rem, c(0)), rem, c(0))
        if ok is not None:
            rem = b.select(ok, rem, c(0))
        return b.buffer_rsrc(b.global_ptr_add(base, b.zext(off, I64)), self.s(rem))

    def _load_tile(self, kt: Value, ok=None) -> Dict:
        """Issue the fragment and scale loads of absolute 128-K tile ``kt`` (``ok`` false: zero-size, no fetch)."""
        b, spec, c = self.b, self.spec, self.c32
        mt, nt = spec.mt, spec.nt
        kbyte = self.s(b.mul(kt, c(128)))
        A = self._load_a(kt, kbyte, ok)
        Bf = []
        boff = self.s(b.mul(kt, c(2048))) if spec.preshuffle_b else kbyte
        if spec.dlean and ok is None:
            b_rsrc, bso = self._dlean_rsrc()[1], boff
        else:
            b_rsrc, bso = self._rebased(self.b_base, self.b_nrec, boff, ok), c(0)
        aux = CACHE_NT if spec.nt_b else 0
        if spec.bline:  # raw whole-line loads; _consume rearranges them
            for j in range(nt):
                Bf.append([b.buffer_load_vN(b_rsrc, self.bl_lane[j][h], bso, I32, 4, coherency=aux) for h in range(2)])
            nt_loop = 0
        else:
            nt_loop = nt
        for j in range(nt_loop):
            lo = b.buffer_load_vN(b_rsrc, self.b_lane[2 * j], bso, I32, 4, coherency=aux)
            hi = b.buffer_load_vN(b_rsrc, self.b_lane[2 * j + 1], bso, I32, 4, coherency=aux)
            Bf.append(b.vec_concat(lo, hi))
        sa = self._load_sa(kt)
        sboff = self.s(b.add(self.sb_row, b.mul(kt, c(4))))
        sb = b.vec_extract(b.buffer_load_vN(self.sb_rsrc, c(0), sboff, F32, 1), 0)
        return {"A": A, "B": Bf, "sa": sa, "sb": sb, "kt": kt}

    def _load_a(self, kt: Value, kbyte: Value, ok) -> List[Value]:
        """The A fragments of a tile (one value per M tile: fp8 [16 g, +16) and [64 + 16 g, +16) or the lane32 map)."""
        b, c = self.b, self.c32
        if self.spec.dlean and ok is None:
            a_rsrc, aso = self._dlean_rsrc()[0], kbyte
        else:
            a_rsrc, aso = self._rebased(self.a_base, self.a_nrec, kbyte, ok), c(0)
        A = []
        for i in range(self.spec.mt):
            lo = b.buffer_load_vN(a_rsrc, self.a_lane[2 * i], aso, I32, 4)
            hi = b.buffer_load_vN(a_rsrc, self.a_lane[2 * i + 1], aso, I32, 4)
            A.append(b.vec_concat(lo, hi))
        return A

    def _dlean_rsrc(self):
        """dlean: the work-group's whole-K A and B descriptors, built once."""
        if not hasattr(self, "_dl"):
            b = self.b
            self._dl = (b.buffer_rsrc(self.a_base, self.a_nrec), b.buffer_rsrc(self.b_base, self.b_nrec))
        return self._dl

    def _load_sa(self, kt: Value) -> List[Value]:
        b, spec, c = self.b, self.spec, self.c32
        sa = []
        for i in range(spec.mt):
            if spec.sa_layout == "mk":
                off = b.add(self.sa_lane[i], b.mul(kt, c(4)))
            else:
                off = b.add(self.sa_lane[i], self.s(b.mul(b.mul(kt, self.M), c(4))))
            sa.append(b.vec_extract(b.buffer_load_vN(self.sa_rsrc, off, c(0), F32, 1), 0))
        return sa

    def _consume(self, t: Dict) -> Dict:
        """Hook between a tile's arrival and its MFMAs (after the next tile's loads are issued). bline: the raw
        whole-line B loads rearranged into fragments (ds_bpermute per dword from both row halves, selected by row)."""
        if not self.spec.bline:
            return t
        b = self.b
        Bf = []
        for V in t["B"]:
            halves = []
            for q in range(2):
                dw = []
                for d in range(4):
                    v0 = b.ds_bpermute(self.bl_addr[q], b.vec_extract(V[0], d))
                    v1 = b.ds_bpermute(self.bl_addr[q], b.vec_extract(V[1], d))
                    dw.append(b.select(self.bl_hi, v1, v0))
                halves.append(b.vec_pack(dw, I32))
            Bf.append(b.vec_concat(halves[0], halves[1]))
        return dict(t, B=Bf)

    # ------------------------------------------------------------------ compute
    def _mainloop(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, D, U = spec.mt, spec.nt, spec.depth, spec.unroll
        zero = b.zero_vec_f32(4)
        self.acc = [zero] * (mt * nt)
        P = [zero] * (mt * nt)
        pend_scale = [b.const_f32(0.0)] * mt
        # prologue: tiles 0 .. D-1 in flight
        q = [self._load_tile(self.s(b.add(self.k0, c(d))) if self.koff else c(d)) for d in range(D)]

        na, nb, ns = len(q[0]["A"]), len(q[0]["B"]), len(q[0]["sa"])

        def flat(t):
            return t["A"] + t["B"] + t["sa"] + [t["sb"]]

        def unflat(v, kt_=None):
            A = v[:na]
            Bf = v[na:na + nb]
            sa = v[na + nb:na + nb + ns]
            return {"A": A, "B": Bf, "sa": sa, "sb": v[na + nb + ns], "kt": kt_}

        per = na + nb + ns + 1
        if U == 0:  # straight line: tile t computes while tiles t+1 .. t+D are in flight
            acc, ps = list(self.acc), list(pend_scale)
            for t_i in range(self.T):
                t = q.pop(0)
                if t_i + D < self.T:
                    kk = c(t_i + D)
                    q.append(self._load_tile(self.s(b.add(kk, self.k0)) if self.koff else kk))
                t = self._consume(t)
                scale = [b.fmul(t["sa"][i], t["sb"]) for i in range(mt)]
                for i in range(mt):
                    for j in range(nt):
                        x = i * nt + j
                        b.sched_barrier(0)
                        if spec.mutant != "drop_retire" and t_i > 0:
                            acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                                 for e in range(4)], F32)
                        b.sched_barrier(0)
                        P[x] = b.mma("mfma_f32_16x16x128_fp8", t["B"][j], t["A"][i], zero)
                ps = scale
            for i in range(mt):
                for j in range(nt):
                    x = i * nt + j
                    if spec.mutant == "k_skip_last":  # must-fail: the last K tile is never retired
                        continue
                    acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                         for e in range(4)], F32)
            self.acc = acc
            return
        state = list(self.acc) + list(P) + list(pend_scale) + [x for t in q for x in flat(t)]
        names = [f"s{i}" for i in range(len(state))]
        loop = b.scf_for_iter(c(0), c(self.T), c(U), list(zip(names, state)), iv_name="kt",
                              elide_trailing_barrier=False)
        with loop as (kt, st):
            acc = list(st[:mt * nt])
            P = list(st[mt * nt:2 * mt * nt])
            ps = list(st[2 * mt * nt:2 * mt * nt + mt])
            rest = st[2 * mt * nt + mt:]
            q = [unflat(rest[d * per:(d + 1) * per], self._loop_kt(kt, d)) for d in range(D)]
            for u in range(U):
                t = q.pop(0)
                # next tile in flight (clamped: past the split's end it re-reads the last tile, results unused)
                nk = b.add(kt, c(u + D))
                ok = b.cmp_lt(nk, c(self.T))
                nk = self.s(b.select(ok, nk, c(self.T - 1)))
                q.append(self._load_tile(self.s(b.add(nk, self.k0)) if self.koff else nk, ok))
                t = self._consume(t)
                scale = [b.fmul(t["sa"][i], t["sb"]) for i in range(mt)]
                for i in range(mt):
                    for j in range(nt):
                        x = i * nt + j
                        b.sched_barrier(0)
                        if spec.mutant != "drop_retire":
                            acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                                 for e in range(4)], F32)
                        b.sched_barrier(0)
                        P[x] = b.mma("mfma_f32_16x16x128_fp8", t["B"][j], t["A"][i], zero)
                ps = scale
            b.scf_yield(*acc, *P, *ps, *[x for tt in q for x in flat(tt)])
        res = loop.results
        acc = list(res[:mt * nt])
        P = list(res[mt * nt:2 * mt * nt])
        ps = list(res[2 * mt * nt:2 * mt * nt + mt])
        for i in range(mt):
            for j in range(nt):
                x = i * nt + j
                if spec.mutant == "k_skip_last":  # must-fail: the last K tile is never retired
                    continue
                acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e)) for e in range(4)],
                                    F32)
        self.acc = acc

    def _loop_kt(self, kt: Value, d: int):
        """Absolute K tile of FIFO slot d at the top of a looped trip (only for hooks that need it: no IR here)."""
        return (kt, d)

    # ------------------------------------------------------------------ LDS-staged operands (lds=1)
    def _setup_lds(self) -> None:
        """LDS stages and per-lane offsets. A tile: 16 mt rows x 128 B, row r at 128 r with its 16-byte chunk g at
        position g ^ ((r >> 1) & 7) (conflict-free ds_read_b128 of a fragment); plain B the same over the work-group
        16 nt waves columns; preshuffled B a verbatim copy of each 16-column group's 2 KiB block. Every DMA writes one
        1 KiB chunk (8 rows); wave w fills A chunks w + waves j and B chunks 2 nt w + j."""
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, nw, K = spec.mt, spec.nt, spec.waves, self.K
        lane, l16, g = self.lane, self.l16, self.g
        wm = spec.wm
        NW = nw * wm
        if self.rt and spec.unroll % spec.stages:  # rotating slots: one array, slot s at s (A + B) bytes (A, then B)
            self.lds1 = b.smem_alloc(I32, [spec.stages * (mt * wm + nt * nw) * 512], name_hint="ab_lds")
        else:  # (rt with static slots too: separate allocations, so the compiler sees a tile's reads never alias the
            #   DMAs in flight into the other slots and does not drain them before every read)
            self.ldsA = [b.smem_alloc(I32, [mt * wm * 512], name_hint=f"a_lds{i}") for i in range(spec.stages)]
            self.ldsB = [b.smem_alloc(I32, [nt * nw * 512], name_hint=f"b_lds{i}") for i in range(spec.stages)]
        self.nA_w = 2 * mt * wm // NW
        if wm > 1:  # the DMA reads the work-group's A rows (row0 is this wave's)
            a_left = self.s(b.sub(self.M, self.row_wg))
            self.a_dma_base = b.global_ptr_add(self.pa, b.mul(b.zext(self.row_wg, I64), self.k64()))
            self.a_dma_nrec = self.s(b.mul(b.select(b.cmp_gt(a_left, c(0)), a_left, c(0)), c(K)))
        lr = b.lshr(lane, c(3))  # row of the lane inside a chunk
        lk = b.land(lane, c(7))  # 16-byte position of the lane inside a 128-byte row
        self.dmaA = []
        for j in range(self.nA_w):
            ci = self.s(b.add(self.wave, c(nw * j))) if wm == 1 else self.s(b.add(self.wflat, c(NW * j)))
            row = b.add(b.mul(ci, c(8)), lr)
            gk = b.xor(lk, b.land(b.lshr(row, c(1)), c(7)))
            self.dmaA.append((self.s(b.mul(ci, c(1024))), b.add(b.mul(row, c(K)), b.mul(gk, c(16)))))
        self.colwg = self.s(b.mul(self.bn, c(16 * nt * nw)))
        self.dmaB = []
        pB = 2 * nt * nw // NW
        self.nB_w = pB
        k16 = self.mulc(K, 16)
        for j in range(pB):
            if wm == 1:
                cb = self.s(b.add(b.mul(self.wave, c(2 * nt)), c(j)))
            else:
                cb = self.s(b.add(b.mul(self.wflat, c(pB)), c(j)))
            if spec.preshuffle_b and wm == 1:
                grp = self.s(b.add(b.mul(self.wave, c(nt)), c(j // 2)))
                voff = b.add(b.add(b.mul(grp, c(k16)), c((j % 2) * 1024)), b.mul(lane, c(16)))
            elif spec.preshuffle_b:
                grp = self.s(b.lshr(cb, c(1)))
                half = self.s(b.land(cb, c(1)))
                voff = b.add(b.add(b.mul(grp, c(k16)), b.mul(half, c(1024))), b.mul(lane, c(16)))
            else:
                row = b.add(b.mul(cb, c(8)), lr)
                gk = b.xor(lk, b.land(b.lshr(row, c(1)), c(7)))
                voff = b.add(b.mul(row, c(K)), b.mul(gk, c(16)))
            self.dmaB.append((self.s(b.mul(cb, c(1024))), voff))
        rows_left = self.s(b.sub(c(self.N), self.colwg))
        self.bwg_base = b.global_ptr_add(self.pb, b.mul(b.zext(self.colwg, I64), self.k64()))
        self.bwg_nrec = self.s(b.mul(b.select(b.cmp_gt(rows_left, c(0)), rows_left, c(0)), c(K)))
        sw = b.lshr(l16, c(1))
        self.rd_row = [b.add(b.mul(l16, c(128)), b.mul(b.xor(b.add(b.mul(g, c(2)), c(h)), sw), c(16))) for h in range(2)]
        self.rd_ps = [b.add(b.add(b.mul(l16, c(16)), b.mul(g, c(512))), c(256 * h)) for h in range(2)]
        self.cnt_tile = self.nA_w + pB + mt + 1  # VMEM instructions per tile per wave (DMA + scales)

    def _dma_tile(self, kt: Value, st: int, thunks=None) -> None:
        """Issue tile kt's DMAs into slot st; with ``thunks`` (a list) the descriptors are built now and each DMA
        instruction is appended as a callable for the caller to place."""
        b, spec, c = self.b, self.spec, self.c32
        if thunks is not None:
            dma = b.async_buffer_load_lds_addr

            class _B:  # records the DMA calls instead of emitting them
                def __getattr__(_s, name):
                    return getattr(b, name)

            rec = _B()
            rec.async_buffer_load_lds_addr = lambda *a, **k: thunks.append(lambda a=a, k=k: dma(*a, **k))
            self.b = rec
            try:
                self._dma_tile(kt, st)
            finally:
                self.b = b
            return
        kbyte = self.s(b.mul(kt, c(128)))
        aux_b = CACHE_NT if spec.nt_b else 0
        if spec.lean & 1:  # whole-K descriptors (rows past M / N still out of range: the voffset alone is past them)
            boff = self.s(b.mul(kt, c(2048))) if spec.preshuffle_b else kbyte
            if not hasattr(self, "_rs1"):
                ab, an = (self.a_dma_base, self.a_dma_nrec) if spec.wm > 1 else (self.a_base, self.a_nrec)
                self._rs1 = (b.buffer_rsrc(ab, an), b.buffer_rsrc(self.bwg_base, self.bwg_nrec))
            a_rsrc, b_rsrc = self._rs1
            baseA = b.smem_addr_of(self.ldsA[st])
            for dst, voff in self.dmaA:
                b.async_buffer_load_lds_addr(a_rsrc, b.smem_ptr_add(baseA, b.zext(dst, I64)), voff, kbyte, 4, 0)
            baseB = b.smem_addr_of(self.ldsB[st])
            for dst, voff in self.dmaB:
                b.async_buffer_load_lds_addr(b_rsrc, b.smem_ptr_add(baseB, b.zext(dst, I64)), voff, boff, 4, aux_b)
            return
        if spec.wm > 1:
            a_rsrc = self._rebased(self.a_dma_base, self.a_dma_nrec, kbyte, None)
        else:
            a_rsrc = self._rebased(self.a_base, self.a_nrec, kbyte, None)
        baseA = b.smem_addr_of(self.ldsA[st])
        for dst, voff in self.dmaA:
            b.async_buffer_load_lds_addr(a_rsrc, b.smem_ptr_add(baseA, b.zext(dst, I64)), voff, c(0), 4, 0)
        boff = self.s(b.mul(kt, c(2048))) if spec.preshuffle_b else kbyte
        b_rsrc = self._rebased(self.bwg_base, self.bwg_nrec, boff, None)
        baseB = b.smem_addr_of(self.ldsB[st])
        for dst, voff in self.dmaB:
            b.async_buffer_load_lds_addr(b_rsrc, b.smem_ptr_add(baseB, b.zext(dst, I64)), voff, c(0), 4, aux_b)

    def _issue_tile(self, t: int, ktf, st: int, vm: Dict, thunks=None) -> Dict:
        """DMA tile t into slot st plus its scales; vm[t] = this wave's VMEM instructions for it (``ktf(t)`` is the
        absolute K tile, evaluated per use as the original loop did)."""
        self._dma_tile(ktf(t), st, thunks)
        if self.spec.lean & 2:
            sc = self._load_scales_grouped(t)
            vm[t] = self.nA_w + self.nB_w + self._vm_tile_extra
        else:
            sc = self._load_scales(ktf(t))
            vm[t] = self.cnt_tile
        return sc

    @staticmethod
    def _vm_after(vm: Dict, u: int) -> int:
        """VMEM instructions issued after tile u's (tiles are issued in order)."""
        return sum(n for t, n in vm.items() if t > u)

    def _load_scales_grouped(self, t: int) -> Dict:
        """lean 2: tile t's scales; every 4th tile issues dwordx4 loads covering tiles t .. t + 3."""
        b, spec, c = self.b, self.spec, self.c32
        if t % 4 == 0:
            sa4 = [b.buffer_load_vN(self.sa_rsrc, b.add(self.sa_lane[i], c(4 * t)), c(0), F32, 4) for i in range(spec.mt)]
            sb4 = b.buffer_load_vN(self.sb_rsrc, c(0), self.s(b.add(self.sb_row, c(4 * t))), F32, 4)
            self._sc4 = (sa4, sb4)
            self._vm_tile_extra = spec.mt + 1
        else:
            self._vm_tile_extra = 0
        sa4, sb4 = self._sc4
        return {"sa": [b.vec_extract(v, t % 4) for v in sa4], "sb": b.vec_extract(sb4, t % 4)}

    def _load_scales_sr(self, kt: Value) -> Dict:
        """lean 4: the tile's scale offsets as running SGPRs (+M*4 or +4 per tile for sa, +4 for sb) in soffset."""
        b, spec, c = self.b, self.spec, self.c32
        if not hasattr(self, "_sr"):
            step = self.s(b.mul(self.M, c(4))) if spec.sa_layout != "mk" else c(4)
            sa0 = self.s(b.mul(kt, step))
            sb0 = self.s(b.add(self.sb_row, b.mul(kt, c(4))))
            self._sr = [step, sa0, sb0]
        else:
            step, sa_prev, sb_prev = self._sr
            self._sr = [step, self.s(b.add(sa_prev, step)), self.s(b.add(sb_prev, c(4)))]
        _, sa_off, sb_off = self._sr
        sa = [b.vec_extract(b.buffer_load_vN(self.sa_rsrc, self.sa_lane[i], sa_off, F32, 1), 0) for i in range(spec.mt)]
        sb = b.vec_extract(b.buffer_load_vN(self.sb_rsrc, c(0), sb_off, F32, 1), 0)
        return {"sa": sa, "sb": sb}

    def _load_scales(self, kt: Value) -> Dict:
        b, spec, c = self.b, self.spec, self.c32
        if spec.lean & 4:
            return self._load_scales_sr(kt)
        sa = []
        for i in range(spec.mt):
            if spec.sa_layout == "mk":
                off = b.add(self.sa_lane[i], b.mul(kt, c(4)))
            else:
                off = b.add(self.sa_lane[i], self.s(b.mul(b.mul(kt, self.M), c(4))))
            sa.append(b.vec_extract(b.buffer_load_vN(self.sa_rsrc, off, c(0), F32, 1), 0))
        sboff = self.s(b.add(self.sb_row, b.mul(kt, c(4))))
        sb = b.vec_extract(b.buffer_load_vN(self.sb_rsrc, c(0), sboff, F32, 1), 0)
        return {"sa": sa, "sb": sb}

    def _read_frags(self, st: int):
        b, spec, c = self.b, self.spec, self.c32
        A, Bf = [], []
        for i in range(spec.mt):
            if spec.wm > 1:
                aoff = b.add(b.mul(self.wave_m, c(2048 * spec.mt)), c(2048 * i))
                h = [b.smem_load_vN(self.ldsA[st], b.lshr(b.add(self.rd_row[x], aoff), c(2)), dtype=I32, n=4)
                     for x in range(2)]
            else:
                h = [b.smem_load_vN(self.ldsA[st], b.lshr(b.add(self.rd_row[x], c(2048 * i)), c(2)), dtype=I32,
                                    n=4) for x in range(2)]
            A.append(b.vec_concat(h[0], h[1]))
        wbase = self.s(b.mul(self.wave, c(spec.nt * 2048)))
        rd = self.rd_ps if spec.preshuffle_b else self.rd_row
        for j in range(spec.nt):
            h = [b.smem_load_vN(self.ldsB[st], b.lshr(b.add(b.add(rd[x], wbase), c(2048 * j)), c(2)), dtype=I32, n=4)
                 for x in range(2)]
            Bf.append(b.vec_concat(h[0], h[1]))
        return A, Bf

    def _pp_program(self):
        """pp=1: the canonical (group 0) event program of the T tiles, waits inserted (gemm_pp8n vocabulary)."""
        from .gemm_pp8n import insert_waits
        S, T = self.spec.stages, self.T
        prog = [("dma", "t", t) for t in range(min(S, T))] + [("bar", "pro"), ("rd", "t", 0, 0)]
        for t in range(T):
            prog += [("tick", t), ("lgkm",), ("bar", "begin"), ("mfma", t), ("bar", "end")]
            if t + S < T:
                prog.append(("dma", "t", t + S))
            if t + 1 < T:
                prog.append(("rd", "t", t + 1, 0))
        return insert_waits(prog, ninst={"t": self.cnt_tile}, deps=lambda w: ["t"])

    def _pp_verify(self, prog) -> None:
        """Both groups' programs (group 1 one barrier behind) through the generic LDS hazard verifier."""
        from .gemm import _PP8
        S = self.spec.stages
        progs = {}
        for g in (0, 1):
            p, first = [], True
            for e in prog:
                if e[0] == "dma":
                    p.append(("dma", f"st{e[2] % S}", e[2], self.cnt_tile))
                elif e[0] == "rd":
                    p.append(("rd", f"st{e[2] % S}", e[2]))
                elif e[0] == "wait":
                    p.append(e)
                elif e[0] == "lgkm":
                    p.append(("lgkm",))
                elif e[0] == "bar":
                    if first and g == 1:
                        p.append(("bar", False))
                    first = False
                    p.append(("bar", e[1] == "begin"))
            if g == 0:
                p.append(("bar", False))
            p += [("wait", 0), ("lgkm",), ("bar", True)]
            progs[g] = p
        _PP8.verify_program(progs)

    def _mainloop_lds_pp(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, S = spec.mt, spec.nt, spec.stages
        NW = spec.waves * spec.wm
        prog = self._pp_program()
        self._pp_verify(prog)
        zero = b.zero_vec_f32(4)
        acc = [zero] * (mt * nt)
        P = [zero] * (mt * nt)
        ps = [b.const_f32(0.0)] * mt

        def kt_of(t):
            return self.s(b.add(self.k0, c(t))) if self.koff else c(t)

        q, vm = [], {}
        A = Bf = None
        first_bar = True
        for e in prog:
            k = e[0]
            if k == "dma":
                b.sched_barrier(0)
                q.append(self._issue_tile(e[2], kt_of, e[2] % S, vm))
            elif k == "rd":
                b.sched_barrier(0)
                A, Bf = self._read_frags(e[2] % S)
            elif k == "wait":
                if spec.mutant != "lds_nowait":
                    b.s_waitcnt(vmcnt=e[1])
            elif k == "lgkm":
                b.sched_barrier(0)
                b.s_waitcnt(lgkmcnt=0)
            elif k == "bar":
                b.sched_barrier(0)
                if first_bar:  # group 1 runs one barrier behind
                    with b.scf_if(b.cmp_ge(self.wflat, c(NW // 2))):
                        b.s_barrier_bare()
                    first_bar = False
                b.s_barrier_bare()
                b.sched_barrier(0)
            elif k == "mfma":
                t = e[1]
                sc = q.pop(0)
                scale = [b.fmul(sc["sa"][i], sc["sb"]) for i in range(mt)]
                if spec.rgroup and spec.mutant != "drop_retire" and t > 0:
                    for i in range(mt):
                        for j in range(nt):
                            x = i * nt + j
                            acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], u), ps[i], b.vec_extract(acc[x], u))
                                                 for u in range(4)], F32)
                    b.sched_barrier(0)
                for i in range(mt):
                    for j in range(nt):
                        x = i * nt + j
                        b.sched_barrier(0)
                        if spec.mutant != "drop_retire" and t > 0 and not spec.rgroup:
                            acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], u), ps[i], b.vec_extract(acc[x], u))
                                                 for u in range(4)], F32)
                        b.sched_barrier(0)
                        P[x] = b.mma("mfma_f32_16x16x128_fp8", Bf[j], A[i], zero)
                ps = scale
        with b.scf_if(b.cmp_lt(self.wflat, c(NW // 2))):  # group 0 closes the offset
            b.s_barrier_bare()
        for i in range(mt):
            for j in range(nt):
                x = i * nt + j
                if spec.mutant == "k_skip_last":
                    continue
                acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], u), ps[i], b.vec_extract(acc[x], u))
                                     for u in range(4)], F32)
        self.acc = acc

    def _mainloop_lds(self) -> None:
        if self.spec.pp:
            self._mainloop_lds_pp()
            return
        if self.spec.pf:
            self._mainloop_lds_pf()
            return
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, S, T = spec.mt, spec.nt, spec.stages, self.T
        zero = b.zero_vec_f32(4)
        acc = [zero] * (mt * nt)
        P = [zero] * (mt * nt)
        ps = [b.const_f32(0.0)] * mt

        def kt_of(t):
            return self.s(b.add(self.k0, c(t))) if self.koff else c(t)

        q = []
        vm = {}
        for t in range(min(S - 1, T)):
            b.sched_barrier(0)
            q.append(self._issue_tile(t, kt_of, t % S, vm))
        for t in range(T):
            ahead = min(t + S - 2, T - 1) - t  # tiles issued after tile t (tile t + S - 1 is not issued yet)
            b.sched_barrier(0)
            if spec.mutant != "lds_nowait":  # must-fail race control: no wait for the tile's DMAs
                nvm = self._vm_after(vm, t) if spec.lean & 2 else ahead * self.cnt_tile
                b.s_waitcnt(vmcnt=nvm, lgkmcnt=0)
            b.s_barrier_bare()
            b.sched_barrier(0)
            A, Bf = self._read_frags(t % S)
            b.sched_barrier(0)
            thunks = [] if spec.spread else None
            if t + S - 1 < T:
                q.append(self._issue_tile(t + S - 1, kt_of, (t + S - 1) % S, vm, thunks))
            b.sched_barrier(0)
            sc = q.pop(0)
            scale = [b.fmul(sc["sa"][i], sc["sb"]) for i in range(mt)]
            if spec.rgroup and spec.mutant != "drop_retire" and t > 0:
                for i in range(mt):
                    for j in range(nt):
                        x = i * nt + j
                        acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                             for e in range(4)], F32)
                b.sched_barrier(0)
            for i in range(mt):
                for j in range(nt):
                    x = i * nt + j
                    b.sched_barrier(0)
                    if spec.mutant != "drop_retire" and t > 0 and not spec.rgroup:
                        acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                             for e in range(4)], F32)
                    b.sched_barrier(0)
                    P[x] = b.mma("mfma_f32_16x16x128_fp8", Bf[j], A[i], zero)
                    if thunks:
                        b.sched_barrier(0)
                        thunks.pop(0)()
            while thunks:
                b.sched_barrier(0)
                thunks.pop(0)()
            ps = scale
        for i in range(mt):
            for j in range(nt):
                x = i * nt + j
                if spec.mutant == "k_skip_last":  # must-fail: the last K tile is never retired
                    continue
                acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e)) for e in range(4)],
                                    F32)
        self.acc = acc

    def _mainloop_lds_pf(self) -> None:
        """lds=1 with fragment prefetch: iteration t waits for tile t + 1's DMA, refills the slot of tile t - 1 (read in
        iteration t - 2) with tile t + S - 1, then issues tile t's MFMAs interleaved with the LDS reads of tile t + 1's
        fragments, so the read latency hides under the MFMAs."""
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, S, T = spec.mt, spec.nt, spec.stages, self.T
        zero = b.zero_vec_f32(4)
        acc = [zero] * (mt * nt)
        P = [zero] * (mt * nt)
        ps = [b.const_f32(0.0)] * mt

        def kt_of(t):
            return self.s(b.add(self.k0, c(t))) if self.koff else c(t)

        q = []
        vm = {}
        for t in range(min(S - 1, T)):
            b.sched_barrier(0)
            q.append(self._issue_tile(t, kt_of, t % S, vm))
        # tile 0 resident: tiles 1 .. S - 2 may still be in flight
        b.sched_barrier(0)
        b.s_waitcnt(vmcnt=self._vm_after(vm, 0) if spec.lean & 2 else (min(S - 1, T) - 1) * self.cnt_tile,
                    lgkmcnt=0)
        b.s_barrier_bare()
        b.sched_barrier(0)
        cur = self._read_frags(0)
        for t in range(T):
            b.sched_barrier(0)
            if t + 1 < T:
                issued = min(t + S - 2, T - 1)  # the last tile issued so far
                ahead = issued - (t + 1)
                if spec.mutant != "lds_nowait":
                    nvm = self._vm_after(vm, t + 1) if spec.lean & 2 else ahead * self.cnt_tile
                    b.s_waitcnt(vmcnt=nvm, lgkmcnt=0)
                else:
                    b.s_waitcnt(lgkmcnt=0)
                b.s_barrier_bare()
            b.sched_barrier(0)
            thunks = [] if spec.spread else None
            if t + S - 1 < T:
                q.append(self._issue_tile(t + S - 1, kt_of, (t + S - 1) % S, vm, thunks))
            b.sched_barrier(0)
            A, Bf = cur
            sc = q.pop(0)
            scale = [b.fmul(sc["sa"][i], sc["sb"]) for i in range(mt)]
            if spec.rgroup and spec.mutant != "drop_retire" and t > 0:
                for i in range(mt):
                    for j in range(nt):
                        x = i * nt + j
                        acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                             for e in range(4)], F32)
                b.sched_barrier(0)
            nxt = None
            for i in range(mt):
                for j in range(nt):
                    x = i * nt + j
                    b.sched_barrier(0)
                    if spec.mutant != "drop_retire" and t > 0 and not spec.rgroup:
                        acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                             for e in range(4)], F32)
                    b.sched_barrier(0)
                    P[x] = b.mma("mfma_f32_16x16x128_fp8", Bf[j], A[i], zero)
                    if x == 0 and t + 1 < T:
                        b.sched_barrier(0)
                        nxt = self._read_frags((t + 1) % S)
                    if thunks:
                        b.sched_barrier(0)
                        thunks.pop(0)()
            while thunks:
                b.sched_barrier(0)
                thunks.pop(0)()
            ps = scale
            cur = nxt
        for i in range(mt):
            for j in range(nt):
                x = i * nt + j
                if spec.mutant == "k_skip_last":  # must-fail: the last K tile is never retired
                    continue
                acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e)) for e in range(4)],
                                    F32)
        self.acc = acc

    # ------------------------------------------------------------------ lds=2: private A staging, direct B
    def _setup_lds2(self) -> None:
        """Each wave DMAs its own A tiles (16 mt rows x 128 B, swizzled as in lds=1) into a private LDS region of
        ``stages`` slots and reads its fragments back (its own vmcnt orders the DMA before the reads: no barrier)."""
        b, spec, c = self.b, self.spec, self.c32
        mt, K = spec.mt, self.K
        lane, l16, g = self.lane, self.l16, self.g
        nslots = spec.waves * spec.kw
        st_alloc = self.rt and spec.unroll % spec.stages == 0  # rt, static slots: one allocation per slot (the
        #   compiler then sees a tile's reads never alias the DMAs in flight into the other slots)
        if st_alloc:
            self.ldsA2s = [b.smem_alloc(I32, [nslots * mt * 512], name_hint=f"a_lds2_{i}") for i in range(spec.stages)]
        else:
            self.ldsA2 = b.smem_alloc(I32, [nslots * spec.stages * mt * 512], name_hint="a_lds2")
        slot = self.s(b.add(b.mul(self.kslice, c(spec.waves)), self.wave)) if spec.kw > 1 else self.wave
        self.a2_base = self.s(b.mul(slot, c((1 if st_alloc else spec.stages) * mt * 2048)))
        lr = b.lshr(lane, c(3))
        lk = b.land(lane, c(7))
        self.dmaA2 = []
        for ci in range(2 * mt):
            row = b.add(c(8 * ci), lr)
            gk = b.xor(lk, b.land(b.lshr(row, c(1)), c(7)))
            self.dmaA2.append((ci * 1024, b.add(b.mul(row, c(K)), b.mul(gk, c(16)))))
        sw = b.lshr(l16, c(1))
        self.rd_row = [b.add(b.mul(l16, c(128)), b.mul(b.xor(b.add(b.mul(g, c(2)), c(h)), sw), c(16))) for h in range(2)]
        self.cnt2 = 2 * mt + 2 * spec.nt + mt + 1  # VMEM instructions per tile (A DMA, B loads, scales)

    def _issue_tile2(self, kt: Value, st: int) -> Dict:
        """Tile ``kt`` into slot ``st``: the A DMA, the B fragment loads and the scale loads."""
        b, spec, c = self.b, self.spec, self.c32
        kbyte = self.s(b.mul(kt, c(128)))
        a_rsrc = self._rebased(self.a_base, self.a_nrec, kbyte, None)
        base = b.smem_addr_of(self.ldsA2)
        sbase = self.s(b.add(self.a2_base, c(st * spec.mt * 2048)))
        for off, voff in self.dmaA2:
            dst = b.smem_ptr_add(base, b.zext(self.s(b.add(sbase, c(off))), I64))
            b.async_buffer_load_lds_addr(a_rsrc, dst, voff, c(0), 4, 0)
        Bf = []
        boff = self.s(b.mul(kt, c(2048))) if spec.preshuffle_b else kbyte
        b_rsrc = self._rebased(self.b_base, self.b_nrec, boff, None)
        aux = CACHE_NT if spec.nt_b else 0
        for j in range(spec.nt):
            lo = b.buffer_load_vN(b_rsrc, self.b_lane[2 * j], c(0), I32, 4, coherency=aux)
            hi = b.buffer_load_vN(b_rsrc, self.b_lane[2 * j + 1], c(0), I32, 4, coherency=aux)
            Bf.append(b.vec_concat(lo, hi))
        sc = self._load_scales(kt)
        return {"B": Bf, "sa": sc["sa"], "sb": sc["sb"]}

    def _read_a2(self, st: int):
        b, spec, c = self.b, self.spec, self.c32
        A = []
        for i in range(spec.mt):
            h = [b.smem_load_vN(self.ldsA2, b.lshr(b.add(b.add(self.rd_row[x], self.a2_base),
                                                         c(st * spec.mt * 2048 + 2048 * i)), c(2)), dtype=I32, n=4)
                 for x in range(2)]
            A.append(b.vec_concat(h[0], h[1]))
        return A

    def _mainloop_lds2(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, S, T = spec.mt, spec.nt, spec.stages, self.T
        zero = b.zero_vec_f32(4)
        acc = [zero] * (mt * nt)
        P = [zero] * (mt * nt)
        ps = [b.const_f32(0.0)] * mt

        def kt_of(t):
            return self.s(b.add(self.k0, c(t))) if self.koff else c(t)

        q = []
        for t in range(min(S - 1, T)):
            b.sched_barrier(0)
            q.append(self._issue_tile2(kt_of(t), t % S))
        for t in range(T):
            ahead = min(t + S - 2, T - 1) - t
            b.sched_barrier(0)
            b.s_waitcnt(vmcnt=ahead * self.cnt2)
            b.sched_barrier(0)
            A = self._read_a2(t % S)
            b.sched_barrier(0)
            if t + S - 1 < T:
                b.s_waitcnt(lgkmcnt=0)  # this wave's reads of the slot's previous tile are done before the DMA
                b.sched_barrier(0)
                q.append(self._issue_tile2(kt_of(t + S - 1), (t + S - 1) % S))
            b.sched_barrier(0)
            tl = q.pop(0)
            scale = [b.fmul(tl["sa"][i], tl["sb"]) for i in range(mt)]
            for i in range(mt):
                for j in range(nt):
                    x = i * nt + j
                    b.sched_barrier(0)
                    if spec.mutant != "drop_retire" and t > 0:
                        acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e))
                                             for e in range(4)], F32)
                    b.sched_barrier(0)
                    P[x] = b.mma("mfma_f32_16x16x128_fp8", tl["B"][j], A[i], zero)
            ps = scale
        for i in range(mt):
            for j in range(nt):
                x = i * nt + j
                if spec.mutant == "k_skip_last":  # must-fail: the last K tile is never retired
                    continue
                acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e)) for e in range(4)],
                                    F32)
        self.acc = acc

    # ------------------------------------------------------------------ rt: runtime K loop
    def _sadd(self, x, k):
        """x + k for ints (compile time) or SGPR values (no instruction for a zero int)."""
        if isinstance(x, int) and isinstance(k, int):
            return x + k
        if isinstance(k, int) and k == 0:
            return x
        if isinstance(x, int) and x == 0:
            return k
        return self.s(self.b.add(self.c32(x), self.c32(k)))

    def _rt_cursor(self) -> Dict:
        """K offsets of the wave's first tile k0: ``kb`` (A / plain B bytes, 128 k0), ``k4`` (4 k0: B scales, mk A
        scales), ``bo`` (preshuffled B, 2048 k0), ``sa`` (km A scales, 4 M k0; a chain of +4 M per tile offset). Ints
        when k0 = 0, SGPRs otherwise."""
        b, spec, c = self.b, self.spec, self.c32
        k0 = self.k0 if self.S > 1 or self.KW > 1 else 0

        def mul(x):
            return 0 if isinstance(k0, int) else self.s(b.mul(k0, c(x)))

        cur = {"kb": mul(128), "k4": mul(4)}
        if spec.preshuffle_b:
            cur["bo"] = mul(2048)
        if spec.sa_layout != "mk":
            self.m4 = self.s(b.mul(self.M, c(4)))
            cur["sa"] = [mul(self.m4)]
            # kstride: the km chain steps kw tiles (4 M kw bytes) per wave-local tile
            self.m4s = self.m4 if self.kst == 1 else self.s(b.mul(self.M, c(4 * self.kst)))
        return cur

    def _kstep(self, key: str) -> int:
        """Bytes per wave-local tile of cursor ``key`` (kstride: kw absolute tiles; mutant kst_step: the B / mk-A scale
        cursor steps one tile)."""
        u = {"kb": 128, "bo": 2048, "k4": 4}[key]
        if key == "k4" and self.spec.mutant == "kst_step":
            return u
        return u * self.kst

    def _rt_sa(self, cur: Dict, j: int):
        ch = cur["sa"]
        while len(ch) <= j:
            ch.append(self._sadd(ch[-1], self.m4s))
        return ch[j]

    def _rt_adv(self, cur: Dict, n: int, kb: bool = True) -> Dict:
        """The cursor n tiles on (``kb=False``: not the A / B offset, the loop counter advances it)."""
        out = {"kb": self._sadd(cur["kb"], self._kstep("kb") * n) if kb else None,
               "k4": self._sadd(cur["k4"], self._kstep("k4") * n)}
        if "bo" in cur:
            out["bo"] = self._sadd(cur["bo"], self._kstep("bo") * n)
        if "sa" in cur:
            out["sa"] = [self._rt_sa(cur, n)]
        return out

    def _rt_off(self, cur: Dict, key: str, j: int):
        """Cursor offset ``key`` (kb / bo / k4) j tiles on: one s_add per (tile, key), memoised per cursor."""
        m = cur.setdefault("_m", {})
        if (key, j) not in m:
            m[(key, j)] = self._sadd(cur[key], self._kstep(key) * j)
        return m[(key, j)]

    def _rt_desc(self, cur: Dict, j: int, which: str):
        """(rsrc, soffset) of operand ``which`` ("a" / "b") of the tile at cursor offset j. Whole-K descriptors (dlean /
        lean 1) take the K offset in SOFFSET (one s_add per tile, shared by A and plain B: an offset in voffset would
        be hoisted into per-tile VGPRs); otherwise a per-tile rebased descriptor (soffset 0)."""
        spec = self.spec
        off = self._rt_off(cur, "bo" if which == "b" and spec.preshuffle_b else "kb", j)
        if spec.lds == 1:
            whole = spec.lean & 1
            if which == "a":
                base = (self.a_dma_base, self.a_dma_nrec) if spec.wm > 1 else (self.a_base, self.a_nrec)
            else:
                base = (self.bwg_base, self.bwg_nrec)
        else:
            whole = spec.dlean
            base = (self.a_base, self.a_nrec) if which == "a" else (self.b_base, self.b_nrec)
        if not whole:
            return self._rebased(base[0], base[1], self.c32(off), None), 0
        key = f"_rtw_{which}"
        if not hasattr(self, key):
            setattr(self, key, self.b.buffer_rsrc(*base))
        return getattr(self, key), off

    def _rt_loads(self, rsrc, lanes, so, aux: int = 0) -> List[Value]:
        return [self.b.buffer_load_vN(rsrc, v, self.c32(so), I32, 4, coherency=aux) for v in lanes]

    def _rt_scales(self, cur: Dict, j: int):
        """A / B scales of the tile at cursor offset j (strength-reduced SOFFSET cursors: 4 k (B, mk A; one s_add per
        tile) and the km chain 4 M k (one s_add per tile))."""
        b, spec, c = self.b, self.spec, self.c32
        if spec.scb:
            return self._rt_scales_batched(cur, j)
        k4 = self._rt_off(cur, "k4", j)
        so = k4 if spec.sa_layout == "mk" else self._rt_sa(cur, j)
        sa = [b.vec_extract(b.buffer_load_vN(self.sa_rsrc, v, c(so), F32, 1), 0) for v in self.sa_lane]
        # the B scale row in voffset (a loop-invariant VGPR; a constant voffset is rematerialised per load)
        sb = b.vec_extract(b.buffer_load_vN(self.sb_rsrc, self.sb_row, c(k4), F32, 1), 0)
        return sa, sb

    def _rt_scales_batched(self, cur: Dict, j: int):
        """scb: tile j's scale registers. Tile j % 4 == 0 (the register FIFO and unroll are multiples of 4, so j % 4 is
        the tile's position in its group of 4 everywhere: prologue, loop body, epilogue) issues one A-scale load per M
        tile (lane 16 p + r: row r, tile j + p) and one B-scale load (lane L: tile j + L % 4); tiles j + 1 .. j + 3
        carry the same registers. The tile's own scales are picked at consumption (``_rt_scale``)."""
        b, spec, c = self.b, self.spec, self.c32
        if j % 4 == 0:
            k4 = self._rt_off(cur, "k4", j)
            so = k4 if spec.sa_layout == "mk" else self._rt_sa(cur, j)
            sa = [b.vec_extract(b.buffer_load_vN(self.sa_rsrc, v, c(so), I32, 1), 0) for v in self._scb_lane]
            sb = b.vec_extract(b.buffer_load_vN(self.sb_rsrc, self._scb_sb, c(k4), F32, 1), 0)
            self._scb_cur = (sa, sb)
        return list(self._scb_cur[0]), self._scb_cur[1]

    def _scb_setup(self) -> None:
        """scb: the loop-invariant lane offsets of the batched scale loads and the ds_bpermute addresses of the 4 tile
        positions, built before the prologue (they dominate the loop and the epilogue)."""
        b, spec, c = self.b, self.spec, self.c32
        grp = b.lshr(self.lane, c(4))  # p: the tile of the group this lane's A scale belongs to
        tl = b.mul(grp, c(4 * self.kst)) if spec.sa_layout == "mk" else b.mul(grp, self.m4s)
        self._scb_lane = [b.add(v, tl) for v in self.sa_lane]
        self._scb_sb = b.add(self.sb_row, b.mul(b.land(self.lane, c(3)), c(4 * self.kst)))
        self._scb_addr = {p: b.mul(b.add(self.l16, c(16 * p)), c(4)) for p in range(4)}

    def _rt_scale(self, t: Dict) -> List[Value]:
        if self.spec.scb:  # the consumed tile's position p in its group of 4 (set by _rt_pipeline per step)
            b, c = self.b, self.c32
            p = self._scb_phase
            if self.spec.mutant == "scb_phase":  # must-fail: the next tile's scales
                p = (p + 1) % 4
            sb = b.readlane(t["sb"], c(p))
            return [b.fmul(b.bitcast(b.ds_bpermute(self._scb_addr[p], t["sa"][i]), F32), sb)
                    for i in range(self.spec.mt)]
        return [self.b.fmul(t["sa"][i], t["sb"]) for i in range(self.spec.mt)]

    def _rt_mma(self, A, Bf, scale, thunks=None) -> None:
        """Retire the previous tile's partials (scaled FMAs) and issue this tile's MFMAs with its scale products
        (``thunks``: DMA instructions interleaved one per MFMA)."""
        b, spec = self.b, self.spec
        mt, nt = spec.mt, spec.nt
        acc, P, ps = self.acc, self._P, self._ps
        retire = spec.mutant != "drop_retire"

        def ret(x, i):
            acc[x] = b.vec_pack([b.fma(b.vec_extract(P[x], e), ps[i], b.vec_extract(acc[x], e)) for e in range(4)], F32)

        if spec.rgroup and retire:
            for i in range(mt):
                for j in range(nt):
                    ret(i * nt + j, i)
            b.sched_barrier(0)
        for i in range(mt):
            for j in range(nt):
                x = i * nt + j
                b.sched_barrier(0)
                if retire and not spec.rgroup:
                    ret(x, i)
                b.sched_barrier(0)
                P[x] = b.mma("mfma_f32_16x16x128_fp8", Bf[j], A[i], self._zero)
                if thunks:
                    b.sched_barrier(0)
                    thunks.pop(0)()
        while thunks:
            b.sched_barrier(0)
            thunks.pop(0)()
        self._ps = scale

    def _rt_pipeline(self, issue_d, issue_v, tile, ring=None, nd: int = 0, nv: int = 0) -> None:
        """The runtime K loop over the wave's T tiles, two issue streams: the DMA stream (``fd`` tiles ahead, LDS
        slots, no register state; ``issue_d(cur, j, slot, thunks)``) and the register stream (``fv`` tiles ahead,
        ``fv`` dividing unroll so the carried register FIFO never moves; ``issue_v(cur, j)`` returns the tile's queue
        entry). ``cur`` is the cursor at the register stream's next tile, j a tile offset from it. A static prologue
        issues tiles 0 .. f-1 of both, loop trips of U tiles cover tiles 0 .. T-E-1 (E = max(fd, fv) rounded up to U,
        zero trips allowed; the loop counter is the cursor's A / B byte offset), a static epilogue runs the last E.
        ``tile(entry, slot, vm, step_d, step_v)`` runs the oldest tile from LDS slot ``slot`` after ``vmcnt(vm)`` (its
        DMA complete: ``vm`` from the simulated issue order, DMA then register issue per step) and calls
        ``step_d(thunks)`` (None: no DMA this step) then ``step_v()`` to issue this step's tiles; ``step_v`` comes after
        the last use of the entry's registers (each FIFO slot is reused by the tile it receives). ``ring``: the slot
        offsets of the tiles at positions 0 .. S-1 (ints when unroll is a multiple of S; otherwise carried SGPRs rotated
        by U per trip). nd / nv: VMEM instructions per issue."""
        b, spec, c = self.b, self.spec, self.c32
        mt, nt, U = spec.mt, spec.nt, spec.unroll
        fd, fv = rt_fifos(spec)
        E = rt_epilogue(spec)
        S = len(ring) if ring else 1
        dyn = bool(ring) and U % S != 0
        if spec.scb and spec.mutant != "scb_vm":  # batched scales: tile t issues its mt + 1 scale loads iff t % 4 == 0
            nv0 = nv - (mt + 1)
            vm = _rt_vmcnt(fd, fv, nd, lambda t: nv0 + (mt + 1) * (t % 4 == 0), U, E)
        else:
            vm = _rt_vmcnt(fd, fv, nd, nv, U, E)

        def slot(p, rg):
            return rg[p % S] if rg else None

        cur = self._rt_cursor()
        if spec.scb:
            self._scb_setup()
        q = []
        for j in range(max(fd, fv)):  # with a DMA stream, fenced: the vmcnt waits assume this issue order
            if j < fd:
                b.sched_barrier(0)
                issue_d(cur, j, slot(j, ring), None)
            if j < fv:
                if fd:
                    b.sched_barrier(0)
                q.append(issue_v(cur, j))
        cur = self._rt_adv(cur, fv)
        self._zero = b.zero_vec_f32(4)
        self.acc = [self._zero] * (mt * nt)
        self._P = [self._zero] * (mt * nt)
        self._ps = [b.const_f32(0.0)] * mt
        q0 = q[0]
        keys = sorted(q0)
        ckeys = [k for k in ("k4", "bo") if k in cur]

        def state():
            ent = [x for e in q for k in keys for x in (e[k] if isinstance(e[k], list) else [e[k]])]
            cv = [c(cur[k]) for k in ckeys] + ([c(cur["sa"][0])] if "sa" in cur else [])
            return self.acc + self._P + self._ps + ent + cv + ([c(r) for r in ring] if dyn else [])

        def unpack(v):
            nonlocal q, cur, ring
            n = mt * nt
            self.acc, self._P, self._ps = list(v[:n]), list(v[n:2 * n]), list(v[2 * n:2 * n + mt])
            i = 2 * n + mt
            q = []
            for _ in range(fv):
                e = {}
                for k in keys:
                    if isinstance(q0[k], list):
                        e[k] = list(v[i:i + len(q0[k])])
                        i += len(q0[k])
                    else:
                        e[k] = v[i]
                        i += 1
                q.append(e)
            cur = {k: v[i + x] for x, k in enumerate(ckeys)}
            i += len(ckeys)
            if spec.sa_layout != "mk":
                cur["sa"] = [v[i]]
                i += 1
            if dyn:
                ring = list(v[i:i + S])

        def run(p, rg, cu, d_ok, v_ok, n_vm):
            def step_d(thunks):
                issue_d(cu, fd - fv + p, slot(p + fd, rg), thunks)

            def step_v():
                if v_ok:
                    q.append(issue_v(cu, p))

            self._scb_phase = p % 4  # scb: the consumed tile's position in its group (loop / epilogue bases % 4 == 0)
            tile(q.pop(0), slot(p, rg), min(n_vm, 63), step_d if d_ok else None, step_v)

        kb0 = cur["kb"]
        kbs = self._kstep("kb")  # bytes per wave-local tile (128; kstride: 128 kw)
        ub = self.s(b.add(c(kb0), b.mul(b.sub(self.T, c(E)), c(kbs))))
        loop = b.scf_for_iter(c(kb0), ub, c(kbs * U), [(f"rq{i}", v) for i, v in enumerate(state())], iv_name="kb",
                              elide_trailing_barrier=False)
        with loop as (kb, st):
            unpack(list(st))
            cur["kb"] = kb
            for u in range(U):
                run(u, ring, cur, fd > 0, True, vm.get(("l", u), 0))
            cur = self._rt_adv(cur, U, kb=False)
            if dyn:
                ring = [ring[(k + U) % S] for k in range(S)]
            b.scf_yield(*state())
        unpack(list(loop.results))
        cur["kb"] = ub
        for e in range(E):
            run(e, ring, cur, fd > 0 and e + fd < E, e + fv < E, vm.get(("e", e), 0))
        for i in range(mt):
            for j in range(nt):
                x = i * nt + j
                if spec.mutant == "k_skip_last":  # must-fail: the last K tile is never retired
                    continue
                self.acc[x] = b.vec_pack([b.fma(b.vec_extract(self._P[x], e), self._ps[i],
                                                b.vec_extract(self.acc[x], e)) for e in range(4)], F32)

    def _perm_setup(self) -> None:
        """perm: the coalesced load offsets (lane L = 4 r + g: row r of the 16-row group, bytes 16 g and 64 + 16 g of
        the tile's 128) and the ds_bpermute address of MFMA lane r + 16 g (source lane 4 r + g; mutant perm_swap: the
        unpermuted lane, wrong fragments). Loop-invariant, built before the K loop."""
        b, spec, c = self.b, self.spec, self.c32
        K = self.K
        pr = b.lshr(self.lane, c(2))
        pk = b.mul(b.land(self.lane, c(3)), c(16))
        if spec.perm & 2:
            self.pa_lane = [b.add(b.mul(b.add(pr, c(16 * i)), c(K)), b.add(pk, c(64 * h)))
                            for i in range(spec.mt) for h in range(2)]
        if spec.perm & 1:
            self.pb_lane = [b.add(b.mul(b.add(pr, c(16 * j)), c(K)), b.add(pk, c(64 * h)))
                            for j in range(spec.nt) for h in range(2)]
        if spec.mutant == "perm_swap":
            self.p_addr = b.mul(self.lane, c(4))
        else:
            self.p_addr = b.mul(b.add(b.mul(self.l16, c(4)), self.g), c(4))

    def _perm_frag(self, lo: Value, hi: Value) -> Value:
        """perm: one fragment (8 dwords) from its two raw coalesced loads, 4 ds_bpermute each."""
        b = self.b
        halves = [b.vec_pack([b.ds_bpermute(self.p_addr, b.vec_extract(V, d)) for d in range(4)], I32)
                  for V in (lo, hi)]
        return b.vec_concat(halves[0], halves[1])

    def _rt_mainloop(self) -> None:
        """lds=0, runtime K: direct fragment loads, ``depth`` tiles in flight (the register stream)."""
        b, spec = self.b, self.spec
        aux = CACHE_NT if spec.nt_b else 0
        if spec.perm:
            self._perm_setup()

        def issue_v(cur, j):
            (a_rs, aso), (b_rs, bso) = self._rt_desc(cur, j, "a"), self._rt_desc(cur, j, "b")
            if spec.perm & 2:  # raw coalesced A loads (2 per M tile), permuted at consumption
                A = self._rt_loads(a_rs, self.pa_lane, aso)
            else:
                lo_hi = self._rt_loads(a_rs, self.a_lane, aso)
                A = [b.vec_concat(lo_hi[2 * i], lo_hi[2 * i + 1]) for i in range(spec.mt)]
            if spec.bline:  # raw whole-line loads, 2 per N tile (regrouped for _consume)
                Bf = self._rt_loads(b_rs, [v for j_ in range(spec.nt) for v in self.bl_lane[j_]], bso, aux)
            elif spec.perm & 1:  # raw coalesced B loads (2 per N tile), permuted at consumption
                Bf = self._rt_loads(b_rs, self.pb_lane, bso, aux)
            else:
                lo_hi = self._rt_loads(b_rs, self.b_lane, bso, aux)
                Bf = [b.vec_concat(lo_hi[2 * j_], lo_hi[2 * j_ + 1]) for j_ in range(spec.nt)]
            sa, sb = self._rt_scales(cur, j)
            return {"A": A, "B": Bf, "sa": sa, "sb": sb}

        def tile(t, _slot, _vm, _step_d, step_v):
            if spec.bline:
                t = dict(t, B=[t["B"][2 * j_:2 * j_ + 2] for j_ in range(spec.nt)])
            if spec.perm & 2:
                t = dict(t, A=[self._perm_frag(t["A"][2 * i], t["A"][2 * i + 1]) for i in range(spec.mt)])
            if spec.perm & 1:
                t = dict(t, B=[self._perm_frag(t["B"][2 * j_], t["B"][2 * j_ + 1]) for j_ in range(spec.nt)])
            t = self._consume(t)
            self._rt_mma(t["A"], t["B"], self._rt_scale(t))
            b.sched_barrier(0)
            step_v()

        self._rt_pipeline(None, issue_v, tile)

    def _rt_mainloop_lds2(self) -> None:
        """lds=2, runtime K: per-wave A staging (DMA stream, slots rotating with the tile), direct B and the scales
        (register stream). Static slots (unroll a multiple of stages) have their own allocations; rotating slots share
        one array, and the compiler then drains every DMA in flight before a tile's reads (prefer unroll a multiple
        of stages)."""
        b, spec, c = self.b, self.spec, self.c32
        S, mt = spec.stages, spec.mt
        sz = mt * 2048
        aux = CACHE_NT if spec.nt_b else 0
        if spec.unroll % S == 0:
            ring = list(range(S))  # static: slot index (its own allocation, the wave's region at a2_base)
        else:
            ring = [self._sadd(self.a2_base, k * sz) for k in range(S)]  # carried: byte offset in the one array

        def arr(so):
            return self.ldsA2s[so] if isinstance(so, int) else self.ldsA2

        def issue_d(cur, j, so, _thunks):
            a_rs, aso = self._rt_desc(cur, j, "a")
            lds = b.smem_addr_of(arr(so))
            bv_ = self.a2_base if isinstance(so, int) else so
            for off, voff in self.dmaA2:
                dst = b.smem_ptr_add(lds, b.zext(self._sadd(bv_, off), I64))
                b.async_buffer_load_lds_addr(a_rs, dst, voff, c(aso), 4, 0)

        def issue_v(cur, j):
            b_rs, bso = self._rt_desc(cur, j, "b")
            lo_hi = self._rt_loads(b_rs, self.b_lane, bso, aux)
            Bf = [b.vec_concat(lo_hi[2 * j_], lo_hi[2 * j_ + 1]) for j_ in range(spec.nt)]
            sa, sb = self._rt_scales(cur, j)
            return {"B": Bf, "sa": sa, "sb": sb}

        # dword read indices: the slot / M-tile constant added after the shift folds into the ds_read offset
        rd4 = [b.lshr(b.add(r, self.a2_base), c(2)) if isinstance(ring[0], int) else b.lshr(r, c(2))
               for r in self.rd_row]

        def read(so):
            v = rd4 if isinstance(so, int) else [b.add(r, self.s(b.lshr(so, c(2)))) for r in rd4]
            return [b.vec_concat(*[b.smem_load_vN(arr(so), b.add(v[x], c(512 * i)), dtype=I32, n=4)
                                   for x in range(2)]) for i in range(mt)]

        def tile(t, so, vm, step_d, step_v):
            b.sched_barrier(0)
            b.s_waitcnt(vmcnt=vm)
            b.sched_barrier(0)
            A = read(so)
            b.sched_barrier(0)
            if step_d:
                b.s_waitcnt(lgkmcnt=0)  # this wave's reads of the slot's previous tile are done before the DMA
                b.sched_barrier(0)
                step_d(None)
                b.sched_barrier(0)
            self._rt_mma(A, t["B"], self._rt_scale(t))
            b.sched_barrier(0)
            step_v()

        self._rt_pipeline(issue_d, issue_v, tile, ring, nd=2 * mt, nv=2 * spec.nt + mt + 1)

    def _rt_mainloop_lds(self) -> None:
        """lds=1, runtime K: work-group DMA staging (DMA stream: wm, lean 1, spread), the scales (register stream),
        rgroup. Static slots (unroll a multiple of stages): the per-slot A / B allocations of the compile-time kernel;
        rotating slots: slot s of one LDS array at s (A + B) bytes (the compiler then cannot separate the slots and
        waits for every DMA in flight before a tile's reads: prefer unroll a multiple of stages)."""
        b, spec, c = self.b, self.spec, self.c32
        S, mt, nt = spec.stages, spec.mt, spec.nt
        sa_bytes = mt * spec.wm * 2048
        sz = sa_bytes + nt * spec.waves * 2048
        aux_b = CACHE_NT if spec.nt_b else 0
        ring = list(range(S)) if spec.unroll % S == 0 else [c(k * sz) for k in range(S)]  # slot index | byte offset
        # loop-invariant read bases (A: + this wave's M rows; B: + this wave's columns, past the slot's A part)
        # (dword indices: a slot / tile constant added after the shift folds into the ds_read offset)
        rdA = [b.lshr(b.add(r, b.mul(self.wave_m, c(2048 * mt))) if spec.wm > 1 else r, c(2)) for r in self.rd_row]
        wbase = self.s(b.mul(self.wave, c(nt * 2048)))
        rdB = [b.lshr(b.add(r, wbase), c(2)) for r in (self.rd_ps if spec.preshuffle_b else self.rd_row)]
        dmaB = [(self.s(b.add(dst, c(sa_bytes))), voff) for dst, voff in self.dmaB] if spec.unroll % S else None

        def reads(so):
            """The tile's A and B fragments from slot so (a static slot index, or a carried byte offset)."""
            if isinstance(so, int):
                la, lb, va, vb, ca, cb = self.ldsA[so], self.ldsB[so], rdA, rdB, 0, 0
            else:
                so4 = self.s(b.lshr(so, c(2)))
                la, lb, ca, cb = self.lds1, self.lds1, 0, sa_bytes
                va, vb = [b.add(r, so4) for r in rdA], [b.add(r, so4) for r in rdB]
            A = [b.vec_concat(*[b.smem_load_vN(la, b.add(va[x], c((ca + 2048 * i) // 4)), dtype=I32, n=4)
                                for x in range(2)]) for i in range(mt)]
            Bf = [b.vec_concat(*[b.smem_load_vN(lb, b.add(vb[x], c((cb + 2048 * j) // 4)), dtype=I32, n=4)
                                 for x in range(2)]) for j in range(nt)]
            return A, Bf

        def issue_d(cur, j, so, thunks):
            (a_rs, aso), (b_rs, bso) = self._rt_desc(cur, j, "a"), self._rt_desc(cur, j, "b")

            def dma(*a):
                if thunks is None:
                    b.async_buffer_load_lds_addr(*a)
                else:
                    thunks.append(lambda a=a: b.async_buffer_load_lds_addr(*a))

            if isinstance(so, int):  # static slot: its own allocations
                la, lb = b.smem_addr_of(self.ldsA[so]), b.smem_addr_of(self.ldsB[so])
                da, db = [(dst, v) for dst, v in self.dmaA], [(dst, v) for dst, v in self.dmaB]
            else:
                la = lb = b.smem_addr_of(self.lds1)
                da = [(self._sadd(dst, so), v) for dst, v in self.dmaA]
                db = [(self._sadd(dst, so), v) for dst, v in dmaB]
            for dst, voff in da:
                dma(a_rs, b.smem_ptr_add(la, b.zext(dst, I64)), voff, c(aso), 4, 0)
            for dst, voff in db:
                dma(b_rs, b.smem_ptr_add(lb, b.zext(dst, I64)), voff, c(bso), 4, aux_b)

        def issue_v(cur, j):
            sa, sb = self._rt_scales(cur, j)
            return {"sa": sa, "sb": sb}

        def tile(t, so, vm, step_d, step_v):
            b.sched_barrier(0)
            if spec.mutant != "lds_nowait":  # must-fail race control: no wait for the tile's DMAs
                b.s_waitcnt(vmcnt=vm, lgkmcnt=0)
            b.s_barrier_bare()
            b.sched_barrier(0)
            A, Bf = reads(so)
            scale = self._rt_scale(t)
            b.sched_barrier(0)
            thunks = [] if spec.spread else None
            if step_d:
                step_d(thunks)
            b.sched_barrier(0)
            self._rt_mma(A, Bf, scale, thunks)
            b.sched_barrier(0)
            step_v()  # after the (interleaved) DMAs: the issue order the vmcnt simulation assumes

        self._rt_pipeline(issue_d, issue_v, tile, ring, nd=self.nA_w + self.nB_w, nv=mt + 1)

    # ------------------------------------------------------------------ epilogue
    def _kw_reduce(self, part: str = "all") -> None:
        """kw > 1: every wave writes its fp32 partials (lane-native order) to LDS; after a barrier the K-slice-0 wave of
        each column block sums the kw partials in K-slice order (deterministic) into its accumulators. ``part``
        (kwr bit 1): "write" (the writes and the barrier) / "sum" (the reads and sums, in the K-slice-0 branch)."""
        b, spec, c = self.b, self.spec, self.c32
        nacc = spec.mt * spec.nt
        nw, kw = spec.waves, spec.kw
        if part != "sum":
            lds = b.smem_alloc(F32, [nw * kw * nacc * 256], name_hint="kwred")
            self._kw_lds = lds
            # every wave is past its K loop before any partial lands in LDS (the compiler may alias this buffer with
            # the K loop's LDS stages, which slower waves of the work-group still use); kwr bit 2 (lds=0: no such
            # buffer): no barrier here
            if not spec.kwr & 2:
                b.s_waitcnt(vmcnt=0, lgkmcnt=0)
                b.s_barrier_bare()
            slot = self.s(b.add(b.mul(self.kslice, c(nw)), self.wave))
            lane4 = b.mul(self.lane, c(4))
            for x in range(nacc):
                idx = b.add(lane4, self.s(b.mul(b.add(b.mul(slot, c(nacc)), c(x)), c(256))))
                b.smem_store_vN(lds, [idx], self.acc[x], 4)
            b.s_waitcnt(lgkmcnt=0)
            b.s_barrier_bare()
            if part == "write":
                return
        else:
            lane4 = b.mul(self.lane, c(4))
        lds = self._kw_lds
        order = list(range(kw))[::-1] if spec.mutant == "sk_order" else list(range(kw))
        for x in range(nacc):
            tot = None
            for ks in order:
                if ks == 0:
                    v = self.acc[x]
                else:
                    idx = b.add(lane4, self.s(b.mul(b.add(b.mul(b.add(c(ks * nw), self.wave), c(nacc)), c(x)), c(256))))
                    v = b.smem_load_vN(lds, idx, dtype=F32, n=4)
                tot = v if tot is None else b.vec_pack(
                    [b.fadd(b.vec_extract(tot, e), b.vec_extract(v, e)) for e in range(4)], F32)
            self.acc[x] = tot

    def _store_cepi(self) -> None:
        """cepi: every wave writes its bf16 C (4 columns of one row per lane per 16 x 16 tile) into a row-major LDS
        tile, then the work-group stores whole rows: TN columns = TN / 8 lanes x 16 bytes, 64 lanes cover 512 / TN
        rows per dwordx4 store (full 128-byte lines)."""
        b, spec, c = self.b, self.spec, self.c32
        N = self.N
        TM, TN = 16 * spec.mt * spec.wm, 16 * spec.nt * spec.waves
        pitch = TN * 2 + 16
        lds = b.smem_alloc(I32, [TM * pitch // 4], name_hint="c_lds")
        b.s_waitcnt(vmcnt=0, lgkmcnt=0)
        b.s_barrier_bare()  # every wave is past its last LDS read of the stages (the C tile aliases them)
        rbase = b.mul(self.wave_m, c(16 * spec.mt)) if spec.wm > 1 else c(0)
        cbase = b.mul(self.wave, c(16 * spec.nt))
        for i in range(spec.mt):
            r = b.add(b.add(rbase, self.l16), c(16 * i))
            for j in range(spec.nt):
                col = b.add(b.add(cbase, c(16 * j)), b.mul(self.g, c(4)))
                h = b.vec_bitcast(b.vec_cast_f32_to(self.acc[i * spec.nt + j], self.out_t), VectorType(I32, 2))
                b.smem_store_vN(lds, [b.lshr(b.add(b.mul(r, c(pitch)), b.mul(col, c(2))), c(2))], h, 2)
        b.s_waitcnt(lgkmcnt=0)
        b.s_barrier_bare()
        lanes_per_row = TN // 8
        rows_per_inst = 64 // lanes_per_row
        nw = spec.waves * spec.wm
        tid = b.thread_id_x()
        lr = b.div(tid, c(lanes_per_row))
        lc = b.mul(b.mod(tid, c(lanes_per_row)), c(8))  # 8 bf16 per lane
        row_wg = self.row_wg if spec.wm > 1 else self.row0
        colwg = self.s(b.mul(self.bn, c(TN)))
        cp = CACHE_NT if spec.nt_c else 0
        for it in range(TM // (rows_per_inst * nw)):
            r = b.add(lr, c(it * rows_per_inst * nw))
            v = b.smem_load_vN(lds, b.lshr(b.add(b.mul(r, c(pitch)), b.mul(lc, c(2))), c(2)), dtype=I32, n=4)
            grow = b.add(row_wg, r)
            gcol = b.add(colwg, lc)
            off = b.mul(b.add(b.mul(grow, c(N)), gcol), c(2))
            if self.rtn or N % TN:
                off = b.select(b.cmp_lt(gcol, c(N)), off, c(0x7FFFFFF0))
            if cp:
                b._op("tile.buffer_store_vN", [self.c_rsrc, off, c(0), v], attrs={"cachepolicy": cp})
            else:
                b.buffer_store_vN(self.c_rsrc, off, c(0), v)

    def _store(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        if spec.cepi:
            self._store_cepi()
            return
        N = self.N
        cp = CACHE_NT if spec.nt_c else 0
        for i in range(spec.mt):
            row = b.add(b.add(self.row0, self.l16), c(16 * i))
            for j in range(spec.nt):
                col = b.add(b.add(self.col0, c(16 * j)), b.mul(self.g, c(4)))
                off = b.mul(b.add(b.mul(row, c(N)), col), c(2))
                if self.rtn or N % (16 * spec.nt * spec.waves):  # N tail: columns past N would land in the next row
                    off = b.select(b.cmp_lt(col, c(N)), off, c(0x7FFFFFF0))
                h = b.vec_cast_f32_to(self.acc[i * spec.nt + j], self.out_t)
                if cp:
                    if self.out_t is BF16:
                        b.buffer_store_vN_bf16(self.c_rsrc, off, c(0), h, 2, cachepolicy=cp)
                    else:
                        b.buffer_store_vN_f16(self.c_rsrc, off, c(0), h, 2, cachepolicy=cp)
                else:
                    b.buffer_store_vN(self.c_rsrc, off, c(0), b.vec_bitcast(h, VectorType(I32, 2)))

    def _fixup(self) -> None:
        """Per wave: store the fp32 partial (lane-native order), release, count; the wave that sees the count at
        64 (S - 1) is the last of its block's S waves: it acquires, sums the S partials in split order, stores C and
        resets the counter (self-resetting, deterministic)."""
        b, spec, c = self.b, self.spec, self.c32
        nacc = spec.mt * spec.nt
        per = nacc * 1024
        if spec.wm > 1:
            wblk = self.s(b.add(b.mul(self.blk, c(spec.waves * spec.wm)), self.wflat))
        else:
            wblk = self.s(b.add(b.mul(self.blk, c(spec.waves)), self.wave))
        base = b.mul(b.zext(wblk, I64), b.const_i64(self.S * per))
        rsrc = b.buffer_rsrc(b.global_ptr_add(self.p_ws, base), c(self.S * per))
        voff = b.mul(self.lane, c(16))
        my = self.s(b.mul(self.split, c(per)))
        cp = 16 if spec.skx & 1 else CP_WT  # skx bit 1: agent-scope (sc1) partials
        for x in range(nacc):  # write-through partials (sc0 sc1): no L2 write-back fence needed
            b._op("tile.buffer_store_vN", [rsrc, voff, self.s(b.add(my, c(x * 1024))), self.acc[x]],
                  attrs={"cachepolicy": cp})
        b.s_waitcnt(vmcnt=0)
        # lane 0 adds 1, the other lanes 0: lane 0's old value is the count before this wave's arrival
        inc = b.select(b.cmp_eq(self.lane, c(0)), c(1), c(0))
        cidx = self.s(b.mul(wblk, c(32))) if spec.skx & 8 else wblk  # skx bit 8: one counter per 128-byte line
        old = b.global_atomic_add(self.p_cnt, cidx, inc, ordering="monotonic")
        old0 = self.s(b.readfirstlane(old))
        last = b.cmp_eq(old0, c(self.S - 1))
        with b.scf_if(last):
            order = list(range(self.S))[::-1] if spec.mutant == "sk_order" else list(range(self.S))
            if spec.skx & 6:
                self._fixup_fold_x(rsrc, voff, per, nacc, order, cp)
            for x in range(0 if spec.skx & 6 else nacc):  # (skx bits 2 / 4: folded above)
                tot = None
                for s2 in order:
                    v = b._op("tile.buffer_load_vN", [rsrc, voff, c(s2 * per + x * 1024)], [VectorType(F32, 4)],
                              attrs={"dwords": 4, "elem_type": "f32", "aux": cp}).result
                    mine = b.cmp_eq(self.split, c(s2))
                    v = b.vec_pack([b.select(mine, b.vec_extract(self.acc[x], e), b.vec_extract(v, e))
                                    for e in range(4)], F32)
                    tot = v if tot is None else b.vec_pack(
                        [b.fadd(b.vec_extract(tot, e), b.vec_extract(v, e)) for e in range(4)], F32)
                self.acc[x] = tot
            self._store()
            if spec.mutant != "sk_noreset":
                with b.scf_if(b.cmp_eq(self.lane, c(0))):
                    b.global_store(self.p_cnt, cidx, c(0), align=4)

    def _fixup_fold_x(self, rsrc: Value, voff: Value, per: int, nacc: int, order: List[int], cp: int) -> None:
        """skx bits 2 / 4: the fold of ``_fixup`` (same values, same split-order sums, own partial from registers).
        Bit 2: a group's partial loads (at most 16) issued before its fold arithmetic; bit 4: the own slot not loaded
        (out-of-range voffset)."""
        b, spec, c = self.b, self.spec, self.c32
        if spec.skx & 4:
            vo = {s2: b.select(b.cmp_eq(self.split, c(s2)), c(0x7FFFFFF0), voff) for s2 in order}
        else:
            vo = {s2: voff for s2 in order}
        bulk = spec.skx & 2
        grp = max(1, 16 // self.S) if bulk else 1
        for x0 in range(0, nacc, grp):
            xs = list(range(x0, min(nacc, x0 + grp)))
            if bulk:
                b.sched_barrier(0)
            ld = {(x, s2): b._op("tile.buffer_load_vN", [rsrc, vo[s2], c(s2 * per + x * 1024)], [VectorType(F32, 4)],
                                 attrs={"dwords": 4, "elem_type": "f32", "aux": cp}).result
                  for x in xs for s2 in order}
            if bulk:
                b.sched_barrier(0)
            for x in xs:
                tot = None
                for s2 in order:
                    mine = b.cmp_eq(self.split, c(s2))
                    v = b.vec_pack([b.select(mine, b.vec_extract(self.acc[x], e), b.vec_extract(ld[(x, s2)], e))
                                    for e in range(4)], F32)
                    tot = v if tot is None else b.vec_pack(
                        [b.fadd(b.vec_extract(tot, e), b.vec_extract(v, e)) for e in range(4)], F32)
                self.acc[x] = tot
