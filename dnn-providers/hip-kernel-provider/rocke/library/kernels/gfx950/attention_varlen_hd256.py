"""Causal varlen (THD) self-attention forward for gfx950: bf16, head dim 256, GQA, LSE output.

    out[t, h] = softmax_j(scale * q[t, h] . k[j, h // G]) @ v[j, h // G],  j in t's document, j <= t
    lse[h, t] = log(sum_j exp(scale * q[t, h] . k[j, h // G]))

q [T, Hq, 256], k / v [T, Hkv, 256], out [T, Hq, 256] bf16; lse [Hq, T] fp32; int32 cu_seqlens [docs + 1].

Geometry (two-group ping-pong, two waves per SIMD):
- A work-group is 8 waves and owns 256 query rows of one KV head (row = token * G + q head of the group, so one
  K / V tile feeds all G q heads); wave w owns rows 32 w .. 32 w + 31. Group 0 = waves 0-3, group 1 = waves 4-7;
  wave w and w + 4 share SIMD w % 4.
- Per 64-key tile a wave runs phase M = PV(previous tile) then QK(this tile) (64 MFMAs 32x32x16, LDS operand reads
  issued a fixed number of MFMAs ahead) and phase V = mask, max, lazy rescale (scalar multiplies), exp2, row-sum
  partials, P packed to bf16. One barrier after each phase; the groups run one phase apart (skew), so on every SIMD
  one wave's softmax issues beside the other wave's MFMA burst.
- K(t) sits in LDS buffer t % 2, V(t) in buffer t % 2; in phase V(t) group g loads its half of K(t + 1 + g) and of
  V(t + g) (buffer_load ... lds) and retires it before that phase's barrier. 12 of a wave's 16 Q fragments stay in
  VGPRs, 4 are parked in LDS.

Item streaming (the structural change over a per-item walk): a work-group's items (256-row blocks) form one tile
stream. The tile counter, the LDS rings and the skew run on across items: the first M phase of item b does the PV of
item a's last tile and the QK of b's first tile, item a's O is normalised and stored in b's first V phase, b's Q is
loaded in a's last V phase, and K / V DMAs of the next item's tiles go out in the current item's last phases. There
is no per-item head / tail barrier, no zero PV and no repaid skew per item. Items are scheduled statically (snake
order over a heaviest-first enumeration), so no ticket atomics are needed.

Every structural choice is a spec field (a knob); defaults are the current best.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

from rocke.core.ir import BF16, F32, I1, I8, I32, I64, IRBuilder, KernelDef, PtrType, Value, VectorType

D = 256
WAVE = 64
WAVES = 8
GW = 4
THREADS = WAVES * WAVE
ROWS = 32
BM = WAVES * ROWS
BN = 64
KV_BLOCKS = BN // 32
QK_STEPS = D // 16
PV_STEPS = BN // 16
D_CHUNKS = D // 32
ROW_BYTES = D * 2
DMA_STEPS = BN * ROW_BYTES // (THREADS * 16)
NEG = -1.0e30
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DMA_SHIFT = 4096
MASK_UNIT = 2.0**101

K_QUAD = 4 * ROW_BYTES
K_TILE = BN * ROW_BYTES
V_TILE = BN * ROW_BYTES
K_OFF = 0
V_OFF = 2 * K_TILE
QP_OFF = V_OFF + 2 * V_TILE
SCAN_BYTES = 4 * 64 * 4  # lo, hi, cum, nrb per lane (scan_lds)
WAVE_DOCS = 64  # documents held one per lane (the scan); more need the binary-search path (not built)

V16F = VectorType(F32, 16)
V8BF = VectorType(BF16, 8)
V4BF = VectorType(BF16, 4)
V4I = VectorType(I32, 4)
V8I = VectorType(I32, 8)
V4F = VectorType(F32, 4)


@dataclass(frozen=True)
class VarlenHd256Spec:
    """Problem: q heads / KV heads. Every other field is a knob (default = current best)."""

    hq: int = 24
    hkv: int = 4
    park: Tuple[int, ...] = (3, 7, 11, 15)  # Q k-steps parked in LDS
    ahead: int = 4  # LDS operand reads issued this many MFMAs ahead of their MFMA
    start: int = 2  # reads issued before a phase's first MFMA; then two per MFMA until `ahead` ahead
    l_parts: int = 4  # row-sum partials per lane (each takes a pinned tree sum per tile)
    tau: float = 0.0  # lazy-rescale threshold, log2 units (0 = exact rescale)
    l_min: float = 16.0  # with tau > 0: rows whose sum is below this rescale exactly
    skew: bool = True  # groups one phase apart (False = lockstep control)
    schedule: str = "snake"  # item order over work-groups: "snake" | "rr" (static) | "dynamic" (atomic ticket queue)
    setprio: bool = True  # s_setprio 1 in M, 0 in V
    q_early: bool = True  # next item's Q loads in the previous item's last V phase (False: in its first M phase)
    waves_per_eu: int = 2
    if_form: str = "ifelse"  # value-carrying branches: "ifelse" (scf.if_else results) | "loop01" (0/1-trip scf.for)
    q_wait: str = "all"  # end of the last V phase of an item: "all" (vmcnt 0) | "dma" (next item's Q loads stay in flight)
    pre: int = 0  # V fragments of the next PV read at the end of the V phase (keys 32..63 only: race-free)
    pv_order: Tuple[int, ...] = ()  # PV k-step order; () = (0, 1, 2, 3), or (2, 3, 0, 1) when pre > 0
    # diagnostic energy ablations (wrong results; timing / power attribution only): "noexp", "nodma", "nokread",
    # "novread", "nosoftmax"
    diag: Tuple[str, ...] = ()
    pin_toggles: bool = False  # LDS ring-buffer base toggles pinned in the V phase (not at the M phase head)
    llvm_opts: Tuple[str, ...] = ()  # extra LLVM codegen options, e.g. ("-disable-lsr",) (each passed via -mllvm)
    lds_bytes: bool = True  # LDS indexed in bytes (an i8 allocation): no per-tile element-to-byte shifts
    trel_late: bool = False  # lane token offset computed in the (diagonal-only) mask branch, not held across the walk
    dma_lane_late: bool = False  # per-lane DMA offsets recomputed in each V phase, not held across the walk
    rescale_lanes: str = "all"  # "all": every lane multiplies; "exec": only lanes whose row max moved (EXEC-masked)
    peel_last: bool = False  # an item's last tile as a separate body after the tile loop (static next-Q handling)
    q_in_m: bool = False  # with peel_last: next item's VGPR Q loads in the last M phase, after each fragment's last use
    order: str = "doc"  # item enumeration: "doc" (c6: per document heaviest first) | "global" (row block descending
    #                     over all documents: the snake schedule then balances ragged packs)
    carry_desc: bool = False  # next items' descriptors carried across items (one locate per item instead of three)
    dma_fast: bool = True
    dma_split: int = 0  # V-phase DMA placement: 0 all at the start; 1 K at the start, V after the rescale; 2 V after exps  # tiles whose K / V DMAs stay inside the current item take a short SALU path
    vec_pin: str = "whole"  # pins of vector values: "whole" (one asm) | "elem" (per element) | "none"
    slp: bool = False  # LLVM SLP vectorizer (on: scalar rescale multiplies become packed f32, which stall beside MFMAs)
    dyn_ahead: int = 5  # dynamic: item k claims item k + dyn_ahead (3..6; deeper hides the claim, shallower balances)
    dyn_first: str = "claim"  # dynamic: items 1..dyn_ahead - 1 by "claim" (tickets) or "static" (snake ranks, no atomics)
    scan_lds: bool = False  # the per-lane document table kept in LDS (re-read at each locate) instead of 4-5 VGPRs
    kv_cache: str = "all"  # K / V LDS-DMA cache policy: all | global (sc0) | stream (nt) | nt (sc0 + nt)
    q_cache: str = "all"  # Q loads' cache policy (Q is read once per item)
    dma_spread: int = 0  # with dma_m0 (stream=False): group 0's DMAs one per this many MFMAs instead of a burst
    pro_fast: bool = False  # stream=False: no prologue V-buffer zeroing (each item head zeroes it); scan starts at once
    ns_head_early: bool = False  # stream=False: next item's head (K(0), Q, V1 zero) issued before this item's O stores
    ns_qpre: bool = False  # stream=False, static schedule: next item's Q loaded under the PV tail (ASM's boundary)
    vd_max3: bool = False  # mfma=16: tile row maxima by 3-input max trees (fewer VALU VGPR reads)
    o_stage: bool = False  # mfma=16 (not m16_tiled), stream=False: O stored as whole rows through LDS
    diag_skip: bool = False  # mfma=16, stream=False: skip the MFMAs of key blocks fully masked for the wave's rows
    rd_unit: bool = False  # mfma=16: LDS reads issued one instruction per MFMA slot, 2 ahead MFMAs ahead
    rd_mid: bool = False  # mfma=16: LDS prefetch reads between the two MFMAs of a fragment (not before the pair)
    m16_tiled: bool = False  # mfma=16: K / V tiles in MFMA-read order in LDS (conflict-free reads, no pad)
    mfma: int = 32  # MFMA atom: 32 (32x32x16 bf16, c6's body) or 16 (16x16x32 bf16: ~9 % less energy per FLOP)
    stream: bool = True  # items streamed (no per-item head / tail); False: c6's per-item walk (dynamic: one item ahead)
    fin_first: bool = False  # an item's first V phase stores the previous item's O before issuing its DMAs
    dma_m0: int = -1  # >= 0: group 0's DMAs issued in its M phase after this MFMA (0..63; group 1 keeps the V phase)
    peel_first: bool = False  # an item's first tile (previous item's store, softmax restart, dynamic mailbox store) as a
    #                           separate body before the tile loop: the loop body has no first-tile branches
    dma_fold: bool = False  # the wave's K / V DMA row offsets folded into the lane offsets (VGPR, set once): per-tile
    #                         soffsets are the tile offset plus constants (fewer SALU per DMA)
    hi_reg: bool = False  # documents' end offsets held in a VGPR across the walk (else read from the next lane's start)
    band: int = 16  # order "band": row-block bands of this many blocks, heaviest band first, documents in order inside
    xcdq: bool = False  # dynamic: per-XCD queues (work-group p on XCD p % 8 serves KV heads = p mod Q, Q = gcd(hkv, 8))
    order_gmax: int = 1  # order gsel: the largest G that takes the global order
    causal: bool = True  # False: every row attends its whole document (aiter's non-causal varlen pair)
    g_rt: bool = False  # G = Hq / Hkv, its division magic and the XCD-queue split as kernel arguments (one binary)
    xcd_tail: int = 2  # with xcdq: sixteenths of each queue moved to one shared tail queue (steal / balance)
    # v3 levers (all default-off: knob-off build is byte-identical to v2)
    fast_lane_math: bool = False  # mfma=16: unsigned shifts/masks and mask-and instead of signed div/mod/mul on lane_id
    dma_base_hoist: bool = False  # mfma=16 (slab): hoist per-wave DMA row bases + DMA_SHIFT + 2-row step (frees SGPRs)
    qk_mid: int = 0  # mfma=16, rd_unit: 0 off; 1 QK ds_read_b128 between MFMA0/MFMA1 (3-slot); 2 same (4-slot)
    wait_batch: int = 0  # mfma=16, rd_unit: 0 auto; 1 batch PV lgkmcnt/2 pairs; 2 batch QK; 3 batch both
    exp_batch: int = 0  # mfma=16: 0 interleaved fma/exp; 8 or 16 batch fma before exp2 in chunks
    soft_clean: bool = False  # mfma=16: wave_any(grow), skip l_min<=0 cmp/select, interleave rb0/rb1 xmax
    xcdq_max_q: int = 8  # xcdq+g_rt: cap active XCD queue count Qn (2, 4, 8)
    xcdq_min_tiles: int = 0  # xcdq+g_rt: fall back to Qn=1 when max doc tiles < threshold (0 = off)
    xcdq_rag_off: bool = False  # xcdq+g_rt: fall back to Qn=1 on non-uniform (ragged) packs
    xcdq_skew_off: bool = False  # xcdq+g_rt: fall back to Qn=1 only when 1 doc holds >50% of a multi-doc pack
    pre_v: int = 0  # mfma=16, stream=False, rd_unit, skew: pre-read V(ks=1, db=0..pre_v-1) before V->M barrier
    tau_rt: bool = False  # runtime float32 tau kernarg (0.0 = exact rescale, 2.0 / 3.0 = lazy rescale) in one binary

    @property
    def g(self) -> int:
        return self.hq // self.hkv

    def kernel_name(self) -> str:
        m = "_causal" if self.causal else ""
        return f"rocke_fmha_fwd_varlen_hd256_bf16{m}_grt" if self.g_rt else f"rocke_fmha_fwd_varlen_hd256_bf16{m}_g{self.g}"


def validate_spec(spec: VarlenHd256Spec) -> Tuple[bool, str]:
    if spec.hkv <= 0 or spec.hq % spec.hkv:
        return False, "hq must be a multiple of hkv"
    if any(not 0 <= p < QK_STEPS for p in spec.park) or len(set(spec.park)) != len(spec.park):
        return False, "park entries must be distinct k-steps 0..15"
    if len(spec.park) * WAVES * WAVE * 16 > 160 * 1024 - QP_OFF:
        return False, "parked Q does not fit LDS"
    if spec.l_parts not in (1, 2, 4, 8, 16):
        return False, "l_parts must divide 32"
    if spec.schedule not in ("snake", "rr", "dynamic"):
        return False, "schedule must be snake, rr or dynamic"
    order = spec.pv_order or ((2, 3, 0, 1) if spec.pre else (0, 1, 2, 3))
    if sorted(order) != [0, 1, 2, 3]:
        return False, "pv_order must be a permutation of 0..3"
    if spec.pre and any(order[i // D_CHUNKS] not in (2, 3) for i in range(spec.pre)):
        return False, "pre-read V fragments must be of k-steps 2 / 3 (keys 32..63, loaded one slot earlier)"
    if not 0 <= spec.pre <= 16:
        return False, "pre must be 0..16"
    if spec.dma_split not in (0, 1, 2):
        return False, "dma_split must be 0, 1 or 2"
    if spec.dma_split and spec.q_wait == "dma":
        return False, "q_wait=dma counts the V-phase DMAs as issued before the Q loads (dma_split 0 only)"
    if spec.order == "gsel" and not spec.g_rt:
        return False, "order gsel (global for G <= order_gmax, else doc) is a runtime-G (g_rt) choice"
    if spec.order not in ("doc", "global", "auto", "auto2", "band", "gsel"):
        return False, "order must be doc, global, auto, auto2, band or gsel"
    if spec.band not in (2, 4, 8, 16, 32, 64, 128):
        return False, "band must be a power of two 2..128"
    if spec.xcdq and spec.schedule != "dynamic":
        return False, "xcdq needs the dynamic schedule"
    if not 0 <= spec.xcd_tail <= 16:
        return False, "xcd_tail must be 0..16 (sixteenths)"
    if not -1 <= spec.dma_m0 <= 63:
        return False, "dma_m0 must be -1 (off) or an MFMA index 0..63"
    if spec.dma_m0 >= 0 and spec.dma_split:
        return False, "dma_m0 issues group 0's K and V DMAs together (dma_split 0)"
    if spec.scan_lds:
        qp = ((131072 if spec.m16_tiled else 4 * 33280) if spec.mfma == 16 else QP_OFF) \
            + len(spec.park) * WAVES * WAVE * 16
        if qp + SCAN_BYTES > 160 * 1024:
            return False, "scan_lds needs 1 KB of free LDS (fewer parked Q fragments)"
    if spec.mfma not in (32, 16):
        return False, "mfma must be 32 or 16"
    if spec.kv_cache not in ("all", "global", "stream", "nt") or spec.q_cache not in ("all", "global", "stream", "nt"):
        return False, "kv_cache / q_cache must be all, global, stream or nt"
    if spec.dma_spread and (spec.dma_m0 < 0 or spec.stream or spec.dma_m0 + 7 * spec.dma_spread
                            > (31 if spec.mfma == 16 else 63)):
        return False, "dma_spread needs dma_m0 >= 0, stream=False and all 8 slots inside the PV MFMAs"
    if spec.pro_fast and spec.stream:
        return False, "pro_fast is a per-item-walk knob (stream=False)"
    if spec.ns_head_early and (spec.stream or spec.ns_qpre or spec.mfma != 16):
        return False, "ns_head_early needs mfma=16, the per-item walk (stream=False) and excludes ns_qpre"
    if spec.ns_qpre and (spec.stream or spec.schedule == "dynamic"):
        return False, "ns_qpre needs the per-item walk (stream=False) with a static schedule"
    if spec.vd_max3 and spec.mfma != 16:
        return False, "vd_max3 needs mfma=16"
    if not spec.causal and spec.stream:
        return False, "non-causal needs the per-item walk (stream=False)"
    if spec.o_stage and (spec.mfma != 16 or spec.stream or spec.m16_tiled):
        return False, "o_stage needs mfma=16, stream=False and the slab layout (not m16_tiled)"
    if spec.diag_skip and (spec.mfma != 16 or spec.stream):
        return False, "diag_skip needs mfma=16 and the per-item walk (stream=False)"
    if spec.rd_unit and (spec.mfma != 16 or spec.rd_mid):
        return False, "rd_unit needs mfma=16 and excludes rd_mid"
    if spec.rd_mid and spec.mfma != 16:
        return False, "rd_mid needs mfma=16"
    if spec.m16_tiled and spec.mfma != 16:
        return False, "m16_tiled needs mfma=16"
    if spec.mfma == 16 and (spec.pre or spec.q_in_m or spec.rescale_lanes != "all"
                            or len(spec.park) > (4 if spec.m16_tiled else 3)
                            or (spec.dma_m0 >= 0 and (spec.stream or spec.dma_m0 > 31))):
        return False, "mfma=16: pre 0, no q_in_m, rescale_lanes all, at most 3 (m16_tiled: 4) parked Q fragments"
    if not spec.stream and (spec.peel_first or spec.peel_last or spec.carry_desc):
        return False, "stream=False takes none of peel_first / peel_last / carry_desc (streaming knobs)"
    if spec.peel_first and spec.peel_last:
        return False, "peel_first and peel_last are exclusive (one-tile items)"
    if spec.q_in_m and not spec.peel_last:
        return False, "q_in_m needs peel_last"
    if spec.if_form not in ("ifelse", "loop01"):
        return False, "if_form must be ifelse or loop01"
    if not 3 <= spec.dyn_ahead <= 6:
        return False, "dyn_ahead must be 3..6 (mailbox of 8 slots)"
    if spec.dyn_first not in ("claim", "static"):
        return False, "dyn_first must be claim or static"
    if spec.ahead < 1 or spec.start < 1:
        return False, "ahead and start must be >= 1"
    if spec.fast_lane_math and spec.mfma != 16:
        return False, "fast_lane_math needs mfma=16"
    if spec.dma_base_hoist and (spec.mfma != 16 or spec.m16_tiled):
        return False, "dma_base_hoist needs mfma=16 and the slab layout (not m16_tiled)"
    if spec.qk_mid not in (0, 1, 2):
        return False, "qk_mid must be 0, 1 or 2"
    if spec.qk_mid and (spec.mfma != 16 or not spec.rd_unit):
        return False, "qk_mid needs mfma=16 and rd_unit"
    if spec.qk_mid == 1 and spec.ahead < 2:
        return False, "qk_mid=1 needs ahead >= 2"
    if spec.wait_batch not in (0, 1, 2, 3):
        return False, "wait_batch must be 0, 1, 2 or 3"
    if spec.wait_batch and (spec.mfma != 16 or not spec.rd_unit or spec.ahead < 3):
        return False, "wait_batch needs mfma=16, rd_unit and ahead >= 3"
    if spec.exp_batch not in (0, 8, 16):
        return False, "exp_batch must be 0, 8 or 16"
    if spec.exp_batch and spec.mfma != 16:
        return False, "exp_batch needs mfma=16"
    if spec.soft_clean and spec.mfma != 16:
        return False, "soft_clean needs mfma=16"
    if spec.xcdq_max_q not in (2, 4, 8):
        return False, "xcdq_max_q must be 2, 4 or 8"
    if spec.xcdq_min_tiles < 0:
        return False, "xcdq_min_tiles must be >= 0"
    if (spec.xcdq_max_q != 8 or spec.xcdq_min_tiles or spec.xcdq_rag_off or spec.xcdq_skew_off) and not (spec.xcdq and spec.g_rt):
        return False, "xcdq_max_q / xcdq_min_tiles / xcdq_rag_off / xcdq_skew_off need xcdq and g_rt"
    if spec.xcdq_rag_off and spec.xcdq_skew_off:
        return False, "xcdq_rag_off and xcdq_skew_off are exclusive"
    if spec.pre_v not in (0, 1, 2, 3, 4):
        return False, "pre_v must be 0, 1, 2, 3 or 4"
    if spec.pre_v and (spec.mfma != 16 or spec.stream or not spec.rd_unit or not spec.skew or spec.diag_skip):
        return False, "pre_v needs mfma=16, stream=False, rd_unit, skew and not diag_skip"
    ign = ignored_knobs(spec)
    if ign:
        return False, ("knobs without effect in this configuration (leave them at their defaults, see "
                       "canonical_spec): " + "; ".join(f"{k} ({why})" for k, why in ign))
    return True, ""


_DEFAULTS = None


def ignored_knobs(spec: VarlenHd256Spec) -> List[Tuple[str, str]]:
    """Knobs set away from their default in a configuration whose code never reads them (the composability gate's
    structural no-ops: the IR is identical with and without them). Such a spec is rejected, not silently degraded;
    canonical_spec() resets them."""
    global _DEFAULTS
    if _DEFAULTS is None:
        _DEFAULTS = VarlenHd256Spec(hq=spec.hq, hkv=spec.hkv)
    d = _DEFAULTS
    out = []

    def chk(name, cond, why):
        if cond and getattr(spec, name) != getattr(d, name):
            out.append((name, why))
    chk("q_early", True, "retired: Q always loads in the previous item's last V phase")
    chk("fin_first", not spec.stream, "a streaming-walk knob (stream=False)")
    chk("dma_fast", not spec.stream, "a streaming-walk knob (stream=False)")
    chk("q_wait", not spec.stream, "a streaming-walk knob (stream=False)")
    chk("dyn_ahead", not spec.stream or spec.schedule != "dynamic", "the streaming dynamic schedule's lookahead")
    chk("dyn_first", not spec.stream or spec.schedule != "dynamic", "the streaming dynamic schedule's first claim")
    chk("xcd_tail", not spec.xcdq, "needs xcdq")
    chk("xcdq_max_q", not spec.xcdq or not spec.g_rt, "needs xcdq and g_rt")
    chk("xcdq_min_tiles", not spec.xcdq or not spec.g_rt, "needs xcdq and g_rt")
    chk("xcdq_rag_off", not spec.xcdq or not spec.g_rt, "needs xcdq and g_rt")
    chk("xcdq_skew_off", not spec.xcdq or not spec.g_rt, "needs xcdq and g_rt")
    chk("band", spec.order != "band", "needs order=band")
    chk("order_gmax", spec.order != "gsel", "needs order=gsel")
    chk("dma_fold", spec.mfma == 16, "the 32x32 body's DMA lane form (mfma=16 has its own)")
    chk("fast_lane_math", spec.mfma != 16, "needs mfma=16")
    chk("dma_base_hoist", spec.mfma != 16 or spec.m16_tiled, "needs mfma=16 and slab layout")
    chk("qk_mid", spec.mfma != 16 or not spec.rd_unit, "needs mfma=16 and rd_unit")
    chk("wait_batch", spec.mfma != 16 or not spec.rd_unit or spec.ahead < 3, "needs mfma=16, rd_unit and ahead >= 3")
    chk("exp_batch", spec.mfma != 16, "needs mfma=16")
    chk("soft_clean", spec.mfma != 16, "needs mfma=16")
    chk("pre_v", spec.mfma != 16 or spec.stream or not spec.rd_unit or not spec.skew or spec.diag_skip,
        "needs mfma=16, stream=False, rd_unit, skew and not diag_skip")
    chk("tau", spec.tau_rt, "tau is a runtime kernarg when tau_rt is set")
    if spec.start > spec.ahead:
        out.append(("start", "start > ahead issues the same reads as start = ahead"))
    return out


def canonical_spec(spec: VarlenHd256Spec) -> VarlenHd256Spec:
    """The spec with every knob that has no effect in its configuration reset to its default (start capped at
    ahead): the same code, one representative per behaviour."""
    d = VarlenHd256Spec(hq=spec.hq, hkv=spec.hkv)
    for _ in range(2):
        fix = {}
        for k, _why in ignored_knobs(spec):
            fix[k] = spec.ahead if k == "start" else getattr(d, k)
        if not fix:
            break
        spec = replace(spec, **fix)
    return spec


def tree_sum(b: IRBuilder, vals: List[Value]) -> Value:
    while len(vals) > 1:
        nxt = [b.fadd(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


class _Kernel:
    """Emission state of one build (the IRBuilder plus the per-wave constants)."""

    # LDS geometry (bytes) and state shape of the 32x32x16 body; a layout subclass overrides them
    KOFF, VOFF, QPOFF = K_OFF, V_OFF, QP_OFF
    KBUF, VBUF, VSZ = K_TILE, V_TILE, V_TILE
    n_o, n_pf = D_CHUNKS, PV_STEPS

    def __init__(self, spec: VarlenHd256Spec):
        self.spec = spec
        self.G = spec.g
        b = self.b = IRBuilder(spec.kernel_name())
        b.kernel.attrs["max_workgroup_size"] = THREADS
        b.kernel.attrs["waves_per_eu"] = int(spec.waves_per_eu)
        opts = [] if spec.slp else ["-mllvm", "-vectorize-slp=false"]
        for o in spec.llvm_opts:
            opts += ["-mllvm", o]
        if opts:
            b.kernel.attrs["comgr_options"] = tuple(opts)

    # ----- small helpers -----
    def c(self, v: int) -> Value:
        return self.b.const_i32(int(v))

    def f(self, v: float) -> Value:
        return self.b.const_f32(float(v))

    def pin(self, v: Value, cls: str = "v") -> Value:
        """Empty side-effecting asm tying output to input: pins the value where it is produced (no sinking past
        a phase barrier, no hoisting out of the item)."""
        if isinstance(v.type, VectorType):
            mode = self.spec.vec_pin
            if mode == "none":
                return v
            if mode == "elem":
                b = self.b
                return b.vec_pack([b.inline_asm("", f"={cls},0", [b.vec_extract(v, i)], v.type.elem)
                                   for i in range(v.type.count)], v.type.elem)
        return self.b.inline_asm("", f"={cls},0", [v], v.type)

    def u(self, v: Value) -> Value:
        """Wave-uniform value in an SGPR."""
        return self.b.readfirstlane(v)

    def cond(self, cond: Value, olds: Sequence[Value], then_fn) -> List[Value]:
        """Values `then_fn(olds)` when the (wave-uniform) cond holds, else `olds`. Encoded as an scf.if_else with
        results, or (if_form loop01) as a 0/1-trip scf.for carrying the values (for compilers without if results)."""
        b, c = self.b, self.c
        olds = list(olds)
        if self.spec.if_form == "ifelse":
            br = b.scf_if_else(cond, result_types=[v.type for v in olds])
            with br as (then_ctx, else_ctx):
                with then_ctx:
                    b.scf_yield(*then_fn(olds))
                with else_ctx:
                    b.scf_yield(*olds)
            return list(br.results)
        self._uid = getattr(self, "_uid", 0) + 1
        u = self._uid
        loop = b.scf_for_iter(c(0), self.u(b.select(cond, c(1), c(0))), c(1),
                              [(f"cv{u}_{i}", v) for i, v in enumerate(olds)], iv_name=f"ci{u}",
                              elide_trailing_barrier=False)
        with loop as (_iv, vs):
            b.scf_yield(*then_fn(list(vs)))
        return list(loop.results)

    def phase_bar(self) -> None:
        b = self.b
        b.sched_barrier(0)
        b.s_barrier_bare()
        b.sched_barrier(0)

    def lds_addr(self, byte_off: Value) -> Value:
        b = self.b
        return b.smem_ptr_add(b.smem_addr_of(self.lds), b.zext(byte_off, I64))

    def q_bits(self) -> int:
        from rocke.core.ir import cache_policy_from_name
        return cache_policy_from_name(self.spec.q_cache)

    def dma(self, rsrc: Value, lds_byte: Value, voff: Value, soff: Value, imm: int) -> None:
        from rocke.core.ir import cache_policy_from_name
        cap = getattr(self, "_dma_cap", None)
        if cap is not None:  # dma_spread: addresses computed now, the instruction emitted later at its MFMA slot
            la = self.lds_addr(lds_byte)
            pol = self.spec.kv_cache
            cap.append(lambda: self.b.async_buffer_load_lds_imm(rsrc, la, voff, soff, 4, imm,
                                                                 cache_policy_from_name(pol)))
            return
        pol = self.spec.q_cache if rsrc is getattr(self, "q_rsrc", None) else self.spec.kv_cache
        self.b.async_buffer_load_lds_imm(rsrc, self.lds_addr(lds_byte), voff, soff, 4, imm,
                                         cache_policy_from_name(pol))

    # ----- build -----
    def build(self) -> KernelDef:
        s = self.spec
        b = self.b
        G = self.G
        c = self.c

        Q = b.param("Q", PtrType(BF16, "global"), noalias=True, readonly=True, align=16)
        K = b.param("K", PtrType(BF16, "global"), noalias=True, readonly=True, align=16)
        V = b.param("V", PtrType(BF16, "global"), noalias=True, readonly=True, align=16)
        O = b.param("O", PtrType(BF16, "global"), noalias=True, writeonly=True, align=16)
        LSE = b.param("LSE", PtrType(F32, "global"), noalias=True, writeonly=True, align=4)
        CU = b.param("CU", PtrType(I32, "global"), noalias=True, readonly=True, align=4)
        n_docs = b.param("n_docs", I32)
        n_kvh = b.param("n_kvh", I32)
        n_prog = b.param("n_prog", I32)
        stride_q = b.param("stride_q", I32)
        stride_k = b.param("stride_k", I32)
        stride_v = b.param("stride_v", I32)
        stride_o = b.param("stride_o", I32)
        stride_lse = b.param("stride_lse", I32)
        q_bytes = b.param("q_bytes", I32)
        k_bytes = b.param("k_bytes", I32)
        v_bytes = b.param("v_bytes", I32)
        o_bytes = b.param("o_bytes", I32)
        lse_bytes = b.param("lse_bytes", I32)
        scale = b.param("scale", F32)
        scale_log2e = b.param("scale_log2e", F32)
        if s.schedule == "dynamic":
            # CTR: [ticket, done, ...] + 64 private words per work-group (zero between launches: the last work-group
            # resets the first two); MBX: 8 i32 per work-group
            self.CTR = b.param("CTR", PtrType(I32, "global"), noalias=True, align=4)
            self.MBX = b.param("MBX", PtrType(I32, "global"), noalias=True, align=4)
        if "trace" in s.diag:  # per work-group item log: TRC[128 wg + 2 k] = rank, [+ 1] = start time; [+ 126] = end
            self.TRC = b.param("TRC", PtrType(I32, "global"), noalias=True, align=4)
        if s.g_rt:  # appended last: the layout of every earlier argument is the compile-time-G kernel's
            self.cG = b.param("g", I32)
            self.g_mag = b.param("g_magic", I32)  # floor(2^32 / G) + 1, or 0 for G = 1
            self.g_one = b.param("g_is1", I32)  # -1 for G = 1 else 0
        else:
            self.cG = c(G)
        if s.tau_rt:  # runtime lazy-rescale threshold tau (f32, log2 units: 0.0 exact, 2.0 / 3.0 lazy)
            self.tau_arg = b.param("tau", F32)
        self.stride_q, self.stride_k, self.stride_v, self.stride_o, self.stride_lse = (
            stride_q, stride_k, stride_v, stride_o, stride_lse)
        self.scale, self.scale_log2e = scale, scale_log2e
        self.n_kvh = n_kvh

        self.EB = EB = 1 if s.lds_bytes else 2  # bytes per LDS index unit
        self.scan_off = self.QPOFF + len(s.park) * WAVES * WAVE * 16
        self.lds = b.smem_alloc(I8 if s.lds_bytes else BF16,
                                [(self.scan_off + (SCAN_BYTES if s.scan_lds else 0)) // EB], name_hint="lds")

        tid = b.thread_id_x()
        self.wave = wave = self.u(b.div(tid, c(WAVE)))
        lane = b.mod(tid, c(WAVE))
        col = b.mod(lane, c(32))
        half = b.div(lane, c(32))
        self.grp = grp = self.u(b.div(wave, c(GW)))

        self.q_rsrc = b.buffer_rsrc(Q, q_bytes)
        self.k_rsrc = b.buffer_rsrc(b.global_ptr_add(K, b.const_i64(-DMA_SHIFT)), b.add(k_bytes, c(DMA_SHIFT)))
        self.v_rsrc = b.buffer_rsrc(b.global_ptr_add(V, b.const_i64(-DMA_SHIFT)), b.add(v_bytes, c(DMA_SHIFT)))
        self.o_rsrc = b.buffer_rsrc(O, o_bytes)
        self.lse_rsrc = b.buffer_rsrc(LSE, lse_bytes)
        self.o_lim, self.lse_lim = o_bytes, lse_bytes
        self.CU = CU
        self.n_docs = n_docs

        kbase0, kbase1, vbase = self.layout_init(wave, lane, col, half)
        self.tau_raw = b.fdiv(self.tau_arg if s.tau_rt else self.f(s.tau), scale_log2e)

        # zero V buffer 1 (PV of the first stream tile multiplies it by P = 0; stale LDS could hold NaN). The
        # per-item walk zeroes it at every item head, so pro_fast skips this one (and its wait before the scan)
        if not (s.pro_fast and not s.stream):
            self.zero_vbuf1(tid)
            b.s_waitcnt(lgkmcnt=0)

        # ----- schedule: per-lane document table, item count, this work-group's trip count -----
        sc = self.scan()
        total_rb = self.u(b.readlane(sc[2], b.sub(n_docs, c(1))))
        n_items = b.mul(total_rb, n_kvh)
        p = self.u(b.block_id_x())
        self.p, self.P = p, n_prog
        k_full = b.div(n_items, n_prog)
        rem = b.sub(n_items, b.mul(k_full, n_prog))
        if s.schedule == "snake":
            last_pos = b.select(b.cmp_eq(b.mod(k_full, c(2)), c(0)), p, b.sub(b.sub(n_prog, c(1)), p))
        else:
            last_pos = p
        trips = self.u(b.add(k_full, b.select(b.cmp_lt(last_pos, rem), c(1), c(0))))
        self.trips = trips

        self.is_t0 = b.land(b.cmp_eq(self.wave, c(0)), b.cmp_eq(b.lane_id(), c(0)))
        self.n_items_all = n_items
        if "trace" in s.diag:
            self.trc_rsrc = b.buffer_rsrc(self.TRC, b.mul(n_prog, c(512)))
        if s.schedule == "dynamic":
            self.n_items = n_items
            n_first = s.dyn_ahead if (s.dyn_first == "static" and s.stream) else 1  # per-item walk: item 0 static
            self.tbase = b.mul(n_prog, c(n_first))
            self.mbx_rsrc = b.buffer_rsrc(self.MBX, b.mul(n_prog, c(32)))
            self.rank0 = p
            if s.xcdq:
                if s.g_rt:  # Qn = gcd(n_kvh, 8) = min(8, lowest set bit of n_kvh)
                    q_cap = c(s.xcdq_max_q)
                    raw_qn = b.smin(b.land(n_kvh, b.sub(c(0), n_kvh)), q_cap)
                    use_xq = None
                    if s.xcdq_min_tiles:
                        use_xq = b.cmp_ge(self.max_doc_len, c(s.xcdq_min_tiles * BN))
                    if s.xcdq_rag_off:
                        c_rag = self.uniform
                        use_xq = c_rag if use_xq is None else b.land(use_xq, c_rag)
                    if s.xcdq_skew_off:
                        # keep xcdq on uniform packs and balanced ragged packs; disable only when 1 doc > 50% of pack
                        c_sk = b.lor(self.uniform, b.cmp_le(b.mul(self.max_rb, c(2)), total_rb))
                        use_xq = c_sk if use_xq is None else b.land(use_xq, c_sk)
                    self.Qn = self.u(b.select(use_xq, raw_qn, c(1))) if use_xq is not None else self.u(raw_qn)
                    self.Qsh = self.u(b.inline_asm("s_ff1_i32_b32 $0, $1", "=s,s", [self.Qn], I32))
                    self.TAIL_W = self.u(b.mul(b.add(self.Qn, c(1)), c(32)))
                else:
                    self.Qn = math.gcd(s.hkv, 8)
                    self.TAIL_W = 32 * (self.Qn + 1)
                self.n_first = n_first
                x = self.xq()
                self.rank0 = self.u(b.select(b.cmp_lt(x["uq"], x["Nq"]), self.qrank(x["q"], x["uq"]), n_items))
            with b.scf_if(b.cmp_lt(self.rank0, n_items)):
                (self.walk if s.stream else self.walk_ns)(sc, kbase0, kbase1, vbase)
            # every work-group counts itself done; the last one resets the queue for the next launch
            b.s_waitcnt(vmcnt=0)
            with b.scf_if(self.is_t0):
                done = b.global_atomic_add(self.CTR, c(1), c(1))
                last_wg = b.cmp_eq(done, b.sub(n_prog, c(1)))
                if "mut_noreset" in s.diag:  # mutant: the queue is never reset (stale tickets on the next launch)
                    last_wg = b.cmp_eq(done, c(-1))
                with b.scf_if(last_wg):
                    b.global_flag_store(self.CTR, c(0), c(0), ordering="monotonic")
                    b.global_flag_store(self.CTR, c(1), c(0), ordering="monotonic")
                    if s.xcdq:
                        for qq in range(9 if s.g_rt else self.Qn + 1):  # home counters and the tail counter
                            b.global_flag_store(self.CTR, c(32 * (qq + 1)), c(0), ordering="monotonic")
        else:
            with b.scf_if(b.cmp_gt(trips, c(0))):
                (self.walk if s.stream else self.walk_ns)(sc, kbase0, kbase1, vbase)
        if "trace" in s.diag:
            b.s_waitcnt(vmcnt=0)
            self.trace(c(126), self.clock())
        b.ret()
        return b.kernel

    def layout_init(self, wave, lane, col, half):
        """DMA lane offsets, LDS read bases (returned: K halves, V) and the Q park bases of this lane."""
        b, c, s, EB = self.b, self.c, self.spec, self.EB
        # K DMA i of wave w fills half i % 2 of row quad k_q0 + 4 (i // 2) (c6 layout: XOR x = w % 4 per quad)
        self.make_dma_lanes()
        self.k_q0 = self.u(b.add(b.mod(wave, c(4)), b.mul(b.div(wave, c(4)), c(8))))
        # LDS read bases in bf16 elements; bit 14 (K_TILE / 2) selects the ring buffer and is toggled per tile
        k_x = b.mod(b.div(col, c(4)), c(4))
        k_lb = b.add(b.add(b.mul(b.div(col, c(4)), c(K_QUAD)), b.mul(b.mod(col, c(4)), c(64))),
                     b.mul(b.xor(half, b.mod(k_x, c(2))), c(16)))
        kb0 = b.add(k_lb, b.mul(b.div(k_x, c(2)), c(32)))
        kb1 = b.add(k_lb, b.mul(b.sub(c(1), b.div(k_x, c(2))), c(32)))
        kbase0 = self.pin(b.div(b.add(kb0, c(K_OFF)), c(EB)))
        kbase1 = self.pin(b.div(b.add(kb1, c(K_OFF)), c(EB)))
        vb = b.add(b.add(b.mul(half, c(2048)), b.mul(b.div(b.mod(lane, c(16)), c(4)), c(64))),
                   b.add(b.mul(b.div(col, c(16)), c(32)), b.mul(b.mod(lane, c(4)), c(8))))
        # PV of stream tile 0 reads V buffer 1 (zero, P = 0)
        vbase = self.pin(b.div(b.add(vb, c(V_OFF + V_TILE)), c(EB)))
        self.qp_el = b.div(b.add(c(QP_OFF), b.mul(wave, c(len(s.park) * WAVE * 16))), c(EB))
        self.qp_base = self.pin(b.add(b.mul(lane, c(16 // EB)), self.qp_el))
        return kbase0, kbase1, vbase

    def item_head_hook(self):
        """Per-item set-up before an item's head (per-item walk); the 32x32 body needs none."""

    def toggle(self, kb0, kb1, vb, itt):
        """Next tile's LDS read bases: the rings are a power of two apart, so one XOR flips each."""
        b = self.b
        tog = self.c(self.KBUF // self.EB)
        nvb = b.xor(vb, tog)
        return b.xor(kb0, tog), b.xor(kb1, tog), nvb

    def zero_vbuf1(self, tid, ns=False):
        """Zero V buffer 1 (PV of an item's first tile multiplies it by P = 0; stale LDS could hold NaN)."""
        b, c, EB = self.b, self.c, self.EB
        zv = b.zero_vec(I32, 4)
        if ns:
            tid = b.add(b.mul(self.wave, c(WAVE)), b.lane_id())
        for j in range(self.VSZ // (THREADS * 16)):
            if ns:
                b.smem_store_vN(self.lds, [b.add(c((self.VOFF + self.VBUF) // EB),
                                                 b.mul(b.add(c(j * THREADS), tid), c(16 // EB)))],
                                b.vec_bitcast(zv, V8BF if EB == 2 else VectorType(I8, 16)), 8 if EB == 2 else 16)
            else:
                b.smem_store_vN(self.lds, [b.add(c((self.VOFF + self.VBUF) // EB),
                                                 b.mul(b.add(c(j * THREADS), tid), c(16 // EB)))],
                                b.vec_bitcast(zv, V8BF), 8)

    def o_zero(self, z):
        return [self.b.vec_pack([z] * 16, F32) for _ in range(D_CHUNKS)]

    def pf_zero(self):
        return [self.b.zero_vec(I32, 4) for _ in range(PV_STEPS)]

    def mlt_init(self):
        """Softmax state (row max, row-sum partials, rescale threshold) at an item's start."""
        return [self.f(NEG), self.b.zero_vec_f32(self.spec.l_parts), self.f(NEG)]

    def make_dma_lanes(self):
        """Per-lane parts of the K / V DMA global offsets (c6 layouts)."""
        b, c = self.b, self.c
        lane = self.pin(b.lane_id())
        wave = self.wave
        self.k_dma = self.pin(b.add(b.mul(b.mod(b.div(lane, c(4)), c(4)), b.mul(self.stride_k, c(2))),
                                    b.mul(b.add(b.mul(b.div(lane, c(16)), c(4)),
                                                b.xor(b.mod(lane, c(4)), b.mod(wave, c(4)))), c(16))))
        self.v_dma = self.pin(b.mul(b.add(b.mul(b.mod(b.div(lane, c(4)), c(4)), self.stride_v),
                                          b.mul(b.add(b.mul(b.div(lane, c(16)), c(4)), b.mod(lane, c(4))), c(8))),
                                    c(2)))
        if self.spec.dma_fold:
            # K: row quad k_q0 (4 rows each); V: key-group pair 2 wave (8 keys each)
            k_q0 = b.add(b.mod(wave, c(4)), b.mul(b.div(wave, c(4)), c(8)))
            self.k_dma = self.pin(b.add(self.k_dma, b.mul(b.mul(k_q0, c(4)), b.mul(self.stride_k, c(2)))))
            self.v_dma = self.pin(b.add(self.v_dma, b.mul(b.mul(wave, c(2)), b.mul(self.stride_v, c(8)))))

    # ----- schedule -----
    def scan(self):
        """Up to 64 documents: lane l holds cu_seqlens[l], [l + 1] and the inclusive scan of the documents' 256-row
        block counts through document l."""
        b, c, G = self.b, self.c, self.G
        ln = b.lane_id()
        cu_rsrc = b.buffer_rsrc(self.CU, b.mul(b.add(self.n_docs, c(1)), c(4)))
        lo = b.buffer_load(cu_rsrc, b.mul(ln, c(4)), c(0), I32)
        hi = b.buffer_load(cu_rsrc, b.add(b.mul(ln, c(4)), c(4)), c(0), I32)
        doc = b.cmp_lt(ln, self.n_docs)
        cum = b.select(doc, b.div(b.add(b.mul(b.sub(hi, lo), self.cG), c(BM - 1)), c(BM)), c(0))
        if not self.spec.hi_reg:  # document d ends where d + 1 starts (lane d + 1); only a 64th document needs cu[64]
            self.cu_last = self.u(b.readlane(hi, c(63)))
        if self.spec.xcdq_min_tiles:
            self.max_doc_len = self.wave_max(b.select(doc, b.sub(hi, lo), c(0)))
        need_nrb = self.spec.order in ("global", "auto", "auto2", "band", "gsel")
        need_uni = self.spec.order in ("auto", "auto2") or self.spec.xcdq_rag_off or self.spec.xcdq_skew_off
        if need_nrb or need_uni:
            nrb = cum
            self.max_rb = self.wave_max(nrb)
            if need_uni:
                # uniform pack: every document has max_rb blocks (min over document lanes == max)
                big = c(1 << 30)
                self.min_rb = self.u(b.sub(c(0), self.wave_max(b.select(doc, b.sub(c(0), nrb), b.sub(c(0), big)))))
                self.uniform = b.cmp_eq(self.min_rb, self.max_rb)
        for k in range(6):
            up = b.ds_bpermute(b.mul(b.sub(ln, c(1 << k)), c(4)), cum)
            cum = b.add(cum, b.select(b.cmp_ge(ln, c(1 << k)), up, c(0)))
        if self.spec.scan_lds:  # every wave stores the same table (identical writes); read back per locate
            ln = b.lane_id()
            vals = [lo, hi, cum] + ([nrb] if need_nrb else [])
            for t, v in enumerate(vals):
                self._lds_i32_store(c((self.scan_off + t * 256) // self.EB + 0), b.mul(ln, c(4 // self.EB)), v)
        if need_nrb:
            return lo, hi, cum, doc, nrb
        return lo, hi, cum, doc

    def _lds_i32_store(self, base, lane_off, v):
        b = self.b
        if self.EB == 1:
            b.smem_store_vN(self.lds, [b.add(base, lane_off)], b.vec_bitcast(b.vec_pack([v], I32), VectorType(I8, 4)), 4)
        else:
            b.smem_store_vN(self.lds, [b.add(base, lane_off)], b.vec_bitcast(b.vec_pack([v], I32), VectorType(BF16, 2)),
                            2)

    def _lds_i32_load(self, idx):
        b = self.b
        if self.EB == 1:
            v = b.smem_load_vN(self.lds, idx, dtype=I8, n=4)
        else:
            v = b.smem_load_vN(self.lds, idx, dtype=BF16, n=2)
        return b.vec_extract(b.vec_bitcast(v, VectorType(I32, 1)), 0)

    def sc_get(self, sc):
        """The document table: the scan's registers, or (scan_lds) a fresh read of its LDS copy."""
        if not self.spec.scan_lds:
            return sc
        b, c = self.b, self.c
        ln = b.lane_id()
        n = len(sc)
        vals = [self._lds_i32_load(b.add(c((self.scan_off + t * 256) // self.EB), b.mul(ln, c(4 // self.EB))))
                for t in range(3 + (1 if n == 5 else 0))]
        doc = b.cmp_lt(ln, self.n_docs)
        return (vals[0], vals[1], vals[2], doc) + ((vals[3],) if n == 5 else ())

    def claim(self, gate: Optional[Value] = None, word: Optional[Value] = None) -> Value:
        """One ticket as an item rank n_prog + ticket (uniform; meaningful in wave 0). Wave 0 runs the atomic with
        every lane (lane 0 adds 1, the others 0: one increment, no divergent branch) and takes lane 0's result."""
        b, c = self.b, self.c
        cnd = b.cmp_eq(self.wave, c(0)) if gate is None else b.land(b.cmp_eq(self.wave, c(0)), gate)

        def body(_):
            # lane 0 adds 1 to the ticket; lanes 1..63 add 0 to private words (CTR[64 + 64 wg + lane]): a divergent
            # address keeps the atomic per lane (no compiler wave reduction, whose readlane would wait for the
            # return here); the returned VGPR is read only by the mailbox store at the end of the V phase
            ln = b.lane_id()
            is0 = b.cmp_eq(ln, c(0))
            w0 = c(0) if word is None else word
            idx = b.select(is0, w0, b.add(b.add(ln, c(1024)), b.mul(self.p, c(64))))  # private words: no contention
            return [b.global_atomic_add(self.CTR, idx, b.select(is0, c(1), c(0)))]  # the ticket (rank = + n_prog)
        return self.cond(cnd, [b.add(b.lane_id(), c(0))], body)[0]

    def mbx_store(self, slot: Value, rank: Value) -> None:
        """Wave 0 lane 0 stores an item rank into this work-group's mailbox slot."""
        b, c = self.b, self.c
        with b.scf_if(self.is_t0):
            b.buffer_store_vN(self.mbx_rsrc, b.mul(b.add(b.mul(self.p, c(8)), slot), c(4)), c(0),
                              b.vec_pack([rank], I32))

    def xq(self) -> dict:
        """XCD-queue constants, recomputed at each use from the block id, n_prog and n_items (a few SALU ops; held
        across the walk they would cost SGPRs the tile loop needs)."""
        b, c = self.b, self.c
        if self.spec.g_rt:
            Qv, shv = self.Qn, self.Qsh
        else:
            Qv, shv = c(self.Qn), c(self.Qn.bit_length() - 1)
        Q1 = b.sub(Qv, c(1))
        q = b.land(self.p, Q1)
        uq = b.lshr(self.p, shv)
        pq = b.lshr(b.add(b.sub(self.P, q), Q1), shv)
        nq = b.lshr(self.n_items, shv)
        start = b.mul(pq, c(self.n_first))
        h = b.sub(nq, b.lshr(b.mul(nq, c(self.spec.xcd_tail)), c(4)))
        h_eff = b.smax(h, b.smin(nq, start))
        return {"q": q, "uq": uq, "Pq": pq, "Nq": nq, "start": start, "h_eff": h_eff,
                "t_size": b.mul(b.sub(nq, h_eff), Qv)}

    def home_w(self):
        """CTR word of this work-group's ticket counter: 0 (one queue) or 32 (q + 1) (its XCD queue)."""
        if not self.spec.xcdq:
            return self.c(0)
        return self.u(self.b.mul(self.b.add(self.xq()["q"], self.c(1)), self.c(32)))

    def qrank(self, q: Value, i: Value) -> Value:
        """Item rank of position i of XCD queue q (KV heads = q mod Q, KV-head-fastest orders)."""
        b, c = self.b, self.c
        if self.spec.g_rt:  # m = n_kvh / Qn (Qn a power of two); i // m, i % m by uniform SALU-side division
            m = self.u(b.lshr(self.n_kvh, self.Qsh))
            dq = self.u(b.div(i, m))
            return b.add(b.add(b.mul(dq, self.n_kvh), q), b.mul(b.sub(i, b.mul(dq, m)), self.Qn))
        Q, m = self.Qn, self.spec.hkv // self.Qn
        return b.add(b.add(b.mul(b.div(i, c(m)), self.n_kvh), q), b.mul(b.mod(i, c(m)), c(Q)))

    def ticket_rank(self, t: Value) -> Value:
        """Item rank of a claimed ticket (wave 0; lane 0's value). One queue: n_prog-based offset. XCD queues: the
        home queue's next position, else (home exhausted) a ticket of the shared tail queue, else n_items."""
        b, c = self.b, self.c
        if not self.spec.xcdq:
            return b.add(t, self.tbase)
        x = self.xq()
        tu = self.u(t)
        loc = self.u(b.add(tu, x["start"]))

        def tail(_):
            y = self.xq()
            if self.spec.g_rt:
                t2 = self.u(self.claim(word=self.TAIL_W))
                qq = b.land(t2, b.sub(self.Qn, c(1)))
                l2 = b.add(y["h_eff"], b.lshr(t2, self.Qsh))
            else:
                t2 = self.u(self.claim(word=c(self.TAIL_W)))
                qq = b.mod(t2, c(self.Qn))
                l2 = b.add(y["h_eff"], b.div(t2, c(self.Qn)))
            return [self.u(b.select(b.cmp_lt(t2, y["t_size"]), self.qrank(qq, l2), self.n_items))]
        return self.cond(b.cmp_ge(loc, x["h_eff"]), [self.u(self.qrank(x["q"], loc))], tail)[0]

    def gdiv(self, x: Value) -> Value:
        """x // G (x >= 0, x * G < 2^32): a constant division, or with g_rt the multiply-high by the host's magic
        floor(2^32 / G) + 1, exact for x < 2^32 / G (the G = 1 case adds x through a uniform mask)."""
        b = self.b
        if not self.spec.g_rt:
            return b.div(x, self.c(self.G))
        return b.add(b.umul_hi_i32(x, self.g_mag), b.land(x, self.g_one))

    def gmod(self, x: Value) -> Value:
        b = self.b
        if not self.spec.g_rt:
            return b.mod(x, self.c(self.G))
        return b.sub(x, b.mul(self.gdiv(x), self.cG))

    def clock(self) -> Value:
        """s_memrealtime (100 MHz), low 32 bits."""
        b = self.b
        return b.trunc(b.inline_asm("s_memrealtime $0\n\ts_waitcnt lgkmcnt(0)", "=s", [], I64), I32)

    def trace(self, word: Value, val: Value) -> None:
        b, c = self.b, self.c
        with b.scf_if(self.is_t0):
            b.buffer_store_vN(self.trc_rsrc, b.mul(b.add(b.mul(self.p, c(128)), word), c(4)), c(0),
                              b.vec_pack([val], I32))

    def mbx_load(self, slot: Value, raw: bool = False) -> Value:
        """All waves: the rank in this work-group's mailbox slot (L1-bypassing load; uniform unless raw)."""
        b, c = self.b, self.c
        v = b.buffer_load_vN(self.mbx_rsrc, b.mul(b.add(b.mul(self.p, c(8)), slot), c(4)), c(0), I32, 1,
                             coherency=1)
        return b.vec_extract(v, 0) if raw else self.u(b.vec_extract(v, 0))

    def snake_rank(self, i: int) -> Value:
        """Rank of this work-group's item i (a Python int) in the snake order."""
        b, c = self.b, self.c
        if self.spec.schedule == "dynamic" and self.spec.xcdq:
            x = self.xq()
            pos = x["uq"] if i % 2 == 0 else b.sub(b.sub(x["Pq"], c(1)), x["uq"])
            loc = b.add(b.mul(x["Pq"], c(i)), pos)
            return self.u(b.select(b.cmp_lt(loc, x["Nq"]), self.qrank(x["q"], loc), self.n_items))
        pos = self.p if i % 2 == 0 else b.sub(b.sub(self.P, c(1)), self.p)
        return self.u(b.add(b.mul(self.P, c(i)), pos))

    def item_rank(self, k: Value) -> Value:
        b, c = self.b, self.c
        base = b.mul(k, self.P)
        if self.spec.schedule == "snake":
            pos = b.select(b.cmp_eq(b.mod(k, c(2)), c(0)), self.p, b.sub(b.sub(self.P, c(1)), self.p))
        else:
            pos = self.p
        return self.u(b.add(base, pos))

    def wave_sum(self, x: Value) -> Value:
        """Sum of an i32 over the 64 lanes into an SGPR: DPP within 16-lane rows (xor 1, 2 by quad_perm, then
        half-row and row mirrors), then the four row sums by readlane (about ten instructions, no loop)."""
        b, c = self.b, self.c
        x = b.add(x, b.quad_perm(x, (1, 0, 3, 2)))
        x = b.add(x, b.quad_perm(x, (2, 3, 0, 1)))
        x = b.add(x, b.dpp_xor(x, 7))
        x = b.add(x, b.dpp_xor(x, 15))
        r = [b.readlane(x, c(16 * i)) for i in range(4)]
        return self.u(b.add(b.add(r[0], r[1]), b.add(r[2], r[3])))

    def wave_max(self, x: Value) -> Value:
        b, c = self.b, self.c
        x = b.smax(x, b.quad_perm(x, (1, 0, 3, 2)))
        x = b.smax(x, b.quad_perm(x, (2, 3, 0, 1)))
        x = b.smax(x, b.dpp_xor(x, 7))
        x = b.smax(x, b.dpp_xor(x, 15))
        r = [b.readlane(x, c(16 * i)) for i in range(4)]
        return self.u(b.smax(b.smax(r[0], r[1]), b.smax(r[2], r[3])))

    def locate_global(self, rank: Value, sc) -> dict:
        """Item rank -> descriptor for the global heaviest-first order: items are KV-head fastest, then 256-row block
        index r descending, then documents (with more than r blocks) in document order. r = the largest level with
        C(r) > w, C(r) = sum_d max(0, nrb_d - r) (binary search with wave sums), then the (w - C(r + 1))-th document
        with nrb_d > r (ballot, mbcnt, ff1)."""
        b, c = self.b, self.c
        lo_cu, hi_cu, _cum, doc, nrb = self.sc_get(sc)
        w = self.u(b.div(rank, self.n_kvh))
        kvh = self.u(b.sub(rank, b.mul(w, self.n_kvh)))
        lo_r, hi_r, c_hi = c(0), self.max_rb, c(0)
        for _ in range(13):  # max_rb <= 8192 (65,536 tokens x G 32 / 256)
            mid = self.u(b.lshr(b.add(lo_r, hi_r), c(1)))
            cm = self.wave_sum(b.smax(b.sub(nrb, mid), c(0)))
            gt = b.cmp_gt(cm, w)
            lo_r = self.u(b.select(gt, mid, lo_r))
            hi_r = self.u(b.select(gt, hi_r, mid))
            c_hi = self.u(b.select(gt, c_hi, cm))
        idx = self.u(b.sub(w, c_hi))
        sel = b.land(doc, b.cmp_gt(nrb, lo_r))
        bal = b.wave_ballot(b.zext(sel, I32))
        pos = b.inline_asm("v_mbcnt_lo_u32_b32 $0, $1, 0\n\tv_mbcnt_hi_u32_b32 $0, $2, $0", "=&v,s,s",
                           [b.trunc(bal, I32), b.trunc(b.lshr(bal, b.const_i64(32)), I32)], I32)
        hit = b.land(sel, b.cmp_eq(pos, idx))
        d = self.u(b.inline_asm("s_ff1_i32_b64 $0, $1", "=s,s", [b.wave_ballot(b.zext(hit, I32))], I32))
        start = self.u(b.readlane(lo_cu, d))
        dlen = self.u(b.sub(self.doc_end(hi_cu, lo_cu, d), start))
        return self.derive(kvh, start, dlen, self.u(b.mul(lo_r, c(BM))))

    def doc_end(self, hi: Value, lo: Value, d: Value) -> Value:
        b, c = self.b, self.c
        if self.spec.hi_reg:
            return b.readlane(hi, d)
        return self.u(b.select(b.cmp_lt(d, c(63)), b.readlane(lo, b.smin(b.add(d, c(1)), c(63))), self.cu_last))

    def locate_band(self, rank: Value, sc) -> dict:
        """Item rank -> descriptor for the band order: items are KV-head fastest, then bands of B row blocks (block
        index t in [jB, (j + 1)B)) with the heaviest band first, inside a band documents in order and each document's
        blocks heaviest first. B = 1 is the global order, B >= every document's block count the document order. Band
        j = the largest with F(j) > w, F(j) = sum_d max(0, nrb_d - jB) (binary search with wave sums); the document
        by an inclusive scan of the band's per-document counts (ballot, popcount)."""
        b, c = self.b, self.c
        B = self.spec.band
        lo_cu, hi_cu, _cum, doc, nrb = self.sc_get(sc)
        w = self.u(b.div(rank, self.n_kvh))
        kvh = self.u(b.sub(rank, b.mul(w, self.n_kvh)))
        n_bands = self.u(b.div(b.add(self.max_rb, c(B - 1)), c(B)))
        lo_j, hi_j, f_hi = c(0), n_bands, c(0)
        for _ in range(max(1, 13 - (B.bit_length() - 1))):  # n_bands <= 8192 / B
            mid = self.u(b.lshr(b.add(lo_j, hi_j), c(1)))
            fm = self.wave_sum(b.smax(b.sub(nrb, b.mul(mid, c(B))), c(0)))
            gt = b.cmp_gt(fm, w)
            lo_j = self.u(b.select(gt, mid, lo_j))
            hi_j = self.u(b.select(gt, hi_j, mid))
            f_hi = self.u(b.select(gt, f_hi, fm))
        loc = self.u(b.sub(w, f_hi))  # position inside band lo_j
        j0 = b.mul(lo_j, c(B))
        cnt = b.select(doc, b.smin(b.smax(b.sub(nrb, j0), c(0)), c(B)), c(0))
        ln = b.lane_id()
        # the document: the largest d with sum_{l < d} cnt_l <= loc (binary search with wave sums: no scan VGPRs)
        lo_d, hi_d, excl = c(0), c(64), c(0)
        for _ in range(6):
            mid = self.u(b.lshr(b.add(lo_d, hi_d), c(1)))
            pm = self.wave_sum(b.select(b.cmp_lt(ln, mid), cnt, c(0)))
            le = b.cmp_le(pm, loc)
            lo_d = self.u(b.select(le, mid, lo_d))
            hi_d = self.u(b.select(le, hi_d, mid))
            excl = self.u(b.select(le, pm, excl))
        d = lo_d
        top = b.smin(b.add(j0, c(B)), self.u(b.readlane(nrb, d)))
        t = self.u(b.sub(b.sub(top, c(1)), b.sub(loc, excl)))
        start = self.u(b.readlane(lo_cu, d))
        dlen = self.u(b.sub(self.doc_end(hi_cu, lo_cu, d), start))
        return self.derive(kvh, start, dlen, self.u(b.mul(t, c(BM))))

    def locate(self, rank: Value, sc) -> dict:
        """Item rank -> (kvh, doc start, doc length, first row). Items are KV-head fastest, then 256-row blocks in
        document order, each document's blocks heaviest (last) first."""
        b, c, G = self.b, self.c, self.G
        if self.spec.order == "global":
            return self.locate_global(rank, sc)
        if self.spec.order == "band":
            return self.locate_band(rank, sc)
        if self.spec.order == "gsel":  # runtime-G binary: global order for G <= order_gmax, document order above
            keys = ("kvh", "start", "dlen", "row0")
            d = self.locate_doc(rank, sc[:4])

            def global_order(_):
                g = self.locate_global(rank, sc)
                return [g[k] for k in keys]
            r = self.cond(b.cmp_le(self.cG, c(self.spec.order_gmax)), [d[k] for k in keys], global_order)
            return self.derive(*[self.u(x) for x in r])
        if self.spec.order in ("auto", "auto2"):
            keys = ("kvh", "start", "dlen", "row0")
            d = self.locate_doc(rank, sc[:4])  # cheap; the global search runs only for ragged / small-doc packs

            def global_order(_):
                g = self.locate_global(rank, sc)
                return [g[k] for k in keys]
            use_doc = self.uniform if self.spec.order == "auto" else b.land(
                self.uniform, b.cmp_ge(b.mul(self.max_rb, self.n_kvh), self.P))
            r = self.cond(b.lnot(use_doc), [d[k] for k in keys], global_order)
            return self.derive(*[self.u(x) for x in r])
        return self.locate_doc(rank, sc)

    def locate_doc(self, rank: Value, sc) -> dict:
        b, c, G = self.b, self.c, self.G
        lo, hi, cum, doc = self.sc_get(sc)
        w = b.div(rank, self.n_kvh)
        kvh = b.sub(rank, b.mul(w, self.n_kvh))
        below = b.land(doc, b.cmp_le(cum, w))
        bal = b.wave_ballot(b.zext(below, I32))
        d = self.u(b.inline_asm("s_bcnt1_i32_b64 $0, $1", "=s,s", [bal], I32))
        d_end = self.u(b.readlane(cum, d))
        start = self.u(b.readlane(lo, d))
        dlen = self.u(b.sub(self.doc_end(hi, lo, d), start))
        tile = b.sub(b.sub(d_end, c(1)), w)
        return self.derive(self.u(kvh), start, dlen, self.u(b.mul(tile, c(BM))))

    def derive(self, kvh, start, dlen, row0) -> dict:
        b, c, G = self.b, self.c, self.G
        row_end = b.smin(b.add(row0, c(BM)), b.mul(dlen, self.cG))
        kv_len = b.add(self.gdiv(b.sub(row_end, c(1))), c(1)) if self.spec.causal else dlen
        n_kv = b.div(b.add(kv_len, c(BN - 1)), c(BN))
        kvb = b.mul(kvh, c(D * 2))
        return {
            "kvh": kvh, "start": start, "dlen": dlen, "row0": row0, "row_end": self.u(row_end),
            "kv_len": self.u(kv_len),
            "n_kv": self.u(n_kv),
            "k_src": self.u(b.add(b.mul(b.mul(start, self.stride_k), c(2)), kvb)),
            "v_src": self.u(b.add(b.mul(b.mul(start, self.stride_v), c(2)), kvb)),
        }

    # ----- data movement -----
    def k_dma_tile(self, tile_off: Value, buf_off: Value) -> None:
        """This wave's 4 DMAs of one K tile into the K buffer at byte offset buf_off."""
        b, c = self.b, self.c
        for i in range(DMA_STEPS):
            quad = b.add(self.k_q0, c(4 * (i // 2)))
            dst = b.add(b.add(c(K_OFF), buf_off), b.mul(quad, c(K_QUAD)))
            if self.spec.dma_fold:  # the wave's quad k_q0 is in the lane offset
                blk = b.add(b.mul(c(16 * (i // 2)), b.mul(self.stride_k, c(2))),
                            c(256 * (i % 2) + DMA_SHIFT - (i % 2) * 1024))
            else:
                blk = b.add(b.mul(b.mul(quad, c(4)), b.mul(self.stride_k, c(2))),
                            c(256 * (i % 2) + DMA_SHIFT - (i % 2) * 1024))
            self.dma(self.k_rsrc, self.u(dst), self.k_dma, self.u(b.add(tile_off, blk)), (i % 2) * 1024)

    def v_dma_tile(self, tile_off: Value, buf_off: Value, last: Optional[Value] = None) -> None:
        """This wave's 4 V DMAs of one tile. With `last` (the tile's last valid key) rows past it re-load row `last`
        of the same document (finite V under the zero P of masked keys; no other document's rows)."""
        b, c = self.b, self.c
        dst = self.u(b.add(b.add(c(V_OFF), buf_off), b.mul(self.wave, c(DMA_STEPS * 1024))))
        if last is None:
            for i in range(DMA_STEPS):
                if self.spec.dma_fold:  # g // 2 = 2 wave + i // 2 with the wave's part in the lane offset; g % 2 = i % 2
                    blk = b.add(b.mul(c(i // 2), b.mul(self.stride_v, c(8))), c((i % 2) * 256 + DMA_SHIFT - i * 1024))
                else:
                    g = b.add(b.mul(self.wave, c(4)), c(i))
                    blk = b.add(b.add(b.mul(b.div(g, c(2)), b.mul(self.stride_v, c(8))), b.mul(b.mod(g, c(2)), c(256))),
                                c(DMA_SHIFT - i * 1024))
                self.dma(self.v_rsrc, dst, self.v_dma, self.u(b.add(tile_off, blk)), i * 1024)
        else:
            ln = self.pin(b.lane_id())
            lane_part = b.mul(b.add(b.mul(b.div(ln, c(16)), c(4)), b.mod(ln, c(4))), c(16))
            for i in range(DMA_STEPS):
                key = b.smin(b.add(b.add(b.mul(self.wave, c(8)), c(4 * (i // 2))), b.mod(b.div(ln, c(4)), c(4))),
                             last)
                voff = b.add(b.add(b.mul(key, b.mul(self.stride_v, c(2))), lane_part),
                             c((i % 2) * 256 + DMA_SHIFT - i * 1024))
                self.dma(self.v_rsrc, dst, voff, tile_off, i * 1024)

    def q_offset(self, it: dict) -> Value:
        b, c, G = self.b, self.c, self.G
        ln = self.pin(b.lane_id())
        row = b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), b.mod(ln, c(32)))
        return b.add(b.mul(b.add(b.mul(b.add(it["start"], self.gdiv(row)), self.stride_q),
                                 b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(row)), c(D))), c(2)),
                     b.mul(b.div(ln, c(32)), c(16)))

    def load_q_frag(self, q_off: Value, ks: int) -> Value:
        b, c = self.b, self.c
        return b.vec_bitcast(b.buffer_load_vN(self.q_rsrc, b.add(q_off, c(ks * 32)), c(0), I32, 4,
                                              coherency=self.q_bits()), V8BF)

    def load_q_park(self, q_off: Value) -> None:
        b, c = self.b, self.c
        for j, ks in enumerate(self.spec.park):
            dst = self.u(b.add(b.mul(self.qp_el, c(self.EB)), c(j * 1024)))
            self.dma(self.q_rsrc, dst, b.add(q_off, c(ks * 32)), c(0), 0)

    def load_q(self, it: dict) -> List[Optional[Value]]:
        """Item `it`'s Q: 12 k-step fragments into VGPRs, the parked ones DMA'd into this wave's LDS park."""
        b, c, G = self.b, self.c, self.G
        s = self.spec
        ln = self.pin(b.lane_id())
        row = b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), b.mod(ln, c(32)))
        q_off = b.add(b.mul(b.add(b.mul(b.add(it["start"], self.gdiv(row)), self.stride_q),
                                  b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(row)), c(D))), c(2)),
                      b.mul(b.div(ln, c(32)), c(16)))
        frags: List[Optional[Value]] = []
        for ks in range(QK_STEPS):
            if ks in s.park:
                j = s.park.index(ks)
                dst = self.u(b.add(b.mul(self.qp_el, c(self.EB)), c(j * 1024)))
                self.dma(self.q_rsrc, dst, b.add(q_off, c(ks * 32)), c(0), 0)
                frags.append(None)
            else:
                v = b.buffer_load_vN(self.q_rsrc, b.add(q_off, c(ks * 32)), c(0), I32, 4, coherency=self.q_bits())
                frags.append(b.vec_bitcast(v, V8BF))
        return frags

    # ----- phases -----
    def k_read(self, kbase: Tuple[Value, Value], n: int) -> Value:
        if "nokread" in self.spec.diag and n >= 2:
            n = n % 2
        ks, blk = n // 2, n % 2
        imm = (blk * 8 * K_QUAD + (ks // 2) * 256) // self.EB
        return self.b.smem_load_vN(self.lds, self.b.add_nuw(kbase[ks % 2], self.c(imm)), dtype=BF16, n=8)

    def v_read(self, vbase: Value, n: int) -> Value:
        b = self.b
        if "novread" in self.spec.diag:
            n = n % D_CHUNKS
        ks, dc = n // D_CHUNKS, n % D_CHUNKS
        imm = (8192 * ks + 256 * dc) // self.EB
        lo = b.ds_read_tr16_b64(self.lds, b.add_nuw(vbase, self.c(imm)), dtype=BF16)
        hi = b.ds_read_tr16_b64(self.lds, b.add_nuw(vbase, self.c(imm + 4096 // self.EB)), dtype=BF16)
        return b.vec_concat(lo, hi)

    def q_read(self, j: int) -> Value:
        return self.b.smem_load_vN(self.lds, self.b.add_nuw(self.qp_base, self.c(j * 1024 // self.EB)), dtype=BF16,
                                   n=8)

    def pv_seq(self):
        s = self.spec
        order = s.pv_order or ((2, 3, 0, 1) if s.pre else (0, 1, 2, 3))
        return [(ks, dc) for ks in order for dc in range(D_CHUNKS)]

    def pre_v_reads(self, vbase):
        return [self.v_read(vbase, ks * D_CHUNKS + dc) for ks, dc in self.pv_seq()[:self.spec.pre]]

    def m_phase(self, p_frags, o, q_frags, kbase, vbase, tail=False, pre_frags=(), q_load=None, hooks=None):
        """PV(previous tile) from the V buffer at vbase, then (unless tail) QK(this tile) from the K buffer at kbase
        (k-step major, blocks alternating). Operand reads are issued `ahead` MFMAs before their MFMA; the first
        len(pre_frags) V fragments were read at the end of the previous V phase."""
        s, b = self.spec, self.b
        if s.setprio:
            b.s_setprio(1)
        seq = self.pv_seq()
        pre_frags = list(pre_frags)
        thunks = [((lambda f=pre_frags[i]: (f, None)) if i < len(pre_frags) else
                   (lambda ks=ks, dc=dc: (self.v_read(vbase, ks * D_CHUNKS + dc), None)))
                  for i, (ks, dc) in enumerate(seq)]
        if not tail:
            for n in range(KV_BLOCKS * QK_STEPS):
                ks = n // 2
                if ks in s.park and n % 2 == 0:
                    thunks.append(lambda n=n, j=s.park.index(ks): (self.k_read(kbase, n), self.q_read(j)))
                else:
                    thunks.append(lambda n=n: (self.k_read(kbase, n), None))
        frags = {}
        issued = 0

        def issue_to(n):
            nonlocal issued
            want = min(len(thunks), n + s.ahead + 1, s.start + 2 * n + 1)
            while issued < want:
                frags[issued] = thunks[issued]()
                issued += 1

        o = list(o)
        for n in range(PV_STEPS * D_CHUNKS):
            ks, dc = seq[n]
            issue_to(n)
            pb = b.vec_bitcast(p_frags[ks], V8BF)
            o[dc] = b.mfma_f32_32x32x16_bf16(frags[n][0], pb, o[dc])
            b.sched_barrier(0)
            if hooks and n in hooks:
                hooks[n]()
                b.sched_barrier(0)
        if tail:
            return None, o
        sacc = [b.zero_vec_f32(16) for _ in range(KV_BLOCKS)]
        qcur = None
        newq = {}
        for n in range(KV_BLOCKS * QK_STEPS):
            ks, blk = n // 2, n % 2
            issue_to(32 + n)
            kf, qf = frags[32 + n]
            if qf is not None:
                qcur = qf
            qop = qcur if ks in s.park else q_frags[ks]
            sacc[blk] = b.mfma_f32_32x32x16_bf16(kf, qop, sacc[blk])
            b.sched_barrier(0)
            if hooks and 32 + n in hooks:
                hooks[32 + n]()
                b.sched_barrier(0)
            if q_load is not None and blk == 1 and ks not in s.park:
                newq[ks] = q_load(ks)  # this fragment's last use is the MFMA just issued
                b.sched_barrier(0)
        if q_load is not None:
            return sacc, o, newq
        return sacc, o

    def max16(self, v: Value) -> Value:
        b = self.b
        x = [b.vec_extract(v, i) for i in range(16)]
        a = [b.fmax(b.fmax(x[3 * j], x[3 * j + 1]), x[3 * j + 2]) for j in range(5)]
        b0 = b.fmax(b.fmax(a[0], a[1]), a[2])
        b1 = b.fmax(b.fmax(a[3], a[4]), x[15])
        return b.fmax(b0, b1)

    def mask_block(self, v: Value, blk: int, rel: Value) -> Value:
        """Floor block blk's keys past the row's token (compare-free)."""
        b = self.b
        keys = [blk * 32 + (i // 4) * 8 + i % 4 for i in range(16)]
        r = b.fma(b.sitofp_f32(rel), self.f(MASK_UNIT), self.f(MASK_UNIT / 2))
        out = []
        for i in range(16):
            out.append(b.fmax(b.fmin(b.vec_extract(v, i), b.fsub(r, self.f(keys[i] * MASK_UNIT))), self.f(NEG)))
        return b.vec_pack(out, F32)

    def scale16(self, acc: Value, k: Value) -> Value:
        b = self.b
        return b.vec_pack([b.fmul(b.vec_extract(acc, i), k) for i in range(16)], F32)

    def rescale(self, m, l, o, tile_max, tile_max2):
        """Move the running max to the row max (permlane32_swap pairs lane l with l ^ 32) and rescale O and l with
        scalar multiplies (packed f32 would wait for the partner wave's MFMA run)."""
        s, b = self.spec, self.b
        a_, b_ = b.permlane32_swap(b.bitcast(tile_max, I32), b.bitcast(tile_max2, I32))
        m_new = b.fmax(b.fmax(m, b.bitcast(a_, F32)), b.bitcast(b_, F32))
        corr = b.exp2_fast(b.fmul(b.fsub(m, m_new), self.scale_log2e))
        if s.rescale_lanes == "exec":
            # only the rows whose max moved multiply (corr < 1): fewer switching lanes, same issue slots
            moved = b.fcmp("ogt", m_new, m)
            br = b.scf_if_else(moved, result_types=[l.type] + [V16F] * D_CHUNKS)
            with br as (then_ctx, else_ctx):
                with then_ctx:
                    b.scf_yield(b.vec_pack([b.fmul(b.vec_extract(l, k), corr) for k in range(s.l_parts)], F32),
                                *[self.scale16(acc, corr) for acc in o])
                with else_ctx:
                    b.scf_yield(l, *o)
            res = list(br.results)
            l, o = res[0], res[1:]
            lv = [b.vec_extract(l, k) for k in range(s.l_parts)]
        else:
            lv = [b.fmul(b.vec_extract(l, k), corr) for k in range(s.l_parts)]
            o = [self.scale16(acc, corr) for acc in o]
            l = b.vec_pack(lv, F32)
        if not s.tau_rt and s.tau == 0:
            return m_new, l, o, m_new
        l_lane = tree_sum(b, list(lv))
        thr = b.select(b.fcmp("olt", l_lane, self.f(s.l_min)), m_new, b.fadd(m_new, self.tau_raw))
        return m_new, l, o, thr

    def exps(self, sacc, m, l):
        """p = exp2(s * scale_log2e - m * scale_log2e) for the lane's 32 scores (arguments pinned), row-sum partials
        (each a pinned tree sum of the tile's terms added once), P as 4 bf16 fragments (pinned)."""
        s, b = self.spec, self.b
        vals = [b.vec_extract(sacc[blk], k) for blk in range(KV_BLOCKS) for k in range(16)]
        bias = b.fneg(b.fmul(m, self.scale_log2e))
        args = [self.pin(b.fma(vals[k], self.scale_log2e, bias)) for k in range(32)]
        p = args if "noexp" in s.diag else [b.exp2_fast(a) for a in args]
        acc = [b.vec_extract(l, k) for k in range(s.l_parts)]
        for k in range(s.l_parts):
            acc[k] = self.pin(b.fadd(acc[k], self.pin(tree_sum(b, [p[j] for j in range(k, 32, s.l_parts)]))))
        frags = []
        for ks in range(PV_STEPS):
            v = b.vec_cast_f32_to(b.vec_pack(p[8 * ks:8 * ks + 8], F32), BF16)
            frags.append(self.pin(b.vec_bitcast(v, V4I)))
        return b.vec_pack(acc, F32), frags

    def softmax(self, j, sacc, m, l, thr, o, it, token_rel, hook_mid=None, hook_late=None):
        """Mask (diagonal tiles only), max, lazy rescale, exps, row sums, P."""
        s, b, c = self.spec, self.b, self.c
        if "nosoftmax" in s.diag:
            frags = [self.pin(b.vec_bitcast(b.vec_cast_f32_to(b.vec_pack(
                [b.vec_extract(sacc[ks // 2], 8 * (ks % 2) + i) for i in range(8)], F32), BF16), V4I))
                for ks in range(PV_STEPS)]
            return m, l, thr, o, frags
        wave_tok0 = it["wave_tok0"]
        need = b.cmp_gt(b.add(b.mul(j, c(BN)), c(BN - 1)), wave_tok0)
        def masked(vs):
            rel = b.sub(token_rel if token_rel is not None else self.token_rel(it), b.mul(j, c(BN)))
            return [self.mask_block(vs[0], 0, rel), self.mask_block(vs[1], 1, rel)]
        sacc = self.cond(need, sacc, masked)
        tile_max = b.fmax(self.max16(sacc[0]), self.max16(sacc[1]))
        grow = b.fcmp("ogt", tile_max, thr)
        tile_max2 = self.pin(tile_max)
        anyg = b.cmp_ne(b.wave_ballot(b.zext(grow, I32)), b.const_i64(0))
        def resc(vs):
            m2, l2, o2, t2 = self.rescale(vs[0], vs[1], vs[2:2 + D_CHUNKS], tile_max, tile_max2)
            return [m2, l2, *o2, t2]
        r = self.cond(anyg, [m, l, *o, thr], resc)
        m, l, o, thr = r[0], r[1], r[2:2 + D_CHUNKS], r[2 + D_CHUNKS]
        if hook_mid:
            hook_mid()
        l, frags = self.exps(sacc, m, l)
        if hook_late:
            hook_late()
        return m, l, thr, o, frags

    # ----- item finalisation -----
    def finalize(self, it: dict, m: Value, l: Value, o: Sequence[Value]) -> None:
        """Normalise O, exchange to quad-contiguous 128-byte rows, store O and LSE of item `it`."""
        s, b, c, G = self.spec, self.b, self.c, self.G
        ln = self.pin(b.lane_id())
        lt = tree_sum(b, [b.vec_extract(l, k) for k in range(s.l_parts)])
        sw_a, sw_b = b.permlane32_swap(b.bitcast(lt, I32), b.bitcast(lt, I32))
        lt = b.fadd(b.bitcast(sw_a, F32), b.bitcast(sw_b, F32))  # (lane l % 32) + (lane 32 + l % 32)
        inv_l = b.rcp_fast(lt)
        words = [b.vec_bitcast(b.vec_cast_f32_to(self.scale16(o[dc], inv_l), BF16), V8I) for dc in range(D_CHUNKS)]
        ch = {}
        for q in range(D_CHUNKS // 2):
            wa, wb = words[2 * q], words[2 * q + 1]
            for g in range(4):
                mine, theirs = [], []
                for k in range(2):
                    x, y = b.permlane32_swap(b.vec_extract(wa, 2 * g + k), b.vec_extract(wb, 2 * g + k))
                    mine.append(x)
                    theirs.append(y)
                ch[(q, g)] = mine + theirs
        lb0 = b.cmp_eq(b.land(ln, c(1)), c(1))
        lb1 = b.cmp_eq(b.land(b.lshr(ln, c(1)), c(1)), c(1))

        def xchg(A, B, bit, perm):
            na, nb = [], []
            for w in range(4):
                send = b.select(bit, A[w], B[w])
                recv = b.quad_perm(send, perm)
                na.append(b.select(bit, recv, A[w]))
                nb.append(b.select(bit, B[w], recv))
            return na, nb

        c2 = {}
        for q in range(D_CHUNKS // 2):
            for mm in range(2):
                c2[(q, mm, 0)], c2[(q, mm, 1)] = xchg(ch[(q, 2 * mm)], ch[(q, 2 * mm + 1)], lb0, (1, 0, 3, 2))
        fin = {}
        for q in range(D_CHUNKS // 2):
            for r0 in range(2):
                fin[(q, r0, 0)], fin[(q, r0, 1)] = xchg(c2[(q, 0, r0)], c2[(q, 1, r0)], lb1, (2, 3, 0, 1))
        d_lane = b.mul(b.add(b.add(b.mul(b.land(ln, c(1)), c(8)), b.mul(b.land(b.lshr(ln, c(1)), c(1)), c(16))),
                             b.mul(b.land(b.lshr(ln, c(5)), c(1)), c(32))), c(2))
        wrow0 = b.add(it["row0"], b.mul(self.wave, c(ROWS)))
        for r0 in range(2):
            for r1 in range(2):
                rw = b.add(wrow0, b.add(b.mul(b.land(b.lshr(ln, c(2)), c(7)), c(4)), c(2 * r1 + r0)))
                ok = b.cmp_lt(rw, it["row_end"])
                off = b.add(b.mul(b.add(b.mul(b.add(it["start"], self.gdiv(rw)), self.stride_o),
                                        b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(rw)), c(D))), c(2)), d_lane)
                base = b.select(ok, off, self.o_lim)
                for q in range(D_CHUNKS // 2):
                    b.buffer_store_vN(self.o_rsrc, b.add(base, c(q * 128)), c(0), b.vec_pack(fin[(q, r0, r1)], I32))
        row = b.add(wrow0, b.mod(ln, c(32)))
        valid = b.land(b.cmp_lt(row, it["row_end"]), b.cmp_lt(ln, c(32)))
        loff = b.mul(b.add(b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(row)), self.stride_lse),
                           b.add(it["start"], self.gdiv(row))), c(4))
        lse = b.fma(m, self.scale, b.fmul(b.log2(lt), self.f(LN2)))
        b.buffer_store_vN(self.lse_rsrc, b.select(valid, loff, self.lse_lim), c(0), b.vec_pack([lse], F32))

    # ----- the stream -----
    def per_item(self, it: dict) -> dict:
        """Per-item values the tile body needs: the wave's first token and the lane's token offset (VGPR)."""
        b, c, G = self.b, self.c, self.G
        it = dict(it)
        # non-causal: every row sees the item's whole document
        tok0 = self.gdiv(b.add(it["row0"], b.mul(self.wave, c(ROWS)))) if self.spec.causal else b.sub(it["kv_len"], c(1))
        it["wave_tok0"] = self.u(tok0)
        return it

    def token_rel(self, it: dict) -> Value:
        b, c, G = self.b, self.c, self.G
        ln = self.pin(b.lane_id())
        row = b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), b.mod(ln, c(32)))
        tok = self.gdiv(row) if self.spec.causal else b.sub(it["kv_len"], c(1))
        return self.pin(b.sub(tok, b.mul(b.div(ln, c(32)), c(4))))

    def resolve(self, j: Value, delta: Value, cur: dict, nxt: dict, nxt2: dict, has1: Value, has2: Value):
        """Stream tile (current item, tile j) + delta (0..2) -> (item fields, tile index), clamped to the stream's
        last tile (re-fetch) past the end. SALU selects only."""
        b, c = self.b, self.c
        jj = b.add(j, delta)
        in_cur = b.cmp_lt(jj, cur["n_kv"])
        e = b.sub(jj, cur["n_kv"])
        in_nxt = b.cmp_lt(e, nxt["n_kv"])
        e2 = b.sub(e, nxt["n_kv"])
        # past the end: clamp
        cur_last = b.sub(cur["n_kv"], c(1))
        nxt_last = b.sub(nxt["n_kv"], c(1))
        use_cur = b.lor(in_cur, b.lnot(has1))
        t_cur = b.select(in_cur, jj, cur_last)
        use_nxt = b.land(b.lnot(use_cur), b.lor(in_nxt, b.lnot(has2)))
        t_nxt = b.select(in_nxt, e, nxt_last)
        out = {}
        for key in ("k_src", "v_src", "n_kv", "kv_len"):
            out[key] = self.u(b.select(use_cur, cur[key], b.select(use_nxt, nxt[key], nxt2[key])))
        out["t"] = self.u(b.select(use_cur, t_cur, b.select(use_nxt, t_nxt, e2)))
        return out

    def lds_bases(self):
        """The K (two halves) and V LDS read bases of this lane (as in build), recomputed from a pinned lane id: held
        from the prologue they would occupy three VGPRs across every item."""
        b, c, EB = self.b, self.c, self.EB
        lane = self.pin(b.lane_id())
        col, half = b.mod(lane, c(32)), b.div(lane, c(32))
        k_x = b.mod(b.div(col, c(4)), c(4))
        k_lb = b.add(b.add(b.mul(b.div(col, c(4)), c(K_QUAD)), b.mul(b.mod(col, c(4)), c(64))),
                     b.mul(b.xor(half, b.mod(k_x, c(2))), c(16)))
        kb0 = b.add(k_lb, b.mul(b.div(k_x, c(2)), c(32)))
        kb1 = b.add(k_lb, b.mul(b.sub(c(1), b.div(k_x, c(2))), c(32)))
        vb = b.add(b.add(b.mul(half, c(2048)), b.mul(b.div(b.mod(lane, c(16)), c(4)), c(64))),
                   b.add(b.mul(b.div(col, c(16)), c(32)), b.mul(b.mod(lane, c(4)), c(8))))
        return (self.pin(b.div(b.add(kb0, c(K_OFF)), c(EB))), self.pin(b.div(b.add(kb1, c(K_OFF)), c(EB))),
                self.pin(b.div(b.add(vb, c(V_OFF + V_TILE)), c(EB))))

    def issue_head(self, it: dict) -> list:
        """An item's head loads (K(0) by all waves, Q, V buffer 1 zeroed); returns the register Q fragments."""
        self.item_head_hook()
        self.k_dma_tile(it["k_src"], self.c(0))
        q = [f for f in self.load_q(it) if f is not None]
        self.zero_vbuf1(None, ns=True)
        return q

    def walk_ns(self, sc, kbase0, kbase1, vbase):
        """Per-item walk (stream=False). Item: head (K(0) by all waves, Q, V buffer 1 zeroed for PV(-1), group 1's
        halves of K(1) / V(0)), tiles, PV tail; dynamic: wave 0 lane 0 claims the next ticket before the PV tail
        and stores its rank into K buffer 1's first 16 bytes after the tail (no K read or DMA is in flight then and
        the next write of that buffer follows the next head's barrier), read by every wave after the item-end
        barrier."""
        s, b, c = self.spec, self.b, self.c
        G = self.G
        grp = self.grp
        one = c(1)
        dyn = s.schedule == "dynamic"
        n_items = self.n_items_all
        if dyn:
            rank0 = self.rank0
            bound = self.u(b.add(b.mul(b.div(b.add(n_items, b.sub(self.P, c(1))), self.P), c(2)), one))
            self.tbase = self.P  # ticket t -> rank n_prog + t (item 0 of every work-group is its block id)
        else:
            rank0 = self.item_rank(c(0))
            bound = self.trips
        slot = c((self.KOFF + self.KBUF) // self.EB)
        tk_ty = (I8, 4) if self.EB == 1 else (BF16, 2)

        def item_body(k, rank, qin=None):
            kbase0, kbase1, vbase = self.lds_bases()
            it = self.per_item(self.locate(self.u(b.smin(rank, b.sub(n_items, one))), sc))
            if "trace" in s.diag:
                w = b.mul(b.smin(k, c(62)), c(2))
                self.trace(w, rank)
                self.trace(b.add(w, one), self.clock())
            # head: K(0) by all waves, Q, zero V buffer 1 (PV(-1) multiplies it by P = 0; stale V could be NaN);
            # ns_head_early: all three were issued at the previous item's end, before its O stores
            if not s.ns_head_early:
                self.item_head_hook()
                self.k_dma_tile(it["k_src"], c(0))
            if qin is None:
                q_frags = self.load_q(it)
            else:  # ns_qpre: this item's Q was loaded under the previous item's PV tail
                qi = iter(qin)
                q_frags = [None if f in s.park else next(qi) for f in range(len(q_mask))]
            if not s.ns_head_early:
                self.zero_vbuf1(None, ns=True)
            b.s_waitcnt(vmcnt=0, lgkmcnt=0)
            self.phase_bar()
            with b.scf_if(b.cmp_eq(grp, one)):  # group 1's halves of K(1) and V(0), in its idle first slot
                self.k_dma_tile(b.add(it["k_src"], b.mul(b.smin(one, b.sub(it["n_kv"], one)),
                                                         b.mul(c(BN * 2), self.stride_k))), c(self.KBUF))
                br = b.scf_if_else(b.cmp_eq(it["n_kv"], one))
                with br as (then_ctx, else_ctx):
                    with then_ctx:
                        self.v_dma_tile(it["v_src"], c(0), b.sub(it["kv_len"], one))
                    with else_ctx:
                        self.v_dma_tile(it["v_src"], c(0))
                b.s_waitcnt(vmcnt=0)
                if s.skew:
                    self.phase_bar()
            if not s.skew:
                self.phase_bar()
            trel = None if s.trel_late else self.token_rel(it)
            zero = self.pin(self.f(0.0))
            o0, p0 = self.o_zero(zero), self.pf_zero()
            pre0 = self.pre_v_reads(vbase)
            state0 = self.mlt_init() + o0 + p0 + pre0
            nst = len(state0)

            def tile(j, iv, grouped=False):
                ist = list(iv[:nst])
                ikb0, ikb1, ivb, itt = iv[nst:]
                m, l, thr = ist[0], ist[1], ist[2]
                o = ist[3:3 + self.n_o]
                pf = ist[3 + self.n_o:3 + self.n_o + self.n_pf]
                prv = ist[3 + self.n_o + self.n_pf:]
                def dma(which):
                    """This wave's K(j + 1 + g) / V(j + g) DMAs, tiles past the item re-fetching its last tile."""
                    b.sched_barrier(0)
                    if "nodma" not in s.diag:
                        last_t = b.sub(it["n_kv"], one)
                        if "k" in which:
                            kt = b.smin(b.add(b.add(j, one), grp), last_t)
                            self.k_dma_tile(b.add(it["k_src"], b.mul(kt, b.mul(c(BN * 2), self.stride_k))), kdst)
                        if "v" in which:
                            vt = b.smin(b.add(j, grp), last_t)
                            vsrc = b.add(it["v_src"], b.mul(vt, b.mul(c(BN * 2), self.stride_v)))
                            br = b.scf_if_else(b.cmp_eq(vt, last_t))
                            with br as (then_ctx, else_ctx):
                                with then_ctx:
                                    self.v_dma_tile(vsrc, vdst, b.sub(b.sub(it["kv_len"], one), b.mul(vt, c(BN))))
                                with else_ctx:
                                    self.v_dma_tile(vsrc, vdst)
                    b.sched_barrier(0)
                mx = {"mctx": {"j": j, "it": it}} if grouped else {}
                m_dma = s.dma_m0 >= 0 and not grouped  # group 0's K / V DMAs under its M-phase MFMAs (as ASM)
                tb = b.land(itt, one)
                if m_dma:
                    if s.dma_lane_late:
                        self.make_dma_lanes()
                    kdst = self.u(b.mul(b.xor(grp, b.xor(tb, one)), c(self.KBUF)))
                    vdst = self.u(b.mul(b.xor(grp, tb), c(self.VBUF)))

                    if s.dma_spread:  # one DMA instruction per dma_spread MFMAs from dma_m0 (as ASM's PV)
                        self._dma_cap = []
                        last_t = b.sub(it["n_kv"], one)
                        kt = b.smin(b.add(j, one), last_t)
                        self.k_dma_tile(b.add(it["k_src"], b.mul(kt, b.mul(c(BN * 2), self.stride_k))), kdst)
                        vt = b.smin(j, last_t)
                        self.v_dma_tile(b.add(it["v_src"], b.mul(vt, b.mul(c(BN * 2), self.stride_v))), vdst,
                                        b.sub(b.sub(it["kv_len"], one), b.mul(vt, c(BN))))
                        caps, self._dma_cap = self._dma_cap, None
                        g0 = b.cmp_eq(grp, c(0))

                        def emit(f):
                            def h():
                                with b.scf_if(g0):
                                    f()
                            return h
                        mx["hooks"] = {s.dma_m0 + s.dma_spread * i: emit(f) for i, f in enumerate(caps)}
                    else:
                        def m_hook():
                            with b.scf_if(b.cmp_eq(grp, c(0))):
                                dma("kv")
                        mx["hooks"] = {s.dma_m0: m_hook}
                sacc, o = self.m_phase(pf, o, q_frags, (ikb0, ikb1), ivb, pre_frags=prv, **mx)
                self.phase_bar()
                if s.setprio:
                    b.s_setprio(0)
                b.sched_barrier(0)
                if not m_dma:
                    if s.dma_lane_late:
                        self.make_dma_lanes()
                    kdst = self.u(b.mul(b.xor(grp, b.xor(tb, one)), c(self.KBUF)))
                    vdst = self.u(b.mul(b.xor(grp, tb), c(self.VBUF)))

                if m_dma:
                    with b.scf_if(b.cmp_eq(grp, one)):
                        dma("kv")
                else:
                    dma("kv" if s.dma_split == 0 else "k")
                hook = (lambda: dma("v")) if s.dma_split and not m_dma else None
                m, l, thr, o, pf = self.softmax(j, sacc, m, l, thr, o, it, trel,
                                                hook_mid=hook if s.dma_split == 1 else None,
                                                hook_late=hook if s.dma_split == 2 else None)
                nkb0, nkb1, nvb = self.toggle(ikb0, ikb1, ivb, itt)
                if s.pin_toggles:
                    nvb, nkb0, nkb1 = self.pin(nvb), self.pin(nkb0), self.pin(nkb1)
                prv = self.pre_v_reads(nvb)
                b.sched_barrier(0)
                if "mut_novm" not in s.diag:  # mutant: the tile's DMAs not retired before the barrier (a race)
                    b.s_waitcnt(vmcnt=0)
                self.phase_bar()
                return [m, l, thr, *o, *pf, *prv, nkb0, nkb1, nvb, b.add(itt, one)]

            init = state0 + [kbase0, kbase1, vbase, c(0)]
            names = [f"ns{i}" for i in range(nst)] + ["nkb0", "nkb1", "nvb", "ntt"]
            # diag_skip: the tiles before the one holding the item's first row token need no mask for any wave and
            # run the plain M phase; the rest (the causal diagonal) the grouped one, with fully masked blocks skipped
            first_tok = self.gdiv(it["row0"]) if s.causal else b.sub(it["kv_len"], one)
            n_plain = self.u(b.smin(b.div(first_tok, c(BN)), it["n_kv"])) if s.diag_skip else it["n_kv"]
            inner = b.scf_for_iter(c(0), n_plain, one, list(zip(names, init)), iv_name="tile",
                                   elide_trailing_barrier=False)
            with inner as (j, iv):
                b.scf_yield(*tile(j, iv))
            res = inner.results
            if s.diag_skip:
                inner2 = b.scf_for_iter(n_plain, it["n_kv"], one, [(nm + "d", v) for nm, v in zip(names, res)],
                                        iv_name="tiled", elide_trailing_barrier=False)
                with inner2 as (j, iv):
                    b.scf_yield(*tile(j, iv, grouped=True))
                res = inner2.results
            st = res[:nst]
            m, l = st[0], st[1]
            o = st[3:3 + self.n_o]
            pf = st[3 + self.n_o:3 + self.n_o + self.n_pf]
            prv = st[3 + self.n_o + self.n_pf:]
            kb0_, kb1_, vb_ = res[nst:nst + 3]
            # PV tail (the ticket is claimed under it), the skew repaid
            if dyn:
                gate = b.cmp_lt(b.add(k, one), bound)
                tkt = self.claim(gate, word=self.home_w())
            qn = []
            if s.ns_qpre:  # the next item's Q (registers + its parked fragments) under this PV tail, as ASM does
                rn = self.item_rank(b.add(k, one))
                it_n = self.locate(self.u(b.smin(rn, b.sub(n_items, one))), sc)
                qn = [f for f in self.load_q(it_n) if f is not None]
            mx = {"mctx": {"j": it["n_kv"], "it": it}} if s.diag_skip else {}
            _, o = self.m_phase(pf, o, None, (kb0_, kb1_), vb_, tail=True, pre_frags=prv, **mx)
            if s.setprio:
                b.s_setprio(0)
            if s.skew:
                with b.scf_if(b.cmp_eq(grp, c(0))):
                    self.phase_bar()
            b.s_waitcnt(vmcnt=0)
            if dyn:
                with b.scf_if(b.land(gate, b.cmp_eq(self.wave, c(0)))):
                    r = self.ticket_rank(tkt)
                    with b.scf_if(self.is_t0):
                        b.smem_store_vN(self.lds, [slot], b.vec_bitcast(b.vec_pack([r], I32),
                                                                        VectorType(tk_ty[0], tk_ty[1])), tk_ty[1])
                b.s_waitcnt(lgkmcnt=0)
            self.phase_bar()  # item end: the next rank is published, every LDS read of this item is done
            if "race_amp" in s.diag:  # race checker: odd waves read the shared rank late (a window for racing writes)
                with b.scf_if(b.cmp_eq(b.land(self.wave, one), one)):
                    b._op("tile.s_sleep", [], attrs={"units": 3000})
            if dyn:
                v = b.smem_load_vN(self.lds, slot, dtype=tk_ty[0], n=tk_ty[1])
                nxt = self.u(b.vec_extract(b.vec_bitcast(v, VectorType(I32, 1)), 0))
                nxt = self.u(b.select(gate, nxt, n_items))
            else:
                nxt = self.item_rank(b.add(k, one))
            if s.ns_head_early:  # the next item's head under this item's O stores (LDS reads of this item are done)
                qn = self.issue_head(self.per_item(self.locate(self.u(b.smin(nxt, b.sub(n_items, one))), sc)))
            self.finalize(it, m, l, o)
            return [nxt] + qn

        q_mask = list(range(2 * 8 if s.mfma == 16 else 16))  # Q fragment slots (16 per wave in both bodies)
        if s.ns_head_early and dyn:
            it0 = self.per_item(self.locate(self.u(b.smin(rank0, b.sub(n_items, one))), sc))
            q0 = self.issue_head(it0)
            outer = b.scf_for_iter(c(0), bound, one, [("nrk", rank0)] + [(f"nq{i}", v) for i, v in enumerate(q0)],
                                   iv_name="item", elide_trailing_barrier=False)
            with outer as (k, ov):
                r = self.cond(b.cmp_lt(ov[0], n_items), list(ov), lambda vs: item_body(k, vs[0], qin=list(vs[1:])))
                b.scf_yield(*r)
            return
        if s.ns_qpre or s.ns_head_early:
            it0 = self.per_item(self.locate(self.u(b.smin(rank0, b.sub(n_items, one))), sc))
            q0 = self.issue_head(it0) if s.ns_head_early else [f for f in self.load_q(it0) if f is not None]
            outer = b.scf_for_iter(c(0), bound, one, [("nrk", rank0)] + [(f"nq{i}", v) for i, v in enumerate(q0)],
                                   iv_name="item", elide_trailing_barrier=False)
            with outer as (k, ov):
                b.scf_yield(*item_body(k, ov[0], qin=list(ov[1:])))
            return
        outer = b.scf_for_iter(c(0), bound, one, [("nrk", rank0)], iv_name="item", elide_trailing_barrier=False)
        with outer as (k, ov):
            rk = ov[0]
            if dyn:
                nr = self.cond(b.cmp_lt(rk, n_items), [rk], lambda vs: item_body(k, vs[0]))[0]
            else:
                nr = item_body(k, rk)[0]
            b.scf_yield(nr)

    def walk(self, sc, kbase0, kbase1, vbase):
        s, b, c = self.spec, self.b, self.c
        G = self.G
        grp = self.grp
        trips = self.trips
        one = c(1)

        def item(k):
            kk = b.smin(k, b.sub(trips, c(1)))
            return self.per_item(self.locate(self.item_rank(kk), sc))

        dyn = s.schedule == "dynamic"
        cd = s.carry_desc or dyn
        if dyn:
            n_items = self.n_items

            def desc(rank):
                return self.per_item(self.locate(self.u(b.smin(rank, b.sub(n_items, c(1)))), sc))
            A = s.dyn_ahead
            if s.dyn_first == "claim":
                tk = [self.claim(word=self.home_w()) for _ in range(A - 1)]  # items 1..A - 1 of this work-group
                for i in range(A - 1):
                    with b.scf_if(b.cmp_eq(self.wave, c(0))):
                        self.mbx_store(c(1 + i), self.ticket_rank(tk[i]))
            else:  # items 1..A - 1 on snake ranks; item A - 1's goes through the mailbox like a claimed one
                self.mbx_store(c(A - 1), self.snake_rank(A - 1))
            it0 = desc(self.rank0)
            n_loop_items = self.u(b.add(b.mul(b.div(b.add(n_items, b.sub(self.P, c(1))), self.P), c(2)), c(A)))
        else:
            it0 = item(c(0))
            n_loop_items = trips
        # head: K(0) by all waves, item 0's Q, then group 1 loads its halves of K(1) and V(0) in its idle slot
        self.k_dma_tile(it0["k_src"], c(0))
        q_frags = self.load_q(it0)
        b.s_waitcnt(vmcnt=0, lgkmcnt=0)
        self.phase_bar()
        if dyn:
            n_u = max(A - 2, 2)  # ranks of items 1..n_u, uniform
            if s.dyn_first == "claim":
                rks = [self.mbx_load(c(i)) for i in range(1, n_u + 1)]
            else:
                rks = [self.snake_rank(i) for i in range(1, n_u + 1)]
            for i in range(1, n_u):  # monotone: a rank at or past n_items ends the work-group's stream
                rks[i] = self.u(b.select(b.cmp_lt(rks[i - 1], n_items), rks[i], n_items))
            it1, it2 = desc(rks[0]), desc(rks[1])
            has1, has2 = b.cmp_lt(rks[0], n_items), b.cmp_lt(rks[1], n_items)
        else:
            it1 = item(c(1))
            has1 = b.cmp_gt(trips, c(1))
            it2 = item(c(2))
            has2 = b.cmp_gt(trips, c(2))
        with b.scf_if(b.cmp_eq(grp, c(1))):
            r = self.resolve(c(0), c(1), it0, it1, it2, has1, has2)
            self.k_dma_tile(b.add(r["k_src"], b.mul(r["t"], b.mul(c(BN * 2), self.stride_k))), c(self.KBUF))
            last0 = b.cmp_eq(it0["n_kv"], c(1))
            br = b.scf_if_else(last0)
            with br as (then_ctx, else_ctx):
                with then_ctx:
                    self.v_dma_tile(it0["v_src"], c(0), b.sub(it0["kv_len"], c(1)))
                with else_ctx:
                    self.v_dma_tile(it0["v_src"], c(0))
            b.s_waitcnt(vmcnt=0)
            if s.skew:
                self.phase_bar()
        if not s.skew:
            self.phase_bar()

        zero = self.pin(self.f(0.0))
        o0, p0 = self.o_zero(zero), self.pf_zero()
        pre0 = [self.v_read(vbase, ks * D_CHUNKS + dc) for ks, dc in self.pv_seq()[:s.pre]]
        state0 = self.mlt_init() + o0 + p0 + pre0
        nq = [qf for qf in q_frags if qf is not None]
        nst = len(state0)
        bases0 = [kbase0, kbase1, vbase]

        outer = b.scf_for_iter(c(0), n_loop_items, one,
                               [(f"st{i}", v) for i, v in enumerate(state0)]
                               + [(f"q{i}", v) for i, v in enumerate(nq)]
                               + [("kb0", kbase0), ("kb1", kbase1), ("vb", vbase), ("tt", c(0))]
                               + [("pr0", it0["row0"]), ("pst", it0["start"]), ("pkv", it0["kvh"]),
                                  ("pre", it0["row_end"])]
                               + ([("d1kv", it0["kvh"]), ("d1st", it0["start"]), ("d1ln", it0["dlen"]),
                                   ("d1r0", it0["row0"]), ("d2kv", it1["kvh"]), ("d2st", it1["start"]),
                                   ("d2ln", it1["dlen"]), ("d2r0", it1["row0"])] if cd else [])
                               + ([(f"rk{i}", v) for i, v in enumerate([self.rank0] + rks[:A - 2])] if dyn else []),
                               iv_name="item", elide_trailing_barrier=False)
        with outer as (k, ov):
            st = list(ov[:nst])
            qv = list(ov[nst:nst + len(nq)])
            kb0_, kb1_, vb_, tt = ov[nst + len(nq):nst + len(nq) + 4]
            prev = dict(zip(("row0", "start", "kvh", "row_end"), ov[nst + len(nq) + 4:nst + len(nq) + 8]))
            if dyn:
                dv = ov[nst + len(nq) + 8:nst + len(nq) + 16]
                R = list(ov[nst + len(nq) + 16:nst + len(nq) + 16 + A - 1])
                if A >= 4:  # R[A - 2] was loaded raw at the previous item's start
                    R[A - 2] = self.u(b.select(b.cmp_lt(R[A - 3], n_items), self.u(R[A - 2]), n_items))
                    nxt_raw = [self.mbx_load(b.land(b.add(k, c(A - 1)), c(7)), raw=True)]  # stored during item k - 1
                else:  # A == 3: item k + 2's rank (stored during item k - 1) is needed now
                    R.append(self.u(b.select(b.cmp_lt(R[1], n_items),
                                             self.mbx_load(b.land(b.add(k, c(2)), c(7))), n_items)))
                    nxt_raw = []
                rk0, rk1, rk2 = R[0], R[1], R[2]
                valid = b.cmp_lt(rk0, n_items)
                cur = self.per_item(self.derive(*dv[0:4]))
                nx1 = self.per_item(self.derive(*dv[4:8]))
                nx2 = desc(rk2)
                h1 = b.cmp_lt(rk1, n_items)
                h2 = b.cmp_lt(rk2, n_items)
                gate = b.land(b.cmp_lt(R[-1], n_items), b.cmp_lt(b.add(k, c(A)), n_loop_items))
                tkt5 = self.claim(gate, word=self.home_w())  # item k + A
                slot5 = b.land(b.add(k, c(A)), c(7))
            elif s.carry_desc:
                dv = ov[nst + len(nq) + 8:]
                cur = self.per_item(self.derive(*dv[0:4]))
                nx1 = self.per_item(self.derive(*dv[4:8]))
                nx2 = item(b.add(k, c(2)))
            else:
                cur = item(k)
                nx1 = item(b.add(k, c(1)))
                nx2 = item(b.add(k, c(2)))
            if not dyn:
                h1 = b.cmp_lt(b.add(k, c(1)), trips)
                h2 = b.cmp_lt(b.add(k, c(2)), trips)
            trel = None if s.trel_late else self.token_rel(cur)
            if "trace" in s.diag:
                w = b.mul(b.smin(k, c(62)), c(2))
                with b.scf_if(valid if dyn else b.cmp_lt(k, trips)):
                    self.trace(w, rk0 if dyn else self.item_rank(k))
                    self.trace(b.add(w, c(1)), self.clock())
            def tile(j, iv, last, first_tile=None):
                """One 64-key tile: M phase, barrier, V phase, barrier. last: None = decided at run time (the tile
                loop), False = not the item's last tile, True = the item's peeled last tile."""
                ist = list(iv[:nst])
                iq = list(iv[nst:nst + len(nq)])
                ikb0, ikb1, ivb, itt = iv[nst + len(nq):]
                m, l, thr = ist[0], ist[1], ist[2]
                o = ist[3:3 + self.n_o]
                pf = ist[3 + self.n_o:3 + self.n_o + self.n_pf]
                prv = ist[3 + self.n_o + self.n_pf:]
                qf_full, qi = [], 0
                for ks in range(QK_STEPS):
                    if ks in s.park:
                        qf_full.append(None)
                    else:
                        qf_full.append(iq[qi])
                        qi += 1
                dst_cache = []

                def dsts():
                    """(K, V) DMA buffer offsets of this wave's next DMAs (emitted where first needed)."""
                    if not dst_cache:
                        tb = b.land(itt, one)  # this tile's K buffer parity
                        dst_cache.append((self.u(b.mul(b.xor(grp, b.xor(tb, one)), c(self.KBUF))),
                                          self.u(b.mul(b.xor(grp, tb), c(self.VBUF)))))
                    return dst_cache[0]

                def kdst_():
                    return dsts()[0]

                def vdst_():
                    return dsts()[1]

                def dma_general(which):
                    if "k" in which:
                        rk = self.resolve(j, b.add(grp, one), cur, nx1, nx2, h1, h2)
                        self.k_dma_tile(b.add(rk["k_src"], b.mul(rk["t"], b.mul(c(BN * 2), self.stride_k))), kdst_())
                    if "v" in which:
                        rv = self.resolve(j, grp, cur, nx1, nx2, h1, h2)
                        vsrc = b.add(rv["v_src"], b.mul(rv["t"], b.mul(c(BN * 2), self.stride_v)))
                        vlast = b.cmp_eq(rv["t"], b.sub(rv["n_kv"], one))
                        br = b.scf_if_else(vlast)
                        with br as (then_ctx, else_ctx):
                            with then_ctx:
                                self.v_dma_tile(vsrc, vdst_(), b.sub(b.sub(rv["kv_len"], one), b.mul(rv["t"], c(BN))))
                            with else_ctx:
                                self.v_dma_tile(vsrc, vdst_())

                def dma_part(which):
                    """This wave's K(t + 1 + g) and / or V(t + g) DMAs."""
                    b.sched_barrier(0)
                    if "nodma" in s.diag:
                        pass
                    elif s.dma_fast and not last:
                        # K(t + 1 + g) and V(t + g) both inside this item, V not its last tile: j + 2 < n_kv
                        fast = b.cmp_lt(b.add(j, c(2)), cur["n_kv"])
                        br = b.scf_if_else(fast)
                        with br as (then_ctx, else_ctx):
                            with then_ctx:
                                if "k" in which:
                                    kt = b.add(b.add(j, one), grp)
                                    self.k_dma_tile(b.add(cur["k_src"], b.mul(kt, b.mul(c(BN * 2), self.stride_k))),
                                                    kdst_())
                                if "v" in which:
                                    vt = b.add(j, grp)
                                    self.v_dma_tile(b.add(cur["v_src"], b.mul(vt, b.mul(c(BN * 2), self.stride_v))),
                                                    vdst_())
                            with else_ctx:
                                dma_general(which)
                    else:
                        dma_general(which)
                    b.sched_barrier(0)

                m_hooks = {}
                if s.dma_m0 >= 0:
                    dsts()  # buffer offsets at the tile's top level (used by the M-phase hook and the V phase)
                if s.dma_m0 >= 0:  # group 0 issues its K(t + 1) / V(t) DMAs inside its M phase (buffers free since
                    #                the previous barrier; retired by the vmcnt(0) at the end of its V phase)
                    def m_dma():
                        with b.scf_if(b.cmp_eq(grp, c(0))):
                            if s.dma_lane_late:
                                self.make_dma_lanes()
                            dma_part("kv")
                    m_hooks[s.dma_m0] = m_dma
                if last and s.q_in_m:
                    q_off_n = self.q_offset(nx1)
                    sacc, o, newq = self.m_phase(pf, o, qf_full, (ikb0, ikb1), ivb, pre_frags=prv,
                                                 q_load=lambda ks: self.load_q_frag(q_off_n, ks), hooks=m_hooks)
                    iq = [newq[ks] for ks in range(QK_STEPS) if ks not in s.park]
                else:
                    sacc, o = self.m_phase(pf, o, qf_full, (ikb0, ikb1), ivb, pre_frags=prv, hooks=m_hooks)
                self.phase_bar()
                # ---- phase V ----
                if s.setprio:
                    b.s_setprio(0)
                b.sched_barrier(0)
                def do_restart(m, l, thr, o):
                    # first tile of an item: store the previous item, restart the softmax state
                    first = b.cmp_eq(j, c(0)) if first_tile is None else None
                    pass
                    def restart(vs):
                        with b.scf_if(b.cmp_gt(k, c(0))):
                            self.finalize(prev, vs[0], vs[1], vs[3:])
                        z = self.pin(self.f(0.0))
                        zo = self.o_zero(z)
                        return self.mlt_init() + zo
                    if first_tile is None:
                        r = self.cond(first, [m, l, thr, *o], restart)
                    elif first_tile:
                        r = restart([m, l, thr, *o])
                    else:
                        r = [m, l, thr, *o]
                    return r[0], r[1], r[2], r[3:]
                if s.fin_first:  # the previous item's O stores first: they drain under this V phase
                    m, l, thr, o = do_restart(m, l, thr, o)
                if s.dma_m0 < 0:  # the original order: parity, lane offsets, buffer offsets
                    tb = b.land(itt, one)
                    if s.dma_lane_late:
                        self.make_dma_lanes()
                    dst_cache.append((self.u(b.mul(b.xor(grp, b.xor(tb, one)), c(self.KBUF))),
                                      self.u(b.mul(b.xor(grp, tb), c(self.VBUF)))))
                elif s.dma_lane_late:
                    self.make_dma_lanes()
                if s.dma_m0 >= 0:
                    with b.scf_if(b.cmp_eq(grp, c(1))):
                        dma_part("kv")
                else:
                    dma_part("kv" if s.dma_split == 0 else "k")
                # next item's Q in this item's last V phase (Q of this item is dead after QK of the last tile)
                if last is None:
                    is_last = b.land(b.cmp_eq(j, b.sub(cur["n_kv"], one)), h1)
                    iq = self.cond(is_last, iq, lambda vs: [x for x in self.load_q(nx1) if x is not None])
                elif last and s.q_in_m:
                    self.load_q_park(q_off_n)
                elif last:
                    iq = self.cond(h1, iq, lambda vs: [x for x in self.load_q(nx1) if x is not None])
                if not s.fin_first:
                    m, l, thr, o = do_restart(m, l, thr, o)
                hook = (lambda: dma_part("v")) if s.dma_split else None
                m, l, thr, o, pf = self.softmax(j, sacc, m, l, thr, o, cur, trel,
                                                hook_mid=hook if s.dma_split == 1 else None,
                                                hook_late=hook if s.dma_split == 2 else None)
                nkb0, nkb1, nvb = self.toggle(ikb0, ikb1, ivb, itt)
                if s.pin_toggles:
                    nvb, nkb0, nkb1 = self.pin(nvb), self.pin(nkb0), self.pin(nkb1)
                prv = self.pre_v_reads(nvb)
                b.sched_barrier(0)
                if dyn and first_tile is not False:  # the rank claimed at this item's start, before the barrier
                    fcond = b.land(gate, b.cmp_eq(self.wave, c(0)))
                    if first_tile is None:
                        fcond = b.land(b.cmp_eq(j, c(0)), fcond)
                    with b.scf_if(fcond):
                        self.mbx_store(slot5, self.ticket_rank(tkt5))
                if s.q_wait == "dma" and last is None:
                    nql = QK_STEPS  # 12 VGPR loads + the parked DMAs, issued after this phase's K / V DMAs
                    br = b.scf_if_else(is_last)
                    with br as (then_ctx, else_ctx):
                        with then_ctx:
                            b.s_waitcnt(vmcnt=nql)
                        with else_ctx:
                            b.s_waitcnt(vmcnt=0)
                elif "mut_novm" not in s.diag:  # mutant: the tile's DMAs not retired before the barrier (a race)
                    b.s_waitcnt(vmcnt=0)
                self.phase_bar()
                return [m, l, thr, *o, *pf, *prv, *iq, nkb0, nkb1, nvb, b.add(itt, one)]

            n_loop = b.sub(cur["n_kv"], one) if s.peel_last else cur["n_kv"]
            if dyn:
                n_loop = self.u(b.select(valid, n_loop, c(0)))
            loop_in = list(st) + list(qv) + [kb0_, kb1_, vb_, tt]
            j0 = c(0)
            if s.peel_first:  # tile 0 of the item (a valid item has at least one tile)
                if dyn:
                    loop_in = self.cond(valid, loop_in, lambda vs: tile(c(0), vs, None, True))
                else:
                    loop_in = tile(c(0), loop_in, None, True)
                j0 = one
            inner = b.scf_for_iter(j0, n_loop, one,
                                   [(f"is{i}", v) for i, v in enumerate(loop_in[:nst])]
                                   + [(f"iq{i}", v) for i, v in enumerate(loop_in[nst:nst + len(qv)])]
                                   + list(zip(("ikb0", "ikb1", "ivb", "itt"), loop_in[nst + len(qv):])),
                                   iv_name="tile", elide_trailing_barrier=False)
            with inner as (j, iv):
                b.scf_yield(*tile(j, iv, False if s.peel_last else None, False if s.peel_first else None))
            if s.peel_last:
                if dyn:  # an invalid (past the stream's end) item runs no tile, the peeled one included
                    res = self.cond(valid, list(inner.results), lambda vs: tile(b.sub(cur["n_kv"], one), vs, True))
                else:
                    res = tile(b.sub(cur["n_kv"], one), inner.results, True)
            else:
                res = inner.results
            pv_ = [cur["row0"], cur["start"], cur["kvh"], cur["row_end"]]
            if dyn:
                pv_ = [self.u(b.select(valid, x, prev[kk])) for x, kk in zip(pv_, ("row0", "start", "kvh", "row_end"))]
            b.scf_yield(*res, *pv_,
                        *([nx1["kvh"], nx1["start"], nx1["dlen"], nx1["row0"],
                           nx2["kvh"], nx2["start"], nx2["dlen"], nx2["row0"]] if cd else []),
                        *((R[1:] + nxt_raw) if dyn else []))
        res = outer.results
        st = res[:nst]
        m, l, thr = st[0], st[1], st[2]
        o = st[3:3 + self.n_o]
        pf = st[3 + self.n_o:3 + self.n_o + self.n_pf]
        prv = st[3 + self.n_o + self.n_pf:]
        kb0_, kb1_, vb_ = res[nst + len(nq):nst + len(nq) + 3]
        last = dict(zip(("row0", "start", "kvh", "row_end"), res[nst + len(nq) + 4:nst + len(nq) + 8]))
        _, o = self.m_phase(pf, o, None, (kb0_, kb1_), vb_, tail=True, pre_frags=prv)
        if s.setprio:
            b.s_setprio(0)
        if s.skew:
            with b.scf_if(b.cmp_eq(grp, c(0))):
                self.phase_bar()
        self.finalize(last, m, l, o)


def build_attention_varlen_hd256(spec: VarlenHd256Spec, *, arch: str = "gfx950") -> KernelDef:
    if arch != "gfx950":
        raise ValueError("attention_varlen_hd256 is gfx950-only")
    ok, why = validate_spec(spec)
    if not ok:
        raise ValueError(why)
    if spec.mfma == 16:
        from .attention_varlen_hd256_m16 import Kernel16, Kernel16T
        return (Kernel16T if spec.m16_tiled else Kernel16)(spec).build()
    return _Kernel(spec).build()


ARG_ORDER = ("Q", "K", "V", "O", "LSE", "CU", "n_docs", "n_kvh", "n_prog", "stride_q", "stride_k", "stride_v",
             "stride_o", "stride_lse", "q_bytes", "k_bytes", "v_bytes", "o_bytes", "lse_bytes", "scale", "scale_log2e")
