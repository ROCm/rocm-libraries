# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 FP8 block-scale GEMM for small M with the activation quantization fused in (producer fusion).

``C = skinny(quant(A), sa, B, sb)``: A is bf16 ``[M, K]`` row major; every 128-element K group of a row is quantized in
registers the way aiter's ``per_group_quant_hip(x, fp8, group_size=128)`` does it (``dynamic_per_group_scaled_quant``
with fp32 scales on gfx950):

* ``amax = max(1e-10, max |x|)`` over the group (bf16 widened exactly; NaN elements are skipped by ``fmax``),
* ``s = amax * f32(1 / 448)`` (the group's fp32 scale, the GEMM's ``sa``),
* ``inv = 1 / s`` (IEEE, correctly rounded),
* ``q = cvt_fp8_e4m3(clamp(x * inv, -448, 448))`` (f32 multiply, round to nearest even, OCP e4m3fn).

The kernel is :mod:`.skinny`'s direct-load path (``lds=0``) with two hooks replaced: the A loads fetch the bf16 bytes of
the lane's fragment (32 elements: 4 x 16 bytes), and ``_consume`` quantizes a tile right before its MFMAs (the next
tiles' loads are already in flight). The MFMA A operand lane ``l`` holds row ``l % 16`` and the bytes of K group slots
``g = l / 16`` (native: ``[16 g, +16)`` and ``[64 + 16 g, +16)``; lane32: ``[32 g, +32)``), so the four lanes
``l % 16 + 16 j`` together hold one row's group: the amax is reduced over them with an XOR-16 swizzle and a
``v_permlane32_swap``. Every wave quantizes the A rows it needs (M is small: the redundancy across the waves that own
other column blocks is cheap); the scale ``s`` replaces the loaded ``sa`` in the per-K-tile retire, so with
bitwise-equal fp8 A and scales C is bitwise equal to aiter's quant followed by the unfused :mod:`.skinny` kernel of
the same configuration.

Kernel arguments: ``a`` (bf16 A), ``b, c, sa`` (unused, kept for the launch ABI), ``sb, M`` (+ ``ws, cnt`` with split-K)
(+ ``qa, qs`` with ``qdebug``: the produced fp8 A ``[M, K]`` and scales ``[M, K/128]`` written by the waves of column
block 0, for a bitwise comparison with aiter's quant output).
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Tuple

from rocke.core.ir import F32, I8, I32, I64, KernelDef, PtrType, Value, VectorType

from .skinny import CACHE_NT, CP_WT, SkinnySpec, _Skinny, validate_skinny

ARCH = "gfx950"
INV_FP8_MAX = struct.unpack("<f", struct.pack("<f", 1.0 / 448.0))[0]  # f32(1 / 448), as aiter's inverted_DTYPE_MAX
AMAX_FLOOR = struct.unpack("<f", struct.pack("<f", 1e-10))[0]  # aiter::kAmaxFloor
Q_MUTANTS = ("none", "q_norcp", "q_nolane", "q_group", "q_noxor32", "q_nopoll", "q_noreset")


@dataclass(frozen=True)
class SkinnyQSpec(SkinnySpec):
    qxlane: str = "swz"  # cross-lane amax: "swz" (ds_swizzle xor 16 + v_permlane32_swap) | "bperm" (ds_bpermute x2)
    qamax: str = "max3"  # in-lane amax chain: "max3" (v_max3_f32) | "max" (v_max_f32)
    qrcp: str = "ieee"  # reciprocal: "ieee" (correctly rounded 1 / s, aiter's) | "rcp" (v_rcp_f32, not aiter's)
    qclamp: int = 1  # 1: clamp to [-448, 448] before the convert (aiter's v_med3_f32); 2: max(p, -448) only, which
    #   gives the same bytes for every input (|x * inv| <= 448 (1 + 4 ulp) rounds to +-448 anyway, and IEEE max maps a
    #   NaN product to -448 as med3 does); 0: none (bitwise only for finite inputs: NaN products stay NaN)
    qdebug: int = 0  # also write the produced fp8 A and scales (qa, qs)
    qsched: int = 1  # scheduling barriers around each M tile's quantization (bounds the live f32 values)
    qform: str = "hold"  # "hold": the 32 widened f32 stay live from the amax to the convert; "stream": the amax pass
    #   widens transiently, the convert pass widens again from an opaque copy of the raw dwords (fewer live VGPRs)
    qshare: int = 0  # 1: the waves of a work-group split the A tiles (wave w quantizes M tiles w, w + waves, ...),
    #   pass the fp8 fragments + scales through LDS (2 slots, one barrier per K tile): each A group quantized once
    #   per work-group instead of once per wave
    qadepth: int = 0  # >0: the bf16 A of tile t + qadepth is fetched while tile t computes (its own FIFO, separate from
    #   B's depth; A is small and L2-resident, so a shallow A queue frees VGPRs for a deep B queue); 0: A rides
    #   with B at `depth`. Straight-line K only.
    qglobal: int = 0  # 1: the quantization is done once per launch, spread over every wave of the grid, into a
    #   workspace (fp8 A [M, K], scales in sa_layout); the GEMM then runs the unfused path on it, each K tile behind a
    #   per-tile ready counter (producers: write-through stores + an arrival atomic; consumers: s_load glc poll,
    #   coherent loads). Self-resetting (the last wave to finish zeroes the counters). Needs every work-group of the
    #   grid resident at once (the launcher refuses larger grids). 2: one counter for all items, each wave waits once
    #   (before its first A load) instead of polling every K tile.
    qmutant: str = "none"


QK_KNOBS: Dict[str, Tuple] = {
    "qxlane": ("swz", "bperm"),
    "qamax": ("max3", "max"),
    "qrcp": ("ieee", "rcp"),
    "qclamp": (0, 1, 2),
    "qdebug": (0, 1),
    "qsched": (0, 1),
    "qform": ("hold", "stream"),
    "qshare": (0, 1),
    "qadepth": (0, 1, 2, 3, 4),
    "qglobal": (0, 1, 2),
    "qmutant": Q_MUTANTS,
}


def validate_skinny_q(spec: SkinnyQSpec) -> Tuple[bool, str]:
    ok, why = validate_skinny(spec)
    if not ok:
        return ok, why
    if spec.lds != 0:
        return False, "fused quant: direct A loads only (lds=0)"
    for f, vals in QK_KNOBS.items():
        if getattr(spec, f) not in vals:
            return False, f"{f}={getattr(spec, f)!r} not in {vals}"
    if spec.qglobal and (spec.qshare or spec.qadepth or spec.qdebug):
        return False, "qglobal: the workspace is the debug output; no qshare / qadepth (the GEMM reads fp8 A)"
    if spec.qadepth and spec.unroll != 0:
        return False, "qadepth: straight-line K (unroll=0)"
    if spec.qadepth > spec.k // 128 // spec.splitk // spec.kw:
        return False, "qadepth > K tiles per wave"
    if spec.qshare and spec.unroll % 2:
        return False, "qshare: straight-line K or an even unroll (2 LDS slots alternate per tile)"
    return True, ""


def skinny_q_name(spec: SkinnyQSpec) -> str:
    d = {f.name: getattr(spec, f.name) for f in fields(spec)}
    if not d.get("rt"):  # added after names were published: out of the name hash at its default
        d.pop("rt", None)
    h = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]
    return f"rocke_fp8bs_skq_n{spec.n}_k{spec.k}_{'ps' if spec.preshuffle_b else 'pl'}_{h}"


def base_spec(spec: SkinnyQSpec) -> SkinnySpec:
    """The unfused skinny configuration with the same GEMM knobs (C bitwise equal given aiter-equal fp8 A + scales)."""
    d = asdict(spec)
    return SkinnySpec(**{f.name: d[f.name] for f in fields(SkinnySpec)})


def build_skinny_q(spec: SkinnyQSpec, *, arch: str = ARCH) -> KernelDef:
    ok, why = validate_skinny_q(spec)
    if not ok:
        raise ValueError(f"invalid SkinnyQSpec: {why}")
    return (_SkinnyQG if spec.qglobal else _SkinnyQ)(spec).build()


def qglobal_workspace(spec: SkinnyQSpec, m: int) -> Tuple[int, int, int]:
    """Bytes of the qglobal workspaces: fp8 A, scales, counters (KB ready counters + 1 done counter, zeroed once)."""
    kb = spec.k // 128
    return m * spec.k, m * kb * 4, (kb + 1) * 4


class _SkinnyQ(_Skinny):
    def __init__(self, spec: SkinnyQSpec):
        super().__init__(spec)
        self.b.kernel.name = skinny_q_name(spec)

    # ---------------------------------------------------------------- A: bf16 rows
    def _setup_a(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        K, l16, g = self.K, self.l16, self.g
        if spec.qdebug:
            self.p_qa = b.param("qa", PtrType(I8, "global"))
            self.p_qs = b.param("qs", PtrType(F32, "global"))
        rows_left = self.s(b.sub(self.M, self.row0))
        self.a_base = b.global_ptr_add(self.pa, b.mul(b.zext(self.row0, I64), b.const_i64(2 * K)))
        self.a_nrec = self.s(b.mul(b.select(b.cmp_gt(rows_left, c(0)), rows_left, c(0)), c(2 * K)))
        # bf16 byte offsets of the lane's 32 elements (4 x 16 bytes) inside one 128-K group (256 bytes)
        if spec.kmap == "native":  # fp8 [16 g, +16) and [64 + 16 g, +16)
            parts = [b.mul(g, c(32)), b.add(b.mul(g, c(32)), c(16)), b.add(b.mul(g, c(32)), c(128)),
                     b.add(b.mul(g, c(32)), c(144))]
        else:  # lane32: fp8 [32 g, +32)
            parts = [b.add(b.mul(g, c(64)), c(16 * j)) for j in range(4)]
        if spec.qshare:
            W = spec.waves
            self.nu = -(-spec.mt // W)
            self.units = [self.s(b.add(self.wave, c(W * j))) for j in range(self.nu)]
            self.u_ok = [b.cmp_lt(u, c(spec.mt)) for u in self.units]
            self.a_lane = [[b.add(b.mul(b.add(l16, b.mul(u, c(16))), c(2 * K)), p) for p in parts] for u in self.units]
            # per unit 576 dwords: fragment halves h at h * 256 + 4 lane, scale at 512 + lane
            self.qlds = b.smem_alloc(I32, [spec.kw * 2 * spec.mt * 576], name_hint="q_lds")
            self.q_ks = self.s(b.mul(self.kslice, c(2 * spec.mt * 576))) if spec.kw > 1 else c(0)
            self._qcount = 0
        else:
            self.a_lane = [[b.add(b.mul(b.add(l16, c(16 * i)), c(2 * K)), p) for p in parts] for i in range(spec.mt)]

    def _setup_sa(self) -> None:
        b, spec, c = self.b, self.spec, self.c32
        if not spec.qdebug:
            return
        K, l16, g = self.K, self.l16, self.g
        # written by the waves of column block 0 only; rows past M fall outside the descriptors
        self.dbg_on = b.cmp_eq(self.col0, c(0))
        self.qa_rsrc = b.buffer_rsrc(self.p_qa, self.s(b.mul(self.M, c(K))))
        self.qs_rsrc = b.buffer_rsrc(self.p_qs, self.s(b.mul(b.mul(self.M, c(self.KB)), c(4))))
        if spec.kmap == "native":
            fk = [b.mul(g, c(16)), b.add(b.mul(g, c(16)), c(64))]
        else:
            fk = [b.mul(g, c(32)), b.add(b.mul(g, c(32)), c(16))]
        self.qa_lane = [[b.add(b.mul(b.add(b.add(self.row0, l16), c(16 * i)), c(K)), fk[h]) for h in range(2)]
                        for i in range(spec.mt)]
        first = b.cmp_eq(g, c(0))
        self.qs_lane = [b.select(first, b.mul(b.add(b.add(self.row0, l16), c(16 * i)), c(4 * self.KB)), c(0x7FFFFFF0))
                        for i in range(spec.mt)]

    def _load_a(self, kt: Value, kbyte: Value, ok) -> List[Value]:
        if self.spec.qadepth:  # A has its own queue: issued from the prologue's first call and from _consume
            if getattr(self, "_aq", None) is None:
                self._aq = [self._load_a_raw(self._kt_abs(i), None) for i in range(self.spec.qadepth)]
                self._acount = 0
            return []
        return self._load_a_raw(kt, ok)

    def _kt_abs(self, i: int) -> Value:
        return self.s(self.b.add(self.k0, self.c32(i)))

    def _load_a_raw(self, kt: Value, ok) -> List[Value]:
        b, c = self.b, self.c32
        off = self.s(b.mul(kt, c(256)))
        if self.spec.qshare:  # only this wave's units; an idle unit (index >= mt) gets a zero-size descriptor
            A = []
            for j in range(self.nu):
                okj = self.u_ok[j] if ok is None else b.select(ok, self.u_ok[j], ok)
                rs = self._rebased(self.a_base, self.a_nrec, off, okj)
                p = [b.buffer_load_vN(rs, self.a_lane[j][q], c(0), I32, 4) for q in range(4)]
                A.append(b.vec_concat(b.vec_concat(p[0], p[1]), b.vec_concat(p[2], p[3])))
            return A
        a_rsrc = self._rebased(self.a_base, self.a_nrec, off, ok)
        A = []
        for i in range(self.spec.mt):
            p = [b.buffer_load_vN(a_rsrc, self.a_lane[i][j], c(0), I32, 4) for j in range(4)]
            A.append(b.vec_concat(b.vec_concat(p[0], p[1]), b.vec_concat(p[2], p[3])))
        return A

    def _load_sa(self, kt: Value) -> List[Value]:
        return []

    # ---------------------------------------------------------------- quantize a tile in registers
    def _quant(self, raw: Value):
        """raw: the lane's 16 dwords (32 bf16 of one row's group, fragment order). Returns (fp8 fragment i32x8, s)."""
        b, spec = self.b, self.spec
        mut = spec.qmutant
        words_in = [b.vec_extract(raw, d) for d in range(16)]

        def widen(ws):
            out = []
            for w in ws:
                out.append(b.bitcast(b.shl(w, self.c32(16)), F32))
                out.append(b.bitcast(b.land(w, self.c32(-65536)), F32))
            return out

        x = widen(words_in)
        m = b.const_f32(AMAX_FLOOR)
        if spec.qamax == "max3":
            for e in range(0, 32, 2):
                m = b.fmax3(m, b.fabs(x[e]), b.fabs(x[e + 1]))
        else:
            for e in range(32):
                m = b.fmax(m, b.fabs(x[e]))
        if mut == "q_group":  # must-fail: the amax reduced over rows (lane xor 1, 2) instead of the group's K lanes
            masks = (1, 2)
        elif mut == "q_nolane":  # must-fail: no cross-lane reduction (a quarter of the group per lane)
            masks = ()
        elif mut == "q_noxor32":  # must-fail: half the group
            masks = (16,)
        else:
            masks = (16, 32)
        for xm in masks:
            if xm == 32 and spec.qxlane == "swz":
                mi = b.bitcast(m, I32)
                lo, hi = b.permlane32_swap(mi, mi)
                m = b.fmax3(m, b.bitcast(lo, F32), b.bitcast(hi, F32))
            elif xm < 32 and spec.qxlane == "swz":
                m = b.fmax(m, b.bitcast(b.ds_swizzle_xor(b.bitcast(m, I32), xm), F32))
            else:
                m = b.fmax(m, b.warp_shuffle_xor(m, xm) if xm < 32 else self._bperm_xor(m, xm))
        s = b.fmul(m, b.const_f32(INV_FP8_MAX))
        if mut == "q_norcp":  # must-fail: multiplied by the scale instead of its reciprocal
            inv = s
        elif spec.qrcp == "rcp":
            inv = b.rcp_fast(s)
        else:
            inv = b.fdiv(b.const_f32(1.0), s)
        lo_c, hi_c = b.const_f32(-448.0), b.const_f32(448.0)
        if spec.qform == "stream":  # widen again from opaque copies: the amax pass's values are dead by now
            x = widen([b.inline_asm("v_mov_b32 $0, $1", "=v,v", [w], I32, sideeffect=False) for w in words_in])
        words = []
        for q4 in range(8):
            p = [b.fmul(x[4 * q4 + e], inv) for e in range(4)]
            if spec.qclamp == 1:
                p = [b.clamp_f32(v, lo_c, hi_c) for v in p]
            elif spec.qclamp == 2:
                p = [b.fmax(v, lo_c) for v in p]
            words.append(b.vec_extract(b.vec_bitcast(b.cvt_pk_fp8_f32x4(b.vec_pack(p, F32)), VectorType(I32, 1)), 0))
        return b.vec_pack(words, I32), s

    def _bperm_xor(self, m: Value, xm: int) -> Value:
        b = self.b
        addr = b.shl(b.xor(self.lane, self.c32(xm)), self.c32(2))
        return b.bitcast(b.ds_bpermute(addr, b.bitcast(m, I32)), F32)

    def _share(self, t: Dict):
        """qshare: quantize this wave's units, publish them in LDS slot (tile count % 2), barrier, read all M tiles."""
        b, spec, c = self.b, self.spec, self.c32
        slot = self._qcount % 2
        self._qcount += 1
        lane4 = b.mul(self.lane, c(4))
        sbase = self.s(b.add(self.q_ks, c(slot * spec.mt * 576)))
        for j in range(self.nu):
            if spec.qsched:
                b.sched_barrier(0)
            frag, s = self._quant(t["A"][j])
            ubase = self.s(b.add(sbase, b.mul(self.units[j], c(576))))
            with b.scf_if(self.u_ok[j]):
                for h in range(2):
                    v = b.vec_pack([b.vec_extract(frag, 4 * h + e) for e in range(4)], I32)
                    b.smem_store_vN(self.qlds, [b.add(lane4, b.add(ubase, c(256 * h)))], v, 4)
                b.smem_store_vN(self.qlds, [b.add(self.lane, b.add(ubase, c(512)))], b.bitcast(s, I32), 1)
        b.sched_barrier(0)
        b.s_waitcnt(lgkmcnt=0)
        b.s_barrier_bare()
        b.sched_barrier(0)
        A, sa = [], []
        for i in range(spec.mt):
            ub = self.s(b.add(sbase, c(576 * i)))
            h = [b.smem_load_vN(self.qlds, b.add(lane4, b.add(ub, c(256 * x))), dtype=I32, n=4) for x in range(2)]
            A.append(b.vec_concat(h[0], h[1]))
            sa.append(b.bitcast(b.vec_extract(b.smem_load_vN(self.qlds, b.add(self.lane, b.add(ub, c(512))), dtype=I32,
                                                             n=1), 0), F32))
        return A, sa

    def _consume(self, t: Dict) -> Dict:
        b, spec, c = self.b, self.spec, self.c32
        if spec.qadepth:
            i = self._acount
            self._acount += 1
            raw = self._aq.pop(0)
            if i + spec.qadepth < self.T:
                self._aq.append(self._load_a_raw(self._kt_abs(i + spec.qadepth), None))
            t = dict(t, A=raw)
        if spec.qshare:
            A, sa = self._share(t)
            return self._debug_store(dict(t, A=A, sa=sa))
        A, sa = [], []
        for i in range(spec.mt):
            if spec.qsched:
                b.sched_barrier(0)
            frag, s = self._quant(t["A"][i])
            A.append(frag)
            sa.append(s)
        if spec.qsched:
            b.sched_barrier(0)
        return self._debug_store(dict(t, A=A, sa=sa))

    def _debug_store(self, t: Dict) -> Dict:
        b, spec, c = self.b, self.spec, self.c32
        A, sa = t["A"], t["sa"]
        if spec.qdebug:
            kt = t["kt"]
            if isinstance(kt, tuple):  # looped K: FIFO slot d at the top of the trip holds tile k0 + kt + d
                kt = self.s(b.add(b.add(kt[0], c(kt[1])), self.k0))
            with b.scf_if(self.dbg_on):
                for i in range(spec.mt):
                    kb = self.s(b.mul(kt, c(128)))
                    for h in range(2):
                        v = b.vec_pack([b.vec_extract(A[i], 4 * h + e) for e in range(4)], I32)
                        b.buffer_store_vN(self.qa_rsrc, self.qa_lane[i][h], kb, v)
                    b.buffer_store_vN(self.qs_rsrc, self.qs_lane[i], self.s(b.mul(kt, c(4))),
                                      b.vec_pack([b.bitcast(sa[i], I32)], I32))
        return t


class _SkinnyQG(_SkinnyQ):
    """qglobal: quantize once per launch into a workspace (all waves of the grid share the work), then the unfused
    skinny GEMM reads fp8 A / scales from it behind per-K-tile ready counters."""

    def build(self) -> KernelDef:
        b, spec = self.b, self.spec
        k = b.kernel
        k.attrs["max_workgroup_size"] = 64 * spec.waves * spec.kw
        if spec.dlevers:
            k.attrs["dlevers"] = spec.dlevers
        self.pa_bf = b.param("a", PtrType(I8, "global"))
        self.pb = b.param("b", PtrType(I8, "global"))
        self.pc = b.param("c", PtrType(self.out_t, "global"))
        self.psa_in = b.param("sa", PtrType(F32, "global"))
        self.psb = b.param("sb", PtrType(F32, "global"))
        self.M = b.param("M", I32)
        if self.S > 1:
            self.p_ws = b.param("ws", PtrType(F32, "global"))
            self.p_cnt = b.param("cnt", PtrType(I32, "global"))
        self.p_qa = b.param("qa", PtrType(I8, "global"))
        self.p_qs = b.param("qs", PtrType(F32, "global"))
        self.p_qcnt = b.param("qcnt", PtrType(I32, "global"))
        self.pa, self.psa = self.p_qa, self.p_qs  # the GEMM path reads the workspace
        self._setup()
        self._produce()
        self._mainloop()
        if self.KW > 1:
            self._kw_reduce()
            with b.scf_if(b.cmp_eq(self.kslice, self.c32(0))):
                self._fixup() if self.S > 1 else self._store()
        elif self.S > 1:
            self._fixup()
        else:
            self._store()
        self._depart()
        b.ret()
        return k

    def _setup_a(self) -> None:
        _Skinny._setup_a(self)
        b, spec, c = self.b, self.spec, self.c32
        g = self.g
        # producer geometry: the lane's 32 bf16 elements of a 128-K group (byte offsets) and its fp8 fragment halves
        if spec.kmap == "native":
            self.p_parts = [b.mul(g, c(32)), b.add(b.mul(g, c(32)), c(16)), b.add(b.mul(g, c(32)), c(128)),
                            b.add(b.mul(g, c(32)), c(144))]
            self.p_fk = [b.mul(g, c(16)), b.add(b.mul(g, c(16)), c(64))]
        else:
            self.p_parts = [b.add(b.mul(g, c(64)), c(16 * j)) for j in range(4)]
            self.p_fk = [b.mul(g, c(32)), b.add(b.mul(g, c(32)), c(16))]

    def _setup_sa(self) -> None:
        _Skinny._setup_sa(self)

    def _load_a(self, kt: Value, kbyte: Value, ok) -> List[Value]:
        b, c = self.b, self.c32
        a_rsrc = self._rebased(self.a_base, self.a_nrec, kbyte, ok)
        A = []
        for i in range(self.spec.mt):  # coherent (sc0 sc1) loads of the workspace written in this launch
            lo, hi = [b._op("tile.buffer_load_vN", [a_rsrc, self.a_lane[2 * i + h], c(0)], [VectorType(I32, 4)],
                            attrs={"dwords": 4, "elem_type": "i32", "aux": CP_WT}).result for h in range(2)]
            A.append(b.vec_concat(lo, hi))
        return A

    def _load_sa(self, kt: Value) -> List[Value]:
        b, spec, c = self.b, self.spec, self.c32
        sa = []
        for i in range(spec.mt):
            if spec.sa_layout == "mk":
                off = b.add(self.sa_lane[i], b.mul(kt, c(4)))
            else:
                off = b.add(self.sa_lane[i], self.s(b.mul(b.mul(kt, self.M), c(4))))
            v = b._op("tile.buffer_load_vN", [self.sa_rsrc, off, c(0)], [VectorType(F32, 1)],
                      attrs={"dwords": 1, "elem_type": "f32", "aux": CP_WT}).result
            sa.append(b.vec_extract(v, 0))
        return sa

    def _poll_all(self) -> Value:
        """qglobal=2: spin until every item of the launch arrived (qcnt[0] == KB * U); returns an opaque zero that every
        A / scale offset adds (no load can be scheduled above the wait)."""
        b, c = self.b, self.c32
        return self._vpoll(b.add(b.mul(self.lane, c(0)), c(0)), self.q_items, c(0))

    def _poll(self, kt: Value) -> Value:
        """Spin until the ready counter of K tile kt reaches U (= ceil(M / 16) arrivals); returns an opaque copy of the
        tile's byte offset kt * 128 (the A / scale loads use it, so they cannot be scheduled above the poll)."""
        b, c = self.b, self.c32
        return self._vpoll(b.to_vgpr(b.mul(kt, c(4))) if hasattr(b, "to_vgpr") else b.mul(kt, c(4)), self.qU,
                           self.s(b.mul(kt, c(128))))

    def _vpoll(self, voff: Value, target: Value, ret: Value) -> Value:
        """Spin on qcnt[voff / 4] >= target with sc0 sc1 vector loads (coherent across XCDs); returns ret through the
        asm (opaque: loads using it cannot move above the wait). The wait drains the wave's other loads too."""
        b = self.b
        tmpl = ("${:private}pv${:uid}_top:\n"
                "global_load_dword $0, $2, $3 sc0 sc1\n"
                "s_waitcnt vmcnt(0)\n"
                "v_readfirstlane_b32 $1, $0\n"
                "s_cmp_ge_u32 $1, $4\n"
                "s_cbranch_scc1 ${:private}pv${:uid}_done\n"
                "s_sleep 1\n"
                "s_branch ${:private}pv${:uid}_top\n"
                "${:private}pv${:uid}_done:\n"
                "s_mov_b32 $1, $5")
        if self.spec.qmutant == "q_nopoll":  # must-fail race: no wait for the producers
            tmpl = "v_mov_b32 $0, $2\ns_mov_b32 $1, $5"
        outs = b.inline_asm_multi(tmpl, "=&v,=&s,v,s,s,s", [voff, self.p_qcnt, target, ret], result_types=[I32, I32])
        return outs[1]

    def _load_tile(self, kt: Value, ok=None) -> Dict:
        """B and sb first, then the poll of the tile's ready counter, then A and the scales (from the workspace)."""
        b, spec, c = self.b, self.spec, self.c32
        nt = spec.nt
        kbyte = self.s(b.mul(kt, c(128)))
        Bf = []
        boff = self.s(b.mul(kt, c(2048))) if spec.preshuffle_b else kbyte
        b_rsrc = self._rebased(self.b_base, self.b_nrec, boff, ok)
        aux = CACHE_NT if spec.nt_b else 0
        for j in range(nt):
            lo = b.buffer_load_vN(b_rsrc, self.b_lane[2 * j], c(0), I32, 4, coherency=aux)
            hi = b.buffer_load_vN(b_rsrc, self.b_lane[2 * j + 1], c(0), I32, 4, coherency=aux)
            Bf.append(b.vec_concat(lo, hi))
        sboff = self.s(b.add(self.sb_row, b.mul(kt, c(4))))
        sb = b.vec_extract(b.buffer_load_vN(self.sb_rsrc, c(0), sboff, F32, 1), 0)
        if spec.qglobal == 2:
            if getattr(self, "_qtok", None) is None:
                self._qtok = self._poll_all()
            kb2 = self.s(b.add(kbyte, self._qtok))
            kt2 = self.s(b.add(kt, self._qtok))
        else:
            kb2 = self._poll(kt)
            kt2 = self.s(b.lshr(kb2, c(7)))
        A = self._load_a(kt2, kb2, ok)
        sa = self._load_sa(kt2)
        return {"A": A, "B": Bf, "sa": sa, "sb": sb, "kt": kt}

    def _consume(self, t: Dict) -> Dict:
        return t

    def _produce(self) -> None:
        """Every wave of the grid takes work items j = p, p + P, ... (p its global index, P all waves); item j is the
        16-row unit u = j % U of K tile t = j / U: load the bf16 rows, quantize, store fp8 + scales write-through,
        wait for the stores, then add one arrival to the tile's ready counter."""
        b, spec, c = self.b, self.spec, self.c32
        K, l16, KB = self.K, self.l16, self.KB
        wall = spec.waves * spec.kw
        gm = self.s(b.div(b.add(self.M, c(16 * spec.mt - 1)), c(16 * spec.mt)))
        gn = -(-self.N // (16 * spec.nt * spec.waves))
        G = self.s(b.mul(gm, c(gn * self.S)))
        self.qU = self.s(b.div(b.add(self.M, c(15)), c(16)))
        self.qP = self.s(b.mul(G, c(wall)))
        wid = self.s(b.lshr(b.thread_id_x(), c(6))) if wall > 1 else c(0)
        p = self.s(b.add(b.mul(b.block_id_x(), c(wall)), wid))
        items = self.s(b.mul(self.qU, c(KB)))
        self.q_items = items
        bf_rsrc = b.buffer_rsrc(self.pa_bf, self.s(b.mul(self.M, c(2 * K))))
        qa_rsrc = b.buffer_rsrc(self.p_qa, self.s(b.mul(self.M, c(K))))
        qs_rsrc = b.buffer_rsrc(self.p_qs, self.s(b.mul(b.mul(self.M, c(KB)), c(4))))
        first = b.cmp_eq(self.g, c(0))
        with b.scf_for(p, items, self.qP, iv_name="qj") as j:
            t = self.s(b.div(j, self.qU))
            u = self.s(b.mod(j, self.qU))
            row = b.add(b.mul(u, c(16)), l16)
            rbase = b.mul(row, c(2 * K))
            tb = self.s(b.mul(t, c(256)))
            parts = [b.buffer_load_vN(bf_rsrc, b.add(rbase, self.p_parts[q]), tb, I32, 4) for q in range(4)]
            raw = b.vec_concat(b.vec_concat(parts[0], parts[1]), b.vec_concat(parts[2], parts[3]))
            frag, sc = self._quant(raw)
            qrow = b.mul(row, c(K))
            tk = self.s(b.mul(t, c(128)))
            for h in range(2):
                v = b.vec_pack([b.vec_extract(frag, 4 * h + e) for e in range(4)], I32)
                b._op("tile.buffer_store_vN", [qa_rsrc, b.add(qrow, self.p_fk[h]), tk, v], attrs={"cachepolicy": CP_WT})
            if spec.sa_layout == "mk":
                soff = b.add(b.mul(row, c(4 * KB)), b.mul(t, c(4)))
            else:
                soff = b.add(b.mul(b.mul(t, self.M), c(4)), b.mul(row, c(4)))
            in_m = b.cmp_lt(row, self.M)
            soff = b.select(first, b.select(in_m, soff, c(0x7FFFFFF0)), c(0x7FFFFFF0))
            b._op("tile.buffer_store_vN", [qs_rsrc, soff, c(0), b.vec_pack([b.bitcast(sc, I32)], I32)],
                  attrs={"cachepolicy": CP_WT})
            b.s_waitcnt(vmcnt=0)
            slot = c(0) if spec.qglobal == 2 else t
            with b.scf_if(b.cmp_eq(self.lane, c(0))):
                b._op("tile.global_atomic_add_scoped", [b.mul(slot, c(4)), c(1), b.global_ptr_to_i64(self.p_qcnt)], [],
                      attrs={"scope": "system", "returns": False})

    def _depart(self) -> None:
        """Every wave adds one to the done counter (qcnt[KB]); the last one zeroes all KB + 1 counters."""
        b, c = self.b, self.c32
        KB = self.KB
        inc = b.select(b.cmp_eq(self.lane, c(0)), c(1), c(0))
        old = b._op("tile.global_atomic_add_scoped", [c(4 * KB), inc, b.global_ptr_to_i64(self.p_qcnt)], [I32],
                    attrs={"scope": "system", "returns": True}).result
        old0 = self.s(b.readfirstlane(old))
        if self.spec.qmutant == "q_noreset":  # must-fail: the next launch sees full counters and does not wait
            return
        with b.scf_if(b.cmp_eq(old0, b.sub(self.qP, c(1)))):
            for base_ in range(0, KB + 1, 64):
                idx = b.add(self.lane, c(base_))
                if base_ + 64 > KB + 1:
                    with b.scf_if(b.cmp_lt(idx, c(KB + 1))):
                        b.global_store(self.p_qcnt, idx, c(0), align=4)
                else:
                    b.global_store(self.p_qcnt, idx, c(0), align=4)
