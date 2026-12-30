#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Deterministic generator for the gfx1250 4-wave D64 BF16 M128xN64 Occ=4 inline-ASM mainloop.

Generates block_fmha_batch_prefill_pipeline_d64_m128n64_occ4_asm.hpp with:
  - 4 wave32 waves (128 threads), M=128, N=64, D=64, P=64, BF16, 77,824 B SHF / 69,632 B LIN LDS (<= 80 KiB -> Occ=4)
  - 252 manual physical VGPRs (v4..v255, Bank 0 ONLY -> Occ=4, 0 s_set_vgpr_msb, 0 scratch, no cold reservation)
  - Full anti-phase Double-S overlap (Half A: PV(t-1) + Softmax(t, pk=0) + RSUM(pk=0);
    Half B: QK(t+1) + Softmax(t, pk=1) + RSUM(pk=1) + Guard) with 4K/3V 2-tile-ahead TDM ring
  - 100% Exact Online Softmax via LazyMax-Exact + 2^19 Pigeonhole + Unified Single-Tile Cold Exact Handler
    (no fixed-max assumption, no Anchor-Max rerun, no BF16 Q prescaling)
  - Wave-private XOR-swizzled LDS transpose -> vectorized 128-bit global_store_b128 epilogue
    (16-byte aligned; zero LDS bank conflicts, zero epilogue TDM store, zero second epilogue barrier)
  - Four compile-time specializations: {vectorized/shuffled, linear} x {unsplit BF16 O, SplitPartial FP32 O}
  - Built-in static verifiers: Half-A/Half-B schedule hazard audit, CFG bank-MSB=0 uniqueness,
    max physical VGPR < 256, 0 %8 register-bank conflicts on v_pk_fma_f32, and 0 %8/%16 WMMA conflicts.

Usage:
  python3 gen_bp_d64_m128n64_occ4_asm.py           # regenerate header in place
  python3 gen_bp_d64_m128n64_occ4_asm.py --check   # verify committed header matches exactly
"""

import argparse
import re
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_DETAIL_DIR = str(Path(__file__).resolve().parent)
if _DETAIL_DIR not in sys.path:
    sys.path.insert(0, _DETAIL_DIR)
from fmha_gfx1250_asm_audit import (
    WSM2_MIN_RULES,
    audit_wsm2_hazards,
    format_wsm2_hazard_contract,
)

# ---------------------------------------------------------------------------
# Physical VGPR Allocation (v4..v255, 252 manual VGPRs, Bank 0 ONLY -> Occ=4)
#   v0..3     : LLVM caller/epilogue scratch (tid)
#   v4..19    : Softmax & mask state (V_MSCL_HI/LO, V_L_TMP/OLD, V_M_LOG2, V_K_LO/LEN, V_K/V_BASE)
#   v20..27   : V_ONES (%8 = 4)
#   v28..59   : Shared 4-buffer K/V ring + V_LSUM + cold/mask aliased temps (%8 = 4)
#   v60..123  : V_S(m=0..1, n=0..3) (%8 = 4); epilogue aliases V_O_BF16 (v60..91) & 1/L NR (v116..123)
#   v124..187 : V_O(m=0..1, d=0..3) (%8 = 4)
#   v188..191 : V_LANE, V_HALF_BIT, V_GUARD_TMP, spare v191
#   v192..223 : V_Q(m=0..1, kc=0..1) (%8 = 0)
#   v224..255 : V_P(m=0..1, pk=0..1) (%8 = 0)
# ---------------------------------------------------------------------------

V_MSCL_HI = [4, 5]      # %8 = 4,5: -m_log2 (0 if -Inf), used when V_S+p has %8 in {0,1,2,3} (p in 4,6)
V_L_TMP = [6, 7]        # %4 = 2,3: L_tile(t)[0..1] (RSUM pk=0 saved, then += RSUM pk=1)
V_MSCL_LO = [8, 9]      # %8 = 0,1: -m_log2 (0 if -Inf), used when V_S+p has %8 in {4,5,6,7} (p in 0,2)
V_L_OLD = [10, 11]      # %4 = 2,3: exact running L (VOPD-legal with V_L_TMP)
V_M_LOG2 = [12, 13]     # exact running m_log2 (-Inf if uninit/masked)
V_K_LO = [14, 15]
V_K_LEN = [16, 17]      # prologue temporarily stores k_hi, then folds max(0, k_hi - k_lo + 1)
V_K_BASE = 18
V_V_BASE = 19
V_ONES = 20             # v20..27 (%8 = 4): constant BF16 1.0 (0x3F803F80)

B0, B1, B2, B3 = 28, 36, 44, 52  # %16 = 12, 4, 12, 4 (all %8 = 4)


def V_KBUF(kb: int) -> int:
    """4-buffer K ring: (B0, B1, B3, B2) -> %16 = (12, 4, 4, 12).
    Guarantees kc=1 (kb in {1,3}) is %16-disjoint from V_S(m, n) (%16=12 for n=0,2; %16=4 for n=1,3)."""
    assert 0 <= kb < 4
    return (B0, B1, B3, B2)[kb]


def V_VBUF(d: int) -> int:
    """4-buffer V ring: d=0->B1(%16=4), d=1->B0(%16=12), d=2->B3(%16=4), d=3->B2(%16=12).
    Disjoint %16 from V_O(m, d) (%16=12 for d=0,2; %16=4 for d=1,3)."""
    assert 0 <= d < 4
    return (B1, B0, B3, B2)[d]


def V_LSUM_HA(m: int) -> int:
    """Half-A RSUM(pk=0) accumulator: m=0 -> B3 (bi=4, d=2), m=1 -> B2 (bi=5, d=3), leaving B0/B1 free for Half B."""
    assert 0 <= m < 2
    return (B3, B2)[m]


def V_LSUM_HB(m: int) -> int:
    """Half-B RSUM(pk=1) accumulator: m=0 -> B0 (si=4), m=1 -> B1 (si=5)."""
    assert 0 <= m < 2
    return (B0, B1)[m]


def V_LSUM_SERIAL(m: int) -> int:
    """Serial RSUM accumulator (prologue/drain/cold): m=0 -> B2 (%16=12), m=1 -> B0 (%16=12), disjoint from V_ONES (%16=4)."""
    assert 0 <= m < 2
    return (B2, B0)[m]


# Aliased scratch in B0..B3:
#   V_MASK_TMP = B0 (v28..35): 100% free at ALL mask callsites (only B3 has in-flight V(d=2) load!)
V_MASK_TMP = B0  # v28..35
#   Cold handler / Prologue scratch (B0..B1 dead here; V_LSUM_SERIAL uses (B2, B0) after V_SCR/V_RM retire):
V_SCR = [B0 + 0, B0 + 1, B0 + 2, B0 + 3]  # v28..31
V_RM = [B0 + 4, B0 + 5]                    # v32..33
V_T0 = [B1 + 0, B1 + 1]                    # v36..37
V_T1 = [B1 + 2, B1 + 3]                    # v38..39
V_RSC_COLD = [B1 + 4, B1 + 5]              # v40..41 (%2 == 0)


def V_S(m: int, n: int) -> int:
    assert 0 <= m < 2 and 0 <= n < 4
    r = 60 + (m * 4 + n) * 8
    assert (r % 8) == 4 and r + 7 <= 123
    return r


def V_O_BF16(m: int, d: int) -> int:
    """Epilogue BF16 staging buffer aliasing dead V_S (v60..91)."""
    assert 0 <= m < 2 and 0 <= d < 4
    r = 60 + (m * 4 + d) * 4
    assert (r % 4) == 0 and r + 3 <= 91
    return r


# Final-PV & Epilogue 1/L Newton-Raphson scratch (aliases dead V_S tail v116..123, disjoint from V_O_BF16!)
V_EP_RSC = [116, 117]
V_EP_T0 = [118, 119]
V_EP_T1 = [120, 121]
V_EP_L = [122, 123]


def V_O(m: int, d: int) -> int:
    assert 0 <= m < 2 and 0 <= d < 4
    r = 124 + (m * 4 + d) * 8
    assert (r % 8) == 4 and r + 7 <= 187
    return r


V_LANE = 188
V_HALF_BIT = 189
V_GUARD_TMP = 190
V_K_RD_ADDR = 191  # V_K_BASE + S_K_NXT_OFF (for 4-slot K ring)


def V_Q(m: int, kc: int) -> int:
    assert 0 <= m < 2 and 0 <= kc < 2
    r = 192 + (m * 2 + kc) * 8
    assert (r % 8) == 0 and r + 7 <= 223
    return r


def V_P(m: int, pk: int) -> int:
    assert 0 <= m < 2 and 0 <= pk < 2
    r = 224 + (m * 2 + pk) * 8
    assert (r % 8) == 0 and r + 7 <= 255
    return r


# ---------------------------------------------------------------------------
# SGPR Allocation (s36..s91 <= 104 SGPRs)
# ---------------------------------------------------------------------------
S_MY_G0 = 36
S_MY_G1 = 40
S_PT_PTR_LO = 48
S_PT_PTR_HI = 49
S_MY_BASE_LO = 50
S_MY_BASE_HI = 51
S_MY_PSTR_LO = 52
S_MY_PSTR_HI = 53
S_PID_CURR = 54
S_PID_NEXT = 55
S_SCALE = 56
S_SCALE_HI = 57
S_PERM_LO = 58
S_PERM_HI = 59
S_TILE_IDX = 60
S_NUM_TILES = 61
S_LAST_TILE = 62
S_NUM_LEFT = 63
S_STEADY_END = 64
S_SMEM_BASE = 65
S_BR_ADDR = 66
S_SEQLEN_K = 67
S_K_TILE_COL = 68
S_M_READY = 69
S_WR_LDS = 70   # Current wave TDM LDS write ptr (advances mod 4 for K, mod 3 for V)
S_WR_BASE = 71  # Ring start LDS ptr
S_WR_LIM = 72   # Ring end LDS ptr (S_WR_BASE + 4*k_tile_b or + 3*v_tile_b)
S_TDM_TILE = 73
S_K_START = 74
S_NEG_INF = 75
S_ONE_F32 = 76
S_4096 = 77
S_WAVE_ID_S = 78
S_SUB_WAVE = 79
S_IS_V_WAVE = 80
S_SUB_RET = 81
S_TMP0 = 82
S_TMP1 = 83
S_TMP2 = 84
S_TMP3 = 85
S_TMP4 = 86
S_TMP5 = 87
S_TMP6 = 88
S_TMP7 = 89
S_1M = 90
S_COLD_K_OFF = 91
S_HAS_2_TDM = 92
S_FAST_LEN = 93
S_NUM_TILES_M2 = 94
S_K_CUR_OFF = 95   # Byte offset of K(t) in 4-slot K ring (intact for go_cold!)
S_K_NXT_OFF = 96   # Byte offset of K(t+1) in 4-slot K ring (read by Half B)
S_WR_STEP = 97     # k_tile_b (K-waves) or v_tile_b (V-waves)

# Bridge layout (2,048 B at kLdsBridge):
#   0..351   : br[0..87]
#   352..367 : 16 B padding
#   368..383 : 4 wave-private 4-byte PLAT-216123 flush scratch dwords
#   384..895 : m_arr[128] (512 B)
#   896..1407: l_arr[128] (512 B)
BR_FLUSH_SCRATCH = 368
BR_ML_OUT = 384


def get_lds_layout(layout: str) -> dict:
    assert layout in ("shf", "lin")
    if layout == "lin":
        k_stride_b, v_stride_b = 144, 160
        k_wave_b, v_wave_b = 32 * 144, 32 * 160
        k_tile_b, v_tile_b = 2 * k_wave_b, 2 * v_wave_b
        # 4 K slots (36,864 B) + 3 V slots (30,720 B) = 67,584 B -> 2-tile-ahead K & V with K[s_cur] 100% intact for go_cold!
        lds_k = [0, k_tile_b, 2 * k_tile_b, 3 * k_tile_b]
        lds_v_base = 4 * k_tile_b
        lds_v = [lds_v_base, lds_v_base + v_tile_b, lds_v_base + 2 * v_tile_b]
        kv_end = lds_v_base + 3 * v_tile_b  # 67,584 B
        # Alias Q (128 * 144 = 18,432 B) onto V1+V2 (20,480 B) in Prologue (100% race-free!).
        lds_q = lds_v[1]  # 47,104 B (256-B aligned!)
        assert lds_q + 128 * 144 <= kv_end
        lds_bridge = kv_end  # 67,584 B (256-B aligned!)
        lds_total = ((lds_bridge + 2048 + 255) // 256) * 256  # 69,632 B (68 KiB <= 80 KiB -> Occ=4!)
    else:
        k_stride_b, v_stride_b = 144, 0
        k_wave_b, v_wave_b = 4096, 4096
        k_tile_b, v_tile_b = 8192, 8192
        # 4 K slots (32,768 B) + 3 V slots (24,576 B) + Bridge (2 KiB) + Q (18 KiB) = 77,824 B (76 KiB <= 80 KiB -> Occ=4!)
        lds_k = [0, k_tile_b, 2 * k_tile_b, 3 * k_tile_b]
        lds_v_base = 4 * k_tile_b
        lds_v = [lds_v_base, lds_v_base + v_tile_b, lds_v_base + 2 * v_tile_b]
        kv_end = lds_v_base + 3 * v_tile_b  # 57,344 B
        lds_bridge = kv_end  # 57,344 B
        lds_q = lds_bridge + 2048  # 59,392 B
        lds_total = ((lds_q + 128 * 144 + 255) // 256) * 256  # 77,824 B (76 KiB <= 80 KiB -> Occ=4!)
    assert lds_bridge % 256 == 0 and lds_q % 256 == 0
    assert lds_total <= 81920, f"LDS {lds_total} > 80 KiB breaks Occ=4!"
    assert lds_bridge >= 128 * 64 * 4, "Epilogue FP32 O staging (32 KiB) must not touch bridge!"
    return dict(
        layout=layout,
        k_stride_b=k_stride_b,
        v_stride_b=v_stride_b,
        k_wave_b=k_wave_b,
        v_wave_b=v_wave_b,
        k_tile_b=k_tile_b,
        v_tile_b=v_tile_b,
        lds_k=lds_k,
        lds_v=lds_v,
        lds_bridge=lds_bridge,
        lds_q=lds_q,
        lds_total=lds_total,
    )


class AsmEmitter:
    """Bank-0-only emitter: asserts every physical VGPR is in [0, 255] and emits ZERO s_set_vgpr_msb."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def raw(self, line: str) -> None:
        self.lines.append(line)

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")

    @staticmethod
    def _chk(v: int, count: int = 1) -> None:
        assert 0 <= v and v + count - 1 < 256, f"VGPR v[{v}:{v+count-1}] exceeds Bank 0 (256)!"

    @classmethod
    def _vr(cls, v: int) -> str:
        cls._chk(v, 1)
        return f"v{v}"

    @classmethod
    def _vrange(cls, v: int, count: int) -> str:
        cls._chk(v, count)
        return f"v[{v}:{v + count - 1}]"

    def wmma(self, dst: int, a: int, b: int, c: Optional[int]) -> None:
        self._chk(dst, 8)
        self._chk(a, 8)
        self._chk(b, 8)
        assert (a % 8) != (b % 8), f"WMMA src0=v{a} and src1=v{b} collide on %8 bank!"
        if c is not None:
            self._chk(c, 8)
            assert (a % 16) != (c % 16), f"WMMA src0=v{a} and src2=v{c} collide on %16 quad-bank!"
            assert (b % 16) != (c % 16), f"WMMA src1=v{b} and src2=v{c} collide on %16 quad-bank!"
        c_str = "0" if c is None else self._vrange(c, 8)
        self.raw(
            f"v_wmma_f32_16x16x32_bf16 {self._vrange(dst, 8)}, {self._vrange(a, 8)}, "
            f"{self._vrange(b, 8)}, {c_str}"
        )

    def ds_load_b128(self, dst: int, addr: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_load_b128 {self._vrange(dst, 4)}, {self._vr(addr)}{off}")

    def ds_load_tr16_b128(self, dst: int, addr: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_load_tr16_b128 {self._vrange(dst, 4)}, {self._vr(addr)}{off}")

    def ds_store_b128(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b128 {self._vr(addr)}, {self._vrange(data, 4)}{off}")

    def ds_store_b32(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b32 {self._vr(addr)}, {self._vr(data)}{off}")

    def v_mov_imm(self, dst: int, imm: str) -> None:
        self.raw(f"v_mov_b32 {self._vr(dst)}, {imm}")

    def v_dual_mov_imm(self, dst0: int, dst1: int, imm: str) -> None:
        assert (dst0 & 1) != (dst1 & 1), f"v_dual_mov_b32 parity conflict: v{dst0}, v{dst1}!"
        self.raw(
            f"v_dual_mov_b32 {self._vr(dst0)}, {imm} :: v_dual_mov_b32 {self._vr(dst1)}, {imm}"
        )

    def v_dual_mov_v(self, dst0: int, src0: int, dst1: int, src1: int) -> None:
        assert (dst0 & 1) != (dst1 & 1), f"v_dual_mov_b32 dst parity conflict: v{dst0}, v{dst1}!"
        assert (src0 % 4) != (src1 % 4), f"v_dual_mov_b32 src0 %4 conflict: v{src0}, v{src1}!"
        self.raw(
            f"v_dual_mov_b32 {self._vr(dst0)}, {self._vr(src0)} :: "
            f"v_dual_mov_b32 {self._vr(dst1)}, {self._vr(src1)}"
        )

    def v_mov_v(self, dst: int, src: int) -> None:
        self.raw(f"v_mov_b32 {self._vr(dst)}, {self._vr(src)}")

    def v_add_f32(self, dst: int, s0: int, s1: int) -> None:
        self.raw(f"v_add_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")

    def v_dual_add_f32(
        self, dst0: int, s0a: int, s0b: int, dst1: int, s1a: int, s1b: int
    ) -> None:
        assert (dst0 & 1) != (dst1 & 1), f"v_dual_add_f32 dst parity conflict: v{dst0}, v{dst1}!"
        assert (s0a % 4) != (s1a % 4), f"v_dual_add_f32 src0 %4 conflict: v{s0a}, v{s1a}!"
        assert (s0b % 4) != (s1b % 4), f"v_dual_add_f32 src1 %4 conflict: v{s0b}, v{s1b}!"
        self.raw(
            f"v_dual_add_f32 {self._vr(dst0)}, {self._vr(s0a)}, {self._vr(s0b)} :: "
            f"v_dual_add_f32 {self._vr(dst1)}, {self._vr(s1a)}, {self._vr(s1b)}"
        )

    def v_cmp_le_f32_s(self, sdst: int, vsrc: int, ssrc: int) -> None:
        self.raw(f"v_cmp_le_f32_e64 s{sdst}, {self._vr(vsrc)}, s{ssrc}")

    def v_max_num(self, dst: int, s0: int, s1: int) -> None:
        self.raw(f"v_max_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")

    def v_max3_num(self, dst: int, s0: int, s1: int, s2: int) -> None:
        self.raw(
            f"v_max3_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}, {self._vr(s2)}"
        )

    def v_pk_fma_scale_m(self, dst_pair: int, src0_pair: int, m: int) -> None:
        """Zero-%8-conflict packed FMA selecting V_MSCL_LO (%8=0,1) or V_MSCL_HI (%8=4,5)."""
        p_mod = src0_pair % 8
        assert p_mod in (0, 2, 4, 6), f"Unexpected src0_pair={src0_pair} (%8={p_mod})"
        mscl_arr = V_MSCL_HI if p_mod in (0, 2) else V_MSCL_LO
        mscl_pair = mscl_arr[0]  # m in {0, 1} -> always [0, 1]
        assert (mscl_pair % 2) == 0
        s0_banks = {src0_pair % 8, (src0_pair + 1) % 8}
        s2_banks = {mscl_pair % 8, (mscl_pair + 1) % 8}
        assert s0_banks.isdisjoint(s2_banks), f"%8 conflict: src0=v{src0_pair} vs src2=v{mscl_pair}"
        sel = "op_sel_hi:[1,0,0]" if (m & 1) == 0 else "op_sel:[0,0,1] op_sel_hi:[1,0,1]"
        self.raw(
            f"v_pk_fma_f32 {self._vrange(dst_pair, 2)}, {self._vrange(src0_pair, 2)}, "
            f"s[{S_SCALE}:{S_SCALE_HI}], {self._vrange(mscl_pair, 2)} {sel}"
        )

    def v_pk_mul_rsc_m(self, dst_pair: int, src0_pair: int, rsc_arr: List[int], m: int) -> None:
        rsc_pair = rsc_arr[0]
        assert (rsc_pair % 2) == 0
        sel = "op_sel_hi:[1,0]" if (m & 1) == 0 else "op_sel:[0,1] op_sel_hi:[1,1]"
        self.raw(
            f"v_pk_mul_f32 {self._vrange(dst_pair, 2)}, {self._vrange(src0_pair, 2)}, "
            f"{self._vrange(rsc_pair, 2)} {sel}"
        )

    def v_exp(self, dst: int, src: int) -> None:
        self.raw(f"v_exp_f32 {self._vr(dst)}, {self._vr(src)}")

    def v_cvt_pk_bf16(self, dst: int, s0: int, s1: int) -> None:
        self.raw(f"v_cvt_pk_bf16_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")


def emit_wsm(e: AsmEmitter, mode: int) -> None:
    if mode >= 0:
        e.raw(f"s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), {mode}")


# ---------------------------------------------------------------------------
# LDS Load Helpers
# ---------------------------------------------------------------------------


def emit_k_ds_pair_addr(
    e: AsmEmitter, cfg: dict, addr_v: int, slot_off: int, buf: int, n_idx: int, kc: int
) -> None:
    assert 0 <= buf < 4 and 0 <= n_idx < 4 and 0 <= kc < 2
    dst = V_KBUF(buf)
    if cfg["layout"] == "lin":
        base = slot_off + n_idx * 16 * cfg["k_stride_b"] + kc * 64
        e.ds_load_b128(dst, addr_v, base)
        e.ds_load_b128(dst + 4, addr_v, base + 32)
    else:
        base = slot_off + (n_idx >> 1) * 4096 + (n_idx & 1) * 256 + kc * 2048
        e.ds_load_b128(dst, addr_v, base)
        e.ds_load_b128(dst + 4, addr_v, base + 1024)


def emit_k_ds_pair(e: AsmEmitter, cfg: dict, k_slot: int, buf: int, n_idx: int, kc: int) -> None:
    assert 0 <= k_slot < 3
    emit_k_ds_pair_addr(e, cfg, V_K_BASE, cfg["lds_k"][k_slot], buf, n_idx, kc)


def emit_v_ds_pair(e: AsmEmitter, cfg: dict, v_slot: int, d: int, pk: int) -> None:
    assert 0 <= v_slot < 3 and 0 <= d < 4 and 0 <= pk < 2
    dst = V_VBUF(d)
    slot_off = v_slot * cfg["v_tile_b"]
    if cfg["layout"] == "lin":
        base = slot_off + pk * 32 * cfg["v_stride_b"] + d * 32
        e.ds_load_tr16_b128(dst, V_V_BASE, base)
        e.ds_load_tr16_b128(dst + 4, V_V_BASE, base + 16 * cfg["v_stride_b"])
    else:
        base = slot_off + pk * 4096 + d * 256
        e.ds_load_b128(dst, V_V_BASE, base)
        e.ds_load_b128(dst + 4, V_V_BASE, base + 2048)


# ---------------------------------------------------------------------------
# Per-Wave Paged TDM Helpers (page_size == 64 == N -> 1 page/tile)
# ---------------------------------------------------------------------------


def emit_prefetch_pid_if_valid(e: AsmEmitter, pid_dst: int, tile_sgpr: int, lbl: str) -> None:
    e.raw(f"s_cmp_lt_i32 s{tile_sgpr}, s{S_NUM_TILES}")
    e.raw(f"s_cbranch_scc0 {lbl}_skip")
    e.raw(f"s_load_b32 s{pid_dst}, s[{S_PT_PTR_LO}:{S_PT_PTR_HI}], 0")
    e.raw(f"s_add_co_u32 s{S_PT_PTR_LO}, s{S_PT_PTR_LO}, 4")
    e.raw(f"s_add_co_ci_u32 s{S_PT_PTR_HI}, s{S_PT_PTR_HI}, 0")
    e.raw(f"s_branch {lbl}_done")
    e.label(f"{lbl}_skip")
    e.raw(f"s_mov_b32 s{pid_dst}, 0")
    e.label(f"{lbl}_done")


def emit_compute_tail_wrows(e: AsmEmitter, tile_sgpr: int) -> None:
    e.raw(f"s_lshl_b32 s{S_TMP3}, s{tile_sgpr}, 6")
    e.raw(f"s_add_co_u32 s{S_TMP3}, s{S_TMP3}, s{S_K_START}")
    e.raw(f"s_sub_co_i32 s{S_TMP3}, s{S_SEQLEN_K}, s{S_TMP3}")
    e.raw(f"s_lshl_b32 s{S_TMP0}, s{S_SUB_WAVE}, 5")
    e.raw(f"s_sub_co_i32 s{S_TMP3}, s{S_TMP3}, s{S_TMP0}")
    e.raw(f"s_max_i32 s{S_TMP3}, s{S_TMP3}, 0")
    e.raw(f"s_min_i32 s{S_TMP3}, s{S_TMP3}, 32")


def emit_wave_tdm_issue(
    e: AsmEmitter, lds_sgpr: int, pid_sgpr: int, is_cold_tail: bool, cfg: dict, lbl: str
) -> None:
    g0, g1 = S_MY_G0, S_MY_G1
    e.raw(f"s_mul_i32 s{S_TMP0}, s{pid_sgpr}, s{S_MY_PSTR_LO}")
    e.raw(f"s_mul_hi_u32 s{S_TMP1}, s{pid_sgpr}, s{S_MY_PSTR_LO}")
    e.raw(f"s_mul_i32 s{S_TMP2}, s{pid_sgpr}, s{S_MY_PSTR_HI}")
    e.raw(f"s_add_co_u32 s{S_TMP1}, s{S_TMP1}, s{S_TMP2}")
    e.raw(f"s_add_co_u32 s{g0 + 2}, s{S_MY_BASE_LO}, s{S_TMP0}")
    e.raw(f"s_add_co_ci_u32 s{S_TMP1}, s{S_MY_BASE_HI}, s{S_TMP1}")
    e.raw(f"s_and_b32 s{S_TMP1}, s{S_TMP1}, 0x01FFFFFF")
    e.raw(f"s_or_b32 s{g0 + 3}, s{S_TMP1}, 0x80000000")
    e.raw(f"s_mov_b32 s{g0 + 1}, s{lds_sgpr}")
    if not is_cold_tail:
        e.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
        return
    e.raw(f"s_mov_b32 s{S_TMP4}, s{g1 + 1}")
    e.raw(f"s_mov_b32 s{S_TMP5}, s{g1 + 2}")
    if cfg["layout"] == "lin":
        e.raw(f"s_lshl_b32 s{S_TMP0}, s{S_TMP3}, 16")
        e.raw(f"s_mov_b32 s{g1 + 2}, s{S_TMP0}")
    else:
        e.raw(f"s_cmp_eq_u32 s{S_IS_V_WAVE}, 0")
        e.raw(f"s_cbranch_scc0 {lbl}_tail_v")
        e.raw(f"s_lshl_b32 s{S_TMP0}, s{S_TMP3}, 19")
        e.raw(f"s_mov_b32 s{g1 + 1}, s{S_TMP0}")
        e.raw(f"s_branch {lbl}_tail_go")
        e.label(f"{lbl}_tail_v")
        e.raw(f"s_add_co_u32 s{S_TMP0}, s{S_TMP3}, 7")
        e.raw(f"s_lshr_b32 s{S_TMP0}, s{S_TMP0}, 3")
        e.raw(f"s_lshl_b32 s{S_TMP0}, s{S_TMP0}, 16")
        e.raw(f"s_mov_b32 s{g1 + 2}, s{S_TMP0}")
        e.label(f"{lbl}_tail_go")
    e.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
    e.raw(f"s_mov_b32 s{g1 + 1}, s{S_TMP4}")
    e.raw(f"s_mov_b32 s{g1 + 2}, s{S_TMP5}")


def emit_advance_wr_lds(e: AsmEmitter) -> None:
    e.raw(f"s_add_co_u32 s{S_WR_LDS}, s{S_WR_LDS}, s{S_WR_STEP}")
    e.raw(f"s_cmp_ge_u32 s{S_WR_LDS}, s{S_WR_LIM}")
    e.raw(f"s_cselect_b32 s{S_WR_LDS}, s{S_WR_BASE}, s{S_WR_LDS}")


def emit_wave_tdm_step_and_advance(
    e: AsmEmitter, cfg: dict, lbl: str, set_has2: bool = False
) -> None:
    e.raw(f"s_cmp_lt_i32 s{S_TDM_TILE}, s{S_NUM_TILES}")
    e.raw(f"s_cbranch_scc0 {lbl}_skip")
    e.raw("s_wait_kmcnt 0x0")
    e.raw(f"s_cmp_eq_i32 s{S_TDM_TILE}, s{S_LAST_TILE}")
    e.raw(f"s_cbranch_scc1 {lbl}_tail")
    emit_wave_tdm_issue(e, S_WR_LDS, S_PID_CURR, False, cfg, lbl)
    e.raw(f"s_branch {lbl}_issued")
    e.label(f"{lbl}_tail")
    emit_compute_tail_wrows(e, S_TDM_TILE)
    emit_wave_tdm_issue(e, S_WR_LDS, S_PID_CURR, True, cfg, lbl)
    e.label(f"{lbl}_issued")
    emit_advance_wr_lds(e)
    e.raw(f"s_mov_b32 s{S_PID_CURR}, s{S_PID_NEXT}")
    e.raw(f"s_add_co_i32 s{S_TDM_TILE}, s{S_TDM_TILE}, 1")
    e.raw(f"s_add_co_i32 s{S_TMP0}, s{S_TDM_TILE}, 1")
    emit_prefetch_pid_if_valid(e, S_PID_NEXT, S_TMP0, f"{lbl}_pf")
    if set_has2:
        e.raw(f"s_mov_b32 s{S_HAS_2_TDM}, 1")
        e.raw(f"s_branch {lbl}_end")
    e.label(f"{lbl}_skip")
    if set_has2:
        e.raw(f"s_mov_b32 s{S_HAS_2_TDM}, 0")
        e.label(f"{lbl}_end")


def emit_wave_tdm_fast_inline(
    e: AsmEmitter, slow_lbl: str, done_lbl: str
) -> None:
    """Zero-inner-branch steady-interior TDM issue (when S_TDM_TILE < S_NUM_TILES - 2)."""
    g0, g1 = S_MY_G0, S_MY_G1
    e.raw(f"s_cmp_lt_i32 s{S_TDM_TILE}, s{S_NUM_TILES_M2}")
    e.raw(f"s_cbranch_scc0 {slow_lbl}")
    e.raw("s_wait_kmcnt 0x0")
    e.raw(f"s_mul_i32 s{S_TMP0}, s{S_PID_CURR}, s{S_MY_PSTR_LO}")
    e.raw(f"s_mul_hi_u32 s{S_TMP1}, s{S_PID_CURR}, s{S_MY_PSTR_LO}")
    e.raw(f"s_mul_i32 s{S_TMP2}, s{S_PID_CURR}, s{S_MY_PSTR_HI}")
    e.raw(f"s_add_co_u32 s{S_TMP1}, s{S_TMP1}, s{S_TMP2}")
    e.raw(f"s_add_co_u32 s{g0 + 2}, s{S_MY_BASE_LO}, s{S_TMP0}")
    e.raw(f"s_add_co_ci_u32 s{S_TMP1}, s{S_MY_BASE_HI}, s{S_TMP1}")
    e.raw(f"s_and_b32 s{S_TMP1}, s{S_TMP1}, 0x01FFFFFF")
    e.raw(f"s_or_b32 s{g0 + 3}, s{S_TMP1}, 0x80000000")
    e.raw(f"s_mov_b32 s{g0 + 1}, s{S_WR_LDS}")
    e.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
    emit_advance_wr_lds(e)
    e.raw(f"s_mov_b32 s{S_PID_CURR}, s{S_PID_NEXT}")
    e.raw(f"s_add_co_i32 s{S_TDM_TILE}, s{S_TDM_TILE}, 1")
    e.raw(f"s_load_b32 s{S_PID_NEXT}, s[{S_PT_PTR_LO}:{S_PT_PTR_HI}], 0")
    e.raw(f"s_add_co_u32 s{S_PT_PTR_LO}, s{S_PT_PTR_LO}, 4")
    e.raw(f"s_add_co_ci_u32 s{S_PT_PTR_HI}, s{S_PT_PTR_HI}, 0")
    e.label(done_lbl)


# ---------------------------------------------------------------------------
# Shared Cold / Prologue / Drain Helpers (m in {0, 1})
# ---------------------------------------------------------------------------


def emit_qk_serial(e: AsmEmitter, cfg: dict, addr_v: int, slot_off: int) -> None:
    # 4-deep entry + dist=4 WMMA WAR-safe refill (WSM=2 safe at 2+ WGs/SIMD!).
    qk_all = [(0, 0, 0), (1, 0, 2), (0, 1, 1), (1, 1, 3), (2, 0, 0), (3, 0, 2), (2, 1, 1), (3, 1, 3)]
    wait_cnt = [6, 4, 2, 2, 2, 2, 2, 0]
    for si in range(4):
        n, kc, kb = qk_all[si]
        emit_k_ds_pair_addr(e, cfg, addr_v, slot_off, kb, n, kc)
    for si, (n, kc, cur_kb) in enumerate(qk_all):
        e.raw(f"s_wait_dscnt 0x{wait_cnt[si]:02x}")
        for m in range(2):
            e.wmma(V_S(m, n), V_KBUF(cur_kb), V_Q(m, kc), None if kc == 0 else V_S(m, n))
        if 2 <= si <= 5:
            nn, nkc, nxt_kb = qk_all[si + 2]
            emit_k_ds_pair_addr(e, cfg, addr_v, slot_off, nxt_kb, nn, nkc)
    e.raw("s_wait_alu depctr_va_vdst(0)")


def emit_fast_wave_skip_mask_only(e: AsmEmitter, lbl: str) -> None:
    # Uses ONLY V_MASK_TMP = B0 (v28..35), leaving B3 (in-flight V(d=2) load) untouched!
    UB, UH, U0, U15 = V_MASK_TMP + 0, V_MASK_TMP + 1, V_MASK_TMP + 2, V_MASK_TMP + 3

    e.raw(f"s_lshl_b32 s{S_K_TILE_COL}, s{S_TILE_IDX}, 6")
    e.raw(f"s_add_co_u32 s{S_K_TILE_COL}, s{S_K_TILE_COL}, s{S_K_START}")

    for m in range(2):
        v_lo = V_K_LO[m]
        v_len = V_K_LEN[m]
        m_lbl = f"{lbl}_m{m}"
        e.raw(f"v_sub_nc_u32 v{UB}, s{S_K_TILE_COL}, v{v_lo}")
        e.raw(f"v_add_nc_u32 v{UH}, v{UB}, v{V_HALF_BIT}")

        for n in range(4):
            sb = V_S(m, n)
            n_lbl = f"{m_lbl}n{n}"
            e.raw(f"v_add_nc_u32 v{U0}, {n * 16}, v{UB}")
            e.raw(f"v_add_nc_u32 v{U15}, {n * 16 + 15}, v{UB}")
            e.raw(f"v_cmp_lt_u32_e64 s{S_TMP0}, v{U0}, v{v_len}")
            e.raw(f"v_cmp_lt_u32_e64 s{S_TMP1}, v{U15}, v{v_len}")
            e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
            e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
            e.raw(f"s_cbranch_scc1 {n_lbl}_done")
            e.raw(f"v_cmp_lt_i32_e64 s{S_TMP0}, v{U15}, 0")
            e.raw(f"v_cmp_ge_i32_e64 s{S_TMP1}, v{U0}, v{v_len}")
            e.raw(f"s_or_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
            e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
            e.raw(f"s_cbranch_scc0 {n_lbl}_part")
            for j in range(0, 8, 2):
                e.v_dual_mov_imm(sb + j, sb + j + 1, f"s{S_NEG_INF}")
            e.raw(f"s_branch {n_lbl}_done")
            e.label(f"{n_lbl}_part")
            e.raw(f"v_add_nc_u32 v{U0}, {n * 16}, v{UH}")
            for j in range(8):
                e.raw(f"v_cmp_lt_u32_e32 vcc_lo, v{U0}, v{v_len}")
                if j < 7:
                    e.raw(f"v_add_nc_u32 v{U0}, 1, v{U0}")
                e.raw(f"v_cndmask_b32_e32 v{sb + j}, s{S_NEG_INF}, v{sb + j}, vcc_lo")
            e.label(f"{n_lbl}_done")


def emit_rowmax_all2(e: AsmEmitter) -> None:
    for n in range(4):
        for m in range(2):
            sb = V_S(m, n)
            e.v_max3_num(V_T0[m], sb + 0, sb + 1, sb + 2)
        for m in range(2):
            sb = V_S(m, n)
            e.v_max3_num(V_T1[m], sb + 3, sb + 4, sb + 5)
        for m in range(2):
            sb = V_S(m, n)
            if n == 0:
                e.v_max_num(V_RM[m], sb + 6, sb + 7)
            else:
                e.v_max3_num(V_RM[m], sb + 6, sb + 7, V_RM[m])
        for m in range(2):
            e.v_max3_num(V_RM[m], V_RM[m], V_T0[m], V_T1[m])
    for m in range(2):
        e.raw(f"v_permlanex16_b32 v{V_T0[m]}, v{V_RM[m]}, s{S_PERM_LO}, s{S_PERM_HI}")
    for m in range(2):
        e.v_max_num(V_RM[m], V_RM[m], V_T0[m])


def emit_recompute_m_ready(e: AsmEmitter) -> None:
    e.raw(f"v_cmp_gt_f32_e64 s{S_TMP0}, v{V_M_LOG2[0]}, s{S_NEG_INF}")
    e.raw(f"v_cmp_gt_f32_e64 s{S_TMP1}, v{V_M_LOG2[1]}, s{S_NEG_INF}")
    e.raw(f"s_and_b32 s{S_M_READY}, s{S_TMP0}, s{S_TMP1}")


def emit_sync_mscl_from_mlog2(e: AsmEmitter) -> None:
    for m in range(2):
        e.raw(f"v_xor_b32 v{V_MSCL_LO[m]}, 0x80000000, v{V_M_LOG2[m]}")
        e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{V_M_LOG2[m]}")
        e.raw(f"v_cndmask_b32_e64 v{V_MSCL_LO[m]}, v{V_MSCL_LO[m]}, 0, vcc_lo")
        e.v_mov_v(V_MSCL_HI[m], V_MSCL_LO[m])


def emit_o_rescale_m(e: AsmEmitter, m: int, rsc_arr: List[int]) -> None:
    for d in range(4):
        ob = V_O(m, d)
        for p in range(0, 8, 2):
            e.v_pk_mul_rsc_m(ob + p, ob + p, rsc_arr, m)


def emit_softmax_wmma_rsum_serial(
    e: AsmEmitter, pk_list: Tuple[int, ...], init_lsum: bool
) -> None:
    for pk in pk_list:
        for n in (2 * pk, 2 * pk + 1):
            half_off = (n & 1) * 4
            for p in (0, 2):
                for m in range(2):
                    e.v_pk_fma_scale_m(V_S(m, n) + p, V_S(m, n) + p, m)
            for m in range(2):
                sb = V_S(m, n)
                e.v_exp(sb + 0, sb + 0)
                e.v_pk_fma_scale_m(sb + 4, sb + 4, m)
                e.v_exp(sb + 1, sb + 1)
            for m in range(2):
                sb = V_S(m, n)
                e.v_exp(sb + 2, sb + 2)
                e.v_pk_fma_scale_m(sb + 6, sb + 6, m)
                e.v_exp(sb + 3, sb + 3)
            for m in range(2):
                sb = V_S(m, n)
                pb = V_P(m, pk) + half_off
                e.v_exp(sb + 4, sb + 4)
                e.v_cvt_pk_bf16(pb + 0, sb + 0, sb + 1)
                e.v_exp(sb + 5, sb + 5)
            for m in range(2):
                sb = V_S(m, n)
                pb = V_P(m, pk) + half_off
                e.v_exp(sb + 6, sb + 6)
                e.v_cvt_pk_bf16(pb + 1, sb + 2, sb + 3)
                e.v_exp(sb + 7, sb + 7)
            for m in range(2):
                sb = V_S(m, n)
                pb = V_P(m, pk) + half_off
                e.v_cvt_pk_bf16(pb + 2, sb + 4, sb + 5)
                e.v_cvt_pk_bf16(pb + 3, sb + 6, sb + 7)
        for m in range(2):
            c_acc = None if (init_lsum and pk == pk_list[0]) else V_LSUM_SERIAL(m)
            e.wmma(V_LSUM_SERIAL(m), V_ONES, V_P(m, pk), c_acc)
    e.raw("s_wait_alu depctr_va_vdst(0)")


def emit_softmax_op(e: AsmEmitter, op: tuple) -> None:
    kind = op[0]
    if kind == "fma":
        _, dst_p, src_p, m = op
        e.v_pk_fma_scale_m(dst_p, src_p, m)
    elif kind == "exp1":
        _, r0 = op
        e.v_exp(r0, r0)
    elif kind == "cvt":
        _, dst, s0, s1 = op
        e.v_cvt_pk_bf16(dst, s0, s1)
    else:
        raise ValueError(kind)


# ---------------------------------------------------------------------------
# Half A & Half B Schedules (18 WMMAs each, closed 4-buffer fixed-point ring)
# ---------------------------------------------------------------------------

# Half A d_order = (2, 3, 1, 0) -> V_VBUF = (B3, B2, B0, B1):
#   - B3 (d=2) is pre-issued at Half B w=16; B2 (d=3), B0 (d=1), and B1 (d=0) are issued at the
#     start of emit_half_a before pre_ops -> overlaps V ds_load latency with softmax pre_ops!
#   - bi=4..7 read B3, B2, B0, B1; RSUM(pk=0) at w=16,17 writes B3 (dist=7) & B2 (dist=6),
#     leaving B0 & B1 100% free for Half B Pair 0 & Pair 1 immediately after s_barrier_wait!
HALF_A_D_ORDER = (2, 3, 1, 0)


def build_half_a_schedule() -> Tuple[List[tuple], List[tuple], List[List[tuple]]]:
    wmmas: List[tuple] = []
    for bi in range(8):
        pk, d = bi >> 2, HALF_A_D_ORDER[bi & 3]
        for m in range(2):
            wmmas.append(("pv", bi, pk, d, m))
    for m in range(2):
        wmmas.append(("rs", m, 0))
    assert len(wmmas) == 18

    def k_info(k: int) -> Tuple[int, int, int, int, int]:
        m, n, p = k >> 3, (k >> 2) & 1, (k & 3) * 2
        sb = V_S(m, n)
        pb = V_P(m, 0) + (n & 1) * 4 + (p >> 1)
        return m, n, p, sb, pb

    def mk_fma(k: int) -> tuple:
        m, _, p, sb, _ = k_info(k)
        return ("fma", sb + p, sb + p, m)

    def mk_exp1(k: int, sub: int) -> tuple:
        _, _, p, sb, _ = k_info(k)
        return ("exp1", sb + p + sub)

    def mk_cvt(k: int) -> tuple:
        _, _, p, sb, pb = k_info(k)
        return ("cvt", pb, sb + p, sb + p + 1)

    # Zero back-to-back v_exp_f32 in pre_ops: interleave exp1(0..1) with fma(2..5).
    pre_ops = [
        mk_fma(0), mk_fma(1), mk_fma(2),
        mk_exp1(0, 0), mk_fma(3), mk_exp1(0, 1),
        mk_fma(4), mk_exp1(1, 0), mk_fma(5), mk_exp1(1, 1),
    ]
    post: List[List[tuple]] = [[] for _ in range(18)]
    # cvt assignment: m=0 (k=0..7) at w>=6 (after pv_last_p0[0]=6); m=1 (k=8..15) at w>=7 (after pv_last_p0[1]=7).
    # Note: w=10..13 need at least 1 cvt BETWEEN exp1(k,0) and exp1(k,1) to maintain zero back-to-back v_exp_f32!
    cvt_assign: Dict[int, List[int]] = {
        6: [0],
        7: [1],
        8: [2, 8],
        9: [3, 9],
        10: [4, 10],
        11: [5, 11],
        12: [6, 12],
        13: [7, 13],
        14: [14],
        15: [15],
    }
    for w in range(18):
        cvts = cvt_assign.get(w, [])
        if w < 10:
            # Interleave: exp1(w+2, 0), fma(w+6), exp1(w+2, 1), cvts...
            post[w].append(mk_exp1(w + 2, 0))
            post[w].append(mk_fma(w + 6))
            post[w].append(mk_exp1(w + 2, 1))
            for k in cvts:
                post[w].append(mk_cvt(k))
        elif w < 14:
            # Interleave: exp1(w+2, 0), cvt[0], exp1(w+2, 1), cvt[1:]
            assert len(cvts) >= 1
            post[w].append(mk_exp1(w + 2, 0))
            post[w].append(mk_cvt(cvts[0]))
            post[w].append(mk_exp1(w + 2, 1))
            for k in cvts[1:]:
                post[w].append(mk_cvt(k))
        else:
            for k in cvts:
                post[w].append(mk_cvt(k))

    # Static Hazard Audit of Half A
    fma_w: Dict[int, int] = {}
    exp_w: Dict[int, int] = {}
    cvt_w: Dict[int, int] = {}
    pv_last_p0: Dict[int, int] = {}
    pv_last_buf: Dict[int, int] = {}
    prev_kind = ""
    for op in pre_ops:
        assert not (prev_kind == "exp1" and op[0] == "exp1"), "back-to-back exp1 in Half A pre_ops!"
        prev_kind = op[0]
        if op[0] == "fma":
            fma_w[op[1]] = -2
        elif op[0] == "exp1":
            base = op[1] & ~1
            assert base in fma_w
            exp_w[op[1]] = -1
    for w, wm in enumerate(wmmas):
        prev_kind = "wmma"
        if wm[0] == "pv":
            _, _bi, pk, d, m = wm
            if pk == 0:
                pv_last_p0[m] = w
            pv_last_buf[V_VBUF(d)] = w
        else:
            _, m, pk = wm
            assert pk == 0
            assert w - pv_last_buf[V_LSUM_HA(m)] >= 5, f"RSUM dst reuse too close at w={w}"
            for n in (0, 1):
                for p in (0, 2, 4, 6):
                    pb = V_P(m, 0) + (n & 1) * 4 + (p >> 1)
                    assert pb in cvt_w and (w - cvt_w[pb]) >= 2, f"P(m={m},0) RAW at w={w}"
        for op in post[w]:
            assert not (prev_kind == "exp1" and op[0] == "exp1"), f"back-to-back exp1 in Half A w={w}!"
            prev_kind = op[0]
            if op[0] == "fma":
                fma_w[op[1]] = w
            elif op[0] == "exp1":
                base = op[1] & ~1
                assert base in fma_w and (w - fma_w[base]) >= 2, f"fma->exp1 too close at w={w}"
                exp_w[op[1]] = w
            elif op[0] == "cvt":
                dst, s0, s1 = op[1], op[2], op[3]
                m = (dst - V_P(0, 0)) // 16
                assert pv_last_p0.get(m, 999) <= w, f"WAR on P(m={m},0) at w={w}"
                assert s0 in exp_w and (w - exp_w[s0]) >= 2, f"exp->cvt too close at w={w}"
                assert s1 in exp_w and (w - exp_w[s1]) >= 2, f"exp->cvt too close at w={w}"
                cvt_w[dst] = w
    assert len(fma_w) == 16 and len(exp_w) == 32 and len(cvt_w) == 16
    return pre_ops, wmmas, post


def emit_half_a(
    e: AsmEmitter,
    cfg: dict,
    v_slot_prev: int,
    wt0_lbl: Optional[str] = None,
    wt_done_lbl: Optional[str] = None,
    is_drain: bool = False,
) -> None:
    pre_ops, wmmas, post = build_half_a_schedule()
    # Pre-issued entry (d=2->B3 already in flight from Half B w=16; d=3,1,0 issued below) +
    # 5-WMMA-deep ds_load prefetch: refill V(pk=1) for d=2,3,1,0 after w=3,5,7,9.
    wait_cnt = [6, 4, 4, 4, 4, 4, 2, 0]
    refill_after_w = {3: 2, 5: 3, 7: 1, 9: 0}
    emit_v_ds_pair(e, cfg, v_slot_prev, 3, 0)
    emit_v_ds_pair(e, cfg, v_slot_prev, 1, 0)
    emit_v_ds_pair(e, cfg, v_slot_prev, 0, 0)

    for op in pre_ops:
        emit_softmax_op(e, op)

    for w, wm in enumerate(wmmas):
        if wm[0] == "pv":
            _, bi, pk, d, m = wm
            if m == 0:
                e.raw(f"s_wait_dscnt 0x{wait_cnt[bi]:02x}")
                if bi == 7:
                    # All V[s_prev] ds_loads are now 100% drained into VGPRs -> safe to signal barrier!
                    if is_drain:
                        e.raw("s_wait_tensorcnt 0x0")
                    else:
                        assert wt0_lbl is not None and wt_done_lbl is not None
                        e.raw(f"s_cmp_lg_u32 s{S_HAS_2_TDM}, 0")
                        e.raw(f"s_cbranch_scc0 {wt0_lbl}")
                        e.raw("s_wait_tensorcnt 0x1")
                        e.label(wt_done_lbl)
                    e.raw("s_barrier_signal -1")
            e.wmma(V_O(m, d), V_VBUF(d), V_P(m, pk), V_O(m, d))
        else:
            _, m, pk = wm
            e.wmma(V_LSUM_HA(m), V_ONES, V_P(m, pk), None)
        if w in refill_after_w:
            emit_v_ds_pair(e, cfg, v_slot_prev, refill_after_w[w], 1)
        for op in post[w]:
            emit_softmax_op(e, op)
        if w == 15 and not is_drain:
            # Precompute 4-slot K read address 2 full WMMAs (~20+ cyc) before Half B ds_load (WSM=2 safe!).
            e.raw(f"v_add_nc_u32 v{V_K_RD_ADDR}, s{S_K_NXT_OFF}, v{V_K_BASE}")
        if w == 17:
            e.v_dual_add_f32(
                V_L_OLD[0], V_L_OLD[0], V_L_TMP[0],
                V_L_OLD[1], V_L_OLD[1], V_L_TMP[1],
            )


def build_half_b_schedule() -> Tuple[List[tuple], List[tuple], List[tuple], List[List[tuple]]]:
    wmmas: List[tuple] = [
        ("qk", 0, 0, 0, 0, 0, True),
        ("qk", 0, 0, 0, 0, 1, False),
        ("qk", 1, 0, 1, 1, 0, True),
        ("qk", 1, 0, 1, 1, 1, False),
        ("qk", 2, 1, 0, 2, 0, True),
        ("qk", 2, 1, 0, 2, 1, False),
        ("qk", 3, 1, 1, 3, 0, True),
        ("qk", 3, 1, 1, 3, 1, False),
        ("qk", 4, 2, 0, 0, 0, True),
        ("qk", 4, 2, 0, 0, 1, False),
        ("qk", 5, 2, 1, 1, 0, True),
        ("qk", 5, 2, 1, 1, 1, False),
        ("qk", 6, 3, 0, 2, 0, True),
        ("rs", 0, 1),
        ("qk", 6, 3, 0, 2, 1, False),
        ("rs", 1, 1),
        ("qk", 7, 3, 1, 3, 0, True),
        ("qk", 7, 3, 1, 3, 1, False),
    ]
    assert len(wmmas) == 18

    def k_info(k: int) -> Tuple[int, int, int, int, int]:
        n = 2 + (k >> 3)
        m = (k >> 2) & 1
        p = (k & 3) * 2
        sb = V_S(m, n)
        pb = V_P(m, 1) + (n & 1) * 4 + (p >> 1)
        return m, n, p, sb, pb

    def mk_fma(k: int) -> tuple:
        m, _, p, sb, _ = k_info(k)
        return ("fma", sb + p, sb + p, m)

    def mk_exp1(k: int, sub: int) -> tuple:
        _, _, p, sb, _ = k_info(k)
        return ("exp1", sb + p + sub)

    def mk_cvt(k: int) -> tuple:
        _, _, p, sb, pb = k_info(k)
        return ("cvt", pb, sb + p, sb + p + 1)

    pre_b0 = [
        mk_fma(0), mk_fma(1), mk_fma(2),
        mk_exp1(0, 0), mk_fma(3), mk_exp1(0, 1),
    ]
    pre_b1 = [
        mk_fma(4), mk_exp1(1, 0),
        mk_fma(5), mk_exp1(1, 1),
        mk_fma(6), mk_exp1(2, 0),
        mk_fma(7), mk_exp1(2, 1),
        mk_fma(8), mk_exp1(3, 0),
        mk_fma(9), mk_exp1(3, 1),
    ]
    post: List[List[tuple]] = [[] for _ in range(18)]
    cvt_assign: Dict[int, List[int]] = {
        2: [0],
        3: [1],
        4: [2],
        5: [3],
        6: [4, 5],
        7: [6, 7],
        8: [8, 10],
        9: [9, 11],
        10: [12],
        11: [13],
        12: [14],
        13: [15],
    }
    for w in range(18):
        cvts = cvt_assign.get(w, [])
        if w < 6:
            post[w].append(mk_exp1(w + 4, 0))
            post[w].append(mk_fma(w + 10))
            post[w].append(mk_exp1(w + 4, 1))
            for k in cvts:
                post[w].append(mk_cvt(k))
        elif w < 12:
            assert len(cvts) >= 1
            post[w].append(mk_exp1(w + 4, 0))
            post[w].append(mk_cvt(cvts[0]))
            post[w].append(mk_exp1(w + 4, 1))
            for k in cvts[1:]:
                post[w].append(mk_cvt(k))
        else:
            for k in cvts:
                post[w].append(mk_cvt(k))

    fma_w: Dict[int, int] = {}
    exp_w: Dict[int, int] = {}
    cvt_w: Dict[int, int] = {}
    kbuf_last_read: Dict[int, int] = {}
    vs_live = {V_S(m, n) + p for m in range(2) for n in (2, 3) for p in (0, 2, 4, 6)}
    prev_kind = ""
    for op in pre_b0 + pre_b1:
        assert not (prev_kind == "exp1" and op[0] == "exp1"), "back-to-back exp1 in Half B pre!"
        prev_kind = op[0]
        if op[0] == "fma":
            fma_w[op[1]] = -2
        elif op[0] == "exp1":
            base = op[1] & ~1
            assert base in fma_w
            exp_w[op[1]] = -1
    for w, wm in enumerate(wmmas):
        prev_kind = "wmma"
        if wm[0] == "qk":
            _, _si, n, kc, kb, m, _ = wm
            kbuf_last_read[V_KBUF(kb)] = w
            if kc == 0 and n in (2, 3):
                for p in (0, 2, 4, 6):
                    assert (V_S(m, n) + p) not in vs_live, f"WAR on V_S(m={m},n={n})+{p} at w={w}"
        else:
            _, m, pk = wm
            assert pk == 1
            assert w - kbuf_last_read[V_LSUM_HB(m)] >= 4, f"RSUM dst reuse too close at w={w}"
            for n in (2, 3):
                for p in (0, 2, 4, 6):
                    pb = V_P(m, 1) + (n & 1) * 4 + (p >> 1)
                    assert pb in cvt_w and (w - cvt_w[pb]) >= 2, f"P(m={m},1) RAW at w={w}"
        for op in post[w]:
            assert not (prev_kind == "exp1" and op[0] == "exp1"), f"back-to-back exp1 in Half B w={w}!"
            prev_kind = op[0]
            if op[0] == "fma":
                fma_w[op[1]] = w
            elif op[0] == "exp1":
                base = op[1] & ~1
                assert base in fma_w and (w - fma_w[base]) >= 2, f"fma->exp1 too close at w={w}"
                exp_w[op[1]] = w
            elif op[0] == "cvt":
                dst, s0, s1 = op[1], op[2], op[3]
                assert s0 in exp_w and (w - exp_w[s0]) >= 2, f"exp->cvt too close at w={w}"
                assert s1 in exp_w and (w - exp_w[s1]) >= 2, f"exp->cvt too close at w={w}"
                cvt_w[dst] = w
                vs_live.discard(s0)
    assert not vs_live
    assert len(fma_w) == 16 and len(exp_w) == 32 and len(cvt_w) == 16
    return pre_b0, pre_b1, wmmas, post


def emit_half_b_and_guard(
    e: AsmEmitter,
    cfg: dict,
    v_slot_cur: int,
    go_cold_lbl: str,
    cold_done_lbl: str,
    tdm_slow_lbl: str,
    tdm_done_lbl: str,
    go_slow_lbl: str,
    slow_done_lbl: str,
    u: int,
) -> None:
    pre_b0, pre_b1, wmmas, post = build_half_b_schedule()
    wait_cnt = [6, 4, 4, 4, 4, 4, 2, 0]
    refill_after_w = {3: (2, 0, 0), 5: (2, 1, 1), 7: (3, 0, 2), 9: (3, 1, 3)}

    # B0 & B1 are 100% free at s_barrier_wait! V_K_RD_ADDR was precomputed at Half A w=15.
    emit_k_ds_pair_addr(e, cfg, V_K_RD_ADDR, 0, 0, 0, 0)
    emit_k_ds_pair_addr(e, cfg, V_K_RD_ADDR, 0, 1, 0, 1)
    for op in pre_b0:
        emit_softmax_op(e, op)
    e.v_dual_mov_v(V_L_TMP[0], V_LSUM_HA(0), V_L_TMP[1], V_LSUM_HA(1) + 1)
    emit_k_ds_pair_addr(e, cfg, V_K_RD_ADDR, 0, 2, 1, 0)
    emit_k_ds_pair_addr(e, cfg, V_K_RD_ADDR, 0, 3, 1, 1)
    for op in pre_b1:
        emit_softmax_op(e, op)

    for w, wm in enumerate(wmmas):
        if wm[0] == "qk":
            _, si, n, kc, kb, m, is_first = wm
            if is_first:
                e.raw(f"s_wait_dscnt 0x{wait_cnt[si]:02x}")
            e.wmma(V_S(m, n), V_KBUF(kb), V_Q(m, kc), None if kc == 0 else V_S(m, n))
        else:
            _, m, pk = wm
            e.wmma(V_LSUM_HB(m), V_ONES, V_P(m, pk), None)

        if w in refill_after_w:
            nn, nkc, nkb = refill_after_w[w]
            emit_k_ds_pair_addr(e, cfg, V_K_RD_ADDR, 0, nkb, nn, nkc)

        for op in post[w]:
            emit_softmax_op(e, op)

        if w == 1:
            emit_wave_tdm_fast_inline(e, tdm_slow_lbl, tdm_done_lbl)

        if w == 16:
            if u == 0:
                e.v_add_f32(V_GUARD_TMP, V_L_OLD[0], V_L_OLD[1])
            e.raw(f"s_mov_b32 s{S_TMP0}, s{S_M_READY}")
            e.v_add_f32(V_L_TMP[0], V_L_TMP[0], V_LSUM_HB(0))
            emit_v_ds_pair(e, cfg, v_slot_cur, 2, 0)
        elif w == 17:
            if u == 0:
                e.v_cmp_le_f32_s(S_TMP3, V_GUARD_TMP, S_1M)
                e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP3}")
            else:
                e.raw("s_nop 1")
            e.raw(f"s_add_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
            e.raw(f"s_sub_co_u32 s{S_TMP2}, s{S_TILE_IDX}, s{S_NUM_LEFT}")
            e.v_add_f32(V_L_TMP[1], V_L_TMP[1], V_LSUM_HB(1))
            e.v_add_f32(V_GUARD_TMP, V_L_TMP[0], V_L_TMP[1])
            e.v_cmp_le_f32_s(S_TMP1, V_GUARD_TMP, S_4096)

    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
    e.raw(f"s_cbranch_scc0 {go_cold_lbl}")
    e.label(cold_done_lbl)
    e.raw(f"s_mov_b32 s{S_K_CUR_OFF}, s{S_K_NXT_OFF}")
    e.raw(f"s_add_co_u32 s{S_K_NXT_OFF}, s{S_K_NXT_OFF}, {cfg['k_tile_b']}")
    e.raw(f"s_cmp_ge_u32 s{S_K_NXT_OFF}, {4 * cfg['k_tile_b']}")
    e.raw(f"s_cselect_b32 s{S_K_NXT_OFF}, 0, s{S_K_NXT_OFF}")
    e.raw(f"s_cmp_lt_u32 s{S_TMP2}, s{S_FAST_LEN}")
    e.raw(f"s_cbranch_scc0 {go_slow_lbl}")
    e.label(slow_done_lbl)


def emit_drain_guard_and_l_update(e: AsmEmitter, go_cold_lbl: str, cold_done_lbl: str) -> None:
    e.v_cmp_le_f32_s(S_TMP0, V_L_OLD[0], S_1M)
    e.v_cmp_le_f32_s(S_TMP1, V_L_OLD[1], S_1M)
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_M_READY}")
    e.v_cmp_le_f32_s(S_TMP1, V_L_TMP[0], S_4096)
    e.v_cmp_le_f32_s(S_TMP2, V_L_TMP[1], S_4096)
    e.raw(f"s_and_b32 s{S_TMP1}, s{S_TMP1}, s{S_TMP2}")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
    e.raw(f"s_cbranch_scc0 {go_cold_lbl}")
    e.label(cold_done_lbl)
    e.v_dual_add_f32(
        V_L_OLD[0], V_L_OLD[0], V_L_TMP[0],
        V_L_OLD[1], V_L_OLD[1], V_L_TMP[1],
    )


def emit_steady_iter(e: AsmEmitter, cfg: dict, u: int) -> None:
    s_prev = (u + 2) % 3
    s_cur = u
    lbl = f".L_u{u}"
    emit_half_a(e, cfg, s_prev, wt0_lbl=f"{lbl}_wt0", wt_done_lbl=f"{lbl}_wt_done", is_drain=False)
    e.raw("s_barrier_wait -1")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    emit_half_b_and_guard(
        e,
        cfg,
        s_cur,
        f"{lbl}_go_cold",
        f"{lbl}_cold_done",
        f"{lbl}_tdm_slow",
        f"{lbl}_tdm_done",
        f"{lbl}_go_slow",
        f"{lbl}_slow_done",
        u,
    )


def emit_drain_slot(e: AsmEmitter, cfg: dict, u: int) -> None:
    s_prev = (u + 2) % 3
    s_cur = u
    lbl = f".L_dr{u}"
    e.label(lbl)
    emit_half_a(e, cfg, s_prev, is_drain=True)
    e.raw("s_wait_alu depctr_va_vdst(0)")
    e.v_dual_mov_v(V_L_TMP[0], V_LSUM_HA(0), V_L_TMP[1], V_LSUM_HA(1) + 1)
    emit_softmax_wmma_rsum_serial(e, (1,), init_lsum=True)
    e.v_dual_add_f32(
        V_L_TMP[0], V_L_TMP[0], V_LSUM_SERIAL(0),
        V_L_TMP[1], V_L_TMP[1], V_LSUM_SERIAL(1) + 1,
    )
    e.raw("s_barrier_wait -1")
    emit_drain_guard_and_l_update(e, f"{lbl}_go_cold", f"{lbl}_cold_done")
    e.raw(f"s_branch .L_final_pv_s{s_cur}")


def emit_final_pv_only(e: AsmEmitter, cfg: dict, v_slot: int) -> None:
    e.label(f".L_final_pv_s{v_slot}")
    # 4-deep entry + dist=4 WMMA WAR-safe refill (WSM=2 safe at 2+ WGs/SIMD!).
    for d in range(4):
        emit_v_ds_pair(e, cfg, v_slot, d, 0)
    wait_cnt = [6, 4, 2, 2, 2, 2, 2, 0]
    steps = [(pk, d) for pk in (0, 1) for d in range(4)]
    for bi, (pk, d) in enumerate(steps):
        e.raw(f"s_wait_dscnt 0x{wait_cnt[bi]:02x}")
        for m in range(2):
            e.wmma(V_O(m, d), V_VBUF(d), V_P(m, pk), V_O(m, d))
        if 2 <= bi <= 5:
            npk, nd = steps[bi + 2]
            emit_v_ds_pair(e, cfg, v_slot, nd, npk)
        # Overlap 1/L Newton-Raphson across the 8x2=16 final PV WMMAs (V_EP_* aliases dead V_S tail).
        if bi == 0:
            e.v_dual_mov_v(V_EP_L[0], V_L_OLD[0], V_EP_L[1], V_L_OLD[1])
        elif bi == 1:
            for m in range(2):
                e.raw(f"v_rcp_f32 v{V_EP_T0[m]}, v{V_EP_L[m]}")
        elif bi == 3:
            for m in range(2):
                e.raw(f"v_fma_f32 v{V_EP_T1[m]}, -v{V_EP_L[m]}, v{V_EP_T0[m]}, s{S_ONE_F32}")
        elif bi == 5:
            for m in range(2):
                e.raw(f"v_fma_f32 v{V_EP_T0[m]}, v{V_EP_T0[m]}, v{V_EP_T1[m]}, v{V_EP_T0[m]}")
        elif bi == 6:
            for m in range(2):
                e.raw(f"v_cmp_eq_f32_e64 s{S_TMP0 + m}, 0, v{V_EP_L[m]}")
        elif bi == 7:
            for m in range(2):
                e.raw(f"v_cndmask_b32_e64 v{V_EP_RSC[m]}, v{V_EP_T0[m]}, 0, s{S_TMP0 + m}")
    e.raw("s_branch .L_exit_all")


# ---------------------------------------------------------------------------
# Built-In Static Verifiers: Zero-MSB, VGPR < 256, 0 %8/%16 Bank Conflicts
# ---------------------------------------------------------------------------


def verify_cfg_and_banks(lines: List[str]) -> dict:
    label_to_idx: Dict[str, int] = {}
    for idx, ln in enumerate(lines):
        if ln.endswith(":"):
            name = ln[:-1]
            assert name not in label_to_idx, f"Duplicate label {name}!"
            label_to_idx[name] = idx

    missing_labels: List[str] = []
    succs: Dict[int, List[int]] = {}
    for idx, ln in enumerate(lines):
        if ln.endswith(":"):
            succs[idx] = [idx + 1] if idx + 1 < len(lines) else []
            continue
        toks = ln.split()
        op = toks[0]
        assert op != "s_set_vgpr_msb", f"Unexpected s_set_vgpr_msb in Bank-0-only Occ=4 kernel: {ln}"
        if op == "s_branch":
            tgt = toks[1]
            if tgt not in label_to_idx:
                missing_labels.append(tgt)
                succs[idx] = []
            else:
                succs[idx] = [label_to_idx[tgt]]
        elif op in ("s_cbranch_scc0", "s_cbranch_scc1"):
            tgt = toks[1]
            nxt = [idx + 1] if idx + 1 < len(lines) else []
            if re.fullmatch(r"-?\d+", tgt):
                t_idx = idx + 1 + int(tgt)
                if 0 <= t_idx < len(lines):
                    nxt.append(t_idx)
            elif tgt not in label_to_idx:
                missing_labels.append(tgt)
            else:
                nxt.append(label_to_idx[tgt])
            succs[idx] = nxt
        else:
            succs[idx] = [idx + 1] if idx + 1 < len(lines) else []

    assert not missing_labels, f"Missing branch labels: {missing_labels}"

    visited = set()
    q = deque([0])
    visited.add(0)
    max_vgpr_seen = 0
    pkfma_bank8_conflicts = 0
    wmma_bank_conflicts = 0

    def extract_v_range(tok: str) -> Optional[Tuple[int, int]]:
        m1 = re.search(r"\bv\[(\d+):(\d+)\]", tok)
        if m1:
            return int(m1.group(1)), int(m1.group(2))
        m2 = re.search(r"\bv(\d+)\b", tok)
        if m2:
            v = int(m2.group(1))
            return v, v
        return None

    while q:
        idx = q.popleft()
        ln = lines[idx]
        if not ln.endswith(":"):
            toks = ln.split()
            op = toks[0]
            if op.startswith(("v_", "ds_")):
                if op.startswith("v_dual_"):
                    halves = [h.strip() for h in ln.split("::")]
                    assert len(halves) == 2
                    v_dsts = []
                    for h in halves:
                        hop = h.split()[0]
                        hparts = [p.strip() for p in h[len(hop) :].strip().split(",")]
                        vr_d = extract_v_range(hparts[0])
                        assert vr_d is not None
                        v_dsts.append(vr_d[0])
                        max_vgpr_seen = max(max_vgpr_seen, vr_d[1])
                        for pi in range(1, len(hparts)):
                            vr_s = extract_v_range(hparts[pi])
                            if vr_s is not None:
                                max_vgpr_seen = max(max_vgpr_seen, vr_s[1])
                    assert (v_dsts[0] & 1) != (v_dsts[1] & 1), f"VOPD parity violation: {ln}"
                else:
                    ops_str = ln[len(op) :].strip()
                    ops_clean = re.sub(r"\s+(op_sel\S*|offset:\S+)", "", ops_str)
                    parts = [p.strip() for p in ops_clean.split(",")]
                    for p in parts:
                        vr = extract_v_range(p)
                        if vr is not None:
                            max_vgpr_seen = max(max_vgpr_seen, vr[1])
                    if op == "v_pk_fma_f32" and len(parts) >= 4:
                        vr0 = extract_v_range(parts[1])
                        vr2 = extract_v_range(parts[3])
                        if vr0 and vr2:
                            b0 = {x % 8 for x in range(vr0[0], vr0[1] + 1)}
                            b2 = {x % 8 for x in range(vr2[0], vr2[1] + 1)}
                            if not b0.isdisjoint(b2):
                                pkfma_bank8_conflicts += 1
                    if op.startswith("v_wmma_") and len(parts) >= 4:
                        va = extract_v_range(parts[1])
                        vb = extract_v_range(parts[2])
                        vc = extract_v_range(parts[3])
                        if va and vb and (va[0] % 8) == (vb[0] % 8):
                            wmma_bank_conflicts += 1
                        if va and vc and (va[0] % 16) == (vc[0] % 16):
                            wmma_bank_conflicts += 1
                        if vb and vc and (vb[0] % 16) == (vc[0] % 16):
                            wmma_bank_conflicts += 1
        for s in succs[idx]:
            if s not in visited:
                visited.add(s)
                q.append(s)

    assert pkfma_bank8_conflicts == 0, f"Found {pkfma_bank8_conflicts} %8 pk_fma bank conflicts!"
    assert wmma_bank_conflicts == 0, f"Found {wmma_bank_conflicts} WMMA %8/%16 bank conflicts!"
    assert max_vgpr_seen < 256, f"Max physical VGPR v{max_vgpr_seen} >= 256!"
    return dict(
        missing_labels=0,
        msb_ops=0,
        pkfma_bank8_conflicts=0,
        wmma_bank_conflicts=0,
        max_vgpr=max_vgpr_seen,
        reachable_lines=len(visited),
        total_lines=len(lines),
    )


# ---------------------------------------------------------------------------
# Single-Variant Assembly Builder
# ---------------------------------------------------------------------------


def build_variant_asm(layout: str, split_partial: bool, wsm_mode: int = 2) -> Tuple[List[str], dict]:
    cfg = get_lds_layout(layout)
    e = AsmEmitter()

    # ---- Prologue (WSM=0 hardware dependency tracking) ----
    e.raw("s_wait_alu depctr_va_vdst(0)")
    e.raw("s_wait_alu depctr_sa_sdst(0)")
    emit_wsm(e, 0)
    e.raw(f"s_mov_b32 s{S_BR_ADDR}, %[br_addr]")
    # Entry sentinel (kAsmEntrySentinel == v_permlanex16_b32 lo mask) for check_qr_tdm_sched_resources.cmake.
    e.raw(f"s_mov_b32 s{S_PERM_LO}, %[entry_sentinel]")
    e.raw(f"v_and_b32 v{V_LANE}, 31, %[tid]")
    e.raw(f"v_lshrrev_b32 v{V_SCR[2]}, 5, %[tid]")
    e.raw(f"v_readfirstlane_b32 s{S_WAVE_ID_S}, v{V_SCR[2]}")
    e.raw(f"s_and_b32 s{S_SUB_WAVE}, s{S_WAVE_ID_S}, 1")
    e.raw(f"s_lshr_b32 s{S_IS_V_WAVE}, s{S_WAVE_ID_S}, 1")

    # Load bridge br[32..55] (6 b128) + wave's own K or V TDM desc (3 b128) = 9 ds_load_b128/wave!
    # (Q TDM was already fired by Wave 0 in C++ before __syncthreads(); pid0/pid1 are in br[44..45]!)
    e.raw(f"v_mov_b32 v{V_L_TMP[0]}, s{S_BR_ADDR}")
    br_v = 60
    for off_idx in range(8, 14):
        e.ds_load_b128(br_v + off_idx * 4, V_L_TMP[0], off_idx * 16)
    e.raw(f"s_lshl_b32 s{S_TMP0}, s{S_IS_V_WAVE}, 6")  # 0 for K-waves (br+0), 64 for V-waves (br+16)
    e.raw(f"v_add_nc_u32 v{V_L_TMP[1]}, s{S_TMP0}, v{V_L_TMP[0]}")
    for off_idx in range(3):
        e.ds_load_b128(br_v + off_idx * 4, V_L_TMP[1], off_idx * 16)
    e.raw("s_wait_dscnt 0x0")

    e.raw(f"v_readfirstlane_b32 s{S_PT_PTR_LO}, v{br_v + 32}")
    e.raw(f"v_readfirstlane_b32 s{S_PT_PTR_HI}, v{br_v + 33}")
    e.raw(f"v_readfirstlane_b32 s{S_K_START},   v{br_v + 42}")
    e.raw(f"v_readfirstlane_b32 s{S_NUM_TILES}, v{br_v + 43}")
    e.raw(f"s_sub_co_i32 s{S_LAST_TILE}, s{S_NUM_TILES}, 1")
    e.raw(f"s_sub_co_i32 s{S_NUM_TILES_M2}, s{S_NUM_TILES}, 2")
    e.raw(f"v_readfirstlane_b32 s{S_SEQLEN_K},  v{br_v + 46}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP1},      v{br_v + 47}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP2},      v{br_v + 48}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP3},      v{br_v + 49}")
    e.raw(f"v_readfirstlane_b32 s{S_SCALE},     v{br_v + 50}")
    e.raw(f"s_mov_b32 s{S_SCALE_HI}, s{S_SCALE}")
    e.raw(f"v_readfirstlane_b32 s{S_SMEM_BASE}, v{br_v + 51}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP4},      v{br_v + 53}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP5},      v{br_v + 54}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP6},      v{br_v + 55}")

    e.raw(f"s_cmp_eq_u32 s{S_IS_V_WAVE}, 0")
    e.raw("s_cbranch_scc0 .L_init_vwave")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G0 + i}, v{br_v + i}")
    for i in range(8):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G1 + i}, v{br_v + 4 + i}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_BASE_LO}, v{br_v + 34}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_BASE_HI}, v{br_v + 35}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_PSTR_LO}, v{br_v + 38}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_PSTR_HI}, v{br_v + 39}")
    e.raw(f"s_mul_i32 s{S_TMP0}, s{S_SUB_WAVE}, s{S_TMP5}")
    e.raw(f"s_add_co_u32 s{S_MY_BASE_LO}, s{S_MY_BASE_LO}, s{S_TMP0}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_BASE_HI}, s{S_MY_BASE_HI}, 0")
    e.raw(f"s_mul_i32 s{S_TMP0}, s{S_SUB_WAVE}, {cfg['k_wave_b']}")
    # 4-slot K write ring (mod 4): S_WR_LDS = K[0] + sub*k_wave_b, step=k_tile_b, lim=+4*k_tile_b
    e.raw(f"s_add_co_u32 s{S_WR_BASE}, s{S_SMEM_BASE}, s{S_TMP0}")
    e.raw(f"s_mov_b32 s{S_WR_LDS}, s{S_WR_BASE}")
    e.raw(f"s_mov_b32 s{S_WR_STEP}, {cfg['k_tile_b']}")
    e.raw(f"s_add_co_u32 s{S_WR_LIM}, s{S_WR_BASE}, {4 * cfg['k_tile_b']}")
    e.raw("s_branch .L_init_wv_done")

    e.label(".L_init_vwave")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G0 + i}, v{br_v + i}")
    for i in range(8):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G1 + i}, v{br_v + 4 + i}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_BASE_LO}, v{br_v + 36}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_BASE_HI}, v{br_v + 37}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_PSTR_LO}, v{br_v + 40}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_PSTR_HI}, v{br_v + 41}")
    e.raw(f"s_mul_i32 s{S_TMP0}, s{S_SUB_WAVE}, s{S_TMP6}")
    e.raw(f"s_add_co_u32 s{S_MY_BASE_LO}, s{S_MY_BASE_LO}, s{S_TMP0}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_BASE_HI}, s{S_MY_BASE_HI}, 0")
    e.raw(f"s_mul_i32 s{S_TMP0}, s{S_SUB_WAVE}, {cfg['v_wave_b']}")
    # 3-slot V write ring (mod 3): S_WR_LDS = V[0] + sub*v_wave_b, step=v_tile_b, lim=+3*v_tile_b
    e.raw(f"s_add_co_u32 s{S_WR_BASE}, s{S_SMEM_BASE}, {cfg['lds_v'][0]}")
    e.raw(f"s_add_co_u32 s{S_WR_BASE}, s{S_WR_BASE}, s{S_TMP0}")
    e.raw(f"s_mov_b32 s{S_WR_LDS}, s{S_WR_BASE}")
    e.raw(f"s_mov_b32 s{S_WR_STEP}, {cfg['v_tile_b']}")
    e.raw(f"s_add_co_u32 s{S_WR_LIM}, s{S_WR_BASE}, {3 * cfg['v_tile_b']}")

    e.label(".L_init_wv_done")
    e.raw(f"s_mov_b32 s{S_HAS_2_TDM}, 0")
    e.raw(f"s_mov_b32 s{S_K_CUR_OFF}, {cfg['k_tile_b']}")
    e.raw(f"s_mov_b32 s{S_K_NXT_OFF}, {2 * cfg['k_tile_b']}")

    e.raw(f"s_mov_b32 s{S_PERM_HI}, 0xfedcba98")
    e.raw(f"s_mov_b32 s{S_NEG_INF}, 0xFF800000")
    e.raw(f"s_mov_b32 s{S_ONE_F32}, 0x3F800000")
    e.raw(f"s_mov_b32 s{S_4096},    0x45800000")
    e.raw(f"s_mov_b32 s{S_1M},      0x49800000")
    e.raw(f"s_mov_b32 s{S_M_READY}, 0")

    e.raw(f"s_mov_b32 s{S_TDM_TILE}, 0")
    e.raw(f"v_readfirstlane_b32 s{S_PID_CURR}, v{br_v + 44}")
    e.raw(f"v_readfirstlane_b32 s{S_PID_NEXT}, v{br_v + 45}")

    # Wave owns 32 rows (m=0..1 -> wave_id * 32 + m * 16 + lane%16)
    e.raw(f"s_lshr_b32 s{S_TMP4}, s{S_TMP4}, 16")
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_SEQLEN_K}, 1")
    e.raw(f"v_and_b32 v{V_SCR[0]}, 15, v{V_LANE}")
    e.raw(f"v_lshrrev_b32 v{V_SCR[1]}, 4, v{V_LANE}")
    e.raw(f"v_lshlrev_b32 v{V_HALF_BIT}, 3, v{V_SCR[1]}")
    e.raw(f"s_lshl_b32 s{S_TMP7}, s{S_WAVE_ID_S}, 5")
    e.raw(f"v_add_nc_u32 v{V_SCR[2]}, s{S_TMP7}, v{V_SCR[0]}")
    for m in range(2):
        if m == 0:
            e.raw(f"v_lshrrev_b32 v{V_SCR[3]}, s{S_TMP4}, v{V_SCR[2]}")
        else:
            e.raw(f"v_add_nc_u32 v{V_SCR[3]}, {m * 16}, v{V_SCR[2]}")
            e.raw(f"v_lshrrev_b32 v{V_SCR[3]}, s{S_TMP4}, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_SCR[3]}, s{S_TMP1}, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_K_LO[m]}, s{S_TMP2}, v{V_SCR[3]}")
        e.raw(f"v_max_i32 v{V_K_LO[m]}, 0, v{V_K_LO[m]}")
        e.raw(f"v_add_nc_u32 v{V_K_LEN[m]}, s{S_TMP3}, v{V_SCR[3]}")
        e.raw(f"v_min_i32 v{V_K_LEN[m]}, s{S_TMP0}, v{V_K_LEN[m]}")

    if cfg["layout"] == "lin":
        e.raw(f"v_mul_lo_u32 v{V_SCR[3]}, v{V_SCR[0]}, {cfg['k_stride_b']}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3]}, v{V_SCR[1]}, 4, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_K_BASE}, s{S_SMEM_BASE}, v{V_SCR[3]}")
        e.raw(f"v_and_b32 v{V_SCR[3]}, 7, v{V_LANE}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3]}, v{V_SCR[1]}, 3, v{V_SCR[3]}")
        e.raw(f"v_mul_lo_u32 v{V_SCR[3]}, v{V_SCR[3]}, {cfg['v_stride_b']}")
        e.raw(f"v_bfe_u32 v{V_T0[0]}, v{V_LANE}, 3, 1")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3]}, v{V_T0[0]}, 4, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_SCR[3]}, s{S_SMEM_BASE}, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_V_BASE}, {cfg['lds_v'][0]}, v{V_SCR[3]}")
    else:
        e.raw(f"v_lshlrev_b32 v{V_SCR[3]}, 9, v{V_SCR[1]}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3]}, v{V_SCR[0]}, 4, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_K_BASE}, s{S_SMEM_BASE}, v{V_SCR[3]}")
        e.raw(f"v_lshlrev_b32 v{V_SCR[3]}, 10, v{V_SCR[1]}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3]}, v{V_SCR[0]}, 4, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_SCR[3]}, s{S_SMEM_BASE}, v{V_SCR[3]}")
        e.raw(f"v_add_nc_u32 v{V_V_BASE}, {cfg['lds_v'][0]}, v{V_SCR[3]}")

    # Q LDS read address for this wave (stored in V_SCR[0] until Q ds_load after barrier P0)
    e.raw(f"v_mul_lo_u32 v{V_SCR[3]}, v{V_SCR[2]}, {cfg['k_stride_b']}")
    e.raw(f"v_lshl_add_u32 v{V_SCR[3]}, v{V_SCR[1]}, 4, v{V_SCR[3]}")
    e.raw(f"v_add_nc_u32 v{V_SCR[3]}, s{S_SMEM_BASE}, v{V_SCR[3]}")
    e.raw(f"v_add_nc_u32 v{V_SCR[0]}, {cfg['lds_q']}, v{V_SCR[3]}")

    # Hoist K0/V0 TDM issue ahead of VGPR zeroing (pid0 already in S_PID_CURR!)
    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 0")
    e.raw("s_cbranch_scc1 .L_p0_skip_tdm")
    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc1 .L_p0_tail")
    emit_wave_tdm_issue(e, S_WR_LDS, S_PID_CURR, False, cfg, ".L_p0")
    e.raw("s_branch .L_p0_issued")
    e.label(".L_p0_tail")
    emit_compute_tail_wrows(e, S_TDM_TILE)
    emit_wave_tdm_issue(e, S_WR_LDS, S_PID_CURR, True, cfg, ".L_p0")
    e.label(".L_p0_issued")
    emit_advance_wr_lds(e)
    e.raw(f"s_mov_b32 s{S_PID_CURR}, s{S_PID_NEXT}")
    e.raw(f"s_mov_b32 s{S_TDM_TILE}, 1")
    e.raw(f"s_mov_b32 s{S_TMP0}, 2")
    emit_prefetch_pid_if_valid(e, S_PID_NEXT, S_TMP0, ".L_pf_p2")
    e.label(".L_p0_skip_tdm")

    # Fold V_K_LEN[0..1] and per-wave S_NUM_LEFT / S_STEADY_END inside Q + K0/V0 TDM latency
    e.raw(f"v_readfirstlane_b32 s{S_STEADY_END}, v{V_K_LEN[0]}")
    e.raw(f"v_readlane_b32 s{S_NUM_LEFT}, v{V_K_LO[1]}, 15")
    for m in range(2):
        e.raw(f"v_sub_nc_u32 v{V_K_LEN[m]}, v{V_K_LEN[m]}, v{V_K_LO[m]}")
        e.raw(f"v_add_nc_u32 v{V_K_LEN[m]}, 1, v{V_K_LEN[m]}")
        e.raw(f"v_max_i32 v{V_K_LEN[m]}, 0, v{V_K_LEN[m]}")
    e.raw(f"s_sub_co_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, s{S_K_START}")
    e.raw(f"s_add_co_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, 63")
    e.raw(f"s_ashr_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, 6")
    e.raw(f"s_max_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, 0")
    e.raw(f"s_sub_co_i32 s{S_STEADY_END}, s{S_STEADY_END}, s{S_K_START}")
    e.raw(f"s_sub_co_i32 s{S_STEADY_END}, s{S_STEADY_END}, 63")
    e.raw(f"s_ashr_i32 s{S_STEADY_END}, s{S_STEADY_END}, 6")
    e.raw(f"s_add_co_i32 s{S_STEADY_END}, s{S_STEADY_END}, 1")
    e.raw(f"s_max_i32 s{S_STEADY_END}, s{S_STEADY_END}, 0")
    # S_FAST_LEN = max(0, min(S_STEADY_END, S_LAST_TILE) - S_NUM_LEFT) for 1-branch interior check!
    e.raw(f"s_min_i32 s{S_FAST_LEN}, s{S_STEADY_END}, s{S_LAST_TILE}")
    e.raw(f"s_sub_co_i32 s{S_FAST_LEN}, s{S_FAST_LEN}, s{S_NUM_LEFT}")
    e.raw(f"s_max_i32 s{S_FAST_LEN}, s{S_FAST_LEN}, 0")

    # VOPD dual-issue VGPR initialization
    e.v_dual_mov_imm(V_M_LOG2[0], V_M_LOG2[1], f"s{S_NEG_INF}")
    e.raw(f"s_mov_b32 s{S_TMP0}, 0x3F803F80")
    e.v_dual_mov_imm(V_MSCL_LO[0], V_MSCL_LO[1], "0")
    e.v_dual_mov_imm(V_MSCL_HI[0], V_MSCL_HI[1], "0")
    e.v_dual_mov_imm(V_L_OLD[0], V_L_OLD[1], "0")
    e.v_dual_mov_imm(V_L_TMP[0], V_L_TMP[1], "0")
    for j in range(0, 8, 2):
        e.v_dual_mov_imm(V_ONES + j, V_ONES + j + 1, f"s{S_TMP0}")
    for m in range(2):
        for d in range(4):
            ob = V_O(m, d)
            for j in range(0, 8, 2):
                e.v_dual_mov_imm(ob + j, ob + j + 1, "0")

    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 0")
    e.raw("s_cbranch_scc1 .L_epilogue_zero")

    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    # K-waves issue BOTH K1 (slot 1) & K2 (slot 2) right after P0 (both disjoint from LIN Q in V1+V2!).
    e.raw(f"s_cmp_eq_u32 s{S_IS_V_WAVE}, 0")
    e.raw("s_cbranch_scc0 .L_p0_skip_k1")
    emit_wave_tdm_step_and_advance(e, cfg, ".L_k1_tdm", set_has2=False)
    emit_wave_tdm_step_and_advance(e, cfg, ".L_k2_tdm", set_has2=True)
    e.label(".L_p0_skip_k1")

    # Load Q from LDS (V_SCR[0] holds lane Q address; drained by emit_qk_serial's first s_wait_dscnt 0).
    for m in range(2):
        row_off = m * 16 * cfg["k_stride_b"]
        for kc in range(2):
            dst = V_Q(m, kc)
            e.ds_load_b128(dst, V_SCR[0], row_off + kc * 64)
            e.ds_load_b128(dst + 4, V_SCR[0], row_off + kc * 64 + 32)

    if wsm_mode > 0:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_wait_alu depctr_sa_sdst(0)")
        emit_wsm(e, wsm_mode)

    # ---- Prologue Tile 0 ----
    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 0")
    emit_qk_serial(e, cfg, V_K_BASE, cfg["lds_k"][0])

    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc1 .L_t0_go_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc1 .L_t0_go_mask")
    e.label(".L_t0_mask_done")

    emit_rowmax_all2(e)
    for m in range(2):
        e.raw(f"v_mul_f32_e32 v{V_M_LOG2[m]}, s{S_SCALE}, v{V_RM[m]}")
    emit_sync_mscl_from_mlog2(e)
    emit_recompute_m_ready(e)

    emit_softmax_wmma_rsum_serial(e, (0, 1), init_lsum=True)
    # Save exact L_tile(0) into V_L_OLD[0..1] (and zero V_L_TMP so Half A w=17 adds +0 on first steady/drain!).
    # Wait: in M256xN64, Prologue sets V_L_OLD = L_tile(0) AND V_B1_TMP = 0 (already 0 from init!),
    # so the first Half A (on Tile 1) adds V_L_OLD += 0! Same here: V_L_TMP is already 0!
    e.v_dual_mov_v(V_L_OLD[0], V_LSUM_SERIAL(0), V_L_OLD[1], V_LSUM_SERIAL(1) + 1)

    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc1 .L_final_pv_s0")

    # ---- Prologue Barrier P1 (Q 100% consumed -> safe to issue V1 & V2, plus K3!) ----
    e.raw(f"s_cmp_lg_u32 s{S_HAS_2_TDM}, 0")
    e.raw("s_cbranch_scc0 .L_p1_wt0")
    e.raw("s_wait_tensorcnt 0x1")
    e.raw("s_branch .L_p1_wt_done")
    e.label(".L_p1_wt0")
    e.raw("s_wait_tensorcnt 0x0")
    e.label(".L_p1_wt_done")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.raw(f"s_cmp_eq_u32 s{S_IS_V_WAVE}, 0")
    e.raw("s_cbranch_scc0 .L_p1_vwave")
    # K-waves: K2 still in flight -> issue K3 into slot 3!
    emit_wave_tdm_step_and_advance(e, cfg, ".L_p1_k3_tdm", set_has2=True)
    e.raw("s_branch .L_p1_tdm_done")
    e.label(".L_p1_vwave")
    # V-waves: issue V1 into slot 1 AND V2 into slot 2!
    emit_wave_tdm_step_and_advance(e, cfg, ".L_p1_v1_tdm", set_has2=False)
    emit_wave_tdm_step_and_advance(e, cfg, ".L_p1_v2_tdm", set_has2=True)
    e.label(".L_p1_tdm_done")

    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 1")
    emit_qk_serial(e, cfg, V_K_BASE, cfg["lds_k"][1])

    # Prime ONLY V[0](pk=0, d=2)->B3, matching steady Half-A entry!
    emit_v_ds_pair(e, cfg, 0, 2, 0)

    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc1 .L_t1_go_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc1 .L_t1_go_mask")
    e.label(".L_t1_mask_done")

    # Entry drain check for N == 2 (S_TILE_IDX == 1 == S_LAST_TILE); steady loop checks drain via S_FAST_LEN!
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
    e.raw("s_cbranch_scc0 .L_dr1")

    # ---- Period-3 Unrolled Steady Mainloop (u = 1, 2, 0) ----
    e.label(".L_main_u1")
    emit_steady_iter(e, cfg, 1)

    e.label(".L_main_u2")
    emit_steady_iter(e, cfg, 2)

    e.label(".L_main_u0")
    emit_steady_iter(e, cfg, 0)
    e.raw("s_branch .L_main_u1")

    # ---- Out-of-Line Steady Helpers (wt0, tdm_slow, mask/drain slow stubs) ----
    for u in (1, 2, 0):
        lbl = f".L_u{u}"
        nxt_u = (u + 1) % 3
        e.label(f"{lbl}_wt0")
        e.raw("s_wait_tensorcnt 0x0")
        e.raw(f"s_branch {lbl}_wt_done")
        e.label(f"{lbl}_tdm_slow")
        emit_wave_tdm_step_and_advance(e, cfg, f"{lbl}_ts", set_has2=True)
        e.raw(f"s_branch {lbl}_tdm_done")
        e.label(f"{lbl}_go_slow")
        e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
        e.raw(f"s_cbranch_scc1 {lbl}_go_mask")
        e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
        e.raw(f"s_cbranch_scc1 {lbl}_go_mask")
        e.label(f"{lbl}_mask_done")
        e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
        e.raw(f"s_cbranch_scc0 .L_dr{nxt_u}")
        e.raw(f"s_branch {lbl}_slow_done")

    # ---- Drain Blocks & Final PV-Only Blocks ----
    for u in (1, 2, 0):
        emit_drain_slot(e, cfg, u)
    for vs in (0, 1, 2):
        emit_final_pv_only(e, cfg, vs)

    # ---- Out-of-Line Shared Mask-Only Helper ----
    mask_callers = [
        (".L_t0_go_mask", ".L_t0_mask_done"),
        (".L_t1_go_mask", ".L_t1_mask_done"),
        (".L_u1_go_mask", ".L_u1_mask_done"),
        (".L_u2_go_mask", ".L_u2_mask_done"),
        (".L_u0_go_mask", ".L_u0_mask_done"),
    ]
    for mid, (go_lbl, _) in enumerate(mask_callers):
        e.label(go_lbl)
        e.raw(f"s_mov_b32 s{S_SUB_RET}, {mid}")
        if mid < len(mask_callers) - 1:
            e.raw("s_branch .L_mask_only_helper")

    e.label(".L_mask_only_helper")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    emit_fast_wave_skip_mask_only(e, ".L_mo")
    for mid, (_, ret_lbl) in enumerate(mask_callers):
        if mid < len(mask_callers) - 1:
            e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, {mid}")
            e.raw(f"s_cbranch_scc1 {ret_lbl}")
        else:
            e.raw(f"s_branch {ret_lbl}")

    # ---- Out-of-Line Shared Cold Exact Single-Tile Handler ----
    cold_callers = [
        (".L_u1_go_cold", ".L_u1_cold_done", 1, 2),
        (".L_u2_go_cold", ".L_u2_cold_done", 2, 0),
        (".L_u0_go_cold", ".L_u0_cold_done", 0, 1),
        (".L_dr1_go_cold", ".L_dr1_cold_done", 1, None),
        (".L_dr2_go_cold", ".L_dr2_cold_done", 2, None),
        (".L_dr0_go_cold", ".L_dr0_cold_done", 0, None),
    ]
    for cid, (go_lbl, _, s_cur, _) in enumerate(cold_callers):
        e.label(go_lbl)
        e.raw(f"s_mov_b32 s{S_SUB_RET}, {cid}")
        e.raw(f"s_mov_b32 s{S_COLD_K_OFF}, s{S_K_CUR_OFF}")
        if cid < len(cold_callers) - 1:
            e.raw("s_branch .L_cold_exact_handler")

    e.label(".L_cold_exact_handler")
    if wsm_mode > 0:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_wait_alu depctr_sa_sdst(0)")
        emit_wsm(e, 0)
    # Steady callers (S_SUB_RET < 3) already incremented S_TILE_IDX in Half B post[17]; restore t!
    e.raw(f"s_cmp_lt_u32 s{S_SUB_RET}, 3")
    e.raw("s_cbranch_scc0 .L_ce_idx_ok")
    e.raw(f"s_sub_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
    e.label(".L_ce_idx_ok")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    # Save lane K slot address in V_GUARD_TMP (not clobbered by emit_qk_serial's B0..B3!).
    e.raw(f"v_add_nc_u32 v{V_GUARD_TMP}, s{S_COLD_K_OFF}, v{V_K_BASE}")
    emit_qk_serial(e, cfg, V_GUARD_TMP, 0)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc1 .L_ce_do_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc0 .L_ce_mask_done")
    e.label(".L_ce_do_mask")
    emit_fast_wave_skip_mask_only(e, ".L_cem")
    e.label(".L_ce_mask_done")
    emit_rowmax_all2(e)
    # Pigeonhole rescale for 2 rows: steady guard fires when L_old[0] + L_old[1] > 2^20,
    # so at least one row > 2^19 (0x49000000 = 524288.0f) and gets shifted by +19.0f (0x41980000).
    for m in range(2):
        e.raw(f"v_cmp_lt_f32_e32 vcc_lo, 0x49000000, v{V_L_OLD[m]}")
        e.raw(f"v_add_f32 v{V_T0[m]}, 0x41980000, v{V_M_LOG2[m]}")
        e.raw(f"v_cndmask_b32_e32 v{V_T0[m]}, v{V_M_LOG2[m]}, v{V_T0[m]}, vcc_lo")
        e.raw(f"v_mul_f32_e32 v{V_T1[m]}, s{S_SCALE}, v{V_RM[m]}")
        e.v_max_num(V_T1[m], V_T0[m], V_T1[m])
        e.raw(f"v_sub_f32 v{V_T0[m]}, v{V_M_LOG2[m]}, v{V_T1[m]}")
        e.v_mov_v(V_M_LOG2[m], V_T1[m])
        e.v_exp(V_RSC_COLD[m], V_T0[m])
    e.raw("s_nop 7")
    e.raw("s_nop 7")
    for m in range(2):
        e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{V_M_LOG2[m]}")
        e.raw(f"v_cndmask_b32_e64 v{V_RSC_COLD[m]}, v{V_RSC_COLD[m]}, 0, vcc_lo")
        e.raw(f"v_mul_f32_e32 v{V_L_OLD[m]}, v{V_L_OLD[m]}, v{V_RSC_COLD[m]}")
        emit_o_rescale_m(e, m, V_RSC_COLD)
    emit_sync_mscl_from_mlog2(e)
    emit_recompute_m_ready(e)
    emit_softmax_wmma_rsum_serial(e, (0, 1), init_lsum=True)
    e.v_dual_mov_v(V_L_TMP[0], V_LSUM_SERIAL(0), V_L_TMP[1], V_LSUM_SERIAL(1) + 1)
    e.raw(f"s_cmp_lt_u32 s{S_SUB_RET}, 3")
    e.raw("s_cbranch_scc0 .L_ce_ret_drain")
    for cid, (_, ret_lbl, s_cur, s_nxt) in enumerate(cold_callers[:3]):
        e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, {cid}")
        e.raw(f"s_cbranch_scc0 .L_ce_not_{cid}")
        assert s_nxt is not None
        e.raw(f"v_add_nc_u32 v{V_K_RD_ADDR}, s{S_K_NXT_OFF}, v{V_K_BASE}")
        emit_qk_serial(e, cfg, V_K_RD_ADDR, 0)
        # Prime ONLY V[s_cur](pk=0, d=2)->B3 to match steady Half-A entry!
        emit_v_ds_pair(e, cfg, s_cur, 2, 0)
        e.raw(f"s_add_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
        e.raw(f"s_sub_co_u32 s{S_TMP2}, s{S_TILE_IDX}, s{S_NUM_LEFT}")
        if wsm_mode > 0:
            e.raw("s_wait_alu depctr_va_vdst(0)")
            e.raw("s_wait_alu depctr_sa_sdst(0)")
            emit_wsm(e, wsm_mode)
        e.raw(f"s_branch {ret_lbl}")
        e.label(f".L_ce_not_{cid}")
    e.label(".L_ce_ret_drain")
    if wsm_mode > 0:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_wait_alu depctr_sa_sdst(0)")
        emit_wsm(e, wsm_mode)
    for cid, (_, ret_lbl, _, _) in enumerate(cold_callers[3:], start=3):
        if cid < len(cold_callers) - 1:
            e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, {cid}")
            e.raw(f"s_cbranch_scc1 {ret_lbl}")
        else:
            e.raw(f"s_branch {ret_lbl}")

    # ---- Epilogue ----
    e.label(".L_exit_all")
    if wsm_mode > 0:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_wait_alu depctr_sa_sdst(0)")
        emit_wsm(e, 0)
    e.raw("s_branch .L_epilogue")

    e.label(".L_epilogue_zero")
    e.v_dual_mov_imm(V_EP_RSC[0], V_EP_RSC[1], "0")

    e.label(".L_epilogue")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    # Signal WG barrier early so it hides behind 64-96 rescale/cvt VALU ops + br[68..72] DS loads!
    e.raw("s_barrier_signal -1")
    e.raw(f"v_mov_b32 v{V_T0[0]}, s{S_BR_ADDR}")
    e.ds_load_b128(V_SCR[0], V_T0[0], 68 * 4)                      # o_ptr_lo, o_ptr_hi, o_row_stride_bytes, valid_q
    e.raw(f"ds_load_b32 v{V_RM[0]}, v{V_T0[0]} offset:{72 * 4}")   # pack_shift
    if split_partial:
        e.raw(f"v_rcp_f32 v{V_EP_T0[0]}, s{S_SCALE}")
        e.raw(f"v_fma_f32 v{V_EP_T1[0]}, -s{S_SCALE}, v{V_EP_T0[0]}, s{S_ONE_F32}")
        e.raw(f"v_fma_f32 v{V_EP_T0[0]}, v{V_EP_T0[0]}, v{V_EP_T1[0]}, v{V_EP_T0[0]}")
        for m in range(2):
            e.raw(f"v_mul_f32_e32 v{V_M_LOG2[m]}, v{V_M_LOG2[m]}, v{V_EP_T0[0]}")

    for m in range(2):
        emit_o_rescale_m(e, m, V_EP_RSC)

    if not split_partial:
        for m in range(2):
            for d in range(4):
                ob = V_O(m, d)
                pb = V_O_BF16(m, d)
                for j in range(4):
                    e.v_cvt_pk_bf16(pb + j, ob + 2 * j, ob + 2 * j + 1)

    # Unpack global O metadata (already completed behind VALU ops) before wave-private swizzled LDS transpose
    e.raw("s_wait_dscnt 0x0")
    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_SCR[0]}")  # o_ptr_lo
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{V_SCR[1]}")  # o_ptr_hi
    e.raw(f"v_readfirstlane_b32 s{S_TMP2}, v{V_SCR[2]}")  # o_row_stride_bytes
    e.raw(f"v_readfirstlane_b32 s{S_TMP3}, v{V_SCR[3]}")  # valid_q
    e.raw(f"v_readfirstlane_b32 s{S_TMP4}, v{V_RM[0]}")   # pack_shift
    e.raw(f"s_mov_b32 s{S_TMP5}, 1")
    e.raw(f"s_lshl_b32 s{S_TMP5}, s{S_TMP5}, s{S_TMP4}")
    e.raw(f"s_add_co_i32 s{S_TMP5}, s{S_TMP5}, -1")       # pack_mask = (1 << ps) - 1

    if split_partial:
        # Wave-private XOR-swizzled LDS (8 KB/wave = 32 KB total) -> vectorized FP32 global_store_b128
        # (16-byte aligned; zero LDS bank conflicts, zero epilogue TDM store, zero second barrier).
        e.raw(f"s_lshl_b32 s{S_TMP7}, s{S_WAVE_ID_S}, 13")
        e.raw(f"s_add_co_u32 s{S_TMP7}, s{S_SMEM_BASE}, s{S_TMP7}")       # wave_base = smem + wave * 8192
        e.raw(f"v_and_b32 v200, 15, v{V_LANE}")                           # lane_row = 0..15
        e.raw(f"v_lshrrev_b32 v201, 4, v{V_LANE}")                        # lane_half = 0..1
        e.raw(f"v_and_b32 v202, 7, v200")                                 # r & 7
        e.raw(f"v_lshlrev_b32 v204, 1, v201")                             # lane_half << 1
        e.raw(f"v_xor_b32 v202, v202, v204")                              # swz0 = (r&7) ^ (lane_half<<1)
        e.raw(f"v_lshlrev_b32 v203, 8, v200")                             # lane_row * 256
        e.raw(f"v_add_nc_u32 v203, s{S_TMP7}, v203")                      # row_base
        # 4 store addr VGPRs: v192=(d0,s0), v193=(d0,s1), v194=(d1,s0), v195=(d1,s1); d=2,3 use +128!
        for idx, xor_k in enumerate((0, 1, 4, 5)):
            if xor_k == 0:
                e.raw(f"v_lshl_add_u32 v{192 + idx}, v202, 4, v203")
            else:
                e.raw(f"v_xor_b32 v204, {xor_k}, v202")
                e.raw(f"v_lshl_add_u32 v{192 + idx}, v204, 4, v203")
        # Precompute wave-private m_arr / l_arr LDS store addr in br + BR_ML_OUT
        e.raw(f"s_lshl_b32 s{S_TMP6}, s{S_WAVE_ID_S}, 5")
        e.raw(f"v_add_nc_u32 v205, s{S_TMP6}, v200")                      # wave*32 + lane_row
        e.raw(f"v_lshl_add_u32 v{V_GUARD_TMP}, v205, 2, s{S_BR_ADDR}")
        e.raw("s_barrier_wait -1")
        for m in range(2):
            m_off = m * 4096
            for d in range(4):
                ob = V_O(m, d)
                a0 = 192 + (d & 1) * 2
                d_off = 128 if d >= 2 else 0
                e.ds_store_b128(a0, ob + 0, m_off + d_off)
                e.ds_store_b128(a0 + 1, ob + 4, m_off + d_off)
        for m in range(2):
            e.ds_store_b32(V_GUARD_TMP, V_M_LOG2[m], BR_ML_OUT + m * 64)
            e.ds_store_b32(V_GUARD_TMP, V_L_OLD[m], BR_ML_OUT + 512 + m * 64)
        # Overlap read-address setup behind 16 ds_store_b128 + 4 ds_store_b32
        e.raw(f"v_lshrrev_b32 v200, 3, v{V_LANE}")                        # r_sub = 0..3
        e.raw(f"v_and_b32 v201, 7, v{V_LANE}")                            # col16 = 0..7
        e.raw(f"v_xor_b32 v202, v201, v200")                              # even swz_col16
        e.raw(f"v_lshl_add_u32 v203, v200, 8, s{S_TMP7}")                 # wave_base + r_sub * 256
        e.raw(f"v_lshl_add_u32 v196, v202, 4, v203")                      # lds_addr_even
        e.raw(f"v_xor_b32 v204, 4, v202")                                 # odd swz_col16
        e.raw(f"v_add_nc_u32 v205, 1024, v203")                           # wave_base + (r_sub+4) * 256
        e.raw(f"v_lshl_add_u32 v197, v204, 4, v205")                      # lds_addr_odd
        e.raw(f"v_lshlrev_b32 v206, 4, v201")                             # col16 * 16
        e.raw(f"v_add_nc_u32 v207, s{S_TMP6}, v200")                      # row_in_wg (k=0)
        e.raw("s_wait_dscnt 0x0")
        # Two 4-batch bursts (k=0..3 then k=4..7), each batch loads 2 x b128 (cols 0..31 and 32..63)
        for half_k in (0, 4):
            for j in range(4):
                k = half_k + j
                av = 196 if (k & 1) == 0 else 197
                roff = (k // 2) * 2048
                dst0 = 128 + j * 8
                e.ds_load_b128(dst0, av, roff)
                e.ds_load_b128(dst0 + 4, av, roff + 128)
            for j in range(4):
                k = half_k + j
                if k > 0:
                    e.raw("v_add_nc_u32 v207, 4, v207")
                e.raw(f"v_lshrrev_b32 v208, s{S_TMP4}, v207")             # q_row
                e.raw(f"v_and_b32 v209, s{S_TMP5}, v207")                 # h_sub
                e.raw("v_lshl_add_u32 v209, v209, 8, v206")               # h_sub * 256 + col16 * 16
                e.raw(f"v_mul_lo_u32 v210, v208, s{S_TMP2}")              # q_row * po_row_stride_bytes
                e.raw("v_add_nc_u32 v210, v210, v209")
                e.raw(f"v_add_co_u32 v212, vcc_lo, s{S_TMP0}, v210")
                e.raw(f"v_add_co_ci_u32_e64 v213, vcc_lo, s{S_TMP1}, 0, vcc_lo")
                wcnt = (3 - j) * 2
                e.raw(f"s_wait_dscnt 0x{wcnt:x}")
                e.raw(f"v_cmp_gt_u32_e32 vcc_lo, s{S_TMP3}, v208")
                e.raw(f"s_and_saveexec_b32 s{S_TMP6}, vcc_lo")
                dst0 = 128 + j * 8
                e.raw(f"global_store_b128 v[212:213], v[{dst0}:{dst0 + 3}], off")
                e.raw(f"global_store_b128 v[212:213], v[{dst0 + 4}:{dst0 + 7}], off offset:128")
                e.raw(f"s_mov_b32 exec_lo, s{S_TMP6}")
    else:
        # Wave-private XOR-swizzled LDS (4 KB/wave = 16 KB total) -> vectorized BF16 global_store_b128
        # (16-byte aligned; zero LDS bank conflicts, zero epilogue TDM store, zero second barrier).
        e.raw(f"s_lshl_b32 s{S_TMP7}, s{S_WAVE_ID_S}, 12")
        e.raw(f"s_add_co_u32 s{S_TMP7}, s{S_SMEM_BASE}, s{S_TMP7}")       # wave_base = smem + wave * 4096
        e.raw(f"v_and_b32 v200, 15, v{V_LANE}")                           # lane_row = 0..15
        e.raw(f"v_lshrrev_b32 v201, 4, v{V_LANE}")                        # lane_half = 0..1
        e.raw(f"v_and_b32 v202, 7, v200")                                 # r & 7
        e.raw(f"v_xor_b32 v202, v202, v201")                              # swz_c0 = (r&7) ^ lane_half
        e.raw(f"v_lshl_add_u32 v203, v200, 7, s{S_TMP7}")                 # wave_base + lane_row * 128
        for d in range(4):
            if d == 0:
                e.raw("v_lshl_add_u32 v192, v202, 4, v203")
            else:
                e.raw(f"v_xor_b32 v204, {2 * d}, v202")
                e.raw(f"v_lshl_add_u32 v{192 + d}, v204, 4, v203")
        e.raw("s_barrier_wait -1")
        for m in range(2):
            m_off = m * 2048
            for d in range(4):
                e.ds_store_b128(192 + d, V_O_BF16(m, d), m_off)
        # Overlap read-address setup behind 8 conflict-free ds_store_b128
        e.raw(f"v_lshrrev_b32 v200, 3, v{V_LANE}")                        # r_sub = 0..3
        e.raw(f"v_and_b32 v201, 7, v{V_LANE}")                            # col16 = 0..7
        e.raw(f"v_xor_b32 v202, v201, v200")                              # even swz_col16
        e.raw(f"v_lshl_add_u32 v203, v200, 7, s{S_TMP7}")                 # wave_base + r_sub * 128
        e.raw("v_lshl_add_u32 v196, v202, 4, v203")                       # lds_addr_even
        e.raw("v_xor_b32 v204, 4, v202")                                  # odd swz_col16
        e.raw("v_add_nc_u32 v205, 512, v203")                             # wave_base + (r_sub+4) * 128
        e.raw("v_lshl_add_u32 v197, v204, 4, v205")                       # lds_addr_odd
        e.raw("v_lshlrev_b32 v206, 4, v201")                              # col16 * 16
        e.raw(f"s_lshl_b32 s{S_TMP6}, s{S_WAVE_ID_S}, 5")
        e.raw(f"v_add_nc_u32 v207, s{S_TMP6}, v200")                      # row_in_wg (k=0)
        e.raw("s_wait_dscnt 0x0")
        # Issue all 8 conflict-free ds_load_b128 into v128..159, then pipeline 8 coalesced global_store_b128!
        for k in range(8):
            av = 196 if (k & 1) == 0 else 197
            roff = (k // 2) * 1024
            e.ds_load_b128(128 + k * 4, av, roff)
        for k in range(8):
            if k > 0:
                e.raw("v_add_nc_u32 v207, 4, v207")
            e.raw(f"v_lshrrev_b32 v208, s{S_TMP4}, v207")                 # q_row
            e.raw(f"v_and_b32 v209, s{S_TMP5}, v207")                     # h_sub
            e.raw("v_lshl_add_u32 v209, v209, 7, v206")                   # h_sub * 128 + col16 * 16
            e.raw(f"v_mul_lo_u32 v210, v208, s{S_TMP2}")                  # q_row * o_row_stride_bytes
            e.raw("v_add_nc_u32 v210, v210, v209")
            e.raw(f"v_add_co_u32 v212, vcc_lo, s{S_TMP0}, v210")
            e.raw(f"v_add_co_ci_u32_e64 v213, vcc_lo, s{S_TMP1}, 0, vcc_lo")
            e.raw(f"s_wait_dscnt 0x{7 - k:x}")
            e.raw(f"v_cmp_gt_u32_e32 vcc_lo, s{S_TMP3}, v208")
            e.raw(f"s_and_saveexec_b32 s{S_TMP6}, vcc_lo")
            dst = 128 + k * 4
            e.raw(f"global_store_b128 v[212:213], v[{dst}:{dst + 3}], off")
            e.raw(f"s_mov_b32 exec_lo, s{S_TMP6}")

    # Unique exit sentinel surviving into llvm-objdump disassembly for check_qr_tdm_sched_resources.cmake.
    e.raw(f"s_mov_b32 s{S_PERM_LO}, %[exit_sentinel]")

    vinfo = verify_cfg_and_banks(e.lines)
    wsm2_mins = audit_wsm2_hazards(
        "\n".join(e.lines),
        quiet=True,
        kernel_tag=f"BP D64 M128N64 occ4 ({layout}, sp={split_partial})",
        min_rules_override=BP_M128N64_WSM2_MIN_RULES_OVERRIDE,
    )
    vinfo["wsm2_mins"] = wsm2_mins
    return e.lines, vinfo


# gfx1250 WAVE_SCHED_MODE=2 effective floor overrides for M128xN64 occ=4.
# Reproducibly verified on gfx1250 silicon by TEST(BatchPrefillCodegenApi, Gfx1250Wsm2HazardFloorsContract)
# in test/ck_tile/fmha/test_batch_prefill_codegen_api.cpp (positive controls RAW:WMMA->VALU @ 0c and
# worst-case reverse-order WAR:WMMA->VALU @ 0c and @ 1c fail under WSM=2; reverse WAR:WMMA->VALU passes
# with 0 errors starting at 2c intervening non-WMMA cycles, and all relaxed floors below pass with 0
# errors across 256x128x64 trials checking all 8 WMMA output VGPRs) and cross-checked against the
# ROCm 10.3 LLVM WSM=2 codegen oracle:
# - RAW:VALU->WMMA >= 3c: 0 errors at 1c (3x margin); LLVM WSM=2 emits no s_wait_alu.
# - RAW:TRANS->VALU >= 7c (actual min site .L_t0_mask_done): 0 errors at 7c.
# - WAR:WMMA->VALU >= 9c intervening non-WMMA cycles (actual min site .L_dr1 has 9c VALU+TRANS;
#   audit measures oc directly when wc < 16 so 0c/1c hazards fail closed; hardware passes reverse
#   overwrite at >= 2c, giving 4.5x margin).
# - WAR:WMMA->DS >= 8c (0 intervening insns before ds_load_b128; LDS round-trip adds ~20c+ before
#   VGPR writeback, 0 errors even on reverse-order v[44:47] first). Reconciled with the C++ policy
#   full-drain notes (block_fmha_batch_prefill_pipeline_qr_ks_vs_tdm_sched_*page_tile_policy.hpp):
#   in compiler-scheduled C++ without KeepOperandLive, clang can free an operand VGPR immediately and
#   schedule a 0c VALU/DS overwrite behind a counted depctr_va_vdst(k>=1) while an older out-of-order
#   WMMA is still reading operands; hand-scheduled ASM never relies on counted va_vdst(k>=1) for
#   operand reuse and instead enforces deterministic CFG-wide spacing via audit_wsm2_hazards.
# - WAW:VALU->DS >= 5c, WAW:WMMA->DS >= 16c: ALU/WMMA retire well ahead of ~20c+ DS load writeback
#   (0 errors verified at 3c for WAW:VALU->DS).
# - WAR:DS->DS >= 1c (prologue .L_p0_skip_k1): DS issues vaddr read in-order before data return.
BP_M128N64_WSM2_MIN_RULES_OVERRIDE: Dict[str, int] = {
    "RAW:TRANS->VALU": 7,
    "RAW:VALU->WMMA": 3,
    "RAW:WMMA->WMMA": 24,
    "WAR:DS->DS": 1,
    "WAR:VALU->DS": 1,
    "WAR:WMMA->DS": 8,
    "WAR:WMMA->VALU": 9,
    "WAW:VALU->DS": 5,
    "WAW:WMMA->DS": 16,
}


# ---------------------------------------------------------------------------
# Unified C++ Header Renderer
# ---------------------------------------------------------------------------


def render_header() -> Tuple[str, Dict[str, dict]]:
    cfg_shf = get_lds_layout("shf")
    cfg_lin = get_lds_layout("lin")

    def suff(line: str) -> str:
        return re.sub(r"(\.L_[A-Za-z0-9_]+)", r"\1%=", line)

    clob_s = ", ".join(f'"s{i}"' for i in range(36, 98))
    clob_v = ", ".join(f'"v{i}"' for i in range(4, 256))

    lines: List[str] = [
        "// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier: MIT",
        "//",
        "// AUTO-GENERATED by gen_bp_d64_m128n64_occ4_asm.py (wsm=2, Bank-0 Occ=4) -- DO NOT HAND-EDIT",
        "//",
        "// WAVE_SCHED_MODE=2 hazard contract (full-CFG fixpoint audit at generation time; VOPD-aware,",
        "// fail-closed on unknown opcodes, age = max(wmma_cycles, other_cycles) except",
        "// WAR:WMMA->VALU/TRANS uses other_cycles when wmma_cycles < 16; gfx1250 silicon +",
        "// ROCm 10.3 LLVM WSM=2 oracle backed overrides):",
        *format_wsm2_hazard_contract({**WSM2_MIN_RULES, **BP_M128N64_WSM2_MIN_RULES_OVERRIDE}).splitlines(),
        "// clang-format off",
        "",
        "#pragma once",
        "",
        '#include "ck_tile/core/arch/amd_buffer_addressing_builtins.hpp"',
        '#include "ck_tile/core/config.hpp"',
        '#include "ck_tile/ops/fmha/detail/fmha_gfx1250_asm_common.hpp"',
        '#include "ck_tile/ops/fmha/detail/fmha_tdm_2d.hpp"',
        "",
        "#include <cmath>",
        "#include <cstdint>",
        "",
        "namespace ck_tile {",
        "namespace detail {",
        "namespace bp_d64_m128n64_occ4_asm {",
        "",
        f"inline constexpr std::uint32_t kBridgeFlushScratch = {BR_FLUSH_SCRATCH}u;",
        f"inline constexpr std::uint32_t kBridgeMlOut        = {BR_ML_OUT}u;",
        "",
        "template <bool kIsShf>",
        "struct LdsConfig;",
        "",
        "template <>",
        "struct LdsConfig<true>",
        "{",
        f"    static constexpr std::uint32_t kLdsK0         = {cfg_shf['lds_k'][0]}u;",
        f"    static constexpr std::uint32_t kLdsK1         = {cfg_shf['lds_k'][1]}u;",
        f"    static constexpr std::uint32_t kLdsK2         = {cfg_shf['lds_k'][2]}u;",
        f"    static constexpr std::uint32_t kLdsK3         = {cfg_shf['lds_k'][3]}u;",
        f"    static constexpr std::uint32_t kLdsV0         = {cfg_shf['lds_v'][0]}u;",
        f"    static constexpr std::uint32_t kLdsV1         = {cfg_shf['lds_v'][1]}u;",
        f"    static constexpr std::uint32_t kLdsV2         = {cfg_shf['lds_v'][2]}u;",
        f"    static constexpr std::uint32_t kLdsBridge     = {cfg_shf['lds_bridge']}u;",
        f"    static constexpr std::uint32_t kLdsQ          = {cfg_shf['lds_q']}u;",
        f"    static constexpr std::uint32_t kLdsTotalBytes = {cfg_shf['lds_total']}u;",
        "};",
        "",
        "template <>",
        "struct LdsConfig<false>",
        "{",
        f"    static constexpr std::uint32_t kLdsK0         = {cfg_lin['lds_k'][0]}u;",
        f"    static constexpr std::uint32_t kLdsK1         = {cfg_lin['lds_k'][1]}u;",
        f"    static constexpr std::uint32_t kLdsK2         = {cfg_lin['lds_k'][2]}u;",
        f"    static constexpr std::uint32_t kLdsK3         = {cfg_lin['lds_k'][3]}u;",
        f"    static constexpr std::uint32_t kLdsV0         = {cfg_lin['lds_v'][0]}u;",
        f"    static constexpr std::uint32_t kLdsV1         = {cfg_lin['lds_v'][1]}u;",
        f"    static constexpr std::uint32_t kLdsV2         = {cfg_lin['lds_v'][2]}u;",
        f"    static constexpr std::uint32_t kLdsBridge     = {cfg_lin['lds_bridge']}u;",
        f"    static constexpr std::uint32_t kLdsQ          = {cfg_lin['lds_q']}u;",
        f"    static constexpr std::uint32_t kLdsTotalBytes = {cfg_lin['lds_total']}u;",
        "};",
        "",
        "template <std::uint32_t DataSizeCode,",
        "          bool PadEnable,",
        "          std::uint32_t PadInterval = 0u,",
        "          std::uint32_t PadAmount   = 0u>",
        "CK_TILE_DEVICE void write_tdm_2d(std::uint32_t* dst,",
        "                                 std::uint32_t lds_addr,",
        "                                 std::uint64_t global_addr,",
        "                                 std::uint32_t tensor_dim0,",
        "                                 std::uint32_t tensor_dim1,",
        "                                 std::uint16_t tile_dim0,",
        "                                 std::uint16_t tile_dim1,",
        "                                 std::uint64_t row_stride_elems,",
        "                                 std::uint16_t wg_mask)",
        "{",
        "    ::ck_tile::detail::write_qr_tdm_2d<DataSizeCode, PadEnable, PadInterval, PadAmount>(",
        "        dst,",
        "        lds_addr,",
        "        global_addr,",
        "        tensor_dim0,",
        "        tensor_dim1,",
        "        tile_dim0,",
        "        tile_dim1,",
        "        row_stride_elems,",
        "        wg_mask);",
        "}",
        "",
        "CK_TILE_DEVICE void fire_tdm_load(const std::uint32_t* tdm)",
        "{",
        "    ::ck_tile::detail::fire_qr_tdm_2d_load_from_desc(tdm);",
        "}",
        "",
        "template <bool kIsShf>",
        "CK_TILE_DEVICE void write_lse_epilogue(const std::uint8_t* smem, std::uint32_t tid)",
        "{",
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)",
        "    std::uint32_t ep_off = LdsConfig<kIsShf>::kLdsBridge;",
        '    asm volatile("s_mov_b32 %0, %0" : "+s"(ep_off) :: "memory");',
        "    const std::uint32_t* br_ep = reinterpret_cast<const std::uint32_t*>(smem + ep_off);",
        "    const std::uintptr_t lse_addr_ep =",
        "        static_cast<std::uintptr_t>(br_ep[80]) | (static_cast<std::uintptr_t>(br_ep[81]) << 32);",
        "    if(lse_addr_ep == 0ull)",
        "        return;",
        "    const std::uint32_t valid_q_ep = br_ep[82];",
        "    const std::uint32_t ps_ep      = br_ep[85];",
        "    const std::uint64_t nh_str_lse =",
        "        static_cast<std::uint64_t>(br_ep[86]) | (static_cast<std::uint64_t>(br_ep[87]) << 32);",
        "    const float* m_arr = reinterpret_cast<const float*>(smem + ep_off + kBridgeMlOut);",
        "    const float* l_arr = m_arr + 128u;",
        "    float scale_s_ep;",
        "    __builtin_memcpy(&scale_s_ep, &br_ep[83], 4);",
        "    const std::uint32_t r        = tid;",
        "    const std::uint32_t q_tok_ep = r >> ps_ep;",
        "    if(q_tok_ep < valid_q_ep)",
        "    {",
        "        const std::uint32_t g_idx_ep = r & ((1u << ps_ep) - 1u);",
        "        const float m_val            = m_arr[r];",
        "        const float l_val            = l_arr[r];",
        "        const bool has_nan           = __builtin_isnan(l_val) || __builtin_isnan(m_val);",
        "        const float lse              = has_nan",
        '                                           ? __builtin_nanf("")',
        "                                           : ((l_val > 0.0f)",
        "                                                  ? (m_val * scale_s_ep + logf(l_val))",
        "                                                  : -__builtin_inff());",
        "        reinterpret_cast<float __attribute__((address_space(1)))*>(lse_addr_ep)[static_cast<std::uint64_t>(g_idx_ep) * nh_str_lse + q_tok_ep] =",
        "            lse;",
        "    }",
        "#else",
        "    (void)smem;",
        "    (void)tid;",
        "#endif",
        "}",
        "",
        "template <bool kIsShf, bool kSplitPartial>",
        "CK_TILE_DEVICE void run_d64_m128n64_occ4_mainloop(std::uint32_t bridge_addr, std::uint32_t tid);",
        "",
    ]

    stats: Dict[str, dict] = {}
    for is_shf, layout in ((True, "shf"), (False, "lin")):
        for split_partial in (False, True):
            asm_lines, vinfo = build_variant_asm(layout, split_partial, wsm_mode=2)
            tag = f"{layout}_{'sp' if split_partial else 'unsplit'}"
            u1_s = asm_lines.index(".L_main_u1:")
            dr_s = asm_lines.index(".L_dr1:")
            loop_ins = [ln for ln in asm_lines[u1_s:dr_s] if not ln.endswith(":")]
            ctr = Counter(ln.split()[0] for ln in loop_ins)
            stats[tag] = dict(
                tot_ins=sum(1 for ln in asm_lines if not ln.endswith(":")),
                loop_ins=len(loop_ins),
                loop_wmma=ctr["v_wmma_f32_16x16x32_bf16"],
                loop_exp=ctr["v_exp_f32"],
                **vinfo,
            )
            shf_str = "true" if is_shf else "false"
            sp_str = "true" if split_partial else "false"
            lines += [
                "template <>",
                f"CK_TILE_DEVICE void run_d64_m128n64_occ4_mainloop<{shf_str}, {sp_str}>(",
                "    std::uint32_t bridge_addr, std::uint32_t tid)",
                "{",
                "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)",
                "#if defined(__clang__)",
                "#pragma clang diagnostic push",
                '#pragma clang diagnostic ignored "-Woverlength-strings"',
                "#endif",
                "    asm volatile(",
            ]
            for ln in asm_lines:
                lines.append(f'        "{suff(ln)}\\n\\t"')
            lines += [
                "        :",
                '        : [br_addr] "s"(bridge_addr), [tid] "v"(tid),',
                '          [entry_sentinel] "i"(::ck_tile::detail::gfx1250_asm::kAsmEntrySentinel),',
                '          [exit_sentinel] "i"(::ck_tile::detail::gfx1250_asm::kAsmExitSentinel)',
                f'        : {clob_s}, {clob_v}, "vcc", "scc", "memory"',
                "    );",
                "#if defined(__clang__)",
                "#pragma clang diagnostic pop",
                "#endif",
                "#else",
                "    (void)bridge_addr;",
                "    (void)tid;",
                "#endif",
                "}",
                "",
            ]

    lines += [
        "} // namespace bp_d64_m128n64_occ4_asm",
        "} // namespace detail",
        "} // namespace ck_tile",
        "// clang-format on",
        "",
    ]
    return "\n".join(lines), stats


def main() -> int:
    default_out = (
        Path(__file__).resolve().parent
        / "block_fmha_batch_prefill_pipeline_d64_m128n64_occ4_asm.hpp"
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    rendered, stats = render_header()
    if args.check:
        if not args.output.exists() or args.output.read_text() != rendered:
            print(f"[FAIL] {args.output} mismatch!", file=sys.stderr)
            return 1
        print(f"[PASS] {args.output.name} matches generator byte-for-byte ({stats})")
        return 0

    args.output.write_text(rendered)
    for tag, st in stats.items():
        print(
            f"[GEN] {tag:12s}: tot={st['tot_ins']} loop={st['loop_ins']} "
            f"WMMA={st['loop_wmma']} EXP={st['loop_exp']} max_vgpr=v{st['max_vgpr']} "
            f"msb={st['msb_ops']} bank8={st['pkfma_bank8_conflicts']} wmma_bank={st['wmma_bank_conflicts']}"
        )
    print(f"[GEN] Wrote {args.output} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
