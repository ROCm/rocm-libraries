#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Deterministic generator for the gfx1250 4-wave D64 BF16 M256xN64 Occ=2 v5h0 inline-ASM mainloop.

Generates block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_asm.hpp with:
  - 4 wave32 waves (128 threads), M=256, N=64, D=64, P=64, BF16, 104,960 B LDS (<= 160 KiB)
  - 504 manual physical VGPRs (Banks 0-1, reserved to <= 512 via reserve_512_vgprs_cold, Occ=2, 0 scratch)
  - 100% Exact Online Softmax via LazyMax-Exact + Unified Single-Tile Cold Exact Handler
    (no fixed-max assumption, no whole-sequence Anchor-Max rerun, no BF16 Q prescaling)
  - Four compile-time specializations: {vectorized/shuffled, linear} x {unsplit BF16 O, SplitPartial FP32 O}
  - Epilogue drains ds_store_b128/b32 (s_wait_dscnt 0) and returns to C++ so the caller issues
    CK's canonical PLAT-216123 6-lane LDS Write-Q flush (amd_gfx1250_lds_flush_scratch_direct_copy)
    at wave-private kBridgeFlushScratch = 368 + wave_id * 4 before block_sync_lds<0>() and Wave-0
    tensor_store_from_lds.
  - Built-in static verifiers: Half-A/Half-B schedule hazard audit, CFG bank-MSB uniqueness,
    max physical VGPR < 504, and 0 %8 register-bank conflicts on v_pk_fma_f32.

Usage:
  python3 gen_bp_d64_m256n64_occ2_asm.py           # regenerate header in place
  python3 gen_bp_d64_m256n64_occ2_asm.py --check   # verify committed header matches exactly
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
# Physical VGPR Allocation (max = v503 -> 504 VGPRs <= 512 -> Occ = 2)
# Bank 0 (v4..v255):  V_MSCL + V_B1_TMP + V_L_OLD + V_V_BASE + V_ONES + V_VBUF/LSUM + V_S01 + V_O
# Bank 1 (v256..503): V_K_BASE + V_TID + V_Q + V_SCR + V_KBUF(+cold) + V_S23 + V_P + V_M/K_LO/HI + V_PAIR_SCR
# ---------------------------------------------------------------------------

# Bank 0 (v4..v255, 252 / 252 used)
V_MSCL_LO = [4, 5, 6, 7]  # %8 = 4,5,6,7: -m_log2 (0 if -Inf), used for p in (0,2)
V_MSCL_HI = [8, 9, 10, 11]  # %8 = 0,1,2,3: -m_log2 (0 if -Inf), used for p in (4,6)
V_B1_TMP = [12, 13, 14, 15]  # %8 = 4,5,6,7: L_tile(t)[0..3] copied from V_LSUM(0..3)+0
V_L_OLD_B1 = [16, 17, 18, 19]  # %8 = 0,1,2,3: exact running L (disjoint %8 from V_B1_TMP)
V_V_BASE = 20  # smem_base + lane V offset (Bank 0, same bank as V_VBUF)
V_GUARD_TMP = [21, 22, 23]  # Bank-0 scratch for compressed L_old/L_tile sum guard
V_ONES = 24  # v24..31 (%8 = 0): constant BF16 1.0 (0x3F803F80), init once in prologue


def V_VBUF(slot: int) -> int:
    """Permanent 4-buffer Bank-0 V prefetch ring (v32..63), XOR-1 offset disjoint %16 from V_O."""
    assert 0 <= slot < 4
    r = 32 + (slot ^ 1) * 8
    assert (r % 8) == 0 and r + 7 <= 63
    return r


def V_LSUM(m: int) -> int:
    """Zero-extra-VGPR alias of V_VBUF(m) for WMMA_ROWSUM accumulators (Bank 0, v32..63)."""
    return V_VBUF(m)


def V_O(m: int, d: int) -> int:
    assert 0 <= m < 4 and 0 <= d < 4
    r = 128 + (m * 4 + d) * 8
    assert (r % 8) == 0 and r + 7 <= 255
    return r


def V_O_BF16(m: int, d: int) -> int:
    """Epilogue BF16 staging buffer aliasing dead Bank-0 V_S(m, 0..1) (v64..127)."""
    assert 0 <= m < 4 and 0 <= d < 4
    r = 64 + (m * 4 + d) * 4
    assert (r % 4) == 0 and r + 3 <= 127
    return r


# Bank 1 (v256..v503, 246 / 248 used, 2 spare: v502..503)
V_K_BASE = 256  # smem_base + lane K offset (Bank 1, same bank as V_KBUF)
V_HALF_BIT = 257
V_LANE = 258
V_WAVE_ID = 259


def V_Q(m: int, kc: int) -> int:
    assert 0 <= m < 4 and 0 <= kc < 2
    r = 260 + (m * 2 + kc) * 8
    assert (r % 8) == 4 and r + 7 <= 323
    return r


V_SCR = [324, 325, 326, 327]  # %8 = 4,5,6,7: shadow for k=24,25 in steady; V_RM in prologue/cold
V_RM = V_SCR


def V_KBUF(buf: int) -> int:
    """Permanent 4-buffer Bank-1 K prefetch ring (v328..359), disjoint %16 from kc=1 V_S."""
    assert 0 <= buf < 4
    r = (336, 328, 344, 352)[buf]
    assert (r % 8) == 0 and r + 7 <= 359
    return r


# Aliased Bank-1 temps when V_KBUF is 100% dead (mask helper, cold handler, prologue, epilogue)
V_RSC_B1 = [332, 333, 334, 335]  # %8 = 4,5,6,7: cold rescale & epilogue 1/L factor
V_MASK_B1 = 344  # v344..351
V_T0 = [352, 353, 354, 355]  # %8 = 0,1,2,3
V_T1 = [356, 357, 358, 359]  # %8 = 4,5,6,7


def V_S(m: int, n: int) -> int:
    """Split score tiles: n in (0,1) in Bank 0 (v64..127), n in (2,3) in Bank 1 (v360..423).
    n=2 is placed at %16==0 (matching n=0) and n=3 at %16==8 (matching n=1) so every kc=1
    QK WMMA reads 3 distinct %16 VGPR quad-banks (src0=V_KBUF, src1=V_Q, src2=V_S)."""
    assert 0 <= m < 4 and 0 <= n < 4
    if n < 2:
        r = 64 + (m * 2 + n) * 8
        assert (r % 8) == 0 and r + 7 <= 127
        return r
    r = 360 + (m * 2 + (3 - n)) * 8
    assert (r % 8) == 0 and r + 7 <= 423
    return r


def V_P(m: int, pk: int) -> int:
    assert 0 <= m < 4 and 0 <= pk < 2
    r = 428 + (m * 2 + pk) * 8
    assert (r % 8) == 4 and r + 7 <= 491
    return r


V_M_LOG2 = [424, 425, 426, 427]  # %8 = 0,1,2,3: exact running m_log2 (-Inf if uninit/masked)
V_K_LO = [492, 493, 494, 495]
V_K_LEN = [496, 497, 498, 499]  # Prologue stores k_hi temporarily, then folds max(0, k_hi - k_lo + 1)
V_PAIR_SCR = 500  # v500..501 (2-aligned, %8=4,5): Bank-1 shadow pair for k=26 in steady loop


# ---------------------------------------------------------------------------
# SGPR Allocation (s36..s91 <= 104 SGPRs)
# ---------------------------------------------------------------------------
S_MY_G0 = 36  # s36..39 (4-aligned)
S_MY_G1 = 40  # s40..47 (4-aligned)
S_PT_PTR_LO = 48
S_PT_PTR_HI = 49
S_MY_BASE_LO = 50
S_MY_BASE_HI = 51
S_MY_PSTR_LO = 52
S_MY_PSTR_HI = 53
S_PID_CURR = 54
S_PID_NEXT = 55
S_SCALE = 56  # s56:57 (2-aligned for v_pk_fma_f32: scale * log2e)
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
S_M_READY = 69  # 32-bit lane mask: exec_lo iff ALL 4 rows have finite m_log2 > -Inf
S_MY_LDS = [70, 71, 72]
S_TDM_TILE = 73
S_K_START = 74
S_NEG_INF = 75
S_ONE_F32 = 76
S_4096 = 77  # 0x45800000 = 4096.0f (L_tile single-tile overflow guard)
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
S_1M = 90  # 0x49800000 = 1048576.0f = 2^20 (L_old cumulative growth guard)
S_COLD_K_OFF = 91  # LDS K slot byte offset passed into .L_cold_exact_handler

# Bridge layout (bytes inside the 2,560 B LDS_Bridge at offset 65,536):
#   0..351   : br[0..87] parameter & TDM descriptors
#   352..367 : 16 B unused padding
#   368..383 : 4 wave-private 4-byte PLAT-216123 LDS Write-Q flush scratch dwords
#   384..2431: m_arr[256] (1024 B) + l_arr[256] (1024 B)
BR_FLUSH_SCRATCH = 368
BR_ML_OUT = 384


def get_lds_layout(layout: str) -> dict:
    assert layout in ("shf", "lin")
    if layout == "lin":
        k_stride_b, v_stride_b = 144, 160
        k_wave_b, v_wave_b = 32 * 144, 32 * 160
        k_tile_b, v_tile_b = 2 * k_wave_b, 2 * v_wave_b
    else:
        k_stride_b, v_stride_b = 144, 0
        k_wave_b, v_wave_b = 4096, 4096
        k_tile_b, v_tile_b = 8192, 8192
    lds_k = [0, k_tile_b, 2 * k_tile_b]
    lds_v_base = 3 * k_tile_b
    lds_v = [lds_v_base, lds_v_base + v_tile_b, lds_v_base + 2 * v_tile_b]
    kv_end = lds_v_base + 3 * v_tile_b
    assert kv_end <= 65536
    lds_bridge = 65536
    lds_q = lds_bridge + 2560
    lds_total = ((lds_q + 256 * 144 + 255) // 256) * 256
    assert lds_total == 104960 and lds_total <= 163840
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
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.msb: Optional[List[int]] = None

    def raw(self, line: str) -> None:
        self.lines.append(line)

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")
        self.msb = None

    def label_bank(self, name: str, bank: int) -> None:
        assert self.msb == [bank, bank, bank, bank] or self.msb is None
        self.lines.append(f"{name}:")
        self.msb = [bank, bank, bank, bank]

    def label_bank0(self, name: str) -> None:
        self.label_bank(name, 0)

    def label_bank1(self, name: str) -> None:
        self.label_bank(name, 1)

    def reset_msb(self, val: int = 0) -> None:
        self.raw(f"s_set_vgpr_msb 0x{val:02X}")
        self.msb = [val & 3, (val >> 2) & 3, (val >> 4) & 3, (val >> 6) & 3]

    def set_msb(
        self,
        *,
        dst: Optional[int] = None,
        src0: Optional[int] = None,
        src1: Optional[int] = None,
        src2: Optional[int] = None,
    ) -> None:
        cur = [0, 0, 0, 0] if self.msb is None else list(self.msb)
        nxt = [
            cur[0] if src0 is None else src0,
            cur[1] if src1 is None else src1,
            cur[2] if src2 is None else src2,
            cur[3] if dst is None else dst,
        ]
        if self.msb is None or nxt != self.msb:
            val = nxt[0] | (nxt[1] << 2) | (nxt[2] << 4) | (nxt[3] << 6)
            self.raw(f"s_set_vgpr_msb 0x{val:02X}")
            self.msb = nxt

    def set_msb_bank(self, bank: int) -> None:
        self.set_msb(dst=bank, src0=bank, src1=bank, src2=bank)

    def set_msb_val(self, val: int) -> None:
        self.set_msb(
            src0=val & 3,
            src1=(val >> 2) & 3,
            src2=(val >> 4) & 3,
            dst=(val >> 6) & 3,
        )

    @staticmethod
    def _bank(v: int) -> int:
        assert 0 <= v < 504, f"VGPR {v} >= 504!"
        return v >> 8

    @staticmethod
    def _vr(v: int) -> str:
        return f"v{v & 255}"

    @staticmethod
    def _vrange(v: int, count: int) -> str:
        b0 = v >> 8
        b1 = (v + count - 1) >> 8
        assert b0 == b1, f"VGPR range v[{v}:{v + count - 1}] crosses 256-VGPR bank boundary!"
        return f"v[{v & 255}:{(v & 255) + count - 1}]"

    def wmma(self, dst: int, a: int, b: int, c: Optional[int]) -> None:
        db, ab, bb = self._bank(dst), self._bank(a), self._bank(b)
        cb = None if c is None else self._bank(c)
        # Enforce zero %8 VGPR operand bank conflict between WMMA src0 (a) and src1 (b)
        assert (a % 8) != (b % 8), f"WMMA src0={a} and src1={b} collide on %8 VGPR bank!"
        self.set_msb(dst=db, src0=ab, src1=bb, src2=cb)
        c_str = "0" if c is None else self._vrange(c, 8)
        self.raw(
            f"v_wmma_f32_16x16x32_bf16 {self._vrange(dst, 8)}, {self._vrange(a, 8)}, "
            f"{self._vrange(b, 8)}, {c_str}"
        )

    def ds_load_b128(self, dst: int, addr: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(dst=self._bank(dst), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_load_b128 {self._vrange(dst, 4)}, {self._vr(addr)}{off}")

    def ds_load_tr16_b128(self, dst: int, addr: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(dst=self._bank(dst), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_load_tr16_b128 {self._vrange(dst, 4)}, {self._vr(addr)}{off}")

    def ds_store_b128(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(src0=self._bank(addr), src1=self._bank(data))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b128 {self._vr(addr)}, {self._vrange(data, 4)}{off}")

    def ds_store_b32(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(src0=self._bank(addr), src1=self._bank(data))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b32 {self._vr(addr)}, {self._vr(data)}{off}")

    def v_mov_imm(self, dst: int, imm: str) -> None:
        self.set_msb(dst=self._bank(dst))
        self.raw(f"v_mov_b32 {self._vr(dst)}, {imm}")

    def v_dual_mov_imm(self, dst0: int, dst1: int, imm: str) -> None:
        b0, b1 = self._bank(dst0), self._bank(dst1)
        assert b0 == b1, f"v_dual_mov_b32 destinations v{dst0}, v{dst1} cross bank!"
        assert (dst0 & 1) != (dst1 & 1), f"v_dual_mov_b32 parity conflict: v{dst0}, v{dst1}!"
        self.set_msb_bank(b0)
        self.raw(
            f"v_dual_mov_b32 {self._vr(dst0)}, {imm} :: v_dual_mov_b32 {self._vr(dst1)}, {imm}"
        )

    def v_dual_mov_v(self, dst0: int, src0: int, dst1: int, src1: int) -> None:
        b0 = self._bank(dst0)
        assert all(
            self._bank(x) == b0 for x in (dst0, src0, dst1, src1)
        ), f"v_dual_mov_b32 operands cross bank: ({dst0},{src0}) :: ({dst1},{src1})"
        assert (dst0 & 1) != (dst1 & 1), f"v_dual_mov_b32 dst parity conflict: v{dst0}, v{dst1}!"
        assert (src0 % 4) != (src1 % 4), f"v_dual_mov_b32 src0 %4 conflict: v{src0}, v{src1}!"
        self.set_msb_bank(b0)
        self.raw(
            f"v_dual_mov_b32 {self._vr(dst0)}, {self._vr(src0)} :: "
            f"v_dual_mov_b32 {self._vr(dst1)}, {self._vr(src1)}"
        )

    def v_mov_v(self, dst: int, src: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(src))
        self.raw(f"v_mov_b32 {self._vr(dst)}, {self._vr(src)}")

    def v_add_f32(self, dst: int, s0: int, s1: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(s0), src1=self._bank(s1))
        self.raw(f"v_add_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")

    def v_dual_add_f32(
        self, dst0: int, s0a: int, s0b: int, dst1: int, s1a: int, s1b: int
    ) -> None:
        b0 = self._bank(dst0)
        assert all(
            self._bank(x) == b0 for x in (dst0, s0a, s0b, dst1, s1a, s1b)
        ), f"v_dual_add_f32 operands cross bank: ({dst0},{s0a},{s0b}) :: ({dst1},{s1a},{s1b})"
        assert (dst0 & 1) != (dst1 & 1), f"v_dual_add_f32 dst parity conflict: v{dst0}, v{dst1}!"
        assert (s0a % 4) != (s1a % 4), f"v_dual_add_f32 src0 %4 conflict: v{s0a}, v{s1a}!"
        assert (s0b % 4) != (s1b % 4), f"v_dual_add_f32 src1 %4 conflict: v{s0b}, v{s1b}!"
        self.set_msb_bank(b0)
        self.raw(
            f"v_dual_add_f32 {self._vr(dst0)}, {self._vr(s0a)}, {self._vr(s0b)} :: "
            f"v_dual_add_f32 {self._vr(dst1)}, {self._vr(s1a)}, {self._vr(s1b)}"
        )

    def v_cmp_le_f32_s(self, sdst: int, vsrc: int, ssrc: int) -> None:
        self.set_msb(src0=self._bank(vsrc))
        self.raw(f"v_cmp_le_f32_e64 s{sdst}, {self._vr(vsrc)}, s{ssrc}")

    def v_max_num(self, dst: int, s0: int, s1: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(s0), src1=self._bank(s1))
        self.raw(f"v_max_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")

    def v_max3_num(self, dst: int, s0: int, s1: int, s2: int) -> None:
        self.set_msb(
            dst=self._bank(dst),
            src0=self._bank(s0),
            src1=self._bank(s1),
            src2=self._bank(s2),
        )
        self.raw(
            f"v_max3_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}, {self._vr(s2)}"
        )

    def v_pk_fma_scale_m(self, dst_pair: int, src0_pair: int, m: int) -> None:
        """Zero-%8-conflict packed FMA selecting V_MSCL_LO or V_MSCL_HI by src0_pair % 8."""
        p_mod = src0_pair % 8
        assert p_mod in (0, 2, 4, 6), f"Unexpected src0_pair={src0_pair} (%8={p_mod})"
        mscl_arr = V_MSCL_LO if p_mod in (0, 2) else V_MSCL_HI
        mscl_pair = mscl_arr[m & ~1]
        assert (mscl_pair % 2) == 0
        s0_banks = {src0_pair % 8, (src0_pair + 1) % 8}
        s2_banks = {mscl_pair % 8, (mscl_pair + 1) % 8}
        assert s0_banks.isdisjoint(s2_banks), f"%8 conflict: src0={src0_pair} vs src2={mscl_pair}"
        self.set_msb(
            dst=self._bank(dst_pair),
            src0=self._bank(src0_pair),
            src2=self._bank(mscl_pair),
        )
        sel = "op_sel_hi:[1,0,0]" if (m & 1) == 0 else "op_sel:[0,0,1] op_sel_hi:[1,0,1]"
        self.raw(
            f"v_pk_fma_f32 {self._vrange(dst_pair, 2)}, {self._vrange(src0_pair, 2)}, "
            f"s[{S_SCALE}:{S_SCALE_HI}], {self._vrange(mscl_pair, 2)} {sel}"
        )

    def v_pk_add_m(self, dst_pair: int, src0_pair: int, m: int) -> None:
        """Zero-%8-conflict packed ADD (S + (-m)) for q_prescaled exact online-softmax fallback."""
        p_mod = src0_pair % 8
        assert p_mod in (0, 2, 4, 6), f"Unexpected src0_pair={src0_pair} (%8={p_mod})"
        mscl_arr = V_MSCL_LO if p_mod in (0, 2) else V_MSCL_HI
        mscl_pair = mscl_arr[m & ~1]
        assert (mscl_pair % 2) == 0
        s0_banks = {src0_pair % 8, (src0_pair + 1) % 8}
        s1_banks = {mscl_pair % 8, (mscl_pair + 1) % 8}
        assert s0_banks.isdisjoint(s1_banks), f"%8 conflict: src0={src0_pair} vs src1={mscl_pair}"
        self.set_msb(
            dst=self._bank(dst_pair),
            src0=self._bank(src0_pair),
            src1=self._bank(mscl_pair),
        )
        sel = "op_sel_hi:[1,0]" if (m & 1) == 0 else "op_sel:[0,1] op_sel_hi:[1,1]"
        self.raw(
            f"v_pk_add_f32 {self._vrange(dst_pair, 2)}, {self._vrange(src0_pair, 2)}, "
            f"{self._vrange(mscl_pair, 2)} {sel}"
        )

    def v_pk_mul_rsc_m(self, dst_pair: int, src0_pair: int, m: int) -> None:
        rsc_pair = V_RSC_B1[m & ~1]
        assert (rsc_pair % 2) == 0
        self.set_msb(
            dst=self._bank(dst_pair),
            src0=self._bank(src0_pair),
            src1=self._bank(rsc_pair),
        )
        sel = "op_sel_hi:[1,0]" if (m & 1) == 0 else "op_sel:[0,1] op_sel_hi:[1,1]"
        self.raw(
            f"v_pk_mul_f32 {self._vrange(dst_pair, 2)}, {self._vrange(src0_pair, 2)}, "
            f"{self._vrange(rsc_pair, 2)} {sel}"
        )

    def v_exp(self, dst: int, src: int, keep_src1: Optional[int] = None) -> None:
        if keep_src1 is not None:
            self.set_msb(dst=self._bank(dst), src0=self._bank(src), src1=keep_src1)
        else:
            self.set_msb(dst=self._bank(dst), src0=self._bank(src))
        self.raw(f"v_exp_f32 {self._vr(dst)}, {self._vr(src)}")

    def v_cvt_pk_bf16(self, dst: int, s0: int, s1: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(s0), src1=self._bank(s1))
        self.raw(f"v_cvt_pk_bf16_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")


def emit_wsm(e: AsmEmitter, mode: int) -> None:
    if mode >= 0:
        e.raw(f"s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), {mode}")


# ---------------------------------------------------------------------------
# LDS Load Helpers (100% same-bank: K in Bank 0, V in Bank 1)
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


def emit_v_ds_pair(e: AsmEmitter, cfg: dict, v_slot: int, buf: int, pk: int, d: int) -> None:
    assert 0 <= v_slot < 3 and 0 <= buf < 4 and 0 <= pk < 2 and 0 <= d < 4
    dst = V_VBUF(buf)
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


def emit_wave_tdm_step_and_advance(e: AsmEmitter, lds_sgpr: int, cfg: dict, lbl: str) -> None:
    saved_msb = e.msb
    e.raw(f"s_cmp_lt_i32 s{S_TDM_TILE}, s{S_NUM_TILES}")
    e.raw(f"s_cbranch_scc0 {lbl}_skip")
    e.raw("s_wait_kmcnt 0x0")
    e.raw(f"s_cmp_eq_i32 s{S_TDM_TILE}, s{S_LAST_TILE}")
    e.raw(f"s_cbranch_scc1 {lbl}_tail")
    emit_wave_tdm_issue(e, lds_sgpr, S_PID_CURR, False, cfg, lbl)
    e.raw(f"s_branch {lbl}_issued")
    e.label(f"{lbl}_tail")
    emit_compute_tail_wrows(e, S_TDM_TILE)
    emit_wave_tdm_issue(e, lds_sgpr, S_PID_CURR, True, cfg, lbl)
    e.label(f"{lbl}_issued")
    e.raw(f"s_mov_b32 s{S_PID_CURR}, s{S_PID_NEXT}")
    e.raw(f"s_add_co_i32 s{S_TDM_TILE}, s{S_TDM_TILE}, 1")
    e.raw(f"s_add_co_i32 s{S_TMP0}, s{S_TDM_TILE}, 1")
    emit_prefetch_pid_if_valid(e, S_PID_NEXT, S_TMP0, f"{lbl}_pf")
    e.label(f"{lbl}_skip")
    e.msb = saved_msb


# ---------------------------------------------------------------------------
# Shared Cold / Prologue / Drain Helpers
# ---------------------------------------------------------------------------


def emit_qk_serial(e: AsmEmitter, cfg: dict, addr_v: int, slot_off: int) -> None:
    qk_all = [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1), (2, 0, 0), (2, 1, 1), (3, 0, 0), (3, 1, 1)]
    emit_k_ds_pair_addr(e, cfg, addr_v, slot_off, 0, 0, 0)
    for si, (n, kc, cur_kb) in enumerate(qk_all):
        e.raw("s_wait_dscnt 0x00")
        if si + 1 < 8:
            nn, nkc, nxt_kb = qk_all[si + 1]
            emit_k_ds_pair_addr(e, cfg, addr_v, slot_off, nxt_kb, nn, nkc)
        for m in range(4):
            e.wmma(V_S(m, n), V_KBUF(cur_kb), V_Q(m, kc), None if kc == 0 else V_S(m, n))
    e.raw("s_wait_alu depctr_va_vdst(0)")


def emit_fast_wave_skip_mask_only(e: AsmEmitter, lbl: str) -> None:
    # V_K_LO, V_K_LEN (precomputed in prologue), V_HALF_BIT, and V_MASK_B1 all live in Bank 1.
    B1_UB, B1_UH = V_MASK_B1 + 1, V_MASK_B1 + 2
    B1_U0, B1_U15 = V_MASK_B1 + 3, V_MASK_B1 + 4

    e.raw(f"s_lshl_b32 s{S_K_TILE_COL}, s{S_TILE_IDX}, 6")
    e.raw(f"s_add_co_u32 s{S_K_TILE_COL}, s{S_K_TILE_COL}, s{S_K_START}")

    e.set_msb_bank(1)
    for m in range(4):
        v_lo = V_K_LO[m] & 255
        v_len = V_K_LEN[m] & 255
        m_lbl = f"{lbl}_m{m}"
        e.raw(f"v_sub_nc_u32 v{B1_UB & 255}, s{S_K_TILE_COL}, v{v_lo}")
        e.raw(f"v_add_nc_u32 v{B1_UH & 255}, v{B1_UB & 255}, v{V_HALF_BIT & 255}")

        for n in range(4):
            sb = V_S(m, n)
            s_bank = e._bank(sb)
            n_lbl = f"{m_lbl}n{n}"
            e.raw(f"v_add_nc_u32 v{B1_U0 & 255}, {n * 16}, v{B1_UB & 255}")
            e.raw(f"v_add_nc_u32 v{B1_U15 & 255}, {n * 16 + 15}, v{B1_UB & 255}")
            e.raw(f"v_cmp_lt_u32_e64 s{S_TMP0}, v{B1_U0 & 255}, v{v_len}")
            e.raw(f"v_cmp_lt_u32_e64 s{S_TMP1}, v{B1_U15 & 255}, v{v_len}")
            e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
            e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
            e.raw(f"s_cbranch_scc1 {n_lbl}_done")
            e.raw(f"v_cmp_lt_i32_e64 s{S_TMP0}, v{B1_U15 & 255}, 0")
            e.raw(f"v_cmp_ge_i32_e64 s{S_TMP1}, v{B1_U0 & 255}, v{v_len}")
            e.raw(f"s_or_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
            e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
            e.raw(f"s_cbranch_scc0 {n_lbl}_part")
            for j in range(0, 8, 2):
                e.v_dual_mov_imm(sb + j, sb + j + 1, f"s{S_NEG_INF}")
            e.set_msb_bank(1)
            e.raw(f"s_branch {n_lbl}_done")
            e.label_bank1(f"{n_lbl}_part")
            e.raw(f"v_add_nc_u32 v{B1_U0 & 255}, {n * 16}, v{B1_UH & 255}")
            if s_bank == 1:
                for j in range(8):
                    e.raw(f"v_cmp_lt_u32_e32 vcc_lo, v{B1_U0 & 255}, v{v_len}")
                    if j < 7:
                        e.raw(f"v_add_nc_u32 v{B1_U0 & 255}, 1, v{B1_U0 & 255}")
                    e.raw(f"v_cndmask_b32_e32 v{(sb + j) & 255}, s{S_NEG_INF}, v{(sb + j) & 255}, vcc_lo")
            else:
                # Batch 4 comparisons in Bank 1, then 4 cndmasks in Bank 0 -> only 2 bank toggles.
                for blk in (0, 4):
                    e.set_msb_bank(1)
                    for k in range(4):
                        j = blk + k
                        e.raw(f"v_cmp_lt_u32_e64 s{S_TMP0 + k}, v{B1_U0 & 255}, v{v_len}")
                        if j < 7:
                            e.raw(f"v_add_nc_u32 v{B1_U0 & 255}, 1, v{B1_U0 & 255}")
                    e.set_msb_bank(0)
                    for k in range(4):
                        j = blk + k
                        e.raw(
                            f"v_cndmask_b32_e64 v{(sb + j) & 255}, s{S_NEG_INF}, "
                            f"v{(sb + j) & 255}, s{S_TMP0 + k}"
                        )
                e.set_msb_bank(1)
            e.label_bank1(f"{n_lbl}_done")


def emit_rowmax_all4(e: AsmEmitter) -> None:
    for n in range(4):
        for m in range(4):
            sb = V_S(m, n)
            e.v_max3_num(V_T0[m], sb + 0, sb + 1, sb + 2)
        for m in range(4):
            sb = V_S(m, n)
            e.v_max3_num(V_T1[m], sb + 3, sb + 4, sb + 5)
        for m in range(4):
            sb = V_S(m, n)
            if n == 0:
                e.v_max_num(V_RM[m], sb + 6, sb + 7)
            else:
                e.v_max3_num(V_RM[m], sb + 6, sb + 7, V_RM[m])
        for m in range(4):
            e.v_max3_num(V_RM[m], V_RM[m], V_T0[m], V_T1[m])
    e.set_msb_bank(1)
    for m in range(4):
        e.raw(f"v_permlanex16_b32 v{V_T0[m] & 255}, v{V_RM[m] & 255}, s{S_PERM_LO}, s{S_PERM_HI}")
    for m in range(4):
        e.v_max_num(V_RM[m], V_RM[m], V_T0[m])


def emit_recompute_m_ready(e: AsmEmitter) -> None:
    e.set_msb_bank(1)
    for m in range(4):
        e.raw(f"v_cmp_gt_f32_e64 s{S_TMP0 + m}, v{V_M_LOG2[m] & 255}, s{S_NEG_INF}")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_and_b32 s{S_TMP2}, s{S_TMP2}, s{S_TMP3}")
    e.raw(f"s_and_b32 s{S_M_READY}, s{S_TMP0}, s{S_TMP2}")


def emit_sync_mscl_from_mlog2(e: AsmEmitter) -> None:
    # V_M_LOG2 in Bank 1, V_MSCL_LO/HI in Bank 0 -> single 0x04 (dst=0, src0=0, src1=1) covers all.
    e.set_msb(dst=0, src0=0, src1=1)
    for m in range(4):
        e.raw(f"v_xor_b32 v{V_MSCL_LO[m]}, 0x80000000, v{V_M_LOG2[m] & 255}")
        e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{V_M_LOG2[m] & 255}")
        e.raw(f"v_cndmask_b32_e64 v{V_MSCL_LO[m]}, v{V_MSCL_LO[m]}, 0, vcc_lo")
        e.v_mov_v(V_MSCL_HI[m], V_MSCL_LO[m])


def emit_o_rescale_m(e: AsmEmitter, m: int) -> None:
    for d in range(4):
        ob = V_O(m, d)
        for p in range(0, 8, 2):
            e.v_pk_mul_rsc_m(ob + p, ob + p, m)


def emit_softmax_wmma_rsum_serial(
    e: AsmEmitter, pk_list: Tuple[int, ...], init_lsum: bool, mode: str = "fma"
) -> None:
    def emit_shift(dst_p: int, src_p: int, m: int) -> None:
        if mode == "fma":
            e.v_pk_fma_scale_m(dst_p, src_p, m)
        elif mode == "exact_add":
            e.v_pk_add_m(dst_p, src_p, m)
        elif mode == "fast":
            return
        else:
            raise ValueError(mode)

    for pk in pk_list:
        for n in (2 * pk, 2 * pk + 1):
            half_off = (n & 1) * 4
            for p in (0, 2):
                for m in range(4):
                    emit_shift(V_S(m, n) + p, V_S(m, n) + p, m)
            for m in range(4):
                sb = V_S(m, n)
                e.v_exp(sb + 0, sb + 0)
                emit_shift(sb + 4, sb + 4, m)
                e.v_exp(sb + 1, sb + 1)
            for m in range(4):
                sb = V_S(m, n)
                e.v_exp(sb + 2, sb + 2)
                emit_shift(sb + 6, sb + 6, m)
                e.v_exp(sb + 3, sb + 3)
            for m in range(4):
                sb = V_S(m, n)
                pb = V_P(m, pk) + half_off
                e.v_exp(sb + 4, sb + 4)
                e.v_cvt_pk_bf16(pb + 0, sb + 0, sb + 1)
                e.v_exp(sb + 5, sb + 5)
            for m in range(4):
                sb = V_S(m, n)
                pb = V_P(m, pk) + half_off
                e.v_exp(sb + 6, sb + 6)
                e.v_cvt_pk_bf16(pb + 1, sb + 2, sb + 3)
                e.v_exp(sb + 7, sb + 7)
            for m in range(4):
                sb = V_S(m, n)
                pb = V_P(m, pk) + half_off
                e.v_cvt_pk_bf16(pb + 2, sb + 4, sb + 5)
                e.v_cvt_pk_bf16(pb + 3, sb + 6, sb + 7)
        for m in range(4):
            c_acc = None if (init_lsum and pk == pk_list[0]) else V_LSUM(m)
            e.wmma(V_LSUM(m), V_ONES, V_P(m, pk), c_acc)
    e.raw("s_wait_alu depctr_va_vdst(0)")


def emit_softmax_op(
    e: AsmEmitter,
    op: tuple,
    mode: str = "fma",
    exp_keep_src1: Optional[int] = None,
) -> None:
    kind = op[0]
    if kind == "fma":
        if mode == "fast":
            return
        _, dst_p, src_p, m = op
        if mode == "fma":
            e.v_pk_fma_scale_m(dst_p, src_p, m)
        elif mode == "exact_add":
            e.v_pk_add_m(dst_p, src_p, m)
        else:
            raise ValueError(mode)
    elif kind == "exp1":
        _, dst, src = op
        e.v_exp(dst, src, keep_src1=exp_keep_src1)
    elif kind == "exp2":
        if len(op) == 3:
            _, r0, r1 = op
            e.v_exp(r0, r0)
            e.v_exp(r1, r1)
        else:
            _, d0, d1, s0, s1 = op
            e.v_exp(d0, s0)
            e.v_exp(d1, s1)
    elif kind == "cvt":
        _, dst, s0, s1 = op
        e.v_cvt_pk_bf16(dst, s0, s1)
    else:
        raise ValueError(kind)


# ---------------------------------------------------------------------------
# Half A & Half B Schedules (v5h0: v5bp2 + ha0 + split_barrier + ds_depth=2)
# ---------------------------------------------------------------------------


def build_half_a_schedule(mode: str = "fma") -> Tuple[List[tuple], List[tuple], List[List[tuple]]]:
    wmmas: List[tuple] = []
    for bi in range(8):
        pk, d = bi >> 2, bi & 3
        for m in range(4):
            wmmas.append(("pv", bi, pk, d, m))
    for m in range(4):
        wmmas.append(("rs", m, 0))
    assert len(wmmas) == 36

    def k_info(k: int) -> Tuple[int, int, int, int, int]:
        m, n, p = k >> 3, (k >> 2) & 1, (k & 3) * 2
        sb = V_S(m, n)
        pb = V_P(m, 0) + (n & 1) * 4 + (p >> 1)
        return m, n, p, sb, pb

    def mk_fma(k: int) -> tuple:
        m, _, p, sb, _ = k_info(k)
        return ("fma", sb + p, sb + p, m)

    def mk_exp1(k: int, lane: int) -> tuple:
        _, _, p, sb, _ = k_info(k)
        r = sb + p + lane
        return ("exp1", r, r)

    def mk_cvt(k: int) -> tuple:
        _, _, p, sb, pb = k_info(k)
        return ("cvt", pb, sb + p, sb + p + 1)

    has_shift = mode != "fast"
    post: List[List[tuple]] = [[] for _ in range(36)]

    if not has_shift:
        # Wave 6C Silicon-Optimal Zero-Stall Half-A Schedule (qpre=on, mode="fast"):
        #   - ZERO 3-EXP slots (eliminates all 7 M1 stalls) and ZERO CVT-after-EXP1 slots!
        #   - w=0..11:  P1 (EXP0 -> EXP1, 0 CVT, 0 MSB toggles)
        #   - w=12..31: P2 (EXP0 -> CVT -> EXP1, 1 CVT/slot, 2 MSB toggles via keep_src1=1)
        #   - w=32..34: P5 (4 CVTs/slot, 0 EXP, 2 MSB toggles per 4 CVTs)
        #   - w=35:     VOPD L_old += L_tile
        pre_ops: List[tuple] = []
        for w in range(12):
            post[w].extend([mk_exp1(w, 0), mk_exp1(w, 1)])
        for w in range(12, 32):
            post[w].extend([mk_exp1(w, 0), mk_cvt(w - 12), mk_exp1(w, 1)])
        post[32].extend([mk_cvt(k) for k in range(20, 24)])
        post[33].extend([mk_cvt(k) for k in range(24, 28)])
        post[34].extend([mk_cvt(k) for k in range(28, 32)])
    else:
        # Wave 6C Silicon-Optimal Zero-Stall Half-A Schedule (qpre=off, mode="fma" / "exact_add"):
        #   - Eliminates all 6 N8/N9 CVT-after-EXP1 & multi-CVT+EXP stalls from w=26..31!
        #   - w=0..11:  P7 (EXP0 -> FMA -> EXP1, 0 CVT, 0 MSB toggles)
        #   - w=12..27: P4 (CVT -> EXP0 -> FMA -> EXP1, 1 CVT before EXP0, 2 MSB toggles via keep_src1=1)
        #   - w=28..31: P2 (EXP0 -> CVT -> EXP1, 1 CVT between EXPs, 2 MSB toggles via keep_src1=1)
        #   - w=32..34: P5 (4 CVTs/slot, 0 EXP, 2 MSB toggles per 4 CVTs)
        #   - w=35:     VOPD L_old += L_tile
        # Wave 6F: 4-WMMA fma->exp gap + N7 (FMA -> EXP0 -> CVT -> EXP1) on w=12..27!
        pre_ops = [mk_fma(k) for k in range(4)]
        for w in range(12):
            post[w].extend([mk_exp1(w, 0), mk_fma(w + 4), mk_exp1(w, 1)])
        for w in range(12, 28):
            post[w].extend([mk_fma(w + 4), mk_exp1(w, 0), mk_cvt(w - 12), mk_exp1(w, 1)])
        for w in range(28, 32):
            post[w].extend([mk_exp1(w, 0), mk_cvt(w - 12), mk_exp1(w, 1)])
        post[32].extend([mk_cvt(k) for k in range(20, 24)])
        post[33].extend([mk_cvt(k) for k in range(24, 28)])
        post[34].extend([mk_cvt(k) for k in range(28, 32)])

    # Static Hazard & gfx1250 Issue-Law Audit of Half A
    fma_w: Dict[int, int] = {}
    exp_w: Dict[int, int] = {}
    cvt_w: Dict[int, int] = {}
    pv_last_p0: Dict[int, int] = {}
    pv_last_vb: Dict[int, int] = {}
    for op in pre_ops:
        if op[0] == "fma":
            fma_w[op[1]] = -1
        elif op[0] == "exp1":
            exp_w[op[1]] = -1
    for w, wm in enumerate(wmmas):
        n_exp_slot = 0
        n_cvt_slot = 0
        seen_2nd_exp = False
        if wm[0] == "pv":
            _, _bi, pk, d, m = wm
            if pk == 0:
                pv_last_p0[m] = w
            pv_last_vb[d] = w
        else:
            _, m, pk = wm
            assert pk == 0 and pv_last_vb[m] < w
            for n in (0, 1):
                for p in (0, 2, 4, 6):
                    pb = V_P(m, 0) + (n & 1) * 4 + (p >> 1)
                    assert pb in cvt_w and cvt_w[pb] < w, (w, m, n, p, cvt_w.get(pb))
        for op in post[w]:
            if op[0] == "fma":
                fma_w[op[1]] = w
            elif op[0] == "exp1":
                n_exp_slot += 1
                if n_exp_slot >= 2:
                    seen_2nd_exp = True
                r = op[1]
                if has_shift:
                    rp = r & ~1
                    assert rp in fma_w and (w - fma_w[rp]) >= 1, (w, rp, fma_w.get(rp))
                exp_w[r] = w
            elif op[0] == "cvt":
                assert not seen_2nd_exp, f"CVT after 2nd EXP stalls gfx1250 in Half-A w={w}"
                n_cvt_slot += 1
                dst, s0, s1 = op[1], op[2], op[3]
                m = (dst - V_P(0, 0)) // 16
                assert pv_last_p0.get(m, 999) <= w, (w, m, pv_last_p0.get(m))
                assert s0 in exp_w and s1 in exp_w, (w, s0, s1)
                assert (w - exp_w[s0]) >= 2 and (w - exp_w[s1]) >= 2, (w, s0, exp_w[s0], exp_w[s1])
                cvt_w[dst] = w
        assert n_exp_slot <= 2, f"Half-A w={w} has {n_exp_slot} > 2 EXPs!"
        if n_exp_slot > 0:
            assert n_cvt_slot <= 1, f"Half-A w={w} mixes {n_cvt_slot} > 1 CVTs with EXPs!"
        else:
            assert n_cvt_slot <= 4, f"Half-A w={w} has {n_cvt_slot} > 4 CVTs!" 
    if has_shift:
        assert len(fma_w) == 32
    assert len(exp_w) == 64 and len(cvt_w) == 32
    return pre_ops, wmmas, post


def emit_half_a(
    e: AsmEmitter, cfg: dict, v_slot_prev: int, is_drain: bool = False, mode: str = "fma"
) -> None:
    pre_ops, wmmas, post = build_half_a_schedule(mode)
    wait_cnt = [6, 4, 2, 2, 2, 2, 2, 0]
    issue_pk1 = {2: 0, 3: 1, 4: 2, 5: 3}

    exp_ks1 = 1 if mode in ("fast", "fma") else None
    for op in pre_ops:
        emit_softmax_op(e, op, mode, exp_keep_src1=exp_ks1)

    for w, wm in enumerate(wmmas):
        if wm[0] == "pv":
            _, bi, pk, d, m = wm
            if m == 0:
                if bi == 6:
                    e.raw("s_wait_tensorcnt 0x0")
                    e.raw("s_barrier_signal -1")
                e.raw(f"s_wait_dscnt 0x{wait_cnt[bi]:02x}")
                if bi in issue_pk1:
                    if bi == 5:
                        e.set_msb(dst=0, src0=0, src1=1, src2=0)
                    id_ = issue_pk1[bi]
                    emit_v_ds_pair(e, cfg, v_slot_prev, id_, 1, id_)
            e.wmma(V_O(m, d), V_VBUF(d), V_P(m, pk), V_O(m, d))
        else:
            _, m, pk = wm
            e.wmma(V_LSUM(m), V_ONES, V_P(m, pk), None)
        for op in post[w]:
            emit_softmax_op(e, op, mode, exp_keep_src1=exp_ks1)
        if w == 35:
            e.v_dual_add_f32(
                V_L_OLD_B1[0],
                V_L_OLD_B1[0],
                V_B1_TMP[0],
                V_L_OLD_B1[1],
                V_L_OLD_B1[1],
                V_B1_TMP[1],
            )
            e.v_dual_add_f32(
                V_L_OLD_B1[2],
                V_L_OLD_B1[2],
                V_B1_TMP[2],
                V_L_OLD_B1[3],
                V_L_OLD_B1[3],
                V_B1_TMP[3],
            )


def half_b_k_info(k: int) -> Tuple[int, int, int, int, int, int]:
    if k < 16:
        n, m, p = 2, k >> 2, (k & 3) * 2
        src_b = dst_b = V_S(m, 2) + p
    elif k < 24:
        n, m, p = 3, (k - 16) >> 2, (k & 3) * 2
        src_b = dst_b = V_S(m, 3) + p
    elif k == 24:
        n, m, p = 3, 2, 0
        src_b, dst_b = V_S(2, 3) + 0, V_SCR[0]
    elif k == 25:
        n, m, p = 3, 2, 2
        src_b, dst_b = V_S(2, 3) + 2, V_SCR[2]
    elif k == 26:
        n, m, p = 3, 2, 4
        src_b, dst_b = V_S(2, 3) + 4, V_PAIR_SCR
    elif k == 27:
        n, m, p = 3, 2, 6
        src_b = dst_b = V_S(2, 3) + 6
    else:
        n, m, p = 3, 3, (k & 3) * 2
        src_b, dst_b = V_S(3, 3) + p, V_KBUF(0) + p
    pb = V_P(m, 1) + (n & 1) * 4 + (p >> 1)
    return m, n, p, src_b, dst_b, pb


def build_half_b_schedule(mode: str = "fma") -> Tuple[List[tuple], List[tuple], List[tuple], List[List[tuple]]]:
    wmmas: List[tuple] = []
    qk_bursts = [
        (0, 0, 0, 0, (0, 1, 2, 3)),
        (1, 0, 1, 1, (0, 1, 2, 3)),
        (2, 1, 0, 2, (0, 1, 2, 3)),
        (3, 1, 1, 3, (0, 1, 2, 3)),
        (4, 2, 0, 0, (0, 1, 2, 3)),
        (5, 2, 1, 1, (0, 1, 2, 3)),
        (6, 3, 0, 2, (0, 3, 1, 2)),
    ]
    for si, n, kc, kb, m_ord in qk_bursts:
        for idx, m in enumerate(m_ord):
            wmmas.append(("qk", si, n, kc, kb, m, idx == 0))
    for m in range(4):
        wmmas.append(("rs", m, 1))
    for idx, m in enumerate((0, 3, 1, 2)):
        wmmas.append(("qk", 7, 3, 1, 3, m, idx == 0))
    assert len(wmmas) == 36

    def mk_fma(k: int) -> tuple:
        m, _, _, src_r, dst_r, _ = half_b_k_info(k)
        return ("fma", dst_r, src_r, m)

    def mk_exp1(k: int, lane: int) -> tuple:
        _, _, _, src_r, dst_r, _ = half_b_k_info(k)
        if mode == "fast":
            return ("exp1", dst_r + lane, src_r + lane)
        return ("exp1", dst_r + lane, dst_r + lane)

    def mk_cvt(k: int) -> tuple:
        _, _, _, _, dst_r, pb = half_b_k_info(k)
        return ("cvt", pb, dst_r, dst_r + 1)

    if mode == "fast":
        # Wave 6A S4 Break-EXP2 Alternating Half-B Schedule (qpre=on, mode="fast"):
        #   - ZERO back-to-back v_exp_f32! All Bank-1 (0x55) -> ZERO extra s_set_vgpr_msb!
        #   - pre_b holds 8 exp1s (k=0..3) interleaved 1-by-1 after the 8 K ds_load_b128s!
        #   - pre_a holds 2 exp1s (k=4.lo before TDM, k=4.hi after TDM -> 10 exp1s before w=0!).
        #   - Custom k-order for remaining 27 pairs (54 exp1s) across w=0..26 (2 exp1s/WMMA):
        #       w=0..19 -> k=5..23, 27 (all V_S(m,2), V_S(0..1,3), and in-place V_S(2,3)+6 done by w=19!)
        #       w=20..23 -> k=28..31 (V_S(3,3) -> V_KBUF(0) shadow: w=20..23? Wait: kbuf0 last read at w=19!
        #         Put k=28..31 at w=21..24 (>= 2 WMMAs after w=19, < w=25 V_S(3,3) overwrite!),
        #         put k=24 at w=20, and put k=25,26 (shadow V_SCR/V_PAIR_SCR) at w=25,26 (< w=27 V_S(2,3) overwrite!)!)
        #     Every w=0..26 emits pure S4: EXP1(lo) -> CVT -> EXP1(hi) (27 CVTs + 5 CVTs at w=27..29)!
        #     RSUM reads V_P(m,1) at w=28+m, so k=25,26 (m=2) cvts at w=28,29 (< 30) have >= 2 WMMA exp->cvt gap!
        k_order = list(range(5, 25)) + [28, 29, 30, 31, 27, 25, 26]
        # Verify deadlines of k_order (27 pairs for w=0..26):
        #   w=0..18: k=5..23 (all n=2 finished by w=10 << 16; n=3 m=0,1 finished by w=18 << 24)
        #   w=19: k=24 (V_S(2,3) -> V_SCR[0..1], < 27)
        #   w=20..23: WAIT: w=20 is 20-19=1 WMMA after kbuf0 read! Shift k=27 to w=20 and k=28..31 to w=21..24!
        k_order = list(range(5, 25)) + [27, 28, 29, 30, 31, 25, 26]
        # Check:
        #   w=0..19: k=5..24 (20 pairs)
        #   w=20: k=27 (in-place V_S(2,3)+6, cvt at w=24 < 27!)
        #   w=21..24: k=28..31 (V_KBUF(0) shadow: 21-19=2 >= 2, 24 < 25 V_S(3,3) overwrite!)
        #   w=25, 26: k=25, 26 (V_SCR[2..3] & V_PAIR_SCR shadow: 26 < 27 V_S(2,3) overwrite!)
        assert len(k_order) == 27 and sorted(k_order) == list(range(5, 32))

        pre_b = [mk_exp1(k, ln) for k in range(4) for ln in (0, 1)]  # 8 exp1s interleaved with 8 K ds_loads!
        pre_a = [mk_exp1(4, 0), mk_exp1(4, 1)]  # 2 exp1s split around TDM!
        post: List[List[tuple]] = [[] for _ in range(36)]

        # CVT schedule (32 CVTs across w=0..29, strictly 1 per WMMA on w=0..26 to form pure S4 EXP->CVT->EXP!):
        #   w=0..3: cvt(0..3) (exp ran before TDM -> >= 2 WMMAs gap)
        #   w=4: cvt(4) (exp ran around TDM -> >= 4 WMMAs gap)
        #   w=5..24: cvt(k_order[w - 5]) -> exact 5-WMMA exp->cvt gap! (k=5..24)
        #   w=25: cvt(27) (exp at w=20 -> 5 WMMAs gap, < w=27 V_S(2,3) overwrite!)
        #   w=26: cvt(28) (exp at w=21 -> 5 WMMAs gap!)
        #   w=27: cvt(29), cvt(30) (exp at w=22,23 -> 4-5 WMMAs gap, < w=31 RSUM m=3!)
        #   w=28: cvt(31), cvt(25) (exp at w=24,25 -> 3-4 WMMAs gap; 31<31 RSUM m=3, 25<30 RSUM m=2!)
        #   w=29: cvt(26) (exp at w=26 -> 3 WMMAs gap, < w=30 RSUM m=2!)
        cvt_for_w: Dict[int, List[int]] = {
            0: [0], 1: [1], 2: [2], 3: [3], 4: [4],
            **{w: [k_order[w - 5]] for w in range(5, 25)},
            25: [27],
            26: [28],
            27: [29, 30],
            28: [31, 25],
            29: [26],
        }
        for w in range(27):
            k = k_order[w]
            cvts = cvt_for_w[w]
            assert len(cvts) == 1
            post[w].extend([mk_exp1(k, 0), mk_cvt(cvts[0]), mk_exp1(k, 1)])
        for w in (27, 28, 29):
            for ck in cvt_for_w[w]:
                post[w].append(mk_cvt(ck))

        # Static Hazard Audit of Half B (fast S4)
        exp_w: Dict[int, int] = {}
        cvt_w: Dict[int, int] = {}
        kbuf_last_read: Dict[int, int] = {}
        vs_live = {V_S(m, n) + p + ln for m in range(4) for n in (2, 3) for p in (0, 2, 4, 6) for ln in (0, 1)}
        for op in pre_b:
            d, s_ = op[1], op[2]
            exp_w[d] = -2  # precedes 8x ds_load_b128 + global KV TDM (>= 25 cyc before w=0)
            if d != s_:
                vs_live.discard(s_)
        for op in pre_a:
            d, s_ = op[1], op[2]
            exp_w[d] = -1
            if d != s_:
                vs_live.discard(s_)
        for w, wm in enumerate(wmmas):
            prev_was_exp = False
            if wm[0] == "qk":
                _, _si, n, kc, kb, m, _ = wm
                kbuf_last_read[kb] = w
                if kc == 0 and n in (2, 3):
                    for p in range(8):
                        assert (V_S(m, n) + p) not in vs_live, (w, m, n, p)
            else:
                _, m, pk = wm
                assert pk == 1
                for n in (2, 3):
                    for p in (0, 2, 4, 6):
                        pb = V_P(m, 1) + (n & 1) * 4 + (p >> 1)
                        assert pb in cvt_w and cvt_w[pb] < w, (w, m, n, p, cvt_w.get(pb))
            for op in post[w]:
                if op[0] == "exp1":
                    assert not prev_was_exp, f"Back-to-back exp1 in Half-B fast w={w}: {op}"
                    d, s_ = op[1], op[2]
                    if V_KBUF(0) <= d < V_KBUF(0) + 8:
                        assert w - kbuf_last_read[0] >= 2, (w, kbuf_last_read[0])
                    exp_w[d] = w
                    if d != s_:
                        vs_live.discard(s_)
                    prev_was_exp = True
                elif op[0] == "cvt":
                    dst, s0, s1 = op[1], op[2], op[3]
                    assert s0 in exp_w and s1 in exp_w, (w, s0, s1)
                    assert (w - exp_w[s0]) >= 2 and (w - exp_w[s1]) >= 2, (w, s0, exp_w[s0], exp_w[s1])
                    cvt_w[dst] = w
                    vs_live.discard(s0)
                    vs_live.discard(s1)
                    prev_was_exp = False
        assert not vs_live, vs_live
        assert len(exp_w) == 64 and len(cvt_w) == 32
        return pre_b, pre_a, wmmas, post

    # Wave 6A S4 Break-EXP2 Alternating Half-B Schedule (qpre=off, mode="fma" / "exact_add"):
    #   - pre_b + pre_a: interleave fma(0..7) with exp1(0..1) -> ZERO back-to-back v_exp_f32!
    #   - w=0..19: exp1(w+2.lo) -> fma(w+8) -> exp1(w+2.hi) -> cvt(...) (0 back-to-back EXP2!)
    #   - w=20..29 (0 FMA on 20..23,25..29; 4 FMAs on w=24): exp1(w+2.lo) -> cvt/fma -> exp1(w+2.hi)!
    pre_b = [mk_fma(0), mk_fma(1), mk_fma(2), mk_fma(3)]
    pre_a = [
        mk_exp1(0, 0), mk_fma(4), mk_exp1(0, 1), mk_fma(5),
        mk_exp1(1, 0), mk_fma(6), mk_exp1(1, 1), mk_fma(7),
    ]
    post = [[] for _ in range(36)]
    fma_assign: Dict[int, List[int]] = {w: [w + 8] for w in range(20)}
    fma_assign[24] = [28, 29, 30, 31]
    # Place cvt(0) at w=1, cvt(1) at w=2 (both exp ran in pre_a -> >= 2 WMMAs gap) so w=1..29
    # ALL split exp0 -> cvt -> exp1 in pure Bank-1 (0x55), with FMA (0x45) emitted FIRST (0 extra MSB!).
    cvt_assign: Dict[int, List[int]] = {
        1: [0], 2: [1], 3: [2], 4: [3],
        5: [4], 6: [5], 7: [6], 8: [7],
        9: [8], 10: [9], 11: [10], 12: [11],
        13: [12], 14: [13], 15: [14], 16: [15],
        17: [16], 18: [17], 19: [18], 20: [19],
        21: [20], 22: [21], 23: [22], 24: [23],
        25: [24], 26: [27], 27: [25], 28: [26],
        29: [28],
        30: [29, 30, 31],
    }
    for w in range(36):
        fmas = fma_assign.get(w, [])
        cvts = cvt_assign.get(w, [])
        exp_k = w + 2
        if exp_k < 32:
            if cvts:
                # Emit ALL FMAs first (0x45), then switch ONCE to 0x55 for EXP0 -> CVT -> EXP1!
                for fk in fmas:
                    post[w].append(mk_fma(fk))
                post[w].append(mk_exp1(exp_k, 0))
                post[w].append(mk_cvt(cvts[0]))
                post[w].append(mk_exp1(exp_k, 1))
                for ck in cvts[1:]:
                    post[w].append(mk_cvt(ck))
            else:
                # Only w=0 has no cvt yet -> FMA splits EXP0 and EXP1!
                assert len(fmas) >= 1
                post[w].append(mk_exp1(exp_k, 0))
                post[w].append(mk_fma(fmas[0]))
                post[w].append(mk_exp1(exp_k, 1))
                for fk in fmas[1:]:
                    post[w].append(mk_fma(fk))
        else:
            for fk in fmas:
                post[w].append(mk_fma(fk))
            for ck in cvts:
                post[w].append(mk_cvt(ck))

    # Static Hazard Audit of Half B (fma / exact_add)
    fma_w: Dict[int, int] = {}
    exp_w = {}
    cvt_w = {}
    kbuf_last_read = {}
    vs_live = {V_S(m, n) + p + ln for m in range(4) for n in (2, 3) for p in (0, 2, 4, 6) for ln in (0, 1)}
    prev_was_exp = False
    for op in pre_b + pre_a:
        if op[0] == "fma":
            fma_w[op[1]] = -2
            if op[1] != op[2]:
                vs_live.discard(op[2])
                vs_live.discard(op[2] + 1)
            prev_was_exp = False
        elif op[0] == "exp1":
            assert not prev_was_exp, f"Back-to-back exp1 in Half-B pre_a: {op}"
            rp = op[1] & ~1
            assert rp in fma_w and fma_w[rp] <= -2
            exp_w[op[1]] = -1
            prev_was_exp = True
    for w, wm in enumerate(wmmas):
        prev_was_exp = False
        if wm[0] == "qk":
            _, _si, n, kc, kb, m, _ = wm
            kbuf_last_read[kb] = w
            if kc == 0 and n in (2, 3):
                for p in range(8):
                    assert (V_S(m, n) + p) not in vs_live, (w, m, n, p)
        else:
            _, m, pk = wm
            assert pk == 1
            for n in (2, 3):
                for p in (0, 2, 4, 6):
                    pb = V_P(m, 1) + (n & 1) * 4 + (p >> 1)
                    assert pb in cvt_w and cvt_w[pb] < w, (w, m, n, p, cvt_w.get(pb))
        for op in post[w]:
            if op[0] == "fma":
                dst, src = op[1], op[2]
                if V_KBUF(0) <= dst < V_KBUF(0) + 8:
                    assert w - kbuf_last_read[0] >= 2
                fma_w[dst] = w
                if dst != src:
                    vs_live.discard(src)
                    vs_live.discard(src + 1)
                prev_was_exp = False
            elif op[0] == "exp1":
                assert not prev_was_exp, f"Back-to-back exp1 in Half-B fma w={w}: {op}"
                rp = op[1] & ~1
                assert rp in fma_w and (w - fma_w[rp]) >= 2, (w, rp, fma_w.get(rp))
                exp_w[op[1]] = w
                prev_was_exp = True
            elif op[0] == "cvt":
                dst, s0, s1 = op[1], op[2], op[3]
                assert s0 in exp_w and s1 in exp_w
                assert (w - exp_w[s0]) >= 1 and (w - exp_w[s1]) >= 1, (w, s0, exp_w[s0], exp_w[s1])
                cvt_w[dst] = w
                vs_live.discard(s0)
                vs_live.discard(s1)
                prev_was_exp = False
    assert not vs_live, vs_live
    assert len(fma_w) == 32 and len(exp_w) == 64 and len(cvt_w) == 32
    return pre_b, pre_a, wmmas, post


def emit_half_b_and_guard(
    e: AsmEmitter,
    cfg: dict,
    k_slot_nxt: int,
    v_slot_cur: int,
    go_cold_lbl: str,
    cold_done_lbl: str,
    tdm_lds_sgpr: int,
    tdm_lbl: str,
    u: int,
    mode: str = "fma",
) -> None:
    pre_b, pre_a, wmmas, post = build_half_b_schedule(mode)
    wait_cnt = [6, 4, 2, 2, 2, 2, 2, 0]
    issue_nxt = {2: (2, 0, 0), 3: (2, 1, 1), 4: (3, 0, 2), 5: (3, 1, 3)}

    if mode == "fast":
        # Interleave pre_b's 8 single exp1s (k=0..3) 1-by-1 after the 8 K ds_load_b128s (all Bank-1 0x55)!
        # 10 pre-loop exp1s (k=0..4) separated by 8 K ds_load_b128s + global KV TDM (0 back-to-back v_exp_f32!):
        #   exp(0.lo) -> ds0 -> exp(0.hi) -> ds1 -> exp(1.lo) -> ds2 -> exp(1.hi) -> ds3 ->
        #   exp(2.lo) -> ds4 -> exp(2.hi) -> ds5 -> exp(3.lo) -> ds6 -> exp(3.hi) -> ds7 ->
        #   exp(4.lo) -> TDM -> exp(4.hi) -> [w=0 QK WMMA]!
        pre10 = pre_b + pre_a
        assert len(pre10) == 10
        k_pairs = [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)]
        emit_softmax_op(e, pre10[0], mode)
        for pi, (kb, n, kc) in enumerate(k_pairs):
            slot_off = cfg["lds_k"][k_slot_nxt]
            dst = V_KBUF(kb)
            if cfg["layout"] == "lin":
                base_off = slot_off + n * 16 * cfg["k_stride_b"] + kc * 64
                half_off = 32
            else:
                base_off = slot_off + (n >> 1) * 4096 + (n & 1) * 256 + kc * 2048
                half_off = 1024
            e.ds_load_b128(dst, V_K_BASE, base_off)
            emit_softmax_op(e, pre10[2 * pi + 1], mode)
            e.ds_load_b128(dst + 4, V_K_BASE, base_off + half_off)
            emit_softmax_op(e, pre10[2 * pi + 2], mode)
        emit_wave_tdm_step_and_advance(e, tdm_lds_sgpr, cfg, tdm_lbl)
        emit_softmax_op(e, pre10[9], mode)
    else:
        emit_k_ds_pair(e, cfg, k_slot_nxt, 0, 0, 0)
        emit_k_ds_pair(e, cfg, k_slot_nxt, 1, 0, 1)
        emit_k_ds_pair(e, cfg, k_slot_nxt, 2, 1, 0)
        emit_k_ds_pair(e, cfg, k_slot_nxt, 3, 1, 1)
        emit_wave_tdm_step_and_advance(e, tdm_lds_sgpr, cfg, tdm_lbl)
        for op in pre_b:
            emit_softmax_op(e, op, mode)
        for op in pre_a:
            emit_softmax_op(e, op, mode)

    for w, wm in enumerate(wmmas):
        if wm[0] == "qk":
            _, si, n, kc, kb, m, is_first = wm
            if is_first:
                e.raw(f"s_wait_dscnt 0x{wait_cnt[si]:02x}")
                if si in issue_nxt:
                    nn, nkc, nkb = issue_nxt[si]
                    emit_k_ds_pair(e, cfg, k_slot_nxt, nkb, nn, nkc)
            e.wmma(V_S(m, n), V_KBUF(kb), V_Q(m, kc), None if kc == 0 else V_S(m, n))
        else:
            _, m, pk = wm
            e.wmma(V_LSUM(m), V_ONES, V_P(m, pk), V_LSUM(m))

        for op in post[w]:
            emit_softmax_op(e, op, mode)

        # Unified Zero-Extra-MSB 2-Slot Exact LazyMax Guard (w=32 & w=34 only, reusing Bank-0 V ds_load windows):
        # All L_tile[m] >= 0 when S_M_READY==exec_lo, so (L0+L1+L2+L3 <= threshold) strictly proves
        # every row <= threshold and rejects +Inf/NaN in one v_cmp, leaving w=30,31,33 completely Bank-1 clean!
        if w == 32:
            # Wave 6E: NEVER read V_LSUM(3) at w=32 (written by RSUM(3) at w=31 -> RAW stall!).
            # V_LSUM(0..2) are >= 2 WMMAs (>= 35c) old and 100% ready; defer V_LSUM(3) to w=34 (>= 52c old)!
            e.v_dual_mov_v(V_B1_TMP[0], V_LSUM(0), V_B1_TMP[1], V_LSUM(1) + 1)
            e.v_add_f32(V_GUARD_TMP[2], V_LSUM(0), V_LSUM(1) + 1)
            if u == 0:
                e.v_add_f32(V_GUARD_TMP[0], V_L_OLD_B1[0], V_L_OLD_B1[1])
            emit_v_ds_pair(e, cfg, v_slot_cur, 0, 0, 0)
            emit_v_ds_pair(e, cfg, v_slot_cur, 1, 0, 1)
            e.v_add_f32(V_GUARD_TMP[2], V_GUARD_TMP[2], V_LSUM(2))
            if u == 0:
                e.v_add_f32(V_GUARD_TMP[0], V_GUARD_TMP[0], V_L_OLD_B1[2])
        elif w == 34:
            e.v_dual_mov_v(V_B1_TMP[2], V_LSUM(2), V_B1_TMP[3], V_LSUM(3) + 1)
            e.v_add_f32(V_GUARD_TMP[2], V_GUARD_TMP[2], V_LSUM(3) + 1)
            if u == 0:
                e.v_add_f32(V_GUARD_TMP[0], V_GUARD_TMP[0], V_L_OLD_B1[3])
            emit_v_ds_pair(e, cfg, v_slot_cur, 2, 0, 2)
            emit_v_ds_pair(e, cfg, v_slot_cur, 3, 0, 3)
            e.v_cmp_le_f32_s(S_TMP0, V_GUARD_TMP[2], S_4096)
            if u == 0:
                e.v_cmp_le_f32_s(S_TMP1, V_GUARD_TMP[0], S_1M)

    if mode != "fast":
        e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_M_READY}")
    if u == 0:
        e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
    e.raw(f"s_cbranch_scc0 {go_cold_lbl}")
    e.label_bank1(cold_done_lbl)


def emit_drain_guard_and_l_update(e: AsmEmitter, go_cold_lbl: str, cold_done_lbl: str) -> None:
    e.set_msb_bank(0)
    e.v_cmp_le_f32_s(S_TMP0, V_L_OLD_B1[0], S_1M)
    e.v_cmp_le_f32_s(S_TMP1, V_L_OLD_B1[1], S_1M)
    e.v_cmp_le_f32_s(S_TMP2, V_L_OLD_B1[2], S_1M)
    e.v_cmp_le_f32_s(S_TMP3, V_L_OLD_B1[3], S_1M)
    e.raw("s_wait_alu depctr_va_vdst(0)")
    for m in range(4):
        e.v_mov_v(V_B1_TMP[m], V_LSUM(m))
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_and_b32 s{S_TMP2}, s{S_TMP2}, s{S_TMP3}")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP2}")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_M_READY}")
    e.v_cmp_le_f32_s(S_TMP1, V_B1_TMP[0], S_4096)
    e.v_cmp_le_f32_s(S_TMP2, V_B1_TMP[1], S_4096)
    e.v_cmp_le_f32_s(S_TMP3, V_B1_TMP[2], S_4096)
    e.v_cmp_le_f32_s(S_TMP4, V_B1_TMP[3], S_4096)
    e.raw(f"s_and_b32 s{S_TMP1}, s{S_TMP1}, s{S_TMP2}")
    e.raw(f"s_and_b32 s{S_TMP3}, s{S_TMP3}, s{S_TMP4}")
    e.raw(f"s_and_b32 s{S_TMP1}, s{S_TMP1}, s{S_TMP3}")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, exec_lo")
    e.raw(f"s_cbranch_scc0 {go_cold_lbl}")
    e.label_bank0(cold_done_lbl)
    e.v_dual_add_f32(
        V_L_OLD_B1[0], V_L_OLD_B1[0], V_B1_TMP[0],
        V_L_OLD_B1[1], V_L_OLD_B1[1], V_B1_TMP[1],
    )
    e.v_dual_add_f32(
        V_L_OLD_B1[2], V_L_OLD_B1[2], V_B1_TMP[2],
        V_L_OLD_B1[3], V_L_OLD_B1[3], V_B1_TMP[3],
    )


def emit_steady_iter(
    e: AsmEmitter,
    cfg: dict,
    u: int,
    mode: str = "fma",
    lbl_prefix: str = ".L_",
    go_cold_prefix: Optional[str] = None,
) -> None:
    s_prev = (u + 2) % 3
    s_cur = u
    s_nxt = (u + 1) % 3
    lbl = f"{lbl_prefix}u{u}"
    gc_lbl = f"{go_cold_prefix or lbl_prefix}u{u}_go_cold"
    if u == 0:
        # Split-phase hardware cluster pacing barrier (every 3 K-tiles, active iff kv_wg_mask bit0==1
        # in S_MY_G1 = s40): wave 0 signals -3 before Half A so 36 WMMAs (~450 cyc) hide cross-WG
        # barrier propagation latency, keeping all 4 cluster WGs lockstepped for 4x GL2C multicast.
        e.raw(f"s_bitcmp0_b32 s{S_MY_G1}, 0")
        e.raw(f"s_cbranch_scc1 {lbl}_cl_sig_skip")
        e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID_S}, 0")
        e.raw(f"s_cbranch_scc0 {lbl}_cl_sig_skip")
        e.raw("s_barrier_signal -3")
        e.label(f"{lbl}_cl_sig_skip")
    emit_half_a(e, cfg, s_prev, is_drain=False, mode=mode)
    e.raw("s_barrier_wait -1")
    if u == 0:
        e.raw(f"s_bitcmp0_b32 s{S_MY_G1}, 0")
        e.raw(f"s_cbranch_scc1 {lbl}_cl_wait_skip")
        e.raw("s_barrier_wait -3")
        e.label(f"{lbl}_cl_wait_skip")
    emit_half_b_and_guard(
        e,
        cfg,
        s_nxt,
        s_cur,
        gc_lbl,
        f"{lbl}_cold_done",
        S_MY_LDS[u],
        f"{lbl}_tdm",
        u,
        mode=mode,
    )
    e.raw(f"s_add_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw(f"s_cbranch_scc1 {lbl}_go_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw(f"s_cbranch_scc1 {lbl}_go_mask")
    e.label_bank1(f"{lbl}_mask_done")


def emit_drain_slot(
    e: AsmEmitter,
    cfg: dict,
    u: int,
    mode: str = "fma",
    lbl_prefix: str = ".L_",
    expose_guard_lbl: bool = False,
    jump_to_guard_lbl: Optional[str] = None,
) -> None:
    s_prev = (u + 2) % 3
    s_cur = u
    lbl = f"{lbl_prefix}dr{u}"
    e.label(lbl)
    emit_half_a(e, cfg, s_prev, is_drain=True, mode=mode)
    emit_softmax_wmma_rsum_serial(e, (1,), init_lsum=False, mode=mode)
    e.raw("s_barrier_wait -1")
    if jump_to_guard_lbl is not None:
        e.set_msb_bank(0)
        e.raw(f"s_branch {jump_to_guard_lbl}")
        return
    if expose_guard_lbl:
        e.set_msb_bank(0)
        e.label_bank0(f"{lbl}_guard")
    emit_drain_guard_and_l_update(e, f"{lbl}_go_cold", f"{lbl}_cold_done")
    e.raw(f"s_branch .L_final_pv_s{s_cur}")


def emit_final_pv_only(e: AsmEmitter, cfg: dict, v_slot: int) -> None:
    e.label(f".L_final_pv_s{v_slot}")
    e.set_msb_val(0x04)
    emit_v_ds_pair(e, cfg, v_slot, 0, 0, 0)
    emit_v_ds_pair(e, cfg, v_slot, 1, 0, 1)
    steps = [(pk, d, d) for pk in (0, 1) for d in range(4)]
    for bi, (pk, d, cur_vb) in enumerate(steps):
        e.raw("s_wait_dscnt 0x02" if bi < 7 else "s_wait_dscnt 0x00")
        if bi + 2 < 8:
            if 1 <= bi <= 5:
                e.set_msb_val(0x04)
            npk, nd, nvb = steps[bi + 2]
            emit_v_ds_pair(e, cfg, v_slot, nvb, npk, nd)
        for m in range(4):
            e.wmma(V_O(m, d), V_VBUF(cur_vb), V_P(m, pk), V_O(m, d))
        # Overlap 1/L Newton-Raphson across the 8x4=32 final PV WMMAs (>=64 cyc per step under WSM=2).
        # V_KBUF (v328..359) is dead here, so V_SCR / V_T0 / V_T1 / V_RSC_B1 are free.
        if bi == 0:
            for m in range(4):
                e.v_mov_v(V_SCR[m], V_L_OLD_B1[m])
        elif bi == 1:
            e.set_msb_bank(1)
            for m in range(4):
                e.raw(f"v_rcp_f32 v{V_T0[m] & 255}, v{V_SCR[m] & 255}")
        elif bi == 2:
            e.set_msb_bank(1)
            for m in range(4):
                vl, t0, t1 = V_SCR[m] & 255, V_T0[m] & 255, V_T1[m] & 255
                e.raw(f"v_fma_f32 v{t1}, -v{vl}, v{t0}, s{S_ONE_F32}")
        elif bi == 3:
            e.set_msb_bank(1)
            for m in range(4):
                t0, t1 = V_T0[m] & 255, V_T1[m] & 255
                e.raw(f"v_fma_f32 v{t0}, v{t0}, v{t1}, v{t0}")
        elif bi == 4:
            e.set_msb_bank(1)
            for m in range(4):
                e.raw(f"v_cmp_eq_f32_e64 s{S_TMP0 + m}, 0, v{V_SCR[m] & 255}")
        elif bi == 5:
            e.set_msb_bank(1)
            for m in range(4):
                e.raw(
                    f"v_cndmask_b32_e64 v{V_RSC_B1[m] & 255}, v{V_T0[m] & 255}, "
                    f"0, s{S_TMP0 + m}"
                )
    e.raw("s_branch .L_exit_all")


# ---------------------------------------------------------------------------
# Built-In Static Verifiers: CFG Bank-MSB, VGPR Bound, %8 Conflict Audit
# ---------------------------------------------------------------------------


def verify_cfg_msb_and_banks(lines: List[str]) -> dict:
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

    in_state: Dict[int, set] = {}
    q = deque([(0, 0)])
    in_state[0] = {0}
    msb_conflicts: List[str] = []
    max_vgpr_seen = 0
    pkfma_bank8_conflicts = 0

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
        idx, cur_msb = q.popleft()
        ln = lines[idx]
        nxt_msb = cur_msb
        if not ln.endswith(":"):
            toks = ln.split()
            op = toks[0]
            if op == "s_set_vgpr_msb":
                nxt_msb = int(toks[1], 0)
            elif op.startswith(("v_", "ds_")):
                ms0 = cur_msb & 3
                ms1 = (cur_msb >> 2) & 3
                ms2 = (cur_msb >> 4) & 3
                md = (cur_msb >> 6) & 3
                if op.startswith("v_dual_"):
                    halves = [h.strip() for h in ln.split("::")]
                    assert len(halves) == 2, f"Malformed VOPD instruction: {ln}"
                    assert ms0 == ms1 == ms2 == md, f"VOPD requires uniform bank MSB: {hex(cur_msb)} on {ln}"
                    v_dsts = []
                    for h in halves:
                        hop = h.split()[0]
                        hparts = [p.strip() for p in h[len(hop) :].strip().split(",")]
                        vr_d = extract_v_range(hparts[0])
                        assert vr_d is not None, f"VOPD missing dst VGPR: {ln}"
                        v_dsts.append(vr_d[0])
                        max_vgpr_seen = max(max_vgpr_seen, md * 256 + vr_d[1])
                        for pi in range(1, len(hparts)):
                            vr_s = extract_v_range(hparts[pi])
                            if vr_s is not None:
                                max_vgpr_seen = max(max_vgpr_seen, ms0 * 256 + vr_s[1])
                    assert (v_dsts[0] & 1) != (v_dsts[1] & 1), f"VOPD parity violation: {ln}"
                    parts = []
                else:
                    ops_str = ln[len(op) :].strip()
                    ops_clean = re.sub(r"\s+(op_sel\S*|offset:\S+)", "", ops_str)
                    parts = [p.strip() for p in ops_clean.split(",")]
                    if op.startswith(("ds_store", "ds_or")):
                        spec = ((0, ms0), (1, ms1))
                    elif op.startswith("ds_load"):
                        spec = ((0, md), (1, ms0))
                    elif op.startswith("v_cmp_"):
                        spec = ((1, ms0), (2, ms1))
                    elif op in ("v_readfirstlane_b32", "v_readlane_b32"):
                        spec = ((1, ms0),)
                    else:
                        spec = ((0, md), (1, ms0), (2, ms1), (3, ms2))
                    for pi, bank in spec:
                        if pi < len(parts):
                            vr = extract_v_range(parts[pi])
                            if vr is not None:
                                max_vgpr_seen = max(max_vgpr_seen, bank * 256 + vr[1])
                if op == "v_pk_fma_f32" and len(parts) >= 4:
                    vr0 = extract_v_range(parts[1])
                    vr2 = extract_v_range(parts[3])
                    if vr0 and vr2:
                        b0 = set(range(vr0[0] % 8, vr0[0] % 8 + (vr0[1] - vr0[0] + 1)))
                        b2 = set(range(vr2[0] % 8, vr2[0] % 8 + (vr2[1] - vr2[0] + 1)))
                        if not {x % 8 for x in b0}.isdisjoint({x % 8 for x in b2}):
                            pkfma_bank8_conflicts += 1
                elif op == "v_pk_add_f32" and len(parts) >= 3:
                    vr0 = extract_v_range(parts[1])
                    vr1 = extract_v_range(parts[2])
                    if vr0 and vr1:
                        b0 = set(range(vr0[0] % 8, vr0[0] % 8 + (vr0[1] - vr0[0] + 1)))
                        b1 = set(range(vr1[0] % 8, vr1[0] % 8 + (vr1[1] - vr1[0] + 1)))
                        if not {x % 8 for x in b0}.isdisjoint({x % 8 for x in b1}):
                            pkfma_bank8_conflicts += 1
        for s in succs[idx]:
            st = in_state.setdefault(s, set())
            if nxt_msb not in st:
                st.add(nxt_msb)
                q.append((s, nxt_msb))

    for idx, ln in enumerate(lines):
        if ln.endswith(":"):
            continue
        op = ln.split()[0]
        if op.startswith(("v_", "ds_")):
            states = in_state.get(idx, set())
            if len(states) > 1:
                msb_conflicts.append(
                    f"line {idx} ({ln}): reachable MSBs={[hex(x) for x in sorted(states)]}"
                )

    assert not msb_conflicts, f"CFG MSB conflicts ({len(msb_conflicts)}): {msb_conflicts[:10]}"
    assert pkfma_bank8_conflicts == 0, f"Found {pkfma_bank8_conflicts} %8 bank conflicts!"
    assert max_vgpr_seen < 504, f"Max physical VGPR v{max_vgpr_seen} >= 504!"
    assert lines[-2] == "s_set_vgpr_msb 0x00"
    assert lines[-1] == f"s_mov_b32 s{S_PERM_LO}, 0x7654321f"
    return dict(
        missing_labels=0,
        msb_conflicts=0,
        pkfma_bank8_conflicts=0,
        max_vgpr=max_vgpr_seen,
        reachable_lines=len(in_state),
        total_lines=len(lines),
    )


# ---------------------------------------------------------------------------
# Single-Variant Assembly Builder
# ---------------------------------------------------------------------------


def build_variant_asm(
    layout: str, split_partial: bool, wsm_mode: int = 2, q_prescaled: bool = False
) -> Tuple[List[str], dict]:
    cfg = get_lds_layout(layout)
    e = AsmEmitter()

    # ---- Prologue ----
    # CK compiles page-tile TUs with -mllvm -amdgpu-expert-scheduling-mode (WSM=2 at kernel entry).
    # The prologue below relies on hardware dependency tracking (WSM=0) until the hand-scheduled
    # hot loop enables WSM=2, so drain caller ALU queues and force WSM=0 on entry.
    e.raw("s_wait_alu depctr_va_vdst(0)")
    e.raw("s_wait_alu depctr_sa_sdst(0)")
    emit_wsm(e, 0)
    e.reset_msb(0)
    e.raw(f"s_mov_b32 s{S_BR_ADDR}, %[br_addr]")
    # Entry sentinel (kAsmEntrySentinel == v_permlanex16_b32 lo mask) for check_qr_tdm_sched_resources.cmake.
    e.raw(f"s_mov_b32 s{S_PERM_LO}, 0x76543210")
    e.set_msb(dst=1, src0=0)
    e.raw(f"v_and_b32 v{V_LANE & 255}, 31, %[tid]")
    e.raw(f"v_lshrrev_b32 v{V_WAVE_ID & 255}, 5, %[tid]")
    e.set_msb(dst=0, src0=1)
    e.raw(f"v_readfirstlane_b32 s{S_WAVE_ID_S}, v{V_WAVE_ID & 255}")
    e.raw(f"s_and_b32 s{S_SUB_WAVE}, s{S_WAVE_ID_S}, 1")
    e.raw(f"s_lshr_b32 s{S_IS_V_WAVE}, s{S_WAVE_ID_S}, 1")

    e.set_msb_bank(0)
    e.raw(f"v_mov_b32 v{V_B1_TMP[0]}, s{S_BR_ADDR}")
    br_v = 64
    for off_idx in range(17):
        e.ds_load_b128(br_v + off_idx * 4, V_B1_TMP[0], off_idx * 16)
    e.raw("s_wait_dscnt 0x0")

    e.raw(f"v_readfirstlane_b32 s{S_NUM_TILES}, v{br_v + 43}")
    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 0")
    e.raw("s_cbranch_scc1 .L_skip_q_tdm")
    e.raw(f"s_cmp_eq_u32 s{S_WAVE_ID_S}, 0")
    e.raw("s_cbranch_scc0 .L_skip_q_tdm")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G0 + i}, v{br_v + 56 + i}")
    for i in range(8):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G1 + i}, v{br_v + 60 + i}")
    e.raw(f"tensor_load_to_lds s[{S_MY_G0}:{S_MY_G0 + 3}], s[{S_MY_G1}:{S_MY_G1 + 7}]")
    e.label(".L_skip_q_tdm")

    e.set_msb_bank(0)
    e.raw(f"v_readfirstlane_b32 s{S_PT_PTR_LO}, v{br_v + 32}")
    e.raw(f"v_readfirstlane_b32 s{S_PT_PTR_HI}, v{br_v + 33}")
    e.raw(f"v_readfirstlane_b32 s{S_K_START},   v{br_v + 42}")
    e.raw(f"v_readfirstlane_b32 s{S_NUM_TILES}, v{br_v + 43}")
    e.raw(f"s_sub_co_i32 s{S_LAST_TILE}, s{S_NUM_TILES}, 1")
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
    e.raw(f"s_add_co_u32 s{S_MY_LDS[1]}, s{S_SMEM_BASE}, s{S_TMP0}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS[2]}, s{S_MY_LDS[1]}, {cfg['k_tile_b']}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS[0]}, s{S_MY_LDS[1]}, {2 * cfg['k_tile_b']}")
    e.raw("s_branch .L_init_wv_done")

    e.label_bank0(".L_init_vwave")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G0 + i}, v{br_v + 16 + i}")
    for i in range(8):
        e.raw(f"v_readfirstlane_b32 s{S_MY_G1 + i}, v{br_v + 20 + i}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_BASE_LO}, v{br_v + 36}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_BASE_HI}, v{br_v + 37}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_PSTR_LO}, v{br_v + 40}")
    e.raw(f"v_readfirstlane_b32 s{S_MY_PSTR_HI}, v{br_v + 41}")
    e.raw(f"s_mul_i32 s{S_TMP0}, s{S_SUB_WAVE}, s{S_TMP6}")
    e.raw(f"s_add_co_u32 s{S_MY_BASE_LO}, s{S_MY_BASE_LO}, s{S_TMP0}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_BASE_HI}, s{S_MY_BASE_HI}, 0")
    e.raw(f"s_mul_i32 s{S_TMP0}, s{S_SUB_WAVE}, {cfg['v_wave_b']}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS[2]}, s{S_SMEM_BASE}, {cfg['lds_v'][0]}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS[2]}, s{S_MY_LDS[2]}, s{S_TMP0}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS[0]}, s{S_MY_LDS[2]}, {cfg['v_tile_b']}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS[1]}, s{S_MY_LDS[2]}, {2 * cfg['v_tile_b']}")

    e.label_bank0(".L_init_wv_done")

    e.raw(f"s_mov_b32 s{S_PERM_HI}, 0xfedcba98")
    e.raw(f"s_mov_b32 s{S_NEG_INF}, 0xFF800000")
    e.raw(f"s_mov_b32 s{S_ONE_F32}, 0x3F800000")
    e.raw(f"s_mov_b32 s{S_4096},    0x45800000")
    e.raw(f"s_mov_b32 s{S_1M},      0x49800000")
    e.raw(f"s_mov_b32 s{S_M_READY}, 0")

    # Hoist page-ID scalar loads for tiles 0 & 1 ahead of mask/LDS address ALU (~60 VALU ops).
    # emit_prefetch_pid_if_valid only uses S_TMP0 (preserving S_TMP1..S_TMP4 for mask setup).
    e.raw(f"s_mov_b32 s{S_TDM_TILE}, 0")
    emit_prefetch_pid_if_valid(e, S_PID_CURR, S_TDM_TILE, ".L_pf_p0")
    e.raw(f"s_mov_b32 s{S_TMP0}, 1")
    emit_prefetch_pid_if_valid(e, S_PID_NEXT, S_TMP0, ".L_pf_p1")

    e.raw(f"s_lshr_b32 s{S_TMP4}, s{S_TMP4}, 16")
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_SEQLEN_K}, 1")
    e.set_msb_bank(1)
    e.raw(f"v_and_b32 v{V_SCR[0] & 255}, 15, v{V_LANE & 255}")
    e.raw(f"v_lshrrev_b32 v{V_SCR[1] & 255}, 4, v{V_LANE & 255}")
    e.raw(f"v_lshlrev_b32 v{V_HALF_BIT & 255}, 3, v{V_SCR[1] & 255}")
    e.raw(f"v_lshlrev_b32 v{V_SCR[2] & 255}, 6, v{V_WAVE_ID & 255}")
    e.raw(f"v_add_nc_u32 v{V_SCR[2] & 255}, v{V_SCR[2] & 255}, v{V_SCR[0] & 255}")
    for m in range(4):
        if m == 0:
            e.raw(f"v_lshrrev_b32 v{V_SCR[3] & 255}, s{S_TMP4}, v{V_SCR[2] & 255}")
        else:
            e.raw(f"v_add_nc_u32 v{V_SCR[3] & 255}, {m * 16}, v{V_SCR[2] & 255}")
            e.raw(f"v_lshrrev_b32 v{V_SCR[3] & 255}, s{S_TMP4}, v{V_SCR[3] & 255}")
        e.raw(f"v_add_nc_u32 v{V_SCR[3] & 255}, s{S_TMP1}, v{V_SCR[3] & 255}")
        e.raw(f"v_add_nc_u32 v{V_K_LO[m] & 255}, s{S_TMP2}, v{V_SCR[3] & 255}")
        e.raw(f"v_max_i32 v{V_K_LO[m] & 255}, 0, v{V_K_LO[m] & 255}")
        e.raw(f"v_add_nc_u32 v{V_K_LEN[m] & 255}, s{S_TMP3}, v{V_SCR[3] & 255}")
        e.raw(f"v_min_i32 v{V_K_LEN[m] & 255}, s{S_TMP0}, v{V_K_LEN[m] & 255}")

    if cfg["layout"] == "lin":
        e.set_msb_bank(1)
        e.raw(f"v_mul_lo_u32 v{V_SCR[3] & 255}, v{V_SCR[0] & 255}, {cfg['k_stride_b']}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_SCR[1] & 255}, 4, v{V_SCR[3] & 255}")
        e.raw(f"v_add_nc_u32 v{V_K_BASE & 255}, s{S_SMEM_BASE}, v{V_SCR[3] & 255}")
        e.raw(f"v_and_b32 v{V_SCR[3] & 255}, 7, v{V_LANE & 255}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_SCR[1] & 255}, 3, v{V_SCR[3] & 255}")
        e.raw(f"v_mul_lo_u32 v{V_SCR[3] & 255}, v{V_SCR[3] & 255}, {cfg['v_stride_b']}")
        e.raw(f"v_bfe_u32 v{V_T0[0] & 255}, v{V_LANE & 255}, 3, 1")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_T0[0] & 255}, 4, v{V_SCR[3] & 255}")
        e.raw(f"v_add_nc_u32 v{V_SCR[3] & 255}, s{S_SMEM_BASE}, v{V_SCR[3] & 255}")
        e.set_msb(dst=0, src1=1, src0=0)
        e.raw(f"v_add_nc_u32 v{V_V_BASE}, {cfg['lds_v'][0]}, v{V_SCR[3] & 255}")
    else:
        e.set_msb_bank(1)
        e.raw(f"v_lshlrev_b32 v{V_SCR[3] & 255}, 9, v{V_SCR[1] & 255}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_SCR[0] & 255}, 4, v{V_SCR[3] & 255}")
        e.raw(f"v_add_nc_u32 v{V_K_BASE & 255}, s{S_SMEM_BASE}, v{V_SCR[3] & 255}")
        e.raw(f"v_lshlrev_b32 v{V_SCR[3] & 255}, 10, v{V_SCR[1] & 255}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_SCR[0] & 255}, 4, v{V_SCR[3] & 255}")
        e.raw(f"v_add_nc_u32 v{V_SCR[3] & 255}, s{S_SMEM_BASE}, v{V_SCR[3] & 255}")
        e.set_msb(dst=0, src1=1, src0=0)
        e.raw(f"v_add_nc_u32 v{V_V_BASE}, {cfg['lds_v'][0]}, v{V_SCR[3] & 255}")

    e.set_msb_bank(1)
    e.raw(f"v_mul_lo_u32 v{V_SCR[3] & 255}, v{V_SCR[2] & 255}, {cfg['k_stride_b']}")
    e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_SCR[1] & 255}, 4, v{V_SCR[3] & 255}")
    e.raw(f"v_add_nc_u32 v{V_SCR[3] & 255}, s{S_SMEM_BASE}, v{V_SCR[3] & 255}")
    e.raw(f"v_add_nc_u32 v{V_SCR[0] & 255}, {cfg['lds_q']}, v{V_SCR[3] & 255}")

    # Hoist K0/V0 TDM issue ahead of the 156x v_mov_b32 VGPR zeroing so Q + K0/V0 TDM run
    # concurrently with register initialization (S_TMP1..S_TMP4 are now dead).
    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 0")
    e.raw("s_cbranch_scc1 .L_p0_skip_tdm")
    e.raw("s_wait_kmcnt 0x0")
    e.raw(f"s_cmp_eq_u32 s{S_IS_V_WAVE}, 0")
    e.raw(f"s_cselect_b32 s{S_TMP7}, s{S_MY_LDS[1]}, s{S_MY_LDS[2]}")
    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc1 .L_p0_tail")
    emit_wave_tdm_issue(e, S_TMP7, S_PID_CURR, False, cfg, ".L_p0")
    e.raw("s_branch .L_p0_issued")
    e.label_bank1(".L_p0_tail")
    emit_compute_tail_wrows(e, S_TDM_TILE)
    emit_wave_tdm_issue(e, S_TMP7, S_PID_CURR, True, cfg, ".L_p0")
    e.label_bank1(".L_p0_issued")
    e.raw(f"s_mov_b32 s{S_PID_CURR}, s{S_PID_NEXT}")
    e.raw(f"s_mov_b32 s{S_TDM_TILE}, 1")
    e.raw(f"s_mov_b32 s{S_TMP0}, 2")
    emit_prefetch_pid_if_valid(e, S_PID_NEXT, S_TMP0, ".L_pf_p2")
    e.label_bank1(".L_p0_skip_tdm")

    # Fold V_K_LEN[m] = max(0, k_hi - k_lo + 1) and per-wave S_NUM_LEFT/S_STEADY_END AFTER
    # K0/V0 TDM issue so all mask-bound setup runs inside the Q + K0/V0 TDM latency shadow.
    e.raw(f"v_readfirstlane_b32 s{S_STEADY_END}, v{V_K_LEN[0] & 255}")
    e.raw(f"v_readlane_b32 s{S_NUM_LEFT}, v{V_K_LO[3] & 255}, 15")
    for m in range(4):
        e.raw(f"v_sub_nc_u32 v{V_K_LEN[m] & 255}, v{V_K_LEN[m] & 255}, v{V_K_LO[m] & 255}")
        e.raw(f"v_add_nc_u32 v{V_K_LEN[m] & 255}, 1, v{V_K_LEN[m] & 255}")
        e.raw(f"v_max_i32 v{V_K_LEN[m] & 255}, 0, v{V_K_LEN[m] & 255}")
    e.raw(f"s_sub_co_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, s{S_K_START}")
    e.raw(f"s_add_co_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, 63")
    e.raw(f"s_ashr_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, 6")
    e.raw(f"s_max_i32 s{S_NUM_LEFT}, s{S_NUM_LEFT}, 0")
    e.raw(f"s_sub_co_i32 s{S_STEADY_END}, s{S_STEADY_END}, s{S_K_START}")
    e.raw(f"s_sub_co_i32 s{S_STEADY_END}, s{S_STEADY_END}, 63")
    e.raw(f"s_ashr_i32 s{S_STEADY_END}, s{S_STEADY_END}, 6")
    e.raw(f"s_add_co_i32 s{S_STEADY_END}, s{S_STEADY_END}, 1")
    e.raw(f"s_max_i32 s{S_STEADY_END}, s{S_STEADY_END}, 0")

    # VOPD dual-issue VGPR initialization (156 -> 78 VALU instructions, 0 extra VGPRs).
    for m in range(0, 4, 2):
        e.v_dual_mov_imm(V_M_LOG2[m], V_M_LOG2[m + 1], f"s{S_NEG_INF}")
    e.raw(f"s_mov_b32 s{S_TMP0}, 0x3F803F80")
    e.set_msb_bank(0)
    for m in range(0, 4, 2):
        e.v_dual_mov_imm(V_MSCL_LO[m], V_MSCL_LO[m + 1], "0")
        e.v_dual_mov_imm(V_MSCL_HI[m], V_MSCL_HI[m + 1], "0")
        e.v_dual_mov_imm(V_L_OLD_B1[m], V_L_OLD_B1[m + 1], "0")
        e.v_dual_mov_imm(V_B1_TMP[m], V_B1_TMP[m + 1], "0")
    for j in range(0, 8, 2):
        e.v_dual_mov_imm(V_ONES + j, V_ONES + j + 1, f"s{S_TMP0}")
    for m in range(4):
        for d in range(4):
            ob = V_O(m, d)
            for j in range(0, 8, 2):
                e.v_dual_mov_imm(ob + j, ob + j + 1, "0")

    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 0")
    e.raw("s_cbranch_scc1 .L_epilogue_zero")

    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    e.raw(f"s_cmp_eq_u32 s{S_IS_V_WAVE}, 0")
    e.raw("s_cbranch_scc0 .L_p0_skip_k1")
    emit_wave_tdm_step_and_advance(e, S_MY_LDS[2], cfg, ".L_k1_tdm")
    e.label(".L_p0_skip_k1")

    e.set_msb_bank(1)
    for m in range(4):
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

    e.set_msb_bank(1)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc1 .L_t0_go_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc1 .L_t0_go_mask")
    e.label_bank1(".L_t0_mask_done")

    emit_rowmax_all4(e)
    if not q_prescaled:
        e.set_msb_bank(1)
        for m in range(4):
            e.raw(f"v_mul_f32_e32 v{V_M_LOG2[m] & 255}, s{S_SCALE}, v{V_RM[m] & 255}")
        emit_sync_mscl_from_mlog2(e)
        emit_recompute_m_ready(e)
        emit_softmax_wmma_rsum_serial(e, (0, 1), init_lsum=True)
    else:
        # Dual-Loop Spike-Safe q_prescaled Tile-0 eligibility check (runs once per WG):
        # Fast Zero-FMA m=0 path requires all 4 rows across all 32 lanes to satisfy:
        #   V_RM[m] <= +34.0f (0x42080000 -> 64 * 2^34 = 2^40, 87-bit overflow headroom) AND
        #   (V_RM[m] >= -64.0f (0xC2800000, zero BF16/FP32 underflow) OR V_RM[m] == -Inf).
        # Otherwise initialize exact V_M_LOG2 = V_RM and start directly in v_pk_add exact loop.
        e.set_msb_bank(1)
        e.raw(f"s_mov_b32 s{S_TMP7}, exec_lo")
        e.raw(f"s_mov_b32 s{S_TMP4}, 0x42080000")  # +34.0f
        e.raw(f"s_mov_b32 s{S_TMP5}, 0xC2800000")  # -64.0f
        for m in range(4):
            vr = V_RM[m] & 255
            e.raw(f"v_cmp_le_f32_e64 s{S_TMP0}, v{vr}, s{S_TMP4}")
            e.raw(f"v_cmp_ge_f32_e64 s{S_TMP1}, v{vr}, s{S_TMP5}")
            e.raw(f"v_cmp_eq_f32_e64 s{S_TMP2}, v{vr}, s{S_NEG_INF}")
            e.raw("s_wait_alu depctr_va_sdst(0)")
            e.raw(f"s_or_b32 s{S_TMP1}, s{S_TMP1}, s{S_TMP2}")
            e.raw(f"s_and_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
            e.raw(f"s_and_b32 s{S_TMP7}, s{S_TMP7}, s{S_TMP0}")
        e.raw(f"s_cmp_eq_u32 s{S_TMP7}, exec_lo")
        e.raw("s_cbranch_scc0 .L_t0_exact_init")
        # Fast Zero-FMA m=0 Tile-0 init (relaxed overflow guards: L_tile <= 2^40, L_old <= 2^60).
        e.raw(f"s_mov_b32 s{S_4096}, 0x53800000")  # 2^40
        e.raw(f"s_mov_b32 s{S_1M},   0x5d800000")  # 2^60
        e.raw(f"s_mov_b32 s{S_M_READY}, exec_lo")
        for m in range(0, 4, 2):
            e.v_dual_mov_imm(V_M_LOG2[m], V_M_LOG2[m + 1], "0")
        emit_softmax_wmma_rsum_serial(e, (0, 1), init_lsum=True, mode="fast")
        e.raw(f"s_mov_b32 s{S_TMP7}, 0")
        e.set_msb_bank(0)
        e.raw("s_branch .L_t0_soft_done")
        e.msb = None
        # Exact v_pk_add Tile-0 init (tight LazyMax-Exact guards: L_tile <= 4096, L_old <= 2^20).
        e.label_bank1(".L_t0_exact_init")
        e.raw(f"s_mov_b32 s{S_4096}, 0x45800000")  # 4096.0f
        e.raw(f"s_mov_b32 s{S_1M},   0x49800000")  # 2^20
        for m in range(4):
            e.v_mov_v(V_M_LOG2[m], V_RM[m])
        emit_sync_mscl_from_mlog2(e)
        emit_recompute_m_ready(e)
        emit_softmax_wmma_rsum_serial(e, (0, 1), init_lsum=True, mode="exact_add")
        e.raw(f"s_mov_b32 s{S_TMP7}, 1")
        e.set_msb_bank(0)
        e.label_bank0(".L_t0_soft_done")
    e.set_msb_bank(0)
    for m in range(4):
        e.v_mov_v(V_L_OLD_B1[m], V_LSUM(m))

    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc1 .L_final_pv_s0")

    # ---- Prologue Barrier P1 & Tile 1 QK + Prime V[0] + Mask-Only[1] ----
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    emit_wave_tdm_step_and_advance(e, S_MY_LDS[0], cfg, ".L_p1_tdm")

    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 1")
    emit_qk_serial(e, cfg, V_K_BASE, cfg["lds_k"][1])

    e.set_msb_bank(0)
    emit_v_ds_pair(e, cfg, 0, 0, 0, 0)
    emit_v_ds_pair(e, cfg, 0, 1, 0, 1)
    emit_v_ds_pair(e, cfg, 0, 2, 0, 2)
    emit_v_ds_pair(e, cfg, 0, 3, 0, 3)

    e.set_msb_bank(1)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc1 .L_t1_go_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc1 .L_t1_go_mask")
    e.label_bank1(".L_t1_mask_done")
    if q_prescaled:
        e.raw(f"s_cmp_eq_u32 s{S_TMP7}, 0")
        e.raw("s_cbranch_scc0 .L_ex_main_u1")

    # ---- Period-3 Unrolled Steady Mainloop (u = 1, 2, 0) ----
    main_mode = "fast" if q_prescaled else "fma"
    e.label_bank1(".L_main_u1")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
    e.raw("s_cbranch_scc0 .L_dr1")
    emit_steady_iter(e, cfg, 1, mode=main_mode)

    e.label_bank1(".L_main_u2")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
    e.raw("s_cbranch_scc0 .L_dr2")
    emit_steady_iter(e, cfg, 2, mode=main_mode)

    e.label_bank1(".L_main_u0")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
    e.raw("s_cbranch_scc0 .L_dr0")
    emit_steady_iter(e, cfg, 0, mode=main_mode)
    e.raw("s_branch .L_main_u1")

    # ---- Drain Blocks & Final PV-Only Blocks ----
    for u in (1, 2, 0):
        emit_drain_slot(e, cfg, u, mode=main_mode, expose_guard_lbl=q_prescaled)
    for vs in (0, 1, 2):
        emit_final_pv_only(e, cfg, vs)

    if q_prescaled:
        # ---- Out-of-Line Secondary Exact Online-Softmax Loop (v_pk_add_f32) ----
        # Placed after Fast Loop + Drains + Final PV so 99.9%+ normal WGs never fetch it into I-cache.
        # Keeps identical u==0 cluster barrier -3 cadence so divergent WGs in an hc4 cluster stay lockstep.
        e.msb = None
        e.label_bank1(".L_ex_main_u1")
        e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
        e.raw("s_cbranch_scc0 .L_ex_dr1")
        emit_steady_iter(e, cfg, 1, mode="exact_add", lbl_prefix=".L_ex_", go_cold_prefix=".L_")

        e.label_bank1(".L_ex_main_u2")
        e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
        e.raw("s_cbranch_scc0 .L_ex_dr2")
        emit_steady_iter(e, cfg, 2, mode="exact_add", lbl_prefix=".L_ex_", go_cold_prefix=".L_")

        e.label_bank1(".L_ex_main_u0")
        e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LAST_TILE}")
        e.raw("s_cbranch_scc0 .L_ex_dr0")
        emit_steady_iter(e, cfg, 0, mode="exact_add", lbl_prefix=".L_ex_", go_cold_prefix=".L_")
        e.raw("s_branch .L_ex_main_u1")

        for u in (1, 2, 0):
            emit_drain_slot(
                e, cfg, u, mode="exact_add", lbl_prefix=".L_ex_", jump_to_guard_lbl=f".L_dr{u}_guard"
            )

    # ---- Out-of-Line Shared Mask-Only Helper ----
    mask_callers = [
        (".L_t0_go_mask", ".L_t0_mask_done"),
        (".L_t1_go_mask", ".L_t1_mask_done"),
        (".L_u1_go_mask", ".L_u1_mask_done"),
        (".L_u2_go_mask", ".L_u2_mask_done"),
        (".L_u0_go_mask", ".L_u0_mask_done"),
    ]
    if q_prescaled:
        mask_callers += [
            (".L_ex_u1_go_mask", ".L_ex_u1_mask_done"),
            (".L_ex_u2_go_mask", ".L_ex_u2_mask_done"),
            (".L_ex_u0_go_mask", ".L_ex_u0_mask_done"),
        ]
    for mid, (go_lbl, _) in enumerate(mask_callers):
        e.label(go_lbl)
        e.raw(f"s_mov_b32 s{S_SUB_RET}, {mid}")
        if mid < len(mask_callers) - 1:
            e.raw("s_branch .L_mask_only_helper")

    e.label(".L_mask_only_helper")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    emit_fast_wave_skip_mask_only(e, ".L_mo")
    e.set_msb_bank(1)
    for mid, (_, ret_lbl) in enumerate(mask_callers):
        if mid < len(mask_callers) - 1:
            e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, {mid}")
            e.raw(f"s_cbranch_scc1 {ret_lbl}")
        else:
            e.raw(f"s_branch {ret_lbl}")

    # ---- Out-of-Line Shared Cold Exact Single-Tile Handler ----
    ret_pfx = ".L_ex_" if q_prescaled else ".L_"
    cold_callers = [
        (".L_u1_go_cold", f"{ret_pfx}u1_cold_done", 1, 2),
        (".L_u2_go_cold", f"{ret_pfx}u2_cold_done", 2, 0),
        (".L_u0_go_cold", f"{ret_pfx}u0_cold_done", 0, 1),
        (".L_dr1_go_cold", ".L_dr1_cold_done", 1, None),
        (".L_dr2_go_cold", ".L_dr2_cold_done", 2, None),
        (".L_dr0_go_cold", ".L_dr0_cold_done", 0, None),
    ]
    for cid, (go_lbl, _, s_cur, _) in enumerate(cold_callers):
        e.label(go_lbl)
        e.raw(f"s_mov_b32 s{S_SUB_RET}, {cid}")
        e.raw(f"s_mov_b32 s{S_COLD_K_OFF}, {cfg['lds_k'][s_cur]}")
        if cid < len(cold_callers) - 1:
            e.raw("s_branch .L_cold_exact_handler")

    e.label(".L_cold_exact_handler")
    if wsm_mode > 0:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_wait_alu depctr_sa_sdst(0)")
        emit_wsm(e, 0)
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    if q_prescaled:
        # Transition thresholds to tight LazyMax-Exact values for the secondary exact loop.
        e.raw(f"s_mov_b32 s{S_4096}, 0x45800000")  # 4096.0f
        e.raw(f"s_mov_b32 s{S_1M},   0x49800000")  # 2^20
    e.set_msb_bank(1)
    e.raw(f"v_add_nc_u32 v{V_SCR[0] & 255}, s{S_COLD_K_OFF}, v{V_K_BASE & 255}")
    emit_qk_serial(e, cfg, V_SCR[0], 0)
    e.set_msb_bank(1)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc1 .L_ce_do_mask")
    e.raw(f"s_cmp_ge_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc0 .L_ce_mask_done")
    e.label_bank1(".L_ce_do_mask")
    emit_fast_wave_skip_mask_only(e, ".L_cem")
    e.label_bank1(".L_ce_mask_done")
    emit_rowmax_all4(e)
    if not q_prescaled:
        # Pigeonhole rescale threshold: steady guard fires when sum(L_old[0..3]) > 2^20,
        # so at least one row must exceed 2^18 (0x48800000 = 262144.0f) and gets shifted by
        # +18.0f (0x41900000, scaling L_old[m] & O[m,:] down by >= 2^-18) to prevent re-triggers.
        for m in range(4):
            e.set_msb_bank(0)
            e.raw(f"v_cmp_lt_f32_e32 vcc_lo, 0x48800000, v{V_L_OLD_B1[m] & 255}")
            e.set_msb_bank(1)
            e.raw(f"v_add_f32 v{V_T0[m] & 255}, 0x41900000, v{V_M_LOG2[m] & 255}")
            e.raw(f"v_cndmask_b32_e32 v{V_T0[m] & 255}, v{V_M_LOG2[m] & 255}, v{V_T0[m] & 255}, vcc_lo")
            e.raw(f"v_mul_f32_e32 v{V_T1[m] & 255}, s{S_SCALE}, v{V_RM[m] & 255}")
            e.v_max_num(V_T1[m], V_T0[m], V_T1[m])
            e.raw(f"v_sub_f32 v{V_T0[m] & 255}, v{V_M_LOG2[m] & 255}, v{V_T1[m] & 255}")
            e.v_mov_v(V_M_LOG2[m], V_T1[m])
            e.v_exp(V_RSC_B1[m], V_T0[m])
        e.raw("s_nop 7")
        e.raw("s_nop 7")
        for m in range(4):
            e.set_msb_bank(1)
            e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{V_M_LOG2[m] & 255}")
            e.raw(f"v_cndmask_b32_e64 v{V_RSC_B1[m] & 255}, v{V_RSC_B1[m] & 255}, 0, vcc_lo")
            e.set_msb(dst=0, src0=0, src1=1)
            e.raw(f"v_mul_f32_e32 v{V_L_OLD_B1[m] & 255}, v{V_L_OLD_B1[m] & 255}, v{V_RSC_B1[m] & 255}")
            emit_o_rescale_m(e, m)
        emit_sync_mscl_from_mlog2(e)
        emit_recompute_m_ready(e)
        emit_softmax_wmma_rsum_serial(e, (0, 1), init_lsum=True)
    else:
        # Spike-safe transition from Fast Loop (m=0, L_old up to 2^60) or Exact Loop:
        # - For rows with L_old == 0 (all prior tiles masked), treat m_old as -Inf and force
        #   V_RSC_B1[m] = 0 so 0 * exp2(+large) never produces NaN and m_new cleanly adopts V_RM[m].
        # - For rows with L_old > 2^18, shift m by clamp(log2(L_old), 18, 100) so even L_old ~ 2^60
        #   rescales back to ~1.0 in a single cold trigger.
        e.raw(f"s_mov_b32 s{S_TMP4}, 0x41900000")  # 18.0f
        e.raw(f"s_mov_b32 s{S_TMP5}, 0x42C80000")  # 100.0f
        for m in range(4):
            e.set_msb_bank(0)
            e.raw(f"v_cmp_eq_f32_e64 s{S_TMP0 + m}, 0, v{V_L_OLD_B1[m] & 255}")
            e.raw(f"v_cmp_lt_f32_e32 vcc_lo, 0x48800000, v{V_L_OLD_B1[m] & 255}")
            e.set_msb(dst=1, src0=0)
            e.raw(f"v_log_f32 v{V_T1[m] & 255}, v{V_L_OLD_B1[m] & 255}")
            e.set_msb_bank(1)
            e.raw(f"v_max_num_f32 v{V_T1[m] & 255}, s{S_TMP4}, v{V_T1[m] & 255}")
            e.raw(f"v_min_num_f32 v{V_T1[m] & 255}, s{S_TMP5}, v{V_T1[m] & 255}")
            e.raw(f"v_add_f32 v{V_T0[m] & 255}, v{V_T1[m] & 255}, v{V_M_LOG2[m] & 255}")
            e.raw(f"v_cndmask_b32_e32 v{V_T0[m] & 255}, v{V_M_LOG2[m] & 255}, v{V_T0[m] & 255}, vcc_lo")
            e.raw(f"v_cndmask_b32_e64 v{V_T0[m] & 255}, v{V_T0[m] & 255}, s{S_NEG_INF}, s{S_TMP0 + m}")
            e.v_max_num(V_T1[m], V_T0[m], V_RM[m])
            e.raw(f"v_sub_f32 v{V_T0[m] & 255}, v{V_M_LOG2[m] & 255}, v{V_T1[m] & 255}")
            e.v_mov_v(V_M_LOG2[m], V_T1[m])
            e.v_exp(V_RSC_B1[m], V_T0[m])
        e.raw("s_nop 7")
        e.raw("s_nop 7")
        for m in range(4):
            e.set_msb_bank(1)
            e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{V_M_LOG2[m] & 255}")
            e.raw(f"s_or_b32 vcc_lo, vcc_lo, s{S_TMP0 + m}")
            e.raw(f"v_cndmask_b32_e64 v{V_RSC_B1[m] & 255}, v{V_RSC_B1[m] & 255}, 0, vcc_lo")
            e.set_msb(dst=0, src0=0, src1=1)
            e.raw(f"v_mul_f32_e32 v{V_L_OLD_B1[m] & 255}, v{V_L_OLD_B1[m] & 255}, v{V_RSC_B1[m] & 255}")
            emit_o_rescale_m(e, m)
        emit_sync_mscl_from_mlog2(e)
        emit_recompute_m_ready(e)
        emit_softmax_wmma_rsum_serial(e, (0, 1), init_lsum=True, mode="exact_add")
    e.set_msb_bank(0)
    for m in range(4):
        e.v_mov_v(V_B1_TMP[m], V_LSUM(m))
    e.raw(f"s_cmp_lt_u32 s{S_SUB_RET}, 3")
    e.raw("s_cbranch_scc0 .L_ce_ret_drain")
    for cid, (_, ret_lbl, s_cur, s_nxt) in enumerate(cold_callers[:3]):
        e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, {cid}")
        e.raw(f"s_cbranch_scc0 .L_ce_not_{cid}")
        assert s_nxt is not None
        emit_qk_serial(e, cfg, V_K_BASE, cfg["lds_k"][s_nxt])
        e.set_msb_bank(0)
        emit_v_ds_pair(e, cfg, s_cur, 0, 0, 0)
        emit_v_ds_pair(e, cfg, s_cur, 1, 0, 1)
        emit_v_ds_pair(e, cfg, s_cur, 2, 0, 2)
        emit_v_ds_pair(e, cfg, s_cur, 3, 0, 3)
        e.set_msb_bank(1)
        if wsm_mode > 0:
            e.raw("s_wait_alu depctr_va_vdst(0)")
            e.raw("s_wait_alu depctr_sa_sdst(0)")
            emit_wsm(e, wsm_mode)
        e.raw(f"s_branch {ret_lbl}")
        e.label(f".L_ce_not_{cid}")
    e.label(".L_ce_ret_drain")
    e.set_msb_bank(0)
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

    # ---- Epilogue (stages O into smem[0..] & m/l into smem[LDS_Bridge + BR_ML_OUT], drains dscnt) ----
    # Caller then runs CK's canonical PLAT-216123 6-lane LDS Write-Q flush at kBridgeFlushScratch + wave*4,
    # block_sync_lds<0>(), Wave-0 tensor_store_from_lds, optional LSE store, and reserve_512_vgprs_cold.
    e.label(".L_exit_all")
    if wsm_mode > 0:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_wait_alu depctr_sa_sdst(0)")
        emit_wsm(e, 0)
    e.raw("s_branch .L_epilogue")

    e.label(".L_epilogue_zero")
    for m in range(0, 4, 2):
        e.v_dual_mov_imm(V_RSC_B1[m], V_RSC_B1[m + 1], "0")

    e.label(".L_epilogue")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    # Split epilogue barrier: signal arrival as soon as all LDS reads & TDM writes have drained,
    # then overlap O rescale, BF16 pack, and LDS store address calc before waiting.
    e.raw("s_barrier_signal -1")

    if split_partial and not q_prescaled:
        e.set_msb_bank(1)
        e.raw(f"v_rcp_f32 v{V_T0[0] & 255}, s{S_SCALE}")
        e.raw(f"v_fma_f32 v{V_T1[0] & 255}, -s{S_SCALE}, v{V_T0[0] & 255}, s{S_ONE_F32}")
        e.raw(f"v_fma_f32 v{V_T0[0] & 255}, v{V_T0[0] & 255}, v{V_T1[0] & 255}, v{V_T0[0] & 255}")
        for m in range(4):
            e.raw(f"v_mul_f32_e32 v{V_M_LOG2[m] & 255}, v{V_M_LOG2[m] & 255}, v{V_T0[0] & 255}")

    for m in range(4):
        emit_o_rescale_m(e, m)

    if not split_partial:
        e.set_msb_bank(0)
        for m in range(4):
            for d in range(4):
                ob = V_O(m, d)
                pb = V_O_BF16(m, d)
                for j in range(4):
                    e.v_cvt_pk_bf16(pb + j, ob + 2 * j, ob + 2 * j + 1)

    e.set_msb_bank(1)
    e.raw(f"v_and_b32 v{V_SCR[0] & 255}, 15, v{V_LANE & 255}")
    e.raw(f"v_lshrrev_b32 v{V_SCR[1] & 255}, 4, v{V_LANE & 255}")
    e.raw(f"v_lshlrev_b32 v{V_SCR[2] & 255}, 6, v{V_WAVE_ID & 255}")
    e.raw(f"v_add_nc_u32 v{V_SCR[2] & 255}, v{V_SCR[2] & 255}, v{V_SCR[0] & 255}")

    if split_partial:
        e.raw(f"v_lshlrev_b32 v{V_SCR[3] & 255}, 8, v{V_SCR[2] & 255}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_SCR[1] & 255}, 5, v{V_SCR[3] & 255}")
        e.set_msb(dst=0, src1=1, src0=0)
        e.raw(f"v_add_nc_u32 v{V_B1_TMP[3]}, s{S_SMEM_BASE}, v{V_SCR[3] & 255}")
        e.raw("s_barrier_wait -1")
        e.set_msb_bank(0)
        for m in range(4):
            row_off = m * 16 * 256
            for d in range(4):
                ob = V_O(m, d)
                e.ds_store_b128(V_B1_TMP[3], ob + 0, row_off + d * 64)
                e.ds_store_b128(V_B1_TMP[3], ob + 4, row_off + d * 64 + 16)
    else:
        e.raw(f"v_lshlrev_b32 v{V_SCR[3] & 255}, 7, v{V_SCR[2] & 255}")
        e.raw(f"v_lshl_add_u32 v{V_SCR[3] & 255}, v{V_SCR[1] & 255}, 4, v{V_SCR[3] & 255}")
        e.set_msb(dst=0, src1=1, src0=0)
        e.raw(f"v_add_nc_u32 v{V_B1_TMP[3]}, s{S_SMEM_BASE}, v{V_SCR[3] & 255}")
        e.raw("s_barrier_wait -1")
        e.set_msb_bank(0)
        for m in range(4):
            row_off = m * 16 * 128
            for d in range(4):
                e.ds_store_b128(V_B1_TMP[3], V_O_BF16(m, d), row_off + d * 32)

    if split_partial:
        e.set_msb_bank(1)
        e.raw(f"v_lshlrev_b32 v{V_SCR[3] & 255}, 2, v{V_SCR[2] & 255}")
        e.set_msb(dst=0, src1=1, src0=0)
        e.raw(f"v_add_nc_u32 v{V_B1_TMP[3]}, s{S_BR_ADDR}, v{V_SCR[3] & 255}")
        for m in range(4):
            e.ds_store_b32(V_B1_TMP[3], V_M_LOG2[m], BR_ML_OUT + m * 64)
            e.ds_store_b32(V_B1_TMP[3], V_L_OLD_B1[m], BR_ML_OUT + 1024 + m * 64)

    e.raw("s_wait_dscnt 0x0")
    e.reset_msb(0)
    # Unique exit sentinel surviving into llvm-objdump disassembly for check_qr_tdm_sched_resources.cmake.
    e.raw(f"s_mov_b32 s{S_PERM_LO}, 0x7654321f")

    vinfo = verify_cfg_msb_and_banks(e.lines)
    eff_override = (
        BP_M256N64_QPRE_WSM2_MIN_RULES_OVERRIDE
        if q_prescaled
        else BP_M256N64_OCC2_WSM2_MIN_RULES_OVERRIDE
    )
    wsm2_mins = audit_wsm2_hazards(
        "\n".join(e.lines),
        quiet=True,
        kernel_tag=f"BP D64 M256N64 occ2 ({layout}, sp={split_partial}, qpre={q_prescaled})",
        min_rules_override=eff_override,
    )
    vinfo["wsm2_mins"] = wsm2_mins
    return e.lines, vinfo


# gfx1250 WAVE_SCHED_MODE=2 effective floor overrides for M256xN64 occ=2 (guarded_max / q_prescaled).
# Backed by gfx1250 silicon microbenchmarks under `-mllvm -amdgpu-expert-scheduling-mode`
# (positive control RAW:WMMA->VALU at 0c fails 100%: 6400/6400 1w, 23.8M mw) and ROCm 10.3
# LLVM WSM=2 codegen oracle:
# - RAW:VALU->WMMA >= 1c (steady Half-A CVT -> row-sum WMMA & drain): silicon 0 errors at 1c on
#   MatA/MatB/MatC (1w & 512x256 mw); LLVM WSM=2 emits no s_wait_alu (optional s_delay_alu hint).
# - WAR:WMMA->VALU >= 8c: silicon fails at 0c (24.1M) and 1c (22.0M), 0 errors from >= 2c
#   (2c..16c); 8c gives 4x margin under the concurrent-issue max(wmma_cycles, other_cycles) model.
# - WAR:WMMA->DS >= 8c: silicon 0 errors at 0c and 8c; 8c = 1 full WMMA issue slot.
# - WAR:TRANS->WMMA >= 4c (q_prescaled only): silicon 0 errors at 1c and 4c (`v_exp_f32` reads
#   source at issue while `v_wmma` writes destination >=24c later); guarded_max keeps default >= 8c.
BP_M256N64_OCC2_WSM2_MIN_RULES_OVERRIDE: Dict[str, int] = {
    "RAW:VALU->WMMA": 1,
    "RAW:WMMA->WMMA": 24,
    "WAR:VALU->DS": 1,
    "WAR:WMMA->DS": 8,
    "WAR:WMMA->VALU": 8,
    "WAW:WMMA->DS": 16,
}

BP_M256N64_QPRE_WSM2_MIN_RULES_OVERRIDE: Dict[str, int] = {
    **BP_M256N64_OCC2_WSM2_MIN_RULES_OVERRIDE,
    "WAR:TRANS->WMMA": 4,
}


# ---------------------------------------------------------------------------
# Unified C++ Header Renderer
# ---------------------------------------------------------------------------


def render_header() -> Tuple[str, Dict[str, dict]]:
    cfg_shf = get_lds_layout("shf")
    cfg_lin = get_lds_layout("lin")
    assert cfg_shf["lds_bridge"] == cfg_lin["lds_bridge"]
    assert cfg_shf["lds_q"] == cfg_lin["lds_q"]
    assert cfg_shf["lds_total"] == cfg_lin["lds_total"]

    def suff(line: str) -> str:
        return re.sub(r"(\.L_[A-Za-z0-9_]+)", r"\1%=", line)

    clob_s = ", ".join(f'"s{i}"' for i in range(36, 92))
    clob_v = ", ".join(f'"v{i}"' for i in range(4, 256))

    lines: List[str] = [
        "// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier: MIT",
        "//",
        "// AUTO-GENERATED by gen_bp_d64_m256n64_occ2_asm.py (v5h0, wsm=2) -- DO NOT HAND-EDIT",
        "//",
        "// WAVE_SCHED_MODE=2 hazard contract (full-CFG fixpoint audit at generation time; VOPD-aware,",
        "// fail-closed on unknown opcodes, age = max(wmma_cycles, other_cycles), gfx1250 silicon +",
        "// ROCm 10.3 LLVM WSM=2 oracle backed overrides):",
        *format_wsm2_hazard_contract({**WSM2_MIN_RULES, **BP_M256N64_OCC2_WSM2_MIN_RULES_OVERRIDE}).splitlines(),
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
        "namespace bp_d64_m256n64_occ2_asm {",
        "",
        f"inline constexpr std::uint32_t kLdsBridge          = {cfg_shf['lds_bridge']}u;",
        f"inline constexpr std::uint32_t kLdsQ               = {cfg_shf['lds_q']}u;",
        f"inline constexpr std::uint32_t kLdsTotalBytes      = {cfg_shf['lds_total']}u;",
        f"inline constexpr std::uint32_t kBridgeFlushScratch = {BR_FLUSH_SCRATCH}u;",
        f"inline constexpr std::uint32_t kBridgeMlOut        = {BR_ML_OUT}u;",
        "",
        "template <bool kIsShf>",
        "struct LdsConfig;",
        "",
        "template <>",
        "struct LdsConfig<true>",
        "{",
        f"    static constexpr std::uint32_t kLdsK0 = {cfg_shf['lds_k'][0]}u;",
        f"    static constexpr std::uint32_t kLdsK1 = {cfg_shf['lds_k'][1]}u;",
        f"    static constexpr std::uint32_t kLdsK2 = {cfg_shf['lds_k'][2]}u;",
        f"    static constexpr std::uint32_t kLdsV0 = {cfg_shf['lds_v'][0]}u;",
        f"    static constexpr std::uint32_t kLdsV1 = {cfg_shf['lds_v'][1]}u;",
        f"    static constexpr std::uint32_t kLdsV2 = {cfg_shf['lds_v'][2]}u;",
        "};",
        "",
        "template <>",
        "struct LdsConfig<false>",
        "{",
        f"    static constexpr std::uint32_t kLdsK0 = {cfg_lin['lds_k'][0]}u;",
        f"    static constexpr std::uint32_t kLdsK1 = {cfg_lin['lds_k'][1]}u;",
        f"    static constexpr std::uint32_t kLdsK2 = {cfg_lin['lds_k'][2]}u;",
        f"    static constexpr std::uint32_t kLdsV0 = {cfg_lin['lds_v'][0]}u;",
        f"    static constexpr std::uint32_t kLdsV1 = {cfg_lin['lds_v'][1]}u;",
        f"    static constexpr std::uint32_t kLdsV2 = {cfg_lin['lds_v'][2]}u;",
        "};",
        "",
        "CK_TILE_DEVICE void write_tdm_2d(std::uint32_t* dst,",
        "                                 std::uint32_t lds_addr,",
        "                                 std::uint64_t global_addr,",
        "                                 std::uint32_t tensor_dim0,",
        "                                 std::uint32_t tensor_dim1,",
        "                                 std::uint16_t tile_dim0,",
        "                                 std::uint16_t tile_dim1,",
        "                                 std::uint64_t row_stride_elems,",
        "                                 std::uint16_t wg_mask,",
        "                                 std::uint32_t data_size_code,",
        "                                 std::uint32_t pad_enable,",
        "                                 std::uint32_t pad_interval,",
        "                                 std::uint32_t pad_amount)",
        "{",
        "    ::ck_tile::detail::write_qr_tdm_2d(dst,",
        "                                       lds_addr,",
        "                                       global_addr,",
        "                                       tensor_dim0,",
        "                                       tensor_dim1,",
        "                                       tile_dim0,",
        "                                       tile_dim1,",
        "                                       row_stride_elems,",
        "                                       wg_mask,",
        "                                       pad_enable != 0u,",
        "                                       pad_interval,",
        "                                       pad_amount,",
        "                                       data_size_code);",
        "}",
        "",
        "CK_TILE_DEVICE void fire_tdm_store(const std::uint32_t* tdm)",
        "{",
        "    ::ck_tile::detail::fire_qr_tdm_2d_store_from_desc(tdm);",
        "}",
        "",
        "using ::ck_tile::detail::gfx1250_asm::reserve_512_vgprs_cold;",
        "",
        "CK_TILE_DEVICE void write_lse_epilogue(const std::uint8_t* smem, std::uint32_t tid)",
        "{",
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)",
        "    std::uint32_t ep_off = kLdsBridge;",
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
        "    const float* l_arr = m_arr + 256u;",
        "    float scale_s_ep;",
        "    __builtin_memcpy(&scale_s_ep, &br_ep[83], 4);",
        "    for(std::uint32_t r = tid; r < 256u; r += 128u)",
        "    {",
        "        const std::uint32_t q_tok_ep = r >> ps_ep;",
        "        if(q_tok_ep < valid_q_ep)",
        "        {",
        "            const std::uint32_t g_idx_ep = r & ((1u << ps_ep) - 1u);",
        "            const float m_val            = m_arr[r];",
        "            const float l_val            = l_arr[r];",
        "            const float lse =",
        "                (l_val > 0.0f) ? (m_val * scale_s_ep + logf(l_val)) : -__builtin_inff();",
            "            reinterpret_cast<float __attribute__((address_space(1)))*>(lse_addr_ep)[static_cast<std::uint64_t>(g_idx_ep) * nh_str_lse + q_tok_ep] =",
        "                lse;",
        "        }",
        "    }",
        "#else",
        "    (void)smem;",
        "    (void)tid;",
        "#endif",
        "}",
        "",
        "template <bool kIsShf, bool kSplitPartial>",
        "CK_TILE_DEVICE void run_d64_m256n64_occ2_mainloop(std::uint32_t bridge_addr, std::uint32_t tid);",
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
                f"CK_TILE_DEVICE void run_d64_m256n64_occ2_mainloop<{shf_str}, {sp_str}>(",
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
                '        : [br_addr] "s"(bridge_addr), [tid] "v"(tid)',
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
        "} // namespace bp_d64_m256n64_occ2_asm",
        "} // namespace detail",
        "} // namespace ck_tile",
        "// clang-format on",
        "",
    ]
    return "\n".join(lines), stats


def render_qpre_header() -> Tuple[str, Dict[str, dict]]:
    def suff(line: str) -> str:
        s_ln = line.strip()
        if s_ln.startswith(".L_") and s_ln.endswith(":"):
            return s_ln[:-1] + "_%=:"
        return re.sub(r"(\.L_[A-Za-z0-9_]+)\b", r"\1_%=", s_ln)

    clob_s = ", ".join(f'"s{i}"' for i in range(36, 92))
    clob_v = ", ".join(f'"v{i}"' for i in range(4, 256))

    lines: List[str] = [
        "// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier: MIT",
        "//",
        "// AUTO-GENERATED by gen_bp_d64_m256n64_occ2_asm.py (v5h0 Dual-Loop Spike-Safe q_prescaled, wsm=2) -- DO NOT HAND-EDIT",
        "//",
        "// WAVE_SCHED_MODE=2 hazard contract (full-CFG fixpoint audit at generation time; VOPD-aware,",
        "// fail-closed on unknown opcodes, age = max(wmma_cycles, other_cycles), gfx1250 silicon +",
        "// ROCm 10.3 LLVM WSM=2 oracle backed overrides):",
        *format_wsm2_hazard_contract({**WSM2_MIN_RULES, **BP_M256N64_QPRE_WSM2_MIN_RULES_OVERRIDE}).splitlines(),
        "// clang-format off",
        "",
        "#pragma once",
        "",
        '#include "ck_tile/ops/fmha/detail/block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_asm.hpp"',
        "",
        "namespace ck_tile {",
        "namespace detail {",
        "namespace bp_d64_m256n64_occ2_asm {",
        "",
        "template <bool kIsShf, bool kSplitPartial>",
        "CK_TILE_DEVICE void run_d64_m256n64_occ2_qpre_mainloop(std::uint32_t bridge_addr, std::uint32_t tid);",
        "",
    ]

    stats: Dict[str, dict] = {}
    for is_shf, layout in ((True, "shf"), (False, "lin")):
        for split_partial in (False, True):
            asm_lines, vinfo = build_variant_asm(layout, split_partial, wsm_mode=2, q_prescaled=True)
            tag = f"{layout}_{'sp' if split_partial else 'unsplit'}_qpre"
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
                f"CK_TILE_DEVICE void run_d64_m256n64_occ2_qpre_mainloop<{shf_str}, {sp_str}>(",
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
                '        : [br_addr] "s"(bridge_addr), [tid] "v"(tid)',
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
        "} // namespace bp_d64_m256n64_occ2_asm",
        "} // namespace detail",
        "} // namespace ck_tile",
        "// clang-format on",
        "",
    ]
    return "\n".join(lines), stats


def main() -> int:
    here = Path(__file__).resolve().parent
    default_out = here / "block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_asm.hpp"
    default_qpre_out = here / "block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_qpre_asm.hpp"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--qpre-output", type=Path, default=default_qpre_out)
    ap.add_argument("--check", action="store_true", help="Verify committed headers match exactly.")
    args = ap.parse_args()

    rendered, stats = render_header()
    rendered_qpre, stats_qpre = render_qpre_header()
    if args.check:
        for out_p, exp_txt, st in (
            (args.output, rendered, stats),
            (args.qpre_output, rendered_qpre, stats_qpre),
        ):
            if not out_p.exists():
                print(f"[FAIL] Missing generated header: {out_p}", file=sys.stderr)
                return 1
            if out_p.read_text() != exp_txt:
                print(
                    f"[FAIL] {out_p} is out of date; re-run {Path(__file__).name}",
                    file=sys.stderr,
                )
                return 1
            print(f"[PASS] {out_p.name} matches generator byte-for-byte ({st})")
        return 0

    for out_p, txt, st_map in (
        (args.output, rendered, stats),
        (args.qpre_output, rendered_qpre, stats_qpre),
    ):
        out_p.write_text(txt)
        for tag, st in st_map.items():
            print(
                f"[GEN] {tag:18s}: tot={st['tot_ins']} loop={st['loop_ins']} "
                f"WMMA={st['loop_wmma']} EXP={st['loop_exp']} max_vgpr=v{st['max_vgpr']} "
                f"msb_conflicts={st['msb_conflicts']} bank8={st['pkfma_bank8_conflicts']}"
            )
        print(f"[GEN] Wrote {out_p} ({len(txt)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
