#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
Deterministic Python inline-ASM generator for gfx1250 qr_tdm_sched FMHA Forward:
  M=128, N=256, D=128, BF16, 4 waves/WG (occ=1, 1024 VGPRs, 282 KiB LDS),
  Exact Online Softmax (1x per N=256), hc4 TDM Multicast (workgroup_mask=0xF).

Architecture summary:
  1. Co-Located 4-Quadrant VGPR Banks (`b = m*2 + h`, `0..3`) + Single `P[128]`:
     - Every non-WMMA op (`ds_load`, `v_pk_fma_scale`, `v_exp`, `v_pk_add`,
       `v_cvt_pk_bf16`, `v_max3_num`, `v_pk_mul`) operates strictly inside ONE
       Bank `b` (`s_set_vgpr_msb = b * 0x55`: `0x00 / 0x55 / 0xAA / 0xFF`).
     - 2-stage intra-wave software pipeline (`10/6` Softmax split):
         * `10/6` Softmax split (`10` n-tiles in PV, `6` n-tiles in QK).
         * `W0..W7`: `2` `ds_load` + `exp` + light VALU (`cvt`/`max3`), interleaved
           in `wmma -> ds0 -> va0 -> exp0 -> ds1 -> ...` order.
         * `W8..W15`: `0` `ds_load` + heavy `v_pk_*` (`fma`/`add`/`mul`) + `exp`.
     - Bank usage: B0=236, B1=244, B2=220, B3=244 (total 944/1024, v0..15 free).
  2. Non-Steady Edge Bloat Elimination:
     - `S_STEADY_LIM = min(S_STEADY_END - 1, S_NUM_TILES - 2)` + 1-step exit drain
       (zero unmasked tiles fall into `.L_masked_loop`).
     - Uniform-tile-skip fast paths in `.L_shared_mask_rowmax` (15/16 n-tiles on
       Causal skip per-element `v_cmp/v_cndmask` completely).
     - Scalar `S_K_TILE_LO/HI` tracking (no vector column increment in steady loop).
  3. Wave-0 64 KiB I-cache prefetch (`s_prefetch_inst`) keeping total `.text < 64 KiB`.
"""

import argparse
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Physical LDS layout (bytes) -- unchanged from CK-Tile padded ring
# ---------------------------------------------------------------------------
K_STRIDE_ELEMS = 136
K_STRIDE_BYTES = K_STRIDE_ELEMS * 2           # 272 B
K_HALF_BYTES   = 128 * K_STRIDE_BYTES         # 34,816 B

V_STRIDE_ELEMS = 144
V_STRIDE_BYTES = V_STRIDE_ELEMS * 2           # 288 B
V_HALF_BYTES   = 128 * V_STRIDE_BYTES         # 36,864 B

LDS_K = [0, K_HALF_BYTES, 2 * K_HALF_BYTES, 3 * K_HALF_BYTES]  # 0, 34816, 69632, 104448
LDS_V_BASE = 4 * K_HALF_BYTES                                  # 139,264
LDS_V = [LDS_V_BASE + i * V_HALF_BYTES for i in range(4)]      # 139264, 176128, 212992, 249856
LDS_BRIDGE = LDS_V_BASE + 4 * V_HALF_BYTES                     # 286,720
LDS_TOTAL  = LDS_BRIDGE + 2048                                 # 288,768 <= 327,680 (320 KiB)

# Bridge scalar parameter offsets (bytes from LDS_BRIDGE)
BR_K_G0           = 0
BR_K_G1           = 16
BR_V_G0           = 64
BR_V_G1           = 80
BR_K_STEP_LO      = 128
BR_K_STEP_HI      = 132
BR_V_STEP_LO      = 136
BR_V_STEP_HI      = 140
BR_K_START        = 144
BR_NUM_TILES      = 148
BR_NUM_LEFT_MASK  = 152
BR_NUM_STEADY     = 156
BR_SEQLEN_K       = 160
BR_Q_ORIGIN       = 164
BR_LEFT_MASK_OFF  = 168
BR_RIGHT_MASK_OFF = 172
BR_SCALE_LOG2E    = 176
BR_SMEM_BASE      = 180
BR_CSYNC_MASK     = 184
BR_SEQLEN_Q       = 188
BR_Q_G0           = 192
BR_Q_G1           = 208
BR_ML_OUT         = 256

# ---------------------------------------------------------------------------
# Co-Located 4-Quadrant VGPR Allocation v3.5 (Banks 0..3, physical 0..1023)
# Zero-Collision gfx1250 `%8` Parity Law:
#   - PV WMMA(dst=O, src0=VBUF, src1=P, src2=O): (0, 4, 0) on ALL 128 WMMAs!
#   - QK WMMA(dst=S, src0=KBUF, src1=Q, src2=S): (0, 0, 4) on ALL 128 WMMAs!
#   Quadrant b = m * 2 + h:
#     Bank 0 (0..255):    m=0, h=0 (v0..v15 reserved for C++!)
#     Bank 1 (256..511):  m=0, h=1
#     Bank 2 (512..767):  m=1, h=0 (cold mask regs in local 0..15)
#     Bank 3 (768..1023): m=1, h=1
# ---------------------------------------------------------------------------

def _bank_base(b: int) -> int:
    assert 0 <= b <= 3
    return b * 256

def V_V_ADDR_B(b: int, idx: int) -> int:
    """V0..V3 LDS byte address inside Bank b (local 16..19 in B0/B2, 4..7 in B1/B3)."""
    assert 0 <= b <= 3 and 0 <= idx < 4
    return _bank_base(b) + (16 if (b & 1) == 0 else 4) + idx

def V_K_ADDR_B(b: int, idx: int) -> int:
    """K0..K3 LDS byte address inside Bank b (local 20..23 in B0/B2, 0..3 in B1/B3)."""
    assert 0 <= b <= 3 and 0 <= idx < 4
    return _bank_base(b) + (20 if (b & 1) == 0 else 0) + idx

def V_MSCL_B(b: int) -> int:
    """2-aligned [-m_new*scale_log2e, same] in Bank b."""
    return _bank_base(b) + (24 if (b & 1) == 0 else 8)

def V_RSC_B(b: int) -> int:
    """2-aligned [rescale, rescale] in Bank b."""
    return _bank_base(b) + (26 if (b & 1) == 0 else 10)

def V_LSUM_A(b: int) -> int:
    """2-aligned partial RowSum accumulator A in Bank b."""
    return _bank_base(b) + (28 if (b & 1) == 0 else 12)

def V_LSUM_B(b: int) -> int:
    """2-aligned partial RowSum accumulator B in Bank b."""
    return _bank_base(b) + (30 if (b & 1) == 0 else 14)

def V_RM_B(b: int) -> int:
    return _bank_base(b) + (32 if (b & 1) == 0 else 16)

def V_RTMP(b: int, i: int) -> int:
    """5 per-bank RowMax scratch VGPRs (i=0..4) for zero-RAW/WAW interleaved pn0/pn1."""
    assert 0 <= i < 5
    if i < 3:
        return _bank_base(b) + (33 if (b & 1) == 0 else 17) + i
    if b == 0:
        return _bank_base(0) + 134 + (i - 3)      # 134, 135 (132=V_M0, 133=V_L0)
    if b == 2:
        return _bank_base(2) + 132 + (i - 3)      # 512+132, 512+133
    return _bank_base(b) + 116 + (i - 3)          # B1/B3: 116, 117

def V_S(m: int, n: int) -> int:
    """S[m][n] (8 VGPRs, %8 == 4 in ALL 4 banks!) in Bank b = m*2 + (n//8)."""
    assert 0 <= m <= 1 and 0 <= n < 16
    h = n // 8
    b = m * 2 + h
    off = 36 if h == 0 else 20
    r = _bank_base(b) + off + (n % 8) * 8
    assert (r % 8) == 4
    return r

def V_P(m: int, pk: int) -> int:
    """Single P[m][pk] (8 VGPRs, %8 == 4 in ALL 4 banks!) in Bank b = m*2 + (pk//4)."""
    assert 0 <= m <= 1 and 0 <= pk < 8
    h = pk // 4
    b = m * 2 + h
    off = 100 if h == 0 else 84
    r = _bank_base(b) + off + (pk % 4) * 8
    assert (r % 8) == 4
    return r

def V_O(m: int, d: int) -> int:
    """O_acc[m][d] (8 VGPRs, %8 == 0 in ALL 4 banks!) in Bank b = m*2 + (d//4)."""
    assert 0 <= m <= 1 and 0 <= d < 8
    h = d // 4
    b = m * 2 + h
    off = 136 if h == 0 else 120
    r = _bank_base(b) + off + (d % 4) * 8
    assert (r % 8) == 0
    return r

def V_VBUF(buf: int, d: int) -> int:
    """V_buf[buf][d] (8 VGPRs, %8 == 0 in ALL 4 banks!) in Bank b = buf*2 + (d//4)."""
    assert 0 <= buf <= 1 and 0 <= d < 8
    h = d // 4
    b = buf * 2 + h
    off = 168 if h == 0 else 152
    r = _bank_base(b) + off + (d % 4) * 8
    assert (r % 8) == 0
    return r

def V_KBUF(buf: int, sub: int, kc: int) -> int:
    """K_buf[buf][sub][kc] (8 VGPRs, %8 == 0 in ALL 4 banks!) split by kc//2."""
    assert 0 <= buf <= 1 and 0 <= sub <= 1 and 0 <= kc < 4
    kh = kc // 2
    b = buf * 2 + kh
    off = 216 if kh == 0 else 184
    idx = (kc & 1) * 2 + sub
    r = _bank_base(b) + off + idx * 8  # B0/B2: 216..247 (kc=0..1); B1/B3: 184..215 (kc=2..3)
    assert (r % 8) == 0
    return r

def V_Q(m: int, kc: int) -> int:
    """Q_reg[m][kc] (8 VGPRs, %8 == 0 in ALL 4 banks!) split: kc=0,1 in B(m*2), kc=2,3 in B(m*2+1)."""
    assert 0 <= m <= 1 and 0 <= kc < 4
    b = m * 2 + (kc // 2)
    if kc < 2:
        r = _bank_base(b) + 200 + kc * 8          # B0/B2: 200..215
    else:
        r = _bank_base(b) + 216 + (kc - 2) * 8    # B1/B3: 216..231
    assert (r % 8) == 0
    return r

# Bank 0 global state (M0/L0 in 132..133 alignment slot; TMP0..5/LANE/WID in 248..255; v0..v15 untouched for C++)
V_M0       = 132
V_L0       = 133
V_TMP0     = 248
V_TMP1     = 249
V_TMP2     = 250
V_TMP3     = 251
V_TMP4     = 252
V_TMP5     = 253
V_LANE     = 254
V_WAVE_ID  = 255

# Bank 2 state & cold mask bounds (local 0..15, physical 512..527)
V_Q_ROW0   = 512 + 0
V_Q_ROW1   = 512 + 1
V_K_LO0    = 512 + 2
V_K_LO1    = 512 + 3
V_K_HI0    = 512 + 4
V_K_HI1    = 512 + 5
V_HALF_BIT = 512 + 6  # (lane >> 4) * 8 (0 or 8) for fast masked k_col computation
V_M1       = 512 + 7  # co-located m=1 running max in Bank 2
V_L1       = 512 + 8  # co-located m=1 running rowsum in Bank 2
V_B2_TMP0  = 512 + 9
V_B2_TMP1  = 512 + 10
V_B2_TMP2  = 512 + 11

# Sanity check no register overlaps across all 4 banks
def _verify_vgpr_layout() -> None:
    used: dict[int, str] = {}
    def claim(base: int, count: int, name: str) -> None:
        b0 = base >> 8
        for r in range(base, base + count):
            assert (r >> 8) == b0, f"{name} crosses bank boundary at {r}"
            assert not (0 <= r < 16), f"{name} touches reserved C++ reg v{r}"
            assert r not in used, f"VGPR v{r} conflict: {used[r]} vs {name}"
            used[r] = name
    for b in range(4):
        for i in range(4): claim(V_K_ADDR_B(b, i), 1, f"K_ADDR_B{b}[{i}]")
        for i in range(4): claim(V_V_ADDR_B(b, i), 1, f"V_ADDR_B{b}[{i}]")
        claim(V_MSCL_B(b), 2, f"MSCL_B{b}")
        claim(V_RSC_B(b), 2, f"RSC_B{b}")
        claim(V_LSUM_A(b), 2, f"LSUM_A_B{b}")
        claim(V_LSUM_B(b), 2, f"LSUM_B_B{b}")
        claim(V_RM_B(b), 1, f"RM_B{b}")
        for i in range(5): claim(V_RTMP(b, i), 1, f"RTMP_B{b}[{i}]")
    for m in range(2):
        for n in range(16): claim(V_S(m, n), 8, f"S[{m}][{n}]")
        for pk in range(8): claim(V_P(m, pk), 8, f"P[{m}][{pk}]")
        for d in range(8):  claim(V_O(m, d), 8, f"O[{m}][{d}]")
        for kc in range(4): claim(V_Q(m, kc), 8, f"Q[{m}][{kc}]")
    for buf in range(2):
        for d in range(8): claim(V_VBUF(buf, d), 8, f"VBUF[{buf}][{d}]")
        for sub in range(2):
            for kc in range(4): claim(V_KBUF(buf, sub, kc), 8, f"KBUF[{buf}][{sub}][{kc}]")
    for r, nm in [
        (V_M0, "M0"), (V_M1, "M1"), (V_L0, "L0"), (V_L1, "L1"),
        (V_TMP0, "T0"), (V_TMP1, "T1"), (V_TMP2, "T2"), (V_TMP3, "T3"),
        (V_LANE, "LANE"), (V_WAVE_ID, "WID"), (V_HALF_BIT, "HBIT"),
        (V_TMP4, "T4"), (V_TMP5, "T5"),
        (V_Q_ROW0, "QR0"), (V_Q_ROW1, "QR1"),
        (V_K_LO0, "KLO0"), (V_K_LO1, "KLO1"), (V_K_HI0, "KHI0"), (V_K_HI1, "KHI1"),
        (V_B2_TMP0, "B2_TMP0"), (V_B2_TMP1, "B2_TMP1"), (V_B2_TMP2, "B2_TMP2"),
    ]:
        claim(r, 1, nm)

_verify_vgpr_layout()

# ---------------------------------------------------------------------------
# Physical SGPR allocation (s36..s97 -- avoids AMDGPU reserved SP/FP s32..s35!)
# ---------------------------------------------------------------------------
S_K_G0       = 36   # s[36:39] (4-aligned)
S_K_G1       = 40   # s[40:47] (8-aligned!)
S_V_G1       = 48   # s[48:55] (8-aligned!)
S_V_G0       = 56   # s[56:59] (4-aligned)
S_K_STEP_LO  = 60
S_K_STEP_HI  = 61
S_V_STEP_LO  = 62
S_V_STEP_HI  = 63
S_K_REM      = 64
S_V_REM      = 65
S_TILE_IDX   = 66
S_NUM_TILES  = 67
S_NUM_LEFT   = 68
S_STEADY_END = 69
S_IS_WAVE0   = 70
S_SMEM_BASE  = 71
S_SCALE      = 72   # even pair s[72:73] for v_pk_fma_f32!
S_SCALE_HI   = 73
S_PERM_LO    = 74   # 0x76543210
S_PERM_HI    = 75   # 0xfedcba98
S_MASK_M0    = 76
S_MASK_M1    = 77
S_STEADY_T0  = 76   # alias during steady loop: tile idx at steady entry (for REM restore)
S_NOT_WAVE0  = 77   # alias during steady loop: 0 for Wave 0, 1 for Waves 1..3
S_TMP0       = 78
S_TMP1       = 79
S_TMP2       = 80
S_TMP3       = 81
S_BR_ADDR    = 82
S_MASK_RET   = 83
S_MY_STEP2_LO = 84  # per-wave 2*step_lo (256 rows) in steady loop (also prologue tmp)
S_MY_STEP2_HI = 85  # per-wave 2*step_hi in steady loop
S_MY_LDS_U0   = 86  # per-wave absolute LDS addr (SMEM_BASE + slot) for steady u0
S_MY_LDS_U1   = 87  # per-wave absolute LDS addr (SMEM_BASE + slot) for steady u1
# Aliases outside steady loop (100% dead inside steady loop!)
S_SUB_STAGE   = 84  # dynamic 0/1 stage passed to shared cold subroutines
S_SUB_RET     = 85  # return target id for shared cold subroutines
S_NEG_INF    = 88   # 0xFF800000
S_ONE_F32    = 89   # 0x3F800000
S_SEQLEN_K   = 90
S_NEG_SCALE  = 91   # -scale_log2e
S_LOOP_END   = 92
S_PHASE_TAG  = 93
S_CSYNC_MASK = 94
S_STEADY_LIM = 95   # min(S_STEADY_END - 1, S_NUM_TILES - 2)
S_K_TILE_LO  = 96   # scalar k_col base for h=0 (k_tile + (wave&1 ? 128 : 0))
S_K_TILE_HI  = 97   # scalar k_col base for h=1 (k_tile + (wave&1 ? 0 : 128))

ALL_CLOBBERED_SGPRS = list(range(36, 98))


class AsmEmitter:
    """Emits gfx1250 assembly lines with automatic physical->8-bit VGPR bank tracking."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.msb: list[int] | None = None

    def raw(self, line: str) -> None:
        self.lines.append(line)

    def comment(self, text: str) -> None:
        self.lines.append(f"// {text}")

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")
        self.msb = None

    def reset_msb(self, val: int = 0) -> None:
        self.raw(f"s_set_vgpr_msb 0x{val:02X}")
        self.msb = [(val >> 6) & 3, (val >> 4) & 3, (val >> 2) & 3, val & 3]

    def set_msb_quad(self, b: int) -> None:
        """Set all 4 operand banks to `b` (`b * 0x55`: 0x00, 0x55, 0xAA, 0xFF)."""
        self.set_msb(dst=b, src2=b, src1=b, src0=b)

    def set_msb(
        self,
        dst: int | None = None,
        src2: int | None = None,
        src1: int | None = None,
        src0: int | None = None,
    ) -> None:
        req = [dst, src2, src1, src0]
        if self.msb is None:
            cur = [0 if x is None else x for x in req]
            val = (cur[0] << 6) | (cur[1] << 4) | (cur[2] << 2) | cur[3]
            self.raw(f"s_set_vgpr_msb 0x{val:02X}")
            self.msb = cur
            return
        need = False
        prev_val = (self.msb[0] << 6) | (self.msb[1] << 4) | (self.msb[2] << 2) | self.msb[3]
        nxt = list(self.msb)
        for i, x in enumerate(req):
            if x is not None and nxt[i] != x:
                nxt[i] = x
                need = True
        if need:
            val = (nxt[0] << 6) | (nxt[1] << 4) | (nxt[2] << 2) | nxt[3]
            imm16 = (prev_val << 8) | val
            self.raw(f"s_set_vgpr_msb 0x{imm16:x}")
            self.msb = nxt

    @staticmethod
    def _bank(v: int) -> int:
        assert 0 <= v < 1024, f"VGPR out of range: {v}"
        return v >> 8

    @staticmethod
    def _vr(v: int) -> str:
        return f"v{v & 255}"

    @staticmethod
    def _vrange(v: int, count: int) -> str:
        assert (v >> 8) == ((v + count - 1) >> 8), f"VGPR range crosses bank: v[{v}:{v+count-1}]"
        lo = v & 255
        return f"v[{lo}:{lo + count - 1}]"

    def wmma(self, dst: int, a: int, b: int, c: int | None) -> None:
        # Enforce gfx1250 zero-collision %8 parity law on every accumulating WMMA!
        if c is not None:
            assert ((b >> 2) & 1) != ((dst >> 2) & 1), (
                f"WMMA %8 parity collision: dst=v{dst}, src0=v{a}, src1=v{b}, src2=v{c}"
            )
        b_dst = self._bank(dst)
        b_a   = self._bank(a)
        b_b   = self._bank(b)
        b_c   = b_dst if c is None else self._bank(c)
        self.set_msb(dst=b_dst, src2=b_c, src1=b_b, src0=b_a)
        c_str = "0" if c is None else self._vrange(c, 8)
        self.raw(f"v_wmma_f32_16x16x32_bf16 {self._vrange(dst, 8)}, {self._vrange(a, 8)}, {self._vrange(b, 8)}, {c_str}")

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

    def ds_store_b32(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(src1=self._bank(data), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b32 {self._vr(addr)}, {self._vr(data)}{off}")

    def ds_store_b128(self, addr: int, data: int, offset: int = 0) -> None:
        assert 0 <= offset <= 65535
        self.set_msb(src1=self._bank(data), src0=self._bank(addr))
        off = f" offset:{offset}" if offset else ""
        self.raw(f"ds_store_b128 {self._vr(addr)}, {self._vrange(data, 4)}{off}")

    def v_mov_imm(self, dst: int, imm: str) -> None:
        self.set_msb(dst=self._bank(dst))
        self.raw(f"v_mov_b32 {self._vr(dst)}, {imm}")

    def v_mov_v(self, dst: int, src: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(src))
        self.raw(f"v_mov_b32 {self._vr(dst)}, {self._vr(src)}")

    def v_max3_num(self, dst: int, s0: int, s1: int, s2: int) -> None:
        self.set_msb(dst=self._bank(dst), src2=self._bank(s2), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(f"v_max3_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}, {self._vr(s2)}")

    def v_max_num(self, dst: int, s0: int, s1: int) -> None:
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(f"v_max_num_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")

    def v_exp(self, dst: int, src: int) -> None:
        self.set_msb(dst=self._bank(dst), src0=self._bank(src))
        self.raw(f"v_exp_f32 {self._vr(dst)}, {self._vr(src)}")

    def v_pk_fma_scale(self, dst: int, s0: int, s2: int) -> None:
        assert (dst & 1) == 0 and (s0 & 1) == 0 and (s2 & 1) == 0
        self.set_msb(dst=self._bank(dst), src2=self._bank(s2), src0=self._bank(s0))
        self.raw(
            f"v_pk_fma_f32 {self._vrange(dst, 2)}, {self._vrange(s0, 2)}, "
            f"s[{S_SCALE}:{S_SCALE + 1}], {self._vrange(s2, 2)} op_sel_hi:[1,0,1]"
        )

    def v_pk_mul(self, dst: int, s0: int, s1: int) -> None:
        assert (dst & 1) == 0 and (s0 & 1) == 0 and (s1 & 1) == 0
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(f"v_pk_mul_f32 {self._vrange(dst, 2)}, {self._vrange(s0, 2)}, {self._vrange(s1, 2)}")

    def v_pk_add(self, dst: int, s0: int, s1: int) -> None:
        assert (dst & 1) == 0 and (s0 & 1) == 0 and (s1 & 1) == 0
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(f"v_pk_add_f32 {self._vrange(dst, 2)}, {self._vrange(s0, 2)}, {self._vrange(s1, 2)}")

    def v_cvt_pk_bf16(self, dst: int, s0: int, s1: int) -> None:
        self.set_msb(dst=self._bank(dst), src1=self._bank(s1), src0=self._bank(s0))
        self.raw(f"v_cvt_pk_bf16_f32 {self._vr(dst)}, {self._vr(s0)}, {self._vr(s1)}")


# ---------------------------------------------------------------------------
# Shared TDM / Barrier / State helpers
# ---------------------------------------------------------------------------

def emit_tdm_issue_pair(e: AsmEmitter, is_k: bool, slot_lo: int, slot_hi: int, lbl_prefix: str) -> None:
    """Cold Wave-0 TDM issue, with ALL 4 waves keeping descriptors/rem in exact lockstep!"""
    g0 = S_K_G0 if is_k else S_V_G0
    g1 = S_K_G1 if is_k else S_V_G1
    step_lo = S_K_STEP_LO if is_k else S_V_STEP_LO
    step_hi = S_K_STEP_HI if is_k else S_V_STEP_HI
    rem = S_K_REM if is_k else S_V_REM
    lds_arr = LDS_K if is_k else LDS_V

    for idx, slot in enumerate((slot_lo, slot_hi)):
        e.raw(f"s_cmp_le_i32 s{rem}, 0")
        e.raw(f"s_cbranch_scc1 {lbl_prefix}_done")
        e.raw(f"s_add_co_u32 s{g0 + 1}, s{S_SMEM_BASE}, {lds_arr[slot]}")
        e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
        e.raw(f"s_cbranch_scc1 {lbl_prefix}_s{idx}_skip")
        e.raw(f"tensor_load_to_lds s[{g0}:{g0+3}], s[{g1}:{g1+7}]")
        e.label(f"{lbl_prefix}_s{idx}_skip")
        e.raw(f"s_add_co_u32 s{g0 + 2}, s{g0 + 2}, s{step_lo}")
        e.raw(f"s_add_co_ci_u32 s{g0 + 3}, s{g0 + 3}, s{step_hi}")
        e.raw(f"s_sub_co_u32 s{g1 + 2}, s{g1 + 2}, 0x00800000")
        e.raw(f"s_sub_co_ci_u32 s{g1 + 3}, s{g1 + 3}, 0")
        e.raw(f"s_sub_co_i32 s{rem}, s{rem}, 128")
    e.label(f"{lbl_prefix}_done")


def emit_tdm_issue_pair_dyn(e: AsmEmitter, is_k: bool, stage_sgpr: int, lbl_prefix: str) -> None:
    """Dynamic-stage (0/1 in stage_sgpr) Wave-0 TDM issue, 100% lockstep across all 4 waves."""
    assert stage_sgpr != S_TMP0
    g0 = S_K_G0 if is_k else S_V_G0
    g1 = S_K_G1 if is_k else S_V_G1
    step_lo = S_K_STEP_LO if is_k else S_V_STEP_LO
    step_hi = S_K_STEP_HI if is_k else S_V_STEP_HI
    rem = S_K_REM if is_k else S_V_REM
    lds_arr = LDS_K if is_k else LDS_V

    for idx in (0, 1):
        e.raw(f"s_cmp_le_i32 s{rem}, 0")
        e.raw(f"s_cbranch_scc1 {lbl_prefix}_done")
        e.raw(f"s_mov_b32 s{S_TMP0}, {lds_arr[idx]}")
        e.raw(f"s_cmp_eq_u32 s{stage_sgpr}, 0")
        e.raw(f"s_cselect_b32 s{S_TMP0}, s{S_TMP0}, {lds_arr[2 + idx]}")
        e.raw(f"s_add_co_u32 s{g0 + 1}, s{S_SMEM_BASE}, s{S_TMP0}")
        e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
        e.raw(f"s_cbranch_scc1 {lbl_prefix}_s{idx}_skip")
        e.raw(f"tensor_load_to_lds s[{g0}:{g0+3}], s[{g1}:{g1+7}]")
        e.label(f"{lbl_prefix}_s{idx}_skip")
        e.raw(f"s_add_co_u32 s{g0 + 2}, s{g0 + 2}, s{step_lo}")
        e.raw(f"s_add_co_ci_u32 s{g0 + 3}, s{g0 + 3}, s{step_hi}")
        e.raw(f"s_sub_co_u32 s{g1 + 2}, s{g1 + 2}, 0x00800000")
        e.raw(f"s_sub_co_ci_u32 s{g1 + 3}, s{g1 + 3}, 0")
        e.raw(f"s_sub_co_i32 s{rem}, s{rem}, 128")
    e.label(f"{lbl_prefix}_done")


def emit_setup_4wave_steady_tdm(e: AsmEmitter, lbl: str) -> None:
    """
    Initialize per-wave branchless steady TDM state ONCE right before entering steady loop (WSM=0):
      Wave 0 -> K_h0 (LDS_K[0] in u0, LDS_K[2] in u1), descriptor in s[36:47], step = 2*K_STEP
      Wave 1 -> K_h1 (LDS_K[1] in u0, LDS_K[3] in u1), descriptor = K + 1*K_STEP, step = 2*K_STEP
      Wave 2 -> V_h0 (LDS_V[2] in u0, LDS_V[0] in u1), descriptor = V,            step = 2*V_STEP
      Wave 3 -> V_h1 (LDS_V[3] in u0, LDS_V[1] in u1), descriptor = V + 1*V_STEP, step = 2*V_STEP
    """
    e.comment(f"=== Setup 4-Wave Symmetric Steady TDM ({lbl}) ===")
    e.raw(f"s_mov_b32 s{S_STEADY_T0}, s{S_TILE_IDX}")
    e.raw(f"s_xor_b32 s{S_NOT_WAVE0}, s{S_IS_WAVE0}, 1")
    e.set_msb_quad(0)
    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_WAVE_ID & 255}")

    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_w0")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 1")
    e.raw(f"s_cbranch_scc1 {lbl}_w1")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 2")
    e.raw(f"s_cbranch_scc1 {lbl}_w2")

    # Wave 3: V_h1
    for i in range(4):
        e.raw(f"s_mov_b32 s{S_K_G0 + i}, s{S_V_G0 + i}")
    for i in range(8):
        e.raw(f"s_mov_b32 s{S_K_G1 + i}, s{S_V_G1 + i}")
    e.raw(f"s_add_co_u32 s{S_K_G0 + 2}, s{S_K_G0 + 2}, s{S_V_STEP_LO}")
    e.raw(f"s_add_co_ci_u32 s{S_K_G0 + 3}, s{S_K_G0 + 3}, s{S_V_STEP_HI}")
    e.raw(f"s_sub_co_u32 s{S_K_G1 + 2}, s{S_K_G1 + 2}, 0x00800000")
    e.raw(f"s_sub_co_ci_u32 s{S_K_G1 + 3}, s{S_K_G1 + 3}, 0")
    e.raw(f"s_add_co_u32 s{S_MY_STEP2_LO}, s{S_V_STEP_LO}, s{S_V_STEP_LO}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_STEP2_HI}, s{S_V_STEP_HI}, s{S_V_STEP_HI}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U0}, s{S_SMEM_BASE}, {LDS_V[3]}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U1}, s{S_SMEM_BASE}, {LDS_V[1]}")
    e.raw(f"s_branch {lbl}_done")

    # Wave 2: V_h0
    e.label(f"{lbl}_w2")
    for i in range(4):
        e.raw(f"s_mov_b32 s{S_K_G0 + i}, s{S_V_G0 + i}")
    for i in range(8):
        e.raw(f"s_mov_b32 s{S_K_G1 + i}, s{S_V_G1 + i}")
    e.raw(f"s_add_co_u32 s{S_MY_STEP2_LO}, s{S_V_STEP_LO}, s{S_V_STEP_LO}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_STEP2_HI}, s{S_V_STEP_HI}, s{S_V_STEP_HI}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U0}, s{S_SMEM_BASE}, {LDS_V[2]}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U1}, s{S_SMEM_BASE}, {LDS_V[0]}")
    e.raw(f"s_branch {lbl}_done")

    # Wave 1: K_h1
    e.label(f"{lbl}_w1")
    e.raw(f"s_add_co_u32 s{S_K_G0 + 2}, s{S_K_G0 + 2}, s{S_K_STEP_LO}")
    e.raw(f"s_add_co_ci_u32 s{S_K_G0 + 3}, s{S_K_G0 + 3}, s{S_K_STEP_HI}")
    e.raw(f"s_sub_co_u32 s{S_K_G1 + 2}, s{S_K_G1 + 2}, 0x00800000")
    e.raw(f"s_sub_co_ci_u32 s{S_K_G1 + 3}, s{S_K_G1 + 3}, 0")
    e.raw(f"s_add_co_u32 s{S_MY_STEP2_LO}, s{S_K_STEP_LO}, s{S_K_STEP_LO}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_STEP2_HI}, s{S_K_STEP_HI}, s{S_K_STEP_HI}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U0}, s{S_SMEM_BASE}, {LDS_K[1]}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U1}, s{S_SMEM_BASE}, {LDS_K[3]}")
    e.raw(f"s_branch {lbl}_done")

    # Wave 0: K_h0
    e.label(f"{lbl}_w0")
    e.raw(f"s_add_co_u32 s{S_MY_STEP2_LO}, s{S_K_STEP_LO}, s{S_K_STEP_LO}")
    e.raw(f"s_add_co_ci_u32 s{S_MY_STEP2_HI}, s{S_K_STEP_HI}, s{S_K_STEP_HI}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U0}, s{S_SMEM_BASE}, {LDS_K[0]}")
    e.raw(f"s_add_co_u32 s{S_MY_LDS_U1}, s{S_SMEM_BASE}, {LDS_K[2]}")
    e.label(f"{lbl}_done")


def emit_restore_4wave_steady_tdm(e: AsmEmitter, lbl: str) -> None:
    """
    Restore uniform S_K_G0/G1, S_V_G0/G1, S_K_REM, S_V_REM across all 4 waves upon steady exit
    (WSM=0, executed ONCE per WG). Also waits s_wait_tensorcnt 0x0 on ALL 4 waves!
    """
    e.comment(f"=== Restore 4-Wave TDM Descriptors to Uniform Cold State ({lbl}) ===")
    e.set_msb_quad(0)
    tmp_v = V_KBUF(0, 0, 0)  # 32 dead VGPRs in Bank 0 after QK finishes
    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_WAVE_ID & 255}")
    e.raw(f"v_mov_b32 v{V_TMP0 & 255}, s{S_BR_ADDR}")

    # Wave 0 writes K descriptor -> BR+1024; Wave 2 writes V descriptor -> BR+1088
    for wid, br_off, tag in [(0, 1024, "w0k"), (2, 1088, "w2v")]:
        e.raw(f"s_cmp_eq_u32 s{S_TMP0}, {wid}")
        e.raw(f"s_cbranch_scc0 {lbl}_{tag}_skip")
        for i in range(12):
            e.raw(f"v_mov_b32 v{(tmp_v + i) & 255}, s{S_K_G0 + i}")
        e.ds_store_b128(V_TMP0, tmp_v + 0, br_off + 0)
        e.ds_store_b128(V_TMP0, tmp_v + 4, br_off + 16)
        e.ds_store_b128(V_TMP0, tmp_v + 8, br_off + 32)
        e.label(f"{lbl}_{tag}_skip")

    e.raw("s_wait_tensorcnt 0x0")
    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    e.set_msb_quad(0)
    e.ds_load_b128(tmp_v + 0,  V_TMP0, 1024)
    e.ds_load_b128(tmp_v + 4,  V_TMP0, 1040)
    e.ds_load_b128(tmp_v + 8,  V_TMP0, 1056)
    e.ds_load_b128(tmp_v + 12, V_TMP0, 1088)
    e.ds_load_b128(tmp_v + 16, V_TMP0, 1104)
    e.ds_load_b128(tmp_v + 20, V_TMP0, 1120)
    e.raw("s_wait_dscnt 0x0")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{(tmp_v + i) & 255}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{(tmp_v + 12 + i) & 255}")
    for i in range(8):
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{(tmp_v + 4 + i) & 255}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{(tmp_v + 16 + i) & 255}")
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_TILE_IDX}, s{S_STEADY_T0}")
    e.raw(f"s_lshl_b32 s{S_TMP0}, s{S_TMP0}, 8")
    e.raw(f"s_sub_co_i32 s{S_K_REM}, s{S_K_REM}, s{S_TMP0}")
    e.raw(f"s_sub_co_i32 s{S_V_REM}, s{S_V_REM}, s{S_TMP0}")


def emit_wave0_wait_tensorcnt(e: AsmEmitter, cnt: int, lbl: str) -> None:
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_nowait")
    e.raw(f"s_wait_tensorcnt 0x{cnt:x}")
    e.label(f"{lbl}_nowait")

def emit_wave0_wait_tensorcnt_4_safe(e: AsmEmitter, rem_sgpr: int, lbl: str) -> None:
    """Wait tensorcnt 0x4 on full steady tiles (2 TDMs issued in latest refill), or 0x0 on partial/tail."""
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_nowait")
    e.raw(f"s_cmp_gt_i32 s{rem_sgpr}, -128")
    e.raw(f"s_cbranch_scc0 {lbl}_wait0")
    e.raw("s_wait_tensorcnt 0x4")
    e.raw(f"s_branch {lbl}_nowait")
    e.label(f"{lbl}_wait0")
    e.raw("s_wait_tensorcnt 0x0")
    e.label(f"{lbl}_nowait")

def emit_cluster_sync_signal(e: AsmEmitter, lbl: str) -> None:
    """Ultra-lean 3-SALU split cluster sync signal (only emitted in even-tile u0; S_TILE_IDX >= 1)."""
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TILE_IDX}, s{S_CSYNC_MASK}")
    e.raw(f"s_or_b32 s{S_TMP0}, s{S_TMP0}, s{S_NOT_WAVE0}")
    e.raw(f"s_cbranch_scc1 {lbl}_skip")
    e.raw("s_barrier_signal -3")
    e.raw(f"{lbl}_skip:")  # preserve AsmEmitter.msb across branchless skip!

def emit_cluster_sync_wait(e: AsmEmitter, lbl: str) -> None:
    """Ultra-lean 2-SALU split cluster sync wait (only emitted in even-tile u0)."""
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TILE_IDX}, s{S_CSYNC_MASK}")
    e.raw(f"s_cbranch_scc1 {lbl}_skip")
    e.raw("s_barrier_wait -3")
    e.raw(f"{lbl}_skip:")  # preserve AsmEmitter.msb!


def emit_split_barrier_finish(e: AsmEmitter, lbl: str, allow_cluster_sync: bool) -> None:
    e.raw("s_barrier_wait -1")
    if not allow_cluster_sync:
        return
    e.raw(f"s_cmp_eq_u32 s{S_CSYNC_MASK}, 0xFFFFFFFF")
    e.raw(f"s_cbranch_scc1 {lbl}_done")
    e.raw(f"s_and_b32 s{S_TMP0}, s{S_TILE_IDX}, s{S_CSYNC_MASK}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw(f"s_cbranch_scc0 {lbl}_done")
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_cwait")
    e.raw("s_barrier_signal -3")
    e.label(f"{lbl}_cwait")
    e.raw("s_barrier_wait -3")
    e.label(f"{lbl}_done")


def emit_cluster_or_wg_barrier(e: AsmEmitter, lbl_prefix: str, allow_cluster_sync: bool = True) -> None:
    e.raw("s_wait_dscnt 0x0")
    emit_wave0_wait_tensorcnt(e, 0, f"{lbl_prefix}_wt")
    e.raw("s_barrier_signal -1")
    emit_split_barrier_finish(e, f"{lbl_prefix}_bar", allow_cluster_sync=allow_cluster_sync)


def emit_advance_tile(e: AsmEmitter) -> None:
    e.raw(f"s_add_co_i32 s{S_TILE_IDX}, s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_u32 s{S_K_TILE_LO}, s{S_K_TILE_LO}, 256")
    e.raw(f"s_add_co_u32 s{S_K_TILE_HI}, s{S_K_TILE_HI}, 256")


def emit_wsm_set(e: AsmEmitter, mode: int) -> None:
    if mode == 2:
        e.raw("v_nop")
        e.raw("v_nop")
        e.raw("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2")
        e.raw("s_nop 0")
    else:
        e.raw("s_wait_alu depctr_va_vdst(0)")
        e.raw("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0")
        e.raw("s_nop 0")


def emit_load_k_group(e: AsmEmitter, stage: int, group: int, kbuf: int) -> None:
    half = group // 4
    r_base = (group % 4) * 2
    for kc in range(4):
        for sub in range(2):
            dst = V_KBUF(kbuf, sub, kc)
            b_k = dst >> 8
            addr = V_K_ADDR_B(b_k, stage * 2 + half)
            e.set_msb_quad(b_k)
            row_off = (r_base + sub) * 16 * K_STRIDE_BYTES
            e.ds_load_b128(dst,     addr, row_off + kc * 64)
            e.ds_load_b128(dst + 4, addr, row_off + kc * 64 + 32)


def emit_load_v_pk(e: AsmEmitter, stage: int, pk: int, vbuf: int) -> None:
    half = pk // 4
    pk_local = pk % 4
    base_off = pk_local * 32 * V_STRIDE_BYTES
    half16_off = 16 * V_STRIDE_BYTES
    for hd in range(2):
        b_v = vbuf * 2 + hd
        addr = V_V_ADDR_B(b_v, stage * 2 + half)
        e.set_msb_quad(b_v)
        for d_loc in range(4):
            d = hd * 4 + d_loc
            dst = V_VBUF(vbuf, d)
            e.ds_load_tr16_b128(dst,     addr, base_off + d * 32)
            e.ds_load_tr16_b128(dst + 4, addr, base_off + half16_off + d * 32)


def emit_o_rescale_all(e: AsmEmitter) -> None:
    for b in range(4):
        m = b // 2
        hd = b & 1
        e.set_msb_quad(b)
        rsc = V_RSC_B(b)
        for d_loc in range(4):
            base = V_O(m, hd * 4 + d_loc)
            for p in range(0, 8, 2):
                e.v_pk_mul(base + p, base + p, rsc)


def emit_rowmax_tile(e: AsmEmitter, m: int, n: int, first: bool) -> None:
    h = n // 8
    b = m * 2 + h
    s = V_S(m, n)
    rm = V_RM_B(b)
    t0, t1, t2 = V_RTMP(b, 0), V_RTMP(b, 1), V_RTMP(b, 2)
    e.set_msb_quad(b)
    e.v_max3_num(t0, s + 0, s + 1, s + 2)
    e.v_max3_num(t1, s + 3, s + 4, s + 5)
    if first:
        e.v_max_num(t2, s + 6, s + 7)
        e.v_max3_num(rm, t0, t1, t2)
    else:
        e.v_max3_num(rm, s + 6, s + 7, rm)
        e.v_max3_num(rm, rm, t0, t1)


def emit_softmax_update_state_cold(e: AsmEmitter, is_first_tile: bool) -> None:
    """
    Exact Softmax state update for masked / first / exit-drain tiles (runs in WSM=0,
    safe for -inf rows!). m=0 runs inside Bank 0, m=1 runs inside Bank 2 (co-located V_M1/V_L1).
    """
    e.comment(f"=== Cold Softmax State Update (first={is_first_tile}) ===")
    e.v_max_num(V_RM_B(0), V_RM_B(0), V_RM_B(1))
    e.v_max_num(V_RM_B(2), V_RM_B(2), V_RM_B(3))

    for m, b, rm, vm, vl, t0, t1 in [
        (0, 0, V_RM_B(0), V_M0, V_L0, V_TMP0,    V_TMP1),
        (1, 2, V_RM_B(2), V_M1, V_L1, V_B2_TMP0, V_B2_TMP1),
    ]:
        e.set_msb_quad(b)
        rsc_lo  = V_RSC_B(b)
        mscl_lo = V_MSCL_B(b)

        e.raw(f"v_permlanex16_b32 v{t0 & 255}, v{rm & 255}, s{S_PERM_LO}, s{S_PERM_HI}")
        e.raw(f"v_max_num_f32 v{rm & 255}, v{rm & 255}, v{t0 & 255}")

        if is_first_tile:
            e.raw(f"v_mov_b32 v{vm & 255}, v{rm & 255}")
            e.raw(f"v_mov_b32 v{rsc_lo & 255}, 0")
            e.raw(f"v_mov_b32 v{vl & 255}, 0")
        else:
            e.raw(f"v_max_num_f32 v{t0 & 255}, v{vm & 255}, v{rm & 255}")
            e.raw(f"v_sub_f32 v{t1 & 255}, v{vm & 255}, v{t0 & 255}")
            e.raw(f"v_mul_f32_e32 v{t1 & 255}, s{S_SCALE}, v{t1 & 255}")
            e.raw(f"v_exp_f32 v{rsc_lo & 255}, v{t1 & 255}")
            e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{t0 & 255}")
            e.raw(f"v_cndmask_b32_e64 v{rsc_lo & 255}, v{rsc_lo & 255}, 0, vcc_lo")
            e.raw(f"v_mov_b32 v{vm & 255}, v{t0 & 255}")
            e.raw(f"v_mul_f32 v{vl & 255}, v{vl & 255}, v{rsc_lo & 255}")

        e.raw(f"v_mul_f32_e32 v{mscl_lo & 255}, s{S_NEG_SCALE}, v{vm & 255}")
        e.raw(f"v_cmp_eq_f32_e32 vcc_lo, s{S_NEG_INF}, v{vm & 255}")
        e.raw(f"v_cndmask_b32_e64 v{mscl_lo & 255}, v{mscl_lo & 255}, 0, vcc_lo")
        e.v_mov_v(rsc_lo + 1,  rsc_lo)
        e.v_mov_v(mscl_lo + 1, mscl_lo)

    for b_src, b_dst in [(0, 1), (2, 3)]:
        e.v_mov_v(V_RSC_B(b_dst),      V_RSC_B(b_src))
        e.v_mov_v(V_RSC_B(b_dst) + 1,  V_RSC_B(b_src))
        e.v_mov_v(V_MSCL_B(b_dst),     V_MSCL_B(b_src))
        e.v_mov_v(V_MSCL_B(b_dst) + 1, V_MSCL_B(b_src))


def emit_zero_all_lsum(e: AsmEmitter) -> None:
    for b in range(4):
        e.set_msb_quad(b)
        for r in (V_LSUM_A(b), V_LSUM_A(b) + 1, V_LSUM_B(b), V_LSUM_B(b) + 1):
            e.v_mov_imm(r, "0")


def emit_rowsum_finalize_cold(e: AsmEmitter) -> None:
    """Fold all 4 banks' LSUM_A + LSUM_B + lane^16 into V_L0 (B0) / V_L1 (B2)."""
    for b in range(4):
        e.set_msb_quad(b)
        e.v_pk_add(V_LSUM_A(b), V_LSUM_A(b), V_LSUM_B(b))
    e.v_pk_add(V_LSUM_A(0), V_LSUM_A(0), V_LSUM_A(1))
    e.v_pk_add(V_LSUM_A(2), V_LSUM_A(2), V_LSUM_A(3))
    for b, vl, t0, t1 in [(0, V_L0, V_TMP0, V_TMP1), (2, V_L1, V_B2_TMP0, V_B2_TMP1)]:
        e.set_msb_quad(b)
        e.raw(f"v_add_f32 v{t0 & 255}, v{V_LSUM_A(b) & 255}, v{(V_LSUM_A(b) + 1) & 255}")
        e.raw(f"v_permlanex16_b32 v{t1 & 255}, v{t0 & 255}, s{S_PERM_LO}, s{S_PERM_HI}")
        e.raw(f"v_add_f32 v{t0 & 255}, v{t0 & 255}, v{t1 & 255}")
        e.raw(f"v_add_f32 v{vl & 255}, v{vl & 255}, v{t0 & 255}")


# ---------------------------------------------------------------------------
# Compact Branchless Unsigned-Range Exact Mask + RowMax (~3.8 KB, 0 branches!)
# ---------------------------------------------------------------------------

def emit_apply_mask_and_rowmax(e: AsmEmitter) -> None:
    """
    Compact (~3.8 KB vs 14.0 KB in v3.5!) branchless exact window mask + RowMax:
      Uses unsigned range check: uint32_t(col - k_lo) < uint32_t(max(0, k_hi - k_lo + 1)),
      where prologue clamped V_K_LO{m} >= 0 and V_K_HI{m} <= seqlen_k - 1.
      100% exact for Causal, SWA, Unaligned, Empty rows, and Dense, with ZERO scalar branches!
      Stores r_rel in V_RTMP(b, 3) and r_wid in V_RTMP(b, 4) so emit_rowmax_tile (tmps 0..2) is untouched.
    """
    e.comment("=== Compact Branchless Unsigned-Range Exact Mask + RowMax ===")
    e.raw("s_wait_alu depctr_va_vdst(0)")
    for m in range(2):
        v_klo = V_K_LO0 if m == 0 else V_K_LO1
        v_khi = V_K_HI0 if m == 0 else V_K_HI1
        for h in range(2):
            b = m * 2 + h
            k_tile_s = S_K_TILE_LO if h == 0 else S_K_TILE_HI
            e.v_mov_v(V_RTMP(b, 3), V_HALF_BIT)
            e.v_mov_v(V_RTMP(b, 1), v_klo)
            e.v_mov_v(V_RTMP(b, 4), v_khi)
            e.set_msb_quad(b)
            r_rel = V_RTMP(b, 3) & 255
            r_lo  = V_RTMP(b, 1) & 255
            r_wid = V_RTMP(b, 4) & 255
            # r_wid = max(0, k_hi - k_lo + 1)
            e.raw(f"v_sub_nc_u32 v{r_wid}, v{r_wid}, v{r_lo}")
            e.raw(f"v_add_nc_u32 v{r_wid}, 1, v{r_wid}")
            e.raw(f"v_max_i32 v{r_wid}, 0, v{r_wid}")
            # r_rel = (k_tile_s + half_bit) - k_lo
            e.raw(f"v_add_nc_u32 v{r_rel}, s{k_tile_s}, v{r_rel}")
            e.raw(f"v_sub_nc_u32 v{r_rel}, v{r_rel}, v{r_lo}")
            for n_loc in range(8):
                n = h * 8 + n_loc
                s_base = V_S(m, n)
                if n_loc > 0:
                    e.raw(f"v_add_nc_u32 v{r_rel}, 9, v{r_rel}")
                for i in range(8):
                    if i > 0:
                        e.raw(f"v_add_nc_u32 v{r_rel}, 1, v{r_rel}")
                    e.raw(f"v_cmp_gt_u32_e32 vcc_lo, v{r_wid}, v{r_rel}")
                    e.raw(f"v_cndmask_b32_e32 v{(s_base + i) & 255}, s{S_NEG_INF}, v{(s_base + i) & 255}, vcc_lo")
                emit_rowmax_tile(e, m, n, first=(n_loc == 0))


# ---------------------------------------------------------------------------
# Non-Steady QK / Softmax / PV Helpers (Co-Located 4-Bank, Single P[128])
# ---------------------------------------------------------------------------

def emit_softmax_exp_pack_standalone(e: AsmEmitter) -> None:
    """Standalone Softmax exp2 + RowSum + BF16 pack into single P[128] (used ONLY for t=0)."""
    e.comment("=== Standalone Softmax exp2 + RowSum + Pack -> P[128] ===")
    emit_zero_all_lsum(e)
    for b in range(4):
        m = b // 2
        h = b & 1
        e.set_msb_quad(b)
        mscl = V_MSCL_B(b)
        la, lb = V_LSUM_A(b), V_LSUM_B(b)
        for pk_loc in range(4):
            pk = h * 4 + pk_loc
            for sub in range(2):
                n = 2 * pk + sub
                s = V_S(m, n)
                for p in range(0, 8, 2):
                    e.v_pk_fma_scale(s + p, s + p, mscl)
                for i in range(8):
                    e.v_exp(s + i, s + i)
                e.v_pk_add(la, la, s + 0)
                e.v_pk_add(lb, lb, s + 2)
                e.v_pk_add(la, la, s + 4)
                e.v_pk_add(lb, lb, s + 6)
                p_dst = V_P(m, pk) + sub * 4
                for j in range(4):
                    e.v_cvt_pk_bf16(p_dst + j, s + 2 * j, s + 2 * j + 1)
    emit_rowsum_finalize_cold(e)


def emit_qk_phase_cold_dyn(e: AsmEmitter) -> None:
    """
    SINGLE shared dynamic-stage (S_SUB_STAGE = 0/1) cold QK subroutine (~2.8 KB)!
    Serves t=0 (V_RSC_B initialized to 1.0f in prologue) AND left/right masked tiles!
    Loads active K LDS addresses into V_RTMP(b, 3..4) at entry.
    """
    e.comment("=== Shared Dynamic-Stage Cold QK Subroutine ===")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw("s_cbranch_scc0 .L_cqk_s1")
    for b in range(4):
        e.set_msb_quad(b)
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR_B(b, 0))
        e.v_mov_v(V_RTMP(b, 4), V_K_ADDR_B(b, 1))
    e.raw("s_branch .L_cqk_go")
    e.label(".L_cqk_s1")
    for b in range(4):
        e.set_msb_quad(b)
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR_B(b, 2))
        e.v_mov_v(V_RTMP(b, 4), V_K_ADDR_B(b, 3))
    e.label(".L_cqk_go")

    # Prime group 0 into kbuf=0 using V_RTMP(b, 3) (nh=0)
    for kc in range(4):
        for sub in range(2):
            dst = V_KBUF(0, sub, kc)
            b_k = dst >> 8
            e.set_msb_quad(b_k)
            k_addr = V_RTMP(b_k, 3)
            row_off = sub * 16 * K_STRIDE_BYTES
            e.ds_load_b128(dst,     k_addr, row_off + kc * 64)
            e.ds_load_b128(dst + 4, k_addr, row_off + kc * 64 + 32)

    emit_wsm_set(e, 2)
    for g in range(8):
        cur_buf = g & 1
        nxt_buf = 1 - cur_buf
        has_nxt = (g + 1) < 8

        n0 = 2 * g
        n1 = 2 * g + 1
        for i in range(16):
            if i == 0:
                e.raw("s_wait_dscnt 0x08")
            elif i == 8:
                e.raw("s_wait_dscnt 0x10" if has_nxt else "s_wait_dscnt 0x0")
            kc = i // 4
            m  = (i >> 1) & 1
            sub = i & 1
            n = n0 if sub == 0 else n1
            e.wmma(V_S(m, n), V_KBUF(cur_buf, sub, kc), V_Q(m, kc), None if kc == 0 else V_S(m, n))
            if has_nxt and i < 8:
                ng = g + 1
                nh = ng // 4
                nr_base = (ng % 4) * 2
                kkc = i // 2
                ksub = i & 1
                dst = V_KBUF(nxt_buf, ksub, kkc)
                nb_k = dst >> 8
                k_addr = V_RTMP(nb_k, 3 + nh)
                row_off = (nr_base + ksub) * 16 * K_STRIDE_BYTES
                e.set_msb_quad(nb_k)
                e.ds_load_b128(dst,     k_addr, row_off + kkc * 64)
                e.ds_load_b128(dst + 4, k_addr, row_off + kkc * 64 + 32)
            if 8 <= i < 12:
                rm_m = g // 4
                rm_d = (g % 4) * 2 + ((i - 8) // 2)
                p = ((i - 8) & 1) * 4
                b_o = rm_m * 2 + (rm_d // 4)
                e.set_msb_quad(b_o)
                base = V_O(rm_m, rm_d) + p
                rsc = V_RSC_B(b_o)
                e.v_pk_mul(base, base, rsc)
                e.v_pk_mul(base + 2, base + 2, rsc)

    emit_wsm_set(e, 0)


def emit_pv_with_softmax_cold_dyn(
    e: AsmEmitter,
    do_softmax: bool,
    lbl: str,
) -> None:
    """
    SINGLE shared dynamic-stage (S_SUB_STAGE = 0/1) cold PV subroutine (~3.0-3.8 KB)!
    Loads active V LDS addresses into V_RTMP(b, 3..4) at entry.
    """
    e.comment(f"=== Shared Dynamic-Stage Cold PV Subroutine do_softmax={do_softmax} ({lbl}) ===")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_cbranch_scc0 {lbl}_s1")
    for b in range(4):
        e.set_msb_quad(b)
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR_B(b, 0))
        e.v_mov_v(V_RTMP(b, 4), V_V_ADDR_B(b, 1))
    e.raw(f"s_branch {lbl}_go")
    e.label(f"{lbl}_s1")
    for b in range(4):
        e.set_msb_quad(b)
        e.v_mov_v(V_RTMP(b, 3), V_V_ADDR_B(b, 2))
        e.v_mov_v(V_RTMP(b, 4), V_V_ADDR_B(b, 3))
    e.label(f"{lbl}_go")

    half16_off = 16 * V_STRIDE_BYTES
    # Prime pk=0 into vbuf=0 using V_RTMP(b, 3) (nh=0)
    for d in range(8):
        b_v = d // 4
        v_addr = V_RTMP(b_v, 3)
        dst = V_VBUF(0, d)
        e.set_msb_quad(b_v)
        e.ds_load_tr16_b128(dst,     v_addr, d * 32)
        e.ds_load_tr16_b128(dst + 4, v_addr, half16_off + d * 32)

    if do_softmax:
        emit_zero_all_lsum(e)
    emit_wsm_set(e, 2)

    for pk in range(8):
        cur_buf = pk & 1
        nxt_buf = 1 - cur_buf
        has_nxt = (pk + 1) < 8

        for i in range(16):
            if i == 0:
                e.raw("s_wait_dscnt 0x08")
            elif i == 8:
                e.raw("s_wait_dscnt 0x10" if has_nxt else "s_wait_dscnt 0x0")
            d = i // 2
            m = i & 1
            e.wmma(V_O(m, d), V_VBUF(cur_buf, d), V_P(m, pk), V_O(m, d))
            if has_nxt and i < 8:
                npk = pk + 1
                nh = npk // 4
                npk_loc = npk % 4
                base_off = npk_loc * 32 * V_STRIDE_BYTES
                b_v = nxt_buf * 2 + (i // 4)
                v_addr = V_RTMP(b_v, 3 + nh)
                dst = V_VBUF(nxt_buf, i)
                e.set_msb_quad(b_v)
                e.ds_load_tr16_b128(dst,     v_addr, base_off + i * 32)
                e.ds_load_tr16_b128(dst + 4, v_addr, base_off + half16_off + i * 32)

            if not do_softmax:
                continue

            if pk >= 1 and 4 <= i < 8:
                prev_pk = pk - 1
                c = i - 4
                sm = c // 2
                sub = c & 1
                sn = 2 * prev_pk + sub
                b_s = sm * 2 + (sn // 8)
                s_r = V_S(sm, sn)
                p_dst = V_P(sm, prev_pk) + sub * 4
                e.set_msb_quad(b_s)
                for j in range(4):
                    e.v_cvt_pk_bf16(p_dst + j, s_r + 2 * j, s_r + 2 * j + 1)

            if i >= 8:
                c = (i - 8) // 2
                half_step = (i - 8) & 1
                sm = c // 2
                sub = c & 1
                sn = 2 * pk + sub
                b_s = sm * 2 + (sn // 8)
                s_r = V_S(sm, sn)
                e.set_msb_quad(b_s)
                if half_step == 0:
                    mscl = V_MSCL_B(b_s)
                    for p in range(0, 8, 2):
                        e.v_pk_fma_scale(s_r + p, s_r + p, mscl)
                    for j in range(4):
                        e.v_exp(s_r + j, s_r + j)
                else:
                    la, lb = V_LSUM_A(b_s), V_LSUM_B(b_s)
                    for j in range(4, 8):
                        e.v_exp(s_r + j, s_r + j)
                    e.v_pk_add(la, la, s_r + 0)
                    e.v_pk_add(lb, lb, s_r + 2)
                    e.v_pk_add(la, la, s_r + 4)
                    e.v_pk_add(lb, lb, s_r + 6)

    emit_wsm_set(e, 0)
    if do_softmax:
        for sm in range(2):
            b_s = sm * 2 + 1
            e.set_msb_quad(b_s)
            for sub in range(2):
                sn = 14 + sub
                s_r = V_S(sm, sn)
                p_dst = V_P(sm, 7) + sub * 4
                for j in range(4):
                    e.v_cvt_pk_bf16(p_dst + j, s_r + 2 * j, s_r + 2 * j + 1)
        emit_rowsum_finalize_cold(e)


def emit_unified_masked_step(e: AsmEmitter) -> None:
    """ONE unified dynamic-stage masked/tail macro-step (~0.6 KB, calls shared cold QK & PV!)."""
    e.comment("########## Unified Dynamic-Stage Masked Pipelined Step ##########")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_TMP2}, s{S_SUB_STAGE}, 1")  # prev_stage

    e.raw(f"s_add_co_i32 s{S_TMP1}, s{S_TILE_IDX}, 1")
    e.raw(f"s_cmp_lt_i32 s{S_TMP1}, s{S_NUM_TILES}")
    e.raw("s_cbranch_scc0 .L_mk_skip_kpref")
    emit_tdm_issue_pair_dyn(e, True, S_TMP2, ".L_mk_kpref")
    e.label(".L_mk_skip_kpref")

    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_cold_qk")
    e.label(".L_cqk_ret_1")

    e.raw(f"s_mov_b32 s{S_MASK_RET}, 1")
    e.raw(f"s_cmp_eq_u32 s{S_PHASE_TAG}, 1")
    e.raw("s_cbranch_scc0 .L_shared_mask_rowmax")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_END}")
    e.raw("s_cbranch_scc1 .L_sub_rowmax_only")
    e.raw("s_branch .L_shared_mask_rowmax")
    e.label(".L_mask_ret_1")

    emit_softmax_update_state_cold(e, is_first_tile=False)

    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_SUB_STAGE}, s{S_SUB_STAGE}, 1")  # prev_stage
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_cold_pv_nosoft")
    e.label(".L_cpv_ret_0")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_softmax_exp_pack")
    e.label(".L_sxp_ret_1")

    emit_cluster_or_wg_barrier(e, ".L_mk_bar", allow_cluster_sync=False)

    e.raw(f"s_add_co_i32 s{S_TMP1}, s{S_TILE_IDX}, 1")
    e.raw(f"s_cmp_lt_i32 s{S_TMP1}, s{S_NUM_TILES}")
    e.raw("s_cbranch_scc0 .L_mk_skip_vpref")
    e.raw(f"s_cmp_eq_u32 s{S_PHASE_TAG}, 0")
    e.raw("s_cbranch_scc0 .L_mk_do_vpref")
    e.raw(f"s_cmp_eq_i32 s{S_TMP1}, s{S_NUM_LEFT}")
    e.raw("s_cbranch_scc0 .L_mk_do_vpref")
    e.raw(f"s_cmp_lt_i32 s{S_TMP1}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc1 .L_mk_skip_vpref")
    e.label(".L_mk_do_vpref")
    e.raw(f"s_and_b32 s{S_TMP2}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_TMP2}, s{S_TMP2}, 1")  # prev_stage
    emit_tdm_issue_pair_dyn(e, False, S_TMP2, ".L_mk_vpref")
    e.label(".L_mk_skip_vpref")

    emit_advance_tile(e)


# ---------------------------------------------------------------------------
# High-IPC v3 Steady Loop Scheduler (10/6 Softmax, Co-Located 4-Quadrant Banks,
# AITER `wmma -> ds0 -> va0 -> exp0 -> ds1 -> ...` Ordering, Hard RAW/WAR Asserts)
# ---------------------------------------------------------------------------

def _emit_v3_slot_ops(e: AsmEmitter, ops: list[tuple]) -> None:
    """
    Emit all ops scheduled into ONE WMMA slot in silicon-optimal AITER order:
      - Interleave `salu` (TDM prep / guarded issue) with `ds/va/exp` without touching MSB
      - Within the slot's single VGPR bank `b`: `ds0 -> va0 -> exp0 -> ds1 -> va1 -> exp1 -> rest`
        with ZERO mid-bank msb switch!
    Op tuple format: `(bank, cat, kind, payload)` where `cat in {"ds", "exp", "hval", "lval", "raw", "salu"}`.
    """
    if not ops:
        return
    salu_ops = [o for o in ops if o[1] == "salu"]
    vops = [o for o in ops if o[1] != "salu"]

    by_bank: dict[int, list[tuple]] = {}
    for op in vops:
        by_bank.setdefault(op[0], []).append(op)

    bank_order = sorted(
        by_bank.keys(),
        key=lambda b: (0 if any(o[1] == "ds" for o in by_bank[b]) else 1, b),
    )

    def _emit_one(op: tuple) -> None:
        b, cat, kind, p = op
        if kind == "ds_k":
            dst, addr, off = p
            e.ds_load_b128(dst, addr, off)
        elif kind == "ds_v":
            dst, addr, off = p
            e.ds_load_tr16_b128(dst, addr, off)
        elif kind == "fma":
            s, mscl = p
            e.v_pk_fma_scale(s, s, mscl)
        elif kind == "exp":
            (s,) = p
            e.v_exp(s, s)
        elif kind == "add":
            acc, s = p
            e.v_pk_add(acc, acc, s)
        elif kind == "cvt":
            dst, s0, s1 = p
            e.v_cvt_pk_bf16(dst, s0, s1)
        elif kind == "mul":
            base, rsc = p
            e.v_pk_mul(base, base, rsc)
        elif kind == "max3":
            dst, s0, s1, s2 = p
            e.v_max3_num(dst, s0, s1, s2)
        elif kind == "max2":
            dst, s0, s1 = p
            e.v_max_num(dst, s0, s1)
        elif kind == "mov_v":
            dst, src = p
            e.v_mov_v(dst, src)
        elif kind == "mov_i":
            dst, imm = p
            e.v_mov_imm(dst, imm)
        elif kind == "raw_b":
            b_raw, lines_raw = p
            e.set_msb_quad(b_raw)
            for ln in lines_raw:
                e.raw(ln)
        elif kind == "raw_x":
            fn_call = p
            fn_call(e)
        elif kind == "salu_lines":
            for ln in p:
                e.raw(ln)
        else:
            raise ValueError(f"Unknown op kind: {kind}")

    # Emit VGPR bank ops in AITER order; sprinkle any SALU TDM ops after the first bank's ds0/va0
    salu_done = False
    for b in bank_order:
        b_ops = by_bank[b]
        if b >= 0:
            e.set_msb_quad(b)
            ds_l  = [o for o in b_ops if o[1] == "ds"]
            ex_l  = [o for o in b_ops if o[1] == "exp"]
            va_l  = [o for o in b_ops if o[1] in ("lval", "hval")]
            raw_l = [o for o in b_ops if o[1] == "raw"]
            di = vi = ei = 0
            # Strict gfx1250 V->E->V->E order: NEVER emit WMMA->EXP or EXP->EXP!
            if di < len(ds_l): _emit_one(ds_l[di]); di += 1
            if vi < len(va_l): _emit_one(va_l[vi]); vi += 1
            if ei < len(ex_l): _emit_one(ex_l[ei]); ei += 1
            if di < len(ds_l): _emit_one(ds_l[di]); di += 1
            if not salu_done and salu_ops:
                for so in salu_ops:
                    _emit_one(so)
                salu_done = True
            if vi < len(va_l): _emit_one(va_l[vi]); vi += 1
            if ei < len(ex_l): _emit_one(ex_l[ei]); ei += 1
            while di < len(ds_l): _emit_one(ds_l[di]); di += 1
            while vi < len(va_l): _emit_one(va_l[vi]); vi += 1
            while ei < len(ex_l): _emit_one(ex_l[ei]); ei += 1
            for o in raw_l: _emit_one(o)
        else:
            for o in b_ops:
                _emit_one(o)
    if not salu_done and salu_ops:
        for so in salu_ops:
            _emit_one(so)


def _schedule_4wave_tdm_symmetric(
    pl: "StrictSlotPlanner",
    slot_issue: int,
    lds_sgpr: int,
    adv_slots: tuple[int, int],
) -> None:
    """
    Zero-branch 4-wave symmetric steady TDM:
      - Every wave issues its OWN 1 TDM (W0=K_h0, W1=K_h1, W2=V_h0, W3=V_h1) at `slot_issue`
        (ONLY 2 instructions: s_mov_b32 + tensor_load_to_lds, ZERO branches!).
      - 4 pointer-advance SALUs (+256 rows = 2*step) spread across 2 non-DS slots.
    """
    a0, a1 = adv_slots
    assert pl.ds_cnt[slot_issue] <= 1, f"4-wave TDM must be on <=1-DS slot, got ds_cnt={pl.ds_cnt[slot_issue]} at {slot_issue}"
    assert a0 >= slot_issue + 8 and a1 >= a0 + 2, f"TDM advance too close: {slot_issue} -> {adv_slots}"
    pl.add_raw(slot_issue, (-2, "salu", "salu_lines", [
        f"s_mov_b32 s{S_K_G0 + 1}, s{lds_sgpr}",
        f"tensor_load_to_lds s[{S_K_G0}:{S_K_G0+3}], s[{S_K_G1}:{S_K_G1+7}]",
    ]))
    pl.salu_reserve[slot_issue] += 1
    pl.add_raw(a0, (-2, "salu", "salu_lines", [
        f"s_add_co_u32 s{S_K_G0 + 2}, s{S_K_G0 + 2}, s{S_MY_STEP2_LO}",
        f"s_add_co_ci_u32 s{S_K_G0 + 3}, s{S_K_G0 + 3}, s{S_MY_STEP2_HI}",
    ]))
    pl.add_raw(a1, (-2, "salu", "salu_lines", [
        f"s_sub_co_u32 s{S_K_G1 + 2}, s{S_K_G1 + 2}, 0x01000000",
        f"s_sub_co_ci_u32 s{S_K_G1 + 3}, s{S_K_G1 + 3}, 0",
    ]))


class StrictSlotPlanner:
    """
    Unified 256-slot (or 128-slot for bridge) v3.3 issue-budget single-bank-per-slot scheduler.
    Enforces:
      - Every scheduled op in Bank b lands strictly on a slot with `owner[s] == b`
      - 2-tier issue budget: Tier 0 keeps DS slots <= 3 VALU+EXP and non-DS slots <= 4 VALU+EXP
        (Tier 1 allows DS slot == 4 only when Tier 0 is full; > 4 is HARD FORBIDDEN!)
      - Strictly <= 1 `v_exp_f32` per slot whenever possible; NEVER > 2 exp, NEVER back-to-back exp!
      - >= 2 WMMA latency gap for `fma->exp`, `exp->add`, `exp->cvt`, and `lsum->lsum`
      - Strict `P` WAR (`cvt >= p_dead`) and `S` WAR (`max(add, cvt) <= s_over - 4`)
    """
    def __init__(self, owner_bank: list[int]) -> None:
        self.n = len(owner_bank)
        self.owner = list(owner_bank)
        self.ops: list[list[tuple]] = [[] for _ in range(self.n)]
        self.ds_cnt       = [0] * self.n
        self.exp_cnt      = [0] * self.n
        self.hval_cnt     = [0] * self.n
        self.fma_cnt      = [0] * self.n
        self.lval_cnt     = [0] * self.n
        self.raw_valu_cnt = [0] * self.n
        self.salu_reserve = [0] * self.n
        self.lsum_slots: dict[tuple[int, int], set[int]] = {}

    def tot_valu(self, slot: int) -> int:
        return self.exp_cnt[slot] + self.hval_cnt[slot] + self.lval_cnt[slot] + self.raw_valu_cnt[slot]

    def eff_cap(self, slot: int) -> int:
        # Soft target cap: 3 for DS slots, 4 - salu_reserve for non-DS slots
        if self.ds_cnt[slot] > 0:
            return 3
        return max(1, 4 - self.salu_reserve[slot])

    def add_raw(self, slot: int, op: tuple, valu_cost: int = 0, exp_cost: int = 0) -> None:
        assert 0 <= slot < self.n, f"Slot {slot} out of range"
        self.ops[slot].append(op)
        b, cat, kind, p = op
        if valu_cost > 0 or exp_cost > 0:
            self.raw_valu_cnt[slot] += valu_cost
            self.exp_cnt[slot] += exp_cost
        elif cat == "raw":
            if kind == "raw_b":
                _, lines_raw = p
                for ln in lines_raw:
                    s = ln.strip()
                    if s.startswith("v_exp_f32"):
                        self.exp_cnt[slot] += 1
                    elif s.startswith("v_"):
                        self.raw_valu_cnt[slot] += 1
        elif cat in ("lval", "hval"):
            self.raw_valu_cnt[slot] += 1
        elif cat == "exp":
            self.exp_cnt[slot] += 1

    def add_fixed(self, slot: int, op: tuple) -> None:
        assert 0 <= slot < self.n, f"Slot {slot} out of range"
        b, cat, kind, _ = op
        if b >= 0 and cat != "raw":
            assert self.owner[slot] == b, (
                f"Bank violation at slot {slot}: owner={self.owner[slot]} vs op={b} ({kind})"
            )
        self.ops[slot].append(op)
        if cat == "ds":
            self.ds_cnt[slot] += 1
        elif cat == "exp":
            self.exp_cnt[slot] += 1
        elif cat == "hval":
            self.hval_cnt[slot] += 1
            if kind == "fma":
                self.fma_cnt[slot] += 1
        elif cat == "lval":
            self.lval_cnt[slot] += 1

    def pick_slot(
        self,
        lo: int,
        hi: int,
        b: int,
        cat: str,
        is_fma: bool = False,
        lsum_key: tuple[int, int] | None = None,
    ) -> int:
        cands = [s for s in range(lo, hi + 1) if self.owner[s] == b]
        if lsum_key is not None:
            used = self.lsum_slots.get(lsum_key, set())
            cands = [s for s in cands if all(abs(s - u) >= 2 for u in used)]
        assert cands, f"No slot for bank={b} cat={cat} in [{lo},{hi}] (lsum={lsum_key})"
        if cat == "hval":
            if is_fma:
                return min(
                    cands,
                    key=lambda s: (
                        max(0, self.tot_valu(s) - 3),
                        self.tot_valu(s) >= 3,
                        s // 16,
                        0 if self.exp_cnt[s] > (self.tot_valu(s) - self.exp_cnt[s]) else 1,
                        self.salu_reserve[s] > 0,
                        self.tot_valu(s),
                        self.fma_cnt[s],
                        s,
                    ),
                )
            return min(
                cands,
                key=lambda s: (
                    max(0, self.tot_valu(s) - 3),
                    0 if self.exp_cnt[s] > (self.tot_valu(s) - self.exp_cnt[s]) else 1,
                    self.tot_valu(s) >= 3,
                    s // 16,
                    self.tot_valu(s),
                    self.salu_reserve[s] > 0,
                    self.hval_cnt[s],
                    s,
                ),
            )
        elif cat == "exp":
            def key_exp(s: int) -> tuple:
                non_exp = self.tot_valu(s) - self.exp_cnt[s]
                # Strict gfx1250 rule: NEVER >2 EXP, NEVER >4 VALU, NEVER EXP->EXP!
                bad_b2b = (self.exp_cnt[s] >= 1 and non_exp < self.exp_cnt[s] + 1)
                return (
                    max(0, self.tot_valu(s) - 3),
                    self.exp_cnt[s] >= 2,
                    bad_b2b,
                    s in (44, 45, 48, 60, 61, 64),
                    self.exp_cnt[s] >= 1,
                    non_exp == 0,
                    self.tot_valu(s),
                    self.salu_reserve[s] > 0,
                    s,
                )
            return min(cands, key=key_exp)
        else:  # lval
            return min(
                cands,
                key=lambda s: (
                    max(0, self.tot_valu(s) - 3),
                    0 if self.exp_cnt[s] > (self.tot_valu(s) - self.exp_cnt[s]) else 1,
                    self.tot_valu(s) >= 3,
                    s // 16,
                    self.tot_valu(s),
                    self.salu_reserve[s] > 0,
                    self.lval_cnt[s],
                    s,
                ),
            )

    def schedule_softmax_subtile(
        self,
        sm: int,
        sn: int,
        lo: int,
        hi: int,
        p_dead_slot: int,
        s_overwrite_slot: int,
    ) -> int:
        h = sn // 8
        b = sm * 2 + h
        s_r = V_S(sm, sn)
        mscl = V_MSCL_B(b)
        la, lb = V_LSUM_A(b), V_LSUM_B(b)
        p_dst = V_P(sm, sn // 2) + (sn & 1) * 4

        hard_hi = min(hi, s_overwrite_slot - 4)
        b_all = [s for s in range(lo, hard_hi + 1) if self.owner[s] == b]
        last_used = lo
        for p in range(4):
            lw = p & 1
            lsum_reg = la if lw == 0 else lb
            used_lw = self.lsum_slots.get((b, lw), set())
            avail_add = [s for s in b_all if all(abs(s - u) >= 2 for u in used_lw)]
            assert avail_add, f"No avail_add for ({sm},{sn}) p={p} b={b}"
            # Prefer a max_add slot that still has < 4 VALU so add/cvt never overflow!
            # Ensure [e_hi+2 .. hard_hi] has >= 2 total free VALU slots (<4) for add + cvt!
            avail_free = [s for s in avail_add if self.tot_valu(s) < 4]
            cvt_free = [s for s in b_all if s >= p_dead_slot and self.tot_valu(s) < 4]
            # Pick highest e_hi such that add has a <4 slot >= e_hi+2 AND cvt has a <4 slot >= max(e_hi+2, p_dead_slot)
            # AND if both would land on the SAME slot s, require tot_valu(s) <= 2!
            best_ehi = None
            for cand_ehi in sorted(set(b_all), reverse=True):
                if cand_ehi < lo + 2:
                    continue
                a_ok = [s for s in avail_free if s >= cand_ehi + 2]
                c_ok = [s for s in cvt_free if s >= max(cand_ehi + 2, p_dead_slot)]
                if not a_ok or not c_ok:
                    continue
                if len(a_ok) == 1 and len(c_ok) == 1 and a_ok[0] == c_ok[0] and self.tot_valu(a_ok[0]) > 2:
                    continue
                best_ehi = cand_ehi
                break
            max_add = avail_free[-1] if avail_free else avail_add[-1]
            e_hi = best_ehi if best_ehi is not None else (min(avail_add[-1], b_all[-1]) - 2)
            b_exp = [s for s in b_all if s <= e_hi]
            assert b_exp, f"No b_exp for ({sm},{sn}) p={p} up to {e_hi}"
            fma_hi = min(b_exp[-1] - 2, max_add - 16)
            if not [s for s in b_all if lo <= s <= fma_hi]:
                fma_hi = b_exp[-1] - 2
            if not [s for s in b_all if lo <= s <= fma_hi]:
                fma_hi = lo

            w_fma = self.pick_slot(lo, fma_hi, b, "hval", is_fma=True)
            self.add_fixed(w_fma, (b, "hval", "fma", (s_r + 2 * p, mscl)))

            e_lo = w_fma + 2
            w_e0 = self.pick_slot(e_lo, e_hi, b, "exp")
            self.add_fixed(w_e0, (b, "exp", "exp", (s_r + 2 * p,)))
            w_e1 = self.pick_slot(e_lo, e_hi, b, "exp")
            self.add_fixed(w_e1, (b, "exp", "exp", (s_r + 2 * p + 1,)))
            e_done = max(w_e0, w_e1)

            a_lo = e_done + 2
            w_add = self.pick_slot(a_lo, hard_hi, b, "hval", lsum_key=(b, lw))
            self.add_fixed(w_add, (b, "hval", "add", (lsum_reg, s_r + 2 * p)))
            self.lsum_slots.setdefault((b, lw), set()).add(w_add)

            c_lo = max(e_done + 2, p_dead_slot)
            w_cvt = self.pick_slot(c_lo, hard_hi, b, "lval")
            self.add_fixed(w_cvt, (b, "lval", "cvt", (p_dst + p, s_r + 2 * p, s_r + 2 * p + 1)))

            assert w_e0 >= w_fma + 2 and w_e1 >= w_fma + 2
            assert w_add >= e_done + 2 and w_cvt >= e_done + 2
            assert w_cvt >= p_dead_slot, f"P WAR violation: cvt@{w_cvt} < dead@{p_dead_slot}"
            assert max(w_add, w_cvt) <= s_overwrite_slot - 4, "S WAR violation"
            last_used = max(last_used, w_add, w_cvt)
        return last_used

    def schedule_rowmax_tile(self, m: int, n: int, first: bool, w_a: int, w_b: int, strict_bank: bool = True, low_tmps_only: bool = False) -> None:
        assert w_b >= w_a + 1
        h = n // 8
        b = m * 2 + h
        s = V_S(m, n)
        rm = V_RM_B(b)
        t0, t1 = (V_RTMP(b, 0), V_RTMP(b, 1)) if (low_tmps_only or ((n & 1) == 0)) else (V_RTMP(b, 3), V_RTMP(b, 4))
        add_fn = self.add_fixed if strict_bank else self.add_raw
        add_fn(w_a, (b, "lval", "max3", (t0, s + 0, s + 1, s + 2)))
        add_fn(w_a, (b, "lval", "max3", (t1, s + 3, s + 4, s + 5)))
        if first:
            add_fn(w_a, (b, "lval", "max2", (rm, s + 6, s + 7)))
            add_fn(w_b, (b, "lval", "max3", (rm, rm, t0, t1)))
        else:
            add_fn(w_a, (b, "lval", "max3", (rm, s + 6, s + 7, rm)))
            add_fn(w_b, (b, "lval", "max3", (rm, rm, t0, t1)))

    def schedule_rowmax_pair(self, m: int, n0: int, first_h: bool, w0: int, strict_bank: bool = True) -> None:
        """Interleave pn0 (w0, w0+2) & pn1 (w0+1, w0+3) using disjoint temps t0..t4 -> 0 tight RAW/WAW!"""
        h = n0 // 8
        b = m * 2 + h
        s0, s1 = V_S(m, n0), V_S(m, n0 + 1)
        rm = V_RM_B(b)
        t0, t1, t2, t3, t4 = [V_RTMP(b, i) for i in range(5)]
        add_fn = self.add_fixed if strict_bank else self.add_raw
        add_fn(w0 + 0, (b, "lval", "max3", (t0, s0 + 0, s0 + 1, s0 + 2)))
        add_fn(w0 + 0, (b, "lval", "max3", (t1, s0 + 3, s0 + 4, s0 + 5)))
        if first_h:
            add_fn(w0 + 0, (b, "lval", "max2", (rm, s0 + 6, s0 + 7)))
        else:
            add_fn(w0 + 0, (b, "lval", "max3", (rm, s0 + 6, s0 + 7, rm)))
        add_fn(w0 + 1, (b, "lval", "max3", (t3, s1 + 0, s1 + 1, s1 + 2)))
        add_fn(w0 + 1, (b, "lval", "max3", (t4, s1 + 3, s1 + 4, s1 + 5)))
        add_fn(w0 + 2, (b, "lval", "max3", (rm, rm, t0, t1)))
        add_fn(w0 + 2, (b, "lval", "max3", (t2, s1 + 6, s1 + 7, t3)))
        add_fn(w0 + 3, (b, "lval", "max3", (rm, rm, t2, t4)))


def emit_steady_bridge_qk_dyn(e: AsmEmitter) -> None:
    """
    ONE unified dynamic-stage WSM=2 Bridge QK v3.8:
    Uses g_order = [4, 0, 5, 1, 6, 2, 7, 3] so handoff to steady PV st=0 matches u0/u1:
      - Only g_order[7] = 3 (n=6,7 -> B0, B2) remains unreduced for RowMax.
      - Prefetches V(pk=4).H0 (B0), V(pk=4).H1 (B1), V(pk=0).H0 (B2) into VBUF(0..1) using
        V_RTMP(0,2)=V_ADDR[v_prev,1], V_RTMP(1,2)=V_ADDR[v_prev,1], V_RTMP(2,2)=V_ADDR[v_prev,0].
    RowMax uses ONLY V_RTMP(b, 0..1) so V_RTMP(b, 2..4) stay live across all 128 WMMAs!
    """
    e.comment("=== Unified Dynamic-Stage Steady Bridge QK v3.8 ===")
    g_order  = [4, 0, 5, 1, 6, 2, 7, 3]
    pk_order = [4, 0, 5, 1, 6, 2, 7, 3]
    g0 = g_order[0]
    nh0 = g0 // 4
    r0_base = (g0 % 4) * 2
    for kc in range(4):
        for sub in range(2):
            dst = V_KBUF(0, sub, kc)
            b_k = dst >> 8
            e.set_msb_quad(b_k)
            k_addr = V_RTMP(b_k, 3 + nh0)
            row_off = (r0_base + sub) * 16 * K_STRIDE_BYTES
            e.ds_load_b128(dst,     k_addr, row_off + kc * 64)
            e.ds_load_b128(dst + 4, k_addr, row_off + kc * 64 + 32)

    d_std = [0, 1, 2, 3, 4, 5, 6, 7]
    owner = [-1] * 128
    for st in range(8):
        if st == 7:
            for w in range(4):      owner[st * 16 + w] = 3
            for w in range(4, 8):   owner[st * 16 + w] = 0
            for w in range(8, 12):  owner[st * 16 + w] = 1
            for w in range(12, 16): owner[st * 16 + w] = 2
        else:
            nxt_buf = 1 - (st & 1)
            for w in range(4):    owner[st * 16 + w] = nxt_buf * 2 + 0
            for w in range(4, 8): owner[st * 16 + w] = nxt_buf * 2 + 1
            if st == 0:
                for w in range(4):    owner[st * 16 + 8 + w] = 0
                for w in range(4, 8): owner[st * 16 + 8 + w] = 2
            else:
                ph = g_order[st - 1] // 4
                b0, b1 = ph, 2 + ph
                for w in range(4):    owner[st * 16 + 8 + w] = b0
                for w in range(4, 8): owner[st * 16 + 8 + w] = b1

    pl = StrictSlotPlanner(owner)
    for st in range(7):
        nxt_buf = 1 - (st & 1)
        ng = g_order[st + 1]
        nh = ng // 4
        r_base = (ng % 4) * 2
        for i in range(8):
            kkc = i // 2
            ksub = i & 1
            dst = V_KBUF(nxt_buf, ksub, kkc)
            nb_k = dst >> 8
            addr = V_RTMP(nb_k, 3 + nh)
            row_off = (r_base + ksub) * 16 * K_STRIDE_BYTES
            pl.add_fixed(st * 16 + i, (nb_k, "ds", "ds_k", (dst,     addr, row_off + kkc * 64)))
            pl.add_fixed(st * 16 + i, (nb_k, "ds", "ds_k", (dst + 4, addr, row_off + kkc * 64 + 32)))

    half16_off = 16 * V_STRIDE_BYTES
    pk0_off = (pk_order[0] % 4) * 32 * V_STRIDE_BYTES
    pk1_off = (pk_order[1] % 4) * 32 * V_STRIDE_BYTES
    for idx, d in enumerate(d_std):
        b_v = d // 4
        v_addr = V_RTMP(b_v, 2)
        dst = V_VBUF(0, d)
        pl.add_fixed(7 * 16 + 4 + idx, (b_v, "ds", "ds_v", (dst,     v_addr, pk0_off + d * 32)))
        pl.add_fixed(7 * 16 + 4 + idx, (b_v, "ds", "ds_v", (dst + 4, v_addr, pk0_off + half16_off + d * 32)))
    for idx, d in enumerate(d_std[:4]):
        b_v = 2
        v_addr = V_RTMP(2, 2)
        dst = V_VBUF(1, d)
        pl.add_fixed(7 * 16 + 12 + idx, (b_v, "ds", "ds_v", (dst,     v_addr, pk1_off + d * 32)))
        pl.add_fixed(7 * 16 + 12 + idx, (b_v, "ds", "ds_v", (dst + 4, v_addr, pk1_off + half16_off + d * 32)))

    seen_rm_half = set()
    for st in range(1, 8):
        pg = g_order[st - 1]
        ph = pg // 4
        first_h = ph not in seen_rm_half
        seen_rm_half.add(ph)
        pn0 = 2 * pg
        pn1 = pn0 + 1
        if st == 7:
            # Defer (m=1, g=7) (n=14,15 -> B3) to steady PV st=0 slots 0..3 so bridge handoff matches u0/u1!
            pl.schedule_rowmax_tile(0, pn0, first_h, 7 * 16 + 8, 7 * 16 + 9, low_tmps_only=True)
            pl.schedule_rowmax_tile(0, pn1, False,   7 * 16 + 10, 7 * 16 + 11, low_tmps_only=True)
        else:
            pl.schedule_rowmax_tile(0, pn0, first_h, st * 16 + 8,  st * 16 + 9,  low_tmps_only=True)
            pl.schedule_rowmax_tile(0, pn1, False,   st * 16 + 10, st * 16 + 11, low_tmps_only=True)
            pl.schedule_rowmax_tile(1, pn0, first_h, st * 16 + 12, st * 16 + 13, low_tmps_only=True)
            pl.schedule_rowmax_tile(1, pn1, False,   st * 16 + 14, st * 16 + 15, low_tmps_only=True)

    for b in range(4):
        rm_m, rm_h = b // 2, b & 1
        rsc = V_RSC_B(b)
        for d_loc in range(4):
            base = V_O(rm_m, rm_h * 4 + d_loc)
            for p in range(0, 8, 2):
                w = pl.pick_slot(0, 127, b, "hval")
                pl.add_fixed(w, (b, "hval", "mul", (base + p, rsc)))

    for st in range(8):
        cur_buf = st & 1
        g = g_order[st]
        n0, n1 = 2 * g, 2 * g + 1
        m_seq = [1, 0] if st == 6 else [0, 1]
        for i in range(16):
            if st < 7:
                if i == 0:
                    e.raw("s_wait_dscnt 0x08")
                elif i == 8:
                    e.raw("s_wait_dscnt 0x10")
            else:
                if i == 0:
                    e.raw("s_wait_dscnt 0x0")
                    e.raw("s_barrier_signal -1")
                elif i == 4:
                    e.raw("s_barrier_wait -1")
            kc = i // 4
            m  = m_seq[(i >> 1) & 1]
            sub = i & 1
            n = n0 if sub == 0 else n1
            e.wmma(V_S(m, n), V_KBUF(cur_buf, sub, kc), V_Q(m, kc), None if kc == 0 else V_S(m, n))
            _emit_v3_slot_ops(e, pl.ops[st * 16 + i])


def emit_steady_u_step(
    e: AsmEmitter,
    v_stage: int,
    k_stage: int,
    lbl: str,
    is_u0: bool,
    wait_mode: str = "w32",
) -> None:
    """
    Unified 256-WMMA v3.9 Continuous 1-DS/slot Ring Steady Unroll Step (PV[0..127] + QK[128..255]):
      - EXACT 1 DS/slot across ALL 256/256 slots (0 2-DS bursts, 0 empty DS slots, 0 s_wait_dscnt 0x0)!
      - EXACT 64/64/64/64 bank symmetry: even st = [3]*8+[0]*8, odd st = [1]*8+[2]*8!
      - ZERO QK barrier (v_next_stage already barriered at PV st=5/6); 16-WMMA & 24/32-WMMA PV barriers!
      - ALL WMMA->v_max3 RAW distances >= 8 WMMAs (0 WMMA latency stalls)!
      - Balanced PV+QK Softmax/EXP spread (over4=0, exp->exp=0)!
    """
    k_refill_stage = 1 - k_stage
    v_next_stage   = 1 - v_stage
    lds_sgpr = S_MY_LDS_U0 if is_u0 else S_MY_LDS_U1
    e.comment(
        f"=== Steady v3.9 Continuous 1-DS Ring ({wait_mode}) v={v_stage} k={k_stage} "
        f"k_refill={k_refill_stage} v_nxt={v_next_stage} is_u0={is_u0} ({lbl}) ==="
    )

    pk_order = [4, 0, 5, 1, 6, 2, 7, 3]
    g_order  = [4, 0, 5, 1, 6, 2, 7, 3]
    d_std    = [0, 1, 2, 3, 4, 5, 6, 7]
    pk_step  = {pk: st for st, pk in enumerate(pk_order)}
    g_step   = {g: st for st, g in enumerate(g_order)}

    # --- EXACT 64/64/64/64 symmetric 8-slot bank owner for continuous 256-slot 1-DS/slot ring ---
    owner = [-1] * 256
    for st in range(8):
        pat = ([3]*8 + [0]*8) if (st & 1) == 0 else ([1]*8 + [2]*8)
        for i, b in enumerate(pat):
            owner[st * 16 + i] = b
            owner[128 + st * 16 + i] = b

    assert [owner.count(b) for b in range(4)] == [64, 64, 64, 64], f"Unbalanced owner: {[owner.count(b) for b in range(4)]}"

    pl = StrictSlotPlanner(owner)

    # --- 1. Fixed 1-DS/slot 24-in-flight FIFO ds_load schedule (100% bank-matched & WAR-safe!) ---
    half16_off = 16 * V_STRIDE_BYTES

    def _add_v_half_1ds(slot_base: int, target_st: int, half_idx: int, v_st: int) -> None:
        tbuf = target_st & 1
        tpk = pk_order[target_st]
        nh = tpk // 4
        base_off = (tpk % 4) * 32 * V_STRIDE_BYTES
        d_list = d_std[half_idx * 4 : half_idx * 4 + 4]
        b_v = tbuf * 2 + half_idx
        v_addr = V_V_ADDR_B(b_v, v_st * 2 + nh)
        for idx, d in enumerate(d_list):
            dst = V_VBUF(tbuf, d)
            pl.add_fixed(slot_base + idx * 2 + 0, (b_v, "ds", "ds_v", (dst,     v_addr, base_off + d * 32)))
            pl.add_fixed(slot_base + idx * 2 + 1, (b_v, "ds", "ds_v", (dst + 4, v_addr, base_off + half16_off + d * 32)))

    def _add_v_half_2ds(slot_base: int, target_st: int, half_idx: int, v_st: int) -> None:
        tbuf = target_st & 1
        tpk = pk_order[target_st]
        nh = tpk // 4
        base_off = (tpk % 4) * 32 * V_STRIDE_BYTES
        d_list = d_std[half_idx * 4 : half_idx * 4 + 4]
        b_v = tbuf * 2 + half_idx
        v_addr = V_V_ADDR_B(b_v, v_st * 2 + nh)
        for idx, d in enumerate(d_list):
            dst = V_VBUF(tbuf, d)
            pl.add_fixed(slot_base + idx, (b_v, "ds", "ds_v", (dst,     v_addr, base_off + d * 32)))
            pl.add_fixed(slot_base + idx, (b_v, "ds", "ds_v", (dst + 4, v_addr, base_off + half16_off + d * 32)))

    def _add_k_half_1ds(slot_base: int, target_st: int, half_idx: int) -> None:
        tbuf = target_st & 1
        tg = g_order[target_st]
        nh = tg // 4
        r_base = (tg % 4) * 2
        for idx in range(4):
            kkc = half_idx * 2 + (idx // 2)
            ksub = idx & 1
            dst = V_KBUF(tbuf, ksub, kkc)
            b_k = dst >> 8
            addr = V_K_ADDR_B(b_k, k_stage * 2 + nh)
            row_off = (r_base + ksub) * 16 * K_STRIDE_BYTES
            pl.add_fixed(slot_base + idx * 2 + 0, (b_k, "ds", "ds_k", (dst,     addr, row_off + kkc * 64)))
            pl.add_fixed(slot_base + idx * 2 + 1, (b_k, "ds", "ds_k", (dst + 4, addr, row_off + kkc * 64 + 32)))

    def _add_k_half_2ds(slot_base: int, target_st: int, half_idx: int) -> None:
        tbuf = target_st & 1
        tg = g_order[target_st]
        nh = tg // 4
        r_base = (tg % 4) * 2
        for idx in range(4):
            kkc = half_idx * 2 + (idx // 2)
            ksub = idx & 1
            dst = V_KBUF(tbuf, ksub, kkc)
            b_k = dst >> 8
            addr = V_K_ADDR_B(b_k, k_stage * 2 + nh)
            row_off = (r_base + ksub) * 16 * K_STRIDE_BYTES
            pl.add_fixed(slot_base + idx, (b_k, "ds", "ds_k", (dst,     addr, row_off + kkc * 64)))
            pl.add_fixed(slot_base + idx, (b_k, "ds", "ds_k", (dst + 4, addr, row_off + kkc * 64 + 32)))

    # Continuous 256-slot 1-DS/slot 24-in-flight ring (ZERO 2-DS bursts, ZERO empty DS slots!):
    # PV st=0..5: V(st+1).H1 (i=0..7), V(st+2).H0 (i=8..15)
    for st in range(6):
        _add_v_half_1ds(st * 16 + 0, st + 1, 1, v_stage)
        _add_v_half_1ds(st * 16 + 8, st + 2, 0, v_stage)
    # PV st=6: V(7).H1 (i=0..7, B3); after barrier@i=8 -> K(0).H0 (i=8..15, B0)
    _add_v_half_1ds(6 * 16 + 0, 7, 1, v_stage)
    _add_k_half_1ds(6 * 16 + 8, 0, 0)
    # PV st=7: K(0).H1 (i=0..7, B1), K(1).H0 (i=8..15, B2)
    _add_k_half_1ds(7 * 16 + 0, 0, 1)
    _add_k_half_1ds(7 * 16 + 8, 1, 0)

    # QK st=0..5: K(st+1).H1 (i=0..7), K(st+2).H0 (i=8..15)
    for st in range(6):
        _add_k_half_1ds(128 + st * 16 + 0, st + 1, 1)
        _add_k_half_1ds(128 + st * 16 + 8, st + 2, 0)
    # QK st=6: K(7).H1 (i=0..7, B3), V(v_next, 0).H0 (i=8..15, B0) -- NO barrier needed!
    _add_k_half_1ds(128 + 6 * 16 + 0, 7, 1)
    _add_v_half_1ds(128 + 6 * 16 + 8, 0, 0, v_next_stage)
    # QK st=7: V(v_next, 0).H1 (i=0..7, B1), V(v_next, 1).H0 (i=8..15, B2)
    _add_v_half_1ds(128 + 7 * 16 + 0, 0, 1, v_next_stage)
    _add_v_half_1ds(128 + 7 * 16 + 8, 1, 0, v_next_stage)

    # --- 2. Zero-Branch 4-Wave Symmetric TDM refill at QK st=1 i=8 (slot 152, right after u0 cwait!) ---
    _schedule_4wave_tdm_symmetric(pl, slot_issue=152, lds_sgpr=lds_sgpr, adv_slots=(169, 185))

    # --- 3. PV st=0..3: Bank-matched RowMax(1,14..15) + RowMax(0/1,6..7) + Online Softmax m0 (B0) & m1 (B2) ---
    pl.schedule_rowmax_pair(1, 14, False, 0, strict_bank=True)
    pl.add_raw(4, (3, "raw", "raw_b", (3, [
        f"v_mov_b32 v{V_LSUM_A(3) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_A(3)+1) & 255}, 0",
    ])))
    pl.add_raw(5, (3, "raw", "raw_b", (3, [
        f"v_mov_b32 v{V_LSUM_B(3) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_B(3)+1) & 255}, 0",
    ])))

    pl.schedule_rowmax_pair(0, 6, False, 8, strict_bank=True)
    pl.add_raw(12, (-1, "raw", "raw_x", lambda em: em.v_max_num(V_RM_B(0), V_RM_B(0), V_RM_B(1))), valu_cost=1)
    pl.add_raw(12, (0, "raw", "raw_b", (0, [
        f"v_mov_b32 v{V_LSUM_A(0) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_A(0)+1) & 255}, 0",
    ])))
    pl.add_raw(13, (0, "raw", "raw_b", (0, [
        f"v_permlanex16_b32 v{V_TMP0 & 255}, v{V_RM_B(0) & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
        f"v_mov_b32 v{V_LSUM_B(0) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_B(0)+1) & 255}, 0",
    ])))
    pl.add_raw(14, (0, "raw", "raw_b", (0, [
        f"v_max_num_f32 v{V_RM_B(0) & 255}, v{V_RM_B(0) & 255}, v{V_TMP0 & 255}",
        f"v_max_num_f32 v{V_TMP0 & 255}, v{V_M0 & 255}, v{V_RM_B(0) & 255}",
        f"v_sub_f32 v{V_TMP1 & 255}, v{V_M0 & 255}, v{V_TMP0 & 255}",
    ])))
    pl.add_raw(15, (0, "raw", "raw_b", (0, [
        f"v_mov_b32 v{V_M0 & 255}, v{V_TMP0 & 255}",
        f"v_mul_f32_e32 v{V_MSCL_B(0) & 255}, s{S_NEG_SCALE}, v{V_TMP0 & 255}",
        f"v_mul_f32_e32 v{V_TMP1 & 255}, s{S_SCALE}, v{V_TMP1 & 255}",
    ])))

    pl.add_raw(16, (1, "raw", "raw_b", (1, [
        f"v_mov_b32 v{V_LSUM_A(1) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_A(1)+1) & 255}, 0",
    ])))
    pl.add_raw(16, (-1, "raw", "raw_x", lambda em: (
        em.v_mov_v(V_MSCL_B(1),     V_MSCL_B(0)),
        em.v_mov_v(V_MSCL_B(1) + 1, V_MSCL_B(0)),
    )), valu_cost=2)
    pl.add_raw(17, (1, "raw", "raw_b", (1, [
        f"v_mov_b32 v{V_LSUM_B(1) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_B(1)+1) & 255}, 0",
    ])))
    pl.add_raw(17, (-1, "raw", "raw_x", lambda em: em.v_mov_v(V_MSCL_B(0) + 1, V_MSCL_B(0))), valu_cost=1)

    pl.schedule_rowmax_pair(1, 6, False, 24, strict_bank=True)
    pl.add_raw(28, (-1, "raw", "raw_x", lambda em: em.v_max_num(V_RM_B(2), V_RM_B(2), V_RM_B(3))), valu_cost=1)
    pl.add_raw(28, (2, "raw", "raw_b", (2, [
        f"v_mov_b32 v{V_LSUM_A(2) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_A(2)+1) & 255}, 0",
    ])))
    pl.add_raw(29, (2, "raw", "raw_b", (2, [
        f"v_permlanex16_b32 v{V_B2_TMP0 & 255}, v{V_RM_B(2) & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
        f"v_mov_b32 v{V_LSUM_B(2) & 255}, 0",
        f"v_mov_b32 v{(V_LSUM_B(2)+1) & 255}, 0",
    ])))
    pl.add_raw(30, (2, "raw", "raw_b", (2, [
        f"v_max_num_f32 v{V_RM_B(2) & 255}, v{V_RM_B(2) & 255}, v{V_B2_TMP0 & 255}",
        f"v_max_num_f32 v{V_B2_TMP0 & 255}, v{V_M1 & 255}, v{V_RM_B(2) & 255}",
        f"v_sub_f32 v{V_B2_TMP1 & 255}, v{V_M1 & 255}, v{V_B2_TMP0 & 255}",
    ])))
    pl.add_raw(31, (2, "raw", "raw_b", (2, [
        f"v_mov_b32 v{V_M1 & 255}, v{V_B2_TMP0 & 255}",
        f"v_mul_f32_e32 v{V_MSCL_B(2) & 255}, s{S_NEG_SCALE}, v{V_B2_TMP0 & 255}",
        f"v_mul_f32_e32 v{V_B2_TMP1 & 255}, s{S_SCALE}, v{V_B2_TMP1 & 255}",
    ])))
    pl.add_raw(32, (-1, "raw", "raw_x", lambda em: (
        em.v_mov_v(V_MSCL_B(2) + 1, V_MSCL_B(2)),
        em.v_mov_v(V_MSCL_B(3),     V_MSCL_B(2)),
        em.v_mov_v(V_MSCL_B(3) + 1, V_MSCL_B(2)),
    )), valu_cost=3)

    pl.add_raw(40, (0, "raw", "raw_b", (0, [
        f"v_exp_f32 v{V_RSC_B(0) & 255}, v{V_TMP1 & 255}",
    ])))
    pl.add_raw(44, (0, "raw", "raw_b", (0, [
        f"v_mul_f32 v{V_L0 & 255}, v{V_L0 & 255}, v{V_RSC_B(0) & 255}",
        f"v_mov_b32 v{(V_RSC_B(0)+1) & 255}, v{V_RSC_B(0) & 255}",
    ])))
    pl.add_raw(45, (-1, "raw", "raw_x", lambda em: em.v_mov_v(V_RSC_B(1), V_RSC_B(0))), valu_cost=1)
    pl.add_raw(48, (1, "raw", "raw_b", (1, [
        f"v_mov_b32 v{(V_RSC_B(1)+1) & 255}, v{V_RSC_B(1) & 255}",
    ])))
    pl.add_raw(56, (2, "raw", "raw_b", (2, [
        f"v_exp_f32 v{V_RSC_B(2) & 255}, v{V_B2_TMP1 & 255}",
    ])))
    pl.add_raw(60, (2, "raw", "raw_b", (2, [
        f"v_mul_f32 v{V_L1 & 255}, v{V_L1 & 255}, v{V_RSC_B(2) & 255}",
        f"v_mov_b32 v{(V_RSC_B(2)+1) & 255}, v{V_RSC_B(2) & 255}",
    ])))
    pl.add_raw(61, (-1, "raw", "raw_x", lambda em: em.v_mov_v(V_RSC_B(3), V_RSC_B(2))), valu_cost=1)
    pl.add_raw(64, (3, "raw", "raw_b", (3, [
        f"v_mov_b32 v{(V_RSC_B(3)+1) & 255}, v{V_RSC_B(3) & 255}",
    ])))

    # --- 4. QK RowMax(g_order[0..6], except (1,7) deferred to PV st=0): ALL WMMA->v_max3 dist >= 8! ---
    rm_plan = [
        (0, 4, True,  128 + 1 * 16 + 4),
        (1, 4, True,  128 + 2 * 16 + 0),
        (0, 0, True,  128 + 2 * 16 + 8),
        (1, 0, True,  128 + 3 * 16 + 8),
        (0, 5, False, 128 + 3 * 16 + 4),
        (1, 5, False, 128 + 4 * 16 + 0),
        (0, 1, False, 128 + 4 * 16 + 12),
        (1, 1, False, 128 + 5 * 16 + 8),
        (0, 6, False, 128 + 5 * 16 + 4),
        (1, 6, False, 128 + 6 * 16 + 0),
        (0, 2, False, 128 + 6 * 16 + 8),
        (1, 2, False, 128 + 7 * 16 + 8),
        (0, 7, False, 128 + 7 * 16 + 4),
    ]
    for rm_m, rm_g, first_h, w0 in rm_plan:
        pl.schedule_rowmax_pair(rm_m, 2 * rm_g, first_h, w0, strict_bank=True)

    # --- 5. Pre-reserve RowSum finalization slots BEFORE Softmax/O_rescale (0 same-slot RAW/raw_x!) ---
    pl.add_fixed(231, (3, "hval", "add", (V_LSUM_A(3), V_LSUM_B(3))))
    pl.add_fixed(215, (1, "hval", "add", (V_LSUM_A(1), V_LSUM_B(1))))
    pl.add_fixed(235, (0, "hval", "add", (V_LSUM_A(0), V_LSUM_B(0))))
    pl.add_fixed(251, (2, "hval", "add", (V_LSUM_A(2), V_LSUM_B(2))))
    pl.add_raw(236, (-1, "raw", "raw_x", lambda em: em.v_pk_add(V_LSUM_A(0), V_LSUM_A(0), V_LSUM_A(1))), valu_cost=1)
    pl.add_raw(237, (0, "raw", "raw_b", (0, [
        f"v_add_f32 v{V_TMP0 & 255}, v{V_LSUM_A(0) & 255}, v{(V_LSUM_A(0)+1) & 255}",
    ])))
    pl.add_raw(238, (0, "raw", "raw_b", (0, [
        f"v_permlanex16_b32 v{V_TMP1 & 255}, v{V_TMP0 & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
    ])))
    pl.add_raw(239, (0, "raw", "raw_b", (0, [
        f"v_add_f32 v{V_TMP0 & 255}, v{V_TMP0 & 255}, v{V_TMP1 & 255}",
        f"v_add_f32 v{V_L0 & 255}, v{V_L0 & 255}, v{V_TMP0 & 255}",
    ])))
    pl.add_raw(252, (-1, "raw", "raw_x", lambda em: em.v_pk_add(V_LSUM_A(2), V_LSUM_A(2), V_LSUM_A(3))), valu_cost=1)
    pl.add_raw(253, (2, "raw", "raw_b", (2, [
        f"v_add_f32 v{V_B2_TMP0 & 255}, v{V_LSUM_A(2) & 255}, v{(V_LSUM_A(2)+1) & 255}",
    ])))
    pl.add_raw(254, (2, "raw", "raw_b", (2, [
        f"v_permlanex16_b32 v{V_B2_TMP1 & 255}, v{V_B2_TMP0 & 255}, s{S_PERM_LO}, s{S_PERM_HI}",
    ])))
    pl.add_raw(255, (2, "raw", "raw_b", (2, [
        f"v_add_f32 v{V_B2_TMP0 & 255}, v{V_B2_TMP0 & 255}, v{V_B2_TMP1 & 255}",
        f"v_add_f32 v{V_L1 & 255}, v{V_L1 & 255}, v{V_B2_TMP0 & 255}",
    ])))

    # --- 6. Schedule 16-tile Softmax FIRST (tightest deadlines) ---
    all_ns = [8, 9, 0, 1, 10, 11, 2, 3, 12, 13, 4, 5, 14, 15, 6, 7]
    max_soft_by_half = {0: 0, 1: 0}
    for sn in all_ns:
        p_dead = (pk_step[sn // 2] + 1) * 16 + 2
        s_over = 128 + g_step[sn // 2] * 16
        for sm in (0, 1):
            b = sm * 2 + (sn // 8)
            hi_cap = {0: 234, 2: 250, 1: 214, 3: 230}[b]
            lo_s = {0: 40, 1: 18, 2: 56, 3: 33}[b]
            lu = pl.schedule_softmax_subtile(sm, sn, lo_s, hi_cap, p_dead_slot=p_dead, s_overwrite_slot=s_over)
            max_soft_by_half[sn // 8] = max(max_soft_by_half[sn // 8], lu)

    assert max_soft_by_half[0] <= 250, f"h=0 softmax too late: {max_soft_by_half[0]}"
    assert max_soft_by_half[1] <= 230, f"h=1 softmax too late: {max_soft_by_half[1]}"

    # --- 7. Place QK O_rescale (16 v_pk_mul per bank in 128..255) into remaining QK headroom ---
    for b in range(4):
        rm_m, rm_h = b // 2, b & 1
        rsc = V_RSC_B(b)
        b_qk = [s for s in range(128, 256) if owner[s] == b]
        for d_loc in range(4):
            base = V_O(rm_m, rm_h * 4 + d_loc)
            for p in range(0, 8, 2):
                w = min(
                    b_qk,
                    key=lambda s: (
                        max(0, pl.tot_valu(s) - 3),
                        0 if pl.exp_cnt[s] > (pl.tot_valu(s) - pl.exp_cnt[s]) else 1,
                        pl.tot_valu(s) >= pl.eff_cap(s),
                        pl.salu_reserve[s] > 0,
                        pl.tot_valu(s) + (1 if pl.ds_cnt[s] > 0 else 0),
                        -s,
                    ),
                )
                pl.add_fixed(w, (b, "hval", "mul", (base + p, rsc)))

    # Audit planner caps
    over4 = [(s, pl.tot_valu(s), pl.exp_cnt[s], pl.ds_cnt[s]) for s in range(256) if pl.tot_valu(s) > 4]
    ds_eq4 = [s for s in range(256) if pl.ds_cnt[s] > 0 and pl.tot_valu(s) == 4]
    exp_gt1 = [(s, pl.exp_cnt[s], pl.tot_valu(s), pl.ds_cnt[s]) for s in range(256) if pl.exp_cnt[s] > 1]
    if over4:
        print(f"WARNING ({lbl}): {len(over4)} slots > 4 VALU: {over4[:10]}")
    print(f"  Planner ({lbl}): over4={len(over4)}, ds_eq4={len(ds_eq4)}/128, exp_gt1={len(exp_gt1)}")

    # --- Emit PV (slots 0..127): Continuous 1-DS/slot ring, ZERO s_wait_dscnt 0x0! ---
    for st in range(8):
        cur_buf = st & 1
        pk = pk_order[st]
        md_seq = (
            [(0, d) for d in d_std[:4]] + [(1, d) for d in d_std[:4]] +
            [(0, d) for d in d_std[4:]] + [(1, d) for d in d_std[4:]]
        )

        for i, (m, d) in enumerate(md_seq):
            if wait_mode == "w16":
                if i == 0:
                    e.raw("s_wait_dscnt 0x08")
                    if st == 7:
                        e.raw("s_barrier_signal -1")
                        if is_u0:
                            emit_cluster_sync_signal(e, f"{lbl}_csig")
            else:
                if i == 0 or i == 8:
                    e.raw("s_wait_dscnt 0x10")
                if st == 7 and i == 8:
                    e.raw("s_barrier_signal -1")
                    if is_u0:
                        emit_cluster_sync_signal(e, f"{lbl}_csig")
            if st == 5 and i == 8:
                e.raw("s_wait_tensorcnt 0x0")
                e.raw("s_barrier_signal -1")
            elif st == 6 and i == 8:
                e.raw("s_barrier_wait -1")
            e.wmma(V_O(m, d), V_VBUF(cur_buf, d), V_P(m, pk), V_O(m, d))
            _emit_v3_slot_ops(e, pl.ops[st * 16 + i])

    # --- Emit QK (slots 128..255): Continuous 1-DS/slot ring, ZERO QK barrier, ZERO s_wait_dscnt 0x0! ---
    for st in range(8):
        cur_buf = st & 1
        g = g_order[st]
        n0, n1 = 2 * g, 2 * g + 1
        m_seq = [0, 1]
        for i in range(16):
            if wait_mode == "w16":
                if i == 0:
                    e.raw("s_wait_dscnt 0x08")
            else:
                if i == 0 or i == 8:
                    e.raw("s_wait_dscnt 0x10")
            if st == 1 and i == 0:
                e.raw("s_barrier_wait -1")
                if is_u0:
                    emit_cluster_sync_wait(e, f"{lbl}_cwait")
            kc  = i // 4
            m   = m_seq[(i >> 1) & 1]
            sub = i & 1
            n = n0 if sub == 0 else n1
            e.wmma(V_S(m, n), V_KBUF(cur_buf, sub, kc), V_Q(m, kc), None if kc == 0 else V_S(m, n))
            _emit_v3_slot_ops(e, pl.ops[128 + st * 16 + i])


def emit_steady_exit_drain_common(e: AsmEmitter) -> None:
    """ONE unified dynamic-stage exit drain (~0.8 KB vs 16.4 KB in v3.5!). Input: S_SUB_STAGE = curr_stage."""
    e.comment("=== Unified Dynamic-Stage Steady 1-Step Exit Drain ===")
    e.raw("s_wait_dscnt 0x0")
    emit_wsm_set(e, 0)
    e.reset_msb(0x00)
    emit_restore_4wave_steady_tdm(e, ".L_ex_rest")

    emit_rowmax_tile(e, 1, 14, first=False)
    emit_rowmax_tile(e, 1, 15, first=False)
    emit_rowmax_tile(e, 0, 6, first=False)
    emit_rowmax_tile(e, 0, 7, first=False)
    emit_rowmax_tile(e, 1, 6, first=False)
    emit_rowmax_tile(e, 1, 7, first=False)
    emit_softmax_update_state_cold(e, is_first_tile=False)

    e.raw(f"s_xor_b32 s{S_SUB_STAGE}, s{S_SUB_STAGE}, 1")  # nxt_stage
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 1")
    e.raw("s_branch .L_sub_cold_pv_nosoft")
    e.label(".L_cpv_ret_1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 2")
    e.raw("s_branch .L_sub_softmax_exp_pack")
    e.label(".L_sxp_ret_2")

    e.raw("s_wait_tensorcnt 0x0")
    emit_cluster_or_wg_barrier(e, ".L_ex_barA", allow_cluster_sync=False)
    emit_tdm_issue_pair_dyn(e, False, S_SUB_STAGE, ".L_ex_vprefA")
    emit_advance_tile(e)
    e.raw("s_branch .L_enter_right_masked")


# ---------------------------------------------------------------------------
# Full M128xN256 occ=1 hc4 Mainloop Assembly
# ---------------------------------------------------------------------------

def build_mainloop_asm(wait_mode: str = "w32") -> str:
    e = AsmEmitter()
    # CK compiles qr_tdm_sched TUs with -amdgpu-expert-scheduling-mode (WSM=2 at kernel entry).
    # Drop to hardware-tracked WSM=0 before the prologue so non-steady code has zero RAW hazards.
    emit_wsm_set(e, 0)
    e.reset_msb(0x00)

    e.comment("==================================================================")
    e.comment("Prologue: Overlapped Q + K0 + V0 TDM, compute addrs, zero O, load Q_reg")
    e.comment("==================================================================")
    e.raw(f"s_mov_b32 s{S_BR_ADDR}, %[br]")
    e.raw(f"s_mov_b32 s{S_PERM_LO}, 0x76543210")
    e.raw(f"s_mov_b32 s{S_PERM_HI}, 0xfedcba98")
    e.raw(f"s_mov_b32 s{S_NEG_INF}, 0xFF800000")
    e.raw(f"s_mov_b32 s{S_ONE_F32}, 0x3F800000")

    e.raw(f"v_and_b32 v{V_LANE}, 31, %[tid]")
    e.raw(f"v_lshrrev_b32 v{V_WAVE_ID}, 5, %[tid]")
    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_WAVE_ID}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw(f"s_cselect_b32 s{S_IS_WAVE0}, 1, 0")

    # Wave 0 prefetches 64 KiB of the hot kernel text into L1 I-cache once per WG.
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw("s_cbranch_scc1 .L_skip_ipref")
    e.raw(f"s_mov_b32 s{S_TMP2}, m0")
    e.raw("s_mov_b32 m0, 0")
    e.raw(f"s_get_pc_i64 s[{S_TMP0}:{S_TMP1}]")
    for ip_off in range(0, 0x10000, 0x1000):
        e.raw(f"s_prefetch_inst s[{S_TMP0}:{S_TMP1}], 0x{ip_off:x}, m0, 31")
    e.raw(f"s_mov_b32 m0, s{S_TMP2}")
    e.label(".L_skip_ipref")
    e.set_msb_quad(0)

    e.raw(f"v_mov_b32 v{V_TMP0}, s{S_BR_ADDR}")
    br_buf = V_S(0, 0)
    e.ds_load_b128(br_buf + 0,  V_TMP0, BR_K_G0)
    e.ds_load_b128(br_buf + 4,  V_TMP0, BR_K_G1)
    e.ds_load_b128(br_buf + 8,  V_TMP0, BR_K_G1 + 16)
    e.ds_load_b128(br_buf + 12, V_TMP0, BR_V_G0)
    e.ds_load_b128(br_buf + 16, V_TMP0, BR_V_G1)
    e.ds_load_b128(br_buf + 20, V_TMP0, BR_V_G1 + 16)
    e.ds_load_b128(br_buf + 24, V_TMP0, 128)
    e.ds_load_b128(br_buf + 28, V_TMP0, 144)
    e.ds_load_b128(br_buf + 32, V_TMP0, 160)
    e.ds_load_b128(br_buf + 36, V_TMP0, 176)
    e.ds_load_b128(br_buf + 40, V_TMP0, BR_Q_G0)
    e.ds_load_b128(br_buf + 44, V_TMP0, BR_Q_G1)
    e.ds_load_b128(br_buf + 48, V_TMP0, BR_Q_G1 + 16)
    e.raw("s_wait_dscnt 0x0")

    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_K_G0 + i}, v{br_buf + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + i}, v{br_buf + 4 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_K_G1 + 4 + i}, v{br_buf + 8 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{br_buf + 40 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{br_buf + 44 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + 4 + i}, v{br_buf + 48 + i}")

    e.raw(f"v_readfirstlane_b32 s{S_K_STEP_LO}, v{br_buf + 24}")
    e.raw(f"v_readfirstlane_b32 s{S_K_STEP_HI}, v{br_buf + 25}")
    e.raw(f"v_readfirstlane_b32 s{S_V_STEP_LO}, v{br_buf + 26}")
    e.raw(f"v_readfirstlane_b32 s{S_V_STEP_HI}, v{br_buf + 27}")

    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{br_buf + 28}")       # k_start
    e.raw(f"v_readfirstlane_b32 s{S_NUM_TILES}, v{br_buf + 29}")  # num_tiles
    e.raw(f"v_readfirstlane_b32 s{S_NUM_LEFT}, v{br_buf + 30}")   # num_left
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{br_buf + 31}")       # num_steady
    e.raw(f"s_add_co_i32 s{S_STEADY_END}, s{S_NUM_LEFT}, s{S_TMP1}")

    e.raw(f"v_readfirstlane_b32 s{S_SEQLEN_K}, v{br_buf + 32}")
    e.raw(f"v_readfirstlane_b32 s{S_TMP1}, v{br_buf + 33}")       # q_origin
    e.raw(f"v_readfirstlane_b32 s{S_TMP2}, v{br_buf + 34}")       # left_mask_off
    e.raw(f"v_readfirstlane_b32 s{S_TMP3}, v{br_buf + 35}")       # right_mask_off

    e.raw(f"v_readfirstlane_b32 s{S_SCALE}, v{br_buf + 36}")
    e.raw(f"s_mov_b32 s{S_SCALE_HI}, s{S_SCALE}")
    e.raw(f"v_readfirstlane_b32 s{S_SMEM_BASE}, v{br_buf + 37}")
    e.raw(f"v_readfirstlane_b32 s{S_CSYNC_MASK}, v{br_buf + 38}")
    e.raw(f"s_xor_b32 s{S_NEG_SCALE}, s{S_SCALE}, 0x80000000")

    e.raw(f"s_sub_co_i32 s{S_K_REM}, s{S_SEQLEN_K}, s{S_TMP0}")
    e.raw(f"s_mov_b32 s{S_V_REM}, s{S_K_REM}")
    e.raw(f"s_lshr_b32 s{S_MY_STEP2_LO}, s{S_K_REM}, 8")          # full_256_tiles
    e.raw(f"s_sub_co_i32 s{S_MY_STEP2_LO}, s{S_MY_STEP2_LO}, 2")
    e.raw(f"s_sub_co_i32 s{S_STEADY_LIM}, s{S_STEADY_END}, 1")
    e.raw(f"s_min_i32 s{S_STEADY_LIM}, s{S_STEADY_LIM}, s{S_MY_STEP2_LO}")

    e.raw(f"s_mov_b32 s{S_K_TILE_LO}, s{S_TMP0}")
    e.raw(f"s_add_co_u32 s{S_K_TILE_HI}, s{S_TMP0}, 128")

    # Overlapped Q TDM (-> K2) + K0 TDM (-> K0..K1) + V0 TDM (-> V0..V1)
    e.raw(f"s_cmp_eq_u32 s{S_IS_WAVE0}, 0")
    e.raw("s_cbranch_scc1 .L_skip_q_tdm")
    e.raw(f"tensor_load_to_lds s[{S_V_G0}:{S_V_G0+3}], s[{S_V_G1}:{S_V_G1+7}]")
    e.label(".L_skip_q_tdm")
    emit_tdm_issue_pair(e, True, 0, 1, ".L_prime_k0")
    for i in range(4):
        e.raw(f"v_readfirstlane_b32 s{S_V_G0 + i}, v{br_buf + 12 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + i}, v{br_buf + 16 + i}")
        e.raw(f"v_readfirstlane_b32 s{S_V_G1 + 4 + i}, v{br_buf + 20 + i}")
    emit_tdm_issue_pair(e, False, 0, 1, ".L_prime_v0")

    e.raw(f"v_and_b32 v{V_TMP0}, 15, v{V_LANE}")               # row = lane & 15
    e.raw(f"v_lshrrev_b32 v{V_TMP1}, 4, v{V_LANE}")            # half = lane >> 4
    e.raw(f"v_lshlrev_b32 v{V_TMP3}, 3, v{V_TMP1}")            # half * 8
    e.v_mov_v(V_HALF_BIT, V_TMP3)
    e.set_msb_quad(0)
    e.raw(f"v_lshlrev_b32 v{V_TMP2}, 5, v{V_WAVE_ID}")         # wave * 32
    e.raw(f"v_add_nc_u32 v{V_TMP2}, v{V_TMP2}, v{V_TMP0}")     # wave*32 + row
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_TMP1}, v{V_TMP2}")     # q_row_0
    e.raw(f"v_add_nc_u32 v{V_TMP4}, 16, v{V_TMP3}")            # q_row_1
    e.v_mov_v(V_Q_ROW0, V_TMP3)
    e.v_mov_v(V_Q_ROW1, V_TMP4)

    e.set_msb_quad(0)
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP2}, v{V_TMP3}")
    e.raw(f"v_max_i32 v{V_TMP5}, 0, v{V_TMP5}")
    e.v_mov_v(V_K_LO0, V_TMP5)
    e.set_msb_quad(0)
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP2}, v{V_TMP4}")
    e.raw(f"v_max_i32 v{V_TMP5}, 0, v{V_TMP5}")
    e.v_mov_v(V_K_LO1, V_TMP5)
    e.set_msb_quad(0)
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_SEQLEN_K}, 1")
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP3}, v{V_TMP3}")
    e.raw(f"v_min_i32 v{V_TMP5}, s{S_TMP0}, v{V_TMP5}")
    e.v_mov_v(V_K_HI0, V_TMP5)
    e.set_msb_quad(0)
    e.raw(f"v_add_nc_u32 v{V_TMP5}, s{S_TMP3}, v{V_TMP4}")
    e.raw(f"v_min_i32 v{V_TMP5}, s{S_TMP0}, v{V_TMP5}")
    e.v_mov_v(V_K_HI1, V_TMP5)
    e.set_msb_quad(0)

    e.raw(f"v_mul_lo_u32 v{V_TMP3}, v{V_TMP0}, {K_STRIDE_BYTES}")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 4, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_SMEM_BASE}, v{V_TMP3}")
    for i in range(4):
        if LDS_K[i] == 0:
            e.raw(f"v_mov_b32 v{br_buf + i}, v{V_TMP3}")
        else:
            e.raw(f"v_add_nc_u32 v{br_buf + i}, {LDS_K[i]}, v{V_TMP3}")

    e.raw(f"v_and_b32 v{V_TMP3}, 7, v{V_LANE}")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 3, v{V_TMP3}")
    e.raw(f"v_mul_lo_u32 v{V_TMP3}, v{V_TMP3}, {V_STRIDE_BYTES}")
    e.raw(f"v_bfe_u32 v{V_TMP4}, v{V_LANE}, 3, 1")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP4}, 4, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_SMEM_BASE}, v{V_TMP3}")
    for i in range(4):
        e.raw(f"v_add_nc_u32 v{V_V_ADDR_B(0, i)}, {LDS_V[i]}, v{V_TMP3}")

    e.raw(f"v_readfirstlane_b32 s{S_TMP0}, v{V_WAVE_ID}")
    e.raw(f"s_bitcmp1_b32 s{S_TMP0}, 0")
    e.raw("s_cbranch_scc0 .L_even_wave_lds")
    e.raw(f"s_mov_b32 s{S_TMP0}, s{S_K_TILE_LO}")
    e.raw(f"s_mov_b32 s{S_K_TILE_LO}, s{S_K_TILE_HI}")
    e.raw(f"s_mov_b32 s{S_K_TILE_HI}, s{S_TMP0}")
    for a, b in (
        (br_buf + 0, br_buf + 1),
        (br_buf + 2, br_buf + 3),
        (V_V_ADDR_B(0, 0), V_V_ADDR_B(0, 1)),
        (V_V_ADDR_B(0, 2), V_V_ADDR_B(0, 3)),
    ):
        e.raw(f"v_mov_b32 v{V_TMP3}, v{a}")
        e.raw(f"v_mov_b32 v{a}, v{b}")
        e.raw(f"v_mov_b32 v{b}, v{V_TMP3}")
    e.label(".L_even_wave_lds")
    e.set_msb_quad(0)

    for b in (0, 1, 2, 3):
        for i in range(4):
            e.v_mov_v(V_K_ADDR_B(b, i), br_buf + i)
    for b in (1, 2, 3):
        for i in range(4):
            e.v_mov_v(V_V_ADDR_B(b, i), V_V_ADDR_B(0, i))

    e.set_msb_quad(0)
    e.raw(f"v_mul_lo_u32 v{V_TMP3}, v{V_TMP2}, {K_STRIDE_BYTES}")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 4, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_SMEM_BASE}, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, {LDS_K[2]}, v{V_TMP3}")
    for b in (1, 2, 3):
        e.v_mov_v(V_RTMP(b, 0), V_TMP3)

    # Hide O_acc zeroing + state init underneath in-flight Q + K0 + V0 TDMs!
    for b in range(4):
        m, hd = b // 2, b & 1
        e.set_msb_quad(b)
        e.raw(f"v_mov_b32 v{V_RSC_B(b) & 255}, s{S_ONE_F32}")
        e.raw(f"v_mov_b32 v{(V_RSC_B(b) + 1) & 255}, s{S_ONE_F32}")
        for d_loc in range(4):
            base = V_O(m, hd * 4 + d_loc)
            for i in range(8):
                e.v_mov_imm(base + i, "0")
    e.set_msb_quad(0)
    e.raw(f"v_mov_b32 v{V_M0 & 255}, s{S_NEG_INF}")
    e.raw(f"v_mov_b32 v{V_L0 & 255}, 0")
    e.set_msb_quad(2)
    e.raw(f"v_mov_b32 v{V_M1 & 255}, s{S_NEG_INF}")
    e.raw(f"v_mov_b32 v{V_L1 & 255}, 0")
    e.set_msb_quad(0)
    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 0")

    # Single overlapped wait for Q + K0 + V0 TDMs!
    emit_wave0_wait_tensorcnt(e, 0, ".L_pro_wt_qkv0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    e.set_msb_quad(0)
    for kc in range(2):
        dst = V_Q(0, kc)
        e.ds_load_b128(dst,     V_TMP3, kc * 64)
        e.ds_load_b128(dst + 4, V_TMP3, kc * 64 + 32)
    e.set_msb_quad(1)
    for kc in range(2, 4):
        dst = V_Q(0, kc)
        e.ds_load_b128(dst,     V_RTMP(1, 0), kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(1, 0), kc * 64 + 32)
    e.set_msb_quad(2)
    m1_off = 16 * K_STRIDE_BYTES
    for kc in range(2):
        dst = V_Q(1, kc)
        e.ds_load_b128(dst,     V_RTMP(2, 0), m1_off + kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(2, 0), m1_off + kc * 64 + 32)
    e.set_msb_quad(3)
    for kc in range(2, 4):
        dst = V_Q(1, kc)
        e.ds_load_b128(dst,     V_RTMP(3, 0), m1_off + kc * 64)
        e.ds_load_b128(dst + 4, V_RTMP(3, 0), m1_off + kc * 64 + 32)

    # Ensure every peer in the hc4 cluster finished reading Q from K2 before multicast prime_k1 overwrites K2!
    emit_cluster_or_wg_barrier(e, ".L_pro_bar0", allow_cluster_sync=True)

    e.raw(f"s_cmp_gt_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc0 .L_skip_prime_t1")
    emit_tdm_issue_pair(e, True,  2, 3, ".L_prime_k1")
    # Defer V(1) to bridge if entering steady loop directly at t=1 (S_NUM_LEFT <= 1 && 1 < S_STEADY_LIM)!
    e.raw(f"s_cmp_le_i32 s{S_NUM_LEFT}, 1")
    e.raw("s_cbranch_scc0 .L_do_prime_v1")
    e.raw(f"s_cmp_gt_i32 s{S_STEADY_LIM}, 1")
    e.raw("s_cbranch_scc1 .L_skip_prime_t1")
    e.label(".L_do_prime_v1")
    emit_tdm_issue_pair(e, False, 2, 3, ".L_prime_v1")
    e.label(".L_skip_prime_t1")

    # Tile t = 0
    e.comment("==================================================================")
    e.comment("Tile t = 0 (Stage 0): QK(0) + Softmax(0) -> P[128]")
    e.comment("==================================================================")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_cold_qk")
    e.label(".L_cqk_ret_0")
    e.raw(f"s_mov_b32 s{S_MASK_RET}, 0")
    e.raw(f"s_cmp_gt_i32 s{S_NUM_LEFT}, 0")
    e.raw("s_cbranch_scc1 .L_shared_mask_rowmax")
    e.raw(f"s_cmp_eq_i32 s{S_STEADY_END}, 0")
    e.raw("s_cbranch_scc1 .L_shared_mask_rowmax")
    e.raw("s_branch .L_sub_rowmax_only")
    e.label(".L_mask_ret_0")
    e.label(".L_t0_soft")
    emit_softmax_update_state_cold(e, is_first_tile=True)
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 0")
    e.raw("s_branch .L_sub_softmax_exp_pack")
    e.label(".L_sxp_ret_0")

    e.raw(f"s_mov_b32 s{S_TILE_IDX}, 1")
    e.raw(f"s_add_co_u32 s{S_K_TILE_LO}, s{S_K_TILE_LO}, 256")
    e.raw(f"s_add_co_u32 s{S_K_TILE_HI}, s{S_K_TILE_HI}, 256")

    e.raw(f"s_cmp_eq_i32 s{S_NUM_TILES}, 1")
    e.raw("s_cbranch_scc1 .L_epilogue_stage0")

    emit_cluster_or_wg_barrier(e, ".L_t0_endbar", allow_cluster_sync=False)

    # Segment 1 & 3: Unified Single-Copy Masked Loop
    e.raw(f"s_mov_b32 s{S_PHASE_TAG}, 0")
    e.raw(f"s_mov_b32 s{S_LOOP_END}, s{S_NUM_LEFT}")
    e.label(".L_masked_loop")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_LOOP_END}")
    e.raw("s_cbranch_scc0 .L_masked_loop_exit")
    emit_unified_masked_step(e)
    e.raw("s_branch .L_masked_loop")

    e.label(".L_masked_loop_exit")
    e.raw(f"s_cmp_eq_u32 s{S_PHASE_TAG}, 0")
    e.raw("s_cbranch_scc0 .L_epilogue_dispatch")

    # Segment 2: High-IPC v3 Steady Loop
    e.label(".L_steady_entry")
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc0 .L_enter_right_masked")

    # Unified Dynamic-Stage Bridge (ONE copy!)
    emit_cluster_or_wg_barrier(e, ".L_br_prebar", allow_cluster_sync=True)
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TILE_IDX}, 1")
    e.raw(f"s_xor_b32 s{S_TMP2}, s{S_SUB_STAGE}, 1")  # nxt_stage = v_prev_stage
    emit_tdm_issue_pair_dyn(e, True,  S_TMP2,      ".L_br_k1")
    emit_tdm_issue_pair_dyn(e, False, S_SUB_STAGE, ".L_br_vcur")
    # Load bridge K_ADDR[curr_stage, 0..1] -> V_RTMP(b, 3..4) and V_ADDR[nxt_stage, 0] -> V_RTMP(b, 2)
    e.raw(f"s_cmp_eq_u32 s{S_SUB_STAGE}, 0")
    e.raw("s_cbranch_scc0 .L_br_addr_s1")
    for b in range(4):
        e.set_msb_quad(b)
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR_B(b, 0))
        e.v_mov_v(V_RTMP(b, 4), V_K_ADDR_B(b, 1))
        e.v_mov_v(V_RTMP(b, 2), V_V_ADDR_B(b, 3 if b < 2 else 2))
    e.raw("s_branch .L_br_addr_done")
    e.label(".L_br_addr_s1")
    for b in range(4):
        e.set_msb_quad(b)
        e.v_mov_v(V_RTMP(b, 3), V_K_ADDR_B(b, 2))
        e.v_mov_v(V_RTMP(b, 4), V_K_ADDR_B(b, 3))
        e.v_mov_v(V_RTMP(b, 2), V_V_ADDR_B(b, 1 if b < 2 else 0))
    e.label(".L_br_addr_done")
    emit_setup_4wave_steady_tdm(e, ".L_br_4w")
    emit_wsm_set(e, 2)
    emit_steady_bridge_qk_dyn(e)
    e.raw(f"s_bitcmp1_b32 s{S_TILE_IDX}, 0")
    e.raw("s_cbranch_scc1 .L_steady_u1")
    e.raw("s_branch .L_steady_u0")

    e.label(".L_steady_u0")
    emit_steady_u_step(e, v_stage=1, k_stage=1, lbl=".L_st_u0", is_u0=True, wait_mode=wait_mode)
    emit_advance_tile(e)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc0 .L_steady_exit_s1")

    e.label(".L_steady_u1")
    emit_steady_u_step(e, v_stage=0, k_stage=0, lbl=".L_st_u1", is_u0=False, wait_mode=wait_mode)
    emit_advance_tile(e)
    e.raw(f"s_cmp_lt_i32 s{S_TILE_IDX}, s{S_STEADY_LIM}")
    e.raw("s_cbranch_scc0 .L_steady_exit_s0")
    e.raw("s_branch .L_steady_u0")

    e.label(".L_steady_exit_s0")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 0")
    e.raw("s_branch .L_steady_exit_common")

    e.label(".L_steady_exit_s1")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 1")
    e.label(".L_steady_exit_common")
    emit_steady_exit_drain_common(e)

    e.label(".L_enter_right_masked")
    e.raw(f"s_mov_b32 s{S_PHASE_TAG}, 1")
    e.raw(f"s_mov_b32 s{S_LOOP_END}, s{S_NUM_TILES}")
    e.raw("s_branch .L_masked_loop")

    # Shared Out-of-Line Cold Subroutines (each emitted ONCE!)
    e.label(".L_sub_cold_qk")
    emit_qk_phase_cold_dyn(e)
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_cqk_ret_0")
    e.raw("s_branch .L_cqk_ret_1")

    e.label(".L_sub_cold_pv_nosoft")
    emit_pv_with_softmax_cold_dyn(e, do_softmax=False, lbl=".L_cpv0")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_cpv_ret_0")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 1")
    e.raw("s_cbranch_scc1 .L_cpv_ret_1")
    e.raw("s_branch .L_epilogue_norm")

    e.label(".L_sub_softmax_exp_pack")
    emit_softmax_exp_pack_standalone(e)
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 0")
    e.raw("s_cbranch_scc1 .L_sxp_ret_0")
    e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, 1")
    e.raw("s_cbranch_scc1 .L_sxp_ret_1")
    e.raw("s_branch .L_sxp_ret_2")

    e.label(".L_sub_rowmax_only")
    for m in range(2):
        for h in range(2):
            for n_loc in range(8):
                emit_rowmax_tile(e, m, h * 8 + n_loc, first=(n_loc == 0))
    e.raw(f"s_cmp_eq_u32 s{S_MASK_RET}, 0")
    e.raw("s_cbranch_scc1 .L_mask_ret_0")
    e.raw("s_branch .L_mask_ret_1")

    e.label(".L_shared_mask_rowmax")
    emit_apply_mask_and_rowmax(e)
    e.raw(f"s_cmp_eq_u32 s{S_MASK_RET}, 0")
    e.raw("s_cbranch_scc1 .L_mask_ret_0")
    e.raw("s_branch .L_mask_ret_1")

    # Epilogue
    e.label(".L_epilogue_dispatch")
    emit_o_rescale_all(e)
    e.raw(f"s_sub_co_i32 s{S_TMP0}, s{S_NUM_TILES}, 1")
    e.raw(f"s_and_b32 s{S_SUB_STAGE}, s{S_TMP0}, 1")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 2")
    e.raw("s_branch .L_sub_cold_pv_nosoft")

    e.label(".L_epilogue_stage0")
    e.raw(f"s_mov_b32 s{S_SUB_STAGE}, 0")
    e.raw(f"s_mov_b32 s{S_SUB_RET}, 2")
    e.raw("s_branch .L_sub_cold_pv_nosoft")

    e.label(".L_epilogue_norm")
    e.comment("=== Normalize O_acc *= 1/l (exact FP32) and stage O(BF16) + m/l to LDS ===")
    for b, vl, t0, t1 in [(0, V_L0, V_TMP0, V_TMP1), (2, V_L1, V_B2_TMP0, V_B2_TMP1)]:
        e.set_msb_quad(b)
        inv_r = V_RSC_B(b)
        e.raw(f"v_rcp_f32 v{t0 & 255}, v{vl & 255}")
        e.raw(f"v_fma_f32 v{t1 & 255}, -v{vl & 255}, v{t0 & 255}, s{S_ONE_F32}")
        e.raw(f"v_fma_f32 v{inv_r & 255}, v{t0 & 255}, v{t1 & 255}, v{t0 & 255}")
        e.raw(f"v_cmp_eq_f32_e32 vcc_lo, 0, v{vl & 255}")
        e.raw(f"v_cndmask_b32_e64 v{inv_r & 255}, v{inv_r & 255}, 0, vcc_lo")
        e.v_mov_v(inv_r + 1, inv_r)
    for b_src, b_dst in [(0, 1), (2, 3)]:
        e.v_mov_v(V_RSC_B(b_dst),     V_RSC_B(b_src))
        e.v_mov_v(V_RSC_B(b_dst) + 1, V_RSC_B(b_src))

    emit_o_rescale_all(e)

    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")

    e.set_msb_quad(0)
    e.raw(f"v_and_b32 v{V_TMP0}, 15, v{V_LANE}")
    e.raw(f"v_lshrrev_b32 v{V_TMP1}, 4, v{V_LANE}")
    e.raw(f"v_lshlrev_b32 v{V_TMP2}, 5, v{V_WAVE_ID}")
    e.raw(f"v_add_nc_u32 v{V_TMP2}, v{V_TMP2}, v{V_TMP0}")
    e.raw(f"v_lshlrev_b32 v{V_TMP3}, 8, v{V_TMP2}")
    e.raw(f"v_lshl_add_u32 v{V_TMP3}, v{V_TMP1}, 4, v{V_TMP3}")
    e.raw(f"v_add_nc_u32 v{V_TMP3}, s{S_SMEM_BASE}, v{V_TMP3}")
    for b in (1, 2, 3):
        e.v_mov_v(V_RTMP(b, 0), V_TMP3)

    for b in range(4):
        m, hd = b // 2, b & 1
        m_off = m * 16 * 256
        addr_r = V_TMP3 if b == 0 else V_RTMP(b, 0)
        e.set_msb_quad(b)
        for d_loc in range(4):
            d = hd * 4 + d_loc
            o_base = V_O(m, d)
            p_tmp = V_P(m, hd * 4 + d_loc)
            for j in range(4):
                e.v_cvt_pk_bf16(p_tmp + j, o_base + 2 * j, o_base + 2 * j + 1)
            e.ds_store_b128(addr_r, p_tmp, m_off + d * 32)

    e.set_msb_quad(0)
    e.raw(f"v_lshlrev_b32 v{V_TMP0}, 2, v{V_TMP2}")
    e.raw(f"v_add_nc_u32 v{V_TMP0}, s{S_BR_ADDR}, v{V_TMP0}")
    e.raw(f"v_add_nc_u32 v{V_TMP0}, {BR_ML_OUT}, v{V_TMP0}")
    e.ds_store_b32(V_TMP0, V_M0, 0)
    e.ds_store_b32(V_TMP0, V_M1, 64)
    e.ds_store_b32(V_TMP0, V_L0, 512)
    e.ds_store_b32(V_TMP0, V_L1, 576)

    e.raw("s_wait_dscnt 0x0")
    e.raw("s_barrier_signal -1")
    e.raw("s_barrier_wait -1")
    e.reset_msb(0x00)
    return "\n".join(e.lines)


def _audit_steady_stats(asm_body: str) -> None:
    lines = asm_body.splitlines()
    u0_i = next(i for i, l in enumerate(lines) if l.strip() == ".L_steady_u0:")
    u1_i = next(i for i, l in enumerate(lines) if l.strip() == ".L_steady_u1:")
    u0 = [l.strip() for l in lines[u0_i:u1_i] if l.strip() and not l.strip().startswith("//") and not l.strip().endswith(":")]
    n_wmma = sum(1 for l in u0 if l.startswith("v_wmma_"))
    n_msb  = sum(1 for l in u0 if l.startswith("s_set_vgpr_msb"))
    n_ds   = sum(1 for l in u0 if l.startswith("ds_load"))
    n_exp  = sum(1 for l in u0 if l.startswith("v_exp_f32"))
    n_fma  = sum(1 for l in u0 if l.startswith("v_pk_fma_f32"))
    n_add  = sum(1 for l in u0 if l.startswith("v_pk_add_f32"))
    n_cvt  = sum(1 for l in u0 if l.startswith("v_cvt_pk_bf16"))
    n_max  = sum(1 for l in u0 if l.startswith("v_max3_num") or l.startswith("v_max_num"))
    n_mul  = sum(1 for l in u0 if l.startswith("v_pk_mul_f32"))
    print(
        f"Steady u0 audit: total={len(u0)} inst ({len(u0)/n_wmma:.2f}/WMMA) | "
        f"wmma={n_wmma} msb={n_msb} ({n_msb/n_wmma:.2f}/WMMA) ds={n_ds} "
        f"exp={n_exp} fma={n_fma} add={n_add} cvt={n_cvt} max={n_max} mul={n_mul}"
    )
    # Per-slot VALU & EXP histogram
    slots, cur = [], []
    for ln in u0:
        if ln.startswith("v_wmma_"):
            if cur: slots.append(cur)
            cur = [ln]
        elif cur:
            cur.append(ln)
    if cur: slots.append(cur)
    vs = [sum(1 for x in s if x.startswith("v_") and not x.startswith("v_wmma_")) for s in slots]
    es = [sum(1 for x in s if x.startswith("v_exp_f32")) for s in slots]
    wmma_to_exp = 0
    exp_to_exp = 0
    prev_v = ""
    for ln in u0:
        if ln.startswith("s_set_vgpr_msb") or ln.startswith("s_"):
            continue
        if ln.startswith("v_exp_f32"):
            if prev_v.startswith("v_wmma_"): wmma_to_exp += 1
            if prev_v.startswith("v_exp_f32"): exp_to_exp += 1
        if ln.startswith("v_") or ln.startswith("ds_"): prev_v = ln
    print(f"  valu/slot hist ({len(slots)} slots): { {k: vs.count(k) for k in sorted(set(vs))} }")
    print(f"  exp/slot  hist ({len(slots)} slots): { {k: es.count(k) for k in sorted(set(es))} }")
    print(f"  EXP ordering audit: wmma->exp={wmma_to_exp}, exp->exp={exp_to_exp}")


def _uniquify_asm_labels(asm_body: str) -> str:
    """Append Clang inline-asm unique counter `%=` to every `.L_*` label."""
    out = re.sub(r"(\.L_[A-Za-z0-9_]+)", r"\1_%=", asm_body)
    # Verify no stray unescaped '%' tokens exist outside %[br], %[tid], and %=.
    for idx, line in enumerate(out.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        cleaned = (
            stripped.replace("%[br]", "")
            .replace("%[tid]", "")
            .replace("%=", "")
        )
        assert "%" not in cleaned, f"Unexpected '%' token at ASM line {idx}: {stripped}"
    return out


def render_header(wait_mode: str = "w16", quiet: bool = False) -> str:
    asm_body = build_mainloop_asm(wait_mode=wait_mode)
    if not quiet:
        _audit_steady_stats(asm_body)
    asm_body = _uniquify_asm_labels(asm_body)
    asm_cpp_lines = []
    for line in asm_body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            asm_cpp_lines.append(f"        {stripped}")
        else:
            asm_cpp_lines.append(f'        "{stripped}\\n\\t"')

    vgpr_clobbers = [f'"v{i}"' for i in range(16, 256)]
    sgpr_clobbers = [f'"s{i}"' for i in ALL_CLOBBERED_SGPRS]
    all_clobbers = vgpr_clobbers + sgpr_clobbers + ['"vcc"', '"scc"', '"memory"']
    clobber_rows = []
    for i in range(0, len(all_clobbers), 12):
        clobber_rows.append("        " + ", ".join(all_clobbers[i : i + 12]))
    clobber_str = ",\n".join(clobber_rows)

    return f"""// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// AUTO-GENERATED by gen_qr_tdm_m128n256_asm.py (--wait-mode={wait_mode}) -- DO NOT HAND-EDIT

#pragma once

#include "ck_tile/core/config.hpp"

#include <cstdint>

namespace ck_tile {{
namespace detail {{
namespace qr_tdm_m128n256_asm {{

inline constexpr std::uint32_t kKStrideElems   = {K_STRIDE_ELEMS}u;
inline constexpr std::uint32_t kVStrideElems   = {V_STRIDE_ELEMS}u;
inline constexpr std::uint32_t kKHalfBytes     = {K_HALF_BYTES}u;
inline constexpr std::uint32_t kVHalfBytes     = {V_HALF_BYTES}u;
inline constexpr std::uint32_t kLdsK0          = {LDS_K[0]}u;
inline constexpr std::uint32_t kLdsK1          = {LDS_K[1]}u;
inline constexpr std::uint32_t kLdsK2          = {LDS_K[2]}u;
inline constexpr std::uint32_t kLdsK3          = {LDS_K[3]}u;
inline constexpr std::uint32_t kLdsV0          = {LDS_V[0]}u;
inline constexpr std::uint32_t kLdsV1          = {LDS_V[1]}u;
inline constexpr std::uint32_t kLdsV2          = {LDS_V[2]}u;
inline constexpr std::uint32_t kLdsV3          = {LDS_V[3]}u;
inline constexpr std::uint32_t kLdsBridge      = {LDS_BRIDGE}u;
inline constexpr std::uint32_t kLdsBridgeBytes = {LDS_TOTAL - LDS_BRIDGE}u;
inline constexpr std::uint32_t kLdsTotalBytes  = {LDS_TOTAL}u;
inline constexpr std::uint32_t kBridgeMlOut    = {BR_ML_OUT}u;

// Build a 2D 16-bit (BF16) gfx125 TDM descriptor into 12 uint32_t words (g0[0..3], g1[0..7]).
CK_TILE_DEVICE void write_tdm_2d_bf16(std::uint32_t* dst,
                                      std::uint32_t lds_addr,
                                      std::uint64_t global_addr,
                                      std::uint32_t tensor_dim0,
                                      std::uint32_t tensor_dim1,
                                      std::uint16_t tile_dim0,
                                      std::uint16_t tile_dim1,
                                      std::uint64_t row_stride_elems,
                                      std::uint16_t wg_mask,
                                      std::uint32_t pad_interval,
                                      std::uint32_t pad_amount)
{{
    // Group 0
    dst[0] = 1u; // count = 1
    dst[1] = lds_addr;
    dst[2] = static_cast<std::uint32_t>(global_addr & 0xFFFFFFFFu);
    dst[3] = static_cast<std::uint32_t>((global_addr >> 32) & 0x1FFFFFFu) | (2u << 30);
    // Group 1
    dst[4] = static_cast<std::uint32_t>(wg_mask) | (1u << 16) | (1u << 20) |
             ((pad_interval & 7u) << 22) | ((pad_amount & 0x7Fu) << 25);
    dst[5]  = (tensor_dim0 & 0xFFFFu) << 16;
    dst[6]  = ((tensor_dim0 >> 16) & 0xFFFFu) | ((tensor_dim1 & 0xFFFFu) << 16);
    dst[7]  = ((tensor_dim1 >> 16) & 0xFFFFu) | (static_cast<std::uint32_t>(tile_dim0) << 16);
    dst[8]  = static_cast<std::uint32_t>(tile_dim1);
    dst[9]  = static_cast<std::uint32_t>(row_stride_elems & 0xFFFFFFFFu);
    dst[10] = static_cast<std::uint32_t>((row_stride_elems >> 32) & 0xFFFFu);
    dst[11] = 0u;
}}

CK_TILE_DEVICE void run_m128n256_asm_mainloop(std::uint32_t bridge_lds_addr, std::uint32_t tid)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
#endif
    // clang-format off
    asm volatile(
{chr(10).join(asm_cpp_lines)}
        :
        : [br] "s"(bridge_lds_addr), [tid] "v"(tid)
        :
{clobber_str}
    );
    // clang-format on
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#else
    (void)bridge_lds_addr;
    (void)tid;
#endif
}}

using f32x4_t = float __attribute__((ext_vector_type(4)));

// Cold pure-C++ block placed after the hot s_endpgm path to force ELF .vgpr_count == 1024
// (required for manual s_set_vgpr_msb Banks 1..3 inside run_m128n256_asm_mainloop) with
// zero scratch spills and zero hot-path register overlap.
CK_TILE_DEVICE void
reserve_1024_vgprs_cold(float* sink_ptr, std::uint32_t tid, std::uint32_t cold_flag)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
    if(__builtin_expect(cold_flag == 0xFFFFFFFFu, 0))
    {{
        constexpr int NV  = 254;
        const f32x4_t* p4 = reinterpret_cast<const f32x4_t*>(sink_ptr + tid * 4u);
        f32x4_t r[NV];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {{
            r[i] = p4[i * 128];
        }}
        f32x4_t acc = r[0];
#pragma unroll
        for(int i = 0; i < NV; ++i)
        {{
            acc += r[i] * r[NV - 1 - i];
        }}
        sink_ptr[tid] = acc[0] + acc[1] + acc[2] + acc[3];
    }}
#else
    (void)sink_ptr;
    (void)tid;
    (void)cold_flag;
#endif
}}

}} // namespace qr_tdm_m128n256_asm
}} // namespace detail
}} // namespace ck_tile
"""


def generate_header(out_path: Path, wait_mode: str = "w16", check: bool = False, quiet: bool = False) -> int:
    header = render_header(wait_mode=wait_mode, quiet=quiet)
    if check:
        if not out_path.exists() or out_path.read_text() != header:
            print(f"OUT-OF-DATE: {out_path} does not match gen_qr_tdm_m128n256_asm.py (--wait-mode={wait_mode})", file=sys.stderr)
            return 1
        if not quiet:
            print(f"UP-TO-DATE: {out_path}")
        return 0
    out_path.write_text(header)
    if not quiet:
        print(f"Generated {out_path} ({len(header.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-o",
        "--output",
        default=str(
            Path(__file__).with_name("block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n256_asm.hpp")
        ),
    )
    parser.add_argument("--wait-mode", choices=["w32", "w16"], default="w16")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    sys.exit(
        generate_header(
            Path(args.output),
            wait_mode=args.wait_mode,
            check=args.check,
            quiet=args.quiet,
        )
    )
