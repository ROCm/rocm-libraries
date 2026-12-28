#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Deterministic generator for the gfx1250 4-wave D64 BF16 M256xN64 Occ=2 Strict Online Softmax
(No-LazyMax) inline-ASM mainloop (default D64 M256xN64 ASM kernel alongside guarded_max and q_prescaled).

Generates block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_nolm_asm.hpp with:
  - 4 wave32 waves (128 threads), M=256, N=64, D=64, P=64, BF16, 104,960 B LDS (<= 160 KiB -> Occ=2)
  - 502 manual physical VGPRs (<= 512 -> Occ=2, 0 scratch)
  - 100% Strict Textbook Online Softmax (NO LazyMax, NO Anchor-Max, NO cold rerun, NO BF16 Q prescale):
      * 72-WMMA steady loop (36 Half-A: 32 PV + 4 RSUM <-> 36 Half-B: 32 QK + 4 RSUM)
      * 25 hidden pure Bank-1 (0x55) v_max3 ops inside Half-B w=25..35
      * 37-op VOPD-compressed unmasked rowmax tail + split V_ds(2/3) latency hiding
      * 16-op zero-wait unmasked finite <m_chg> + 3/4-wave ALL-VALID / ALL-MASKED fast skip
      * Post-barrier zero-%8-conflict O/L rescale (R0 = V_RSC_B1 shadow, ret_bank=1)
      * Hardware 4-WG cluster TDM multicast (hc4, split-phase barrier -3 every 3 K-tiles)
  - Four compile-time specializations: {vectorized/shuffled, linear} x {unsplit BF16 O, SplitPartial FP32 O}
  - Built-in static verifiers: Half-A/Half-B hazard audit, CFG bank-MSB uniqueness,
    max physical VGPR <= 503, and 0 %8 register-bank conflicts on v_pk_fma_f32 and v_pk_mul_f32.

Usage:
  python3 gen_bp_d64_m256n64_occ2_nolm_asm.py           # regenerate header in place
  python3 gen_bp_d64_m256n64_occ2_nolm_asm.py --check   # verify committed header matches exactly
"""

import argparse
import re
from collections import Counter
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_DETAIL_DIR = str(Path(__file__).resolve().parent)
if _DETAIL_DIR not in sys.path:
    sys.path.insert(0, _DETAIL_DIR)
from bp_d64_m256n64_common import (  # noqa: E402
    AsmEmitter,
    R0,
    R1,
    R2,
    R3,
    S_CHG,
    S_LAST_TILE,
    S_MY_G1,
    S_MY_LDS,
    S_NEG_INF,
    S_NUM_LEFT,
    S_PERM_HI,
    S_PERM_LO,
    S_SCALE,
    S_STEADY_END,
    S_SUB_RET,
    S_TILE_IDX,
    S_TMP0,
    S_TMP1,
    S_TMP5,
    S_TMP6,
    S_TMP7,
    S_WAVE_ID_S,
    V_B1_TMP,
    V_KBUF,
    V_K_BASE,
    V_LSUM,
    V_L_OLD_B1,
    V_MSCL_HI,
    V_MSCL_LO,
    V_M_LOG2,
    V_O,
    V_ONES,
    V_P,
    V_Q,
    V_RM,
    V_RSC_B1,
    V_S,
    V_T0,
    V_T1,
    build_half_b_schedule,
    emit_fast_wave_skip_mask_only,
    emit_final_pv_only,
    emit_half_a,
    emit_k_ds_pair,
    emit_softmax_op,
    emit_softmax_wmma_rsum_serial,
    emit_v_ds_pair,
    emit_variant_epilogue,
    emit_variant_prologue_and_tile0,
    emit_wave_tdm_step_and_advance,
    verify_cfg_msb_and_banks,
)
from fmha_gfx1250_asm_audit import (  # noqa: E402
    WSM2_MIN_RULES,
    audit_wsm2_hazards,
    format_wsm2_hazard_contract,
)


def emit_nolm_mask_only(e: AsmEmitter, lbl: str) -> None:
    emit_fast_wave_skip_mask_only(e, lbl, track_m_flags=True)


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
    pre_b, pre_a, wmmas, post = build_half_b_schedule(mode, qk7_before_rsum=True)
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

        emit_pre_post_hidden_max3(e, w)
        for op in post[w]:
            emit_softmax_op(e, op, mode)

        if w == 31:
            # 4 pure Bank-1 (0x55) ops -> 0 MSB switch, +2.08c total!
            e.v_max3_num(R1[2], V_S(2, 2) + 3, V_S(2, 2) + 4, V_S(2, 2) + 5)
            e.v_max3_num(R1[3], V_S(3, 2) + 3, V_S(3, 2) + 4, V_S(3, 2) + 5)
            e.v_max3_num(V_RM[0], R0[0], V_S(0, 2) + 6, V_S(0, 2) + 7)
            e.v_max3_num(V_RM[1], R0[1], V_S(1, 2) + 6, V_S(1, 2) + 7)
        elif w == 32:
            # After RSUM(0): 4 pure Bank-1 (0x55) ops (S(0,3)=w28 4w old, S(3,3)=w29 3w old)
            e.v_max3_num(V_RM[2], R0[2], V_S(2, 2) + 6, V_S(2, 2) + 7)
            e.v_max3_num(V_RM[3], R0[3], V_S(3, 2) + 6, V_S(3, 2) + 7)
            e.v_max3_num(R2[0], V_S(0, 3) + 0, V_S(0, 3) + 1, V_S(0, 3) + 2)
            e.v_max3_num(R2[3], V_S(3, 3) + 0, V_S(3, 3) + 1, V_S(3, 3) + 2)
        elif w == 33:
            # After RSUM(1): 4 pure Bank-1 (0x55) ops (S(1,3)=w30 3w old)
            e.v_max3_num(R2[1], V_S(1, 3) + 0, V_S(1, 3) + 1, V_S(1, 3) + 2)
            e.v_max3_num(R3[0], V_S(0, 3) + 3, V_S(0, 3) + 4, V_S(0, 3) + 5)
            e.v_max3_num(R3[3], V_S(3, 3) + 3, V_S(3, 3) + 4, V_S(3, 3) + 5)
            e.v_max3_num(V_RM[0], V_RM[0], R1[0], R2[0])
        elif w == 34:
            # After RSUM(2): 4 pure Bank-1 (0x55) ops (S(2,3)=w31 3w old)
            e.v_max3_num(R2[2], V_S(2, 3) + 0, V_S(2, 3) + 1, V_S(2, 3) + 2)
            e.v_max3_num(R3[1], V_S(1, 3) + 3, V_S(1, 3) + 4, V_S(1, 3) + 5)
            e.v_max3_num(V_RM[3], V_RM[3], R1[3], R2[3])
            e.v_max3_num(V_RM[1], V_RM[1], R1[1], R2[1])
        elif w == 35:
            # After RSUM(3): V_LSUM(0)=3w old, V_LSUM(1)=2w old -> copy & V ds_load(0,1) + 3 Bank-1 ops!
            e.v_dual_mov_v(V_B1_TMP[0], V_LSUM(0), V_B1_TMP[1], V_LSUM(1) + 1)
            emit_v_ds_pair(e, cfg, v_slot_cur, 0, 0, 0)
            emit_v_ds_pair(e, cfg, v_slot_cur, 1, 0, 1)
            e.v_max3_num(R3[2], V_S(2, 3) + 3, V_S(2, 3) + 4, V_S(2, 3) + 5)
            e.v_max3_num(V_RM[2], V_RM[2], R1[2], R2[2])
            e.v_max3_num(V_RM[0], V_RM[0], V_S(0, 3) + 6, V_S(0, 3) + 7)
    e.set_msb_bank(1)


def emit_pre_post_hidden_max3(e: AsmEmitter, w: int) -> None:
    """Emit 1 pure Bank-1 (0x55) v_max3 BEFORE post[w] (E0/CVT) in w=25..30 (+0.87c, 0 MSB switches!)."""
    if w == 25:
        e.v_max3_num(R0[0], V_S(0, 2) + 0, V_S(0, 2) + 1, V_S(0, 2) + 2)
    elif w == 26:
        e.v_max3_num(R0[1], V_S(1, 2) + 0, V_S(1, 2) + 1, V_S(1, 2) + 2)
    elif w == 27:
        e.v_max3_num(R0[2], V_S(2, 2) + 0, V_S(2, 2) + 1, V_S(2, 2) + 2)
    elif w == 28:
        e.v_max3_num(R0[3], V_S(3, 2) + 0, V_S(3, 2) + 1, V_S(3, 2) + 2)
    elif w == 29:
        e.v_max3_num(R1[0], V_S(0, 2) + 3, V_S(0, 2) + 4, V_S(0, 2) + 5)
    elif w == 30:
        e.v_max3_num(R1[1], V_S(1, 2) + 3, V_S(1, 2) + 4, V_S(1, 2) + 5)


def emit_unmasked_rowmax_tail_v4(e: AsmEmitter) -> None:
    """37 compressed ops (3 Bank-1 + 16 0x40 + 8 0x41 + 8 0x55 + 2 VOPD dual_max)."""
    e.set_msb_bank(1)
    for m in (1, 2, 3):
        sb = V_S(m, 3)
        e.v_max3_num(V_RM[m], V_RM[m], sb + 6, sb + 7)
    for m in range(4):
        sb = V_S(m, 0)
        e.v_max3_num(R0[m], sb + 0, sb + 1, sb + 2)
    for m in range(4):
        sb = V_S(m, 0)
        e.v_max3_num(R1[m], sb + 3, sb + 4, sb + 5)
    for m in range(4):
        sb = V_S(m, 1)
        e.v_max3_num(R2[m], sb + 0, sb + 1, sb + 2)
    for m in range(4):
        sb = V_S(m, 1)
        e.v_max3_num(V_T0[m], sb + 3, sb + 4, sb + 5)
    for m in range(4):
        sb = V_S(m, 0)
        e.v_max3_num(R0[m], R0[m], sb + 6, sb + 7)
    for m in range(4):
        sb = V_S(m, 1)
        e.v_max3_num(V_RM[m], V_RM[m], sb + 6, sb + 7)
    for m in range(4):
        e.v_max3_num(R0[m], R0[m], R1[m], R3[m])
    for m in range(4):
        e.v_max3_num(V_RM[m], V_RM[m], R0[m], R2[m])
    e.set_msb_bank(1)
    e.raw(
        f"v_dual_max_num_f32 v{V_RM[0] & 255}, v{V_RM[0] & 255}, v{V_T0[0] & 255} :: "
        f"v_dual_max_num_f32 v{V_RM[1] & 255}, v{V_RM[1] & 255}, v{V_T0[1] & 255}"
    )
    e.raw(
        f"v_dual_max_num_f32 v{V_RM[2] & 255}, v{V_RM[2] & 255}, v{V_T0[2] & 255} :: "
        f"v_dual_max_num_f32 v{V_RM[3] & 255}, v{V_RM[3] & 255}, v{V_T0[3] & 255}"
    )


def emit_per_m_update_from_vrm(e: AsmEmitter, lbl: str, cfg=None, v_slot_cur=None, finite: bool = False) -> None:
    # Fast-path per-m max update: NOT-TAKEN fallthrough on 95% unchanged tiles!
    e.set_msb_bank(1)
    for m in range(4):
        e.raw(f"v_permlanex16_b32 v{V_T0[m] & 255}, v{V_RM[m] & 255}, s{S_PERM_LO}, s{S_PERM_HI}")
    if cfg is not None:
        e.v_dual_mov_v(V_B1_TMP[2], V_LSUM(2), V_B1_TMP[3], V_LSUM(3) + 1)
        emit_v_ds_pair(e, cfg, v_slot_cur, 2, 0, 2)
        e.set_msb_bank(1)
    e.raw(
        f"v_dual_max_num_f32 v{V_RM[0] & 255}, v{V_RM[0] & 255}, v{V_T0[0] & 255} :: "
        f"v_dual_max_num_f32 v{V_RM[1] & 255}, v{V_RM[1] & 255}, v{V_T0[1] & 255}"
    )
    e.raw(
        f"v_dual_max_num_f32 v{V_RM[2] & 255}, v{V_RM[2] & 255}, v{V_T0[2] & 255} :: "
        f"v_dual_max_num_f32 v{V_RM[3] & 255}, v{V_RM[3] & 255}, v{V_T0[3] & 255}"
    )
    e.raw(
        f"v_dual_mul_f32 v{V_T1[0] & 255}, s{S_SCALE}, v{V_RM[0] & 255} :: "
        f"v_dual_mul_f32 v{V_T1[1] & 255}, s{S_SCALE}, v{V_RM[1] & 255}"
    )
    e.raw(
        f"v_dual_mul_f32 v{V_T1[2] & 255}, s{S_SCALE}, v{V_RM[2] & 255} :: "
        f"v_dual_mul_f32 v{V_T1[3] & 255}, s{S_SCALE}, v{V_RM[3] & 255}"
    )
    for m in range(4):
        e.raw(f"v_cmp_gt_f32_e64 s{S_CHG[m]}, v{V_T1[m] & 255}, v{V_M_LOG2[m] & 255}")
    if cfg is not None:
        emit_v_ds_pair(e, cfg, v_slot_cur, 3, 0, 3)
        e.set_msb_bank(1)
    e.raw("s_wait_alu depctr_va_sdst(0)")
    e.raw(f"s_or_b32 s{S_TMP0}, s{S_CHG[0]}, s{S_CHG[1]}")
    e.raw(f"s_or_b32 s{S_TMP1}, s{S_CHG[2]}, s{S_CHG[3]}")
    e.raw(f"s_or_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_no_m_chg")
    (emit_mchg_body_finite if finite else emit_mchg_body)(e)
    e.label_bank1(f"{lbl}_no_m_chg")


def emit_deferred_per_m_ol_rescale(e: AsmEmitter, lbl: str, ret_bank: int = 0) -> None:
    e.set_msb_bank(ret_bank)
    e.raw(f"s_or_b32 s{S_TMP0}, s{S_CHG[0]}, s{S_CHG[1]}")
    e.raw(f"s_or_b32 s{S_TMP1}, s{S_CHG[2]}, s{S_CHG[3]}")
    e.raw(f"s_or_b32 s{S_TMP0}, s{S_TMP0}, s{S_TMP1}")
    e.raw(f"s_cmp_eq_u32 s{S_TMP0}, 0")
    e.raw(f"s_cbranch_scc1 {lbl}_no_any_rsc")
    emit_rsc_body(e, f"{lbl}_ir", ret_bank=ret_bank)
    e.label_bank(f"{lbl}_no_any_rsc", ret_bank)


def emit_mchg_body_finite(e: AsmEmitter) -> None:
    # Unmasked tile: V_T1[m] is guaranteed finite for all 32 lanes -> V_M_LOG2_new is finite & (-Inf)-finite=-Inf -> exp2=0!
    e.raw(
        f"v_dual_max_num_f32 v{V_T1[0] & 255}, v{V_M_LOG2[0] & 255}, v{V_T1[0] & 255} :: "
        f"v_dual_max_num_f32 v{V_T1[1] & 255}, v{V_M_LOG2[1] & 255}, v{V_T1[1] & 255}"
    )
    e.raw(
        f"v_dual_max_num_f32 v{V_T1[2] & 255}, v{V_M_LOG2[2] & 255}, v{V_T1[2] & 255} :: "
        f"v_dual_max_num_f32 v{V_T1[3] & 255}, v{V_M_LOG2[3] & 255}, v{V_T1[3] & 255}"
    )
    e.raw(
        f"v_dual_sub_f32 v{V_T0[0] & 255}, v{V_M_LOG2[0] & 255}, v{V_T1[0] & 255} :: "
        f"v_dual_sub_f32 v{V_T0[1] & 255}, v{V_M_LOG2[1] & 255}, v{V_T1[1] & 255}"
    )
    e.raw(
        f"v_dual_sub_f32 v{V_T0[2] & 255}, v{V_M_LOG2[2] & 255}, v{V_T1[2] & 255} :: "
        f"v_dual_sub_f32 v{V_T0[3] & 255}, v{V_M_LOG2[3] & 255}, v{V_T1[3] & 255}"
    )
    e.v_dual_mov_v(V_M_LOG2[0], V_T1[0], V_M_LOG2[1], V_T1[1])
    e.v_dual_mov_v(V_M_LOG2[2], V_T1[2], V_M_LOG2[3], V_T1[3])
    for m in range(4):
        e.v_exp(V_RSC_B1[m], V_T0[m])
    e.set_msb(dst=0, src0=0, src1=1)
    for m in range(4):
        e.raw(f"v_xor_b32 v{V_MSCL_LO[m]}, 0x80000000, v{V_M_LOG2[m] & 255}")
    e.set_msb_bank(0)
    e.v_dual_mov_v(V_MSCL_HI[0], V_MSCL_LO[0], V_MSCL_HI[1], V_MSCL_LO[1])
    e.v_dual_mov_v(V_MSCL_HI[2], V_MSCL_LO[2], V_MSCL_HI[3], V_MSCL_LO[3])
    e.set_msb_bank(1)


def emit_mchg_body(e: AsmEmitter) -> None:
    e.raw(
        f"v_dual_max_num_f32 v{V_T1[0] & 255}, v{V_M_LOG2[0] & 255}, v{V_T1[0] & 255} :: "
        f"v_dual_max_num_f32 v{V_T1[1] & 255}, v{V_M_LOG2[1] & 255}, v{V_T1[1] & 255}"
    )
    e.raw(
        f"v_dual_max_num_f32 v{V_T1[2] & 255}, v{V_M_LOG2[2] & 255}, v{V_T1[2] & 255} :: "
        f"v_dual_max_num_f32 v{V_T1[3] & 255}, v{V_M_LOG2[3] & 255}, v{V_T1[3] & 255}"
    )
    e.raw(
        f"v_dual_sub_f32 v{V_T0[0] & 255}, v{V_M_LOG2[0] & 255}, v{V_T1[0] & 255} :: "
        f"v_dual_sub_f32 v{V_T0[1] & 255}, v{V_M_LOG2[1] & 255}, v{V_T1[1] & 255}"
    )
    e.raw(
        f"v_dual_sub_f32 v{V_T0[2] & 255}, v{V_M_LOG2[2] & 255}, v{V_T1[2] & 255} :: "
        f"v_dual_sub_f32 v{V_T0[3] & 255}, v{V_M_LOG2[3] & 255}, v{V_T1[3] & 255}"
    )
    e.v_dual_mov_v(V_M_LOG2[0], V_T1[0], V_M_LOG2[1], V_T1[1])
    e.v_dual_mov_v(V_M_LOG2[2], V_T1[2], V_M_LOG2[3], V_T1[3])
    for m in range(4):
        e.raw(f"v_cmp_eq_f32_e64 s{S_TMP0 + m}, s{S_NEG_INF}, v{V_M_LOG2[m] & 255}")
    for m in range(4):
        e.v_exp(V_RSC_B1[m], V_T0[m])
    e.set_msb(dst=0, src0=0, src1=1)
    for m in range(4):
        e.raw(f"v_xor_b32 v{V_MSCL_LO[m]}, 0x80000000, v{V_M_LOG2[m] & 255}")
    e.raw("s_wait_alu depctr_va_sdst(0)")
    e.set_msb_bank(0)
    for m in range(4):
        e.raw(f"v_cndmask_b32_e64 v{V_MSCL_LO[m]}, v{V_MSCL_LO[m]}, 0, s{S_TMP0 + m}")
    e.v_dual_mov_v(V_MSCL_HI[0], V_MSCL_LO[0], V_MSCL_HI[1], V_MSCL_LO[1])
    e.v_dual_mov_v(V_MSCL_HI[2], V_MSCL_LO[2], V_MSCL_HI[3], V_MSCL_LO[3])
    e.set_msb_bank(1)
    for m in range(4):
        e.raw(f"v_cndmask_b32_e64 v{V_RSC_B1[m] & 255}, v{V_RSC_B1[m] & 255}, 0, s{S_TMP0 + m}")


def emit_rsc_body(e: AsmEmitter, pfx: str, ret_bank: int = 0) -> None:
    e.set_msb_bank(1)
    e.v_dual_mov_v(R0[0], V_RSC_B1[0], R0[1], V_RSC_B1[1])
    e.v_dual_mov_v(R0[2], V_RSC_B1[2], R0[3], V_RSC_B1[3])
    e.set_msb(dst=0, src0=0, src1=1)
    for m in range(4):
        e.raw(f"s_cmp_eq_u32 s{S_CHG[m]}, 0")
        e.raw(f"s_cbranch_scc1 {pfx}_sk{m}")
        for p in (0, 2):
            for d in (0, 1, 2, 3):
                ob = V_O(m, d)
                e.v_pk_mul_rsc_m_nc(ob + p, ob + p, m)
        for p in (4, 6):
            for d in (0, 1, 2, 3):
                ob = V_O(m, d)
                e.v_pk_mul_rsc_m_nc(ob + p, ob + p, m)
        e.raw(f"v_mul_f32_e32 v{V_L_OLD_B1[m] & 255}, v{V_L_OLD_B1[m] & 255}, v{V_RSC_B1[m] & 255}")
        e.label(f"{pfx}_sk{m}")
        e.msb = [0, 1, 0, 0]
    e.set_msb_bank(ret_bank)


def emit_local_1hop_steady_helpers(e: AsmEmitter) -> None:
    # Placed IMMEDIATELY after `s_branch .L_main_u1` -> 1-hop (< 2 KB!), ZERO trampoline/return-ladder!
    for u in (1, 2, 0):
        e.msb = None
        e.label_bank1(f".L_u{u}_go_mchg")
        emit_mchg_body(e)
        e.raw(f"s_branch .L_u{u}_no_m_chg")
    for u in (1, 2, 0):
        e.msb = None
        e.label_bank0(f".L_u{u}_go_rsc")
        emit_rsc_body(e, f".L_rh_u{u}")
        e.raw(f"s_branch .L_u{u}_no_any_rsc")


def emit_shared_cold_t1_dr_helpers(e: AsmEmitter) -> None:
    # Cold 1-time callers (t1, dr1, dr2, dr0) kept out-of-line at bottom!
    e.msb = None
    e.label_bank1(".L_t1_go_mchg")
    emit_mchg_body(e)
    e.raw("s_branch .L_t1_no_m_chg")
    dr_callers = [
        (".L_dr1_go_rsc", ".L_dr1_no_any_rsc"),
        (".L_dr2_go_rsc", ".L_dr2_no_any_rsc"),
        (".L_dr0_go_rsc", ".L_dr0_no_any_rsc"),
    ]
    for rid, (go_lbl, _) in enumerate(dr_callers):
        e.msb = None
        e.label_bank0(go_lbl)
        e.raw(f"s_mov_b32 s{S_SUB_RET}, {rid}")
        if rid < len(dr_callers) - 1:
            e.raw("s_branch .L_dr_rsc_helper")
    e.label_bank0(".L_dr_rsc_helper")
    emit_rsc_body(e, ".L_rh_dr")
    for rid, (_, ret_lbl) in enumerate(dr_callers):
        if rid < len(dr_callers) - 1:
            e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, {rid}")
            e.raw(f"s_cbranch_scc1 {ret_lbl}")
        else:
            e.raw(f"s_branch {ret_lbl}")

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
    emit_deferred_per_m_ol_rescale(e, lbl, ret_bank=1)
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
    emit_unmasked_rowmax_tail_v4(e)
    emit_per_m_update_from_vrm(e, lbl, cfg=cfg, v_slot_cur=s_cur, finite=True)
    e.label_bank1(f"{lbl}_upd_done")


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
    e.set_msb_bank(0)
    emit_deferred_per_m_ol_rescale(e, lbl)
    emit_softmax_wmma_rsum_serial(e, (1,), init_lsum=False, mode=mode)
    e.raw("s_barrier_wait -1")
    e.set_msb_bank(0)
    e.raw("s_wait_alu depctr_va_vdst(0)")
    for m in range(4):
        e.v_mov_v(V_B1_TMP[m], V_LSUM(m))
    e.v_dual_add_f32(V_L_OLD_B1[0], V_L_OLD_B1[0], V_B1_TMP[0], V_L_OLD_B1[1], V_L_OLD_B1[1], V_B1_TMP[1])
    e.v_dual_add_f32(V_L_OLD_B1[2], V_L_OLD_B1[2], V_B1_TMP[2], V_L_OLD_B1[3], V_L_OLD_B1[3], V_B1_TMP[3])
    e.raw(f"s_branch .L_final_pv_s{s_cur}")


def build_variant_asm(
    layout: str,
    split_partial: bool,
    wsm_mode: int = 2,
    q_prescaled: bool = False,
) -> Tuple[List[str], dict]:
    e, cfg = emit_variant_prologue_and_tile0(
        layout, split_partial, wsm_mode, q_prescaled, emit_nolm_mask_only
    )
    for n_ in range(4):
        for m_ in range(4):
            sb_ = V_S(m_, n_)
            e.v_max3_num(V_T0[m_], sb_ + 0, sb_ + 1, sb_ + 2)
        for m_ in range(4):
            sb_ = V_S(m_, n_)
            e.v_max3_num(V_T1[m_], sb_ + 3, sb_ + 4, sb_ + 5)
        for m_ in range(4):
            sb_ = V_S(m_, n_)
            if n_ == 0:
                e.v_max_num(V_RM[m_], sb_ + 6, sb_ + 7)
            else:
                e.v_max3_num(V_RM[m_], V_RM[m_], sb_ + 6, sb_ + 7)
        for m_ in range(4):
            e.v_max3_num(V_RM[m_], V_RM[m_], V_T0[m_], V_T1[m_])
    emit_per_m_update_from_vrm(e, ".L_t1")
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
    emit_nolm_mask_only(e, ".L_mo")
    e.raw(f"s_cmp_ge_u32 s{S_SUB_RET}, 2")
    e.raw("s_cbranch_scc0 .L_mo_skip_rm")
    # 3/4-wave fast paths: ALL-VALID -> reuse 25 hidden max3 (39 ops); ALL-MASKED -> 2x v_dual_mov -Inf!
    e.raw(f"s_cmp_eq_u32 s{S_TMP5}, 0")
    e.raw("s_cbranch_scc1 .L_mo_fast_tail")
    e.raw(f"s_cmp_eq_u32 s{S_TMP6}, 0")
    e.raw("s_cbranch_scc1 .L_mo_all_neginf")
    for n_ in range(4):
        for m_ in range(4):
            sb_ = V_S(m_, n_)
            e.v_max3_num(V_T0[m_], sb_ + 0, sb_ + 1, sb_ + 2)
        for m_ in range(4):
            sb_ = V_S(m_, n_)
            e.v_max3_num(V_T1[m_], sb_ + 3, sb_ + 4, sb_ + 5)
        for m_ in range(4):
            sb_ = V_S(m_, n_)
            if n_ == 0:
                e.v_max_num(V_RM[m_], sb_ + 6, sb_ + 7)
            else:
                e.v_max3_num(V_RM[m_], V_RM[m_], sb_ + 6, sb_ + 7)
        for m_ in range(4):
            e.v_max3_num(V_RM[m_], V_RM[m_], V_T0[m_], V_T1[m_])
    e.set_msb_bank(1)
    e.raw("s_branch .L_mo_skip_rm")
    e.label_bank1(".L_mo_fast_tail")
    emit_unmasked_rowmax_tail_v4(e)
    e.set_msb_bank(1)
    e.raw("s_branch .L_mo_skip_rm")
    e.label_bank1(".L_mo_all_neginf")
    e.v_dual_mov_imm(V_RM[0], V_RM[1], f"s{S_NEG_INF}")
    e.v_dual_mov_imm(V_RM[2], V_RM[3], f"s{S_NEG_INF}")
    e.set_msb_bank(1)
    e.label_bank1(".L_mo_skip_rm")
    for mid, (_, ret_lbl) in enumerate(mask_callers):
        if mid < len(mask_callers) - 1:
            e.raw(f"s_cmp_eq_u32 s{S_SUB_RET}, {mid}")
            e.raw(f"s_cbranch_scc1 {ret_lbl}")
        else:
            e.raw(f"s_branch {ret_lbl}")
    for u_mk in (1, 2, 0):
        e.msb = None
        e.label_bank1(f".L_u{u_mk}_mask_done")
        emit_per_m_update_from_vrm(e, f".L_u{u_mk}_mk", cfg=cfg, v_slot_cur=u_mk, finite=False)
        e.raw(f"s_branch .L_u{u_mk}_upd_done")

    emit_variant_epilogue(
        e, split_partial, wsm_mode, q_prescaled, use_nc_rescale=True
    )

    vinfo = verify_cfg_msb_and_banks(e.lines, check_pkmul=True)
    wsm2_mins = audit_wsm2_hazards(
        "\n".join(e.lines),
        quiet=True,
        kernel_tag=f"BP D64 M256N64 occ2 nolm ({layout}, sp={split_partial}, qpre={q_prescaled})",
        min_rules_override=BP_M256N64_NOLM_WSM2_MIN_RULES_OVERRIDE,
    )
    vinfo["wsm2_mins"] = wsm2_mins
    return e.lines, vinfo


# gfx1250 WAVE_SCHED_MODE=2 effective floor overrides for M256xN64 occ=2 strict online softmax (nolm).
# Backed by gfx1250 silicon microbenchmarks under `-mllvm -amdgpu-expert-scheduling-mode`
# (positive control RAW:WMMA->VALU at 0c fails 100%: 6400/6400 1w, 23.8M mw) and ROCm 10.3
# LLVM WSM=2 codegen oracle:
# - RAW:VALU->WMMA >= 1c (steady Half-A CVT -> row-sum WMMA & drain): silicon 0 errors at 1c on
#   MatA/MatB/MatC (1w & 512x256 mw); LLVM WSM=2 emits no s_wait_alu (optional s_delay_alu hint).
# - WAR:WMMA->VALU >= 8c: silicon fails at 0c (24.1M) and 1c (22.0M), 0 errors from >= 2c
#   (2c..16c); 8c gives 4x margin under the concurrent-issue max(wmma_cycles, other_cycles) model.
# - WAR:WMMA->DS >= 8c: silicon 0 errors at 0c and 8c; 8c = 1 full WMMA issue slot.
# - WAW:VALU->DS >= 3c (.L_u1_no_any_rsc): silicon 0 errors across 1c..5c (4c VALU retires well
#   ahead of ~20c+ DS load writeback).
BP_M256N64_NOLM_WSM2_MIN_RULES_OVERRIDE: Dict[str, int] = {
    "RAW:VALU->WMMA": 1,
    "RAW:WMMA->WMMA": 24,
    "WAR:VALU->DS": 1,
    "WAR:WMMA->DS": 8,
    "WAR:WMMA->VALU": 8,
    "WAW:VALU->DS": 3,
    "WAW:WMMA->DS": 16,
}


# ---------------------------------------------------------------------------
# Unified C++ Header Renderer
# ---------------------------------------------------------------------------


def render_nolm_header() -> Tuple[str, Dict[str, dict]]:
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
        "// AUTO-GENERATED by gen_bp_d64_m256n64_occ2_nolm_asm.py (Strict Online Softmax / No-LazyMax, wsm=2) -- DO NOT HAND-EDIT",
        "//",
        "// WAVE_SCHED_MODE=2 hazard contract (full-CFG fixpoint audit at generation time; VOPD-aware,",
        "// fail-closed on unknown opcodes, age = max(wmma_cycles, other_cycles), gfx1250 silicon +",
        "// ROCm 10.3 LLVM WSM=2 oracle backed overrides):",
        *format_wsm2_hazard_contract({**WSM2_MIN_RULES, **BP_M256N64_NOLM_WSM2_MIN_RULES_OVERRIDE}).splitlines(),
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
        "CK_TILE_DEVICE void run_d64_m256n64_occ2_nolm_mainloop(std::uint32_t bridge_addr, std::uint32_t tid);",
        "",
    ]

    stats: Dict[str, dict] = {}
    for is_shf, layout in ((True, "shf"), (False, "lin")):
        for split_partial in (False, True):
            asm_lines, vinfo = build_variant_asm(layout, split_partial, wsm_mode=2, q_prescaled=False)
            tag = f"{layout}_{'sp' if split_partial else 'unsplit'}_nolm"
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
                f"CK_TILE_DEVICE void run_d64_m256n64_occ2_nolm_mainloop<{shf_str}, {sp_str}>(",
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
    default_out = here / "block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_nolm_asm.hpp"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=default_out)
    ap.add_argument("--check", action="store_true", help="Verify committed header matches exactly.")
    args = ap.parse_args()

    rendered, stats = render_nolm_header()
    if args.check:
        if not args.output.exists():
            print(f"[FAIL] Missing generated header: {args.output}", file=sys.stderr)
            return 1
        if args.output.read_text() != rendered:
            print(f"[FAIL] {args.output} is out of date; re-run {Path(__file__).name}", file=sys.stderr)
            return 1
        print(f"[PASS] {args.output.name} matches generator byte-for-byte ({stats})")
        return 0

    args.output.write_text(rendered)
    for tag, st in stats.items():
        print(
            f"[GEN] {tag:18s}: tot={st['tot_ins']} loop={st['loop_ins']} "
            f"WMMA={st['loop_wmma']} EXP={st['loop_exp']} max_vgpr=v{st['max_vgpr']} "
            f"msb_conflicts={st['msb_conflicts']} bank8={st['pkfma_bank8_conflicts']}"
        )
    print(f"[GEN] Wrote {args.output} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
