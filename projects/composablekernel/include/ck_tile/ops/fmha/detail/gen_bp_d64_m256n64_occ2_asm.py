#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Deterministic generator for the gfx1250 4-wave D64 BF16 M256xN64 Occ=2 v5h0 inline-ASM mainloops.

Generates both:
  1. block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_asm.hpp (opt-in guarded_max:
     LazyMax-Exact + Unified Single-Tile Cold Exact Handler, no BF16 Q prescaling)
  2. block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_qpre_asm.hpp (opt-in q_prescaled:
     Dual-Loop Spike-Safe Zero-FMA mainloop with automatic v_pk_add exact fallback)

Shared properties:
  - 4 wave32 waves (128 threads), M=256, N=64, D=64, P=64, BF16, 104,960 B LDS (<= 160 KiB)
  - 504 manual physical VGPRs (Banks 0-1, reserved to <= 512 via reserve_512_vgprs_cold, Occ=2, 0 scratch)
  - Four compile-time specializations: {vectorized/shuffled, linear} x {unsplit BF16 O, SplitPartial FP32 O}
  - Epilogue drains ds_store_b128/b32 (s_wait_dscnt 0) and returns to C++ so the caller issues
    CK's canonical PLAT-216123 6-lane LDS Write-Q flush (amd_gfx1250_lds_flush_scratch_direct_copy)
    at wave-private kBridgeFlushScratch = 368 + wave_id * 4 before block_sync_lds<0>() and Wave-0
    tensor_store_from_lds.
  - Built-in static verifiers: Half-A/Half-B schedule hazard audit, CFG bank-MSB uniqueness,
    max physical VGPR < 504, and 0 %8 register-bank conflicts on v_pk_fma_f32.

Usage:
  python3 gen_bp_d64_m256n64_occ2_asm.py           # regenerate both headers in place
  python3 gen_bp_d64_m256n64_occ2_asm.py --check   # verify both committed headers match exactly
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
    BR_FLUSH_SCRATCH,
    BR_ML_OUT,
    S_1M,
    S_4096,
    S_COLD_K_OFF,
    S_LAST_TILE,
    S_MY_G1,
    S_MY_LDS,
    S_M_READY,
    S_NEG_INF,
    S_NUM_LEFT,
    S_SCALE,
    S_STEADY_END,
    S_SUB_RET,
    S_TILE_IDX,
    S_TMP0,
    S_TMP1,
    S_TMP4,
    S_TMP5,
    S_TMP7,
    S_WAVE_ID_S,
    V_B1_TMP,
    V_GUARD_TMP,
    V_KBUF,
    V_K_BASE,
    V_LSUM,
    V_L_OLD_B1,
    V_M_LOG2,
    V_ONES,
    V_P,
    V_Q,
    V_RM,
    V_RSC_B1,
    V_S,
    V_SCR,
    V_T0,
    V_T1,
    build_half_b_schedule,
    emit_drain_guard_and_l_update,
    emit_fast_wave_skip_mask_only,
    emit_final_pv_only,
    emit_half_a,
    emit_k_ds_pair,
    emit_o_rescale_m,
    emit_qk_serial,
    emit_recompute_m_ready,
    emit_rowmax_all4,
    emit_softmax_op,
    emit_softmax_wmma_rsum_serial,
    emit_sync_mscl_from_mlog2,
    emit_v_ds_pair,
    emit_variant_epilogue,
    emit_variant_prologue_and_tile0,
    emit_wave_tdm_step_and_advance,
    emit_wsm,
    get_lds_layout,
    verify_cfg_msb_and_banks,
)
from fmha_gfx1250_asm_audit import (  # noqa: E402
    WSM2_MIN_RULES,
    audit_wsm2_hazards,
    format_wsm2_hazard_contract,
)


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


def build_variant_asm(
    layout: str,
    split_partial: bool,
    wsm_mode: int = 2,
    q_prescaled: bool = False,
) -> Tuple[List[str], dict]:
    e, cfg = emit_variant_prologue_and_tile0(layout, wsm_mode, q_prescaled)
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

    emit_variant_epilogue(
        e, split_partial, wsm_mode, q_prescaled, use_nc_rescale=False
    )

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
# Reproducibly verified on gfx1250 silicon by TEST(BatchPrefillCodegenApi, Gfx1250Wsm2HazardFloorsContract)
# in test/ck_tile/fmha/test_batch_prefill_codegen_api.cpp (positive controls RAW:WMMA->VALU @ 0c and
# worst-case reverse-order WAR:WMMA->VALU @ 0c and @ 1c fail under WSM=2; reverse WAR:WMMA->VALU passes
# with 0 errors starting at 2c intervening non-WMMA cycles, and all relaxed floors below pass with 0
# errors across 256x128x64 trials checking all 8 WMMA output VGPRs) and cross-checked against the
# ROCm 10.3 LLVM WSM=2 codegen oracle:
# - RAW:VALU->WMMA >= 1c (steady Half-A CVT -> row-sum WMMA & drain): 0 errors at 1c; LLVM WSM=2
#   emits no s_wait_alu (optional s_delay_alu hint only).
# - WAR:WMMA->VALU >= 5c (guarded_max) / >= 4c (q_prescaled) intervening non-WMMA cycles (audit
#   measures oc directly when wc < 16 so 0c/1c hazards fail closed; hardware passes reverse-order
#   v[base+7..0] overwrite at >= 2c, giving >= 2x margin; actual .L_dr1/.L_ex_dr1 sites overwrite
#   v[base+0] first).
# - WAR:WMMA->DS >= 8c (0 intervening insns before ds_load_b128; LDS round-trip adds ~20c+ before
#   VGPR writeback, 0 errors even on reverse-order v[44:47] first). Reconciled with the C++ policy
#   full-drain notes (block_fmha_batch_prefill_pipeline_qr_ks_vs_tdm_sched_*page_tile_policy.hpp):
#   in compiler-scheduled C++ without KeepOperandLive, clang can free an operand VGPR immediately and
#   schedule a 0c VALU/DS overwrite behind a counted depctr_va_vdst(k>=1) while an older out-of-order
#   WMMA is still reading operands; hand-scheduled ASM never relies on counted va_vdst(k>=1) for
#   operand reuse and instead enforces deterministic CFG-wide spacing via audit_wsm2_hazards.
# - WAR:TRANS->WMMA >= 4c (q_prescaled only): `v_exp_f32` reads source at issue while `v_wmma`
#   writes destination >=24c later; 0 errors at 4c; guarded_max keeps default >= 8c.
BP_M256N64_OCC2_WSM2_MIN_RULES_OVERRIDE: Dict[str, int] = {
    "RAW:VALU->WMMA": 1,
    "RAW:WMMA->WMMA": 24,
    "WAR:VALU->DS": 1,
    "WAR:WMMA->DS": 8,
    "WAR:WMMA->VALU": 5,
    "WAW:WMMA->DS": 16,
}

BP_M256N64_QPRE_WSM2_MIN_RULES_OVERRIDE: Dict[str, int] = {
    **BP_M256N64_OCC2_WSM2_MIN_RULES_OVERRIDE,
    "WAR:WMMA->VALU": 4,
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
        "// fail-closed on unknown opcodes, age = max(wmma_cycles, other_cycles) except",
        "// WAR:WMMA->VALU/TRANS uses other_cycles when wmma_cycles < 16; gfx1250 silicon +",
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
        "            const bool has_nan           = __builtin_isnan(l_val) || __builtin_isnan(m_val);",
        "            const float lse              = has_nan",
        '                                               ? __builtin_nanf("")',
        "                                               : ((l_val > 0.0f)",
        "                                                      ? (m_val * scale_s_ep + logf(l_val))",
        "                                                      : -__builtin_inff());",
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
        "// fail-closed on unknown opcodes, age = max(wmma_cycles, other_cycles) except",
        "// WAR:WMMA->VALU/TRANS uses other_cycles when wmma_cycles < 16; gfx1250 silicon +",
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
