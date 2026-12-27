/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * library/tests/parity/gfx950_gdn_decode_emit.c -- C parity emitter for the
 * gfx950 GDN & KDA single-token decode kernel family.
 *
 * Mirrors library/tests/parity/gfx950_gdn_decode_emit.py index-for-index:
 *   0..337    the first 338 golden cases from test_gdn_decode_golden.py
 *   338..350  the 13 knob_state_saddr* golden cases
 *   351..357  additional valid modes
 *   358..397  invalid specs exercising every reachable refusal path
 *   398..400  valid KDA lower_bound spellings (-1.0 and bounds differing beyond six digits)
 *   401..402  ints beyond int32; the C int cannot carry them, so the emitter refuses them
 *             with the bridge's text, as read_strict_int does
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_gfx950_gdn_decode.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct
{
    const char* arch;
    rocke_gfx950_gdn_decode_spec_t spec;
    /* A waves_per_eu the C spec's int cannot hold (see the 401/402 cases). */
    bool has_wide_waves_per_eu;
    long long wide_waves_per_eu;
} gdn_case_t;

static int make_case(long idx, gdn_case_t* c)
{
    c->arch = "gfx950";
    c->spec = rocke_gfx950_gdn_decode_spec_default();
    c->has_wide_waves_per_eu = false;
    c->wide_waves_per_eu = 0;
    rocke_gfx950_gdn_decode_spec_t* s = &c->spec;

#define CASE(i, ...) \
    case i:          \
        __VA_ARGS__; \
        break

    switch(idx)
    {
        /* 0: default */
        CASE(0, (void)0;);
        /* 1: simple */
        CASE(1, s->simple = true;);
        /* 2: no_l2norm */
        CASE(2, s->use_qk_l2norm = false;);
        /* 3: kda_default */
        CASE(3, s->gate_kind = "kda";);
        /* 4: kda_simple */
        CASE(4, s->gate_kind = "kda"; s->simple = true;);
        /* 5: kda_raw_gate */
        CASE(5, s->gate_kind = "kda"; s->fuse_gate = false;);
        /* 6: default_stf32 */
        CASE(6, s->state_dtype = "f32";);
        /* 7: simple_stf32 */
        CASE(7, s->state_dtype = "f32"; s->simple = true;);
        /* 8: kda_default_stf32 */
        CASE(8, s->state_dtype = "f32"; s->gate_kind = "kda";);
        /* 9: kda_simple_stf32 */
        CASE(9, s->state_dtype = "f32"; s->gate_kind = "kda"; s->simple = true;);
        /* 10: fused_gdn_stbf16_cv */
        CASE(10, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;);
        /* 11: fused_gdn_stbf16_rn */
        CASE(11, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;);
        /* 12: fused_gdn_stbf16_cv_rn */
        CASE(12, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 13: fused_gdn_stf32_cv */
        CASE(13, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;);
        /* 14: fused_gdn_stf32_rn */
        CASE(14, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;);
        /* 15: fused_gdn_stf32_cv_rn */
        CASE(15, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 16: fused_gdn_stf16_cv_rn */
        CASE(16, s->num_v_heads = 16; s->state_dtype = "f16"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 17: fused_gdn_iof16_stf16_cv_rn */
        CASE(17, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 18: fused_gdn_iof16_stf32_cv_rn */
        CASE(18, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 19: fused_kda_stbf16_cv */
        CASE(19, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;);
        /* 20: fused_kda_stbf16_rn */
        CASE(20, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;);
        /* 21: fused_kda_stbf16_cv_rn */
        CASE(21, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 22: fused_kda_stf32_cv */
        CASE(22, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;);
        /* 23: fused_kda_stf32_rn */
        CASE(23, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;);
        /* 24: fused_kda_stf32_cv_rn */
        CASE(24, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 25: fused_kda_stf16_cv_rn */
        CASE(25, s->num_v_heads = 16; s->state_dtype = "f16"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 26: fused_kda_iof16_stf16_cv_rn */
        CASE(26, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16";
             s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 27: fused_kda_iof16_stf32_cv_rn */
        CASE(27, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 28: fused_kda_stf32_cv_rn_w1 */
        CASE(28, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 29: knob_state_load_hint */
        CASE(29, s->state_load_hint = "streaming";);
        /* 30: knob_state_store_hint */
        CASE(30, s->state_store_hint = "streaming";);
        /* 31: knob_dpp_reduce */
        CASE(31, s->dpp_reduce = true;);
        /* 32: knob_xcd_remap */
        CASE(32, s->xcd_remap = true;);
        /* 33: knob_stream_rows */
        CASE(33, s->stream_rows = true;);
        /* 34: knob_interleave_cols_stf32 */
        CASE(34, s->state_dtype = "f32"; s->interleave_cols = true;);
        /* 35: knob_waves_per_eu */
        CASE(35, s->waves_per_eu = 4;);
        /* 36: knob_conv_once */
        CASE(36, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->conv_once = true;);
        /* 37: knob_conv_once_kda_stf32 */
        CASE(37, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->conv_once = true;);
        /* 38: knob_conv_once_norm_gate_once */
        CASE(38, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;);
        /* 39: knob_out_lds */
        CASE(39, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 40: knob_out_lds_norm_gate_once_kda */
        CASE(40, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 41: knob_out_lds_w1 */
        CASE(41, s->num_v_heads = 16; s->num_warps = 1; s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 42: knob_conv_once_kda_stf32_cv_rn_w1k8 */
        CASE(42, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 43: knob_state_load_hint_gdn_stbf16_simple */
        CASE(43, s->simple = true; s->state_load_hint = "streaming";);
        /* 44: knob_state_load_hint_gdn_stbf16_fused_cv_rn */
        CASE(44, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";);
        /* 45: knob_state_load_hint_gdn_stf32_simple */
        CASE(45, s->state_dtype = "f32"; s->simple = true; s->state_load_hint = "streaming";);
        /* 46: knob_state_load_hint_gdn_stf32_plain */
        CASE(46, s->state_dtype = "f32"; s->state_load_hint = "streaming";);
        /* 47: knob_state_load_hint_gdn_stf32_fused_cv_rn */
        CASE(47, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";);
        /* 48: knob_state_load_hint_kda_stbf16_simple */
        CASE(48, s->gate_kind = "kda"; s->simple = true; s->state_load_hint = "streaming";);
        /* 49: knob_state_load_hint_kda_stbf16_plain */
        CASE(49, s->gate_kind = "kda"; s->state_load_hint = "streaming";);
        /* 50: knob_state_load_hint_kda_stbf16_fused_cv_rn */
        CASE(50, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";);
        /* 51: knob_state_load_hint_kda_stf32_simple */
        CASE(51, s->state_dtype = "f32"; s->gate_kind = "kda"; s->simple = true;
             s->state_load_hint = "streaming";);
        /* 52: knob_state_load_hint_kda_stf32_plain */
        CASE(52, s->state_dtype = "f32"; s->gate_kind = "kda"; s->state_load_hint = "streaming";);
        /* 53: knob_state_load_hint_kda_stf32_fused_cv_rn */
        CASE(53, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";);
        /* 54: knob_state_store_hint_gdn_stbf16_simple */
        CASE(54, s->simple = true; s->state_store_hint = "streaming";);
        /* 55: knob_state_store_hint_gdn_stbf16_fused_cv_rn */
        CASE(55, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_store_hint = "streaming";);
        /* 56: knob_state_store_hint_gdn_stf32_simple */
        CASE(56, s->state_dtype = "f32"; s->simple = true; s->state_store_hint = "streaming";);
        /* 57: knob_state_store_hint_gdn_stf32_plain */
        CASE(57, s->state_dtype = "f32"; s->state_store_hint = "streaming";);
        /* 58: knob_state_store_hint_gdn_stf32_fused_cv_rn */
        CASE(58, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_store_hint = "streaming";);
        /* 59: knob_state_store_hint_kda_stbf16_simple */
        CASE(59, s->gate_kind = "kda"; s->simple = true; s->state_store_hint = "streaming";);
        /* 60: knob_state_store_hint_kda_stbf16_plain */
        CASE(60, s->gate_kind = "kda"; s->state_store_hint = "streaming";);
        /* 61: knob_state_store_hint_kda_stbf16_fused_cv_rn */
        CASE(61, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_store_hint = "streaming";);
        /* 62: knob_state_store_hint_kda_stf32_simple */
        CASE(62, s->state_dtype = "f32"; s->gate_kind = "kda"; s->simple = true;
             s->state_store_hint = "streaming";);
        /* 63: knob_state_store_hint_kda_stf32_plain */
        CASE(63, s->state_dtype = "f32"; s->gate_kind = "kda"; s->state_store_hint = "streaming";);
        /* 64: knob_state_store_hint_kda_stf32_fused_cv_rn */
        CASE(64, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_store_hint = "streaming";);
        /* 65: knob_dpp_reduce_gdn_stbf16_fused_cv_rn */
        CASE(65, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->dpp_reduce = true;);
        /* 66: knob_dpp_reduce_gdn_stf32_plain */
        CASE(66, s->state_dtype = "f32"; s->dpp_reduce = true;);
        /* 67: knob_dpp_reduce_gdn_stf32_fused_cv_rn */
        CASE(67, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->dpp_reduce = true;);
        /* 68: knob_dpp_reduce_kda_stbf16_plain */
        CASE(68, s->gate_kind = "kda"; s->dpp_reduce = true;);
        /* 69: knob_dpp_reduce_kda_stbf16_fused_cv_rn */
        CASE(69, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->dpp_reduce = true;);
        /* 70: knob_dpp_reduce_kda_stf32_plain */
        CASE(70, s->state_dtype = "f32"; s->gate_kind = "kda"; s->dpp_reduce = true;);
        /* 71: knob_dpp_reduce_kda_stf32_fused_cv_rn */
        CASE(71, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->dpp_reduce = true;);
        /* 72: knob_xcd_remap_gdn_stbf16_fused_cv_rn */
        CASE(72, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->xcd_remap = true;);
        /* 73: knob_xcd_remap_gdn_stf32_plain */
        CASE(73, s->state_dtype = "f32"; s->xcd_remap = true;);
        /* 74: knob_xcd_remap_gdn_stf32_fused_cv_rn */
        CASE(74, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->xcd_remap = true;);
        /* 75: knob_xcd_remap_kda_stbf16_plain */
        CASE(75, s->gate_kind = "kda"; s->xcd_remap = true;);
        /* 76: knob_xcd_remap_kda_stbf16_fused_cv_rn */
        CASE(76, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->xcd_remap = true;);
        /* 77: knob_xcd_remap_kda_stf32_plain */
        CASE(77, s->state_dtype = "f32"; s->gate_kind = "kda"; s->xcd_remap = true;);
        /* 78: knob_xcd_remap_kda_stf32_fused_cv_rn */
        CASE(78, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->xcd_remap = true;);
        /* 79: knob_stream_rows_gdn_stbf16_fused_cv_rn */
        CASE(79, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 80: knob_stream_rows_gdn_stf32_plain */
        CASE(80, s->state_dtype = "f32"; s->stream_rows = true;);
        /* 81: knob_stream_rows_gdn_stf32_fused_cv_rn */
        CASE(81, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 82: knob_stream_rows_kda_stbf16_plain */
        CASE(82, s->gate_kind = "kda"; s->stream_rows = true;);
        /* 83: knob_stream_rows_kda_stbf16_fused_cv_rn */
        CASE(83, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 84: knob_stream_rows_kda_stf32_plain */
        CASE(84, s->state_dtype = "f32"; s->gate_kind = "kda"; s->stream_rows = true;);
        /* 85: knob_stream_rows_kda_stf32_fused_cv_rn */
        CASE(85, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 86: knob_interleave_cols_gdn_stf32_fused_cv_rn */
        CASE(86, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->interleave_cols = true;);
        /* 87: knob_interleave_cols_gdn_stf32_fused_cv_rn_co */
        CASE(87, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->interleave_cols = true;
             s->conv_once = true;);
        /* 88: knob_interleave_cols_kda_stf32_plain */
        CASE(88, s->state_dtype = "f32"; s->gate_kind = "kda"; s->interleave_cols = true;);
        /* 89: knob_interleave_cols_kda_stf32_fused_cv_rn */
        CASE(89, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->interleave_cols = true;);
        /* 90: knob_interleave_cols_kda_stf32_fused_cv_rn_co */
        CASE(90, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->interleave_cols = true;
             s->conv_once = true;);
        /* 91: knob_conv_once_gdn_stbf16_fused_cv_rn */
        CASE(91, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 92: knob_conv_once_gdn_stf32_fused_cv */
        CASE(92, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->conv_once = true;);
        /* 93: knob_conv_once_gdn_stf32_fused_cv_rn */
        CASE(93, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 94: knob_conv_once_kda_stbf16_fused_cv */
        CASE(94, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->conv_once = true;);
        /* 95: knob_conv_once_kda_stbf16_fused_cv_rn */
        CASE(95, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 96: knob_conv_once_kda_stf32_fused_cv_rn */
        CASE(96, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 97: knob_norm_gate_once_gdn_stf32_fused_cv_rn */
        CASE(97, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;);
        /* 98: knob_norm_gate_once_kda_stbf16_fused_cv_rn */
        CASE(98, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;);
        /* 99: knob_norm_gate_once_kda_stf32_fused_cv_rn */
        CASE(99, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;);
        /* 100: knob_out_lds_gdn_stbf16_fused_cv_rn */
        CASE(100, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 101: knob_out_lds_gdn_stbf16_fused_cv_rn_ngo */
        CASE(101, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 102: knob_out_lds_gdn_stf32_fused_rn */
        CASE(102, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 103: knob_out_lds_gdn_stf32_fused_cv_rn */
        CASE(103, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 104: knob_out_lds_gdn_stf32_fused_cv_rn_ngo */
        CASE(104, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 105: knob_out_lds_kda_stbf16_fused_rn */
        CASE(105, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 106: knob_out_lds_kda_stbf16_fused_cv_rn */
        CASE(106, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 107: knob_out_lds_kda_stf32_fused_rn */
        CASE(107, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 108: knob_out_lds_kda_stf32_fused_cv_rn */
        CASE(108, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 109: knob_out_lds_kda_stf32_fused_cv_rn_ngo */
        CASE(109, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 110: knob_waves_per_eu_gdn_stbf16_simple */
        CASE(110, s->simple = true; s->waves_per_eu = 4;);
        /* 111: knob_waves_per_eu_gdn_stbf16_fused_cv_rn */
        CASE(111, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->waves_per_eu = 4;);
        /* 112: knob_waves_per_eu_gdn_stf32_simple */
        CASE(112, s->state_dtype = "f32"; s->simple = true; s->waves_per_eu = 4;);
        /* 113: knob_waves_per_eu_gdn_stf32_plain */
        CASE(113, s->state_dtype = "f32"; s->waves_per_eu = 4;);
        /* 114: knob_waves_per_eu_gdn_stf32_fused_cv_rn */
        CASE(114, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->waves_per_eu = 4;);
        /* 115: knob_waves_per_eu_kda_stbf16_simple */
        CASE(115, s->gate_kind = "kda"; s->simple = true; s->waves_per_eu = 4;);
        /* 116: knob_waves_per_eu_kda_stbf16_plain */
        CASE(116, s->gate_kind = "kda"; s->waves_per_eu = 4;);
        /* 117: knob_waves_per_eu_kda_stbf16_fused_cv_rn */
        CASE(117, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->waves_per_eu = 4;);
        /* 118: knob_waves_per_eu_kda_stf32_simple */
        CASE(118, s->state_dtype = "f32"; s->gate_kind = "kda"; s->simple = true;
             s->waves_per_eu = 4;);
        /* 119: knob_waves_per_eu_kda_stf32_plain */
        CASE(119, s->state_dtype = "f32"; s->gate_kind = "kda"; s->waves_per_eu = 4;);
        /* 120: knob_waves_per_eu_kda_stf32_fused_cv_rn */
        CASE(120, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->waves_per_eu = 4;);
        /* 121: knob_state_load_hint_dk64dv64_plain */
        CASE(121, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->state_load_hint = "streaming";);
        /* 122: knob_state_load_hint_dk64dv64_fused_cv_rn */
        CASE(122, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";);
        /* 123: knob_state_store_hint_dk64dv64_plain */
        CASE(123, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->state_store_hint = "streaming";);
        /* 124: knob_state_store_hint_dk64dv64_fused_cv_rn */
        CASE(124, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_store_hint = "streaming";);
        /* 125: knob_dpp_reduce_dk64dv64_plain */
        CASE(125, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->dpp_reduce = true;);
        /* 126: knob_dpp_reduce_dk64dv64_fused_cv_rn */
        CASE(126, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->dpp_reduce = true;);
        /* 127: knob_xcd_remap_dk64dv64_plain */
        CASE(127, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->xcd_remap = true;);
        /* 128: knob_xcd_remap_dk64dv64_fused_cv_rn */
        CASE(128, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->xcd_remap = true;);
        /* 129: knob_stream_rows_dk64dv64_plain */
        CASE(129, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->stream_rows = true;);
        /* 130: knob_stream_rows_dk64dv64_fused_cv_rn */
        CASE(130, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 131: knob_interleave_cols_dk64dv64_plain */
        CASE(131, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->interleave_cols = true;);
        /* 132: knob_interleave_cols_dk64dv64_fused_cv_rn */
        CASE(132, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->interleave_cols = true;);
        /* 133: knob_conv_once_dk64dv64_fused_cv_rn */
        CASE(133, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 134: knob_norm_gate_once_dk64dv64_fused_cv_rn */
        CASE(134, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;);
        /* 135: knob_out_lds_dk64dv64_fused_cv_rn */
        CASE(135, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 136: knob_waves_per_eu_dk64dv64_plain */
        CASE(136, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->waves_per_eu = 4;);
        /* 137: knob_waves_per_eu_dk64dv64_fused_cv_rn */
        CASE(137, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->waves_per_eu = 4;);
        /* 138: knob_state_load_hint_dk256dv256_plain */
        CASE(138, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->state_load_hint = "streaming";);
        /* 139: knob_state_load_hint_dk256dv256_fused_cv_rn */
        CASE(139, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";);
        /* 140: knob_state_store_hint_dk256dv256_plain */
        CASE(140, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->state_store_hint = "streaming";);
        /* 141: knob_state_store_hint_dk256dv256_fused_cv_rn */
        CASE(141, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_store_hint = "streaming";);
        /* 142: knob_dpp_reduce_dk256dv256_plain */
        CASE(142, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->dpp_reduce = true;);
        /* 143: knob_dpp_reduce_dk256dv256_fused_cv_rn */
        CASE(143, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->dpp_reduce = true;);
        /* 144: knob_xcd_remap_dk256dv256_plain */
        CASE(144, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->xcd_remap = true;);
        /* 145: knob_xcd_remap_dk256dv256_fused_cv_rn */
        CASE(145, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->xcd_remap = true;);
        /* 146: knob_stream_rows_dk256dv256_plain */
        CASE(146, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->stream_rows = true;);
        /* 147: knob_stream_rows_dk256dv256_fused_cv_rn */
        CASE(147, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 148: knob_interleave_cols_dk256dv256_plain */
        CASE(148, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->interleave_cols = true;);
        /* 149: knob_interleave_cols_dk256dv256_fused_cv_rn */
        CASE(149, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->interleave_cols = true;);
        /* 150: knob_conv_once_dk256dv256_fused_cv_rn */
        CASE(150, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 151: knob_norm_gate_once_dk256dv256_fused_cv_rn */
        CASE(151, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;);
        /* 152: knob_out_lds_dk256dv256_fused_cv_rn */
        CASE(152, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 153: knob_waves_per_eu_dk256dv256_plain */
        CASE(153, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->waves_per_eu = 4;);
        /* 154: knob_out_lds_dv256_rn */
        CASE(154, s->num_v_heads = 16; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 155: knob_out_lds_dv256_cv_rn_ngo */
        CASE(155, s->num_v_heads = 16; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 156: knob_out_lds_dv512_rn */
        CASE(156, s->num_v_heads = 16; s->head_v_dim = 512; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 16;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 157: knob_out_lds_dv512_cv_rn_ngo */
        CASE(157, s->num_v_heads = 16; s->head_v_dim = 512; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 16;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 158: knob_out_lds_2rounds_rn */
        CASE(158, s->num_k_heads = 4; s->num_v_heads = 4; s->head_k_dim = 8; s->head_v_dim = 576;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->out_lds = true;);
        /* 159: knob_out_lds_2rounds_cv_rn_ngo */
        CASE(159, s->num_k_heads = 4; s->num_v_heads = 4; s->head_k_dim = 8; s->head_v_dim = 576;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 160: knob_row_loads_late_gdn_stbf16_cv_rn_co_w1k4 */
        CASE(160, s->num_v_heads = 16; s->num_warps = 1; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 161: knob_row_loads_auto_gdn_stbf16_cv_rn_co_w1k4 */
        CASE(161, s->num_v_heads = 16; s->num_warps = 1; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 162: knob_row_loads_late_gdn_stbf16_cv_rn_co_w1k8 */
        CASE(162, s->num_v_heads = 16; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 163: knob_row_loads_auto_gdn_stbf16_cv_rn_co_w1k8 */
        CASE(163, s->num_v_heads = 16; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 164: knob_row_loads_first_gdn_stbf16_cv_rn_w1k8 */
        CASE(164, s->num_v_heads = 16; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 165: knob_row_loads_auto_gdn_stbf16_cv_rn_w1k8 */
        CASE(165, s->num_v_heads = 16; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 166: knob_row_loads_first_gdn_stbf16_cv_rn_w1k16 */
        CASE(166, s->num_v_heads = 16; s->num_warps = 1; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 167: knob_row_loads_auto_gdn_stbf16_cv_rn_w1k16 */
        CASE(167, s->num_v_heads = 16; s->num_warps = 1; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 168: knob_row_loads_late_gdn_stf32_cv_rn_co_w1k4 */
        CASE(168, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 169: knob_row_loads_auto_gdn_stf32_cv_rn_co_w1k4 */
        CASE(169, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 170: knob_row_loads_late_gdn_stf32_cv_rn_co_w1k8 */
        CASE(170, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 171: knob_row_loads_auto_gdn_stf32_cv_rn_co_w1k8 */
        CASE(171, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 172: knob_row_loads_first_gdn_stf32_cv_rn_w1k8 */
        CASE(172, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 173: knob_row_loads_auto_gdn_stf32_cv_rn_w1k8 */
        CASE(173, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 174: knob_row_loads_first_gdn_stf32_cv_rn_w1k16 */
        CASE(174, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 175: knob_row_loads_auto_gdn_stf32_cv_rn_w1k16 */
        CASE(175, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 176: knob_row_loads_late_kda_stbf16_cv_rn_co_w1k4 */
        CASE(176, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 177: knob_row_loads_auto_kda_stbf16_cv_rn_co_w1k4 */
        CASE(177, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 178: knob_row_loads_late_kda_stbf16_cv_rn_co_w1k8 */
        CASE(178, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 179: knob_row_loads_auto_kda_stbf16_cv_rn_co_w1k8 */
        CASE(179, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 180: knob_row_loads_first_kda_stbf16_cv_rn_w1k8 */
        CASE(180, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 181: knob_row_loads_auto_kda_stbf16_cv_rn_w1k8 */
        CASE(181, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 182: knob_row_loads_first_kda_stbf16_cv_rn_w1k16 */
        CASE(182, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 183: knob_row_loads_auto_kda_stbf16_cv_rn_w1k16 */
        CASE(183, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 184: knob_row_loads_late_kda_stf32_cv_rn_co_w1k4 */
        CASE(184, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 185: knob_row_loads_auto_kda_stf32_cv_rn_co_w1k4 */
        CASE(185, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 186: knob_row_loads_late_kda_stf32_cv_rn_co_w1k8 */
        CASE(186, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 187: knob_row_loads_first_kda_stf32_cv_rn_w1k8 */
        CASE(187, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 188: knob_row_loads_auto_kda_stf32_cv_rn_w1k8 */
        CASE(188, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 189: knob_row_loads_first_kda_stf32_cv_rn_w1k16 */
        CASE(189, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 190: knob_row_loads_late_kda_stf32_cv_co_w1k8 */
        CASE(190, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 191: knob_row_loads_first_kda_stf32_cv_rn_co_wpe1_w1k8 */
        CASE(191, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->waves_per_eu = 1;
             s->row_loads = "first";);
        /* 192: knob_row_loads_auto_gdn_dk256_cv_rn_sr_w1k32 */
        CASE(192, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256; s->num_warps = 1;
             s->warp_threads_k = 32;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 193: knob_row_loads_first_gdn_dk64_cv_rn_co_w1k8 */
        CASE(193, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "first";);
        /* 194: knob_row_loads_auto_gdn_dk64_cv_rn_co_w1k8 */
        CASE(194, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64; s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 195: knob_row_loads_late_gdn_f16_cv_rn_co_w1k4 */
        CASE(195, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16"; s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 196: knob_row_loads_auto_gdn_f16_cv_rn_co_w1k4 */
        CASE(196, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16"; s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 197: knob_row_loads_first_gdn_f16_cv_rn_w1k16 */
        CASE(197, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16"; s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 198: knob_row_loads_auto_gdn_f16_cv_rn_w1k16 */
        CASE(198, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16"; s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 199: knob_row_loads_auto_kda_dk256_cv_rn_sr_w1k32 */
        CASE(199, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 32;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->stream_rows = true;);
        /* 200: knob_row_loads_first_kda_dk64_cv_rn_co_w1k8 */
        CASE(200, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "first";);
        /* 201: knob_row_loads_auto_kda_dk64_cv_rn_co_w1k8 */
        CASE(201, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64; s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 202: knob_row_loads_late_kda_f16_cv_rn_co_w1k4 */
        CASE(202, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16";
             s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;
             s->row_loads = "late";);
        /* 203: knob_row_loads_auto_kda_f16_cv_rn_co_w1k4 */
        CASE(203, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16";
             s->gate_kind = "kda";
             s->num_warps = 1;
             s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->conv_once = true;);
        /* 204: knob_row_loads_first_kda_f16_cv_rn_w1k16 */
        CASE(204, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16";
             s->gate_kind = "kda";
             s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->row_loads = "first";);
        /* 205: knob_row_loads_auto_kda_f16_cv_rn_w1k16 */
        CASE(205, s->num_v_heads = 16; s->dtype = "f16"; s->state_dtype = "f16";
             s->gate_kind = "kda";
             s->num_warps = 1;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 206: registered_nw2_wtk16_bpv8 */
        CASE(206, (void)0;);
        /* 207: registered_nw2_wtk16_bpv16 */
        CASE(207, s->blocks_per_v_dim = 16;);
        /* 208: registered_nw4_wtk16_bpv1 */
        CASE(208, s->num_warps = 4; s->blocks_per_v_dim = 1;);
        /* 209: registered_nw8_wtk16_bpv1 */
        CASE(209, s->num_warps = 8; s->blocks_per_v_dim = 1;);
        /* 210: registered_nw1_wtk1_bpv1 */
        CASE(210, s->num_warps = 1; s->warp_threads_k = 1; s->blocks_per_v_dim = 1;);
        /* 211: registered_nw1_wtk1_bpv2 */
        CASE(211, s->num_warps = 1; s->warp_threads_k = 1; s->blocks_per_v_dim = 2;);
        /* 212: registered_nw1_wtk2_bpv1 */
        CASE(212, s->num_warps = 1; s->warp_threads_k = 2; s->blocks_per_v_dim = 1;);
        /* 213: registered_nw1_wtk2_bpv2 */
        CASE(213, s->num_warps = 1; s->warp_threads_k = 2; s->blocks_per_v_dim = 2;);
        /* 214: registered_nw1_wtk2_bpv4 */
        CASE(214, s->num_warps = 1; s->warp_threads_k = 2; s->blocks_per_v_dim = 4;);
        /* 215: registered_nw1_wtk4_bpv1 */
        CASE(215, s->num_warps = 1; s->warp_threads_k = 4; s->blocks_per_v_dim = 1;);
        /* 216: registered_nw1_wtk4_bpv2 */
        CASE(216, s->num_warps = 1; s->warp_threads_k = 4; s->blocks_per_v_dim = 2;);
        /* 217: registered_nw1_wtk4_bpv4 */
        CASE(217, s->num_warps = 1; s->warp_threads_k = 4; s->blocks_per_v_dim = 4;);
        /* 218: registered_nw1_wtk4_bpv8 */
        CASE(218, s->num_warps = 1; s->warp_threads_k = 4;);
        /* 219: registered_nw1_wtk8_bpv1 */
        CASE(219, s->num_warps = 1; s->warp_threads_k = 8; s->blocks_per_v_dim = 1;);
        /* 220: registered_nw1_wtk8_bpv2 */
        CASE(220, s->num_warps = 1; s->warp_threads_k = 8; s->blocks_per_v_dim = 2;);
        /* 221: registered_nw1_wtk8_bpv4 */
        CASE(221, s->num_warps = 1; s->warp_threads_k = 8; s->blocks_per_v_dim = 4;);
        /* 222: registered_nw1_wtk8_bpv8 */
        CASE(222, s->num_warps = 1; s->warp_threads_k = 8;);
        /* 223: registered_nw1_wtk8_bpv16 */
        CASE(223, s->num_warps = 1; s->warp_threads_k = 8; s->blocks_per_v_dim = 16;);
        /* 224: registered_nw1_wtk16_bpv1 */
        CASE(224, s->num_warps = 1; s->blocks_per_v_dim = 1;);
        /* 225: registered_nw1_wtk16_bpv2 */
        CASE(225, s->num_warps = 1; s->blocks_per_v_dim = 2;);
        /* 226: registered_nw1_wtk16_bpv4 */
        CASE(226, s->num_warps = 1; s->blocks_per_v_dim = 4;);
        /* 227: registered_nw1_wtk16_bpv8 */
        CASE(227, s->num_warps = 1;);
        /* 228: registered_nw1_wtk16_bpv16 */
        CASE(228, s->num_warps = 1; s->blocks_per_v_dim = 16;);
        /* 229: registered_nw1_wtk16_bpv32 */
        CASE(229, s->num_warps = 1; s->blocks_per_v_dim = 32;);
        /* 230: registered_nw2_wtk1_bpv1 */
        CASE(230, s->warp_threads_k = 1; s->blocks_per_v_dim = 1;);
        /* 231: registered_nw2_wtk2_bpv1 */
        CASE(231, s->warp_threads_k = 2; s->blocks_per_v_dim = 1;);
        /* 232: registered_nw2_wtk2_bpv2 */
        CASE(232, s->warp_threads_k = 2; s->blocks_per_v_dim = 2;);
        /* 233: registered_nw2_wtk4_bpv1 */
        CASE(233, s->warp_threads_k = 4; s->blocks_per_v_dim = 1;);
        /* 234: registered_nw2_wtk4_bpv2 */
        CASE(234, s->warp_threads_k = 4; s->blocks_per_v_dim = 2;);
        /* 235: registered_nw2_wtk4_bpv4 */
        CASE(235, s->warp_threads_k = 4; s->blocks_per_v_dim = 4;);
        /* 236: registered_nw2_wtk8_bpv1 */
        CASE(236, s->warp_threads_k = 8; s->blocks_per_v_dim = 1;);
        /* 237: registered_nw2_wtk8_bpv2 */
        CASE(237, s->warp_threads_k = 8; s->blocks_per_v_dim = 2;);
        /* 238: registered_nw2_wtk8_bpv4 */
        CASE(238, s->warp_threads_k = 8; s->blocks_per_v_dim = 4;);
        /* 239: registered_nw2_wtk8_bpv8 */
        CASE(239, s->warp_threads_k = 8;);
        /* 240: registered_nw2_wtk16_bpv1 */
        CASE(240, s->blocks_per_v_dim = 1;);
        /* 241: registered_nw2_wtk16_bpv2 */
        CASE(241, s->blocks_per_v_dim = 2;);
        /* 242: registered_nw2_wtk16_bpv4 */
        CASE(242, s->blocks_per_v_dim = 4;);
        /* 243: registered_nw4_wtk2_bpv1 */
        CASE(243, s->num_warps = 4; s->warp_threads_k = 2; s->blocks_per_v_dim = 1;);
        /* 244: registered_nw4_wtk4_bpv1 */
        CASE(244, s->num_warps = 4; s->warp_threads_k = 4; s->blocks_per_v_dim = 1;);
        /* 245: registered_nw4_wtk4_bpv2 */
        CASE(245, s->num_warps = 4; s->warp_threads_k = 4; s->blocks_per_v_dim = 2;);
        /* 246: registered_nw4_wtk8_bpv1 */
        CASE(246, s->num_warps = 4; s->warp_threads_k = 8; s->blocks_per_v_dim = 1;);
        /* 247: registered_nw4_wtk8_bpv2 */
        CASE(247, s->num_warps = 4; s->warp_threads_k = 8; s->blocks_per_v_dim = 2;);
        /* 248: registered_nw4_wtk8_bpv4 */
        CASE(248, s->num_warps = 4; s->warp_threads_k = 8; s->blocks_per_v_dim = 4;);
        /* 249: registered_nw4_wtk16_bpv2 */
        CASE(249, s->num_warps = 4; s->blocks_per_v_dim = 2;);
        /* 250: registered_nw4_wtk16_bpv4 */
        CASE(250, s->num_warps = 4; s->blocks_per_v_dim = 4;);
        /* 251: registered_nw4_wtk16_bpv8 */
        CASE(251, s->num_warps = 4;);
        /* 252: registered_nw8_wtk4_bpv1 */
        CASE(252, s->num_warps = 8; s->warp_threads_k = 4; s->blocks_per_v_dim = 1;);
        /* 253: registered_nw8_wtk8_bpv1 */
        CASE(253, s->num_warps = 8; s->warp_threads_k = 8; s->blocks_per_v_dim = 1;);
        /* 254: registered_nw8_wtk8_bpv2 */
        CASE(254, s->num_warps = 8; s->warp_threads_k = 8; s->blocks_per_v_dim = 2;);
        /* 255: registered_nw8_wtk16_bpv2 */
        CASE(255, s->num_warps = 8; s->blocks_per_v_dim = 2;);
        /* 256: registered_nw8_wtk16_bpv4 */
        CASE(256, s->num_warps = 8; s->blocks_per_v_dim = 4;);
        /* 257: registered_nw16_wtk8_bpv1 */
        CASE(257, s->num_warps = 16; s->warp_threads_k = 8; s->blocks_per_v_dim = 1;);
        /* 258: registered_nw16_wtk16_bpv1 */
        CASE(258, s->num_warps = 16; s->blocks_per_v_dim = 1;);
        /* 259: registered_nw16_wtk16_bpv2 */
        CASE(259, s->num_warps = 16; s->blocks_per_v_dim = 2;);
        /* 260: registered_kda_nw1_wtk16_bpv8 */
        CASE(260, s->gate_kind = "kda"; s->num_warps = 1;);
        /* 261: registered_kda_nw1_wtk16_bpv16 */
        CASE(261, s->gate_kind = "kda"; s->num_warps = 1; s->blocks_per_v_dim = 16;);
        /* 262: registered_kda_nw4_wtk8_bpv1 */
        CASE(262, s->gate_kind = "kda"; s->num_warps = 4; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;);
        /* 263: registered_kda_nw1_wtk1_bpv1 */
        CASE(263, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 1;
             s->blocks_per_v_dim = 1;);
        /* 264: registered_kda_nw1_wtk1_bpv2 */
        CASE(264, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 1;
             s->blocks_per_v_dim = 2;);
        /* 265: registered_kda_nw1_wtk2_bpv1 */
        CASE(265, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 2;
             s->blocks_per_v_dim = 1;);
        /* 266: registered_kda_nw1_wtk2_bpv2 */
        CASE(266, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 2;
             s->blocks_per_v_dim = 2;);
        /* 267: registered_kda_nw1_wtk2_bpv4 */
        CASE(267, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 2;
             s->blocks_per_v_dim = 4;);
        /* 268: registered_kda_nw1_wtk4_bpv1 */
        CASE(268, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;);
        /* 269: registered_kda_nw1_wtk4_bpv2 */
        CASE(269, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 2;);
        /* 270: registered_kda_nw1_wtk4_bpv4 */
        CASE(270, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 4;);
        /* 271: registered_kda_nw1_wtk4_bpv8 */
        CASE(271, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 4;);
        /* 272: registered_kda_nw1_wtk8_bpv1 */
        CASE(272, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;);
        /* 273: registered_kda_nw1_wtk8_bpv2 */
        CASE(273, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;);
        /* 274: registered_kda_nw1_wtk8_bpv4 */
        CASE(274, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 4;);
        /* 275: registered_kda_nw1_wtk8_bpv8 */
        CASE(275, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 8;);
        /* 276: registered_kda_nw1_wtk8_bpv16 */
        CASE(276, s->gate_kind = "kda"; s->num_warps = 1; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 16;);
        /* 277: registered_kda_nw1_wtk16_bpv1 */
        CASE(277, s->gate_kind = "kda"; s->num_warps = 1; s->blocks_per_v_dim = 1;);
        /* 278: registered_kda_nw1_wtk16_bpv2 */
        CASE(278, s->gate_kind = "kda"; s->num_warps = 1; s->blocks_per_v_dim = 2;);
        /* 279: registered_kda_nw1_wtk16_bpv4 */
        CASE(279, s->gate_kind = "kda"; s->num_warps = 1; s->blocks_per_v_dim = 4;);
        /* 280: registered_kda_nw1_wtk16_bpv32 */
        CASE(280, s->gate_kind = "kda"; s->num_warps = 1; s->blocks_per_v_dim = 32;);
        /* 281: registered_kda_nw2_wtk1_bpv1 */
        CASE(281, s->gate_kind = "kda"; s->warp_threads_k = 1; s->blocks_per_v_dim = 1;);
        /* 282: registered_kda_nw2_wtk2_bpv1 */
        CASE(282, s->gate_kind = "kda"; s->warp_threads_k = 2; s->blocks_per_v_dim = 1;);
        /* 283: registered_kda_nw2_wtk2_bpv2 */
        CASE(283, s->gate_kind = "kda"; s->warp_threads_k = 2; s->blocks_per_v_dim = 2;);
        /* 284: registered_kda_nw2_wtk4_bpv1 */
        CASE(284, s->gate_kind = "kda"; s->warp_threads_k = 4; s->blocks_per_v_dim = 1;);
        /* 285: registered_kda_nw2_wtk4_bpv2 */
        CASE(285, s->gate_kind = "kda"; s->warp_threads_k = 4; s->blocks_per_v_dim = 2;);
        /* 286: registered_kda_nw2_wtk4_bpv4 */
        CASE(286, s->gate_kind = "kda"; s->warp_threads_k = 4; s->blocks_per_v_dim = 4;);
        /* 287: registered_kda_nw2_wtk8_bpv1 */
        CASE(287, s->gate_kind = "kda"; s->warp_threads_k = 8; s->blocks_per_v_dim = 1;);
        /* 288: registered_kda_nw2_wtk8_bpv2 */
        CASE(288, s->gate_kind = "kda"; s->warp_threads_k = 8; s->blocks_per_v_dim = 2;);
        /* 289: registered_kda_nw2_wtk8_bpv4 */
        CASE(289, s->gate_kind = "kda"; s->warp_threads_k = 8; s->blocks_per_v_dim = 4;);
        /* 290: registered_kda_nw2_wtk8_bpv8 */
        CASE(290, s->gate_kind = "kda"; s->warp_threads_k = 8;);
        /* 291: registered_kda_nw2_wtk16_bpv1 */
        CASE(291, s->gate_kind = "kda"; s->blocks_per_v_dim = 1;);
        /* 292: registered_kda_nw2_wtk16_bpv2 */
        CASE(292, s->gate_kind = "kda"; s->blocks_per_v_dim = 2;);
        /* 293: registered_kda_nw2_wtk16_bpv4 */
        CASE(293, s->gate_kind = "kda"; s->blocks_per_v_dim = 4;);
        /* 294: registered_kda_nw2_wtk16_bpv8 */
        CASE(294, s->gate_kind = "kda";);
        /* 295: registered_kda_nw2_wtk16_bpv16 */
        CASE(295, s->gate_kind = "kda"; s->blocks_per_v_dim = 16;);
        /* 296: registered_kda_nw4_wtk2_bpv1 */
        CASE(296, s->gate_kind = "kda"; s->num_warps = 4; s->warp_threads_k = 2;
             s->blocks_per_v_dim = 1;);
        /* 297: registered_kda_nw4_wtk4_bpv1 */
        CASE(297, s->gate_kind = "kda"; s->num_warps = 4; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;);
        /* 298: registered_kda_nw4_wtk4_bpv2 */
        CASE(298, s->gate_kind = "kda"; s->num_warps = 4; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 2;);
        /* 299: registered_kda_nw4_wtk8_bpv2 */
        CASE(299, s->gate_kind = "kda"; s->num_warps = 4; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;);
        /* 300: registered_kda_nw4_wtk8_bpv4 */
        CASE(300, s->gate_kind = "kda"; s->num_warps = 4; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 4;);
        /* 301: registered_kda_nw4_wtk16_bpv1 */
        CASE(301, s->gate_kind = "kda"; s->num_warps = 4; s->blocks_per_v_dim = 1;);
        /* 302: registered_kda_nw4_wtk16_bpv2 */
        CASE(302, s->gate_kind = "kda"; s->num_warps = 4; s->blocks_per_v_dim = 2;);
        /* 303: registered_kda_nw4_wtk16_bpv4 */
        CASE(303, s->gate_kind = "kda"; s->num_warps = 4; s->blocks_per_v_dim = 4;);
        /* 304: registered_kda_nw4_wtk16_bpv8 */
        CASE(304, s->gate_kind = "kda"; s->num_warps = 4;);
        /* 305: registered_kda_nw8_wtk4_bpv1 */
        CASE(305, s->gate_kind = "kda"; s->num_warps = 8; s->warp_threads_k = 4;
             s->blocks_per_v_dim = 1;);
        /* 306: registered_kda_nw8_wtk8_bpv1 */
        CASE(306, s->gate_kind = "kda"; s->num_warps = 8; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;);
        /* 307: registered_kda_nw8_wtk8_bpv2 */
        CASE(307, s->gate_kind = "kda"; s->num_warps = 8; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;);
        /* 308: registered_kda_nw8_wtk16_bpv1 */
        CASE(308, s->gate_kind = "kda"; s->num_warps = 8; s->blocks_per_v_dim = 1;);
        /* 309: registered_kda_nw8_wtk16_bpv2 */
        CASE(309, s->gate_kind = "kda"; s->num_warps = 8; s->blocks_per_v_dim = 2;);
        /* 310: registered_kda_nw8_wtk16_bpv4 */
        CASE(310, s->gate_kind = "kda"; s->num_warps = 8; s->blocks_per_v_dim = 4;);
        /* 311: registered_kda_nw16_wtk8_bpv1 */
        CASE(311, s->gate_kind = "kda"; s->num_warps = 16; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;);
        /* 312: registered_kda_nw16_wtk16_bpv1 */
        CASE(312, s->gate_kind = "kda"; s->num_warps = 16; s->blocks_per_v_dim = 1;);
        /* 313: registered_kda_nw16_wtk16_bpv2 */
        CASE(313, s->gate_kind = "kda"; s->num_warps = 16; s->blocks_per_v_dim = 2;);
        /* 314: auto_gdn_plain_stbf16 */
        CASE(314, s->num_v_heads = 16; s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;);
        /* 315: auto_gdn_plain_stf16 */
        CASE(315, s->num_v_heads = 16; s->state_dtype = "f16"; s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;);
        /* 316: auto_gdn_plain_stf32 */
        CASE(316, s->num_v_heads = 16; s->state_dtype = "f32"; s->blocks_per_v_dim = 16;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->interleave_cols = true;);
        /* 317: auto_gdn_cv_rn_stbf16 */
        CASE(317, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 318: auto_gdn_cv_rn_stf16 */
        CASE(318, s->num_v_heads = 16; s->state_dtype = "f16"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->conv_once = true;
             s->norm_gate_once = true;
             s->out_lds = true;);
        /* 319: auto_gdn_cv_rn_stf32 */
        CASE(319, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->conv_once = true;
             s->out_lds = true;
             s->waves_per_eu = 4;);
        /* 320: auto_gdn_cv_stbf16 */
        CASE(320, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->conv_once = true;);
        /* 321: auto_gdn_cv_stf32 */
        CASE(321, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->conv_once = true;
             s->waves_per_eu = 4;);
        /* 322: auto_gdn_rn_stbf16 */
        CASE(322, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->out_lds = true;);
        /* 323: auto_gdn_rn_stf32 */
        CASE(323, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->out_lds = true;
             s->waves_per_eu = 4;);
        /* 324: auto_gdn_rn_gqa_stbf16 */
        CASE(324, s->num_warps = 4; s->blocks_per_v_dim = 1; s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->out_lds = true;);
        /* 325: auto_gdn_rn_gqa_stf32 */
        CASE(325, s->state_dtype = "f32"; s->num_warps = 8; s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->out_lds = true;
             s->waves_per_eu = 4;);
        /* 326: auto_kda_plain_stbf16 */
        CASE(326, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 1;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->waves_per_eu = 4;);
        /* 327: auto_kda_plain_stf16 */
        CASE(327, s->num_v_heads = 16; s->state_dtype = "f16"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->waves_per_eu = 4;);
        /* 328: auto_kda_plain_stf32 */
        CASE(328, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 1;
             s->blocks_per_v_dim = 16;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;);
        /* 329: auto_kda_cv_rn_stbf16 */
        CASE(329, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->conv_once = true;
             s->out_lds = true;);
        /* 330: auto_kda_cv_rn_stf16 */
        CASE(330, s->num_v_heads = 16; s->state_dtype = "f16"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->conv_once = true;
             s->out_lds = true;);
        /* 331: auto_kda_cv_rn_stf32 */
        CASE(331, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->conv_once = true;
             s->out_lds = true;);
        /* 332: auto_kda_cv_stbf16 */
        CASE(332, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->conv_once = true;);
        /* 333: auto_kda_cv_stf32 */
        CASE(333, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->conv_once = true;);
        /* 334: auto_kda_rn_stbf16 */
        CASE(334, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->out_lds = true;);
        /* 335: auto_kda_rn_stf32 */
        CASE(335, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->out_lds = true;);
        /* 336: auto_kda_rn_gqa_stbf16 */
        CASE(336, s->gate_kind = "kda"; s->num_warps = 4; s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->out_lds = true;);
        /* 337: auto_kda_rn_gqa_stf32 */
        CASE(337, s->state_dtype = "f32"; s->gate_kind = "kda"; s->num_warps = 4;
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_out_norm = true;
             s->state_load_hint = "streaming";
             s->state_store_hint = "streaming";
             s->dpp_reduce = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->out_lds = true;);
        /* 338: knob_state_saddr */
        CASE(338, s->state_saddr = true;);
        /* 339: knob_state_saddr_interleave_cols_stf32 */
        CASE(339, s->state_dtype = "f32"; s->interleave_cols = true; s->state_saddr = true;);
        /* 340: knob_state_saddr_gdn_stbf16_fused_cv_rn */
        CASE(340, s->num_v_heads = 16; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_saddr = true;);
        /* 341: knob_state_saddr_gdn_stf32_plain */
        CASE(341, s->state_dtype = "f32"; s->state_saddr = true;);
        /* 342: knob_state_saddr_gdn_stf32_fused_cv_rn */
        CASE(342, s->num_v_heads = 16; s->state_dtype = "f32"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_saddr = true;);
        /* 343: knob_state_saddr_kda_stbf16_plain */
        CASE(343, s->gate_kind = "kda"; s->state_saddr = true;);
        /* 344: knob_state_saddr_kda_stbf16_fused_cv_rn */
        CASE(344, s->num_v_heads = 16; s->gate_kind = "kda"; s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_saddr = true;);
        /* 345: knob_state_saddr_kda_stf32_plain */
        CASE(345, s->state_dtype = "f32"; s->gate_kind = "kda"; s->state_saddr = true;);
        /* 346: knob_state_saddr_kda_stf32_fused_cv_rn */
        CASE(346, s->num_v_heads = 16; s->state_dtype = "f32"; s->gate_kind = "kda";
             s->num_warps = 4;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_saddr = true;);
        /* 347: knob_state_saddr_dk64dv64_plain */
        CASE(347, s->head_k_dim = 64; s->head_v_dim = 64; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 2;
             s->state_saddr = true;);
        /* 348: knob_state_saddr_dk64dv64_fused_cv_rn */
        CASE(348, s->num_v_heads = 16; s->head_k_dim = 64; s->head_v_dim = 64;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->warp_threads_k = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_saddr = true;);
        /* 349: knob_state_saddr_dk256dv256_plain */
        CASE(349, s->head_k_dim = 256; s->head_v_dim = 256; s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->state_saddr = true;);
        /* 350: knob_state_saddr_dk256dv256_fused_cv_rn */
        CASE(350, s->num_v_heads = 16; s->head_k_dim = 256; s->head_v_dim = 256;
             s->state_dtype = "f32";
             s->gate_kind = "kda";
             s->num_warps = 8;
             s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;
             s->state_saddr = true;);
        /* 351: extra_kda_lower_bound */
        CASE(351, s->gate_kind = "kda"; s->lower_bound = -3.5;);
        /* 352: extra_kda_simple_lower_bound */
        CASE(352, s->gate_kind = "kda"; s->lower_bound = -2.25; s->simple = true;);
        /* 353: extra_f16_io_bf16_state_fused */
        CASE(353, s->num_v_heads = 16; s->dtype = "f16"; s->num_warps = 4; s->blocks_per_v_dim = 1;
             s->fuse_conv = true;
             s->fuse_out_norm = true;);
        /* 354: extra_dpp_reduce_wtk32_dk256 */
        CASE(354, s->head_k_dim = 256; s->num_warps = 1; s->warp_threads_k = 32;
             s->blocks_per_v_dim = 2;
             s->dpp_reduce = true;);
        /* 355: extra_simple_kda_nofg_nol2 */
        CASE(355, s->use_qk_l2norm = false; s->gate_kind = "kda"; s->fuse_gate = false;
             s->simple = true;);
        /* 356: extra_simple_inert_knobs_wpe8 */
        CASE(356, s->simple = true; s->dpp_reduce = true; s->xcd_remap = true;
             s->stream_rows = true;
             s->interleave_cols = true;
             s->waves_per_eu = 8;);
        /* 357: extra_custom_name */
        CASE(357, s->name = "custom_gdn_decode";);
        /* 358: invalid_unknown_arch */
        CASE(358, c->arch = "gfx000";);
        /* 359: invalid_wave_size_mismatch */
        CASE(359, s->wave_size = 32;);
        /* 360: invalid_dtype */
        CASE(360, s->dtype = "f32";);
        /* 361: invalid_state_dtype */
        CASE(361, s->state_dtype = "i8";);
        /* 362: invalid_gate_kind */
        CASE(362, s->gate_kind = "foo";);
        /* 363: invalid_gdn_nofg */
        CASE(363, s->fuse_gate = false;);
        /* 364: invalid_state_load_hint */
        CASE(364, s->state_load_hint = "nontemporal";);
        /* 365: invalid_state_store_hint */
        CASE(365, s->state_store_hint = "STREAMING";);
        /* 366: invalid_row_loads */
        CASE(366, s->row_loads = "early";);
        /* 367: invalid_waves_per_eu_neg */
        CASE(367, s->waves_per_eu = -1;);
        /* 368: invalid_waves_per_eu_high */
        CASE(368, s->waves_per_eu = 9;);
        /* 369: invalid_conv_once_requires_fuse_conv */
        CASE(369, s->conv_once = true;);
        /* 370: invalid_norm_gate_once_requires_fuse_out_norm */
        CASE(370, s->norm_gate_once = true;);
        /* 371: invalid_out_lds_requires_fuse_out_norm */
        CASE(371, s->out_lds = true;);
        /* 372: invalid_norm_gate_once_requires_conv_once */
        CASE(372, s->blocks_per_v_dim = 1; s->fuse_out_norm = true; s->norm_gate_once = true;);
        /* 373: invalid_fuse_conv_simple */
        CASE(373, s->num_v_heads = 16; s->blocks_per_v_dim = 1; s->simple = true;
             s->fuse_conv = true;);
        /* 374: invalid_fuse_out_norm_simple */
        CASE(374, s->blocks_per_v_dim = 1; s->simple = true; s->fuse_out_norm = true;);
        /* 375: invalid_fuse_conv_bpv */
        CASE(375, s->num_v_heads = 16; s->blocks_per_v_dim = 2; s->fuse_conv = true;);
        /* 376: invalid_fuse_out_norm_bpv */
        CASE(376, s->blocks_per_v_dim = 2; s->fuse_out_norm = true;);
        /* 377: invalid_fuse_conv_heads */
        CASE(377, s->blocks_per_v_dim = 1; s->fuse_conv = true;);
        /* 378: invalid_kda_lower_bound_zero */
        CASE(378, s->gate_kind = "kda"; s->lower_bound = 0.0;);
        /* 379: invalid_kda_lower_bound_pos */
        CASE(379, s->gate_kind = "kda"; s->lower_bound = 1.5;);
        /* 380: invalid_kda_lower_bound_nan */
        CASE(380, s->gate_kind = "kda"; s->lower_bound = (double)NAN;);
        /* 381: invalid_kda_lower_bound_neginf */
        CASE(381, s->gate_kind = "kda"; s->lower_bound = -(double)INFINITY;);
        /* 382: invalid_num_k_heads_zero */
        CASE(382, s->num_k_heads = 0;);
        /* 383: invalid_num_v_heads_zero */
        CASE(383, s->num_v_heads = 0;);
        /* 384: invalid_head_k_dim_zero */
        CASE(384, s->head_k_dim = 0;);
        /* 385: invalid_head_v_dim_neg */
        CASE(385, s->head_v_dim = -8;);
        /* 386: invalid_heads_not_divisible */
        CASE(386, s->num_k_heads = 6; s->num_v_heads = 16;);
        /* 387: invalid_head_k_dim_mod */
        CASE(387, s->head_k_dim = 12;);
        /* 388: invalid_head_v_dim_mod */
        CASE(388, s->head_v_dim = 12;);
        /* 389: invalid_block_size_simple */
        CASE(389, s->head_v_dim = 2048; s->simple = true;);
        /* 390: invalid_block_size_warp_tiled */
        CASE(390, s->num_warps = 32;);
        /* 391: invalid_num_warps_zero */
        CASE(391, s->num_warps = 0;);
        /* 392: invalid_warp_threads_k_zero */
        CASE(392, s->warp_threads_k = 0;);
        /* 393: invalid_blocks_per_v_dim_zero */
        CASE(393, s->blocks_per_v_dim = 0;);
        /* 394: invalid_wave_size_mod_wtk */
        CASE(394, s->warp_threads_k = 12;);
        /* 395: invalid_head_k_dim_mod_warp_tile_k */
        CASE(395, s->head_k_dim = 64;);
        /* 396: invalid_head_v_dim_mod_bpv */
        CASE(396, s->blocks_per_v_dim = 3;);
        /* 397: invalid_tile_v_mod_wgroup_v */
        CASE(397, s->num_warps = 4; s->warp_threads_k = 8;);
        /* 398: extra_kda_lower_bound_m1 */
        CASE(398, s->gate_kind = "kda"; s->lower_bound = -1.0;);
        /* 399: extra_kda_lower_bound_m1_7th_digit */
        CASE(399, s->gate_kind = "kda"; s->lower_bound = -1.0000001;);
        /* 400: extra_kda_lower_bound_exp_7th_digit */
        CASE(400, s->gate_kind = "kda"; s->lower_bound = -1.0000001e-05;);
        /* 401: invalid_waves_per_eu_int32_max_plus_1. The C spec's int cannot hold
         * 2**31, so the case carries the wide value beside the spec and main()
         * refuses it with the pybind bridge's text (the C ABI never sees it). */
        CASE(401, c->has_wide_waves_per_eu = true; c->wide_waves_per_eu = 2147483648LL;);
        /* 402: invalid_waves_per_eu_int32_min_minus_1 (wide, as 401) */
        CASE(402, c->has_wide_waves_per_eu = true; c->wide_waves_per_eu = -2147483649LL;);
    default:
        return -1;
    }

#undef CASE
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2 || argc > 3)
    {
        fprintf(stderr, "usage: %s <config_index 0..402> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    const char* mode = argc == 3 ? argv[2] : "ll";
    if(strcmp(mode, "ll") && strcmp(mode, "ir") && strcmp(mode, "verify"))
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    char* end = NULL;
    long idx = strtol(argv[1], &end, 10);
    gdn_case_t c;
    if(end == argv[1] || *end || make_case(idx, &c) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 1;
    }
    if(c.has_wide_waves_per_eu)
    {
        fprintf(stderr,
                "builder error: invalid gdn_decode spec for %s: waves_per_eu out of 32-bit int "
                "range, got %lld\n",
                c.arch,
                c.wide_waves_per_eu);
        return 1;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_gfx950_gdn_decode_new(&b, &c.spec, c.arch);

    int rc = 0;
    if(!kernel)
    {
        const char* m = rocke_ir_builder_error(&b);
        char reason[1024] = "";
        if(m && strlen(m) == ROCKE_ERR_MSG_CAP - 1
           && !rocke_gfx950_gdn_decode_is_valid_spec(&c.spec, c.arch, reason, sizeof(reason))
           && reason[0] != '\0')
        {
            fprintf(stderr, "builder error: invalid gdn_decode spec for %s: %s\n", c.arch, reason);
        }
        else
        {
            fprintf(stderr, "builder error: %s\n", m ? m : "(no message)");
        }
        rc = 1;
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* diags = NULL;
        size_t n = 0;
        rocke_verify(kernel, &diags, &n);
        for(size_t i = 0; i < n; ++i)
        {
            char* text = rocke_diag_to_string(&diags[i]);
            if(text)
                puts(text);
            else
                rc = 1;
            free(text);
        }
        rocke_diags_free(diags, n);
    }
    else
    {
        char* text = NULL;
        rocke_status_t status
            = strcmp(mode, "ir") == 0
                  ? rocke_ir_serialize(kernel, &text)
                  : rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, c.arch, &text);
        if(status == ROCKE_OK && text)
            fputs(text, stdout);
        else
        {
            fprintf(stderr, "%s emission failed: status=%d\n", mode, (int)status);
            rc = 1;
        }
        free(text);
    }
    rocke_ir_builder_free(&b);
    return rc;
}
