/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_nchw_dgrad_emit.c -- C-side emitter for the
 * native-NCHW direct dgrad convolution parity harness. Selects one of N
 * sampled spec configs by argv[1] (the config index), builds
 * rocke_direct_nchw_dgrad_spec_t identically to the Python emitter
 * conv_direct_nchw_dgrad_emit.py, builds the kernel via
 * rocke_build_direct_nchw_dgrad_new and lowers via rocke_lower_kernel_to_llvm
 * (per-config arch, flavor AUTO), printing the .ll to stdout so the two outputs can be
 * byte-compared. Keep in lockstep with _CONFIGS in
 * conv_direct_nchw_dgrad_emit.py (same numbering, same coverage).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_direct_nchw_dgrad.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

static rocke_direct_conv_problem_t
    make_problem(int KH, int KW, int stride, int PAD, const char* dtype)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = 32;
    p.W = 32;
    p.groups = 1;
    p.cpg = 64;
    p.kpg = 64;
    p.KH = KH;
    p.KW = KW;
    p.PAD = PAD;
    p.stride = stride;
    p.dtype = dtype;
    return p;
}

/* The whole problem (the AOT grid configs of the coverage knobs). */
static rocke_direct_conv_problem_t make_problem_full(int N,
                                                     int H,
                                                     int W,
                                                     int groups,
                                                     int cpg,
                                                     int kpg,
                                                     int KH,
                                                     int KW,
                                                     int PAD,
                                                     int stride,
                                                     const char* dtype,
                                                     int dil_h,
                                                     int dil_w,
                                                     int pad_w)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = N;
    p.H = H;
    p.W = W;
    p.groups = groups;
    p.cpg = cpg;
    p.kpg = kpg;
    p.KH = KH;
    p.KW = KW;
    p.PAD = PAD;
    p.stride = stride;
    p.dtype = dtype;
    p.dil_h = dil_h;
    p.dil_w = dil_w;
    p.pad_w = pad_w;
    return p;
}

/* Fill the config for index `idx`. Returns 0 on success, -1 if unknown. */
static int make_cfg(int idx, rocke_direct_nchw_dgrad_spec_t* spec)
{
    *spec = rocke_direct_nchw_dgrad_spec_default();
    switch(idx)
    {
    case 0: /* baseline fp16 3x3 s1 p1, default knobs */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        break;
    case 1: /* bf16 3x3 s1 p1, default knobs */
        spec->problem = make_problem(3, 3, 1, 1, "bf16");
        break;
    case 2: /* fp16 3x3 s2 p1 */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        break;
    case 3: /* fp16 5x5 s1 p2, default knobs (pad=2) */
        spec->problem = make_problem(5, 5, 1, 2, "fp16");
        break;
    case 4: /* fp16 5x5 s2 p2, tile_i=4 (the default 8 spills at 5x5 stride 2) */
        spec->problem = make_problem(5, 5, 2, 2, "fp16");
        spec->tile_i = 4;
        break;
    case 5: /* fp16 3x3 s1 p0 (pad=0); W 34 so Wo = 32 stays a multiple of 8 */
        spec->problem = make_problem(3, 3, 1, 0, "fp16");
        spec->problem.W = 34;
        break;
    case 6: /* fp16 3x3 s1 p1, lds_pad=0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_pad = 0;
        break;
    case 7: /* fp16 3x3 s1 p1, stage_group=1 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->stage_group = 1;
        break;
    case 8: /* fp16 3x3 s1 p1, stage_group=2 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->stage_group = 2;
        break;
    case 9: /* fp16 3x3 s1 p1, stage_group=4 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->stage_group = 4;
        break;
    case 10: /* fp16 3x3 s2 p1, stage_group=1 */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->stage_group = 1;
        break;
    case 11: /* bf16 5x5 s2 p2, stage_group=2 + lds_pad=0 combined, tile_i=4 */
        spec->problem = make_problem(5, 5, 2, 2, "bf16");
        spec->stage_group = 2;
        spec->lds_pad = 0;
        spec->tile_i = 4;
        break;
    case 12: /* rejected by both engines: groups 2 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->problem.groups = 2;
        break;
    case 13: /* rejected by both engines: fp32 storage */
        spec->problem = make_problem(3, 3, 1, 1, "fp32");
        break;
    case 14: /* rejected by both engines: dilation 2 at stride 2 (a dilated
              * filter takes stride 1 only) */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->problem.dil_h = 2;
        spec->problem.dil_w = 2;
        break;
    case 15: /* rejected by both engines: stride 3 */
        spec->problem = make_problem(3, 3, 3, 1, "fp16");
        break;
    case 16: /* rejected by both engines: W 12 (not a multiple of 8) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->problem.W = 12;
        break;
    case 17: /* rejected by both engines: ck 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->ck = 0;
        break;
    case 18: /* rejected by both engines: waves_m 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_m = 0;
        break;
    case 19: /* rejected by both engines: waves_n 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_n = 0;
        break;
    case 20: /* rejected by both engines: tile_i 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_i = 0;
        break;
    case 21: /* rejected by both engines: tile_j 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_j = 0;
        break;
    case 22: /* rejected by both engines: tile_c 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_c = 0;
        break;
    case 23: /* rejected by both engines: waves_m -1 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_m = -1;
        break;
    case 24: /* rejected by both engines: wave_size 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->wave_size = 0;
        break;
    case 25: /* rejected by both engines: N 16384 makes X 2 GiB, past the
              * masked-access offset (the operand-size refusal) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->problem.N = 16384;
        break;
    case 26: /* rejected by both engines: lds_pad 2147483640 (ck + lds_pad
              * overflows an int; the LDS size is the refusal) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_pad = 2147483640;
        break;
    case 27: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail + stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->stage_group = 4;
        spec->w_tail = true;
        break;
    case 28: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_tail = true;
        break;
    case 29: /* fp16 3x3 s1 p1 C248 K248 W64: c_tail + stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->stage_group = 4;
        spec->c_tail = true;
        break;
    case 30: /* fp16 3x3 s1 p1 C248 K248 W64: c_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->c_tail = true;
        break;
    case 31: /* fp16 3x3 s1 p1 C252 K252 W64: c_mask + stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->stage_group = 4;
        spec->c_mask = true;
        break;
    case 32: /* fp16 3x3 s1 p1 C252 K252 W64: c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->c_mask = true;
        break;
    case 33: /* fp16 3x3 s1 p1 g4 C56 K56 W64: c_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 56, 56, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 34: /* fp16 3x3 s1 p1 g4 C56 K56 W65: w_tail + c_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 35: /* fp16 3x3 s1 p1 g4 C64 K64 W64: grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_c = 32;
        spec->atom = "16x16x32";
        spec->grouped = true;
        break;
    case 36: /* fp16 3x3 s1 p1 g4 C64 K64 W65: w_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_c = 32;
        spec->atom = "16x16x32";
        spec->w_tail = true;
        spec->grouped = true;
        break;
    case 37: /* fp16 3x3 s1 p1 g4 C4 K4 W64: c_mask + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 4, 4, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_c = 32;
        spec->ck = 8;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "32x32x8";
        spec->c_mask = true;
        spec->grouped = true;
        break;
    case 38: /* fp16 3x3 s2 p1 C256 K256 W65: w_tail + stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->lds_pad = 0;
        spec->stage_group = 4;
        spec->w_tail = true;
        break;
    case 39: /* fp16 3x3 s2 p1 C256 K256 W65: w_tail + stage_group 1 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->stage_group = 1;
        spec->w_tail = true;
        break;
    case 40: /* fp16 3x3 s2 p1 C248 K248 W64: c_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->c_tail = true;
        break;
    case 41: /* fp16 3x3 s2 p1 C248 K248 W64: c_tail + stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->stage_group = 4;
        spec->c_tail = true;
        break;
    case 42: /* fp16 3x3 s2 p1 g4 C56 K56 W64: c_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 56, 56, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 43: /* fp16 3x3 s2 p1 g4 C56 K56 W65: w_tail + c_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 44: /* fp16 3x3 s2 p1 g4 C64 K64 W64: grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 64, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_c = 32;
        spec->atom = "16x16x32";
        spec->grouped = true;
        break;
    case 45: /* fp16 3x3 s2 p1 g4 C64 K64 W65: w_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 64, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_c = 32;
        spec->atom = "16x16x32";
        spec->w_tail = true;
        spec->grouped = true;
        break;
    case 46: /* fp16 1x1 s2 p0 C256 K256 W65: w_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 1, 1, 0, 2, "fp16", 1, 1, -1);
        spec->w_tail = true;
        break;
    case 47: /* fp16 1x7 s1 p0/3 C256 K256 W65: w_tail + stage_group 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->stage_group = 2;
        spec->w_tail = true;
        break;
    case 48: /* fp16 1x7 s1 p0/3 C256 K256 W65: w_tail + stage_group 1 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->stage_group = 1;
        spec->w_tail = true;
        break;
    case 49: /* fp16 1x7 s1 p0/3 C252 K252 W64: c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->tile_c = 32;
        spec->ck = 8;
        spec->waves_m = 1;
        spec->waves_n = 1;
        spec->atom = "32x32x8";
        spec->c_mask = true;
        break;
    case 50: /* fp16 7x1 s1 p3/0 C256 K256 W65: w_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 7, 1, 3, 1, "fp16", 1, 1, 0);
        spec->w_tail = true;
        break;
    case 51: /* fp16 7x1 s1 p3/0 C256 K256 W65: w_tail + stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 7, 1, 3, 1, "fp16", 1, 1, 0);
        spec->stage_group = 4;
        spec->w_tail = true;
        break;
    case 52: /* fp16 3x3 s1 p2 d2x2 C256 K256 W64: stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->stage_group = 4;
        break;
    case 53: /* fp16 3x3 s1 p2 d2x2 C256 K256 W65: w_tail + stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->stage_group = 4;
        spec->w_tail = true;
        break;
    case 54: /* fp16 3x3 s1 p2 d2x2 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        break;
    case 55: /* fp16 3x3 s1 p2 d2x2 C256 K256 W65: w_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->w_tail = true;
        break;
    case 56: /* fp16 3x3 s1 p12 d12x12 C256 K256 W64: row_bands (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 12, 1, "fp16", 12, 12, -1);
        spec->tile_i = 2;
        spec->tile_j = 128;
        spec->tile_c = 128;
        spec->ck = 16;
        spec->row_bands = true;
        break;
    case 57: /* fp16 3x3 s1 p12 d12x12 C256 K256 W65: w_tail + row_bands (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 12, 1, "fp16", 12, 12, -1);
        spec->tile_i = 2;
        spec->tile_j = 128;
        spec->tile_c = 128;
        spec->ck = 16;
        spec->w_tail = true;
        spec->row_bands = true;
        break;
    case 58: /* fp16 1x3 s1 p0/3 d1x3 C256 K256 W64: stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 3, 0, 1, "fp16", 1, 3, 3);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->waves_n = 1;
        spec->stage_group = 4;
        break;
    case 59: /* fp16 1x3 s1 p0/3 d1x3 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 3, 0, 1, "fp16", 1, 3, 3);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->waves_m = 4;
        spec->waves_n = 1;
        spec->atom = "16x16x32";
        break;
    case 60: /* fp16 1x3 s1 p0/5 d1x5 C256 K256 W64: stage_group 4 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 3, 0, 1, "fp16", 1, 5, 5);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->waves_n = 1;
        spec->stage_group = 4;
        break;
    case 61: /* fp16 1x3 s1 p0/5 d1x5 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 3, 0, 1, "fp16", 1, 5, 5);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->waves_m = 4;
        spec->waves_n = 1;
        spec->atom = "16x16x32";
        break;
    case 62: /* bf16 3x3 s1 p1 g4 C56 K56 W65: w_tail + c_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 63: /* bf16 3x3 s1 p12 d12x12 C256 K256 W65: w_tail + row_bands (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 12, 1, "bf16", 12, 12, -1);
        spec->tile_i = 2;
        spec->tile_j = 128;
        spec->tile_c = 128;
        spec->ck = 16;
        spec->w_tail = true;
        spec->row_bands = true;
        break;
    case 64: /* bf16 1x7 s1 p0/3 C252 K252 W64: c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 1, 7, 0, 1, "bf16", 1, 1, 3);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->tile_c = 32;
        spec->ck = 8;
        spec->waves_m = 1;
        spec->waves_n = 1;
        spec->atom = "32x32x8";
        spec->c_mask = true;
        break;
    case 65: /* bf16 3x3 s2 p1 g4 C56 K56 W65: w_tail + c_tail + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 2, "bf16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 66: /* rejected by both engines: w_tail on a Wo % 8 == 0 row. */
        spec->problem = make_problem_full(1, 64, 64, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_tail = true;
        break;
    case 67: /* rejected by both engines: c_mask and c_tail together. */
        spec->problem = make_problem_full(1, 64, 64, 1, 64, 60, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->atom = "32x32x8";
        spec->ck = 8;
        spec->c_mask = true;
        spec->c_tail = true;
        break;
    case 68: /* rejected by both engines: row_bands at stride 2. */
        spec->problem = make_problem_full(1, 64, 64, 1, 64, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->row_bands = true;
        break;
    case 69: /* fp16 3x3 s1 p1 C64 K64 W32: w_kcyx. */
        spec->problem = make_problem_full(2, 32, 32, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        break;
    case 70: /* fp16 3x3 s2 p1 C64 K96 W32: w_kcyx. */
        spec->problem = make_problem_full(1, 32, 32, 1, 64, 96, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->tile_i = 4;
        break;
    case 71: /* fp16 3x3 s1 p1 g4 C128 K128 W32: w_kcyx + grouped. */
        spec->problem = make_problem_full(1, 32, 32, 4, 32, 32, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->grouped = true;
        spec->atom = "16x16x32";
        spec->tile_c = 32;
        break;
    case 72: /* bf16 3x3 s1 p1 C64 K48 W32: w_kcyx + c_tail. */
        spec->problem = make_problem_full(1, 32, 32, 1, 64, 48, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->c_tail = true;
        break;
    case 73: /* fp16 3x3 s1 p1 C64 K64 W30: w_kcyx + w_tail. */
        spec->problem = make_problem_full(1, 30, 30, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->w_tail = true;
        break;
    case 74: /* fp16 1x11 s1 p0/15 d1x3 C64 K64 W256: w_kcyx (dilated). */
        spec->problem = make_problem_full(1, 1, 256, 1, 64, 64, 1, 11, 0, 1, "fp16", 1, 3, 15);
        spec->w_kcyx = true;
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->waves_n = 1;
        spec->tile_c = 32;
        spec->atom = "16x16x32";
        break;
    case 75: /* fp16 3x3 s1 p1 C64 K64 W32: w_kcyx + atom 16x16x16 (4-element fragments). */
        spec->problem = make_problem_full(1, 32, 32, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->atom = "16x16x16";
        spec->ck = 16;
        spec->tile_c = 32;
        break;
    case 76: /* rejected by both engines: w_kcyx with c_mask. */
        spec->problem = make_problem_full(1, 16, 16, 1, 64, 3, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->atom = "32x32x8";
        spec->ck = 8;
        spec->c_mask = true;
        break;
    case 77: /* rejected by both engines: w_kcyx with C * KH * KW % 8 != 0. */
        spec->problem = make_problem_full(1, 16, 16, 1, 3, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        break;
    case 78: /* fp16 3x3 s2 p1 C3 K32 W64: tap_gemm 3 (AOT grid row). */
        spec->problem = make_problem_full(2, 64, 64, 1, 3, 32, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 64;
        break;
    case 79: /* bf16 3x3 s2 p0 C3 K32 W35: tap_gemm 3 + w_tail (odd W, AOT grid row). */
        spec->problem = make_problem_full(1, 35, 35, 1, 3, 32, 3, 3, 0, 2, "bf16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 64;
        spec->w_tail = true;
        break;
    case 80: /* fp16 7x7 s2 p3 C3 K64 W64: tap_gemm 3, tg_ng 1, tg_kchunks 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 3, 64, 7, 7, 3, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 8;
        spec->tile_j = 32;
        spec->tg_ng = 1;
        spec->tg_kchunks = 2;
        break;
    case 81: /* bf16 3x3 s2 p1 C3 K32 W64: tap_gemm 3, tg_ng 1, 8 waves (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 3, 32, 3, 3, 1, 2, "bf16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 8;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 8;
        spec->tile_j = 64;
        spec->tg_ng = 1;
        break;
    case 82: /* fp16 3x3 s2 p1 C1 K64 W32: tap_gemm 1, a 2x16 tile on 4 waves (two K chunks). */
        spec->problem = make_problem_full(1, 32, 32, 1, 1, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 1;
        spec->tile_i = 2;
        spec->tile_j = 16;
        break;
    case 83: /* fp16 7x7 s2 p3 C3 K64 W35: tap_gemm 3, tg_ng 3 (a partial last group), tg_kchunks 2, w_tail. */
        spec->problem = make_problem_full(1, 32, 35, 1, 3, 64, 7, 7, 3, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tg_ng = 3;
        spec->tg_kchunks = 2;
        spec->w_tail = true;
        break;
    case 84: /* rejected by both engines: tap_gemm 3 on a C 4 problem. */
        spec->problem = make_problem_full(1, 64, 64, 1, 4, 32, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 64;
        break;
    case 85: /* rejected by both engines: tg_ng without tap_gemm. */
        spec->problem = make_problem_full(1, 64, 64, 1, 3, 32, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 64;
        spec->tg_ng = 1;
        break;
    case 86: /* rejected by both engines: tap_gemm at stride 1. */
        spec->problem = make_problem_full(1, 64, 64, 1, 3, 32, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 64;
        break;
    case 87: /* rejected by both engines: tap_gemm with w_kcyx. */
        spec->problem = make_problem_full(1, 64, 64, 1, 3, 32, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 64;
        spec->w_kcyx = true;
        break;
    case 88: /* fp16 3x3 s2 p1 C2 K32 W64: tap_gemm 2. */
        spec->problem = make_problem_full(2, 64, 64, 1, 2, 32, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 2;
        spec->tile_i = 4;
        spec->tile_j = 64;
        break;
    case 89: /* fp16 3x3 s2 p1 C4 K64 W64: tap_gemm 4, two K chunks. */
        spec->problem = make_problem_full(1, 64, 64, 1, 4, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 4;
        spec->tile_i = 4;
        spec->tile_j = 64;
        break;
    case 90: /* fp16 3x3 s2 p0 C3 K64 W35: tap_gemm 3 + w_tail, two K chunks. */
        spec->problem = make_problem_full(1, 35, 35, 1, 3, 64, 3, 3, 0, 2, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 64;
        spec->w_tail = true;
        break;
    case 91: /* bf16 3x3 s2 p1 C3 K64 W64: tap_gemm 3, two K chunks. */
        spec->problem = make_problem_full(1, 64, 64, 1, 3, 64, 3, 3, 1, 2, "bf16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->ck = 32;
        spec->tap_gemm = 3;
        spec->tile_i = 4;
        spec->tile_j = 64;
        break;
    default:
        return -1;
    }
    return 0;
}

/* Configs past the gfx950 table: config N_GFX950 + j is config k_gfx942[j]
 * built for gfx942. Keep in lockstep with _GFX942 in conv_direct_nchw_dgrad_emit.py. */
#define N_GFX950 92
static const int k_gfx942[] = {0,  1,  2,  3,  5,  7,  10, 12, 27, 29, 31, 33, 38, 40, 44, 46,
                               47, 50, 52, 58, 62, 64, 65, 69, 70, 71, 72, 73, 74, 75, 78, 88};

/* The config index idx stands for and the arch it is built for (idx itself
 * below N_GFX950; -1 past the gfx942 configs). */
static int config_arch(int idx, const char** arch)
{
    *arch = "gfx950";
    if(idx < N_GFX950)
    {
        return idx;
    }
    int j = idx - N_GFX950;
    if(j >= (int)(sizeof(k_gfx942) / sizeof(k_gfx942[0])))
    {
        return -1;
    }
    *arch = "gfx942";
    return k_gfx942[j];
}

/* nchw_arch_knobs("direct_nchw_dgrad", knobs, "gfx942"): the atom mapped by
 * NCHW_ARCH_ATOMS. */
static void arch_knobs_gfx942(rocke_direct_nchw_dgrad_spec_t* s)
{
    if(strcmp(s->atom, "32x32x16") == 0)
    {
        s->atom = "32x32x8";
    }
    else if(strcmp(s->atom, "16x16x32") == 0)
    {
        s->atom = "16x16x16";
    }
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: conv_direct_nchw_dgrad_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    const char* arch = "gfx950";
    int idx = config_arch(atoi(argv[1]), &arch);
    const char* mode = argc > 2 ? argv[2] : "ll";

    rocke_direct_nchw_dgrad_spec_t spec;
    if(make_cfg(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 2;
    }
    if(strcmp(arch, "gfx942") == 0)
    {
        arch_knobs_gfx942(&spec);
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_direct_nchw_dgrad_new(&b, &spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "build failed: %s\n", m ? m : "(no message)");
        rocke_ir_builder_free(&b);
        return 1;
    }

    int ret = 0;
    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, arch, &llvm_text);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "ir_serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(t, stdout);
        free(t);
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* d = NULL;
        size_t n = 0;
        rocke_verify(kernel, &d, &n);
        for(size_t i = 0; i < n; i++)
        {
            char* s = rocke_diag_to_string(&d[i]);
            if(s)
            {
                puts(s);
                free(s);
            }
        }
        rocke_diags_free(d, n);
    }
    else
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        rocke_ir_builder_free(&b);
        return 2;
    }
    rocke_ir_builder_free(&b);
    return ret;
}
