/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_nchw_wgrad_emit.c -- C-side emitter for the
 * native-NCHW direct wgrad convolution parity harness. Selects one of N
 * sampled spec configs by argv[1] (the config index), builds
 * rocke_direct_nchw_wgrad_spec_t identically to the Python emitter
 * conv_direct_nchw_wgrad_emit.py, builds the kernel via
 * rocke_build_direct_nchw_wgrad_new and lowers via rocke_lower_kernel_to_llvm
 * (per-config arch, flavor AUTO), printing the .ll to stdout so the two outputs can be
 * byte-compared. Keep in lockstep with _CONFIGS in
 * conv_direct_nchw_wgrad_emit.py (same numbering, same coverage).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_direct_nchw_wgrad.h"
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

/* The whole problem (configs 34..: AOT grid specs). */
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
static int make_cfg(int idx, rocke_direct_nchw_wgrad_spec_t* spec)
{
    *spec = rocke_direct_nchw_wgrad_spec_default();
    switch(idx)
    {
    case 0: /* baseline fp16 3x3 s1 p1, default knobs */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        break;
    case 1: /* bf16 3x3 s1 p1, default knobs */
        spec->problem = make_problem(3, 3, 1, 1, "bf16");
        break;
    case 2: /* fp16 3x3 s2 p1, tile_w=16 (the default 32 spills at stride 2) */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->tile_w = 16;
        break;
    case 3: /* fp16 5x5 s1 p2 (pad=2), y_groups=5 + epilogue="direct" */
        spec->problem = make_problem(5, 5, 1, 2, "fp16");
        spec->y_groups = 5;
        spec->epilogue = "direct";
        break;
    case 4: /* fp16 5x5 s2 p2, y_groups=5 + epilogue="direct" */
        spec->problem = make_problem(5, 5, 2, 2, "fp16");
        spec->y_groups = 5;
        spec->epilogue = "direct";
        break;
    case 5: /* fp16 3x3 s1 p1, lds_pad=0, stage_group=8 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_pad = 0;
        spec->stage_group = 8;
        break;
    case 6: /* fp16 3x3 s1 p1, mfma_order="ks" */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->mfma_order = "ks";
        break;
    case 7: /* fp16 3x3 s1 p1, prefetch=False */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->prefetch = false;
        break;
    case 8: /* fp16 3x3 s1 p1, xcd_remap=False */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->xcd_remap = false;
        break;
    case 9: /* fp16 3x3 s1 p1, waves_per_eu=2, tile_c=32 (64x64 spills under
             * the 256-register cap of two waves per EU) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_per_eu = 2;
        spec->tile_c = 32;
        break;
    case 10: /* fp16 3x3 s1 p1, epilogue="direct" + y_groups=3 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->epilogue = "direct";
        spec->y_groups = 3;
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->waves_m = 1;
        spec->waves_c = 2;
        break;
    case 11: /* fp16 3x3 s1 p1, atomic=False */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->atomic = false;
        break;
    case 12: /* fp16 3x3 s2 p1, lds_buffers=2, tile_h=2 */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->lds_buffers = 2;
        spec->tile_h = 2;
        break;
    case 13: /* fp16 3x3 s1 p1, kmap="2row" with matching pads */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->kmap = "2row";
        spec->tile_h = 2;
        spec->tile_w = 16;
        spec->lds_pad = 8;
        spec->lds_wpad = 2;
        break;
    case 14: /* bf16 5x5 s2 p2, waves_t=5 */
        spec->problem = make_problem(5, 5, 2, 2, "bf16");
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 5;
        break;
    case 15: /* fp16 3x3 s1 p1, small tiles / wave split (no pad-0 config: W and
              * Wo = W - 2 cannot both be multiples of 8) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->waves_m = 1;
        spec->waves_c = 1;
        break;
    case 16: /* fp16 3x3 s1 p1, kmap="2row" + lds_buffers=2 combined */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->kmap = "2row";
        spec->tile_h = 2;
        spec->lds_pad = 8;
        spec->lds_buffers = 2;
        break;
    case 17: /* rejected by both engines: groups 2 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->problem.groups = 2;
        break;
    case 18: /* rejected by both engines: fp32 storage */
        spec->problem = make_problem(3, 3, 1, 1, "fp32");
        break;
    case 19: /* rejected by both engines: dilation 2 at stride 2 (a dilated
              * filter takes stride 1 only) */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->problem.dil_h = 2;
        spec->problem.dil_w = 2;
        break;
    case 20: /* rejected by both engines: stride 3 */
        spec->problem = make_problem(3, 3, 3, 1, "fp16");
        break;
    case 21: /* rejected by both engines: W 12 (not a multiple of 8) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->problem.W = 12;
        break;
    case 22: /* rejected by both engines: tile_m 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_m = 0;
        break;
    case 23: /* rejected by both engines: tile_c 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_c = 0;
        break;
    case 24: /* rejected by both engines: tile_h 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_h = 0;
        break;
    case 25: /* rejected by both engines: tile_w 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_w = 0;
        break;
    case 26: /* rejected by both engines: waves_m 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_m = 0;
        break;
    case 27: /* rejected by both engines: waves_c 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_c = 0;
        break;
    case 28: /* rejected by both engines: waves_t 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_t = 0;
        break;
    case 29: /* rejected by both engines: y_groups 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->y_groups = 0;
        break;
    case 30: /* rejected by both engines: waves_m -1 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_m = -1;
        break;
    case 31: /* rejected by both engines: N 16384 makes X 2 GiB, past the
              * masked-access offset (the operand-size refusal) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->problem.N = 16384;
        break;
    case 32: /* rejected by both engines: lds_pad 10527040 (the X window
              * outgrows an int; the LDS size is the refusal) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_pad = 10527040;
        break;
    case 33: /* rejected by both engines: lds_pad 2147483640 and lds_wpad
              * 2147483647 (the X window size outgrows a long long) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_pad = 2147483640;
        spec->lds_wpad = 2147483647;
        break;
    case 34: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        break;
    case 35: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail + prefetch False (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->prefetch = false;
        spec->w_tail = true;
        break;
    case 36: /* fp16 3x3 s1 p1 C248 K248 W64: c_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->c_tail = true;
        break;
    case 37: /* fp16 3x3 s1 p1 C248 K248 W64: c_tail + prefetch False (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->prefetch = false;
        spec->c_tail = true;
        break;
    case 38: /* fp16 3x3 s1 p1 C252 K252 W64: c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->waves_m = 1;
        spec->c_mask = true;
        break;
    case 39: /* fp16 3x3 s1 p1 C252 K252 W64: c_mask + direct epilogue (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_c = 1;
        spec->epilogue = "direct";
        spec->c_mask = true;
        break;
    case 40: /* fp16 3x3 s1 p1 g4 C56 K56 W64: c_tail + grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 56, 56, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 41: /* fp16 3x3 s1 p1 g4 C56 K56 W65: w_tail + c_tail + grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 42: /* fp16 3x3 s1 p1 g4 C64 K64 W64: grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->grouped = true;
        break;
    case 43: /* fp16 3x3 s1 p1 g4 C64 K64 W65: w_tail + grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        spec->grouped = true;
        break;
    case 44: /* fp16 3x3 s1 p1 g4 C4 K4 W64: c_mask + grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 4, 4, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->c_mask = true;
        spec->grouped = true;
        break;
    case 45: /* fp16 3x3 s2 p1 C256 K256 W65: w_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        break;
    case 46: /* fp16 3x3 s2 p1 C256 K256 W65: w_tail + kmap 2row (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_h = 2;
        spec->tile_w = 16;
        spec->kmap = "2row";
        spec->lds_wpad = 2;
        spec->w_tail = true;
        break;
    case 47: /* fp16 3x3 s2 p1 C248 K248 W64: c_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->c_tail = true;
        break;
    case 48: /* fp16 3x3 s2 p1 C248 K248 W64: c_tail + kmap 2row (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_h = 2;
        spec->tile_w = 16;
        spec->kmap = "2row";
        spec->lds_wpad = 2;
        spec->c_tail = true;
        break;
    case 49: /* fp16 3x3 s2 p1 C248 K248 W65: w_tail + c_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        spec->c_tail = true;
        break;
    case 50: /* fp16 3x3 s2 p1 C252 K252 W64: c_mask + direct epilogue (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_c = 1;
        spec->epilogue = "direct";
        spec->c_mask = true;
        break;
    case 51: /* fp16 3x3 s2 p1 g4 C56 K56 W64: c_tail + grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 56, 56, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 52: /* fp16 3x3 s2 p1 g4 C56 K56 W65: w_tail + c_tail + grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 53: /* fp16 3x3 s2 p1 g4 C64 K64 W64: grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 64, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->grouped = true;
        break;
    case 54: /* fp16 3x3 s2 p1 g4 C64 K64 W65: w_tail + grouped + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 64, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_m = 16;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        spec->grouped = true;
        break;
    case 55: /* fp16 2x2 s2 p0 C256 K256 W65: w_tail + lds_buffers 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 2, 2, 0, 2, "fp16", 1, 1, -1);
        spec->tile_h = 2;
        spec->lds_buffers = 2;
        spec->w_tail = true;
        break;
    case 56: /* fp16 3x3 s1 p0 C248 K248 W64: w_tail + c_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 0, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        spec->c_tail = true;
        break;
    case 57: /* fp16 3x3 s2 p0 C252 K252 W64: w_tail + c_mask + direct epilogue + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 0, 2, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->epilogue = "direct";
        spec->w_tail = true;
        spec->c_mask = true;
        break;
    case 58: /* fp16 7x7 s2 p3 C252 K252 W64: c_mask + direct epilogue + y_groups 7 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 7, 7, 3, 2, "fp16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_c = 1;
        spec->y_groups = 7;
        spec->epilogue = "direct";
        spec->c_mask = true;
        break;
    case 59: /* fp16 3x3 s1 p2 d2x2 C256 K256 W64: prefetch False (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->prefetch = false;
        break;
    case 60: /* fp16 3x3 s1 p2 d2x2 C256 K256 W65: w_tail + prefetch False (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->prefetch = false;
        spec->w_tail = true;
        break;
    case 61: /* fp16 3x3 s1 p2 d2x2 C256 K256 W64: waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        break;
    case 62: /* fp16 3x3 s1 p2 d2x2 C256 K256 W65: w_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        break;
    case 63: /* fp16 3x3 s1 p12 d12x12 C256 K256 W64: direct epilogue + y_groups 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 12, 1, "fp16", 12, 12, -1);
        spec->tile_h = 2;
        spec->tile_w = 64;
        spec->y_groups = 3;
        spec->epilogue = "direct";
        break;
    case 64: /* fp16 3x3 s1 p12 d12x12 C256 K256 W65: w_tail + direct epilogue + y_groups 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 12, 1, "fp16", 12, 12, -1);
        spec->tile_h = 2;
        spec->tile_w = 64;
        spec->y_groups = 3;
        spec->epilogue = "direct";
        spec->w_tail = true;
        break;
    case 65: /* fp16 1x3 s1 p0/3 d1x3 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 3, 0, 1, "fp16", 1, 3, 3);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 1;
        spec->tile_w = 64;
        break;
    case 66: /* fp16 1x7 s1 p0/9 d1x3 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 7, 0, 1, "fp16", 1, 3, 9);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 1;
        spec->tile_w = 64;
        break;
    case 67: /* fp16 1x3 s1 p0/1 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 3, 0, 1, "fp16", 1, 1, 1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 1;
        spec->tile_w = 64;
        break;
    case 68: /* fp16 1x4 s2 p0/1 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 4, 0, 2, "fp16", 1, 1, 1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 1;
        spec->tile_w = 64;
        break;
    case 69: /* fp16 1x7 s1 p0/3 C248 K248 W64: c_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 1;
        spec->tile_w = 64;
        spec->c_tail = true;
        break;
    case 70: /* fp16 1x7 s1 p0/3 C252 K252 W64: c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->tile_m = 16;
        spec->tile_c = 32;
        spec->tile_h = 1;
        spec->tile_w = 64;
        spec->waves_m = 1;
        spec->c_mask = true;
        break;
    case 71: /* fp16 1x7 s1 p0/3 C256 K256 W65: w_tail (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 2;
        spec->tile_w = 16;
        spec->w_tail = true;
        break;
    case 72: /* bf16 3x3 s1 p1 C256 K256 W65: w_tail + waves_t 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        break;
    case 73: /* bf16 3x3 s1 p1 C252 K252 W64: c_mask + direct epilogue (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->tile_c = 16;
        spec->waves_c = 1;
        spec->epilogue = "direct";
        spec->c_mask = true;
        break;
    case 74: /* bf16 3x3 s1 p12 d12x12 C256 K256 W65: w_tail + direct epilogue + y_groups 3 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 12, 1, "bf16", 12, 12, -1);
        spec->tile_h = 2;
        spec->tile_w = 64;
        spec->y_groups = 3;
        spec->epilogue = "direct";
        spec->w_tail = true;
        break;
    case 75: /* bf16 1x7 s1 p0/9 d1x3 C256 K256 W64: default knobs (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 7, 0, 1, "bf16", 1, 3, 9);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 1;
        spec->tile_w = 64;
        break;
    case 76: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail + atomic False + waves_t 3 (off-grid: atomic=0). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->atomic = false;
        spec->w_tail = true;
        break;
    case 77: /* fp16 3x3 s1 p2 d2x2 C256 K256 W64: prefetch False (off-grid: mfma_order=ks). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->mfma_order = "ks";
        spec->prefetch = false;
        break;
    case 78: /* fp16 3x3 s1 p1 C256 K256 W64: w_tail + waves_t 3 (off-grid: p.W=64; rejected by both engines: no W / Wo tail). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        break;
    case 79: /* fp16 3x3 s1 p1 C248 K248 W64: c_tail + direct epilogue + waves_t 3 (off-grid: epilogue=direct; rejected by both engines: c_tail needs the lds epilogue). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->epilogue = "direct";
        spec->c_tail = true;
        break;
    case 80: /* fp16 3x3 s1 p1 C256 K256 W65: two_stage + w_tail + waves_t 3 (lds epilogue, f32 slab). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->w_tail = true;
        spec->two_stage = true;
        break;
    case 81: /* fp16 3x3 s2 p0 C252 K252 W64: two_stage + w_tail + c_mask + direct epilogue + waves_t 3. */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 0, 2, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 16;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->epilogue = "direct";
        spec->w_tail = true;
        spec->c_mask = true;
        spec->two_stage = true;
        break;
    case 82: /* bf16 3x3 s1 p1, two_stage (default lds epilogue). */
        spec->problem = make_problem(3, 3, 1, 1, "bf16");
        spec->two_stage = true;
        break;
    case 83: /* fp16 5x5 s1 p2, y_groups=5 + epilogue="direct" + two_stage. */
        spec->problem = make_problem(5, 5, 1, 2, "fp16");
        spec->y_groups = 5;
        spec->epilogue = "direct";
        spec->two_stage = true;
        break;
    case 84: /* rejected by both engines: two_stage with atomic=False. */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->atomic = false;
        spec->two_stage = true;
        break;
    case 85: /* fp16 3x3 s1 p1, pp (row-pipelined), run-time row blocking, ping-pong depth 2. */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        break;
    case 86: /* bf16 3x3 s1 p1, pp depth 3, no ping-pong, fixed 12-row segments. */
        spec->problem = make_problem(3, 3, 1, 1, "bf16");
        spec->pp = true;
        spec->pp_depth = 3;
        spec->pp_pong = false;
        spec->tile_h = 12;
        break;
    case 87: /* fp16 3x3 s1 p1 W64, pp with the 64-column strip (dY rows ring in LDS). */
        spec->problem = make_problem_full(2, 32, 64, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->pp = true;
        spec->tile_w = 64;
        spec->tile_h = 0;
        break;
    case 88: /* fp16 3x3 s1 p1, pp + two_stage, 32x64 tile on 1x2 waves. */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_m = 32;
        spec->waves_m = 1;
        spec->tile_h = 0;
        spec->two_stage = true;
        break;
    case 89: /* bf16 3x3 s1 p1 W64, pp + two_stage, 64-column strip, no ping-pong, 30-row segments (15-row unroll). */
        spec->problem = make_problem_full(2, 32, 64, 1, 64, 64, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->pp = true;
        spec->tile_w = 64;
        spec->pp_pong = false;
        spec->tile_h = 30;
        spec->two_stage = true;
        break;
    case 90: /* rejected by both engines: pp at stride 2. */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        break;
    case 91: /* rejected by both engines: pp tile_h 4 (not a multiple of the 12-row unroll). */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        break;
    case 92: /* rejected by both engines: pp with atomic=False. */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->atomic = false;
        break;
    case 93: /* rejected by both engines: pp tile_c 48 on one c wave (3 atoms). */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->tile_c = 48;
        spec->waves_c = 1;
        spec->pp_pong = false;
        break;
    case 94: /* rejected by both engines: pp with xcd_remap=False (pp always remaps). */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->xcd_remap = false;
        break;
    case 95: /* rejected by both engines: pp with mfma_order "ks" (a knob pp ignores). */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->mfma_order = "ks";
        break;
    case 96: /* fp16 3x3 s1 p1, pp depth 1 (one row in flight, ping-pong: a 3-row unroll). */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->pp_depth = 1;
        break;
    case 97: /* bf16 3x3 s1 p1, pp with 4 channel atoms per wave (tile_c = waves_c * 64). */
        spec->problem = make_problem(3, 3, 1, 1, "bf16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->tile_m = 32;
        spec->waves_m = 2;
        spec->tile_c = 64;
        spec->waves_c = 1;
        spec->pp_pong = false;
        break;
    case 98: /* fp16 3x3 s1 p1, pp with 4 output-channel atoms per wave (tile_m = waves_m * 64). */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->tile_m = 64;
        spec->waves_m = 1;
        spec->tile_c = 32;
        break;
    case 99: /* fp16 3x3 s1 p1 C248 K248 W64: two_stage + lds epilogue + c_tail + waves_t 3. */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_m = 32;
        spec->tile_c = 32;
        spec->tile_h = 8;
        spec->tile_w = 16;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->waves_t = 3;
        spec->c_tail = true;
        spec->two_stage = true;
        break;
    case 100: /* fp16 3x3 s1 p1 C67: pp + two_stage on an odd channel count (f32 atomics,
               * unpaired; the 16-bit pp refuses it). */
        spec->problem = make_problem_full(2, 32, 32, 1, 67, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->pp = true;
        spec->tile_h = 0;
        spec->tile_m = 32;
        spec->waves_m = 1;
        spec->two_stage = true;
        break;
    case 101: /* rejected by both engines: pp_depth 9 (bounded before the unroll's lcm). */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pp = true;
        spec->tile_h = 0;
        spec->pp_depth = 9;
        spec->pp_pong = false;
        break;
    case 102: /* fp16 3x3 s1 p1 W64, pp depth 5 on a 16x32 tile, 64-column strip, no
               * ping-pong (gfx942's one-dword DMAs: the row wait saturates vmcnt). */
        spec->problem = make_problem_full(2, 32, 64, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->pp = true;
        spec->pp_depth = 5;
        spec->pp_pong = false;
        spec->tile_h = 0;
        spec->tile_m = 16;
        spec->tile_c = 32;
        spec->waves_m = 1;
        spec->waves_c = 1;
        spec->tile_w = 64;
        break;
    case 103: /* bf16 3x3 s1 p1 W64, pp depth 5 on a 16x32 tile on 1x2 waves,
               * ping-pong (gfx942: the row wait saturates vmcnt). */
        spec->problem = make_problem_full(2, 32, 64, 1, 64, 64, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->pp = true;
        spec->pp_depth = 5;
        spec->tile_h = 0;
        spec->tile_m = 16;
        spec->tile_c = 32;
        spec->waves_m = 1;
        spec->waves_c = 2;
        spec->tile_w = 64;
        break;
    default:
        return -1;
    }
    return 0;
}

/* Configs past the gfx950 table: config N_GFX950 + j is config k_gfx942[j]
 * built for gfx942. Keep in lockstep with _GFX942 in
 * conv_direct_nchw_wgrad_emit.py. */
#define N_GFX950 104
static const int k_gfx942[]
    = {0,  1,  2,  3,  4,  5,  6,  7,  9,  10, 11, 13, 15, 16, 17,  34,  36, 38,
       39, 40, 74, 75, 80, 81, 85, 86, 87, 88, 90, 96, 97, 98, 100, 102, 103};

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

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: conv_direct_nchw_wgrad_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    const char* arch = "gfx950";
    int idx = config_arch(atoi(argv[1]), &arch);
    const char* mode = argc > 2 ? argv[2] : "ll";

    rocke_direct_nchw_wgrad_spec_t spec;
    if(make_cfg(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_direct_nchw_wgrad_new(&b, &spec, arch);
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
