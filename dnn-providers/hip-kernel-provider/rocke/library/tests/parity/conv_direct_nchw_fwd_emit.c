/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_nchw_fwd_emit.c -- C-side emitter for the
 * native-NCHW direct forward convolution parity harness. Selects one of N
 * sampled spec configs by argv[1] (the config index), builds
 * rocke_direct_nchw_fwd_spec_t identically to the Python emitter
 * conv_direct_nchw_fwd_emit.py, builds the kernel via
 * rocke_build_direct_nchw_fwd_new and lowers via rocke_lower_kernel_to_llvm
 * (per-config arch, flavor AUTO), printing the .ll to stdout so the two outputs can be
 * byte-compared. Keep in lockstep with _CONFIGS in conv_direct_nchw_fwd_emit.py
 * (same numbering, same coverage).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_direct_nchw_fwd.h"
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

static rocke_direct_conv_problem_t
    make_problem_ck(int KH, int KW, int stride, int PAD, const char* dtype, int C, int K)
{
    rocke_direct_conv_problem_t p = make_problem(KH, KW, stride, PAD, dtype);
    p.cpg = C;
    p.kpg = K;
    return p;
}

/* The whole problem (configs 56..: AOT grid specs). */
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

/* "+"-separated flag list: is `f` one of its flags. */
static int has_flag(const char* flags, const char* f)
{
    size_t n = strlen(f);
    const char* p = flags;
    while(*p)
    {
        const char* end = strchr(p, '+');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        if(len == n && strncmp(p, f, n) == 0)
        {
            return 1;
        }
        p += len + (end ? 1 : 0);
    }
    return 0;
}

/* The integer of the first flag "<prefix><int>" in a "+"-separated list, or 0. */
static int flag_int(const char* flags, const char* prefix)
{
    size_t n = strlen(prefix);
    const char* p = flags;
    while(*p)
    {
        const char* end = strchr(p, '+');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        if(len > n && strncmp(p, prefix, n) == 0)
        {
            return atoi(p + n);
        }
        p += len + (end ? 1 : 0);
    }
    return 0;
}

/* The spec knobs of one AOT geometry-table row (nchw_fwd_knobs; _aot() in the
 * Python emitter). xc is the chiplet chunk, 0 = no chiplet_swizzle; flags is a
 * "+"-separated list of "wh" (whole_halo), "cs" (col_split), "sk" (smallk),
 * "ps<N>" (persist N), "pe" (persist_ep), or "". */
static void set_aot(rocke_direct_nchw_fwd_spec_t* spec,
                    const char* atom,
                    int ti,
                    int tj,
                    int tk,
                    int ck,
                    int wm,
                    int wn,
                    int sg,
                    int wpe,
                    int pad,
                    int sc,
                    int xc,
                    int skew,
                    int ls,
                    const char* flags)
{
    spec->atom = atom;
    spec->tile_i = ti;
    spec->tile_j = tj;
    spec->tile_k = tk;
    spec->ck = ck;
    spec->waves_m = wm;
    spec->waves_n = wn;
    spec->stage_group = sg;
    spec->waves_per_eu = wpe;
    spec->lds_pad = pad;
    spec->split_c = sc;
    spec->chiplet_swizzle = xc != 0;
    spec->chiplet_chunk = xc ? xc : 64;
    spec->commit_skew = skew;
    spec->load_spread = ls;
    spec->whole_halo = has_flag(flags, "wh");
    spec->col_split = has_flag(flags, "cs");
    spec->smallk = has_flag(flags, "sk");
    spec->persist = flag_int(flags, "ps");
    spec->persist_ep = has_flag(flags, "pe");
}

/* Fill the config for index `idx`. Returns 0 on success, -1 if unknown. */
static int make_cfg(int idx, rocke_direct_nchw_fwd_spec_t* spec)
{
    *spec = rocke_direct_nchw_fwd_spec_default();
    switch(idx)
    {
    case 0: /* baseline fp16 3x3 s1 p1, default knobs */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        break;
    case 1: /* bf16 3x3 s1 p1, default knobs */
        spec->problem = make_problem(3, 3, 1, 1, "bf16");
        break;
    case 2: /* fp16 3x3 s2 p1, col_split off */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->col_split = false;
        break;
    case 3: /* fp16 3x3 s2 p1, col_split on */
        spec->problem = make_problem(3, 3, 2, 1, "fp16");
        spec->col_split = true;
        break;
    case 4: /* fp16 5x5 s1 p2, default knobs (pad=2) */
        spec->problem = make_problem(5, 5, 1, 2, "fp16");
        break;
    case 5: /* fp16 5x5 s2 p2, col_split on, ck=16 (the 5x5 stride-2 window
             * outgrows the LDS at the default ck=32) */
        spec->problem = make_problem(5, 5, 2, 2, "fp16");
        spec->col_split = true;
        spec->ck = 16;
        break;
    case 6: /* fp16 3x3 s1 p0 (pad=0) */
        spec->problem = make_problem(3, 3, 1, 0, "fp16");
        break;
    case 7: /* fp16 3x3 s1 p1, lds_pad=0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_pad = 0;
        break;
    case 8: /* fp16 3x3 s1 p1, lds_wpad=8 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_wpad = 8;
        break;
    case 9: /* fp16 3x3 s1 p1, waves_per_eu=2 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->waves_per_eu = 2;
        break;
    case 10: /* fp16 3x3 s1 p1, pin_prefetch on */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->pin_prefetch = true;
        break;
    case 11: /* bf16 5x5 s2 p2, col_split + waves_per_eu + pin_prefetch combined
              * (ck=16, as config 5) */
        spec->problem = make_problem(5, 5, 2, 2, "bf16");
        spec->ck = 16;
        spec->col_split = true;
        spec->waves_per_eu = 2;
        spec->pin_prefetch = true;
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
    case 22: /* rejected by both engines: tile_k 0 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->tile_k = 0;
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
    case 27: /* rejected by both engines: lds_pad 2147483640 and lds_wpad
              * 2147483647 (the X window size outgrows a long long) */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
        spec->lds_pad = 2147483640;
        spec->lds_wpad = 2147483647;
        break;
    case 28: /* fp16 3x3 s1, whole_halo + chiplet_swizzle + commit_skew 5 + load_spread 4. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh");
        break;
    case 29: /* config 28 in bf16. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 64, 64);
        set_aot(spec, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh");
        break;
    case 30: /* fp16 3x3 s1, whole_halo alone (LDS lead, no skew), waves_per_eu 2. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 0, "wh");
        break;
    case 31: /* fp16 3x3 s1, load_spread 8 + whole_halo, no chiplet_swizzle. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 8, "wh");
        break;
    case 32: /* fp16 3x3 s1, split_c 2 + whole_halo (split-major grid decode). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 0, 0, 0, "wh");
        break;
    case 33: /* fp16 3x3 s1, split_c 2 + chiplet_swizzle (split-major cell axis). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 64, 0, 0, "wh");
        break;
    case 34: /* fp16 3x3 s1, split_c 4, no other new knob (C 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 128, 64);
        set_aot(spec, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 16, 4, 0, 0, 0, "");
        break;
    case 35: /* bf16 3x3 s1, split_c 4 + chiplet_swizzle + commit_skew + load_spread without whole_halo (C 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 128, 64);
        set_aot(spec, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 4, "");
        break;
    case 36: /* fp16 3x3 s1, split_c 8 + whole_halo + commit_skew (C 256). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 256, 64);
        set_aot(spec, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 2, 16, 8, 0, 5, 0, "wh");
        break;
    case 37: /* bf16 3x3 s1, split_c 8 + chiplet_swizzle + commit_skew + load_spread 8 (C 256). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 256, 64);
        set_aot(spec, "16x16x32", 16, 16, 32, 32, 2, 2, 4, 2, 16, 8, 64, 5, 8, "");
        break;
    case 38: /* fp16 3x3 s1, 32x32x16 atom, split_c 2 + whole_halo + chiplet + skew + spread. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 64);
        set_aot(spec, "32x32x16", 8, 32, 64, 32, 2, 2, 8, 2, 0, 2, 64, 1, 8, "wh");
        break;
    case 39: /* fp16 3x3 s2, col_split + chiplet_swizzle + commit_skew. */
        spec->problem = make_problem_ck(3, 3, 2, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 8, 1, 64, 5, 0, "cs");
        break;
    case 40: /* fp16 3x3 s2, whole_halo (no right halo) + chiplet_swizzle + skew. */
        spec->problem = make_problem_ck(3, 3, 2, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh");
        break;
    case 41: /* bf16 3x3 s2, split_c 4 + col_split + chiplet_swizzle + skew + load_spread (C 128). */
        spec->problem = make_problem_ck(3, 3, 2, 1, "bf16", 128, 64);
        set_aot(spec, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 8, 4, 64, 5, 8, "cs");
        break;
    case 42: /* fp16 smallk K 3, chiplet_chunk 16. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 3);
        set_aot(spec, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 16, 0, 0, "sk");
        break;
    case 43: /* bf16 smallk K 3, chiplet_chunk 128. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 64, 3);
        set_aot(spec, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 128, 0, 0, "sk");
        break;
    case 44: /* fp16 smallk K 3, 8 waves, tile_i 8. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 3);
        set_aot(spec, "16x16x32", 8, 64, 16, 32, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk");
        break;
    case 45: /* fp16 smallk K 4, ck 64, no chiplet_swizzle. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 4);
        set_aot(spec, "16x16x32", 2, 32, 16, 64, 1, 8, 4, 0, 0, 1, 0, 0, 0, "sk");
        break;
    case 46: /* bf16 smallk K 4, chiplet_chunk 32. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 64, 4);
        set_aot(spec, "16x16x32", 2, 64, 16, 32, 1, 4, 4, 0, 0, 1, 32, 0, 0, "sk");
        break;
    case 47: /* fp16 smallk K 4, ck 64, 8 waves, chiplet_chunk 16. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 4);
        set_aot(spec, "16x16x32", 4, 64, 16, 64, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk");
        break;
    case 48: /* fp16 3x3 s1, t8x64x128 16x16x32, whole_halo + persist 2 + persist_ep (K 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 128);
        set_aot(spec, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh+ps2+pe");
        break;
    case 49: /* bf16 3x3 s1, t8x64x128 16x16x32, whole_halo + persist 1, no load_spread (K 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 64, 128);
        set_aot(spec, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 0, "wh+ps1");
        break;
    case 50: /* bf16 3x3 s1, t16x32x128 32x32x16, whole_halo + persist 2 + persist_ep (K 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 64, 128);
        set_aot(spec, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh+ps2+pe");
        break;
    case 51: /* fp16 3x3 s1, t16x32x128 32x32x16, whole_halo + persist 1 (K 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 128);
        set_aot(spec, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 0, "wh+ps1");
        break;
    case 52: /* fp16 3x3 s1, persist 2 with narrow halo loads, ck 64. */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 64);
        set_aot(spec, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, "ps2");
        break;
    case 53: /* bf16 3x3 s2, col_split + persist 2 + persist_ep (K 128). */
        spec->problem = make_problem_ck(3, 3, 2, 1, "bf16", 64, 128);
        set_aot(spec, "16x16x32", 4, 64, 128, 32, 2, 2, 4, 0, 0, 1, 64, 3, 8, "cs+ps2+pe");
        break;
    case 54: /* fp16 3x3 s1, whole_halo + persist 2, no chiplet_swizzle (K 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "fp16", 64, 128);
        set_aot(spec, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 0, 2, 0, "wh+ps2");
        break;
    case 55: /* bf16 3x3 s1, whole_halo + persist 2 + persist_ep, no commit_skew (K 128). */
        spec->problem = make_problem_ck(3, 3, 1, 1, "bf16", 64, 128);
        set_aot(spec, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 16, 1, 64, 0, 0, "wh+ps2+pe");
        break;
    case 56: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail + split_c 4 + load_spread 8 + whole_halo + commit_skew 5 + chiplet_swizzle + stage_group 8 + waves_per_eu 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_k = 32;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->waves_per_eu = 2;
        spec->split_c = 4;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 5;
        spec->load_spread = 8;
        spec->w_tail = true;
        break;
    case 57: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail + split_c 8 + load_spread 8 + commit_skew 5 + chiplet_swizzle + waves_per_eu 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_j = 16;
        spec->tile_k = 32;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->waves_per_eu = 2;
        spec->split_c = 8;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 5;
        spec->load_spread = 8;
        spec->w_tail = true;
        break;
    case 58: /* fp16 3x3 s1 p1 C256 K256 W65: w_tail + load_spread 8 + whole_halo + commit_skew 2 + chiplet_swizzle + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->lds_pad = 0;
        spec->stage_group = 8;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 2;
        spec->load_spread = 8;
        spec->w_tail = true;
        break;
    case 59: /* fp16 3x3 s1 p1 C248 K248 W64: c_tail + load_spread 8 + whole_halo + commit_skew 2 + chiplet_swizzle + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->atom = "16x16x32";
        spec->lds_pad = 0;
        spec->stage_group = 8;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 2;
        spec->load_spread = 8;
        spec->c_tail = true;
        break;
    case 60: /* fp16 3x3 s1 p1 C252 K252 W64: c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->c_mask = true;
        break;
    case 61: /* fp16 3x3 s1 p1 g4 C56 K56 W64: c_tail + grouped + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 56, 56, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_k = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 62: /* fp16 3x3 s1 p1 g4 C56 K56 W65: w_tail + c_tail + grouped + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_k = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 63: /* fp16 3x3 s1 p1 g4 C64 K64 W64: grouped + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->grouped = true;
        break;
    case 64: /* fp16 3x3 s1 p1 g4 C64 K64 W65: w_tail + grouped + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->w_tail = true;
        spec->grouped = true;
        break;
    case 65: /* fp16 3x3 s1 p1 g4 C4 K4 W64: c_mask + grouped (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 4, 4, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->tile_k = 32;
        spec->ck = 8;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->c_mask = true;
        spec->grouped = true;
        break;
    case 66: /* fp16 3x3 s2 p1 C256 K256 W65: w_tail + split_c 4 + load_spread 8 + col_split + commit_skew 5 + chiplet_swizzle + waves_per_eu 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_j = 16;
        spec->tile_k = 32;
        spec->atom = "16x16x32";
        spec->col_split = true;
        spec->waves_per_eu = 2;
        spec->split_c = 4;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 5;
        spec->load_spread = 8;
        spec->w_tail = true;
        break;
    case 67: /* fp16 3x3 s2 p1 C256 K256 W65: w_tail + load_spread 4 + col_split + commit_skew 5 + chiplet_swizzle (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_j = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->col_split = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 5;
        spec->load_spread = 4;
        spec->w_tail = true;
        break;
    case 68: /* fp16 3x3 s2 p1 C256 K256 W65: w_tail + col_split + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->stage_group = 8;
        spec->col_split = true;
        spec->w_tail = true;
        break;
    case 69: /* fp16 3x3 s2 p1 C248 K248 W64: c_tail + col_split + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->stage_group = 8;
        spec->col_split = true;
        spec->c_tail = true;
        break;
    case 70: /* fp16 3x3 s2 p1 C248 K248 W64: c_tail + load_spread 4 + col_split + commit_skew 5 + chiplet_swizzle (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_j = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->col_split = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 5;
        spec->load_spread = 4;
        spec->c_tail = true;
        break;
    case 71: /* fp16 3x3 s2 p1 C248 K248 W64: c_tail + load_spread 4 + whole_halo + commit_skew 5 + chiplet_swizzle + waves_per_eu 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->waves_per_eu = 2;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 5;
        spec->load_spread = 4;
        spec->c_tail = true;
        break;
    case 72: /* fp16 3x3 s2 p1 C252 K252 W64: c_mask + col_split (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->col_split = true;
        spec->c_mask = true;
        break;
    case 73: /* fp16 3x3 s2 p1 C252 K252 W64: c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 252, 252, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->c_mask = true;
        break;
    case 74: /* fp16 3x3 s2 p1 g4 C56 K56 W64: c_tail + grouped + col_split + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 56, 56, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->col_split = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 75: /* fp16 3x3 s2 p1 g4 C56 K56 W65: w_tail + c_tail + grouped + col_split + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->col_split = true;
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 76: /* fp16 3x3 s2 p1 g4 C64 K64 W64: grouped + col_split + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 4, 64, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->col_split = true;
        spec->grouped = true;
        break;
    case 77: /* fp16 3x3 s2 p1 g4 C64 K64 W65: w_tail + grouped + col_split + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 64, 64, 3, 3, 1, 2, "fp16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->col_split = true;
        spec->w_tail = true;
        spec->grouped = true;
        break;
    case 78: /* fp16 5x5 s1 p2 C248 K248 W65: w_tail + c_tail + pin_prefetch (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 248, 248, 5, 5, 2, 1, "fp16", 1, 1, -1);
        spec->pin_prefetch = true;
        spec->w_tail = true;
        spec->c_tail = true;
        break;
    case 79: /* fp16 1x1 s2 p0 C256 K256 W65: w_tail + col_split + pin_prefetch (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 1, 1, 0, 2, "fp16", 1, 1, -1);
        spec->col_split = true;
        spec->pin_prefetch = true;
        spec->w_tail = true;
        break;
    case 80: /* fp16 1x7 s1 p0/3 C256 K256 W65: w_tail + pin_prefetch (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->pin_prefetch = true;
        spec->w_tail = true;
        break;
    case 81: /* fp16 1x7 s1 p0/3 C248 K248 W64: c_tail + pin_prefetch (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 248, 248, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->pin_prefetch = true;
        spec->c_tail = true;
        break;
    case 82: /* fp16 5x5 s1 p0 C256 K256 W65: w_tail + pin_prefetch (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 5, 5, 0, 1, "fp16", 1, 1, -1);
        spec->pin_prefetch = true;
        spec->w_tail = true;
        break;
    case 83: /* fp16 3x3 s2 p0 C252 K252 W65: w_tail + c_mask + col_split (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 252, 252, 3, 3, 0, 2, "fp16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->col_split = true;
        spec->w_tail = true;
        spec->c_mask = true;
        break;
    case 84: /* fp16 3x3 s2 p0 C252 K252 W65: w_tail + c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 252, 252, 3, 3, 0, 2, "fp16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->w_tail = true;
        spec->c_mask = true;
        break;
    case 85: /* fp16 3x3 s1 p2 d2x2 C256 K256 W64: load_spread 8 + whole_halo + commit_skew 2 + chiplet_swizzle + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->tile_j = 64;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 0;
        spec->stage_group = 8;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 2;
        spec->load_spread = 8;
        break;
    case 86: /* fp16 3x3 s1 p2 d2x2 C256 K256 W64: load_spread 4 + whole_halo + commit_skew 3 + chiplet_swizzle (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->waves_m = 1;
        spec->waves_n = 8;
        spec->atom = "16x16x32";
        spec->lds_pad = 0;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 3;
        spec->load_spread = 4;
        break;
    case 87: /* fp16 3x3 s1 p2 d2x2 C256 K256 W65: w_tail + load_spread 8 + whole_halo + commit_skew 2 + chiplet_swizzle + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->tile_j = 64;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 0;
        spec->stage_group = 8;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 2;
        spec->load_spread = 8;
        spec->w_tail = true;
        break;
    case 88: /* fp16 3x3 s1 p2 d2x2 C256 K256 W65: w_tail + load_spread 4 + whole_halo + commit_skew 3 + chiplet_swizzle (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 2, 1, "fp16", 2, 2, -1);
        spec->waves_m = 1;
        spec->waves_n = 8;
        spec->atom = "16x16x32";
        spec->lds_pad = 0;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 3;
        spec->load_spread = 4;
        spec->w_tail = true;
        break;
    case 89: /* fp16 3x3 s1 p12 d12x12 C256 K256 W64: row_bands + whole_halo + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 3, 3, 12, 1, "fp16", 12, 12, -1);
        spec->tile_i = 2;
        spec->tile_j = 128;
        spec->tile_k = 128;
        spec->ck = 16;
        spec->stage_group = 8;
        spec->whole_halo = true;
        spec->row_bands = true;
        break;
    case 90: /* fp16 3x3 s1 p12 d12x12 C256 K256 W65: w_tail + row_bands + whole_halo + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 12, 1, "fp16", 12, 12, -1);
        spec->tile_i = 2;
        spec->tile_j = 128;
        spec->tile_k = 128;
        spec->ck = 16;
        spec->stage_group = 8;
        spec->whole_halo = true;
        spec->w_tail = true;
        spec->row_bands = true;
        break;
    case 91: /* fp16 1x3 s1 p0/3 d1x3 C256 K256 W64: stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 3, 0, 1, "fp16", 1, 3, 3);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->waves_m = 4;
        spec->waves_n = 1;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        break;
    case 92: /* fp16 1x7 s1 p0/9 d1x3 C256 K256 W64: whole_halo + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 64, 1, 256, 256, 1, 7, 0, 1, "fp16", 1, 3, 9);
        spec->tile_i = 1;
        spec->tile_j = 128;
        spec->waves_m = 4;
        spec->waves_n = 1;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->whole_halo = true;
        break;
    case 93: /* bf16 3x3 s1 p1 C256 K256 W65: w_tail + split_c 4 + load_spread 8 + whole_halo + commit_skew 5 + chiplet_swizzle + stage_group 8 + waves_per_eu 2 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->tile_k = 32;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->waves_per_eu = 2;
        spec->split_c = 4;
        spec->whole_halo = true;
        spec->chiplet_swizzle = true;
        spec->commit_skew = 5;
        spec->load_spread = 8;
        spec->w_tail = true;
        break;
    case 94: /* bf16 3x3 s2 p1 g4 C56 K56 W65: w_tail + c_tail + grouped + col_split + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 4, 56, 56, 3, 3, 1, 2, "bf16", 1, 1, -1);
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 16;
        spec->waves_m = 1;
        spec->waves_n = 4;
        spec->atom = "16x16x32";
        spec->lds_pad = 16;
        spec->stage_group = 8;
        spec->col_split = true;
        spec->w_tail = true;
        spec->c_tail = true;
        spec->grouped = true;
        break;
    case 95: /* bf16 3x3 s2 p0 C252 K252 W65: w_tail + c_mask (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 252, 252, 3, 3, 0, 2, "bf16", 1, 1, -1);
        spec->ck = 8;
        spec->atom = "32x32x8";
        spec->lds_pad = 0;
        spec->w_tail = true;
        spec->c_mask = true;
        break;
    case 96: /* bf16 3x3 s1 p12 d12x12 C256 K256 W65: w_tail + row_bands + whole_halo + stage_group 8 (AOT grid row). */
        spec->problem = make_problem_full(1, 64, 65, 1, 256, 256, 3, 3, 12, 1, "bf16", 12, 12, -1);
        spec->tile_i = 2;
        spec->tile_j = 128;
        spec->tile_k = 128;
        spec->ck = 16;
        spec->stage_group = 8;
        spec->whole_halo = true;
        spec->w_tail = true;
        spec->row_bands = true;
        break;
    case 97: /* fp16 3x3 s1 p1 C96 K64 W32: w_flip (the dgrad through the forward). */
        spec->problem = make_problem_full(2, 32, 32, 1, 96, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_flip = true;
        break;
    case 98: /* bf16 3x3 s1 p1 C64 K64 W30: w_flip + w_tail. */
        spec->problem = make_problem_full(1, 30, 30, 1, 64, 64, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->w_flip = true;
        spec->w_tail = true;
        break;
    case 99: /* fp16 5x5 s1 p2 C64 K64 W32: w_flip + atom 16x16x32. */
        spec->problem = make_problem_full(1, 32, 32, 1, 64, 64, 5, 5, 2, 1, "fp16", 1, 1, -1);
        spec->w_flip = true;
        spec->atom = "16x16x32";
        spec->tile_k = 32;
        break;
    case 100: /* fp16 3x3 s1 p1 C64 K64 W32: w_kcyx. */
        spec->problem = make_problem_full(2, 32, 32, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        break;
    case 101: /* fp16 3x3 s1 p1 C48 K64 W32: w_kcyx + c_tail. */
        spec->problem = make_problem_full(1, 32, 32, 1, 48, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->c_tail = true;
        break;
    case 102: /* fp16 7x7 s2 p3 C3 K64 W64: w_kcyx + c_mask. */
        spec->problem = make_problem_full(1, 64, 64, 1, 3, 64, 7, 7, 3, 2, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->c_mask = true;
        spec->atom = "32x32x8";
        spec->ck = 8;
        spec->lds_pad = 0;
        spec->tile_i = 4;
        break;
    case 103: /* bf16 3x3 s2 p0 C3 K32 W29: w_kcyx + c_mask + w_tail + col_split. */
        spec->problem = make_problem_full(1, 29, 29, 1, 3, 32, 3, 3, 0, 2, "bf16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->c_mask = true;
        spec->w_tail = true;
        spec->col_split = true;
        spec->atom = "32x32x8";
        spec->ck = 8;
        spec->lds_pad = 0;
        spec->tile_i = 4;
        spec->tile_k = 32;
        spec->waves_m = 1;
        break;
    case 104: /* fp16 3x3 s1 p1 C96 K64 W32: w_kcyx + w_flip. */
        spec->problem = make_problem_full(2, 32, 32, 1, 96, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->w_flip = true;
        break;
    case 105: /* fp16 3x3 s1 p1 g4 C128 K128 W32: w_kcyx + w_flip + grouped. */
        spec->problem = make_problem_full(1, 32, 32, 4, 32, 32, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->w_flip = true;
        spec->grouped = true;
        spec->atom = "16x16x32";
        spec->tile_k = 32;
        break;
    case 106: /* bf16 3x3 s1 p1 C48 K64 W32: w_kcyx + w_flip + c_tail. */
        spec->problem = make_problem_full(1, 32, 32, 1, 48, 64, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->w_flip = true;
        spec->c_tail = true;
        break;
    case 107: /* fp16 3x3 s1 p1 C64 K64 W30: persist 1 + w_tail. */
        spec->problem = make_problem_full(2, 30, 30, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->persist = 1;
        spec->w_tail = true;
        break;
    case 108: /* bf16 3x3 s1 p1 C64 K64 W65: persist 2 + persist_ep + w_tail + w_kcyx + whole_halo. */
        spec->problem = make_problem_full(1, 33, 65, 1, 64, 64, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->persist = 2;
        spec->persist_ep = 1;
        spec->w_tail = true;
        spec->w_kcyx = true;
        spec->whole_halo = true;
        break;
    case 109: /* fp16 3x3 s1 p1 g4 C512 K256 W8: grouped + split_c 2. */
        spec->problem = make_problem_full(1, 8, 8, 4, 128, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->grouped = true;
        spec->split_c = 2;
        spec->atom = "16x16x32";
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        break;
    case 110: /* fp16 3x3 s1 p1 g4 C256 K512 W14: grouped + split_c 4 + w_flip + w_kcyx + w_tail. */
        spec->problem = make_problem_full(1, 14, 14, 4, 128, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->grouped = true;
        spec->split_c = 4;
        spec->w_flip = true;
        spec->w_kcyx = true;
        spec->w_tail = true;
        spec->atom = "16x16x32";
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        break;
    case 111: /* fp16 3x3 s1 p1 C64 K64 W64: w_kcyx + load_spread 4. */
        spec->problem = make_problem_full(1, 32, 64, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->load_spread = 4;
        break;
    case 112: /* bf16 3x3 s1 p1 C128 K64 W32: w_kcyx + w_flip + split_c 2 + load_spread 4. */
        spec->problem = make_problem_full(1, 32, 32, 1, 128, 64, 3, 3, 1, 1, "bf16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->w_flip = true;
        spec->split_c = 2;
        spec->load_spread = 4;
        break;
    case 113: /* fp16 3x3 s1 p1 C64 K64 W32: w_kcyx + w_flip + atom 16x16x16 (4-element fragments). */
        spec->problem = make_problem_full(1, 32, 32, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->w_flip = true;
        spec->atom = "16x16x16";
        spec->ck = 16;
        spec->tile_k = 32;
        break;
    case 114: /* fp16 3x3 s1 p1 C64 K64 W32: w_kcyx + atom 16x16x16 (4-element fragments). */
        spec->problem = make_problem_full(1, 32, 32, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->atom = "16x16x16";
        spec->ck = 16;
        spec->tile_k = 32;
        break;
    case 115: /* fp16 1x7 s1 p0/3 C64 K64 W64: w_kcyx + w_flip (1 x R). */
        spec->problem = make_problem_full(1, 1, 64, 1, 64, 64, 1, 7, 0, 1, "fp16", 1, 1, 3);
        spec->w_kcyx = true;
        spec->w_flip = true;
        spec->tile_i = 1;
        spec->tile_j = 64;
        spec->waves_n = 1;
        break;
    case 116: /* fp16 3x3 s1 p1 g4 C512 K256 W16: w_kcyx + grouped (the runs form's m_row_off). */
        spec->problem = make_problem_full(1, 16, 16, 4, 128, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->grouped = true;
        spec->atom = "16x16x32";
        spec->tile_i = 4;
        spec->tile_j = 16;
        spec->tile_k = 32;
        break;
    case 117: /* fp16 3x3 s1 p1 C128 K64 W32: w_kcyx + split_c 2 (runs, split reduction). */
        spec->problem = make_problem_full(1, 32, 32, 1, 128, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->split_c = 2;
        spec->load_spread = 4;
        break;
    case 118: /* fp16 3x3 s1 p1 g2 C24 K64 W32: w_kcyx + c_mask + grouped (runs_cm, m_row_off). */
        spec->problem = make_problem_full(1, 32, 32, 2, 12, 32, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->c_mask = true;
        spec->grouped = true;
        spec->atom = "32x32x8";
        spec->ck = 8;
        spec->lds_pad = 0;
        spec->stage_group = 4;
        spec->tile_k = 32;
        spec->waves_m = 1;
        spec->waves_n = 4;
        break;
    case 119: /* fp16 3x3 s1 p1 C64 K64 W64: w_kcyx + load_spread 4 + pin_prefetch. */
        spec->problem = make_problem_full(1, 32, 64, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->load_spread = 4;
        spec->pin_prefetch = true;
        break;
    case 120: /* rejected by both engines: w_kcyx with smallk. */
        spec->problem = make_problem_full(1, 16, 16, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->smallk = true;
        break;
    case 121: /* rejected by both engines: w_kcyx with w_flip and persist. */
        spec->problem = make_problem_full(1, 16, 16, 1, 64, 64, 3, 3, 1, 1, "fp16", 1, 1, -1);
        spec->w_kcyx = true;
        spec->w_flip = true;
        spec->persist = 1;
        break;
    default:
        return -1;
    }
    return 0;
}

/* Configs past the gfx950 table: config N_GFX950 + j is config k_gfx942[j]
 * built for gfx942. Keep in lockstep with _GFX942 in conv_direct_nchw_fwd_emit.py. */
#define N_GFX950 122
static const int k_gfx942[]
    = {0,  1,  2,  6,  9,  10, 12, 28,  32,  36,  40,  42,  52,  57,  60, 61,
       65, 68, 72, 80, 91, 92, 97, 100, 102, 107, 109, 113, 114, 117, 118};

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

/* nchw_arch_knobs("direct_nchw_fwd", knobs, "gfx942"): the atom mapped by
 * NCHW_ARCH_ATOMS, and a persistent grid of one workgroup per gfx950 CU (256)
 * resized to one per gfx942 CU (304). */
static void arch_knobs_gfx942(rocke_direct_nchw_fwd_spec_t* s)
{
    if(strcmp(s->atom, "32x32x16") == 0)
    {
        s->atom = "32x32x8";
    }
    else if(strcmp(s->atom, "16x16x32") == 0)
    {
        s->atom = "16x16x16";
    }
    if(s->persist && s->num_cus == 256)
    {
        s->num_cus = 304;
    }
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: conv_direct_nchw_fwd_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    const char* arch = "gfx950";
    int idx = config_arch(atoi(argv[1]), &arch);
    const char* mode = argc > 2 ? argv[2] : "ll";

    rocke_direct_nchw_fwd_spec_t spec;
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
    rocke_kernel_def_t* kernel = rocke_build_direct_nchw_fwd_new(&b, &spec, arch);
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
