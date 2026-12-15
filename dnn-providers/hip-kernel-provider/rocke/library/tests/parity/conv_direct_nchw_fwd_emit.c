/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_nchw_fwd_emit.c -- C-side emitter for the
 * native-NCHW direct forward convolution parity harness. Selects one of N
 * sampled spec configs by argv[1] (the config index), builds
 * rocke_direct_nchw_fwd_spec_t identically to the Python emitter
 * conv_direct_nchw_fwd_emit.py, builds the kernel via
 * rocke_build_direct_nchw_fwd_new and lowers via rocke_lower_kernel_to_llvm
 * (gfx950, flavor AUTO), printing the .ll to stdout so the two outputs can be
 * byte-compared. Keep in lockstep with _CONFIGS in conv_direct_nchw_fwd_emit.py
 * (same numbering, same coverage).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    case 14: /* rejected by both engines: dilation 2 */
        spec->problem = make_problem(3, 3, 1, 1, "fp16");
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
    default:
        return -1;
    }
    return 0;
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: conv_direct_nchw_fwd_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = argc > 2 ? argv[2] : "ll";
    const char* arch = "gfx950";

    rocke_direct_nchw_fwd_spec_t spec;
    if(make_cfg(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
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
