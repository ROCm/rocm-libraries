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
