/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_nchw_patch_emit.c -- C-side emitter for the
 * native-NCHW patch convolution parity harness (forward, dgrad and wgrad).
 * Selects one of N sampled configs by argv[1] (the config index), builds
 * rocke_direct_nchw_patch_spec_t identically to the Python emitter
 * conv_direct_nchw_patch_emit.py, builds the kernel via
 * rocke_build_direct_nchw_patch_{fwd,dgrad,wgrad}_new and lowers via
 * rocke_lower_kernel_to_llvm (gfx950, flavor AUTO), printing the .ll to
 * stdout so the two outputs can be byte-compared. Keep in lockstep with
 * _CONFIGS in conv_direct_nchw_patch_emit.py (same numbering, same coverage).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_direct_nchw_patch.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

enum
{
    FWD,
    DGRAD,
    WGRAD
};

/* A filter shape: (KH, KW, stride, PAD, pad_w, H, W). */
typedef struct
{
    int KH, KW, S, PAD, pad_w, H, W;
} shape_t;

static const shape_t S4 = {4, 4, 4, 0, -1, 16, 32}; /* 4x4 stride 4 stem */
static const shape_t S16 = {16, 16, 16, 0, -1, 64, 128}; /* 16x16 stride 16 stem */
static const shape_t A8 = {1, 16, 8, 0, 4, 1, 64}; /* 1 x 16 audio row, stride 8 */
static const shape_t S4M2 = {8, 8, 4, 4, -1, 16, 32}; /* 8x8 stride 4 (m = 2) */
static const shape_t S2 = {2, 4, 2, 0, -1, 16, 32}; /* rejected: stride 2 */

/* Fill `spec` with the direction's defaults and the config's problem. */
static void
    base(int dir, rocke_direct_nchw_patch_spec_t* spec, shape_t sh, const char* dtype, int C, int K)
{
    *spec = dir == FWD     ? rocke_direct_nchw_patch_fwd_spec_default()
            : dir == DGRAD ? rocke_direct_nchw_patch_dgrad_spec_default()
                           : rocke_direct_nchw_patch_wgrad_spec_default();
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = sh.H;
    p.W = sh.W;
    p.groups = 1;
    p.cpg = C;
    p.kpg = K;
    p.KH = sh.KH;
    p.KW = sh.KW;
    p.PAD = sh.PAD;
    p.stride = sh.S;
    p.dtype = dtype;
    p.pad_w = sh.pad_w;
    spec->problem = p;
}

static void tiles(rocke_direct_nchw_patch_spec_t* spec, int tm, int tn, int ku)
{
    spec->tm = tm;
    spec->tn = tn;
    spec->ku = ku;
}

/* Fill the config for index `idx`. Returns the direction, or -1 if unknown. */
static int make_cfg(int idx, rocke_direct_nchw_patch_spec_t* spec)
{
    switch(idx)
    {
    /* 0..7: forward. */
    case 0:
        base(FWD, spec, S4, "fp16", 64, 64);
        tiles(spec, 2, 2, 2);
        return FWD;
    case 1:
        base(FWD, spec, S4, "bf16", 64, 64);
        tiles(spec, 1, 1, 2);
        return FWD;
    case 2:
        base(FWD, spec, S16, "fp16", 64, 64);
        tiles(spec, 2, 2, 4);
        return FWD;
    case 3:
        base(FWD, spec, S16, "bf16", 64, 64);
        tiles(spec, 1, 1, 4);
        return FWD;
    case 4:
        base(FWD, spec, A8, "fp16", 64, 64);
        tiles(spec, 2, 2, 4);
        return FWD;
    case 5:
        base(FWD, spec, A8, "bf16", 64, 64);
        tiles(spec, 1, 1, 4);
        return FWD;
    case 6: /* 3-channel stem, ku 1, tm 4, one wave column */
        base(FWD, spec, S4, "fp16", 3, 64);
        tiles(spec, 4, 1, 1);
        spec->waves_m = 1;
        spec->waves_n = 4;
        return FWD;
    case 7: /* two strides per axis with row and column padding */
        base(FWD, spec, S4M2, "fp16", 16, 32);
        tiles(spec, 1, 2, 2);
        spec->waves_m = 2;
        spec->waves_n = 1;
        return FWD;
    /* 8..15: dgrad. */
    case 8:
        base(DGRAD, spec, S4, "fp16", 64, 64);
        tiles(spec, 2, 2, 4);
        return DGRAD;
    case 9:
        base(DGRAD, spec, S4, "bf16", 64, 64);
        tiles(spec, 1, 1, 4);
        return DGRAD;
    case 10:
        base(DGRAD, spec, S16, "fp16", 64, 64);
        tiles(spec, 2, 2, 4);
        return DGRAD;
    case 11:
        base(DGRAD, spec, S16, "bf16", 64, 64);
        tiles(spec, 1, 1, 4);
        return DGRAD;
    case 12: /* the 1-D row (row step 1) */
        base(DGRAD, spec, A8, "fp16", 64, 64);
        tiles(spec, 2, 2, 4);
        return DGRAD;
    case 13:
        base(DGRAD, spec, A8, "bf16", 64, 64);
        tiles(spec, 1, 1, 4);
        return DGRAD;
    case 14: /* two shifts per axis (four shift loops), ku 1 */
        base(DGRAD, spec, S4M2, "fp16", 16, 32);
        tiles(spec, 1, 2, 1);
        spec->waves_m = 4;
        spec->waves_n = 1;
        return DGRAD;
    case 15: /* 3-channel stem, tm 4 */
        base(DGRAD, spec, S4, "fp16", 3, 16);
        tiles(spec, 4, 1, 2);
        return DGRAD;
    /* 16..22: wgrad (ku 1 default). */
    case 16:
        base(WGRAD, spec, S4, "fp16", 3, 64);
        tiles(spec, 2, 2, 1);
        return WGRAD;
    case 17:
        base(WGRAD, spec, S4, "bf16", 3, 64);
        tiles(spec, 1, 1, 1);
        return WGRAD;
    case 18:
        base(WGRAD, spec, S16, "fp16", 3, 64);
        tiles(spec, 2, 2, 1);
        return WGRAD;
    case 19:
        base(WGRAD, spec, S16, "bf16", 3, 64);
        tiles(spec, 1, 1, 1);
        return WGRAD;
    case 20:
        base(WGRAD, spec, A8, "fp16", 128, 64);
        tiles(spec, 2, 2, 2);
        return WGRAD;
    case 21:
        base(WGRAD, spec, A8, "bf16", 256, 64);
        tiles(spec, 1, 1, 2);
        return WGRAD;
    case 22: /* two strides per axis with padding, ku 4, target_blocks 64 */
        base(WGRAD, spec, S4M2, "fp16", 16, 32);
        tiles(spec, 1, 2, 4);
        spec->waves_m = 1;
        spec->waves_n = 2;
        spec->target_blocks = 64;
        return WGRAD;
    case 23: /* rejected: stride 2 is not a multiple of 4 */
        base(FWD, spec, S2, "fp16", 64, 64);
        return FWD;
    case 24: /* rejected: dgrad K 12 is not a multiple of 8 */
        base(DGRAD, spec, S4, "fp16", 64, 12);
        return DGRAD;
    case 25: /* rejected: wgrad K 6 is not a multiple of 4 */
        base(WGRAD, spec, S4, "fp16", 3, 6);
        return WGRAD;
    default:
        return -1;
    }
}

/* Configs past the gfx950 table: config N_GFX950 + j is config k_gfx942[j]
 * built for gfx942. Keep in lockstep with _GFX942 in conv_direct_nchw_patch_emit.py. */
#define N_GFX950 26
static const int k_gfx942[] = {0, 1, 6, 8, 9, 14, 16, 17, 20, 21, 22, 25};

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
        fprintf(stderr, "usage: conv_direct_nchw_patch_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    const char* arch = "gfx950";
    int idx = config_arch(atoi(argv[1]), &arch);
    const char* mode = argc > 2 ? argv[2] : "ll";

    rocke_direct_nchw_patch_spec_t spec;
    int dir = make_cfg(idx, &spec);
    if(dir < 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = dir == FWD ? rocke_build_direct_nchw_patch_fwd_new(&b, &spec, arch)
                                 : dir == DGRAD
                                     ? rocke_build_direct_nchw_patch_dgrad_new(&b, &spec, arch)
                                     : rocke_build_direct_nchw_patch_wgrad_new(&b, &spec, arch);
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
