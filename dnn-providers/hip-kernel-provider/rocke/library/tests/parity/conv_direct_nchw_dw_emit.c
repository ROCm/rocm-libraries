/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_direct_nchw_dw_emit.c -- C-side emitter for the
 * native-NCHW depthwise direct convolution parity harness (forward, dgrad and
 * wgrad). Selects one of N sampled spec configs by argv[1] (the config index),
 * builds the rocke_direct_nchw_dw_{fwd,dgrad,wgrad}_spec_t identically to the
 * Python emitter conv_direct_nchw_dw_emit.py, builds the kernel via
 * rocke_build_direct_nchw_dw_*_new and lowers via rocke_lower_kernel_to_llvm
 * (gfx950, flavor AUTO), printing the .ll to stdout so the two outputs can be
 * byte-compared. Keep in lockstep with _CONFIGS in
 * conv_direct_nchw_dw_emit.py (same numbering, same coverage).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_direct_nchw_dw.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

enum dir
{
    FWD,
    DGRAD,
    WGRAD
};

/* One config: direction, problem (KH, KW, stride, PAD, dtype, pad_w) and the
 * knobs (0 = the dataclass default; target_blocks only for the wgrad). */
typedef struct cfg
{
    enum dir d;
    int KH, KW, stride, PAD;
    const char* dtype;
    int pad_w;
    int tile_h, tile_w, rows, vec, planes, waves_per_eu, target_blocks;
    int dot2, mfma; /* the forward's / dgrad's opt-in paths */
} cfg_t;

/* Keep in lockstep with _CONFIGS in conv_direct_nchw_dw_emit.py. */
static const cfg_t kCfgs[] = {
    /* ---- forward ---- */
    /* 0: fp16 3x3 s1 p1, default knobs. */
    {FWD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    /* 1: bf16 3x3 s2 p1, 8x8 tiles of 32 planes. */
    {FWD, 3, 3, 2, 1, "bf16", -1, 8, 8, 0, 0, 32, 0, 0, 0, 0},
    /* 2: fp16 5x5 s2 p2, one 32x64 plane. */
    {FWD, 5, 5, 2, 2, "fp16", -1, 32, 64, 0, 0, 1, 0, 0, 0, 0},
    /* 3: bf16 7x7 s1 p0, one row of 4 per plane, 64 planes. */
    {FWD, 7, 7, 1, 0, "bf16", -1, 1, 4, 1, 0, 64, 0, 0, 0, 0},
    /* 4: fp16 1x31 p0 / column pad 15 (per-axis padding), a 128-wide row. */
    {FWD, 1, 31, 1, 0, "fp16", 15, 1, 128, 1, 0, 8, 0, 0, 0, 0},
    /* 5: fp16 11x11 s1 p5, one 32x64 plane. */
    {FWD, 11, 11, 1, 5, "fp16", -1, 32, 64, 0, 0, 1, 0, 0, 0, 0},
    /* 6: fp16 3x3 s1 p1, rows 4 / vec 8, waves_per_eu 2. */
    {FWD, 3, 3, 1, 1, "fp16", -1, 16, 64, 4, 8, 2, 2, 0, 0, 0},
    /* 7: fp16 3x3 s2 p0 / column pad 1, vec 8, one row per thread. */
    {FWD, 3, 3, 2, 0, "fp16", 1, 8, 16, 1, 8, 8, 0, 0, 0, 0},
    /* ---- dgrad ---- */
    /* 8: fp16 3x3 s1 p1, default knobs. */
    {DGRAD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    /* 9: bf16 3x3 s2 p1, vec 8. */
    {DGRAD, 3, 3, 2, 1, "bf16", -1, 16, 32, 0, 8, 8, 0, 0, 0, 0},
    /* 10: fp16 5x5 s2 p2, one 32x128 plane. */
    {DGRAD, 5, 5, 2, 2, "fp16", -1, 32, 128, 0, 8, 1, 0, 0, 0, 0},
    /* 11: fp16 7x7 s1 p0 (window starts above the tile). */
    {DGRAD, 7, 7, 1, 0, "fp16", -1, 8, 8, 0, 0, 32, 0, 0, 0, 0},
    /* 12: bf16 7x7 s1 p3, one 32x64 plane. */
    {DGRAD, 7, 7, 1, 3, "bf16", -1, 32, 64, 0, 0, 1, 0, 0, 0, 0},
    /* 13: fp16 3x3 s2 p0 / column pad 2, vec 8, waves_per_eu 1. */
    {DGRAD, 3, 3, 2, 0, "fp16", 2, 16, 16, 0, 8, 4, 1, 0, 0, 0},
    /* 14: fp16 5x5 s1 p2, rows 4 / vec 8. */
    {DGRAD, 5, 5, 1, 2, "fp16", -1, 16, 32, 4, 8, 4, 0, 0, 0, 0},
    /* ---- wgrad ---- */
    /* 15: fp16 3x3 s1 p1, default knobs. */
    {WGRAD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    /* 16: bf16 3x3 s2 p1, 8x8 units of 32 images. */
    {WGRAD, 3, 3, 2, 1, "bf16", -1, 8, 8, 0, 0, 32, 0, 2048, 0, 0},
    /* 17: fp16 5x5 s2 p2, one 32x64 unit. */
    {WGRAD, 5, 5, 2, 2, "fp16", -1, 32, 64, 0, 0, 1, 0, 2048, 0, 0},
    /* 18: fp16 7x7 s1 p0, 1x4 units of 64 images. */
    {WGRAD, 7, 7, 1, 0, "fp16", -1, 1, 4, 1, 0, 64, 0, 2048, 0, 0},
    /* 19: bf16 1x31 p0 / column pad 15, a 256-wide row. */
    {WGRAD, 1, 31, 1, 0, "bf16", 15, 1, 256, 1, 0, 4, 0, 2048, 0, 0},
    /* 20: fp16 11x11 s1 p5 (121 taps). */
    {WGRAD, 11, 11, 1, 5, "fp16", -1, 16, 32, 0, 0, 4, 0, 0, 0, 0},
    /* 21: fp16 3x3 s1 p1, rows 4 / vec 8, waves_per_eu 2, target_blocks 64. */
    {WGRAD, 3, 3, 1, 1, "fp16", -1, 16, 64, 4, 8, 2, 2, 64, 0, 0},
    /* ---- rejected by both engines ---- */
    /* 22: forward vec 6 (not whole 16-byte LDS reads). */
    {FWD, 3, 3, 1, 1, "fp16", -1, 0, 36, 0, 6, 0, 0, 0, 0, 0},
    /* 23: dgrad stride 2 with vec 4 (vec / stride is not a multiple of 4). */
    {DGRAD, 3, 3, 2, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    /* 24: wgrad target_blocks 0 (set explicitly below). */
    {WGRAD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, -1, 0, 0},
    /* ---- the opt-in packed (dot2) and Toeplitz MFMA paths ---- */
    /* 25: fp16 3x3 s1 p1, dot2 (big geometry). */
    {FWD, 3, 3, 1, 1, "fp16", -1, 32, 64, 2, 4, 1, 0, 0, 1, 0},
    /* 26: bf16 3x3 s1 p1, dot2, 8 x 56 tiles of 32 planes (vec 8). */
    {FWD, 3, 3, 1, 1, "bf16", -1, 8, 56, 4, 8, 32, 0, 0, 1, 0},
    /* 27: fp16 3x3 s2 p1, dot2, 8 x 56 tiles (vec 8). */
    {FWD, 3, 3, 2, 1, "fp16", -1, 8, 56, 2, 8, 16, 0, 0, 1, 0},
    /* 28: bf16 5x5 s2 p2, dot2, 8 x 8 tiles of 8 planes (vertical lone-tap pairs). */
    {FWD, 5, 5, 2, 2, "bf16", -1, 8, 8, 2, 4, 8, 0, 0, 1, 0},
    /* 29: fp16 7x7 s1 p3, dot2, 28 x 32 tiles (vertical lone-tap pairs). */
    {FWD, 7, 7, 1, 3, "fp16", -1, 28, 32, 4, 4, 8, 0, 0, 1, 0},
    /* 30: bf16 7x7 s1 p3, dot2 (small geometry). */
    {FWD, 7, 7, 1, 3, "bf16", -1, 16, 16, 2, 4, 8, 0, 0, 1, 0},
    /* 31: fp16 3x3 s1 p1, Toeplitz MFMA, 32 x 32 tiles. */
    {FWD, 3, 3, 1, 1, "fp16", -1, 32, 32, 1, 4, 4, 0, 0, 0, 1},
    /* 32: bf16 3x3 s1 p1, Toeplitz MFMA, 64 x 64 tiles, 2 waves per plane. */
    {FWD, 3, 3, 1, 1, "bf16", -1, 64, 64, 2, 4, 2, 0, 0, 0, 1},
    /* 33: fp16 7x7 s1 p3, Toeplitz MFMA, 32 x 64 tiles. */
    {FWD, 7, 7, 1, 3, "fp16", -1, 32, 64, 1, 4, 4, 0, 0, 0, 1},
    /* 34: fp16 3x3 s1 p1, dot2, 8 x 56 tiles (vec 8). */
    {DGRAD, 3, 3, 1, 1, "fp16", -1, 8, 56, 4, 8, 32, 0, 0, 1, 0},
    /* 35: bf16 7x7 s1 p3, dot2, 28 x 32 tiles. */
    {DGRAD, 7, 7, 1, 3, "bf16", -1, 28, 32, 4, 4, 8, 0, 0, 1, 0},
    /* 36: fp16 3x3 s1 p1, Toeplitz MFMA, 32 x 64 tiles. */
    {DGRAD, 3, 3, 1, 1, "fp16", -1, 32, 64, 1, 4, 4, 0, 0, 0, 1},
    /* 37: bf16 7x7 s1 p3, Toeplitz MFMA, 64 x 64 tiles, 2 waves per plane. */
    {DGRAD, 7, 7, 1, 3, "bf16", -1, 64, 64, 2, 4, 2, 0, 0, 0, 1},
    /* 38: rejected by both engines: Toeplitz MFMA at stride 2. */
    {FWD, 3, 3, 2, 1, "fp16", -1, 32, 32, 1, 4, 4, 0, 0, 0, 1},
    /* 39: rejected by both engines: dot2 and mfma together. */
    {FWD, 3, 3, 1, 1, "fp16", -1, 32, 32, 1, 4, 4, 0, 0, 1, 1},

    /* 40: fp16 3x3 s2 p1, dot2, 8 x 16 tiles (vec 8): the stride-2 pymod / pyfloordiv window. */
    {DGRAD, 3, 3, 2, 1, "fp16", -1, 8, 16, 2, 8, 8, 0, 0, 1, 0},
    /* 41: bf16 5x5 s2 p2, dot2, 8 x 16 tiles (vec 8). */
    {DGRAD, 5, 5, 2, 2, "bf16", -1, 8, 16, 2, 8, 8, 0, 0, 1, 0},
    /* 42: fp16 3x3 s1 p1 / column pad 0, dot2. */
    {FWD, 3, 3, 1, 1, "fp16", 0, 8, 8, 1, 4, 4, 0, 0, 1, 0},
    /* 43: fp16 3x3 s1 p1 / column pad 0, Toeplitz MFMA. */
    {FWD, 3, 3, 1, 1, "fp16", 0, 16, 16, 1, 4, 4, 0, 0, 0, 1},
    /* 44: bf16 3x3 s1 p1 / column pad 0, Toeplitz MFMA. */
    {DGRAD, 3, 3, 1, 1, "bf16", 0, 16, 16, 1, 4, 4, 0, 0, 0, 1},
    /* 45: fp16 3x3 s1 p1 / column pad 2, dot2. */
    {DGRAD, 3, 3, 1, 1, "fp16", 2, 8, 8, 1, 4, 4, 0, 0, 1, 0},
    /* 46: rejected by both engines: dot2 tile origin advancing by 12 columns. */
    {FWD, 3, 3, 1, 1, "fp16", -1, 16, 12, 1, 4, 4, 0, 0, 1, 0},
    /* 47: rejected by both engines: dot2 dgrad at stride 2 with a thread column step of 2. */
    {DGRAD, 3, 3, 2, 1, "fp16", -1, 8, 16, 1, 4, 4, 0, 0, 1, 0},
};

static rocke_direct_conv_problem_t make_problem(const cfg_t* c)
{
    rocke_direct_conv_problem_t p = rocke_direct_conv_problem_default();
    p.N = 2;
    p.H = 32;
    p.W = 32;
    p.groups = 64;
    p.cpg = 1;
    p.kpg = 1;
    p.KH = c->KH;
    p.KW = c->KW;
    p.PAD = c->PAD;
    p.stride = c->stride;
    p.dtype = c->dtype;
    p.pad_w = c->pad_w;
    return p;
}

/* Apply the non-zero knobs of `c` to a spec of any of the three types. */
#define APPLY_KNOBS(s, c)                          \
    do                                             \
    {                                              \
        (s)->problem = make_problem(c);            \
        if((c)->tile_h)                            \
            (s)->tile_h = (c)->tile_h;             \
        if((c)->tile_w)                            \
            (s)->tile_w = (c)->tile_w;             \
        if((c)->rows)                              \
            (s)->rows = (c)->rows;                 \
        if((c)->vec)                               \
            (s)->vec = (c)->vec;                   \
        if((c)->planes)                            \
            (s)->planes = (c)->planes;             \
        if((c)->waves_per_eu)                      \
            (s)->waves_per_eu = (c)->waves_per_eu; \
    } while(0)

static rocke_kernel_def_t* build_cfg(int idx, rocke_ir_builder_t* b, const char* arch, int* known)
{
    *known = idx >= 0 && idx < (int)(sizeof(kCfgs) / sizeof(kCfgs[0]));
    if(!*known)
    {
        return NULL;
    }
    const cfg_t* c = &kCfgs[idx];
    if(c->d == FWD)
    {
        rocke_direct_nchw_dw_fwd_spec_t s = rocke_direct_nchw_dw_fwd_spec_default();
        APPLY_KNOBS(&s, c);
        s.dot2 = c->dot2 != 0;
        s.mfma = c->mfma != 0;
        return rocke_build_direct_nchw_dw_fwd_new(b, &s, arch);
    }
    if(c->d == DGRAD)
    {
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        APPLY_KNOBS(&s, c);
        s.dot2 = c->dot2 != 0;
        s.mfma = c->mfma != 0;
        return rocke_build_direct_nchw_dw_dgrad_new(b, &s, arch);
    }
    rocke_direct_nchw_dw_wgrad_spec_t s = rocke_direct_nchw_dw_wgrad_spec_default();
    APPLY_KNOBS(&s, c);
    if(c->target_blocks)
    {
        s.target_blocks = c->target_blocks < 0 ? 0 : c->target_blocks;
    }
    return rocke_build_direct_nchw_dw_wgrad_new(b, &s, arch);
}

/* Configs past the gfx950 table: config N_GFX950 + j is config k_gfx942[j]
 * built for gfx942. Keep in lockstep with _GFX942 in conv_direct_nchw_dw_emit.py. */
#define N_GFX950 48
static const int k_gfx942[] = {0, 1, 4, 8, 9, 13, 15, 16, 19, 21, 25, 26, 31, 40};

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
        fprintf(stderr, "usage: conv_direct_nchw_dw_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    const char* arch = "gfx950";
    int idx = config_arch(atoi(argv[1]), &arch);
    const char* mode = argc > 2 ? argv[2] : "ll";

    rocke_ir_builder_t b;
    int known = 0;
    rocke_kernel_def_t* kernel = build_cfg(idx, &b, arch, &known);
    if(!known)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 2;
    }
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
