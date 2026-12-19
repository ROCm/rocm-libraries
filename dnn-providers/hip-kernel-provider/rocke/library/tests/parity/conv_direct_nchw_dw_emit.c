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
} cfg_t;

/* Keep in lockstep with _CONFIGS in conv_direct_nchw_dw_emit.py. */
static const cfg_t kCfgs[] = {
    /* ---- forward ---- */
    /* 0: fp16 3x3 s1 p1, default knobs. */
    {FWD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0},
    /* 1: bf16 3x3 s2 p1, 8x8 tiles of 32 planes. */
    {FWD, 3, 3, 2, 1, "bf16", -1, 8, 8, 0, 0, 32, 0, 0},
    /* 2: fp16 5x5 s2 p2, one 32x64 plane. */
    {FWD, 5, 5, 2, 2, "fp16", -1, 32, 64, 0, 0, 1, 0, 0},
    /* 3: bf16 7x7 s1 p0, one row of 4 per plane, 64 planes. */
    {FWD, 7, 7, 1, 0, "bf16", -1, 1, 4, 1, 0, 64, 0, 0},
    /* 4: fp16 1x31 p0 / column pad 15 (per-axis padding), a 128-wide row. */
    {FWD, 1, 31, 1, 0, "fp16", 15, 1, 128, 1, 0, 8, 0, 0},
    /* 5: fp16 11x11 s1 p5, one 32x64 plane. */
    {FWD, 11, 11, 1, 5, "fp16", -1, 32, 64, 0, 0, 1, 0, 0},
    /* 6: fp16 3x3 s1 p1, rows 4 / vec 8, waves_per_eu 2. */
    {FWD, 3, 3, 1, 1, "fp16", -1, 16, 64, 4, 8, 2, 2, 0},
    /* 7: fp16 3x3 s2 p0 / column pad 1, vec 8, one row per thread. */
    {FWD, 3, 3, 2, 0, "fp16", 1, 8, 16, 1, 8, 8, 0, 0},
    /* ---- dgrad ---- */
    /* 8: fp16 3x3 s1 p1, default knobs. */
    {DGRAD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0},
    /* 9: bf16 3x3 s2 p1, vec 8. */
    {DGRAD, 3, 3, 2, 1, "bf16", -1, 16, 32, 0, 8, 8, 0, 0},
    /* 10: fp16 5x5 s2 p2, one 32x128 plane. */
    {DGRAD, 5, 5, 2, 2, "fp16", -1, 32, 128, 0, 8, 1, 0, 0},
    /* 11: fp16 7x7 s1 p0 (window starts above the tile). */
    {DGRAD, 7, 7, 1, 0, "fp16", -1, 8, 8, 0, 0, 32, 0, 0},
    /* 12: bf16 7x7 s1 p3, one 32x64 plane. */
    {DGRAD, 7, 7, 1, 3, "bf16", -1, 32, 64, 0, 0, 1, 0, 0},
    /* 13: fp16 3x3 s2 p0 / column pad 2, vec 8, waves_per_eu 1. */
    {DGRAD, 3, 3, 2, 0, "fp16", 2, 16, 16, 0, 8, 4, 1, 0},
    /* 14: fp16 5x5 s1 p2, rows 4 / vec 8. */
    {DGRAD, 5, 5, 1, 2, "fp16", -1, 16, 32, 4, 8, 4, 0, 0},
    /* ---- wgrad ---- */
    /* 15: fp16 3x3 s1 p1, default knobs. */
    {WGRAD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0},
    /* 16: bf16 3x3 s2 p1, 8x8 units of 32 images. */
    {WGRAD, 3, 3, 2, 1, "bf16", -1, 8, 8, 0, 0, 32, 0, 2048},
    /* 17: fp16 5x5 s2 p2, one 32x64 unit. */
    {WGRAD, 5, 5, 2, 2, "fp16", -1, 32, 64, 0, 0, 1, 0, 2048},
    /* 18: fp16 7x7 s1 p0, 1x4 units of 64 images. */
    {WGRAD, 7, 7, 1, 0, "fp16", -1, 1, 4, 1, 0, 64, 0, 2048},
    /* 19: bf16 1x31 p0 / column pad 15, a 256-wide row. */
    {WGRAD, 1, 31, 1, 0, "bf16", 15, 1, 256, 1, 0, 4, 0, 2048},
    /* 20: fp16 11x11 s1 p5 (121 taps). */
    {WGRAD, 11, 11, 1, 5, "fp16", -1, 16, 32, 0, 0, 4, 0, 0},
    /* 21: fp16 3x3 s1 p1, rows 4 / vec 8, waves_per_eu 2, target_blocks 64. */
    {WGRAD, 3, 3, 1, 1, "fp16", -1, 16, 64, 4, 8, 2, 2, 64},
    /* ---- rejected by both engines ---- */
    /* 22: forward vec 6 (not whole 16-byte LDS reads). */
    {FWD, 3, 3, 1, 1, "fp16", -1, 0, 36, 0, 6, 0, 0, 0},
    /* 23: dgrad stride 2 with vec 4 (vec / stride is not a multiple of 4). */
    {DGRAD, 3, 3, 2, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, 0},
    /* 24: wgrad target_blocks 0 (set explicitly below). */
    {WGRAD, 3, 3, 1, 1, "fp16", -1, 0, 0, 0, 0, 0, 0, -1},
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
        return rocke_build_direct_nchw_dw_fwd_new(b, &s, arch);
    }
    if(c->d == DGRAD)
    {
        rocke_direct_nchw_dw_dgrad_spec_t s = rocke_direct_nchw_dw_dgrad_spec_default();
        APPLY_KNOBS(&s, c);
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

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: conv_direct_nchw_dw_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = argc > 2 ? argv[2] : "ll";
    const char* arch = "gfx950";

    rocke_ir_builder_t b;
    int known = 0;
    rocke_kernel_def_t* kernel = build_cfg(idx, &b, arch, &known);
    if(!known)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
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
