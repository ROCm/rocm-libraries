/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/batchnorm2d_emit.c -- C-side emitter for the BatchNorm2D parity
 * STRESS harness. Selects one config by argv[1] (the config index), builds
 * rocke_batchnorm2d_spec_t identically to the Python emitter
 * batchnorm2d_emit.py, lowers via rocke_batchnorm2d_lower_to_llvm (the
 * config's arch, default gfx950; flavor AUTO) and prints the .ll to stdout so the two outputs can be
 * byte-compared.
 *
 * The config table MUST stay in lockstep with CONFIGS in batchnorm2d_emit.py.
 *
 * Optional argv[2] selects the output mode:
 *   "ll"     (default) - lower to LLVM and print
 *   "ir"               - print ck.dsl.ir/v1 serialization
 *   "verify"           - run verifier; print each diagnostic on its own line
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/helper_rocke.core.arch.h"
#include "rocke/instance_batchnorm2d.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct
{
    int n;
    int c;
    int h;
    int w;
    int block_size;
    int vec;
    const char* dtype;
    bool training;
    bool legacy_smv; /* former save_mean_invstd; no longer changes the kernel */
    int channels_per_block;
    int n_groups;
    bool fast_reduce;
    bool dynamic;
    const char* out_dtype; /* NULL = "" (same as dtype) */
    const char* legacy_stat_form; /* former stat_form; no longer changes the kernel */
    /* NULL => gfx950. The spec's wave_size is this target's, as the
     * dispatcher sets it, and the kernel is built for and lowered to it. */
    const char* arch;
    int reg_chunks; /* > 0: register-cached training forward */
    bool ragged;
} bn_cfg_t;

/* MUST match CONFIGS in batchnorm2d_emit.py (index for index). */
static const bn_cfg_t CONFIGS[] = {
    /* 0..2 small single-pass, training */
    {2, 8, 16, 16, 64, 2, "f16", true, false, 1, 1, false},
    {2, 8, 16, 16, 64, 2, "bf16", true, false, 1, 1, false},
    {2, 8, 16, 16, 64, 2, "f16", true, true, 1, 1, false},
    /* 3..4 inference */
    {2, 8, 16, 16, 64, 2, "f16", false, false, 1, 1, false},
    {2, 8, 16, 16, 64, 2, "bf16", false, false, 1, 1, false},
    /* 5..7 vec / block sweep */
    {2, 8, 32, 32, 128, 4, "f16", true, false, 1, 1, false},
    {4, 4, 16, 16, 64, 4, "bf16", true, true, 1, 1, false},
    {1, 16, 8, 8, 64, 2, "f16", true, false, 1, 1, false},
    /* 8 fp16 alias */
    {2, 8, 16, 16, 64, 2, "fp16", true, false, 1, 1, false},
    /* 9..11 two-pass */
    {8, 4, 32, 32, 64, 2, "f16", true, false, 1, 1, false},
    {8, 4, 32, 32, 64, 2, "bf16", false, false, 1, 1, false},
    {8, 4, 32, 32, 64, 4, "f16", true, true, 1, 1, false},
    /* 12..15 channels_per_block > 1 lever */
    {2, 8, 16, 16, 64, 2, "f16", true, false, 2, 1, false},
    {2, 8, 16, 16, 64, 2, "bf16", false, false, 4, 1, false},
    {4, 4, 16, 16, 64, 4, "bf16", true, true, 2, 1, false},
    {8, 4, 32, 32, 64, 2, "f16", true, false, 4, 1, false},
    /* 16..18 n_groups > 1 lever (inference) */
    {4, 4, 16, 16, 256, 2, "f16", false, false, 1, 2, false},
    {4, 4, 16, 16, 256, 2, "bf16", false, false, 1, 4, false},
    {4, 8, 16, 16, 256, 2, "f16", false, false, 2, 2, false},
    /* 19..21 fast_reduce lever (training-only) */
    {2, 8, 16, 16, 64, 2, "f16", true, false, 1, 1, true},
    {4, 4, 16, 16, 128, 2, "bf16", true, true, 1, 1, true},
    {2, 8, 16, 16, 64, 2, "f16", true, false, 2, 1, true},
    /* 22..28 HW tail (not divisible by block_size*vec): real CNN shapes */
    {1, 16, 14, 14, 64, 2, "f16", true, false, 1, 1, false},
    {1, 16, 14, 14, 64, 2, "f16", false, false, 1, 1, false},
    {1, 144, 56, 56, 256, 4, "f16", true, false, 1, 1, false},
    {1, 480, 24, 24, 128, 4, "bf16", true, true, 1, 1, false},
    {1, 16, 14, 14, 64, 2, "f16", true, false, 1, 1, true},
    {1, 16, 14, 14, 64, 2, "f16", true, false, 2, 1, false},
    {2, 16, 14, 14, 64, 2, "f16", true, false, 1, 1, false},
    /* 29..33 n_groups > 1 lever (training) */
    {4, 4, 16, 16, 256, 2, "f16", true, false, 1, 2, false},
    {4, 4, 16, 16, 256, 2, "bf16", true, false, 1, 4, false},
    {4, 8, 16, 16, 256, 2, "f16", true, false, 2, 2, false},
    {4, 4, 16, 16, 256, 2, "f16", true, true, 1, 2, false},
    {4, 4, 16, 16, 128, 2, "f16", true, false, 1, 2, true},
    /* 34..39 n_groups > 1, masked tail: HW does not divide
     * hw_threads*vec exactly (7x7=49, 14x14=196), exercising the new
     * tail_chunks_ng path */
    {4, 4, 7, 7, 256, 2, "f16", true, false, 1, 4, false},
    {4, 4, 14, 14, 256, 2, "f16", true, false, 1, 4, false},
    {4, 4, 7, 7, 256, 2, "f16", false, false, 1, 4, false},
    {4, 4, 7, 7, 256, 2, "f16", true, true, 1, 4, false},
    {4, 4, 7, 7, 128, 2, "f16", true, false, 1, 2, true},
    {4, 4, 7, 7, 256, 2, "bf16", true, false, 1, 4, false},
    /* 40..42 dynamic (AOT-generic) variant, channels_per_block=1, n_groups=1 */
    {2, 8, 14, 14, 256, 4, "f16", true, false, 1, 1, false, true},
    {1, 16, 8, 8, 64, 2, "f16", false, false, 1, 1, false, true},
    {2, 8, 16, 16, 64, 2, "f16", true, true, 1, 1, true, true},
    /* 43..45 dynamic + channels_per_block > 1 (needs no kernel-body masking) */
    {2, 8, 14, 14, 256, 4, "f16", true, false, 2, 1, false, true},
    {1, 16, 8, 8, 64, 2, "f16", false, false, 4, 1, false, true},
    {2, 8, 16, 16, 64, 2, "bf16", true, true, 2, 1, true, true},
    /* 46..49 dynamic + n_groups > 1 (runtime og-loop, masked hw_threads tail) */
    {4, 4, 14, 14, 256, 2, "f16", true, false, 1, 2, false, true},
    {4, 4, 7, 7, 256, 2, "f16", true, false, 1, 4, false, true},
    {4, 4, 16, 16, 256, 2, "f16", false, false, 1, 2, false, true},
    {4, 8, 14, 14, 256, 2, "bf16", true, true, 2, 2, true, true},
    /* 50..53 wave32 targets: the arch-bound rules are checked against the
     * build's arch, not a fixed gfx950 */
    {2, 8, 14, 14, 256, 4, "f16", true, false, 1, 1, false, false, NULL, NULL, "gfx1100"},
    {2, 8, 16, 16, 64, 2, "f16", true, false, 1, 1, true, false, NULL, NULL, "gfx1100"},
    {2, 8, 16, 16, 64, 2, "bf16", true, true, 1, 1, true, false, NULL, NULL, "gfx1201"},
    {2, 8, 14, 14, 256, 4, "f16", true, false, 1, 1, false, true, NULL, NULL, "gfx1100"},
    /* 54..55 channels_per_block > 1 with a multi-wave fast_reduce: the
     * cross-warp LDS fold runs once per channel over the same slots, so the
     * channel loop's barrier between them is in the compared IR */
    {2, 8, 16, 16, 256, 2, "f16", true, false, 2, 1, true},
    {2, 8, 16, 16, 256, 2, "f16", true, false, 2, 1, true, false, NULL, NULL, "gfx1100"},
    /* 56..61 f32 data (static and dynamic) */
    {2, 8, 14, 14, 256, 4, "f32", true, false, 1, 1, false, true},
    {1, 16, 8, 8, 64, 2, "f32", false, false, 1, 1, false, true},
    {2, 8, 16, 16, 64, 2, "f32", true, true, 1, 1, true, true},
    {4, 8, 14, 14, 256, 4, "f32", true, true, 2, 2, false, true},
    {2, 8, 16, 16, 64, 2, "f32", true, true, 1, 1, false},
    {2, 8, 16, 16, 64, 4, "f32", false, false, 1, 1, false},
    /* 62 dynamic, 16-bit, shipped vec=8 / block 512 class */
    {2, 8, 7, 7, 512, 8, "bf16", true, true, 1, 1, true, true},
    /* 63..76 mixed output dtype (f32 Y for f16 / bf16 X) and legacy_stat_form */
    {2, 8, 14, 14, 256, 4, "f16", true, false, 1, 1, false, true, "f32"},
    {4, 4, 14, 14, 256, 2, "bf16", true, false, 1, 2, true, true, "f32"},
    {2, 8, 7, 7, 512, 8, "f16", true, false, 1, 1, true, true, "f32"},
    {1, 16, 8, 8, 64, 2, "f16", false, false, 1, 1, false, true, "", "inv_var"},
    {1, 16, 8, 8, 64, 4, "bf16", false, false, 1, 1, false, true, "f32", "inv_var"},
    {1, 16, 8, 8, 64, 4, "f32", false, false, 1, 1, false, true, "", "inv_var"},
    {4, 4, 16, 16, 256, 2, "f16", false, false, 1, 2, false, true, "f32"},
    {2, 8, 16, 16, 64, 2, "f16", true, false, 1, 1, false, false, "f32"},
    {8, 4, 32, 32, 64, 2, "bf16", true, false, 1, 1, false, false, "f32"},
    {4, 4, 7, 7, 256, 2, "f16", true, false, 1, 4, false, false, "f32"},
    {2, 8, 16, 16, 64, 2, "f16", false, false, 1, 1, false, false, "", "inv_var"},
    {4, 4, 16, 16, 256, 2, "bf16", false, false, 1, 2, false, false, "f32", "inv_var"},
    {2, 8, 16, 16, 64, 4, "f32", false, false, 1, 1, false, false, "", "inv_var"},
    {1, 16, 14, 14, 64, 2, "f16", false, false, 1, 1, false, false, "f32"},
    /* 77..86 register-cached training forward (reg_chunks); blocks <= 512
     * prefetch the running statistics, 1024 writes them first */
    {2, 8, 14, 14, 256, 4, "f16", true, false, 1, 1, false, true, "", "", NULL, 4},
    {2, 8, 14, 14, 256, 8, "bf16", true, false, 1, 1, true, true, "", "", NULL, 8},
    {2, 8, 14, 14, 512, 4, "f32", true, false, 1, 1, true, true, "", "", NULL, 2},
    {2, 8, 14, 14, 1024, 4, "f16", true, false, 1, 1, true, true, "", "", NULL, 12},
    {2, 8, 14, 14, 1024, 8, "bf16", true, false, 1, 1, false, true, "", "", NULL, 1},
    {2, 8, 14, 14, 256, 1, "f16", true, false, 1, 1, false, true, "", "", NULL, 1},
    {2, 8, 14, 14, 256, 1, "f32", true, false, 1, 1, true, true, "", "", NULL, 2},
    {2, 8, 14, 14, 512, 8, "f16", true, false, 1, 1, false, true, "f32", "", NULL, 16},
    {2, 8, 14, 14, 64, 4, "f16", true, false, 1, 1, true, true, "", "", NULL, 3},
    {2, 8, 14, 14, 256, 4, "fp16", true, false, 1, 1, false, true, "", "", NULL, 4},
    /* 87..91 ragged: H*W not a multiple of vec */
    {2, 8, 7, 7, 256, 2, "f16", true, false, 1, 1, true, true, "", "", NULL, 2, true},
    {2, 8, 7, 7, 1024, 4, "bf16", true, false, 1, 1, true, true, "", "", NULL, 6, true},
    {2, 8, 7, 7, 512, 8, "f16", true, false, 1, 1, false, true, "f32", "", NULL, 3, true},
    {2, 8, 7, 7, 256, 4, "f32", true, false, 1, 1, true, true, "", "", NULL, 6, true},
    {2, 8, 7, 7, 1024, 8, "bf16", true, false, 1, 1, false, true, "", "", NULL, 12, true},
    /* 92..94 wave32 targets */
    {2, 8, 14, 14, 256, 4, "f16", true, false, 1, 1, true, true, "", "", "gfx1100", 4},
    {2, 8, 7, 7, 1024, 8, "bf16", true, false, 1, 1, true, true, "", "", "gfx1100", 8, true},
    {2, 8, 7, 7, 512, 4, "f32", true, false, 1, 1, false, true, "", "", "gfx1201", 2, true},
};

#define NCFG ((int)(sizeof(CONFIGS) / sizeof(CONFIGS[0])))

static const char* cfg_arch(int idx)
{
    return CONFIGS[idx].arch != NULL ? CONFIGS[idx].arch : "gfx950";
}

static int make_spec(int idx, rocke_batchnorm2d_spec_t* spec)
{
    if(idx < 0 || idx >= NCFG)
        return -1;
    *spec = rocke_batchnorm2d_spec_default();
    spec->n = CONFIGS[idx].n;
    spec->c = CONFIGS[idx].c;
    spec->h = CONFIGS[idx].h;
    spec->w = CONFIGS[idx].w;
    spec->block_size = CONFIGS[idx].block_size;
    spec->vec = CONFIGS[idx].vec;
    spec->dtype = CONFIGS[idx].dtype;
    spec->training = CONFIGS[idx].training;
    if(CONFIGS[idx].out_dtype != NULL)
        spec->out_dtype = CONFIGS[idx].out_dtype;
    spec->channels_per_block = CONFIGS[idx].channels_per_block;
    spec->n_groups = CONFIGS[idx].n_groups;
    spec->fast_reduce = CONFIGS[idx].fast_reduce;
    spec->dynamic = CONFIGS[idx].dynamic;
    spec->reg_chunks = CONFIGS[idx].reg_chunks;
    spec->ragged = CONFIGS[idx].ragged;
    {
        const rocke_archtarget_t* target = rocke_archtarget_from_gfx(cfg_arch(idx));
        if(target == NULL)
            return -1;
        spec->wave_size = target->wave_size;
    }
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index 0..%d> [ll|ir|verify]\n", argv[0], NCFG - 1);
        return 2;
    }
    if(strcmp(argv[1], "--count") == 0)
    {
        printf("%d\n", NCFG);
        return 0;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }

    rocke_batchnorm2d_spec_t spec;
    if(make_spec(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b = {0};
    rocke_kernel_def_t* kernel = rocke_build_batchnorm2d_new(&b, &spec, cfg_arch(idx));
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "build failed: %s\n", m ? m : "(no message)");
        rocke_ir_builder_free(&b);
        return 1;
    }

    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, cfg_arch(idx), &llvm_text);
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
        char* text = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &text);
        if(st != ROCKE_OK || !text)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(text, stdout);
        free(text);
    }
    else
    { /* verify */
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

    rocke_ir_builder_free(&b);
    return 0;
}
