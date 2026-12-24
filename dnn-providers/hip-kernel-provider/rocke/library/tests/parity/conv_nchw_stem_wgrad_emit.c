/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_nchw_stem_wgrad_emit.c -- C-side emitter for the parity
 * harness of the helper kernels of the polyphase native-NCHW stem / patch
 * wgrad plans (rocke_build_nchw_stem_phase_split_new /
 * rocke_build_nchw_stem_gather_new). Selects one of N spec configs by
 * argv[1], builds the kernel and lowers it via rocke_lower_kernel_to_llvm
 * (gfx950, flavor AUTO), printing the .ll to stdout so the two outputs can be
 * byte-compared. Keep in lockstep with _CONFIGS in conv_nchw_stem_wgrad_emit.py
 * (same numbering, same coverage).
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_conv_nchw_stem_wgrad.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct stem_cfg
{
    bool gather;
    rocke_nchw_stem_phase_split_spec_t ps;
    rocke_nchw_stem_gather_spec_t ga;
} stem_cfg_t;

/* idx -> (split, dtype, factor) or (gather, dtype, R, P). 8..10 are rejected
 * by both engines (dtype, factor). */
static int make_cfg(int idx, stem_cfg_t* cfg)
{
    static const struct
    {
        bool gather;
        const char* dtype;
        int factor, R, P;
    } table[] = {
        {false, "fp16", 2, 0, 0},
        {false, "bf16", 2, 0, 0},
        {false, "fp16", 4, 0, 0},
        {false, "bf16", 8, 0, 0},
        {false, "fp16", 16, 0, 0},
        {true, "fp16", 0, 7, 3},
        {true, "bf16", 0, 3, 1},
        {true, "fp16", 0, 5, 2},
        {false, "fp32", 2, 0, 0},
        {false, "fp16", 3, 0, 0},
        {true, "fp32", 0, 7, 3},
    };
    if(idx < 0 || idx >= (int)(sizeof table / sizeof table[0]))
    {
        return -1;
    }
    cfg->gather = table[idx].gather;
    cfg->ps = rocke_nchw_stem_phase_split_spec_default();
    cfg->ga = rocke_nchw_stem_gather_spec_default();
    cfg->ps.dtype = table[idx].dtype;
    cfg->ps.factor = table[idx].factor;
    cfg->ga.dtype = table[idx].dtype;
    cfg->ga.R = table[idx].R;
    cfg->ga.P = table[idx].P;
    return 0;
}

/* Configs past the gfx950 table: config N_GFX950 + j is config k_gfx942[j]
 * built for gfx942. Keep in lockstep with _GFX942 in conv_nchw_stem_wgrad_emit.py. */
#define N_GFX950 11
static const int k_gfx942[] = {0, 1, 3, 5, 6, 8};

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
    if(argc < 2)
    {
        fprintf(stderr, "usage: conv_nchw_stem_wgrad_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    const char* arch = "gfx950";
    int idx = config_arch(atoi(argv[1]), &arch);
    const char* mode = argc > 2 ? argv[2] : "ll";

    stem_cfg_t cfg;
    if(make_cfg(idx, &cfg) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = cfg.gather
                                     ? rocke_build_nchw_stem_gather_new(&b, &cfg.ga, arch)
                                     : rocke_build_nchw_stem_phase_split_new(&b, &cfg.ps, arch);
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
