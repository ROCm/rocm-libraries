/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_nchw_phase_emit.c -- C-side emitter for the parity
 * harness of the phase-split helper kernels of the native-NCHW pointwise
 * stride-2 plans (rocke_build_nchw_subsample_new /
 * rocke_build_nchw_scatter_new). Selects one of N spec configs by argv[1],
 * builds the kernel and lowers it via rocke_lower_kernel_to_llvm (gfx950,
 * flavor AUTO), printing the .ll to stdout so the two outputs can be
 * byte-compared. Keep in lockstep with _CONFIGS in conv_nchw_phase_emit.py
 * (same numbering, same coverage).
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_conv_nchw_phase.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct phase_cfg
{
    bool scatter;
    rocke_nchw_subsample_spec_t ss;
    rocke_nchw_scatter_spec_t sc;
} phase_cfg_t;

/* idx -> (kind, dtype). 4 and 5 are rejected by both engines (dtype). */
static int make_cfg(int idx, phase_cfg_t* cfg)
{
    static const struct
    {
        bool scatter;
        const char* dtype;
    } table[] = {
        {false, "fp16"},
        {false, "bf16"},
        {true, "fp16"},
        {true, "bf16"},
        {false, "fp32"},
        {true, "fp32"},
    };
    if(idx < 0 || idx >= (int)(sizeof table / sizeof table[0]))
    {
        return -1;
    }
    cfg->scatter = table[idx].scatter;
    cfg->ss = rocke_nchw_subsample_spec_default();
    cfg->sc = rocke_nchw_scatter_spec_default();
    cfg->ss.dtype = table[idx].dtype;
    cfg->sc.dtype = table[idx].dtype;
    return 0;
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: conv_nchw_phase_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = argc > 2 ? argv[2] : "ll";
    const char* arch = "gfx950";

    phase_cfg_t cfg;
    if(make_cfg(idx, &cfg) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = cfg.scatter ? rocke_build_nchw_scatter_new(&b, &cfg.sc, arch)
                                             : rocke_build_nchw_subsample_new(&b, &cfg.ss, arch);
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
