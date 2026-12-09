/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_fwd_fma_igemm_emit.c -- C-side emitter for the scalar-FMA
 * implicit-GEMM forward convolution (conv_fwd_fma_igemm) parity harness.
 * Selects one of N sampled spec configs by argv[1] (the config index), builds
 * the rocke_conv_fwd_fma_igemm_spec_t identically to the Python emitter
 * conv_fwd_fma_igemm_emit.py, builds the kernel via
 * rocke_build_conv_fwd_fma_igemm_new and lowers via rocke_lower_kernel_to_llvm
 * (per-config arch, flavor AUTO), printing the .ll to stdout so the two outputs
 * can be byte-compared.
 *
 * Config index table (must stay in sync with the Python emitter):
 *   0  fp32, NHWC, tile_n 128, gfx1151
 *   1  fp32, NCHW, tile_n 128, gfx1151
 *   2  fp16, NHWC, tile_n 64, gfx1151
 *   3  bf16, NCHW, tile_n 32, gfx1151
 *   4  fp32, NHWC, tile_n 32, bias, gfx1151
 *   5  fp16, NCHW, tile_n 64, bias, gfx1151
 *   6  fp32, NHWC, tile_n 64, bias + activation, gfx1151
 *   7  bf16, NCHW, tile_n 128, bias + activation, gfx1151
 *   8  fp32, NHWC, tile_n 32, bias + activation + residual, gfx1151
 *   9  fp16, NCHW, tile_n 64, bias + activation + residual, gfx1151
 *   10 fp32, NHWC, tile_n 128, gfx1201
 *   11 bf16, NHWC, tile_n 128, bias + activation + residual, gfx1100
 *   12 dtype fp64 (rejected by both engines)
 *   13 tile_n 48 (rejected by both engines)
 *   14 activation without bias (rejected by both engines)
 *   15 residual without activation (rejected by both engines)
 *   16 dtype NULL (rejected by both engines, not defaulted)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_conv_fwd_fma_igemm.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill the spec for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_cfg(int idx, rocke_conv_fwd_fma_igemm_spec_t* spec, const char** arch)
{
    static const struct
    {
        const char* dtype;
        bool channels_last;
        int tile_n;
        bool has_bias;
        bool has_act;
        bool has_residual;
        const char* arch;
    } kCfgs[] = {
        {"fp32", true, 128, false, false, false, "gfx1151"},
        {"fp32", false, 128, false, false, false, "gfx1151"},
        {"fp16", true, 64, false, false, false, "gfx1151"},
        {"bf16", false, 32, false, false, false, "gfx1151"},
        {"fp32", true, 32, true, false, false, "gfx1151"},
        {"fp16", false, 64, true, false, false, "gfx1151"},
        {"fp32", true, 64, true, true, false, "gfx1151"},
        {"bf16", false, 128, true, true, false, "gfx1151"},
        {"fp32", true, 32, true, true, true, "gfx1151"},
        {"fp16", false, 64, true, true, true, "gfx1151"},
        {"fp32", true, 128, false, false, false, "gfx1201"},
        {"bf16", true, 128, true, true, true, "gfx1100"},
        {"fp64", true, 128, false, false, false, "gfx1151"},
        {"fp32", true, 48, false, false, false, "gfx1151"},
        {"fp32", true, 128, false, true, false, "gfx1151"},
        {"fp32", true, 128, true, false, true, "gfx1151"},
        {NULL, true, 128, false, false, false, "gfx1151"},
    };
    if(idx < 0 || idx >= (int)(sizeof(kCfgs) / sizeof(kCfgs[0])))
        return -1;
    *spec = rocke_conv_fwd_fma_igemm_spec_default();
    spec->dtype = kCfgs[idx].dtype;
    spec->channels_last = kCfgs[idx].channels_last;
    spec->tile_n = kCfgs[idx].tile_n;
    spec->has_bias = kCfgs[idx].has_bias;
    spec->has_act = kCfgs[idx].has_act;
    spec->has_residual = kCfgs[idx].has_residual;
    *arch = kCfgs[idx].arch;
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    rocke_conv_fwd_fma_igemm_spec_t spec;
    const char* arch = "gfx1151";
    if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_conv_fwd_fma_igemm_new(&b, &spec, arch);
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
        char* ir_text = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &ir_text);
        if(st != ROCKE_OK || !ir_text)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(ir_text, stdout);
        free(ir_text);
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* diags = NULL;
        size_t ndiag = 0;
        rocke_verify(kernel, &diags, &ndiag);
        for(size_t i = 0; i < ndiag; i++)
        {
            char* s = rocke_diag_to_string(&diags[i]);
            if(s)
            {
                fputs(s, stdout);
                fputc('\n', stdout);
                free(s);
            }
        }
        rocke_diags_free(diags, ndiag);
    }
    else
    {
        fprintf(stderr, "unknown mode '%s' (expected ll|ir|verify)\n", mode);
        ret = 2;
    }

    rocke_ir_builder_free(&b);
    return ret;
}
