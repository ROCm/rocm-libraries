/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/moe_fused_mega_emit.c -- C-side emitter for the
 * moe_fused_mega parity harness. Selects one of N sampled spec configs by
 * argv[1] (the config index), builds rocke_moe_fused_mega_kernel_spec_t
 * identically to the Python emitter moe_fused_mega_emit.py, builds the kernel
 * via rocke_build_moe_fused_mega_gemm_new + lowers via rocke_lower_kernel_to_llvm
 * (arch gfx950, flavor AUTO) and prints the .ll to stdout so the two outputs
 * can be byte-compared.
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
#include "rocke/instance_moe_fused_mega.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `spec` for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_spec(int idx, rocke_moe_fused_mega_kernel_spec_t* spec)
{
    *spec = rocke_moe_fused_mega_kernel_spec_default();

    switch(idx)
    {
    case 0: /* moe_mega_baseline */
        spec->name = "moe_mega_baseline";
        spec->tile_m = 32;
        spec->tile_n_inter = 256;
        spec->tile_k_gu = 32;
        spec->tile_n_down = 256;
        spec->tile_k_down = 64;
        spec->dtype = "fp16";
        break;
    case 1: /* moe_mega_tuned_m16 */
        spec->name = "moe_mega_tuned_m16";
        spec->tile_m = 16;
        spec->tile_n_inter = 256;
        spec->tile_k_gu = 32;
        spec->tile_n_down = 256;
        spec->tile_k_down = 64;
        spec->dtype = "fp16";
        break;
    case 2: /* moe_mega_large_k */
        spec->name = "moe_mega_large_k";
        spec->tile_m = 32;
        spec->tile_n_inter = 256;
        spec->tile_k_gu = 64;
        spec->tile_n_down = 256;
        spec->tile_k_down = 128;
        spec->dtype = "fp16";
        break;
    case 3: /* moe_mega_wide_n */
        /* tile_k_down is 32 rather than 64 to keep the LDS pool inside gfx950's
         * 163840 B: at 64 this config needs 165888 B. Both wide-N dims are the
         * point of the sample, so the down-GEMM K tile is what gives. */
        spec->name = "moe_mega_wide_n";
        spec->tile_m = 32;
        spec->tile_n_inter = 512;
        spec->tile_k_gu = 32;
        spec->tile_n_down = 512;
        spec->tile_k_down = 32;
        spec->dtype = "fp16";
        break;
    case 4: /* moe_mega_fp8 */
        spec->name = "moe_mega_fp8";
        spec->tile_m = 32;
        spec->tile_n_inter = 256;
        spec->tile_k_gu = 32;
        spec->tile_n_down = 256;
        spec->tile_k_down = 64;
        spec->dtype = "fp8e4m3";
        break;
    case 5: /* moe_mega_bf16 */
        spec->name = "moe_mega_bf16";
        spec->tile_m = 32;
        spec->tile_n_inter = 256;
        spec->tile_k_gu = 32;
        spec->tile_n_down = 256;
        spec->tile_k_down = 64;
        spec->dtype = "bf16";
        break;
    default:
        return -1;
    }
    rocke_moe_fused_mega_kernel_spec_finalize(spec);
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

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }

    rocke_moe_fused_mega_kernel_spec_t spec;
    if(make_spec(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_moe_fused_mega_gemm_new(&b, &spec, "gfx950");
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
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, "gfx950", &llvm_text);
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
