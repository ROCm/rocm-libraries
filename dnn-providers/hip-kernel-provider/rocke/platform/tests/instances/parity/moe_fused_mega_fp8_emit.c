/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/moe_fused_mega_fp8_emit.c -- C-side emitter for the FP8 fused-MoE
 * MEGA-kernel parity harness. Selects one of N sampled spec configs by argv[1]
 * (the config index), builds rocke_fused_mega_kernel_spec_fp8_t identically to the
 * Python emitter, builds via rocke_build_moe_fused_mega_gemm_fp8_new and lowers via
 * rocke_lower_kernel_to_llvm (the config's arch, flavor AUTO), printing the .ll to stdout
 * so the two outputs can be byte-compared.
 *
 * Optional argv[2] selects the output mode:
 *   "ll"     (default) - lower to LLVM and print
 *   "ir"               - print ck.dsl.ir/v1 serialization
 *   "verify"           - run verifier; print each diagnostic on its own line
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_moe_fused_mega_fp8.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `spec` for config index `idx`; sets *persistent and *arch (the target it
 * builds for). Returns 0, or -1 if unknown. Mirrors the Python
 * FusedMegaKernelSpecFp8(...) constructions. */
static int make_spec(int idx,
                     rocke_fused_mega_kernel_spec_fp8_t* spec,
                     bool* persistent,
                     const char** arch)
{
    *spec = rocke_fused_mega_kernel_spec_fp8_default();
    *persistent = false;
    *arch = "gfx950";

    switch(idx)
    {
    case 0: /* baseline: gate_up_k=32, down_k=32, use_dtla=False, no cadence */
        spec->name = "moe_fused_mega_fp8_baseline";
        spec->tile_m = 16;
        spec->tile_n_inter = 256;
        spec->gate_up_k = 32;
        spec->down_k = 32;
        spec->use_dtla = false;
        spec->has_sched_cadence = false; /* Python None */
        break;
    case 1: /* l7 hero: gate_up_k=128, down_k=128, use_dtla=False, no cadence */
        spec->name = "moe_fused_mega_fp8_l7_hero";
        spec->tile_m = 16;
        spec->tile_n_inter = 256;
        spec->gate_up_k = 128;
        spec->down_k = 128;
        spec->use_dtla = false;
        spec->has_sched_cadence = false; /* Python None */
        break;
    case 2: /* l8 dtla: use_dtla=True, sched_cadence="none" */
        spec->name = "moe_fused_mega_fp8_l8_dtla";
        spec->tile_m = 16;
        spec->tile_n_inter = 256;
        spec->gate_up_k = 128;
        spec->down_k = 128;
        spec->use_dtla = true;
        spec->has_sched_cadence = true;
        spec->sched_cadence = "none";
        break;
    case 3: /* l9 iglp: use_dtla=True, sched_cadence="iglp1" */
        spec->name = "moe_fused_mega_fp8_l9_iglp";
        spec->tile_m = 16;
        spec->tile_n_inter = 256;
        spec->gate_up_k = 128;
        spec->down_k = 128;
        spec->use_dtla = true;
        spec->has_sched_cadence = true;
        spec->sched_cadence = "iglp1";
        break;
    case 4: /* prod: l9 config, persistent=False */
        spec->name = "moe_fused_mega_fp8_prod";
        spec->tile_m = 16;
        spec->tile_n_inter = 256;
        spec->gate_up_k = 128;
        spec->down_k = 128;
        spec->use_dtla = true;
        spec->has_sched_cadence = true;
        spec->sched_cadence = "iglp1";
        *persistent = false;
        break;
    case 5: /* persistent: l9 config, persistent=True */
        spec->name = "moe_fused_mega_fp8_persistent";
        spec->tile_m = 16;
        spec->tile_n_inter = 256;
        spec->gate_up_k = 128;
        spec->down_k = 128;
        spec->use_dtla = true;
        spec->has_sched_cadence = true;
        spec->sched_cadence = "iglp1";
        *persistent = true;
        break;
    /* The spec gfx942 dispatch ships (dispatch.families.moe's K=32 retile: the
     * 16x16x128 atom is gfx950-only), where the hidden activation requantizes
     * to the FNUZ fp8e4m3 bound 240, not 448. 6 is the non-persistent kernel,
     * 7 the persistent one. */
    case 6:
    case 7:
        spec->name = "moe_fp8_k32";
        spec->gate_up_k = 32;
        spec->down_k = 32;
        *persistent = idx == 7;
        *arch = "gfx942";
        break;
    default:
        return -1;
    }
    /* __post_init__: resolve block_size from warp_m*warp_n*wave_size. */
    rocke_fused_mega_kernel_spec_fp8_post_init(spec);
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

    rocke_fused_mega_kernel_spec_fp8_t spec;
    bool persistent = false;
    const char* arch = NULL;
    if(make_spec(idx, &spec, &persistent, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    /* levers NULL => Python import-time defaults (golden-safe). */
    rocke_kernel_def_t* kernel
        = rocke_build_moe_fused_mega_gemm_fp8_new(&b, &spec, arch, persistent, NULL);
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
