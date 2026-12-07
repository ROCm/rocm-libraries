/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/img2col_emit.c -- C-side emitter for the img2col parity harness.
 * Selects one of N sampled spec configs by argv[1] (the config index), builds
 * rocke_img2col_spec_t identically to the Python emitter img2col_emit.py, builds
 * the kernel via rocke_build_img2col_new + lowers via rocke_lower_kernel_to_llvm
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
#include "rocke/instance_img2col.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `spec` for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_spec(int idx, rocke_img2col_spec_t* spec)
{
    *spec = rocke_img2col_spec_default();
    rocke_conv_problem_t p = spec->problem;

    switch(idx)
    {
    case 0:
        p.N = 1;
        p.Hi = 8;
        p.Wi = 8;
        p.C = 16;
        p.K = 16;
        p.Y = 3;
        p.X = 3;
        spec->block_tile_m = 4;
        spec->block_tile_k = 64;
        spec->vec_k = 1;
        break;
    case 1:
        p.N = 2;
        p.Hi = 16;
        p.Wi = 16;
        p.C = 32;
        p.K = 32;
        p.Y = 3;
        p.X = 3;
        p.pH = 1;
        p.pW = 1;
        spec->block_tile_m = 8;
        spec->block_tile_k = 128;
        spec->vec_k = 4;
        break;
    case 2:
        p.N = 4;
        p.Hi = 32;
        p.Wi = 32;
        p.C = 64;
        p.K = 64;
        p.Y = 3;
        p.X = 3;
        p.pH = 1;
        p.pW = 1;
        spec->block_tile_m = 16;
        spec->block_tile_k = 256;
        spec->vec_k = 8;
        break;
    case 3:
        p.N = 8;
        p.Hi = 56;
        p.Wi = 56;
        p.C = 64;
        p.K = 64;
        p.Y = 3;
        p.X = 3;
        p.pH = 1;
        p.pW = 1;
        spec->block_tile_m = 8;
        spec->block_tile_k = 128;
        spec->vec_k = 8;
        break;
    case 4:
        p.N = 2;
        p.Hi = 16;
        p.Wi = 16;
        p.C = 15;
        p.K = 32;
        p.Y = 3;
        p.X = 3;
        spec->block_tile_m = 8;
        spec->block_tile_k = 120;
        spec->vec_k = 8;
        break;
    case 5:
        p.N = 2;
        p.Hi = 32;
        p.Wi = 32;
        p.C = 32;
        p.K = 32;
        p.Y = 3;
        p.X = 3;
        p.dH = 2;
        p.dW = 2;
        p.pH = 2;
        p.pW = 2;
        spec->block_tile_m = 8;
        spec->block_tile_k = 128;
        spec->vec_k = 4;
        break;
    case 6: /* grouped: both engines' spec checks refuse it (single group only) */
        p.N = 2;
        p.Hi = 16;
        p.Wi = 16;
        p.C = 32;
        p.K = 32;
        p.Y = 3;
        p.X = 3;
        p.groups = 2;
        spec->block_tile_m = 8;
        spec->block_tile_k = 128;
        spec->vec_k = 4;
        break;
    case 7: /* 3-D: both engines' spec checks refuse it (2-D only) */
        p.N = 1;
        p.Hi = 8;
        p.Wi = 8;
        p.C = 16;
        p.K = 16;
        p.Y = 3;
        p.X = 3;
        p.is_3d = true;
        p.Di = 4;
        p.Z = 3;
        p.sD = 1;
        p.pD = 0;
        p.dD = 1;
        spec->block_tile_m = 4;
        spec->block_tile_k = 64;
        spec->vec_k = 1;
        break;
    default:
        return -1;
    }
    spec->problem = p;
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

    rocke_img2col_spec_t spec;
    if(make_spec(idx, &spec) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_img2col_new(&b, &spec, "gfx950");
    if(kernel == NULL)
    {
        /* "builder error: " is the prefix the parity gate reads a refusal
         * message behind, to compare it with the Python engine's. */
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "builder error: %s\n", m ? m : "(no message)");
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
