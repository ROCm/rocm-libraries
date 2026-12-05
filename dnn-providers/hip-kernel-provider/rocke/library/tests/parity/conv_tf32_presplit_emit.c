/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_tf32_presplit_emit.c -- C-side emitter for the TF32 global
 * pre-split pre-pass (conv_tf32_presplit) parity harness. Selects one of N
 * sampled spec configs by argv[1] (the config index), builds the
 * rocke_tf32_presplit_spec_t identically to the Python emitter
 * conv_tf32_presplit_emit.py, builds the kernel via
 * rocke_build_conv_tf32_presplit_new and lowers via rocke_lower_kernel_to_llvm
 * (per-config arch, flavor AUTO), printing the .ll to stdout so the two
 * outputs can be byte-compared.
 *
 * Config index table (must stay in sync with the Python emitter):
 *   0  group 4, vec 4, gfx950
 *   1  group 2, vec 4, gfx950
 *   2  group 1, vec 4, gfx950
 *   3  group 2, vec 2, gfx950
 *   4  group 1, vec 2, gfx950
 *   5  group 1, vec 1 (scalar split), gfx950
 *   6  group 4, vec 4, block 128, gfx950
 *   7  group 4, vec 2 (rejected by both engines)
 *   8  group 3 (rejected by both engines)
 *   9-15  the zero-halo image pre-pass (rocke_halo_pad_spec_t):
 *   9  fp32 copy, vec 4
 *   10 pre-split, group 4, vec 4
 *   11 pre-split, group 2, vec 4
 *   12 pre-split, group 1, vec 1 (scalar split)
 *   13 fp32 copy, vec 1
 *   14 fp32 copy, vec 2, block 128
 *   15 pre-split, group 4, vec 2 (rejected by both engines)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_conv_tf32_presplit.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill the spec for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_cfg(int idx, rocke_tf32_presplit_spec_t* spec, const char** arch)
{
    static const struct
    {
        int group;
        int vec;
        int block_size;
    } kCfgs[] = {
        {4, 4, 256},
        {2, 4, 256},
        {1, 4, 256},
        {2, 2, 256},
        {1, 2, 256},
        {1, 1, 256},
        {4, 4, 128},
        {4, 2, 256},
        {3, 3, 256},
    };
    if(idx < 0 || idx >= (int)(sizeof(kCfgs) / sizeof(kCfgs[0])))
        return -1;
    *spec = rocke_tf32_presplit_spec_default();
    spec->group = kCfgs[idx].group;
    spec->vec = kCfgs[idx].vec;
    spec->block_size = kCfgs[idx].block_size;
    *arch = "gfx950";
    return 0;
}

/* Halo pre-pass configs 9-15. Mirrors the Python _HALO_CONFIGS. */
static int make_halo_cfg(int idx, rocke_halo_pad_spec_t* spec)
{
    static const struct
    {
        int group;
        int vec;
        int block_size;
    } kCfgs[] = {
        {0, 4, 256},
        {4, 4, 256},
        {2, 4, 256},
        {1, 1, 256},
        {0, 1, 256},
        {0, 2, 128},
        {4, 2, 256},
    };
    if(idx < 9 || idx >= 9 + (int)(sizeof(kCfgs) / sizeof(kCfgs[0])))
        return -1;
    *spec = rocke_halo_pad_spec_default();
    spec->group = kCfgs[idx - 9].group;
    spec->vec = kCfgs[idx - 9].vec;
    spec->block_size = kCfgs[idx - 9].block_size;
    return 0;
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    rocke_tf32_presplit_spec_t spec;
    rocke_halo_pad_spec_t halo;
    const char* arch = "gfx950";
    const bool is_halo = idx >= 9;
    if(is_halo ? make_halo_cfg(idx, &halo) != 0 : make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = is_halo ? rocke_build_conv_halo_pad_new(&b, &halo, arch)
                                         : rocke_build_conv_tf32_presplit_new(&b, &spec, arch);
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
