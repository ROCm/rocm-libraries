/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/conv_dgrad_weight_flip_emit.c -- C-side emitter for the dgrad
 * weight flip (conv_dgrad_weight_flip) parity harness. Selects one of N sampled
 * spec configs by argv[1] (the config index), builds the
 * rocke_dgrad_weight_flip_spec_t identically to the Python emitter
 * conv_dgrad_weight_flip_emit.py, builds the kernel via
 * rocke_build_conv_dgrad_weight_flip_new and lowers via
 * rocke_lower_kernel_to_llvm (per-config arch, flavor AUTO), printing the .ll
 * to stdout so the two outputs can be byte-compared.
 *
 * Config index table (must stay in sync with the Python emitter):
 *   0  block 64 (the cached binary), gfx1201
 *   1  block 32, gfx1200
 *   2  block 128, gfx12-generic
 *   3  block 256, gfx1201
 *   4  block 64, gfx950
 *   5  block 64, gfx1250
 *   6  block 64, name override, gfx1201
 *   7  block 48 (rejected by both engines)
 *   8  block 512 (rejected by both engines)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_conv_dgrad_weight_flip.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill the spec for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_cfg(int idx, rocke_dgrad_weight_flip_spec_t* spec, const char** arch)
{
    static const struct
    {
        int block_size;
        const char* name; /* NULL: the default */
        const char* arch;
    } kCfgs[] = {
        {64, NULL, "gfx1201"},
        {32, NULL, "gfx1200"},
        {128, NULL, "gfx12-generic"},
        {256, NULL, "gfx1201"},
        {64, NULL, "gfx950"},
        {64, NULL, "gfx1250"},
        {64, "conv_dgrad_wflip_parity", "gfx1201"},
        {48, NULL, "gfx1201"},
        {512, NULL, "gfx1201"},
    };
    if(idx < 0 || idx >= (int)(sizeof(kCfgs) / sizeof(kCfgs[0])))
        return -1;
    *spec = rocke_dgrad_weight_flip_spec_default();
    spec->block_size = kCfgs[idx].block_size;
    if(kCfgs[idx].name != NULL)
        spec->name = kCfgs[idx].name;
    *arch = kCfgs[idx].arch;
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

    rocke_dgrad_weight_flip_spec_t spec;
    const char* arch = "gfx950";
    if(make_cfg(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_conv_dgrad_weight_flip_new(&b, &spec, arch);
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
