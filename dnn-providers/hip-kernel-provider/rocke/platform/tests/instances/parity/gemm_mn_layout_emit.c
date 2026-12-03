/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT */
/*
 * tests/parity/gemm_mn_layout_emit.c -- C-side emitter for the universal GEMM
 * bodies with MN-contiguous operands. Builds the rows of gemm_mn_layout_emit.py
 * (same order) from their selector config strings
 * (rocke::parse_universal_config) through rocke_build_universal_gemm_new.
 * The rows come from `python gemm_mn_layout_emit.py --c-cases`; run_diff.py writes
 * them to gemm_mn_layout_emit_cases.inc when it builds this emitter.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "rocke/instance_gemm_config.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

namespace
{
struct Row
{
    const char* name;
    const char* cfg;
    const char* layout;
    const char* dtype;
};

const Row ROWS[] = {
#include "gemm_mn_layout_emit_cases.inc"
};

rocke_kernel_def_t* build(rocke_ir_builder_t* b, int idx, int* known)
{
    if(idx < 0 || idx >= (int)(sizeof ROWS / sizeof ROWS[0]))
        return NULL;
    *known = 1;
    const Row& r = ROWS[idx];
    rocke_gemm_universal_spec_t spec = rocke_gemm_universal_spec_default();
    std::string why;
    if(!rocke::parse_universal_config(r.cfg, &spec.tile, &spec.trait, &why))
    {
        fprintf(stderr, "config: %s\n", why.c_str());
        exit(1);
    }
    spec.name = r.name;
    spec.data.dtype_a = r.dtype;
    spec.data.dtype_b = r.dtype;
    spec.data.dtype_c = r.dtype;
    spec.data.layout = r.layout;
    rocke_gemm_universal_spec_finalize(&spec);
    char reason[512];
    if(!rocke_gemm_universal_is_valid_spec(&spec, "gfx950", reason, sizeof reason))
    {
        fprintf(stderr, "invalid spec: %s\n", reason);
        exit(1);
    }
    return rocke_build_universal_gemm_new(b, &spec, "gfx950");
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: gemm_mn_layout_emit <config_index> [ll|ir|verify]\n");
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";
    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    const char* arch = "gfx950";
    rocke_ir_builder_t b;
    memset(&b, 0, sizeof b);
    int known = 0;
    rocke_kernel_def_t* kernel = build(&b, idx, &known);
    if(!known)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }
    if(kernel == NULL)
    {
        fprintf(stderr, "builder error: %s\n", rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return 1;
    }
    int rc = 0;
    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        char err[ROCKE_ERR_MSG_CAP];
        err[0] = 0;
        rocke_status_t st = rocke_lower_kernel_to_llvm_ex(
            kernel, ROCKE_LLVM_FLAVOR_AUTO, arch, &llvm_text, err, sizeof err);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d err=%s\n", (int)st, err);
            rc = 1;
        }
        else
        {
            fputs(llvm_text, stdout);
            free(llvm_text);
        }
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* text = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &text);
        if(st != ROCKE_OK || !text)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rc = 1;
        }
        else
        {
            fputs(text, stdout);
            free(text);
        }
    }
    else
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
    rocke_ir_builder_free(&b);
    return rc;
}
