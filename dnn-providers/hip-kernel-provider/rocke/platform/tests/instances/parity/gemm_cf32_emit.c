/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT */
/*
 * tests/parity/gemm_cf32_emit.c -- C-side emitter for the named universal GEMM
 * bodies of the emulated-f32 routes with their fused operand prologues. Builds
 * the specs of gemm_cf32_emit.py (same order, same values) through the C API
 * (rocke_gemm_cf32_body, rocke_gemm_cf32_adjust_k, rocke_gemm_prologue_t) so
 * run_diff.py can byte-compare the two engines (a case may set its target,
 * g_arch; gfx950 otherwise). The cases of make_spec() come from `python
 * gemm_cf32_emit.py --c-cases`, which run_diff.py writes to
 * gemm_cf32_emit_cases.inc when it builds this emitter.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_gemm_cf32.h"
#include "rocke/instance_gemm_prologue.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

#define ARCH "gfx950"

/* The target of the config being built (gfx950 unless the case sets it). */
static const char* g_arch = ARCH;

/* One config's base: cf32_body(body), the data types, batched and the
 * 64-bit-address adjustment (_adjust_k at the tile extents). */
static void base(rocke_gemm_universal_spec_t* spec,
                 const char* name,
                 const char* body,
                 const char* dtype,
                 bool batched,
                 bool wide)
{
    *spec = rocke_gemm_universal_spec_default();
    spec->name = name;
    if(!rocke_gemm_cf32_body(body, g_arch, spec))
    {
        fprintf(stderr, "unknown body %s\n", body);
        exit(2);
    }
    spec->data.dtype_a = dtype;
    spec->data.dtype_b = dtype;
    spec->data.dtype_c = dtype;
    spec->batched = batched;
    if(wide)
        rocke_gemm_cf32_adjust_k(spec, spec->tile.tile_m, spec->tile.tile_n, true);
}

/* 1: config idx built into spec (+ prologue); 0: past the end. */
static int
    make_spec(int idx, rocke_gemm_universal_spec_t* spec, rocke_gemm_prologue_t* pro, bool* has_pro)
{
    *pro = rocke_gemm_prologue_default();
    *has_pro = false;
    g_arch = ARCH;
    switch(idx)
    {
#include "gemm_cf32_emit_cases.inc"
    default:
        return 0;
    }
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: gemm_cf32_emit <config_index>\n");
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";
    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    rocke_gemm_universal_spec_t spec;
    rocke_gemm_prologue_t pro;
    bool has_pro = false;
    if(!make_spec(idx, &spec, &pro, &has_pro))
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }
    char reason[512];
    if(!rocke_gemm_universal_is_valid_spec(&spec, g_arch, reason, sizeof reason))
    {
        fprintf(stderr, "invalid spec: %s\n", reason);
        return 1;
    }
    if(has_pro)
    {
        if(!rocke_gemm_prologue_check(&pro, reason, sizeof reason))
        {
            fprintf(stderr, "prologue: %s\n", reason);
            return 1;
        }
        spec._prologue = &pro;
    }
    rocke_ir_builder_t b;
    memset(&b, 0, sizeof b);
    rocke_kernel_def_t* kernel = rocke_build_universal_gemm_new(&b, &spec, g_arch);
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
            kernel, ROCKE_LLVM_FLAVOR_AUTO, g_arch, &llvm_text, err, sizeof err);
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
