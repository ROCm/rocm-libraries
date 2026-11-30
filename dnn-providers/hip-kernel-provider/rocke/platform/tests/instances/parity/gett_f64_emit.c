/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT */
/*
 * tests/parity/gett_f64_emit.c -- C-side emitter for the f64 / complex-f64 GETT
 * family (and its f32 / complex-f32 form). Builds the specs of gett_f64_emit.py (same order, same values)
 * through the C API so run_diff.py can byte-compare the two engines. The
 * cases of make_spec() come from `python gett_f64_emit.py --c-cases`, which
 * run_diff.py writes to gett_f64_emit_cases.inc when it builds this emitter.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_gett_f64.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

static rocke_gett_digits_t dig1(long long e, long long s)
{
    rocke_gett_digits_t d;
    memset(&d, 0, sizeof d);
    d.n = 1;
    d.extent[0] = e;
    d.stride[0] = s;
    rocke_gett_digits_norm(&d);
    return d;
}

static rocke_gett_digits_t dig2(long long e0, long long s0, long long e1, long long s1)
{
    rocke_gett_digits_t d;
    memset(&d, 0, sizeof d);
    d.n = 2;
    d.extent[0] = e0;
    d.stride[0] = s0;
    d.extent[1] = e1;
    d.stride[1] = s1;
    rocke_gett_digits_norm(&d);
    return d;
}

static const char* make_spec(int idx, rocke_gett_f64_spec_t* s, int* reduce)
{
    rocke_gett_f64_problem_t p;
    switch(idx)
    {
#include "gett_f64_emit_cases.inc"
    default:
        return NULL;
    }
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: gett_f64_emit <config_index>\n");
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";
    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    rocke_gett_f64_spec_t spec;
    int reduce = 0;
    const char* arch = make_spec(idx, &spec, &reduce);
    if(arch == NULL)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = reduce ? rocke_build_gett_f64_reduce(&b, &spec, arch)
                                        : rocke_build_gett_f64(&b, &spec, arch);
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
