// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/* Native C counterpart of buffer_store_vN_emit.py (config table must match). */
#include "parity_stdio.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
#include <exception>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* ARCHES[] = {"gfx950", "gfx1151", "gfx1201"};
static const int NUM_ARCHES = sizeof(ARCHES) / sizeof(ARCHES[0]);

typedef struct
{
    const char* dtype;
    int n;
} case_t;

static const case_t CASES[] = {
    {"i8", 1},
    {"i8", 2},
    {"i8", 4},
    {"i8", 8},
    {"i8", 16},
    {"fp8e4m3", 4},
    {"bf8e5m2", 16},
    {"i16", 1},
    {"f16", 1},
    {"f16", 2},
    {"bf16", 8},
    {"f32", 1},
    {"f32", 4},
    {"i32", 2},
    {"f64", 1},
    {"f64", 2},
    /* rejected */
    {"f16", 3},
    {"f32", 3},
    {"f64", 3},
    {"f32", 8},
};
static const int NUM_CASES = sizeof(CASES) / sizeof(CASES[0]);

/* buffer_store_vN_f32 dword counts, after CASES (Python F32_CASES). */
static const int F32_CASES[] = {1, 2, 4};
static const int NUM_F32_CASES = sizeof(F32_CASES) / sizeof(F32_CASES[0]);

static const rocke_type_t* type_by_name(const char* name)
{
    static const struct
    {
        const char* name;
        const rocke_type_t* (*type)(void);
    } types[] = {
        {"i8", rocke_i8},
        {"fp8e4m3", rocke_fp8e4m3},
        {"bf8e5m2", rocke_bf8e5m2},
        {"i16", rocke_i16},
        {"f16", rocke_f16},
        {"bf16", rocke_bf16},
        {"f32", rocke_f32},
        {"i32", rocke_i32},
        {"f64", rocke_f64},
    };
    for(size_t i = 0; i < sizeof(types) / sizeof(types[0]); ++i)
    {
        if(strcmp(name, types[i].name) == 0)
            return types[i].type();
    }
    return NULL;
}

static void build_buffer_store_vN(rocke_ir_builder_t* b, const case_t* c)
{
    const rocke_type_t* dtype = type_by_name(c->dtype);
    rocke_value_t* x = rocke_b_param(b, "X", rocke_ptr_type(b, dtype, "global"), NULL);
    rocke_value_t* y = rocke_b_param(b, "Y", rocke_ptr_type(b, dtype, "global"), NULL);
    rocke_value_t* n_bytes = rocke_b_param(b, "N_bytes", rocke_i32(), NULL);
    rocke_value_t* rsrc = rocke_b_buffer_rsrc(b, y, n_bytes);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* elem = rocke_b_global_load(b, x, tid, dtype, 1);
    rocke_value_t* value = rocke_b_vector_splat(b, elem, c->n);
    rocke_value_t* voffset = rocke_b_mul(b, tid, rocke_b_const_i32(b, 16));
    rocke_value_t* soffset = rocke_b_const_i32(b, 0);
    rocke_b_buffer_store_vN(b, rsrc, voffset, soffset, value);
    if(!rocke_ir_builder_ok(b))
        return; /* rejected width: the builder error is reported by main */
    rocke_b_ret(b);
}

static void build_buffer_store_vN_f32(rocke_ir_builder_t* b, int n)
{
    const rocke_type_t* f32 = rocke_f32();
    rocke_value_t* x = rocke_b_param(b, "X", rocke_ptr_type(b, f32, "global"), NULL);
    rocke_value_t* y = rocke_b_param(b, "Y", rocke_ptr_type(b, f32, "global"), NULL);
    rocke_value_t* n_bytes = rocke_b_param(b, "N_bytes", rocke_i32(), NULL);
    rocke_value_t* rsrc = rocke_b_buffer_rsrc(b, y, n_bytes);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* elem = rocke_b_global_load(b, x, tid, f32, 1);
    rocke_value_t* value = rocke_b_vector_splat(b, elem, n);
    rocke_value_t* voffset = rocke_b_mul(b, tid, rocke_b_const_i32(b, 16));
    rocke_value_t* soffset = rocke_b_const_i32(b, 0);
    rocke_b_buffer_store_vN_f32(b, rsrc, voffset, soffset, value, n);
    rocke_b_ret(b);
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    int num_configs = (NUM_CASES + NUM_F32_CASES) * NUM_ARCHES;
    if(argc < 2)
    {
        fprintf(
            stderr, "usage: %s <config_index 0..%d> [ll|ir|verify]\n", argv[0], num_configs - 1);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    if(idx < 0 || idx >= num_configs)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }
    int case_idx = idx / NUM_ARCHES;
    const char* arch = ARCHES[idx % NUM_ARCHES];

    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, "buffer_store_vN") != ROCKE_OK)
    {
        fprintf(stderr, "builder init failed\n");
        return 1;
    }
    /* Python: b.kernel.attrs["max_workgroup_size"] = 64 */
    rocke_attr_set_int(&b, &b.kernel->attrs, "max_workgroup_size", 64);
    try
    {
        if(case_idx < NUM_CASES)
            build_buffer_store_vN(&b, &CASES[case_idx]);
        else
            build_buffer_store_vN_f32(&b, F32_CASES[case_idx - NUM_CASES]);
    }
    catch(const std::exception& e)
    {
        /* The builder may report a rejected width/dtype by throwing. */
        fprintf(stderr, "builder error: %s\n", e.what());
        rocke_ir_builder_free(&b);
        return 1;
    }

    if(!rocke_ir_builder_ok(&b))
    {
        fprintf(stderr, "builder error: %s\n", rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return 1;
    }

    rocke_kernel_def_t* kernel = rocke_ir_builder_kernel(&b);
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
