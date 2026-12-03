/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * C port of library/kernels/common/attention_dropout_dump.py. Every builder
 * call is its own statement in the Python builder's evaluation order: the order
 * the ops are created in decides their SSA names.
 */

#include <stdio.h>
#include <string.h>

#include "rocke/instance_attention_dropout_dump.h"

#include "rocke/error_boundary.hpp" /* ckc::guard_builder */
#include "rocke/helper_rocke.helpers.attention_dropout.h"
#include "rocke/helper_rocke.helpers.rng.h"
#include "rocke/instance_attention_dropout_internal.h"
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

/* _ROUND_FORMS: (xor3, mad64) per arch, as its attention kernels draw them. */
static bool dump_round_forms(const char* arch, bool* xor3, bool* mad64)
{
    if(arch == NULL)
        return false;
    if(strcmp(arch, "gfx942") == 0)
    {
        *xor3 = false;
        *mad64 = false;
        return true;
    }
    if(strcmp(arch, "gfx950") == 0)
    {
        *xor3 = true;
        *mad64 = true;
        return true;
    }
    return false;
}

bool rocke_attention_dropout_dump_is_valid_arch(const char* arch, char* reason, size_t reason_cap)
{
    bool xor3;
    bool mad64;
    if(dump_round_forms(arch, &xor3, &mad64))
        return true;
    if(reason && reason_cap > 0)
        snprintf(reason,
                 reason_cap,
                 "attention dropout dump: arch must be one of gfx942, gfx950, got '%s'",
                 arch ? arch : "None");
    return false;
}

rocke_kernel_def_t* rocke_build_attention_dropout_dump(
    rocke_ir_builder_t* b, const rocke_attention_dropout_dump_spec_t* spec, const char* arch)
{
    char reason[256];
    bool xor3 = false;
    bool mad64 = false;
    if(b == NULL)
        return NULL;
    if(spec == NULL)
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "build_attention_dropout_dump: null spec");
        return NULL;
    }
    if(!rocke_attention_dropout_dump_is_valid_arch(arch, reason, sizeof(reason)))
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, reason);
        return NULL;
    }
    const int block_threads = spec->block_threads;
    /* A power of two: the step count is a shift by its log2. */
    if(block_threads < 64 || block_threads > 1024 || (block_threads & (block_threads - 1)) != 0)
    {
        snprintf(reason,
                 sizeof(reason),
                 "attention dropout dump: block_threads must be a power of two in [64, 1024], "
                 "got %d",
                 block_threads);
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, reason);
        return NULL;
    }
    int block_log2 = 0;
    while((1 << block_log2) < block_threads)
        ++block_log2;
    dump_round_forms(arch, &xor3, &mad64);
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", block_threads);

    rocke_param_opts_t wo;
    memset(&wo, 0, sizeof(wo));
    wo.noalias = wo.noalias_set = true;
    wo.writeonly = wo.writeonly_set = true;
    wo.align = 4;
    wo.align_set = true;
    rocke_value_t* dump
        = rocke_b_param(b, "rng_dump", rocke_ptr_type(b, rocke_f32(), "global"), &wo);
    rocke_dropout_state_t st;
    rocke_declare_dropout_params(b, xor3, mad64, &st);
    rocke_value_t* seqlen_kv = rocke_b_param(b, "seqlen_kv", rocke_i32(), NULL);

    rocke_value_t* bid = rocke_b_block_id_x(b);
    rocke_value_t* row = rocke_b_zext(b, bid, rocke_i64());
    rocke_value_t* row_ctr[2];
    rocke_b_dropout_row_counter(
        b, st.offset_lo, st.offset_hi, row, seqlen_kv, &row_ctr[0], &row_ctr[1]);
    /* The row's byte offset outgrows i32 on large planes; keys stay i32. */
    rocke_value_t* sk64 = rocke_b_zext(b, seqlen_kv, rocke_i64());
    rocke_value_t* four64 = rocke_b_const_i64(b, 4);
    rocke_value_t* row_bytes = rocke_b_mul(b, sk64, four64);
    rocke_value_t* row_off = rocke_b_mul(b, row, row_bytes);
    rocke_value_t* row_dump = rocke_b_global_ptr_add(b, dump, row_off);
    rocke_value_t* t = rocke_b_const_i32(b, ROCKE_DROPOUT_KEYS_PER_CALL - 1);
    t = rocke_b_add(b, seqlen_kv, t);
    rocke_value_t* two = rocke_b_const_i32(b, 2);
    rocke_value_t* calls = rocke_b_lshr(b, t, two);
    t = rocke_b_const_i32(b, block_threads - 1);
    t = rocke_b_add(b, calls, t);
    rocke_value_t* sh = rocke_b_const_i32(b, block_log2);
    rocke_value_t* steps = rocke_b_lshr(b, t, sh);
    rocke_value_t* one = rocke_b_const_f32(b, 1.0);
    rocke_value_t* zero = rocke_b_const_f32(b, 0.0);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* lo = rocke_b_const_i32(b, 0);
    rocke_value_t* inc = rocke_b_const_i32(b, 1);
    rocke_for_t loop = rocke_b_scf_for(b, lo, steps, inc, "step");
    if(!rocke_ir_builder_ok(b))
        return NULL;
    rocke_b_region_enter(b, loop.body);
    {
        rocke_value_t* block = rocke_b_const_i32(b, block_threads);
        rocke_value_t* call = rocke_b_mul(b, loop.iv, block);
        call = rocke_b_add(b, call, tid);
        rocke_value_t* live = rocke_b_cmp_lt(b, call, calls);
        rocke_if_t in_row = rocke_b_scf_if(b, live);
        if(!rocke_ir_builder_ok(b))
            return NULL;
        rocke_b_region_enter(b, in_row.then_region);
        {
            rocke_value_t* c_lo;
            rocke_value_t* c_hi;
            rocke_b_philox_counter_add(b, row_ctr[0], row_ctr[1], call, &c_lo, &c_hi);
            rocke_value_t* words[4];
            rocke_b_dropout_words(b, st.seed_lo, st.seed_hi, c_lo, c_hi, xor3, mad64, words);
            rocke_value_t* kpc = rocke_b_const_i32(b, ROCKE_DROPOUT_KEYS_PER_CALL);
            rocke_value_t* key0 = rocke_b_mul(b, call, kpc);
            for(int w = 0; w < 4; ++w)
            {
                rocke_value_t* cw = rocke_b_const_i32(b, w);
                rocke_value_t* key = rocke_b_add(b, key0, cw);
                rocke_value_t* keep = rocke_b_dropout_keep(b, words[w], st.threshold);
                rocke_value_t* value = rocke_b_select(b, keep, one, zero);
                /* The last call of a row reaches past Skv when Skv % 4 != 0. */
                rocke_value_t* in_kv = rocke_b_cmp_lt(b, key, seqlen_kv);
                rocke_if_t store = rocke_b_scf_if(b, in_kv);
                if(!rocke_ir_builder_ok(b))
                    return NULL;
                rocke_b_region_enter(b, store.then_region);
                rocke_b_global_store(b, row_dump, key, value, 4);
                rocke_b_region_leave(b);
            }
        }
        rocke_b_region_leave(b);
    }
    rocke_b_region_leave(b);
    return rocke_ir_builder_ok(b) ? b->kernel : NULL;
}

rocke_kernel_def_t* rocke_build_attention_dropout_dump_new(
    rocke_ir_builder_t* b, const rocke_attention_dropout_dump_spec_t* spec, const char* arch)
{
    if(b != NULL)
        memset(b, 0, sizeof(*b));
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char reason[256];
        if(b == NULL)
            return NULL;
        /* Python: the builder refuses an unknown arch before IRBuilder(kernel_name()). */
        if(!rocke_attention_dropout_dump_is_valid_arch(arch, reason, sizeof(reason)))
        {
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, reason);
            return NULL;
        }
        if(rocke_ir_builder_init(b, ROCKE_ATTENTION_DROPOUT_DUMP_NAME) != ROCKE_OK)
            return NULL;
        return rocke_build_attention_dropout_dump(b, spec, arch);
    });
}
