// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * test_concurrent_lowering.cpp -- concurrent lowerings, one per thread, never
 * find an op's handler missing from the C++ engine's op dispatch tables: each
 * table is built once per process, not rebuilt (and briefly emptied) by each
 * call.
 *
 * k_thread_count threads start together and each lowers its own copy of one
 * kernel k_lowerings_per_thread times, first through the HIP entry and then
 * through the LLVM entry. Every lowering must succeed with the text a
 * single-threaded lowering produces. The LLVM table was rebuilt on every call,
 * so its race shows on any run; the HIP table was built on first use, so its
 * race shows only when the threads' first lowerings overlap, which they may
 * not on every run. The HIP lowering's other process-wide state is outside
 * what this test checks.
 */

#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <vector>

#include "rocke/ir.h"
#include "rocke/lower_hip.h"
#include "rocke/lower_llvm.h"
#include "rocke/strbuf.h"
#include "run_together.h"

static const int k_thread_count = 16;
static const int k_lowerings_per_thread = 125;
static const char* const k_arch = "gfx942";

/* A kernel with parameters, a thread id, a load, arithmetic and a store. */
static bool build_copy_kernel(rocke_ir_builder_t* builder)
{
    if(rocke_ir_builder_init(builder, "concurrent_lowering_copy") != ROCKE_OK)
    {
        return false;
    }
    const rocke_type_t* f32_global = rocke_ptr_type(builder, rocke_f32(), "global");
    rocke_value_t* src = rocke_b_param(builder, "src", f32_global, NULL);
    rocke_value_t* dst = rocke_b_param(builder, "dst", f32_global, NULL);
    rocke_value_t* tid = rocke_b_thread_id_x(builder);
    rocke_value_t* value = rocke_b_global_load(builder, src, tid, rocke_f32(), 4);
    rocke_value_t* doubled = rocke_b_fmul(builder, value, rocke_b_const_f32(builder, 2.0));
    rocke_b_global_store(builder, dst, tid, doubled, 4);
    rocke_b_ret(builder);
    return rocke_ir_builder_ok(builder);
}

/* One LLVM lowering of the builder's kernel into `text`; on failure, false
 * with the engine's reason in `error`. */
static bool lower_to_llvm(rocke_ir_builder_t* builder, std::string* text, std::string* error)
{
    char* llvm_text = NULL;
    char reason[ROCKE_ERR_MSG_CAP] = {0};
    const rocke_status_t status = rocke_lower_kernel_to_llvm_ex(rocke_ir_builder_kernel(builder),
                                                                ROCKE_LLVM_FLAVOR_LLVM20,
                                                                k_arch,
                                                                &llvm_text,
                                                                reason,
                                                                sizeof(reason));
    const bool lowered = status == ROCKE_OK && llvm_text != NULL;
    if(lowered)
    {
        text->assign(llvm_text);
    }
    else
    {
        error->assign(reason);
    }
    free(llvm_text);
    return lowered;
}

/* One HIP lowering of the builder's kernel into `text`; on failure, false
 * with the reason in `error`. */
static bool lower_to_hip(rocke_ir_builder_t* builder, std::string* text, std::string* error)
{
    rocke_strbuf_t hip_text;
    if(rocke_strbuf_init(&hip_text, 0) != 0)
    {
        error->assign("could not allocate the output buffer");
        return false;
    }
    rocke_lower_hip_opts_t opts = {};
    opts.arch = k_arch;
    const rocke_status_t status
        = rocke_lower_kernel_to_hip(builder, rocke_ir_builder_kernel(builder), &opts, &hip_text);
    const bool lowered = status == ROCKE_OK;
    if(lowered)
    {
        text->assign(hip_text.data);
    }
    else
    {
        error->assign(rocke_ir_builder_error(builder));
    }
    rocke_strbuf_free(&hip_text);
    return lowered;
}

typedef bool (*lower_fn)(rocke_ir_builder_t* builder, std::string* text, std::string* error);

/* What one thread saw: its first text, its first failure, and how many of its
 * lowerings failed or differed from its first text. */
typedef struct thread_result
{
    std::string first_text;
    std::string first_error;
    int bad_lowerings;
} thread_result_t;

/* Lowers from k_thread_count threads that start together; every lowering must
 * succeed with the single-threaded text. The reference is taken after the
 * threads finish, so theirs are the process's first lowerings through
 * `lower`. */
static bool lowers_identically_from_many_threads(const char* entry_name, lower_fn lower)
{
    /* Each thread lowers a kernel of its own, built before the threads start. */
    std::vector<rocke_ir_builder_t> builders(k_thread_count);
    for(rocke_ir_builder_t& builder : builders)
    {
        if(!build_copy_kernel(&builder))
        {
            fprintf(stderr, "%s: building the test kernel failed\n", entry_name);
            return false;
        }
    }

    std::vector<thread_result_t> results(k_thread_count);
    rocke_test_run_together(k_thread_count, [&](int thread_index) {
        thread_result_t& result = results[thread_index];
        result.bad_lowerings = 0;
        for(int lowering = 0; lowering < k_lowerings_per_thread; ++lowering)
        {
            std::string text;
            std::string error;
            if(!lower(&builders[thread_index], &text, &error))
            {
                ++result.bad_lowerings;
                if(result.first_error.empty())
                {
                    result.first_error = error;
                }
            }
            else if(result.first_text.empty())
            {
                result.first_text = text;
            }
            else if(text != result.first_text)
            {
                ++result.bad_lowerings;
            }
        }
    });
    for(rocke_ir_builder_t& builder : builders)
    {
        rocke_ir_builder_free(&builder);
    }

    rocke_ir_builder_t reference_builder;
    std::string expected;
    std::string reference_error;
    const bool reference_lowered = build_copy_kernel(&reference_builder)
                                   && lower(&reference_builder, &expected, &reference_error);
    rocke_ir_builder_free(&reference_builder);
    if(!reference_lowered)
    {
        fprintf(stderr,
                "%s: the single-threaded lowering failed: %s\n",
                entry_name,
                reference_error.c_str());
        return false;
    }

    int bad_lowerings = 0;
    const char* first_error = NULL;
    for(const thread_result_t& result : results)
    {
        bad_lowerings += result.bad_lowerings + (result.first_text != expected ? 1 : 0);
        if(first_error == NULL && !result.first_error.empty())
        {
            first_error = result.first_error.c_str();
        }
    }
    if(bad_lowerings != 0)
    {
        fprintf(stderr,
                "%s: %d of %d concurrent lowerings failed or differed from the "
                "single-threaded text; first failure: %s\n",
                entry_name,
                bad_lowerings,
                k_thread_count * k_lowerings_per_thread,
                first_error ? first_error : "(none; a text differed)");
        return false;
    }
    return true;
}

int main(void)
{
    const bool hip_ok = lowers_identically_from_many_threads("HIP", lower_to_hip);
    const bool llvm_ok = lowers_identically_from_many_threads("LLVM", lower_to_llvm);
    if(!hip_ok || !llvm_ok)
    {
        return 1;
    }
    printf("concurrent LLVM and HIP lowerings OK\n");
    return 0;
}
