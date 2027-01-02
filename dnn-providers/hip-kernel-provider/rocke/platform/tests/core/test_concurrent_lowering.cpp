// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * test_concurrent_lowering.cpp -- the C++ engine's LLVM and HIP lowerings run
 * concurrently, one per thread and each on its own builder, and each lowering
 * produces the text a single-threaded lowering of the same kernel produces.
 *
 * k_thread_count threads start together and each lowers a kernel of its own
 * k_lowerings_per_thread times, first through the HIP entry and then through
 * the LLVM entry. Each kernel goes through shared-memory buffers, whose storage
 * names the HIP lowerer records and looks up, and for HIP holds integer vector
 * constants with a fill per thread, whose literals the HIP lowerer formats.
 * Every lowering must succeed with its kernel's single-threaded text.
 *
 * Which shared state a failure here would catch:
 *   - an LLVM dispatch table rebuilt on each call, and storage names kept in
 *     a process-wide table: every lowering would race, so any run fails;
 *   - a literal formatted in a process-wide buffer: the race window is a few
 *     statements per op, so a run fails only if two threads overlap there
 *     (best-effort, though it was seen on every run on a many-core host);
 *   - a HIP dispatch table built lazily without synchronisation: only runs
 *     whose first lowerings overlap (best-effort).
 * A ThreadSanitizer build of this test reports any of them on any run.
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

static const int k_smem_buffer_count = 4;
static const int k_constant_vec_count = 8;
static const int k_constant_vec_lanes = 8;

/* An integer constant_vec filled with `fill`, so its lowered literal tells
 * kernels of different fills apart. */
static void build_int_constant_vec(rocke_ir_builder_t* builder, int64_t fill)
{
    rocke_attr_map_t attrs;
    rocke_attr_map_init(&attrs);
    rocke_attr_set_int(builder, &attrs, "fill", fill);
    rocke_attr_set_str(builder, &attrs, "elem", "i32");
    rocke_attr_set_int(builder, &attrs, "vec", k_constant_vec_lanes);
    const rocke_type_t* vector_type = rocke_vector_type(builder, rocke_i32(), k_constant_vec_lanes);
    rocke_b_op(builder,
               ROCKE_OP_ARITH_CONSTANT_VEC,
               NULL,
               0,
               &vector_type,
               1,
               &attrs,
               NULL,
               0,
               "fill_vec",
               NULL);
}

/* A kernel that loads, doubles and stores a value through several shared-memory
 * buffers (the lowerer records and looks up each buffer's storage name) and
 * holds integer vector constants filled with `fill` (the HIP lowerer formats
 * each literal per op). Kernels of different fills lower to different text. */
static bool build_copy_kernel(rocke_ir_builder_t* builder, int64_t fill)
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
    for(int buffer = 0; buffer < k_smem_buffer_count; ++buffer)
    {
        const int shape[1] = {256};
        rocke_value_t* smem = rocke_b_smem_alloc(builder, rocke_f32(), shape, 1, "staging");
        rocke_b_smem_store_vN(builder, smem, &tid, 1, value, 1);
        rocke_value_t* loaded = rocke_b_smem_load_vN(builder, smem, &tid, 1, rocke_f32(), 1);
        value = rocke_b_vec_extract(builder, loaded, 0);
    }
    for(int constant = 0; constant < k_constant_vec_count; ++constant)
    {
        build_int_constant_vec(builder, fill);
    }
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

/* One lowering entry under test. The LLVM lowerer, like its Python twin, lowers
 * only a zero vector constant, so only HIP kernels get a fill per thread. */
typedef struct lowering_entry
{
    const char* name;
    lower_fn lower;
    bool lowers_nonzero_vector_fills;
} lowering_entry_t;

/* The vector-constant fill of thread `thread_index`'s kernel for `entry`. */
static int64_t fill_for_thread(const lowering_entry_t& entry, int thread_index)
{
    return entry.lowers_nonzero_vector_fills ? thread_index + 1 : 0;
}

/* What one thread saw: its first text, its first failure, and how many of its
 * lowerings failed or differed from its first text. */
typedef struct thread_result
{
    std::string first_text;
    std::string first_error;
    int bad_lowerings;
} thread_result_t;

/* The single-threaded text of the kernel with `fill` through `lower`. */
static bool reference_text(lower_fn lower, int64_t fill, std::string* text, std::string* error)
{
    rocke_ir_builder_t builder;
    const bool lowered = build_copy_kernel(&builder, fill) && lower(&builder, text, error);
    rocke_ir_builder_free(&builder);
    return lowered;
}

/* Lowers from k_thread_count threads that start together, each through its
 * own kernel (fill_for_thread); every lowering must succeed with the
 * single-threaded text of the same kernel. The references are taken after the
 * threads finish, so theirs are the process's first lowerings through the
 * entry. */
static bool lowers_identically_from_many_threads(const lowering_entry_t& entry)
{
    /* Each thread lowers a kernel of its own, built before the threads start. */
    std::vector<rocke_ir_builder_t> builders(k_thread_count);
    for(int thread_index = 0; thread_index < k_thread_count; ++thread_index)
    {
        if(!build_copy_kernel(&builders[thread_index], fill_for_thread(entry, thread_index)))
        {
            fprintf(stderr, "%s: building the test kernel failed\n", entry.name);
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
            if(!entry.lower(&builders[thread_index], &text, &error))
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

    int bad_lowerings = 0;
    const char* first_error = NULL;
    for(int thread_index = 0; thread_index < k_thread_count; ++thread_index)
    {
        std::string expected;
        std::string reference_error;
        if(!reference_text(
               entry.lower, fill_for_thread(entry, thread_index), &expected, &reference_error))
        {
            fprintf(stderr,
                    "%s: the single-threaded lowering failed: %s\n",
                    entry.name,
                    reference_error.c_str());
            return false;
        }
        const thread_result_t& result = results[thread_index];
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
                entry.name,
                bad_lowerings,
                k_thread_count * k_lowerings_per_thread,
                first_error ? first_error : "(none; a text differed)");
        return false;
    }
    return true;
}

int main(void)
{
    const lowering_entry_t hip = {"HIP", lower_to_hip, true};
    const lowering_entry_t llvm = {"LLVM", lower_to_llvm, false};
    const bool hip_ok = lowers_identically_from_many_threads(hip);
    const bool llvm_ok = lowers_identically_from_many_threads(llvm);
    if(!hip_ok || !llvm_ok)
    {
        return 1;
    }
    printf("concurrent LLVM and HIP lowerings OK\n");
    return 0;
}
