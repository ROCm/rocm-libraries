/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/gfx1250_lowering_emit.c -- C-side emitter for the gfx1250
 * lowering surface. Builds each kernel identically to gfx1250_lowering_emit.py
 * so run_diff.py can byte-compare the two engines' .ll; see that file for the
 * config-by-config rationale and for why the gfx950 twins are included.
 *
 * arch is per-config (see CONFIGS), flavor = AUTO (matches the Python side).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/arch_target.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
#include "rocke/wmma_scale_internal.h"

/* Every builder call below is its own statement, and the statement order
 * matches the Python emitter exactly. Nesting a builder call inside an argument
 * list would leave the order to the C compiler (argument evaluation order is
 * unspecified), and since each call consumes a value id, a different order
 * emits the same IR under different SSA names -- a byte mismatch with no real
 * defect behind it. */

static rocke_value_t*
    frag_param(rocke_ir_builder_t* b, const char* name, const rocke_type_t* elem, bool readonly)
{
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    if(readonly)
    {
        o.readonly = true;
        o.readonly_set = true;
    }
    o.align = 16;
    o.align_set = true;
    return rocke_b_param(b, name, rocke_ptr_type(b, elem, "global"), &o);
}

/* Mirrors the Python _frag_operands helper: A and B as <n x elem>, C as
 * <8 x float>, all loaded so the operands stay opaque to the lowerer. */
typedef struct frag_ops
{
    rocke_value_t* tid;
    rocke_value_t* c_ptr;
    rocke_value_t* a;
    rocke_value_t* b;
    rocke_value_t* c;
} frag_ops_t;

static frag_ops_t frag_operands(rocke_ir_builder_t* b, const rocke_type_t* elem, int n)
{
    frag_ops_t f;
    rocke_value_t* a_ptr = frag_param(b, "A", elem, true);
    rocke_value_t* b_ptr = frag_param(b, "B", elem, true);
    f.c_ptr = frag_param(b, "C", rocke_f32(), false);
    f.tid = rocke_b_thread_id_x(b);
    f.a = rocke_b_global_load_vN(b, a_ptr, f.tid, elem, n, /*align=*/0);
    f.b = rocke_b_global_load_vN(b, b_ptr, f.tid, elem, n, /*align=*/0);
    f.c = rocke_b_global_load_vN(b, f.c_ptr, f.tid, rocke_f32(), 8, /*align=*/0);
    return f;
}

/* K=32 f16/bf16 WMMA: the gfx1250 8-operand signature. bf16 is the interesting
 * half -- gfx11/gfx12 bitcast the operands to <16 x i16> before the call, while
 * gfx1250 takes <16 x bfloat> directly. */
static void wmma_k32(rocke_ir_builder_t* b, const rocke_type_t* elem, const char* op_id)
{
    frag_ops_t f = frag_operands(b, elem, 16);
    rocke_value_t* d = rocke_b_mma(b, op_id, f.a, f.b, f.c, NULL, 0);
    rocke_b_global_store(b, f.c_ptr, f.tid, d, /*align=*/1);
    rocke_b_ret(b);
}

static void build_wmma_k32_f16(rocke_ir_builder_t* b)
{
    wmma_k32(b, rocke_f16(), "wmma_gfx1250_f32_16x16x32_f16");
}

static void build_wmma_k32_bf16(rocke_ir_builder_t* b)
{
    wmma_k32(b, rocke_bf16(), "wmma_gfx1250_f32_16x16x32_bf16");
}

/* K=64 fp8/bf8 WMMA: the gfx1250 6-operand signature. The fragments arrive as
 * <8 x i32> (32 packed bytes per lane), so the dtype pair lives only in the
 * op_id and the mangled intrinsic name. */
static void wmma_k64(rocke_ir_builder_t* b, const char* op_id)
{
    frag_ops_t f = frag_operands(b, rocke_i32(), 8);
    rocke_value_t* d = rocke_b_mma(b, op_id, f.a, f.b, f.c, NULL, 0);
    rocke_b_global_store(b, f.c_ptr, f.tid, d, /*align=*/1);
    rocke_b_ret(b);
}

static void build_wmma_k64_fp8_fp8(rocke_ir_builder_t* b)
{
    wmma_k64(b, "wmma_gfx1250_f32_16x16x64_fp8_fp8");
}

static void build_wmma_k64_fp8_bf8(rocke_ir_builder_t* b)
{
    wmma_k64(b, "wmma_gfx1250_f32_16x16x64_fp8_bf8");
}

static void build_wmma_k64_bf8_fp8(rocke_ir_builder_t* b)
{
    wmma_k64(b, "wmma_gfx1250_f32_16x16x64_bf8_fp8");
}

static void build_wmma_k64_bf8_bf8(rocke_ir_builder_t* b)
{
    wmma_k64(b, "wmma_gfx1250_f32_16x16x64_bf8_bf8");
}

/* K=128 SCALE/SCALE16 WMMA with independent matrix and scale formats.
 * Matrix fragments are <16 x i32>; packed scale operands are i32 for SCALE
 * and i64 for SCALE16. */
static void wmma_scaled(rocke_ir_builder_t* b,
                        bool scale16,
                        const char* dtype,
                        const char* dtype_b,
                        const char* scale_a,
                        const char* scale_b)
{
    const rocke_mma_scale_block_k_t block = scale16 ? ROCKE_MMA_SCALE_K16 : ROCKE_MMA_SCALE_K32;
    const rocke_mma_scale_filter_t query = {scale_a, scale_b, block};
    const rocke_arch_target_t* target = rocke_arch_target_from_gfx("gfx1250");
    const rocke_mma_op_t* atom = rocke_mma_catalog_op_for_shape(
        &target->mma, "wmma_scaled", dtype, dtype_b, "fp32", 16, 16, 128, &query);
    const char* op_id = atom->op_id;
    const rocke_type_t* scale_ty = scale16 ? rocke_i64() : rocke_i32();
    rocke_value_t* a_ptr = frag_param(b, "A", rocke_i32(), true);
    rocke_value_t* b_ptr = frag_param(b, "B", rocke_i32(), true);
    rocke_value_t* c_ptr = frag_param(b, "C", rocke_f32(), false);
    rocke_value_t* scale_ptr = frag_param(b, "scale", scale_ty, true);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* a_lo = rocke_b_global_load_vN(b, a_ptr, tid, rocke_i32(), 8, /*align=*/0);
    rocke_value_t* eight = rocke_b_const_i32(b, 8);
    rocke_value_t* hi_idx = rocke_b_add(b, tid, eight);
    rocke_value_t* a_hi = rocke_b_global_load_vN(b, a_ptr, hi_idx, rocke_i32(), 8, /*align=*/0);
    rocke_value_t* a = rocke_b_vec_concat(b, a_lo, a_hi);
    rocke_value_t* b_lo = rocke_b_global_load_vN(b, b_ptr, tid, rocke_i32(), 8, /*align=*/0);
    rocke_value_t* b_hi = rocke_b_global_load_vN(b, b_ptr, hi_idx, rocke_i32(), 8, /*align=*/0);
    rocke_value_t* bb = rocke_b_vec_concat(b, b_lo, b_hi);
    rocke_value_t* c = rocke_b_global_load_vN(b, c_ptr, tid, rocke_f32(), 8, /*align=*/0);
    rocke_value_t* scale = rocke_b_global_load(b, scale_ptr, tid, scale_ty, /*align=*/1);
    rocke_value_t* scales[] = {scale, scale};
    rocke_value_t* d = rocke_b_mma(b, op_id, a, bb, c, scales, 2);
    rocke_b_global_store(b, c_ptr, tid, d, /*align=*/1);
    rocke_b_ret(b);
}

static void build_wmma_scale(rocke_ir_builder_t* b)
{
    wmma_scaled(b, false, "fp8e4m3", "fp8e4m3", "e8m0", "e8m0");
}

static void build_wmma_scale_bf8(rocke_ir_builder_t* b)
{
    wmma_scaled(b, false, "bf8e5m2", "bf8e5m2", "e8m0", "e8m0");
}

static void build_wmma_scale16(rocke_ir_builder_t* b)
{
    wmma_scaled(b, true, "fp8e4m3", "fp8e4m3", "e8m0", "e8m0");
}

static void build_wmma_scale16_bf8(rocke_ir_builder_t* b)
{
    wmma_scaled(b, true, "bf8e5m2", "bf8e5m2", "e8m0", "e8m0");
}

static void build_wmma_scale_fp4(rocke_ir_builder_t* b)
{
    wmma_scaled(b, false, "fp4e2m1", "fp4e2m1", "e8m0", "e8m0");
}

static void build_wmma_scale16_fp4(rocke_ir_builder_t* b)
{
    wmma_scaled(b, true, "fp4e2m1", "fp4e2m1", "e8m0", "e8m0");
}

/* ds_load_tr16_b128. gfx1250 has per-element-type opcodes (.v8f16 / .v8bf16)
 * that land in the right type. gfx950 has no wide transpose read and raises.
 */
static void tr16_b128(rocke_ir_builder_t* b, const rocke_type_t* elem)
{
    rocke_param_opts_t o;
    const int shape[] = {64, 8};
    rocke_value_t* out;
    rocke_value_t* smem;
    rocke_value_t* tid;
    rocke_value_t* zero;
    rocke_value_t* v;
    rocke_value_t* idx[2];

    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.align = 16;
    o.align_set = true;
    out = rocke_b_param(b, "out", rocke_ptr_type(b, elem, "global"), &o);
    smem = rocke_b_smem_alloc(b, elem, shape, 2, "tile");
    tid = rocke_b_thread_id_x(b);
    zero = rocke_b_const_i32(b, 0);
    idx[0] = tid;
    idx[1] = zero;
    v = rocke_b_ds_read_tr16_b128(b, smem, idx, 2, elem);
    rocke_b_global_store(b, out, tid, v, /*align=*/1);
    rocke_b_ret(b);
}

static void build_tr16_f16(rocke_ir_builder_t* b)
{
    tr16_b128(b, rocke_f16());
}

static void build_tr16_bf16(rocke_ir_builder_t* b)
{
    tr16_b128(b, rocke_bf16());
}

/* The two LDS workgroup barriers. An s_barrier does not drain outstanding LDS
 * traffic, so each barrier is preceded by a wait: gfx9/10/11 spend one
 * monolithic s_waitcnt, gfx1250 emits split s_wait_loadcnt / s_wait_dscnt (and
 * for the LDS-only barrier, dscnt alone). */
static void build_barrier_drains(rocke_ir_builder_t* b)
{
    rocke_param_opts_t o;
    const int shape[] = {64, 8};
    rocke_value_t* out;
    rocke_value_t* smem;
    rocke_value_t* tid;
    rocke_value_t* zero;
    rocke_value_t* v;
    rocke_value_t* idx[2];

    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.align = 16;
    o.align_set = true;
    out = rocke_b_param(b, "out", rocke_ptr_type(b, rocke_f16(), "global"), &o);
    smem = rocke_b_smem_alloc(b, rocke_f16(), shape, 2, "tile");
    tid = rocke_b_thread_id_x(b);
    zero = rocke_b_const_i32(b, 0);
    rocke_b_sync(b);
    idx[0] = tid;
    idx[1] = zero;
    v = rocke_b_smem_load_vN_f16(b, smem, idx, 2, 8);
    rocke_b_sync_lds_only(b);
    rocke_b_global_store(b, out, tid, v, /*align=*/1);
    rocke_b_ret(b);
}

/* The two wait-counter facts: s_wait_asynccnt lowers to nothing without an
 * async-DMA counter and to the intrinsic on gfx1250; s_waitcnt is the mirror
 * image, since llvm.amdgcn.s.waitcnt is not selectable on gfx1250. */
static void build_wait_counters(rocke_ir_builder_t* b)
{
    rocke_b_s_wait_asynccnt(b, 0);
    rocke_b_s_waitcnt(b, /*vmcnt=*/0, /*lgkmcnt=*/0, /*expcnt=*/-1);
    rocke_b_s_wait_asynccnt(b, 3);
    rocke_b_s_waitcnt(b, /*vmcnt=*/-1, /*lgkmcnt=*/0, /*expcnt=*/-1);
    rocke_b_ret(b);
}

static void build_standalone_controls(rocke_ir_builder_t* b)
{
    const int shape[] = {1};
    rocke_value_t* barrier = rocke_b_smem_alloc(b, rocke_i64(), shape, 1, "named_barrier");
    rocke_value_t* barrier_ptr = rocke_b_smem_addr_of(b, barrier);
    rocke_value_t* members = rocke_b_const_i32(b, 2);
    rocke_b_s_wait_tensorcnt(b, 3);
    rocke_b_s_barrier_signal(b, 1);
    rocke_b_s_barrier_wait(b, 1);
    rocke_b_s_barrier_init(b, barrier_ptr, members);
    rocke_b_s_barrier_signal_var(b, barrier_ptr, members);
    rocke_b_s_barrier_join(b, barrier_ptr);
    rocke_b_s_wakeup_barrier(b, barrier_ptr);
    rocke_b_s_barrier_leave(b, 1);
    rocke_b_s_delay_alu(b, 0x1234);
    rocke_b_s_wait_alu(b, 0x2345);
    rocke_b_s_clause(b, 0x3456);
    rocke_b_s_wait_xcnt(b, 0x4567);
    rocke_b_ret(b);
}

static void build_async_store(rocke_ir_builder_t* b)
{
    const int shape[] = {4};
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.align = 16;
    o.align_set = true;
    rocke_value_t* out = rocke_b_param(b, "out", rocke_ptr_type(b, rocke_i32(), "global"), &o);
    rocke_value_t* smem = rocke_b_smem_alloc(b, rocke_i32(), shape, 1, "store_src");
    rocke_value_t* lds_ptr = rocke_b_smem_addr_of(b, smem);
    const int widths[] = {1, 4, 8, 16};
    for(int i = 0; i < 4; ++i)
        rocke_b_global_store_async_from_lds(b,
                                            out,
                                            lds_ptr,
                                            widths[i],
                                            widths[i],
                                            /*cachepolicy=*/3);
    rocke_b_ret(b);
}

static void global_tr16(rocke_ir_builder_t* b, const rocke_type_t* elem)
{
    rocke_param_opts_t src_o;
    rocke_param_opts_t out_o;
    memset(&src_o, 0, sizeof(src_o));
    memset(&out_o, 0, sizeof(out_o));
    src_o.noalias = true;
    src_o.noalias_set = true;
    src_o.readonly = true;
    src_o.readonly_set = true;
    src_o.align = 16;
    src_o.align_set = true;
    out_o.noalias = true;
    out_o.noalias_set = true;
    out_o.align = 16;
    out_o.align_set = true;
    rocke_value_t* src = rocke_b_param(b, "src", rocke_ptr_type(b, elem, "global"), &src_o);
    rocke_value_t* out = rocke_b_param(b, "out", rocke_ptr_type(b, elem, "global"), &out_o);
    rocke_value_t* zero = rocke_b_const_i32(b, 0);
    rocke_value_t* value = rocke_b_global_load_tr16_b128(b, src, elem);
    rocke_b_global_store(b, out, zero, value, /*align=*/1);
    rocke_b_ret(b);
}

static void build_global_tr16_f16(rocke_ir_builder_t* b)
{
    global_tr16(b, rocke_f16());
}

static void build_global_tr16_bf16(rocke_ir_builder_t* b)
{
    global_tr16(b, rocke_bf16());
}

static void build_global_tr16_i16(rocke_ir_builder_t* b)
{
    global_tr16(b, rocke_i16());
}

static void build_tensor_transfers(rocke_ir_builder_t* b)
{
    rocke_value_t* d4 = rocke_b_zero_vec(b, rocke_i32(), 4);
    rocke_value_t* d8 = rocke_b_zero_vec(b, rocke_i32(), 8);
    rocke_b_tensor_load_to_lds(b, d4, d8, d4, d4, d8, 5);
    rocke_b_tensor_store_from_lds(b, d4, d8, d4, d4, d8, 5);
    rocke_b_s_wait_tensorcnt(b, 0);
    rocke_b_ret(b);
}

static void build_scale_coordinates(rocke_ir_builder_t* b, rocke_mma_scale_block_k_t block)
{
    const auto* arch = rocke_arch_target_from_gfx("gfx1250");
    const rocke_mma_scale_filter_t scales = {"e8m0", "e8m0", block};
    const auto* atom = rocke_mma_catalog_op_for_shape(
        &arch->mma, "wmma_scaled", "fp8", "fp8", "fp32", 16, 16, 128, &scales);
    rocke_value_t* out = frag_param(b, "coords", rocke_i32(), false);
    rocke_value_t* lane = rocke_b_thread_id_x(b);
    const rocke_layout_map_t* maps[]
        = {rocke_mma_op_a_scale_layout(atom, b), rocke_mma_op_b_scale_layout(atom, b)};
    for(int source = 0; source < 2; ++source)
    {
        for(int slot = 0; slot < maps[source]->frag_len; ++slot)
        {
            rocke_value_t *x = NULL, *y = NULL;
            rocke_layout_map_coord(maps[source], b, lane, slot, &x, &y);
            rocke_b_global_store(b, out, lane, x, 1);
            rocke_b_global_store(b, out, lane, y, 1);
        }
    }
    rocke_b_ret(b);
}

static void build_scale_coordinates_k32(rocke_ir_builder_t* b)
{
    build_scale_coordinates(b, ROCKE_MMA_SCALE_K32);
}

static void build_scale_coordinates_k16(rocke_ir_builder_t* b)
{
    build_scale_coordinates(b, ROCKE_MMA_SCALE_K16);
}

/* Every data-prefetch op once, over each pointer space s_prefetch_data
 * accepts, with non-default immediates so a dropped attr shows up. */
static void build_data_prefetch(rocke_ir_builder_t* b)
{
    rocke_param_opts_t src_o;
    rocke_param_opts_t table_o;
    memset(&src_o, 0, sizeof(src_o));
    memset(&table_o, 0, sizeof(table_o));
    src_o.readonly = true;
    src_o.readonly_set = true;
    src_o.align = 16;
    src_o.align_set = true;
    table_o.addr_space = "constant";
    rocke_value_t* src = rocke_b_param(b, "src", rocke_ptr_type(b, rocke_f32(), "global"), &src_o);
    rocke_value_t* table
        = rocke_b_param(b, "table", rocke_ptr_type(b, rocke_i32(), "global"), &table_o);
    rocke_value_t* flat = rocke_b_param(b, "flat", rocke_ptr_type(b, rocke_f32(), "private"), NULL);
    rocke_value_t* nbytes = rocke_b_param(b, "nbytes", rocke_i32(), NULL);
    rocke_value_t* lines = rocke_b_const_i32(b, 4);
    rocke_b_enable_scalar_prefetch(b);
    rocke_b_s_prefetch_data(b, src, lines);
    rocke_b_s_prefetch_data(b, table, lines);
    rocke_b_s_prefetch_data(b, flat, lines);
    rocke_value_t* rsrc = rocke_b_buffer_rsrc(b, src, nbytes);
    rocke_b_s_buffer_prefetch_data(b, rsrc, lines, /*offset=*/256);
    rocke_b_global_prefetch(b, src, /*cachepolicy=*/3);
    rocke_b_flat_prefetch(b, flat, /*cachepolicy=*/5);
    rocke_b_ret(b);
}

/* Every cluster read on every axis, stored so the pure reads stay live, then
 * cluster_size and one cluster barrier. */
static void build_cluster(rocke_ir_builder_t* b)
{
    static const char* const axes[] = {"x", "y", "z"};
    rocke_value_t* out = rocke_b_param(b, "out", rocke_ptr_type(b, rocke_i32(), "global"), NULL);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    for(int i = 0; i < 3; ++i)
    {
        rocke_value_t* cid = rocke_b_cluster_id(b, axes[i]);
        rocke_b_global_store(b, out, tid, cid, 1);
        rocke_value_t* cwid = rocke_b_cluster_workgroup_id(b, axes[i]);
        rocke_b_global_store(b, out, tid, cwid, 1);
        rocke_value_t* cwmax = rocke_b_cluster_workgroup_max_id(b, axes[i]);
        rocke_b_global_store(b, out, tid, cwmax, 1);
    }
    rocke_value_t* flat = rocke_b_cluster_workgroup_flat_id(b);
    rocke_b_global_store(b, out, tid, flat, 1);
    rocke_value_t* max_flat = rocke_b_cluster_workgroup_max_flat_id(b);
    rocke_b_global_store(b, out, tid, max_flat, 1);
    rocke_value_t* size = rocke_b_cluster_size(b, "y");
    rocke_b_global_store(b, out, tid, size, 1);
    rocke_b_cluster_barrier(b);
    rocke_b_ret(b);
}

/* A 2x2x1 cluster shape: the only effect is the "amdgpu-cluster-dims"
 * function attribute, so the body just reads the cluster-local flat id. */
static void build_cluster_dims(rocke_ir_builder_t* b)
{
    static const int64_t dims[] = {2, 2, 1};
    rocke_value_t* out = rocke_b_param(b, "out", rocke_ptr_type(b, rocke_i32(), "global"), NULL);
    rocke_attr_set_int_list(b, &rocke_ir_builder_kernel(b)->attrs, "cluster_dims", dims, 3);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* flat = rocke_b_cluster_workgroup_flat_id(b);
    rocke_b_global_store(b, out, tid, flat, 1);
    rocke_b_ret(b);
}

/* Every cluster multicast width once, with non-default immediates so a
 * dropped attr shows up; the sync results are stored so they stay live. */
static void build_multicast(rocke_ir_builder_t* b)
{
    static const int shape[] = {64};
    rocke_param_opts_t ro;
    memset(&ro, 0, sizeof(ro));
    ro.readonly = true;
    ro.readonly_set = true;
    ro.align = 16;
    ro.align_set = true;
    rocke_value_t* src = rocke_b_param(b, "src", rocke_ptr_type(b, rocke_i32(), "global"), &ro);
    rocke_value_t* out = rocke_b_param(b, "out", rocke_ptr_type(b, rocke_i32(), "global"), NULL);
    rocke_value_t* mask = rocke_b_param(b, "mask", rocke_i32(), NULL);
    rocke_value_t* local
        = rocke_b_smem_addr_of(b, rocke_b_smem_alloc(b, rocke_i32(), shape, 1, "stage"));
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* v1 = rocke_b_cluster_load(b, src, mask, 4, 0);
    rocke_b_global_store(b, out, tid, v1, 1);
    rocke_value_t* v2 = rocke_b_cluster_load(b, src, mask, 8, 1);
    rocke_b_global_store(b, out, tid, rocke_b_vec_extract(b, v2, 1), 1);
    rocke_value_t* v4 = rocke_b_cluster_load(b, src, mask, 16, 8);
    rocke_b_global_store(b, out, tid, rocke_b_vec_extract(b, v4, 3), 1);
    rocke_b_cluster_load_async_to_lds(b, src, local, mask, 1, 0, 0);
    rocke_b_cluster_load_async_to_lds(b, src, local, mask, 4, 16, 0);
    rocke_b_cluster_load_async_to_lds(b, src, local, mask, 8, 0, 3);
    rocke_b_cluster_load_async_to_lds(b, src, local, mask, 16, -32, 31);
    rocke_b_ret(b);
}

/* Two packed TDM descriptors: the load takes the smem (i64) LDS address with
 * padding and a workgroup mask set; the store takes an i32 LDS address with the
 * defaults, so both address paths and every flag field show up. */
static void build_tdm(rocke_ir_builder_t* b)
{
    static const int shape[] = {64 * 16};
    rocke_param_opts_t ro;
    rocke_param_opts_t wo;
    rocke_value_t* g[5];
    memset(&ro, 0, sizeof(ro));
    memset(&wo, 0, sizeof(wo));
    ro.readonly = true;
    ro.readonly_set = true;
    ro.align = 16;
    ro.align_set = true;
    wo.align = 16;
    wo.align_set = true;
    rocke_value_t* src = rocke_b_param(b, "src", rocke_ptr_type(b, rocke_i16(), "global"), &ro);
    rocke_value_t* dst = rocke_b_param(b, "dst", rocke_ptr_type(b, rocke_i16(), "global"), &wo);
    rocke_value_t* dim0 = rocke_b_param(b, "dim0", rocke_i32(), NULL);
    rocke_value_t* dim1 = rocke_b_param(b, "dim1", rocke_i32(), NULL);
    rocke_value_t* stride = rocke_b_param(b, "stride", rocke_i32(), NULL);
    rocke_value_t* lds32 = rocke_b_param(b, "lds32", rocke_i32(), NULL);
    rocke_value_t* lds
        = rocke_b_smem_addr_of(b, rocke_b_smem_alloc(b, rocke_i16(), shape, 1, "tile"));
    rocke_b_tdm_descriptor_2d(b,
                              src,
                              lds,
                              /*elem_bytes=*/2,
                              dim0,
                              dim1,
                              stride,
                              /*tile_dim0=*/64,
                              /*tile_dim1=*/16,
                              /*workgroup_mask=*/3,
                              /*pad_interval=*/2,
                              /*pad_amount=*/5,
                              g);
    rocke_b_tensor_load_to_lds(b, g[0], g[1], g[2], g[3], g[4], 0);
    rocke_b_s_wait_tensorcnt(b, 0);
    rocke_b_tdm_descriptor_2d(b,
                              dst,
                              lds32,
                              /*elem_bytes=*/2,
                              dim0,
                              dim1,
                              stride,
                              /*tile_dim0=*/0xFFFF,
                              /*tile_dim1=*/16,
                              /*workgroup_mask=*/0,
                              /*pad_interval=*/-1,
                              /*pad_amount=*/0,
                              g);
    rocke_b_tensor_store_from_lds(b, g[0], g[1], g[2], g[3], g[4], 5);
    rocke_b_s_wait_tensorcnt(b, 0);
    rocke_b_ret(b);
}

typedef void (*build_fn_t)(rocke_ir_builder_t*);

typedef struct config
{
    build_fn_t build;
    const char* arch;
    const char* dtype;
    bool scale16;
    const char* dtype_b;
    const char* scale_a;
    const char* scale_b;
} config_t;

/* Each gfx1250 config that tests a *choice* of encoding is followed by its
 * gfx950 twin, so the pair pins both branches. Index-for-index with the Python
 * emitter's CONFIGS list. */

/* Mirrors gfx1250_lowering_emit.py build_tdm_descriptor: a real rank-2 TDM
 * descriptor built by rocke_b_tdm_descriptor_2d from an i64 global address,
 * rather than the zeroed placeholder build_tensor_transfers uses. Pins the
 * GROUP0 / GROUP1 bit packing, the readfirstlane on every word and the LDS pad
 * fields -- the half where a wrong bit gives garbage or a hang rather than a
 * compile error. Built at a 1-byte element width because every 8-bit defect in
 * this load path has been a 2-bytes-per-element assumption. The pad is a
 * 128-byte row with an 80-byte gap: interval 4, amount 19. */
static void build_tdm_descriptor(rocke_ir_builder_t* b)
{
    rocke_value_t* groups[5];
    rocke_value_t* gaddr = rocke_b_const_i64(b, 0);
    rocke_value_t* lds = rocke_b_const_i64(b, 0);
    rocke_value_t* dim0 = rocke_b_const_i32(b, 4096);
    rocke_value_t* dim1 = rocke_b_const_i32(b, 8192);
    rocke_value_t* pitch = rocke_b_const_i32(b, 8192);

    if(!rocke_b_tdm_descriptor_2d(b, gaddr, lds, 1, dim0, dim1, pitch, 128, 128, 0, 4, 19, groups))
        return;
    rocke_b_tensor_load_to_lds(b, groups[0], groups[1], groups[2], groups[3], groups[4], 0);
    rocke_b_s_wait_tensorcnt(b, 0);
    rocke_b_ret(b);
}

/* A full rank-2 TDM descriptor fed by global_addr_of; runtime_pitch switches
 * the row pitch between a constant and the kernel's K argument. */
static void tdm_descriptor(rocke_ir_builder_t* b, bool runtime_pitch)
{
    rocke_param_opts_t o;
    const int shape[] = {64, 48};
    rocke_value_t* groups[5];

    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.readonly = true;
    o.readonly_set = true;
    o.align = 16;
    o.align_set = true;
    rocke_value_t* a_ptr = rocke_b_param(b, "A", rocke_ptr_type(b, rocke_bf16(), "global"), &o);
    rocke_value_t* k_dim = rocke_b_param(b, "K", rocke_i32(), NULL);
    rocke_value_t* smem = rocke_b_smem_alloc(b, rocke_bf16(), shape, 2, "tile");
    rocke_value_t* zero = rocke_b_const_i32(b, 0);
    rocke_value_t* gaddr = rocke_b_global_addr_of(b, a_ptr, zero);
    rocke_value_t* lds = rocke_b_smem_addr_of(b, smem);
    rocke_value_t* rows = rocke_b_const_i32(b, 64);
    rocke_value_t* pitch = runtime_pitch ? k_dim : rocke_b_const_i32(b, 4096);

    if(!rocke_b_tdm_descriptor_2d(b, gaddr, lds, 2, k_dim, rows, pitch, 32, 64, 0, 3, 7, groups))
        return;
    rocke_b_tensor_load_to_lds(b, groups[0], groups[1], groups[2], groups[3], groups[4], 0);
    rocke_b_s_wait_tensorcnt(b, 0);
    rocke_b_ret(b);
}

static void build_tdm_descriptor_const_pitch(rocke_ir_builder_t* b)
{
    tdm_descriptor(b, false);
}

static void build_tdm_descriptor_runtime_pitch(rocke_ir_builder_t* b)
{
    tdm_descriptor(b, true);
}

/* Mirrors gfx1250_lowering_emit.py build_tdm_gather: a gather-mode TDM load of
 * 8 rows, the row offsets of lanes 8..15 moved into the descriptor by
 * readlane. */
static void build_tdm_gather(rocke_ir_builder_t* b)
{
    rocke_param_opts_t o;
    const int shape[] = {8, 40};
    rocke_value_t* rows[ROCKE_TDM_GATHER_ROWS];
    rocke_value_t* groups[5];
    int i;

    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    o.readonly = true;
    o.readonly_set = true;
    o.align = 16;
    o.align_set = true;
    rocke_value_t* a_ptr = rocke_b_param(b, "A", rocke_ptr_type(b, rocke_bf16(), "global"), &o);
    rocke_value_t* k_dim = rocke_b_param(b, "K", rocke_i32(), NULL);
    rocke_value_t* smem = rocke_b_smem_alloc(b, rocke_bf16(), shape, 2, "tile");
    rocke_value_t* lane = rocke_b_lane_id(b);
    rocke_value_t* off = rocke_b_mul(b, lane, k_dim);
    rocke_value_t* valid = rocke_b_cmp_lt(b, lane, rocke_b_const_i32(b, 20));
    rocke_value_t* idx = rocke_b_select(b, valid, off, rocke_b_const_i32(b, -1));
    for(i = 0; i < ROCKE_TDM_GATHER_ROWS; ++i)
    {
        rocke_value_t* lane_i = rocke_b_const_i32(b, 8 + i);
        rows[i] = rocke_b_readlane(b, idx, lane_i);
    }
    rocke_value_t* gaddr = rocke_b_global_addr_of(b, a_ptr, rocke_b_const_i32(b, 0));
    rocke_value_t* lds = rocke_b_smem_addr_of(b, smem);

    if(!rocke_b_tdm_descriptor_gather(b, gaddr, lds, 2, rows, 32, 0, 3, 3, groups))
        return;
    rocke_b_tensor_load_to_lds(b, groups[0], groups[1], groups[2], groups[3], groups[4], 0);
    rocke_b_s_wait_tensorcnt(b, 0);
    rocke_b_ret(b);
}

static const config_t BASE_CONFIGS[] = {
    {build_wmma_k32_f16, "gfx1250"},
    {build_wmma_k32_bf16, "gfx1250"},
    {build_wmma_k64_fp8_fp8, "gfx1250"},
    {build_wmma_k64_fp8_bf8, "gfx1250"},
    {build_wmma_k64_bf8_fp8, "gfx1250"},
    {build_wmma_k64_bf8_bf8, "gfx1250"},
    {build_wmma_scale, "gfx1250"},
    {build_wmma_scale16, "gfx1250"},
    {build_wmma_scale_fp4, "gfx1250"},
    {build_wmma_scale16_fp4, "gfx1250"},
    {build_tr16_f16, "gfx1250"},
    {build_tr16_bf16, "gfx1250"},
    {build_barrier_drains, "gfx1250"},
    {build_barrier_drains, "gfx950"},
    {build_wait_counters, "gfx1250"},
    {build_wait_counters, "gfx950"},
    {build_standalone_controls, "gfx1250"},
    {build_async_store, "gfx1250"},
    {build_global_tr16_f16, "gfx1250"},
    {build_global_tr16_bf16, "gfx1250"},
    {build_global_tr16_i16, "gfx1250"},
    {build_tensor_transfers, "gfx1250"},
    {NULL, "gfx1250", "fp6", false},
    {NULL, "gfx1250", "bf6", false},
    {NULL, "gfx1250", "fp6", true},
    {NULL, "gfx1250", "bf6", true},
    {build_wmma_scale_bf8, "gfx1250"},
    {build_wmma_scale16_bf8, "gfx1250"},
    {build_scale_coordinates_k32, "gfx1250"},
    {build_scale_coordinates_k16, "gfx1250"},
    {NULL, "gfx1250", "fp8", false, "bf8"},
    {NULL, "gfx1250", "fp8", false, "fp6"},
    {NULL, "gfx1250", "fp8", false, "bf6"},
    {NULL, "gfx1250", "fp8", false, "fp4"},
    {NULL, "gfx1250", "bf8", false, "fp8"},
    {NULL, "gfx1250", "bf8", false, "fp6"},
    {NULL, "gfx1250", "bf8", false, "bf6"},
    {NULL, "gfx1250", "bf8", false, "fp4"},
    {NULL, "gfx1250", "fp6", false, "fp8"},
    {NULL, "gfx1250", "fp6", false, "bf8"},
    {NULL, "gfx1250", "fp6", false, "bf6"},
    {NULL, "gfx1250", "fp6", false, "fp4"},
    {NULL, "gfx1250", "bf6", false, "fp8"},
    {NULL, "gfx1250", "bf6", false, "bf8"},
    {NULL, "gfx1250", "bf6", false, "fp6"},
    {NULL, "gfx1250", "bf6", false, "fp4"},
    {NULL, "gfx1250", "fp4", false, "fp8"},
    {NULL, "gfx1250", "fp4", false, "bf8"},
    {NULL, "gfx1250", "fp4", false, "fp6"},
    {NULL, "gfx1250", "fp4", false, "bf6"},
    {NULL, "gfx1250", "fp8", true, "bf8"},
    {NULL, "gfx1250", "fp8", true, "fp6"},
    {NULL, "gfx1250", "fp8", true, "bf6"},
    {NULL, "gfx1250", "fp8", true, "fp4"},
    {NULL, "gfx1250", "bf8", true, "fp8"},
    {NULL, "gfx1250", "bf8", true, "fp6"},
    {NULL, "gfx1250", "bf8", true, "bf6"},
    {NULL, "gfx1250", "bf8", true, "fp4"},
    {NULL, "gfx1250", "fp6", true, "fp8"},
    {NULL, "gfx1250", "fp6", true, "bf8"},
    {NULL, "gfx1250", "fp6", true, "bf6"},
    {NULL, "gfx1250", "fp6", true, "fp4"},
    {NULL, "gfx1250", "bf6", true, "fp8"},
    {NULL, "gfx1250", "bf6", true, "bf8"},
    {NULL, "gfx1250", "bf6", true, "fp6"},
    {NULL, "gfx1250", "bf6", true, "fp4"},
    {NULL, "gfx1250", "fp4", true, "fp8"},
    {NULL, "gfx1250", "fp4", true, "bf8"},
    {NULL, "gfx1250", "fp4", true, "fp6"},
    {NULL, "gfx1250", "fp4", true, "bf6"},
};

/* The f16/bf16 buffer stores with their optional cache-policy immediate:
 * every store form with a non-zero value (it reaches the intrinsic's aux
 * operand) and one default store (no attribute, aux 0). */
static void build_buffer_store_cachepolicy(rocke_ir_builder_t* b)
{
    rocke_param_opts_t ro;
    rocke_param_opts_t wo;
    memset(&ro, 0, sizeof(ro));
    ro.readonly = true;
    ro.readonly_set = true;
    ro.align = 16;
    ro.align_set = true;
    memset(&wo, 0, sizeof(wo));
    wo.align = 16;
    wo.align_set = true;
    rocke_value_t* src = rocke_b_param(b, "src", rocke_ptr_type(b, rocke_f16(), "global"), &ro);
    rocke_value_t* dst = rocke_b_param(b, "dst", rocke_ptr_type(b, rocke_f16(), "global"), &wo);
    rocke_value_t* nbytes = rocke_b_param(b, "nbytes", rocke_i32(), NULL);
    rocke_value_t* rs = rocke_b_buffer_rsrc(b, src, nbytes);
    rocke_value_t* rd = rocke_b_buffer_rsrc(b, dst, nbytes);
    rocke_value_t* c0 = rocke_b_const_i32(b, 0);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* off = rocke_b_mul(b, tid, rocke_b_const_i32(b, 16));
    rocke_value_t* h8 = rocke_b_buffer_load_vN(b, rs, off, c0, rocke_f16(), 8);
    rocke_b_buffer_store_vN_f16_ex(b, rd, off, c0, h8, 4, 1);
    rocke_value_t* h2 = rocke_b_buffer_load_vN(b, rs, off, c0, rocke_f16(), 2);
    rocke_b_buffer_store_vN_f16_ex(b, rd, off, c0, h2, 1, 24);
    rocke_b_buffer_store_vN_f16(b, rd, off, c0, h8, 4);
    rocke_value_t* h1 = rocke_b_buffer_load_f16(b, rs, off, c0);
    rocke_b_buffer_store_f16_ex(b, rd, off, c0, h1, 3);
    rocke_value_t* g8 = rocke_b_buffer_load_vN(b, rs, off, c0, rocke_bf16(), 8);
    rocke_b_buffer_store_vN_bf16_ex(b, rd, off, c0, g8, 4, 1);
    rocke_value_t* g4 = rocke_b_buffer_load_vN(b, rs, off, c0, rocke_bf16(), 4);
    rocke_b_buffer_store_vN_bf16_ex(b, rd, off, c0, g4, 2, 17);
    rocke_value_t* g1 = rocke_b_buffer_load_bf16(b, rs, off, c0);
    rocke_b_buffer_store_bf16_ex(b, rd, off, c0, g1, 31);
    rocke_b_ret(b);
}

/* The dtype-generic scalar buffer load for every element type (the 16-bit
 * ones through the i16 intrinsic, the 32-bit ones through i32). */
static void build_buffer_load_scalar(rocke_ir_builder_t* b)
{
    rocke_param_opts_t ro;
    rocke_param_opts_t wo;
    memset(&ro, 0, sizeof(ro));
    ro.readonly = true;
    ro.readonly_set = true;
    ro.align = 16;
    ro.align_set = true;
    memset(&wo, 0, sizeof(wo));
    wo.align = 16;
    wo.align_set = true;
    rocke_value_t* src = rocke_b_param(b, "src", rocke_ptr_type(b, rocke_i32(), "global"), &ro);
    rocke_value_t* dst = rocke_b_param(b, "dst", rocke_ptr_type(b, rocke_i32(), "global"), &wo);
    rocke_value_t* nbytes = rocke_b_param(b, "nbytes", rocke_i32(), NULL);
    rocke_value_t* rs = rocke_b_buffer_rsrc(b, src, nbytes);
    rocke_value_t* rd = rocke_b_buffer_rsrc(b, dst, nbytes);
    rocke_value_t* c0 = rocke_b_const_i32(b, 0);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* off = rocke_b_mul(b, tid, rocke_b_const_i32(b, 4));
    rocke_value_t* h = rocke_b_buffer_load(b, rs, off, c0, rocke_f16());
    rocke_value_t* g = rocke_b_buffer_load(b, rs, off, c0, rocke_bf16());
    rocke_value_t* f = rocke_b_buffer_load(b, rs, off, c0, rocke_f32());
    rocke_value_t* i = rocke_b_buffer_load(b, rs, off, c0, rocke_i32());
    rocke_b_buffer_store_f16(b, rd, off, c0, h);
    rocke_b_buffer_store_bf16(b, rd, off, c0, g);
    rocke_b_buffer_store_f32(b, rd, off, c0, f);
    rocke_b_buffer_store_f32(b, rd, off, c0, rocke_b_bitcast(b, i, rocke_f32()));
    rocke_b_ret(b);
}

static const config_t FEATURE_CONFIGS[] = {
    {build_data_prefetch, "gfx1250"},
    {build_cluster, "gfx1250"},
    {build_cluster_dims, "gfx1250"},
    {build_multicast, "gfx1250"},
    {build_tdm, "gfx1250"},
    {build_buffer_store_cachepolicy, "gfx1250"},
    {build_buffer_load_scalar, "gfx1250"},
};
static const int NUM_FEATURE_CONFIGS = (int)(sizeof(FEATURE_CONFIGS) / sizeof(FEATURE_CONFIGS[0]));

/* The TDM descriptor builder, then the TDM descriptor lowered with a fixed and
 * with a runtime row pitch, then the gather descriptor. Last, mirroring the Python: inserting earlier would
 * renumber every later config in both emitters. */
static const config_t TDM_DESCRIPTOR_CONFIGS[] = {
    {build_tdm_descriptor, "gfx1250"},
    {build_tdm_descriptor_const_pitch, "gfx1250"},
    {build_tdm_descriptor_runtime_pitch, "gfx1250"},
    {build_tdm_gather, "gfx1250"},
};
static const int NUM_TDM_DESCRIPTOR_CONFIGS
    = (int)(sizeof(TDM_DESCRIPTOR_CONFIGS) / sizeof(TDM_DESCRIPTOR_CONFIGS[0]));

static const int NUM_BASE_CONFIGS = (int)(sizeof(BASE_CONFIGS) / sizeof(BASE_CONFIGS[0]));
static const char* const MATRIX_DTYPES[] = {"fp8", "bf8", "fp6", "bf6", "fp4"};
static const char* const SCALE_DTYPES[] = {"e8m0", "e5m3", "e4m3"};
static const int NUM_MATRIX_DTYPES = (int)(sizeof(MATRIX_DTYPES) / sizeof(MATRIX_DTYPES[0]));
static const int NUM_SCALE_DTYPES = (int)(sizeof(SCALE_DTYPES) / sizeof(SCALE_DTYPES[0]));
static const int NUM_CONFIGS
    = NUM_BASE_CONFIGS + NUM_FEATURE_CONFIGS + NUM_TDM_DESCRIPTOR_CONFIGS
      + 2 * (2 * (NUM_MATRIX_DTYPES - 1) * (NUM_SCALE_DTYPES - 1) + NUM_SCALE_DTYPES - 1);

/* Mirror the Python emitter's supported scale pairs in their original order.
 * Selecting by index keeps the table immutable.
 */
static bool select_config(int idx, config_t* out)
{
    if(idx < 0 || idx >= NUM_CONFIGS)
        return false;
    if(idx < NUM_BASE_CONFIGS)
    {
        *out = BASE_CONFIGS[idx];
        return true;
    }
    if(idx >= NUM_CONFIGS - NUM_TDM_DESCRIPTOR_CONFIGS)
    {
        *out = TDM_DESCRIPTOR_CONFIGS[idx - (NUM_CONFIGS - NUM_TDM_DESCRIPTOR_CONFIGS)];
        return true;
    }
    if(idx >= NUM_CONFIGS - NUM_TDM_DESCRIPTOR_CONFIGS - NUM_FEATURE_CONFIGS)
    {
        *out = FEATURE_CONFIGS[idx
                               - (NUM_CONFIGS - NUM_TDM_DESCRIPTOR_CONFIGS - NUM_FEATURE_CONFIGS)];
        return true;
    }
    idx -= NUM_BASE_CONFIGS;
    for(int mode = 0; mode < 2; ++mode)
        for(int a = 0; a < NUM_MATRIX_DTYPES; ++a)
            for(int b = 0; b < NUM_MATRIX_DTYPES; ++b)
                for(int sa = 0; sa < NUM_SCALE_DTYPES; ++sa)
                    for(int sb = 0; sb < NUM_SCALE_DTYPES; ++sb)
                    {
                        if(sa == 0 && sb == 0)
                            continue;
                        if(!rocke_scaled_wmma_formats_valid(a, b, sa, sb))
                            continue;
                        if(idx-- == 0)
                        {
                            *out = (config_t){NULL,
                                              "gfx1250",
                                              MATRIX_DTYPES[a],
                                              mode != 0,
                                              MATRIX_DTYPES[b],
                                              SCALE_DTYPES[sa],
                                              SCALE_DTYPES[sb]};
                            return true;
                        }
                    }
    return false;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(
            stderr, "usage: %s <config_index 0..%d> [ll|ir|verify]\n", argv[0], NUM_CONFIGS - 1);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    config_t config;
    if(!select_config(idx, &config))
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, "gfx1250_lowering") != ROCKE_OK)
    {
        fprintf(stderr, "builder init failed\n");
        return 1;
    }
    /* Python: b.kernel.attrs["max_workgroup_size"] = 64 */
    rocke_attr_set_int(&b, &b.kernel->attrs, "max_workgroup_size", 64);
    if(config.build)
    {
        config.build(&b);
    }
    else
    {
        wmma_scaled(&b,
                    config.scale16,
                    config.dtype,
                    config.dtype_b ? config.dtype_b : config.dtype,
                    config.scale_a ? config.scale_a : "e8m0",
                    config.scale_b ? config.scale_b : "e8m0");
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
            kernel, ROCKE_LLVM_FLAVOR_AUTO, config.arch, &llvm_text, err, sizeof err);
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
