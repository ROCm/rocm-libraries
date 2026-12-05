// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * lower_llvm_lower_llvm_mem.c.c -- BUCKET 3 of the C99 port of
 * rocke.core.lower_llvm: global memref loads/stores/atomics, smem
 * alloc/store/load, lds atomics, smem/global pointer arithmetic, buffer
 * resource descriptors + buffer load/store, async/global DRAM->LDS DMA.
 *
 * Shared plumbing (rocke_ll_emit*, rocke_ll_fresh, rocke_ll_operand, rocke_ll_need,
 * rocke_ll_llvm_type, rocke_ll_smem_*, ...) is DEFINED IN BUCKET 0; this file only
 * calls it through rocke/lower_llvm_internal.h.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "rocke/ir.h"
#include "rocke/ir_internal.h"
#include "rocke/lower_llvm_internal.h"

namespace ckc
{

/* ---------------------------------------------------------------- helpers */

/* Result SSA name for a single-result op (Python op.result.name). */
static const char* ll_res(const rocke_op_t* op)
{
    return op->results[0]->name;
}

/* int attr with default (Python op.attrs.get(key, dflt)). */
static int64_t ll_attr_int(const rocke_op_t* op, const char* key, int64_t dflt)
{
    int64_t v = 0;
    if(rocke_attr_get_int(&op->attrs, key, &v))
    {
        return v;
    }
    return dflt;
}

/* The `align` that scalar global load or store `op` prints: its
 * rocke_i_align_attr, refused as the vector accesses refuse it, or
 * `unannotated` (the op's own claim for IR without `align`) when the op carries
 * none. Python lower_llvm.py::_scalar_global_align. */
static int64_t ll_scalar_global_align(const rocke_op_t* op, int64_t unannotated)
{
    const int64_t align = rocke_i_align_attr(op);
    return align != 0 ? align : unannotated;
}

/* str attr with default (Python op.attrs.get(key, dflt)). */
static const char* ll_attr_str(const rocke_op_t* op, const char* key, const char* dflt)
{
    const char* s = rocke_attr_get_str(&op->attrs, key);
    return s ? s : dflt;
}

/* True if a type is a vector. */
static bool ll_is_vec(const rocke_type_t* t)
{
    return t && t->kind == ROCKE_TYPE_VECTOR;
}

/* Python _lds_natural_align: the natural alignment of op's LDS access, before
 * the pool cap. 0 stands for Python's None (no claim). 64-bit because a stored
 * align attribute may be any int64 power of two (Python ints are unbounded);
 * rocke_ll_lds_access_align caps it before narrowing. */
static int64_t ll_lds_natural_align(const rocke_op_t* op)
{
    if(!op)
    {
        return 0;
    }
    switch(op->opcode)
    {
    case ROCKE_OP_TILE_SMEM_STORE:
    {
        /* One store of the whole value: a scalar or a one-lane vector from
         * smem_store_vN(n=1), or any vector in serialized IR.
         * It records no align, so a vector stored whole promises nothing about
         * its index beyond element alignment, which is all it claims. */
        return rocke_i_type_bytes(rocke_i_elem_of(op->operands[op->num_operands - 1]->type));
    }
    case ROCKE_OP_TILE_SMEM_STORE_VN:
    {
        int64_t align = rocke_i_align_attr(op);
        if(align == 0)
        {
            return rocke_i_smem_vector_access_align(
                op->operands[0]->type,
                ll_attr_int(op, "vec", 0),
                rocke_i_elem_of(op->operands[op->num_operands - 1]->type));
        }
        return align;
    }
    case ROCKE_OP_TILE_SMEM_LOAD_VN:
        return rocke_i_smem_vector_access_align(op->operands[0]->type,
                                                ll_attr_int(op, "vec", 0),
                                                rocke_i_elem_of(op->results[0]->type));
    case ROCKE_OP_TILE_SMEM_STORE_VN_F32:
    case ROCKE_OP_TILE_SMEM_LOAD_VN_F32:
        if(op->num_operands == 0)
        {
            return 0;
        }
        return rocke_i_smem_vector_access_align(
            op->operands[0]->type, ll_attr_int(op, "vec", 0), rocke_f32());
    case ROCKE_OP_TILE_SMEM_LOAD_V4:
        /* One scalar load per element. */
        return rocke_i_type_bytes(rocke_i_elem_of(op->results[0]->type));
    case ROCKE_OP_TILE_SMEM_STORE_DISTRIBUTED:
        /* One scalar store per element of the stored values. */
        return rocke_i_type_bytes(rocke_i_elem_of(op->operands[op->num_operands - 1]->type));
    default:
        return 0;
    }
}

/* Python _lds_access_align. The in-segment index is the kernel author's
 * responsibility: a vector access must start at a multiple of its claim. A
 * vector access wider than the pool alignment claims the pool alignment. */
int rocke_ll_lds_access_align(const rocke_op_t* op)
{
    int64_t natural = ll_lds_natural_align(op);
    return natural < ROCKE_SMEM_POOL_ALIGN ? (int)natural : ROCKE_SMEM_POOL_ALIGN;
}

/* Emit the leading "i32 0, i32 <idx>, ..." gep index string used by every smem
 * gep. Returns an arena-owned string. indices come from op->operands[lo..hi). */
static const char* ll_smem_gidx(rocke_lower_t* L, const rocke_op_t* op, int lo, int hi)
{
    /* "i32 0" + ", i32 <op>" per index. Build incrementally into the arena. */
    const char* acc = "i32 0";
    int i;
    for(i = lo; i < hi; i++)
    {
        acc = rocke_arena_printf(
            &L->arena, "%s, i32 %s", acc, rocke_ll_operand(L, op->operands[i]));
    }
    return acc;
}

/* ====================================================================== */
/* memref.* global loads / stores / atomics                               */
/* ====================================================================== */

static void op_tile_smem_alloc(rocke_lower_t* L, const rocke_op_t* op)
{
    /* Module-level global emitted at finalize time; nothing inline. */
    (void)L;
    (void)op;
}

/* Python _anyptr_space over _GLOBAL_LOAD_PTR_TYPES: the pointer type a global
 * load names, a global pointer or a parameter declared addr_space="constant". */
static const char*
    ll_global_load_ptr_type(rocke_lower_t* L, const char* op_name, const rocke_value_t* ptr)
{
    const char* ptr_ty = NULL;
    rocke_ll_anyptr_space(L,
                          op_name,
                          ptr,
                          ROCKE_LL_GLOBAL_LOAD_PTR_TYPES,
                          ROCKE_LL_GLOBAL_LOAD_PTR_TYPES_COUNT,
                          &ptr_ty);
    return ptr_ty;
}

static void op_memref_global_load(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const char* ptr_ty = ll_global_load_ptr_type(L, "global_load_f16", ptr);
    const char* gep = rocke_ll_fresh(L, "gep");
    const int64_t align = ll_scalar_global_align(op, 2);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds half, %s %s, i32 %s",
                   gep,
                   ptr_ty,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_operand(L, idx));
    rocke_ll_emitf(
        L, "  %s = load half, %s %s, align %lld", ll_res(op), ptr_ty, gep, (long long)align);
}

static void op_memref_global_load_typed(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const char* ptr_ty = ll_global_load_ptr_type(L, "global_load", ptr);
    const char* elem_ty = rocke_ll_llvm_type(L, op->results[0]->type);
    /* The GEP index takes the operand's own width, as in global_load_vN. */
    const char* idx_ty = rocke_ll_llvm_type(L, idx->type);
    const char* gep = rocke_ll_fresh(L, "gep");
    const int64_t align = ll_scalar_global_align(op, 1);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, %s %s, %s %s",
                   gep,
                   elem_ty,
                   ptr_ty,
                   rocke_ll_operand(L, ptr),
                   idx_ty,
                   rocke_ll_operand(L, idx));
    rocke_ll_emitf(
        L, "  %s = load %s, %s %s, align %lld", ll_res(op), elem_ty, ptr_ty, gep, (long long)align);
}

static void op_memref_global_store(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* val = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "store_f16", ptr, "ptr");
    const char* gep = rocke_ll_fresh(L, "gep");
    const int64_t align = ll_scalar_global_align(op, 2);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds half, ptr addrspace(1) %s, i32 %s",
                   gep,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_operand(L, idx));
    rocke_ll_emitf(L,
                   "  store half %s, ptr addrspace(1) %s, align %lld",
                   rocke_ll_operand(L, val),
                   gep,
                   (long long)align);
}

/* ir._FENCE_SCOPES / _FENCE_ORDERINGS / _FLAG_STORE_ORDERINGS / _FLAG_WAIT_PREDS. */
static const char* const k_ll_sync_scopes[] = {"workgroup", "agent", "system", NULL};
static const char* const k_ll_fence_orderings[]
    = {"acquire", "release", "acq_rel", "seq_cst", NULL};
static const char* const k_ll_flag_store_orderings[] = {"monotonic", "release", "seq_cst", NULL};
static const char* const k_ll_flag_wait_preds[] = {"eq", "sge", NULL};

static const char* ll_sync_attr(rocke_lower_t* L,
                                const rocke_op_t* op,
                                const char* key,
                                const char* const* allowed);

static void op_memref_global_store_typed(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* val = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "global_store", ptr, "ptr");
    const char* idx_name = (idx->type && idx->type->name) ? idx->type->name : "";
    if(strcmp(idx_name, "i32") != 0)
    {
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "memref.global_store_typed: index must be i32, got %s", idx_name);
        return;
    }
    const char* elem_ty = rocke_ll_llvm_type(L, val->type);
    const char* gep = rocke_ll_fresh(L, "gep");
    const int64_t align = ll_scalar_global_align(op, 1);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(1) %s, i32 %s",
                   gep,
                   elem_ty,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_operand(L, idx));
    if(rocke_attr_get(&op->attrs, "ordering"))
    {
        char ord_err[256];
        if(const char* error = rocke_i_global_store_ordering_error(op, ord_err, sizeof ord_err))
        {
            rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", error);
            return;
        }
        const char* ordering = ll_sync_attr(L, op, "ordering", k_ll_flag_store_orderings);
        rocke_ll_emitf(L,
                       "  store atomic %s %s, ptr addrspace(1) %s %s, align %lld",
                       elem_ty,
                       rocke_ll_operand(L, val),
                       gep,
                       ordering,
                       (long long)align);
    }
    else
    {
        rocke_ll_emitf(L,
                       "  store %s %s, ptr addrspace(1) %s, align %lld",
                       elem_ty,
                       rocke_ll_operand(L, val),
                       gep,
                       (long long)align);
    }
}

/* Python ir._sync_attr: the lowerer may run on unverified IR, so a missing or
 * unknown scope / ordering is rejected rather than defaulted or rendered into
 * invalid IR. */
static const char* ll_sync_attr(rocke_lower_t* L,
                                const rocke_op_t* op,
                                const char* key,
                                const char* const* allowed)
{
    const char* s = rocke_attr_get_str(&op->attrs, key);
    if(!s)
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "%s: %s attribute missing or not a string", op->name, key);
    for(const char* const* a = allowed; *a; ++a)
        if(strcmp(s, *a) == 0)
            return s;
    rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s: unknown %s '%s'", op->name, key, s);
}

/* Python _llvm_syncscope: "system" is LLVM's default scope (no clause). */
static const char* ll_syncscope(rocke_lower_t* L, const char* scope)
{
    if(strcmp(scope, "system") == 0)
        return "";
    return rocke_arena_printf(&L->arena, " syncscope(\"%s\")", scope);
}

/* Python _op_memref_fence. */
static void op_memref_fence(rocke_lower_t* L, const rocke_op_t* op)
{
    const char* scope = ll_sync_attr(L, op, "scope", k_ll_sync_scopes);
    const char* ordering = ll_sync_attr(L, op, "ordering", k_ll_fence_orderings);
    rocke_ll_emitf(L, "  fence%s %s", ll_syncscope(L, scope), ordering);
}

/* Python _op_memref_global_flag_store. */
static void op_memref_global_flag_store(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 3)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "memref.global_flag_store expects three operands");
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* val = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "global_flag_store", ptr, "ptr");
    const char* scope = ll_sync_attr(L, op, "scope", k_ll_sync_scopes);
    const char* ordering = ll_sync_attr(L, op, "ordering", k_ll_flag_store_orderings);
    const char* gep = rocke_ll_fresh(L, "gep");
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds i32, ptr addrspace(1) %s, i32 %s",
                   gep,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_operand(L, idx));
    rocke_ll_emitf(L,
                   "  store atomic i32 %s, ptr addrspace(1) %s%s %s, align 4",
                   rocke_ll_operand(L, val),
                   gep,
                   ll_syncscope(L, scope),
                   ordering);
}

/* Python _op_memref_global_flag_wait_eq: a self-contained spin loop around an
 * acquire atomic load; the fall-through block becomes current. */
static void op_memref_global_flag_wait_eq(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 3)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "memref.global_flag_wait_eq expects three operands");
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* expect = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "global_flag_wait_eq", ptr, "ptr");
    const char* scope = ll_sync_attr(L, op, "scope", k_ll_sync_scopes);
    const char* gep = rocke_ll_fresh(L, "gep");
    rocke_ll_block_t* cur = rocke_ll_current(L);
    rocke_ll_block_t* spin;
    rocke_ll_block_t* done;
    const char* val;
    const char* hit;
    rocke_ll_block_emitf(L,
                         cur,
                         "  %s = getelementptr inbounds i32, ptr addrspace(1) %s, i32 %s",
                         gep,
                         rocke_ll_operand(L, ptr),
                         rocke_ll_operand(L, idx));
    spin = rocke_ll_new_block(L, "flag.wait");
    if(!cur || !spin)
        return;
    rocke_ll_block_emitf(L, cur, "  br label %%%s", spin->label);
    cur->terminated = true;
    val = rocke_ll_fresh(L, "flag");
    hit = rocke_ll_fresh(L, "flag.hit");
    rocke_ll_block_emitf(L,
                         spin,
                         "  %s = load atomic i32, ptr addrspace(1) %s%s acquire, align 4",
                         val,
                         gep,
                         ll_syncscope(L, scope));
    const char* pred = rocke_attr_get(&op->attrs, "pred")
                           ? ll_sync_attr(L, op, "pred", k_ll_flag_wait_preds)
                           : "eq";
    rocke_ll_block_emitf(
        L, spin, "  %s = icmp %s i32 %s, %s", hit, pred, val, rocke_ll_operand(L, expect));
    done = rocke_ll_new_block(L, "flag.done");
    if(!done)
        return;
    rocke_ll_block_emitf(
        L, spin, "  br i1 %s, label %%%s, label %%%s", hit, done->label, spin->label);
    spin->terminated = true;
}

/* Python _op_memref_global_flag_wait_u64: 64-bit unsigned-ge acquire spin loop. */
static void op_memref_global_flag_wait_u64(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 3)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "memref.global_flag_wait_u64 expects three operands");
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* expect = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "global_flag_wait_u64", ptr, "ptr");
    const char* scope = ll_sync_attr(L, op, "scope", k_ll_sync_scopes);
    const char* gep = rocke_ll_fresh(L, "gep");
    rocke_ll_block_t* cur = rocke_ll_current(L);
    rocke_ll_block_t* spin;
    rocke_ll_block_t* done;
    const char* val;
    const char* hit;
    rocke_ll_block_emitf(L,
                         cur,
                         "  %s = getelementptr inbounds i64, ptr addrspace(1) %s, i32 %s",
                         gep,
                         rocke_ll_operand(L, ptr),
                         rocke_ll_operand(L, idx));
    spin = rocke_ll_new_block(L, "flag.wait");
    if(!cur || !spin)
        return;
    rocke_ll_block_emitf(L, cur, "  br label %%%s", spin->label);
    cur->terminated = true;
    val = rocke_ll_fresh(L, "flag");
    hit = rocke_ll_fresh(L, "flag.hit");
    rocke_ll_block_emitf(L,
                         spin,
                         "  %s = load atomic i64, ptr addrspace(1) %s%s acquire, align 8",
                         val,
                         gep,
                         ll_syncscope(L, scope));
    rocke_ll_block_emitf(
        L, spin, "  %s = icmp uge i64 %s, %s", hit, val, rocke_ll_operand(L, expect));
    done = rocke_ll_new_block(L, "flag.done");
    if(!done)
        return;
    rocke_ll_block_emitf(
        L, spin, "  br i1 %s, label %%%s, label %%%s", hit, done->label, spin->label);
    spin->terminated = true;
}

static void ll_require_comm_provider(rocke_lower_t* L, const rocke_op_t* op)
{
    char err[256];
    if(const char* error = rocke_i_comm_op_error(op, err, sizeof err))
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", error);
}

/* Python _op_comm_put. */
static void op_comm_put(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 8 || op->num_results != 0)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "comm.put expects 8 operands and 0 results");
    ll_require_comm_provider(L, op);
    const rocke_attr_value_t* rs_attr = rocke_attr_get(&op->attrs, "remote_signal");
    if(rs_attr && rs_attr->kind != ROCKE_ATTR_BOOL)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "comm.put remote_signal attr must be bool");
    const bool rsig = rocke_attr_get_bool(&op->attrs, "remote_signal", false);
    const char* dc = rocke_ll_operand(L, op->operands[0]);
    const char* peer = rocke_ll_operand(L, op->operands[1]);
    const char* dw = rocke_ll_operand(L, op->operands[2]);
    const char* doff = rocke_ll_operand(L, op->operands[3]);
    const char* sw = rocke_ll_operand(L, op->operands[4]);
    const char* soff = rocke_ll_operand(L, op->operands[5]);
    const char* size = rocke_ll_operand(L, op->operands[6]);
    const char* queue = rocke_ll_operand(L, op->operands[7]);
    rocke_ll_need_dynamic(L, "cco_lsa_ptr", "declare i64 @cco_lsa_ptr(i64, i32, i64)");
    rocke_ll_need_dynamic(L, "cco_local_ptr", "declare i64 @cco_local_ptr(i64, i64)");
    if(rsig)
    {
        rocke_ll_need_dynamic(
            L,
            "cco_sdma_put_ptr_rsig__thread",
            "declare i32 @cco_sdma_put_ptr_rsig__thread(i64, i32, i64, i64, i64, i32)");
    }
    else
    {
        rocke_ll_need_dynamic(
            L,
            "cco_sdma_put_ptr__thread",
            "declare i32 @cco_sdma_put_ptr__thread(i64, i32, i64, i64, i64, i32, i32)");
    }
    const char* dst = rocke_ll_fresh(L, "sdma_destination");
    const char* src = rocke_ll_fresh(L, "sdma_source");
    rocke_ll_emitf(L, "  %s = call i64 @cco_lsa_ptr(i64 %s, i32 %s, i64 %s)", dst, dw, peer, doff);
    rocke_ll_emitf(L, "  %s = call i64 @cco_local_ptr(i64 %s, i64 %s)", src, sw, soff);
    if(rsig)
    {
        rocke_ll_emitf(
            L,
            "  call i32 @cco_sdma_put_ptr_rsig__thread(i64 %s, i32 %s, i64 %s, i64 %s, i64 %s, "
            "i32 %s)",
            dc,
            peer,
            dst,
            src,
            size,
            queue);
    }
    else
    {
        rocke_ll_emitf(
            L,
            "  call i32 @cco_sdma_put_ptr__thread(i64 %s, i32 %s, i64 %s, i64 %s, i64 %s, i32 %s, "
            "i32 0)",
            dc,
            peer,
            dst,
            src,
            size,
            queue);
    }
}

/* Python _op_comm_peer_ptr. */
static void op_comm_peer_ptr(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 3 || op->num_results != 1)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "comm.peer_ptr expects 3 operands and 1 result");
    ll_require_comm_provider(L, op);
    const char* window = rocke_ll_operand(L, op->operands[0]);
    const char* peer = rocke_ll_operand(L, op->operands[1]);
    const char* offset = rocke_ll_operand(L, op->operands[2]);
    rocke_ll_need_dynamic(L, "cco_lsa_ptr", "declare i64 @cco_lsa_ptr(i64, i32, i64)");
    const char* address = rocke_ll_fresh(L, "peer_address");
    rocke_ll_emitf(
        L, "  %s = call i64 @cco_lsa_ptr(i64 %s, i32 %s, i64 %s)", address, window, peer, offset);
    rocke_ll_emitf(L, "  %s = inttoptr i64 %s to ptr addrspace(1)", op->results[0]->name, address);
}

/* Python _op_comm_local_ptr. */
static void op_comm_local_ptr(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 2 || op->num_results != 1)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "comm.local_ptr expects 2 operands and 1 result");
    ll_require_comm_provider(L, op);
    const char* window = rocke_ll_operand(L, op->operands[0]);
    const char* offset = rocke_ll_operand(L, op->operands[1]);
    rocke_ll_need_dynamic(L, "cco_local_ptr", "declare i64 @cco_local_ptr(i64, i64)");
    const char* address = rocke_ll_fresh(L, "local_address");
    rocke_ll_emitf(L, "  %s = call i64 @cco_local_ptr(i64 %s, i64 %s)", address, window, offset);
    rocke_ll_emitf(L, "  %s = inttoptr i64 %s to ptr addrspace(1)", op->results[0]->name, address);
}

/* Python _op_comm_quiet. */
static void op_comm_quiet(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 3 || op->num_results != 0)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "comm.quiet expects 3 operands and 0 results");
    ll_require_comm_provider(L, op);
    const char* dc = rocke_ll_operand(L, op->operands[0]);
    const char* peer = rocke_ll_operand(L, op->operands[1]);
    const char* queue = rocke_ll_operand(L, op->operands[2]);
    rocke_ll_need_dynamic(
        L, "cco_sdma_quiet_queue", "declare i32 @cco_sdma_quiet_queue(i64, i32, i32)");
    rocke_ll_emitf(L, "  call i32 @cco_sdma_quiet_queue(i64 %s, i32 %s, i32 %s)", dc, peer, queue);
}

/* Python _op_comm_wait_signal. */
static void op_comm_wait_signal(rocke_lower_t* L, const rocke_op_t* op)
{
    if(op->num_operands != 4 || op->num_results != 0)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "comm.wait_signal expects 4 operands and 0 results");
    ll_require_comm_provider(L, op);
    const char* dc = rocke_ll_operand(L, op->operands[0]);
    const char* src_peer = rocke_ll_operand(L, op->operands[1]);
    const char* queue = rocke_ll_operand(L, op->operands[2]);
    const char* expected = rocke_ll_operand(L, op->operands[3]);
    rocke_ll_need_dynamic(
        L, "cco_sdma_wait_signal", "declare i32 @cco_sdma_wait_signal(i64, i32, i32, i64)");
    rocke_ll_emitf(L,
                   "  call i32 @cco_sdma_wait_signal(i64 %s, i32 %s, i32 %s, i64 %s)",
                   dc,
                   src_peer,
                   queue,
                   expected);
}

static void op_memref_global_atomic_add(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* val = op->operands[2];
    const char* elem_ty = rocke_ll_llvm_type(L, val->type);
    const char* gep = rocke_ll_fresh(L, "gep");
    const char* ordering;
    bool is_f32;
    const char* rmw_op;
    const char* md = "";
    rocke_ll_require_global_header_ptr(L, "global_atomic_add", ptr, "ptr");
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(1) %s, i32 %s",
                   gep,
                   elem_ty,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_operand(L, idx));
    ordering = ll_attr_str(op, "ordering", "monotonic");
    is_f32 = (val->type->name && strcmp(val->type->name, "f32") == 0);
    rmw_op = is_f32 ? "fadd" : "add";
    if(is_f32)
    {
        L->needs_fp_atomic_md = true;
        md = ", !amdgpu.no.fine.grained.memory !1"
             ", !amdgpu.no.remote.memory !1"
             ", !amdgpu.ignore.denormal.mode !1";
    }
    rocke_ll_emitf(L,
                   "  %s = atomicrmw %s ptr addrspace(1) %s, %s %s %s%s",
                   ll_res(op),
                   rmw_op,
                   gep,
                   elem_ty,
                   rocke_ll_operand(L, val),
                   ordering,
                   md);
}

static void op_memref_global_atomic_add_f32(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* val = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "global_atomic_add_f32", ptr, "ptr");
    const char* gep = rocke_ll_fresh(L, "gep");
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds float, ptr addrspace(1) %s, i32 %s",
                   gep,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_operand(L, idx));
    /* Python: tmp = self._fresh("a"); the atomicrmw result goes to this fresh
     * local, NOT to op.result (this op has no result -- has_result == false).
     * Capture the fresh name and use it (using ll_res here would deref a NULL
     * results[0] and crash). */
    const char* tmp = rocke_ll_fresh(L, "a");
    L->needs_fp_atomic_md = true;
    rocke_ll_emitf(L,
                   "  %s = atomicrmw fadd ptr addrspace(1) %s, "
                   "float %s syncscope(\"agent\") monotonic, align 4"
                   ", !amdgpu.no.fine.grained.memory !1"
                   ", !amdgpu.no.remote.memory !1"
                   ", !amdgpu.ignore.denormal.mode !1",
                   tmp,
                   gep,
                   rocke_ll_operand(L, val));
}

/* Mirror of Python _lower_pk_atomic_add: lower a packed (bf16 or fp16)
 * atomic add via a generic atomicrmw fadd <2 x elem_llvm_type>. Neither
 * llvm.amdgcn.global.atomic.fadd.v2bf16 (doesn't exist in shipping ROCm
 * LLVM) nor the legacy v2f16 intrinsic (auto-upgraded to an agent-scope
 * seq_cst atomicrmw that fences every atomic with an L2 writeback and
 * invalidate) is used; the AMDGPU backend instead selects the native
 * global_atomic_pk_add_* HW instruction from a generic atomicrmw under the
 * fine/remote-memory model metadata, honouring the op's ordering attribute.
 * GEP uses the idx operand's own width (idx may be i64 after the wide
 * C-scatter address fix).
 *
 * scope is NULL for no syncscope clause (LLVM's default, system scope) or
 * "agent" to pin the GPU-agent scope the HIP engine's
 * __builtin_amdgcn_global_atomic_fadd_v2* builtins already compile to, so
 * both engines agree on ISA. The split-K reduction buffer is device-local
 * HBM, so agent -- not system -- is the right scope for a single-GPU
 * kernel; it is pinned explicitly so a future default change can't widen
 * it again. */
static void lower_pk_atomic_add(rocke_lower_t* L,
                                const rocke_op_t* op,
                                const char* elem_llvm_type,
                                const char* scope,
                                const char* op_name)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* val = op->operands[2];
    const char* idx_ty = rocke_ll_llvm_type(L, idx->type);
    const char* gep = rocke_ll_fresh(L, "gep");
    const char* ordering = ll_attr_str(op, "ordering", "monotonic");
    rocke_ll_require_global_header_ptr(L, op_name, ptr, "ptr");
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(1) %s, %s %s",
                   gep,
                   elem_llvm_type,
                   rocke_ll_operand(L, ptr),
                   idx_ty,
                   rocke_ll_operand(L, idx));
    L->needs_fp_atomic_md = true;
    const char* sync
        = (scope != NULL && strcmp(scope, "agent") == 0) ? " syncscope(\"agent\")" : "";
    rocke_ll_emitf(L,
                   "  %s = atomicrmw fadd ptr addrspace(1) %s, <2 x %s> %s%s %s"
                   ", !amdgpu.no.fine.grained.memory !1"
                   ", !amdgpu.no.remote.memory !1"
                   ", !amdgpu.ignore.denormal.mode !1",
                   ll_res(op),
                   gep,
                   elem_llvm_type,
                   rocke_ll_operand(L, val),
                   sync,
                   ordering);
}

static void op_memref_global_atomic_add_pk_bf16(rocke_lower_t* L, const rocke_op_t* op)
{
    lower_pk_atomic_add(L, op, "bfloat", NULL, "global_atomic_add_pk_bf16");
}

static void op_memref_global_atomic_add_pk_f16(rocke_lower_t* L, const rocke_op_t* op)
{
    lower_pk_atomic_add(L, op, "half", "agent", "global_atomic_add_pk_f16");
}

/* Python STREAMING_ARCHS (rocke/core/ir.py): the targets whose STREAMING
 * lowering is validated. Other admitted targets map !nontemporal to different
 * cache bits or are unverified, so the hint is rejected there. */
static bool ll_streaming_arch(const char* gfx)
{
    return gfx && (strcmp(gfx, "gfx942") == 0 || strcmp(gfx, "gfx950") == 0);
}

/* Python _Lowerer._nontemporal_md: ", !nontemporal !5" when the op carries
 * nontemporal=True, "" when the attr is absent/false. A non-bool attr is
 * rejected rather than coerced, and so is a streaming op on a target outside
 * gfx942 / gfx950. */
static const char* ll_nontemporal_md(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_attr_value_t* v = rocke_attr_get(&op->attrs, "nontemporal");
    if(!v)
        return "";
    if(v->kind != ROCKE_ATTR_BOOL)
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s: nontemporal attr must be a bool",
                      rocke_opcode_name(op->opcode));
    if(!v->u.b)
        return "";
    const char* gfx = L->backend ? L->backend->gfx : nullptr;
    if(!ll_streaming_arch(gfx))
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s: temporal_hint STREAMING requires gfx942 or gfx950, got %s",
                      rocke_opcode_name(op->opcode),
                      gfx ? gfx : "(unknown)");
    L->needs_nontemporal_md = true;
    return ", !nontemporal !5";
}

static void op_memref_global_load_vN(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const char* ptr_ty = ll_global_load_ptr_type(L, "global_load_vN", ptr);
    int64_t vec = ll_attr_int(op, "vec", 0);
    const char* elem_ty = rocke_ll_llvm_type(L, op->results[0]->type->elem);
    const char* idx_ty = rocke_ll_llvm_type(L, idx->type);
    const char* gep = rocke_ll_fresh(L, "gep");
    int64_t align;
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, %s %s, %s %s",
                   gep,
                   elem_ty,
                   ptr_ty,
                   rocke_ll_operand(L, ptr),
                   idx_ty,
                   rocke_ll_operand(L, idx));
    align = rocke_i_claimed_align(op, vec, rocke_i_elem_of(op->results[0]->type));
    rocke_ll_emitf(L,
                   "  %s = load <%lld x %s>, %s %s, align %lld%s",
                   ll_res(op),
                   (long long)vec,
                   elem_ty,
                   ptr_ty,
                   gep,
                   (long long)align,
                   ll_nontemporal_md(L, op));
}

static void op_memref_global_store_vN(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* idx = op->operands[1];
    const rocke_value_t* val = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "global_store_vN", ptr, "ptr");
    int64_t vec = ll_attr_int(op, "vec", 0);
    const char* gep = rocke_ll_fresh(L, "gep");
    const char* elem_ty = ll_is_vec(val->type) ? rocke_ll_llvm_type(L, val->type->elem)
                                               : rocke_ll_llvm_type(L, val->type);
    const int64_t align = rocke_i_claimed_align(op, vec, rocke_i_elem_of(val->type));
    const char* ty = rocke_ll_llvm_type(L, val->type);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(1) %s, i32 %s",
                   gep,
                   elem_ty,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_operand(L, idx));
    rocke_ll_emitf(L,
                   "  store %s %s, ptr addrspace(1) %s, align %lld%s",
                   ty,
                   rocke_ll_operand(L, val),
                   gep,
                   (long long)align,
                   ll_nontemporal_md(L, op));
}

static void op_memref_cooperative_global_store(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* addrs = op->operands[1];
    const rocke_value_t* values = op->operands[2];
    int64_t n = ll_attr_int(op, "vec", 0);
    const char* elem_ty;
    const char* addr_elem_ty;
    const char* addrs_ty;
    const char* values_ty;
    int64_t i;
    rocke_ll_require_global_header_ptr(L, "cooperative_global_store", ptr, "ptr");
    if(!ll_is_vec(values->type))
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "cooperative_global_store requires vector values");
    }
    elem_ty = rocke_ll_llvm_type(L, values->type->elem);
    addr_elem_ty = ll_is_vec(addrs->type) ? rocke_ll_llvm_type(L, addrs->type->elem) : "i32";
    addrs_ty = rocke_ll_llvm_type(L, addrs->type);
    values_ty = rocke_ll_llvm_type(L, values->type);
    for(i = 0; i < n; i++)
    {
        const char* ai
            = rocke_ll_fresh(L, rocke_arena_printf(&L->arena, "coop_a%lld", (long long)i));
        const char* vi
            = rocke_ll_fresh(L, rocke_arena_printf(&L->arena, "coop_v%lld", (long long)i));
        const char* gep;
        rocke_ll_emitf(L,
                       "  %s = extractelement %s %s, i32 %lld",
                       ai,
                       addrs_ty,
                       rocke_ll_operand(L, addrs),
                       (long long)i);
        rocke_ll_emitf(L,
                       "  %s = extractelement %s %s, i32 %lld",
                       vi,
                       values_ty,
                       rocke_ll_operand(L, values),
                       (long long)i);
        gep = rocke_ll_fresh(L, rocke_arena_printf(&L->arena, "coop_gep%lld", (long long)i));
        rocke_ll_emitf(L,
                       "  %s = getelementptr inbounds %s, ptr addrspace(1) %s, %s %s",
                       gep,
                       elem_ty,
                       rocke_ll_operand(L, ptr),
                       addr_elem_ty,
                       ai);
        rocke_ll_emitf(L, "  store %s %s, ptr addrspace(1) %s, align 4", elem_ty, vi, gep);
    }
}

/* ====================================================================== */
/* tile.* smem (LDS) stores / loads / atomics                             */
/* ====================================================================== */

static void op_tile_smem_store(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* smem = op->operands[0];
    const rocke_value_t* value = op->operands[op->num_operands - 1];
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* gep = rocke_ll_fresh(L, "gep");
    const char* gidx = ll_smem_gidx(L, op, 1, op->num_operands - 1);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    int align = rocke_ll_lds_access_align(op);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, %s",
                   gep,
                   agg_ty,
                   base_ptr,
                   gidx);
    rocke_ll_emitf(L,
                   "  store %s %s, ptr addrspace(3) %s, align %d",
                   rocke_ll_llvm_type(L, value->type),
                   rocke_ll_operand(L, value),
                   gep,
                   align);
}

static void op_tile_lds_atomic_add(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* smem = op->operands[0];
    const rocke_value_t* val = op->operands[op->num_operands - 1];
    const char* elem_ty = rocke_ll_llvm_type(L, val->type);
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    const char* gep = rocke_ll_fresh(L, "gep");
    const char* gidx = ll_smem_gidx(L, op, 1, op->num_operands - 1);
    const char* ordering = ll_attr_str(op, "ordering", "monotonic");
    const char* rmw_op = (val->type->name && strcmp(val->type->name, "f32") == 0) ? "fadd" : "add";
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, %s",
                   gep,
                   agg_ty,
                   base_ptr,
                   gidx);
    rocke_ll_emitf(L,
                   "  %s = atomicrmw %s ptr addrspace(3) %s, %s %s %s",
                   ll_res(op),
                   rmw_op,
                   gep,
                   elem_ty,
                   rocke_ll_operand(L, val),
                   ordering);
}

static void op_tile_smem_store_vN(rocke_lower_t* L, const rocke_op_t* op)
{
    char lanes_error[ROCKE_ERR_MSG_CAP];
    if(const char* error = rocke_i_smem_store_vN_op_error(op, lanes_error, sizeof lanes_error))
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", error);
        return;
    }
    const rocke_value_t* smem = op->operands[0];
    const rocke_value_t* value = op->operands[op->num_operands - 1];
    int64_t vec = ll_attr_int(op, "vec", 0);
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    const char* gep = rocke_ll_fresh(L, "gep");
    const char* gidx = ll_smem_gidx(L, op, 1, op->num_operands - 1);
    const char* elem_ty = rocke_ll_llvm_type(L, value->type->elem);
    int64_t align = rocke_ll_lds_access_align(op);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, %s",
                   gep,
                   agg_ty,
                   base_ptr,
                   gidx);
    rocke_ll_emitf(L,
                   "  store <%lld x %s> %s, ptr addrspace(3) %s, align %lld%s",
                   (long long)vec,
                   elem_ty,
                   rocke_ll_operand(L, value),
                   gep,
                   (long long)align,
                   rocke_ll_lds_aa_suffix(L, gname));
}

static void op_tile_smem_load_v4(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* smem = op->operands[0];
    const rocke_value_t* row = op->operands[1];
    const rocke_value_t* col = op->operands[2];
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    const char* base = rocke_ll_fresh(L, "smem.base");
    const char* elems[4];
    const char* prev;
    int i;
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, "
                   "i32 0, i32 %s, i32 %s",
                   base,
                   agg_ty,
                   base_ptr,
                   rocke_ll_operand(L, row),
                   rocke_ll_operand(L, col));
    for(i = 0; i < 4; i++)
    {
        const char* ep = rocke_ll_fresh(L, "smem.ep");
        const char* ld;
        rocke_ll_emitf(
            L, "  %s = getelementptr inbounds half, ptr addrspace(3) %s, i32 %d", ep, base, i);
        ld = rocke_ll_fresh(L, "smem.ld");
        rocke_ll_emitf(L,
                       "  %s = load half, ptr addrspace(3) %s, align %d",
                       ld,
                       ep,
                       rocke_ll_lds_access_align(op));
        elems[i] = ld;
    }
    prev = "undef";
    for(i = 0; i < 4; i++)
    {
        const char* tmp = (i == 3) ? ll_res(op) : rocke_ll_fresh(L, "vec");
        rocke_ll_emitf(
            L, "  %s = insertelement <4 x half> %s, half %s, i32 %d", tmp, prev, elems[i], i);
        prev = tmp;
    }
}

static void op_tile_smem_load_vN(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* smem = op->operands[0];
    int64_t vec = ll_attr_int(op, "vec", 0);
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    const char* base = rocke_ll_fresh(L, "smem.base");
    const char* idx_strs = ll_smem_gidx(L, op, 1, op->num_operands);
    const char* elem_ty = rocke_ll_llvm_type(L, op->results[0]->type->elem);
    /* The vector alignment, bounded by what every row start of a padded tile
     * guarantees (96-bit widths claim only element alignment). */
    int64_t align = rocke_ll_lds_access_align(op);
    /* gfx1250: vec==8 loads are marked volatile to block the WMMA-aware backend
     * pass from substituting ds_load_tr16_b128 (transposed) for the plain
     * sequential ds_read_b128. Mirrors Python _op_tile_smem_load_vN lines
     * 2726-2730: volatile = "volatile " if vec==8 and backend.blocks_ds_load_tr16. */
    const char* volatile_kw
        = (vec == 8 && L->backend && L->backend->blocks_ds_load_tr16) ? "volatile " : "";
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, %s",
                   base,
                   agg_ty,
                   base_ptr,
                   idx_strs);
    if(vec == 1)
    {
        const char* scalar = rocke_ll_fresh(L, "smem.s");
        rocke_ll_emitf(L,
                       "  %s = load %s%s, ptr addrspace(3) %s, align %lld%s",
                       scalar,
                       volatile_kw,
                       elem_ty,
                       base,
                       (long long)align,
                       rocke_ll_lds_aa_suffix(L, gname));
        rocke_ll_emitf(L,
                       "  %s = insertelement <1 x %s> undef, %s %s, i32 0",
                       ll_res(op),
                       elem_ty,
                       elem_ty,
                       scalar);
    }
    else
    {
        rocke_ll_emitf(L,
                       "  %s = load %s<%lld x %s>, ptr addrspace(3) %s, align %lld%s",
                       ll_res(op),
                       volatile_kw,
                       (long long)vec,
                       elem_ty,
                       base,
                       (long long)align,
                       rocke_ll_lds_aa_suffix(L, gname));
    }
}

static void op_tile_smem_store_distributed(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* smem = op->operands[0];
    const rocke_value_t* values = op->operands[1];
    int n = ll_is_vec(values->type) ? values->type->count : 1;
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    const char* elem_ty = ll_is_vec(values->type) ? rocke_ll_llvm_type(L, values->type->elem)
                                                  : rocke_ll_llvm_type(L, values->type);
    const char* values_ty = rocke_ll_llvm_type(L, values->type);
    int i;
    for(i = 0; i < n; i++)
    {
        const char* ev = rocke_ll_fresh(L, rocke_arena_printf(&L->arena, "sd_e%d", i));
        const char* gep = rocke_ll_fresh(L, rocke_arena_printf(&L->arena, "sd_gep%d", i));
        rocke_ll_emitf(L,
                       "  %s = extractelement %s %s, i32 %d",
                       ev,
                       values_ty,
                       rocke_ll_operand(L, values),
                       i);
        rocke_ll_emitf(L,
                       "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, i32 0, i32 %d",
                       gep,
                       agg_ty,
                       base_ptr,
                       i);
        rocke_ll_emitf(L,
                       "  store %s %s, ptr addrspace(3) %s, align %d",
                       elem_ty,
                       ev,
                       gep,
                       rocke_ll_lds_access_align(op));
    }
}

static void op_tile_smem_store_vN_f32(rocke_lower_t* L, const rocke_op_t* op)
{
    char contract_error[ROCKE_ERR_MSG_CAP];
    const rocke_status_t contract_status
        = rocke_i_smem_store_vN_f32_op_error(op, contract_error, sizeof contract_error);
    if(contract_status != ROCKE_OK)
    {
        rocke_ll_fail(L, contract_status, "%s", contract_error);
        return;
    }
    const rocke_value_t* smem = op->operands[0];
    const rocke_value_t* value = op->operands[op->num_operands - 1];
    int64_t vec = ll_attr_int(op, "vec", 0);
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    const char* gep = rocke_ll_fresh(L, "gep");
    const char* gidx = ll_smem_gidx(L, op, 1, op->num_operands - 1);
    int64_t align = rocke_ll_lds_access_align(op);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, %s",
                   gep,
                   agg_ty,
                   base_ptr,
                   gidx);
    if(vec == 1)
    {
        if(ll_is_vec(value->type))
        {
            const char* ext = rocke_ll_fresh(L, "v1ext");
            rocke_ll_emitf(L,
                           "  %s = extractelement %s %s, i32 0",
                           ext,
                           rocke_ll_llvm_type(L, value->type),
                           rocke_ll_operand(L, value));
            rocke_ll_emitf(
                L, "  store float %s, ptr addrspace(3) %s, align %lld", ext, gep, (long long)align);
        }
        else
        {
            rocke_ll_emitf(L,
                           "  store float %s, ptr addrspace(3) %s, align %lld",
                           rocke_ll_operand(L, value),
                           gep,
                           (long long)align);
        }
    }
    else
    {
        rocke_ll_emitf(L,
                       "  store <%lld x float> %s, ptr addrspace(3) %s, align %lld",
                       (long long)vec,
                       rocke_ll_operand(L, value),
                       gep,
                       (long long)align);
    }
}

static void op_tile_smem_load_vN_f32(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* smem = op->operands[0];
    int64_t vec = ll_attr_int(op, "vec", 0);
    const rocke_type_t* stype = NULL;
    const char* gname = rocke_ll_smem_global_name(L, smem, &stype);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    const char* agg_ty = rocke_ll_smem_storage_type(L, stype);
    const char* base = rocke_ll_fresh(L, "smem.base");
    const char* idx_strs = ll_smem_gidx(L, op, 1, op->num_operands);
    int64_t align = rocke_ll_lds_access_align(op);
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, %s",
                   base,
                   agg_ty,
                   base_ptr,
                   idx_strs);
    if(vec == 1)
    {
        const char* scalar = rocke_ll_fresh(L, "smem.s");
        rocke_ll_emitf(L,
                       "  %s = load float, ptr addrspace(3) %s, align %lld",
                       scalar,
                       base,
                       (long long)align);
        rocke_ll_emitf(
            L, "  %s = insertelement <1 x float> undef, float %s, i32 0", ll_res(op), scalar);
    }
    else
    {
        rocke_ll_emitf(L,
                       "  %s = load <%lld x float>, ptr addrspace(3) %s, align %lld",
                       ll_res(op),
                       (long long)vec,
                       base,
                       (long long)align);
    }
}

/* ====================================================================== */
/* tile.* smem / global pointer arithmetic                                */
/* ====================================================================== */

static void op_tile_smem_addr_of(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* smem = op->operands[0];
    const rocke_type_t* stype = smem->type;
    const char* gname = rocke_ll_smem_global_name(L, smem, NULL);
    const char* base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    rocke_ll_lds_prov_set(L, op->results[0], gname);
    rocke_ll_emitf(L, "  %s = ptrtoint ptr addrspace(3) %s to i64", ll_res(op), base_ptr);
}

/* Mirrors lower_llvm._op_tile_global_addr_of: a GEP materialised as an i64.
 * Not `inbounds`: a clipped TDM fill can point past the allocation (early
 * refill's second prologue fill with K < tile_k), and an inbounds GEP past the
 * object is poison that the mover's clipping cannot undo. */
static void op_tile_global_addr_of(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* index = op->operands[1];
    const char* elem_ty = rocke_ll_llvm_type(L, ptr->type->pointee);
    const char* gep = rocke_ll_fresh(L, "gaddr_gep");
    rocke_ll_emitf(L,
                   "  %s = getelementptr %s, ptr addrspace(1) %s, %s %s",
                   gep,
                   elem_ty,
                   rocke_ll_operand(L, ptr),
                   rocke_ll_llvm_type(L, index->type),
                   rocke_ll_operand(L, index));
    rocke_ll_emitf(L, "  %s = ptrtoint ptr addrspace(1) %s to i64", ll_res(op), gep);
}

static void op_tile_smem_ptr_add(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* base = op->operands[0];
    const rocke_value_t* off = op->operands[1];
    const char* prov = rocke_ll_lds_prov_get(L, base);
    if(prov)
        rocke_ll_lds_prov_set(L, op->results[0], prov);
    rocke_ll_emitf(L,
                   "  %s = add i64 %s, %s",
                   ll_res(op),
                   rocke_ll_operand(L, base),
                   rocke_ll_operand(L, off));
}

static void op_tile_global_ptr_add(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* off = op->operands[1];
    rocke_ll_require_global_header_ptr(L, "global_ptr_add", ptr, "ptr");
    const char* off_ty = rocke_ll_llvm_type(L, off->type);
    const char* off64;
    if(strcmp(off_ty, "i32") == 0)
    {
        off64 = rocke_ll_fresh(L, "goff64");
        rocke_ll_emitf(L, "  %s = zext i32 %s to i64", off64, rocke_ll_operand(L, off));
    }
    else if(strcmp(off_ty, "i64") == 0)
    {
        off64 = rocke_ll_operand(L, off);
    }
    else
    {
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "tile.global_ptr_add offset must be i32 or i64, got %s", off_ty);
    }
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds i8, ptr addrspace(1) %s, i64 %s",
                   ll_res(op),
                   rocke_ll_operand(L, ptr),
                   off64);
}

/* Python _op_tile_global_ptr_offset: no inbounds, the result may point outside
 * the allocation. */
static void op_tile_global_ptr_offset(rocke_lower_t* L, const rocke_op_t* op)
{
    char err[256];
    if(!rocke_ll_live(L))
        return;
    if(const char* error = rocke_i_global_ptr_offset_op_error(op, err, sizeof err))
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", error);
        return;
    }
    rocke_ll_require_global_header_ptr(L, "global_ptr_offset", op->operands[0], "ptr");
    rocke_ll_emitf(L,
                   "  %s = getelementptr i8, ptr addrspace(1) %s, i64 %s",
                   ll_res(op),
                   rocke_ll_operand(L, op->operands[0]),
                   rocke_ll_operand(L, op->operands[1]));
}

static void op_tile_global_ptr_to_i64(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr;
    char err[256];
    if(!rocke_ll_live(L))
        return;
    if(const char* error = rocke_i_global_ptr_to_i64_op_error(op, err, sizeof err))
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", error);
        return;
    }
    ptr = op->operands[0];
    rocke_ll_require_global_header_ptr(L, "global_ptr_to_i64", ptr, "ptr");
    rocke_ll_emitf(
        L, "  %s = ptrtoint ptr addrspace(1) %s to i64", ll_res(op), rocke_ll_operand(L, ptr));
}

/* ====================================================================== */
/* tile.* buffer resource descriptor + buffer load/store                  */
/* ====================================================================== */

static void op_tile_buffer_rsrc(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr = op->operands[0];
    const rocke_value_t* num_bytes = op->operands[1];
    const char* intrinsic;
    const char* nb_text;
    int word3;
    /* Python _op_tile_buffer_rsrc. The p1 overload names ptr addrspace(1), so
     * a constant-space parameter (ptr addrspace(4) in the header) is refused. */
    rocke_ll_require_global_header_ptr(L, "buffer_rsrc", ptr, "ptr");
    rocke_ll_need(L, "make.buffer.rsrc.p1");
    if(rocke_ll_flavor_is_modern(L->flavor))
    {
        const char* nb_ty = rocke_ll_llvm_type(L, num_bytes->type);
        const char* nb_arg;
        intrinsic = "llvm.amdgcn.make.buffer.rsrc.p8.p1";
        if(strcmp(nb_ty, "i64") == 0)
        {
            nb_arg = rocke_ll_operand(L, num_bytes);
        }
        else if(strcmp(nb_ty, "i32") == 0)
        {
            nb_arg = rocke_ll_fresh(L, "nb64");
            rocke_ll_emitf(L, "  %s = zext i32 %s to i64", nb_arg, rocke_ll_operand(L, num_bytes));
        }
        else
        {
            rocke_ll_fail(
                L, ROCKE_ERR_VALUE, "buffer_rsrc num_bytes must be i32 or i64, got %s", nb_ty);
        }
        nb_text = rocke_arena_printf(&L->arena, "i64 %s", nb_arg);
    }
    else
    {
        /* llvm20's intrinsic takes an i32 num_records; any other operand
         * printed as i32 would not match its own definition. */
        const char* nb_ty = rocke_ll_llvm_type(L, num_bytes->type);
        intrinsic = "llvm.amdgcn.make.buffer.rsrc.p1";
        if(strcmp(nb_ty, "i32") != 0)
        {
            rocke_ll_fail(
                L,
                ROCKE_ERR_VALUE,
                "buffer_rsrc num_bytes must be i32 at llvm20, got %s; the llvm20 "
                "make.buffer.rsrc takes an i32 num_records, so pass the byte count as i32",
                nb_ty);
        }
        nb_text = rocke_arena_printf(&L->arena, "i32 %s", rocke_ll_operand(L, num_bytes));
    }
    word3 = L->backend->buffer_rsrc_word3;
    rocke_ll_emitf(L,
                   "  %s = call ptr addrspace(8) @%s("
                   "ptr addrspace(1) %s, i16 0, %s, i32 %d)",
                   ll_res(op),
                   intrinsic,
                   rocke_ll_operand(L, ptr),
                   nb_text,
                   word3);
}

static void op_tile_buffer_load_vN_f16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    if(dwords == 1)
    {
        const char* tmp;
        rocke_ll_need(L, "raw.ptr.buffer.load.i32");
        tmp = rocke_ll_fresh(L, "bli32");
        rocke_ll_emitf(L,
                       "  %s = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32("
                       "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                       tmp,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset));
        rocke_ll_emitf(L, "  %s = bitcast i32 %s to <2 x half>", ll_res(op), tmp);
    }
    else
    {
        const char* intr
            = rocke_arena_printf(&L->arena, "raw.ptr.buffer.load.v%lldi32", (long long)dwords);
        const char* tmp;
        int64_t halves = dwords * 2;
        rocke_ll_need(L, intr);
        tmp = rocke_ll_fresh(L, rocke_arena_printf(&L->arena, "blv%lld", (long long)dwords));
        rocke_ll_emitf(L,
                       "  %s = call <%lld x i32> @llvm.amdgcn.raw.ptr.buffer.load.v%lldi32("
                       "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                       tmp,
                       (long long)dwords,
                       (long long)dwords,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset));
        rocke_ll_emitf(L,
                       "  %s = bitcast <%lld x i32> %s to <%lld x half>",
                       ll_res(op),
                       (long long)dwords,
                       tmp,
                       (long long)halves);
    }
}

/* Python _BufferAccessForm / _BUFFER_ACCESS_FORMS: the raw buffer intrinsic
 * form that moves one access of a given width. */
typedef struct
{
    int bytes;
    const char* suffix; /* raw.ptr.buffer.load.<suffix> */
    const char* llvm_type; /* the integer type the access is loaded or stored as */
    const char* load_hint; /* the name hint of the loaded integer */
} ll_buffer_access_form_t;

static const ll_buffer_access_form_t ll_buffer_access_forms[] = {
    {1, "i8", "i8", "bli8"},
    {2, "i16", "i16", "bli16"},
    {4, "i32", "i32", "bli32"},
    {8, "v2i32", "<2 x i32>", "blv2"},
    {16, "v4i32", "<4 x i32>", "blv4"},
};

/* The form of the access of the buffer load or store `op` (Python
 * _buffer_op_bytes, then _BUFFER_ACCESS_FORMS); fails the lowering with the
 * Python engine's text when `op` is not a valid buffer access. */
static const ll_buffer_access_form_t* ll_buffer_access_form(rocke_lower_t* L, const rocke_op_t* op)
{
    char err[ROCKE_ERR_MSG_CAP];
    const int nbytes = rocke_i_buffer_op_bytes(op, err, sizeof(err));
    if(nbytes == 0)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", err);
    for(const ll_buffer_access_form_t& form : ll_buffer_access_forms)
    {
        if(form.bytes == nbytes)
            return &form;
    }
    rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s: no buffer access form for %d bytes", op->name, nbytes);
}

/* Dtype-generic vectorised buffer load (Python _op_tile_buffer_load_vN): one
 * raw buffer load of the result's width, bitcast to the <n x elem> result. */
static void op_tile_buffer_load_vN(rocke_lower_t* L, const rocke_op_t* op)
{
    /* First: it checks the operand and result counts read below. */
    const ll_buffer_access_form_t* form = ll_buffer_access_form(L, op);
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_type_t* result_type = op->results[0]->type;
    const char* tmp;
    rocke_ll_need(L, rocke_arena_printf(&L->arena, "raw.ptr.buffer.load.%s", form->suffix));
    tmp = rocke_ll_fresh(L, form->load_hint);
    rocke_ll_emitf(L,
                   "  %s = call %s @llvm.amdgcn.raw.ptr.buffer.load.%s("
                   "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                   tmp,
                   form->llvm_type,
                   form->suffix,
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset));
    rocke_ll_emitf(L,
                   "  %s = bitcast %s %s to %s",
                   ll_res(op),
                   form->llvm_type,
                   tmp,
                   rocke_ll_llvm_type(L, result_type));
}

/* Dtype-generic vectorised buffer store (Python _op_tile_buffer_store_vN): the
 * value bitcast to one integer of its width and stored with the matching raw
 * buffer store. */
static void op_tile_buffer_store_vN(rocke_lower_t* L, const rocke_op_t* op)
{
    /* First: it checks the operand and result counts read below. */
    const ll_buffer_access_form_t* form = ll_buffer_access_form(L, op);
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    const char* bc;
    rocke_ll_need(L, rocke_arena_printf(&L->arena, "raw.ptr.buffer.store.%s", form->suffix));
    bc = rocke_ll_fresh(L, "bsbc");
    rocke_ll_emitf(L,
                   "  %s = bitcast %s %s to %s",
                   bc,
                   rocke_ll_llvm_type(L, val->type),
                   rocke_ll_operand(L, val),
                   form->llvm_type);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.raw.ptr.buffer.store.%s("
                   "%s %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                   form->suffix,
                   form->llvm_type,
                   bc,
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset));
}

static void op_tile_buffer_load_f16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const char* tmp;
    rocke_ll_need(L, "raw.ptr.buffer.load.i16");
    tmp = rocke_ll_fresh(L, "blu16");
    rocke_ll_emitf(L,
                   "  %s = call i16 @llvm.amdgcn.raw.ptr.buffer.load.i16("
                   "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                   tmp,
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset));
    rocke_ll_emitf(L, "  %s = bitcast i16 %s to half", ll_res(op), tmp);
}

/* Python _op_tile_buffer_load_f16_d16: a direct half-return D16 buffer load. */
static void op_tile_buffer_load_f16_d16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    rocke_ll_need(L, "raw.ptr.buffer.load.f16");
    rocke_ll_emitf(L,
                   "  %s = call half @llvm.amdgcn.raw.ptr.buffer.load.f16("
                   "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                   ll_res(op),
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset));
}

/* Python _op_tile_buffer_load: a dtype-generic scalar buffer load. 2-byte
 * types use the i16 intrinsic, 4-byte types the i32 one. */
static void op_tile_buffer_load(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const char* elem = ll_attr_str(op, "elem_type", "");
    const char* llvm_elem;
    const char* tmp;
    bool narrow;
    if(strcmp(elem, "f16") == 0)
        llvm_elem = "half";
    else if(strcmp(elem, "bf16") == 0)
        llvm_elem = "bfloat";
    else if(strcmp(elem, "f32") == 0)
        llvm_elem = "float";
    else if(strcmp(elem, "i32") == 0)
        llvm_elem = "i32";
    else
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "tile.buffer_load: unsupported elem_type '%s'", elem);
    }
    narrow = strcmp(elem, "f16") == 0 || strcmp(elem, "bf16") == 0;
    rocke_ll_need(L, narrow ? "raw.ptr.buffer.load.i16" : "raw.ptr.buffer.load.i32");
    tmp = rocke_ll_fresh(L, narrow ? "blu16" : "bli32");
    rocke_ll_emitf(L,
                   "  %s = call %s @llvm.amdgcn.raw.ptr.buffer.load.%s("
                   "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                   tmp,
                   narrow ? "i16" : "i32",
                   narrow ? "i16" : "i32",
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset));
    rocke_ll_emitf(
        L, "  %s = bitcast %s %s to %s", ll_res(op), narrow ? "i16" : "i32", tmp, llvm_elem);
}

static void op_tile_buffer_store_vN_f16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    int64_t halves = dwords * 2;
    if(dwords == 1)
    {
        const char* bc;
        rocke_ll_need(L, "raw.ptr.buffer.store.i32");
        bc = rocke_ll_fresh(L, "bsbc");
        rocke_ll_emitf(L, "  %s = bitcast <2 x half> %s to i32", bc, rocke_ll_operand(L, val));
        rocke_ll_emitf(L,
                       "  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
                       "i32 %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 %lld)",
                       bc,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset),
                       (long long)ll_attr_int(op, "cachepolicy", 0));
    }
    else
    {
        const char* intr
            = rocke_arena_printf(&L->arena, "raw.ptr.buffer.store.v%lldi32", (long long)dwords);
        const char* bc;
        rocke_ll_need(L, intr);
        bc = rocke_ll_fresh(L, "bsbc");
        rocke_ll_emitf(L,
                       "  %s = bitcast <%lld x half> %s to <%lld x i32>",
                       bc,
                       (long long)halves,
                       rocke_ll_operand(L, val),
                       (long long)dwords);
        rocke_ll_emitf(L,
                       "  call void @llvm.amdgcn.raw.ptr.buffer.store.v%lldi32("
                       "<%lld x i32> %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 %lld)",
                       (long long)dwords,
                       (long long)dwords,
                       bc,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset),
                       (long long)ll_attr_int(op, "cachepolicy", 0));
    }
}

static void op_tile_buffer_store_f16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    const char* bc;
    rocke_ll_need(L, "raw.ptr.buffer.store.i16");
    bc = rocke_ll_fresh(L, "bs1");
    rocke_ll_emitf(L, "  %s = bitcast half %s to i16", bc, rocke_ll_operand(L, val));
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.raw.ptr.buffer.store.i16("
                   "i16 %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 %lld)",
                   bc,
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset),
                   (long long)ll_attr_int(op, "cachepolicy", 0));
}

static void op_tile_buffer_load_bf16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const char* tmp;
    rocke_ll_need(L, "raw.ptr.buffer.load.i16");
    tmp = rocke_ll_fresh(L, "blu16bf16");
    rocke_ll_emitf(L,
                   "  %s = call i16 @llvm.amdgcn.raw.ptr.buffer.load.i16("
                   "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                   tmp,
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset));
    rocke_ll_emitf(L, "  %s = bitcast i16 %s to bfloat", ll_res(op), tmp);
}

static void op_tile_buffer_load_vN_bf16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    int64_t halves = dwords * 2;
    if(dwords == 1)
    {
        const char* tmp;
        rocke_ll_need(L, "raw.ptr.buffer.load.i32");
        tmp = rocke_ll_fresh(L, "bli32bf16");
        rocke_ll_emitf(L,
                       "  %s = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32("
                       "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                       tmp,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset));
        rocke_ll_emitf(L, "  %s = bitcast i32 %s to <2 x bfloat>", ll_res(op), tmp);
    }
    else
    {
        const char* intr
            = rocke_arena_printf(&L->arena, "raw.ptr.buffer.load.v%lldi32", (long long)dwords);
        const char* tmp;
        rocke_ll_need(L, intr);
        tmp = rocke_ll_fresh(L, rocke_arena_printf(&L->arena, "blv%lldbf16", (long long)dwords));
        rocke_ll_emitf(L,
                       "  %s = call <%lld x i32> @llvm.amdgcn.raw.ptr.buffer.load.v%lldi32("
                       "ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                       tmp,
                       (long long)dwords,
                       (long long)dwords,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset));
        rocke_ll_emitf(L,
                       "  %s = bitcast <%lld x i32> %s to <%lld x bfloat>",
                       ll_res(op),
                       (long long)dwords,
                       tmp,
                       (long long)halves);
    }
}

static void op_tile_buffer_store_bf16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    const char* bc;
    rocke_ll_need(L, "raw.ptr.buffer.store.i16");
    bc = rocke_ll_fresh(L, "bs1bf16");
    rocke_ll_emitf(L, "  %s = bitcast bfloat %s to i16", bc, rocke_ll_operand(L, val));
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.raw.ptr.buffer.store.i16("
                   "i16 %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 %lld)",
                   bc,
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset),
                   (long long)ll_attr_int(op, "cachepolicy", 0));
}

static void op_tile_buffer_store_vN_bf16(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    int64_t halves = dwords * 2;
    if(dwords == 1)
    {
        const char* bc;
        rocke_ll_need(L, "raw.ptr.buffer.store.i32");
        bc = rocke_ll_fresh(L, "bsbf16bc");
        rocke_ll_emitf(L, "  %s = bitcast <2 x bfloat> %s to i32", bc, rocke_ll_operand(L, val));
        rocke_ll_emitf(L,
                       "  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
                       "i32 %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 %lld)",
                       bc,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset),
                       (long long)ll_attr_int(op, "cachepolicy", 0));
    }
    else
    {
        const char* intr
            = rocke_arena_printf(&L->arena, "raw.ptr.buffer.store.v%lldi32", (long long)dwords);
        const char* bc;
        rocke_ll_need(L, intr);
        bc = rocke_ll_fresh(L, "bsbf16bc");
        rocke_ll_emitf(L,
                       "  %s = bitcast <%lld x bfloat> %s to <%lld x i32>",
                       bc,
                       (long long)halves,
                       rocke_ll_operand(L, val),
                       (long long)dwords);
        rocke_ll_emitf(L,
                       "  call void @llvm.amdgcn.raw.ptr.buffer.store.v%lldi32("
                       "<%lld x i32> %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 %lld)",
                       (long long)dwords,
                       (long long)dwords,
                       bc,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset),
                       (long long)ll_attr_int(op, "cachepolicy", 0));
    }
}

static void op_tile_buffer_store_f32(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    const char* bc;
    rocke_ll_need(L, "raw.ptr.buffer.store.i32");
    bc = rocke_ll_fresh(L, "bs1f32");
    rocke_ll_emitf(L, "  %s = bitcast float %s to i32", bc, rocke_ll_operand(L, val));
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
                   "i32 %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                   bc,
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset));
}

/* Python _op_tile_buffer_atomic_fadd_f32: the pre-add result is unused. The
 * cachepolicy attr must be an integer in 0..31; a missing, non-integer or
 * out-of-range value (hand-built or imported IR) is rejected, not coerced. */
static void op_tile_buffer_atomic_fadd_f32(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    const rocke_attr_value_t* cpv = rocke_attr_get(&op->attrs, "cachepolicy");
    if(!cpv || cpv->kind != ROCKE_ATTR_INT || cpv->u.i < 0 || cpv->u.i > 0x1F)
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s: cachepolicy attr must be an integer in 0..31",
                      rocke_opcode_name(op->opcode));
    const int64_t cp = cpv->u.i;
    const char* r;
    rocke_ll_need(L, "raw.ptr.buffer.atomic.fadd.f32");
    r = rocke_ll_fresh(L, "bafadd");
    rocke_ll_emitf(L,
                   "  %s = call float @llvm.amdgcn.raw.ptr.buffer.atomic.fadd.f32("
                   "float %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 %lld)",
                   r,
                   rocke_ll_operand(L, val),
                   rocke_ll_operand(L, rsrc),
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset),
                   (long long)cp);
}

static void op_tile_buffer_store_vN_f32(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* voffset = op->operands[1];
    const rocke_value_t* soffset = op->operands[2];
    const rocke_value_t* val = op->operands[3];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    if(dwords == 1)
    {
        const char* scalar;
        const char* bc;
        rocke_ll_need(L, "raw.ptr.buffer.store.i32");
        /* bc before scalar: the Python lowerer's fresh-name order. */
        bc = rocke_ll_fresh(L, "bsf32bc");
        scalar = rocke_ll_fresh(L, "bsf32sc");
        rocke_ll_emitf(
            L, "  %s = extractelement <1 x float> %s, i32 0", scalar, rocke_ll_operand(L, val));
        rocke_ll_emitf(L, "  %s = bitcast float %s to i32", bc, scalar);
        rocke_ll_emitf(L,
                       "  call void @llvm.amdgcn.raw.ptr.buffer.store.i32("
                       "i32 %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                       bc,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset));
    }
    else
    {
        const char* intr
            = rocke_arena_printf(&L->arena, "raw.ptr.buffer.store.v%lldi32", (long long)dwords);
        const char* bc;
        rocke_ll_need(L, intr);
        bc = rocke_ll_fresh(L, "bsf32bc");
        rocke_ll_emitf(L,
                       "  %s = bitcast <%lld x float> %s to <%lld x i32>",
                       bc,
                       (long long)dwords,
                       rocke_ll_operand(L, val),
                       (long long)dwords);
        rocke_ll_emitf(L,
                       "  call void @llvm.amdgcn.raw.ptr.buffer.store.v%lldi32("
                       "<%lld x i32> %s, ptr addrspace(8) %s, i32 %s, i32 %s, i32 0)",
                       (long long)dwords,
                       (long long)dwords,
                       bc,
                       rocke_ll_operand(L, rsrc),
                       rocke_ll_operand(L, voffset),
                       rocke_ll_operand(L, soffset));
    }
}

/* ====================================================================== */
/* tile.* async / global DRAM->LDS DMA                                    */
/* ====================================================================== */

/* Operand text for an intrinsic's "ptr addrspace(3)" LDS argument.
 *
 * At the builder level an LDS "pointer" is an i64 address -- that is what
 * smem_addr_of returns, and no builder op produces an addrspace(3) pointer
 * value -- while these intrinsics declare ptr addrspace(3). Convert rather
 * than relabel the i64: LLVM rejects the module with "defined with type
 * 'i64' but expected 'ptr addrspace(3)'". */
static const char* ll_lds_ptr_operand(rocke_lower_t* L, const char* op_name, const rocke_value_t* v)
{
    const char* ty = rocke_ll_llvm_type(L, v->type);
    const char* name;
    if(strcmp(ty, "ptr addrspace(3)") == 0)
        return rocke_ll_operand(L, v);
    if(strcmp(ty, "i64") != 0)
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s: LDS argument must be an i64 LDS address (from "
                      "smem_addr_of) or a ptr addrspace(3), got %s",
                      op_name,
                      ty);
    }
    name = rocke_ll_fresh(L, "lds_ptr");
    rocke_ll_emitf(L, "  %s = inttoptr i64 %s to ptr addrspace(3)", name, rocke_ll_operand(L, v));
    return name;
}

static void op_tile_async_buffer_load_lds_addr(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* lds_addr = op->operands[1];
    const rocke_value_t* voff = op->operands[2];
    const rocke_value_t* soff = op->operands[3];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    int64_t size_bytes = dwords * 4;
    int64_t aux = ll_attr_int(op, "aux", 0);
    const char* ptr_name;
    rocke_ll_need(L, "raw.ptr.buffer.load.lds");
    ptr_name = rocke_ll_fresh(L, "lds_ptr");
    rocke_ll_emitf(
        L, "  %s = inttoptr i64 %s to ptr addrspace(3)", ptr_name, rocke_ll_operand(L, lds_addr));
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.raw.ptr.buffer.load.lds("
                   "ptr addrspace(8) %s, ptr addrspace(3) %s, i32 %lld, i32 %s, i32 %s, "
                   "i32 0, i32 %lld)%s",
                   rocke_ll_operand(L, rsrc),
                   ptr_name,
                   (long long)size_bytes,
                   rocke_ll_operand(L, voff),
                   rocke_ll_operand(L, soff),
                   (long long)aux,
                   rocke_ll_lds_aa_suffix(L, rocke_ll_lds_prov_get(L, lds_addr)));
}

static void op_tile_async_buffer_load_lds(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* lds_ptr = op->operands[1];
    const rocke_value_t* voffset = op->operands[2];
    const rocke_value_t* soffset = op->operands[3];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    int64_t bytes_per_lane = dwords * 4;
    int64_t aux = ll_attr_int(op, "aux", 0);
    const char* lds;
    rocke_ll_need(L, "raw.ptr.buffer.load.lds");
    lds = ll_lds_ptr_operand(L, "async_buffer_load_lds", lds_ptr);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.raw.ptr.buffer.load.lds("
                   "ptr addrspace(8) %s, ptr addrspace(3) %s, i32 %lld, i32 %s, i32 %s, "
                   "i32 0, i32 %lld)%s",
                   rocke_ll_operand(L, rsrc),
                   lds,
                   (long long)bytes_per_lane,
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset),
                   (long long)aux,
                   rocke_ll_lds_aa_suffix(L, rocke_ll_lds_prov_get(L, lds_ptr)));
}

static void op_tile_buffer_load_lds_async(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* rsrc = op->operands[0];
    const rocke_value_t* lds_ptr = op->operands[1];
    const rocke_value_t* voffset = op->operands[2];
    const rocke_value_t* soffset = op->operands[3];
    int64_t dwords = ll_attr_int(op, "dwords", 0);
    int64_t bytes_per_lane = dwords * 4;
    int64_t aux = ll_attr_int(op, "aux", 0);
    const char* lds;
    rocke_ll_need(L, "raw.ptr.buffer.load.async.lds");
    lds = ll_lds_ptr_operand(L, "buffer_load_lds_async", lds_ptr);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.raw.ptr.buffer.load.async.lds("
                   "ptr addrspace(8) %s, ptr addrspace(3) %s, i32 %lld, i32 %s, i32 %s, "
                   "i32 0, i32 %lld)",
                   rocke_ll_operand(L, rsrc),
                   lds,
                   (long long)bytes_per_lane,
                   rocke_ll_operand(L, voffset),
                   rocke_ll_operand(L, soffset),
                   (long long)aux);
}

static void op_tile_global_load_async_to_lds(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* src_ptr = op->operands[0];
    const rocke_value_t* src_index = op->operands[1];
    const rocke_value_t* lds_smem = op->operands[2];
    int64_t width = ll_attr_int(op, "width_bytes", 0);
    int64_t cpol = ll_attr_int(op, "cpol", 0);
    int64_t ioff = ll_attr_int(op, "offset_bytes", 0);
    const char* suffix;
    const char* need_key;
    const char* intrin;
    const rocke_type_t* stype = NULL;
    const char* gname;
    const char* base_ptr;
    const char* agg_ty;
    const char* gep_s;
    const char* gep_l;
    const char* src_elem_ty;
    const char* idx_ty;
    rocke_strbuf_t gep;
    int i;
    rocke_ll_require_global_header_ptr(L, "global_load_async_to_lds", src_ptr, "src_ptr");

    if(width == 1)
        suffix = "b8";
    else if(width == 4)
        suffix = "b32";
    else if(width == 8)
        suffix = "b64";
    else if(width == 16)
        suffix = "b128";
    else
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "global_load_async_to_lds: bad width_bytes %lld", (long long)width);

    need_key = rocke_arena_printf(&L->arena, "global.load.async.to.lds.%s", suffix);
    intrin = rocke_arena_printf(&L->arena, "llvm.amdgcn.global.load.async.to.lds.%s", suffix);

    if(src_ptr->type->kind != ROCKE_TYPE_PTR || !src_ptr->type->pointee)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "global_load_async_to_lds: src_ptr not a pointer");
    }
    src_elem_ty = rocke_ll_llvm_type(L, src_ptr->type->pointee);
    idx_ty = rocke_ll_llvm_type(L, src_index->type);
    gep_s = rocke_ll_fresh(L, "async_src");
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds %s, ptr addrspace(1) %s, %s %s",
                   gep_s,
                   src_elem_ty,
                   rocke_ll_operand(L, src_ptr),
                   idx_ty,
                   rocke_ll_operand(L, src_index));

    gname = rocke_ll_smem_global_name(L, lds_smem, &stype);
    if(!rocke_ll_live(L))
        return;
    base_ptr = rocke_ll_emit_smem_base_ptr(L, gname, stype);
    agg_ty = rocke_ll_smem_storage_type(L, stype);
    gep_l = rocke_ll_fresh(L, "async_dst");
    if(rocke_strbuf_init(&gep, 96) != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "global_load_async_to_lds: strbuf OOM");
    }
    rocke_strbuf_appendf(&gep,
                         "  %s = getelementptr inbounds %s, ptr addrspace(3) %s, i32 0",
                         gep_l,
                         agg_ty,
                         base_ptr);
    for(i = 3; i < op->num_operands; ++i)
    {
        rocke_strbuf_appendf(&gep, ", i32 %s", rocke_ll_operand(L, op->operands[i]));
    }
    if(gep.oom)
    {
        rocke_strbuf_free(&gep);
        rocke_ll_fail(L, ROCKE_ERR_OOM, "global_load_async_to_lds: strbuf OOM");
    }
    rocke_ll_emit(L, rocke_strbuf_cstr(&gep));
    rocke_strbuf_free(&gep);

    rocke_ll_need(L, need_key);
    rocke_ll_emitf(L,
                   "  call void @%s(ptr addrspace(1) %s, ptr addrspace(3) %s, i32 %lld, i32 %lld)",
                   intrin,
                   gep_s,
                   gep_l,
                   (long long)ioff,
                   (long long)cpol);
}

static void op_tile_global_store_async_from_lds(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* dst;
    const rocke_value_t* lds;
    const char* local;
    int64_t width;
    int64_t offset;
    int64_t cachepolicy;
    const char* suffix;
    const char* key;
    rocke_ll_require_llvm23_target_fact(
        L, "global_store_async_from_lds", ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    if(op->num_operands != 2)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "global_store_async_from_lds expects two operands");
    dst = op->operands[0];
    lds = op->operands[1];
    rocke_ll_require_global_header_ptr(L, "global_store_async_from_lds", dst, "dst_ptr");
    width = ll_attr_int(op, "width_bytes", 0);
    if(width == 1)
        suffix = "b8";
    else if(width == 4)
        suffix = "b32";
    else if(width == 8)
        suffix = "b64";
    else if(width == 16)
        suffix = "b128";
    else
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "global_store_async_from_lds width_bytes must be 1, 4, 8, or 16");
    offset = ll_attr_int(op, "offset_bytes", 0);
    if(offset < INT32_MIN || offset > INT32_MAX)
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "global_store_async_from_lds offset_bytes must fit signed i32");
    cachepolicy = ll_attr_int(op, "cachepolicy", 0);
    if(cachepolicy < 0 || cachepolicy > 0x1F)
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "global_store_async_from_lds cachepolicy must be in 0..31");
    local = ll_lds_ptr_operand(L, "global_store_async_from_lds", lds);
    key = rocke_arena_printf(&L->arena, "global.store.async.from.lds.%s", suffix);
    rocke_ll_need(L, key);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.global.store.async.from.lds.%s("
                   "ptr addrspace(1) %s, ptr addrspace(3) %s, i32 %lld, i32 %lld)",
                   suffix,
                   rocke_ll_operand(L, dst),
                   local,
                   (long long)offset,
                   (long long)cachepolicy);
}

static void op_tile_global_load_tr16_b128(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* src;
    const char* dtype;
    const char* suffix;
    const char* key;
    const char* llvm_type;
    rocke_ll_require_llvm23_target_fact(
        L, "global_load_tr16_b128", ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    if(op->num_operands != 1 || op->num_results != 1)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "global_load_tr16_b128 expects one operand and result");
    src = op->operands[0];
    rocke_ll_require_global_header_ptr(L, "global_load_tr16_b128", src, "src_ptr");
    dtype = ll_attr_str(op, "dtype", "");
    if(strcmp(dtype, "f16") == 0)
        suffix = "v8f16";
    else if(strcmp(dtype, "bf16") == 0)
        suffix = "v8bf16";
    else if(strcmp(dtype, "i16") == 0)
        suffix = "v8i16";
    else
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "global_load_tr16_b128 dtype must be f16/bf16/i16");
    if(!op->results[0]->type || op->results[0]->type->kind != ROCKE_TYPE_VECTOR
       || op->results[0]->type->count != 8 || !op->results[0]->type->elem
       || strcmp(op->results[0]->type->elem->name, dtype) != 0)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "global_load_tr16_b128 result type mismatch");
    key = rocke_arena_printf(&L->arena, "global.load.tr.b128.%s", suffix);
    llvm_type = rocke_ll_llvm_type(L, op->results[0]->type);
    rocke_ll_need(L, key);
    rocke_ll_emitf(L,
                   "  %s = call %s @llvm.amdgcn.global.load.tr.b128.%s("
                   "ptr addrspace(1) %s)",
                   ll_res(op),
                   llvm_type,
                   suffix,
                   rocke_ll_operand(L, src));
}

static int ll_is_i32_value(const rocke_value_t* v)
{
    return v && v->type && v->type->kind == ROCKE_TYPE_SCALAR
           && v->type->scalar == ROCKE_SCALAR_I32;
}

static void op_tile_cluster_load(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* ptr;
    const rocke_value_t* mask;
    const rocke_type_t* rty;
    const char* bits;
    const char* suffix;
    const char* expected;
    const char* key;
    int64_t width;
    int64_t cachepolicy;
    int lanes;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(L, "cluster_load", ROCKE_LL_FACT_MULTICAST_LOAD);
    if(op->num_operands != 2 || op->num_results != 1)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "cluster_load expects two operands and one result");
    ptr = op->operands[0];
    mask = op->operands[1];
    rocke_ll_require_global_header_ptr(L, "cluster_load", ptr, "ptr");
    if(!ll_is_i32_value(mask))
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "cluster_load mask must be i32");
    width = ll_attr_int(op, "width_bytes", 0);
    if(width == 4)
    {
        bits = "b32";
        suffix = "i32";
        expected = "i32";
        lanes = 1;
    }
    else if(width == 8)
    {
        bits = "b64";
        suffix = "v2i32";
        expected = "vec<i32x2>";
        lanes = 2;
    }
    else if(width == 16)
    {
        bits = "b128";
        suffix = "v4i32";
        expected = "vec<i32x4>";
        lanes = 4;
    }
    else
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_load width_bytes must be 4, 8, or 16, got %lld",
                      (long long)width);
    rty = op->results[0]->type;
    if(lanes == 1
           ? !ll_is_i32_value(op->results[0])
           : (!rty || rty->kind != ROCKE_TYPE_VECTOR || rty->count != lanes || !rty->elem
              || rty->elem->kind != ROCKE_TYPE_SCALAR || rty->elem->scalar != ROCKE_SCALAR_I32))
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_load result must be %s, got %s",
                      expected,
                      rty && rty->name ? rty->name : "?");
    cachepolicy = ll_attr_int(op, "cachepolicy", 0);
    if(cachepolicy < 0 || cachepolicy > 0x1F)
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_load cachepolicy must be in 0..31, got %lld",
                      (long long)cachepolicy);
    key = rocke_arena_printf(&L->arena, "cluster.load.%s.%s", bits, suffix);
    rocke_ll_need(L, key);
    rocke_ll_emitf(L,
                   "  %s = call %s @llvm.amdgcn.cluster.load.%s.%s("
                   "ptr addrspace(1) %s, i32 %lld, i32 %s)",
                   ll_res(op),
                   rocke_ll_llvm_type(L, rty),
                   bits,
                   suffix,
                   rocke_ll_operand(L, ptr),
                   (long long)cachepolicy,
                   rocke_ll_operand(L, mask));
}

static void op_tile_cluster_load_async_to_lds(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* src;
    const rocke_value_t* lds;
    const rocke_value_t* mask;
    const char* local;
    const char* suffix;
    const char* key;
    int64_t width;
    int64_t offset;
    int64_t cachepolicy;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(
        L, "cluster_load_async_to_lds", ROCKE_LL_FACT_MULTICAST_LOAD);
    if(op->num_operands != 3)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "cluster_load_async_to_lds expects three operands");
    src = op->operands[0];
    lds = op->operands[1];
    mask = op->operands[2];
    rocke_ll_require_global_header_ptr(L, "cluster_load_async_to_lds", src, "src_ptr");
    if(!ll_is_i32_value(mask))
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "cluster_load_async_to_lds mask must be i32");
    width = ll_attr_int(op, "width_bytes", 0);
    if(width == 1)
        suffix = "b8";
    else if(width == 4)
        suffix = "b32";
    else if(width == 8)
        suffix = "b64";
    else if(width == 16)
        suffix = "b128";
    else
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_load_async_to_lds width_bytes must be 1, 4, 8, or 16, got %lld",
                      (long long)width);
    offset = ll_attr_int(op, "offset_bytes", 0);
    if(offset < INT32_MIN || offset > INT32_MAX)
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_load_async_to_lds offset_bytes must fit signed i32, got %lld",
                      (long long)offset);
    cachepolicy = ll_attr_int(op, "cachepolicy", 0);
    if(cachepolicy < 0 || cachepolicy > 0x1F)
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "cluster_load_async_to_lds cachepolicy must be in 0..31, got %lld",
                      (long long)cachepolicy);
    local = ll_lds_ptr_operand(L, "cluster_load_async_to_lds", lds);
    key = rocke_arena_printf(&L->arena, "cluster.load.async.to.lds.%s", suffix);
    rocke_ll_need(L, key);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.cluster.load.async.to.lds.%s("
                   "ptr addrspace(1) %s, ptr addrspace(3) %s, i32 %lld, i32 %lld, i32 %s)",
                   suffix,
                   rocke_ll_operand(L, src),
                   local,
                   (long long)offset,
                   (long long)cachepolicy,
                   rocke_ll_operand(L, mask));
}

static void op_tile_tensor_lds_transfer(rocke_lower_t* L,
                                        const rocke_op_t* op,
                                        const char* short_name,
                                        const char* intrinsic)
{
    static const int lanes[] = {4, 8, 4, 4, 8};
    int64_t cachepolicy;
    int i;
    rocke_ll_require_llvm23_target_fact(L, short_name, ROCKE_LL_FACT_TDM);
    if(op->num_operands != 5)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s expects five descriptor groups", short_name);
    for(i = 0; i < 5; ++i)
    {
        const rocke_type_t* type = op->operands[i]->type;
        if(!type || type->kind != ROCKE_TYPE_VECTOR || type->count != lanes[i] || !type->elem
           || type->elem->scalar != ROCKE_SCALAR_I32)
            rocke_ll_fail(
                L, ROCKE_ERR_VALUE, "%s d%d must be vec<i32x%d>", short_name, i, lanes[i]);
    }
    cachepolicy = ll_attr_int(op, "cachepolicy", 0);
    if(cachepolicy < 0 || cachepolicy > 0x1F)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s cachepolicy must be in 0..31", short_name);
    rocke_ll_need(L, intrinsic);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.%s(<4 x i32> %s, <8 x i32> %s, <4 x i32> %s, "
                   "<4 x i32> %s, <8 x i32> %s, i32 %lld)",
                   intrinsic,
                   rocke_ll_operand(L, op->operands[0]),
                   rocke_ll_operand(L, op->operands[1]),
                   rocke_ll_operand(L, op->operands[2]),
                   rocke_ll_operand(L, op->operands[3]),
                   rocke_ll_operand(L, op->operands[4]),
                   (long long)cachepolicy);
}

static void op_tile_tensor_load_to_lds(rocke_lower_t* L, const rocke_op_t* op)
{
    op_tile_tensor_lds_transfer(L, op, "tensor_load_to_lds", "tensor.load.to.lds");
}

static void op_tile_tensor_store_from_lds(rocke_lower_t* L, const rocke_op_t* op)
{
    op_tile_tensor_lds_transfer(L, op, "tensor_store_from_lds", "tensor.store.from.lds");
}

static void op_tile_global_load_lds(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* src_ptr = op->operands[0];
    const rocke_value_t* byte_off = op->operands[1];
    const rocke_value_t* lds_addr = op->operands[2];
    int64_t size_bytes = ll_attr_int(op, "size_bytes", 0);
    int64_t aux = ll_attr_int(op, "aux", 0);
    const char* gep;
    const char* ptr_name;
    rocke_ll_require_global_header_ptr(L, "global_load_lds", src_ptr, "src_ptr");
    rocke_ll_need(L, "global.load.lds");
    gep = rocke_ll_fresh(L, "gld_src");
    rocke_ll_emitf(L,
                   "  %s = getelementptr inbounds i8, ptr addrspace(1) %s, i32 %s",
                   gep,
                   rocke_ll_operand(L, src_ptr),
                   rocke_ll_operand(L, byte_off));
    ptr_name = rocke_ll_fresh(L, "lds_ptr");
    rocke_ll_emitf(
        L, "  %s = inttoptr i64 %s to ptr addrspace(3)", ptr_name, rocke_ll_operand(L, lds_addr));
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.global.load.lds("
                   "ptr addrspace(1) %s, ptr addrspace(3) %s, i32 %lld, i32 0, i32 %lld)",
                   gep,
                   ptr_name,
                   (long long)size_bytes,
                   (long long)aux);
}

/* ====================================================================== */
/* Registration hook                                                      */
/* ====================================================================== */

void rocke_ll_register_mem(void)
{
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_ALLOC, op_tile_smem_alloc);

    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_LOAD, op_memref_global_load);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_LOAD_TYPED, op_memref_global_load_typed);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_LOAD_VN, op_memref_global_load_vN);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_STORE, op_memref_global_store);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_STORE_TYPED, op_memref_global_store_typed);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_STORE_VN, op_memref_global_store_vN);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD, op_memref_global_atomic_add);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_FENCE, op_memref_fence);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_FLAG_STORE, op_memref_global_flag_store);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_EQ, op_memref_global_flag_wait_eq);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_U64, op_memref_global_flag_wait_u64);
    rocke_ll_set_handler(ROCKE_OP_COMM_PUT, op_comm_put);
    rocke_ll_set_handler(ROCKE_OP_COMM_PEER_PTR, op_comm_peer_ptr);
    rocke_ll_set_handler(ROCKE_OP_COMM_LOCAL_PTR, op_comm_local_ptr);
    rocke_ll_set_handler(ROCKE_OP_COMM_QUIET, op_comm_quiet);
    rocke_ll_set_handler(ROCKE_OP_COMM_WAIT_SIGNAL, op_comm_wait_signal);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD_F32, op_memref_global_atomic_add_f32);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD_PK_BF16,
                         op_memref_global_atomic_add_pk_bf16);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD_PK_F16,
                         op_memref_global_atomic_add_pk_f16);
    rocke_ll_set_handler(ROCKE_OP_MEMREF_COOPERATIVE_GLOBAL_STORE,
                         op_memref_cooperative_global_store);

    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_STORE, op_tile_smem_store);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_STORE_VN, op_tile_smem_store_vN);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_STORE_VN_F32, op_tile_smem_store_vN_f32);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_STORE_DISTRIBUTED, op_tile_smem_store_distributed);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_LOAD_V4, op_tile_smem_load_v4);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_LOAD_VN, op_tile_smem_load_vN);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_LOAD_VN_F32, op_tile_smem_load_vN_f32);
    rocke_ll_set_handler(ROCKE_OP_TILE_LDS_ATOMIC_ADD, op_tile_lds_atomic_add);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_ADDR_OF, op_tile_smem_addr_of);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_ADDR_OF, op_tile_global_addr_of);
    rocke_ll_set_handler(ROCKE_OP_TILE_SMEM_PTR_ADD, op_tile_smem_ptr_add);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_PTR_ADD, op_tile_global_ptr_add);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_PTR_TO_I64, op_tile_global_ptr_to_i64);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_PTR_OFFSET, op_tile_global_ptr_offset);

    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_RSRC, op_tile_buffer_rsrc);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD_VN_F16, op_tile_buffer_load_vN_f16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD_VN, op_tile_buffer_load_vN);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD_F16, op_tile_buffer_load_f16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD_F16_D16, op_tile_buffer_load_f16_d16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD, op_tile_buffer_load);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_STORE_VN_F16, op_tile_buffer_store_vN_f16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_STORE_F16, op_tile_buffer_store_f16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD_BF16, op_tile_buffer_load_bf16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD_VN_BF16, op_tile_buffer_load_vN_bf16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_STORE_BF16, op_tile_buffer_store_bf16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_STORE_VN_BF16, op_tile_buffer_store_vN_bf16);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_STORE_F32, op_tile_buffer_store_f32);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_STORE_VN_F32, op_tile_buffer_store_vN_f32);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_STORE_VN, op_tile_buffer_store_vN);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_ATOMIC_FADD_F32, op_tile_buffer_atomic_fadd_f32);

    rocke_ll_set_handler(ROCKE_OP_TILE_ASYNC_BUFFER_LOAD_LDS, op_tile_async_buffer_load_lds);
    rocke_ll_set_handler(ROCKE_OP_TILE_ASYNC_BUFFER_LOAD_LDS_ADDR,
                         op_tile_async_buffer_load_lds_addr);
    rocke_ll_set_handler(ROCKE_OP_TILE_BUFFER_LOAD_LDS_ASYNC, op_tile_buffer_load_lds_async);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_LOAD_ASYNC_TO_LDS, op_tile_global_load_async_to_lds);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_STORE_ASYNC_FROM_LDS,
                         op_tile_global_store_async_from_lds);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_LOAD_TR16_B128, op_tile_global_load_tr16_b128);
    rocke_ll_set_handler(ROCKE_OP_TILE_CLUSTER_LOAD, op_tile_cluster_load);
    rocke_ll_set_handler(ROCKE_OP_TILE_CLUSTER_LOAD_ASYNC_TO_LDS,
                         op_tile_cluster_load_async_to_lds);
    rocke_ll_set_handler(ROCKE_OP_TILE_TENSOR_LOAD_TO_LDS, op_tile_tensor_load_to_lds);
    rocke_ll_set_handler(ROCKE_OP_TILE_TENSOR_STORE_FROM_LDS, op_tile_tensor_store_from_lds);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_LOAD_LDS, op_tile_global_load_lds);
}

} /* namespace ckc */
