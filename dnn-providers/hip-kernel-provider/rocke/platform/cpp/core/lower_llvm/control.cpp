// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * lower_llvm_control.c -- BUCKET 6 of the C99 port of rocke.core.lower_llvm.
 *
 * The vector / control-flow / sync handler group. Faithful translation of:
 *
 *   vector.*  : add/sub/mul/and/or/shl/lshr/smax/smin/max/fma/sum/reduce_max/
 *               splat/select/cmp/trunc/sext/trunc_f32_to_f16/trunc_f32_to/
 *               bitcast/extract/insert/pack/concat
 *   tile.*    : sync / sync_half_block / sync_lds_only / s_barrier_bare /
 *               s_waitcnt / s_setprio / iglp_opt / sched_barrier /
 *               sched_group_barrier
 *   scf./cf.  : scf.for / scf.if / scf.yield / cf.return
 *
 * Plus the bucket-shared scf builders (rocke_ll_lower_normal_for /
 * rocke_ll_lower_unrolled_for), the shared horizontal reduce
 * (rocke_ll_lower_vector_reduce), the yield-recording stack, and the two CDNA/RDNA
 * waitcnt encoders.
 *
 * Every shared helper (rocke_ll_emit*, rocke_ll_operand, rocke_ll_llvm_type,
 * rocke_ll_need, rocke_ll_fresh, rocke_ll_vector_binop, rocke_ll_fail, ...) lives in
 * BUCKET 0; this file only calls them through the internal header.
 */
#include "rocke/ir_internal.h"
#include "rocke/lower_llvm_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace ckc
{

/* ------------------------------------------------------------------ helpers */

/* Python: op.result -- exactly one result (the producing builder guaranteed
 * it). Returns op->results[0] or NULL. */
static const rocke_value_t* ll_result(const rocke_op_t* op)
{
    return (op && op->num_results > 0) ? op->results[0] : NULL;
}

/* Replace every occurrence of `tok` with `repl` across `blk`'s lines, in place.
 * Defined in the scf.* section; forward-declared here for the for-CFG builders
 * that back-patch deferred %FOR_LATCH / %FOR_EXIT labels. */
static void
    ll_block_replace(rocke_lower_t* L, rocke_ll_block_t* blk, const char* tok, const char* repl);

/* Element type name of a vector type, or NULL. */
static const char* ll_vec_elem_name(const rocke_type_t* t)
{
    if(t && t->kind == ROCKE_TYPE_VECTOR && t->elem)
    {
        return t->elem->name;
    }
    return NULL;
}

/* True if `name` is one of the floating element names f16/bf16/f32. */
static bool ll_is_fp_elem(const char* name)
{
    return name
           && (strcmp(name, "f16") == 0 || strcmp(name, "bf16") == 0 || strcmp(name, "f32") == 0
               || strcmp(name, "f64") == 0);
}

/* ======================================================================== */
/* waitcnt encoders (Python _encode_waitcnt_gfx9_10 / _encode_waitcnt_gfx11) */
/* ======================================================================== */

static int ll_clamp(int v, int lo, int hi)
{
    if(v < lo)
    {
        return lo;
    }
    if(v > hi)
    {
        return hi;
    }
    return v;
}

/* Python _encode_waitcnt_gfx9_10: split VMCNT across [3:0] and [15:14]. -1
 * means "no wait" (architectural max). */
int rocke_ll_encode_waitcnt_gfx9_10(int vmcnt, int expcnt, int lgkmcnt)
{
    int vm_b = (vmcnt < 0) ? 0x3F : ll_clamp(vmcnt, 0, 0x3F);
    int ec_b = (expcnt < 0) ? 0x7 : ll_clamp(expcnt, 0, 0x7);
    int lk_b = (lgkmcnt < 0) ? 0xF : ll_clamp(lgkmcnt, 0, 0xF);
    int vm_lo = vm_b & 0xF;
    int vm_hi = (vm_b >> 4) & 0x3;
    return vm_lo | (ec_b << 4) | (lk_b << 8) | (vm_hi << 14);
}

/* Python _encode_waitcnt_gfx11: contiguous fields, 6-bit LGKMCNT, no split
 * VMCNT. -1 means "no wait" (architectural max). */
int rocke_ll_encode_waitcnt_gfx11(int vmcnt, int expcnt, int lgkmcnt)
{
    int vm_b = (vmcnt < 0) ? 0x3F : ll_clamp(vmcnt, 0, 0x3F);
    int ec_b = (expcnt < 0) ? 0x7 : ll_clamp(expcnt, 0, 0x7);
    int lk_b = (lgkmcnt < 0) ? 0x3F : ll_clamp(lgkmcnt, 0, 0x3F);
    return (ec_b & 0x7) | ((lk_b & 0x3F) << 4) | ((vm_b & 0x3F) << 10);
}

/* Convenience: invoke the backend encoder (Python self._backend.encode_waitcnt)
 * falling back to the gfx9_10 encoder when no backend is bound. */
static int ll_backend_waitcnt(rocke_lower_t* L, int vmcnt, int expcnt, int lgkmcnt)
{
    if(L && L->backend && L->backend->encode_waitcnt)
    {
        return L->backend->encode_waitcnt(vmcnt, expcnt, lgkmcnt);
    }
    return rocke_ll_encode_waitcnt_gfx9_10(vmcnt, expcnt, lgkmcnt);
}

/* Python ISABackend.emit_lds_barrier_drain: an s_barrier only synchronises
 * waves, it does not drain outstanding LDS (and, when draining VMEM, the
 * VMEM->LDS chain) traffic, so a post-barrier reader can otherwise observe
 * stale LDS. gfx9/10/11 spend one monolithic s_waitcnt on it. */
void rocke_ll_emit_lds_barrier_drain_legacy(rocke_lower_t* L, bool drain_vmem)
{
    int mask = ll_backend_waitcnt(L, drain_vmem ? 0 : -1, -1, 0);
    rocke_ll_need(L, "s.waitcnt");
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.waitcnt(i32 %d)", mask);
}

/* Python Gfx1250Backend.emit_lds_barrier_drain: gfx1250 has split wait
 * counters and the raw s_barrier does NOT get an auto-inserted pre-barrier
 * s_wait_dscnt, so the LDS write->read would race and read stale LDS (NaN).
 * Emit the drain explicitly: dscnt for LDS, plus loadcnt for the VMEM->LDS
 * chain. clang fuses the pair into `s_wait_loadcnt_dscnt 0`. */
void rocke_ll_emit_lds_barrier_drain_split(rocke_lower_t* L, bool drain_vmem)
{
    if(drain_vmem)
    {
        rocke_ll_need(L, "s.wait.loadcnt");
        rocke_ll_emit(L, "  call void @llvm.amdgcn.s.wait.loadcnt(i16 0)");
    }
    rocke_ll_need(L, "s.wait.dscnt");
    rocke_ll_emit(L, "  call void @llvm.amdgcn.s.wait.dscnt(i16 0)");
}

/* Python self._backend.emit_lds_barrier_drain(self, drain_vmem=...), with the
 * legacy encoder as the fallback when no backend is bound. */
static void ll_backend_lds_barrier_drain(rocke_lower_t* L, bool drain_vmem)
{
    if(L && L->backend && L->backend->emit_lds_barrier_drain)
    {
        L->backend->emit_lds_barrier_drain(L, drain_vmem);
        return;
    }
    rocke_ll_emit_lds_barrier_drain_legacy(L, drain_vmem);
}

/* ======================================================================== */
/* yield-stack helpers (Python _yield_stack: list of list[str])             */
/* ======================================================================== */

typedef ROCKE_VEC(const char*) ll_yield_frame_t;

/* Python self._yield_stack.append([]). */
void rocke_ll_yield_push(rocke_lower_t* L)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    ll_yield_frame_t* frame = (ll_yield_frame_t*)rocke_arena_alloc(&L->arena, sizeof *frame);
    if(!frame)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "yield_push: arena OOM");
    }
    rocke_vec_init(frame);
    int rc = 0;
    /* yield_stack stores a distinct anonymous-struct pointer type; the in-place
     * layout is identical, so launder through void* to satisfy the compiler. */
    void* frame_v = frame;
    /* C++ build: the element type is a distinct anonymous-struct pointer, so
     * the void* must be cast back explicitly (C allowed the implicit conversion).
     * __typeof__ recovers the exact element type; layout is identical. */
    rocke_vec_push(&L->arena, &L->yield_stack, (__typeof__(*L->yield_stack.data))frame_v, rc);
    if(rc != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "yield_push: arena OOM");
    }
}

/* Python yielded = self._yield_stack.pop(). Returns the frame's operand
 * strings via out params; empty/NULL on an empty stack. */
void rocke_ll_yield_pop(rocke_lower_t* L, const char* const** out_items, int* out_count)
{
    if(out_items)
    {
        *out_items = NULL;
    }
    if(out_count)
    {
        *out_count = 0;
    }
    if(!L || L->yield_stack.len == 0)
    {
        return;
    }
    L->yield_stack.len -= 1;
    ll_yield_frame_t* frame = (ll_yield_frame_t*)L->yield_stack.data[L->yield_stack.len];
    if(frame)
    {
        if(out_items)
        {
            *out_items = frame->data;
        }
        if(out_count)
        {
            *out_count = (int)frame->len;
        }
    }
}

/* Python self._yield_stack[-1].append(operand_str). */
void rocke_ll_yield_record(rocke_lower_t* L, const char* operand_str)
{
    if(!rocke_ll_live(L) || L->yield_stack.len == 0)
    {
        return;
    }
    ll_yield_frame_t* frame = (ll_yield_frame_t*)L->yield_stack.data[L->yield_stack.len - 1];
    if(!frame)
    {
        return;
    }
    const char* dup = rocke_arena_strdup(&L->arena, operand_str ? operand_str : "");
    int rc = 0;
    rocke_vec_push(&L->arena, frame, dup, rc);
    if(rc != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "yield_record: arena OOM");
    }
}

/* Python len(self._yield_stack). */
int rocke_ll_yield_depth(const rocke_lower_t* L)
{
    return L ? (int)L->yield_stack.len : 0;
}

/* ======================================================================== */
/* shared horizontal vector reduce (Python _lower_vector_reduce)            */
/* ======================================================================== */

/* Extract every lane and fold with `llvm_op` starting from `init`. */
void rocke_ll_lower_vector_reduce(rocke_lower_t* L,
                                  const rocke_op_t* op,
                                  const char* llvm_op,
                                  const char* init)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* v = op->operands[0];
    const rocke_type_t* vec_ty = v->type;
    if(!vec_ty || vec_ty->kind != ROCKE_TYPE_VECTOR)
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector reduce: not a vector operand");
    }
    int count = vec_ty->count;
    const rocke_type_t* elem_ty = vec_ty->elem;
    const char* vec_llvm = rocke_ll_llvm_type(L, vec_ty);
    const char* elem_llvm = rocke_ll_llvm_type(L, elem_ty);
    const char* acc = init;
    for(int i = 0; i < count; i++)
    {
        const char* e = rocke_ll_fresh(L, "vred.e");
        rocke_ll_emitf(
            L, "  %s = extractelement %s %s, i32 %d", e, vec_llvm, rocke_ll_operand(L, v), i);
        const char* name = (i == count - 1) ? res->name : rocke_ll_fresh(L, "vred");
        rocke_ll_emitf(L, "  %s = %s %s %s, %s", name, llvm_op, elem_llvm, acc, e);
        acc = name;
    }
}

/* ======================================================================== */
/* vector.* per-op handlers                                                  */
/* ======================================================================== */

/* Python _op_vector_add. */
static void _op_vector_add(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    const char* elem = res ? ll_vec_elem_name(res->type) : NULL;
    rocke_ll_vector_binop(L, op, ll_is_fp_elem(elem) ? "fadd" : "add");
}
/* Python _op_vector_sub. */
static void _op_vector_sub(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    const char* elem = res ? ll_vec_elem_name(res->type) : NULL;
    rocke_ll_vector_binop(L, op, ll_is_fp_elem(elem) ? "fsub" : "sub");
}
/* Python _op_vector_mul. */
static void _op_vector_mul(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    const char* elem = res ? ll_vec_elem_name(res->type) : NULL;
    rocke_ll_vector_binop(L, op, ll_is_fp_elem(elem) ? "fmul" : "mul");
}
/* Python _op_vector_and. */
static void _op_vector_and(rocke_lower_t* L, const rocke_op_t* op)
{
    rocke_ll_vector_binop(L, op, "and");
}
/* Python _op_vector_or. */
static void _op_vector_or(rocke_lower_t* L, const rocke_op_t* op)
{
    rocke_ll_vector_binop(L, op, "or");
}
/* Python _op_vector_shl. */
static void _op_vector_shl(rocke_lower_t* L, const rocke_op_t* op)
{
    rocke_ll_vector_binop(L, op, "shl");
}
/* Python _op_vector_lshr. */
static void _op_vector_lshr(rocke_lower_t* L, const rocke_op_t* op)
{
    rocke_ll_vector_binop(L, op, "lshr");
}

/* Python _op_vector_cmp: packed icmp with a pred map; the op is checked by
 * the IR rule first (rocke_i_vector_cmp_error). */
static void _op_vector_cmp(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 2)
    {
        return;
    }
    char cmp_buf[ROCKE_ERR_MSG_CAP];
    const rocke_status_t cmp_status = rocke_i_vector_cmp_error(
        &op->attrs, op->operands[0]->type, op->operands[1]->type, cmp_buf, sizeof cmp_buf);
    if(cmp_status != ROCKE_OK)
    {
        rocke_ll_fail(L, cmp_status, "%s", cmp_buf);
        return;
    }
    const char* pred = rocke_attr_get_str(&op->attrs, "pred");
    if(pred == NULL)
    {
        pred = "lt";
    }
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b = op->operands[1];
    const char* llvm_pred = rocke_ll_icmp_predicate(L, "vector.cmp", pred, a->type);
    rocke_ll_emitf(L,
                   "  %s = icmp %s %s %s, %s",
                   res->name,
                   llvm_pred,
                   rocke_ll_llvm_type(L, a->type),
                   rocke_ll_operand(L, a),
                   rocke_ll_operand(L, b));
}

/* Python _op_vector_smax: dynamic llvm.smax.v<N>i<W> intrinsic. */
static void _op_vector_smax(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 2)
    {
        return;
    }
    rocke_i_refuse_unsigned_operands(op, NULL);
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b = op->operands[1];
    const rocke_type_t* vec_ty = a->type;
    if(!vec_ty || vec_ty->kind != ROCKE_TYPE_VECTOR || !vec_ty->elem || !vec_ty->elem->name)
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector.smax: not an int vector");
    }
    int count = vec_ty->count;
    const char* ename = vec_ty->elem->name; /* "i16" -> width "16" */
    const char* width = (ename[0] == 'i') ? ename + 1 : ename;
    const char* vec_llvm = rocke_ll_llvm_type(L, vec_ty);
    char intrin[64];
    snprintf(intrin, sizeof intrin, "llvm.smax.v%di%s", count, width);
    const char* decl = rocke_arena_printf(
        &L->arena, "declare %s @%s(%s, %s)", vec_llvm, intrin, vec_llvm, vec_llvm);
    rocke_ll_need_dynamic(L, intrin, decl);
    rocke_ll_emitf(L,
                   "  %s = call %s @%s(%s %s, %s %s)",
                   res->name,
                   vec_llvm,
                   intrin,
                   vec_llvm,
                   rocke_ll_operand(L, a),
                   vec_llvm,
                   rocke_ll_operand(L, b));
}

/* Python _op_vector_smin: icmp slt + vselect. */
static void _op_vector_smin(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 2)
    {
        return;
    }
    rocke_i_refuse_unsigned_operands(op, NULL);
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b = op->operands[1];
    int count = (res->type && res->type->kind == ROCKE_TYPE_VECTOR) ? res->type->count : 0;
    const char* cmp = rocke_ll_fresh(L, "vsmin.cmp");
    rocke_ll_emitf(L,
                   "  %s = icmp slt %s %s, %s",
                   cmp,
                   rocke_ll_llvm_type(L, a->type),
                   rocke_ll_operand(L, a),
                   rocke_ll_operand(L, b));
    rocke_ll_emitf(L,
                   "  %s = select <%d x i1> %s, %s %s, %s %s",
                   res->name,
                   count,
                   cmp,
                   rocke_ll_llvm_type(L, a->type),
                   rocke_ll_operand(L, a),
                   rocke_ll_llvm_type(L, b->type),
                   rocke_ll_operand(L, b));
}

/* Python _op_vector_trunc: packed trunc. */
static void _op_vector_trunc(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* v = op->operands[0];
    rocke_ll_emitf(L,
                   "  %s = trunc %s %s to %s",
                   res->name,
                   rocke_ll_llvm_type(L, v->type),
                   rocke_ll_operand(L, v),
                   rocke_ll_llvm_type(L, res->type));
}

/* Python _op_vector_sext: packed sext. */
static void _op_vector_sext(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    rocke_i_refuse_unsigned_operands(op, NULL);
    const rocke_value_t* v = op->operands[0];
    rocke_ll_emitf(L,
                   "  %s = sext %s %s to %s",
                   res->name,
                   rocke_ll_llvm_type(L, v->type),
                   rocke_ll_operand(L, v),
                   rocke_ll_llvm_type(L, res->type));
}

/* Python _op_vector_fma: packed llvm.fmuladd.v<N><elem>.
 *
 *     a, b, c = op.operands
 *     vec_ty = a.type; count = vec_ty.count; elem_ty = vec_ty.elem
 *     elem_name = elem_ty.name
 *     if elem_name not in ("f16","bf16","f32"): raise NotImplementedError
 *     intrin_key = f"fmuladd.v{count}{elem_name}"; self._need(intrin_key)
 *     vec_llvm = _llvm_type(vec_ty)
 *     emit f"  {res} = call {vec_llvm} @llvm.fmuladd.v{count}{elem_name}("
 *          f"{vec_llvm} {a}, {vec_llvm} {b}, {vec_llvm} {c})"
 *
 * The intrin key (e.g. "fmuladd.v4f32") is a static row of the
 * _INTRINSIC_DECLS table, so rocke_ll_need() resolves the canonical declare. */
static void _op_vector_fma(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 3)
    {
        return;
    }
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b = op->operands[1];
    const rocke_value_t* c = op->operands[2];
    const rocke_type_t* vec_ty = a->type;
    if(!vec_ty || vec_ty->kind != ROCKE_TYPE_VECTOR || !vec_ty->elem || !vec_ty->elem->name)
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector_fma: not a vector");
    }
    int count = vec_ty->count;
    const char* elem_name = vec_ty->elem->name;
    if(!(strcmp(elem_name, "f16") == 0 || strcmp(elem_name, "bf16") == 0
         || strcmp(elem_name, "f32") == 0))
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector_fma: unsupported element type '%s'", elem_name);
    }
    const char* intrin_key = rocke_arena_printf(&L->arena, "fmuladd.v%d%s", count, elem_name);
    rocke_ll_need(L, intrin_key);
    const char* vec_llvm = rocke_ll_llvm_type(L, vec_ty);
    rocke_ll_emitf(L,
                   "  %s = call %s @llvm.fmuladd.v%d%s(%s %s, %s %s, %s %s)",
                   res->name,
                   vec_llvm,
                   count,
                   elem_name,
                   vec_llvm,
                   rocke_ll_operand(L, a),
                   vec_llvm,
                   rocke_ll_operand(L, b),
                   vec_llvm,
                   rocke_ll_operand(L, c));
}

/* Python _op_vector_max: per-element extract + fcmp ogt + select, then
 * reassemble via an insertelement chain.
 *
 *     a, b = op.operands
 *     vec_ty = a.type; count = vec_ty.count; elem_ty = vec_ty.elem
 *     vals = []
 *     for i in range(count):
 *         ea = fresh("vmax.a"); eb = fresh("vmax.b")
 *         cmp = fresh("vmax.cmp"); sel = fresh("vmax.sel")
 *         emit f"  {ea} = extractelement {vec_ty} {a}, i32 {i}"
 *         emit f"  {eb} = extractelement {vec_ty} {b}, i32 {i}"
 *         emit f"  {cmp} = fcmp ogt {elem_ty} {ea}, {eb}"
 *         emit f"  {sel} = select i1 {cmp}, {elem_ty} {ea}, {elem_ty} {eb}"
 *         vals.append(sel)
 *     prev = "undef"
 *     for i, v in enumerate(vals):
 *         name = res.name if i==count-1 else fresh("vmax")
 *         emit f"  {name} = insertelement {vec_ty} {prev}, {elem_ty} {v}, i32 {i}"
 *         prev = name
 */
static void _op_vector_max(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 2)
    {
        return;
    }
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b = op->operands[1];
    const rocke_type_t* vec_ty = a->type;
    if(!vec_ty || vec_ty->kind != ROCKE_TYPE_VECTOR)
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector.max: not a vector");
    }
    int count = vec_ty->count;
    const rocke_type_t* elem_ty = vec_ty->elem;
    const char* vec_llvm = rocke_ll_llvm_type(L, vec_ty);
    const char* elem_llvm = rocke_ll_llvm_type(L, elem_ty);
    const char* a_op = rocke_ll_operand(L, a);
    const char* b_op = rocke_ll_operand(L, b);
    /* Collect per-lane select results so the insertelement chain matches the
     * Python two-loop structure (and thus the fresh-name ordering). */
    const char** vals = (const char**)rocke_arena_alloc(&L->arena, sizeof(const char*) * count);
    if(!vals && count > 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "vector.max: arena OOM");
    }
    for(int i = 0; i < count; i++)
    {
        const char* ea = rocke_ll_fresh(L, "vmax.a");
        const char* eb = rocke_ll_fresh(L, "vmax.b");
        const char* cmp = rocke_ll_fresh(L, "vmax.cmp");
        const char* sel = rocke_ll_fresh(L, "vmax.sel");
        rocke_ll_emitf(L, "  %s = extractelement %s %s, i32 %d", ea, vec_llvm, a_op, i);
        rocke_ll_emitf(L, "  %s = extractelement %s %s, i32 %d", eb, vec_llvm, b_op, i);
        rocke_ll_emitf(L, "  %s = fcmp ogt %s %s, %s", cmp, elem_llvm, ea, eb);
        rocke_ll_emitf(
            L, "  %s = select i1 %s, %s %s, %s %s", sel, cmp, elem_llvm, ea, elem_llvm, eb);
        vals[i] = sel;
    }
    const char* prev = "undef";
    for(int i = 0; i < count; i++)
    {
        const char* name = (i == count - 1) ? res->name : rocke_ll_fresh(L, "vmax");
        rocke_ll_emitf(L,
                       "  %s = insertelement %s %s, %s %s, i32 %d",
                       name,
                       vec_llvm,
                       prev,
                       elem_llvm,
                       vals[i],
                       i);
        prev = name;
    }
}

/* Python _op_vector_select: packed vselect. */
static void _op_vector_select(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 3)
    {
        return;
    }
    const rocke_value_t* cond = op->operands[0];
    const rocke_value_t* lhs = op->operands[1];
    const rocke_value_t* rhs = op->operands[2];
    rocke_ll_emitf(L,
                   "  %s = select %s %s, %s %s, %s %s",
                   res->name,
                   rocke_ll_llvm_type(L, cond->type),
                   rocke_ll_operand(L, cond),
                   rocke_ll_llvm_type(L, lhs->type),
                   rocke_ll_operand(L, lhs),
                   rocke_ll_llvm_type(L, rhs->type),
                   rocke_ll_operand(L, rhs));
}

/* Python _op_vector_sum: horizontal fadd from 0.0. */
static void _op_vector_sum(rocke_lower_t* L, const rocke_op_t* op)
{
    rocke_ll_lower_vector_reduce(L, op, "fadd", "0.000000e+00");
}

/* Python _op_vector_reduce_max: horizontal max via fcmp/select. */
static void _op_vector_reduce_max(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* v = op->operands[0];
    const rocke_type_t* vec_ty = v->type;
    if(!vec_ty || vec_ty->kind != ROCKE_TYPE_VECTOR)
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector.reduce_max: not a vector");
    }
    int count = vec_ty->count;
    const rocke_type_t* elem_ty = vec_ty->elem;
    const char* vec_llvm = rocke_ll_llvm_type(L, vec_ty);
    const char* elem_llvm = rocke_ll_llvm_type(L, elem_ty);
    const char* acc = NULL;
    for(int i = 0; i < count; i++)
    {
        const char* e = rocke_ll_fresh(L, "vred.e");
        rocke_ll_emitf(
            L, "  %s = extractelement %s %s, i32 %d", e, vec_llvm, rocke_ll_operand(L, v), i);
        if(acc == NULL)
        {
            acc = e;
        }
        else
        {
            const char* cmp = rocke_ll_fresh(L, "vred.cmp");
            const char* nxt = (i == count - 1) ? res->name : rocke_ll_fresh(L, "vred.max");
            rocke_ll_emitf(L, "  %s = fcmp ogt %s %s, %s", cmp, elem_llvm, acc, e);
            rocke_ll_emitf(
                L, "  %s = select i1 %s, %s %s, %s %s", nxt, cmp, elem_llvm, acc, elem_llvm, e);
            acc = nxt;
        }
    }
    if(count == 1)
    {
        rocke_ll_emitf(
            L, "  %s = fadd %s %s, 0.000000e+00", res->name, elem_llvm, acc ? acc : "0.000000e+00");
    }
}

/* Python _op_vector_splat: broadcast a scalar via an insertelement chain.
 *
 *     (scalar,) = op.operands
 *     vec_ty = _llvm_type(op.result.type); elem_ty = _llvm_type(scalar.type)
 *     prev = "undef"; count = op.result.type.count
 *     for i in range(count):
 *         name = res.name if i==count-1 else fresh("splat")
 *         emit f"  {name} = insertelement {vec_ty} {prev}, {elem_ty} {scalar}, i32 {i}"
 *         prev = name
 */
static void _op_vector_splat(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* scalar = op->operands[0];
    const char* vec_ty = rocke_ll_llvm_type(L, res->type);
    const char* elem_ty = rocke_ll_llvm_type(L, scalar->type);
    const char* scal = rocke_ll_operand(L, scalar);
    int count = (res->type && res->type->kind == ROCKE_TYPE_VECTOR) ? res->type->count : 0;
    const char* prev = "undef";
    for(int i = 0; i < count; i++)
    {
        const char* name = (i == count - 1) ? res->name : rocke_ll_fresh(L, "splat");
        rocke_ll_emitf(
            L, "  %s = insertelement %s %s, %s %s, i32 %d", name, vec_ty, prev, elem_ty, scal, i);
        prev = name;
    }
}

/* Python _op_vector_extract. */
static void _op_vector_extract(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* v = op->operands[0];
    int64_t idx = 0;
    rocke_attr_get_int(&op->attrs, "index", &idx);
    rocke_ll_emitf(L,
                   "  %s = extractelement %s %s, i32 %lld",
                   res->name,
                   rocke_ll_llvm_type(L, v->type),
                   rocke_ll_operand(L, v),
                   (long long)idx);
}

/* Python _op_vector_insert. */
static void _op_vector_insert(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 2)
    {
        return;
    }
    const rocke_value_t* vec = op->operands[0];
    const rocke_value_t* elem = op->operands[1];
    int64_t idx = 0;
    rocke_attr_get_int(&op->attrs, "index", &idx);
    rocke_ll_emitf(L,
                   "  %s = insertelement %s %s, %s %s, i32 %lld",
                   res->name,
                   rocke_ll_llvm_type(L, vec->type),
                   rocke_ll_operand(L, vec),
                   rocke_ll_llvm_type(L, elem->type),
                   rocke_ll_operand(L, elem),
                   (long long)idx);
}

/* Python _op_vector_pack: pack N scalars into <N x elem> via an insertelement
 * chain.
 *
 *     result_ty = op.result.type
 *     vec_ty = _llvm_type(result_ty); elem_ty = _llvm_type(result_ty.elem)
 *     prev = "undef"; count = result_ty.count
 *     for i, comp in enumerate(op.operands):
 *         name = res.name if i==count-1 else fresh("vpk")
 *         emit f"  {name} = insertelement {vec_ty} {prev}, {elem_ty} {comp}, i32 {i}"
 *         prev = name
 */
static void _op_vector_pack(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res)
    {
        return;
    }
    const rocke_type_t* result_ty = res->type;
    if(!result_ty || result_ty->kind != ROCKE_TYPE_VECTOR)
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector.pack: result not a vector");
    }
    const char* vec_ty = rocke_ll_llvm_type(L, result_ty);
    const char* elem_ty = rocke_ll_llvm_type(L, result_ty->elem);
    int count = result_ty->count;
    const char* prev = "undef";
    for(int i = 0; i < op->num_operands; i++)
    {
        const char* name = (i == count - 1) ? res->name : rocke_ll_fresh(L, "vpk");
        rocke_ll_emitf(L,
                       "  %s = insertelement %s %s, %s %s, i32 %d",
                       name,
                       vec_ty,
                       prev,
                       elem_ty,
                       rocke_ll_operand(L, op->operands[i]),
                       i);
        prev = name;
    }
}

/* Python _op_vector_concat: concatenate two equal-typed vectors into a
 * double-width vector via per-lane extract + insert.
 *
 *     a, b_op = op.operands
 *     a_n = a.type.count; b_n = b_op.type.count
 *     elem_ll = _llvm_type(a.type.elem); out_ty_ll = _llvm_type(op.result.type)
 *     prev = "undef"
 *     for i in range(a_n):
 *         ext = fresh("vc.a")
 *         emit f"  {ext} = extractelement {a.type} {a}, i32 {i}"
 *         nxt = fresh("vc.ins")
 *         emit f"  {nxt} = insertelement {out_ty_ll} {prev}, {elem_ll} {ext}, i32 {i}"
 *         prev = nxt
 *     for i in range(b_n):
 *         ext = fresh("vc.b")
 *         emit f"  {ext} = extractelement {b.type} {b_op}, i32 {i}"
 *         nxt = res.name if i==b_n-1 else fresh("vc.ins")
 *         emit f"  {nxt} = insertelement {out_ty_ll} {prev}, {elem_ll} {ext}, i32 {a_n+i}"
 *         prev = nxt
 */
static void _op_vector_concat(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 2)
    {
        return;
    }
    const rocke_value_t* a = op->operands[0];
    const rocke_value_t* b_op = op->operands[1];
    const rocke_type_t* a_ty = a->type;
    const rocke_type_t* b_ty = b_op->type;
    if(!a_ty || a_ty->kind != ROCKE_TYPE_VECTOR || !b_ty || b_ty->kind != ROCKE_TYPE_VECTOR)
    {
        rocke_ll_fail(L, ROCKE_ERR_NOTIMPL, "vector.concat: not a vector");
    }
    int a_n = a_ty->count;
    int b_n = b_ty->count;
    const char* elem_ll = rocke_ll_llvm_type(L, a_ty->elem);
    const char* out_ty_ll = rocke_ll_llvm_type(L, res->type);
    const char* a_ty_ll = rocke_ll_llvm_type(L, a_ty);
    const char* b_ty_ll = rocke_ll_llvm_type(L, b_ty);
    const char* a_op = rocke_ll_operand(L, a);
    const char* b_op_str = rocke_ll_operand(L, b_op);
    const char* prev = "undef";
    for(int i = 0; i < a_n; i++)
    {
        const char* ext = rocke_ll_fresh(L, "vc.a");
        rocke_ll_emitf(L, "  %s = extractelement %s %s, i32 %d", ext, a_ty_ll, a_op, i);
        const char* nxt = rocke_ll_fresh(L, "vc.ins");
        rocke_ll_emitf(
            L, "  %s = insertelement %s %s, %s %s, i32 %d", nxt, out_ty_ll, prev, elem_ll, ext, i);
        prev = nxt;
    }
    for(int i = 0; i < b_n; i++)
    {
        const char* ext = rocke_ll_fresh(L, "vc.b");
        rocke_ll_emitf(L, "  %s = extractelement %s %s, i32 %d", ext, b_ty_ll, b_op_str, i);
        const char* nxt = (i == b_n - 1) ? res->name : rocke_ll_fresh(L, "vc.ins");
        rocke_ll_emitf(L,
                       "  %s = insertelement %s %s, %s %s, i32 %d",
                       nxt,
                       out_ty_ll,
                       prev,
                       elem_ll,
                       ext,
                       a_n + i);
        prev = nxt;
    }
}

/* Python _op_vector_undef: a freeze-poison base for fully overwritten vectors. */
static void _op_vector_undef(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res)
    {
        return;
    }
    const char* dtype = rocke_ll_llvm_type(L, res->type);
    rocke_ll_emitf(L, "  %s = freeze %s poison", res->name, dtype);
}

/* Python _op_vector_bitcast. */
static void _op_vector_bitcast(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* v = op->operands[0];
    rocke_ll_emitf(L,
                   "  %s = bitcast %s %s to %s",
                   res->name,
                   rocke_ll_llvm_type(L, v->type),
                   rocke_ll_operand(L, v),
                   rocke_ll_llvm_type(L, res->type));
}

/* Python _op_vector_trunc_f32_to_f16: delegates to _op_vector_trunc_f32_to.
 *
 *     def _op_vector_trunc_f32_to_f16(self, op):
 *         self._op_vector_trunc_f32_to(op)
 */
static void _op_vector_trunc_f32_to(rocke_lower_t* L, const rocke_op_t* op);
static void _op_vector_trunc_f32_to_f16(rocke_lower_t* L, const rocke_op_t* op)
{
    _op_vector_trunc_f32_to(L, op);
}

/* Python _op_vector_trunc_f32_to: plain packed fptrunc to the result type.
 *
 *     (v,) = op.operands
 *     in_ty = _llvm_type(v.type); out_ty = _llvm_type(op.result.type)
 *     emit f"  {res} = fptrunc {in_ty} {v} to {out_ty}"
 */
static void _op_vector_trunc_f32_to(rocke_lower_t* L, const rocke_op_t* op)
{
    const rocke_value_t* res = ll_result(op);
    if(!rocke_ll_live(L) || !res || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* v = op->operands[0];
    rocke_ll_emitf(L,
                   "  %s = fptrunc %s %s to %s",
                   res->name,
                   rocke_ll_llvm_type(L, v->type),
                   rocke_ll_operand(L, v),
                   rocke_ll_llvm_type(L, res->type));
}

/* ======================================================================== */
/* tile.* barriers / sync / scheduling                                      */
/* ======================================================================== */

/* Python _emit_s_barrier: the s_barrier call and its fence attr. The barrier
 * intrinsic does not access memory, and machine-level sinking moves a load
 * above it into a successor block; "compiler" follows the barrier with a
 * compiler memory barrier (inline asm with a memory clobber, emits nothing),
 * "workgroup" also brackets it with the __syncthreads release / acquire fences
 * (which on their own do not stop the sinking). */
static void ll_emit_s_barrier(rocke_lower_t* L, const rocke_op_t* op)
{
    const char* fence = rocke_attr_get_str(&op->attrs, "fence");
    bool workgroup = fence && strcmp(fence, "workgroup") == 0;
    if(fence && !workgroup && strcmp(fence, "compiler") != 0)
    {
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "%s: unknown fence '%s'", op->name ? op->name : "tile.sync", fence);
        return;
    }
    if(workgroup)
    {
        rocke_ll_emit(L, "  fence syncscope(\"workgroup\") release");
    }
    rocke_ll_need(L, "s.barrier");
    rocke_ll_emit(L, " call void @llvm.amdgcn.s.barrier()");
    if(workgroup)
    {
        rocke_ll_emit(L, "  fence syncscope(\"workgroup\") acquire");
    }
    if(fence)
    {
        rocke_ll_emit(L, "  call void asm sideeffect \"\", \"~{memory}\"()");
    }
}

/* Python _op_tile_sync: s_waitcnt(vmcnt0,lgkmcnt0) + s_barrier, with the
 * unroll trailing-sync elision check. */
static void _op_tile_sync(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    if(L->unroll_elide_sync_op && L->unroll_elide_sync_op == op)
    {
        return; /* skip the trailing sync in a non-final unrolled iteration */
    }
    /* Drain outstanding LDS (and the VMEM->LDS chain) before the barrier. The
     * backend picks the wait: gfx9/10/11 the monolithic s_waitcnt, gfx1250 the
     * split s_wait_loadcnt/dscnt pair. */
    ll_backend_lds_barrier_drain(L, /*drain_vmem=*/true);
    ll_emit_s_barrier(L, op);
}

/* Python _op_tile_s_barrier_bare: bare s_barrier, no implicit waitcnt. */
static void _op_tile_s_barrier_bare(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    ll_emit_s_barrier(L, op);
}

/* Python _op_tile_sync_half_block: cond-branch so only the then-branch hits
 * the s_barrier. */
static void _op_tile_sync_half_block(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || op->num_operands < 1)
    {
        return;
    }
    const rocke_value_t* sel = op->operands[0];
    rocke_ll_need(L, "s.barrier");
    const char* i1_name = rocke_ll_fresh(L, "half_pred");
    rocke_ll_emitf(L, "  %s = icmp ne i32 %s, 0", i1_name, rocke_ll_operand(L, sel));
    rocke_ll_block_t* then_blk = rocke_ll_new_block(L, "hb_then");
    rocke_ll_block_t* join_blk = rocke_ll_new_block(L, "hb_join");
    /* The block before the two we just pushed is the predecessor; terminate it
     * with the conditional branch. */
    int prev_idx = rocke_ll_block_count(L) - 3;
    rocke_ll_block_t* prev_blk = rocke_ll_block_at(L, prev_idx);
    if(prev_blk && then_blk && join_blk)
    {
        rocke_ll_block_emitf(L,
                             prev_blk,
                             "  br i1 %s, label %%%s, label %%%s",
                             i1_name,
                             then_blk->label,
                             join_blk->label);
        prev_blk->terminated = true;
        rocke_ll_block_emit(L, then_blk, " call void @llvm.amdgcn.s.barrier()");
        rocke_ll_block_emitf(L, then_blk, "  br label %%%s", join_blk->label);
        then_blk->terminated = true;
    }
    /* Subsequent ops fall into join_blk (now _current). */
}

/* Python _op_tile_sync_lds_only: drain LDS (lgkmcnt0) but not VMEM. */
static void _op_tile_sync_lds_only(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    /* LDS-only drain (keep VMEM in flight for the async-DMA ping-pong). */
    ll_backend_lds_barrier_drain(L, /*drain_vmem=*/false);
    ll_emit_s_barrier(L, op);
}

/* Python _op_tile_s_waitcnt: explicit s_waitcnt from attrs.
 *
 * gfx1250: the monolithic llvm.amdgcn.s.waitcnt is not selectable. Emit
 * split llvm.amdgcn.s.wait.loadcnt (vmcnt) / llvm.amdgcn.s.wait.dscnt
 * (lgkmcnt) instead, mirroring Python _op_tile_s_waitcnt (lower_llvm.py
 * lines 4083-4099). */
static void _op_tile_s_waitcnt(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    int64_t vm = -1, lk = -1, ec = -1;
    rocke_attr_get_int(&op->attrs, "vmcnt", &vm);
    rocke_attr_get_int(&op->attrs, "lgkmcnt", &lk);
    rocke_attr_get_int(&op->attrs, "expcnt", &ec);

    if(L->backend && !L->backend->emits_legacy_s_waitcnt)
    {
        /* gfx1250: emit split wait intrinsics. Mapping:
         *   vmcnt  -> loadcnt (drain pending global loads)
         *             storecnt (drain pending global stores)
         *   lgkmcnt -> dscnt  (drain pending LDS ops)
         *              kmcnt  (drain pending scalar memory ops)
         *   expcnt -> expcnt  (drain pending exports / VSRC writes) */
        if(vm >= 0)
        {
            rocke_ll_need(L, "s.wait.loadcnt");
            rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.loadcnt(i16 %d)", (int)vm);
            rocke_ll_need(L, "s.wait.storecnt");
            rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.storecnt(i16 %d)", (int)vm);
        }
        if(lk >= 0)
        {
            rocke_ll_need(L, "s.wait.dscnt");
            rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.dscnt(i16 %d)", (int)lk);
            rocke_ll_need(L, "s.wait.kmcnt");
            rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.kmcnt(i16 %d)", (int)lk);
        }
        if(ec >= 0)
        {
            rocke_ll_need(L, "s.wait.expcnt");
            rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.expcnt(i16 %d)", (int)ec);
        }
        return;
    }
    rocke_ll_need(L, "s.waitcnt");
    int mask = ll_backend_waitcnt(L, (int)vm, (int)ec, (int)lk);
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.waitcnt(i32 %d)", mask);
}

/* Python: getattr(self._backend, "has_async_lds_counter", False). */
static bool ll_has_async_lds_counter(const rocke_lower_t* L)
{
    return L && L->backend && L->backend->has_async_lds_counter;
}

/* Reject an immediate that does not fit the i16 the intrinsic declares (Python
 * _Lowerer._check_u16). The builders check too, but serialized IR reaches the
 * lowerer without passing through them, and LLVM would truncate silently. */
static void ll_check_u16(rocke_lower_t* L, const char* op, const char* field, int64_t value)
{
    if(value < 0 || value > 0xFFFF)
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s %s must fit an unsigned i16 (0..65535), got %lld",
                      op,
                      field,
                      (long long)value);
    }
}

static const char*
    ll_named_barrier_ptr(rocke_lower_t* L, const char* op, const rocke_value_t* value)
{
    const char* type = rocke_ll_llvm_type(L, value->type);
    if(strcmp(type, "ptr addrspace(3)") == 0)
        return rocke_ll_operand(L, value);
    if(strcmp(type, "i64") != 0)
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "%s local pointer must be i64 or ptr addrspace(3), got %s",
                      op,
                      type);
    }
    const char* ptr = rocke_ll_fresh(L, "lds_ptr");
    rocke_ll_emitf(
        L, "  %s = inttoptr i64 %s to ptr addrspace(3)", ptr, rocke_ll_operand(L, value));
    return ptr;
}

static void _op_tile_s_wait_asynccnt(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t n = 0;
    if(!rocke_ll_live(L))
        return;
    if(!ll_has_async_lds_counter(L))
        return;
    if(!rocke_attr_get_int(&op->attrs, "n", &n))
        n = 0;
    ll_check_u16(L, "s_wait_asynccnt", "n", n);
    rocke_ll_need(L, "s.wait.asynccnt");
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.asynccnt(i16 %lld)", (long long)n);
}

static void _op_tile_s_wait_tensorcnt(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t n = 0;
    rocke_ll_require_llvm23_target_fact(L, "s_wait_tensorcnt", ROCKE_LL_FACT_TDM);
    rocke_attr_get_int(&op->attrs, "n", &n);
    ll_check_u16(L, "s_wait_tensorcnt", "n", n);
    rocke_ll_need(L, "s.wait.tensorcnt");
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.tensorcnt(i16 %lld)", (long long)n);
}

static void _op_tile_s_barrier_signal(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t barrier_type = 0;
    rocke_ll_require_llvm23_target_fact(L, "s_barrier_signal", ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    rocke_attr_get_int(&op->attrs, "barrier_type", &barrier_type);
    if(barrier_type < 0 || (uint64_t)barrier_type > UINT32_MAX)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "s_barrier_signal barrier_type must fit unsigned i32");
    rocke_ll_need(L, "s.barrier.signal");
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.s.barrier.signal(i32 %llu)",
                   (unsigned long long)(uint64_t)barrier_type);
}

static void _op_tile_s_barrier_wait(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t barrier_type = 0;
    rocke_ll_require_llvm23_target_fact(L, "s_barrier_wait", ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    rocke_attr_get_int(&op->attrs, "barrier_type", &barrier_type);
    ll_check_u16(L, "s_barrier_wait", "barrier_type", barrier_type);
    rocke_ll_need(L, "s.barrier.wait");
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.barrier.wait(i16 %lld)", (long long)barrier_type);
}

static const char* ll_named_barrier_pointer(rocke_lower_t* L, const char* local, int* addrspace)
{
    if(!rocke_ll_profile_has(L->flavor, ROCKE_LL_CAP_NAMED_BARRIER_AS15))
    {
        *addrspace = 3;
        return local;
    }
    const char* cast = rocke_ll_fresh(L, "barrier.as15");
    rocke_ll_emitf(L, "  %s = addrspacecast ptr addrspace(3) %s to ptr addrspace(15)", cast, local);
    *addrspace = 15;
    return cast;
}

static void ll_named_barrier_count(rocke_lower_t* L,
                                   const rocke_op_t* op,
                                   const char* short_name,
                                   const char* intrinsic)
{
    if(op->num_operands != 2)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s expects barrier and member_count", short_name);
    const rocke_value_t* barrier = op->operands[0];
    const rocke_value_t* count = op->operands[1];
    if(!count->type || count->type->kind != ROCKE_TYPE_SCALAR
       || count->type->scalar != ROCKE_SCALAR_I32)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s member_count must be i32", short_name);
    rocke_ll_require_llvm23_target_fact(L, short_name, ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    const char* ptr = ll_named_barrier_ptr(L, short_name, barrier);
    int addrspace = 3;
    ptr = ll_named_barrier_pointer(L, ptr, &addrspace);
    rocke_ll_need(L, intrinsic);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.%s(ptr addrspace(%d) %s, i32 %s)",
                   intrinsic,
                   addrspace,
                   ptr,
                   rocke_ll_operand(L, count));
}

static void _op_tile_s_barrier_init(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_named_barrier_count(L, op, "s_barrier_init", "s.barrier.init");
}

static void _op_tile_s_barrier_signal_var(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_named_barrier_count(L, op, "s_barrier_signal_var", "s.barrier.signal.var");
}

static void ll_named_barrier_one(rocke_lower_t* L,
                                 const rocke_op_t* op,
                                 const char* short_name,
                                 const char* intrinsic)
{
    if(op->num_operands != 1)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s expects one barrier pointer", short_name);
    rocke_ll_require_llvm23_target_fact(L, short_name, ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    const char* ptr = ll_named_barrier_ptr(L, short_name, op->operands[0]);
    int addrspace = 3;
    ptr = ll_named_barrier_pointer(L, ptr, &addrspace);
    rocke_ll_need(L, intrinsic);
    rocke_ll_emitf(
        L, "  call void @llvm.amdgcn.%s(ptr addrspace(%d) %s)", intrinsic, addrspace, ptr);
}

static void _op_tile_s_barrier_join(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_named_barrier_one(L, op, "s_barrier_join", "s.barrier.join");
}

static void _op_tile_s_wakeup_barrier(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_named_barrier_one(L, op, "s_wakeup_barrier", "s.wakeup.barrier");
}

static void _op_tile_s_barrier_leave(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t barrier_type = 0;
    rocke_ll_require_llvm23_target_fact(L, "s_barrier_leave", ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    rocke_attr_get_int(&op->attrs, "barrier_type", &barrier_type);
    ll_check_u16(L, "s_barrier_leave", "barrier_type", barrier_type);
    rocke_ll_need(L, "s.barrier.leave");
    rocke_ll_emitf(
        L, "  call void @llvm.amdgcn.s.barrier.leave(i16 %lld)", (long long)barrier_type);
}

static void _op_tile_asyncmark(rocke_lower_t* L, const rocke_op_t* op)
{
    (void)op;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_need(L, "asyncmark");
    /* Operand-less on purpose: valid on llvm23; llvm24 adds a trailing i32 stages immarg and
     * auto-upgrades this form to 0 (all stages). */
    rocke_ll_emit(L, "  call void @llvm.amdgcn.asyncmark()");
}

static void _op_tile_wait_asyncmark(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t n = 0;
    if(!rocke_ll_live(L))
        return;
    if(!rocke_attr_get_int(&op->attrs, "n", &n))
        n = 0;
    ll_check_u16(L, "wait_asyncmark", "n", n);
    rocke_ll_need(L, "wait.asyncmark");
    /* No stages operand on purpose: valid on llvm23; llvm24 adds a trailing i32 stages immarg
     * and auto-upgrades this form to 0 (all stages). */
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.wait.asyncmark(i16 %lld)", (long long)n);
}

static void _op_tile_s_wait_event(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t imm = 0;
    if(!rocke_ll_live(L))
        return;
    if(!rocke_attr_get_int(&op->attrs, "imm", &imm))
        imm = 0;
    ll_check_u16(L, "s_wait_event", "imm", imm);
    rocke_ll_need(L, "s.wait.event");
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.wait.event(i16 %lld)", (long long)imm);
}

static void _op_tile_s_prefetch_inst(rocke_lower_t* L, const rocke_op_t* op)
{
    const char* ptr_ty = NULL;
    int space;
    if(!rocke_ll_live(L))
        return;
    space = rocke_ll_anyptr_space(L,
                                  "s_prefetch_inst",
                                  op->operands[0],
                                  ROCKE_LL_S_PREFETCH_INST_PTR_TYPES,
                                  ROCKE_LL_S_PREFETCH_INST_PTR_TYPES_COUNT,
                                  &ptr_ty);
    rocke_ll_need(L, rocke_arena_printf(&L->arena, "s.prefetch.inst.p%d", space));
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.s.prefetch.inst.p%d(%s %s, i32 %s)",
                   space,
                   ptr_ty,
                   rocke_ll_operand(L, op->operands[0]),
                   rocke_ll_operand(L, op->operands[1]));
}

/* ----- gfx1250 data prefetch (Python _op_tile_s_setreg .. _op_tile_flat_prefetch) ----- */

static int64_t ll_check_cachepolicy(rocke_lower_t* L, const rocke_op_t* op, const char* name)
{
    int64_t cp = 0;
    rocke_attr_get_int(&op->attrs, "cachepolicy", &cp);
    if(cp < 0 || cp > 31)
        rocke_ll_fail(
            L, ROCKE_ERR_VALUE, "%s cachepolicy must be in 0..31, got %lld", name, (long long)cp);
    return cp;
}

static void ll_expect_operands(rocke_lower_t* L, const rocke_op_t* op, const char* name, int n)
{
    if(op->num_operands != n)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s expects %d operand(s)", name, n);
}

static void _op_tile_s_setreg(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t simm16 = 0;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(L, "s_setreg", ROCKE_LL_FACT_GFX12_CDNA_FAMILY);
    ll_expect_operands(L, op, "s_setreg", 1);
    rocke_attr_get_int(&op->attrs, "simm16", &simm16);
    ll_check_u16(L, "s_setreg", "simm16", simm16);
    rocke_ll_need(L, "s.setreg");
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.s.setreg(i32 %lld, i32 %s)",
                   (long long)simm16,
                   rocke_ll_operand(L, op->operands[0]));
}

static void _op_tile_s_prefetch_data(rocke_lower_t* L, const rocke_op_t* op)
{
    const char* ptr_ty = NULL;
    int space;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(L, "s_prefetch_data", ROCKE_LL_FACT_SCALAR_DATA_PREFETCH);
    ll_expect_operands(L, op, "s_prefetch_data", 2);
    space = rocke_ll_anyptr_space(L,
                                  "s_prefetch_data",
                                  op->operands[0],
                                  ROCKE_LL_S_PREFETCH_DATA_PTR_TYPES,
                                  ROCKE_LL_S_PREFETCH_DATA_PTR_TYPES_COUNT,
                                  &ptr_ty);
    rocke_ll_need(L, rocke_arena_printf(&L->arena, "s.prefetch.data.p%d", space));
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.s.prefetch.data.p%d(%s %s, i32 %s)",
                   space,
                   ptr_ty,
                   rocke_ll_operand(L, op->operands[0]),
                   rocke_ll_operand(L, op->operands[1]));
}

static void _op_tile_s_buffer_prefetch_data(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t offset = 0;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(
        L, "s_buffer_prefetch_data", ROCKE_LL_FACT_SCALAR_DATA_PREFETCH);
    ll_expect_operands(L, op, "s_buffer_prefetch_data", 2);
    rocke_attr_get_int(&op->attrs, "offset", &offset);
    if(offset < INT32_MIN || offset > INT32_MAX)
        rocke_ll_fail(L,
                      ROCKE_ERR_VALUE,
                      "s_buffer_prefetch_data offset must fit signed i32, got %lld",
                      (long long)offset);
    rocke_ll_need(L, "s.buffer.prefetch.data");
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.s.buffer.prefetch.data("
                   "ptr addrspace(8) %s, i32 %lld, i32 %s)",
                   rocke_ll_operand(L, op->operands[0]),
                   (long long)offset,
                   rocke_ll_operand(L, op->operands[1]));
}

static void _op_tile_global_prefetch(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t cp;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(L, "global_prefetch", ROCKE_LL_FACT_GLOBAL_PREFETCH);
    ll_expect_operands(L, op, "global_prefetch", 1);
    rocke_ll_require_global_header_ptr(L, "global_prefetch", op->operands[0], "ptr");
    cp = ll_check_cachepolicy(L, op, "global_prefetch");
    rocke_ll_need(L, "global.prefetch");
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.global.prefetch(ptr addrspace(1) %s, i32 %lld)",
                   rocke_ll_operand(L, op->operands[0]),
                   (long long)cp);
}

static void _op_tile_flat_prefetch(rocke_lower_t* L, const rocke_op_t* op)
{
    int64_t cp;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(L, "flat_prefetch", ROCKE_LL_FACT_GLOBAL_PREFETCH);
    ll_expect_operands(L, op, "flat_prefetch", 1);
    rocke_ll_require_header_ptr(L, "flat_prefetch", op->operands[0], "ptr", "flat", "ptr");
    cp = ll_check_cachepolicy(L, op, "flat_prefetch");
    rocke_ll_need(L, "flat.prefetch");
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.flat.prefetch(ptr %s, i32 %lld)",
                   rocke_ll_operand(L, op->operands[0]),
                   (long long)cp);
}

/* ----- gfx1250 workgroup clusters (Python _lower_cluster_read .. _op_tile_cluster_barrier) ----- */

/* `stem` is the intrinsic name after `llvm.amdgcn.`; per-axis intrinsics pass
 * with_axis and get `.<axis>` appended (required axis attr). */
static void ll_lower_cluster_read(rocke_lower_t* L,
                                  const rocke_op_t* op,
                                  const char* short_name,
                                  const char* stem,
                                  bool with_axis)
{
    const rocke_value_t* res = ll_result(op);
    char key[64];
    if(!rocke_ll_live(L) || !res)
        return;
    rocke_ll_require_llvm23_target_fact(L, short_name, ROCKE_LL_FACT_CLUSTER_LAUNCH);
    if(op->num_operands != 0)
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s takes no operands", short_name);
    if(with_axis)
    {
        const char* axis = rocke_attr_get_str(&op->attrs, "axis");
        if(axis == NULL)
        {
            rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s requires an axis attr", short_name);
            return;
        }
        if(strcmp(axis, "x") != 0 && strcmp(axis, "y") != 0 && strcmp(axis, "z") != 0)
            rocke_ll_fail(
                L, ROCKE_ERR_VALUE, "%s axis must be x, y, or z, got '%s'", short_name, axis);
        snprintf(key, sizeof key, "%s.%s", stem, axis);
    }
    else
    {
        snprintf(key, sizeof key, "%s", stem);
    }
    rocke_ll_need(L, key);
    rocke_ll_emitf(L, "  %s = call i32 @llvm.amdgcn.%s()", res->name, key);
}

static void _op_gpu_cluster_id(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_lower_cluster_read(L, op, "cluster_id", "cluster.id", true);
}

static void _op_gpu_cluster_workgroup_id(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_lower_cluster_read(L, op, "cluster_workgroup_id", "cluster.workgroup.id", true);
}

static void _op_gpu_cluster_workgroup_max_id(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_lower_cluster_read(L, op, "cluster_workgroup_max_id", "cluster.workgroup.max.id", true);
}

static void _op_gpu_cluster_workgroup_flat_id(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_lower_cluster_read(L, op, "cluster_workgroup_flat_id", "cluster.workgroup.flat.id", false);
}

static void _op_gpu_cluster_workgroup_max_flat_id(rocke_lower_t* L, const rocke_op_t* op)
{
    ll_lower_cluster_read(
        L, op, "cluster_workgroup_max_flat_id", "cluster.workgroup.max.flat.id", false);
}

/* Release/acquire at cluster scope around the LLVM cluster barrier. The
 * intrinsic expands to a workgroup barrier followed by one signal per
 * workgroup on the cluster barrier; waves never signal it directly. */
static void _op_tile_cluster_barrier(rocke_lower_t* L, const rocke_op_t* op)
{
    (void)op;
    if(!rocke_ll_live(L))
        return;
    rocke_ll_require_llvm23_target_fact(L, "cluster_barrier", ROCKE_LL_FACT_CLUSTER_LAUNCH);
    rocke_ll_need(L, "s.cluster.barrier");
    rocke_ll_emit(L, "  fence syncscope(\"cluster\") release");
    rocke_ll_emit(L, "  call void @llvm.amdgcn.s.cluster.barrier()");
    rocke_ll_emit(L, "  fence syncscope(\"cluster\") acquire");
}

/* Python _op_tile_iglp_opt. */
static void _op_tile_iglp_opt(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    rocke_ll_need(L, "iglp.opt");
    int64_t level = 0;
    rocke_attr_get_int(&op->attrs, "level", &level);
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.iglp.opt(i32 %lld)", (long long)level);
}

/* Python _op_tile_sched_barrier. */
static void _op_tile_sched_barrier(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    rocke_ll_need(L, "sched.barrier");
    int64_t mask = 0;
    rocke_attr_get_int(&op->attrs, "mask", &mask);
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.sched.barrier(i32 %lld)", (long long)mask);
}

/* Python _op_tile_sched_group_barrier. */
static void _op_tile_sched_group_barrier(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    rocke_ll_need(L, "sched.group.barrier");
    int64_t mask = 0, count = 0, group = 0;
    rocke_attr_get_int(&op->attrs, "mask", &mask);
    rocke_attr_get_int(&op->attrs, "count", &count);
    rocke_attr_get_int(&op->attrs, "group", &group);
    rocke_ll_emitf(L,
                   "  call void @llvm.amdgcn.sched.group.barrier("
                   "i32 %lld, i32 %lld, i32 %lld)",
                   (long long)mask,
                   (long long)count,
                   (long long)group);
}

/* Python _op_tile_s_setprio. */
static void _op_tile_s_setprio(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    rocke_ll_need(L, "s.setprio");
    int64_t level = 0;
    rocke_attr_get_int(&op->attrs, "level", &level);
    rocke_ll_emitf(L, "  call void @llvm.amdgcn.s.setprio(i16 %lld)", (long long)level);
}

/* Python _op_tile_trap. */
static void _op_tile_trap(rocke_lower_t* L, const rocke_op_t* op)
{
    char err[64];
    if(!rocke_ll_live(L))
    {
        return;
    }
    if(const char* error = rocke_i_trap_op_error(op, err, sizeof err))
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", error);
        return;
    }
    rocke_ll_need(L, "trap");
    rocke_ll_emitf(L, "  call void @llvm.trap()");
}

/* Python _op_tile_gpu_check_failed: store 1 to the kernel's GPU-check word,
 * then return from the kernel, which ends the block like cf.return. Not a
 * trap: a taken trap does not let the process carry on (tile.trap in
 * dsl_docs/reference/op_vocabulary.md), while a returned lane lets the launch
 * complete. */
static void _op_tile_gpu_check_failed(rocke_lower_t* L, const rocke_op_t* op)
{
    char err[64];
    if(!rocke_ll_live(L))
    {
        return;
    }
    if(const char* error = rocke_i_gpu_check_failed_op_error(op, err, sizeof err))
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", error);
        return;
    }
    L->gpu_check_word = rocke_i_gpu_check_word_symbol(&L->arena, L->kernel ? L->kernel->name : "");
    rocke_ll_emitf(L,
                   "  store atomic i32 1, ptr addrspace(1) @%s syncscope(\"agent\") monotonic, "
                   "align 4",
                   L->gpu_check_word);
    rocke_ll_emit(L, " ret void");
    rocke_ll_block_t* cur = rocke_ll_current(L);
    if(cur)
    {
        cur->terminated = true;
    }
}

/* ======================================================================== */
/* scf.* / cf.* control flow                                                */
/* ======================================================================== */

/* The loop's num_iter_args, which rocke_i_scf_for_error (run by _op_scf_for
 * before either lowering path) has checked against the init operands, the
 * iter_args metadata list and the results. */
static int64_t ll_num_iter_args(const rocke_op_t* op)
{
    int64_t num_iter = 0;
    rocke_attr_get_int(&op->attrs, "num_iter_args", &num_iter);
    return num_iter;
}

/* The "name" of the i-th iter_args metadata map: op.attrs["iter_args"][i]
 * ["name"] in Python. rocke_i_scf_for_error (run by _op_scf_for before either
 * lowering path) has checked that the list holds one map per carried value,
 * each with a non-empty name. */
static const char* ll_iter_name(const rocke_op_t* op, int i)
{
    return rocke_attr_get_str(rocke_attr_get(&op->attrs, "iter_args")->u.list.items[i], "name");
}

/* Render the LLVM type of the value iter_arg `i` carries. */
static const char* ll_iter_llvm_type(rocke_lower_t* L, const rocke_op_t* op, int i)
{
    const rocke_type_t* type = op->operands[3 + i]->type;
    if(type->kind == ROCKE_TYPE_VECTOR)
    {
        if(type->count <= 0)
        {
            rocke_ll_fail(L,
                          ROCKE_ERR_VALUE,
                          "scf.for loop-carried vector type '%s' must have a positive width",
                          type->name);
        }
        if(!type->elem || type->elem->kind != ROCKE_TYPE_SCALAR)
        {
            rocke_ll_fail(L,
                          ROCKE_ERR_NOTIMPL,
                          "scf.for loop-carried type '%s' is unsupported; expected a scalar or "
                          "vector of scalar values",
                          type->name);
        }
    }
    else if(type->kind != ROCKE_TYPE_SCALAR)
    {
        rocke_ll_fail(L,
                      ROCKE_ERR_NOTIMPL,
                      "scf.for loop-carried type '%s' is unsupported; expected a scalar or "
                      "vector of scalar values",
                      type->name);
    }
    return rocke_ll_llvm_type(L, type);
}

/* One (Value*, saved-name) record of a loop lowering's name renaming. */
typedef struct ll_rename
{
    rocke_value_t* val;
    const char* saved;
} ll_rename_t;

/* The renaming of the kernel's values while a loop body lowers (Python: the
 * try/finally around lower_region). The new names live in L->arena, which the
 * lowerer frees when it returns, so every saved name is restored when the
 * scope ends -- also when the body's lowering fails (rocke_ll_fail throws) --
 * and a failed lowering never leaves a value naming freed memory. */
struct ll_rename_scope
{
    rocke_lower_t* L;
    ROCKE_VEC(ll_rename_t) renames;

    explicit ll_rename_scope(rocke_lower_t* lowerer)
        : L(lowerer)
    {
        rocke_vec_init(&renames);
    }
    ~ll_rename_scope()
    {
        restore();
    }
    ll_rename_scope(const ll_rename_scope&) = delete;
    ll_rename_scope& operator=(const ll_rename_scope&) = delete;

    /* Save `value`'s name and give it `name`. The record is kept before the
     * name changes, so a failed save leaves the value as it was. */
    void rename(rocke_value_t* value, const char* name)
    {
        const ll_rename_t record = {value, value->name};
        int rc = 0;
        rocke_vec_push(&L->arena, &renames, record, rc);
        if(rc != 0)
        {
            rocke_ll_fail(L, ROCKE_ERR_OOM, "scf.for: arena OOM");
        }
        value->name = name;
    }

    /* Give every renamed value its saved name back. */
    void restore()
    {
        for(size_t k = 0; k < renames.len; k++)
        {
            renames.data[k].val->name = renames.data[k].saved;
        }
        renames.len = 0;
    }
};

/* True when an earlier rolled scf.for's header defined `name` + `suffix`. */
static bool
    ll_loop_header_name_defined(const rocke_lower_t* L, const char* name, const char* suffix)
{
    const size_t name_len = strlen(name);
    for(size_t i = 0; i < L->loop_header_names.len; i++)
    {
        const char* defined = L->loop_header_names.data[i];
        if(strncmp(defined, name, name_len) == 0 && strcmp(defined + name_len, suffix) == 0)
        {
            return true;
        }
    }
    return false;
}

/* True when an earlier rolled scf.for's header defined the induction variable
 * `iv_name` or a carried value of `op`, with `suffix` added. */
static bool ll_any_loop_header_name_defined(const rocke_lower_t* L,
                                            const rocke_op_t* op,
                                            const char* iv_name,
                                            int64_t num_iter,
                                            const char* suffix)
{
    if(ll_loop_header_name_defined(L, iv_name, suffix))
    {
        return true;
    }
    for(int i = 0; i < (int)num_iter; i++)
    {
        if(ll_loop_header_name_defined(L, ll_iter_name(op, i), suffix))
        {
            return true;
        }
    }
    return false;
}

/* Record `name` + `suffix` as defined by a rolled scf.for's header. */
static void ll_record_loop_header_name(rocke_lower_t* L, const char* name, const char* suffix)
{
    int rc = 0;
    rocke_vec_push(
        &L->arena, &L->loop_header_names, rocke_arena_printf(&L->arena, "%s%s", name, suffix), rc);
    if(rc != 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "scf.for: arena OOM");
    }
}

/* Python _claim_loop_header_names: the suffix the rolled scf.for `op` adds to
 * the names its header defines (its induction variable and carried values),
 * recording the names it defines. A loop names these values itself, so two
 * loops of one kernel may share a name: loops side by side, or a loop lowered
 * once per trip of an unrolled loop around it. LLVM needs every name defined
 * once, so the first loop to define a name keeps it, and a loop that would
 * define a name again adds ".<header_label>" (unique in the kernel) to all of
 * its names. An earlier loop may have named a value like that itself
 * ("%acc.for.header.5"), so while a suffixed name is still taken the loop adds
 * ".<header_label>.<n>" instead, for the first n = 1, 2, ... that leaves all of
 * its names free. */
static const char* ll_claim_loop_header_names(rocke_lower_t* L,
                                              const rocke_op_t* op,
                                              const char* iv_name,
                                              int64_t num_iter,
                                              const char* header_label)
{
    const char* suffix = "";
    for(int attempt = 0; ll_any_loop_header_name_defined(L, op, iv_name, num_iter, suffix);
        attempt++)
    {
        suffix = attempt == 0 ? rocke_arena_printf(&L->arena, ".%s", header_label)
                              : rocke_arena_printf(&L->arena, ".%s.%d", header_label, attempt);
        if(!suffix)
        {
            rocke_ll_fail(L, ROCKE_ERR_OOM, "scf.for: arena OOM");
        }
    }
    ll_record_loop_header_name(L, iv_name, suffix);
    for(int i = 0; i < (int)num_iter; i++)
    {
        ll_record_loop_header_name(L, ll_iter_name(op, i), suffix);
    }
    return suffix;
}

/* Python _ops_in_region: every op of `region` in order, each followed by the
 * ops of the regions nested in it, to any depth. Returns an arena array of
 * *out_count ops. */
static void ll_count_ops_in_region(const rocke_region_t* region, int* count)
{
    if(!region)
    {
        return;
    }
    for(int i = 0; i < region->num_ops; i++)
    {
        const rocke_op_t* op = region->ops[i];
        (*count)++;
        for(int r = 0; r < op->num_regions; r++)
        {
            ll_count_ops_in_region(op->regions[r], count);
        }
    }
}

static void ll_fill_ops_in_region(const rocke_region_t* region, const rocke_op_t** ops, int* n)
{
    if(!region)
    {
        return;
    }
    for(int i = 0; i < region->num_ops; i++)
    {
        const rocke_op_t* op = region->ops[i];
        ops[(*n)++] = op;
        for(int r = 0; r < op->num_regions; r++)
        {
            ll_fill_ops_in_region(op->regions[r], ops, n);
        }
    }
}

static const rocke_op_t**
    ll_ops_in_region(rocke_lower_t* L, const rocke_region_t* region, int* out_count)
{
    int count = 0;
    ll_count_ops_in_region(region, &count);
    const rocke_op_t** ops = (const rocke_op_t**)rocke_arena_alloc(
        &L->arena, sizeof(const rocke_op_t*) * (size_t)(count > 0 ? count : 1));
    if(!ops)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "scf.for: arena OOM");
    }
    int n = 0;
    ll_fill_ops_in_region(region, ops, &n);
    *out_count = n;
    return ops;
}

/* Python _loop_block_values: the induction variable and the carried values of
 * the scf.for `loop` that its body reads, nested regions included. The loop
 * does not hold these values; they are found as operands of the body's ops. A
 * value the body never reads is not returned (*out_iv is then NULL). Fills
 * `carried` (room for the loop's iter-arg count) and returns how many. */
static int ll_loop_block_values(rocke_lower_t* L,
                                const rocke_op_t* loop,
                                int64_t num_iter,
                                rocke_value_t** out_iv,
                                rocke_value_t** carried)
{
    const char* iv_name = rocke_attr_get_str(&loop->attrs, "iv");
    *out_iv = NULL;
    int n_carried = 0;
    int n_ops = 0;
    const rocke_op_t** ops = ll_ops_in_region(L, loop->regions[0], &n_ops);
    for(int bi = 0; bi < n_ops; bi++)
    {
        const rocke_op_t* bop = ops[bi];
        for(int oi = 0; oi < bop->num_operands; oi++)
        {
            rocke_value_t* operand = bop->operands[oi];
            if(!operand || !operand->name || operand->op != loop)
            {
                continue;
            }
            if(iv_name && strcmp(operand->name, iv_name) == 0)
            {
                *out_iv = operand;
                continue;
            }
            bool is_carried = false;
            for(int mi = 0; mi < (int)num_iter; mi++)
            {
                if(strcmp(operand->name, ll_iter_name(loop, mi)) == 0)
                {
                    is_carried = true;
                    break;
                }
            }
            bool present = false;
            for(int k = 0; k < n_carried; k++)
            {
                if(carried[k] == operand)
                {
                    present = true;
                    break;
                }
            }
            if(is_carried && !present && n_carried < (int)num_iter)
            {
                carried[n_carried++] = operand;
            }
        }
    }
    return n_carried;
}

/* Python _lower_normal_for: header / body / latch / exit CFG with phi nodes.
 *
 *     num_iter = int(attrs.get("num_iter_args", 0))
 *     lower, upper, step = operands[:3]; iter_inits = operands[3:3+num_iter]
 *     iter_meta = attrs.get("iter_args", []); iv_name = attrs["iv"]
 *     iv_ty = _llvm_type(lower.type)
 *     pred_block = self._current().label
 *     header = self._new_block("for.header")
 *     self._blocks[-2].emit(f"  br label %{header.label}"); blocks[-2].terminated = True
 *     header.emit(f"  {iv_name} = phi {iv_ty} [ {lower}, %{pred_block} ], "
 *                 f"[ %iv.next.{header.label}, %FOR_LATCH ]")
 *     for meta, init, ll_ty in zip(iter_meta, iter_inits, iter_llvm_types):
 *         header.emit(f"  {meta['name']} = phi {ll_ty} [ {init}, %{pred_block} ], "
 *                     f"[ {meta['name']}.next.{header.label}, %FOR_LATCH ]")
 *     cmp = fresh("cmp")
 *     header.emit(f"  {cmp} = icmp slt {iv_ty} {iv_name}, {upper}")
 *     body = self._new_block("for.body")
 *     header.emit(f"  br i1 {cmp}, label %{body.label}, label %FOR_EXIT")
 *     header.terminated = True
 *     self._yield_stack.append([]); self.lower_region(op.regions[0])
 *     last_body = self._current(); latch = self._new_block("for.latch")
 *     last_body.emit(f"  br label %{latch.label}"); last_body.terminated = True
 *     yielded = self._yield_stack.pop()
 *     iv_next = f"%iv.next.{header.label}"
 *     latch.emit(f"  {iv_next} = add nsw {iv_ty} {iv_name}, {step}")
 *     for meta, yld, ll_ty in zip(iter_meta, yielded, iter_llvm_types):
 *         latch.emit(f"  {meta['name']}.next.{header.label} = bitcast {ll_ty} {yld} to {ll_ty}")
 *     latch.emit(f"  br label %{header.label}"); latch.terminated = True
 *     exit_blk = self._new_block("for.exit")
 *     for line in header.lines: replace %FOR_LATCH->%latch ; %FOR_EXIT->%exit
 *     for meta, result, ll_ty in zip(iter_meta, op.results, iter_llvm_types):
 *         exit_blk.emit(f"  {result.name} = bitcast {ll_ty} {meta['name']} to {ll_ty}")
 *
 * When an earlier loop already defined one of this loop's names, iv_name and
 * every meta['name'] above take a suffix (ll_claim_loop_header_names); the
 * body's reads of them are renamed to match while it lowers.
 */
void rocke_ll_lower_normal_for(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || op->num_operands < 3)
    {
        return;
    }
    const int64_t num_iter = ll_num_iter_args(op);
    const rocke_value_t* lower = op->operands[0];
    const rocke_value_t* upper = op->operands[1];
    const rocke_value_t* step = op->operands[2];
    const char* iv_attr = rocke_attr_get_str(&op->attrs, "iv");
    if(!iv_attr)
    {
        rocke_ll_fail(L, ROCKE_ERR_KEY, "scf.for: missing iv attr");
    }
    const char* iv_ty = rocke_ll_llvm_type(L, lower->type);

    rocke_ll_block_t* pred = rocke_ll_current(L);
    const char* pred_block = pred ? pred->label : "";

    rocke_ll_block_t* header = rocke_ll_new_block(L, "for.header");
    /* self._blocks[-2] is the block just before the freshly-pushed header. */
    rocke_ll_block_t* prev_blk = rocke_ll_block_at(L, rocke_ll_block_count(L) - 2);
    if(prev_blk && header)
    {
        rocke_ll_block_emitf(L, prev_blk, "  br label %%%s", header->label);
        prev_blk->terminated = true;
    }

    const char* suffix = ll_claim_loop_header_names(L, op, iv_attr, num_iter, header->label);
    const char* iv_name = rocke_arena_printf(&L->arena, "%s%s", iv_attr, suffix);

    rocke_ll_block_emitf(L,
                         header,
                         "  %s = phi %s [ %s, %%%s ], "
                         "[ %%iv.next.%s, %%FOR_LATCH ]",
                         iv_name,
                         iv_ty,
                         rocke_ll_operand(L, lower),
                         pred_block,
                         header->label);
    for(int i = 0; i < (int)num_iter; i++)
    {
        const char* mname = ll_iter_name(op, i);
        const rocke_value_t* init = op->operands[3 + i];
        const char* ll_ty = ll_iter_llvm_type(L, op, i);
        const char* name = rocke_arena_printf(&L->arena, "%s%s", mname, suffix);
        rocke_ll_block_emitf(L,
                             header,
                             "  %s = phi %s [ %s, %%%s ], "
                             "[ %s.next.%s, %%FOR_LATCH ]",
                             name,
                             ll_ty,
                             rocke_ll_operand(L, init),
                             pred_block,
                             name,
                             header->label);
    }

    const char* cmp = rocke_ll_fresh(L, "cmp");
    rocke_ll_block_emitf(
        L, header, "  %s = icmp slt %s %s, %s", cmp, iv_ty, iv_name, rocke_ll_operand(L, upper));

    rocke_ll_block_t* body = rocke_ll_new_block(L, "for.body");
    rocke_ll_block_emitf(L, header, "  br i1 %s, label %%%s, label %%FOR_EXIT", cmp, body->label);
    header->terminated = true;

    /* Rename the body's reads of the header's values to the names defined
     * above while the body lowers. */
    rocke_value_t* iv_value = NULL;
    rocke_value_t** carried_values = (rocke_value_t**)rocke_arena_alloc(
        &L->arena, sizeof(rocke_value_t*) * (size_t)(num_iter > 0 ? num_iter : 1));
    if(!carried_values)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "scf.for: arena OOM");
    }
    const int n_carried = ll_loop_block_values(L, op, num_iter, &iv_value, carried_values);
    ll_rename_scope block_renames(L);
    if(suffix[0])
    {
        if(iv_value)
        {
            block_renames.rename(iv_value,
                                 rocke_arena_printf(&L->arena, "%s%s", iv_value->name, suffix));
        }
        for(int k = 0; k < n_carried; k++)
        {
            block_renames.rename(
                carried_values[k],
                rocke_arena_printf(&L->arena, "%s%s", carried_values[k]->name, suffix));
        }
    }

    rocke_ll_yield_push(L);
    rocke_ll_lower_region(L, op->regions[0]);
    block_renames.restore();

    rocke_ll_block_t* last_body = rocke_ll_current(L);
    rocke_ll_block_t* latch = rocke_ll_new_block(L, "for.latch");
    if(last_body && latch)
    {
        rocke_ll_block_emitf(L, last_body, "  br label %%%s", latch->label);
        last_body->terminated = true;
    }

    /* The body yields num_iter values, once: rocke_i_scf_for_error checked it. */
    const char* const* yielded = NULL;
    rocke_ll_yield_pop(L, &yielded, NULL);

    rocke_ll_block_emitf(L,
                         latch,
                         "  %%iv.next.%s = add nsw %s %s, %s",
                         header->label,
                         iv_ty,
                         iv_name,
                         rocke_ll_operand(L, step));
    for(int i = 0; i < (int)num_iter; i++)
    {
        const char* mname = ll_iter_name(op, i);
        const char* ll_ty = ll_iter_llvm_type(L, op, i);
        rocke_ll_block_emitf(L,
                             latch,
                             "  %s%s.next.%s = bitcast %s %s to %s",
                             mname,
                             suffix,
                             header->label,
                             ll_ty,
                             yielded ? yielded[i] : "",
                             ll_ty);
    }
    rocke_ll_block_emitf(L, latch, "  br label %%%s", header->label);
    latch->terminated = true;

    rocke_ll_block_t* exit_blk = rocke_ll_new_block(L, "for.exit");
    if(exit_blk)
    {
        const char* latch_repl = rocke_arena_printf(&L->arena, "%%%s", latch->label);
        const char* exit_repl = rocke_arena_printf(&L->arena, "%%%s", exit_blk->label);
        ll_block_replace(L, header, "%FOR_LATCH", latch_repl);
        ll_block_replace(L, header, "%FOR_EXIT", exit_repl);
        for(int i = 0; i < (int)num_iter; i++)
        {
            const char* mname = ll_iter_name(op, i);
            const char* ll_ty = ll_iter_llvm_type(L, op, i);
            const rocke_value_t* result = op->results[i];
            rocke_ll_block_emitf(L,
                                 exit_blk,
                                 "  %s = bitcast %s %s%s to %s",
                                 result->name,
                                 ll_ty,
                                 mname,
                                 suffix,
                                 ll_ty);
        }
    }
}

/* Python _lower_unrolled_for: straight-line replication of the body for
 * constant bounds. See the Python source for the full strategy comment; the
 * mechanics ported here are:
 *
 *   - eval constant lower/upper/step -> trip_count = (upper-lower)//step;
 *     with no trip, apply the body's loop and if/else rules
 *     (rocke_i_check_control_flow)
 *   - current_iter_values[meta.name] = operand(init)
 *   - find the IV + iter-arg Value objects by scanning the operands of every
 *     body op, nested regions included (ll_loop_block_values)
 *   - detect a trailing tile.sync (second-last region op) when
 *     attrs["elide_trailing_barrier"] (default True)
 *   - per iteration: emit `iv_const = add iv_ty 0, iv_value`, rename the IV +
 *     iter-arg objects + ALL body op results (nested regions included) but
 *     tile.smem_alloc handles to `%base.unrollN`, set the elide marker on
 *     non-final trips, lower the region under a yield frame, thread yielded
 *     values into current_iter_values, restore names (ll_rename_scope)
 *   - bind op.results to the final current_iter_values via bitcast
 *
 * The Value.name fields are `const char*`; the Python rebinds them in place, so
 * we cast away const for the duration of each trip and restore afterwards. */
void rocke_ll_lower_unrolled_for(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || op->num_operands < 3)
    {
        return;
    }
    const int64_t num_iter = ll_num_iter_args(op);
    const rocke_value_t* lower = op->operands[0];
    const rocke_value_t* upper = op->operands[1];
    const rocke_value_t* step = op->operands[2];
    const char* iv_name = rocke_attr_get_str(&op->attrs, "iv");
    if(!iv_name)
    {
        rocke_ll_fail(L, ROCKE_ERR_KEY, "scf.for: missing iv attr");
    }
    const rocke_region_t* body = op->regions[0];

    /* current_iter_values: name -> current LLVM operand string. Indexed
     * parallel to iter_meta (0..num_iter-1). */
    const char** current_iter_values = NULL;
    if(num_iter > 0)
    {
        current_iter_values
            = (const char**)rocke_arena_alloc(&L->arena, sizeof(const char*) * (size_t)num_iter);
        if(!current_iter_values)
        {
            rocke_ll_fail(L, ROCKE_ERR_OOM, "unrolled_for: arena OOM");
        }
        for(int i = 0; i < (int)num_iter; i++)
        {
            current_iter_values[i] = rocke_ll_operand(L, op->operands[3 + i]);
        }
    }

    int64_t lower_val = rocke_ll_eval_constant(L, lower);
    int64_t upper_val = rocke_ll_eval_constant(L, upper);
    int64_t step_val = rocke_ll_eval_constant(L, step);
    if(step_val == 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "unrolled_for: zero step");
    }
    int64_t trip_count = (upper_val - lower_val) / step_val;
    if(trip_count <= 0)
    {
        /* No trip lowers the body, so apply the loop and if/else rules it
         * would meet. */
        char err[ROCKE_ERR_MSG_CAP];
        const rocke_status_t status = rocke_i_check_control_flow(body, err, sizeof err);
        if(status != ROCKE_OK)
        {
            rocke_ll_fail(L, status, "%s", err);
        }
    }

    /* The IV + iter-arg Value objects the body reads, nested regions included. */
    rocke_value_t* iv_value_obj = NULL;
    rocke_value_t** iter_value_objs
        = num_iter > 0 ? (rocke_value_t**)rocke_arena_alloc(
                             &L->arena, sizeof(rocke_value_t*) * (size_t)num_iter)
                       : NULL;
    if(num_iter > 0 && !iter_value_objs)
    {
        rocke_ll_fail(L, ROCKE_ERR_OOM, "unrolled_for: arena OOM");
    }
    const int iter_value_count
        = ll_loop_block_values(L, op, num_iter, &iv_value_obj, iter_value_objs);
    int n_body_ops = 0;
    const rocke_op_t** body_ops = ll_ops_in_region(L, body, &n_body_ops);

    /* Trailing tile.sync detection (second-last body op). */
    bool elide_enabled = rocke_attr_get_bool(&op->attrs, "elide_trailing_barrier", true);
    const rocke_op_t* trailing_sync_op = NULL;
    if(elide_enabled && body->num_ops >= 2)
    {
        const rocke_op_t* second_last = body->ops[body->num_ops - 2];
        if(second_last->opcode == ROCKE_OP_TILE_SYNC)
        {
            trailing_sync_op = second_last;
        }
    }

    const char* iv_ty = rocke_ll_llvm_type(L, lower->type);

    for(int64_t iteration = 0; iteration < trip_count; iteration++)
    {
        int64_t iv_value = lower_val + iteration * step_val;
        const char* iv_const_name = rocke_ll_fresh(L, "iv_const");
        rocke_ll_emitf(L, "  %s = add %s 0, %lld", iv_const_name, iv_ty, (long long)iv_value);

        /* This trip's names; restored after the trip. */
        ll_rename_scope trip_renames(L);

        if(iv_value_obj)
        {
            trip_renames.rename(iv_value_obj, iv_const_name);
        }
        /* Rename iter-arg objects to their current operand string. */
        for(int k = 0; k < iter_value_count; k++)
        {
            rocke_value_t* vo = iter_value_objs[k];
            for(int mi = 0; mi < (int)num_iter; mi++)
            {
                const char* mname = ll_iter_name(op, mi);
                if(strcmp(vo->name, mname) == 0)
                {
                    trip_renames.rename(vo, current_iter_values[mi]);
                    break;
                }
            }
        }
        /* Rename all body op results, nested regions included, to %base.unrollN
         * -- except a shared-memory allocation: it names one module-level
         * buffer every trip shares, found by that name (rocke_ll_collect_smem). */
        for(int bi = 0; bi < n_body_ops; bi++)
        {
            const rocke_op_t* bop = body_ops[bi];
            if(bop->opcode == ROCKE_OP_TILE_SMEM_ALLOC)
            {
                continue;
            }
            for(int ri = 0; ri < bop->num_results; ri++)
            {
                rocke_value_t* result = bop->results[ri];
                const char* base = result->name;
                if(base && base[0] == '%')
                {
                    base++;
                }
                trip_renames.rename(
                    result,
                    rocke_arena_printf(
                        &L->arena, "%%%s.unroll%lld", base ? base : "", (long long)iteration));
            }
        }

        bool is_final = (iteration == trip_count - 1);
        L->unroll_elide_sync_op = (trailing_sync_op && !is_final) ? trailing_sync_op : NULL;

        rocke_ll_yield_push(L);
        rocke_ll_lower_region(L, body);
        const char* const* yielded = NULL;
        rocke_ll_yield_pop(L, &yielded, NULL);

        L->unroll_elide_sync_op = NULL;

        trip_renames.restore();

        for(int i = 0; i < (int)num_iter; i++)
        {
            current_iter_values[i] = rocke_arena_strdup(&L->arena, yielded ? yielded[i] : "");
        }
    }

    for(int i = 0; i < (int)num_iter; i++)
    {
        const char* ll_ty = ll_iter_llvm_type(L, op, i);
        const rocke_value_t* result = op->results[i];
        rocke_ll_emitf(
            L, "  %s = bitcast %s %s to %s", result->name, ll_ty, current_iter_values[i], ll_ty);
    }
}

/* Python _op_scf_for: refuse a loop the loop rule refuses
 * (rocke_i_scf_for_error), then pick unrolled vs normal lowering. */
static void _op_scf_for(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    char loop_error[ROCKE_ERR_MSG_CAP];
    const rocke_status_t loop_status = rocke_i_scf_for_error(op, loop_error, sizeof loop_error);
    if(loop_status != ROCKE_OK)
    {
        rocke_ll_fail(L, loop_status, "%s", loop_error);
    }
    if(op->num_operands < 3)
    {
        return;
    }
    bool unroll = rocke_attr_get_bool(&op->attrs, "unroll", false);
    const rocke_value_t* lower = op->operands[0];
    const rocke_value_t* upper = op->operands[1];
    const rocke_value_t* step = op->operands[2];
    if(unroll && rocke_ll_is_constant(lower) && rocke_ll_is_constant(upper)
       && rocke_ll_is_constant(step))
    {
        rocke_ll_lower_unrolled_for(L, op);
    }
    else
    {
        rocke_ll_lower_normal_for(L, op);
    }
}

/* Replace every occurrence of `tok` with `repl` across `blk`'s lines, in place
 * (arena-allocating the rewritten lines). Mirrors the Python
 * `cur.lines[i] = line.replace(tok, repl)` back-patch loop. */
static void
    ll_block_replace(rocke_lower_t* L, rocke_ll_block_t* blk, const char* tok, const char* repl)
{
    if(!blk || !tok || !repl)
    {
        return;
    }
    size_t tok_len = strlen(tok);
    size_t repl_len = strlen(repl);
    for(size_t li = 0; li < blk->lines.len; li++)
    {
        const char* line = blk->lines.data[li];
        if(!line)
        {
            continue;
        }
        /* Count occurrences first to size the output. */
        int n = 0;
        for(const char* p = strstr(line, tok); p; p = strstr(p + tok_len, tok))
        {
            n++;
        }
        if(n == 0)
        {
            continue;
        }
        size_t out_len = strlen(line) + (size_t)n * (repl_len - tok_len);
        char* out = (char*)rocke_arena_alloc(&L->arena, out_len + 1);
        if(!out)
        {
            rocke_ll_fail(L, ROCKE_ERR_OOM, "scf.if: back-patch arena OOM");
        }
        char* w = out;
        const char* s = line;
        const char* p;
        while((p = strstr(s, tok)) != NULL)
        {
            size_t pre = (size_t)(p - s);
            memcpy(w, s, pre);
            w += pre;
            memcpy(w, repl, repl_len);
            w += repl_len;
            s = p + tok_len;
        }
        strcpy(w, s);
        blk->lines.data[li] = out;
    }
}

/* Python _op_tile_exec_and_saveexec: s_and_saveexec_b64 dst, src.
 * exec = exec & src; dst = old exec (i64). */
static void _op_tile_exec_and_saveexec(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || op->num_operands < 1 || op->num_results < 1)
        return;
    const rocke_value_t* mask = op->operands[0];
    const rocke_value_t* res = op->results[0];
    rocke_ll_emitf(L,
                   "  %s = call i64 asm sideeffect "
                   "\"s_and_saveexec_b64 $0, $1\", \"=s,s\"(i64 %s)",
                   res->name,
                   rocke_ll_operand(L, mask));
}

/* Python _op_tile_exec_xor: s_xor_b64 dst, exec, src.
 * dst = exec XOR src (complement mask). */
static void _op_tile_exec_xor(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || op->num_operands < 1 || op->num_results < 1)
        return;
    const rocke_value_t* saved = op->operands[0];
    const rocke_value_t* res = op->results[0];
    rocke_ll_emitf(L,
                   "  %s = call i64 asm sideeffect "
                   "\"s_xor_b64 $0, exec, $1\", \"=s,s\"(i64 %s)",
                   res->name,
                   rocke_ll_operand(L, saved));
}

/* Python _op_tile_exec_or_saveexec: s_or_saveexec_b64 dst, src.
 * exec |= src; dst = old exec (i64). */
static void _op_tile_exec_or_saveexec(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || op->num_operands < 1 || op->num_results < 1)
        return;
    const rocke_value_t* compl_v = op->operands[0];
    const rocke_value_t* res = op->results[0];
    rocke_ll_emitf(L,
                   "  %s = call i64 asm sideeffect "
                   "\"s_or_saveexec_b64 $0, $1\", \"=s,s\"(i64 %s)",
                   res->name,
                   rocke_ll_operand(L, compl_v));
}

/* Python _op_tile_exec_or: s_or_b64 exec, exec, src.
 * Restore exec to all lanes (void, side-effect only). */
static void _op_tile_exec_or(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L) || op->num_operands < 1)
        return;
    const rocke_value_t* saved = op->operands[0];
    rocke_ll_emitf(L,
                   "  call void asm sideeffect "
                   "\"s_or_b64 exec, exec, $0\", \"s\"(i64 %s)",
                   rocke_ll_operand(L, saved));
}

/* Python _op_scf_if: i1 cond branch into a fresh then-block, lower the
 * then-region, then a join block, with a deferred %IF_END placeholder.
 *
 *     (cond,) = op.operands; then_region = op.regions[0]
 *     cur = self._current()
 *     then_blk = self._new_block("if.then")
 *     cur.emit(f"  br i1 {cond}, label %{then_blk.label}, label %IF_END")
 *     cur.terminated = True
 *     self.lower_region(then_region)
 *     then_last = self._current()
 *     end_blk = self._new_block("if.end")
 *     if not then_last.terminated:
 *         then_last.emit(f"  br label %{end_blk.label}"); then_last.terminated = True
 *     for i, line in enumerate(cur.lines):
 *         cur.lines[i] = line.replace("%IF_END", f"%{end_blk.label}")
 *
 * The scf.if has exactly one condition and one region, its then region
 * (rocke_i_scf_if_error), checked before either is read; there is no else
 * region. */
static void _op_scf_if(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    char if_error[ROCKE_ERR_MSG_CAP];
    if(rocke_i_scf_if_error(op, if_error, sizeof if_error))
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", if_error);
        return;
    }
    const rocke_value_t* cond = op->operands[0];
    rocke_ll_block_t* cur = rocke_ll_current(L);
    rocke_ll_block_t* then_blk = rocke_ll_new_block(L, "if.then");
    if(cur && then_blk)
    {
        rocke_ll_block_emitf(L,
                             cur,
                             "  br i1 %s, label %%%s, label %%IF_END",
                             rocke_ll_operand(L, cond),
                             then_blk->label);
        cur->terminated = true;
    }
    rocke_ll_lower_region(L, op->regions[0]);
    rocke_ll_block_t* then_last = rocke_ll_current(L);
    rocke_ll_block_t* end_blk = rocke_ll_new_block(L, "if.end");
    if(then_last && !then_last->terminated && end_blk)
    {
        rocke_ll_block_emitf(L, then_last, "  br label %%%s", end_blk->label);
        then_last->terminated = true;
    }
    if(cur && end_blk)
    {
        const char* repl = rocke_arena_printf(&L->arena, "%%%s", end_blk->label);
        ll_block_replace(L, cur, "%IF_END", repl);
    }
}

/* Python _op_scf_if_else: true LLVM if/else with a shared join block.
 *
 * Both branches converge at the same join block, which keeps s_barrier calls
 * alive through simplifycfg (LLVM cannot remove a barrier reachable from both
 * sides of a conditional branch).
 *
 * LLVM IR shape:
 *     br i1 %cond, label %if.then, label %if.else
 *   if.then:
 *     [then region]
 *     br label %if.end
 *   if.else:
 *     [else region]
 *     br label %if.end
 *   if.end:
 *     [continuation]
 *
 * An if/else with results takes each result from the scf.yield that ends each
 * branch, through one phi per result at the head of if.end.
 *
 * Mirrors Python _op_scf_if_else.
 */

/* Python _lower_if_else_branch: lower one branch of the scf.if_else `op`; the
 * operands its closing scf.yield gives the results land in `*values` (none
 * when `op` has none). */
static void ll_lower_if_else_branch(rocke_lower_t* L,
                                    const rocke_op_t* op,
                                    const rocke_region_t* region,
                                    const char* const** values,
                                    int* num_values)
{
    *values = NULL;
    *num_values = 0;
    if(op->num_results == 0)
    {
        rocke_ll_lower_region(L, region);
        return;
    }
    rocke_ll_yield_push(L);
    rocke_ll_lower_region(L, region);
    rocke_ll_yield_pop(L, values, num_values);
}

static void _op_scf_if_else(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
        return;
    /* Refuse a malformed if/else, or a branch that does not yield the results,
     * before reading the op or emitting. */
    const rocke_op_t* yields[2];
    char err[ROCKE_ERR_MSG_CAP];
    const rocke_status_t status = rocke_i_if_else_yields(op, yields, err, sizeof(err));
    if(status != ROCKE_OK)
        rocke_ll_fail(L, status, "%s", err);
    const char* const* then_values = NULL;
    const char* const* else_values = NULL;
    int num_then_values = 0;
    int num_else_values = 0;
    const rocke_value_t* cond = op->operands[0];
    rocke_ll_block_t* cur = rocke_ll_current(L);
    rocke_ll_block_t* then_blk = rocke_ll_new_block(L, "if.then");
    if(cur && then_blk)
    {
        /* emit conditional branch; use %IF_ELSE placeholder for the else label. */
        rocke_ll_block_emitf(L,
                             cur,
                             "  br i1 %s, label %%%s, label %%IF_ELSE",
                             rocke_ll_operand(L, cond),
                             then_blk->label);
        cur->terminated = true;
    }
    /* Lower then branch. */
    ll_lower_if_else_branch(L, op, op->regions[0], &then_values, &num_then_values);
    rocke_ll_block_t* then_last = rocke_ll_current(L);
    /* then falls through to join; use %IF_END placeholder. */
    if(then_last && !then_last->terminated)
    {
        rocke_ll_block_emitf(L, then_last, "  br label %%IF_END");
        then_last->terminated = true;
    }
    /* Create else block (becomes _current). */
    rocke_ll_block_t* else_blk = rocke_ll_new_block(L, "if.else");
    /* Lower else branch. */
    ll_lower_if_else_branch(L, op, op->regions[1], &else_values, &num_else_values);
    rocke_ll_block_t* else_last = rocke_ll_current(L);
    /* Create join block. */
    rocke_ll_block_t* end_blk = rocke_ll_new_block(L, "if.end");
    if(else_last && !else_last->terminated && end_blk)
    {
        rocke_ll_block_emitf(L, else_last, "  br label %%%s", end_blk->label);
        else_last->terminated = true;
    }
    /* One phi per result (Python zips the results with both yields). */
    for(int i = 0; i < op->num_results && i < num_then_values && i < num_else_values; i++)
    {
        const rocke_value_t* result = op->results[i];
        rocke_ll_block_emitf(L,
                             end_blk,
                             "  %s = phi %s [ %s, %%%s ], [ %s, %%%s ]",
                             result->name,
                             rocke_ll_llvm_type(L, result->type),
                             then_values[i],
                             then_last->label,
                             else_values[i],
                             else_last->label);
    }
    /* Backpatch placeholders. */
    if(cur && else_blk)
    {
        const char* else_repl = rocke_arena_printf(&L->arena, "%%%s", else_blk->label);
        ll_block_replace(L, cur, "%IF_ELSE", else_repl);
    }
    if(then_last && end_blk)
    {
        const char* end_repl = rocke_arena_printf(&L->arena, "%%%s", end_blk->label);
        ll_block_replace(L, then_last, "%IF_END", end_repl);
    }
}

/* Python _op_scf_index_switch: lower scf.index_switch to one LLVM switch on the i32
 * index, an arm per region and one join block.
 *
 *     switch i32 %idx, label %sw.caseD [ i32 0, label %sw.case0.N ... ]
 *   sw.case0.N:
 *     [region 0]
 *     br label %sw.end.M
 *   ...
 *   sw.end.M:
 *     %switchK = phi float [ %a, %sw.case0.N ], [ %b, %sw.case1.N ]
 *
 * The arm blocks are numbered in region order and the join after them, as Python
 * numbers them. Without a default region the last case is the default arm (the
 * index is clamped to the table; rocke_i_index_switch_check). The switch line and
 * each arm's br are written once the arms and the join exist: they land in the
 * blocks Python writes them to, in the same order. */
static void _op_scf_index_switch(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
        return;
    int cases = 0;
    bool has_default = false;
    char err[ROCKE_ERR_MSG_CAP];
    const rocke_status_t status
        = rocke_i_index_switch_check(op, &cases, &has_default, err, sizeof(err));
    if(status != ROCKE_OK)
        rocke_ll_fail(L, status, "%s", err);

    typedef struct ll_switch_arm
    {
        rocke_ll_block_t* start;
        rocke_ll_block_t* last;
        const char* const* values;
    } ll_switch_arm_t;

    const int num_arms = op->num_regions;
    rocke_ll_block_t* cur = rocke_ll_current(L);
    const char* index = rocke_ll_operand(L, op->operands[0]);
    ll_switch_arm_t* arms = (ll_switch_arm_t*)rocke_arena_alloc(
        &L->arena, sizeof(ll_switch_arm_t) * (size_t)num_arms);
    if(!arms)
        rocke_ll_fail(L, ROCKE_ERR_OOM, "scf.index_switch: arena OOM");
    for(int i = 0; i < num_arms; i++)
    {
        int num_values = 0;
        arms[i].start = rocke_ll_new_block(L, rocke_arena_printf(&L->arena, "sw.case%d", i));
        ll_lower_if_else_branch(L, op, op->regions[i], &arms[i].values, &num_values);
        arms[i].last = rocke_ll_current(L);
    }
    rocke_ll_block_t* end_blk = rocke_ll_new_block(L, "sw.end");
    for(int i = 0; i < num_arms; i++)
    {
        rocke_ll_block_t* last = arms[i].last;
        if(last && !last->terminated)
        {
            rocke_ll_block_emitf(L, last, "  br label %%%s", end_blk->label);
            last->terminated = true;
        }
    }
    /* One phi per result, with an incoming pair from every arm (Python zips the
     * arms' yields). */
    for(int k = 0; k < op->num_results; k++)
    {
        const char* incoming = "";
        for(int i = 0; i < num_arms; i++)
        {
            incoming = rocke_arena_printf(&L->arena,
                                          "%s%s[ %s, %%%s ]",
                                          incoming,
                                          i ? ", " : "",
                                          arms[i].values[k],
                                          arms[i].last->label);
        }
        rocke_ll_block_emitf(L,
                             end_blk,
                             "  %s = phi %s %s",
                             op->results[k]->name,
                             rocke_ll_llvm_type(L, op->results[k]->type),
                             incoming);
    }
    /* The default arm is the default region when there is one, else the last case. */
    rocke_ll_block_t* default_blk = has_default ? arms[cases].start : arms[cases - 1].start;
    const int table_len = has_default ? cases : cases - 1;
    const char* table = "";
    for(int i = 0; i < table_len; i++)
    {
        table = rocke_arena_printf(
            &L->arena, "%s%si32 %d, label %%%s", table, i ? " " : "", i, arms[i].start->label);
    }
    if(cur)
    {
        rocke_ll_block_emitf(
            L, cur, "  switch i32 %s, label %%%s [ %s ]", index, default_blk->label, table);
        cur->terminated = true;
    }
}

/* Python _op_scf_yield: record yielded operand strings into the top frame,
 * which an scf.for or an scf.if_else with results pushed. */
static void _op_scf_yield(rocke_lower_t* L, const rocke_op_t* op)
{
    if(!rocke_ll_live(L))
    {
        return;
    }
    if(L->yield_stack.len == 0)
    {
        rocke_ll_fail(L, ROCKE_ERR_VALUE, "%s", ROCKE_ORPHAN_YIELD_ERROR);
    }
    for(int i = 0; i < op->num_operands; i++)
    {
        rocke_ll_yield_record(L, rocke_ll_operand(L, op->operands[i]));
    }
}

/* Python _op_cf_return: terminate the current block with `ret void`.
 *
 *     def _op_cf_return(self, op):
 *         self._current().emit(" ret void")
 *         self._current().terminated = True
 *
 * Note the SINGLE leading space in " ret void" -- it matches the Python text
 * byte-for-byte (the no-op finalize() terminator uses the same spelling). */
static void _op_cf_return(rocke_lower_t* L, const rocke_op_t* op)
{
    (void)op;
    if(!rocke_ll_live(L))
    {
        return;
    }
    rocke_ll_emit(L, " ret void");
    rocke_ll_block_t* cur = rocke_ll_current(L);
    if(cur)
    {
        cur->terminated = true;
    }
}

/* ----------------------------------------------------------- registration */

void rocke_ll_register_vector(void)
{
    /* vector.* */
    rocke_ll_set_handler(ROCKE_OP_VECTOR_ADD, _op_vector_add);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SUB, _op_vector_sub);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_MUL, _op_vector_mul);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_AND, _op_vector_and);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_OR, _op_vector_or);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SHL, _op_vector_shl);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_LSHR, _op_vector_lshr);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SMAX, _op_vector_smax);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SMIN, _op_vector_smin);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_MAX, _op_vector_max);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_FMA, _op_vector_fma);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SUM, _op_vector_sum);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_REDUCE_MAX, _op_vector_reduce_max);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SPLAT, _op_vector_splat);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SELECT, _op_vector_select);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_CMP, _op_vector_cmp);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_TRUNC, _op_vector_trunc);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_SEXT, _op_vector_sext);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_TRUNC_F32_TO_F16, _op_vector_trunc_f32_to_f16);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_TRUNC_F32_TO, _op_vector_trunc_f32_to);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_BITCAST, _op_vector_bitcast);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_EXTRACT, _op_vector_extract);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_INSERT, _op_vector_insert);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_PACK, _op_vector_pack);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_CONCAT, _op_vector_concat);
    rocke_ll_set_handler(ROCKE_OP_VECTOR_UNDEF, _op_vector_undef);

    /* tile.* -- barriers / scheduling */
    rocke_ll_set_handler(ROCKE_OP_TILE_SYNC, _op_tile_sync);
    rocke_ll_set_handler(ROCKE_OP_TILE_SYNC_HALF_BLOCK, _op_tile_sync_half_block);
    rocke_ll_set_handler(ROCKE_OP_TILE_SYNC_LDS_ONLY, _op_tile_sync_lds_only);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BARRIER_BARE, _op_tile_s_barrier_bare);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_WAITCNT, _op_tile_s_waitcnt);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_WAIT_ASYNCCNT, _op_tile_s_wait_asynccnt);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_WAIT_TENSORCNT, _op_tile_s_wait_tensorcnt);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BARRIER_SIGNAL, _op_tile_s_barrier_signal);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BARRIER_WAIT, _op_tile_s_barrier_wait);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BARRIER_INIT, _op_tile_s_barrier_init);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BARRIER_SIGNAL_VAR, _op_tile_s_barrier_signal_var);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BARRIER_JOIN, _op_tile_s_barrier_join);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_WAKEUP_BARRIER, _op_tile_s_wakeup_barrier);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BARRIER_LEAVE, _op_tile_s_barrier_leave);
    rocke_ll_set_handler(ROCKE_OP_TILE_ASYNCMARK, _op_tile_asyncmark);
    rocke_ll_set_handler(ROCKE_OP_TILE_WAIT_ASYNCMARK, _op_tile_wait_asyncmark);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_WAIT_EVENT, _op_tile_s_wait_event);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_PREFETCH_INST, _op_tile_s_prefetch_inst);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_SETREG, _op_tile_s_setreg);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_PREFETCH_DATA, _op_tile_s_prefetch_data);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_BUFFER_PREFETCH_DATA, _op_tile_s_buffer_prefetch_data);
    rocke_ll_set_handler(ROCKE_OP_TILE_GLOBAL_PREFETCH, _op_tile_global_prefetch);
    rocke_ll_set_handler(ROCKE_OP_TILE_FLAT_PREFETCH, _op_tile_flat_prefetch);
    rocke_ll_set_handler(ROCKE_OP_GPU_CLUSTER_ID, _op_gpu_cluster_id);
    rocke_ll_set_handler(ROCKE_OP_GPU_CLUSTER_WORKGROUP_ID, _op_gpu_cluster_workgroup_id);
    rocke_ll_set_handler(ROCKE_OP_GPU_CLUSTER_WORKGROUP_MAX_ID, _op_gpu_cluster_workgroup_max_id);
    rocke_ll_set_handler(ROCKE_OP_GPU_CLUSTER_WORKGROUP_FLAT_ID, _op_gpu_cluster_workgroup_flat_id);
    rocke_ll_set_handler(ROCKE_OP_GPU_CLUSTER_WORKGROUP_MAX_FLAT_ID,
                         _op_gpu_cluster_workgroup_max_flat_id);
    rocke_ll_set_handler(ROCKE_OP_TILE_CLUSTER_BARRIER, _op_tile_cluster_barrier);
    rocke_ll_set_handler(ROCKE_OP_TILE_S_SETPRIO, _op_tile_s_setprio);
    rocke_ll_set_handler(ROCKE_OP_TILE_TRAP, _op_tile_trap);
    rocke_ll_set_handler(ROCKE_OP_TILE_GPU_CHECK_FAILED, _op_tile_gpu_check_failed);
    rocke_ll_set_handler(ROCKE_OP_TILE_IGLP_OPT, _op_tile_iglp_opt);
    rocke_ll_set_handler(ROCKE_OP_TILE_SCHED_BARRIER, _op_tile_sched_barrier);
    rocke_ll_set_handler(ROCKE_OP_TILE_SCHED_GROUP_BARRIER, _op_tile_sched_group_barrier);

    /* tile.* -- exec-mask (wavelet pipeline, MFMA path) */
    rocke_ll_set_handler(ROCKE_OP_TILE_EXEC_AND_SAVEEXEC, _op_tile_exec_and_saveexec);
    rocke_ll_set_handler(ROCKE_OP_TILE_EXEC_XOR, _op_tile_exec_xor);
    rocke_ll_set_handler(ROCKE_OP_TILE_EXEC_OR_SAVEEXEC, _op_tile_exec_or_saveexec);
    rocke_ll_set_handler(ROCKE_OP_TILE_EXEC_OR, _op_tile_exec_or);

    /* scf.* / cf.* control flow */
    rocke_ll_set_handler(ROCKE_OP_SCF_FOR, _op_scf_for);
    rocke_ll_set_handler(ROCKE_OP_SCF_IF, _op_scf_if);
    rocke_ll_set_handler(ROCKE_OP_SCF_IF_ELSE, _op_scf_if_else);
    rocke_ll_set_handler(ROCKE_OP_SCF_INDEX_SWITCH, _op_scf_index_switch);
    rocke_ll_set_handler(ROCKE_OP_SCF_YIELD, _op_scf_yield);
    rocke_ll_set_handler(ROCKE_OP_CF_RETURN, _op_cf_return);
}

} /* namespace ckc */
