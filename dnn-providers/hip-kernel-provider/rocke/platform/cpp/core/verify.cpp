// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * verify.c -- IR verifier, faithful C99 port of rocke/core/verify.py.
 *
 * Walks a rocke_kernel_def_t and accumulates rocke_diag_t diagnostics. Helper map:
 *
 *   Python                       C99 (this file)
 *   --------------------------   -----------------------------------------------
 *   _Verifier.err/warn           v_err() / v_warn()
 *   _check_type                  check_type()
 *   _check_region                check_region()
 *   _check_op                    check_op()
 *   _check_contract              check_contract()
 *   _check_scf_for / _check_scf_if   check_scf_for() / check_scf_if()
 *   verify(kernel)               rocke_verify()
 *
 * Scoping: Python uses ``dict(scope)`` copies so inner-region defs do not leak
 * to siblings. Here a single growable name->Value table is used; on entering an
 * inner scope we snapshot ``count`` and truncate back to it on exit (defs are
 * append-only within a scope), reproducing the copy semantics without per-op
 * allocation.
 */

#include "rocke/verify.h"
#include "rocke/mfma_scale_internal.h"
#include "rocke/tf32_internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/ir.h"
#include "rocke/ir_internal.h"

/* ----------------------------------------------------- diagnostic buffer */

typedef struct diag_buf
{
    rocke_diag_t* items;
    size_t count;
    size_t cap;
    int oom;
} diag_buf_t;

static char* vstrdup(const char* s)
{
    if(!s)
    {
        return NULL;
    }
    size_t n = strlen(s);
    char* d = (char*)malloc(n + 1);
    if(d)
    {
        memcpy(d, s, n + 1);
    }
    return d;
}

static void
    diag_push(diag_buf_t* db, rocke_diag_severity_t sev, const rocke_op_t* op, const char* msg)
{
    if(db->count >= db->cap)
    {
        size_t nc = db->cap ? db->cap * 2 : 8;
        rocke_diag_t* ni = (rocke_diag_t*)realloc(db->items, nc * sizeof(rocke_diag_t));
        if(!ni)
        {
            db->oom = 1;
            return;
        }
        db->items = ni;
        db->cap = nc;
    }
    rocke_diag_t* d = &db->items[db->count];
    d->severity = sev;
    d->message = vstrdup(msg);
    d->op = op ? vstrdup(op->name ? op->name : "") : NULL;
    d->loc = (op && op->loc) ? vstrdup(op->loc) : NULL;
    db->count++;
}

/* ----------------------------------------------------- verifier state */

typedef struct vscope_entry
{
    const char* name;
    const rocke_type_t* type;
} vscope_entry_t;

typedef struct verifier
{
    diag_buf_t db;
    vscope_entry_t* scope; /* growable name->type table */
    int scope_count;
    int scope_cap;
    /* Python _enclosing_loop_names: the induction-variable and carried-value
     * names of the scf.for loops whose body is being checked, outermost first,
     * then those of the loop being entered. Truncated on leaving a loop, like
     * the scope table. */
    const char** loop_names;
    int loop_name_count;
    int loop_name_cap;
} verifier_t;

static void v_errf(verifier_t* v, const rocke_op_t* op, const char* fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    diag_push(&v->db, ROCKE_DIAG_ERROR, op, buf);
}

static void v_warnf(verifier_t* v, const rocke_op_t* op, const char* fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    diag_push(&v->db, ROCKE_DIAG_WARNING, op, buf);
}

static const rocke_type_t* scope_get(verifier_t* v, const char* name)
{
    for(int i = v->scope_count - 1; i >= 0; --i)
    {
        if(strcmp(v->scope[i].name, name) == 0)
        {
            return v->scope[i].type;
        }
    }
    return NULL;
}

static int scope_has(verifier_t* v, const char* name)
{
    return scope_get(v, name) != NULL;
}

static void scope_put(verifier_t* v, const char* name, const rocke_type_t* t)
{
    if(v->scope_count >= v->scope_cap)
    {
        int nc = v->scope_cap ? v->scope_cap * 2 : 32;
        vscope_entry_t* ne = (vscope_entry_t*)realloc(v->scope, (size_t)nc * sizeof(*ne));
        if(!ne)
        {
            v->db.oom = 1;
            return;
        }
        v->scope = ne;
        v->scope_cap = nc;
    }
    v->scope[v->scope_count].name = name;
    v->scope[v->scope_count].type = t;
    v->scope_count++;
}

/* Push the names of the scf.for `loop` being entered (its induction variable
 * and carried values, rocke_i_scf_for_value_names) onto v->loop_names. */
static void loop_names_push(verifier_t* v, const rocke_op_t* loop)
{
    const int count = rocke_i_scf_for_value_names(loop, NULL);
    if(v->loop_name_count + count > v->loop_name_cap)
    {
        int nc = v->loop_name_cap ? v->loop_name_cap : 16;
        while(nc < v->loop_name_count + count)
        {
            nc *= 2;
        }
        const char** grown = (const char**)realloc(v->loop_names, (size_t)nc * sizeof(*grown));
        if(!grown)
        {
            v->db.oom = 1;
            return;
        }
        v->loop_names = grown;
        v->loop_name_cap = nc;
    }
    v->loop_name_count += rocke_i_scf_for_value_names(loop, v->loop_names + v->loop_name_count);
}

/* legal pointer address spaces */
static int is_addr_space(const char* s)
{
    return s
           && (strcmp(s, "global") == 0 || strcmp(s, "constant") == 0 || strcmp(s, "shared") == 0
               || strcmp(s, "lds") == 0 || strcmp(s, "private") == 0);
}

static const char* tn(const rocke_type_t* t)
{
    return (t && t->name) ? t->name : "";
}

/* ---- type sanity ---- */

static void
    check_type(verifier_t* v, const rocke_type_t* t, const char* where, const rocke_op_t* op)
{
    if(!t)
    {
        return;
    }
    if(t->kind == ROCKE_TYPE_VECTOR)
    {
        if(t->count <= 0)
        {
            v_errf(v, op, "%s: vector width must be > 0, got %d", where, t->count);
        }
        check_type(v, t->elem, where, op);
    }
    else if(t->kind == ROCKE_TYPE_PTR)
    {
        if(!is_addr_space(t->space))
        {
            v_errf(v,
                   op,
                   "%s: unknown pointer address space '%s' (known: ['constant', "
                   "'global', 'lds', 'private', 'shared'])",
                   where,
                   t->space ? t->space : "");
        }
        check_type(v, t->pointee, where, op);
    }
    else if(t->kind == ROCKE_TYPE_SMEM)
    {
        if(t->rank <= 0)
        {
            v_errf(v, op, "%s: smem type must have a non-empty shape", where);
        }
        for(int i = 0; i < t->rank; ++i)
        {
            if(t->shape[i] <= 0)
            {
                /* Python prints the whole shape tuple; reconstruct "(d0, d1)". */
                char shp[128];
                size_t o = 0;
                o += (size_t)snprintf(shp + o, sizeof(shp) - o, "(");
                for(int j = 0; j < t->rank && o < sizeof(shp); ++j)
                {
                    o += (size_t)snprintf(
                        shp + o, sizeof(shp) - o, "%s%d", j ? ", " : "", t->shape[j]);
                }
                if(t->rank == 1 && o < sizeof(shp))
                {
                    o += (size_t)snprintf(shp + o, sizeof(shp) - o, ",");
                }
                snprintf(shp + o, sizeof(shp) - o, ")");
                v_errf(v, op, "%s: smem shape dims must be > 0, got %s", where, shp);
                break;
            }
        }
        check_type(v, t->elem, where, op);
    }
}

/* ---- per-opcode contract sets ---- */

static int is_unary_same_type(rocke_opcode_t o)
{
    switch(o)
    {
    case ROCKE_OP_ARITH_FNEG:
    case ROCKE_OP_ARITH_FABS:
    case ROCKE_OP_ARITH_NOT:
    case ROCKE_OP_MATH_EXP2:
    case ROCKE_OP_MATH_EXP2_FAST:
    case ROCKE_OP_MATH_LOG2:
    case ROCKE_OP_MATH_RCP:
    case ROCKE_OP_MATH_RCP_FAST:
    case ROCKE_OP_MATH_SQRT:
    case ROCKE_OP_MATH_RSQRT:
    case ROCKE_OP_MATH_TANH:
        return 1;
    default:
        return 0;
    }
}

static int is_cmp(rocke_opcode_t o)
{
    return rocke_i_is_compare_op(o) && o != ROCKE_OP_VECTOR_CMP;
}

/* required attr keys per opcode -> returns NULL-terminated static list. */
static const char* const* required_attrs(rocke_opcode_t o, int* n)
{
    static const char* constant_keys[] = {"value", "ity"};
    static const char* mma_keys[] = {"op_id"};
    static const char* yield_keys[] = {"num"};
    static const char* asm_keys[] = {"template", "constraints"};
    static const char* scope_order_keys[] = {"scope", "ordering"};
    static const char* scope_keys[] = {"scope"};
    static const char* assume_range_keys[] = {"multiple_of", "residue"};
    switch(o)
    {
    case ROCKE_OP_ARITH_ASSUME_RANGE:
        *n = 2;
        return assume_range_keys;
    case ROCKE_OP_ARITH_CONSTANT:
        *n = 2;
        return constant_keys;
    case ROCKE_OP_TILE_MMA:
        *n = 1;
        return mma_keys;
    case ROCKE_OP_SCF_YIELD:
        *n = 1;
        return yield_keys;
    case ROCKE_OP_TILE_INLINE_ASM:
        *n = 2;
        return asm_keys;
    case ROCKE_OP_MEMREF_FENCE:
    case ROCKE_OP_MEMREF_GLOBAL_FLAG_STORE:
        *n = 2;
        return scope_order_keys;
    case ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_EQ:
    case ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_U64:
        *n = 1;
        return scope_keys;
    default:
        *n = 0;
        return NULL;
    }
}

static void check_region(verifier_t* v, const rocke_region_t* region, int is_kernel_body);
static void check_op(verifier_t* v, const rocke_op_t* op);

/* ---- contracts ---- */

/* IRBuilder._FENCE_SCOPES / _FENCE_ORDERINGS / _FLAG_STORE_ORDERINGS. */
static const char* const k_fence_scopes[] = {"workgroup", "agent", "system", NULL};
static const char* const k_fence_orderings[] = {"acquire", "release", "acq_rel", "seq_cst", NULL};
static const char* const k_flag_store_orderings[] = {"monotonic", "release", "seq_cst", NULL};
static const char* const k_flag_wait_preds[] = {"eq", "sge", NULL};

static bool in_set(const char* s, const char* const* set)
{
    for(; *set; ++set)
        if(!strcmp(s, *set))
            return true;
    return false;
}

/* Python Verifier._check_sync_attrs: scope / ordering values of a fence or
 * flag op (presence is checked by the required-attrs pass). */
static void check_sync_attrs(verifier_t* v, const rocke_op_t* op, const char* const* orderings)
{
    const char* scope = rocke_attr_get_str(&op->attrs, "scope");
    const char* ordering = rocke_attr_get_str(&op->attrs, "ordering");
    if(scope && !in_set(scope, k_fence_scopes))
        v_errf(v, op, "%s: unknown scope '%s'", op->name, scope);
    if(orderings && ordering && !in_set(ordering, orderings))
        v_errf(v, op, "%s: unknown ordering '%s'", op->name, ordering);
}

/* Python ir._assume_range_errors: every rule an arith.assume_range marker's
 * attrs break, in order, with the same texts (one home:
 * cpp/core/ir/range_marker.cpp). */
struct marker_sink_t
{
    verifier_t* v;
    const rocke_op_t* op;
};

static void report_marker_error(void* ctx, const char* message)
{
    marker_sink_t* sink = (marker_sink_t*)ctx;
    v_errf(sink->v, sink->op, "%s", message);
}

static void check_assume_range_attrs(verifier_t* v, const rocke_op_t* op)
{
    marker_sink_t sink{v, op};
    rocke_assume_range_errors(
        &op->attrs, op->operands, op->num_operands, report_marker_error, &sink);
}

static void check_contract(verifier_t* v, const rocke_op_t* op)
{
    if(op->opcode == ROCKE_OP_TILE_MMA)
    {
        const char* id = rocke_attr_get_str(&op->attrs, "op_id");
        if(const char* error = rocke_scaled_mfma_error(id, op->operands, op->num_operands))
            v_errf(v, op, "%s", error);
        if(rocke_gfx950_scaled_mfma(id)
           && (op->num_results != 1 || strcmp(op->results[0]->type->name, "vec<f32x16>") != 0))
            v_errf(v, op, "scaled MFMA result must be vec<f32x16>");
    }
    const char* tf32_error = rocke_tf32_op_error(op);
    if(tf32_error)
        v_errf(v, op, "%s", tf32_error);
    rocke_opcode_t o = op->opcode;
    const char* name = op->name;
    char arity_error[ROCKE_ERR_MSG_CAP];
    if(rocke_i_operand_arity_op_error(op, arity_error, sizeof arity_error))
    {
        v_errf(v, op, "%s", arity_error);
        return;
    }
    char operand_error[ROCKE_ERR_MSG_CAP];
    if(rocke_i_operand_types_op_error(op, operand_error, sizeof operand_error))
    {
        v_errf(v, op, "%s", operand_error);
    }
    if(rocke_i_is_same_type_binary_op(o))
    {
        const rocke_type_t* a = op->operands[0]->type;
        const rocke_type_t* r = op->results[0]->type;
        if(!rocke_type_eq(r, a))
        {
            v_errf(v, op, "%s: result type %s != operand type %s", name, tn(r), tn(a));
        }
        char wrap_buf[128];
        const char* wrap_error
            = o == ROCKE_OP_ARITH_ADD
                  ? rocke_i_add_wrap_error(&op->attrs, a, wrap_buf, sizeof wrap_buf)
                  : NULL;
        if(wrap_error)
        {
            v_errf(v, op, "%s", wrap_error);
        }
        /* LLVM's bitwise ops and shifts take integers only: a float operand
         * lowers to IR the compiler rejects. */
        char integer_buf[ROCKE_ERR_MSG_CAP];
        if(rocke_i_integer_element_op_error(op, integer_buf, sizeof integer_buf))
        {
            v_errf(v, op, "%s", integer_buf);
        }
    }
    else if(is_unary_same_type(o))
    {
        if(op->num_operands != 1 || op->num_results != 1)
        {
            v_errf(v,
                   op,
                   "%s: expected 1 operand / 1 result, got %d / %d",
                   name,
                   op->num_operands,
                   op->num_results);
            return;
        }
        if(!rocke_type_eq(op->operands[0]->type, op->results[0]->type))
        {
            v_errf(v,
                   op,
                   "%s: result type %s != operand type %s",
                   name,
                   tn(op->results[0]->type),
                   tn(op->operands[0]->type));
        }
        char integer_buf[ROCKE_ERR_MSG_CAP];
        if(rocke_i_integer_element_op_error(op, integer_buf, sizeof integer_buf))
        {
            v_errf(v, op, "%s", integer_buf);
        }
        if(o == ROCKE_OP_MATH_TANH && strcmp(tn(op->operands[0]->type), "f32") != 0)
        {
            v_errf(v, op, "math.tanh requires f32 operand, got %s", tn(op->operands[0]->type));
        }
    }
    else if(is_cmp(o))
    {
        const rocke_type_t* a = op->operands[0]->type;
        const rocke_type_t* b = op->operands[1]->type;
        if(strcmp(tn(op->results[0]->type), "i1") != 0)
        {
            v_errf(v, op, "%s: result must be i1, got %s", name, tn(op->results[0]->type));
        }
        char cmp_buf[ROCKE_ERR_MSG_CAP];
        const rocke_status_t cmp_status
            = o == ROCKE_OP_ARITH_CMP
                  ? rocke_i_cmp_error(&op->attrs, a, b, cmp_buf, sizeof cmp_buf)
                  : rocke_i_fcmp_error(&op->attrs, a, b, cmp_buf, sizeof cmp_buf);
        if(cmp_status != ROCKE_OK)
        {
            v_errf(v, op, "%s", cmp_buf);
        }
    }
    else if(o == ROCKE_OP_ARITH_ASSUME_RANGE)
    {
        if(op->num_operands < 1 || op->num_operands > 3 || op->num_results != 1)
        {
            v_errf(v,
                   op,
                   "%s: expected 1 to 3 operands / 1 result, got %d / %d",
                   name,
                   op->num_operands,
                   op->num_results);
            return;
        }
        const rocke_type_t* t = op->operands[0]->type;
        if(!rocke_type_eq(op->results[0]->type, t))
        {
            v_errf(v,
                   op,
                   "%s: result type %s != operand type %s",
                   name,
                   tn(op->results[0]->type),
                   tn(t));
        }
        check_assume_range_attrs(v, op);
    }
    else if(o == ROCKE_OP_ARITH_SELECT)
    {
        if(op->num_operands != 3 || op->num_results != 1)
        {
            v_errf(v, op, "%s: expected 3 operands / 1 result", name);
            return;
        }
        const rocke_type_t* cond = op->operands[0]->type;
        const rocke_type_t* lhs = op->operands[1]->type;
        const rocke_type_t* rhs = op->operands[2]->type;
        if(strcmp(tn(cond), "i1") != 0)
        {
            v_errf(v, op, "%s: condition must be i1, got %s", name, tn(cond));
        }
        if(!rocke_type_eq(lhs, rhs))
        {
            v_errf(v, op, "%s: branch types differ (%s vs %s)", name, tn(lhs), tn(rhs));
        }
    }
    else if(o == ROCKE_OP_VECTOR_CMP)
    {
        char cmp_buf[ROCKE_ERR_MSG_CAP];
        if(rocke_i_vector_cmp_error(
               &op->attrs, op->operands[0]->type, op->operands[1]->type, cmp_buf, sizeof cmp_buf)
           != ROCKE_OK)
        {
            v_errf(v, op, "%s", cmp_buf);
        }
    }
    else if(o == ROCKE_OP_VECTOR_EXTRACT)
    {
        if(op->num_operands != 1 || op->num_results != 1)
        {
            v_errf(v, op, "%s: expected 1 operand / 1 result", name);
            return;
        }
        const rocke_type_t* vt = op->operands[0]->type;
        if(!vt || vt->kind != ROCKE_TYPE_VECTOR)
        {
            v_errf(v, op, "%s: operand must be a vector, got %s", name, tn(vt));
        }
        else
        {
            if(!rocke_type_eq(op->results[0]->type, vt->elem))
            {
                v_errf(v,
                       op,
                       "%s: result type %s != vector element %s",
                       name,
                       tn(op->results[0]->type),
                       tn(vt->elem));
            }
            int64_t idx;
            if(rocke_attr_get_int(&op->attrs, "index", &idx))
            {
                if(!(idx >= 0 && idx < vt->count))
                {
                    v_errf(v,
                           op,
                           "%s: extract index %lld out of range [0,%d)",
                           name,
                           (long long)idx,
                           vt->count);
                }
            }
        }
    }
    else if(o == ROCKE_OP_TILE_MMA)
    {
        if(op->num_results != 1)
        {
            v_errf(v, op, "%s: expected exactly 1 result", name);
        }
        if(op->num_operands < 3)
        {
            v_errf(v,
                   op,
                   "%s: expected at least 3 operands (a, b, c), got %d",
                   name,
                   op->num_operands);
        }
    }
    else if(o == ROCKE_OP_SCF_IF_ELSE)
    {
        char err[ROCKE_ERR_MSG_CAP];
        const rocke_op_t* yields[2];
        if(rocke_i_if_else_yields(op, yields, err, sizeof err) != ROCKE_OK)
        {
            v_errf(v, op, "%s", err);
        }
    }
    else if(o == ROCKE_OP_TILE_BUFFER_LOAD_VN || o == ROCKE_OP_TILE_BUFFER_STORE_VN)
    {
        char err[256];
        if(rocke_i_buffer_op_bytes(op, err, sizeof err) == 0)
        {
            v_errf(v, op, "%s", err);
        }
    }
    else if(o == ROCKE_OP_CF_RETURN)
    {
        if(op->num_operands || op->num_results)
        {
            v_errf(v, op, "%s: must have no operands and no results", name);
        }
    }
    else if(o == ROCKE_OP_MEMREF_FENCE)
    {
        if(op->num_operands || op->num_results)
        {
            v_errf(v, op, "%s: must have no operands and no results", name);
        }
        check_sync_attrs(v, op, k_fence_orderings);
    }
    else if(o == ROCKE_OP_MEMREF_GLOBAL_FLAG_STORE || o == ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_EQ)
    {
        if(op->num_operands != 3 || op->num_results)
        {
            v_errf(v,
                   op,
                   "%s: expected 3 operands / 0 results, got %d / %d",
                   name,
                   op->num_operands,
                   op->num_results);
            return;
        }
        const rocke_type_t* pt = op->operands[0]->type;
        /* ir._is_flag_ptr: both lowerers address the flag as an i32. */
        if(!pt || pt->kind != ROCKE_TYPE_PTR || !pt->space || strcmp(pt->space, "global")
           || strcmp(tn(pt->pointee), "i32"))
        {
            v_errf(v, op, "%s: expected a global i32 pointer, got %s", name, tn(pt));
        }
        const char* what[] = {"index", "value"};
        for(int i = 0; i < 2; ++i)
        {
            const rocke_type_t* t = op->operands[i + 1]->type;
            if(strcmp(tn(t), "i32"))
            {
                v_errf(v, op, "%s: %s must be i32, got %s", name, what[i], tn(t));
            }
        }
        check_sync_attrs(
            v, op, o == ROCKE_OP_MEMREF_GLOBAL_FLAG_STORE ? k_flag_store_orderings : NULL);
        if(o == ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_EQ && rocke_attr_get(&op->attrs, "pred"))
        {
            const char* pred = rocke_attr_get_str(&op->attrs, "pred");
            if(!pred || !in_set(pred, k_flag_wait_preds))
            {
                v_errf(v, op, "%s: unknown flag wait predicate '%s'", name, pred ? pred : "");
            }
        }
    }
    else if(o == ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_U64)
    {
        if(op->num_operands != 3 || op->num_results)
        {
            v_errf(v,
                   op,
                   "%s: expected 3 operands / 0 results, got %d / %d",
                   name,
                   op->num_operands,
                   op->num_results);
            return;
        }
        const rocke_type_t* pt = op->operands[0]->type;
        if(!pt || pt->kind != ROCKE_TYPE_PTR || !pt->space || strcmp(pt->space, "global")
           || strcmp(tn(pt->pointee), "i64"))
        {
            v_errf(v, op, "%s: expected a global i64 pointer, got %s", name, tn(pt));
        }
        if(strcmp(tn(op->operands[1]->type), "i32"))
        {
            v_errf(v, op, "%s: index must be i32, got %s", name, tn(op->operands[1]->type));
        }
        if(strcmp(tn(op->operands[2]->type), "i64"))
        {
            v_errf(v, op, "%s: value must be i64, got %s", name, tn(op->operands[2]->type));
        }
        check_sync_attrs(v, op, NULL);
    }
    else if(o == ROCKE_OP_COMM_PUT || o == ROCKE_OP_COMM_PEER_PTR || o == ROCKE_OP_COMM_LOCAL_PTR
            || o == ROCKE_OP_COMM_QUIET || o == ROCKE_OP_COMM_WAIT_SIGNAL)
    {
        char err[256];
        if(const char* error = rocke_i_comm_op_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
    else if(o == ROCKE_OP_MEMREF_GLOBAL_STORE_TYPED)
    {
        if(op->num_operands >= 2 && strcmp(tn(op->operands[1]->type), "i32"))
        {
            v_errf(v, op, "%s: index must be i32, got %s", name, tn(op->operands[1]->type));
        }
        char err[256];
        if(const char* error = rocke_i_global_store_ordering_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
    else if(o == ROCKE_OP_TILE_SMEM_STORE_VN)
    {
        char err[ROCKE_ERR_MSG_CAP];
        if(const char* error = rocke_i_smem_store_vN_op_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
    else if(o == ROCKE_OP_TILE_SMEM_STORE_VN_F32)
    {
        char err[ROCKE_ERR_MSG_CAP];
        if(rocke_i_smem_store_vN_f32_op_error(op, err, sizeof err) != ROCKE_OK)
        {
            v_errf(v, op, "%s", err);
        }
    }
    else if(o == ROCKE_OP_TILE_GLOBAL_PTR_OFFSET)
    {
        char err[256];
        if(const char* error = rocke_i_global_ptr_offset_op_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
    else if(o == ROCKE_OP_TILE_GLOBAL_PTR_TO_I64)
    {
        char err[256];
        if(const char* error = rocke_i_global_ptr_to_i64_op_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
    else if(o == ROCKE_OP_MATH_LDEXP)
    {
        char err[256];
        if(const char* error = rocke_i_ldexp_op_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
    else if(o == ROCKE_OP_TILE_TRAP)
    {
        char err[64];
        if(const char* error = rocke_i_trap_op_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
    else if(o == ROCKE_OP_TILE_GPU_CHECK_FAILED)
    {
        char err[64];
        if(const char* error = rocke_i_gpu_check_failed_op_error(op, err, sizeof err))
        {
            v_errf(v, op, "%s", error);
        }
    }
}

/* ---- scf.for ---- */

static void check_scf_for(verifier_t* v, const rocke_op_t* op)
{
    {
        char region_error[ROCKE_ERR_MSG_CAP];
        if(rocke_i_scf_for_region_error(op, region_error, sizeof region_error))
        {
            v_errf(v, op, "%s", region_error);
            return;
        }
    }
    if(!rocke_attr_get(&op->attrs, "iv") || !rocke_attr_get(&op->attrs, "iv_type"))
    {
        v_errf(v, op, "scf.for missing 'iv' / 'iv_type' attrs");
    }
    if(op->num_operands < 3)
    {
        v_errf(v, op, "scf.for needs at least lower/upper/step operands");
        return;
    }
    const rocke_type_t* lower = op->operands[0]->type;
    for(int i = 0; i < 3; ++i)
    {
        if(!rocke_type_eq(op->operands[i]->type, lower))
        {
            v_errf(v, op, "scf.for lower/upper/step types must match");
            break;
        }
    }
    int num_iter_inits = op->num_operands - 3;

    const rocke_attr_value_t* iter_meta = rocke_attr_get(&op->attrs, "iter_args");
    const int iter_meta_count = rocke_i_attr_is_list(iter_meta) ? iter_meta->u.list.count : 0;

    /* The carried values (their counts, metadata and result types) and the
     * body's yields: one rule for the verifier and every lowering. */
    {
        char loop_error[ROCKE_ERR_MSG_CAP];
        if(rocke_i_scf_for_error(op, loop_error, sizeof loop_error) != ROCKE_OK)
        {
            v_errf(v, op, "%s", loop_error);
        }
    }

    /* body scope: snapshot + iv + iter-arg block values */
    int saved = v->scope_count;
    const int enclosing_loop_names = v->loop_name_count;
    const char* iv = rocke_attr_get_str(&op->attrs, "iv");
    if(iv)
    {
        /* Register iv with its iv_type when that is a scalar, else with the
         * loop bound type. */
        const char* ivt = rocke_attr_get_str(&op->attrs, "iv_type");
        const rocke_type_t* t = ivt ? rocke_scalar_by_name(ivt) : NULL;
        if(!t)
        {
            t = lower; /* compound / unknown: use the loop bound type */
        }
        scope_put(v, iv, t);
    }
    if(iter_meta_count > 0)
    {
        int lim = iter_meta_count < num_iter_inits ? iter_meta_count : num_iter_inits;
        for(int i = 0; i < lim; ++i)
        {
            const rocke_attr_map_t* entry = iter_meta->u.list.items[i];
            const char* nm = entry ? rocke_attr_get_str(entry, "name") : NULL;
            if(nm)
            {
                scope_put(v, nm, op->operands[3 + i]->type);
            }
        }
    }

    /* Hand-built IR can reuse a loop name the builder and parsers refuse. This
     * loop's names go onto v->loop_names above the enclosing loops'. */
    loop_names_push(v, op);
    if(!v->db.oom)
    {
        const char* reused
            = rocke_i_first_reused_loop_name(v->loop_names,
                                             (size_t)enclosing_loop_names,
                                             v->loop_names + enclosing_loop_names,
                                             (size_t)(v->loop_name_count - enclosing_loop_names));
        if(reused)
        {
            char msg[ROCKE_ERR_MSG_CAP];
            v_errf(v, op, "%s", rocke_i_reused_loop_name_message(reused, msg, sizeof msg));
        }
    }

    const rocke_region_t* body = op->regions[0];
    check_region(v, body, 0);
    v->loop_name_count = enclosing_loop_names;

    v->scope_count = saved; /* drop body scope */
}

/* ---- scf.if ---- */

static void check_scf_if(verifier_t* v, const rocke_op_t* op)
{
    char condition_error[ROCKE_ERR_MSG_CAP];
    if(rocke_i_scf_if_condition_error(op, condition_error, sizeof condition_error))
    {
        v_errf(v, op, "%s", condition_error);
    }
    else if(strcmp(tn(op->operands[0]->type), "i1") != 0)
    {
        v_errf(v, op, "scf.if condition must be i1, got %s", tn(op->operands[0]->type));
    }
    char region_error[ROCKE_ERR_MSG_CAP];
    if(rocke_i_scf_if_region_error(op, region_error, sizeof region_error))
    {
        v_errf(v, op, "%s", region_error);
        return;
    }
    int saved = v->scope_count;
    check_region(v, op->regions[0], 0);
    v->scope_count = saved;
}

/* ---- op ---- */

static void check_op(verifier_t* v, const rocke_op_t* op)
{
    /* 1) operands must dominate (defined + visible). */
    for(int i = 0; i < op->num_operands; ++i)
    {
        const rocke_value_t* o = op->operands[i];
        const rocke_type_t* def = scope_get(v, o->name);
        if(!def)
        {
            v_errf(v, op, "operand '%s' used before definition / out of scope", o->name);
        }
        else if(!rocke_type_eq(def, o->type))
        {
            v_errf(v,
                   op,
                   "operand '%s' type %s does not match its definition type %s",
                   o->name,
                   tn(o->type),
                   tn(def));
        }
    }

    /* 2) required attrs present. */
    int nreq = 0;
    const char* const* req = required_attrs(op->opcode, &nreq);
    for(int i = 0; i < nreq; ++i)
    {
        if(!rocke_attr_get(&op->attrs, req[i]))
        {
            char missing[ROCKE_ERR_MSG_CAP];
            v_errf(v,
                   op,
                   "%s",
                   rocke_i_missing_attr_message(op->name, req[i], missing, sizeof missing));
        }
    }

    /* 3) per-opcode arity / type contracts. */
    check_contract(v, op);

    /* 4) result types sane; results define new (unique) ids. */
    for(int i = 0; i < op->num_results; ++i)
    {
        const rocke_value_t* r = op->results[i];
        char where[160];
        snprintf(where, sizeof(where), "result '%s'", r->name);
        check_type(v, r->type, where, op);
        if(scope_has(v, r->name))
        {
            v_errf(v, op, "SSA id '%s' redefined", r->name);
        }
        else
        {
            scope_put(v, r->name, r->type);
        }
    }

    /* 5) nested regions, with block-defined values registered first. An scf.for
     * or scf.if is checked even with no region, so one without its region is
     * refused. */
    if(op->num_regions > 0 || op->opcode == ROCKE_OP_SCF_FOR || op->opcode == ROCKE_OP_SCF_IF)
    {
        if(op->opcode == ROCKE_OP_SCF_FOR)
        {
            check_scf_for(v, op);
        }
        else if(op->opcode == ROCKE_OP_SCF_IF)
        {
            check_scf_if(v, op);
        }
        else
        {
            for(int i = 0; i < op->num_regions; ++i)
            {
                int saved = v->scope_count;
                check_region(v, op->regions[i], 0);
                v->scope_count = saved;
            }
        }
    }
}

static void check_region(verifier_t* v, const rocke_region_t* region, int is_kernel_body)
{
    if(!region)
    {
        return;
    }
    for(int i = 0; i < region->num_ops; ++i)
    {
        check_op(v, region->ops[i]);
    }
    if(is_kernel_body && region->num_ops == 0)
    {
        v_warnf(v, NULL, "kernel body region is empty");
    }
}

/* A rocke_param_fact_errors message, reported as a kernel-level error. */
static void v_param_fact_error(void* ctx, const char* message)
{
    v_errf((verifier_t*)ctx, NULL, "%s", message);
}

/* ---- entry ---- */

rocke_status_t rocke_verify(const rocke_kernel_def_t* k, rocke_diag_t** out, size_t* n)
{
    if(out)
    {
        *out = NULL;
    }
    if(n)
    {
        *n = 0;
    }
    if(!k || !out || !n)
    {
        return ROCKE_ERR_VALUE;
    }

    verifier_t v;
    memset(&v, 0, sizeof(v));

    /* The two block-size kernel attrs state one fact two ways; a kernel sets
     * one. Same text as Python verify.py _BOTH_WORKGROUP_SIZES. */
    if(rocke_attr_get(&k->attrs, "workgroup_size") != NULL
       && rocke_attr_get(&k->attrs, "max_workgroup_size") != NULL)
    {
        v_errf(&v,
               NULL,
               "kernel sets both workgroup_size and max_workgroup_size -- set one: "
               "workgroup_size is the exact launch block size, max_workgroup_size an upper "
               "bound on it");
    }

    /* top-level scope: kernel params */
    for(int i = 0; i < k->num_params; ++i)
    {
        const rocke_param_t* p = k->params[i];
        char where[160];
        snprintf(where, sizeof(where), "param '%s'", p->name ? p->name : "");
        check_type(&v, p->type, where, NULL);
        rocke_param_fact_errors(
            (const rocke_param_t* const*)k->params, k->num_params, i, v_param_fact_error, &v);
        char vname[160];
        snprintf(vname, sizeof(vname), "%%%s", p->name ? p->name : "");
        if(scope_has(&v, vname))
        {
            v_errf(&v, NULL, "duplicate kernel parameter id '%s'", vname);
        }
        /* param id strings must outlive the scope table -> they live in the
         * kernel arena; but vname here is a stack buffer. Stash a heap copy by
         * registering an arena-independent strdup. Use the param->name + '%'
         * stable storage instead: the Param.name pointer is stable, but we need
         * the leading '%'. Build a small persistent buffer. */
        char* stable = (char*)malloc(strlen(vname) + 1);
        if(!stable)
        {
            v.db.oom = 1;
        }
        else
        {
            strcpy(stable, vname);
            scope_put(&v, stable, p->type);
        }
    }

    check_region(&v, k->body, 1);
    /* The kernel body takes no yields; an scf.for or scf.if_else checks the
     * yields its own regions hold. */
    if(k->body)
    {
        const rocke_op_t* orphan = rocke_i_orphan_yield(k->body->ops, k->body->num_ops);
        if(orphan)
        {
            v_errf(&v, orphan, "%s", ROCKE_ORPHAN_YIELD_ERROR);
        }
    }

    /* The scope holds pointers; param ids were heap-strdup'd above (leak: the
     * scope table is freed below but the strings would leak). Free those before
     * releasing the table. Op result names are arena-owned (kernel), not freed
     * here. We distinguish param strdups by re-walking: they are exactly the
     * first k->num_params entries inserted. Simpler: track and free them. */
    /* Free heap-allocated param-id strings (the only malloc'd scope names). */
    /* (They were inserted first; but inner defs were truncated away already.) */
    /* To avoid double-free / dangling, we conservatively scan for names that
     * begin with '%' and equal "%"+param->name, freeing each once. */
    for(int i = 0; i < k->num_params; ++i)
    {
        char vname[160];
        snprintf(vname, sizeof(vname), "%%%s", k->params[i]->name ? k->params[i]->name : "");
        for(int j = 0; j < v.scope_count; ++j)
        {
            if(v.scope[j].name && strcmp(v.scope[j].name, vname) == 0)
            {
                free((void*)v.scope[j].name);
                v.scope[j].name = NULL;
                break;
            }
        }
    }
    free(v.scope);
    free(v.loop_names);

    if(v.db.oom)
    {
        rocke_diags_free(v.db.items, v.db.count);
        return ROCKE_ERR_OOM;
    }
    *out = v.db.items;
    *n = v.db.count;
    return ROCKE_OK;
}

void rocke_diags_free(rocke_diag_t* diags, size_t n)
{
    if(!diags)
    {
        return;
    }
    for(size_t i = 0; i < n; ++i)
    {
        free(diags[i].message);
        free(diags[i].op);
        free(diags[i].loc);
    }
    free(diags);
}

char* rocke_diag_to_string(const rocke_diag_t* d)
{
    if(!d)
    {
        return NULL;
    }
    const char* sev = (d->severity == ROCKE_DIAG_ERROR) ? "error" : "warning";
    const char* msg = d->message ? d->message : "";
    size_t cap = strlen(sev) + strlen(msg) + 32;
    if(d->op)
    {
        cap += strlen(d->op) + 8;
    }
    if(d->loc)
    {
        cap += strlen(d->loc) + 8;
    }
    char* s = (char*)malloc(cap);
    if(!s)
    {
        return NULL;
    }
    size_t o = 0;
    o += (size_t)snprintf(s + o, cap - o, "%s: %s", sev, msg);
    if(d->op)
    {
        o += (size_t)snprintf(s + o, cap - o, " [%s]", d->op);
    }
    if(d->loc)
    {
        o += (size_t)snprintf(s + o, cap - o, " @%s", d->loc);
    }
    return s;
}
