// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * ir_core_types.c -- the leaf data layer of the C99 IR builder: the Type
 * system (scalar singletons + composite constructors + equality), the
 * insertion-ordered attribute map (variant key->value store), the opcode
 * name/reverse/purity tables, and a handful of Op/KernelDef getters.
 *
 * Faithful port of the corresponding pieces of rocke.core.ir (Type,
 * VectorType, PtrType, SmemType, Op.result/is_pure, KernelDef.max_workgroup_size,
 * PURE_OP_NAMES / is_pure_op_name, and the op.name string vocabulary).
 *
 * All composite types and attr storage live in the builder arena; scalar
 * singletons are static. Nothing here frees individually.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "rocke/arena.h"
#include "rocke/dtypes.h"
#include "rocke/dtypes_internal.h"
#include "rocke/error.hpp"
#include "rocke/ir.h"
#include "rocke/ir_internal.h"

/* ============================== TYPE SYSTEM ============================== */

/* Interned scalar singletons. Static storage: never NULL, never arena-owned,
 * value-compared by canonical name. Mirrors Python module-level I1/F32/... */

#define ROCKE_SCALAR_SINGLETON(fn, kindenum, cname)                     \
    const rocke_type_t* fn(void)                                        \
    {                                                                   \
        static const rocke_type_t t = {/* kind    */ ROCKE_TYPE_SCALAR, \
                                       /* name    */ cname,             \
                                       /* scalar  */ kindenum,          \
                                       /* elem    */ NULL,              \
                                       /* count   */ 0,                 \
                                       /* pointee */ NULL,              \
                                       /* space   */ NULL,              \
                                       /* shape   */ NULL,              \
                                       /* rank    */ 0};                \
        return &t;                                                      \
    }

ROCKE_SCALAR_SINGLETON(rocke_i1, ROCKE_SCALAR_I1, "i1")
/* Logical only, like fp4e2m1: no LLVM rendering; its values travel packed. */
ROCKE_SCALAR_SINGLETON(rocke_i4, ROCKE_SCALAR_I4, "i4")
/* Unsigned data. u8 renders as LLVM i8 (LLVM integers carry no sign), so every op
 * whose result depends on signedness asks rocke_type_is_unsigned which form to
 * emit; u4, like i4, is logical only and travels packed. */
ROCKE_SCALAR_SINGLETON(rocke_u4, ROCKE_SCALAR_U4, "u4")
ROCKE_SCALAR_SINGLETON(rocke_u8, ROCKE_SCALAR_U8, "u8")
ROCKE_SCALAR_SINGLETON(rocke_i8, ROCKE_SCALAR_I8, "i8")
ROCKE_SCALAR_SINGLETON(rocke_i16, ROCKE_SCALAR_I16, "i16")
ROCKE_SCALAR_SINGLETON(rocke_i32, ROCKE_SCALAR_I32, "i32")
ROCKE_SCALAR_SINGLETON(rocke_i64, ROCKE_SCALAR_I64, "i64")
ROCKE_SCALAR_SINGLETON(rocke_bf16, ROCKE_SCALAR_BF16, "bf16")
ROCKE_SCALAR_SINGLETON(rocke_f16, ROCKE_SCALAR_F16, "f16")
ROCKE_SCALAR_SINGLETON(rocke_f32, ROCKE_SCALAR_F32, "f32")
ROCKE_SCALAR_SINGLETON(rocke_tf32, ROCKE_SCALAR_TF32, "tf32")
ROCKE_SCALAR_SINGLETON(rocke_f64, ROCKE_SCALAR_F64, "f64")
ROCKE_SCALAR_SINGLETON(rocke_fp8e4m3, ROCKE_SCALAR_FP8E4M3, "fp8e4m3")
ROCKE_SCALAR_SINGLETON(rocke_bf8e5m2, ROCKE_SCALAR_BF8E5M2, "bf8e5m2")

ROCKE_SCALAR_SINGLETON(rocke_fp4e2m1, ROCKE_SCALAR_FP4E2M1, "fp4e2m1")
ROCKE_SCALAR_SINGLETON(rocke_fp6e2m3, ROCKE_SCALAR_FP6E2M3, "fp6e2m3")
ROCKE_SCALAR_SINGLETON(rocke_fp6e3m2, ROCKE_SCALAR_FP6E3M2, "fp6e3m2")
ROCKE_SCALAR_SINGLETON(rocke_e8m0, ROCKE_SCALAR_E8M0, "e8m0")
ROCKE_SCALAR_SINGLETON(rocke_e5m3, ROCKE_SCALAR_E5M3, "e5m3")

#undef ROCKE_SCALAR_SINGLETON

const rocke_type_t* rocke_scalar_by_name(const char* name)
{
    if(!name)
        return NULL;
    if(strcmp(name, "i1") == 0)
        return rocke_i1();
    if(strcmp(name, "i4") == 0)
        return rocke_i4();
    if(strcmp(name, "u4") == 0)
        return rocke_u4();
    if(strcmp(name, "u8") == 0)
        return rocke_u8();
    if(strcmp(name, "i8") == 0)
        return rocke_i8();
    if(strcmp(name, "i16") == 0)
        return rocke_i16();
    if(strcmp(name, "i32") == 0)
        return rocke_i32();
    if(strcmp(name, "i64") == 0)
        return rocke_i64();
    if(strcmp(name, "bf16") == 0)
        return rocke_bf16();
    if(strcmp(name, "f16") == 0)
        return rocke_f16();
    if(strcmp(name, "tf32") == 0)
        return rocke_tf32();
    if(strcmp(name, "f32") == 0)
        return rocke_f32();
    if(strcmp(name, "f64") == 0)
        return rocke_f64();
    if(strcmp(name, "fp8e4m3") == 0 || strcmp(name, "e4m3") == 0)
        return rocke_fp8e4m3();
    if(strcmp(name, "bf8e5m2") == 0)
        return rocke_bf8e5m2();
    if(strcmp(name, "fp4e2m1") == 0)
        return rocke_fp4e2m1();
    if(strcmp(name, "fp6e2m3") == 0)
        return rocke_fp6e2m3();
    if(strcmp(name, "fp6e3m2") == 0)
        return rocke_fp6e3m2();
    if(strcmp(name, "e8m0") == 0)
        return rocke_e8m0();
    if(strcmp(name, "e5m3") == 0)
        return rocke_e5m3();
    return NULL;
}

const rocke_type_t* rocke_dtype_to_ir_type(const char* dtype)
{
    const rocke_dtype_info_t* info = rocke_dtype_info(dtype);
    if(!info)
        return NULL;
    if(strcmp(info->name, "fp16") == 0)
        return rocke_f16();
    if(strcmp(info->name, "fp32") == 0)
        return rocke_f32();
    if(strcmp(info->name, "fp64") == 0)
        return rocke_f64();
    return rocke_scalar_by_name(info->name);
}

/* Mirrors core/ir.py::dtype_to_ir_type, raising where rocke_dtype_to_ir_type
 * returns NULL. */
const rocke_type_t* rocke_require_ir_type(const char* dtype)
{
    const rocke_dtype_info_t* info = rocke_require_dtype_info(dtype);
    const rocke_type_t* t = rocke_dtype_to_ir_type(info->name);
    if(!t)
        throw ckc::ValueError(ckc::format_error("no logical IR type for dtype '%s'", info->name));
    return t;
}

/* VectorType(elem, count) -> "vec<{elem}x{count}>", allocated in `arena`. */
const rocke_type_t*
    rocke_i_vector_type_in_arena(rocke_arena_t* arena, const rocke_type_t* elem, int count)
{
    rocke_type_t* t = (rocke_type_t*)rocke_arena_calloc(arena, sizeof(*t));
    if(!t)
        return NULL;
    t->kind = ROCKE_TYPE_VECTOR;
    t->elem = elem;
    t->count = count;
    t->name = rocke_arena_printf(arena, "vec<%sx%d>", elem->name, count);
    return t->name ? t : NULL;
}

const rocke_type_t* rocke_vector_type(rocke_ir_builder_t* b, const rocke_type_t* elem, int count)
{
    const rocke_type_t* t;
    if(!rocke_i_live(b))
        return NULL;
    if(!elem)
        return (const rocke_type_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "vector_type: NULL element type");
    t = rocke_i_vector_type_in_arena(&b->arena, elem, count);
    if(!t)
        return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "vector_type: OOM");
    return t;
}

/* PtrType(pointee, space) -> "ptr<{pointee},{space}>" */
const rocke_type_t*
    rocke_ptr_type(rocke_ir_builder_t* b, const rocke_type_t* pointee, const char* space)
{
    rocke_type_t* t;
    if(!rocke_i_live(b))
        return NULL;
    if(!pointee)
        return (const rocke_type_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "ptr_type: NULL pointee type");
    if(!space)
        space = "global";
    t = (rocke_type_t*)rocke_arena_calloc(&b->arena, sizeof(*t));
    if(!t)
        return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "ptr_type: OOM");
    t->kind = ROCKE_TYPE_PTR;
    t->pointee = pointee;
    t->space = rocke_arena_strdup(&b->arena, space);
    if(!t->space)
        return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "ptr_type: OOM");
    t->name = rocke_arena_printf(&b->arena, "ptr<%s,%s>", pointee->name, t->space);
    if(!t->name)
        return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "ptr_type: OOM");
    return t;
}

/* SmemType(elem, shape) -> "smem<{elem}, [{d0}x{d1}...]>"
 * `exclusive` is kept OUT of the name (default 0 stays byte-identical). */
const rocke_type_t* rocke_smem_type(
    rocke_ir_builder_t* b, const rocke_type_t* elem, const int* shape, int rank, int exclusive)
{
    rocke_type_t* t;
    int* shape_copy = NULL;
    char* buf;
    size_t cap, off;
    int i;

    if(!rocke_i_live(b))
        return NULL;
    if(!elem)
        return (const rocke_type_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "smem_type: NULL element type");
    if(exclusive != 0 && exclusive != 1)
        return (const rocke_type_t*)rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "smem_type: exclusive must be 0 or 1, got %d", exclusive);
    if(rank < 0)
        rank = 0;

    t = (rocke_type_t*)rocke_arena_calloc(&b->arena, sizeof(*t));
    if(!t)
        return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "smem_type: OOM");

    if(rank > 0)
    {
        shape_copy = (int*)rocke_arena_alloc(&b->arena, (size_t)rank * sizeof(int));
        if(!shape_copy)
            return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "smem_type: OOM");
        for(i = 0; i < rank; ++i)
            shape_copy[i] = shape ? shape[i] : 0;
    }

    t->kind = ROCKE_TYPE_SMEM;
    t->elem = elem;
    t->shape = shape_copy;
    t->rank = rank;
    t->smem_exclusive = exclusive; /* guarded to 0/1 above */

    /* Build the "[d0xd1x...]" body, then the full canonical name. The Python
     * form is f"smem<{elem.name}, [{'x'.join(...)}]>". */
    cap = 32 + (size_t)rank * 16;
    buf = (char*)rocke_arena_alloc(&b->arena, cap);
    if(!buf)
        return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "smem_type: OOM");
    off = 0;
    for(i = 0; i < rank; ++i)
    {
        char tmp[16];
        int n = snprintf(tmp, sizeof(tmp), "%d", shape_copy ? shape_copy[i] : 0);
        if(n < 0)
            n = 0;
        if(i > 0 && off + 1 < cap)
            buf[off++] = 'x';
        if(off + (size_t)n < cap)
        {
            memcpy(buf + off, tmp, (size_t)n);
            off += (size_t)n;
        }
    }
    buf[off < cap ? off : cap - 1] = '\0';

    t->name = rocke_arena_printf(&b->arena, "smem<%s, [%s]>", elem->name, buf);
    if(!t->name)
        return (const rocke_type_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "smem_type: OOM");
    return t;
}

/* Pointer widths by address space, as the AMDGPU data layout states them (p3 is
 * 32 bits; global, constant and flat pointers are 64). Mirrors _POINTER_BITS. */
static int rocke_i_pointer_bits(const char* space)
{
    return space && strcmp(space, "lds") == 0 ? 32 : 64;
}

/* Mirrors core/ir.py::type_bits. A scalar's width comes from its format
 * (k_dtype_info in dtypes.cpp, the one home of format widths). */
int rocke_i_type_bits(const rocke_type_t* t)
{
    switch(t->kind)
    {
    case ROCKE_TYPE_VECTOR:
        return t->count * rocke_i_type_bits(t->elem);
    case ROCKE_TYPE_PTR:
        return rocke_i_pointer_bits(t->space);
    case ROCKE_TYPE_SMEM:
        throw ckc::TypeError(
            ckc::format_error("%s is an LDS allocation, not a value with a bit width", t->name));
    case ROCKE_TYPE_SCALAR:
        break;
    }
    return rocke_require_dtype_info(t->name)->encoded_bits;
}

/* Mirrors core/ir.py::type_bytes; the refusal text is the Python engine's. */
int rocke_i_type_bytes(const rocke_type_t* t)
{
    const int bits = rocke_i_type_bits(t);
    if(bits % 8 != 0)
    {
        throw ckc::ValueError(ckc::format_error(
            "type_bytes failed - type=%s (%d bits), expected a whole number of bytes",
            t->name,
            bits));
    }
    return bits / 8;
}

/* Python type(value).__name__ for an attribute value that is not an int. */
static const char* rocke_attr_kind_name(const rocke_attr_value_t* attr)
{
    switch(attr->kind)
    {
    case ROCKE_ATTR_FLOAT:
        return "float";
    case ROCKE_ATTR_STR:
        return "str";
    case ROCKE_ATTR_BOOL:
        return "bool";
    default:
        return "list";
    }
}

/* Mirrors core/ir.py::vector_access_align. */
int64_t rocke_i_vector_access_align(int64_t lanes, const rocke_type_t* elem)
{
    const int64_t elem_bytes = rocke_i_type_bytes(elem);
    const int64_t width = lanes * elem_bytes;
    return (width & (width - 1)) == 0 ? width : elem_bytes;
}

/* Mirrors core/ir.py::smem_vector_access_align. */
int64_t rocke_i_smem_vector_access_align(const rocke_type_t* smem_type,
                                         int64_t lanes,
                                         const rocke_type_t* elem)
{
    const int64_t natural = rocke_i_vector_access_align(lanes, elem);
    const int64_t innermost = (smem_type != NULL && smem_type->shape != NULL && smem_type->rank > 0)
                                  ? smem_type->shape[smem_type->rank - 1]
                                  : 0;
    if(innermost <= 0)
    {
        return natural;
    }
    /* gcd(access width, row), in bytes, as Python math.gcd. */
    const rocke_type_t* tile_elem = smem_type->elem ? smem_type->elem : elem;
    int64_t row_bound = lanes * rocke_i_type_bytes(elem);
    int64_t remainder = innermost * rocke_i_type_bytes(tile_elem);
    while(remainder != 0)
    {
        const int64_t next = row_bound % remainder;
        row_bound = remainder;
        remainder = next;
    }
    return natural < row_bound ? natural : row_bound;
}

/* Mirrors the value rule of core/ir.py::_checked_align. */
bool rocke_i_is_valid_align(int64_t align)
{
    return align > 0 && (align & (align - 1)) == 0;
}

/* Mirrors core/ir.py::align_attr (0 stands for its None); the refusal texts are
 * the Python engine's. */
int64_t rocke_i_align_attr(const rocke_op_t* op)
{
    const rocke_attr_value_t* attr = rocke_attr_get(&op->attrs, "align");
    if(!attr)
    {
        return 0;
    }
    /* A non-integer align (a bool, a float, ...) is refused, never read as
     * missing. */
    if(attr->kind != ROCKE_ATTR_INT)
    {
        throw ckc::TypeError(ckc::format_error("%s failed - align=%s, expected an integer",
                                               rocke_opcode_name(op->opcode),
                                               rocke_attr_kind_name(attr)));
    }
    const int64_t align = attr->u.i;
    if(!rocke_i_is_valid_align(align))
    {
        throw ckc::ValueError(ckc::format_error(
            ROCKE_I_ALIGN_NOT_POWER_OF_TWO_FMT, rocke_opcode_name(op->opcode), (long long)align));
    }
    return align;
}

/* Mirrors core/ir.py::claimed_align. */
int64_t rocke_i_claimed_align(const rocke_op_t* op, int64_t lanes, const rocke_type_t* elem)
{
    const int64_t align = rocke_i_align_attr(op);
    return align != 0 ? align : rocke_i_vector_access_align(lanes, elem);
}

/* Python core/ir.py::_buffer_access_bytes; the texts are the Python engine's. */
int rocke_i_buffer_access_bytes(
    const char* op_name, const rocke_type_t* elem, int count, char* err, size_t err_cap)
{
    int bits;
    int64_t nbytes;
    if(elem->kind != ROCKE_TYPE_SCALAR)
    {
        snprintf(
            err, err_cap, "%s: the element type must be a scalar, got %s", op_name, elem->name);
        return 0;
    }
    /* Python core.storage.SCALE_ENCODINGS: whole bytes, but no value form in the IR
     * (no LLVM or HIP type in either engine). */
    if(strcmp(elem->name, "e8m0") == 0 || strcmp(elem->name, "e5m3") == 0)
    {
        snprintf(err,
                 err_cap,
                 "%s: %s is an MMA scale encoding with no value form; move its bytes as u8",
                 op_name,
                 elem->name);
        return 0;
    }
    bits = rocke_i_type_bits(elem);
    if(bits % 8 != 0)
    {
        snprintf(err,
                 err_cap,
                 "%s: %s elements are %d bits, not whole bytes; a buffer access moves whole bytes",
                 op_name,
                 elem->name,
                 bits);
        return 0;
    }
    if(count < 1)
    {
        snprintf(err, err_cap, "%s: n must be at least 1, got %d", op_name, count);
        return 0;
    }
    /* In 64 bits: count * bits overflows an int for a large count (Python's
     * ints do not overflow, and the texts must match). */
    nbytes = (int64_t)count * bits / 8;
    if(nbytes != 1 && nbytes != 2 && nbytes != 4 && nbytes != 8 && nbytes != 16)
    {
        snprintf(err,
                 err_cap,
                 "%s: %d x %s is %lld bytes; a buffer access moves 1, 2, 4, 8 or 16 bytes",
                 op_name,
                 count,
                 elem->name,
                 (long long)nbytes);
        return 0;
    }
    return (int)nbytes;
}

/* Python core/ir.py::_buffer_vector_bytes; the texts are the Python engine's. */
int rocke_i_buffer_vector_bytes(
    const char* op_name, const char* role, const rocke_type_t* t, char* err, size_t err_cap)
{
    if(t->kind != ROCKE_TYPE_VECTOR)
    {
        snprintf(err,
                 err_cap,
                 "%s: the %s must be a vector, got %s; a one-element vector is vector_splat(x, 1)",
                 op_name,
                 role,
                 t->name);
        return 0;
    }
    return rocke_i_buffer_access_bytes(op_name, t->elem, t->count, err, err_cap);
}

/* Python core/ir.py::_buffer_op_bytes; the texts are the Python engine's. */
int rocke_i_buffer_op_bytes(const rocke_op_t* op, char* err, size_t err_cap)
{
    int operands, results;
    const char* role;
    const char* expected;
    if(op->opcode == ROCKE_OP_TILE_BUFFER_LOAD_VN)
    {
        operands = 3;
        results = 1;
        role = "result";
        expected = "3 operands / 1 result";
    }
    else if(op->opcode == ROCKE_OP_TILE_BUFFER_STORE_VN)
    {
        operands = 4;
        results = 0;
        role = "value";
        expected = "4 operands / 0 results";
    }
    else
    {
        snprintf(err, err_cap, "%s is not a buffer_load_vN or buffer_store_vN op", op->name);
        return 0;
    }
    if(op->num_operands != operands || op->num_results != results)
    {
        snprintf(err,
                 err_cap,
                 "%s: expected %s, got %d / %d",
                 op->name,
                 expected,
                 op->num_operands,
                 op->num_results);
        return 0;
    }
    return rocke_i_buffer_vector_bytes(
        op->name, role, results ? op->results[0]->type : op->operands[3]->type, err, err_cap);
}

/* Python core/ir.py::_global_ptr_offset_error; the texts are the Python engine's. */
const char* rocke_i_global_ptr_offset_error(const rocke_type_t* ptr_type,
                                            const rocke_type_t* byte_off_type,
                                            const rocke_type_t* result_type,
                                            char* buf,
                                            size_t cap)
{
    if(ptr_type->kind != ROCKE_TYPE_PTR || !ptr_type->space
       || strcmp(ptr_type->space, "global") != 0)
    {
        snprintf(
            buf, cap, "global_ptr_offset ptr must be a global pointer, got %s", ptr_type->name);
        return buf;
    }
    if(!rocke_type_eq(byte_off_type, rocke_i64()))
    {
        snprintf(buf,
                 cap,
                 "global_ptr_offset byte_off must be i64, got %s; widen it with sext (a signed "
                 "offset) or zext (an unsigned one)",
                 byte_off_type->name);
        return buf;
    }
    if(result_type && !rocke_type_eq(result_type, ptr_type))
    {
        snprintf(buf,
                 cap,
                 "global_ptr_offset result must have the pointer's type %s, got %s",
                 ptr_type->name,
                 result_type->name);
        return buf;
    }
    return NULL;
}

/* Python core/ir.py::_global_ptr_offset_op_error. */
const char* rocke_i_global_ptr_offset_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(op->num_operands != 2 || op->num_results != 1)
    {
        snprintf(buf, cap, "global_ptr_offset expects two operands and one result");
        return buf;
    }
    return rocke_i_global_ptr_offset_error(
        op->operands[0]->type, op->operands[1]->type, op->results[0]->type, buf, cap);
}

/* Python core/ir.py::_global_ptr_to_i64_error; the texts are the Python engine's. */
const char* rocke_i_global_ptr_to_i64_error(const rocke_type_t* ptr_type,
                                            const rocke_type_t* result_type,
                                            char* buf,
                                            size_t cap)
{
    if(ptr_type->kind != ROCKE_TYPE_PTR || !ptr_type->space
       || strcmp(ptr_type->space, "global") != 0)
    {
        snprintf(
            buf, cap, "global_ptr_to_i64 ptr must be a global pointer, got %s", ptr_type->name);
        return buf;
    }
    if(result_type && !rocke_type_eq(result_type, rocke_i64()))
    {
        snprintf(buf, cap, "global_ptr_to_i64 result must be i64, got %s", result_type->name);
        return buf;
    }
    return NULL;
}

/* Python core/ir.py::_global_ptr_to_i64_op_error. */
const char* rocke_i_global_ptr_to_i64_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(op->num_operands != 1 || op->num_results != 1)
    {
        snprintf(buf, cap, "global_ptr_to_i64 expects one operand and one result");
        return buf;
    }
    return rocke_i_global_ptr_to_i64_error(op->operands[0]->type, op->results[0]->type, buf, cap);
}

/* Python core/ir.py::_ldexp_types_error; the text is the Python engine's. */
const char* rocke_i_ldexp_types_error(const rocke_type_t* value_type,
                                      const rocke_type_t* exponent_type,
                                      const rocke_type_t* result_type,
                                      char* buf,
                                      size_t cap)
{
    if(!rocke_type_eq(value_type, rocke_f32()) || !rocke_type_eq(exponent_type, rocke_i32())
       || !rocke_type_eq(result_type, rocke_f32()))
    {
        snprintf(buf,
                 cap,
                 "ldexp takes an f32 value and an i32 exponent and gives an f32, got %s, %s -> %s",
                 value_type->name,
                 exponent_type->name,
                 result_type->name);
        return buf;
    }
    return NULL;
}

/* Python core/ir.py::_ldexp_op_error; the texts are the Python engine's. */
const char* rocke_i_ldexp_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(op->num_operands != 2 || op->num_results != 1 || op->num_regions != 0)
    {
        snprintf(buf, cap, "ldexp takes two operands and gives one result");
        return buf;
    }
    return rocke_i_ldexp_types_error(
        op->operands[0]->type, op->operands[1]->type, op->results[0]->type, buf, cap);
}

/* Python core/ir.py::_trap_op_error; the text is the Python engine's. */
const char* rocke_i_trap_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(op->num_operands != 0 || op->num_results != 0 || op->num_regions != 0)
    {
        snprintf(buf, cap, "trap takes no operands, results or regions");
        return buf;
    }
    return NULL;
}

/* Python core/ir.py::_smem_store_lanes_error; the texts are the Python engine's. */
const char* rocke_i_smem_store_lanes_error(const char* store,
                                           const rocke_type_t* value_type,
                                           int64_t width,
                                           const char* width_param,
                                           char* buf,
                                           size_t cap)
{
    const int64_t lanes = rocke_i_count_of(value_type);
    if(lanes != width)
    {
        snprintf(buf,
                 cap,
                 "%s failed - lanes=%lld, expected %s=%lld",
                 store,
                 (long long)lanes,
                 width_param,
                 (long long)width);
        return buf;
    }
    return NULL;
}

/* Python core/ir.py::_vec_width: the integer `vec` attribute of `op`, its
 * width in elements, written to `width`; false when it has none. */
static bool vec_width(const rocke_op_t* op, int64_t* width)
{
    return rocke_attr_get_int(&op->attrs, "vec", width);
}

/* Python core/ir.py::_smem_store_vN_op_error; the texts are the Python engine's. */
const char* rocke_i_smem_store_vN_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    int64_t width = 0;
    if(op->num_operands == 0 || !vec_width(op, &width))
    {
        return NULL;
    }
    return rocke_i_smem_store_lanes_error(rocke_opcode_name(op->opcode),
                                          op->operands[op->num_operands - 1]->type,
                                          width,
                                          "vec",
                                          buf,
                                          cap);
}

/* Python core/ir.py::_type_name_message; the text is the Python engine's. */
const char* rocke_i_type_name_message(const char* what,
                                      const char* param,
                                      const char* type_name,
                                      const char* expected,
                                      char* buf,
                                      size_t cap)
{
    snprintf(buf, cap, "%s failed - %s='%s', expected %s", what, param, type_name, expected);
    return buf;
}

/* Python core/ir.py::_value_element_error; the texts are the Python engine's. */
const char* rocke_i_value_element_error(const char* access,
                                        const rocke_type_t* value_type,
                                        int value_index,
                                        const char* expected,
                                        char* buf,
                                        size_t cap)
{
    char what[ROCKE_ERR_MSG_CAP];
    snprintf(what, sizeof what, "%s operand", access);
    if(rocke_i_untyped_value_message(value_type, what, value_index, "an IR type", buf, cap))
    {
        return buf;
    }
    const char* element = rocke_i_elem_of(value_type)->name;
    if(strcmp(element, expected) == 0)
    {
        return NULL;
    }
    return rocke_i_type_name_message(access, "value element type", element, expected, buf, cap);
}

/* Python core/ir.py::_smem_store_vN_f32_error; the texts are the Python engine's. */
rocke_status_t rocke_i_smem_store_vN_f32_error(const char* store,
                                               const rocke_type_t* value_type,
                                               int value_index,
                                               const int64_t* width,
                                               const char* width_param,
                                               char* buf,
                                               size_t cap)
{
    if(rocke_i_value_element_error(store, value_type, value_index, "f32", buf, cap))
    {
        return ROCKE_ERR_TYPE;
    }
    if(width && rocke_i_smem_store_lanes_error(store, value_type, *width, width_param, buf, cap))
    {
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

/* Python core/ir.py::_smem_store_vN_f32_op_error; the texts are the Python engine's. */
rocke_status_t rocke_i_smem_store_vN_f32_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(op->num_operands == 0)
    {
        return ROCKE_OK;
    }
    int64_t width = 0;
    const bool has_width = vec_width(op, &width);
    const int value_index = op->num_operands - 1;
    return rocke_i_smem_store_vN_f32_error(rocke_opcode_name(op->opcode),
                                           op->operands[value_index]->type,
                                           value_index,
                                           has_width ? &width : NULL,
                                           "vec",
                                           buf,
                                           cap);
}

const char* rocke_i_gpu_check_failed_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(op->num_operands != 0 || op->num_results != 0 || op->num_regions != 0)
    {
        snprintf(buf, cap, "gpu_check_failed takes no operands, results or regions");
        return buf;
    }
    return NULL;
}

const char* rocke_i_gpu_check_word_symbol(rocke_arena_t* arena, const char* kernel_name)
{
    return rocke_arena_printf(arena, "rocke_gpu_check_failed_%s", kernel_name ? kernel_name : "");
}

static bool rocke_i_region_checks_on_gpu(const rocke_region_t* region)
{
    for(int i = 0; region && i < region->num_ops; i++)
    {
        const rocke_op_t* op = region->ops[i];
        if(op->opcode == ROCKE_OP_TILE_GPU_CHECK_FAILED)
            return true;
        for(int r = 0; r < op->num_regions; r++)
            if(rocke_i_region_checks_on_gpu(op->regions[r]))
                return true;
    }
    return false;
}

bool rocke_i_kernel_checks_on_gpu(const rocke_kernel_def_t* kernel)
{
    return kernel && rocke_i_region_checks_on_gpu(kernel->body);
}

/* Structural equality == Python frozen-dataclass __eq__: canonical name encodes
 * kind + all components, so a name compare is sufficient. NULL-safe. */
bool rocke_type_eq(const rocke_type_t* a, const rocke_type_t* b)
{
    if(a == b)
        return true;
    if(!a || !b)
        return false;
    if(!a->name || !b->name)
        return false;
    return strcmp(a->name, b->name) == 0;
}

/* Python core/ir.py::_is_unsigned. */
bool rocke_type_is_unsigned(const rocke_type_t* t)
{
    const rocke_type_t* elem = (t != NULL && t->kind == ROCKE_TYPE_VECTOR) ? t->elem : t;
    return elem != NULL && elem->kind == ROCKE_TYPE_SCALAR
           && (elem->scalar == ROCKE_SCALAR_U8 || elem->scalar == ROCKE_SCALAR_U4);
}

bool rocke_cache_policy_from_name(const char* name, rocke_cache_policy_t* out)
{
    static const struct
    {
        const char* name;
        rocke_cache_policy_t bits;
    } table[] = {{"all", ROCKE_CACHE_ALL},
                 {"global", ROCKE_CACHE_GLOBAL},
                 {"stream", ROCKE_CACHE_STREAM},
                 {"nt", ROCKE_NON_TEMPORAL}};
    if(!name || !out)
        return false;
    for(size_t i = 0; i < sizeof(table) / sizeof(table[0]); ++i)
    {
        if(strcmp(name, table[i].name) == 0)
        {
            *out = table[i].bits;
            return true;
        }
    }
    return false;
}

/* ============================== ATTR MAP ================================ */

void rocke_attr_map_init(rocke_attr_map_t* m)
{
    if(!m)
        return;
    m->entries = NULL;
    m->count = 0;
    m->cap = 0;
}

/* Find an existing entry by key (linear; maps are small). */
static rocke_attr_entry_t* rocke_attr_find(rocke_attr_map_t* m, const char* key)
{
    int i;
    if(!m || !key)
        return NULL;
    for(i = 0; i < m->count; ++i)
    {
        if(m->entries[i].key && strcmp(m->entries[i].key, key) == 0)
            return &m->entries[i];
    }
    return NULL;
}

/* Reserve a slot for `key`: return the existing entry (overwrite semantics,
 * matching Python dict assignment) or append a fresh one. Growth reallocates
 * into the arena (old block is leaked into the arena, freed in bulk). Returns
 * NULL on a dead builder or OOM (sticky error set). */
static rocke_attr_entry_t*
    rocke_attr_reserve(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key)
{
    rocke_attr_entry_t* e;
    if(!rocke_i_live(b) || !m || !key)
        return NULL;

    e = rocke_attr_find(m, key);
    if(e)
        return e;

    if(m->count >= m->cap)
    {
        int new_cap = m->cap ? m->cap * 2 : 4;
        rocke_attr_entry_t* ne = (rocke_attr_entry_t*)rocke_arena_alloc(
            &b->arena, (size_t)new_cap * sizeof(rocke_attr_entry_t));
        if(!ne)
            return (rocke_attr_entry_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "attr: OOM");
        if(m->count > 0 && m->entries)
            memcpy(ne, m->entries, (size_t)m->count * sizeof(rocke_attr_entry_t));
        m->entries = ne;
        m->cap = new_cap;
    }

    e = &m->entries[m->count];
    e->key = rocke_arena_strdup(&b->arena, key);
    if(!e->key)
        return (rocke_attr_entry_t*)rocke_i_set_err(b, ROCKE_ERR_OOM, "attr: OOM");
    memset(&e->value, 0, sizeof(e->value));
    m->count += 1;
    return e;
}

void rocke_attr_set_int(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, int64_t v)
{
    rocke_attr_entry_t* e = rocke_attr_reserve(b, m, key);
    if(!e)
        return;
    e->value.kind = ROCKE_ATTR_INT;
    e->value.u.i = v;
}

void rocke_attr_set_float(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, double v)
{
    rocke_attr_entry_t* e = rocke_attr_reserve(b, m, key);
    if(!e)
        return;
    e->value.kind = ROCKE_ATTR_FLOAT;
    e->value.u.f = v;
}

void rocke_attr_set_str(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, const char* v)
{
    rocke_attr_entry_t* e = rocke_attr_reserve(b, m, key);
    if(!e)
        return;
    e->value.kind = ROCKE_ATTR_STR;
    if(v)
    {
        e->value.u.s = rocke_arena_strdup(&b->arena, v);
        if(!e->value.u.s)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "attr: OOM");
            return;
        }
    }
    else
    {
        e->value.u.s = NULL;
    }
}

void rocke_attr_set_bool(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, bool v)
{
    rocke_attr_entry_t* e = rocke_attr_reserve(b, m, key);
    if(!e)
        return;
    e->value.kind = ROCKE_ATTR_BOOL;
    e->value.u.b = v;
}

void rocke_attr_set_int_list(
    rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, const int64_t* vals, int count)
{
    rocke_attr_entry_t* e = rocke_attr_reserve(b, m, key);
    if(!e)
        return;
    e->value.kind = ROCKE_ATTR_INT_LIST;
    e->value.u.ilist.count = count;
    e->value.u.ilist.ints = NULL;
    if(count > 0)
    {
        int64_t* arr = (int64_t*)rocke_arena_alloc(&b->arena, (size_t)count * sizeof(int64_t));
        if(!arr)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "attr: OOM");
            return;
        }
        if(vals)
            memcpy(arr, vals, (size_t)count * sizeof(int64_t));
        e->value.u.ilist.ints = arr;
    }
}

const rocke_attr_value_t* rocke_attr_get(const rocke_attr_map_t* m, const char* key)
{
    rocke_attr_entry_t* e = rocke_attr_find((rocke_attr_map_t*)m, key);
    return e ? &e->value : NULL;
}

bool rocke_attr_get_int(const rocke_attr_map_t* m, const char* key, int64_t* out)
{
    const rocke_attr_value_t* v = rocke_attr_get(m, key);
    if(!v || v->kind != ROCKE_ATTR_INT)
        return false;
    if(out)
        *out = v->u.i;
    return true;
}

bool rocke_attr_get_float(const rocke_attr_map_t* m, const char* key, double* out)
{
    const rocke_attr_value_t* v = rocke_attr_get(m, key);
    if(!v)
        return false;
    /* Accept an int stored where a float is expected (Python's duck typing). */
    if(v->kind == ROCKE_ATTR_FLOAT)
    {
        if(out)
            *out = v->u.f;
        return true;
    }
    if(v->kind == ROCKE_ATTR_INT)
    {
        if(out)
            *out = (double)v->u.i;
        return true;
    }
    return false;
}

const char* rocke_attr_get_str(const rocke_attr_map_t* m, const char* key)
{
    const rocke_attr_value_t* v = rocke_attr_get(m, key);
    if(!v || v->kind != ROCKE_ATTR_STR)
        return NULL;
    return v->u.s;
}

/* ir._INT_ADD_WRAPS / ir._INT_CMP_PREDICATES / ir._VECTOR_CMP_PREDICATES /
 * ir._FCMP_PREDICATES. */
static const char* const k_int_add_wraps[] = {"nsw", "nuw", NULL};
static const char* const k_int_cmp_predicates[] = {"lt", "le", "gt", "ge", "eq", "ne", "ult", NULL};
static const char* const k_vector_cmp_predicates[] = {"lt", "le", "gt", "ge", "eq", "ne", NULL};
static const char* const k_fcmp_predicates[]
    = {"olt", "ole", "ogt", "oge", "oeq", "one", "ord", "uno", NULL};

const char*
    rocke_i_missing_attr_message(const char* op_name, const char* key, char* buf, size_t cap)
{
    snprintf(buf, cap, "op '%s' missing required attr '%s'", op_name, key);
    return buf;
}

/* ir._string_attr_error: the error for the string attr `key` of `op_name`,
 * or NULL when it is one of `allowed`, or absent and not `required`;
 * `not_a_string` is the error for a value of another kind. A returned error
 * is written to `buf`. */
static const char* string_attr_error(const rocke_attr_map_t* attrs,
                                     const char* op_name,
                                     const char* key,
                                     const char* const* allowed,
                                     const char* not_a_string,
                                     bool required,
                                     char* buf,
                                     size_t cap)
{
    const rocke_attr_value_t* v = rocke_attr_get(attrs, key);
    if(!v)
        return required ? rocke_i_missing_attr_message(op_name, key, buf, cap) : NULL;
    if(v->kind != ROCKE_ATTR_STR)
    {
        snprintf(buf, cap, "%s", not_a_string);
        return buf;
    }
    bool known = false;
    for(const char* const* s = allowed; *s; ++s)
    {
        if(strcmp(v->u.s, *s) == 0)
            known = true;
    }
    if(!known)
    {
        snprintf(buf, cap, "%s: unknown %s '%s'", op_name, key, v->u.s);
        return buf;
    }
    return NULL;
}

/* The unsigned form `unsigned_value` of the string attr `key` of `op_name`
 * (add's "nuw", cmp's "ult") takes i32 or i64 operands only: the error when
 * the attr is that form on operands of another type, else NULL. */
static const char* unsigned_form_width_error(const rocke_attr_map_t* attrs,
                                             const char* op_name,
                                             const char* key,
                                             const char* unsigned_value,
                                             const rocke_type_t* operand_type,
                                             char* buf,
                                             size_t cap)
{
    const char* value = rocke_attr_get_str(attrs, key);
    const char* type_name = operand_type ? operand_type->name : "?";
    if(!value || strcmp(value, unsigned_value) != 0 || strcmp(type_name, "i32") == 0
       || strcmp(type_name, "i64") == 0)
    {
        return NULL;
    }
    snprintf(buf,
             cap,
             "%s: %s '%s' needs i32 or i64 operands, got %s",
             op_name,
             key,
             unsigned_value,
             type_name);
    return buf;
}

const char* rocke_i_add_wrap_error(const rocke_attr_map_t* attrs,
                                   const rocke_type_t* operand_type,
                                   char* buf,
                                   size_t cap)
{
    const char* wrap_error = string_attr_error(attrs,
                                               "arith.add",
                                               "wrap",
                                               k_int_add_wraps,
                                               "arith.add: wrap must be the string 'nsw' or 'nuw'",
                                               false,
                                               buf,
                                               cap);
    if(wrap_error)
    {
        return wrap_error;
    }
    return unsigned_form_width_error(attrs, "arith.add", "wrap", "nuw", operand_type, buf, cap);
}

/* ir._FCMP_OPERAND_TYPES: the float types the IR computes in. */
static const char* const k_fcmp_operand_types[] = {"f16", "bf16", "f32", "f64", NULL};

bool rocke_i_is_integer_type_name(const char* type_name)
{
    /* ir._INTEGER_ELEMENT_TYPES: the canonical names of the integer and
     * predicate dtypes, matched exactly as the Python membership test does. A
     * vector or pointer type name is no dtype. */
    const rocke_dtype_info_t* info = type_name ? rocke_dtype_info(type_name) : NULL;
    return info && strcmp(info->name, type_name) == 0
           && (info->category == ROCKE_DTYPE_INTEGER || info->category == ROCKE_DTYPE_PREDICATE);
}

const char* rocke_i_global_store_ordering_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(!rocke_attr_get(&op->attrs, "ordering"))
        return NULL;
    const char* ord = rocke_attr_get_str(&op->attrs, "ordering");
    if(!ord
       || (strcmp(ord, "monotonic") != 0 && strcmp(ord, "release") != 0
           && strcmp(ord, "seq_cst") != 0))
    {
        snprintf(buf, cap, "unknown global_store ordering '%s'", ord ? ord : "");
        return buf;
    }
    if(op->num_operands < 3)
    {
        snprintf(buf, cap, "memref.global_store_typed missing value operand");
        return buf;
    }
    const rocke_type_t* vt = op->operands[2]->type;
    if(vt->kind == ROCKE_TYPE_VECTOR)
    {
        snprintf(buf,
                 cap,
                 "global_store with ordering='%s' requires a scalar value, got %s",
                 ord,
                 vt->name);
        return buf;
    }
    int nbytes = 0;
    try
    {
        nbytes = rocke_i_type_bytes(vt);
    }
    catch(const ckc::Error&)
    {
        nbytes = 0;
    }
    if(nbytes <= 0)
    {
        snprintf(buf,
                 cap,
                 "global_store with ordering='%s' requires a byte-sized scalar, got %s",
                 ord,
                 vt->name);
        return buf;
    }
    if(nbytes != 1 && nbytes != 2 && nbytes != 4 && nbytes != 8)
    {
        snprintf(buf,
                 cap,
                 "global_store with ordering='%s' requires a 1/2/4/8-byte scalar, "
                 "got %s (%d bytes)",
                 ord,
                 vt->name,
                 nbytes);
        return buf;
    }
    const rocke_attr_value_t* av = rocke_attr_get(&op->attrs, "align");
    int64_t align_val = 1;
    bool align_ok = true;
    if(av)
    {
        if(av->kind == ROCKE_ATTR_INT)
            align_val = av->u.i;
        else
            align_ok = false;
    }
    if(!align_ok || align_val < nbytes)
    {
        snprintf(buf,
                 cap,
                 "global_store with ordering='%s' requires align >= %d for %s, got align=%lld",
                 ord,
                 nbytes,
                 vt->name,
                 (long long)align_val);
        return buf;
    }
    return NULL;
}

const char* rocke_i_comm_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    const char* prov = rocke_attr_get_str(&op->attrs, "provider");
    if(rocke_attr_get(&op->attrs, "provider") && (!prov || strcmp(prov, "cco") != 0))
    {
        snprintf(buf, cap, "%s: unknown comm provider", rocke_opcode_name(op->opcode));
        return buf;
    }
    switch(op->opcode)
    {
    case ROCKE_OP_COMM_PUT:
    {
        static const char* const k_put_types[8]
            = {"i64", "i32", "i64", "i64", "i64", "i64", "i64", "i32"};
        bool ok = (op->num_operands == 8 && op->num_results == 0);
        for(int i = 0; ok && i < 8; ++i)
        {
            if(!op->operands[i]->type || strcmp(op->operands[i]->type->name, k_put_types[i]) != 0)
                ok = false;
        }
        if(!ok)
        {
            snprintf(buf,
                     cap,
                     "comm.put expects (i64 ctx, i32 peer, i64 dst_window, i64 dst_offset, "
                     "i64 src_window, i64 src_offset, i64 nbytes, i32 queue)");
            return buf;
        }
        const rocke_attr_value_t* rs = rocke_attr_get(&op->attrs, "remote_signal");
        if(rs && rs->kind != ROCKE_ATTR_BOOL)
        {
            snprintf(buf, cap, "comm.put remote_signal attr must be bool");
            return buf;
        }
        return NULL;
    }
    case ROCKE_OP_COMM_PEER_PTR:
    {
        if(op->num_operands != 3 || op->num_results != 1
           || strcmp(op->operands[0]->type->name, "i64") != 0
           || strcmp(op->operands[1]->type->name, "i32") != 0
           || strcmp(op->operands[2]->type->name, "i64") != 0)
        {
            snprintf(buf,
                     cap,
                     "comm.peer_ptr expects (i64 window, i32 peer, i64 byte_offset) and one "
                     "result");
            return buf;
        }
        const rocke_type_t* rt = op->results[0]->type;
        if(!rt || rt->kind != ROCKE_TYPE_PTR || !rt->space || strcmp(rt->space, "global") != 0)
        {
            snprintf(buf, cap, "comm.peer_ptr expects a global pointer result");
            return buf;
        }
        return NULL;
    }
    case ROCKE_OP_COMM_LOCAL_PTR:
    {
        if(op->num_operands != 2 || op->num_results != 1
           || strcmp(op->operands[0]->type->name, "i64") != 0
           || strcmp(op->operands[1]->type->name, "i64") != 0)
        {
            snprintf(
                buf, cap, "comm.local_ptr expects (i64 window, i64 byte_offset) and one result");
            return buf;
        }
        const rocke_type_t* rt = op->results[0]->type;
        if(!rt || rt->kind != ROCKE_TYPE_PTR || !rt->space || strcmp(rt->space, "global") != 0)
        {
            snprintf(buf, cap, "comm.local_ptr expects a global pointer result");
            return buf;
        }
        return NULL;
    }
    case ROCKE_OP_COMM_QUIET:
    {
        if(op->num_operands != 3 || op->num_results != 0
           || strcmp(op->operands[0]->type->name, "i64") != 0
           || strcmp(op->operands[1]->type->name, "i32") != 0
           || strcmp(op->operands[2]->type->name, "i32") != 0)
        {
            snprintf(buf, cap, "comm.quiet expects (i64 ctx, i32 peer, i32 queue)");
            return buf;
        }
        return NULL;
    }
    case ROCKE_OP_COMM_WAIT_SIGNAL:
    {
        if(op->num_operands != 4 || op->num_results != 0
           || strcmp(op->operands[0]->type->name, "i64") != 0
           || strcmp(op->operands[1]->type->name, "i32") != 0
           || strcmp(op->operands[2]->type->name, "i32") != 0
           || strcmp(op->operands[3]->type->name, "i64") != 0)
        {
            snprintf(buf,
                     cap,
                     "comm.wait_signal expects (i64 ctx, i32 src_peer, i32 queue, i64 expected)");
            return buf;
        }
        return NULL;
    }
    default:
        return NULL;
    }
}

const char* rocke_i_cmp_pred_error(const rocke_attr_map_t* attrs,
                                   const rocke_type_t* operand_type,
                                   char* buf,
                                   size_t cap)
{
    const char* pred_error = string_attr_error(attrs,
                                               "arith.cmp",
                                               "pred",
                                               k_int_cmp_predicates,
                                               "arith.cmp: pred must be a string",
                                               true,
                                               buf,
                                               cap);
    if(pred_error)
    {
        return pred_error;
    }
    return unsigned_form_width_error(attrs, "arith.cmp", "pred", "ult", operand_type, buf, cap);
}

/* ir._OPERAND_ORDINALS: the ordinal names of an op's operands. */
static const char* const k_operand_ordinals[] = {"first", "second", "third"};
/* How many operands the operand rule names: it refuses more before it reads a
 * type, so its callers collect at most this many types. */
static constexpr int k_num_operand_ordinals
    = (int)(sizeof k_operand_ordinals / sizeof k_operand_ordinals[0]);

/* The types of the first `num_operands` of `operands`, at most
 * k_num_operand_ordinals of them, into `operand_types`. */
static void collect_operand_types(const rocke_value_t* const* operands,
                                  int num_operands,
                                  const rocke_type_t* operand_types[k_num_operand_ordinals])
{
    for(int index = 0; index < num_operands && index < k_num_operand_ordinals; ++index)
    {
        operand_types[index] = operands[index]->type;
    }
}

const char* rocke_i_operand_types_error(const char* op_name,
                                        const rocke_type_t* const* operand_types,
                                        int num_operands,
                                        char* buf,
                                        size_t cap)
{
    if(num_operands > k_num_operand_ordinals)
    {
        snprintf(buf,
                 cap,
                 "%s operand rule failed - operands=%d, expected at most %d",
                 op_name,
                 num_operands,
                 k_num_operand_ordinals);
        return buf;
    }
    char what[ROCKE_ERR_MSG_CAP];
    snprintf(what, sizeof what, "%s operand", op_name);
    for(int index = 0; index < num_operands; ++index)
    {
        if(rocke_i_untyped_value_message(operand_types[index], what, index, "an IR type", buf, cap))
        {
            return buf;
        }
    }
    for(int index = 1; index < num_operands; ++index)
    {
        if(rocke_type_eq(operand_types[0], operand_types[index]))
        {
            continue;
        }
        char param[ROCKE_ERR_MSG_CAP];
        char expected[ROCKE_ERR_MSG_CAP];
        snprintf(param, sizeof param, "%s operand type", k_operand_ordinals[index]);
        snprintf(
            expected, sizeof expected, "the first operand's type '%s'", operand_types[0]->name);
        return rocke_i_type_name_message(
            op_name, param, operand_types[index]->name, expected, buf, cap);
    }
    return NULL;
}

void rocke_i_refuse_operand_types(rocke_ir_builder_t* b,
                                  const char* op_name,
                                  const rocke_value_t* const* operands,
                                  int num_operands)
{
    const rocke_type_t* operand_types[k_num_operand_ordinals] = {};
    collect_operand_types(operands, num_operands, operand_types);
    char error[ROCKE_ERR_MSG_CAP];
    if(rocke_i_operand_types_error(op_name, operand_types, num_operands, error, sizeof error))
    {
        rocke_i_set_err(b, ROCKE_ERR_TYPE, "%s", error);
    }
}

const char* rocke_i_vector_operand_error(const char* op_name,
                                         const rocke_type_t* operand_type,
                                         char* buf,
                                         size_t cap)
{
    if(rocke_i_is_vector(operand_type, NULL, -1))
    {
        return NULL;
    }
    return rocke_i_type_name_message(op_name,
                                     "first operand type",
                                     operand_type && operand_type->name ? operand_type->name
                                                                        : "None",
                                     "a vector type",
                                     buf,
                                     cap);
}

bool rocke_i_is_compare_op(rocke_opcode_t opcode)
{
    return opcode == ROCKE_OP_ARITH_CMP || opcode == ROCKE_OP_ARITH_FCMP
           || opcode == ROCKE_OP_VECTOR_CMP;
}

const char* rocke_i_operand_arity_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    const int expected
        = rocke_i_is_compare_op(op->opcode) ? 2 : rocke_i_same_type_operand_count(op->opcode);
    if(expected == 0)
    {
        return NULL;
    }
    if(op->num_operands == expected && op->num_results == 1)
    {
        return NULL;
    }
    snprintf(buf,
             cap,
             "%s failed - operands / results=%d / %d, expected %d / 1",
             rocke_opcode_name(op->opcode),
             op->num_operands,
             op->num_results,
             expected);
    return buf;
}

bool rocke_i_is_same_type_binary_op(rocke_opcode_t opcode)
{
    switch(opcode)
    {
    case ROCKE_OP_ARITH_ADD:
    case ROCKE_OP_ARITH_SUB:
    case ROCKE_OP_ARITH_MUL:
    case ROCKE_OP_ARITH_DIV:
    case ROCKE_OP_ARITH_MOD:
    case ROCKE_OP_ARITH_FADD:
    case ROCKE_OP_ARITH_FSUB:
    case ROCKE_OP_ARITH_FMUL:
    case ROCKE_OP_ARITH_FDIV:
    case ROCKE_OP_ARITH_FMAX:
    case ROCKE_OP_ARITH_FMIN:
    case ROCKE_OP_ARITH_AND:
    case ROCKE_OP_ARITH_OR:
    case ROCKE_OP_ARITH_SMAX:
    case ROCKE_OP_ARITH_SMIN:
    case ROCKE_OP_ARITH_UMAX:
    case ROCKE_OP_ARITH_UMIN:
    case ROCKE_OP_ARITH_XOR:
    case ROCKE_OP_ARITH_SHL:
    case ROCKE_OP_ARITH_LSHR:
    case ROCKE_OP_VECTOR_ADD:
    case ROCKE_OP_VECTOR_SUB:
    case ROCKE_OP_VECTOR_MUL:
    case ROCKE_OP_VECTOR_AND:
    case ROCKE_OP_VECTOR_OR:
    case ROCKE_OP_VECTOR_SHL:
    case ROCKE_OP_VECTOR_LSHR:
    case ROCKE_OP_VECTOR_SMAX:
    case ROCKE_OP_VECTOR_SMIN:
    case ROCKE_OP_VECTOR_MAX:
        return true;
    default:
        return false;
    }
}

int rocke_i_same_type_operand_count(rocke_opcode_t opcode)
{
    if(rocke_i_is_same_type_binary_op(opcode))
    {
        return 2;
    }
    return opcode == ROCKE_OP_VECTOR_FMA ? 3 : 0;
}

const char* rocke_i_operand_types_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    const int operand_count = rocke_i_same_type_operand_count(op->opcode);
    if(operand_count == 0 || op->num_operands != operand_count)
    {
        return NULL;
    }
    const rocke_type_t* operand_types[k_num_operand_ordinals] = {};
    collect_operand_types(op->operands, operand_count, operand_types);
    return rocke_i_operand_types_error(
        rocke_opcode_name(op->opcode), operand_types, operand_count, buf, cap);
}

rocke_status_t rocke_i_cmp_error(const rocke_attr_map_t* attrs,
                                 const rocke_type_t* lhs_type,
                                 const rocke_type_t* rhs_type,
                                 char* buf,
                                 size_t cap)
{
    if(rocke_i_cmp_pred_error(attrs, lhs_type, buf, cap))
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_type_t* const operand_types[2] = {lhs_type, rhs_type};
    if(rocke_i_operand_types_error("arith.cmp", operand_types, 2, buf, cap))
    {
        return ROCKE_ERR_TYPE;
    }
    const char* type_name = lhs_type ? lhs_type->name : "?";
    if(rocke_i_is_integer_type_name(type_name))
    {
        return ROCKE_OK;
    }
    rocke_i_type_name_message("arith.cmp",
                              "operand type",
                              type_name,
                              "an integer or i1 type (compare floats with fcmp)",
                              buf,
                              cap);
    return ROCKE_ERR_TYPE;
}

rocke_status_t rocke_i_vector_cmp_error(const rocke_attr_map_t* attrs,
                                        const rocke_type_t* lhs_type,
                                        const rocke_type_t* rhs_type,
                                        char* buf,
                                        size_t cap)
{
    if(string_attr_error(attrs,
                         "vector.cmp",
                         "pred",
                         k_vector_cmp_predicates,
                         "vector.cmp: pred must be a string",
                         false,
                         buf,
                         cap))
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_type_t* const operand_types[2] = {lhs_type, rhs_type};
    if(rocke_i_operand_types_error("vector.cmp", operand_types, 2, buf, cap))
    {
        return ROCKE_ERR_TYPE;
    }
    return rocke_i_integer_element_error("vector.cmp", lhs_type, buf, cap) ? ROCKE_ERR_TYPE
                                                                           : ROCKE_OK;
}

rocke_status_t rocke_i_fcmp_error(const rocke_attr_map_t* attrs,
                                  const rocke_type_t* lhs_type,
                                  const rocke_type_t* rhs_type,
                                  char* buf,
                                  size_t cap)
{
    if(string_attr_error(attrs,
                         "arith.fcmp",
                         "pred",
                         k_fcmp_predicates,
                         "arith.fcmp: pred must be a string",
                         true,
                         buf,
                         cap))
    {
        return ROCKE_ERR_VALUE;
    }
    const rocke_type_t* const operand_types[2] = {lhs_type, rhs_type};
    if(rocke_i_operand_types_error("arith.fcmp", operand_types, 2, buf, cap))
    {
        return ROCKE_ERR_TYPE;
    }
    const char* type_name = lhs_type ? lhs_type->name : "?";
    for(const char* const* name = k_fcmp_operand_types; *name; ++name)
    {
        if(strcmp(type_name, *name) == 0)
        {
            return ROCKE_OK;
        }
    }
    /* ir._fcmp_error's prose: the types joined as "a, b, c or d". */
    char expected[128];
    size_t used = 0;
    for(const char* const* name = k_fcmp_operand_types; *name; ++name)
    {
        const char* separator = name == k_fcmp_operand_types ? "" : name[1] ? ", " : " or ";
        used += (size_t)snprintf(expected + used, sizeof expected - used, "%s%s", separator, *name);
    }
    snprintf(expected + used, sizeof expected - used, " (compare integers with cmp)");
    rocke_i_type_name_message("arith.fcmp", "operand type", type_name, expected, buf, cap);
    return ROCKE_ERR_TYPE;
}

bool rocke_i_is_integer_element_op(rocke_opcode_t opcode)
{
    switch(opcode)
    {
    case ROCKE_OP_ARITH_AND:
    case ROCKE_OP_ARITH_OR:
    case ROCKE_OP_ARITH_XOR:
    case ROCKE_OP_ARITH_NOT:
    case ROCKE_OP_ARITH_SHL:
    case ROCKE_OP_ARITH_LSHR:
    case ROCKE_OP_VECTOR_AND:
    case ROCKE_OP_VECTOR_OR:
    case ROCKE_OP_VECTOR_SHL:
    case ROCKE_OP_VECTOR_LSHR:
        return true;
    default:
        return false;
    }
}

const char* rocke_i_integer_element_error(const char* op_name,
                                          const rocke_type_t* operand_type,
                                          char* buf,
                                          size_t cap)
{
    const rocke_type_t* element = rocke_i_elem_of(operand_type);
    const char* element_name = element && element->name ? element->name : "?";
    if(rocke_i_is_integer_type_name(element_name))
        return NULL;
    return rocke_i_type_name_message(
        op_name, "element type", element_name, "an integer or i1 type", buf, cap);
}

const char* rocke_i_integer_element_op_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(!rocke_i_is_integer_element_op(op->opcode) || op->num_operands == 0)
    {
        return NULL;
    }
    return rocke_i_integer_element_error(
        rocke_opcode_name(op->opcode), op->operands[0]->type, buf, cap);
}

rocke_status_t rocke_i_operand_rules_error(const rocke_op_t* op, char* buf, size_t cap)
{
    if(rocke_i_operand_arity_op_error(op, buf, cap))
    {
        return ROCKE_ERR_VALUE;
    }
    if(rocke_i_integer_element_op_error(op, buf, cap)
       || rocke_i_operand_types_op_error(op, buf, cap))
    {
        return ROCKE_ERR_TYPE;
    }
    return ROCKE_OK;
}

void rocke_i_refuse_non_integer(const char* op_name, const rocke_type_t* operand_type)
{
    char err[ROCKE_ERR_MSG_CAP];
    if(rocke_i_integer_element_error(op_name, operand_type, err, sizeof err))
        throw ckc::TypeError(err);
}

bool rocke_i_is_buffer_descriptor(const rocke_value_t* value)
{
    return value && value->op && value->op->opcode == ROCKE_OP_TILE_BUFFER_RSRC;
}

const char* rocke_i_loop_carried_descriptor_message(int index, char* buf, size_t cap)
{
    snprintf(buf,
             cap,
             "scf.for iter_arg %d is a buffer descriptor, which a loop cannot carry; build the "
             "descriptor before the loop and advance the offset, or rebuild it inside the loop "
             "body",
             index);
    return buf;
}

const char* rocke_i_reused_loop_name_message(const char* name, char* buf, size_t cap)
{
    snprintf(buf,
             cap,
             "scf.for: the name '%s' is already taken by an induction variable or carried value "
             "of this loop or of a loop it is nested in; give it a name of its own",
             name);
    return buf;
}

const char* rocke_i_untyped_loop_value_message(const char* name, char* buf, size_t cap)
{
    snprintf(buf,
             cap,
             "scf.for: the loop value '%s' has no type name; its iv_type attr or iter_args entry "
             "must name its type",
             name);
    return buf;
}

int rocke_i_scf_for_value_names(const rocke_op_t* loop, const char** out)
{
    int count = 0;
    const char* iv = rocke_attr_get_str(&loop->attrs, "iv");
    if(iv)
    {
        if(out)
            out[count] = iv;
        ++count;
    }
    const rocke_attr_value_t* meta = rocke_attr_get(&loop->attrs, "iter_args");
    if(!rocke_i_attr_is_list(meta))
        return count;
    for(int i = 0; i < meta->u.list.count; ++i)
    {
        const char* carried
            = meta->u.list.items[i] ? rocke_attr_get_str(meta->u.list.items[i], "name") : NULL;
        if(!carried)
            continue;
        if(out)
            out[count] = carried;
        ++count;
    }
    return count;
}

const char* rocke_i_first_reused_loop_name(const char* const* taken,
                                           size_t n_taken,
                                           const char* const* names,
                                           size_t n_names)
{
    for(size_t i = 0; i < n_names; ++i)
    {
        for(size_t t = 0; t < n_taken; ++t)
        {
            if(strcmp(taken[t], names[i]) == 0)
            {
                return names[i];
            }
        }
        for(size_t earlier = 0; earlier < i; ++earlier)
        {
            if(strcmp(names[earlier], names[i]) == 0)
            {
                return names[i];
            }
        }
    }
    return NULL;
}

const char* rocke_i_scf_for_carried_descriptor_error(const rocke_op_t* op, char* buf, size_t cap)
{
    int i;
    for(i = 3; i < op->num_operands; ++i)
    {
        if(rocke_i_is_buffer_descriptor(op->operands[i]))
            return rocke_i_loop_carried_descriptor_message(i - 3, buf, cap);
    }
    {
        const rocke_region_t* body = op->regions[0];
        int k;
        for(k = 0; k < body->num_ops; ++k)
        {
            const rocke_op_t* body_op = body->ops[k];
            if(body_op->opcode != ROCKE_OP_SCF_YIELD)
                continue;
            for(i = 0; i < body_op->num_operands; ++i)
            {
                if(rocke_i_is_buffer_descriptor(body_op->operands[i]))
                    return rocke_i_loop_carried_descriptor_message(i, buf, cap);
            }
        }
    }
    return NULL;
}

bool rocke_attr_get_bool(const rocke_attr_map_t* m, const char* key, bool dflt)
{
    const rocke_attr_value_t* v = rocke_attr_get(m, key);
    if(!v)
        return dflt;
    switch(v->kind)
    {
    case ROCKE_ATTR_BOOL:
        return v->u.b;
    case ROCKE_ATTR_INT:
        return v->u.i != 0;
    case ROCKE_ATTR_FLOAT:
        return v->u.f != 0.0;
    default:
        return dflt;
    }
}

bool rocke_scheduler_strategy_is_valid(const char* strategy)
{
    if(strategy == NULL)
        return true;
    /* One of the ", "-separated names of ROCKE_SCHEDULER_STRATEGY_CHOICES. */
    const size_t n = strlen(strategy);
    const char* name = ROCKE_SCHEDULER_STRATEGY_CHOICES;
    for(;;)
    {
        const char* sep = strstr(name, ", ");
        const size_t len = sep != NULL ? (size_t)(sep - name) : strlen(name);
        if(n > 0 && len == n && strncmp(name, strategy, n) == 0)
            return true;
        if(sep == NULL)
            return false;
        name = sep + 2;
    }
}

size_t rocke_py_str_repr(const char* s, char* out, size_t cap)
{
    if(s == NULL)
    {
        /* Python repr(None). */
        if(out != NULL && cap > 0)
            snprintf(out, cap, "None");
        return 4;
    }
    const char quote = (strchr(s, '\'') != NULL && strchr(s, '"') == NULL) ? '"' : '\'';
    size_t pos = 0;
    auto put = [&](char ch) {
        if(out != NULL && pos + 1 < cap)
            out[pos] = ch;
        ++pos;
    };
    put(quote);
    for(const unsigned char* p = (const unsigned char*)s; *p != '\0'; ++p)
    {
        const unsigned char ch = *p;
        if(ch == (unsigned char)quote || ch == '\\')
        {
            put('\\');
            put((char)ch);
        }
        else if(ch == '\t' || ch == '\n' || ch == '\r')
        {
            put('\\');
            put(ch == '\t' ? 't' : ch == '\n' ? 'n' : 'r');
        }
        else if(ch < 0x20 || ch == 0x7f)
        {
            static const char hex[] = "0123456789abcdef";
            put('\\');
            put('x');
            put(hex[ch >> 4]);
            put(hex[ch & 0xf]);
        }
        else
        {
            put((char)ch);
        }
    }
    put(quote);
    if(out != NULL && cap > 0)
        out[pos < cap ? pos : cap - 1] = '\0';
    return pos;
}

bool rocke_scheduler_strategy_reason(const char* strategy, char* reason, size_t reason_cap)
{
    if(rocke_scheduler_strategy_is_valid(strategy))
        return false;
    if(reason != NULL && reason_cap > 0)
    {
        /* Written in place, so the text truncates as one snprintf would. */
        size_t pos = (size_t)snprintf(reason, reason_cap, "unsupported scheduler_strategy ");
        if(pos < reason_cap)
            pos += rocke_py_str_repr(strategy, reason + pos, reason_cap - pos);
        if(pos < reason_cap)
            snprintf(reason + pos,
                     reason_cap - pos,
                     "; expected one of: " ROCKE_SCHEDULER_STRATEGY_CHOICES ", or None");
    }
    return true;
}

/* ============================ OPCODE TABLE ============================== */

/* Canonical dotted name per opcode, indexed by the enum value. Order MUST match
 * the rocke_opcode enum in rocke/ir.h. ROCKE_OP_INVALID maps to "". */
static const char* const rocke_opcode_names[ROCKE_OP__COUNT] = {
    /* ROCKE_OP_INVALID */ "",

    /* arith.* */
    "arith.constant",
    "arith.constant_vec",
    "arith.add",
    "arith.sub",
    "arith.mul",
    "arith.div",
    "arith.mod",
    "arith.fadd",
    "arith.fsub",
    "arith.fmul",
    "arith.fdiv",
    "arith.fneg",
    "arith.fabs",
    "arith.fma",
    "arith.fmax3",
    "arith.fmin3",
    "arith.cmp",
    "arith.fcmp",
    "arith.fmax",
    "arith.fmin",
    "arith.and",
    "arith.or",
    "arith.not",
    "arith.smax",
    "arith.smin",
    "arith.xor",
    "arith.shl",
    "arith.lshr",
    "arith.umul_hi_i32",
    "arith.zext",
    "arith.sext",
    "arith.trunc",
    "arith.select",
    "arith.bitcast",
    "arith.trunc_f32_to_f16",
    "arith.trunc_f32_to_bf16",
    "arith.rint_f32",
    "arith.cast_to_f32",
    "arith.cast_f32_to",
    "arith.sitofp_f32",
    "arith.cvt_fp8_to_f32",
    "arith.cvt_bf8_to_f32",
    "arith.cvt_pk_f32_fp8x4",
    "arith.cvt_pk_f32_bf8x4",
    "arith.cvt_pk_fp8_f32x4",
    "arith.cvt_pk_bf8_f32x4",
    "arith.cvt_pk_i8_f32x4",
    "arith.cvt_f32_to_fp8",
    "arith.cvt_f32_to_bf8",
    "arith.cvt_f32_to_i8_sat",
    "arith.cvt_scalef32_pk_f32_fp8",
    "arith.cvt_scalef32_pk_f32_bf8",
    "arith.cvt_scalef32_pk_fp8_f32",
    "arith.cvt_scalef32_pk_bf8_f32",

    /* math.* */
    "math.exp2",
    "math.exp2_fast",
    "math.log2",
    "math.rcp",
    "math.rcp_fast",
    "math.sqrt",
    "math.rsqrt",
    "math.tanh",

    /* gpu.* */
    "gpu.thread_id",
    "gpu.block_id",
    "gpu.cluster_id",
    "gpu.cluster_workgroup_id",
    "gpu.cluster_workgroup_max_id",
    "gpu.cluster_workgroup_flat_id",
    "gpu.cluster_workgroup_max_flat_id",

    /* memref.* */
    "memref.global_load",
    "memref.global_load_typed",
    "memref.global_load_vN",
    "memref.global_store",
    "memref.global_store_typed",
    "memref.global_store_vN",
    "memref.global_atomic_add",
    "memref.global_atomic_add_f32",
    "memref.global_atomic_add_pk_bf16",
    "memref.global_atomic_add_pk_f16",
    "memref.cooperative_global_store",

    /* vector.* */
    "vector.add",
    "vector.sub",
    "vector.mul",
    "vector.and",
    "vector.or",
    "vector.shl",
    "vector.lshr",
    "vector.smax",
    "vector.smin",
    "vector.max",
    "vector.fma",
    "vector.sum",
    "vector.reduce_max",
    "vector.splat",
    "vector.select",
    "vector.cmp",
    "vector.trunc",
    "vector.sext",
    "vector.trunc_f32_to_f16",
    "vector.trunc_f32_to",
    "vector.bitcast",
    "vector.extract",
    "vector.insert",
    "vector.pack",
    "vector.concat",

    /* tile.* memory / lds */
    "tile.smem_alloc",
    "tile.smem_store",
    "tile.smem_store_vN",
    "tile.smem_store_vN_f32",
    "tile.smem_store_distributed",
    "tile.smem_load_v4",
    "tile.smem_load_vN",
    "tile.smem_load_vN_f32",
    "tile.smem_addr_of",
    "tile.smem_ptr_add",
    "tile.lds_atomic_add",
    "tile.global_ptr_add",
    "tile.global_load_lds",
    "tile.async_buffer_load_lds",
    "tile.async_buffer_load_lds_addr",
    "tile.buffer_load_lds_async",
    "tile.global_load_async_to_lds",
    "tile.global_store_async_from_lds",
    "tile.global_load_tr16_b128",
    "tile.tensor_load_to_lds",
    "tile.tensor_store_from_lds",
    "tile.buffer_rsrc",
    "tile.buffer_load_f16",
    "tile.buffer_load_vN_f16",
    "tile.buffer_load_vN",
    "tile.buffer_store_f16",
    "tile.buffer_store_vN_f16",
    "tile.buffer_load_bf16",
    "tile.buffer_load_vN_bf16",
    "tile.buffer_store_bf16",
    "tile.buffer_store_vN_bf16",
    "tile.buffer_store_f32",
    "tile.buffer_store_vN_f32",

    /* tile.* mma */
    "tile.mma",
    "tile.register_p_from_qk_c",

    /* tile.* inline asm */
    "tile.inline_asm",

    /* tile.* cross-lane / dpp / permute */
    "tile.readfirstlane",
    "tile.pin_sgpr",
    "tile.lane_id",
    "tile.wave_all",
    "tile.wave_any",
    "tile.wave_ballot",
    "tile.ds_bpermute",
    "tile.ds_bpermute_b64",
    "tile.ds_swizzle_xor",
    "tile.ds_swizzle",
    "tile.mov_dpp8",
    "tile.quad_perm",
    "tile.dpp_xor",
    "tile.wave_reduce",
    "tile.readlane",
    "tile.writelane",
    "tile.permlane16",
    "tile.permlane64",
    "tile.alignbyte",
    "tile.s_wqm",
    "tile.av_load_b128",
    "tile.av_store_b128",
    "tile.s_alloc_vgpr",
    "tile.mov_dpp",
    "tile.permlane32_swap",
    "tile.perm_b32",
    "tile.permlanex16",
    "tile.byte_perm",
    "tile.ds_read_tr16_b64",
    "tile.ds_read_tr16_b128",
    "tile.ds_read_tr_b8",

    /* tile.* barriers / scheduling */
    "tile.sync",
    "tile.sync_half_block",
    "tile.sync_lds_only",
    "tile.s_barrier_bare",
    "tile.s_waitcnt",
    "tile.s_wait_asynccnt",
    "tile.s_wait_tensorcnt",
    "tile.s_barrier_signal",
    "tile.s_barrier_wait",
    "tile.s_barrier_init",
    "tile.s_barrier_signal_var",
    "tile.s_barrier_join",
    "tile.s_wakeup_barrier",
    "tile.s_barrier_leave",
    "tile.asyncmark",
    "tile.wait_asyncmark",
    "tile.s_wait_event",
    "tile.s_prefetch_inst",
    "tile.s_setreg",
    "tile.s_prefetch_data",
    "tile.s_buffer_prefetch_data",
    "tile.global_prefetch",
    "tile.flat_prefetch",
    "tile.cluster_barrier",
    "tile.cluster_load",
    "tile.cluster_load_async_to_lds",
    "tile.global_ptr_to_i64",
    "tile.s_setprio",
    "tile.iglp_opt",
    "tile.sched_barrier",
    "tile.sched_group_barrier",

    /* tile.* exec-mask (wavelet pipeline, MFMA path) */
    "tile.exec_and_saveexec",
    "tile.exec_xor",
    "tile.exec_or_saveexec",
    "tile.exec_or",

    /* scf.* / cf.* */
    "scf.for",
    "scf.if",
    "scf.if_else",
    "scf.yield",
    "cf.return",

    /* memref.* cross-workgroup synchronisation */
    "memref.fence",
    "memref.global_flag_store",
    "memref.global_flag_wait_eq",

    "vector.undef",
    "tile.buffer_load_f16_d16",

    /* arith.* f32 <-> f64 conversions */
    "arith.cvt_f32_to_f64",
    "arith.cvt_f64_to_f32",

    /* arith.* unsigned (u8) ops */
    "arith.umax",
    "arith.umin",
    "arith.uitofp_f32",
    "arith.cvt_f32_to_u8_sat",

    /* arith.* range marker */
    "arith.assume_range",

    /* arith.fdot2 */
    "arith.fdot2",

    /* tile.buffer_load (dtype-generic scalar buffer load) */
    "tile.buffer_load",

    /* tile.* dtype-generic buffer store */
    "tile.buffer_store_vN",

    /* tile.* global pointer offset without inbounds */
    "tile.global_ptr_offset",

    /* tile.* kernel abort */
    "tile.trap",

    /* tile.* gpu_checked_value failure path */
    "tile.gpu_check_failed",

    /* tile.global_addr_of */
    "tile.global_addr_of",

    /* tile.* buffer f32 atomic add with a cache policy */
    "tile.buffer_atomic_fadd_f32",

    /* math.* value * 2^exponent */
    "math.ldexp",

    /* 64-bit flag wait and comm.* ops */
    "memref.global_flag_wait_u64",
    "comm.put",
    "comm.peer_ptr",
    "comm.local_ptr",
    "comm.quiet",
    "comm.wait_signal"};

const char* rocke_opcode_name(rocke_opcode_t op)
{
    if(op < 0 || op >= ROCKE_OP__COUNT)
        return "";
    return rocke_opcode_names[op];
}

rocke_opcode_t rocke_opcode_from_name(const char* name)
{
    int i;
    if(!name)
        return ROCKE_OP_INVALID;
    for(i = 1; i < ROCKE_OP__COUNT; ++i)
    {
        if(rocke_opcode_names[i] && strcmp(rocke_opcode_names[i], name) == 0)
            return (rocke_opcode_t)i;
    }
    return ROCKE_OP_INVALID;
}

/* Per-opcode purity, derived from Python PURE_OP_NAMES / is_pure_op_name. An
 * opcode is pure iff its dotted name appears in that set. Indexed by enum. */
static const bool rocke_opcode_pure[ROCKE_OP__COUNT] = {
    /* ROCKE_OP_INVALID */ false,

    /* arith.* */
    /* arith.constant            */ true,
    /* arith.constant_vec        */ true,
    /* arith.add                 */ true,
    /* arith.sub                 */ true,
    /* arith.mul                 */ true,
    /* arith.div                 */ true,
    /* arith.mod                 */ true,
    /* arith.fadd                */ true,
    /* arith.fsub                */ true,
    /* arith.fmul                */ true,
    /* arith.fdiv                */ true,
    /* arith.fneg                */ true,
    /* arith.fabs                */ false,
    /* arith.fma                 */ false,
    /* arith.fmax3               */ false,
    /* arith.fmin3               */ false,
    /* arith.cmp                 */ true,
    /* arith.fcmp                */ true,
    /* arith.fmax                */ true,
    /* arith.fmin                */ true,
    /* arith.and                 */ true,
    /* arith.or                  */ true,
    /* arith.not                 */ true,
    /* arith.smax                */ true,
    /* arith.smin                */ true,
    /* arith.xor                 */ true,
    /* arith.shl                 */ true,
    /* arith.lshr                */ true,
    /* arith.umul_hi_i32         */ true,
    /* arith.zext                */ true,
    /* arith.sext                */ true,
    /* arith.trunc               */ true,
    /* arith.select              */ true,
    /* arith.bitcast             */ true,
    /* arith.trunc_f32_to_f16    */ true,
    /* arith.trunc_f32_to_bf16   */ true,
    /* arith.rint_f32            */ true,
    /* arith.cast_to_f32         */ true,
    /* arith.cast_f32_to         */ true,
    /* arith.sitofp_f32          */ true,
    /* arith.cvt_fp8_to_f32      */ true,
    /* arith.cvt_bf8_to_f32      */ true,
    /* arith.cvt_pk_f32_fp8x4    */ true,
    /* arith.cvt_pk_f32_bf8x4    */ true,
    /* arith.cvt_pk_fp8_f32x4    */ true,
    /* arith.cvt_pk_bf8_f32x4    */ true,
    /* arith.cvt_pk_i8_f32x4     */ false,
    /* arith.cvt_f32_to_fp8      */ true,
    /* arith.cvt_f32_to_bf8      */ true,
    /* arith.cvt_f32_to_i8_sat   */ true,
    /* arith.cvt_scalef32_pk_f32_fp8 */ true,
    /* arith.cvt_scalef32_pk_f32_bf8 */ true,
    /* arith.cvt_scalef32_pk_fp8_f32 */ true,
    /* arith.cvt_scalef32_pk_bf8_f32 */ true,

    /* math.* */
    /* math.exp2     */ true,
    /* math.exp2_fast*/ true,
    /* math.log2     */ true,
    /* math.rcp      */ true,
    /* math.rcp_fast */ true,
    /* math.sqrt     */ true,
    /* math.rsqrt    */ true,
    /* math.tanh     */ true,

    /* gpu.* */
    /* gpu.thread_id */ true,
    /* gpu.block_id  */ true,
    /* gpu.cluster_id                    */ true,
    /* gpu.cluster_workgroup_id          */ true,
    /* gpu.cluster_workgroup_max_id      */ true,
    /* gpu.cluster_workgroup_flat_id     */ true,
    /* gpu.cluster_workgroup_max_flat_id */ true,

    /* memref.* (all effectful) */
    /* global_load                  */ false,
    /* global_load_typed            */ false,
    /* global_load_vN               */ false,
    /* global_store                 */ false,
    /* global_store_typed           */ false,
    /* global_store_vN              */ false,
    /* global_atomic_add            */ false,
    /* global_atomic_add_f32        */ false,
    /* global_atomic_add_pk_bf16    */ false,
    /* global_atomic_add_pk_f16     */ false,
    /* cooperative_global_store     */ false,

    /* vector.* */
    /* vector.add        */ true,
    /* vector.sub        */ false,
    /* vector.mul        */ true,
    /* vector.and        */ true,
    /* vector.or         */ true,
    /* vector.shl        */ true,
    /* vector.lshr       */ true,
    /* vector.smax       */ true,
    /* vector.smin       */ true,
    /* vector.max        */ true,
    /* vector.fma        */ false,
    /* vector.sum        */ true,
    /* vector.reduce_max */ true,
    /* vector.splat      */ true,
    /* vector.select     */ true,
    /* vector.cmp        */ true,
    /* vector.trunc      */ true,
    /* vector.sext       */ true,
    /* vector.trunc_f32_to_f16 */ true,
    /* vector.trunc_f32_to     */ true,
    /* vector.bitcast    */ true,
    /* vector.extract    */ true,
    /* vector.insert     */ true,
    /* vector.pack       */ true,
    /* vector.concat     */ true,

    /* tile.* memory / lds (effectful) */
    /* smem_alloc                 */ false,
    /* smem_store                 */ false,
    /* smem_store_vN              */ false,
    /* smem_store_vN_f32          */ false,
    /* smem_store_distributed     */ false,
    /* smem_load_v4               */ false,
    /* smem_load_vN               */ false,
    /* smem_load_vN_f32           */ false,
    /* smem_addr_of               */ true,
    /* smem_ptr_add               */ true,
    /* lds_atomic_add             */ false,
    /* global_ptr_add             */ false,
    /* global_load_lds            */ false,
    /* async_buffer_load_lds      */ false,
    /* async_buffer_load_lds_addr */ false,
    /* buffer_load_lds_async      */ false,
    /* global_load_async_to_lds   */ false,
    /* global_store_async_from_lds*/ false,
    /* global_load_tr16_b128      */ false,
    /* tensor_load_to_lds         */ false,
    /* tensor_store_from_lds      */ false,
    /* buffer_rsrc                */ false,
    /* buffer_load_f16            */ false,
    /* buffer_load_vN_f16         */ false,
    /* buffer_load_vN             */ false,
    /* buffer_load_bf16           */ false,
    /* buffer_load_vN_bf16        */ false,
    /* buffer_store_f16           */ false,
    /* buffer_store_vN_f16        */ false,
    /* buffer_store_bf16          */ false,
    /* buffer_store_vN_bf16       */ false,
    /* buffer_store_f32           */ false,
    /* buffer_store_vN_f32        */ false,

    /* tile.* mma */
    /* tile.mma                 */ false,
    /* tile.register_p_from_qk_c */ false,

    /* tile.* inline asm */
    /* tile.inline_asm */ false,

    /* tile.* cross-lane / dpp / permute */
    /* readfirstlane     */ true,
    /* pin_sgpr          */ true,
    /* lane_id           */ true,
    /* wave_all          */ true,
    /* wave_any          */ true,
    /* wave_ballot       */ true,
    /* ds_bpermute       */ true,
    /* ds_bpermute_b64   */ false,
    /* ds_swizzle_xor    */ true,
    /* ds_swizzle        */ true,
    /* mov_dpp8          */ true,
    /* quad_perm         */ true,
    /* dpp_xor           */ true,
    /* wave_reduce       */ true,
    /* readlane          */ true,
    /* writelane         */ true,
    /* permlane16        */ true,
    /* permlane64        */ true,
    /* alignbyte         */ true,
    /* s_wqm             */ true,
    /* av_load_b128      */ true,
    /* av_store_b128     */ false,
    /* s_alloc_vgpr      */ false,
    /* mov_dpp           */ false,
    /* permlane32_swap   */ true,
    /* perm_b32          */ true,
    /* permlanex16       */ true,
    /* byte_perm         */ true,
    /* ds_read_tr16_b64  */ true,
    /* ds_read_tr16_b128 */ false,
    /* ds_read_tr_b8     */ true,

    /* tile.* barriers / scheduling (effectful) */
    /* sync                 */ false,
    /* sync_half_block      */ true,
    /* sync_lds_only        */ false,
    /* s_barrier_bare       */ false,
    /* s_waitcnt            */ false,
    /* s_wait_asynccnt      */ false,
    /* s_wait_tensorcnt     */ false,
    /* s_barrier_signal     */ false,
    /* s_barrier_wait       */ false,
    /* s_barrier_init       */ false,
    /* s_barrier_signal_var */ false,
    /* s_barrier_join       */ false,
    /* s_wakeup_barrier     */ false,
    /* s_barrier_leave      */ false,
    /* asyncmark            */ false,
    /* wait_asyncmark       */ false,
    /* s_wait_event         */ false,
    /* s_prefetch_inst      */ false,
    /* s_setreg             */ false,
    /* s_prefetch_data      */ false,
    /* s_buffer_prefetch_data */ false,
    /* global_prefetch      */ false,
    /* flat_prefetch        */ false,
    /* cluster_barrier      */ false,
    /* cluster_load         */ false,
    /* cluster_load_async_to_lds */ false,
    /* global_ptr_to_i64    */ true,
    /* s_setprio            */ false,
    /* iglp_opt             */ false,
    /* sched_barrier        */ false,
    /* sched_group_barrier  */ false,

    /* tile.* exec-mask (effectful: modify SGPR exec register) */
    /* exec_and_saveexec  */ false,
    /* exec_xor           */ false,
    /* exec_or_saveexec   */ false,
    /* exec_or            */ false,

    /* scf.* / cf.* (control flow, effectful) */
    /* scf.for      */ false,
    /* scf.if       */ false,
    /* scf.if_else  */ false,
    /* scf.yield    */ false,
    /* cf.return    */ false,

    /* memref.* cross-workgroup synchronisation (effectful) */
    /* memref.fence               */ false,
    /* memref.global_flag_store   */ false,
    /* memref.global_flag_wait_eq */ false,

    /* vector.undef               */ false,
    /* tile.buffer_load_f16_d16   */ false,

    /* arith.* f32 <-> f64 conversions */
    /* arith.cvt_f32_to_f64       */ true,
    /* arith.cvt_f64_to_f32       */ true,

    /* arith.* unsigned (u8) ops */
    /* arith.umax                 */ true,
    /* arith.umin                 */ true,
    /* arith.uitofp_f32           */ true,
    /* arith.cvt_f32_to_u8_sat    */ true,

    /* arith.* range marker */
    /* arith.assume_range         */ true,

    /* arith.fdot2 */
    /* arith.fdot2                */ false,
    /* tile.buffer_load           */ false,
    /* tile.* dtype-generic buffer store (effectful) */
    /* buffer_store_vN            */ false,

    /* tile.* global pointer offset without inbounds (address arithmetic) */
    /* global_ptr_offset          */ true,

    /* tile.* kernel abort (effectful) */
    /* trap                       */ false,

    /* tile.* gpu_checked_value failure path (effectful) */
    /* gpu_check_failed           */ false,

    /* tile.global_addr_of        */ true,

    /* tile.* buffer f32 atomic add (effectful) */
    /* buffer_atomic_fadd_f32     */ false,

    /* math.* value * 2^exponent */
    /* math.ldexp                 */ true,

    /* 64-bit flag wait and comm.* ops (effectful) */
    /* global_flag_wait_u64       */ false,
    /* comm.put                   */ false,
    /* comm.peer_ptr              */ false,
    /* comm.local_ptr             */ false,
    /* comm.quiet                 */ false,
    /* comm.wait_signal           */ false};

bool rocke_opcode_is_pure(rocke_opcode_t op)
{
    if(op <= ROCKE_OP_INVALID || op >= ROCKE_OP__COUNT)
        return false;
    return rocke_opcode_pure[op];
}

/* ============================== OP GETTERS ============================== */

/* Python @property Op.result: exactly one result required, else ValueError. */
rocke_value_t* rocke_op_result(rocke_ir_builder_t* b, rocke_op_t* op)
{
    if(!rocke_i_live(b))
        return NULL;
    if(!op)
        return (rocke_value_t*)rocke_i_set_err(b, ROCKE_ERR_VALUE, "op.result: NULL op");
    if(op->num_results != 1)
        return (rocke_value_t*)rocke_i_set_err(b,
                                               ROCKE_ERR_VALUE,
                                               "op %s has %d results, not 1",
                                               op->name ? op->name : rocke_opcode_name(op->opcode),
                                               op->num_results);
    return op->results[0];
}

/* Python @property Op.is_pure: attrs["pure"] override wins, else opcode purity.
 */
bool rocke_op_is_pure(const rocke_op_t* op)
{
    const rocke_attr_value_t* v;
    if(!op)
        return false;
    v = rocke_attr_get(&op->attrs, "pure");
    if(v)
    {
        switch(v->kind)
        {
        case ROCKE_ATTR_BOOL:
            return v->u.b;
        case ROCKE_ATTR_INT:
            return v->u.i != 0;
        case ROCKE_ATTR_FLOAT:
            return v->u.f != 0.0;
        case ROCKE_ATTR_STR:
            return v->u.s != NULL && v->u.s[0] != '\0';
        default:
            return false;
        }
    }
    return rocke_opcode_is_pure(op->opcode);
}

/* Python @property KernelDef.max_workgroup_size: attrs["workgroup_size"] (the
 * exact block size) when set, else attrs["max_workgroup_size"] (an upper bound),
 * else 256. The verifier refuses a kernel that sets both. */
int rocke_kernel_max_workgroup_size(const rocke_kernel_def_t* k)
{
    int64_t v;
    if(!k)
        return 256;
    if(rocke_attr_get_int(&k->attrs, "workgroup_size", &v))
        return (int)v;
    if(rocke_attr_get_int(&k->attrs, "max_workgroup_size", &v))
        return (int)v;
    return 256;
}
