/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/ir.h -- THE FROZEN IR CONTRACT for the C99 port of rocke.core.ir.
 *
 * This header is the single source of truth every lowerer (lower_llvm,
 * lower_hip, ir_print, passes, isa/backend, arch) binds to. It is a faithful,
 * explicit translation of the Python SSA IR:
 *
 *   Python                         C99 (this header)
 *   ----------------------------   --------------------------------------------
 *   class Type (frozen)            rocke_type_t  (tagged union, kind discriminant)
 *     VectorType/PtrType/SmemType    -> same struct, kind = VECTOR/PTR/SMEM
 *   class Value (mutable)          rocke_value_t
 *   class Op (mutable)             rocke_op_t
 *   class Region                   rocke_region_t
 *   class Param                    rocke_param_t
 *   class KernelDef                rocke_kernel_def_t
 *   class IRBuilder                rocke_ir_builder_t
 *   op.name : str                  rocke_opcode_t enum (ROCKE_OP_*) + name table
 *   op.attrs : Dict[str, Any]      rocke_attr_map_t (sorted key -> variant value)
 *   raise ValueError/TypeError     rocke_status_t return code + builder->err msg
 *   **attrs kwargs                 explicit option structs (rocke_param_opts_t...)
 *   @property result/is_pure       rocke_op_result()/rocke_op_is_pure() getters
 *
 * Lifetime: every node returned by the builder is owned by the builder's arena
 * (rocke_ir_builder_t.arena). Nothing is freed individually; rocke_ir_builder_free()
 * (or arena reset) bulk-frees the whole graph -- mirroring Python GC lifetime.
 *
 * Error model: a builder call that refuses its input throws a ckc::Error
 * (rocke/error.hpp) carrying the status and the message, and does not return.
 * The extern "C" entries that build through ckc::guard_builder /
 * ckc::guard_status (rocke/error_boundary.hpp) catch it, record the status in
 * builder->status and the message in builder->err, and return NULL / the
 * status. Once a builder's status is set it is sticky: every later builder
 * call is a no-op that returns NULL / the error status. This lets a guarded
 * build run straight-line builder code (as in Python) and check
 * rocke_ir_builder_ok() once at the end, instead of checking every call.
 */
#ifndef ROCKE_IR_H
#define ROCKE_IR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/arena.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ status */

typedef enum rocke_status
{
    ROCKE_OK = 0,
    ROCKE_ERR_VALUE, /* maps to Python ValueError                          */
    ROCKE_ERR_TYPE, /* maps to Python TypeError                           */
    ROCKE_ERR_KEY, /* maps to Python KeyError (unknown op_id / param)    */
    ROCKE_ERR_OOM, /* allocation failure                                 */
    ROCKE_ERR_NOTIMPL, /* maps to Python NotImplementedError                 */
    ROCKE_ERR_ARCH_DOMAIN /* maps to Python ArchDomainError: the committed    */
    /* arch-domain table says the target cannot lower  */
    /* an intrinsic the kernel demands                  */
} rocke_status_t;

#define ROCKE_ERR_MSG_CAP 256

/* ROCKE_ERR_SNPRINTF -- snprintf into a bounded diagnostic/error buffer where
 * truncating an over-long message is INTENTIONAL (the buffer is a fixed
 * ROCKE_ERR_MSG_CAP-sized field; we never grow it for a long reason string).
 * snprintf is overflow-safe, so the only effect of truncation is a shortened
 * human-readable message -- never memory unsafety and never emitted IR (these
 * are reject/error paths). The localized pragma blesses exactly this idiom while
 * keeping -Werror=format-truncation active everywhere else, so any NEW,
 * unintended truncation (e.g. into a codegen name buffer) is still caught. */
#if defined(__GNUC__)
#define ROCKE_ERR_SNPRINTF(buf, cap, ...)                                   \
    do                                                                      \
    {                                                                       \
        _Pragma("GCC diagnostic push")                                      \
            _Pragma("GCC diagnostic ignored \"-Wformat-truncation\"")(void) \
                snprintf((buf), (cap), __VA_ARGS__);                        \
        _Pragma("GCC diagnostic pop")                                       \
    } while(0)
#else
#define ROCKE_ERR_SNPRINTF(buf, cap, ...) (void)snprintf((buf), (cap), __VA_ARGS__)
#endif

/* --------------------------------------------------------------- type kinds */

typedef enum rocke_type_kind
{
    ROCKE_TYPE_SCALAR = 0, /* i1/i8/i16/i32/i64/bf16/f16/f32/fp8e4m3/bf8e5m2     */
    ROCKE_TYPE_VECTOR, /* vec<elem x count>                                  */
    ROCKE_TYPE_PTR, /* ptr<pointee, space>                                */
    ROCKE_TYPE_SMEM /* smem<elem, [shape...]>                             */
} rocke_type_kind_t;

/* Canonical scalar type tags. The scalar singletons (rocke_i32() etc.) carry one
 * of these so consumers can switch on the element kind without strcmp. */
typedef enum rocke_scalar_kind
{
    ROCKE_SCALAR_I1 = 0,
    ROCKE_SCALAR_I8,
    ROCKE_SCALAR_I16,
    ROCKE_SCALAR_I32,
    ROCKE_SCALAR_I64,
    ROCKE_SCALAR_BF16,
    ROCKE_SCALAR_F16,
    ROCKE_SCALAR_F32,
    ROCKE_SCALAR_FP8E4M3,
    ROCKE_SCALAR_BF8E5M2,
    ROCKE_SCALAR_FP4E2M1,
    ROCKE_SCALAR_FP6E2M3,
    ROCKE_SCALAR_FP6E3M2,
    ROCKE_SCALAR_E8M0,
    ROCKE_SCALAR_E5M3,
    ROCKE_SCALAR_TF32,
    ROCKE_SCALAR_F64,
    ROCKE_SCALAR_I4,
    ROCKE_SCALAR_U4,
    ROCKE_SCALAR_U8,
    ROCKE_SCALAR__COUNT
} rocke_scalar_kind_t;

/* A Type. `name` is the canonical textual form ("i32", "vec<f16x4>",
 * "ptr<f16,global>", "smem<f16, [64x32]>") -- byte-identical to Python so the
 * printer/lowerers reproduce existing output. Scalar types are interned
 * singletons; composite types are arena-allocated and value-compared by name. */
typedef struct rocke_type
{
    rocke_type_kind_t kind;
    const char* name; /* canonical, arena/static owned, never NULL */

    /* ROCKE_TYPE_SCALAR */
    rocke_scalar_kind_t scalar; /* valid iff kind == ROCKE_TYPE_SCALAR         */

    /* ROCKE_TYPE_VECTOR */
    const struct rocke_type* elem; /* element type (VECTOR and SMEM)            */
    int count; /* lane count (VECTOR)                       */

    /* ROCKE_TYPE_PTR */
    const struct rocke_type* pointee;
    const char* space; /* "global","constant",...                   */

    /* ROCKE_TYPE_SMEM */
    const int* shape; /* arena-owned array of dim sizes            */
    int rank; /* number of dims in shape                   */
    int smem_exclusive; /* 1 => smem-pool packer gives this alloc its own
                         * byte range (cshuffle no-alias mode). Kept OUT of
                         * `name` so default (0) stays byte-identical.       */
} rocke_type_t;

/* -------------------------------------------------------------- attr values */

typedef enum rocke_attr_kind
{
    ROCKE_ATTR_INT = 0, /* int64_t  (value, vec, align, rank, index, num, ...) */
    ROCKE_ATTR_FLOAT, /* double   (fp constant value, fill)                  */
    ROCKE_ATTR_STR, /* const char* (ity, pred, op_id, elem, elem_type,...) */
    ROCKE_ATTR_BOOL, /* bool     (pure, unroll, elide_trailing_barrier,...) */
    ROCKE_ATTR_LIST, /* nested attr list (scf.for iter_args metadata)       */
    ROCKE_ATTR_INT_LIST /* list of bare ints, e.g. agpr_alloc (0,0)            */
} rocke_attr_kind_t;

struct rocke_attr_map; /* forward: a list element is itself a small attr map */

typedef struct rocke_attr_value
{
    rocke_attr_kind_t kind;
    union
    {
        int64_t i;
        double f;
        const char* s; /* arena-owned                         */
        bool b;
        struct
        {
            struct rocke_attr_map** items; /* arena array of maps               */
            int count;
        } list;
        struct
        {
            int64_t* ints; /* arena array of bare ints (l:[ i:.., .. ])      */
            int count;
        } ilist;
    } u;
} rocke_attr_value_t;

typedef struct rocke_attr_entry
{
    const char* key; /* arena-owned                                    */
    rocke_attr_value_t value;
} rocke_attr_entry_t;

/* Op.attrs: an insertion-ordered key->variant map. Small (<=10 entries);
 * lookups are linear by key. ir_print sorts a copy for stable output. */
typedef struct rocke_attr_map
{
    rocke_attr_entry_t* entries; /* arena-owned, grows by reallocation in arena */
    int count;
    int cap;
} rocke_attr_map_t;

/* ----------------------------------------------------------------- opcodes */

/* One enumerator per distinct op name string in rocke.core.ir. Every lowerer
 * dispatches on this enum instead of Python getattr(self, "_op_"+name). The
 * canonical dotted name string is recovered with rocke_opcode_name().
 *
 * A new opcode goes at the end, just before ROCKE_OP__COUNT. Inserting one
 * anywhere else renumbers every opcode after it, which breaks the C ABI (see
 * "when to bump" in rocke/abi.h). tests/core/test_opcode_values.cpp pins the
 * value of every existing opcode. */
typedef enum rocke_opcode
{
    ROCKE_OP_INVALID = 0,

    /* arith.* */
    ROCKE_OP_ARITH_CONSTANT,
    ROCKE_OP_ARITH_CONSTANT_VEC,
    ROCKE_OP_ARITH_ADD,
    ROCKE_OP_ARITH_SUB,
    ROCKE_OP_ARITH_MUL,
    ROCKE_OP_ARITH_DIV,
    ROCKE_OP_ARITH_MOD,
    ROCKE_OP_ARITH_FADD,
    ROCKE_OP_ARITH_FSUB,
    ROCKE_OP_ARITH_FMUL,
    ROCKE_OP_ARITH_FDIV,
    ROCKE_OP_ARITH_FNEG,
    ROCKE_OP_ARITH_FABS,
    ROCKE_OP_ARITH_FMA,
    ROCKE_OP_ARITH_FMAX3,
    ROCKE_OP_ARITH_FMIN3,
    ROCKE_OP_ARITH_CMP,
    ROCKE_OP_ARITH_FCMP,
    ROCKE_OP_ARITH_FMAX,
    ROCKE_OP_ARITH_FMIN,
    ROCKE_OP_ARITH_AND,
    ROCKE_OP_ARITH_OR,
    ROCKE_OP_ARITH_NOT,
    ROCKE_OP_ARITH_SMAX,
    ROCKE_OP_ARITH_SMIN,
    ROCKE_OP_ARITH_XOR,
    ROCKE_OP_ARITH_SHL,
    ROCKE_OP_ARITH_LSHR,
    ROCKE_OP_ARITH_UMUL_HI_I32,
    ROCKE_OP_ARITH_ZEXT,
    ROCKE_OP_ARITH_SEXT,
    ROCKE_OP_ARITH_TRUNC,
    ROCKE_OP_ARITH_SELECT,
    ROCKE_OP_ARITH_BITCAST,
    ROCKE_OP_ARITH_TRUNC_F32_TO_F16,
    ROCKE_OP_ARITH_TRUNC_F32_TO_BF16,
    ROCKE_OP_ARITH_RINT_F32,
    ROCKE_OP_ARITH_CAST_TO_F32,
    ROCKE_OP_ARITH_CAST_F32_TO,
    ROCKE_OP_ARITH_SITOFP_F32,
    ROCKE_OP_ARITH_CVT_FP8_TO_F32,
    ROCKE_OP_ARITH_CVT_BF8_TO_F32,
    ROCKE_OP_ARITH_CVT_PK_F32_FP8X4,
    ROCKE_OP_ARITH_CVT_PK_F32_BF8X4,
    ROCKE_OP_ARITH_CVT_PK_FP8_F32X4,
    ROCKE_OP_ARITH_CVT_PK_BF8_F32X4,
    ROCKE_OP_ARITH_CVT_PK_I8_F32X4,
    ROCKE_OP_ARITH_CVT_F32_TO_FP8,
    ROCKE_OP_ARITH_CVT_F32_TO_BF8,
    ROCKE_OP_ARITH_CVT_F32_TO_I8_SAT,
    ROCKE_OP_ARITH_CVT_SCALEF32_PK_F32_FP8,
    ROCKE_OP_ARITH_CVT_SCALEF32_PK_F32_BF8,
    ROCKE_OP_ARITH_CVT_SCALEF32_PK_FP8_F32,
    ROCKE_OP_ARITH_CVT_SCALEF32_PK_BF8_F32,

    /* math.* */
    ROCKE_OP_MATH_EXP2,
    ROCKE_OP_MATH_EXP2_FAST,
    ROCKE_OP_MATH_LOG2,
    ROCKE_OP_MATH_RCP,
    ROCKE_OP_MATH_RCP_FAST,
    ROCKE_OP_MATH_SQRT,
    ROCKE_OP_MATH_RSQRT,
    ROCKE_OP_MATH_TANH,

    /* gpu.* */
    ROCKE_OP_GPU_THREAD_ID,
    ROCKE_OP_GPU_BLOCK_ID,
    ROCKE_OP_GPU_CLUSTER_ID,
    ROCKE_OP_GPU_CLUSTER_WORKGROUP_ID,
    ROCKE_OP_GPU_CLUSTER_WORKGROUP_MAX_ID,
    ROCKE_OP_GPU_CLUSTER_WORKGROUP_FLAT_ID,
    ROCKE_OP_GPU_CLUSTER_WORKGROUP_MAX_FLAT_ID,

    /* memref.* */
    ROCKE_OP_MEMREF_GLOBAL_LOAD,
    ROCKE_OP_MEMREF_GLOBAL_LOAD_TYPED,
    ROCKE_OP_MEMREF_GLOBAL_LOAD_VN,
    ROCKE_OP_MEMREF_GLOBAL_STORE,
    ROCKE_OP_MEMREF_GLOBAL_STORE_TYPED,
    ROCKE_OP_MEMREF_GLOBAL_STORE_VN,
    ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD,
    ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD_F32,
    ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD_PK_BF16,
    ROCKE_OP_MEMREF_GLOBAL_ATOMIC_ADD_PK_F16,
    ROCKE_OP_MEMREF_COOPERATIVE_GLOBAL_STORE,

    /* vector.* */
    ROCKE_OP_VECTOR_ADD,
    ROCKE_OP_VECTOR_SUB,
    ROCKE_OP_VECTOR_MUL,
    ROCKE_OP_VECTOR_AND,
    ROCKE_OP_VECTOR_OR,
    ROCKE_OP_VECTOR_SHL,
    ROCKE_OP_VECTOR_LSHR,
    ROCKE_OP_VECTOR_SMAX,
    ROCKE_OP_VECTOR_SMIN,
    ROCKE_OP_VECTOR_MAX,
    ROCKE_OP_VECTOR_FMA,
    ROCKE_OP_VECTOR_SUM,
    ROCKE_OP_VECTOR_REDUCE_MAX,
    ROCKE_OP_VECTOR_SPLAT,
    ROCKE_OP_VECTOR_SELECT,
    ROCKE_OP_VECTOR_CMP,
    ROCKE_OP_VECTOR_TRUNC,
    ROCKE_OP_VECTOR_SEXT,
    ROCKE_OP_VECTOR_TRUNC_F32_TO_F16,
    ROCKE_OP_VECTOR_TRUNC_F32_TO,
    ROCKE_OP_VECTOR_BITCAST,
    ROCKE_OP_VECTOR_EXTRACT,
    ROCKE_OP_VECTOR_INSERT,
    ROCKE_OP_VECTOR_PACK,
    ROCKE_OP_VECTOR_CONCAT,

    /* tile.* -- memory / lds */
    ROCKE_OP_TILE_SMEM_ALLOC,
    ROCKE_OP_TILE_SMEM_STORE,
    ROCKE_OP_TILE_SMEM_STORE_VN,
    ROCKE_OP_TILE_SMEM_STORE_VN_F32,
    ROCKE_OP_TILE_SMEM_STORE_DISTRIBUTED,
    ROCKE_OP_TILE_SMEM_LOAD_V4,
    ROCKE_OP_TILE_SMEM_LOAD_VN,
    ROCKE_OP_TILE_SMEM_LOAD_VN_F32,
    ROCKE_OP_TILE_SMEM_ADDR_OF,
    ROCKE_OP_TILE_SMEM_PTR_ADD,
    ROCKE_OP_TILE_LDS_ATOMIC_ADD,
    ROCKE_OP_TILE_GLOBAL_PTR_ADD,
    ROCKE_OP_TILE_GLOBAL_LOAD_LDS,
    ROCKE_OP_TILE_ASYNC_BUFFER_LOAD_LDS,
    ROCKE_OP_TILE_ASYNC_BUFFER_LOAD_LDS_ADDR,
    ROCKE_OP_TILE_BUFFER_LOAD_LDS_ASYNC,
    ROCKE_OP_TILE_GLOBAL_LOAD_ASYNC_TO_LDS,
    ROCKE_OP_TILE_GLOBAL_STORE_ASYNC_FROM_LDS,
    ROCKE_OP_TILE_GLOBAL_LOAD_TR16_B128,
    ROCKE_OP_TILE_TENSOR_LOAD_TO_LDS,
    ROCKE_OP_TILE_TENSOR_STORE_FROM_LDS,
    ROCKE_OP_TILE_BUFFER_RSRC,
    ROCKE_OP_TILE_BUFFER_LOAD_F16,
    ROCKE_OP_TILE_BUFFER_LOAD_VN_F16,
    ROCKE_OP_TILE_BUFFER_LOAD_VN,
    ROCKE_OP_TILE_BUFFER_STORE_F16,
    ROCKE_OP_TILE_BUFFER_STORE_VN_F16,
    ROCKE_OP_TILE_BUFFER_LOAD_BF16,
    ROCKE_OP_TILE_BUFFER_LOAD_VN_BF16,
    ROCKE_OP_TILE_BUFFER_STORE_BF16,
    ROCKE_OP_TILE_BUFFER_STORE_VN_BF16,
    ROCKE_OP_TILE_BUFFER_STORE_F32,
    ROCKE_OP_TILE_BUFFER_STORE_VN_F32,

    /* tile.* -- mma */
    ROCKE_OP_TILE_MMA,
    ROCKE_OP_TILE_REGISTER_P_FROM_QK_C,

    /* tile.* -- inline asm */
    ROCKE_OP_TILE_INLINE_ASM,

    /* tile.* -- cross-lane / dpp / permute */
    ROCKE_OP_TILE_READFIRSTLANE,
    ROCKE_OP_TILE_PIN_SGPR,
    ROCKE_OP_TILE_LANE_ID,
    ROCKE_OP_TILE_WAVE_ALL,
    ROCKE_OP_TILE_WAVE_ANY,
    ROCKE_OP_TILE_WAVE_BALLOT,
    ROCKE_OP_TILE_DS_BPERMUTE,
    ROCKE_OP_TILE_DS_BPERMUTE_B64,
    ROCKE_OP_TILE_DS_SWIZZLE_XOR,
    ROCKE_OP_TILE_DS_SWIZZLE,
    ROCKE_OP_TILE_MOV_DPP8,
    ROCKE_OP_TILE_QUAD_PERM,
    ROCKE_OP_TILE_DPP_XOR,
    ROCKE_OP_TILE_WAVE_REDUCE,
    ROCKE_OP_TILE_READLANE,
    ROCKE_OP_TILE_WRITELANE,
    ROCKE_OP_TILE_PERMLANE16,
    ROCKE_OP_TILE_PERMLANE64,
    ROCKE_OP_TILE_ALIGNBYTE,
    ROCKE_OP_TILE_S_WQM,
    ROCKE_OP_TILE_AV_LOAD_B128,
    ROCKE_OP_TILE_AV_STORE_B128,
    ROCKE_OP_TILE_S_ALLOC_VGPR,
    ROCKE_OP_TILE_MOV_DPP,
    ROCKE_OP_TILE_PERMLANE32_SWAP,
    ROCKE_OP_TILE_PERM_B32,
    ROCKE_OP_TILE_PERMLANEX16,
    ROCKE_OP_TILE_BYTE_PERM,
    ROCKE_OP_TILE_DS_READ_TR16_B64,
    ROCKE_OP_TILE_DS_READ_TR16_B128,
    ROCKE_OP_TILE_DS_READ_TR_B8,

    /* tile.* -- barriers / scheduling */
    ROCKE_OP_TILE_SYNC,
    ROCKE_OP_TILE_SYNC_HALF_BLOCK,
    ROCKE_OP_TILE_SYNC_LDS_ONLY,
    ROCKE_OP_TILE_S_BARRIER_BARE,
    ROCKE_OP_TILE_S_WAITCNT,
    ROCKE_OP_TILE_S_WAIT_ASYNCCNT,
    ROCKE_OP_TILE_S_WAIT_TENSORCNT,
    ROCKE_OP_TILE_S_BARRIER_SIGNAL,
    ROCKE_OP_TILE_S_BARRIER_WAIT,
    ROCKE_OP_TILE_S_BARRIER_INIT,
    ROCKE_OP_TILE_S_BARRIER_SIGNAL_VAR,
    ROCKE_OP_TILE_S_BARRIER_JOIN,
    ROCKE_OP_TILE_S_WAKEUP_BARRIER,
    ROCKE_OP_TILE_S_BARRIER_LEAVE,
    ROCKE_OP_TILE_ASYNCMARK,
    ROCKE_OP_TILE_WAIT_ASYNCMARK,
    ROCKE_OP_TILE_S_WAIT_EVENT,
    ROCKE_OP_TILE_S_PREFETCH_INST,
    ROCKE_OP_TILE_S_SETREG,
    ROCKE_OP_TILE_S_PREFETCH_DATA,
    ROCKE_OP_TILE_S_BUFFER_PREFETCH_DATA,
    ROCKE_OP_TILE_GLOBAL_PREFETCH,
    ROCKE_OP_TILE_FLAT_PREFETCH,
    ROCKE_OP_TILE_CLUSTER_BARRIER,
    ROCKE_OP_TILE_CLUSTER_LOAD,
    ROCKE_OP_TILE_CLUSTER_LOAD_ASYNC_TO_LDS,
    ROCKE_OP_TILE_GLOBAL_PTR_TO_I64,
    ROCKE_OP_TILE_S_SETPRIO,
    ROCKE_OP_TILE_IGLP_OPT,
    ROCKE_OP_TILE_SCHED_BARRIER,
    ROCKE_OP_TILE_SCHED_GROUP_BARRIER,

    /* tile.* -- exec-mask (wavelet pipeline, MFMA path) */
    ROCKE_OP_TILE_EXEC_AND_SAVEEXEC,
    ROCKE_OP_TILE_EXEC_XOR,
    ROCKE_OP_TILE_EXEC_OR_SAVEEXEC,
    ROCKE_OP_TILE_EXEC_OR,

    /* scf.* / cf.* control flow */
    ROCKE_OP_SCF_FOR,
    ROCKE_OP_SCF_IF,
    ROCKE_OP_SCF_IF_ELSE,
    ROCKE_OP_SCF_YIELD,
    ROCKE_OP_CF_RETURN,

    /* memref.* cross-workgroup synchronisation (stream-K fixup). Appended
     * after the control-flow block so no existing opcode index shifts. */
    ROCKE_OP_MEMREF_FENCE,
    ROCKE_OP_MEMREF_GLOBAL_FLAG_STORE,
    ROCKE_OP_MEMREF_GLOBAL_FLAG_WAIT_EQ,
    ROCKE_OP_VECTOR_UNDEF,
    ROCKE_OP_TILE_BUFFER_LOAD_F16_D16,

    /* arith.* f32 <-> f64 conversions */
    ROCKE_OP_ARITH_CVT_F32_TO_F64,
    ROCKE_OP_ARITH_CVT_F64_TO_F32,

    /* arith.* unsigned (u8) ops. Appended so no existing opcode index shifts. */
    ROCKE_OP_ARITH_UMAX,
    ROCKE_OP_ARITH_UMIN,
    ROCKE_OP_ARITH_UITOFP_F32,
    ROCKE_OP_ARITH_CVT_F32_TO_U8_SAT,

    /* Range marker (Python IRBuilder._assume_range): its result is its first
     * operand; it emits no instruction. Appended so no existing index shifts. */
    ROCKE_OP_ARITH_ASSUME_RANGE,

    /* arith.fdot2 (appended: keeps every earlier opcode value stable) */
    ROCKE_OP_ARITH_FDOT2,

    /* tile.buffer_load: dtype-generic scalar buffer load (appended). */
    ROCKE_OP_TILE_BUFFER_LOAD,

    /* Dtype-generic buffer store (Python IRBuilder.buffer_store_vN). Appended
     * so no existing index shifts. */
    ROCKE_OP_TILE_BUFFER_STORE_VN,

    /* Global pointer offset without inbounds (Python
     * IRBuilder.global_ptr_offset). Appended so no existing index shifts. */
    ROCKE_OP_TILE_GLOBAL_PTR_OFFSET,

    /* Kernel abort (Python IRBuilder.trap). Appended so no existing index
     * shifts. */
    ROCKE_OP_TILE_TRAP,

    /* A gpu_checked_value failure path: store 1 to the kernel's GPU-check word
     * and return from the kernel (Python IRBuilder.gpu_checked_value). Appended so no
     * existing index shifts. */
    ROCKE_OP_TILE_GPU_CHECK_FAILED,

    /* tile.global_addr_of: a global pointer's address as an i64 (appended). */
    ROCKE_OP_TILE_GLOBAL_ADDR_OF,

    /* tile.buffer_atomic_fadd_f32 (raw_ptr_buffer_atomic_fadd with a cache
     * policy). Appended so no existing opcode index shifts. */
    ROCKE_OP_TILE_BUFFER_ATOMIC_FADD_F32,

    /* value * 2^exponent rounded once (Python IRBuilder.ldexp). Appended so no
     * existing index shifts. */
    ROCKE_OP_MATH_LDEXP,

    /* gpu.grid_dim: workgroups launched along an axis, read from the dispatch
     * packet (Python IRBuilder.grid_dim). Appended so no existing index
     * shifts. */
    ROCKE_OP_GPU_GRID_DIM,

    ROCKE_OP__COUNT
} rocke_opcode_t;

/* ---------------------------------------------------------- core IR nodes */

struct rocke_op;
struct rocke_region;

/* SSA value. Mutable: `op` is back-patched after the producing op is built
 * (Python Value.op = op). `name` is "%vN" / "%paramname" / "%k0" form. */
typedef struct rocke_value
{
    const char* name; /* arena-owned, includes leading '%'            */
    const rocke_type_t* type;
    struct rocke_op* op; /* producing op, or NULL for params/iv/iter args */
} rocke_value_t;

/* Operation. `opcode` replaces the Python op.name string; `name` keeps the
 * dotted text for printing. operands/results/regions are arena-backed arrays. */
typedef struct rocke_op
{
    rocke_opcode_t opcode;
    const char* name; /* dotted name, e.g. "arith.add"          */
    rocke_value_t** operands;
    int num_operands;
    rocke_value_t** results;
    int num_results;
    rocke_attr_map_t attrs;
    struct rocke_region** regions;
    int num_regions;
    const char* loc; /* "file:line" or NULL                    */
} rocke_op_t;

/* Region (basic block / control-flow body). */
typedef struct rocke_region
{
    const char* label; /* "entry","body","then",...                       */
    rocke_op_t** ops;
    int num_ops;
    int cap_ops;
} rocke_region_t;

/* One bound of an integer fact: an int, a relation over earlier parameters
 * (the intexpr JSON tree rocke.core.intexpr builds, e.g. {"param":"N"} or
 * {"mul":[{"param":"M"},{"param":"ldc"}]}), or a Value. `value` wins when
 * non-NULL, then `relation`. A Value bound is a parameter of this kernel on
 * rocke_b_param (stored as its relation), and one Value with stated facts on
 * rocke_b_gpu_checked_value. */
typedef struct rocke_int_bound
{
    bool set;
    int64_t value;
    const char* relation;
    rocke_value_t* value_bound;
} rocke_int_bound_t;

/* The integer facts a declaration states (Python IRBuilder.param's ge / gt / le /
 * lt / eq / multiple_of): value >= / > / <= / < / == a bound, and value % n ==
 * 0. At most one of ge/gt and one of le/lt; eq excludes every other word. The
 * GPU trusts them; Python's KernelLauncher.from_artifact checks them on the
 * host before each launch, and no other launch path does. */
typedef struct rocke_int_facts
{
    rocke_int_bound_t ge;
    rocke_int_bound_t gt;
    rocke_int_bound_t le;
    rocke_int_bound_t lt;
    rocke_int_bound_t eq;
    int64_t multiple_of;
    bool multiple_of_set;
} rocke_int_facts_t;

/* Kernel parameter options (the Python keywords of IRBuilder.param). A field
 * is "unset" via the *_set companion flag so defaults match Python (absent key).
 */
typedef struct rocke_param_opts
{
    bool noalias;
    bool noalias_set;
    bool readonly;
    bool readonly_set;
    bool writeonly;
    bool writeonly_set;
    int align;
    bool align_set;
    const char* addr_space; /* NULL => default "global"                     */
    /* Pointer argument attributes the lowerer emits. An unset nocapture is
     * emitted (the lowerer's default), so only an explicit false drops it. */
    bool nocapture;
    bool nocapture_set;
    bool nonnull;
    bool nonnull_set;
    int64_t dereferenceable; /* bytes, as in dereferenceable(N)            */
    bool dereferenceable_set;
    /* An integer parameter's facts; rocke_b_param refuses one it cannot state,
     * with the Python texts (cpp/core/ir/param_facts.cpp). */
    rocke_int_facts_t facts;
} rocke_param_opts_t;

/* The param attr keys rocke_param_opts_t carries, as the portable-IR importers
 * and both verifiers name them when they refuse any other key (Python
 * param_facts.PARAM_ATTR_KEYS). */
#define ROCKE_PARAM_ATTR_KEYS                                                    \
    "noalias, readonly, writeonly, nocapture, nonnull, align, dereferenceable, " \
    "addr_space, ge, gt, le, lt, eq, multiple_of"

typedef struct rocke_param
{
    const char* name; /* identifier WITHOUT leading '%'               */
    const rocke_type_t* type;
    rocke_attr_map_t attrs; /* materialised ABI attrs (noalias/align/...)   */
} rocke_param_t;

typedef struct rocke_kernel_def
{
    const char* name;
    rocke_param_t** params;
    int num_params;
    int cap_params;
    rocke_region_t* body; /* the "entry" region                          */
    rocke_attr_map_t attrs; /* max_workgroup_size, ...                      */
} rocke_kernel_def_t;

/* --------------------------------------------------------------- builder */

#define ROCKE_REGION_STACK_MAX 64

typedef struct rocke_ir_builder
{
    rocke_arena_t arena; /* owns every node below               */
    int counter; /* SSA name counter (%vN)              */
    rocke_kernel_def_t* kernel;
    rocke_region_t* region_stack[ROCKE_REGION_STACK_MAX];
    int region_depth; /* region_stack[depth-1] is current    */

    /* Param lookup: parallel arrays, linear search by name (small N). */
    const char** param_names;
    rocke_value_t** param_values;
    int num_param_lookup;
    int cap_param_lookup;

    /* Sticky error state. */
    rocke_status_t status;
    char err[ROCKE_ERR_MSG_CAP];

    /* block_id_{x,y,z} overrides (NULL = the hardware id): a kernel that
     * decodes its own grid (Python rebinds b.block_id_* for the rest of the
     * build, e.g. the fwd split_tail_compact grid) serves every later
     * rocke_b_block_id_* from these. Zeroed by rocke_ir_builder_init. */
    rocke_value_t* block_id_override[3];
} rocke_ir_builder_t;

/* For-loop handle: the C analog of the _ForBuilder context manager. The caller
 * does:  rocke_for_t f = rocke_b_scf_for(b, lo, hi, step, "k0");
 *        rocke_b_region_enter(b, f.body);   ... body ops using f.iv ...
 *        rocke_b_region_leave(b);
 * iter_vars/iter_inits carry the loop-carried values for scf_for_iter. */
typedef struct rocke_for
{
    rocke_op_t* op;
    rocke_value_t* iv;
    rocke_region_t* body;
    rocke_value_t** iter_vars; /* loop-carried induction values               */
    int num_iter_vars;
} rocke_for_t;

/* If handle: the C analog of _IfBuilder. */
typedef struct rocke_if
{
    rocke_op_t* op;
    rocke_region_t* then_region;
} rocke_if_t;

/* If/else handle: the C analog of _IfElseBuilder (scf.if_else). The values
 * the branch that ran yields (rocke_b_scf_if_else_results) are op->results. */
typedef struct rocke_if_else
{
    rocke_op_t* op;
    rocke_region_t* then_region;
    rocke_region_t* else_region;
} rocke_if_else_t;

/* (name, init) pair for scf_for_iter. */
typedef struct rocke_iter_arg
{
    const char* name; /* WITHOUT leading '%'                          */
    rocke_value_t* init;
} rocke_iter_arg_t;

/* Options for inline_asm (Python keyword-only args). */
typedef struct rocke_inline_asm_opts
{
    bool sideeffect; /* default true                                     */
    bool convergent; /* default false                                    */
    bool sideeffect_set;
    bool convergent_set;
} rocke_inline_asm_opts_t;

/* Temporal hint for vector global memory ops (Python rocke.core.ir.TemporalHint).
 * It states intent; the backend picks the cache bits per arch. */
typedef enum rocke_temporal_hint
{
    ROCKE_TEMPORAL_DEFAULT = 0, /* existing cache policy; IR unchanged          */
    ROCKE_TEMPORAL_STREAMING = 1 /* read/written once: lowers to LLVM !nontemporal */
} rocke_temporal_hint_t;

/* Options for vector global memory ops (rocke_b_global_load_vN_ex,
 * rocke_b_global_store_vN_ex, and the io helpers' _ex forms).
 *
 * opts == NULL means all defaults. Otherwise initialize with
 * ROCKE_MEM_OPTS_INIT, which records sizeof(rocke_mem_opts_t) as the caller's
 * compiler saw it, then set the fields you need:
 *
 *     rocke_mem_opts_t o = ROCKE_MEM_OPTS_INIT;
 *     o.temporal_hint = ROCKE_TEMPORAL_STREAMING;
 *
 * Extension contract: new fields are only appended, and every field's 0 value
 * means "default". The library reads a field only when it lies inside
 * struct_size and uses the default otherwise, so a caller built against an
 * older, shorter struct keeps working with a newer library. struct_size == 0
 * (e.g. `= {}` without the macro) is rejected with ROCKE_ERR_VALUE rather than
 * silently ignoring the caller's settings. */
typedef struct rocke_mem_opts
{
    uint32_t struct_size; /* sizeof(rocke_mem_opts_t) at the caller's compile time */
    rocke_temporal_hint_t temporal_hint;
} rocke_mem_opts_t;

#define ROCKE_MEM_OPTS_INIT                                        \
    {                                                              \
        (uint32_t)sizeof(rocke_mem_opts_t), ROCKE_TEMPORAL_DEFAULT \
    }

/* ============================== TYPE SYSTEM ============================== */

/* Interned scalar singletons (Python module-level I1, F32, ...). Always valid;
 * never NULL; never arena-owned (static storage). */
const rocke_type_t* rocke_i1(void);
const rocke_type_t* rocke_i4(void);
const rocke_type_t* rocke_u4(void);
const rocke_type_t* rocke_u8(void);
const rocke_type_t* rocke_i8(void);
const rocke_type_t* rocke_i16(void);
const rocke_type_t* rocke_i32(void);
const rocke_type_t* rocke_i64(void);
const rocke_type_t* rocke_bf16(void);
const rocke_type_t* rocke_f16(void);
const rocke_type_t* rocke_f32(void);
const rocke_type_t* rocke_tf32(void);
const rocke_type_t* rocke_f64(void);
const rocke_type_t* rocke_fp8e4m3(void);
const rocke_type_t* rocke_bf8e5m2(void);
const rocke_type_t* rocke_fp4e2m1(void);
const rocke_type_t* rocke_fp6e2m3(void);
const rocke_type_t* rocke_fp6e3m2(void);
const rocke_type_t* rocke_e8m0(void);
const rocke_type_t* rocke_e5m3(void);

/* Logical dtype resolver; NULL for unknown or unrepresented encodings. */
const rocke_type_t* rocke_dtype_to_ir_type(const char* dtype);

/* Look up a scalar singleton by canonical name ("i32",...); NULL if unknown. */
const rocke_type_t* rocke_scalar_by_name(const char* name);

/* Composite type constructors (arena-allocated, name computed Python-identically).
 * VectorType(elem,count) -> "vec<{elem}x{count}>"
 * PtrType(pointee,space) -> "ptr<{pointee},{space}>"
 * SmemType(elem,shape)   -> "smem<{elem}, [{d0}x{d1}...]>"  */
const rocke_type_t* rocke_vector_type(rocke_ir_builder_t* b, const rocke_type_t* elem, int count);
const rocke_type_t*
    rocke_ptr_type(rocke_ir_builder_t* b, const rocke_type_t* pointee, const char* space);
const rocke_type_t* rocke_smem_type(
    rocke_ir_builder_t* b, const rocke_type_t* elem, const int* shape, int rank, int exclusive);

/* Structural type equality (matches Python frozen-dataclass __eq__: compares by
 * canonical name, which encodes kind + components). */
bool rocke_type_eq(const rocke_type_t* a, const rocke_type_t* b);

/* True when `t`, or the element of a vector `t`, is an unsigned integer (u8,
 * u4). The twin of core/ir.py::_is_unsigned: every op whose result depends on
 * signedness asks it which form to emit. NULL-safe. */
bool rocke_type_is_unsigned(const rocke_type_t* t);

/* AMDGPU buffer-load cache-policy bits (the AUX operand; Python module
 * constants). Bit 0 (1) is GLC on gfx90a and SC0 on gfx942/gfx950; bit 1 (2) is
 * SLC on gfx90a and NT (streaming) on gfx942/gfx950. */
typedef enum rocke_cache_policy
{
    ROCKE_CACHE_ALL = 0, /* no bits: the default caching */
    ROCKE_CACHE_GLOBAL = 1, /* GLC / SC0 */
    ROCKE_CACHE_STREAM = 2, /* SLC / NT */
    ROCKE_NON_TEMPORAL = 3 /* GLC + SLC / SC0 + NT */
} rocke_cache_policy_t;

/* The bits of a cache-policy name ("all", "global", "stream", "nt"; Python
 * cache_policy_from_name). Returns false for any other name. */
bool rocke_cache_policy_from_name(const char* name, rocke_cache_policy_t* out);

/* ============================== ATTR MAP ================================ */

void rocke_attr_map_init(rocke_attr_map_t* m);
void rocke_attr_set_int(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, int64_t v);
void rocke_attr_set_float(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, double v);
void rocke_attr_set_str(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, const char* v);
void rocke_attr_set_bool(rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, bool v);
/* Set a list of bare ints (serialized as l:[ i:v0, i:v1, ... ]). */
void rocke_attr_set_int_list(
    rocke_ir_builder_t* b, rocke_attr_map_t* m, const char* key, const int64_t* vals, int count);
/* Returns the entry for `key`, or NULL if absent. */
const rocke_attr_value_t* rocke_attr_get(const rocke_attr_map_t* m, const char* key);
bool rocke_attr_get_int(const rocke_attr_map_t* m, const char* key, int64_t* out);
bool rocke_attr_get_float(const rocke_attr_map_t* m, const char* key, double* out);
const char* rocke_attr_get_str(const rocke_attr_map_t* m, const char* key); /* NULL if absent */
bool rocke_attr_get_bool(const rocke_attr_map_t* m, const char* key, bool dflt);

/* The scheduler strategies, sorted, as normalize_scheduler_strategy's
 * ValueError lists them ("...; expected one of: <these>, or None"). The one
 * C++ list of them: rocke_scheduler_strategy_is_valid reads it. */
#define ROCKE_SCHEDULER_STRATEGY_CHOICES \
    "iterative-ilp, iterative-maxocc, iterative-minreg, max-ilp, max-memory-clause"
/* Matches Python normalize_scheduler_strategy; NULL selects the backend default. */
bool rocke_scheduler_strategy_is_valid(const char* strategy);
/* normalize_scheduler_strategy's ValueError: returns true (and writes the
 * reason, word for word, the name quoted as Python's repr by
 * rocke_py_str_repr) when `strategy` is not NULL and not one of
 * ROCKE_SCHEDULER_STRATEGY_CHOICES. */
bool rocke_scheduler_strategy_reason(const char* strategy, char* reason, size_t reason_cap);

/* Python's repr() of the str `s` (UTF-8), as an f-string's {s!r} writes it:
 * quoted with ' -- or with " when `s` contains ' and no " -- with the
 * backslash and the quote character escaped, \t \n \r named and every other
 * ASCII control character (0x00-0x1f, 0x7f) and every Latin-1 character
 * str.isprintable() rejects (U+0080..U+00A0, U+00AD) as \xNN (lowercase hex);
 * NULL gives "None", Python's repr(None). The IR printer quotes str attrs
 * inside lists and region labels with it, so this is the engine's one port.
 * Writes the NUL-terminated text into `out` (truncated to `cap` - 1
 * characters; NULL / 0 writes nothing) and returns its full length, like
 * snprintf.
 *
 * Supported subset: every string of U+0001..U+00FF exactly. Other bytes
 * >= 0x80 are copied unchanged, which is Python's repr for printable
 * characters beyond U+00FF (letters, CJK, ...) but not for the non-printable
 * ones Python escapes as \uNNNN / \UNNNNNNNN (e.g. U+2028) or for invalid
 * UTF-8. */
size_t rocke_py_str_repr(const char* s, char* out, size_t cap);

/* ============================ OPCODE TABLE ============================== */

/* Canonical dotted name for an opcode ("arith.add"); "" for ROCKE_OP_INVALID. */
const char* rocke_opcode_name(rocke_opcode_t op);
/* Reverse map: dotted name -> opcode; ROCKE_OP_INVALID if unknown. */
rocke_opcode_t rocke_opcode_from_name(const char* name);
/* True if the op is side-effect-free (Python PURE_OP_NAMES / is_pure_op_name). */
bool rocke_opcode_is_pure(rocke_opcode_t op);

/* ============================== OP GETTERS ============================== */

/* Python @property Op.result: requires exactly one result, else sets error. */
rocke_value_t* rocke_op_result(rocke_ir_builder_t* b, rocke_op_t* op);
/* Python @property Op.is_pure: attrs["pure"] override, else opcode purity. */
bool rocke_op_is_pure(const rocke_op_t* op);
/* Python @property KernelDef.max_workgroup_size: the exact workgroup_size attr
 * when set, else the max_workgroup_size upper bound, else 256. */
int rocke_kernel_max_workgroup_size(const rocke_kernel_def_t* k);

/* ============================== BUILDER ================================= */

/* Construct/destruct. rocke_ir_builder_new allocates the builder's own arena and
 * an empty kernel with an "entry" region as the current region. */
rocke_status_t rocke_ir_builder_init(rocke_ir_builder_t* b, const char* kernel_name);
void rocke_ir_builder_free(rocke_ir_builder_t* b);
bool rocke_ir_builder_ok(const rocke_ir_builder_t* b);
rocke_status_t rocke_ir_builder_status(const rocke_ir_builder_t* b);
const char* rocke_ir_builder_error(const rocke_ir_builder_t* b);
rocke_kernel_def_t* rocke_ir_builder_kernel(rocke_ir_builder_t* b);

/* Low-level plumbing (mirrors IRBuilder._fresh/_emit/push_region/pop_region and
 * the generic _op). Lowerers rarely need these; emitters/tests may. */
const char* rocke_b_fresh(rocke_ir_builder_t* b, const char* prefix);
void rocke_b_emit(rocke_ir_builder_t* b, rocke_op_t* op);
void rocke_b_region_enter(rocke_ir_builder_t* b, rocke_region_t* r); /* push */
void rocke_b_region_leave(rocke_ir_builder_t* b); /* pop  */
rocke_region_t* rocke_b_current_region(rocke_ir_builder_t* b);

/* Generic op builder. Creates fresh result Values (one per result_types entry,
 * named with result_name_hint), builds the Op, links results back, emits it, and
 * returns it. attrs/regions may be NULL. This is IRBuilder._op. */
rocke_op_t* rocke_b_op(rocke_ir_builder_t* b,
                       rocke_opcode_t opcode,
                       rocke_value_t* const* operands,
                       int num_operands,
                       const rocke_type_t* const* result_types,
                       int num_results,
                       const rocke_attr_map_t* attrs,
                       rocke_region_t* const* regions,
                       int num_regions,
                       const char* result_name_hint,
                       const char* loc);

/* ----- params ----- */
rocke_value_t* rocke_b_param(rocke_ir_builder_t* b,
                             const char* name,
                             const rocke_type_t* t,
                             const rocke_param_opts_t* opts);
rocke_value_t* rocke_b_get_param(rocke_ir_builder_t* b, const char* name);

/* ----- arith constants ----- */
rocke_value_t* rocke_b_const_i32(rocke_ir_builder_t* b, int64_t value);
rocke_value_t* rocke_b_const_i64(rocke_ir_builder_t* b, int64_t value);
rocke_value_t* rocke_b_const_f32(rocke_ir_builder_t* b, double value);
rocke_value_t* rocke_b_const_f64(rocke_ir_builder_t* b, double value);
rocke_value_t* rocke_b_fp16_zero(rocke_ir_builder_t* b);
rocke_value_t* rocke_b_zero_vec_f32(rocke_ir_builder_t* b, int n);
rocke_value_t* rocke_b_zero_vec(rocke_ir_builder_t* b, const rocke_type_t* elem, int n);

/* ----- arith integer / logic ----- */
rocke_value_t* rocke_b_add(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
/* Python add_nuw: integer a + c that does not wrap as unsigned ("add nuw").
 * Operands are two i32 or two i64 values. */
rocke_value_t* rocke_b_add_nuw(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_sub(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_mul(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_div(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_mod(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_land(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_lor(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_lnot(rocke_ir_builder_t* b, rocke_value_t* a);
/* Signed max / min; an unsigned operand is refused (TypeError). */
rocke_value_t* rocke_b_smax(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_smin(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
/* Unsigned max / min of two u8 values. */
rocke_value_t* rocke_b_umax(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_umin(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_xor(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_shl(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_lshr(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_umul_hi_i32(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);

/* ----- arith float ----- */
rocke_value_t* rocke_b_fadd(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_fsub(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_fmul(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_fdiv(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_fneg(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t* rocke_b_fabs(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t*
    rocke_b_fma(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, rocke_value_t* d);
/* fdot2(a, c, d) = a.x*c.x + a.y*c.y + d; a, c: vec<f16|bf16 x2>, d: f32 -> f32. */
rocke_value_t*
    rocke_b_fdot2(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, rocke_value_t* d);
rocke_value_t* rocke_b_fmax(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_fmin(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t*
    rocke_b_fmax3(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, rocke_value_t* d);
rocke_value_t*
    rocke_b_fmin3(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, rocke_value_t* d);
rocke_value_t* rocke_b_clamp_f32(rocke_ir_builder_t* b,
                                 rocke_value_t* v,
                                 rocke_value_t* lo,
                                 rocke_value_t* hi);

/* ----- comparisons (return i1) ----- */
rocke_value_t* rocke_b_cmp_lt(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_cmp_le(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_cmp_gt(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_cmp_ge(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_cmp_eq(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_cmp_ne(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
/* Python cmp_ult: unsigned a < c ("icmp ult"). Operands are two i32 or two i64
 * values. */
rocke_value_t* rocke_b_cmp_ult(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
/* Python IRBuilder.gpu_checked_value: always emitted, and it does not trap.
 * Checks `v` against the facts' ge / gt / le / lt (an int or one Value with
 * stated facts) and multiple_of on the GPU (compare, scf.if,
 * tile.gpu_check_failed) and returns `v` marked with them (by =
 * "gpu_checked_value"). A lane whose value breaks a fact stores 1 to the
 * kernel's GPU-check word and returns from the kernel, so the launch completes
 * and every output of it is undefined. Only a host that reads the word after
 * the launch sees the failure (rocke.runtime does); recipe launch plans refuse
 * such a kernel for that reason. eq and relations are
 * refused, as are a value the host already checks and arithmetic on an
 * unchecked load before the check, with the Python texts. */
rocke_value_t* rocke_b_gpu_checked_value(rocke_ir_builder_t* b,
                                         rocke_value_t* v,
                                         const rocke_int_facts_t* facts);
/* pred in {olt,ole,ogt,oge,oeq,one,ord,uno} */
rocke_value_t*
    rocke_b_fcmp(rocke_ir_builder_t* b, const char* pred, rocke_value_t* a, rocke_value_t* c);

/* ----- math ----- */
rocke_value_t* rocke_b_exp2(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t* rocke_b_exp2_fast(rocke_ir_builder_t* b, rocke_value_t* a);
/* value * 2^exponent rounded once (Python IRBuilder.ldexp): an f32 value and an
 * i32 exponent give an f32; llvm.ldexp.f32.i32, one v_ldexp_f32. */
rocke_value_t* rocke_b_ldexp(rocke_ir_builder_t* b, rocke_value_t* value, rocke_value_t* exponent);
rocke_value_t* rocke_b_log2(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t* rocke_b_rcp(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t* rocke_b_rcp_fast(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t* rocke_b_sqrt(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t* rocke_b_rsqrt(rocke_ir_builder_t* b, rocke_value_t* a);
rocke_value_t* rocke_b_tanh(rocke_ir_builder_t* b, rocke_value_t* a);

/* ----- casts / conversions ----- */
rocke_value_t* rocke_b_zext(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);
rocke_value_t* rocke_b_sext(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);
rocke_value_t* rocke_b_trunc(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);
/* Bitcast to a type of the same bit width; another width (ValueError) or a
 * pointer (TypeError) is refused before any op is built. */
rocke_value_t* rocke_b_bitcast(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);
rocke_value_t* rocke_b_select(rocke_ir_builder_t* b,
                              rocke_value_t* cond,
                              rocke_value_t* lhs,
                              rocke_value_t* rhs);
rocke_value_t* rocke_b_masked_select(rocke_ir_builder_t* b,
                                     rocke_value_t* cond,
                                     rocke_value_t* lhs,
                                     rocke_value_t* rhs);
rocke_value_t* rocke_b_trunc_f32_to_f16(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_trunc_f32_to_bf16(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_rint_f32(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cast_to_f32(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t*
    rocke_b_cast_f32_to(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);
rocke_value_t* rocke_b_sitofp_f32(rocke_ir_builder_t* b, rocke_value_t* v);
/* u8 -> f32 (LLVM uitofp). Exact. */
rocke_value_t* rocke_b_uitofp_f32(rocke_ir_builder_t* b, rocke_value_t* v);
/* f32 <-> f64 have their own opcodes; cast_to_f32 / cast_f32_to reject f64. */
rocke_value_t* rocke_b_cvt_f32_to_f64(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_f64_to_f32(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_fp8_to_f32(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_bf8_to_f32(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_pk_f32_fp8x4(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_pk_f32_bf8x4(rocke_ir_builder_t* b, rocke_value_t* v);
/* Fused E8M0-scaled convert (v_cvt_scalef32_pk_f32_fp8 / _bf8). Only gfx950
 * has the instruction, so lowering for any other target fails with
 * ROCKE_ERR_VALUE (the builder has no target to check against). */
rocke_value_t* rocke_b_cvt_scalef32_pk_f32_fp8x4(rocke_ir_builder_t* b,
                                                 rocke_value_t* v,
                                                 rocke_value_t* scale);
rocke_value_t* rocke_b_cvt_scalef32_pk_f32_bf8x4(rocke_ir_builder_t* b,
                                                 rocke_value_t* v,
                                                 rocke_value_t* scale);
/* Explicit RNE conversion; bitcast preserves raw FP32 payloads instead. */
rocke_value_t* rocke_b_cvt_f32_to_tf32(rocke_ir_builder_t* b, rocke_value_t* v);
/* f32 -> fp8 / bf8 (scalar and packed): round to nearest even, no saturation.
 * A value past the largest finite value becomes NaN (fp8, and bf8 on gfx942)
 * or +-inf (bf8 on gfx950); clamp first for a saturating conversion. See the
 * Python builders for the per-target encodings. */
rocke_value_t* rocke_b_cvt_f32_to_fp8(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_f32_to_bf8(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_f32_to_i8_sat(rocke_ir_builder_t* b, rocke_value_t* v);
/* f32 -> u8, round to nearest even and saturate to [0, 255]; NaN gives 0. */
rocke_value_t* rocke_b_cvt_f32_to_u8_sat(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_pk_fp8_f32x4(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_pk_bf8_f32x4(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_cvt_pk_i8_f32x4(rocke_ir_builder_t* b, rocke_value_t* v);

/* ----- cross-workgroup synchronisation (stream-K fixup) ----- */
/* IRBuilder.fence: scope in {workgroup, agent, system}; ordering in
 * {acquire, release, acq_rel, seq_cst}. NULL selects the Python defaults
 * (agent / acq_rel). */
void rocke_b_fence(rocke_ir_builder_t* b, const char* scope, const char* ordering);
/* IRBuilder.global_flag_store: atomic i32 ptr[idx] = value. NULL scope /
 * ordering select agent / release. */
void rocke_b_global_flag_store(rocke_ir_builder_t* b,
                               rocke_value_t* ptr,
                               rocke_value_t* idx,
                               rocke_value_t* value,
                               const char* scope,
                               const char* ordering);
/* IRBuilder.global_flag_wait_eq: spin until ptr[idx] == expect (acquire).
 * NULL scope selects agent. */
void rocke_b_global_flag_wait_eq(rocke_ir_builder_t* b,
                                 rocke_value_t* ptr,
                                 rocke_value_t* idx,
                                 rocke_value_t* expect,
                                 const char* scope);
/* global_flag_wait_eq(..., ordering=): "acquire" (default, NULL) or
 * "monotonic" (relaxed spin; the caller places one acquire fence after). */
void rocke_b_global_flag_wait_eq_ord(rocke_ir_builder_t* b,
                                     rocke_value_t* ptr,
                                     rocke_value_t* idx,
                                     rocke_value_t* expect,
                                     const char* scope,
                                     const char* ordering);

/* ----- atomics ----- */
rocke_value_t* rocke_b_global_atomic_add(rocke_ir_builder_t* b,
                                         rocke_value_t* ptr,
                                         rocke_value_t* idx,
                                         rocke_value_t* value,
                                         const char* ordering /* NULL=>monotonic */);
rocke_value_t* rocke_b_lds_atomic_add(rocke_ir_builder_t* b,
                                      rocke_value_t* smem,
                                      rocke_value_t* const* indices,
                                      int num_indices,
                                      rocke_value_t* value,
                                      const char* ordering);
rocke_value_t* rocke_b_global_atomic_add_pk_bf16(rocke_ir_builder_t* b,
                                                 rocke_value_t* ptr,
                                                 rocke_value_t* idx,
                                                 rocke_value_t* value,
                                                 const char* ordering);
/* global_atomic_add_pk_bf16(..., syncscope=) (Python IRBuilder): an optional
 * LLVM syncscope attr ("agent", "workgroup", ...; NULL = none). */
rocke_value_t* rocke_b_global_atomic_add_pk_bf16_ex(rocke_ir_builder_t* b,
                                                    rocke_value_t* ptr,
                                                    rocke_value_t* idx,
                                                    rocke_value_t* value,
                                                    const char* ordering,
                                                    const char* syncscope);
rocke_value_t* rocke_b_global_atomic_add_pk_f16(rocke_ir_builder_t* b,
                                                rocke_value_t* ptr,
                                                rocke_value_t* idx,
                                                rocke_value_t* value,
                                                const char* ordering);

/* ----- gpu ids ----- */
rocke_value_t* rocke_b_thread_id_x(rocke_ir_builder_t* b);
rocke_value_t* rocke_b_block_id_x(rocke_ir_builder_t* b);
rocke_value_t* rocke_b_block_id_y(rocke_ir_builder_t* b);
rocke_value_t* rocke_b_block_id_z(rocke_ir_builder_t* b);
/* Workgroups launched along `axis` ("x", "y" or "z"; gridDim): the dispatch
 * packet's grid size in work-items divided by block_size, the kernel's
 * workgroup size along that axis (a build-time constant, >= 1). Python
 * IRBuilder.grid_dim. */
rocke_value_t* rocke_b_grid_dim(rocke_ir_builder_t* b, const char* axis, int block_size);

/* gfx1250 workgroup clusters. `axis` is "x", "y" or "z". Without a cluster
 * launch every id and max id inside the cluster reads 0 and the cluster id
 * equals the workgroup id. cluster_size composes max_id + 1. */
rocke_value_t* rocke_b_cluster_id(rocke_ir_builder_t* b, const char* axis);
rocke_value_t* rocke_b_cluster_workgroup_id(rocke_ir_builder_t* b, const char* axis);
rocke_value_t* rocke_b_cluster_workgroup_max_id(rocke_ir_builder_t* b, const char* axis);
rocke_value_t* rocke_b_cluster_workgroup_flat_id(rocke_ir_builder_t* b);
rocke_value_t* rocke_b_cluster_workgroup_max_flat_id(rocke_ir_builder_t* b);
rocke_value_t* rocke_b_cluster_size(rocke_ir_builder_t* b, const char* axis);

/* ----- global memory ----- */
rocke_value_t* rocke_b_smem_alloc(rocke_ir_builder_t* b,
                                  const rocke_type_t* elem,
                                  const int* shape,
                                  int rank,
                                  const char* name_hint);
/* Like rocke_b_smem_alloc but marks the allocation `exclusive` (cshuffle
 * no-alias mode): the smem-pool packer gives it its own byte range. The
 * plain rocke_b_smem_alloc forwards here with exclusive=0. */
rocke_value_t* rocke_b_smem_alloc_ex(rocke_ir_builder_t* b,
                                     const rocke_type_t* elem,
                                     const int* shape,
                                     int rank,
                                     const char* name_hint,
                                     int exclusive);
/* Scalar global loads and stores. `align` is the alignment, in bytes, the
 * caller guarantees for the accessed element: 0 records the op's default (1
 * for rocke_b_global_load and rocke_b_global_store, 2 for
 * rocke_b_global_load_f16, the element width for the typed wrappers); a
 * negative `align` or one that is not a power of two is refused with
 * ROCKE_ERR_VALUE and the Python engine's text (see the error model above).
 * rocke_b_masked_global_load passes its `align` to rocke_b_global_load. */
rocke_value_t* rocke_b_global_load(rocke_ir_builder_t* b,
                                   rocke_value_t* ptr,
                                   rocke_value_t* idx,
                                   const rocke_type_t* dtype,
                                   int align /* 0 => 1 */);
rocke_value_t* rocke_b_global_load_f16(rocke_ir_builder_t* b,
                                       rocke_value_t* ptr,
                                       rocke_value_t* idx,
                                       int align);
rocke_value_t* rocke_b_global_load_f32(rocke_ir_builder_t* b,
                                       rocke_value_t* ptr,
                                       rocke_value_t* idx,
                                       int align);
rocke_value_t* rocke_b_global_load_i32(rocke_ir_builder_t* b,
                                       rocke_value_t* ptr,
                                       rocke_value_t* idx,
                                       int align);
rocke_value_t* rocke_b_global_load_i64(rocke_ir_builder_t* b,
                                       rocke_value_t* ptr,
                                       rocke_value_t* idx,
                                       int align);
rocke_value_t* rocke_b_global_load_bf16(rocke_ir_builder_t* b,
                                        rocke_value_t* ptr,
                                        rocke_value_t* idx,
                                        int align);
rocke_value_t* rocke_b_global_load_f64(rocke_ir_builder_t* b,
                                       rocke_value_t* ptr,
                                       rocke_value_t* idx,
                                       int align);
rocke_value_t* rocke_b_global_load_i8(rocke_ir_builder_t* b,
                                      rocke_value_t* ptr,
                                      rocke_value_t* idx,
                                      int align);
rocke_value_t* rocke_b_global_load_i16(rocke_ir_builder_t* b,
                                       rocke_value_t* ptr,
                                       rocke_value_t* idx,
                                       int align);
rocke_value_t* rocke_b_global_load_bf8e5m2(rocke_ir_builder_t* b,
                                           rocke_value_t* ptr,
                                           rocke_value_t* idx,
                                           int align);
rocke_value_t* rocke_b_global_load_fp8e4m3(rocke_ir_builder_t* b,
                                           rocke_value_t* ptr,
                                           rocke_value_t* idx,
                                           int align);
rocke_value_t* rocke_b_masked_global_load(rocke_ir_builder_t* b,
                                          rocke_value_t* ptr,
                                          rocke_value_t* idx,
                                          rocke_value_t* mask,
                                          rocke_value_t* other,
                                          const rocke_type_t* dtype,
                                          int align);
void rocke_b_global_store(
    rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* idx, rocke_value_t* value, int align);
/* `align` 0 records the natural alignment of the access: its byte width when
 * that is a power of two, else the element width. A negative `align` or one
 * that is not a power of two is refused with ROCKE_ERR_VALUE and the Python
 * engine's text (see the error model above). The same holds for
 * rocke_b_global_store_vN and the _ex / _f16 forms of both. */
rocke_value_t* rocke_b_global_load_vN(rocke_ir_builder_t* b,
                                      rocke_value_t* ptr,
                                      rocke_value_t* idx,
                                      const rocke_type_t* dtype,
                                      int n,
                                      int align /* 0 => default */);
/* Like rocke_b_global_load_vN with options; opts == NULL means all defaults,
 * and the plain rocke_b_global_load_vN forwards here with NULL.
 * ROCKE_TEMPORAL_STREAMING records the `nontemporal=True` attr (lowered to
 * LLVM `!nontemporal`); on gfx942 / gfx950 the backend sets only `nt`, i.e.
 * ROCKE_CACHE_STREAM, NOT ROCKE_NON_TEMPORAL (which also sets SC0). Lowering a
 * streaming op for any other target fails with ROCKE_ERR_VALUE. An
 * out-of-range temporal_hint is refused with ROCKE_ERR_VALUE (see the error
 * model above). */
rocke_value_t* rocke_b_global_load_vN_ex(rocke_ir_builder_t* b,
                                         rocke_value_t* ptr,
                                         rocke_value_t* idx,
                                         const rocke_type_t* dtype,
                                         int n,
                                         int align,
                                         const rocke_mem_opts_t* opts);
rocke_value_t* rocke_b_global_load_vN_f16(
    rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* idx, int n, int align);

/* ----- vector ops ----- */
rocke_value_t* rocke_b_vector_add(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_sub(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_mul(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_and(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_or(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_shl(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_lshr(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_smax(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_smin(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t* rocke_b_vector_max(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c);
rocke_value_t*
    rocke_b_vector_fma(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, rocke_value_t* d);
rocke_value_t* rocke_b_vector_sum(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_vector_reduce_max(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_vector_splat(rocke_ir_builder_t* b, rocke_value_t* scalar, int n);
rocke_value_t* rocke_b_vector_select(rocke_ir_builder_t* b,
                                     rocke_value_t* mask,
                                     rocke_value_t* lhs,
                                     rocke_value_t* rhs);
rocke_value_t*
    rocke_b_vector_cmp(rocke_ir_builder_t* b, const char* pred, rocke_value_t* a, rocke_value_t* c);
rocke_value_t*
    rocke_b_vector_trunc(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);
rocke_value_t*
    rocke_b_vector_sext(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);

/* ----- LDS (shared memory) ----- */
void rocke_b_smem_store_f16(rocke_ir_builder_t* b,
                            rocke_value_t* smem,
                            rocke_value_t* const* indices,
                            int num_indices,
                            rocke_value_t* value);
/* rocke_b_smem_store_vN and rocke_b_smem_load_vN mirror IRBuilder.smem_store_vN
 * and IRBuilder.smem_load_vN (core/ir.py), including the alignment each access
 * claims and the index rule that follows from it. */
void rocke_b_smem_store_vN(rocke_ir_builder_t* b,
                           rocke_value_t* smem,
                           rocke_value_t* const* indices,
                           int num_indices,
                           rocke_value_t* value,
                           int n);
void rocke_b_smem_store_vN_f16(rocke_ir_builder_t* b,
                               rocke_value_t* smem,
                               rocke_value_t* const* indices,
                               int num_indices,
                               rocke_value_t* value,
                               int n);
rocke_value_t* rocke_b_smem_load_v4_f16(rocke_ir_builder_t* b,
                                        rocke_value_t* smem,
                                        rocke_value_t* row,
                                        rocke_value_t* col);
rocke_value_t* rocke_b_smem_load_vN(rocke_ir_builder_t* b,
                                    rocke_value_t* smem,
                                    rocke_value_t* const* indices,
                                    int num_indices,
                                    const rocke_type_t* dtype,
                                    int n);
rocke_value_t* rocke_b_smem_load_vN_f16(rocke_ir_builder_t* b,
                                        rocke_value_t* smem,
                                        rocke_value_t* const* indices,
                                        int num_indices,
                                        int n);

/* ----- target-neutral MMA ----- */
/* op_id is the atom identifier ("mfma_f32_16x16x16_f16", "wmma_...", ...).
 * extra carries scaled-MX scale operands (a_scale,b_scale) or is NULL/0. */
rocke_value_t* rocke_b_mma(rocke_ir_builder_t* b,
                           const char* op_id,
                           rocke_value_t* a,
                           rocke_value_t* bb,
                           rocke_value_t* c,
                           rocke_value_t* const* extra,
                           int num_extra);

/* ----- inline asm ----- */
/* Value-preserving optimization boundary for i1/i8/i16/i32/i64/bf16/f16/f32/
 * fp8e4m3/bf8e5m2. Packed FP4/FP6 and scale formats use integer storage/carriers.
 * Use the returned value; unused results may be eliminated. Empty tied
 * VGPR asm hides the producer from consumers without memory/thread ordering.
 * Predicates and byte storage bridge through i32. Pointers/vectors are rejected. Register moves
 * may still be required. */
rocke_value_t* rocke_b_optimization_barrier(rocke_ir_builder_t* b, rocke_value_t* value);

/* operands/result_types are explicit arrays; constraints/template are strings.
 * Returns the op (results accessible via op->results) since asm may be 0/1/N
 * results. */
rocke_op_t* rocke_b_inline_asm(rocke_ir_builder_t* b,
                               const char* asm_template,
                               const char* constraints,
                               rocke_value_t* const* operands,
                               int num_operands,
                               const rocke_type_t* const* result_types,
                               int num_results,
                               const rocke_inline_asm_opts_t* opts);
void rocke_b_s_delay_alu(rocke_ir_builder_t* b, int imm);
void rocke_b_s_wait_alu(rocke_ir_builder_t* b, int imm);
void rocke_b_s_clause(rocke_ir_builder_t* b, int imm);
void rocke_b_s_wait_xcnt(rocke_ir_builder_t* b, int imm);

/* ----- cross-lane / vector pack-extract ----- */
rocke_value_t* rocke_b_readfirstlane(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_lane_id(rocke_ir_builder_t* b);
rocke_value_t* rocke_b_vec_extract(rocke_ir_builder_t* b, rocke_value_t* v, int i);
rocke_value_t*
    rocke_b_vec_insert(rocke_ir_builder_t* b, rocke_value_t* v, rocke_value_t* scalar, int i);
rocke_value_t* rocke_b_vec_pack(rocke_ir_builder_t* b,
                                rocke_value_t* const* components,
                                int num_components,
                                const rocke_type_t* elem);
rocke_value_t* rocke_b_vec_concat(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* bb);
/* Freeze-poison base for a vector that will be fully overwritten by inserts
 * (never a zero substitute). Port of Python IRBuilder.undef_vec / the pinned
 * PR9710 vector.undef op. */
rocke_value_t* rocke_b_undef_vec(rocke_ir_builder_t* b, const rocke_type_t* elem, int n);

/* ----- ISA-named MMA wrappers (thin wrappers over rocke_b_mma; kept for parity
 * with the legacy Python helpers so emitters can call them by name). All take
 * (src0, src1, src2) and return <dst_frag_len x result_elem>. The scaled MX atom takes the
 * two extra E8M0 scale operands. */
rocke_value_t* rocke_b_mfma_f32_16x16x16_f16(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_16x16x32_f16(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_16x16x16_bf16(rocke_ir_builder_t* b,
                                              rocke_value_t* a,
                                              rocke_value_t* bb,
                                              rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_16x16x32_bf16(rocke_ir_builder_t* b,
                                              rocke_value_t* a,
                                              rocke_value_t* bb,
                                              rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_16x16x32_fp8(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_16x16x32_bf8(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_32x32x8_f16(rocke_ir_builder_t* b,
                                            rocke_value_t* a,
                                            rocke_value_t* bb,
                                            rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_32x32x8_bf16(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_32x32x16_f16(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_32x32x16_bf16(rocke_ir_builder_t* b,
                                              rocke_value_t* a,
                                              rocke_value_t* bb,
                                              rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_32x32x16_fp8(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_32x32x16_bf8(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_mfma_f32_4x4x4_f16(rocke_ir_builder_t* b,
                                          rocke_value_t* a,
                                          rocke_value_t* bb,
                                          rocke_value_t* c);
/* gfx950 unscaled 16x16x128 MFMA for fp8, bf8, fp6 and fp4. The instruction
 * applies no scale. The lowering passes literal 0 for both scale operands of the
 * f8f6f4 intrinsic, and the backend then selects the unscaled instruction
 * v_mfma_f32_16x16x128_f8f6f4. A loaded or computed 0 would mean the factor
 * 2^-127, so use the MX op when the scale is not a literal.
 *
 * a_format and b_format name the data type: "fp8e4m3", "bf8e5m2", "fp6e2m3",
 * "fp6e3m2" or "fp4e2m1". NULL means "fp8e4m3". They set the cbsz and blgp
 * format selectors.
 *
 * A and B must use the same format in this version. A call with different
 * formats records ROCKE_ERR_VALUE and returns NULL. The signature already has
 * both arguments, so a later change can allow mixed formats without changing it.
 *
 * a and bb hold 256 bits per lane for every format (an <8 x i32> or any type of
 * that width). fp8 and bf8 data fill all 8 dwords. fp6 data fills the low 6 and
 * fp4 data the low 4; the instruction ignores the remaining dwords. Any other
 * width, or an unknown format name, records ROCKE_ERR_VALUE and returns NULL. */
rocke_value_t* rocke_b_mfma_f32_16x16x128_fp4fp6fp8(rocke_ir_builder_t* b,
                                                    rocke_value_t* a,
                                                    rocke_value_t* bb,
                                                    rocke_value_t* c,
                                                    const char* a_format,
                                                    const char* b_format);
/* gfx950 16x16x128 MFMA with in-instruction E8M0 scales (the MX op), fp8e4m3
 * for A and B. Same as the _fmt variant with both formats NULL. */
rocke_value_t* rocke_b_mfma_f32_4x4x4_bf16(rocke_ir_builder_t* b,
                                           rocke_value_t* a,
                                           rocke_value_t* bb,
                                           rocke_value_t* c);
rocke_value_t* rocke_b_mfma_scale_f32_16x16x128_f8f6f4(rocke_ir_builder_t* b,
                                                       rocke_value_t* a,
                                                       rocke_value_t* bb,
                                                       rocke_value_t* c,
                                                       rocke_value_t* a_scale,
                                                       rocke_value_t* b_scale);
/* The MX op with a selectable data type for A and B. a_format and b_format name
 * the format: "fp8e4m3", "bf8e5m2", "fp6e2m3", "fp6e3m2" or "fp4e2m1". NULL
 * means "fp8e4m3". They set the cbsz and blgp format selectors.
 *
 * A and B must use the same format in this version. A call with different
 * formats records ROCKE_ERR_VALUE and returns NULL. The signature already has
 * both arguments, so a later change can allow mixed formats without changing it.
 *
 * a and bb hold 256 bits per lane for every format (an <8 x i32> or any type of
 * that width). fp8 and bf8 data fill all 8 dwords. fp6 data fills the low 6 and
 * fp4 data the low 4; the instruction ignores the remaining dwords. Any other
 * width, or an unknown format name, records ROCKE_ERR_VALUE and returns NULL.
 * The instruction multiplies by 2^(e - 127) for each scale byte e; e = 0 gives
 * 2^-127, not 1.0. If both scales are literal 0, the backend selects the
 * unscaled instruction instead. */
rocke_value_t* rocke_b_mfma_scale_f32_16x16x128_f8f6f4_fmt(rocke_ir_builder_t* b,
                                                           rocke_value_t* a,
                                                           rocke_value_t* bb,
                                                           rocke_value_t* c,
                                                           rocke_value_t* a_scale,
                                                           rocke_value_t* b_scale,
                                                           const char* a_format,
                                                           const char* b_format);
rocke_value_t* rocke_b_wmma_f32_16x16x16_f16(rocke_ir_builder_t* b,
                                             rocke_value_t* a,
                                             rocke_value_t* bb,
                                             rocke_value_t* c);
rocke_value_t* rocke_b_wmma_f32_16x16x16_bf16(rocke_ir_builder_t* b,
                                              rocke_value_t* a,
                                              rocke_value_t* bb,
                                              rocke_value_t* c);
rocke_value_t* rocke_b_wmma_gfx12_f32_16x16x16_f16(rocke_ir_builder_t* b,
                                                   rocke_value_t* a,
                                                   rocke_value_t* bb,
                                                   rocke_value_t* c);
rocke_value_t* rocke_b_wmma_gfx12_f32_16x16x16_bf16(rocke_ir_builder_t* b,
                                                    rocke_value_t* a,
                                                    rocke_value_t* bb,
                                                    rocke_value_t* c);

/* ----- multi-output inline asm (LLVM literal-struct return). Returns the op;
 * its results[] holds the N output Values in declaration order. */
rocke_op_t* rocke_b_inline_asm_multi(rocke_ir_builder_t* b,
                                     const char* asm_template,
                                     const char* constraints,
                                     rocke_value_t* const* operands,
                                     int num_operands,
                                     const rocke_type_t* const* result_types,
                                     int num_results,
                                     const rocke_inline_asm_opts_t* opts);

/* ----- register-fragment reshape (P13) ----- */
rocke_value_t* rocke_b_register_p_from_qk_c(rocke_ir_builder_t* b,
                                            rocke_value_t* qk_c,
                                            const rocke_type_t* target_dtype);

/* ----- distributed / cooperative epilogue stores ----- */
void rocke_b_smem_store_distributed(rocke_ir_builder_t* b,
                                    rocke_value_t* smem,
                                    const rocke_attr_map_t* layout_attrs,
                                    rocke_value_t* values);
void rocke_b_cooperative_global_store(rocke_ir_builder_t* b,
                                      rocke_value_t* ptr,
                                      rocke_value_t* addrs,
                                      rocke_value_t* values);

/* ----- uniform / wave-scalar helpers ----- */
rocke_value_t* rocke_b_pin_sgpr(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_to_sgpr_u32(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_wave_all(rocke_ir_builder_t* b, rocke_value_t* predicate);
rocke_value_t* rocke_b_wave_any(rocke_ir_builder_t* b, rocke_value_t* predicate);
rocke_value_t* rocke_b_wave_ballot(rocke_ir_builder_t* b, rocke_value_t* predicate);

/* ----- cross-lane permute / dpp ----- */
rocke_value_t* rocke_b_ds_bpermute(rocke_ir_builder_t* b, rocke_value_t* addr, rocke_value_t* data);
rocke_value_t*
    rocke_b_ds_bpermute_b64(rocke_ir_builder_t* b, rocke_value_t* addr, rocke_value_t* data);
rocke_value_t* rocke_b_ds_swizzle_xor(rocke_ir_builder_t* b, rocke_value_t* data, int xor_mask);
rocke_value_t* rocke_b_ds_swizzle(rocke_ir_builder_t* b, rocke_value_t* data, int offset);
rocke_value_t* rocke_b_mov_dpp8(rocke_ir_builder_t* b, rocke_value_t* data, int sel);
rocke_value_t* rocke_b_wave_reduce(rocke_ir_builder_t* b,
                                   rocke_value_t* v,
                                   const char* reduce_op,
                                   int strategy);
rocke_value_t* rocke_b_readlane(rocke_ir_builder_t* b, rocke_value_t* v, rocke_value_t* lane);
rocke_value_t* rocke_b_writelane(rocke_ir_builder_t* b,
                                 rocke_value_t* uniform_val,
                                 rocke_value_t* lane,
                                 rocke_value_t* passthrough);
rocke_value_t* rocke_b_permlane16(rocke_ir_builder_t* b,
                                  rocke_value_t* old,
                                  rocke_value_t* src0,
                                  rocke_value_t* src1,
                                  rocke_value_t* src2,
                                  bool fi,
                                  bool bound_ctrl);
/* quad_perm: each pN selects source lane 0..3 for destination lane N.
 * Wave-size-independent: the control word applies within every four-lane
 * group and four divides both 32 and 64, so a lane never addresses outside
 * its own quad; wave size changes only the number of quads. Requires
 * DPP-capable hardware (base DPP, so CDNA as well as RDNA). No lane
 * targeting -- the control is broadcast to every quad, row/bank masks
 * fixed at 15, 15 by the lowerers. */
rocke_value_t*
    rocke_b_quad_perm(rocke_ir_builder_t* b, rocke_value_t* data, int p0, int p1, int p2, int p3);
/* dpp_xor (tile.dpp_xor): lane i of each 16-lane row reads lane i ^ xor_mask
 * of the same row; xor_mask in 1..15, i32 data only. Low-level op behind
 * rocke_b_warp_shuffle_xor_dpp. The IR carries only the mask; the lowerers
 * pick the DPP control word per target (rocke_i_dpp_xor_ctrl): 0x160|mask
 * (row_xmask) on gfx11/gfx12/gfx1250; on gfx9 CDNA 1/2/3 -> quad_perm,
 * 7 -> row_half_mirror (lane i of each 8-lane half-row reads 7-i == i^7),
 * 8 -> row_ror:8, 15 -> row_mirror (lane i reads 15-i == i^15), and any
 * other mask fails to lower with ROCKE_ERR_VALUE. See IRBuilder.dpp_xor. */
rocke_value_t* rocke_b_dpp_xor(rocke_ir_builder_t* b, rocke_value_t* data, int xor_mask);
/* warp_shuffle_xor_dpp: the kernel-facing VALU XOR shuffle (CUDA
 * __shfl_xor_sync within a 16-lane row): lane l gets v from lane l ^ lane_xor,
 * lane_xor in 1..15, one rocke_b_dpp_xor (f32 bitcast through i32, as
 * rocke_b_warp_shuffle_xor). Per 16-lane row, never crosses a row; every lane
 * of the row must be active for a butterfly reduction. See
 * IRBuilder.warp_shuffle_xor_dpp for the mask -> instruction table. */
rocke_value_t* rocke_b_warp_shuffle_xor_dpp(rocke_ir_builder_t* b, rocke_value_t* v, int lane_xor);
rocke_value_t* rocke_b_permlane64(rocke_ir_builder_t* b, rocke_value_t* src);
rocke_value_t* rocke_b_alignbyte(rocke_ir_builder_t* b,
                                 rocke_value_t* a,
                                 rocke_value_t* bb,
                                 rocke_value_t* shift);
rocke_value_t* rocke_b_s_wqm(rocke_ir_builder_t* b, rocke_value_t* mask);
rocke_value_t* rocke_b_av_load_b128(rocke_ir_builder_t* b, rocke_value_t* ptr);
void rocke_b_av_store_b128(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* data);
rocke_value_t* rocke_b_s_alloc_vgpr(rocke_ir_builder_t* b, int count);
/* mov_dpp: exactly one of row_shr/row_shl must be >= 0 (the other < 0 = unset). */
rocke_value_t* rocke_b_mov_dpp(
    rocke_ir_builder_t* b, rocke_value_t* data, int row_shr, int row_shl, bool bound_ctrl);
/* permlane32_swap returns two values via out params (new_lo, new_hi). */
void rocke_b_permlane32_swap(rocke_ir_builder_t* b,
                             rocke_value_t* lo,
                             rocke_value_t* hi,
                             rocke_value_t** out_lo,
                             rocke_value_t** out_hi);
rocke_value_t* rocke_b_perm_b32(rocke_ir_builder_t* b,
                                rocke_value_t* src0,
                                rocke_value_t* src1,
                                rocke_value_t* sel);
rocke_value_t* rocke_b_permlanex16(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t*
    rocke_b_byte_perm(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* bb, int64_t sel);
rocke_value_t* rocke_b_warp_shuffle_xor(rocke_ir_builder_t* b, rocke_value_t* v, int lane_xor);

/* ----- transpose LDS reads ----- */
rocke_value_t* rocke_b_ds_read_tr16_b64(rocke_ir_builder_t* b,
                                        rocke_value_t* smem,
                                        rocke_value_t* const* indices,
                                        int num_indices,
                                        const rocke_type_t* dtype /* NULL=>f16 */);
rocke_value_t* rocke_b_ds_read_tr16_b128(rocke_ir_builder_t* b,
                                         rocke_value_t* smem,
                                         rocke_value_t* const* indices,
                                         int num_indices,
                                         const rocke_type_t* dtype /* NULL=>f16 */);
rocke_value_t* rocke_b_ds_read_tr_b8(rocke_ir_builder_t* b,
                                     rocke_value_t* smem,
                                     rocke_value_t* const* indices,
                                     int num_indices,
                                     const rocke_type_t* dtype /* NULL=>fp8e4m3 */);

/* ----- vector bitcast / packed f32->f16 conversion ----- */
/* Reinterpret a vector as another vector type of the same bit width; another
 * width (ValueError) or a pointer (TypeError) is refused before any op is built. */
rocke_value_t*
    rocke_b_vec_bitcast(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);
rocke_value_t* rocke_b_vec_trunc_f32_to_f16(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t* rocke_b_vec_trunc_f32_to_bf16(rocke_ir_builder_t* b, rocke_value_t* v);
rocke_value_t*
    rocke_b_vec_cast_f32_to(rocke_ir_builder_t* b, rocke_value_t* v, const rocke_type_t* target);

/* ----- LDS pointer arithmetic + async DRAM->LDS ----- */
rocke_value_t* rocke_b_smem_addr_of(rocke_ir_builder_t* b, rocke_value_t* smem);
rocke_value_t*
    rocke_b_smem_ptr_add(rocke_ir_builder_t* b, rocke_value_t* lds_addr, rocke_value_t* byte_off);

/* The i64 address of ptr[index] in global memory. The TDM descriptor carries a
 * raw 57-bit global address rather than a pointer, so the element GEP has to be
 * materialised as an integer. Mirrors ir.py global_addr_of. */
rocke_value_t*
    rocke_b_global_addr_of(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* index);
void rocke_b_async_buffer_load_lds_addr(rocke_ir_builder_t* b,
                                        rocke_value_t* rsrc,
                                        rocke_value_t* lds_addr,
                                        rocke_value_t* voffset,
                                        rocke_value_t* soffset,
                                        int dwords,
                                        int coherency);
void rocke_b_async_buffer_load_lds(rocke_ir_builder_t* b,
                                   rocke_value_t* rsrc,
                                   rocke_value_t* lds_ptr,
                                   rocke_value_t* voffset,
                                   rocke_value_t* soffset,
                                   int dwords,
                                   int coherency);
void rocke_b_buffer_load_lds_async(rocke_ir_builder_t* b,
                                   rocke_value_t* rsrc,
                                   rocke_value_t* lds_ptr,
                                   rocke_value_t* voffset,
                                   rocke_value_t* soffset,
                                   int dwords,
                                   int coherency);
void rocke_b_global_load_async_to_lds(rocke_ir_builder_t* b,
                                      rocke_value_t* src_ptr,
                                      rocke_value_t* src_index,
                                      rocke_value_t* lds_smem,
                                      rocke_value_t* const* lds_indices,
                                      int num_lds_indices,
                                      int width_bytes,
                                      int coherency,
                                      int offset_bytes);
void rocke_b_global_store_async_from_lds(rocke_ir_builder_t* b,
                                         rocke_value_t* dst_ptr,
                                         rocke_value_t* lds_ptr,
                                         int width_bytes,
                                         int offset_bytes,
                                         int cachepolicy);
rocke_value_t* rocke_b_global_load_tr16_b128(rocke_ir_builder_t* b,
                                             rocke_value_t* src_ptr,
                                             const rocke_type_t* dtype);
void rocke_b_tensor_load_to_lds(rocke_ir_builder_t* b,
                                rocke_value_t* d0,
                                rocke_value_t* d1,
                                rocke_value_t* d2,
                                rocke_value_t* d3,
                                rocke_value_t* d4,
                                int cachepolicy);
void rocke_b_tensor_store_from_lds(rocke_ir_builder_t* b,
                                   rocke_value_t* d0,
                                   rocke_value_t* d1,
                                   rocke_value_t* d2,
                                   rocke_value_t* d3,
                                   rocke_value_t* d4,
                                   int cachepolicy);
void rocke_b_global_load_lds(rocke_ir_builder_t* b,
                             rocke_value_t* src_ptr,
                             rocke_value_t* byte_off,
                             rocke_value_t* lds_addr,
                             int size_bytes,
                             int coherency);

/* ----- global pointer arithmetic + buffer resource descriptors ----- */
rocke_value_t*
    rocke_b_global_ptr_add(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* byte_off);
/* `ptr` moved by the i64 `byte_off` bytes, without inbounds: the result may
 * point outside the allocation (Python IRBuilder.global_ptr_offset). */
rocke_value_t*
    rocke_b_global_ptr_offset(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* byte_off);
/* 64-bit address of a global pointer (``ptrtoint``). */
rocke_value_t* rocke_b_global_ptr_to_i64(rocke_ir_builder_t* b, rocke_value_t* ptr);
rocke_value_t*
    rocke_b_buffer_rsrc(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* num_bytes);
rocke_value_t* rocke_b_buffer_load_vN_f16(rocke_ir_builder_t* b,
                                          rocke_value_t* rsrc,
                                          rocke_value_t* voffset,
                                          rocke_value_t* soffset,
                                          int dwords);
/* Dtype-generic vectorised buffer load (Python IRBuilder.buffer_load_vN):
 * `dtype` is any scalar whose width is whole bytes, and the `n` elements move
 * 1, 2, 4, 8 or 16 bytes together. Returns <n x dtype>; out-of-range bytes
 * read zero. A refused dtype or width sets ROCKE_ERR_VALUE with the Python
 * builder's text. */
rocke_value_t* rocke_b_buffer_load_vN(rocke_ir_builder_t* b,
                                      rocke_value_t* rsrc,
                                      rocke_value_t* voffset,
                                      rocke_value_t* soffset,
                                      const rocke_type_t* dtype,
                                      int n);
/* buffer_load_vN(..., aux=): cache-policy bits of a >= 8-byte load (0 = none). */
rocke_value_t* rocke_b_buffer_load_vN_aux(rocke_ir_builder_t* b,
                                          rocke_value_t* rsrc,
                                          rocke_value_t* voffset,
                                          rocke_value_t* soffset,
                                          const rocke_type_t* dtype,
                                          int n,
                                          int aux);
rocke_value_t* rocke_b_buffer_load_f16(rocke_ir_builder_t* b,
                                       rocke_value_t* rsrc,
                                       rocke_value_t* voffset,
                                       rocke_value_t* soffset);
/* Dtype-generic scalar buffer load (one element, out-of-range reads 0): f16 and
 * bf16 through the i16 intrinsic, f32 and i32 through the i32 one. Port of
 * Python IRBuilder.buffer_load (op tile.buffer_load, attr elem_type). */
rocke_value_t* rocke_b_buffer_load(rocke_ir_builder_t* b,
                                   rocke_value_t* rsrc,
                                   rocke_value_t* voffset,
                                   rocke_value_t* soffset,
                                   const rocke_type_t* dtype);
/* D16-form scalar half buffer load: raw.ptr.buffer.load.f16 returns `half`
 * directly (no i16 bitcast). Port of Python IRBuilder.buffer_load_f16_d16 /
 * the pinned PR9710 tile.buffer_load_f16_d16 op. */
rocke_value_t* rocke_b_buffer_load_f16_d16(rocke_ir_builder_t* b,
                                           rocke_value_t* rsrc,
                                           rocke_value_t* voffset,
                                           rocke_value_t* soffset);
void rocke_b_buffer_store_vN_f16(rocke_ir_builder_t* b,
                                 rocke_value_t* rsrc,
                                 rocke_value_t* voffset,
                                 rocke_value_t* soffset,
                                 rocke_value_t* value,
                                 int dwords);
void rocke_b_buffer_store_f16(rocke_ir_builder_t* b,
                              rocke_value_t* rsrc,
                              rocke_value_t* voffset,
                              rocke_value_t* soffset,
                              rocke_value_t* value);
rocke_value_t* rocke_b_buffer_load_bf16(rocke_ir_builder_t* b,
                                        rocke_value_t* rsrc,
                                        rocke_value_t* voffset,
                                        rocke_value_t* soffset);
rocke_value_t* rocke_b_buffer_load_vN_bf16(rocke_ir_builder_t* b,
                                           rocke_value_t* rsrc,
                                           rocke_value_t* voffset,
                                           rocke_value_t* soffset,
                                           int dwords);
void rocke_b_buffer_store_bf16(rocke_ir_builder_t* b,
                               rocke_value_t* rsrc,
                               rocke_value_t* voffset,
                               rocke_value_t* soffset,
                               rocke_value_t* value);
void rocke_b_buffer_store_vN_bf16(rocke_ir_builder_t* b,
                                  rocke_value_t* rsrc,
                                  rocke_value_t* voffset,
                                  rocke_value_t* soffset,
                                  rocke_value_t* value,
                                  int dwords);
/* The four f16/bf16 buffer stores above with the raw buffer store's aux
 * immediate `cachepolicy` (on gfx12: bits[0:2] = th, bits[3:4] = scope; 1 is
 * th:TH_STORE_NT). 0 records no attribute, i.e. the plain form. Port of the
 * Python keyword `cachepolicy=` of IRBuilder.buffer_store_{f16,bf16,vN_f16,
 * vN_bf16}. */
void rocke_b_buffer_store_vN_f16_ex(rocke_ir_builder_t* b,
                                    rocke_value_t* rsrc,
                                    rocke_value_t* voffset,
                                    rocke_value_t* soffset,
                                    rocke_value_t* value,
                                    int dwords,
                                    int cachepolicy);
void rocke_b_buffer_store_f16_ex(rocke_ir_builder_t* b,
                                 rocke_value_t* rsrc,
                                 rocke_value_t* voffset,
                                 rocke_value_t* soffset,
                                 rocke_value_t* value,
                                 int cachepolicy);
void rocke_b_buffer_store_bf16_ex(rocke_ir_builder_t* b,
                                  rocke_value_t* rsrc,
                                  rocke_value_t* voffset,
                                  rocke_value_t* soffset,
                                  rocke_value_t* value,
                                  int cachepolicy);
void rocke_b_buffer_store_vN_bf16_ex(rocke_ir_builder_t* b,
                                     rocke_value_t* rsrc,
                                     rocke_value_t* voffset,
                                     rocke_value_t* soffset,
                                     rocke_value_t* value,
                                     int dwords,
                                     int cachepolicy);
void rocke_b_buffer_store_f32(rocke_ir_builder_t* b,
                              rocke_value_t* rsrc,
                              rocke_value_t* voffset,
                              rocke_value_t* soffset,
                              rocke_value_t* value);
/* rocke.core.ir.CPOL_ATOMIC_CASCADE_DEV: gfx12+ atomic cache-policy immediate
 * for a device-scope cascade add, th = TH_ATOMIC_CASCADE (4), scope =
 * SCOPE_DEV (2) in bits [4:3]. gfx11 and gfx9 read the same bits as
 * glc/slc/dlc, so only gfx12 targets may carry it. */
#define ROCKE_CPOL_ATOMIC_CASCADE_DEV (4 | (2 << 3))
/* IRBuilder.buffer_atomic_fadd_f32: f32 atomic add through a buffer resource;
 * cachepolicy is the raw immediate (0..31; gfx12+: th bits [2:0], scope [4:3]).
 * Callers must guard invalid offsets (e.g. with scf_if) instead of steering
 * them out of range: unlike a buffer load, which reads 0 there, a buffer
 * atomic at the out-of-range sentinel offset faults on gfx1250. */
void rocke_b_buffer_atomic_fadd_f32(rocke_ir_builder_t* b,
                                    rocke_value_t* rsrc,
                                    rocke_value_t* voffset,
                                    rocke_value_t* soffset,
                                    rocke_value_t* value,
                                    int cachepolicy);
void rocke_b_buffer_store_vN_f32(rocke_ir_builder_t* b,
                                 rocke_value_t* rsrc,
                                 rocke_value_t* voffset,
                                 rocke_value_t* soffset,
                                 rocke_value_t* value,
                                 int n);
/* buffer_store_vN_f32(..., aux=): cache-policy bits (n >= 2; 0 = none). */
void rocke_b_buffer_store_vN_f32_aux(rocke_ir_builder_t* b,
                                     rocke_value_t* rsrc,
                                     rocke_value_t* voffset,
                                     rocke_value_t* soffset,
                                     rocke_value_t* value,
                                     int n,
                                     int aux);
/* Dtype-generic vectorised buffer store (Python IRBuilder.buffer_store_vN),
 * the store twin of rocke_b_buffer_load_vN: `value` is a vector of any scalar
 * whose width is whole bytes, 1, 2, 4, 8 or 16 bytes in all. Out-of-range
 * bytes are not written. A refused value sets ROCKE_ERR_VALUE with the Python
 * builder's text. */
void rocke_b_buffer_store_vN(rocke_ir_builder_t* b,
                             rocke_value_t* rsrc,
                             rocke_value_t* voffset,
                             rocke_value_t* soffset,
                             rocke_value_t* value);

/* ----- f32 LDS ops (cshuffle epilogue) ----- */
rocke_value_t* rocke_b_smem_alloc_f32(rocke_ir_builder_t* b,
                                      const int* shape,
                                      int rank,
                                      const char* name_hint);
void rocke_b_smem_store_vN_f32(rocke_ir_builder_t* b,
                               rocke_value_t* smem,
                               rocke_value_t* const* indices,
                               int num_indices,
                               rocke_value_t* value,
                               int n);
rocke_value_t* rocke_b_smem_load_vN_f32(rocke_ir_builder_t* b,
                                        rocke_value_t* smem,
                                        rocke_value_t* const* indices,
                                        int num_indices,
                                        int n);

/* ----- vectorised global stores + split-K atomics ----- */
void rocke_b_global_store_vN(rocke_ir_builder_t* b,
                             rocke_value_t* ptr,
                             rocke_value_t* idx,
                             rocke_value_t* value,
                             int n,
                             int align /* 0 => default */);
/* Like rocke_b_global_store_vN with options (NULL = all defaults); the plain
 * form forwards here with NULL. temporal_hint as for rocke_b_global_load_vN_ex
 * (gfx942 / gfx950: `nt` only; other targets fail at lowering). */
void rocke_b_global_store_vN_ex(rocke_ir_builder_t* b,
                                rocke_value_t* ptr,
                                rocke_value_t* idx,
                                rocke_value_t* value,
                                int n,
                                int align,
                                const rocke_mem_opts_t* opts);
void rocke_b_global_store_vN_f16(rocke_ir_builder_t* b,
                                 rocke_value_t* ptr,
                                 rocke_value_t* idx,
                                 rocke_value_t* value,
                                 int n,
                                 int align);
void rocke_b_global_atomic_add_f32(rocke_ir_builder_t* b,
                                   rocke_value_t* ptr,
                                   rocke_value_t* idx,
                                   rocke_value_t* value);
void rocke_b_store_f16(rocke_ir_builder_t* b,
                       rocke_value_t* ptr,
                       rocke_value_t* idx,
                       rocke_value_t* value);
rocke_value_t* rocke_b_zero_vec_f16(rocke_ir_builder_t* b, int n);

/* ----- barriers / scheduling ----- */
void rocke_b_sync(rocke_ir_builder_t* b);
void rocke_b_s_barrier_bare(rocke_ir_builder_t* b);
void rocke_b_sync_half_block(rocke_ir_builder_t* b, rocke_value_t* half_selector);
void rocke_b_sync_lds_only(rocke_ir_builder_t* b);
/* Python sync / sync_lds_only / s_barrier_bare(fence=mode): mode "compiler"
 * follows the barrier with a compiler memory barrier, "workgroup" also
 * brackets it with workgroup-scope release / acquire fences; NULL or "none" is
 * the plain op. Any other mode records ROCKE_ERR_VALUE. */
void rocke_b_sync_fence(rocke_ir_builder_t* b, const char* mode);
void rocke_b_sync_lds_only_fence(rocke_ir_builder_t* b, const char* mode);
void rocke_b_s_barrier_bare_fence(rocke_ir_builder_t* b, const char* mode);
/* s_waitcnt: pass -1 to leave a counter alone, 0 to fully drain. */
void rocke_b_s_waitcnt(rocke_ir_builder_t* b, int vmcnt, int lgkmcnt, int expcnt);
void rocke_b_s_wait_asynccnt(rocke_ir_builder_t* b, int n);
void rocke_b_s_wait_tensorcnt(rocke_ir_builder_t* b, int n);
void rocke_b_s_barrier_signal(rocke_ir_builder_t* b, uint32_t barrier_type);
void rocke_b_s_barrier_wait(rocke_ir_builder_t* b, int barrier_type);
void rocke_b_s_barrier_init(rocke_ir_builder_t* b,
                            rocke_value_t* barrier,
                            rocke_value_t* member_count);
void rocke_b_s_barrier_signal_var(rocke_ir_builder_t* b,
                                  rocke_value_t* barrier,
                                  rocke_value_t* member_count);
void rocke_b_s_barrier_join(rocke_ir_builder_t* b, rocke_value_t* barrier);
void rocke_b_s_wakeup_barrier(rocke_ir_builder_t* b, rocke_value_t* barrier);
void rocke_b_s_barrier_leave(rocke_ir_builder_t* b, int barrier_type);
void rocke_b_asyncmark(rocke_ir_builder_t* b);
void rocke_b_wait_asyncmark(rocke_ir_builder_t* b, int n);
void rocke_b_s_wait_event(rocke_ir_builder_t* b, int imm);
void rocke_b_s_prefetch_inst(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* length);

/* gfx1250 data prefetch. S_SETREG's SIMM16 packs id | offset<<6 | (size-1)<<11
 * (Python rocke.core.ir.hwreg). The MODE bit that enables scalar data
 * prefetch is taken from the CDNA5 ISA MODE register description; LLVM has no
 * symbolic name for it, so it cannot be cross-checked against the toolchain.
 * Must match rocke.core.ir.MODE_SCALAR_PREFETCH_EN_BIT. */
#define ROCKE_HW_REG_MODE 1
#define ROCKE_MODE_SCALAR_PREFETCH_EN_BIT 24
#define ROCKE_HWREG(id, offset, size) ((id) | ((offset) << 6) | (((size) - 1) << 11))
void rocke_b_s_setreg(rocke_ir_builder_t* b, int simm16, rocke_value_t* value);
void rocke_b_enable_scalar_prefetch(rocke_ir_builder_t* b);
void rocke_b_s_prefetch_data(rocke_ir_builder_t* b, rocke_value_t* ptr, rocke_value_t* length);
void rocke_b_s_buffer_prefetch_data(rocke_ir_builder_t* b,
                                    rocke_value_t* rsrc,
                                    rocke_value_t* length,
                                    int offset);
void rocke_b_global_prefetch(rocke_ir_builder_t* b, rocke_value_t* ptr, int cachepolicy);
void rocke_b_flat_prefetch(rocke_ir_builder_t* b, rocke_value_t* ptr, int cachepolicy);
/* gfx1250 cluster barrier: cluster-scope release fence, s.cluster.barrier,
 * cluster-scope acquire fence. */
void rocke_b_cluster_barrier(rocke_ir_builder_t* b);
/* gfx1250 cluster multicast loads. mask (i32, wave-uniform) selects the
 * receiving workgroups by cluster flat id (M0[15:0]). cluster_load returns i32
 * (4 bytes), vec<i32x2> (8) or vec<i32x4> (16). */
rocke_value_t* rocke_b_cluster_load(rocke_ir_builder_t* b,
                                    rocke_value_t* ptr,
                                    rocke_value_t* mask,
                                    int width_bytes,
                                    int cachepolicy);
void rocke_b_cluster_load_async_to_lds(rocke_ir_builder_t* b,
                                       rocke_value_t* src_ptr,
                                       rocke_value_t* lds_ptr,
                                       rocke_value_t* mask,
                                       int width_bytes,
                                       int offset_bytes,
                                       int cachepolicy);
/* gfx1250 TDM LDS padding: the descriptor's pad_interval is 3 bits and
 * pad_amount 7 bits, both counted in dwords. Must match
 * rocke.core.ir.TDM_PAD_INTERVAL_MAX / TDM_PAD_AMOUNT_MAX. */
#define ROCKE_TDM_PAD_INTERVAL_MAX 7
#define ROCKE_TDM_PAD_AMOUNT_MAX 127
/* Encode an LDS row pad -- pad_bytes of gap after every interval_bytes of
 * payload -- as rocke_b_tdm_descriptor_2d's pad_interval / pad_amount (mirrors
 * rocke.core.ir.encode_tdm_padding). Returns 1, or 0 with the Python
 * ValueError text in `reason` (when non-NULL) for a pad the fields cannot
 * express. */
int rocke_encode_tdm_padding(int64_t interval_bytes,
                             int64_t pad_bytes,
                             int* out_pad_interval,
                             int* out_pad_amount,
                             char* reason,
                             size_t reason_cap);
/* Build the five D# groups for a rank-2 TDM tile transfer (mirrors
 * IRBuilder.tdm_descriptor_2d). ``global_ptr`` is a global pointer or the i64
 * address of one (rocke_b_global_addr_of). ``pad_interval`` < 0 disables LDS
 * padding.
 * Writes out[0..4] (out[2] == out[3], both the zero v4i32) and returns 1, or
 * sets the builder error and returns 0. */
int rocke_b_tdm_descriptor_2d(rocke_ir_builder_t* b,
                              rocke_value_t* global_ptr,
                              rocke_value_t* lds_addr,
                              int elem_bytes,
                              rocke_value_t* tensor_dim0,
                              rocke_value_t* tensor_dim1,
                              rocke_value_t* row_stride,
                              int tile_dim0,
                              int tile_dim1,
                              int workgroup_mask,
                              int pad_interval,
                              int pad_amount,
                              rocke_value_t* out[5]);
void rocke_b_s_setprio(rocke_ir_builder_t* b, int level);
/* Abort the kernel (Python IRBuilder.trap): llvm.trap, which the backend emits
 * as s_trap 2 or, on some processors, as its simulated trap. Which processors,
 * and what a taken trap does on each host, is stated in the tile.trap section
 * of dsl_docs/reference/op_vocabulary.md. A taken trap does not let the process
 * carry on, so it is a last resort. */
void rocke_b_trap(rocke_ir_builder_t* b);
/* Python IRBuilder.iglp_opt. Level 1 needs ROCm 7.11 or newer, the 10.x
 * releases included: see known issue 8 in
 * dsl_docs/architecture/gfx_support_audit.md. */
void rocke_b_iglp_opt(rocke_ir_builder_t* b, int level);
void rocke_b_sched_barrier(rocke_ir_builder_t* b, int mask);
void rocke_b_sched_group_barrier(rocke_ir_builder_t* b, int mask, int count, int group);

/* ----- compile-time loops (Python static_for / unroll are pure host control
 * flow; in C the caller simply writes a C for-loop calling the body. No IR op is
 * emitted, so no builder entry point is needed. Documented here for parity.) */

/* ----- control flow ----- */
rocke_for_t rocke_b_scf_for(rocke_ir_builder_t* b,
                            rocke_value_t* lo,
                            rocke_value_t* hi,
                            rocke_value_t* step,
                            const char* iv_name /* NULL=>"k0" */);
rocke_for_t rocke_b_scf_for_iter(rocke_ir_builder_t* b,
                                 rocke_value_t* lo,
                                 rocke_value_t* hi,
                                 rocke_value_t* step,
                                 const rocke_iter_arg_t* iter_args,
                                 int num_iter_args,
                                 const char* iv_name /* NULL=>"k0" */,
                                 bool unroll,
                                 bool elide_trailing_barrier);
/* An scf.yield belongs directly in an scf.for body or in a branch of an
 * scf.if_else with results; the verifier and the lowerings refuse one anywhere
 * else (the kernel body, an scf.if, an scf.if_else without results). */
void rocke_b_scf_yield(rocke_ir_builder_t* b, rocke_value_t* const* values, int num_values);
rocke_if_t rocke_b_scf_if(rocke_ir_builder_t* b, rocke_value_t* cond);
/* scf.if_else: both then and else converge at the same join block.
 * Use rocke_b_region_enter/leave to emit into then_region then else_region.
 * Neither region holds an scf.yield, directly or in an scf.if within it: the
 * verifier and the lowerings refuse one. */
rocke_if_else_t rocke_b_scf_if_else(rocke_ir_builder_t* b, rocke_value_t* cond);
/* scf.if_else that yields one value per type in `result_types` (Python
 * scf_if_else(cond, result_types)): each region ends in rocke_b_scf_yield of
 * values of those types, and the op's results (handle.op->results) are the
 * values of the branch that ran. The verifier and the lowerings refuse a region
 * that does not end that way. */
rocke_if_else_t rocke_b_scf_if_else_results(rocke_ir_builder_t* b,
                                            rocke_value_t* cond,
                                            const rocke_type_t* const* result_types,
                                            int num_results);
void rocke_b_ret(rocke_ir_builder_t* b);

/* ---- tile.exec_* (wavelet exec-mask split, MFMA path) ----
 * These emit AMDGPU exec-mask manipulation instructions:
 *   exec_and_saveexec: s_and_saveexec_b64 dst, mask  -> dst = old exec (i64)
 *   exec_xor:          s_xor_b64 dst, exec, saved    -> dst = compl (i64)
 *   exec_or_saveexec:  s_or_saveexec_b64 dst, compl  -> dst = old exec (i64)
 *   exec_or:           s_or_b64 exec, exec, saved    -> void (restore exec) */
rocke_value_t* rocke_b_exec_and_saveexec(rocke_ir_builder_t* b, rocke_value_t* mask);
rocke_value_t* rocke_b_exec_xor(rocke_ir_builder_t* b, rocke_value_t* saved);
rocke_value_t* rocke_b_exec_or_saveexec(rocke_ir_builder_t* b, rocke_value_t* compl_v);
void rocke_b_exec_or(rocke_ir_builder_t* b, rocke_value_t* saved);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_IR_H */
