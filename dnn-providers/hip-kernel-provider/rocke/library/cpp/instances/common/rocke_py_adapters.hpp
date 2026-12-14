// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * rocke_py_adapters.hpp -- adapters between Python helper shapes and their C
 * twins, for C++ translated from any rocKE kernel-builder package
 * (tr/adapters.py lists them). Adapters that need one package's own headers
 * live in that package's rocke_py_adapters_<package>.hpp, which includes this.
 *
 * PRIVATE: support for translated sources in this directory; not installed,
 * not API; EXPERIMENTAL. Part of the prelude of tools/translator: tr.regen
 * copies it next to the sources that use it and never over an existing copy.
 */
#ifndef ROCKE_ROCKE_PY_ADAPTERS_HPP
#define ROCKE_ROCKE_PY_ADAPTERS_HPP

#include <array>
#include <exception>
#include <new>
#include <vector>

#include "rocke/arch_target.h"
#include "rocke/arena.h"
#include "rocke/error.hpp"
#include "rocke/helper_rocke.helpers.atoms.h"
#include "rocke/helper_rocke.helpers.grid.h"
#include "rocke/helper_rocke.helpers.io.h"
#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/ir.h"
#include "rocke/ir_internal.h"

#include "rocke_py.hpp"
#include <string.h>

namespace py_adapt
{

inline const char* c_str(const char* s)
{
    return s;
}
inline const char* c_str(const std::string& s)
{
    return s.c_str();
}

/* IRBuilder(name) on a builder the C caller owns. kernel_entry() initialises it
 * with a placeholder when a check raises before this runs, so the caller can
 * always read the error and free the builder. */
inline thread_local bool g_builder_ready = false;

inline void init_builder(rocke_ir_builder_t* b, const char* name)
{
    /* Mark the builder live BEFORE init: a failed init may already hold its arena
     * and the sticky error, so kernel_entry's error path must reuse and report on
     * it, not re-init it (which would clear the storage without freeing the arena;
     * the caller frees the builder). */
    g_builder_ready = true;
    if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        throw ckc::OOMError("builder init failed");
}

template <class Fn>
rocke_kernel_def_t* kernel_entry(rocke_ir_builder_t* b, Fn&& fn) noexcept
{
    if(b == nullptr)
        return nullptr;
    g_builder_ready = false;
    auto record_err = [&](rocke_status_t code, const char* msg) noexcept {
        if(!g_builder_ready)
        {
            if(rocke_ir_builder_init(b, "rocke_invalid_spec") != ROCKE_OK)
                return;
            g_builder_ready = true;
        }
        rocke_i_set_err_msg(b, code, msg ? msg : "internal error");
    };
    try
    {
        return fn();
    }
    catch(const ckc::Error& e)
    {
        record_err(e.code(), e.what());
        return nullptr;
    }
    catch(const std::bad_alloc&)
    {
        record_err(ROCKE_ERR_OOM, "out of memory");
        return nullptr;
    }
    catch(const std::exception& e)
    {
        record_err(ROCKE_ERR_VALUE, e.what());
        return nullptr;
    }
    catch(...)
    {
        record_err(ROCKE_ERR_VALUE, "unknown C++ exception");
        return nullptr;
    }
}

template <class R, class Fn>
R no_throw(R fail, Fn&& fn) noexcept
{
    try
    {
        return fn();
    }
    catch(...)
    {
        return fail;
    }
}

/* A scratch arena for a C helper that formats its result strings into one
 * (validate_io's reject reason), freed at the end of the caller's scope. Copy
 * those strings out before then. Python has no arena: a failed init is the
 * MemoryError Python would raise. */
struct scratch_arena
{
    rocke_arena_t a{};
    scratch_arena()
    {
        if(rocke_arena_init(&a, 4096) != 0)
            throw ckc::OOMError("out of memory");
    }
    ~scratch_arena()
    {
        rocke_arena_destroy(&a);
    }
    scratch_arena(const scratch_arena&) = delete;
    scratch_arena& operator=(const scratch_arena&) = delete;
};

/* ArchTarget.from_gfx(gfx): KeyError for an unknown target. Its message is
 * Python's str(e) ("\"unknown gfx target '<gfx>'; known: [...]. ...\""), so a
 * translated `except KeyError as e: ... str(e)` reports the Python text. */
inline const rocke_arch_target_t* arch_target(const char* gfx)
{
    const rocke_arch_target_t* t = rocke_arch_target_from_gfx(gfx);
    if(t == nullptr)
    {
        char why[4096];
        rocke_set_unknown_arch_reason(why, sizeof why, gfx);
        throw ckc::KeyError(why);
    }
    return t;
}

/* [(name, init), ...] of scf_for_iter; names stay owned by the caller's list. */
template <class L>
std::vector<rocke_iter_arg_t> iter_args(const L& l)
{
    std::vector<rocke_iter_arg_t> out;
    for(const auto& t : l)
    {
        rocke_iter_arg_t a;
        a.name = c_str(std::get<0>(t));
        a.init = std::get<1>(t);
        out.push_back(a);
    }
    return out;
}

/* **attrs of IRBuilder.param: NULL when empty, as the C API expects. */
inline const rocke_param_opts_t* param_opts(const py::attrs& a, rocke_param_opts_t* o)
{
    if(a.kv.empty())
        return nullptr;
    for(const auto& kv : a.kv)
    {
        if(kv.first == "readonly")
        {
            o->readonly = kv.second != 0;
            o->readonly_set = true;
        }
        else if(kv.first == "noalias")
        {
            o->noalias = kv.second != 0;
            o->noalias_set = true;
        }
        else if(kv.first == "writeonly")
        {
            o->writeonly = kv.second != 0;
            o->writeonly_set = true;
        }
        else if(kv.first == "align")
            o->align = (int)kv.second;
        else
            throw ckc::ValueError("unknown param attribute " + kv.first);
    }
    return o;
}

/* Host entries that report a Python raise as a return value plus a reason text. */
template <class R, class Fn>
R with_reason(char* reason, size_t cap, R fail, Fn&& fn) noexcept
{
    auto write_reason = [&](const char* msg) noexcept {
        if(reason != nullptr && cap > 0)
        {
            const char* text = msg ? msg : "internal error";
            strncpy(reason, text, cap - 1);
            reason[cap - 1] = '\0';
        }
    };
    try
    {
        return fn();
    }
    catch(const ckc::Error& e)
    {
        write_reason(e.what());
        return fail;
    }
    catch(const std::bad_alloc&)
    {
        write_reason("out of memory");
        return fail;
    }
    catch(const std::exception& e)
    {
        write_reason(e.what());
        return fail;
    }
    catch(...)
    {
        write_reason("unknown C++ exception");
        return fail;
    }
}

/* Entries that take the builder: a Python raise is recorded on the builder
 * (its sticky error) and the entry returns fail. */
template <class R, class Fn>
R on_builder(rocke_ir_builder_t* b, R fail, Fn&& fn) noexcept
{
    if(b == nullptr)
        return fail;
    try
    {
        return fn();
    }
    catch(const ckc::Error& e)
    {
        rocke_i_set_err_msg(b, e.code(), e.what());
        return fail;
    }
    catch(const std::bad_alloc&)
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_OOM, "out of memory");
        return fail;
    }
    catch(const std::exception& e)
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, e.what() ? e.what() : "internal error");
        return fail;
    }
    catch(...)
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, "unknown C++ exception");
        return fail;
    }
}

/* A malloc'd string the caller of an owned list frees (see own_str). The tag lets
 * own_out tell these apart from BORROWED elements (arena values, py::keep
 * strings), which it must never free. */
struct owned_cstr
{
    const char* p;
    operator const char*() const
    {
        return p;
    }
};

/* A returned list the caller owns: *out = malloc'd copy of get(x) for each x,
 * *n_out = its length; free(*out) when done. If get() throws part-way, the array
 * is freed and *out is left untouched (published only once every element exists).
 * Elements are borrowed and left alone, except those get() returns as owned_cstr
 * (own_str): the ones already built are freed too. */
template <class T, class S, class Get>
void own_out(const S& r, T** out, Get get)
{
    using Elem = std::remove_cv_t<std::remove_reference_t<decltype(get(*r.begin()))>>;
    struct Guard
    {
        T* arr;
        size_t n = 0;
        ~Guard()
        {
            if(arr == nullptr)
                return;
            if constexpr(std::is_same<Elem, owned_cstr>::value)
                for(size_t k = 0; k < n; ++k)
                    free((void*)arr[k]);
            free(arr);
        }
    } g{(T*)malloc(sizeof(T) * (r.size() ? r.size() : 1))};
    if(g.arr == nullptr)
        throw ckc::OOMError("out of memory");
    for(const auto& x : r)
    {
        g.arr[g.n] = (T)get(x);
        ++g.n;
    }
    *out = g.arr;
    g.arr = nullptr;
}

/* A C helper that reports a Python raise through an err record {code, msg}:
 * throw it here, after the call, as the same exception. */
template <class E>
void check_err_void(const E& e)
{
    if(e.code != ROCKE_OK)
        ckc::raise_status(e.code, e.msg);
}

template <class R, class E>
R check_err(R r, const E& e)
{
    check_err_void(e);
    return r;
}

/* Host entries that return a Python str through (out, out_cap). */
template <class Fn>
rocke_status_t str_out(char* out, size_t cap, Fn&& fn) noexcept
{
    auto clear_out = [&]() noexcept {
        if(out != nullptr && cap > 0)
            out[0] = '\0';
    };
    try
    {
        const std::string s = fn();
        if(out == nullptr || s.size() + 1 > cap)
        {
            clear_out();
            return ROCKE_ERR_VALUE;
        }
        memcpy(out, s.c_str(), s.size() + 1);
        return ROCKE_OK;
    }
    catch(const ckc::Error& e)
    {
        clear_out();
        return e.code();
    }
    catch(const std::bad_alloc&)
    {
        clear_out();
        return ROCKE_ERR_OOM;
    }
    catch(...)
    {
        clear_out();
        return ROCKE_ERR_VALUE;
    }
}

/* MmaOp.c_layout(): NotImplementedError when the op has no verified C lane map. */
inline const rocke_layout_map_t* c_layout(const rocke_mma_op_t* op)
{
    if(op == nullptr || op->srcs[2].layout == nullptr || op->srcs[2].layout->fn == nullptr)
        throw ckc::NotImplError(std::string("no verified C lane map for ")
                                + (op && op->op_id ? op->op_id : "(null)"));
    return op->srcs[2].layout;
}

/* MmaOp.a_layout() / b_layout(): NotImplementedError when the op has no verified C lane map. */
inline const rocke_layout_map_t* layout_of(const rocke_mma_op_t* op, const rocke_layout_map_t* m)
{
    if(m == nullptr || m->fn == nullptr)
        throw ckc::NotImplError(std::string("no verified C lane map for ")
                                + (op && op->op_id ? op->op_id : "(null)"));
    return m;
}

/* ArchTarget.has_mfma / has_wmma: an atom of that family in the catalog. */
inline bool arch_has_family(const rocke_arch_target_t* t, const char* family)
{
    for(int i = 0; i < t->mma.num_ops; ++i)
    {
        const char* f = rocke_arch_mma_op_id_family(t->mma.ops[i].op_id);
        if(f != nullptr && strcmp(f, family) == 0)
            return true;
    }
    return false;
}

/* U2 host twins of platform emitters (designs/host_clones.md): the IR twin runs
 * on a scratch builder, and the values it returns are folded with the host
 * builder's own methods, ops(name, a, c) (name: the IRBuilder method). */
struct host_scratch
{
    rocke_ir_builder_t b;
    host_scratch()
    {
        if(rocke_ir_builder_init(&b, "rocke_host_fold") != ROCKE_OK)
            throw ckc::OOMError("scratch builder init failed");
    }
    ~host_scratch()
    {
        rocke_ir_builder_free(&b);
    }
    host_scratch(const host_scratch&) = delete;
    host_scratch& operator=(const host_scratch&) = delete;
};

template <class Ops>
int64_t host_fold(const rocke_value_t* v, Ops&& ops)
{
    if(v == nullptr || v->op == nullptr)
        throw ckc::ValueError("host fold: not an integer program of the inputs");
    const rocke_op_t* op = v->op;
    if(op->opcode == ROCKE_OP_ARITH_CONSTANT)
    {
        int64_t x = 0;
        if(!rocke_attr_get_int(&op->attrs, "value", &x))
            throw ckc::ValueError("host fold: a constant with no integer value");
        return ops("const_i32", x, 0);
    }
    const char* name = nullptr;
    switch(op->opcode)
    {
    case ROCKE_OP_ARITH_ADD:
        name = "add";
        break;
    case ROCKE_OP_ARITH_SUB:
        name = "sub";
        break;
    case ROCKE_OP_ARITH_MUL:
        name = "mul";
        break;
    case ROCKE_OP_ARITH_DIV:
        name = "div";
        break;
    case ROCKE_OP_ARITH_MOD:
        name = "mod";
        break;
    case ROCKE_OP_ARITH_XOR:
        name = "xor";
        break;
    case ROCKE_OP_ARITH_SHL:
        name = "shl";
        break;
    case ROCKE_OP_ARITH_LSHR:
        name = "lshr";
        break;
    case ROCKE_OP_ARITH_AND:
        name = "land";
        break;
    case ROCKE_OP_ARITH_OR:
        name = "lor";
        break;
    case ROCKE_OP_ARITH_SMAX:
        name = "smax";
        break;
    case ROCKE_OP_ARITH_SMIN:
        name = "smin";
        break;
    default:
        break;
    }
    if(name == nullptr || op->num_operands != 2)
        throw ckc::ValueError("host fold: an op the host builder does not fold");
    const int64_t a = host_fold(op->operands[0], ops);
    const int64_t c = host_fold(op->operands[1], ops);
    return ops(name, a, c);
}

/* == of two int | Value: both ints and equal, or the same Value */
/* the platform's IntOrValue (rocke_int_or_value_t) as a package's int | Value
 * union: the caller names IV (rocke_<prefix>_iv_t), so this header needs
 * neither header */
template <class IV, class P>
IV iv_of(const P& p)
{
    IV x{};
    x.v = p.is_value ? p.v : nullptr;
    x.i = p.is_value ? 0 : p.i;
    return x;
}

/* an int | Value used as an IR operand: Python raises on an int */
template <class IV>
rocke_value_t* iv_value(const IV& x)
{
    if(x.v == nullptr)
        throw ckc::TypeError("an int where an IR value is needed");
    return x.v;
}

/* an int | Value used as a host int: Python fails on a Value there */
template <class IV>
int64_t iv_int_of(const IV& x)
{
    if(x.v != nullptr)
        throw ckc::TypeError("an IR value where an int is needed");
    return x.i;
}

template <
    class
    IV> /* a package's int | Value union: a template, so this header needs no package header */
bool iv_eq(const IV& a, const IV& b)
{
    return a.v == b.v && (a.v != nullptr || a.i == b.i);
}

/* MmaCatalog.enumerate(family=, a_dtype=, b_dtype=, c_dtype=, m=, n=): the
 * matching atoms in catalog order; m / n < 0 is Python's None. */
inline std::vector<const rocke_mma_op_t*> mma_enumerate(const rocke_mma_catalog_t* cat,
                                                        const char* family,
                                                        const char* a_dtype,
                                                        const char* b_dtype,
                                                        const char* c_dtype,
                                                        int64_t m,
                                                        int64_t n)
{
    const int count = rocke_mma_catalog_enumerate(
        cat, family, a_dtype, b_dtype, c_dtype, (int)m, (int)n, nullptr, 0);
    std::vector<const rocke_mma_op_t*> out((size_t)(count > 0 ? count : 0));
    if(count > 0)
        rocke_mma_catalog_enumerate(
            cat, family, a_dtype, b_dtype, c_dtype, (int)m, (int)n, out.data(), count);
    return out;
}

/* A C entry that took the builder failed: its sticky error, as an exception */
[[noreturn]] inline void raise_builder(rocke_ir_builder_t* b)
{
    const char* m = rocke_ir_builder_error(b);
    ckc::raise_status(rocke_ir_builder_status(b) != ROCKE_OK ? rocke_ir_builder_status(b)
                                                             : ROCKE_ERR_VALUE,
                      m ? m : "builder error");
}

/* A string of an owned list: a malloc'd copy the caller frees. Tagged owned_cstr
 * (converts to const char*) so own_out frees it if a later element throws. */
inline owned_cstr own_str(const std::string& s)
{
    char* p = (char*)malloc(s.size() + 1);
    if(p == nullptr)
        throw ckc::OOMError("out of memory");
    memcpy(p, s.c_str(), s.size() + 1);
    return owned_cstr{p};
}

inline owned_cstr own_str(const char* s)
{
    return own_str(std::string(s ? s : ""));
}

/* IRBuilder.inline_asm_multi(..., result_name_hint=): the C entry has no
 * name hint, so the tile.inline_asm op is built here with the same attrs. */
inline std::vector<rocke_value_t*>
    inline_asm_multi(rocke_ir_builder_t* b,
                     const char* tmpl,
                     const char* constraints,
                     const std::vector<rocke_value_t*>& operands,
                     const std::vector<const rocke_type_t*>& result_types,
                     bool sideeffect,
                     bool convergent,
                     const char* name_hint)
{
    rocke_attr_map_t attrs = rocke_i_attrs(b);
    rocke_attr_set_str(b, &attrs, "template", tmpl);
    rocke_attr_set_str(b, &attrs, "constraints", constraints);
    rocke_attr_set_bool(b, &attrs, "sideeffect", sideeffect);
    rocke_attr_set_bool(b, &attrs, "convergent", convergent);
    rocke_op_t* op = rocke_b_op(b,
                                ROCKE_OP_TILE_INLINE_ASM,
                                const_cast<rocke_value_t**>(operands.data()),
                                (int)operands.size(),
                                const_cast<const rocke_type_t**>(result_types.data()),
                                (int)result_types.size(),
                                &attrs,
                                NULL,
                                0,
                                name_hint,
                                NULL);
    if(op == NULL || !rocke_ir_builder_ok(b))
        raise_builder(b);
    return std::vector<rocke_value_t*>(op->results, op->results + op->num_results);
}

/* MfmaAtom factory function pointer (constant dicts holding MfmaAtom.<factory>). */
using mfma_atom_fn_t = const rocke_mfma_atom_t* (*)();

/* MfmaAtom.lane_to_output(b, lane, i) -> (row, col). */
inline std::array<rocke_value_t*, 2> mfma_lane_to_output(const rocke_mfma_atom_t* atom,
                                                         rocke_ir_builder_t* b,
                                                         rocke_value_t* lane,
                                                         int64_t i)
{
    rocke_value_t* row = nullptr;
    rocke_value_t* col = nullptr;
    rocke_mfma_atom_lane_to_output(b, atom, lane, (int)i, &row, &col);
    if(!rocke_ir_builder_ok(b))
        raise_builder(b);
    return {row, col};
}

/* MfmaAtom.zero_acc(b) -> <c_per_lane x dtype_out> zero vector. */
inline rocke_value_t* mfma_zero_acc(const rocke_mfma_atom_t* atom, rocke_ir_builder_t* b)
{
    const rocke_type_t* dt = rocke_dtype_to_ir_type(atom->dtype_out);
    if(dt == nullptr)
        throw ckc::ValueError(std::string("unknown accumulator dtype: ") + atom->dtype_out);
    rocke_value_t* v = rocke_b_zero_vec(b, dt, atom->c_per_lane);
    if(v == NULL || !rocke_ir_builder_ok(b))
        raise_builder(b);
    return v;
}

/* MfmaAtom.emit(b, a, bb, c) -> b.mma(self.name, a, bb, c). */
inline rocke_value_t* mfma_emit(const rocke_mfma_atom_t* atom,
                                rocke_ir_builder_t* b,
                                rocke_value_t* a,
                                rocke_value_t* bb,
                                rocke_value_t* c)
{
    rocke_value_t* v = rocke_b_mma(b, atom->name, a, bb, c, nullptr, 0);
    if(v == NULL || !rocke_ir_builder_ok(b))
        raise_builder(b);
    return v;
}
/* IRBuilder.warp_shuffle_xor_quad(v, xor_mask): quad_perm for xor_mask 1 or 2. */
inline rocke_value_t*
    warp_shuffle_xor_quad(rocke_ir_builder_t* b, rocke_value_t* v, int64_t xor_mask)
{
    int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    if(xor_mask == 1)
    {
        p0 = 1;
        p1 = 0;
        p2 = 3;
        p3 = 2;
    }
    else if(xor_mask == 2)
    {
        p0 = 2;
        p1 = 3;
        p2 = 0;
        p3 = 1;
    }
    else
    {
        throw ckc::ValueError("warp_shuffle_xor_quad supports xor_mask 1 or 2, got "
                              + std::to_string(xor_mask));
    }
    rocke_value_t* res = nullptr;
    if(v != nullptr && v->type == rocke_f32())
    {
        rocke_value_t* bits = rocke_b_bitcast(b, v, rocke_i32());
        rocke_value_t* perm = rocke_b_quad_perm(b, bits, p0, p1, p2, p3);
        res = rocke_b_bitcast(b, perm, rocke_f32());
    }
    else if(v != nullptr && v->type == rocke_i32())
    {
        res = rocke_b_quad_perm(b, v, p0, p1, p2, p3);
    }
    else
    {
        throw ckc::ValueError("warp_shuffle_xor_quad: unsupported type");
    }
    if(res == NULL || !rocke_ir_builder_ok(b))
        raise_builder(b);
    return res;
}

/* rocke.helpers.io.load_vec_as_f32(b, ptr, idx, *, dtype, n, temporal_hint=DEFAULT) */
inline std::vector<rocke_value_t*> load_vec_as_f32(rocke_ir_builder_t* b,
                                                   rocke_value_t* ptr,
                                                   rocke_value_t* idx,
                                                   const char* dtype,
                                                   int64_t n,
                                                   rocke_temporal_hint_t hint
                                                   = ROCKE_TEMPORAL_DEFAULT)
{
    if(n <= 0 || n > 64)
        throw ckc::ValueError("load_vec_as_f32: unsupported n " + std::to_string(n));
    std::vector<rocke_value_t*> out((size_t)n, nullptr);
    int ok = 0;
    if(hint == ROCKE_TEMPORAL_DEFAULT)
    {
        ok = rocke_b_load_vec_as_f32(b, ptr, idx, dtype, (int)n, out.data());
    }
    else
    {
        rocke_mem_opts_t opts = ROCKE_MEM_OPTS_INIT;
        opts.temporal_hint = hint;
        ok = rocke_b_load_vec_as_f32_ex(b, ptr, idx, dtype, (int)n, out.data(), &opts);
    }
    if(!ok || !rocke_ir_builder_ok(b))
        raise_builder(b);
    return out;
}

/* rocke.helpers.io.store_vec(b, ptr, idx, value, *, n, temporal_hint=DEFAULT) */
inline void store_vec(rocke_ir_builder_t* b,
                      rocke_value_t* ptr,
                      rocke_value_t* idx,
                      rocke_value_t* value,
                      int64_t n,
                      rocke_temporal_hint_t hint = ROCKE_TEMPORAL_DEFAULT)
{
    if(hint == ROCKE_TEMPORAL_DEFAULT)
    {
        rocke_b_store_vec(b, ptr, idx, value, (int)n);
    }
    else
    {
        rocke_mem_opts_t opts = ROCKE_MEM_OPTS_INIT;
        opts.temporal_hint = hint;
        rocke_b_store_vec_ex(b, ptr, idx, value, (int)n, &opts);
    }
    if(!rocke_ir_builder_ok(b))
        raise_builder(b);
}

/* rocke.helpers.io.pack_f32_to(b, scalars_f32, *, dtype) */
inline rocke_value_t* pack_f32_to(rocke_ir_builder_t* b,
                                  const std::vector<rocke_value_t*>& scalars,
                                  const char* dtype)
{
    rocke_value_t* v = rocke_b_pack_f32_to(b, scalars.data(), (int)scalars.size(), dtype);
    if(v == NULL || !rocke_ir_builder_ok(b))
        raise_builder(b);
    return v;
}

/* rocke.helpers.spec.ceil_div_grid(*dims) -> (gx, gy, gz) in int64_t. */
inline std::array<int64_t, 3> ceil_div_grid(const std::vector<std::array<int64_t, 2>>& dims)
{
    if(dims.empty() || dims.size() > 3)
        throw ckc::ValueError("ceil_div_grid expects 1..3 (total, tile) pairs");
    std::array<int64_t, 3> out = {1, 1, 1};
    for(size_t i = 0; i < dims.size(); ++i)
    {
        const int64_t total = dims[i][0];
        const int64_t tile = dims[i][1];
        if(tile <= 0)
            throw ckc::ValueError("ceil_div_grid: tile must be positive");
        out[i] = py::ceil_div(total, tile);
    }
    return out;
}

/* rocke.helpers.spec.bool_flag_reason(name, value): in C++, bool is always bool. */
inline std::optional<std::string> bool_flag_reason(const char*, bool)
{
    return std::nullopt;
}

/* rocke.helpers.spec.kernel_name_join(prefix, *parts, flags={...}) */
inline std::string kernel_name_join(const char* prefix,
                                    const std::vector<std::string>& parts,
                                    const py::dict<std::string, bool>& flags)
{
    if(prefix == nullptr)
        throw ckc::ValueError("kernel_name_join: prefix is null");
    std::vector<const char*> p_ptrs;
    p_ptrs.reserve(parts.size());
    for(const auto& s : parts)
        p_ptrs.push_back(s.c_str());
    std::vector<const char*> f_names;
    std::vector<int> f_on;
    f_names.reserve(flags.size());
    f_on.reserve(flags.size());
    for(const auto& kv : flags.items())
    {
        f_names.push_back(kv.first.c_str());
        f_on.push_back(kv.second ? 1 : 0);
    }
    size_t cap = 1024;
    for(int attempt = 0; attempt < 8; ++attempt)
    {
        std::string buf(cap, '\0');
        size_t len = 0;
        rocke_status_t st = rocke_kernel_name_join(prefix,
                                                   p_ptrs.empty() ? nullptr : p_ptrs.data(),
                                                   p_ptrs.size(),
                                                   f_names.empty() ? nullptr : f_names.data(),
                                                   f_on.empty() ? nullptr : f_on.data(),
                                                   f_names.size(),
                                                   buf.data(),
                                                   buf.size(),
                                                   &len);
        if(st == ROCKE_OK)
        {
            buf.resize(len);
            return buf;
        }
        cap *= 2;
    }
    throw ckc::ValueError("kernel_name_join failed");
}

} // namespace py_adapt

#endif /* ROCKE_ROCKE_PY_ADAPTERS_HPP */
