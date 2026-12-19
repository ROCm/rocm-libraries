// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// C++ twin of platform/python/rocke/instances/gfx1250/qwen3_token_embedding.py; keep byte-identical with the Python builder (checked by the parity emitter and the bridge tests).

#include "rocke/arch_target.h"
#include "rocke/instance_qwen3_token_embedding.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "rocke/error.hpp"
#include "rocke/helper_helper_rocke.helpers.spec.h"
#include "rocke/ir_internal.h"
#include "rocke_py.hpp"
#include "rocke_py_adapters.hpp"

namespace
{

/* py: __post_init__ (qwen3_token_embedding.py:58) */
void py_Qwen3TokenEmbeddingSpec___post_init__(const rocke_qwen3_token_embedding_spec_t* self)
{
    if(!(py::eq(self->dtype, "fp16") || py::eq(self->dtype, "f16") || py::eq(self->dtype, "bf16")))
    {
        throw ckc::ValueError(std::string("dtype must be fp16/bf16"));
    }
    if(!(self->vec == 1 || self->vec == 2 || self->vec == 4 || self->vec == 8))
    {
        throw ckc::ValueError(std::string("vec must be 1/2/4/8"));
    }
    if((self->hidden <= 0) || (py::mod(self->hidden, self->vec) != 0))
    {
        throw ckc::ValueError(std::string("hidden must be a positive multiple of vec"));
    }
}

/* py: kernel_name (qwen3_token_embedding.py:66) */
std::string py_Qwen3TokenEmbeddingSpec_kernel_name(const rocke_qwen3_token_embedding_spec_t* self)
{
    std::string e_2 = std::string("h") + py::str(self->hidden);
    std::string e_3 = std::string("v") + py::str(self->vec);
    std::vector<std::string> parts_1;
    parts_1.push_back(e_2);
    parts_1.push_back(std::string(self->dtype));
    parts_1.push_back(e_3);
    std::vector<const char*> cstrs_4;
    for(const auto& s_ : parts_1)
        cstrs_4.push_back(s_.c_str());
    /* Hand-edited: the generated fixed 1024-byte buffer refused a name Python
     * builds (any length). The buffer is sized from its inputs (the name, the
     * parts and a separator each). */
    size_t cap_5 = (self->name != nullptr ? strlen(self->name) : 0) + 8;
    for(const auto& s_ : parts_1)
        cap_5 += s_.size() + 1;
    std::vector<char> buf_5(cap_5, '\0');
    [[maybe_unused]] const rocke_status_t ok_6 = rocke_kernel_name_join(self->name,
                                                                        cstrs_4.data(),
                                                                        (int)py::len(parts_1),
                                                                        nullptr,
                                                                        nullptr,
                                                                        0,
                                                                        buf_5.data(),
                                                                        buf_5.size(),
                                                                        nullptr);
    if(ok_6 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_5.data());
}

/* py: qwen3_token_embedding_grid (qwen3_token_embedding.py:74) */
std::array<int64_t, 3> py_qwen3_token_embedding_grid(int num_tokens,
                                                     const rocke_qwen3_token_embedding_spec_t* spec)
{
    int64_t vpr = py::floordiv(spec->hidden, spec->vec);
    int64_t total = (num_tokens * vpr);
    int64_t gx = py::floordiv(((total + spec->block_size) - 1), spec->block_size);
    return std::array<int64_t, 3>{gx, 1, 1};
}

/* py: _dtype_ir (qwen3_token_embedding.py:30) */
const rocke_type_t* py__dtype_ir(const char* dtype)
{
    if(py::eq(dtype, "fp16") || py::eq(dtype, "f16"))
    {
        return rocke_f16();
    }
    if(py::eq(dtype, "bf16"))
    {
        return rocke_bf16();
    }
    throw ckc::ValueError(std::string("unsupported dtype ") + py::repr(dtype)
                          + " (expected fp16/bf16)");
}

/* py: _require_supported (qwen3_token_embedding.py:38) */
std::tuple<bool, const char*> py__require_supported(const char* arch)
{
    try
    {
        py_adapt::arch_target(arch);
    }
    catch(const ckc::KeyError& e)
    {
        return std::tuple<bool, const char*>{false, py::keep(e.message())};
    }
    return std::tuple<bool, const char*>{true, "supported"};
}

/* py: build_qwen3_token_embedding (qwen3_token_embedding.py:97) */
rocke_kernel_def_t*
    py_build_qwen3_token_embedding(rocke_ir_builder_t* b,
                                   const rocke_qwen3_token_embedding_spec_t* spec,
                                   const char* arch,
                                   const rocke_qwen3_token_embedding_build_opts_t* ext)
{
    std::tuple<bool, const char*> require_supported_1 = py__require_supported(arch);
    bool ok = std::get<0>(require_supported_1);
    const char* reason = std::get<1>(require_supported_1);
    if(!ok)
    {
        throw ckc::NotImplError(py::str(reason));
    }
    const rocke_type_t* dt = py__dtype_ir(spec->dtype);
    int H = spec->hidden;
    int vec = spec->vec;
    int64_t vpr = py::floordiv(H, vec);
    int bs = spec->block_size;
    int64_t align = (vec * 2);
    /* Hand-edited: the binding's Python-converted inputs (see the header): a
     * kernel name Python formatted from values the struct cannot hold, and the
     * max_workgroup_size attribute as Python records it (raw block_size). */
    std::string kernel_name_3 = (ext != nullptr && ext->kernel_name != nullptr)
                                    ? std::string(ext->kernel_name)
                                    : py_Qwen3TokenEmbeddingSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_3).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    {
        rocke_attr_map_t* attrs_ = &rocke_ir_builder_kernel(b)->attrs;
        switch(ext != nullptr ? ext->block_attr_kind : ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_INT)
        {
        case ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_BOOL:
            rocke_attr_set_bool(b, attrs_, "max_workgroup_size", ext->block_attr_bool);
            break;
        case ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_FLOAT:
            rocke_attr_set_float(b, attrs_, "max_workgroup_size", ext->block_attr_float);
            break;
        case ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_STR:
            rocke_attr_set_str(b, attrs_, "max_workgroup_size", ext->block_attr_str);
            break;
        default:
            rocke_attr_set_int(b, attrs_, "max_workgroup_size", bs);
            break;
        }
    }
    rocke_param_opts_t opts_4{};
    opts_4.noalias = true;
    opts_4.noalias_set = true;
    opts_4.readonly = true;
    opts_4.readonly_set = true;
    opts_4.align = 16;
    opts_4.align_set = true;
    rocke_value_t* input_ids
        = rocke_b_param(b, "input_ids", rocke_ptr_type(b, rocke_i32(), "global"), &opts_4);
    rocke_param_opts_t opts_6{};
    opts_6.noalias = true;
    opts_6.noalias_set = true;
    opts_6.readonly = true;
    opts_6.readonly_set = true;
    opts_6.align = 16;
    opts_6.align_set = true;
    rocke_value_t* table = rocke_b_param(b, "table", rocke_ptr_type(b, dt, "global"), &opts_6);
    rocke_param_opts_t opts_8{};
    opts_8.noalias = true;
    opts_8.noalias_set = true;
    opts_8.writeonly = true;
    opts_8.writeonly_set = true;
    opts_8.align = 16;
    opts_8.align_set = true;
    rocke_value_t* out = rocke_b_param(b, "out", rocke_ptr_type(b, dt, "global"), &opts_8);
    rocke_param_opts_t opts_10 = {};
    rocke_value_t* num_tokens = rocke_b_param(b, "num_tokens", rocke_i32(), &opts_10);
    rocke_value_t* c_vpr = rocke_b_const_i32(b, vpr);
    rocke_value_t* c_vec = rocke_b_const_i32(b, vec);
    rocke_value_t* c_H = rocke_b_const_i32(b, H);
    rocke_value_t* block_id_x_15 = rocke_b_block_id_x(b);
    rocke_value_t* const_i32_16 = rocke_b_const_i32(b, bs);
    rocke_value_t* mul_17 = rocke_b_mul(b, block_id_x_15, const_i32_16);
    rocke_value_t* thread_id_x_18 = rocke_b_thread_id_x(b);
    rocke_value_t* tid = rocke_b_add(b, mul_17, thread_id_x_18);
    rocke_value_t* total = rocke_b_mul(b, num_tokens, c_vpr);
    rocke_value_t* cmp_lt_21 = rocke_b_cmp_lt(b, tid, total);
    rocke_if_t if_22 = rocke_b_scf_if(b, cmp_lt_21);
    rocke_b_region_enter(b, if_22.then_region);
    {
        rocke_value_t* token = rocke_b_div(b, tid, c_vpr);
        rocke_value_t* vcol = rocke_b_mod(b, tid, c_vpr);
        rocke_value_t* col = rocke_b_mul(b, vcol, c_vec);
        rocke_value_t* tok_id = rocke_b_global_load_i32(b, input_ids, token, 4);
        rocke_value_t* mul_27 = rocke_b_mul(b, tok_id, c_H);
        rocke_value_t* src = rocke_b_add(b, mul_27, col);
        rocke_value_t* mul_29 = rocke_b_mul(b, token, c_H);
        rocke_value_t* dst = rocke_b_add(b, mul_29, col);
        rocke_value_t* v = rocke_b_global_load_vN(b, table, src, dt, vec, (int)align);
        rocke_b_global_store_vN(b, out, dst, v, vec, (int)align);
    }
    rocke_b_region_leave(b);
    /* An op the builder refused (its sticky error) is no kernel: the entry
     * returns NULL, as the header says, not a half-built kernel. */
    return rocke_ir_builder_ok(b) ? rocke_ir_builder_kernel(b) : nullptr;
}

} // namespace

namespace
{

/* Hand-added guard of the C entries below (the translated bodies read the spec
 * and its dtype through plain pointers). A NULL spec is refused; a NULL dtype is
 * Python's None, which is in none of the three dtype names, so it is the
 * validator's own refusal. A NULL name is Python's None as well and is valid
 * (kernel_name_join drops it). */
void require_spec(const rocke_qwen3_token_embedding_spec_t* spec)
{
    if(spec == nullptr)
        throw ckc::ValueError(std::string("NULL spec"));
    if(spec->dtype == nullptr)
        throw ckc::ValueError(std::string("dtype must be fp16/bf16"));
}

} // namespace

/* Hand-added entry (no Python function of this name is exported): the arch
 * check of build_qwen3_token_embedding,
 *
 *   ok, reason = _require_supported(arch)
 *   if not ok: raise NotImplementedError(reason)
 *
 * with the reason in a caller-owned buffer. The builder's own error record
 * is a fixed ROCKE_ERR_MSG_CAP field and would cut the unknown-arch reason
 * (289 chars), so a caller that needs the whole text (the parity emitter,
 * the Python binding) asks here first. NULL arch is the Python default. */
bool rocke_qwen3_token_embedding_arch_supported(const char* arch, char* reason, size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        const char* gfx = arch != nullptr ? arch : "gfx1250";
        if(rocke_arch_target_from_gfx(gfx) == nullptr)
        {
            /* The message embeds the arch string twice repr-escaped, so it is
             * formatted into storage sized from it. */
            std::vector<char> why(rocke_unknown_arch_reason_cap(gfx), '\0');
            rocke_set_unknown_arch_reason(why.data(), why.size(), gfx);
            throw ckc::NotImplError(std::string(why.data()));
        }
        return true;
    });
}

bool rocke_qwen3_token_embedding_spec_validate(const rocke_qwen3_token_embedding_spec_t* self,
                                               char* reason,
                                               size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        require_spec(self);
        py_Qwen3TokenEmbeddingSpec___post_init__(self);
        return true;
    });
}

rocke_status_t rocke_qwen3_token_embedding_spec_kernel_name(
    const rocke_qwen3_token_embedding_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(out, out_cap, [&]() -> std::string {
        require_spec(self);
        return py_Qwen3TokenEmbeddingSpec_kernel_name(self);
    });
}

bool rocke_qwen3_token_embedding_grid(int num_tokens,
                                      const rocke_qwen3_token_embedding_spec_t* spec,
                                      int* out)
{
    /* Hand-edited: Python's grid raises ZeroDivisionError for a zero vec or
     * block_size and returns arbitrary-size ints. A NULL argument, a raise and a
     * component beyond a C int are refused (false), never wrapped. */
    if(spec == nullptr || out == nullptr)
        return false;
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        const auto res_ = py_qwen3_token_embedding_grid(num_tokens, spec);
        for(int i = 0; i < 3; ++i)
            if(res_[(size_t)i] < INT_MIN || res_[(size_t)i] > INT_MAX)
                return false;
        for(int i = 0; i < 3; ++i)
            out[i] = (int)res_[(size_t)i];
        return true;
    });
}

rocke_kernel_def_t* rocke_build_qwen3_token_embedding_new(
    rocke_ir_builder_t* b, const rocke_qwen3_token_embedding_spec_t* spec, const char* arch)
{
    return rocke_build_qwen3_token_embedding_ex(b, spec, arch, nullptr);
}

/* Hand-added entry: rocke_build_qwen3_token_embedding_new with the Python-converted
 * inputs of `opts` (see the header). */
rocke_kernel_def_t*
    rocke_build_qwen3_token_embedding_ex(rocke_ir_builder_t* b,
                                         const rocke_qwen3_token_embedding_spec_t* spec,
                                         const char* arch,
                                         const rocke_qwen3_token_embedding_build_opts_t* opts)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        require_spec(spec);
        py_Qwen3TokenEmbeddingSpec___post_init__(spec);
        return py_build_qwen3_token_embedding(b, spec, arch != nullptr ? arch : "gfx1250", opts);
    });
}

rocke_qwen3_token_embedding_spec_t rocke_qwen3_token_embedding_spec_default(void)
{
    rocke_qwen3_token_embedding_spec_t s;
    memset(&s, 0, sizeof(s));
    s.hidden = 2048;
    s.dtype = "bf16";
    s.vec = 8;
    s.block_size = 256;
    s.name = "rocke_gfx1250_qwen3_token_embedding";
    return s;
}
