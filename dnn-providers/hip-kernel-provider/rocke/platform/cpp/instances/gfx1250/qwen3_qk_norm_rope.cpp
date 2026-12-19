// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// C++ twin of platform/python/rocke/instances/gfx1250/qwen3_qk_norm_rope.py; keep byte-identical with the Python builder (checked by the parity emitter and the bridge tests).

#include "rocke/instance_qwen3_qk_norm_rope.h"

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

/* py: __post_init__ (qwen3_qk_norm_rope.py:83) */
void py_Qwen3QkNormRopeSpec___post_init__(const rocke_qwen3_qk_norm_rope_spec_t* self)
{
    if(!(py::eq(self->dtype, "fp16") || py::eq(self->dtype, "f16") || py::eq(self->dtype, "bf16")))
    {
        throw ckc::ValueError(std::string("dtype must be fp16/bf16"));
    }
    if((self->head_dim <= 0) || (py::mod(self->head_dim, 2) != 0))
    {
        throw ckc::ValueError(std::string("head_dim must be positive and even"));
    }
    if(self->num_heads <= 0)
    {
        throw ckc::ValueError(std::string("num_heads must be positive"));
    }
    if(!(py::eq(self->rope_layout, "half") || py::eq(self->rope_layout, "interleaved")))
    {
        throw ckc::ValueError(std::string("rope_layout must be 'half' or 'interleaved'"));
    }
}

/* py: kernel_name (qwen3_qk_norm_rope.py:93) */
std::string py_Qwen3QkNormRopeSpec_kernel_name(const rocke_qwen3_qk_norm_rope_spec_t* self)
{
    std::string e_2 = std::string("h") + py::str(self->num_heads);
    std::string e_3 = std::string("d") + py::str(self->head_dim);
    std::vector<std::string> parts_1;
    parts_1.push_back(e_2);
    parts_1.push_back(e_3);
    parts_1.push_back(std::string(self->dtype));
    parts_1.push_back(std::string(self->rope_layout));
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

/* py: _pair (qwen3_qk_norm_rope.py:104) */
std::array<int64_t, 2> py_Qwen3QkNormRopeSpec__pair(const rocke_qwen3_qk_norm_rope_spec_t* self,
                                                    int64_t i)
{
    if(py::eq(self->rope_layout, "interleaved"))
    {
        return std::array<int64_t, 2>{(2 * i), ((2 * i) + 1)};
    }
    return std::array<int64_t, 2>{i, (i + py::floordiv(self->head_dim, 2))};
}

/* py: qwen3_qk_norm_rope_grid (qwen3_qk_norm_rope.py:110) */
std::array<int64_t, 3> py_qwen3_qk_norm_rope_grid(int num_tokens,
                                                  const rocke_qwen3_qk_norm_rope_spec_t* spec)
{
    int64_t total = ((int64_t)num_tokens * spec->num_heads);
    int64_t gx = py::floordiv(((total + spec->block_size) - 1), spec->block_size);
    return std::array<int64_t, 3>{gx, 1, 1};
}

/* py: _dtype_ir (qwen3_qk_norm_rope.py:43) */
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

/* py: _require_supported (qwen3_qk_norm_rope.py:51) */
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

/* py: build_qwen3_qk_norm_rope (qwen3_qk_norm_rope.py:135) */
rocke_kernel_def_t*
    py_build_qwen3_qk_norm_rope(rocke_ir_builder_t* b,
                                const rocke_qwen3_qk_norm_rope_spec_t* spec,
                                const char* arch,
                                const char* kernel_name,
                                const rocke_qwen3_qk_norm_rope_block_attr_t* block_attr)
{
    std::tuple<bool, const char*> require_supported_1 = py__require_supported(arch);
    bool ok = std::get<0>(require_supported_1);
    const char* reason = std::get<1>(require_supported_1);
    if(!ok)
    {
        throw ckc::NotImplError(py::str(reason));
    }
    const rocke_type_t* dt = py__dtype_ir(spec->dtype);
    int H = spec->head_dim;
    int64_t half = py::floordiv(H, 2);
    int nh = spec->num_heads;
    int bs = spec->block_size;
    std::string kernel_name_3 = kernel_name != nullptr ? std::string(kernel_name)
                                                       : py_Qwen3QkNormRopeSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_3).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    /* Hand-edited: Python stores block_size itself (a bool, float, str or int)
     * as the attribute; a typed attribute reproduces how its serializer
     * encodes that object. */
    if(block_attr == nullptr)
        rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", bs);
    else
        switch(block_attr->kind)
        {
        case ROCKE_QWEN3_QK_NORM_ROPE_ATTR_BOOL:
            rocke_attr_set_bool(
                b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", block_attr->i != 0);
            break;
        case ROCKE_QWEN3_QK_NORM_ROPE_ATTR_FLOAT:
            rocke_attr_set_float(
                b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", block_attr->f);
            break;
        case ROCKE_QWEN3_QK_NORM_ROPE_ATTR_STR:
            rocke_attr_set_str(
                b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", block_attr->s);
            break;
        default:
            rocke_attr_set_int(
                b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", block_attr->i);
            break;
        }
    rocke_param_opts_t opts_4{};
    opts_4.noalias = true;
    opts_4.noalias_set = true;
    opts_4.readonly = true;
    opts_4.readonly_set = true;
    opts_4.align = 16;
    opts_4.align_set = true;
    rocke_value_t* x_in = rocke_b_param(b, "x_in", rocke_ptr_type(b, dt, "global"), &opts_4);
    rocke_param_opts_t opts_6{};
    opts_6.noalias = true;
    opts_6.noalias_set = true;
    opts_6.readonly = true;
    opts_6.readonly_set = true;
    opts_6.align = 16;
    opts_6.align_set = true;
    rocke_value_t* weight
        = rocke_b_param(b, "weight", rocke_ptr_type(b, rocke_f32(), "global"), &opts_6);
    rocke_param_opts_t opts_8{};
    opts_8.noalias = true;
    opts_8.noalias_set = true;
    opts_8.readonly = true;
    opts_8.readonly_set = true;
    opts_8.align = 16;
    opts_8.align_set = true;
    rocke_value_t* cos = rocke_b_param(b, "cos", rocke_ptr_type(b, rocke_f32(), "global"), &opts_8);
    rocke_param_opts_t opts_10{};
    opts_10.noalias = true;
    opts_10.noalias_set = true;
    opts_10.readonly = true;
    opts_10.readonly_set = true;
    opts_10.align = 16;
    opts_10.align_set = true;
    rocke_value_t* sin
        = rocke_b_param(b, "sin", rocke_ptr_type(b, rocke_f32(), "global"), &opts_10);
    rocke_param_opts_t opts_12{};
    opts_12.noalias = true;
    opts_12.noalias_set = true;
    opts_12.readonly = true;
    opts_12.readonly_set = true;
    opts_12.align = 16;
    opts_12.align_set = true;
    rocke_value_t* positions
        = rocke_b_param(b, "positions", rocke_ptr_type(b, rocke_i32(), "global"), &opts_12);
    rocke_param_opts_t opts_14{};
    opts_14.noalias = true;
    opts_14.noalias_set = true;
    opts_14.writeonly = true;
    opts_14.writeonly_set = true;
    opts_14.align = 16;
    opts_14.align_set = true;
    rocke_value_t* x_out = rocke_b_param(b, "x_out", rocke_ptr_type(b, dt, "global"), &opts_14);
    rocke_param_opts_t opts_16 = {};
    rocke_value_t* num_tokens = rocke_b_param(b, "num_tokens", rocke_i32(), &opts_16);
    rocke_value_t* c_nh = rocke_b_const_i32(b, nh);
    rocke_value_t* c_H = rocke_b_const_i32(b, H);
    rocke_value_t* inv_H = rocke_b_const_f32(b, py::truediv(1.0, (double)H));
    rocke_value_t* c_eps = rocke_b_const_f32(b, spec->eps);
    rocke_value_t* c_half = rocke_b_const_i32(b, half);
    rocke_value_t* block_id_x_23 = rocke_b_block_id_x(b);
    rocke_value_t* const_i32_24 = rocke_b_const_i32(b, bs);
    rocke_value_t* mul_25 = rocke_b_mul(b, block_id_x_23, const_i32_24);
    rocke_value_t* thread_id_x_26 = rocke_b_thread_id_x(b);
    rocke_value_t* tid = rocke_b_add(b, mul_25, thread_id_x_26);
    rocke_value_t* total = rocke_b_mul(b, num_tokens, c_nh);
    rocke_value_t* cmp_lt_29 = rocke_b_cmp_lt(b, tid, total);
    rocke_if_t if_30 = rocke_b_scf_if(b, cmp_lt_29);
    rocke_b_region_enter(b, if_30.then_region);
    {
        rocke_value_t* token = rocke_b_div(b, tid, c_nh);
        rocke_value_t* row_base = rocke_b_mul(b, tid, c_H);
        rocke_value_t* pos = rocke_b_global_load_i32(b, positions, token, 4);
        std::vector<rocke_value_t*> xs;
        rocke_value_t* ss = rocke_b_const_f32(b, 0.0);
        int64_t d{};
        for(int64_t d_35 : py::range(H))
        {
            d = d_35;
            rocke_value_t* const_i32_36 = rocke_b_const_i32(b, d);
            rocke_value_t* add_37 = rocke_b_add(b, row_base, const_i32_36);
            rocke_value_t* global_load_38 = rocke_b_global_load(b, x_in, add_37, dt, 2);
            rocke_value_t* xd = rocke_b_cast_to_f32(b, global_load_38);
            xs.push_back(xd);
            rocke_value_t* fmul_40 = rocke_b_fmul(b, xd, xd);
            ss = rocke_b_fadd(b, ss, fmul_40);
        }
        rocke_value_t* fmul_42 = rocke_b_fmul(b, ss, inv_H);
        rocke_value_t* fadd_43 = rocke_b_fadd(b, fmul_42, c_eps);
        rocke_value_t* inv = rocke_b_rsqrt(b, fadd_43);
        std::vector<rocke_value_t*> xn;
        for(int64_t d_45 : py::range(H))
        {
            d = d_45;
            rocke_value_t* const_i32_46 = rocke_b_const_i32(b, d);
            rocke_value_t* wd = rocke_b_global_load_f32(b, weight, const_i32_46, 4);
            rocke_value_t* fmul_48 = rocke_b_fmul(b, py::at(xs, d), inv);
            rocke_value_t* fmul_49 = rocke_b_fmul(b, fmul_48, wd);
            xn.push_back(fmul_49);
        }
        std::vector<rocke_value_t*> out = py::retype<std::vector<rocke_value_t*>>(
            std::vector<std::nullptr_t>((size_t)std::max<int64_t>(0, H), nullptr));
        rocke_value_t* trig_base = rocke_b_mul(b, pos, c_half);
        for(int64_t i : py::range(half))
        {
            std::array<int64_t, 2> pair_51 = py_Qwen3QkNormRopeSpec__pair(spec, i);
            int64_t lo_i = pair_51[0];
            int64_t hi_i = pair_51[1];
            rocke_value_t* const_i32_52 = rocke_b_const_i32(b, i);
            rocke_value_t* add_53 = rocke_b_add(b, trig_base, const_i32_52);
            rocke_value_t* c = rocke_b_global_load_f32(b, cos, add_53, 4);
            rocke_value_t* const_i32_55 = rocke_b_const_i32(b, i);
            rocke_value_t* add_56 = rocke_b_add(b, trig_base, const_i32_55);
            rocke_value_t* s = rocke_b_global_load_f32(b, sin, add_56, 4);
            rocke_value_t* lo = py::at(xn, lo_i);
            rocke_value_t* hi = py::at(xn, hi_i);
            rocke_value_t* fmul_58 = rocke_b_fmul(b, lo, c);
            rocke_value_t* fmul_59 = rocke_b_fmul(b, hi, s);
            rocke_value_t* fsub_60 = rocke_b_fsub(b, fmul_58, fmul_59);
            py::at(out, lo_i) = fsub_60;
            rocke_value_t* fmul_61 = rocke_b_fmul(b, lo, s);
            rocke_value_t* fmul_62 = rocke_b_fmul(b, hi, c);
            rocke_value_t* fadd_63 = rocke_b_fadd(b, fmul_61, fmul_62);
            py::at(out, hi_i) = fadd_63;
        }
        for(int64_t d_64 : py::range(H))
        {
            d = d_64;
            rocke_value_t* const_i32_65 = rocke_b_const_i32(b, d);
            rocke_value_t* add_66 = rocke_b_add(b, row_base, const_i32_65);
            rocke_value_t* cast_f32_to_67 = rocke_b_cast_f32_to(b, py::at(out, d), dt);
            rocke_b_global_store(b, x_out, add_66, cast_f32_to_67, 2);
        }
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
 * and its strings through plain pointers). A NULL spec is refused; a NULL
 * dtype or rope_layout is Python's None, which is in none of the accepted
 * names, so it is the validator's own refusal (dtype first, as in
 * __post_init__; the kernel name needs both strings). A NULL name is Python's
 * None as well and is valid (kernel_name_join drops it). */
void require_spec(const rocke_qwen3_qk_norm_rope_spec_t* spec)
{
    if(spec == nullptr)
        throw ckc::ValueError(std::string("NULL spec"));
    if(spec->dtype == nullptr)
        throw ckc::ValueError(std::string("dtype must be fp16/bf16"));
}

void require_names(const rocke_qwen3_qk_norm_rope_spec_t* spec)
{
    require_spec(spec);
    if(spec->rope_layout == nullptr)
        throw ckc::ValueError(std::string("rope_layout must be 'half' or 'interleaved'"));
}

} // namespace

/* Hand-added entry (no Python function of this name is exported): the arch
 * check of build_qwen3_qk_norm_rope,
 *
 *   ok, reason = _require_supported(arch)
 *   if not ok: raise NotImplementedError(reason)
 *
 * with the reason in a caller-owned buffer. The builder's own error record
 * is a fixed ROCKE_ERR_MSG_CAP field and would cut the unknown-arch reason
 * (289 chars), so a caller that needs the whole text (the parity emitter,
 * the Python binding) asks here first. NULL arch is the Python default. */
bool rocke_qwen3_qk_norm_rope_arch_supported(const char* arch, char* reason, size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        const std::tuple<bool, const char*> r
            = py__require_supported(arch != nullptr ? arch : "gfx1250");
        if(!std::get<0>(r))
            throw ckc::NotImplError(py::str(std::get<1>(r)));
        return true;
    });
}

bool rocke_qwen3_qk_norm_rope_spec_validate(const rocke_qwen3_qk_norm_rope_spec_t* self,
                                            char* reason,
                                            size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        require_spec(self);
        py_Qwen3QkNormRopeSpec___post_init__(self);
        return true;
    });
}

rocke_status_t rocke_qwen3_qk_norm_rope_spec_kernel_name(
    const rocke_qwen3_qk_norm_rope_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(out, out_cap, [&]() -> std::string {
        require_names(self);
        return py_Qwen3QkNormRopeSpec_kernel_name(self);
    });
}

bool rocke_qwen3_qk_norm_rope_grid(int num_tokens,
                                   const rocke_qwen3_qk_norm_rope_spec_t* spec,
                                   int* out)
{
    /* Hand-edited: Python's grid raises ZeroDivisionError for a zero
     * block_size and returns arbitrary-size ints. A NULL argument, a raise and
     * a component beyond a C int are refused (false), never wrapped. */
    if(spec == nullptr || out == nullptr)
        return false;
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        const auto res_ = py_qwen3_qk_norm_rope_grid(num_tokens, spec);
        for(int i = 0; i < 3; ++i)
            if(res_[(size_t)i] < INT_MIN || res_[(size_t)i] > INT_MAX)
                return false;
        for(int i = 0; i < 3; ++i)
            out[i] = (int)res_[(size_t)i];
        return true;
    });
}

rocke_kernel_def_t* rocke_build_qwen3_qk_norm_rope_new(rocke_ir_builder_t* b,
                                                       const rocke_qwen3_qk_norm_rope_spec_t* spec,
                                                       const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        require_spec(spec);
        py_Qwen3QkNormRopeSpec___post_init__(spec);
        return py_build_qwen3_qk_norm_rope(
            b, spec, arch != nullptr ? arch : "gfx1250", nullptr, nullptr);
    });
}

/* Hand-added entry: build_qwen3_qk_norm_rope for a caller that has already run
 * the spec validator and the arch check with Python's own conversions (the
 * Python binding, for values a C struct holds only after int() / float()), and
 * that names the kernel itself: Python's name is built from the values'
 * str() / format(), which a C int cannot reproduce (a bool or a float
 * head count reads "hTrue" / "h4.0"). Neither the validator nor the generated
 * name is run; `kernel_name` NULL falls back to the generated name. */
rocke_kernel_def_t* rocke_build_qwen3_qk_norm_rope_named_new(
    rocke_ir_builder_t* b,
    const rocke_qwen3_qk_norm_rope_spec_t* spec,
    const char* arch,
    const char* kernel_name,
    const rocke_qwen3_qk_norm_rope_block_attr_t* block_attr)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        require_spec(spec);
        return py_build_qwen3_qk_norm_rope(
            b, spec, arch != nullptr ? arch : "gfx1250", kernel_name, block_attr);
    });
}

rocke_qwen3_qk_norm_rope_spec_t rocke_qwen3_qk_norm_rope_spec_default(void)
{
    rocke_qwen3_qk_norm_rope_spec_t s;
    memset(&s, 0, sizeof(s));
    s.head_dim = 64;
    s.dtype = "bf16";
    s.eps = 1e-06;
    s.rope_layout = "half";
    s.block_size = 64;
    s.name = "rocke_gfx1250_qwen3_qk_norm_rope";
    return s;
}
