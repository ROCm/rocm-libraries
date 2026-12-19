// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// C++ twin of platform/python/rocke/instances/gfx1250/qwen3_kv_cache.py; keep byte-identical with the Python builder (checked by the parity emitter and the bridge tests).

#include "rocke/checked_arith.h"
#include "rocke/instance_qwen3_kv_cache.h"
#include <limits.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "rocke/arch_target.h"
#include "rocke/error.hpp"
#include "rocke/helper_helper_rocke.helpers.spec.h"
#include "rocke/helper_helper_rocke.instances.common.attention_unified_selectors.h"
#include "rocke/helper_rocke.helpers.attention.h"
#include "rocke/helper_rocke.helpers.quant.h"
#include "rocke/ir_internal.h"
#include "rocke_py.hpp"
#include "rocke_py_adapters.hpp"

static const int64_t QWEN_HEAD_DIM = 64;
static const int64_t QWEN_BLOCK_SIZE = 16;
static const char* const SUPPORTED_ARCH = "gfx1250";

namespace
{

/* py: __post_init__ (qwen3_kv_cache.py:88) */
void py_Qwen3KvDequantSpec___post_init__(const rocke_qwen3_kv_cache_dequant_spec_t* self)
{
    if(!(py::eq(self->kv_storage_dtype, "fp8e4m3") || py::eq(self->kv_storage_dtype, "bf8e5m2")))
    {
        throw ckc::ValueError(std::string("kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'"));
    }
    if(!(py::eq(self->output_dtype, "fp16") || py::eq(self->output_dtype, "bf16")))
    {
        throw ckc::ValueError(std::string("output_dtype must be 'fp16' or 'bf16'"));
    }
    if(self->head_dim != QWEN_HEAD_DIM)
    {
        throw ckc::ValueError(std::string("Qwen3-30B-A3B head_dim must be 64"));
    }
}

/* py: kernel_name (qwen3_kv_cache.py:96) */
std::string py_Qwen3KvDequantSpec_kernel_name(const rocke_qwen3_kv_cache_dequant_spec_t* self)
{
    std::string e_2 = std::string("d") + py::str(self->head_dim);
    std::vector<std::string> parts_1;
    parts_1.push_back(e_2);
    parts_1.push_back(std::string(self->kv_storage_dtype));
    parts_1.push_back(std::string(self->output_dtype));
    std::vector<const char*> cstrs_3;
    for(const auto& s_ : parts_1)
        cstrs_3.push_back(s_.c_str());
    size_t cap_4 = 8 + (self->name != nullptr ? strlen(self->name) : 0) + 1;
    for(size_t i_5 = 0; i_5 < (size_t)((int)py::len(parts_1)); ++i_5)
        cap_4 += (cstrs_3.data()[i_5] != nullptr ? strlen(cstrs_3.data()[i_5]) : 0) + 1;
    std::vector<char> buf_6(cap_4, '\0');
    [[maybe_unused]] rocke_status_t ok_7;
    for(;;)
    {
        ok_7 = rocke_kernel_name_join(self->name,
                                      cstrs_3.data(),
                                      (int)py::len(parts_1),
                                      nullptr,
                                      nullptr,
                                      0,
                                      buf_6.data(),
                                      buf_6.size(),
                                      nullptr);
        if(ok_7 != ROCKE_ERR_VALUE || buf_6.size() > ((size_t)1 << 26))
            break;
        buf_6.assign(buf_6.size() * 2, '\0');
    }
    if(ok_7 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_6.data());
}

/* py: __post_init__ (qwen3_kv_cache.py:141) */
void py_Qwen3KvAppendRopeSpec___post_init__(const rocke_qwen3_kv_cache_append_rope_spec_t* self)
{
    if(!(py::eq(self->input_dtype, "fp16") || py::eq(self->input_dtype, "bf16")))
    {
        throw ckc::ValueError(std::string("input_dtype must be 'fp16' or 'bf16'"));
    }
    if(!(py::eq(self->kv_storage_dtype, "bf16") || py::eq(self->kv_storage_dtype, "fp8e4m3")
         || py::eq(self->kv_storage_dtype, "bf8e5m2")))
    {
        throw ckc::ValueError(std::string("kv_storage_dtype must be bf16/fp8e4m3/bf8e5m2"));
    }
    if((self->head_dim != QWEN_HEAD_DIM) || (self->block_size != QWEN_BLOCK_SIZE))
    {
        throw ckc::ValueError(std::string("Qwen3-30B-A3B KV scaffold is fixed at d64 block16"));
    }
}

/* py: kernel_name (qwen3_kv_cache.py:149) */
std::string
    py_Qwen3KvAppendRopeSpec_kernel_name(const rocke_qwen3_kv_cache_append_rope_spec_t* self)
{
    std::string e_2 = std::string("d") + py::str(self->head_dim);
    std::string e_3 = std::string("b") + py::str(self->block_size);
    std::string e_4 = std::string("kvh") + py::str(self->num_kv_heads);
    std::string e_5 = std::string("kv") + py::str(self->kv_storage_dtype);
    std::vector<std::string> parts_1;
    parts_1.push_back(e_2);
    parts_1.push_back(e_3);
    parts_1.push_back(e_4);
    parts_1.push_back(std::string(self->input_dtype));
    parts_1.push_back(e_5);
    parts_1.push_back(std::string(((self->use_rope) ? "rope" : "")));
    std::vector<const char*> cstrs_6;
    for(const auto& s_ : parts_1)
        cstrs_6.push_back(s_.c_str());
    size_t cap_7 = 8 + (self->name != nullptr ? strlen(self->name) : 0) + 1;
    for(size_t i_8 = 0; i_8 < (size_t)((int)py::len(parts_1)); ++i_8)
        cap_7 += (cstrs_6.data()[i_8] != nullptr ? strlen(cstrs_6.data()[i_8]) : 0) + 1;
    std::vector<char> buf_9(cap_7, '\0');
    [[maybe_unused]] rocke_status_t ok_10;
    for(;;)
    {
        ok_10 = rocke_kernel_name_join(self->name,
                                       cstrs_6.data(),
                                       (int)py::len(parts_1),
                                       nullptr,
                                       nullptr,
                                       0,
                                       buf_9.data(),
                                       buf_9.size(),
                                       nullptr);
        if(ok_10 != ROCKE_ERR_VALUE || buf_9.size() > ((size_t)1 << 26))
            break;
        buf_9.assign(buf_9.size() * 2, '\0');
    }
    if(ok_10 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_9.data());
}

/* py: _dtype_ir (qwen3_kv_cache.py:55) */
const rocke_type_t* py__dtype_ir(const char* dtype)
{
    if(py::eq(dtype, "fp16"))
    {
        return rocke_f16();
    }
    if(py::eq(dtype, "bf16"))
    {
        return rocke_bf16();
    }
    if(py::eq(dtype, "fp8e4m3"))
    {
        return rocke_fp8e4m3();
    }
    if(py::eq(dtype, "bf8e5m2"))
    {
        return rocke_bf8e5m2();
    }
    throw ckc::ValueError(std::string("unsupported dtype ") + py::repr(dtype));
}

/* py: _require_gfx1250 (qwen3_kv_cache.py:67) */
std::tuple<bool, const char*> py__require_gfx1250(const char* arch)
{
    const rocke_arch_target_t* target{};
    try
    {
        target = py_adapt::arch_target(arch);
    }
    catch(const ckc::KeyError& e)
    {
        return std::tuple<bool, const char*>{false, py::keep(e.message())};
    }
    if(!py::eq(arch, SUPPORTED_ARCH))
    {
        std::string e_1
            = std::string("Qwen3 gfx1250 KV kernels require arch='gfx1250', got ") + py::repr(arch);
        return std::tuple<bool, const char*>{false, py::keep(e_1)};
    }
    if((target->wave_size != 32) || (!py::eq(target->family, "cdna")))
    {
        std::string e_2
            = std::string("gfx1250 contract expected CDNA wave32 target, got ") + py::str(arch);
        return std::tuple<bool, const char*>{false, py::keep(e_2)};
    }
    return std::tuple<bool, const char*>{true, "supported"};
}

/* Hand-added (not in the Python): what the append build derives from the
 * spec's fields. A caller that holds the spec's fields as Python objects (the
 * engine binding) derives them with Python's own conversions and passes them
 * in a plan; the default plan is the one the spec's C ints and strings give. */
rocke_qwen3_kv_cache_append_rope_plan_t
    py_plan_of(const rocke_qwen3_kv_cache_append_rope_spec_t* spec)
{
    rocke_qwen3_kv_cache_append_rope_plan_t p{};
    p.kernel_name = nullptr;
    p.block_size = spec->block_size;
    p.num_kv_heads = spec->num_kv_heads;
    p.head_dim = spec->head_dim;
    p.half_head_dim = (int)py::floordiv(spec->head_dim, 2);
    /* Python's strides are exact ints; a C int cannot hold one past its range, so
     * the build refuses it (NotImplementedError class) instead of wrapping. */
    int64_t s1 = 0;
    int64_t s0 = 0;
    if(rocke_mul_overflow_i64((int64_t)spec->num_kv_heads, spec->head_dim, &s1)
       || rocke_mul_overflow_i64((int64_t)spec->block_size, s1, &s0) || s1 > INT_MAX || s1 < INT_MIN
       || s0 > INT_MAX || s0 < INT_MIN)
        throw ckc::NotImplError(
            "the strides block_size * num_kv_heads * head_dim and num_kv_heads * head_dim "
            "are outside a C int, which the C++ engine cannot hold; use the python backend");
    p.stride_0 = (int)s0;
    p.stride_1 = (int)s1;
    p.bf16_branch = py::eq(spec->kv_storage_dtype, "bf16");
    p.quant_dtype = spec->kv_storage_dtype;
    p.not_bf16 = !py::eq(spec->kv_storage_dtype, "bf16");
    return p;
}

/* py: build_qwen3_kv_dequant_smoke (qwen3_kv_cache.py:104) */
rocke_kernel_def_t* py_build_qwen3_kv_dequant_smoke(rocke_ir_builder_t* b,
                                                    const rocke_qwen3_kv_cache_dequant_spec_t* spec,
                                                    const char* arch,
                                                    const rocke_qwen3_kv_cache_dequant_plan_t* plan)
{
    std::tuple<bool, const char*> require_gfx1250_1 = py__require_gfx1250(arch);
    bool ok = std::get<0>(require_gfx1250_1);
    const char* reason = std::get<1>(require_gfx1250_1);
    if(!ok)
    {
        throw ckc::NotImplError(py::str(reason));
    }
    const rocke_type_t* storage_dtype = py__dtype_ir(spec->kv_storage_dtype);
    const rocke_type_t* out_dtype = py__dtype_ir(spec->output_dtype);
    /* hand-edit: a caller-supplied plan carries the kernel name and the fp8
     * branch Python derives from the field objects. */
    std::string kernel_name_4 = (plan != nullptr && plan->kernel_name != nullptr)
                                    ? std::string(plan->kernel_name)
                                    : py_Qwen3KvDequantSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_4).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", 32);
    rocke_param_opts_t opts_5{};
    opts_5.readonly = true;
    opts_5.readonly_set = true;
    opts_5.align = 16;
    opts_5.align_set = true;
    rocke_value_t* src
        = rocke_b_param(b, "src", rocke_ptr_type(b, storage_dtype, "global"), &opts_5);
    rocke_param_opts_t opts_7{};
    opts_7.writeonly = true;
    opts_7.writeonly_set = true;
    opts_7.align = 16;
    opts_7.align_set = true;
    rocke_value_t* dst = rocke_b_param(b, "dst", rocke_ptr_type(b, out_dtype, "global"), &opts_7);
    rocke_param_opts_t opts_9 = {};
    rocke_value_t* scale = rocke_b_param(b, "scale", rocke_f32(), &opts_9);
    rocke_value_t* lane = rocke_b_thread_id_x(b);
    rocke_value_t* const_i32_12 = rocke_b_const_i32(b, 8);
    rocke_value_t* base = rocke_b_mul(b, lane, const_i32_12);
    rocke_value_t* raw = rocke_b_global_load_vN(b, src, base, storage_dtype, 8, 8);
    rocke_value_t* deq{};
    if(plan != nullptr ? plan->fp8_branch : py::eq(spec->kv_storage_dtype, "fp8e4m3"))
    {
        deq = rocke_dequant_fp8x8_to_dtype(b, raw, scale, out_dtype);
    }
    else
    {
        deq = rocke_dequant_bf8x8_to_dtype(b, raw, scale, out_dtype);
    }
    for(int64_t i : py::range(8))
    {
        rocke_value_t* const_i32_17 = rocke_b_const_i32(b, i);
        rocke_value_t* add_18 = rocke_b_add(b, base, const_i32_17);
        rocke_value_t* vec_extract_19 = rocke_b_vec_extract(b, deq, (int)i);
        rocke_b_global_store(b, dst, add_18, vec_extract_19, 2);
    }
    /* An op the builder refused (its sticky error) is no kernel: NULL, as the
     * header says. */
    return rocke_ir_builder_ok(b) ? rocke_ir_builder_kernel(b) : nullptr;
}

/* py: _quantize_for_kv_store (qwen3_kv_cache.py:163). hand-edit: the two
 * decisions Python derives from the storage dtype object (`== "bf16"` and the
 * quantizer's canonical name) come in as `bf16_branch` and `quant_dtype`. */
rocke_value_t* py__quantize_for_kv_store(rocke_ir_builder_t* b,
                                         rocke_value_t* value_f32,
                                         bool bf16_branch,
                                         const char* quant_dtype,
                                         rocke_value_t* scale,
                                         const char* arch)
{
    if(bf16_branch)
    {
        return rocke_b_cast_f32_to(b, value_f32, rocke_bf16());
    }
    rocke_value_t* fdiv_2 = rocke_b_fdiv(b, value_f32, scale);
    return rocke_b_quantize_prescaled_f32(b, fdiv_2, quant_dtype, arch);
}

/* py: build_qwen3_kv_append_rope (qwen3_kv_cache.py:176) */
rocke_kernel_def_t*
    py_build_qwen3_kv_append_rope(rocke_ir_builder_t* b,
                                  const rocke_qwen3_kv_cache_append_rope_spec_t* spec,
                                  const char* arch,
                                  const rocke_qwen3_kv_cache_append_rope_plan_t* plan)
{
    std::tuple<bool, const char*> require_gfx1250_1 = py__require_gfx1250(arch);
    bool ok = std::get<0>(require_gfx1250_1);
    const char* reason = std::get<1>(require_gfx1250_1);
    if(!ok)
    {
        throw ckc::NotImplError(py::str(reason));
    }
    const rocke_type_t* in_dtype = py__dtype_ir(spec->input_dtype);
    const rocke_type_t* storage_dtype = py__dtype_ir(spec->kv_storage_dtype);
    /* hand-edit: a caller-supplied plan carries the kernel name and the values
     * Python derives from the field objects (see py_plan_of). */
    std::string kernel_name_4 = (plan != nullptr && plan->kernel_name != nullptr)
                                    ? std::string(plan->kernel_name)
                                    : py_Qwen3KvAppendRopeSpec_kernel_name(spec);
    const rocke_qwen3_kv_cache_append_rope_plan_t pl = plan != nullptr ? *plan : py_plan_of(spec);
    py_adapt::init_builder(b, (kernel_name_4).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", 1);
    rocke_param_opts_t opts_5{};
    opts_5.readonly = true;
    opts_5.readonly_set = true;
    opts_5.align = 16;
    opts_5.align_set = true;
    rocke_value_t* key_in
        = rocke_b_param(b, "key_in", rocke_ptr_type(b, in_dtype, "global"), &opts_5);
    rocke_param_opts_t opts_7{};
    opts_7.readonly = true;
    opts_7.readonly_set = true;
    opts_7.align = 16;
    opts_7.align_set = true;
    rocke_value_t* value_in
        = rocke_b_param(b, "value_in", rocke_ptr_type(b, in_dtype, "global"), &opts_7);
    rocke_param_opts_t opts_9{};
    opts_9.writeonly = true;
    opts_9.writeonly_set = true;
    opts_9.align = 16;
    opts_9.align_set = true;
    rocke_value_t* k_cache
        = rocke_b_param(b, "k_cache", rocke_ptr_type(b, storage_dtype, "global"), &opts_9);
    rocke_param_opts_t opts_11{};
    opts_11.writeonly = true;
    opts_11.writeonly_set = true;
    opts_11.align = 16;
    opts_11.align_set = true;
    rocke_value_t* v_cache
        = rocke_b_param(b, "v_cache", rocke_ptr_type(b, storage_dtype, "global"), &opts_11);
    rocke_param_opts_t opts_13{};
    opts_13.readonly = true;
    opts_13.readonly_set = true;
    opts_13.align = 16;
    opts_13.align_set = true;
    rocke_value_t* block_tables
        = rocke_b_param(b, "block_tables", rocke_ptr_type(b, rocke_i32(), "global"), &opts_13);
    rocke_param_opts_t opts_15{};
    opts_15.readonly = true;
    opts_15.readonly_set = true;
    opts_15.align = 16;
    opts_15.align_set = true;
    rocke_value_t* slot_ids
        = rocke_b_param(b, "slot_ids", rocke_ptr_type(b, rocke_i32(), "global"), &opts_15);
    rocke_param_opts_t opts_17{};
    opts_17.readonly = true;
    opts_17.readonly_set = true;
    opts_17.align = 16;
    opts_17.align_set = true;
    rocke_value_t* cos
        = rocke_b_param(b, "cos", rocke_ptr_type(b, rocke_f32(), "global"), &opts_17);
    rocke_param_opts_t opts_19{};
    opts_19.readonly = true;
    opts_19.readonly_set = true;
    opts_19.align = 16;
    opts_19.align_set = true;
    rocke_value_t* sin
        = rocke_b_param(b, "sin", rocke_ptr_type(b, rocke_f32(), "global"), &opts_19);
    rocke_param_opts_t opts_21 = {};
    rocke_value_t* k_scale = rocke_b_param(b, "k_scale", rocke_f32(), &opts_21);
    rocke_param_opts_t opts_23 = {};
    rocke_value_t* v_scale = rocke_b_param(b, "v_scale", rocke_f32(), &opts_23);
    rocke_value_t* token = rocke_b_block_id_x(b);
    rocke_value_t* kv_head = rocke_b_block_id_y(b);
    rocke_value_t* dim = rocke_b_block_id_z(b);
    rocke_value_t* slot = rocke_b_global_load_i32(b, slot_ids, token, 4);
    rocke_value_t* const_i32_29 = rocke_b_const_i32(b, pl.block_size);
    rocke_value_t* logical_block = rocke_b_div(b, slot, const_i32_29);
    rocke_value_t* const_i32_31 = rocke_b_const_i32(b, pl.block_size);
    rocke_value_t* token_in_block = rocke_b_mod(b, slot, const_i32_31);
    rocke_value_t* physical_block = rocke_b_global_load_i32(b, block_tables, logical_block, 4);
    rocke_value_t* const_i32_34 = rocke_b_const_i32(b, pl.num_kv_heads);
    rocke_value_t* mul_35 = rocke_b_mul(b, token, const_i32_34);
    rocke_value_t* add_36 = rocke_b_add(b, mul_35, kv_head);
    rocke_value_t* const_i32_37 = rocke_b_const_i32(b, pl.head_dim);
    rocke_value_t* mul_38 = rocke_b_mul(b, add_36, const_i32_37);
    rocke_value_t* in_base = rocke_b_add(b, mul_38, dim);
    rocke_value_t* value_h = rocke_b_global_load(b, value_in, in_base, in_dtype, 2);
    rocke_value_t* value_f = rocke_b_cast_to_f32(b, value_h);
    rocke_value_t* key_f{};
    if(spec->use_rope)
    {
        rocke_value_t* const_i32_42 = rocke_b_const_i32(b, 2);
        rocke_value_t* div_43 = rocke_b_div(b, dim, const_i32_42);
        rocke_value_t* const_i32_44 = rocke_b_const_i32(b, 2);
        rocke_value_t* pair_base = rocke_b_mul(b, div_43, const_i32_44);
        rocke_value_t* const_i32_46 = rocke_b_const_i32(b, 2);
        rocke_value_t* pair_lane = rocke_b_div(b, dim, const_i32_46);
        rocke_value_t* const_i32_48 = rocke_b_const_i32(b, pl.num_kv_heads);
        rocke_value_t* mul_49 = rocke_b_mul(b, token, const_i32_48);
        rocke_value_t* add_50 = rocke_b_add(b, mul_49, kv_head);
        rocke_value_t* const_i32_51 = rocke_b_const_i32(b, pl.head_dim);
        rocke_value_t* mul_52 = rocke_b_mul(b, add_50, const_i32_51);
        rocke_value_t* even_idx = rocke_b_add(b, mul_52, pair_base);
        rocke_value_t* const_i32_54 = rocke_b_const_i32(b, 1);
        rocke_value_t* odd_idx = rocke_b_add(b, even_idx, const_i32_54);
        rocke_value_t* global_load_56 = rocke_b_global_load(b, key_in, even_idx, in_dtype, 2);
        rocke_value_t* even_f = rocke_b_cast_to_f32(b, global_load_56);
        rocke_value_t* global_load_58 = rocke_b_global_load(b, key_in, odd_idx, in_dtype, 2);
        rocke_value_t* odd_f = rocke_b_cast_to_f32(b, global_load_58);
        rocke_value_t* const_i32_60 = rocke_b_const_i32(b, pl.half_head_dim);
        rocke_value_t* mul_61 = rocke_b_mul(b, slot, const_i32_60);
        rocke_value_t* trig_idx = rocke_b_add(b, mul_61, pair_lane);
        rocke_value_t* c = rocke_b_global_load_f32(b, cos, trig_idx, 4);
        rocke_value_t* s = rocke_b_global_load_f32(b, sin, trig_idx, 4);
        rocke_value_t* fmul_65 = rocke_b_fmul(b, even_f, c);
        rocke_value_t* fmul_66 = rocke_b_fmul(b, odd_f, s);
        rocke_value_t* rot_even = rocke_b_fsub(b, fmul_65, fmul_66);
        rocke_value_t* fmul_68 = rocke_b_fmul(b, even_f, s);
        rocke_value_t* fmul_69 = rocke_b_fmul(b, odd_f, c);
        rocke_value_t* rot_odd = rocke_b_fadd(b, fmul_68, fmul_69);
        rocke_value_t* const_i32_71 = rocke_b_const_i32(b, 2);
        rocke_value_t* mod_72 = rocke_b_mod(b, dim, const_i32_71);
        rocke_value_t* const_i32_73 = rocke_b_const_i32(b, 1);
        rocke_value_t* is_odd = rocke_b_cmp_eq(b, mod_72, const_i32_73);
        key_f = rocke_b_select(b, is_odd, rot_odd, rot_even);
    }
    else
    {
        rocke_value_t* global_load_76 = rocke_b_global_load(b, key_in, in_base, in_dtype, 2);
        key_f = rocke_b_cast_to_f32(b, global_load_76);
    }
    rocke_unified_attn_paged_kv_descriptor_t kv_desc
        = rocke_unified_attn_paged_kv_descriptor_t{.block_size = pl.block_size,
                                                   .stride_0 = pl.stride_0,
                                                   .stride_1 = pl.stride_1,
                                                   .stride_2 = pl.head_dim,
                                                   .stride_3 = 1};
    rocke_value_t* out_idx = rocke_unified_attn_paged_kv_offset(
        b, &kv_desc, physical_block, token_in_block, kv_head, dim);
    rocke_value_t* k_store
        = py__quantize_for_kv_store(b, key_f, pl.bf16_branch, pl.quant_dtype, k_scale, arch);
    rocke_value_t* v_store
        = py__quantize_for_kv_store(b, value_f, pl.bf16_branch, pl.quant_dtype, v_scale, arch);
    int64_t store_align = (pl.not_bf16 ? 1 : 2);
    rocke_b_global_store(b, k_cache, out_idx, k_store, (int)store_align);
    rocke_b_global_store(b, v_cache, out_idx, v_store, (int)store_align);
    /* An op the builder refused (its sticky error) is no kernel: NULL, as the
     * header says. */
    return rocke_ir_builder_ok(b) ? rocke_ir_builder_kernel(b) : nullptr;
}

} // namespace

bool rocke_qwen3_kv_cache_dequant_spec_validate(const rocke_qwen3_kv_cache_dequant_spec_t* self,
                                                char* reason,
                                                size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        if(self == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        py_Qwen3KvDequantSpec___post_init__(self);
        return true;
    });
}

rocke_status_t rocke_qwen3_kv_cache_dequant_spec_kernel_name(
    const rocke_qwen3_kv_cache_dequant_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(out, out_cap, [&]() -> std::string {
        if(self == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        if(self->kv_storage_dtype == nullptr)
        {
            py_Qwen3KvDequantSpec___post_init__(self);
            throw ckc::ValueError(std::string("kv_storage_dtype must not be NULL"));
        }
        if(self->output_dtype == nullptr)
        {
            py_Qwen3KvDequantSpec___post_init__(self);
            throw ckc::ValueError(std::string("output_dtype must not be NULL"));
        }
        return py_Qwen3KvDequantSpec_kernel_name(self);
    });
}

bool rocke_qwen3_kv_cache_append_rope_spec_validate(
    const rocke_qwen3_kv_cache_append_rope_spec_t* self, char* reason, size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        if(self == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        py_Qwen3KvAppendRopeSpec___post_init__(self);
        return true;
    });
}

rocke_status_t rocke_qwen3_kv_cache_append_rope_spec_kernel_name(
    const rocke_qwen3_kv_cache_append_rope_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(out, out_cap, [&]() -> std::string {
        if(self == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        if(self->input_dtype == nullptr)
        {
            py_Qwen3KvAppendRopeSpec___post_init__(self);
            throw ckc::ValueError(std::string("input_dtype must not be NULL"));
        }
        return py_Qwen3KvAppendRopeSpec_kernel_name(self);
    });
}

rocke_kernel_def_t* rocke_build_qwen3_kv_dequant_smoke_new(
    rocke_ir_builder_t* b, const rocke_qwen3_kv_cache_dequant_spec_t* spec, const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        if(spec == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        if(spec->kv_storage_dtype == nullptr)
        {
            py_Qwen3KvDequantSpec___post_init__(spec);
            throw ckc::ValueError(std::string("kv_storage_dtype must not be NULL"));
        }
        if(spec->output_dtype == nullptr)
        {
            py_Qwen3KvDequantSpec___post_init__(spec);
            throw ckc::ValueError(std::string("output_dtype must not be NULL"));
        }
        rocke_qwen3_kv_cache_dequant_spec_t spec_final = *spec;
        py_Qwen3KvDequantSpec___post_init__(&spec_final);
        return py_build_qwen3_kv_dequant_smoke(
            b, &spec_final, arch != nullptr ? arch : "gfx1250", nullptr);
    });
}

rocke_kernel_def_t* rocke_build_qwen3_kv_append_rope_new(
    rocke_ir_builder_t* b, const rocke_qwen3_kv_cache_append_rope_spec_t* spec, const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        if(spec == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        if(spec->input_dtype == nullptr)
        {
            py_Qwen3KvAppendRopeSpec___post_init__(spec);
            throw ckc::ValueError(std::string("input_dtype must not be NULL"));
        }
        rocke_qwen3_kv_cache_append_rope_spec_t spec_final = *spec;
        py_Qwen3KvAppendRopeSpec___post_init__(&spec_final);
        return py_build_qwen3_kv_append_rope(
            b, &spec_final, arch != nullptr ? arch : "gfx1250", nullptr);
    });
}

/* Hand-added entry: the dequant build with a plan (the kernel name and the fp8
 * branch) given by the caller (see the header). The caller has validated the
 * spec: `spec` holds the dtype names the build is made with. */
rocke_kernel_def_t*
    rocke_build_qwen3_kv_dequant_smoke_planned_new(rocke_ir_builder_t* b,
                                                   const rocke_qwen3_kv_cache_dequant_spec_t* spec,
                                                   const char* arch,
                                                   const rocke_qwen3_kv_cache_dequant_plan_t* plan)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        if(spec == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        if(plan == nullptr)
            throw ckc::ValueError(std::string("NULL plan"));
        if(spec->kv_storage_dtype == nullptr)
            throw ckc::ValueError(std::string("kv_storage_dtype must not be NULL"));
        if(spec->output_dtype == nullptr)
            throw ckc::ValueError(std::string("output_dtype must not be NULL"));
        return py_build_qwen3_kv_dequant_smoke(b, spec, arch != nullptr ? arch : "gfx1250", plan);
    });
}

/* Hand-added entry: the append build with a plan (kernel name, derived integers
 * and dtype decisions) given by the caller (see the header). The caller has
 * validated the spec: `spec` holds the dtype names the build is made with. */
rocke_kernel_def_t* rocke_build_qwen3_kv_append_rope_planned_new(
    rocke_ir_builder_t* b,
    const rocke_qwen3_kv_cache_append_rope_spec_t* spec,
    const char* arch,
    const rocke_qwen3_kv_cache_append_rope_plan_t* plan)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        if(spec == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        if(plan == nullptr)
            throw ckc::ValueError(std::string("NULL plan"));
        if(spec->input_dtype == nullptr)
            throw ckc::ValueError(std::string("input_dtype must not be NULL"));
        if(spec->kv_storage_dtype == nullptr)
            throw ckc::ValueError(std::string("kv_storage_dtype must not be NULL"));
        if(plan->quant_dtype == nullptr)
            throw ckc::ValueError(std::string("quant_dtype must not be NULL"));
        return py_build_qwen3_kv_append_rope(b, spec, arch != nullptr ? arch : "gfx1250", plan);
    });
}

rocke_qwen3_kv_cache_dequant_spec_t rocke_qwen3_kv_cache_dequant_spec_default(void)
{
    rocke_qwen3_kv_cache_dequant_spec_t s;
    memset(&s, 0, sizeof(s));
    s.output_dtype = "bf16";
    s.head_dim = 64;
    s.name = "rocke_gfx1250_qwen3_kv_dequant";
    return s;
}

rocke_qwen3_kv_cache_append_rope_spec_t rocke_qwen3_kv_cache_append_rope_spec_default(void)
{
    rocke_qwen3_kv_cache_append_rope_spec_t s;
    memset(&s, 0, sizeof(s));
    s.input_dtype = "bf16";
    s.kv_storage_dtype = "bf16";
    s.head_dim = 64;
    s.block_size = 16;
    s.num_kv_heads = 4;
    s.use_rope = true;
    s.name = "rocke_gfx1250_qwen3_kv_append_rope";
    return s;
}

bool rocke_qwen3_kv_cache_arch_supported(const char* arch, char* reason, size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        const auto r_ = py__require_gfx1250(arch != nullptr ? arch : "gfx1250");
        if(!std::get<0>(r_))
            throw ckc::NotImplError(std::string(std::get<1>(r_)));
        return true;
    });
}
