// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// C++ twin of platform/python/rocke/instances/gfx1250/qwen3_sampler.py; keep byte-identical with the Python builder (checked by the parity emitter and the bridge tests).

#include "rocke/instance_qwen3_sampler.h"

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
#include "rocke/helper_rocke.helpers.reduction.h"
#include "rocke/ir_internal.h"
#include "rocke_py.hpp"
#include "rocke_py_adapters.hpp"

namespace
{

/* py: __post_init__ (qwen3_sampler.py:68) */
void py_Qwen3GreedySamplerSpec___post_init__(const rocke_qwen3_sampler_spec_t* self)
{
    /* hand edit: a NULL spec is a refusal, not a crash. */
    if(self == nullptr)
    {
        throw ckc::ValueError(std::string("null spec"));
    }
    if(!(py::eq(self->logits_dtype, "f32") || py::eq(self->logits_dtype, "fp32")
         || py::eq(self->logits_dtype, "bf16") || py::eq(self->logits_dtype, "fp16")
         || py::eq(self->logits_dtype, "f16")))
    {
        throw ckc::ValueError(std::string("logits_dtype must be f32/bf16/fp16"));
    }
    /* hand edit: Python ints do not wrap. In C `block_size - 1` overflows for
     * INT_MIN (undefined; wrapped it would read as a power of two where Python's
     * -2**31 & (-2**31 - 1) is nonzero), so the mask is formed in 64 bits. */
    if(((int64_t)self->block_size & ((int64_t)self->block_size - 1)) != 0)
    {
        throw ckc::ValueError(std::string("block_size must be a power of two"));
    }
}

/* py: kernel_name (qwen3_sampler.py:74) */
std::string py_Qwen3GreedySamplerSpec_kernel_name(const rocke_qwen3_sampler_spec_t* self)
{
    /* hand edit: NULL spec / dtype are refusals; std::string(nullptr) is
     * undefined. */
    if(self == nullptr)
    {
        throw ckc::ValueError(std::string("null spec"));
    }
    if(self->logits_dtype == nullptr)
    {
        throw ckc::ValueError(std::string("logits_dtype must be f32/bf16/fp16"));
    }
    std::string e_2 = std::string("bs") + py::str(self->block_size);
    std::vector<std::string> parts_1;
    parts_1.push_back(std::string(self->logits_dtype));
    parts_1.push_back(e_2);
    std::vector<const char*> cstrs_3;
    for(const auto& s_ : parts_1)
        cstrs_3.push_back(s_.c_str());
    /* hand edit: the generated fixed 1024-byte buffer refused a name Python
     * builds (any length). The buffer is sized from its inputs (the name, the
     * parts and a separator each). */
    size_t cap_4 = (self->name != nullptr ? strlen(self->name) : 0) + 8;
    for(const auto& s_ : parts_1)
        cap_4 += s_.size() + 1;
    std::vector<char> buf_4(cap_4, '\0');
    [[maybe_unused]] const rocke_status_t ok_5 = rocke_kernel_name_join(self->name,
                                                                        cstrs_3.data(),
                                                                        (int)py::len(parts_1),
                                                                        nullptr,
                                                                        nullptr,
                                                                        0,
                                                                        buf_4.data(),
                                                                        buf_4.size(),
                                                                        nullptr);
    if(ok_5 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_4.data());
}

/* py: qwen3_greedy_sampler_grid (qwen3_sampler.py:80) */
std::array<int64_t, 3>
    py_qwen3_greedy_sampler_grid(int num_tokens,
                                 [[maybe_unused]] const rocke_qwen3_sampler_spec_t* spec)
{
    return std::array<int64_t, 3>{num_tokens, 1, 1};
}

/* py: _dtype_ir (qwen3_sampler.py:36) */
const rocke_type_t* py__dtype_ir(const char* dtype)
{
    if(py::eq(dtype, "f32") || py::eq(dtype, "fp32"))
    {
        return rocke_f32();
    }
    if(py::eq(dtype, "bf16"))
    {
        return rocke_bf16();
    }
    if(py::eq(dtype, "fp16") || py::eq(dtype, "f16"))
    {
        return rocke_f16();
    }
    throw ckc::ValueError(std::string("unsupported logits dtype ") + py::repr(dtype));
}

/* py: _require_supported (qwen3_sampler.py:50) */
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

/* py: build_qwen3_greedy_sampler (qwen3_sampler.py:101) */
rocke_kernel_def_t* py_build_qwen3_greedy_sampler(rocke_ir_builder_t* b,
                                                  const rocke_qwen3_sampler_spec_t* spec,
                                                  const char* arch)
{
    std::tuple<bool, const char*> require_supported_1 = py__require_supported(arch);
    bool ok = std::get<0>(require_supported_1);
    const char* reason = std::get<1>(require_supported_1);
    if(!ok)
    {
        throw ckc::NotImplError(py::str(reason));
    }
    const rocke_type_t* dt = py__dtype_ir(spec->logits_dtype);
    int bs = spec->block_size;
    std::string kernel_name_3 = py_Qwen3GreedySamplerSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_3).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", bs);
    rocke_param_opts_t opts_4{};
    opts_4.noalias = true;
    opts_4.noalias_set = true;
    opts_4.readonly = true;
    opts_4.readonly_set = true;
    opts_4.align = 16;
    opts_4.align_set = true;
    rocke_value_t* logits = rocke_b_param(b, "logits", rocke_ptr_type(b, dt, "global"), &opts_4);
    rocke_param_opts_t opts_6{};
    opts_6.noalias = true;
    opts_6.noalias_set = true;
    opts_6.writeonly = true;
    opts_6.writeonly_set = true;
    opts_6.align = 16;
    opts_6.align_set = true;
    rocke_value_t* out_ids
        = rocke_b_param(b, "out_ids", rocke_ptr_type(b, rocke_i32(), "global"), &opts_6);
    rocke_param_opts_t opts_8 = {};
    rocke_value_t* vocab = rocke_b_param(b, "vocab", rocke_i32(), &opts_8);
    rocke_value_t* lds_val = rocke_b_smem_alloc(b,
                                                rocke_f32(),
                                                std::vector<int>{bs}.data(),
                                                (int)py::len(std::vector<int>{bs}),
                                                "samp_val");
    rocke_value_t* lds_idx = rocke_b_smem_alloc(b,
                                                rocke_f32(),
                                                std::vector<int>{bs}.data(),
                                                (int)py::len(std::vector<int>{bs}),
                                                "samp_idx");
    rocke_value_t* token = rocke_b_block_id_x(b);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* c_bs = rocke_b_const_i32(b, bs);
    rocke_value_t* row_base = rocke_b_mul(b, token, vocab);
    rocke_value_t* neg_inf = rocke_b_const_f32(b, -3e+38);
    rocke_value_t* const_i32_17 = rocke_b_const_i32(b, 0);
    std::vector<rocke_iter_arg_t> iter_args_18
        = py_adapt::iter_args(std::vector<std::tuple<const char*, rocke_value_t*>>{
            std::tuple<const char*, rocke_value_t*>{"m", neg_inf},
            std::tuple<const char*, rocke_value_t*>{"i", const_i32_17}});
    rocke_for_t for_op = rocke_b_scf_for_iter(
        b, tid, vocab, c_bs, iter_args_18.data(), (int)iter_args_18.size(), "v", false, true);
    rocke_b_region_enter(b, for_op.body);
    {
        rocke_value_t* v = for_op.iv;
        std::vector<rocke_value_t*> iter_vars(for_op.iter_vars,
                                              for_op.iter_vars + for_op.num_iter_vars);
        {
            rocke_value_t* m = py::at(iter_vars, 0);
            rocke_value_t* i = py::at(iter_vars, 1);
            rocke_value_t* add_19 = rocke_b_add(b, row_base, v);
            rocke_value_t* lg = rocke_b_global_load(b, logits, add_19, dt, 2);
            rocke_value_t* sel_22{};
            if(rocke_type_eq(dt, rocke_f32()))
            {
                sel_22 = lg;
            }
            else
            {
                rocke_value_t* cast_to_f32_23 = rocke_b_cast_to_f32(b, lg);
                sel_22 = cast_to_f32_23;
            }
            rocke_value_t* lg_f = sel_22;
            rocke_value_t* better = rocke_b_fcmp(b, "olt", m, lg_f);
            rocke_value_t* select_26 = rocke_b_select(b, better, lg_f, m);
            rocke_value_t* select_27 = rocke_b_select(b, better, v, i);
            std::vector<rocke_value_t*> values_25;
            values_25.push_back(select_26);
            values_25.push_back(select_27);
            rocke_b_scf_yield(b, values_25.data(), (int)values_25.size());
        }
    }
    rocke_b_region_leave(b);
    rocke_value_t* local_m
        = py::at(py::span<rocke_value_t*>{for_op.op->results, for_op.op->num_results}, 0);
    rocke_value_t* local_i
        = py::at(py::span<rocke_value_t*>{for_op.op->results, for_op.op->num_results}, 1);
    rocke_value_t* val_28{};
    rocke_value_t* idx_29{};
    if(!rocke_block_lds_reduce_with_index(
           b, local_m, local_i, lds_val, lds_idx, tid, bs, ROCKE_INDEX_ARGMAX, &val_28, &idx_29))
        py_adapt::raise_builder(b);
    [[maybe_unused]] rocke_value_t* _ = val_28;
    rocke_value_t* arg = idx_29;
    rocke_value_t* const_i32_30 = rocke_b_const_i32(b, 0);
    rocke_value_t* cmp_eq_31 = rocke_b_cmp_eq(b, tid, const_i32_30);
    rocke_if_t if_32 = rocke_b_scf_if(b, cmp_eq_31);
    rocke_b_region_enter(b, if_32.then_region);
    {
        rocke_b_global_store(b, out_ids, token, arg, 4);
    }
    rocke_b_region_leave(b);
    /* An op the builder refused (its sticky error) is no kernel: the entry
     * returns NULL, as the header says, not a half-built kernel. */
    return rocke_ir_builder_ok(b) ? rocke_ir_builder_kernel(b) : nullptr;
}

} // namespace

bool rocke_qwen3_sampler_spec_validate(const rocke_qwen3_sampler_spec_t* self,
                                       char* reason,
                                       size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        py_Qwen3GreedySamplerSpec___post_init__(self);
        return true;
    });
}

rocke_status_t rocke_qwen3_sampler_spec_kernel_name(const rocke_qwen3_sampler_spec_t* self,
                                                    char* out,
                                                    size_t out_cap)
{
    return py_adapt::str_out(
        out, out_cap, [&]() -> std::string { return py_Qwen3GreedySamplerSpec_kernel_name(self); });
}

bool rocke_qwen3_sampler_qwen3_greedy_sampler_grid(int num_tokens,
                                                   const rocke_qwen3_sampler_spec_t* spec,
                                                   int* out)
{
    /* hand edit: a NULL out is a failure, not a write through NULL. */
    if(out == nullptr)
    {
        return false;
    }
    const auto res_ = py_qwen3_greedy_sampler_grid(num_tokens, spec);
    for(int i = 0; i < 3; ++i)
        out[i] = (int)res_[(size_t)i];
    return true;
}

rocke_kernel_def_t* rocke_build_qwen3_greedy_sampler_new(rocke_ir_builder_t* b,
                                                         const rocke_qwen3_sampler_spec_t* spec,
                                                         const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        py_Qwen3GreedySamplerSpec___post_init__(spec);
        return py_build_qwen3_greedy_sampler(b, spec, arch != nullptr ? arch : "gfx1250");
    });
}

rocke_qwen3_sampler_spec_t rocke_qwen3_sampler_spec_default(void)
{
    rocke_qwen3_sampler_spec_t s;
    memset(&s, 0, sizeof(s));
    s.logits_dtype = "f32";
    s.block_size = 256;
    s.name = "rocke_gfx1250_qwen3_greedy_sampler";
    return s;
}
