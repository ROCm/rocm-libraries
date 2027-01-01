// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_internal.hpp"

#include "rocke/instance_lse_store_internal.h"

namespace rocke_dense_gfx950
{
// Mirrors _dense_lse_output: one half-wave owns LSE; the two halves both store O.
void dense_lse_output(Builder* b,
                      V dst,
                      V index,
                      V m,
                      V l,
                      V row_exists,
                      V row_has_key,
                      V lane_half,
                      V sinks,
                      V head,
                      Type dtype)
{
    V owner = DENSE_OP(land, row_exists, DENSE_OP(cmp_eq, lane_half, DENSE_OP(const_i32, 0)));
    rocke_b_region_enter(b, rocke_b_scf_if(b, owner).then_region);
    rocke_b_region_enter(b, rocke_b_scf_if(b, row_has_key).then_region);
    rocke_lse_store(b, dst, index, m, l, row_has_key);
    rocke_b_region_leave(b);
    rocke_b_region_enter(b, rocke_b_scf_if(b, rocke_b_lnot(b, row_has_key)).then_region);
    if(sinks != nullptr)
    {
        V sink = DENSE_OP(cast_to_f32, DENSE_OP(global_load, sinks, head, dtype, 2));
        V sink_m = DENSE_OP(fmul, sink, DENSE_OP(const_f32, log2e));
        V mass = DENSE_OP(cmp_eq, DENSE_OP(const_i32, 1), DENSE_OP(const_i32, 1));
        rocke_lse_store(b, dst, index, sink_m, rocke_b_const_f32(b, 1.), mass);
    }
    else
    {
        V zero = rocke_b_const_f32(b, 0.);
        V one = rocke_b_const_f32(b, 1.);
        rocke_lse_store(b, dst, index, zero, one, row_has_key);
    }
    rocke_b_region_leave(b);
    rocke_b_region_leave(b);
}
} // namespace rocke_dense_gfx950
