// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "rocke/ir.h"

void gemm_flat(rocke_ir_builder_t& ir)
{
    auto b = &ir;
    auto fp16 = rocke_ptr_type(b, rocke_f16(), "global");
    auto a = rocke_b_param(b, "A", fp16, nullptr);
    auto weights = rocke_b_param(b, "B", fp16, nullptr);
    auto out = rocke_b_param(b, "C", rocke_ptr_type(b, rocke_f32(), "global"), nullptr);
    auto n = rocke_b_param(b, "N", rocke_i32(), nullptr);
    auto k = rocke_b_param(b, "K", rocke_i32(), nullptr);
    auto ci = [b](int x) { return rocke_b_const_i32(b, x); };
    auto lane = rocke_b_thread_id_x(b);
    auto by = rocke_b_block_id_y(b);
    auto row0 = rocke_b_mul(b, by, ci(32));
    auto bx = rocke_b_block_id_x(b);
    auto col0 = rocke_b_mul(b, bx, ci(32));
    auto line = rocke_b_mod(b, lane, ci(32));
    auto half = rocke_b_div(b, lane, ci(32));
    auto frag = rocke_b_mul(b, half, ci(8));
    auto row = rocke_b_add(b, row0, line);
    auto col = rocke_b_add(b, col0, line);
    auto lo = ci(0);
    auto step = ci(16);
    const rocke_iter_arg_t carried{"acc", rocke_b_zero_vec_f32(b, 16)};
    auto loop = rocke_b_scf_for_iter(b, lo, k, step, &carried, 1, "i", false, false);
    rocke_b_region_enter(b, loop.body);
    auto at = rocke_b_add(b, loop.iv, frag);
    auto av = rocke_b_global_load_vN_f16(b, a, rocke_b_add(b, rocke_b_mul(b, row, k), at), 8, 2);
    auto base = rocke_b_add(b, rocke_b_mul(b, at, n), col);
    rocke_value_t* gathered[8];
    for(int i = 0; i < 8; ++i)
        gathered[i] = rocke_b_global_load_f16(
            b, weights, rocke_b_add(b, base, rocke_b_mul(b, ci(i), n)), 2);
    auto bv = rocke_b_vec_pack(b, gathered, 8, rocke_f16());
    auto next = rocke_b_mfma_f32_32x32x16_f16(b, av, bv, loop.iter_vars[0]);
    rocke_b_scf_yield(b, &next, 1);
    rocke_b_region_leave(b);
    auto first = rocke_b_add(b, row0, rocke_b_mul(b, half, ci(4)));
    rocke_value_t* lanes[16];
    for(int i = 0; i < 16; ++i)
        lanes[i] = rocke_b_vec_extract(b, loop.op->results[0], i);
    for(int g = 0; g < 4; ++g)
    {
        auto index = rocke_b_add(b, rocke_b_mul(b, rocke_b_add(b, first, ci(8 * g)), n), col);
        for(int i = 0; i < 4; ++i)
            rocke_b_global_store(
                b, out, rocke_b_add(b, index, rocke_b_mul(b, ci(i), n)), lanes[4 * g + i], 4);
    }
    rocke_b_ret(b);
}

void energy_flat(rocke_ir_builder_t& ir)
{
    auto b = &ir;
    auto ptr = rocke_ptr_type(b, rocke_f32(), "global");
    auto x = rocke_b_param(b, "X", ptr, nullptr);
    auto y = rocke_b_param(b, "Y", ptr, nullptr);
    auto block = rocke_b_block_id_x(b);
    auto base = rocke_b_mul(b, block, rocke_b_const_i32(b, 64));
    auto row = rocke_b_add(b, base, rocke_b_thread_id_x(b));
    auto off = rocke_b_mul(b, row, rocke_b_const_i32(b, 4));
    auto v = rocke_b_global_load_vN(b, x, off, rocke_f32(), 4, 0);
    rocke_value_t* lanes[4];
    for(int i = 0; i < 4; ++i)
    {
        auto t = rocke_b_vec_extract(b, v, i);
        lanes[i] = rocke_b_fmul(b, t, t);
    }
    auto squares = rocke_b_vec_pack(b, lanes, 4, rocke_f32());
    auto sum = rocke_b_vec_extract(b, squares, 0);
    for(int i = 1; i < 4; ++i)
        sum = rocke_b_fadd(b, sum, rocke_b_vec_extract(b, squares, i));
    rocke_b_global_store(b, y, row, sum, 0);
    rocke_b_ret(b);
}
