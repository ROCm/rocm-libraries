// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include <optional>
#include <rocke/author.hpp>
using namespace rocke::author;

namespace
{
// One wave per 32x32 output tile; K is a multiple of 16. Row-major A, B and C.
void build_gemm(rocke_ir_builder_t& ir, bool bias_relu)
{
    builder b(ir);
    auto fp16 = rocke_ptr_type(&ir, rocke_f16(), "global");
    auto fp32 = rocke_ptr_type(&ir, rocke_f32(), "global");
    auto a = b.param("A", fp16);
    auto weights = b.param("B", fp16);
    auto out = b.param("C", fp32);
    auto n = b.param("N", rocke_i32());
    auto k = b.param("K", rocke_i32());
    std::optional<value> bias;
    if(bias_relu)
        bias = b.param("Bias", fp32);
    auto lane = b.let(b.call<rocke_b_thread_id_x>());
    auto row0 = b.let(b.call<rocke_b_block_id_y>() * 32);
    auto col0 = b.let(b.call<rocke_b_block_id_x>() * 32);
    auto line = b.let(b.call<rocke_b_mod>(lane, 32));
    auto half = b.let(lane / 32);
    auto frag = b.let(half * 8);
    auto row = b.let(row0 + line);
    auto col = b.let(col0 + line);
    auto lo = b.let(0);
    auto step = b.let(16);
    auto zero = b.let(b.call<rocke_b_zero_vec_f32>(16));
    auto acc = b.for_fold(lo, k, step, zero, [&](value kt, value sum) {
        auto at = b.let(kt + frag);
        auto av = b.load<8>(a, row * k + at, 2);
        auto base = b.let(at * n + col);
        auto bv = b.pack(b.generate<8>([&](int i) { return b.load<1>(weights, base + i * n, 2); }));
        return b.call<rocke_b_mfma_f32_32x32x16_f16>(av, bv, sum);
    });
    auto first = b.let(row0 + half * 4);
    auto lanes = b.components<16>(acc);
    if(bias)
    {
        // A lane's 16 accumulators span different rows of the same column.
        auto offset = b.load<1>(*bias, col, 4);
        auto floor = b.let(0.0f);
        auto max = b.op<rocke_b_fmax>();
        lanes = b.map_values(lanes, [&](value x) { return max(x + offset, floor); });
    }
    for(int g = 0; g < 4; ++g)
    {
        auto base = b.let((first + 8 * g) * n + col);
        auto group = b.slice<4>(lanes, 4 * g);
        for(int i = 0; i < 4; ++i)
            b.statement<rocke_b_global_store>(out, base + i * n, group[i], 4);
    }
    b.statement<rocke_b_ret>();
}
} // namespace

void gemm_expr(rocke_ir_builder_t& ir)
{
    build_gemm(ir, false);
}

void gemm_bias_relu(rocke_ir_builder_t& ir)
{
    build_gemm(ir, true);
}

// Each thread reduces a contiguous row of four f32 elements to its squared norm.
void energy_expr(rocke_ir_builder_t& ir)
{
    builder b(ir);
    auto ptr = rocke_ptr_type(&ir, rocke_f32(), "global");
    auto x = b.param("X", ptr);
    auto y = b.param("Y", ptr);
    auto row = b.let(b.call<rocke_b_block_id_x>() * 64 + b.call<rocke_b_thread_id_x>());
    auto v = b.let(b.call<rocke_b_global_load_vN>(x, row * 4, rocke_f32(), 4, 0));
    auto squares = b.map_lanes<4>(v, [](value t) { return t * t; });
    auto sum = b.fold_lanes(squares, [](value a, value c) { return a + c; });
    b.statement<rocke_b_global_store>(y, row, sum, 0);
    b.statement<rocke_b_ret>();
}
