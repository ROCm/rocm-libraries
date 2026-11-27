// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include <rocke/author.hpp>

#include <array>
#include <functional>
#include <numbers>
#include <utility>

namespace
{
using namespace rocke::author;
using tile_state = std::array<value, 4>; // row maximum, partial sum, two halves of O^T
constexpr double scale = std::numbers::log2e / 8.;
constexpr auto mfma = rocke_b_mfma_f32_32x32x16_f16;

struct attention : builder
{
    using builder::builder;
    auto signature(int threads)
    {
        workgroup_limit(threads);
        auto half = rocke_f16();
        return std::array{input("Q", half, 16),
                          input("K", half, 16),
                          input("V", half, 16),
                          output("O", half, 16),
                          param("SK", rocke_i32())};
    }
    // V^T fragment of the 32x32 PV atom: concatenate transpose reads eight rows apart.
    value paired_v(value tile, value buf, int n, int k, value h, value r)
    {
        auto col = let((r / 16) * 16 + call<rocke_b_mod>(r, 4) * 4);
        auto row = let(k * 16 + h * 4 + call<rocke_b_mod>(r / 4, 4));
        auto read = [&](value i) {
            std::array idx{buf.raw(), i.raw(), let(n * 32 + col).raw()};
            return emit<rocke_b_ds_read_tr16_b64>(tile, idx.data(), 3, rocke_f16());
        };
        auto lo = read(row);
        return emit<rocke_b_vec_concat>(lo, read(let(row + 8)));
    }
    auto query(value Q, value row, value h8)
    {
        auto base = let(row * 64 + h8);
        return generate<4>([&](int t) { return load<8>(Q, base + 16 * t); });
    }
    value qk(const auto& q, auto key)
    {
        auto scores = emit<rocke_b_zero_vec_f32>(16);
        for(int t = 0; t < 4; ++t)
            scores = emit<mfma>(key(t), q[t], scores);
        return scores;
    }
    tile_state rescale(const tile_state& st, value peak, value alpha, value sum)
    {
        auto scaled
            = [&](value v) { return map_lanes<16>(v, [alpha](value x) { return x * alpha; }); };
        return {peak, let(st[1] * alpha + sum), scaled(st[2]), scaled(st[3])};
    }
    auto direct_weights(value scores, const tile_state& st)
    {
        auto c = let(scale);
        auto scaled = components<16>(scores, 0, [c](value x) { return x * c; });
        auto maximum = op<rocke_b_fmax>();
        auto local = fold_values(scaled, maximum);
        auto peak = let(maximum(st[0], maximum(local, call<rocke_b_warp_shuffle_xor>(local, 32))));
        auto alpha = emit<rocke_b_exp2>(st[0] - peak);
        auto narrow = op<rocke_b_trunc_f32_to_f16>();
        auto p = map_values(scaled, [&](value x) { return narrow(call<rocke_b_exp2>(x - peak)); });
        auto sum = fold_values(p, std::plus<>{}, op<rocke_b_cast_to_f32>());
        return std::pair{rescale(st, peak, alpha, sum), p};
    }
    auto pipelined_weights(value scores, const tile_state& st)
    {
        auto c = let(scale);
        auto raw = components<16>(scores);
        auto maximum = op<rocke_b_fmax>();
        auto bits = emit<rocke_b_bitcast>(fold_values(raw, maximum), rocke_i32());
        auto [lo, hi] = permlane32_swap(bits, bits);
        auto as_float = [&](value x) { return call<rocke_b_bitcast>(x, rocke_f32()); };
        auto peak = let(maximum(st[0], maximum(as_float(lo), as_float(hi))));
        auto exp = op<rocke_b_exp2_fast>();
        auto alpha = let(exp((st[0] - peak) * c));
        auto bias = let(peak * -scale);
        auto p = map_values(raw, [&](value x) { return exp(call<rocke_b_fma>(x, c, bias)); });
        auto half = map_values(p, op<rocke_b_trunc_f32_to_f16>());
        auto sum = tree_reduce(p, std::plus<>{});
        return std::pair{rescale(st, peak, alpha, sum), half};
    }
    void pv(tile_state& st, const auto& weights, auto operand)
    {
        for(int s = 0; s < 2; ++s)
        {
            auto p = pack(slice<8>(weights, 8 * s));
            for(int c = 0; c < 2; ++c)
                st[2 + c] = emit<mfma>(operand(s, c), p, st[2 + c]);
        }
    }
    void tiles(value sk, value out, value row, value h, loop_options opts, auto body)
    {
        auto lo = let(0), step = let(32);
        auto zero = op<rocke_b_zero_vec_f32>();
        std::array init{carried{"m", let(-1.e30)},
                        carried{"l", let(0.)},
                        carried{"acca", let(zero(16))},
                        carried{"accb", let(zero(16))}};
        auto [m, l, a, b] = for_fold(lo, sk, step, init, body, opts);
        auto total = let(l + call<rocke_b_warp_shuffle_xor>(l, 32));
        auto inv = let(1. / total);
        auto base = let(row * 64 + h * 4);
        for(int i = 0; i < 8; ++i)
        {
            auto narrow = op<rocke_b_trunc_f32_to_f16>();
            auto lanes = components<4>(
                i < 4 ? a : b, 4 * (i % 4), [&](value x) { return narrow(x * inv); });
            auto index = let(base + 8 * i);
            statement<rocke_b_global_store_vN>(out, index, pack(lanes), 4, 0);
        }
    }
};
} // namespace

void attn_p1(rocke_ir_builder_t& raw)
{
    attention b(raw);
    auto [Q, K, V, O, SK] = b.signature(64);
    auto tid = b.emit<rocke_b_thread_id_x>();
    auto r = b.emit<rocke_b_mod>(tid, 32), h = b.let(tid / 32);
    auto h8 = b.let(h * 8), h4 = b.let(h * 4);
    auto row = b.let(b.call<rocke_b_block_id_x>() * 32 + r);
    auto q = b.query(Q, row, h8);
    b.tiles(SK, O, row, h, {"kt", false, true}, [&](value kt, const tile_state& st) {
        auto kbase = b.let((kt + r) * 64 + h8);
        auto scores = b.qk(q, [&](int t) { return b.load<8>(K, kbase + 16 * t); });
        auto [next, p] = b.direct_weights(scores, st);
        auto vkey = b.let(kt + h4);
        b.pv(next, p, [&](int s, int c) {
            auto col = b.let(r + 32 * c);
            return b.pack(b.generate<8>([&](int e) {
                constexpr int key[] = {0, 1, 2, 3, 8, 9, 10, 11};
                return b.load<1>(V, (vkey + (16 * s + key[e])) * 64 + col);
            }));
        });
        return next;
    });
}

void attn_p2(rocke_ir_builder_t& raw)
{
    attention b(raw);
    auto [Q, K, V, O, SK] = b.signature(256);
    int shape[] = {2, 32, 64};
    auto lds
        = [&](const char* name) { return b.emit<rocke_b_smem_alloc>(rocke_f16(), shape, 3, name); };
    auto ks = lds("ks"), vs = lds("vs");
    auto tid = b.emit<rocke_b_thread_id_x>();
    auto lane = b.emit<rocke_b_mod>(tid, 64), wave = b.let(tid / 64);
    auto r = b.emit<rocke_b_mod>(lane, 32), h = b.let(lane / 32);
    auto h8 = b.let(h * 8);
    auto row = b.let(b.call<rocke_b_block_id_x>() * 128 + wave * 32 + r);
    auto ldkey = b.let(tid / 8), d = b.let(b.call<rocke_b_mod>(tid, 8) * 8);
    auto offset = b.let(ldkey * 64 + d);
    auto q = b.query(Q, row, h8);
    auto cols = b.generate<4>([&](int t) { return h8 + 16 * t; });

    // Issue K/V global reads now; commit them to the alternate LDS buffer after PV.
    auto prefetch = [&](value kt) {
        auto index = b.let(kt * 64 + offset);
        auto keys = b.load<8>(K, index), vals = b.load<8>(V, index);
        return [&, keys, vals](value buf) {
            std::array dest{buf, ldkey, d};
            b.smem_store(ks, dest, keys);
            b.smem_store(vs, dest, vals);
        };
    };
    auto first = b.let(0);
    prefetch(b.let(0))(first);
    b.statement<rocke_b_sync_fence>("compiler");
    auto last = b.let(SK - 32);
    auto buffer = [&](auto kt) { return b.emit<rocke_b_mod>(std::move(kt) / 32, 2); };
    b.tiles(SK, O, row, h, {"kt", false, false}, [&](value kt, const tile_state& st) {
        auto store_next = prefetch(b.emit<rocke_b_smin>(kt + 32, last));
        auto buf = buffer(kt);
        auto keys = b.map_values(
            cols, [&](value col) { return b.smem_load(ks, std::array{buf, r, col}, 8); });
        auto vals = b.generate<4>([&](int i) { return b.paired_v(vs, buf, i % 2, i / 2, h, r); });
        auto scores = b.qk(q, [&](int t) { return keys[t]; });
        auto [next, p] = b.pipelined_weights(scores, st);
        b.pv(next, p, [&](int s, int c) { return vals[2 * s + c]; });
        store_next(buffer(kt + 32));
        b.statement<rocke_b_sync_fence>("compiler");
        return next;
    });
}
