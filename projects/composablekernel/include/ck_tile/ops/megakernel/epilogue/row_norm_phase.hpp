// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/megakernel/epilogue/epilogue_common.hpp"
#include "ck_tile/ops/megakernel/megakernel_sync.hpp"

namespace ck_tile {

/// @file
/// Whole-row phases of the target model: the norms whose rows (8192 or 4096 wide) span many GEMM
/// output tiles.
///
/// Cross-tile reduction: one workgroup owns a whole row (work item = one row), reads it once into
/// registers (kN / kBlockSize elements per thread), and reduces the sum of squares through LDS.
/// The row is a ck_tile tile (mk_row_tile in epilogue_common.hpp): tile windows on the tensors,
/// load_tile / store_tile, tile_elementwise_inout for the math and BlockReduce2d for the sums.
/// At M <= 64 this is <= 64 items of 16-32 KB each, so a row phase costs about one L2 read of
/// its inputs. The alternative, producing GEMM tiles adding their partial sum of squares to a
/// per-row fp32 atomic followed by a finalize, saves that read but needs a zeroed accumulator per
/// step, an epilogue hook (shared code) and a second pass anyway for anything after the norm
/// (residual gate, the next norm, quantisation), so it is not worth it at decode M.
///
/// Where the post-all-reduce norm sits (TP8): o_proj is K-sharded (K = 1024 per rank), so every
/// rank holds a partial [M, 8192] that item 2's all-reduce sums. MkResidualNormPhase is the
/// reduce side of that all-reduce: it takes up to kMaxInputs partial buffers (e.g. the peers'
/// IPC-mapped slots of a one-shot all-reduce), sums them in fp32, and only then applies
/// post_attention_layernorm, so the norm sees the full sum. With a reduce-scatter + all-gather
/// all-reduce, run it on the rows this rank reduces and all-gather x and h instead of the sum.
/// The unpooler output (post_feedforward side) is handled the same way.
///
/// MkResidualNormPhase, per row (r = residual; alpha, beta from the fp32 residual-gate vector g,
/// w = g / 0.3, beta = sigmoid(w), alpha = sqrt(max(sigmoid(-w) (1 + beta), 1e-3)), precomputed by
/// mk_residual_gate_coeffs):
///   s = bf16(sum of the inputs)
///   kRms:         a = bf16(RMSNorm(s, eps))                           (post_attention_layernorm)
///   kInputScaled: y = bf16(s * bf16(1 + w)); a = bf16(RMSNorm(y, eps))
///   (post_feedforward_layernorm) x = bf16(alpha * r + beta * a) (ResidualGate) h = bf16(x *
///   rsqrt(mean(x^2) + eps2) * bf16(1 + w2))               (next CenteredRMSNorm)
/// x is the new residual; h feeds the router and pooler (post-attention) or the next layer's
/// qkv projection (post-feedforward). h is skipped when h_out is null.
///
/// MkNormQuantPhase, per row: p = CenteredRMSNorm(in, eps, w) as above (pre_expert_norm on the
/// pooler output), then one of
///   kNone:   p only
///   kFp8Row: q = e4m3(p * 448 / amax), scale = amax / 448 (fp32 per row; amax = 0 -> scale 1)
///   kMxFp8:  per 32 columns: e8m0 scale e (mk_mx_scale_e8m0<8>), q = e4m3(p / 2^(e - 127))
///            (ck_tile's fp32x8_to_fp8x8 with the scale as its operand)
///   kMxFp4:  per 32 columns: e = mk_mx_scale_e8m0<2>, q = e2m1(p / 2^(e - 127)),
///            two per byte, even column in the low nibble
/// Scales are row-major [M][kN / 32] bytes (unshuffled); q is row-major [M][kN] fp8 bytes or
/// [M][kN / 2] fp4 bytes.

enum class MkFirstNorm
{
    kRms,         ///< RMSNorm without weight (post_attention_layernorm)
    kInputScaled, ///< InputScaledRMSNorm (post_feedforward_layernorm)
};

enum class MkActQuant
{
    kNone,
    kFp8Row,
    kMxFp8,
    kMxFp4,
};

namespace impl {
template <index_t kNumWarps>
struct mk_row_phase_base
{
    static constexpr index_t kSlotRows = 1;
    static constexpr index_t kWarps    = kNumWarps;
    /// As GemmPhase: waves times the wave size of the compiler pass (host passes assume 64).
    static constexpr index_t kBlockSize = kNumWarps * get_warp_size();
    using barrier_pipeline              = void;

    /// Two reductions per item, each with its own LDS words.
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return 2 * kWarps * static_cast<index_t>(sizeof(float));
    }
    CK_TILE_DEVICE static auto InitBarriers() {}
};
} // namespace impl

template <index_t kN_,
          index_t kNumWarps_,
          MkFirstNorm kFirst_,
          typename InDataType_ = bf16_t,
          index_t kMaxInputs_  = 1,
          bool kDryRun_        = false>
struct MkResidualNormPhase : impl::mk_row_phase_base<kNumWarps_>
{
    /// As a megakernel stage, run every row dry before its wait (megakernel.hpp, kHasDryRun).
    static constexpr bool kHasDryRun = kDryRun_;
    using Base                       = impl::mk_row_phase_base<kNumWarps_>;
    using InDataType                 = remove_cvref_t<InDataType_>;
    using Tile                       = mk_row_tile<kN_, kNumWarps_>;

    static constexpr index_t kN = kN_;
    using Base::kBlockSize;
    static constexpr MkFirstNorm kFirst = kFirst_;
    static constexpr index_t kMaxInputs = kMaxInputs_;

    struct Args
    {
        const InDataType* in[kMaxInputs]; ///< partial sums, each [M, in_stride]
        index_t num_inputs;               ///< 1..kMaxInputs
        index_t in_stride;
        const bf16_t* first_w;   ///< kInputScaled: post_feedforward_layernorm.weight [kN]
        float first_eps;         ///< 1e-8 for both post norms
        const float* gate_alpha; ///< [kN], mk_residual_gate_coeffs of the gate vector
        const float* gate_beta;  ///< [kN]
        const bf16_t* residual;  ///< [M, residual_stride]
        index_t residual_stride;
        bf16_t* x_out; ///< new residual [M, x_stride]; may alias residual
        index_t x_stride;
        const bf16_t* next_w; ///< CenteredRMSNorm weight of the consumer [kN]
        float next_eps;       ///< 1e-5
        bf16_t* h_out;        ///< [M, h_stride], or null
        index_t h_stride;
        index_t M;
    };

    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a) { return a.M; }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args& a) { return a.M; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args&, index_t) { return 1; }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t work) { return work; }
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args&, index_t work)
    {
        return make_tuple(work, work + 1);
    }

    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        bool ok = a.M > 0 && a.num_inputs >= 1 && a.num_inputs <= kMaxInputs && a.gate_alpha &&
                  a.gate_beta && a.residual && a.x_out && a.in_stride >= kN &&
                  a.in_stride % 8 == 0 && a.residual_stride >= kN && a.residual_stride % 8 == 0 &&
                  a.x_stride >= kN && a.x_stride % 8 == 0 &&
                  (a.h_out == nullptr || (a.next_w && a.h_stride >= kN && a.h_stride % 8 == 0)) &&
                  (kFirst != MkFirstNorm::kInputScaled || a.first_w != nullptr);
        for(index_t i = 0; i < a.num_inputs && ok; ++i)
            ok = a.in[i] != nullptr;
        return ok;
    }

    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args& a, index_t row, void* smem, const Token&)
    {
        RunRow<false>(a, row, smem, false);
    }

    /// The megakernel's two passes over the row (kHasDryRun).
    template <typename Token>
    CK_TILE_DEVICE static void
    Run(const Args& a, index_t row, void* smem, const Token&, megakernel_dry pass)
    {
        RunRow<true>(a, row, smem, pass.dry);
    }

    private:
    /// The row. kCanBeDry: `dry` is a run-time value, and a dry pass does the same loads and math
    /// and stores nothing. Else `dry` is unused and the code is that of a phase without dry runs.
    template <bool kCanBeDry>
    CK_TILE_DEVICE static void RunRow(const Args& a, index_t row, void* smem, bool dry)
    {
        float* lds = static_cast<float*>(smem);

        // Sum of the partials, then the bf16 tensor HF sees.
        auto v = Tile::Load(a.in[0], a.M, a.in_stride, row);
        static_for<1, kMaxInputs, 1>{}([&](auto i) {
            if(i.value < a.num_inputs)
            {
                const auto t = Tile::Load(a.in[i.value], a.M, a.in_stride, row);
                tile_elementwise_inout([](float& x, float y) { x += y; }, v, t);
            }
        });
        if constexpr(kFirst == MkFirstNorm::kInputScaled)
        {
            const auto w = Tile::Load(a.first_w);
            tile_elementwise_inout(
                [](float& x, float g) { x = mk_round_bf16(mk_round_bf16(x) * mk_one_plus_w(g)); },
                v,
                w);
        }
        else
        {
            tile_elementwise_inout([](float& x) { x = mk_round_bf16(x); }, v);
        }
        const float ss = Tile::Reduce(v, lds, ReduceOp::SquareAdd{}, ReduceOp::Add{});
        const float r  = rsqrtf(ss * (1.f / kN) + a.first_eps);

        // Residual gate; v becomes x.
        {
            const auto res   = Tile::Load(a.residual, a.M, a.residual_stride, row);
            const auto alpha = Tile::Load(a.gate_alpha);
            const auto beta  = Tile::Load(a.gate_beta);
            tile_elementwise_inout(
                [r](float& x, float res_, float alpha_, float beta_) {
                    const float an = mk_round_bf16(x * r);
                    x              = mk_round_bf16(alpha_ * res_ + beta_ * an);
                },
                v,
                res,
                alpha,
                beta);
        }
        if constexpr(kCanBeDry)
        {
            if(!dry)
                Tile::StoreBf16(a.x_out, a.M, a.x_stride, row, v);
        }
        else
        {
            Tile::StoreBf16(a.x_out, a.M, a.x_stride, row, v);
        }

        if(a.h_out == nullptr)
            return;
        const float ss2 =
            Tile::Reduce(v, lds + Base::kWarps, ReduceOp::SquareAdd{}, ReduceOp::Add{});
        const float r2 = rsqrtf(ss2 * (1.f / kN) + a.next_eps);
        const auto w   = Tile::Load(a.next_w);
        tile_elementwise_inout([r2](float& x, float g) { x = (x * r2) * mk_one_plus_w(g); }, v, w);
        if constexpr(kCanBeDry)
        {
            if(!dry)
                Tile::StoreBf16(a.h_out, a.M, a.h_stride, row, v);
        }
        else
        {
            Tile::StoreBf16(a.h_out, a.M, a.h_stride, row, v);
        }
    }
};

/// Arguments of MkNormQuantPhase (the same type for every kQuant).
struct MkNormQuantArgs
{
    const bf16_t* in; ///< pooler output [M, in_stride]
    index_t in_stride;
    const bf16_t* w; ///< pre_expert_norm.weight [kN]
    float eps;       ///< 1e-5
    bf16_t* p_out;   ///< normed rows [M, p_stride] bf16, or null
    index_t p_stride;
    void* q_out;      ///< quantised rows, q_stride bytes apart (unused for kNone)
    index_t q_stride; ///< bytes
    void* scale_out;  ///< kFp8Row: fp32 [M]; MX: e8m0 bytes [M, scale_stride]
    index_t scale_stride;
    index_t M;
};

template <index_t kN_, index_t kNumWarps_, MkActQuant kQuant_>
struct MkNormQuantPhase : impl::mk_row_phase_base<kNumWarps_>
{
    using Base = impl::mk_row_phase_base<kNumWarps_>;
    using Tile = mk_row_tile<kN_, kNumWarps_>;

    static constexpr index_t kN = kN_;
    using Base::kBlockSize;
    static constexpr MkActQuant kQuant = kQuant_;
    static constexpr index_t kChunks   = Tile::kChunks;
    static constexpr bool kMx = kQuant == MkActQuant::kMxFp8 || kQuant == MkActQuant::kMxFp4;
    /// Bytes of q per element row.
    static constexpr index_t kQRowBytes = kQuant == MkActQuant::kMxFp4 ? kN / 2 : kN;

    using Args = MkNormQuantArgs;

    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a) { return a.M; }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args& a) { return a.M; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args&, index_t) { return 1; }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t work) { return work; }
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args&, index_t work)
    {
        return make_tuple(work, work + 1);
    }

    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        bool ok = a.M > 0 && a.in && a.w && a.in_stride >= kN && a.in_stride % 8 == 0 &&
                  (a.p_out == nullptr || (a.p_stride >= kN && a.p_stride % 8 == 0));
        if constexpr(kQuant != MkActQuant::kNone)
            ok = ok && a.q_out && a.scale_out && a.q_stride >= kQRowBytes && a.q_stride % 16 == 0;
        if constexpr(kMx)
            ok = ok && a.scale_stride >= kN / 32;
        return ok;
    }

    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args& a, index_t row, void* smem, const Token&)
    {
        float* lds = static_cast<float*>(smem);

        // p = CenteredRMSNorm(in), the bf16 tensor HF sees.
        auto v         = Tile::Load(a.in, a.M, a.in_stride, row);
        const float ss = Tile::Reduce(v, lds, ReduceOp::SquareAdd{}, ReduceOp::Add{});
        const float r  = rsqrtf(ss * (1.f / kN) + a.eps);
        const auto w   = Tile::Load(a.w);
        tile_elementwise_inout(
            [r](float& x, float g) { x = mk_round_bf16((x * r) * mk_one_plus_w(g)); }, v, w);
        if(a.p_out != nullptr)
            Tile::StoreBf16(a.p_out, a.M, a.p_stride, row, v);

        if constexpr(kQuant == MkActQuant::kFp8Row)
        {
            const float amax =
                Tile::Reduce(v, lds + Base::kWarps, ReduceOp::AbsMax{}, ReduceOp::Max{});
            const float inv = amax > 0.f ? 448.f / amax : 1.f;
            if(get_thread_id() == 0)
                static_cast<float*>(a.scale_out)[row] = amax > 0.f ? amax / 448.f : 1.f;
            // amax * inv is 448 up to rounding, so nothing here needs to saturate.
            typename Tile::template Tensor<fp8_t> q;
            static_for<0, kChunks, 1>{}([&](auto k) {
                q.get_thread_buffer().template set_as<fp8x8_t>(
                    k,
                    fp32x8_to_fp8x8(v.get_thread_buffer().template get_as<fp32x8_t>(k) * inv, 1.f));
            });
            auto window = Tile::MakeWindow(static_cast<fp8_t*>(a.q_out), a.M, a.q_stride, row);
            store_tile(window, q);
        }
        else if constexpr(kMx)
        {
            // One MX block is the 32 columns of 4 consecutive lanes' chunk: its scale from the
            // block's amax, then ck_tile's 8-wide conversion with that scale as the operand.
            constexpr index_t kEmax = kQuant == MkActQuant::kMxFp8 ? 8 : 2;
            using ScaleTile         = mk_row_group_tile<kN / 32, Base::kWarps, 4>;
            using Fp4Tile           = mk_row_tile<kN / 2, Base::kWarps, 4>;
            // ck_tile's buffer store takes the scales as raw bytes (e8m0_raw_t), not as e8m0_t.
            typename ScaleTile::template Tensor<e8m0_raw_t> scales;
            typename Tile::template Tensor<fp8_t> q8;
            typename Fp4Tile::template Tensor<pk_fp4_raw_t> q4;
            static_for<0, kChunks, 1>{}([&](auto k) {
                const fp32x8_t x = v.get_thread_buffer().template get_as<fp32x8_t>(k);
                float m          = 0.f;
                static_for<0, 8, 1>{}([&](auto j) { m = fmaxf(m, fabsf(x[j.value])); });
                m                                   = mk_group_max<4>(m);
                const e8m0_t e                      = mk_mx_scale_e8m0<kEmax>(m);
                scales.get_thread_buffer()(k.value) = e.get();
                if constexpr(kQuant == MkActQuant::kMxFp8)
                    q8.get_thread_buffer().template set_as<fp8x8_t>(
                        k, fp32x8_to_fp8x8(x, static_cast<float>(e)));
                else
                    q4.get_thread_buffer().template set_as<pk_fp4x4_t>(
                        k, fp32x8_to_pk_fp4(x, static_cast<float>(e)));
            });
            auto scale_window = ScaleTile::MakeWindow(
                static_cast<e8m0_raw_t*>(a.scale_out), a.M, a.scale_stride, row);
            store_tile(scale_window, scales);
            if constexpr(kQuant == MkActQuant::kMxFp8)
            {
                auto window = Tile::MakeWindow(static_cast<fp8_t*>(a.q_out), a.M, a.q_stride, row);
                store_tile(window, q8);
            }
            else
            {
                auto window =
                    Fp4Tile::MakeWindow(static_cast<pk_fp4_raw_t*>(a.q_out), a.M, a.q_stride, row);
                store_tile(window, q4);
            }
        }
    }
};

} // namespace ck_tile
