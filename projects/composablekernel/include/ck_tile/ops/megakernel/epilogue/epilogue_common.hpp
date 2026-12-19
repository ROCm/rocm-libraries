// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/reduce/block/block_reduce2d.hpp"
#include "ck_tile/ops/reduce/block/block_reduce2d_problem.hpp"

namespace ck_tile {

/// @file
/// Shared pieces of the target model's fused epilogues (row-wise elementwise math around the
/// GEMMs at decode M): model constants, bf16 rounding, lane-group and workgroup reductions,
/// 16-byte row-chunk loads and stores, and the MX block scale rule. The fp8 / MXFP8 / MXFP4
/// encoders are ck_tile's (fp32x8_to_fp8x8, fp32x8_to_pk_fp4).
///
/// Numerics: math is fp32 and every value is rounded to bf16 where the HF reference
/// (the model's modeling file) produces a bf16 tensor, so a CPU emulation of the reference matches
/// up to the last-ulp differences of rsqrt / exp / sin.

struct MkConstants
{
    static constexpr index_t kHidden    = 8192; // H
    static constexpr index_t kMoeHidden = 4096; // P, pooler output
    static constexpr index_t kHeadDim   = 64;

    static constexpr float kRmsEps         = 1e-5f; // qk_norm, o_norm, Centered norms
    static constexpr float kPostNormEps    = 1e-8f; // post_attention / post_feedforward norms
    static constexpr float kQkScale        = 5.4730064863875f;
    static constexpr float kRopeTheta      = 5e5f;
    static constexpr float kGateTemp       = 0.3f;
    static constexpr float kGateAlphaFloor = 1e-3f;
};

/// fp32 -> bf16 (round to nearest even) -> fp32.
CK_TILE_HOST_DEVICE float mk_round_bf16(float x)
{
    return static_cast<float>(float_to_bf16<bf16_rounding_mode::standard>(x));
}

/// Device: v_exp + v_rcp (~1 ulp), the result is rounded to bf16 by every caller. Host: exact.
CK_TILE_HOST_DEVICE float mk_sigmoid(float x)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(1.f + __expf(-x));
#else
    return 1.f / (1.f + expf(-x));
#endif
}

/// bf16(1 + w): HF computes (1.0 + weight) in the weight's dtype (bf16) before .float().
/// @p w is a bf16 weight widened to fp32.
CK_TILE_HOST_DEVICE float mk_one_plus_w(float w) { return mk_round_bf16(1.f + w); }

/// ResidualGate coefficients, out = alpha * residual + beta * h, from the fp32 gate vector.
/// They depend on the weights only: compute them once at weight-load time.
CK_TILE_HOST void mk_residual_gate_coeffs(const float* gate, index_t n, float* alpha, float* beta)
{
    for(index_t i = 0; i < n; ++i)
    {
        const float w = gate[i] / MkConstants::kGateTemp;
        beta[i]       = 1.f / (1.f + std::exp(-w));
        alpha[i]      = std::sqrt(
            std::max(1.f / (1.f + std::exp(w)) * (1.f + beta[i]), MkConstants::kGateAlphaFloor));
    }
}

// ---------------------------------------------------------------------------------------------
// Reductions. Lanes of a group are consecutive and the group size is a power of two; every lane
// of the group must be active.

template <index_t kLanes, typename F>
CK_TILE_DEVICE float mk_group_reduce(float v, F op)
{
    static_assert(kLanes >= 1 && kLanes <= 64 && (kLanes & (kLanes - 1)) == 0);
    const index_t lane = get_lane_id();
    static_for<0, integer_log2_floor(kLanes), 1>{}([&](auto i) {
        constexpr index_t mask = 1 << i.value;
        v                      = op(v, warp_shuffle(v, static_cast<uint32_t>(lane ^ mask)));
    });
    return v;
}

template <index_t kLanes>
CK_TILE_DEVICE float mk_group_sum(float v)
{
    return mk_group_reduce<kLanes>(v, [](float a, float b) { return a + b; });
}

template <index_t kLanes>
CK_TILE_DEVICE float mk_group_max(float v)
{
    return mk_group_reduce<kLanes>(v, [](float a, float b) { return fmaxf(a, b); });
}

/// Workgroup reduction through @p lds (kWarps floats). Collective; the result is in every
/// thread. Two calls must use different @p lds or be separated by a barrier.
template <index_t kWarps, typename F>
CK_TILE_DEVICE float mk_block_reduce(float v, float* lds, F op)
{
    v = mk_group_reduce<get_warp_size()>(v, op);
    if constexpr(kWarps > 1)
    {
        if(get_lane_id() == 0)
            lds[get_thread_id() / get_warp_size()] = v;
        block_sync_lds();
        v = lds[0];
        static_for<1, kWarps, 1>{}([&](auto i) { v = op(v, lds[i.value]); });
    }
    return v;
}

// ---------------------------------------------------------------------------------------------
// Row chunks: 8 consecutive elements (16 bytes of bf16) per lane.

CK_TILE_DEVICE void mk_load_bf16x8(const bf16_t* p, float (&x)[8])
{
    const bf16x8_t v = *c_style_pointer_cast<const bf16x8_t*>(p);
    static_for<0, 8, 1>{}([&](auto i) { x[i.value] = static_cast<float>(v[i.value]); });
}

CK_TILE_DEVICE void mk_load_f32x8(const float* p, float (&x)[8])
{
    const fp32x4_t a = *c_style_pointer_cast<const fp32x4_t*>(p);
    const fp32x4_t b = *c_style_pointer_cast<const fp32x4_t*>(p + 4);
    static_for<0, 4, 1>{}([&](auto i) {
        x[i.value]     = a[i.value];
        x[i.value + 4] = b[i.value];
    });
}

template <typename T>
CK_TILE_DEVICE void mk_load_x8(const T* p, float (&x)[8])
{
    if constexpr(std::is_same_v<T, float>)
        mk_load_f32x8(p, x);
    else
    {
        static_assert(std::is_same_v<T, bf16_t>, "row inputs are bf16 or fp32");
        mk_load_bf16x8(p, x);
    }
}

CK_TILE_DEVICE bf16x8_t mk_to_bf16x8(const float (&x)[8])
{
    bf16x8_t v;
    static_for<0, 8, 1>{}(
        [&](auto i) { v[i.value] = float_to_bf16<bf16_rounding_mode::standard>(x[i.value]); });
    return v;
}

CK_TILE_DEVICE void mk_store_bf16x8(bf16_t* p, const float (&x)[8])
{
    *c_style_pointer_cast<bf16x8_t*>(p) = mk_to_bf16x8(x);
}

// ---------------------------------------------------------------------------------------------
// Row tiles. A row phase handles one row of kN elements per work item with its whole workgroup.
// The row is a ck_tile tile: X = [row, column], column = ((k kWarps + wave) 64 + lane) kVec + j,
// so a thread holds Y = [1, k, j], kChunks chunks of kVec consecutive elements (8 bf16 = one
// 16-byte access). Loads and stores are load_tile / store_tile on a tile_window of the tensor,
// reductions are BlockReduce2d's: no address or lane index is computed by hand.

namespace impl {
template <index_t kN, index_t kWarps, index_t kVec>
CK_TILE_HOST_DEVICE constexpr auto mk_make_row_distribution()
{
    return make_static_tile_distribution(
        tile_distribution_encoding<
            sequence<>,
            tuple<sequence<1>,
                  sequence<kN / (kVec * kWarps * get_warp_size()), kWarps, get_warp_size(), kVec>>,
            tuple<sequence<2>, sequence<2>>, // wave, lane: both along the columns
            tuple<sequence<1>, sequence<2>>,
            sequence<1, 2, 2>, // the row, the chunk, the element of the chunk
            sequence<0, 0, 3>>{});
}

/// As above for a tensor with one element per kLanes consecutive lanes and chunk (the scale of
/// an MX block): the kLanes lanes hold copies of it.
template <index_t kN, index_t kWarps, index_t kLanes>
CK_TILE_HOST_DEVICE constexpr auto mk_make_row_group_distribution()
{
    return make_static_tile_distribution(
        tile_distribution_encoding<sequence<kLanes>,
                                   tuple<sequence<1>,
                                         sequence<kN * kLanes / (kWarps * get_warp_size()),
                                                  kWarps,
                                                  get_warp_size() / kLanes>>,
                                   tuple<sequence<2>, sequence<2, 0>>, // wave; lane = group *
                                                                       // kLanes + copy
                                   tuple<sequence<1>, sequence<2, 0>>,
                                   sequence<1, 2>, // the row, the chunk
                                   sequence<0, 0>>{});
}

template <typename Distribution_, index_t kN, index_t kVec>
struct mk_row_tile_base
{
    using Distribution = Distribution_;
    template <typename T>
    using Tensor = static_distributed_tensor<T, Distribution>;

    /// The window on row @p row of a [rows, stride] tensor (stride in elements).
    template <typename T>
    CK_TILE_DEVICE static auto MakeWindow(T* p, index_t rows, index_t stride, index_t row)
    {
        // One access per chunk where 16 bytes hold it, else 16 bytes per access.
        constexpr index_t kAccess = min(kVec, static_cast<index_t>(16 / sizeof(T)));
        const auto view =
            make_naive_tensor_view<address_space_enum::global>(p,
                                                               make_tuple(rows, number<kN>{}),
                                                               make_tuple(stride, number<1>{}),
                                                               number<kAccess>{},
                                                               number<1>{});
        return make_tile_window(
            view, make_tuple(number<1>{}, number<kN>{}), {row, 0}, Distribution{});
    }

    /// The window on a [kN] vector (a weight).
    template <typename T>
    CK_TILE_DEVICE static auto MakeWindow(T* p)
    {
        return MakeWindow(p, 1, kN, 0);
    }
};
} // namespace impl

template <index_t kN, index_t kWarps, index_t kVec = 8>
struct mk_row_tile
    : impl::mk_row_tile_base<decltype(impl::mk_make_row_distribution<kN, kWarps, kVec>()), kN, kVec>
{
    using Base = impl::
        mk_row_tile_base<decltype(impl::mk_make_row_distribution<kN, kWarps, kVec>()), kN, kVec>;
    using Base::MakeWindow;
    template <typename T>
    using Tensor = typename Base::template Tensor<T>;

    static constexpr index_t kBlockSize = kWarps * get_warp_size();
    static constexpr index_t kChunks    = kN / (kVec * kBlockSize);
    static_assert(kN % (kVec * kBlockSize) == 0,
                  "row width must be a multiple of kVec * kBlockSize");

    /// What BlockReduce2d's cross-wave step needs to know of the workgroup.
    struct BlockShape
    {
        static constexpr index_t BlockSize = kBlockSize;
    };
    using ReduceProblem = BlockReduce2dProblem<float, float, BlockShape>;

    /// Row @p row of a [rows, stride] tensor of bf16 or fp32, as fp32.
    template <typename T>
    CK_TILE_DEVICE static auto Load(const T* p, index_t rows, index_t stride, index_t row)
    {
        return cast_tile<float>(load_tile(MakeWindow(p, rows, stride, row)));
    }

    /// A [kN] vector of bf16 or fp32, as fp32.
    template <typename T>
    CK_TILE_DEVICE static auto Load(const T* p)
    {
        return cast_tile<float>(load_tile(MakeWindow(p)));
    }

    /// Stores the row as bf16, rounded to nearest even.
    CK_TILE_DEVICE static void
    StoreBf16(bf16_t* p, index_t rows, index_t stride, index_t row, const Tensor<float>& x)
    {
        auto window = MakeWindow(p, rows, stride, row);
        store_tile(window,
                   tile_elementwise_in(
                       [](float v) { return float_to_bf16<bf16_rounding_mode::standard>(v); }, x));
    }

    /// Reduction of the row over the workgroup: @p op folds a thread's elements into its
    /// partial, @p merge joins the partials (the lanes of a wave by an xor tree of shuffles, then
    /// the waves in order through kWarps words of LDS at @p smem). Collective; the result is in
    /// every thread.
    template <typename Op, typename Merge>
    CK_TILE_DEVICE static float
    Reduce(const Tensor<float>& x, void* smem, const Op& op, const Merge& merge)
    {
        BlockReduce2d<ReduceProblem> reduce;
        auto acc = reduce(x, Op::template GetIdentityValue<float>(), op);
        BlockReduce2dSync<ReduceProblem>{}(acc, merge);
        BlockReduce2dLinearCrossWarpSync<ReduceProblem>{}(acc, smem, merge);
        return acc.get_thread_buffer()[0];
    }
};

/// A row with one element per kLanes consecutive lanes and chunk (see impl).
template <index_t kN, index_t kWarps, index_t kLanes>
struct mk_row_group_tile
    : impl::mk_row_tile_base<decltype(impl::mk_make_row_group_distribution<kN, kWarps, kLanes>()),
                             kN,
                             1>
{
};

// ---------------------------------------------------------------------------------------------
// Encoders: ck_tile's 8-wide conversions, fp32x8_to_fp8x8 (core/numeric/float8_ext.hpp) and
// fp32x8_to_pk_fp4 (core/numeric/pk_fp4.hpp), one native instruction per 8 values on gfx1250.
// fp8 is OCP e4m3fn (gfx1250's native fp8); both round to nearest even. Their scale operand is a
// power of two (an MX block's scale, or 1) and the result is x / scale.

/// The 8 values of one lane's row chunk as ck_tile's fp32x8_t, each times @p mul.
CK_TILE_DEVICE fp32x8_t mk_to_fp32x8(const float (&x)[8], float mul = 1.f)
{
    fp32x8_t v;
    static_for<0, 8, 1>{}([&](auto i) { v[i.value] = x[i.value] * mul; });
    return v;
}

/// Shared exponent of an MX block for elements whose largest power of two is 2^kEmaxElem
/// (e4m3: 8, e2m1: 2). amax is first rounded at mantissa 1.75 (bits + 0x200000, as aiter's
/// dynamic_mxfp4_quant), so the scaled amax stays below the element max: e4m3 never saturates,
/// e2m1 saturates only in [6, 7). This rounding is the model's quantiser, not ck_tile's
/// (cast_tile_mx_wmma rounds amax / max(T) up to a power of two), so the rule stays here; the
/// result is ck_tile's e8m0_t, whose float value is the scale the encoders take.
template <index_t kEmaxElem>
CK_TILE_HOST_DEVICE e8m0_t mk_mx_scale_e8m0(float amax)
{
    const uint32_t bits = (bit_cast<uint32_t>(amax) + 0x200000u) & numeric_traits<float>::nan_mask;
    const int32_t e     = static_cast<int32_t>(bits >> numeric_traits<float>::mant) - kEmaxElem;
    return e8m0_t{static_cast<e8m0_raw_t>(e < 0 ? 0 : (e > 254 ? 254 : e))};
}

} // namespace ck_tile
