// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_policy.hpp"

// qr_tdm_pingpong's gemms, register layouts and LDS descriptors: qr_tdm's policy
// (BlockFmhaPipelineQRKSVSTdmDefaultPolicy, whose LDS helpers it shares) extended to the key
// split over warps, quantized P and dropout.

namespace ck_tile {

namespace detail {

// qr_tdm_pingpong applies the logits soft cap itself, with qr_tdm_apply_logits_soft_cap,
// instead of through an attention variant, and implements only its tanh form: a build selecting
// another CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT must not let their results differ from the
// other pipelines', so they refuse it.
inline constexpr bool kQrTdmLogitsSoftCapIsTanh =
    CK_TILE_ATTENTION_LOGITS_SOFT_CAP_DEFAULT == CK_TILE_ATTENTION_LOGITS_SOFT_CAP_TANH;

// The soft cap of the exp2-domain attention variant (LogitsSoftCap<true>: scale_s carries
// log2(e)) on every score, applied after scale_s and before the bias (the reference's order).
// The variant's parameters take a mask they do not use here.
template <typename SaccTile>
CK_TILE_DEVICE void qr_tdm_apply_logits_soft_cap(SaccTile& s_acc,
                                                 float scale_s,
                                                 float logits_soft_cap,
                                                 float logits_soft_cap_rcp)
{
    constexpr struct
    {
    } kNoMask{};
    const LogitsSoftCapParams<decltype(kNoMask), true> params{
        kNoMask, scale_s, logits_soft_cap, logits_soft_cap_rcp};
    tile_elementwise_inout(
        [&](auto& x) { x = LogitsSoftCap<true>{}.LogitsTransform(params, x, 0, 0, 0); }, s_acc);
}

// A block gemm policy's warp gemm hook that keeps the B fragments of the last kFragments warp
// gemms alive until the next one, by an empty use of their registers ahead of it (one 32-bit
// operand a dword): a B read issued after a WMMA then takes other registers than the ones
// that WMMA has just read.
template <typename BWarpTensor, index_t kFragments>
struct QrTdmPingPongKeepBFragments
{
    template <index_t W>
    CK_TILE_DEVICE void BeforeWarpGemm(number<W>) const
    {
        static_for<0, (W < kFragments ? W : kFragments), 1>{}([&](auto i) { KeepAlive(kept[i]); });
    }
    template <index_t W>
    CK_TILE_DEVICE void AfterWarpGemm(number<W>, const BWarpTensor& b_warp_tensor)
    {
        constexpr index_t kOlder = W < kFragments - 1 ? W : kFragments - 1;
        static_for<0, kOlder, 1>{}([&](auto i) {
            constexpr index_t j = kOlder - i;
            kept[j]             = kept[j - 1];
        });
        kept[0] = b_warp_tensor;
    }

    private:
    CK_TILE_DEVICE static void KeepAlive(const BWarpTensor& t)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto& buffer        = t.get_thread_buffer();
        constexpr index_t kDwords = sizeof(buffer) / 4;
        using Dwords              = ext_vector_t<float, kDwords>;
        const Dwords dwords       = bit_cast<Dwords>(buffer);
#pragma unroll
        for(index_t i = 0; i < kDwords; ++i)
        {
            const float dword = dwords[i];
            asm volatile("" : : "v"(dword));
        }
#else
        ignore = t;
#endif
    }

    BWarpTensor kept[kFragments];
};

// The TDM load configuration of an LDS region padded as PaddingConfig.
template <typename PaddingConfig>
CK_TILE_DEVICE TDMConfig make_tdm_config()
{
    using Raw = EncodedTdmPadding<PaddingConfig>;
    TDMConfig config;
    config.pad_enable              = Raw::kEnabled;
    config.pad_config.pad_amount   = Raw::kPadAmount;
    config.pad_config.pad_interval = Raw::kPadInterval;
    return config;
}

// Problem::kHasDropout, false for a problem without one (the split-KV problem: no dropout).
template <typename Problem, typename = void>
struct qr_tdm_problem_has_dropout : std::false_type
{
};

template <typename Problem>
struct qr_tdm_problem_has_dropout<Problem, std::void_t<decltype(Problem::kHasDropout)>>
    : std::bool_constant<Problem::kHasDropout>
{
};

// The LDS of dropout's randval shuffle (BlockDropout::Run) with the policy's QK gemm, 0
// without dropout: the TDM arenas end with it.
template <typename Problem, typename Policy>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_randval_lds_bytes()
{
    if constexpr(qr_tdm_problem_has_dropout<Problem>::value)
        return BlockDropout::MakeRandValLdsBlockDescriptor<
                   remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>>()
            .get_element_space_size();
    else
        return 0;
}

} // namespace detail

// qr_tdm's policy with qr_tdm_pingpong's gemms and the register layouts and LDS descriptors
// that follow from them; the alignments, the Q/K DRAM distributions and the Q/K/S LDS
// descriptors are qr_tdm's.
struct BlockFmhaPipelineQRKSVSTdmPingPongBasePolicy : BlockFmhaPipelineQRKSVSTdmDefaultPolicy
{
    // The bias tile follows the scores of this policy's QK gemm (the base policy's would
    // name the generic MX block gemm at MX scales).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentBias()
    {
        using BlockGemm       = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        constexpr auto config = BlockGemm::Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WarpGemm        = remove_cvref_t<decltype(config.template at<0>())>;
        return WarpGemm::WarpGemmAttribute::Impl::kCM1PerLane;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQRegTileDistribution()
    {
        // gemm_0's A operand over the whole Q row (the gemm's slices of it), read M first,
        // then K: the same data consume order as the gemm
        using BlockGemm = remove_cvref_t<
            decltype(GetQKBlockGemm<Problem, Problem::BlockFmhaShape::kSubQKHeaddim>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeABlockDistributionEncode())>{});
    }

    // The warps of gemm_1 on K (Gemm1BlockWarps' third entry): each warp takes its own
    // range of a trip's keys through both gemms and its own softmax.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool IsKeySplitOverWarps()
    {
        return Problem::BlockFmhaShape::Gemm1BlockWarps::at(number<2>{}) > 1;
    }

    // (kK: the gemm's K, a QK slice; MakeQRegTileDistribution takes the whole Q row's)
    template <typename Problem, index_t kK = Problem::BlockFmhaShape::kK0>
    CK_TILE_HOST_DEVICE static constexpr auto GetQKBlockGemm()
    {
        using GemmProblem = BlockGemmProblem<
            typename Problem::QDataType,
            typename Problem::KDataType,
            typename Problem::SaccDataType,
            Problem::kBlockSize,
            TileGemmShape<sequence<Problem::BlockFmhaShape::kM0, Problem::BlockFmhaShape::kN0, kK>,
                          typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                          typename Problem::BlockFmhaShape::Gemm0WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::QDataType,
                                            typename Problem::KDataType,
                                            typename Problem::SaccDataType,
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<0>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<1>{}),
                                            Problem::BlockFmhaShape::Gemm0WarpTile::at(number<2>{}),
                                            true>;

        // gemm_1 on the warps' own key ranges (warps on K) takes gemm_0's warps on N whole
        // ranges of keys
        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::QDataType,
                                                typename Problem::KDataType,
                                                typename Problem::SaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm0BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::MNK,
                                                IsKeySplitOverWarps<Problem>()>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    // (kK: the gemm's K, a PV slice; MakePRegTileDistribution takes the whole trip's)
    template <typename Problem, index_t kK = Problem::BlockFmhaShape::kK1>
    CK_TILE_HOST_DEVICE static constexpr auto GetPVBlockGemm()
    {
        using GemmProblem = BlockGemmProblem<
            typename Problem::PDataType,
            typename Problem::VDataType,
            typename Problem::OaccDataType,
            Problem::kBlockSize,
            TileGemmShape<sequence<Problem::BlockFmhaShape::kM0, Problem::BlockFmhaShape::kN1, kK>,
                          typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                          typename Problem::BlockFmhaShape::Gemm1WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::PDataType,
                                            typename Problem::VDataType,
                                            typename Problem::OaccDataType,
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<0>{}),
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<1>{}),
                                            Problem::BlockFmhaShape::Gemm1WarpTile::at(number<2>{}),
                                            true,
                                            false,
                                            false,
                                            WGAttrNumAccessEnum::Default>;

        // 16-bit d128's 128-key trips keep the V fragments of three WMMAs back alive: the next
        // slice's reads then leave the registers the last WMMAs read (expert scheduling mode
        // waits for a WMMA before a read into its source), with the K reads one slice ahead
        // (the pipeline's kKReadsTwoSlicesAhead).
        constexpr bool kKeepV =
            Problem::BlockFmhaShape::kQKHeaddim == 128 && Problem::BlockFmhaShape::kM0 == 128 &&
            Problem::BlockFmhaShape::kN0 == 128 && sizeof(typename Problem::VDataType) == 2;
        using WarpGemmHook = std::conditional_t<
            kKeepV,
            detail::QrTdmPingPongKeepBFragments<typename WarpGemm::BWarpTensor, 3>,
            BlockGemmARegBRegCRegV2NoWarpGemmHook>;
        using BlockGemmPolicy =
            BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::PDataType,
                                                typename Problem::VDataType,
                                                typename Problem::OaccDataType,
                                                typename Problem::BlockFmhaShape::Gemm1BlockWarps,
                                                WarpGemm,
                                                GemmLoopOrder::KMN,
                                                false,
                                                IsKeySplitOverWarps<Problem>(),
                                                WarpGemmHook>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKRegTileDistribution()
    {
        // gemm_0's B operand, read N first, then K: the same data consume order as the gemm
        using BlockGemm = remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeBBlockDistributionEncode())>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakePRegTileDistribution()
    {
        // gemm_1's A operand over the whole trip (its kN0 keys, the gemm's slices of them),
        // read M first, then K: the same data consume order as the gemm
        using BlockGemm =
            remove_cvref_t<decltype(GetPVBlockGemm<Problem, Problem::BlockFmhaShape::kN0>())>;
        return make_static_tile_distribution(
            remove_cvref_t<decltype(BlockGemm::MakeABlockDistributionEncode())>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVRegTileDistribution()
    {
        // gemm_1's B operand, read N first, then K: the same data consume order as the gemm
        using BlockGemm = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        constexpr auto v_block_dstr_encode =
            remove_cvref_t<decltype(BlockGemm::MakeBBlockDistributionEncode())>{};

        // V is read through the transposed LDS read
        return make_static_tile_distribution(typename InputTileDistributionTraits<
                                             decltype(v_block_dstr_encode),
                                             typename Problem::VDataType>::TransposedDstrEncode{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSizeS()
    {
        constexpr index_t NWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});

        // the warps on N exchange S, unless each softmaxes its own keys
        return NWarp > 1 && !IsKeySplitOverWarps<Problem>()
                   ? MakeSLdsBlockDescriptor<Problem>().get_element_space_size() *
                         sizeof(typename Problem::SaccDataType)
                   : 0;
    }
};

} // namespace ck_tile
