// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/common/tensor_layout.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/detail/fmha_cr_compute.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_problem.hpp"

namespace ck_tile {

// CR means conditional rescaling. A partial-sum guard avoids maximum reductions
// and output rescaling on the common softmax path.
template <int Sequence = 0, bool Short = false, bool FirstScore = false, int GridGroup = -1>
struct FmhaTdmCrTuning
{
    static constexpr int kSequence    = Sequence;
    static constexpr bool kShort      = Sequence ? Sequence <= 2048 : Short;
    static constexpr bool kFirstScore = Sequence ? Sequence <= 2048 : FirstScore;
    static constexpr int kQueryTiles  = 0;
    static constexpr int kKeyTiles    = 0;
    static constexpr int kGridGroup   = GridGroup;
};

// Reuse aligned dense schedules across batch sizes.
template <int QueryTiles, int KeyTiles = QueryTiles>
struct FmhaTdmCrTileTuning : FmhaTdmCrTuning<0, QueryTiles <= 16, QueryTiles <= 16>
{
    static_assert(QueryTiles > 0 && KeyTiles > 0);
    static constexpr int kQueryTiles = QueryTiles;
    static constexpr int kKeyTiles   = KeyTiles;
};

template <typename Problem_>
struct BlockFmhaPipelineQRKSVSTdmCr
{
    using Problem                        = remove_cvref_t<Problem_>;
    using BlockFmhaShape                 = typename Problem::BlockFmhaShape;
    using FmhaMask                       = typename Problem::FmhaMask;
    using Arguments                      = detail::fmha_cr::Arguments;
    static constexpr const char* name    = "qr_tdm_cr";
    static constexpr index_t kM0         = BlockFmhaShape::kM0;
    static constexpr index_t kN0         = BlockFmhaShape::kN0;
    static constexpr index_t kBlockSize  = kM0 == 256 ? 256 : 128;
    static constexpr index_t kBlockPerCu = 1;
    static constexpr bool kStoreLSE      = Problem::kStoreLSE;
    static constexpr bool kCausal        = FmhaMask::IsMasking;

    using QDataType                             = typename Problem::QDataType;
    using KDataType                             = typename Problem::KDataType;
    using VDataType                             = typename Problem::VDataType;
    using PDataType                             = typename Problem::PDataType;
    using ODataType                             = typename Problem::ODataType;
    using SaccDataType                          = typename Problem::SaccDataType;
    using BiasDataType                          = typename Problem::BiasDataType;
    using LSEDataType                           = typename Problem::LSEDataType;
    using RandValOutputDataType                 = typename Problem::RandValOutputDataType;
    using AttentionVariant                      = typename Problem::AttentionVariant;
    using VLayout                               = typename BlockFmhaShape::VLayout;
    using CrBasePipeline                        = BlockFmhaPipelineQRKSVSTdmCr;
    static constexpr bool kUsesCompactArguments = false;
    static constexpr bool kCompactGqa           = false;
    using Tuning                                = FmhaTdmCrTuning<>;
    struct Policy
    {
        static constexpr bool AsyncCopy = false;
    };
    static constexpr bool kUsesUntransposedVKernelPath = true;
    static constexpr bool kIgnoreFastExp2              = true;
    static constexpr int kN1                           = BlockFmhaShape::kN1;
    static constexpr bool kIsGroupMode                 = Problem::kIsGroupMode;
    static constexpr bool kPadSeqLenQ                  = Problem::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK                  = Problem::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ                 = Problem::kPadHeadDimQ;
    static constexpr bool kPadHeadDimV                 = Problem::kPadHeadDimV;
    static constexpr bool kHasLogitsSoftCap            = Problem::kHasLogitsSoftCap;
    static constexpr bool kHasDropout                  = Problem::kHasDropout;
    static constexpr bool kHasSink                     = Problem::kHasSink;
    static constexpr auto BiasEnum                     = Problem::BiasEnum;
    static constexpr int kHeadDim                      = BlockFmhaShape::kQKHeaddim;
    static constexpr int kQKHeaddim                    = kHeadDim;
    static constexpr int kValueDim                     = BlockFmhaShape::kN1;
    static constexpr bool kCompact                     = kM0 == kN0 || (kM0 == 256 && kN0 == 128);
    static_assert(std::is_same_v<QDataType, bf16_t> && std::is_same_v<KDataType, bf16_t> &&
                  std::is_same_v<VDataType, bf16_t> && std::is_same_v<PDataType, bf16_t> &&
                  std::is_same_v<ODataType, bf16_t>);
    static_assert(kHeadDim == 128 && kValueDim == 128);
    static_assert(!kIsGroupMode && !kStoreLSE && !kPadSeqLenQ && !kPadSeqLenK && !kPadHeadDimQ &&
                  !kPadHeadDimV && !kHasDropout && !kHasLogitsSoftCap && !kHasSink &&
                  BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !Problem::kSkipMinSeqlenQ);
    static_assert((kM0 == 128 && kN0 == 128) ||
                  (kM0 == 256 && kN0 == 128 && !kPadSeqLenQ && !kPadSeqLenK));
    static_assert(BlockFmhaShape::kK0 == 32 && BlockFmhaShape::kK1 == 32 &&
                  BlockFmhaShape::NumWarps == (kM0 == 256 ? 8 : 4));
    static_assert(std::is_same_v<typename Problem::SaccDataType, float> &&
                  std::is_same_v<typename Problem::OaccDataType, float> &&
                  std::is_same_v<typename Problem::LSEDataType, float>);
    static_assert(Problem::kBlockPerCu == kBlockPerCu);
    static_assert(Problem::QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE);
    static_assert(std::is_same_v<typename BlockFmhaShape::VLayout, tensor_layout::gemm::RowMajor>);

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return (kM0 == 256 ? 4 : 2) * kN0 *
               (detail::fmha_cr::LdsLayout<kHeadDim, 16>::kPitch +
                detail::fmha_cr::LdsLayout<kValueDim, 32>::kPitch) *
               2;
    }

    template <typename Kargs>
    CK_TILE_DEVICE static auto GetTileIndex(const Kargs& a)
    {
        const int tiles = gridDim.x;
        int linear      = blockIdx.x + tiles * blockIdx.y;
        int bh, tile;
        if constexpr(kCausal)
        {
            const int per_batch = tiles * a.num_head_q;
            const int within    = linear % per_batch;
            bh                  = linear / per_batch * a.num_head_q + within % a.num_head_q;
            tile                = tiles - 1 - within / a.num_head_q;
        }
        else
        {
            const int total = tiles * gridDim.y, xcd = linear % 8;
            linear = xcd * (total / 8) + min(xcd, total % 8) + linear / 8;
            bh     = linear / tiles;
            tile   = linear % tiles;
        }
        bh   = amd_wave_read_first_lane(bh);
        tile = amd_wave_read_first_lane(tile);
        return make_tuple(tile, 0, bh % a.num_head_q, bh / a.num_head_q);
    }

    template <typename NativeTuning = Tuning, typename Kargs>
    CK_TILE_DEVICE static void RunPrepared(const Kargs& a,
                                           int tile,
                                           int,
                                           int,
                                           const QDataType* q,
                                           const KDataType* k,
                                           const VDataType* v,
                                           ODataType* o,
                                           long_index_t,
                                           long_index_t)
    {
        detail::fmha_cr::StridedArguments x{};
        x.q = q;
        x.k = k;
        x.v = v;
        x.o = o;
        // The shared kernel has already selected the batch and Q/KV heads.
        x.heads      = 1;
        x.query_tile = tile;
        x.sq         = a.seqlen_q;
        x.sk         = a.seqlen_k;
        x.scale      = a.scale_s;
        x.stride_q   = a.stride_q;
        x.stride_k   = a.stride_k;
        x.stride_v   = a.stride_v;
        x.stride_o   = a.stride_o;
        if constexpr(kCausal)
        {
            x.mask_type = static_cast<int>(a.mask_type);
            x.left      = a.window_size_left;
            x.right     = a.window_size_right;
        }
        Run<NativeTuning>(x);
    }

    // Keep QK/PV, the LDS shuffle, and the TDM O epilogue in one scheduling
    // region to preserve register allocation.
    template <typename Tuning, typename Args>
    CK_TILE_DEVICE static void Run(Args a)
    {
        constexpr bool compact = std::is_same_v<Args, Arguments> ||
                                 std::is_same_v<Args, detail::fmha_cr::DenseGqaArguments> ||
                                 std::is_same_v<Args, detail::fmha_cr::CausalArguments>;
        static_assert(kM0 != 256 || (compact && std::is_same_v<Tuning, FmhaTdmCrTuning<>>));
        if constexpr(!compact)
        {
            constexpr int unroll = 1;
            detail::fmha_cr::run<kCausal,
                                 true,
                                 false,
                                 false,
                                 0,
                                 0,
                                 0,
                                 unroll,
                                 false,
                                 1,
                                 1,
                                 true,
                                 kM0,
                                 Args,
                                 0,
                                 0,
                                 kN0>(a);
        }
        else
        {
            constexpr int S              = Tuning::kSequence;
            constexpr int query_tiles    = Tuning::kQueryTiles;
            constexpr bool aligned_tiles = query_tiles && Tuning::kKeyTiles;
            constexpr int group          = Tuning::kGridGroup >= 0             ? Tuning::kGridGroup
                                           : aligned_tiles && query_tiles == 4 ? 32
                                           : Tuning::kShort                    ? 16
                                                                               : 0;
            constexpr int padding        = S || Tuning::kShort ? 0 : 4;
            constexpr int unroll = aligned_tiles && query_tiles == 16 && Tuning::kKeyTiles == 8 ? 8
                                   : aligned_tiles                                              ? 4
                                   : S ? (kCausal ? (S == 512 ? 1 : 2) : 4)
                                       : 1;
            constexpr int qk_priority      = S && kCausal && S == 512 ? 2 : 1;
            constexpr int pv_priority      = aligned_tiles
                                                 ? (query_tiles <= 5 || query_tiles == 16 ? 1 : 0)
                                             : !S || S == 512 || kCausal ? 1
                                                                         : 0;
            constexpr bool set_pv_priority = aligned_tiles || !S || kCausal || S != 2048;
            constexpr bool peel_causal     = kCausal && !Problem::kPadSeqLenK && kM0 == kN0 &&
                                         ((S && S != 512) || (!S && Tuning::kFirstScore));
            detail::fmha_cr::run<kCausal,
                                 Problem::kPadSeqLenK,
                                 !Problem::kPadSeqLenQ,
                                 !kCausal && Tuning::kFirstScore,
                                 group,
                                 padding,
                                 S,
                                 unroll,
                                 peel_causal,
                                 qk_priority,
                                 pv_priority,
                                 set_pv_priority,
                                 kM0,
                                 Args,
                                 query_tiles,
                                 Tuning::kKeyTiles,
                                 kN0>(a);
        }
    }
};

template <typename Pipeline, typename Tuning_, bool Gqa = false>
struct FmhaTdmCrCompactPipelineVariant : Pipeline
{
    using Arguments = std::conditional_t<
        Pipeline::kM0 == 256 && Pipeline::kCausal,
        detail::fmha_cr::CausalArguments,
        std::conditional_t<Gqa, detail::fmha_cr::DenseGqaArguments, typename Pipeline::Arguments>>;
    using Tuning                                = Tuning_;
    static constexpr bool kUsesCompactArguments = true;
    static constexpr bool kCompactGqa = Gqa || (Pipeline::kM0 == 256 && Pipeline::kCausal);
    static_assert(Pipeline::kCompact);
    static_assert(!Gqa || Pipeline::kM0 == 256);
    static_assert(Pipeline::kM0 != 256 || std::is_same_v<Tuning, FmhaTdmCrTuning<>>);
    CK_TILE_DEVICE static void RunCompact(Arguments a) { Pipeline::template Run<Tuning>(a); }
};

} // namespace ck_tile
