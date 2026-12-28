// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// FP8 batch-prefill page tile (fp8bf16): the data path of its policy
// (block_fmha_batch_prefill_pipeline_qr_ks_vs_tdm_sched_fp8_page_tile_policy.hpp) on one 128-key
// tile of a D64 P64 vectorized (x = 16) pool:
//  - the page-tile window writes the K and V tiles through a page table, one TDM box per wave;
//  - Q is loaded with the policy's Q distribution; K and V are read from the LDS tiles with the
//    policy's b64 reads; S = Q K^T is computed stage by stage; P = clamp(S, -16, 16) is converted
//    to FP8 and re-packed by the policy; O = P V.
// Integer-valued FP8 inputs keep every product and sum exact, so S and O must equal the host values
// bit for bit. Warp 0 records the LDS addresses of its reads: each wave-wide read must cover one
// contiguous 256-byte span of its tile (each of the 64 four-byte LDS banks once, no padding).
// Controls read K or V as whole 16-byte chunks, in the b128 order of AttrNumAccess::Double, which
// the Default-order WMMAs mis-pair: the K control must change S, the V control O alone. The probe
// also sums the rows of its P tile with the policy's SumQuantizedPRows (the row sum on the WMMA
// unit): they must equal the host's row sums of P exactly, and differ from its column sums (the
// control). A further kernel runs the policy's split softmax on the page-tile problem's score tile
// against the host.
// The tile is M128 (32-key QK stages), or M64 (64-key QK stages and the M64 split softmax) with
// CK_TILE_FMHA_FP8_OPERAND_LAYOUT_TEST_M64 1.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include "ck_tile/host.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_batch_prefill_qr_tdm_page_tile_window.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_batch_prefill_pipeline_qr_ks_vs_tdm_sched_fp8_page_tile_policy.hpp"
#include "fmha_test_common.hpp"

#ifndef CK_TILE_FMHA_FP8_OPERAND_LAYOUT_TEST_M64
#define CK_TILE_FMHA_FP8_OPERAND_LAYOUT_TEST_M64 0
#endif

namespace {

using namespace ck_tile;

constexpr bool kM64        = CK_TILE_FMHA_FP8_OPERAND_LAYOUT_TEST_M64 != 0;
constexpr index_t kPage    = 64;
constexpr index_t kHeadDim = 64;
constexpr index_t kTileM   = kM64 ? 64 : 128;
constexpr index_t kTileN   = 128;
using TypeConfig           = FmhaFwdTypeConfig<FmhaFwdFp8Bf16>;

template <index_t Page, BlockAttentionKVCacheMemoryLayoutEnum Layout>
struct ProblemFor
{
    using Shape = TileFmhaShape<sequence<kTileM, kTileN, kHeadDim, kHeadDim, kTileN, kHeadDim>,
                                sequence<4, 1, 1>,
                                sequence<16, 16, 64>,
                                sequence<4, 1, 1>,
                                sequence<16, 16, 128>,
                                true,
                                false>;
    using Traits =
        TileFmhaBatchPrefillTraits<true,
                                   true,
                                   false,
                                   false,
                                   false,
                                   BlockAttentionBiasEnum::NO_BIAS,
                                   false,
                                   false,
                                   false,
                                   BlockAttentionQuantScaleEnum::PERTENSOR,
                                   1,
                                   false,
                                   false,
                                   Page,
                                   Layout,
                                   BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                                   BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
    using type =
        BlockFmhaBatchPrefillPipelineProblem<typename TypeConfig::QDataType,
                                             typename TypeConfig::KDataType,
                                             typename TypeConfig::VDataType,
                                             typename TypeConfig::SaccDataType,
                                             typename TypeConfig::SMPLComputeDataType,
                                             typename TypeConfig::BiasDataType,
                                             typename TypeConfig::RandValOutputDataType,
                                             typename TypeConfig::LSEDataType,
                                             typename TypeConfig::PDataType,
                                             typename TypeConfig::OaccDataType,
                                             typename TypeConfig::ODataType,
                                             Shape,
                                             true,
                                             ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
                                             SimplifiedGenericAttentionMask<false>,
                                             false,
                                             Page,
                                             Traits>;
};

using Problem =
    typename ProblemFor<kPage, BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT>::type;
using Policy   = FmhaBatchPrefillFp8PageTilePolicyFor<Problem>;
using Geometry = typename Policy::Geometry;
using LinearProblem =
    typename ProblemFor<kPage, BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT>::type;
using LinearPolicy = FmhaBatchPrefillFp8PageTilePolicyFor<LinearProblem>;

// Each policy specialization accepts only its matching KV layout and rejects P16 pages.
static_assert(Policy::template IsSupportedProblem<Problem>());
static_assert(!Policy::template IsSupportedProblem<LinearProblem>());
static_assert(LinearPolicy::template IsSupportedProblem<LinearProblem>());
static_assert(!LinearPolicy::template IsSupportedProblem<Problem>());
static_assert(
    !Policy::template IsSupportedProblem<
        typename ProblemFor<16, BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT>::type>());
static_assert(
    !LinearPolicy::template IsSupportedProblem<
        typename ProblemFor<16, BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT>::type>());
static_assert(Problem::kVectorSize == 16);
// Arena: four unpadded 8 KB tiles (vectorized) or 16B-padded 10 KB tiles (linear).
static_assert(Policy::kLdsOffsetK0 == 0 && Policy::kLdsOffsetK1 == 8192 &&
              Policy::kLdsOffsetV0 == 16384 && Policy::kLdsOffsetV1 == 24576 &&
              Policy::kLdsArenaSize == 32768);
static_assert(LinearPolicy::kLdsOffsetK0 == 0 && LinearPolicy::kLdsOffsetK1 == 10240 &&
              LinearPolicy::kLdsOffsetV0 == 20480 && LinearPolicy::kLdsOffsetV1 == 30720 &&
              LinearPolicy::kLdsArenaSize == 40960);
// M128 walks QK in 32-key stages, M64 in 64-key stages (D5).
static_assert(Geometry::kQkStages == (kM64 ? 2 : 4) && Geometry::kQkSuColumns == (kM64 ? 64 : 32) &&
              Geometry::kPvStages == 1 && Geometry::kKSuLoadCount == (kM64 ? 16 : 8) &&
              Geometry::kVStageLoadCount == 32);
static_assert(Policy::Schedule::kNumQkStages == (kM64 ? 2 : 4) &&
              Policy::Schedule::kNumPvStages == 1);
// Options: M128 the scalar row clamp 1 without the LDS drain, M64 those of the BF16 D64 M64 tile
// (clamp 0, the drain before every TDM issue); the guard in both.
static_assert(Policy::kBlockPerCu == (kM64 ? 1 : 3) && LinearPolicy::kBlockPerCu == 1 &&
              Policy::Options::kScalarRowClamp == (kM64 ? 0 : 1) &&
              Policy::Options::kWmmaOperandGuard && Policy::kDrainLdsBeforeTdmIssue == kM64);
static_assert(Policy::template MakeQLdsBlockDescriptor<Problem>().get_element_space_size() <=
              Policy::kV1FootprintBytes);

struct Args
{
    const fp8_t* q;          // [kTileM][kHeadDim]
    const fp8_t* k_pool;     // [pages][1][D/16][P][16]
    const fp8_t* v_pool;     // [pages][1][P/16][D][16]
    const int32_t* page_row; // physical pages of logical pages 0 and 1
    long_index_t page_stride;
    index_t token_stride;
    float* s;           // [kTileM][kTileN]
    float* o;           // [kTileM][kHeadDim]
    uint32_t* k_reads;  // LDS byte address of each K read of warp 0: [stage][access][lane]
    uint32_t* v_reads;  // of each V read of warp 0: [access][lane]
    uint32_t* lds_base; // LDS byte address of the arena
    float* row_sum;     // [kTileM] the row sums of P (Policy::SumQuantizedPRows)
};

// Row index of each element of a row tile.
template <typename RowTile, typename F>
CK_TILE_DEVICE void ForEachRow(RowTile& rows, F f)
{
    constexpr auto spans = RowTile::get_distributed_spans();
    sweep_tile_span(spans[number<0>{}], [&](auto idx0) {
        constexpr auto i = make_tuple(idx0);
        const auto x     = get_x_indices_from_distributed_indices(rows.get_tile_distribution(), i);
        f(rows(i), x.at(number<0>{}));
    });
}

// The row tile of gemm_1's output (the pipeline's l), one element per M iteration.
template <typename Gemm1>
using RowTileOf = decltype(block_tile_reduce<float>(
    cast_tile<float>(decltype(Gemm1{}.MakeCBlockTile()){}),
    sequence<1>{},
    [](auto a, auto b) { return max(a, b); },
    float{0}));

// Contraction index of the run a whole-chunk (b128, AttrNumAccess::Double) read places where the
// Default order expects 16 k0 + 8 h: a lane's two runs of one chunk-pair become chunk 2 (k0 / 2) +
// h.
[[maybe_unused]] CK_TILE_HOST_DEVICE constexpr index_t WholeChunkOrder(index_t c)
{
    const index_t k0 = c / 16;
    const index_t h  = (c / 8) % 2;
    return 16 * (2 * (k0 / 2) + h) + 8 * (k0 % 2) + c % 8;
}

template <bool ControlK, bool ControlV, bool VectorizedKV = true>
struct OperandProbe
{
    using ActiveProblem                 = std::conditional_t<VectorizedKV, Problem, LinearProblem>;
    using ActivePolicy                  = std::conditional_t<VectorizedKV, Policy, LinearPolicy>;
    static constexpr index_t kBlockSize = Geometry::kWaves * Geometry::kWaveSize;

    // The policy's reads; warp 0 also records the LDS byte address of each read in `addresses`.
    template <typename Reader, typename Tile, typename Window>
    CK_TILE_DEVICE static void ReadOperand(Tile& tile, const Window& window, uint32_t* addresses)
    {
        const uint32_t base = Reader::LaneBase(window);
        static_for<0, Reader::kNumAccess, 1>{}([&](auto a) {
            Reader::template Load<decltype(a)::value>(tile, base);
            if(get_warp_id() == 0)
                addresses[decltype(a)::value * get_warp_size() + get_lane_id()] =
                    base + static_cast<uint32_t>(Reader::template ByteDelta<decltype(a)::value>());
        });
    }

    // Control: each access at the whole-chunk position of its contraction index (the column of a
    // K read, the row of a V read).
    template <typename Reader, index_t ContractionDim, typename Tile, typename Window>
    CK_TILE_DEVICE static void ReadWholeChunks(Tile& tile, const Window& window)
    {
        const auto& view   = window.get_bottom_tensor_view();
        const uint32_t lds = fmha_tdm_sched_fp8_lds_offset(view.get_buffer_view().p_data_);
        static_for<0, Reader::kNumAccess, 1>{}([&](auto a) {
            auto index = Reader::template LaneBottomIndex<decltype(a)::value>();
            index(number<ContractionDim>{}) = WholeChunkOrder(index[number<ContractionDim>{}]);
            const auto coord                = make_tensor_coordinate(view.get_tensor_descriptor(),
                                                      window.get_window_origin() + index);
            Reader::template LoadAt<decltype(a)::value>(
                tile, lds + static_cast<uint32_t>(coord.get_offset()));
        });
    }

    // A [Rows][Cols] fp32 tile to row-major global memory.
    template <index_t Rows, index_t Cols, typename Tile>
    CK_TILE_DEVICE static void Store(float* out, const Tile& tile)
    {
        auto view = make_naive_tensor_view<address_space_enum::global>(
            out,
            make_tuple(number<Rows>{}, number<Cols>{}),
            make_tuple(number<Cols>{}, number<1>{}),
            number<1>{},
            number<1>{});
        auto window = make_tile_window(
            view, make_tuple(number<Rows>{}, number<Cols>{}), {0, 0}, tile.get_tile_distribution());
        store_tile(window, tile);
    }

    // The host pass dispatches the warp GEMMs to other shapes: the probes are device-only.
    CK_TILE_DEVICE void operator()(Args args) const
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        __shared__ char arena[ActivePolicy::kLdsArenaSize];
        if(threadIdx.x == 0)
            *args.lds_base = fmha_tdm_sched_fp8_lds_offset(arena);
        // An LDS byte that no TDM box wrote reads as an e4m3 NaN.
        for(index_t i = threadIdx.x; i < ActivePolicy::kLdsArenaSize; i += kBlockSize)
            arena[i] = static_cast<char>(0x7f);
        block_sync_lds<0>();

        // ---- K and V tiles, written by the page-tile window as the kernel creates it ----
        auto k_lds = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<fp8_t*>(arena + ActivePolicy::kLdsOffsetK0),
            ActivePolicy::template MakeKLdsBlockDescriptor<ActiveProblem>());
        auto v_lds = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<fp8_t*>(arena + ActivePolicy::kLdsOffsetV0),
            ActivePolicy::template MakeVLdsBlockDescriptor<ActiveProblem>());
        using KLengths      = decltype(make_tuple(number<kTileN>{}, number<kHeadDim>{}));
        using VLengths      = decltype(make_tuple(number<kHeadDim>{}, number<kTileN>{}));
        const auto k_source = FmhaBatchPrefillQrTdmPageTileWindow < fp8_t, KLengths, void,
                   ActivePolicy::template GetAlignmentK<ActiveProblem>(), kPage, kHeadDim,
                   ActiveProblem::kVectorSize,
                   VectorizedKV ? FmhaPageTileKVKind::kVectorizedK : FmhaPageTileKVKind::kLinear,
                   ActivePolicy::Options::kScalarRowClamp,
                   ActivePolicy::kDrainLdsBeforeTdmIssue > {args.k_pool,
                                                            kTileN,
                                                            args.token_stride,
                                                            args.page_row,
                                                            args.page_stride,
                                                            {},
                                                            {0, 0}};
        const auto v_source = FmhaBatchPrefillQrTdmPageTileWindow < fp8_t, VLengths, void,
                   ActivePolicy::template GetAlignmentV<ActiveProblem>(), kPage, kHeadDim,
                   ActiveProblem::kVectorSize,
                   VectorizedKV ? FmhaPageTileKVKind::kVectorizedV : FmhaPageTileKVKind::kLinear,
                   ActivePolicy::Options::kScalarRowClamp,
                   ActivePolicy::kDrainLdsBeforeTdmIssue > {args.v_pool,
                                                            kTileN,
                                                            args.token_stride,
                                                            args.page_row,
                                                            args.page_stride,
                                                            {},
                                                            {0, 0}};
        auto k_window = make_tile_window(
            k_source, {0, 0}, ActivePolicy::template MakeKDramTileDistribution<ActiveProblem>());
        auto v_window = make_tile_window(
            v_source, {0, 0}, ActivePolicy::template MakeVDramTileDistribution<ActiveProblem>());
        typename decltype(k_window)::PageIds page_ids{};
        page_ids.owned[0] = k_window.load_fragment_id(0, get_warp_id(), 0);
        k_window.set_page_id(page_ids);
        v_window.set_page_id(page_ids);
        const auto config_of = [](auto padding) {
            TDMConfig config{};
            config.pad_enable              = padding[number<0>{}];
            config.pad_config.pad_amount   = padding[number<1>{}];
            config.pad_config.pad_interval = padding[number<2>{}];
            return config;
        };
        auto k_write = make_tile_window(
            k_lds,
            ActivePolicy::template MakeKLdsBlockDescriptor<ActiveProblem>().get_lengths(),
            {0, 0});
        auto v_write = make_tile_window(
            v_lds,
            ActivePolicy::template MakeVLdsBlockDescriptor<ActiveProblem>().get_lengths(),
            {0, 0});
        load_tile_tdm(config_of(ActivePolicy::template GetLdsPaddingConfigK<ActiveProblem>()),
                      k_write,
                      k_window);
        load_tile_tdm(config_of(ActivePolicy::template GetLdsPaddingConfigV<ActiveProblem>()),
                      v_write,
                      v_window);
        s_wait_tensorcnt_barrier<0>();

        // ---- S = Q K^T, stage by stage ----
        auto q_view = make_naive_tensor_view<address_space_enum::global>(
            args.q,
            make_tuple(number<kTileM>{}, number<kHeadDim>{}),
            make_tuple(number<kHeadDim>{}, number<1>{}),
            number<8>{},
            number<1>{});
        const auto q_tile = load_tile(
            make_tile_window(q_view,
                             make_tuple(number<kTileM>{}, number<kHeadDim>{}),
                             {0, 0},
                             ActivePolicy::template MakeQRegTileDistribution<ActiveProblem>()));
        constexpr auto gemm_0    = ActivePolicy::template GetQKBlockGemm<ActiveProblem>();
        constexpr auto gemm_0_su = ActivePolicy::template GetQKBlockGemmSu<ActiveProblem>();
        using Qk                 = remove_cvref_t<decltype(gemm_0_su)>;
        static_assert(std::is_same_v<typename decltype(q_tile)::StaticTileDistribution::DstrEncode,
                                     remove_cvref_t<decltype(Qk::MakeABlockDistributionEncode())>>);
        auto s_acc = decltype(gemm_0.MakeCBlockTile()){};
        static_for<0, Geometry::kQkStages, 1>{}([&](auto stage) {
            constexpr index_t kStage = decltype(stage)::value;
            auto window              = make_tile_window(
                k_lds,
                make_tuple(number<Geometry::kQkSuColumns>{}, number<kHeadDim>{}),
                {kStage * Geometry::kQkSuColumns, 0},
                ActivePolicy::template MakeKSuRegTileDistribution<ActiveProblem>());
            using KRead = typename ActivePolicy::template KReadFor<decltype(window)>;
            static_assert(KRead::kNumAccess == Geometry::kKSuLoadCount);
            auto k_tile = make_static_distributed_tensor<fp8_t>(
                ActivePolicy::template MakeKSuRegTileDistribution<ActiveProblem>());
            if constexpr(ControlK)
                ReadWholeChunks<KRead, 1>(k_tile, window);
            else
                ReadOperand<KRead>(
                    k_tile, window, args.k_reads + kStage * KRead::kNumAccess * get_warp_size());
            auto s_su = gemm_0_su.MakeCBlockTile();
            clear_tile(s_su);
            gemm_0_su(s_su, q_tile, k_tile);
            set_slice_tile(s_acc,
                           s_su,
                           sequence<0, kStage * Geometry::kQkSuColumns>{},
                           sequence<kTileM, (kStage + 1) * Geometry::kQkSuColumns>{});
        });
        Store<kTileM, kTileN>(args.s, s_acc);

        // ---- P = clamp(S, -16, 16) in FP8 (exact for these integers), re-packed by the policy
        // ----
        auto p_compute = s_acc;
        tile_elementwise_inout([](auto& x) { x = min(max(x, -16.0f), 16.0f); }, p_compute);
        const auto p_fp8      = cast_tile<fp8_t>(p_compute);
        constexpr auto gemm_1 = ActivePolicy::template GetPVBlockGemm<ActiveProblem>();
        using Pv              = remove_cvref_t<decltype(gemm_1)>;
        const auto p_tile     = ActivePolicy::template RepackPForGemm1<ActiveProblem, Pv>(p_fp8);
        static_assert(std::is_same_v<typename decltype(p_tile)::StaticTileDistribution::DstrEncode,
                                     remove_cvref_t<decltype(Pv::MakeABlockDistributionEncode())>>);

        // ---- the row sums of P on the WMMA unit, stored by the row of each l element ----
        if constexpr(!ControlK && !ControlV)
        {
            const auto sums = ActivePolicy::template SumQuantizedPRows<Pv>(p_tile);
            RowTileOf<Pv> rows{};
            static_assert(decltype(rows)::get_thread_buffer_size() == Geometry::kPvMIter);
            static_for<0, Geometry::kPvMIter, 1>{}(
                [&](auto m) { rows.get_thread_buffer()(m) = sums[m]; });
            ForEachRow(rows, [&](float& x, index_t row) { args.row_sum[row] = x; });
        }

        // ---- O = P V ----
        auto v_read_window =
            make_tile_window(v_lds,
                             make_tuple(number<kTileN>{}, number<kHeadDim>{}),
                             {0, 0},
                             ActivePolicy::template MakeVRegTileDistribution<ActiveProblem>());
        using VRead = typename ActivePolicy::template VReadFor<decltype(v_read_window)>;
        static_assert(VRead::kNumAccess == Geometry::kVStageLoadCount);
        auto v_tile = make_static_distributed_tensor<fp8_t>(typename VRead::OwnerDistribution{});
        static_assert(std::is_same_v<typename decltype(v_tile)::StaticTileDistribution::DstrEncode,
                                     remove_cvref_t<decltype(Pv::MakeBBlockDistributionEncode())>>);
        if constexpr(ControlV)
            ReadWholeChunks<VRead, 0>(v_tile, v_read_window);
        else
            ReadOperand<VRead>(v_tile, v_read_window, args.v_reads);
        auto o_acc = gemm_1.MakeCBlockTile();
        clear_tile(o_acc);
        gemm_1(o_acc, p_tile, v_tile);
        Store<kTileM, kHeadDim>(args.o, o_acc);
#else
        ignore = args;
#endif
    }
};

struct SoftmaxArgs
{
    const float* s;       // [kTileM][kTileN] scores
    const float* old_max; // [kTileM] row max before the tile
    float* p;             // [kTileM][kTileN] the score tile after the softmax (P)
    float* o;             // [kTileM][kHeadDim] the output, 1 before the tile
    float* row_max;       // [kTileM] row max after the tile
};

// The policy's split softmax (SoftmaxPolicy: BlockFmhaPipelineQRKSVSTdmSchedFp8Policy's at M128;
// FmhaBatchPrefillFp8PageTileM64Softmax at M64) on the page-tile problem's score tile, its two
// parts called as the pipeline calls them, with a unit log2 scale.
struct SoftmaxProbe
{
    static constexpr index_t kBlockSize = Geometry::kWaves * Geometry::kWaveSize;

    [[maybe_unused]] CK_TILE_DEVICE void operator()(SoftmaxArgs args) const
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        using Softmax         = typename Policy::SoftmaxPolicy;
        using Fragments       = typename Policy::OutputFragments;
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();
        auto score            = gemm_0.MakeCBlockTile();
        auto s_view           = make_naive_tensor_view<address_space_enum::global>(
            args.s,
            make_tuple(number<kTileM>{}, number<kTileN>{}),
            make_tuple(number<kTileN>{}, number<1>{}),
            number<1>{},
            number<1>{});
        score.get_thread_buffer() =
            load_tile(make_tile_window(s_view,
                                       make_tuple(number<kTileM>{}, number<kTileN>{}),
                                       {0, 0},
                                       score.get_tile_distribution()))
                .get_thread_buffer();
        using OTile   = decltype(gemm_1.MakeCBlockTile());
        using RowTile = RowTileOf<remove_cvref_t<decltype(gemm_1)>>;
        RowTile row_max{};
        RowTile row_sum{};
        ForEachRow(row_max, [&](float& x, index_t row) { x = args.old_max[row]; });
        clear_tile(row_sum);
        auto output    = Fragments::Make([](auto) {
            typename Fragments::Fragment fragment{};
            for(index_t e = 0; e < Fragments::kElementsPerFragment; ++e)
                fragment[e] = 1.0f;
            return fragment;
        });
        float delta_m0 = 0, delta_m1 = 0, scale_m0 = 0, scale_m1 = 0;
        Softmax::template RunSplitSoftmaxPart01<Problem>(score, row_max, 1.0f, delta_m0, delta_m1);
        Softmax::template RunSplitSoftmaxPart2AndGetScale<Problem, false>(
            score, row_max, row_sum, 1.0f, delta_m0, delta_m1, scale_m0, scale_m1, output);
        OperandProbe<false, false>::Store<kTileM, kTileN>(args.p, score);
        OperandProbe<false, false>::Store<kTileM, kHeadDim>(
            args.o, Fragments::template Reconstruct<OTile>(output));
        ForEachRow(row_max, [&](float& x, index_t row) { args.row_max[row] = x; });
#else
        ignore = args;
#endif
    }
};

int Clamp16(int x) { return x < -16 ? -16 : (x > 16 ? 16 : x); }

struct Mismatches
{
    std::size_t s = 0;
    std::size_t o = 0;
    // Reads of warp 0 whose 32 lanes do not cover one contiguous, 8-byte aligned 256-byte span of
    // their tile (the bank model: each of 64 four-byte banks once).
    std::size_t scattered_reads = 0;
    // Rows whose WMMA row sum of P differs from the host's row sum, and (the control) from the
    // host's column sum of the same index.
    std::size_t row_sum            = 0;
    std::size_t row_sum_as_columns = 0;
};

// The 32 lane addresses of one wave-wide b64 read: one contiguous 256-byte span inside
// [tile, tile + 8 KB).
bool ContiguousRead(std::vector<uint32_t> lanes, uint32_t tile)
{
    std::sort(lanes.begin(), lanes.end());
    for(std::size_t i = 0; i < lanes.size(); ++i)
        if(lanes[i] != lanes[0] + 8 * i)
            return false;
    return lanes[0] % 8 == 0 && lanes[0] >= tile && lanes.back() + 8 <= tile + 8192;
}

bool BankConflictFreeLinearRead(const std::vector<uint32_t>& lanes, uint32_t tile)
{
    std::array<bool, 64> seen{};
    for(uint32_t addr : lanes)
    {
        if(addr % 8 != 0 || addr < tile || addr + 8 > tile + 10240)
            return false;
        const uint32_t b0 = (addr / 4) % 64;
        const uint32_t b1 = (b0 + 1) % 64;
        if(seen[b0] || seen[b1])
            return false;
        seen[b0] = true;
        seen[b1] = true;
    }
    return true;
}

// Host data of one tile: Q, K in {-1, 0, 1} and V in {-2, ..., 2} (exact in e4m3); three physical
// pages, logical pages 0 and 1 at physical pages 2 and 0, physical page 1 holding other values.
struct Tile
{
    static constexpr index_t kPhysicalPages = 3;
    static constexpr index_t kPageElements  = kPage * kHeadDim; // one KV head
    std::vector<int> q, k, v;                                   // q [m][d], k / v [physical key][d]
    std::array<int32_t, 2> page_row{2, 0};

    explicit Tile(unsigned seed)
        : q(kTileM * kHeadDim), k(kPhysicalPages * kPage * kHeadDim), v(k.size())
    {
        std::mt19937 generator(seed);
        std::uniform_int_distribution<int> qk(-1, 1), value(-2, 2);
        for(auto& x : q)
            x = qk(generator);
        for(auto& x : k)
            x = qk(generator);
        for(auto& x : v)
            x = value(generator);
    }

    // Logical key n of the tile -> physical key of the pool.
    int PhysicalKey(int n) const { return page_row[n / kPage] * kPage + n % kPage; }

    // Vectorized pools: K [page][D/16][P][16], V [page][P/16][D][16].
    std::vector<fp8_t> KPool() const
    {
        std::vector<fp8_t> pool(kPhysicalPages * kPageElements);
        for(int key = 0; key < kPhysicalPages * kPage; ++key)
            for(int d = 0; d < kHeadDim; ++d)
                pool[(key / kPage) * kPageElements + (d / 16) * kPage * 16 + (key % kPage) * 16 +
                     d % 16] = type_convert<fp8_t>(static_cast<float>(k[key * kHeadDim + d]));
        return pool;
    }

    std::vector<fp8_t> VPool() const
    {
        std::vector<fp8_t> pool(kPhysicalPages * kPageElements);
        for(int key = 0; key < kPhysicalPages * kPage; ++key)
            for(int d = 0; d < kHeadDim; ++d)
                pool[(key / kPage) * kPageElements + ((key % kPage) / 16) * kHeadDim * 16 + d * 16 +
                     key % 16] = type_convert<fp8_t>(static_cast<float>(v[key * kHeadDim + d]));
        return pool;
    }

    std::vector<fp8_t> LinearPool(const std::vector<int>& src) const
    {
        constexpr int kHkv = 2;
        std::vector<fp8_t> pool(kPhysicalPages * kPage * kHkv * kHeadDim,
                                type_convert<fp8_t>(7.0f));
        for(int key = 0; key < kPhysicalPages * kPage; ++key)
        {
            const int page = key / kPage;
            const int tok  = key % kPage;
            for(int d = 0; d < kHeadDim; ++d)
                pool[((page * kPage + tok) * kHkv + 1) * kHeadDim + d] =
                    type_convert<fp8_t>(static_cast<float>(src[key * kHeadDim + d]));
        }
        return pool;
    }

    std::vector<float> ReferenceS() const
    {
        std::vector<float> s(kTileM * kTileN);
        for(int m = 0; m < kTileM; ++m)
            for(int n = 0; n < kTileN; ++n)
            {
                int dot = 0;
                for(int d = 0; d < kHeadDim; ++d)
                    dot += q[m * kHeadDim + d] * k[PhysicalKey(n) * kHeadDim + d];
                s[m * kTileN + n] = static_cast<float>(dot);
            }
        return s;
    }

    std::vector<float> ReferenceO(const std::vector<float>& s) const
    {
        std::vector<float> o(kTileM * kHeadDim);
        for(int m = 0; m < kTileM; ++m)
            for(int d = 0; d < kHeadDim; ++d)
            {
                int sum = 0;
                for(int n = 0; n < kTileN; ++n)
                    sum += Clamp16(static_cast<int>(s[m * kTileN + n])) *
                           v[PhysicalKey(n) * kHeadDim + d];
                o[m * kHeadDim + d] = static_cast<float>(sum);
            }
        return o;
    }
};

template <bool ControlK, bool ControlV, bool VectorizedKV = true>
Mismatches Run(const Tile& tile, const char* name)
{
    using ActivePolicy = std::conditional_t<VectorizedKV, Policy, LinearPolicy>;
    constexpr int kHkv = VectorizedKV ? 1 : 2;
    const auto k_pool  = VectorizedKV ? tile.KPool() : tile.LinearPool(tile.k);
    const auto v_pool  = VectorizedKV ? tile.VPool() : tile.LinearPool(tile.v);
    std::vector<fp8_t> q(tile.q.size());
    for(std::size_t i = 0; i < q.size(); ++i)
        q[i] = type_convert<fp8_t>(static_cast<float>(tile.q[i]));
    constexpr index_t kKReads = Geometry::kQkStages * Geometry::kKSuLoadCount * 32;
    constexpr index_t kVReads = Geometry::kVStageLoadCount * 32;
    DeviceMem dq(q.size()), dk(k_pool.size()), dv(v_pool.size()),
        dpages(tile.page_row.size() * sizeof(int32_t)), ds(kTileM * kTileN * sizeof(float)),
        dout(kTileM * kHeadDim * sizeof(float)), dk_reads(kKReads * sizeof(uint32_t)),
        dv_reads(kVReads * sizeof(uint32_t)), dbase(sizeof(uint32_t)),
        drow_sum(kTileM * sizeof(float));
    dq.ToDevice(q.data());
    dk.ToDevice(k_pool.data());
    dv.ToDevice(v_pool.data());
    dpages.ToDevice(tile.page_row.data());
    const index_t head_offset = VectorizedKV ? 0 : kHeadDim;
    const Args args{static_cast<const fp8_t*>(dq.GetDeviceBuffer()),
                    static_cast<const fp8_t*>(dk.GetDeviceBuffer()) + head_offset,
                    static_cast<const fp8_t*>(dv.GetDeviceBuffer()) + head_offset,
                    static_cast<const int32_t*>(dpages.GetDeviceBuffer()),
                    Tile::kPageElements * kHkv,
                    kHeadDim * kHkv,
                    static_cast<float*>(ds.GetDeviceBuffer()),
                    static_cast<float*>(dout.GetDeviceBuffer()),
                    static_cast<uint32_t*>(dk_reads.GetDeviceBuffer()),
                    static_cast<uint32_t*>(dv_reads.GetDeviceBuffer()),
                    static_cast<uint32_t*>(dbase.GetDeviceBuffer()),
                    static_cast<float*>(drow_sum.GetDeviceBuffer())};
    using Probe = OperandProbe<ControlK, ControlV, VectorizedKV>;
    launch_kernel(stream_config{nullptr, false, 0},
                  make_kernel<1, gfx125_t>(Probe{}, dim3(1), dim3(Probe::kBlockSize), 0, args));
    hip_check_error(hipDeviceSynchronize());
    std::vector<float> s(kTileM * kTileN), o(kTileM * kHeadDim);
    ds.FromDevice(s.data());
    dout.FromDevice(o.data());
    const auto s_ref = tile.ReferenceS();
    const auto o_ref = tile.ReferenceO(s_ref);
    Mismatches result;
    for(std::size_t i = 0; i < s.size(); ++i)
        result.s += s[i] != s_ref[i];
    for(std::size_t i = 0; i < o.size(); ++i)
        result.o += o[i] != o_ref[i];
    std::cout << name << ": S mismatches " << result.s << " / " << s.size() << ", O mismatches "
              << result.o << " / " << o.size();
    if constexpr(!ControlK && !ControlV)
    {
        std::vector<uint32_t> k_reads(kKReads), v_reads(kVReads);
        uint32_t base = 0;
        dk_reads.FromDevice(k_reads.data());
        dv_reads.FromDevice(v_reads.data());
        dbase.FromDevice(&base);
        for(index_t read = 0; read < kKReads / 32; ++read)
        {
            std::vector<uint32_t> slice(k_reads.begin() + read * 32,
                                        k_reads.begin() + (read + 1) * 32);
            result.scattered_reads +=
                VectorizedKV
                    ? !ContiguousRead(slice, base + ActivePolicy::kLdsOffsetK0)
                    : !BankConflictFreeLinearRead(slice, base + ActivePolicy::kLdsOffsetK0);
        }
        for(index_t read = 0; read < kVReads / 32; ++read)
        {
            std::vector<uint32_t> slice(v_reads.begin() + read * 32,
                                        v_reads.begin() + (read + 1) * 32);
            result.scattered_reads +=
                VectorizedKV
                    ? !ContiguousRead(slice, base + ActivePolicy::kLdsOffsetV0)
                    : !BankConflictFreeLinearRead(slice, base + ActivePolicy::kLdsOffsetV0);
        }
        std::cout << ", reads not one contiguous 256-byte span " << result.scattered_reads << " / "
                  << (kKReads + kVReads) / 32;
        // P = clamp(S, -16, 16) holds integers, exact in e4m3, so its row sums are exact.
        std::vector<float> row_sum(kTileM);
        drow_sum.FromDevice(row_sum.data());
        for(int m = 0; m < kTileM; ++m)
        {
            int row = 0, column = 0;
            for(int n = 0; n < kTileN; ++n)
                row += Clamp16(static_cast<int>(s_ref[m * kTileN + n]));
            for(int r = 0; r < kTileM; ++r)
                column += Clamp16(static_cast<int>(s_ref[r * kTileN + m]));
            result.row_sum += row_sum[m] != static_cast<float>(row);
            result.row_sum_as_columns += row_sum[m] != static_cast<float>(column);
        }
        std::cout << ", WMMA row sums of P wrong " << result.row_sum << " / " << kTileM
                  << " (control, against the column sums: " << result.row_sum_as_columns << " / "
                  << kTileM << " differ)";
    }
    std::cout << '\n';
    return result;
}

} // namespace

// The K and V LDS tiles are the 5D layouts of the window's boxes (host check of the descriptors).
TEST(Fp8PageTileLayout, LdsTilesAre5D)
{
    constexpr auto k  = Policy::MakeKLdsBlockDescriptor<Problem>();
    constexpr auto v  = Policy::MakeVLdsBlockDescriptor<Problem>();
    std::size_t k_bad = 0, v_bad = 0;
    for(int n = 0; n < kTileN; ++n)
        for(int d = 0; d < kHeadDim; ++d)
        {
            k_bad += k.calculate_offset(make_multi_index(n, d)) !=
                     (n / 32) * 32 * kHeadDim + (d / 16) * 32 * 16 + (n % 32) * 16 + d % 16;
            v_bad += v.calculate_offset(make_multi_index(n, d)) !=
                     (n / 16) * kHeadDim * 16 + d * 16 + n % 16;
        }
    EXPECT_EQ(k_bad, 0u);
    EXPECT_EQ(v_bad, 0u);
    EXPECT_EQ(k.get_element_space_size(), kTileN * kHeadDim);
    EXPECT_EQ(v.get_element_space_size(), kTileN * kHeadDim);
}

TEST(Fp8PageTileLayout, LinearLdsTilesArePaddedRowMajor)
{
    constexpr auto k  = LinearPolicy::MakeKLdsBlockDescriptor<LinearProblem>();
    constexpr auto v  = LinearPolicy::MakeVLdsBlockDescriptor<LinearProblem>();
    std::size_t k_bad = 0, v_bad = 0;
    for(int n = 0; n < kTileN; ++n)
        for(int d = 0; d < kHeadDim; ++d)
        {
            k_bad += k.calculate_offset(make_multi_index(n, d)) != n * 80 + d;
            v_bad += v.calculate_offset(make_multi_index(n, d)) != n * 80 + d;
        }
    EXPECT_EQ(k_bad, 0u);
    EXPECT_EQ(v_bad, 0u);
    EXPECT_EQ(LinearPolicy::GetLdsPaddingConfigK<LinearProblem>()[number<0>{}], true);
    EXPECT_EQ(LinearPolicy::GetLdsPaddingConfigV<LinearProblem>()[number<0>{}], true);
}

using Fp8PageTileOperands = ck_tile::test::Gfx1250FmhaTest;

TEST_F(Fp8PageTileOperands, PairExactly)
{
    for(unsigned seed : {1u, 2u})
    {
        const auto result = Run<false, false>(Tile(seed), "b64 reads");
        EXPECT_EQ(result.s, 0u);
        EXPECT_EQ(result.o, 0u);
        EXPECT_EQ(result.scattered_reads, 0u);
        EXPECT_EQ(result.row_sum, 0u);
        EXPECT_GT(result.row_sum_as_columns, 0u);
    }
}

TEST_F(Fp8PageTileOperands, LinearPairExactlyAndZeroBankConflict)
{
    for(unsigned seed : {1u, 2u})
    {
        const auto result = Run<false, false, false>(Tile(seed), "linear b64 K + tr8_b64 V reads");
        EXPECT_EQ(result.s, 0u);
        EXPECT_EQ(result.o, 0u);
        EXPECT_EQ(result.scattered_reads, 0u);
        EXPECT_EQ(result.row_sum, 0u);
        EXPECT_GT(result.row_sum_as_columns, 0u);
    }
}

TEST_F(Fp8PageTileOperands, WholeChunkKReadsMisPair)
{
    const auto result = Run<true, false>(Tile(1), "whole-chunk K reads (control)");
    EXPECT_GT(result.s, 0u);
}

TEST_F(Fp8PageTileOperands, WholeChunkVReadsMisPair)
{
    const auto result = Run<false, true>(Tile(1), "whole-chunk V reads (control)");
    EXPECT_EQ(result.s, 0u);
    EXPECT_GT(result.o, 0u);
}

// The split softmax against the host: integer scores whose row maximum moves over the columns
// with the row (both lane halves, MSBs and score groups of a row), and an old row max below it on
// even rows and above it on odd rows. The new row max must be exact; P = exp2(S - max) and the
// output 1 * exp2(old max - max) are exact powers of two up to the exp2 approximation.
TEST_F(Fp8PageTileOperands, SplitSoftmaxMatchesHost)
{
    std::vector<float> s(kTileM * kTileN), old_max(kTileM);
    for(int m = 0; m < kTileM; ++m)
    {
        const int top = (5 * m + 17) % kTileN;
        for(int n = 0; n < kTileN; ++n)
            s[m * kTileN + n] =
                n == top ? static_cast<float>(2 + m % 3) : -static_cast<float>(1 + (m + 3 * n) % 9);
        old_max[m] = m % 2 == 0 ? -20.0f : 10.0f;
    }
    DeviceMem ds(s.size() * sizeof(float)), dold(old_max.size() * sizeof(float)),
        dp(s.size() * sizeof(float)), dout(kTileM * kHeadDim * sizeof(float)),
        dmax(kTileM * sizeof(float));
    ds.ToDevice(s.data());
    dold.ToDevice(old_max.data());
    const SoftmaxArgs args{static_cast<const float*>(ds.GetDeviceBuffer()),
                           static_cast<const float*>(dold.GetDeviceBuffer()),
                           static_cast<float*>(dp.GetDeviceBuffer()),
                           static_cast<float*>(dout.GetDeviceBuffer()),
                           static_cast<float*>(dmax.GetDeviceBuffer())};
    launch_kernel(
        stream_config{nullptr, false, 0},
        make_kernel<1, gfx125_t>(SoftmaxProbe{}, dim3(1), dim3(SoftmaxProbe::kBlockSize), 0, args));
    hip_check_error(hipDeviceSynchronize());
    std::vector<float> p(s.size()), o(kTileM * kHeadDim), row_max(kTileM);
    dp.FromDevice(p.data());
    dout.FromDevice(o.data());
    dmax.FromDevice(row_max.data());
    const auto off      = [](float x, float ref) { return std::abs(x - ref) > 1e-6f * ref; };
    std::size_t bad_max = 0, bad_p = 0, bad_o = 0;
    for(int m = 0; m < kTileM; ++m)
    {
        float expected_max = old_max[m];
        for(int n = 0; n < kTileN; ++n)
            expected_max = std::max(expected_max, s[m * kTileN + n]);
        bad_max += row_max[m] != expected_max;
        for(int n = 0; n < kTileN; ++n)
            bad_p += off(p[m * kTileN + n], std::exp2(s[m * kTileN + n] - expected_max));
        for(int d = 0; d < kHeadDim; ++d)
            bad_o += off(o[m * kHeadDim + d], std::exp2(old_max[m] - expected_max));
    }
    std::cout << "split softmax (M" << kTileM << ") against the host: row max " << bad_max << " / "
              << kTileM << ", P " << bad_p << " / " << p.size() << ", output rescale " << bad_o
              << " / " << o.size() << " wrong\n";
    EXPECT_EQ(bad_max, 0u);
    EXPECT_EQ(bad_p, 0u);
    EXPECT_EQ(bad_o, 0u);
}
