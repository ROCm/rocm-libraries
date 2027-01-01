// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_asm.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_pingpong.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_sched.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_sched_fp8.hpp"

#include "gtest/gtest.h"

// Pins the capabilities each gfx1250 fwd pipeline declares to FmhaFwdKernel, so a marker that a
// derived pipeline inherits or drops by accident fails to compile.
namespace {

using ck_tile::BlockAttentionBiasEnum;
using ck_tile::BlockAttentionQuantScaleEnum;

template <ck_tile::index_t M,
          ck_tile::index_t N,
          ck_tile::index_t D,
          ck_tile::index_t BlockPerCu,
          bool KvLdsBuffers = true>
using Bf16Problem = ck_tile::BlockFmhaPipelineProblem<
    ck_tile::bf16_t,
    ck_tile::bf16_t,
    ck_tile::bf16_t,
    float,
    float,
    ck_tile::bf16_t,
    uint8_t,
    float,
    ck_tile::bf16_t,
    float,
    ck_tile::bf16_t,
    ck_tile::TileFmhaShape<ck_tile::sequence<M, N, 32, D, 32, D>,
                           ck_tile::sequence<4, 1, 1>,
                           ck_tile::sequence<16, 16, 32>,
                           ck_tile::sequence<4, 1, 1>,
                           ck_tile::sequence<16, 16, 32>,
                           true>,
    false,
    ck_tile::ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
    ck_tile::SimplifiedGenericAttentionMask<true>,
    false,
    ck_tile::TileFmhaTraits<false,
                            false,
                            false,
                            false,
                            false,
                            BlockAttentionBiasEnum::NO_BIAS,
                            false,
                            false,
                            false,
                            BlockAttentionQuantScaleEnum::NO_SCALE,
                            BlockPerCu,
                            false,
                            false>,
    KvLdsBuffers,
    KvLdsBuffers>;

// The generated FP8 qr_tdm_sched D128 batch-mode problem.
template <typename DataTypeConfig, BlockAttentionQuantScaleEnum QScale, bool KvLdsBuffers = false>
using Fp8Problem = ck_tile::BlockFmhaPipelineProblem<
    typename FmhaFwdTypeConfig<DataTypeConfig>::QDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::KDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::VDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::SaccDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::SMPLComputeDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::BiasDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::RandValOutputDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::LSEDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::PDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::OaccDataType,
    typename FmhaFwdTypeConfig<DataTypeConfig>::ODataType,
    ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 128, 128, 128, 128>,
                           ck_tile::sequence<4, 1, 1>,
                           ck_tile::sequence<16, 16, 128>,
                           ck_tile::sequence<4, 1, 1>,
                           ck_tile::sequence<16, 16, 128>,
                           true,
                           false>,
    false,
    ck_tile::ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
    ck_tile::SimplifiedGenericAttentionMask<true>,
    false,
    ck_tile::TileFmhaTraits<true,
                            true,
                            false,
                            false,
                            false,
                            BlockAttentionBiasEnum::NO_BIAS,
                            false,
                            false,
                            false,
                            QScale,
                            2,
                            false,
                            false,
                            false>,
    KvLdsBuffers,
    false>;

template <typename Pipeline>
using KernelOf = ck_tile::FmhaFwdKernel<
    Pipeline,
    ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<typename Pipeline::OaccDataType,
                                                                 typename Pipeline::ODataType,
                                                                 true,
                                                                 false>>>;

// Every capability FmhaFwdKernel reads from a pipeline, in declaration order.
struct Markers
{
    bool untransposed_v;
    bool tdm_affine_dram;
    bool fixed_segmented_lds_arena;
    bool qr_tdm_lds_arena;
    bool quant_descales;
    bool mx_descales;
    bool merged_query_heads;
    bool exact_head_dims;
    bool logits_dropout_callbacks;
    bool split_output_store;
    bool tdm_sched16;
    bool async_lds_output_store;
    bool kargs_check;
    bool batch_local_causal_order;
    bool xcd_causal_order;
    bool global_causal_order;

    constexpr bool operator==(const Markers&) const = default;
};

template <typename Pipeline>
constexpr Markers MarkersOf()
{
    namespace d  = ck_tile::detail;
    using Kernel = KernelOf<Pipeline>;
    using Kargs  = typename Kernel::Kargs;
    return Markers{
        Kernel::kUsesUntransposedVKernelPath,
        Kernel::kUsesTdmAffineDramPath,
        Kernel::kUsesFixedSegmentedLdsArena,
        d::uses_qr_tdm_lds_arena_v<Pipeline>,
        Kernel::kTakesQuantDescales,
        Kernel::kTakesMxDescales,
        d::pipeline_marker_v<d::supports_merged_query_heads_marker, Pipeline>,
        Kernel::kRequiresExactHeadDims,
        Kernel::kTakesLogitsAndDropoutCallbacks,
        Kernel::kSplitsOutputStoreByAlignment,
        Kernel::kIsTdmSched16,
        d::pipeline_marker_v<d::uses_async_lds_output_store_marker, Pipeline>,
        ck_tile::is_detected<d::has_kargs_check, Pipeline, Kargs>::value,
        Kernel::kUseBatchLocalCausalOrder,
        Kernel::kRequestsXcdCausalOrder,
        d::uses_global_causal_order_v<Pipeline>,
    };
}

// One character per field of Markers, in order: '1' is true.
constexpr Markers Expect(const char (&flags)[17])
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Markers{flags[I] == '1' ...};
    }(std::make_index_sequence<16>{});
}

// A pipeline that declares nothing takes no special path.
struct NoMarkers
{
};
static_assert(!ck_tile::detail::uses_untransposed_v_kernel_path_v<NoMarkers>);
static_assert(!ck_tile::detail::uses_tdm_affine_dram_path_v<NoMarkers>);
static_assert(!ck_tile::detail::uses_qr_tdm_lds_arena_v<NoMarkers>);
static_assert(
    !ck_tile::detail::pipeline_marker_v<ck_tile::detail::takes_quant_descales_marker, NoMarkers>);
static_assert(!ck_tile::detail::uses_batch_local_causal_order_v<NoMarkers>);
static_assert(!ck_tile::detail::uses_global_causal_order_v<NoMarkers>);

using QrTdm    = ck_tile::BlockFmhaPipelineQRKSVSTdm<Bf16Problem<64, 64, 128, -1>>;
using PingPong = ck_tile::BlockFmhaPipelineQRKSVSTdmPingPong<Bf16Problem<128, 64, 128, -1, false>>;
using Sched16D128 = ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Bf16Problem<128, 128, 128, 1>>;
using Sched16D64  = ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Bf16Problem<128, 128, 64, 3>>;
using AsmN256     = ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<Bf16Problem<128, 256, 128, 1>>;
using AsmN128     = ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<Bf16Problem<128, 128, 128, 2>>;

using SchedFp8 = ck_tile::BlockFmhaPipelineQRKSVSTdmSchedFp8<
    Fp8Problem<FmhaFwdFp8, BlockAttentionQuantScaleEnum::PERTENSOR>>;
using SchedMxFp8 = ck_tile::BlockFmhaPipelineQRKSVSTdmSchedFp8<
    Fp8Problem<FmhaFwdMxFp8Bf16, BlockAttentionQuantScaleEnum::MX>>;

static_assert(MarkersOf<QrTdm>() == Expect("1101100011000100"));
static_assert(MarkersOf<PingPong>() == Expect("1101000000000000"));
static_assert(MarkersOf<Sched16D128>() == Expect("1110000100111110"));
static_assert(MarkersOf<Sched16D64>() == Expect("1110000100101100"));
static_assert(MarkersOf<AsmN256>() == Expect("1110000100011110"));
static_assert(MarkersOf<AsmN128>() == Expect("1110000100011110"));
static_assert(MarkersOf<SchedFp8>() == Expect("1110101100001001"));
static_assert(MarkersOf<SchedMxFp8>() == Expect("1110111100001001"));

// qr_tdm_sched picks the FP8 body for fp8 Q/K/V and inherits its markers.
static_assert(
    std::is_base_of_v<SchedFp8,
                      ck_tile::BlockFmhaPipelineQRKSVSTdmSched<
                          Fp8Problem<FmhaFwdFp8, BlockAttentionQuantScaleEnum::PERTENSOR>>>);
static_assert(MarkersOf<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<
                  Fp8Problem<FmhaFwdFp8, BlockAttentionQuantScaleEnum::PERTENSOR>>>() ==
              MarkersOf<SchedFp8>());
static_assert(MarkersOf<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<
                  Fp8Problem<FmhaFwdMxFp8Bf16, BlockAttentionQuantScaleEnum::MX>>>() ==
              MarkersOf<SchedMxFp8>());

TEST(TestCkTileFmhaFwdPipelineMarkers, CompileTime) { SUCCEED(); }

} // namespace
