// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/core/arch/cluster_barrier.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_problem.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_sched_policy.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_output.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_executor.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_softmax.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n256_asm.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n128_asm.hpp"
#include "ck_tile/ops/reduce/block/block_reduce.hpp"
#include "ck_tile/ops/fmha/block/tdm_page_tracker.hpp"

namespace ck_tile {

namespace detail {

// Build a 2D 16-bit (BF16/FP16) gfx125 TDM descriptor through the shared TDM_GROUP0 / TDM_GROUP1
// owner (core/arch/amd_tdm_descriptor.hpp) with explicit pad_enable (false for unpadded O stores,
// true for bank-conflict-free padded Q/K/V loads).
CK_TILE_DEVICE TDMGroups make_qr_tdm_2d_b16_groups(std::uint32_t lds_addr,
                                                   std::uint64_t global_addr,
                                                   std::uint32_t tensor_dim0,
                                                   std::uint32_t tensor_dim1,
                                                   std::uint16_t tile_dim0,
                                                   std::uint16_t tile_dim1,
                                                   std::uint64_t row_stride_elems,
                                                   std::uint16_t wg_mask,
                                                   bool pad_enable,
                                                   std::uint32_t pad_interval = 0u,
                                                   std::uint32_t pad_amount   = 0u)
{
    TDMGroups groups{};
    groups.g0 =
        TDM_GROUP0(static_cast<uintptr_t>(lds_addr), static_cast<uintptr_t>(global_addr), 0u, 0u);
    groups.g1.workgroup_mask = wg_mask;
    groups.g1.data_size      = 1u; // 16-bit elements (BF16 / FP16)
    groups.g1.pad_enable     = pad_enable ? 1u : 0u;
    if(pad_enable)
    {
        groups.g1.pad_interval = pad_interval & 7u;
        groups.g1.pad_amount   = pad_amount & 0x7Fu;
    }
    groups.g1.tensorDim0(tensor_dim0);
    groups.g1.tensorDim1(tensor_dim1);
    groups.g1.tile_dim0 = tile_dim0;
    groups.g1.tile_dim1 = tile_dim1;
    groups.g1.tensorDim0Stride(row_stride_elems);
    return groups;
}

CK_TILE_DEVICE void write_qr_tdm_2d_b16(std::uint32_t* dst,
                                        std::uint32_t lds_addr,
                                        std::uint64_t global_addr,
                                        std::uint32_t tensor_dim0,
                                        std::uint32_t tensor_dim1,
                                        std::uint16_t tile_dim0,
                                        std::uint16_t tile_dim1,
                                        std::uint64_t row_stride_elems,
                                        std::uint16_t wg_mask,
                                        bool pad_enable,
                                        std::uint32_t pad_interval = 0u,
                                        std::uint32_t pad_amount   = 0u)
{
    const auto groups = make_qr_tdm_2d_b16_groups(lds_addr,
                                                  global_addr,
                                                  tensor_dim0,
                                                  tensor_dim1,
                                                  tile_dim0,
                                                  tile_dim1,
                                                  row_stride_elems,
                                                  wg_mask,
                                                  pad_enable,
                                                  pad_interval,
                                                  pad_amount);
    const auto g0     = bit_cast<uint32x4_t>(groups.g0.bitfield);
    const auto g1     = bit_cast<uint32x8_t>(groups.g1.bitfield);
    for(int i = 0; i < 4; ++i)
        dst[i] = g0[i];
    for(int i = 0; i < 8; ++i)
        dst[4 + i] = g1[i];
}

template <amd_buffer_coherence_enum coherence = amd_buffer_coherence_enum::coherence_default>
CK_TILE_DEVICE void fire_qr_tdm_2d_b16_load(std::uint32_t lds_addr,
                                            std::uint64_t global_addr,
                                            std::uint32_t tensor_dim0,
                                            std::uint32_t tensor_dim1,
                                            std::uint16_t tile_dim0,
                                            std::uint16_t tile_dim1,
                                            std::uint64_t row_stride_elems,
                                            std::uint16_t wg_mask,
                                            bool pad_enable,
                                            std::uint32_t pad_interval = 0u,
                                            std::uint32_t pad_amount   = 0u)
{
    const auto groups = make_qr_tdm_2d_b16_groups(lds_addr,
                                                  global_addr,
                                                  tensor_dim0,
                                                  tensor_dim1,
                                                  tile_dim0,
                                                  tile_dim1,
                                                  row_stride_elems,
                                                  wg_mask,
                                                  pad_enable,
                                                  pad_interval,
                                                  pad_amount);
    amd_tdm_load<coherence>(groups.g0, groups.g1, groups.g2);
}

// The scheduled pipeline takes two problem types. BlockFmhaFwdPagedKVPipelineProblem has no
// dropout, quant scale enum or rand-val type; it carries kIsPagedKV and kDoFp8StaticQuant.
template <typename Problem>
struct FmhaTdmSchedIsPagedKVProblem : std::false_type
{
};

template <typename Q,
          typename K,
          typename V,
          typename Sacc,
          typename SMPL,
          typename Bias,
          typename LSE,
          typename P,
          typename Oacc,
          typename O,
          typename Shape,
          bool kIsGroupMode_,
          typename Variant,
          typename Mask,
          typename Traits>
struct FmhaTdmSchedIsPagedKVProblem<BlockFmhaFwdPagedKVPipelineProblem<Q,
                                                                       K,
                                                                       V,
                                                                       Sacc,
                                                                       SMPL,
                                                                       Bias,
                                                                       LSE,
                                                                       P,
                                                                       Oacc,
                                                                       O,
                                                                       Shape,
                                                                       kIsGroupMode_,
                                                                       Variant,
                                                                       Mask,
                                                                       Traits>> : std::true_type
{
};

template <typename Problem, bool = FmhaTdmSchedIsPagedKVProblem<Problem>::value>
struct FmhaTdmSchedProblemView
{
    using RandValOutputDataType       = typename Problem::RandValOutputDataType;
    static constexpr bool kIsPagedKV  = false;
    static constexpr bool kHasDropout = Problem::kHasDropout;
    static constexpr bool kIsQuantized =
        Problem::QScaleEnum != BlockAttentionQuantScaleEnum::NO_SCALE;
};

template <typename Problem>
struct FmhaTdmSchedProblemView<Problem, true>
{
    using RandValOutputDataType        = uint8_t;
    static constexpr bool kIsPagedKV   = Problem::kIsPagedKV;
    static constexpr bool kHasDropout  = false;
    static constexpr bool kIsQuantized = Problem::kDoFp8StaticQuant;
};

} // namespace detail

// Hand-scheduled gfx125 TDM pipeline for native 16-bit D64/V64 and D128/D192 x V128.
// Separate template instantiations keep finite virtual-sink normalization out of
// the generated no-sink kernel's register allocation; 3-slot M256 specializations
// default EnableVirtualSink_ to false so default-argument callers visibly reject sink_ptr.
// K and V are addressed through trackers with the TdmPageTracker window interface: a
// TdmContiguousTracker for contiguous K/V, TdmPageTrackers for paged KV. K runs two kN0
// tiles ahead of the tile being computed and V one, so with paged KV the look-ahead passes
// the last page; TdmPageTracker saturates there.
template <typename Problem_,
          typename Policy_        = FmhaTdmSchedPolicyFor<Problem_>,
          bool EnableVirtualSink_ = (remove_cvref_t<Policy_>::kNumKvLdsSlots != 3 &&
                                     !remove_cvref_t<Policy_>::kUseAsmM128N256Mainloop &&
                                     !remove_cvref_t<Policy_>::kUseAsmM128N128Mainloop)>
struct BlockFmhaPipelineQRKSVSTdmSched
{
    static constexpr auto I0 = number<0>{};
    static constexpr auto I1 = number<1>{};

    using Problem               = remove_cvref_t<Problem_>;
    using Policy                = remove_cvref_t<Policy_>;
    using ProblemView           = detail::FmhaTdmSchedProblemView<Problem>;
    using QDataType             = remove_cvref_t<typename Problem::QDataType>;
    using KDataType             = remove_cvref_t<typename Problem::KDataType>;
    using VDataType             = remove_cvref_t<typename Problem::VDataType>;
    using SaccDataType          = remove_cvref_t<typename Problem::SaccDataType>;
    using SMPLComputeDataType   = remove_cvref_t<typename Problem::SMPLComputeDataType>;
    using BiasDataType          = remove_cvref_t<typename Problem::BiasDataType>;
    using RandValOutputDataType = typename ProblemView::RandValOutputDataType;
    using LSEDataType           = remove_cvref_t<typename Problem::LSEDataType>;
    using PDataType             = remove_cvref_t<typename Problem::PDataType>;
    using OaccDataType          = remove_cvref_t<typename Problem::OaccDataType>;
    using ODataType             = remove_cvref_t<typename Problem::ODataType>;
    using AttentionVariant      = remove_cvref_t<typename Problem::AttentionVariant>;
    using FmhaMask              = remove_cvref_t<typename Problem::FmhaMask>;
    using SplitSoftmax          = typename Policy::ScoreSoftmax;
    using Schedule              = typename Policy::Schedule;
    using Mode                  = FmhaTdmSchedMode<Problem, Policy>;
    static_assert(Mode::kIsLegal,
                  "qr_tdm_sched schedule geometry or output-rescale placement is incompatible");

    using BlockFmhaShape             = remove_cvref_t<typename Problem::BlockFmhaShape>;
    using VLayout                    = remove_cvref_t<typename BlockFmhaShape::VLayout>;
    static constexpr bool kQLoadOnce = true; // if q_tile load whole block length (hdim) at once
    static_assert(kQLoadOnce == Policy::QLoadOnce);
    // The scheduled pipeline always loads the full K head (the policy requires it), also for M64.
    static constexpr bool kKLoadOnce = true;

    static constexpr index_t kBlockSize = Problem::kBlockSize;

    static constexpr index_t kM0           = BlockFmhaShape::kM0;
    static constexpr index_t kN0           = BlockFmhaShape::kN0;
    static constexpr index_t kK0           = BlockFmhaShape::kK0;
    static constexpr index_t kN1           = BlockFmhaShape::kN1;
    static constexpr index_t kK1           = BlockFmhaShape::kK1;
    static constexpr index_t kQKHeaddim    = BlockFmhaShape::kQKHeaddim;
    static constexpr index_t kSubQKHeaddim = BlockFmhaShape::kSubQKHeaddim;
    static constexpr index_t kNWarp        = BlockFmhaShape::Gemm0BlockWarps::at(I1);

    static constexpr bool kIsGroupMode            = Problem::kIsGroupMode;
    static constexpr bool kPadSeqLenQ             = Problem::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK             = Problem::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ            = Problem::kPadHeadDimQ;
    static constexpr bool kPadHeadDimV            = Problem::kPadHeadDimV;
    static constexpr bool kHasLogitsSoftCap       = Problem::kHasLogitsSoftCap;
    static constexpr bool kHasDropout             = ProblemView::kHasDropout;
    static constexpr auto BiasEnum                = Problem::BiasEnum;
    static constexpr bool kStoreLSE               = Problem::kStoreLSE;
    static constexpr bool kHasUnevenSplits        = true;
    static constexpr bool kHasSink                = Problem::kHasSink;
    static constexpr bool kEnableVirtualSink      = EnableVirtualSink_;
    static constexpr float kLog2e                 = detail::kFmhaTdmLog2e;
    static constexpr float kInvLog2e              = detail::kFmhaTdmInvLog2e;
    static constexpr bool kIsPagedKV              = ProblemView::kIsPagedKV;
    static constexpr index_t kHeadCluster         = Policy::kHeadCluster;
    static constexpr bool kUseAsmM128N256Mainloop = Policy::kUseAsmM128N256Mainloop;
    static constexpr bool kUseAsmM128N128Mainloop = Policy::kUseAsmM128N128Mainloop;

    static_assert(CK_TILE_FMHA_FWD_FAST_EXP2,
                  "qr_tdm_sched: every softmax site calls exp2, so log2(e) must be folded into "
                  "scale_s");
    static_assert(BiasEnum == BlockAttentionBiasEnum::NO_BIAS,
                  "qr_tdm_sched does not implement attention bias");
    static_assert(!kHasLogitsSoftCap, "qr_tdm_sched does not implement logits soft cap");
    static_assert(!kHasDropout, "qr_tdm_sched does not support dropout");
    static_assert(!(kIsPagedKV && kHasSink),
                  "qr_tdm_sched has no tested attention sink path for paged KV");
    static_assert(!ProblemView::kIsQuantized,
                  "qr_tdm_sched does not implement quantized attention yet");

    using Geometry = typename Policy::Geometry;

    private:
    CK_TILE_DEVICE static auto MakeTdmConfigs()
    {
        TDMConfig tdm_config_q{};
        TDMConfig tdm_config_k{};
        TDMConfig tdm_config_v{};
        constexpr auto LdsPaddingConfigQ     = Policy::template GetLdsPaddingConfigQ<Problem>();
        tdm_config_q.pad_enable              = LdsPaddingConfigQ[I0];
        tdm_config_q.pad_config.pad_amount   = LdsPaddingConfigQ[I1];
        tdm_config_q.pad_config.pad_interval = LdsPaddingConfigQ[number<2>{}];

        constexpr auto LdsPaddingConfigK     = Policy::template GetLdsPaddingConfigK<Problem>();
        tdm_config_k.pad_enable              = LdsPaddingConfigK[I0];
        tdm_config_k.pad_config.pad_amount   = LdsPaddingConfigK[I1];
        tdm_config_k.pad_config.pad_interval = LdsPaddingConfigK[number<2>{}];

        constexpr auto LdsPaddingConfigV     = Policy::template GetLdsPaddingConfigV<Problem>();
        tdm_config_v.pad_enable              = LdsPaddingConfigV[I0];
        tdm_config_v.pad_config.pad_amount   = LdsPaddingConfigV[I1];
        tdm_config_v.pad_config.pad_interval = LdsPaddingConfigV[number<2>{}];
        if constexpr(kHeadCluster > 1)
        {
            constexpr uint16_t kClusterMask =
                static_cast<uint16_t>((1u << static_cast<uint32_t>(kHeadCluster)) - 1u);
            tdm_config_k.workgroup_mask = kClusterMask;
            tdm_config_v.workgroup_mask = kClusterMask;
        }
        return ck_tile::make_tuple(tdm_config_q, tdm_config_k, tdm_config_v);
    }

    template <typename QTileType,
              typename KSuTileType,
              typename KLdsReadView,
              typename VLdsReadWindow,
              typename SaccTileType,
              typename VTileType>
    CK_TILE_DEVICE static void
    EmitQkScheduledStages(const QTileType& q_tile,
                          KSuTileType k_su_tile,
                          const KLdsReadView& k_lds_read_view,
                          KDataType* k_lds_ptr,
                          VLdsReadWindow& v_lds_read_window,
                          SaccTileType& s_acc_out,
                          VTileType& v_tile_out,
                          typename Policy::PreparedLdsReadContext& prepared_context)
    {
        constexpr auto gemm_0_su = Policy::template GetQKBlockGemmSu<Problem>();
        auto k_lds_su_read_window =
            make_tile_window(k_lds_read_view,
                             make_tuple(number<Geometry::kQkSuColumns>{}, number<kQKHeaddim>{}),
                             {0, 0},
                             Policy::template MakeKSuRegTileDistribution<Problem>());
        k_lds_su_read_window.set_bottom_tensor_view_data_ptr(k_lds_ptr);
        auto s_acc_su = gemm_0_su.MakeCBlockTile();
        static_for<0, Geometry::kQkStages, 1>{}([&](auto i_su) {
            constexpr index_t kStage = decltype(i_su)::value;
            clear_tile(s_acc_su);
            if constexpr(kStage < Geometry::kQkStages - 1)
            {
                Policy::template AdvanceQkWindowBeforeStage<kStage, Problem>(k_lds_su_read_window);
                KSuTileType k_su_tile_next;
                Policy::template RunQkScheduledStage<kStage, Mode, Problem>(gemm_0_su,
                                                                            s_acc_su,
                                                                            q_tile,
                                                                            k_su_tile,
                                                                            k_su_tile_next,
                                                                            k_lds_su_read_window,
                                                                            prepared_context);
                k_su_tile = k_su_tile_next;
                Policy::template AdvanceQkSlotLdsReadsAfterStage<kStage, Problem>(
                    prepared_context, v_lds_read_window);
            }
            else
            {
                Policy::template RunQkScheduledStage<Geometry::kQkStages - 1, Mode, Problem>(
                    gemm_0_su,
                    s_acc_su,
                    q_tile,
                    k_su_tile,
                    v_tile_out,
                    v_lds_read_window,
                    prepared_context);
            }
            set_slice_tile(s_acc_out,
                           s_acc_su,
                           sequence<0, kStage * Geometry::kQkSuColumns>{},
                           sequence<kM0, (kStage + 1) * Geometry::kQkSuColumns>{});
        });
    }

    template <index_t Stage,
              typename BlockGemm,
              typename OAccFrags,
              typename ABlockTensor,
              typename BBlockTensor,
              typename NextBBlockTensor,
              typename BTileWindow,
              typename RescaleFn>
    CK_TILE_DEVICE static void
    EmitPvScheduledStageWithKeepAlive(const BlockGemm&,
                                      OAccFrags& o_acc,
                                      const ABlockTensor& a_block_tensor,
                                      const BBlockTensor& b_block_tensor,
                                      NextBBlockTensor& next_b_block_tensor,
                                      const BTileWindow& b_lds_window,
                                      const typename Policy::PreparedLdsReadContext& prepared_pv,
                                      RescaleFn&& emit_rescale)
    {
        using WarpGemm    = typename BlockGemm::WarpGemm;
        using AWarpDstr   = typename WarpGemm::AWarpDstr;
        using BWarpDstr   = typename WarpGemm::BWarpDstr;
        using AWarpTensor = typename WarpGemm::AWarpTensor;
        using BWarpTensor = typename WarpGemm::BWarpTensor;
        using CWarpTensor = typename WarpGemm::CWarpTensor;
        constexpr auto a_warp_y_lengths =
            to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_warp_y_lengths =
            to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto a_warp_y_index_zeros = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto b_warp_y_index_zeros = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};

        // Keep both V (SRC0) and P (SRC1) slices of recent WMMAs alive across adjacent LDS reads
        // so register reuse does not trigger s_wait_alu va_vdst(0) WAR drains.
        constexpr index_t kKeepDepth = Policy::template GetWmmaSourceKeepDepth<Problem>();
        constexpr index_t kPvW       = Schedule::kPvWmmasPerStage;
        constexpr index_t kHalfW     = kPvW / BlockGemm::MIterPerWarp;
        [[maybe_unused]] BWarpTensor pv_keep_b;
        [[maybe_unused]] BWarpTensor pv_keep_b2;
        [[maybe_unused]] BWarpTensor pv_keep_b3;
        [[maybe_unused]] BWarpTensor pv_keep_b4;
        [[maybe_unused]] AWarpTensor pv_keep_a0;
        [[maybe_unused]] AWarpTensor pv_keep_a1;
        auto emit_wmma = [&](auto, auto wmma) {
            constexpr index_t ordinal = decltype(wmma)::value;
            if constexpr(kKeepDepth >= 1 && ordinal > 0)
                Policy::KeepFragmentAlive(pv_keep_b.get_thread_buffer());
            if constexpr(kKeepDepth >= 2 && ordinal > 1)
                Policy::KeepFragmentAlive(pv_keep_b2.get_thread_buffer());
            if constexpr(kKeepDepth >= 3 && ordinal > 2)
                Policy::KeepFragmentAlive(pv_keep_b3.get_thread_buffer());
            if constexpr(kKeepDepth >= 4 && ordinal > 3)
                Policy::KeepFragmentAlive(pv_keep_b4.get_thread_buffer());
            if constexpr(kKeepDepth >= 1 && BlockGemm::MIterPerWarp > 1 && ordinal >= kHalfW &&
                         ordinal < kHalfW + kKeepDepth)
                Policy::KeepFragmentAlive(pv_keep_a0.get_thread_buffer());
            constexpr index_t d_msb       = ordinal / Policy::OutputFragments::kNumN;
            constexpr index_t n           = ordinal % Policy::OutputFragments::kNumN;
            constexpr index_t m_iter      = d_msb / 2;
            constexpr index_t v_msb       = d_msb % 2;
            constexpr index_t full_n_iter = n * 2 + v_msb;

            AWarpTensor a_warp_tensor;
            a_warp_tensor.get_thread_buffer() = a_block_tensor.get_y_sliced_thread_data(
                merge_sequences(sequence<0, m_iter>{}, a_warp_y_index_zeros),
                merge_sequences(sequence<1, 1>{}, a_warp_y_lengths));

            BWarpTensor b_warp_tensor;
            b_warp_tensor.get_thread_buffer() = b_block_tensor.get_y_sliced_thread_data(
                merge_sequences(sequence<0, full_n_iter>{}, b_warp_y_index_zeros),
                merge_sequences(sequence<1, 1>{}, b_warp_y_lengths));

            CWarpTensor c_warp_tensor;
            c_warp_tensor.get_thread_buffer().template set_as<fp32x8_t>(number<0>{},
                                                                        o_acc.at(wmma));
            WarpGemm{}(c_warp_tensor, a_warp_tensor, b_warp_tensor);
            o_acc.at(wmma) =
                c_warp_tensor.get_thread_buffer().template get_as<fp32x8_t>(number<0>{});
            if constexpr(kKeepDepth >= 4 && ordinal > 2)
                pv_keep_b4 = pv_keep_b3;
            if constexpr(kKeepDepth >= 3 && ordinal > 1)
                pv_keep_b3 = pv_keep_b2;
            if constexpr(kKeepDepth >= 2 && ordinal > 0)
                pv_keep_b2 = pv_keep_b;
            pv_keep_b = b_warp_tensor;
            if constexpr(kKeepDepth >= 1 && BlockGemm::MIterPerWarp > 1 && ordinal == kHalfW - 1)
                pv_keep_a0 = a_warp_tensor;
            if constexpr(kKeepDepth >= 1 && ordinal == kPvW - 1)
                pv_keep_a1 = a_warp_tensor;
        };

        Policy::template RunPvScheduledStageWithWmma<Stage, Mode, Problem>(
            next_b_block_tensor, b_lds_window, emit_wmma, emit_rescale, prepared_pv);
        if constexpr(kKeepDepth >= 1)
            Policy::KeepFragmentAlive(pv_keep_b.get_thread_buffer());
        if constexpr(kKeepDepth >= 2 && kPvW > 1)
            Policy::KeepFragmentAlive(pv_keep_b2.get_thread_buffer());
        if constexpr(kKeepDepth >= 3 && kPvW > 2)
            Policy::KeepFragmentAlive(pv_keep_b3.get_thread_buffer());
        if constexpr(kKeepDepth >= 4 && kPvW > 3)
            Policy::KeepFragmentAlive(pv_keep_b4.get_thread_buffer());
        if constexpr(kKeepDepth >= 1)
            Policy::KeepFragmentAlive(pv_keep_a1.get_thread_buffer());
    }

    template <typename OutputTileType, typename MLBlockTileType, typename LSEaccDramBlockWindowTmp>
    CK_TILE_DEVICE static void FinalizeRealTokens(OutputTileType& output,
                                                  const MLBlockTileType& m,
                                                  const MLBlockTileType& l,
                                                  LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                                  float scale_s)
    {
        constexpr auto o_spans = OutputTileType::get_distributed_spans();
        if constexpr(kStoreLSE)
        {
            auto lse_acc = make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());
            constexpr auto lse_acc_spans = decltype(lse_acc)::get_distributed_spans();
            sweep_tile_span(lse_acc_spans[I0], [&, m_ = m, l_ = l](auto idx0) {
                constexpr auto i_idx = make_tuple(idx0);
                lse_acc(i_idx)       = m_[i_idx] * scale_s * kInvLog2e + log(l_[i_idx]);
            });
            store_tile(lse_acc_dram_window_tmp, lse_acc);
        }

        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            const float tmp = (FmhaMask::IsMasking && l[i_idx] == 0.0f) ? 0.0f : (1.0f / l[i_idx]);
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                output(i_j_idx) *= tmp;
            });
        });
    }

    public:
    // last dimension vector length used to create tensor view(and decide buffer_load vector length)
    // ... together with tensor distribution. tensor dist should able to overwrite this
    static constexpr index_t kAlignmentQ    = Policy::template GetAlignmentQ<Problem>();
    static constexpr index_t kAlignmentK    = Policy::template GetAlignmentK<Problem>();
    static constexpr index_t kAlignmentV    = Policy::template GetAlignmentV<Problem>();
    static constexpr index_t kAlignmentO    = Policy::template GetAlignmentO<Problem>();
    static constexpr index_t kAlignmentOacc = Policy::template GetAlignmentO<Problem>();
    static constexpr index_t kAlignmentBias =
        kPadSeqLenK ? 1 : Policy::template GetAlignmentBias<Problem>();
    static constexpr index_t kAlignmentRandVal =
        kPadSeqLenK ? 1 : Policy::template GetAlignmentRandVal<Problem>();

    static_assert(Policy::template IsSupportedProblem<Problem>(),
                  "qr_tdm_sched requires an exact supported FP16/BF16 geometry");

    static_assert(Geometry::kM == kM0 && Geometry::kN == kN0 && Geometry::kDv == kN1);

    static constexpr const char* name = kIsPagedKV ? "qr_pagedkv_tdm_sched" : "qr_tdm_sched";

    static constexpr bool kUsesUntransposedVKernelPath = true;
    static constexpr bool kUsesTdmAffineDramPath       = true;
    static constexpr bool kUsesFixedSegmentedLdsArena  = true;
    static constexpr bool kUsesBatchLocalCausalOrder =
        Geometry::kHeadDimQK == 64 || Geometry::kHeadDimQK == 128;
    static constexpr index_t kBlockPerCu = Policy::kBlockPerCu;
    // Q is staged in the K1 slot so Q, K0 and V0 load together when selected by Policy.
    static constexpr bool kOverlapQKVPrologue = Policy::template OverlapQKVPrologue<Problem>();

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
    using QKBlockGemm = remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>;
    using PVBlockGemm = remove_cvref_t<decltype(Policy::template GetPVBlockGemm<Problem>())>;
    using ScoreTile   = decltype(QKBlockGemm::MakeCBlockTile());
    static_assert(ScoreTile::get_thread_buffer_size() == SplitSoftmax::Mapping::kThreadBufferSize);
    // Both WarpGemm implementations expose the physical instruction shape here.
    using QkMmaShape = typename QKBlockGemm::WarpGemm::WarpGemmAttribute::Impl;
    using PvMmaShape = typename PVBlockGemm::WarpGemm::WarpGemmAttribute::Impl;
    static_assert(QkMmaShape::kM == Geometry::QkWmma::kM &&
                      QkMmaShape::kN == Geometry::QkWmma::kN &&
                      QkMmaShape::kK == Geometry::QkWmma::kK,
                  "gemm_0 dispatched a different physical WMMA shape");
    static_assert(PvMmaShape::kM == Geometry::PvWmma::kM &&
                      PvMmaShape::kN == Geometry::PvWmma::kN &&
                      PvMmaShape::kK == Geometry::PvWmma::kK,
                  "gemm_1 dispatched a different physical WMMA shape");
#endif

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        static_assert(Policy::template GetSmemSize<Problem>() == Policy::GetLdsArenaSize());
        return Policy::GetLdsArenaSize();
    }

    // Re-pack gemm_0 C into gemm_1 A: C is M-outer (MIter,KIter), A is K-outer.
    // Lanes already align (NWarp==1), so this is an in-thread block reorder;
    // identity when MIterPerWarp==1.
    template <typename Gemm1, typename PComputeTensor>
    CK_TILE_DEVICE static auto MakePForGemm1(const PComputeTensor& p_compute)
    {
        static_assert(Geometry::PRepackLayout::kInThread &&
                          Gemm1::MIterPerWarp == Geometry::kPvMIter,
                      "P re-pack requires gemm_0 C^T and gemm_1 A to share lanes");
        auto p_tile = make_static_distributed_tensor<PDataType>(
            Policy::template MakePRegTileDistribution<Problem>());
        const auto p_src        = cast_tile<PDataType>(p_compute);
        constexpr index_t kPBuf = decltype(p_src)::get_thread_buffer_size();
        constexpr index_t kPMI  = Gemm1::MIterPerWarp;
        constexpr index_t kPKI  = kN0 / Gemm1::WarpGemm::kK;
        constexpr index_t kPSub = kPBuf / (kPMI * kPKI);
        using p_bulk_t          = array<PDataType, kPSub>;
        static_for<0, kPMI, 1>{}([&](auto mi) {
            static_for<0, kPKI, 1>{}([&](auto ki) {
                p_tile.get_thread_buffer().template set_as<p_bulk_t>(
                    number<ki * kPMI + mi>{},
                    p_src.get_thread_buffer().template get_as<p_bulk_t>(number<mi * kPKI + ki>{}));
            });
        });
        return p_tile;
    }

    // Per-pixel mask with the bounds of each score row formed once (see ApplyRowRangeMask). Sink
    // tokens keep the per-element predicate. The row ranges follow GetRowRangeUnsigned for both
    // SimplifiedGenericAttentionMask<true> and GenericAttentionMask<true, IsLocal>.
    static constexpr bool kRowRangeMask =
        !kHasSink && FmhaMask::IsMasking &&
        (std::is_same_v<FmhaMask, SimplifiedGenericAttentionMask<true>> ||
         is_generic_attention_mask_v<FmhaMask>);

    // Causal/window mask of one score tile: each row's valid key range is formed once, so every
    // element costs one add, one unsigned compare and one select.
    template <typename ScoreTile>
    CK_TILE_DEVICE static void
    ApplyRowRangeMask(ScoreTile& s, const FmhaMask& mask, index_t q_row0, index_t k_col0)
    {
        using Dstr           = typename ScoreTile::StaticTileDistribution;
        constexpr auto spans = ScoreTile::get_distributed_spans();
        using ColSpan        = remove_cvref_t<decltype(spans[I1])>;
        constexpr auto col0 =
            detail::make_tile_distributed_index(uniform_sequence_gen_t<ColSpan::Impl::size(), 0>{});
        sweep_tile_span(spans[I0], [&](auto idx0) {
            const index_t row =
                q_row0 +
                get_x_indices_from_distributed_indices(Dstr{}, make_tuple(idx0, col0)).at(I0);
            const auto range = mask.GetRowRangeUnsigned(row);
            uint32_t offset  = uint32_t(k_col0) - uint32_t(range.at(I0));
            uint32_t width   = range.at(I1);
            // Keep the row bounds opaque: otherwise the empty-row select is folded into a lane-mask
            // OR for every element.
            asm volatile("" : "+v"(offset), "+v"(width));
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto i_j = make_tuple(idx0, idx1);
                const auto col     = get_x_indices_from_distributed_indices(Dstr{}, i_j).at(I1);
                if(offset + uint32_t(col) >= width)
                    s(i_j) = -numeric<SMPLComputeDataType>::infinity();
            });
        });
    }

    // Prefill, double lds
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename KTracker,
              typename VTracker,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding>
    CK_TILE_HOST_DEVICE auto
    run(const QDramBlockWindowTmp& __restrict__ q_dram_block_window_tmp,       // M0*K0 tile
        const KDramBlockWindowTmp& __restrict__ k_dram_block_window_tmp,       // N0*K0 tile
        const VDramBlockWindowTmp& __restrict__ v_dram_block_window_tmp,       // N1*K1 tile
        const KTracker& k_tracker,                                             // K pages
        const VTracker& v_tracker,                                             // V pages
        const BiasDramBlockWindowTmp& __restrict__ bias_dram_block_window_tmp, // M0*N0 tile
        LSEaccDramBlockWindowTmp& __restrict__ lse_acc_dram_window_tmp,        // M0*1 tile
        FmhaMask mask,
        PositionEncoding position_encoding,
        float scale_s,
        void* __restrict__ smem_ptrk0,
        void* __restrict__ smem_ptrk1,
        void* __restrict__ smem_ptrv0,
        void* __restrict__ smem_ptrv1,
        float sink_v) const
    {
        ignore = bias_dram_block_window_tmp;
        ignore = position_encoding;
        static_assert(
            std::is_same_v<QDataType, remove_cvref_t<typename QDramBlockWindowTmp::DataType>> &&
                std::is_same_v<KDataType, remove_cvref_t<typename KDramBlockWindowTmp::DataType>> &&
                std::is_same_v<VDataType, remove_cvref_t<typename VDramBlockWindowTmp::DataType>>,
            "wrong!");

        // Q, K, and V use TDM global-to-LDS transfers; V is consumed through
        // transposed LDS loads.
        static_assert(kM0 == QDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kSubQKHeaddim == QDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN0 == KDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK0 == KDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kM0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kN0 == BiasDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "wrong!");
        // Contiguous V windows are N1*K1; paged ones are per-page views of untransposed
        // row-major V, seqlen_k rows by hdim_v.
        static_assert((kIsPagedKV ? kN0 : kN1) == VDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          (kIsPagedKV ? kN1 : kK1) ==
                              VDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "wrong!");
        // Block GEMM
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();

        using SaccBlockTileType = decltype(gemm_0.MakeCBlockTile());

        // reduction function for softmax
        const auto f_max        = [](auto e0, auto e1) { return max(e0, e1); };
        using OaccBlockTileType = decltype(gemm_1.MakeCBlockTile());

        using PvBlockGemm   = remove_cvref_t<decltype(gemm_1)>;
        using PvWarpGemm    = typename PvBlockGemm::WarpGemm;
        using PvCWarpTensor = typename PvWarpGemm::CWarpTensor;
        static_assert(PvBlockGemm::KIterPerWarp == 1 &&
                      PvBlockGemm::MIterPerWarp == Geometry::kPvMIter &&
                      PvBlockGemm::NIterPerWarp == Geometry::kPvNIter);
        static_assert(std::is_same_v<OaccDataType, float>);
        static_assert(std::is_same_v<remove_cvref_t<typename PvCWarpTensor::DataType>, float>);
        static_assert(std::is_same_v<typename Policy::OutputFragments::Fragment, fp32x8_t>);
        static_assert(PvCWarpTensor::get_thread_buffer_size() ==
                      Policy::OutputFragments::kElementsPerFragment);
        static_assert(Policy::OutputFragments::kNumDmsb == 2 * PvBlockGemm::MIterPerWarp);
        static_assert(Policy::OutputFragments::kNumN == PvBlockGemm::NIterPerWarp / 2);
        static_assert(OaccBlockTileType::get_thread_buffer_size() ==
                      Policy::OutputFragments::Mapping::kThreadBufferSize);
        if constexpr(Geometry::kN == Geometry::kDv)
            static_assert(std::is_same_v<typename SaccBlockTileType::StaticTileDistribution,
                                         typename OaccBlockTileType::StaticTileDistribution>,
                          "Equal-width score/output distributions must preserve the fragment "
                          "reconstruction map");

        auto o_acc = Policy::OutputFragments::MakeZero();

        // infer Sacc, S, P, M, L, Oacc type
        using SBlockTileType = decltype(cast_tile<SMPLComputeDataType>(OaccBlockTileType{}));

        using MLBlockTileType      = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));
        using ScoreMLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SaccBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));
        static_assert(
            std::is_same_v<typename ScoreMLBlockTileType::StaticTileDistribution,
                           typename MLBlockTileType::StaticTileDistribution>,
            "Score and output must retain identical row ownership after column reduction");

        // The shared kernel can supply a sink logit independently of kHasSink,
        // which controls sink tokens in the mask. A virtual sink has V=0; merge
        // it only at normalization so its logit cannot change BF16 P rounding.
        auto m = MLBlockTileType{};
        auto l = MLBlockTileType{};
        set_tile(m, -numeric<SMPLComputeDataType>::infinity());
        clear_tile(l);

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();

        const auto tile_range_result = [&]() {
            if constexpr(kHasSink)
                return mask.GetSinkTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
            else
            {
                auto [start, end] =
                    mask.GetTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
                return ck_tile::make_tuple(0, start, end);
            }
        }();
        const auto sink_seq_end           = tile_range_result.get(ck_tile::number<0>{});
        const auto logical_seqlen_k_start = tile_range_result.get(ck_tile::number<1>{});
        const auto logical_seqlen_k_end   = tile_range_result.get(ck_tile::number<2>{});

        const auto num_sink_loop = integer_divide_ceil(sink_seq_end, kN0);

        // check early exit if no work to do
        if constexpr(FmhaMask::IsMasking || kPadSeqLenK || kHasUnevenSplits)
        {
            const index_t logical_num_total_loop =
                integer_divide_ceil(logical_seqlen_k_end - logical_seqlen_k_start, kN0) +
                num_sink_loop;
            if(logical_num_total_loop <= 0)
            {
                if constexpr(kStoreLSE)
                {
                    auto lse_acc =
                        make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());

                    if(__builtin_isinf_sign(sink_v) >= 0)
                    {
                        set_tile(lse_acc, SMPLComputeDataType{sink_v * scale_s});
                    }
                    else
                    {
                        set_tile(lse_acc, -numeric<SMPLComputeDataType>::infinity());
                    }

                    store_tile(lse_acc_dram_window_tmp, lse_acc);
                }

                // Note: here occ are all cleard, return it
                // Note: q loaded but no fence, ignore it.
                return Policy::OutputFragments::template Reconstruct<OaccBlockTileType>(o_acc);
            }
        }

        // ---------------------------------------------------------------------
        // TDM configs for Q / K / V
        // pad_enable + pad_amount + pad_interval are compile-time, sourced from
        // the policy. workgroup_mask defaults to 0 (no cluster multicast).
        // V uses load_tile_tdm (single-box plain layout) -- same TDM machinery
        // as Q / K, with V dram dist switched to trivial tile-major and the
        // V LDS read view kept plain row-major (matches the write view).
        // ---------------------------------------------------------------------
        static_assert(kHeadCluster == 1, "2-slot qr_tdm_sched path does not use head clustering");
        auto [tdm_config_q, tdm_config_k, tdm_config_v] = MakeTdmConfigs();

        // K tile in LDS (sink-aware start)
        const auto kv_load_start =
            (sink_seq_end == 0 && logical_seqlen_k_start > 0) ? logical_seqlen_k_start : 0;
        const index_t physical_seqlen_k_start = logical_seqlen_k_start;
        const index_t physical_seqlen_k_end   = logical_seqlen_k_end;

        // Bias tile window (prefill path)
        const auto bias_origin = bias_dram_block_window_tmp.get_window_origin();
        auto bias_dram_window =
            make_tile_window(bias_dram_block_window_tmp.get_bottom_tensor_view(),
                             bias_dram_block_window_tmp.get_window_lengths(),
                             {bias_origin.at(number<0>{}), kv_load_start},
                             gemm_0.MakeCBlockTile().get_tile_distribution());

        // The page each window is on; a contiguous tracker has one page and no index state.
        auto i_page_block_k = k_tracker.get_block_index({kv_load_start, 0});
        auto k_dram_window =
            k_tracker.make_page_window(i_page_block_k,
                                       k_dram_block_window_tmp.get_window_lengths(),
                                       {kv_load_start, 0},
                                       Policy::template MakeKDramTileDistribution<Problem, true>());

        auto k_lds_write_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_read_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_write_window = make_tile_window(
            k_lds_write_view,
            Policy::template MakeKLdsBlockDescriptor<Problem, true>().get_lengths(),
            {0, 0});

        // V tile in LDS (sink-aware start)
        auto i_page_block_v = v_tracker.get_block_index({kv_load_start, 0});
        auto v_dram_window =
            v_tracker.make_page_window(i_page_block_v,
                                       v_dram_block_window_tmp.get_window_lengths(),
                                       {kv_load_start, 0},
                                       Policy::template MakeVDramTileDistribution<Problem>());

        auto v_lds_write_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<VDataType* __restrict__>(static_cast<char*>(smem_ptrv0)),
            Policy::template MakeVLdsBlockDescriptor<Problem>());

        auto v_lds_read_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<VDataType* __restrict__>(static_cast<char*>(smem_ptrv0)),
            Policy::template MakeVLdsBlockDescriptor<Problem>());

        auto v_lds_write_window =
            make_tile_window(v_lds_write_view,
                             Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto v_lds_read_window =
            make_tile_window(v_lds_read_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        const index_t num_total_loop =
            integer_divide_ceil(physical_seqlen_k_end - physical_seqlen_k_start, kN0) +
            num_sink_loop;

        constexpr bool kUseCountdownLoop     = Policy::template UseCountdownLoop<Problem>();
        constexpr bool kRematerializeVStride = Policy::template RematerializeVStride<Problem>();
        bool even_buffer                     = true;
        index_t i_total_loops                = 0;
        index_t remaining_loops              = num_total_loop;
        constexpr index_t k1_loops           = kN0 / kK1;

        static_assert(1 <= k1_loops);

        // Q tile in LDS
        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());

        void* const smem_ptrq = kOverlapQKVPrologue ? smem_ptrk1 : smem_ptrk0;

        auto q_lds_write_view = make_tensor_view<address_space_enum::lds>(
            static_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_read_view = make_tensor_view<address_space_enum::lds>(
            static_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_store_window =
            make_tile_window(q_lds_write_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto q_lds_read_window =
            make_tile_window(q_lds_read_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        if constexpr(kOverlapQKVPrologue)
        {
            static_assert(Policy::template GetSmemSizeQ<Problem>() <=
                              Policy::kLdsOffsetV0 - Policy::kLdsOffsetK1,
                          "Q in the K1 slot overlaps the V0 buffer");
            // No TDM completion order is assumed.
            load_tile_tdm(tdm_config_q, q_lds_store_window, q_dram_window);
            load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
            s_wait_tensorcnt_barrier<0>();
        }
        else
        {
            load_tile_tdm(tdm_config_q, q_lds_store_window, q_dram_window);
            s_wait_tensorcnt_barrier<0>();
        }
        auto q_tile = load_tile(q_lds_read_window);

        block_sync_lds<0>();
        // Fixed TDM prologue: current K/V and the first look-ahead K buffer. With
        // kOverlapQKVPrologue K0 and V0 were already issued above, so only K1 follows.
        if constexpr(!kOverlapQKVPrologue)
        {
            load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
        }
        i_page_block_k = k_tracker.move_tile_window(i_page_block_k, k_dram_window, {kN0, 0});
        // K1 is consumed at iteration 1. A one-tile prefix must jump before K1 loads.
        if constexpr(kHasSink)
        {
            if(num_sink_loop == 1 && num_total_loop > 1)
                i_page_block_k = k_tracker.move_tile_window(
                    i_page_block_k, k_dram_window, {physical_seqlen_k_start - sink_seq_end, 0});
        }
        k_lds_write_window.set_bottom_tensor_view_data_ptr(
            static_cast<KDataType* __restrict__>(smem_ptrk1));
        load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);

        auto initial_k_lds_su_read_window =
            make_tile_window(k_lds_read_view,
                             make_tuple(number<Geometry::kQkSuColumns>{}, number<kQKHeaddim>{}),
                             {0, 0},
                             Policy::template MakeKSuRegTileDistribution<Problem>());
        constexpr index_t k_lds_insts = initial_k_lds_su_read_window.get_num_of_access();
        constexpr index_t v_lds_insts = v_lds_read_window.get_num_of_access();
        static_assert(k_lds_insts <= Geometry::kKSuLoadCount &&
                      v_lds_insts == Geometry::kVStageLoadCount);

        s_wait_tensorcnt_barrier<Policy::kKPrefetchTensorCount>();
        initial_k_lds_su_read_window.set_bottom_tensor_view_data_ptr(
            static_cast<KDataType* __restrict__>(smem_ptrk0));
        auto k_su0_tile = load_tile(initial_k_lds_su_read_window);

        __builtin_amdgcn_sched_barrier(0);

        auto mainloop = [&](KDataType* __restrict__ k_lds_write_ptr,
                            KDataType* __restrict__ k_lds_read_ptr,
                            KDataType* __restrict__ v_lds_write_ptr,
                            KDataType* __restrict__ v_lds_read_ptr) {
            typename Policy::PreparedLdsReadContext prepared_lds_reads{};
            SaccBlockTileType s_acc;

            decltype(load_tile_transpose(v_lds_read_window)) v_tile;
            [[maybe_unused]] float pv_output_scale_m0 = 1.0f;
            [[maybe_unused]] float pv_output_scale_m1 = 1.0f;
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_lds_read_ptr);

            auto run_fragment_pv_stage = [&](auto stage,
                                             const auto& a_block_tensor,
                                             const auto& b_block_tensor,
                                             auto& next_b_block_tensor,
                                             const auto& b_lds_window) {
                auto rescale_fragment = [&](auto ordinal) {
                    Policy::template RescaleOutputFragment<decltype(ordinal)::value>(
                        o_acc, pv_output_scale_m0, pv_output_scale_m1);
                };
                Schedule::template RunPvStagePrelude<Mode, decltype(stage)::value>(
                    [&](auto ordinal) { rescale_fragment(ordinal); });
                auto emit_rescale = [&](auto ordinal) {
                    __builtin_amdgcn_sched_barrier(0);
                    rescale_fragment(ordinal);
                };
                EmitPvScheduledStageWithKeepAlive<decltype(stage)::value>(gemm_1,
                                                                          o_acc,
                                                                          a_block_tensor,
                                                                          b_block_tensor,
                                                                          next_b_block_tensor,
                                                                          b_lds_window,
                                                                          prepared_lds_reads,
                                                                          emit_rescale);
            };

            auto run_pv = [&](const auto& p_tile_in) {
                auto p_tile = p_tile_in;
                if constexpr(Policy::kMaterializePvOperandA)
                {
                    Policy::MaterializeFragment(p_tile.get_thread_buffer());
                    __builtin_amdgcn_sched_barrier(0);
                }
                Policy::EnterPvWavePriority();
                if constexpr(1 < k1_loops)
                {
                    static_for<0, k1_loops - 1, 1>{}([&](auto i_k1) {
                        move_tile_window(v_lds_read_window, {kK1, 0});
                        decltype(v_tile) v_tile_switch;
                        auto p_tile_stage = get_slice_tile(
                            p_tile, sequence<0, i_k1 * kK1>{}, sequence<kM0, (i_k1 + 1) * kK1>{});
                        run_fragment_pv_stage(
                            i_k1, p_tile_stage, v_tile, v_tile_switch, v_lds_read_window);
                        v_tile = v_tile_switch;
                    });
                    move_tile_window(v_lds_read_window, {-kK1 * (k1_loops - 1), 0});
                }

                auto p_tile_last = get_slice_tile(
                    p_tile, sequence<0, (k1_loops - 1) * kK1>{}, sequence<kM0, k1_loops * kK1>{});
                auto k_lds_su0_read_window = make_tile_window(
                    k_lds_read_view,
                    make_tuple(number<Geometry::kQkSuColumns>{}, number<kQKHeaddim>{}),
                    {0, 0},
                    Policy::template MakeKSuRegTileDistribution<Problem>());
                k_lds_su0_read_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
                run_fragment_pv_stage(number<Geometry::kPvStages - 1>{},
                                      p_tile_last,
                                      v_tile,
                                      k_su0_tile,
                                      k_lds_su0_read_window);
            };

            auto begin_iteration = [&]() {
                // Fixed boundary: start the current V TDM transfer.
                Policy::template PrepareIterationLdsReads<Problem>(prepared_lds_reads,
                                                                   k_lds_read_view,
                                                                   k_lds_write_ptr,
                                                                   v_lds_read_window,
                                                                   k_lds_read_ptr);
                __builtin_amdgcn_sched_barrier(0);

                // Reuse the V LDS buffer only after the preceding reads have completed.
                block_sync_lds<k_lds_insts>();
                // V is prefetched one iteration before its consumer.
                if constexpr(kHasSink)
                {
                    if(i_total_loops == num_sink_loop - 1 && i_total_loops + 1 < num_total_loop)
                        i_page_block_v =
                            v_tracker.move_tile_window(i_page_block_v,
                                                       v_dram_window,
                                                       {physical_seqlen_k_start - sink_seq_end, 0});
                }
                i_page_block_v =
                    v_tracker.move_tile_window(i_page_block_v, v_dram_window, {kN0, 0});
                v_lds_write_window.set_bottom_tensor_view_data_ptr(v_lds_write_ptr);
                if constexpr(kRematerializeVStride)
                {
                    v_dram_window.tdm_load_to_lds(
                        tdm_config_v,
                        v_lds_write_window,
                        make_null_tile_window(v_dram_window.get_window_lengths()),
                        number<-1>{},
                        bool_constant<false>{},
                        bool_constant<true>{});
                }
                else
                {
                    load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
                }
            };

            auto run_qk = [&] {
                // STAGE 1, QK gemm (every slice of s_acc is overwritten by set_slice_tile below)
                EmitQkScheduledStages(q_tile,
                                      k_su0_tile,
                                      k_lds_read_view,
                                      k_lds_write_ptr,
                                      v_lds_read_window,
                                      s_acc,
                                      v_tile,
                                      prepared_lds_reads);
            };

            auto process_score = [&]() {
                Policy::EnterScoreWavePriority();
                constexpr bool kDeferTensorReady = Mode::kDeferTensorReady;
                if constexpr(!kDeferTensorReady)
                    s_wait_tensorcnt_barrier<Policy::kVPrefetchTensorCount>();

                // Sink-aware k_origin (prefill path)
                const auto k_origin = [&]() {
                    if constexpr(kUseCountdownLoop)
                    {
                        // V's window already points one prefetched tile ahead.
                        return make_tuple(
                            v_tracker
                                    .to_global_window_origin(i_page_block_v,
                                                             v_dram_window.get_window_origin())
                                    .at(I0) -
                                kN0,
                            0);
                    }
                    // Load captured scalars into SSA temporaries before the ternary so SimplifyCFG
                    // selects values rather than reference-capture stack pointers (preserving SROA
                    // and zero scratch on sink/bias specializations).
                    const index_t cur_loop    = i_total_loops;
                    const index_t sink_loops  = num_sink_loop;
                    const index_t sink_start  = kv_load_start;
                    const index_t range_start = physical_seqlen_k_start;
                    const bool in_sink_phase  = (sink_loops > cur_loop);
                    return make_tuple(kN0 * cur_loop + (in_sink_phase
                                                            ? sink_start
                                                            : range_start - kN0 * sink_loops),
                                      0);
                }();
                if constexpr(kUseCountdownLoop)
                {
                    // Under kRowRangeMask (SimplifiedGenericAttentionMask<true> and
                    // GenericAttentionMask<true, IsLocal> without sinks), GetTileRangeAlongX rounds
                    // physical_seqlen_k_start down and physical_seqlen_k_end up to multiples of kN0
                    // (after the empty-range early exit above), so k_origin + kN0 ==
                    // physical_seqlen_k_end on remaining_loops == 1, while IsEdgeTileForValidRows +
                    // ApplyRowRangeMask already mask columns >= x_total. Omitting the unreachable
                    // need_split_check block prevents clang 24 LICM from hoisting per-column
                    // (physical_seqlen_k_end - 1 - col_offset) VGPRs across mainloop.
                    bool need_split_check = false;
                    if constexpr(kHasUnevenSplits && !kRowRangeMask)
                    {
                        const bool needs_tail_predicate =
                            k_origin.at(I0) + kN0 > physical_seqlen_k_end;
                        need_split_check = remaining_loops == 1 && needs_tail_predicate;
                    }
                    bool need_mask_check = false;
                    if constexpr(kPadSeqLenK || FmhaMask::IsMasking)
                    {
                        need_mask_check = mask.IsEdgeTileForValidRows(
                            q_origin.at(I0), k_origin.at(I0), number<kM0>{}, number<kN0>{});
                    }

                    if constexpr(FmhaMask::IsMasking)
                    {
                        if constexpr(kRowRangeMask)
                        {
                            if(__builtin_expect(need_mask_check, false))
                                ApplyRowRangeMask(s_acc, mask, q_origin.at(I0), k_origin.at(I0));
                        }
                        else
                        {
                            if(__builtin_expect(need_split_check, false))
                            {
                                set_tile_if(s_acc,
                                            -numeric<SMPLComputeDataType>::infinity(),
                                            [&](auto tile_idx) {
                                                const auto col = k_origin.at(I0) + tile_idx.at(I1);
                                                return physical_seqlen_k_end <= col;
                                            });
                            }
                            if(__builtin_expect(need_mask_check, false))
                            {
                                // Non-row-range masks (the countdown loop excludes sinks).
                                set_tile_if(s_acc,
                                            -numeric<SMPLComputeDataType>::infinity(),
                                            [&](auto tile_idx) {
                                                const auto row = q_origin.at(I0) + tile_idx.at(I0);
                                                const auto col = k_origin.at(I0) + tile_idx.at(I1);
                                                return mask.IsOutOfBound(row, col);
                                            });
                            }
                        }
                    }
                    else if(__builtin_expect(need_split_check || need_mask_check, false))
                    {
                        set_tile_if(
                            s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                                const auto row = q_origin.at(I0) + tile_idx.at(I0);
                                const auto col = k_origin.at(I0) + tile_idx.at(I1);
                                return (need_split_check && physical_seqlen_k_end <= col) ||
                                       (need_mask_check && mask.IsOutOfBound(row, col));
                            });
                    }
                }
                else
                {
                    if constexpr(kHasUnevenSplits)
                    {
                        const bool needs_tail_predicate =
                            k_origin.at(I0) + kN0 > physical_seqlen_k_end;
                        const bool is_last_loop = kUseCountdownLoop
                                                      ? remaining_loops == 1
                                                      : i_total_loops == (num_total_loop - 1);
                        if(is_last_loop && needs_tail_predicate)
                        {
                            set_tile_if(
                                s_acc,
                                -numeric<SMPLComputeDataType>::infinity(),
                                [&, physical_seqlen_k_end_ = physical_seqlen_k_end](auto tile_idx) {
                                    const auto col = k_origin.at(I0) + tile_idx.at(I1);

                                    {
                                        return physical_seqlen_k_end_ <= col;
                                    }
                                });
                        }
                    }

                    if constexpr(kPadSeqLenK || FmhaMask::IsMasking)
                    {
                        // Rows past seqlen_q are never stored (the kernel's O and LSE views are
                        // bounded by seqlen_q), so they do not force the per-pixel check on every
                        // key tile of a partial last query tile.
                        bool need_perpixel_check = mask.IsEdgeTileForValidRows(
                            q_origin.at(I0), k_origin.at(I0), number<kM0>{}, number<kN0>{});
                        if constexpr(kRowRangeMask)
                        {
                            if(need_perpixel_check)
                                ApplyRowRangeMask(s_acc, mask, q_origin.at(I0), k_origin.at(I0));
                        }
                        else if(need_perpixel_check)
                        {
                            // Sink tokens or the generic mask.
                            set_tile_if(s_acc,
                                        -numeric<SMPLComputeDataType>::infinity(),
                                        [&](auto tile_idx) {
                                            const auto row = q_origin.at(I0) + tile_idx.at(I0);
                                            const auto col = k_origin.at(I0) + tile_idx.at(I1);
                                            if constexpr(kHasSink)
                                                return mask.IsOutOfSinkBound(row, col);
                                            else
                                                return mask.IsOutOfBound(row, col);
                                        });
                        }
                    }
                }

                // Sink->normal window jump (prefill path)
                if constexpr(kHasSink)
                {
                    if(i_total_loops == num_sink_loop - 1)
                    {
                        move_tile_window(bias_dram_window,
                                         {0, physical_seqlen_k_start - sink_seq_end});
                    }
                }

                // move bias window (prefill path)
                move_tile_window(bias_dram_window, {0, kN0});
            };

            auto run_softmax = [&] {
                // Gemm1
                auto s_new = cast_tile<SMPLComputeDataType>(s_acc); // S{j}

                auto p_tile = [&]() {
                    static_assert(kNWarp == 1);
                    static_assert(std::is_same_v<SaccDataType, float> &&
                                  std::is_same_v<SMPLComputeDataType, float>);
                    float delta_m0;
                    float delta_m1;
                    bool need_rescale_m0 = true;
                    bool need_rescale_m1 = true;
                    Schedule::template RunSplitSoftmax<Mode>(
                        [&]() {
                            Policy::template RunSplitSoftmaxPart01<Problem>(s_new,
                                                                            m,
                                                                            scale_s,
                                                                            delta_m0,
                                                                            delta_m1,
                                                                            need_rescale_m0,
                                                                            need_rescale_m1);
                        },
                        [&]() { s_wait_tensorcnt_barrier<Policy::kVPrefetchTensorCount>(); },
                        [&](auto ordinal) {
                            const float scale_m0 = Mode::kEarlyOutputRescale
                                                       ? SplitSoftmax::Exp2(delta_m0)
                                                       : pv_output_scale_m0;
                            const float scale_m1 = Mode::kEarlyOutputRescale
                                                       ? SplitSoftmax::Exp2(delta_m1)
                                                       : pv_output_scale_m1;
                            Policy::template RescaleOutputFragmentWithSkip<
                                decltype(ordinal)::value>(
                                o_acc, scale_m0, scale_m1, need_rescale_m0, need_rescale_m1);
                        },
                        [&](auto) {
                            Policy::template RunSplitSoftmaxPart2AndGetScale<Problem, true>(
                                s_new,
                                m,
                                l,
                                scale_s,
                                delta_m0,
                                delta_m1,
                                pv_output_scale_m0,
                                pv_output_scale_m1);
                        });
                    return MakePForGemm1<decltype(gemm_1)>(s_new);
                }();
                return p_tile;
            };

            auto load_next_k = [&]() {
                Schedule::template RunNextK<Mode>(
                    [&]() { s_wait_tensorcnt<Policy::kVPrefetchTensorCount>(); },
                    [&]() {
                        // Fixed boundary: the next K TDM transfer follows softmax.
                        block_sync_lds<v_lds_insts>();
                        // The K transfer here feeds iteration i+2, beyond the already prefetched
                        // K1.
                        if constexpr(kHasSink)
                        {
                            if(i_total_loops == num_sink_loop - 2 &&
                               i_total_loops + 2 < num_total_loop)
                                i_page_block_k = k_tracker.move_tile_window(
                                    i_page_block_k,
                                    k_dram_window,
                                    {physical_seqlen_k_start - sink_seq_end, 0});
                        }
                        i_page_block_k =
                            k_tracker.move_tile_window(i_page_block_k, k_dram_window, {kN0, 0});
                        k_lds_write_window.set_bottom_tensor_view_data_ptr(k_lds_write_ptr);
                        load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
                    });
            };

            auto advance_iteration = [&]() {
                Policy::EnterQkWavePriority();
                // Fixed boundary: wait for the next K tile before advancing.
                s_wait_tensorcnt_barrier<Policy::kKPrefetchTensorCount>();
            };

            auto tile_ops = MakeFmhaTdmSchedTileOps(begin_iteration,
                                                    run_qk,
                                                    process_score,
                                                    run_softmax,
                                                    load_next_k,
                                                    run_pv,
                                                    advance_iteration);
            Schedule::Run(tile_ops);
        }; // mainloop

        const index_t num_pipeline_loop = num_total_loop;
        Policy::EnterQkWavePriority();
        do
        {
            bool is_even_loop    = kUseCountdownLoop ? even_buffer : i_total_loops % 2 == 0;
            auto k_lds_write_ptr = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk0)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk1);
            auto k_lds_read_ptr  = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk1)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk0);
            auto v_lds_write_ptr = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv1)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv0);
            auto v_lds_read_ptr  = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv0)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv1);
            mainloop(k_lds_write_ptr, k_lds_read_ptr, v_lds_write_ptr, v_lds_read_ptr);
            if constexpr(kUseCountdownLoop)
            {
                even_buffer = !even_buffer;
                --remaining_loops;
            }
            else
            {
                i_total_loops++;
            }
        } while(kUseCountdownLoop ? remaining_loops > 0 : i_total_loops < num_pipeline_loop);
        Policy::ExitMainloopWavePriority();
        Policy::FinalizeRowSum(l);

        // Reconstruct the CK tensor only at the final normalization boundary.
        auto output = Policy::OutputFragments::template Reconstruct<OaccBlockTileType>(o_acc);
        constexpr auto o_spans = decltype(output)::get_distributed_spans();

        if constexpr(kEnableVirtualSink)
        {
            if(__builtin_isinf_sign(sink_v) != -1)
            {
                auto lse_acc =
                    make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());
                const float sink_natural = sink_v * scale_s;
                const float sink_log2    = sink_natural * kLog2e;
                sweep_tile_span(o_spans[I0], [&](auto idx0) {
                    constexpr auto i_idx = make_tuple(idx0);
                    float output_scale;
                    float merged_lse;
                    if(__builtin_isnan(sink_natural))
                    {
                        output_scale = sink_natural;
                        merged_lse   = sink_natural;
                    }
                    else if(l[i_idx] == 0.f || __builtin_isinf_sign(sink_natural) > 0)
                    {
                        output_scale = 0.f;
                        merged_lse   = sink_natural;
                    }
                    else
                    {
                        const float real_log2   = m[i_idx] * scale_s;
                        const float merged_max  = max(real_log2, sink_log2);
                        const float real_weight = SplitSoftmax::Exp2(real_log2 - merged_max);
                        const float sink_weight = SplitSoftmax::Exp2(sink_log2 - merged_max);
                        const float merged_sum = __builtin_fmaf(l[i_idx], real_weight, sink_weight);
                        output_scale           = real_weight / merged_sum;
                        merged_lse             = merged_max * kInvLog2e + log(merged_sum);
                    }
                    if constexpr(kStoreLSE)
                        lse_acc(i_idx) = merged_lse;
                    sweep_tile_span(o_spans[I1], [&](auto idx1) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        // Explicit zeros also cover empty rows and an infinite sink.
                        output(i_j_idx) =
                            output_scale == 0.f ? 0.f : output(i_j_idx) * output_scale;
                    });
                });
                if constexpr(kStoreLSE)
                    store_tile(lse_acc_dram_window_tmp, lse_acc);
            }
            else
            {
                FinalizeRealTokens(output, m, l, lse_acc_dram_window_tmp, scale_s);
            }
        }
        else
        {
            FinalizeRealTokens(output, m, l, lse_acc_dram_window_tmp, scale_s);
        }

        Schedule::template RunEpilogue<Mode>(
            [&]() {
                // A partial prefetch wait can leave the terminal look-ahead TDM in flight.
                s_wait_tensorcnt<0>();
            },
            [&]() {
                // The final PV stage's next-K reads have no consumer in the last iteration.
                s_wait_dscnt<0>();
            });

        return output;
    }

    // 8-wave M256xN128 3-slot LDS 1-barrier pipeline (LO waves 0..3 / HI waves 4..7).
    // Note: retired from default generated dispatch (superseded by M128xN256/M128xN128 ASM);
    // retained for compile-time policy/config checks only (no dispatch numeric GPU coverage).
    // Pairs PV(u-1) + QK(u) (128 WMMAs, priority 2) against the peer half's Softmax (~800
    // VALU/TRANS cycles, priority 0) across one hardware barrier per 128-column KV tile over a
    // shared 3-slot K+V LDS ring: unmasked BF16 and no-LSE FP16 run a unified one-sided
    // PhaseBarrier + 3-step constant-slot unrolled loop (UseM256UnifiedUnroll3), while masked
    // and LSE-storing FP16 variants run split anti-phase LO/HI loops.
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding>
    CK_TILE_HOST_DEVICE auto
    run_m256_3slot(const QDramBlockWindowTmp& __restrict__ q_dram_block_window_tmp,
                   const KDramBlockWindowTmp& __restrict__ k_dram_block_window_tmp,
                   const VDramBlockWindowTmp& __restrict__ v_dram_block_window_tmp,
                   const BiasDramBlockWindowTmp& __restrict__ bias_dram_block_window_tmp,
                   LSEaccDramBlockWindowTmp& __restrict__ lse_acc_dram_window_tmp,
                   FmhaMask mask,
                   PositionEncoding position_encoding,
                   float scale_s,
                   void* __restrict__ smem_ptrk0,
                   void* __restrict__ smem_ptrk1,
                   void* __restrict__ smem_ptrk2,
                   void* __restrict__ smem_ptrv0,
                   void* __restrict__ smem_ptrv1,
                   void* __restrict__ smem_ptrv2,
                   float sink_v) const
    {
        ignore = bias_dram_block_window_tmp;
        ignore = position_encoding;
        ignore = sink_v;
        static_assert(Policy::kNumKvLdsSlots == 3 && Geometry::kM == 256 && Geometry::kWaves == 8,
                      "run_m256_3slot requires 8-wave M256 3-slot policy geometry");
        static_assert((!FmhaMask::IsMasking || kRowRangeMask) && !kHasSink && !kEnableVirtualSink &&
                          BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !kHasLogitsSoftCap,
                      "run_m256_3slot supports unmasked or kRowRangeMask bias/sink-free problems "
                      "(!kHasSink && !kEnableVirtualSink)");
        static_assert(Mode::kEarlyOutputRescale && !Mode::kStreamOutputRescale &&
                          Policy::kMaterializePvOperandA,
                      "run_m256_3slot requires early output rescale and upfront P materialization");

        constexpr auto gemm_0                = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1                = Policy::template GetPVBlockGemm<Problem>();
        constexpr bool kRematerializeVStride = Policy::template RematerializeVStride<Problem>();
        using SaccBlockTileType              = decltype(gemm_0.MakeCBlockTile());
        using OaccBlockTileType              = decltype(gemm_1.MakeCBlockTile());
        const auto f_max                     = [](auto e0, auto e1) { return max(e0, e1); };

        auto o_acc            = Policy::OutputFragments::MakeZero();
        using SBlockTileType  = decltype(cast_tile<SMPLComputeDataType>(OaccBlockTileType{}));
        using MLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));

        auto m = MLBlockTileType{};
        auto l = MLBlockTileType{};
        set_tile(m, -numeric<SMPLComputeDataType>::infinity());
        clear_tile(l);

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();
        const auto [k_start_raw, k_end_raw] =
            mask.GetTileRangeAlongX(q_origin.at(I0), number<kM0>{}, number<kN0>{});
        // Pin workgroup-uniform loop bounds and LDS slot offsets once in the prologue so LLVM's
        // UniformityAnalysis proves every "+s" inline-asm operand in k_ptr_at / v_ptr_at /
        // mask_score_tile is wave-uniform even when run_m256_3slot is compiled out-of-line
        // (without -mllvm -amdgpu-function-calls=false) or at lower optimization levels, without
        // placing convergent readfirstlane intrinsics inside the hot mainloop.
        const index_t k_start               = amd_wave_read_first_lane(k_start_raw);
        const index_t k_end                 = amd_wave_read_first_lane(k_end_raw);
        const index_t physical_seqlen_k_end = k_end;
        const index_t num_total_loop        = integer_divide_ceil(k_end - k_start, kN0);

        if constexpr(FmhaMask::IsMasking || kPadSeqLenK || kHasUnevenSplits)
        {
            if(num_total_loop <= 0)
            {
                if constexpr(kStoreLSE)
                {
                    auto lse_acc =
                        make_static_distributed_tensor<LSEDataType>(m.get_tile_distribution());
                    set_tile(lse_acc, -numeric<SMPLComputeDataType>::infinity());
                    store_tile(lse_acc_dram_window_tmp, lse_acc);
                }
                return Policy::OutputFragments::template Reconstruct<OaccBlockTileType>(o_acc);
            }
        }

        auto [tdm_config_q, tdm_config_k, tdm_config_v] = MakeTdmConfigs();

        auto k_dram_window =
            make_tile_window(k_dram_block_window_tmp,
                             {k_start, 0},
                             Policy::template MakeHalfGroupKDramTileDistribution<Problem>());
        auto v_dram_window =
            make_tile_window(v_dram_block_window_tmp,
                             {k_start, 0},
                             Policy::template MakeHalfGroupVDramTileDistribution<Problem>());
        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());

        KDataType* k_slots[3] = {static_cast<KDataType* __restrict__>(smem_ptrk0),
                                 static_cast<KDataType* __restrict__>(smem_ptrk1),
                                 static_cast<KDataType* __restrict__>(smem_ptrk2)};
        assert(((reinterpret_cast<uintptr_t>(smem_ptrk0) | reinterpret_cast<uintptr_t>(smem_ptrk1) |
                 reinterpret_cast<uintptr_t>(smem_ptrk2)) &
                (Policy::kKVectorByteAlignment - 1u)) == 0u);
        VDataType* v_slots[3]    = {static_cast<VDataType* __restrict__>(smem_ptrv0),
                                    static_cast<VDataType* __restrict__>(smem_ptrv1),
                                    static_cast<VDataType* __restrict__>(smem_ptrv2)};
        char* const smem_base    = static_cast<char*>(smem_ptrk0);
        auto uniform_smem_offset = [smem_base](const void* ptr) -> uint32_t {
            return amd_wave_read_first_lane(
                static_cast<uint32_t>(static_cast<const char*>(ptr) - smem_base));
        };
        const uint32_t k_slot_offs[3] = {
            0u, uniform_smem_offset(smem_ptrk1), uniform_smem_offset(smem_ptrk2)};
        const uint32_t v_slot_offs[3] = {uniform_smem_offset(smem_ptrv0),
                                         uniform_smem_offset(smem_ptrv1),
                                         uniform_smem_offset(smem_ptrv2)};
        // Optimization-only "+s" barriers keep uniform offsets in SGPRs across LICM/CSE/ISel.
        // Gate on __OPTIMIZE__ because -O0 spills locals through per-lane addrspace(5) allocas,
        // whose reloads are unconditionally divergent in AMDGPU UniformityAnalysis.
        auto k_ptr_at = [&](uint32_t byte_off) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__OPTIMIZE__)
            asm volatile("" : "+s"(byte_off));
#endif
            return reinterpret_cast<KDataType*>(smem_base + byte_off);
        };
        auto v_ptr_at = [&](uint32_t byte_off) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__OPTIMIZE__)
            asm volatile("" : "+s"(byte_off));
#endif
            return reinterpret_cast<VDataType*>(smem_base + byte_off);
        };

        auto k_lds_write_view = make_tensor_view<address_space_enum::lds>(
            k_slots[0], Policy::template MakeKLdsBlockDescriptor<Problem, true>());
        auto k_lds_read_view = make_tensor_view<address_space_enum::lds>(
            k_slots[0], Policy::template MakeKLdsBlockDescriptor<Problem, true>());
        auto k_lds_write_window = make_tile_window(
            k_lds_write_view,
            Policy::template MakeKLdsBlockDescriptor<Problem, true>().get_lengths(),
            {0, 0});

        auto v_lds_write_view = make_tensor_view<address_space_enum::lds>(
            v_slots[0], Policy::template MakeVLdsWriteBlockDescriptor<Problem>());
        auto v_lds_read_view = make_tensor_view<address_space_enum::lds>(
            v_slots[0], Policy::template MakeVLdsReadBlockDescriptor<Problem>());
        auto v_lds_write_window =
            make_tile_window(v_lds_write_view,
                             Policy::template MakeVLdsWriteBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});
        auto v_lds_read_window =
            make_tile_window(v_lds_read_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        // Stage Q (69,632 B) across V1+V2 (73,728 B) so Q, K(0), V(0), and K(1) load concurrently.
        static_assert(Policy::template GetSmemSizeQ<Problem>() <=
                          Policy::kLdsArenaSize - Policy::kLdsOffsetV1,
                      "M256 Q staging exceeds V1+V2 LDS region");
        void* const smem_ptrq = smem_ptrv1;
        auto q_lds_view       = make_tensor_view<address_space_enum::lds>(
            static_cast<QDataType*>(smem_ptrq),
            Policy::template MakeQLdsBlockDescriptor<Problem>());
        auto q_lds_store_window = make_tile_window(
            q_lds_view, Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto q_lds_read_window =
            make_tile_window(q_lds_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        const auto warp_id    = Policy::GetUniformWarpId();
        const bool is_hi_wave = Policy::IsHighWave(warp_id);
        if constexpr(kHeadCluster > 1)
        {
            cluster_barrier();
        }
        load_tile_tdm(tdm_config_q, q_lds_store_window, q_dram_window);
        if(is_hi_wave)
        {
            load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
        }
        else
        {
            load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            if(num_total_loop > 1)
            {
                move_tile_window(k_dram_window, {kN0, 0});
                k_lds_write_window.set_bottom_tensor_view_data_ptr(k_slots[1]);
                load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            }
        }
        s_wait_tensorcnt_barrier<0>();

        const auto q_tile = load_tile(q_lds_read_window);
        auto initial_k_su_window =
            make_tile_window(k_lds_read_view,
                             make_tuple(number<Geometry::kQkSuColumns>{}, number<kQKHeaddim>{}),
                             {0, 0},
                             Policy::template MakeKSuRegTileDistribution<Problem>());
        initial_k_su_window.set_bottom_tensor_view_data_ptr(k_slots[0]);
        auto k_su0_init = load_tile(initial_k_su_window);
        if constexpr(kHeadCluster > 1)
        {
            // Ensure every peer in the cluster has finished reading Q from V1+V2 before any peer
            // issues V(1) multicast into V1, and align initial V(1) multicast submission.
            s_wait_dscnt<0>();
            cluster_barrier();
        }
        else
        {
            block_sync_lds<0>();
        }

        using KSuTileType          = decltype(k_su0_init);
        using VTileType            = decltype(load_tile_transpose(v_lds_read_window));
        constexpr index_t k1_loops = kN0 / kK1;

        auto issue_k_prefetch = [&](KDataType* k_dst, index_t k_step) {
            move_tile_window(k_dram_window, {k_step, 0});
            k_lds_write_window.set_bottom_tensor_view_data_ptr(k_dst);
            load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
        };

        auto issue_v_prefetch = [&](VDataType* v_dst, index_t k_step) {
            move_tile_window(v_dram_window, {k_step, 0});
            v_lds_write_window.set_bottom_tensor_view_data_ptr(v_dst);
            if constexpr(kRematerializeVStride)
            {
                v_dram_window.tdm_load_to_lds(
                    tdm_config_v,
                    v_lds_write_window,
                    make_null_tile_window(v_dram_window.get_window_lengths()),
                    number<-1>{},
                    bool_constant<false>{},
                    bool_constant<true>{});
            }
            else
            {
                load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
            }
        };

        auto run_qk_with_context = [&](KSuTileType k_su_in,
                                       KDataType* k_curr_ptr,
                                       VDataType* v_curr_ptr,
                                       typename Policy::PreparedLdsReadContext ctx_qk) {
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_curr_ptr);
            SaccBlockTileType s_acc_out;
            VTileType v_su0_out;
            EmitQkScheduledStages(q_tile,
                                  k_su_in,
                                  k_lds_read_view,
                                  k_curr_ptr,
                                  v_lds_read_window,
                                  s_acc_out,
                                  v_su0_out,
                                  ctx_qk);
            return ck_tile::make_tuple(s_acc_out, v_su0_out);
        };

        auto run_qk_tile = [&](KSuTileType k_su_in, KDataType* k_curr_ptr, VDataType* v_curr_ptr) {
            Policy::EnterQkWavePriority();
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_curr_ptr);
            const auto prepared_qk = Policy::template PrepareQkSlotLdsReads<Problem>(
                k_lds_read_view, k_curr_ptr, v_lds_read_window);
            __builtin_amdgcn_sched_barrier(0);
            return run_qk_with_context(k_su_in, k_curr_ptr, v_curr_ptr, prepared_qk);
        };

        auto mask_score_tile = [&](SaccBlockTileType& s_acc_inout,
                                   index_t k_col0,
                                   bool is_last_tile) {
            if constexpr(kRowRangeMask)
            {
                ignore              = is_last_tile;
                uint32_t k_col0_u32 = static_cast<uint32_t>(k_col0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__OPTIMIZE__)
                // Pin k_col0 in an SGPR so LLVM LICM cannot hoist per-column VGPR expressions
                // across the 128-WMMA PV+QK mainloop body.
                asm volatile("" : "+s"(k_col0_u32));
#endif
                const index_t opaque_k_col0 = static_cast<index_t>(k_col0_u32);
                if(__builtin_expect(
                       mask.IsEdgeTileForValidRows(
                           q_origin.at(I0), opaque_k_col0, number<kM0>{}, number<kN0>{}),
                       false))
                {
                    ApplyRowRangeMask(s_acc_inout, mask, q_origin.at(I0), opaque_k_col0);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            else if constexpr(kHasUnevenSplits || kPadSeqLenK)
            {
                uint32_t k_col0_u32 = static_cast<uint32_t>(k_col0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__OPTIMIZE__)
                asm volatile("" : "+s"(k_col0_u32));
#endif
                const index_t opaque_k_col0 = static_cast<index_t>(k_col0_u32);
                if(__builtin_expect(is_last_tile, false) &&
                   __builtin_expect(opaque_k_col0 + kN0 > physical_seqlen_k_end, false))
                {
                    using Dstr           = typename SaccBlockTileType::StaticTileDistribution;
                    constexpr auto spans = SaccBlockTileType::get_distributed_spans();
                    using RowSpan        = remove_cvref_t<decltype(spans[I0])>;
                    constexpr auto row0  = detail::make_tile_distributed_index(
                        uniform_sequence_gen_t<RowSpan::Impl::size(), 0>{});
                    int32_t valid_cols =
                        static_cast<int32_t>(physical_seqlen_k_end - opaque_k_col0);
                    asm volatile("" : "+v"(valid_cols));
                    sweep_tile_span(spans[I1], [&](auto idx1) {
                        const int32_t col =
                            get_x_indices_from_distributed_indices(Dstr{}, make_tuple(row0, idx1))
                                .at(I1);
                        const bool oob = (col >= valid_cols);
                        sweep_tile_span(spans[I0], [&](auto idx0) {
                            if(oob)
                                s_acc_inout(make_tuple(idx0, idx1)) =
                                    -numeric<SMPLComputeDataType>::infinity();
                        });
                        __builtin_amdgcn_sched_barrier(0);
                    });
                }
            }
        };

        auto run_softmax_tile = [&](SaccBlockTileType s_acc_in) {
            Policy::EnterScoreWavePriority();
            auto s_new                         = cast_tile<SMPLComputeDataType>(s_acc_in);
            float delta_m0                     = 0.0f;
            float delta_m1                     = 0.0f;
            bool need_rescale_m0               = true;
            bool need_rescale_m1               = true;
            [[maybe_unused]] float pv_scale_m0 = 1.0f;
            [[maybe_unused]] float pv_scale_m1 = 1.0f;

            Policy::template RunSplitSoftmaxPart01<Problem>(
                s_new, m, scale_s, delta_m0, delta_m1, need_rescale_m0, need_rescale_m1);
            const float scale_m0 = SplitSoftmax::Exp2(delta_m0);
            const float scale_m1 = SplitSoftmax::Exp2(delta_m1);
            static_for<0, Policy::OutputFragments::kNumFragments, 1>{}([&](auto ordinal) {
                Policy::template RescaleOutputFragmentWithSkip<decltype(ordinal)::value>(
                    o_acc, scale_m0, scale_m1, need_rescale_m0, need_rescale_m1);
            });
            Policy::template RunSplitSoftmaxPart2AndGetScale<Problem, true>(
                s_new, m, l, scale_s, delta_m0, delta_m1, pv_scale_m0, pv_scale_m1);

            auto p_out = MakePForGemm1<decltype(gemm_1)>(s_new);
            // Materialize m and l alongside p_out before the scheduling fence so the HI wave's
            // row-sum reduction cannot sink across the 128-WMMA PV+QK block and keep 64 FP32
            // exp2 temporaries live across mainloop.
            Policy::MaterializeFragment(m.get_thread_buffer());
            Policy::MaterializeFragment(l.get_thread_buffer());
            Policy::MaterializeFragment(p_out.get_thread_buffer());
            __builtin_amdgcn_sched_barrier(0);
            return p_out;
        };

        using PTileType =
            decltype(MakePForGemm1<decltype(gemm_1)>(std::declval<SaccBlockTileType&>()));

        auto run_pv_stage_body = [&](auto stage,
                                     const auto& a_block_tensor,
                                     const auto& b_block_tensor,
                                     auto& next_b_block_tensor,
                                     const auto& b_lds_window,
                                     const typename Policy::PreparedLdsReadContext& prepared_pv) {
            EmitPvScheduledStageWithKeepAlive<decltype(stage)::value>(gemm_1,
                                                                      o_acc,
                                                                      a_block_tensor,
                                                                      b_block_tensor,
                                                                      next_b_block_tensor,
                                                                      b_lds_window,
                                                                      prepared_pv,
                                                                      [](auto) {});
        };

        auto run_pv_tile = [&](const PTileType& p_in,
                               VTileType v_tile_in,
                               VDataType* v_prev_ptr,
                               KDataType* k_curr_ptr) {
            Policy::template EnterM256PvWavePriority<Problem>();
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_prev_ptr);
            const auto prepared_pv = Policy::template PreparePvSlotLdsReads<Problem>(
                v_lds_read_window, k_lds_read_view, k_curr_ptr);
            __builtin_amdgcn_sched_barrier(0);

            auto v_cur = v_tile_in;
            static_for<0, k1_loops - 1, 1>{}([&](auto i_k1) {
                move_tile_window(v_lds_read_window, {kK1, 0});
                VTileType v_next;
                auto p_stage = get_slice_tile(
                    p_in, sequence<0, i_k1 * kK1>{}, sequence<kM0, (i_k1 + 1) * kK1>{});
                run_pv_stage_body(i_k1, p_stage, v_cur, v_next, v_lds_read_window, prepared_pv);
                v_cur = v_next;
            });
            move_tile_window(v_lds_read_window, {-kK1 * (k1_loops - 1), 0});

            auto p_last = get_slice_tile(
                p_in, sequence<0, (k1_loops - 1) * kK1>{}, sequence<kM0, k1_loops * kK1>{});
            auto k_lds_su0_window =
                make_tile_window(k_lds_read_view,
                                 make_tuple(number<Geometry::kQkSuColumns>{}, number<kQKHeaddim>{}),
                                 {0, 0},
                                 Policy::template MakeKSuRegTileDistribution<Problem>());
            k_lds_su0_window.set_bottom_tensor_view_data_ptr(k_curr_ptr);
            KSuTileType next_k_su0_out;
            run_pv_stage_body(number<Geometry::kPvStages - 1>{},
                              p_last,
                              v_cur,
                              next_k_su0_out,
                              k_lds_su0_window,
                              prepared_pv);
            return ck_tile::make_tuple(next_k_su0_out, prepared_pv);
        };

        auto run_pv_qk_step = [&](const PTileType& p_in,
                                  VTileType v_tile_in,
                                  VDataType* v_prev_ptr,
                                  KDataType* k_curr_ptr,
                                  VDataType* v_curr_ptr) {
            auto [k_su0_cur, pv_ctx] = run_pv_tile(p_in, v_tile_in, v_prev_ptr, k_curr_ptr);
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_curr_ptr);
            const auto ctx_qk = Policy::template PrepareChainedQkSlotLdsReads<Problem>(
                pv_ctx, k_lds_read_view, k_curr_ptr, v_lds_read_window);
            return run_qk_with_context(k_su0_cur, k_curr_ptr, v_curr_ptr, ctx_qk);
        };

        // Stage 3 of run_pv_tile prefetches the next K su0 slice (32 x 136 elements = 8,704 B);
        // on the final PV tile no TDM writes remain in flight after the preceding barrier, so
        // pointing k_curr_ptr at v_last_ptr (36,864 B V slot) safely satisfies the discarded read
        // inside valid LDS without a runtime branch in PreparePvSlotLdsReads.
        auto run_pv_final_tile = [&](const PTileType& p_in,
                                     VTileType v_tile_in,
                                     VDataType* v_last_ptr) {
            ignore =
                run_pv_tile(p_in, v_tile_in, v_last_ptr, reinterpret_cast<KDataType*>(v_last_ptr));
            s_wait_dscnt<0>();
        };

        if(num_total_loop == 1)
        {
            auto [s_acc0, v_tile0] = run_qk_tile(k_su0_init, k_slots[0], v_slots[0]);
            mask_score_tile(s_acc0, k_start, true);
            PTileType p0 = run_softmax_tile(s_acc0);
            s_wait_dscnt<0>();
            run_pv_final_tile(p0, v_tile0, v_slots[0]);
        }
        else if constexpr(Policy::template UseM256UnifiedUnroll3<Problem>())
        {
            static_assert(Policy::template UseCombinedPvQkKBase<Problem>(),
                          "UseM256UnifiedUnroll3 requires UseCombinedPvQkKBase");
            static_assert(!kRowRangeMask || (kM0 / kN0 == 2 && kM0 % kN0 == 0),
                          "Masked UseM256UnifiedUnroll3 requires kM0 == 2 * kN0 so "
                          "u + 5 < num_total_loop leaves >= 3 trailing tiles");
            // Issue V(1) -> V_slot[1] once all waves have finished reading Q from V1+V2.
            if(is_hi_wave)
                issue_v_prefetch(v_slots[1], kN0);

            auto k_su0_cur = k_su0_init;
            Policy::EnterQkWavePriority();

            auto run_steady_step = [&](auto slot_curr_c) {
                constexpr index_t kSlotCurr  = decltype(slot_curr_c)::value;
                constexpr index_t kSlotNext  = (kSlotCurr + 1) % 3;
                constexpr index_t kSlotNext2 = (kSlotCurr + 2) % 3;
                constexpr bool kClusterSync  = (kHeadCluster > 1) && (kSlotCurr == 0);
                KDataType* const k_curr_ptr  = (kSlotCurr == 0) ? k_ptr_at(0u) : k_slots[kSlotCurr];
                VDataType* const v_curr_ptr  = v_slots[kSlotCurr];
                KDataType* const k_next_ptr  = (kSlotNext == 0) ? k_ptr_at(0u) : k_slots[kSlotNext];
                KDataType* const k_next2_ptr = k_slots[kSlotNext2];
                VDataType* const v_next2_ptr = v_slots[kSlotNext2];

                v_lds_read_window.set_bottom_tensor_view_data_ptr(v_curr_ptr);
                const auto qk_ctx = Policy::template PrepareQkSlotLdsReads<Problem>(
                    k_lds_read_view, k_curr_ptr, v_lds_read_window);
                auto [s_acc, v_tile0] =
                    run_qk_with_context(k_su0_cur, k_curr_ptr, v_curr_ptr, qk_ctx);

                Policy::EnterScoreWavePriority();
                Policy::template PhaseBarrier<true, 0, Geometry::kVStageLoadCount, kClusterSync>(
                    warp_id);

                if(is_hi_wave)
                    issue_v_prefetch(v_next2_ptr, kN0);
                else
                    issue_k_prefetch(k_next2_ptr, kN0);
                PTileType p_tile = run_softmax_tile(s_acc);

                Policy::template PhaseBarrier<false, 0, Geometry::kVStageLoadCount, kClusterSync>(
                    warp_id);

                auto [next_k_su0, next_pv_ctx] =
                    run_pv_tile(p_tile, v_tile0, v_curr_ptr, k_next_ptr);
                ignore    = next_pv_ctx;
                k_su0_cur = next_k_su0;
            };

            const bool left_unmasked =
                !kRowRangeMask ||
                mask.IsLeftUnmaskedForValidRows(q_origin.at(I0), k_start, number<kM0>{});
            // For SWA left-edge Q-tiles (kM0 == 2 * kN0), at most the first 3 K-tiles (u = 0,1,2)
            // can overlap the left window boundary; peeling those 3 masked tiles returns to slot 0
            // so the remaining interior window runs in the unmasked 3-tile steady loop.
            const bool peel_left_3 =
                kRowRangeMask && !left_unmasked && (num_total_loop > 8) &&
                mask.IsLeftUnmaskedForValidRows(q_origin.at(I0), k_start + 3 * kN0, number<kM0>{});
            index_t u           = 0;
            bool run_steady_now = left_unmasked;
            while(true)
            {
                if(run_steady_now)
                {
#pragma unroll 1
                    for(; u + 5 < num_total_loop; u += 3)
                    {
                        run_steady_step(number<0>{});
                        run_steady_step(number<1>{});
                        run_steady_step(number<2>{});
                    }
                }

                // u is always a multiple of 3 here: 0 on SWA left-edge peel / short masked loop,
                // or the exit index of the 3-tile steady loop.
                const index_t u_end =
                    (!run_steady_now && peel_left_3) ? index_t{3} : num_total_loop;
                v_lds_read_window.set_bottom_tensor_view_data_ptr(v_slots[0]);
                auto cur_k_ctx = Policy::template PrepareQkSlotLdsReads<Problem>(
                    k_lds_read_view, k_slots[0], v_lds_read_window);
                uint32_t k_curr_off  = k_slot_offs[0];
                uint32_t k_next_off  = k_slot_offs[1];
                uint32_t k_next2_off = k_slot_offs[2];
                uint32_t v_curr_off  = v_slot_offs[0];
                uint32_t v_next_off  = v_slot_offs[1];
                uint32_t v_next2_off = v_slot_offs[2];
#pragma unroll 1
                for(; u < u_end; ++u)
                {
                    const bool has_next      = (u + 1 < num_total_loop);
                    const bool has_prefetch2 = (u + 2 < num_total_loop);
                    KDataType* const k_c_ptr = k_ptr_at(k_curr_off);
                    VDataType* const v_c_ptr = v_ptr_at(v_curr_off);
                    KDataType* const k_n_ptr = k_ptr_at(k_next_off);

                    v_lds_read_window.set_bottom_tensor_view_data_ptr(v_c_ptr);
                    const auto qk_ctx = Policy::template PrepareChainedQkSlotLdsReads<Problem>(
                        cur_k_ctx, k_lds_read_view, k_c_ptr, v_lds_read_window);
                    auto [s_acc, v_tile0] =
                        run_qk_with_context(k_su0_cur, k_c_ptr, v_c_ptr, qk_ctx);
                    mask_score_tile(s_acc, k_start + u * kN0, !has_next);

                    Policy::EnterScoreWavePriority();
                    [[maybe_unused]] const bool tail_cluster_sync =
                        (kHeadCluster > 1) && has_prefetch2 && ((u & 3) == 0);
                    if(has_next)
                    {
                        if constexpr(kHeadCluster > 1)
                        {
                            if(tail_cluster_sync)
                                Policy::template PhaseBarrier<true,
                                                              0,
                                                              Geometry::kVStageLoadCount,
                                                              true>(warp_id);
                            else
                                Policy::template PhaseBarrier<true, 0, Geometry::kVStageLoadCount>(
                                    warp_id);
                        }
                        else
                        {
                            Policy::template PhaseBarrier<true, 0, Geometry::kVStageLoadCount>(
                                warp_id);
                        }
                    }

                    if(has_prefetch2)
                    {
                        if(is_hi_wave)
                            issue_v_prefetch(v_ptr_at(v_next2_off), kN0);
                        else
                            issue_k_prefetch(k_ptr_at(k_next2_off), kN0);
                    }
                    PTileType p_tile = run_softmax_tile(s_acc);

                    if(has_next)
                    {
                        // Keep separate PhaseBarrier blocks per has_prefetch2 arm: merging the CFG
                        // join before PhaseBarrier spills 2 Lo256 VGPRs on batch BF16 nmask_lse
                        // under ROCm 10.1 (clang 24 d6f6cb69).
                        if(has_prefetch2)
                        {
                            if constexpr(kHeadCluster > 1)
                            {
                                if(tail_cluster_sync)
                                    Policy::template PhaseBarrier<false,
                                                                  0,
                                                                  Geometry::kVStageLoadCount,
                                                                  true>(warp_id);
                                else
                                    Policy::
                                        template PhaseBarrier<false, 0, Geometry::kVStageLoadCount>(
                                            warp_id);
                            }
                            else
                            {
                                Policy::template PhaseBarrier<false, 0, Geometry::kVStageLoadCount>(
                                    warp_id);
                            }
                        }
                        else
                            Policy::template PhaseBarrier<false, 0, Geometry::kVStageLoadCount>(
                                warp_id);
                    }

                    auto [next_k_su0, next_pv_ctx] = run_pv_tile(p_tile, v_tile0, v_c_ptr, k_n_ptr);
                    k_su0_cur                      = next_k_su0;
                    cur_k_ctx                      = next_pv_ctx;

                    uint32_t kt = k_curr_off;
                    k_curr_off  = k_next_off;
                    k_next_off  = k_next2_off;
                    k_next2_off = kt;
                    uint32_t vt = v_curr_off;
                    v_curr_off  = v_next_off;
                    v_next_off  = v_next2_off;
                    v_next2_off = vt;
                }
                if constexpr(kRowRangeMask)
                {
                    if(!run_steady_now && peel_left_3)
                    {
                        run_steady_now = true;
                        continue;
                    }
                }
                break;
            }
            s_wait_dscnt<0>();
        }
        else
        {
            if(is_hi_wave)
            {
                issue_v_prefetch(v_slots[1], kN0);
                auto [s_acc_hi, v_tile_hi] = run_qk_tile(k_su0_init, k_slots[0], v_slots[0]);
                if constexpr(kRowRangeMask)
                    mask_score_tile(s_acc_hi, k_start, false);
                Policy::EnterScoreWavePriority();
                s_wait_tensorcnt<0>();
                block_sync_lds<Geometry::kVStageLoadCount>();

                uint32_t k_prev = k_slot_offs[0];
                uint32_t k_curr = k_slot_offs[1];
                uint32_t k_next = k_slot_offs[2];
                uint32_t v_prev = v_slot_offs[0];
                uint32_t v_curr = v_slot_offs[1];
                uint32_t v_next = v_slot_offs[2];
                index_t u       = 1;
                do
                {
                    const index_t k_step = (u + 1 < num_total_loop) ? kN0 : 0;
                    issue_v_prefetch(v_ptr_at(v_next), k_step);
                    PTileType p_hi                 = run_softmax_tile(s_acc_hi);
                    auto [s_acc_next, v_tile_next] = run_pv_qk_step(
                        p_hi, v_tile_hi, v_ptr_at(v_prev), k_ptr_at(k_curr), v_ptr_at(v_curr));
                    if constexpr(kRowRangeMask)
                        mask_score_tile(s_acc_next, k_start + u * kN0, false);
                    s_acc_hi  = s_acc_next;
                    v_tile_hi = v_tile_next;
                    Policy::EnterScoreWavePriority();
                    s_wait_tensorcnt<0>();
                    Policy::template SplitLoopBarrier<Geometry::kVStageLoadCount,
                                                      (kHeadCluster > 1)>((u & 3) == 0);

                    uint32_t kt = k_prev;
                    k_prev      = k_curr;
                    k_curr      = k_next;
                    k_next      = kt;
                    uint32_t vt = v_prev;
                    v_prev      = v_curr;
                    v_curr      = v_next;
                    v_next      = vt;
                    ++u;
                } while(u < num_total_loop);

                if constexpr(!kRowRangeMask)
                    mask_score_tile(s_acc_hi, k_start + (num_total_loop - 1) * kN0, true);
                PTileType p_last = run_softmax_tile(s_acc_hi);
                run_pv_final_tile(p_last, v_tile_hi, v_ptr_at(v_prev));
            }
            else
            {
                auto [s_acc0, v_tile_lo] = run_qk_tile(k_su0_init, k_slots[0], v_slots[0]);
                if constexpr(kRowRangeMask)
                    mask_score_tile(s_acc0, k_start, false);
                PTileType p_lo = run_softmax_tile(s_acc0);
                Policy::template EnterM256PreBarrierWavePriority<Problem>();
                block_sync_lds<Geometry::kVStageLoadCount>();

                uint32_t k_prev = k_slot_offs[0];
                uint32_t k_curr = k_slot_offs[1];
                uint32_t k_next = k_slot_offs[2];
                uint32_t v_prev = v_slot_offs[0];
                uint32_t v_curr = v_slot_offs[1];
                uint32_t v_next = v_slot_offs[2];
                index_t u       = 1;
                do
                {
                    const index_t k_step         = (u + 1 < num_total_loop) ? kN0 : 0;
                    auto [s_acc_lo, v_tile_next] = run_pv_qk_step(
                        p_lo, v_tile_lo, v_ptr_at(v_prev), k_ptr_at(k_curr), v_ptr_at(v_curr));
                    mask_score_tile(s_acc_lo, k_start + u * kN0, u == num_total_loop - 1);
                    Policy::EnterScoreWavePriority();
                    issue_k_prefetch(k_ptr_at(k_next), k_step);
                    p_lo      = run_softmax_tile(s_acc_lo);
                    v_tile_lo = v_tile_next;
                    Policy::template EnterM256PreBarrierWavePriority<Problem>();
                    s_wait_tensorcnt<0>();
                    Policy::template SplitLoopBarrier<Geometry::kVStageLoadCount,
                                                      (kHeadCluster > 1)>((u & 3) == 0);

                    uint32_t kt = k_prev;
                    k_prev      = k_curr;
                    k_curr      = k_next;
                    k_next      = kt;
                    uint32_t vt = v_prev;
                    v_prev      = v_curr;
                    v_curr      = v_next;
                    v_next      = vt;
                    ++u;
                } while(u < num_total_loop);

                run_pv_final_tile(p_lo, v_tile_lo, v_ptr_at(v_prev));
            }
        }

        Policy::ExitMainloopWavePriority();
        Policy::FinalizeRowSum(l);

        auto output = Policy::OutputFragments::template Reconstruct<OaccBlockTileType>(o_acc);
        FinalizeRealTokens(output, m, l, lse_acc_dram_window_tmp, scale_s);

        s_wait_tensorcnt<0>();
        if constexpr(kHeadCluster > 1)
        {
            __builtin_amdgcn_sched_barrier(0);
            cluster_barrier();
        }
        return output;
    }

    // Self-contained gfx125 occ=1 M128xN256 hybrid C++ / inline-ASM execution path:
    // populates the 2 KiB LDS bridge with 2D BF16 TDM descriptors (workgroup_mask = 0xF on K/V
    // for hc4 multicast, 0 on Q/O), runs the 4-bank 1,024-VGPR exact-softmax inline-ASM mainloop,
    // stores O directly from LDS via tensor_store_from_lds, writes optional FP32 LSE, synchronizes
    // the cluster at entry and exit, and reserves 1,024 VGPRs via the unreachable cold block.
    CK_TILE_DEVICE static void
    RunAsmM128N256(const QDataType* q_ptr,
                   const KDataType* k_ptr,
                   const VDataType* v_ptr,
                   ODataType* o_ptr,
                   LSEDataType* lse_ptr,
                   index_t seqlen_q,
                   index_t seqlen_k,
                   index_t i_m0,
                   index_t stride_q,
                   index_t stride_k,
                   index_t stride_v,
                   index_t stride_o,
                   float scale_s,
                   index_t window_size_left,
                   index_t window_size_right,
                   GenericAttentionMaskEnum mask_type,
                   bool use_double_q                 = false,
                   index_t i_m0_second               = 0,
                   std::uint32_t active_cluster_size = static_cast<std::uint32_t>(kHeadCluster))
    {
        namespace asm_ns       = detail::qr_tdm_m128n256_asm;
        constexpr bool kIsFp16 = std::is_same_v<QDataType, half_t>;
        static_assert(kUseAsmM128N256Mainloop,
                      "RunAsmM128N256 requires BF16/FP16 D128 M128xN256 4-wave policy");
        static_assert(
            !kIsPagedKV && !kEnableVirtualSink && (std::is_same_v<QDataType, bf16_t> || kIsFp16) &&
                std::is_same_v<ODataType, QDataType>,
            "RunAsmM128N256 supports contiguous BF16/FP16 attention without virtual sink");
        static_assert(Policy::kLdsOffsetK0 == asm_ns::kLdsK0 &&
                          Policy::kLdsOffsetV0 == asm_ns::kLdsV0 &&
                          Policy::kKFootprintBytes == 2u * asm_ns::kKHalfBytes &&
                          Policy::kVFootprintBytes == 2u * asm_ns::kVHalfBytes &&
                          Policy::kLdsOffsetV1 + Policy::kVFootprintBytes == asm_ns::kLdsBridge &&
                          Policy::kLdsBridgeBytes == asm_ns::kLdsBridgeBytes &&
                          asm_ns::kLdsBridge + Policy::kLdsBridgeBytes == asm_ns::kLdsQ &&
                          Policy::kLdsQBytes == asm_ns::kLdsQBytes &&
                          Policy::GetLdsArenaSize() == asm_ns::kLdsTotalBytes,
                      "Policy per-region LDS layout must match M128xN256 ASM layout");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        alignas(256) __shared__ std::uint8_t smem[asm_ns::kLdsTotalBytes];
        // Pin tid in a Lo256 VGPR so LLVM does not hoist tid-derived values across ASM into
        // Banks 1..3 (v256..v1023), matching the RunAsmM128N128 caller contract.
        std::uint32_t tid = static_cast<std::uint32_t>(get_thread_id());
        asm volatile("" : "+v"(tid));
        const std::int32_t sq = static_cast<std::int32_t>(seqlen_q);
        const std::int32_t sk = static_cast<std::int32_t>(seqlen_k);

        std::int32_t left_mask_off  = -0x3FFFFFFF;
        std::int32_t right_mask_off = 0x3FFFFFFF;
        if constexpr(FmhaMask::IsMasking)
        {
            const std::int64_t diag_off =
                (mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT)
                    ? std::int64_t{0}
                    : (static_cast<std::int64_t>(sk) - static_cast<std::int64_t>(sq));
            if(window_size_left >= 0)
            {
                const std::int64_t lo = diag_off - static_cast<std::int64_t>(window_size_left);
                left_mask_off         = static_cast<std::int32_t>(
                    max(std::int64_t{-0x3FFFFFFF}, min(std::int64_t{0x3FFFFFFF}, lo)));
            }
            if(window_size_right >= 0)
            {
                const std::int64_t hi = diag_off + static_cast<std::int64_t>(window_size_right);
                right_mask_off        = static_cast<std::int32_t>(
                    max(std::int64_t{-0x3FFFFFFF}, min(std::int64_t{0x3FFFFFFF}, hi)));
            }
        }
        else
        {
            (void)window_size_left;
            (void)window_size_right;
            (void)mask_type;
        }

        const std::uint64_t q_row_stride = static_cast<std::uint64_t>(stride_q);
        const std::uint64_t k_row_stride = static_cast<std::uint64_t>(stride_k);
        const std::uint64_t v_row_stride = static_cast<std::uint64_t>(stride_v);
        const std::uint64_t o_row_stride = static_cast<std::uint64_t>(stride_o);
        const std::uint32_t smem_base =
            static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(smem));
        const std::uint32_t bridge_addr = smem_base + asm_ns::kLdsBridge;
        const std::uint16_t kWgMask =
            (kHeadCluster > 1) ? static_cast<std::uint16_t>((1u << active_cluster_size) - 1u)
                               : std::uint16_t{0u};
        constexpr std::uint32_t kCsyncMask =
            (kHeadCluster > 1) ? (FmhaMask::IsMasking ? 0x1u : 0x0u) : 0xFFFFFFFFu;
#if CK_TILE_FMHA_FWD_FAST_EXP2
        const float scale_s_log2 = scale_s;
        const float scale_s_nat  = scale_s * kInvLog2e;
#else
        const float scale_s_log2 = scale_s * kLog2e;
        const float scale_s_nat  = scale_s;
#endif

        // Check whether a Q-tile has a non-empty KV range; if valid_q > 0 and KV is empty,
        // zero-fill O (and -inf LSE) immediately without keeping any vector O-address live.
        auto classify_tile =
            [&](std::int32_t q_orig, std::int32_t& valid_q_out, bool& needs_zero_out) -> bool {
            const std::int32_t q_end   = min(q_orig + 128, sq);
            const std::int32_t valid_q = max(std::int32_t{0}, q_end - q_orig);
            valid_q_out                = valid_q;
            if(valid_q <= 0)
            {
                needs_zero_out = false;
                return false;
            }
            const std::int64_t min_k64 =
                static_cast<std::int64_t>(q_orig) + static_cast<std::int64_t>(left_mask_off);
            const std::int64_t max_k64 =
                static_cast<std::int64_t>(q_end - 1) + static_cast<std::int64_t>(right_mask_off);
            const std::int32_t min_k = static_cast<std::int32_t>(max(std::int64_t{0}, min_k64));
            const std::int32_t max_k =
                static_cast<std::int32_t>(min(static_cast<std::int64_t>(sk) - 1, max_k64));
            if(sk <= 0 || min_k > max_k)
            {
                needs_zero_out = true;
                return false;
            }
            needs_zero_out = false;
            return true;
        };

        std::int32_t valid_q0 = 0;
        std::int32_t valid_q1 = 0;
        bool zero0            = false;
        bool zero1            = false;
        const bool act0       = classify_tile(static_cast<std::int32_t>(i_m0), valid_q0, zero0);
        const bool act1 =
            use_double_q && classify_tile(static_cast<std::int32_t>(i_m0_second), valid_q1, zero1);
        if(__builtin_expect(zero0 || zero1, 0))
        {
            const ODataType zero_val = type_convert<ODataType>(0.0f);
#pragma nounroll
            for(std::int32_t pass = 0; pass < 2; ++pass)
            {
                if(pass == 0 ? !zero0 : !zero1)
                    continue;
                const std::int32_t q_orig =
                    static_cast<std::int32_t>(pass == 0 ? i_m0 : i_m0_second);
                const std::int32_t valid_q = pass == 0 ? valid_q0 : valid_q1;
                ODataType* o_zero_ptr =
                    o_ptr + static_cast<long_index_t>(q_orig) * static_cast<long_index_t>(stride_o);
#pragma nounroll
                for(std::int32_t r = 0; r < valid_q; ++r)
                {
                    o_zero_ptr[static_cast<long_index_t>(r) * static_cast<long_index_t>(stride_o) +
                               static_cast<long_index_t>(tid)] = zero_val;
                }
                if constexpr(kStoreLSE)
                {
                    if(static_cast<std::int32_t>(tid) < valid_q)
                    {
                        lse_ptr[static_cast<long_index_t>(q_orig) +
                                static_cast<long_index_t>(tid)] = -numeric<float>::infinity();
                    }
                }
            }
        }

        if(!act0 && !act1)
        {
            if constexpr(!kStoreLSE)
            {
                (void)lse_ptr;
            }
            if constexpr(kHeadCluster > 1)
            {
                cluster_barrier();
            }
            return;
        }

        const bool has_two_passes       = act0 && act1;
        const std::int32_t first_q_orig = static_cast<std::int32_t>(act0 ? i_m0 : i_m0_second);
        const std::int32_t epilogue_q_orig =
            has_two_passes ? static_cast<std::int32_t>(i_m0_second) : first_q_orig;
        const std::int32_t epilogue_valid_q = min(epilogue_q_orig + 128, sq) - epilogue_q_orig;

        // Parallel Wave 0 (early -3 arrive + Q0 TDM + Pass 0 bridge), Wave 1 (Pass 1 bridge +
        // Q1/O0/meta), and Wave 2 (O_final TDM into kBridgeP1OTdm) setup overlaps with entry -3.
        const std::uint32_t wave_id = tid >> 5;
        if((tid & 31u) == 0u &&
           (wave_id == 0u || (wave_id == 1u && has_two_passes) || wave_id == 2u))
        {
            if(wave_id == 2u)
            {
                ODataType* o_tile_ptr = o_ptr + static_cast<long_index_t>(epilogue_q_orig) *
                                                    static_cast<long_index_t>(stride_o);
                auto* p1_o_tdm = reinterpret_cast<std::uint32_t*>(smem + asm_ns::kLdsBridge +
                                                                  asm_ns::kBridgeP1OTdm);
                detail::write_qr_tdm_2d_b16(p1_o_tdm,
                                            smem_base + asm_ns::kLdsQ,
                                            reinterpret_cast<std::uintptr_t>(o_tile_ptr),
                                            128u,
                                            static_cast<std::uint32_t>(epilogue_valid_q),
                                            static_cast<std::uint16_t>(asm_ns::kKStrideElems),
                                            128u,
                                            o_row_stride,
                                            0u,
                                            false);
            }
            else
            {
                // Fire early entry -3 signal + Pass 0 Q0 TDM (-> disjoint LDS_Q, non-multicast)
                // immediately so HBM latency & cluster sync overlap bridge setup and ASM Prologue!
                const std::int32_t first_valid_q = min(first_q_orig + 128, sq) - first_q_orig;
                if(wave_id == 0u)
                {
                    if constexpr(kHeadCluster > 1)
                    {
                        asm volatile("s_barrier_signal -3" ::: "memory");
                    }
                    const QDataType* q0_ptr = q_ptr + static_cast<long_index_t>(first_q_orig) *
                                                          static_cast<long_index_t>(stride_q);
                    // Single-use Q load: TH_LOAD_NT avoids evicting reused K/V lines from L2.
                    detail::fire_qr_tdm_2d_b16_load<amd_buffer_coherence_enum::NT>(
                        smem_base + asm_ns::kLdsQ,
                        reinterpret_cast<std::uintptr_t>(q0_ptr),
                        128u,
                        static_cast<std::uint32_t>(first_valid_q),
                        128u,
                        128u,
                        q_row_stride,
                        0u,
                        true,
                        asm_ns::kKPadInterval,
                        asm_ns::kKPadAmount);
                    if(!has_two_passes)
                    {
                        auto* meta = reinterpret_cast<std::uint32_t*>(smem + asm_ns::kLdsBridge +
                                                                      asm_ns::kBridgeDqMeta);
                        meta[4]    = 0u;
                    }
                }

                {
                    const std::int32_t q_orig =
                        (wave_id == 0u) ? first_q_orig : static_cast<std::int32_t>(i_m0_second);
                    const std::int32_t q_end   = min(q_orig + 128, sq);
                    const std::int64_t min_k64 = static_cast<std::int64_t>(q_orig) +
                                                 static_cast<std::int64_t>(left_mask_off);
                    const std::int64_t max_k64 = static_cast<std::int64_t>(q_end - 1) +
                                                 static_cast<std::int64_t>(right_mask_off);
                    const std::int32_t min_k =
                        static_cast<std::int32_t>(max(std::int64_t{0}, min_k64));
                    const std::int32_t max_k =
                        static_cast<std::int32_t>(min(static_cast<std::int64_t>(sk) - 1, max_k64));

                    const std::int32_t first_tile = min_k >> 8;
                    const std::int32_t last_tile  = max_k >> 8;
                    const std::int32_t k_start    = first_tile << 8;
                    const std::int32_t num_tiles  = last_tile - first_tile + 1;

                    // Tile t ([k_t, k_t+255]) is fully unmasked for all rows in [q_orig, q_end-1]
                    // iff k_t >= (q_end - 1) + left_mask_off AND k_t + 255 <= min(q_orig +
                    // right_mask_off, sk - 1).
                    const std::int64_t req_left_k = static_cast<std::int64_t>(q_end - 1) +
                                                    static_cast<std::int64_t>(left_mask_off);
                    const std::int64_t req_right_k =
                        min(static_cast<std::int64_t>(q_orig) +
                                static_cast<std::int64_t>(right_mask_off),
                            static_cast<std::int64_t>(sk) - 1);
                    std::int32_t steady_first = first_tile;
                    if(req_left_k > static_cast<std::int64_t>(k_start))
                    {
                        steady_first = static_cast<std::int32_t>((req_left_k + 255) >> 8);
                    }
                    std::int32_t steady_last_excl = first_tile;
                    if(req_right_k >= 255)
                    {
                        steady_last_excl = static_cast<std::int32_t>((req_right_k - 255) >> 8) + 1;
                    }
                    steady_first     = max(first_tile, min(last_tile + 1, steady_first));
                    steady_last_excl = max(steady_first, min(last_tile + 1, steady_last_excl));

                    const std::int32_t num_left_masked = steady_first - first_tile;
                    const std::int32_t num_steady      = steady_last_excl - steady_first;

                    const std::uint32_t br_off =
                        asm_ns::kLdsBridge + (wave_id == 0u ? 0u : asm_ns::kBridgePass1Off);
                    auto* br = reinterpret_cast<std::uint32_t*>(smem + br_off);
                    // On aligned Dense double-Q Pass 1, traverse K/V tiles in reverse order
                    // (sk-128 down to 0) so Pass 1 immediately hits the L2-resident tail of Pass 0.
                    const bool reverse_kv = !FmhaMask::IsMasking && (wave_id == 1u) &&
                                            (k_start == 0) && (sk >= 512) && ((sk & 255) == 0);
                    const std::int32_t kv_init_row = reverse_kv ? (sk - 128) : k_start;
                    const KDataType* k_tp_ptr = k_ptr + static_cast<long_index_t>(kv_init_row) *
                                                            static_cast<long_index_t>(stride_k);
                    const VDataType* v_tp_ptr = v_ptr + static_cast<long_index_t>(kv_init_row) *
                                                            static_cast<long_index_t>(stride_v);
                    // K base TDM descriptor (stride kKStrideElems = 136 b16)
                    detail::write_qr_tdm_2d_b16(br + 0,
                                                smem_base + asm_ns::kLdsK0,
                                                reinterpret_cast<std::uintptr_t>(k_tp_ptr),
                                                128u,
                                                static_cast<std::uint32_t>(sk - k_start),
                                                128u,
                                                128u,
                                                k_row_stride,
                                                kWgMask,
                                                true,
                                                asm_ns::kKPadInterval,
                                                asm_ns::kKPadAmount);
                    // V base TDM descriptor (stride 144 b16)
                    detail::write_qr_tdm_2d_b16(br + 16,
                                                smem_base + asm_ns::kLdsV0,
                                                reinterpret_cast<std::uintptr_t>(v_tp_ptr),
                                                128u,
                                                static_cast<std::uint32_t>(sk - k_start),
                                                128u,
                                                128u,
                                                v_row_stride,
                                                kWgMask,
                                                true,
                                                asm_ns::kVPadInterval,
                                                asm_ns::kVPadAmount);
                    const std::uint64_t k_step_mag = 128ull * k_row_stride * sizeof(KDataType);
                    const std::uint64_t v_step_mag = 128ull * v_row_stride * sizeof(VDataType);
                    const std::uint64_t k_step_bytes =
                        reverse_kv ? (0ull - k_step_mag) : k_step_mag;
                    const std::uint64_t v_step_bytes =
                        reverse_kv ? (0ull - v_step_mag) : v_step_mag;
                    br[32] = static_cast<std::uint32_t>(k_step_bytes);
                    br[33] = static_cast<std::uint32_t>(k_step_bytes >> 32);
                    br[34] = static_cast<std::uint32_t>(v_step_bytes);
                    br[35] = static_cast<std::uint32_t>(v_step_bytes >> 32);
                    br[36] = static_cast<std::uint32_t>(k_start);
                    br[37] = static_cast<std::uint32_t>(num_tiles);
                    br[38] = static_cast<std::uint32_t>(num_left_masked);
                    br[39] = static_cast<std::uint32_t>(num_steady);
                    br[40] = static_cast<std::uint32_t>(sk);
                    br[41] = static_cast<std::uint32_t>(q_orig);
                    br[42] = static_cast<std::uint32_t>(left_mask_off);
                    br[43] = static_cast<std::uint32_t>(right_mask_off);
                    br[44] = bit_cast<std::uint32_t>(scale_s_log2);
                    br[45] = smem_base;
                    br[46] = kCsyncMask;
                    br[47] = static_cast<std::uint32_t>(sq);
                }

                if(wave_id == 1u)
                {
                    // Pass 1 Q1 TDM descriptor (-> disjoint LDS_Q, fired at start of Pass 0
                    // epilogue).
                    const std::int32_t second_q_orig = static_cast<std::int32_t>(i_m0_second);
                    const std::int32_t second_valid_q =
                        min(second_q_orig + 128, sq) - second_q_orig;
                    const QDataType* q1_ptr = q_ptr + static_cast<long_index_t>(second_q_orig) *
                                                          static_cast<long_index_t>(stride_q);
                    auto* br_p1 = reinterpret_cast<std::uint32_t*>(smem + asm_ns::kLdsBridge +
                                                                   asm_ns::kBridgePass1Off);
                    detail::write_qr_tdm_2d_b16(br_p1 + 48,
                                                smem_base + asm_ns::kLdsQ,
                                                reinterpret_cast<std::uintptr_t>(q1_ptr),
                                                128u,
                                                static_cast<std::uint32_t>(second_valid_q),
                                                128u,
                                                128u,
                                                q_row_stride,
                                                0u,
                                                true,
                                                asm_ns::kKPadInterval,
                                                asm_ns::kKPadAmount);

                    auto* p0_o_tdm    = reinterpret_cast<std::uint32_t*>(smem + asm_ns::kLdsBridge +
                                                                      asm_ns::kBridgeP0OTdm);
                    ODataType* o0_ptr = o_ptr + static_cast<long_index_t>(first_q_orig) *
                                                    static_cast<long_index_t>(stride_o);
                    // Pass 0 stages O0 into LDS_V[2] (kVHalfBytes >= kKHalfBytes, 272-byte padded
                    // row stride for zero LDS bank conflicts) so Pass 1 Q1 TDM overlaps in disjoint
                    // LDS_Q!
                    detail::write_qr_tdm_2d_b16(p0_o_tdm,
                                                smem_base + asm_ns::kLdsV2,
                                                reinterpret_cast<std::uintptr_t>(o0_ptr),
                                                128u,
                                                static_cast<std::uint32_t>(first_valid_q),
                                                static_cast<std::uint16_t>(asm_ns::kKStrideElems),
                                                128u,
                                                o_row_stride,
                                                0u,
                                                false);
                    std::uint64_t p0_lse_addr = 0ull;
                    if constexpr(kStoreLSE)
                    {
                        if(lse_ptr != nullptr)
                        {
                            p0_lse_addr =
                                static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
                                    lse_ptr + static_cast<long_index_t>(first_q_orig)));
                        }
                    }
                    auto* meta = reinterpret_cast<std::uint32_t*>(smem + asm_ns::kLdsBridge +
                                                                  asm_ns::kBridgeDqMeta);
                    meta[0]    = static_cast<std::uint32_t>(p0_lse_addr);
                    meta[1]    = static_cast<std::uint32_t>(p0_lse_addr >> 32);
                    meta[2]    = static_cast<std::uint32_t>(first_valid_q);
                    meta[3]    = bit_cast<std::uint32_t>(scale_s_nat);
                    meta[4]    = 1u;
                    meta[5]    = (kHeadCluster > 1) ? 1u : 0u;
                }
            }
        }
        if constexpr(kHeadCluster > 1)
        {
            s_wait_dscnt_pinned<0>();
            __syncthreads();
            cluster_barrier_wait();
        }
        else
        {
            __syncthreads();
        }

        asm_ns::run_m128n256_asm_mainloop<kIsFp16, (kHeadCluster > 1)>(bridge_addr, tid);

        // Wave 0 already fired O_final tensor_store_from_lds (pre-built by Wave 2 into
        // kBridgeP1OTdm) and hoisted exit s_barrier_signal -3 inside ASM epilogue.
        if constexpr(kStoreLSE)
        {
            if(static_cast<std::int32_t>(tid) < epilogue_valid_q)
            {
                const float* m_arr = reinterpret_cast<const float*>(smem + asm_ns::kLdsBridge +
                                                                    asm_ns::kBridgeMlOut);
                const float* l_arr = m_arr + 128;
                const float m_val  = m_arr[tid];
                const float l_val  = l_arr[tid];
                // Exact match to FinalizeRealTokens: m * (scale_s * kInvLog2e) + log(l).
                const float lse = (l_val > 0.0f) ? (m_val * scale_s_nat + log(l_val))
                                                 : -numeric<float>::infinity();
                lse_ptr[static_cast<long_index_t>(epilogue_q_orig) +
                        static_cast<long_index_t>(tid)] = lse;
            }
        }
        else
        {
            (void)lse_ptr;
        }
        if constexpr(kHeadCluster > 1)
        {
            __builtin_amdgcn_sched_barrier(0);
            cluster_barrier_wait();
        }
        if(tid == 0u)
        {
            s_wait_tensorcnt<0>();
        }

        asm_ns::reserve_1024_vgprs_cold(
            reinterpret_cast<float*>(o_ptr), tid, static_cast<std::uint32_t>(blockIdx.x));
#elif defined(__HIP_DEVICE_COMPILE__)
        static_assert(!std::is_same_v<Problem, Problem>,
                      "RunAsmM128N256 requires a gfx125x device target");
#else
        (void)q_ptr;
        (void)k_ptr;
        (void)v_ptr;
        (void)o_ptr;
        (void)lse_ptr;
        (void)seqlen_q;
        (void)seqlen_k;
        (void)i_m0;
        (void)stride_q;
        (void)stride_k;
        (void)stride_v;
        (void)stride_o;
        (void)scale_s;
        (void)window_size_left;
        (void)window_size_right;
        (void)mask_type;
        (void)use_double_q;
        (void)i_m0_second;
        (void)active_cluster_size;
#endif
    }

    // Self-contained gfx125 occ=2 M128xN128 hc4 hybrid C++ / inline-ASM execution path:
    // stages Q/K/V/O across a 142 KiB double-buffered LDS ring + 2 KiB bridge (145,408 B <= 160 KiB
    // for 2 WG/CU occupancy), runs the 2-bank 512-VGPR bank-grouped 4ds2 exact-softmax inline-ASM
    // mainloop with hc4 K/V multicast (workgroup_mask = 0xF) and promoted periodic -3 cluster sync,
    // stores O via tensor_store_from_lds inside ASM, writes optional FP32 LSE, synchronizes the
    // cluster on exit, and reserves Banks 0-1 (508..512 VGPRs) via the unreachable cold block.
    CK_TILE_DEVICE static void
    RunAsmM128N128(const QDataType* q_ptr,
                   const KDataType* k_ptr,
                   const VDataType* v_ptr,
                   ODataType* o_ptr,
                   LSEDataType* lse_ptr,
                   index_t seqlen_q,
                   index_t seqlen_k,
                   index_t i_m0,
                   index_t stride_q,
                   index_t stride_k,
                   index_t stride_v,
                   index_t stride_o,
                   float scale_s,
                   index_t window_size_left,
                   index_t window_size_right,
                   GenericAttentionMaskEnum mask_type,
                   std::uint32_t active_cluster_size = static_cast<std::uint32_t>(kHeadCluster))
    {
        namespace asm_ns       = detail::qr_tdm_m128n128_asm;
        constexpr bool kIsFp16 = std::is_same_v<QDataType, half_t>;
        static_assert(kUseAsmM128N128Mainloop,
                      "RunAsmM128N128 requires BF16/FP16 D128 M128xN128 occ=2 4-wave policy");
        static_assert(
            !kIsPagedKV && !kEnableVirtualSink && (std::is_same_v<QDataType, bf16_t> || kIsFp16) &&
                std::is_same_v<ODataType, QDataType>,
            "RunAsmM128N128 supports contiguous BF16/FP16 attention without virtual sink");
        static_assert(
            Policy::kLdsOffsetK0 == asm_ns::kLdsK0 && Policy::kLdsOffsetK1 == asm_ns::kLdsK1 &&
                Policy::kLdsOffsetV0 == asm_ns::kLdsV0 && Policy::kLdsOffsetV1 == asm_ns::kLdsV1 &&
                Policy::kKFootprintBytes == asm_ns::kKSlotBytes &&
                Policy::kVFootprintBytes == asm_ns::kVSlotBytes &&
                Policy::kLdsOffsetV1 + Policy::kVFootprintBytes == asm_ns::kLdsBridge &&
                Policy::kLdsBridgeBytes == asm_ns::kLdsBridgeBytes &&
                Policy::GetLdsArenaSize() == asm_ns::kLdsTotalBytes,
            "Policy per-region LDS layout must match M128xN128 ASM layout");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        alignas(256) __shared__ std::uint32_t smem_u32[asm_ns::kLdsTotalBytes / 4u];
        // Pin tid in a Lo256 VGPR so LLVM LICM does not hoist tid-derived addresses across ASM
        // into Bank 1 (v256..v511).
        std::uint32_t tid = static_cast<std::uint32_t>(get_thread_id());
        asm volatile("" : "+v"(tid));
        const std::int32_t sq       = static_cast<std::int32_t>(seqlen_q);
        const std::int32_t sk       = static_cast<std::int32_t>(seqlen_k);
        const std::int32_t q_origin = static_cast<std::int32_t>(i_m0);
        const std::int32_t q_end    = min(q_origin + 128, sq);
        const std::int32_t valid_q  = max(std::int32_t{0}, q_end - q_origin);

        std::int32_t left_mask_off  = -0x3FFFFFFF;
        std::int32_t right_mask_off = 0x3FFFFFFF;
        if constexpr(FmhaMask::IsMasking)
        {
            const std::int64_t diag_off =
                (mask_type == GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT)
                    ? std::int64_t{0}
                    : (static_cast<std::int64_t>(sk) - static_cast<std::int64_t>(sq));
            if(window_size_left >= 0)
            {
                const std::int64_t lo = diag_off - static_cast<std::int64_t>(window_size_left);
                left_mask_off         = static_cast<std::int32_t>(
                    max(std::int64_t{-0x3FFFFFFF}, min(std::int64_t{0x3FFFFFFF}, lo)));
            }
            if(window_size_right >= 0)
            {
                const std::int64_t hi = diag_off + static_cast<std::int64_t>(window_size_right);
                right_mask_off        = static_cast<std::int32_t>(
                    max(std::int64_t{-0x3FFFFFFF}, min(std::int64_t{0x3FFFFFFF}, hi)));
            }
        }
        else
        {
            (void)window_size_left;
            (void)window_size_right;
            (void)mask_type;
        }

        const std::int64_t min_k64 =
            static_cast<std::int64_t>(q_origin) + static_cast<std::int64_t>(left_mask_off);
        const std::int64_t max_k64 =
            static_cast<std::int64_t>(q_end - 1) + static_cast<std::int64_t>(right_mask_off);
        const std::int32_t min_k = static_cast<std::int32_t>(max(std::int64_t{0}, min_k64));
        const std::int32_t max_k =
            static_cast<std::int32_t>(min(static_cast<std::int64_t>(sk) - 1, max_k64));

        const std::uint64_t q_row_stride = static_cast<std::uint64_t>(stride_q);
        const std::uint64_t k_row_stride = static_cast<std::uint64_t>(stride_k);
        const std::uint64_t v_row_stride = static_cast<std::uint64_t>(stride_v);
        const std::uint64_t o_row_stride = static_cast<std::uint64_t>(stride_o);
        const QDataType* q_tile_ptr =
            q_ptr + static_cast<long_index_t>(q_origin) * static_cast<long_index_t>(stride_q);
        ODataType* o_tile_ptr =
            o_ptr + static_cast<long_index_t>(q_origin) * static_cast<long_index_t>(stride_o);

        if(valid_q <= 0 || sk <= 0 || min_k > max_k)
        {
            std::uint32_t tid_z = tid;
            asm volatile("" : "+v"(tid_z));
            const ODataType zero_val = type_convert<ODataType>(0.0f);
#pragma nounroll
            for(std::int32_t r = 0; r < valid_q; ++r)
            {
                o_tile_ptr[static_cast<long_index_t>(r) * static_cast<long_index_t>(stride_o) +
                           static_cast<long_index_t>(tid_z)] = zero_val;
            }
            if constexpr(kStoreLSE)
            {
                if(lse_ptr != nullptr && static_cast<std::int32_t>(tid_z) < valid_q)
                {
                    lse_ptr[static_cast<long_index_t>(q_origin) +
                            static_cast<long_index_t>(tid_z)] = -numeric<float>::infinity();
                }
            }
            else
            {
                (void)lse_ptr;
            }
            if constexpr(kHeadCluster > 1)
            {
                cluster_barrier();
            }
            return;
        }

        const std::int32_t first_tile = min_k >> 7;
        const std::int32_t last_tile  = max_k >> 7;
        const std::int32_t k_start    = first_tile << 7;
        const std::int32_t num_tiles  = last_tile - first_tile + 1;

        const KDataType* k0_ptr =
            k_ptr + static_cast<long_index_t>(k_start) * static_cast<long_index_t>(stride_k);
        const VDataType* v0_ptr =
            v_ptr + static_cast<long_index_t>(k_start) * static_cast<long_index_t>(stride_v);

        const std::uint32_t smem_base =
            static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(smem_u32));
        const std::uint32_t bridge_addr = smem_base + asm_ns::kLdsBridge;
        const std::uint16_t kWgMask =
            (kHeadCluster > 1) ? static_cast<std::uint16_t>((1u << active_cluster_size) - 1u)
                               : std::uint16_t{0u};
        constexpr std::uint32_t kCsyncMask = (kHeadCluster > 1) ? 0x1u : 0xFFFFFFFFu;
        const std::uint32_t rem0           = static_cast<std::uint32_t>(sk - k_start);
#if CK_TILE_FMHA_FWD_FAST_EXP2
        const float scale_s_log2 = scale_s;
        const float scale_s_nat  = scale_s * kInvLog2e;
#else
        const float scale_s_log2 = scale_s * kLog2e;
        const float scale_s_nat  = scale_s;
#endif

        // 1. Fire Q, K(0), V(0) TDMs first so scalar setup & LDS bridge writes hide behind HBM/L2.
        if((tid & 31u) == 0u)
        {
            const std::uint32_t wave_id = tid >> 5;
            const std::int32_t rem_q    = valid_q - static_cast<std::int32_t>(wave_id * 32u);
            if(rem_q > 0)
            {
                const QDataType* qw_ptr = q_tile_ptr + static_cast<long_index_t>(wave_id * 32u) *
                                                           static_cast<long_index_t>(stride_q);
                detail::fire_qr_tdm_2d_b16_load(smem_base + asm_ns::kLdsK0 +
                                                    wave_id * 32u * asm_ns::kKStrideBytes,
                                                reinterpret_cast<std::uintptr_t>(qw_ptr),
                                                128u,
                                                static_cast<std::uint32_t>(rem_q),
                                                128u,
                                                32u,
                                                q_row_stride,
                                                0u,
                                                true,
                                                asm_ns::kKPadInterval,
                                                asm_ns::kKPadAmount);
            }
            if(wave_id == 0u)
            {
                detail::fire_qr_tdm_2d_b16_load(smem_base + asm_ns::kLdsK1,
                                                reinterpret_cast<std::uintptr_t>(k0_ptr),
                                                128u,
                                                rem0,
                                                128u,
                                                128u,
                                                k_row_stride,
                                                kWgMask,
                                                true,
                                                asm_ns::kKPadInterval,
                                                asm_ns::kKPadAmount);
            }
            else if(wave_id == 1u)
            {
                detail::fire_qr_tdm_2d_b16_load(smem_base + asm_ns::kLdsV0,
                                                reinterpret_cast<std::uintptr_t>(v0_ptr),
                                                128u,
                                                rem0,
                                                128u,
                                                128u,
                                                v_row_stride,
                                                kWgMask,
                                                true,
                                                asm_ns::kVPadInterval,
                                                asm_ns::kVPadAmount);
            }
        }

        // 2. Populate the 2 KiB LDS bridge + prebuilt O TDM descriptor.
        if(tid == 0u)
        {
            const std::int64_t req_left_k =
                static_cast<std::int64_t>(q_end - 1) + static_cast<std::int64_t>(left_mask_off);
            const std::int64_t req_right_k =
                min(static_cast<std::int64_t>(q_origin) + static_cast<std::int64_t>(right_mask_off),
                    static_cast<std::int64_t>(sk) - 1);
            std::int32_t steady_first = first_tile;
            if(req_left_k > static_cast<std::int64_t>(k_start))
            {
                steady_first = static_cast<std::int32_t>((req_left_k + 127) >> 7);
            }
            std::int32_t steady_last_excl = first_tile;
            if(req_right_k >= 127)
            {
                steady_last_excl = static_cast<std::int32_t>((req_right_k - 127) >> 7) + 1;
            }
            steady_first                  = max(first_tile, min(last_tile + 1, steady_first));
            steady_last_excl              = max(steady_first, min(last_tile + 1, steady_last_excl));
            const std::int32_t num_left   = steady_first - first_tile;
            const std::int32_t num_steady = steady_last_excl - steady_first;

            std::uint32_t br_idx = asm_ns::kLdsBridge >> 2;
            asm volatile("" : "+s"(br_idx));
            const std::uint64_t k_step_bytes = 128ull * k_row_stride * sizeof(KDataType);
            const std::uint64_t v_step_bytes = 128ull * v_row_stride * sizeof(VDataType);
            const std::uint32_t rem1         = (rem0 > 128u) ? (rem0 - 128u) : 0u;
            const std::uintptr_t k1_addr = reinterpret_cast<std::uintptr_t>(k0_ptr) + k_step_bytes;
            const std::uintptr_t v1_addr = reinterpret_cast<std::uintptr_t>(v0_ptr) + v_step_bytes;

            detail::write_qr_tdm_2d_b16(&smem_u32[br_idx + 0],
                                        smem_base + asm_ns::kLdsK0,
                                        k1_addr,
                                        128u,
                                        rem1,
                                        128u,
                                        128u,
                                        k_row_stride,
                                        kWgMask,
                                        true,
                                        asm_ns::kKPadInterval,
                                        asm_ns::kKPadAmount);
            detail::write_qr_tdm_2d_b16(&smem_u32[br_idx + 16],
                                        smem_base + asm_ns::kLdsV1,
                                        v1_addr,
                                        128u,
                                        rem1,
                                        128u,
                                        128u,
                                        v_row_stride,
                                        kWgMask,
                                        true,
                                        asm_ns::kVPadInterval,
                                        asm_ns::kVPadAmount);
            smem_u32[br_idx + 32] = static_cast<std::uint32_t>(k_step_bytes & 0xFFFFFFFFull);
            smem_u32[br_idx + 33] = static_cast<std::uint32_t>(k_step_bytes >> 32);
            smem_u32[br_idx + 34] = static_cast<std::uint32_t>(v_step_bytes & 0xFFFFFFFFull);
            smem_u32[br_idx + 35] = static_cast<std::uint32_t>(v_step_bytes >> 32);
            smem_u32[br_idx + 36] = static_cast<std::uint32_t>(k_start);
            smem_u32[br_idx + 37] = static_cast<std::uint32_t>(num_tiles);
            smem_u32[br_idx + 38] = static_cast<std::uint32_t>(num_left);
            smem_u32[br_idx + 39] = static_cast<std::uint32_t>(num_steady);
            smem_u32[br_idx + 40] = static_cast<std::uint32_t>(sk);
            smem_u32[br_idx + 41] = static_cast<std::uint32_t>(q_origin);
            smem_u32[br_idx + 42] = static_cast<std::uint32_t>(left_mask_off);
            smem_u32[br_idx + 43] = static_cast<std::uint32_t>(right_mask_off);
            smem_u32[br_idx + 44] = bit_cast<std::uint32_t>(scale_s_log2);
            smem_u32[br_idx + 45] = smem_base;
            smem_u32[br_idx + 46] = kCsyncMask;
            smem_u32[br_idx + 47] = static_cast<std::uint32_t>(sq);
            detail::write_qr_tdm_2d_b16(&smem_u32[br_idx + (asm_ns::kBridgeOTdm >> 2)],
                                        smem_base + asm_ns::kLdsK0,
                                        reinterpret_cast<std::uintptr_t>(o_tile_ptr),
                                        128u,
                                        static_cast<std::uint32_t>(valid_q),
                                        static_cast<std::uint16_t>(asm_ns::kKStrideElems),
                                        128u,
                                        o_row_stride,
                                        0u,
                                        false);
        }
        __syncthreads();

        asm_ns::run_m128n128_asm_mainloop<kIsFp16, (kHeadCluster > 1)>(bridge_addr, tid);

        if constexpr(kStoreLSE)
        {
            std::uint32_t tid_ep = tid;
            asm volatile("" : "+v"(tid_ep));
            if(lse_ptr != nullptr && static_cast<std::int32_t>(tid_ep) < valid_q)
            {
                const float* m_arr = reinterpret_cast<const float*>(
                    &smem_u32[(asm_ns::kLdsBridge + asm_ns::kBridgeMlOut) >> 2]);
                const float* l_arr = m_arr + 128;
                const float m_val  = m_arr[tid_ep];
                const float l_val  = l_arr[tid_ep];
                const float lse    = (l_val > 0.0f) ? (m_val * scale_s_nat + log(l_val))
                                                    : -numeric<float>::infinity();
                lse_ptr[static_cast<long_index_t>(q_origin) + static_cast<long_index_t>(tid_ep)] =
                    lse;
            }
        }
        else
        {
            (void)lse_ptr;
        }
        if constexpr(kHeadCluster > 1)
        {
            __builtin_amdgcn_sched_barrier(0);
            cluster_barrier();
        }

        asm_ns::reserve_512_vgprs_cold(
            reinterpret_cast<float*>(o_ptr), tid, static_cast<std::uint32_t>(blockIdx.x));
#elif defined(__HIP_DEVICE_COMPILE__)
        static_assert(!std::is_same_v<Problem, Problem>,
                      "RunAsmM128N128 requires a gfx125x device target");
#else
        (void)q_ptr;
        (void)k_ptr;
        (void)v_ptr;
        (void)o_ptr;
        (void)lse_ptr;
        (void)seqlen_q;
        (void)seqlen_k;
        (void)i_m0;
        (void)stride_q;
        (void)stride_k;
        (void)stride_v;
        (void)stride_o;
        (void)scale_s;
        (void)window_size_left;
        (void)window_size_right;
        (void)mask_type;
        (void)active_cluster_size;
#endif
    }

    // Contiguous K/V.
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        float sink_v,
                                        void* smem_ptrk0,
                                        void* smem_ptrk1,
                                        void* smem_ptrv0,
                                        void* smem_ptrv1) const
    {
        static_assert(!kIsPagedKV, "paged KV needs the overload that takes page trackers");
        return run(q_dram_block_window_tmp,
                   k_dram_block_window_tmp,
                   v_dram_block_window_tmp,
                   make_tdm_contiguous_tracker(k_dram_block_window_tmp),
                   make_tdm_contiguous_tracker(v_dram_block_window_tmp),
                   bias_dram_block_window_tmp,
                   lse_acc_dram_window_tmp,
                   mask,
                   position_encoding,
                   scale_s,
                   smem_ptrk0,
                   smem_ptrk1,
                   smem_ptrv0,
                   smem_ptrv1,
                   sink_v);
    }

    // Paged K/V: the windows give the tile lengths and the trackers the page views.
    // page_block_size must be a multiple of kN0 (a tile must not straddle a page), and the
    // sequence must start at row 0 of its first page (no kv_l2p_offset).
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename KPageTracker,
              typename VPageTracker,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const KPageTracker& k_page_tracker,
                                        const VPageTracker& v_page_tracker,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        float sink_v,
                                        void* smem_ptrk0,
                                        void* smem_ptrk1,
                                        void* smem_ptrv0,
                                        void* smem_ptrv1) const
    {
        static_assert(kIsPagedKV, "page trackers need a paged-KV problem");
        return run(q_dram_block_window_tmp,
                   k_dram_block_window_tmp,
                   v_dram_block_window_tmp,
                   k_page_tracker,
                   v_page_tracker,
                   bias_dram_block_window_tmp,
                   lse_acc_dram_window_tmp,
                   mask,
                   position_encoding,
                   scale_s,
                   smem_ptrk0,
                   smem_ptrk1,
                   smem_ptrv0,
                   smem_ptrv1,
                   sink_v);
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename LSEaccDramBlockWindowTmp,
              typename PositionEncoding>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        LSEaccDramBlockWindowTmp& lse_acc_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        float sink_v,
                                        void* smem_ptrk0,
                                        void* smem_ptrk1,
                                        void* smem_ptrk2,
                                        void* smem_ptrv0,
                                        void* smem_ptrv1,
                                        void* smem_ptrv2) const
    {
        static_assert(!kIsPagedKV, "3-slot M256 pipeline supports contiguous KV only");
        return run_m256_3slot(q_dram_block_window_tmp,
                              k_dram_block_window_tmp,
                              v_dram_block_window_tmp,
                              bias_dram_block_window_tmp,
                              lse_acc_dram_window_tmp,
                              mask,
                              position_encoding,
                              scale_s,
                              smem_ptrk0,
                              smem_ptrk1,
                              smem_ptrk2,
                              smem_ptrv0,
                              smem_ptrv1,
                              smem_ptrv2,
                              sink_v);
    }
};

} // namespace ck_tile
