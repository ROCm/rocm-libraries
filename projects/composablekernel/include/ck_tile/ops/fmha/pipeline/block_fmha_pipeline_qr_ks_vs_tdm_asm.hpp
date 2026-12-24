// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/core/arch/cluster_barrier.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n128_asm.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_pipeline_qr_ks_vs_tdm_sched_m128n256_asm.hpp"
#include "ck_tile/ops/fmha/detail/fmha_fwd_tdm_2d_b16.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_softmax.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_problem.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_asm_policy.hpp"

#include <cstdint>
#include <type_traits>

namespace ck_tile {

// Dedicated gfx125 hybrid C++ / inline-ASM TDM forward attention pipeline (qr_tdm_asm).
// Runs self-contained 4-wave32 inline-ASM mainloops for BF16/FP16 D128:
//   - M128xN256 (occ=1, 4-bank 1,024 VGPRs, 323,584 B LDS, double-Q & hc4 multicast)
//   - M128xN128 (occ=2, 2-bank   512 VGPRs, 145,408 B LDS, hc4/hc1 multicast)
template <typename Problem_, typename Policy_ = FmhaTdmAsmPolicyFor<Problem_>>
struct BlockFmhaPipelineQRKSVSTdmAsm
{
    static constexpr auto I0 = number<0>{};
    static constexpr auto I1 = number<1>{};

    using Problem               = remove_cvref_t<Problem_>;
    using Policy                = remove_cvref_t<Policy_>;
    using QDataType             = remove_cvref_t<typename Problem::QDataType>;
    using KDataType             = remove_cvref_t<typename Problem::KDataType>;
    using VDataType             = remove_cvref_t<typename Problem::VDataType>;
    using SaccDataType          = remove_cvref_t<typename Problem::SaccDataType>;
    using SMPLComputeDataType   = remove_cvref_t<typename Problem::SMPLComputeDataType>;
    using BiasDataType          = remove_cvref_t<typename Problem::BiasDataType>;
    using RandValOutputDataType = remove_cvref_t<typename Problem::RandValOutputDataType>;
    using LSEDataType           = remove_cvref_t<typename Problem::LSEDataType>;
    using PDataType             = remove_cvref_t<typename Problem::PDataType>;
    using OaccDataType          = remove_cvref_t<typename Problem::OaccDataType>;
    using ODataType             = remove_cvref_t<typename Problem::ODataType>;
    using AttentionVariant      = remove_cvref_t<typename Problem::AttentionVariant>;
    using FmhaMask              = remove_cvref_t<typename Problem::FmhaMask>;

    using BlockFmhaShape             = remove_cvref_t<typename Problem::BlockFmhaShape>;
    using VLayout                    = remove_cvref_t<typename BlockFmhaShape::VLayout>;
    static constexpr bool kQLoadOnce = true;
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
    static constexpr bool kHasDropout             = Problem::kHasDropout;
    static constexpr auto BiasEnum                = Problem::BiasEnum;
    static constexpr bool kStoreLSE               = Problem::kStoreLSE;
    static constexpr bool kHasUnevenSplits        = true;
    static constexpr bool kHasSink                = Problem::kHasSink;
    static constexpr bool kEnableVirtualSink      = false;
    static constexpr float kLog2e                 = detail::kFmhaTdmLog2e;
    static constexpr float kInvLog2e              = detail::kFmhaTdmInvLog2e;
    static constexpr bool kIsPagedKV              = false;
    static constexpr index_t kHeadCluster         = Policy::kHeadCluster;
    static constexpr bool kUseAsmM128N256Mainloop = Policy::kUseAsmM128N256Mainloop;
    static constexpr bool kUseAsmM128N128Mainloop = Policy::kUseAsmM128N128Mainloop;

    static_assert(CK_TILE_FMHA_FWD_FAST_EXP2,
                  "qr_tdm_asm: every softmax site calls exp2, so log2(e) must be folded into "
                  "scale_s");
    static_assert(BiasEnum == BlockAttentionBiasEnum::NO_BIAS,
                  "qr_tdm_asm does not implement attention bias");
    static_assert(!kHasLogitsSoftCap, "qr_tdm_asm does not implement logits soft cap");
    static_assert(!kHasDropout, "qr_tdm_asm does not support dropout");
    static_assert(!kHasSink, "qr_tdm_asm does not support virtual sink");
    static_assert(Problem::QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE,
                  "qr_tdm_asm does not implement quantized attention");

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
                  "qr_tdm_asm requires matching Problem, row-major V, BF16/FP16 D128 "
                  "M128xN256/M128xN128 4-wave32 geometry, FP32 accumulators, and supported traits");

    static constexpr const char* name = "qr_tdm_asm";

    static constexpr bool kUsesUntransposedVKernelPath = true;
    static constexpr bool kUsesTdmAffineDramPath       = true;
    static constexpr bool kUsesFixedSegmentedLdsArena  = true;
    static constexpr bool kUsesBatchLocalCausalOrder   = true;
    static constexpr index_t kBlockPerCu               = Policy::kBlockPerCu;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        static_assert(Policy::template GetSmemSize<Problem>() == Policy::GetLdsArenaSize());
        return Policy::GetLdsArenaSize();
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
        static_assert((1u << (asm_ns::kKPadInterval + 3u)) == 256u &&
                          256u + (asm_ns::kKPadAmount + 1u) * 4u == asm_ns::kKStrideBytes &&
                          (1u << (asm_ns::kVPadInterval + 3u)) == 256u &&
                          256u + (asm_ns::kVPadAmount + 1u) * 4u == asm_ns::kVStrideBytes,
                      "RunAsmM128N256 TDM pad constants must match ASM K/V LDS row strides");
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
                    // Single-use Q load: streaming NT hint (Q is read once per WG).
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
    // stages Q/K/V/O across 142 KiB total LDS (140 KiB double-buffered ring + 2 KiB bridge =
    // 145,408 B <= 160 KiB for 2 WG/CU occupancy), runs the 2-bank 512-VGPR bank-grouped 4ds2
    // exact-softmax inline-ASM mainloop with hc4 K/V multicast (workgroup_mask = 0xF) and promoted
    // periodic -3 cluster sync, stores O via tensor_store_from_lds inside ASM, writes optional FP32
    // LSE, synchronizes the cluster on exit, and reserves Banks 0-1 (508..512 VGPRs) via the
    // unreachable cold block.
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
        static_assert((1u << (asm_ns::kKPadInterval + 3u)) == 256u &&
                          256u + (asm_ns::kKPadAmount + 1u) * 4u == asm_ns::kKStrideBytes &&
                          (1u << (asm_ns::kVPadInterval + 3u)) == 256u &&
                          256u + (asm_ns::kVPadAmount + 1u) * 4u == asm_ns::kVStrideBytes,
                      "RunAsmM128N128 TDM pad constants must match ASM K/V LDS row strides");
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
                // Single-use Q load: streaming NT hint (Q is read once per WG).
                detail::fire_qr_tdm_2d_b16_load<amd_buffer_coherence_enum::NT>(
                    smem_base + asm_ns::kLdsK0 + wave_id * 32u * asm_ns::kKStrideBytes,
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
};

} // namespace ck_tile
