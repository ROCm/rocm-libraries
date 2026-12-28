// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core/arch/amd_cluster_load.hpp"
#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_batch_prefill_pipeline_d64_m128n64_occ4_asm.hpp"
#include "ck_tile/ops/fmha/detail/block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_asm.hpp"
#include "ck_tile/ops/fmha/detail/fmha_batch_prefill_page_tile.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_sched_policy.hpp"

namespace ck_tile {

namespace detail {
// KV-split partial outputs: FP32 output planes that a merge kernel combines. The page-tile kernel
// has an FP32 output exactly when it is a KV split (FmhaBatchPrefillQrTdmPageTileKernel).
template <typename Problem>
inline constexpr bool fmha_tdm_is_split_partial_v =
    std::is_same_v<remove_cvref_t<typename Problem::ODataType>, float>;

// D128/V128 N128 page tiles of 64-token or larger pages, without sink or bias, other than the
// KV-split partial kernels: the policy forms their V and next-K read bases once per tile
// (UsePreparedTileBases) and, with the WMMA operand guard, reads PV stage 0's V in the softmax
// (FmhaBatchPrefillPageTileScheduleFor). The split partial kernels keep their schedule: with
// both, the causal M128 P64 split ran 18 % longer on the gtest shapes.
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_d128_prepared_bases_v =
    Geometry::kHeadDimQK == 128 && Geometry::kDv == 128 && Geometry::kN == 128 &&
    Problem::kPageBlockSize >= 64 && !Problem::kHasSink &&
    Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !fmha_tdm_is_split_partial_v<Problem>;

// D64/V64 M128 N128 page tiles other than the KV-split partial kernels: with the WMMA operand
// guard, they read each stage's K or V in groups of four
// (FmhaBatchPrefillPageTileQuadD64N128ReadSchedule).
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_d64_quad_reads_v =
    (Geometry::kM == 128 || Geometry::kM == 256) && Geometry::kN == 128 &&
    Geometry::kHeadDimQK == 64 && Geometry::kDv == 64 && !fmha_tdm_is_split_partial_v<Problem>;

// Page tiles whose partial-count barriers keep the workgroup LDS fences
// (fmha_page_tile_block_sync_lds): the D64 M128 vectorized-KV tiles with the logits soft cap. With
// LDS loads left in flight across those barriers, clang 24 holds 8 more VGPRs in this tile (338
// instead of 330 for P128), one over the limit of occupancy 3, and the tile takes 4 % longer at
// full occupancy. The other page tiles keep the unfenced barriers, which are faster for them.
#ifndef CK_TILE_FMHA_PAGE_TILE_FENCE_ALL_PARTIAL_BARRIERS
#define CK_TILE_FMHA_PAGE_TILE_FENCE_ALL_PARTIAL_BARRIERS 0
#endif
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_fenced_barriers_v =
    CK_TILE_FMHA_PAGE_TILE_FENCE_ALL_PARTIAL_BARRIERS ||
    (Geometry::kHeadDimQK == 64 && Geometry::kM == 128 && Problem::kHasLogitsSoftCap &&
     fmha_tdm_is_vectorized_kv<Problem>::value);

// D128 M128 page tiles without prepared tile bases: the shape class whose code spills on gfx1250.
// Across the pre-pruning sweep (and the 90 D128 M128 non-prepared-bases TUs retained in the 316
// generated 16-bit page-tile TUs), most instances spill VGPRs and spill further if the stage-end
// drain of FmhaBatchPrefillPageTileGroupedDrainPlacement is added, whereas no guarded instance
// outside this class spills. A type-level rule cannot isolate the non-spilling subset, so the whole
// class is excluded from FmhaBatchPrefillPageTileGroupedDrainPlacement and uses the shared
// grouped-drain placement whenever kWmmaOperandGuard is active, relying on expert scheduling
// (enforced by CK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING) for stage-end operand release.
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_d128_m128_spills_v =
    Geometry::kHeadDimQK == 128 && Geometry::kM == 128 &&
    !fmha_page_tile_d128_prepared_bases_v<Problem, Geometry>;

// D128 P16 page tiles with an elementwise bias (spilling D128 M128 tiles): grouped drains in groups
// of two. With groups of four the kept K slices (KeepOperandLive) leave the register allocator too
// few registers: it split a V operand's live range and refilled spilled slices into the operand
// registers of WMMAs still in flight (scratch_load and v_mov writers, a WAR the guard does not
// see). Groups of two keep fewer slices allocated and cut spill pressure on direct template
// instantiations (such as GTest ELEMENTWISE_BIAS suites; standalone codegen prunes ELEMENTWISE_BIAS
// to 0 generated TUs).
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_d128_p16_bias_pair_drains_v =
    Geometry::kHeadDimQK == 128 && Geometry::kM == 128 && Problem::kPageBlockSize == 16 &&
    Problem::BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS;

// Linear M128 page tiles without KV split, logits soft cap or the spilling D128 class: they take
// the k-outer QK, k-major K read, llvm.maximum row-max and scalar row-clamp options of the
// vectorized M128 tiles. Soft-cap linear tiles omit these M128 layout/clamp options (crossing
// occupancy VGPR limits on D128/D64), omit KeepOperandLive when compiler guards are active
// (COMPILER_GUARDS_WMMA_OPERANDS == 1), and retain WmmaFirstPlacement RAW fences rather than
// KeepOperandLive groups under COMPILER_GUARDS_WMMA_OPERANDS == 0 so their tanh inline-asm
// operands do not overflow the low 256 VGPRs.
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_linear_m128_tuned_v =
    !fmha_tdm_is_vectorized_kv<Problem>::value && !fmha_tdm_is_split_partial_v<Problem> &&
    (Geometry::kM == 128 || Geometry::kM == 256) && !Problem::kHasLogitsSoftCap &&
    !fmha_page_tile_d128_m128_spills_v<Problem, Geometry>;

// Linear M128 tiles of fmha_page_tile_linear_m128_tuned_v that also take the WMMA operand guard
// (KeepOperandLive and the quad D64 read schedule): all except the unmasked D64 tiles of page
// sizes other than 128, where clang 24's hoisted kPadSeqLenK column comparisons hold 332 VGPRs and
// KeepOperandLive crosses the 336-VGPR limit of occupancy 3; those keep the tuned options at
// occupancy 3.
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_linear_m128_guarded_v =
    fmha_page_tile_linear_m128_tuned_v<Problem, Geometry> &&
    !(Geometry::kHeadDimQK == 64 && !Problem::FmhaMask::IsMasking &&
      Problem::kPageBlockSize != 128);

// Unsplit D64 M64 linear page tiles (P64/P128, no sink, bias or soft cap): they mirror the
// vectorized D64 M64 options (LDS drain before TDM issue, v_maximum3 and scalar row clamp 2 on
// P128, and the WMMA operand guard on masked tiles; unmasked D64 M64 drops KeepOperandLive to stay
// within the 256-VGPR occupancy-4 limit under clang 24's hoisted kPadSeqLenK comparisons).
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_linear_d64_m64_v =
    !fmha_tdm_is_vectorized_kv<Problem>::value && !fmha_tdm_is_split_partial_v<Problem> &&
    Geometry::kM == 64 && Geometry::kHeadDimQK == 64 &&
    (Problem::kPageBlockSize == 64 || Problem::kPageBlockSize == 128) && !Problem::kHasSink &&
    Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS && !Problem::kHasLogitsSoftCap;

// Unmasked linear P128 D64 M128 tiles sit right at the 336-VGPR occupancy-3 ceiling on clang 24
// once KeepOperandLive is enabled (fmha_page_tile_linear_m128_guarded_v): keep their prologue
// scalar live ranges, 64-bit page-id batch form, and epilogue register allocation unchanged.
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v =
    !fmha_tdm_is_vectorized_kv<Problem>::value && !Problem::FmhaMask::IsMasking &&
    Problem::kPageBlockSize == 128 && Geometry::kHeadDimQK == 64 && Geometry::kM == 128;

// Linear soft-cap page tiles retain WmmaFirstPlacement (no KeepOperandLive) so tanh inline-asm
// operands stay within v0-v255. Without KeepOperandLive, clang 24 can reuse an in-flight WMMA's
// operand registers behind a non-zero s_wait_alu depctr_va_vdst(1..5), which is nondeterministic
// at Occ=2 on gfx1250 because WMMAs do not retire in issue order; keeping explicit
// WaitWmmaOperandsRead RAW fences forces depctr_va_vdst(0) with zero scratch spills and Occ=2.
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_linear_softcap_v =
    !fmha_tdm_is_vectorized_kv<Problem>::value && Problem::kHasLogitsSoftCap;

// 8-wave D128 M256xN128 3-slot 1-barrier anti-phase page tiles: use WmmaFirstPlacement with
// depth-3 sliding KeepFragmentAlive under compiler guards (guard=1, matching PR #17530) and
// WmmaFirstPlacement RAW fences under software guards (guard=0), avoiding GroupedDrain low-VGPR
// register spills alongside run_m256_3slot's MaterializeFragment(m, l, p_out).
template <typename Problem, typename Geometry>
inline constexpr bool fmha_page_tile_d128_m256_3slot_v =
    Geometry::kM == 256 && Geometry::kN == 128 && Geometry::kHeadDimQK == 128 &&
    Geometry::kDv == 128 && Geometry::kWaves == 8 && Problem::kPageBlockSize >= 64 &&
    !Problem::kHasSink && Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
    !Problem::kHasLogitsSoftCap && !fmha_tdm_is_split_partial_v<Problem>;

// 4-wave D64 BF16 M256xN64 Occ=2 inline-ASM mainloop family (104,960 B dedicated LDS arena):
// defaults to the 100% strict textbook online-softmax kernel (nolm), with opt-in guarded_max
// (LazyMax-Exact + Cold Exact Handler) and q_prescaled (Dual-Loop Spike-Safe Zero-FMA) variants.
template <typename Geometry>
inline constexpr bool fmha_page_tile_d64_m256_n64_asm_v =
    std::is_same_v<typename Geometry::QDataType, bf16_t> && Geometry::kM == 256 &&
    Geometry::kN == 64 && Geometry::kHeadDimQK == 64 && Geometry::kDv == 64 &&
    Geometry::kWaves == 4;

// 4-wave D64 BF16 M128xN64 Occ=4 inline-ASM mainloop (Bank-0 <=256 VGPR, 0 s_set_vgpr_msb,
// 100% Exact Online Softmax via LazyMax-Exact + Unified Single-Tile Cold Exact Handler,
// 77,824 B SHF / 69,632 B LIN dedicated LDS arena, coalesced XOR-swizzled global_store_b128).
template <typename Geometry>
inline constexpr bool fmha_page_tile_d64_m128_n64_asm_v =
    std::is_same_v<typename Geometry::QDataType, bf16_t> && Geometry::kM == 128 &&
    Geometry::kN == 64 && Geometry::kHeadDimQK == 64 && Geometry::kDv == 64 &&
    Geometry::kWaves == 4;
} // namespace detail

// Policy of the gfx1250 batch-prefill page-tile pipeline: the scheduled-TDM policy and the
// decisions that only the paged pipeline makes. The paged pipeline applies a bias, ALiBi, a logits
// soft cap and sinks itself, so the problem needs only this policy's geometry.
template <typename Geometry_,
          typename Tuning_,
          typename TileSchedule_ = FmhaTdmSchedDefaultScheduleFor<Geometry_>>
struct BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTilePolicy
    : BlockFmhaPipelineQRKSVSTdmSchedPolicy<Geometry_, Tuning_, TileSchedule_>
{
    using Base     = BlockFmhaPipelineQRKSVSTdmSchedPolicy<Geometry_, Tuning_, TileSchedule_>;
    using Geometry = typename Base::Geometry;
    static constexpr bool kUseAsmD64M256N64Mainloop =
        detail::fmha_page_tile_d64_m256_n64_asm_v<Geometry>;
    static constexpr bool kUseAsmD64M128N64Mainloop =
        detail::fmha_page_tile_d64_m128_n64_asm_v<Geometry>;
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseAsmD64M128N64Mainloop()
    {
        return kUseAsmD64M128N64Mainloop && Problem::kPageBlockSize == 64 && !Problem::kHasSink &&
               Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
               !Problem::kHasLogitsSoftCap && !Problem::kStoreLSE &&
               Problem::kKVLookupTable ==
                   BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D &&
               !detail::fmha_tdm_is_split_partial_v<Problem>;
    }
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseEarlyOutputRescale()
    {
        return !kUseAsmD64M256N64Mainloop && !UseAsmD64M128N64Mainloop<Problem>() &&
               (Geometry::kHeadDimQK == 128 ||
                (Geometry::kHeadDimQK == 64 && Problem::kPageBlockSize >= 64 &&
                 Base::kWmmaOperandGuard));
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseWavePhasePriority()
    {
        return ((Geometry::kHeadDimQK == 64 && Problem::kPageBlockSize >= 64 &&
                 !detail::fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v<Problem,
                                                                               Geometry>) ||
                detail::fmha_page_tile_d128_prepared_bases_v<Problem, Geometry>) &&
               (Geometry::kM == 128 || Geometry::kM == 256) &&
               (Base::kWmmaOperandGuard || kIsD128M256ThreeSlot);
    }

    static constexpr bool kIsD128M256ThreeSlot =
        Geometry::kM == 256 && Geometry::kN == 128 && Geometry::kHeadDimQK == 128 &&
        Geometry::kDv == 128 && Geometry::kWaves == 8 && Base::kNumKvLdsSlots == 3;

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseM256ThreeSlot()
    {
        return kIsD128M256ThreeSlot && Problem::kPageBlockSize >= 64 && !Problem::kHasSink &&
               Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
               !Problem::kHasLogitsSoftCap && !detail::fmha_tdm_is_split_partial_v<Problem>;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseM256UnifiedUnroll3()
    {
        // Paged 3-slot D128 M256xN128 retains the 1-barrier anti-phase split LO/HI loop across
        // both dense and masked problems: putting both LO->K and HI->V paged prefetchers 3x in one
        // unified body saturates SGPRs (107) and triggers 16..44 B spills, whereas the split LO/HI
        // loop with UseCombinedPvQkKBase keeps 82..94 SGPRs, 0 spills, 0 WAR hazards, and 1
        // barrier/iter on both ROCm 10.2 and ROCm 10.3.
        return false;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseCombinedPvQkKBase()
    {
        return UseM256ThreeSlot<Problem>() && Base::kKFootprintBytes <= 65535 &&
               UsePreparedTileBases<Problem>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UsePreparedQkStageBases()
    {
        return UseLeanD64Loop<Problem>() && Geometry::kN == 128 &&
               Base::kKFootprintBytes <= 65535 && !UseCombinedPvQkKBase<Problem>();
    }

    static constexpr index_t kAnchorMaxWarmupTiles   = 3;
    static constexpr index_t kAnchorMaxMinTotalTiles = 8;
    static_assert(kAnchorMaxMinTotalTiles > kAnchorMaxWarmupTiles);
    // GetTileRangeAlongX aligns start down to 128 from the top row (<= 127 keys before row 0's
    // window start), and M128 spans <= 128 query rows (+127 keys), so every row with >= 1 valid
    // key in [aligned_k_start, physical_seqlen_k_end) sees >= 1 valid key within 3 * 128 = 384 >
    // 254 keys (warmup tiles 0..2).
    static_assert(kAnchorMaxWarmupTiles * 128 > (128 - 1) + (128 - 1));

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseAnchorMaxRerun()
    {
        // Disabled unconditionally: all gfx1250 batch-prefill kernels run 100% Exact Online
        // Softmax without Anchor-Max approximation or rerun.
        return false;
    }

    template <typename Problem, typename ScoreTensor, typename RowTensor>
    CK_TILE_DEVICE static void RunSplitSoftmaxAnchorPart2(ScoreTensor& score,
                                                          const RowTensor& row_max,
                                                          RowTensor& row_sum,
                                                          float log2e_scale)
    {
        using Softmax                 = typename Base::ScoreSoftmax;
        using Mapping                 = typename Softmax::Mapping;
        using Pair                    = typename Mapping::Pair;
        constexpr index_t kNumMIter   = Mapping::kNumMIter;
        constexpr bool kValidateMax   = ValidateRowMax<Problem>();
        constexpr bool kBatchedExp    = UseBatchedSoftmaxExp<Problem>();
        constexpr bool kDeferCrossSum = UseDeferCrossLaneSum<Problem>();
        const auto validated_max      = [](float value) {
            if constexpr(kValidateMax)
                return value <= -numeric<float>::infinity() ? 0.0f : value;
            else
                return value;
        };

        if constexpr(kDeferCrossSum)
        {
            array<Pair, kNumMIter> local_sum_pairs;
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float max_val  = validated_max(row_max.get_thread_buffer()[number<kM>{}]);
                const Pair even_sum  = Softmax::template RunPart2LocalSumPair<2 * kM, kBatchedExp>(
                    score, max_val, log2e_scale);
                const Pair odd_sum =
                    Softmax::template RunPart2LocalSumPair<2 * kM + 1, kBatchedExp>(
                        score, max_val, log2e_scale);
                local_sum_pairs(m_iter) = Softmax::AddPair(even_sum, odd_sum);
            });
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float old_sum  = row_sum.get_thread_buffer()[number<kM>{}];
                const float merged   = Softmax::HorizontalAdd(local_sum_pairs[m_iter]);
                row_sum.get_thread_buffer()[number<kM>{}] = old_sum + merged;
            });
        }
        else
        {
            array<float, 2 * kNumMIter> local_sums;
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float max_val  = validated_max(row_max.get_thread_buffer()[number<kM>{}]);
                local_sums(2 * kM)   = Softmax::template RunPart2LocalSum<2 * kM, kBatchedExp>(
                    score, max_val, log2e_scale);
                local_sums(2 * kM + 1) =
                    Softmax::template RunPart2LocalSum<2 * kM + 1, kBatchedExp>(
                        score, max_val, log2e_scale);
            });
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float old_sum  = row_sum.get_thread_buffer()[number<kM>{}];
                const float merged =
                    Softmax::MergeRowSum(local_sums[2 * kM], local_sums[2 * kM + 1]);
                row_sum.get_thread_buffer()[number<kM>{}] = old_sum + merged;
            });
        }
    }

    template <typename Problem, typename RowTensor, typename OAccStorage>
    CK_TILE_DEVICE static bool AnchorMaxNeedsRerun(const RowTensor& row_max,
                                                   const RowTensor& row_sum,
                                                   const OAccStorage& o_acc,
                                                   void* page_id_slot)
    {
        constexpr index_t kNumMIter = RowTensor::get_thread_buffer_size();
        bool bad                    = false;
        static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
            constexpr index_t kM = decltype(m_iter)::value;
            const float mk       = row_max.get_thread_buffer()[number<kM>{}];
            const float lk       = row_sum.get_thread_buffer()[number<kM>{}];
            const bool empty_ok  = (mk <= -numeric<float>::infinity()) && (lk == 0.0f);
            const bool range_ok =
                (mk > -numeric<float>::infinity()) && (lk >= 0x1.0p-32f) && (lk <= 0x1.0p+48f);
            if(!(empty_ok || range_ok))
                bad = true;
        });
        static_for<0, Base::OutputFragments::kNumFragments, 1>{}([&](auto frag_idx) {
            const fp32x8_t frag = o_acc.at(frag_idx);
            static_for<0, 8, 1>{}([&](auto d_idx) {
                const float v    = frag[decltype(d_idx)::value];
                const uint32_t u = __builtin_bit_cast(uint32_t, v);
                if((u & 0x7f800000u) == 0x7f800000u)
                    bad = true;
            });
        });
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__)
        using Traits = FmhaBatchPrefillPageTileTraits<Problem::kPageBlockSize,
                                                      Geometry::kHeadDimQK,
                                                      Geometry::kWaves,
                                                      Geometry::kN>;
        static_assert(Geometry::kWaves == 4);
        static_assert(Traits::kFlushScratchBytes >= 4 * static_cast<index_t>(sizeof(uint32_t)));
        volatile uint32_t __attribute__((address_space(3)))* scratch_u32 = to_lds(
            reinterpret_cast<uint32_t*>(static_cast<char*>(page_id_slot) + Traits::kMetadataBytes));
        const uint32_t wave_bad = (__builtin_amdgcn_ballot_w32(bad) != 0u) ? 1u : 0u;
        if(__builtin_amdgcn_mbcnt_lo(~0u, 0u) == 0u)
        {
            scratch_u32[get_warp_id()] = wave_bad;
        }
        block_sync_lds<0>();
        const uint32_t any_bad = scratch_u32[0] | scratch_u32[1] | scratch_u32[2] | scratch_u32[3];
        return __builtin_amdgcn_readfirstlane(any_bad) != 0u;
#else
        ignore = page_id_slot;
        return bad;
#endif
    }

    template <short Priority>
    CK_TILE_DEVICE static void SetWavePriority()
    {
        static_assert(Priority >= 0 && Priority <= 3);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__)
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_setprio(Priority);
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    template <typename Problem>
    CK_TILE_DEVICE static void EnterM256PvWavePriority()
    {
        if constexpr(UseWavePhasePriority<Problem>())
            SetWavePriority<(UseCombinedPvQkKBase<Problem>() ? 2 : 1)>();
    }

    template <typename Problem>
    CK_TILE_DEVICE static void EnterM256PreBarrierWavePriority()
    {
        if constexpr(UseWavePhasePriority<Problem>() && !UseCombinedPvQkKBase<Problem>())
            SetWavePriority<1>();
    }

    // Page-tile windows always partition K/V TDM loads across 4 KV-issuing waves (either
    // waves 0..3 with HasIdleKvWaves_ or 4-warp LO/HI half-groups), so keep K symmetric with
    // MakeVDramTileDistribution below instead of inheriting the 8-warp Base distribution.
    template <typename Problem, bool LoadOnce = true>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKDramTileDistribution()
    {
        static_assert(Base::template IsSupportedGeometryProblem<Problem>(),
                      "qr_tdm_sched policy geometry does not match the problem");
        static_assert(LoadOnce, "qr_tdm_sched requires a full-head K TDM load");
        constexpr index_t warp_num = min(index_t{4}, Problem::kBlockSize / get_warp_size());
        static_assert(Base::kLdsRows % warp_num == 0);

        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,
                tuple<sequence<warp_num, Base::kLdsRows / warp_num>,
                      sequence<Base::kKPhysicalStride>>,
                tuple<sequence<1>>,
                tuple<sequence<0>>,
                sequence<1, 2>,
                sequence<1, 0>>{},
            bool_constant<true>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVDramTileDistribution()
    {
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN1;
        constexpr index_t kKPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t warpNum    = min(index_t{4}, Problem::kBlockSize / get_warp_size());
        static_assert(kKPerBlock % warpNum == 0);
        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,
                tuple<sequence<warpNum, kKPerBlock / warpNum>, sequence<kNPerBlock>>,
                tuple<sequence<1>>,
                tuple<sequence<0>>,
                sequence<1, 2>,
                sequence<1, 0>>{},
            bool_constant<true>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool IsSupportedProblem()
    {
        return Base::template IsSupportedGeometryProblem<Problem>();
    }

    // A row's scores can all be -inf within a tile: masked, or with an elementwise bias that
    // carries a materialized mask (as in BlockFmhaPipelineQRKSVS). Such a row keeps a finite
    // exponent base, so the online softmax does not form -inf - (-inf).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool ValidateRowMax()
    {
        return Problem::FmhaMask::IsMasking ||
               Problem::BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseMergedRowMax()
    {
        return (Geometry::kHeadDimQK == 64 && Problem::kPageBlockSize >= 64 &&
                !detail::fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v<Problem, Geometry>) ||
               (detail::fmha_page_tile_d128_prepared_bases_v<Problem, Geometry> &&
                !Problem::kHasLogitsSoftCap);
    }

    // Wave-uniform ballot O-rescale skip on D128 M128/M256 prepared-bases page tiles (exact
    // delta == 0 only, keeping old_max == -inf rows unskipped). Strictly disabled on D64 so its
    // single-basic-block softmax keeps K-TDM hoisting and stays within the 336-VGPR Occ=3 budget.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseRescaleSkip()
    {
        return detail::fmha_page_tile_d128_prepared_bases_v<Problem, Geometry> &&
               (Geometry::kM == 128 || Geometry::kM == 256) && !Problem::kHasLogitsSoftCap;
    }

    // Self-contained batch-prefill row maxima on two-wide score pairs (preventing the clang 24 SLP
    // vectorizer from pairing separate row halves across score PHIs): D64 P>=64 tiles (other than
    // tight_unmasked_linear_p128_d64_m128) and prepared-bases D128 tiles merge both MSBs of each
    // 16-row WMMA group locally before a single PermuteLaneX16; all other page tiles reduce each
    // MSB via PairLocalMax.
    template <typename Problem, typename ScoreTensor, typename RowTensor>
    CK_TILE_DEVICE static void RunSplitSoftmaxPart01(ScoreTensor& score,
                                                     RowTensor& row_max,
                                                     float log2e_scale,
                                                     float& delta_m0,
                                                     float& delta_m1,
                                                     bool& need_rescale_m0,
                                                     bool& need_rescale_m1)
    {
        using Softmax               = typename Base::ScoreSoftmax;
        using Mapping               = typename Softmax::Mapping;
        constexpr index_t kNumMIter = Mapping::kNumMIter;
        static_assert(kNumMIter == 1 || kNumMIter == 2);
        static_assert(ScoreTensor::get_thread_buffer_size() == Mapping::kThreadBufferSize);
        static_assert(RowTensor::get_thread_buffer_size() == kNumMIter);
        constexpr bool kValidateMax = ValidateRowMax<Problem>();

        if constexpr(!UseMergedRowMax<Problem>())
        {
            const float old_max_m0 = row_max.get_thread_buffer()[number<0>{}];
            const auto p1_m0 =
                Softmax::template RunPart1<kValidateMax>(PairLocalMax<0>(score, old_max_m0),
                                                         PairLocalMax<1>(score, old_max_m0),
                                                         old_max_m0 * log2e_scale,
                                                         log2e_scale);
            row_max.get_thread_buffer()[number<0>{}] = p1_m0.row_max;
            delta_m0                                 = p1_m0.delta;
            need_rescale_m0                          = true;
            if constexpr(kNumMIter == 1)
            {
                delta_m1        = 0.0f;
                need_rescale_m1 = false;
            }
            else
            {
                const float old_max_m1 = row_max.get_thread_buffer()[number<1>{}];
                const auto p1_m1 =
                    Softmax::template RunPart1<kValidateMax>(PairLocalMax<2>(score, old_max_m1),
                                                             PairLocalMax<3>(score, old_max_m1),
                                                             old_max_m1 * log2e_scale,
                                                             log2e_scale);
                row_max.get_thread_buffer()[number<1>{}] = p1_m1.row_max;
                delta_m1                                 = p1_m1.delta;
                need_rescale_m1                          = true;
            }
        }
        else
        {
            const float old_max_m0 = row_max.get_thread_buffer()[number<0>{}];
            const float new_max_m0 = MergedRowMax<0, 1>(score, old_max_m0);
            const float exp_max_m0 =
                kValidateMax && new_max_m0 <= -numeric<float>::infinity() ? 0.0f : new_max_m0;
            row_max.get_thread_buffer()[number<0>{}] = new_max_m0;
            if constexpr(UseRescaleSkip<Problem>())
            {
                // Skip rescaling only when old_max is finite and unchanged (scale == exp2(0) == 1);
                // initial or all-masked rows (old_max == -inf) keep need_rescale true so o_acc is
                // scaled by exp2(-inf) == 0 without assuming o_acc was already zero.
                const bool same_m0 =
                    (new_max_m0 <= old_max_m0) && (old_max_m0 > -numeric<float>::infinity());
                need_rescale_m0 = !same_m0;
                delta_m0        = same_m0
                                      ? 0.0f
                                      : __builtin_fmaf(-exp_max_m0, log2e_scale, old_max_m0 * log2e_scale);
            }
            else
            {
                need_rescale_m0 = true;
                delta_m0 = __builtin_fmaf(-exp_max_m0, log2e_scale, old_max_m0 * log2e_scale);
            }
            if constexpr(kNumMIter == 1)
            {
                delta_m1        = 0.0f;
                need_rescale_m1 = false;
            }
            else
            {
                const float old_max_m1 = row_max.get_thread_buffer()[number<1>{}];
                const float new_max_m1 = MergedRowMax<2, 3>(score, old_max_m1);
                const float exp_max_m1 =
                    kValidateMax && new_max_m1 <= -numeric<float>::infinity() ? 0.0f : new_max_m1;
                row_max.get_thread_buffer()[number<1>{}] = new_max_m1;
                if constexpr(UseRescaleSkip<Problem>())
                {
                    const bool same_m1 =
                        (new_max_m1 <= old_max_m1) && (old_max_m1 > -numeric<float>::infinity());
                    need_rescale_m1 = !same_m1;
                    delta_m1 =
                        same_m1
                            ? 0.0f
                            : __builtin_fmaf(-exp_max_m1, log2e_scale, old_max_m1 * log2e_scale);
                }
                else
                {
                    need_rescale_m1 = true;
                    delta_m1 = __builtin_fmaf(-exp_max_m1, log2e_scale, old_max_m1 * log2e_scale);
                }
            }
        }
    }

    template <index_t Msb, typename ScoreTensor>
    CK_TILE_DEVICE static auto MsbPairMax(const ScoreTensor& score)
    {
        using Mapping = typename Base::ScoreSoftmax::Mapping;
        array<typename Mapping::Pair, Mapping::kPairsPerMsb> pairs{};
        static_for<0, Mapping::kPairsPerMsb, 1>{}(
            [&](auto p) { pairs(p) = Mapping::template LoadPair<Msb, decltype(p)::value>(score); });
        return PairTreeMax(pairs);
    }

    template <index_t Msb, typename ScoreTensor>
    CK_TILE_DEVICE static float PairLocalMax(const ScoreTensor& score, float old_max)
    {
        using Softmax        = typename Base::ScoreSoftmax;
        const auto pair_max  = MsbPairMax<Msb>(score);
        const float lane_max = Softmax::Max2(pair_max[0], pair_max[1]);
        return Softmax::Max3(lane_max, Softmax::PermuteLaneX16(lane_max), old_max);
    }

    template <index_t Msb0, index_t Msb1, typename ScoreTensor>
    CK_TILE_DEVICE static float MergedRowMax(const ScoreTensor& score, float old_max)
    {
        using Softmax = typename Base::ScoreSoftmax;
        using Mapping = typename Softmax::Mapping;
        array<typename Mapping::Pair, 2 * Mapping::kPairsPerMsb> pairs{};
        static_for<0, Mapping::kPairsPerMsb, 1>{}([&](auto p) {
            constexpr index_t idx = decltype(p)::value;
            pairs(number<idx>{})  = Mapping::template LoadPair<Msb0, idx>(score);
            pairs(number<Mapping::kPairsPerMsb + idx>{}) =
                Mapping::template LoadPair<Msb1, idx>(score);
        });
        const auto pair_max  = PairTreeMax(pairs);
        const float lane_max = Softmax::Max2(pair_max[0], pair_max[1]);
        return Softmax::Max3(lane_max, Softmax::PermuteLaneX16(lane_max), old_max);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseBatchedSoftmaxExp()
    {
        return Geometry::kHeadDimQK == 64 && Problem::kPageBlockSize >= 64 &&
               !Problem::kHasLogitsSoftCap &&
               !detail::fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v<Problem, Geometry>;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseDeferCrossLaneSum()
    {
        // Keep deferred cross-lane row-sum reduction on D64 only: on D128 M128 page tiles,
        // removing Part2's ds_bpermute boundary lets clang 24 overlap Part2 and MakePForGemm1
        // live ranges (+51 VGPRs, 472 -> 523 on ROCm 10.2 and 498 -> 518 on ROCm 10.3), dropping
        // occupancy from 2 -> 1. 8-wave D128 M256 3-slot materializes (m, l, p_out) explicitly
        // after Part2 (matching PR #17530), so deferring cross-lane sum is spill-free there.
        return (Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                UseBatchedSoftmaxExp<Problem>()) ||
               UseM256ThreeSlot<Problem>();
    }

    template <typename Problem, index_t Ordinal, typename Fragments>
    CK_TILE_DEVICE static void RescaleOutputFragmentWithSkip(Fragments& output,
                                                             float scale_m0,
                                                             float scale_m1,
                                                             [[maybe_unused]] bool need_rescale_m0,
                                                             [[maybe_unused]] bool need_rescale_m1)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        if constexpr(UseRescaleSkip<Problem>())
        {
            using OutputFragments       = typename Base::OutputFragments;
            constexpr index_t kNumFrags = OutputFragments::kNumFragments;
            constexpr index_t kM0Frags  = 2 * OutputFragments::kNumN;
            if constexpr(Ordinal == 0)
            {
                if(__builtin_amdgcn_ballot_w32(need_rescale_m0) != 0u)
                {
                    static_for<0, kM0Frags, 1>{}([&](auto f_idx) {
                        Base::template RescaleOutputFragment<decltype(f_idx)::value>(
                            output, scale_m0, 1.0f);
                    });
                }
            }
            else if constexpr(Ordinal == kM0Frags && kM0Frags < kNumFrags)
            {
                if(__builtin_amdgcn_ballot_w32(need_rescale_m1) != 0u)
                {
                    static_for<kM0Frags, kNumFrags, 1>{}([&](auto f_idx) {
                        Base::template RescaleOutputFragment<decltype(f_idx)::value>(
                            output, 1.0f, scale_m1);
                    });
                }
            }
            return;
        }
#endif
        Base::template RescaleOutputFragment<Ordinal>(output, scale_m0, scale_m1);
    }

    template <typename Problem, typename ScoreTensor, typename RowTensor>
    CK_TILE_DEVICE static void RunSplitSoftmaxPart2AndGetScale(ScoreTensor& score,
                                                               const RowTensor& row_max,
                                                               RowTensor& row_sum,
                                                               float log2e_scale,
                                                               float delta_m0,
                                                               float delta_m1,
                                                               float& output_scale_m0,
                                                               float& output_scale_m1)
    {
        using Softmax               = typename Base::ScoreSoftmax;
        using Mapping               = typename Softmax::Mapping;
        constexpr index_t kNumMIter = Mapping::kNumMIter;
        static_assert(kNumMIter == 1 || kNumMIter == 2);
        static_assert(ScoreTensor::get_thread_buffer_size() == Mapping::kThreadBufferSize);
        static_assert(RowTensor::get_thread_buffer_size() == kNumMIter);

        constexpr bool kValidateMax   = ValidateRowMax<Problem>();
        constexpr bool kBatchedExp    = UseBatchedSoftmaxExp<Problem>();
        constexpr bool kDeferCrossSum = UseDeferCrossLaneSum<Problem>();
        const auto validated_max      = [](float value) {
            if constexpr(kValidateMax)
                return value <= -numeric<float>::infinity() ? 0.0f : value;
            else
                return value;
        };

        output_scale_m1 = 1.0f;
        if constexpr(kDeferCrossSum)
        {
            using Pair = typename Mapping::Pair;
            array<Pair, kNumMIter> local_sum_pairs;
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float max_val  = validated_max(row_max.get_thread_buffer()[number<kM>{}]);
                const Pair even_sum  = Softmax::template RunPart2LocalSumPair<2 * kM, kBatchedExp>(
                    score, max_val, log2e_scale);
                const Pair odd_sum =
                    Softmax::template RunPart2LocalSumPair<2 * kM + 1, kBatchedExp>(
                        score, max_val, log2e_scale);
                local_sum_pairs(m_iter) = Softmax::AddPair(even_sum, odd_sum);
            });
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float delta    = kM == 0 ? delta_m0 : delta_m1;
                const float old_sum  = row_sum.get_thread_buffer()[number<kM>{}];
                const float merged   = Softmax::HorizontalAdd(local_sum_pairs[m_iter]);
                row_sum.get_thread_buffer()[number<kM>{}] =
                    Softmax::UpdateRowSum(old_sum, merged, delta);
                if constexpr(kM == 0)
                    output_scale_m0 = Softmax::Exp2(delta_m0);
                else
                    output_scale_m1 = Softmax::Exp2(delta_m1);
            });
        }
        else
        {
            array<float, 2 * kNumMIter> local_sums;
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float max_val  = validated_max(row_max.get_thread_buffer()[number<kM>{}]);
                local_sums(2 * kM)   = Softmax::template RunPart2LocalSum<2 * kM, kBatchedExp>(
                    score, max_val, log2e_scale);
                local_sums(2 * kM + 1) =
                    Softmax::template RunPart2LocalSum<2 * kM + 1, kBatchedExp>(
                        score, max_val, log2e_scale);
            });
            static_for<0, kNumMIter, 1>{}([&](auto m_iter) {
                constexpr index_t kM = decltype(m_iter)::value;
                const float delta    = kM == 0 ? delta_m0 : delta_m1;
                const float old_sum  = row_sum.get_thread_buffer()[number<kM>{}];
                const float merged =
                    Softmax::MergeRowSum(local_sums[2 * kM], local_sums[2 * kM + 1]);
                row_sum.get_thread_buffer()[number<kM>{}] =
                    Softmax::UpdateRowSum(old_sum, merged, delta);
                if constexpr(kM == 0)
                    output_scale_m0 = Softmax::Exp2(delta_m0);
                else
                    output_scale_m1 = Softmax::Exp2(delta_m1);
            });
        }
    }

    template <typename Problem, typename RowTensor>
    CK_TILE_DEVICE static void FinalizeRowSum(RowTensor& row_sum)
    {
        if constexpr(UseDeferCrossLaneSum<Problem>())
        {
            using Softmax = typename Base::ScoreSoftmax;
            static_for<0, Geometry::kQkMIter, 1>{}([&](auto m_idx) {
                const float half_sum               = row_sum.get_thread_buffer()[m_idx];
                row_sum.get_thread_buffer()[m_idx] = half_sum + Softmax::PermuteLaneX16(half_sum);
            });
        }
    }

    // Softmax::Max2 on two-wide vectors: the maximum of the row max option, else the max.
    template <typename Pair>
    CK_TILE_DEVICE static Pair PairMax(const Pair& x, const Pair& y)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr(Base::Options::kRowMaxMaximum)
            return __builtin_elementwise_maximum(x, y);
#endif
        return __builtin_elementwise_maxnum(x, y);
    }

    // Max of N pairs by max3 levels, lane by lane.
    template <typename Pair, index_t N>
    CK_TILE_DEVICE static Pair PairTreeMax(const array<Pair, N>& v)
    {
        if constexpr(N == 1)
            return v[number<0>{}];
        else if constexpr(N == 2)
            return PairMax(v[number<0>{}], v[number<1>{}]);
        else
        {
            constexpr index_t kTriples = N / 3;
            constexpr index_t kRest    = N % 3;
            array<Pair, kTriples + kRest> next{};
            static_for<0, kTriples, 1>{}([&](auto i) {
                constexpr index_t k = 3 * decltype(i)::value;
                next(i) = PairMax(PairMax(v[number<k>{}], v[number<k + 1>{}]), v[number<k + 2>{}]);
            });
            static_for<0, kRest, 1>{}([&](auto i) {
                constexpr index_t k          = decltype(i)::value;
                next(number<kTriples + k>{}) = v[number<3 * kTriples + k>{}];
            });
            return PairTreeMax(next);
        }
    }

    // Steady-loop shape for D64/V64, N128, one page per wave slice (P >= 64), no sink and no bias.
    // It is used for every grid; the benefit is largest with one wave per SIMD (grids of at
    // most one workgroup per CU), where every scalar stall in the tile loop is on the critical
    // path. This configuration
    //  - uses the countdown loop (fewer long-lived scalars),
    //  - forms every LDS read base of a tile once, before the WMMA streams (PrepareTileBases), and
    //  - waits for the next K tile at the barrier in load_next_k, which publishes it before
    //    its first reader, the last PV stage, instead of a separate wait + barrier after QK.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseLeanD64Loop()
    {
        return Geometry::kHeadDimQK == 64 && Geometry::kDv == 64 &&
               (Geometry::kN == 64 || Geometry::kN == 128) && Problem::kPageBlockSize >= 64 &&
               !Problem::kHasSink && Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseCountdownLoop()
    {
        constexpr bool kUnmaskedD128Countdown =
            Geometry::kHeadDimQK == 128 && !Problem::FmhaMask::IsMasking && !Problem::kHasSink &&
            Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS;
        constexpr bool kCountdown = kUnmaskedD128Countdown || UseLeanD64Loop<Problem>();
        // The countdown loop keeps no tile index, which ALiBi and the sink tiles read.
        static_assert(!kCountdown ||
                      (!Problem::kHasSink && Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS));
        return kCountdown;
    }

    // Prepared-bases D128 P>=64 tiles fuse the mid-softmax next-K TDM wait into load_next_k's
    // existing LDS barrier (4 -> 3 barriers/iter): next-K is only read in PV's final stage, and
    // V0 loaded in softmax comes from the already-landed current-iteration V buffer.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool FuseNextKBarrier()
    {
        using PageTileTraits = FmhaBatchPrefillPageTileTraits<Problem::kPageBlockSize,
                                                              Geometry::kHeadDimQK,
                                                              Geometry::kWaves,
                                                              Geometry::kN>;
        return Base::template DeferTensorReady<Problem>() &&
               detail::fmha_page_tile_d128_prepared_bases_v<Problem, Geometry> &&
               !Problem::kHasLogitsSoftCap && PageTileTraits::kFragmentsPerWave == 1 &&
               PageTileTraits::kKPrefetchTensorCount == 1 &&
               PageTileTraits::kVPrefetchTensorCount == 1;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool DeferTensorReady()
    {
        return Base::template DeferTensorReady<Problem>();
    }

    // The lean D64 loop and fused-barrier D128 tiles wait for the K tile of the previous iteration
    // in load_next_k, after the softmax, instead of after QK or inside the softmax.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool WaitTensorReadyAtLoadNextK()
    {
        return (UseLeanD64Loop<Problem>() && !Base::template DeferTensorReady<Problem>()) ||
               FuseNextKBarrier<Problem>();
    }

    // Lean TDM issue (per-wave descriptor inputs derived once, see make_lean_issue_state): the D64
    // lean loop, and the vectorized P64 D128 tiles, which take only the issue path and keep the
    // D128 general loop.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseLeanTdmIssue()
    {
        return UseLeanD64Loop<Problem>() ||
               (detail::fmha_tdm_is_vectorized_kv<Problem>::value && Geometry::kHeadDimQK == 128 &&
                Geometry::kDv == 128 && Geometry::kN == 128 && Problem::kPageBlockSize == 64 &&
                !Problem::kHasSink && Problem::BiasEnum == BlockAttentionBiasEnum::NO_BIAS);
    }

    // Mask predicate of a score at (row, col). The unsigned forms make one unsigned compare per
    // element instead of three compares joined by SALU ORs of lane masks. The causal mask also
    // skips the row-validity test: rows at or past seqlen_q are never written out (the O view is
    // bounded by seqlen_q), so their scores may be masked arbitrarily; not for P16 D128, where it
    // raises SGPR spills (32 -> 75) and is ~0.5% slower overall.
    template <typename Problem, typename Mask>
    CK_TILE_DEVICE static bool IsMaskedOut(const Mask& mask, index_t row, index_t col)
    {
        constexpr bool kCausal = std::is_same_v<Mask, SimplifiedGenericAttentionMask<true>>;
        if constexpr(Problem::kHasSink)
            return mask.IsOutOfSinkBound(row, col);
        else if constexpr(kCausal &&
                          !(Problem::kPageBlockSize == 16 && Geometry::kHeadDimQK == 128))
            return mask.IsOutOfBoundUnsignedStoredRowNonNegKey(row, col);
        else if constexpr(kCausal && Base::kUseUnsignedCausalMask)
            return mask.IsOutOfBoundUnsigned(row, col);
        else
            return mask.IsOutOfBound(row, col);
    }

    // The tile's V and next-K read bases are formed once, ahead of every WMMA (PrepareTileBases):
    // the lean D64 loop, and the D128/V128 N128 tiles of pages of 64 tokens or more, without sink
    // or bias. Formed next to their first reads instead, each base is a VALU write between WMMAs
    // and the read that uses it must drain the WMMA pipe (s_wait_alu depctr_va_vdst(0)): six such
    // drains per KV tile in the D128 P64 vectorized loop, 3-5% of its time on small grids.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UsePreparedTileBases()
    {
        return UseLeanD64Loop<Problem>() ||
               detail::fmha_page_tile_d128_prepared_bases_v<Problem, Geometry>;
    }

    // LDS read bases of one tile: QK stage 0's next K access (formed by the pipeline), and with
    // UsePreparedTileBases the QK tail stage's V access 0 and the last PV stage's next-K access 0.
    struct TileBases
    {
        FmhaTdmPreparedKRead::Address qk_stage0{};
        FmhaTdmPreparedKRead::Address qk_v0{};
        FmhaTdmPreparedKRead::Address pv_k0{};
    };

    // Forms the policy's bases of the tile, called with qk_stage0 formed: with
    // UsePreparedTileBases, from the V read window and the next K tile (next_k_ptr), ahead of every
    // WMMA, and keeps each in a VGPR: otherwise the compiler recomputes them next to their first
    // read, where the VALU-write -> LDS-read wait must also drain the WMMA issued in between.
    template <typename Problem, typename KLdsView, typename KPointer, typename VWindow>
    CK_TILE_DEVICE static void PrepareTileBases(TileBases& bases,
                                                const KLdsView& k_lds_view,
                                                KPointer next_k_ptr,
                                                const VWindow& v_window)
    {
        if constexpr(UsePreparedTileBases<Problem>())
        {
            bases.qk_v0 = FmhaTdmPreparedKRead::Prepare<0>(v_window);
            auto pv_k_window =
                make_tile_window(k_lds_view,
                                 make_tuple(number<Geometry::kQkSuColumns>{},
                                            number<Problem::BlockFmhaShape::kQKHeaddim>{}),
                                 {0, 0},
                                 Base::template MakeKSuRegTileDistribution<Problem>());
            pv_k_window.set_bottom_tensor_view_data_ptr(next_k_ptr);
            bases.pv_k0 = FmhaTdmPreparedKRead::Prepare<0>(pv_k_window);
            asm volatile("" : "+v"(bases.qk_stage0.byte_address));
            asm volatile("" : "+v"(bases.qk_v0.byte_address));
            asm volatile("" : "+v"(bases.pv_k0.byte_address));
        }
    }

    // PV stage 0's V fragments (V0) are read in the softmax when the schedule's QK tail stage reads
    // nothing (FmhaBatchPrefillPageTileScheduleFor). They need no drain of the WMMA operand guard:
    // the softmax's first part (the row maxima, RunSplitSoftmaxPart01) reads the result of every QK
    // WMMA before LoadV0InSoftmax issues them, so every QK WMMA has completed and none can still
    // read a register the loads fill. The QK stage's RAW fence alone would not show it: it waits
    // for its own WMMA's result only.
    static constexpr bool kReadsV0InSoftmax =
        !kFmhaTdmSchedQkTailReads<typename Base::Schedule::LocalPlacement>;

    // V0, from the tile's prepared V base, at the start of the softmax's second part (after the row
    // maxima): its loads overlap the exponentials.
    template <typename Problem, typename VTensor, typename VWindow>
    CK_TILE_DEVICE static void
    LoadV0InSoftmax(VTensor& v_tile, const VWindow& v_window, const TileBases& bases)
    {
        static_assert(kReadsV0InSoftmax && UsePreparedTileBases<Problem>());
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, Geometry::kVStageLoadCount, 1>{}([&](auto access) {
            FmhaTdmAffineVRead::Load<decltype(access)::value, Base::kVPhysicalStride>(
                v_tile, v_window, bases.qk_v0);
        });
    }

    // P>=64 page ids in VGPR lanes (load_page_id_batch of the page-tile window: one vector load
    // per 32 tiles instead of one LDS publication per tile) for the tiles without sink tokens, KV
    // split or logits soft cap. Sink tiles are not contiguous; the two batch VGPRs made the
    // KV-split partial P64 D128 M128 tiles spill (their inline-asm operands fill the low 256 VGPRs)
    // and took the soft-cap linear P128 D128 M128 tiles past 512 VGPRs (one wave per SIMD).
    static constexpr index_t kPageTilePaddedQBytes =
        (Geometry::kHeadDimQK <= 128 &&
         (Geometry::kM == 256 || Geometry::kM == 128 || Geometry::kM == 64))
            ? (Geometry::kM * (Geometry::kHeadDimQK + 8) *
               static_cast<index_t>(sizeof(typename Geometry::QDataType)))
            : 0;

    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetPageMetadata()
    {
        return max(Base::GetLdsArenaSize(), Base::GetLdsOffsetV1() + kPageTilePaddedQBytes);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetLdsOffsetFlushScratch()
    {
        using Traits = FmhaBatchPrefillPageTileTraits<Problem::kPageBlockSize,
                                                      Geometry::kHeadDimQK,
                                                      Geometry::kWaves,
                                                      Geometry::kN>;
        return GetLdsOffsetPageMetadata() + Traits::kMetadataBytes;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetPageTileSmemSize()
    {
        if constexpr(kUseAsmD64M256N64Mainloop)
            return static_cast<index_t>(detail::bp_d64_m256n64_occ2_asm::kLdsTotalBytes);
        if constexpr(UseAsmD64M128N64Mainloop<Problem>())
            return static_cast<index_t>(
                detail::bp_d64_m128n64_occ4_asm::LdsConfig<
                    detail::fmha_tdm_is_vectorized_kv<Problem>::value>::kLdsTotalBytes);
        using Traits = FmhaBatchPrefillPageTileTraits<Problem::kPageBlockSize,
                                                      Geometry::kHeadDimQK,
                                                      Geometry::kWaves,
                                                      Geometry::kN>;
        return GetLdsOffsetPageMetadata() + Traits::kSidebandLdsBytes;
    }

    template <typename Problem>
    static constexpr bool kUsePaddedQ =
        Geometry::kHeadDimQK <= 128 &&
        (Geometry::kM == 256 || Geometry::kM == 128 || Geometry::kM == 64);

    template <typename Problem>
    using LdsPaddingConfigQ = std::conditional_t<
        kUsePaddedQ<Problem>,
        detail::
            LdsPaddingConfig<true, Geometry::kHeadDimQK * sizeof(typename Geometry::QDataType), 16>,
        typename Base::BasePolicy::template LdsPaddingConfigQ<Problem>>;

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQLdsBlockDescriptor()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched page-tile policy geometry does not match the problem");
        if constexpr(kUsePaddedQ<Problem>)
        {
            using Padding = LdsPaddingConfigQ<Problem>;
            constexpr auto desc =
                detail::make_qr_tdm_row_major_lds_descriptor<typename Problem::QDataType,
                                                             Geometry::kM,
                                                             Geometry::kHeadDimQK,
                                                             Padding,
                                                             detail::kQrTdmLdsAccessBytes>();
            static_assert(desc.get_element_space_size() * sizeof(typename Problem::QDataType) <=
                          2 * Base::kKFootprintBytes);
            return desc;
        }
        else
        {
            return Base::template MakeQLdsBlockDescriptor<Problem>();
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSizeQ()
    {
        return MakeQLdsBlockDescriptor<Problem>().get_element_space_size() *
               sizeof(typename Problem::QDataType);
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetLdsPaddingConfigQ()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched page-tile policy geometry does not match the problem");
        using Padding = detail::EncodedTdmPadding<LdsPaddingConfigQ<Problem>>;
        return make_tuple(number<Padding::kEnabled>{},
                          number<Padding::kPadAmount>{},
                          number<Padding::kPadInterval>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsWriteBlockDescriptor()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched page-tile policy geometry does not match the problem");
        if constexpr(detail::fmha_tdm_is_vectorized_kv<Problem>::value)
        {
            constexpr index_t kGroupRows =
                (Problem::kPageBlockSize == 16 || Base::kLdsRows == 64) ? 16 : 32;
            static_assert(Base::kLdsRows % kGroupRows == 0 && Base::kKValidWidth % 8 == 0);
            constexpr auto grouped =
                make_naive_tensor_descriptor(make_tuple(number<Base::kLdsRows / kGroupRows>{},
                                                        number<Base::kKValidWidth / 8>{},
                                                        number<kGroupRows>{},
                                                        number<8>{}),
                                             make_tuple(number<kGroupRows * Base::kKValidWidth>{},
                                                        number<kGroupRows * 8>{},
                                                        number<8>{},
                                                        number<1>{}),
                                             number<8>{},
                                             number<1>{});
            return transform_tensor_descriptor(
                grouped,
                make_tuple(make_merge_transform(make_tuple(number<Base::kLdsRows / kGroupRows>{},
                                                           number<kGroupRows>{})),
                           make_merge_transform(
                               make_tuple(number<Base::kKValidWidth / 8>{}, number<8>{}))),
                make_tuple(sequence<0, 2>{}, sequence<1, 3>{}),
                make_tuple(sequence<0>{}, sequence<1>{}));
        }
        else
        {
            return Base::template MakeKLdsWriteBlockDescriptor<Problem>();
        }
    }

    template <typename Problem, bool LoadOnce = true>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsBlockDescriptor()
    {
        static_assert(LoadOnce, "qr_tdm_sched requires a full-head K LDS descriptor");
        return MakeKLdsWriteBlockDescriptor<Problem>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsWriteBlockDescriptor()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched page-tile policy geometry does not match the problem");
        if constexpr(detail::fmha_tdm_is_vectorized_kv<Problem>::value)
        {
            static_assert(Base::kLdsRows % 8 == 0 && Base::kVLogicalWidth % 64 == 0);
            constexpr index_t kBlock       = 512 + 16;
            constexpr index_t kGroupStride = Base::kVLogicalWidth / 64 * kBlock;
            constexpr auto grouped         = make_naive_tensor_descriptor(
                make_tuple(number<Base::kLdsRows / 8>{},
                           number<8>{},
                           number<Base::kVLogicalWidth / 64>{},
                           number<64>{}),
                make_tuple(number<kGroupStride>{}, number<1>{}, number<kBlock>{}, number<8>{}),
                number<8>{},
                number<1>{});
            return transform_tensor_descriptor(
                grouped,
                make_tuple(
                    make_merge_transform(make_tuple(number<Base::kLdsRows / 8>{}, number<8>{})),
                    make_merge_transform(
                        make_tuple(number<Base::kVLogicalWidth / 64>{}, number<64>{}))),
                make_tuple(sequence<0, 1>{}, sequence<2, 3>{}),
                make_tuple(sequence<0>{}, sequence<1>{}));
        }
        else
        {
            return Base::template MakeVLdsWriteBlockDescriptor<Problem>();
        }
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsReadBlockDescriptor()
    {
        return MakeVLdsWriteBlockDescriptor<Problem>();
    }

    template <typename Problem, bool Xor = false>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsBlockDescriptor()
    {
        static_assert(!Xor, "page-tile TDM writer requires an affine V LDS descriptor");
        return MakeVLdsWriteBlockDescriptor<Problem>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetLdsPaddingConfigV()
    {
        static_assert(IsSupportedProblem<Problem>(),
                      "qr_tdm_sched page-tile policy geometry does not match the problem");
        if constexpr(detail::fmha_tdm_is_vectorized_kv<Problem>::value)
            return make_tuple(number<true>{}, number<7>{}, number<7>{}); // 32 B every 1 KB
        else
            return Base::template GetLdsPaddingConfigV<Problem>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UsePageIdBatch()
    {
        return Problem::kPageBlockSize >= 64 && !Problem::kHasSink &&
               !detail::fmha_tdm_is_split_partial_v<Problem> && !Problem::kHasLogitsSoftCap;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseCompactPageIdBatch()
    {
        return UsePageIdBatch<Problem>() &&
               !detail::fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v<Problem, Geometry>;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UsePrefetchedPrologueMetadata()
    {
        return !detail::fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v<Problem, Geometry>;
    }

    CK_TILE_DEVICE static void PinPrologueMetadata(long_index_t& query_start,
                                                   long_index_t& query_end,
                                                   int32_t& meta0,
                                                   int32_t& meta1)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)
        asm("" : "+s"(query_start), "+s"(query_end), "+s"(meta0), "+s"(meta1));
#else
        ignore = query_start;
        ignore = query_end;
        ignore = meta0;
        ignore = meta1;
#endif
    }

    CK_TILE_DEVICE static void PinTailKeyEnd(index_t& tail_k_end)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)
        asm("" : "+s"(tail_k_end));
#else
        ignore = tail_k_end;
#endif
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseConstantDeltaTailMask()
    {
        return UseLeanD64Loop<Problem>() && !Problem::kHasLogitsSoftCap;
    }

    template <typename ScoreValueType, typename ScoreTensor>
    CK_TILE_DEVICE static void
    MaskTailColumns(ScoreTensor& s_acc, index_t k_start, index_t physical_seqlen_k_end)
    {
        index_t tail_k_end = physical_seqlen_k_end;
        PinTailKeyEnd(tail_k_end);
        using SaccDistType      = typename ScoreTensor::StaticTileDistribution;
        constexpr auto s_spans  = ScoreTensor::get_distributed_spans();
        bool have_col0          = false;
        index_t lane_col0       = 0;
        index_t lane_valid_cols = 0;
        sweep_tile_span(s_spans[number<1>{}], [&](auto idx1) {
            bool have_col   = false;
            bool masked_col = false;
            sweep_tile_span(s_spans[number<0>{}], [&](auto idx0) {
                constexpr auto d_idx = make_tuple(idx0, idx1);
                if(!have_col0)
                {
                    lane_col0 = get_x_indices_from_distributed_indices(SaccDistType{}, d_idx)
                                    .at(number<1>{});
                    lane_valid_cols = (tail_k_end - k_start) - lane_col0;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)
                    asm("" : "+v"(lane_valid_cols));
#endif
                    have_col0 = true;
                }
                if(!have_col)
                {
                    const index_t col_delta =
                        get_x_indices_from_distributed_indices(SaccDistType{}, d_idx)
                            .at(number<1>{}) -
                        lane_col0;
                    masked_col = (lane_valid_cols <= col_delta);
                    have_col   = true;
                }
                if(masked_col)
                    s_acc(d_idx) = -numeric<ScoreValueType>::infinity();
            });
        });
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseAsyncLdsOStore()
    {
        return !detail::fmha_tdm_is_split_partial_v<Problem> &&
               sizeof(typename Problem::ODataType) == 2 &&
               sizeof(typename Problem::KDataType) == 2 &&
               !detail::fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v<Problem, Geometry>;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UsePvOperandAKeep()
    {
        return Base::kWmmaOperandGuard && !Base::kGuardWaits && Geometry::kHeadDimQK == 64 &&
               Problem::kPageBlockSize >= 64 && Geometry::kN == 128 &&
               !Problem::kHasLogitsSoftCap &&
               !detail::fmha_page_tile_tight_unmasked_linear_p128_d64_m128_v<Problem, Geometry>;
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseMaterializePvOperandA()
    {
        return UsePvOperandAKeep<Problem>() && Geometry::kM != 256;
    }

    template <typename Problem, typename PTile, typename RowTensor>
    CK_TILE_DEVICE static void MaterializePvInputs(PTile& p_tile, RowTensor& m, RowTensor& l)
    {
        if constexpr(UseDeferCrossLaneSum<Problem>())
        {
            MaterializeFragment(m.get_thread_buffer());
            MaterializeFragment(l.get_thread_buffer());
        }
        MaterializeFragment(p_tile.get_thread_buffer());
    }

    template <typename Problem, typename WarpTensor>
    CK_TILE_DEVICE static void KeepPvOperandALive(const WarpTensor& p_warp)
    {
        if constexpr(UseMaterializePvOperandA<Problem>())
            Base::KeepOperandLive(p_warp);
        else
            KeepPvPHalfLive(p_warp);
    }

    template <typename Buffer>
    CK_TILE_DEVICE static void MaterializeFragment(Buffer& buffer)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)
        static_assert(sizeof(Buffer) % 4 == 0);
        constexpr index_t kDwords = sizeof(Buffer) / 4;
        using Elem                = remove_cvref_t<decltype(buffer[number<0>{}])>;
        if constexpr(sizeof(Elem) == 2 && kDwords % 16 == 0)
        {
            using Pair = ext_vector_t<Elem, 2>;
            static_for<0, kDwords, 16>{}([&](auto base) {
                constexpr index_t b = decltype(base)::value;
                Pair p0             = buffer.template get_as<Pair>(number<b + 0>{});
                Pair p1             = buffer.template get_as<Pair>(number<b + 1>{});
                Pair p2             = buffer.template get_as<Pair>(number<b + 2>{});
                Pair p3             = buffer.template get_as<Pair>(number<b + 3>{});
                Pair p4             = buffer.template get_as<Pair>(number<b + 4>{});
                Pair p5             = buffer.template get_as<Pair>(number<b + 5>{});
                Pair p6             = buffer.template get_as<Pair>(number<b + 6>{});
                Pair p7             = buffer.template get_as<Pair>(number<b + 7>{});
                Pair p8             = buffer.template get_as<Pair>(number<b + 8>{});
                Pair p9             = buffer.template get_as<Pair>(number<b + 9>{});
                Pair p10            = buffer.template get_as<Pair>(number<b + 10>{});
                Pair p11            = buffer.template get_as<Pair>(number<b + 11>{});
                Pair p12            = buffer.template get_as<Pair>(number<b + 12>{});
                Pair p13            = buffer.template get_as<Pair>(number<b + 13>{});
                Pair p14            = buffer.template get_as<Pair>(number<b + 14>{});
                Pair p15            = buffer.template get_as<Pair>(number<b + 15>{});
                asm volatile(""
                             : "+v"(p0),
                               "+v"(p1),
                               "+v"(p2),
                               "+v"(p3),
                               "+v"(p4),
                               "+v"(p5),
                               "+v"(p6),
                               "+v"(p7),
                               "+v"(p8),
                               "+v"(p9),
                               "+v"(p10),
                               "+v"(p11),
                               "+v"(p12),
                               "+v"(p13),
                               "+v"(p14),
                               "+v"(p15));
                buffer.template set_as<Pair>(number<b + 0>{}, p0);
                buffer.template set_as<Pair>(number<b + 1>{}, p1);
                buffer.template set_as<Pair>(number<b + 2>{}, p2);
                buffer.template set_as<Pair>(number<b + 3>{}, p3);
                buffer.template set_as<Pair>(number<b + 4>{}, p4);
                buffer.template set_as<Pair>(number<b + 5>{}, p5);
                buffer.template set_as<Pair>(number<b + 6>{}, p6);
                buffer.template set_as<Pair>(number<b + 7>{}, p7);
                buffer.template set_as<Pair>(number<b + 8>{}, p8);
                buffer.template set_as<Pair>(number<b + 9>{}, p9);
                buffer.template set_as<Pair>(number<b + 10>{}, p10);
                buffer.template set_as<Pair>(number<b + 11>{}, p11);
                buffer.template set_as<Pair>(number<b + 12>{}, p12);
                buffer.template set_as<Pair>(number<b + 13>{}, p13);
                buffer.template set_as<Pair>(number<b + 14>{}, p14);
                buffer.template set_as<Pair>(number<b + 15>{}, p15);
            });
        }
        else if constexpr(sizeof(Elem) == 2)
        {
            using Pair = ext_vector_t<Elem, 2>;
            static_for<0, kDwords, 1>{}([&](auto i) {
                Pair pair = buffer.template get_as<Pair>(i);
                asm volatile("" : "+v"(pair));
                buffer.template set_as<Pair>(i, pair);
            });
        }
        else if constexpr(kDwords == 2)
        {
            float d0 = buffer.template get_as<float>(number<0>{});
            float d1 = buffer.template get_as<float>(number<1>{});
            asm volatile("" : "+v"(d0), "+v"(d1));
            buffer.template set_as<float>(number<0>{}, d0);
            buffer.template set_as<float>(number<1>{}, d1);
        }
        else
        {
            static_for<0, kDwords, 1>{}([&](auto i) {
                float dword = buffer.template get_as<float>(i);
                asm volatile("" : "+v"(dword));
                buffer.template set_as<float>(i, dword);
            });
        }
#else
        ignore = buffer;
#endif
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UsePvPPingPong()
    {
        return !UsePvOperandAKeep<Problem>() && Base::kWmmaOperandGuard && !Base::kGuardWaits &&
               Geometry::kHeadDimQK == 64 && Geometry::kDv == 64 &&
               (Geometry::kM == 128 || Geometry::kM == 256) && Geometry::kN == 128 &&
               Geometry::kPvStageKIter == 1 && Geometry::kPvMIter == 2 &&
               Problem::kPageBlockSize >= 64 && !detail::fmha_tdm_is_split_partial_v<Problem> &&
               !Problem::kHasLogitsSoftCap;
    }

    template <typename WarpTensor>
    CK_TILE_DEVICE static void KeepPvPHalfLive(const WarpTensor& p_warp)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)
        const int32x4_t hi = p_warp.get_thread_buffer().template get_as<int32x4_t>(number<1>{});
        asm volatile("" : : "v"(hi));
#else
        ignore = p_warp;
#endif
    }

    // Masked tiles whose KV loop forms the mask's interior key-tile range once per query tile and
    // drops the split tail predicate (see the pipeline): the tiles without sink tokens, KV split or
    // logits soft cap. A KV-split partial's key range ends at the split's end, which the mask does
    // not cover; the soft-cap D128 M128 tiles spill VGPRs with these trims (their inline-asm
    // operands fill the low 256 VGPRs), and the P16 D128 ALiBi sink tiles spill more.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr bool UseMaskLoopTrims()
    {
        return !Problem::kHasSink && !detail::fmha_tdm_is_split_partial_v<Problem> &&
               !Problem::kHasLogitsSoftCap;
    }

    // QK stage with the tile's bases: the earlier stages read the next K tile from qk_stage0; with
    // UsePreparedTileBases the tail stage reads V from qk_v0.
    template <index_t Stage,
              typename Mode,
              typename BlockGemm,
              typename CBlockTensor,
              typename ABlockTensor,
              typename BBlockTensor,
              typename NextBBlockTensor,
              typename BTileWindow>
    CK_TILE_DEVICE static void RunQkStage(const BlockGemm& gemm,
                                          CBlockTensor& c_block_tensor,
                                          const ABlockTensor& a_block_tensor,
                                          const BBlockTensor& b_block_tensor,
                                          NextBBlockTensor& next_b_block_tensor,
                                          const BTileWindow& b_lds_window,
                                          const TileBases& bases)
    {
        using Problem = typename Mode::SelectedProblem;
        if constexpr(Stage < Geometry::kQkStages - 1)
        {
            const auto* k_base = UseCombinedPvQkKBase<Problem>() ? &bases.pv_k0 : &bases.qk_stage0;
            Base::template RunQkScheduledStage<Stage, Mode>(gemm,
                                                            c_block_tensor,
                                                            a_block_tensor,
                                                            b_block_tensor,
                                                            next_b_block_tensor,
                                                            b_lds_window,
                                                            k_base);
        }
        else if constexpr(UsePreparedTileBases<typename Mode::SelectedProblem>())
            Base::template RunQkScheduledStage<Stage, Mode>(gemm,
                                                            c_block_tensor,
                                                            a_block_tensor,
                                                            b_block_tensor,
                                                            next_b_block_tensor,
                                                            b_lds_window,
                                                            &bases.qk_v0,
                                                            bool_constant<true>{});
        else
            Base::template RunQkScheduledStage<Stage, Mode>(gemm,
                                                            c_block_tensor,
                                                            a_block_tensor,
                                                            b_block_tensor,
                                                            next_b_block_tensor,
                                                            b_lds_window);
    }

    // PV stage with the tile's bases. With UsePreparedTileBases, V stage s reads rows
    // [(s+1)*kK1, (s+2)*kK1) of the buffer the QK tail stage started on (the row offset folds into
    // the ds_load immediates), and the last stage reads the next K tile from pv_k0.
    template <index_t Stage,
              typename Mode,
              typename NextBBlockTensor,
              typename BTileWindow,
              typename WmmaEmitter,
              typename RescaleEmitter>
    CK_TILE_DEVICE static void RunPvStage(NextBBlockTensor& next_b_block_tensor,
                                          const BTileWindow& b_lds_window,
                                          WmmaEmitter& emit_wmma,
                                          RescaleEmitter& emit_rescale,
                                          const TileBases& bases)
    {
        using Problem = typename Mode::SelectedProblem;
        if constexpr(UsePreparedTileBases<Problem>())
        {
            using VDataType                    = remove_cvref_t<typename Problem::VDataType>;
            constexpr index_t kRow             = (Stage + 1) * Problem::BlockFmhaShape::kK1;
            FmhaTdmPreparedKRead::Address base = bases.pv_k0;
            if constexpr(Stage < Geometry::kPvStages - 1)
            {
                base = bases.qk_v0;
                if constexpr(detail::fmha_tdm_is_vectorized_kv<Problem>::value)
                {
                    // [rows/8][D][8] V tile: the row offset from the V LDS descriptor.
                    constexpr index_t kRowOffset =
                        MakeVLdsBlockDescriptor<Problem>().calculate_offset(
                            make_multi_index(kRow, 0));
                    base.byte_address += kRowOffset * sizeof(VDataType);
                }
                else
                    base.byte_address += kRow * Base::kVPhysicalStride * sizeof(VDataType);
            }
            Base::template RunPvScheduledStageWithWmma<Stage, Mode>(next_b_block_tensor,
                                                                    b_lds_window,
                                                                    emit_wmma,
                                                                    emit_rescale,
                                                                    &base,
                                                                    bool_constant<true>{});
        }
        else
            Base::template RunPvScheduledStageWithWmma<Stage, Mode>(
                next_b_block_tensor, b_lds_window, emit_wmma, emit_rescale);
    }
};

// QK column group of a page-tile problem: D64 M64 N128 tiles with K64 PV stages (block tile
// kK1 == 64) walk QK in 64-column groups as well; every other problem uses two WMMA column tiles.
template <typename Problem, typename Shape = remove_cvref_t<typename Problem::BlockFmhaShape>>
inline constexpr index_t kFmhaBatchPrefillPageTileQkSuColumnsFor =
    (Shape::kM0 == 64 && Shape::kN0 == 128 && Shape::kQKHeaddim == 64 && Shape::kN1 == 64 &&
     Shape::kK1 == 64)
        ? 64
        : kFmhaTdmSchedDefaultQkSuColumns<typename Shape::Gemm0WarpTile>;

template <typename Problem>
using FmhaBatchPrefillPageTileGeometryFor =
    FmhaTdmSchedGeometryFor<Problem, kFmhaBatchPrefillPageTileQkSuColumnsFor<Problem>>;

// Code-generation options per problem on gfx1250 (BF16/FP16 batch-prefill page tiles):
//  - vectorized KV: enables kWmmaOperandGuard on all problems; unsplit M128 takes kQkKOuter,
//    kKReadKMajor, kRowMaxMaximum and scalar row clamp 1; unsplit P128 D64 M64 takes kRowMaxMaximum
//    and scalar row clamp 2; every D64 M64 tile (KV-split partials included) keeps
//    kDrainLdsBeforeTdmIssue;
//  - linear KV: unsplit non-softcap non-spilling M128 (fmha_page_tile_linear_m128_tuned_v) mirrors
//    the M128 tuning above and enables kWmmaOperandGuard except on unmasked D64 at P != 128 where
//    compiler operand guards are active and KeepOperandLive would cross the 336-VGPR occupancy-3
//    boundary (fmha_page_tile_linear_m128_guarded_v || kFmhaBatchPrefillPageTileGuardWaits);
//    unsplit D64 M64 at P64/P128
//    (fmha_page_tile_linear_d64_m64_v) mirrors vectorized D64 M64 and enables kWmmaOperandGuard on
//    masked tiles (or whenever software guard waits are active); the remaining fallback linear
//    tiles (soft-cap, spilling D128 M128, and SplitPartial) omit KeepOperandLive when compiler
//    guards are active (COMPILER_GUARDS_WMMA_OPERANDS == 1) and enable both kWmmaOperandGuard and
//    explicit waits when COMPILER_GUARDS_WMMA_OPERANDS == 0; all linear tiles keep
//    kDrainLdsBeforeTdmIssue;
//  - software drains/fences (kFmhaBatchPrefillPageTileGuardWaitsFor): omitted only when the build
//    explicitly enables CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS, except on the
//    spilling D128 M128 class (fmha_page_tile_d128_m128_spills_v), where guarded instances
//    (vectorized KV across compilers, and linear KV when COMPILER_GUARDS_WMMA_OPERANDS == 0) retain
//    explicit drains because their spilled-operand reload schedule was validated with explicit
//    drains, and on linear soft-cap tiles (fmha_page_tile_linear_softcap_v), which omit
//    KeepOperandLive and retain WmmaFirstPlacement RAW fences (depctr_va_vdst(0)).
template <typename Problem, typename Geometry>
inline constexpr bool kFmhaBatchPrefillPageTileGuardWaitsFor =
    kFmhaBatchPrefillPageTileGuardWaits ||
    detail::fmha_page_tile_d128_m128_spills_v<Problem, Geometry> ||
    detail::fmha_page_tile_linear_softcap_v<Problem, Geometry>;

template <typename Problem, typename Geometry = FmhaBatchPrefillPageTileGeometryFor<Problem>>
using FmhaBatchPrefillPageTileOptionsFor = std::conditional_t<
    detail::fmha_page_tile_d128_m256_3slot_v<Problem, Geometry>,
    FmhaTdmSchedTuningOptions<false,
                              false,
                              true,
                              1,
                              kFmhaBatchPrefillPageTileGuardWaits,
                              !detail::fmha_tdm_is_vectorized_kv<Problem>::value ||
                                  kFmhaBatchPrefillPageTileGuardWaits,
                              kFmhaBatchPrefillPageTileGuardWaits>,
    std::conditional_t<
        !detail::fmha_tdm_is_vectorized_kv<Problem>::value,
        std::conditional_t<
            detail::fmha_page_tile_linear_m128_tuned_v<Problem, Geometry>,
            FmhaTdmSchedTuningOptions<
                true,
                true,
                true,
                1,
                detail::fmha_page_tile_linear_m128_guarded_v<Problem, Geometry> ||
                    kFmhaBatchPrefillPageTileGuardWaits,
                true,
                kFmhaBatchPrefillPageTileGuardWaitsFor<Problem, Geometry>>,
            std::conditional_t<
                detail::fmha_page_tile_linear_d64_m64_v<Problem, Geometry>,
                FmhaTdmSchedTuningOptions<
                    false,
                    false,
                    Problem::kPageBlockSize == 128,
                    Problem::kPageBlockSize == 128 ? 2 : 0,
                    Problem::FmhaMask::IsMasking || kFmhaBatchPrefillPageTileGuardWaits,
                    true,
                    kFmhaBatchPrefillPageTileGuardWaitsFor<Problem, Geometry>>,
                FmhaTdmSchedTuningOptions<
                    false,
                    false,
                    false,
                    0,
                    kFmhaBatchPrefillPageTileGuardWaits ||
                        detail::fmha_page_tile_linear_softcap_v<Problem, Geometry>,
                    true,
                    kFmhaBatchPrefillPageTileGuardWaitsFor<Problem, Geometry>>>>,
        std::conditional_t<
            !detail::fmha_tdm_is_split_partial_v<Problem> &&
                (Geometry::kM == 128 || Geometry::kM == 256),
            FmhaTdmSchedTuningOptions<true,
                                      true,
                                      true,
                                      1,
                                      true,
                                      kFmhaBatchPrefillPageTileGuardWaits,
                                      kFmhaBatchPrefillPageTileGuardWaitsFor<Problem, Geometry>>,
            std::conditional_t<!detail::fmha_tdm_is_split_partial_v<Problem> &&
                                   Geometry::kM == 64 && Geometry::kHeadDimQK == 64 &&
                                   Problem::kPageBlockSize == 128,
                               FmhaTdmSchedTuningOptions<
                                   false,
                                   false,
                                   true,
                                   2,
                                   true,
                                   true,
                                   kFmhaBatchPrefillPageTileGuardWaitsFor<Problem, Geometry>>,
                               FmhaTdmSchedTuningOptions<
                                   false,
                                   false,
                                   false,
                                   0,
                                   true,
                                   Geometry::kM == 64 && Geometry::kHeadDimQK == 64,
                                   kFmhaBatchPrefillPageTileGuardWaitsFor<Problem, Geometry>>>>>>;

template <typename BaseTuning, typename Options_, index_t BlockPerCu_ = 1>
struct FmhaBatchPrefillPageTileTuning : BaseTuning
{
    static constexpr index_t kBlockPerCu = BlockPerCu_;
    using Options                        = Options_;
};

// Reads of the guarded D64/V64 M128 N128 page tiles: each stage's eight K or V loads in two groups
// of four, the loads of WMMAs w .. w + 3 in the second half of WMMA w (w = 0, 4). The scheduled-TDM
// default pairs them behind every even WMMA (FmhaTdmSchedPairedD64N128ReadSchedule). The read
// after a WMMA waits for the WMMA's issue, so on latency-bound launches fewer, larger groups save
// about 2 % of a KV block. The stage tail waits hold for any placement of a stage's loads.
template <typename Geometry>
struct FmhaBatchPrefillPageTileQuadD64N128ReadSchedule
    : FmhaTdmSchedEvenlyInterleavedReadSchedule<Geometry>
{
    using Base = FmhaTdmSchedEvenlyInterleavedReadSchedule<Geometry>;
    using Kind = FmhaTdmSchedLoadKind;
    static_assert(Geometry::kKSuLoadCount == 8 && Geometry::kVStageLoadCount == 8 &&
                  Base::kQkWmmasPerStage == 8 && Base::kPvWmmasPerStage == 8);

    template <index_t Stage, index_t Wmma, bool SecondHalf, typename Visitor>
    CK_TILE_HOST_DEVICE static constexpr void VisitQkRowHalf(Visitor&& visitor)
    {
        static_assert(Wmma >= 0 && Wmma < Base::kQkWmmasPerStage);
        constexpr auto kind = Stage == Base::kNumQkStages - 1 ? Kind::VRead : Kind::KRead;
        if constexpr(SecondHalf && Wmma % 4 == 0)
            static_for<Wmma, Wmma + 4, 1>{}(
                [&](auto access) { visitor(std::integral_constant<Kind, kind>{}, access); });
    }

    template <index_t Stage, index_t Wmma, bool SecondHalf, typename Visitor>
    CK_TILE_HOST_DEVICE static constexpr void VisitPvRowHalf(Visitor&& visitor)
    {
        static_assert(Wmma >= 0 && Wmma < Base::kPvWmmasPerStage);
        constexpr auto kind = Stage == Base::kNumPvStages - 1 ? Kind::KRead : Kind::VRead;
        if constexpr(SecondHalf && Wmma % 4 == 0)
            static_for<Wmma, Wmma + 4, 1>{}(
                [&](auto access) { visitor(std::integral_constant<Kind, kind>{}, access); });
    }
};

// Grouped-drain placement of the page tile: FmhaTdmSchedGroupedDrainPlacement with a Drain point,
// the full drain, where that placement has its KeepPending point (after the RAW fence of a QK
// stage's last row). The fence waits for the last WMMA's result only. Under the hazard note's
// model (WMMAs do not retire in issue order) it does not prove that the earlier pairs of the group
// have read their K slices, which the reads after it may refill; the drain does, so the guard
// does not depend on the waits the compiler adds under expert scheduling. The pairs kept to that
// point are KeepPending's (those since the previous drain), or the drain's own where the row is a
// drain row too. Everything else is the shared placement's. The page-tile policy selects it for
// every guarded problem except the spilling D128 M128 tiles (fmha_page_tile_d128_m128_spills_v),
// whose stage-end release keeps relying on the waits that expert scheduling adds.
template <typename Geometry>
using FmhaBatchPrefillPageTileReadScheduleFor =
    std::conditional_t<(Geometry::kM == 128 || Geometry::kM == 256) && Geometry::kN == 128 &&
                           Geometry::kHeadDimQK == 64 && Geometry::kDv == 64,
                       FmhaTdmSchedPairedD64N128ReadSchedule<Geometry>,
                       FmhaTdmSchedScheduleFor<Geometry>>;

template <typename Geometry>
using FmhaBatchPrefillPageTileDefaultScheduleFor =
    FmhaTdmSchedSequentialTileSchedule<std::conditional_t<
        Geometry::kM == 128 && Geometry::kHeadDimQK == 64 && Geometry::kN == 64,
        FmhaTdmSchedReadFirstPlacement<FmhaBatchPrefillPageTileReadScheduleFor<Geometry>>,
        FmhaTdmSchedWmmaFirstPlacement<FmhaBatchPrefillPageTileReadScheduleFor<Geometry>>>>;

template <typename Geometry_,
          index_t QkGroup_        = 4,
          index_t PvGroup_        = 4,
          bool QkTailReads_       = true,
          typename ReadPlacement_ = FmhaBatchPrefillPageTileReadScheduleFor<Geometry_>>
struct FmhaBatchPrefillPageTileGroupedDrainPlacement
    : FmhaTdmSchedGroupedDrainPlacement<Geometry_, QkGroup_, PvGroup_, QkTailReads_, ReadPlacement_>
{
    using Base  = FmhaTdmSchedGroupedDrainPlacement<Geometry_,
                                                    QkGroup_,
                                                    PvGroup_,
                                                    QkTailReads_,
                                                    ReadPlacement_>;
    using Point = typename Base::Point;
    using Kind  = typename Base::Kind;
    template <Point P>
    using At = std::integral_constant<Point, P>;

    // The QK rows that end with a full drain in place of the shared placement's KeepPending point.
    CK_TILE_HOST_DEVICE static constexpr bool QkStageEndDrain(index_t r)
    {
        return Base::kQkGroup > 1 && r == Base::kQkWmmasPerStage - 1;
    }
    CK_TILE_HOST_DEVICE static constexpr FmhaTdmSchedRowRange QkKeptPairs(index_t r, bool drain)
    {
        return QkStageEndDrain(r) ? Base::QkKeptPairs(r, Base::QkDrainRow(r))
                                  : Base::QkKeptPairs(r, drain);
    }

    // Base::RunQkRow with one Drain point at a stage's last row (no KeepPending point).
    template <typename Mode,
              index_t Stage,
              index_t Wmma,
              typename WmmaEmitter,
              typename ReadEmitter,
              typename FenceEmitter>
    CK_TILE_HOST_DEVICE static constexpr void
    RunQkRow(WmmaEmitter& emit_wmma, ReadEmitter& emit_read, FenceEmitter& emit_fence)
    {
        emit_wmma(number<Stage>{}, number<Wmma>{});
        emit_fence(number<Stage>{}, number<Wmma>{}, At<Point::AfterWmma>{});
        if constexpr(Base::kQkTailReads || Stage != Base::kNumQkStages - 1)
        {
            if constexpr(Base::QkDrainRow(Wmma) || QkStageEndDrain(Wmma))
                emit_fence(number<Stage>{}, number<Wmma>{}, At<Point::Drain>{});
            if constexpr(Wmma % Base::kQkMIter == 0 && Wmma > 0)
                QkReads<Stage, Wmma - 1>(emit_read, emit_fence);
            if constexpr(Wmma % Base::kQkMIter != Base::kQkMIter - 1 ||
                         Wmma == Base::kQkWmmasPerStage - 1)
                QkReads<Stage, Wmma>(emit_read, emit_fence);
        }
        emit_fence(number<Stage>{}, number<Wmma>{}, At<Point::AfterTokens>{});
    }

    private:
    // Base::QkReads (private there).
    template <index_t Stage, index_t Row, typename ReadEmitter, typename FenceEmitter>
    CK_TILE_HOST_DEVICE static constexpr void QkReads(ReadEmitter& emit_read,
                                                      FenceEmitter& emit_fence)
    {
        auto read = [&](auto kind, auto access) {
            if constexpr(decltype(kind)::value != Kind::IgnoredLegacy)
                emit_read(kind, access);
        };
        Base::ReadPlacement::template VisitQkRowHalf<Stage, Row, false>(read);
        emit_fence(number<Stage>{}, number<Row>{}, At<Point::BetweenTokenHalves>{});
        Base::ReadPlacement::template VisitQkRowHalf<Stage, Row, true>(read);
    }
};

// The shared placement traits for the page-tile placement: a grouped-drain placement, whose QK
// tail stage reads PV stage 0's V unless QkTailReads is false.
template <typename Geometry,
          index_t QkGroup,
          index_t PvGroup,
          bool QkTailReads,
          typename ReadPlacement>
inline constexpr bool
    kIsFmhaTdmSchedGroupedDrain<FmhaBatchPrefillPageTileGroupedDrainPlacement<Geometry,
                                                                              QkGroup,
                                                                              PvGroup,
                                                                              QkTailReads,
                                                                              ReadPlacement>> =
        true;
template <typename Geometry,
          index_t QkGroup,
          index_t PvGroup,
          bool QkTailReads,
          typename ReadPlacement>
inline constexpr bool
    kFmhaTdmSchedQkTailReads<FmhaBatchPrefillPageTileGroupedDrainPlacement<Geometry,
                                                                           QkGroup,
                                                                           PvGroup,
                                                                           QkTailReads,
                                                                           ReadPlacement>> =
        QkTailReads;

// Grouped drains of a guarded page-tile problem. The D128 tiles with prepared tile bases read PV
// stage 0's V in the softmax, so their QK tail stage refills nothing and one drain covers a whole
// stage (D128 P64: 20 instead of 27 full drains per KV tile). With V0 read in the QK tail stage it
// stays alive across that stage and the softmax, and whole-stage groups spill it (32 VGPRs): the
// kept operands take the low 256 registers. The D64 M128 tiles read in groups of four. The spilling
// D128 M128 tiles keep the shared placement (fmha_page_tile_d128_m128_spills_v), the P16
// elementwise-bias ones in groups of two (fmha_page_tile_d128_p16_bias_pair_drains_v).
template <typename Problem, typename Geometry = FmhaBatchPrefillPageTileGeometryFor<Problem>>
using FmhaBatchPrefillPageTileGroupedDrainFor = std::conditional_t<
    detail::fmha_page_tile_d128_prepared_bases_v<Problem, Geometry> && Geometry::kM == 256,
    FmhaBatchPrefillPageTileGroupedDrainPlacement<Geometry, 4, 4, true>,
    std::conditional_t<
        detail::fmha_page_tile_d128_prepared_bases_v<Problem, Geometry>,
        FmhaBatchPrefillPageTileGroupedDrainPlacement<
            Geometry,
            Geometry::kQkWmmasPerStage / Geometry::kQkMIter,
            Geometry::kPvWmmasPerStage - kFmhaTdmSchedPvLastMRow<Geometry>,
            false>,
        std::conditional_t<
            detail::fmha_page_tile_d64_quad_reads_v<Problem, Geometry>,
            FmhaBatchPrefillPageTileGroupedDrainPlacement<
                Geometry,
                4,
                4,
                true,
                FmhaBatchPrefillPageTileQuadD64N128ReadSchedule<Geometry>>,
            std::conditional_t<
                detail::fmha_page_tile_d128_m128_spills_v<Problem, Geometry>,
                std::conditional_t<
                    detail::fmha_page_tile_d128_p16_bias_pair_drains_v<Problem, Geometry>,
                    FmhaTdmSchedGroupedDrainPlacement<Geometry, 2, 2>,
                    FmhaTdmSchedGroupedDrainPlacement<Geometry>>,
                FmhaBatchPrefillPageTileGroupedDrainPlacement<Geometry>>>>>;

// Schedule of a page-tile problem: whenever FmhaBatchPrefillPageTileOptionsFor enables
// kWmmaOperandGuard (all vectorized-KV tiles, guarded linear-KV M128 / masked D64 M64 tiles, and
// all linear-KV tiles when COMPILER_GUARDS_WMMA_OPERANDS == 0), the WMMA-first rows run with
// grouped drains -- except linear soft-cap tiles, which retain WmmaFirstPlacement so kGuardWaits
// emits per-last-reader RAW fences without pinning KeepOperandLive slices alongside tanh inline-asm
// operands in v0-v255.
template <typename Problem, typename Geometry = FmhaBatchPrefillPageTileGeometryFor<Problem>>
using FmhaBatchPrefillPageTileScheduleFor = std::conditional_t<
    FmhaBatchPrefillPageTileOptionsFor<Problem>::kWmmaOperandGuard &&
        !detail::fmha_page_tile_d64_m256_n64_asm_v<Geometry> &&
        !detail::fmha_page_tile_d128_m256_3slot_v<Problem, Geometry> &&
        !(!detail::fmha_tdm_is_vectorized_kv<Problem>::value && Problem::kHasLogitsSoftCap) &&
        std::is_same_v<
            typename FmhaBatchPrefillPageTileDefaultScheduleFor<Geometry>::LocalPlacement,
            FmhaTdmSchedWmmaFirstPlacement<FmhaBatchPrefillPageTileReadScheduleFor<Geometry>>>,
    FmhaTdmSchedSequentialTileSchedule<FmhaBatchPrefillPageTileGroupedDrainFor<Problem, Geometry>>,
    FmhaBatchPrefillPageTileDefaultScheduleFor<Geometry>>;

template <typename Problem>
using FmhaBatchPrefillPageTilePolicyFor = BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTilePolicy<
    FmhaBatchPrefillPageTileGeometryFor<Problem>,
    FmhaBatchPrefillPageTileTuning<
        FmhaTdmSchedDefaultTuning<FmhaBatchPrefillPageTileGeometryFor<Problem>>,
        FmhaBatchPrefillPageTileOptionsFor<Problem>,
        (FmhaBatchPrefillPageTileGeometryFor<Problem>::kHeadDimQK == 64 &&
         FmhaBatchPrefillPageTileGeometryFor<Problem>::kM == 128 &&
         FmhaBatchPrefillPageTileGeometryFor<Problem>::kN == 64)
            ? 4
        : detail::fmha_page_tile_d64_m256_n64_asm_v<FmhaBatchPrefillPageTileGeometryFor<Problem>>
            ? 2
            : 1>,
    FmhaBatchPrefillPageTileScheduleFor<Problem>>;

} // namespace ck_tile
