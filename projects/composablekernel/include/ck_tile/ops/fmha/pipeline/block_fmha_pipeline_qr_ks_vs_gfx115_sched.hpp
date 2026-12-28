// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/block/block_attention_quant_scale_enum.hpp"
#include "ck_tile/ops/fmha/block/block_dropout.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "ck_tile/ops/fmha/detail/fmha_gfx115_sched_primitives.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_gfx115_sched_policy.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ck_tile {

// Hand-scheduled Wave32 RDNA3.5 (gfx115) FMHA forward pipeline for D=256 and D=512:
//   - D=256: BM=64, BN=64, BK_K=64, BK_V=32, 8 warps (4M x 2D, 256 threads), 16 KiB XOR-swizzled
//     unioned LDS (occupancy hint 4: 4 waves/SIMD on gfx1150/1152/1153 with a
//     256-VGPR/wave budget; gfx1151's larger VGPR file can co-reside more), two-round
//     partial-QK exchange, L0-cached Q streaming (32 KiB Q/WG fits in CU L0), 0 B scratch spill.
//   - D=512: BM=128, BN=64, BK_K=64 (double-buffered padded LDS), BK_V=32 (transposed padded LDS),
//     16 warps (8M x 2D, 512 threads), 64 KiB unioned LDS (1 WG/WGP = 4 waves/SIMD,
//     kBlockPerCu=1), single-round 128-bit partial-QK exchange.
//   - LDS-only barriers via ck_tile::block_sync_lds() (no L0 cache invalidation), overlapped K/V
//     global prefetch, and explicit sched_group_barrier DS_READ / MFMA interleaving.
//
// Assumptions (checked via static_assert where statically observable):
//   - Wave32 gfx11 target (kWarpSize == 32) with 16x16x16 FP16/BF16 WMMA instructions.
//   - Homogeneous half_t or bf16_t types (Q == K == V == P == O) with exact head dimension
//     hdim_q == hdim_v in {256, 512} (!kPadHeadDimQ && !kPadHeadDimV) and 16-byte (8-element)
//     contiguous row alignment on Q, K, V, and O.
//   - Row-major V in memory (VLayout == RowMajor), passed as FmhaFwdKernel's !kUseTrLoad
//     transposed (hdim_v, seqlen_k) tensor view (unit-stride dim 0, stride_v along dim 1).
//   - StandardAttention variant with identity elementwise functors on Q, K, V, Bias, S_acc, and P.
//
// Unsupported features:
//   - Rejected by the pipeline's static_asserts / traits / tile selection (no instance is
//     generated): head-dim tail padding (hdim not in {256, 512}), column-major V, kUseTrLoad,
//     paged KV, split-KV, merged query head groups, attention bias / ALiBi, logits soft-cap,
//     dropout, quant scales, max-logits, and compile-time sink tokens.
//   - Excluded by codegen GFX115_SCHED_CONSTRAINT at dispatch time (runtime checks only):
//     sink pointer / sink size and <16-byte row alignment. D=256 calls failing the
//     output-alignment or sink predicates fall through to generic qr / qr_hpad, which use
//     scalar output stores. The generic gfx115 kernels still assume 16-byte Q/K/V
//     row alignment, so Q/K/V alignment is a shared precondition rather than one with a
//     safe fallback. D=512 has no fallback because qr_gfx115_sched is the only tile
//     owner for D=512.
template <typename Problem_, typename Policy_ = BlockFmhaPipelineQRKSVSGfx115SchedPolicy>
struct BlockFmhaPipelineQRKSVSGfx115Sched
{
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
    using BlockFmhaShape        = remove_cvref_t<typename Problem::BlockFmhaShape>;
    using VLayout               = remove_cvref_t<typename BlockFmhaShape::VLayout>;

    static constexpr bool kQLoadOnce = Policy::QLoadOnce;
    static_assert(!kQLoadOnce);

    static constexpr index_t kWarpSize  = get_warp_size();
    static constexpr index_t kNumWarps  = BlockFmhaShape::NumWarps;
    static constexpr index_t kBlockSize = kNumWarps * kWarpSize;
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(kWarpSize == 32, "qr_gfx115_sched requires Wave32");
#if !defined(__gfx11__)
    static_assert(sizeof(Problem_) == 0, "qr_gfx115_sched requires a gfx11 target");
#endif
#endif

    static constexpr index_t kM0           = BlockFmhaShape::kM0;
    static constexpr index_t kN0           = BlockFmhaShape::kN0;
    static constexpr index_t kK0           = BlockFmhaShape::kK0;
    static constexpr index_t kN1           = BlockFmhaShape::kN1;
    static constexpr index_t kK1           = BlockFmhaShape::kK1;
    static constexpr index_t kQKHeaddim    = BlockFmhaShape::kQKHeaddim;
    static constexpr index_t kSubQKHeaddim = BlockFmhaShape::kSubQKHeaddim;

    static_assert(kN0 == 64 && kK0 == 64 && kK1 == 32);
    static_assert((kM0 == 64 && kQKHeaddim == 256 && kN1 == 256 && kNumWarps == 8) ||
                  (kM0 == 128 && kQKHeaddim == 512 && kN1 == 512 && kNumWarps == 16));
    static_assert(std::is_same_v<QDataType, KDataType> && std::is_same_v<QDataType, VDataType> &&
                  std::is_same_v<QDataType, PDataType> && std::is_same_v<QDataType, ODataType>);
    static_assert(std::is_same_v<QDataType, half_t> || std::is_same_v<QDataType, bf16_t>);
    static_assert(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>);

    static constexpr bool kIsGroupMode      = Problem::kIsGroupMode;
    static constexpr bool kPadSeqLenQ       = Problem::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK       = Problem::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ      = Problem::kPadHeadDimQ;
    static constexpr bool kPadHeadDimV      = Problem::kPadHeadDimV;
    static constexpr bool kHasLogitsSoftCap = Problem::kHasLogitsSoftCap;
    static constexpr auto BiasEnum          = Problem::BiasEnum;
    static constexpr bool kStoreLSE         = Problem::kStoreLSE;
    static constexpr bool kHasDropout       = Problem::kHasDropout;
    static constexpr auto QScaleEnum        = Problem::QScaleEnum;
    static constexpr bool kHasSink          = Problem::kHasSink;

    static_assert(!kPadHeadDimQ && !kPadHeadDimV);
    static_assert(!kHasLogitsSoftCap && BiasEnum == BlockAttentionBiasEnum::NO_BIAS &&
                  !kHasDropout && QScaleEnum == BlockAttentionQuantScaleEnum::NO_SCALE &&
                  !kHasSink);
    static_assert(!Problem::kStoreMaxLogits && !Problem::kMergeNumHeadGroupsSeqLenQ);

    static constexpr index_t kBlockPerCu = kQKHeaddim == 512 ? Policy::kBlockPerCuD512
                                                              : Policy::kBlockPerCuD256;
    static_assert(kBlockPerCu > 0);

    static constexpr index_t kAlignmentQ       = Policy::template GetAlignmentQ<Problem>();
    static constexpr index_t kAlignmentK       = Policy::template GetAlignmentK<Problem>();
    static constexpr index_t kAlignmentV       = Policy::template GetAlignmentV<Problem>();
    static constexpr index_t kAlignmentO       = Policy::template GetAlignmentO<Problem>();
    static constexpr index_t kAlignmentBias    = Policy::template GetAlignmentBias<Problem>();
    static constexpr index_t kAlignmentRandVal = Policy::template GetAlignmentRandVal<Problem>();

    static constexpr const char* name = "qr_gfx115_sched";

    using Prim = detail::FmhaGfx115SchedPrimitives;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return Policy::template GetSmemSize<Problem>();
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename RandValDramBlockWindowTmp,
              typename LSEDramBlockWindowTmp,
              typename QElementFunction,
              typename KElementFunction,
              typename VElementFunction,
              typename BiasElementFunction,
              typename LSEElementFunction,
              typename SAccElementFunction,
              typename PComputeElementFunction,
              typename OAccElementFunction,
              typename PositionEncoding,
              typename AttentionVariantParams,
              typename BlockIndices,
              typename DropoutType>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const QElementFunction& q_element_func,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const KElementFunction& k_element_func,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const VElementFunction& v_element_func,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        const BiasElementFunction& bias_element_func,
                                        RandValDramBlockWindowTmp& randval_dram_block_window_tmp,
                                        LSEDramBlockWindowTmp& lse_dram_window_tmp,
                                        const LSEElementFunction& lse_element_func,
                                        const SAccElementFunction& s_acc_element_func,
                                        const PComputeElementFunction& p_compute_element_func,
                                        const OAccElementFunction& o_acc_element_func,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        const AttentionVariant& variant,
                                        const AttentionVariantParams& variant_params,
                                        const BlockIndices& block_indices,
                                        void* smem_ptr,
                                        DropoutType& dropout,
                                        const float sink_v = 0.0f) const
    {
        static_assert(std::is_same_v<QElementFunction, identity> &&
                          std::is_same_v<KElementFunction, identity> &&
                          std::is_same_v<VElementFunction, identity> &&
                          std::is_same_v<BiasElementFunction, identity> &&
                          std::is_same_v<SAccElementFunction, identity> &&
                          std::is_same_v<PComputeElementFunction, identity>,
                      "qr_gfx115_sched requires identity input/score elementwise functors");
        static_assert(std::is_same_v<AttentionVariant, StandardAttention> ||
                          std::is_same_v<AttentionVariant, ComposedAttention<0, false>> ||
                          std::is_same_v<AttentionVariant, ComposedAttention<0, true>>,
                      "qr_gfx115_sched supports un-capped standard attention variants only");
        static_assert(is_null_tile_window_v<BiasDramBlockWindowTmp> &&
                          is_null_tile_window_v<RandValDramBlockWindowTmp>,
                      "qr_gfx115_sched does not support bias or dropout randval windows");
        static_assert(QDramBlockWindowTmp::get_num_of_dimension() == 2 &&
                          KDramBlockWindowTmp::get_num_of_dimension() == 2 &&
                          VDramBlockWindowTmp::get_num_of_dimension() == 2,
                      "qr_gfx115_sched expects 2D Q, K, and V tile windows");

        constexpr auto kQSafeVec =
            QDramBlockWindowTmp::BottomTensorDesc::get_top_dimension_safe_vector_length_strides();
        constexpr auto kKSafeVec =
            KDramBlockWindowTmp::BottomTensorDesc::get_top_dimension_safe_vector_length_strides();
        constexpr auto kVSafeVec =
            VDramBlockWindowTmp::BottomTensorDesc::get_top_dimension_safe_vector_length_strides();
        static_assert(kQSafeVec.at(number<1>{})[1] == 1 && kQSafeVec.at(number<0>{})[1] >= 8 &&
                          kKSafeVec.at(number<1>{})[1] == 1 && kKSafeVec.at(number<0>{})[1] >= 8,
                      "qr_gfx115_sched requires 16-byte aligned Q/K views with unit-stride dim 1");
        static_assert(kVSafeVec.at(number<1>{})[0] == 1 && kVSafeVec.at(number<0>{})[0] >= 8,
                      "qr_gfx115_sched requires transposed (hdim_v, seqlen_k) V view with "
                      "16-byte aligned unit-stride dim 0");

        (void)q_element_func;
        (void)k_element_func;
        (void)v_element_func;
        (void)bias_dram_block_window_tmp;
        (void)bias_element_func;
        (void)randval_dram_block_window_tmp;
        (void)s_acc_element_func;
        (void)p_compute_element_func;
        (void)position_encoding;
        (void)variant;
        (void)variant_params;
        (void)block_indices;
        (void)dropout;
        (void)sink_v;

        constexpr int kD       = kQKHeaddim; // 256 or 512
        constexpr bool kIsD512 = (kD == 512);
        constexpr int kDHalf   = kD / 2;      // 128 or 256
        constexpr int kDTiles  = kDHalf / 16; // 8 or 16

        auto o_tile = make_static_distributed_tensor<OaccDataType>(
            Policy::template MakeOaccTileDistribution<Problem>());

        const auto& q_view  = q_dram_block_window_tmp.get_bottom_tensor_view();
        const auto& k_view  = k_dram_block_window_tmp.get_bottom_tensor_view();
        const auto& v_view  = v_dram_block_window_tmp.get_bottom_tensor_view();
        const auto q_origin = q_dram_block_window_tmp.get_window_origin();
        const auto k_origin = k_dram_block_window_tmp.get_window_origin();
        const auto v_origin = v_dram_block_window_tmp.get_window_origin();

        const int64_t stride_q = static_cast<int64_t>(
            q_view.get_tensor_descriptor().calculate_offset(make_multi_index(1, 0)));
        const int64_t stride_k = static_cast<int64_t>(
            k_view.get_tensor_descriptor().calculate_offset(make_multi_index(1, 0)));
        // Row-major V is transposed to (hdim_v, seqlen_k) in FmhaFwdKernel when !kUseTrLoad.
        const int64_t stride_v = static_cast<int64_t>(
            v_view.get_tensor_descriptor().calculate_offset(make_multi_index(0, 1)));

        const QDataType* const q_base = q_view.get_buffer_view().p_data_ + q_origin[number<1>{}];
        const KDataType* const k_base = k_view.get_buffer_view().p_data_ +
                                        static_cast<int64_t>(k_origin[number<0>{}]) * stride_k +
                                        k_origin[number<1>{}];
        const VDataType* const v_base = v_view.get_buffer_view().p_data_ +
                                        static_cast<int64_t>(v_origin[number<1>{}]) * stride_v +
                                        v_origin[number<0>{}];

        const index_t i_m0     = q_origin[number<0>{}];
        const index_t seqlen_q = mask.GetYTotal();
        const index_t seqlen_k = mask.GetXTotal();

        const int tid      = static_cast<int>(get_thread_local_1d_id());
        const int warp_id  = tid >> 5;
        const int lane     = tid & 31;
        const int l16      = lane & 15;
        const int half     = lane >> 4;
        const int wm       = warp_id >> 1; // 0..3 (D=256) or 0..7 (D=512)
        const int wd       = warp_id & 1;  // 0..1 (half-D split)
        const int other_wd = wd ^ 1;

        const index_t local_m = wm * 16 + l16;
        const index_t q_row   = i_m0 + local_m;

        const auto [x_start, x_end_raw] =
            mask.GetTileRangeAlongX(i_m0, number<kM0>{}, number<kN0>{});
        const index_t kv_start = x_start;
        const index_t kv_end   = min(x_end_raw, seqlen_k);

        auto write_lse_row = [&](float val) {
            if constexpr(kStoreLSE)
            {
                static_assert(LSEDramBlockWindowTmp::get_num_of_dimension() == 1,
                              "qr_gfx115_sched expects a 1D LSE tile window");
                if(wd == 0 && half == 0 && q_row < seqlen_q)
                {
                    const auto& lse_view     = lse_dram_window_tmp.get_bottom_tensor_view();
                    const index_t lse_orig   = lse_dram_window_tmp.get_window_origin()[number<0>{}];
                    const int64_t lse_stride = static_cast<int64_t>(
                        lse_view.get_tensor_descriptor().calculate_offset(make_multi_index(1)));
                    LSEDataType* const lse_ptr =
                        lse_view.get_buffer_view().p_data_ +
                        static_cast<int64_t>(lse_orig + local_m) * lse_stride;
                    *lse_ptr = lse_element_func(val);
                }
            }
            else
            {
                (void)val;
            }
        };

        // Early exit for empty KV range (e.g., seqlen_k == 0 or fully masked Q block).
        if(seqlen_q <= 0 || seqlen_k <= 0 || kv_start >= kv_end)
        {
            clear_tile(o_tile);
            write_lse_row(-numeric<LSEDataType>::infinity());
            return tile_elementwise_in(o_acc_element_func, o_tile);
        }

#if CK_TILE_FMHA_FWD_FAST_EXP2
        // FmhaFwdKernel pre-multiplies scale_s by log2(e) when FAST_EXP2 is enabled.
        const float scale_log2e = scale_s;
        const float scale_nat   = scale_s * Prim::kInvLog2e;
#else
        const float scale_log2e = scale_s * Prim::kLog2e;
        const float scale_nat   = scale_s;
#endif

        // Time-multiplexed LDS union over a single shared arena:
        //   D=256 (16 KiB): k_lds[64][16] (u4), v_lds[256][4] (u4), s_part[2][4][4][32] (fp32x4)
        //   D=512 (64 KiB): k_lds[2][64][136], v_lds[512][40], s_part[2][8][8][32] (fp32x4)
        fp32x4_t* const s_part_lds = static_cast<fp32x4_t*>(smem_ptr);

        const index_t q_row_safe = min(q_row, seqlen_q - 1);
        const QDataType* q_row_base =
            q_base + static_cast<int64_t>(q_row_safe) * stride_q + wd * kDHalf;

        fp32x8_t o_acc[kDTiles];
#pragma unroll
        for(int dt = 0; dt < kDTiles; ++dt)
        {
            o_acc[dt] = fp32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        constexpr float kNegInf = -numeric<float>::infinity();
        float m_i               = kNegInf;
        float l_i               = 0.0f;

        auto get_k_row_ptr = [&](index_t tok) -> const KDataType* {
            const index_t t_safe = min(tok, seqlen_k - 1);
            return k_base + static_cast<int64_t>(t_safe) * stride_k;
        };

        auto get_v_row_ptr = [&](index_t tok) -> const VDataType* {
            const index_t t_safe = min(tok, seqlen_k - 1);
            return v_base + static_cast<int64_t>(t_safe) * stride_v;
        };

        // V load geometry (BK_V = 32 rows x kD cols, 4 rows/thread x 8 elems/thread):
        //   D=256 (256 threads): 8 row-groups (warp_id) x 32 col-groups (lane).
        //   D=512 (512 threads): 8 row-groups (tid >> 6) x 64 col-groups (tid & 63).
        const int v_row0 = kIsD512 ? ((tid >> 6) * 4) : (warp_id * 4);
        const int v_col  = kIsD512 ? ((tid & 63) * 8) : (lane * 8);

        struct PairU4
        {
            uint32x4_t r0{};
            uint32x4_t r1{};
        };

        struct TileU4
        {
            uint32x4_t r0{};
            uint32x4_t r1{};
            uint32x4_t r2{};
            uint32x4_t r3{};
        };

        auto load_v4 = [&](index_t kv_p, int v_step_off) -> TileU4 {
            TileU4 t{};
            const index_t base_tok = kv_p + v_step_off + v_row0;
            if(kv_p + v_step_off + kK1 <= seqlen_k)
            {
                const VDataType* vp = v_base + static_cast<int64_t>(base_tok) * stride_v + v_col;
                t.r0                = Prim::LoadGlobalU32x4(vp);
                t.r1                = Prim::LoadGlobalU32x4(vp + stride_v);
                t.r2                = Prim::LoadGlobalU32x4(vp + 2 * stride_v);
                t.r3                = Prim::LoadGlobalU32x4(vp + 3 * stride_v);
            }
            else
            {
                t.r0 = Prim::LoadGlobalU32x4(get_v_row_ptr(base_tok + 0) + v_col);
                t.r1 = Prim::LoadGlobalU32x4(get_v_row_ptr(base_tok + 1) + v_col);
                t.r2 = Prim::LoadGlobalU32x4(get_v_row_ptr(base_tok + 2) + v_col);
                t.r3 = Prim::LoadGlobalU32x4(get_v_row_ptr(base_tok + 3) + v_col);
            }
            return t;
        };

        auto store_v4_lds = [&](const TileU4& t) {
            if constexpr(kIsD512)
            {
                VDataType* const v_lds = static_cast<VDataType*>(smem_ptr);
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const uint32_t lo01 = Prim::BytePerm(t.r1[j], t.r0[j], 0x05040100u);
                    const uint32_t lo23 = Prim::BytePerm(t.r3[j], t.r2[j], 0x05040100u);
                    const uint32_t hi01 = Prim::BytePerm(t.r1[j], t.r0[j], 0x07060302u);
                    const uint32_t hi23 = Prim::BytePerm(t.r3[j], t.r2[j], 0x07060302u);
                    const int d0        = v_col + 2 * j + 0;
                    const int d1        = v_col + 2 * j + 1;
                    Prim::StoreLdsU32x2(v_lds + d0 * Policy::kVStrideD512 + v_row0,
                                        uint32x2_t{lo01, lo23});
                    Prim::StoreLdsU32x2(v_lds + d1 * Policy::kVStrideD512 + v_row0,
                                        uint32x2_t{hi01, hi23});
                }
            }
            else
            {
                uint32_t* const v_lds_u32 = static_cast<uint32_t*>(smem_ptr);
                const int v_chunk         = v_row0 >> 3;
                const int v_sub           = (v_row0 >> 2) & 1;
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const uint32_t lo01 = Prim::BytePerm(t.r1[j], t.r0[j], 0x05040100u);
                    const uint32_t lo23 = Prim::BytePerm(t.r3[j], t.r2[j], 0x05040100u);
                    const uint32_t hi01 = Prim::BytePerm(t.r1[j], t.r0[j], 0x07060302u);
                    const uint32_t hi23 = Prim::BytePerm(t.r3[j], t.r2[j], 0x07060302u);
                    const int d0        = v_col + 2 * j + 0;
                    const int d1        = v_col + 2 * j + 1;
                    const int chunk_swz = v_chunk ^ Prim::VSwizzleIdx4(d0);
                    const int col_u32   = chunk_swz * 4 + v_sub * 2;
                    Prim::StoreLdsU32x2(v_lds_u32 + d0 * 16 + col_u32, uint32x2_t{lo01, lo23});
                    Prim::StoreLdsU32x2(v_lds_u32 + d1 * 16 + col_u32, uint32x2_t{hi01, hi23});
                }
            }
        };

        // Precompute unsigned key range per Q row once when masking is enabled.
        index_t row_x_start = 0;
        uint32_t row_width  = static_cast<uint32_t>(seqlen_k);
        if constexpr(FmhaMask::IsMasking)
        {
            const auto [xs, w] = mask.GetRowRangeUnsigned(q_row);
            row_x_start        = xs;
            row_width          = w;
        }

        // K load geometry:
        //   D=256 (256t): 16 rows x 16 cols of 8 elems -> 4 rows/thread, 64 elems/half, swizzled.
        //   D=512 (512t): 32 rows x 16 cols of 8 elems -> 2 rows/thread, 64 elems/half, padded.
        const int k_r0      = tid >> 4;
        const int k_c       = tid & 15;
        const int k_d_off   = ((k_c >> 3) * kDHalf) + ((k_c & 7) * 8);
        const int d_base_pv = wd * kDHalf;

        auto load_k4_d256 = [&](index_t kv_p, int step64) -> TileU4 {
            TileU4 t{};
            const index_t base_tok = kv_p + k_r0;
            const int col          = k_d_off + step64;
            if(kv_p + kN0 <= seqlen_k)
            {
                const KDataType* kp = k_base + static_cast<int64_t>(base_tok) * stride_k + col;
                t.r0                = Prim::LoadGlobalU32x4(kp);
                t.r1                = Prim::LoadGlobalU32x4(kp + 16 * stride_k);
                t.r2                = Prim::LoadGlobalU32x4(kp + 32 * stride_k);
                t.r3                = Prim::LoadGlobalU32x4(kp + 48 * stride_k);
            }
            else
            {
                t.r0 = Prim::LoadGlobalU32x4(get_k_row_ptr(base_tok + 0) + col);
                t.r1 = Prim::LoadGlobalU32x4(get_k_row_ptr(base_tok + 16) + col);
                t.r2 = Prim::LoadGlobalU32x4(get_k_row_ptr(base_tok + 32) + col);
                t.r3 = Prim::LoadGlobalU32x4(get_k_row_ptr(base_tok + 48) + col);
            }
            return t;
        };

        std::conditional_t<kIsD512, PairU4, TileU4> kr{};
        if constexpr(kIsD512)
        {
            kr = PairU4{
                Prim::LoadGlobalU32x4(get_k_row_ptr(kv_start + k_r0 + 0) + k_d_off),
                Prim::LoadGlobalU32x4(get_k_row_ptr(kv_start + k_r0 + 32) + k_d_off),
            };
        }
        else
        {
            kr = load_k4_d256(kv_start, 0);
        }

        for(index_t kv_pos = kv_start; kv_pos < kv_end; kv_pos += kN0)
        {
            uintptr_t q_addr = reinterpret_cast<uintptr_t>(q_row_base);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(q_addr));
#endif
            const auto* q_gptr = reinterpret_cast<const QDataType*>(q_addr);

            fp32x8_t s_acc[4] = {
                fp32x8_t{0, 0, 0, 0, 0, 0, 0, 0},
                fp32x8_t{0, 0, 0, 0, 0, 0, 0, 0},
                fp32x8_t{0, 0, 0, 0, 0, 0, 0, 0},
                fp32x8_t{0, 0, 0, 0, 0, 0, 0, 0},
            };

            TileU4 vr{};

            if constexpr(kIsD512)
            {
                KDataType* const k_lds = static_cast<KDataType*>(smem_ptr);
                constexpr int kKStride = Policy::kKStrideD512;
                const int k_load_col   = k_c << 3;
                const int lds_col_base = wd * 64;

                auto store_k_step = [&](int buf, const PairU4& t) {
                    KDataType* dst = k_lds + buf * (kN0 * kKStride);
                    Prim::StoreLdsU32x4(dst + (k_r0 + 0) * kKStride + k_load_col, t.r0);
                    Prim::StoreLdsU32x4(dst + (k_r0 + 32) * kKStride + k_load_col, t.r1);
                };

                // 1. QK across 4 double-buffered BK_K=64 steps (256 cols/warp, 512 total).
                store_k_step(0, kr);
                int16x16_t qa0       = Prim::LoadGlobalInt16x16(q_gptr + 0);
                const KDataType* kp0 = get_k_row_ptr(kv_pos + k_r0 + 0) + k_d_off;
                const KDataType* kp1 = get_k_row_ptr(kv_pos + k_r0 + 32) + k_d_off;
                block_sync_lds();

#pragma unroll
                for(int step = 0; step < 4; ++step)
                {
                    const int cur_buf   = step & 1;
                    const int nxt_buf   = cur_buf ^ 1;
                    const int d_off     = step * 64;
                    const KDataType* kb = k_lds + cur_buf * (kN0 * kKStride);

                    int16x16_t qa1 = Prim::LoadGlobalInt16x16(q_gptr + d_off + 16);
                    Prim::template Qk4WmmaPipelined<QDataType>(
                        s_acc,
                        qa0,
                        kb + (0 * 16 + l16) * kKStride + lds_col_base + 0,
                        kb + (1 * 16 + l16) * kKStride + lds_col_base + 0,
                        kb + (2 * 16 + l16) * kKStride + lds_col_base + 0,
                        kb + (3 * 16 + l16) * kKStride + lds_col_base + 0);

                    qa0 = Prim::LoadGlobalInt16x16(q_gptr + d_off + 32);
                    Prim::template Qk4WmmaPipelined<QDataType>(
                        s_acc,
                        qa1,
                        kb + (0 * 16 + l16) * kKStride + lds_col_base + 16,
                        kb + (1 * 16 + l16) * kKStride + lds_col_base + 16,
                        kb + (2 * 16 + l16) * kKStride + lds_col_base + 16,
                        kb + (3 * 16 + l16) * kKStride + lds_col_base + 16);

                    // Issue last Q load before next K prefetch so qa1 stays ahead of K in vmcnt.
                    qa1 = Prim::LoadGlobalInt16x16(q_gptr + d_off + 48);
                    if(step < 3)
                    {
                        const int next_d = (step + 1) * 64;
                        kr               = PairU4{Prim::LoadGlobalU32x4(kp0 + next_d),
                                    Prim::LoadGlobalU32x4(kp1 + next_d)};
                    }
                    Prim::template Qk4WmmaPipelined<QDataType>(
                        s_acc,
                        qa0,
                        kb + (0 * 16 + l16) * kKStride + lds_col_base + 32,
                        kb + (1 * 16 + l16) * kKStride + lds_col_base + 32,
                        kb + (2 * 16 + l16) * kKStride + lds_col_base + 32,
                        kb + (3 * 16 + l16) * kKStride + lds_col_base + 32);

                    Prim::template Qk4WmmaPipelined<QDataType>(
                        s_acc,
                        qa1,
                        kb + (0 * 16 + l16) * kKStride + lds_col_base + 48,
                        kb + (1 * 16 + l16) * kKStride + lds_col_base + 48,
                        kb + (2 * 16 + l16) * kKStride + lds_col_base + 48,
                        kb + (3 * 16 + l16) * kKStride + lds_col_base + 48);

                    if(step < 3)
                    {
                        store_k_step(nxt_buf, kr);
                        qa0 = Prim::LoadGlobalInt16x16(q_gptr + (step + 1) * 64 + 0);
                        block_sync_lds();
                    }
                }

                // Early V0 prefetch overlaps with s_part exchange + Softmax + rescale.
                vr = load_v4(kv_pos, 0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                // Publish partial QK scores into 64 KiB s_part_lds and sum partner half.
                block_sync_lds();
#pragma unroll
                for(int nt = 0; nt < 4; ++nt)
                {
                    const int base_idx = ((wd * 8 + wm) * 8 + 2 * nt) * 32 + lane;
                    s_part_lds[base_idx + 0] =
                        fp32x4_t{s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]};
                    s_part_lds[base_idx + 32] =
                        fp32x4_t{s_acc[nt][4], s_acc[nt][5], s_acc[nt][6], s_acc[nt][7]};
                }
                block_sync_lds();
#pragma unroll
                for(int nt = 0; nt < 4; ++nt)
                {
                    const int base_idx = ((other_wd * 8 + wm) * 8 + 2 * nt) * 32 + lane;
                    const fp32x4_t lo  = s_part_lds[base_idx + 0];
                    const fp32x4_t hi  = s_part_lds[base_idx + 32];
                    s_acc[nt][0] += lo[0];
                    s_acc[nt][1] += lo[1];
                    s_acc[nt][2] += lo[2];
                    s_acc[nt][3] += lo[3];
                    s_acc[nt][4] += hi[0];
                    s_acc[nt][5] += hi[1];
                    s_acc[nt][6] += hi[2];
                    s_acc[nt][7] += hi[3];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
                    if(nt == 1)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
            else
            {
                uint32x4_t* const k_lds_u4 = static_cast<uint32x4_t*>(smem_ptr);
                const int k_c_swz          = (k_c & 8) | ((k_c & 7) ^ (k_r0 & 7));
                const int r_swz            = l16 & 7;
                const int wd_base          = wd * 8;

                auto store_k4_d256 = [&](const TileU4& t) {
                    Prim::StoreLdsU32x4(k_lds_u4 + (k_r0 + 0) * 16 + k_c_swz, t.r0);
                    Prim::StoreLdsU32x4(k_lds_u4 + (k_r0 + 16) * 16 + k_c_swz, t.r1);
                    Prim::StoreLdsU32x4(k_lds_u4 + (k_r0 + 32) * 16 + k_c_swz, t.r2);
                    Prim::StoreLdsU32x4(k_lds_u4 + (k_r0 + 48) * 16 + k_c_swz, t.r3);
                };

                // 1. QK across 2 XOR-swizzled BK_K=64 steps (128 cols/warp, 256 total).
                // Step 0: Q[0..63] x K[0..63] (wd=0) and Q[128..191] x K[128..191] (wd=1).
                store_k4_d256(kr);
                int16x16_t qa0 = Prim::LoadGlobalInt16x16(q_gptr + 0);
                block_sync_lds();

                int16x16_t qa1 = Prim::LoadGlobalInt16x16(q_gptr + 16);
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa0, k_lds_u4, l16, wd_base | (0 ^ r_swz), wd_base | (1 ^ r_swz));
                qa0 = Prim::LoadGlobalInt16x16(q_gptr + 32);
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa1, k_lds_u4, l16, wd_base | (2 ^ r_swz), wd_base | (3 ^ r_swz));
                qa1 = Prim::LoadGlobalInt16x16(q_gptr + 48);
                kr  = load_k4_d256(kv_pos, 64);
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa0, k_lds_u4, l16, wd_base | (4 ^ r_swz), wd_base | (5 ^ r_swz));
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa1, k_lds_u4, l16, wd_base | (6 ^ r_swz), wd_base | (7 ^ r_swz));

                // Step 1: Q[64..127] x K[64..127] (wd=0) and Q[192..255] x K[192..255] (wd=1).
                block_sync_lds();
                store_k4_d256(kr);
                qa0 = Prim::LoadGlobalInt16x16(q_gptr + 64);
                block_sync_lds();

                qa1 = Prim::LoadGlobalInt16x16(q_gptr + 80);
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa0, k_lds_u4, l16, wd_base | (0 ^ r_swz), wd_base | (1 ^ r_swz));
                qa0 = Prim::LoadGlobalInt16x16(q_gptr + 96);
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa1, k_lds_u4, l16, wd_base | (2 ^ r_swz), wd_base | (3 ^ r_swz));
                // Issue final Q load before V0 prefetch so qa1 stays ahead of V0 in vmcnt.
                qa1 = Prim::LoadGlobalInt16x16(q_gptr + 112);
                vr  = load_v4(kv_pos, 0);
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa0, k_lds_u4, l16, wd_base | (4 ^ r_swz), wd_base | (5 ^ r_swz));
                Prim::template Qk4WmmaSwz16Pipelined<QDataType>(
                    s_acc, qa1, k_lds_u4, l16, wd_base | (6 ^ r_swz), wd_base | (7 ^ r_swz));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                // Two-round partial-QK exchange in 16 KiB s_part_lds (nt=0..1, then nt=2..3).
#pragma unroll
                for(int rnd = 0; rnd < 2; ++rnd)
                {
                    block_sync_lds();
#pragma unroll
                    for(int nt = 0; nt < 2; ++nt)
                    {
                        const int s_idx      = rnd * 2 + nt;
                        const int widx       = ((wd * 4 + wm) * 4 + 2 * nt) * 32 + lane;
                        s_part_lds[widx + 0] = fp32x4_t{
                            s_acc[s_idx][0], s_acc[s_idx][1], s_acc[s_idx][2], s_acc[s_idx][3]};
                        s_part_lds[widx + 32] = fp32x4_t{
                            s_acc[s_idx][4], s_acc[s_idx][5], s_acc[s_idx][6], s_acc[s_idx][7]};
                    }
                    block_sync_lds();
#pragma unroll
                    for(int nt = 0; nt < 2; ++nt)
                    {
                        const int s_idx   = rnd * 2 + nt;
                        const int ridx    = ((other_wd * 4 + wm) * 4 + 2 * nt) * 32 + lane;
                        const fp32x4_t lo = s_part_lds[ridx + 0];
                        const fp32x4_t hi = s_part_lds[ridx + 32];
                        s_acc[s_idx][0] += lo[0];
                        s_acc[s_idx][1] += lo[1];
                        s_acc[s_idx][2] += lo[2];
                        s_acc[s_idx][3] += lo[3];
                        s_acc[s_idx][4] += hi[0];
                        s_acc[s_idx][5] += hi[1];
                        s_acc[s_idx][6] += hi[2];
                        s_acc[s_idx][7] += hi[3];
                    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }

            // 2. Online Softmax (single unified exp2/pack body; masked positions set to -inf).
            const bool need_mask = mask.IsEdgeTile(i_m0, kv_pos, number<kM0>{}, number<kN0>{}) ||
                                   (kv_pos + kN0 > seqlen_k);

            if(need_mask)
            {
                // Keep the per-tile base offset opaque so LICM does not hoist 32
                // (half - x_start + c) constants out of the KV loop and spill them to scratch.
                uint32_t mask_base = static_cast<uint32_t>(kv_pos) + static_cast<uint32_t>(half);
                if constexpr(FmhaMask::IsMasking)
                {
                    mask_base -= static_cast<uint32_t>(row_x_start);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(mask_base));
#endif
#pragma unroll
                for(int nt = 0; nt < 4; ++nt)
                {
#pragma unroll
                    for(int r = 0; r < 8; ++r)
                    {
                        const uint32_t col_off = static_cast<uint32_t>(nt * 16 + 2 * r);
                        if((mask_base + col_off) >= row_width)
                        {
                            s_acc[nt][r] = kNegInf;
                        }
                    }
                }
            }

            float row_max = kNegInf;
#pragma unroll
            for(int nt = 0; nt < 4; ++nt)
            {
#pragma unroll
                for(int r = 0; r < 8; ++r)
                {
                    row_max = fmaxf(row_max, s_acc[nt][r]);
                }
            }
            row_max           = fmaxf(row_max, Prim::SwapHalfF32(row_max));
            const float m_new = fmaxf(m_i, row_max);
            const float alpha =
                (m_i > kNegInf) ? Prim::Exp2Fast((m_i - m_new) * scale_log2e) : 0.0f;
            const float neg_m_scaled = (m_new > kNegInf) ? (-m_new * scale_log2e) : 0.0f;

            float p_sum = 0.0f;
            uint32_t p_packed[4][4];
#pragma unroll
            for(int nt = 0; nt < 4; ++nt)
            {
#pragma unroll
                for(int i = 0; i < 4; ++i)
                {
                    // Masked entries (-inf) yield fmaf(-inf, +scale, finite) = -inf -> exp2 = 0.
                    const float p0 =
                        Prim::Exp2Fast(fmaf(s_acc[nt][2 * i + 0], scale_log2e, neg_m_scaled));
                    const float p1 =
                        Prim::Exp2Fast(fmaf(s_acc[nt][2 * i + 1], scale_log2e, neg_m_scaled));
                    p_sum += p0 + p1;
                    p_packed[nt][i] = Prim::template PackF32x2To16x2<PDataType>(p0, p1);
                }
            }
            p_sum += Prim::SwapHalfF32(p_sum);
            l_i = l_i * alpha + p_sum;
            m_i = m_new;

#pragma unroll
            for(int dt = 0; dt < kDTiles; ++dt)
            {
#pragma unroll
                for(int r = 0; r < 8; ++r)
                {
                    o_acc[dt][r] *= alpha;
                }
            }

            // 3. Stage V0 (rows 0..31) into unioned v_lds, overlap V1 prefetch with sync, run PV0.
            block_sync_lds();
            store_v4_lds(vr);
            vr = load_v4(kv_pos, kK1);
            block_sync_lds();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            {
                const int16x16_t pb0 = Prim::PermuteU32x4ToWmmaB(p_packed[0], lane);
                if constexpr(kIsD512)
                {
                    const VDataType* const v_lds = static_cast<const VDataType*>(smem_ptr);
                    Prim::template Pv16WmmaPipelined<PDataType, Policy::kVStrideD512>(
                        o_acc, pb0, v_lds, d_base_pv, l16, 0);
                    const int16x16_t pb1 = Prim::PermuteU32x4ToWmmaB(p_packed[1], lane);
                    Prim::template Pv16WmmaPipelined<PDataType, Policy::kVStrideD512>(
                        o_acc, pb1, v_lds, d_base_pv, l16, 16);
                }
                else
                {
                    const uint32x4_t* const v_lds_u4 = static_cast<const uint32x4_t*>(smem_ptr);
                    Prim::template Pv8WmmaSwz4Pipelined<PDataType>(
                        o_acc, pb0, v_lds_u4, d_base_pv, l16, 0);
                    const int16x16_t pb1 = Prim::PermuteU32x4ToWmmaB(p_packed[1], lane);
                    Prim::template Pv8WmmaSwz4Pipelined<PDataType>(
                        o_acc, pb1, v_lds_u4, d_base_pv, l16, 1);
                }
            }

            // 4. Stage V1 (rows 32..63) into v_lds, overlap next K0 prefetch with sync, run PV1.
            block_sync_lds();
            store_v4_lds(vr);
            const index_t next_kv = kv_pos + kN0;
            if(next_kv < kv_end)
            {
                if constexpr(kIsD512)
                {
                    const KDataType* nkp0 = get_k_row_ptr(next_kv + k_r0 + 0) + k_d_off;
                    const KDataType* nkp1 = get_k_row_ptr(next_kv + k_r0 + 32) + k_d_off;
                    kr = PairU4{Prim::LoadGlobalU32x4(nkp0), Prim::LoadGlobalU32x4(nkp1)};
                }
                else
                {
                    kr = load_k4_d256(next_kv, 0);
                }
            }
            block_sync_lds();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx11__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            {
                const int16x16_t pb2 = Prim::PermuteU32x4ToWmmaB(p_packed[2], lane);
                if constexpr(kIsD512)
                {
                    const VDataType* const v_lds = static_cast<const VDataType*>(smem_ptr);
                    Prim::template Pv16WmmaPipelined<PDataType, Policy::kVStrideD512>(
                        o_acc, pb2, v_lds, d_base_pv, l16, 0);
                    const int16x16_t pb3 = Prim::PermuteU32x4ToWmmaB(p_packed[3], lane);
                    Prim::template Pv16WmmaPipelined<PDataType, Policy::kVStrideD512>(
                        o_acc, pb3, v_lds, d_base_pv, l16, 16);
                }
                else
                {
                    const uint32x4_t* const v_lds_u4 = static_cast<const uint32x4_t*>(smem_ptr);
                    Prim::template Pv8WmmaSwz4Pipelined<PDataType>(
                        o_acc, pb2, v_lds_u4, d_base_pv, l16, 0);
                    const int16x16_t pb3 = Prim::PermuteU32x4ToWmmaB(p_packed[3], lane);
                    Prim::template Pv8WmmaSwz4Pipelined<PDataType>(
                        o_acc, pb3, v_lds_u4, d_base_pv, l16, 1);
                }
            }

            if(next_kv < kv_end)
            {
                block_sync_lds();
            }
        }

        // Store LSE if requested (only wd==0 writes each row once).
        if constexpr(kStoreLSE)
        {
            const float lse_val =
                (l_i > 0.0f) ? (m_i * scale_nat + logf(l_i)) : -numeric<LSEDataType>::infinity();
            write_lse_row(lse_val);
        }

        // Normalize and reorder O fragments into contiguous 8-element runs for Default2DEpilogue.
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        auto& o_buf       = o_tile.get_thread_buffer();
        static_for<0, kDTiles, 1>{}([&](auto dt) {
            float contig[8];
            Prim::PermuteWmmaCToContiguousF32(o_acc[dt], inv_l, half, contig);
            static_for<0, 8, 1>{}(
                [&](auto vec) { o_buf.at(number<dt * 8 + vec>{}) = contig[vec]; });
        });

        return tile_elementwise_in(o_acc_element_func, o_tile);
    }

    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BiasDramBlockWindowTmp,
              typename RandValDramBlockWindowTmp,
              typename LSEDramBlockWindowTmp,
              typename PositionEncoding,
              typename AttentionVariantParams,
              typename BlockIndices,
              typename DropoutType>
    CK_TILE_HOST_DEVICE auto operator()(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                        const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                        const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                        const BiasDramBlockWindowTmp& bias_dram_block_window_tmp,
                                        RandValDramBlockWindowTmp& randval_dram_block_window_tmp,
                                        LSEDramBlockWindowTmp& lse_dram_window_tmp,
                                        FmhaMask mask,
                                        PositionEncoding position_encoding,
                                        float scale_s,
                                        const AttentionVariant& variant,
                                        const AttentionVariantParams& variant_params,
                                        const BlockIndices& block_indices,
                                        void* smem_ptr,
                                        DropoutType& dropout,
                                        const float sink_v = 0.0f) const
    {
        return operator()(q_dram_block_window_tmp,
                          identity{},
                          k_dram_block_window_tmp,
                          identity{},
                          v_dram_block_window_tmp,
                          identity{},
                          bias_dram_block_window_tmp,
                          identity{},
                          randval_dram_block_window_tmp,
                          lse_dram_window_tmp,
                          identity{},
                          identity{},
                          identity{},
                          identity{},
                          mask,
                          position_encoding,
                          scale_s,
                          variant,
                          variant_params,
                          block_indices,
                          smem_ptr,
                          dropout,
                          sink_v);
    }
};

} // namespace ck_tile
