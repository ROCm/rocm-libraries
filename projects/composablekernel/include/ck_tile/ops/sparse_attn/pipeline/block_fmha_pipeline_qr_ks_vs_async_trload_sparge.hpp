// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_async_trload_policy.hpp"
#include "ck_tile/ops/reduce/block/block_reduce.hpp"

namespace ck_tile {

// SpargeAttention attention pipeline on the qr_async_trload "prefill, double LDS" body: Q, K and
// V are loaded straight into LDS, K is prefetched two tiles ahead and V one tile ahead.
//
// The K-block LUT is delta-encoded in blocks of kLutBlockN tokens, and a block is kTilesPerBlock
// (== 2) kN0 tiles, so the K/V double-buffer parity is the tile's position inside its block.
//
// The K/V DRAM windows never move. Their views carry the XOR layout of the direct-to-LDS loads,
// and moving such a window by a runtime LUT jump would recompute every load address. Instead the
// window stays on rows [0, kN0) and each load rebases the view's data pointer (and shrinks its
// buffer size, so rows past the end still read as zero) to the tile's first row. Tiles start on
// multiples of kN0, which the XOR pattern is periodic in.
//
// kHasPvSkip_ selects the stage-2 (pvthreshd) filter at compile time. Without it the softmax is
// the dense pipeline's; with it the rescale has to move ahead of the skip branch, which costs
// a few percent, so callers that pass pvthreshd == 0 should use the instance without it.
template <typename Problem_,
          typename Policy_ = BlockFmhaPipelineQRKSVSAsyncTrloadDefaultPolicy,
          bool kHasPvSkip_ = true>
struct BlockFmhaPipelineQRKSVSAsyncTrloadSparge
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
    static_assert(kQLoadOnce == Policy::QLoadOnce);
    static constexpr bool kKLoadOnce = BlockFmhaShape::kM0 > 64;

    static constexpr index_t kBlockSize = Problem::kBlockSize;

    static constexpr index_t kM0           = BlockFmhaShape::kM0;
    static constexpr index_t kN0           = BlockFmhaShape::kN0;
    static constexpr index_t kK0           = BlockFmhaShape::kK0;
    static constexpr index_t kN1           = BlockFmhaShape::kN1;
    static constexpr index_t kK1           = BlockFmhaShape::kK1;
    static constexpr index_t kQKHeaddim    = BlockFmhaShape::kQKHeaddim;
    static constexpr index_t kSubQKHeaddim = BlockFmhaShape::kSubQKHeaddim;
    static constexpr index_t kNWarp        = BlockFmhaShape::Gemm0BlockWarps::at(I1);
    static constexpr bool kHasPvSkip       = kHasPvSkip_;

    // Tokens per LUT K-block, and the kN0 tiles that make one up.
    static constexpr index_t kLutBlockN     = kM0;
    static constexpr index_t kTilesPerBlock = kLutBlockN / kN0;
    static_assert(kKLoadOnce, "Sparge trload: only the prefill (double LDS) tile is supported.");
    static_assert(kTilesPerBlock == 2 && kTilesPerBlock * kN0 == kLutBlockN,
                  "Sparge trload: a LUT K-block must be exactly two kN0 tiles.");
    static_assert(kNWarp == 1,
                  "Sparge trload: every warp must own whole rows of the S tile (pv-skip is "
                  "decided per warp).");

    static constexpr bool kIsGroupMode = Problem::kIsGroupMode;
    static constexpr bool kPadSeqLenQ  = Problem::kPadSeqLenQ;
    static constexpr bool kPadSeqLenK  = Problem::kPadSeqLenK;
    static constexpr bool kPadHeadDimQ = Problem::kPadHeadDimQ;
    static constexpr bool kPadHeadDimV = Problem::kPadHeadDimV;

    static constexpr bool kHasLogitsSoftCap = Problem::kHasLogitsSoftCap;
    static constexpr bool kHasDropout       = Problem::kHasDropout;
    static constexpr auto BiasEnum          = Problem::BiasEnum;
    static constexpr bool kStoreLSE         = Problem::kStoreLSE;

    static_assert(BiasEnum == BlockAttentionBiasEnum::NO_BIAS,
                  "Sparge trload: bias is only supported by qr_async_sparge.");
    static_assert(!kHasLogitsSoftCap,
                  "Sparge trload: logits soft cap is only supported by qr_async_sparge.");
    static_assert(!kHasDropout, "Sparge does not support dropout.");
    static_assert(!kStoreLSE, "Sparge does not support LSE output.");
    static_assert(CK_TILE_FMHA_FWD_FAST_EXP2, "Sparge trload requires CK_TILE_FMHA_FWD_FAST_EXP2.");

    static constexpr index_t kAlignmentQ = Policy::template GetAlignmentQ<Problem>();
    static constexpr index_t kAlignmentK = Policy::template GetAlignmentK<Problem>();
    static constexpr index_t kAlignmentV = []() {
        if constexpr(std::is_same_v<VLayout, ck_tile::tensor_layout::gemm::RowMajor>)
            return Policy::template GetAlignmentV<Problem>();
        else
            return kPadSeqLenK ? 1 : Policy::template GetAlignmentV<Problem>();
    }();

    static constexpr index_t kAlignmentO    = Policy::template GetAlignmentO<Problem>();
    static constexpr index_t kAlignmentOacc = kAlignmentO;

    static constexpr index_t kBlockPerCu = []() {
        if constexpr(Problem::kBlockPerCu != -1)
            return Problem::kBlockPerCu;
        else
            return kQKHeaddim <= 128 ? 2 : 1;
    }();

    static constexpr const char* name =
        kHasPvSkip ? "qr_async_trload_sparge" : "qr_async_trload_sparge_npv";
    static constexpr bool kUsesUntransposedVKernelPath = true;

    CK_TILE_HOST_DEVICE static constexpr ck_tile::index_t GetSmemSize()
    {
        return Policy::template GetSmemSize<Problem>();
    }

    // kv_block_idx_ptr[0] is the first selected K-block, kv_block_idx_ptr[n] the block delta from
    // selected block n-1 to n; kv_blocks is how many blocks are selected.
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename BlockIndices>
    CK_TILE_HOST_DEVICE auto
    operator()(const QDramBlockWindowTmp& __restrict__ q_dram_block_window_tmp, // M0*K0 tile
               const KDramBlockWindowTmp& __restrict__ k_dram_block_window_tmp, // N0*K0 tile
               const VDramBlockWindowTmp& __restrict__ v_dram_block_window_tmp, // N1*K1 tile
               long_index_t k_row_stride, // elements between consecutive K rows
               long_index_t v_row_stride, // elements between consecutive V rows
               const int* kv_block_idx_ptr,
               int kv_blocks,
               index_t seqlen_k,
               FmhaMask mask,
               float scale_s,
               const BlockIndices& block_indices,
               void* __restrict__ smem_ptrk0,
               void* __restrict__ smem_ptrk1,
               void* __restrict__ smem_ptrv0,
               void* __restrict__ smem_ptrv1,
               float pvthreshd                = 0.0f,
               const void* pvthreshd_per_head = nullptr) const
    {
        static_assert(
            std::is_same_v<QDataType, remove_cvref_t<typename QDramBlockWindowTmp::DataType>> &&
                std::is_same_v<KDataType, remove_cvref_t<typename KDramBlockWindowTmp::DataType>> &&
                std::is_same_v<VDataType, remove_cvref_t<typename VDramBlockWindowTmp::DataType>>,
            "Q/K/V DRAM window data type does not match BlockFmhaPipelineProblem");

        static_assert(kM0 == QDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kSubQKHeaddim == QDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN0 == KDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK0 == KDramBlockWindowTmp{}.get_window_lengths()[I1] &&
                          kN1 == VDramBlockWindowTmp{}.get_window_lengths()[I0] &&
                          kK1 == VDramBlockWindowTmp{}.get_window_lengths()[I1],
                      "BlockFmhaShape kM0/kN0/kK0/kN1/kK1 do not match Q/K/V DRAM window lengths");

        // Block GEMM
        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();

        using SaccBlockTileType = decltype(gemm_0.MakeCBlockTile());
        auto s_acc              = SaccBlockTileType{};

        const auto f_max = [](auto e0, auto e1) { return max(e0, e1); };
        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };

        using OaccBlockTileType = decltype(gemm_1.MakeCBlockTile());

        auto o_acc = OaccBlockTileType{};

        using SBlockTileType = decltype(cast_tile<SMPLComputeDataType>(o_acc));

        using MLBlockTileType = decltype(block_tile_reduce<SMPLComputeDataType>(
            SBlockTileType{}, sequence<1>{}, f_max, SMPLComputeDataType{0}));

        auto m = MLBlockTileType{};
        auto l = MLBlockTileType{};

        clear_tile(o_acc);
        set_tile(m, -numeric<SMPLComputeDataType>::infinity());
        clear_tile(l);
        // Exact running row max for the pv-skip test; m itself is held back by the conditional
        // rescale below.
        auto m_exact = MLBlockTileType{};
        set_tile(m_exact, -numeric<SMPLComputeDataType>::infinity());

        const auto q_origin = q_dram_block_window_tmp.get_window_origin();

        // No selected K-block: the output rows are zero.
        if(kv_blocks <= 0)
        {
            return o_acc;
        }

        // Q tile in LDS
        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());

        auto q_lds_write_view = make_tensor_view<address_space_enum::lds>(
            static_cast<QDataType*>(smem_ptrk0),
            Policy::template MakeQLdsBlockDescriptor<Problem>());

        auto q_lds_read_view = make_tensor_view<address_space_enum::lds>(
            static_cast<QDataType*>(smem_ptrk0),
            Policy::template MakeQLdsBlockDescriptor<Problem, true>());

        auto q_lds_store_window =
            make_tile_window(q_lds_write_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto q_lds_read_window =
            make_tile_window(q_lds_read_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        async_load_tile(q_lds_store_window, q_dram_window);
        block_sync_lds_direct_load<0>();
        auto q_tile = load_tile(q_lds_read_window);

        // First selected K-block. WG-uniform; readfirstlane pins the LUT entries to SGPRs so the
        // window moves stay scalar.
        index_t k_tile_start = __builtin_amdgcn_readfirstlane(kv_block_idx_ptr[0]) * kLutBlockN;

        // K tile in LDS
        const auto k_dram_view  = k_dram_block_window_tmp.get_bottom_tensor_view();
        auto make_k_dram_window = [&](index_t row) {
            auto view         = k_dram_view;
            const auto shift  = static_cast<long_index_t>(row) * k_row_stride;
            const auto size   = static_cast<long_index_t>(view.buf_.buffer_size_) - shift;
            view.buf_.p_data_ = view.buf_.p_data_ + shift;
            view.buf_.buffer_size_ =
                static_cast<decltype(view.buf_.buffer_size_)>(size > 0 ? size : long_index_t{0});
            return make_tile_window(view,
                                    k_dram_block_window_tmp.get_window_lengths(),
                                    {0, 0},
                                    Policy::template MakeKDramTileDistribution<Problem, true>());
        };

        auto k_lds_write_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true>());

        auto k_lds_read_view = make_tensor_view<address_space_enum::lds>(
            static_cast<KDataType* __restrict__>(smem_ptrk0),
            Policy::template MakeKLdsBlockDescriptor<Problem, true, true>());

        auto k_lds_write_window =
            make_tile_window(k_lds_write_view,
                             Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto k_lds_read_window =
            make_tile_window(k_lds_read_view,
                             make_tuple(number<kN0>{}, number<kK0>{}),
                             {0, 0},
                             Policy::template MakeKRegTileDistribution<Problem>());

        // V tile in LDS
        const auto v_dram_view  = v_dram_block_window_tmp.get_bottom_tensor_view();
        auto make_v_dram_window = [&](index_t row) {
            auto view         = v_dram_view;
            const auto shift  = static_cast<long_index_t>(row) * v_row_stride;
            const auto size   = static_cast<long_index_t>(view.buf_.buffer_size_) - shift;
            view.buf_.p_data_ = view.buf_.p_data_ + shift;
            view.buf_.buffer_size_ =
                static_cast<decltype(view.buf_.buffer_size_)>(size > 0 ? size : long_index_t{0});
            return make_tile_window(view,
                                    v_dram_block_window_tmp.get_window_lengths(),
                                    {0, 0},
                                    Policy::template MakeVDramTileDistribution<Problem>());
        };

        auto v_lds_write_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<VDataType* __restrict__>(static_cast<char*>(smem_ptrv0)),
            Policy::template MakeVLdsBlockDescriptor<Problem>());

        auto v_lds_read_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<VDataType* __restrict__>(static_cast<char*>(smem_ptrv0)),
            Policy::template MakeVLdsBlockDescriptor<Problem, true>());

        auto v_lds_write_window =
            make_tile_window(v_lds_write_view,
                             Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0});

        auto v_lds_read_window =
            make_tile_window(v_lds_read_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        constexpr index_t k0_loops = kQKHeaddim / kK0;
        constexpr index_t k1_loops = kN0 / kK1;

        static_assert(1 <= k0_loops);
        static_assert(1 <= k1_loops);

        // K of the block's first tile -> k0, V of it -> v0, K of its second tile -> k1.
        // First rows of the K / V tiles most recently sent to LDS.
        index_t k_load_row = k_tile_start;
        index_t v_load_row = k_tile_start;

        block_sync_lds<0>();
        const auto k_dram_window = make_k_dram_window(k_load_row);
        const auto v_dram_window = make_v_dram_window(v_load_row);
        async_load_tile(k_lds_write_window, k_dram_window);
        async_load_tile(v_lds_write_window, v_dram_window);

        k_load_row += kN0;
        k_lds_write_window.set_bottom_tensor_view_data_ptr(
            static_cast<KDataType* __restrict__>(smem_ptrk1));
        async_load_tile(k_lds_write_window, make_k_dram_window(k_load_row));

        constexpr index_t k_vmem_insts = k_dram_window.get_num_of_access();
        constexpr index_t v_vmem_insts = v_dram_window.get_num_of_access();

        constexpr index_t k_lds_insts = k_lds_read_window.get_num_of_access();
        constexpr index_t v_lds_insts = v_lds_read_window.get_num_of_access();

        block_sync_lds_direct_load<k_vmem_insts + v_vmem_insts>();
        auto k_tile = load_tile(k_lds_read_window);

        __builtin_amdgcn_sched_barrier(0);

        // pv-skip: drop a tile's P*V when every row's largest logit in it is pvthreshd below the
        // row's running maximum. The decision is per warp: a warp owns whole rows of S and the
        // skipped region has no workgroup barrier, so no cross-warp vote is needed.
        const float pvthreshd_eff =
            pvthreshd_per_head
                ? reinterpret_cast<const float*>(pvthreshd_per_head)[block_indices.qo_head_idx]
                : pvthreshd;
        [[maybe_unused]] const bool stage2_enabled  = pvthreshd_eff > 0.0f;
        [[maybe_unused]] const float skip_threshold = -pvthreshd_eff;

        static const auto get_validated_m = [](SMPLComputeDataType raw_m) {
            if constexpr(FmhaMask::IsMasking)
            {
                return raw_m == -numeric<SMPLComputeDataType>::infinity()
                           ? type_convert<SMPLComputeDataType>(0.f)
                           : raw_m;
            }
            else
            {
                return raw_m;
            }
        };

        // Valid keys of the partial tile that ends the sequence.
        const index_t tail_cols = seqlen_k % kN0;

        // One kN0 tile. `v_move` / `k_move` are the row distances from the V / K tiles loaded last
        // to the ones prefetched during this tile.
        auto tile_iter = [&](index_t v_move,
                             index_t k_move,
                             KDataType* __restrict__ k_lds_write_ptr,
                             KDataType* __restrict__ k_lds_read_ptr,
                             VDataType* __restrict__ v_lds_write_ptr,
                             VDataType* __restrict__ v_lds_read_ptr) {
            // prefetch the next tile's V
            block_sync_lds<k_lds_insts>();
            v_load_row += v_move;
            v_lds_write_window.set_bottom_tensor_view_data_ptr(v_lds_write_ptr);
            async_load_tile(v_lds_write_window, make_v_dram_window(v_load_row));

            // STAGE 1, QK gemm
            clear_tile(s_acc);

            if constexpr(1 < k0_loops)
            {
                static_for<0, k0_loops - 1, 1>{}([&](auto i_k0) {
                    move_tile_window(k_lds_read_window, {0, kK0});
                    auto k_tile_switch = load_tile(k_lds_read_window);

                    gemm_0(s_acc,
                           get_slice_tile(q_tile,
                                          sequence<0, i_k0 * kK0>{},
                                          sequence<kM0, (i_k0 + 1) * kK0>{}),
                           k_tile);

                    k_tile = k_tile_switch;
                });
                move_tile_window(k_lds_read_window, {0, -kK0 * (k0_loops - 1)});
            }

            gemm_0(s_acc,
                   get_slice_tile(q_tile,
                                  sequence<0, (k0_loops - 1) * kK0>{},
                                  sequence<kM0, k0_loops * kK0>{}),
                   k_tile);

            block_sync_lds_direct_load<k_vmem_insts + v_vmem_insts>();
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_lds_read_ptr);
            auto v_tile = load_tile_transpose(v_lds_read_window);

            // Keys past seqlen_k: the last K-block's partial tile, and its tile past the end.
            // tail_cols is loop invariant, so the per-element masks are too.
            if constexpr(kPadSeqLenK)
            {
                if(k_tile_start + kN0 > seqlen_k)
                {
                    const index_t valid_cols = k_tile_start >= seqlen_k ? 0 : tail_cols;
                    set_tile_if(s_acc,
                                -numeric<SMPLComputeDataType>::infinity(),
                                [&](auto tile_idx) { return valid_cols <= tile_idx.at(I1); });
                }
            }

            if constexpr(FmhaMask::IsMasking)
            {
                bool need_perpixel_check =
                    mask.IsEdgeTile(q_origin.at(I0), k_tile_start, number<kM0>{}, number<kN0>{});
                if(need_perpixel_check)
                {
                    set_tile_if(
                        s_acc, -numeric<SMPLComputeDataType>::infinity(), [&](auto tile_idx) {
                            const auto row = q_origin.at(I0) + tile_idx.at(I0);
                            const auto col = k_tile_start + tile_idx.at(I1);
                            return mask.IsOutOfBound(row, col);
                        });
                }
            }

            auto s_new = cast_tile<SMPLComputeDataType>(s_acc); // S{j}

            auto m_local = block_tile_reduce<SMPLComputeDataType>(
                s_new, sequence<1>{}, f_max, -numeric<SMPLComputeDataType>::infinity());
            block_tile_reduce_sync(m_local, f_max, bool_constant<false>{});

            static_for<0, 12, 1>{}([&](auto i) {
                ignore = i;
                __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); // DS_READ
            });

            static_for<0, 4, 1>{}([&](auto i) {
                ignore = i;
                __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                __builtin_amdgcn_sched_group_barrier(0x100, 2, 0); // DS_READ
            });

            const auto m_old = m; // m{j-1}
            tile_elementwise_inout(
                [](auto& e0, auto e1, auto e2) { e0 = max(e1, e2); }, m, m_old, m_local); // m{j}

            static constexpr SMPLComputeDataType kRescaleThreshold =
                type_convert<SMPLComputeDataType>(8.0f);

            // prefetch K two tiles ahead, into the buffer gemm_0 just finished reading
            auto prefetch_k = [&]() {
                block_sync_lds<v_lds_insts>();
                k_load_row += k_move;
                k_lds_write_window.set_bottom_tensor_view_data_ptr(k_lds_write_ptr);
                async_load_tile(k_lds_write_window, make_k_dram_window(k_load_row));
            };

            // The next tile's first K slice, once its prefetch has landed.
            auto reload_k = [&]() {
                block_sync_lds_direct_load<k_vmem_insts + v_vmem_insts>();
                k_lds_read_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
                k_tile = load_tile(k_lds_read_window);
            };

            // Pcompute{j} = exp2(scale_s * (S{j} - m_ref))
            auto compute_p = [&](const auto& m_ref) {
                auto p_compute = make_static_distributed_tensor<SMPLComputeDataType>(
                    s_new.get_tile_distribution());
                constexpr auto p_spans = decltype(p_compute)::get_distributed_spans();
                sweep_tile_span(p_spans[I0], [&](auto idx0) {
                    constexpr auto i_idx = make_tuple(idx0);
                    auto row_max         = scale_s * get_validated_m(m_ref[i_idx]);
                    sweep_tile_span(p_spans[I1], [&](auto idx1) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        p_compute(i_j_idx)     = exp2(scale_s * s_new[i_j_idx] - row_max);
                    });
                });
                return p_compute;
            };

            auto compute_rowsum = [&](const auto& p_compute) {
                auto rowsum_p = block_tile_reduce<SMPLComputeDataType>(
                    p_compute, sequence<1>{}, f_sum, SMPLComputeDataType{0});
                block_tile_reduce_sync(rowsum_p, f_sum, bool_constant<false>{});
                return rowsum_p;
            };

            // STAGE 3, PV gemm, with the K prefetch ahead of it and the K reload behind it
            auto pv_gemm = [&](const auto& p_compute) {
                auto p_tile = make_static_distributed_tensor<PDataType>(
                    Policy::template MakePRegTileDistribution<Problem>());
                p_tile.get_thread_buffer() = cast_tile<PDataType>(p_compute).get_thread_buffer();

                prefetch_k();

                if constexpr(1 < k1_loops)
                {
                    static_for<0, k1_loops - 1, 1>{}([&](auto i_k1) {
                        move_tile_window(v_lds_read_window, {kK1, 0});
                        auto v_tile_switch = load_tile_transpose(v_lds_read_window);

                        gemm_1(o_acc,
                               get_slice_tile(p_tile,
                                              sequence<0, i_k1 * kK1>{},
                                              sequence<kM0, (i_k1 + 1) * kK1>{}),
                               v_tile);

                        v_tile = v_tile_switch;
                    });
                    move_tile_window(v_lds_read_window, {-kK1 * (k1_loops - 1), 0});
                }

                gemm_1(o_acc,
                       get_slice_tile(p_tile,
                                      sequence<0, (k1_loops - 1) * kK1>{},
                                      sequence<kM0, k1_loops * kK1>{}),
                       v_tile);

                reload_k();

                static_for<0, 12, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 2, 0); // DS_READ
                });

                static_for<0, 4, 1>{}([&](auto i) {
                    ignore = i;
                    __builtin_amdgcn_sched_group_barrier(0x008, 1, 0); // MFMA
                    __builtin_amdgcn_sched_group_barrier(0x100, 1, 0); // DS_READ
                });
            };

            if constexpr(kHasPvSkip)
            {
                // Skip decision, per warp. In a skipped tile no row has a new maximum
                // (pvthreshd > 0), so the rescale below leaves m, l and o_acc untouched for it.
                bool skip_tile = false;
                if(stage2_enabled)
                {
                    tile_elementwise_inout(
                        [](auto& e0, auto e1) { e0 = max(e0, e1); }, m_exact, m_local);
                    bool lane_keep         = false;
                    constexpr auto m_spans = decltype(m)::get_distributed_spans();
                    sweep_tile_span(m_spans[I0], [&](auto idx0) {
                        constexpr auto i_idx = make_tuple(idx0);
                        const float diff =
                            static_cast<float>(m_local[i_idx]) - static_cast<float>(m_exact[i_idx]);
                        lane_keep |= (diff >= skip_threshold);
                    });
                    skip_tile = __builtin_amdgcn_ballot_w64(lane_keep) == 0;
                }

                // Conditional rescale: a row whose max moved by less than 2^kRescaleThreshold
                // keeps its old max and computes P in that frame, so o_acc and l need no
                // correction. Done ahead of the skip branch and branch-free: inside the branch
                // o_acc is then only written by the gemm_1 accumulation, which keeps it in place.
                // A rescale inside the branch makes the compiler copy o_acc at the merge and
                // spill.
                constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();
                sweep_tile_span(o_spans[I0], [&](auto idx0) {
                    constexpr auto i_idx      = make_tuple(idx0);
                    const auto row_max        = scale_s * get_validated_m(m[i_idx]);
                    const auto acc_scale_log2 = scale_s * m_old[i_idx] - row_max;

                    const bool need_rescale =
                        (acc_scale_log2 < type_convert<SMPLComputeDataType>(-kRescaleThreshold));
                    const auto tmp = need_rescale ? exp2(acc_scale_log2) : SMPLComputeDataType{1};

                    m(i_idx) = need_rescale ? m[i_idx] : m_old[i_idx];
                    l(i_idx) = tmp * l[i_idx];
                    sweep_tile_span(o_spans[I1], [&](auto idx1) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        o_acc(i_j_idx) *= tmp;
                    });
                });

                if(!skip_tile)
                {
                    const auto p_compute = compute_p(m);
                    const auto rowsum_p  = compute_rowsum(p_compute);

                    constexpr auto l_spans = decltype(l)::get_distributed_spans();
                    sweep_tile_span(l_spans[I0], [&](auto idx0) {
                        constexpr auto i_idx = make_tuple(idx0);
                        l(i_idx) += rowsum_p[i_idx];
                    });

                    pv_gemm(p_compute);
                }
                else
                {
                    // Keep the collective K prefetch and the workgroup barriers of the kept path.
                    prefetch_k();
                    reload_k();
                }
            }
            else
            {
                // The dense pipeline's softmax. Conditional rescale: a row whose max moved by
                // less than 2^kRescaleThreshold keeps its old max and computes P in that frame,
                // so o_acc and l need no correction.
                auto m_stab =
                    make_static_distributed_tensor<SMPLComputeDataType>(m.get_tile_distribution());
                auto rescale_factor =
                    make_static_distributed_tensor<SMPLComputeDataType>(m.get_tile_distribution());
                auto needs_rescale =
                    make_static_distributed_tensor<bool>(m.get_tile_distribution());
                set_tile(needs_rescale, false);

                constexpr auto m_spans = decltype(m)::get_distributed_spans();
                sweep_tile_span(m_spans[I0], [&](auto idx0) {
                    constexpr auto i_idx      = make_tuple(idx0);
                    const auto row_max        = scale_s * get_validated_m(m[i_idx]);
                    const auto acc_scale_log2 = scale_s * m_old[i_idx] - row_max;

                    const bool need_rescale =
                        (acc_scale_log2 < type_convert<SMPLComputeDataType>(-kRescaleThreshold));

                    if(need_rescale)
                    {
                        rescale_factor(i_idx) = exp2(acc_scale_log2);
                        m_stab(i_idx)         = m[i_idx];
                        needs_rescale(i_idx)  = true;
                    }
                    else
                    {
                        m_stab(i_idx) = m_old[i_idx];
                        m(i_idx)      = m_old[i_idx];
                    }
                });

                const auto p_compute = compute_p(m_stab);
                const auto rowsum_p  = compute_rowsum(p_compute);

                // l{j}, Oacc{j}
                constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();
                sweep_tile_span(o_spans[I0], [&](auto idx0) {
                    constexpr auto i_idx = make_tuple(idx0);
                    if(needs_rescale[i_idx])
                    {
                        const auto tmp = rescale_factor[i_idx];
                        l(i_idx)       = tmp * l[i_idx] + rowsum_p[i_idx];
                        sweep_tile_span(o_spans[I1], [&](auto idx1) {
                            constexpr auto i_j_idx = make_tuple(idx0, idx1);
                            o_acc(i_j_idx) *= tmp;
                        });
                    }
                    else
                    {
                        l(i_idx) = l[i_idx] + rowsum_p[i_idx];
                    }
                });

                pv_gemm(p_compute);
            }
        };

        // Tiles alternate between the two K and the two V buffers, and two tiles make a block, so
        // an even tile is always a block's first tile.
        const index_t num_total_loop = kv_blocks * kTilesPerBlock;
        index_t i_total_loops        = 0;
        index_t jump                 = 0;
        do
        {
            const bool is_even_loop = i_total_loops % 2 == 0;
            if(is_even_loop)
            {
                // Block delta to the next selected K-block. Past the last one the prefetches run
                // on into the following block, as the dense pipeline's do; their data is never
                // used.
                const index_t i_next_block = i_total_loops / kTilesPerBlock + 1;
                const index_t next_delta =
                    (i_next_block < kv_blocks)
                        ? __builtin_amdgcn_readfirstlane(kv_block_idx_ptr[i_next_block])
                        : 1;
                // From a block's second tile to the next selected block's first tile.
                jump = next_delta * kLutBlockN - kN0;
            }
            // first tile: prefetch V of the second tile and K of the next block's first tile
            // second tile: prefetch V of the next block's first tile and K of its second tile
            const index_t v_move = is_even_loop ? kN0 : jump;
            const index_t k_move = is_even_loop ? jump : kN0;
            auto k_lds_write_ptr = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk0)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk1);
            auto k_lds_read_ptr  = is_even_loop ? static_cast<KDataType* __restrict__>(smem_ptrk1)
                                                : static_cast<KDataType* __restrict__>(smem_ptrk0);
            auto v_lds_write_ptr = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv1)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv0);
            auto v_lds_read_ptr  = is_even_loop ? static_cast<VDataType* __restrict__>(smem_ptrv0)
                                                : static_cast<VDataType* __restrict__>(smem_ptrv1);
            tile_iter(
                v_move, k_move, k_lds_write_ptr, k_lds_read_ptr, v_lds_write_ptr, v_lds_read_ptr);
            // The current tile follows the K prefetch: +kN0 inside a block, +jump across blocks.
            k_tile_start += is_even_loop ? kN0 : jump;
            i_total_loops++;
        } while(i_total_loops < num_total_loop);

        // finally, O
        constexpr auto o_spans = decltype(o_acc)::get_distributed_spans();

        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            const auto tmp       = [&]() {
                if constexpr(FmhaMask::IsMasking)
                {
                    return l[i_idx] == 0.f ? 0.f : 1 / l[i_idx];
                }
                else
                    return 1 / l[i_idx];
            }();
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                o_acc(i_j_idx) *= tmp;
            });
        });

        return o_acc;
    }
};

// qr_async_trload_sparge without the stage-2 (pvthreshd) filter.
template <typename Problem_, typename Policy_ = BlockFmhaPipelineQRKSVSAsyncTrloadDefaultPolicy>
using BlockFmhaPipelineQRKSVSAsyncTrloadSpargeNoPvSkip =
    BlockFmhaPipelineQRKSVSAsyncTrloadSparge<Problem_, Policy_, false>;

} // namespace ck_tile
