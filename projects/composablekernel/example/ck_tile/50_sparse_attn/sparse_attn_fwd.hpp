// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/fmha.hpp"
#include "ck_tile/ops/sageattention/block/block_sageattention_quant_scale_enum.hpp"

#include "sparse_attention.h"

#include "../01_fmha/mask.hpp"

#include <type_traits>
#include <utility>
#include <variant>

// Dispatch sparge to the qr_async_trload_sparge instances (K/V loaded straight into LDS). Those
// exist for gfx950 only, so this is opt-in: set it when every device target is gfx950.
#ifndef CK_TILE_SPARGE_USE_TRLOAD
#define CK_TILE_SPARGE_USE_TRLOAD 0
#endif

// pv-skip granularity of the qr_async_trload_sparge instances, from get_trload_tile() in the
// sparge codegen: each warp decides for its own Q rows (bm0 / rm0 = 128 / 4) and per K tile
// (bn0 = 64, half a 128-token routing block).
inline constexpr int kSpargeTrloadWarpQRows = 32;
inline constexpr int kSpargeTrloadKTileSize = 64;

namespace ck_tile {
inline bool is_load_tr_supported() { return is_gfx95_supported(); }
} // namespace ck_tile

struct FmhaSparseFwdFp16
{
};

struct FmhaSparseFwdBf16
{
};

template <typename DataType>
struct FmhaSparseFwdTypeConfig;

template <>
struct FmhaSparseFwdTypeConfig<FmhaSparseFwdFp16>
{
    using QDataType           = ck_tile::half_t;
    using KDataType           = ck_tile::half_t;
    using VDataType           = ck_tile::half_t;
    using SaccDataType        = float;
    using SMPLComputeDataType = float;
    using PDataType           = ck_tile::half_t;
    using OaccDataType        = float;
    using ODataType           = ck_tile::half_t;
    // Required by BlockFmhaPipelineProblem but unused.
    using BiasDataType          = ck_tile::half_t;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float;
};

template <>
struct FmhaSparseFwdTypeConfig<FmhaSparseFwdBf16>
{
    using QDataType           = ck_tile::bf16_t;
    using KDataType           = ck_tile::bf16_t;
    using VDataType           = ck_tile::bf16_t;
    using SaccDataType        = float;
    using SMPLComputeDataType = float;
    using PDataType           = ck_tile::bf16_t;
    using OaccDataType        = float;
    using ODataType           = ck_tile::bf16_t;
    // Required by BlockFmhaPipelineProblem but unused.
    using BiasDataType          = ck_tile::bf16_t;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float;
};

struct FmhaMasks
{
    using NoMask      = ck_tile::GenericAttentionMask<false>;
    using GenericMask = ck_tile::GenericAttentionMask<true, true>;
    using CausalMask  = ck_tile::GenericAttentionMask<true, false>;
};

// sparge_sage quantized type config: INT8 Q/K, FP8 V/P, bf16 O. Input (pre-quant) Q/K are bf16.
struct SpargeSageI8Fp8Bf16
{
    using InputDataType       = ck_tile::bf16_t; // original Q/K dtype (preprocess input)
    using QDataType           = ck_tile::int8_t;
    using KDataType           = ck_tile::int8_t;
    using VDataType           = ck_tile::fp8_t;
    using SaccDataType        = float;
    using SMPLComputeDataType = float;
    using PDataType           = ck_tile::fp8_t;
    using OaccDataType        = float;
    using ODataType           = ck_tile::bf16_t;
};

// sparge_sage fp8bf16 type config: FP8 Q/K (instead of INT8), FP8 V/P, bf16 O. gemm0 uses the
// fp8 MFMA warpgemm; preprocess/QK-quant emit fp8 with scale = absmax/fp8_max.
struct SpargeSageFp8Bf16
{
    using InputDataType       = ck_tile::bf16_t;
    using QDataType           = ck_tile::fp8_t;
    using KDataType           = ck_tile::fp8_t;
    using VDataType           = ck_tile::fp8_t;
    using SaccDataType        = float;
    using SMPLComputeDataType = float;
    using PDataType           = ck_tile::fp8_t;
    using OaccDataType        = float;
    using ODataType           = ck_tile::bf16_t;
};

// sparge_sage with INT8 Q/K and V/P left in the input float type (no V quantization), as the
// official SpargeAttn does on its fp16-PV kernels and the XPU operator always does.
struct SpargeSageI8Bf16
{
    using InputDataType       = ck_tile::bf16_t;
    using QDataType           = ck_tile::int8_t;
    using KDataType           = ck_tile::int8_t;
    using VDataType           = ck_tile::bf16_t;
    using SaccDataType        = float;
    using SMPLComputeDataType = float;
    using PDataType           = ck_tile::bf16_t;
    using OaccDataType        = float;
    using ODataType           = ck_tile::bf16_t;
};

struct SpargeSageI8Fp16
{
    using InputDataType       = ck_tile::half_t;
    using QDataType           = ck_tile::int8_t;
    using KDataType           = ck_tile::int8_t;
    using VDataType           = ck_tile::half_t;
    using SaccDataType        = float;
    using SMPLComputeDataType = float;
    using PDataType           = ck_tile::half_t;
    using OaccDataType        = float;
    using ODataType           = ck_tile::half_t;
};

enum class sparse_attn_mode
{
    batch = 0,
    group = 1
};

struct fmha_jenga_fwd_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    // batch: one-hot block map [B,H,Q_blk,K_blk] (1=active)
    // group: fully packed [H, sum_b(q_blocks[b]*k_blocks[b])]
    const void* block_relation_onehot_ptr;
    void* o_ptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    float scale_s;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_o;

    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t mask_type;

    // Group-mode cu_seqlens (all nullptr in batch mode). cu_seqlen_*_ptr reserved
    // for ABI parity with 01_fmha; ignored by kernel today (no padded varlen).
    const void* seqstart_q_ptr  = nullptr;
    const void* seqstart_k_ptr  = nullptr;
    const void* seqlen_q_ptr    = nullptr; // optional override of seqstart_*_ptr deltas
    const void* seqlen_k_ptr    = nullptr;
    const void* cu_seqlen_q_ptr = nullptr;
    const void* cu_seqlen_k_ptr = nullptr;

    // Group-mode block offset tables.
    const void* seqstart_q_block_ptr  = nullptr;
    const void* mask_batch_offset_ptr = nullptr;

    // ALIBI: bias_ptr = [nhead] (rank=1) or [1] (rank=0) slope buffer.
    const void* bias_ptr               = nullptr;
    ck_tile::index_t stride_bias       = 0;
    ck_tile::index_t nhead_stride_bias = 0;
    ck_tile::index_t batch_stride_bias = 0;

    float logits_soft_cap = 0.0f; // NO_BIAS only
};

struct fmha_vsa_fwd_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    // batch: int32 LUT [B,H,Q_blk,K_blk] (delta-encoded K-block indices)
    // group: fully packed [H, sum_b(q_blocks[b]*k_blocks[b])]
    const void* lut_ptr;
    // batch: int32 valid count [B,H,Q_blk]
    // group: fully packed [H, sum_b(q_blocks[b])] indexed via seqstart_q_block_ptr
    const void* valid_block_num_ptr;
    void* o_ptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    float scale_s;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_o;

    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t mask_type;

    // Group-mode cu_seqlens (all nullptr in batch mode). cu_seqlen_*_ptr reserved
    // for ABI parity with 01_fmha; ignored by kernel today (no padded varlen).
    const void* seqstart_q_ptr  = nullptr;
    const void* seqstart_k_ptr  = nullptr;
    const void* seqlen_q_ptr    = nullptr; // optional override of seqstart_*_ptr deltas
    const void* seqlen_k_ptr    = nullptr;
    const void* cu_seqlen_q_ptr = nullptr;
    const void* cu_seqlen_k_ptr = nullptr;

    // Group-mode block offset tables. seqstart_q_block_ptr also offsets valid_block_num_ptr.
    const void* seqstart_q_block_ptr  = nullptr;
    const void* mask_batch_offset_ptr = nullptr;

    const void* bias_ptr               = nullptr;
    ck_tile::index_t stride_bias       = 0;
    ck_tile::index_t nhead_stride_bias = 0;
    ck_tile::index_t batch_stride_bias = 0;

    float logits_soft_cap = 0.0f;
};

template <typename FmhaKernel>
auto fmha_fwd_create_kargs_and_grids(fmha_jenga_fwd_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = [&]() {
        if constexpr(FmhaKernel::kIsGroupMode)
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.block_relation_onehot_ptr,
                                         args.o_ptr,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_o,
                                         static_cast<const int32_t*>(args.seqstart_q_ptr),
                                         static_cast<const int32_t*>(args.seqstart_k_ptr),
                                         static_cast<const int32_t*>(args.seqlen_q_ptr),
                                         static_cast<const int32_t*>(args.seqlen_k_ptr),
                                         static_cast<const int32_t*>(args.seqstart_q_block_ptr),
                                         static_cast<const int32_t*>(args.mask_batch_offset_ptr),
                                         args.batch,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         args.bias_ptr,
                                         args.stride_bias,
                                         args.nhead_stride_bias,
                                         args.batch_stride_bias,
                                         args.logits_soft_cap);
        }
        else
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.block_relation_onehot_ptr,
                                         args.o_ptr,
                                         args.seqlen_q,
                                         args.seqlen_k,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_o,
                                         args.batch_stride_q,
                                         args.batch_stride_k,
                                         args.batch_stride_v,
                                         args.batch_stride_o,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         args.bias_ptr,
                                         args.stride_bias,
                                         args.nhead_stride_bias,
                                         args.batch_stride_bias,
                                         args.logits_soft_cap);
        }
    }();

    dim3 grids = FmhaKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v);
    return ck_tile::make_tuple(kargs, grids);
}

template <typename FmhaKernel>
auto fmha_fwd_create_kargs_and_grids(fmha_vsa_fwd_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = [&]() {
        if constexpr(FmhaKernel::kIsGroupMode)
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.lut_ptr,
                                         args.valid_block_num_ptr,
                                         args.o_ptr,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_o,
                                         static_cast<const int32_t*>(args.seqstart_q_ptr),
                                         static_cast<const int32_t*>(args.seqstart_k_ptr),
                                         static_cast<const int32_t*>(args.seqlen_q_ptr),
                                         static_cast<const int32_t*>(args.seqlen_k_ptr),
                                         static_cast<const int32_t*>(args.seqstart_q_block_ptr),
                                         static_cast<const int32_t*>(args.mask_batch_offset_ptr),
                                         args.batch,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         args.bias_ptr,
                                         args.stride_bias,
                                         args.nhead_stride_bias,
                                         args.batch_stride_bias,
                                         args.logits_soft_cap);
        }
        else
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.lut_ptr,
                                         args.valid_block_num_ptr,
                                         args.o_ptr,
                                         args.seqlen_q,
                                         args.seqlen_k,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_o,
                                         args.batch_stride_q,
                                         args.batch_stride_k,
                                         args.batch_stride_v,
                                         args.batch_stride_o,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         args.bias_ptr,
                                         args.stride_bias,
                                         args.nhead_stride_bias,
                                         args.batch_stride_bias,
                                         args.logits_soft_cap);
        }
    }();

    dim3 grids = FmhaKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v);
    return ck_tile::make_tuple(kargs, grids);
}

// Pattern-matching trait -- not used to instantiate the kernel directly.
template <ck_tile::index_t HDim_,
          typename DataType_,
          ck_tile::index_t kM0_,
          ck_tile::index_t kN0_,
          ck_tile::index_t kK0_,
          ck_tile::index_t kN1_,
          ck_tile::index_t kK1_,
          ck_tile::index_t kK0BlockLength_,
          bool kIsVLayoutRowMajor_,
          ck_tile::BlockFmhaPipelineEnum FmhaPipelineEnum_,
          bool kHasLogitsSoftCap_,
          typename FmhaMask_,
          bool kPadS_,
          bool kPadSK_,
          bool kPadD_,
          bool kPadDv_,
          bool kUseTrLoad_,
          bool kIsGroupMode_                        = false,
          ck_tile::BlockAttentionBiasEnum BiasEnum_ = ck_tile::BlockAttentionBiasEnum::NO_BIAS>
struct fmha_jenga_fwd_traits_
{
    static constexpr ck_tile::index_t HDim           = HDim_;
    using DataType                                   = ck_tile::remove_cvref_t<DataType_>;
    static constexpr ck_tile::index_t kM0            = kM0_;
    static constexpr ck_tile::index_t kN0            = kN0_;
    static constexpr ck_tile::index_t kK0            = kK0_;
    static constexpr ck_tile::index_t kN1            = kN1_;
    static constexpr ck_tile::index_t kK1            = kK1_;
    static constexpr ck_tile::index_t kK0BlockLength = kK0BlockLength_;
    static constexpr bool kIsVLayoutRowMajor         = kIsVLayoutRowMajor_;
    static constexpr auto FmhaPipelineEnum           = FmhaPipelineEnum_;
    static constexpr bool kHasLogitsSoftCap          = kHasLogitsSoftCap_;
    using FmhaMask                                   = ck_tile::remove_cvref_t<FmhaMask_>;
    static constexpr bool kPadS                      = kPadS_;
    static constexpr bool kPadSK                     = kPadSK_;
    static constexpr bool kPadD                      = kPadD_;
    static constexpr bool kPadDv                     = kPadDv_;
    static constexpr bool kUseTrLoad                 = kUseTrLoad_;
    static constexpr bool kIsGroupMode               = kIsGroupMode_;
    static constexpr auto BiasEnum                   = BiasEnum_;
};

struct fmha_jenga_fwd_traits
{
    int hdim_q;
    int hdim_v;
    std::string data_type;
    bool is_v_rowmajor;
    mask_enum mask_type;
    bool is_group_mode       = false;
    int bias_type            = 0;     // 0=no_bias, 1=elementwise, 2=alibi
    bool has_logits_soft_cap = false; // NO_BIAS only
};

float fmha_jenga_fwd(fmha_jenga_fwd_traits, fmha_jenga_fwd_args, const ck_tile::stream_config&);

template <typename Traits_>
float fmha_jenga_fwd_(const ck_tile::stream_config&, fmha_jenga_fwd_args);

// Sparge: preprocess -> mask prediction -> attention.
struct fmha_sparge_fwd_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    void* o_ptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    // Mask prediction hard-codes 1/sqrt(hdim_q); divergent scale_s desyncs LUT ranking.
    float scale_s;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_o;

    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t mask_type;

    // Preprocess block size (BLKK = BLKQ); attention uses its own compile-time tile.
    ck_tile::index_t pp_block_size = 0;
    // Group mode: K blocks of the longest sequence (selects the mask-prediction sort capacity).
    // 0 falls back to ceil(seqlen_k / pp_block_size).
    ck_tile::index_t max_k_blocks = 0;
    // smooth_k: per-channel global K mean km[B, Hk, D] (fp32) that centres K for the block
    // self-similarity gate. nullptr = no centring.
    const void* km_ptr = nullptr;

    ck_tile::index_t causal_type = 0;
    bool attention_sink          = false;

    const void* bias_ptr               = nullptr;
    ck_tile::index_t stride_bias       = 0;
    ck_tile::index_t nhead_stride_bias = 0;
    ck_tile::index_t batch_stride_bias = 0;

    float logits_soft_cap = 0.0f;

    // Internal -- codegen overwrites.
    const void* internal_lut_ptr = nullptr;
    const void* internal_vbn_ptr = nullptr;

    void* workspace_ptr = nullptr;

    float* sparsity_out = nullptr;

    sparge_hyperparam_args hp{};

    // Group-mode cu_seqlens (all nullptr in batch mode). cu_seqlen_*_ptr reserved
    // for ABI parity with 01_fmha; ignored by kernel today (no padded varlen).
    const void* seqstart_q_ptr  = nullptr;
    const void* seqstart_k_ptr  = nullptr;
    const void* seqlen_q_ptr    = nullptr; // optional override of seqstart_*_ptr deltas
    const void* seqlen_k_ptr    = nullptr;
    const void* cu_seqlen_q_ptr = nullptr;
    const void* cu_seqlen_k_ptr = nullptr;

    // Group-mode block offset tables. seqstart_q_block_ptr offsets q_means/q_sim/vbn;
    // seqstart_k_block_ptr offsets k_means/k_sim.
    const void* seqstart_q_block_ptr  = nullptr;
    const void* seqstart_k_block_ptr  = nullptr;
    const void* mask_batch_offset_ptr = nullptr;

    // Group-mode block totals (zero in batch mode); codegen uses these to size workspace.
    ck_tile::index_t total_q_blocks  = 0;
    ck_tile::index_t total_k_blocks  = 0;
    ck_tile::index_t total_qk_blocks = 0;
};

// Sparge workspace layout: [km | k_means | q_means | k_sim | q_sim | LUT | vbn].
struct sparge_workspace_layout
{
    std::size_t km_off, km_bytes;
    std::size_t k_means_off, k_means_bytes;
    std::size_t q_means_off, q_means_bytes;
    std::size_t k_sim_off, k_sim_bytes;
    std::size_t q_sim_off, q_sim_bytes;
    std::size_t lut_off, lut_bytes;
    std::size_t vbn_off, vbn_bytes;
    std::size_t total_bytes;
};

inline sparge_workspace_layout compute_sparge_workspace_layout(const fmha_sparge_fwd_args& a)
{
    const auto B   = static_cast<std::size_t>(a.batch);
    const auto Hk  = static_cast<std::size_t>(a.nhead_k);
    const auto Hq  = static_cast<std::size_t>(a.nhead_q);
    const auto D   = static_cast<std::size_t>(a.hdim_q);
    const auto BS  = a.pp_block_size;
    const auto N_k = static_cast<std::size_t>((a.seqlen_k + BS - 1) / BS);
    const auto N_q = static_cast<std::size_t>((a.seqlen_q + BS - 1) / BS);
    const bool sim = (a.hp.simthreshold > 0.0f);

    sparge_workspace_layout L{};
    std::size_t off = 0;
    L.km_off        = off;
    L.km_bytes      = a.hp.smooth_k ? B * Hk * D * sizeof(float) : 0;
    off += L.km_bytes;
    L.k_means_off   = off;
    L.k_means_bytes = B * Hk * N_k * D * sizeof(float);
    off += L.k_means_bytes;
    L.q_means_off   = off;
    L.q_means_bytes = B * Hq * N_q * D * sizeof(float);
    off += L.q_means_bytes;
    L.k_sim_off   = off;
    L.k_sim_bytes = sim ? B * Hk * N_k * sizeof(float) : 0;
    off += L.k_sim_bytes;
    L.q_sim_off   = off;
    L.q_sim_bytes = sim ? B * Hq * N_q * sizeof(float) : 0;
    off += L.q_sim_bytes;
    L.lut_off   = off;
    L.lut_bytes = B * Hq * N_q * N_k * sizeof(int32_t);
    off += L.lut_bytes;
    L.vbn_off   = off;
    L.vbn_bytes = B * Hq * N_q * sizeof(int32_t);
    off += L.vbn_bytes;
    L.total_bytes = off;
    return L;
}

// Group-mode shapes (head-major, packed by per-batch block totals; matches VSA):
//   km       : [B, Hk, D]                              (smooth_k only)
//   k_means  : [Hk, total_k_blocks, D]
//   q_means  : [Hq, total_q_blocks, D]
//   k_sim    : [Hk, total_k_blocks]
//   q_sim    : [Hq, total_q_blocks]
//   LUT      : [Hq, sum_b(q_blocks[b] * k_blocks[b])]  int32
//   vbn      : [Hq, total_q_blocks]                    int32
inline sparge_workspace_layout compute_sparge_workspace_layout_group(const fmha_sparge_fwd_args& a,
                                                                     int32_t total_q_blocks,
                                                                     int32_t total_k_blocks,
                                                                     int32_t total_qk_blocks)
{
    const auto B   = static_cast<std::size_t>(a.batch);
    const auto Hk  = static_cast<std::size_t>(a.nhead_k);
    const auto Hq  = static_cast<std::size_t>(a.nhead_q);
    const auto D   = static_cast<std::size_t>(a.hdim_q);
    const auto Tk  = static_cast<std::size_t>(total_k_blocks);
    const auto Tq  = static_cast<std::size_t>(total_q_blocks);
    const auto Tqk = static_cast<std::size_t>(total_qk_blocks);
    const bool sim = (a.hp.simthreshold > 0.0f);

    sparge_workspace_layout L{};
    std::size_t off = 0;
    L.km_off        = off;
    L.km_bytes      = a.hp.smooth_k ? B * Hk * D * sizeof(float) : 0;
    off += L.km_bytes;
    L.k_means_off   = off;
    L.k_means_bytes = Hk * Tk * D * sizeof(float);
    off += L.k_means_bytes;
    L.q_means_off   = off;
    L.q_means_bytes = Hq * Tq * D * sizeof(float);
    off += L.q_means_bytes;
    L.k_sim_off   = off;
    L.k_sim_bytes = sim ? Hk * Tk * sizeof(float) : 0;
    off += L.k_sim_bytes;
    L.q_sim_off   = off;
    L.q_sim_bytes = sim ? Hq * Tq * sizeof(float) : 0;
    off += L.q_sim_bytes;
    L.lut_off   = off;
    L.lut_bytes = Hq * Tqk * sizeof(int32_t);
    off += L.lut_bytes;
    L.vbn_off   = off;
    L.vbn_bytes = Hq * Tq * sizeof(int32_t);
    off += L.vbn_bytes;
    L.total_bytes = off;
    return L;
}

template <typename FmhaKernel>
auto fmha_fwd_create_kargs_and_grids(fmha_sparge_fwd_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = [&]() {
        if constexpr(FmhaKernel::kIsGroupMode)
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.o_ptr,
                                         args.internal_lut_ptr,
                                         args.internal_vbn_ptr,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_o,
                                         static_cast<const int32_t*>(args.seqstart_q_ptr),
                                         static_cast<const int32_t*>(args.seqstart_k_ptr),
                                         static_cast<const int32_t*>(args.seqlen_q_ptr),
                                         static_cast<const int32_t*>(args.seqlen_k_ptr),
                                         static_cast<const int32_t*>(args.seqstart_q_block_ptr),
                                         static_cast<const int32_t*>(args.mask_batch_offset_ptr),
                                         args.batch,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         args.hp.pvthreshd,
                                         args.hp.pvthreshd_per_head_ptr,
                                         args.bias_ptr,
                                         args.stride_bias,
                                         args.nhead_stride_bias,
                                         args.batch_stride_bias,
                                         args.logits_soft_cap);
        }
        else
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.o_ptr,
                                         args.internal_lut_ptr,
                                         args.internal_vbn_ptr,
                                         args.seqlen_q,
                                         args.seqlen_k,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_o,
                                         args.batch_stride_q,
                                         args.batch_stride_k,
                                         args.batch_stride_v,
                                         args.batch_stride_o,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         args.hp.pvthreshd,
                                         args.hp.pvthreshd_per_head_ptr,
                                         args.bias_ptr,
                                         args.stride_bias,
                                         args.nhead_stride_bias,
                                         args.batch_stride_bias,
                                         args.logits_soft_cap);
        }
    }();

    dim3 grids = FmhaKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v);
    return ck_tile::make_tuple(kargs, grids);
}

template <ck_tile::index_t HDim_,
          typename DataType_,
          ck_tile::index_t kM0_,
          ck_tile::index_t kN0_,
          ck_tile::index_t kK0_,
          ck_tile::index_t kN1_,
          ck_tile::index_t kK1_,
          ck_tile::index_t kK0BlockLength_,
          bool kIsVLayoutRowMajor_,
          ck_tile::BlockFmhaPipelineEnum FmhaPipelineEnum_,
          bool kHasLogitsSoftCap_,
          typename FmhaMask_,
          bool kPadS_,
          bool kPadSK_,
          bool kPadD_,
          bool kPadDv_,
          bool kIsGroupMode_                        = false,
          ck_tile::BlockAttentionBiasEnum BiasEnum_ = ck_tile::BlockAttentionBiasEnum::NO_BIAS,
          bool kHasPvSkip_                          = true>
struct fmha_sparge_fwd_traits_
{
    static constexpr ck_tile::index_t HDim           = HDim_;
    using DataType                                   = ck_tile::remove_cvref_t<DataType_>;
    static constexpr ck_tile::index_t kM0            = kM0_;
    static constexpr ck_tile::index_t kN0            = kN0_;
    static constexpr ck_tile::index_t kK0            = kK0_;
    static constexpr ck_tile::index_t kN1            = kN1_;
    static constexpr ck_tile::index_t kK1            = kK1_;
    static constexpr ck_tile::index_t kK0BlockLength = kK0BlockLength_;
    static constexpr bool kIsVLayoutRowMajor         = kIsVLayoutRowMajor_;
    static constexpr auto FmhaPipelineEnum           = FmhaPipelineEnum_;
    static constexpr bool kHasLogitsSoftCap          = kHasLogitsSoftCap_;
    using FmhaMask                                   = ck_tile::remove_cvref_t<FmhaMask_>;
    static constexpr bool kPadS                      = kPadS_;
    static constexpr bool kPadSK                     = kPadSK_;
    static constexpr bool kPadD                      = kPadD_;
    static constexpr bool kPadDv                     = kPadDv_;
    static constexpr bool kIsGroupMode               = kIsGroupMode_;
    static constexpr auto BiasEnum                   = BiasEnum_;
    // false: the instance has no stage-2 (pvthreshd) filter and only serves pvthreshd == 0.
    static constexpr bool kHasPvSkip = kHasPvSkip_;
};

using fmha_sparge_fwd_traits = fmha_jenga_fwd_traits;

float fmha_sparge_fwd(fmha_sparge_fwd_traits, fmha_sparge_fwd_args, const ck_tile::stream_config&);

template <typename Traits_>
float fmha_sparge_fwd_(const ck_tile::stream_config&, fmha_sparge_fwd_args);

template <ck_tile::index_t HDim_,
          typename DataType_,
          ck_tile::index_t kM0_,
          ck_tile::index_t kN0_,
          ck_tile::index_t kK0_,
          ck_tile::index_t kN1_,
          ck_tile::index_t kK1_,
          ck_tile::index_t kK0BlockLength_,
          bool kIsVLayoutRowMajor_,
          ck_tile::BlockFmhaPipelineEnum FmhaPipelineEnum_,
          bool kHasLogitsSoftCap_,
          typename FmhaMask_,
          bool kPadS_,
          bool kPadSK_,
          bool kPadD_,
          bool kPadDv_,
          bool kUseTrLoad_,
          bool kIsGroupMode_                        = false,
          ck_tile::BlockAttentionBiasEnum BiasEnum_ = ck_tile::BlockAttentionBiasEnum::NO_BIAS>
using fmha_vsa_fwd_traits_ = fmha_jenga_fwd_traits_<HDim_,
                                                    DataType_,
                                                    kM0_,
                                                    kN0_,
                                                    kK0_,
                                                    kN1_,
                                                    kK1_,
                                                    kK0BlockLength_,
                                                    kIsVLayoutRowMajor_,
                                                    FmhaPipelineEnum_,
                                                    kHasLogitsSoftCap_,
                                                    FmhaMask_,
                                                    kPadS_,
                                                    kPadSK_,
                                                    kPadD_,
                                                    kPadDv_,
                                                    kUseTrLoad_,
                                                    kIsGroupMode_,
                                                    BiasEnum_>;

using fmha_vsa_fwd_traits = fmha_jenga_fwd_traits;

float fmha_vsa_fwd(fmha_vsa_fwd_traits, fmha_vsa_fwd_args, const ck_tile::stream_config&);

template <typename Traits_>
float fmha_vsa_fwd_(const ck_tile::stream_config&, fmha_vsa_fwd_args);

// sparge_sage (quantized sparge): batch + group, causal/sliding-window mask, ALIBI/elementwise
// bias, all four qscale granularities, INT8 or FP8 Q/K (i8fp8bf16 / fp8bf16), hdim128. Reuses the
// sparge fused preprocess + mask prediction, then runs the quantized sage attention pipeline.
// V is host-quantized FP8 with per-channel v_descale.
//
// Routing geometry follows the official SpargeAttn sage2 kernels: K blocks of 64 tokens, Q blocks
// of 128 tokens (or 256, the Intel XPU operator's geometry). The attention kernel works on
// 128-token Q tiles and 64-token K tiles, so the Q preprocess (means + quant) always runs on
// 128-token blocks; with q_block_size = 256 the pairs of 128-token means are merged into the
// 256-token means the mask prediction scores, and two Q tiles share one LUT row.
inline constexpr ck_tile::index_t kSpargeSageQTileSize     = 128;  // Q tile / Q preprocess block
inline constexpr ck_tile::index_t kSpargeSageKBlockSize    = 64;   // K tile == K routing block
inline constexpr ck_tile::index_t kSpargeSageMaxSortBlocks = 1024; // mask-prediction K capacity

struct fmha_sparge_sage_fwd_args
{
    const void* q_ptr; // original fp16/bf16 (for preprocess)
    const void* k_ptr;
    const void* v_ptr; // FP8 (host-quantized)
    void* o_ptr;

    const void* v_descale_ptr; // [batch, nhead_k, hdim_v] per-channel

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    float scale_s;

    // Strides of the original fp16/bf16 Q/K (for preprocess), the FP8 V, and O.
    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_o;

    // Routing block sizes in tokens. q_block_size: 128 or 256 (256 requires the cosine-similarity
    // gate off, hp.simthreshold <= 0). k_block_size: 64.
    ck_tile::index_t q_block_size = kSpargeSageQTileSize;
    ck_tile::index_t k_block_size = kSpargeSageKBlockSize;

    // Causal / generic mask (no-mask: window_size_left=-1, window_size_right=-1, mask_type=0).
    ck_tile::index_t causal_type       = 0; // 0:no, 1:top-left, 2:bottom-right
    ck_tile::index_t window_size_left  = -1;
    ck_tile::index_t window_size_right = -1;
    ck_tile::index_t mask_type         = 0; // ck_tile::GenericAttentionMaskEnum

    // Attention sink: force-include the first K block in selection (shared mask-pred feature).
    bool attention_sink = false;

    // Gemma-style logits soft-cap (0 = disabled; NO_BIAS only). Matches sparge.
    float logits_soft_cap = 0.0f;

    // v_descale layout strides (matches sageattn per-channel).
    ck_tile::index_t nhead_stride_v_descale = 0;
    ck_tile::index_t batch_stride_v_descale = 0;

    // Tokens per Q / K quant scale: TileSageAttnTraits::kBlockScaleSize{Q,K} of the qscale mode,
    // the K one capped at k_block_size (a scale never spans two K blocks). PERWARP: Q=32, K=64.
    ck_tile::index_t block_scale_size_q = 32;
    ck_tile::index_t block_scale_size_k = 64;

    void* workspace_ptr = nullptr;

    // smooth_k: per-channel global K-mean km[B, Hk, D] (fp32). When non-null the K quant centers
    // K by km before quantizing (official SpargeAttn); nullptr disables. Q is never centered.
    const void* km_ptr = nullptr;

    // Bias buffer. ALIBI: slope array (rank-1 [nhead] => stride_bias=0; rank-2 =>
    // stride_bias=nhead). ELEMENTWISE: dense [.., Sq, Sk]; stride_bias = Sk row stride, nhead/batch
    // strides select plane.
    const void* bias_ptr               = nullptr;
    ck_tile::index_t stride_bias       = 0;
    ck_tile::index_t nhead_stride_bias = 0;
    ck_tile::index_t batch_stride_bias = 0;

    sparge_hyperparam_args hp{};

    // Group / varlen mode (batch leaves all nullptr / 0). seqstart token tables + packed block
    // tables; total_*_blocks size the packed means/LUT/VBN/int8/scale workspaces. The block tables
    // count routing blocks: ceil(seqlen_q[b] / q_block_size) and ceil(seqlen_k[b] / k_block_size).
    const void* seqstart_q_ptr        = nullptr;
    const void* seqstart_k_ptr        = nullptr;
    const void* seqlen_q_ptr          = nullptr;
    const void* seqlen_k_ptr          = nullptr;
    const void* seqstart_q_block_ptr  = nullptr;
    const void* seqstart_k_block_ptr  = nullptr;
    const void* mask_batch_offset_ptr = nullptr;
    ck_tile::index_t total_q_blocks   = 0;
    ck_tile::index_t total_k_blocks   = 0;
    ck_tile::index_t total_qk_blocks  = 0;
    ck_tile::index_t total_q_tokens   = 0;
    ck_tile::index_t total_k_tokens   = 0;
};

// sparge_sage workspace adds quant Q/K + per-warp scales after the sparge region:
// [k_means | q_means | k_sim | q_sim | lut | vbn | q_pp_means | q_quant | k_quant | q_scale |
//  k_scale]. Block counts in the base region are routing blocks (q_block_size / k_block_size).
struct sparge_sage_workspace_layout
{
    sparge_workspace_layout base; // k_means .. vbn (km unused here)
    // Q means of the 128-token preprocess blocks. Aliases base.q_means for q_block_size == 128;
    // a separate region (merged into base.q_means before mask prediction) for 256.
    std::size_t q_pp_means_off, q_pp_means_bytes;
    std::size_t q_quant_off, q_quant_bytes;
    std::size_t k_quant_off, k_quant_bytes;
    std::size_t q_scale_off, q_scale_bytes;
    std::size_t k_scale_off, k_scale_bytes;
    std::size_t num_block_scale_q, num_block_scale_k; // per (batch, head) row count
    std::size_t total_bytes;
};

// Q preprocess blocks (128 tokens) per Q routing block: 1 or 2.
inline ck_tile::index_t sparge_sage_q_tiles_per_block(const fmha_sparge_sage_fwd_args& a)
{
    return a.q_block_size / kSpargeSageQTileSize;
}

// Base region [k_means | q_means | k_sim | q_sim | lut | vbn] from element counts: nk / nq are
// the K / Q block rows over all (batch, head), nqk the LUT entries.
inline sparge_workspace_layout
sparge_sage_base_layout(std::size_t nk, std::size_t nq, std::size_t nqk, std::size_t hdim, bool sim)
{
    sparge_workspace_layout L{};
    std::size_t off = 0;
    L.km_off        = off;
    L.km_bytes      = 0;
    L.k_means_off   = off;
    L.k_means_bytes = nk * hdim * sizeof(float);
    off += L.k_means_bytes;
    L.q_means_off   = off;
    L.q_means_bytes = nq * hdim * sizeof(float);
    off += L.q_means_bytes;
    L.k_sim_off   = off;
    L.k_sim_bytes = sim ? nk * sizeof(float) : 0;
    off += L.k_sim_bytes;
    L.q_sim_off   = off;
    L.q_sim_bytes = sim ? nq * sizeof(float) : 0;
    off += L.q_sim_bytes;
    L.lut_off   = off;
    L.lut_bytes = nqk * sizeof(int32_t);
    off += L.lut_bytes;
    L.vbn_off   = off;
    L.vbn_bytes = nq * sizeof(int32_t);
    off += L.vbn_bytes;
    L.total_bytes = off;
    return L;
}

inline sparge_sage_workspace_layout
compute_sparge_sage_workspace_layout(const fmha_sparge_sage_fwd_args& a)
{
    const auto B  = static_cast<std::size_t>(a.batch);
    const auto Hq = static_cast<std::size_t>(a.nhead_q);
    const auto Hk = static_cast<std::size_t>(a.nhead_k);
    const auto D  = static_cast<std::size_t>(a.hdim_q);
    const auto Sq = static_cast<std::size_t>(a.seqlen_q);
    const auto Sk = static_cast<std::size_t>(a.seqlen_k);
    const auto Nk = (Sk + static_cast<std::size_t>(a.k_block_size) - 1) / a.k_block_size;
    const auto Nq = (Sq + static_cast<std::size_t>(a.q_block_size) - 1) / a.q_block_size;
    const auto Nqpp =
        (Sq + static_cast<std::size_t>(kSpargeSageQTileSize) - 1) / kSpargeSageQTileSize;
    const bool sim   = (a.hp.simthreshold > 0.0f); // size sim buffers when sim selection is on
    const bool merge = sparge_sage_q_tiles_per_block(a) > 1;

    sparge_sage_workspace_layout L{};
    L.base          = sparge_sage_base_layout(B * Hk * Nk, B * Hq * Nq, B * Hq * Nq * Nk, D, sim);
    std::size_t off = L.base.total_bytes;

    L.q_pp_means_off   = merge ? off : L.base.q_means_off;
    L.q_pp_means_bytes = B * Hq * Nqpp * D * sizeof(float);
    if(merge)
        off += L.q_pp_means_bytes;

    L.num_block_scale_q =
        (Sq + static_cast<std::size_t>(a.block_scale_size_q) - 1) / a.block_scale_size_q;
    L.num_block_scale_k =
        (Sk + static_cast<std::size_t>(a.block_scale_size_k) - 1) / a.block_scale_size_k;

    L.q_quant_off   = off;
    L.q_quant_bytes = B * Hq * Sq * D * sizeof(int8_t);
    off += L.q_quant_bytes;
    L.k_quant_off   = off;
    L.k_quant_bytes = B * Hk * Sk * D * sizeof(int8_t);
    off += L.k_quant_bytes;
    L.q_scale_off   = off;
    L.q_scale_bytes = B * Hq * L.num_block_scale_q * sizeof(float);
    off += L.q_scale_bytes;
    L.k_scale_off   = off;
    L.k_scale_bytes = B * Hk * L.num_block_scale_k * sizeof(float);
    off += L.k_scale_bytes;
    L.total_bytes = off;
    return L;
}

// Group-mode sparge_sage workspace. The base (means/LUT/VBN) is packed batch-outer/head-mid by
// routing block like the sparge group layout; the rest packs:
//   q_pp_means: [Hq, total_q_blocks * tiles_per_block, D] (q_block_size == 256 only)
//   q_quant : [Hq, total_q_tokens, D] quant (mirrors packed [1,Hq,total_q,D] input)
//   k_quant : [Hk, total_k_tokens, D] quant
//   q_scale: [Hq, total_q_blocks * (q_block_size/block_scale_size_q)] float  (block-packed)
//   k_scale: [Hk, total_k_blocks * (k_block_size/block_scale_size_k)] float
// q/k_scale are packed batch-outer/head-mid by block (matching means/LUT), so the attention
// kernel reads a contiguous per-(batch,head) scale run indexed by row / abs-pos / tps.
inline sparge_sage_workspace_layout
compute_sparge_sage_workspace_layout_group(const fmha_sparge_sage_fwd_args& a)
{
    const auto Hq    = static_cast<std::size_t>(a.nhead_q);
    const auto Hk    = static_cast<std::size_t>(a.nhead_k);
    const auto D     = static_cast<std::size_t>(a.hdim_q);
    const auto Tqt   = static_cast<std::size_t>(a.total_q_tokens);
    const auto Tkt   = static_cast<std::size_t>(a.total_k_tokens);
    const auto Tqb   = static_cast<std::size_t>(a.total_q_blocks);
    const auto Tkb   = static_cast<std::size_t>(a.total_k_blocks);
    const auto Tqk   = static_cast<std::size_t>(a.total_qk_blocks);
    const auto tpb   = static_cast<std::size_t>(sparge_sage_q_tiles_per_block(a));
    const auto spb_q = static_cast<std::size_t>(a.q_block_size / a.block_scale_size_q);
    const auto spb_k = static_cast<std::size_t>(a.k_block_size / a.block_scale_size_k);
    const bool sim   = (a.hp.simthreshold > 0.0f); // size sim buffers when sim selection is on
    const bool merge = tpb > 1;

    sparge_sage_workspace_layout L{};
    L.base          = sparge_sage_base_layout(Hk * Tkb, Hq * Tqb, Hq * Tqk, D, sim);
    std::size_t off = L.base.total_bytes;

    L.q_pp_means_off   = merge ? off : L.base.q_means_off;
    L.q_pp_means_bytes = Hq * Tqb * tpb * D * sizeof(float);
    if(merge)
        off += L.q_pp_means_bytes;

    L.num_block_scale_q = spb_q; // unused in group attention path (block-packed); kept for parity
    L.num_block_scale_k = spb_k;

    L.q_quant_off   = off;
    L.q_quant_bytes = Hq * Tqt * D * sizeof(int8_t);
    off += L.q_quant_bytes;
    L.k_quant_off   = off;
    L.k_quant_bytes = Hk * Tkt * D * sizeof(int8_t);
    off += L.k_quant_bytes;
    L.q_scale_off   = off;
    L.q_scale_bytes = Hq * Tqb * spb_q * sizeof(float);
    off += L.q_scale_bytes;
    L.k_scale_off   = off;
    L.k_scale_bytes = Hk * Tkb * spb_k * sizeof(float);
    off += L.k_scale_bytes;
    L.total_bytes = off;
    return L;
}

template <ck_tile::index_t HDim_,
          typename InputDataType_,
          ck_tile::BlockSageAttentionQuantScaleEnum QScale_,
          bool kHasMask_                            = false,
          bool kIsGroupMode_                        = false,
          ck_tile::BlockAttentionBiasEnum BiasEnum_ = ck_tile::BlockAttentionBiasEnum::NO_BIAS,
          bool kQKFp8_                              = false,
          bool kVFloat_                             = false>
struct fmha_sparge_sage_fwd_traits_
{
    static constexpr ck_tile::index_t HDim = HDim_;
    using InputDataType                    = ck_tile::remove_cvref_t<InputDataType_>;
    static constexpr auto QScale           = QScale_;
    static constexpr bool kHasMask         = kHasMask_;
    static constexpr bool kIsGroupMode     = kIsGroupMode_;
    static constexpr auto BiasEnum         = BiasEnum_;
    // false: INT8 Q/K (i8fp8bf16). true: FP8 Q/K (fp8bf16).
    static constexpr bool kQKFp8 = kQKFp8_;
    // false: per-channel FP8 V. true: V stays in InputDataType (i8bf16 / i8fp16).
    static constexpr bool kVFloat = kVFloat_;
};

struct fmha_sparge_sage_fwd_traits
{
    int hdim_q;
    int hdim_v;
    std::string data_type; // "i8fp8bf16", "fp8bf16", "i8bf16" or "i8fp16"
    std::string qscale;    // "perwarp"
    bool is_group_mode = false;
    bool has_mask      = false;
    int bias_type      = 0; // 0=no_bias, 2=alibi (1=elementwise BLOCKED)
};

float fmha_sparge_sage_fwd(fmha_sparge_sage_fwd_traits,
                           fmha_sparge_sage_fwd_args,
                           const ck_tile::stream_config&);

template <typename Traits_>
float fmha_sparge_sage_fwd_(const ck_tile::stream_config&, fmha_sparge_sage_fwd_args);
