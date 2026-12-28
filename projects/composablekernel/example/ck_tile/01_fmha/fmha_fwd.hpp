// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/fmha.hpp"

#include "bias.hpp"
#include "mask.hpp"
#include "quant.hpp"
#include "rotary.hpp"

#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

struct FmhaFwdFp32
{
};

struct FmhaFwdFp16
{
};

struct FmhaFwdBf16
{
};

struct FmhaFwdFp8
{
};

struct FmhaFwdBf8
{
};

struct FmhaFwdFp8Fp16
{
};

struct FmhaFwdFp8Bf16
{
};

struct FmhaFwdMxFp8
{
};

struct FmhaFwdMxFp8Bf16
{
};

struct FmhaFwdMxFp4
{
};

template <typename DataType>
struct FmhaFwdTypeConfig;

template <>
struct FmhaFwdTypeConfig<FmhaFwdFp32>
{
    using QDataType             = float;
    using KDataType             = float;
    using VDataType             = float;
    using BiasDataType          = float;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType             = float; // data type for A matrix of second gemm
    using OaccDataType          = float; // data type for second gemm accumulation
    using ODataType             = float;
};

template <>
struct FmhaFwdTypeConfig<FmhaFwdFp16>
{
    using QDataType             = ck_tile::half_t;
    using KDataType             = ck_tile::half_t;
    using VDataType             = ck_tile::half_t;
    using BiasDataType          = ck_tile::half_t;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType             = ck_tile::half_t; // data type for A matrix of second gemm
    using OaccDataType          = float;           // data type for second gemm accumulation
    using ODataType             = ck_tile::half_t;
};

template <>
struct FmhaFwdTypeConfig<FmhaFwdBf16>
{
    using QDataType             = ck_tile::bf16_t;
    using KDataType             = ck_tile::bf16_t;
    using VDataType             = ck_tile::bf16_t;
    using BiasDataType          = ck_tile::bf16_t;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType             = ck_tile::bf16_t; // data type for A matrix of second gemm
    using OaccDataType          = float;           // data type for second gemm accumulation
    using ODataType             = ck_tile::bf16_t;
};

template <>
struct FmhaFwdTypeConfig<FmhaFwdFp8>
{
    using QDataType             = ck_tile::fp8_t;
    using KDataType             = ck_tile::fp8_t;
    using VDataType             = ck_tile::fp8_t;
    using BiasDataType          = float;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType             = ck_tile::fp8_t; // data type for A matrix of second gemm
    using OaccDataType          = float;          // data type for second gemm accumulation
    using ODataType             = float;
};

template <>
struct FmhaFwdTypeConfig<FmhaFwdBf8>
{
    using QDataType             = ck_tile::bf8_t;
    using KDataType             = ck_tile::bf8_t;
    using VDataType             = ck_tile::bf8_t;
    using BiasDataType          = ck_tile::bf8_t;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType             = ck_tile::bf8_t; // data type for A matrix of second gemm
    using OaccDataType          = float;          // data type for second gemm accumulation
    using ODataType             = ck_tile::bf8_t;
};

template <>
struct FmhaFwdTypeConfig<FmhaFwdFp8Bf16>
{
    using QDataType             = ck_tile::fp8_t;
    using KDataType             = ck_tile::fp8_t;
    using VDataType             = ck_tile::fp8_t;
    using BiasDataType          = float;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType             = ck_tile::fp8_t; // data type for A matrix of second gemm
    using OaccDataType          = float;          // data type for second gemm accumulation
    using ODataType             = ck_tile::bf16_t;
};

template <>
struct FmhaFwdTypeConfig<FmhaFwdMxFp8>
{
    using QDataType             = ck_tile::fp8_t;
    using KDataType             = ck_tile::fp8_t;
    using VDataType             = ck_tile::fp8_t;
    using BiasDataType          = float;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType             = ck_tile::fp8_t; // data type for A matrix of second gemm
    using OaccDataType          = float;          // data type for second gemm accumulation
    using ODataType             = float;

    using QScaleDataType = ck_tile::e8m0_t;
    using KScaleDataType = ck_tile::e8m0_t;
    using VScaleDataType = ck_tile::e8m0_t;
    using PScaleDataType = ck_tile::e8m0_t;

    static constexpr ck_tile::index_t kQKScaleGranularity = 32;
    static constexpr ck_tile::index_t kVScaleGranularity  = 32;
};

// MXFP8 inputs with a BF16 output (gfx125x qr_tdm and qr_tdm_fp8_sched).
template <>
struct FmhaFwdTypeConfig<FmhaFwdMxFp8Bf16> : FmhaFwdTypeConfig<FmhaFwdMxFp8>
{
    using ODataType = ck_tile::bf16_t;
};

template <>
struct FmhaFwdTypeConfig<FmhaFwdMxFp4>
{
    using QDataType             = ck_tile::pk_fp4_t;
    using KDataType             = ck_tile::pk_fp4_t;
    using VDataType             = ck_tile::pk_fp4_t;
    using BiasDataType          = float;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float; // data type for lse(logsumexp L_j = max_j + log(l_j))
    using SaccDataType          = float; // data type for first gemm accumulation
    using SMPLComputeDataType   = float; // data type for reduction, softmax
    using PDataType =
        ck_tile::pk_fp6x16_t; // data type for A matrix of second gemm (pk_fp4_t or pk_fp6x16_t, use
                              // pk_fp6x16_t for higher precision for free)
    using OaccDataType = float; // data type for second gemm accumulation
    using ODataType    = float;

    using QScaleDataType = ck_tile::e8m0_t;
    using KScaleDataType = ck_tile::e8m0_t;
    using VScaleDataType = ck_tile::e8m0_t;
    using PScaleDataType = ck_tile::e8m0_t;

    static constexpr ck_tile::index_t kQKScaleGranularity = 32;
    static constexpr ck_tile::index_t kVScaleGranularity  = 32;
};

struct FmhaMasks
{
    using NoMask      = ck_tile::GenericAttentionMask<false>;
    using GenericMask = ck_tile::GenericAttentionMask<true, true>;
    using CausalMask  = ck_tile::GenericAttentionMask<true, false>;
};

// runtime args, some will passed to karg, some will used to compute grids/blocks
struct fmha_fwd_args
{
    std::string* selected_kernel_name = nullptr;

    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* bias_ptr; // bias or alibi_slope pointer
    const void* q_descale_ptr;
    // With BLOCKSCALE and no bias on gfx1250 the K descale scales the softmax exponent as a
    // plain float, so it must be positive; zero is clamped to a tiny positive value, keeping
    // masked scores at -inf. With bias, qr_tdm multiplies the scores by it unmodified.
    const void* k_descale_ptr;
    // With BLOCKSCALE on gfx1250 the V descale rides an E8M0 scale operand, which keeps
    // only the exponent: a value that is not a power of two is truncated toward zero
    // (1.9 becomes 1.0), silently. Snap the scale to a power of two before quantizing and
    // quantize with that same value. The caller must guarantee this; neither the kernel
    // nor fmha_fwd() can validate it (the pointer is device memory).
    const void* v_descale_ptr;
    void* rand_val_ptr;
    void* lse_ptr;
    void* o_ptr;

    // Usage notes for sequence length pointer parameters:
    //
    // [Note: Define "Group mode" vs "Batch mode" here if possible, e.g., "Group mode handles
    // MQA/GQA..."]
    //
    // With padding:
    //   Group mode:
    //     - seqstart_q_ptr, seqstart_k_ptr: Record cumulative physical (including padding) sequence
    //     lengths. [array size: batch + 1]
    //     - seqlen_q_ptr/seqlen_k_ptr: Records logical (excluding padding) length for each
    //     sequence. [array size: batch]
    //     - cu_seqlen_q_ptr/cu_seqlen_k_ptr: Records cumulative logical (excluding padding)
    //     sequence lengths. [array size: batch + 1]
    //     - seqlen_q_ptr (per-sequence) and cu_seqlen_q_ptr (cumulative logical) are mutually
    //     exclusive. Use one set, not both.
    //
    //   Batch mode:
    //     - cu_seqlen_q_ptr/cu_seqlen_k_ptr: Records cumulative logical (excluding padding)
    //     sequence lengths. [array size: batch + 1]
    //     - seqstart_* and seqlen_* pointers must be nullptr.
    //
    // Without padding:
    //   (Note: Physical length equals logical length)
    //
    //   Group mode:
    //     - seqstart_q_ptr, seqstart_k_ptr: Record cumulative physical sequence lengths. [array
    //     size: batch + 1]
    //     - seqlen_q_ptr/seqlen_k_ptr and cu_seqlen_q_ptr/cu_seqlen_k_ptr must be nullptr.
    //
    //   Batch mode:
    //     - All sequence length pointers (seqstart_*, seqlen_*, cu_seqlen_*) must be nullptr.
    //
    const void* seqstart_q_ptr =
        nullptr; // Cumulative physical sequence length array [batch + 1]. (Used in Group mode)
    const void* seqstart_k_ptr =
        nullptr; // Cumulative physical sequence length array [batch + 1]. (Used in Group mode)
    const void* seqlen_q_ptr = nullptr;    // Per-sequence logical (excluding padding) length array
                                           // [batch]. (Used in Group mode with padding)
    const void* seqlen_k_ptr = nullptr;    // Per-sequence logical (excluding padding) length array
                                           // [batch]. (Used in Group mode with padding)
    const void* cu_seqlen_q_ptr = nullptr; // Cumulative logical (excluding padding) sequence length
                                           // array [batch + 1]. (Used with padding)
    const void* cu_seqlen_k_ptr = nullptr; // Cumulative logical (excluding padding) sequence length
                                           // array [batch + 1]. (Used with padding)
    const void* block_scale_seqstart_q_ptr;
    const void* block_scale_seqstart_k_ptr;
    const void* seqstart_v_scale_ptr;
    const void* sink_ptr;

    ck_tile::index_t seqlen_q;
    // Batch: K length per sequence. Group: total physical K rows, used by the
    // qr_tdm_sched tile selector as an average-length tuning hint. The kernel
    // obtains each group's logical K length from its sequence metadata above.
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;
    ck_tile::index_t num_head_q_total = 0;
    ck_tile::index_t head_start       = 0;

    float scale_s; // Must be > 0; the example runner maps 0 to 1/sqrt(hdim_q) before calling.
    float logits_soft_cap;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_bias; // if alibi, b*h need set this to h, 1*h need set this to 0
    ck_tile::index_t stride_randval;
    ck_tile::index_t stride_o;
    ck_tile::index_t stride_q_descale;
    ck_tile::index_t stride_k_descale;
    ck_tile::index_t stride_v_descale;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_bias;
    ck_tile::index_t nhead_stride_randval;
    ck_tile::index_t nhead_stride_lse;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t nhead_stride_q_descale;
    ck_tile::index_t nhead_stride_k_descale;
    ck_tile::index_t nhead_stride_v_descale;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_bias;
    ck_tile::index_t batch_stride_randval;
    ck_tile::index_t batch_stride_lse;
    ck_tile::index_t batch_stride_o;
    ck_tile::index_t batch_stride_q_descale;
    ck_tile::index_t batch_stride_k_descale;
    ck_tile::index_t batch_stride_v_descale;

    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t sink_size;
    ck_tile::index_t mask_type;
    ck_tile::index_t min_seqlen_q;

    float p_drop;
    bool s_randval;

    std::variant<std::pair<uint64_t, uint64_t>, std::pair<const void*, const void*>>
        drop_seed_offset;

    ck_tile::index_t block_scale_size_q;
    ck_tile::index_t block_scale_size_kv;

    // Optional fp32 per-row max logits: the max of scale_s * q.k over the unmasked keys, excluding
    // the sink; -inf for fully masked rows. Same layout and strides as lse_ptr. Setting it selects
    // the instances that store them (kStoreMaxLogits); fmha_fwd returns -1 if none matches.
    void* max_logits_ptr = nullptr;
};

struct fmha_fwd_pagedkv_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* bias_ptr; // bias or alibi_slope pointer
    void* lse_ptr;
    void* o_ptr;

    void* block_table_ptr;
    ck_tile::index_t batch_stride_block_table; // only used if 'block_table_ptr' is not nullptr
    ck_tile::index_t page_block_size;          // only used if 'block_table_ptr' is not nullptr
    bool is_gappy; // differentiate seqstart_k_ptr usage. only used if 'block_table_ptr' is not
                   // nullptr.

    const void* cache_batch_idx;

    // the real seqlen_q & seqlen_k are decided by following:
    // batch mode: seqlen_q = kargs.seqlen_q
    //             seqlen_k = kargs.seqlen_k
    // group mode: seqlen_q = kargs.seqstart_q_ptr[b + 1] - kargs.seqstart_q_ptr[b]
    //             seqlen_k = kargs.seqstart_k_ptr[b + 1] - kargs.seqstart_k_ptr[b]
    //                      or kargs.seqlen_k_ptr[b]
    //
    // batch mode (kvcache):
    //             seqlen_q = kargs.seqlen_q
    //             seqlen_k = kargs.seqlen_k_ptr[b]
    // group mode (kvcache):
    //             seqlen_q = kargs.seqstart_q_ptr[b + 1] - kargs.seqstart_q_ptr[b]
    //
    //     when is_gappy=true:
    //             seqlen_k = kargs.seqlen_k_ptr[b]
    //             seqstart_k_ptr[b] now store local offset of each batch
    //
    //     when is_gappy=false:
    //             seqlen_k = kargs.seqstart_k_ptr[b + 1] - kargs.seqstart_k_ptr[b]
    //                      or kargs.seqlen_k_ptr[b]
    const void* seqstart_q_ptr;
    const void* seqstart_k_ptr;
    const void* seqlen_k_ptr;
    const void* sink_ptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    float scale_s;
    float scale_p;
    float scale_o;

    float logits_soft_cap;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_bias; // if alibi, b*h need set this to h, 1*h need set this to 0
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_bias;
    ck_tile::index_t nhead_stride_lse;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_bias;
    ck_tile::index_t batch_stride_lse;
    ck_tile::index_t batch_stride_o;

    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t sink_size;
    ck_tile::index_t mask_type;
    ck_tile::index_t min_seqlen_q;
};

struct fmha_fwd_splitkv_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* bias_ptr; // bias or alibi_slope pointer
    void* lse_acc_ptr;
    void* o_acc_ptr;
    void* lse_ptr;
    void* o_ptr;

    void* block_table_ptr;
    ck_tile::index_t batch_stride_block_table; // only used if 'block_table_ptr' is not nullptr
    // only used if 'block_table_ptr' is not nullptr. Must be a multiple of the
    // kernel's kN0; the kernel does not check it, a violation gives wrong results.
    // With traits.kv_memory_layout == VECTORIZED_LAYOUT (sglang's 5D pages) it must be 64;
    // batch_stride_k/v are then the page strides and nhead_stride_k/v the head strides inside a
    // page, the same for K and V, and seqlen_k_ptr gives the lengths.
    ck_tile::index_t page_block_size;
    bool is_gappy; // differentiate seqstart_k_ptr usage. only used if 'block_table_ptr' is not
                   // nullptr.

    const void* cache_batch_idx;

    // the real seqlen_q & seqlen_k are decided by following:
    // batch mode: seqlen_q = kargs.seqlen_q
    //             seqlen_k = kargs.seqlen_k
    // group mode: seqlen_q = kargs.seqstart_q_ptr[b + 1] - kargs.seqstart_q_ptr[b]
    //             seqlen_k = kargs.seqstart_k_ptr[b + 1] - kargs.seqstart_k_ptr[b]
    //                      or kargs.seqlen_k_ptr[b]
    //
    // batch mode (kvcache):
    //             seqlen_q = kargs.seqlen_q
    //             seqlen_k = kargs.seqlen_k_ptr[b]
    // group mode (kvcache):
    //             seqlen_q = kargs.seqstart_q_ptr[b + 1] - kargs.seqstart_q_ptr[b]
    //
    //     when is_gappy=true:
    //             seqlen_k = kargs.seqlen_k_ptr[b]
    //             seqstart_k_ptr[b] now store local offset of each batch
    //
    //     when is_gappy=false:
    //             seqlen_k = kargs.seqstart_k_ptr[b + 1] - kargs.seqstart_k_ptr[b]
    //                      or kargs.seqlen_k_ptr[b]
    const void* seqstart_q_ptr;
    const void* seqstart_k_ptr;
    const void* seqlen_k_ptr;
    const void* sink_ptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;
    // the splits the workspace has room for; a launch may take fewer (see fmha_fwd_splitkv_)
    ck_tile::index_t num_splits;

    float scale_s;
    float scale_p;
    float scale_o;

    float logits_soft_cap;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_bias; // if alibi, b*h need set this to h, 1*h need set this to 0
    ck_tile::index_t stride_o_acc;
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_bias;
    ck_tile::index_t nhead_stride_lse;
    ck_tile::index_t nhead_stride_lse_acc;
    ck_tile::index_t nhead_stride_o_acc;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_bias;
    ck_tile::index_t batch_stride_lse;
    ck_tile::index_t batch_stride_lse_acc;
    ck_tile::index_t batch_stride_o_acc;
    ck_tile::index_t batch_stride_o;
    ck_tile::index_t split_stride_lse_acc;
    ck_tile::index_t split_stride_o_acc;

    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t sink_size;
    ck_tile::index_t mask_type;

    // device pointers to one float each, read with qscale_type == pertensor, which requires all
    // three, and dynamic_q, which requires k and v and a null q_descale_ptr: Q is bf16 then and
    // the kernel quantizes each row
    const void* q_descale_ptr = nullptr;
    const void* k_descale_ptr = nullptr;
    const void* v_descale_ptr = nullptr;

    // Optional, for decode over very long ranges on gfx1250 (several workgroup clusters per
    // tile): batch * nhead_q * ck_tile::kMaxClusterWorkgroups int32 on the device, zero before
    // the first launch. Every launch leaves them zero; launches that share them must not overlap.
    void* split_counters_ptr = nullptr;
};

struct fmha_fwd_appendkv_args
{
    void* q_ptr;
    void* k_ptr;
    const void* knew_ptr;
    void* v_ptr;
    const void* vnew_ptr;

    const void* seqlen_k_ptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_knew;
    ck_tile::index_t batch;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    const void* rotary_cos_ptr; // only used if 'rotary_dim' > 0
    const void* rotary_sin_ptr; // only used if 'rotary_dim' > 0
    ck_tile::index_t rotary_dim;
    bool has_mask;

    void* block_table_ptr;
    ck_tile::index_t batch_stride_block_table; // only used if 'block_table_ptr' is not nullptr
    ck_tile::index_t page_block_size;          // only used if 'block_table_ptr' is not nullptr

    const void* cache_batch_idx; // only used if block_table_ptr is nullptr -> batch mode (kvcache)
    const void* sink_ptr;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_knew;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_vnew;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_knew;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_vnew;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_knew;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_vnew;
};

struct fmha_batch_prefill_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    const void* bias_ptr; // bias or alibi_slope pointer
    // PERTENSOR (qscale pertensor): device pointers to one fp32 descale each; O is
    // softmax(scale_s * q_descale * k_descale * Q K^T) * (v_descale * V). The kernels read one
    // element and cannot check the count. The gfx125 FP8 page tile refuses null pointers at
    // launch.
    const void* q_descale_ptr;
    const void* k_descale_ptr;
    const void* v_descale_ptr;
    void* rand_val_ptr;
    void* lse_ptr;
    void* o_ptr;

    // the real seqlen_q & seqlen_k are decided by following:
    // batch mode (kvcache):
    //             seqlen_q = kargs.seqlen_q
    //             seqlen_k = kargs.page_block_size * (kargs.kv_indptr[b + 1] - kargs.kv_indptr[b] -
    //             1) +
    //                        kargs.kv_last_page_lens[b]
    // group mode (kvcache):
    //             seqlen_q = kargs.seqstart_q_ptr[b + 1] - kargs.seqstart_q_ptr[b]
    //             seqlen_k = kargs.page_block_size * (kargs.kv_indptr[b + 1] - kargs.kv_indptr[b] -
    //             1) +
    //                        kargs.kv_last_page_lens[b]
    const void* seqstart_q_ptr;
    const void* sink_ptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    // KV cache page table fields (kv_lookup_table selects interpretation):
    // - SGLANG_PAGE_TABLE_1D:
    //   kv_indptr: prefix-sum [batch+1] into kv_page_indices
    //   kv_page_indices: 1D list of physical page ids, length = num_total_pages
    //   kv_last_page_lens: per-batch last page lengths [batch]
    // - VLLM_BLOCK_TABLE_2D:
    //   kv_page_indices: block_table [batch, max_blocks_per_seq] (2D)
    //   batch_stride_block_table: row stride for block_table
    //   seqlen_k_ptr: per-batch seqlen_k [batch]
    // The kernels do not check the table. The gfx125x page tile reads the entry of every page of
    // the sequence (below seqlen_k) that overlaps a 128-key tile it visits, and uses that page's
    // K / V: a masked key enters P * V with P = 0, so a non-finite value there makes the row
    // non-finite. For each query tile (128 rows; 64 for the M64 tiles) it visits the key tiles
    // from the first to the last key that any row of the tile can attend, the last query tile
    // counting its rows past the sequence's query length, plus the tiles of the sink tokens.
    // Every such entry must be a valid page id in [0, num_total_pages), and its page's K / V below
    // seqlen_k finite. No other entry is read (pages past the sequence, or in key tiles that no
    // query tile visits).
    int32_t num_total_pages;          // total physical pages in KV cache (SGLang/vLLM)
    ck_tile::index_t page_block_size; // tokens per page (SGLang/vLLM)
    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum
        kv_memory_layout;                                          // KV memory layout (SGLang/vLLM)
    ck_tile::BlockAttentionKVCacheLookupTableEnum kv_lookup_table; // lookup table layout selector
    void* kv_indptr;                           // SGLang: prefix-sum; vLLM: unused
    void* kv_page_indices;                     // SGLang: 1D page list; vLLM: block_table 2D
    void* kv_last_page_lens;                   // SGLang: last page lengths; vLLM: unused
    void* seqlen_k_ptr;                        // vLLM: per-batch seqlen_k; SGLang: unused
    ck_tile::index_t batch_stride_block_table; // vLLM: row stride; SGLang: unused

    float scale_s;
    float scale_p;
    float scale_o;

    float logits_soft_cap;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_bias; // if alibi, b*h need set this to h, 1*h need set this to 0
    ck_tile::index_t stride_randval;
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_bias;
    ck_tile::index_t nhead_stride_randval;
    ck_tile::index_t nhead_stride_lse;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q;
    ck_tile::index_t batch_stride_k;
    ck_tile::index_t batch_stride_v;
    ck_tile::index_t batch_stride_bias;
    ck_tile::index_t batch_stride_randval;
    ck_tile::index_t batch_stride_lse;
    ck_tile::index_t batch_stride_o;

    ck_tile::index_t window_size_left;
    ck_tile::index_t window_size_right;
    ck_tile::index_t sink_size;
    ck_tile::index_t mask_type;

    float p_drop;
    bool s_randval;

    std::variant<std::pair<uint64_t, uint64_t>, std::pair<const void*, const void*>>
        drop_seed_offset;

    // KV_BLOCKSCALE: per-page K/V descales (Q per-tensor, K/V per-page)
    // k_descale_ptr/v_descale_ptr are reused for KV_BLOCKSCALE mode:
    // k_descale_ptr: [num_block, num_kv_head] - points to k block descale
    // v_descale_ptr: [num_block, num_kv_head] - points to v block descale
    ck_tile::index_t nblock_stride_kv_block_descale = 0; // Stride along num_block dimension
    ck_tile::index_t nhead_stride_kv_block_descale  = 0; // Stride along num_kv_head dimension

    // KV split and workspace contract:
    // 1. Generated fmha_batch_prefill dispatches num_splits == 1 only (num_splits != 1 returns -1).
    //    On gfx1250 (num_splits == 1, BF16/FP16 vLLM 2D block table, P16/P64/P128, D64/D128,
    //    unmasked or bottom-right causal window without left bound — plus bottom-right sliding
    //    windows with finite window_size_left on D64 M128xN64 ASM — NO_BIAS, no sink/softcap/LSE
    //    or descales), eligible shapes automatically run a runtime KV split or 2D query-tail split
    //    (up to 24 splits, packing FP32 partial O + partial LSE into a contiguous raw workspace).
    //    - If o_acc_ptr == nullptr (default): uses an internal thread-, stream-, and device-safe
    //      workspace pool (or falls back to unsplit execution during HIP Graph capture).
    //    - If o_acc_ptr != nullptr: must be 16-byte aligned (misaligned pointers return -1 before
    //      arm selection so workspace query and launch always agree on the dispatched arm) and hold
    //      at least fmha_batch_prefill_get_workspace_size(traits, args, s) bytes; if o_acc_bytes > 0,
    //      capacity is validated before launch and insufficient capacity returns -1.
    // 2. lse_acc_ptr and *_stride_*_acc are used only by direct C++ callers of static 2-split
    //    page-tile specializations (FmhaBatchPrefillQrTdmPageTileKernel<..., KvSplits_ = 2> via
    //    fmha_batch_prefill_split_launch / fmha_batch_prefill_tail_launch):
    //      O:   o_acc_ptr + split * split_stride_o_acc + row * stride_o_acc
    //           + head * nhead_stride_o_acc + d,
    //      LSE: lse_acc_ptr + split * split_stride_lse_acc + head * nhead_stride_lse_acc + row.
    // 3. Page-tile launches return -1 (after CK_TILE_ERROR) when CheckLaunch refuses the arguments.
    ck_tile::index_t num_splits           = 1;
    void* o_acc_ptr                       = nullptr;
    void* lse_acc_ptr                     = nullptr;
    ck_tile::index_t stride_o_acc         = 0;
    ck_tile::index_t nhead_stride_o_acc   = 0;
    ck_tile::index_t split_stride_o_acc   = 0;
    ck_tile::index_t nhead_stride_lse_acc = 0;
    ck_tile::index_t split_stride_lse_acc = 0;
    std::size_t o_acc_bytes               = 0;
    // Opt-in toggle (default false): when true, caller guarantees Q is already pre-scaled by
    // (scale_s * log2(e)) in BF16/FP16 before launch. On gfx1250 D64 BF16 M256xN64 ASM this
    // routes to the Dual-Loop Spike-Safe Zero-FMA qpre kernel (with LazyMax guard -> v_pk_add
    // exact fallback). Rejected when combined with logits_soft_cap, bias, sink, or descales.
    bool q_prescaled                      = false;
    // Opt-in toggle (default false): when true on gfx1250 D64 BF16 M256xN64 ASM, routes to the
    // LazyMax-Exact guarded-max kernel (L_tile <= 4096 + Cold Exact Handler). By default (both
    // q_prescaled and guarded_max false), gfx1250 D64 BF16 M256xN64 ASM uses the 100% strict
    // textbook online-softmax kernel (run_d64_m256n64_occ2_nolm_mainloop). Mutually exclusive
    // with q_prescaled.
    bool guarded_max                      = false;
};

// Selects the KV-cache load mode for a batch-prefill dispatch arm.
//   GLOBAL_LOAD_LDS: required when (a) the page is smaller than one K/V tile
//     so per-page SRD is impossible, AND (b) the SRD voffset arithmetic would
//     overflow for either K or V. The hardware computes
//       addr = (base[63:32] << 32) | ((base[31:0] + voffset) & 0xFFFFFFFF)
//     and the voffset chain in ck_tile is signed int32 (index_t), so it wraps
//     once base[31:0] + max_voffset exceeds INT32_MAX (0x7FFFFFFF, ~2GB) - NOT
//     0xFFFFFFFF - even when the KV pool itself is well under 2GB. K and V are
//     independently allocated, so each is checked separately; either one
//     crossing the bound forces GLOBAL_LOAD_LDS.
//   BUFFER_LOAD: every other case - the SGPR-resident SRD path is fastest.
// k_base_ptr/v_base_ptr are the VAs of the first elements of the K and V caches;
// the low 32 bits of each determine whether the voffset addition wraps.
inline ck_tile::BlockAttentionKVCacheLoadModeEnum
fmha_batch_prefill_select_kv_load_mode(ck_tile::index_t page_block_size,
                                       ck_tile::index_t kN0,
                                       ck_tile::index_t num_total_pages,
                                       ck_tile::index_t batch_stride_k,
                                       ck_tile::index_t batch_stride_v,
                                       ck_tile::index_t element_bytes,
                                       const void* k_base_ptr,
                                       const void* v_base_ptr)
{
    if(page_block_size >= kN0)
        return ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD;

    // Scattered 1D paged KV (page_size=1 LINEAR + SGLANG_PAGE_TABLE_1D): the page
    // table holds arbitrary physical-page indices into the whole KV pool, so the
    // per-page SRD voffset (physical_page * stride_page_block + within_page) is not
    // bounded by this dispatch's num_total_pages and can wrap the signed int32 on
    // its own, independent of base[31:0] + pool_bytes. The address-size check below
    // cannot see this, so force the 64-bit-safe path for single-token pages.
    if(page_block_size == 1)
        return ck_tile::BlockAttentionKVCacheLoadModeEnum::GLOBAL_LOAD_LDS;

    // Maximum byte offsets that buffer_load will add to K/V base pointers.
    // Each page is addressed as page_id * batch_stride * element_bytes.
    const auto k_pool_bytes = static_cast<uint64_t>(num_total_pages) *
                              static_cast<uint64_t>(batch_stride_k) *
                              static_cast<uint64_t>(element_bytes);
    const auto v_pool_bytes = static_cast<uint64_t>(num_total_pages) *
                              static_cast<uint64_t>(batch_stride_v) *
                              static_cast<uint64_t>(element_bytes);

    // Low 32 bits of each base VA. K and V are independently allocated and may
    // have different low-32 values, so both are checked. Compare against
    // INT32_MAX (not UINT32_MAX): the low32 bits themselves are unsigned, but the
    // voffset they are added to is signed int32, so the effective address is
    // already wrong once base[31:0] + pool crosses 0x7FFFFFFF. A sum in the
    // (2GB, 4GB] range still fits in 32 unsigned bits but has passed the signed
    // wrap point - that is exactly the band this check must route to global load.
    const auto k_lo32 =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k_base_ptr)) & 0xFFFFFFFFULL;
    const auto v_lo32 =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(v_base_ptr)) & 0xFFFFFFFFULL;
    const bool srd_would_overflow =
        (k_lo32 + k_pool_bytes) > INT32_MAX || (v_lo32 + v_pool_bytes) > INT32_MAX;

    return srd_would_overflow ? ck_tile::BlockAttentionKVCacheLoadModeEnum::GLOBAL_LOAD_LDS
                              : ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD;
}

template <typename FmhaKernel>
auto fmha_fwd_create_kargs_and_grids(fmha_fwd_args args, const ck_tile::stream_config& s = {})
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = [&] {
        // create group mode kernel arguments
        if constexpr(FmhaKernel::kIsGroupMode)
        {
            return FmhaKernel::MakeKargsImpl(args.q_ptr,
                                             args.k_ptr,
                                             args.v_ptr,
                                             args.bias_ptr,
                                             args.q_descale_ptr,
                                             args.k_descale_ptr,
                                             args.v_descale_ptr,
                                             args.rand_val_ptr,
                                             args.lse_ptr,
                                             args.o_ptr,
                                             args.seqstart_q_ptr,
                                             args.seqstart_k_ptr,
                                             args.seqlen_q_ptr,
                                             args.seqlen_k_ptr,
                                             args.block_scale_seqstart_q_ptr,
                                             args.block_scale_seqstart_k_ptr,
                                             args.seqstart_v_scale_ptr,
                                             args.hdim_q,
                                             args.hdim_v,
                                             args.nhead_q,
                                             args.nhead_q / args.nhead_k,
                                             args.scale_s,
                                             args.logits_soft_cap,
                                             args.stride_q,
                                             args.stride_k,
                                             args.stride_v,
                                             args.stride_bias,
                                             args.stride_randval,
                                             args.stride_o,
                                             args.stride_q_descale,
                                             args.stride_k_descale,
                                             args.stride_v_descale,
                                             args.nhead_stride_q,
                                             args.nhead_stride_k,
                                             args.nhead_stride_v,
                                             args.nhead_stride_bias,
                                             args.nhead_stride_randval,
                                             args.nhead_stride_lse,
                                             args.nhead_stride_o,
                                             args.nhead_stride_q_descale,
                                             args.nhead_stride_k_descale,
                                             args.nhead_stride_v_descale,
                                             args.batch_stride_q_descale,
                                             args.batch_stride_k_descale,
                                             args.batch_stride_v_descale,
                                             args.window_size_left,
                                             args.window_size_right,
                                             args.sink_size,
                                             args.mask_type,
                                             args.min_seqlen_q,
                                             args.p_drop,
                                             args.s_randval,
                                             args.drop_seed_offset,
                                             args.block_scale_size_q,
                                             args.block_scale_size_kv,
                                             args.cu_seqlen_q_ptr,
                                             args.cu_seqlen_k_ptr,
                                             args.sink_ptr,
                                             args.num_head_q_total,
                                             args.head_start,
                                             args.batch,
                                             args.max_seqlen_q,
                                             args.seqlen_k,
                                             s.stream_id_);
        }
        else
        { // create batch mode kernel arguments
            return FmhaKernel::MakeKargsImpl(args.q_ptr,
                                             args.k_ptr,
                                             args.v_ptr,
                                             args.bias_ptr,
                                             args.q_descale_ptr,
                                             args.k_descale_ptr,
                                             args.v_descale_ptr,
                                             args.rand_val_ptr,
                                             args.lse_ptr,
                                             args.o_ptr,
                                             args.seqlen_q,
                                             args.seqlen_k,
                                             args.hdim_q,
                                             args.hdim_v,
                                             args.nhead_q,
                                             args.nhead_q / args.nhead_k,
                                             args.scale_s,
                                             args.logits_soft_cap,
                                             args.stride_q,
                                             args.stride_k,
                                             args.stride_v,
                                             args.stride_bias,
                                             args.stride_randval,
                                             args.stride_o,
                                             args.stride_q_descale,
                                             args.stride_k_descale,
                                             args.stride_v_descale,
                                             args.nhead_stride_q,
                                             args.nhead_stride_k,
                                             args.nhead_stride_v,
                                             args.nhead_stride_bias,
                                             args.nhead_stride_randval,
                                             args.nhead_stride_lse,
                                             args.nhead_stride_o,
                                             args.nhead_stride_q_descale,
                                             args.nhead_stride_k_descale,
                                             args.nhead_stride_v_descale,
                                             args.batch_stride_q,
                                             args.batch_stride_k,
                                             args.batch_stride_v,
                                             args.batch_stride_bias,
                                             args.batch_stride_randval,
                                             args.batch_stride_lse,
                                             args.batch_stride_o,
                                             args.batch_stride_q_descale,
                                             args.batch_stride_k_descale,
                                             args.batch_stride_v_descale,
                                             args.window_size_left,
                                             args.window_size_right,
                                             args.sink_size,
                                             args.mask_type,
                                             args.p_drop,
                                             args.s_randval,
                                             args.drop_seed_offset,
                                             args.block_scale_size_q,
                                             args.block_scale_size_kv,
                                             args.cu_seqlen_q_ptr,
                                             args.cu_seqlen_k_ptr,
                                             args.sink_ptr,
                                             args.num_head_q_total,
                                             args.head_start,
                                             s.stream_id_,
                                             args.batch,
                                             args.max_seqlen_q);
        }
    }();
    if constexpr(FmhaKernel::kStoreMaxLogits)
    {
        kargs.max_logits_ptr = args.max_logits_ptr;
    }
    else if(args.max_logits_ptr != nullptr)
    {
        throw std::runtime_error(
            "fmha_fwd: max_logits_ptr is not supported by this kernel instance");
    }

    if constexpr(FmhaKernel::kIsGroupMode)
    {
        dim3 grids = FmhaKernel::GridSize(args.batch, args.max_seqlen_q, kargs);
        return ck_tile::make_tuple(kargs, grids);
    }
    else if constexpr(FmhaKernel::kMergeNumHeadGroupsSeqLenQ)
    {
        // One workgroup row per KV head; its query heads become nhead_q / nhead_k row groups.
        dim3 grids = FmhaKernel::GridSize(args.batch,
                                          args.nhead_k,
                                          args.max_seqlen_q * (args.nhead_q / args.nhead_k),
                                          args.hdim_v,
                                          false);
        return ck_tile::make_tuple(kargs, grids);
    }
    else if constexpr(FmhaKernel::kSupportsAsmDoubleQ)
    {
        dim3 grids = FmhaKernel::GridSize(args.batch, args.max_seqlen_q, kargs);
        return ck_tile::make_tuple(kargs, grids);
    }
    else
    {
        dim3 grids =
            FmhaKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v, false);
        return ck_tile::make_tuple(kargs, grids);
    }
}

// Batch-mode decode GQA whose query heads fold into one tile of query rows per KV head.
inline bool fmha_fwd_can_merge_head_groups(const fmha_fwd_args& a,
                                           ck_tile::index_t max_rows,
                                           bool has_lse,
                                           bool has_mx_scale,
                                           bool allow_one_group = false)
{
    if(a.nhead_k <= 0 || a.nhead_q < a.nhead_k || a.nhead_q % a.nhead_k != 0)
        return false;
    if(!allow_one_group && a.nhead_q == a.nhead_k)
        return false;
    if(a.cu_seqlen_q_ptr != nullptr || a.cu_seqlen_k_ptr != nullptr)
        return false;
    const ck_tile::index_t s = a.seqlen_q;
    if(s != a.max_seqlen_q || s * (a.nhead_q / a.nhead_k) > max_rows)
        return false;
    if(s == 1)
        return true;
    return a.nhead_stride_q == s * a.stride_q && a.nhead_stride_o == s * a.stride_o &&
           (!has_lse || a.nhead_stride_lse == s) &&
           (!has_mx_scale || a.nhead_stride_q_descale == s * a.stride_q_descale);
}

template <typename FmhaKernel>
auto fmha_fwd_v3_create_kargs_and_grids(fmha_fwd_args args, const ck_tile::stream_config& = {})
{
    if(args.max_logits_ptr != nullptr)
    {
        throw std::runtime_error("fmha_fwd: the v3 pipeline does not support max logits");
    }
    /// NOTICE: This was borrowed from Aiter. Make sure the selected remap_opt setting truly
    /// maximizes the kernel's performance.
    int remap_opt = 2;
    if(args.mask_type != static_cast<int>(mask_enum::no_mask) &&
       ((args.nhead_q % 8 != 0) || (16384 < args.seqlen_q)))
    {
        if(65536 <= args.seqlen_q)
        {
            remap_opt = 0;
        }
        else
        {
            remap_opt = 1;
        }
    }

    auto kargs = [&] {
        if constexpr(FmhaKernel::kIsGroupMode)
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.q_descale_ptr,
                                         args.k_descale_ptr,
                                         args.v_descale_ptr,
                                         args.lse_ptr,
                                         args.o_ptr,
                                         args.seqstart_q_ptr,
                                         args.seqstart_k_ptr,
                                         args.seqlen_q_ptr,
                                         args.seqlen_k_ptr,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.logits_soft_cap,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_lse,
                                         args.nhead_stride_o,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         remap_opt,
                                         args.cu_seqlen_q_ptr,
                                         args.cu_seqlen_k_ptr);
        }
        else
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.q_descale_ptr,
                                         args.k_descale_ptr,
                                         args.v_descale_ptr,
                                         args.lse_ptr,
                                         args.o_ptr,
                                         args.seqlen_q,
                                         args.seqlen_k,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         args.logits_soft_cap,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_lse,
                                         args.nhead_stride_o,
                                         args.batch_stride_q,
                                         args.batch_stride_k,
                                         args.batch_stride_v,
                                         args.batch_stride_lse,
                                         args.batch_stride_o,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.mask_type,
                                         remap_opt,
                                         args.cu_seqlen_q_ptr,
                                         args.cu_seqlen_k_ptr);
        }
    }();

    dim3 grids = FmhaKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v);

    return ck_tile::make_tuple(kargs, grids);
}

template <typename FmhaKernel>
auto fmha_fwd_pagedkv_create_kargs_and_grids(fmha_fwd_pagedkv_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = [&] {
        // create group mode kernel arguments
        if constexpr(FmhaKernel::kIsGroupMode)
        {
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.bias_ptr,
                                         args.lse_ptr,
                                         args.o_ptr,
                                         args.seqstart_q_ptr,
                                         args.seqstart_k_ptr,
                                         args.seqlen_k_ptr,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.block_table_ptr,
                                         args.batch_stride_block_table,
                                         args.page_block_size,
                                         args.is_gappy,
                                         args.scale_s,
                                         args.scale_p,
                                         args.scale_o,
                                         args.logits_soft_cap,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_bias,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_bias,
                                         args.nhead_stride_lse,
                                         args.nhead_stride_o,
                                         args.batch_stride_k,
                                         args.batch_stride_v,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.sink_size,
                                         args.mask_type,
                                         args.min_seqlen_q,
                                         args.sink_ptr);
        }
        else
        { // create batch mode kernel arguments
            return FmhaKernel::MakeKargs(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         args.bias_ptr,
                                         args.lse_ptr,
                                         args.o_ptr,
                                         args.seqlen_q,
                                         args.seqlen_k,
                                         args.seqlen_k_ptr,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.block_table_ptr,
                                         args.batch_stride_block_table,
                                         args.page_block_size,
                                         args.cache_batch_idx,
                                         args.scale_s,
                                         args.scale_p,
                                         args.scale_o,
                                         args.logits_soft_cap,
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         args.stride_bias,
                                         args.stride_o,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         args.nhead_stride_bias,
                                         args.nhead_stride_lse,
                                         args.nhead_stride_o,
                                         args.batch_stride_q,
                                         args.batch_stride_k,
                                         args.batch_stride_v,
                                         args.batch_stride_bias,
                                         args.batch_stride_lse,
                                         args.batch_stride_o,
                                         args.window_size_left,
                                         args.window_size_right,
                                         args.sink_size,
                                         args.mask_type,
                                         args.sink_ptr);
        }
    }();

    // FmhaKernel::PrintParameters(kargs, args.batch);
    if constexpr(FmhaKernel::kIsGroupMode)
    {
        dim3 grids = FmhaKernel::GridSize(
            args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v, args.seqlen_k_ptr != nullptr);
        return ck_tile::make_tuple(kargs, grids);
    }
    else
    {
        dim3 grids =
            FmhaKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v, false);
        return ck_tile::make_tuple(kargs, grids);
    }
}

template <typename Kernel>
auto fmha_fwd_splitkv_create_kargs_and_grids(fmha_fwd_splitkv_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = [&] {
        // create group mode kernel arguments
        if constexpr(Kernel::kIsGroupMode)
        {
            return Kernel::MakeKargs(args.q_ptr,
                                     args.k_ptr,
                                     args.v_ptr,
                                     args.bias_ptr,
                                     args.lse_acc_ptr,
                                     args.o_acc_ptr,
                                     args.batch,
                                     args.seqstart_q_ptr,
                                     args.seqstart_k_ptr,
                                     args.seqlen_k_ptr,
                                     args.hdim_q,
                                     args.hdim_v,
                                     args.nhead_q,
                                     args.nhead_q / args.nhead_k,
                                     args.num_splits,
                                     args.block_table_ptr,
                                     args.batch_stride_block_table,
                                     args.page_block_size,
                                     args.is_gappy,
                                     args.scale_s,
                                     args.scale_p,
                                     args.logits_soft_cap,
                                     args.stride_q,
                                     args.stride_k,
                                     args.stride_v,
                                     args.stride_bias,
                                     args.stride_o_acc,
                                     args.nhead_stride_q,
                                     args.nhead_stride_k,
                                     args.nhead_stride_v,
                                     args.nhead_stride_bias,
                                     args.nhead_stride_lse_acc,
                                     args.nhead_stride_o_acc,
                                     args.batch_stride_k, // only used for paged-kvcache
                                     args.batch_stride_v, // only used for paged-kvcache
                                     args.split_stride_lse_acc,
                                     args.split_stride_o_acc,
                                     args.window_size_left,
                                     args.window_size_right,
                                     args.sink_size,
                                     args.mask_type,
                                     args.sink_ptr,
                                     args.q_descale_ptr,
                                     args.k_descale_ptr,
                                     args.v_descale_ptr);
        }
        else
        { // create batch mode kernel arguments
            return Kernel::MakeKargs(args.q_ptr,
                                     args.k_ptr,
                                     args.v_ptr,
                                     args.bias_ptr,
                                     args.lse_acc_ptr,
                                     args.o_acc_ptr,
                                     args.batch,
                                     args.seqlen_q,
                                     args.seqlen_k,
                                     args.seqlen_k_ptr,
                                     args.hdim_q,
                                     args.hdim_v,
                                     args.nhead_q,
                                     args.nhead_q / args.nhead_k,
                                     args.num_splits,
                                     args.block_table_ptr,
                                     args.batch_stride_block_table,
                                     args.page_block_size,
                                     args.cache_batch_idx,
                                     args.scale_s,
                                     args.scale_p,
                                     args.logits_soft_cap,
                                     args.stride_q,
                                     args.stride_k,
                                     args.stride_v,
                                     args.stride_bias,
                                     args.stride_o_acc,
                                     args.nhead_stride_q,
                                     args.nhead_stride_k,
                                     args.nhead_stride_v,
                                     args.nhead_stride_bias,
                                     args.nhead_stride_lse_acc,
                                     args.nhead_stride_o_acc,
                                     args.batch_stride_q,
                                     args.batch_stride_k,
                                     args.batch_stride_v,
                                     args.batch_stride_bias,
                                     args.batch_stride_lse_acc,
                                     args.batch_stride_o_acc,
                                     args.split_stride_lse_acc,
                                     args.split_stride_o_acc,
                                     args.window_size_left,
                                     args.window_size_right,
                                     args.sink_size,
                                     args.mask_type,
                                     args.sink_ptr,
                                     args.q_descale_ptr,
                                     args.k_descale_ptr,
                                     args.v_descale_ptr);
        }
    }();

    dim3 grids = Kernel::GridSize(
        args.batch, args.nhead_q, args.nhead_k, args.max_seqlen_q, args.hdim_v, args.num_splits);

    return ck_tile::make_tuple(kargs, grids);
}

template <typename Kernel>
auto fmha_fwd_splitkv_combine_create_kargs_and_grids(fmha_fwd_splitkv_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = [&] {
        // create group mode kernel argumentszs
        if constexpr(Kernel::kIsGroupMode)
        {
            return Kernel::MakeKargs(args.lse_acc_ptr,
                                     args.o_acc_ptr,
                                     args.lse_ptr,
                                     args.o_ptr,
                                     args.batch,
                                     args.seqstart_q_ptr,
                                     args.hdim_v,
                                     args.num_splits,
                                     args.scale_o,
                                     args.stride_o_acc,
                                     args.stride_o,
                                     args.nhead_stride_lse_acc,
                                     args.nhead_stride_o_acc,
                                     args.nhead_stride_lse,
                                     args.nhead_stride_o,
                                     args.split_stride_lse_acc,
                                     args.split_stride_o_acc);
        }
        else
        { // create batch mode kernel arguments
            return Kernel::MakeKargs(args.lse_acc_ptr,
                                     args.o_acc_ptr,
                                     args.lse_ptr,
                                     args.o_ptr,
                                     args.batch,
                                     args.seqlen_q,
                                     args.hdim_v,
                                     args.num_splits,
                                     args.scale_o,
                                     args.stride_o_acc,
                                     args.stride_o,
                                     args.nhead_stride_lse_acc,
                                     args.nhead_stride_o_acc,
                                     args.nhead_stride_lse,
                                     args.nhead_stride_o,
                                     args.batch_stride_lse_acc,
                                     args.batch_stride_o_acc,
                                     args.batch_stride_lse,
                                     args.batch_stride_o,
                                     args.split_stride_lse_acc,
                                     args.split_stride_o_acc);
        }
    }();

    dim3 grids = Kernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v);

    return ck_tile::make_tuple(kargs, grids);
}

template <typename Kernel>
auto fmha_fwd_appendkv_create_kargs_and_grids(fmha_fwd_appendkv_args args)
{
    assert(args.nhead_q % args.nhead_k == 0);
    auto kargs = Kernel::MakeKargs(args.q_ptr,
                                   args.k_ptr,
                                   args.knew_ptr,
                                   args.v_ptr,
                                   args.vnew_ptr,
                                   args.seqlen_q,
                                   args.seqlen_k_ptr,
                                   args.seqlen_knew,
                                   args.hdim_q,
                                   args.hdim_v,
                                   args.nhead_q,
                                   args.nhead_q / args.nhead_k,
                                   args.rotary_cos_ptr,
                                   args.rotary_sin_ptr,
                                   args.rotary_dim,
                                   args.has_mask,
                                   args.block_table_ptr,
                                   args.batch_stride_block_table,
                                   args.page_block_size,
                                   args.cache_batch_idx,
                                   args.stride_q,
                                   args.stride_k,
                                   args.stride_knew,
                                   args.stride_v,
                                   args.stride_vnew,
                                   args.nhead_stride_q,
                                   args.nhead_stride_k,
                                   args.nhead_stride_knew,
                                   args.nhead_stride_v,
                                   args.nhead_stride_vnew,
                                   args.batch_stride_q,
                                   args.batch_stride_k,
                                   args.batch_stride_knew,
                                   args.batch_stride_v,
                                   args.batch_stride_vnew);

    dim3 grids = Kernel::GridSize(args.batch, args.nhead_q, args.seqlen_q, args.seqlen_knew);

    return ck_tile::make_tuple(kargs, grids);
}

namespace fmha_batch_prefill_detail {

template <typename Pipeline, typename = void>
struct has_pipeline_sink : std::false_type
{
};

template <typename Pipeline>
struct has_pipeline_sink<Pipeline, std::void_t<decltype(Pipeline::kHasSink)>>
    : std::integral_constant<bool, Pipeline::kHasSink>
{
};

template <typename Kernel, typename Kargs, typename = void>
struct has_grid_size_with_stream : std::false_type
{
};

template <typename Kernel, typename Kargs>
struct has_grid_size_with_stream<
    Kernel,
    Kargs,
    std::void_t<decltype(Kernel::GridSize(std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<const Kargs&>(),
                                          std::declval<hipStream_t>()))>> : std::true_type
{
};

template <typename Kernel, typename Kargs, typename = void>
struct has_grid_size_with_kargs : std::false_type
{
};

template <typename Kernel, typename Kargs>
struct has_grid_size_with_kargs<
    Kernel,
    Kargs,
    std::void_t<decltype(Kernel::GridSize(std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<ck_tile::index_t>(),
                                          std::declval<const Kargs&>()))>> : std::true_type
{
};

} // namespace fmha_batch_prefill_detail

template <typename FmhaKernel>
auto fmha_batch_prefill_create_kargs_and_grids(fmha_batch_prefill_args args,
                                               hipStream_t stream = nullptr)
{
    using PageTableKargs            = typename FmhaKernel::PageBlockTableKargs;
    const PageTableKargs page_table = [&]() {
        if constexpr(FmhaKernel::kKVLookupTable ==
                     ck_tile::BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D)
        {
            return PageTableKargs{reinterpret_cast<const int32_t*>(args.kv_indptr),
                                  reinterpret_cast<const int32_t*>(args.kv_page_indices),
                                  reinterpret_cast<const int32_t*>(args.kv_last_page_lens)};
        }
        else
        {
            return PageTableKargs{reinterpret_cast<const int32_t*>(args.kv_page_indices),
                                  args.batch_stride_block_table,
                                  reinterpret_cast<const int32_t*>(args.seqlen_k_ptr)};
        }
    }();
    auto kargs = [&] {
        // create group mode kernel arguments
        if constexpr(FmhaKernel::kIsGroupMode)
        {
            return FmhaKernel::MakeKargs(
                args.q_ptr,
                args.k_ptr,
                args.v_ptr,
                args.bias_ptr,
                args.q_descale_ptr,
                args.k_descale_ptr,
                args.v_descale_ptr,
                args.rand_val_ptr,
                args.lse_ptr,
                args.o_ptr,
                args.seqstart_q_ptr,
                args.hdim_q,
                args.hdim_v,
                args.nhead_q,
                (args.nhead_q > 0 && args.nhead_k > 0 && args.nhead_q % args.nhead_k == 0)
                    ? (args.nhead_q / args.nhead_k)
                    : 0,
                args.num_total_pages,
                args.page_block_size,
                page_table,
                args.scale_s,
                args.scale_p,
                args.scale_o,
                args.logits_soft_cap,
                args.stride_q,
                args.stride_k,
                args.stride_v,
                args.stride_bias,
                args.stride_randval,
                args.stride_o,
                args.nhead_stride_q,
                args.nhead_stride_k,
                args.nhead_stride_v,
                args.nhead_stride_bias,
                args.nhead_stride_randval,
                args.nhead_stride_lse,
                args.nhead_stride_o,
                args.batch_stride_k,
                args.batch_stride_v,
                args.window_size_left,
                args.window_size_right,
                args.sink_size,
                args.mask_type,
                args.p_drop,
                args.s_randval,
                args.drop_seed_offset,
                args.sink_ptr,
                args.nblock_stride_kv_block_descale,
                args.nhead_stride_kv_block_descale);
        }
        else
        { // create batch mode kernel arguments
            return FmhaKernel::MakeKargs(
                args.q_ptr,
                args.k_ptr,
                args.v_ptr,
                args.bias_ptr,
                args.q_descale_ptr,
                args.k_descale_ptr,
                args.v_descale_ptr,
                args.rand_val_ptr,
                args.lse_ptr,
                args.o_ptr,
                args.seqlen_q,
                args.hdim_q,
                args.hdim_v,
                args.nhead_q,
                (args.nhead_q > 0 && args.nhead_k > 0 && args.nhead_q % args.nhead_k == 0)
                    ? (args.nhead_q / args.nhead_k)
                    : 0,
                args.num_total_pages,
                args.page_block_size,
                page_table,
                args.scale_s,
                args.scale_p,
                args.scale_o,
                args.logits_soft_cap,
                args.stride_q,
                args.stride_k,
                args.stride_v,
                args.stride_bias,
                args.stride_randval,
                args.stride_o,
                args.nhead_stride_q,
                args.nhead_stride_k,
                args.nhead_stride_v,
                args.nhead_stride_bias,
                args.nhead_stride_randval,
                args.nhead_stride_lse,
                args.nhead_stride_o,
                args.batch_stride_q,
                args.batch_stride_k,
                args.batch_stride_v,
                args.batch_stride_bias,
                args.batch_stride_randval,
                args.batch_stride_lse,
                args.batch_stride_o,
                args.window_size_left,
                args.window_size_right,
                args.sink_size,
                args.mask_type,
                args.p_drop,
                args.s_randval,
                args.drop_seed_offset,
                args.sink_ptr,
                args.nblock_stride_kv_block_descale,
                args.nhead_stride_kv_block_descale);
        }
    }();

    if(args.q_prescaled && args.guarded_max)
    {
        throw std::invalid_argument(
            "fmha_batch_prefill: q_prescaled and guarded_max are mutually exclusive");
    }

    if(args.q_prescaled)
    {
        constexpr bool kHasSink_ =
            fmha_batch_prefill_detail::has_pipeline_sink<typename FmhaKernel::FmhaPipeline>::value;
        constexpr bool kUnsupportedQPrescaled =
            FmhaKernel::FmhaPipeline::kHasLogitsSoftCap ||
            (FmhaKernel::FmhaPipeline::BiasEnum != ck_tile::BlockAttentionBiasEnum::NO_BIAS) ||
            kHasSink_ ||
            (FmhaKernel::FmhaPipeline::Problem::QScaleEnum !=
             ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE);
        if constexpr(kUnsupportedQPrescaled)
        {
            throw std::invalid_argument(
                "fmha_batch_prefill: q_prescaled is not supported with logits_soft_cap, bias, "
                "sink, or quantization descales");
        }
        else
        {
#if CK_TILE_FMHA_FWD_FAST_EXP2
            kargs.scale_s = 1.0f;
#else
            kargs.scale_s = ck_tile::log2e_rcp_v<float>;
#endif
        }
    }

    dim3 grids = [&]() {
        if constexpr(fmha_batch_prefill_detail::has_grid_size_with_stream<
                         FmhaKernel,
                         ck_tile::remove_cvref_t<decltype(kargs)>>::value)
        {
            return FmhaKernel::GridSize(args.batch,
                                        args.nhead_q,
                                        args.max_seqlen_q,
                                        args.hdim_v,
                                        args.seqlen_k,
                                        kargs,
                                        stream);
        }
        else if constexpr(fmha_batch_prefill_detail::has_grid_size_with_kargs<
                              FmhaKernel,
                              ck_tile::remove_cvref_t<decltype(kargs)>>::value)
        {
            return FmhaKernel::GridSize(
                args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v, args.seqlen_k, kargs);
        }
        else
        {
            return FmhaKernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v);
        }
    }();
    return ck_tile::make_tuple(kargs, grids);
}

// Kernel arguments of a KV-split partial kernel (kKvSplits 2): the output and the LSE go to the
// caller's workspace (o_acc_ptr, lse_acc_ptr and their strides).
template <typename FmhaKernel>
auto fmha_batch_prefill_create_split_kargs_and_grids(fmha_batch_prefill_args args,
                                                     hipStream_t stream = nullptr)
{
    static_assert(FmhaKernel::kKvSplits == 2 && FmhaKernel::kIsGroupMode);
    args.o_ptr                = args.o_acc_ptr;
    args.lse_ptr              = args.lse_acc_ptr;
    args.stride_o             = args.stride_o_acc;
    args.nhead_stride_o       = args.nhead_stride_o_acc;
    args.nhead_stride_lse     = args.nhead_stride_lse_acc;
    const auto [kargs, grids] = fmha_batch_prefill_create_kargs_and_grids<FmhaKernel>(args, stream);
    return ck_tile::make_tuple(
        FmhaKernel::MakeSplitKargs(kargs, args.split_stride_o_acc, args.split_stride_lse_acc),
        grids);
}

// Merge kernel arguments of a KV split: the caller's workspace into o_ptr.
template <typename MergeKernel>
auto fmha_batch_prefill_create_merge_kargs(const fmha_batch_prefill_args& args)
{
    return MergeKernel::MakeKargs(args.o_acc_ptr,
                                  args.lse_acc_ptr,
                                  args.o_ptr,
                                  args.seqstart_q_ptr,
                                  args.nhead_q,
                                  args.stride_o_acc,
                                  args.nhead_stride_o_acc,
                                  args.split_stride_o_acc,
                                  args.nhead_stride_lse_acc,
                                  args.split_stride_lse_acc,
                                  args.stride_o,
                                  args.nhead_stride_o);
}

// Launches a KV-split instance: the partial kernel (kKvSplits 2) on the workspace planes, then the
// merge kernel (FmhaBatchPrefillSplitMergeKernel) into o_ptr; launch_kernel times both.
template <typename SplitKernel, typename MergeKernel>
float fmha_batch_prefill_split_launch(const ck_tile::stream_config& s,
                                      const fmha_batch_prefill_args& args)
{
    if(args.batch <= 0 || args.max_seqlen_q <= 0 || args.seqlen_k < 0 || args.nhead_q <= 0 ||
       args.nhead_k <= 0 || args.nhead_q % args.nhead_k != 0)
        return -1;
    // A launch-contract violation (CheckLaunch) is reported as unsupported arguments are: -1.
    try
    {
        auto [kargs, grids] =
            fmha_batch_prefill_create_split_kargs_and_grids<SplitKernel>(args, s.stream_id_);
        const auto merge_kargs = fmha_batch_prefill_create_merge_kargs<MergeKernel>(args);
        return ck_tile::launch_kernel(
            s,
            SplitKernel::MakeCheckedKernel(kargs, grids, s.stream_id_),
            MergeKernel::MakeCheckedKernel(
                merge_kargs, args.batch, args.max_seqlen_q, s.stream_id_));
    }
    catch(const std::invalid_argument& e)
    {
        ck_tile::CK_TILE_ERROR(e.what());
        return -1;
    }
}

// Launches a query-tail instance (one sequence): the main kernel on the full R-row query tiles of
// max_seqlen_q, then the query-tail split kernel (kQueryTailRows R, KV split) on the rows past
// them and its merge; launch_kernel times the three. With several sequences the result stays
// correct: a sequence's partial tile inside the main grid is computed twice, the merge writes last.
template <typename MainKernel, typename TailKernel, typename MergeKernel>
float fmha_batch_prefill_tail_launch(const ck_tile::stream_config& s,
                                     const fmha_batch_prefill_args& args)
{
    constexpr ck_tile::index_t rows = TailKernel::kQueryTailRows;
    static_assert(rows > 0 && MergeKernel::kQueryTailRows == rows && MainKernel::kKvSplits == 1 &&
                  MainKernel::FmhaPipeline::kM0 == rows);
    if(args.batch <= 0 || args.max_seqlen_q <= 0 || args.seqlen_k < 0 || args.nhead_q <= 0 ||
       args.nhead_k <= 0 || args.nhead_q % args.nhead_k != 0)
        return -1;
    // A launch-contract violation (CheckLaunch) is reported as unsupported arguments are: -1.
    try
    {
        auto [main_kargs, main_grids] =
            fmha_batch_prefill_create_kargs_and_grids<MainKernel>(args, s.stream_id_);
        (void)main_grids;
        const ck_tile::index_t full_rows = args.max_seqlen_q / rows * rows;
        MainKernel::CheckLaunch(
            main_kargs, MainKernel::GetLaunchDynamicSmemSize(), main_kargs.num_head_q, s.stream_id_);
        auto [tail_kargs, tail_grids] =
            fmha_batch_prefill_create_split_kargs_and_grids<TailKernel>(args, s.stream_id_);
        const auto merge_kargs = fmha_batch_prefill_create_merge_kargs<MergeKernel>(args);
        if(full_rows > 0)
        {
            main_grids =
                MainKernel::GridSize(args.batch, args.nhead_q, full_rows, args.hdim_v, main_kargs);
            return ck_tile::launch_kernel(
                s,
                MainKernel::MakeCheckedKernel(main_kargs, main_grids, s.stream_id_),
                TailKernel::MakeCheckedKernel(tail_kargs, tail_grids, s.stream_id_),
                MergeKernel::MakeCheckedKernel(
                    merge_kargs, args.batch, args.max_seqlen_q, s.stream_id_));
        }
        // No full tile (max_seqlen_q < R): the tail kernel covers every row.
        return ck_tile::launch_kernel(
            s,
            TailKernel::MakeCheckedKernel(tail_kargs, tail_grids, s.stream_id_),
            MergeKernel::MakeCheckedKernel(
                merge_kargs, args.batch, args.max_seqlen_q, s.stream_id_));
    }
    catch(const std::invalid_argument& e)
    {
        ck_tile::CK_TILE_ERROR(e.what());
        return -1;
    }
}

// this is used to pattern-match internl kernel implementation, not to instantiate kernel
template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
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
          ck_tile::BlockAttentionBiasEnum BiasEnum_,
          bool kStoreLse_,
          bool kHasDropout_,
          ck_tile::BlockAttentionQuantScaleEnum QScaleEnum_,
          bool kPadS_,
          bool kPadSK_,
          bool kPadD_,
          bool kPadDv_,
          bool kUseTrLoad_,
          bool kSkipMinSeqlenQ_          = false,
          bool kHasSink_                 = false,
          int kOccupancy_                = -1,
          bool kStoreMaxLogits_          = false,
          bool kPackGqa_                 = false,
          ck_tile::index_t kHeadCluster_ = 1>
struct fmha_fwd_traits_
{
    static constexpr ck_tile::index_t HDim           = HDim_;
    using DataType                                   = ck_tile::remove_cvref_t<DataType_>;
    static constexpr bool kIsGroupMode               = kIsGroupMode_;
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
    static constexpr auto BiasEnum                   = BiasEnum_;
    static constexpr bool kStoreLse                  = kStoreLse_;
    static constexpr bool kHasDropout                = kHasDropout_;
    static constexpr auto QScaleEnum                 = QScaleEnum_;
    static constexpr bool kPadS                      = kPadS_;
    static constexpr bool kPadSK                     = kPadSK_;
    static constexpr bool kPadD                      = kPadD_;
    static constexpr bool kPadDv                     = kPadDv_;
    static constexpr bool kUseTrLoad                 = kUseTrLoad_;
    static constexpr bool kSkipMinSeqlenQ            = kSkipMinSeqlenQ_;
    static constexpr bool kHasSink                   = kHasSink_;
    static constexpr bool kStoreMaxLogits            = kStoreMaxLogits_;
    // Purely a policy hint (currently maps to make_kernel<kBlockPerCu>). Kept
    // as a non-defaulted-away metadata field so tiles sharing all other
    // traits but different occupancy still produce DISTINCT instantiations of
    // `fmha_fwd_<traits, arch>`, avoiding `ld: multiple definition` when
    // multiple such tiles are linked into a single shared object.
    static constexpr int kOccupancy = kOccupancy_;
    // Query heads sharing a KV head are packed into the tile's query rows.
    static constexpr bool kPackGqa = kPackGqa_;
    // Maximum workgroups in one 2D head x Q-tile hardware cluster for K/V TDM multicast
    // (1: unclustered; 4: active cluster dim3(c_h, c_q, 1) with c_h * c_q in {2, 4}).
    static constexpr ck_tile::index_t kHeadCluster = kHeadCluster_;
};

template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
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
          ck_tile::BlockAttentionBiasEnum BiasEnum_,
          bool kStoreLse_,
          bool kHasDropout_,
          ck_tile::BlockAttentionQuantScaleEnum QScaleEnum_,
          bool kPadS_,
          bool kPadSK_,
          bool kPadD_,
          bool kPadDv_,
          bool kUseTrLoad_,
          bool kSkipMinSeqlenQ_            = false,
          bool kHasSink_                   = false,
          int kOccupancy_                  = -1,
          ck_tile::index_t kPageBlockSize_ = 1,
          ck_tile::BlockAttentionKVCacheMemoryLayoutEnum kKVMemoryLayout_ =
              ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT,
          ck_tile::BlockAttentionKVCacheLookupTableEnum kKVLookupTable_ =
              ck_tile::BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D,
          ck_tile::BlockAttentionKVCacheLoadModeEnum kKVLoadMode_ =
              ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>
struct fmha_fwd_batch_prefill_traits_ : public fmha_fwd_traits_<HDim_,
                                                                DataType_,
                                                                kIsGroupMode_,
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
                                                                BiasEnum_,
                                                                kStoreLse_,
                                                                kHasDropout_,
                                                                QScaleEnum_,
                                                                kPadS_,
                                                                kPadSK_,
                                                                kPadD_,
                                                                kPadDv_,
                                                                kUseTrLoad_,
                                                                kSkipMinSeqlenQ_,
                                                                kHasSink_,
                                                                kOccupancy_>
{
    static constexpr auto kKVMemoryLayout            = kKVMemoryLayout_;
    static constexpr auto kKVLookupTable             = kKVLookupTable_;
    static constexpr ck_tile::index_t kPageBlockSize = kPageBlockSize_;
    static constexpr auto kKVLoadMode                = kKVLoadMode_;
    static_assert(kIsVLayoutRowMajor_, "Batch prefill only supports row-major V layout");
};

template <typename Traits_, typename Arch = void>
float fmha_fwd_(const ck_tile::stream_config&, fmha_fwd_args);

template <typename Traits_, typename Arch = void>
ck_tile::index_t fmha_fwd_kvscale_align_();

template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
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
          ck_tile::BlockAttentionBiasEnum BiasEnum_,
          bool kStoreLse_,
          bool kIsPagedKV_,
          bool kDoFp8StaticQuant_,
          bool kPadS_,
          bool kPadSK_,
          bool kPadD_,
          bool kPadDv_,
          bool kSkipMinSeqlenQ_ = false,
          bool kHasSink_        = false,
          int kOccupancy_       = -1>
struct fmha_fwd_pagedkv_traits_
{
    static constexpr ck_tile::index_t HDim           = HDim_;
    using DataType                                   = ck_tile::remove_cvref_t<DataType_>;
    static constexpr bool kIsGroupMode               = kIsGroupMode_;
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
    static constexpr auto BiasEnum                   = BiasEnum_;
    static constexpr bool kStoreLse                  = kStoreLse_;
    static constexpr bool kIsPagedKV                 = kIsPagedKV_;
    static constexpr bool kDoFp8StaticQuant          = kDoFp8StaticQuant_;
    static constexpr bool kPadS                      = kPadS_;
    static constexpr bool kPadSK                     = kPadSK_;
    static constexpr bool kPadD                      = kPadD_;
    static constexpr bool kPadDv                     = kPadDv_;
    static constexpr bool kSkipMinSeqlenQ            = kSkipMinSeqlenQ_;
    static constexpr bool kHasSink                   = kHasSink_;
    // See fmha_fwd_traits_::kOccupancy for rationale (per-tile symbol split
    // to keep occupancy-only variants from colliding at link time).
    static constexpr int kOccupancy = kOccupancy_;
};

template <typename Traits_, typename Arch = void>
float fmha_fwd_pagedkv_(const ck_tile::stream_config&, fmha_fwd_pagedkv_args);

template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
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
          ck_tile::BlockAttentionBiasEnum BiasEnum_,
          bool kStoreLse_,
          bool kDoFp8StaticQuant_,
          bool kIsPagedKV_,
          bool kHasSink_,
          bool kPadS_,
          bool kPadSK_,
          bool kPadD_,
          bool kPadDv_,
          int kOccupancy_ = -1,
          ck_tile::BlockAttentionQuantScaleEnum QScaleEnum_ =
              ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
          ck_tile::BlockAttentionKVCacheMemoryLayoutEnum KVMemoryLayout_ =
              ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT>
struct fmha_fwd_splitkv_traits_
{
    static constexpr ck_tile::index_t HDim           = HDim_;
    using DataType                                   = ck_tile::remove_cvref_t<DataType_>;
    static constexpr bool kIsGroupMode               = kIsGroupMode_;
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
    static constexpr auto BiasEnum                   = BiasEnum_;
    static constexpr bool kStoreLse                  = kStoreLse_;
    static constexpr bool kDoFp8StaticQuant          = kDoFp8StaticQuant_;
    static constexpr bool kPadS                      = kPadS_;
    static constexpr bool kPadSK                     = kPadSK_;
    static constexpr bool kPadD                      = kPadD_;
    static constexpr bool kPadDv                     = kPadDv_;
    static constexpr bool kIsPagedKV                 = kIsPagedKV_;
    static constexpr bool kHasSink                   = kHasSink_;
    // See fmha_fwd_traits_::kOccupancy for rationale (per-tile symbol split
    // to keep occupancy-only variants from colliding at link time).
    static constexpr int kOccupancy      = kOccupancy_;
    static constexpr auto QScaleEnum     = QScaleEnum_;
    static constexpr auto KVMemoryLayout = KVMemoryLayout_;
};

template <typename Traits_, typename Arch = void>
void fmha_fwd_splitkv_oneshot_(const ck_tile::stream_config&, fmha_fwd_splitkv_args);

template <typename Traits_, typename Arch = void>
std::string fmha_fwd_splitkv_get_name_();

// Splits of a workgroup cluster of fmha_fwd_splitkv_oneshot_, which then writes the final output
// itself (no combine kernel needed), or 0.
template <typename Traits_, typename Arch = void>
int fmha_fwd_splitkv_cluster_splits_(const fmha_fwd_splitkv_args&);

template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
          ck_tile::index_t kN1_,
          bool kStoreLse_,
          bool kDoFp8StaticQuant_,
          bool kPadS_,
          bool kPadDv_>
struct fmha_fwd_splitkv_combine_traits_
{
    static constexpr ck_tile::index_t HDim  = HDim_;
    using DataType                          = ck_tile::remove_cvref_t<DataType_>;
    static constexpr bool kIsGroupMode      = kIsGroupMode_;
    static constexpr ck_tile::index_t kN1   = kN1_;
    static constexpr bool kStoreLse         = kStoreLse_;
    static constexpr bool kDoFp8StaticQuant = kDoFp8StaticQuant_;
    static constexpr bool kPadS             = kPadS_;
    static constexpr bool kPadDv            = kPadDv_;
};

template <typename Traits_, typename Arch = void>
void fmha_fwd_splitkv_combine_oneshot_(const ck_tile::stream_config&, fmha_fwd_splitkv_args);

template <typename Traits_, typename Arch = void>
std::string fmha_fwd_splitkv_combine_get_name_();

// this is used to pattern-match internl kernel implementation, not to instantiate kernel
template <ck_tile::index_t HDim_,
          typename DataType_,
          ck_tile::index_t kTileSizeS_,
          ck_tile::index_t kTileSizeSk_,
          ck_tile::index_t kTileSizeD_,
          ck_tile::index_t kTileSizeDv_,
          bool kIsVLayoutRowMajor_,
          bool kPadS_,
          bool kPadSk_,
          bool kPadD_,
          bool kPadDv_,
          ck_tile::RotaryEmbeddingEnum RotaryEnum_,
          bool kIsPagedKV_>
struct fmha_fwd_appendkv_traits_
{
    static constexpr ck_tile::index_t HDim        = HDim_;
    using DataType                                = ck_tile::remove_cvref_t<DataType_>;
    static constexpr ck_tile::index_t kTileSizeS  = kTileSizeS_;
    static constexpr ck_tile::index_t kTileSizeSk = kTileSizeSk_;
    static constexpr ck_tile::index_t kTileSizeD  = kTileSizeD_;
    static constexpr ck_tile::index_t kTileSizeDv = kTileSizeDv_;
    static constexpr bool kIsVLayoutRowMajor      = kIsVLayoutRowMajor_;
    static constexpr bool kPadS                   = kPadS_;
    static constexpr bool kPadSk                  = kPadSk_;
    static constexpr bool kPadD                   = kPadD_;
    static constexpr bool kPadDv                  = kPadDv_;
    static constexpr auto RotaryEnum              = RotaryEnum_;
    static constexpr bool kIsPagedKV              = kIsPagedKV_;
};

template <typename Traits_, typename Arch = void>
float fmha_fwd_appendkv_(const ck_tile::stream_config&, fmha_fwd_appendkv_args);

template <typename Traits_, typename Arch = void>
float fmha_batch_prefill_(const ck_tile::stream_config&, fmha_batch_prefill_args);

template <typename Traits_, typename Arch = void>
std::size_t fmha_batch_prefill_ws_bytes_(const fmha_batch_prefill_args&,
                                         const ck_tile::stream_config& = {});

// This is the public API, will be generated by script
struct fmha_fwd_traits
{
    int hdim_q;
    int hdim_v;
    std::string data_type;
    bool is_group_mode;
    bool is_v_rowmajor;
    bool has_logits_soft_cap;
    mask_enum mask_type;
    bias_enum bias_type; // 0:no bias, 1:elementwise bias, 2:alibi. sync with BlockAttentionBiasEnum
    bool has_lse;
    bool has_dropout;
    quant_scale_enum qscale_type;
    bool skip_min_seqlen_q = false;
    bool has_sink          = false;
    // TODO: padding check is inside this api
};
float fmha_fwd(fmha_fwd_traits, fmha_fwd_args, const ck_tile::stream_config&);

// Single host dispatch wrapper sharing CanUseFmhaFwdAsmDoubleQ and SelectFmhaFwdAsmClusterShape
// with FmhaFwdKernel::MakeKargsImpl so codegen HC4 selection and cluster-shape packing cannot
// drift.
inline bool fmha_fwd_can_use_asm_head_cluster(const fmha_fwd_traits& t,
                                              const fmha_fwd_args& a,
                                              const ck_tile::stream_config& s,
                                              unsigned num_cus,
                                              bool is_m128n256_asm)
{
    return ck_tile::CanUseFmhaFwdAsmHeadCluster(is_m128n256_asm,
                                                t.is_group_mode,
                                                t.mask_type != mask_enum::no_mask,
                                                t.mask_type == mask_enum::mask_top_left,
                                                t.mask_type == mask_enum::mask_bottom_right,
                                                a.batch,
                                                a.nhead_q,
                                                a.nhead_k,
                                                a.max_seqlen_q,
                                                a.seqlen_q,
                                                a.seqlen_k,
                                                a.hdim_v,
                                                a.cu_seqlen_q_ptr != nullptr,
                                                a.cu_seqlen_k_ptr != nullptr,
                                                a.seqlen_k_ptr != nullptr,
                                                a.window_size_left,
                                                a.window_size_right,
                                                num_cus,
                                                ck_tile::GetFmhaFwdMaxClusterSize(s.stream_id_));
}

inline constexpr ck_tile::index_t fmha_fwd_largest_n_tile_size = 128;

ck_tile::index_t fmha_fwd_block_scale_size_kv(const std::string& data_type,
                                              ck_tile::index_t hdim_q,
                                              ck_tile::index_t hdim_v);

// qr_pagedkv_tdm_sched loads each kN0 tile from a single page's view, so a tile
// must not straddle two pages: the rows past the page would be zero-filled instead
// of read from the next page. It takes no kv_l2p_offset either, so gappy group mode
// (is_gappy; pass false in batch mode, where the flag has no meaning) is declined.
// Anything declined falls back to the generic paged pipeline.
inline bool fmha_fwd_pagedkv_tdm_sched_applicable(ck_tile::index_t page_block_size,
                                                  bool is_gappy,
                                                  ck_tile::index_t kN0)
{
    return 0 < page_block_size && (page_block_size % kN0) == 0 && !is_gappy;
}

struct fmha_fwd_pagedkv_traits
{
    int hdim_q;
    int hdim_v;
    std::string data_type;
    bool is_group_mode;
    bool is_v_rowmajor;
    bool has_logits_soft_cap;
    mask_enum mask_type;
    bias_enum bias_type; // 0:no bias, 1:elementwise bias, 2:alibi. sync with BlockAttentionBiasEnum
    bool has_lse             = false;
    bool use_pagedkv         = true;
    bool do_fp8_static_quant = false;
    bool skip_min_seqlen_q   = false;
    bool has_sink            = false;
    // TODO: padding check is inside this api
};

float fmha_fwd_pagedkv(fmha_fwd_pagedkv_traits&,
                       fmha_fwd_pagedkv_args&,
                       const ck_tile::stream_config&);

struct fmha_fwd_splitkv_traits
{
    int hdim_q;
    int hdim_v;
    std::string data_type;
    bool is_group_mode;
    bool is_v_rowmajor;
    bool has_logits_soft_cap;
    mask_enum mask_type;
    bias_enum bias_type; // 0:no bias, 1:elementwise bias, 2:alibi. sync with BlockAttentionBiasEnum
    bool has_lse;
    bool do_fp8_static_quant     = false;
    bool has_sink                = false;
    quant_scale_enum qscale_type = quant_scale_enum::no_scale;
    // VECTORIZED_LAYOUT: sglang's 5D pages (see fmha_fwd_splitkv_args::page_block_size)
    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum kv_memory_layout =
        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
    // TODO: padding check is inside this api
};
float fmha_fwd_splitkv(fmha_fwd_splitkv_traits,
                       fmha_fwd_splitkv_args,
                       const ck_tile::stream_config&);

struct fmha_fwd_appendkv_traits
{
    int hdim_q;
    int hdim_v;
    std::string data_type;
    bool is_v_rowmajor;
    rope_enum rope_type;
};
float fmha_fwd_appendkv(fmha_fwd_appendkv_traits,
                        fmha_fwd_appendkv_args,
                        const ck_tile::stream_config&);

struct fmha_batch_prefill_traits : public fmha_fwd_traits
{
    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum kv_memory_layout =
        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
    ck_tile::BlockAttentionKVCacheLookupTableEnum kv_lookup_table =
        ck_tile::BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D;
    int page_size = 1;
};

float fmha_batch_prefill(fmha_batch_prefill_traits,
                         fmha_batch_prefill_args,
                         const ck_tile::stream_config&);

// Returns the exact byte size of the optional caller-owned workspace buffer (`args.o_acc_ptr`)
// used by the generated gfx1250 runtime KV-split / 2D tail-split batch-prefill path, or 0 when no
// runtime split triggers. Routed through the generated dispatch tree in fmha_batch_prefill_api.cpp
// to Kernel::GetRuntimeSplitWorkspaceBytes so workspace sizing and execution share a single owner.
std::size_t fmha_batch_prefill_get_workspace_size(fmha_batch_prefill_traits,
                                                  fmha_batch_prefill_args);

std::size_t fmha_batch_prefill_get_workspace_size(fmha_batch_prefill_traits,
                                                  fmha_batch_prefill_args,
                                                  const ck_tile::stream_config&);
