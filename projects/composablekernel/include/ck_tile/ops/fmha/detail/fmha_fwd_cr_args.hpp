// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <initializer_list>
#include <type_traits>
#include <utility>

namespace ck_tile::detail {

template <typename Args, typename = void>
struct FmhaFwdCrHasHeadRange : std::false_type
{
};

template <typename Args>
struct FmhaFwdCrHasHeadRange<Args,
                             std::void_t<decltype(std::declval<Args>().head_start),
                                         decltype(std::declval<Args>().num_head_q_total)>>
    : std::true_type
{
};

// Host-only view used to validate native kernel arguments with the same rules
// as the uncompressed API input. This type is never a device argument ABI.
struct FmhaFwdCrInput
{
    const void *q_ptr{}, *k_ptr{}, *v_ptr{};
    void *o_ptr{}, *lse_ptr{};
    const void *sink_ptr{}, *seqstart_q_ptr{}, *seqstart_k_ptr{};
    const void *seqlen_q_ptr{}, *seqlen_k_ptr{}, *cu_seqlen_q_ptr{}, *cu_seqlen_k_ptr{};
    int batch{}, nhead_q{}, nhead_k{}, seqlen_q{}, seqlen_k{}, max_seqlen_q{};
    int hdim_q{}, hdim_v{}, mask_type{}, window_size_left{}, window_size_right{};
    int64_t stride_q{}, stride_k{}, stride_v{}, stride_o{};
    int64_t nhead_stride_q{}, nhead_stride_k{}, nhead_stride_v{}, nhead_stride_o{},
        nhead_stride_lse{};
    int64_t batch_stride_q{}, batch_stride_k{}, batch_stride_v{}, batch_stride_o{},
        batch_stride_lse{};
    float scale_s{};
    const void* bias_ptr{};
    int64_t stride_bias{}, nhead_stride_bias{}, batch_stride_bias{};
    float logits_soft_cap{};
    int sink_size{}, min_seqlen_q{};
};

template <typename Args>
bool fmha_fwd_cr_sink_args(const Args& a)
{
    return a.sink_size >= 0 && a.sink_size <= std::numeric_limits<int32_t>::max() - 128;
}

template <BlockAttentionBiasEnum Bias, bool SoftCap, typename Args>
bool fmha_fwd_cr_score_args(const Args& a)
{
    if constexpr(Bias != BlockAttentionBiasEnum::NO_BIAS)
    {
        constexpr auto alignment = Bias == BlockAttentionBiasEnum::ALIBI ? alignof(float) : 2;
        if(!a.bias_ptr || reinterpret_cast<uintptr_t>(a.bias_ptr) % alignment || a.stride_bias < 0)
            return false;
        if constexpr(Bias == BlockAttentionBiasEnum::ELEMENTWISE_BIAS)
            if(a.nhead_stride_bias < 0 || (!a.seqstart_q_ptr && a.batch_stride_bias < 0))
                return false;
    }
    if constexpr(SoftCap)
        if(!std::isfinite(a.logits_soft_cap) || a.logits_soft_cap <= 0)
            return false;
    return true;
}

// Shapes with fixed compact tile tuning.
template <typename Args>
bool fmha_fwd_cr_has_static_tuning(const Args& a)
{
    return a.batch == 32 && a.nhead_q == 8 && a.seqlen_q == a.seqlen_k && a.seqlen_q >= 512 &&
           a.seqlen_q <= 32768 && (a.seqlen_q & (a.seqlen_q - 1)) == 0;
}

// Shared by generated dispatch and direct launches. The compact device ABI
// intentionally represents contiguous BSHD only; validate all layout metadata
// before discarding it. Unsupported layouts/features retain the CK fallback.
template <bool AllowGqa = false, typename Args>
bool fmha_fwd_cr_compact_args(const Args& a)
{
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    if(!a.q_ptr || !a.k_ptr || !a.v_ptr || !a.o_ptr || a.batch <= 0 || a.nhead_q <= 0 ||
       a.nhead_k <= 0 || a.nhead_q % a.nhead_k != 0 || (!AllowGqa && a.nhead_q != a.nhead_k) ||
       (AllowGqa && a.nhead_q != a.nhead_k && a.mask_type != 0) || a.hdim_q != 128 ||
       a.hdim_v != 128 || a.seqlen_q < 128 || a.seqlen_k <= 0 || !std::isfinite(a.scale_s) ||
       a.scale_s <= 0 || a.sink_ptr || a.seqstart_q_ptr || a.seqstart_k_ptr || a.seqlen_q_ptr ||
       a.seqlen_k_ptr || a.cu_seqlen_q_ptr || a.cu_seqlen_k_ptr)
        return false;
    const int64_t stride    = int64_t{a.nhead_q} * 128;
    const int64_t kv_stride = int64_t{a.nhead_k} * 128;
    if(stride > limit)
        return false;
    const int64_t qbatch = stride * a.seqlen_q;
    const int64_t kbatch = kv_stride * a.seqlen_k;
    const int64_t heads  = int64_t{a.batch} * a.nhead_q;
    if(qbatch > limit || kbatch > limit || heads > limit / ((int64_t{a.seqlen_q} + 127) / 128) ||
       a.stride_q != stride || a.stride_k != kv_stride || a.stride_v != kv_stride ||
       a.stride_o != stride || a.nhead_stride_q != 128 || a.nhead_stride_k != 128 ||
       a.nhead_stride_v != 128 || a.nhead_stride_o != 128 || a.batch_stride_q != qbatch ||
       a.batch_stride_o != qbatch || a.batch_stride_k != kbatch || a.batch_stride_v != kbatch)
        return false;
    if((reinterpret_cast<uintptr_t>(a.q_ptr) | reinterpret_cast<uintptr_t>(a.k_ptr) |
        reinterpret_cast<uintptr_t>(a.v_ptr) | reinterpret_cast<uintptr_t>(a.o_ptr)) &
       15)
        return false;
    if(a.lse_ptr &&
       (a.nhead_stride_lse != a.seqlen_q || a.batch_stride_lse != int64_t{a.nhead_q} * a.seqlen_q ||
        reinterpret_cast<uintptr_t>(a.lse_ptr) % alignof(float)))
        return false;
    // GenericAttentionMaskEnum: 0=dense, 1=top-left, 2=bottom-right.
    // Square bottom-right causal is identical to top-left causal.
    return a.mask_type == 0 ||
           ((a.mask_type == 1 || (a.mask_type == 2 && a.seqlen_q == a.seqlen_k)) &&
            a.window_size_left < 0 && a.window_size_right == 0);
}

// Dense BHSD heads share K/V within each GQA group and form contiguous query rows.
template <typename Args>
bool fmha_fwd_cr_fold_dense_heads(Args& a)
{
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    if(a.mask_type != 0 || a.lse_ptr || a.batch <= 0 || a.nhead_q <= 0 || a.nhead_k <= 0 ||
       a.nhead_q % a.nhead_k != 0 || a.seqlen_q <= 0 || a.seqlen_k <= 0 ||
       a.max_seqlen_q != a.seqlen_q)
        return false;
    const int64_t rows    = int64_t{a.seqlen_q} * (a.nhead_q / a.nhead_k);
    const int64_t batches = int64_t{a.batch} * a.nhead_k;
    if(rows > limit / 128 || a.seqlen_k > limit / 128 || batches > limit || a.stride_q != 128 ||
       a.stride_k != 128 || a.stride_v != 128 || a.stride_o != 128 ||
       a.nhead_stride_q != int64_t{a.seqlen_q} * 128 ||
       a.nhead_stride_o != int64_t{a.seqlen_q} * 128 ||
       a.nhead_stride_k != int64_t{a.seqlen_k} * 128 ||
       a.nhead_stride_v != int64_t{a.seqlen_k} * 128 ||
       a.batch_stride_q != rows * a.nhead_k * 128 || a.batch_stride_o != rows * a.nhead_k * 128 ||
       a.batch_stride_k != int64_t{a.seqlen_k} * a.nhead_k * 128 ||
       a.batch_stride_v != int64_t{a.seqlen_k} * a.nhead_k * 128)
        return false;
    auto folded    = a;
    folded.batch   = static_cast<int>(batches);
    folded.nhead_q = folded.nhead_k = 1;
    folded.seqlen_q = folded.max_seqlen_q = static_cast<int>(rows);
    folded.nhead_stride_q = folded.nhead_stride_k = folded.nhead_stride_v = folded.nhead_stride_o =
        128;
    folded.batch_stride_q = folded.batch_stride_o = rows * 128;
    folded.batch_stride_k = folded.batch_stride_v = int64_t{a.seqlen_k} * 128;
    if(!fmha_fwd_cr_compact_args(folded))
        return false;
    a = folded;
    return true;
}

template <typename Args>
bool fmha_fwd_cr_wide_args(const Args& a)
{
    if(fmha_fwd_cr_compact_args<true>(a))
        return true;
    auto folded = a;
    return fmha_fwd_cr_fold_dense_heads(folded);
}

template <typename Args>
bool fmha_fwd_cr_causal_wide_args(const Args& a)
{
    if((a.mask_type != 1 && a.mask_type != 2) || a.seqlen_q != a.seqlen_k ||
       a.seqlen_q % 256 != 0 || a.window_size_left >= 0 || a.window_size_right != 0 || a.lse_ptr)
        return false;
    auto dense              = a;
    dense.mask_type         = 0;
    dense.window_size_right = -1;
    return fmha_fwd_cr_wide_args(dense);
}

template <typename Args>
bool fmha_fwd_cr_vector_output(const Args& a)
{
    return reinterpret_cast<uintptr_t>(a.o_ptr) % 16 == 0 && a.stride_o % 8 == 0 &&
           a.nhead_stride_o % 8 == 0 && (a.seqstart_q_ptr || a.batch_stride_o % 8 == 0);
}

template <typename Args>
bool fmha_fwd_cr_vector_kv(const Args& a)
{
    if((reinterpret_cast<uintptr_t>(a.k_ptr) | reinterpret_cast<uintptr_t>(a.v_ptr)) & 15)
        return false;
    for(auto stride : {a.stride_k, a.stride_v, a.nhead_stride_k, a.nhead_stride_v})
        if(stride % 8)
            return false;
    return a.seqstart_q_ptr || (a.batch_stride_k % 8 == 0 && a.batch_stride_v % 8 == 0);
}

// Interleave a small number of batch/head pairs across long causal query tiles.
// Callers also restrict this tuning to native heads without score/sequence features.
template <typename Args>
bool fmha_fwd_cr_flat_head_order(const Args& a, int64_t num_cus, int min_heads = 4)
{
    const int64_t heads = int64_t{a.batch} * a.nhead_q;
    if(a.batch < 2 || heads < min_heads || heads > 8 || a.seqlen_q < 8192 || a.seqlen_k < 8192 ||
       a.window_size_left >= 0 || a.window_size_right != 0 || !(a.scale_s > 0) || a.sink_ptr ||
       a.seqstart_q_ptr || a.seqstart_k_ptr || a.seqlen_q_ptr || a.seqlen_k_ptr ||
       a.cu_seqlen_q_ptr || a.cu_seqlen_k_ptr || fmha_fwd_cr_vector_output(a))
        return false;
    if(a.hdim_q == 128 && a.hdim_v == 128)
        // Avoid interleaving small two-head sequences.
        return (heads != 4 || a.nhead_q == 1 || heads * a.seqlen_q > 208 * num_cus) &&
               a.seqlen_q == a.seqlen_k && a.mask_type != 0 && fmha_fwd_cr_vector_kv(a);
    // Interleave D64 only when the query-head count is a power of two.
    return a.hdim_q == 64 && a.hdim_v == 64 && (a.nhead_q & (a.nhead_q - 1)) == 0 &&
           a.mask_type == 2 && int64_t{a.seqlen_q} >= 2 * int64_t{a.seqlen_k} &&
           !fmha_fwd_cr_vector_kv(a);
}

// Alignment shared by generated CR selection and native launch tuning.
template <typename Args>
bool fmha_fwd_cr_preferred_args(const Args& a)
{
    if(!fmha_fwd_cr_vector_output(a) ||
       ((reinterpret_cast<uintptr_t>(a.q_ptr) | reinterpret_cast<uintptr_t>(a.k_ptr) |
         reinterpret_cast<uintptr_t>(a.v_ptr)) &
        15))
        return false;
    for(auto stride :
        {a.stride_q, a.stride_k, a.stride_v, a.nhead_stride_q, a.nhead_stride_k, a.nhead_stride_v})
        if(stride % 8)
            return false;
    if(!a.seqstart_q_ptr)
        for(auto stride : {a.batch_stride_q, a.batch_stride_k, a.batch_stride_v})
            if(stride % 8)
                return false;
    return true;
}

// TDM loads accept scalar-aligned Q/K/V views with contiguous head elements.
// O may also use scalar-aligned views through the general epilogue.
template <typename Args>
bool fmha_fwd_cr_supported_args(const Args& a)
{
    if constexpr(FmhaFwdCrHasHeadRange<Args>::value)
        if(a.head_start != 0 || (a.num_head_q_total != 0 && a.num_head_q_total != a.nhead_q))
            return false;
    const bool group = a.seqstart_q_ptr != nullptr;
    if(!a.q_ptr || !a.o_ptr || ((group || a.seqlen_k > 0) && (!a.k_ptr || !a.v_ptr)) ||
       a.batch <= 0 || a.nhead_q <= 0 || a.nhead_k <= 0 || a.nhead_q % a.nhead_k ||
       a.seqlen_q < 0 || a.seqlen_k < 0 || a.max_seqlen_q < 1 || !std::isfinite(a.scale_s) ||
       reinterpret_cast<uintptr_t>(a.sink_ptr) % alignof(float) ||
       group != (a.seqstart_k_ptr != nullptr) || a.mask_type < 0 || a.mask_type > 3)
        return false;
    // Batch mode represents logical lengths with cumulative pointers only.
    // Per-sequence length pointers are part of the group-mode contract.
    // The batch launch grid and tensor bounds must describe the same Q extent.
    if(!group && (a.seqlen_q_ptr || a.seqlen_k_ptr || a.max_seqlen_q != a.seqlen_q))
        return false;
    if(a.hdim_q <= 0 || a.hdim_v <= 0 ||
       !((a.hdim_q <= 160 && a.hdim_v <= 160) || (a.hdim_q <= 192 && a.hdim_v <= 128)))
        return false;
    // Tile coordinates and the swizzled linear grid use signed 32-bit indices.
    // Check the smallest tile so both generated geometries are safe to launch.
    constexpr int64_t limit = std::numeric_limits<int32_t>::max();
    const int64_t max_q     = group ? a.max_seqlen_q : a.seqlen_q;
    const int64_t heads     = int64_t{a.batch} * a.nhead_q;
    if(max_q < 1 || max_q > limit - 128 || a.seqlen_k > limit - 128 ||
       heads > limit / ((max_q + 63) / 64) || a.nhead_q > limit / a.hdim_q)
        return false;
    for(auto ptr : {a.seqstart_q_ptr,
                    a.seqstart_k_ptr,
                    a.seqlen_q_ptr,
                    a.seqlen_k_ptr,
                    a.cu_seqlen_q_ptr,
                    a.cu_seqlen_k_ptr})
        if(reinterpret_cast<uintptr_t>(ptr) % alignof(int32_t))
            return false;
    if(a.stride_o < 0 || a.stride_o > limit || a.nhead_stride_o < 0 ||
       (!group && a.batch_stride_o < 0) || reinterpret_cast<uintptr_t>(a.o_ptr) % 2)
        return false;
    for(auto stride : {a.stride_q, a.stride_k, a.stride_v})
        if(stride < 0 || stride > limit)
            return false;
    for(auto stride : {a.nhead_stride_q, a.nhead_stride_k, a.nhead_stride_v})
        if(stride < 0)
            return false;
    if(!group)
        for(auto stride : {a.batch_stride_q, a.batch_stride_k, a.batch_stride_v})
            if(stride < 0)
                return false;
    if((reinterpret_cast<uintptr_t>(a.q_ptr) | reinterpret_cast<uintptr_t>(a.k_ptr) |
        reinterpret_cast<uintptr_t>(a.v_ptr)) &
       1)
        return false;
    return !a.lse_ptr || (reinterpret_cast<uintptr_t>(a.lse_ptr) % alignof(float) == 0 &&
                          a.nhead_stride_lse >= 0 && a.batch_stride_lse >= 0);
}

} // namespace ck_tile::detail
