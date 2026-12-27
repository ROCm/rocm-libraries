// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "AlgorithmPlans.hpp"
#include "Fp32PrefixLaunch.hpp"
#include "SplitKvLaunch.hpp"
#include "compilation/KpackProgram.hpp"
#include "device/ScopedDevice.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaPlanUtils.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
namespace graph = kernel_ingestor_engine::sdpa_graph;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using Dims = std::array<int64_t, 4>;
constexpr auto D = splitkv::HEAD_DIM;
constexpr size_t WORKSPACE_ALIGNMENT = 32; // FP32x8 normalized split output stores
constexpr size_t WORKSPACE_SLACK = WORKSPACE_ALIGNMENT - 1;
constexpr int MAX_PAGED_QUERY = 64;
constexpr int MAX_PAGED_SPLITS = 16;
constexpr int KEYS_PER_SPLIT = 256;
// gfx1250 hipDeviceProp_t::maxGridSize[1] is 65535 (gridDim.y=65536 runs zero workgroups).
constexpr int MAX_GRID_Y = 65535;
// Leave room to round up to a full 32-key tile on the device.
constexpr int MAX_PAGED_KEYS = std::numeric_limits<int>::max() - 31;

enum Operand : size_t
{
    Q,
    K,
    V,
    O,
    STATS,
    K_TABLE,
    V_TABLE,
    Q_LENGTH,
    KV_LENGTH,
    NUM_OPERANDS
};

struct Schedule
{
    int b, h, hk, sq, sk, dim;
    bool bshd;
    int bfSplits, f16Splits;
    bool allowIntermediateSplits = false;
};

// Four waves throughout. Keep Q32 GQA single-pass: integrated replay did
// not recover the cost of the merge or justify its 2 MiB scratch.
constexpr std::array<Schedule, 6> SCHEDULES{{
    {1, 32, 8, 1, 2048, D, true, 16, 16, true},
    {4, 32, 8, 1, 4096, D, false, 8, 16},
    {1, 16, 1, 16, 4096, D, true, 8, 8},
    {2, 32, 8, 32, 1024, D, true, 1, 1},
    // BF16 MHA has one live query row per CTA. Split the K/V scan to
    // populate the device at B8 without over-splitting the B16 wave grid.
    {8, 16, 16, 1, 2048, 256, true, 8, 1, true},
    {16, 16, 16, 1, 2048, 256, true, 4, 1, true},
}};

struct Match
{
    splitkv::PagedForward args{};
    std::optional<fp32_prefix::Shape> prefix;
    std::array<std::optional<int64_t>, NUM_OPERANDS> uids{};
    std::array<size_t, NUM_OPERANDS> bytes{};
    size_t workspace = 0;
    bool bf16 = false;
    bool paged = false;
    bool onlinePrefix = false;
};

bool commonFeatures(const SdpaAttributes& a)
{
    return a.implementation() == AttentionImplementation::AUTO && !a.scale_tensor_uid().has_value()
           && !a.attn_mask_tensor_uid().has_value() && !a.sink_token_tensor_uid().has_value()
           && !a.alibi_mask() && !a.cu_seq_len_q_tensor_uid().has_value()
           && !a.cu_seq_len_kv_tensor_uid().has_value() && !a.block_mask_tensor_uid().has_value()
           && a.dropout_probability().value_or(0) == 0 && !a.seed_tensor_uid().has_value()
           && !a.offset_tensor_uid().has_value() && !a.dropout_mask_tensor_uid().has_value()
           && !a.dropout_scale_tensor_uid().has_value() && !a.rng_dump_tensor_uid().has_value()
           && !a.max_tensor_uid().has_value() && !a.sum_exp_tensor_uid().has_value()
           && !a.descale_q_tensor_uid().has_value() && !a.descale_k_tensor_uid().has_value()
           && !a.descale_v_tensor_uid().has_value() && !a.descale_s_tensor_uid().has_value()
           && !a.scale_s_tensor_uid().has_value() && !a.scale_o_tensor_uid().has_value()
           && !a.amax_s_tensor_uid().has_value() && !a.amax_o_tensor_uid().has_value();
}

bool denseFeatures(const SdpaAttributes& a)
{
    return commonFeatures(a)
           && a.generate_stats().value_or(a.stats_tensor_uid().has_value())
                  == a.stats_tensor_uid().has_value()
           && !a.padding_mask() && !a.seq_len_q_tensor_uid().has_value()
           && !a.seq_len_kv_tensor_uid().has_value() && !a.max_seq_len_kv().has_value()
           && !a.page_table_k_tensor_uid().has_value() && !a.page_table_v_tensor_uid().has_value();
}

bool packed(const TensorAttributes& t, const Dims& dims, bool bshd)
{
    const auto h = dims[1];
    const auto s = dims[2];
    const auto d = dims[3];
    const Dims expected{h * s * d, bshd ? d : s * d, bshd ? h * d : d, 1};
    for(uint32_t i = 0; i < dims.size(); ++i)
    {
        const auto stride = t.strides()->Get(i);
        if(t.dims()->Get(i) != dims[i] || stride < 0 || (dims[i] != 1 && stride != expected[i]))
        {
            return false;
        }
    }
    return true;
}

bool mmaCoreMatches16Bit(DataType mmaCoreMode, DataType dtype)
{
    return mmaCoreMode == DataType::UNSET || mmaCoreMode == dtype
           || (dtype == DataType::BFLOAT16 && mmaCoreMode == DataType::HALF);
}

std::optional<Match>
    matchFp32Prefix(const MatchContext& context, const SdpaAttributes& a, size_t cap)
{
    if(!denseFeatures(a) || !a.stats_tensor_uid()
       || (a.mma_core_mode() != DataType::UNSET && a.mma_core_mode() != DataType::FLOAT))
    {
        return std::nullopt;
    }
    asm_sdpa_engine::plan_utils::DiagonalBand band{};
    try
    {
        band = asm_sdpa_engine::plan_utils::resolveDiagonalBand(a);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
    {
        return std::nullopt;
    }
    const auto scale = a.attn_scale_value().value_or(1.0F);
    if(band.alignment != DiagonalAlignment::TOP_LEFT || band.leftBound != -1 || band.rightBound != 0
       || !(std::abs(static_cast<double>(scale)) <= graph::MAX_SOFTMAX_SCALE))
    {
        return std::nullopt;
    }
    Match m;
    m.uids = {a.q_tensor_uid(),
              a.k_tensor_uid(),
              a.v_tensor_uid(),
              a.o_tensor_uid(),
              a.stats_tensor_uid()};
    // Bound admission to the measured layout and geometry. Other FP32 graphs
    // continue to use the general provider; they do not inherit this schedule.
    constexpr std::array<Dims, 5> DIMENSIONS{
        {{1, 8, 384, 128}, {1, 2, 768, 128}, {1, 2, 768, 128}, {1, 8, 384, 128}, {1, 8, 384, 1}}};
    fp32_prefix::Shape args{{}, {}, {}, {}, {}, 8, 2, 384, 768, scale};
    const std::array<fp32_prefix::Stride*, 5> strides{
        &args.q, &args.k, &args.v, &args.o, &args.lse};
    for(size_t i = 0; i < DIMENSIONS.size(); ++i)
    {
        const auto* t = graph::findTensor(context, *m.uids[i]);
        const auto& dims = DIMENSIONS[i];
        if(t == nullptr || !graph::isWellFormedOperand(*t) || t->data_type() != DataType::FLOAT
           || t->ragged_offset_tensor_uid().has_value() || t->ragged_offset_multiplier() != 1
           || !graph::declaresAlignment(*t, i == STATS ? 4 : 16) || !packed(*t, dims, true))
        {
            return std::nullopt;
        }
        for(size_t j = 0; i >= O && j < i; ++j)
        {
            if(m.uids[i] == m.uids[j])
            {
                return std::nullopt;
            }
        }
        *strides[i] = {t->strides()->Get(1), t->strides()->Get(2)};
        m.bytes[i] = static_cast<size_t>(dims[1] * dims[2] * dims[3]) * sizeof(float);
    }
    auto payload = fp32_prefix::workspaceBytes(args);
    auto bytes = (payload != 0 && payload != UINT64_MAX) ? payload + WORKSPACE_SLACK : payload;
    if(bytes > cap)
    {
        payload = fp32_prefix::onlineWorkspaceBytes(args);
        bytes = (payload != 0 && payload != UINT64_MAX) ? payload + WORKSPACE_SLACK : payload;
        m.onlinePrefix = true;
    }
    if(bytes > cap)
    {
        return std::nullopt;
    }
    m.prefix = args;
    m.workspace = static_cast<size_t>(bytes);
    return m;
}

std::optional<Match> matchDense(const MatchContext& context, const SdpaAttributes& a, size_t cap)
{
    if(!denseFeatures(a))
    {
        return std::nullopt;
    }
    asm_sdpa_engine::plan_utils::DiagonalBand band{};
    try
    {
        band = asm_sdpa_engine::plan_utils::resolveDiagonalBand(a);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
    {
        return std::nullopt;
    }
    if(band.alignment != DiagonalAlignment::TOP_LEFT
       && band.alignment != DiagonalAlignment::BOTTOM_RIGHT)
    {
        return std::nullopt;
    }
    Match m;
    auto& args = m.args.base;
    m.uids = {a.q_tensor_uid(),
              a.k_tensor_uid(),
              a.v_tensor_uid(),
              a.o_tensor_uid(),
              a.stats_tensor_uid()};
    std::array<const TensorAttributes*, 5> tensors{};
    for(size_t i = 0; i < tensors.size(); ++i)
    {
        if(!m.uids[i])
        {
            continue;
        }
        const auto* t = graph::findTensor(context, *m.uids[i]);
        if(t == nullptr || !graph::isWellFormedOperand(*t)
           || t->ragged_offset_tensor_uid().has_value() || t->ragged_offset_multiplier() != 1
           || !graph::declaresAlignment(*t, i == 4 ? 4 : 16))
        {
            return std::nullopt;
        }
        for(size_t j = 0; i >= 3 && j < i; ++j)
        {
            if(m.uids[i] == m.uids[j])
            {
                return std::nullopt;
            }
        }
        tensors[i] = t;
    }

    const auto p = graph::problemFor(*tensors[0], *tensors[1]);
    const auto dtype = p.dataType;
    const auto scale = a.attn_scale_value().value_or(1.0f);
    if((dtype != DataType::BFLOAT16 && dtype != DataType::HALF)
       || (p.headSize != 64 && p.headSize != 128 && p.headSize != 256) || p.batch < 1
       || p.batch > 16 || p.numQueryHeads < 1 || p.numQueryHeads > 128 || p.numKvHeads < 1
       || p.numQueryHeads % p.numKvHeads != 0 || p.seqLenQ < 1 || p.seqLenQ > 32
       || p.seqLenKv < 1024 || p.seqLenKv > 32768 || !mmaCoreMatches16Bit(a.mma_core_mode(), dtype)
       || !std::isfinite(scale) || static_cast<double>(scale) < -graph::MAX_SOFTMAX_SCALE
       || static_cast<double>(scale) > graph::MAX_SOFTMAX_SCALE)
    {
        return std::nullopt;
    }
    m.bf16 = dtype == DataType::BFLOAT16;
    const auto b = p.batch;
    const auto h = p.numQueryHeads;
    const auto hk = p.numKvHeads;
    const auto sq = p.seqLenQ;
    const auto sk = p.seqLenKv;
    const auto d = p.headSize;
    const Dims q{b, h, sq, d};
    const Dims kv{b, hk, sk, d};
    const Dims stats{b, h, sq, 1};
    const std::array<Dims, 5> dimensions{q, kv, kv, q, stats};
    const std::array<splitkv::Stride*, 5> strides{&args.q, &args.k, &args.v, &args.o, &args.stats};
    std::array<bool, 2> layout{true, true};
    for(size_t i = 0; i < tensors.size(); ++i)
    {
        if(tensors[i] == nullptr)
        {
            continue;
        }
        const auto& t = *tensors[i];
        const auto& dims = dimensions[i];
        const bool bh = packed(t, dims, false);
        const bool bs = packed(t, dims, true);
        if(t.data_type() != (i == STATS ? DataType::FLOAT : dtype) || (!bh && !bs))
        {
            return std::nullopt;
        }
        if(i != STATS)
        {
            layout[0] &= bh;
            layout[1] &= bs;
        }
        const auto stride
            = [&](uint32_t axis) { return dims[axis] == 1 ? int64_t{0} : t.strides()->Get(axis); };
        *strides[i] = {stride(0), stride(1), stride(2)};
        m.bytes[i] = static_cast<size_t>(dims[0] * dims[1] * dims[2] * dims[3])
                     * (i == STATS ? sizeof(float) : sizeof(uint16_t));
    }
    if(!layout[0] && !layout[1])
    {
        return std::nullopt;
    }
    args.batch = static_cast<int>(b);
    args.heads = static_cast<int>(h);
    args.kvHeads = static_cast<int>(hk);
    args.sq = static_cast<int>(sq);
    args.sk = static_cast<int>(sk);
    args.dim = static_cast<int>(d);
    args.scale = scale;
    band = asm_sdpa_engine::plan_utils::makeCoveringBoundsUnbound(band, sq, sk);
    args.left = static_cast<int>(band.leftBound);
    args.right = static_cast<int>(band.rightBound);
    args.bottomRight = band.alignment == DiagonalAlignment::BOTTOM_RIGHT;

    // Mirror the kernel's packed query tiles, counting only tiles with work.
    const int groupRows = (args.heads / args.kvHeads) * args.sq;
    const int offset = args.bottomRight ? args.sk - args.sq : 0;
    int liveTiles = 0;
    int longest = 0;
    for(int row = 0; row < groupRows; row += splitkv::QUERY_TILE)
    {
        const int end = std::min(row + splitkv::QUERY_TILE, groupRows) - 1;
        const bool oneHead = row / args.sq == end / args.sq;
        const int qMin = oneHead ? row % args.sq : 0;
        const int qMax = oneHead ? end % args.sq : args.sq - 1;
        const int lo = args.left < 0 ? 0 : std::max(0, qMin + offset - args.left);
        const int hi = args.right < 0 ? args.sk : std::min(args.sk, qMax + offset + args.right + 1);
        if(lo < hi)
        {
            ++liveTiles;
            longest = std::max(longest, hi - lo);
        }
    }
    // Smaller head groups need more independent CTAs; bound the split count
    // by useful key work and by the merge's single-wave metadata capacity.
    const auto populated = std::max<int64_t>(1, b * hk * liveTiles);
    constexpr int TARGET_CTAS = 128;
    auto splits
        = std::clamp<int64_t>(std::min((TARGET_CTAS + populated - 1) / populated,
                                       int64_t{(longest + KEYS_PER_SPLIT - 1) / KEYS_PER_SPLIT}),
                              1,
                              MAX_PAGED_SPLITS);
    bool exact = false;
    bool allowIntermediateSplits = false;
    if(args.left < 0 && args.right < 0)
    {
        for(const auto& s : SCHEDULES)
        {
            if(d == s.dim && b == s.b && h == s.h && hk == s.hk && sq == s.sq && sk == s.sk
               && layout[s.bshd ? 1U : 0U])
            {
                splits = m.bf16 ? s.bfSplits : s.f16Splits;
                exact = true;
                allowIntermediateSplits = s.allowIntermediateSplits;
                break;
            }
        }
    }
    const auto bytesPerSplit = static_cast<size_t>(b * h * sq * (d + 2)) * sizeof(float);
    const size_t usableCap = cap >= WORKSPACE_SLACK ? cap - WORKSPACE_SLACK : 0;
    // Four splits fill the device on this aligned GQA shape. Below exact fit,
    // keep the incumbent two-split schedule (or its single-pass fallback).
    if(m.bf16 && d == D && b == 1 && layout[1] && args.left < 0 && args.right < 0 && h == 32
       && hk == 8 && sq == 32 && sk == 8192 && usableCap / bytesPerSplit >= 4)
    {
        splits = 4;
    }
    const auto fitting = std::max<size_t>(1, usableCap / bytesPerSplit);
    if(allowIntermediateSplits)
    {
        // Use only the measured powers of two for this decode schedule.
        while(static_cast<size_t>(splits) > fitting)
        {
            splits /= 2;
        }
        args.splits = static_cast<int>(splits);
    }
    else
    {
        args.splits = exact && static_cast<size_t>(splits) > fitting
                          ? 1
                          : static_cast<int>(std::min(static_cast<size_t>(splits), fitting));
    }
    if(args.splits > 1)
    {
        m.workspace = bytesPerSplit * static_cast<size_t>(args.splits) + WORKSPACE_SLACK;
    }
    return m;
}

bool output(size_t i)
{
    return i == O || i == STATS;
}

constexpr int64_t alignment(size_t i)
{
    return i <= O ? 16 : 4;
}

struct View
{
    Dims dims{};
    splitkv::Stride stride{};
};

// Bounds the full address span, including holes in a strided cache/table,
// before any dimensions or strides are narrowed or passed to the GPU.
bool readView(const TensorAttributes& t, size_t role, View& view, size_t& bytes)
{
    const bool vector = role <= O;
    if(!graph::isWellFormedOperand(t) || t.ragged_offset_tensor_uid().has_value()
       || t.ragged_offset_multiplier() != 1 || !graph::declaresAlignment(t, alignment(role))
       || (vector && t.strides()->Get(3) != 1))
    {
        return false;
    }

    const int64_t item = vector ? sizeof(uint16_t) : sizeof(int32_t);
    constexpr auto LIMIT = std::numeric_limits<std::ptrdiff_t>::max();
    std::array<std::pair<int64_t, int64_t>, 4> axes{}; // stride, extent
    for(uint32_t i = 0; i < view.dims.size(); ++i)
    {
        const auto dim = t.dims()->Get(i);
        const auto stride = t.strides()->Get(i);
        if(stride < 0)
        {
            return false;
        }
        view.dims[i] = dim;
        if(dim == 1)
        {
            continue; // arbitrary nonnegative strides on singleton axes
        }
        if(stride == 0 || (vector && i < 3 && stride % (alignment(role) / item) != 0))
        {
            return false;
        }
        axes[i] = {stride, dim};
    }
    view.stride = {axes[0].first, axes[1].first, axes[2].first};
    const bool writes = output(role);
    if(writes)
    {
        // Each written stride must clear the whole span of its inner axes.
        std::sort(axes.begin(), axes.end());
    }
    int64_t span = 1;
    for(const auto& [stride, dim] : axes)
    {
        if(stride == 0) // singleton
        {
            continue;
        }
        if((writes && stride < span) || stride > (LIMIT / item - span) / (dim - 1))
        {
            return false;
        }
        span += (dim - 1) * stride;
    }
    bytes = static_cast<size_t>(span * item);
    return true;
}

std::optional<Match> matchPaged(const MatchContext& context, const SdpaAttributes& a, size_t cap)
{
    // Padding is defined by the presence of both lengths (SEM-008), regardless
    // of whether the producer also sets padding_mask.
    const bool stats = a.stats_tensor_uid().has_value();
    if(!commonFeatures(a) || a.generate_stats().value_or(stats) != stats
       || !a.page_table_k_tensor_uid() || !a.page_table_v_tensor_uid() || !a.seq_len_q_tensor_uid()
       || !a.seq_len_kv_tensor_uid())
    {
        return std::nullopt;
    }

    asm_sdpa_engine::plan_utils::DiagonalBand band{};
    try
    {
        band = asm_sdpa_engine::plan_utils::resolveDiagonalBand(a);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
    {
        return std::nullopt;
    }
    if(band.alignment != DiagonalAlignment::TOP_LEFT
       && band.alignment != DiagonalAlignment::BOTTOM_RIGHT)
    {
        return std::nullopt;
    }

    Match m;
    m.paged = true;
    m.uids = {a.q_tensor_uid(),
              a.k_tensor_uid(),
              a.v_tensor_uid(),
              a.o_tensor_uid(),
              std::nullopt,
              a.page_table_k_tensor_uid(),
              a.page_table_v_tensor_uid(),
              a.seq_len_q_tensor_uid(),
              a.seq_len_kv_tensor_uid()};
    if(stats)
    {
        m.uids[STATS] = a.stats_tensor_uid();
    }
    const auto* q = graph::findTensor(context, *m.uids[Q]);
    const auto dtype = q != nullptr ? q->data_type() : DataType::UNSET;
    const auto scale = a.attn_scale_value().value_or(1.0f);
    if((dtype != DataType::BFLOAT16 && dtype != DataType::HALF)
       || !mmaCoreMatches16Bit(a.mma_core_mode(), dtype) || !std::isfinite(scale)
       || static_cast<double>(scale) < -graph::MAX_SOFTMAX_SCALE
       || static_cast<double>(scale) > graph::MAX_SOFTMAX_SCALE)
    {
        return std::nullopt;
    }

    std::array<View, NUM_OPERANDS> views{};
    for(size_t i = 0; i < views.size(); ++i)
    {
        if(!m.uids[i])
        {
            continue;
        }
        const auto* t = graph::findTensor(context, *m.uids[i]);
        DataType expected = DataType::INT32;
        if(i <= O)
        {
            expected = dtype;
        }
        else if(i == STATS)
        {
            expected = DataType::FLOAT;
        }
        if(t == nullptr || t->data_type() != expected || !readView(*t, i, views[i], m.bytes[i]))
        {
            return std::nullopt;
        }
        for(size_t j = 0; j < i; ++j)
        {
            if((output(i) || output(j)) && m.uids[i] == m.uids[j])
            {
                return std::nullopt;
            }
        }
    }

    const auto [b, h, sq, d] = views[Q].dims;
    const auto [kp, hk, ks, kd] = views[K].dims;
    const auto [vp, hv, vs, vd] = views[V].dims;
    if((d != 64 && d != D && d != 256) || kd != d || vd != d || hv != hk || h % hk != 0
       || sq > MAX_PAGED_QUERY || b > MAX_GRID_Y / hk || h > graph::INT32_LIMIT
       || views[O].dims != views[Q].dims || (stats && views[STATS].dims != Dims{b, h, sq, 1})
       || views[Q_LENGTH].dims != Dims{b, 1, 1, 1} || views[KV_LENGTH].dims != Dims{b, 1, 1, 1}
       || kp > graph::INT32_LIMIT || vp > graph::INT32_LIMIT || ks > graph::INT32_LIMIT
       || vs > graph::INT32_LIMIT)
    {
        return std::nullopt;
    }
    const auto nrows = b * h * sq;
    // The merge launches one wave per row. Keep its work-item grid in range.
    if(nrows > graph::INT32_LIMIT / 32)
    {
        return std::nullopt;
    }

    const auto kw = views[K_TABLE].dims[2];
    const auto vw = views[V_TABLE].dims[2];
    if(views[K_TABLE].dims != Dims{b, 1, kw, 1} || views[V_TABLE].dims != Dims{b, 1, vw, 1}
       || kw > graph::INT32_LIMIT || vw > graph::INT32_LIMIT)
    {
        return std::nullopt;
    }
    // Both sides are paged and neither bias nor RNG dump is supported, so the
    // SEM-009 inferred extent is the smaller capacity. Widths must be exact.
    const auto sk = a.max_seq_len_kv() ? int64_t{*a.max_seq_len_kv()} : std::min(kw * ks, vw * vs);
    if(sk <= 0 || sk > MAX_PAGED_KEYS || kw != 1 + (sk - 1) / ks || vw != 1 + (sk - 1) / vs)
    {
        return std::nullopt;
    }

    m.bf16 = dtype == DataType::BFLOAT16;
    auto& p = m.args;
    p.base = {views[Q].stride,
              views[K].stride,
              views[V].stride,
              views[O].stride,
              views[STATS].stride,
              static_cast<int>(b),
              static_cast<int>(h),
              static_cast<int>(hk),
              static_cast<int>(sq),
              static_cast<int>(sk),
              1,
              scale,
              static_cast<int>(d)};
    p.kPage = {static_cast<int>(ks),
               static_cast<int>(kp),
               static_cast<int>(kw),
               views[K_TABLE].stride.b,
               views[K_TABLE].stride.s};
    p.vPage = {static_cast<int>(vs),
               static_cast<int>(vp),
               static_cast<int>(vw),
               views[V_TABLE].stride.b,
               views[V_TABLE].stride.s};
    p.qLengthStride = views[Q_LENGTH].stride.b;
    p.kvLengthStride = views[KV_LENGTH].stride.b;
    // Any larger bound covers the cache/query span for all valid actual lengths.
    const auto maxDistance = std::max(sq, sk);
    p.base.left = static_cast<int>(std::min(band.leftBound, maxDistance));
    p.base.right = static_cast<int>(std::min(band.rightBound, maxDistance));
    p.base.bottomRight = band.alignment == DiagonalAlignment::BOTTOM_RIGHT;

    // Bound the device's per-tile visible range by the union over all live query
    // rows. The TL diagonal starts at key 0, so only the right bound limits
    // this union. The BR diagonal ends at the actual last KV key, so only the
    // left bound limits it, even as the per-batch lengths change.
    const auto limitingBound = p.base.bottomRight ? p.base.left : p.base.right;
    const auto span = limitingBound < 0 ? sk : std::min(sk, sq + limitingBound);
    const auto usefulSplits = std::min<int64_t>(MAX_PAGED_SPLITS, 1 + (span - 1) / KEYS_PER_SPLIT);
    const auto bytesPerSplit = static_cast<size_t>(nrows * (d + 2)) * sizeof(float);
    const size_t usableCap = cap >= WORKSPACE_SLACK ? cap - WORKSPACE_SLACK : 0;
    const auto fitting = std::max<size_t>(1, usableCap / bytesPerSplit);
    p.base.splits = static_cast<int>(std::min(static_cast<size_t>(usefulSplits), fitting));
    if(p.base.splits > 1)
    {
        m.workspace = bytesPerSplit * static_cast<size_t>(p.base.splits) + WORKSPACE_SLACK;
    }
    return m;
}

std::optional<Match> match(const MatchContext& context, size_t cap)
{
    const std::string_view arch = context.deviceProperties.gcnArchName;
    const auto wave = context.deviceProperties.warpSize;
    const auto* a = graph::sdpaNode(context);
    if(arch.substr(0, arch.find(':')) != "gfx1250" || (wave != 0 && wave != 32) || a == nullptr
       || context.graph.getGraph().is_override_shape_enabled() || !graph::computesInFloat(context))
    {
        return std::nullopt;
    }
    if(a->page_table_k_tensor_uid() || a->page_table_v_tensor_uid())
    {
        return matchPaged(context, *a, cap);
    }
    const auto* q = graph::findTensor(context, a->q_tensor_uid());
    return q != nullptr && q->data_type() == DataType::FLOAT ? matchFp32Prefix(context, *a, cap)
                                                             : matchDense(context, *a, cap);
}

[[noreturn]] void badBuffer(const char* detail)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM, detail);
}

bool overlaps(const void* a, size_t aBytes, const void* b, size_t bBytes)
{
    const auto x = reinterpret_cast<uintptr_t>(a);
    const auto y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < aBytes : x - y < bBytes;
}

class SplitKvPlan final : public Plan
{
public:
    SplitKvPlan(Match matched, int device, std::shared_ptr<const compilation::KpackProgram> program)
        : _matched(matched)
        , _device(device)
        , _program(std::move(program))
    {
    }

    size_t getWorkspaceSize(const Handle& /*handle*/) const override
    {
        return _matched.workspace;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* buffers,
                 uint32_t count,
                 void* workspace) const override
    {
        if(buffers == nullptr)
        {
            badBuffer("gfx1250 split-KV: missing device buffer list");
        }
        std::array<void*, NUM_OPERANDS> ptrs{};
        for(size_t i = 0; i < ptrs.size(); ++i)
        {
            if(!_matched.uids[i])
            {
                continue;
            }
            auto* ptr = hipdnn_plugin_sdk::findDeviceBuffer(*_matched.uids[i], buffers, count).ptr;
            if(ptr == nullptr
               || reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(alignment(i)) != 0)
            {
                badBuffer("gfx1250 split-KV: null or misaligned operand");
            }
            for(size_t j = 0; j < i; ++j)
            {
                if(ptrs[j] != nullptr && (output(i) || output(j))
                   && overlaps(ptr, _matched.bytes[i], ptrs[j], _matched.bytes[j]))
                {
                    badBuffer("gfx1250 split-KV: overlapping output and operand");
                }
            }
            ptrs[i] = ptr;
        }
        float* alignedWorkspace = nullptr;
        size_t usableWorkspace = 0;
        if(_matched.workspace != 0)
        {
            const auto raw = reinterpret_cast<uintptr_t>(workspace);
            if(workspace == nullptr
               || raw > std::numeric_limits<uintptr_t>::max() - _matched.workspace)
            {
                badBuffer("gfx1250 split-KV: missing or invalid workspace");
            }
            for(size_t i = 0; i < ptrs.size(); ++i)
            {
                if(ptrs[i] != nullptr
                   && overlaps(workspace, _matched.workspace, ptrs[i], _matched.bytes[i]))
                {
                    badBuffer("gfx1250 split-KV: workspace overlaps an operand");
                }
            }
            const size_t pad
                = (WORKSPACE_ALIGNMENT - raw % WORKSPACE_ALIGNMENT) % WORKSPACE_ALIGNMENT;
            alignedWorkspace
                = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + pad);
            usableWorkspace = _matched.workspace - pad;
        }
        const splitkv::Buffers args{static_cast<const uint16_t*>(ptrs[Q]),
                                    static_cast<const uint16_t*>(ptrs[K]),
                                    static_cast<const uint16_t*>(ptrs[V]),
                                    static_cast<uint16_t*>(ptrs[O]),
                                    static_cast<float*>(ptrs[STATS]),
                                    alignedWorkspace};
        const auto stream = handle.getStream();
        int streamDevice = -1;
        if(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice) != hipSuccess
           || streamDevice != _device)
        {
            badBuffer("gfx1250 split-KV: invalid execution stream device");
        }
        const device::ScopedDevice bind(_device);
        if(!bind.bound())
        {
            badBuffer("gfx1250 split-KV: cannot bind execution device");
        }
        hipError_t status;
        if(_matched.prefix)
        {
            const fp32_prefix::Buffers prefixBuffers{static_cast<const float*>(ptrs[Q]),
                                                     static_cast<const float*>(ptrs[K]),
                                                     static_cast<const float*>(ptrs[V]),
                                                     static_cast<float*>(ptrs[O]),
                                                     static_cast<float*>(ptrs[STATS]),
                                                     alignedWorkspace};
            const auto launch
                = _matched.onlinePrefix ? fp32_prefix::launchOnline : fp32_prefix::launch;
            status = launch(
                _program->module(), *_matched.prefix, prefixBuffers, usableWorkspace, stream);
        }
        else if(_matched.paged)
        {
            status = splitkv::launchPagedForward(_program->module(),
                                                 _matched.bf16,
                                                 _matched.args,
                                                 {args,
                                                  static_cast<const int32_t*>(ptrs[K_TABLE]),
                                                  static_cast<const int32_t*>(ptrs[V_TABLE]),
                                                  static_cast<const int32_t*>(ptrs[Q_LENGTH]),
                                                  static_cast<const int32_t*>(ptrs[KV_LENGTH])},
                                                 stream);
        }
        else
        {
            status = splitkv::launchForward(
                _program->module(), _matched.bf16, _matched.args.base, args, stream);
        }
        if(status != hipSuccess)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                std::string("gfx1250 split-KV launch failed: ") + hipGetErrorString(status));
        }
    }

private:
    const Match _matched;
    const int _device;
    std::shared_ptr<const compilation::KpackProgram> _program;
};

std::optional<Match>
    matchCandidate(const MatchContext& context, ForwardModule module, int splits, size_t maxCap)
{
    const auto best = match(context, maxCap);
    if(!best)
    {
        return std::nullopt;
    }
    if(best->prefix.has_value())
    {
        if(module != ForwardModule::FP32_PREFIX)
        {
            return std::nullopt;
        }
        if(splits == 1)
        {
            const auto online = match(context, 0);
            return online && online->workspace <= maxCap ? online : std::nullopt;
        }
        if(splits == 2 && !best->onlinePrefix)
        {
            return best;
        }
        return std::nullopt;
    }
    if(module != ForwardModule::SPLIT_KV)
    {
        return std::nullopt;
    }
    const int defaultSplits = best->args.base.splits;
    if(splits < 1 || splits > defaultSplits)
    {
        return std::nullopt;
    }
    if(splits == defaultSplits)
    {
        return best;
    }
    if(splits == 1)
    {
        return match(context, 0);
    }
    if(best->workspace <= WORKSPACE_SLACK)
    {
        return std::nullopt;
    }
    const size_t bytesPerSplit
        = (best->workspace - WORKSPACE_SLACK) / static_cast<size_t>(defaultSplits);
    const size_t candidateCap = bytesPerSplit * static_cast<size_t>(splits) + WORKSPACE_SLACK;
    const auto candidate = match(context, candidateCap);
    if(!candidate || candidate->prefix.has_value() || candidate->args.base.splits != splits)
    {
        return std::nullopt;
    }
    return candidate;
}

std::unique_ptr<Plan> buildPlan(const Match& matched,
                                int deviceId,
                                std::shared_ptr<const compilation::KpackProgram> program)
{
    const device::ScopedDevice bind(deviceId);
    if(!bind.bound())
    {
        badBuffer("gfx1250 split-KV: cannot bind preparation device");
    }
    if(!program)
    {
        badBuffer("gfx1250 split-KV: program is null");
    }
    const hipError_t status
        = matched.prefix ? fp32_prefix::resolveKernels(program->module(), matched.onlinePrefix)
                         : splitkv::resolveKernels(
                               program->module(), matched.bf16, matched.paged, matched.args.base);
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string("gfx1250 split-KV kernel resolution failed: ") + hipGetErrorString(status));
    }
    return std::make_unique<SplitKvPlan>(matched, deviceId, std::move(program));
}
} // namespace

std::optional<size_t> forwardWorkspace(const MatchContext& context, size_t cap)
{
    const auto matched = match(context, cap);
    return matched ? std::optional<size_t>{matched->workspace} : std::nullopt;
}

std::optional<size_t> forwardWorkspaceForCandidate(const MatchContext& context,
                                                   ForwardModule module,
                                                   int splits,
                                                   size_t maxCap)
{
    const auto matched = matchCandidate(context, module, splits, maxCap);
    return matched ? std::optional<size_t>{matched->workspace} : std::nullopt;
}

std::unique_ptr<Plan>
    makeForwardPlanForCandidate(const MatchContext& context,
                                ForwardModule module,
                                int splits,
                                size_t maxCap,
                                std::shared_ptr<const compilation::KpackProgram> program)
{
    const auto matched = matchCandidate(context, module, splits, maxCap);
    if(!matched)
    {
        return nullptr;
    }
    return buildPlan(*matched, context.deviceId, std::move(program));
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
