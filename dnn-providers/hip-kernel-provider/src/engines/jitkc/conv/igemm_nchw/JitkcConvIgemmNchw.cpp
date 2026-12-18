// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/igemm_nchw/JitkcConvIgemmNchw.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file JitkcConvIgemmNchw.cpp
 * @brief jitkc:conv_igemm_nchw_bwd and its three-bf16 sibling jitkc:conv_igemm_nchw_bwd_tf32
 *        (JitkcConvIgemmNchw.hpp): their specs for the shared jitkc convolution engine. JIT only;
 *        the descriptors come from the kernel's hkp_engine.cmake.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();

/// True when @p strides (n, c, d, h, w) are packed channels-first for @p extents; an extent-1 axis
/// may carry any stride.
bool channelsFirst(const Strides& strides, const std::array<int64_t, TENSOR_DIMS>& extents)
{
    int64_t expected = 1;
    for(size_t axis = TENSOR_DIMS; axis-- > 0;)
    {
        if(extents.at(axis) != 1 && strides.at(axis) != expected)
        {
            return false;
        }
        expected *= extents.at(axis);
    }
    return true;
}

bool fitsInt(int64_t value)
{
    return value >= 0 && value <= INT_LIMIT;
}

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int64_t elementBytes(hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    return dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT ? 4 : 2;
}

struct IgemmNchwBwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_nchw_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_nchw_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;

    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return igemmNchwAdmits(problem);
    }

    static double score(const ConvProblem& problem,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        try
        {
            return igemmNchwScore(problem, kernel);
        }
        catch(const std::exception&)
        {
            return -1.0;
        }
    }
};

/// Three-bf16 (TF32): fp32 graphs the exact engine serves, where the original measured it paying;
/// the exact engine's score; the split, then the kernel on the 3K problem.
struct IgemmNchwBwdTf32
{
    static constexpr std::string_view ENGINE = "jitkc:conv_igemm_nchw_bwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_igemm_nchw_bwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;

    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        return igemmNchwTf32Admits(problem, context.deviceProperties.gcnArchName);
    }

    static double score(const ConvProblem& problem,
                        const MatchContext& context,
                        const KernelDefinition& kernel)
    {
        return IgemmNchwBwd::score(problem, context, kernel);
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& /*context*/,
                         const KernelDefinition& /*kernel*/)
    {
        return igemmNchwTf32Plan(problem);
    }
};

/// Packed channels-first element strides of @p extents (outermost first).
Strides packedStrides(const std::array<int64_t, TENSOR_DIMS>& extents)
{
    Strides strides{};
    int64_t running = 1;
    for(size_t axis = TENSOR_DIMS; axis-- > 0;)
    {
        strides.at(axis) = running;
        running *= extents.at(axis);
    }
    return strides;
}

/// conv_tf32_split's block patterns (2 bits a k block: 0 hi, 1 lo, 2 hi with infinities zeroed).
constexpr int64_t SPLIT_PATTERN_A = 0 | (2 << 2) | (1 << 4); ///< dy: [hi | hi' | lo]
constexpr int64_t SPLIT_PATTERN_B = 0 | (1 << 2) | (2 << 4); ///< filter: [hi | lo | hi']

} // namespace

std::string igemmNchwAdmits(const ConvProblem& p)
{
    if(p.groups != 1)
    {
        return "groups other than 1";
    }
    if(p.flipFilter)
    {
        return "convolution mode";
    }
    if(!channelsFirst(p.xStrides, {p.n, p.c, p.in[0], p.in[1], p.in[2]})
       || !channelsFirst(p.yStrides, {p.n, p.k, p.out[0], p.out[1], p.out[2]})
       || !channelsFirst(p.wStrides, {p.k, p.c, p.filter[0], p.filter[1], p.filter[2]}))
    {
        return "an operand that is not packed channels-first (NCHW, NCDHW, K C T R S)";
    }
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        if(p.dilation.at(axis) != 1 && p.stride.at(axis) != 1)
        {
            return "a dilation along a strided axis";
        }
    }
    std::vector<int64_t> values{p.n, p.c, p.k};
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        values.insert(values.end(),
                      {p.in.at(axis),
                       p.out.at(axis),
                       p.filter.at(axis),
                       p.prePadding.at(axis),
                       p.stride.at(axis),
                       p.dilation.at(axis)});
    }
    for(const int64_t value : values)
    {
        if(!fitsInt(value))
        {
            return "an extent, padding, stride or dilation past 32 bits";
        }
    }
    const int64_t eb = elementBytes(p.dataType);
    const auto dyImage = pack_features::checkedProduct({p.k, p.out[0], p.out[1], p.out[2], eb});
    const auto filter
        = pack_features::checkedProduct({p.k, p.c, p.filter[0], p.filter[1], p.filter[2], eb});
    const auto rows = pack_features::checkedProduct({p.n, p.in[0], p.in[1]});
    if(!dyImage.has_value() || *dyImage > INT_LIMIT || !filter.has_value() || *filter > INT_LIMIT)
    {
        return "a dy image or a filter past 2^31 bytes";
    }
    if(!rows.has_value() || *rows > IGEMM_NCHW_MAX_GRID_YZ)
    {
        return "images times dx rows past the grid's third axis";
    }
    return {};
}

IgemmNchwTile igemmNchwTileOf(int64_t code)
{
    IgemmNchwTile tile;
    tile.bmq = code / 10000000;
    tile.bn = code / 10000 % 1000;
    return tile;
}

double igemmNchwScore(const ConvProblem& problem, const KernelDefinition& kernel)
{
    const int64_t mma = kernel.getIntMetadata("mma");
    const int64_t flat = kernel.getIntMetadata("flat");
    const int64_t stride = kernel.getIntMetadata("stride");
    const auto tile = igemmNchwTileOf(kernel.getIntMetadata("tile"));
    if(tile.bmq < 1 || tile.bn < 1 || stride < 1)
    {
        return -1.0;
    }
    // The share of the launched tile that is real work, along the channels and along the dx row
    // (flat: the flattened dy plane).
    const auto used = [](int64_t extent, int64_t step) {
        return static_cast<double>(extent) / static_cast<double>(divUp(extent, step) * step);
    };
    const int64_t positions
        = flat > 0 ? problem.n * problem.out[0] * problem.out[1] * problem.out[2] : problem.in[2];
    const int64_t span = flat > 0 ? tile.bmq : tile.bmq * stride;
    double score = 1.0 + used(problem.c, tile.bn) * used(positions, span);
    if(mma > 0)
    {
        score += 2.0;
    }
    if(flat > 0)
    {
        score += 1.0;
    }
    return score;
}

std::string igemmNchwTf32Admits(const ConvProblem& problem, std::string_view gcnArchName)
{
    if(problem.dataType != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        return "three-bf16 serves fp32 graphs";
    }
    const auto why = igemmNchwAdmits(problem);
    if(!why.empty())
    {
        return why;
    }
    // The original's threeBf16Pays: timed against the best exact config on its top fp32 shapes,
    // three-bf16 ran at 0.05-0.74x on gfx90a, gfx942 and gfx950, and on gfx1201 (whose fp32 runs
    // on FMA) at 1.07x and 1.46x for 3-D 3x3x3 stride-2 layers, 0.15-0.79x elsewhere. It admits
    // that class on the wave32 bf16 WMMA targets (gfx1250 included) only.
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(gcnArchName);
    if(arch.substr(0, 5) != "gfx11" && arch.substr(0, 5) != "gfx12")
    {
        return "three-bf16 is admitted on the wave32 bf16 WMMA targets only (measured slower "
               "than exact elsewhere)";
    }
    if(problem.spatialRank != 3 || problem.stride[0] < 2 || problem.stride[1] < 2
       || problem.stride[2] < 2 || problem.filter[0] * problem.filter[1] * problem.filter[2] < 27)
    {
        return "three-bf16 is admitted on 3-D problems strided by 2 or more along every axis with "
               "at least 27 filter taps only (measured slower than exact elsewhere)";
    }
    return {};
}

ConvPlan igemmNchwTf32Plan(const ConvProblem& problem)
{
    const auto& p = problem;
    const int64_t k3 = p.k * 3;
    const int64_t dyPlane = p.out[0] * p.out[1] * p.out[2];
    const int64_t filterRun = p.c * p.filter[0] * p.filter[1] * p.filter[2];
    const auto ysplit = pack_features::checkedProduct({p.n, k3, dyPlane, 2});
    const auto wsplit = pack_features::checkedProduct({k3, filterRun, 2});
    if(!ysplit.has_value() || !wsplit.has_value())
    {
        return {};
    }
    ConvPlan plan;
    plan.workspace = {{"ysplit", *ysplit}, {"wsplit", *wsplit}};
    ConvLaunch split;
    split.label = "split";
    split.auxiliary = "conv_tf32_split";
    split.pointers = {{"a_src", ConvOperand::Y},
                      {"a_dst", {}, "ysplit"},
                      {"b_src", ConvOperand::W},
                      {"b_dst", {}, "wsplit"}};
    split.ints = {{"a_outer", p.n},
                  {"a_groups", 1},
                  {"a_cg", p.k},
                  {"a_inner", dyPlane},
                  {"a_pattern", SPLIT_PATTERN_A},
                  {"b_outer", 1},
                  {"b_groups", 1},
                  {"b_cg", p.k},
                  {"b_inner", filterRun},
                  {"b_pattern", SPLIT_PATTERN_B}};
    plan.launches.push_back(split);
    // The kernel on the bf16 problem with 3K reduction channels: dy and the filter are the
    // packed splits (their strides stated for the descriptor's layout checks), dx the graph's.
    ConvLaunch kernelLaunch;
    kernelLaunch.label = "main";
    kernelLaunch.pointers = {{"x", ConvOperand::X}, {"w", {}, "wsplit"}, {"y", {}, "ysplit"}};
    const auto ys = packedStrides({p.n, k3, p.out[0], p.out[1], p.out[2]});
    const auto ws = packedStrides({k3, p.c, p.filter[0], p.filter[1], p.filter[2]});
    kernelLaunch.ints = {{"K", k3},
                         {"y_sn", ys.at(0)},
                         {"y_sk", ys.at(1)},
                         {"y_sz", ys.at(2)},
                         {"y_sp", ys.at(3)},
                         {"y_sq", ys.at(4)},
                         {"w_sk", ws.at(0)},
                         {"w_sc", ws.at(1)},
                         {"w_sd", ws.at(2)},
                         {"w_sh", ws.at(3)},
                         {"w_sw", ws.at(4)}};
    plan.launches.push_back(kernelLaunch);
    return plan;
}

std::vector<EngineEntry> enginesOfIgemmNchw()
{
    return {engineEntry<IgemmNchwBwd>(), engineEntry<IgemmNchwBwdTf32>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
