// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvDepthwise.hpp
 * @brief The depthwise half of the parse every jitkc depthwise convolution engine shares
 *        (conv_depthwise_valu, conv_depthwise_rows, conv_depthwise_valu_wrw): which problems
 *        parseConvProblem accepted are depthwise in the form the kernels take.
 *
 * The kernels address packed tensors only, channels-last (NHWC / NDHWC) or channels-first
 * (NCHW / NCDHW), x and y in the same layout and the filter packed as [K, 1, T, R, S]. An axis of
 * extent 1 may carry any stride: nothing is read through it. Every extent, padding, stride and
 * dilation is an i32 kernel argument, so a problem whose values do not fit 32 bits is declined
 * here (jitkc also refuses an over-wide value at launch; this is the check, that the safety net).
 * The descriptors restate the layout and the i32 bounds in their applicability, so a UKD can be
 * matched against them without this parse; the engines check both.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

enum class DepthwiseLayout
{
    CHANNELS_LAST,
    CHANNELS_FIRST,
};

/// The KMD `layout` spelling of @p layout ("NHWC" / "NCHW", for every rank).
inline const char* depthwiseLayoutName(DepthwiseLayout layout)
{
    return layout == DepthwiseLayout::CHANNELS_LAST ? "NHWC" : "NCHW";
}

namespace depthwise_detail
{

/// True when @p strides (n, c, d, h, w) are the packed strides of @p extents in @p layout; an
/// extent-1 axis may carry any stride.
inline bool isPacked(const Strides& strides,
                     const std::array<int64_t, TENSOR_DIMS>& extents,
                     DepthwiseLayout layout)
{
    // Axes, innermost first.
    const std::array<size_t, TENSOR_DIMS> order
        = layout == DepthwiseLayout::CHANNELS_LAST ? std::array<size_t, TENSOR_DIMS>{1, 4, 3, 2, 0}
                                                   : std::array<size_t, TENSOR_DIMS>{4, 3, 2, 1, 0};
    int64_t expected = 1;
    for(const size_t axis : order)
    {
        if(extents.at(axis) != 1 && strides.at(axis) != expected)
        {
            return false;
        }
        expected *= extents.at(axis);
    }
    return true;
}

inline bool fitsInt32(int64_t value)
{
    return value >= std::numeric_limits<int32_t>::min()
           && value <= std::numeric_limits<int32_t>::max();
}

} // namespace depthwise_detail

/// The layout x and y are both packed in, with the filter packed, or nullopt. Channels-last wins
/// when both describe the tensors (every kernel then reads the same addresses).
inline std::optional<DepthwiseLayout> depthwiseLayoutOf(const ConvProblem& p)
{
    using depthwise_detail::isPacked;
    const std::array<int64_t, TENSOR_DIMS> w{p.k, 1, p.filter[0], p.filter[1], p.filter[2]};
    if(!isPacked(p.wStrides, w, DepthwiseLayout::CHANNELS_FIRST))
    {
        return std::nullopt;
    }
    const std::array<int64_t, TENSOR_DIMS> x{p.n, p.c, p.in[0], p.in[1], p.in[2]};
    const std::array<int64_t, TENSOR_DIMS> y{p.n, p.k, p.out[0], p.out[1], p.out[2]};
    for(const auto layout : {DepthwiseLayout::CHANNELS_LAST, DepthwiseLayout::CHANNELS_FIRST})
    {
        if(isPacked(p.xStrides, x, layout) && isPacked(p.yStrides, y, layout))
        {
            return layout;
        }
    }
    return std::nullopt;
}

/// Empty when @p p is a depthwise convolution the depthwise kernels address, else why not:
/// groups == C, K == @p multiplier * C (@p multiplier 1 for forward and backward data), x, y and w
/// packed (depthwiseLayoutOf), and every extent, padding, stride and dilation, and the mirrored
/// padding backward data runs with (dilation (filter - 1) - padding), within 32 bits.
inline std::string depthwiseRefusal(const ConvProblem& p, int64_t maxMultiplier = 1)
{
    using depthwise_detail::fitsInt32;
    if(p.groups != p.c || p.k % p.c != 0 || p.k / p.c < 1 || p.k / p.c > maxMultiplier)
    {
        return maxMultiplier == 1 ? "not depthwise (groups == C == K)"
                                  : "not depthwise (groups == C, K a supported multiple of C)";
    }
    if(!depthwiseLayoutOf(p).has_value())
    {
        return "x, y and w are not all packed in one layout (NHWC or NCHW)";
    }
    for(const int64_t value : {p.n, p.c, p.k})
    {
        if(!fitsInt32(value))
        {
            return "an extent does not fit 32 bits";
        }
    }
    for(size_t a = 0; a < SPATIAL_DIMS; ++a)
    {
        const int64_t mirrored = p.dilation.at(a) * (p.filter.at(a) - 1) - p.prePadding.at(a);
        for(const int64_t value : {p.in.at(a),
                                   p.out.at(a),
                                   p.filter.at(a),
                                   p.prePadding.at(a),
                                   p.stride.at(a),
                                   p.dilation.at(a),
                                   mirrored})
        {
            if(!fitsInt32(value))
            {
                return "an extent, padding, stride or dilation does not fit 32 bits";
            }
        }
    }
    return {};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
