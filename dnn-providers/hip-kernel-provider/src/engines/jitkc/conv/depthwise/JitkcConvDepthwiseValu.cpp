// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string>
#include <string_view>
#include <vector>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwise.hpp"

/**
 * @file JitkcConvDepthwiseValu.cpp
 * @brief jitkc:conv_depthwise_valu_{fwd,bwd}: the VALU depthwise convolution cores
 *        (src/engines/jitkc/conv/conv_depthwise_valu_*, module dw.valu), compiled at plan build. Port
 *        of the hip kernel provider's CONV_DEPTHWISE_VALU_{FWD,BWD}.
 *
 * Every UKD is one knob vector of the descriptor's shipped catalog (variant, filter, stride,
 * tile, dtype, layout, rank). The graph match takes every depthwise problem in a packed layout
 * (JitkcConvDepthwise.hpp); each UKD's descriptor applicability then says which variants serve
 * it (the floors serve all of them; the tile variants need their filter and unit stride; the
 * gather and phase variants serve strided backward data). Which UKD runs is the ranking's:
 * the floors first, then catalog order, until autotune measures (the HIP original's order).
 * The forward engine takes a fused pointwise chain (JitkcConvEpilogue.hpp) at every variant's
 * output hook.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

struct DepthwiseValuCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return depthwiseRefusal(problem);
    }

    /// The floors first (they serve every problem), every other variant after them.
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        return kernel.getStringMetadata("variant") == "floor" ? 2.0 : 1.0;
    }
};

struct DepthwiseValuFwd : DepthwiseValuCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_depthwise_valu_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_depthwise_valu_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    /// A fused pointwise chain on the f32 results of every variant, at the kernel's hook "y" on
    /// (n, k, z, p, q), i64 (the shared default).
    static constexpr bool FUSION = true;
};

/// Backward data: the forward convolution of dy at unit stride, the gather and the phase blocks
/// at any stride.
struct DepthwiseValuBwd : DepthwiseValuCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_depthwise_valu_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_depthwise_valu_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfDepthwiseValu()
{
    return {engineEntry<DepthwiseValuFwd>(), engineEntry<DepthwiseValuBwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
