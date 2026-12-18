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
 * @file JitkcConvDepthwiseRows.cpp
 * @brief jitkc:conv_depthwise_rows_{fwd,bwd}: the channel-row depthwise convolution cores
 *        (src/engines/jitkc/conv/conv_depthwise_rows_*, module dw.rows), compiled at plan build. Port
 *        of the hip kernel provider's CONV_DEPTHWISE_ROWS_{FWD,BWD}.
 *
 * Every UKD is one knob vector of the descriptor's shipped catalog (variant, filter, stride,
 * block, dtype, layout). The graph match takes every depthwise problem in a packed layout
 * (JitkcConvDepthwise.hpp); each UKD's descriptor applicability then says which serve it: the
 * plane tiles and row bands channels-first 1-D and 2-D (backward data at unit stride), their
 * filter and an LDS halo that fits; the phase and lanes blocks strided row-separable backward
 * data. Every UKD scores alike: catalog order until autotune measures, as the HIP original.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

struct DepthwiseRowsCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        if(problem.spatialRank > 2)
        {
            return "the channel-row cores serve 1-D and 2-D only";
        }
        return depthwiseRefusal(problem);
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }
};

struct DepthwiseRowsFwd : DepthwiseRowsCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_depthwise_rows_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_depthwise_rows_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    /// A fused pointwise chain on the f32 results of both cores, at the kernel's hook "y" on
    /// (n, k, z, p, q), i64 (the shared default).
    static constexpr bool FUSION = true;
};

/// Backward data: the forward forms at unit stride, the phases for strided row-separable problems.
struct DepthwiseRowsBwd : DepthwiseRowsCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_depthwise_rows_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_depthwise_rows_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfDepthwiseRows()
{
    return {engineEntry<DepthwiseRowsFwd>(), engineEntry<DepthwiseRowsBwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
