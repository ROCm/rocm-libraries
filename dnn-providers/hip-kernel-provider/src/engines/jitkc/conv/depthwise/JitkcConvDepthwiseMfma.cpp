// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwise.hpp"

/**
 * @file JitkcConvDepthwiseMfma.cpp
 * @brief jitkc:conv_depthwise_mfma_{fwd,bwd}: the matrix-core depthwise convolution cores
 *        (src/engines/jitkc/conv/conv_depthwise_mfma_*, module dw.mfma), compiled at plan build. Port
 *        of the hip kernel provider's CONV_DEPTHWISE_MFMA_{FWD,BWD}.
 *
 * Every UKD is one knob vector of the descriptor's shipped catalog (layout, atom, filter, stride,
 * waves, depth, fold, rows, dtype). The graph match takes every 16-bit depthwise problem of rank
 * 1 or 2 in a packed layout (JitkcConvDepthwise.hpp); each UKD's descriptor then says which serve
 * it: its layout, its filter, its stride on both axes (backward data: unit stride, run as the
 * forward convolution of dy), unit dilation, channels-last channels a multiple of its block's,
 * each folded image group under 2 GiB, and its atom on the device (the descriptor's constraints:
 * gfx908 f16, gfx90a, gfx942, gfx950). Every UKD scores alike: catalog order until autotune
 * measures, as the HIP original. The forward engine takes a fused pointwise chain at the kernel's
 * output hook.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

struct DepthwiseMfmaCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        if(problem.spatialRank > 2)
        {
            return "the matrix-core cores serve 1-D and 2-D only";
        }
        if(problem.dataType != data_objects::DataType::HALF
           && problem.dataType != data_objects::DataType::BFLOAT16)
        {
            return "the matrix-core cores serve f16 and bf16 only";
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

struct DepthwiseMfmaFwd : DepthwiseMfmaCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_depthwise_mfma_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_depthwise_mfma_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    /// A fused pointwise chain on the f32 accumulators, at the kernel's hook "y" on
    /// (n, k, z, p, q), i64 (the shared default).
    static constexpr bool FUSION = true;
};

/// Backward data at unit stride: the forward convolution of dy with the filter reflected.
struct DepthwiseMfmaBwd : DepthwiseMfmaCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_depthwise_mfma_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_depthwise_mfma_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfDepthwiseMfma()
{
    return {engineEntry<DepthwiseMfmaFwd>(), engineEntry<DepthwiseMfmaBwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
