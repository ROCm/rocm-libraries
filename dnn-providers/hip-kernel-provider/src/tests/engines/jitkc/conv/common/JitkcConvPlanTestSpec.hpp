// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"

/**
 * @file JitkcConvPlanTestSpec.hpp
 * @brief A test-only engine with a two-launch plan, to check the shared engine's workspace and
 *        multi-launch plumbing without a kernel of its own: it applies a 1x1 forward convolution
 *        twice (y = w * (w * x), C = K, so both have x's shape).
 *
 * The first launch is an auxiliary one: the naive forward descriptor, which the UKD names as its
 * auxiliary "conv_naive_fwd", writes w * x to the workspace region "mid". The second is the UKD's own kernel (the
 * naive forward again), reading x from "mid". A 100-byte region "pad" comes first, so "mid"
 * starts at the next 256-byte boundary. The engine is never registered.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_plan_test
{

using jitkc_conv::ConvDirection;
using jitkc_conv::ConvProblem;

/// Bytes of the region the plan puts before "mid".
inline constexpr int64_t PAD_BYTES = 100;

inline int64_t elementBytes(hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    return dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT ? 4 : 2;
}

struct TwiceForward
{
    static constexpr std::string_view ENGINE = "jitkc:conv_test_twice_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_test_twice_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = jitkc_conv::OTHER_FORWARD_CONV_ENGINES;

    /// Only a 1x1, stride-1, unpadded, ungrouped convolution with C = K and x and y laid out
    /// alike: then w * x has x's shape and strides.
    static std::string admits(const ConvProblem& problem,
                              const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/)
    {
        bool ok = problem.c == problem.k && problem.groups == 1 && problem.in == problem.out
                  && problem.xStrides == problem.yStrides;
        for(size_t axis = 0; axis < jitkc_conv::SPATIAL_DIMS; ++axis)
        {
            ok = ok && problem.filter.at(axis) == 1 && problem.stride.at(axis) == 1
                 && problem.prePadding.at(axis) == 0 && problem.postPadding.at(axis) == 0;
        }
        return ok ? std::string() : std::string("not a 1x1 C = K convolution");
    }

    static double score(const ConvProblem& /*problem*/,
                        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static jitkc_conv::ConvPlan
        plan(const ConvProblem& problem,
             const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
             const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        using jitkc_conv::ConvOperand;
        jitkc_conv::ConvPlan plan;
        plan.workspace = {{"pad", PAD_BYTES},
                          {"mid", problem.writtenElements * elementBytes(problem.dataType)}};
        jitkc_conv::ConvLaunch first;
        first.label = "first";
        first.auxiliary = "conv_naive_fwd";
        first.knobs = {{"dtype", std::string(jitkc_conv::jitkcDataTypeName(problem.dataType))}};
        first.pointers = {{"x", ConvOperand::X, {}}, {"w", ConvOperand::W, {}}, {"y", {}, "mid"}};
        jitkc_conv::ConvLaunch second;
        second.label = "main";
        second.pointers = {{"x", {}, "mid"}, {"w", ConvOperand::W, {}}, {"y", ConvOperand::Y, {}}};
        plan.launches = {first, second};
        return plan;
    }
};

/// TwiceForward with a workspace region past any device's cap.
struct OverCap : TwiceForward
{
    static jitkc_conv::ConvPlan plan(const ConvProblem& problem,
                                     const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                     const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
    {
        auto plan = TwiceForward::plan(problem, context, kernel);
        plan.workspace.at(0).bytes = int64_t{1} << 60;
        return plan;
    }
};

/// The naive forward UKD of @p dtype from the jitkc source tree, or nullopt without the tree.
inline std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition>
    naiveForwardKernel(const std::string& dtype)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "naive" / "kernels" / "conv_naive_fwd";
    if(std::filesystem::is_regular_file(directory / "conv_naive_fwd.jitkcd.json"))
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        kernel.name = "conv_naive_fwd.dtype=" + dtype;
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = "conv_naive_fwd.jitkcd.json";
        // The naive forward descriptor is also the engine's auxiliary kernel, by name.
        kernel.metadata = {{"dtype", dtype},
                           {jitkc_conv::AUXILIARIES_FIELD,
                            std::string(R"({"conv_naive_fwd":"conv_naive_fwd.jitkcd.json"})")}};
        kernel.originDirectory = directory;
        // The conv root: a test may name a shared auxiliary in common/kernels/.
        kernel.treeRoot = jitkc_conv_tree_test::convTreeRoot(directory);
        return kernel;
    }
#endif
    (void)dtype;
    return std::nullopt;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_plan_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
