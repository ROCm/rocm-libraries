// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <string_view>

#include <gtest/gtest.h>

#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradMatcherTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx950ConvWgradMatchers.cpp
 * @brief hipkernel:Gfx950ConvWgradAot's graph matcher, reached through the registry by the
 *        name its descriptors carry: the problem it binds, and the host gates on the graph
 *        that feed device bounds (dY's dims against the problem, packed NHWC strides on
 *        every tensor, one storage dtype) refusing everything outside its contract. The
 *        checks are ConvWgradMatcherTestSupport.hpp's, shared with the gfx1250 engine.
 *        Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_matcher_test;

constexpr PackSymbols GFX950_CONV_WGRAD_AOT{"hipkernel:Gfx950ConvWgradAot",
                                            "hipkernel.gfx950_conv_wgrad_aot.graph_match",
                                            "",
                                            "hipkernel.gfx950_conv_wgrad_aot.kernel_match",
                                            "hipkernel.gfx950_conv_wgrad_aot.score",
                                            "hipkernel.gfx950_conv_wgrad_aot.dispatch",
                                            "gfx950_conv_wgrad.dy.uid",
                                            "gfx950_conv_wgrad.x.uid",
                                            "gfx950_conv_wgrad.dw.uid"};
constexpr std::string_view PROBLEM_TOKEN = "_gfx950_conv_wgrad.problem";
constexpr std::string_view NODE_NAME = "gfx950_conv_wgrad_test";

TEST(TestGfx950ConvWgradGraphMatcher, BindsTheBackwardWeightTensorsAndTheProblem)
{
    expectBindsTheBackwardWeightTensorsAndTheProblem(
        GFX950_CONV_WGRAD_AOT, PROBLEM_TOKEN, gfx950Properties(), NODE_NAME);
}

TEST(TestGfx950ConvWgradGraphMatcher, RefusesTensorsThatDisagreeWithTheProblem)
{
    expectRefusesTensorsThatDisagreeWithTheProblem(
        GFX950_CONV_WGRAD_AOT, gfx950Properties(), NODE_NAME);
}

TEST(TestGfx950ConvWgradKernelMatcher, ServesExactlyWhatTheAdapterServesOverTheCatalog)
{
    expectServesWhatTheAdapterServes<catalog::Gfx950Vectors>(
        GFX950_CONV_WGRAD_AOT,
        hip_kernel_provider::kernel_ingestor_engine::gfx950_wgrad_test_vectors::servedMatrix(),
        gfx950Properties(),
        NODE_NAME,
        3);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
