// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Conv3dIgGeometry.hpp"

/**
 * @file TestConv3dIgGeometry.cpp
 * @brief The launch plan of the 3-D implicit-GEMM pack (Conv3dIgGeometry.hpp), host-only: the
 *        label parser, the grid, the kernargs and the refusals.
 */
namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace ig = hip_kernel_provider::kernel_ingestor_engine::conv3d_ig;

std::string label(const std::string& body)
{
    return std::string(ig::LABEL_PREFIX) + body + std::string(ig::LABEL_SUFFIX);
}

/// The 3x3x3 unpadded stride-1 problem of @p n volumes of @p dout output planes.
conv_aot::Problem3d problem(int64_t n, int64_t dout, int64_t h, int64_t w, int64_t c, int64_t k)
{
    return {n, c, k, dout + 2, h, w, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, dout, h - 2, w - 2};
}

int64_t argument(const ig::Plan& plan, std::string_view name)
{
    const auto it = std::find_if(plan.arguments.begin(),
                                 plan.arguments.end(),
                                 [&](const ig::Argument& a) { return a.name == name; });
    EXPECT_NE(it, plan.arguments.end()) << name;
    return it == plan.arguments.end() ? -1 : it->value;
}

TEST(TestConv3dIgGeometry, ParsesTheLabel)
{
    const auto instance = ig::parseInstance(label("c16k0-t128x64x32-w4x2"));
    ASSERT_TRUE(instance.has_value());
    EXPECT_EQ(instance->c, 16);
    EXPECT_EQ(instance->tileM, 128);
    EXPECT_EQ(instance->tileN, 64);
    EXPECT_EQ(instance->tileK, 32);
    EXPECT_EQ(instance->warpM, 4);
    EXPECT_EQ(instance->warpN, 2);
    for(const auto* body : {"", "c16k0", "c16k0-t64x64x64-w2x2-x", "c0k0-t64x64x64-w2x2", "t64"})
    {
        EXPECT_FALSE(ig::parseInstance(label(body)).has_value()) << body;
    }
    EXPECT_FALSE(ig::parseInstance("fwd-implicit_gemm-bf16-2d").has_value());
}

TEST(TestConv3dIgGeometry, OneLaunchOverTheOutputTiles)
{
    const auto plan = ig::makePlan(*ig::parseInstance(label("c16k0-t64x64x64-w2x2")),
                                   problem(2, 1, 62, 106, 16, 384));
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->launch.grid, (std::array<int64_t, 3>{6, 195, 1}));
    EXPECT_EQ(plan->launch.block, 256);
    EXPECT_EQ(plan->graphBytes,
              (std::array<int64_t, 3>{
                  2 * 3 * 62 * 106 * 16 * 2, 384 * 27 * 16 * 2, 2 * 60 * 104 * 384 * 2}));
    EXPECT_EQ(argument(*plan, "p_K_gemm"), 432);
    EXPECT_EQ(argument(*plan, "p_M"), 2 * 60 * 104);
    EXPECT_EQ(argument(*plan, "p_A_stride_di"), 62 * 106 * 16);
    EXPECT_EQ(argument(*plan, "p_B_stride_k"), 432);
    EXPECT_EQ(argument(*plan, "p_D_stride_ho"), 104 * 384);
    EXPECT_EQ(argument(*plan, "p_num_pid_m"), 195);
    EXPECT_EQ(argument(*plan, "p_num_pid_n"), 6);
    EXPECT_GT(plan->cost, 0.0);
}

TEST(TestConv3dIgGeometry, RefusesProblemsTheKernelCannotRun)
{
    const auto instance = *ig::parseInstance(label("c16k0-t64x64x64-w2x2"));
    EXPECT_TRUE(ig::makePlan(instance, problem(1, 2, 42, 42, 16, 96)).has_value());
    // The kernel bakes its input channels and stores runs of eight output channels.
    EXPECT_FALSE(ig::makePlan(instance, problem(1, 1, 42, 42, 32, 384)).has_value());
    EXPECT_FALSE(ig::makePlan(instance, problem(1, 1, 42, 42, 16, 100)).has_value());
    // An operand past the i32 byte range.
    EXPECT_FALSE(ig::makePlan(instance, problem(64, 1, 1026, 1026, 16, 384)).has_value());
}

} // namespace
