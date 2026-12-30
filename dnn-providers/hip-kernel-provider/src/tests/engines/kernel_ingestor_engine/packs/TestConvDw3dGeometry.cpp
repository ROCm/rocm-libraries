// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include "engines/kernel_ingestor_engine/packs/ConvDw3dGeometry.hpp"

namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace dw3 = hip_kernel_provider::kernel_ingestor_engine::conv_dw3d;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

/// An fp16 depthwise 3x3x3 "same"-padded NCDHW graph.
conv_aot::Match3d graph(
    conv_aot::Direction direction, int64_t n, int64_t c, std::array<int64_t, 3> in, int64_t stride)
{
    const auto out = [&](int64_t extent) { return (extent - 1) / stride + 1; };
    conv_aot::Match3d match{};
    match.direction = direction;
    match.dtype = DataType::HALF;
    match.layouts = {conv_aot::Layout::NCHW, conv_aot::Layout::NHWC, conv_aot::Layout::NCHW};
    match.problem = {n,      c, c, in[0], in[1], in[2], 3, 3, 3,          stride,     stride,
                     stride, 1, 1, 1,     1,     1,     1, c, out(in[0]), out(in[1]), out(in[2])};
    return match;
}

TEST(TestConvDw3dGeometry, PlansTheLaunchOfEachDirection)
{
    using conv_aot::Direction;
    const auto fwd
        = dw3::parseInstance("conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t4x16x32-b1x2x4-pl1");
    ASSERT_TRUE(fwd);
    const auto launch = dw3::plan(*fwd, graph(Direction::FWD, 2, 64, {32, 28, 28}, 1));
    ASSERT_TRUE(launch);
    EXPECT_EQ(launch->grid, (std::array<int64_t, 3>{2048, 1, 1}));
    EXPECT_EQ(launch->block, 256);
    const int32_t image = 2 * 2 * 64 * 32 * 28 * 28;
    EXPECT_EQ(launch->args,
              (std::array<int32_t, 11>{image, 2 * 64 * 27, image, 2, 64, 32, 28, 28, 32, 28, 28}));

    const auto dgrad
        = dw3::parseInstance("conv3d_dw-dgrad-fp16-f3x3x3-s2x2x2-p1x1x1-t8x16x32-b2x2x8-pl1");
    ASSERT_TRUE(dgrad);
    // The tiles cover dX; A is the smaller dY.
    const auto gather = dw3::plan(*dgrad, graph(Direction::DGRAD, 2, 128, {16, 28, 28}, 2));
    ASSERT_TRUE(gather);
    EXPECT_EQ(gather->grid[0], 2 * 2 * 1 * 256);
    EXPECT_EQ(gather->args[0] * 8, gather->args[2]);

    const auto wgrad
        = dw3::parseInstance("conv3d_dw-wgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t16x16x32-b2x2x4-pl2-sz");
    ASSERT_TRUE(wgrad);
    const auto split = dw3::plan(*wgrad, graph(Direction::WGRAD, 2, 64, {32, 28, 28}, 1));
    ASSERT_TRUE(split);
    EXPECT_EQ(split->grid, (std::array<int64_t, 3>{64, 3, 1}));
    EXPECT_EQ(split->block, 1024);
    EXPECT_EQ(split->args[2], 2 * 64 * 27);

    // The prefetching wgrad kernel launches like the plain one.
    const auto ahead = dw3::parseInstance(
        "conv3d_dw-wgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t16x16x32-b2x1x4-pl1-sz-pf");
    ASSERT_TRUE(ahead);
    EXPECT_TRUE(ahead->prefetch);
    const auto prefetched = dw3::plan(*ahead, graph(Direction::WGRAD, 2, 64, {32, 28, 28}, 1));
    ASSERT_TRUE(prefetched);
    EXPECT_EQ(prefetched->grid, (std::array<int64_t, 3>{64, 3, 1}));
    EXPECT_EQ(prefetched->block, 1024);
}

TEST(TestConvDw3dGeometry, RefusesWhatTheKernelsDoNotCover)
{
    using conv_aot::Direction;
    const auto instance
        = dw3::parseInstance("conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b2x2x4-pl2");
    ASSERT_TRUE(instance);
    const auto good = graph(Direction::FWD, 1, 256, {8, 7, 7}, 1);
    EXPECT_TRUE(dw3::plan(*instance, good));
    EXPECT_FALSE(dw3::plan(*instance, graph(Direction::DGRAD, 1, 256, {8, 7, 7}, 1)));
    EXPECT_FALSE(dw3::plan(*instance, graph(Direction::FWD, 1, 256, {8, 7, 7}, 2)));
    auto other = good;
    other.problem.groups = 32;
    EXPECT_FALSE(dw3::covers(other));
    other = good;
    other.layouts[0] = conv_aot::Layout::NHWC;
    EXPECT_FALSE(dw3::covers(other));
    other = good;
    other.dtype = DataType::BFLOAT16;
    EXPECT_FALSE(dw3::covers(other));
    // Past the masked-access offset.
    EXPECT_FALSE(dw3::plan(*instance, graph(Direction::FWD, 64, 512, {64, 64, 64}, 1)));
}

TEST(TestConvDw3dGeometry, ParsesOnlyItsOwnIds)
{
    for(const auto* id : {"",
                          "conv3d_dw-",
                          "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b2x2x4-pl2-sz",
                          "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x0-b2x2x4-pl2",
                          "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b2x2x4-pl2-x",
                          "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b2x2x4-pl2-pf",
                          "conv3d_dw-wgrad-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b2x2x4-pl2-pf-sz",
                          "fwd-direct_nchw_dw_fwd-fp16"})
    {
        EXPECT_FALSE(dw3::parseInstance(id)) << id;
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
