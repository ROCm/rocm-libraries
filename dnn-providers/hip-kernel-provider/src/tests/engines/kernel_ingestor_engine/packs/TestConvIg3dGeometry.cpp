// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>

#include "engines/kernel_ingestor_engine/packs/ConvIg3dGeometry.hpp"

namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace ig = hip_kernel_provider::kernel_ingestor_engine::conv_ig3d;
using conv_aot::Direction;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

/// An fp16 NCDHW graph of {N, C, K, Di, Hi, Wi, Z, depth stride, in-plane stride, depth pad}.
conv_aot::Match3d graph(Direction direction, const std::array<int64_t, 10>& v)
{
    const auto [n, c, k, d, h, w, z, sD, sH, pD] = v;
    conv_aot::Match3d match{};
    match.direction = direction;
    match.dtype = DataType::HALF;
    match.layouts = {conv_aot::Layout::NCHW,
                     z == 1 ? conv_aot::Layout::NHWC : conv_aot::Layout::NCHW,
                     conv_aot::Layout::NCHW};
    match.problem = {n,
                     c,
                     k,
                     d,
                     h,
                     w,
                     z,
                     1,
                     1,
                     sD,
                     sH,
                     sH,
                     pD,
                     0,
                     0,
                     1,
                     1,
                     1,
                     1,
                     (d + 2 * pD - z) / sD + 1,
                     (h - 1) / sH + 1,
                     (w - 1) / sH + 1};
    return match;
}

struct Launch
{
    std::string id;
    conv_aot::Match3d match;
    std::array<int64_t, 3> grid;
    int64_t block;
    std::array<int32_t, 24> args;
};

// The numbers of test_conv_ig_ncdhw.py.
TEST(TestConvIg3dGeometry, PlansTheLaunchOfTheBuilder)
{
    const Launch launches[] = {
        {"conv3d_ig-fwd-fp16-z3-s1-t64x64x192-w2x2-a16-mv8-akv6-pg1",
         graph(Direction::FWD, {2, 144, 64, 16, 55, 55, 3, 2, 1, 1}),
         {1, 758, 1},
         256,
         {27878400, 55296, 6195200, 144, 64,         16, 8, 1, 3025, 16, 55, 55,
          2,        1,     6064,    379, 1507204883, 9,  1, 0, 1,    3,  1,  758}},
        {"conv3d_ig-fwd-fp16-z1-s2-t32x64x128-w2x4-a16-mv4-akv2-pg1",
         graph(Direction::FWD, {1, 256, 512, 8, 14, 13, 1, 2, 2, 0}),
         {8, 7, 1},
         512,
         {745472, 262144, 200704, 256, 512, 8, 4,         7, 7, 8, 14, 13,
          2,      0,      56,     2,   1,   1, 613566757, 3, 1, 2, 8,  7}},
        {"conv3d_ig-dgrad-fp16-z3-s1-t128x64x96-w2x1-a32-mv8-akv12-pg1",
         graph(Direction::DGRAD, {1, 45, 64, 16, 56, 56, 3, 1, 1, 1}),
         {1, 392, 1},
         128,
         {6422528, 17280, 4515840, 64,  45,         16, 16, 1, 3136, 16, 56, 56,
          1,       1,     6272,    392, 1314785907, 9,  1,  0, 1,    4,  1,  392}},
        {"conv3d_ig-dgrad-fp16-z1-s2-t64x64x64-w2x4-a16-mv4-akv2-pg1",
         graph(Direction::DGRAD, {2, 64, 128, 15, 55, 55, 1, 2, 2, 0}),
         {1, 196, 1},
         512,
         {3211264, 16384, 11616000, 128, 64,        8, 8,         28, 28, 15, 55, 55,
          2,       0,     3136,     7,   613566757, 3, 613566757, 5,  1,  3,  1,  196}},
    };
    for(const auto& expected : launches)
    {
        SCOPED_TRACE(expected.id);
        const auto instance = ig::parseInstance(expected.id);
        ASSERT_TRUE(instance);
        const auto plan = ig::plan(*instance, expected.match);
        ASSERT_TRUE(plan);
        EXPECT_EQ(plan->grid, expected.grid);
        EXPECT_EQ(plan->block, expected.block);
        EXPECT_EQ(plan->args, expected.args);
        EXPECT_GT(ig::score(*plan), 2.0);
    }
}

TEST(TestConvIg3dGeometry, RefusesWhatTheKernelsDoNotCover)
{
    const auto spatial = graph(Direction::FWD, {1, 64, 64, 8, 28, 28, 3, 1, 1, 1});
    const auto strided = graph(Direction::FWD, {1, 64, 64, 8, 28, 28, 1, 2, 2, 0});
    EXPECT_TRUE(ig::covers(spatial));
    EXPECT_TRUE(ig::covers(strided));
    auto other = spatial;
    other.layouts[1] = conv_aot::Layout::NHWC;
    EXPECT_FALSE(ig::covers(other));
    other = spatial;
    other.layouts[2] = conv_aot::Layout::NHWC;
    EXPECT_FALSE(ig::covers(other));
    other = spatial;
    other.dtype = DataType::BFLOAT16;
    EXPECT_FALSE(ig::covers(other));
    other = spatial;
    other.problem.groups = 2;
    EXPECT_FALSE(ig::covers(other));
    other = spatial;
    other.problem.y = 3;
    EXPECT_FALSE(ig::covers(other));
    other = spatial;
    other.problem.dilationD = 2;
    EXPECT_FALSE(ig::covers(other));
    other = spatial;
    other.direction = Direction::WGRAD;
    EXPECT_FALSE(ig::covers(other));
    EXPECT_FALSE(ig::covers(graph(Direction::FWD, {1, 64, 64, 8, 28, 28, 1, 1, 1, 0})));

    const auto three
        = ig::parseInstance("conv3d_ig-fwd-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg1");
    const auto one = ig::parseInstance("conv3d_ig-fwd-fp16-z1-s2-t64x128x64-w2x2-a32-mv4-akv4-pg1");
    ASSERT_TRUE(three && one);
    EXPECT_TRUE(ig::plan(*three, spatial));
    EXPECT_FALSE(ig::plan(*three, strided));
    EXPECT_TRUE(ig::plan(*one, strided));
    EXPECT_FALSE(ig::plan(*one, spatial));
    EXPECT_FALSE(ig::plan(*three, graph(Direction::DGRAD, {1, 64, 64, 8, 28, 28, 3, 1, 1, 1})));
    // A line shorter than a run; a strided read past X's end; a tensor past the i32 range.
    EXPECT_FALSE(ig::plan(*three, graph(Direction::FWD, {1, 64, 64, 8, 1, 7, 3, 1, 1, 1})));
    EXPECT_FALSE(ig::plan(*one, graph(Direction::FWD, {1, 64, 64, 7, 27, 27, 1, 2, 2, 0})));
    EXPECT_FALSE(ig::plan(*three, graph(Direction::FWD, {64, 512, 64, 64, 64, 64, 3, 1, 1, 1})));
}

TEST(TestConvIg3dGeometry, ParsesOnlyItsOwnIds)
{
    for(const auto* id : {"",
                          "conv3d_ig-",
                          "conv3d_ig-wgrad-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg1",
                          "conv3d_ig-fwd-bf16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg1",
                          "conv3d_ig-fwd-fp16-z3-s2-t64x32x192-w2x2-a16-mv8-akv6-pg1",
                          "conv3d_ig-fwd-fp16-z3-s1-t64x0x192-w2x2-a16-mv8-akv6-pg1",
                          "conv3d_ig-fwd-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg1-x",
                          "conv3d_dw-fwd-fp16-f3x3x3-s1x1x1-p1x1x1-t8x8x8-b2x2x4-pl2"})
    {
        EXPECT_FALSE(ig::parseInstance(id)) << id;
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
