// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>

#include "engines/kernel_ingestor_engine/packs/ConvIg3dSpatialGeometry.hpp"

namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace ig = hip_kernel_provider::kernel_ingestor_engine::conv_ig3d::spatial;
using conv_aot::Direction;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

/// An fp16 NCDHW 1x3x3 graph of {N, C, K, D, Hi, Wi, in-plane stride}.
conv_aot::Match3d graph(Direction direction, const std::array<int64_t, 7>& v)
{
    const auto [n, c, k, d, h, w, s] = v;
    conv_aot::Match3d match{};
    match.direction = direction;
    match.dtype = DataType::HALF;
    match.layouts = {conv_aot::Layout::NCHW, conv_aot::Layout::NCHW, conv_aot::Layout::NCHW};
    match.problem = {n,
                     c,
                     k,
                     d,
                     h,
                     w,
                     1,
                     3,
                     3,
                     1,
                     s,
                     s,
                     0,
                     1,
                     1,
                     1,
                     1,
                     1,
                     1,
                     d,
                     (h - 1) / s + 1,
                     (w - 1) / s + 1};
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

// The numbers of test_conv_ig2_ncdhw.py.
TEST(TestConvIg3dSpatialGeometry, PlansTheLaunchOfTheBuilder)
{
    const Launch launches[] = {
        {"conv3d_ig2-fwd-fp16-s1-t9x14x32x64-w4x1-a32-q2-p1-pg1",
         graph(Direction::FWD, {2, 64, 45, 4, 14, 28, 1}),
         {2, 26, 1},
         256,
         {401408, 51840, 282240, 64, 45, 14, 28,        14, 28,        28, 112, 8,
          2,      14,    15,     4,  1,  1,  613566757, 4,  286331154, 4,  1,   2}},
        {"conv3d_ig2-fwd-fp16-s2-t8x7x32x64-w4x1-a16-q2-p1-pg1",
         graph(Direction::FWD, {1, 256, 921, 8, 13, 14, 2}),
         {29, 7, 1},
         256,
         {745472, 4243968, 722064, 256, 921, 13, 14,        7, 7,         7, 56, 8,
          1,      7,       14,     8,   1,   0,  613566757, 3, 613566757, 4, 1,  3}},
        {"conv3d_ig2-dgrad-fp16-s1-t16x7x16x64-w4x1-a16-q1-p2-pg1",
         graph(Direction::DGRAD, {2, 256, 461, 3, 9, 7, 1}),
         {16, 4, 1},
         256,
         {348516, 2124288, 193536, 461, 256, 9, 7,          9, 7,           7, 54,         6,
          1,      9,       10,     3,   1,   0, -954437176, 4, -1717986918, 4, 1431655766, 2}},
        {"conv3d_ig2-dgrad-fp16-s2-t8x14x16x64-w4x1-a16-q2-p1-pg1",
         graph(Direction::DGRAD, {2, 128, 460, 8, 27, 28, 2}),
         {8, 28, 1},
         256,
         {2885120, 1059840, 3096576, 460, 128, 14, 14,        27, 28,        14, 224, 16,
          1,       14,      15,      8,   1,   0,  613566757, 4,  286331154, 4,  1,   3}},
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
        EXPECT_GT(hip_kernel_provider::kernel_ingestor_engine::conv_ig3d::score(*plan), 2.0);
    }
}

TEST(TestConvIg3dSpatialGeometry, RefusesWhatTheKernelsDoNotCover)
{
    const auto good = graph(Direction::FWD, {1, 64, 64, 8, 28, 28, 1});
    EXPECT_TRUE(ig::covers(good));
    EXPECT_TRUE(ig::covers(graph(Direction::DGRAD, {1, 64, 64, 8, 28, 28, 2})));
    for(size_t i = 0; i < good.layouts.size(); ++i)
    {
        auto other = good;
        other.layouts[i] = conv_aot::Layout::NHWC;
        EXPECT_FALSE(ig::covers(other)) << i;
    }
    auto other = good;
    other.dtype = DataType::BFLOAT16;
    EXPECT_FALSE(ig::covers(other));
    other = good;
    other.direction = Direction::WGRAD;
    EXPECT_FALSE(ig::covers(other));
    using Problem = decltype(good.problem);
    for(const auto field : {&Problem::groups,
                            &Problem::dilationH,
                            &Problem::strideW,
                            &Problem::strideD,
                            &Problem::padD,
                            &Problem::padW,
                            &Problem::z})
    {
        other = good;
        ++(other.problem.*field);
        EXPECT_FALSE(ig::covers(other));
    }
    EXPECT_FALSE(ig::covers(graph(Direction::FWD, {1, 60, 64, 8, 28, 28, 1})));

    const auto narrow = ig::parseInstance("conv3d_ig2-fwd-fp16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1");
    const auto wide = ig::parseInstance("conv3d_ig2-fwd-fp16-s1-t8x28x32x32-w4x1-a16-q4-p1-pg1");
    const auto cells = ig::parseInstance("conv3d_ig2-dgrad-fp16-s2-t8x7x16x128-w4x1-a16-q1-p1-pg1");
    ASSERT_TRUE(narrow && wide && cells);
    // One read of eight pixels covers a tile of seven only next to an edge of the image.
    EXPECT_TRUE(ig::plan(*narrow, graph(Direction::FWD, {1, 64, 64, 8, 14, 14, 1})));
    EXPECT_FALSE(ig::plan(*narrow, graph(Direction::FWD, {1, 64, 64, 8, 14, 21, 1})));
    // A row shorter than the tile's; more plane borders than the input tile has room for.
    EXPECT_FALSE(ig::plan(*wide, graph(Direction::FWD, {1, 64, 64, 8, 28, 27, 1})));
    EXPECT_FALSE(ig::plan(*wide, graph(Direction::FWD, {1, 64, 64, 8, 6, 28, 1})));
    // Another stride or direction; an odd row of cells; a tensor past the i32 range.
    EXPECT_FALSE(ig::plan(*wide, graph(Direction::FWD, {1, 64, 64, 8, 56, 56, 2})));
    EXPECT_FALSE(ig::plan(*wide, graph(Direction::DGRAD, {1, 64, 64, 8, 28, 28, 1})));
    EXPECT_TRUE(ig::plan(*cells, graph(Direction::DGRAD, {2, 256, 64, 8, 14, 14, 2})));
    EXPECT_FALSE(ig::plan(*cells, graph(Direction::DGRAD, {2, 256, 64, 8, 14, 13, 2})));
    // Strided backward-data launches that leave half of the compute units idle, unless no
    // other kernel of the engine could serve the graph.
    auto idle = graph(Direction::DGRAD, {1, 128, 64, 8, 14, 14, 2});
    EXPECT_FALSE(ig::plan(*cells, idle));
    idle.packsOnly = true;
    EXPECT_TRUE(ig::plan(*cells, idle));
    EXPECT_FALSE(ig::plan(*wide, graph(Direction::FWD, {64, 512, 64, 64, 64, 64, 1})));
}

TEST(TestConvIg3dSpatialGeometry, ParsesOnlyItsOwnIds)
{
    for(const auto* id : {"",
                          "conv3d_ig2-",
                          "conv3d_ig2-wgrad-fp16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1",
                          "conv3d_ig2-fwd-bf16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1",
                          "conv3d_ig2-fwd-fp16-s3-t8x7x16x64-w2x1-a16-q1-p1-pg1",
                          "conv3d_ig2-fwd-fp16-s1-t8x0x16x64-w2x1-a16-q1-p1-pg1",
                          "conv3d_ig2-fwd-fp16-s1-t8x7x16x64-w2x1-a16-q1-p1-pg1-x",
                          "conv3d_ig-fwd-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg1"})
    {
        EXPECT_FALSE(ig::parseInstance(id)) << id;
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
