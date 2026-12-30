// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>

#include "engines/kernel_ingestor_engine/packs/ConvIgw3dGeometry.hpp"

namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace igw = hip_kernel_provider::kernel_ingestor_engine::conv_igw3d;
using conv_aot::Direction;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

/// An fp16 NCDHW graph with "same" padding of {N, C, K, Di, Hi, Wi, Z, Y, X, depth stride,
/// in-plane stride}.
conv_aot::Match3d graph(const std::array<int64_t, 11>& v)
{
    const auto [n, c, k, d, h, w, z, y, x, sD, sH] = v;
    conv_aot::Match3d match{};
    match.direction = Direction::WGRAD;
    match.dtype = DataType::HALF;
    match.layouts = {conv_aot::Layout::NCHW,
                     z * y * x == 1 ? conv_aot::Layout::NHWC : conv_aot::Layout::NCHW,
                     conv_aot::Layout::NCHW};
    match.problem = {n,
                     c,
                     k,
                     d,
                     h,
                     w,
                     z,
                     y,
                     x,
                     sD,
                     sH,
                     sH,
                     z / 2,
                     y / 2,
                     x / 2,
                     1,
                     1,
                     1,
                     1,
                     (d - 1) / sD + 1,
                     (h - 1) / sH + 1,
                     (w - 1) / sH + 1};
    return match;
}

/// The same graph on the gfx942 engine.
conv_aot::Match3d mi300x(const std::array<int64_t, 11>& v)
{
    auto match = graph(v);
    match.computeUnits = conv_aot::planComputeUnits("gfx942");
    return match;
}

struct Launch
{
    std::string id;
    conv_aot::Match3d match;
    std::array<int64_t, 3> grid;
    int64_t block;
    std::array<int32_t, 37> args;
    std::array<int64_t, 3> foldGrid;
    std::array<int32_t, 2> foldArgs; ///< {} for one launch
};

// The numbers of test_conv_igw_ncdhw.py.
TEST(TestConvIgw3dGeometry, PlansTheLaunchesOfTheBuilders)
{
    const Launch launches[] = {
        {"conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split",
         graph({2, 230, 128, 8, 27, 29, 3, 1, 1, 1, 1}),
         {2, 6, 24},
         512,
         {5762880, 3207168,    8478720, 230, 128, 1440720,    0,   6264, 783, 801792,
          0,       6264,       783,     2,   8,   8,          783, 783,  52,  1,
          2,       13,         24,      2,   6,   1,          0,   1,    1,   991146300,
          4,       1431655766, 5,       1,   1,   1431655766, 4},
         {44, 1, 1},
         {88320, 24}},
        {"conv3d_igw-fp16-f3x1-s2x1-t32x32-k2x64-w2x2-a16-pg1-single",
         graph({1, 45, 65, 7, 14, 13, 3, 1, 1, 2, 1}),
         {3, 2, 1},
         256,
         {114660, 94640, 17550, 45,         65,  57330, 0, 1274,       182, 47320,      0, 728, 182,
          1,      7,     4,     182,        182, 6,     1, 2,          3,   1,          3, 2,   1,
          0,      1,     1,     1431655766, 2,   1,     0, 1431655766, 2,   1431655766, 3},
         {1, 1, 1},
         {}},
        {"conv3d_igw-fp16-f3x3-s2x2-t14x128-k4x16-w2x4-a32-pg1-split",
         graph({3, 128, 230, 9, 55, 56, 1, 3, 3, 2, 2}),
         {2, 10, 16},
         512,
         {21288960, 5409600, 16957440, 128, 230, 3548160,     6160, 27720,     56,  901600,
          784,      3920,    28,       3,   55,  28,          56,   28,        210, 5,
          7,        2,       16,       2,   10,  -1717986918, 3,    613566757, 3,   1,
          1,        1,       4,        1,   1,   -1717986918, 5},
         {130, 1, 1},
         {264960, 16}},
        {"conv3d_igw-fp16-f1x1-s2x2-t64x64-k8x8-w2x2-a16-pg2-single",
         graph({1, 256, 512, 5, 13, 14, 1, 1, 1, 2, 2}),
         {8, 4, 1},
         256,
         {465920, 150528, 262144, 256, 512, 232960, 364, 910, 14, 75264, 49, 147, 7,
          1,      13,     7,      14,  7,   3,      3,   1,   1,  1,     8,  4,   1431655766,
          2,      1,      0,      1,   0,   1,      0,   1,   3,  1,     5},
         {1, 1, 1},
         {}},
        {"conv3d_igw-fp16-f3x3-s1x1-t16x64-k8x8-w2x2-a16-pg1-single",
         graph({1, 65, 130, 1, 14, 14, 1, 3, 3, 1, 1}),
         {3, 5, 1},
         256,
         {25480, 50960, 152100, 65, 130, 12740, 196, 196,        14, 25480,     196, 196, 14,
          1,     14,    14,     14, 14,  4,     1,   2,          2,  1,         3,   5,   1,
          0,     1,     1,      1,  1,   1,     0,   1431655766, 2,  286331154, 4},
         {1, 1, 1},
         {}},
        {"conv3d_igw-fp16-f3x7x7-s2x2-t9x64-k8x8-w2x2-a16-pg2-split-u16b256y4",
         graph({2, 3, 65, 5, 55, 56, 3, 7, 7, 1, 2}),
         {2, 1, 128},
         256,
         {184800, 1019200, 14676480, 9,  65, 46200, 3080, 15400, 56, 254800, 784, 3920, 28,
          2,      55,      28,       56, 28, 160,   5,    4,     4,  128,    2,   1,    -1717986918,
          3,      1,       2,        1,  2,  1,     7,    1,     1,  1,      1},
         {56, 1, 1},
         {28665, 128}},
        {"conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split-u16b256y4",
         graph({1, 45, 64, 16, 56, 56, 3, 1, 1, 1, 1}),
         {1, 2, 128},
         512,
         {4515840, 6422528, 4423680, 45, 64, 2257920, 0,    50176, 3136, 3211264,
          0,       50176,   3136,    1,  16, 16,      3136, 3136,  196,  1,
          4,       49,      128,     1,  2,  1,       0,    1,     2,    1314785907,
          6,       1,       7,       1,  0,  1,       1},
         {17, 1, 1},
         {8640, 128}},
        {"conv3d_igw-fp16-f3x1-s1x1-t21x32-k4x112-w2x2-a16-pg1-single",
         mi300x({2, 460, 256, 8, 14, 14, 3, 1, 1, 1, 1}),
         {8, 22, 1},
         256,
         {2885120, 1605632, 706560, 460, 256, 721280, 0, 1568, 196, 401408,     0, 1568, 196,
          2,       8,       8,      196, 196, 8,      1, 2,    2,   1,          8, 22,   1,
          0,       1,       1,      1,   1,   1,      0, 1,    3,   1952257862, 8},
         {1, 1, 1},
         {}},
        {"conv3d_igw-fp16-f3x1-s1x1-t32x64-k4x32-w2x2-a16-pg2-split-u8b256y8",
         mi300x({2, 230, 128, 16, 28, 28, 3, 1, 1, 1, 1}),
         {2, 8, 16},
         256,
         {11540480, 6422528, 5652480, 230, 128, 2885120, 0,   12544, 784, 1605632,
          0,        12544,   784,     2,   16,  16,      784, 784,   200, 1,
          4,        25,      16,      2,   8,   1,       0,   1,     2,   1202590843,
          5,        1,       4,       1,   1,   1,       4},
         {345, 1, 1},
         {88320, 16}},
        {"conv3d_igw-fp16-f3x3-s1x1-t7x64-k4x32-w2x2-a32-pg1-split",
         mi300x({2, 128, 230, 16, 28, 28, 1, 3, 3, 1, 1}),
         {4, 19, 8},
         256,
         {6422528, 11540480, 8478720, 128, 230, 1605632,     784, 12544,     28,  2885120,
          784,     12544,    28,      2,   28,  28,          28,  28,        224, 16,
          7,       1,        8,       4,   19,  1,           4,   613566757, 3,   1,
          0,       1,        3,       1,   2,   -1356305461, 7},
         {130, 1, 1},
         {264960, 8}},
        {"conv3d_igw-fp16-f3x3-s2x2-t7x128-k8x8-w2x2-a16-pg2-split",
         mi300x({3, 128, 460, 9, 27, 28, 1, 3, 3, 2, 2}),
         {4, 19, 8},
         256,
         {5225472, 2704800, 16957440, 128, 460, 870912,      1512, 6804, 28, 450800,
          196,     980,     14,       3,   27,  14,          28,   14,   60, 5,
          2,       2,       8,        4,   19,  -1717986918, 3,    1,    1,  1,
          1,       1,       3,        1,   2,   -1356305461, 7},
         {259, 1, 1},
         {529920, 8}},
        {"conv3d_igw-fp16-f7x7-s2x2-t3x32-k8x16-w2x2-a16-pg2-split-u8b256y8",
         mi300x({1, 3, 45, 16, 111, 112, 1, 7, 7, 1, 2}),
         {2, 1, 152},
         256,
         {1193472, 4515840,     4021920, 3, 45,  596736, 12432, 198912,    112, 2257920,
          3136,    50176,       56,      1, 111, 56,     112,   56,        448, 16,
          7,       4,           152,     2, 1,   1,      4,     613566757, 3,   1,
          2,       -1356305461, 8,       1, 1,   1,      1},
         {26, 1, 1},
         {6615, 152}},
        {"conv3d_igw-fp16-f3x7x7-s2x2-t3x64-k8x8-w2x2-a16-pg2-split-u16b256y4",
         mi300x({2, 3, 65, 5, 55, 56, 3, 7, 7, 1, 2}),
         {2, 3, 48},
         256,
         {184800, 1019200,    5503680, 9, 65, 46200,       3080, 15400, 56,  254800,
          784,    3920,       28,      2, 55, 28,          56,   28,    160, 5,
          4,      4,          48,      2, 3,  -1717986918, 3,    1,     2,   1,
          2,      1431655766, 6,       1, 1,  1431655766,  3},
         {56, 1, 1},
         {28665, 48}},
    };
    for(const auto& expected : launches)
    {
        SCOPED_TRACE(expected.id);
        const auto instance = igw::parseInstance(expected.id);
        ASSERT_TRUE(instance);
        const auto plan = igw::plan(*instance, expected.match);
        ASSERT_TRUE(plan);
        EXPECT_EQ(plan->conv.grid, expected.grid);
        EXPECT_EQ(plan->conv.block, expected.block);
        EXPECT_EQ(plan->args, expected.args);
        EXPECT_GT(igw::score(*plan), 2.0);
        ASSERT_EQ(instance->split, expected.foldArgs[1] != 0);
        if(instance->split)
        {
            EXPECT_EQ(plan->fold.grid, expected.foldGrid);
            EXPECT_EQ(plan->foldArgs, expected.foldArgs);
            EXPECT_EQ(plan->workspaceBytes,
                      int64_t{4} * expected.foldArgs[0] * expected.foldArgs[1]);
        }
        else
        {
            EXPECT_EQ(plan->workspaceBytes, 0);
        }
    }
}

TEST(TestConvIgw3dGeometry, RefusesWhatTheKernelsDoNotCover)
{
    const auto temporal = graph({2, 64, 64, 8, 28, 28, 3, 1, 1, 1, 1});
    const auto spatial = graph({2, 64, 64, 8, 28, 28, 1, 3, 3, 1, 2});
    const auto shortcut = graph({2, 64, 64, 8, 28, 28, 1, 1, 1, 2, 2});
    EXPECT_TRUE(igw::covers(temporal));
    EXPECT_TRUE(igw::covers(spatial));
    EXPECT_TRUE(igw::covers(shortcut));
    auto other = temporal;
    other.layouts[1] = conv_aot::Layout::NHWC;
    EXPECT_FALSE(igw::covers(other));
    other = temporal;
    other.layouts[2] = conv_aot::Layout::NHWC;
    EXPECT_FALSE(igw::covers(other));
    other = temporal;
    other.dtype = DataType::BFLOAT16;
    EXPECT_FALSE(igw::covers(other));
    other = temporal;
    other.problem.groups = 2;
    EXPECT_FALSE(igw::covers(other));
    other = temporal;
    other.problem.dilationD = 2;
    EXPECT_FALSE(igw::covers(other));
    other = temporal;
    other.problem.padD = 0;
    EXPECT_FALSE(igw::covers(other));
    other = temporal;
    other.direction = Direction::FWD;
    EXPECT_FALSE(igw::covers(other));
    EXPECT_FALSE(igw::covers(graph({2, 64, 64, 8, 28, 28, 3, 1, 1, 1, 2})));
    EXPECT_FALSE(igw::covers(graph({2, 64, 64, 8, 28, 28, 3, 3, 3, 1, 1})));
    EXPECT_FALSE(igw::covers(graph({2, 64, 64, 8, 28, 28, 1, 1, 1, 1, 1})));

    const auto depth
        = igw::parseInstance("conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-single");
    const auto image
        = igw::parseInstance("conv3d_igw-fp16-f3x3-s2x2-t14x128-k4x16-w2x4-a32-pg1-split");
    ASSERT_TRUE(depth && image);
    EXPECT_TRUE(igw::plan(*depth, temporal));
    EXPECT_FALSE(igw::plan(*depth, spatial));
    EXPECT_FALSE(igw::plan(*depth, graph({2, 64, 64, 8, 28, 28, 3, 1, 1, 2, 1})));
    EXPECT_TRUE(igw::plan(*image, spatial));
    EXPECT_FALSE(igw::plan(*image, temporal));
    EXPECT_FALSE(igw::plan(*image, graph({2, 64, 64, 8, 28, 28, 1, 3, 3, 1, 1})));
    // Fewer K tiles than chiplets; a tensor past the i32 range.
    EXPECT_FALSE(igw::plan(*image, graph({1, 64, 64, 1, 28, 28, 1, 3, 3, 1, 2})));
    EXPECT_FALSE(igw::plan(*depth, graph({64, 512, 64, 64, 64, 64, 3, 1, 1, 1, 1})));
    // A shifted column that starts past the end of the row.
    const auto wide
        = igw::parseInstance("conv3d_igw-fp16-f7x7-s1x1-t3x64-k8x8-w2x2-a16-pg1-single");
    ASSERT_TRUE(wide);
    EXPECT_FALSE(igw::plan(*wide, graph({1, 3, 64, 1, 10, 10, 1, 7, 7, 1, 1})));
    EXPECT_TRUE(igw::plan(*wide, graph({1, 3, 64, 1, 12, 12, 1, 7, 7, 1, 1})));
}

// A filter of three planes, and the fold an id may name.
TEST(TestConvIgw3dGeometry, PlansFilterPlanesAndFolds)
{
    const std::string stem = "conv3d_igw-fp16-f3x7x7-s2x2-t9x64-k8x8-w2x2-a16-pg2-split";
    const auto planes = igw::parseInstance(stem);
    const auto shared = igw::parseInstance(stem + "-u16b256y4");
    const auto image
        = igw::parseInstance("conv3d_igw-fp16-f7x7-s2x2-t3x32-k8x8-w2x2-a16-pg2-split");
    ASSERT_TRUE(planes && shared && image);
    EXPECT_EQ(planes->filterPlanes, 3);
    EXPECT_EQ(planes->foldThreads, 256);
    EXPECT_EQ(planes->foldWays, 1);
    EXPECT_EQ(shared->foldUnroll, 16);
    EXPECT_EQ(shared->foldWays, 4);
    EXPECT_EQ(image->filterPlanes, 1);
    const auto graph3 = graph({2, 3, 64, 16, 112, 112, 3, 7, 7, 1, 2});
    const auto graph1 = graph({2, 3, 64, 16, 112, 112, 1, 7, 7, 1, 2});
    EXPECT_TRUE(igw::covers(graph3));
    EXPECT_TRUE(igw::plan(*planes, graph3));
    EXPECT_TRUE(igw::plan(*planes, graph({2, 3, 64, 16, 112, 112, 3, 7, 7, 2, 2})));
    EXPECT_FALSE(igw::plan(*planes, graph1));
    EXPECT_FALSE(igw::plan(*image, graph3));
    EXPECT_TRUE(igw::plan(*image, graph1));
    for(const auto* suffix : {"-u16b256y3", "-u64b256y4", "-u16b256", "-u16b256y4-x"})
    {
        EXPECT_FALSE(igw::parseInstance(stem + suffix)) << suffix;
    }
}

// A wide single launch leaves a reduction with a tile per chiplet to the split instances.
TEST(TestConvIgw3dGeometry, KeepsWideSingleLaunchesToShortReductions)
{
    const auto wide
        = igw::parseInstance("conv3d_igw-fp16-f3x1-s1x1-t32x32-k4x112-w2x2-a16-pg1-single");
    const auto narrow
        = igw::parseInstance("conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-single");
    const auto split
        = igw::parseInstance("conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split");
    ASSERT_TRUE(wide && narrow && split);
    const auto four = graph({2, 576, 256, 4, 14, 14, 3, 1, 1, 1, 1});
    const auto eight = graph({2, 576, 256, 8, 14, 14, 3, 1, 1, 1, 1});
    EXPECT_TRUE(igw::plan(*wide, four));
    EXPECT_FALSE(igw::plan(*wide, eight));
    EXPECT_TRUE(igw::plan(*narrow, eight));
    EXPECT_TRUE(igw::plan(*wide, mi300x({2, 576, 256, 8, 14, 14, 3, 1, 1, 1, 1})));
    EXPECT_TRUE(igw::plan(*split, eight));
}

// test_gfx942_fills_one_round.
TEST(TestConvIgw3dGeometry, FillsOneRoundOfGfx942)
{
    const std::array<int64_t, 3> expected[] = {{1, 38, 32},
                                               {8, 4, 4},
                                               {12, 3, 3},
                                               {13, 2, 2},
                                               {15, 2, 2},
                                               {20, 2, 2},
                                               {24, 2, 1},
                                               {25, 2, 1},
                                               {26, 1, 1},
                                               {40, 1, 1}};
    for(const auto& [outputs, gfx942, gfx950] : expected)
    {
        EXPECT_EQ(igw::piecesPerChiplet(outputs, 304), gfx942) << outputs;
        EXPECT_EQ(igw::piecesPerChiplet(outputs, 256), gfx950) << outputs;
    }
}

// test_refuses_rows_that_reach_past_an_odd_tensor.
TEST(TestConvIgw3dGeometry, RefusesRowsThatReachPastAnOddTensor)
{
    const auto depth
        = igw::parseInstance("conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-single");
    const auto image
        = igw::parseInstance("conv3d_igw-fp16-f3x3-s1x1-t16x64-k8x8-w2x2-a16-pg1-single");
    const auto strided
        = igw::parseInstance("conv3d_igw-fp16-f1x1-s2x2-t64x64-k8x8-w2x2-a16-pg2-single");
    ASSERT_TRUE(depth && image && strided);
    EXPECT_FALSE(igw::plan(*depth, graph({1, 3, 64, 9, 1, 9, 3, 1, 1, 1, 1})));
    EXPECT_FALSE(igw::plan(*depth, graph({1, 3, 64, 9, 1, 31, 3, 1, 1, 1, 1})));
    EXPECT_TRUE(igw::plan(*depth, graph({1, 3, 64, 9, 1, 33, 3, 1, 1, 1, 1})));
    EXPECT_TRUE(igw::plan(*depth, graph({2, 3, 64, 9, 1, 9, 3, 1, 1, 1, 1})));
    EXPECT_TRUE(igw::plan(*depth, graph({1, 2, 64, 9, 1, 9, 3, 1, 1, 1, 1})));
    EXPECT_TRUE(igw::plan(*image, graph({1, 3, 64, 9, 3, 3, 1, 3, 3, 1, 1})));
    EXPECT_TRUE(igw::plan(*strided, graph({1, 3, 64, 9, 3, 3, 1, 1, 1, 2, 2})));
}

TEST(TestConvIgw3dGeometry, ParsesOnlyItsOwnIds)
{
    for(const auto* id : {"",
                          "conv3d_igw-",
                          "conv3d_igw-bf16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-single",
                          "conv3d_igw-fp16-f2x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-single",
                          "conv3d_igw-fp16-f3x1-s3x1-t42x64-k4x64-w4x2-a32-pg1-single",
                          "conv3d_igw-fp16-f3x1-s1x1-t42x0-k4x64-w4x2-a32-pg1-single",
                          "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a24-pg1-single",
                          "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1",
                          "conv3d_igw-fp16-f3x1-s1x1-t42x64-k4x64-w4x2-a32-pg1-split-x",
                          "conv3d_ig-fwd-fp16-z3-s1-t64x32x192-w2x2-a16-mv8-akv6-pg1"})
    {
        EXPECT_FALSE(igw::parseInstance(id)) << id;
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
