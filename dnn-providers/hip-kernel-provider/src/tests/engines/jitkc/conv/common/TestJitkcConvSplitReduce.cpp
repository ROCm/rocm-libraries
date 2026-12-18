// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvSplitReduce.hpp"

/**
 * @file TestJitkcConvSplitReduce.cpp
 * @brief Host-only checks of the shared split reduce rows rule (JitkcConvSplitReduce.hpp): the
 *        full-lane row width of a packed run, and which conv_split_reduce launches take full-lane
 *        rows (a packed output indexed like the partials, groups 1, no fused epilogue) and which
 *        keep their rows. No device is used.
 */
namespace
{

using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::ConvLaunch;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::SPLIT_REDUCE_ROW;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::splitReduceFullLaneRows;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::splitReduceRunWidth;

using Ints = std::vector<std::pair<std::string, int64_t>>;

int64_t intOf(const ConvLaunch& launch, const std::string& name)
{
    for(const auto& [key, value] : launch.ints)
    {
        if(key == name)
        {
            return value;
        }
    }
    ADD_FAILURE() << "no int " << name;
    return -1;
}

/// A groups-1 reduce of [1][n][d][h][w][k] partials into y of strides n, k, d, h, w.
ConvLaunch reduceOf(int64_t n,
                    int64_t k,
                    int64_t d,
                    int64_t h,
                    int64_t w,
                    std::array<int64_t, 5> strides,
                    int64_t groups = 1)
{
    ConvLaunch reduce;
    reduce.label = "reduce";
    reduce.auxiliary = "conv_split_reduce";
    reduce.knobs = {{"otype", std::string("bf16")},
                    {"groups", groups},
                    {"blend", false},
                    {"depth", int64_t{4}}};
    reduce.ints = Ints{{"e0", 1},
                       {"e1", n},
                       {"e2", d},
                       {"e3", h},
                       {"e4", w},
                       {"e5", k},
                       {"slab", n * k * d * h * w},
                       {"splits", 4},
                       {"y_s0", 0},
                       {"y_s1", strides[0]},
                       {"y_s2", strides[2]},
                       {"y_s3", strides[3]},
                       {"y_s4", strides[4]},
                       {"y_s5", strides[1]}};
    return reduce;
}

std::array<int64_t, 5> channelsLast(int64_t k, int64_t d, int64_t h, int64_t w)
{
    return {d * h * w * k, 1, h * w * k, w * k, k};
}

std::array<int64_t, 5> channelsFirst(int64_t k, int64_t d, int64_t h, int64_t w)
{
    return {k * d * h * w, d * h * w, h * w, w, 1};
}

TEST(TestJitkcConvSplitReduce, RunWidthIsTheWidestFourTimesAPowerOfTwoDividingTheRun)
{
    EXPECT_EQ(SPLIT_REDUCE_ROW, 1024);
    // 7 x 7 x 384 = 2^7 x 147: rows of 128.
    EXPECT_EQ(splitReduceRunWidth(int64_t{49} * 384), 128);
    // 2^12 and beyond: the 1024-element cap.
    EXPECT_EQ(splitReduceRunWidth(4096), 1024);
    EXPECT_EQ(splitReduceRunWidth(int64_t{3} << 20), 1024);
    EXPECT_EQ(splitReduceRunWidth(12), 4);
    EXPECT_EQ(splitReduceRunWidth(4), 4);
    // 4 does not divide the run: no full-lane rows.
    EXPECT_EQ(splitReduceRunWidth(int64_t{49} * 70), 0);
    EXPECT_EQ(splitReduceRunWidth(2), 0);
    EXPECT_EQ(splitReduceRunWidth(0), 0);
    // Rows past 32 bits.
    EXPECT_EQ(splitReduceRunWidth((int64_t{std::numeric_limits<int32_t>::max()} + 1) * 1024), 0);
    EXPECT_EQ(splitReduceRunWidth(int64_t{std::numeric_limits<int32_t>::max()} * 1024), 1024);
}

TEST(TestJitkcConvSplitReduce, PackedChannelsLastOutputWalksFullLaneRows)
{
    // n 2, 384 channels, 3 x 62 x 106: 2 x 384 x 19716 = 2^10 x 14787, rows of 1024.
    auto reduce = reduceOf(2, 384, 3, 62, 106, channelsLast(384, 3, 62, 106));
    ASSERT_TRUE(splitReduceFullLaneRows(reduce, false));
    const int64_t elements = int64_t{2} * 384 * 3 * 62 * 106;
    for(const char* name : {"e0", "e1", "e2", "e3"})
    {
        EXPECT_EQ(intOf(reduce, name), 1) << name;
    }
    EXPECT_EQ(intOf(reduce, "e4"), elements / 1024);
    EXPECT_EQ(intOf(reduce, "e5"), 1024);
    for(const char* name : {"y_s0", "y_s1", "y_s2", "y_s3"})
    {
        EXPECT_EQ(intOf(reduce, name), 0) << name;
    }
    EXPECT_EQ(intOf(reduce, "y_s4"), 1024);
    EXPECT_EQ(intOf(reduce, "y_s5"), 1);
    // The partials' layout and the split count are the reduce's own: untouched.
    EXPECT_EQ(intOf(reduce, "slab"), elements);
    EXPECT_EQ(intOf(reduce, "splits"), 4);
}

TEST(TestJitkcConvSplitReduce, ExtentOneAxesMayCarryAnyStride)
{
    // n 1 with a stride that is not the packed one; 7 x 7 x 384 = 2^7 x 147.
    auto strides = channelsLast(384, 1, 7, 7);
    strides[0] = 12345;
    strides[2] = 777;
    auto reduce = reduceOf(1, 384, 1, 7, 7, strides);
    ASSERT_TRUE(splitReduceFullLaneRows(reduce, false));
    EXPECT_EQ(intOf(reduce, "e4"), 147);
    EXPECT_EQ(intOf(reduce, "e5"), 128);
}

TEST(TestJitkcConvSplitReduce, OtherLaunchesKeepTheirRows)
{
    const auto unchanged = [](ConvLaunch reduce, bool fused) {
        const Ints before = reduce.ints;
        EXPECT_FALSE(splitReduceFullLaneRows(reduce, fused));
        EXPECT_EQ(reduce.ints, before);
    };
    // A fused epilogue reads the channel coordinate (i5).
    unchanged(reduceOf(1, 384, 1, 7, 7, channelsLast(384, 1, 7, 7)), true);
    // Channels-first y is not indexed like the partials.
    unchanged(reduceOf(1, 384, 1, 7, 7, channelsFirst(384, 1, 7, 7)), false);
    // A padded channels-last row (pixel stride past the channels).
    auto padded = channelsLast(384, 1, 7, 7);
    padded[4] = 392;
    padded[3] = int64_t{7} * 392;
    padded[0] = int64_t{49} * 392;
    unchanged(reduceOf(1, 384, 1, 7, 7, padded), false);
    // A reflected (negative) stride.
    auto reflected = channelsLast(384, 1, 7, 7);
    reflected[4] = -384;
    unchanged(reduceOf(1, 384, 1, 7, 7, reflected), false);
    // 4 does not divide the run.
    unchanged(reduceOf(1, 70, 1, 7, 7, channelsLast(70, 1, 7, 7)), false);
    // Lane groups (G > 1) walk 256 / G lanes a row.
    unchanged(reduceOf(1, 384, 1, 7, 7, channelsLast(384, 1, 7, 7), 4), false);
    // No work.
    unchanged(reduceOf(0, 384, 1, 7, 7, channelsLast(384, 1, 7, 7)), false);
}

TEST(TestJitkcConvSplitReduce, AbsentGroupsKnobIsTheDescriptorDefault)
{
    auto reduce = reduceOf(1, 384, 1, 7, 7, channelsLast(384, 1, 7, 7));
    reduce.knobs.erase("groups");
    EXPECT_TRUE(splitReduceFullLaneRows(reduce, false));
    EXPECT_EQ(intOf(reduce, "e5"), 128);
}

TEST(TestJitkcConvSplitReduce, PackedFilterRunOfTheWrwReduce)
{
    // A group wrw reduce: [K][C/G][T][R][S] partials into a packed K C T R S dw (S innermost, 3
    // elements a row before): 64 x 32 x 3 x 3 = 2^11 x 9, rows of 1024.
    ConvLaunch reduce;
    reduce.knobs = {{"groups", int64_t{1}}};
    reduce.ints = Ints{{"e0", 1},
                       {"e1", 64},
                       {"e2", 32},
                       {"e3", 1},
                       {"e4", 3},
                       {"e5", 3},
                       {"slab", int64_t{64} * 32 * 9},
                       {"splits", 7},
                       {"y_s0", 0},
                       {"y_s1", int64_t{32} * 9},
                       {"y_s2", 9},
                       {"y_s3", 9},
                       {"y_s4", 3},
                       {"y_s5", 1}};
    ASSERT_TRUE(splitReduceFullLaneRows(reduce, false));
    EXPECT_EQ(intOf(reduce, "e4"), 18);
    EXPECT_EQ(intOf(reduce, "e5"), 1024);
    EXPECT_EQ(intOf(reduce, "slab"), int64_t{64} * 32 * 9);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
