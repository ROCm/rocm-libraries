// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Conv3dFewChannelsGeometry.hpp"

/**
 * @file TestConv3dFewChannelsGeometry.cpp
 * @brief The launch plans of the three-channel NDHWC 3x3x3 pack
 *        (Conv3dFewChannelsGeometry.hpp), host-only: the labels, the boxes, the kernargs, the
 *        workspace and the refusals.
 */
namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace few = hip_kernel_provider::kernel_ingestor_engine::conv3d_few_channels;
using conv_aot::Direction;

constexpr int64_t MI300X_UNITS = 304;

few::Instance instance(const std::string& direction)
{
    return *few::parseInstance("few3d-" + direction + "-c96-w8-b2-l15872-x1-gfx942-llvm24");
}

/// The unpadded stride-1 3x3x3 problem of @p n images of X extents @p d x @p h x @p w.
conv_aot::Match3d
    match(Direction direction, int64_t n, int64_t d, int64_t h, int64_t w, int64_t k = 3)
{
    conv_aot::Match3d m{};
    m.direction = direction;
    m.dtype = hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16;
    m.layouts = {conv_aot::Layout::NHWC, conv_aot::Layout::NHWC, conv_aot::Layout::NHWC};
    m.problem = {n, 96, k, d, h, w, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, d - 2, h - 2, w - 2};
    m.computeUnits = MI300X_UNITS;
    return m;
}

TEST(TestConv3dFewChannelsGeometry, ParsesItsOwnLabelsOnly)
{
    const auto s = instance("wgrad");
    EXPECT_EQ(s.direction, Direction::WGRAD);
    EXPECT_EQ(s.channels, 96);
    EXPECT_EQ(s.waves, 8);
    EXPECT_EQ(s.runs, 2);
    EXPECT_EQ(s.ldsWords, 15872);
    EXPECT_EQ(s.xcds, 1);
    EXPECT_EQ(s.boxWidth(), 32);
    EXPECT_EQ(instance("fwd").boxWidth(), 30);
    for(const auto* label : {"few3d-fwd-c96-w8-b2-l15872-x1",
                             "few3d-fwd-c96-w8-b2-l15872-x1-gfx950-llvm24",
                             "few3d-fwd-c96-w8-b2-l15872-gfx942-llvm24",
                             "few3d-fwd-c96-w0-b2-l15872-x1-gfx942-llvm24",
                             "few3d-fwd-c96-w8-b9-l15872-x1-gfx942-llvm24",
                             "few3d-fwd-c96-w8-b2-l16385-x1-gfx942-llvm24",
                             "few3d-both-c96-w8-b2-l15872-x1-gfx942-llvm24",
                             "wan3d-fwd-t128x128x64-gfx942-llvm24"})
    {
        EXPECT_FALSE(few::parseInstance(label)) << label;
    }
}

TEST(TestConv3dFewChannelsGeometry, BoxesCoverTheOwnedTensorAndFitTheLds)
{
    for(const auto* name : {"fwd", "dgrad", "wgrad"})
    {
        const auto s = instance(name);
        for(const auto& [n, d, h, w] : std::vector<std::array<int64_t, 4>>{
                {1, 3, 3, 3}, {1, 6, 482, 834}, {2, 3, 322, 322}, {3, 19, 7, 35}, {1, 40, 5, 200}})
        {
            const auto m = match(s.direction, n, d, h, w);
            const auto plan = few::makePlan(s, m);
            ASSERT_TRUE(plan) << name << " " << d << "x" << h << "x" << w;
            const auto [di, hi, wi, depth, height, boxes, workgroups] = plan->args;
            EXPECT_EQ(di, d);
            EXPECT_EQ(hi, h);
            EXPECT_EQ(wi, w);
            const int64_t halo = s.fwd() ? 2 : 0;
            EXPECT_EQ(boxes,
                      n * conv_aot::ceilDiv(d - halo, depth) * conv_aot::ceilDiv(h - halo, height)
                          * conv_aot::ceilDiv(w - halo, s.boxWidth()));
            EXPECT_LE(few::ldsWords(s, depth, height), s.ldsWords);
            EXPECT_EQ(plan->conv.grid, (std::array<int64_t, 3>{workgroups, 1, 1}));
            EXPECT_EQ(plan->conv.block, 512);
            EXPECT_EQ(plan->bytes[0], 2 * n * 96 * d * h * w);
            EXPECT_EQ(plan->bytes[1], 2 * 81 * 96);
            EXPECT_EQ(plan->bytes[2], 2 * n * 3 * (d - 2) * (h - 2) * (w - 2));
            if(s.direction == Direction::WGRAD)
            {
                EXPECT_EQ(workgroups, std::min<int64_t>(boxes, MI300X_UNITS));
                EXPECT_EQ(plan->workspaceBytes, int64_t{4} * 81 * 96 * workgroups);
                EXPECT_EQ(plan->fold.grid, (std::array<int64_t, 3>{122, 1, 1}));
                EXPECT_EQ(plan->fold.block, 64);
            }
            else
            {
                EXPECT_EQ(workgroups, boxes);
                EXPECT_EQ(plan->workspaceBytes, 0);
            }
        }
    }
}

TEST(TestConv3dFewChannelsGeometry, RefusesWhatTheKernelsDoNotCompute)
{
    const auto s = instance("fwd");
    ASSERT_TRUE(few::makePlan(s, match(Direction::FWD, 1, 6, 322, 322)));
    EXPECT_FALSE(few::makePlan(s, match(Direction::DGRAD, 1, 6, 322, 322)));
    EXPECT_FALSE(few::makePlan(s, match(Direction::FWD, 1, 6, 322, 322, 4)));
    // More elements than a 32-bit index holds.
    EXPECT_FALSE(few::makePlan(s, match(Direction::FWD, 64, 6, 482, 834)));

    auto m = match(Direction::FWD, 1, 6, 322, 322);
    m.problem.c = 64;
    EXPECT_FALSE(few::makePlan(s, m));
    m = match(Direction::FWD, 1, 6, 322, 322);
    m.problem.padW = 1;
    m.problem.wo += 2;
    EXPECT_FALSE(few::makePlan(s, m));
    m = match(Direction::FWD, 1, 6, 322, 322);
    m.dtype = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    EXPECT_FALSE(few::makePlan(s, m));
    m = match(Direction::FWD, 1, 6, 322, 322);
    m.layouts[0] = conv_aot::Layout::NCHW;
    EXPECT_FALSE(few::makePlan(s, m));
}

} // namespace
