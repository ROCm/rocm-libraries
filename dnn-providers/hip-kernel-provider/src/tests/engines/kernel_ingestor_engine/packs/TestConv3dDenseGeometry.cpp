// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Conv3dDenseGeometry.hpp"

/**
 * @file TestConv3dDenseGeometry.cpp
 * @brief The launch plan of the 3-D dense forward and backward-data pack
 *        (Conv3dDenseGeometry.hpp), host-only: its tiles and workspace against rocKE's
 *        (test_convolution_dense_3d.py's PLANS), the launch sequences and the refusals.
 */
namespace
{

namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
namespace d3 = hip_kernel_provider::kernel_ingestor_engine::conv3d_dense;

std::optional<d3::Instance> instance(const std::string& knobs)
{
    return d3::parseInstance(std::string(d3::LABEL_PREFIX) + knobs + std::string(d3::LABEL_SUFFIX));
}

/// The 3x3x3 unpadded stride-1 layer of @p n images of @p di x @p hw x @p hw.
conv_aot::Problem3d problem(int64_t n, int64_t di, int64_t hw, int64_t c, int64_t k)
{
    return {n, c, k, di, hw, hw, 3, 3, 3, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, di - 2, hw - 2, hw - 2};
}

struct Case
{
    std::string knobs;
    conv_aot::Problem3d problem;
    /// Tiles, formatted filter bytes and partial bytes; nullopt: refused.
    std::optional<std::array<int64_t, 3>> expected;
};

TEST(TestConv3dDenseGeometry, PlansMatchRocke)
{
    const std::vector<Case> cases{
        {"fwd-kw16=2-wp=10-k4w=true-chunk=true", problem(1, 6, 162, 192, 192), std::nullopt},
        {"fwd-kw16=2-wp=10-split=2-k4w=true-chunk=true",
         problem(1, 6, 162, 192, 192),
         std::nullopt},
        {"fwd-kw16=2-wp=10-split=6-k4w=true-chunk=true",
         problem(1, 6, 162, 192, 192),
         std::nullopt},
        {"fwd-kw16=2-wp=9-split=3-k4w=true", problem(1, 6, 162, 192, 192), std::nullopt},
        {"fwd-kw16=2-wp=10-k4w=true", problem(1, 6, 162, 192, 192), std::nullopt},
        {"fwd-kw16=2-wp=7", problem(1, 6, 162, 192, 192), {{720, 1990656, 0}}},
        {"fwd-kw16=2-wp=7-split=6", problem(1, 6, 162, 192, 192), std::nullopt},
        {"fwd-kw16=3-wp=7-k4w=true", problem(1, 6, 162, 192, 192), {{460, 1990656, 0}}},
        {"fwd-kw16=3-wp=7-c32=true", problem(1, 6, 162, 192, 192), std::nullopt},
        {"fwd-kw16=1-wp=7-c32=true-k_small=true", problem(1, 6, 162, 192, 192), std::nullopt},
        {"fwd-kw16=1-wp=8-c32=true-k_small=true", problem(1, 6, 162, 192, 192), std::nullopt},
        {"fwd-kw16=2-wp=10-k4w=true-chunk=true", problem(2, 3, 42, 384, 384), {{36, 7962624, 0}}},
        {"fwd-kw16=2-wp=10-split=2-k4w=true-chunk=true",
         problem(2, 3, 42, 384, 384),
         {{72, 7962624, 9830400}}},
        {"fwd-kw16=2-wp=10-split=6-k4w=true-chunk=true",
         problem(2, 3, 42, 384, 384),
         {{216, 7962624, 29491200}}},
        {"fwd-kw16=2-wp=9-split=3-k4w=true",
         problem(2, 3, 42, 384, 384),
         {{180, 7962624, 14745600}}},
        {"fwd-kw16=2-wp=10-k4w=true", problem(2, 3, 42, 384, 384), {{48, 7962624, 0}}},
        {"fwd-kw16=2-wp=7", problem(2, 3, 42, 384, 384), {{72, 7962624, 0}}},
        {"fwd-kw16=2-wp=7-split=6", problem(2, 3, 42, 384, 384), {{432, 7962624, 29491200}}},
        {"fwd-kw16=3-wp=7-k4w=true", problem(2, 3, 42, 384, 384), {{48, 7962624, 0}}},
        {"fwd-kw16=3-wp=7-c32=true", problem(1, 6, 322, 96, 96), {{920, 552960, 0}}},
        {"fwd-kw16=1-wp=7-c32=true-k_small=true", problem(1, 6, 322, 96, 3), {{920, 184320, 0}}},
        {"fwd-kw16=1-wp=8-c32=true-k_small=true", problem(1, 6, 322, 96, 3), {{800, 184320, 0}}},
        {"fwd-kw16=1-wp=4-c32=true-k_small=true-k1w=true",
         problem(1, 6, 322, 96, 3),
         {{800, 92160, 0}}},
        {"fwd-kw16=1-wp=4-c32=true-k_small=true-k1w=true",
         problem(1, 6, 322, 96, 96),
         std::nullopt},
        {"dgrad-kw16=3-wp=8-k4w=true", problem(1, 6, 162, 192, 192), {{756, 1990656, 0}}},
        {"dgrad-kw16=3-wp=6-k4w=true", problem(1, 6, 162, 192, 192), {{972, 1990656, 0}}},
        {"dgrad-kw16=2-wp=7", problem(1, 6, 162, 192, 192), {{1296, 1990656, 0}}},
        {"dgrad-kw16=3-wp=8-k4w=true", problem(2, 4, 82, 384, 384), {{528, 7962624, 0}}},
        {"dgrad-kw16=3-wp=6-k4w=true", problem(2, 4, 82, 384, 384), {{672, 7962624, 0}}},
        {"dgrad-kw16=2-wp=10-k4w=true", problem(2, 4, 82, 384, 384), {{648, 7962624, 0}}},
        {"dgrad-kw16=2-wp=7", problem(2, 4, 82, 384, 384), {{864, 7962624, 0}}},
        {"dgrad-kw16=2-wp=7-split=2", problem(2, 4, 82, 384, 384), {{1728, 7962624, 165249024}}},
        {"dgrad-kw16=3-wp=7-c32=true", problem(1, 6, 322, 96, 96), {{1518, 552960, 0}}},
        {"dgrad-kw16=3-wp=7-zs=true", problem(1, 6, 322, 96, 3), {{1518, 110592, 0}}},
        {"dgrad-kw16=1-wp=5-split=3-k_small=true",
         problem(1, 3, 42, 16, 384),
         {{90, 663552, 1016064}}},
        {"dgrad-kw16=1-wp=5-split=3-k_small=true", problem(1, 3, 42, 12, 384), std::nullopt},
        {"fwd-kw16=2-wp=5", problem(1, 6, 162, 192, 192), {{960, 1990656, 0}}},
        {"fwd-kw16=2-wp=6-k4w=true", problem(2, 3, 42, 384, 384), {{84, 7962624, 0}}},
        {"fwd-kw16=2-wp=5", problem(2, 3, 42, 384, 384), {{96, 7962624, 0}}},
        {"dgrad-kw16=2-wp=6", problem(1, 6, 162, 192, 192), {{1512, 1990656, 0}}},
        {"dgrad-kw16=2-wp=6-k4w=true", problem(2, 4, 82, 384, 384), {{1008, 7962624, 0}}},
        {"dgrad-kw16=2-wp=6", problem(2, 4, 82, 384, 384), {{1008, 7962624, 0}}},
    };
    for(const auto& [knobs, p, expected] : cases)
    {
        SCOPED_TRACE(knobs);
        const auto parsed = instance(knobs);
        ASSERT_TRUE(parsed.has_value());
        const auto plan = d3::makePlan(*parsed, p);
        ASSERT_EQ(plan.has_value(), expected.has_value());
        if(!plan)
        {
            continue;
        }
        const auto& [tiles, filterBytes, partialBytes] = *expected;
        EXPECT_EQ(plan->conv.grid[0], std::min<int64_t>(tiles, 256));
        EXPECT_EQ(plan->fmt.args[1], filterBytes);
        // Four 16-byte granules a lane (one with stacked taps), 256 lanes a workgroup.
        EXPECT_EQ(plan->fmt.grid[0],
                  conv_aot::ceilDiv(filterBytes, 16 * (plan->stack ? 1 : 4) * 256));
        EXPECT_EQ(plan->conv.args[1], filterBytes);
        EXPECT_EQ(plan->fold.has_value(), partialBytes != 0);
        EXPECT_GE(plan->secondOffset, filterBytes);
        if(plan->fold)
        {
            EXPECT_EQ(plan->fold->args[0], partialBytes);
            EXPECT_EQ(plan->conv.args[2], partialBytes);
            EXPECT_EQ(plan->fold->args.size(), 3 + conv_aot::DIRECT_KERNARG_NAMES.size());
        }
        EXPECT_EQ(plan->workspaceBytes,
                  plan->secondOffset + partialBytes + (plan->stack ? plan->stack->args[1] : 0));
        EXPECT_EQ(plan->conv.args.size(), d3::CONV_KERNARG_NAMES.size());
        EXPECT_EQ(plan->fmt.args.size(), d3::FMT_KERNARG_NAMES.size());
        EXPECT_GT(plan->cost, 0.0);
    }
}

TEST(TestConv3dDenseGeometry, DgradRunsAsAForwardOfTheGradient)
{
    const auto plan
        = d3::makePlan(*instance("dgrad-kw16=3-wp=8-k4w=true"), problem(1, 6, 162, 192, 384));
    ASSERT_TRUE(plan.has_value());
    // p_N .. p_total_k: dY's extents, then dX's.
    const std::vector<int32_t> extents(plan->conv.args.begin() + 3, plan->conv.args.end());
    EXPECT_EQ(extents, (std::vector<int32_t>{1, 4, 160, 160, 6, 162, 162, 384, 192}));
    EXPECT_EQ(plan->graphBytes,
              (std::array<int64_t, 3>{int64_t{4} * 160 * 160 * 384 * 2,
                                      int64_t{384} * 27 * 192 * 2,
                                      int64_t{6} * 162 * 162 * 192 * 2}));
}

TEST(TestConv3dDenseGeometry, StackedTapsAreThePlanesChannels)
{
    const auto parsed = instance("dgrad-kw16=3-wp=7-zs=true");
    ASSERT_TRUE(parsed.has_value());
    const auto plan = d3::makePlan(*parsed, problem(2, 6, 322, 96, 3));
    ASSERT_TRUE(plan.has_value() && plan->stack.has_value());
    EXPECT_EQ(plan->stack->args,
              (std::vector<int32_t>{
                  2 * 4 * 320 * 320 * 3 * 2, 2 * 6 * 320 * 320 * 16 * 2, 2, 4, 6, 320, 320, 3}));
    EXPECT_EQ(plan->conv.args[0], plan->stack->args[1]);
    EXPECT_FALSE(d3::makePlan(*parsed, problem(2, 6, 322, 96, 2)).has_value());
    EXPECT_FALSE(d3::makePlan(*parsed, problem(2, 6, 322, 96, 16)).has_value());
}

TEST(TestConv3dDenseGeometry, RefusesWhatTheKernelsDoNotRun)
{
    const auto fwd = *instance("fwd-kw16=2-wp=10-k4w=true");
    EXPECT_TRUE(d3::makePlan(fwd, problem(1, 6, 34, 64, 128)).has_value());
    EXPECT_FALSE(d3::makePlan(fwd, problem(1, 6, 34, 100, 128)).has_value()); // C
    EXPECT_FALSE(d3::makePlan(fwd, problem(1, 6, 34, 96, 128)).has_value()); // odd halves
    EXPECT_FALSE(d3::makePlan(fwd, problem(1, 6, 34, 64, 100)).has_value()); // K
    EXPECT_FALSE(d3::makePlan(fwd, problem(8, 40, 2002, 64, 128)).has_value()); // i32 bytes
    const auto split = *instance("fwd-kw16=2-wp=10-split=6-k4w=true-chunk=true");
    EXPECT_FALSE(d3::makePlan(split, problem(1, 6, 34, 64, 128)).has_value()); // short pieces
}

TEST(TestConv3dDenseGeometry, OutclassedForwardTilesAreNotOffered)
{
    const auto outclassed = [](const std::string& knobs, const conv_aot::Problem3d& p) {
        const auto parsed = *instance(knobs);
        return d3::outclassed(parsed, p, *d3::makePlan(parsed, p));
    };
    EXPECT_TRUE(outclassed("fwd-kw16=2-wp=7", problem(1, 6, 162, 192, 192)));
    EXPECT_TRUE(outclassed("fwd-kw16=2-wp=5", problem(1, 6, 162, 192, 192)));
    EXPECT_FALSE(outclassed("fwd-kw16=2-wp=5", problem(1, 3, 162, 192, 192))); // one round
    EXPECT_FALSE(outclassed("fwd-kw16=2-wp=7", problem(1, 6, 162, 192, 64)));
    EXPECT_FALSE(outclassed("fwd-kw16=2-wp=7-split=6", problem(2, 3, 42, 384, 384)));
    EXPECT_FALSE(outclassed("fwd-kw16=3-wp=7-k4w=true", problem(1, 6, 162, 192, 192)));
    EXPECT_TRUE(outclassed("fwd-kw16=3-wp=7-k4w=true", problem(1, 4, 122, 384, 384)));
    EXPECT_FALSE(outclassed("fwd-kw16=2-wp=10-k4w=true", problem(1, 4, 122, 384, 384)));
    EXPECT_FALSE(outclassed("dgrad-kw16=2-wp=7", problem(1, 6, 162, 192, 192)));
}

TEST(TestConv3dDenseGeometry, RefusesForeignLabels)
{
    for(const auto* knobs : {"wgrad-kw16=2-wp=10",
                             "fwd",
                             "fwd-kw16=2",
                             "fwd-kw16=2-wp=12",
                             "fwd-kw16=3-wp=8",
                             "fwd-kw16=2-wp=10-k4w=false",
                             "fwd-kw16=2-wp=10-split=0",
                             "fwd-kw16=2-wp=1x",
                             "fwd-kw16=2-wp=10-nope=1",
                             "fwd-kw16=2-wp=10-k_small=true",
                             "fwd-kw16=2-wp=7-k1w=true",
                             "fwd-kw16=1-wp=4-k4w=true-k_small=true-k1w=true"})
    {
        EXPECT_FALSE(instance(knobs).has_value()) << knobs;
    }
    EXPECT_FALSE(d3::parseInstance("fwd-kw16=2-wp=10").has_value());
}

} // namespace
