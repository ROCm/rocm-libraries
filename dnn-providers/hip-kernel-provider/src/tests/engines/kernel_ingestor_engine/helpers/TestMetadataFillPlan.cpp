// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"

/**
 * @file TestMetadataFillPlan.cpp
 * @brief Plan validation, grid sizing and the kernel argument block, none of which needs a
 *        device: launchMetadataFill itself only hands buildMetadataFillArgs' result to
 *        hipModuleLaunchKernel.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

constexpr int32_t INT32_LIMIT = std::numeric_limits<int32_t>::max();

MetadataFillPlan planWithCount(int32_t count)
{
    return makeMetadataFillPlan({MetadataFillSection{0, count, 0, 1}});
}

void expectRefused(const std::vector<MetadataFillSection>& sections)
{
    try
    {
        static_cast<void>(makeMetadataFillPlan(sections.data(), sections.size()));
        ADD_FAILURE() << "the plan was accepted";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << e.what();
    }
}

} // namespace

// One thread per entry of the longest section, 256 threads a workgroup: 256 entries fit one
// workgroup and the 257th needs a second. The grid never drops below one, because a launch of
// zero workgroups is an error.
TEST(TestMetadataFillPlan, GridHasOneThreadPerEntryOfTheLongestSection)
{
    EXPECT_EQ(planWithCount(0).gridBlocks, 1u);
    EXPECT_EQ(planWithCount(1).gridBlocks, 1u);
    EXPECT_EQ(planWithCount(256).gridBlocks, 1u);
    EXPECT_EQ(planWithCount(257).gridBlocks, 2u);
    EXPECT_EQ(planWithCount(512).gridBlocks, 2u);
    EXPECT_EQ(planWithCount(513).gridBlocks, 3u);
    EXPECT_EQ(planWithCount(1'100'000).gridBlocks, 4297u);

    const auto plan = makeMetadataFillPlan({MetadataFillSection{0, 5, 0, 1},
                                            MetadataFillSection{256, 1000, 7, 0},
                                            MetadataFillSection{4096, 300, 0, 1}});
    EXPECT_EQ(plan.n, 3);
    EXPECT_EQ(plan.gridBlocks, 4u);
}

// The grid stops at 65535 workgroups and the kernel's loop strides over the rest.
TEST(TestMetadataFillPlan, GridIsCappedAtTheMaximum)
{
    EXPECT_EQ(planWithCount(65535 * 256).gridBlocks, 65535u);
    EXPECT_EQ(planWithCount(65535 * 256 + 1).gridBlocks, 65535u);
    EXPECT_EQ(planWithCount(INT32_LIMIT).gridBlocks, 65535u);
}

TEST(TestMetadataFillPlan, KeepsSectionsInOrder)
{
    const auto plan = makeMetadataFillPlan(
        {MetadataFillSection{0, 4, 9, 2}, MetadataFillSection{256, 2, -3, -1}});
    ASSERT_EQ(plan.n, 2);
    EXPECT_EQ(plan.s[0].offsetBytes, 0u);
    EXPECT_EQ(plan.s[0].count, 4);
    EXPECT_EQ(plan.s[0].start, 9);
    EXPECT_EQ(plan.s[0].step, 2);
    EXPECT_EQ(plan.s[1].offsetBytes, 256u);
    EXPECT_EQ(plan.s[1].start, -3);
    EXPECT_EQ(plan.s[1].step, -1);
}

TEST(TestMetadataFillPlan, RefusesAnEmptyOrOversizedSectionList)
{
    expectRefused({});
    // A real pointer with a zero count, so the count check is reached on its own.
    const MetadataFillSection one{0, 1, 0, 1};
    EXPECT_THROW(static_cast<void>(makeMetadataFillPlan(&one, 0)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    expectRefused(std::vector<MetadataFillSection>(5, MetadataFillSection{0, 1, 0, 1}));
    EXPECT_NO_THROW(static_cast<void>(makeMetadataFillPlan(
        std::vector<MetadataFillSection>(4, MetadataFillSection{0, 1, 0, 1}).data(), 4)));
    EXPECT_THROW(static_cast<void>(makeMetadataFillPlan(nullptr, 1)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMetadataFillPlan, RefusesANegativeCountAndAMisalignedOffset)
{
    expectRefused({MetadataFillSection{0, -1, 0, 1}});
    expectRefused({MetadataFillSection{2, 4, 0, 1}});
    expectRefused({MetadataFillSection{256, 4, 0, 1}, MetadataFillSection{257, 4, 0, 1}});
}

// The kernel narrows every value to int32 without checking, so the plan checks the ends: the
// values are an arithmetic progression, which makes the first and the last the extremes.
TEST(TestMetadataFillPlan, RefusesValuesThatDoNotFitInt32)
{
    // start + (count - 1) * step = 2^31 - 1 + 1
    expectRefused({MetadataFillSection{0, 2, INT32_LIMIT, 1}});
    // 2 + (2^31 - 2) * 1 = 2^31, one past the largest value, reached through a long section
    expectRefused({MetadataFillSection{0, INT32_LIMIT, 2, 1}});
    // a descending section whose last value is below int32's minimum
    expectRefused({MetadataFillSection{0, 3, std::numeric_limits<int32_t>::min() + 1, -1}});

    EXPECT_NO_THROW(
        static_cast<void>(makeMetadataFillPlan({MetadataFillSection{0, 2, INT32_LIMIT - 1, 1}})));
    // 1 + (2^31 - 2) * 1 = 2^31 - 1: the largest value int32 holds, reached exactly
    EXPECT_NO_THROW(
        static_cast<void>(makeMetadataFillPlan({MetadataFillSection{0, INT32_LIMIT, 1, 1}})));
    EXPECT_NO_THROW(static_cast<void>(makeMetadataFillPlan(
        {MetadataFillSection{0, 2, std::numeric_limits<int32_t>::min() + 1, -1}})));
    // A constant section never leaves its start, however long it is.
    EXPECT_NO_THROW(static_cast<void>(
        makeMetadataFillPlan({MetadataFillSection{0, INT32_LIMIT, INT32_LIMIT, 0}})));
}

TEST(TestMetadataFillPlan, ArgumentsPointEachSectionAtTheWorkspaceBase)
{
    std::vector<int32_t> workspace(2048);
    const auto plan = makeMetadataFillPlan(
        {MetadataFillSection{0, 300, 5, 3}, MetadataFillSection{1024, 7, -2, 0}});

    const auto args = buildMetadataFillArgs(plan, workspace.data());

    EXPECT_EQ(args.numSections, 2);
    EXPECT_EQ(args.gridThreads, 2 * metadata_fill::BLOCK_THREADS);
    EXPECT_EQ(args.sections[0].dst, workspace.data());
    EXPECT_EQ(args.sections[0].count, 300);
    EXPECT_EQ(args.sections[0].start, 5);
    EXPECT_EQ(args.sections[0].step, 3);
    EXPECT_EQ(args.sections[1].dst, workspace.data() + 256);
    EXPECT_EQ(args.sections[1].count, 7);
    EXPECT_EQ(args.sections[1].start, -2);
    EXPECT_EQ(args.sections[1].step, 0);
    // A section the plan does not have stays empty, so the kernel could not write through it.
    EXPECT_EQ(args.sections[2].dst, nullptr);
    EXPECT_EQ(args.sections[2].count, 0);
    EXPECT_EQ(args.sections[3].dst, nullptr);
}

TEST(TestMetadataFillPlan, ArgumentsCarryTheCappedGridAsTheStride)
{
    std::vector<int32_t> workspace(16);
    const auto plan = planWithCount(INT32_LIMIT);
    const auto args = buildMetadataFillArgs(plan, workspace.data());
    EXPECT_EQ(args.gridThreads, 65535 * metadata_fill::BLOCK_THREADS);
}

TEST(TestMetadataFillPlan, ArgumentsRefuseNoWorkspaceAndAMisalignedOne)
{
    const auto plan = planWithCount(4);
    EXPECT_THROW(static_cast<void>(buildMetadataFillArgs(plan, nullptr)),
                 hipdnn_plugin_sdk::HipdnnPluginException);

    // Aligned, so that one byte past its start is certainly not 4-byte aligned.
    alignas(8) std::array<std::byte, 64> bytes{};
    EXPECT_THROW(static_cast<void>(buildMetadataFillArgs(plan, bytes.data() + 1)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMetadataFillPlan, ArgumentsRefuseAPlanMakeMetadataFillPlanDidNotBuild)
{
    std::vector<int32_t> workspace(16);
    const MetadataFillPlan unbuilt;
    EXPECT_THROW(static_cast<void>(buildMetadataFillArgs(unbuilt, workspace.data())),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
