// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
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
constexpr int32_t MAX_ENTRIES = metadata_fill::MAX_SECTION_ENTRIES;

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
    EXPECT_EQ(planWithCount(MAX_ENTRIES).gridBlocks, 65535u);
}

// A section is capped so that a 32-bit loop index cannot overflow: the largest index any thread
// forms is below the count, plus one grid stride. The cap is INT32_MAX less a full grid of
// 65535 workgroups of 256 threads, and is accepted exactly; one entry more is refused.
TEST(TestMetadataFillPlan, RefusesASectionLongerThanTheCap)
{
    EXPECT_EQ(MAX_ENTRIES, INT32_LIMIT - 65535 * 256);
    EXPECT_EQ(MAX_ENTRIES, 2'130'706'687);

    EXPECT_NO_THROW(static_cast<void>(planWithCount(MAX_ENTRIES)));
    expectRefused({MetadataFillSection{0, MAX_ENTRIES + 1, 0, 1}});
    expectRefused({MetadataFillSection{0, INT32_LIMIT, 0, 0}});
    // The long section may be any of the four.
    expectRefused({MetadataFillSection{0, 4, 0, 1},
                   MetadataFillSection{256, 4, 0, 1},
                   MetadataFillSection{512, 4, 0, 1},
                   MetadataFillSection{1024, MAX_ENTRIES + 1, 0, 0}});
    // A constant section is capped too: its values never leave start, but the index still has
    // to reach every entry.
    EXPECT_NO_THROW(static_cast<void>(
        makeMetadataFillPlan({MetadataFillSection{0, MAX_ENTRIES, INT32_LIMIT, 0}})));
}

// The refusal says what is wrong and names the limit, not only that the plan was refused.
TEST(TestMetadataFillPlan, TheCapRefusalNamesTheSectionTheCountAndTheLimit)
{
    try
    {
        static_cast<void>(makeMetadataFillPlan(
            {MetadataFillSection{0, 4, 0, 1}, MetadataFillSection{256, MAX_ENTRIES + 1, 0, 0}}));
        ADD_FAILURE() << "the plan was accepted";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        const std::string message = e.what();
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << message;
        EXPECT_NE(message.find("section 1"), std::string::npos) << message;
        EXPECT_NE(message.find("2130706688 entries"), std::string::npos) << message;
        EXPECT_NE(message.find("2130706687"), std::string::npos) << message;
        EXPECT_NE(message.find("32-bit loop index"), std::string::npos) << message;
    }
}

// A progression whose product i * step passes INT32_MAX while its last value fits: the values
// run from -2,000,000,000 to 1,996,000,000 and i * step reaches 3,996,000,000. The host has to
// accept it, so its check cannot be made with a product narrower than 64 bits.
TEST(TestMetadataFillPlan, AcceptsAProductPastInt32WhenTheLastValueFits)
{
    const MetadataFillPlan plan
        = makeMetadataFillPlan({MetadataFillSection{0, 1000, -2'000'000'000, 4'000'000}});
    EXPECT_EQ(plan.n, 1);
    EXPECT_EQ(plan.s[0].count, 1000);

    // Longer, the progression reaches 2,144,000,000 at entry 1,036 (1,037 entries) and passes
    // INT32_MAX at entry 1,037 (1,038 entries), where the plan refuses it.
    EXPECT_NO_THROW(static_cast<void>(
        makeMetadataFillPlan({MetadataFillSection{0, 1037, -2'000'000'000, 4'000'000}})));
    expectRefused({MetadataFillSection{0, 1038, -2'000'000'000, 4'000'000}});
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
    // 16,776,962 + (MAX_ENTRIES - 1) * 1 = 2^31, one past the largest value, reached through the
    // longest section the cap allows
    expectRefused({MetadataFillSection{0, MAX_ENTRIES, 16'776'962, 1}});
    // a descending section whose last value is below int32's minimum
    expectRefused({MetadataFillSection{0, 3, std::numeric_limits<int32_t>::min() + 1, -1}});

    EXPECT_NO_THROW(
        static_cast<void>(makeMetadataFillPlan({MetadataFillSection{0, 2, INT32_LIMIT - 1, 1}})));
    // 16,776,961 + (MAX_ENTRIES - 1) * 1 = 2^31 - 1: the largest value int32 holds, reached
    // exactly
    EXPECT_NO_THROW(static_cast<void>(
        makeMetadataFillPlan({MetadataFillSection{0, MAX_ENTRIES, 16'776'961, 1}})));
    EXPECT_NO_THROW(static_cast<void>(makeMetadataFillPlan(
        {MetadataFillSection{0, 2, std::numeric_limits<int32_t>::min() + 1, -1}})));
    // A constant section never leaves its start, however long it is.
    EXPECT_NO_THROW(static_cast<void>(
        makeMetadataFillPlan({MetadataFillSection{0, MAX_ENTRIES, INT32_LIMIT, 0}})));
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
    const auto plan = planWithCount(MAX_ENTRIES);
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
