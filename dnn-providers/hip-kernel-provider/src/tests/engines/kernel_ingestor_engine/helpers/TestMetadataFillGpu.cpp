// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "MetadataFillTestSupport.hpp"
#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"

/**
 * @file TestMetadataFillGpu.cpp
 * @brief The real fill kernel on a device, launched through the production cache
 *        (metadataFillPrograms() and launchMetadataFill), compared with the host expansion.
 *
 * Every case lays its sections out in one device buffer between runs of poison: 256 poison
 * ints before and after each section, and some more between sections. After the launch the
 * WHOLE buffer is read back and compared with what the host expansion says it should hold,
 * so a section entry that is wrong, a guard that was written, and padding that was touched
 * all fail the same comparison.
 *
 * The cases are in the Standard tier (they need a device); the one that takes about 8.6 GB
 * of device memory is Comprehensive and skips itself when less than 12 GB is free.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

/// Every int of a buffer starts as this. 0xA5A5A5A5 is a negative int that none of the
/// progressions below produces.
constexpr int32_t POISON = static_cast<int32_t>(0xA5A5A5A5U);
constexpr unsigned char POISON_BYTE = 0xA5;

/// Poison ints on each side of every section.
constexpr std::size_t GUARD_ENTRIES = 256;

/// One section of a case: its progression, and how many extra poison ints precede its left
/// guard (padding between sections, so a stray write there is seen too).
struct SectionSpec
{
    int32_t count;
    int32_t start;
    int32_t step;
    std::size_t paddingBefore;
};

struct FillCase
{
    const char* name;
    std::vector<SectionSpec> sections;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const FillCase& fillCase, std::ostream* os)
{
    *os << fillCase.name;
}

/// Where each section sits in the buffer, in ints, and the buffer's size.
struct Layout
{
    std::vector<MetadataFillSection> sections;
    std::size_t totalEntries = 0;
};

Layout layOut(const std::vector<SectionSpec>& specs)
{
    Layout layout;
    std::size_t cursor = 0;
    for(const SectionSpec& spec : specs)
    {
        cursor += spec.paddingBefore + GUARD_ENTRIES;
        layout.sections.push_back(
            MetadataFillSection{cursor * sizeof(int32_t), spec.count, spec.start, spec.step});
        cursor += static_cast<std::size_t>(spec.count) + GUARD_ENTRIES;
    }
    layout.totalEntries = cursor;
    return layout;
}

template <typename Handle, typename Deleter>
using Owned = std::unique_ptr<std::remove_pointer_t<Handle>, Deleter>;

/// Names what a buffer index is, for a failure message.
std::string describeIndex(const Layout& layout, std::size_t index)
{
    for(std::size_t n = 0; n < layout.sections.size(); ++n)
    {
        const MetadataFillSection& section = layout.sections[n];
        const std::size_t first = section.offsetBytes / sizeof(int32_t);
        const std::size_t end = first + static_cast<std::size_t>(section.count);
        if(index >= first && index < end)
        {
            return "section " + std::to_string(n) + " entry " + std::to_string(index - first);
        }
        if(index >= first - GUARD_ENTRIES && index < first)
        {
            return "the guard before section " + std::to_string(n);
        }
        if(index >= end && index < end + GUARD_ENTRIES)
        {
            return "the guard after section " + std::to_string(n);
        }
    }
    return "padding between sections";
}

/// The device the launch runs on, and the function the production cache holds for it. The
/// code is compiled for the device's own architecture by hipRTC on the first call.
struct ProductionFill
{
    int device = 0;
    hipFunction_t function = nullptr;
};

ProductionFill productionFill()
{
    ProductionFill fill;
    EXPECT_EQ(hipGetDevice(&fill.device), hipSuccess);
    hipDeviceProp_t properties{};
    EXPECT_EQ(hipGetDeviceProperties(&properties, fill.device), hipSuccess);
    const std::string arch = properties.gcnArchName;
    // prepare() at plan build, forLaunch() at execute, as the engine calls them.
    static_cast<void>(metadataFillPrograms().prepare(fill.device, arch));
    fill.function = metadataFillPrograms().forLaunch(fill.device, arch);
    return fill;
}

void expectNoDeviceError(const char* when)
{
    EXPECT_EQ(hipGetLastError(), hipSuccess) << when;
}

} // namespace

class TestMetadataFillGpu : public ::testing::TestWithParam<FillCase>
{
};

TEST_P(TestMetadataFillGpu, WritesExactlyTheSectionsAndLeavesEverythingElseAlone)
{
    SKIP_IF_NO_DEVICES();

    const Layout layout = layOut(GetParam().sections);
    const std::size_t totalBytes = layout.totalEntries * sizeof(int32_t);
    const MetadataFillPlan plan
        = makeMetadataFillPlan(layout.sections.data(), layout.sections.size());

    // The expected buffer: poison everywhere, the host expansion over each section.
    std::vector<int32_t> expected(layout.totalEntries, POISON);
    const std::vector<unsigned char> expanded = expandSections(plan, totalBytes);
    for(const MetadataFillSection& section : layout.sections)
    {
        std::memcpy(reinterpret_cast<unsigned char*>(expected.data()) + section.offsetBytes,
                    expanded.data() + section.offsetBytes,
                    static_cast<std::size_t>(section.count) * sizeof(int32_t));
    }

    void* raw = nullptr;
    ASSERT_EQ(hipMalloc(&raw, totalBytes), hipSuccess);
    const Owned<void*, hipError_t (*)(void*)> buffer(raw, hipFree);
    const std::vector<int32_t> poisoned(layout.totalEntries, POISON);
    ASSERT_EQ(hipMemcpy(raw, poisoned.data(), totalBytes, hipMemcpyHostToDevice), hipSuccess);

    hipStream_t rawStream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&rawStream, hipStreamNonBlocking), hipSuccess);
    const Owned<hipStream_t, hipError_t (*)(hipStream_t)> stream(rawStream, hipStreamDestroy);

    const ProductionFill fill = productionFill();
    ASSERT_NE(fill.function, nullptr);
    ASSERT_NO_THROW(launchMetadataFill(fill.function, plan, raw, rawStream));
    ASSERT_EQ(hipStreamSynchronize(rawStream), hipSuccess);
    expectNoDeviceError("after the fill launch");

    std::vector<int32_t> actual(layout.totalEntries, 0);
    ASSERT_EQ(hipMemcpy(actual.data(), raw, totalBytes, hipMemcpyDeviceToHost), hipSuccess);

    std::size_t mismatches = 0;
    for(std::size_t i = 0; i < actual.size(); ++i)
    {
        if(actual[i] != expected[i])
        {
            if(++mismatches <= 5)
            {
                ADD_FAILURE() << "entry " << i << " (" << describeIndex(layout, i) << ") is "
                              << actual[i] << ", expected " << expected[i];
            }
        }
    }
    EXPECT_EQ(mismatches, 0U) << "of " << layout.totalEntries << " ints";
}

namespace
{

std::vector<FillCase> fillCases()
{
    // 65535 workgroups of 256 threads is the largest grid: one more than that many entries
    // makes the grid-stride loop wrap, and thread 0 writes the last entry on its second pass.
    constexpr int32_t JUST_PAST_ONE_PASS = 65535 * 256 + 1;
    return {
        {"Count0", {{0, 5, 1, 0}}},
        {"Count1", {{1, 5, 1, 0}}},
        {"Count255", {{255, 7, 3, 0}}},
        {"Count256", {{256, 7, 3, 0}}},
        {"Count257", {{257, 7, 3, 0}}},
        {"Count16776961WrapsTheGridStrideLoop", {{JUST_PAST_ONE_PASS, 7, 3, 0}}},
        // Four sections in one launch, of different lengths, progressions and padding.
        {"FourSectionsOneLaunch",
         {{300, 11, 1, 0}, {1, -4, 9, 17}, {512, 0, 0, 3}, {257, 1000, -2, 64}}},
        // The long section is not the first and shares the launch with short ones.
        {"FourSectionsOneOfThemWraps",
         {{17, 1, 1, 0}, {JUST_PAST_ONE_PASS, -5, 2, 5}, {1, 3, 0, 0}, {300, 0, 1, 33}}},
        {"NegativeStartPositiveStep", {{200, -50, 1, 0}}},
        {"PositiveStartNegativeStep", {{200, 150, -1, 0}}},
        {"NegativeStartNegativeStep", {{1000, -1000, -3, 0}}},
        {"ZeroStep", {{777, -123456, 0, 0}}},
        // The last value is 1,998,000,000: the product i * step alone is within int32.
        {"LargeStepNearInt32", {{1000, 0, 2000000, 0}}},
    };
}

} // namespace

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestMetadataFillGpu,
                         ::testing::ValuesIn(fillCases()),
                         [](const ::testing::TestParamInfo<FillCase>& info) {
                             return std::string(info.param.name);
                         });

namespace
{

/// A window of a section, in entries: [first, first + length). `first` may be negative (the
/// guard before the section) and the window may run past the end (the guard after it).
struct Window
{
    int64_t first;
    int64_t length;
};

} // namespace

/// ONE section of 2,147,483,000 entries (about 8.6 GB), the size at which a 32-bit loop index
/// wraps: the grid strides by 16,776,960, so the last pass of every thread that is still
/// inside the section would step past INT32_MAX with an `int`. A wrapped index goes negative
/// and writes before the section, which is what the guard, the device error status and the
/// sampled windows catch.
///
/// The section is checked by sampling, because reading 8.6 GB back to the host is not worth
/// it: the first 1024 entries with the guard before them, the last 1024 with the guard after
/// them, and 64 windows spread across the section.
TEST(ComprehensiveTestMetadataFillGpu, OneSectionOfNearlyInt32MaxEntries)
{
    SKIP_IF_NO_DEVICES();

    constexpr int32_t COUNT = 2147483000;
    constexpr int32_t START = -3;
    constexpr int32_t STEP = 1;
    constexpr int64_t WINDOW = 1024;
    constexpr int64_t SPREAD_WINDOWS = 64;
    constexpr std::size_t REQUIRED_FREE_BYTES = std::size_t{12} << 30;

    const std::size_t totalEntries = static_cast<std::size_t>(COUNT) + 2 * GUARD_ENTRIES;
    const std::size_t totalBytes = totalEntries * sizeof(int32_t);

    std::size_t freeBytes = 0;
    std::size_t totalDeviceBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalDeviceBytes), hipSuccess);
    if(freeBytes < REQUIRED_FREE_BYTES)
    {
        GTEST_SKIP() << "needs " << totalBytes << " bytes of device memory (12 GB free required), "
                     << freeBytes << " are free";
    }

    void* raw = nullptr;
    ASSERT_EQ(hipMalloc(&raw, totalBytes), hipSuccess);
    const Owned<void*, hipError_t (*)(void*)> buffer(raw, hipFree);
    ASSERT_EQ(hipMemset(raw, POISON_BYTE, totalBytes), hipSuccess);

    const MetadataFillPlan plan = makeMetadataFillPlan(
        {MetadataFillSection{GUARD_ENTRIES * sizeof(int32_t), COUNT, START, STEP}});
    // The grid is capped, so every thread makes 128 passes over the section.
    ASSERT_EQ(plan.gridBlocks, 65535U);

    hipStream_t rawStream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&rawStream, hipStreamNonBlocking), hipSuccess);
    const Owned<hipStream_t, hipError_t (*)(hipStream_t)> stream(rawStream, hipStreamDestroy);

    const ProductionFill fill = productionFill();
    ASSERT_NE(fill.function, nullptr);
    ASSERT_NO_THROW(launchMetadataFill(fill.function, plan, raw, rawStream));
    ASSERT_EQ(hipStreamSynchronize(rawStream), hipSuccess);
    expectNoDeviceError("after the fill launch");

    std::vector<Window> windows;
    windows.push_back({-static_cast<int64_t>(GUARD_ENTRIES), WINDOW + GUARD_ENTRIES});
    windows.push_back({COUNT - WINDOW, WINDOW + static_cast<int64_t>(GUARD_ENTRIES)});
    for(int64_t w = 0; w < SPREAD_WINDOWS; ++w)
    {
        windows.push_back({w * (COUNT - WINDOW) / (SPREAD_WINDOWS - 1), WINDOW});
    }

    std::size_t mismatches = 0;
    std::vector<int32_t> host;
    for(const Window& window : windows)
    {
        host.assign(static_cast<std::size_t>(window.length), 0);
        const auto firstIndex
            = static_cast<std::size_t>(window.first + static_cast<int64_t>(GUARD_ENTRIES));
        ASSERT_EQ(hipMemcpy(host.data(),
                            static_cast<const int32_t*>(raw) + firstIndex,
                            host.size() * sizeof(int32_t),
                            hipMemcpyDeviceToHost),
                  hipSuccess);
        for(int64_t k = 0; k < window.length; ++k)
        {
            const int64_t entry = window.first + k;
            const bool inSection = entry >= 0 && entry < COUNT;
            const int32_t want = inSection ? static_cast<int32_t>(START + entry * STEP) : POISON;
            if(host[static_cast<std::size_t>(k)] != want)
            {
                if(++mismatches <= 5)
                {
                    ADD_FAILURE() << "entry " << entry
                                  << (inSection ? " of the section" : " outside it (a guard)")
                                  << " is " << host[static_cast<std::size_t>(k)] << ", expected "
                                  << want;
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0U) << "in " << windows.size() << " windows";
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
