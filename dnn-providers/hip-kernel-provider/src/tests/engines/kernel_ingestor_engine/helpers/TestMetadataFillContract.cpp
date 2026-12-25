// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"
#include "engines/kernel_ingestor_engine/helpers/UnifiedAttentionMetadataFillContract.hpp"

/**
 * @file TestMetadataFillContract.cpp
 * @brief The argument block the host and the fill kernel share, pinned at compile time.
 *
 * The kernel is compiled by hipRTC from the same header, so a by-value argument is only right
 * while both compilers lay it out identically. The checks are static_asserts: a drift fails
 * the build of this binary, and the one runtime case only keeps the file registered with the
 * suite. The literals are the byte offsets the kernel reads, written out by hand.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

namespace contract = metadata_fill;

// A kernel argument is copied byte for byte, so it must be plain data.
static_assert(std::is_standard_layout_v<contract::Section>);
static_assert(std::is_trivially_copyable_v<contract::Section>);
static_assert(std::is_standard_layout_v<contract::Args>);
static_assert(std::is_trivially_copyable_v<contract::Args>);

// Section is {int* dst; int count; int start; int step}: 8 + 4 + 4 + 4, padded to 24.
static_assert(sizeof(contract::Section) == 24);
static_assert(offsetof(contract::Section, dst) == 0);
static_assert(offsetof(contract::Section, count) == 8);
static_assert(offsetof(contract::Section, start) == 12);
static_assert(offsetof(contract::Section, step) == 16);

// Args is {Section[4]; int numSections; int gridThreads}: 96 + 4 + 4 = 104.
static_assert(sizeof(contract::Args) == 104);
static_assert(offsetof(contract::Args, sections) == 0);
static_assert(offsetof(contract::Args, numSections) == 96);
static_assert(offsetof(contract::Args, gridThreads) == 100);

// The kernel's launch bound and thread index both use BLOCK_THREADS, and it is a wave multiple.
static_assert(contract::BLOCK_THREADS == 256);
static_assert(contract::BLOCK_THREADS % 64 == 0);
static_assert(contract::MAX_SECTIONS == 4);
static_assert(contract::MAX_GRID_BLOCKS == 65535);

// gridThreads is the kernel's stride and travels as an int.
static_assert(static_cast<int64_t>(contract::MAX_GRID_BLOCKS) * contract::BLOCK_THREADS
              <= std::numeric_limits<int>::max());

// The host's plan and the kernel's block must agree on how many sections there are, and on the
// width of every field that crosses.
static_assert(std::tuple_size_v<decltype(MetadataFillPlan::s)> == contract::MAX_SECTIONS);
static_assert(sizeof(MetadataFillSection::count) == sizeof(contract::Section::count));
static_assert(sizeof(MetadataFillSection::start) == sizeof(contract::Section::start));
static_assert(sizeof(MetadataFillSection::step) == sizeof(contract::Section::step));
static_assert(std::is_same_v<decltype(MetadataFillSection::count), int32_t>);
static_assert(std::is_same_v<decltype(contract::Section::count), int>);

} // namespace

TEST(TestMetadataFillContract, ConstantsMatchTheLaunchBound)
{
    EXPECT_EQ(metadata_fill::BLOCK_THREADS, 256);
    EXPECT_EQ(metadata_fill::MAX_SECTIONS, 4);
    EXPECT_EQ(metadata_fill::MAX_GRID_BLOCKS, 65535);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
