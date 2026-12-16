// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionIdentityMetadata.hpp"

/**
 * @file TestUnifiedAttentionIdentityMetadata.cpp
 * @brief The device-side identity paged-KV metadata of the unified attention packs: the
 *        kernel body, run on the host over its whole grid, writes exactly the bytes of the
 *        host reference unifiedAttentionWorkspaceImage(), and the fill scalars refuse
 *        exactly the graphs the reference cannot describe.
 *
 * The kernel source is the embedded file itself, compiled here as host C++ with the HIP
 * built-ins it reads (blockIdx, blockDim, threadIdx, gridDim) supplied as variables, so the
 * logic under test is the one HIPRTC compiles. That the launch path never waits on the host
 * is a device property, checked end to end by
 * IntegrationGpuUnifiedAttentionNonBlockingLaunch.
 *
 * No device, no compile, no launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace identity_kernel_on_host
{
namespace
{

struct Dim3
{
    unsigned x = 0;
    unsigned y = 0;
    unsigned z = 0;
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
Dim3 blockIdx;
Dim3 threadIdx;
Dim3 blockDim;
Dim3 gridDim;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

} // namespace

// The embedded kernel source itself, compiled as host C++: __global__ is HIP's, not ours.
// NOLINTNEXTLINE(bugprone-reserved-identifier)
#define __global__
// NOLINTNEXTLINE(bugprone-suspicious-include)
#include "engines/kernel_ingestor_engine/packs/kernels/UnifiedAttentionIdentityMetadata.cpp"
#undef __global__

namespace
{

/// Every work-item of the fill's grid, one after another.
void runFill(const UnifiedAttentionIdentityFill& fill,
             int* blockTables,
             int* seqLens,
             int* queryStartLen)
{
    gridDim = {fill.gridX, 1, 1};
    blockDim = {UNIFIED_ATTENTION_IDENTITY_BLOCK, 1, 1};
    for(unsigned block = 0; block < fill.gridX; ++block)
    {
        for(unsigned thread = 0; thread < UNIFIED_ATTENTION_IDENTITY_BLOCK; ++thread)
        {
            blockIdx = {block, 0, 0};
            threadIdx = {thread, 0, 0};
            unifiedAttentionIdentityMetadata(blockTables,
                                             fill.blockTableEntries,
                                             seqLens,
                                             queryStartLen,
                                             fill.batch,
                                             fill.seqLenKv,
                                             fill.seqLenQ);
        }
    }
}

} // namespace
} // namespace identity_kernel_on_host

namespace
{

/// The workspace the kernel writes, starting zeroed as the reference's padding is.
std::vector<unsigned char> writtenOnHost(const UnifiedAttentionWorkspaceLayout& layout,
                                         const UnifiedAttentionIdentityFill& fill)
{
    std::vector<unsigned char> workspace(layout.totalBytes, 0);
    auto* const base = workspace.data();
    // The sections are 256-byte aligned within a vector whose storage is int-aligned.
    // NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast)
    identity_kernel_on_host::runFill(fill,
                                     reinterpret_cast<int*>(base + layout.blockTablesOffset),
                                     reinterpret_cast<int*>(base + layout.seqLensOffset),
                                     reinterpret_cast<int*>(base + layout.queryStartLenOffset));
    // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
    return workspace;
}

using Shape = std::tuple<int64_t, int64_t, int64_t, int64_t>; // batch, Sq, Skv, block

} // namespace

TEST(TestUnifiedAttentionIdentityMetadata, KernelWritesTheReferenceImage)
{
    for(const auto& [batch, seqLenQ, seqLenKv, blockSize] : std::vector<Shape>{
            {1, 1, 1024, 16}, // decode, one sequence
            {3, 7, 512, 16}, // prefill, odd Sq
            {64, 1, 8192, 64}, // decode, many sequences
            {300, 1, 16, 16}, // batch + 1 longer than the block table
            {128, 1, 65536, 16}, // 524288 entries: the grid is capped and strides twice
            {2, 4096, 4096, 128}, // prefill, large Sq
        })
    {
        SCOPED_TRACE(::testing::Message() << "batch " << batch << " Sq " << seqLenQ << " Skv "
                                          << seqLenKv << " block " << blockSize);
        const auto layout = unifiedAttentionWorkspaceLayout(batch, seqLenKv, blockSize);
        const auto image = unifiedAttentionWorkspaceImage(batch, seqLenQ, seqLenKv, blockSize);
        const auto fill = unifiedAttentionIdentityFill(batch, seqLenQ, seqLenKv, blockSize);
        ASSERT_TRUE(layout.has_value() && image.has_value() && fill.has_value());
        EXPECT_GE(fill->gridX, 1U);
        EXPECT_LE(fill->gridX, UNIFIED_ATTENTION_IDENTITY_MAX_BLOCKS);
        EXPECT_EQ(writtenOnHost(*layout, *fill), *image);
    }
}

TEST(TestUnifiedAttentionIdentityMetadata, GridCoversTheLongestArrayUpToTheCap)
{
    // 4 * 64 = 256 entries and 5 offsets: one block.
    EXPECT_EQ(unifiedAttentionIdentityFill(4, 1, 1024, 16)->gridX, 1U);
    // 257 entries need a second block.
    EXPECT_EQ(unifiedAttentionIdentityFill(257, 1, 16, 16)->gridX, 2U);
    // batch + 1 = 1001 offsets outrun 1000 entries: four blocks.
    EXPECT_EQ(unifiedAttentionIdentityFill(1000, 1, 16, 16)->gridX, 4U);
    EXPECT_EQ(unifiedAttentionIdentityFill(128, 1, 65536, 16)->gridX,
              UNIFIED_ATTENTION_IDENTITY_MAX_BLOCKS);
}

/// The fill refuses every graph the reference refuses. The reference checks before it
/// allocates, so a refused graph costs nothing to ask it about.
TEST(TestUnifiedAttentionIdentityMetadata, RefusesExactlyWhatTheReferenceRefuses)
{
    for(const auto& [batch, seqLenQ, seqLenKv, blockSize] : std::vector<Shape>{
            {0, 1, 1024, 16}, // no batch
            {2, 0, 1024, 16}, // no query
            {2, 1, 0, 16}, // no keys
            {2, 1, 1000, 16}, // a partial block
            {2, 1, 1024, 0}, // no block
            {65536, 32768, 64, 16}, // batch * Sq = 2^31
            {32768, 1, 1 << 20, 16}, // 2^31 block-table entries
        })
    {
        SCOPED_TRACE(::testing::Message() << "batch " << batch << " Sq " << seqLenQ << " Skv "
                                          << seqLenKv << " block " << blockSize);
        EXPECT_FALSE(
            unifiedAttentionWorkspaceImage(batch, seqLenQ, seqLenKv, blockSize).has_value());
        EXPECT_FALSE(unifiedAttentionIdentityFill(batch, seqLenQ, seqLenKv, blockSize).has_value());
    }
}

/// One step inside each int32 bound the fill is still served (the reference's image would
/// be gigabytes there, so the layout stands in for it).
TEST(TestUnifiedAttentionIdentityMetadata, ServesUpToTheInt32Bounds)
{
    // batch * Sq = 2^31 - 32768.
    const auto rows = unifiedAttentionIdentityFill(65535, 32768, 64, 16);
    ASSERT_TRUE(rows.has_value());
    EXPECT_EQ(rows->blockTableEntries, 65535 * 4);
    // 2^31 - 65536 block-table entries.
    const auto entries = unifiedAttentionIdentityFill(32767, 1, 1 << 20, 16);
    ASSERT_TRUE(entries.has_value());
    EXPECT_EQ(entries->blockTableEntries, 32767 * 65536);
    EXPECT_EQ(entries->gridX, UNIFIED_ATTENTION_IDENTITY_MAX_BLOCKS);
    ASSERT_TRUE(unifiedAttentionWorkspaceLayout(32767, 1 << 20, 16).has_value());
}

TEST(TestUnifiedAttentionIdentityMetadata, LengthsFillWritesNoBlockTable)
{
    const auto fill = unifiedAttentionLengthsFill(5, 1, 2048);
    ASSERT_TRUE(fill.has_value());
    EXPECT_EQ(fill->blockTableEntries, 0);
    EXPECT_EQ(fill->gridX, 1U);

    // A null block table is skipped; the lengths are what gfx942 3D's seqused_k and
    // cu_seqlens_q hold.
    std::vector<int> seqLens(5, -1);
    std::vector<int> queryStartLen(6, -1);
    identity_kernel_on_host::runFill(*fill, nullptr, seqLens.data(), queryStartLen.data());
    EXPECT_EQ(seqLens, (std::vector<int>{2048, 2048, 2048, 2048, 2048}));
    EXPECT_EQ(queryStartLen, (std::vector<int>{0, 1, 2, 3, 4, 5}));

    EXPECT_FALSE(unifiedAttentionLengthsFill(0, 1, 2048).has_value());
    EXPECT_FALSE(unifiedAttentionLengthsFill(5, 0, 2048).has_value());
    EXPECT_FALSE(unifiedAttentionLengthsFill(5, 1, 0).has_value());
    EXPECT_FALSE(unifiedAttentionLengthsFill(5, 1, int64_t{1} << 31).has_value());
    EXPECT_FALSE(unifiedAttentionLengthsFill(int64_t{1} << 31, 1, 2048).has_value());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
