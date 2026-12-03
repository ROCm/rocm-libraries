// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "MetadataFillTestSupport.hpp"
#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"
#include "engines/kernel_ingestor_engine/helpers/UnifiedAttentionMetadataSections.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified3DGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"

/**
 * @file TestMetadataFillSections.cpp
 * @brief The fill kernel's sections against the images the engines used to copy from the host.
 *
 * Each case expands the sections the way the kernel does (expandSections) and compares them
 * with the real builder's bytes, so a section that is mis-sized, mis-placed or mis-stepped
 * shows up as a byte difference. Only bytes a section covers are compared, plus that the image
 * holds nothing else: the fill does not write the padding between arrays, and the attention
 * kernels never read it. No device, no compile, no launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

int32_t entry(const std::vector<unsigned char>& bytes, std::size_t offset, std::size_t index)
{
    int32_t value = 0;
    std::memcpy(&value, bytes.data() + offset + index * sizeof(int32_t), sizeof(value));
    return value;
}

struct Gfx942Case
{
    int64_t batch;
    int64_t hq;
    int64_t numSegments;
    int64_t headSize;
    int64_t seqLenKv;
};

/// B = 1 (two cu_seqlens_q entries), a small batch, and the batch just past the old arange's
/// 256-entry minimum block (B + 1 = 258 entries), where the host buffer had to grow.
constexpr std::array GFX942_CASES = {Gfx942Case{1, 8, 4, 64, 16},
                                     Gfx942Case{3, 1, 3, 64, 100},
                                     Gfx942Case{32, 8, 16, 128, 4096},
                                     Gfx942Case{255, 2, 2, 64, 33},
                                     Gfx942Case{256, 2, 2, 64, 1},
                                     Gfx942Case{257, 2, 2, 64, 8192},
                                     Gfx942Case{1024, 2, 2, 64, 1 << 20}};

struct IdentityCase
{
    int64_t batch;
    int64_t blocksPerSeq;
    int64_t blockSize;
    int64_t seqLenQ;
};

constexpr std::array IDENTITY_CASES = {IdentityCase{1, 1, 16, 1},
                                       IdentityCase{1, 3, 32, 5},
                                       IdentityCase{1, 100, 16, 2},
                                       IdentityCase{2, 64, 64, 128},
                                       IdentityCase{7, 5, 16, 1},
                                       IdentityCase{256, 2, 32, 3},
                                       IdentityCase{257, 3, 16, 1},
                                       IdentityCase{257, 64, 64, 1},
                                       // 1,100,000 block-table entries, past 2^20: the longest
                                       // section, which decides the grid.
                                       IdentityCase{1100, 1000, 16, 1}};

} // namespace

// B = 3, Hq = 1, nseg = 3, D = 64: the layout of Gfx942AttentionUnified3dGeometry's worked
// example, seqused_k 12 bytes at 2816 and cu_seqlens_q 16 bytes at 3072, total 3328. With a
// key length of 100 the arrays are {100, 100, 100} and {0, 1, 2, 3}, written out by hand.
TEST(TestMetadataFillSections, Gfx942Unified3dWorkedExample)
{
    const auto ws = gfx942AttentionUnified3dWorkspace(3, 1, 3, 64);
    const auto sections = gfx942Unified3dMetadataSections(ws, 3, 100);
    const auto plan = makeMetadataFillPlan(sections.data(), sections.size());

    ASSERT_EQ(plan.n, 2);
    EXPECT_EQ(plan.s[0].offsetBytes, 2816u);
    EXPECT_EQ(plan.s[0].count, 3);
    EXPECT_EQ(plan.s[0].start, 100);
    EXPECT_EQ(plan.s[0].step, 0);
    EXPECT_EQ(plan.s[1].offsetBytes, 3072u);
    EXPECT_EQ(plan.s[1].count, 4);
    EXPECT_EQ(plan.s[1].start, 0);
    EXPECT_EQ(plan.s[1].step, 1);

    const auto bytes = expandSections(plan, static_cast<std::size_t>(ws.totalBytes));
    for(std::size_t i = 0; i < 3; ++i)
    {
        EXPECT_EQ(entry(bytes, 2816, i), 100) << "seqused_k[" << i << "]";
    }
    for(std::size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(entry(bytes, 3072, i), static_cast<int32_t>(i)) << "cu_seqlens_q[" << i << "]";
    }
}

// U1: the gfx942 3D sections against what launch() used to do, built from the real pieces: a
// 32-bit memset of the key length and a prefix of Gfx942GrowOnlyArange.
TEST(TestMetadataFillSections, Gfx942Unified3dMatchesTheOldMemsetAndCopy)
{
    for(const auto& c : GFX942_CASES)
    {
        SCOPED_TRACE("batch " + std::to_string(c.batch) + ", seqLenKv "
                     + std::to_string(c.seqLenKv));
        const auto ws = gfx942AttentionUnified3dWorkspace(c.batch, c.hq, c.numSegments, c.headSize);
        const auto sections = gfx942Unified3dMetadataSections(ws, c.batch, c.seqLenKv);
        const auto plan = makeMetadataFillPlan(sections.data(), sections.size());

        const auto image = gfx942Unified3dOldImage(ws, c.batch, c.seqLenKv);
        const auto expanded = expandSections(plan, image.size());
        EXPECT_TRUE(sectionBytesMatchImage(plan, expanded, image));
    }
}

// The scratch the attention kernels write is not the fill's to touch: no section may reach
// into segm_output, segm_max or segm_expsum, which end at seqused_k's offset.
TEST(TestMetadataFillSections, Gfx942Unified3dSectionsStayInsideTheirOwnRegions)
{
    for(const auto& c : GFX942_CASES)
    {
        SCOPED_TRACE("batch " + std::to_string(c.batch));
        const auto ws = gfx942AttentionUnified3dWorkspace(c.batch, c.hq, c.numSegments, c.headSize);
        const auto sections = gfx942Unified3dMetadataSections(ws, c.batch, c.seqLenKv);

        const auto sequsedEnd
            = sections[0].offsetBytes + static_cast<std::size_t>(sections[0].count) * 4;
        const auto cuEnd
            = sections[1].offsetBytes + static_cast<std::size_t>(sections[1].count) * 4;
        // seqused_k starts past the END of segm_expsum, which is rows * 4 bytes long.
        const auto rows = static_cast<std::size_t>(c.batch * c.hq * c.numSegments);
        EXPECT_GE(sections[0].offsetBytes,
                  static_cast<std::size_t>(ws.segmExpsum) + rows * sizeof(float));
        EXPECT_LE(sequsedEnd, sections[1].offsetBytes);
        EXPECT_LE(cuEnd, static_cast<std::size_t>(ws.totalBytes));
    }
}

TEST(TestMetadataFillSections, Gfx942Unified3dRefusesValuesPastInt32)
{
    const auto ws = gfx942AttentionUnified3dWorkspace(2, 1, 1, 64);
    constexpr int64_t PAST_INT32 = int64_t{std::numeric_limits<int32_t>::max()} + 1;

    EXPECT_THROW(static_cast<void>(gfx942Unified3dMetadataSections(ws, 2, PAST_INT32)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    // batch + 1 is the cu_seqlens_q entry count.
    EXPECT_THROW(static_cast<void>(
                     gfx942Unified3dMetadataSections(ws, std::numeric_limits<int32_t>::max(), 16)),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_NO_THROW(static_cast<void>(gfx942Unified3dMetadataSections(
        ws, std::numeric_limits<int32_t>::max() - 1, std::numeric_limits<int32_t>::max())));
}

// U1 for the other three engines, whose images this fill will replace in a later change. The
// identity image is the one the gfx942 and gfx950 2D engines and the gfx950 3D engine copy:
//   block_tables[b][j] = b * blocksPerSeq + j, seq_lens[b] = Skv, query_start_len[b] = b * Sq.
TEST(TestMetadataFillSections, IdentityImageMatchesUnifiedAttentionWorkspaceImage)
{
    for(const auto& c : IDENTITY_CASES)
    {
        SCOPED_TRACE("batch " + std::to_string(c.batch) + ", blocksPerSeq "
                     + std::to_string(c.blocksPerSeq) + ", Sq " + std::to_string(c.seqLenQ));
        const int64_t seqLenKv = c.blocksPerSeq * c.blockSize;
        const auto layout = unifiedAttentionWorkspaceLayout(c.batch, seqLenKv, c.blockSize);
        ASSERT_TRUE(layout.has_value());
        const auto image
            = unifiedAttentionWorkspaceImage(c.batch, c.seqLenQ, seqLenKv, c.blockSize);
        ASSERT_TRUE(image.has_value());

        const auto sections = identityImageSections(*layout, c.batch, c.seqLenQ, seqLenKv);
        const auto plan = makeMetadataFillPlan(sections.data(), sections.size());
        EXPECT_TRUE(sectionBytesMatchImage(plan, expandSections(plan, image->size()), *image));
    }
}

// gfx950Unified3DWorkspaceImage is the 2D builder under another name today; this keeps the 3D
// engine's own entry point covered if the two ever stop being the same function.
TEST(TestMetadataFillSections, IdentityImageMatchesGfx950Unified3DWorkspaceImage)
{
    for(const auto& c : IDENTITY_CASES)
    {
        SCOPED_TRACE("batch " + std::to_string(c.batch) + ", blocksPerSeq "
                     + std::to_string(c.blocksPerSeq) + ", Sq " + std::to_string(c.seqLenQ));
        const int64_t seqLenKv = c.blocksPerSeq * c.blockSize;
        const auto layout = unifiedAttentionWorkspaceLayout(c.batch, seqLenKv, c.blockSize);
        ASSERT_TRUE(layout.has_value());
        const auto image = gfx950Unified3DWorkspaceImage(c.batch, c.seqLenQ, seqLenKv, c.blockSize);
        ASSERT_TRUE(image.has_value());

        const auto sections = identityImageSections(*layout, c.batch, c.seqLenQ, seqLenKv);
        const auto plan = makeMetadataFillPlan(sections.data(), sections.size());
        EXPECT_TRUE(sectionBytesMatchImage(plan, expandSections(plan, image->size()), *image));
    }
}

// The comparison has to be able to fail: a section with the wrong step, and a section left
// out, must both be caught, or the cases above would pass on any plan.
TEST(TestMetadataFillSections, ComparisonCatchesAWrongStepAndAMissingSection)
{
    const int64_t batch = 7;
    const int64_t blocksPerSeq = 5;
    const int64_t blockSize = 16;
    const int64_t seqLenKv = blocksPerSeq * blockSize;
    const auto layout = unifiedAttentionWorkspaceLayout(batch, seqLenKv, blockSize);
    ASSERT_TRUE(layout.has_value());
    const auto image = unifiedAttentionWorkspaceImage(batch, 2, seqLenKv, blockSize);
    ASSERT_TRUE(image.has_value());

    auto wrongStep = identityImageSections(*layout, batch, 2, seqLenKv);
    wrongStep[2].step = 3;
    const auto wrongStepPlan = makeMetadataFillPlan(wrongStep.data(), wrongStep.size());
    EXPECT_FALSE(sectionBytesMatchImage(
        wrongStepPlan, expandSections(wrongStepPlan, image->size()), *image));

    const auto full = identityImageSections(*layout, batch, 2, seqLenKv);
    const auto missingPlan = makeMetadataFillPlan(full.data(), 2);
    EXPECT_FALSE(
        sectionBytesMatchImage(missingPlan, expandSections(missingPlan, image->size()), *image));
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
