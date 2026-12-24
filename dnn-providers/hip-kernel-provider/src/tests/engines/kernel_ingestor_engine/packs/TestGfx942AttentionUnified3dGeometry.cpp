// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dGeometry.hpp"

/**
 * @file TestGfx942AttentionUnified3dGeometry.cpp
 * @brief Pins the gfx942 unified 3D launch geometry, workspace layout and tile rule
 *        against their Python originals.
 *
 * Every expected number is read off the Python (cited per test) and written as a
 * literal; deriving one from the expression under test would assert only that the
 * expression equals itself.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

// _get_3d_pipeline: seg grid (num_seqs [decode grid], num_kv_heads, num_segments),
// reduce grid (total_q, num_query_heads, 1), block 64 for both.
TEST(TestGfx942AttentionUnified3dGeometry, GridsMatchGet3dPipeline)
{
    const auto g = gfx942AttentionUnified3dGeometry(4, 32, 8, 16);
    EXPECT_EQ(g.segment, (UnifiedAttentionLaunchGeometry{4, 8, 16, 64}));
    EXPECT_EQ(g.reduce, (UnifiedAttentionLaunchGeometry{4, 32, 1, 64}));

    const auto one = gfx942AttentionUnified3dGeometry(1, 32, 8, 64);
    EXPECT_EQ(one.segment, (UnifiedAttentionLaunchGeometry{1, 8, 64, 64}));
    EXPECT_EQ(one.reduce, (UnifiedAttentionLaunchGeometry{1, 32, 1, 64}));

    // A ratio that does not divide the 16-row q tile (3, 5, 6, 7) masks rows inside the
    // kernel; the grids still take the graph's Hkv and Hq, not padded row counts.
    const auto r3 = gfx942AttentionUnified3dGeometry(2, 24, 8, 16);
    EXPECT_EQ(r3.segment, (UnifiedAttentionLaunchGeometry{2, 8, 16, 64}));
    EXPECT_EQ(r3.reduce, (UnifiedAttentionLaunchGeometry{2, 24, 1, 64}));
    const auto r7 = gfx942AttentionUnified3dGeometry(1, 28, 4, 32);
    EXPECT_EQ(r7.segment, (UnifiedAttentionLaunchGeometry{1, 4, 32, 64}));
    EXPECT_EQ(r7.reduce, (UnifiedAttentionLaunchGeometry{1, 28, 1, 64}));
}

TEST(TestGfx942AttentionUnified3dGeometry, GridRefusesNonPositiveInputs)
{
    EXPECT_THROW(gfx942AttentionUnified3dGeometry(0, 32, 8, 16),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_THROW(gfx942AttentionUnified3dGeometry(1, 32, 8, 0),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// _attention_3d_workspace_specs + the strided seqused_k [B] / cu_seqlens_q [B+1] int32
// metadata, 256-byte aligned. B=1, Hq=32, nseg=64, D=128:
//   segm_output 1*32*64*128*4 = 1,048,576 at 0
//   segm_max    1*32*64*4     =     8,192 at 1,048,576
//   segm_expsum                     8,192 at 1,056,768
//   seqused_k   1*4                         at 1,064,960
//   cu_seqlens_q 2*4                        at 1,065,216, end 1,065,224 -> 1,065,472
TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceWorkedExample)
{
    const auto w = gfx942AttentionUnified3dWorkspace(1, 32, 64, 128);
    EXPECT_EQ(w.segmOutput, 0);
    EXPECT_EQ(w.segmMax, 1048576);
    EXPECT_EQ(w.segmExpsum, 1056768);
    EXPECT_EQ(w.sequsedK, 1064960);
    EXPECT_EQ(w.cuSeqlensQ, 1065216);
    EXPECT_EQ(w.totalBytes, 1065472);
}

// A non-dividing GQA ratio (Hq 24 over Hkv 8, ratio 3) sizes the scratch by Hq, as
// _attention_3d_workspace_specs does, not by padded q-tile rows. B=1, nseg=16, D=128:
//   segm_output 1*24*16*128*4 = 196,608 at 0
//   segm_max    1*24*16*4     =   1,536 at 196,608
//   segm_expsum                   1,536 at 198,144
//   seqused_k   1*4                       at 199,680
//   cu_seqlens_q 2*4                      at 199,936, end 199,944 -> 200,192
TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceAtANonDividingGqaRatioUsesQueryHeads)
{
    const auto w = gfx942AttentionUnified3dWorkspace(1, 24, 16, 128);
    EXPECT_EQ(w.segmOutput, 0);
    EXPECT_EQ(w.segmMax, 196608);
    EXPECT_EQ(w.segmExpsum, 198144);
    EXPECT_EQ(w.sequsedK, 199680);
    EXPECT_EQ(w.cuSeqlensQ, 199936);
    EXPECT_EQ(w.totalBytes, 200192);
}

// Unaligned scratch: B=3, Hq=1, nseg=3, D=64 -> 9 rows.
//   segm_output 9*64*4 = 2304 at 0; segm_max 36 at 2304; segm_expsum 36 at 2560;
//   seqused_k 12 at 2816; cu_seqlens_q 16 at 3072, end 3088 -> 3328.
TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceAlignsEveryRegion)
{
    const auto w = gfx942AttentionUnified3dWorkspace(3, 1, 3, 64);
    EXPECT_EQ(w.segmMax, 2304);
    EXPECT_EQ(w.segmExpsum, 2560);
    EXPECT_EQ(w.sequsedK, 2816);
    EXPECT_EQ(w.cuSeqlensQ, 3072);
    EXPECT_EQ(w.totalBytes, 3328);
}

// The cu_seqlens_q tail holds B + 1 int32, and only a B that is a multiple of 64 makes the
// extra 4 bytes cross a 256-byte boundary: at B 1 and 3 above, B and B + 1 entries round
// to the same total. B=64, Hq=1, nseg=2, D=64 -> 128 rows:
//   segm_output 128*64*4 = 32,768 at 0; segm_max 512 at 32,768; segm_expsum 512 at 33,280;
//   seqused_k 256 at 33,792; cu_seqlens_q 65*4 = 260 at 34,048, end 34,308 -> 34,560.
//   (B entries instead of B + 1 would end at 34,304, already aligned.)
TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceCountsTheCuSeqlensTail)
{
    const auto w = gfx942AttentionUnified3dWorkspace(64, 1, 2, 64);
    EXPECT_EQ(w.segmMax, 32768);
    EXPECT_EQ(w.segmExpsum, 33280);
    EXPECT_EQ(w.sequsedK, 33792);
    EXPECT_EQ(w.cuSeqlensQ, 34048);
    EXPECT_EQ(w.totalBytes, 34560);
}

// _gfx942_3d_tile_size_override: block_size // 2 iff head_size >= 128 and
// block_size >= 32, else None (one block per tile).
TEST(TestGfx942AttentionUnified3dGeometry, TileOverrideTable)
{
    struct Row
    {
        int64_t d;
        int64_t block;
        std::optional<int64_t> override;
        int64_t tile;
    };
    const std::array<Row, 9> rows = {{
        {64, 16, std::nullopt, 16},
        {64, 32, std::nullopt, 32},
        {64, 64, std::nullopt, 64},
        {128, 16, std::nullopt, 16},
        {128, 32, 16, 16},
        {128, 64, 32, 32},
        {256, 16, std::nullopt, 16},
        {256, 32, 16, 16},
        {256, 64, 32, 32},
    }};
    for(const auto& r : rows)
    {
        SCOPED_TRACE(::testing::Message() << "D=" << r.d << " block=" << r.block);
        EXPECT_EQ(gfx942TileSizeOverride(r.d, r.block), r.override);
        EXPECT_EQ(gfx942ResolvedTileSize(r.d, r.block), r.tile);
    }
}

// The kernels index segm_output [B, Hq, nseg, D], segm_max/expsum [B, Hq, nseg] and Q/O
// [B, Hq, D] with i32 element offsets, so each must have a largest offset below 2^31.
// A tensor of N elements reaches offset N - 1, so exactly 2^31 elements is the largest
// that still addresses: the boundary is on the offset, not the count. This matches
// `_check_3d_workspace_addr_width` on the Python launch path, so a shape is not served
// by one route and refused by the other.
// segm_output is the largest of the three (nseg >= 1, D >= 1), so it is the one that binds.
TEST(TestGfx942AttentionUnified3dGeometry, IndicesFitInt32AtTheExactBoundary)
{
    constexpr int64_t LAST_OK = int64_t{1} << 31;
    // Every extent is exactly 2^31 elements (offset 2^31 - 1, INT32_MAX), then one more.
    EXPECT_TRUE(gfx942Unified3dIndicesFitInt32(LAST_OK, 1, 1, 1));
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(LAST_OK + 1, 1, 1, 1));

    // segm_output: 16384 * 32 * 16 * 256 = 2^31 exactly, so it fits; one batch row more
    // is 2^31 + 2^17 and does not.
    EXPECT_TRUE(gfx942Unified3dIndicesFitInt32(16384, 32, 16, 256));
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(16385, 32, 16, 256));

    // The reachable default-path case: D256 Hq128 at B 4097 with 16 segments is
    // 2,148,007,936 elements, past 2^31 even on the offset bound; 8 segments halve it.
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(4097, 128, 16, 256));
    EXPECT_TRUE(gfx942Unified3dIndicesFitInt32(4097, 128, 8, 256));
}

TEST(TestGfx942AttentionUnified3dGeometry, IndicesFitInt32IsTotal)
{
    constexpr int64_t LARGEST = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(LARGEST, LARGEST, LARGEST, LARGEST));
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(0, 32, 16, 128));
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(4, -1, 16, 128));
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(4, 32, 0, 128));
    EXPECT_FALSE(gfx942Unified3dIndicesFitInt32(4, 32, 16, 0));
}

/// The head pairs rocKE's split-KV reduce predicate (supports_split_kv_reduce, through
/// check_head_counts) refuses: a non-positive count, or query heads that do not group evenly
/// over the KV heads. The C++ selector refuses each of them too, so no graph routes to a reduce
/// the pack could not have built.
TEST(TestGfx942AttentionUnified3dGeometry, RefusesEveryHeadPairTheReducePredicateRefuses)
{
    for(const auto& [hq, hkv] : std::vector<std::pair<int64_t, int64_t>>{
            {0, 8}, {-16, 8}, {16, 0}, {16, -8}, {-16, -8}, {12, 8}, {9, 2}, {8, 16}})
    {
        for(const int64_t headSize : {64, 128, 256})
        {
            EXPECT_FALSE(gfx942Unified3dServesShape(headSize, hq, hkv))
                << "D" << headSize << " Hq " << hq << " Hkv " << hkv;
        }
    }
}

namespace
{

/// Does the workspace function lay the shape out, or refuse it with a plugin exception?
bool workspaceAdmits(int64_t batch, int64_t hq, int64_t numSegments, int64_t headSize)
{
    try
    {
        static_cast<void>(gfx942AttentionUnified3dWorkspace(batch, hq, numSegments, headSize));
        return true;
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
    {
        return false;
    }
}

/// An independent statement of the rule: every factor positive and the product at most 2^31.
/// It divides instead of multiplying, so it shares nothing with the code under test.
bool referenceFits(std::initializer_list<int64_t> factors)
{
    constexpr int64_t LIMIT = int64_t{1} << 31;
    int64_t product = 1;
    for(const int64_t factor : factors)
    {
        if(factor <= 0 || product > LIMIT / factor)
        {
            return false;
        }
        product *= factor;
    }
    return true;
}

} // namespace

// The workspace function lays out the same segm_output the kernels index with i32 offsets,
// so it holds the same boundary as the matcher's predicate: exactly 2^31 elements lays out,
// one more is refused with a plugin exception.
// Defence in depth: on the shipped path the matcher and prepare() refuse first, so a direct
// caller of the workspace function is the one who reaches this.
TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceAdmitsTwoToThe31ElementsAndRefusesOneMore)
{
    // segm_output: 16384 * 32 * 16 * 256 = 2^31 elements.
    EXPECT_TRUE(workspaceAdmits(16384, 32, 16, 256));
    // One batch row more is 2^31 + 2^17 elements.
    EXPECT_FALSE(workspaceAdmits(16385, 32, 16, 256));
    // One element past 2^31, reached by the batch alone.
    EXPECT_FALSE(workspaceAdmits((int64_t{1} << 31) + 1, 1, 1, 1));
}

// 274177 * 67280421310721 = 2^64 + 1, which wraps to exactly 1 in 64 bits. A product taken
// without an overflow check would see one tiny scratch and lay it out; the true size is
// astronomically past the index limit.
TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceRefusesAProductThatWrapsToOne)
{
    EXPECT_FALSE(workspaceAdmits(274177, 67280421310721, 1, 1));
    EXPECT_FALSE(workspaceAdmits(1, 274177, 67280421310721, 1));
    EXPECT_FALSE(workspaceAdmits(1, 1, 274177, 67280421310721));
}

TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceRefusesNonPositiveDimensions)
{
    EXPECT_FALSE(workspaceAdmits(0, 32, 16, 128));
    EXPECT_FALSE(workspaceAdmits(-1, 32, 16, 128));
    EXPECT_FALSE(workspaceAdmits(4, 0, 16, 128));
    EXPECT_FALSE(workspaceAdmits(4, -1, 16, 128));
    EXPECT_FALSE(workspaceAdmits(4, 32, 0, 128));
    EXPECT_FALSE(workspaceAdmits(4, 32, -1, 128));
    EXPECT_FALSE(workspaceAdmits(4, 32, 16, 0));
    EXPECT_FALSE(workspaceAdmits(4, 32, 16, -1));
}

// The matcher refuses with gfx942Unified3dIndicesFitInt32 and the launch path lays out with
// gfx942AttentionUnified3dWorkspace. They must refuse exactly the same shapes, or a shape one
// accepts becomes silent corruption in the other.
TEST(TestGfx942AttentionUnified3dGeometry, WorkspaceAndMatcherPredicateRefuseTheSameShapes)
{
    struct Shape
    {
        int64_t batch;
        int64_t hq;
        int64_t numSegments;
        int64_t headSize;
    };
    constexpr std::array<Shape, 10> SHAPES{{
        {1, 1, 1, 1},
        {4, 32, 16, 128},
        {16384, 32, 16, 256}, // exactly 2^31 elements
        {16385, 32, 16, 256}, // 2^31 + 2^17
        {4097, 128, 16, 256}, // the default-path case, past the limit
        {4097, 128, 8, 256}, // half of it
        {int64_t{1} << 31, 1, 1, 1},
        {(int64_t{1} << 31) + 1, 1, 1, 1},
        {0, 32, 16, 128},
        {274177, 67280421310721, 1, 1},
    }};
    for(const auto& s : SHAPES)
    {
        SCOPED_TRACE(::testing::Message() << "batch " << s.batch << " hq " << s.hq << " nseg "
                                          << s.numSegments << " D " << s.headSize);
        EXPECT_EQ(workspaceAdmits(s.batch, s.hq, s.numSegments, s.headSize),
                  gfx942Unified3dIndicesFitInt32(s.batch, s.hq, s.numSegments, s.headSize));
    }
}

// The reference above tests segm_output, segm_max/expsum and Q/O separately; the predicate
// tests segm_output only, because it is the largest. Check the predicate against that
// independent rule over a grid, so the bound can live in one place without losing a case.
// 2^31 is among the values, to sit on both sides of the limit.
TEST(TestGfx942AttentionUnified3dGeometry, SegmOutputIsTheOnlyBoundThatBinds)
{
    constexpr std::array<int64_t, 6> VALUES{1, 7, 4097, 65536, int64_t{1} << 20, int64_t{1} << 31};
    for(const int64_t b : VALUES)
    {
        for(const int64_t hq : VALUES)
        {
            for(const int64_t n : VALUES)
            {
                for(const int64_t d : VALUES)
                {
                    const bool expected = referenceFits({b, hq, n, d}) // segm_output
                                          && referenceFits({b, hq, n}) // segm_max, segm_expsum
                                          && referenceFits({b, hq, d}); // Q, O
                    SCOPED_TRACE(::testing::Message()
                                 << "batch " << b << " hq " << hq << " nseg " << n << " D " << d);
                    EXPECT_EQ(gfx942Unified3dIndicesFitInt32(b, hq, n, d), expected);
                }
            }
        }
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
