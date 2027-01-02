// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"

/**
 * @file TestConvNchwTranspose.cpp
 * @brief The host side of the conv AOT engines' NCHW support (ConvNchwTranspose.hpp): the
 *        transposes each operand needs, their place in the workspace, the run-time choice
 *        of vector width, and which kernels are transposes. Host-only.
 */
namespace
{

namespace nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
namespace compilation = hip_kernel_provider::compilation;
namespace support = hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using nchw::Layout;
using nchw::Shape;
using nchw::Transpose;

const std::vector<int64_t> ALL_WIDTHS{1, 2, 4, 8};

// The "-onchw<v>-" token of an implicit-GEMM label names the NCHW store width: 1, 2, 4 or 8
// delimited by dashes. A label without the token is no NCHW-output label (0); one whose token
// does not parse (no digits, a width outside the set, no closing dash) is malformed (-1), which
// the engines refuse rather than run as an NHWC-output kernel.
TEST(TestConvNchwTranspose, AnOnchwLabelTokenNamesTheStoreWidth)
{
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16"), 0);
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-wave64"), 0);
    for(const int64_t width : {1, 2, 4, 8})
    {
        EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw" + std::to_string(width) + "-wave64"),
                  width);
    }
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw-x"), -1);
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw0-wave64"), -1);
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw3-wave64"), -1);
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw16-wave64"), -1);
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw1000000000000-wave64"), -1);
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw4"), -1);
    EXPECT_EQ(nchw::labelOutNchw("fwd-ig-fp16-onchw4x-wave64"), -1);
}

TEST(TestConvNchwTranspose, AnInputIsTransposedToNhwcAndAnOutputBackToItsOwnLayout)
{
    // [N, C, H*W] -> [N, H*W, C] for an input; the reverse for an output.
    EXPECT_EQ((nchw::Operand{Layout::NCHW, true, 2, 3, 35, 420}.transpose()),
              (Transpose{2, 3, 35}));
    EXPECT_EQ((nchw::Operand{Layout::NCHW, false, 2, 3, 35, 420}.transpose()),
              (Transpose{2, 35, 3}));
}

TEST(TestConvNchwTranspose, CopiesFollowTheConvolutionsWorkspaceEachAlignedTo256)
{
    const auto staging = nchw::stage(480,
                                     {nchw::Operand{Layout::NCHW, true, 2, 8, 9, 288},
                                      nchw::Operand{Layout::NHWC, true, 8, 8, 9, 1152},
                                      nchw::Operand{Layout::NCHW, false, 2, 8, 16, 512}});
    ASSERT_EQ(staging.operands.size(), 2U);
    EXPECT_EQ(staging.operands[0].operand, 0U);
    EXPECT_TRUE(staging.operands[0].input);
    EXPECT_EQ(staging.operands[0].offset, 512);
    EXPECT_EQ(staging.operands[0].transpose, (Transpose{2, 8, 9}));
    EXPECT_EQ(staging.operands[1].operand, 2U);
    EXPECT_FALSE(staging.operands[1].input);
    // 512 + 288 = 800, rounded up to 1024.
    EXPECT_EQ(staging.operands[1].offset, 1024);
    EXPECT_EQ(staging.operands[1].transpose, (Transpose{2, 16, 8}));
    EXPECT_EQ(staging.workspaceBytes, 1024 + 512);
    EXPECT_EQ(staging.find(1), nullptr);
    ASSERT_NE(staging.find(2), nullptr);
    EXPECT_EQ(staging.find(2)->offset, 1024);

    // All NHWC: nothing staged, the convolution's own workspace only.
    const auto none = nchw::stage(480,
                                  {nchw::Operand{Layout::NHWC, true, 2, 8, 9, 288},
                                   nchw::Operand{Layout::NHWC, true, 8, 8, 9, 1152},
                                   nchw::Operand{Layout::NHWC, false, 2, 8, 16, 512}});
    EXPECT_TRUE(none.operands.empty());
    EXPECT_EQ(none.workspaceBytes, 480);
}

TEST(TestConvNchwTranspose, AWorkspaceOverAGraphTensorIsRefusedBeforeAnyTranspose)
{
    // An NCHW input X at 0x10000 and the workspace its NHWC copy goes into: the engines
    // check the graph's own pointers (launch()), not the copies, so a workspace that
    // starts inside X is refused before the input transpose overwrites X unread.
    namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
    const auto staging = nchw::stage(480,
                                     {nchw::Operand{Layout::NCHW, true, 2, 8, 9, 288},
                                      nchw::Operand{Layout::NHWC, true, 8, 8, 9, 1152},
                                      nchw::Operand{Layout::NHWC, false, 2, 8, 16, 512}});
    const std::array<uintptr_t, 3> tensors{0x10000, 0x20000, 0x30000};
    const std::array<int64_t, 3> bytes{288, 1152, 512};
    const auto span = static_cast<uintptr_t>(staging.workspaceBytes);
    EXPECT_FALSE(
        conv_aot::workspaceOverlapsNoTensor(tensors, bytes, 0x10000 + 256, staging.workspaceBytes));
    // A workspace that ends where X starts, or starts where Y ends, is legal.
    EXPECT_TRUE(conv_aot::workspaceOverlapsNoTensor(
        tensors, bytes, 0x10000 - span, staging.workspaceBytes));
    EXPECT_TRUE(
        conv_aot::workspaceOverlapsNoTensor(tensors, bytes, 0x30000 + 512, staging.workspaceBytes));
    // The copy region past the convolution's own workspace is checked too: one byte of it
    // over W is enough.
    EXPECT_FALSE(conv_aot::workspaceOverlapsNoTensor(
        tensors, bytes, 0x20000 - span + 1, staging.workspaceBytes));
    // No workspace, or none needed, overlaps nothing; one past the address space, all.
    EXPECT_TRUE(conv_aot::workspaceOverlapsNoTensor(tensors, bytes, 0, staging.workspaceBytes));
    EXPECT_TRUE(conv_aot::workspaceOverlapsNoTensor(tensors, bytes, 0x10000, 0));
    EXPECT_FALSE(conv_aot::workspaceOverlapsNoTensor(
        tensors, bytes, std::numeric_limits<uintptr_t>::max() - 63, staging.workspaceBytes));
}

std::vector<nchw::Variant> allVariants()
{
    std::vector<nchw::Variant> variants;
    for(const auto shape : {Shape::TILE, Shape::NARROW_COLS, Shape::NARROW_ROWS})
    {
        for(const int64_t width : ALL_WIDTHS)
        {
            variants.push_back({shape, width});
        }
    }
    return variants;
}

std::vector<nchw::Variant> tiles(const std::vector<int64_t>& widths)
{
    std::vector<nchw::Variant> variants;
    variants.reserve(widths.size());
    for(const auto width : widths)
    {
        variants.push_back({Shape::TILE, width});
    }
    return variants;
}

TEST(TestConvNchwTranspose, TheWidestTileDividingRowsAndColsServesLargeExtents)
{
    const auto all = allVariants();
    EXPECT_EQ(nchw::selectVariant({2, 64, 196}, all), (nchw::Variant{Shape::TILE, 4}));
    EXPECT_EQ(nchw::selectVariant({2, 3136, 64}, all), (nchw::Variant{Shape::TILE, 8}));
    EXPECT_EQ(nchw::selectVariant({2, 210, 640}, all), (nchw::Variant{Shape::TILE, 2}));
    // A scalar tile over two long extents: no narrow shape admits either.
    EXPECT_EQ(nchw::selectVariant({2, 1225, 1225}, all), (nchw::Variant{Shape::TILE, 1}));
    // Only what the engine ships is chosen.
    EXPECT_EQ(nchw::selectVariant({2, 3136, 640}, tiles({1, 2})), (nchw::Variant{Shape::TILE, 2}));
    EXPECT_EQ(nchw::selectVariant({2, 63, 3136}, tiles({4, 8})), std::nullopt);
    EXPECT_EQ(nchw::selectVariant({2, 64, 3136}, {}), std::nullopt);
}

TEST(TestConvNchwTranspose, ANarrowShapeReplacesATileTheSmallExtentHoldsBack)
{
    const auto all = allVariants();
    // A 3x3 filter KCYX -> KYXC: 9 columns force a tile to width 1, the narrow shape
    // vectorizes along C.
    EXPECT_EQ(nchw::selectVariant({640, 1280, 9}, all), (nchw::Variant{Shape::NARROW_COLS, 8}));
    // Three image channels: a tile would run 3 of its 64 rows.
    EXPECT_EQ(nchw::selectVariant({128, 3, 65536}, all), (nchw::Variant{Shape::NARROW_ROWS, 8}));
    EXPECT_EQ(nchw::selectVariant({128, 65536, 3}, all), (nchw::Variant{Shape::NARROW_COLS, 8}));
    // A scalar tile and a small extent of at most 48: narrow, at the long extent's width.
    EXPECT_EQ(nchw::selectVariant({128, 21609, 32}, all), (nchw::Variant{Shape::NARROW_COLS, 1}));
    // ... but not past 48, nor when the tile is not scalar and no wider.
    EXPECT_EQ(nchw::selectVariant({16, 21609, 64}, all), (nchw::Variant{Shape::TILE, 1}));
    EXPECT_EQ(nchw::selectVariant({128, 16, 16384}, all), (nchw::Variant{Shape::TILE, 8}));
    // Both extents small: along the smaller one.
    EXPECT_EQ(nchw::selectVariant({24, 9, 3}, all), (nchw::Variant{Shape::NARROW_COLS, 1}));
    EXPECT_EQ(nchw::selectVariant({24, 3, 9}, all), (nchw::Variant{Shape::NARROW_ROWS, 1}));
    // Without narrow kernels, the tile.
    EXPECT_EQ(nchw::selectVariant({640, 1280, 9}, tiles(ALL_WIDTHS)),
              (nchw::Variant{Shape::TILE, 1}));
}

TEST(TestConvNchwTranspose, AVariantServesTheExtentsItsShapeAdmitsAndItsWidthDivides)
{
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    EXPECT_TRUE(nchw::variantServes({Shape::TILE, 1}, {1, 1, 1}));
    EXPECT_TRUE(nchw::variantServes({Shape::TILE, 1}, {I32_MAX, 1, 1}));
    EXPECT_FALSE(nchw::variantServes({Shape::TILE, 1}, {I32_MAX + 1, 1, 1}));
    EXPECT_FALSE(nchw::variantServes({Shape::TILE, 1}, {1, I32_MAX + 1, 1}));
    EXPECT_FALSE(nchw::variantServes({Shape::TILE, 1}, {1, 1, 0}));
    EXPECT_FALSE(nchw::variantServes({Shape::TILE, 0}, {1, 1, 1}));
    EXPECT_FALSE(nchw::variantServes({Shape::TILE, 8}, {1, 64, 9}));
    // A narrow shape vectorizes along its long extent only, up to NARROW_MAX small lines.
    EXPECT_TRUE(nchw::variantServes({Shape::NARROW_COLS, 8}, {1, 64, 9}));
    EXPECT_TRUE(nchw::variantServes({Shape::NARROW_COLS, 8}, {1, 64, 128}));
    EXPECT_FALSE(nchw::variantServes({Shape::NARROW_COLS, 1}, {1, 64, 129}));
    EXPECT_FALSE(nchw::variantServes({Shape::NARROW_COLS, 8}, {1, 60, 9}));
    EXPECT_TRUE(nchw::variantServes({Shape::NARROW_ROWS, 8}, {1, 9, 64}));
    EXPECT_FALSE(nchw::variantServes({Shape::NARROW_ROWS, 1}, {1, 129, 64}));
    // The grid: tiles of rows times tiles of cols, or spans of the long extent.
    EXPECT_EQ(nchw::gridBlocks(Shape::TILE, {1, 65, 130}), 2 * 3);
    // narrowSpan(9) = 8192 / 9 rounded down to 64: 896 rows a block.
    EXPECT_EQ(nchw::gridBlocks(Shape::NARROW_COLS, {1, 1280, 9}), 2);
    EXPECT_EQ(nchw::gridBlocks(Shape::NARROW_ROWS, {1, 3, 65536}), 65536 / 2688 + 1);
}

KernelDefinition
    transposeKernel(int64_t width, int64_t waveSize = 64, const std::string& pipeline = "tile")
{
    KernelDefinition kernel;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.metadata["direct_variant"] = std::string("nchw_transpose");
    kernel.metadata["pipeline"] = pipeline;
    kernel.metadata["vector_size_a"] = width;
    kernel.metadata["wave_size"] = waveSize;
    return kernel;
}

TEST(TestConvNchwTranspose, ATransposeKernelIsKnownByItsVariantShapeWidthAndWaveSize)
{
    for(const int64_t width : ALL_WIDTHS)
    {
        EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(width), 64),
                  (nchw::Variant{Shape::TILE, width}));
    }
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(4, 64, "narrow_cols"), 64),
              (nchw::Variant{Shape::NARROW_COLS, 4}));
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(2, 64, "narrow_rows"), 64),
              (nchw::Variant{Shape::NARROW_ROWS, 2}));
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(8, 64, "direct"), 64), std::nullopt);
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(16), 64), std::nullopt);
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(3), 64), std::nullopt);
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(8, 32), 64), std::nullopt);
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(8, 32), 32),
              (nchw::Variant{Shape::TILE, 8}));
    auto other = transposeKernel(8);
    other.metadata["direct_variant"] = std::string("table_upload");
    EXPECT_EQ(nchw::transposeVariantOf(other, 64), std::nullopt);
    auto source = transposeKernel(8);
    source.source.kind = KernelSourceKind::EMBEDDED_SOURCE;
    EXPECT_EQ(nchw::transposeVariantOf(source, 64), std::nullopt);
}

std::vector<nchw::Variant> withTileU(std::vector<nchw::Variant> variants)
{
    variants.push_back({nchw::SHAPE_TILE_U, 8});
    variants.push_back({nchw::SHAPE_TILE_U_TALL, 8});
    return variants;
}

TEST(TestConvNchwTranspose, ASixteenByteTileReplacesAScalarOrTwoWideTileWhenShipped)
{
    const auto all = withTileU(allVariants());
    const nchw::Variant square{nchw::SHAPE_TILE_U, 8};
    const nchw::Variant tall{nchw::SHAPE_TILE_U_TALL, 8};
    // Any extents: partial slots run element by element.
    EXPECT_TRUE(nchw::variantServes(square, {2, 1225, 1225}));
    EXPECT_TRUE(nchw::variantServes(tall, {1, 3, 5}));
    // A scalar tile: the square 16-byte tile while the tall one's grid stays narrow
    // (5 x 20 tiles x 2 images < 2048 workgroups) ...
    EXPECT_EQ(nchw::selectVariant({2, 1225, 1225}, all), square);
    // ... the tall one on unaligned output lines once its grid is wide ...
    EXPECT_EQ(nchw::selectVariant({64, 1225, 1225}, all), tall);
    // ... and the square one again when the output lines are 16-byte aligned.
    EXPECT_EQ(nchw::selectVariant({64, 1224, 1225}, all), square);
    // A 2-wide tile too, a 4-wide one not.
    EXPECT_EQ(nchw::selectVariant({2, 210, 640}, all), square);
    EXPECT_EQ(nchw::selectVariant({2, 64, 196}, all), (nchw::Variant{Shape::TILE, 4}));
    // A narrow shape still wins where it replaces the tile.
    EXPECT_EQ(nchw::selectVariant({640, 1280, 9}, all), (nchw::Variant{Shape::NARROW_COLS, 8}));
    // An engine without the 16-byte tiles keeps its scalar tile.
    EXPECT_EQ(nchw::selectVariant({64, 1225, 1225}, allVariants()),
              (nchw::Variant{Shape::TILE, 1}));
    // The tall tile covers 256 rows by 64 columns.
    EXPECT_EQ(nchw::gridBlocks(nchw::SHAPE_TILE_U_TALL, {1, 1225, 1225}), 5 * 20);
    EXPECT_EQ(nchw::gridBlocks(nchw::SHAPE_TILE_U, {1, 1225, 1225}), 20 * 20);
}

TEST(TestConvNchwTranspose, APrepPlanMergesTheInputTransposesAZeroFillAndATable)
{
    const auto staging = nchw::stage(0,
                                     {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                      nchw::Operand{Layout::NCHW, true, 64, 64, 9, 73728},
                                      nchw::Operand{Layout::NCHW, false, 2, 64, 196, 50176}});
    const std::vector<nchw::Variant> variants{{Shape::TILE, 4}, {Shape::NARROW_COLS, 8}};
    const auto plan = nchw::planPrep(staging, variants, 0, {});
    ASSERT_TRUE(plan);
    // The two inputs (the output's transpose runs after the convolution): 4 tiles x 2
    // images, then one 896-row span x 64 filters.
    ASSERT_EQ(plan->transposes.size(), 2U);
    EXPECT_EQ(plan->blocks, 8 + 64);
    EXPECT_EQ(plan->args.tasks[0].kind, static_cast<int32_t>(nchw::prep::Kind::TRANSPOSE));
    EXPECT_EQ(plan->args.tasks[0].variant, 4);
    EXPECT_EQ(plan->args.tasks[0].blockEnd, 8);
    EXPECT_EQ(plan->args.tasks[1].variant, 1 * 16 + 8);
    EXPECT_EQ(plan->args.tasks[1].blockEnd, 72);
    EXPECT_EQ(plan->zeroTask, -1);
    EXPECT_EQ(plan->tableTask, -1);
    EXPECT_EQ(plan->args.tasks[2].kind, static_cast<int32_t>(nchw::prep::Kind::NONE));

    // One input and a zero fill of 1000 bytes (62 16-byte units and 8 trailing bytes).
    const auto one = nchw::stage(0, {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176}});
    const auto zero = nchw::planPrep(one, {{Shape::TILE, 4}}, 1000, {});
    ASSERT_TRUE(zero);
    EXPECT_EQ(zero->zeroTask, 1);
    EXPECT_EQ(zero->args.tasks[1].kind, static_cast<int32_t>(nchw::prep::Kind::ZERO));
    EXPECT_EQ(zero->args.tasks[1].rows, 62);
    EXPECT_EQ(zero->args.tasks[1].cols, 8);
    EXPECT_EQ(zero->blocks, 8 + 1);

    // A table rides in the argument block.
    const std::vector<int32_t> table{7, 8, 9};
    const auto withTable = nchw::planPrep(one, {{Shape::TILE, 4}}, 1000, table);
    ASSERT_TRUE(withTable);
    EXPECT_EQ(withTable->tableTask, 2);
    EXPECT_EQ(withTable->args.tasks[2].rows, 3);
    EXPECT_EQ(withTable->args.words[2], 9);

    // The tall 16-byte tile is no task shape: the square one instead.
    const auto tall
        = nchw::planPrep(staging, {{nchw::SHAPE_TILE_U_TALL, 8}, {Shape::TILE, 1}}, 0, {});
    ASSERT_TRUE(tall);
    EXPECT_EQ(tall->args.tasks[0].variant, static_cast<int32_t>(nchw::SHAPE_TILE_U) * 16 + 8);

    // Nothing to merge, or a table past the argument block: the separate launches stay.
    EXPECT_EQ(nchw::planPrep(one, {{Shape::TILE, 4}}, 0, {}), std::nullopt);
    EXPECT_EQ(nchw::planPrep(nchw::Staging{}, {}, 1000, {}), std::nullopt);
    EXPECT_EQ(nchw::planPrep(
                  one, {{Shape::TILE, 4}}, 0, std::vector<int32_t>(nchw::prep::TABLE_WORDS + 1, 0)),
              std::nullopt);
}

// A dgrad filter staged flipped (FLIP_SWAP): KCYX (variant 0) or KYXC (variant 1) into the
// forward filter over dY, on its own workgroup range (no blocksX or zcount).
TEST(TestConvNchwTranspose, APrepPlanFlipsAFilterAsItsOwnTask)
{
    // NCHW graph: dY and W (flipped, from KCYX) staged, dX an output.
    nchw::Operand filter{Layout::NCHW, true, 64, 32, 9, 36864};
    filter.flipFilter = true;
    const auto staging = nchw::stage(0,
                                     {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                      filter,
                                      nchw::Operand{Layout::NCHW, false, 2, 32, 196, 25088}});
    ASSERT_EQ(staging.operands.size(), 3U);
    EXPECT_TRUE(staging.operands[1].flip);
    EXPECT_FALSE(staging.operands[1].flipFromNhwc);
    const auto plan
        = nchw::planPrep(staging, {{Shape::TILE, 4}, {Shape::TILE, 1}, {Shape::TILE, 4}}, 0, {});
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->transposes.size(), 2U);
    EXPECT_TRUE(plan->transposes[1].flip);
    const auto& flip = plan->args.tasks[1];
    EXPECT_EQ(flip.kind, static_cast<int32_t>(nchw::prep::Kind::FLIP_SWAP));
    EXPECT_EQ(flip.variant, 0);
    EXPECT_EQ(flip.batch, 64);
    EXPECT_EQ(flip.rows, 32);
    EXPECT_EQ(flip.cols, 9);
    EXPECT_EQ(flip.blocksX, 0);
    EXPECT_EQ(flip.zcount, 0);
    // 64 * 32 * 9 elements at 8 per thread of a 256-thread block: 9 workgroups after the
    // dY transpose's 8.
    constexpr int64_t PER_BLOCK = int64_t{nchw::prep::BLOCK_THREADS} * 8;
    const int64_t flipBlocks = (int64_t{64} * 32 * 9 + PER_BLOCK - 1) / PER_BLOCK;
    EXPECT_EQ(flip.blockEnd, 8 + flipBlocks);
    EXPECT_EQ(plan->blocks, 8 + flipBlocks);

    // NHWC graph: only the filter is staged (from KYXC), variant 1, one task, one launch.
    nchw::Operand nhwcFilter{Layout::NHWC, true, 64, 32, 9, 36864};
    nhwcFilter.flipFilter = true;
    nhwcFilter.flipFromNhwc = true;
    const auto nhwc = nchw::stage(0,
                                  {nchw::Operand{Layout::NHWC, true, 2, 64, 196, 50176},
                                   nhwcFilter,
                                   nchw::Operand{Layout::NHWC, false, 2, 32, 196, 25088}});
    ASSERT_EQ(nhwc.operands.size(), 1U);
    EXPECT_EQ(nhwc.operands[0].operand, 1U);
    const auto only = nchw::planPrep(nhwc, {{Shape::TILE, 1}}, 0, {});
    ASSERT_TRUE(only);
    EXPECT_EQ(only->args.tasks[0].kind, static_cast<int32_t>(nchw::prep::Kind::FLIP_SWAP));
    EXPECT_EQ(only->args.tasks[0].variant, 1);
    EXPECT_EQ(only->blocks, flipBlocks);
    EXPECT_EQ(only->args.tasks[1].kind, static_cast<int32_t>(nchw::prep::Kind::NONE));

    // A lone NCHW flip (no other task) is not an NHWC graph's flip: nothing to merge.
    const auto lone
        = nchw::stage(0, {nchw::Operand{Layout::NHWC, true, 2, 64, 196, 50176}, filter});
    EXPECT_EQ(nchw::planPrep(lone, {{Shape::TILE, 1}}, 0, {}), std::nullopt);
    // An empty filter is refused.
    nchw::Operand empty = filter;
    empty.outer = 0;
    const auto none = nchw::stage(0,
                                  {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                   empty,
                                   nchw::Operand{Layout::NCHW, false, 2, 32, 196, 25088}});
    EXPECT_EQ(nchw::planPrep(none, {{Shape::TILE, 4}, {Shape::TILE, 1}, {Shape::TILE, 4}}, 0, {}),
              std::nullopt);
}

// A split-C fold into a staged dX runs as the tail when its workspace holds whole slabs.
TEST(TestConvNchwTranspose, ASplitFoldIntoAStagedOutputIsATailSource)
{
    const auto staging = nchw::stage(0,
                                     {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                      nchw::Operand{Layout::NHWC, true, 64, 32, 9, 36864},
                                      nchw::Operand{Layout::NCHW, false, 2, 32, 196, 25088}});
    const int64_t elems = int64_t{2} * 32 * 196;
    const auto source = nchw::splitFoldTailSource(staging, 4 * elems * 4, true);
    ASSERT_TRUE(source);
    EXPECT_EQ(source->slabs, 4);
    EXPECT_EQ(source->slabStride, elems);
    EXPECT_EQ(source->perGroup, std::numeric_limits<int32_t>::max());
    EXPECT_EQ(source->groupStride, 0);
    EXPECT_EQ(source->batchStride, 32 * 196);
    EXPECT_TRUE(source->bf16);
    EXPECT_TRUE(nchw::planTail(staging, *source));
    // Partial slabs, no slab, or an NHWC dX (no staged output): the fold and transpose stay.
    EXPECT_EQ(nchw::splitFoldTailSource(staging, 4 * elems * 4 + 4, false), std::nullopt);
    EXPECT_EQ(nchw::splitFoldTailSource(staging, 0, false), std::nullopt);
    const auto nhwcOut = nchw::stage(0,
                                     {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                      nchw::Operand{Layout::NHWC, true, 64, 32, 9, 36864},
                                      nchw::Operand{Layout::NHWC, false, 2, 32, 196, 25088}});
    EXPECT_EQ(nchw::splitFoldTailSource(nhwcOut, 4 * elems * 4, false), std::nullopt);
}

TEST(TestConvNchwTranspose, APrepKernelIsFiledBesideTheTransposesAndIsNoTransposeShape)
{
    KernelDefinition kernel;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = "test_conv_nchw_prep.kpack";
    kernel.metadata["direct_variant"] = std::string("nchw_transpose");
    kernel.metadata["pipeline"] = std::string("prep");
    kernel.metadata["vector_size_a"] = int64_t{8};
    kernel.metadata["wave_size"] = int64_t{64};
    kernel.kernelId[0] = 0x61;
    EXPECT_TRUE(nchw::isPrepKernel(kernel, 64));
    EXPECT_FALSE(nchw::isPrepKernel(kernel, 32));
    EXPECT_EQ(nchw::transposeVariantOf(kernel, 64), std::nullopt);
    const auto owner = std::make_shared<int>(0);
    EXPECT_TRUE(nchw::fileTranspose("test:Prep", 64, kernel, owner));
    EXPECT_TRUE(nchw::prepRegistry().find(nchw::BundleKey{"test:Prep", nchw::archiveOf(kernel)}));
    EXPECT_FALSE(nchw::prepRegistry().find(nchw::BundleKey{"test:Other", nchw::archiveOf(kernel)}));
    // The 16-byte tiles are transposes of their own shapes.
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(8, 64, "tile_u"), 64),
              (nchw::Variant{nchw::SHAPE_TILE_U, 8}));
    EXPECT_EQ(nchw::transposeVariantOf(transposeKernel(8, 64, "tile_u_tall"), 64),
              (nchw::Variant{nchw::SHAPE_TILE_U_TALL, 8}));
}

TEST(TestConvNchwTranspose, ATailPlanFoldsTheStagedOutputsPartialsInTiles)
{
    // Y [2, 64, 14 x 14] NCHW from its NHWC copy: 2 matrices of 196 rows x 64 cols.
    const auto staging = nchw::stage(0,
                                     {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                      nchw::Operand{Layout::NHWC, true, 64, 64, 9, 73728},
                                      nchw::Operand{Layout::NCHW, false, 2, 64, 196, 50176}});
    const int64_t elems = int64_t{2} * 196 * 64;
    const nchw::TailSource source{
        4, elems, std::numeric_limits<int32_t>::max(), 0, int64_t{196} * 64, true};
    const auto plan = nchw::planTail(staging, source);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->operand, 2U);
    // 32-row tiles, 512 elements a block: 7 x 4 tiles a matrix.
    EXPECT_EQ(plan->args.tileRows, 32);
    EXPECT_EQ(plan->args.tileCols, 16);
    EXPECT_EQ(plan->args.tilesRows, 7);
    EXPECT_EQ(plan->args.tilesCols, 4);
    EXPECT_EQ(plan->blocks, 2 * 7 * 4);
    EXPECT_EQ(plan->args.slabs, 4);
    EXPECT_EQ(plan->args.slabStride, elems);
    EXPECT_EQ(plan->args.batch, 2);
    EXPECT_EQ(plan->args.rows, 196);
    EXPECT_EQ(plan->args.cols, 64);
    EXPECT_EQ(plan->args.bf16, 1);

    // Too many partials, too large an output, or no staged output: the fold and the
    // transpose stay.
    auto many = source;
    many.slabs = nchw::TAIL_MAX_PARTIALS / elems + 1;
    EXPECT_EQ(nchw::planTail(staging, many), std::nullopt);
    const auto large = nchw::stage(
        0, {nchw::Operand{Layout::NCHW, false, 64, 256, 4096, int64_t{64} * 256 * 4096 * 2}});
    EXPECT_EQ(nchw::planTail(large, {1, 1, 1, 0, 1, false}), std::nullopt);
    const auto inputsOnly = nchw::stage(0, {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176}});
    EXPECT_EQ(nchw::planTail(inputsOnly, source), std::nullopt);
    auto noSlab = source;
    noSlab.slabs = 0;
    EXPECT_EQ(nchw::planTail(staging, noSlab), std::nullopt);
}

TEST(TestConvNchwTranspose, ATailKernelIsFiledBesideTheTransposes)
{
    KernelDefinition kernel;
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = "test_conv_nchw_tail.kpack";
    kernel.metadata["direct_variant"] = std::string("nchw_transpose");
    kernel.metadata["pipeline"] = std::string("tail");
    kernel.metadata["vector_size_a"] = int64_t{8};
    kernel.metadata["wave_size"] = int64_t{64};
    kernel.kernelId[0] = 0x71;
    EXPECT_TRUE(nchw::isTailKernel(kernel, 64));
    EXPECT_FALSE(nchw::isPrepKernel(kernel, 64));
    EXPECT_EQ(nchw::transposeVariantOf(kernel, 64), std::nullopt);
    const auto owner = std::make_shared<int>(0);
    EXPECT_TRUE(nchw::fileTranspose("test:Tail", 64, kernel, owner));
    EXPECT_TRUE(nchw::tailRegistry().find(nchw::BundleKey{"test:Tail", nchw::archiveOf(kernel)}));
    EXPECT_FALSE(nchw::prepRegistry().find(nchw::BundleKey{"test:Tail", nchw::archiveOf(kernel)}));
}

TEST(TestConvNchwTranspose, EachOperandGetsAVariantFromItsEnginesArchiveOrNone)
{
    const std::string archive = "test_conv_nchw_transpose.kpack";
    const auto staging = nchw::stage(0,
                                     {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                      nchw::Operand{Layout::NCHW, true, 64, 64, 9, 73728},
                                      nchw::Operand{Layout::NCHW, false, 2, 64, 196, 50176}});
    EXPECT_EQ(nchw::stagingVariants("test:Engine", archive, staging), std::nullopt);
    const auto owner = std::make_shared<int>(0);
    uint8_t id = 0;
    for(const auto& [width, pipeline] :
        std::vector<std::pair<int64_t, std::string>>{{1, "tile"}, {4, "tile"}, {8, "narrow_cols"}})
    {
        auto kernel = transposeKernel(width, 64, pipeline);
        kernel.source.library = archive;
        kernel.kernelId[0] = ++id;
        ASSERT_TRUE(nchw::fileTranspose("test:Engine", 64, kernel, owner));
    }
    // The other engine and another archive see none.
    EXPECT_EQ(nchw::stagingVariants("test:Other", archive, staging), std::nullopt);
    EXPECT_EQ(nchw::stagingVariants("test:Engine", "other.kpack", staging), std::nullopt);
    EXPECT_EQ(
        nchw::stagingVariants("test:Engine", archive, staging),
        (std::vector<nchw::Variant>{{Shape::TILE, 4}, {Shape::NARROW_COLS, 8}, {Shape::TILE, 4}}));
    // Nothing staged needs no transpose.
    EXPECT_EQ(nchw::stagingVariants("test:Other", archive, nchw::Staging{}),
              std::vector<nchw::Variant>{});
    // A flipped filter copy needs no transpose kernel (the merged prep makes it): a
    // placeholder, also for an engine that files none (an NHWC graph's only operand).
    nchw::Operand filter{Layout::NCHW, true, 64, 64, 9, 73728};
    filter.flipFilter = true;
    const auto flipped = nchw::stage(0,
                                     {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176},
                                      filter,
                                      nchw::Operand{Layout::NCHW, false, 2, 64, 196, 50176}});
    EXPECT_EQ(nchw::stagingVariants("test:Engine", archive, flipped),
              (std::vector<nchw::Variant>{{Shape::TILE, 4}, {Shape::TILE, 1}, {Shape::TILE, 4}}));
    EXPECT_EQ(nchw::stagingVariants("test:Other", archive, flipped), std::nullopt);
    filter.layout = Layout::NHWC;
    filter.flipFromNhwc = true;
    const auto nhwc
        = nchw::stage(0, {nchw::Operand{Layout::NHWC, true, 2, 64, 196, 50176}, filter});
    EXPECT_EQ(nchw::stagingVariants("test:Other", archive, nhwc),
              (std::vector<nchw::Variant>{{Shape::TILE, 1}}));
}

// A transpose lives as long as the prepared state that filed it: an engine loaded again
// from a rebuilt catalog files a transpose with another kernel id under the same key, and
// once the first state is released the key is not ambiguous.
TEST(TestConvNchwTranspose, AReloadedEnginesTransposeReplacesTheReleasedOne)
{
    const std::string archive = "test_conv_nchw_transpose_reload.kpack";
    auto first = transposeKernel(4);
    first.source.library = archive;
    first.kernelId[0] = 0x81;
    auto rebuilt = first;
    rebuilt.kernelId[0] = 0x82;
    const auto variant = nchw::transposeVariantOf(first, 64);
    ASSERT_TRUE(variant);
    const nchw::TransposeKey key{"test:Reload", archive, *variant};

    auto firstOwner = std::make_shared<int>(0);
    ASSERT_TRUE(nchw::fileTranspose("test:Reload", 64, first, firstOwner));
    const auto secondOwner = std::make_shared<int>(0);
    ASSERT_TRUE(nchw::fileTranspose("test:Reload", 64, rebuilt, secondOwner));
    // Both states alive: two different kernels under one key serve nothing.
    EXPECT_FALSE(nchw::transposeRegistry().find(key));
    firstOwner.reset();
    const auto found = nchw::transposeRegistry().find(key);
    ASSERT_TRUE(found);
    EXPECT_EQ(found->kernelId, rebuilt.kernelId);
}

// Preparing a plan's transposes: an operand with no transpose in the engine's archive is
// refused by name; once one is filed, the choice succeeds and preparation fails only at
// loading the code object from the (absent) archive.
TEST(TestConvNchwTranspose, PreparationRefusesAMissingTransposeAndLoadsAFiledOne)
{
    const support::GraphFixture fixture{support::buildPointwiseGraph()};
    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader{cache};
    auto kernel = transposeKernel(4);
    kernel.source.library = "test_conv_nchw_transpose_prepare.kpack";
    kernel.kernelId[0] = 0x51;
    const auto archive = nchw::archiveOf(kernel);
    const auto staging = nchw::stage(0, {nchw::Operand{Layout::NCHW, true, 2, 64, 196, 50176}});
    const auto failureOf = [&]() -> std::string {
        try
        {
            static_cast<void>(nchw::prepareTransposes(
                loader, fixture.context(), "test:Prepare", archive, staging));
        }
        catch(const std::exception& error)
        {
            return error.what();
        }
        return {};
    };
    const auto missing = failureOf();
    EXPECT_NE(missing.find("has no NCHW transpose kernel"), std::string::npos) << missing;
    const auto owner = std::make_shared<int>(0);
    ASSERT_TRUE(nchw::fileTranspose("test:Prepare", 64, kernel, owner));
    const auto loading = failureOf();
    EXPECT_FALSE(loading.empty()) << "a transpose was loaded from a missing archive";
    EXPECT_EQ(loading.find("NCHW transpose"), std::string::npos) << loading;
}

// A multi-launch (split-C) kernel ships its code in `sources`: its transposes are looked
// up in its first launch's archive, the one a single-launch kernel names in `source`.
TEST(TestConvNchwTranspose, AMultiLaunchKernelsArchiveIsItsLaunchesArchive)
{
    KernelDefinition single;
    single.source.library = "conv.kpack";
    KernelDefinition multi;
    multi.sources["conv"].library = "conv.kpack";
    multi.sources["reduce"].library = "conv.kpack";
    EXPECT_FALSE(nchw::archiveOf(single).empty());
    EXPECT_EQ(nchw::archiveOf(multi), nchw::archiveOf(single));
    EXPECT_TRUE(nchw::archiveOf(KernelDefinition{}).empty());
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
