// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/wrw/JitkcConvWrw.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvWrw.cpp
 * @brief Host-only checks of jitkc:conv_wrw (JitkcConvWrw.hpp): the split planner, the plan's
 *        workspace and its launches (main, then a wrw reduce auxiliary over dw's
 *        strides; one split: main alone, writing dw), and the engine wiring against the real conv_wrw descriptor without compiling:
 *        the kernel matcher accepts a served problem per layout class and declines each gated field
 *        one at a time (each refusal changes one field of an accepted problem), the workspace query
 *        is the plan's, and the engine ranks before the naive backward-weights floor. No device.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;
using jitkc_conv::ConvOperand;

constexpr int64_t GENERIC_TILE_CF = 128064420032; // 128 x 64 channels, 4 x 2 waves, 32 positions
constexpr int64_t GENERIC_TILE_CL = 64064220032; // 64 x 64 channels, 2 x 2 waves, 32 positions

std::optional<jitkc_conv::ConvProblem> parse(const ConvShape& shape)
{
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)));
    return jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::BACKWARD_WEIGHTS);
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    return properties;
}

/// A served 2-D problem: 32 channels in and out, 3x3 padding 1 on 12 x 12.
ConvShape servedShape(bool channelsLast, DataType dataType = DataType::HALF)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 32;
    shape.k = 32;
    shape.input = {12, 12};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.channelsLast = channelsLast;
    shape.dataType = dataType;
    return shape;
}

std::filesystem::path wrwDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory
        = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "wrw" / "kernels" / "conv_wrw";
    if(std::filesystem::is_regular_file(directory / "conv_wrw.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

/// A `jitkc` UKD of the conv_wrw descriptor (loop 8) with its reduce auxiliary, in the source tree.
hipdnn_plugin_sdk::ingestor::KernelDefinition wrwKernel(const std::string& dtype,
                                                        const std::string& atom,
                                                        int64_t layout,
                                                        int64_t tile,
                                                        int64_t taps,
                                                        int64_t flat = 0,
                                                        int64_t xcd = 0)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = "conv_wrw." + dtype + "." + atom;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_wrw.jitkcd.json";
    kernel.metadata = {
        {"dtype", dtype},
        {"loop", int64_t{8}},
        {"atom", atom},
        {"layout", layout},
        {"tile", tile},
        {"taps", taps},
        {"s", int64_t{0}},
        {"sw", int64_t{0}},
        {"dw", int64_t{0}},
        {"align", int64_t{0}},
        {"wq", int64_t{0}},
        {"win", int64_t{0}},
        {"flat", flat},
        {"pb", int64_t{0}},
        {"xcd", xcd},
        // The engine's auxiliaries (its descriptor's hipdnn.auxiliaries), relative to the source tree
        // the UKD resolves in: the shared split reduce is under common/kernels.
        {std::string(jitkc_conv::AUXILIARIES_FIELD),
         std::string(
             R"({"conv_split_reduce":)"
             R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json",)"
             R"("conv_wrw_reduce_tile":"../conv_wrw_reduce_tile/conv_wrw_reduce_tile.jitkcd.json",)"
             R"("conv_wrw_reduce_deep":"../conv_wrw_reduce_deep/conv_wrw_reduce_deep.jitkcd.json",)"
             R"("conv_wrw_reduce_accurate":)"
             R"("../conv_wrw_reduce_accurate/conv_wrw_reduce_accurate.jitkcd.json"})")}};
    kernel.originDirectory = wrwDirectory();
    kernel.treeRoot = convTreeRoot(kernel.originDirectory);
    return kernel;
}

/// A `jitkc` UKD of the conv_wrw descriptor's row ring (loop 1): filter width s at width stride sw
/// and dilation dw, `rows` ring rows.
hipdnn_plugin_sdk::ingestor::KernelDefinition ringKernel(const std::string& dtype,
                                                         const std::string& atom,
                                                         int64_t layout,
                                                         int64_t tile,
                                                         int64_t rows,
                                                         int64_t s,
                                                         int64_t sw,
                                                         int64_t dw)
{
    auto kernel = wrwKernel(dtype, atom, layout, tile, rows);
    kernel.metadata["loop"] = int64_t{1};
    kernel.metadata["s"] = s;
    kernel.metadata["sw"] = sw;
    kernel.metadata["dw"] = dw;
    return kernel;
}

/// The accuracy floor's tiles (loop 10): bk x bc threads of one (k, c) pair, bq positions a step.
constexpr int64_t ACCURATE_TILE_8 = 8008110032; // 8 x 8 channels, 32 positions
constexpr int64_t ACCURATE_TILE_16 = 16016110032; // 16 x 16 channels, 32 positions

/// A `jitkc` UKD of the conv_wrw descriptor's f32 accuracy floor (loop 10, gfx1250): f64
/// products, partials and reduce over loop 8's flattened steps, packed NCHW (layout 0) or NHWC (1).
hipdnn_plugin_sdk::ingestor::KernelDefinition
    accurateKernel(int64_t layout, int64_t tile, const std::string& dtype = "f32")
{
    auto kernel = wrwKernel(dtype, "fma", layout, tile, 1, 1);
    kernel.metadata["loop"] = int64_t{10};
    return kernel;
}

/// A `jitkc` UKD of conv_wrw_tf32 (the TF32-class sibling): conv_wrw's bf16 row ring (loop 1) or
/// small-C rows (loop 6) on an f32 graph, math "bf16x3", with the sibling's auxiliaries.
hipdnn_plugin_sdk::ingestor::KernelDefinition tf32Kernel(const std::string& atom,
                                                         int64_t layout,
                                                         int64_t tile,
                                                         int64_t rows,
                                                         int64_t s,
                                                         int64_t sw,
                                                         int64_t loop = 1)
{
    auto kernel = wrwKernel("f32", atom, layout, tile, rows);
    kernel.name = "conv_wrw_tf32.f32." + atom;
    kernel.source.sourceFile = "conv_wrw_tf32.jitkcd.json";
    kernel.metadata["math"] = std::string("bf16x3");
    kernel.metadata["loop"] = loop;
    kernel.metadata["s"] = s;
    kernel.metadata["sw"] = sw;
    kernel.metadata["dw"] = int64_t{1};
    kernel.metadata[std::string(jitkc_conv::AUXILIARIES_FIELD)] = std::string(
        R"({"conv_tf32_split":)"
        R"("../../../common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json",)"
        R"("conv_wrw_reduce_tile":"../conv_wrw_reduce_tile/conv_wrw_reduce_tile.jitkcd.json",)"
        R"("conv_wrw_reduce_deep":"../conv_wrw_reduce_deep/conv_wrw_reduce_deep.jitkcd.json"})");
    return kernel;
}

PackSymbols wrwTf32Pack()
{
    return {"jitkc:conv_wrw_tf32",
            "jitkc.conv_wrw_tf32.graph_match",
            "",
            "jitkc.conv_wrw_tf32.kernel_match",
            "jitkc.conv_wrw_tf32.score",
            "jitkc.conv_wrw_tf32.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

PackSymbols wrwPack()
{
    return {"jitkc:conv_wrw",
            "jitkc.conv_wrw.graph_match",
            "",
            "jitkc.conv_wrw.kernel_match",
            "jitkc.conv_wrw.score",
            "jitkc.conv_wrw.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

// ---------------------------------------------------------------------------
// Split planner (the original's splitsWanted)
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWrwSplits, FillsTheUnitsAndPrefersWholeRounds)
{
    // 64 blocks a split on 304 units at 2 blocks a unit: 10 wanted; 10 splits run 3 rounds for
    // 2.1 rounds of work, 9 run 2 for 1.9.
    EXPECT_EQ(jitkc_conv::wrwSplitsWanted(64, 2, 100000, 1000, 304), 9);
    // One block a split fills 304 units at 2 a unit with 608 splits.
    EXPECT_EQ(jitkc_conv::wrwSplitsWanted(1, 2, 100000, 1000, 304), 608);
}

TEST(TestJitkcConvWrwSplits, CapsByStepsTheGridAndTheWorkspace)
{
    EXPECT_EQ(jitkc_conv::wrwSplitsWanted(1, 2, 40, 1000, 304), 10); // steps / 4
    EXPECT_EQ(jitkc_conv::wrwSplitsWanted(1, 2, 3, 1000, 304), 1); // at least 1
    EXPECT_EQ(jitkc_conv::wrwSplitsWanted(1, 8, int64_t{1} << 40, 1, 1 << 20),
              jitkc_conv::WRW_MAX_SPLITS);
    // 2^26 partials of 4 bytes fill the 1 GiB cap with 4 splits.
    EXPECT_EQ(jitkc_conv::wrwSplitsWanted(1, 2, 100000, int64_t{1} << 26, 304), 4);
    // The accuracy floor's f64 partials: half as many splits fit.
    EXPECT_EQ(jitkc_conv::wrwSplitsWanted(1, 2, 100000, int64_t{1} << 26, 304, 8), 2);
}

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWrwPlan, PartialsThenTheReduceOverDwStrides)
{
    const auto problem = parse(servedShape(false));
    ASSERT_TRUE(problem.has_value());
    const auto kernel = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
    const auto shape = jitkc_conv::wrwPlanShape(*problem, kernel, 304);
    ASSERT_TRUE(shape.has_value());
    // 2 images x 12 rows x one 32-position chunk; 1 x 1 channel tiles x ceil(9 / 5) tap groups.
    EXPECT_EQ(shape->steps, 24);
    EXPECT_EQ(shape->blocksXY, 2);
    EXPECT_EQ(shape->partialElems, 9 * 32 * 32);
    EXPECT_EQ(shape->splits, 6); // steps / 4
    EXPECT_EQ(shape->stepsPerSplit, 4);

    const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
    ASSERT_EQ(plan.workspace.size(), 1u);
    EXPECT_EQ(plan.workspace[0].name, "partials");
    EXPECT_EQ(plan.workspace[0].bytes, 6 * 9 * 32 * 32 * 4);
    ASSERT_EQ(plan.launches.size(), 2u);
    const auto& main = plan.launches[0];
    EXPECT_TRUE(main.auxiliary.empty());
    // sps, the ring's tlen / tlong (0 for the generic loop), dw's strides, direct 0 (partials).
    ASSERT_EQ(main.ints.size(), 11u);
    EXPECT_EQ(main.ints[0], std::make_pair(std::string("sps"), int64_t{4}));
    EXPECT_EQ(main.ints[1], std::make_pair(std::string("tlen"), int64_t{0}));
    EXPECT_EQ(main.ints[2], std::make_pair(std::string("tlong"), int64_t{0}));
    EXPECT_EQ(main.ints[6], std::make_pair(std::string("w_s4"), int64_t{9} * 32));
    EXPECT_EQ(main.ints[10], std::make_pair(std::string("direct"), int64_t{0}));
    ASSERT_EQ(main.pointers.size(), 4u);
    EXPECT_EQ(main.pointers[2].param, "partial");
    EXPECT_EQ(main.pointers[2].region, "partials");
    EXPECT_EQ(main.pointers[3].param, "grad_w");
    EXPECT_EQ(main.pointers[3].operand, ConvOperand::W);

    // dw packed K C T R S, 9 taps, 6 splits: the tile reduce. 32 channels narrow to 16 (64 tiles,
    // short of two a unit on 304), one output channel a tile.
    const auto& reduce = plan.launches[1];
    EXPECT_EQ(reduce.auxiliary, "conv_wrw_reduce_tile");
    EXPECT_EQ(std::get<std::string>(reduce.knobs.at("dtype")), "f16");
    ASSERT_EQ(reduce.pointers.size(), 2u);
    EXPECT_EQ(reduce.pointers[0].param, "partial");
    EXPECT_EQ(reduce.pointers[0].region, "partials");
    EXPECT_EQ(reduce.pointers[1].param, "grad_w");
    EXPECT_EQ(reduce.pointers[1].operand, ConvOperand::W);
    const auto intOf = [&](const std::string& name) {
        const auto it = std::find_if(
            reduce.ints.begin(), reduce.ints.end(), [&](const auto& v) { return v.first == name; });
        return it == reduce.ints.end() ? int64_t{-1} : it->second;
    };
    EXPECT_EQ(intOf("splits"), 6);
    EXPECT_EQ(intOf("slab"), 9 * 32 * 32);
    EXPECT_EQ(intOf("taps"), 9);
    EXPECT_EQ(intOf("tileK"), 1);
    EXPECT_EQ(intOf("tileC"), 16);
    EXPECT_EQ(intOf("tilesK"), 32);
    EXPECT_EQ(intOf("tilesC"), 2);
    EXPECT_EQ(intOf("w_k"), 9 * 32);
    EXPECT_EQ(intOf("flip"), -1); // the partials already hold the reflected taps
}

TEST(TestJitkcConvWrwPlan, TileReduceTakesPackedKctrsOfSeveralTaps)
{
    // The tile reduce writes K C T R S runs: a channels-last dw (K T R S C) or a one-tap filter at the
    // same 6 splits takes the quad reduce.
    const auto kernel = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
    const auto reduceOf = [&](const ConvShape& shapeIn) {
        const auto problem = parse(shapeIn);
        EXPECT_TRUE(problem.has_value());
        const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
        return plan.launches.size() == 2 ? plan.launches[1].auxiliary : std::string();
    };
    EXPECT_EQ(reduceOf(servedShape(false)), "conv_wrw_reduce_tile");
    EXPECT_EQ(reduceOf(servedShape(true)), "conv_wrw_reduce_deep");
    auto oneTap = servedShape(false);
    oneTap.filter = {1, 1};
    oneTap.prePadding = {0, 0};
    oneTap.postPadding = {0, 0};
    EXPECT_EQ(reduceOf(oneTap), "conv_wrw_reduce_deep");
}

TEST(TestJitkcConvWrwPlan, ManySplitsIntoFewQuadsTakeTheDeepReduce)
{
    // 128 images: about 300 splits. 32 x 32 channels, 9 taps: 2304 quads (36 split-reduce blocks, a
    // ninth of 304 units) take the deep reduce at 16 quads a block (144 blocks, short of two a
    // unit); 64 x 64 channels (144 blocks of 64 quads, past a third of the units) take the quad
    // reduce at 64 quads a block (the original's k3Reduce).
    const auto kernel = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
    auto narrow = servedShape(false);
    narrow.n = 128;
    const auto problem = parse(narrow);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
    ASSERT_EQ(plan.launches.size(), 2u);
    const auto& deep = plan.launches[1];
    EXPECT_EQ(deep.auxiliary, "conv_wrw_reduce_deep");
    EXPECT_EQ(std::get<std::string>(deep.knobs.at("dtype")), "f16");
    EXPECT_EQ(std::get<int64_t>(deep.knobs.at("quads")), 16);
    const auto intOf = [&](const std::string& name) {
        const auto it = std::find_if(
            deep.ints.begin(), deep.ints.end(), [&](const auto& v) { return v.first == name; });
        return it == deep.ints.end() ? int64_t{-1} : it->second;
    };
    EXPECT_GE(intOf("splits"), 32);
    EXPECT_EQ(intOf("slab"), 9 * 32 * 32);
    EXPECT_EQ(intOf("w_sk"), 9 * 32);
    EXPECT_EQ(intOf("w_sc"), 9);
    EXPECT_EQ(intOf("w_sh"), 3);
    EXPECT_EQ(intOf("w_sw"), 1);
    EXPECT_EQ(jitkc_conv::wrwDeepReduceQuads(2304, 304), 16);
    EXPECT_EQ(jitkc_conv::wrwDeepReduceQuads(2304, 4), 64);

    auto wide = narrow;
    wide.c = 64;
    wide.k = 64;
    const auto wideProblem = parse(wide);
    ASSERT_TRUE(wideProblem.has_value());
    const auto widePlan = jitkc_conv::wrwPlan(*wideProblem, kernel, 304);
    ASSERT_EQ(widePlan.launches.size(), 2u);
    EXPECT_EQ(widePlan.launches[1].auxiliary, "conv_wrw_reduce_deep");
    EXPECT_EQ(std::get<int64_t>(widePlan.launches[1].knobs.at("quads")), 64);
}

TEST(TestJitkcConvWrwPlan, ManySplitsTakeTheQuadReduce)
{
    // 8 images: 96 steps, 24 splits (steps / 4), past the tile reduce's 8 and short of the deep
    // grid's 32: 64 quads a block by 4 split groups (the original's k3Reduce), over dw's strides.
    auto shapeIn = servedShape(false);
    shapeIn.n = 8;
    const auto problem = parse(shapeIn);
    ASSERT_TRUE(problem.has_value());
    const auto kernel = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
    const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
    ASSERT_EQ(plan.launches.size(), 2u);
    const auto& reduce = plan.launches[1];
    EXPECT_EQ(reduce.auxiliary, "conv_wrw_reduce_deep");
    EXPECT_EQ(std::get<std::string>(reduce.knobs.at("dtype")), "f16");
    EXPECT_EQ(std::get<int64_t>(reduce.knobs.at("quads")), 64);
    EXPECT_EQ(reduce.pointers[1].param, "grad_w");
    EXPECT_EQ(reduce.pointers[1].operand, ConvOperand::W);
    const auto intOf = [&](const std::string& name) {
        const auto it = std::find_if(
            reduce.ints.begin(), reduce.ints.end(), [&](const auto& v) { return v.first == name; });
        return it == reduce.ints.end() ? int64_t{-1} : it->second;
    };
    // dw packed K C T R S (the test graph's): k stride 9 x 32, c stride 9, taps (0, 3, 1).
    EXPECT_EQ(intOf("splits"), 24);
    EXPECT_EQ(intOf("slab"), 9 * 32 * 32);
    EXPECT_EQ(intOf("G"), 1);
    EXPECT_EQ(intOf("R"), 3);
    EXPECT_EQ(intOf("kg"), 32);
    EXPECT_EQ(intOf("w_sk"), 9 * 32);
    EXPECT_EQ(intOf("w_sc"), 9);
    EXPECT_EQ(intOf("w_sh"), 3);
    EXPECT_EQ(intOf("w_sw"), 1);
}

TEST(TestJitkcConvWrwPlan, AccuracyFloorTakesF64PartialsAndItsReduce)
{
    // f32 NCHW, 16 x 16 tile of 32 positions: 2 x 12 x 12 positions in 9 flattened steps; 2 x 2
    // channel tiles x 9 taps = 36 blocks a split; 2 splits (steps / 4). The partials are f64 (the
    // workspace is twice the f32 loops'), summed by conv_wrw_reduce_accurate over dw's strides.
    const auto problem = parse(servedShape(false, DataType::FLOAT));
    ASSERT_TRUE(problem.has_value());
    const auto kernel = accurateKernel(0, ACCURATE_TILE_16);
    const auto shape = jitkc_conv::wrwPlanShape(*problem, kernel, 304);
    ASSERT_TRUE(shape.has_value());
    EXPECT_EQ(shape->steps, 9);
    EXPECT_EQ(shape->blocksXY, 36);
    EXPECT_EQ(shape->partialElems, 9 * 32 * 32);
    EXPECT_EQ(shape->partialBytes, 8);
    EXPECT_EQ(shape->splits, 2);
    EXPECT_EQ(shape->stepsPerSplit, 5);

    const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
    ASSERT_EQ(plan.workspace.size(), 1u);
    EXPECT_EQ(plan.workspace[0].name, "partials");
    EXPECT_EQ(plan.workspace[0].bytes, 2 * 9 * 32 * 32 * 8);
    ASSERT_EQ(plan.launches.size(), 2u);
    const auto& main = plan.launches[0];
    EXPECT_TRUE(main.auxiliary.empty());
    EXPECT_EQ(main.ints[0], std::make_pair(std::string("sps"), int64_t{5}));
    EXPECT_EQ(main.ints[10], std::make_pair(std::string("direct"), int64_t{0}));
    EXPECT_EQ(main.pointers[2].region, "partials");
    const auto& reduce = plan.launches[1];
    EXPECT_EQ(reduce.auxiliary, "conv_wrw_reduce_accurate");
    EXPECT_TRUE(reduce.knobs.empty());
    ASSERT_EQ(reduce.pointers.size(), 2u);
    EXPECT_EQ(reduce.pointers[0].param, "partial");
    EXPECT_EQ(reduce.pointers[0].region, "partials");
    EXPECT_EQ(reduce.pointers[1].param, "grad_w");
    EXPECT_EQ(reduce.pointers[1].operand, ConvOperand::W);
    const auto intOf = [&](const std::string& name) {
        const auto it = std::find_if(
            reduce.ints.begin(), reduce.ints.end(), [&](const auto& v) { return v.first == name; });
        return it == reduce.ints.end() ? int64_t{-1} : it->second;
    };
    EXPECT_EQ(intOf("splits"), 2);
    EXPECT_EQ(intOf("slab"), 9 * 32 * 32);
    EXPECT_EQ(intOf("kg"), 32);
    EXPECT_EQ(intOf("cg"), 32);
    EXPECT_EQ(intOf("w_sk"), 9 * 32);
    EXPECT_EQ(intOf("w_sc"), 9);
    EXPECT_EQ(intOf("w_sh"), 3);
    EXPECT_EQ(intOf("w_sw"), 1);

    // A layout-1 tile of 8 x 8 channels on the same problem plans the same way (more blocks, the
    // same steps): the tile, not the layout, shapes the grid.
    const auto narrow = jitkc_conv::wrwPlanShape(*problem, accurateKernel(1, ACCURATE_TILE_8), 304);
    ASSERT_TRUE(narrow.has_value());
    EXPECT_EQ(narrow->blocksXY, 4 * 4 * 9);
    EXPECT_EQ(narrow->steps, 9);
}

TEST(TestJitkcConvWrwPlan, AccuracyFloorWritesDwItselfAtOneSplit)
{
    // One 32-position step: one split; the f64 sum is rounded once to f32 by the main kernel (what
    // its reduce would write from one partial), so no workspace and no reduce.
    auto shape = servedShape(false, DataType::FLOAT);
    shape.input = {4, 4};
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlan(*problem, accurateKernel(0, ACCURATE_TILE_16), 304);
    EXPECT_TRUE(plan.workspace.empty());
    ASSERT_EQ(plan.launches.size(), 1u);
    EXPECT_EQ(plan.launches[0].ints[10], std::make_pair(std::string("direct"), int64_t{1}));
}

TEST(TestJitkcConvWrwPlan, FlatStepsAreTheFlattenedPositions)
{
    auto shape = servedShape(true);
    shape.input = {4, 4};
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlanShape(
        *problem, wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5, 1), 304);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->steps, 1); // 2 x 4 x 4 positions in one 32-position step
}

TEST(TestJitkcConvWrwPlan, OneSplitWritesDwItself)
{
    // One 32-position step: one split, so the main kernel writes dw (direct 1); no workspace, no
    // reduce. Its partial pointer is bound to dw and never written.
    auto shape = servedShape(true);
    shape.input = {4, 4};
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto plan
        = jitkc_conv::wrwPlan(*problem, wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5, 1), 304);
    EXPECT_TRUE(plan.workspace.empty());
    ASSERT_EQ(plan.launches.size(), 1u);
    const auto& main = plan.launches[0];
    EXPECT_TRUE(main.auxiliary.empty());
    ASSERT_EQ(main.ints.size(), 11u);
    EXPECT_EQ(main.ints[0], std::make_pair(std::string("sps"), int64_t{1}));
    EXPECT_EQ(main.ints[10], std::make_pair(std::string("direct"), int64_t{1}));
    ASSERT_EQ(main.pointers.size(), 4u);
    EXPECT_EQ(main.pointers[2].param, "partial");
    EXPECT_EQ(main.pointers[2].operand, ConvOperand::W);
    EXPECT_TRUE(main.pointers[2].region.empty());
    EXPECT_EQ(main.pointers[3].param, "grad_w");
    EXPECT_EQ(main.pointers[3].operand, ConvOperand::W);
}

TEST(TestJitkcConvWrwPlan, AMalformedUkdHasNoLaunches)
{
    const auto problem = parse(servedShape(true));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(
        jitkc_conv::wrwPlan(*problem, wrwKernel("f16", "mfma32", 1, 0, 5), 304).launches.empty());
}

// ---------------------------------------------------------------------------
// Engine wiring against the descriptor (no compile)
// ---------------------------------------------------------------------------

/// Whether the UKD @p kernel serves @p shape on @p arch (graph match, then kernel match).
bool serves(const ConvShape& shape,
            const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
            const std::string& arch = "gfx950",
            const PackSymbols& pack = wrwPack())
{
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)),
                               deviceOf(arch, 64));
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value() && matchesKernel(pack, fixture.context(), kernel, *bound);
}

class TestJitkcConvWrwEngine : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if(wrwDirectory().empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
    }
};

TEST_F(TestJitkcConvWrwEngine, ServesEachLayoutClassWithItsConfigs)
{
    const auto cl = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
    const auto cf = wrwKernel("f16", "mfma32", 0, GENERIC_TILE_CF, 2);
    EXPECT_TRUE(serves(servedShape(true), cl));
    EXPECT_FALSE(serves(servedShape(true), cf)); // channel vectors take the layout-1 configs
    EXPECT_TRUE(serves(servedShape(false), cf));
    EXPECT_FALSE(serves(servedShape(false), cl));
}

TEST_F(TestJitkcConvWrwEngine, RequiresTheGraphDtype)
{
    EXPECT_FALSE(serves(servedShape(true, DataType::BFLOAT16),
                        wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5)));
}

TEST_F(TestJitkcConvWrwEngine, DeclinesEachGatedFieldAlone)
{
    const auto cl = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
    const auto cf = wrwKernel("f16", "mfma32", 0, GENERIC_TILE_CF, 2);
    ASSERT_TRUE(serves(servedShape(false), cf));
    {
        auto stem = servedShape(false); // fewer than 8 input channels a group
        stem.c = 4;
        EXPECT_FALSE(serves(stem, cf));
        stem.c = 8;
        EXPECT_TRUE(serves(stem, cf));
    }
    {
        auto narrow = servedShape(false); // groups of fewer than 16 in and out channels
        narrow.c = 24;
        narrow.k = 24;
        narrow.groups = 2;
        EXPECT_FALSE(serves(narrow, cf));
        narrow.k = 32;
        EXPECT_TRUE(serves(narrow, cf));
    }
    {
        auto rows = servedShape(false); // output rows of fewer than 4 positions (rows, not flat)
        rows.input = {12, 3};
        EXPECT_FALSE(serves(rows, cf));
        EXPECT_TRUE(serves(rows, wrwKernel("f16", "mfma32", 0, GENERIC_TILE_CF, 2, 1)));
    }
    {
        auto aspp = servedShape(false); // 9 taps dilated 6: declined on CDNA, served on gfx11
        aspp.input = {40, 40};
        aspp.dilation = {6, 6};
        aspp.prePadding = {6, 6};
        aspp.postPadding = {6, 6};
        EXPECT_FALSE(serves(aspp, cf, "gfx942"));
        aspp.dilation = {5, 5};
        aspp.prePadding = {5, 5};
        aspp.postPadding = {5, 5};
        EXPECT_TRUE(serves(aspp, cf, "gfx942"));
        aspp.dilation = {6, 6};
        aspp.prePadding = {6, 6};
        aspp.postPadding = {6, 6};
        EXPECT_TRUE(serves(aspp, wrwKernel("f16", "wmma11", 0, 128064420032, 2), "gfx1100"));
    }
    {
        auto big = servedShape(true); // one image of x past the 32-bit buffer range
        big.n = 1;
        big.input = {8192, 8192};
        EXPECT_FALSE(serves(big, cl));
        // Block-based buffers serve exactly the images past the range.
        auto blocks = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
        blocks.metadata["pb"] = int64_t{1};
        EXPECT_TRUE(serves(big, blocks));
        EXPECT_FALSE(serves(servedShape(true), blocks));
        big.input = {4096, 4096};
        EXPECT_TRUE(serves(big, cl));
    }
}

TEST_F(TestJitkcConvWrwEngine, FmaFormDeclinesPatchifyWidthStrides)
{
    auto shape = servedShape(false, DataType::FLOAT);
    shape.input = {24, 24};
    shape.filter = {4, 4};
    shape.prePadding = {0, 0};
    shape.postPadding = {0, 0};
    shape.stride = {4, 3};
    const auto fma = wrwKernel("f32", "fma", 0, 128064840016, 3);
    EXPECT_TRUE(serves(shape, fma, "gfx1201"));
    shape.stride = {4, 4};
    EXPECT_FALSE(serves(shape, fma, "gfx1201"));
}

TEST_F(TestJitkcConvWrwEngine, WorkspaceIsThePlansPartials)
{
    const auto shape = servedShape(true);
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)),
                               deviceOf("gfx950", 304));
    const auto pack = wrwPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5);
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel),
              static_cast<size_t>(6 * 9 * 32 * 32 * 4));
    EXPECT_GT(scoreKernel(pack, fixture.context(), kernel, *bound), 2.0);
}

// ---------------------------------------------------------------------------
// Row ring (loop 1)
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWrwRing, TracksTakeEveryRowAFilterRowReads)
{
    // 3 rows, 8 output rows: one track of 8 + 2 steps, the padding rows included (they multiply
    // as zeros, so a non-finite dy meets them as in the zero-padded reference).
    const auto t = jitkc_conv::wrwRingTrack(8, 1, 3);
    EXPECT_EQ(t.len, 10);
    EXPECT_EQ(t.longClasses, 1);
    // Dilation 2 on 9 rows (classes 0 and 1): class 0 has 5 dy rows (7 steps), class 1 has 4.
    const auto d = jitkc_conv::wrwRingTrack(9, 2, 3);
    EXPECT_EQ(d.len, 7);
    EXPECT_EQ(d.longClasses, 1);
}

TEST(TestJitkcConvWrwRing, PlanCarriesTheTracks)
{
    const auto problem = parse(servedShape(false));
    ASSERT_TRUE(problem.has_value());
    const auto kernel = ringKernel("f16", "mfma32", 0, GENERIC_TILE_CL, 3, 3, 1, 1);
    const auto shape = jitkc_conv::wrwPlanShape(*problem, kernel, 304);
    ASSERT_TRUE(shape.has_value());
    const auto track = jitkc_conv::wrwRingTrack(12, 1, 3);
    EXPECT_EQ(shape->trackLen, track.len);
    EXPECT_EQ(shape->trackLong, track.longClasses);
    // 2 images x one 32-position chunk x one track of len steps; one grid row a depth tap.
    EXPECT_EQ(shape->steps, 2 * track.len);
    EXPECT_EQ(shape->blocksXY, 1);
    const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
    ASSERT_FALSE(plan.launches.empty());
    ASSERT_EQ(plan.launches[0].ints.size(), 11u);
    EXPECT_EQ(plan.launches[0].ints[1], std::make_pair(std::string("tlen"), track.len));
}

TEST_F(TestJitkcConvWrwEngine, OutputRowsServeAnyHeightStride)
{
    // Loop 0 (matrix-core output rows): the ring's tiles, `taps` filter rows a block.
    auto rows = ringKernel("f16", "mfma32", 0, GENERIC_TILE_CL, 3, 3, 1, 1);
    rows.metadata["loop"] = int64_t{0};
    const auto shape = servedShape(false);
    EXPECT_TRUE(serves(shape, rows, "gfx942"));
    auto strided = shape;
    strided.stride = {2, 1};
    EXPECT_TRUE(serves(strided, rows, "gfx942")); // any height stride
    EXPECT_FALSE(
        serves(strided, ringKernel("f16", "mfma32", 0, GENERIC_TILE_CL, 3, 3, 1, 1), "gfx942"));
    auto wide = shape;
    wide.filter = {3, 5};
    wide.prePadding = {1, 2};
    wide.postPadding = {1, 2};
    EXPECT_FALSE(serves(wide, rows, "gfx942")); // the filter width is baked (s 3)
    EXPECT_FALSE(serves(servedShape(true), rows, "gfx942")); // layout 0 is channels-first

    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlanShape(*problem, rows, 304);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->steps, 2 * 12); // 2 images x 12 output rows x one chunk
    EXPECT_EQ(plan->blocksXY, 1); // one channel tile, the 3 filter rows in one grid row
    EXPECT_EQ(plan->trackLen, 0);
}

TEST_F(TestJitkcConvWrwEngine, SmallCRowsServeFewInputChannels)
{
    // Loop 6 (small-C rows): a 3-channel channels-last stem, which the generic tier declines
    // (C/G < 8). 64 output by 4 input channels, 4 waves, 64 positions a step; x by elements.
    auto rows = ringKernel("f16", "mfma16", 1, 64004410064, 3, 3, 1, 1);
    rows.metadata["loop"] = int64_t{6};
    auto stem = servedShape(true);
    stem.c = 3;
    stem.k = 64;
    EXPECT_TRUE(serves(stem, rows, "gfx942"));
    EXPECT_FALSE(serves(stem, wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5), "gfx942"));
    auto oddK = stem;
    oddK.k = 60; // channels-last dy units are whole vectors of output channels
    EXPECT_FALSE(serves(oddK, rows, "gfx942"));

    const auto problem = parse(stem);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlanShape(*problem, rows, 304);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->steps, 2 * 12); // 2 images x 12 output rows x one chunk
    EXPECT_EQ(plan->blocksXY, 1);
}

TEST_F(TestJitkcConvWrwEngine, PackedRowsServeNarrowOutputs)
{
    // Loop 7 (packed rows): 4 x 4 outputs of a 3x3 filter pack rows of 4 + 2 columns, 10 a
    // 64-position step; 40 columns (42 a row) leave fewer than two rows a step and are declined.
    auto packed = ringKernel("f16", "mfma32", 0, 128064420064, 1, 3, 1, 1);
    packed.metadata["loop"] = int64_t{7};
    auto narrow = servedShape(false);
    narrow.input = {4, 4};
    EXPECT_TRUE(serves(narrow, packed, "gfx942"));
    auto wide = servedShape(false);
    wide.input = {12, 40};
    EXPECT_FALSE(serves(wide, packed, "gfx942"));
    EXPECT_FALSE(serves(servedShape(true), packed, "gfx942")); // channels-first only

    const auto problem = parse(narrow);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlanShape(*problem, packed, 304);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->segs, 6);
    EXPECT_EQ(plan->segRows, 10);
    EXPECT_EQ(plan->steps, 2); // 2 images x one step of their 4 rows
}

TEST_F(TestJitkcConvWrwEngine, FlatPingPongIsGfx942SixteenBitChannelsLast)
{
    // flat 2 (the 8-wave ping-pong): 128 x 128 channels, 2 x 4 waves, one tap a block, on gfx942's
    // 32 x 32 x 8 atoms only; rows shorter than its 32-position step, flattened.
    const auto pp = wrwKernel("f16", "mfma32", 1, 128128240032, 1, 2, 1);
    auto narrow = servedShape(true);
    narrow.input = {4, 4};
    EXPECT_TRUE(serves(narrow, pp, "gfx942"));
    EXPECT_FALSE(serves(narrow, pp, "gfx950"));
    EXPECT_TRUE(
        serves(narrow, wrwKernel("f16", "mfma32", 1, 128128240032, 1, 1, 1), "gfx950")); // flat 1
    EXPECT_FALSE(serves(servedShape(false), pp, "gfx942")); // channels-first
    auto narrowF32 = servedShape(true, DataType::FLOAT);
    narrowF32.input = {4, 4};
    EXPECT_FALSE(serves(narrowF32, wrwKernel("f32", "mfma32", 1, 128128240032, 1, 2, 1), "gfx942"));
    EXPECT_TRUE(serves(narrowF32, wrwKernel("f32", "mfma32", 1, 64064220016, 3, 1), "gfx942"));
    auto wide = servedShape(true);
    wide.input = {4, 40};
    EXPECT_FALSE(serves(wide, pp, "gfx942")); // 40-column rows: flattened steps are for rows < bq

    const auto problem = parse(narrow);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlanShape(*problem, pp, 304);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->steps, 1); // 2 x 4 x 4 positions in one 32-position step
    EXPECT_EQ(plan->blocksXY, 9); // one (k, c) tile times the 9 taps, one a block
}

TEST_F(TestJitkcConvWrwEngine, ChannelVectorsIgnoreStridesOfUnitAxes)
{
    // A channels-first graph of 1 x 1 images is channels-last in memory: its spatial strides (1) are
    // never stepped, so the channel-vector configs serve it, as the original's vector-channels test
    // skips axes of extent 1. Rows of 4 still need their strides whole vectors.
    const auto pp = wrwKernel("f16", "mfma32", 1, 128128240032, 1, 2, 1);
    auto point = servedShape(false);
    point.c = 64;
    point.k = 128;
    point.input = {1, 1};
    point.filter = {1, 1};
    point.prePadding = {0, 0};
    point.postPadding = {0, 0};
    EXPECT_TRUE(serves(point, pp, "gfx942"));
    auto row = point;
    row.input = {1, 4};
    EXPECT_FALSE(serves(row, pp, "gfx942")); // a width stride of 1 is stepped
    row.channelsLast = true;
    EXPECT_TRUE(serves(row, pp, "gfx942"));
}

TEST_F(TestJitkcConvWrwEngine, BlocksPerUnitFollowTheMeasuredRule)
{
    // The ring plans 2 blocks a unit for every tile (its 512-thread tiles too) unless that makes its
    // splits short (below 8 steps a replayed row); the flat ping-pong plans 1. Each shape is one
    // where 1 and 2 blocks a unit plan different splits.
    const auto splitsAt = [](const jitkc_conv::WrwPlanShape& s, int64_t bpu) {
        const int64_t wanted
            = jitkc_conv::wrwSplitsWanted(s.blocksXY, bpu, s.steps, s.partialElems, 304);
        const int64_t sps = (s.steps + wanted - 1) / wanted;
        return (s.steps + sps - 1) / sps;
    };
    auto ringShape = servedShape(false);
    ringShape.n = 64; // 896 steps: 19 splits of 48 at 2 a unit
    ringShape.c = 512;
    ringShape.k = 512;
    const auto ringProblem = parse(ringShape);
    ASSERT_TRUE(ringProblem.has_value());
    const auto ring = jitkc_conv::wrwPlanShape(
        *ringProblem, ringKernel("f16", "mfma32", 0, 128064420032, 3, 3, 1, 1), 304);
    ASSERT_TRUE(ring.has_value());
    ASSERT_NE(splitsAt(*ring, 1), splitsAt(*ring, 2));
    EXPECT_EQ(ring->splits, splitsAt(*ring, 2));

    // A one-block grid (64 x 64 channels on a 64 x 64 tile): 2 a unit would cut 8320 steps into
    // 595 splits of 14, under 8 steps for each of the 2 rows a split start replays: 1 a unit.
    auto shortShape = servedShape(false);
    shortShape.n = 16;
    shortShape.c = 64;
    shortShape.k = 64;
    shortShape.input = {128, 128};
    const auto shortProblem = parse(shortShape);
    ASSERT_TRUE(shortProblem.has_value());
    const auto shortRing = jitkc_conv::wrwPlanShape(
        *shortProblem, ringKernel("f16", "mfma32", 0, 64064220032, 3, 3, 1, 1), 304);
    ASSERT_TRUE(shortRing.has_value());
    EXPECT_EQ(shortRing->steps, 8320);
    EXPECT_EQ(shortRing->blocksXY, 1);
    ASSERT_LT((shortRing->steps + splitsAt(*shortRing, 2) - 1) / splitsAt(*shortRing, 2), 16);
    EXPECT_EQ(shortRing->splits, splitsAt(*shortRing, 1));

    auto ppShape = servedShape(true);
    ppShape.n = 128;
    ppShape.c = 2048; // 4 x 16 channel tiles x 9 taps: 576 blocks, 1 split at 1 a unit, 2 at 2
    ppShape.k = 1024;
    ppShape.input = {4, 4};
    const auto ppProblem = parse(ppShape);
    ASSERT_TRUE(ppProblem.has_value());
    const auto pp = jitkc_conv::wrwPlanShape(
        *ppProblem, wrwKernel("f16", "mfma32", 1, 256128420032, 1, 2, 1), 304);
    ASSERT_TRUE(pp.has_value());
    ASSERT_NE(splitsAt(*pp, 1), splitsAt(*pp, 2));
    EXPECT_EQ(pp->splits, splitsAt(*pp, 1));
    EXPECT_EQ(pp->splits, 1); // one split: dw written directly, no reduce

    // Small-C rows (loop 6): 4 a unit on a two-wave tile (32 x 4 channels, 2 x 1 waves of 64), 2
    // on a four-wave tile (64 x 4, 4 x 1). A depthwise layer: 120 groups of one channel.
    auto dwShape = servedShape(false);
    dwShape.n = 16;
    dwShape.c = 120;
    dwShape.k = 120;
    dwShape.groups = 120;
    dwShape.input = {32, 32};
    const auto dwProblem = parse(dwShape);
    ASSERT_TRUE(dwProblem.has_value());
    auto twoWaves = ringKernel("f16", "mfma16", 0, 32004210064, 3, 3, 1, 1);
    twoWaves.metadata["loop"] = int64_t{6};
    const auto small = jitkc_conv::wrwPlanShape(*dwProblem, twoWaves, 304);
    ASSERT_TRUE(small.has_value());
    ASSERT_NE(splitsAt(*small, 2), splitsAt(*small, 4));
    EXPECT_EQ(small->splits, splitsAt(*small, 4));
    auto fourWaves = ringKernel("f16", "mfma16", 0, 64004410064, 3, 3, 1, 1);
    fourWaves.metadata["loop"] = int64_t{6};
    const auto wide = jitkc_conv::wrwPlanShape(*dwProblem, fourWaves, 304);
    ASSERT_TRUE(wide.has_value());
    ASSERT_NE(splitsAt(*wide, 2), splitsAt(*wide, 4));
    EXPECT_EQ(wide->splits, splitsAt(*wide, 2));
}

// ---------------------------------------------------------------------------
// Pointwise channels-first problems as one row (wrwLaunchProblem)
// ---------------------------------------------------------------------------

/// A 1x1 problem without padding: 64 channels in and out, 12 x 12 (or @p input) positions.
ConvShape pointwiseShape(bool channelsLast, std::vector<int64_t> input = {12, 12})
{
    auto shape = servedShape(channelsLast);
    shape.c = 64;
    shape.k = 64;
    shape.filter = std::vector<int64_t>(input.size(), 1);
    shape.prePadding = std::vector<int64_t>(input.size(), 0);
    shape.postPadding = std::vector<int64_t>(input.size(), 0);
    shape.stride = std::vector<int64_t>(input.size(), 1);
    shape.dilation = std::vector<int64_t>(input.size(), 1);
    shape.input = std::move(input);
    return shape;
}

/// The loop @p loop UKD of a 1x1 filter (taps 1, s 1): 128 x 64 channels, 4 x 2 waves, 32
/// positions a step, channels-first unless @p layout says otherwise.
hipdnn_plugin_sdk::ingestor::KernelDefinition pointwiseKernel(int64_t loop, int64_t layout = 0)
{
    auto kernel = ringKernel("f16", "mfma32", layout, GENERIC_TILE_CF, 1, 1, 1, 1);
    kernel.metadata["loop"] = loop;
    return kernel;
}

int64_t intOfLaunch(const jitkc_conv::ConvLaunch& launch, const std::string& name)
{
    const auto it = std::find_if(
        launch.ints.begin(), launch.ints.end(), [&](const auto& v) { return v.first == name; });
    return it == launch.ints.end() ? int64_t{-1} : it->second;
}

TEST(TestJitkcConvWrwPointwise, ChannelsFirstPlanesRunAsOneRow)
{
    const auto problem = parse(pointwiseShape(false));
    ASSERT_TRUE(problem.has_value());
    for(const int64_t loop :
        {jitkc_conv::WRW_LOOP_ROWS, jitkc_conv::WRW_LOOP_RING, jitkc_conv::WRW_LOOP_ROWS_SMALLC})
    {
        SCOPED_TRACE(loop);
        const auto kernel = pointwiseKernel(loop);
        const auto view = jitkc_conv::wrwLaunchProblem(*problem, kernel);
        EXPECT_EQ(view.in, (jitkc_conv::Spatial{1, 1, 144}));
        EXPECT_EQ(view.out, (jitkc_conv::Spatial{1, 1, 144}));
        EXPECT_EQ(view.xStrides, (jitkc_conv::Strides{int64_t{64} * 144, 144, 144, 144, 1}));
        EXPECT_EQ(view.yStrides, (jitkc_conv::Strides{int64_t{64} * 144, 144, 144, 144, 1}));
        // 2 images of one 144-position row: 5 chunks of 32 each, not 12 rows of one 32-position
        // chunk (12 of them filled).
        const auto shape = jitkc_conv::wrwPlanShape(*problem, kernel, 304);
        ASSERT_TRUE(shape.has_value());
        EXPECT_EQ(shape->steps, 2 * 5);
        // The main launch binds the view's extents and strides over the graph's.
        const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
        ASSERT_FALSE(plan.launches.empty());
        const auto& main = plan.launches[0];
        EXPECT_EQ(intOfLaunch(main, "W"), 144);
        EXPECT_EQ(intOfLaunch(main, "Q"), 144);
        EXPECT_EQ(intOfLaunch(main, "H"), 1);
        EXPECT_EQ(intOfLaunch(main, "P"), 1);
        EXPECT_EQ(intOfLaunch(main, "x_sh"), 144);
        EXPECT_EQ(intOfLaunch(main, "y_sp"), 144);
        EXPECT_EQ(intOfLaunch(main, "C"), -1); // unchanged values are the problem's
    }
}

TEST(TestJitkcConvWrwPointwise, ThreeDimensionalPlanesRunAsOneRow)
{
    const auto problem = parse(pointwiseShape(false, {4, 6, 6}));
    ASSERT_TRUE(problem.has_value());
    const auto view = jitkc_conv::wrwLaunchProblem(*problem, pointwiseKernel(0));
    EXPECT_EQ(view.in, (jitkc_conv::Spatial{1, 1, 144}));
    EXPECT_EQ(view.xStrides[2], 144);
    const auto shape = jitkc_conv::wrwPlanShape(*problem, pointwiseKernel(0), 304);
    ASSERT_TRUE(shape.has_value());
    EXPECT_EQ(shape->steps, 2 * 5); // not 2 x 4 x 6 rows of one chunk
}

TEST(TestJitkcConvWrwPointwise, EveryOtherProblemKeepsItsRows)
{
    const auto unviewed = [](const ConvShape& shapeIn,
                             const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel) {
        const auto problem = parse(shapeIn);
        EXPECT_TRUE(problem.has_value());
        const auto view = jitkc_conv::wrwLaunchProblem(*problem, kernel);
        return view.in == problem->in && view.xStrides == problem->xStrides
               && view.yStrides == problem->yStrides && view.dilation == problem->dilation;
    };
    EXPECT_FALSE(unviewed(pointwiseShape(false), pointwiseKernel(0)));
    EXPECT_TRUE(unviewed(pointwiseShape(true), pointwiseKernel(0, 1))); // channels-last
    EXPECT_TRUE(unviewed(pointwiseShape(false), pointwiseKernel(8))); // the generic loop
    auto padded = pointwiseShape(false);
    padded.prePadding = {1, 1};
    padded.postPadding = {1, 1};
    EXPECT_TRUE(unviewed(padded, pointwiseKernel(0)));
    auto strided = pointwiseShape(false);
    strided.stride = {1, 2};
    EXPECT_TRUE(unviewed(strided, pointwiseKernel(0)));
    auto wider = pointwiseShape(false);
    wider.filter = {1, 3};
    EXPECT_TRUE(unviewed(wider, pointwiseKernel(0)));
    // A plane of one row is one row already.
    EXPECT_TRUE(unviewed(pointwiseShape(false, {1, 144}), pointwiseKernel(0)));

    const auto problem = parse(pointwiseShape(true));
    ASSERT_TRUE(problem.has_value());
    const auto shape = jitkc_conv::wrwPlanShape(*problem, pointwiseKernel(0, 1), 304);
    ASSERT_TRUE(shape.has_value());
    EXPECT_EQ(shape->steps, 2 * 12); // 12 rows of one chunk each
    const auto plan = jitkc_conv::wrwPlan(*problem, pointwiseKernel(0, 1), 304);
    ASSERT_FALSE(plan.launches.empty());
    EXPECT_EQ(intOfLaunch(plan.launches[0], "W"), -1);
}

TEST_F(TestJitkcConvWrwEngine, PointwiseRowsServeTheView)
{
    // The kernel match checks the descriptor against the view's values: loops 0 and 1 serve the
    // 144-position row; packed rows (loop 7, rows of at most half a step) decline it, as the
    // original's packed rows do.
    const auto shape = pointwiseShape(false);
    EXPECT_TRUE(serves(shape, pointwiseKernel(0), "gfx942"));
    EXPECT_TRUE(serves(shape, pointwiseKernel(1), "gfx942"));
    auto packed = ringKernel("f16", "mfma32", 0, 128064420064, 1, 1, 1, 1);
    packed.metadata["loop"] = int64_t{7};
    EXPECT_FALSE(serves(shape, packed, "gfx942"));
    EXPECT_TRUE(serves(pointwiseShape(false, {1, 16}), packed, "gfx942")); // a 16-position row
}

TEST(TestJitkcConvWrwRing, PhasedRingRunsOneTrackOfEveryRowAPhase)
{
    auto shape = servedShape(false);
    shape.stride = {2, 2};
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto shapeOf = jitkc_conv::wrwPlanShape(
        *problem, ringKernel("f16", "mfma32", 0, GENERIC_TILE_CL, 2, 3, 2, 1), 304);
    ASSERT_TRUE(shapeOf.has_value());
    EXPECT_EQ(shapeOf->trackLen, problem->out[1] + 1);
    EXPECT_EQ(shapeOf->trackLong, 1);
    EXPECT_EQ(shapeOf->blocksXY, 2); // two height phases
}

TEST_F(TestJitkcConvWrwEngine, RingServesItsWidthClassAndHeight)
{
    const auto ring = ringKernel("f16", "mfma32", 0, GENERIC_TILE_CL, 3, 3, 1, 1);
    ASSERT_TRUE(serves(servedShape(false), ring));
    EXPECT_FALSE(serves(servedShape(true), ring)); // packed NHWC takes layout 1
    auto wide = servedShape(false);
    wide.filter = {3, 5};
    wide.prePadding = {1, 2};
    wide.postPadding = {1, 2};
    EXPECT_FALSE(serves(wide, ring)); // filter width 5, not 3
    auto dilated = servedShape(false);
    dilated.dilation = {1, 2};
    dilated.prePadding = {1, 2};
    dilated.postPadding = {1, 2};
    EXPECT_FALSE(serves(dilated, ring)); // width dilation 2, not 1
    auto strided = servedShape(false);
    strided.stride = {2, 1};
    EXPECT_FALSE(serves(strided, ring)); // a height stride takes ceil(3 / 2) ring rows
    EXPECT_TRUE(serves(strided, ringKernel("f16", "mfma32", 0, GENERIC_TILE_CL, 2, 3, 1, 1)));
    auto view = servedShape(false);
    view.groups = 2;
    view.k = 64;
    EXPECT_TRUE(serves(view, ring));
}

TEST_F(TestJitkcConvWrwEngine, RingAlign2TakesOutputChannelsNotWholeVectors)
{
    auto align2 = ringKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 3, 3, 1, 1);
    align2.metadata["align"] = int64_t{2};
    const auto aligned = ringKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 3, 3, 1, 1);
    auto odd = servedShape(true);
    odd.k = 36; // 36 output channels: not whole 8-element vectors
    EXPECT_TRUE(serves(odd, align2));
    EXPECT_FALSE(serves(odd, aligned));
    EXPECT_TRUE(serves(servedShape(true), aligned));
    EXPECT_FALSE(serves(servedShape(true), align2)); // whole vectors take the aligned configs
}

TEST_F(TestJitkcConvWrwEngine, RingAlign1TakesRowsOfWholeVectors)
{
    auto align1 = ringKernel("f16", "mfma32", 0, GENERIC_TILE_CL, 3, 3, 1, 1);
    align1.metadata["align"] = int64_t{1};
    auto rows = servedShape(false);
    rows.input = {12, 16}; // output rows of 16: whole 8-element vectors
    EXPECT_TRUE(serves(rows, align1));
    EXPECT_FALSE(serves(servedShape(false), align1)); // rows of 12
}

TEST_F(TestJitkcConvWrwEngine, RingStagesTakeOutputRowsWithinAStep)
{
    // 64 x 64 channels, 2 x 2 waves, 8 positions a step, 4 steps a stage.
    auto staged = ringKernel("f16", "mfma32", 0, 64064220008, 3, 3, 1, 1);
    staged.metadata["wq"] = int64_t{4};
    auto narrow = servedShape(false);
    narrow.input = {12, 8}; // output rows of 8
    EXPECT_TRUE(serves(narrow, staged));
    EXPECT_FALSE(serves(servedShape(false), staged)); // rows of 12 take the one-step ring
}

TEST_F(TestJitkcConvWrwEngine, RingLayout2IsGfx950ChannelsLast)
{
    const auto tr = ringKernel("bf16", "mfma32k16", 2, GENERIC_TILE_CL, 3, 3, 1, 1);
    EXPECT_TRUE(serves(servedShape(true, DataType::BFLOAT16), tr, "gfx950"));
    EXPECT_FALSE(serves(servedShape(false, DataType::BFLOAT16), tr, "gfx950")); // packed NCHW
    EXPECT_FALSE(
        serves(servedShape(true, DataType::BFLOAT16), tr, "gfx942")); // no transposing reads
}

// ---------------------------------------------------------------------------
// The direct loop (5, gfx950)
// ---------------------------------------------------------------------------

constexpr int64_t DIRECT_TILE_32
    = 32032220032; // 32 x 32 channels, 2 x 2 waves (2 items side by side), 32 columns

/// A `jitkc` UKD of the conv_wrw descriptor's direct loop (loop 5): `taps` filter rows, filter width
/// s at width dilation dw, wq items side by side, ns ring slots; XCD order.
hipdnn_plugin_sdk::ingestor::KernelDefinition directKernel(const std::string& dtype,
                                                           int64_t tile = DIRECT_TILE_32,
                                                           int64_t wq = 2,
                                                           int64_t taps = 3,
                                                           int64_t s = 3,
                                                           int64_t dw = 1,
                                                           int64_t ns = 3)
{
    auto kernel = wrwKernel(dtype, "mfma16k32", 2, tile, taps, 0, 1);
    kernel.metadata["loop"] = int64_t{5};
    kernel.metadata["s"] = s;
    kernel.metadata["sw"] = int64_t{1};
    kernel.metadata["dw"] = dw;
    kernel.metadata["wq"] = wq;
    kernel.metadata["ns"] = ns;
    return kernel;
}

TEST(TestJitkcConvWrwDirect, CellsWhenTheTilesFillAtMostHalfTheUnits)
{
    // One tile, 2 planes of 12 rows, one strip: cells; 3 segments of 4 rows (the cheapest), one item
    // a piece, so 6 pieces and 6 workgroups.
    const auto p
        = jitkc_conv::wrwDirectPlan(1, 2, 12, 1, 3, 9 * 32 * 32 * 4, 304, 32 * 32 * 9 * 32);
    EXPECT_EQ(p.walk, 0);
    EXPECT_EQ(p.segs, 3);
    EXPECT_EQ(p.segRows, 4);
    EXPECT_EQ(p.items, 6);
    EXPECT_EQ(p.per, 1);
    EXPECT_EQ(p.splits, 6);
    EXPECT_EQ(p.grid, 6);
    // 32 grouped tiles of 128 planes of 16 rows on 256 units: 8 pieces of 16 items a tile.
    const auto g
        = jitkc_conv::wrwDirectPlan(32, 128, 16, 1, 3, 32 * 9 * 32 * 32 * 4, 256, 32 * 32 * 9 * 32);
    EXPECT_EQ(g.walk, 0);
    EXPECT_EQ(g.segs, 1);
    EXPECT_EQ(g.per, 16);
    EXPECT_EQ(g.splits, 8);
    EXPECT_EQ(g.grid, 256);
}

TEST(TestJitkcConvWrwDirect, StreamWhenTheTilesOutnumberHalfTheUnits)
{
    // 3 tiles of 5 items on 4 units: runs of 4 units, a tile reaching at most 2 workgroups.
    const auto p = jitkc_conv::wrwDirectPlan(3, 5, 40, 1, 3, 9 * 64 * 64 * 4, 4, 32 * 32 * 9 * 32);
    EXPECT_EQ(p.walk, 1);
    EXPECT_EQ(p.segs, 1);
    EXPECT_EQ(p.items, 5);
    EXPECT_EQ(p.per, 4);
    EXPECT_EQ(p.splits, 2);
    EXPECT_EQ(p.grid, 4);
}

TEST(TestJitkcConvWrwDirect, PlanCarriesTheWalk)
{
    const auto problem = parse(servedShape(true));
    ASSERT_TRUE(problem.has_value());
    const auto shape = jitkc_conv::wrwPlanShape(*problem, directKernel("f16"), 304);
    ASSERT_TRUE(shape.has_value());
    EXPECT_EQ(shape->steps, 6);
    EXPECT_EQ(shape->blocksXY, 1);
    EXPECT_EQ(shape->partialElems, 9 * 32 * 32);
    EXPECT_EQ(shape->splits, 6);
    EXPECT_EQ(shape->stepsPerSplit, 1);
    EXPECT_EQ(shape->trackLen, 6); // the most pieces of a tile
    EXPECT_EQ(shape->trackLong, 0); // cells
    EXPECT_EQ(shape->segs, 3);
    EXPECT_EQ(shape->segRows, 4);
    const auto plan = jitkc_conv::wrwPlan(*problem, directKernel("f16"), 304);
    ASSERT_EQ(plan.launches.size(), 2u);
    std::map<std::string, int64_t> ints(plan.launches[0].ints.begin(), plan.launches[0].ints.end());
    EXPECT_EQ(ints.at("sps"), 1);
    EXPECT_EQ(ints.at("tlen"), 6);
    EXPECT_EQ(ints.at("tlong"), 0);
    EXPECT_EQ(ints.at("segs"), 3);
    EXPECT_EQ(ints.at("segrows"), 4);
    EXPECT_EQ(ints.at("direct"), 0);
    ASSERT_EQ(plan.workspace.size(), 1u);
    EXPECT_EQ(plan.workspace[0].bytes, 6 * 9 * 32 * 32 * 4);
}

TEST_F(TestJitkcConvWrwEngine, DirectLoopIsGfx950SixteenBitChannelsLast)
{
    const auto direct = directKernel("f16");
    ASSERT_TRUE(serves(servedShape(true), direct, "gfx950"));
    EXPECT_TRUE(serves(servedShape(true, DataType::BFLOAT16), directKernel("bf16"), "gfx950"));
    EXPECT_FALSE(
        serves(servedShape(true), direct, "gfx942")); // no 16x16x32 atom, transposing reads
    EXPECT_FALSE(serves(servedShape(true, DataType::BFLOAT16), direct, "gfx950")); // the dtype
    EXPECT_FALSE(serves(servedShape(false), direct, "gfx950")); // packed NCHW
    // Pointwise and the wide 1-D filters run their own classes.
    auto pointwise = servedShape(true);
    pointwise.filter = {1, 1};
    pointwise.prePadding = {0, 0};
    pointwise.postPadding = {0, 0};
    EXPECT_TRUE(serves(pointwise, directKernel("f16", 128064420032, 1, 1, 1, 1, 4), "gfx950"));
    EXPECT_FALSE(serves(pointwise, direct, "gfx950"));
    auto wide = servedShape(true);
    wide.filter = {1, 7};
    wide.prePadding = {0, 9};
    wide.postPadding = {0, 9};
    wide.dilation = {1, 3};
    EXPECT_TRUE(serves(wide, directKernel("f16", DIRECT_TILE_32, 2, 1, 7, 3), "gfx950"));
}

TEST_F(TestJitkcConvWrwEngine, DirectLoopDeclinesEachGatedFieldAlone)
{
    const auto direct = directKernel("f16");
    ASSERT_TRUE(serves(servedShape(true), direct, "gfx950"));
    const auto declines = [&](const ConvShape& shape) { return !serves(shape, direct, "gfx950"); };
    {
        auto odd = servedShape(true);
        odd.c = 36; // input channels a group not whole 8-element vectors
        EXPECT_TRUE(declines(odd));
    }
    {
        auto odd = servedShape(true);
        odd.k = 36; // output channels a group not whole vectors
        EXPECT_TRUE(declines(odd));
    }
    {
        auto wide = servedShape(true);
        wide.filter = {3, 5}; // filter width 5, not 3
        wide.prePadding = {1, 2};
        wide.postPadding = {1, 2};
        EXPECT_TRUE(declines(wide));
    }
    {
        auto tall = servedShape(true);
        tall.filter = {5, 3}; // 5 filter rows, not 3
        tall.prePadding = {2, 1};
        tall.postPadding = {2, 1};
        EXPECT_TRUE(declines(tall));
    }
    {
        auto strided = servedShape(true);
        strided.stride = {1, 2}; // width stride 2
        EXPECT_TRUE(declines(strided));
    }
    {
        auto strided = servedShape(true);
        strided.stride = {2, 1}; // height stride 2
        EXPECT_TRUE(declines(strided));
    }
    {
        auto dilated = servedShape(true);
        dilated.dilation = {1, 2}; // width dilation 2, not 1
        dilated.prePadding = {1, 2};
        dilated.postPadding = {1, 2};
        EXPECT_TRUE(declines(dilated));
    }
    {
        auto dilated = servedShape(true);
        dilated.dilation = {2, 1}; // height dilation 2 on a 3-row filter
        dilated.prePadding = {2, 1};
        dilated.postPadding = {2, 1};
        EXPECT_TRUE(declines(dilated));
    }
    {
        auto padded = servedShape(true);
        padded.prePadding = {3, 1}; // padding above past the filter's reach (R - 1)
        EXPECT_TRUE(declines(padded));
    }
    {
        auto big = servedShape(true);
        big.input = {4096, 8192}; // an x plane of 2^31 bytes
        EXPECT_TRUE(declines(big));
    }
}

/// A `jitkc` UKD of an FMA loop (3 ring, 4 output rows): 4 x 4 channels a thread, `vec` elements a load.
hipdnn_plugin_sdk::ingestor::KernelDefinition fmaKernel(int64_t loop,
                                                        int64_t layout,
                                                        int64_t tile,
                                                        int64_t rows,
                                                        int64_t s,
                                                        int64_t sw,
                                                        int64_t dw,
                                                        int64_t vec)
{
    auto kernel = ringKernel("f32", "fma", layout, tile, rows, s, sw, dw);
    kernel.metadata["loop"] = loop;
    kernel.metadata["vec"] = vec;
    return kernel;
}

TEST_F(TestJitkcConvWrwEngine, FmaLoopsServeF32WhereNoMatrixAtomTakesIt)
{
    // 64 x 64 channels (the ring) and 32 x 64 (output rows: 64 x 64 with three filter rows' windows
    // passes 64 KiB of LDS), 4 x 4 a thread, 32 positions a step; shipped configs.
    constexpr int64_t TILE = 64064440032;
    constexpr int64_t ROWS_TILE = 32064440032;
    const auto rows = fmaKernel(4, 0, ROWS_TILE, 3, 3, 1, 1, 1);
    const auto ring = fmaKernel(3, 0, TILE, 3, 3, 1, 1, 1);
    const auto f32 = servedShape(false, DataType::FLOAT);
    EXPECT_TRUE(serves(f32, rows, "gfx1201"));
    EXPECT_TRUE(serves(f32, ring, "gfx1201"));
    // The FMA loops take fp32 on matrix-core targets too (odd channel counts the matrix loops' vectors
    // leave out); 16-bit FMA rows and the generic FMA form only where no matrix atom takes the element.
    EXPECT_TRUE(serves(f32, rows, "gfx942"));
    auto rows16 = rows;
    rows16.metadata["dtype"] = std::string("f16");
    EXPECT_FALSE(serves(servedShape(false), rows16, "gfx942"));
    EXPECT_TRUE(serves(servedShape(false), rows16, "gfx906"));
    const auto genericFma = wrwKernel("f32", "fma", 0, 64064440016, 5);
    EXPECT_FALSE(serves(f32, genericFma, "gfx942"));
    EXPECT_TRUE(serves(f32, genericFma, "gfx1201"));
    auto strided = f32;
    strided.stride = {2, 1};
    EXPECT_FALSE(serves(strided, ring, "gfx1201")); // the FMA ring: unit height stride
    EXPECT_TRUE(serves(strided, rows, "gfx1201")); // output rows: any stride
    // vec 4 takes channels-first rows of whole vectors: 12 positions are three.
    EXPECT_TRUE(serves(f32, fmaKernel(4, 0, ROWS_TILE, 1, 3, 1, 1, 4), "gfx1201"));
    auto odd = f32;
    odd.input = {12, 13};
    EXPECT_FALSE(serves(odd, fmaKernel(4, 0, ROWS_TILE, 1, 3, 1, 1, 4), "gfx1201"));
    EXPECT_TRUE(serves(odd, rows, "gfx1201"));
}

TEST_F(TestJitkcConvWrwEngine, FmaOutputRowsTakeWideFiltersInColumnGroups)
{
    // 4 x 4 accumulators of each of 16 filter columns pass the 176 a thread keeps: a block takes
    // 8 of them, twice the grid rows of a filter 8 wide.
    auto shape = servedShape(false, DataType::FLOAT);
    shape.input = {12, 40};
    shape.filter = {1, 16};
    shape.stride = {1, 8};
    shape.prePadding = {0, 0};
    shape.postPadding = {0, 0};
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    constexpr int64_t TILE = 64064440008;
    const auto wide
        = jitkc_conv::wrwPlanShape(*problem, fmaKernel(4, 0, TILE, 1, 16, 8, 1, 1), 304);
    const auto narrow
        = jitkc_conv::wrwPlanShape(*problem, fmaKernel(4, 0, TILE, 1, 8, 8, 1, 1), 304);
    ASSERT_TRUE(wide.has_value() && narrow.has_value());
    EXPECT_EQ(wide->blocksXY, 2 * narrow->blocksXY);
}

TEST_F(TestJitkcConvWrwEngine, DeclinesDwPast2To31Elements)
{
    // dw is written through 32-bit element offsets: a dw spanning 2^31 elements or more is
    // declined, one just under is served. 4 x 4 positions in one flat step (one split, dw written
    // directly: no workspace).
    auto shape = servedShape(true);
    shape.n = 1;
    shape.input = {4, 4};
    const auto flat = wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5, 1);
    shape.c = 15360;
    shape.k = 15360; // 15360^2 x 9 = 2.12e9 elements, under 2^31
    EXPECT_TRUE(serves(shape, flat));
    shape.c = 16384;
    shape.k = 16384; // 16384^2 x 9 = 2.42e9 elements, past 2^31
    EXPECT_FALSE(serves(shape, flat));
}

TEST_F(TestJitkcConvWrwEngine, AccuracyFloorIsGfx1250F32OnItsPackedLayout)
{
    // Loop 10 serves f32 on gfx1250 only (the original's qualification), each layout knob its own
    // packed layout; every other change declines alone.
    const auto cf = accurateKernel(0, ACCURATE_TILE_16);
    const auto cl = accurateKernel(1, ACCURATE_TILE_16);
    const auto nchw = servedShape(false, DataType::FLOAT);
    const auto nhwc = servedShape(true, DataType::FLOAT);
    EXPECT_TRUE(serves(nchw, cf, "gfx1250"));
    EXPECT_TRUE(serves(nhwc, cl, "gfx1250"));
    EXPECT_TRUE(serves(nchw, accurateKernel(0, ACCURATE_TILE_8), "gfx1250"));
    EXPECT_FALSE(serves(nhwc, cf, "gfx1250")); // layout
    EXPECT_FALSE(serves(nchw, cl, "gfx1250"));
    EXPECT_FALSE(serves(nchw, cf, "gfx950")); // target
    EXPECT_FALSE(serves(nchw, cf, "gfx1201"));
    // 16-bit: neither the graph's dtype on an f32 kernel nor a 16-bit loop 10 kernel.
    EXPECT_FALSE(serves(servedShape(false, DataType::HALF), cf, "gfx1250"));
    EXPECT_FALSE(serves(
        servedShape(false, DataType::HALF), accurateKernel(0, ACCURATE_TILE_16, "f16"), "gfx1250"));
    // A tile outside the original's (8 or 16 channels, 32 or 64 positions): 32 x 32 channels.
    EXPECT_FALSE(serves(nchw, accurateKernel(0, 32032110032), "gfx1250"));
    // Strided spatial views and odd channel counts are runtime: a 3x3 stride-2 dilation-2 problem and
    // 5 x 7 channels in 3-D, both layouts.
    auto odd = servedShape(false, DataType::FLOAT);
    odd.c = 5;
    odd.k = 7;
    odd.input = {6, 9, 11};
    odd.filter = {3, 3, 3};
    odd.prePadding = {1, 1, 1};
    odd.postPadding = {1, 1, 1};
    odd.stride = {1, 2, 2};
    odd.dilation = {1, 2, 1};
    EXPECT_TRUE(serves(odd, cf, "gfx1250"));
    odd.channelsLast = true;
    EXPECT_TRUE(serves(odd, cl, "gfx1250"));
}

TEST_F(TestJitkcConvWrwEngine, AccuracyFloorRanksLastWithF64Workspace)
{
    // The original's priority -10000: below every other loop's score (FMA tiles score 1 or more);
    // its workspace is the plan's f64 partials.
    const auto shape = servedShape(false, DataType::FLOAT);
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)),
                               deviceOf("gfx1250", 304));
    const auto pack = wrwPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel = accurateKernel(0, ACCURATE_TILE_16);
    const double accurate = scoreKernel(pack, fixture.context(), kernel, *bound);
    EXPECT_GT(accurate, 0.0);
    EXPECT_LT(accurate, 1.0);
    auto fma = kernel;
    fma.metadata["loop"] = int64_t{9};
    EXPECT_GT(scoreKernel(pack, fixture.context(), fma, *bound), accurate);
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel),
              static_cast<size_t>(2 * 9 * 32 * 32 * 8));
}

TEST_F(TestJitkcConvWrwEngine, Gfx908TakesBf16OnlyOnItsOwnAtom)
{
    // gfx908 has no K-packed bf16 MFMA: bf16 runs there on the 32x32x4 atom, and only there.
    const auto bf16 = servedShape(true, DataType::BFLOAT16);
    const auto packed = wrwKernel("bf16", "mfma32", 1, GENERIC_TILE_CL, 5);
    const auto cdna1 = wrwKernel("bf16", "mfma32k4", 1, GENERIC_TILE_CL, 5);
    EXPECT_FALSE(serves(bf16, packed, "gfx908"));
    EXPECT_TRUE(serves(bf16, cdna1, "gfx908"));
    EXPECT_TRUE(serves(bf16, packed, "gfx90a"));
    EXPECT_FALSE(serves(bf16, cdna1, "gfx90a"));
    EXPECT_TRUE(
        serves(servedShape(true), wrwKernel("f16", "mfma32", 1, GENERIC_TILE_CL, 5), "gfx908"));
}

// ---------------------------------------------------------------------------
// The TF32-class sibling (jitkc:conv_wrw_tf32)
// ---------------------------------------------------------------------------

/// A 3x3 f32 problem of c input and k output channels on 12 x 12 (padding 1).
ConvShape tf32Shape(int64_t c, int64_t k, bool channelsLast = false)
{
    auto shape = servedShape(channelsLast, DataType::FLOAT);
    shape.c = c;
    shape.k = k;
    return shape;
}

TEST(TestJitkcConvWrwTf32, SplitsThenRunsTheBf16LoopOnThreeCopies)
{
    // conv_tf32_split writes x [hi | hi' | lo] and dy [hi | lo | hi'], whole tensors, into "xs" and
    // "ys"; the main launch reads them as 3 x 2 images: 3 x 2 x 12 tracks of 14 rows (12 + 2) a
    // channel tile, so its steps and splits are those of a batch of 6.
    const auto problem = parse(tf32Shape(256, 64));
    ASSERT_TRUE(problem.has_value());
    const auto kernel = tf32Kernel("wmma125", 0, 64064220064, 3, 3, 1);
    EXPECT_TRUE(jitkc_conv::wrwIsTf32(kernel));
    EXPECT_FALSE(jitkc_conv::wrwIsTf32(wrwKernel("f32", "mfma32", 0, GENERIC_TILE_CF, 2)));
    EXPECT_EQ(jitkc_conv::wrwLaunchProblem(*problem, kernel).n, 6);
    const auto shape = jitkc_conv::wrwPlanShape(*problem, kernel, 304);
    ASSERT_TRUE(shape.has_value());
    EXPECT_EQ(shape->steps, 6 * 14);
    const auto plan = jitkc_conv::wrwPlan(*problem, kernel, 304);
    ASSERT_EQ(plan.launches.size(), 3u);
    ASSERT_EQ(plan.workspace.size(), 3u);
    EXPECT_EQ(plan.workspace[0].name, "xs");
    EXPECT_EQ(plan.workspace[0].bytes, 3 * 2 * 256 * 144 * 2);
    EXPECT_EQ(plan.workspace[1].name, "ys");
    EXPECT_EQ(plan.workspace[1].bytes, 3 * 2 * 64 * 144 * 2);
    EXPECT_EQ(plan.workspace[2].name, "partials");
    EXPECT_EQ(plan.workspace[2].bytes, shape->splits * 9 * 64 * 256 * 4);

    const auto& split = plan.launches[0];
    EXPECT_EQ(split.auxiliary, "conv_tf32_split");
    ASSERT_EQ(split.pointers.size(), 4u);
    EXPECT_EQ(split.pointers[0].param, "a_src");
    EXPECT_EQ(split.pointers[0].operand, ConvOperand::X);
    EXPECT_TRUE(split.pointers[0].region.empty());
    EXPECT_EQ(split.pointers[1].region, "xs");
    EXPECT_EQ(split.pointers[2].param, "b_src");
    EXPECT_EQ(split.pointers[2].operand, ConvOperand::Y);
    EXPECT_EQ(split.pointers[3].region, "ys");
    std::map<std::string, int64_t> ints(split.ints.begin(), split.ints.end());
    EXPECT_EQ(ints["a_outer"], 1);
    EXPECT_EQ(ints["a_cg"], 2);
    EXPECT_EQ(ints["a_inner"], 256 * 144);
    EXPECT_EQ(ints["a_pattern"], jitkc_conv::WRW_TF32_X_PATTERN);
    EXPECT_EQ(ints["b_inner"], 64 * 144);
    EXPECT_EQ(ints["b_pattern"], jitkc_conv::WRW_TF32_DY_PATTERN);
    EXPECT_EQ(jitkc_conv::WRW_TF32_X_PATTERN, 0 | 2 << 2 | 1 << 4);
    EXPECT_EQ(jitkc_conv::WRW_TF32_DY_PATTERN, 0 | 1 << 2 | 2 << 4);

    const auto& main = plan.launches[1];
    EXPECT_TRUE(main.auxiliary.empty());
    EXPECT_EQ(main.pointers[0].param, "x");
    EXPECT_EQ(main.pointers[0].region, "xs");
    EXPECT_EQ(main.pointers[1].param, "y");
    EXPECT_EQ(main.pointers[1].region, "ys");
    EXPECT_EQ(main.pointers[2].region, "partials");
    const auto mainInt = [&](const std::string& name) {
        const auto it = std::find_if(
            main.ints.rbegin(), main.ints.rend(), [&](const auto& v) { return v.first == name; });
        return it == main.ints.rend() ? int64_t{-1} : it->second;
    };
    EXPECT_EQ(mainInt("N"), 6);
    EXPECT_EQ(mainInt("direct"), 0);
    // The reduce writes f32 dw.
    EXPECT_EQ(std::get<std::string>(plan.launches[2].knobs.at("dtype")), "f32");
}

TEST(TestJitkcConvWrwTf32, MatrixCoreRingTakesOneBlockAUnit)
{
    // 16 images, 256 channels in and out, 3x3 on 40 x 40: the 128 x 64 ring tile's 8 blocks over
    // 3 x 16 images of 42-row tracks (2016 steps), 256 units. On CDNA the ring plans 1 block a unit,
    // as the original's three-bf16 catalog ships it: 32 splits of 63 steps (2 a unit: 63 of 32).
    // The WMMA ring and the 4-wave CDNA ring (two blocks a CU) keep the ring rule of 2.
    auto shapeIn = tf32Shape(256, 256);
    shapeIn.n = 16;
    shapeIn.input = {40, 40};
    const auto problem = parse(shapeIn);
    ASSERT_TRUE(problem.has_value());
    const auto mfma = jitkc_conv::wrwPlanShape(
        *problem, tf32Kernel("mfma32k16", 0, 128064420064, 3, 3, 1), 256);
    ASSERT_TRUE(mfma.has_value());
    EXPECT_EQ(mfma->steps, 2016);
    EXPECT_EQ(mfma->blocksXY, 8);
    EXPECT_EQ(mfma->stepsPerSplit, 63);
    EXPECT_EQ(mfma->splits, 32);
    const auto wmma
        = jitkc_conv::wrwPlanShape(*problem, tf32Kernel("wmma125", 0, 128064420064, 3, 3, 1), 256);
    ASSERT_TRUE(wmma.has_value());
    EXPECT_EQ(wmma->stepsPerSplit, 32);
    EXPECT_EQ(wmma->splits, 63);
    // 64 x 64 x 32 at 2 x 2 waves: 16 blocks, 4032 steps (two 32-position chunks a row): 32 splits of
    // 126 at 2 a unit (16 at 1).
    const auto fourWaves
        = jitkc_conv::wrwPlanShape(*problem, tf32Kernel("mfma32k16", 0, 64064220032, 3, 3, 1), 256);
    ASSERT_TRUE(fourWaves.has_value());
    EXPECT_EQ(fourWaves->blocksXY, 16);
    EXPECT_EQ(fourWaves->steps, 4032);
    EXPECT_EQ(fourWaves->splits, 32);
}

TEST(TestJitkcConvWrwTf32, OneSplitWritesF32DwFromTheMainLaunch)
{
    // A stem of one output row (3 x 8 positions over the copies): one split, so the main launch
    // writes f32 dw itself after the split; no partials and no reduce.
    auto shapeIn = tf32Shape(3, 32);
    shapeIn.n = 1;
    shapeIn.input = {1, 8};
    const auto problem = parse(shapeIn);
    ASSERT_TRUE(problem.has_value());
    const auto plan
        = jitkc_conv::wrwPlan(*problem, tf32Kernel("wmma125", 0, 32004210064, 3, 3, 1, 6), 304);
    ASSERT_EQ(plan.launches.size(), 2u);
    EXPECT_EQ(plan.launches[0].auxiliary, "conv_tf32_split");
    ASSERT_EQ(plan.workspace.size(), 2u);
    const auto& main = plan.launches[1];
    EXPECT_EQ(main.pointers[3].param, "grad_w");
    EXPECT_EQ(main.pointers[3].operand, ConvOperand::W);
    EXPECT_NE(std::find(main.ints.begin(),
                        main.ints.end(),
                        std::make_pair(std::string("direct"), int64_t{1})),
              main.ints.end());
}

TEST_F(TestJitkcConvWrwEngine, Tf32ServesWhereTheOriginalMeasuredItFaster)
{
    const auto tf32 = wrwTf32Pack();
    // gfx1250 (the gfx12 rule): at most 4 input channels a group, or 256 or more with 9 taps or more.
    const auto ring125 = tf32Kernel("wmma125", 0, 64064220064, 3, 3, 1);
    EXPECT_TRUE(serves(tf32Shape(256, 64), ring125, "gfx1250", tf32));
    EXPECT_FALSE(serves(tf32Shape(128, 64), ring125, "gfx1250", tf32));
    EXPECT_FALSE(serves(tf32Shape(256, 64, true), ring125, "gfx1250", tf32)); // layout
    EXPECT_FALSE(serves(tf32Shape(256, 64), ring125, "gfx942", tf32)); // atom
    {
        auto stem = tf32Shape(3, 32);
        const auto rows = tf32Kernel("wmma125", 0, 32004210064, 3, 3, 1, 6);
        EXPECT_TRUE(serves(stem, rows, "gfx1250", tf32));
        stem.c = 8;
        EXPECT_FALSE(serves(stem, rows, "gfx1250", tf32));
    }
    // gfx942 and gfx950: unit strides, 9 taps or more, 128 or more input and 64 or more output
    // channels a group; never gfx90a.
    const auto ring942 = tf32Kernel("mfma32", 0, 64064220032, 3, 3, 1);
    EXPECT_TRUE(serves(tf32Shape(128, 64), ring942, "gfx942", tf32));
    EXPECT_TRUE(serves(tf32Shape(128, 64), ring942, "gfx950", tf32));
    EXPECT_FALSE(serves(tf32Shape(64, 64), ring942, "gfx942", tf32));
    EXPECT_FALSE(serves(tf32Shape(128, 32), ring942, "gfx942", tf32));
    EXPECT_FALSE(serves(tf32Shape(128, 64), ring942, "gfx90a", tf32));
    {
        auto oneTap = tf32Shape(128, 64);
        oneTap.filter = {1, 3};
        oneTap.prePadding = {0, 1};
        oneTap.postPadding = {0, 1};
        auto rowKernel = tf32Kernel("mfma32", 0, 64064220032, 1, 3, 1);
        EXPECT_FALSE(serves(oneTap, rowKernel, "gfx942", tf32)); // 3 taps
    }
    {
        // The direct loop's three-bf16 configs (loop 5, gfx950 only): packed channels-last.
        auto direct = tf32Kernel("mfma16k32", 2, 128064420032, 3, 3, 1, 5);
        direct.metadata["wq"] = int64_t{1};
        direct.metadata["ns"] = int64_t{3};
        direct.metadata["xcd"] = int64_t{1};
        EXPECT_TRUE(serves(tf32Shape(128, 64, true), direct, "gfx950", tf32));
        EXPECT_FALSE(serves(tf32Shape(128, 64, false), direct, "gfx950", tf32)); // layout
        EXPECT_FALSE(serves(tf32Shape(128, 64, true), direct, "gfx942", tf32)); // atom
        EXPECT_FALSE(serves(tf32Shape(64, 64, true), direct, "gfx950", tf32)); // admission
    }
    // f32 graphs only.
    EXPECT_FALSE(serves(servedShape(false, DataType::BFLOAT16), ring125, "gfx1250", tf32));
}

TEST(TestJitkcConvWrwTf32, DescriptorFollowsConvWrw)
{
    // conv_wrw_tf32's lets, constraints, applicability and launch are conv_wrw's with dtype read as
    // bf16 (its kernel multiplies the bf16 copies), plus its own three-bf16 rows: no drift between
    // the descriptors.
    const auto dir = wrwDirectory();
    if(dir.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    std::ifstream baseFile(dir / "conv_wrw.jitkcd.json");
    std::ifstream tf32File(dir / "conv_wrw_tf32.jitkcd.json");
    const auto base = nlohmann::json::parse(baseFile);
    const auto tf32 = nlohmann::json::parse(tf32File);
    const auto asBf16 = [](std::string e) {
        const std::pair<std::string, std::string> rules[] = {{R"(dtype == "bf16")", "true"},
                                                             {R"(dtype != "bf16")", "false"},
                                                             {R"(dtype == "f32")", "false"},
                                                             {R"(dtype != "f32")", "true"},
                                                             {R"(dtype == "f16")", "false"},
                                                             {R"(dtype != "f16")", "true"}};
        for(const auto& [from, to] : rules)
        {
            for(size_t at = e.find(from); at != std::string::npos; at = e.find(from, at))
            {
                e.replace(at, from.size(), to);
            }
        }
        return e;
    };
    for(auto it = base["let"].begin(); it != base["let"].end(); ++it)
    {
        const auto& own = tf32["let"].at(it.key());
        if(it.value().is_string())
        {
            EXPECT_EQ(own.get<std::string>(), asBf16(it.value().get<std::string>())) << it.key();
        }
        else
        {
            EXPECT_EQ(own.at("expr").get<std::string>(),
                      asBf16(it.value().at("expr").get<std::string>()))
                << it.key();
        }
    }
    EXPECT_EQ(tf32["let"].size(), base["let"].size());
    const auto contains = [](const nlohmann::json& list, const std::string& e) {
        return std::find(list.begin(), list.end(), e) != list.end();
    };
    for(const auto& c : base["constraints"])
    {
        EXPECT_TRUE(contains(tf32["constraints"], asBf16(c.get<std::string>()))) << c;
    }
    for(const auto& a : base["applicability"])
    {
        EXPECT_TRUE(contains(tf32["applicability"], asBf16(a.get<std::string>()))) << a;
    }
    EXPECT_EQ(tf32["constraints"].size(), base["constraints"].size() + 3);
    EXPECT_EQ(tf32["applicability"].size(), base["applicability"].size() + 1);
    EXPECT_EQ(tf32["launch"], base["launch"]);
    EXPECT_EQ(tf32["kernel"], base["kernel"]);
    EXPECT_EQ(tf32["hipdnn"]["numerical_notes"], nlohmann::json::array({"tensor_core"}));
}

// ---------------------------------------------------------------------------
// Order
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWrwOrder, RanksBeforeTheNaiveBackwardWeightsFloor)
{
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_wrw");
    const auto wrw = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_wrw");
    const auto tf32 = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_wrw_tf32");
    std::vector<int64_t> ids{naive, 0x41, tf32, wrw};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(std::find(ids.begin(), ids.end(), wrw), std::find(ids.begin(), ids.end(), naive));
    EXPECT_LT(std::find(ids.begin(), ids.end(), tf32), std::find(ids.begin(), ids.end(), naive));
}

std::ptrdiff_t positionOf(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

// Depthwise backward weights goes to the VALU engines ahead of conv_wrw, the group VALU engine
// first on channels-first graphs and the depthwise VALU engine first on channels-last ones. The
// names are literals, so no constant or table edit can make these pass.
TEST(TestJitkcConvWrwOrder, DepthwiseGoesToTheValuEngineOfItsLayout)
{
    const auto wrw = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_wrw");
    const auto gv = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_group_valu_wrw");
    const auto dwv = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_depthwise_valu_wrw");
    const auto orderFor = [&](const ConvShape& shape, bool withGraph) {
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)));
        std::vector<int64_t> ids{wrw, 0x41, dwv, gv};
        hip_kernel_provider::core::applyEngineOrderRules(
            ids, withGraph ? &fixture.context().graph : nullptr);
        return ids;
    };
    auto depthwise = servedShape(false);
    depthwise.groups = 32;
    const auto cf = orderFor(depthwise, true);
    EXPECT_LT(positionOf(cf, gv), positionOf(cf, dwv));
    EXPECT_LT(positionOf(cf, dwv), positionOf(cf, wrw));
    depthwise.channelsLast = true;
    const auto cl = orderFor(depthwise, true);
    EXPECT_LT(positionOf(cl, dwv), positionOf(cl, gv));
    EXPECT_LT(positionOf(cl, dwv), positionOf(cl, wrw));
    // A dense graph: the group VALU engine keeps its place after conv_wrw.
    const auto dense = orderFor(servedShape(false), true);
    EXPECT_LT(positionOf(dense, wrw), positionOf(dense, gv));
    // Without the graph only the unconditioned rule applies.
    depthwise.channelsLast = false;
    const auto unknown = orderFor(depthwise, false);
    EXPECT_LT(positionOf(unknown, dwv), positionOf(unknown, wrw));
    EXPECT_LT(positionOf(unknown, wrw), positionOf(unknown, gv));
}

// ---------------------------------------------------------------------------
// Width fold (a width stride dividing the filter width: patchify layers)
// ---------------------------------------------------------------------------

/// A patchify layer: 3 input channels, an f x f filter at stride f, no padding, bf16.
ConvShape patchifyShape(int64_t f, int64_t width, bool channelsLast, int64_t k = 64)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 3;
    shape.k = k;
    shape.input = {width, width};
    shape.filter = {f, f};
    shape.prePadding = {0, 0};
    shape.postPadding = {0, 0};
    shape.stride = {f, f};
    shape.channelsLast = channelsLast;
    shape.dataType = DataType::BFLOAT16;
    return shape;
}

/// The row ring of unit filter width and width stride (one ring row: a height-strided ring), with the fold's
/// auxiliaries beside the engine's reduces.
hipdnn_plugin_sdk::ingestor::KernelDefinition
    foldKernel(int64_t layout, int64_t loop = 1, const std::string& dtype = "bf16")
{
    auto kernel = ringKernel(dtype, "mfma32", layout, GENERIC_TILE_CL, 1, 1, 1, 1);
    kernel.metadata["loop"] = loop;
    kernel.metadata[std::string(jitkc_conv::AUXILIARIES_FIELD)] = std::string(
        R"({"conv_split_reduce":)"
        R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json",)"
        R"("conv_wrw_reduce_tile":"../conv_wrw_reduce_tile/conv_wrw_reduce_tile.jitkcd.json",)"
        R"("conv_wrw_reduce_deep":"../conv_wrw_reduce_deep/conv_wrw_reduce_deep.jitkcd.json",)"
        R"("conv_wrw_fold_x":"../conv_wrw_fold_x/conv_wrw_fold_x.jitkcd.json",)"
        R"("conv_wrw_reduce_fold":"../conv_wrw_reduce_fold/conv_wrw_reduce_fold.jitkcd.json"})");
    return kernel;
}

TEST(TestJitkcConvWrwFold, ChannelsFirstIsStagedShiftedByThePaddingsPhase)
{
    // 4-wide filter at width stride 2, padding 1 (phase 1) on a 13-wide f32 row: 2 folded taps at padding 0
    // over ceil((13 + 1) / 2) = 7 positions, staged as 8 (whole 16-byte vectors).
    auto shape = servedShape(false, DataType::FLOAT);
    shape.c = 5;
    shape.input = {6, 13};
    shape.filter = {3, 4};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.stride = {1, 2};
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto fold = jitkc_conv::wrwFoldOf(*problem);
    ASSERT_TRUE(fold.has_value());
    EXPECT_TRUE(fold->staged);
    EXPECT_EQ(fold->s, 2);
    EXPECT_EQ(fold->shift, 1);
    EXPECT_EQ(fold->pre, 0);
    EXPECT_EQ(fold->fw, 2);
    EXPECT_EQ(fold->pad, 0);
    const auto& v = fold->view;
    EXPECT_EQ(v.c, 10);
    EXPECT_EQ(v.in[2], 8);
    EXPECT_EQ(v.filter[2], 2);
    EXPECT_EQ(v.stride[2], 1);
    EXPECT_EQ(v.prePadding[2], 0);
    EXPECT_EQ(v.out, problem->out); // dy is the graph's
    EXPECT_EQ(v.xStrides[4], 1);
    EXPECT_EQ(v.xStrides[3], 8);
    EXPECT_EQ(v.xStrides[1], 6 * 8);
    EXPECT_EQ(v.xStrides[0], 10 * 6 * 8);
    EXPECT_EQ(fold->stagedBytes, 2 * 10 * 6 * 8 * 4);
}

TEST(TestJitkcConvWrwFold, ChannelsLastIsReadInPlaceWithCeilPadding)
{
    // In place: padding 1 folds to ceil(1 / 2) = 1, ceil((4 - 1) / 2) + 1 = 3 folded taps (the fold reduce drops
    // the ones outside the filter); only x's width stride changes.
    auto shape = servedShape(true);
    shape.c = 8;
    shape.input = {6, 12};
    shape.filter = {3, 4};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.stride = {1, 2};
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto fold = jitkc_conv::wrwFoldOf(*problem);
    ASSERT_TRUE(fold.has_value());
    EXPECT_FALSE(fold->staged);
    EXPECT_EQ(fold->shift, 0);
    EXPECT_EQ(fold->pre, 1);
    EXPECT_EQ(fold->fw, 3);
    EXPECT_EQ(fold->pad, 1);
    EXPECT_EQ(fold->stagedBytes, 0);
    const auto& v = fold->view;
    EXPECT_EQ(v.c, 16);
    EXPECT_EQ(v.in[2], 6);
    EXPECT_EQ(v.xStrides[1], 1);
    EXPECT_EQ(v.xStrides[4], 16);
    EXPECT_EQ(v.xStrides[3], problem->xStrides[3]);
    EXPECT_EQ(v.xStrides[0], problem->xStrides[0]);
}

// Each refusal changes one field of a folded problem.
TEST(TestJitkcConvWrwFold, DeclinesEachFieldAlone)
{
    const auto base = patchifyShape(4, 32, false);
    const auto folds = [](const ConvShape& shape) {
        const auto problem = parse(shape);
        return problem.has_value() && jitkc_conv::wrwFoldOf(*problem).has_value();
    };
    ASSERT_TRUE(folds(base));
    {
        auto unit = base; // no width stride to fold
        unit.stride = {4, 1};
        EXPECT_FALSE(folds(unit));
    }
    {
        auto ragged = base; // the stride does not divide the filter width
        ragged.filter = {4, 6};
        EXPECT_FALSE(folds(ragged));
    }
    {
        auto dilated = base; // width dilation
        dilated.dilation = {1, 2};
        EXPECT_FALSE(folds(dilated));
    }
    {
        auto grouped = base; // groups
        grouped.c = 4;
        grouped.groups = 2;
        EXPECT_FALSE(folds(grouped));
        grouped.groups = 1;
        EXPECT_TRUE(folds(grouped));
    }
    {
        auto cl = patchifyShape(4, 32, true); // channels-last: the width a multiple of the stride
        EXPECT_TRUE(folds(cl));
        cl.input = {32, 30};
        cl.postPadding = {0, 2};
        EXPECT_FALSE(folds(cl));
        auto cf = cl; // channels-first is staged: any width
        cf.channelsLast = false;
        EXPECT_TRUE(folds(cf));
    }
}

TEST(TestJitkcConvWrwFold, OnlyRowLoopsOfUnitWidthStrideFold)
{
    const auto problem = parse(patchifyShape(4, 32, false));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(jitkc_conv::wrwFoldFor(*problem, foldKernel(0)).has_value());
    EXPECT_TRUE(jitkc_conv::wrwFoldFor(*problem, foldKernel(0, 0)).has_value());
    auto strided = foldKernel(0);
    strided.metadata["sw"] = int64_t{2};
    EXPECT_FALSE(jitkc_conv::wrwFoldFor(*problem, strided).has_value());
    EXPECT_FALSE(jitkc_conv::wrwFoldFor(*problem, foldKernel(0, 8)).has_value());
    // The TF32-class sibling's operands are its split copies: never folded (the original's noFold).
    EXPECT_FALSE(jitkc_conv::wrwFoldFor(*problem, tf32Kernel("mfma32", 0, GENERIC_TILE_CL, 1, 1, 1))
                     .has_value());
    // The main launch runs the folded problem.
    const auto view = jitkc_conv::wrwLaunchProblem(*problem, foldKernel(0));
    EXPECT_EQ(view.c, 12);
    EXPECT_EQ(view.stride[2], 1);
}

TEST(TestJitkcConvWrwFold, StagesThenRunsTheFoldedProblemThenTheFoldReduce)
{
    auto shape = patchifyShape(4, 32, false);
    shape.mode = data_objects::ConvMode::CONVOLUTION;
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlan(*problem, foldKernel(0), 304);
    ASSERT_EQ(plan.launches.size(), 3u);
    const auto& stage = plan.launches[0];
    const auto& main = plan.launches[1];
    const auto& reduce = plan.launches[2];
    EXPECT_EQ(stage.auxiliary, "conv_wrw_fold_x");
    EXPECT_EQ(intOfLaunch(stage, "rows"), 2 * 3 * 32);
    EXPECT_EQ(intOfLaunch(stage, "planes_c"), 3 * 32);
    EXPECT_EQ(intOfLaunch(stage, "W"), 32);
    EXPECT_EQ(intOfLaunch(stage, "U"), 8);
    EXPECT_EQ(intOfLaunch(stage, "s"), 4);
    EXPECT_EQ(intOfLaunch(stage, "shift"), 0);
    ASSERT_EQ(stage.pointers.size(), 2u);
    EXPECT_EQ(stage.pointers[1].region, "folded_x");
    // The main launch: the staged x, partials at every split count (dw never stored by it), cross-correlation.
    EXPECT_TRUE(main.auxiliary.empty());
    EXPECT_EQ(main.pointers[0].param, "x");
    EXPECT_EQ(main.pointers[0].region, "folded_x");
    EXPECT_EQ(main.pointers[2].region, "partials");
    EXPECT_EQ(intOfLaunch(main, "direct"), 0);
    EXPECT_EQ(intOfLaunch(main, "flip"), 0);
    EXPECT_EQ(intOfLaunch(main, "C"), 12);
    EXPECT_EQ(intOfLaunch(main, "W"), 8);
    EXPECT_EQ(intOfLaunch(main, "S"), 1);
    EXPECT_EQ(intOfLaunch(main, "stride_w"), 1);
    EXPECT_EQ(reduce.auxiliary, "conv_wrw_reduce_fold");
    EXPECT_EQ(intOfLaunch(reduce, "cf"), 12);
    EXPECT_EQ(intOfLaunch(reduce, "C"), 3);
    EXPECT_EQ(intOfLaunch(reduce, "S"), 4);
    EXPECT_EQ(intOfLaunch(reduce, "fw"), 1);
    EXPECT_EQ(intOfLaunch(reduce, "fs"), 4);
    EXPECT_EQ(intOfLaunch(reduce, "flip"), 1); // the fold reduce reflects the graph's taps
    const auto shapeOf = jitkc_conv::wrwPlanShape(*problem, foldKernel(0), 304);
    ASSERT_TRUE(shapeOf.has_value());
    EXPECT_EQ(intOfLaunch(reduce, "splits"), shapeOf->splits);
    EXPECT_EQ(shapeOf->partialElems, 4 * 64 * 12); // folded taps x K x folded channels
    ASSERT_EQ(plan.workspace.size(), 2u);
    EXPECT_EQ(plan.workspace[0].name, "partials");
    EXPECT_EQ(plan.workspace[0].bytes, shapeOf->splits * shapeOf->partialElems * 4);
    EXPECT_EQ(plan.workspace[1].name, "folded_x");
    EXPECT_EQ(plan.workspace[1].bytes, 2 * 12 * 32 * 8 * 2);
}

TEST(TestJitkcConvWrwFold, ChannelsLastRunsInPlace)
{
    const auto problem = parse(patchifyShape(16, 64, true));
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::wrwPlan(*problem, foldKernel(1), 304);
    ASSERT_EQ(plan.launches.size(), 2u);
    EXPECT_TRUE(plan.launches[0].pointers[0].region.empty()); // x itself
    EXPECT_EQ(intOfLaunch(plan.launches[0], "x_sw"), 48);
    EXPECT_EQ(plan.launches[1].auxiliary, "conv_wrw_reduce_fold");
    ASSERT_EQ(plan.workspace.size(), 1u);
}

TEST_F(TestJitkcConvWrwEngine, FoldServesPatchifyLayersAsTheOriginal)
{
    // Patchify bf16: the 4x4 stride-4 layer channels-first (staged); the 16x16 stride-16 layer in both layouts.
    EXPECT_TRUE(serves(patchifyShape(4, 32, false), foldKernel(0)));
    EXPECT_TRUE(serves(patchifyShape(16, 64, false), foldKernel(0)));
    EXPECT_TRUE(serves(patchifyShape(16, 64, true), foldKernel(1)));
    EXPECT_TRUE(serves(patchifyShape(4, 32, false), foldKernel(0, 0))); // output rows too
    // Channels-last 4x4: 12 folded channels are no whole vectors (the original declines it too).
    EXPECT_FALSE(serves(patchifyShape(4, 32, true), foldKernel(1)));
    // Without the fold (width stride 1 vectors against a strided width) nothing else takes it.
    auto unfolded = foldKernel(0);
    unfolded.metadata["sw"] = int64_t{2};
    EXPECT_FALSE(serves(patchifyShape(4, 32, false), unfolded));
    // A width dilation is not folded, so the unit-stride vector declines it.
    auto dilated = patchifyShape(4, 32, false);
    dilated.filter = {4, 2};
    dilated.stride = {4, 2};
    EXPECT_TRUE(serves(dilated, foldKernel(0)));
    dilated.dilation = {1, 2};
    dilated.input = {32, 33};
    EXPECT_FALSE(serves(dilated, foldKernel(0)));
}

TEST_F(TestJitkcConvWrwEngine, FoldWorkspaceIsPartialsAndTheStagedX)
{
    const auto shape = patchifyShape(4, 32, false);
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)),
                               deviceOf("gfx950", 304));
    const auto pack = wrwPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel = foldKernel(0);
    const auto problem = parse(shape);
    ASSERT_TRUE(problem.has_value());
    const auto planShape = jitkc_conv::wrwPlanShape(*problem, kernel, 304);
    ASSERT_TRUE(planShape.has_value());
    const int64_t partials = planShape->splits * planShape->partialElems * 4;
    const int64_t aligned = (partials + jitkc_conv::WORKSPACE_ALIGNMENT - 1)
                            / jitkc_conv::WORKSPACE_ALIGNMENT * jitkc_conv::WORKSPACE_ALIGNMENT;
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel),
              static_cast<size_t>(aligned + 2 * 12 * 32 * 8 * 2));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
