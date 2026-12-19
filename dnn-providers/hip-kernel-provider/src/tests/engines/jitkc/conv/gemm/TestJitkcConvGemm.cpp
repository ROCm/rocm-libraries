// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <nlohmann/json.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/common/JitkcConvXf32.hpp"
#include "engines/jitkc/conv/gemm/JitkcConvGemm.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvGemm.cpp
 * @brief Host-only checks of jitkc:conv_gemm_{fwd,bwd}: the graphs they accept (NHWC and NCHW,
 *        1-D / 2-D / 3-D, every element type, dilation and convolution mode, which do not change
 *        a 1x1 problem), one mutation-checked refusal per field the engines gate on (the same
 *        graph without the mutation is accepted), the planner (layout, vector widths, split count,
 *        the reduce's launch and epilogue hook), the descriptors' own limits through the kernel
 *        matcher (no compile), the score and the order after the provider's other conv engines;
 *        the TF32-class siblings jitkc:conv_gemm_{fwd,bwd}_{tf32,xf32} (f32 graphs only, their
 *        atoms' targets, bf16x3's split launch and tripled reduction, or its in-register form on
 *        gfx11 / gfx12, the tensor_core note).
 *        No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;

constexpr std::array<ConvDirection, 2> DIRECTIONS
    = {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA};

std::string gemmName(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_gemm_fwd" : "conv_gemm_bwd";
}

/// The engines' forms: the exact engines and the TF32-class siblings (descriptor and engine name suffixes).
constexpr std::array<const char*, 3> FORMS = {"", "_tf32", "_xf32"};

PackSymbols gemmPack(ConvDirection direction, const std::string& form = "")
{
    static const std::array<std::array<std::string, 5>, 6> s_symbols = [] {
        std::array<std::array<std::string, 5>, 6> symbols{};
        for(size_t i = 0; i < 6; ++i)
        {
            const auto name
                = gemmName(i % 2 == 0 ? ConvDirection::FORWARD : ConvDirection::BACKWARD_DATA)
                  + FORMS.at(i / 2);
            symbols.at(i) = {"jitkc:" + name,
                             "jitkc." + name + ".graph_match",
                             "jitkc." + name + ".kernel_match",
                             "jitkc." + name + ".score",
                             "jitkc." + name + ".dispatch"};
        }
        return symbols;
    }();
    const auto formIndex
        = static_cast<size_t>(std::find(FORMS.begin(), FORMS.end(), form) - FORMS.begin());
    const auto& sym = s_symbols.at(2 * formIndex + (direction == ConvDirection::FORWARD ? 0 : 1));
    return {sym[0],
            sym[1],
            "",
            sym[2],
            sym[3],
            sym[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    properties.warpSize = arch.rfind("gfx1", 0) == 0 && arch.size() > 5 ? 32 : 64;
    return properties;
}

/// A pointwise layer of 64 -> 96 channels on 14 x 14 positions.
ConvShape pointwise(bool channelsLast = true)
{
    ConvShape shape;
    shape.c = 64;
    shape.k = 96;
    shape.input = {14, 14};
    shape.filter = {1, 1};
    shape.prePadding = {0, 0};
    shape.postPadding = {0, 0};
    shape.stride = {1, 1};
    shape.dilation = {1, 1};
    shape.channelsLast = channelsLast;
    shape.dataType = DataType::HALF;
    return shape;
}

std::filesystem::path gemmDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "gemm" / "kernels"
                     / "conv_gemm";
    if(std::filesystem::is_regular_file(directory / "conv_gemm_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

struct Knobs
{
    /// The descriptor: "" (exact), "_tf32" or "_xf32"; math the siblings' knob (bf16x3, xf32).
    std::string form;
    std::string math;
    /// bf16x3's operands knob ("bf16" or "f32"); empty: not set (the descriptor default).
    std::string operands;
    std::string dtype = "f16";
    std::string atom = "mma";
    std::string layout = "cl";
    int64_t bm = 128, bn = 64, bk = 32, wm = 2, wn = 2, stages = 2, split = 0, va = 8, vb = 8,
            chunk = 0;
};

hipdnn_plugin_sdk::ingestor::KernelDefinition gemmKernel(ConvDirection direction, const Knobs& k)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    const auto name = gemmName(direction) + k.form;
    kernel.name = name + "." + k.dtype + "." + k.atom + "." + std::to_string(k.bm) + "x"
                  + std::to_string(k.bn) + ".split" + std::to_string(k.split);
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    kernel.metadata = {{"dir", std::string(direction == ConvDirection::FORWARD ? "fwd" : "bwd")},
                       {"dtype", k.dtype},
                       {"layout", k.layout},
                       {"split", k.split},
                       {"atom", k.atom},
                       {"bm", k.bm},
                       {"bn", k.bn},
                       {"bk", k.bk},
                       {"wm", k.wm},
                       {"wn", k.wn},
                       {"stages", k.stages},
                       {"va", k.va},
                       {"vb", k.vb},
                       {"chunk", k.chunk}};
    if(!k.math.empty())
    {
        kernel.metadata["math"] = k.math;
    }
    if(!k.operands.empty())
    {
        kernel.metadata["operands"] = k.operands;
    }
    if(k.form == "_tf32")
    {
        // The auxiliary kernels as `jitkc hipdnn` names them in a packed UKD (paths relative to the descriptor's
        // directory): the bf16x3 plan's split launch is checked through conv_tf32_split's descriptor.
        kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = std::string(
            R"({"conv_split_reduce":"../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json",)"
            R"("conv_tf32_split":"../../../common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json"})");
    }
    kernel.originDirectory = gemmDirectory();
    // The conv root: the descriptors name the shared auxiliaries in common/kernels.
    kernel.treeRoot = jitkc_conv_tree_test::convTreeRoot(kernel.originDirectory);
    return kernel;
}

bool accepts(ConvDirection direction, const ConvGraphSpec& spec, const std::string& form = "")
{
    const GraphFixture fixture(buildGraph(spec));
    return matchesGraph(gemmPack(direction, form), fixture.context()).has_value();
}

// ---------------------------------------------------------------------------
// Graphs: accepted, and one mutation-checked refusal per gated field
// ---------------------------------------------------------------------------

TEST(TestJitkcConvGemmAdmits, PointwiseLayersInBothLayoutsRanksAndTypes)
{
    for(const auto direction : DIRECTIONS)
    {
        for(const bool cl : {true, false})
        {
            for(const auto dataType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
            {
                auto shape = pointwise(cl);
                shape.dataType = dataType;
                EXPECT_TRUE(accepts(direction, specFor(shape, direction)));
            }
            auto oneD = pointwise(cl);
            oneD.input = {40};
            oneD.filter = {1};
            oneD.prePadding = {0};
            oneD.postPadding = {0};
            oneD.stride = {1};
            oneD.dilation = {1};
            EXPECT_TRUE(accepts(direction, specFor(oneD, direction)));
            auto threeD = pointwise(cl);
            threeD.input = {3, 5, 6};
            threeD.filter = {1, 1, 1};
            threeD.prePadding = {0, 0, 0};
            threeD.postPadding = {0, 0, 0};
            threeD.stride = {1, 1, 1};
            threeD.dilation = {1, 1, 1};
            EXPECT_TRUE(accepts(direction, specFor(threeD, direction)));
            // Dilation and convolution mode do not change a 1x1 problem.
            auto dilated = pointwise(cl);
            dilated.dilation = {2, 3};
            dilated.mode = ConvMode::CONVOLUTION;
            EXPECT_TRUE(accepts(direction, specFor(dilated, direction)));
        }
    }
}

struct Refusal
{
    std::string name;
    std::function<void(ConvShape&)> shape;
    std::function<void(ConvGraphSpec&)> spec;
};

std::vector<Refusal> refusals()
{
    const auto noSpec = [](ConvGraphSpec&) {};
    const auto noShape = [](ConvShape&) {};
    return {
        {"Groups", [](ConvShape& s) { s.groups = 2; }, noSpec},
        {"FilterHeight",
         [](ConvShape& s) {
             s.filter = {3, 1};
             s.prePadding = {1, 0};
             s.postPadding = {1, 0};
         },
         noSpec},
        {"FilterWidth",
         [](ConvShape& s) {
             s.filter = {1, 2};
             s.postPadding = {0, 1};
         },
         noSpec},
        {"Stride", [](ConvShape& s) { s.stride = {1, 2}; }, noSpec},
        {"PrePadding",
         [](ConvShape& s) {
             s.prePadding = {1, 0};
             s.postPadding = {0, 0};
             s.input = {13, 14};
         },
         noSpec},
        {"PostPadding", [](ConvShape& s) { s.postPadding = {0, 1}; }, noSpec},
        {"MixedLayouts",
         noShape,
         [](ConvGraphSpec& s) {
             const bool channelsLast = s.x.strides[1] == 1;
             s.y.strides = packedStrides(s.y.dims, !channelsLast);
         }},
        {"PaddedX",
         noShape,
         [](ConvGraphSpec& s) {
             // channels-last: 8 padding elements a pixel; channels-first: 8 a batch (both slices
             // of a wider tensor)
             const auto& d = s.x.dims;
             if(s.x.strides[1] == 1)
             {
                 const int64_t row = d[1] + 8;
                 s.x.strides = {d[2] * d[3] * row, 1, d[3] * row, row};
             }
             else
             {
                 s.x.strides = {d[1] * d[2] * d[3] + 8, d[2] * d[3], d[3], 1};
             }
         }},
        {"FilterNotPackedKxC",
         noShape,
         [](ConvGraphSpec& s) { s.w.strides = {s.w.dims[1] + 4, 1, 1, 1}; }},
        {"PositionsPast31Bits",
         [](ConvShape& s) {
             s.n = int64_t{1} << 24;
             s.input = {16, 8};
         },
         noSpec},
        {"SizePast32Bits", [](ConvShape& s) { s.c = int64_t{1} << 31; }, noSpec},
    };
}

TEST(TestJitkcConvGemmRefuses, OneFieldAtATime)
{
    for(const auto direction : DIRECTIONS)
    {
        for(const bool cl : {true, false})
        {
            for(const auto& refusal : refusals())
            {
                SCOPED_TRACE(refusal.name);
                auto shape = pointwise(cl);
                ASSERT_TRUE(accepts(direction, specFor(shape, direction)));
                refusal.shape(shape);
                auto spec = specFor(shape, direction);
                refusal.spec(spec);
                const GraphFixture fixture(buildGraph(spec));
                // The shared parse accepts the graph: the refusal is this engine's.
                ASSERT_TRUE(jitkc_conv::parseConvProblem(fixture.context(), direction).has_value());
                EXPECT_FALSE(matchesGraph(gemmPack(direction), fixture.context()).has_value());
            }
        }
    }
}

TEST(TestJitkcConvGemmAdmits, LayoutOfThePackedActivations)
{
    for(const bool cl : {true, false})
    {
        const GraphFixture fixture(buildGraph(specFor(pointwise(cl), ConvDirection::FORWARD)));
        const auto problem
            = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD);
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(jitkc_conv::gemmLayoutOf(*problem),
                  cl ? jitkc_conv::GemmLayout::CHANNELS_LAST
                     : jitkc_conv::GemmLayout::CHANNELS_FIRST);
    }
    // One position an image: both layouts are the same packing; channels-last is chosen.
    auto single = pointwise(false);
    single.input = {1, 1};
    const GraphFixture fixture(buildGraph(specFor(single, ConvDirection::FORWARD)));
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(jitkc_conv::gemmLayoutOf(*problem), jitkc_conv::GemmLayout::CHANNELS_LAST);
}

TEST(TestJitkcConvGemmPlan, VectorWidthsAreTheWidestDividingLoads)
{
    EXPECT_EQ(jitkc_conv::gemmVectorFor(64, 2), 8);
    EXPECT_EQ(jitkc_conv::gemmVectorFor(64, 4), 4);
    EXPECT_EQ(jitkc_conv::gemmVectorFor(12, 2), 4);
    EXPECT_EQ(jitkc_conv::gemmVectorFor(49, 2), 1);
    EXPECT_EQ(jitkc_conv::gemmVectorFor(6, 4), 2);
    EXPECT_EQ(jitkc_conv::gemmVectorFor(3, 2), 1);
}

// ---------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------

std::optional<jitkc_conv::ConvProblem> problemOf(const GraphFixture& fixture,
                                                 ConvDirection direction)
{
    return jitkc_conv::parseConvProblem(fixture.context(), direction, nullptr, false);
}

int64_t intOf(const hipdnn_plugin_sdk::ingestor::MetadataValues& knobs, const std::string& name)
{
    for(const auto& [key, value] : knobs)
    {
        if(key == name)
        {
            if(const auto* i = std::get_if<int64_t>(&value))
            {
                return *i;
            }
        }
    }
    return -1;
}

std::string stringOf(const hipdnn_plugin_sdk::ingestor::MetadataValues& knobs,
                     const std::string& name)
{
    for(const auto& [key, value] : knobs)
    {
        if(key == name)
        {
            if(const auto* s = std::get_if<std::string>(&value))
            {
                return *s;
            }
        }
    }
    return {};
}

int64_t launchInt(const jitkc_conv::ConvLaunch& launch, const std::string& name)
{
    for(const auto& [key, value] : launch.ints)
    {
        if(key == name)
        {
            return value;
        }
    }
    return -1;
}

TEST(TestJitkcConvGemmPlan, SetsLayoutAndVectorsPerProblem)
{
    for(const auto direction : DIRECTIONS)
    {
        for(const bool cl : {true, false})
        {
            auto shape = pointwise(cl);
            shape.c = 12; // filter C and (forward) the reduction: 4-wide 16-bit loads
            shape.input = {7, 7}; // 49 positions an image: scalar loads along positions
            const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                       deviceOf("gfx942", 304));
            const auto problem = problemOf(fixture, direction);
            ASSERT_TRUE(problem.has_value());
            std::string why;
            const auto plan = jitkc_conv::gemmPlan(
                *problem, fixture.context(), gemmKernel(direction, {}), &why);
            ASSERT_EQ(plan.launches.size(), 1u) << why;
            const auto& knobs = plan.launches[0].knobs;
            EXPECT_EQ(stringOf(knobs, "layout"), cl ? "cl" : "cf");
            const bool forward = direction == ConvDirection::FORWARD;
            // A: the reduction (cl: forward C 12 -> 4, backward K 96 -> 8), else the filter's C (4).
            EXPECT_EQ(intOf(knobs, "va"), cl ? (forward ? 4 : 8) : 4);
            // B: the filter's C (cl: 4), else the positions of an image (49: 1).
            EXPECT_EQ(intOf(knobs, "vb"), cl ? 4 : 1);
            EXPECT_EQ(launchInt(plan.launches[0], "splits"), 1);
            EXPECT_TRUE(plan.workspace.empty());
        }
    }
}

TEST(TestJitkcConvGemmPlan, RasterDealsTheXcdsAndSizesTheL2Block)
{
    // (arch, units, XCDs, group): group = round(sqrt(units an L2 x bn / bm)) with 64 x 64 tiles; MI300A's 228
    // CUs are 6 XCDs of 38, MI308X's 80 are 4 of 20; gfx90a's L2 serves the whole die.
    struct Row
    {
        const char* arch;
        int units;
        int64_t xcds;
        int64_t group;
    };
    for(const Row& row : {Row{"gfx942", 304, 8, 6},
                          Row{"gfx942", 228, 6, 6},
                          Row{"gfx942", 80, 4, 4},
                          Row{"gfx942", 38, 1, 6},
                          Row{"gfx950", 256, 8, 6},
                          Row{"gfx90a", 110, 1, 10},
                          Row{"gfx90a", 104, 1, 10}})
    {
        SCOPED_TRACE(std::string(row.arch) + " " + std::to_string(row.units));
        for(const auto direction : DIRECTIONS)
        {
            auto shape = pointwise(true);
            shape.n = 8; // 1568 positions: 25 row tiles of 64
            const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                       deviceOf(row.arch, row.units));
            const auto problem = problemOf(fixture, direction);
            ASSERT_TRUE(problem.has_value());
            Knobs k;
            k.bm = 64;
            k.bn = 64;
            std::string why;
            const auto plan
                = jitkc_conv::gemmPlan(*problem, fixture.context(), gemmKernel(direction, k), &why);
            ASSERT_FALSE(plan.launches.empty()) << why;
            EXPECT_EQ(launchInt(plan.launches[0], "xcds"), row.xcds);
            EXPECT_EQ(launchInt(plan.launches[0], "group"), row.group);
        }
    }
    // A wide tile shortens the group (bn / bm 1 / 2: sqrt(19) -> 4); the row tiles bound it (channels-first rows are
    // the 96 output channels: 2 row tiles of 64); a split plan keeps the order (xcds 1).
    for(const auto direction : DIRECTIONS)
    {
        auto shape = pointwise(true);
        shape.n = 8;
        const GraphFixture wide(buildGraph(specFor(shape, direction)), deviceOf("gfx942", 304));
        Knobs k;
        k.bm = 128;
        k.bn = 64;
        auto plan = jitkc_conv::gemmPlan(
            *problemOf(wide, direction), wide.context(), gemmKernel(direction, k));
        ASSERT_FALSE(plan.launches.empty());
        EXPECT_EQ(launchInt(plan.launches[0], "group"), 4);

        shape.channelsLast = false;
        const GraphFixture cf(buildGraph(specFor(shape, direction)), deviceOf("gfx942", 304));
        k.bm = 64;
        k.layout = "cf";
        plan = jitkc_conv::gemmPlan(
            *problemOf(cf, direction), cf.context(), gemmKernel(direction, k));
        ASSERT_FALSE(plan.launches.empty());
        const int64_t rowTiles
            = direction == ConvDirection::FORWARD ? 2 : 1; // K 96 or C 64 output channels
        EXPECT_EQ(launchInt(plan.launches[0], "group"), rowTiles);
    }
}

TEST(TestJitkcConvGemmPlan, SplitsOnlyAnUnderFilledGridWithALongReduction)
{
    for(const auto direction : DIRECTIONS)
    {
        const bool forward = direction == ConvDirection::FORWARD;
        for(const bool cl : {true, false})
        {
            auto shape = pointwise(cl);
            shape.n = 1;
            shape.c = forward ? 1536 : 64;
            shape.k = forward ? 64 : 1536;
            shape.input = {2, 2};
            const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                       deviceOf("gfx942", 304));
            const auto problem = problemOf(fixture, direction);
            ASSERT_TRUE(problem.has_value());
            Knobs split;
            split.bm = 32;
            split.bn = 32;
            split.bk = 64;
            split.wm = 1;
            split.wn = 1;
            split.split = 1;
            std::string why;
            const auto plan = jitkc_conv::gemmPlan(
                *problem, fixture.context(), gemmKernel(direction, split), &why);
            ASSERT_EQ(plan.launches.size(), 2u) << why;
            const int64_t splits = launchInt(plan.launches[0], "splits");
            // 24 k-steps over at most 16 splits, every split with work: 12 of 2 steps.
            EXPECT_EQ(splits, 12);
            // A split grid's flat workgroup order is not the tile order: no XCD remap.
            EXPECT_EQ(launchInt(plan.launches[0], "xcds"), 1);
            const int64_t outElems = int64_t{1} * 64 * 4;
            ASSERT_EQ(plan.workspace.size(), 1u);
            EXPECT_EQ(plan.workspace[0].name, "partials");
            EXPECT_EQ(plan.workspace[0].bytes, splits * outElems * 4);
            const auto& reduce = plan.launches[1];
            EXPECT_EQ(reduce.auxiliary, "conv_split_reduce");
            EXPECT_EQ(launchInt(reduce, "splits"), splits);
            EXPECT_EQ(launchInt(reduce, "slab"), outElems);
            // The written tensor's main pointer is the partials region.
            const std::string outParam = forward ? "y" : "x";
            for(const auto& binding : plan.launches[0].pointers)
            {
                EXPECT_EQ(binding.region, binding.param == outParam ? "partials" : "");
            }
            ASSERT_EQ(plan.epilogueLaunches.size(), 1u);
            EXPECT_EQ(plan.epilogueLaunches[0].launch, 1u);
            ASSERT_TRUE(plan.epilogueLaunches[0].hook.has_value());
            const auto& coords = plan.epilogueLaunches[0].hook->coords;
            // (n, k, d, h, w) at the reduce's indices: channels-last walks n d h w k, channels-first n k d h w.
            EXPECT_EQ(coords[0], "i1");
            EXPECT_EQ(coords[1], cl ? "i5" : "i2");

            // The unsplit twin of the same tile serves the same problem without workspace.
            split.split = 0;
            const auto plain = jitkc_conv::gemmPlan(
                *problem, fixture.context(), gemmKernel(direction, split), &why);
            EXPECT_EQ(plain.launches.size(), 1u);
            EXPECT_TRUE(plain.workspace.empty());

            // A filled grid does not split: the split variant is declined.
            auto big = shape;
            big.n = 64;
            big.input = {28, 28};
            const GraphFixture full(buildGraph(specFor(big, direction)), deviceOf("gfx942", 304));
            const auto fullProblem = problemOf(full, direction);
            ASSERT_TRUE(fullProblem.has_value());
            split.split = 1;
            EXPECT_TRUE(jitkc_conv::gemmPlan(
                            *fullProblem, full.context(), gemmKernel(direction, split), &why)
                            .launches.empty());
            // A short reduction does not split either.
            auto shallow = shape;
            shallow.c = 64;
            shallow.k = 64;
            const GraphFixture few(buildGraph(specFor(shallow, direction)),
                                   deviceOf("gfx942", 304));
            const auto fewProblem = problemOf(few, direction);
            ASSERT_TRUE(fewProblem.has_value());
            EXPECT_TRUE(
                jitkc_conv::gemmPlan(*fewProblem, few.context(), gemmKernel(direction, split), &why)
                    .launches.empty());
        }
    }
}

/// f32 NCHW backward data, 40000 positions x 256 channels, reduction 1024 (a common detection
/// backbone layer); f32 256 x 128 x 16 two-stage tiles: 313 tiles.
ConvShape streamKShape()
{
    auto shape = pointwise(false);
    shape.n = 16;
    shape.c = 256;
    shape.k = 1024;
    shape.input = {50, 50};
    shape.dataType = DataType::FLOAT;
    return shape;
}

Knobs streamKTile()
{
    Knobs k;
    k.dtype = "f32";
    k.layout = "cf";
    k.bm = 256;
    k.bn = 128;
    k.bk = 16;
    k.va = 4;
    k.vb = 4;
    k.chunk = 1;
    return k;
}

TEST(TestJitkcConvGemmEngine, WorkspaceOnlyForSplitAndStreamKPlans)
{
    for(const auto direction : DIRECTIONS)
    {
        auto shape = pointwise();
        shape.n = 1;
        shape.c = 1536;
        shape.k = 1536;
        shape.input = {2, 2};
        const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOf("gfx942", 304));
        const auto pack = gemmPack(direction);
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        Knobs k;
        EXPECT_EQ(dispatchHandler(pack).workspaceBytes(
                      fixture.context(), *bound, gemmKernel(direction, k)),
                  0u);
        k.split = 1;
        EXPECT_GT(dispatchHandler(pack).workspaceBytes(
                      fixture.context(), *bound, gemmKernel(direction, k)),
                  0u);
    }
    // An unsplit Stream-K variant (two-stage f32 MMA on gfx942) carries the tail's region.
    for(const auto direction : DIRECTIONS)
    {
        const GraphFixture fixture(buildGraph(specFor(streamKShape(), direction)),
                                   deviceOf("gfx942", 304));
        const auto pack = gemmPack(direction);
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_GT(dispatchHandler(pack).workspaceBytes(
                      fixture.context(), *bound, gemmKernel(direction, streamKTile())),
                  0u);
    }
}

// ---------------------------------------------------------------------------
// Stream-K tail: plan (host-only) and the execute-time schedule
// ---------------------------------------------------------------------------

jitkc_conv::RuntimeDevice chunkedDevice(int64_t units, int64_t perUnit)
{
    jitkc_conv::RuntimeDevice device;
    device.computeUnits = units;
    device.workgroupsPerUnit = {perUnit, perUnit, 0};
    device.notes = {nlohmann::json{{"conv_gemm.stream_k", {{"nchunk_max", 8}}}},
                    nlohmann::json::object(),
                    nlohmann::json::object()};
    return device;
}

TEST(TestJitkcConvGemmStreamK, PlanAddsUnitAndReduceStagesForTwoStageF32Tiles)
{
    const auto direction = ConvDirection::BACKWARD_DATA;
    const GraphFixture fixture(buildGraph(specFor(streamKShape(), direction)),
                               deviceOf("gfx942", 304));
    const auto problem = problemOf(fixture, direction);
    ASSERT_TRUE(problem.has_value());
    std::string why;
    const auto plan = jitkc_conv::gemmPlan(
        *problem, fixture.context(), gemmKernel(direction, streamKTile()), &why);
    ASSERT_EQ(plan.launches.size(), 3u) << why;
    EXPECT_TRUE(static_cast<bool>(plan.runtime));
    EXPECT_EQ(std::get<std::string>(plan.launches[1].knobs.at("stage")), "unit");
    EXPECT_EQ(std::get<std::string>(plan.launches[2].knobs.at("stage")), "reduce");
    // The tail is the last tiles of the main stage's raster: every stage walks the same groups.
    EXPECT_EQ(launchInt(plan.launches[1], "group"), launchInt(plan.launches[0], "group"));
    EXPECT_EQ(launchInt(plan.launches[2], "group"), launchInt(plan.launches[0], "group"));
    // Backward data writes x: unit writes the partials through x, reduce reads them through y.
    for(const auto& binding : plan.launches[1].pointers)
    {
        EXPECT_EQ(binding.region, binding.param == "x" ? "sk_partials" : "") << binding.param;
    }
    for(const auto& binding : plan.launches[2].pointers)
    {
        EXPECT_EQ(binding.region, binding.param == "y" ? "sk_partials" : "") << binding.param;
    }
    ASSERT_EQ(plan.epilogueLaunches.size(), 2u);
    EXPECT_EQ(plan.epilogueLaunches[0].launch, 0u);
    EXPECT_EQ(plan.epilogueLaunches[1].launch, 2u);
    // The region: the header, then for gfx942's 304 slots (1 workgroup a CU: 54 KiB of LDS) the most partial
    // tiles any piece count needs: 2 pieces of 8 chunks, 152 tail tiles x (8 - 4 + 1) = 760 tiles of 128 KiB.
    ASSERT_EQ(plan.workspace.size(), 1u);
    EXPECT_EQ(plan.workspace[0].name, "sk_partials");
    EXPECT_EQ(plan.workspace[0].bytes, 256 + int64_t{760} * 256 * 128 * 4);

    // One field at a time takes the tail away: one stage, split, the fma atom, the unchunked twin; then a
    // target without it.
    for(int field = 0; field < 4; ++field)
    {
        auto k = streamKTile();
        if(field == 3)
        {
            k.chunk = 0; // the unchunked twin
        }
        else if(field == 0)
        {
            k.stages = 1;
        }
        else if(field == 1)
        {
            k.split = 1;
        }
        else
        {
            k.atom = "fma";
        }
        const auto other
            = jitkc_conv::gemmPlan(*problem, fixture.context(), gemmKernel(direction, k), &why);
        EXPECT_FALSE(static_cast<bool>(other.runtime)) << field;
        for(const auto& region : other.workspace)
        {
            EXPECT_NE(region.name, "sk_partials") << field;
        }
    }
    const GraphFixture rdna(buildGraph(specFor(streamKShape(), direction)),
                            deviceOf("gfx1151", 20));
    const auto rdnaProblem = problemOf(rdna, direction);
    ASSERT_TRUE(rdnaProblem.has_value());
    EXPECT_FALSE(
        jitkc_conv::gemmStreamKOf(*rdnaProblem,
                                  *jitkc_conv::gemmConfigOf(gemmKernel(direction, streamKTile())),
                                  "gfx1151")
            .has_value());
}

TEST(TestJitkcConvGemmStreamK, TheScheduleSplitsOnlyALastRoundAtMostHalfFull)
{
    jitkc_conv::GemmStreamK sk;
    sk.tiles = 313;
    sk.nchunks = 8;
    sk.tileBytes = 256 * 128 * 4;
    sk.reduceGroups = 32;
    sk.regionBytes = 256 + 760 * sk.tileBytes;

    // 304 CUs x 1: one full round and 9 tiles; 33 slots a tile allow all 8 chunks as pieces (prefix 1).
    const auto on = jitkc_conv::gemmStreamKSchedule(sk, chunkedDevice(304, 1));
    ASSERT_EQ(on.launches.size(), 3u);
    EXPECT_TRUE(on.launches[0].run);
    EXPECT_EQ(on.launches[0].grid, (std::array<int64_t, 3>{304, 1, 1}));
    EXPECT_TRUE(on.launches[1].run);
    EXPECT_EQ(on.launches[1].grid, (std::array<int64_t, 3>{9, 8, 1}));
    EXPECT_TRUE(on.launches[2].run);
    EXPECT_EQ(on.launches[2].grid, (std::array<int64_t, 3>{9 * 32, 1, 1}));
    EXPECT_NE(on.decision.find("on"), std::string::npos) << on.decision;

    // 250 CUs: one full round and 63 tiles; 250 / 63 = 3 pieces a tile.
    auto three = sk;
    three.tiles = 313;
    const auto mid = jitkc_conv::gemmStreamKSchedule(three, chunkedDevice(250, 1));
    EXPECT_EQ(mid.launches[1].grid, (std::array<int64_t, 3>{63, 3, 1}));
    EXPECT_EQ(mid.launches[2].grid, (std::array<int64_t, 3>{63 * 32, 1, 1}));

    const auto expectOff = [&](const jitkc_conv::RuntimeDevice& device, const char* what) {
        const auto off = jitkc_conv::gemmStreamKSchedule(sk, device);
        ASSERT_EQ(off.launches.size(), 3u) << what;
        EXPECT_TRUE(off.launches[0].run) << what;
        EXPECT_FALSE(off.launches[0].grid.has_value()) << what;
        EXPECT_FALSE(off.launches[1].run) << what;
        EXPECT_FALSE(off.launches[2].run) << what;
        EXPECT_NE(off.decision.find("off"), std::string::npos) << what << ": " << off.decision;
    };
    // The main kernel is not chunked (no note): off.
    auto plain = chunkedDevice(304, 1);
    plain.notes[0] = nlohmann::json::object();
    expectOff(plain, "not chunked");
    // Full rounds: 313 slots.
    expectOff(chunkedDevice(313, 1), "full rounds");
    // 200 CUs: 113 tail tiles on 200 slots, over half full: one piece a tile, off.
    expectOff(chunkedDevice(200, 1), "over half full");
    // No occupancy for the target.
    expectOff(chunkedDevice(304, 0), "no occupancy");
    // A region too small for the partial tiles (9 tiles x 8 partials).
    auto small = sk;
    small.regionBytes = 256 + 71 * sk.tileBytes;
    const auto tight = jitkc_conv::gemmStreamKSchedule(small, chunkedDevice(304, 1));
    EXPECT_FALSE(tight.launches[1].run);

    // Fewer tiles than slots: no full round; the main launch is skipped and every tile splits.
    auto few = sk;
    few.tiles = 30;
    const auto all = jitkc_conv::gemmStreamKSchedule(few, chunkedDevice(304, 1));
    EXPECT_FALSE(all.launches[0].run);
    EXPECT_EQ(all.launches[1].grid, (std::array<int64_t, 3>{30, 8, 1}));
    EXPECT_EQ(all.launches[2].grid, (std::array<int64_t, 3>{30 * 32, 1, 1}));
}

// ---------------------------------------------------------------------------
// Kernel matcher against the real descriptors (no compile)
// ---------------------------------------------------------------------------

bool kernelServes(ConvDirection direction,
                  const ConvShape& shape,
                  const std::string& arch,
                  const Knobs& knobs)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOf(arch, 304));
    const auto pack = gemmPack(direction, knobs.form);
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(pack, fixture.context(), gemmKernel(direction, knobs), *bound);
}

TEST(TestJitkcConvGemmKernel, AtomsRunOnlyWhereTheirInstructionsExist)
{
    if(gemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        const auto shape = pointwise();
        const Knobs mma{};
        for(const char* arch :
            {"gfx908", "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1151", "gfx1201", "gfx1250"})
        {
            EXPECT_TRUE(kernelServes(direction, shape, arch, mma)) << arch;
        }
        for(const char* arch : {"gfx906", "gfx1030"})
        {
            EXPECT_FALSE(kernelServes(direction, shape, arch, mma)) << arch;
        }
        Knobs f32 = mma;
        f32.dtype = "f32";
        f32.va = 4;
        f32.vb = 4;
        auto floatShape = shape;
        floatShape.dataType = DataType::FLOAT;
        EXPECT_TRUE(kernelServes(direction, floatShape, "gfx942", f32));
        EXPECT_FALSE(
            kernelServes(direction, floatShape, "gfx1201", f32)); // gfx12 WMMA has no f32 atom
        EXPECT_TRUE(kernelServes(direction, floatShape, "gfx1250", f32)); // gfx1250's exact 16x16x4
        Knobs k16 = mma;
        k16.bk = 16; // below the 16x16x32 atom's K
        EXPECT_FALSE(kernelServes(direction, shape, "gfx1250", k16));
        Knobs fma = f32;
        fma.atom = "fma";
        fma.bm = 64;
        fma.bn = 64;
        fma.bk = 16;
        fma.wm = 1;
        fma.wn = 1;
        for(const char* arch : {"gfx906", "gfx1030", "gfx90a", "gfx942", "gfx1100", "gfx1201"})
        {
            EXPECT_TRUE(kernelServes(direction, floatShape, arch, fma)) << arch;
        }
    }
}

TEST(TestJitkcConvGemmKernel, DtypeMustBeTheGraphs)
{
    if(gemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        Knobs k;
        EXPECT_TRUE(kernelServes(direction, pointwise(), "gfx942", k));
        k.dtype = "bf16";
        EXPECT_FALSE(kernelServes(direction, pointwise(), "gfx942", k));
    }
}

/// The descriptor's verdict on @p shape with the knob vector @p knobs as is (no planner overlay):
/// empty when it accepts.
std::string descriptorVerdict(ConvDirection direction,
                              const ConvShape& shape,
                              const Knobs& knobs,
                              int64_t splits)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOf("gfx942", 304));
    const auto problem = problemOf(fixture, direction);
    if(!problem.has_value())
    {
        return "no problem";
    }
    const auto args = jitkc_conv::problemArgs(*problem);
    jitkcArgsSetInt(args.get(), "splits", splits);
    jitkcArgsSetInt(args.get(), "xcds", 8);
    jitkcArgsSetInt(args.get(), "group", 8);
    return checkJitkcMatch(fixture.context(), gemmKernel(direction, knobs), *args);
}

TEST(TestJitkcConvGemmKernel, DescriptorLimitsDeclineOneAtATime)
{
    if(gemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        SCOPED_TRACE(gemmName(direction));
        // A vector wider than the extent it loads along.
        auto shape = pointwise(true);
        shape.c = 12;
        shape.k = 12;
        Knobs k;
        k.va = 4;
        k.vb = 4;
        EXPECT_EQ(descriptorVerdict(direction, shape, k, 1), "");
        k.va = 8;
        EXPECT_NE(descriptorVerdict(direction, shape, k, 1), "");
        k.va = 4;
        k.vb = 8;
        EXPECT_NE(descriptorVerdict(direction, shape, k, 1), "");
        // NCHW B loads along an image's positions.
        auto cf = pointwise(false);
        cf.input = {7, 7};
        Knobs n;
        n.layout = "cf";
        n.vb = 1;
        EXPECT_EQ(descriptorVerdict(direction, cf, n, 1), "");
        n.vb = 2;
        EXPECT_NE(descriptorVerdict(direction, cf, n, 1), "");
        // The NCHW window: an image of the read activation within 31 bits (here 2^29 positions of
        // 4 16-bit channels; the tile's window spans two images).
        auto huge = pointwise(false);
        huge.n = 2;
        huge.c = 4;
        huge.k = 4;
        huge.input = {int64_t{1} << 14, int64_t{1} << 15};
        Knobs h;
        h.layout = "cf";
        h.va = 4;
        h.vb = 8;
        EXPECT_NE(descriptorVerdict(direction, huge, h, 1), "");
        auto fits = huge;
        fits.input = {int64_t{1} << 11, int64_t{1} << 15};
        EXPECT_EQ(descriptorVerdict(direction, fits, h, 1), "");
        // A split variant needs at least two splits; an unsplit one exactly one.
        Knobs s;
        s.split = 1;
        EXPECT_NE(descriptorVerdict(direction, pointwise(), s, 1), "");
        EXPECT_EQ(descriptorVerdict(direction, pointwise(), s, 2), "");
        EXPECT_NE(descriptorVerdict(direction, pointwise(), Knobs{}, 2), "");
        // LDS: the stages' padded A and B tiles fit the target's 64 KiB (gfx942). f32 128 x 128 x 16 in
        // two stages takes 36 KiB, x 32 takes 72 KiB; 16-bit 256 x 256 x 32 fits in one stage, not two.
        auto f32Shape = pointwise();
        f32Shape.dataType = DataType::FLOAT;
        Knobs l;
        l.dtype = "f32";
        l.bm = 128;
        l.bn = 128;
        l.bk = 16;
        l.va = 4;
        l.vb = 4;
        EXPECT_EQ(descriptorVerdict(direction, f32Shape, l, 1), "");
        l.bk = 32;
        EXPECT_NE(descriptorVerdict(direction, f32Shape, l, 1), "");
        // The chunked twin serves only reductions of 64 k-tiles or more (kper; where its Stream-K tail repays
        // the chunked sums): 1024 channels at bk 16 is served, 512 is not, and the unchunked twin serves both.
        {
            auto longRed = pointwise();
            longRed.dataType = DataType::FLOAT;
            longRed.c = 1024;
            longRed.k = 1024;
            Knobs c1;
            c1.dtype = "f32";
            c1.bk = 16;
            c1.va = 4;
            c1.vb = 4;
            c1.chunk = 1;
            EXPECT_EQ(descriptorVerdict(direction, longRed, c1, 1), "");
            auto shortRed = longRed;
            shortRed.c = 512;
            shortRed.k = 512;
            EXPECT_NE(descriptorVerdict(direction, shortRed, c1, 1), "");
            c1.chunk = 0;
            EXPECT_EQ(descriptorVerdict(direction, shortRed, c1, 1), "");
        }
        // f32 matrix-core rows are padded by 2, not 8: 256 x 128 x 16 in two stages takes 54 KiB (72 at pad 8).
        l.bk = 16;
        l.bm = 256;
        EXPECT_EQ(descriptorVerdict(direction, f32Shape, l, 1), "");
        Knobs w;
        w.bm = 256;
        w.bn = 256;
        w.wm = 4;
        w.stages = 1;
        EXPECT_EQ(descriptorVerdict(direction, pointwise(), w, 1), "");
        w.stages = 2;
        EXPECT_NE(descriptorVerdict(direction, pointwise(), w, 1), "");
    }
}

TEST(TestJitkcConvGemmKernel, ChannelsLastPastElement2To31IsServed)
{
    if(gemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    // 4096 x 4100 positions of 128 16-bit channels: x passes element 2^31, every tile window fits.
    for(const auto direction : DIRECTIONS)
    {
        auto shape = pointwise(true);
        shape.n = 1;
        shape.c = 128;
        shape.k = 128;
        shape.input = {4096, 4100};
        const Knobs k;
        EXPECT_TRUE(kernelServes(direction, shape, "gfx942", k));
    }
}

// ---------------------------------------------------------------------------
// Score and order
// ---------------------------------------------------------------------------

TEST(TestJitkcConvGemmEngine, ScoresMatrixCoresFirstThenFillAndWaste)
{
    const auto direction = ConvDirection::FORWARD;
    auto shape = pointwise();
    shape.n = 64;
    shape.input = {28, 28};
    shape.c = 256;
    shape.k = 256;
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOf("gfx942", 304));
    const auto problem = problemOf(fixture, direction);
    ASSERT_TRUE(problem.has_value());
    Knobs big;
    big.bm = 128;
    big.bn = 128;
    Knobs fma = big;
    fma.atom = "fma";
    const double mmaScore
        = jitkc_conv::gemmScore(*problem, fixture.context(), gemmKernel(direction, big));
    EXPECT_GT(mmaScore,
              jitkc_conv::gemmScore(*problem, fixture.context(), gemmKernel(direction, fma)));
    // 96 output channels: a 128-wide column tile wastes a quarter, a 64-wide one a quarter too, a
    // 32-wide one nothing.
    auto narrow = shape;
    narrow.k = 96;
    const GraphFixture fixture96(buildGraph(specFor(narrow, direction)), deviceOf("gfx942", 304));
    const auto problem96 = problemOf(fixture96, direction);
    ASSERT_TRUE(problem96.has_value());
    Knobs exact;
    exact.bm = 128;
    exact.bn = 32;
    exact.wn = 1;
    EXPECT_GT(jitkc_conv::gemmScore(*problem96, fixture96.context(), gemmKernel(direction, exact)),
              jitkc_conv::gemmScore(*problem96, fixture96.context(), gemmKernel(direction, big)));
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvGemmOrder, RanksAfterTheOtherEnginesAndBeforeTheFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto fwd = engineNameToId("jitkc:conv_gemm_fwd");
    const auto fwdFloor = engineNameToId("jitkc:conv_naive_fwd");
    const auto aot = engineNameToId("hipkernel:Gfx950ConvFwdAot");
    std::vector<int64_t> ids{fwdFloor, fwd, 0x41, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, fwd));
    EXPECT_LT(position(ids, fwd), position(ids, fwdFloor));

    const auto bwd = engineNameToId("jitkc:conv_gemm_bwd");
    const auto bwdFloor = engineNameToId("jitkc:conv_naive_bwd");
    const auto dgrad = engineNameToId("hipkernel:Gfx950ConvDgradAot");
    std::vector<int64_t> bids{bwdFloor, bwd, 0x41, dgrad};
    hip_kernel_provider::core::applyEngineOrderRules(bids);
    EXPECT_LT(position(bids, dgrad), position(bids, bwd));
    EXPECT_LT(position(bids, bwd), position(bids, bwdFloor));
}

// ---------------------------------------------------------------------------
// TF32-class siblings (jitkc:conv_gemm_{fwd,bwd}_{tf32,xf32})
// ---------------------------------------------------------------------------

Knobs tf32Tile()
{
    Knobs k;
    k.form = "_tf32";
    k.math = "bf16x3";
    k.dtype = "f32";
    return k;
}

Knobs xf32Tile()
{
    Knobs k;
    k.form = "_xf32";
    k.math = "xf32";
    k.dtype = "f32";
    k.va = 4;
    k.vb = 4;
    return k;
}

ConvShape floatPointwise(bool channelsLast = true)
{
    auto shape = pointwise(channelsLast);
    shape.dataType = DataType::FLOAT;
    return shape;
}

const jitkc_conv::PointerBinding* bindingOf(const jitkc_conv::ConvLaunch& launch,
                                            const std::string& param)
{
    for(const auto& binding : launch.pointers)
    {
        if(binding.param == param)
        {
            return &binding;
        }
    }
    return nullptr;
}

/// The xf32 siblings' opt-in, set for a test's scope.
hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter xf32OptIn(const char* value = "1")
{
    return hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter(jitkc_conv::XF32_OPT_IN_ENV,
                                                                       value);
}

TEST(TestJitkcConvGemmTf32, Xf32IsOptIn)
{
    for(const auto direction : DIRECTIONS)
    {
        const auto spec = specFor(floatPointwise(), direction);
        for(const char* off : {"", "0", "false", "off"})
        {
            const auto optIn = xf32OptIn(off);
            EXPECT_FALSE(accepts(direction, spec, "_xf32")) << "'" << off << "'";
            EXPECT_TRUE(accepts(direction, spec, "_tf32")) << "'" << off << "'";
            EXPECT_TRUE(accepts(direction, spec)) << "'" << off << "'";
        }
        for(const char* on : {"1", "yes"})
        {
            const auto optIn = xf32OptIn(on);
            EXPECT_TRUE(accepts(direction, spec, "_xf32")) << on;
            EXPECT_TRUE(accepts(direction, spec, "_tf32")) << on;
        }
    }
}

TEST(TestJitkcConvGemmTf32, ServeF32GraphsOnly)
{
    const auto optIn = xf32OptIn();
    for(const auto direction : DIRECTIONS)
    {
        for(const std::string form : {"_tf32", "_xf32"})
        {
            for(const bool cl : {true, false})
            {
                EXPECT_TRUE(accepts(direction, specFor(floatPointwise(cl), direction), form))
                    << form;
                for(const auto dataType : {DataType::HALF, DataType::BFLOAT16})
                {
                    auto shape = floatPointwise(cl);
                    shape.dataType = dataType;
                    EXPECT_FALSE(accepts(direction, specFor(shape, direction), form)) << form;
                }
                // The exact engine's gates hold too: a 3x3 filter is refused.
                auto threeByThree = floatPointwise(cl);
                threeByThree.filter = {3, 3};
                EXPECT_FALSE(accepts(direction, specFor(threeByThree, direction), form)) << form;
            }
        }
    }
}

TEST(TestJitkcConvGemmTf32, Bf16x3SplitsFirstAndTriplesTheReduction)
{
    for(const auto direction : DIRECTIONS)
    {
        const bool forward = direction == ConvDirection::FORWARD;
        for(const bool cl : {true, false})
        {
            const auto shape = floatPointwise(cl); // N 1 x 14 x 14 positions, C 64, K 96
            const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                       deviceOf("gfx950", 256));
            const auto problem = problemOf(fixture, direction);
            ASSERT_TRUE(problem.has_value());
            std::string why;
            auto k = tf32Tile();
            k.layout = cl ? "cl" : "cf";
            const auto plan
                = jitkc_conv::gemmPlan(*problem, fixture.context(), gemmKernel(direction, k), &why);
            ASSERT_EQ(plan.launches.size(), 2u) << why;
            const int64_t positions = problem->n * 14 * 14;
            const int64_t red = forward ? 64 : 96;
            // The split: the read activation [hi | hi' | lo], the filter [hi | lo | hi'], along the reduction.
            const auto& split = plan.launches[0];
            EXPECT_EQ(split.auxiliary, "conv_tf32_split");
            EXPECT_EQ(launchInt(split, "a_outer"), cl ? positions : problem->n);
            EXPECT_EQ(launchInt(split, "a_cg"), red);
            EXPECT_EQ(launchInt(split, "a_inner"), cl ? 1 : 14 * 14);
            EXPECT_EQ(launchInt(split, "a_pattern"), 24);
            EXPECT_EQ(launchInt(split, "b_outer"), forward ? 96 : 1);
            EXPECT_EQ(launchInt(split, "b_cg"), forward ? 64 : 96);
            EXPECT_EQ(launchInt(split, "b_inner"), forward ? 1 : 64);
            EXPECT_EQ(launchInt(split, "b_pattern"), 36);
            ASSERT_NE(bindingOf(split, "a_src"), nullptr);
            EXPECT_EQ(bindingOf(split, "a_src")->operand,
                      forward ? jitkc_conv::ConvOperand::X : jitkc_conv::ConvOperand::Y);
            EXPECT_EQ(bindingOf(split, "a_src")->region, "");
            EXPECT_EQ(bindingOf(split, "a_dst")->region, "xsplit");
            EXPECT_EQ(bindingOf(split, "b_src")->operand, jitkc_conv::ConvOperand::W);
            EXPECT_EQ(bindingOf(split, "b_dst")->region, "wsplit");
            // The kernel: the parts, the tripled channel count, 8-wide bf16 loads along 3 x the reduction.
            const auto& main = plan.launches[1];
            EXPECT_TRUE(main.auxiliary.empty());
            EXPECT_EQ(launchInt(main, forward ? "C" : "K"), 3 * red);
            EXPECT_EQ(bindingOf(main, forward ? "x" : "y")->region, "xsplit");
            EXPECT_EQ(bindingOf(main, "w")->region, "wsplit");
            EXPECT_EQ(bindingOf(main, forward ? "y" : "x")->region, "");
            EXPECT_EQ(intOf(main.knobs, "va"), 8);
            ASSERT_EQ(plan.workspace.size(), 2u);
            EXPECT_EQ(plan.workspace[0].name, "xsplit");
            EXPECT_EQ(plan.workspace[0].bytes, positions * red * 3 * 2);
            EXPECT_EQ(plan.workspace[1].name, "wsplit");
            EXPECT_EQ(plan.workspace[1].bytes, 96 * 64 * 3 * 2);
            EXPECT_TRUE(plan.epilogueLaunches.empty()); // the last launch: the kernel
        }
    }
}

TEST(TestJitkcConvGemmTf32, Bf16x3StreamKSchedulesTheLaunchesAfterTheSplit)
{
    const auto direction = ConvDirection::BACKWARD_DATA;
    const GraphFixture fixture(buildGraph(specFor(streamKShape(), direction)),
                               deviceOf("gfx942", 304));
    const auto problem = problemOf(fixture, direction);
    ASSERT_TRUE(problem.has_value());
    auto k = streamKTile();
    k.form = "_tf32";
    k.math = "bf16x3";
    k.va = 8;
    k.vb = 8;
    std::string why;
    const auto plan
        = jitkc_conv::gemmPlan(*problem, fixture.context(), gemmKernel(direction, k), &why);
    ASSERT_EQ(plan.launches.size(), 4u) << why;
    EXPECT_EQ(plan.launches[0].auxiliary, "conv_tf32_split");
    EXPECT_EQ(std::get<std::string>(plan.launches[2].knobs.at("stage")), "unit");
    EXPECT_EQ(std::get<std::string>(plan.launches[3].knobs.at("stage")), "reduce");
    // unit reads the parts and writes the partials through x; reduce reads them through y.
    EXPECT_EQ(bindingOf(plan.launches[2], "y")->region, "xsplit");
    EXPECT_EQ(bindingOf(plan.launches[2], "x")->region, "sk_partials");
    EXPECT_EQ(bindingOf(plan.launches[3], "y")->region, "sk_partials");
    EXPECT_EQ(bindingOf(plan.launches[3], "x")->region, "");
    EXPECT_EQ(launchInt(plan.launches[2], "K"), 3 * 1024);
    ASSERT_EQ(plan.epilogueLaunches.size(), 2u);
    EXPECT_EQ(plan.epilogueLaunches[0].launch, 1u);
    EXPECT_EQ(plan.epilogueLaunches[1].launch, 3u);
    ASSERT_TRUE(static_cast<bool>(plan.runtime));
    // The schedule sees the kernel's launches (the split's entries dropped) and always runs the split.
    jitkc_conv::RuntimeDevice device;
    device.computeUnits = 304;
    device.workgroupsPerUnit = {8, 1, 1, 0};
    device.notes = {nlohmann::json::object(),
                    nlohmann::json{{"conv_gemm.stream_k", {{"nchunk_max", 8}}}},
                    nlohmann::json::object(),
                    nlohmann::json::object()};
    const auto on = plan.runtime(device);
    ASSERT_EQ(on.launches.size(), 4u);
    EXPECT_TRUE(on.launches[0].run);
    EXPECT_FALSE(on.launches[0].grid.has_value());
    EXPECT_TRUE(on.launches[2].run) << on.decision;
    EXPECT_NE(on.decision.find("Stream-K on"), std::string::npos) << on.decision;
    device.notes[1] = nlohmann::json::object(); // not chunked: off, the split still runs
    const auto off = plan.runtime(device);
    ASSERT_EQ(off.launches.size(), 4u);
    EXPECT_TRUE(off.launches[0].run);
    EXPECT_TRUE(off.launches[1].run);
    EXPECT_FALSE(off.launches[2].run);
    EXPECT_FALSE(off.launches[3].run);
}

/// bf16x3 split in registers (operands f32): f32 loads, 16 elements a k-step (48 bf16 LDS columns).
Knobs tf32RegisterTile()
{
    auto k = tf32Tile();
    k.operands = "f32";
    k.bk = 16;
    k.va = 4;
    k.vb = 4;
    return k;
}

TEST(TestJitkcConvGemmTf32, Bf16x3SplitsInRegistersOnGfx11AndGfx12Only)
{
    for(const char* arch : {"gfx1100", "gfx1101", "gfx1151", "gfx1200", "gfx1201"})
    {
        EXPECT_TRUE(jitkc_conv::gemmSplitsInRegisters(arch)) << arch;
    }
    for(const char* arch : {"gfx90a", "gfx942", "gfx950", "gfx1250", "gfx1030", "gfx908"})
    {
        EXPECT_FALSE(jitkc_conv::gemmSplitsInRegisters(arch)) << arch;
    }
}

TEST(TestJitkcConvGemmTf32, Bf16x3InRegistersReadsTheGraphsTensors)
{
    for(const auto direction : DIRECTIONS)
    {
        for(const bool cl : {true, false})
        {
            const GraphFixture fixture(buildGraph(specFor(floatPointwise(cl), direction)),
                                       deviceOf("gfx1201", 32));
            const auto problem = problemOf(fixture, direction);
            ASSERT_TRUE(problem.has_value());
            auto k = tf32RegisterTile();
            k.layout = cl ? "cl" : "cf";
            std::string why;
            const auto plan
                = jitkc_conv::gemmPlan(*problem, fixture.context(), gemmKernel(direction, k), &why);
            // One launch, no split pass, no workspace, the graph's channels, 16-byte f32 loads.
            ASSERT_EQ(plan.launches.size(), 1u) << why;
            const auto& main = plan.launches[0];
            EXPECT_TRUE(main.auxiliary.empty());
            EXPECT_TRUE(plan.workspace.empty());
            EXPECT_EQ(launchInt(main, "C"), -1);
            EXPECT_EQ(launchInt(main, "K"), -1);
            for(const auto& binding : main.pointers)
            {
                EXPECT_EQ(binding.region, "") << binding.param;
            }
            EXPECT_EQ(intOf(main.knobs, "va"), 4);
        }
    }
}

TEST(TestJitkcConvGemmTf32, Bf16x3ServesOneFormATarget)
{
    for(const auto direction : DIRECTIONS)
    {
        for(const char* arch : {"gfx90a", "gfx942", "gfx950", "gfx1151", "gfx1201", "gfx1250"})
        {
            const GraphFixture fixture(buildGraph(specFor(floatPointwise(), direction)),
                                       deviceOf(arch, 64));
            const auto problem = problemOf(fixture, direction);
            ASSERT_TRUE(problem.has_value());
            const bool inRegisters = jitkc_conv::gemmSplitsInRegisters(arch);
            std::string whyPass;
            std::string whyRegisters;
            const auto pass = jitkc_conv::gemmPlan(
                *problem, fixture.context(), gemmKernel(direction, tf32Tile()), &whyPass);
            const auto registers = jitkc_conv::gemmPlan(*problem,
                                                        fixture.context(),
                                                        gemmKernel(direction, tf32RegisterTile()),
                                                        &whyRegisters);
            EXPECT_EQ(pass.launches.empty(), inRegisters) << arch << ": " << whyPass;
            EXPECT_EQ(registers.launches.empty(), !inRegisters) << arch << ": " << whyRegisters;
            const std::string& why = inRegisters ? whyPass : whyRegisters;
            EXPECT_NE(why.find(inRegisters ? "in registers" : "conv_tf32_split"), std::string::npos)
                << arch << ": " << why;
        }
    }
}

TEST(TestJitkcConvGemmTf32, Bf16x3InRegistersLdsHoldsThreeColumnsAnElement)
{
    if(gemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        const auto shape = floatPointwise();
        EXPECT_TRUE(kernelServes(direction, shape, "gfx1201", tf32RegisterTile()));
        // 128 x 64, two stages: 2 x 2 x 192 x (48 + 8) = 43008 bytes; at bk 32 (96 + 8 columns) 79872, past
        // gfx12's 64 KiB; 64 x 64 at bk 32 takes 53248 and fits.
        auto k32 = tf32RegisterTile();
        k32.bk = 32;
        EXPECT_FALSE(kernelServes(direction, shape, "gfx1201", k32));
        k32.bm = 64;
        EXPECT_TRUE(kernelServes(direction, shape, "gfx1201", k32));
    }
}

TEST(TestJitkcConvGemmTf32, Xf32PlansAsTheExactEngine)
{
    for(const auto direction : DIRECTIONS)
    {
        const GraphFixture fixture(buildGraph(specFor(floatPointwise(), direction)),
                                   deviceOf("gfx942", 304));
        const auto problem = problemOf(fixture, direction);
        ASSERT_TRUE(problem.has_value());
        std::string why;
        const auto plan = jitkc_conv::gemmPlan(
            *problem, fixture.context(), gemmKernel(direction, xf32Tile()), &why);
        ASSERT_EQ(plan.launches.size(), 1u) << why;
        EXPECT_TRUE(plan.workspace.empty());
        EXPECT_EQ(launchInt(plan.launches[0], "C"), -1); // the graph's channels
        EXPECT_EQ(launchInt(plan.launches[0], "K"), -1);
        EXPECT_EQ(intOf(plan.launches[0].knobs, "va"), 4);
    }
}

TEST(TestJitkcConvGemmTf32, FormsRunOnlyWhereTheirAtomsExist)
{
    const auto optIn = xf32OptIn();
    if(gemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        const auto shape = floatPointwise();
        // bf16x3: the bf16 atoms (gfx908's CDNA1 bf16 form excluded, as the igemm siblings); gfx1250 at bk 32.
        // gfx11 / gfx12 serve the in-register form only (operands f32), the others the pass's parts only.
        for(const char* arch : {"gfx90a", "gfx942", "gfx950", "gfx1250"})
        {
            EXPECT_TRUE(kernelServes(direction, shape, arch, tf32Tile())) << arch;
            EXPECT_FALSE(kernelServes(direction, shape, arch, tf32RegisterTile())) << arch;
        }
        for(const char* arch : {"gfx1100", "gfx1151", "gfx1201"})
        {
            EXPECT_TRUE(kernelServes(direction, shape, arch, tf32RegisterTile())) << arch;
            EXPECT_FALSE(kernelServes(direction, shape, arch, tf32Tile())) << arch;
        }
        for(const char* arch : {"gfx908", "gfx906", "gfx1030"})
        {
            EXPECT_FALSE(kernelServes(direction, shape, arch, tf32Tile())) << arch;
        }
        auto k16 = tf32Tile();
        k16.bk = 16; // below gfx1250's 16x16x32 atom
        EXPECT_TRUE(kernelServes(direction, shape, "gfx942", k16));
        EXPECT_FALSE(kernelServes(direction, shape, "gfx1250", k16));
        // xf32: gfx942 only.
        EXPECT_TRUE(kernelServes(direction, shape, "gfx942", xf32Tile()));
        for(const char* arch : {"gfx90a", "gfx950", "gfx1201", "gfx1250"})
        {
            EXPECT_FALSE(kernelServes(direction, shape, arch, xf32Tile())) << arch;
        }
    }
}

TEST(TestJitkcConvGemmTf32, DescriptorsDeclareTensorCore)
{
    const auto directory = gemmDirectory();
    if(directory.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        for(const std::string form : FORMS)
        {
            std::ifstream file(directory / (gemmName(direction) + form + ".jitkcd.json"));
            ASSERT_TRUE(file.good()) << form;
            const auto descriptor = nlohmann::json::parse(file);
            const auto notes = descriptor.at("hipdnn").at("numerical_notes");
            if(form.empty())
            {
                EXPECT_TRUE(notes.empty());
            }
            else
            {
                EXPECT_EQ(notes, nlohmann::json::array({"tensor_core"})) << form;
                EXPECT_EQ(descriptor.at("hipdnn").at("engine"),
                          "jitkc:" + gemmName(direction) + form);
            }
        }
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
