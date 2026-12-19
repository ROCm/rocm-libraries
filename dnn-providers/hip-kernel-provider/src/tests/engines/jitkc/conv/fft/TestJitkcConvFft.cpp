// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <nlohmann/json.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/fft/JitkcConvFft.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvFft.cpp
 * @brief Host-only checks of jitkc:conv_fft_{fwd,bwd,wrw}: the graphs they take and one refusal per
 *        gated field, the config fields, the transform fit, the admission floor and its switch,
 *        the plans (tiles per direction, reflection, chunking under the cap, the depthwise path),
 *        the launch sequence each plan runs (stages, knob overlays, workspace regions, the fused
 *        epilogue's launch), the engine wiring against the real descriptors (without compiling)
 *        and the order after the provider's other conv engines. Ported from the hip kernel
 *        provider's TestConvFftProblem.cpp. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
using jitkc_conv::ConvDirection;
namespace fft = jitkc_conv::fft;

std::string stemOf(ConvDirection direction)
{
    if(direction == ConvDirection::FORWARD)
    {
        return "conv_fft_fwd";
    }
    return direction == ConvDirection::BACKWARD_DATA ? "conv_fft_bwd" : "conv_fft_wrw";
}

std::filesystem::path descriptorDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    std::filesystem::path directory
        = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "fft" / "kernels" / "conv_fft";
    if(std::filesystem::is_regular_file(directory / "conv_fft_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

PackSymbols packFor(ConvDirection direction)
{
    if(direction == ConvDirection::FORWARD)
    {
        return {"jitkc:conv_fft_fwd",
                "jitkc.conv_fft_fwd.graph_match",
                "",
                "jitkc.conv_fft_fwd.kernel_match",
                "jitkc.conv_fft_fwd.score",
                "jitkc.conv_fft_fwd.dispatch",
                "jitkc_conv.x.uid",
                "jitkc_conv.w.uid",
                "jitkc_conv.y.uid"};
    }
    if(direction == ConvDirection::BACKWARD_DATA)
    {
        return {"jitkc:conv_fft_bwd",
                "jitkc.conv_fft_bwd.graph_match",
                "",
                "jitkc.conv_fft_bwd.kernel_match",
                "jitkc.conv_fft_bwd.score",
                "jitkc.conv_fft_bwd.dispatch",
                "jitkc_conv.x.uid",
                "jitkc_conv.w.uid",
                "jitkc_conv.y.uid"};
    }
    return {"jitkc:conv_fft_wrw",
            "jitkc.conv_fft_wrw.graph_match",
            "",
            "jitkc.conv_fft_wrw.kernel_match",
            "jitkc.conv_fft_wrw.score",
            "jitkc.conv_fft_wrw.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// A large-filter layer the floor admits: 11x11, padding 5, 64 x 64 channels, 64x64 image.
ConvShape largeShape()
{
    ConvShape shape;
    shape.n = 4;
    shape.c = 64;
    shape.k = 64;
    shape.input = {64, 64};
    shape.filter = {11, 11};
    shape.prePadding = {5, 5};
    shape.postPadding = {5, 5};
    shape.stride = {1, 1};
    shape.dilation = {1, 1};
    shape.dataType = DataType::FLOAT;
    return shape;
}

struct Fields
{
    std::string dtype = "f32";
    int64_t th = 32, tw = 32, pb = 2, tb = 64, gn = 64, tm = 4;
};

/// A catalog UKD of the direction's descriptor (its metadata as `jitkc hipdnn` writes it).
KernelDefinition kernelOf(const Fields& f, ConvDirection direction = ConvDirection::FORWARD)
{
    KernelDefinition kernel;
    kernel.name = stemOf(direction) + ".test";
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = stemOf(direction) + ".jitkcd.json";
    kernel.metadata = {{"direction", stemOf(direction).substr(9)},
                       {"dtype", f.dtype},
                       {"th", f.th},
                       {"tw", f.tw},
                       {"pb", f.pb},
                       {"tb", f.tb},
                       {"gn", f.gn},
                       {"tm", f.tm}};
    kernel.originDirectory = descriptorDirectory();
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(int units = 304)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = "gfx942";
    properties.multiProcessorCount = units;
    properties.warpSize = 64;
    return properties;
}

bool graphAccepts(const ConvShape& shape, ConvDirection direction = ConvDirection::FORWARD)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOf());
    return matchesGraph(packFor(direction), fixture.context()).has_value();
}

struct Planned
{
    std::optional<fft::FftPlan> plan;
    std::optional<jitkc_conv::ConvProblem> problem;
    std::string why;
};

Planned planOf(const ConvShape& shape, ConvDirection direction, const Fields& fields)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOf());
    Planned out;
    out.problem = jitkc_conv::parseConvProblem(fixture.context(), direction, &out.why);
    const auto config = fft::configOf(kernelOf(fields, direction));
    if(!out.problem.has_value() || !config.has_value())
    {
        out.why += config.has_value() ? "" : "config";
        return out;
    }
    out.plan = fft::planFft(*out.problem, *config, 304, out.why);
    return out;
}

bool admits(const Fields& fields,
            const ConvShape& shape = largeShape(),
            ConvDirection direction = ConvDirection::FORWARD)
{
    return planOf(shape, direction, fields).plan.has_value();
}

// ---------------------------------------------------------------------------
// Graph match: what is served, and one decline per gated field
// ---------------------------------------------------------------------------

TEST(TestJitkcConvFftGraph, AcceptsEveryDirectionLayoutDtypeAndRank)
{
    for(const auto direction :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        EXPECT_TRUE(graphAccepts(largeShape(), direction));
        auto nhwc = largeShape();
        nhwc.channelsLast = true;
        EXPECT_TRUE(graphAccepts(nhwc, direction));
        for(const auto type : {DataType::HALF, DataType::BFLOAT16})
        {
            auto sixteen = largeShape();
            sixteen.dataType = type;
            EXPECT_TRUE(graphAccepts(sixteen, direction));
        }
        auto oneD = largeShape();
        oneD.input = {4096};
        oneD.filter = {31};
        oneD.prePadding = oneD.postPadding = {15};
        oneD.stride = {1};
        oneD.dilation = {1};
        EXPECT_TRUE(graphAccepts(oneD, direction));
        auto grouped = largeShape();
        grouped.groups = 4;
        EXPECT_TRUE(graphAccepts(grouped, direction));
        auto dilated = largeShape();
        dilated.dilation = {2, 3};
        dilated.prePadding = dilated.postPadding = {10, 15};
        EXPECT_TRUE(graphAccepts(dilated, direction));
        auto convolution = largeShape();
        convolution.mode = ConvMode::CONVOLUTION;
        EXPECT_TRUE(graphAccepts(convolution, direction));
        auto unset = largeShape();
        unset.computeType = DataType::UNSET;
        EXPECT_TRUE(graphAccepts(unset, direction));
    }
}

TEST(TestJitkcConvFftGraph, RefusesThreeD)
{
    auto threeD = largeShape();
    threeD.input = {8, 32, 32};
    threeD.filter = {3, 11, 11};
    threeD.prePadding = threeD.postPadding = {1, 5, 5};
    threeD.stride = {1, 1, 1};
    threeD.dilation = {1, 1, 1};
    EXPECT_FALSE(graphAccepts(threeD));
}

TEST(TestJitkcConvFftGraph, RefusesStride)
{
    for(const auto& stride : {std::vector<int64_t>{2, 1}, std::vector<int64_t>{1, 2}})
    {
        auto strided = largeShape();
        strided.stride = stride;
        EXPECT_FALSE(graphAccepts(strided));
    }
}

TEST(TestJitkcConvFftGraph, RefusesAComputeTypeBelowFp32)
{
    auto sixteen = largeShape();
    sixteen.dataType = DataType::HALF;
    sixteen.computeType = DataType::HALF;
    EXPECT_FALSE(graphAccepts(sixteen));
    sixteen.computeType = DataType::FLOAT;
    EXPECT_TRUE(graphAccepts(sixteen));
}

TEST(TestJitkcConvFftGraph, RefusesOtherDirections)
{
    const GraphFixture fwd(buildGraph(specFor(largeShape(), ConvDirection::FORWARD)), deviceOf());
    EXPECT_FALSE(matchesGraph(packFor(ConvDirection::BACKWARD_DATA), fwd.context()).has_value());
    EXPECT_FALSE(matchesGraph(packFor(ConvDirection::BACKWARD_WEIGHTS), fwd.context()).has_value());
    const GraphFixture bwd(buildGraph(specFor(largeShape(), ConvDirection::BACKWARD_DATA)),
                           deviceOf());
    EXPECT_FALSE(matchesGraph(packFor(ConvDirection::FORWARD), bwd.context()).has_value());
}

TEST(TestJitkcConvFftGraph, RefusesExtentsBeyond32Bits)
{
    auto huge = largeShape();
    huge.n = 1;
    huge.c = 1;
    huge.k = 1;
    huge.input = {1, int64_t{3} << 30};
    huge.filter = {1, 11};
    huge.prePadding = huge.postPadding = {0, 5};
    EXPECT_FALSE(graphAccepts(huge));
}

TEST(TestJitkcConvFftGraph, RefusesAStrideBeyond32Bits)
{
    // One image of 2^31 + 2^20 elements: x's batch stride does not fit the kernels' i32 strides.
    auto huge = largeShape();
    huge.n = 2;
    huge.c = 1;
    huge.k = 1;
    huge.input = {2049, 1 << 20};
    huge.filter = {1, 11};
    huge.prePadding = huge.postPadding = {0, 5};
    EXPECT_FALSE(graphAccepts(huge));
}

// ---------------------------------------------------------------------------
// Configs, fit and the floor
// ---------------------------------------------------------------------------

TEST(TestJitkcConvFftKernel, TheDilatedFilterMustFitTheTransform)
{
    auto big = largeShape();
    big.filter = {31, 31};
    big.prePadding = big.postPadding = {15, 15};
    Fields sixteen;
    sixteen.th = sixteen.tw = 16;
    sixteen.pb = 8;
    sixteen.tb = 128;
    EXPECT_FALSE(admits(sixteen, big)); // span 31 > 16
    {
        // Not the floor's doing: refused with the floor off as well, in either axis alone.
        const ScopedEnvironmentVariableSetter off("HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR", "0");
        EXPECT_FALSE(admits(sixteen, big));
        auto wideOnly = big;
        wideOnly.filter = {1, 31};
        wideOnly.prePadding = wideOnly.postPadding = {0, 15};
        EXPECT_FALSE(admits(sixteen, wideOnly));
        auto oneOver = big;
        oneOver.filter = {1, 17};
        oneOver.prePadding = oneOver.postPadding = {0, 8};
        EXPECT_FALSE(admits(sixteen, oneOver)); // span 17: an output tile of zero columns
        auto tallOnly = big;
        tallOnly.filter = {31, 1};
        tallOnly.prePadding = tallOnly.postPadding = {15, 0};
        EXPECT_FALSE(admits(sixteen, tallOnly));
    }
    Fields sixtyFour;
    sixtyFour.th = sixtyFour.tw = 64;
    sixtyFour.pb = 1;
    EXPECT_TRUE(admits(sixtyFour, big));
    auto dilated = largeShape();
    dilated.dilation = {4, 4}; // span 41 > 32
    dilated.prePadding = dilated.postPadding = {20, 20};
    EXPECT_FALSE(admits(Fields{}, dilated));
}

TEST(TestJitkcConvFftKernel, ARowTransformNeedsAOneRowFilter)
{
    Fields row;
    row.th = 1;
    row.tw = 64;
    row.pb = 32;
    EXPECT_FALSE(admits(row)); // 11 x 11
    auto oneByS = largeShape();
    oneByS.filter = {1, 31};
    oneByS.prePadding = oneByS.postPadding = {0, 15};
    oneByS.input = {16, 1024};
    EXPECT_TRUE(admits(row, oneByS));
}

TEST(TestJitkcConvFftKernel, TheAdmissionFloorRefusesSmallFiltersAndSmallProblems)
{
    auto small = largeShape();
    small.filter = {3, 3};
    small.prePadding = small.postPadding = {1, 1};
    for(const auto& [th, pb, tb] :
        std::vector<std::tuple<int, int, int>>{{16, 8, 128}, {32, 2, 64}, {64, 1, 64}})
    {
        Fields f;
        f.th = f.tw = th;
        f.pb = pb;
        f.tb = tb;
        EXPECT_FALSE(admits(f, small)) << th;
    }
    auto tiny = largeShape();
    tiny.n = 1;
    tiny.c = 4;
    tiny.k = 4;
    EXPECT_FALSE(admits(Fields{}, tiny)); // 2^21 multiply-accumulates
    // 16-bit tensors need a larger advantage (the product stays fp32): 11x11 in 32x32 tiles
    // (advantage 25) is admitted, 7x7 (12) is not.
    auto half11 = largeShape();
    half11.dataType = DataType::HALF;
    Fields halfFields;
    halfFields.dtype = "f16";
    EXPECT_TRUE(admits(halfFields, half11));
    auto half7 = half11;
    half7.filter = {7, 7};
    half7.prePadding = half7.postPadding = {3, 3};
    EXPECT_FALSE(admits(halfFields, half7));
    auto float7 = half7;
    float7.dataType = DataType::FLOAT;
    EXPECT_TRUE(admits(Fields{}, float7));
    // The floor's switch: every fitting config, for tests and A/B runs.
    const ScopedEnvironmentVariableSetter off("HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR", "0");
    EXPECT_TRUE(admits(Fields{}, small));
    EXPECT_TRUE(admits(Fields{}, tiny));
}

TEST(TestJitkcConvFftKernel, OneDeclinePerMalformedConfigField)
{
    EXPECT_TRUE(fft::configOf(kernelOf(Fields{})).has_value());
    const auto declines = [](auto mutate) {
        Fields f;
        mutate(f);
        return !fft::configOf(kernelOf(f)).has_value();
    };
    EXPECT_TRUE(declines([](Fields& f) { f.th = 24; })); // not a power of two
    EXPECT_TRUE(declines([](Fields& f) { f.th = 4; })); // below 8
    EXPECT_TRUE(declines([](Fields& f) { f.tw = 128; })); // above 64
    EXPECT_TRUE(declines([](Fields& f) { f.tw = 1; }));
    EXPECT_TRUE(declines([](Fields& f) { f.pb = 0; }));
    EXPECT_TRUE(declines([](Fields& f) {
        f.pb = 16; // 16 x 544 bins exceed the LDS
        f.tb = 256;
    }));
    EXPECT_TRUE(declines([](Fields& f) { f.pb = 8; })); // 128 row pairs, 64 threads
    EXPECT_TRUE(declines([](Fields& f) {
        f.th = 1;
        f.tw = 64;
        f.pb = 3; // a row transform pairs tiles
    }));
    EXPECT_TRUE(declines([](Fields& f) { f.tb = 96; }));
    EXPECT_TRUE(declines([](Fields& f) { f.tb = 512; }));
    EXPECT_TRUE(declines([](Fields& f) { f.gn = 8; }));
    EXPECT_TRUE(declines([](Fields& f) { f.tm = 2; }));
    EXPECT_TRUE(declines([](Fields& f) {
        f.gn = 16;
        f.tm = 8; // 8 tiles a thread only with the 64-channel tile
    }));
    EXPECT_FALSE(declines([](Fields& f) { f.tm = 8; }));
}

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

TEST(TestJitkcConvFftPlan, TilesCoverTheOutputOfEachDirection)
{
    const auto fwd = planOf(largeShape(), ConvDirection::FORWARD, Fields{});
    ASSERT_TRUE(fwd.plan.has_value()) << fwd.why;
    EXPECT_EQ(fwd.plan->oh, 22); // 32 - 11 + 1
    EXPECT_EQ(fwd.plan->tilesH, 3);
    EXPECT_EQ(fwd.plan->tiles, 4 * 3 * 3);
    EXPECT_EQ(fwd.plan->ca, 64);
    EXPECT_EQ(fwd.plan->chunks, 1);
    const auto reflectOf = [](const Planned& p) {
        const auto launches = fft::launchesOf(*p.problem, *p.plan);
        for(const auto& [name, value] : launches.launches.front().ints)
        {
            if(name == "reflect")
            {
                return value;
            }
        }
        return int64_t{-1};
    };
    EXPECT_EQ(reflectOf(fwd), 0);
    const auto bwd = planOf(largeShape(), ConvDirection::BACKWARD_DATA, Fields{});
    ASSERT_TRUE(bwd.plan.has_value()) << bwd.why;
    EXPECT_EQ(reflectOf(bwd), 1); // dy is correlated with the reflected filter
    auto convolution = largeShape();
    convolution.mode = ConvMode::CONVOLUTION;
    EXPECT_EQ(reflectOf(planOf(convolution, ConvDirection::BACKWARD_DATA, Fields{})), 0);
    EXPECT_EQ(reflectOf(planOf(convolution, ConvDirection::FORWARD, Fields{})), 1);
}

TEST(TestJitkcConvFftPlan, ChunksKeepTheWorkspaceUnderTheCapAndEachFuses)
{
    auto wide = largeShape();
    wide.n = 64;
    wide.c = 256;
    wide.k = 256;
    wide.input = {128, 128};
    const auto p = planOf(wide, ConvDirection::FORWARD, Fields{});
    ASSERT_TRUE(p.plan.has_value()) << p.why;
    EXPECT_GT(p.plan->chunks, 1);
    const auto launches = fft::launchesOf(*p.problem, *p.plan);
    std::string why;
    const auto layout = jitkc_conv::carveWorkspace(launches.workspace, &why);
    ASSERT_TRUE(layout.has_value()) << why;
    EXPECT_LE(layout->totalBytes, fft::WORKSPACE_CAP_BYTES);
    EXPECT_GE(p.plan->chunk * p.plan->chunks, p.plan->tiles);
    // filter, then (data, product, output) a chunk.
    EXPECT_EQ(launches.launches.size(), 1 + 3 * static_cast<size_t>(p.plan->chunks));
    // A fused epilogue runs on every chunk's output launch (the chunks partition y's tiles), at
    // the graph's own image numbering and the engine's hook: fusion does not depend on the cap.
    ASSERT_EQ(launches.epilogueLaunches.size(), static_cast<size_t>(p.plan->chunks));
    for(size_t c = 0; c < launches.epilogueLaunches.size(); ++c)
    {
        const auto& epilogue = launches.epilogueLaunches[c];
        EXPECT_EQ(epilogue.launch, 3 + 3 * c);
        EXPECT_EQ(std::get<std::string>(launches.launches[epilogue.launch].knobs.at("stage")),
                  "output");
        EXPECT_EQ(epilogue.firstImage, 0);
        EXPECT_FALSE(epilogue.hook.has_value());
    }
}

TEST(TestJitkcConvFftPlan, TheCapSwitchForcesChunks)
{
    // 8 images of 3 x 3 tiles: 72 tiles. 32x32 transforms: 544 bins, filter spectra
    // 544 x 64 x 64 x 8 bytes, 544 x 128 x 8 bytes a tile.
    auto shape = largeShape();
    shape.n = 8;
    const auto one = planOf(shape, ConvDirection::FORWARD, Fields{});
    ASSERT_TRUE(one.plan.has_value()) << one.why;
    EXPECT_EQ(one.plan->chunks, 1);
    const int64_t fixed = int64_t{544} * 64 * 64 * 8;
    const int64_t perTile = int64_t{544} * 128 * 8;
    {
        // Room for exactly 64 tiles: two chunks of 36.
        const auto cap = std::to_string(fixed + int64_t{2} * 256 + int64_t{64} * perTile + 1000);
        const ScopedEnvironmentVariableSetter set("HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP",
                                                  cap);
        const auto two = planOf(shape, ConvDirection::FORWARD, Fields{});
        ASSERT_TRUE(two.plan.has_value()) << two.why;
        EXPECT_EQ(two.plan->chunks, 2);
        EXPECT_EQ(two.plan->chunk, 36);
    }
    {
        // Room for 63 tiles: below the 64-tile chunk the plan needs.
        const auto cap = std::to_string(fixed + int64_t{2} * 256 + int64_t{63} * perTile + 1000);
        const ScopedEnvironmentVariableSetter set("HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP",
                                                  cap);
        const auto none = planOf(shape, ConvDirection::FORWARD, Fields{});
        EXPECT_FALSE(none.plan.has_value());
        EXPECT_NE(none.why.find("64 tiles"), std::string::npos) << none.why;
    }
}

TEST(TestJitkcConvFftPlan, TheCapSwitchIsClampedToWhatTheKernelsAddress)
{
    // The kernels index each workspace region with 32-bit byte offsets through a 0x7fffffff-byte resource: a cap
    // past that would let a region's offsets wrap and its last 8-byte slot straddle the resource end. The default
    // (1 GiB) keeps every region below 2^30 bytes.
    EXPECT_EQ(fft::workspaceCapBytes(), fft::WORKSPACE_CAP_BYTES);
    for(const std::string big : {"2147483648", "4611686018427387904"})
    {
        const ScopedEnvironmentVariableSetter set("HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP",
                                                  big);
        EXPECT_EQ(fft::workspaceCapBytes(), fft::WORKSPACE_CAP_LIMIT) << big;
        // A problem whose spectra fill the clamped cap: every region stays inside the resource.
        auto wide = largeShape();
        wide.n = 64;
        wide.c = 256;
        wide.k = 256;
        wide.input = {128, 128};
        const auto p = planOf(wide, ConvDirection::FORWARD, Fields{});
        ASSERT_TRUE(p.plan.has_value()) << p.why;
        for(const auto& region : fft::launchesOf(*p.problem, *p.plan).workspace)
        {
            EXPECT_LE(region.bytes, int64_t{0x7ffffff8}) << big << ": " << region.name;
        }
    }
    const ScopedEnvironmentVariableSetter small("HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP",
                                                "1048576");
    EXPECT_EQ(fft::workspaceCapBytes(), 1048576);
}

TEST(TestJitkcConvFftPlan, DepthwiseFusesAndPartitionsBackwardWeights)
{
    auto dw = largeShape();
    dw.n = 32;
    dw.c = 256;
    dw.k = 256;
    dw.groups = 256;
    dw.input = {56, 56};
    dw.filter = {31, 31};
    dw.prePadding = dw.postPadding = {15, 15};
    Fields f;
    f.th = f.tw = 64;
    f.pb = 1;
    const auto fwd = planOf(dw, ConvDirection::FORWARD, f);
    ASSERT_TRUE(fwd.plan.has_value()) << fwd.why;
    EXPECT_TRUE(fwd.plan->depthwise);
    EXPECT_EQ(fwd.plan->chunks, 1);
    EXPECT_EQ(fwd.plan->tiles, 32 * 2 * 2);
    EXPECT_EQ(fwd.plan->productGridPerChunk, 256 * 32 * 2 * 2);
    EXPECT_EQ(fwd.plan->fixedBytes, int64_t{256} * 2112 * 8); // the filter spectra alone
    const auto fl = fft::launchesOf(*fwd.problem, *fwd.plan);
    ASSERT_EQ(fl.launches.size(), 2u);
    EXPECT_EQ(fl.epilogueLaunch, std::optional<size_t>(1));
    const auto wrw = planOf(dw, ConvDirection::BACKWARD_WEIGHTS, f);
    ASSERT_TRUE(wrw.plan.has_value()) << wrw.why;
    EXPECT_GE(wrw.plan->parts, 1);
    EXPECT_GE(wrw.plan->parts * wrw.plan->tilesPerPart, wrw.plan->tiles);
    EXPECT_EQ(wrw.plan->tilesPerPart % f.pb, 0);
    EXPECT_EQ(fft::launchesOf(*wrw.problem, *wrw.plan).launches.size(), 3u);
    // Backward weights holds two spectra a tile: 8 tiles of 32x32 exceed the LDS limit there.
    Fields wide;
    wide.th = wide.tw = 32;
    wide.pb = 8;
    wide.tb = 128;
    auto dw11 = dw;
    dw11.filter = {11, 11};
    dw11.prePadding = dw11.postPadding = {5, 5};
    {
        const ScopedEnvironmentVariableSetter floorOff("HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR", "0");
        EXPECT_TRUE(planOf(dw11, ConvDirection::FORWARD, wide).plan.has_value());
        EXPECT_FALSE(planOf(dw11, ConvDirection::BACKWARD_WEIGHTS, wide).plan.has_value());
    }
    // The product tile means nothing without a product: the gn twins are not offered.
    auto narrow = f;
    narrow.gn = 16;
    EXPECT_FALSE(planOf(dw, ConvDirection::FORWARD, narrow).plan.has_value());
    // The depthwise floor counts the transforms: 13x13 in 32x32 tiles (advantage 1.1) is
    // admitted, a 3x3 depthwise layer is refused.
    auto dw13 = dw;
    dw13.filter = {13, 13};
    dw13.prePadding = dw13.postPadding = {6, 6};
    Fields f32;
    f32.th = f32.tw = 32;
    EXPECT_TRUE(planOf(dw13, ConvDirection::FORWARD, f32).plan.has_value());
    auto small = dw;
    small.filter = {3, 3};
    small.prePadding = small.postPadding = {1, 1};
    Fields sixteen;
    sixteen.th = sixteen.tw = 16;
    sixteen.pb = 8;
    sixteen.tb = 128;
    EXPECT_FALSE(planOf(small, ConvDirection::FORWARD, sixteen).plan.has_value());
}

TEST(TestJitkcConvFftPlan, RefusesFilterSpectraBeyondHalfTheCap)
{
    auto wide = largeShape();
    wide.n = 1;
    wide.c = 196;
    wide.k = 196;
    wide.input = {32, 32};
    Fields f64;
    f64.th = f64.tw = 64;
    f64.pb = 1;
    const auto p = planOf(wide, ConvDirection::FORWARD, f64);
    EXPECT_FALSE(p.plan.has_value());
    EXPECT_NE(p.why.find("half the workspace cap"), std::string::npos) << p.why;
}

// ---------------------------------------------------------------------------
// Launch sequences
// ---------------------------------------------------------------------------

std::string stageOf(const jitkc_conv::ConvLaunch& launch)
{
    return std::get<std::string>(launch.knobs.at("stage"));
}

TEST(TestJitkcConvFftLaunches, EachDirectionRunsTheOriginalsSequence)
{
    const std::vector<std::pair<ConvDirection, std::vector<std::string>>> want{
        {ConvDirection::FORWARD, {"filter", "data", "product", "output"}},
        {ConvDirection::BACKWARD_DATA, {"filter", "data", "product", "output"}},
        {ConvDirection::BACKWARD_WEIGHTS, {"data", "data", "wgrad", "wgrad_out"}}};
    for(const auto& [direction, stages] : want)
    {
        const auto p = planOf(largeShape(), direction, Fields{});
        ASSERT_TRUE(p.plan.has_value()) << p.why;
        const auto launches = fft::launchesOf(*p.problem, *p.plan);
        ASSERT_EQ(launches.launches.size(), stages.size());
        for(size_t i = 0; i < stages.size(); ++i)
        {
            EXPECT_EQ(stageOf(launches.launches[i]), stages[i]);
            EXPECT_TRUE(launches.launches[i].auxiliary.empty());
            // Every pointer param is bound, and every int the descriptor declares is set.
            EXPECT_EQ(launches.launches[i].pointers.size(), 9u);
        }
        if(direction != ConvDirection::BACKWARD_WEIGHTS)
        {
            ASSERT_EQ(launches.epilogueLaunches.size(), 1u);
            EXPECT_EQ(launches.epilogueLaunches[0].launch, 3u);
            EXPECT_FALSE(launches.epilogueLaunch.has_value());
        }
    }
}

TEST(TestJitkcConvFftLaunches, BackwardWeightsChunksAccumulateInOrder)
{
    auto wide = largeShape();
    wide.n = 64;
    wide.c = 256;
    wide.k = 256;
    wide.input = {128, 128};
    const auto p = planOf(wide, ConvDirection::BACKWARD_WEIGHTS, Fields{});
    ASSERT_TRUE(p.plan.has_value()) << p.why;
    ASSERT_GT(p.plan->chunks, 1);
    const auto launches = fft::launchesOf(*p.problem, *p.plan);
    int64_t chunk = 0;
    for(const auto& launch : launches.launches)
    {
        if(stageOf(launch) != "wgrad")
        {
            continue;
        }
        const auto accumulate = std::find_if(launch.ints.begin(), launch.ints.end(), [](auto& v) {
            return v.first == "accumulate";
        });
        ASSERT_NE(accumulate, launch.ints.end());
        EXPECT_EQ(accumulate->second, chunk == 0 ? 0 : 1);
        ++chunk;
    }
    EXPECT_EQ(chunk, p.plan->chunks);
}

TEST(TestJitkcConvFftLaunches, TheNonFiniteFallbackSwitchOverlaysItsStages)
{
    const auto nanfixOf = [](const jitkc_conv::ConvLaunch& launch) {
        const auto it = launch.knobs.find("nanfix");
        return it != launch.knobs.end() && std::get<bool>(it->second);
    };
    for(const auto direction :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const auto off = planOf(largeShape(), direction, Fields{});
        ASSERT_TRUE(off.plan.has_value()) << off.why;
        EXPECT_FALSE(off.plan->nanfix);
        EXPECT_EQ(off.plan->flagsBytes, 0);
        EXPECT_EQ(off.plan->dwfixBytes, 0);
        for(const auto& launch : fft::launchesOf(*off.problem, *off.plan).launches)
        {
            EXPECT_FALSE(nanfixOf(launch)) << launch.label;
        }
        const ScopedEnvironmentVariableSetter on("HIP_KERNEL_PROVIDER_JITKC_CONV_FFT_NANFIX", "1");
        const auto p = planOf(largeShape(), direction, Fields{});
        ASSERT_TRUE(p.plan.has_value()) << p.why;
        const bool wrw = direction == ConvDirection::BACKWARD_WEIGHTS;
        EXPECT_TRUE(p.plan->nanfix);
        // One i32 mark a group and tile of a chunk, and the chunk word.
        EXPECT_EQ(p.plan->flagsBytes, (p.plan->chunk + 1) * 4);
        // Backward weights: the direct sums, kg x cg x R x S f32 (one group).
        EXPECT_EQ(p.plan->dwfixBytes, wrw ? int64_t{64} * 64 * 11 * 11 * 4 : 0);
        std::vector<std::string> stages;
        for(const auto& launch : fft::launchesOf(*p.problem, *p.plan).launches)
        {
            const auto stage = stageOf(launch);
            stages.push_back(stage);
            EXPECT_EQ(nanfixOf(launch), stage != "product") << launch.label;
        }
        if(wrw)
        {
            const std::vector<std::string> want{
                "nf_clear", "data", "data", "wgrad", "wfix", "wgrad_out"};
            EXPECT_EQ(stages, want);
        }
    }
}

std::set<std::string> descriptorNames(ConvDirection direction, const char* section)
{
    std::set<std::string> names;
    const auto directory = descriptorDirectory();
    if(directory.empty())
    {
        return names;
    }
    std::ifstream in(directory / (stemOf(direction) + ".jitkcd.json"));
    // Held for the loop: at() returns into the parsed document, which a range-for over
    // parse(in).at(...) would destroy before the first iteration.
    const auto descriptor = nlohmann::json::parse(in);
    for(const auto& entry : descriptor.at(section))
    {
        names.insert(entry.at("name").get<std::string>());
    }
    return names;
}

TEST(TestJitkcConvFftLaunches, OverlaysAndIntsNameTheDescriptors)
{
    // Every launch's names, not admission: the depthwise shape sits below the floor.
    const ScopedEnvironmentVariableSetter floorOff("HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR", "0");
    auto dw = largeShape();
    dw.c = dw.k = dw.groups = 64;
    dw.filter = {13, 13};
    dw.prePadding = dw.postPadding = {6, 6};
    for(const auto direction :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const auto knobs = descriptorNames(direction, "knobs");
        const auto params = descriptorNames(direction, "params");
        if(knobs.empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
        for(const auto& shape : {largeShape(), dw})
        {
            const auto p = planOf(shape, direction, Fields{});
            ASSERT_TRUE(p.plan.has_value()) << p.why;
            for(const auto& launch : fft::launchesOf(*p.problem, *p.plan).launches)
            {
                for(const auto& [name, value] : launch.knobs)
                {
                    EXPECT_EQ(knobs.count(name), 1u) << name;
                }
                for(const auto& [name, value] : launch.ints)
                {
                    EXPECT_EQ(params.count(name), 1u) << name;
                }
                for(const auto& binding : launch.pointers)
                {
                    EXPECT_EQ(params.count(binding.param), 1u) << binding.param;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Engine wiring and order
// ---------------------------------------------------------------------------

TEST(TestJitkcConvFftEngine, KernelMatcherChecksEveryLaunchAgainstTheDescriptor)
{
    if(descriptorDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction :
        {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const GraphFixture fixture(buildGraph(specFor(largeShape(), direction)), deviceOf());
        const auto pack = packFor(direction);
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        for(const std::string dtype : {"f32", "f16"})
        {
            Fields f;
            f.dtype = dtype;
            EXPECT_EQ(matchesKernel(pack, fixture.context(), kernelOf(f, direction), *bound),
                      dtype == "f32")
                << dtype;
        }
        EXPECT_GT(dispatchHandler(pack).workspaceBytes(
                      fixture.context(), *bound, kernelOf(Fields{}, direction)),
                  0u);
        // A config whose transform does not fit is declined at kernel match.
        Fields small;
        small.th = small.tw = 8;
        small.pb = 16;
        EXPECT_FALSE(matchesKernel(pack, fixture.context(), kernelOf(small, direction), *bound));
    }
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvFftOrder, EachEngineRanksAfterTheOtherEnginesAndBeforeTheFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto fwd = engineNameToId("jitkc:conv_fft_fwd");
    const auto naive = engineNameToId("jitkc:conv_naive_fwd");
    const auto aot = engineNameToId("hipkernel:Gfx950ConvFwdAot");
    std::vector<int64_t> ids{naive, fwd, 0x41, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, fwd));
    EXPECT_LT(position(ids, fwd), position(ids, naive));

    const auto bwd = engineNameToId("jitkc:conv_fft_bwd");
    const auto naiveBwd = engineNameToId("jitkc:conv_naive_bwd");
    const auto dgrad = engineNameToId("hipkernel:Gfx950ConvDgradAot");
    std::vector<int64_t> bids{naiveBwd, bwd, dgrad};
    hip_kernel_provider::core::applyEngineOrderRules(bids);
    EXPECT_LT(position(bids, dgrad), position(bids, bwd));
    EXPECT_LT(position(bids, bwd), position(bids, naiveBwd));

    const auto wrw = engineNameToId("jitkc:conv_fft_wrw");
    const auto naiveWrw = engineNameToId("jitkc:conv_naive_wrw");
    std::vector<int64_t> wids{naiveWrw, wrw};
    hip_kernel_provider::core::applyEngineOrderRules(wids);
    EXPECT_LT(position(wids, wrw), position(wids, naiveWrw));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
