// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/igemm/JitkcConvIgemm.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvIgemm.cpp
 * @brief Host-only checks of jitkc:conv_igemm_{fwd,bwd}: the graphs they accept (staged layouts
 *        and convolution mode included), the refusal of sizes past 32 bits (mutation-checked: the
 *        same graph without it is accepted), the kernel matcher against the real descriptors (dtype, atom
 *        on the target, the variant knobs' fits; no compile), the score and the order after the
 *        provider's other conv engines. No device is used.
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

std::string igemmName(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_igemm_fwd" : "conv_igemm_bwd";
}

/// The engine of each direction, by the symbols its descriptor names. PackSymbols holds views,
/// so the names live in static storage.
PackSymbols igemmPack(ConvDirection direction)
{
    static const std::array<std::array<std::string, 5>, 2> s_symbols = [] {
        std::array<std::array<std::string, 5>, 2> symbols{};
        for(size_t i = 0; i < 2; ++i)
        {
            const auto name
                = igemmName(i == 0 ? ConvDirection::FORWARD : ConvDirection::BACKWARD_DATA);
            symbols.at(i) = {"jitkc:" + name,
                             "jitkc." + name + ".graph_match",
                             "jitkc." + name + ".kernel_match",
                             "jitkc." + name + ".score",
                             "jitkc." + name + ".dispatch"};
        }
        return symbols;
    }();
    const auto& sym = s_symbols.at(direction == ConvDirection::FORWARD ? 0 : 1);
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
    return properties;
}

/// A dense NHWC 3x3 "same" layer of 64 -> 64 channels.
ConvShape nhwc3x3()
{
    ConvShape shape;
    shape.c = 64;
    shape.k = 64;
    shape.input = {12, 10};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.channelsLast = true;
    shape.dataType = DataType::HALF;
    return shape;
}

std::filesystem::path igemmDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "igemm" / "kernels"
                     / "conv_igemm";
    if(std::filesystem::is_regular_file(directory / "conv_igemm_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

struct Knobs
{
    std::string dtype = "f16";
    std::string atom = "mfma32";
    int64_t bm = 128, bn = 128, bk = 32, wm = 2, wn = 2, vec = 8;
    int64_t xcd = 0, halo = 0, swz = 0, dma = 0, pack = 0;
};

hipdnn_plugin_sdk::ingestor::KernelDefinition igemmKernel(ConvDirection direction, const Knobs& k)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    const auto name = igemmName(direction);
    kernel.name = name + "." + k.dtype + "." + k.atom;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    kernel.metadata = {{"dir", std::string(direction == ConvDirection::FORWARD ? "fwd" : "bwd")},
                       {"dtype", k.dtype},
                       {"atom", k.atom},
                       {"bm", k.bm},
                       {"bn", k.bn},
                       {"bk", k.bk},
                       {"wm", k.wm},
                       {"wn", k.wn},
                       {"vec", k.vec},
                       {"xcd", k.xcd},
                       {"halo", k.halo},
                       {"swz", k.swz},
                       {"dma", k.dma},
                       {"pack", k.pack}};
    kernel.originDirectory = igemmDirectory();
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

// ---------------------------------------------------------------------------
// Graphs: accepted, and one refusal per gated field
// ---------------------------------------------------------------------------

TEST(TestJitkcConvIgemmAdmits, ChannelsLastCrossCorrelationInBothDirections)
{
    for(const auto direction : DIRECTIONS)
    {
        for(const auto dataType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
        {
            auto shape = nhwc3x3();
            shape.dataType = dataType;
            const GraphFixture fixture(buildGraph(specFor(shape, direction)));
            EXPECT_TRUE(matchesGraph(igemmPack(direction), fixture.context()).has_value());
        }
        ConvShape oneD = nhwc3x3();
        oneD.input = {40};
        oneD.filter = {5};
        oneD.prePadding = {2};
        oneD.postPadding = {1};
        oneD.stride = {2};
        oneD.dilation = {1};
        const GraphFixture fixture1d(buildGraph(specFor(oneD, direction)));
        EXPECT_TRUE(matchesGraph(igemmPack(direction), fixture1d.context()).has_value());
        ConvShape threeD = nhwc3x3();
        threeD.input = {4, 5, 6};
        threeD.filter = {3, 3, 3};
        threeD.prePadding = {1, 1, 1};
        threeD.postPadding = {1, 1, 1};
        threeD.stride = {1, 1, 1};
        threeD.dilation = {1, 1, 1};
        threeD.groups = 4;
        const GraphFixture fixture3d(buildGraph(specFor(threeD, direction)));
        EXPECT_TRUE(matchesGraph(igemmPack(direction), fixture3d.context()).has_value());
    }
}

struct LayoutCase
{
    std::string name;
    std::function<void(ConvGraphSpec&)> mutate;
};

/// Layouts and modes the engines serve by staging (JitkcConvIgemmPlan.hpp).
std::vector<LayoutCase> stagedCases()
{
    return {
        {"ConvolutionMode", [](ConvGraphSpec& s) { s.mode = ConvMode::CONVOLUTION; }},
        {"ChannelsFirstX", [](ConvGraphSpec& s) { s.x.strides = packedStrides(s.x.dims, false); }},
        {"ChannelsFirstY", [](ConvGraphSpec& s) { s.y.strides = packedStrides(s.y.dims, false); }},
        {"FilterKcrs", [](ConvGraphSpec& s) { s.w.strides = packedStrides(s.w.dims, false); }},
        {"PaddedChannelRowsX",
         [](ConvGraphSpec& s) {
             // channels-last with 8 padding elements a pixel (a slice of a wider tensor)
             const int64_t row = s.x.dims[1] + 8;
             s.x.strides = {s.x.dims[2] * s.x.dims[3] * row, 1, s.x.dims[3] * row, row};
         }},
    };
}

TEST(TestJitkcConvIgemmAdmits, StagedLayoutsAndConvolutionMode)
{
    for(const auto direction : DIRECTIONS)
    {
        for(const auto& layout : stagedCases())
        {
            auto spec = specFor(nhwc3x3(), direction);
            layout.mutate(spec);
            const GraphFixture fixture(buildGraph(spec));
            EXPECT_TRUE(matchesGraph(igemmPack(direction), fixture.context()).has_value())
                << layout.name;
        }
    }
}

TEST(TestJitkcConvIgemmRefuses, ASizePast32Bits)
{
    for(const auto direction : DIRECTIONS)
    {
        auto shape = nhwc3x3();
        shape.input = {12, 10};
        {
            const GraphFixture plain(buildGraph(specFor(shape, direction)));
            ASSERT_TRUE(matchesGraph(igemmPack(direction), plain.context()).has_value());
        }
        shape.n = int64_t{1} << 31;
        const GraphFixture fixture(buildGraph(specFor(shape, direction)));
        ASSERT_TRUE(jitkc_conv::parseConvProblem(fixture.context(), direction).has_value());
        EXPECT_FALSE(matchesGraph(igemmPack(direction), fixture.context()).has_value());
    }
}

TEST(TestJitkcConvIgemmAdmits, PackedChannelsLastIgnoresTheStridesOfUnitAxes)
{
    // n c d h w = 1 8 1 4 5: the n and d strides are free.
    EXPECT_TRUE(jitkc_conv::packedChannelsLast({0, 1, 0, 40, 8}, {1, 8, 1, 4, 5}));
    EXPECT_TRUE(jitkc_conv::packedChannelsLast({160, 1, 160, 40, 8}, {2, 8, 1, 4, 5}));
    EXPECT_FALSE(jitkc_conv::packedChannelsLast({160, 1, 160, 40, 9}, {2, 8, 1, 4, 5}));
    EXPECT_FALSE(jitkc_conv::packedChannelsLast({160, 20, 160, 5, 1}, {2, 8, 1, 4, 5}));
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
    const auto pack = igemmPack(direction);
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(pack, fixture.context(), igemmKernel(direction, knobs), *bound);
}

TEST(TestJitkcConvIgemmKernel, AtomsRunOnlyWhereTheirInstructionsExist)
{
    if(igemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto shape = nhwc3x3();
    for(const auto direction : DIRECTIONS)
    {
        const Knobs mfma{};
        EXPECT_TRUE(kernelServes(direction, shape, "gfx942", mfma));
        EXPECT_FALSE(kernelServes(direction, shape, "gfx1201", mfma));
        Knobs wmma;
        wmma.atom = "wmma";
        wmma.bn = 64;
        wmma.wn = 4;
        EXPECT_TRUE(kernelServes(direction, shape, "gfx1201", wmma));
        EXPECT_TRUE(kernelServes(direction, shape, "gfx1100", wmma));
        EXPECT_FALSE(kernelServes(direction, shape, "gfx942", wmma));
        Knobs wide;
        wide.atom = "mfma32x16";
        wide.bk = 64;
        EXPECT_TRUE(kernelServes(direction, shape, "gfx950", wide));
        EXPECT_FALSE(kernelServes(direction, shape, "gfx942", wide));
        Knobs fma;
        fma.atom = "fma";
        fma.bm = 64;
        fma.bn = 64;
        fma.wm = 0;
        fma.wn = 0;
        for(const char* arch : {"gfx906", "gfx90a", "gfx942", "gfx1100", "gfx1201"})
        {
            EXPECT_TRUE(kernelServes(direction, shape, arch, fma)) << arch;
        }
    }
}

TEST(TestJitkcConvIgemmKernel, DtypeAndVectorMustFitTheGraph)
{
    if(igemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        auto shape = nhwc3x3();
        Knobs k;
        EXPECT_TRUE(kernelServes(direction, shape, "gfx942", k));
        k.dtype = "bf16";
        EXPECT_FALSE(kernelServes(direction, shape, "gfx942", k));
        k.dtype = "f16";
        shape.c = 60; // forward reduction (backward data: columns) no longer a multiple of 8
        shape.k = 60; // backward data reduction likewise
        EXPECT_FALSE(kernelServes(direction, shape, "gfx942", k));
        k.vec = 1;
        k.bk = 16;
        k.atom = "mfma16";
        k.bm = 64;
        k.bn = 64;
        EXPECT_TRUE(kernelServes(direction, shape, "gfx942", k));
    }
}

TEST(TestJitkcConvIgemmKernel, VariantKnobsServeOnlyTheirFits)
{
    if(igemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto fwd = ConvDirection::FORWARD;
    const auto same = nhwc3x3();
    Knobs halo;
    halo.atom = "mfma16";
    halo.bm = 256;
    halo.bn = 64;
    halo.wm = 4;
    halo.wn = 1;
    halo.halo = 1;
    EXPECT_TRUE(kernelServes(fwd, same, "gfx942", halo));
    auto strided = same;
    strided.stride = {2, 2};
    EXPECT_FALSE(kernelServes(fwd, strided, "gfx942", halo));

    Knobs xcd;
    xcd.xcd = 1;
    EXPECT_TRUE(kernelServes(fwd, same, "gfx942", xcd));
    EXPECT_FALSE(kernelServes(fwd, same, "gfx90a", xcd));
    Knobs big;
    big.bm = 256;
    big.bn = 256;
    big.wn = 4;
    EXPECT_FALSE(kernelServes(fwd, same, "gfx942", big)); // 256 x 256 needs the XCD order there
    EXPECT_TRUE(kernelServes(fwd, same, "gfx90a", big));

    Knobs pack1;
    pack1.atom = "mfma16";
    pack1.bm = 64;
    pack1.bn = 16;
    pack1.wm = 4;
    pack1.wn = 1;
    pack1.pack = 1;
    auto groups8 = same;
    groups8.groups = 8;
    EXPECT_TRUE(kernelServes(fwd, groups8, "gfx942", pack1));
    EXPECT_FALSE(kernelServes(fwd, same, "gfx942", pack1));

    Knobs flat;
    flat.pack = 2;
    auto channels40 = same;
    channels40.c = 40;
    EXPECT_TRUE(kernelServes(fwd, channels40, "gfx942", flat));
    EXPECT_FALSE(kernelServes(fwd, same, "gfx942", flat));

    Knobs dma;
    dma.swz = 1;
    dma.dma = 2;
    dma.xcd = 1;
    dma.bk = 32;
    EXPECT_TRUE(kernelServes(fwd, same, "gfx950", dma));
    EXPECT_FALSE(kernelServes(fwd, same, "gfx942", dma));
}

TEST(TestJitkcConvIgemmEngine, ScoresMatrixCoreTilesBeforeFmaAndLargerTilesFirst)
{
    const auto fwd = ConvDirection::FORWARD;
    Knobs small;
    small.bm = 64;
    small.bn = 64;
    Knobs fma = small;
    fma.atom = "fma";
    EXPECT_GT(jitkc_conv::igemmScore(igemmKernel(fwd, Knobs{})),
              jitkc_conv::igemmScore(igemmKernel(fwd, small)));
    EXPECT_GT(jitkc_conv::igemmScore(igemmKernel(fwd, small)),
              jitkc_conv::igemmScore(igemmKernel(fwd, fma)));
}

TEST(TestJitkcConvIgemmEngine, DispatchNeedsNoWorkspace)
{
    for(const auto direction : DIRECTIONS)
    {
        const GraphFixture fixture(buildGraph(specFor(nhwc3x3(), direction)));
        const auto pack = igemmPack(direction);
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_EQ(dispatchHandler(pack).workspaceBytes(
                      fixture.context(), *bound, igemmKernel(direction, {})),
                  0u);
    }
}

// ---------------------------------------------------------------------------
// Order: after the provider's other conv engines of each direction, before the naive floor.
// ---------------------------------------------------------------------------

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvIgemmOrder, ForwardRanksAfterTheOtherForwardEnginesAndBeforeTheFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto igemm = engineNameToId("jitkc:conv_igemm_fwd");
    const auto naive = engineNameToId("jitkc:conv_naive_fwd");
    const auto aot = engineNameToId("hipkernel:Gfx950ConvFwdAot");
    std::vector<int64_t> ids{naive, igemm, 0x41, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, igemm));
    EXPECT_LT(position(ids, igemm), position(ids, naive));
}

TEST(TestJitkcConvIgemmOrder, BackwardDataRanksAfterTheOtherEnginesAndBeforeTheFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto igemm = engineNameToId("jitkc:conv_igemm_bwd");
    const auto naive = engineNameToId("jitkc:conv_naive_bwd");
    const auto gfx950 = engineNameToId("hipkernel:Gfx950ConvDgradAot");
    std::vector<int64_t> ids{naive, igemm, 0x41, gfx950};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, gfx950), position(ids, igemm));
    EXPECT_LT(position(ids, igemm), position(ids, naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
