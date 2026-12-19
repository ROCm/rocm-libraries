// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvSiblingTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvIgemm.cpp
 * @brief jitkc:conv_igemm_{fwd,bwd} on the device, through each engine's own match, prepare (a
 *        JIT compile of the descriptor in the jitkc source tree) and launch, against hipDNN's CPU
 *        reference convolution, in f32, f16 and bf16. Each case runs every config of a fixed set
 *        (one or more per atom family and variant knob) that the engine admits on this device; at
 *        least one must run. Each run is relaunched and must reproduce its bits. The TF32-class
 *        siblings (jitkc:conv_igemm_{fwd,bwd}_tf32, three-bf16; jitkc:conv_igemm_{fwd,bwd}_xf32,
 *        native xf32 on gfx942, opted in) run on an f32 graph with their shipped catalogs
 *        (JitkcConvSiblingTestSupport.hpp).
 *
 * The JIT compile runs in jitkc-worker: without JITKC_WORKER_PATH the cases skip when it cannot be
 * found; with it set, a failed compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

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

/// One config: the knob vector without dtype (atom, tile, variants).
struct Config
{
    std::string atom;
    int64_t bm, bn, bk, wm, wn, vec;
    int64_t xcd = 0;
    int64_t halo = 0;
    int64_t swz = 0;
    int64_t pack = 0;
};

/// One or more configs per atom family and variant; each case runs those the engine admits.
std::vector<Config> configsFor(DataType dataType, ConvDirection direction)
{
    const bool forward = direction == ConvDirection::FORWARD;
    std::vector<Config> configs;
    if(dataType == DataType::FLOAT)
    {
        configs.push_back({"mfma32", 128, 128, 16, 2, 2, 4});
        configs.push_back({"mfma16", 128, 64, 16, 2, 2, 4});
        configs.push_back({"mfma16", 64, 64, 16, 2, 2, 1});
        configs.push_back({"mfma16", 128, 64, 16, 2, 2, 4, 0, 1});
        configs.push_back({"mfma16", 256, 16, 16, 4, 1, 4, 1});
        configs.push_back({"fma", 64, 64, 16, 0, 0, 1});
        configs.push_back({"fma", 128, 128, 16, 0, 0, 4});
        // gfx1250's exact-fp32 16x16x4 WMMA (the original's gfx1250 tiles)
        configs.push_back({"wmma125", 128, 128, 32, 2, 4, 4});
        configs.push_back({"wmma125", 64, 64, 16, 2, 2, 1});
        configs.push_back({"wmma125", 64, 16, 16, 4, 1, 4});
        if(forward)
        {
            configs.push_back({"mfma16", 64, 16, 16, 4, 1, 4, 0, 0, 0, 1});
            configs.push_back({"mfma16", 64, 64, 16, 2, 2, 4, 0, 0, 0, 2});
        }
        return configs;
    }
    configs.push_back({"mfma32", 128, 128, 32, 2, 2, 8});
    configs.push_back({"mfma16", 128, 64, 32, 2, 2, 8});
    configs.push_back({"mfma16", 64, 64, 16, 2, 2, 1});
    configs.push_back({"mfma16", 256, 64, 32, 4, 1, 8, 0, 1});
    configs.push_back({"mfma32", 256, 256, 32, 2, 4, 8, 1});
    configs.push_back({"mfma32x16", 128, 128, 64, 2, 2, 8, 1});
    configs.push_back({"wmma", 128, 64, 32, 2, 4, 8});
    configs.push_back({"wmma", 64, 64, 16, 2, 2, 1});
    configs.push_back({"wmma", 128, 64, 32, 2, 4, 8, 0, 1});
    // gfx1250's 16x16x32 WMMA (the original's gfx1250 tiles; swz and pack forms)
    configs.push_back({"wmma125", 128, 128, 32, 2, 4, 8});
    configs.push_back({"wmma125", 64, 64, 32, 2, 2, 1});
    configs.push_back({"wmma125", 128, 128, 64, 2, 4, 8, 0, 0, 1});
    configs.push_back({"wmma125", 64, 16, 32, 4, 1, 8, 0, 0, 0, 2});
    configs.push_back({"fma", 64, 64, 32, 0, 0, 8});
    configs.push_back({"fma", 64, 64, 16, 0, 0, 1});
    if(forward)
    {
        configs.push_back({"mfma32", 128, 128, 32, 2, 2, 8, 0, 0, 1});
        configs.push_back({"mfma16", 128, 64, 32, 2, 2, 8, 0, 0, 1, 2});
        configs.push_back({"mfma16", 64, 16, 32, 4, 1, 8, 0, 0, 0, 1});
        configs.push_back({"wmma", 128, 128, 64, 4, 2, 8, 0, 0, 1});
        configs.push_back({"wmma", 64, 16, 32, 4, 1, 8, 0, 0, 0, 1});
    }
    return configs;
}

/// A `jitkc` UKD of the direction's descriptor in the jitkc source tree, or nullopt when this
/// binary runs without the tree beside it.
std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition>
    igemmKernel(ConvDirection direction, DataType dataType, const Config& c)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const auto name = igemmName(direction);
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "igemm" / "kernels" / "conv_igemm";
    if(std::filesystem::is_regular_file(directory / (name + ".jitkcd.json")))
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        const std::string dtype(jitkc_conv::jitkcDataTypeName(dataType));
        kernel.name = name + "." + dtype + "." + c.atom + "." + std::to_string(c.bm) + "x"
                      + std::to_string(c.bn) + "x" + std::to_string(c.bk);
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = name + ".jitkcd.json";
        kernel.metadata
            = {{"dir", std::string(direction == ConvDirection::FORWARD ? "fwd" : "bwd")},
               {"dtype", dtype},
               {"atom", c.atom},
               {"bm", c.bm},
               {"bn", c.bn},
               {"bk", c.bk},
               {"wm", c.wm},
               {"wn", c.wn},
               {"vec", c.vec},
               {"xcd", c.xcd},
               {"halo", c.halo},
               {"swz", c.swz},
               {"dma", int64_t{0}},
               {"pack", c.pack}};
        kernel.originDirectory = directory;
        kernel.treeRoot = directory.parent_path();
        return kernel;
    }
#endif
    (void)direction;
    (void)dataType;
    (void)c;
    return std::nullopt;
}

template <typename T>
float storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 1.2e-7f;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 9.8e-4f;
    }
    else
    {
        return 7.9e-3f;
    }
}

template <typename T>
DataType dataTypeOf()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return DataType::FLOAT;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return DataType::HALF;
    }
    else
    {
        return DataType::BFLOAT16;
    }
}

struct DeviceCase
{
    std::string name;
    ConvShape shape;
};

ConvShape dense(int64_t c,
                int64_t k,
                std::vector<int64_t> input,
                std::vector<int64_t> filter,
                const std::vector<int64_t>& pad)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter = std::move(filter);
    shape.prePadding = pad;
    shape.postPadding = pad;
    shape.stride.assign(shape.input.size(), 1);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = true;
    return shape;
}

// The original's device cases (TestGpuConvIgemm.cpp) the channels-last unsplit core serves:
// tile edges everywhere, 8-wide and 1-wide reduction vectors, groups, 1-D/3-D, asymmetric
// padding, tap packing and flat reductions, the halo's "same" layers, outputs of extent 1.
std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"Nhwc3x3", dense(24, 40, {13, 11}, {3, 3}, {1, 1})});
    cases.push_back({"Nhwc1x1", dense(64, 32, {7, 9}, {1, 1}, {0, 0})});
    cases.push_back({"NhwcSmallChannels", dense(3, 16, {17, 15}, {3, 3}, {1, 1})});
    cases.push_back({"Nhwc1x1NarrowReduction", dense(64, 6, {9, 11}, {1, 1}, {0, 0})});
    auto grouped = dense(32, 48, {12, 13}, {3, 3}, {1, 1});
    grouped.groups = 4;
    grouped.stride = {2, 2};
    cases.push_back({"NhwcGroupedStride2", grouped});
    auto dilated1d = dense(32, 32, {100}, {7}, {9});
    dilated1d.dilation = {3};
    cases.push_back({"Nhwc1dDilated", dilated1d});
    auto upsample = dense(16, 16, {50}, {4}, {1});
    upsample.stride = {2};
    cases.push_back({"Nhwc1dK4Stride2", upsample});
    cases.push_back({"Ndhwc3x3x3", dense(16, 24, {5, 6, 7}, {3, 3, 3}, {1, 1, 1})});
    auto asymmetric = dense(16, 24, {12, 13}, {5, 3}, {0, 2});
    asymmetric.prePadding = {2, 1};
    asymmetric.postPadding = {0, 3};
    asymmetric.dilation = {2, 1};
    asymmetric.stride = {1, 2};
    cases.push_back({"NhwcAsymmetricPaddingDilationStride", asymmetric});
    auto grouped8 = dense(64, 64, {9, 10}, {3, 3}, {2, 2});
    grouped8.groups = 8;
    grouped8.dilation = {2, 2};
    cases.push_back({"NhwcGroups8PerGroup", grouped8});
    auto upsample8 = dense(40, 72, {37}, {8}, {2});
    upsample8.stride = {4};
    cases.push_back({"Nhwc1dK8Stride4", upsample8});
    auto toOne = dense(32, 24, {4, 4}, {3, 3}, {0, 0});
    toOne.stride = {2, 2};
    cases.push_back({"NhwcStride2OutputOne", toOne});
    cases.push_back({"NhwcSameHalo", dense(32, 64, {6, 9}, {3, 3}, {1, 1})});
    cases.push_back({"NhwcFlatReduction", dense(40, 48, {9, 9}, {3, 3}, {1, 1})});
    return cases;
}

template <typename T>
void runCase(ConvShape shape, ConvDirection direction)
{
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = igemmPack(direction);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a case it should serve";

    const bool forward = direction == ConvDirection::FORWARD;
    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 1234;
    (forward ? x : y).fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    Tensor<T>& written = forward ? y : x;

    Tensor<T> reference(written.dims(), written.strides());
    if(forward)
    {
        CpuFpReferenceConvolution::fprop(
            x, w, reference, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    else
    {
        CpuFpReferenceConvolution::dgrad(
            reference, w, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    int64_t taps = 1;
    for(const auto f : shape.filter)
    {
        taps *= f;
    }
    const int64_t reduction = taps * (forward ? shape.c : shape.k) / shape.groups;
    const float accumulationBound = 2e-6f * static_cast<float>(reduction);

    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    const auto& handler = dispatchHandler(pack);
    int ran = 0;
    for(const auto& config : configsFor(shape.dataType, direction))
    {
        const auto kernel = igemmKernel(direction, shape.dataType, config);
        if(!kernel.has_value())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
        if(!matchesKernel(pack, fixture.context(), *kernel, *bound))
        {
            continue;
        }
        SCOPED_TRACE(kernel->name);
        std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
        try
        {
            prepared = handler.prepare(fixture.context(), *bound, *kernel);
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
               && std::getenv("JITKC_WORKER_PATH") == nullptr)
            {
                GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
            }
            ADD_FAILURE() << "prepare: " << e.what();
            continue;
        }
        // The sentinel goes to the device now: the tensor syncs host data at its next
        // rawDeviceData(), which would otherwise land on the first launch's output inside
        // relaunchReproducesOutput.
        written.fillWithSentinelValue();
        (void)written.rawDeviceData();
        const auto launch = [&] {
            handler.launch(
                handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), written, nullptr, 0));
        written.markDeviceModified();
        const auto* actual = static_cast<const T*>(written.rawHostData());
        const auto* expected = static_cast<const T*>(reference.rawHostData());
        int64_t count = 1;
        for(const auto d : written.dims())
        {
            count *= d;
        }
        int64_t mismatches = 0;
        for(int64_t i = 0; i < count; ++i)
        {
            const auto got = static_cast<float>(actual[i]);
            const auto want = static_cast<float>(expected[i]);
            const float tolerance
                = accumulationBound + 2.0f * storageEpsilon<T>() * (std::fabs(want) + 1e-3f);
            if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at " << i << ": got " << got << ", want " << want;
            }
        }
        EXPECT_EQ(mismatches, 0);
        ++ran;
    }
    EXPECT_GT(ran, 0) << "no config of the set served the case";
}

class TestGpuJitkcConvIgemm : public ::testing::TestWithParam<std::tuple<DeviceCase, ConvDirection>>
{
};

TEST_P(TestGpuJitkcConvIgemm, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvIgemm, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvIgemm, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvIgemm,
                         ::testing::Combine(::testing::ValuesIn(deviceCases()),
                                            ::testing::Values(ConvDirection::FORWARD,
                                                              ConvDirection::BACKWARD_DATA)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name
                                    + (std::get<1>(info.param) == ConvDirection::FORWARD ? "_FWD"
                                                                                         : "_BWD");
                         });

namespace sibling = jitkc_conv_sibling_test;

/// A TF32-class sibling of @p direction on a 3x3 f32 graph whose channels a group divide by the
/// catalogs' vector width (4).
sibling::SiblingCase igemmSibling(const std::string& name, ConvDirection direction)
{
    sibling::SiblingCase c;
    c.family = "igemm";
    c.kernelDirectory = "conv_igemm";
    c.name = name;
    c.direction = direction;
    c.shape = dense(24, 40, {13, 11}, {3, 3}, {1, 1});
    c.fixed = {{"dir", direction == ConvDirection::FORWARD ? "fwd" : "bwd"}};
    return c;
}

/// Three-bf16: about 2^-16 relative a product apart from fp32 (the direct and group siblings'
/// bound); its bf16 atoms ship to gfx90a, gfx942, gfx950, gfx11 and gfx12.
sibling::SiblingCase threeBf16(const std::string& name, ConvDirection direction)
{
    auto c = igemmSibling(name, direction);
    c.perTerm = 3e-5f;
    c.mustRunOn = {"gfx90a", "gfx942", "gfx950", "gfx11", "gfx12"};
    return c;
}

/// Native xf32: both operands rounded to TF32 (10 mantissa bits, nearest even), about 2^-10
/// relative a product; gfx942 only, and only when opted in.
sibling::SiblingCase nativeXf32(const std::string& name, ConvDirection direction)
{
    auto c = igemmSibling(name, direction);
    c.perTerm = 1e-3f;
    c.mustRunOn = {"gfx942"};
    c.xf32OptIn = true;
    return c;
}

TEST(TestGpuJitkcConvIgemmTf32, ForwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    sibling::runSibling(threeBf16("conv_igemm_fwd_tf32", ConvDirection::FORWARD));
}

TEST(TestGpuJitkcConvIgemmTf32, BackwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    sibling::runSibling(threeBf16("conv_igemm_bwd_tf32", ConvDirection::BACKWARD_DATA));
}

TEST(TestGpuJitkcConvIgemmTf32, ForwardXf32)
{
    SKIP_IF_NO_DEVICES();
    sibling::runSibling(nativeXf32("conv_igemm_fwd_xf32", ConvDirection::FORWARD));
}

TEST(TestGpuJitkcConvIgemmTf32, BackwardXf32)
{
    SKIP_IF_NO_DEVICES();
    sibling::runSibling(nativeXf32("conv_igemm_bwd_xf32", ConvDirection::BACKWARD_DATA));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
