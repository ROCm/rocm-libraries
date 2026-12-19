// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvSiblingTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/gemm/JitkcConvGemm.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvGemm.cpp
 * @brief jitkc:conv_gemm_{fwd,bwd} on the device, through each engine's own match, prepare (a JIT
 *        compile of the descriptor in the jitkc source tree, every launch of the plan) and launch
 *        with the workspace the plan asks for, against hipDNN's CPU reference convolution, in f32,
 *        f16 and bf16, NHWC and NCHW: ragged tiles, odd spatial sizes, 1-D / 3-D, and small grids
 *        with long reductions, where the split-K variants run with the fixed-order reduce. Forward
 *        also with fused pointwise chains (bias, scale, residual in the other layout, scalars,
 *        activations), on the main kernel and, split, on the reduce. Each case runs every config of
 *        a fixed set the engine admits on this device; at least one must run. Each run is relaunched
 *        and must reproduce its bits. The TF32-class siblings (jitkc:conv_gemm_{fwd,bwd}_tf32,
 *        three-bf16; jitkc:conv_gemm_{fwd,bwd}_xf32, native xf32 on gfx942, opted in) run on f32
 *        graphs with their shipped catalogs (JitkcConvSiblingTestSupport.hpp), unsplit and with a
 *        long reduction.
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
namespace epi = hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

std::string gemmName(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_gemm_fwd" : "conv_gemm_bwd";
}

PackSymbols gemmPack(ConvDirection direction)
{
    static const std::array<std::array<std::string, 5>, 2> s_symbols = [] {
        std::array<std::array<std::string, 5>, 2> symbols{};
        for(size_t i = 0; i < 2; ++i)
        {
            const auto name
                = gemmName(i == 0 ? ConvDirection::FORWARD : ConvDirection::BACKWARD_DATA);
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

/// One config: the tile knobs without dtype (the planner sets layout and the vector widths).
struct Config
{
    std::string atom;
    int64_t bm, bn, bk, wm, wn, stages, split;
    /// 1: the chunked twin (the Stream-K tail may split it on this device).
    int64_t chunk = 0;
};

std::vector<Config> configsFor(DataType dataType)
{
    if(dataType == DataType::FLOAT)
    {
        return {{"mma", 128, 64, 32, 2, 2, 2, 0},
                {"mma", 128, 64, 32, 2, 2, 2, 0, 1},
                {"mma", 64, 64, 32, 2, 2, 1, 0},
                {"mma", 32, 32, 32, 1, 1, 2, 1},
                {"fma", 64, 64, 16, 1, 1, 2, 0},
                {"fma", 64, 64, 16, 1, 1, 2, 1}};
    }
    return {{"mma", 128, 128, 32, 2, 2, 2, 0},
            {"mma", 64, 64, 32, 2, 2, 1, 0},
            {"mma", 32, 32, 64, 1, 1, 2, 1},
            {"mma", 64, 64, 32, 2, 2, 2, 1},
            {"fma", 64, 64, 16, 1, 1, 2, 0},
            {"fma", 64, 64, 16, 1, 1, 2, 1}};
}

std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition>
    gemmKernel(ConvDirection direction, DataType dataType, const Config& c)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const auto name = gemmName(direction);
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "gemm" / "kernels" / "conv_gemm";
    if(std::filesystem::is_regular_file(directory / (name + ".jitkcd.json")))
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        const std::string dtype(jitkc_conv::jitkcDataTypeName(dataType));
        const int64_t vec = dataType == DataType::FLOAT ? 4 : 8;
        kernel.name = name + "." + dtype + "." + c.atom + "." + std::to_string(c.bm) + "x"
                      + std::to_string(c.bn) + "x" + std::to_string(c.bk) + ".s"
                      + std::to_string(c.stages) + ".split" + std::to_string(c.split) + ".chunk"
                      + std::to_string(c.chunk);
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = name + ".jitkcd.json";
        kernel.metadata
            = {{"dir", std::string(direction == ConvDirection::FORWARD ? "fwd" : "bwd")},
               {"dtype", dtype},
               {"layout", std::string("cl")},
               {"split", c.split},
               {"atom", c.atom},
               {"bm", c.bm},
               {"bn", c.bn},
               {"bk", c.bk},
               {"wm", c.wm},
               {"wn", c.wn},
               {"stages", c.stages},
               {"va", vec},
               {"vb", vec},
               {"chunk", c.chunk}};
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

ConvShape pointwise(int64_t n, int64_t c, int64_t k, std::vector<int64_t> input, bool channelsLast)
{
    ConvShape shape;
    shape.n = n;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter.assign(shape.input.size(), 1);
    shape.prePadding.assign(shape.input.size(), 0);
    shape.postPadding.assign(shape.input.size(), 0);
    shape.stride.assign(shape.input.size(), 1);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

struct DeviceCase
{
    std::string name;
    ConvShape shape;
};

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    for(const bool cl : {true, false})
    {
        const std::string layout = cl ? "Nhwc" : "Nchw";
        cases.push_back({layout + "14x14", pointwise(2, 64, 96, {14, 14}, cl)});
        cases.push_back({layout + "Ragged7x7", pointwise(3, 24, 40, {7, 7}, cl)});
        cases.push_back({layout + "OddChannels", pointwise(2, 3, 5, {2, 5}, cl)});
        cases.push_back({layout + "1d", pointwise(2, 40, 24, {33}, cl)});
        cases.push_back({layout + "3d", pointwise(1, 16, 8, {3, 5, 6}, cl)});
        auto dilatedConv = pointwise(2, 32, 16, {6, 6}, cl);
        dilatedConv.dilation = {2, 3};
        dilatedConv.mode = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION;
        cases.push_back({layout + "DilationConvolutionMode", dilatedConv});
        // A grid of one or two tiles and a long reduction: the split variants run.
        cases.push_back({layout + "SplitLongReduction", pointwise(1, 1536, 64, {2, 2}, cl)});
    }
    return cases;
}

template <typename T>
void runCase(ConvShape shape, ConvDirection direction)
{
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = gemmPack(direction);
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
    const int64_t reduction = forward ? shape.c : shape.k;
    const float accumulationBound = 2e-6f * static_cast<float>(reduction);

    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    const auto& handler = dispatchHandler(pack);
    int ran = 0;
    for(const auto& config : configsFor(shape.dataType))
    {
        const auto kernel = gemmKernel(direction, shape.dataType, config);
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
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
        // A workspace for split plans (partials) and Stream-K plans (the tail's chunk partials; the schedule
        // decides at the launch whether this device uses it).
        const auto problem
            = jitkc_conv::parseConvProblem(fixture.context(), direction, nullptr, false);
        const auto gemm = jitkc_conv::gemmConfigOf(*kernel);
        const bool streamK
            = problem.has_value() && gemm.has_value()
              && jitkc_conv::gemmStreamKOf(*problem,
                                           *gemm,
                                           std::string(hipdnn_plugin_sdk::stripArchFeatures(
                                               fixture.context().deviceProperties.gcnArchName)))
                     .has_value();
        EXPECT_EQ(workspaceBytes > 0, config.split != 0 || streamK);
        void* workspace = nullptr;
        if(workspaceBytes > 0)
        {
            ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
        }
        written.fillWithSentinelValue();
        (void)written.rawDeviceData();
        const auto launch = [&] {
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace);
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
        if(workspace != nullptr)
        {
            (void)hipFree(workspace);
        }
        ++ran;
    }
    EXPECT_GT(ran, 0) << "no config of the set served the case";
}

class TestGpuJitkcConvGemm : public ::testing::TestWithParam<std::tuple<DeviceCase, ConvDirection>>
{
};

TEST_P(TestGpuJitkcConvGemm, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvGemm, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvGemm, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvGemm,
                         ::testing::Combine(::testing::ValuesIn(deviceCases()),
                                            ::testing::Values(ConvDirection::FORWARD,
                                                              ConvDirection::BACKWARD_DATA)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name
                                    + (std::get<1>(info.param) == ConvDirection::FORWARD ? "_FWD"
                                                                                         : "_BWD");
                         });

// ---------------------------------------------------------------------------
// Fused forward chains: on the main kernel, and split, on the reduce.
// ---------------------------------------------------------------------------

PackSymbols gemmForwardPack()
{
    return gemmPack(ConvDirection::FORWARD);
}

template <typename T>
double fusedTolerance()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 1e-4;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 4e-3;
    }
    else
    {
        return 3e-2;
    }
}

void forEachIndex(const std::vector<int64_t>& dims,
                  const std::function<void(const std::vector<int64_t>&)>& visit)
{
    std::vector<int64_t> index(dims.size(), 0);
    while(true)
    {
        visit(index);
        size_t axis = dims.size();
        while(axis > 0)
        {
            --axis;
            if(++index[axis] < dims[axis])
            {
                break;
            }
            index[axis] = 0;
            if(axis == 0)
            {
                return;
            }
        }
    }
}

int64_t offsetOf(const std::vector<int64_t>& index, const std::vector<int64_t>& strides)
{
    int64_t offset = 0;
    for(size_t axis = 0; axis < index.size(); ++axis)
    {
        offset += index[axis] * strides[axis];
    }
    return offset;
}

struct FusedCase
{
    std::string name;
    ConvShape shape;
    std::vector<epi::Step> steps;
};

std::vector<FusedCase> fusedCases()
{
    std::vector<FusedCase> cases;
    for(const bool cl : {true, false})
    {
        const std::string layout = cl ? "Nhwc" : "Nchw";
        const auto shape = pointwise(2, 16, 24, {5, 7}, cl);
        cases.push_back({layout + "BiasRelu", shape, {epi::bias(), epi::relu()}});
        auto zOther = epi::residual();
        zOther.otherLayout = true;
        cases.push_back({layout + "ScaleResidualClippedRelu",
                         pointwise(1, 24, 40, {3, 4, 5}, cl),
                         {epi::scale(), zOther, epi::relu(-1.0F, 6.0F, 0.1F)}});
        auto sub = epi::binary(epi::PointwiseMode::SUB, epi::OperandKind::CONSTANT);
        sub.value = 0.25F;
        sub.operandFirst = true;
        cases.push_back({layout + "ScalarsAndActivations",
                         shape,
                         {epi::binary(epi::PointwiseMode::ADD, epi::OperandKind::DEVICE_SCALAR),
                          sub,
                          epi::unary(epi::PointwiseMode::GELU_APPROX_TANH_FWD)}});
        // Split: the chain runs on the reduce.
        cases.push_back({layout + "SplitBiasResidual",
                         pointwise(1, 1024, 32, {3, 3}, cl),
                         {epi::bias(), epi::residual(), epi::unary(epi::PointwiseMode::TANH_FWD)}});
    }
    return cases;
}

template <typename T>
bool runFused(const FusedCase& fused, const Config& config)
{
    auto shape = fused.shape;
    shape.dataType = dataTypeOf<T>();
    auto steps = fused.steps;
    for(auto& step : steps)
    {
        step.operandType = shape.dataType;
    }
    const auto kernel = gemmKernel(ConvDirection::FORWARD, shape.dataType, config);
    if(!kernel.has_value())
    {
        return false;
    }
    auto spec = epi::fusedSpecFor(shape, steps);
    const GraphFixture fixture(epi::buildFusedGraph(spec), currentDeviceProperties());
    const auto pack = gemmForwardPack();
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    if(!bound.has_value() || !matchesKernel(pack, fixture.context(), *kernel, *bound))
    {
        return false;
    }
    SCOPED_TRACE(kernel->name);
    const auto& handler = dispatchHandler(pack);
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
            return false;
        }
        ADD_FAILURE() << "prepare: " << e.what();
        return true;
    }
    if(prepared == nullptr)
    {
        ADD_FAILURE() << "prepare returned nothing";
        return true;
    }
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
    void* workspace = nullptr;
    if(workspaceBytes > 0)
    {
        EXPECT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
    }

    const TensorSpec& outSpec = spec.tensors.back().tensor;
    Tensor<T> x(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<T> w(spec.conv.w.dims, spec.conv.w.strides);
    Tensor<T> y(outSpec.dims, outSpec.strides);
    constexpr unsigned int SEED = 4321;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    y.fillWithSentinelValue();

    std::vector<std::unique_ptr<Tensor<T>>> operands(steps.size());
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{spec.tensors.back().uid, y.rawDeviceData()}};
    for(size_t i = 0; i < steps.size(); ++i)
    {
        const auto kind = steps[i].operand;
        if(kind == epi::OperandKind::PER_CHANNEL || kind == epi::OperandKind::PER_ELEMENT
           || kind == epi::OperandKind::DEVICE_SCALAR)
        {
            const auto& entry = epi::entryOf(spec, epi::operandUid(i));
            operands[i] = std::make_unique<Tensor<T>>(entry.tensor.dims, entry.tensor.strides);
            operands[i]->fillTensorWithRandomValues(
                -1.0f, 1.0f, SEED + 10 + static_cast<unsigned>(i));
            buffers.push_back({epi::operandUid(i), operands[i]->rawDeviceData()});
        }
    }

    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);
    };
    launch();
    EXPECT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(
        conv_determinism_test::relaunchReproducesOutput(launch, handle.getStream(), y, nullptr, 0));
    y.markDeviceModified();

    Tensor<float> conv(outSpec.dims, outSpec.strides);
    CpuFpReferenceConvolution::fprop(
        x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto* convHost = static_cast<const float*>(conv.rawHostData());
    const auto* actual = static_cast<const T*>(y.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(outSpec.dims, [&](const std::vector<int64_t>& index) {
        auto v = static_cast<double>(convHost[offsetOf(index, outSpec.strides)]);
        for(size_t i = 0; i < steps.size(); ++i)
        {
            auto input = static_cast<double>(steps[i].value);
            if(operands[i] != nullptr)
            {
                const auto& entry = epi::entryOf(spec, epi::operandUid(i));
                std::vector<int64_t> at(index.size(), 0);
                for(size_t a = 0; a < index.size(); ++a)
                {
                    at[a] = entry.tensor.dims[a] == 1 ? 0 : index[a];
                }
                const auto* data = static_cast<const T*>(operands[i]->rawHostData());
                input = static_cast<double>(
                    static_cast<float>(data[offsetOf(at, entry.tensor.strides)]));
            }
            v = epi::applyStep(steps[i], v, input);
        }
        const auto got
            = static_cast<double>(static_cast<float>(actual[offsetOf(index, outSpec.strides)]));
        if(!(std::fabs(got - v) <= fusedTolerance<T>() * (1.0 + std::fabs(v))))
        {
            if(mismatches < 5)
            {
                ADD_FAILURE() << "at offset " << offsetOf(index, outSpec.strides) << ": " << got
                              << " vs " << v;
            }
            ++mismatches;
        }
    });
    EXPECT_EQ(mismatches, 0);
    if(workspace != nullptr)
    {
        (void)hipFree(workspace);
    }
    return true;
}

template <typename T>
void runAllFused()
{
    SKIP_IF_NO_DEVICES();
    for(const auto& fused : fusedCases())
    {
        SCOPED_TRACE(fused.name);
        int ran = 0;
        for(const auto& config : configsFor(dataTypeOf<T>()))
        {
            ran += runFused<T>(fused, config) ? 1 : 0;
        }
        if(ran == 0 && std::getenv("JITKC_WORKER_PATH") == nullptr)
        {
            GTEST_SKIP() << "no config compiled here (set JITKC_WORKER_PATH)";
        }
        EXPECT_GT(ran, 0) << "no config of the set served the fused case";
    }
}

TEST(TestGpuJitkcConvGemmFused, Float)
{
    runAllFused<float>();
}

TEST(TestGpuJitkcConvGemmFused, Half)
{
    runAllFused<Half>();
}

TEST(TestGpuJitkcConvGemmFused, BFloat16)
{
    runAllFused<BFloat16>();
}

namespace sibling = jitkc_conv_sibling_test;

/// A TF32-class sibling of @p direction on @p shape (the catalogs are channels-last).
sibling::SiblingCase
    gemmSibling(const std::string& name, ConvDirection direction, const ConvShape& shape, bool xf32)
{
    sibling::SiblingCase c;
    c.family = "gemm";
    c.kernelDirectory = "conv_gemm";
    c.name = name;
    c.direction = direction;
    c.shape = shape;
    c.fixed = {{"dir", direction == ConvDirection::FORWARD ? "fwd" : "bwd"}};
    if(xf32)
    {
        // Both operands rounded to TF32 (10 mantissa bits): about 2^-10 relative a product.
        c.perTerm = 1e-3f;
        c.mustRunOn = {"gfx942"};
        c.xf32OptIn = true;
    }
    else
    {
        // Three-bf16: about 2^-16 relative a product apart from fp32.
        c.perTerm = 3e-5f;
        c.mustRunOn = {"gfx90a", "gfx942", "gfx950", "gfx11", "gfx12"};
    }
    c.maxRuns = 4;
    return c;
}

void runGemmSibling(const std::string& name, ConvDirection direction, bool xf32)
{
    SCOPED_TRACE("14x14");
    sibling::runSibling(gemmSibling(name, direction, pointwise(2, 64, 96, {14, 14}, true), xf32));
    if(::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped())
    {
        return;
    }
    SCOPED_TRACE("SplitLongReduction");
    sibling::runSibling(gemmSibling(name, direction, pointwise(1, 1536, 64, {2, 2}, true), xf32));
}

TEST(TestGpuJitkcConvGemmTf32, ForwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    runGemmSibling("conv_gemm_fwd_tf32", ConvDirection::FORWARD, false);
}

TEST(TestGpuJitkcConvGemmTf32, BackwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    runGemmSibling("conv_gemm_bwd_tf32", ConvDirection::BACKWARD_DATA, false);
}

TEST(TestGpuJitkcConvGemmTf32, ForwardXf32)
{
    SKIP_IF_NO_DEVICES();
    runGemmSibling("conv_gemm_fwd_xf32", ConvDirection::FORWARD, true);
}

TEST(TestGpuJitkcConvGemmTf32, BackwardXf32)
{
    SKIP_IF_NO_DEVICES();
    runGemmSibling("conv_gemm_bwd_xf32", ConvDirection::BACKWARD_DATA, true);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
