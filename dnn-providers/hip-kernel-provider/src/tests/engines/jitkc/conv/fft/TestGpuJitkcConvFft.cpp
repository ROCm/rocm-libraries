// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <nlohmann/json.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvFft.cpp
 * @brief jitkc:conv_fft_{fwd,bwd,wrw} on the device, through the engines' own match, prepare
 *        (JIT compiles of every stage from the jitkc source tree) and launch, against hipDNN's
 *        CPU reference (f64 accumulation) in f32, f16 and bf16: dense, NHWC grouped and dilated
 *        with asymmetric padding, 1-D, depthwise, convolution mode, and several chunks (the
 *        workspace cap lowered). The admission floor is off, so small problems run every
 *        fitting config; up to MAX_UKDS_A_CASE UKDs a case, spread over the catalog. Each is
 *        relaunched over a scrambled workspace and must reproduce its output bit for bit. The
 *        forward engine also runs fused epilogues (bias + relu, residual; one chain over several
 *        chunks, each chunk's output launch applying it to its own tiles). Bound: the original's
 *        FFT error model, 8 log2(th tw) u32 of the largest reference magnitude plus the
 *        storage roundings.
 *
 * The JIT compiles run in jitkc-worker: the cases skip unless JITKC_WORKER_PATH is set when the
 * worker is not beside the client; with it set, a failed compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

std::string stemOf(ConvDirection direction)
{
    if(direction == ConvDirection::FORWARD)
    {
        return "conv_fft_fwd";
    }
    return direction == ConvDirection::BACKWARD_DATA ? "conv_fft_bwd" : "conv_fft_wrw";
}

PackSymbols fftPack(ConvDirection direction)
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

std::filesystem::path fftDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory
        = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "fft" / "kernels" / "conv_fft";
    if(std::filesystem::is_regular_file(directory / "conv_fft_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

/// Every UKD of the direction descriptor's hipdnn.catalog in @p dtype, as `jitkc` kernel
/// definitions in the source tree (metadata: the descriptor's metadata_knobs).
std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> catalogKernels(ConvDirection direction,
                                                                          const std::string& dtype)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> out;
    const auto directory = fftDirectory();
    if(directory.empty())
    {
        return out;
    }
    const std::string stem = stemOf(direction);
    std::ifstream file(directory / (stem + ".jitkcd.json"));
    const auto descriptor = nlohmann::json::parse(file);
    for(const auto& entry : descriptor["hipdnn"]["catalog"])
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        kernel.name = stem + "." + entry.dump();
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = stem + ".jitkcd.json";
        kernel.metadata["dtype"] = dtype;
        for(auto it = entry.begin(); it != entry.end(); ++it)
        {
            if(it.key() == "stage" || it.key() == "nanfix")
            {
                continue; // not metadata knobs: the UKD compiles them at their defaults
            }
            if(it.value().is_string())
            {
                kernel.metadata[it.key()] = it.value().get<std::string>();
            }
            else
            {
                kernel.metadata[it.key()] = it.value().get<int64_t>();
            }
        }
        kernel.originDirectory = directory;
        kernel.treeRoot = directory.parent_path();
        out.push_back(std::move(kernel));
    }
    return out;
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

/// The spatial mirror of a filter-shaped index (k, c, r, s): (k, c, R-1-r, S-1-s).
std::vector<int64_t> mirrored(const std::vector<int64_t>& index, const std::vector<int64_t>& dims)
{
    auto m = index;
    for(size_t axis = 2; axis < dims.size(); ++axis)
    {
        m[axis] = dims[axis] - 1 - index[axis];
    }
    return m;
}

template <typename T>
double storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return std::ldexp(1.0, -24);
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return std::ldexp(1.0, -11);
    }
    else
    {
        return std::ldexp(1.0, -8);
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
    /// The workspace cap the case runs under (0: the default), to force several chunks.
    int64_t workspaceCap = 0;
    /// Run with the non-finite fallback on (finite inputs: the same outputs as without it).
    bool nanfix = false;
};

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    ConvShape dense;
    dense.n = 2;
    dense.c = 6;
    dense.k = 10;
    dense.input = {19, 23};
    dense.filter = {5, 5};
    dense.prePadding = dense.postPadding = {2, 2};
    cases.push_back({"Dense5x5Nchw", dense, 0});

    ConvShape grouped;
    grouped.n = 2;
    grouped.c = 8;
    grouped.k = 12;
    grouped.groups = 2;
    grouped.input = {17, 29};
    grouped.filter = {3, 7};
    grouped.dilation = {2, 1};
    grouped.prePadding = {1, 3};
    grouped.postPadding = {3, 0};
    grouped.channelsLast = true;
    cases.push_back({"GroupedDilatedAsymmetricNhwc", grouped, 0});

    ConvShape oneD;
    oneD.n = 3;
    oneD.c = 16;
    oneD.k = 8;
    oneD.input = {100};
    oneD.filter = {15};
    oneD.prePadding = oneD.postPadding = {7};
    oneD.stride = {1};
    oneD.dilation = {1};
    cases.push_back({"OneDK15", oneD, 0});

    ConvShape depthwise;
    depthwise.n = 2;
    depthwise.c = depthwise.k = depthwise.groups = 6;
    depthwise.input = {30, 27};
    depthwise.filter = {13, 13};
    depthwise.prePadding = depthwise.postPadding = {6, 6};
    cases.push_back({"Depthwise13x13", depthwise, 0});

    auto convolution = dense;
    convolution.mode = ConvMode::CONVOLUTION;
    convolution.channelsLast = true;
    cases.push_back({"ConvolutionModeNhwc", convolution, 0});

    ConvShape chunked;
    chunked.n = 40;
    chunked.c = 4;
    chunked.k = 4;
    chunked.input = {20, 20};
    chunked.filter = {3, 3};
    chunked.prePadding = chunked.postPadding = {1, 1};
    // About 64 tiles of 16x16 transforms: 160 tiles run in 3 chunks (other transforms more).
    cases.push_back({"SeveralChunks", chunked, int64_t{1} << 20});
    cases.push_back({"Dense5x5NanFix", dense, 0, true});
    cases.push_back({"SeveralChunksNanFix", chunked, int64_t{1} << 20, true});
    cases.push_back({"Depthwise13x13NanFix", depthwise, 0, true});
    return cases;
}

struct DeviceWorkspace
{
    explicit DeviceWorkspace(size_t bytes)
    {
        if(bytes > 0 && hipMalloc(&pointer, bytes) != hipSuccess)
        {
            pointer = nullptr;
        }
    }
    ~DeviceWorkspace()
    {
        if(pointer != nullptr)
        {
            static_cast<void>(hipFree(pointer));
        }
    }
    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;
    DeviceWorkspace(DeviceWorkspace&&) = delete;
    DeviceWorkspace& operator=(DeviceWorkspace&&) = delete;
    void* pointer = nullptr;
};

/// UKDs a case runs through the engine, spread over the admitted ones (every stage of every
/// config compiles in the kernel-tree test test_conv_fft and the catalog compile sweep).
constexpr size_t MAX_UKDS_A_CASE = 6;

/// The tile size of a UKD (its metadata).
int64_t tilePoints(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    return kernel.getIntMetadata("th") * kernel.getIntMetadata("tw");
}

template <typename T>
void runCase(const DeviceCase& c, ConvDirection direction)
{
    auto shape = c.shape;
    shape.dataType = dataTypeOf<T>();
    const auto kernels
        = catalogKernels(direction, std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)));
    if(kernels.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const ScopedEnvironmentVariableSetter floorOff("HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR", "0");
    std::optional<ScopedEnvironmentVariableSetter> cap;
    std::optional<ScopedEnvironmentVariableSetter> nanfix;
    if(c.nanfix)
    {
        nanfix.emplace("HIP_KERNEL_PROVIDER_JITKC_CONV_FFT_NANFIX", "1");
    }
    if(c.workspaceCap > 0)
    {
        cap.emplace("HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP", std::to_string(c.workspaceCap));
    }
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = fftPack(direction);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a well-formed graph";

    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4321;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 2);

    // The reference computes cross-correlation: convolution mode reflects the filter (forward,
    // backward data) or the weight gradient (backward weights) on the host.
    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> wRef(spec.w.dims, spec.w.strides);
    {
        const auto* from = static_cast<const T*>(w.rawHostData());
        auto* to = static_cast<T*>(wRef.rawHostData());
        forEachIndex(spec.w.dims, [&](const std::vector<int64_t>& index) {
            const auto at = reflect ? mirrored(index, spec.w.dims) : index;
            to[offsetOf(at, spec.w.strides)] = from[offsetOf(index, spec.w.strides)];
        });
        wRef.markHostModified();
    }
    Tensor<T>* output = nullptr;
    const TensorSpec* outSpec = nullptr;
    std::unique_ptr<Tensor<double>> expected;
    if(direction == ConvDirection::FORWARD)
    {
        expected = std::make_unique<Tensor<double>>(spec.y.dims, spec.y.strides);
        CpuFpReferenceConvolution::fprop<T, T, double, double>(
            x, wRef, *expected, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
        output = &y;
        outSpec = &spec.y;
    }
    else if(direction == ConvDirection::BACKWARD_DATA)
    {
        expected = std::make_unique<Tensor<double>>(spec.x.dims, spec.x.strides);
        CpuFpReferenceConvolution::dgrad<double, T, T, double>(
            *expected, wRef, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
        output = &x;
        outSpec = &spec.x;
    }
    else
    {
        expected = std::make_unique<Tensor<double>>(spec.w.dims, spec.w.strides);
        CpuFpReferenceConvolution::wgrad<T, double, T, double>(
            x, *expected, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
        output = &w;
        outSpec = &spec.w;
    }
    const bool mirrorOutput = reflect && direction == ConvDirection::BACKWARD_WEIGHTS;
    const auto* want = static_cast<const double*>(expected->rawHostData());
    double maxRef = 0;
    forEachIndex(outSpec->dims, [&](const std::vector<int64_t>& index) {
        maxRef = std::max(maxRef, std::fabs(want[offsetOf(index, outSpec->strides)]));
    });

    std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*> admitted;
    for(const auto& kernel : kernels)
    {
        if(matchesKernel(pack, fixture.context(), kernel, *bound))
        {
            admitted.push_back(&kernel);
        }
    }
    if(admitted.empty())
    {
        GTEST_SKIP() << "no conv_fft UKD serves this case";
    }
    const size_t step = std::max<size_t>(1, admitted.size() / MAX_UKDS_A_CASE);
    const auto& handler = dispatchHandler(pack);
    for(size_t i = 0; i < admitted.size(); i += step)
    {
        const auto& kernel = *admitted[i];
        SCOPED_TRACE(kernel.name);
        std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
        try
        {
            prepared = handler.prepare(fixture.context(), *bound, kernel);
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
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
        ASSERT_GT(workspaceBytes, 0u);
        if(c.workspaceCap > 0)
        {
            EXPECT_LE(workspaceBytes, static_cast<size_t>(c.workspaceCap));
        }
        DeviceWorkspace workspace(workspaceBytes);
        ASSERT_NE(workspace.pointer, nullptr);
        ASSERT_EQ(hipMemset(workspace.pointer, 0xff, workspaceBytes), hipSuccess);
        output->fillWithSentinelValue();
        const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
            hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
        const Handle handle;
        const auto launch = [&] {
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace.pointer);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), *output, workspace.pointer, workspaceBytes));
        output->markDeviceModified();
        const auto* actual = static_cast<const T*>(output->rawHostData());
        const double absBound = 8.0 * std::log2(static_cast<double>(tilePoints(kernel)))
                                * std::ldexp(1.0, -24) * maxRef;
        int64_t mismatches = 0;
        forEachIndex(outSpec->dims, [&](const std::vector<int64_t>& index) {
            const auto at = mirrorOutput ? mirrored(index, outSpec->dims) : index;
            const auto got = static_cast<double>(
                static_cast<float>(actual[offsetOf(index, outSpec->strides)]));
            const double ref = want[offsetOf(at, outSpec->strides)];
            const double tolerance = absBound + 3.0 * storageEpsilon<T>() * std::fabs(ref);
            if(!(std::fabs(got - ref) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at linear index " << offsetOf(index, outSpec->strides) << ": got "
                              << got << ", want " << ref << ", tolerance " << tolerance;
            }
        });
        EXPECT_EQ(mismatches, 0);
    }
}

struct Param
{
    DeviceCase c;
    ConvDirection direction;
};

std::vector<Param> params()
{
    std::vector<Param> out;
    for(const auto& c : deviceCases())
    {
        for(const auto direction :
            {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
        {
            out.push_back({c, direction});
        }
    }
    return out;
}

class TestGpuJitkcConvFft : public ::testing::TestWithParam<Param>
{
};

TEST_P(TestGpuJitkcConvFft, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam().c, GetParam().direction);
}

TEST_P(TestGpuJitkcConvFft, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam().c, GetParam().direction);
}

TEST_P(TestGpuJitkcConvFft, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam().c, GetParam().direction);
}

INSTANTIATE_TEST_SUITE_P(
    , TestGpuJitkcConvFft, ::testing::ValuesIn(params()), [](const auto& info) {
        return info.param.c.name + "_" + stemOf(info.param.direction).substr(9);
    });

// ---------------------------------------------------------------------------
// Fused forward epilogues: the output stage applies the chain before its one rounding
// ---------------------------------------------------------------------------

namespace epi = jitkc_conv_epilogue_test;

/// @p severalChunks: the SeveralChunks case's shape under its workspace cap, so the plan writes y
/// from one output launch a chunk and each applies the chain to its own tiles.
template <typename T>
void runFused(const std::string& name,
              const std::vector<epi::Step>& chain,
              bool channelsLast,
              bool severalChunks = false)
{
    SCOPED_TRACE(name + (channelsLast ? " NHWC" : " NCHW") + (severalChunks ? " chunked" : ""));
    ConvShape shape;
    if(severalChunks)
    {
        shape.n = 40;
        shape.c = 4;
        shape.k = 4;
        shape.input = {20, 20};
        shape.filter = {3, 3};
        shape.prePadding = shape.postPadding = {1, 1};
    }
    else
    {
        shape.n = 2;
        shape.c = 6;
        shape.k = 10;
        shape.input = {19, 23};
        shape.filter = {5, 5};
        shape.prePadding = shape.postPadding = {2, 2};
    }
    shape.channelsLast = channelsLast;
    shape.dataType = dataTypeOf<T>();
    auto steps = chain;
    for(auto& step : steps)
    {
        step.operandType = shape.dataType;
    }
    const auto kernels = catalogKernels(ConvDirection::FORWARD,
                                        std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)));
    if(kernels.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const ScopedEnvironmentVariableSetter floorOff("HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR", "0");
    std::optional<ScopedEnvironmentVariableSetter> cap;
    if(severalChunks)
    {
        cap.emplace("HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP", std::to_string(int64_t{1} << 20));
    }
    auto spec = epi::fusedSpecFor(shape, steps);
    const GraphFixture fixture(epi::buildFusedGraph(spec), currentDeviceProperties());
    const auto pack = fftPack(ConvDirection::FORWARD);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    const hipdnn_plugin_sdk::ingestor::KernelDefinition* kernel = nullptr;
    for(const auto& k : kernels)
    {
        if(k.getIntMetadata("th") == 16 && k.getIntMetadata("tm") == 4
           && matchesKernel(pack, fixture.context(), k, *bound))
        {
            kernel = &k;
            break;
        }
    }
    ASSERT_NE(kernel, nullptr);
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
            GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
        }
        FAIL() << "prepare: " << e.what();
    }
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
    DeviceWorkspace workspace(workspaceBytes);
    ASSERT_NE(workspace.pointer, nullptr);

    const epi::TensorSpec& outSpec = spec.tensors.back().tensor;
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
        if(kind == epi::OperandKind::PER_CHANNEL || kind == epi::OperandKind::PER_ELEMENT)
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
        handler.launch(handle,
                       *prepared,
                       buffers.data(),
                       static_cast<uint32_t>(buffers.size()),
                       workspace.pointer);
    };
    launch();
    ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), y, workspace.pointer, workspaceBytes));
    y.markDeviceModified();

    Tensor<double> conv(outSpec.dims, outSpec.strides);
    CpuFpReferenceConvolution::fprop<T, T, double, double>(
        x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto* convHost = static_cast<const double*>(conv.rawHostData());
    double maxRef = 0;
    forEachIndex(outSpec.dims, [&](const std::vector<int64_t>& index) {
        maxRef = std::max(maxRef, std::fabs(convHost[offsetOf(index, outSpec.strides)]));
    });
    // The conv's FFT error passes through the chain (slope at most 1 for these steps, per-element
    // operands added): the conv bound plus the chain's storage roundings.
    const double convBound = 8.0 * std::log2(static_cast<double>(tilePoints(*kernel)))
                             * std::ldexp(1.0, -24) * maxRef * 2.0;
    const auto* actual = static_cast<const T*>(y.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(outSpec.dims, [&](const std::vector<int64_t>& index) {
        auto v = convHost[offsetOf(index, outSpec.strides)];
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
        const double tolerance = convBound + 3.0 * storageEpsilon<T>() * (1.0 + std::fabs(v));
        if(!(std::fabs(got - v) <= tolerance) && ++mismatches <= 5)
        {
            ADD_FAILURE() << "at offset " << offsetOf(index, outSpec.strides) << ": " << got
                          << " vs " << v;
        }
    });
    EXPECT_EQ(mismatches, 0);
}

template <typename T>
void runFusedAll()
{
    for(const bool channelsLast : {false, true})
    {
        runFused<T>("BiasRelu", {epi::bias(), epi::relu()}, channelsLast);
        runFused<T>("ScaleResidual", {epi::scale(), epi::residual()}, channelsLast);
        runFused<T>("BiasResidualRelu",
                    {epi::bias(), epi::residual(), epi::relu()},
                    channelsLast,
                    /*severalChunks=*/true);
    }
}

TEST(TestGpuJitkcConvFftFused, Float)
{
    SKIP_IF_NO_DEVICES();
    runFusedAll<float>();
}

TEST(TestGpuJitkcConvFftFused, Half)
{
    SKIP_IF_NO_DEVICES();
    runFusedAll<Half>();
}

TEST(TestGpuJitkcConvFftFused, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runFusedAll<BFloat16>();
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
