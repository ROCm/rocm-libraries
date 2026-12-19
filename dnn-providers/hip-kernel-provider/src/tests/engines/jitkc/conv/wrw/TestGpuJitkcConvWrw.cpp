// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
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
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <nlohmann/json.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvSiblingTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvWrw.cpp
 * @brief jitkc:conv_wrw on the device, through the engine's own match, prepare (JIT compiles of
 *        conv_wrw and its conv_split_reduce auxiliary from the jitkc source tree) and launch (the
 *        partials into the workspace, then the reduce into dw; one split: dw directly), against hipDNN's CPU reference
 *        wgrad, in f32, f16 and bf16. The catalog UKDs the device's target admits for a case run;
 *        each is relaunched over a scrambled workspace and must reproduce dw bit for bit. At most
 *        MAX_UKDS_A_CASE UKDs a case (every UKD runs in the kernel-tree test test_conv_wrw). The
 *        TF32-class sibling jitkc:conv_wrw_tf32 (three-bf16) runs on an f32 graph of the class its
 *        admission takes on every target it ships to (JitkcConvSiblingTestSupport.hpp).
 *
 * Convolution mode: the reference computes cross-correlation, so its gradient is reflected on the
 * host. The JIT compiles run in jitkc-worker: the cases skip unless JITKC_WORKER_PATH is set when
 * the worker is not beside the client; with it set, a failed compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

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

/// Every UKD of the descriptor's hipdnn.catalog of @p dtype, as `jitkc` kernel definitions in
/// the source tree (the device's target is applied by the kernel matcher).
std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> catalogKernels(const std::string& dtype)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> out;
    const auto directory = wrwDirectory();
    if(directory.empty())
    {
        return out;
    }
    std::ifstream file(directory / "conv_wrw.jitkcd.json");
    const auto descriptor = nlohmann::json::parse(file);
    for(const auto& entry : descriptor["hipdnn"]["catalog"])
    {
        std::vector<nlohmann::json> vectors{nlohmann::json::object()};
        for(auto it = entry.begin(); it != entry.end(); ++it)
        {
            std::vector<nlohmann::json> next;
            const auto values
                = it.value().is_array() ? it.value() : nlohmann::json::array({it.value()});
            for(const auto& partial : vectors)
            {
                for(const auto& value : values)
                {
                    auto v = partial;
                    v[it.key()] = value;
                    next.push_back(v);
                }
            }
            vectors = std::move(next);
        }
        for(const auto& v : vectors)
        {
            if(v["dtype"] != dtype)
            {
                continue;
            }
            hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
            kernel.name = "conv_wrw." + v.dump();
            kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
            kernel.source.sourceFile = "conv_wrw.jitkcd.json";
            for(auto it = v.begin(); it != v.end(); ++it)
            {
                if(it.value().is_string())
                {
                    kernel.metadata[it.key()] = it.value().get<std::string>();
                }
                else
                {
                    kernel.metadata[it.key()] = it.value().get<int64_t>();
                }
            }
            // The engine's auxiliaries (its descriptor's hipdnn.auxiliaries), relative to the source
            // tree the UKD resolves in: the shared split reduce is under common/kernels.
            kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = std::string(
                R"({"conv_split_reduce":)"
                R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json",)"
                R"("conv_wrw_reduce_tile":"../conv_wrw_reduce_tile/conv_wrw_reduce_tile.jitkcd.json",)"
                R"("conv_wrw_reduce_deep":"../conv_wrw_reduce_deep/conv_wrw_reduce_deep.jitkcd.json",)"
                R"("conv_wrw_reduce_accurate":)"
                R"("../conv_wrw_reduce_accurate/conv_wrw_reduce_accurate.jitkcd.json"})");
            kernel.originDirectory = directory;
            kernel.treeRoot = convTreeRoot(directory);
            out.push_back(std::move(kernel));
        }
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

template <typename T>
void reflectFilter(Tensor<T>& filter, Tensor<T>& reflected)
{
    const auto& dims = filter.dims();
    const auto* source = static_cast<const T*>(filter.rawHostData());
    auto* target = static_cast<T*>(reflected.rawHostData());
    forEachIndex(dims, [&](const std::vector<int64_t>& index) {
        auto mirror = index;
        for(size_t axis = 2; axis < dims.size(); ++axis)
        {
            mirror[axis] = dims[axis] - 1 - index[axis];
        }
        target[offsetOf(mirror, reflected.strides())] = source[offsetOf(index, filter.strides())];
    });
    reflected.markHostModified();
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

ConvShape shape2d(int64_t c, int64_t k, std::vector<int64_t> input, bool channelsLast)
{
    ConvShape s;
    s.n = 2;
    s.c = c;
    s.k = k;
    s.input = std::move(input);
    s.filter = {3, 3};
    s.prePadding = {1, 1};
    s.postPadding = {1, 1};
    s.channelsLast = channelsLast;
    return s;
}

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"Nchw3x3PartialTiles", shape2d(24, 40, {13, 14}, false)});
    cases.push_back({"Nhwc3x3PartialTiles", shape2d(24, 40, {13, 14}, true)});

    auto strided = shape2d(32, 32, {23, 29}, true);
    strided.filter = {5, 5};
    strided.prePadding = {3, 3};
    strided.postPadding = {3, 3};
    strided.stride = {2, 2};
    strided.dilation = {2, 2};
    cases.push_back({"Nhwc5x5Stride2Dilation2", strided});

    ConvShape oneD;
    oneD.n = 2;
    oneD.c = 16;
    oneD.k = 24;
    oneD.input = {100};
    oneD.filter = {9};
    oneD.prePadding = {12};
    oneD.postPadding = {12};
    oneD.stride = {1};
    oneD.dilation = {3};
    cases.push_back({"OneDK9Dilation3", oneD});

    ConvShape threeD;
    threeD.n = 1;
    threeD.c = 16;
    threeD.k = 16;
    threeD.input = {5, 6, 7};
    threeD.filter = {3, 3, 3};
    threeD.prePadding = {1, 1, 1};
    threeD.postPadding = {1, 1, 1};
    threeD.stride = {1, 1, 1};
    threeD.dilation = {1, 1, 1};
    threeD.channelsLast = true;
    threeD.mode = ConvMode::CONVOLUTION;
    cases.push_back({"ThreeDNhwcConvolutionMode", threeD});

    auto grouped = shape2d(32, 48, {12, 13}, true);
    grouped.groups = 2;
    cases.push_back({"GroupedNhwc", grouped});

    ConvShape small;
    small.n = 3;
    small.c = 64;
    small.k = 64;
    small.input = {4, 4, 4};
    small.filter = {3, 3, 3};
    small.prePadding = {1, 1, 1};
    small.postPadding = {1, 1, 1};
    small.stride = {1, 1, 1};
    small.dilation = {1, 1, 1};
    small.channelsLast = true;
    cases.push_back({"SmallThreeDMapsFlat", small});

    auto asym = shape2d(16, 32, {21, 22}, false);
    asym.prePadding = {1, 1};
    asym.postPadding = {0, 0};
    asym.stride = {2, 2};
    cases.push_back({"NchwStride2AsymmetricPadding", asym});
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

/// UKDs a case runs through the engine.
constexpr int MAX_UKDS_A_CASE = 12;

template <typename T>
void runCase(ConvShape shape)
{
    shape.dataType = dataTypeOf<T>();
    const auto kernels = catalogKernels(std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)));
    if(kernels.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto spec = specFor(shape, ConvDirection::BACKWARD_WEIGHTS);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = wrwPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a well-formed graph";

    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4321;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);

    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> reference(spec.w.dims, spec.w.strides);
    Tensor<T> reflected(spec.w.dims, spec.w.strides);
    CpuFpReferenceConvolution::wgrad(
        x, reference, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    if(reflect)
    {
        reflectFilter(reference, reflected);
    }
    Tensor<T>& expected = reflect ? reflected : reference;
    const auto output = shape.output();
    int64_t reduction = shape.n;
    for(const int64_t extent : output)
    {
        reduction *= extent;
    }
    const float accumulationBound = 1e-6f * static_cast<float>(reduction);

    const auto& handler = dispatchHandler(pack);
    int ran = 0;
    for(const auto& kernel : kernels)
    {
        // Every catalog UKD runs in the kernel-tree test (test_conv_wrw); here the engine path runs
        // the first MAX_UKDS_A_CASE it admits, ring (loop 1) and generic (loop 8) alike.
        if(ran >= MAX_UKDS_A_CASE || !matchesKernel(pack, fixture.context(), kernel, *bound))
        {
            continue;
        }
        SCOPED_TRACE(kernel.name);
        ++ran;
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
        // 0 bytes when the plan has one split (the main kernel writes dw itself).
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
        DeviceWorkspace workspace(std::max<size_t>(workspaceBytes, 1));
        ASSERT_NE(workspace.pointer, nullptr);
        ASSERT_EQ(hipMemset(workspace.pointer, 0xff, workspaceBytes), hipSuccess);
        w.fillWithSentinelValue();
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
            launch, handle.getStream(), w, workspace.pointer, workspaceBytes));
        w.markDeviceModified();
        const auto* actual = static_cast<const T*>(w.rawHostData());
        const auto* want = static_cast<const T*>(expected.rawHostData());
        int64_t mismatches = 0;
        forEachIndex(w.dims(), [&](const std::vector<int64_t>& index) {
            const auto got = static_cast<float>(actual[offsetOf(index, w.strides())]);
            const auto ref = static_cast<float>(want[offsetOf(index, expected.strides())]);
            const float tolerance
                = accumulationBound + 2.0f * storageEpsilon<T>() * (std::fabs(ref) + 1e-3f);
            if(!(std::fabs(got - ref) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at linear index " << offsetOf(index, w.strides()) << ": got "
                              << got << ", want " << ref << ", tolerance " << tolerance;
            }
        });
        EXPECT_EQ(mismatches, 0);
    }
    if(ran == 0)
    {
        GTEST_SKIP() << "no conv_wrw UKD serves this case on this device";
    }
}

class TestGpuJitkcConvWrw : public ::testing::TestWithParam<DeviceCase>
{
};

TEST_P(TestGpuJitkcConvWrw, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam().shape);
}

TEST_P(TestGpuJitkcConvWrw, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam().shape);
}

TEST_P(TestGpuJitkcConvWrw, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam().shape);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvWrw,
                         ::testing::ValuesIn(deviceCases()),
                         [](const auto& info) { return info.param.name; });

namespace sibling = jitkc_conv_sibling_test;

/// jitkc:conv_wrw_tf32 on a 3x3 unit-stride f32 graph with 256 input and 64 output channels: the
/// class its admission takes on gfx942 / gfx950 (9 taps or more, 128 and 64 channels or more) and on
/// gfx11 / gfx12 (256 input channels or more with 9 taps or more). Three-bf16: about 2^-16
/// relative a product apart from fp32, over N x P x Q terms a weight.
void runWrwTf32(bool channelsLast)
{
    sibling::SiblingCase c;
    c.family = "wrw";
    c.kernelDirectory = "conv_wrw";
    c.name = "conv_wrw_tf32";
    c.direction = ConvDirection::BACKWARD_WEIGHTS;
    c.shape = shape2d(256, 64, {9, 10}, channelsLast);
    c.perTerm = 3e-5f;
    c.mustRunOn = {"gfx942", "gfx950", "gfx11", "gfx12"};
    sibling::runSibling(c);
}

TEST(TestGpuJitkcConvWrwTf32, ThreeBf16Nhwc)
{
    SKIP_IF_NO_DEVICES();
    runWrwTf32(true);
}

TEST(TestGpuJitkcConvWrwTf32, ThreeBf16Nchw)
{
    SKIP_IF_NO_DEVICES();
    runWrwTf32(false);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
