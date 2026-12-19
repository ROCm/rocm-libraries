// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvDirect.cpp
 * @brief jitkc:conv_direct_{fwd,bwd} and jitkc:conv_direct_{fwd,bwd}_tf32 on the device, through each engine's own
 *        graph match, kernel match, workspace query, prepare (JIT compiles of the main kernel and its
 *        auxiliaries in the jitkc source tree) and launch, against hipDNN's CPU reference (fprop, dgrad).
 *        Per case the first catalog config of each kind (mma, fma, rows, channels-first rows) the device admits
 *        runs; the kernel tree test (test_conv_direct) runs every config. Channels-last and packed channels-first
 *        (staged through the shared transposes, or read in place by the channels-first rows configs)
 *        activations, asymmetric padding, convolution mode, 2-D and 3-D. Each case relaunches and must
 *        reproduce its bits.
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

std::filesystem::path directDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto dir = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "direct" / "kernels"
               / "conv_direct";
    if(std::filesystem::is_regular_file(dir / "conv_direct_fwd.jitkcd.json"))
    {
        return dir;
    }
#endif
    return {};
}

PackSymbols directPack(const std::string& name)
{
    // PackSymbols holds views: the names live as long as the process.
    static std::map<std::string, std::array<std::string, 5>> s_names;
    auto& n = s_names[name];
    if(n[0].empty())
    {
        n = {"jitkc:" + name,
             "jitkc." + name + ".graph_match",
             "jitkc." + name + ".kernel_match",
             "jitkc." + name + ".score",
             "jitkc." + name + ".dispatch"};
    }
    return {n[0],
            n[1],
            "",
            n[2],
            n[3],
            n[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

hipdnn_plugin_sdk::ingestor::KernelDefinition directKernel(const std::string& name,
                                                           const nlohmann::json& entry)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = name + "." + entry.dump();
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    for(const auto& [key, value] : entry.items())
    {
        if(value.is_string())
        {
            kernel.metadata[key] = value.get<std::string>();
        }
        else
        {
            kernel.metadata[key] = value.get<int64_t>();
        }
    }
    const nlohmann::json aux = {
        {"conv_direct_format", "conv_direct_format.jitkcd.json"},
        {"conv_direct_large", "conv_direct_large.jitkcd.json"},
        {"conv_split_reduce",
         "../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json"},
        {"conv_tf32_split", "../../../common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json"},
        {"conv_copy_strided",
         "../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json"},
        {"conv_transpose", "../../../common/kernels/conv_transpose/conv_transpose.jitkcd.json"}};
    kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = aux.dump();
    kernel.originDirectory = directDirectory();
    kernel.treeRoot = convTreeRoot(kernel.originDirectory);
    return kernel;
}

std::vector<nlohmann::json> catalog(const std::string& name)
{
    std::ifstream in(directDirectory() / (name + ".jitkcd.json"));
    const auto d = nlohmann::json::parse(in);
    return {d["hipdnn"]["catalog"].begin(), d["hipdnn"]["catalog"].end()};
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

ConvShape withFilter(std::vector<int64_t> input, std::vector<int64_t> filter)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 24;
    shape.k = 40;
    shape.input = std::move(input);
    shape.filter = filter;
    shape.prePadding.assign(filter.size(), 0);
    shape.postPadding.assign(filter.size(), 0);
    for(size_t axis = 0; axis < filter.size(); ++axis)
    {
        shape.prePadding[axis] = filter[axis] / 2;
        shape.postPadding[axis] = filter[axis] / 2;
    }
    shape.stride.assign(filter.size(), 1);
    shape.dilation.assign(filter.size(), 1);
    shape.channelsLast = true;
    return shape;
}

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"Nhwc3x3", withFilter({13, 19}, {3, 3})});
    auto nchw = withFilter({11, 17}, {3, 3});
    nchw.channelsLast = false;
    nchw.prePadding = {1, 0};
    nchw.postPadding = {2, 1};
    nchw.mode = ConvMode::CONVOLUTION;
    cases.push_back({"NchwAsymmetricConvolution", nchw});
    // Packed channels-first, 16-bit rows of whole 16-byte runs: the channels-first rows configs read it in place.
    auto nchwRuns = withFilter({12, 24}, {3, 3});
    nchwRuns.channelsLast = false;
    cases.push_back({"Nchw3x3WholeRuns", nchwRuns});
    cases.push_back({"Nhwc5x5", withFilter({12, 14}, {5, 5})});
    cases.push_back({"Nhwc1x7", withFilter({9, 15}, {1, 7})});
    auto deep = withFilter({5, 7, 9}, {3, 3, 3});
    deep.n = 1;
    deep.postPadding = {2, 1, 1};
    cases.push_back({"Ndhwc3x3x3", deep});
    return cases;
}

void skipTest(const std::string& why)
{
    GTEST_SKIP() << why;
}

/// Runs @p name's first admitted config of @p kind on @p shape through the engine; returns false when no
/// config of that kind serves the case on this device.
template <typename T>
bool runCase(ConvShape shape,
             ConvDirection direction,
             const std::string& name,
             const std::string& kind)
{
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = directPack(name);
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value()) << "the engine refused a case it should serve";
    if(!bound.has_value())
    {
        return true;
    }
    std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> kernel;
    for(const auto& entry : catalog(name))
    {
        // "rows_cf" / "mma_cf": the channels-first rows / halo configs; "rows" / "mma" the channels-last ones.
        const std::string entryKind
            = entry["kind"].get<std::string>() + (entry["cf"].get<int>() != 0 ? "_cf" : "");
        if(entryKind != kind)
        {
            continue;
        }
        const auto candidate = directKernel(name, entry);
        if(matchesKernel(pack, fixture.context(), candidate, *bound))
        {
            kernel = candidate;
            break;
        }
    }
    if(!kernel.has_value())
    {
        return false;
    }
    const auto& handler = dispatchHandler(pack);
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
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
            skipTest(std::string("JIT unavailable here (set JITKC_WORKER_PATH): ") + e.what());
            return true;
        }
        ADD_FAILURE() << "prepare " << kernel->name << ": " << e.what();
        return true;
    }
    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4321;
    Tensor<T>* written = nullptr;
    if(direction == ConvDirection::FORWARD)
    {
        x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        y.fillWithSentinelValue();
        written = &y;
    }
    else
    {
        y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        x.fillWithSentinelValue();
        written = &x;
    }
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    void* workspace = nullptr;
    if(workspaceBytes > 0)
    {
        EXPECT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
    }
    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);
    };
    launch();
    EXPECT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), *written, workspace, workspaceBytes))
        << kernel->name;
    written->markDeviceModified();

    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> reference(written->dims(), written->strides());
    Tensor<T> reflectedW(spec.w.dims, spec.w.strides);
    if(reflect)
    {
        reflectFilter(w, reflectedW);
    }
    const Tensor<T>& filter = reflect ? reflectedW : w;
    if(direction == ConvDirection::FORWARD)
    {
        CpuFpReferenceConvolution::fprop(x,
                                         filter,
                                         reference,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    else
    {
        CpuFpReferenceConvolution::dgrad(reference,
                                         filter,
                                         y,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    int64_t taps = 1;
    for(const int64_t f : shape.filter)
    {
        taps *= f;
    }
    const int64_t reduction = (direction == ConvDirection::FORWARD ? shape.c : shape.k) * taps;
    const bool threeBf16 = name.find("tf32") != std::string::npos;
    const float perTerm = threeBf16 ? 3e-5f : 2e-6f;
    const auto* actual = static_cast<const T*>(written->rawHostData());
    const auto* expected = static_cast<const T*>(reference.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(written->dims(), [&](const std::vector<int64_t>& index) {
        const auto got = static_cast<float>(actual[offsetOf(index, written->strides())]);
        const auto want = static_cast<float>(expected[offsetOf(index, reference.strides())]);
        const float tolerance = perTerm * static_cast<float>(reduction)
                                + 2.0f * storageEpsilon<T>() * (std::fabs(want) + 1e-3f);
        if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
        {
            ADD_FAILURE() << kernel->name << " at " << offsetOf(index, written->strides())
                          << ": got " << got << ", want " << want << ", tolerance " << tolerance;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel->name;
    if(workspace != nullptr)
    {
        (void)hipFree(workspace);
    }
    return true;
}

class TestGpuJitkcConvDirect
    : public ::testing::TestWithParam<std::tuple<DeviceCase, ConvDirection>>
{
};

template <typename T>
void runBothKinds(const ConvShape& shape, ConvDirection direction)
{
    if(directDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const std::string name
        = direction == ConvDirection::FORWARD ? "conv_direct_fwd" : "conv_direct_bwd";
    bool any = false;
    for(const std::string kind : {"mma", "fma", "rows", "rows_cf", "mma_cf"})
    {
        any = runCase<T>(shape, direction, name, kind) || any;
    }
    EXPECT_TRUE(any) << "no catalog config serves the case on this device";
}

TEST_P(TestGpuJitkcConvDirect, Float)
{
    SKIP_IF_NO_DEVICES();
    runBothKinds<float>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvDirect, Half)
{
    SKIP_IF_NO_DEVICES();
    runBothKinds<Half>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

TEST_P(TestGpuJitkcConvDirect, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runBothKinds<BFloat16>(std::get<0>(GetParam()).shape, std::get<1>(GetParam()));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvDirect,
                         ::testing::Combine(::testing::ValuesIn(deviceCases()),
                                            ::testing::Values(ConvDirection::FORWARD,
                                                              ConvDirection::BACKWARD_DATA)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name
                                    + (std::get<1>(info.param) == ConvDirection::FORWARD ? "_FWD"
                                                                                         : "_BWD");
                         });

/// The three-bf16 forward engine on an f32 graph, where the device has a config for it.
TEST(TestGpuJitkcConvDirectTf32, ForwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    if(directDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto shape = withFilter({13, 19}, {3, 3});
    if(!runCase<float>(shape, ConvDirection::FORWARD, "conv_direct_fwd_tf32", "mma"))
    {
        GTEST_SKIP() << "no three-bf16 config ships to this device";
    }
}

/// The three-bf16 backward-data engine on an f32 graph: its first admitted halo config, else its
/// first rows config, where the device has one.
TEST(TestGpuJitkcConvDirectTf32, BackwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    if(directDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto shape = withFilter({13, 19}, {3, 3});
    bool ran = false;
    for(const std::string kind : {"mma", "rows"})
    {
        ran = ran
              || runCase<float>(shape, ConvDirection::BACKWARD_DATA, "conv_direct_bwd_tf32", kind);
    }
    if(!ran)
    {
        GTEST_SKIP() << "no three-bf16 config ships to this device";
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
