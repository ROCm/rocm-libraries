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
#include <set>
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
#include "engines/jitkc/conv/winograd/JitkcConvWinograd.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvWinograd.cpp
 * @brief jitkc:conv_winograd_{fwd,bwd}{,_bf16,_f43} on the device, through each engine's own graph match, kernel
 *        match, workspace query, prepare (JIT compiles of every stage in the jitkc source tree) and launch,
 *        against hipDNN's CPU reference (fprop, dgrad). Per case the first catalog config of each variant the
 *        device admits runs (the kernel tree test, test_conv_winograd, runs every config). NCHW and NHWC, stride
 *        1 and 2, asymmetric padding, groups, convolution mode; an llc config with a forced small cache slices
 *        the batch. The tolerance is the original's: the largest sum of |products| among the outputs within the
 *        tile's reach, times the bound for the dtype and tile. Each case relaunches and must reproduce its bits.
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

std::filesystem::path winogradDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto dir = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "winograd" / "kernels"
               / "conv_winograd";
    if(std::filesystem::is_regular_file(dir / "conv_winograd_fwd.jitkcd.json"))
    {
        return dir;
    }
#endif
    return {};
}

PackSymbols winogradPack(const std::string& name)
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

hipdnn_plugin_sdk::ingestor::KernelDefinition winogradKernel(const std::string& name,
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
    const nlohmann::json aux
        = {{"conv_copy_strided",
            "../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json"},
           {"conv_transpose", "../../../common/kernels/conv_transpose/conv_transpose.jitkcd.json"}};
    kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = aux.dump();
    kernel.originDirectory = winogradDirectory();
    kernel.treeRoot = convTreeRoot(kernel.originDirectory);
    return kernel;
}

/// The descriptor's catalog entries; the direction knob (one value) is added where an entry leaves it out.
std::vector<nlohmann::json> catalog(const std::string& name)
{
    std::ifstream in(winogradDirectory() / (name + ".jitkcd.json"));
    const auto d = nlohmann::json::parse(in);
    std::string direction;
    for(const auto& k : d["knobs"])
    {
        if(k["name"] == "direction")
        {
            direction = k["values"][0];
        }
    }
    std::vector<nlohmann::json> out;
    for(auto entry : d["hipdnn"]["catalog"])
    {
        entry["direction"] = direction;
        out.push_back(entry);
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
void absoluteValues(Tensor<T>& source, Tensor<T>& target)
{
    const auto* from = static_cast<const T*>(source.rawHostData());
    auto* to = static_cast<T*>(target.rawHostData());
    forEachIndex(source.dims(), [&](const std::vector<int64_t>& index) {
        const auto v = static_cast<float>(from[offsetOf(index, source.strides())]);
        to[offsetOf(index, target.strides())] = static_cast<T>(std::fabs(v));
    });
    target.markHostModified();
}

/// The largest magnitude within @p reach of each output (n, c, h, w row-major order of forEachIndex).
template <typename T>
std::vector<float> tileMagnitudes(Tensor<T>& magnitude, int64_t reach)
{
    const auto& dims = magnitude.dims();
    const auto* data = static_cast<const T*>(magnitude.rawHostData());
    std::vector<float> result;
    forEachIndex(dims, [&](const std::vector<int64_t>& index) {
        float largest = 0.0f;
        for(int64_t dh = -reach; dh <= reach; ++dh)
        {
            for(int64_t dw = -reach; dw <= reach; ++dw)
            {
                auto neighbour = index;
                neighbour[2] += dh;
                neighbour[3] += dw;
                if(neighbour[2] < 0 || neighbour[2] >= dims[2] || neighbour[3] < 0
                   || neighbour[3] >= dims[3])
                {
                    continue;
                }
                largest = std::max(
                    largest, static_cast<float>(data[offsetOf(neighbour, magnitude.strides())]));
            }
        }
        result.push_back(largest);
    });
    return result;
}

template <typename T>
float storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 6e-8f;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 4.9e-4f;
    }
    else
    {
        return 3.9e-3f;
    }
}

template <typename T>
float winogradBound(int64_t m)
{
    if constexpr(std::is_same_v<T, float>)
    {
        return m == 4 ? 5e-5f : 1e-5f;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 2e-3f;
    }
    else
    {
        return 1.6e-2f;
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

ConvShape shapeOf(std::vector<int64_t> input, int64_t c, int64_t k, bool channelsLast)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.stride = {1, 1};
    shape.dilation = {1, 1};
    shape.channelsLast = channelsLast;
    return shape;
}

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"Nchw", shapeOf({13, 15}, 24, 40, false)});
    cases.push_back({"Nhwc", shapeOf({12, 11}, 32, 24, true)});
    auto asym = shapeOf({11, 17}, 16, 20, false);
    asym.prePadding = {2, 0};
    asym.postPadding = {0, 1};
    asym.mode = ConvMode::CONVOLUTION;
    cases.push_back({"NchwAsymmetricConvolution", asym});
    auto groups = shapeOf({9, 10}, 24, 16, true);
    groups.groups = 4;
    cases.push_back({"NhwcGroups", groups});
    auto strided = shapeOf({14, 13}, 12, 20, false);
    strided.stride = {2, 2};
    cases.push_back({"NchwStride2", strided});
    auto stridedLast = shapeOf({12, 15}, 8, 16, true);
    stridedLast.stride = {2, 2};
    stridedLast.prePadding = {0, 0};
    stridedLast.postPadding = {0, 0};
    cases.push_back({"NhwcStride2Pad0", stridedLast});
    return cases;
}

void skipTest(const std::string& why)
{
    GTEST_SKIP() << why;
}

/// Runs @p name's first admitted config of @p variant (llc: the llc plan) on @p shape through the engine;
/// false when no config of that kind serves the case on this device.
template <typename T>
bool runCase(ConvShape shape,
             ConvDirection direction,
             const std::string& name,
             const std::string& variant,
             bool llc)
{
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = winogradPack(name);
    const auto bound = matchesGraph(pack, fixture.context());
    if(!bound.has_value())
    {
        ADD_FAILURE() << name << " refused a case it should serve";
        return true;
    }
    std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> kernel;
    for(const auto& entry : catalog(name))
    {
        // "coop16": the cooperative variant's 16-bin layout (bins 16).
        const bool bins16 = variant == "coop16";
        if(entry["variant"] != (bins16 ? std::string("coop") : variant)
           || (entry["variant"] == "coop" && (entry.value("bins", 0) == 16) != bins16)
           || (entry.value("llc", 0) == 1) != llc)
        {
            continue;
        }
        const auto candidate = winogradKernel(name, entry);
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
    const bool forward = direction == ConvDirection::FORWARD;
    Tensor<T>* written = forward ? &y : &x;
    if(forward)
    {
        x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        y.fillWithSentinelValue();
    }
    else
    {
        y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        x.fillWithSentinelValue();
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
    Tensor<T> reflectedW(spec.w.dims, spec.w.strides);
    if(reflect)
    {
        reflectFilter(w, reflectedW);
    }
    Tensor<T>& filter = reflect ? reflectedW : w;
    Tensor<T> reference(written->dims(), written->strides());
    Tensor<T> magnitude(written->dims(), written->strides());
    Tensor<T> absX(spec.x.dims, spec.x.strides);
    Tensor<T> absW(spec.w.dims, spec.w.strides);
    Tensor<T> absY(spec.y.dims, spec.y.strides);
    absoluteValues(filter, absW);
    if(forward)
    {
        absoluteValues(x, absX);
        CpuFpReferenceConvolution::fprop(x,
                                         filter,
                                         reference,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
        CpuFpReferenceConvolution::fprop(absX,
                                         absW,
                                         magnitude,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    else
    {
        absoluteValues(y, absY);
        CpuFpReferenceConvolution::dgrad(reference,
                                         filter,
                                         y,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
        CpuFpReferenceConvolution::dgrad(magnitude,
                                         absW,
                                         absY,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    const int64_t m = kernel->getIntMetadata("m");
    const auto scale = tileMagnitudes(magnitude, (!forward && shape.stride[0] == 2) ? 5 : 3);
    const float relative = winogradBound<T>(m);
    const auto* actual = static_cast<const T*>(written->rawHostData());
    const auto* expected = static_cast<const T*>(reference.rawHostData());
    int64_t mismatches = 0;
    size_t visited = 0;
    forEachIndex(written->dims(), [&](const std::vector<int64_t>& index) {
        const float tileScale = scale[visited++];
        const auto got = static_cast<float>(actual[offsetOf(index, written->strides())]);
        const auto want = static_cast<float>(expected[offsetOf(index, reference.strides())]);
        const float tolerance
            = relative * tileScale + 2.0f * storageEpsilon<T>() * std::fabs(want) + 1e-6f;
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

class TestGpuJitkcConvWinograd
    : public ::testing::TestWithParam<std::tuple<DeviceCase, ConvDirection>>
{
};

/// Every variant of @p name (and the llc plan, with a forced small cache) on the case.
template <typename T>
void runVariants(const ConvShape& shape, ConvDirection direction, const std::string& name)
{
    if(winogradDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    bool any = false;
    for(const std::string variant :
        {"multipass", "fused", "coop", "coop16", "sreg", "wmma", "wreg"})
    {
        any = runCase<T>(shape, direction, name, variant, false) || any;
    }
    {
        // NOLINTNEXTLINE(concurrency-mt-unsafe) -- single-threaded test
        setenv(jitkc_conv::WINOGRAD_LLC_ENV, "20000", 1);
        any = runCase<T>(shape, direction, name, "multipass", true) || any;
        // NOLINTNEXTLINE(concurrency-mt-unsafe) -- single-threaded test
        unsetenv(jitkc_conv::WINOGRAD_LLC_ENV);
    }
    EXPECT_TRUE(any) << "no catalog config of " << name << " serves the case on this device";
}

std::string engineName(ConvDirection direction, const std::string& suffix)
{
    return std::string(direction == ConvDirection::FORWARD ? "conv_winograd_fwd"
                                                           : "conv_winograd_bwd")
           + suffix;
}

TEST_P(TestGpuJitkcConvWinograd, Float)
{
    SKIP_IF_NO_DEVICES();
    runVariants<float>(std::get<0>(GetParam()).shape,
                       std::get<1>(GetParam()),
                       engineName(std::get<1>(GetParam()), ""));
}

TEST_P(TestGpuJitkcConvWinograd, Half)
{
    SKIP_IF_NO_DEVICES();
    runVariants<Half>(std::get<0>(GetParam()).shape,
                      std::get<1>(GetParam()),
                      engineName(std::get<1>(GetParam()), ""));
}

TEST_P(TestGpuJitkcConvWinograd, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runVariants<BFloat16>(std::get<0>(GetParam()).shape,
                          std::get<1>(GetParam()),
                          engineName(std::get<1>(GetParam()), "_bf16"));
}

TEST_P(TestGpuJitkcConvWinograd, FloatF43)
{
    SKIP_IF_NO_DEVICES();
    if(std::get<0>(GetParam()).shape.stride[0] != 1)
    {
        GTEST_SKIP() << "F(4,3) runs stride 1";
    }
    runVariants<float>(std::get<0>(GetParam()).shape,
                       std::get<1>(GetParam()),
                       engineName(std::get<1>(GetParam()), "_f43"));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvWinograd,
                         ::testing::Combine(::testing::ValuesIn(deviceCases()),
                                            ::testing::Values(ConvDirection::FORWARD,
                                                              ConvDirection::BACKWARD_DATA)),
                         [](const auto& info) {
                             return std::get<0>(info.param).name
                                    + (std::get<1>(info.param) == ConvDirection::FORWARD ? "_FWD"
                                                                                         : "_BWD");
                         });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
