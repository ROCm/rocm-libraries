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
#include <limits>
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
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvGroupValuWrw.cpp
 * @brief jitkc:conv_group_valu_wrw on the device, through the engine's own match, workspace query,
 *        prepare (JIT compiles of the main kernel and, with several splits, the shared reduce) and
 *        launch, against hipDNN's CPU reference wgrad in f32, f16 and bf16. Every catalog UKD of the
 *        descriptor (its hipdnn.catalog, read here) that the device's arch takes and that serves a
 *        case runs it; each is relaunched over a scrambled workspace and must reproduce its bits. The
 *        cases are the hip kernel provider's CONV_GROUP_VALU_WRW device cases (the many-rows case
 *        takes several splits on every device), the inf-at-row-end parity cases among them.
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
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

PackSymbols wrwPack()
{
    return {"jitkc:conv_group_valu_wrw",
            "jitkc.conv_group_valu_wrw.graph_match",
            "",
            "jitkc.conv_group_valu_wrw.kernel_match",
            "jitkc.conv_group_valu_wrw.score",
            "jitkc.conv_group_valu_wrw.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// The catalog UKDs of @p dtype and @p layout (the descriptor's hipdnn.catalog entries; an entry
/// fixing another dtype or layout is skipped), each with the auxiliaries field the generated KDP
/// carries; empty without the jitkc source tree beside this binary.
std::vector<KernelDefinition> catalogKernels(const std::string& dtype, const std::string& layout)
{
    std::vector<KernelDefinition> kernels;
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "group_valu" / "kernels" / "conv_group_valu_wrw";
    const auto file = directory / "conv_group_valu_wrw.jitkcd.json";
    if(!std::filesystem::is_regular_file(file))
    {
        return kernels;
    }
    std::ifstream in(file);
    const auto desc = nlohmann::json::parse(in);
    const auto& metadataKnobs = desc.at("hipdnn").at("metadata_knobs");
    for(const auto& entry : desc.at("hipdnn").at("catalog"))
    {
        if((entry.contains("dtype") && entry.at("dtype") != dtype)
           || (entry.contains("layout") && entry.at("layout") != layout))
        {
            continue;
        }
        KernelDefinition kernel;
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = "conv_group_valu_wrw.jitkcd.json";
        kernel.metadata["dtype"] = dtype;
        kernel.metadata["layout"] = layout;
        std::string name = "conv_group_valu_wrw.";
        name.append(dtype).append(".").append(layout);
        for(const auto& knob : metadataKnobs)
        {
            const std::string k = knob.get<std::string>();
            if(k == "dtype" || k == "layout" || !entry.contains(k))
            {
                continue;
            }
            const auto& v = entry.at(k);
            if(v.is_boolean())
            {
                kernel.metadata[k] = v.get<bool>();
                name += "." + k + (v.get<bool>() ? "1" : "0");
            }
            else
            {
                kernel.metadata[k] = v.get<int64_t>();
                name += "." + k + std::to_string(v.get<int64_t>());
            }
        }
        kernel.metadata["jitkc_auxiliaries"] = std::string(
            R"({"conv_split_reduce":)"
            R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json"})");
        kernel.name = name;
        kernel.originDirectory = directory;
        kernel.treeRoot = convTreeRoot(directory);
        kernels.push_back(std::move(kernel));
    }
#else
    (void)dtype;
    (void)layout;
#endif
    return kernels;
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

/// |t|, element by element, into @p out (the magnitude bound of the reference's sum).
template <typename T>
void absolute(Tensor<T>& t, Tensor<T>& out)
{
    const auto* source = static_cast<const T*>(t.rawHostData());
    auto* target = static_cast<T*>(out.rawHostData());
    forEachIndex(t.dims(), [&](const std::vector<int64_t>& index) {
        target[offsetOf(index, out.strides())]
            = static_cast<T>(std::fabs(static_cast<float>(source[offsetOf(index, t.strides())])));
    });
    out.markHostModified();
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

ConvShape conv(int64_t n,
               int64_t c,
               int64_t k,
               int64_t groups,
               std::vector<int64_t> input,
               std::vector<int64_t> filter,
               const std::vector<int64_t>& pad,
               std::vector<int64_t> stride,
               bool channelsLast)
{
    ConvShape shape;
    shape.n = n;
    shape.c = c;
    shape.k = k;
    shape.groups = groups;
    shape.input = std::move(input);
    shape.filter = std::move(filter);
    shape.prePadding = pad;
    shape.postPadding = pad;
    shape.stride = std::move(stride);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

struct DeviceCase
{
    std::string name;
    ConvShape shape;
    bool infAtRowEnd = false;
};

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"Grouped4Nchw", conv(3, 16, 16, 4, {14, 14}, {3, 3}, {1, 1}, {1, 1}, false)});
    cases.push_back({"Grouped4Nhwc", conv(3, 16, 16, 4, {14, 14}, {3, 3}, {1, 1}, {1, 1}, true)});
    cases.push_back({"DenseRaggedNchw", conv(2, 8, 8, 1, {13, 11}, {3, 3}, {1, 1}, {1, 1}, false)});
    cases.push_back({"DenseRaggedNhwc", conv(2, 8, 8, 1, {13, 11}, {3, 3}, {1, 1}, {1, 1}, true)});
    cases.push_back({"Stride2Nchw", conv(2, 8, 8, 2, {15, 17}, {3, 3}, {1, 1}, {2, 2}, false)});
    cases.push_back({"Stride2Nhwc", conv(2, 8, 8, 2, {15, 16}, {3, 3}, {1, 1}, {2, 2}, true)});
    cases.push_back({"PointwiseNchw", conv(3, 16, 16, 1, {9, 10}, {1, 1}, {0, 0}, {1, 1}, false)});
    cases.push_back({"PointwiseNhwc", conv(3, 16, 16, 1, {9, 10}, {1, 1}, {0, 0}, {1, 1}, true)});
    cases.push_back({"OneDPointwise", conv(5, 16, 16, 1, {37}, {1}, {0}, {1}, false)});
    cases.push_back({"FiveByFiveNchw", conv(2, 8, 8, 1, {12, 16}, {5, 5}, {2, 2}, {1, 1}, false)});
    auto convolution = conv(2, 16, 16, 4, {10, 12}, {3, 3}, {1, 1}, {1, 1}, false);
    convolution.mode = ConvMode::CONVOLUTION;
    cases.push_back({"ConvolutionMode", convolution});
    auto height = conv(2, 8, 8, 2, {17, 16}, {3, 3}, {2, 1}, {2, 1}, false);
    height.dilation = {2, 1};
    cases.push_back({"HeightStrideDilation", height});
    cases.push_back({"Splits", conv(33, 8, 8, 2, {20, 16}, {3, 3}, {1, 1}, {1, 1}, false)});
    cases.push_back(
        {"ThreeDNchw", conv(2, 8, 8, 2, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, false)});
    cases.push_back(
        {"ThreeDNhwc", conv(2, 8, 8, 2, {5, 6, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, true)});
    cases.push_back(
        {"ThreeDStride2", conv(3, 8, 16, 2, {7, 8, 9}, {3, 3, 3}, {1, 1, 1}, {2, 2, 2}, false)});
    auto conv3d = conv(2, 8, 8, 2, {4, 6, 8}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, false);
    conv3d.mode = ConvMode::CONVOLUTION;
    cases.push_back({"ThreeDConvolutionMode", conv3d});
    for(const bool nhwc : {false, true})
    {
        const std::string l = nhwc ? "Nhwc" : "Nchw";
        cases.push_back(
            {"Depthwise3x3" + l, conv(2, 16, 16, 16, {13, 11}, {3, 3}, {1, 1}, {1, 1}, nhwc)});
        cases.push_back(
            {"Depthwise5x5S2" + l, conv(2, 16, 16, 16, {13, 14}, {5, 5}, {2, 2}, {2, 2}, nhwc)});
        cases.push_back(
            {"Depthwise7x7" + l, conv(2, 16, 16, 16, {14, 13}, {7, 7}, {3, 3}, {1, 1}, nhwc)});
        cases.push_back({"DepthwiseThreeD" + l,
                         conv(2, 16, 16, 16, {4, 7, 9}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, nhwc)});
        cases.push_back(
            {"InfAtRowEnd" + l, conv(2, 8, 8, 2, {7, 13}, {3, 3}, {1, 1}, {1, 1}, nhwc), true});
    }
    return cases;
}

template <typename T>
void runCase(ConvShape shape, bool infAtRowEnd)
{
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, ConvDirection::BACKWARD_WEIGHTS);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = wrwPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a case it should serve";
    const auto kernels = catalogKernels(std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)),
                                        shape.channelsLast ? "nhwc" : "nchw");
    if(kernels.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }

    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4242;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    if(infAtRowEnd)
    {
        const auto& d = x.dims();
        std::vector<int64_t> at(d.size(), 0);
        at[0] = d[0] - 1;
        at[1] = d[1] - 1;
        at[d.size() - 2] = d[d.size() - 2] / 2;
        at[d.size() - 1] = d[d.size() - 1] - 1;
        static_cast<T*>(x.rawHostData())[offsetOf(at, x.strides())]
            = static_cast<T>(std::numeric_limits<float>::infinity());
        x.markHostModified();
    }
    // The reference computes the cross-correlation gradient; convolution mode reflects it.
    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> reference(w.dims(), w.strides());
    Tensor<T> magnitude(w.dims(), w.strides());
    Tensor<T> aX(x.dims(), x.strides());
    Tensor<T> aY(y.dims(), y.strides());
    absolute(x, aX);
    absolute(y, aY);
    CpuFpReferenceConvolution::wgrad<T, T, T, double>(
        x, reference, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    CpuFpReferenceConvolution::wgrad<T, T, T, double>(
        aX, magnitude, aY, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    Tensor<T> reflected(w.dims(), w.strides());
    Tensor<T> reflectedMagnitude(w.dims(), w.strides());
    if(reflect)
    {
        reflectFilter(reference, reflected);
        reflectFilter(magnitude, reflectedMagnitude);
    }
    const auto* expected = static_cast<const T*>((reflect ? reflected : reference).rawHostData());
    const auto* bounds
        = static_cast<const T*>((reflect ? reflectedMagnitude : magnitude).rawHostData());

    const auto& handler = dispatchHandler(pack);
    int ran = 0;
    for(const auto& kernel : kernels)
    {
        if(!matchesKernel(pack, fixture.context(), kernel, *bound))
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
            FAIL() << "prepare: " << e.what();
        }
        ASSERT_NE(prepared, nullptr);
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
        void* workspace = nullptr;
        if(workspaceBytes > 0)
        {
            ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
        }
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
                           workspace);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), w, workspace, workspaceBytes));
        if(workspace != nullptr)
        {
            ASSERT_EQ(hipFree(workspace), hipSuccess);
        }
        w.markDeviceModified();
        const auto* actual = static_cast<const T*>(w.rawHostData());
        int64_t mismatches = 0;
        int64_t nonFinite = 0;
        forEachIndex(w.dims(), [&](const std::vector<int64_t>& index) {
            const auto got = static_cast<float>(actual[offsetOf(index, w.strides())]);
            const auto want = static_cast<float>(expected[offsetOf(index, w.strides())]);
            const auto mag = static_cast<float>(bounds[offsetOf(index, w.strides())]);
            if(!std::isfinite(want))
            {
                ++nonFinite;
                if(std::isfinite(got) && ++mismatches <= 5)
                {
                    ADD_FAILURE() << "at linear index " << offsetOf(index, w.strides()) << ": got "
                                  << got << ", want " << want;
                }
                return;
            }
            const float tolerance
                = 8.0f * 1.2e-7f * mag + 2.0f * storageEpsilon<T>() * std::fabs(want) + 1e-6f;
            if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at linear index " << offsetOf(index, w.strides()) << ": got "
                              << got << ", want " << want << ", tolerance " << tolerance;
            }
        });
        EXPECT_EQ(mismatches, 0);
        if(infAtRowEnd)
        {
            EXPECT_GT(nonFinite, 0) << "the inf reached no tap: the case does not test it";
        }
    }
    EXPECT_GE(ran, 1) << "no catalog config serves this case on "
                      << fixture.deviceProperties().gcnArchName;
}

class TestGpuJitkcConvGroupValuWrw : public ::testing::TestWithParam<DeviceCase>
{
};

TEST_P(TestGpuJitkcConvGroupValuWrw, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam().shape, GetParam().infAtRowEnd);
}

TEST_P(TestGpuJitkcConvGroupValuWrw, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam().shape, GetParam().infAtRowEnd);
}

TEST_P(TestGpuJitkcConvGroupValuWrw, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam().shape, GetParam().infAtRowEnd);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvGroupValuWrw,
                         ::testing::ValuesIn(deviceCases()),
                         [](const auto& info) { return info.param.name; });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
