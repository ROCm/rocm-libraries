// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cmath>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/stem_bwd/JitkcConvStemGpuSupport.hpp"

/**
 * @file TestGpuJitkcConvSmallcFused.cpp
 * @brief jitkc:conv_smallc_fwd with a fused pointwise epilogue on the device, through the engine's
 *        own match, prepare (the format pre-pass unfused, the main kernel with the fusion request)
 *        and launch: bias, scale, a residual in the other layout, device and constant scalars,
 *        clipped relu and smooth activations, in every element type and both layouts, with one
 *        config of every atom and epilogue form the device admits (the register epilogue's vector
 *        and scalar stores, the LDS-slot epilogue, the FMA kernel's stores), against the CPU
 *        convolution and an f64 chain. A relaunch over a scrambled workspace is bit-identical.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv_test::W_UID;
using jitkc_conv_test::X_UID;

template <typename T>
double tolerance()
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

struct FusedCase
{
    std::string name;
    jitkc_conv_test::ConvShape shape;
    std::vector<Step> steps;
};

/// A 3x3 stride-2 stem (C = 3, K = 32), in the given layout.
jitkc_conv_test::ConvShape stem(bool channelsLast)
{
    jitkc_conv_test::ConvShape shape;
    shape.n = 2;
    shape.c = 3;
    shape.k = 32;
    shape.input = {17, 21};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.stride = {2, 2};
    shape.dilation = {1, 1};
    shape.channelsLast = channelsLast;
    return shape;
}

std::vector<FusedCase> fusedCases(bool channelsLast)
{
    std::vector<FusedCase> cases;
    cases.push_back({"BiasRelu", stem(channelsLast), {bias(), relu()}});
    auto zOther = residual();
    zOther.otherLayout = true;
    cases.push_back({"ScaleResidualClippedRelu",
                     stem(channelsLast),
                     {scale(), zOther, relu(-1.0F, 6.0F, 0.1F)}});
    auto sub = binary(PointwiseMode::SUB, OperandKind::CONSTANT);
    sub.value = 0.25F;
    sub.operandFirst = true;
    cases.push_back({"ScalarsAndActivations",
                     stem(channelsLast),
                     {binary(PointwiseMode::ADD, OperandKind::DEVICE_SCALAR),
                      sub,
                      unary(PointwiseMode::GELU_APPROX_TANH_FWD),
                      unary(PointwiseMode::SIGMOID_FWD)}});
    return cases;
}

/// One config per atom and epilogue form the device admits for @p dtype (3x3 stride 2, cmax 3).
std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> candidates(const std::string& dtype)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> out;
    for(const std::string atom : {"mfma", "mfma_x32", "wmma", "wmma125", "fma"})
    {
        for(const int64_t ep : {int64_t{0}, int64_t{1}})
        {
            const bool fma = atom == "fma";
            out.push_back(stemKernel("conv_smallc_fwd",
                                     {{"dtype", dtype},
                                      {"atom", atom},
                                      {"kd", int64_t{1}},
                                      {"r", int64_t{3}},
                                      {"sd", int64_t{1}},
                                      {"sh", int64_t{2}},
                                      {"cmax", int64_t{3}},
                                      {"fm", int64_t{fma ? 4 : 2}},
                                      {"fn", int64_t{4}},
                                      {"wm", int64_t{4}},
                                      {"wq", int64_t{fma ? 2 : 1}},
                                      {"wn", int64_t{fma ? 2 : 1}},
                                      {"ep", ep}},
                                     "conv_smallc_format"));
        }
    }
    return out;
}

template <typename T>
void runFused(const FusedCase& fused, const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    auto shape = fused.shape;
    shape.dataType = dataTypeOf<T>();
    auto steps = fused.steps;
    for(auto& step : steps)
    {
        step.operandType = shape.dataType;
    }
    auto spec = fusedSpecFor(shape, steps);
    const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
    const auto pack = packOf("conv_smallc_fwd");
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    if(!matchesKernel(pack, fixture.context(), kernel, *bound))
    {
        return; // not this device's atom, or the epilogue form does not fit the layout
    }
    const auto& handler = dispatchHandler(pack);
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), *bound, kernel);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        FAIL() << kernel.name << " prepare: " << e.what();
    }
    const TensorSpec& outSpec = spec.tensors.back().tensor;
    Tensor<T> x(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<T> w(spec.conv.w.dims, spec.conv.w.strides);
    Tensor<T> y(outSpec.dims, outSpec.strides);
    constexpr unsigned int SEED = 2468;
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
        if(kind == OperandKind::PER_CHANNEL || kind == OperandKind::PER_ELEMENT
           || kind == OperandKind::DEVICE_SCALAR)
        {
            const auto& entry = entryOf(spec, operandUid(i));
            operands[i] = std::make_unique<Tensor<T>>(entry.tensor.dims, entry.tensor.strides);
            operands[i]->fillTensorWithRandomValues(
                -1.0f, 1.0f, SEED + 10 + static_cast<unsigned>(i));
            buffers.push_back({operandUid(i), operands[i]->rawDeviceData()});
        }
    }
    DeviceWorkspace workspace(workspaceBytes);
    ASSERT_NE(workspace.pointer, nullptr);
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
        launch, handle.getStream(), y, workspace.pointer, workspaceBytes))
        << kernel.name;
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
                const auto& entry = entryOf(spec, operandUid(i));
                std::vector<int64_t> at(index.size(), 0);
                for(size_t a = 0; a < index.size(); ++a)
                {
                    at[a] = entry.tensor.dims[a] == 1 ? 0 : index[a];
                }
                const auto* data = static_cast<const T*>(operands[i]->rawHostData());
                input = static_cast<double>(
                    static_cast<float>(data[offsetOf(at, entry.tensor.strides)]));
            }
            v = applyStep(steps[i], v, input);
        }
        const auto got
            = static_cast<double>(static_cast<float>(actual[offsetOf(index, outSpec.strides)]));
        if(!(std::fabs(got - v) <= tolerance<T>() * (1.0 + std::fabs(v))) && ++mismatches <= 5)
        {
            ADD_FAILURE() << kernel.name << " at offset " << offsetOf(index, outSpec.strides)
                          << ": " << got << " vs " << v;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel.name;
}

template <typename T>
void runAll()
{
    if(descriptorDirectory("conv_smallc_fwd").empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(dataTypeOf<T>()));
    for(const bool channelsLast : {false, true})
    {
        for(const auto& fused : fusedCases(channelsLast))
        {
            for(const auto& kernel : candidates(dtype))
            {
                SCOPED_TRACE(fused.name + (channelsLast ? " NHWC " : " NCHW ") + kernel.name);
                runFused<T>(fused, kernel);
            }
        }
    }
}

TEST(TestGpuJitkcConvSmallcFused, Float)
{
    SKIP_IF_NO_DEVICES();
    runAll<float>();
}

TEST(TestGpuJitkcConvSmallcFused, Half)
{
    SKIP_IF_NO_DEVICES();
    runAll<Half>();
}

TEST(TestGpuJitkcConvSmallcFused, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runAll<BFloat16>();
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
