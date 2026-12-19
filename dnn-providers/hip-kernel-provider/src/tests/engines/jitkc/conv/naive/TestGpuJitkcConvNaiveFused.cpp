// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvNaiveFused.cpp
 * @brief jitkc:conv_naive_fwd with a fused pointwise epilogue on the device, through the
 *        engine's own match, prepare (JIT with the fusion request) and launch: bias, scale,
 *        residual (per-element, either layout), device and constant scalars, clipped relu and
 *        smooth activations, in every element type and layout, against the CPU convolution and
 *        an f64 chain. A relaunch is bit-identical; with runtime scalars, a relaunch with new
 *        values into a different y gives the new chain (the launch writes them each time).
 *
 * Without JITKC_WORKER_PATH the cases skip when the compile is unavailable; with it set, a failed
 * compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv_test::W_UID;
using jitkc_conv_test::X_UID;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

PackSymbols naiveForwardPack()
{
    return {"jitkc:conv_naive_fwd",
            "jitkc.conv_naive_fwd.graph_match",
            "",
            "jitkc.conv_naive_fwd.kernel_match",
            "jitkc.conv_naive_fwd.score",
            "jitkc.conv_naive_fwd.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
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

/// The relative tolerance of one element: the conv's and the output's rounding, scaled.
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

std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> naiveForwardKernel(DataType type)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "naive" / "kernels" / "conv_naive_fwd";
    if(std::filesystem::is_regular_file(directory / "conv_naive_fwd.jitkcd.json"))
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        const std::string dtype(jitkc_conv::jitkcDataTypeName(type));
        kernel.name = "conv_naive_fwd.dtype=" + dtype;
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = "conv_naive_fwd.jitkcd.json";
        kernel.metadata = {{"dtype", dtype}};
        kernel.originDirectory = directory;
        kernel.treeRoot = directory.parent_path();
        return kernel;
    }
#endif
    (void)type;
    return std::nullopt;
}

/// Calls @p visit with every multi-index of @p dims, last axis fastest.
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
    std::vector<Step> steps;
};

std::vector<FusedCase> fusedCases(bool channelsLast)
{
    ConvShape shape;
    shape.channelsLast = channelsLast;
    shape.prePadding = {1, 0};
    shape.postPadding = {1, 1};

    std::vector<FusedCase> cases;
    cases.push_back({"BiasRelu", shape, {bias(), relu()}});

    auto zOther = residual();
    zOther.otherLayout = true;
    cases.push_back(
        {"ScaleResidualClippedRelu", shape, {scale(), zOther, relu(-1.0F, 6.0F, 0.1F)}});

    auto sub = binary(PointwiseMode::SUB, OperandKind::CONSTANT);
    sub.value = 0.25F;
    sub.operandFirst = true;
    Step swish = unary(PointwiseMode::SWISH_FWD);
    swish.swishBeta = 1.5F;
    cases.push_back({"ScalarsAndActivations",
                     shape,
                     {binary(PointwiseMode::ADD, OperandKind::DEVICE_SCALAR),
                      sub,
                      swish,
                      unary(PointwiseMode::GELU_APPROX_TANH_FWD),
                      unary(PointwiseMode::SIGMOID_FWD)}});

    ConvShape threeD;
    threeD.channelsLast = channelsLast;
    threeD.input = {4, 5, 6};
    threeD.filter = {2, 3, 2};
    threeD.prePadding = {0, 1, 1};
    threeD.postPadding = {1, 1, 0};
    threeD.stride = {1, 1, 1};
    threeD.dilation = {1, 1, 1};
    threeD.groups = 2;
    cases.push_back(
        {"ThreeDGroupedResidual", threeD, {residual(), unary(PointwiseMode::TANH_FWD)}});

    // Values the caller passes at execute, between a per-channel and a per-element operand:
    // the relaunch changes them and moves y (runFused).
    auto runtimeScale = binary(PointwiseMode::MUL, OperandKind::RUNTIME);
    runtimeScale.value = 1.5F;
    auto runtimeShift = binary(PointwiseMode::ADD, OperandKind::RUNTIME);
    runtimeShift.value = -0.25F;
    cases.push_back(
        {"RuntimeScalars", shape, {bias(), runtimeScale, residual(), runtimeShift, relu()}});
    return cases;
}

template <typename T>
void runFused(const FusedCase& fused)
{
    auto shape = fused.shape;
    shape.dataType = dataTypeOf<T>();
    auto steps = fused.steps;
    for(auto& step : steps)
    {
        step.operandType = shape.dataType;
    }
    const auto kernel = naiveForwardKernel(shape.dataType);
    if(!kernel.has_value())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    auto spec = fusedSpecFor(shape, steps);
    const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
    const auto pack = naiveForwardPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    ASSERT_TRUE(matchesKernel(pack, fixture.context(), *kernel, *bound));
    const auto& handler = dispatchHandler(pack);
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, *kernel), 0u);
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
    ASSERT_NE(prepared, nullptr);

    const TensorSpec& outSpec = spec.tensors.back().tensor;
    Tensor<T> x(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<T> w(spec.conv.w.dims, spec.conv.w.strides);
    Tensor<T> y(outSpec.dims, outSpec.strides);
    constexpr unsigned int SEED = 4321;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    y.fillWithSentinelValue();

    // The device operands, one per step that reads one (in the spec's order), and the host
    // values of the runtime scalars (in T, as the caller passes them).
    std::vector<std::unique_ptr<Tensor<T>>> operands(steps.size());
    std::vector<T> runtimeValues(steps.size(), T(0.0F));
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
        if(kind == OperandKind::RUNTIME)
        {
            runtimeValues[i] = T(steps[i].value);
            steps[i].value = static_cast<float>(runtimeValues[i]);
            buffers.push_back({operandUid(i), &runtimeValues[i]});
        }
    }

    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
    };
    launch();
    ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(
        conv_determinism_test::relaunchReproducesOutput(launch, handle.getStream(), y, nullptr, 0));
    y.markDeviceModified();

    Tensor<float> conv(outSpec.dims, outSpec.strides);
    CpuFpReferenceConvolution::fprop(
        x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto* convHost = static_cast<const float*>(conv.rawHostData());
    const auto check = [&](Tensor<T>& out) {
        const auto* actual = static_cast<const T*>(out.rawHostData());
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
            if(!(std::fabs(got - v) <= tolerance<T>() * (1.0 + std::fabs(v))))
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
    };
    check(y);

    // A relaunch of the same prepared plan with new runtime values into a different y: the
    // launch writes its pointers and values each time, nothing of the first launch's stays.
    bool anyRuntime = false;
    for(size_t i = 0; i < steps.size(); ++i)
    {
        if(steps[i].operand == OperandKind::RUNTIME)
        {
            anyRuntime = true;
            runtimeValues[i] = T(-2.0F * steps[i].value + 0.5F);
            steps[i].value = static_cast<float>(runtimeValues[i]);
        }
    }
    if(anyRuntime)
    {
        SCOPED_TRACE("relaunch with new runtime values into another y");
        Tensor<T> moved(outSpec.dims, outSpec.strides);
        moved.fillWithSentinelValue();
        for(auto& buffer : buffers)
        {
            if(buffer.uid == spec.tensors.back().uid)
            {
                buffer.ptr = moved.rawDeviceData();
            }
        }
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        moved.markDeviceModified();
        check(moved);
    }
}

template <typename T>
void runAll()
{
    for(const bool channelsLast : {false, true})
    {
        for(const auto& fused : fusedCases(channelsLast))
        {
            SCOPED_TRACE(fused.name + (channelsLast ? " NHWC" : " NCHW"));
            runFused<T>(fused);
        }
    }
}

TEST(TestGpuJitkcConvNaiveFused, Float)
{
    runAll<float>();
}

TEST(TestGpuJitkcConvNaiveFused, Half)
{
    runAll<Half>();
}

TEST(TestGpuJitkcConvNaiveFused, BFloat16)
{
    runAll<BFloat16>();
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
