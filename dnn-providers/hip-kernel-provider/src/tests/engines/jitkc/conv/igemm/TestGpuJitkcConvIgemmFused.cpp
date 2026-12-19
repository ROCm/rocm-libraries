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
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvIgemmFused.cpp
 * @brief jitkc:conv_igemm_fwd with a fused pointwise epilogue on the device, through the
 *        engine's own match, prepare (JIT with the fusion request) and launch: bias, scale,
 *        residual (per-element, either layout), device and constant scalars, clipped relu and
 *        smooth activations, in every element type, against the CPU convolution and an f64
 *        chain, on every config of a set (one or more per atom family: the matrix-core strip
 *        epilogue and the FMA direct store) the engine admits on the device; at least one runs.
 *        A relaunch is bit-identical.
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

PackSymbols igemmForwardPack()
{
    return {"jitkc:conv_igemm_fwd",
            "jitkc.conv_igemm_fwd.graph_match",
            "",
            "jitkc.conv_igemm_fwd.kernel_match",
            "jitkc.conv_igemm_fwd.score",
            "jitkc.conv_igemm_fwd.dispatch",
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

/// The configs a fused case runs: knob vectors without dtype (atom bm bn bk wm wn vec).
struct Config
{
    std::string atom;
    int64_t bm, bn, bk, wm, wn, vec;
};

std::vector<Config> configsFor(DataType type)
{
    if(type == DataType::FLOAT)
    {
        return {{"mfma32", 128, 128, 16, 2, 2, 4},
                {"mfma16", 64, 64, 16, 2, 2, 1},
                {"fma", 64, 64, 16, 0, 0, 1}};
    }
    return {{"mfma32", 128, 128, 32, 2, 2, 8},
            {"mfma16", 64, 64, 16, 2, 2, 1},
            {"wmma", 128, 64, 32, 2, 4, 8},
            {"wmma", 64, 64, 16, 2, 2, 1},
            {"fma", 64, 64, 16, 0, 0, 1}};
}

std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> igemmForwardKernel(DataType type,
                                                                                const Config& c)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "igemm" / "kernels" / "conv_igemm";
    if(std::filesystem::is_regular_file(directory / "conv_igemm_fwd.jitkcd.json"))
    {
        hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
        const std::string dtype(jitkc_conv::jitkcDataTypeName(type));
        kernel.name = "conv_igemm_fwd." + dtype + "." + c.atom + "." + std::to_string(c.bm) + "x"
                      + std::to_string(c.bn) + "x" + std::to_string(c.bk);
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = "conv_igemm_fwd.jitkcd.json";
        kernel.metadata = {{"dir", std::string("fwd")},
                           {"dtype", dtype},
                           {"atom", c.atom},
                           {"bm", c.bm},
                           {"bn", c.bn},
                           {"bk", c.bk},
                           {"wm", c.wm},
                           {"wn", c.wn},
                           {"vec", c.vec},
                           {"xcd", int64_t{0}},
                           {"halo", int64_t{0}},
                           {"swz", int64_t{0}},
                           {"dma", int64_t{0}},
                           {"pack", int64_t{0}}};
        kernel.originDirectory = directory;
        kernel.treeRoot = directory.parent_path();
        return kernel;
    }
#endif
    (void)type;
    (void)c;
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

std::vector<FusedCase> fusedCases()
{
    ConvShape shape;
    shape.channelsLast = true;
    shape.c = 16;
    shape.k = 24;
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
    threeD.channelsLast = true;
    threeD.c = 16;
    threeD.k = 24;
    threeD.input = {4, 5, 6};
    threeD.filter = {2, 3, 2};
    threeD.prePadding = {0, 1, 1};
    threeD.postPadding = {1, 1, 0};
    threeD.stride = {1, 1, 1};
    threeD.dilation = {1, 1, 1};
    threeD.groups = 2;
    cases.push_back(
        {"ThreeDGroupedResidual", threeD, {residual(), unary(PointwiseMode::TANH_FWD)}});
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
    const auto kernel = igemmForwardKernel(shape.dataType, config);
    if(!kernel.has_value())
    {
        return false;
    }
    auto spec = fusedSpecFor(shape, steps);
    const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
    const auto pack = igemmForwardPack();
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    if(!bound.has_value() || !matchesKernel(pack, fixture.context(), *kernel, *bound))
    {
        return false;
    }
    SCOPED_TRACE(kernel->name);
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

    const TensorSpec& outSpec = spec.tensors.back().tensor;
    Tensor<T> x(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<T> w(spec.conv.w.dims, spec.conv.w.strides);
    Tensor<T> y(outSpec.dims, outSpec.strides);
    constexpr unsigned int SEED = 4321;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    y.fillWithSentinelValue();

    // The device operands, one per step that reads one (in the spec's order).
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

    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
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
    return true;
}

template <typename T>
void runAll()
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

TEST(TestGpuJitkcConvIgemmFused, Float)
{
    runAll<float>();
}

TEST(TestGpuJitkcConvIgemmFused, Half)
{
    runAll<Half>();
}

TEST(TestGpuJitkcConvIgemmFused, BFloat16)
{
    runAll<BFloat16>();
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
