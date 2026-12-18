// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <set>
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
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvDepthwiseMfmaFused.cpp
 * @brief jitkc:conv_depthwise_mfma_fwd with a fused pointwise epilogue on the device, through the
 *        engine's own match, prepare (JIT with the fusion request) and launch: bias, scale,
 *        residual (per-element, either layout), device and constant scalars, clipped relu and
 *        smooth activations, in f16 and bf16 and both layouts, on one UKD of every (layout, atom,
 *        fold) the device keeps and a case admits, against the CPU convolution and an f64 chain.
 *        A relaunch is bit-identical; both layouts run at least once on an MFMA device.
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

const char* const NAME = "conv_depthwise_mfma_fwd";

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
    std::vector<Step> steps;
};

std::vector<FusedCase> chains()
{
    std::vector<FusedCase> cases;
    cases.push_back({"BiasRelu", {bias(), relu()}});
    auto zOther = residual();
    zOther.otherLayout = true;
    cases.push_back({"ScaleResidualClippedRelu", {scale(), zOther, relu(-1.0F, 6.0F, 0.1F)}});
    auto sub = binary(PointwiseMode::SUB, OperandKind::CONSTANT);
    sub.value = 0.25F;
    sub.operandFirst = true;
    Step swish = unary(PointwiseMode::SWISH_FWD);
    swish.swishBeta = 1.5F;
    cases.push_back({"ScalarsAndActivations",
                     {binary(PointwiseMode::ADD, OperandKind::DEVICE_SCALAR),
                      sub,
                      swish,
                      unary(PointwiseMode::GELU_APPROX_TANH_FWD),
                      unary(PointwiseMode::SIGMOID_FWD)}});
    return cases;
}

/// Depthwise shapes the cores serve: 3x3 over a narrow image (fold), 5x5 at stride 2, 7x7 over
/// an image wider than a column tile.
std::vector<ConvShape> shapes(bool channelsLast)
{
    using jitkc_dw_test::depthwiseShape;
    return {
        depthwiseShape(3,
                       channelsLast ? 64 : 5,
                       {13, 9},
                       {3, 3},
                       {1, 1},
                       {1, 1},
                       {1, 1},
                       {1, 1},
                       channelsLast),
        depthwiseShape(2,
                       channelsLast ? 128 : 3,
                       {19, 21},
                       {5, 5},
                       {2, 2},
                       {2, 2},
                       {2, 2},
                       {1, 1},
                       channelsLast),
        depthwiseShape(1,
                       channelsLast ? 128 : 6,
                       {12, 150},
                       {7, 7},
                       {3, 3},
                       {3, 3},
                       {1, 1},
                       {1, 1},
                       channelsLast),
    };
}

/// Runs one fused graph with @p kernel. False when the compile is unavailable here (skip).
template <typename T>
bool runFused(const ConvShape& shapeIn,
              const FusedCase& fused,
              const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    auto shape = shapeIn;
    shape.dataType = dataTypeOf<T>();
    auto steps = fused.steps;
    for(auto& step : steps)
    {
        step.operandType = shape.dataType;
    }
    auto spec = fusedSpecFor(shape, steps);
    const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
    const auto pack = jitkc_dw_test::packOf(NAME);
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    if(!bound.has_value() || !matchesKernel(pack, fixture.context(), kernel, *bound))
    {
        return true;
    }
    const auto& handler = dispatchHandler(pack);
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
            return false;
        }
        ADD_FAILURE() << kernel.name << ": prepare: " << e.what();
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
        conv_determinism_test::relaunchReproducesOutput(launch, handle.getStream(), y, nullptr, 0))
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
        if(!(std::fabs(got - v) <= tolerance<T>() * (1.0 + std::fabs(v))) && ++mismatches <= 3)
        {
            ADD_FAILURE() << kernel.name << " at offset " << offsetOf(index, outSpec.strides)
                          << ": " << got << " vs " << v;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel.name;
    return true;
}

template <typename T>
void runAll()
{
    SKIP_IF_NO_DEVICES();
    const auto vectors = jitkc_dw_test::catalogVectors(NAME);
    if(vectors.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(dataTypeOf<T>()));
    std::set<std::string> ranVariants;
    for(const bool channelsLast : {false, true})
    {
        for(const auto& shape : shapes(channelsLast))
        {
            for(const auto& fused : chains())
            {
                SCOPED_TRACE(fused.name + (channelsLast ? " NHWC" : " NCHW"));
                auto typed = shape;
                typed.dataType = dataTypeOf<T>();
                auto steps = fused.steps;
                for(auto& step : steps)
                {
                    step.operandType = typed.dataType;
                }
                const auto spec = fusedSpecFor(typed, steps);
                const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
                const auto pack = jitkc_dw_test::packOf(NAME);
                const auto bound = matchesGraph(pack, fixture.context());
                ASSERT_TRUE(bound.has_value()) << "the engine refused a fused depthwise graph";
                // One UKD of each (layout, atom, fold) the case admits.
                std::set<std::string> variants;
                for(const auto& knobs : vectors)
                {
                    const std::string variant = knobs.at("layout").get<std::string>() + " x"
                                                + knobs.at("atom").dump() + " f"
                                                + knobs.at("fold").dump();
                    if(knobs.at("dtype") != dtype || variants.count(variant) != 0)
                    {
                        continue;
                    }
                    const auto kernel = jitkc_dw_test::kernelOf(NAME, knobs);
                    if(!matchesKernel(pack, fixture.context(), kernel, *bound))
                    {
                        continue;
                    }
                    variants.insert(variant);
                    if(!runFused<T>(shape, fused, kernel))
                    {
                        GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
                    }
                    ranVariants.insert(knobs.at("layout").get<std::string>());
                }
            }
        }
    }
    // A device without the matrix cores keeps no UKD.
    if(!ranVariants.empty())
    {
        for(const char* layout : {"NHWC", "NCHW"})
        {
            EXPECT_EQ(ranVariants.count(layout), 1u) << layout << " ran no fused case";
        }
    }
}

TEST(TestGpuJitkcConvDepthwiseMfmaFused, Half)
{
    runAll<Half>();
}

TEST(TestGpuJitkcConvDepthwiseMfmaFused, BFloat16)
{
    runAll<BFloat16>();
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
