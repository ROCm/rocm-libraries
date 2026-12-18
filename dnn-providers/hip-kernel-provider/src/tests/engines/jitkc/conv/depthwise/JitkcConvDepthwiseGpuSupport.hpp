// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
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
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseTestSupport.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file JitkcConvDepthwiseGpuSupport.hpp
 * @brief The device half of the jitkc depthwise engine tests: every UKD of an engine's shipped
 *        catalog, through the engine's own graph match, kernel match, prepare (a JIT compile of the
 *        descriptor in the jitkc source tree) and launch, on every case it admits, against hipDNN's
 *        CPU reference (fprop, dgrad), relaunched bit-identical.
 *
 * The CPU reference computes cross-correlation only, so convolution-mode cases are checked with
 * the filter reflected on the host. Without JITKC_WORKER_PATH the cases skip when the worker
 * cannot be found; with it, a failed compile fails the case.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test
{

using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv_test::buildGraph;
using jitkc_conv_test::specFor;
using jitkc_conv_test::W_UID;
using jitkc_conv_test::X_UID;
using jitkc_conv_test::Y_UID;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

inline void forEachIndex(const std::vector<int64_t>& dims,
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

inline int64_t offsetOf(const std::vector<int64_t>& index, const std::vector<int64_t>& strides)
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

template <typename T>
std::string dtypeName()
{
    return std::string(jitkc_conv::jitkcDataTypeName(dataTypeOf<T>()));
}

inline void freeDevice(void* pointer)
{
    if(pointer != nullptr)
    {
        (void)hipFree(pointer);
    }
}

/// Runs one admitted UKD on @p shape; false when the compile is unavailable here (skip).
/// @p perTapFlush: an absolute error a tap may add on top of the accumulation bound, for engines on
/// hardware that flushes denormal inputs to zero (the integration tolerances' minNormal term, once
/// per product); 0 for the VALU engines.
template <typename T>
bool runOne(const std::string& name,
            ConvDirection direction,
            ConvShape shape,
            const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
            float perTapFlush = 0.0f)
{
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = packOf(name);
    const auto bound = matchesGraph(pack, fixture.context());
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

    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4321;
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    Tensor<T>* written = &y;
    if(direction == ConvDirection::FORWARD)
    {
        x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        y.fillWithSentinelValue();
    }
    else if(direction == ConvDirection::BACKWARD_DATA)
    {
        y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        x.fillWithSentinelValue();
        written = &x;
    }
    else
    {
        x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 2);
        w.fillWithSentinelValue();
        written = &w;
    }
    // The plan's workspace (backward weights: the partition sums), poisoned before the first run.
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    void* workspace = nullptr;
    if(workspaceBytes > 0)
    {
        EXPECT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
        EXPECT_EQ(hipMemset(workspace, 0x7f, workspaceBytes), hipSuccess);
    }
    const std::unique_ptr<void, decltype(&freeDevice)> workspaceOwner(workspace, &freeDevice);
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
        << kernel.name;
    written->markDeviceModified();

    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> reflectedW(spec.w.dims, spec.w.strides);
    if(reflect)
    {
        reflectFilter(w, reflectedW);
    }
    const Tensor<T>& filter = reflect ? reflectedW : w;
    Tensor<T> reference(written->dims(), written->strides());
    if(direction == ConvDirection::BACKWARD_WEIGHTS)
    {
        // The cross-correlation's dw; convolution mode writes it reflected.
        Tensor<T> gradW(written->dims(), written->strides());
        CpuFpReferenceConvolution::wgrad(x,
                                         reflect ? gradW : reference,
                                         y,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
        if(reflect)
        {
            reflectFilter(gradW, reference);
        }
    }
    else if(direction == ConvDirection::FORWARD)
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
    for(const auto f : shape.filter)
    {
        taps *= f;
    }
    int64_t reduction = taps;
    if(direction == ConvDirection::BACKWARD_WEIGHTS)
    {
        reduction = shape.n;
        for(const auto extent : shape.output())
        {
            reduction *= extent;
        }
    }
    const float bound1 = (1e-6f + perTapFlush) * static_cast<float>(reduction);
    const auto* actual = static_cast<const T*>(written->rawHostData());
    const auto* expected = static_cast<const T*>(reference.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(written->dims(), [&](const std::vector<int64_t>& index) {
        const auto got = static_cast<float>(actual[offsetOf(index, written->strides())]);
        const auto want = static_cast<float>(expected[offsetOf(index, reference.strides())]);
        const float tolerance = bound1 + 2.0f * storageEpsilon<T>() * (std::fabs(want) + 1e-3f);
        if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 3)
        {
            ADD_FAILURE() << kernel.name << " at " << offsetOf(index, written->strides())
                          << ": got " << got << ", want " << want;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel.name;
    return true;
}

/// Every UKD of descriptor @p name's catalog in T's dtype on every case of @p cases it admits;
/// every UKD the device keeps must serve one.
template <typename T>
void runCatalog(const std::string& name,
                ConvDirection direction,
                const std::vector<ConvShape>& cases,
                float perTapFlush = 0.0f)
{
    const auto vectors = catalogVectors(name);
    if(vectors.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto pack = packOf(name);
    std::map<std::string, int> runs;
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> kernels;
    for(const auto& knobs : vectors)
    {
        if(knobs.at("dtype") == dtypeName<T>())
        {
            kernels.push_back(kernelOf(name, knobs));
        }
    }
    for(auto shape : cases)
    {
        shape.dataType = dataTypeOf<T>();
        const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                   currentDeviceProperties());
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value()) << "a depthwise case the engine refused";
        for(const auto& kernel : kernels)
        {
            if(!matchesKernel(pack, fixture.context(), kernel, *bound))
            {
                continue;
            }
            if(!runOne<T>(name, direction, shape, kernel, perTapFlush))
            {
                GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
            }
            ++runs[kernel.name];
        }
    }
    // Every UKD the device keeps (its constraints) serves at least one case.
    for(const auto& kernel : kernels)
    {
        auto shape = cases.front();
        shape.dataType = dataTypeOf<T>();
        const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                   currentDeviceProperties());
        // No params: only the constraints (and facts) for the device's target are evaluated.
        if(!checkJitkcMatch(fixture.context(), kernel, *makeJitkcArgs()).empty())
        {
            continue;
        }
        EXPECT_GT(runs[kernel.name], 0) << kernel.name << " served no case";
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
