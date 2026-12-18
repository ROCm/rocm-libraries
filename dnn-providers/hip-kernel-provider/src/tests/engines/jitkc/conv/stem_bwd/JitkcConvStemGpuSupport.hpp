// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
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
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/stem_bwd/JitkcConvStemTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file JitkcConvStemGpuSupport.hpp
 * @brief The device-test runner of the STEM lane's engines: a graph through the engine's own match,
 *        prepare (JIT compiles of the auxiliary pre-pass and the main kernel) and launch (two launches
 *        over a workspace hipDNN would carve), against hipDNN's CPU reference, relaunched over a
 *        scrambled workspace and bit-identical.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test
{

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

template <typename T>
hipdnn_flatbuffers_sdk::data_objects::DataType dataTypeOf()
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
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
void reflectFilter(hipdnn_data_sdk::utilities::Tensor<T>& filter,
                   hipdnn_data_sdk::utilities::Tensor<T>& reflected)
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

/// Runs @p kernel (a UKD of @p pack's engine) on @p shape in @p direction (forward or backward
/// data) and compares the written tensor with the CPU reference. Returns false when the engine's
/// kernel match declines the UKD (the caller picks another).
template <typename T>
bool runConfig(const jitkc_conv_test::ConvShape& givenShape,
               jitkc_conv::ConvDirection direction,
               const PackSymbols& pack,
               const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    using hipdnn_data_sdk::utilities::Tensor;
    using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
    using jitkc_conv::ConvDirection;
    using jitkc_conv_test::buildGraph;
    using jitkc_conv_test::specFor;
    auto shape = givenShape;
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value()) << "the engine refused a graph it should serve";
    if(!bound.has_value() || !matchesKernel(pack, fixture.context(), kernel, *bound))
    {
        return false;
    }
    const auto& handler = dispatchHandler(pack);
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    EXPECT_GT(workspaceBytes, 0U) << kernel.name;
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), *bound, kernel);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        ADD_FAILURE() << kernel.name << " prepare: " << e.what()
                      << (std::getenv("JITKC_WORKER_PATH") == nullptr ? " (JITKC_WORKER_PATH unset)"
                                                                      : "");
        return true;
    }
    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4321;
    const bool forward = direction == ConvDirection::FORWARD;
    (forward ? x : y).fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    Tensor<T>& written = forward ? y : x;
    written.fillWithSentinelValue();
    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{jitkc_conv_test::X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{jitkc_conv_test::W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{jitkc_conv_test::Y_UID, y.rawDeviceData()}};
    DeviceWorkspace workspace(workspaceBytes);
    EXPECT_NE(workspace.pointer, nullptr);
    EXPECT_EQ(hipMemset(workspace.pointer, 0x5a, workspaceBytes), hipSuccess);
    const Handle handle;
    const auto launch = [&] {
        handler.launch(handle,
                       *prepared,
                       buffers.data(),
                       static_cast<uint32_t>(buffers.size()),
                       workspace.pointer);
    };
    launch();
    EXPECT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), written, workspace.pointer, workspaceBytes))
        << kernel.name;
    written.markDeviceModified();

    const bool reflect = shape.mode == hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION;
    Tensor<T> reflectedW(spec.w.dims, spec.w.strides);
    if(reflect)
    {
        reflectFilter(w, reflectedW);
    }
    const Tensor<T>& filter = reflect ? reflectedW : w;
    Tensor<T> reference(written.dims(), written.strides());
    if(forward)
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
    int64_t filterElements = 1;
    for(const auto f : shape.filter)
    {
        filterElements *= f;
    }
    const float bound1 = 1e-6f * static_cast<float>((forward ? shape.c : shape.k) * filterElements);
    const auto* got = static_cast<const T*>(written.rawHostData());
    const auto* want = static_cast<const T*>(reference.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(written.dims(), [&](const std::vector<int64_t>& index) {
        const auto g = static_cast<float>(got[offsetOf(index, written.strides())]);
        const auto e = static_cast<float>(want[offsetOf(index, reference.strides())]);
        const float tolerance = bound1 + 2.0f * storageEpsilon<T>() * (std::fabs(e) + 1e-3f);
        if(!(std::fabs(g - e) <= tolerance) && ++mismatches <= 5)
        {
            ADD_FAILURE() << kernel.name << " at " << offsetOf(index, written.strides()) << ": got "
                          << g << ", want " << e;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel.name;
    return true;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
