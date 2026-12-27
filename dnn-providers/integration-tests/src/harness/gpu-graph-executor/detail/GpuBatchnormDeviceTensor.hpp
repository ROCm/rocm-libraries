// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>

#include <hipdnn-gpu-ref/GpuFpReferenceBatchnorm.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

// The device tensors a batchnorm plan hands to the GPU reference, built from the plan's tensor
// attributes and the variant pack. Shared by the four batchnorm plans.
namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

/// The variant pack's device pointer with the tensor's dims and strides. The result borrows the
/// dims and strides from `tensor`, which must outlive it.
inline hipdnn_gpu_ref::BatchnormDeviceTensor
    batchnormDeviceTensor(const std::unordered_map<int64_t, void*>& variantPack,
                          const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensor)
{
    return {variantPack.at(tensor.uid), tensor.dims, tensor.strides};
}

/// As batchnormDeviceTensor for a tensor the node may not carry: nullopt when it does not.
inline std::optional<hipdnn_gpu_ref::BatchnormDeviceTensor> optionalBatchnormDeviceTensor(
    const std::unordered_map<int64_t, void*>& variantPack,
    const std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>& tensor)
{
    if(!tensor.has_value())
    {
        return std::nullopt;
    }
    return batchnormDeviceTensor(variantPack, tensor.value());
}

/// The pointer the GPU reference takes for an optional tensor: null when absent.
inline const hipdnn_gpu_ref::BatchnormDeviceTensor*
    batchnormOperandPointer(const std::optional<hipdnn_gpu_ref::BatchnormDeviceTensor>& tensor)
{
    return tensor.has_value() ? &tensor.value() : nullptr;
}

/// Whether the GPU reference's forward inference accepts the shapes of these tensors, so a plan
/// builder declines in isApplicable what fwdInference would throw on. Every uid must be in
/// `tensorMap`. `statisticUid` is the inverse variance or the variance.
inline bool gpuBatchnormFwdInfAcceptsShapes(
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    int64_t xUid,
    int64_t scaleUid,
    int64_t biasUid,
    int64_t meanUid,
    int64_t statisticUid,
    int64_t yUid)
{
    const auto unpack = [&](int64_t uid) {
        return hipdnn_test_sdk::detail::unpackTensorAttributes(*tensorMap.at(uid));
    };
    const auto x = unpack(xUid);
    const auto scale = unpack(scaleUid);
    const auto bias = unpack(biasUid);
    const auto mean = unpack(meanUid);
    const auto statistic = unpack(statisticUid);
    const auto y = unpack(yUid);
    return hipdnn_gpu_ref::GpuFpReferenceBatchnorm::supportsFwdInfShapes(
        {nullptr, x.dims, x.strides},
        {nullptr, scale.dims, scale.strides},
        {nullptr, bias.dims, bias.strides},
        {nullptr, mean.dims, mean.strides},
        {nullptr, statistic.dims, statistic.strides},
        {nullptr, y.dims, y.strides});
}

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
