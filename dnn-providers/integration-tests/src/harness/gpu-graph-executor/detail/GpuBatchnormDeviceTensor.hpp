// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>

#include <hipdnn-gpu-ref/GpuFpReferenceBatchnorm.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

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

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
