// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <hip/hip_runtime_api.h>
#include <hipdnn-gpu-ref/detail/GpuRefHipError.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// Resolves a scalar operand to a host float. A pass-by-value scalar (baked or runtime) is a host
// value, converted from its data type, and must never reach a kernel as a device pointer. A
// device-resident operand must be a single FLOAT element and is read back with one device-to-host
// copy.
inline float
    resolveScalarOperand(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& operand,
                         const std::unordered_map<int64_t, void*>& variantPack,
                         const char* name)
{
    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(operand))
    {
        return hipdnn_flatbuffers_sdk::utilities::resolveScalarFromVariantPack<float>(
            operand, variantPack, name);
    }
    if(operand.data_type != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT
       || hipdnn_test_sdk::detail::elementCount(operand) != 1)
    {
        throw std::invalid_argument(std::string(name)
                                    + " device tensor must be a single FLOAT element");
    }
    float value = 0.0f;
    hipdnn_gpu_ref::detail::throwOnHipError(
        hipMemcpy(&value, variantPack.at(operand.uid), sizeof(float), hipMemcpyDeviceToHost),
        "failed to read a device scalar operand");
    return value;
}

// Returns true for the exact data types handled by readHostScalarAs (FlatbufferUtils.hpp).
constexpr bool
    isSupportedHostScalarDataType(hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(dataType)
    {
    case DataType::DOUBLE:
    case DataType::FLOAT:
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::INT32:
    case DataType::INT64:
    case DataType::BOOLEAN:
        return true;
    default:
        return false;
    }
}

namespace scalar_operand_detail
{

inline bool matchesBakedTensorValue(hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                                    hipdnn_flatbuffers_sdk::data_objects::TensorValue valueType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_flatbuffers_sdk::data_objects::TensorValue;
    switch(dataType)
    {
    case DataType::DOUBLE:
        return valueType == TensorValue::Float64Value;
    case DataType::FLOAT:
        return valueType == TensorValue::Float32Value;
    case DataType::HALF:
        return valueType == TensorValue::Float16Value;
    case DataType::BFLOAT16:
        return valueType == TensorValue::BFloat16Value;
    case DataType::INT32:
        return valueType == TensorValue::Int32Value;
    case DataType::INT64:
        return valueType == TensorValue::Int64Value;
    case DataType::BOOLEAN:
        return valueType == TensorValue::BoolValue;
    case DataType::UINT8:
    case DataType::INT8:
    case DataType::FP8_E4M3:
    case DataType::FP8_E5M2:
    case DataType::FP8_E4M3_FNUZ:
    case DataType::FP8_E5M2_FNUZ:
        return valueType == TensorValue::Float8Value;
    default:
        return false;
    }
}

template <typename T>
inline double copyDeviceScalarAsDouble(const void* devicePtr)
{
    T value{};
    hipdnn_gpu_ref::detail::throwOnHipError(
        hipMemcpy(&value, devicePtr, sizeof(T), hipMemcpyDeviceToHost),
        "failed to read a device scalar operand");
    return static_cast<double>(value);
}

} // namespace scalar_operand_detail

// True if `tensor` is a scalar operand that resolveDoubleScalarOperand() can read: a baked
// scalar matching FlatbufferUtils::convertTensorValue, a pure runtime pass-by-value scalar of a
// supported host scalar type, or a single-element non-ragged device scalar of DOUBLE/FLOAT/HALF/BFLOAT16.
inline bool
    isApplicableScalarOperand(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_flatbuffers_sdk::data_objects::TensorValue;

    if(tensor == nullptr || tensor->ragged_offset_tensor_uid().has_value())
    {
        return false;
    }

    if(tensor->value_type() != TensorValue::NONE)
    {
        return tensor->value() != nullptr
               && scalar_operand_detail::matchesBakedTensorValue(tensor->data_type(),
                                                                 tensor->value_type());
    }

    if(tensor->is_runtime_pass_by_value())
    {
        return isSupportedHostScalarDataType(tensor->data_type());
    }

    if(tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != tensor->strides()->size())
    {
        return false;
    }

    for(const int64_t dim : *tensor->dims())
    {
        if(dim != 1)
        {
            return false;
        }
    }

    const auto dataType = tensor->data_type();
    return dataType == DataType::DOUBLE || dataType == DataType::FLOAT || dataType == DataType::HALF
           || dataType == DataType::BFLOAT16;
}

// Resolves a scalar operand to a host double. A pass-by-value scalar (baked or runtime) is read
// via FlatbufferUtils::resolveDoubleScalarFromVariantPack. A device-resident scalar must be a
// single-element DOUBLE, FLOAT, HALF, or BFLOAT16 tensor and is copied back to host.
inline double resolveDoubleScalarOperand(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& operand,
    const std::unordered_map<int64_t, void*>& variantPack,
    const char* name)
{
    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(operand))
    {
        return hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
            operand, variantPack, name);
    }

    for(const int64_t dim : operand.dims)
    {
        if(dim <= 0)
        {
            throw std::invalid_argument(std::string(name)
                                        + " device tensor must have positive dimensions");
        }
    }

    if(hipdnn_test_sdk::detail::elementCount(operand) != 1)
    {
        throw std::invalid_argument(std::string(name) + " device tensor must be a single element");
    }

    const void* devicePtr = variantPack.at(operand.uid);
    if(devicePtr == nullptr)
    {
        throw std::invalid_argument(std::string(name) + " device scalar pointer is null");
    }

    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(operand.data_type)
    {
    case DataType::DOUBLE:
        return scalar_operand_detail::copyDeviceScalarAsDouble<double>(devicePtr);
    case DataType::FLOAT:
        return scalar_operand_detail::copyDeviceScalarAsDouble<float>(devicePtr);
    case DataType::HALF:
        return scalar_operand_detail::copyDeviceScalarAsDouble<hipdnn_data_sdk::types::half>(
            devicePtr);
    case DataType::BFLOAT16:
        return scalar_operand_detail::copyDeviceScalarAsDouble<hipdnn_data_sdk::types::bfloat16>(
            devicePtr);
    default:
        throw std::invalid_argument(std::string(name)
                                    + " device tensor has unsupported scalar data type");
    }
}

// Returns true if any operand UID present in `tensorMap` is a pass-by-value tensor (either
// runtime pass-by-value or carrying a baked TensorValue).
template <typename Range>
inline bool anyNonScalarOperandIsPassByValue(
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    const Range& operandUids)
{
    for(const int64_t uid : operandUids)
    {
        const auto it = tensorMap.find(uid);
        if(it != tensorMap.end()
           && hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(it->second))
        {
            return true;
        }
    }
    return false;
}

inline bool anyNonScalarOperandIsPassByValue(
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    std::initializer_list<int64_t> operandUids)
{
    return anyNonScalarOperandIsPassByValue<std::initializer_list<int64_t>>(tensorMap, operandUids);
}

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
