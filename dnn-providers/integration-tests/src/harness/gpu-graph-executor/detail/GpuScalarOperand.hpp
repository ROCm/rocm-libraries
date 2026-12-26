// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn-gpu-ref/GpuFpReferenceSdpa.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefHipError.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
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

// Resolves an INT32 or INT64 scalar operand (a Philox seed or offset) to a host uint64_t (INT32
// values are sign-extended to 64 bits). A pass-by-value scalar is a host value; a device-resident
// operand must be a single INT32 or INT64 element and is read back with one device-to-host copy.
inline uint64_t
    resolveInt64Operand(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& operand,
                        const std::unordered_map<int64_t, void*>& variantPack,
                        const char* name)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(operand))
    {
        return resolveHostInt64Operand(operand, variantPack, name);
    }
    if((operand.data_type != DataType::INT64 && operand.data_type != DataType::INT32)
       || hipdnn_test_sdk::detail::elementCount(operand) != 1)
    {
        throw std::invalid_argument(std::string(name)
                                    + " device tensor must be a single INT32 or INT64 element");
    }
    if(operand.data_type == DataType::INT32)
    {
        int32_t value = 0;
        hipdnn_gpu_ref::detail::throwOnHipError(
            hipMemcpy(&value, variantPack.at(operand.uid), sizeof(int32_t), hipMemcpyDeviceToHost),
            "failed to read a device scalar operand");
        return static_cast<uint64_t>(static_cast<int64_t>(value));
    }
    int64_t value = 0;
    hipdnn_gpu_ref::detail::throwOnHipError(
        hipMemcpy(&value, variantPack.at(operand.uid), sizeof(int64_t), hipMemcpyDeviceToHost),
        "failed to read a device scalar operand");
    return static_cast<uint64_t>(value);
}

// The Philox keep mask FLOAT [B, H, Sq, Skv] of a plan, drawn on the device at the extents
// (dims[2]) of q and k. A graph with an rng_dump gets the mask copied into the dump buffer,
// whatever it held; probability 0 drops nothing, so its mask is all ones.
inline std::unique_ptr<hipdnn_data_sdk::utilities::Tensor<float>>
    drawPhiloxKeepMaskOnDevice(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& q,
                               const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& k,
                               const PhiloxDrawParams& draw,
                               const std::unordered_map<int64_t, void*>& variantPack)
{
    std::unique_ptr<hipdnn_data_sdk::utilities::Tensor<float>> mask;
    if(draw.probability == 0.0F)
    {
        mask = std::make_unique<hipdnn_data_sdk::utilities::Tensor<float>>(
            std::vector<int64_t>{q.dims[0], q.dims[1], q.dims[2], k.dims[2]});
        mask->fillWithValue(1.0F);
    }
    else
    {
        mask = hipdnn_gpu_ref::GpuFpReferenceSdpa::drawPhiloxKeepMask(
            resolveInt64Operand(draw.seed, variantPack, "SDPA dropout seed"),
            resolveInt64Operand(draw.offset, variantPack, "SDPA dropout offset"),
            draw.probability,
            q.dims[0],
            q.dims[1],
            q.dims[2],
            k.dims[2]);
    }
    if(draw.dump.has_value())
    {
        const auto& dims = draw.dump->dims;
        const auto& strides = draw.dump->strides;
        if(!isValidNonOverlappingRank4Layout(dims, strides) || dims[0] != q.dims[0]
           || dims[1] != q.dims[1] || dims[2] != q.dims[2] || dims[3] != k.dims[2])
        {
            throw std::invalid_argument(
                "SDPA rng_dump needs positive extents and non-overlapping positive strides");
        }
        bool isPacked = true;
        int64_t packed = 1;
        int64_t span = 1;
        for(size_t i = dims.size(); i-- > 0;)
        {
            isPacked = isPacked && (dims[i] == 1 || strides[i] == packed);
            packed *= dims[i];
            span += (dims[i] - 1) * strides[i];
        }
        void* dumpPtr = variantPack.at(draw.dump->uid);
        if(isPacked)
        {
            hipdnn_gpu_ref::detail::throwOnHipError(
                hipMemcpy(dumpPtr,
                          mask->memory().deviceData(),
                          static_cast<size_t>(packed) * sizeof(float),
                          hipMemcpyDeviceToDevice),
                "failed to write the SDPA rng_dump");
        }
        else
        {
            // Strided dump: stage its element span on the host, write the elements at their
            // strides, and copy the span back.
            const auto bytes = static_cast<size_t>(span) * sizeof(float);
            std::vector<float> staged(static_cast<size_t>(span));
            hipdnn_gpu_ref::detail::throwOnHipError(
                hipMemcpy(staged.data(), dumpPtr, bytes, hipMemcpyDeviceToHost),
                "failed to read the SDPA rng_dump");
            // The drawn mask lives on the device; the non-const accessor copies it to the host.
            copyPackedFloatToStridedRank4(mask->memory().hostData(), staged.data(), dims, strides);
            hipdnn_gpu_ref::detail::throwOnHipError(
                hipMemcpy(dumpPtr, staged.data(), bytes, hipMemcpyHostToDevice),
                "failed to write the SDPA rng_dump");
        }
    }
    return mask;
}

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
