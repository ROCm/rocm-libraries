// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>

#include <cstdint>
#include <stdexcept>

namespace hipdnn_gpu_ref
{

bool hasGpuAllCloseValidator(hipdnn_frontend::DataType dataType)
{
    switch(dataType)
    {
    case hipdnn_frontend::DataType::FLOAT:
    case hipdnn_frontend::DataType::HALF:
    case hipdnn_frontend::DataType::BFLOAT16:
    case hipdnn_frontend::DataType::DOUBLE:
    case hipdnn_frontend::DataType::INT8:
    case hipdnn_frontend::DataType::UINT8:
    case hipdnn_frontend::DataType::INT32:
        return true;
    default:
        return false;
    }
}

bool mayRegradeOnHostAfterDeviceFailure(hipdnn_frontend::DataType dataType)
{
    return hasGpuAllCloseValidator(dataType);
}

std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation> createGpuAllCloseValidator(
    hipdnn_frontend::DataType dataType, float absoluteTolerance, float relativeTolerance)
{
    switch(dataType)
    {
    case hipdnn_frontend::DataType::FLOAT:
        return std::make_unique<GpuFpReferenceValidation<float>>(absoluteTolerance,
                                                                 relativeTolerance);
    case hipdnn_frontend::DataType::HALF:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::half>>(
            absoluteTolerance, relativeTolerance);
    case hipdnn_frontend::DataType::BFLOAT16:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>>(
            absoluteTolerance, relativeTolerance);
    case hipdnn_frontend::DataType::DOUBLE:
        return std::make_unique<GpuFpReferenceValidation<double>>(absoluteTolerance,
                                                                  relativeTolerance);
    case hipdnn_frontend::DataType::INT8:
        return std::make_unique<GpuIntReferenceValidation<int8_t>>();
    case hipdnn_frontend::DataType::UINT8:
        return std::make_unique<GpuIntReferenceValidation<uint8_t>>();
    case hipdnn_frontend::DataType::INT32:
        return std::make_unique<GpuIntReferenceValidation<int32_t>>();
    default:
        throw std::runtime_error("Unsupported data type for GPU allClose validator");
    }
}

std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuRmsValidator(hipdnn_frontend::DataType dataType, float relativeTolerance)
{
    switch(dataType)
    {
    case hipdnn_frontend::DataType::FLOAT:
        return std::make_unique<GpuFpReferenceRmsValidation<float>>(relativeTolerance);
    case hipdnn_frontend::DataType::HALF:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::half>>(
            relativeTolerance);
    case hipdnn_frontend::DataType::BFLOAT16:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::bfloat16>>(
            relativeTolerance);
    case hipdnn_frontend::DataType::DOUBLE:
        return std::make_unique<GpuFpReferenceRmsValidation<double>>(relativeTolerance);
    default:
        throw std::runtime_error("Unsupported data type for GPU RMS validator");
    }
}

bool hasGpuMaxAbs(hipdnn_frontend::DataType dataType)
{
    switch(dataType)
    {
    case hipdnn_frontend::DataType::FLOAT:
    case hipdnn_frontend::DataType::HALF:
    case hipdnn_frontend::DataType::BFLOAT16:
    case hipdnn_frontend::DataType::DOUBLE:
        return true;
    default:
        return false;
    }
}

double computeGpuMaxAbs(hipdnn_frontend::DataType dataType,
                        hipdnn_data_sdk::utilities::ITensor& tensor)
{
    switch(dataType)
    {
    case hipdnn_frontend::DataType::FLOAT:
        return detail::gpuMaxAbs<float>(tensor);
    case hipdnn_frontend::DataType::HALF:
        return detail::gpuMaxAbs<hipdnn_data_sdk::types::half>(tensor);
    case hipdnn_frontend::DataType::BFLOAT16:
        return detail::gpuMaxAbs<hipdnn_data_sdk::types::bfloat16>(tensor);
    case hipdnn_frontend::DataType::DOUBLE:
        return detail::gpuMaxAbs<double>(tensor);
    default:
        throw std::runtime_error("Unsupported data type for GPU max-abs");
    }
}

} // namespace hipdnn_gpu_ref
