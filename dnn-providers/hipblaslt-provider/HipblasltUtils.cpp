// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "HipblasltUtils.hpp"

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>

namespace hipblaslt_plugin::hipblaslt_utils
{

EpilogueParams mapPointwiseModeToHipblasLtEpilogue(
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* attrs, bool withBias)
{
    if(attrs == nullptr)
    {
        return EpilogueParams{
            withBias ? HIPBLASLT_EPILOGUE_BIAS : HIPBLASLT_EPILOGUE_DEFAULT, 0.0, 0.0};
    }

    using PM = hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    switch(attrs->operation())
    {
    case PM::RELU_FWD:
    {
        // hipBLASLt has no leaky-ReLU epilogue; a slope of 0 is the same as no slope.
        const auto slope = attrs->relu_lower_clip_slope();
        if(slope.has_value() && *slope != 0.f)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Leaky relu (non-zero relu_lower_clip_slope) is not supported");
        }

        const auto lowerClip = attrs->relu_lower_clip().value_or(0.f);
        const auto upperClip = attrs->relu_upper_clip();
        if(upperClip.has_value())
        {
            // CLAMP
            // act(x) = max(\alpha, min(\beta, x))
            return EpilogueParams{withBias ? HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT
                                           : HIPBLASLT_EPILOGUE_CLAMP_EXT,
                                  lowerClip,
                                  *upperClip};
        }
        if(lowerClip == 0.f)
        {
            // Standard ReLU
            return EpilogueParams{
                withBias ? HIPBLASLT_EPILOGUE_RELU_BIAS : HIPBLASLT_EPILOGUE_RELU, 0.0, 0.0};
        }
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Supports only clamp and standard relu with zero min value");
    }
    case PM::GELU_APPROX_TANH_FWD:
        return EpilogueParams{
            withBias ? HIPBLASLT_EPILOGUE_GELU_BIAS : HIPBLASLT_EPILOGUE_GELU, 0.0, 0.0};
    case PM::SWISH_FWD:
        if(attrs->swish_beta().has_value() && attrs->swish_beta().value() == 1.0f)
        {
            return EpilogueParams{withBias ? HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT
                                           : HIPBLASLT_EPILOGUE_SWISH_EXT,
                                  0.0,
                                  0.0};
        }
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "Supports only swish with beta = 1.0");
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "Unsupported activation operation");
    }
}

hipDataType
    tensorDataTypeToHipDataType(const hipdnn_flatbuffers_sdk::data_objects::DataType& dataType)
{
    switch(dataType)
    {
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT:
        return HIP_R_32F;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::INT32:
        return HIP_R_32I;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::HALF:
        return HIP_R_16F;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16:
        return HIP_R_16BF;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::INT8:
        return HIP_R_8I;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3:
        return HIP_R_8F_E4M3;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E5M2:
        return HIP_R_8F_E5M2;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP4_E2M1:
        return HIP_R_4F_E2M1;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP6_E2M3:
        return HIP_R_6F_E2M3;
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP6_E3M2:
        return HIP_R_6F_E3M2;
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported data type for hipBLASLt: "
                + std::string(hipdnn_flatbuffers_sdk::data_objects::toString(dataType)));
    }
}

hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper findTensorAttributes(
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    int64_t uid)
{
    if(const auto tensorAttr = tensorMap.find(uid); tensorAttr != tensorMap.end())
    {
        return hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper(
            tensorAttr->second);
    }

    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                   "Failed to find tensor with UID in tensorMap: "
                                                       + std::to_string(uid));
}

MatrixOrder matrixOrder(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
{
    const auto rank = dims.size();
    if(rank < 2 || strides.size() != rank)
    {
        return MatrixOrder::UNSUPPORTED;
    }
    if(dims[rank - 1] == 1 || strides[rank - 1] == 1)
    {
        return MatrixOrder::ROW_MAJOR;
    }
    if(dims[rank - 2] == 1 || strides[rank - 2] == 1)
    {
        return MatrixOrder::COLUMN_MAJOR;
    }
    return MatrixOrder::UNSUPPORTED;
}

hipblasOperation_t operandTranspose(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tensor)
{
    const auto order = matrixOrder(tensor.dims(), tensor.strides());
    if(order == MatrixOrder::ROW_MAJOR)
    {
        return HIPBLAS_OP_N;
    }
    if(order == MatrixOrder::COLUMN_MAJOR)
    {
        return HIPBLAS_OP_T;
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM, "Unsupported stride for input matrix: " + tensor.name());
}

int64_t leadingDimension(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tensor)
{
    const auto& dims = tensor.dims();
    const auto& strides = tensor.strides();
    const auto order = matrixOrder(dims, strides);
    if(order == MatrixOrder::UNSUPPORTED)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported matrix: only column major and row major matrices are supported");
    }

    const auto rank = dims.size();
    if(order == MatrixOrder::ROW_MAJOR)
    {
        return (dims[rank - 2] == 1) ? dims[rank - 1] : strides[rank - 2]; // row stride
    }
    return strides[rank - 1]; // column stride
}

void requireRowMajorOutput(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper& tensor)
{
    if(matrixOrder(tensor.dims(), tensor.strides()) != MatrixOrder::ROW_MAJOR)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported output layout: hipBLASLt engine requires a row-major output matrix: "
                + tensor.name());
    }
    const auto& dims = tensor.dims();
    const auto rows = dims[dims.size() - 2];
    const auto cols = dims[dims.size() - 1];
    const auto ld = leadingDimension(tensor);
    if(rows > 1 && ld < cols)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Output rows overlap: row stride " + std::to_string(ld)
                + " is smaller than the column count " + std::to_string(cols)
                + ". UID: " + std::to_string(tensor.uid()));
    }
}

bool isDenseRowMajor(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
{
    if(dims.size() != strides.size())
    {
        return false;
    }

    int64_t expectedStride = 1;
    for(size_t i = dims.size(); i-- > 0;)
    {
        if(dims[i] != 1 && strides[i] != expectedStride)
        {
            return false;
        }
        expectedStride *= dims[i];
    }
    return true;
}

bool isTypeFp8Ocp(const hipdnn_flatbuffers_sdk::data_objects::DataType& dataType)
{
    return dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3
           || dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E5M2;
}

bool isTypeFp6Ocp(const hipdnn_flatbuffers_sdk::data_objects::DataType& dataType)
{
    return dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FP6_E2M3
           || dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FP6_E3M2;
}

bool isTypeMxOcp(const hipdnn_flatbuffers_sdk::data_objects::DataType& dataType)
{
    return isTypeFp8Ocp(dataType) || isTypeFp6Ocp(dataType)
           || dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FP4_E2M1;
}

namespace
{

std::string graphNameForLog(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph)
{
    try
    {
        const auto* name = graph.getGraph().name();
        return name != nullptr ? name->str() : std::string("<unnamed>");
    }
    catch(...)
    {
        return "<unknown>";
    }
}

} // namespace

void logApplicabilityFailure(const char* planBuilder,
                             const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                             const std::exception& failure)
{
    const auto* pluginFailure
        = dynamic_cast<const hipdnn_plugin_sdk::HipdnnPluginException*>(&failure);
    if(pluginFailure != nullptr
       && (pluginFailure->getStatus() == HIPDNN_PLUGIN_STATUS_BAD_PARAM
           || pluginFailure->getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE))
    {
        HIPDNN_PLUGIN_LOG_INFO(failure.what());
        return;
    }

    const std::string status
        = pluginFailure != nullptr
              ? " (plugin status " + std::to_string(pluginFailure->getStatus()) + ")"
              : std::string();
    HIPDNN_PLUGIN_LOG_ERROR(planBuilder << " isApplicable failed with an error for graph '"
                                        << graphNameForLog(graph)
                                        << "', so the graph is reported as not applicable" << status
                                        << ": " << failure.what());
}

} // namespace hipblaslt_plugin::hipblaslt_utils
