// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

/// The data types a convolution forward node carries, per tensor role.
struct ConvolutionFwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType w;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const ConvolutionFwdDataTypes& types)
{
    os << "ConvolutionFwd(x=" << types.x << ", w=" << types.w << ", y=" << types.y
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a convolution forward node. Throws std::invalid_argument when the
/// node is not a convolution forward node or a tensor is missing from the map.
inline ConvolutionFwdDataTypes
    convolutionFwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                            const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_ConvolutionFwdAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("convolutionFwdDataTypes: not a convolution forward node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->w_tensor_uid(), "w"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            node.compute_data_type()};
}

/// Floating-point storage types supported by convolution: FLOAT, HALF, BFLOAT16, fp8, or DOUBLE.
constexpr bool isConvFloatStorage(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return isReferenceFloatStorageType(type)
           || type == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE;
}

/// Integer input storage types supported by quantized convolution: INT8 or UINT8.
constexpr bool isConvIntInput(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::INT8 || type == DataType::UINT8;
}

/// Output storage types supported by quantized INT32-compute convolution: INT32, INT8, or FLOAT.
constexpr bool isConvIntOutput(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::INT32 || type == DataType::INT8 || type == DataType::FLOAT;
}

/// Convolution forward: either (1) x, w and y each FLOAT, DOUBLE, HALF, BFLOAT16 or an fp8 type
/// with FLOAT, DOUBLE, HALF or BFLOAT16 compute; or (2) quantized integer convolution with
/// INT8/UINT8 x and w, INT32/INT8/FLOAT y, and INT32 compute. Scaling of fp8/int8 data is not
/// part of the node: a graph scales with separate pointwise nodes.
inline bool acceptsConvolutionFwd(const ConvolutionFwdDataTypes& types)
{
    const bool floatBranch = isConvFloatStorage(types.x) && isConvFloatStorage(types.w)
                             && isConvFloatStorage(types.y)
                             && isReferenceComputeType(types.compute);
    const bool intBranch = types.compute == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32
                           && isConvIntInput(types.x) && isConvIntInput(types.w)
                           && isConvIntOutput(types.y);
    return floatBranch || intBranch;
}

/// The data types a convolution backward data node carries, per tensor role.
struct ConvolutionBwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dy;
    hipdnn_flatbuffers_sdk::data_objects::DataType w;
    hipdnn_flatbuffers_sdk::data_objects::DataType dx;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const ConvolutionBwdDataTypes& types)
{
    os << "ConvolutionBwd(dy=" << types.dy << ", w=" << types.w << ", dx=" << types.dx
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a convolution backward data node. Throws std::invalid_argument when
/// the node is not a convolution backward data node or a tensor is missing from the map.
inline ConvolutionBwdDataTypes
    convolutionBwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                            const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_ConvolutionBwdAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument(
            "convolutionBwdDataTypes: not a convolution backward data node");
    }
    return {requiredTensorType(tensorMap, attributes->dy_tensor_uid(), "dy"),
            requiredTensorType(tensorMap, attributes->w_tensor_uid(), "w"),
            requiredTensorType(tensorMap, attributes->dx_tensor_uid(), "dx"),
            node.compute_data_type()};
}

/// Convolution backward data: either (1) dy, w and dx each FLOAT, DOUBLE, HALF, BFLOAT16 or an fp8
/// type with FLOAT, DOUBLE, HALF or BFLOAT16 compute; or (2) quantized integer convolution with
/// INT8/UINT8 dy and w, INT32/INT8/FLOAT dx, and INT32 compute.
inline bool acceptsConvolutionBwd(const ConvolutionBwdDataTypes& types)
{
    const bool floatBranch = isConvFloatStorage(types.dy) && isConvFloatStorage(types.w)
                             && isConvFloatStorage(types.dx)
                             && isReferenceComputeType(types.compute);
    const bool intBranch = types.compute == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32
                           && isConvIntInput(types.dy) && isConvIntInput(types.w)
                           && isConvIntOutput(types.dx);
    return floatBranch || intBranch;
}

/// The data types a convolution backward weights node carries, per tensor role.
struct ConvolutionWrwDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType dy;
    hipdnn_flatbuffers_sdk::data_objects::DataType dw;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const ConvolutionWrwDataTypes& types)
{
    os << "ConvolutionWrw(x=" << types.x << ", dy=" << types.dy << ", dw=" << types.dw
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a convolution backward weights node. Throws std::invalid_argument
/// when the node is not a convolution backward weights node or a tensor is missing from the map.
inline ConvolutionWrwDataTypes
    convolutionWrwDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                            const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_ConvolutionWrwAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument(
            "convolutionWrwDataTypes: not a convolution backward weights node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->dy_tensor_uid(), "dy"),
            requiredTensorType(tensorMap, attributes->dw_tensor_uid(), "dw"),
            node.compute_data_type()};
}

/// Convolution backward weights: either (1) x, dy and dw each FLOAT, DOUBLE, HALF, BFLOAT16 or an
/// fp8 type with FLOAT, DOUBLE, HALF or BFLOAT16 compute; or (2) quantized integer convolution
/// with INT8/UINT8 x and dy, INT32/INT8/FLOAT dw, and INT32 compute.
inline bool acceptsConvolutionWrw(const ConvolutionWrwDataTypes& types)
{
    const bool floatBranch = isConvFloatStorage(types.x) && isConvFloatStorage(types.dy)
                             && isConvFloatStorage(types.dw)
                             && isReferenceComputeType(types.compute);
    const bool intBranch = types.compute == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32
                           && isConvIntInput(types.x) && isConvIntInput(types.dy)
                           && isConvIntOutput(types.dw);
    return floatBranch || intBranch;
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
