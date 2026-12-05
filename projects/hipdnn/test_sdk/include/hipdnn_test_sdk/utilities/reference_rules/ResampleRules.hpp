// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

/// The data types a resample forward node carries, per tensor role. `index` is UNSET when the
/// node has no index tensor.
struct ResampleFwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType index;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

/// The data types a resample backward node carries, per tensor role. `index` is UNSET when the
/// node has no index tensor.
struct ResampleBwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dy;
    hipdnn_flatbuffers_sdk::data_objects::DataType dx;
    hipdnn_flatbuffers_sdk::data_objects::DataType index;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const ResampleFwdDataTypes& types)
{
    os << "ResampleFwd(x=" << types.x << ", y=" << types.y << ", index=" << types.index
       << ", compute=" << types.compute << ")";
    return os;
}

inline std::ostream& operator<<(std::ostream& os, const ResampleBwdDataTypes& types)
{
    os << "ResampleBwd(dy=" << types.dy << ", dx=" << types.dx << ", index=" << types.index
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a resample forward node. Throws std::invalid_argument when the node is
/// not a resample forward node or a tensor the node names is missing from the map.
inline ResampleFwdDataTypes
    resampleFwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                         const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_ResampleFwdAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("resampleFwdDataTypes: not a resample forward node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            optionalTensorType(tensorMap, attributes->index_tensor_uid(), "index"),
            node.compute_data_type()};
}

/// Reads the data types of a resample backward node. Throws std::invalid_argument when the node
/// is not a resample backward node or a tensor the node names is missing from the map.
inline ResampleBwdDataTypes
    resampleBwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                         const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_ResampleBwdAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("resampleBwdDataTypes: not a resample backward node");
    }
    return {requiredTensorType(tensorMap, attributes->dy_tensor_uid(), "dy"),
            requiredTensorType(tensorMap, attributes->dx_tensor_uid(), "dx"),
            optionalTensorType(tensorMap, attributes->index_tensor_uid(), "index"),
            node.compute_data_type()};
}

/// The index role of a resample node: absent (UNSET) or INT32 (a flattened spatial position).
/// Whether a node needs an index tensor follows from its resample mode, which each executor's
/// builder checks; it is not a data-type question.
constexpr bool isResampleIndexType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::UNSET || type == DataType::INT32;
}

/// Resample forward: x and y each FLOAT, HALF, BFLOAT16 or an fp8 type, in any combination; the
/// pooling runs in the node's compute type (FLOAT, DOUBLE, HALF or BFLOAT16); the index tensor,
/// when present, is INT32.
inline bool acceptsResampleFwd(const ResampleFwdDataTypes& types)
{
    return isReferenceFloatStorageType(types.x) && isReferenceFloatStorageType(types.y)
           && isResampleIndexType(types.index) && isReferenceComputeType(types.compute);
}

/// Resample backward: dy and dx each FLOAT, HALF, BFLOAT16 or an fp8 type, in any combination;
/// the gradient runs in the node's compute type (FLOAT, DOUBLE, HALF or BFLOAT16); the index
/// tensor, when present, is INT32.
inline bool acceptsResampleBwd(const ResampleBwdDataTypes& types)
{
    return isReferenceFloatStorageType(types.dy) && isReferenceFloatStorageType(types.dx)
           && isResampleIndexType(types.index) && isReferenceComputeType(types.compute);
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
