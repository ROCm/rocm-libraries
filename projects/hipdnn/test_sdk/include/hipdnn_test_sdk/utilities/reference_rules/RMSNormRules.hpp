// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

// ---------------------------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------------------------

/// The data types an RMSNorm forward node carries, per tensor role. bias and invRms are UNSET
/// when the node does not carry them.
struct RMSNormFwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType bias;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType invRms;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const RMSNormFwdDataTypes& types)
{
    os << "RMSNormFwd(x=" << types.x << ", scale=" << types.scale << ", bias=" << types.bias
       << ", y=" << types.y << ", invRms=" << types.invRms << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of an RMSNorm forward node. Throws std::invalid_argument when the node
/// is not an RMSNorm forward node or a tensor the node names is missing from the map.
inline RMSNormFwdDataTypes
    rmsNormFwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                        const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_RMSNormAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("rmsNormFwdDataTypes: not an RMSNorm forward node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            optionalTensorType(tensorMap, attributes->bias_tensor_uid(), "bias"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            optionalTensorType(tensorMap, attributes->inv_rms_tensor_uid(), "inv_rms"),
            node.compute_data_type()};
}

/// Fills the types of absent tensors, which both executors need for their kernels: an absent
/// bias takes the scale's type and an absent inverse RMS the compute type.
inline RMSNormFwdDataTypes resolveRMSNormFwdDataTypes(RMSNormFwdDataTypes types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    types.bias = types.bias == DataType::UNSET ? types.scale : types.bias;
    types.invRms = types.invRms == DataType::UNSET ? types.compute : types.invRms;
    return types;
}

/// RMSNorm forward, on types after resolveRMSNormFwdDataTypes: x, scale, bias and y each FLOAT,
/// HALF, BFLOAT16 or an fp8 type; the arithmetic runs in the node's compute type (FLOAT, DOUBLE,
/// HALF or BFLOAT16). The kernels share one type for scale and bias. The inverse RMS is FLOAT,
/// DOUBLE, HALF or BFLOAT16, independent of the compute type: it is computed in the compute type and
/// converted when stored.
inline bool acceptsRMSNormFwd(const RMSNormFwdDataTypes& types)
{
    return isReferenceFloatStorageType(types.x) && isReferenceFloatStorageType(types.scale)
           && isReferenceFloatStorageType(types.bias) && types.bias == types.scale
           && isReferenceFloatStorageType(types.y) && isReferenceComputeType(types.compute)
           && isReferenceComputeType(types.invRms);
}

// ---------------------------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------------------------

/// The data types an RMSNorm backward node carries, per tensor role. dbias is UNSET when the
/// node does not carry it.
struct RMSNormBwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dy;
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType invRms;
    hipdnn_flatbuffers_sdk::data_objects::DataType dx;
    hipdnn_flatbuffers_sdk::data_objects::DataType dscale;
    hipdnn_flatbuffers_sdk::data_objects::DataType dbias;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const RMSNormBwdDataTypes& types)
{
    os << "RMSNormBwd(dy=" << types.dy << ", x=" << types.x << ", scale=" << types.scale
       << ", invRms=" << types.invRms << ", dx=" << types.dx << ", dscale=" << types.dscale
       << ", dbias=" << types.dbias << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of an RMSNorm backward node. Throws std::invalid_argument when the node
/// is not an RMSNorm backward node or a tensor the node names is missing from the map.
inline RMSNormBwdDataTypes
    rmsNormBwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                        const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_RMSNormBackwardAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("rmsNormBwdDataTypes: not an RMSNorm backward node");
    }
    return {requiredTensorType(tensorMap, attributes->dy_tensor_uid(), "dy"),
            requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            requiredTensorType(tensorMap, attributes->inv_rms_tensor_uid(), "inv_rms"),
            requiredTensorType(tensorMap, attributes->dx_tensor_uid(), "dx"),
            requiredTensorType(tensorMap, attributes->dscale_tensor_uid(), "dscale"),
            optionalTensorType(tensorMap, attributes->dbias_tensor_uid(), "dbias"),
            node.compute_data_type()};
}

/// Fills the types of absent tensors: an absent dbias takes the scale's type.
inline RMSNormBwdDataTypes resolveRMSNormBwdDataTypes(RMSNormBwdDataTypes types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    types.dbias = types.dbias == DataType::UNSET ? types.scale : types.dbias;
    return types;
}

/// RMSNorm backward, on types after resolveRMSNormBwdDataTypes: dy, x, scale, dx, dscale and
/// dbias each FLOAT, HALF, BFLOAT16 or an fp8 type (dy, x and dx independent); the arithmetic
/// runs in the node's compute type (FLOAT, DOUBLE, HALF or BFLOAT16). The kernels share one type
/// for scale, dscale and dbias. The inverse RMS is FLOAT, DOUBLE, HALF or BFLOAT16, independent of
/// the compute type: it is converted to the compute type when read.
inline bool acceptsRMSNormBwd(const RMSNormBwdDataTypes& types)
{
    return isReferenceFloatStorageType(types.dy) && isReferenceFloatStorageType(types.x)
           && isReferenceFloatStorageType(types.scale) && isReferenceFloatStorageType(types.dx)
           && isReferenceFloatStorageType(types.dscale) && isReferenceFloatStorageType(types.dbias)
           && types.dscale == types.scale && types.dbias == types.scale
           && isReferenceComputeType(types.compute) && isReferenceComputeType(types.invRms);
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
