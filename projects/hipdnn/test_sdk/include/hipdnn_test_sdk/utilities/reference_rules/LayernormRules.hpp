// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

/// The compute types the LayerNorm references implement: FLOAT, DOUBLE, HALF and BFLOAT16. The
/// CPU rounds after every operation in HALF and BFLOAT16; the GPU kernel uses native _Float16 /
/// __bf16 arithmetic (its reciprocal square root of the variance stays in float for these two,
/// as it always has; in DOUBLE it is a double rsqrt).
constexpr bool isLayernormComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return isReferenceComputeType(type);
}

/// The type an absent LayerNorm statistic takes: the type of the statistic the node does carry,
/// else x's type.
constexpr hipdnn_flatbuffers_sdk::data_objects::DataType
    defaultLayernormStatisticsType(hipdnn_flatbuffers_sdk::data_objects::DataType x,
                                   hipdnn_flatbuffers_sdk::data_objects::DataType mean,
                                   hipdnn_flatbuffers_sdk::data_objects::DataType invVariance)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(mean != DataType::UNSET)
    {
        return mean;
    }
    return invVariance != DataType::UNSET ? invVariance : x;
}

// ---------------------------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------------------------

/// The data types a LayerNorm forward node carries, per tensor role. mean and invVariance are
/// UNSET when the node does not carry them (inference phase).
struct LayernormFwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType bias;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType mean;
    hipdnn_flatbuffers_sdk::data_objects::DataType invVariance;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const LayernormFwdDataTypes& types)
{
    os << "LayernormFwd(x=" << types.x << ", scale=" << types.scale << ", bias=" << types.bias
       << ", y=" << types.y << ", mean=" << types.mean << ", invVariance=" << types.invVariance
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a LayerNorm forward node. Throws std::invalid_argument when the node
/// is not a LayerNorm forward node or a tensor the node names is missing from the map.
inline LayernormFwdDataTypes
    layernormFwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                          const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_LayernormAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("layernormFwdDataTypes: not a LayerNorm forward node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            requiredTensorType(tensorMap, attributes->bias_tensor_uid(), "bias"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            optionalTensorType(tensorMap, attributes->mean_tensor_uid(), "mean"),
            optionalTensorType(tensorMap, attributes->inv_variance_tensor_uid(), "inv_variance"),
            node.compute_data_type()};
}

/// Fills the types of absent tensors, which both executors need for their kernels: the
/// statistics default to defaultLayernormStatisticsType. mean and invVariance are one type (see
/// acceptsLayernormFwd).
inline LayernormFwdDataTypes resolveLayernormFwdDataTypes(LayernormFwdDataTypes types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto statistics = defaultLayernormStatisticsType(types.x, types.mean, types.invVariance);
    types.mean = types.mean == DataType::UNSET ? statistics : types.mean;
    types.invVariance = types.invVariance == DataType::UNSET ? statistics : types.invVariance;
    return types;
}

/// LayerNorm forward, on types after resolveLayernormFwdDataTypes: x, scale, bias, y, mean and
/// invVariance each FLOAT, HALF, BFLOAT16 or an fp8 type; the arithmetic runs in the node's
/// compute type (FLOAT, DOUBLE, HALF or BFLOAT16). The kernels share one type for scale and bias
/// and one for the two statistics.
inline bool acceptsLayernormFwd(const LayernormFwdDataTypes& types)
{
    return isReferenceFloatStorageType(types.x) && isReferenceFloatStorageType(types.scale)
           && isReferenceFloatStorageType(types.bias) && isReferenceFloatStorageType(types.y)
           && isReferenceFloatStorageType(types.mean)
           && isReferenceFloatStorageType(types.invVariance) && types.bias == types.scale
           && types.invVariance == types.mean && isLayernormComputeType(types.compute);
}

// ---------------------------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------------------------

/// The data types a LayerNorm backward node carries, per tensor role. mean and invVariance are
/// UNSET when the node does not carry them (the references recompute the statistics from x).
struct LayernormBwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dy;
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType dx;
    hipdnn_flatbuffers_sdk::data_objects::DataType dscale;
    hipdnn_flatbuffers_sdk::data_objects::DataType dbias;
    hipdnn_flatbuffers_sdk::data_objects::DataType mean;
    hipdnn_flatbuffers_sdk::data_objects::DataType invVariance;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const LayernormBwdDataTypes& types)
{
    os << "LayernormBwd(dy=" << types.dy << ", x=" << types.x << ", scale=" << types.scale
       << ", dx=" << types.dx << ", dscale=" << types.dscale << ", dbias=" << types.dbias
       << ", mean=" << types.mean << ", invVariance=" << types.invVariance
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a LayerNorm backward node. Throws std::invalid_argument when the node
/// is not a LayerNorm backward node or a tensor the node names is missing from the map.
inline LayernormBwdDataTypes
    layernormBwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                          const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_LayernormBackwardAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("layernormBwdDataTypes: not a LayerNorm backward node");
    }
    return {requiredTensorType(tensorMap, attributes->dy_tensor_uid(), "dy"),
            requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            requiredTensorType(tensorMap, attributes->dx_tensor_uid(), "dx"),
            requiredTensorType(tensorMap, attributes->dscale_tensor_uid(), "dscale"),
            requiredTensorType(tensorMap, attributes->dbias_tensor_uid(), "dbias"),
            optionalTensorType(tensorMap, attributes->mean_tensor_uid(), "mean"),
            optionalTensorType(tensorMap, attributes->inv_variance_tensor_uid(), "inv_variance"),
            node.compute_data_type()};
}

/// Fills the types of absent tensors: as in resolveLayernormFwdDataTypes, the statistics
/// default to defaultLayernormStatisticsType.
inline LayernormBwdDataTypes resolveLayernormBwdDataTypes(LayernormBwdDataTypes types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto statistics = defaultLayernormStatisticsType(types.x, types.mean, types.invVariance);
    types.mean = types.mean == DataType::UNSET ? statistics : types.mean;
    types.invVariance = types.invVariance == DataType::UNSET ? statistics : types.invVariance;
    return types;
}

/// LayerNorm backward, on types after resolveLayernormBwdDataTypes: dy, x, dx, scale, dscale,
/// dbias, mean and invVariance each FLOAT, HALF, BFLOAT16 or an fp8 type; dy, x and dx are
/// independent; the arithmetic runs in the node's compute type (FLOAT, DOUBLE, HALF or
/// BFLOAT16). The kernels share one type for scale, dscale and dbias and one for the two
/// statistics.
inline bool acceptsLayernormBwd(const LayernormBwdDataTypes& types)
{
    return isReferenceFloatStorageType(types.dy) && isReferenceFloatStorageType(types.x)
           && isReferenceFloatStorageType(types.dx) && isReferenceFloatStorageType(types.scale)
           && isReferenceFloatStorageType(types.dscale) && isReferenceFloatStorageType(types.dbias)
           && types.dscale == types.scale && types.dbias == types.scale
           && isReferenceFloatStorageType(types.mean)
           && isReferenceFloatStorageType(types.invVariance) && types.invVariance == types.mean
           && isLayernormComputeType(types.compute);
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
