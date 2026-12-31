// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

// Data-type rules of the four batchnorm operations: inference (BatchnormInferenceAttributes),
// inference with variance (BatchnormInferenceAttributesVarianceExt), training
// (BatchnormAttributes) and backward (BatchnormBackwardAttributes).
//
// What the four share:
//   - the data tensors (x, y, dy, dx) are any reference float storage type: FLOAT, HALF,
//     BFLOAT16 or an fp8 type;
//   - the per-channel parameters and statistics (scale, bias, mean, variance, inverse variance,
//     running statistics, dscale, dbias) are FLOAT, HALF or BFLOAT16; fp8 is not a type for them;
//   - the arithmetic runs in the node's compute type: FLOAT, DOUBLE, HALF or BFLOAT16;
//   - epsilon and momentum are scalar operands read as double whatever their type, so no rule
//     constrains them; they are in the structs so a reader covers every role.
//
// Type ties, which the GPU kernels have as one define per group and which both executors keep:
//   scale == bias (and, in backward, == dscale == dbias);
//   every statistics tensor of a node has one type (mean == inverse variance, and in training
//   the running statistics too).
namespace hipdnn_test_sdk::utilities::reference_rules
{

namespace batchnorm_rule_detail
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;

/// A per-channel parameter or statistics type: FLOAT, HALF or BFLOAT16.
constexpr bool isParameterType(DataType type)
{
    return isFloatStorageType(type);
}

} // namespace batchnorm_rule_detail

// ---------------------------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------------------------

/// The data types a batchnorm inference node carries, per tensor role.
struct BatchnormInferenceDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType bias;
    hipdnn_flatbuffers_sdk::data_objects::DataType mean;
    hipdnn_flatbuffers_sdk::data_objects::DataType invVariance;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const BatchnormInferenceDataTypes& types)
{
    os << "BatchnormInference(x=" << types.x << ", scale=" << types.scale << ", bias=" << types.bias
       << ", mean=" << types.mean << ", invVariance=" << types.invVariance << ", y=" << types.y
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a batchnorm inference node. Throws std::invalid_argument when the
/// node is not a batchnorm inference node or a tensor is missing from the map.
inline BatchnormInferenceDataTypes
    batchnormInferenceDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_BatchnormInferenceAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("batchnormInferenceDataTypes: not a batchnorm inference node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            requiredTensorType(tensorMap, attributes->bias_tensor_uid(), "bias"),
            requiredTensorType(tensorMap, attributes->mean_tensor_uid(), "mean"),
            requiredTensorType(tensorMap, attributes->inv_variance_tensor_uid(), "inv_variance"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            node.compute_data_type()};
}

/// Batchnorm inference: x and y any reference float storage type; scale and bias one type, and
/// mean and inverse variance one type, each FLOAT, HALF or BFLOAT16; FLOAT, DOUBLE, HALF or
/// BFLOAT16 compute.
inline bool acceptsBatchnormInference(const BatchnormInferenceDataTypes& types)
{
    return isReferenceFloatStorageType(types.x) && isReferenceFloatStorageType(types.y)
           && batchnorm_rule_detail::isParameterType(types.scale) && types.bias == types.scale
           && batchnorm_rule_detail::isParameterType(types.mean) && types.invVariance == types.mean
           && isReferenceComputeType(types.compute);
}

// ---------------------------------------------------------------------------------------------
// Inference with variance
// ---------------------------------------------------------------------------------------------

/// The data types a batchnorm inference-with-variance node carries, per tensor role.
struct BatchnormInferenceVarianceDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType bias;
    hipdnn_flatbuffers_sdk::data_objects::DataType mean;
    hipdnn_flatbuffers_sdk::data_objects::DataType variance;
    hipdnn_flatbuffers_sdk::data_objects::DataType epsilon;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const BatchnormInferenceVarianceDataTypes& types)
{
    os << "BatchnormInferenceVariance(x=" << types.x << ", scale=" << types.scale
       << ", bias=" << types.bias << ", mean=" << types.mean << ", variance=" << types.variance
       << ", epsilon=" << types.epsilon << ", y=" << types.y << ", compute=" << types.compute
       << ")";
    return os;
}

/// Reads the data types of a batchnorm inference-with-variance node. Throws
/// std::invalid_argument when the node is not one or a tensor is missing from the map.
inline BatchnormInferenceVarianceDataTypes
    batchnormInferenceVarianceDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                        const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_BatchnormInferenceAttributesVarianceExt();
    if(attributes == nullptr)
    {
        throw std::invalid_argument(
            "batchnormInferenceVarianceDataTypes: not a batchnorm inference-with-variance node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            requiredTensorType(tensorMap, attributes->bias_tensor_uid(), "bias"),
            requiredTensorType(tensorMap, attributes->mean_tensor_uid(), "mean"),
            requiredTensorType(tensorMap, attributes->variance_tensor_uid(), "variance"),
            requiredTensorType(tensorMap, attributes->epsilon_tensor_uid(), "epsilon"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            node.compute_data_type()};
}

/// Batchnorm inference with variance: the same set as inference, with the variance in place of
/// the inverse variance. The epsilon scalar can have any type.
inline bool acceptsBatchnormInferenceVariance(const BatchnormInferenceVarianceDataTypes& types)
{
    return isReferenceFloatStorageType(types.x) && isReferenceFloatStorageType(types.y)
           && batchnorm_rule_detail::isParameterType(types.scale) && types.bias == types.scale
           && batchnorm_rule_detail::isParameterType(types.mean) && types.variance == types.mean
           && isReferenceComputeType(types.compute);
}

// ---------------------------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------------------------

/// The data types a batchnorm training node carries, per tensor role. The batch statistics
/// (mean, inverse variance), the momentum and the running statistics are optional: a role the
/// node does not carry is UNSET.
struct BatchnormTrainDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType bias;
    hipdnn_flatbuffers_sdk::data_objects::DataType epsilon;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType mean;
    hipdnn_flatbuffers_sdk::data_objects::DataType invVariance;
    hipdnn_flatbuffers_sdk::data_objects::DataType momentum;
    hipdnn_flatbuffers_sdk::data_objects::DataType prevRunningMean;
    hipdnn_flatbuffers_sdk::data_objects::DataType prevRunningVariance;
    hipdnn_flatbuffers_sdk::data_objects::DataType nextRunningMean;
    hipdnn_flatbuffers_sdk::data_objects::DataType nextRunningVariance;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const BatchnormTrainDataTypes& types)
{
    os << "BatchnormTrain(x=" << types.x << ", scale=" << types.scale << ", bias=" << types.bias
       << ", epsilon=" << types.epsilon << ", y=" << types.y << ", mean=" << types.mean
       << ", invVariance=" << types.invVariance << ", momentum=" << types.momentum
       << ", prevRunningMean=" << types.prevRunningMean
       << ", prevRunningVariance=" << types.prevRunningVariance
       << ", nextRunningMean=" << types.nextRunningMean
       << ", nextRunningVariance=" << types.nextRunningVariance << ", compute=" << types.compute
       << ")";
    return os;
}

/// Reads the data types of a batchnorm training node; a tensor the node does not name is UNSET.
/// Throws std::invalid_argument when the node is not a batchnorm training node or a tensor the
/// node names is missing from the map.
inline BatchnormTrainDataTypes
    batchnormTrainDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                            const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_BatchnormAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("batchnormTrainDataTypes: not a batchnorm training node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            requiredTensorType(tensorMap, attributes->bias_tensor_uid(), "bias"),
            requiredTensorType(tensorMap, attributes->epsilon_tensor_uid(), "epsilon"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            optionalTensorType(tensorMap, attributes->mean_tensor_uid(), "mean"),
            optionalTensorType(tensorMap, attributes->inv_variance_tensor_uid(), "inv_variance"),
            optionalTensorType(tensorMap, attributes->momentum_tensor_uid(), "momentum"),
            optionalTensorType(
                tensorMap, attributes->prev_running_mean_tensor_uid(), "prev_running_mean"),
            optionalTensorType(
                tensorMap, attributes->prev_running_variance_tensor_uid(), "prev_running_variance"),
            optionalTensorType(
                tensorMap, attributes->next_running_mean_tensor_uid(), "next_running_mean"),
            optionalTensorType(
                tensorMap, attributes->next_running_variance_tensor_uid(), "next_running_variance"),
            node.compute_data_type()};
}

/// The types both executors run a batchnorm training node with. The statistics tensors share one
/// type, so a statistics role the node does not carry takes the type of the first statistics
/// tensor it does carry (mean, inverse variance, then the running statistics), and the scale's
/// type when it carries none. Idempotent.
inline BatchnormTrainDataTypes resolveBatchnormTrainDataTypes(BatchnormTrainDataTypes types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const std::array<DataType*, 6> statistics = {&types.mean,
                                                 &types.invVariance,
                                                 &types.prevRunningMean,
                                                 &types.prevRunningVariance,
                                                 &types.nextRunningMean,
                                                 &types.nextRunningVariance};
    DataType statisticsType = types.scale;
    for(DataType* role : statistics)
    {
        if(*role != DataType::UNSET)
        {
            statisticsType = *role;
            break;
        }
    }
    for(DataType* role : statistics)
    {
        if(*role == DataType::UNSET)
        {
            *role = statisticsType;
        }
    }
    return types;
}

/// Batchnorm training: x and y any reference float storage type; scale and bias one type and
/// every statistics tensor one type, each FLOAT, HALF or BFLOAT16; FLOAT, DOUBLE, HALF or
/// BFLOAT16 compute. The optional roles are absent (UNSET) or typed like the resolved
/// statistics; epsilon and momentum can have any type.
inline bool acceptsBatchnormTrain(const BatchnormTrainDataTypes& types)
{
    const auto resolved = resolveBatchnormTrainDataTypes(types);
    return isReferenceFloatStorageType(resolved.x) && isReferenceFloatStorageType(resolved.y)
           && batchnorm_rule_detail::isParameterType(resolved.scale)
           && resolved.bias == resolved.scale
           && batchnorm_rule_detail::isParameterType(resolved.mean)
           && resolved.invVariance == resolved.mean && resolved.prevRunningMean == resolved.mean
           && resolved.prevRunningVariance == resolved.mean
           && resolved.nextRunningMean == resolved.mean
           && resolved.nextRunningVariance == resolved.mean
           && isReferenceComputeType(resolved.compute);
}

// ---------------------------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------------------------

/// The data types a batchnorm backward node carries, per tensor role. The saved statistics (mean,
/// inverse variance) are optional: a role the node does not carry is UNSET.
struct BatchnormBackwardDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dy;
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType mean;
    hipdnn_flatbuffers_sdk::data_objects::DataType invVariance;
    hipdnn_flatbuffers_sdk::data_objects::DataType dx;
    hipdnn_flatbuffers_sdk::data_objects::DataType dscale;
    hipdnn_flatbuffers_sdk::data_objects::DataType dbias;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const BatchnormBackwardDataTypes& types)
{
    os << "BatchnormBackward(dy=" << types.dy << ", x=" << types.x << ", scale=" << types.scale
       << ", mean=" << types.mean << ", invVariance=" << types.invVariance << ", dx=" << types.dx
       << ", dscale=" << types.dscale << ", dbias=" << types.dbias << ", compute=" << types.compute
       << ")";
    return os;
}

/// Reads the data types of a batchnorm backward node; a tensor the node does not name is UNSET.
/// Throws std::invalid_argument when the node is not a batchnorm backward node or a tensor the
/// node names is missing from the map.
inline BatchnormBackwardDataTypes
    batchnormBackwardDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                               const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_BatchnormBackwardAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("batchnormBackwardDataTypes: not a batchnorm backward node");
    }
    return {requiredTensorType(tensorMap, attributes->dy_tensor_uid(), "dy"),
            requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            optionalTensorType(tensorMap, attributes->mean_tensor_uid(), "mean"),
            optionalTensorType(tensorMap, attributes->inv_variance_tensor_uid(), "inv_variance"),
            requiredTensorType(tensorMap, attributes->dx_tensor_uid(), "dx"),
            requiredTensorType(tensorMap, attributes->dscale_tensor_uid(), "dscale"),
            requiredTensorType(tensorMap, attributes->dbias_tensor_uid(), "dbias"),
            node.compute_data_type()};
}

/// The types both executors run a batchnorm backward node with. The saved statistics share one
/// type, so an absent one takes the type of the other, and the scale's type when the node
/// carries neither. Idempotent.
inline BatchnormBackwardDataTypes
    resolveBatchnormBackwardDataTypes(BatchnormBackwardDataTypes types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    DataType statisticsType = types.scale;
    if(types.mean != DataType::UNSET)
    {
        statisticsType = types.mean;
    }
    else if(types.invVariance != DataType::UNSET)
    {
        statisticsType = types.invVariance;
    }
    if(types.mean == DataType::UNSET)
    {
        types.mean = statisticsType;
    }
    if(types.invVariance == DataType::UNSET)
    {
        types.invVariance = statisticsType;
    }
    return types;
}

/// Batchnorm backward: dy, x and dx any reference float storage type; scale, dscale and dbias
/// one type and the saved statistics one type, each FLOAT, HALF or BFLOAT16; FLOAT, DOUBLE, HALF
/// or BFLOAT16 compute.
inline bool acceptsBatchnormBackward(const BatchnormBackwardDataTypes& types)
{
    const auto resolved = resolveBatchnormBackwardDataTypes(types);
    return isReferenceFloatStorageType(resolved.dy) && isReferenceFloatStorageType(resolved.x)
           && isReferenceFloatStorageType(resolved.dx)
           && batchnorm_rule_detail::isParameterType(resolved.scale)
           && resolved.dscale == resolved.scale && resolved.dbias == resolved.scale
           && batchnorm_rule_detail::isParameterType(resolved.mean)
           && resolved.invVariance == resolved.mean && isReferenceComputeType(resolved.compute);
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
