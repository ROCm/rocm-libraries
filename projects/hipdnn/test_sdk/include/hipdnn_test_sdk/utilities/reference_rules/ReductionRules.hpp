// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

/// The data types a reduction node carries, per tensor role.
struct ReductionDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const ReductionDataTypes& types)
{
    os << "Reduction(x=" << types.x << ", y=" << types.y << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a reduction node. Throws std::invalid_argument when the node is not a
/// reduction node or a tensor is missing from the map.
inline ReductionDataTypes reductionDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                             const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_ReductionAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("reductionDataTypes: not a reduction node");
    }
    return {requiredTensorType(tensorMap, attributes->in_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->out_tensor_uid(), "y"),
            node.compute_data_type()};
}

/// Reduction: x and y each FLOAT, HALF, BFLOAT16 or an fp8 type, in any combination; the
/// reduction runs in the node's compute type (FLOAT, DOUBLE, HALF or BFLOAT16). Which reduction
/// modes and ranks a reference implements is not a data-type question; each executor's builder
/// decides that.
inline bool acceptsReduction(const ReductionDataTypes& types)
{
    return isReferenceFloatStorageType(types.x) && isReferenceFloatStorageType(types.y)
           && isReferenceComputeType(types.compute);
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
