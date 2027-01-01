// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

// --- Matmul ---

/// The data types a matmul node carries, per tensor role.
struct MatmulDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType a;
    hipdnn_flatbuffers_sdk::data_objects::DataType b;
    hipdnn_flatbuffers_sdk::data_objects::DataType c;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const MatmulDataTypes& types)
{
    os << "Matmul(a=" << types.a << ", b=" << types.b << ", c=" << types.c
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a matmul node. Throws std::invalid_argument when the node is not a
/// matmul node or a tensor is missing from the map.
inline MatmulDataTypes matmulDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                       const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_MatmulAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("matmulDataTypes: not a matmul node");
    }
    return {requiredTensorType(tensorMap, attributes->a_tensor_uid(), "a"),
            requiredTensorType(tensorMap, attributes->b_tensor_uid(), "b"),
            requiredTensorType(tensorMap, attributes->c_tensor_uid(), "c"),
            node.compute_data_type()};
}

/// Matmul: a, b and c each FLOAT, HALF, BFLOAT16 or an fp8 type, in any combination; the
/// products accumulate in the node's compute type (FLOAT, DOUBLE, HALF or BFLOAT16). The
/// c tensor is the compute-type accumulator converted to its own type.
inline bool acceptsMatmul(const MatmulDataTypes& types)
{
    return isReferenceFloatStorageType(types.a) && isReferenceFloatStorageType(types.b)
           && isReferenceFloatStorageType(types.c) && isReferenceComputeType(types.compute);
}

// --- MoE grouped matmul, forward ---

/// The data types a forward MoE grouped matmul node carries, per tensor role. token_index and
/// token_ks are optional (routing mode): a role the node does not carry is UNSET.
struct MoeGroupedMatmulDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType token;
    hipdnn_flatbuffers_sdk::data_objects::DataType weight;
    hipdnn_flatbuffers_sdk::data_objects::DataType firstTokenOffset;
    hipdnn_flatbuffers_sdk::data_objects::DataType tokenIndex;
    hipdnn_flatbuffers_sdk::data_objects::DataType tokenKs;
    hipdnn_flatbuffers_sdk::data_objects::DataType output;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const MoeGroupedMatmulDataTypes& types)
{
    os << "MoeGroupedMatmul(token=" << types.token << ", weight=" << types.weight
       << ", firstTokenOffset=" << types.firstTokenOffset << ", tokenIndex=" << types.tokenIndex
       << ", tokenKs=" << types.tokenKs << ", output=" << types.output
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a forward MoE grouped matmul node. Throws std::invalid_argument when
/// the node is not one or a tensor it names is missing from the map.
inline MoeGroupedMatmulDataTypes
    moeGroupedMatmulDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                              const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_MoeGroupedMatmulAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("moeGroupedMatmulDataTypes: not a MoE grouped matmul node");
    }
    return {requiredTensorType(tensorMap, attributes->token_tensor_uid(), "token"),
            requiredTensorType(tensorMap, attributes->weight_tensor_uid(), "weight"),
            requiredTensorType(
                tensorMap, attributes->first_token_offset_tensor_uid(), "first_token_offset"),
            optionalTensorType(tensorMap, attributes->token_index_tensor_uid(), "token_index"),
            optionalTensorType(tensorMap, attributes->token_ks_tensor_uid(), "token_ks"),
            requiredTensorType(tensorMap, attributes->output_tensor_uid(), "output"),
            node.compute_data_type()};
}

/// Forward MoE grouped matmul: token, weight and output each FLOAT, HALF, BFLOAT16 or an fp8
/// type, in any combination, accumulated in the node's compute type (FLOAT, DOUBLE, HALF or
/// BFLOAT16). The routing tensors are not converted: first_token_offset is INT32 and each of
/// token_index and token_ks is INT32 or absent. Which of them a routing mode needs is the
/// routing contract (checkMoeGroupedMatmulRouting), not a data-type rule.
inline bool acceptsMoeGroupedMatmul(const MoeGroupedMatmulDataTypes& types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return isReferenceFloatStorageType(types.token) && isReferenceFloatStorageType(types.weight)
           && isReferenceFloatStorageType(types.output) && types.firstTokenOffset == DataType::INT32
           && (types.tokenIndex == DataType::UNSET || types.tokenIndex == DataType::INT32)
           && (types.tokenKs == DataType::UNSET || types.tokenKs == DataType::INT32)
           && isReferenceComputeType(types.compute);
}

// --- MoE grouped matmul, backward ---

/// The data types a backward MoE grouped matmul node carries, per tensor role.
struct MoeGroupedMatmulBwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType doutput;
    hipdnn_flatbuffers_sdk::data_objects::DataType token;
    hipdnn_flatbuffers_sdk::data_objects::DataType firstTokenOffset;
    hipdnn_flatbuffers_sdk::data_objects::DataType dweight;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const MoeGroupedMatmulBwdDataTypes& types)
{
    os << "MoeGroupedMatmulBwd(doutput=" << types.doutput << ", token=" << types.token
       << ", firstTokenOffset=" << types.firstTokenOffset << ", dweight=" << types.dweight
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a backward MoE grouped matmul node. Throws std::invalid_argument when
/// the node is not one or a tensor it names is missing from the map.
inline MoeGroupedMatmulBwdDataTypes
    moeGroupedMatmulBwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                 const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_MoeGroupedMatmulBwdAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument(
            "moeGroupedMatmulBwdDataTypes: not a MoE grouped matmul backward node");
    }
    return {requiredTensorType(tensorMap, attributes->doutput_tensor_uid(), "doutput"),
            requiredTensorType(tensorMap, attributes->token_tensor_uid(), "token"),
            requiredTensorType(
                tensorMap, attributes->first_token_offset_tensor_uid(), "first_token_offset"),
            requiredTensorType(tensorMap, attributes->dweight_tensor_uid(), "dweight"),
            node.compute_data_type()};
}

/// Backward MoE grouped matmul: doutput, token and dweight each FLOAT, HALF, BFLOAT16 or an fp8
/// type, in any combination, accumulated in the node's compute type (FLOAT, DOUBLE, HALF or
/// BFLOAT16); first_token_offset is INT32.
inline bool acceptsMoeGroupedMatmulBwd(const MoeGroupedMatmulBwdDataTypes& types)
{
    return isReferenceFloatStorageType(types.doutput) && isReferenceFloatStorageType(types.token)
           && isReferenceFloatStorageType(types.dweight)
           && types.firstTokenOffset == hipdnn_flatbuffers_sdk::data_objects::DataType::INT32
           && isReferenceComputeType(types.compute);
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
