// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>

// Data-type legality rules shared by the CPU and GPU reference executors.
//
// A reference executor decides whether it accepts a node's data types by asking the rule for the
// node's operation, instead of looking the exact data-type tuple up in a hand-written list. Each
// operation has one header in this directory with:
//
//   struct <Op>DataTypes             the type of every tensor role and the compute type; an
//                                    optional tensor the node does not carry is UNSET
//   <op>DataTypes(node, tensorMap)   reads them; throws std::invalid_argument for a missing
//                                    required tensor or a node of another operation
//   resolve<Op>DataTypes(types)      (when the op has defaults) fills the type an absent tensor
//                                    takes, e.g. LayerNorm statistics default to scale's type; both
//                                    executors run with the resolved types
//   accepts<Op>(types)               the rule: which combinations both references compute
//
// Both executors convert each storage type to the compute type at load and back at store, so a
// rule names type families per role, not tuples. Enabling a data type for an op is a change to
// that op's rule; a data type no op has used before also needs the shared conversion layers
// (CPU ComputeTypeTensor.hpp, GPU HipRtcTypeName.hpp and the kernels' GpuRefTypes.h).
namespace hipdnn_test_sdk::utilities::reference_rules
{

using TensorAttributeMap
    = std::unordered_map<int64_t, const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>;

/// The data type of a required tensor. Throws std::invalid_argument when the tensor is missing.
inline hipdnn_flatbuffers_sdk::data_objects::DataType
    requiredTensorType(const TensorAttributeMap& tensorMap, int64_t uid, const char* role)
{
    const auto it = tensorMap.find(uid);
    if(it == tensorMap.end() || it->second == nullptr)
    {
        throw std::invalid_argument(std::string("reference rule: tensor ") + role + " ("
                                    + std::to_string(uid) + ") is not in the graph");
    }
    return it->second->data_type();
}

/// The data type of an optional tensor: UNSET when the node does not name it. Throws
/// std::invalid_argument when the node names a tensor that is missing from the graph.
inline hipdnn_flatbuffers_sdk::data_objects::DataType optionalTensorType(
    const TensorAttributeMap& tensorMap, std::optional<int64_t> uid, const char* role)
{
    if(!uid.has_value())
    {
        return hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET;
    }
    return requiredTensorType(tensorMap, *uid, role);
}

/// The 16-bit and wider floating-point storage types.
constexpr bool isFloatStorageType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FLOAT || type == DataType::HALF || type == DataType::BFLOAT16;
}

/// The fp8 storage types (OCP and FNUZ). Both references load them exactly and store with the
/// same encoder: round to nearest even, saturating; the CPU and GPU encoders are bit-exact.
constexpr bool isFp8StorageType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FP8_E4M3 || type == DataType::FP8_E5M2
           || type == DataType::FP8_E4M3_FNUZ || type == DataType::FP8_E5M2_FNUZ;
}

/// FLOAT, HALF, BFLOAT16 or an fp8 type.
constexpr bool isReferenceFloatStorageType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return isFloatStorageType(type) || isFp8StorageType(type);
}

/// The compute types both references implement for ops whose arithmetic follows the node's
/// compute type: FLOAT and DOUBLE, and HALF and BFLOAT16 (the CPU rounds after every operation;
/// the GPU uses native _Float16 / __bf16 arithmetic; the two agree within tolerance).
constexpr bool isReferenceComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FLOAT || type == DataType::DOUBLE || type == DataType::HALF
           || type == DataType::BFLOAT16;
}

/// FLOAT or DOUBLE compute.
constexpr bool isWideComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FLOAT || type == DataType::DOUBLE;
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
