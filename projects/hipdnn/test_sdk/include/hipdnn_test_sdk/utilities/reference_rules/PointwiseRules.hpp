// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/PointwiseValidation.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

/// The data types a pointwise node carries, per tensor role. in1 is UNSET for a unary mode and in2
/// for a unary or binary mode; the BINARY_SELECT mask is in2.
struct PointwiseDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType in0;
    hipdnn_flatbuffers_sdk::data_objects::DataType in1;
    hipdnn_flatbuffers_sdk::data_objects::DataType in2;
    hipdnn_flatbuffers_sdk::data_objects::DataType out;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const PointwiseDataTypes& types)
{
    os << "Pointwise(in0=" << types.in0 << ", in1=" << types.in1 << ", in2=" << types.in2
       << ", out=" << types.out << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a pointwise node. Throws std::invalid_argument when the node is not a
/// pointwise node or a tensor the node names is missing from the map. in1 and in2 are UNSET when
/// the node does not name them. Pointwise has no type defaults, so there is no resolve step.
inline PointwiseDataTypes pointwiseDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                             const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_PointwiseAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("pointwiseDataTypes: not a pointwise node");
    }
    return {requiredTensorType(tensorMap, attributes->in_0_tensor_uid(), "in0"),
            optionalTensorType(tensorMap, attributes->in_1_tensor_uid(), "in1"),
            optionalTensorType(tensorMap, attributes->in_2_tensor_uid(), "in2"),
            requiredTensorType(tensorMap, attributes->out_0_tensor_uid(), "out"),
            node.compute_data_type()};
}

/// How many tensor inputs a mode takes (0 gen index, 1 unary, 2 binary, 3 ternary), -1 for a mode no reference
/// implements.
inline int pointwiseArity(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode)
{
    if(hipdnn_flatbuffers_sdk::utilities::isImplementedGenIndexPointwiseMode(mode))
    {
        return 0;
    }
    if(hipdnn_flatbuffers_sdk::utilities::isImplementedUnaryPointwiseMode(mode))
    {
        return 1;
    }
    if(hipdnn_flatbuffers_sdk::utilities::isImplementedBinaryPointwiseMode(mode))
    {
        return 2;
    }
    if(hipdnn_flatbuffers_sdk::utilities::isImplementedTernaryPointwiseMode(mode))
    {
        return 3;
    }
    return -1;
}

/// The modes group by how their data types relate, which is what a rule and a reference plan
/// dispatch on.
enum class PointwiseModeClass
{
    /// Floating-point math in the compute type: the unary and binary modes below.
    ARITHMETIC,
    /// CMP_*: two inputs of one family, a BOOLEAN output.
    COMPARISON,
    /// LOGICAL_AND, LOGICAL_OR, LOGICAL_NOT: BOOLEAN throughout, no compute step.
    LOGICAL,
    /// GEN_INDEX: an INT32 tensor of each element's index along an axis of the output.
    GEN_INDEX,
    /// BINARY_SELECT: output = mask ? in0 : in1, no compute step.
    SELECT,
    /// Not a mode the references implement.
    UNSUPPORTED,
};

inline PointwiseModeClass
    pointwiseModeClass(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    switch(mode)
    {
    case PointwiseMode::CMP_EQ:
    case PointwiseMode::CMP_GE:
    case PointwiseMode::CMP_GT:
    case PointwiseMode::CMP_LE:
    case PointwiseMode::CMP_LT:
    case PointwiseMode::CMP_NEQ:
        return PointwiseModeClass::COMPARISON;
    case PointwiseMode::LOGICAL_AND:
    case PointwiseMode::LOGICAL_NOT:
    case PointwiseMode::LOGICAL_OR:
        return PointwiseModeClass::LOGICAL;
    case PointwiseMode::GEN_INDEX:
        return PointwiseModeClass::GEN_INDEX;
    case PointwiseMode::BINARY_SELECT:
        return PointwiseModeClass::SELECT;
    default:
        return pointwiseArity(mode) > 0 ? PointwiseModeClass::ARITHMETIC
                                        : PointwiseModeClass::UNSUPPORTED;
    }
}

/// FLOAT, HALF, BFLOAT16, an fp8 type, or DOUBLE: the floating-point storage types of pointwise
/// operands. (Unlike the other operations, pointwise has always taken DOUBLE tensors.)
constexpr bool isPointwiseFloatStorageType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return isReferenceFloatStorageType(type)
           || type == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE;
}

/// The modes that take INT32 tensors, computed in FLOAT or DOUBLE: ReLU, the arithmetic modes and
/// the extrema. ABS and NEG are not here because their result overflows int32 for INT32_MIN; the
/// rest have no integer meaning. (Comparisons and BINARY_SELECT take INT32 under their own rules.)
inline bool isInt32ArithmeticMode(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    return mode == PointwiseMode::RELU_FWD || mode == PointwiseMode::ADD
           || mode == PointwiseMode::SUB || mode == PointwiseMode::MUL
           || mode == PointwiseMode::MAX_OP || mode == PointwiseMode::MIN_OP;
}

/// Whether an ARITHMETIC mode may compute in HALF or BFLOAT16. Every binary mode may. The GPU
/// kernels only have _Float16 / __bf16 overloads of fabs, exp and tanh (GpuRefTypes.h): any other
/// unary mode (erf, log, sqrt, rsqrt, sin, tan, ceil, floor, gelu, ...) does not compile for a
/// 16-bit compute type there, so those unary modes compute in FLOAT or DOUBLE only. The CPU
/// computes them in any compute type.
inline bool acceptsNarrowCompute(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    switch(mode)
    {
    case PointwiseMode::IDENTITY:
    case PointwiseMode::ABS:
    case PointwiseMode::NEG:
    case PointwiseMode::RELU_FWD:
    case PointwiseMode::SIGMOID_FWD:
    case PointwiseMode::TANH_FWD:
    case PointwiseMode::SWISH_FWD:
    case PointwiseMode::EXP:
    case PointwiseMode::RECIPROCAL:
    case PointwiseMode::GELU_APPROX_TANH_FWD:
    case PointwiseMode::ELU_FWD:
    case PointwiseMode::SOFTPLUS_FWD:
        return true;
    default:
        return pointwiseArity(mode) == 2;
    }
}

/// Pointwise. The data-type families, by mode class:
///
///  - ARITHMETIC: every tensor (in0, and in1 for a binary mode, and out) a floating-point storage
///    type (FLOAT, DOUBLE, HALF, BFLOAT16 or fp8), in any combination, computed in FLOAT or
///    DOUBLE; HALF or BFLOAT16 compute for the modes acceptsNarrowCompute() names. Or, for the
///    modes isInt32ArithmeticMode() names, all tensors INT32 computed in FLOAT or DOUBLE.
///  - COMPARISON: two inputs of floating-point storage, in any combination, computed in any
///    reference compute type, or two INT32 inputs (compared exactly as integers; FLOAT or DOUBLE
///    compute stands in); the output is BOOLEAN.
///  - LOGICAL: BOOLEAN in, BOOLEAN out. The values are not converted, but the node still needs
///    one of the four reference compute types.
///  - GEN_INDEX: an INT32 output and an input that is floating-point, INT32 or UNSET (the
///    frontend's placeholder has no data type; it is not read), with a reference compute type or
///    INT32 (not used by the computation).
///  - SELECT: in0, in1 and out one type (floating-point storage, INT32 or BOOLEAN), a BOOLEAN
///    mask, with one of the four reference compute types (not used by the computation).
///
/// Which modes a reference implements is not a data-type question and stays in each executor's
/// builder (the GPU has no kernel for 16 of them).
inline bool acceptsPointwise(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode,
                             const PointwiseDataTypes& types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

    switch(pointwiseModeClass(mode))
    {
    case PointwiseModeClass::ARITHMETIC:
    {
        const bool binary = pointwiseArity(mode) == 2;
        if(isPointwiseFloatStorageType(types.in0)
           && (!binary || isPointwiseFloatStorageType(types.in1))
           && isPointwiseFloatStorageType(types.out))
        {
            return isWideComputeType(types.compute)
                   || (isReferenceComputeType(types.compute) && acceptsNarrowCompute(mode));
        }
        return isInt32ArithmeticMode(mode) && types.in0 == DataType::INT32
               && (!binary || types.in1 == DataType::INT32) && types.out == DataType::INT32
               && isWideComputeType(types.compute);
    }
    case PointwiseModeClass::COMPARISON:
        if(types.out != DataType::BOOLEAN)
        {
            return false;
        }
        if(types.in0 == DataType::INT32 && types.in1 == DataType::INT32)
        {
            return isWideComputeType(types.compute);
        }
        return isPointwiseFloatStorageType(types.in0) && isPointwiseFloatStorageType(types.in1)
               && isReferenceComputeType(types.compute);
    case PointwiseModeClass::LOGICAL:
        return types.in0 == DataType::BOOLEAN
               && (mode == PointwiseMode::LOGICAL_NOT || types.in1 == DataType::BOOLEAN)
               && types.out == DataType::BOOLEAN && isReferenceComputeType(types.compute);
    case PointwiseModeClass::GEN_INDEX:
        return (isPointwiseFloatStorageType(types.in0) || types.in0 == DataType::INT32
                || types.in0 == DataType::UNSET)
               && types.out == DataType::INT32
               && (isReferenceComputeType(types.compute) || types.compute == DataType::INT32);
    case PointwiseModeClass::SELECT:
        return (isPointwiseFloatStorageType(types.out) || types.out == DataType::INT32
                || types.out == DataType::BOOLEAN)
               && types.in0 == types.out && types.in1 == types.out && types.in2 == DataType::BOOLEAN
               && isReferenceComputeType(types.compute);
    case PointwiseModeClass::UNSUPPORTED:
    default:
        break;
    }
    return false;
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
