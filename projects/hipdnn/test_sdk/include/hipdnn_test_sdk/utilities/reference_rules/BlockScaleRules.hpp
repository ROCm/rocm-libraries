// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

namespace hipdnn_test_sdk::utilities::reference_rules
{

/// The OCP microscaling (MX) narrow storage types: fp4 and the two fp6 formats. Unlike fp8 they
/// have no scale-free use, so they always pair with the MX scale type FP8_E8M0.
constexpr bool isMxNarrowStorageType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FP4_E2M1 || type == DataType::FP6_E2M3 || type == DataType::FP6_E3M2;
}

/// A storage type block-scale operations carry: FLOAT, HALF, BFLOAT16, an fp8 type, fp4 or fp6.
constexpr bool isBlockScaleStorageType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return isReferenceFloatStorageType(type) || isMxNarrowStorageType(type);
}

/// The scale types a block-scale operation reads or writes.
constexpr bool isBlockScaleScaleType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FLOAT || type == DataType::FP8_E8M0;
}

/// Which scale type a block-scaled value type takes. The operand is the `y` of a quantize or the
/// `x` of a dequantize. FLOAT, HALF and BFLOAT16 take a FLOAT scale; fp8 takes FLOAT or the MX
/// scale FP8_E8M0; fp4 and fp6 take FP8_E8M0.
constexpr bool acceptsBlockScaleScaleFor(hipdnn_flatbuffers_sdk::data_objects::DataType blockType,
                                         hipdnn_flatbuffers_sdk::data_objects::DataType scaleType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(!isBlockScaleScaleType(scaleType))
    {
        return false;
    }
    if(isFloatStorageType(blockType))
    {
        return scaleType == DataType::FLOAT;
    }
    if(isFp8StorageType(blockType))
    {
        return true;
    }
    return isMxNarrowStorageType(blockType) && scaleType == DataType::FP8_E8M0;
}

/// The compute types of block-scale operations. Both references run the arithmetic in FLOAT.
/// DOUBLE is implemented by the CPU reference but not enabled: the GPU kernels'
/// max/min/nearbyint/exp2 calls are not verified for double, and for HALF and BFLOAT16 they are
/// ambiguous overloads. Enabling a compute type is a change here once a device run shows the
/// GPU kernels compile and agree.
constexpr bool isBlockScaleComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return type == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
}

/// The data types a block-scale quantize node carries, per tensor role.
struct BlockScaleQuantizeDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const BlockScaleQuantizeDataTypes& types)
{
    os << "BlockScaleQuantize(x=" << types.x << ", y=" << types.y << ", scale=" << types.scale
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a block-scale quantize node. Throws std::invalid_argument when the
/// node is not a block-scale quantize node or a tensor is missing from the map.
inline BlockScaleQuantizeDataTypes
    blockScaleQuantizeDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_BlockScaleQuantizeAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("blockScaleQuantizeDataTypes: not a block-scale quantize node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            node.compute_data_type()};
}

/// Block-scale quantize: `x` FLOAT, HALF or BFLOAT16; `y` FLOAT, HALF, BFLOAT16, an fp8 type, fp4
/// or fp6; the scale as acceptsBlockScaleScaleFor allows for `y`; compute FLOAT. The scale
/// is the block's largest magnitude over y's largest finite value, rounded up in the scale type,
/// so a scale type that cannot span that ratio (E8M0 for a FLOAT `y`) is not accepted.
inline bool acceptsBlockScaleQuantize(const BlockScaleQuantizeDataTypes& types)
{
    return isFloatStorageType(types.x) && isBlockScaleStorageType(types.y)
           && acceptsBlockScaleScaleFor(types.y, types.scale)
           && isBlockScaleComputeType(types.compute);
}

/// The data types a block-scale dequantize node carries, per tensor role.
struct BlockScaleDequantizeDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType x;
    hipdnn_flatbuffers_sdk::data_objects::DataType scale;
    hipdnn_flatbuffers_sdk::data_objects::DataType y;
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
};

inline std::ostream& operator<<(std::ostream& os, const BlockScaleDequantizeDataTypes& types)
{
    os << "BlockScaleDequantize(x=" << types.x << ", scale=" << types.scale << ", y=" << types.y
       << ", compute=" << types.compute << ")";
    return os;
}

/// Reads the data types of a block-scale dequantize node. Throws std::invalid_argument when the
/// node is not a block-scale dequantize node or a tensor is missing from the map.
inline BlockScaleDequantizeDataTypes
    blockScaleDequantizeDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                  const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_BlockScaleDequantizeAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument(
            "blockScaleDequantizeDataTypes: not a block-scale dequantize node");
    }
    return {requiredTensorType(tensorMap, attributes->x_tensor_uid(), "x"),
            requiredTensorType(tensorMap, attributes->scale_tensor_uid(), "scale"),
            requiredTensorType(tensorMap, attributes->y_tensor_uid(), "y"),
            node.compute_data_type()};
}

/// Block-scale dequantize: `x` FLOAT, HALF, BFLOAT16, an fp8 type, fp4 or fp6; the scale as
/// acceptsBlockScaleScaleFor allows for `x`; `y` FLOAT, HALF or BFLOAT16; compute FLOAT.
inline bool acceptsBlockScaleDequantize(const BlockScaleDequantizeDataTypes& types)
{
    return isBlockScaleStorageType(types.x) && acceptsBlockScaleScaleFor(types.x, types.scale)
           && isFloatStorageType(types.y) && isBlockScaleComputeType(types.compute);
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
