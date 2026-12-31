// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceNotApplicableError.hpp>

// Run-time dispatch over the types the block-scale references implement. The lists are what
// CpuFpReferenceBlockScaleQuantize accepts (IS_VALID_IO_TYPE_V, IS_VALID_SCALE_TYPE_V,
// IS_VALID_COMPUTE_TYPE_V); which of them a node may use is the rule in
// reference_rules/BlockScaleRules.hpp, so a type the rule starts to accept needs no change here.
namespace hipdnn_test_sdk::detail
{

/// Calls `f(C{})` with float or double: the compute types the block-scale references implement.
/// Throws CpuReferenceNotApplicableError for any other type.
template <typename F>
void visitBlockScaleComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType type, F&& f)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FLOAT:
        f(float{});
        return;
    case DataType::DOUBLE:
        f(double{});
        return;
    default:
        throw utilities::CpuReferenceNotApplicableError(
            std::string("CPU block-scale reference cannot compute in data type ")
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}

/// Calls `f(T{})` with the native type of a quantize output: FLOAT, HALF, BFLOAT16, an fp8 type,
/// fp4 or fp6. Throws CpuReferenceNotApplicableError for any other type.
template <typename F>
void visitBlockScaleOutputType(hipdnn_flatbuffers_sdk::data_objects::DataType type, F&& f)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FLOAT:
        f(float{});
        return;
    case DataType::HALF:
        f(hipdnn_data_sdk::types::half{});
        return;
    case DataType::BFLOAT16:
        f(hipdnn_data_sdk::types::bfloat16{});
        return;
    case DataType::FP8_E4M3:
        f(hipdnn_data_sdk::types::fp8_e4m3{});
        return;
    case DataType::FP8_E5M2:
        f(hipdnn_data_sdk::types::fp8_e5m2{});
        return;
    case DataType::FP8_E4M3_FNUZ:
        f(hipdnn_data_sdk::types::fp8_e4m3_fnuz{});
        return;
    case DataType::FP8_E5M2_FNUZ:
        f(hipdnn_data_sdk::types::fp8_e5m2_fnuz{});
        return;
    case DataType::FP4_E2M1:
        f(hipdnn_data_sdk::types::fp4_e2m1{});
        return;
    case DataType::FP6_E2M3:
        f(hipdnn_data_sdk::types::fp6_e2m3{});
        return;
    case DataType::FP6_E3M2:
        f(hipdnn_data_sdk::types::fp6_e3m2{});
        return;
    default:
        throw utilities::CpuReferenceNotApplicableError(
            std::string("CPU block-scale quantize has no output conversion for data type ")
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}

/// Calls `f(T{})` with the native type of a quantize scale: float or the MX scale fp8_e8m0.
/// Throws CpuReferenceNotApplicableError for any other type.
template <typename F>
void visitBlockScaleScaleType(hipdnn_flatbuffers_sdk::data_objects::DataType type, F&& f)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FLOAT:
        f(float{});
        return;
    case DataType::FP8_E8M0:
        f(hipdnn_data_sdk::types::fp8_e8m0{});
        return;
    default:
        throw utilities::CpuReferenceNotApplicableError(
            std::string("CPU block-scale quantize has no scale conversion for data type ")
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}

} // namespace hipdnn_test_sdk::detail
