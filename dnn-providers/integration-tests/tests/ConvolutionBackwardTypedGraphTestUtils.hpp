// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Single-node convolution backward graphs whose operands and compute type are chosen
// independently, for the data-type parity and agreement tests. The shapes are small and fixed:
// a 2x2 kernel over a 4x4 input with stride 1 and no padding, so each output element sums at
// most nine products.

#include <algorithm>
#include <cstdint>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

namespace hipdnn_integration_tests::test_utils
{

/// Tensor uids of the graphs below.
struct ConvBwdTypedUids
{
    static constexpr int64_t DY = 1;
    static constexpr int64_t W = 2;
    static constexpr int64_t DX = 3;
};

struct ConvWrwTypedUids
{
    static constexpr int64_t X = 1;
    static constexpr int64_t DY = 2;
    static constexpr int64_t DW = 3;
};

/// Convolution backward data: dy (uid 1), w (uid 2) and dx (uid 3).
inline flatbuffers::FlatBufferBuilder
    createTypedConvBwdGraph(hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType wType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType dxType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType accumulatorType)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const std::vector<int64_t> dyDims = {1, 2, 3, 3};
    const std::vector<int64_t> dyStrides = {18, 9, 3, 1};
    const std::vector<int64_t> wDims = {2, 2, 2, 2};
    const std::vector<int64_t> wStrides = {8, 4, 2, 1};
    const std::vector<int64_t> dxDims = {1, 2, 4, 4};
    const std::vector<int64_t> dxStrides = {32, 16, 4, 1};
    const std::vector<int64_t> padding = {0, 0};
    const std::vector<int64_t> ones = {1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(
        builder, ConvBwdTypedUids::DY, "dy", dyType, &dyStrides, &dyDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, ConvBwdTypedUids::W, "w", wType, &wStrides, &wDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, ConvBwdTypedUids::DX, "dx", dxType, &dxStrides, &dxDims));
    const auto attributes = CreateConvolutionBwdAttributesDirect(builder,
                                                                 ConvBwdTypedUids::DY,
                                                                 ConvBwdTypedUids::W,
                                                                 ConvBwdTypedUids::DX,
                                                                 &padding,
                                                                 &padding,
                                                                 &ones,
                                                                 &ones,
                                                                 ConvMode::CROSS_CORRELATION);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_bwd",
                                     accumulatorType,
                                     NodeAttributes::ConvolutionBwdAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "conv_bwd_types", accumulatorType, dxType, dyType, &tensors, &nodes));
    return builder;
}

/// Convolution backward weights: x (uid 1), dy (uid 2) and dw (uid 3).
inline flatbuffers::FlatBufferBuilder
    createTypedConvWrwGraph(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType dyType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType dwType,
                            hipdnn_flatbuffers_sdk::data_objects::DataType accumulatorType)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    const std::vector<int64_t> xDims = {1, 2, 4, 4};
    const std::vector<int64_t> xStrides = {32, 16, 4, 1};
    const std::vector<int64_t> dyDims = {1, 2, 3, 3};
    const std::vector<int64_t> dyStrides = {18, 9, 3, 1};
    const std::vector<int64_t> dwDims = {2, 2, 2, 2};
    const std::vector<int64_t> dwStrides = {8, 4, 2, 1};
    const std::vector<int64_t> padding = {0, 0};
    const std::vector<int64_t> ones = {1, 1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, ConvWrwTypedUids::X, "x", xType, &xStrides, &xDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, ConvWrwTypedUids::DY, "dy", dyType, &dyStrides, &dyDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, ConvWrwTypedUids::DW, "dw", dwType, &dwStrides, &dwDims));
    const auto attributes = CreateConvolutionWrwAttributesDirect(builder,
                                                                 ConvWrwTypedUids::X,
                                                                 ConvWrwTypedUids::DY,
                                                                 ConvWrwTypedUids::DW,
                                                                 &padding,
                                                                 &padding,
                                                                 &ones,
                                                                 &ones,
                                                                 ConvMode::CROSS_CORRELATION);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_wrw",
                                     accumulatorType,
                                     NodeAttributes::ConvolutionWrwAttributes,
                                     attributes.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "conv_wrw_types", accumulatorType, dwType, xType, &tensors, &nodes));
    return builder;
}

/// How far the CPU and GPU results of the graphs above may differ, as `|cpu - gpu| <= atol +
/// rtol * |cpu|`. The two sum in different orders, so a FLOAT or DOUBLE compute type agrees to
/// rounding noise; HALF and BFLOAT16 compute round after every operation (the GPU may also fuse
/// the multiply and the add), so they differ by a few ulps of the compute type; and a result
/// that lands on the other side of a rounding boundary of a narrow output type differs by one
/// ulp of that type.
struct ConvAgreementTolerance
{
    double atol;
    double rtol;
};

inline ConvAgreementTolerance
    convAgreementTolerance(hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    if(outputType == DataType::DOUBLE && computeType == DataType::DOUBLE)
    {
        return ConvAgreementTolerance{1e-12, 1e-12};
    }

    ConvAgreementTolerance tolerance{1e-4, 1e-4};
    if(computeType == DataType::HALF)
    {
        tolerance.atol = 3e-2;
    }
    else if(computeType == DataType::BFLOAT16)
    {
        tolerance.atol = 0.25;
    }

    switch(outputType)
    {
    case DataType::HALF:
        tolerance.rtol = 2e-3;
        break;
    case DataType::BFLOAT16:
        tolerance.rtol = 1.5e-2;
        break;
    case DataType::FP8_E4M3:
    case DataType::FP8_E4M3_FNUZ:
        // One ulp is 2^-3 of the value, and the subnormal step is 2^-9.
        tolerance.rtol = 0.2;
        tolerance.atol = std::max(tolerance.atol, 4e-3);
        break;
    case DataType::FP8_E5M2:
    case DataType::FP8_E5M2_FNUZ:
        tolerance.rtol = 0.35;
        break;
    default:
        break;
    }
    return tolerance;
}

} // namespace hipdnn_integration_tests::test_utils
