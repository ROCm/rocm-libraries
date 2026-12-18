// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>

#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"

/**
 * @file JitkcConvEpilogueTestGraphs.hpp
 * @brief Fused forward convolution graphs (a ConvolutionFwd node, then a chain of pointwise nodes)
 *        for the jitkc convolution epilogue tests, field for field, so a refusal case changes
 *        exactly one field; and the chain's f64 reference.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;
using data_objects::PointwiseMode;
using jitkc_conv_test::ConvGraphSpec;
using jitkc_conv_test::ConvShape;
using jitkc_conv_test::TensorSpec;

/// One tensor beyond the convolution's x, w and y.
struct TensorEntry
{
    int64_t uid = 0;
    TensorSpec tensor;
    /// A compile-time constant (TensorAttributes.value), in the tensor's own data type.
    std::optional<float> value;
};

/// One node after the convolution, field for field.
struct NodeSpec
{
    /// false: a node with no attributes, which no epilogue serves.
    bool pointwise = true;
    PointwiseMode mode = PointwiseMode::RELU_FWD;
    int64_t in0 = 0;
    std::optional<int64_t> in1;
    std::optional<int64_t> in2;
    std::optional<int64_t> axis;
    int64_t out = 0;
    std::optional<float> lowerClip;
    std::optional<float> upperClip;
    std::optional<float> slope;
    std::optional<float> swishBeta;
    std::optional<float> eluAlpha;
    std::optional<float> softplusBeta;
    DataType compute = DataType::FLOAT;
};

struct FusedGraphSpec
{
    /// The convolution; its y is the chain's virtual head.
    ConvGraphSpec conv;
    std::vector<TensorEntry> tensors;
    std::vector<NodeSpec> nodes;
};

/// How a binary step's other input is supplied.
enum class OperandKind
{
    NONE,
    PER_CHANNEL, ///< device [1, K, 1, ...]
    PER_ELEMENT, ///< device, the output's dims (a z / residual add)
    DEVICE_SCALAR, ///< device [1, 1, 1, ...]
    CONSTANT, ///< a compile-time constant scalar
    RUNTIME, ///< a runtime pass-by-value scalar the caller supplies at execute
};

/// A step of a chain to build, in the convenient form.
struct Step
{
    PointwiseMode mode = PointwiseMode::RELU_FWD;
    OperandKind operand = OperandKind::NONE;
    DataType operandType = DataType::FLOAT;
    /// The running value enters as in_1 (the operand as in_0).
    bool operandFirst = false;
    /// PER_ELEMENT: lay the operand out channels-first even when the output is channels-last
    /// (or the reverse), so its strides differ from y's.
    bool otherLayout = false;
    /// CONSTANT and RUNTIME: the value.
    float value = 0.0F;
    std::optional<float> lowerClip;
    std::optional<float> upperClip;
    std::optional<float> slope;
    std::optional<float> swishBeta;
    std::optional<float> eluAlpha;
    std::optional<float> softplusBeta;
    DataType compute = DataType::FLOAT;
};

inline Step binary(PointwiseMode mode, OperandKind operand, DataType type = DataType::FLOAT)
{
    Step step;
    step.mode = mode;
    step.operand = operand;
    step.operandType = type;
    return step;
}

inline Step bias(DataType type = DataType::FLOAT)
{
    return binary(PointwiseMode::ADD, OperandKind::PER_CHANNEL, type);
}

inline Step scale(DataType type = DataType::FLOAT)
{
    return binary(PointwiseMode::MUL, OperandKind::PER_CHANNEL, type);
}

inline Step residual(DataType type = DataType::FLOAT)
{
    return binary(PointwiseMode::ADD, OperandKind::PER_ELEMENT, type);
}

inline Step unary(PointwiseMode mode)
{
    Step step;
    step.mode = mode;
    return step;
}

inline Step relu(std::optional<float> lower = std::nullopt,
                 std::optional<float> upper = std::nullopt,
                 std::optional<float> slope = std::nullopt)
{
    Step step;
    step.mode = PointwiseMode::RELU_FWD;
    step.lowerClip = lower;
    step.upperClip = upper;
    step.slope = slope;
    return step;
}

/// Uids: the conv's y is jitkc_conv_test::Y_UID; step i writes OUT_UID + i, reads OPERAND_UID + i.
inline constexpr int64_t OUT_UID = 100;
inline constexpr int64_t OPERAND_UID = 200;

/// The uid the chain of @p steps writes.
inline int64_t outputUid(size_t steps)
{
    return OUT_UID + static_cast<int64_t>(steps) - 1;
}

/// The operand uid of step @p i.
inline int64_t operandUid(size_t i)
{
    return OPERAND_UID + static_cast<int64_t>(i);
}

/// A consistent fused graph: the forward convolution of @p shape, its y virtual of
/// @p intermediate type, then @p steps; every intermediate virtual, the last output real.
inline FusedGraphSpec fusedSpecFor(const ConvShape& shape,
                                   const std::vector<Step>& steps,
                                   DataType intermediate = DataType::FLOAT)
{
    FusedGraphSpec spec;
    spec.conv = jitkc_conv_test::specFor(shape, jitkc_conv::ConvDirection::FORWARD);
    const TensorSpec output = spec.conv.y;
    spec.conv.y.isVirtual = true;
    spec.conv.y.dataType = intermediate;

    int64_t current = spec.conv.yUid;
    for(size_t i = 0; i < steps.size(); ++i)
    {
        const auto& step = steps[i];
        NodeSpec node;
        node.mode = step.mode;
        node.lowerClip = step.lowerClip;
        node.upperClip = step.upperClip;
        node.slope = step.slope;
        node.swishBeta = step.swishBeta;
        node.eluAlpha = step.eluAlpha;
        node.softplusBeta = step.softplusBeta;
        node.compute = step.compute;
        node.in0 = current;
        if(step.operand != OperandKind::NONE)
        {
            TensorEntry entry;
            entry.uid = operandUid(i);
            entry.tensor.dataType = step.operandType;
            if(step.operand == OperandKind::PER_ELEMENT)
            {
                entry.tensor.dims = output.dims;
                entry.tensor.strides = jitkc_conv_test::packedStrides(
                    output.dims, step.otherLayout ? !shape.channelsLast : shape.channelsLast);
            }
            else
            {
                entry.tensor.dims.assign(output.dims.size(), 1);
                if(step.operand == OperandKind::PER_CHANNEL)
                {
                    entry.tensor.dims[1] = shape.k;
                }
                entry.tensor.strides
                    = jitkc_conv_test::packedStrides(entry.tensor.dims, shape.channelsLast);
            }
            if(step.operand == OperandKind::CONSTANT)
            {
                entry.value = step.value;
            }
            if(step.operand == OperandKind::RUNTIME)
            {
                entry.tensor.runtimePassByValue = true;
            }
            spec.tensors.push_back(entry);
            node.in0 = step.operandFirst ? entry.uid : current;
            node.in1 = step.operandFirst ? current : entry.uid;
        }
        node.out = OUT_UID + static_cast<int64_t>(i);
        TensorEntry out;
        out.uid = node.out;
        out.tensor = output;
        if(i + 1 < steps.size())
        {
            out.tensor.isVirtual = true;
            out.tensor.dataType = intermediate;
        }
        spec.tensors.push_back(out);
        spec.nodes.push_back(node);
        current = node.out;
    }
    return spec;
}

/// The entry of @p uid in @p spec, for a refusal case to change one field.
inline TensorEntry& entryOf(FusedGraphSpec& spec, int64_t uid)
{
    for(auto& entry : spec.tensors)
    {
        if(entry.uid == uid)
        {
            return entry;
        }
    }
    throw std::out_of_range("no tensor " + std::to_string(uid));
}

inline ::flatbuffers::Offset<data_objects::TensorAttributes>
    serializeEntry(flatbuffers::FlatBufferBuilder& builder, const TensorEntry& entry)
{
    const auto& t = entry.tensor;
    auto valueType = data_objects::TensorValue::NONE;
    ::flatbuffers::Offset<void> value = 0;
    if(entry.value.has_value())
    {
        switch(t.dataType)
        {
        case DataType::HALF:
            valueType = data_objects::TensorValue::Float16Value;
            value = builder.CreateStruct(data_objects::Float16Value(*entry.value)).Union();
            break;
        case DataType::BFLOAT16:
            valueType = data_objects::TensorValue::BFloat16Value;
            value = builder.CreateStruct(data_objects::BFloat16Value(*entry.value)).Union();
            break;
        case DataType::DOUBLE:
            valueType = data_objects::TensorValue::Float64Value;
            value = builder
                        .CreateStruct(data_objects::Float64Value(static_cast<double>(*entry.value)))
                        .Union();
            break;
        default:
            valueType = data_objects::TensorValue::Float32Value;
            value = builder.CreateStruct(data_objects::Float32Value(*entry.value)).Union();
            break;
        }
    }
    return data_objects::CreateTensorAttributesDirect(builder,
                                                      entry.uid,
                                                      nullptr,
                                                      t.dataType,
                                                      &t.strides,
                                                      &t.dims,
                                                      t.isVirtual,
                                                      valueType,
                                                      value,
                                                      t.runtimePassByValue,
                                                      t.raggedOffsetUid,
                                                      t.alignment,
                                                      t.raggedOffsetMultiplier);
}

template <typename T>
::flatbuffers::Optional<T> fbOptional(const std::optional<T>& value)
{
    return value.has_value() ? ::flatbuffers::Optional<T>(value.value_or(T{}))
                             : ::flatbuffers::nullopt;
}

/// The graph of @p spec. With @p convLast the convolution node comes after the pointwise nodes in
/// the node list (the chain is still read from the convolution's y).
inline flatbuffers::FlatBufferBuilder buildFusedGraph(const FusedGraphSpec& spec,
                                                      bool convLast = false)
{
    flatbuffers::FlatBufferBuilder builder;
    const auto& conv = spec.conv;
    std::vector<::flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(jitkc_conv_test::serializeTensor(builder, conv.xUid, conv.x));
    tensors.push_back(jitkc_conv_test::serializeTensor(builder, conv.wUid, conv.w));
    tensors.push_back(jitkc_conv_test::serializeTensor(builder, conv.yUid, conv.y));
    for(const auto& entry : spec.tensors)
    {
        tensors.push_back(serializeEntry(builder, entry));
    }

    std::vector<::flatbuffers::Offset<data_objects::Node>> nodes;
    const auto convAttributes
        = data_objects::CreateConvolutionFwdAttributesDirect(builder,
                                                             conv.xUid,
                                                             conv.wUid,
                                                             conv.yUid,
                                                             &conv.prePadding,
                                                             &conv.postPadding,
                                                             &conv.stride,
                                                             &conv.dilation,
                                                             conv.mode)
              .Union();
    const auto convNode
        = data_objects::CreateNodeDirect(builder,
                                         "conv",
                                         conv.computeType,
                                         data_objects::NodeAttributes::ConvolutionFwdAttributes,
                                         convAttributes);
    if(!convLast)
    {
        nodes.push_back(convNode);
    }
    for(const auto& node : spec.nodes)
    {
        if(!node.pointwise)
        {
            nodes.push_back(data_objects::CreateNodeDirect(
                builder, "other", node.compute, data_objects::NodeAttributes::NONE, 0));
            continue;
        }
        const auto attributes
            = data_objects::CreatePointwiseAttributes(builder,
                                                      node.mode,
                                                      fbOptional(node.lowerClip),
                                                      fbOptional(node.upperClip),
                                                      fbOptional(node.slope),
                                                      fbOptional(node.axis),
                                                      node.in0,
                                                      fbOptional(node.in1),
                                                      fbOptional(node.in2),
                                                      node.out,
                                                      fbOptional(node.swishBeta),
                                                      fbOptional(node.eluAlpha),
                                                      fbOptional(node.softplusBeta))
                  .Union();
        nodes.push_back(
            data_objects::CreateNodeDirect(builder,
                                           "pointwise",
                                           node.compute,
                                           data_objects::NodeAttributes::PointwiseAttributes,
                                           attributes));
    }
    if(convLast)
    {
        nodes.push_back(convNode);
    }

    builder.Finish(data_objects::CreateGraphDirect(builder,
                                                   "jitkc_conv_epilogue_test",
                                                   data_objects::DataType::UNSET,
                                                   data_objects::DataType::UNSET,
                                                   data_objects::DataType::UNSET,
                                                   &tensors,
                                                   &nodes,
                                                   ::flatbuffers::nullopt,
                                                   conv.overrideShapeEnabled));
    return builder;
}

/// @p value widened, or @p fallback when unset.
inline double valueOr(const std::optional<float>& value, double fallback)
{
    return value.has_value() ? static_cast<double>(*value) : fallback;
}

/// One step on the running value @p v, with @p input the other input of a binary step (the
/// operand element, or the value), in f64.
inline double applyStep(const Step& step, double v, double input)
{
    const double a = step.operandFirst ? input : v;
    const double b = step.operandFirst ? v : input;
    switch(step.mode)
    {
    case PointwiseMode::ADD:
        return a + b;
    case PointwiseMode::SUB:
        return a - b;
    case PointwiseMode::MUL:
        return a * b;
    case PointwiseMode::DIV:
        return a / b;
    case PointwiseMode::MIN_OP:
        return std::min(a, b);
    case PointwiseMode::MAX_OP:
        return std::max(a, b);
    case PointwiseMode::RELU_FWD:
    {
        const double lo = valueOr(step.lowerClip, 0.0);
        const double hi = valueOr(step.upperClip, std::numeric_limits<double>::infinity());
        const double slope = valueOr(step.slope, 0.0);
        if(v <= lo)
        {
            return slope * (v - lo) + lo;
        }
        return v >= hi ? hi : v;
    }
    case PointwiseMode::SIGMOID_FWD:
        return 1.0 / (1.0 + std::exp(-v));
    case PointwiseMode::TANH_FWD:
        return std::tanh(v);
    case PointwiseMode::GELU_FWD:
        return 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
    case PointwiseMode::GELU_APPROX_TANH_FWD:
        return 0.5 * v
               * (1.0
                  + std::tanh(0.7978845608028654 /* sqrt(2 / pi) */ * (v + 0.044715 * v * v * v)));
    case PointwiseMode::SWISH_FWD:
    {
        const double beta = valueOr(step.swishBeta, 1.0);
        return v / (1.0 + std::exp(-beta * v));
    }
    case PointwiseMode::ELU_FWD:
    {
        const double alpha = valueOr(step.eluAlpha, 1.0);
        return v > 0.0 ? v : alpha * (std::exp(v) - 1.0);
    }
    case PointwiseMode::SOFTPLUS_FWD:
    {
        const double beta = valueOr(step.softplusBeta, 1.0);
        return std::log1p(std::exp(beta * v)) / beta;
    }
    case PointwiseMode::ABS:
        return std::fabs(v);
    case PointwiseMode::NEG:
        return -v;
    case PointwiseMode::IDENTITY:
        return v;
    default:
        throw std::invalid_argument("applyStep: mode not modelled");
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
