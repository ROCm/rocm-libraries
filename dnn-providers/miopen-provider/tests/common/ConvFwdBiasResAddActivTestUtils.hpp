// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>

namespace test_common
{
struct TensorSpec
{
    int64_t uid{0};
    std::string name;
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType{
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF};
    std::vector<int64_t> dims;
    std::optional<std::vector<int64_t>> strides;
    bool isVirtual{false};
    bool nullDims{false};
    bool nullStrides{false};
    bool passByValue{false};
    std::optional<int64_t> raggedOffsetUid;

    TensorSpec(int64_t tensorUid,
               std::string tensorName,
               hipdnn_flatbuffers_sdk::data_objects::DataType tensorDataType,
               std::vector<int64_t> tensorDims,
               std::optional<std::vector<int64_t>> tensorStrides = std::nullopt,
               bool tensorIsVirtual = false)
        : uid(tensorUid)
        , name(std::move(tensorName))
        , dataType(tensorDataType)
        , dims(std::move(tensorDims))
        , strides(std::move(tensorStrides))
        , isVirtual(tensorIsVirtual)
    {
    }
};

struct ConvFwdBiasResAddActivGraphSpec
{
    static constexpr int64_t X_UID = 1;
    static constexpr int64_t W_UID = 2;
    static constexpr int64_t CONV_Y_UID = 3;
    static constexpr int64_t Z_UID = 4;
    static constexpr int64_t BIAS_UID = 5;
    static constexpr int64_t T1_UID = 6;
    static constexpr int64_t T2_UID = 7;
    static constexpr int64_t Y_UID = 8;

    TensorSpec x{X_UID, "x", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, {1, 4, 2, 2, 2}};
    TensorSpec w{W_UID, "w", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, {4, 4, 1, 1, 1}};
    TensorSpec convY{CONV_Y_UID,
                     "conv_y",
                     hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                     {1, 4, 2, 2, 2},
                     std::nullopt,
                     true};
    TensorSpec z{Z_UID, "z", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, {1, 4, 2, 2, 2}};
    TensorSpec bias{
        BIAS_UID, "bias", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, {1, 4, 1, 1, 1}};
    TensorSpec t1{T1_UID,
                  "t1",
                  hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                  {1, 4, 2, 2, 2},
                  std::nullopt,
                  true};
    TensorSpec t2{T2_UID,
                  "t2",
                  hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                  {1, 4, 2, 2, 2},
                  std::nullopt,
                  true};
    TensorSpec y{Y_UID, "y", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF, {1, 4, 2, 2, 2}};

    // Convolution attributes
    std::vector<int64_t> prePadding{0, 0, 0};
    std::vector<int64_t> postPadding{0, 0, 0};
    std::vector<int64_t> stride{1, 1, 1};
    std::vector<int64_t> dilation{1, 1, 1};
    hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode{
        hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION};

    // ADD ordering & operand slots
    bool biasFirst{false}; // false: Conv -> ADD(z) -> ADD(bias) -> ReLU; true: bias then z
    bool add1PrevIn1{false}; // false: in_0 = convY, in_1 = ext1; true: swapped
    bool add2PrevIn1{false}; // false: in_0 = t1, in_1 = ext2; true: swapped

    // Optional edge overrides for negative tests
    std::optional<int64_t> add1In0Override;
    std::optional<int64_t> add1In1Override;
    bool add1OmitIn1{false};
    std::optional<int64_t> add1In2;

    std::optional<int64_t> add2In0Override;
    std::optional<int64_t> add2In1Override;
    bool add2OmitIn1{false};
    std::optional<int64_t> add2In2;

    std::optional<int64_t> activIn0Override;
    std::optional<int64_t> activIn1;
    std::optional<int64_t> activIn2;

    // Ops & compute types
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode add1Op{
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD};
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode add2Op{
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD};
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode activOp{
        hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD};

    hipdnn_flatbuffers_sdk::data_objects::DataType convComputeType{
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT};
    hipdnn_flatbuffers_sdk::data_objects::DataType add1ComputeType{
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT};
    hipdnn_flatbuffers_sdk::data_objects::DataType add2ComputeType{
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT};
    hipdnn_flatbuffers_sdk::data_objects::DataType activComputeType{
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT};

    // Activation params
    std::optional<float> reluLowerClip;
    std::optional<float> reluUpperClip;
    std::optional<float> reluLowerClipSlope;
    std::optional<float> swishBeta;
    std::optional<float> eluAlpha;
    std::optional<float> softplusBeta;

    // Graph-level flags
    bool overrideShapeEnabled{false};

    void setIoDataType(hipdnn_flatbuffers_sdk::data_objects::DataType dt)
    {
        x.dataType = dt;
        w.dataType = dt;
        z.dataType = dt;
        bias.dataType = dt;
        y.dataType = dt;
    }
};

inline flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>
    buildTensorAttr(flatbuffers::FlatBufferBuilder& builder, const TensorSpec& spec)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    std::vector<int64_t> resolvedStrides;
    if(!spec.nullStrides)
    {
        if(spec.strides.has_value())
        {
            resolvedStrides = *spec.strides;
        }
        else if(!spec.dims.empty())
        {
            resolvedStrides = hipdnn_data_sdk::utilities::generateStrides(
                spec.dims, hipdnn_data_sdk::utilities::strideOrderNhwc(spec.dims.size()));
        }
    }

    flatbuffers::Offset<flatbuffers::Vector<int64_t>> dimsOffset = 0;
    if(!spec.nullDims)
    {
        dimsOffset = builder.CreateVector(spec.dims);
    }

    flatbuffers::Offset<flatbuffers::Vector<int64_t>> stridesOffset = 0;
    if(!spec.nullStrides)
    {
        stridesOffset = builder.CreateVector(resolvedStrides);
    }

    TensorValue valueType = TensorValue::NONE;
    flatbuffers::Offset<void> valueOffset = 0;
    if(spec.passByValue)
    {
        valueType = TensorValue::Float32Value;
        const Float32Value scalar(1.0f);
        valueOffset = builder.CreateStruct(scalar).Union();
    }

    return CreateTensorAttributes(builder,
                                  spec.uid,
                                  builder.CreateString(spec.name),
                                  spec.dataType,
                                  stridesOffset,
                                  dimsOffset,
                                  spec.isVirtual,
                                  valueType,
                                  valueOffset,
                                  false,
                                  spec.raggedOffsetUid);
}

inline flatbuffers::FlatBufferBuilder
    createConvFwdBiasResAddActivGraph(const ConvFwdBiasResAddActivGraphSpec& spec)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    flatbuffers::FlatBufferBuilder builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(buildTensorAttr(builder, spec.x));
    tensors.push_back(buildTensorAttr(builder, spec.w));
    tensors.push_back(buildTensorAttr(builder, spec.convY));
    tensors.push_back(buildTensorAttr(builder, spec.z));
    tensors.push_back(buildTensorAttr(builder, spec.bias));
    tensors.push_back(buildTensorAttr(builder, spec.t1));
    tensors.push_back(buildTensorAttr(builder, spec.t2));
    tensors.push_back(buildTensorAttr(builder, spec.y));

    // Node 0: ConvolutionFwd
    const auto convAttr = CreateConvolutionFwdAttributesDirect(builder,
                                                               spec.x.uid,
                                                               spec.w.uid,
                                                               spec.convY.uid,
                                                               &spec.prePadding,
                                                               &spec.postPadding,
                                                               &spec.stride,
                                                               &spec.dilation,
                                                               spec.convMode);
    const auto convNode = CreateNodeDirect(builder,
                                           "conv_fwd",
                                           spec.convComputeType,
                                           NodeAttributes::ConvolutionFwdAttributes,
                                           convAttr.Union());

    // Node 1: first ADD
    const int64_t ext1Uid = spec.biasFirst ? spec.bias.uid : spec.z.uid;
    const int64_t defaultAdd1In0 = spec.add1PrevIn1 ? ext1Uid : spec.convY.uid;
    const int64_t defaultAdd1In1 = spec.add1PrevIn1 ? spec.convY.uid : ext1Uid;
    const int64_t add1In0 = spec.add1In0Override.value_or(defaultAdd1In0);
    const flatbuffers::Optional<int64_t> add1In1
        = spec.add1OmitIn1
              ? flatbuffers::nullopt
              : flatbuffers::Optional<int64_t>(spec.add1In1Override.value_or(defaultAdd1In1));

    const auto add1Attr = CreatePointwiseAttributes(builder,
                                                    spec.add1Op,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    add1In0,
                                                    add1In1,
                                                    spec.add1In2,
                                                    spec.t1.uid);
    const auto add1Node = CreateNodeDirect(builder,
                                           "add1",
                                           spec.add1ComputeType,
                                           NodeAttributes::PointwiseAttributes,
                                           add1Attr.Union());

    // Node 2: second ADD
    const int64_t ext2Uid = spec.biasFirst ? spec.z.uid : spec.bias.uid;
    const int64_t defaultAdd2In0 = spec.add2PrevIn1 ? ext2Uid : spec.t1.uid;
    const int64_t defaultAdd2In1 = spec.add2PrevIn1 ? spec.t1.uid : ext2Uid;
    const int64_t add2In0 = spec.add2In0Override.value_or(defaultAdd2In0);
    const flatbuffers::Optional<int64_t> add2In1
        = spec.add2OmitIn1
              ? flatbuffers::nullopt
              : flatbuffers::Optional<int64_t>(spec.add2In1Override.value_or(defaultAdd2In1));

    const auto add2Attr = CreatePointwiseAttributes(builder,
                                                    spec.add2Op,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    add2In0,
                                                    add2In1,
                                                    spec.add2In2,
                                                    spec.t2.uid);
    const auto add2Node = CreateNodeDirect(builder,
                                           "add2",
                                           spec.add2ComputeType,
                                           NodeAttributes::PointwiseAttributes,
                                           add2Attr.Union());

    // Node 3: Activation (RELU_FWD)
    const auto activAttr = CreatePointwiseAttributes(builder,
                                                     spec.activOp,
                                                     spec.reluLowerClip,
                                                     spec.reluUpperClip,
                                                     spec.reluLowerClipSlope,
                                                     flatbuffers::nullopt,
                                                     spec.activIn0Override.value_or(spec.t2.uid),
                                                     spec.activIn1,
                                                     spec.activIn2,
                                                     spec.y.uid,
                                                     spec.swishBeta,
                                                     spec.eluAlpha,
                                                     spec.softplusBeta);
    const auto activNode = CreateNodeDirect(builder,
                                            "relu",
                                            spec.activComputeType,
                                            NodeAttributes::PointwiseAttributes,
                                            activAttr.Union());

    const std::vector<flatbuffers::Offset<Node>> nodes = {convNode, add1Node, add2Node, activNode};

    const auto graph = CreateGraphDirect(builder,
                                         "conv_fwd_bias_res_add_activ",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         spec.x.dataType,
                                         &tensors,
                                         &nodes,
                                         flatbuffers::nullopt,
                                         spec.overrideShapeEnabled);
    builder.Finish(graph);
    return builder;
}

} // namespace test_common
