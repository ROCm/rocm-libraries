// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

// The dynamic tolerance for convolution outputs (forward, backward data and backward weights)
// stored as half, bfloat16 or float.
//
// The fixed per-op defaults (TestTolerances.hpp conv::getToleranceFwd/Bwd/Wrw, one value for both
// atol and rtol) do not scale with the problem: for half and bfloat16 they are far looser than the
// output's own rounding at small reductions and unrelated to the error at large ones, and for
// float far tighter than the order of a float summation needs from a reduction length of a few
// hundred on. This computes the tolerance from the graph and the input statistics instead. The
// model and its calibration are in docs/tolerances.md.
//
// It applies to a graph whose convolution accumulates in float and whose pointwise nodes and
// intermediates (the tensors one node writes and another reads, virtual or not) are half,
// bfloat16, float or double: the roundings to half or bfloat16 between the convolution and the
// output are rounding points that widen atol (ALMIOPEN-3239). A graph with a type the model does
// not know keeps the per-op default. A convolution output is graded with the allowance of the
// SDK for its direction and type, or with the coefficients the engine's TOML sets for them
// ([conv_fwd_tolerance], [conv_dgrad_tolerance], [conv_wrw_tolerance]).

namespace hipdnn_integration_tests::tolerance
{

namespace detail
{

/// The convolution node of a graph, whichever its direction. `first` and `second` are the two
/// tensors whose products it sums: x and w forward, dy and w for dgrad, x and dy for wrw.
struct ConvNode
{
    hipdnn_flatbuffers_sdk::data_objects::NodeAttributes type
        = hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::NONE;
    int64_t first = 0;
    int64_t second = 0;
    int64_t result = 0;
    const flatbuffers::Vector<int64_t>* stride = nullptr;
    const flatbuffers::Vector<int64_t>* dilation = nullptr;
};

inline std::optional<ConvNode> convNodeOf(const hipdnn_flatbuffers_sdk::data_objects::Node& node)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    switch(node.attributes_type())
    {
    case data::NodeAttributes::ConvolutionFwdAttributes:
    {
        const auto* a = node.attributes_as_ConvolutionFwdAttributes();
        return ConvNode{node.attributes_type(),
                        a->x_tensor_uid(),
                        a->w_tensor_uid(),
                        a->y_tensor_uid(),
                        a->stride(),
                        a->dilation()};
    }
    case data::NodeAttributes::ConvolutionBwdAttributes:
    {
        const auto* a = node.attributes_as_ConvolutionBwdAttributes();
        return ConvNode{node.attributes_type(),
                        a->dy_tensor_uid(),
                        a->w_tensor_uid(),
                        a->dx_tensor_uid(),
                        a->stride(),
                        a->dilation()};
    }
    case data::NodeAttributes::ConvolutionWrwAttributes:
    {
        const auto* a = node.attributes_as_ConvolutionWrwAttributes();
        return ConvNode{node.attributes_type(),
                        a->x_tensor_uid(),
                        a->dy_tensor_uid(),
                        a->dw_tensor_uid(),
                        a->stride(),
                        a->dilation()};
    }
    default:
        return std::nullopt;
    }
}

/// The dims of a tensor of the graph with at least two of them, none negative; nullopt otherwise.
inline std::optional<std::vector<int64_t>>
    convDims(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper, int64_t uid)
{
    const auto& attrs = wrapper.getTensorMap();
    const auto it = attrs.find(uid);
    if(it == attrs.end() || it->second->dims() == nullptr || it->second->dims()->size() < 2)
    {
        return std::nullopt;
    }
    std::vector<int64_t> dims(it->second->dims()->begin(), it->second->dims()->end());
    if(std::any_of(dims.begin(), dims.end(), [](int64_t extent) { return extent < 0; }))
    {
        return std::nullopt;
    }
    return dims;
}

/// K of the convolution: the products summed per output element. nullopt when the tensors or
/// the parameters do not describe a convolution the count is defined for, or K is 0.
inline std::optional<uint64_t> convAccumulationLength(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper, const ConvNode& conv)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_test_sdk::utilities::conv;
    uint64_t k = 0;
    if(conv.type == data::NodeAttributes::ConvolutionFwdAttributes)
    {
        const auto wDims = convDims(wrapper, conv.second);
        if(!wDims)
        {
            return std::nullopt;
        }
        k = sdk::convFpropAccumulationLength(*wDims);
    }
    else if(conv.type == data::NodeAttributes::ConvolutionBwdAttributes)
    {
        const auto wDims = convDims(wrapper, conv.second);
        const auto dxDims = convDims(wrapper, conv.result);
        if(!wDims || !dxDims || conv.stride == nullptr || conv.dilation == nullptr)
        {
            return std::nullopt;
        }
        const std::vector<int64_t> stride(conv.stride->begin(), conv.stride->end());
        const std::vector<int64_t> dilation(conv.dilation->begin(), conv.dilation->end());
        const int64_t channelsPerGroup = (*wDims)[1];
        const auto atLeastOne = [](int64_t v) { return v >= 1; };
        if(channelsPerGroup < 1 || (*dxDims)[1] % channelsPerGroup != 0
           || stride.size() + 2 != wDims->size() || dilation.size() + 2 != wDims->size()
           || !std::all_of(stride.begin(), stride.end(), atLeastOne)
           || !std::all_of(dilation.begin(), dilation.end(), atLeastOne))
        {
            return std::nullopt;
        }
        const int64_t groups = (*dxDims)[1] / channelsPerGroup;
        if(groups < 1 || (*wDims)[0] % groups != 0)
        {
            return std::nullopt;
        }
        k = sdk::convDgradAccumulationLength(*wDims, groups, stride, dilation);
    }
    else
    {
        const auto dyDims = convDims(wrapper, conv.second);
        if(!dyDims)
        {
            return std::nullopt;
        }
        k = sdk::convWrwAccumulationLength(*dyDims);
    }
    if(k == 0)
    {
        return std::nullopt;
    }
    return k;
}

} // namespace detail

/// The error scale of the one convolution of a graph, by direction: forward, backward data
/// (dgrad) or backward weights (wrw).
using ConvErrorScale = std::variant<hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale,
                                    hipdnn_test_sdk::utilities::conv::ConvDgradErrorScale,
                                    hipdnn_test_sdk::utilities::conv::ConvWrwErrorScale>;

/// The error scale of one output of a graph with exactly one convolution node (ConvolutionFwd,
/// ConvolutionBwd or ConvolutionWrw) that accumulates in float, whose two operands (x and w
/// forward, dy and w for dgrad, x and dy for wrw) are graph inputs (not virtual, not produced by
/// another node), and that has nothing else but pointwise nodes. See FusedPointwiseEpilogueWalker
/// in DynamicToleranceCommon.hpp for the epilogue walk and rounding-point rules.
inline std::optional<ConvErrorScale>
    convErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                   const InputMomentsLookup& momentsFor,
                   int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_test_sdk::utilities::conv;

    std::optional<detail::ConvNode> conv;
    uint32_t convIndex = 0;
    // Every tensor some node writes, as opposed to a graph input.
    std::set<int64_t> produced;
    // Every tensor some node reads.
    std::set<int64_t> consumed;
    bool backwardActivation = false;
    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        const auto& node = wrapper.getNode(i);
        if(const auto found = detail::convNodeOf(node))
        {
            if(conv.has_value() || node.compute_data_type() != data::DataType::FLOAT)
            {
                return std::nullopt;
            }
            conv = found;
            convIndex = i;
            produced.insert(conv->result);
            consumed.insert(conv->first);
            consumed.insert(conv->second);
        }
        else if(node.attributes_type() == data::NodeAttributes::PointwiseAttributes)
        {
            if(!detail::epsilonOf(node.compute_data_type()).has_value())
            {
                return std::nullopt;
            }
            const auto* attrs = node.attributes_as_PointwiseAttributes();
            if(!detail::hasModeledSlope(*attrs))
            {
                return std::nullopt;
            }
            backwardActivation
                = backwardActivation || detail::isBackwardActivation(attrs->operation());
            produced.insert(attrs->out_0_tensor_uid());
            consumed.insert(attrs->in_0_tensor_uid());
            for(const auto operand : {attrs->in_1_tensor_uid(), attrs->in_2_tensor_uid()})
            {
                if(operand.has_value())
                {
                    consumed.insert(*operand);
                }
            }
        }
        else
        {
            return std::nullopt;
        }
    }
    if(!conv.has_value()
       || (backwardActivation && conv->type != data::NodeAttributes::ConvolutionBwdAttributes))
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto typeOf = [&](int64_t uid) -> std::optional<data::DataType> {
        const auto it = tensorMap.find(uid);
        if(it == tensorMap.end())
        {
            return std::nullopt;
        }
        return it->second->data_type();
    };
    for(const auto uid : produced)
    {
        if(consumed.count(uid) == 0)
        {
            continue;
        }
        const auto type = typeOf(uid);
        if(!type.has_value() || !detail::epsilonOf(*type).has_value())
        {
            return std::nullopt;
        }
    }

    const auto accumulationLength = detail::convAccumulationLength(wrapper, *conv);
    if(!accumulationLength)
    {
        return std::nullopt;
    }

    // Worked in the fields of the forward scale; the variant of the direction is built from it at
    // the end.
    sdk::ConvFpropErrorScale scale;
    scale.accumulationLength = *accumulationLength;

    const auto xMoments = graphInputMoments(wrapper, produced, momentsFor, conv->first);
    const auto wMoments = graphInputMoments(wrapper, produced, momentsFor, conv->second);
    if(!xMoments || !wMoments)
    {
        return std::nullopt;
    }
    if(xMoments->constant && wMoments->constant)
    {
        return std::nullopt;
    }
    scale.inputMeanSquare = xMoments->meanSquare;
    scale.weightMeanSquare = wMoments->meanSquare;

    // The typical magnitude of the convolution's result for zero-mean inputs (the test SDK's
    // sigma0, before outputScale).
    const double sigma = std::sqrt(static_cast<double>(scale.accumulationLength)
                                   * scale.inputMeanSquare * scale.weightMeanSquare);

    EpilogueWalkConfig walkConfig;
    walkConfig.primaryNodeIndex = convIndex;
    walkConfig.primaryOutputUid = conv->result;
    walkConfig.primaryInputUids = {conv->first, conv->second};
    walkConfig.primarySigma = sigma;
    walkConfig.gradedOutputUid = outputUid;
    walkConfig.allowBackwardActivations
        = (conv->type == data::NodeAttributes::ConvolutionBwdAttributes);

    auto walkResult = FusedPointwiseEpilogueWalker::walk(wrapper, momentsFor, walkConfig);
    if(!walkResult.has_value())
    {
        return std::nullopt;
    }
    scale.outputScale = walkResult->outputScale;
    scale.roundingPoints = std::move(walkResult->roundingPoints);

    switch(conv->type)
    {
    case data::NodeAttributes::ConvolutionFwdAttributes:
        return scale;
    case data::NodeAttributes::ConvolutionBwdAttributes:
    {
        sdk::ConvDgradErrorScale dgrad;
        dgrad.accumulationLength = scale.accumulationLength;
        dgrad.dyMeanSquare = scale.inputMeanSquare;
        dgrad.weightMeanSquare = scale.weightMeanSquare;
        dgrad.outputScale = scale.outputScale;
        dgrad.roundingPoints = std::move(scale.roundingPoints);
        return dgrad;
    }
    default:
    {
        sdk::ConvWrwErrorScale wrw;
        wrw.accumulationLength = scale.accumulationLength;
        wrw.inputMeanSquare = scale.inputMeanSquare;
        wrw.dyMeanSquare = scale.weightMeanSquare;
        wrw.outputScale = scale.outputScale;
        wrw.roundingPoints = std::move(scale.roundingPoints);
        return wrw;
    }
    }
}

namespace detail
{

template <typename OutputType>
hipdnn_test_sdk::utilities::conv::AbsRelTolerance convOutputToleranceAs(
    const ConvErrorScale& scale,
    const hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients& coefficients)
{
    namespace sdk = hipdnn_test_sdk::utilities::conv;
    return std::visit(
        [&](const auto& s) -> sdk::AbsRelTolerance {
            using Scale = std::decay_t<decltype(s)>;
            if constexpr(std::is_same_v<Scale, sdk::ConvFpropErrorScale>)
            {
                return sdk::calculateConvFpropOutputTolerance<OutputType>(s, coefficients);
            }
            else if constexpr(std::is_same_v<Scale, sdk::ConvDgradErrorScale>)
            {
                return sdk::calculateConvDgradOutputTolerance<OutputType>(s, coefficients);
            }
            else
            {
                return sdk::calculateConvWrwOutputTolerance<OutputType>(s, coefficients);
            }
        },
        scale);
}

} // namespace detail

/// The dynamic tolerance for one output tensor, or nullopt when its type is not modeled
/// (see hasDynamicToleranceFor()). `coefficients` are the ones an engine sets for the direction
/// of the scale's convolution and the output type; an unset one keeps the SDK's value for them.
inline std::optional<hipdnn_test_sdk::utilities::conv::AbsRelTolerance> convOutputTolerance(
    const ConvErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients& coefficients = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(outputType)
    {
    case DataType::HALF:
        return detail::convOutputToleranceAs<hipdnn_data_sdk::types::half>(scale, coefficients);
    case DataType::BFLOAT16:
        return detail::convOutputToleranceAs<hipdnn_data_sdk::types::bfloat16>(scale, coefficients);
    case DataType::FLOAT:
        return detail::convOutputToleranceAs<float>(scale, coefficients);
    default:
        return std::nullopt;
    }
}

} // namespace hipdnn_integration_tests::tolerance
