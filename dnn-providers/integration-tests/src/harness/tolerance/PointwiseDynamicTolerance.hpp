// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesPointwise.hpp>
#include <hipdnn_test_sdk/utilities/pointwise/PointwiseErrorClassification.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Error scale of a standalone pointwise operation output.
struct PointwiseErrorScale
{
    hipdnn_test_sdk::utilities::pointwise::PointwiseErrorClass errorClass
        = hipdnn_test_sdk::utilities::pointwise::PointwiseErrorClass::BITWISE;
    double outputScale = 0.0;
    bool sameInputOutputType = false;
    bool computeInDouble = false;
};

/// Computes the error scale of `outputUid` for a standalone PointwiseAttributes graph.
inline std::optional<PointwiseErrorScale>
    pointwiseErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                        const InputMomentsLookup& momentsFor,
                        int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_test_sdk::utilities::pointwise;

    if(wrapper.nodeCount() != 1)
    {
        return std::nullopt;
    }

    const auto& node = wrapper.getNode(0);
    if(node.attributes_type() != data::NodeAttributes::PointwiseAttributes)
    {
        return std::nullopt;
    }

    const auto compute = node.compute_data_type();
    if(compute != data::DataType::FLOAT && compute != data::DataType::DOUBLE)
    {
        return std::nullopt;
    }
    const bool computeInDouble = (compute == data::DataType::DOUBLE);

    const auto* attrs = node.attributes_as_PointwiseAttributes();
    if(attrs == nullptr || attrs->out_0_tensor_uid() != outputUid)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto outIt = tensorMap.find(outputUid);
    if(outIt == tensorMap.end() || !hasDynamicToleranceFor(outIt->second->data_type()))
    {
        return std::nullopt;
    }
    const auto outType = outIt->second->data_type();

    for(const auto& param : {attrs->relu_lower_clip(),
                             attrs->relu_upper_clip(),
                             attrs->relu_lower_clip_slope(),
                             attrs->elu_alpha(),
                             attrs->softplus_beta(),
                             attrs->swish_beta()})
    {
        if(param.has_value() && !std::isfinite(*param))
        {
            return std::nullopt;
        }
    }

    const auto mode = attrs->operation();
    if(mode == data::PointwiseMode::UNSET || mode == data::PointwiseMode::GEN_INDEX)
    {
        return std::nullopt;
    }

    sdk::PointwiseErrorClass errorClass = sdk::PointwiseErrorClass::BITWISE;
    try
    {
        errorClass = sdk::classifyPointwiseOp(mode);
    }
    catch(const std::logic_error&)
    {
        return std::nullopt;
    }

    if((mode == data::PointwiseMode::RELU_FWD || mode == data::PointwiseMode::RELU_BWD)
       && attrs->relu_lower_clip_slope().has_value() && *attrs->relu_lower_clip_slope() != 0.0f)
    {
        errorClass = sdk::PointwiseErrorClass::LINEAR;
    }

    const std::set<int64_t> produced = {outputUid};
    const auto lookupInputType = [&](int64_t uid) -> std::optional<data::DataType> {
        const auto it = tensorMap.find(uid);
        if(it == tensorMap.end() || produced.count(uid) != 0)
        {
            return std::nullopt;
        }
        return it->second->data_type();
    };

    const auto in0Type = lookupInputType(attrs->in_0_tensor_uid());
    if(!in0Type.has_value())
    {
        return std::nullopt;
    }

    std::optional<data::DataType> in1Type;
    if(attrs->in_1_tensor_uid().has_value())
    {
        in1Type = lookupInputType(*attrs->in_1_tensor_uid());
        if(!in1Type.has_value())
        {
            return std::nullopt;
        }
    }

    std::optional<data::DataType> in2Type;
    if(attrs->in_2_tensor_uid().has_value())
    {
        in2Type = lookupInputType(*attrs->in_2_tensor_uid());
        if(!in2Type.has_value())
        {
            return std::nullopt;
        }
    }

    bool sameInputOutputType = false;
    if(mode == data::PointwiseMode::BINARY_SELECT)
    {
        if(!in1Type.has_value() || !in2Type.has_value())
        {
            return std::nullopt;
        }
        sameInputOutputType = (*in0Type == outType && *in1Type == outType);
    }
    else if(mode == data::PointwiseMode::RELU_BWD
            && errorClass == sdk::PointwiseErrorClass::BITWISE)
    {
        sameInputOutputType = (*in0Type == outType);
    }
    else
    {
        sameInputOutputType = (*in0Type == outType && (!in1Type.has_value() || *in1Type == outType)
                               && (!in2Type.has_value() || *in2Type == outType));
    }

    const auto isFiniteMoments = [](const InputMoments& m) {
        return std::isfinite(m.minVal) && std::isfinite(m.maxVal) && std::isfinite(m.maxAbs)
               && std::isfinite(m.meanSquare);
    };

    const auto in0Moments
        = graphInputMoments(wrapper, produced, momentsFor, attrs->in_0_tensor_uid());
    if(!in0Moments || !isFiniteMoments(*in0Moments))
    {
        return std::nullopt;
    }

    std::optional<InputMoments> in1Moments;
    if(attrs->in_1_tensor_uid().has_value())
    {
        in1Moments = graphInputMoments(wrapper, produced, momentsFor, *attrs->in_1_tensor_uid());
        if(!in1Moments || !isFiniteMoments(*in1Moments))
        {
            return std::nullopt;
        }
    }

    if(mode != data::PointwiseMode::BINARY_SELECT && attrs->in_2_tensor_uid().has_value())
    {
        const auto in2Moments
            = graphInputMoments(wrapper, produced, momentsFor, *attrs->in_2_tensor_uid());
        if(!in2Moments || !isFiniteMoments(*in2Moments))
        {
            return std::nullopt;
        }
    }

    if(errorClass == sdk::PointwiseErrorClass::BITWISE)
    {
        return PointwiseErrorScale{
            sdk::PointwiseErrorClass::BITWISE, 0.0, sameInputOutputType, computeInDouble};
    }

    switch(mode)
    {
    case data::PointwiseMode::DIV:
        if(!in1Moments || (in1Moments->minVal <= 0.0 && in1Moments->maxVal >= 0.0)
           || std::min(std::abs(in1Moments->minVal), std::abs(in1Moments->maxVal)) < 1e-3)
        {
            return std::nullopt;
        }
        break;
    case data::PointwiseMode::RECIPROCAL:
        if((in0Moments->minVal <= 0.0 && in0Moments->maxVal >= 0.0)
           || std::min(std::abs(in0Moments->minVal), std::abs(in0Moments->maxVal)) < 1e-3)
        {
            return std::nullopt;
        }
        break;
    case data::PointwiseMode::LOG:
    case data::PointwiseMode::SQRT:
    case data::PointwiseMode::RSQRT:
        if(in0Moments->minVal <= static_cast<double>(1e-3f))
        {
            return std::nullopt;
        }
        break;
    case data::PointwiseMode::TAN:
        if(in0Moments->maxAbs >= 1.5)
        {
            return std::nullopt;
        }
        break;
    case data::PointwiseMode::EXP:
        if(in0Moments->maxVal > 10.0)
        {
            return std::nullopt;
        }
        break;
    default:
        break;
    }

    const double m0 = in0Moments->maxAbs;
    const double m1 = in1Moments.has_value() ? in1Moments->maxAbs : 0.0;
    double outputScale = 0.0;

    switch(mode)
    {
    case data::PointwiseMode::SIGMOID_FWD:
    case data::PointwiseMode::TANH_FWD:
    case data::PointwiseMode::ERF:
    case data::PointwiseMode::SIN:
        outputScale = 1.0;
        break;
    case data::PointwiseMode::ADD:
    case data::PointwiseMode::SUB:
        if(!in1Moments)
        {
            return std::nullopt;
        }
        outputScale = m0 + m1;
        break;
    case data::PointwiseMode::MUL:
        if(!in1Moments)
        {
            return std::nullopt;
        }
        outputScale = m0 * m1;
        break;
    case data::PointwiseMode::ADD_SQUARE:
        if(!in1Moments)
        {
            return std::nullopt;
        }
        outputScale = m0 + m1 * m1;
        break;
    case data::PointwiseMode::RELU_FWD:
    case data::PointwiseMode::RELU_BWD:
    {
        const double slope = attrs->relu_lower_clip_slope().has_value()
                                 ? std::abs(static_cast<double>(*attrs->relu_lower_clip_slope()))
                                 : 0.0;
        outputScale = std::max(1.0, slope) * m0;
        break;
    }
    case data::PointwiseMode::DIV:
    {
        const double minDenom
            = std::min(std::abs(in1Moments->minVal), std::abs(in1Moments->maxVal));
        outputScale = m0 / minDenom;
        break;
    }
    case data::PointwiseMode::RECIPROCAL:
    {
        const double minDenom
            = std::min(std::abs(in0Moments->minVal), std::abs(in0Moments->maxVal));
        outputScale = 1.0 / minDenom;
        break;
    }
    case data::PointwiseMode::SQRT:
        outputScale = std::sqrt(std::max(0.0, in0Moments->maxVal));
        break;
    case data::PointwiseMode::RSQRT:
        outputScale = 1.0 / std::sqrt(in0Moments->minVal);
        break;
    case data::PointwiseMode::EXP:
        outputScale = std::exp(in0Moments->maxVal);
        break;
    case data::PointwiseMode::LOG:
        outputScale = std::max(std::abs(std::log(in0Moments->minVal)),
                               std::abs(std::log(in0Moments->maxVal)));
        break;
    case data::PointwiseMode::TAN:
        outputScale = std::tan(in0Moments->maxAbs);
        break;
    case data::PointwiseMode::ELU_FWD:
    {
        const double alpha = attrs->elu_alpha().has_value()
                                 ? std::abs(static_cast<double>(*attrs->elu_alpha()))
                                 : 1.0;
        outputScale = std::max(m0, alpha);
        break;
    }
    case data::PointwiseMode::SOFTPLUS_FWD:
    {
        const double beta = attrs->softplus_beta().has_value()
                                ? static_cast<double>(*attrs->softplus_beta())
                                : 1.0;
        if(beta <= 0.0)
        {
            return std::nullopt;
        }
        const double bx = beta * in0Moments->maxVal;
        outputScale = (bx > 20.0) ? in0Moments->maxVal : (std::log1p(std::exp(bx)) / beta);
        break;
    }
    case data::PointwiseMode::GELU_FWD:
    case data::PointwiseMode::GELU_APPROX_TANH_FWD:
    case data::PointwiseMode::SWISH_FWD:
    case data::PointwiseMode::TANH_BWD:
    case data::PointwiseMode::SOFTPLUS_BWD:
        outputScale = m0;
        break;
    case data::PointwiseMode::SIGMOID_BWD:
        outputScale = 0.25 * m0;
        break;
    case data::PointwiseMode::ELU_BWD:
    {
        const double alpha = attrs->elu_alpha().has_value()
                                 ? std::abs(static_cast<double>(*attrs->elu_alpha()))
                                 : 1.0;
        outputScale = std::max(1.0, alpha) * m0;
        break;
    }
    case data::PointwiseMode::GELU_BWD:
    case data::PointwiseMode::GELU_APPROX_TANH_BWD:
        outputScale = 1.2 * m0;
        break;
    case data::PointwiseMode::SWISH_BWD:
    {
        const double beta = attrs->swish_beta().has_value()
                                ? std::abs(static_cast<double>(*attrs->swish_beta()))
                                : 1.0;
        outputScale = std::max(1.0, beta) * 1.2 * m0;
        break;
    }
    default:
        return std::nullopt;
    }

    if(!std::isfinite(outputScale) || outputScale < 0.0)
    {
        return std::nullopt;
    }

    return PointwiseErrorScale{errorClass, outputScale, sameInputOutputType, computeInDouble};
}

/// Computes the dynamic tolerance for a pointwise output tensor of `outputType`, or nullopt when
/// `outputType` is not modeled or the SDK calculation throws a range/argument error.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> pointwiseOutputTolerance(
    const PointwiseErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::pointwise::PointwiseToleranceCoefficients& coeffs = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    namespace sdk = hipdnn_test_sdk::utilities::pointwise;
    try
    {
        switch(outputType)
        {
        case DataType::HALF:
            return sdk::calculatePointwiseOutputTolerance<hipdnn_data_sdk::types::half>(
                scale.errorClass,
                scale.outputScale,
                scale.sameInputOutputType,
                scale.computeInDouble,
                coeffs);
        case DataType::BFLOAT16:
            return sdk::calculatePointwiseOutputTolerance<hipdnn_data_sdk::types::bfloat16>(
                scale.errorClass,
                scale.outputScale,
                scale.sameInputOutputType,
                scale.computeInDouble,
                coeffs);
        case DataType::FLOAT:
            return sdk::calculatePointwiseOutputTolerance<float>(scale.errorClass,
                                                                 scale.outputScale,
                                                                 scale.sameInputOutputType,
                                                                 scale.computeInDouble,
                                                                 coeffs);
        default:
            return std::nullopt;
        }
    }
    catch(const std::overflow_error&)
    {
        return std::nullopt;
    }
    catch(const std::invalid_argument&)
    {
        return std::nullopt;
    }
}

} // namespace hipdnn_integration_tests::tolerance
