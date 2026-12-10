// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesReduction.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

namespace detail
{

/// Computes the element count of a tensor whose dims are non-null, non-empty, and positive;
/// returns nullopt on missing/non-positive dims or uint64_t overflow.
inline std::optional<uint64_t>
    tensorElementCount(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& attrs)
{
    const auto* dims = attrs.dims();
    if(dims == nullptr || dims->size() == 0)
    {
        return std::nullopt;
    }
    uint64_t count = 1;
    for(const int64_t extent : *dims)
    {
        if(extent <= 0)
        {
            return std::nullopt;
        }
        const auto extentU64 = static_cast<uint64_t>(extent);
        if(count > std::numeric_limits<uint64_t>::max() / extentU64)
        {
            return std::nullopt;
        }
        count *= extentU64;
    }
    return count;
}

} // namespace detail

/// Error scale of a standalone reduction output.
struct ReductionErrorScale
{
    hipdnn_test_sdk::utilities::reduction::ReductionToleranceMode mode
        = hipdnn_test_sdk::utilities::reduction::ReductionToleranceMode::ADD;
    uint64_t k = 0;
    double rmsX = 0.0;
    bool sameInputOutputType = false;
    bool computeInDouble = false;
};

/// Computes the error scale of `outputUid` for a standalone ReductionAttributes graph.
inline std::optional<ReductionErrorScale>
    reductionErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                        const InputMomentsLookup& momentsFor,
                        int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_test_sdk::utilities::reduction::ReductionToleranceMode;

    if(wrapper.nodeCount() != 1)
    {
        return std::nullopt;
    }

    const auto& node = wrapper.getNode(0);
    if(node.attributes_type() != data::NodeAttributes::ReductionAttributes)
    {
        return std::nullopt;
    }

    const auto compute = node.compute_data_type();
    if(compute != data::DataType::FLOAT && compute != data::DataType::DOUBLE)
    {
        return std::nullopt;
    }
    const bool computeInDouble = (compute == data::DataType::DOUBLE);

    const auto* attrs = node.attributes_as_ReductionAttributes();
    if(attrs == nullptr || attrs->out_tensor_uid() != outputUid)
    {
        return std::nullopt;
    }

    ReductionToleranceMode mode = ReductionToleranceMode::ADD;
    switch(attrs->mode())
    {
    case data::ReductionMode::ADD:
        mode = ReductionToleranceMode::ADD;
        break;
    case data::ReductionMode::AVG:
        mode = ReductionToleranceMode::AVG;
        break;
    case data::ReductionMode::AMAX:
        mode = ReductionToleranceMode::AMAX;
        break;
    case data::ReductionMode::NORM1:
        mode = ReductionToleranceMode::NORM1;
        break;
    case data::ReductionMode::NORM2:
        mode = ReductionToleranceMode::NORM2;
        break;
    case data::ReductionMode::MUL:
        mode = ReductionToleranceMode::MUL;
        break;
    case data::ReductionMode::MUL_NO_ZEROS:
        mode = ReductionToleranceMode::MUL_NO_ZEROS;
        break;
    case data::ReductionMode::MIN_OP:
        mode = ReductionToleranceMode::MIN_OP;
        break;
    case data::ReductionMode::MAX_OP:
        mode = ReductionToleranceMode::MAX_OP;
        break;
    default:
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto inIt = tensorMap.find(attrs->in_tensor_uid());
    const auto outIt = tensorMap.find(attrs->out_tensor_uid());
    if(inIt == tensorMap.end() || outIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto* inTensor = inIt->second;
    const auto* outTensor = outIt->second;
    if(!hasDynamicToleranceFor(outTensor->data_type()))
    {
        return std::nullopt;
    }

    const auto inElems = detail::tensorElementCount(*inTensor);
    const auto outElems = detail::tensorElementCount(*outTensor);
    if(!inElems.has_value() || !outElems.has_value() || *inElems < *outElems
       || (*inElems % *outElems) != 0)
    {
        return std::nullopt;
    }
    const uint64_t k = *inElems / *outElems;

    const double uC = computeInDouble ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
    if((mode == ReductionToleranceMode::MUL || mode == ReductionToleranceMode::MUL_NO_ZEROS)
       && static_cast<double>(k) * uC >= 0.05)
    {
        return std::nullopt;
    }

    const std::set<int64_t> produced = {attrs->out_tensor_uid()};
    const auto inMoments = graphInputMoments(wrapper, produced, momentsFor, attrs->in_tensor_uid());
    if(!inMoments || inMoments->meanSquare < 0.0)
    {
        return std::nullopt;
    }
    if(inMoments->constant
       && (mode == ReductionToleranceMode::ADD || mode == ReductionToleranceMode::AVG))
    {
        return std::nullopt;
    }

    const double rmsX = std::sqrt(inMoments->meanSquare);
    if(!std::isfinite(rmsX))
    {
        return std::nullopt;
    }

    const bool sameInputOutputType = (inTensor->data_type() == outTensor->data_type());
    return ReductionErrorScale{mode, k, rmsX, sameInputOutputType, computeInDouble};
}

/// Computes the dynamic tolerance for a reduction output tensor of `outputType`, or nullopt when
/// `outputType` is not modeled or the SDK calculation throws a range/argument error.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> reductionOutputTolerance(
    const ReductionErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::reduction::ReductionToleranceCoefficients& coeffs = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    namespace sdk = hipdnn_test_sdk::utilities::reduction;
    try
    {
        switch(outputType)
        {
        case DataType::HALF:
            return sdk::calculateReductionOutputTolerance<hipdnn_data_sdk::types::half>(
                scale.mode,
                scale.k,
                scale.rmsX,
                scale.sameInputOutputType,
                scale.computeInDouble,
                coeffs);
        case DataType::BFLOAT16:
            return sdk::calculateReductionOutputTolerance<hipdnn_data_sdk::types::bfloat16>(
                scale.mode,
                scale.k,
                scale.rmsX,
                scale.sameInputOutputType,
                scale.computeInDouble,
                coeffs);
        case DataType::FLOAT:
            return sdk::calculateReductionOutputTolerance<float>(scale.mode,
                                                                 scale.k,
                                                                 scale.rmsX,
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
