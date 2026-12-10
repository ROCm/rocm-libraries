// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesRMSNorm.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Error scale of an RMS normalization forward or backward output, including any modeled fused
/// pointwise epilogue or prologue rounding points.
using RMSNormErrorScale
    = std::variant<hipdnn_test_sdk::utilities::rmsnorm::RMSNormFwdToleranceParams,
                   hipdnn_test_sdk::utilities::rmsnorm::RMSNormBwdToleranceParams>;

namespace rmsnorm_detail
{

inline bool isSupportedNormCompute(hipdnn_flatbuffers_sdk::data_objects::DataType dt)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return dt == DataType::FLOAT || dt == DataType::DOUBLE;
}

/// Computes `{normalizedSize C, outerSize O}` from `xTensor`, optional `invRmsTensor`, and
/// optional `scaleTensor`.
inline std::optional<std::pair<uint64_t, uint64_t>>
    computeRMSNormSizes(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xTensor,
                        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invRmsTensor,
                        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* scaleTensor)
{
    const auto* xDims = xTensor.dims();
    if(xDims == nullptr || xDims->empty())
    {
        return std::nullopt;
    }
    for(const int64_t extent : *xDims)
    {
        if(extent <= 0)
        {
            return std::nullopt;
        }
    }

    const auto rank = static_cast<size_t>(xDims->size());
    std::vector<bool> isNormAxis(rank, false);
    bool anyMarked = false;
    bool hasMatchedInvRms = false;

    if(invRmsTensor != nullptr && invRmsTensor->dims() != nullptr
       && static_cast<size_t>(invRmsTensor->dims()->size()) == rank)
    {
        hasMatchedInvRms = true;
        const auto* invRmsDims = invRmsTensor->dims();
        for(size_t i = 0; i < rank; ++i)
        {
            const auto idx = static_cast<flatbuffers::uoffset_t>(i);
            if(invRmsDims->Get(idx) == 1 && xDims->Get(idx) != 1)
            {
                isNormAxis[i] = true;
                anyMarked = true;
            }
        }
    }
    else if(scaleTensor != nullptr && scaleTensor->dims() != nullptr
            && static_cast<size_t>(scaleTensor->dims()->size()) == rank)
    {
        const auto* scaleDims = scaleTensor->dims();
        for(size_t i = 0; i < rank; ++i)
        {
            if(rank >= 2 && i == 0)
            {
                continue;
            }
            const auto idx = static_cast<flatbuffers::uoffset_t>(i);
            if(scaleDims->Get(idx) == xDims->Get(idx) && xDims->Get(idx) != 1)
            {
                isNormAxis[i] = true;
                anyMarked = true;
            }
        }
    }

    if(!hasMatchedInvRms && !anyMarked)
    {
        isNormAxis[rank >= 2 ? 1 : 0] = true;
    }

    uint64_t normSize = 1;
    uint64_t outerSize = 1;
    for(size_t i = 0; i < rank; ++i)
    {
        const auto extentU64
            = static_cast<uint64_t>(xDims->Get(static_cast<flatbuffers::uoffset_t>(i)));
        if(isNormAxis[i])
        {
            if(normSize > std::numeric_limits<uint64_t>::max() / extentU64)
            {
                return std::nullopt;
            }
            normSize *= extentU64;
        }
        else
        {
            if(outerSize > std::numeric_limits<uint64_t>::max() / extentU64)
            {
                return std::nullopt;
            }
            outerSize *= extentU64;
        }
    }
    return std::pair<uint64_t, uint64_t>{normSize, outerSize};
}

inline std::optional<double>
    extractEpsilon(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                   const std::set<int64_t>& produced,
                   const InputMomentsLookup& momentsFor,
                   int64_t epsUid)
{
    const auto moments = graphInputMoments(wrapper, produced, momentsFor, epsUid);
    if(!moments.has_value() || !std::isfinite(moments->minVal) || moments->minVal <= 0.0)
    {
        return std::nullopt;
    }
    return moments->minVal;
}

inline std::optional<double> extractRms(const InputMoments& moments)
{
    if(!std::isfinite(moments.meanSquare) || moments.meanSquare < 0.0)
    {
        return std::nullopt;
    }
    const double rms = std::sqrt(moments.meanSquare);
    if(!std::isfinite(rms))
    {
        return std::nullopt;
    }
    return rms;
}

inline std::optional<RMSNormErrorScale>
    extractForwardScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                        const InputMomentsLookup& momentsFor,
                        int64_t outputUid,
                        uint32_t primaryIndex,
                        const std::vector<uint32_t>& pwIndices)
{
    namespace sdk = hipdnn_test_sdk::utilities::rmsnorm;

    const auto& fwdNode = wrapper.getNode(primaryIndex);
    if(!isSupportedNormCompute(fwdNode.compute_data_type()))
    {
        return std::nullopt;
    }

    const auto* attrs = fwdNode.attributes_as_RMSNormAttributes();
    if(attrs == nullptr)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto xIt = tensorMap.find(attrs->x_tensor_uid());
    const auto scaleIt = tensorMap.find(attrs->scale_tensor_uid());
    if(xIt == tensorMap.end() || scaleIt == tensorMap.end())
    {
        return std::nullopt;
    }

    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invRmsTensor = nullptr;
    if(attrs->inv_rms_tensor_uid().has_value())
    {
        const auto invIt = tensorMap.find(*attrs->inv_rms_tensor_uid());
        if(invIt == tensorMap.end())
        {
            return std::nullopt;
        }
        invRmsTensor = invIt->second;
    }

    const auto sizes = computeRMSNormSizes(*xIt->second, invRmsTensor, scaleIt->second);
    if(!sizes.has_value())
    {
        return std::nullopt;
    }
    const uint64_t normalizedSize = sizes->first;

    std::set<int64_t> produced = {attrs->y_tensor_uid()};
    if(attrs->inv_rms_tensor_uid().has_value())
    {
        produced.insert(*attrs->inv_rms_tensor_uid());
    }
    for(const uint32_t pwIdx : pwIndices)
    {
        const auto* pw = wrapper.getNode(pwIdx).attributes_as_PointwiseAttributes();
        if(pw == nullptr)
        {
            return std::nullopt;
        }
        if(attrs->inv_rms_tensor_uid().has_value())
        {
            for(const auto& operand : detail::operandsOf(*pw))
            {
                if(operand.has_value() && *operand == *attrs->inv_rms_tensor_uid())
                {
                    return std::nullopt;
                }
            }
        }
        produced.insert(pw->out_0_tensor_uid());
    }

    const auto xM = graphInputMoments(wrapper, produced, momentsFor, attrs->x_tensor_uid());
    const auto scaleM = graphInputMoments(wrapper, produced, momentsFor, attrs->scale_tensor_uid());
    const auto epsRms = extractEpsilon(wrapper, produced, momentsFor, attrs->epsilon_tensor_uid());
    if(!xM.has_value() || !scaleM.has_value() || !epsRms.has_value())
    {
        return std::nullopt;
    }

    const auto rmsX = extractRms(*xM);
    const auto rmsScale = extractRms(*scaleM);
    if(!rmsX.has_value() || !rmsScale.has_value())
    {
        return std::nullopt;
    }

    double rmsBias = 0.0;
    if(attrs->bias_tensor_uid().has_value())
    {
        const auto biasM
            = graphInputMoments(wrapper, produced, momentsFor, *attrs->bias_tensor_uid());
        if(!biasM.has_value())
        {
            return std::nullopt;
        }
        const auto extractedBias = extractRms(*biasM);
        if(!extractedBias.has_value())
        {
            return std::nullopt;
        }
        rmsBias = *extractedBias;
    }

    const bool computeInDouble
        = (fwdNode.compute_data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE);

    if(attrs->inv_rms_tensor_uid().has_value() && outputUid == *attrs->inv_rms_tensor_uid())
    {
        sdk::RMSNormFwdToleranceParams params;
        params.kind = sdk::RMSNormOutputKind::INV_RMS;
        params.normalizedSize = normalizedSize;
        params.rmsX = *rmsX;
        params.rmsScale = *rmsScale;
        params.rmsBias = rmsBias;
        params.epsilonRms = *epsRms;
        params.outputScale = 1.0;
        params.computeInDouble = computeInDouble;
        return params;
    }

    std::vector<int64_t> primaryInputUids
        = {attrs->x_tensor_uid(), attrs->scale_tensor_uid(), attrs->epsilon_tensor_uid()};
    if(attrs->bias_tensor_uid().has_value())
    {
        primaryInputUids.push_back(*attrs->bias_tensor_uid());
    }

    const double primarySigma = *rmsScale + rmsBias;
    if(!std::isfinite(primarySigma))
    {
        return std::nullopt;
    }

    EpilogueWalkConfig walkConfig;
    walkConfig.primaryNodeIndex = primaryIndex;
    walkConfig.primaryOutputUid = attrs->y_tensor_uid();
    walkConfig.primaryInputUids = std::move(primaryInputUids);
    walkConfig.primarySigma = primarySigma;
    walkConfig.gradedOutputUid = outputUid;
    walkConfig.allowBackwardActivations = false;

    auto walkResult = FusedPointwiseEpilogueWalker::walk(wrapper, momentsFor, walkConfig);
    if(!walkResult.has_value() || !std::isfinite(walkResult->outputScale))
    {
        return std::nullopt;
    }

    sdk::RMSNormFwdToleranceParams params;
    params.kind = sdk::RMSNormOutputKind::Y;
    params.normalizedSize = normalizedSize;
    params.rmsX = *rmsX;
    params.rmsScale = *rmsScale;
    params.rmsBias = rmsBias;
    params.epsilonRms = *epsRms;
    params.outputScale = std::abs(walkResult->outputScale);
    params.computeInDouble = computeInDouble;
    params.roundingPoints = std::move(walkResult->roundingPoints);
    return params;
}

inline std::optional<RMSNormErrorScale>
    extractBackwardScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                         const InputMomentsLookup& momentsFor,
                         int64_t outputUid,
                         uint32_t bwdIndex,
                         std::optional<uint32_t> pwIndex)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_test_sdk::utilities::rmsnorm;
    using hipdnn_test_sdk::utilities::RoundingPoint;

    const auto& bwdNode = wrapper.getNode(bwdIndex);
    if(!isSupportedNormCompute(bwdNode.compute_data_type()))
    {
        return std::nullopt;
    }

    const auto* attrs = bwdNode.attributes_as_RMSNormBackwardAttributes();
    if(attrs == nullptr)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto xIt = tensorMap.find(attrs->x_tensor_uid());
    const auto invIt = tensorMap.find(attrs->inv_rms_tensor_uid());
    const auto scaleIt = tensorMap.find(attrs->scale_tensor_uid());
    if(xIt == tensorMap.end() || invIt == tensorMap.end() || scaleIt == tensorMap.end())
    {
        return std::nullopt;
    }

    const auto sizes = computeRMSNormSizes(*xIt->second, invIt->second, scaleIt->second);
    if(!sizes.has_value())
    {
        return std::nullopt;
    }
    const uint64_t normalizedSize = sizes->first;
    const uint64_t outerSize = sizes->second;

    std::set<int64_t> produced = {attrs->dx_tensor_uid(), attrs->dscale_tensor_uid()};
    if(attrs->dbias_tensor_uid().has_value())
    {
        produced.insert(*attrs->dbias_tensor_uid());
    }

    const data::Node* pwNode = nullptr;
    const data::PointwiseAttributes* pw = nullptr;
    if(pwIndex.has_value())
    {
        pwNode = &wrapper.getNode(*pwIndex);
        pw = pwNode->attributes_as_PointwiseAttributes();
        if(pw == nullptr)
        {
            return std::nullopt;
        }
        produced.insert(pw->out_0_tensor_uid());
    }

    const auto xM = graphInputMoments(wrapper, produced, momentsFor, attrs->x_tensor_uid());
    const auto scaleM = graphInputMoments(wrapper, produced, momentsFor, attrs->scale_tensor_uid());
    const auto invRmsM
        = graphInputMoments(wrapper, produced, momentsFor, attrs->inv_rms_tensor_uid());
    if(!xM.has_value() || !scaleM.has_value() || !invRmsM.has_value())
    {
        return std::nullopt;
    }

    const auto rmsX = extractRms(*xM);
    const auto rmsScale = extractRms(*scaleM);
    const auto rmsInvRms = extractRms(*invRmsM);
    if(!rmsX.has_value() || !rmsScale.has_value() || !rmsInvRms.has_value())
    {
        return std::nullopt;
    }

    const double rmsXhat = *rmsX * *rmsInvRms;
    if(!std::isfinite(rmsXhat))
    {
        return std::nullopt;
    }

    sdk::RMSNormOutputKind kind = sdk::RMSNormOutputKind::DX;
    if(outputUid == attrs->dx_tensor_uid())
    {
        kind = sdk::RMSNormOutputKind::DX;
    }
    else if(outputUid == attrs->dscale_tensor_uid())
    {
        kind = sdk::RMSNormOutputKind::DSCALE;
    }
    else if(attrs->dbias_tensor_uid().has_value() && outputUid == *attrs->dbias_tensor_uid())
    {
        kind = sdk::RMSNormOutputKind::DBIAS;
    }
    else
    {
        return std::nullopt;
    }

    double rmsDy = 0.0;
    std::vector<RoundingPoint> roundingPoints;

    if(!pwIndex.has_value())
    {
        const auto dyM = graphInputMoments(wrapper, produced, momentsFor, attrs->dy_tensor_uid());
        if(!dyM.has_value())
        {
            return std::nullopt;
        }
        const auto extractedDy = extractRms(*dyM);
        if(!extractedDy.has_value())
        {
            return std::nullopt;
        }
        rmsDy = *extractedDy;
    }
    else
    {
        if(pw->out_0_tensor_uid() != attrs->dy_tensor_uid())
        {
            return std::nullopt;
        }
        const auto pwComputeEps = detail::epsilonOf(pwNode->compute_data_type());
        if(!pwComputeEps.has_value())
        {
            return std::nullopt;
        }
        const auto dyVirtIt = tensorMap.find(attrs->dy_tensor_uid());
        if(dyVirtIt == tensorMap.end())
        {
            return std::nullopt;
        }
        const auto dyVirtType = dyVirtIt->second->data_type();
        const auto dyVirtEps = detail::epsilonOf(dyVirtType);
        if(!dyVirtEps.has_value())
        {
            return std::nullopt;
        }

        double slopeScale = 1.0;
        if(pw->operation() == data::PointwiseMode::RELU_BWD)
        {
            if(!pw->in_1_tensor_uid().has_value() || produced.count(*pw->in_1_tensor_uid()) != 0)
            {
                return std::nullopt;
            }
            const auto in1It = tensorMap.find(*pw->in_1_tensor_uid());
            if(in1It == tensorMap.end() || in1It->second->virtual_())
            {
                return std::nullopt;
            }
            if(pw->relu_lower_clip_slope().has_value())
            {
                const auto slope = static_cast<double>(*pw->relu_lower_clip_slope());
                if(!std::isfinite(slope))
                {
                    return std::nullopt;
                }
                slopeScale = std::max(1.0, std::abs(slope));
            }
        }
        else if(pw->operation() == data::PointwiseMode::IDENTITY)
        {
            slopeScale = 1.0;
        }
        else
        {
            return std::nullopt;
        }

        const auto dyInM = graphInputMoments(wrapper, produced, momentsFor, pw->in_0_tensor_uid());
        if(!dyInM.has_value())
        {
            return std::nullopt;
        }
        const auto rmsDyIn = extractRms(*dyInM);
        if(!rmsDyIn.has_value())
        {
            return std::nullopt;
        }
        rmsDy = *rmsDyIn * slopeScale;
        if(!std::isfinite(rmsDy))
        {
            return std::nullopt;
        }

        double dyToOutSlope = 0.0;
        switch(kind)
        {
        case sdk::RMSNormOutputKind::DX:
            dyToOutSlope = *rmsScale * *rmsInvRms * (1.0 + rmsXhat);
            break;
        case sdk::RMSNormOutputKind::DSCALE:
            dyToOutSlope = std::sqrt(static_cast<double>(outerSize)) * rmsXhat;
            break;
        case sdk::RMSNormOutputKind::DBIAS:
            dyToOutSlope = std::sqrt(static_cast<double>(outerSize));
            break;
        default:
            return std::nullopt;
        }
        if(!std::isfinite(dyToOutSlope))
        {
            return std::nullopt;
        }

        if(detail::isNarrowerThanFloat(dyVirtType))
        {
            roundingPoints.push_back(RoundingPoint{*dyVirtEps, rmsDy, dyToOutSlope});
        }
        if(detail::isNarrowerThanFloat(pwNode->compute_data_type())
           && pwNode->compute_data_type() != dyVirtType)
        {
            roundingPoints.push_back(RoundingPoint{*pwComputeEps, rmsDy, dyToOutSlope});
        }
    }

    sdk::RMSNormBwdToleranceParams params;
    params.kind = kind;
    params.normalizedSize = normalizedSize;
    params.outerSize = outerSize;
    params.rmsDy = rmsDy;
    params.rmsScale = *rmsScale;
    params.rmsInvRms = *rmsInvRms;
    params.rmsXhat = rmsXhat;
    params.computeInDouble = (bwdNode.compute_data_type() == data::DataType::DOUBLE);
    params.roundingPoints = std::move(roundingPoints);
    return params;
}

template <typename OutputType>
std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> rmsnormOutputToleranceAs(
    const RMSNormErrorScale& scale,
    const hipdnn_test_sdk::utilities::rmsnorm::RMSNormToleranceCoefficients& coeffs)
{
    namespace sdk = hipdnn_test_sdk::utilities::rmsnorm;
    return std::visit(
        [&](const auto& params) -> std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> {
            using Params = std::decay_t<decltype(params)>;
            if constexpr(std::is_same_v<Params, sdk::RMSNormFwdToleranceParams>)
            {
                return sdk::calculateRMSNormFwdOutputTolerance<OutputType>(params, coeffs);
            }
            else
            {
                return sdk::calculateRMSNormBwdOutputTolerance<OutputType>(params, coeffs);
            }
        },
        scale);
}

} // namespace rmsnorm_detail

/// Computes the error scale of `outputUid` for an RMS normalization forward (with optional fused
/// forward pointwise epilogue on `y`) or backward graph (standalone or 2-node
/// `Pointwise(RELU_BWD | IDENTITY) -> RMSNormBackward` prologue).
inline std::optional<RMSNormErrorScale>
    rmsnormErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                      const InputMomentsLookup& momentsFor,
                      int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;

    if(wrapper.nodeCount() == 0)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto outIt = tensorMap.find(outputUid);
    if(outIt == tensorMap.end() || outIt->second->virtual_())
    {
        return std::nullopt;
    }

    std::vector<uint32_t> fwdIndices;
    std::vector<uint32_t> bwdIndices;
    std::vector<uint32_t> pwIndices;

    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        switch(wrapper.getNode(i).attributes_type())
        {
        case data::NodeAttributes::RMSNormAttributes:
            fwdIndices.push_back(i);
            break;
        case data::NodeAttributes::RMSNormBackwardAttributes:
            bwdIndices.push_back(i);
            break;
        case data::NodeAttributes::PointwiseAttributes:
            pwIndices.push_back(i);
            break;
        default:
            return std::nullopt;
        }
    }

    if(fwdIndices.size() == 1 && bwdIndices.empty())
    {
        return rmsnorm_detail::extractForwardScale(
            wrapper, momentsFor, outputUid, fwdIndices[0], pwIndices);
    }

    if(bwdIndices.size() == 1 && fwdIndices.empty() && pwIndices.size() <= 1)
    {
        const std::optional<uint32_t> pwIndex
            = pwIndices.empty() ? std::nullopt : std::optional<uint32_t>(pwIndices[0]);
        return rmsnorm_detail::extractBackwardScale(
            wrapper, momentsFor, outputUid, bwdIndices[0], pwIndex);
    }

    return std::nullopt;
}

/// Computes the dynamic tolerance for an RMS normalization output tensor of `outputType`, or
/// nullopt when `outputType` is not modeled or the SDK calculation throws a range/argument error.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> rmsnormOutputTolerance(
    const RMSNormErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::rmsnorm::RMSNormToleranceCoefficients& coeffs = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    try
    {
        switch(outputType)
        {
        case DataType::HALF:
            return rmsnorm_detail::rmsnormOutputToleranceAs<hipdnn_data_sdk::types::half>(scale,
                                                                                          coeffs);
        case DataType::BFLOAT16:
            return rmsnorm_detail::rmsnormOutputToleranceAs<hipdnn_data_sdk::types::bfloat16>(
                scale, coeffs);
        case DataType::FLOAT:
            return rmsnorm_detail::rmsnormOutputToleranceAs<float>(scale, coeffs);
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
