// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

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
#include <hipdnn_test_sdk/utilities/DynamicTolerancesLayerNorm.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Error scale of a layer normalization forward or backward output, including any modeled fused
/// pointwise epilogue rounding points.
using LayernormErrorScale
    = std::variant<hipdnn_test_sdk::utilities::layernorm::LayernormFwdToleranceParams,
                   hipdnn_test_sdk::utilities::layernorm::LayernormBwdToleranceParams>;

namespace layernorm_detail
{

inline bool isSupportedNormCompute(hipdnn_flatbuffers_sdk::data_objects::DataType dt)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return dt == DataType::FLOAT || dt == DataType::DOUBLE;
}

inline std::optional<uint64_t>
    checkedDimProduct(const flatbuffers::Vector<int64_t>& dims, size_t start, size_t end)
{
    const auto count = static_cast<size_t>(dims.size());
    if(start > end || end > count)
    {
        return std::nullopt;
    }
    uint64_t product = 1;
    for(size_t i = start; i < end; ++i)
    {
        const int64_t extent = dims.Get(static_cast<flatbuffers::uoffset_t>(i));
        if(extent <= 0)
        {
            return std::nullopt;
        }
        const auto extentU64 = static_cast<uint64_t>(extent);
        if(product > std::numeric_limits<uint64_t>::max() / extentU64)
        {
            return std::nullopt;
        }
        product *= extentU64;
    }
    return product;
}
/// Computes `{normalizedSize M, outerSize O}` from `xTensor` and `normalizedDimCount`.
inline std::optional<std::pair<uint64_t, uint64_t>>
    computeLayernormSizes(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xTensor,
                          int64_t normalizedDimCount)
{
    const auto* xDims = xTensor.dims();
    if(xDims == nullptr || xDims->empty())
    {
        return std::nullopt;
    }
    const auto rank = static_cast<size_t>(xDims->size());
    if(normalizedDimCount < 1
       || static_cast<uint64_t>(normalizedDimCount) > static_cast<uint64_t>(rank))
    {
        return std::nullopt;
    }
    const size_t outerRank = rank - static_cast<size_t>(normalizedDimCount);
    const auto outerSize = checkedDimProduct(*xDims, 0, outerRank);
    const auto normalizedSize = checkedDimProduct(*xDims, outerRank, rank);
    if(!outerSize.has_value() || !normalizedSize.has_value())
    {
        return std::nullopt;
    }
    return std::pair<uint64_t, uint64_t>{*normalizedSize, *outerSize};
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

inline std::optional<LayernormErrorScale>
    extractForwardScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                        const InputMomentsLookup& momentsFor,
                        int64_t outputUid,
                        uint32_t primaryIndex,
                        const std::vector<uint32_t>& pwIndices)
{
    namespace sdk = hipdnn_test_sdk::utilities::layernorm;

    const auto& fwdNode = wrapper.getNode(primaryIndex);
    if(!isSupportedNormCompute(fwdNode.compute_data_type()))
    {
        return std::nullopt;
    }

    const auto* attrs = fwdNode.attributes_as_LayernormAttributes();
    if(attrs == nullptr)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto xIt = tensorMap.find(attrs->x_tensor_uid());
    if(xIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto sizes = computeLayernormSizes(*xIt->second, attrs->normalized_dim_count());
    if(!sizes.has_value() || sizes->first <= 4)
    {
        return std::nullopt;
    }
    const uint64_t normalizedSize = sizes->first;

    std::set<int64_t> auxOutputUids;
    if(attrs->mean_tensor_uid().has_value())
    {
        auxOutputUids.insert(*attrs->mean_tensor_uid());
    }
    if(attrs->inv_variance_tensor_uid().has_value())
    {
        auxOutputUids.insert(*attrs->inv_variance_tensor_uid());
    }

    std::set<int64_t> produced = auxOutputUids;
    produced.insert(attrs->y_tensor_uid());
    for(const uint32_t pwIdx : pwIndices)
    {
        const auto* pw = wrapper.getNode(pwIdx).attributes_as_PointwiseAttributes();
        if(pw == nullptr)
        {
            return std::nullopt;
        }
        for(const auto& operand : detail::operandsOf(*pw))
        {
            if(operand.has_value() && auxOutputUids.count(*operand) != 0)
            {
                return std::nullopt;
            }
        }
        produced.insert(pw->out_0_tensor_uid());
    }

    const auto xM = graphInputMoments(wrapper, produced, momentsFor, attrs->x_tensor_uid());
    const auto scaleM = graphInputMoments(wrapper, produced, momentsFor, attrs->scale_tensor_uid());
    const auto biasM = graphInputMoments(wrapper, produced, momentsFor, attrs->bias_tensor_uid());
    const auto epsLn = extractEpsilon(wrapper, produced, momentsFor, attrs->epsilon_tensor_uid());
    if(!xM.has_value() || !scaleM.has_value() || !biasM.has_value() || !epsLn.has_value()
       || !std::isfinite(xM->variance) || xM->variance < 0.0)
    {
        return std::nullopt;
    }

    const auto rmsX = extractRms(*xM);
    const auto rmsScale = extractRms(*scaleM);
    const auto rmsBias = extractRms(*biasM);
    if(!rmsX.has_value() || !rmsScale.has_value() || !rmsBias.has_value())
    {
        return std::nullopt;
    }

    const bool computeInDouble
        = (fwdNode.compute_data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE);

    const auto makeAuxParams = [&](sdk::LayernormOutputKind kind) {
        sdk::LayernormFwdToleranceParams params;
        params.kind = kind;
        params.normalizedSize = normalizedSize;
        params.rmsX = *rmsX;
        params.varX = xM->variance;
        params.rmsScale = *rmsScale;
        params.rmsBias = *rmsBias;
        params.epsilonLn = *epsLn;
        params.outputScale = 1.0;
        params.computeInDouble = computeInDouble;
        return params;
    };

    if(attrs->mean_tensor_uid().has_value() && outputUid == *attrs->mean_tensor_uid())
    {
        return makeAuxParams(sdk::LayernormOutputKind::MEAN);
    }
    if(attrs->inv_variance_tensor_uid().has_value()
       && outputUid == *attrs->inv_variance_tensor_uid())
    {
        return makeAuxParams(sdk::LayernormOutputKind::INV_VARIANCE);
    }

    const double primarySigma = *rmsScale + *rmsBias;
    if(!std::isfinite(primarySigma))
    {
        return std::nullopt;
    }

    EpilogueWalkConfig walkConfig;
    walkConfig.primaryNodeIndex = primaryIndex;
    walkConfig.primaryOutputUid = attrs->y_tensor_uid();
    walkConfig.primaryInputUids = {attrs->x_tensor_uid(),
                                   attrs->scale_tensor_uid(),
                                   attrs->bias_tensor_uid(),
                                   attrs->epsilon_tensor_uid()};
    walkConfig.primarySigma = primarySigma;
    walkConfig.gradedOutputUid = outputUid;
    walkConfig.allowBackwardActivations = false;

    auto walkResult = FusedPointwiseEpilogueWalker::walk(wrapper, momentsFor, walkConfig);
    if(!walkResult.has_value() || !std::isfinite(walkResult->outputScale))
    {
        return std::nullopt;
    }

    sdk::LayernormFwdToleranceParams params;
    params.kind = sdk::LayernormOutputKind::Y;
    params.normalizedSize = normalizedSize;
    params.rmsX = *rmsX;
    params.varX = xM->variance;
    params.rmsScale = *rmsScale;
    params.rmsBias = *rmsBias;
    params.epsilonLn = *epsLn;
    params.outputScale = std::abs(walkResult->outputScale);
    params.computeInDouble = computeInDouble;
    params.roundingPoints = std::move(walkResult->roundingPoints);
    return params;
}

inline std::optional<LayernormErrorScale>
    extractBackwardScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                         const InputMomentsLookup& momentsFor,
                         int64_t outputUid)
{
    namespace sdk = hipdnn_test_sdk::utilities::layernorm;

    const auto& bwdNode = wrapper.getNode(0);
    if(!isSupportedNormCompute(bwdNode.compute_data_type()))
    {
        return std::nullopt;
    }

    const auto* attrs = bwdNode.attributes_as_LayernormBackwardAttributes();
    if(attrs == nullptr)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto xIt = tensorMap.find(attrs->x_tensor_uid());
    if(xIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto sizes = computeLayernormSizes(*xIt->second, attrs->normalized_dim_count());
    if(!sizes.has_value())
    {
        return std::nullopt;
    }
    const uint64_t normalizedSize = sizes->first;
    const uint64_t outerSize = sizes->second;

    if(attrs->mean_tensor_uid().has_value() != attrs->inv_variance_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    const bool hasSavedStats = attrs->mean_tensor_uid().has_value();
    if(!hasSavedStats && normalizedSize <= 4)
    {
        return std::nullopt;
    }

    const std::set<int64_t> produced
        = {attrs->dx_tensor_uid(), attrs->dscale_tensor_uid(), attrs->dbias_tensor_uid()};

    const auto xM = graphInputMoments(wrapper, produced, momentsFor, attrs->x_tensor_uid());
    const auto dyM = graphInputMoments(wrapper, produced, momentsFor, attrs->dy_tensor_uid());
    const auto scaleM = graphInputMoments(wrapper, produced, momentsFor, attrs->scale_tensor_uid());
    if(!xM.has_value() || !dyM.has_value() || !scaleM.has_value() || !std::isfinite(xM->variance)
       || xM->variance < 0.0)
    {
        return std::nullopt;
    }

    const auto rmsX = extractRms(*xM);
    const auto rmsDy = extractRms(*dyM);
    const auto rmsScale = extractRms(*scaleM);
    if(!rmsX.has_value() || !rmsDy.has_value() || !rmsScale.has_value())
    {
        return std::nullopt;
    }

    double rmsInvVar = 1.0;
    double rmsXhat = 1.0;
    if(hasSavedStats)
    {
        const auto meanM
            = graphInputMoments(wrapper, produced, momentsFor, *attrs->mean_tensor_uid());
        const auto ivM
            = graphInputMoments(wrapper, produced, momentsFor, *attrs->inv_variance_tensor_uid());
        if(!meanM.has_value() || !ivM.has_value())
        {
            return std::nullopt;
        }
        const auto rmsMean = extractRms(*meanM);
        const auto ivRms = extractRms(*ivM);
        if(!rmsMean.has_value() || !ivRms.has_value())
        {
            return std::nullopt;
        }
        rmsInvVar = *ivRms;
        rmsXhat = std::hypot(*rmsX, *rmsMean) * rmsInvVar;
    }
    else
    {
        double epsLn = 1e-5;
        if(attrs->epsilon_tensor_uid().has_value())
        {
            const auto extractedEps
                = extractEpsilon(wrapper, produced, momentsFor, *attrs->epsilon_tensor_uid());
            if(!extractedEps.has_value())
            {
                return std::nullopt;
            }
            epsLn = *extractedEps;
        }
        rmsInvVar = 1.0 / std::sqrt(xM->variance + epsLn);
        rmsXhat = 1.0;
    }
    if(!std::isfinite(rmsInvVar) || !std::isfinite(rmsXhat))
    {
        return std::nullopt;
    }

    sdk::LayernormOutputKind kind = sdk::LayernormOutputKind::DX;
    if(outputUid == attrs->dx_tensor_uid())
    {
        kind = sdk::LayernormOutputKind::DX;
    }
    else if(outputUid == attrs->dscale_tensor_uid())
    {
        kind = sdk::LayernormOutputKind::DSCALE;
    }
    else if(outputUid == attrs->dbias_tensor_uid())
    {
        kind = sdk::LayernormOutputKind::DBIAS;
    }
    else
    {
        return std::nullopt;
    }

    sdk::LayernormBwdToleranceParams params;
    params.kind = kind;
    params.normalizedSize = normalizedSize;
    params.outerSize = outerSize;
    params.rmsDy = *rmsDy;
    params.rmsScale = *rmsScale;
    params.rmsInvVar = rmsInvVar;
    params.rmsXhat = rmsXhat;
    params.computeInDouble
        = (bwdNode.compute_data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE);
    return params;
}

template <typename OutputType>
std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> layernormOutputToleranceAs(
    const LayernormErrorScale& scale,
    const hipdnn_test_sdk::utilities::layernorm::LayernormToleranceCoefficients& coeffs)
{
    namespace sdk = hipdnn_test_sdk::utilities::layernorm;
    return std::visit(
        [&](const auto& params) -> std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> {
            using Params = std::decay_t<decltype(params)>;
            if constexpr(std::is_same_v<Params, sdk::LayernormFwdToleranceParams>)
            {
                return sdk::calculateLayernormFwdOutputTolerance<OutputType>(params, coeffs);
            }
            else
            {
                return sdk::calculateLayernormBwdOutputTolerance<OutputType>(params, coeffs);
            }
        },
        scale);
}

} // namespace layernorm_detail

/// Computes the error scale of `outputUid` for a layer normalization forward (with optional fused
/// forward pointwise epilogue on `y`) or standalone backward graph.
inline std::optional<LayernormErrorScale>
    layernormErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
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

    std::vector<uint32_t> lnFwdIndices;
    std::vector<uint32_t> lnBwdIndices;
    std::vector<uint32_t> pwIndices;

    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        switch(wrapper.getNode(i).attributes_type())
        {
        case data::NodeAttributes::LayernormAttributes:
            lnFwdIndices.push_back(i);
            break;
        case data::NodeAttributes::LayernormBackwardAttributes:
            lnBwdIndices.push_back(i);
            break;
        case data::NodeAttributes::PointwiseAttributes:
            pwIndices.push_back(i);
            break;
        default:
            return std::nullopt;
        }
    }

    if(lnFwdIndices.size() == 1 && lnBwdIndices.empty())
    {
        return layernorm_detail::extractForwardScale(
            wrapper, momentsFor, outputUid, lnFwdIndices[0], pwIndices);
    }

    if(wrapper.nodeCount() == 1 && lnBwdIndices.size() == 1)
    {
        return layernorm_detail::extractBackwardScale(wrapper, momentsFor, outputUid);
    }

    return std::nullopt;
}

/// Computes the dynamic tolerance for a layer normalization output tensor of `outputType`, or
/// nullopt when `outputType` is not modeled or the SDK calculation throws a range/argument error.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> layernormOutputTolerance(
    const LayernormErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::layernorm::LayernormToleranceCoefficients& coeffs = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    try
    {
        switch(outputType)
        {
        case DataType::HALF:
            return layernorm_detail::layernormOutputToleranceAs<hipdnn_data_sdk::types::half>(
                scale, coeffs);
        case DataType::BFLOAT16:
            return layernorm_detail::layernormOutputToleranceAs<hipdnn_data_sdk::types::bfloat16>(
                scale, coeffs);
        case DataType::FLOAT:
            return layernorm_detail::layernormOutputToleranceAs<float>(scale, coeffs);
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
