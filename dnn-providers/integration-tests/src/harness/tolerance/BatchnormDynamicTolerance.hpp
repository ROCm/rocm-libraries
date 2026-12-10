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
#include <hipdnn_test_sdk/utilities/DynamicTolerancesBatchNorm.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Error scale of a batch normalization forward (inference or training) or backward output,
/// including any modeled fused pointwise rounding points.
using BatchnormErrorScale
    = std::variant<hipdnn_test_sdk::utilities::batchnorm::BatchnormInferenceToleranceParams,
                   hipdnn_test_sdk::utilities::batchnorm::BatchnormTrainingToleranceParams,
                   hipdnn_test_sdk::utilities::batchnorm::BatchnormBackwardToleranceParams>;

namespace batchnorm_detail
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

inline std::optional<uint64_t>
    batchnormNhw(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xTensor)
{
    const auto* dims = xTensor.dims();
    if(dims == nullptr || dims->size() < 2)
    {
        return std::nullopt;
    }
    for(const int64_t extent : *dims)
    {
        if(extent <= 0)
        {
            return std::nullopt;
        }
    }
    const auto n = static_cast<uint64_t>(dims->Get(0));
    const auto spatial = checkedDimProduct(*dims, 2, static_cast<size_t>(dims->size()));
    if(!spatial.has_value() || n > std::numeric_limits<uint64_t>::max() / *spatial)
    {
        return std::nullopt;
    }
    return n * *spatial;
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

inline bool isNonProducedGraphInput(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
    const std::set<int64_t>& produced,
    int64_t uid)
{
    const auto& tensorMap = wrapper.getTensorMap();
    const auto it = tensorMap.find(uid);
    return it != tensorMap.end() && !it->second->virtual_() && produced.count(uid) == 0;
}

inline std::optional<BatchnormErrorScale> extractInfReluBwdBwdScale(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
    const InputMomentsLookup& momentsFor,
    int64_t outputUid,
    uint32_t bnInfIndex,
    uint32_t pwIndex,
    uint32_t bnBwdIndex)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    namespace sdk = hipdnn_test_sdk::utilities::batchnorm;
    using hipdnn_test_sdk::utilities::RoundingPoint;

    const auto& bnInfNode = wrapper.getNode(bnInfIndex);
    const auto& pwNode = wrapper.getNode(pwIndex);
    const auto& bnBwdNode = wrapper.getNode(bnBwdIndex);

    if(!isSupportedNormCompute(bnInfNode.compute_data_type())
       || !isSupportedNormCompute(bnBwdNode.compute_data_type()))
    {
        return std::nullopt;
    }
    const auto pwComputeEps = detail::epsilonOf(pwNode.compute_data_type());
    if(!pwComputeEps.has_value())
    {
        return std::nullopt;
    }

    const auto* bnInf = bnInfNode.attributes_as_BatchnormInferenceAttributes();
    const auto* pw = pwNode.attributes_as_PointwiseAttributes();
    const auto* bnBwd = bnBwdNode.attributes_as_BatchnormBackwardAttributes();
    if(bnInf == nullptr || pw == nullptr || bnBwd == nullptr)
    {
        return std::nullopt;
    }
    if(bnBwd->peer_stats_tensor_uid() != nullptr && !bnBwd->peer_stats_tensor_uid()->empty())
    {
        return std::nullopt;
    }

    if(pw->operation() != data::PointwiseMode::RELU_BWD || !pw->in_1_tensor_uid().has_value()
       || *pw->in_1_tensor_uid() != bnInf->y_tensor_uid()
       || pw->out_0_tensor_uid() != bnBwd->dy_tensor_uid())
    {
        return std::nullopt;
    }

    const std::set<int64_t> produced = {bnInf->y_tensor_uid(),
                                        pw->out_0_tensor_uid(),
                                        bnBwd->dx_tensor_uid(),
                                        bnBwd->dscale_tensor_uid(),
                                        bnBwd->dbias_tensor_uid()};

    const auto& tensorMap = wrapper.getTensorMap();
    const auto yInfIt = tensorMap.find(bnInf->y_tensor_uid());
    const auto dyVirtIt = tensorMap.find(pw->out_0_tensor_uid());
    if(yInfIt == tensorMap.end() || !detail::epsilonOf(yInfIt->second->data_type()).has_value()
       || dyVirtIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto dyVirtType = dyVirtIt->second->data_type();
    const auto dyVirtEps = detail::epsilonOf(dyVirtType);
    if(!dyVirtEps.has_value())
    {
        return std::nullopt;
    }

    for(const int64_t uid : {bnInf->x_tensor_uid(),
                             bnInf->mean_tensor_uid(),
                             bnInf->inv_variance_tensor_uid(),
                             bnInf->scale_tensor_uid(),
                             bnInf->bias_tensor_uid()})
    {
        if(!isNonProducedGraphInput(wrapper, produced, uid))
        {
            return std::nullopt;
        }
    }

    const auto xIt = tensorMap.find(bnBwd->x_tensor_uid());
    if(xIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto nhw = batchnormNhw(*xIt->second);
    if(!nhw.has_value())
    {
        return std::nullopt;
    }

    if(bnBwd->mean_tensor_uid().has_value() != bnBwd->inv_variance_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    const bool hasSavedStats = bnBwd->mean_tensor_uid().has_value();
    if(!hasSavedStats && *nhw <= 4)
    {
        return std::nullopt;
    }

    const auto xM = graphInputMoments(wrapper, produced, momentsFor, bnBwd->x_tensor_uid());
    const auto scaleM = graphInputMoments(wrapper, produced, momentsFor, bnBwd->scale_tensor_uid());
    if(!xM.has_value() || !scaleM.has_value() || !std::isfinite(xM->variance) || xM->variance < 0.0)
    {
        return std::nullopt;
    }
    const auto rmsX = extractRms(*xM);
    const auto rmsScale = extractRms(*scaleM);
    if(!rmsX.has_value() || !rmsScale.has_value())
    {
        return std::nullopt;
    }

    double rmsInvVar = 1.0;
    double rmsXhat = 1.0;
    if(hasSavedStats)
    {
        const auto meanM
            = graphInputMoments(wrapper, produced, momentsFor, *bnBwd->mean_tensor_uid());
        const auto ivM
            = graphInputMoments(wrapper, produced, momentsFor, *bnBwd->inv_variance_tensor_uid());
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
        rmsInvVar = 1.0 / std::sqrt(xM->variance + 1e-5);
        rmsXhat = 1.0;
    }
    if(!std::isfinite(rmsInvVar) || !std::isfinite(rmsXhat))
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

    double slopeScale = 1.0;
    if(pw->relu_lower_clip_slope().has_value())
    {
        const auto slope = static_cast<double>(*pw->relu_lower_clip_slope());
        if(!std::isfinite(slope))
        {
            return std::nullopt;
        }
        slopeScale = std::max(1.0, std::abs(slope));
    }
    const double rmsDy = *rmsDyIn * slopeScale;
    if(!std::isfinite(rmsDy))
    {
        return std::nullopt;
    }

    sdk::BatchnormOutputKind kind = sdk::BatchnormOutputKind::DX;
    double dyToOutSlope = 0.0;
    if(outputUid == bnBwd->dx_tensor_uid())
    {
        kind = sdk::BatchnormOutputKind::DX;
        dyToOutSlope = *rmsScale * rmsInvVar * (1.0 + rmsXhat);
    }
    else if(outputUid == bnBwd->dscale_tensor_uid())
    {
        kind = sdk::BatchnormOutputKind::DSCALE;
        dyToOutSlope = std::sqrt(static_cast<double>(*nhw)) * rmsXhat;
    }
    else if(outputUid == bnBwd->dbias_tensor_uid())
    {
        kind = sdk::BatchnormOutputKind::DBIAS;
        dyToOutSlope = std::sqrt(static_cast<double>(*nhw));
    }
    else
    {
        return std::nullopt;
    }

    if(!std::isfinite(dyToOutSlope))
    {
        return std::nullopt;
    }

    std::vector<RoundingPoint> roundingPoints;
    if(detail::isNarrowerThanFloat(dyVirtType))
    {
        roundingPoints.push_back(RoundingPoint{*dyVirtEps, rmsDy, dyToOutSlope});
    }
    if(detail::isNarrowerThanFloat(pwNode.compute_data_type())
       && pwNode.compute_data_type() != dyVirtType)
    {
        roundingPoints.push_back(RoundingPoint{*pwComputeEps, rmsDy, dyToOutSlope});
    }

    sdk::BatchnormBackwardToleranceParams params;
    params.kind = kind;
    params.nhw = *nhw;
    params.rmsDy = rmsDy;
    params.rmsScale = *rmsScale;
    params.rmsInvVar = rmsInvVar;
    params.rmsXhat = rmsXhat;
    params.computeInDouble = (bnBwdNode.compute_data_type() == data::DataType::DOUBLE);
    params.roundingPoints = std::move(roundingPoints);
    return params;
}

inline std::optional<BatchnormErrorScale>
    extractInferenceScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                          const InputMomentsLookup& momentsFor,
                          int64_t outputUid,
                          uint32_t primaryIndex,
                          bool withVariance,
                          const std::vector<uint32_t>& pwIndices)
{
    namespace sdk = hipdnn_test_sdk::utilities::batchnorm;

    const auto& infNode = wrapper.getNode(primaryIndex);
    if(!isSupportedNormCompute(infNode.compute_data_type()))
    {
        return std::nullopt;
    }

    int64_t xUid = 0;
    int64_t meanUid = 0;
    int64_t scaleUid = 0;
    int64_t biasUid = 0;
    int64_t yUid = 0;
    int64_t invVarUid = 0;
    int64_t varUid = 0;
    int64_t epsUid = 0;

    if(withVariance)
    {
        const auto* attrs = infNode.attributes_as_BatchnormInferenceAttributesVarianceExt();
        if(attrs == nullptr)
        {
            return std::nullopt;
        }
        xUid = attrs->x_tensor_uid();
        meanUid = attrs->mean_tensor_uid();
        varUid = attrs->variance_tensor_uid();
        scaleUid = attrs->scale_tensor_uid();
        biasUid = attrs->bias_tensor_uid();
        yUid = attrs->y_tensor_uid();
        epsUid = attrs->epsilon_tensor_uid();
    }
    else
    {
        const auto* attrs = infNode.attributes_as_BatchnormInferenceAttributes();
        if(attrs == nullptr)
        {
            return std::nullopt;
        }
        xUid = attrs->x_tensor_uid();
        meanUid = attrs->mean_tensor_uid();
        invVarUid = attrs->inv_variance_tensor_uid();
        scaleUid = attrs->scale_tensor_uid();
        biasUid = attrs->bias_tensor_uid();
        yUid = attrs->y_tensor_uid();
    }

    std::set<int64_t> produced = {yUid};
    for(const uint32_t pwIdx : pwIndices)
    {
        const auto* pw = wrapper.getNode(pwIdx).attributes_as_PointwiseAttributes();
        if(pw == nullptr)
        {
            return std::nullopt;
        }
        produced.insert(pw->out_0_tensor_uid());
    }

    const auto xM = graphInputMoments(wrapper, produced, momentsFor, xUid);
    const auto meanM = graphInputMoments(wrapper, produced, momentsFor, meanUid);
    const auto scaleM = graphInputMoments(wrapper, produced, momentsFor, scaleUid);
    const auto biasM = graphInputMoments(wrapper, produced, momentsFor, biasUid);
    if(!xM.has_value() || !meanM.has_value() || !scaleM.has_value() || !biasM.has_value())
    {
        return std::nullopt;
    }

    const auto rmsX = extractRms(*xM);
    const auto rmsMean = extractRms(*meanM);
    const auto rmsScale = extractRms(*scaleM);
    const auto rmsBias = extractRms(*biasM);
    if(!rmsX.has_value() || !rmsMean.has_value() || !rmsScale.has_value() || !rmsBias.has_value())
    {
        return std::nullopt;
    }

    double rmsInvVar = 1.0;
    std::vector<int64_t> primaryInputUids;
    if(withVariance)
    {
        const auto varM = graphInputMoments(wrapper, produced, momentsFor, varUid);
        const auto epsBn = extractEpsilon(wrapper, produced, momentsFor, epsUid);
        if(!varM.has_value() || !std::isfinite(varM->minVal) || !epsBn.has_value())
        {
            return std::nullopt;
        }
        rmsInvVar = 1.0 / std::sqrt(std::max(0.0, varM->minVal) + *epsBn);
        primaryInputUids = {xUid, meanUid, varUid, scaleUid, biasUid, epsUid};
    }
    else
    {
        const auto ivM = graphInputMoments(wrapper, produced, momentsFor, invVarUid);
        if(!ivM.has_value())
        {
            return std::nullopt;
        }
        const auto ivRms = extractRms(*ivM);
        if(!ivRms.has_value())
        {
            return std::nullopt;
        }
        rmsInvVar = *ivRms;
        primaryInputUids = {xUid, meanUid, invVarUid, scaleUid, biasUid};
    }

    const double rmsXm = std::hypot(*rmsX, *rmsMean);
    const double primarySigma = *rmsScale * rmsInvVar * rmsXm + *rmsBias;
    if(!std::isfinite(rmsInvVar) || !std::isfinite(primarySigma))
    {
        return std::nullopt;
    }

    EpilogueWalkConfig walkConfig;
    walkConfig.primaryNodeIndex = primaryIndex;
    walkConfig.primaryOutputUid = yUid;
    walkConfig.primaryInputUids = std::move(primaryInputUids);
    walkConfig.primarySigma = primarySigma;
    walkConfig.gradedOutputUid = outputUid;
    walkConfig.allowBackwardActivations = false;

    auto walkResult = FusedPointwiseEpilogueWalker::walk(wrapper, momentsFor, walkConfig);
    if(!walkResult.has_value() || !std::isfinite(walkResult->outputScale))
    {
        return std::nullopt;
    }

    sdk::BatchnormInferenceToleranceParams params;
    params.rmsX = *rmsX;
    params.rmsMean = *rmsMean;
    params.rmsInvVar = rmsInvVar;
    params.rmsScale = *rmsScale;
    params.rmsBias = *rmsBias;
    params.outputScale = std::abs(walkResult->outputScale);
    params.withVariance = withVariance;
    params.computeInDouble
        = (infNode.compute_data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE);
    params.roundingPoints = std::move(walkResult->roundingPoints);
    return params;
}

inline std::optional<BatchnormErrorScale>
    extractTrainingScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                         const InputMomentsLookup& momentsFor,
                         int64_t outputUid,
                         uint32_t primaryIndex,
                         const std::vector<uint32_t>& pwIndices)
{
    namespace sdk = hipdnn_test_sdk::utilities::batchnorm;

    const auto& trainNode = wrapper.getNode(primaryIndex);
    if(!isSupportedNormCompute(trainNode.compute_data_type()))
    {
        return std::nullopt;
    }

    const auto* attrs = trainNode.attributes_as_BatchnormAttributes();
    if(attrs == nullptr)
    {
        return std::nullopt;
    }
    if(attrs->peer_stats_tensor_uid() != nullptr && !attrs->peer_stats_tensor_uid()->empty())
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto xIt = tensorMap.find(attrs->x_tensor_uid());
    if(xIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto nhw = batchnormNhw(*xIt->second);
    if(!nhw.has_value() || *nhw <= 4)
    {
        return std::nullopt;
    }

    std::set<int64_t> auxOutputUids;
    const auto addAux = [&](const flatbuffers::Optional<int64_t>& optUid) {
        if(optUid.has_value())
        {
            auxOutputUids.insert(*optUid);
        }
    };
    addAux(attrs->mean_tensor_uid());
    addAux(attrs->inv_variance_tensor_uid());
    addAux(attrs->next_running_mean_tensor_uid());
    addAux(attrs->next_running_variance_tensor_uid());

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
    const auto epsBn = extractEpsilon(wrapper, produced, momentsFor, attrs->epsilon_tensor_uid());
    if(!xM.has_value() || !scaleM.has_value() || !biasM.has_value() || !epsBn.has_value()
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
        = (trainNode.compute_data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE);

    const auto makeAuxParams = [&](sdk::BatchnormOutputKind kind) {
        sdk::BatchnormTrainingToleranceParams params;
        params.kind = kind;
        params.nhw = *nhw;
        params.rmsX = *rmsX;
        params.varX = xM->variance;
        params.rmsScale = *rmsScale;
        params.rmsBias = *rmsBias;
        params.epsilonBn = *epsBn;
        params.outputScale = 1.0;
        params.computeInDouble = computeInDouble;
        return params;
    };

    if(attrs->mean_tensor_uid().has_value() && outputUid == *attrs->mean_tensor_uid())
    {
        return makeAuxParams(sdk::BatchnormOutputKind::MEAN);
    }
    if(attrs->inv_variance_tensor_uid().has_value()
       && outputUid == *attrs->inv_variance_tensor_uid())
    {
        return makeAuxParams(sdk::BatchnormOutputKind::INV_VARIANCE);
    }
    if(attrs->next_running_mean_tensor_uid().has_value()
       && outputUid == *attrs->next_running_mean_tensor_uid())
    {
        return makeAuxParams(sdk::BatchnormOutputKind::NEXT_RUNNING_MEAN);
    }
    if(attrs->next_running_variance_tensor_uid().has_value()
       && outputUid == *attrs->next_running_variance_tensor_uid())
    {
        return makeAuxParams(sdk::BatchnormOutputKind::NEXT_RUNNING_VARIANCE);
    }

    std::vector<int64_t> primaryInputUids = {attrs->x_tensor_uid(),
                                             attrs->scale_tensor_uid(),
                                             attrs->bias_tensor_uid(),
                                             attrs->epsilon_tensor_uid()};
    for(const auto& optUid : {attrs->prev_running_mean_tensor_uid(),
                              attrs->prev_running_variance_tensor_uid(),
                              attrs->momentum_tensor_uid()})
    {
        if(optUid.has_value())
        {
            primaryInputUids.push_back(*optUid);
        }
    }

    const double primarySigma = *rmsScale + *rmsBias;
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

    sdk::BatchnormTrainingToleranceParams params;
    params.kind = sdk::BatchnormOutputKind::Y;
    params.nhw = *nhw;
    params.rmsX = *rmsX;
    params.varX = xM->variance;
    params.rmsScale = *rmsScale;
    params.rmsBias = *rmsBias;
    params.epsilonBn = *epsBn;
    params.outputScale = std::abs(walkResult->outputScale);
    params.computeInDouble = computeInDouble;
    params.roundingPoints = std::move(walkResult->roundingPoints);
    return params;
}

inline std::optional<BatchnormErrorScale> extractStandaloneBackwardScale(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
    const InputMomentsLookup& momentsFor,
    int64_t outputUid)
{
    namespace sdk = hipdnn_test_sdk::utilities::batchnorm;

    const auto& bwdNode = wrapper.getNode(0);
    if(!isSupportedNormCompute(bwdNode.compute_data_type()))
    {
        return std::nullopt;
    }

    const auto* attrs = bwdNode.attributes_as_BatchnormBackwardAttributes();
    if(attrs == nullptr)
    {
        return std::nullopt;
    }
    if(attrs->peer_stats_tensor_uid() != nullptr && !attrs->peer_stats_tensor_uid()->empty())
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto xIt = tensorMap.find(attrs->x_tensor_uid());
    if(xIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto nhw = batchnormNhw(*xIt->second);
    if(!nhw.has_value())
    {
        return std::nullopt;
    }

    if(attrs->mean_tensor_uid().has_value() != attrs->inv_variance_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    const bool hasSavedStats = attrs->mean_tensor_uid().has_value();
    if(!hasSavedStats && *nhw <= 4)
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
        rmsInvVar = 1.0 / std::sqrt(xM->variance + 1e-5);
        rmsXhat = 1.0;
    }
    if(!std::isfinite(rmsInvVar) || !std::isfinite(rmsXhat))
    {
        return std::nullopt;
    }

    sdk::BatchnormOutputKind kind = sdk::BatchnormOutputKind::DX;
    if(outputUid == attrs->dx_tensor_uid())
    {
        kind = sdk::BatchnormOutputKind::DX;
    }
    else if(outputUid == attrs->dscale_tensor_uid())
    {
        kind = sdk::BatchnormOutputKind::DSCALE;
    }
    else if(outputUid == attrs->dbias_tensor_uid())
    {
        kind = sdk::BatchnormOutputKind::DBIAS;
    }
    else
    {
        return std::nullopt;
    }

    sdk::BatchnormBackwardToleranceParams params;
    params.kind = kind;
    params.nhw = *nhw;
    params.rmsDy = *rmsDy;
    params.rmsScale = *rmsScale;
    params.rmsInvVar = rmsInvVar;
    params.rmsXhat = rmsXhat;
    params.computeInDouble
        = (bwdNode.compute_data_type() == hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE);
    return params;
}

template <typename OutputType>
std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> batchnormOutputToleranceAs(
    const BatchnormErrorScale& scale,
    const hipdnn_test_sdk::utilities::batchnorm::BatchnormToleranceCoefficients& coeffs)
{
    namespace sdk = hipdnn_test_sdk::utilities::batchnorm;
    return std::visit(
        [&](const auto& params) -> std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> {
            using Params = std::decay_t<decltype(params)>;
            if constexpr(std::is_same_v<Params, sdk::BatchnormInferenceToleranceParams>)
            {
                return sdk::calculateBatchnormInferenceOutputTolerance<OutputType>(params, coeffs);
            }
            else if constexpr(std::is_same_v<Params, sdk::BatchnormTrainingToleranceParams>)
            {
                return sdk::calculateBatchnormTrainingOutputTolerance<OutputType>(params, coeffs);
            }
            else
            {
                return sdk::calculateBatchnormBackwardOutputTolerance<OutputType>(params, coeffs);
            }
        },
        scale);
}

} // namespace batchnorm_detail

/// Computes the error scale of `outputUid` for a batch normalization forward (inference or
/// training, with optional fused forward pointwise epilogue on `y`) or backward graph (standalone
/// or `BatchnormInference -> Pointwise(RELU_BWD) -> BatchnormBackward`).
inline std::optional<BatchnormErrorScale>
    batchnormErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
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

    std::vector<uint32_t> bnInfIndices;
    std::vector<uint32_t> bnInfVarIndices;
    std::vector<uint32_t> bnTrainIndices;
    std::vector<uint32_t> bnBwdIndices;
    std::vector<uint32_t> pwIndices;

    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        switch(wrapper.getNode(i).attributes_type())
        {
        case data::NodeAttributes::BatchnormInferenceAttributes:
            bnInfIndices.push_back(i);
            break;
        case data::NodeAttributes::BatchnormInferenceAttributesVarianceExt:
            bnInfVarIndices.push_back(i);
            break;
        case data::NodeAttributes::BatchnormAttributes:
            bnTrainIndices.push_back(i);
            break;
        case data::NodeAttributes::BatchnormBackwardAttributes:
            bnBwdIndices.push_back(i);
            break;
        case data::NodeAttributes::PointwiseAttributes:
            pwIndices.push_back(i);
            break;
        default:
            return std::nullopt;
        }
    }

    if(wrapper.nodeCount() == 3 && bnInfIndices.size() == 1 && pwIndices.size() == 1
       && bnBwdIndices.size() == 1)
    {
        return batchnorm_detail::extractInfReluBwdBwdScale(
            wrapper, momentsFor, outputUid, bnInfIndices[0], pwIndices[0], bnBwdIndices[0]);
    }

    if((bnInfIndices.size() + bnInfVarIndices.size()) == 1 && bnTrainIndices.empty()
       && bnBwdIndices.empty())
    {
        const bool withVariance = (bnInfVarIndices.size() == 1);
        const uint32_t primaryIndex = withVariance ? bnInfVarIndices[0] : bnInfIndices[0];
        return batchnorm_detail::extractInferenceScale(
            wrapper, momentsFor, outputUid, primaryIndex, withVariance, pwIndices);
    }

    if(bnTrainIndices.size() == 1 && bnInfIndices.empty() && bnInfVarIndices.empty()
       && bnBwdIndices.empty())
    {
        return batchnorm_detail::extractTrainingScale(
            wrapper, momentsFor, outputUid, bnTrainIndices[0], pwIndices);
    }

    if(wrapper.nodeCount() == 1 && bnBwdIndices.size() == 1)
    {
        return batchnorm_detail::extractStandaloneBackwardScale(wrapper, momentsFor, outputUid);
    }

    return std::nullopt;
}

/// Computes the dynamic tolerance for a batch normalization output tensor of `outputType`, or
/// nullopt when `outputType` is not modeled or the SDK calculation throws a range/argument error.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> batchnormOutputTolerance(
    const BatchnormErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::batchnorm::BatchnormToleranceCoefficients& coeffs = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    try
    {
        switch(outputType)
        {
        case DataType::HALF:
            return batchnorm_detail::batchnormOutputToleranceAs<hipdnn_data_sdk::types::half>(
                scale, coeffs);
        case DataType::BFLOAT16:
            return batchnorm_detail::batchnormOutputToleranceAs<hipdnn_data_sdk::types::bfloat16>(
                scale, coeffs);
        case DataType::FLOAT:
            return batchnorm_detail::batchnormOutputToleranceAs<float>(scale, coeffs);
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
