// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesMatmul.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Error scale of one matmul output, including its fused pointwise epilogue rounding points.
struct MatmulErrorScale
{
    uint64_t k = 0;
    double sigma0 = 0.0;
    std::vector<hipdnn_test_sdk::utilities::RoundingPoint> roundingPoints;
};

/// Computes the error scale of `outputUid` for a graph containing exactly one float-accumulating
/// MatmulAttributes node and optional fused forward pointwise epilogue nodes.
inline std::optional<MatmulErrorScale>
    matmulErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                     const InputMomentsLookup& momentsFor,
                     int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;

    bool hasMatmul = false;
    uint32_t matmulIndex = 0;
    int64_t aUid = 0;
    int64_t bUid = 0;
    int64_t cUid = 0;
    std::set<int64_t> produced;
    std::set<int64_t> consumed;

    for(uint32_t i = 0; i < wrapper.nodeCount(); ++i)
    {
        const auto& node = wrapper.getNode(i);
        if(node.attributes_type() == data::NodeAttributes::MatmulAttributes)
        {
            if(hasMatmul || node.compute_data_type() != data::DataType::FLOAT)
            {
                return std::nullopt;
            }
            const auto* attrs = node.attributes_as_MatmulAttributes();
            if(attrs == nullptr)
            {
                return std::nullopt;
            }
            hasMatmul = true;
            matmulIndex = i;
            aUid = attrs->a_tensor_uid();
            bUid = attrs->b_tensor_uid();
            cUid = attrs->c_tensor_uid();
            produced.insert(cUid);
            consumed.insert(aUid);
            consumed.insert(bUid);
        }
        else if(node.attributes_type() == data::NodeAttributes::PointwiseAttributes)
        {
            if(!detail::epsilonOf(node.compute_data_type()).has_value())
            {
                return std::nullopt;
            }
            const auto* attrs = node.attributes_as_PointwiseAttributes();
            if(attrs == nullptr || !detail::hasModeledSlope(*attrs)
               || detail::isBackwardActivation(attrs->operation()))
            {
                return std::nullopt;
            }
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

    if(!hasMatmul)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    for(const auto uid : produced)
    {
        if(consumed.count(uid) == 0)
        {
            continue;
        }
        const auto it = tensorMap.find(uid);
        if(it == tensorMap.end() || !detail::epsilonOf(it->second->data_type()).has_value())
        {
            return std::nullopt;
        }
    }

    const auto aIt = tensorMap.find(aUid);
    const auto bIt = tensorMap.find(bUid);
    if(aIt == tensorMap.end() || bIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto* aDims = aIt->second->dims();
    const auto* bDims = bIt->second->dims();
    if(aDims == nullptr || bDims == nullptr || aDims->size() < 2 || bDims->size() < 2)
    {
        return std::nullopt;
    }
    const auto hasPositiveExtents = [](const flatbuffers::Vector<int64_t>& dims) {
        return std::all_of(dims.begin(), dims.end(), [](int64_t extent) { return extent > 0; });
    };
    if(!hasPositiveExtents(*aDims) || !hasPositiveExtents(*bDims))
    {
        return std::nullopt;
    }
    const int64_t aCols = aDims->Get(aDims->size() - 1);
    const int64_t bRows = bDims->Get(bDims->size() - 2);
    if(aCols != bRows || aCols <= 0)
    {
        return std::nullopt;
    }
    const auto k = static_cast<uint64_t>(aCols);

    const auto aMoments = graphInputMoments(wrapper, produced, momentsFor, aUid);
    const auto bMoments = graphInputMoments(wrapper, produced, momentsFor, bUid);
    if(!aMoments || !bMoments || (aMoments->constant && bMoments->constant)
       || aMoments->meanSquare < 0.0 || bMoments->meanSquare < 0.0)
    {
        return std::nullopt;
    }

    const double sigma
        = std::sqrt(static_cast<double>(k) * aMoments->meanSquare * bMoments->meanSquare);
    if(!std::isfinite(sigma))
    {
        return std::nullopt;
    }

    EpilogueWalkConfig walkConfig;
    walkConfig.primaryNodeIndex = matmulIndex;
    walkConfig.primaryOutputUid = cUid;
    walkConfig.primaryInputUids = {aUid, bUid};
    walkConfig.primarySigma = sigma;
    walkConfig.gradedOutputUid = outputUid;
    walkConfig.allowBackwardActivations = false;

    auto walkResult = FusedPointwiseEpilogueWalker::walk(wrapper, momentsFor, walkConfig);
    if(!walkResult.has_value())
    {
        return std::nullopt;
    }

    const double sigma0 = sigma * std::abs(walkResult->outputScale);
    if(!std::isfinite(sigma0))
    {
        return std::nullopt;
    }

    return MatmulErrorScale{k, sigma0, std::move(walkResult->roundingPoints)};
}

/// Computes the dynamic tolerance for a matmul output tensor of `outputType`, or nullopt when
/// `outputType` is not modeled or the SDK calculation throws a range/argument error.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> matmulOutputTolerance(
    const MatmulErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::matmul::MatmulToleranceCoefficients& coeffs = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    namespace sdk = hipdnn_test_sdk::utilities::matmul;
    try
    {
        switch(outputType)
        {
        case DataType::HALF:
            return sdk::calculateMatmulOutputTolerance<hipdnn_data_sdk::types::half>(
                scale.k, scale.sigma0, scale.roundingPoints, coeffs);
        case DataType::BFLOAT16:
            return sdk::calculateMatmulOutputTolerance<hipdnn_data_sdk::types::bfloat16>(
                scale.k, scale.sigma0, scale.roundingPoints, coeffs);
        case DataType::FLOAT:
            return sdk::calculateMatmulOutputTolerance<float>(
                scale.k, scale.sigma0, scale.roundingPoints, coeffs);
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
