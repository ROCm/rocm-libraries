// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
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
        }
        else if(node.attributes_type() == data::NodeAttributes::PointwiseAttributes)
        {
            const auto* attrs = node.attributes_as_PointwiseAttributes();
            if(attrs == nullptr)
            {
                return std::nullopt;
            }
            produced.insert(attrs->out_0_tensor_uid());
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
/// `outputType` is not modeled; SDK range/argument errors propagate.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> matmulOutputTolerance(
    const MatmulErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::matmul::MatmulToleranceCoefficients& coeffs = {})
{
    namespace sdk = hipdnn_test_sdk::utilities::matmul;
    return detail::dispatchOutputTolerance(outputType, [&](auto tag) {
        using OutputType = typename decltype(tag)::type;
        return sdk::calculateMatmulOutputTolerance<OutputType>(
            scale.k, scale.sigma0, scale.roundingPoints, coeffs);
    });
}

} // namespace hipdnn_integration_tests::tolerance
