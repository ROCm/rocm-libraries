// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesCommon.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>

#include "harness/TestSettings.hpp"
#include "harness/tolerance/BatchnormDynamicTolerance.hpp"
#include "harness/tolerance/ConvDynamicTolerance.hpp"
#include "harness/tolerance/DynamicToleranceCommon.hpp"
#include "harness/tolerance/LayernormDynamicTolerance.hpp"
#include "harness/tolerance/MatmulDynamicTolerance.hpp"
#include "harness/tolerance/PointwiseDynamicTolerance.hpp"
#include "harness/tolerance/RMSNormDynamicTolerance.hpp"
#include "harness/tolerance/ReductionDynamicTolerance.hpp"
#include "harness/tolerance/ResampleDynamicTolerance.hpp"
#include "harness/tolerance/SdpaDynamicTolerance.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Optional lookup returning finite non-negative max|ref| of an output tensor on demand.
using ReferenceMaxAbsLookup = std::function<std::optional<double>(
    int64_t outputUid, hipdnn_flatbuffers_sdk::data_objects::DataType outputType)>;

/// Single-point code switches to swap SDPA forward or backward back to pure O(1) input-physics
/// tolerances (skipping O(N) reference-output max|ref| scans) without modifying TOML files or
/// SDK formulas. Flip either constant to `false` to disable hybrid tightening for that direction.
/// All other 16 modeled operations are always pure O(1) and never invoke ReferenceMaxAbsLookup.
inline constexpr bool K_ENABLE_SDPA_FWD_REF_HYBRID = true;
inline constexpr bool K_ENABLE_SDPA_BWD_REF_HYBRID = true;

/// Computes and caches dynamic tolerances for modeled graph outputs, routing each output to its
/// operation-specific model and consulting `TestSettings` for engine-configured coefficients.
class DynamicToleranceDispatcher
{
public:
    DynamicToleranceDispatcher(
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
        InputMomentsLookup momentsFor,
        const TestSettings* settings,
        std::string arch,
        ReferenceMaxAbsLookup refMaxAbsFor = {})
        : _wrapper(wrapper)
        , _momentsFor(std::move(momentsFor))
        , _settings(settings)
        , _arch(std::move(arch))
        , _refMaxAbsFor(std::move(refMaxAbsFor))
    {
    }

    std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance>
        toleranceFor(int64_t outputUid, hipdnn_flatbuffers_sdk::data_objects::DataType outputType)
    {
        const auto typeName = toleranceTypeName(outputType);
        if(!typeName.has_value())
        {
            return std::nullopt;
        }

        auto scaleIt = _scales.find(outputUid);
        if(scaleIt == _scales.end())
        {
            scaleIt = _scales.emplace(outputUid, computeScale(outputUid)).first;
        }

        const auto coeffsFor
            = [&](OpToleranceKind kind) -> hipdnn_test_sdk::utilities::OpToleranceCoefficients {
            if(_settings == nullptr)
            {
                return {};
            }
            return _settings->opToleranceCoefficients(kind, *typeName, _arch);
        };

        return std::visit(
            [&](const auto& scale) -> std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> {
                using Scale = std::decay_t<decltype(scale)>;
                if constexpr(std::is_same_v<Scale, std::monostate>)
                {
                    return std::nullopt;
                }
                else if constexpr(std::is_same_v<Scale, ConvErrorScale>)
                {
                    const auto kind = std::visit(
                        [](const auto& convScale) {
                            using CScale = std::decay_t<decltype(convScale)>;
                            if constexpr(std::is_same_v<
                                             CScale,
                                             hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale>)
                            {
                                return OpToleranceKind::CONV_FWD;
                            }
                            else if constexpr(std::is_same_v<CScale,
                                                             hipdnn_test_sdk::utilities::conv::
                                                                 ConvDgradErrorScale>)
                            {
                                return OpToleranceKind::CONV_DGRAD;
                            }
                            else
                            {
                                return OpToleranceKind::CONV_WRW;
                            }
                        },
                        scale);
                    return convOutputTolerance(scale, outputType, coeffsFor(kind));
                }
                else if constexpr(std::is_same_v<Scale, MatmulErrorScale>)
                {
                    return matmulOutputTolerance(
                        scale, outputType, coeffsFor(OpToleranceKind::MATMUL));
                }
                else if constexpr(std::is_same_v<Scale, ReductionErrorScale>)
                {
                    return reductionOutputTolerance(
                        scale, outputType, coeffsFor(OpToleranceKind::REDUCTION));
                }
                else if constexpr(std::is_same_v<Scale, ResampleErrorScale>)
                {
                    const auto kind = scale.isForward ? OpToleranceKind::RESAMPLE_FWD
                                                      : OpToleranceKind::RESAMPLE_BWD;
                    return resampleOutputTolerance(scale, outputType, coeffsFor(kind));
                }
                else if constexpr(std::is_same_v<Scale, BatchnormErrorScale>)
                {
                    const auto kind = std::visit(
                        [](const auto& bnScale) {
                            using BScale = std::decay_t<decltype(bnScale)>;
                            if constexpr(std::is_same_v<BScale,
                                                        hipdnn_test_sdk::utilities::batchnorm::
                                                            BatchnormInferenceToleranceParams>)
                            {
                                return OpToleranceKind::BATCHNORM_INF;
                            }
                            else if constexpr(std::is_same_v<BScale,
                                                             hipdnn_test_sdk::utilities::batchnorm::
                                                                 BatchnormTrainingToleranceParams>)
                            {
                                return OpToleranceKind::BATCHNORM_TRAIN;
                            }
                            else
                            {
                                return OpToleranceKind::BATCHNORM_BWD;
                            }
                        },
                        scale);
                    return batchnormOutputTolerance(scale, outputType, coeffsFor(kind));
                }
                else if constexpr(std::is_same_v<Scale, LayernormErrorScale>)
                {
                    const auto kind
                        = std::holds_alternative<
                              hipdnn_test_sdk::utilities::layernorm::LayernormFwdToleranceParams>(
                              scale)
                              ? OpToleranceKind::LAYERNORM_FWD
                              : OpToleranceKind::LAYERNORM_BWD;
                    return layernormOutputTolerance(scale, outputType, coeffsFor(kind));
                }
                else if constexpr(std::is_same_v<Scale, RMSNormErrorScale>)
                {
                    const auto kind
                        = std::holds_alternative<
                              hipdnn_test_sdk::utilities::rmsnorm::RMSNormFwdToleranceParams>(scale)
                              ? OpToleranceKind::RMSNORM_FWD
                              : OpToleranceKind::RMSNORM_BWD;
                    return rmsnormOutputTolerance(scale, outputType, coeffsFor(kind));
                }
                else if constexpr(std::is_same_v<Scale, SdpaErrorScale>)
                {
                    if(std::holds_alternative<
                           hipdnn_test_sdk::utilities::sdpa::SdpaFwdToleranceParams>(scale))
                    {
                        const auto& fwdParams
                            = std::get<hipdnn_test_sdk::utilities::sdpa::SdpaFwdToleranceParams>(
                                scale);
                        const auto fwdCoeffs
                            = _settings != nullptr
                                  ? _settings->sdpaFwdToleranceCoefficients(*typeName, _arch)
                                  : hipdnn_test_sdk::utilities::sdpa::
                                        SdpaFwdToleranceCoefficients{};
                        std::optional<double> refMaxAbs;
                        if constexpr(K_ENABLE_SDPA_FWD_REF_HYBRID)
                        {
                            if(fwdCoeffs.hasRefLambdaFor(fwdParams.kind))
                            {
                                refMaxAbs = resolveRefMaxAbs(outputUid, outputType);
                            }
                        }
                        return sdpaFwdOutputTolerance(fwdParams, outputType, fwdCoeffs, refMaxAbs);
                    }
                    const auto& bwdParams
                        = std::get<hipdnn_test_sdk::utilities::sdpa::SdpaBwdToleranceParams>(scale);
                    const auto bwdCoeffs
                        = _settings != nullptr
                              ? _settings->sdpaBwdToleranceCoefficients(*typeName, _arch)
                              : hipdnn_test_sdk::utilities::sdpa::SdpaBwdToleranceCoefficients{};
                    std::optional<double> refMaxAbs;
                    if constexpr(K_ENABLE_SDPA_BWD_REF_HYBRID)
                    {
                        if(bwdCoeffs.hasRefLambdaFor(bwdParams.kind))
                        {
                            refMaxAbs = resolveRefMaxAbs(outputUid, outputType);
                        }
                    }
                    return sdpaBwdOutputTolerance(bwdParams, outputType, bwdCoeffs, refMaxAbs);
                }
                else
                {
                    return pointwiseOutputTolerance(
                        scale, outputType, coeffsFor(OpToleranceKind::POINTWISE));
                }
            },
            scaleIt->second);
    }

private:
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& _wrapper;
    InputMomentsLookup _momentsFor;
    const TestSettings* _settings;
    std::string _arch;
    ReferenceMaxAbsLookup _refMaxAbsFor;
    using CachedErrorScale = std::variant<std::monostate,
                                          ConvErrorScale,
                                          MatmulErrorScale,
                                          ReductionErrorScale,
                                          ResampleErrorScale,
                                          BatchnormErrorScale,
                                          LayernormErrorScale,
                                          RMSNormErrorScale,
                                          PointwiseErrorScale,
                                          SdpaErrorScale>;

    CachedErrorScale computeScale(int64_t outputUid) const
    {
        if(auto scale = convErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return std::move(*scale);
        }
        if(auto scale = matmulErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return std::move(*scale);
        }
        if(auto scale = reductionErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return *scale;
        }
        if(auto scale = resampleErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return *scale;
        }
        if(auto scale = batchnormErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return std::move(*scale);
        }
        if(auto scale = layernormErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return std::move(*scale);
        }
        if(auto scale = rmsnormErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return std::move(*scale);
        }
        if(auto scale = sdpaErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return *scale;
        }
        if(auto scale = pointwiseErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return *scale;
        }
        return std::monostate{};
    }

    std::optional<double>
        resolveRefMaxAbs(int64_t outputUid,
                         hipdnn_flatbuffers_sdk::data_objects::DataType outputType)
    {
        if(!_refMaxAbsFor)
        {
            return std::nullopt;
        }
        const auto cachedRef = _refMaxAbsCache.find(outputUid);
        if(cachedRef != _refMaxAbsCache.end())
        {
            return cachedRef->second;
        }
        const auto refMaxAbs = _refMaxAbsFor(outputUid, outputType);
        _refMaxAbsCache.emplace(outputUid, refMaxAbs);
        return refMaxAbs;
    }

    std::map<int64_t, CachedErrorScale> _scales;
    std::map<int64_t, std::optional<double>> _refMaxAbsCache;
};

} // namespace hipdnn_integration_tests::tolerance
