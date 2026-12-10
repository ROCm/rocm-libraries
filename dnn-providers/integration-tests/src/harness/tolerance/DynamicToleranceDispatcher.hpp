// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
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

/// Computes and caches dynamic tolerances for modeled graph outputs, routing each output to its
/// operation-specific model and consulting `TestSettings` for engine-configured coefficients.
class DynamicToleranceDispatcher
{
public:
    DynamicToleranceDispatcher(
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
        InputMomentsLookup momentsFor,
        const TestSettings* settings,
        std::string arch)
        : _wrapper(wrapper)
        , _momentsFor(std::move(momentsFor))
        , _settings(settings)
        , _arch(std::move(arch))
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
                    const auto kind
                        = std::holds_alternative<
                              hipdnn_test_sdk::utilities::sdpa::SdpaFwdToleranceParams>(scale)
                              ? OpToleranceKind::SDPA_FWD
                              : OpToleranceKind::SDPA_BWD;
                    return sdpaOutputTolerance(scale, outputType, coeffsFor(kind));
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
            return std::move(*scale);
        }
        if(auto scale = resampleErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return std::move(*scale);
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
            return std::move(*scale);
        }
        if(auto scale = pointwiseErrorScale(_wrapper, _momentsFor, outputUid))
        {
            return std::move(*scale);
        }
        return std::monostate{};
    }

    std::map<int64_t, CachedErrorScale> _scales;
};

} // namespace hipdnn_integration_tests::tolerance
