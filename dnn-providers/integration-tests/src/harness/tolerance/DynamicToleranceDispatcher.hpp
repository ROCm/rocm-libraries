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
#include "harness/tolerance/ConvDynamicTolerance.hpp"
#include "harness/tolerance/DynamicToleranceCommon.hpp"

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

        auto convIt = _convScales.find(outputUid);
        if(convIt == _convScales.end())
        {
            convIt
                = _convScales.emplace(outputUid, convErrorScale(_wrapper, _momentsFor, outputUid))
                      .first;
        }
        if(convIt->second.has_value())
        {
            hipdnn_test_sdk::utilities::OpToleranceCoefficients coefficients;
            if(_settings != nullptr)
            {
                const auto kind = std::visit(
                    [](const auto& s) {
                        using Scale = std::decay_t<decltype(s)>;
                        if constexpr(std::is_same_v<
                                         Scale,
                                         hipdnn_test_sdk::utilities::conv::ConvFpropErrorScale>)
                        {
                            return OpToleranceKind::CONV_FWD;
                        }
                        else if constexpr(std::is_same_v<Scale,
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
                    *convIt->second);
                coefficients = _settings->opToleranceCoefficients(kind, *typeName, _arch);
            }
            return convOutputTolerance(*convIt->second, outputType, coefficients);
        }

        return std::nullopt;
    }

private:
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& _wrapper;
    InputMomentsLookup _momentsFor;
    const TestSettings* _settings;
    std::string _arch;
    std::map<int64_t, std::optional<ConvErrorScale>> _convScales;
};

} // namespace hipdnn_integration_tests::tolerance
