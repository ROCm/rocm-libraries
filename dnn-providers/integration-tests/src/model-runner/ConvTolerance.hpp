// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>

#include "harness/TestSettings.hpp"
#include "harness/tolerance/ConvDynamicTolerance.hpp"

namespace hipdnn_integration_tests::model_runner
{

// The dynamic tolerance of one convolution output, with the coefficients that `settings` sets for
// the direction of the scale's convolution, the output type and the device architecture
// ([conv_<direction>_tolerance.<type>], or its table for `arch`); the SDK's values when there is
// no settings file. Nullopt when the output type is not modeled.
inline std::optional<hipdnn_test_sdk::utilities::conv::AbsRelTolerance>
    convToleranceFor(const tolerance::ConvErrorScale& scale,
                     hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                     const TestSettings* settings,
                     const std::string& arch)
{
    namespace sdk = hipdnn_test_sdk::utilities::conv;
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    if(settings == nullptr)
    {
        return tolerance::convOutputTolerance(scale, outputType);
    }

    std::string_view typeName;
    switch(outputType)
    {
    case DataType::HALF:
        typeName = "half";
        break;
    case DataType::BFLOAT16:
        typeName = "bfloat16";
        break;
    case DataType::FLOAT:
        typeName = "float";
        break;
    default:
        return std::nullopt;
    }
    const auto direction = std::visit(
        [](const auto& convScale) {
            using Scale = std::decay_t<decltype(convScale)>;
            if constexpr(std::is_same_v<Scale, sdk::ConvFpropErrorScale>)
            {
                return ConvToleranceDirection::FWD;
            }
            else if constexpr(std::is_same_v<Scale, sdk::ConvDgradErrorScale>)
            {
                return ConvToleranceDirection::DGRAD;
            }
            else
            {
                return ConvToleranceDirection::WRW;
            }
        },
        scale);
    return tolerance::convOutputTolerance(
        scale, outputType, settings->convToleranceCoefficients(direction, typeName, arch));
}

} // namespace hipdnn_integration_tests::model_runner
