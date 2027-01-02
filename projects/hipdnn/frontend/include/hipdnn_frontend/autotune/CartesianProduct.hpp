// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file CartesianProduct.hpp
 * @brief Cartesian product generation for knob sweep autotuning
 *
 * Provides a function to compute the Cartesian product of knob sweep axes,
 * used by add_engine_sweep() to expand an EngineSweepSpec into individual
 * plan specs. Includes configurable safety limits to prevent combinatorial
 * explosion.
 */

#pragma once

#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/Logging.hpp>
#include <hipdnn_frontend/autotune/PlanSpec.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace hipdnn_frontend
{
namespace autotune
{

/// Maximum number of combinations before returning an error
static constexpr size_t CARTESIAN_PRODUCT_LIMIT_ERROR = 10000;

/// Threshold for logging a warning about large Cartesian products
static constexpr size_t CARTESIAN_PRODUCT_LIMIT_WARNING = 1000;

namespace detail
{

inline Error computeCartesianProduct(const std::vector<KnobSweepAxis>& axes,
                                     std::vector<std::vector<KnobSetting>>& result)
{
    result.clear();

    if(axes.empty())
    {
        result.emplace_back(); // One empty combination (Cartesian product identity)
        return {ErrorCode::OK, ""};
    }

    size_t totalCombinations = 1;
    for(const auto& axis : axes)
    {
        // An axis with no values produces an empty product. Checked first so the
        // overflow guard below never divides by a zero axis size.
        if(axis.values.empty())
        {
            return {ErrorCode::OK, ""};
        }
        if(totalCombinations > CARTESIAN_PRODUCT_LIMIT_ERROR / axis.values.size())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Cartesian product exceeds limit of "
                        + std::to_string(CARTESIAN_PRODUCT_LIMIT_ERROR) + " combinations"};
        }
        totalCombinations *= axis.values.size();
    }

    if(totalCombinations > CARTESIAN_PRODUCT_LIMIT_WARNING)
    {
        HIPDNN_FE_LOG_WARN("Cartesian product produces " + std::to_string(totalCombinations)
                           + " combinations (warning threshold: "
                           + std::to_string(CARTESIAN_PRODUCT_LIMIT_WARNING) + ")");
    }

    result.reserve(totalCombinations);

    result.emplace_back();

    for(const auto& axis : axes)
    {
        std::vector<std::vector<KnobSetting>> expanded;
        expanded.reserve(result.size() * axis.values.size());

        for(const auto& existing : result)
        {
            for(const auto& value : axis.values)
            {
                auto combo = existing;
                combo.emplace_back(axis.knobId, value);
                expanded.push_back(std::move(combo));
            }
        }

        result = std::move(expanded);
    }

    return {ErrorCode::OK, ""};
}

} // namespace detail
} // namespace autotune
} // namespace hipdnn_frontend
