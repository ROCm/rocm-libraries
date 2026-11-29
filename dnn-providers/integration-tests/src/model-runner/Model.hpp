// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "model-runner/Positions.hpp"

namespace hipdnn_integration_tests::model_runner
{

enum class Usage : std::uint8_t
{
    Common = 0,
    Rare = 1,
    Fringe = 2
};

struct AxisValue
{
    std::string id;
    Usage usage = Usage::Common;
};

struct Axis
{
    std::string id;
    std::vector<AxisValue> values;
    int baseValue = -1;
};

// One value index per axis. INACTIVE marks an axis that the case does not hold.
using Case = std::vector<int>;
inline constexpr int INACTIVE = -1;

struct Model
{
    std::string operation;
    std::vector<Axis> axes;
    TierCounts tierCounts{};
    std::uint64_t seed = 0;
    std::uint64_t generatorVersion = 0;
    // The first axis whose id starts with "dtype"; it names the case. -1 when there is none.
    int dtypeAxis = -1;

    int axisIndex(const std::string& id) const;
    Case baseCase() const;
};

// Sets dtypeAxis from the axis ids.
void assignDtypeAxis(Model& model);

std::uint64_t caseKeyOf(const Model& model, const Case& c);

// <operation>.<dtype value>_<key16>
std::string caseName(const Model& model, const Case& c, std::uint64_t key);

// axis=value pairs of the held axes, in model order, joined by commas.
std::string caseValues(const Model& model, const Case& c);

} // namespace hipdnn_integration_tests::model_runner
