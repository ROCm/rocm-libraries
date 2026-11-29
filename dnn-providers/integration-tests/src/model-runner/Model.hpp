// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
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
    // A child axis is held only when its parent holds a value marked true here.
    int parent = -1;
    std::vector<bool> activatingParentValues;
};

// A case breaks the rule when every term matches: the axis is held and its value is marked.
struct ForbidRule
{
    std::string id;
    std::vector<std::pair<int, std::vector<bool>>> terms;
};

// Axes that count as one setting.
struct AxisGroup
{
    std::string id;
    std::vector<int> axes;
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
    std::vector<ForbidRule> rules;
    std::vector<AxisGroup> groups;

    // Filled by finalizeModel().
    std::vector<int> topoOrder;
    std::vector<std::vector<int>> children;
    std::vector<std::vector<int>> rulesOfAxis;
    // A dead value is forbidden by a one-term rule; no valid case holds it.
    std::vector<std::vector<bool>> dead;
    std::vector<int> settingOfAxis;
    std::vector<std::vector<int>> settingAxes;

    int axisIndex(const std::string& id) const;
    Case baseCase() const;
};

// Sets dtypeAxis from the axis ids.
void assignDtypeAxis(Model& model);

// Adds a "requires" rule as a forbid rule: when every `when` term matches, `axis` must hold
// a value marked in `allowed`.
void addRequiresRule(Model& model,
                     const std::string& id,
                     std::vector<std::pair<int, std::vector<bool>>> when,
                     int axis,
                     const std::vector<bool>& allowed);

// Fills the derived fields. Throws std::runtime_error on a parent cycle or an invalid base.
void finalizeModel(Model& model);

bool ruleMatches(const ForbidRule& rule, const Case& c);

// Index of the first broken rule, or -1.
int firstViolatedRule(const Model& model, const Case& c);

// True when no rule that names `axis` is broken.
bool rulesOfAxisHold(const Model& model, const Case& c, int axis);

// True when an axis of the setting holds a value in both c and base, and the values differ.
// An axis that only one of them holds does not count.
bool settingDiffers(const Model& model, const Case& c, const Case& base, int setting);

// Number of settings (a group counts once) that differ from base.
std::size_t settingChanges(const Model& model, const Case& c, const Case& base);

std::uint64_t caseKeyOf(const Model& model, const Case& c);

// <operation>.<dtype value>_<key16>
std::string caseName(const Model& model, const Case& c, std::uint64_t key);

// axis=value pairs of the held axes, in model order, joined by commas.
std::string caseValues(const Model& model, const Case& c);

} // namespace hipdnn_integration_tests::model_runner
