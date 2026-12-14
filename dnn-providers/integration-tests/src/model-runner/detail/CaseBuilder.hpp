// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{

// An axis and the value it must hold. INACTIVE asks for the axis to be absent.
using Assignment = std::pair<int, int>;

struct BuildLimits
{
    // Values above this usage are not picked by the builder (fixed assignments may be).
    Usage maxUsage = Usage::Fringe;
    // Largest number of settings that may differ from the base; -1 means no limit.
    int maxChanges = -1;
};

// Builds a valid case from the base: applies fixed assignments, makes child axes consistent
// with their parents, and changes other axes until no rule is broken. A parent of a fixed child
// keeps every value that holds the child, so a rule can still move it within that set.
class CaseBuilder
{
public:
    CaseBuilder(const Model& model, const Case& base);

    // Returns false when no valid case was found. `attempt` 0 tries axes in model order;
    // other values shuffle the repair order.
    bool build(const std::vector<Assignment>& fixed,
               const BuildLimits& limits,
               std::uint64_t attempt,
               Case& out) const;

    // Tries attempts 0 .. attempts - 1.
    bool buildWithRetries(const std::vector<Assignment>& fixed,
                          const BuildLimits& limits,
                          std::uint64_t attempts,
                          Case& out) const;

    // Sets the children of every axis to agree with the parent values. Newly held axes take
    // the base value, else the first value within `maxUsage`. Returns false when an axis in
    // `locked` would change.
    bool normalize(Case& c, const std::vector<bool>& locked, Usage maxUsage) const;

    const Case& base() const
    {
        return _base;
    }

private:
    struct Constraints;

    bool constrain(const std::vector<Assignment>& fixed,
                   Usage maxUsage,
                   Constraints& constraints,
                   Case& c) const;
    bool settle(Case& c, const Constraints& constraints, Usage maxUsage) const;
    int pickValue(int axis, Usage maxUsage, const std::vector<bool>* allowed) const;
    int pickWithFallback(int axis, Usage maxUsage, const std::vector<bool>* allowed) const;

    const Model& _model;
    Case _base;
};

} // namespace hipdnn_integration_tests::model_runner::detail
