// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>

#include "model-runner/Coverage.hpp"
#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Produces the ordered case list one case at a time, from position 0.
class CaseGenerator
{
public:
    virtual ~CaseGenerator() = default;

    // Writes the next case to `out`. Returns false when the list has no more cases.
    virtual bool next(Case& out) = 0;

    // Name of the step that produced the last case; empty for a generator with one step.
    virtual const char* phase() const
    {
        return "";
    }
};

// Every combination of axis values, the last axis changing fastest.
class EnumerationGenerator : public CaseGenerator
{
public:
    explicit EnumerationGenerator(const Model& model);

    bool next(Case& out) override;

private:
    const Model& _model;
    Case _current;
    bool _done = false;
};

// G-PLAN: from the base, pairwise over common values, then over common and rare values,
// then 3-way over common and rare values, then the remaining valid pairs, then a
// usage-weighted random fill with no repeated keys. `pairs` gives the valid pairs.
std::unique_ptr<CaseGenerator> makePlanGenerator(const Model& model, const PairCoverage& pairs);

// G-POC: every case changes at most 3 settings from the base (an axis group counts as one
// setting); the limit rises only for a pair that needs more. Pairwise over settings with
// common values, then common and rare, then all; then one change at a time from the base;
// then a usage-weighted random fill of cases that change 1 to 3 settings.
std::unique_ptr<CaseGenerator> makePocGenerator(const Model& model);

// Random sampling with rule rejection. Case i depends only on (seed, i).
std::unique_ptr<CaseGenerator> makeRandomGenerator(const Model& model, std::uint64_t seed);

} // namespace hipdnn_integration_tests::model_runner
