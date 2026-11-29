// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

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

} // namespace hipdnn_integration_tests::model_runner
