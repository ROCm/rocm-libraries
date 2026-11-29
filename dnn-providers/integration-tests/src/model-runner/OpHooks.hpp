// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "model-runner/CaseScope.hpp"
#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Outputs whose positions at or past a per-batch length are not compared.
struct LiveRowsSpec
{
    std::int64_t uid = 0;
    std::int64_t axis = 0;
    std::int64_t lengthsUid = 0;
};

// What an operation adds to a case beyond the model: template values that are not integers,
// fill recipes of index tensors, and live rows.
struct CaseExtras
{
    // Template value name to JSON literal text.
    std::map<std::string, std::string> bindings;
    // Tensor uid to a fill recipe, as the "inputs" metadata of a bundle case holds it.
    std::map<std::int64_t, nlohmann::json> inputs;
    std::vector<LiveRowsSpec> liveRows;
};

class OpHooks
{
public:
    virtual ~OpHooks() = default;

    // Throws std::runtime_error when the case cannot be completed.
    virtual CaseExtras extras(const Model& model, const CaseScope& scope, std::uint64_t key) const
        = 0;
};

// The hooks of a model operation, or nullptr when the operation has none.
const OpHooks* findOpHooks(const std::string& operation);

// The tensor with this id, or nullptr.
const TensorDef* findTensor(const Model& model, const std::string& id);

} // namespace hipdnn_integration_tests::model_runner
