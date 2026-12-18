// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

struct TensorShape
{
    std::vector<std::int64_t> dims;
    std::vector<std::int64_t> strides;
    std::string dtype;
};

// Evaluates the variables, tensors and bindings of one case. Values are computed on first use.
class CaseScope
{
public:
    CaseScope(const Model& model, const Case& c);

    // Throws std::runtime_error for an unknown name, a cycle, or a variable that has no value
    // for the case.
    std::int64_t variable(const std::string& name) const;

    // std::nullopt when the tensor's condition does not hold. Throws std::runtime_error when a
    // dimension is not positive or a stride is negative.
    std::optional<TensorShape> tensor(const TensorDef& def) const;

    // The JSON text of a binding, or "absent". Throws std::runtime_error when the binding has no
    // value for the case.
    std::string binding(const Binding& def) const;

    // The integers of a binding that holds a list for this case, else no value.
    std::optional<std::vector<std::int64_t>> bindingList(const Binding& def) const;

    const Case& values() const
    {
        return _case;
    }

private:
    const Model& _model;
    const Case& _case;
    mutable std::vector<std::optional<std::int64_t>> _values;
    mutable std::vector<bool> _busy;
};

// The model's cost of the case. Throws std::runtime_error when the model has no cost, or when
// the cost cannot be evaluated.
std::int64_t caseCost(const Model& model, const Case& c);

// True when a case of this cost is within the limit. A negative cost counts as within it.
inline bool costFits(std::int64_t cost, std::uint64_t limit)
{
    return cost < 0 || static_cast<std::uint64_t>(cost) <= limit;
}

} // namespace hipdnn_integration_tests::model_runner
