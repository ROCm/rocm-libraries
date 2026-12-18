// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/CaseScope.hpp"

#include <stdexcept>

namespace hipdnn_integration_tests::model_runner
{

CaseScope::CaseScope(const Model& model, const Case& c)
    : _model(model)
    , _case(c)
    , _values(model.variables.size())
    , _busy(model.variables.size(), false)
{
}

std::int64_t CaseScope::variable(const std::string& name) const
{
    const int index = _model.variableIndex(name);
    if(index < 0)
    {
        throw std::runtime_error("unknown variable '" + name + "'");
    }
    const auto i = static_cast<std::size_t>(index);
    if(_values[i])
    {
        return *_values[i];
    }
    if(_busy[i])
    {
        throw std::runtime_error("variable '" + name + "' depends on itself");
    }
    const Variable& def = _model.variables[i];
    const ShapeExpr* expr = def.expr ? &*def.expr : nullptr;
    if(def.axis >= 0)
    {
        const int v = _case[static_cast<std::size_t>(def.axis)];
        if(v != INACTIVE && def.byValue[static_cast<std::size_t>(v)])
        {
            expr = &*def.byValue[static_cast<std::size_t>(v)];
        }
    }
    if(expr == nullptr)
    {
        throw std::runtime_error("variable '" + name + "' has no value for this case");
    }
    _busy[i] = true;
    const std::int64_t value = expr->evaluate([this](const std::string& n) { return variable(n); });
    _busy[i] = false;
    _values[i] = value;
    return value;
}

std::optional<TensorShape> CaseScope::tensor(const TensorDef& def) const
{
    if(!conditionHolds(def.when, _case))
    {
        return std::nullopt;
    }
    const auto lookup = [this](const std::string& n) { return variable(n); };
    TensorShape shape;
    const std::vector<ShapeExpr>* dims = &def.dims;
    if(def.dimsAxis >= 0)
    {
        const int v = _case[static_cast<std::size_t>(def.dimsAxis)];
        if(v == INACTIVE || def.dimsByValue[static_cast<std::size_t>(v)].empty())
        {
            throw std::runtime_error("tensor " + def.id + ": no dims for the case's value of "
                                     + _model.axes[static_cast<std::size_t>(def.dimsAxis)].id);
        }
        dims = &def.dimsByValue[static_cast<std::size_t>(v)];
    }
    for(const ShapeExpr& d : *dims)
    {
        const std::int64_t value = d.evaluate(lookup);
        if(value <= 0)
        {
            throw std::runtime_error("tensor " + def.id + ": dimension '" + d.text() + "' is "
                                     + std::to_string(value));
        }
        shape.dims.push_back(value);
    }
    if(def.strides.size() == 1 && def.strides[0].isStrides())
    {
        shape.strides = def.strides[0].evaluateStrides(shape.dims, lookup);
    }
    else
    {
        for(const ShapeExpr& s : def.strides)
        {
            shape.strides.push_back(s.evaluate(lookup));
        }
    }
    if(shape.strides.size() != shape.dims.size())
    {
        throw std::runtime_error("tensor " + def.id + ": strides and dims differ in length");
    }
    for(const std::int64_t s : shape.strides)
    {
        if(s < 0)
        {
            throw std::runtime_error("tensor " + def.id + ": negative stride");
        }
    }
    std::string valueId = def.dtypeValue;
    if(def.dtypeAxis >= 0)
    {
        const int v = _case[static_cast<std::size_t>(def.dtypeAxis)];
        if(v == INACTIVE)
        {
            throw std::runtime_error("tensor " + def.id + ": data-type axis "
                                     + _model.axes[static_cast<std::size_t>(def.dtypeAxis)].id
                                     + " is not held");
        }
        valueId = _model.axes[static_cast<std::size_t>(def.dtypeAxis)]
                      .values[static_cast<std::size_t>(v)]
                      .id;
    }
    const auto it = _model.dataTypes.find(valueId);
    if(it == _model.dataTypes.end())
    {
        throw std::runtime_error("tensor " + def.id + ": data type '" + valueId
                                 + "' is not in data_types");
    }
    shape.dtype = it->second;
    return shape;
}

std::optional<std::vector<std::int64_t>> CaseScope::bindingList(const Binding& def) const
{
    if(def.axis < 0)
    {
        return std::nullopt;
    }
    const int v = _case[static_cast<std::size_t>(def.axis)];
    if(v == INACTIVE || !def.listByValue[static_cast<std::size_t>(v)])
    {
        return std::nullopt;
    }
    std::vector<std::int64_t> values;
    for(const ShapeExpr& e : *def.listByValue[static_cast<std::size_t>(v)])
    {
        values.push_back(e.evaluate([this](const std::string& n) { return variable(n); }));
    }
    return values;
}

std::string CaseScope::binding(const Binding& def) const
{
    if(def.axis >= 0)
    {
        const int v = _case[static_cast<std::size_t>(def.axis)];
        if(v != INACTIVE && def.byValue[static_cast<std::size_t>(v)])
        {
            return *def.byValue[static_cast<std::size_t>(v)];
        }
        if(const auto list = bindingList(def); list.has_value())
        {
            std::string text = "[";
            for(const std::int64_t value : *list)
            {
                text += (text.size() > 1 ? ", " : "") + std::to_string(value);
            }
            return text + "]";
        }
    }
    if(def.fallback)
    {
        return *def.fallback;
    }
    if(!def.expr)
    {
        throw std::runtime_error("binding '" + def.id + "' has no value for this case");
    }
    return std::to_string(def.expr->evaluate([this](const std::string& n) { return variable(n); }));
}

std::int64_t caseCost(const Model& model, const Case& c)
{
    if(!model.cost)
    {
        throw std::runtime_error("model " + model.operation + " has no cost");
    }
    const CaseScope scope(model, c);
    return model.cost->evaluate([&scope](const std::string& n) { return scope.variable(n); });
}

} // namespace hipdnn_integration_tests::model_runner
