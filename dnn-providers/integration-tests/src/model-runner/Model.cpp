// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Model.hpp"

#include <utility>

#include "model-runner/CaseKey.hpp"

namespace hipdnn_integration_tests::model_runner
{

int Model::axisIndex(const std::string& id) const
{
    for(std::size_t a = 0; a < axes.size(); ++a)
    {
        if(axes[a].id == id)
        {
            return static_cast<int>(a);
        }
    }
    return -1;
}

Case Model::baseCase() const
{
    Case c(axes.size(), INACTIVE);
    for(std::size_t a = 0; a < axes.size(); ++a)
    {
        c[a] = axes[a].baseValue;
    }
    return c;
}

void assignDtypeAxis(Model& model)
{
    model.dtypeAxis = -1;
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        if(model.axes[a].id.rfind("dtype", 0) == 0)
        {
            model.dtypeAxis = static_cast<int>(a);
            return;
        }
    }
}

std::uint64_t caseKeyOf(const Model& model, const Case& c)
{
    std::vector<std::pair<std::string, std::string>> pairs;
    pairs.reserve(model.axes.size());
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        if(c[a] != INACTIVE)
        {
            pairs.emplace_back(model.axes[a].id,
                               model.axes[a].values[static_cast<std::size_t>(c[a])].id);
        }
    }
    return caseKey(std::move(pairs));
}

std::string caseName(const Model& model, const Case& c, std::uint64_t key)
{
    std::string dtype = "none";
    if(model.dtypeAxis >= 0)
    {
        const auto a = static_cast<std::size_t>(model.dtypeAxis);
        if(c[a] != INACTIVE)
        {
            dtype = model.axes[a].values[static_cast<std::size_t>(c[a])].id;
        }
    }
    return model.operation + "." + dtype + "_" + toHex16(key);
}

std::string caseValues(const Model& model, const Case& c)
{
    std::string out;
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        if(c[a] == INACTIVE)
        {
            continue;
        }
        if(!out.empty())
        {
            out += ',';
        }
        out += model.axes[a].id;
        out += '=';
        out += model.axes[a].values[static_cast<std::size_t>(c[a])].id;
    }
    return out;
}

} // namespace hipdnn_integration_tests::model_runner
