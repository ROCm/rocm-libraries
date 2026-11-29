// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Generator.hpp"

namespace hipdnn_integration_tests::model_runner
{

EnumerationGenerator::EnumerationGenerator(const Model& model)
    : _model(model)
    , _current(model.axes.size(), 0)
    , _done(model.axes.empty())
{
}

bool EnumerationGenerator::next(Case& out)
{
    if(_done)
    {
        return false;
    }
    out = _current;
    std::size_t a = _model.axes.size();
    while(a > 0)
    {
        --a;
        if(static_cast<std::size_t>(++_current[a]) < _model.axes[a].values.size())
        {
            return true;
        }
        _current[a] = 0;
    }
    _done = true;
    return true;
}

} // namespace hipdnn_integration_tests::model_runner
