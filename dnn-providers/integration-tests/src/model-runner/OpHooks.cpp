// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/OpHooks.hpp"

#include "model-runner/ops/Ops.hpp"

namespace hipdnn_integration_tests::model_runner
{

const OpHooks* findOpHooks(const std::string& operation)
{
    if(operation == "SdpaFwd" || operation == "SdpaBwd")
    {
        return &ops::sdpaHooks();
    }
    return nullptr;
}

const TensorDef* findTensor(const Model& model, const std::string& id)
{
    for(const TensorDef& t : model.tensors)
    {
        if(t.id == id)
        {
            return &t;
        }
    }
    return nullptr;
}

} // namespace hipdnn_integration_tests::model_runner
