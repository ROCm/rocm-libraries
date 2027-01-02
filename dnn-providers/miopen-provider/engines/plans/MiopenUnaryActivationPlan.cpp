// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <vector>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "MiopenUtils.hpp"
#include "Workarounds.hpp"
#include "engines/plans/MiopenUnaryActivationChecks.hpp"
#include "engines/plans/MiopenUnaryActivationPlan.hpp"

namespace miopen_plugin
{

namespace
{

MiopenTensor createPlanTensor(
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    int64_t uid)
{
    if constexpr(WORKAROUND_ISSUE_16023_FLAT_VIEW)
    {
        const auto& tensor = miopen_utils::findTensorAttributes(tensorMap, uid);
        const int64_t count = unary_activation_applicability::checkedFlatElementCount(tensor);
        return {uid,
                tensor.data_type(),
                std::vector<int64_t>{1, 1, 1, count},
                std::vector<int64_t>{count, count, count, 1}};
    }
    else
    {
        return miopen_utils::createTensor(tensorMap, uid);
    }
}

} // namespace

MiopenUnaryActivationPlan::MiopenUnaryActivationPlan(
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap)
    : _input(createPlanTensor(tensorMap, attributes.in_0_tensor_uid()))
    , _output(createPlanTensor(tensorMap, attributes.out_0_tensor_uid()))
    , _activation(attributes)
{
}

size_t MiopenUnaryActivationPlan::getWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle) const
{
    return 0;
}

void MiopenUnaryActivationPlan::execute(const HipdnnMiopenHandle& handle,
                                        const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                        uint32_t numDeviceBuffers,
                                        [[maybe_unused]] void* workspace) const
{
    const auto inputBuffer
        = hipdnn_plugin_sdk::findDeviceBuffer(_input.uid(), deviceBuffers, numDeviceBuffers);
    const auto outputBuffer
        = hipdnn_plugin_sdk::findDeviceBuffer(_output.uid(), deviceBuffers, numDeviceBuffers);

    float alpha = 1.0f;
    float beta = 0.0f;

    THROW_ON_MIOPEN_FAILURE(miopenActivationForward(handle.miopenHandle,
                                                    _activation.activationDescriptor(),
                                                    &alpha,
                                                    _input.tensorDescriptor(),
                                                    inputBuffer.ptr,
                                                    &beta,
                                                    _output.tensorDescriptor(),
                                                    outputBuffer.ptr));
}

const MiopenTensor& MiopenUnaryActivationPlan::input() const
{
    return _input;
}

const MiopenTensor& MiopenUnaryActivationPlan::output() const
{
    return _output;
}

} // namespace miopen_plugin
