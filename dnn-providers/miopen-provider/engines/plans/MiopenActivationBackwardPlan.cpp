// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/plans/MiopenActivationBackwardPlan.hpp"

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "MiopenUtils.hpp"

namespace miopen_plugin
{
namespace
{
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;

int64_t resolveXUid(const PointwiseAttributes& attributes)
{
    if(const auto uid = attributes.in_1_tensor_uid())
    {
        return *uid;
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "Activation backward is missing in_1_tensor_uid");
}

MiopenTensor flatten(const TensorAttributes& tensor, int64_t count)
{
    // The driver-command logger reads four dimensions even for packed
    // activations. Keep height one to preserve the flat invoker cache key.
    return MiopenTensor(
        tensor.uid(), tensor.data_type(), {1, 1, 1, count}, {count, count, count, 1});
}

// MIOpen's own byte size of a descriptor: its element count times the size of its data type.
size_t tensorBytes(const MiopenTensor& tensor)
{
    size_t bytes = 0;
    THROW_ON_MIOPEN_FAILURE(miopenGetTensorNumBytes(tensor.tensorDescriptor(), &bytes));
    return bytes;
}

void* requiredBuffer(int64_t uid, const hipdnnPluginDeviceBuffer_t* buffers, uint32_t count)
{
    void* pointer = hipdnn_plugin_sdk::findDeviceBuffer(uid, buffers, count).ptr;
    if(pointer == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "Null activation backward binding");
    }
    return pointer;
}
} // namespace

MiopenActivationBackwardParams::MiopenActivationBackwardParams(
    const PointwiseAttributes& attributes, const TensorMap& tensorMap)
    : MiopenActivationBackwardParams(
          attributes,
          tensorMap,
          miopen_utils::findTensorAttributes(tensorMap, resolveXUid(attributes)))
{
}

MiopenActivationBackwardParams::MiopenActivationBackwardParams(
    const PointwiseAttributes& attributes, const TensorMap& tensorMap, const TensorAttributes& x)
    : _dy(flatten(miopen_utils::findTensorAttributes(tensorMap, attributes.in_0_tensor_uid()),
                  miopen_utils::elementCount(x)))
    , _x(flatten(x, miopen_utils::elementCount(x)))
    , _dx(flatten(miopen_utils::findTensorAttributes(tensorMap, attributes.out_0_tensor_uid()),
                  miopen_utils::elementCount(x)))
    , _activation(attributes)
    , _workspaceSize(attributes.operation() == PointwiseMode::RELU_BWD ? 0u : tensorBytes(_x))
{
}

const MiopenTensor& MiopenActivationBackwardParams::dy() const
{
    return _dy;
}

const MiopenTensor& MiopenActivationBackwardParams::x() const
{
    return _x;
}

const MiopenTensor& MiopenActivationBackwardParams::dx() const
{
    return _dx;
}

const MiopenActivationDescriptor& MiopenActivationBackwardParams::activation() const
{
    return _activation;
}

size_t MiopenActivationBackwardParams::workspaceSize() const
{
    return _workspaceSize;
}

MiopenActivationBackwardPlan::MiopenActivationBackwardPlan(MiopenActivationBackwardParams&& params)
    : _params(std::move(params))
{
}

size_t MiopenActivationBackwardPlan::getWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle) const
{
    return _params.workspaceSize();
}

void MiopenActivationBackwardPlan::execute(const HipdnnMiopenHandle& handle,
                                           const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                           uint32_t numDeviceBuffers,
                                           void* workspace) const
{
    const auto* dy = requiredBuffer(_params.dy().uid(), deviceBuffers, numDeviceBuffers);
    const auto* x = requiredBuffer(_params.x().uid(), deviceBuffers, numDeviceBuffers);
    auto* dx = requiredBuffer(_params.dx().uid(), deviceBuffers, numDeviceBuffers);
    const auto workspaceSize = _params.workspaceSize();
    // Overlapping buffers are the caller's responsibility and are not checked: the scratch must
    // not overlap the IO tensors, and dx may only share the exact buffer of dy or x.
    if(workspaceSize != 0 && workspace == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "Activation backward requires a workspace");
    }

    const float one = 1.0f;
    const float zero = 0.0f;
    const auto activation = _params.activation().activationDescriptor();
    const auto xDesc = _params.x().tensorDescriptor();
    // The ReLU-family derivative consumes x, but the native kernel also loads y.
    // Supply x as y for those modes; sigmoid and tanh need a forward result.
    const void* y = x;
    if(workspaceSize != 0)
    {
        THROW_ON_MIOPEN_FAILURE(miopenActivationForward(
            handle.miopenHandle, activation, &one, xDesc, x, &zero, xDesc, workspace));
        y = workspace;
    }
    THROW_ON_MIOPEN_FAILURE(miopenActivationBackward(handle.miopenHandle,
                                                     activation,
                                                     &one,
                                                     xDesc,
                                                     y,
                                                     _params.dy().tensorDescriptor(),
                                                     dy,
                                                     xDesc,
                                                     x,
                                                     &zero,
                                                     _params.dx().tensorDescriptor(),
                                                     dx));
}
} // namespace miopen_plugin
