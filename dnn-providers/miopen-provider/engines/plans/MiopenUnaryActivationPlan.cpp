// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <vector>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "MiopenUtils.hpp"
#include "engines/plans/MiopenUnaryActivationPlan.hpp"

namespace miopen_plugin
{

namespace
{

MiopenTensor createPlanTensor(
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    int64_t uid,
    std::optional<int32_t> flatElementCount)
{
    if(!flatElementCount.has_value())
    {
        return miopen_utils::createTensor(tensorMap, uid);
    }
    const auto& tensor = miopen_utils::findTensorAttributes(tensorMap, uid);
    const int64_t count = *flatElementCount;
    return {uid,
            tensor.data_type(),
            std::vector<int64_t>{1, 1, 1, count},
            std::vector<int64_t>{count, count, count, 1}};
}

size_t tensorBytes(const MiopenTensor& tensor)
{
    size_t bytes = 0;
    THROW_ON_MIOPEN_FAILURE(miopenGetTensorNumBytes(tensor.tensorDescriptor(), &bytes));
    return bytes;
}

// Throws unless both addresses are non-null and the two `spanBytes` ranges starting there are
// disjoint. Ranges that only touch are disjoint; an exact alias is not.
void checkFlatSpans(uintptr_t inputAddress, uintptr_t outputAddress, size_t spanBytes)
{
    if(inputAddress == 0 || outputAddress == 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unary activation: input and output device buffers must not be null");
    }

    // Both ranges have the same length, so they are disjoint exactly when their starts are at
    // least one range apart. The distance is taken without forming an end address.
    const uintptr_t distance = inputAddress > outputAddress ? inputAddress - outputAddress
                                                            : outputAddress - inputAddress;
    if(distance < spanBytes)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unary activation: input and output device buffers overlap");
    }
}

} // namespace

MiopenUnaryActivationPlan::MiopenUnaryActivationPlan(
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& attributes,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    std::optional<int32_t> flatElementCount)
    : _input(createPlanTensor(tensorMap, attributes.in_0_tensor_uid(), flatElementCount))
    , _output(createPlanTensor(tensorMap, attributes.out_0_tensor_uid(), flatElementCount))
    , _activation(attributes)
    , _flatSpanBytes(flatElementCount.has_value() ? std::optional<size_t>(tensorBytes(_input))
                                                  : std::nullopt)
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

    // A flat view is launched as one contiguous range per tensor, which is only correct when
    // the two ranges do not overlap.
    if(_flatSpanBytes.has_value())
    {
        checkFlatSpans(reinterpret_cast<uintptr_t>(inputBuffer.ptr),
                       reinterpret_cast<uintptr_t>(outputBuffer.ptr),
                       *_flatSpanBytes);
    }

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

} // namespace miopen_plugin
