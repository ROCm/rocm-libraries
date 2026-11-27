// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/plans/MiopenPointwiseTensorChecks.hpp"
#include "MiopenUtils.hpp"

#include <optional>

#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

namespace miopen_plugin::pointwise_applicability
{

void validatePointwiseIoTensors(
    std::initializer_list<const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*> tensors,
    const std::string& opName)
{
    using DataType = hipdnn_flatbuffers_sdk::data_objects::DataType;

    std::optional<DataType> commonDtype;

    for(const auto* tensor : tensors)
    {
        if(tensor->virtual_())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, opName + ": tensors must be non-virtual");
        }

        if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                opName + ": does not support pass-by-value tensors");
        }

        const auto dtype = tensor->data_type();
        if(dtype != DataType::FLOAT && dtype != DataType::HALF)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                opName + ": only FLOAT and HALF IO dtypes are supported");
        }

        if(!commonDtype.has_value())
        {
            commonDtype = dtype;
        }
        else if(*commonDtype != dtype)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                opName + ": all tensors must have the same data type");
        }

        const auto* dims = tensor->dims();
        const auto* strides = tensor->strides();

        if(dims == nullptr || strides == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, opName + ": tensor dims or strides are null");
        }

        if(dims->size() != strides->size())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, opName + ": tensor dims and strides size mismatch");
        }
    }
}

// Validates the ReLU-family parameters (lower clip, upper clip, lower clip slope) of a node
// whose mode is RELU_FWD or RELU_BWD. Throws when the combination cannot be mapped
// onto a MIOpen activation.
//
// NOTE: Keep the branch order below identical to the RELU_FWD/RELU_BWD arm of
// MiopenUtils::mapPointwiseModeToMiopenActivation. If this check accepts a parameter
// combination that the mapping cannot represent, MIOpen may silently execute the op as a
// standard ReLU, leading to incorrect results.
void checkReluParamsSupported(
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes& attrs)
{
    const auto lowerClip = attrs.relu_lower_clip();
    const auto upperClip = attrs.relu_upper_clip();
    const bool leaky = miopen_utils::hasLeakyReluSlope(attrs);

    if(lowerClip && upperClip)
    {
        // Clamp. MIOpen's CLAMP floors at lower_clip and has no slope parameter, and this
        // branch wins over the leaky one below, so a non-zero slope would be silently dropped
        // and the op would compute a flat floor instead of a ramp.
        if(leaky)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Relu plan builder: clamp with a non-zero relu_lower_clip_slope is not "
                "supported");
        }
        return; // Clamp
    }
    if(upperClip)
    {
        // Clipped ReLU is likewise flat below the knee, so the same reasoning applies.
        if(leaky)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Relu plan builder: clipped relu with a non-zero relu_lower_clip_slope is not "
                "supported");
        }
        return; // Clipped ReLU
    }
    if(leaky)
    {
        // Leaky ReLU. MIOpen's LEAKYRELU is parameterized by slope alone, with the knee fixed
        // at 0; it cannot represent a non-zero lower_clip (a shifted knee). Accepting such a
        // combination here would silently drop the lower_clip and produce incorrect results, so
        // decline it instead.
        if(lowerClip && *lowerClip != 0.f)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Relu plan builder: leaky relu (relu_lower_clip_slope) with a non-zero "
                "lower_clip is not supported");
        }
        return; // Leaky ReLU
    }
    // A non-zero lower_clip alone maps to CLAMP with no upper bound. Otherwise this is a
    // standard ReLU (including lower_clip == 0.0, which is a no-op lower clip).
}

} // namespace miopen_plugin::pointwise_applicability
