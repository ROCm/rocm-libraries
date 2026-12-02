// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>

#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_plugin_sdk/interfaces/IPlanBuilder.hpp>

namespace miopen_plugin::unary_activation_applicability
{

// WORKAROUND_ISSUE_16023: ABS and IDENTITY run their matched dense tensors as one {1, 1, 1, N}
// MIOpen view instead of the graph's dims and strides (see Workarounds.hpp).
bool usesFlatDescriptors(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode);

// N of a flat-view tensor. Throws unless every dim is positive and the product stays within
// INT32_MAX, which is checked before each multiply.
int32_t
    checkedFlatElementCount(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor);

// Applicability for every unary pointwise activation this provider supports:
// single-node graph, only PointwiseAttributes, fp32 compute type, a supported
// pointwise mode with valid parameters, then the IO-tensor checks of that mode.
bool isSupported(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

} // namespace miopen_plugin::unary_activation_applicability
