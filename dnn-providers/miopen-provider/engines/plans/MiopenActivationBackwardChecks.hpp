// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>

namespace miopen_plugin::activation_backward_applicability
{

bool isSupported(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

int64_t flatElementCount(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor);
size_t activationAlignment(hipdnn_flatbuffers_sdk::data_objects::DataType dtype, int64_t count);
size_t workspaceSize(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode,
                     hipdnn_flatbuffers_sdk::data_objects::DataType dtype,
                     int64_t count);

} // namespace miopen_plugin::activation_backward_applicability
