// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>

namespace miopen_plugin::tensor_applicability
{

using TensorMap
    = std::unordered_map<int64_t, const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>;

// Returns the whole-byte element size for byte-addressed DataTypes, or std::nullopt
// for UNSET, sub-byte/scale types (FP4, INT4, FP6, FP8_E8M0), or unknown values.
std::optional<int64_t> elementByteSize(hipdnn_flatbuffers_sdk::data_objects::DataType dataType);

// Throws HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM) if any tensor in
// tensorMap sets ragged_offset_tensor_uid (no virtual or pass-by-value exemption).
void validateNoRaggedTensors(const TensorMap& tensorMap);

// Throws HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM) if any non-virtual,
// non-pass-by-value tensor in tensorMap has an unsupported dtype or an alignment
// that is not a positive multiple of std::max(minAlignment, *elementByteSize(dtype)).
// Pass minAlignment == 1 for element-size alignment, 4 for 4-byte floor, 16 for 16-byte floor.
void validateTensorAlignments(const TensorMap& tensorMap, int64_t minAlignment);

// Runs validateNoRaggedTensors and validateTensorAlignments, logging any decline
// reason at INFO level with logPrefix and returning false.
bool isGraphRaggedAndAlignmentSupported(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    int64_t minAlignment,
    const char* logPrefix);

} // namespace miopen_plugin::tensor_applicability
