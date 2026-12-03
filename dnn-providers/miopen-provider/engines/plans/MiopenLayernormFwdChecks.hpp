// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include <hipdnn_flatbuffers_sdk/data_objects/layernorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>

namespace miopen_plugin::layernorm_fwd_applicability
{

struct LayernormFwdConfig
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType; // x, scale, bias, y
    int64_t outer; // product of x dims [0, rank - k)
    int64_t inner; // product of x dims [rank - k, rank)
    size_t xyBytes;
    size_t affineBytes;
    size_t statBytes;
    int64_t xUid;
    int64_t scaleUid;
    int64_t biasUid;
    int64_t yUid;
    std::optional<int64_t> meanUid; // set only for a stored (non-virtual) mean
    std::optional<int64_t> invVarianceUid; // set only for a stored (non-virtual) inv_variance
    hipdnn_plugin_sdk::ScalarOperand epsilon;
};

LayernormFwdConfig resolve(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);
bool isSupported(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

} // namespace miopen_plugin::layernorm_fwd_applicability
