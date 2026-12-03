// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>

#include <hipdnn_flatbuffers_sdk/data_objects/rmsnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>

namespace miopen_plugin::rmsnorm_fwd_applicability
{

struct RMSNormFwdConfig
{
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType;
    int64_t outer;
    int64_t inner;
    int64_t xUid;
    int64_t scaleUid;
    int64_t yUid;
    std::optional<int64_t> invRmsUid;
    hipdnn_plugin_sdk::ScalarOperand epsilon;
};

const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes&
    getCheckedAttributes(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

RMSNormFwdConfig
    resolve(const hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes& attrs,
            const std::unordered_map<int64_t,
                                     const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
                tensors);

// Throws BAD_PARAM with the first reason the graph cannot be served.
RMSNormFwdConfig resolve(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

// Logs the decline reason and returns false rather than throwing.
bool isSupported(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

} // namespace miopen_plugin::rmsnorm_fwd_applicability
