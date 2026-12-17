// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>

namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability
{

struct ConvFwdBiasResAddActivConfig
{
    const hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes* convAttr{nullptr};
    const hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes* activAttr{nullptr};
    hipdnn_flatbuffers_sdk::data_objects::DataType dataType{
        hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET};
    int groupCount{1};
    int64_t xUid{0};
    std::vector<int64_t> xDims;
    int64_t wUid{0};
    std::vector<int64_t> wDims;
    int64_t zUid{0};
    std::vector<int64_t> zDims;
    int64_t biasUid{0};
    int64_t outputChannels{0};
    int64_t yUid{0};
    std::vector<int64_t> yDims;
    float alpha2{1.0f};
};

// Resolves a 4-node ConvFwd + Add(z) + Add(bias) + ReLU (either ADD order, alpha2 = 1.0) or
// 5-node ConvFwd + Mul(z, constant alpha2) + Add + Add(bias) + ReLU (either ADD order, any valid
// DAG order) graph to the configuration needed by MiopenConvFwdBiasResAddActivPlan. Throws
// HipdnnPluginException if the graph is not supported. Does not look at
// is_override_shape_enabled; the plan builder declines that first.
ConvFwdBiasResAddActivConfig
    resolve(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

// Returns whether resolve() accepts the graph, logging the reason at INFO with prefix
// "ConvFwdBiasResAddActiv plan builder: " if it does not.
bool isSupported(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

// Returns whether MIOpen's CK fused bias + residual-add + activation solver supports the given
// device architecture (raw gcnArchName with optional target features) and IO data type.
bool isArchAndDataTypeSupported(std::string_view deviceArch,
                                hipdnn_flatbuffers_sdk::data_objects::DataType dataType);

// Returns whether MIOpen's CK fused bias + residual-add + activation solver supports the
// given groupCount on deviceArch (raw gcnArchName with optional target features).
// Declines groupCount >= 65536 on gfx12/gfx12.5 where CK launches gdy = num_group_ on
// 16-bit blockIdx.y.
bool isGroupCountSupportedOnArch(std::string_view deviceArch, int groupCount);

} // namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability
