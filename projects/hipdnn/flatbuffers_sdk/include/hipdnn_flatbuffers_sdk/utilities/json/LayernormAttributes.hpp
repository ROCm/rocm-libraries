// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#include <hipdnn_flatbuffers_sdk/data_objects/layernorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/json/Common.hpp>

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace hipdnn_flatbuffers_sdk::data_objects
{
// NOLINTNEXTLINE(readability-identifier-naming)
inline void to_json(nlohmann::json& layernormJson, const LayernormAttributes& ln)
{
    auto& inputs = layernormJson["inputs"] = {};
    auto& outputs = layernormJson["outputs"] = {};

    inputs["x_tensor_uid"] = ln.x_tensor_uid();
    inputs["scale_tensor_uid"] = ln.scale_tensor_uid();
    inputs["bias_tensor_uid"] = ln.bias_tensor_uid();
    inputs["epsilon_tensor_uid"] = ln.epsilon_tensor_uid();

    outputs["y_tensor_uid"] = ln.y_tensor_uid();
    outputs["mean_tensor_uid"] = ln.mean_tensor_uid();
    outputs["inv_variance_tensor_uid"] = ln.inv_variance_tensor_uid();

    layernormJson["normalized_dim_count"] = ln.normalized_dim_count();
    layernormJson["forward_phase"] = static_cast<int8_t>(ln.forward_phase());
}

} // namespace hipdnn_flatbuffers_sdk::data_objects

namespace hipdnn_flatbuffers_sdk::json
{
template <>
inline auto to<data_objects::LayernormAttributes>(flatbuffers::FlatBufferBuilder& builder,
                                                  const nlohmann::json& entry)
{
    auto& inputs = entry.at("inputs");
    auto& outputs = entry.at("outputs");

    const int64_t normalizedDimCount = entry.at("normalized_dim_count").get<int64_t>();

    auto forwardPhase = data_objects::NormFwdPhase::NOT_SET;
    if(entry.contains("forward_phase"))
    {
        const auto& phase = entry.at("forward_phase");
        const auto& phases = data_objects::EnumValuesNormFwdPhase();
        const auto* match = std::end(phases);
        if(phase.is_number_integer() && (phase.is_number_unsigned() || phase.get<int64_t>() >= 0))
        {
            const auto number = phase.get<uint64_t>();
            match = std::find_if(std::begin(phases), std::end(phases), [number](auto candidate) {
                return number == static_cast<uint64_t>(candidate);
            });
        }
        if(match == std::end(phases))
        {
            throw std::invalid_argument("Invalid LayerNorm forward_phase");
        }
        forwardPhase = *match;
    }

    return data_objects::CreateLayernormAttributes(
        builder,
        inputs.at("x_tensor_uid").get<int64_t>(),
        inputs.at("scale_tensor_uid").get<int64_t>(),
        inputs.at("bias_tensor_uid").get<int64_t>(),
        inputs.at("epsilon_tensor_uid").get<int64_t>(),
        outputs.at("y_tensor_uid").get<int64_t>(),
        normalizedDimCount,
        outputs.at("mean_tensor_uid").get<std::optional<int64_t>>(),
        outputs.at("inv_variance_tensor_uid").get<std::optional<int64_t>>(),
        forwardPhase);
}

} // namespace hipdnn_flatbuffers_sdk::json
