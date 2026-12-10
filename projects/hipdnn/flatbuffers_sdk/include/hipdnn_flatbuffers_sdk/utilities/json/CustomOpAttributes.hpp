// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#ifndef HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

#include <hipdnn_flatbuffers_sdk/data_objects/custom_op_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/json/Common.hpp>
#include <stdexcept>
#include <string>

namespace hipdnn_flatbuffers_sdk::data_objects
{
// NOLINTNEXTLINE(readability-identifier-naming)
inline void to_json(nlohmann::json& j, const CustomOpAttributes& attr)
{
    const auto* customOpId = attr.custom_op_id();
    if(customOpId == nullptr || customOpId->empty())
    {
        throw std::invalid_argument("Custom operation ID must not be absent or empty");
    }
    j["custom_op_id"] = customOpId->str();
    j["input_tensor_uids"] = attr.input_tensor_uids();
    j["output_tensor_uids"] = attr.output_tensor_uids();
    j["data"] = attr.data();
    j["declared_flops"] = attr.declared_flops();
}

}
namespace hipdnn_flatbuffers_sdk::json
{
template <>
inline auto to<data_objects::CustomOpAttributes>(flatbuffers::FlatBufferBuilder& builder,
                                                 const nlohmann::json& entry)
{
    const auto customOpId = entry.at("custom_op_id").get<std::string>();
    if(customOpId.empty())
    {
        throw std::invalid_argument("Custom operation ID must not be empty");
    }
    const auto inputUids = entry.at("input_tensor_uids").get<std::vector<int64_t>>();
    const auto outputUids = entry.at("output_tensor_uids").get<std::vector<int64_t>>();
    const auto data = entry.at("data").get<std::vector<uint8_t>>();
    // Optional, and absent from graphs serialized before the field existed.
    std::optional<int64_t> declaredFlops;
    if(const auto found = entry.find("declared_flops"); found != entry.end())
    {
        declaredFlops = found->get<std::optional<int64_t>>();
    }

    const auto idOffset = builder.CreateString(customOpId);
    const auto inputsOffset = builder.CreateVector(inputUids);
    const auto outputsOffset = builder.CreateVector(outputUids);
    const auto dataOffset = builder.CreateVector(data);
    return data_objects::CreateCustomOpAttributes(
        builder, idOffset, inputsOffset, outputsOffset, dataOffset, declaredFlops);
}

}

#endif // HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB
