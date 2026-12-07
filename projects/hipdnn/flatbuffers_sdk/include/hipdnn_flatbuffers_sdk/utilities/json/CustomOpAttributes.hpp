// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#ifndef HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

#include <hipdnn_flatbuffers_sdk/data_objects/custom_op_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/json/Common.hpp>

namespace hipdnn_flatbuffers_sdk::data_objects
{
// NOLINTNEXTLINE(readability-identifier-naming)
inline void to_json(nlohmann::json& j, const CustomOpAttributes& attr)
{
    j["custom_op_id"] = attr.custom_op_id()->c_str();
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
    const auto inputUids = entry.at("input_tensor_uids").get<std::vector<int64_t>>();
    const auto outputUids = entry.at("output_tensor_uids").get<std::vector<int64_t>>();
    const auto data = entry.at("data").get<std::vector<uint8_t>>();
    // Optional, and absent from graphs serialized before the field existed.
    std::optional<int64_t> declaredFlops;
    if(const auto found = entry.find("declared_flops"); found != entry.end())
    {
        declaredFlops = found->get<std::optional<int64_t>>();
    }

    return data_objects::CreateCustomOpAttributesDirect(
        builder, customOpId.c_str(), &inputUids, &outputUids, &data, declaredFlops);
}

}

#endif // HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB
