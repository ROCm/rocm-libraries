// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/json/Common.hpp>

namespace hipdnn_flatbuffers_sdk::data_objects
{

// NOLINTNEXTLINE(readability-identifier-naming)
inline void to_json(nlohmann::json& sdpaJson, const SdpaBackwardAttributes& sdpa)
{
    auto& inputs = sdpaJson["inputs"] = {};
    auto& outputs = sdpaJson["outputs"] = {};
    auto& params = sdpaJson["parameters"] = {};

    // Required input tensor UIDs
    inputs["q_tensor_uid"] = sdpa.q_tensor_uid();
    inputs["k_tensor_uid"] = sdpa.k_tensor_uid();
    inputs["v_tensor_uid"] = sdpa.v_tensor_uid();
    inputs["o_tensor_uid"] = sdpa.o_tensor_uid();
    inputs["do_tensor_uid"] = sdpa.do_tensor_uid();
    inputs["stats_tensor_uid"] = sdpa.stats_tensor_uid();

    // Optional input tensor UIDs
    inputs["scale_tensor_uid"] = sdpa.scale_tensor_uid();
    inputs["attn_mask_tensor_uid"] = sdpa.attn_mask_tensor_uid();
    inputs["seq_len_q_tensor_uid"] = sdpa.seq_len_q_tensor_uid();
    inputs["seq_len_kv_tensor_uid"] = sdpa.seq_len_kv_tensor_uid();
    inputs["seed_tensor_uid"] = sdpa.seed_tensor_uid();
    inputs["offset_tensor_uid"] = sdpa.offset_tensor_uid();
    inputs["dropout_mask_tensor_uid"] = sdpa.dropout_mask_tensor_uid();
    inputs["dropout_scale_tensor_uid"] = sdpa.dropout_scale_tensor_uid();
    inputs["dropout_scale_inv_tensor_uid"] = sdpa.dropout_scale_inv_tensor_uid();
    inputs["sink_token_tensor_uid"] = sdpa.sink_token_tensor_uid();

    // Required output tensor UIDs
    outputs["dq_tensor_uid"] = sdpa.dq_tensor_uid();
    outputs["dk_tensor_uid"] = sdpa.dk_tensor_uid();
    outputs["dv_tensor_uid"] = sdpa.dv_tensor_uid();

    // Optional output tensor UIDs
    outputs["dbias_tensor_uid"] = sdpa.dbias_tensor_uid();
    outputs["dsink_token_tensor_uid"] = sdpa.dsink_token_tensor_uid();
    outputs["rng_dump_tensor_uid"] = sdpa.rng_dump_tensor_uid();

    // Boolean flags
    params["alibi_mask"] = sdpa.alibi_mask();
    params["padding_mask"] = sdpa.padding_mask();
    params["causal_mask"] = sdpa.causal_mask();
    params["causal_mask_bottom_right"] = sdpa.causal_mask_bottom_right();
    params["is_deterministic_algorithm"] = sdpa.is_deterministic_algorithm();

    // Scalar attributes
    params["dropout_probability"] = sdpa.dropout_probability();
    params["attn_scale_value"] = sdpa.attn_scale_value();
    params["left_bound"] = sdpa.left_bound();
    params["right_bound"] = sdpa.right_bound();
    params["max_total_seq_len_q"] = sdpa.max_total_seq_len_q();
    params["max_total_seq_len_kv"] = sdpa.max_total_seq_len_kv();

    // Enum attributes
    params["diagonal_alignment"] = sdpa.diagonal_alignment();
}

}
namespace hipdnn_flatbuffers_sdk::json
{
template <>
inline auto to<data_objects::SdpaBackwardAttributes>(flatbuffers::FlatBufferBuilder& builder,
                                                     const nlohmann::json& entry)
{
    auto& inputs = entry.at("inputs");
    auto& outputs = entry.at("outputs");
    auto& params = entry.at("parameters");

    // Reads an optional int64 key that older bundle JSONs do not carry: absent or null yields nullopt.
    const auto optionalInt64
        = [](const nlohmann::json& obj, const char* key) -> std::optional<int64_t> {
        if(!obj.contains(key) || obj.at(key).is_null())
        {
            return std::nullopt;
        }
        return obj.at(key).get<int64_t>();
    };

    return data_objects::CreateSdpaBackwardAttributes(
        builder,
        // Required input tensor UIDs
        inputs.at("q_tensor_uid").get<int64_t>(),
        inputs.at("k_tensor_uid").get<int64_t>(),
        inputs.at("v_tensor_uid").get<int64_t>(),
        inputs.at("o_tensor_uid").get<int64_t>(),
        inputs.at("do_tensor_uid").get<int64_t>(),
        inputs.at("stats_tensor_uid").get<int64_t>(),
        // Required output tensor UIDs
        outputs.at("dq_tensor_uid").get<int64_t>(),
        outputs.at("dk_tensor_uid").get<int64_t>(),
        outputs.at("dv_tensor_uid").get<int64_t>(),
        // Optional input tensor UIDs
        inputs.at("scale_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("attn_mask_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("seq_len_q_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("seq_len_kv_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("seed_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("offset_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("dropout_mask_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("dropout_scale_tensor_uid").get<std::optional<int64_t>>(),
        inputs.at("dropout_scale_inv_tensor_uid").get<std::optional<int64_t>>(),
        // Optional output tensor UIDs
        outputs.at("dbias_tensor_uid").get<std::optional<int64_t>>(),
        // Boolean flags
        params.at("alibi_mask").get<bool>(),
        params.at("padding_mask").get<bool>(),
        params.at("causal_mask").get<bool>(),
        params.at("causal_mask_bottom_right").get<bool>(),
        // Scalar parameters
        params.at("dropout_probability").get<std::optional<float>>(),
        params.at("attn_scale_value").get<std::optional<float>>(),
        params.at("left_bound").get<std::optional<int64_t>>(),
        params.at("right_bound").get<std::optional<int64_t>>(),
        // Enum parameters
        params.at("diagonal_alignment").get<data_objects::DiagonalAlignment>(),
        // Attention sink, rng dump, determinism and workspace hints. Absent in bundles
        // written before these fields existed.
        optionalInt64(inputs, "sink_token_tensor_uid"),
        optionalInt64(outputs, "dsink_token_tensor_uid"),
        optionalInt64(outputs, "rng_dump_tensor_uid"),
        params.value("is_deterministic_algorithm", false),
        optionalInt64(params, "max_total_seq_len_q"),
        optionalInt64(params, "max_total_seq_len_kv"));
}

}
