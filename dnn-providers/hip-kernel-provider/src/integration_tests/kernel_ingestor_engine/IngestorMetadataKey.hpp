// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// The metadata key an integration case asks a served kernel for, kept apart from
// IngestorIntegrationSupport.hpp so a suite that carries its own graph helpers can share it.

#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace detail
{

// A kernel metadata field and the value a case expects it to carry.
using MetadataKey = std::vector<std::pair<std::string, hipdnn_plugin_sdk::ingestor::MetadataValue>>;

inline std::string describeKey(const MetadataKey& key)
{
    std::string text;
    for(const auto& [field, value] : key)
    {
        text += (text.empty() ? "" : " ") + field + "=";
        std::visit(
            [&text](const auto& alternative) {
                using Alternative = std::decay_t<decltype(alternative)>;
                if constexpr(std::is_same_v<Alternative, std::string>)
                {
                    text += alternative;
                }
                else if constexpr(std::is_arithmetic_v<Alternative>)
                {
                    text += std::to_string(alternative);
                }
            },
            value);
    }
    return text;
}

// Whether kernel carries every field of key at the key's value. A home bundle's descriptors omit
// use_alibi (builder_default: only its ALiBi satellite builds the field) and an ALiBi satellite's
// omit use_additive_bias (matcher-only there: no ALiBi kernel adds a bias); the engine completes
// either omitted field to the KMD default 0, so a kernel without it carries 0.
inline bool carriesKey(const hipdnn_plugin_sdk::ingestor::KernelDescriptor& kernel,
                       const MetadataKey& key)
{
    return std::all_of(key.begin(), key.end(), [&kernel](const auto& field) {
        const auto value = kernel.metadata.find(field.first);
        if(value == kernel.metadata.end())
        {
            const auto* wanted = std::get_if<int64_t>(&field.second);
            return (field.first == "use_alibi" || field.first == "use_additive_bias")
                   && wanted != nullptr && *wanted == 0;
        }
        return value->second == field.second;
    });
}

} // namespace detail

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration
