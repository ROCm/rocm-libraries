// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#pragma once

#ifndef HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

#include <flatbuffers/flatbuffer_builder.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/linear_attention_common_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_common_generated.h>
#include <nlohmann/detail/macro_scope.hpp>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace hipdnn_flatbuffers_sdk::json::detail
{

// Locale-independent: only 'A'-'Z' change; bytes outside ASCII are returned unchanged.
constexpr char toLowerAscii(char c)
{
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool equalsIgnoringAsciiCase(std::string_view lhs, std::string_view rhs)
{
    if(lhs.size() != rhs.size())
    {
        return false;
    }
    for(std::size_t i = 0; i < lhs.size(); ++i)
    {
        if(toLowerAscii(lhs[i]) != toLowerAscii(rhs[i]))
        {
            return false;
        }
    }
    return true;
}

template <typename Enum>
constexpr bool
    namesUniqueIgnoringAsciiCase(std::initializer_list<std::pair<Enum, std::string_view>> names)
{
    for(const auto* first = names.begin(); first != names.end(); ++first)
    {
        for(const auto* second = first + 1; second != names.end(); ++second)
        {
            if(equalsIgnoringAsciiCase(first->second, second->second))
            {
                return false;
            }
        }
    }
    return true;
}

}

// The reader matches a JSON string against the table names ignoring ASCII case and throws
// std::invalid_argument for any other string or a non-string value. The writer emits the table
// spelling. Names must be unique ignoring ASCII case. The first entry is the writer's fallback
// for a value missing from the table, not a default for unrecognized input.
#define HIPDNN_JSON_SERIALIZE_ENUM(EnumType, ...)                                                  \
    inline constexpr std::initializer_list<std::pair<EnumType, std::string_view>>                  \
        EnumType##JsonNames = __VA_ARGS__;                                                         \
    static_assert(                                                                                 \
        ::hipdnn_flatbuffers_sdk::json::detail::namesUniqueIgnoringAsciiCase(EnumType##JsonNames), \
        #EnumType " JSON names must be unique ignoring ASCII case");                               \
    template <typename BasicJsonType>                                                              \
    inline void to_json(BasicJsonType& json, const EnumType& value)                                \
    {                                                                                              \
        for(const auto& [entry, name] : EnumType##JsonNames)                                       \
        {                                                                                          \
            if(entry == value)                                                                     \
            {                                                                                      \
                json = name;                                                                       \
                return;                                                                            \
            }                                                                                      \
        }                                                                                          \
        json = EnumType##JsonNames.begin()->second;                                                \
    }                                                                                              \
    template <typename BasicJsonType>                                                              \
    inline void from_json(const BasicJsonType& json, EnumType& value)                              \
    {                                                                                              \
        const auto* text = json.template get_ptr<const typename BasicJsonType::string_t*>();       \
        if(text != nullptr)                                                                        \
        {                                                                                          \
            using ::hipdnn_flatbuffers_sdk::json::detail::equalsIgnoringAsciiCase;                 \
            const std::string_view wireName{text->data(), text->size()};                           \
            for(const auto& [entry, name] : EnumType##JsonNames)                                   \
            {                                                                                      \
                if(equalsIgnoringAsciiCase(wireName, name))                                        \
                {                                                                                  \
                    value = entry;                                                                 \
                    return;                                                                        \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        throw std::invalid_argument("Invalid JSON value for " #EnumType);                          \
    }

// NOLINTBEGIN(readability-identifier-naming)

// When implicit conversions are defined, the explicit conversion function is disabled in the nlohmann json library.
// This may be unintended behavior
#ifdef JSON_USE_IMPLICIT_CONVERSIONS
NLOHMANN_JSON_NAMESPACE_BEGIN
namespace detail
{
template <typename BasicJsonType, typename T>
void from_json(const BasicJsonType& j, std::optional<T>& opt)
{
    if(j.is_null())
    {
        opt = std::nullopt;
    }
    else
    {
        opt.emplace(j.template get<T>());
    }
}
}
NLOHMANN_JSON_NAMESPACE_END
#endif

namespace flatbuffers
{

inline void to_json(nlohmann::json& json, const String* str)
{
    if(str == nullptr)
    {
        return;
    }

    json = str->str();
}

template <class T>
// NOLINTNEXTLINE(readability-identifier-naming)
void to_json(nlohmann::json& vectorList, const Vector<T>* vec)
{
    vectorList = nlohmann::json::array();
    if(vec == nullptr)
    {
        return;
    }

    for(const auto v : *vec)
    {
        vectorList.push_back(v);
    }
}

template <class T>
// NOLINTNEXTLINE(readability-identifier-naming)
void to_json(nlohmann::json& vectorList, const Vector<Offset<T>>* vec)
{
    vectorList = nlohmann::json::array();
    if(vec == nullptr)
    {
        return;
    }
    for(auto v : *vec)
    {
        vectorList.push_back(*v);
    }
}

inline const char* safeStr(const String* s)
{
    return s != nullptr ? s->c_str() : "";
}

}

// NOLINTEND(readability-identifier-naming)

namespace hipdnn_flatbuffers_sdk::data_objects
{
HIPDNN_JSON_SERIALIZE_ENUM(DataType,
                           {
                               {DataType::UNSET, "unset"},
                               {DataType::FLOAT, "float"},
                               {DataType::HALF, "half"},
                               {DataType::BFLOAT16, "bfloat16"},
                               {DataType::DOUBLE, "double"},
                               {DataType::UINT8, "uint8"},
                               {DataType::INT32, "int32"},
                               {DataType::INT8, "int8"},
                               {DataType::FP8_E4M3, "fp8_e4m3"},
                               {DataType::FP8_E5M2, "fp8_e5m2"},
                               {DataType::FP8_E8M0, "fp8_e8m0"},
                               {DataType::FP4_E2M1, "fp4_e2m1"},
                               {DataType::INT4, "int4"},
                               {DataType::FP6_E2M3, "fp6_e2m3"},
                               {DataType::FP6_E3M2, "fp6_e3m2"},
                               {DataType::INT64, "int64"},
                               {DataType::BOOLEAN, "boolean"},
                               {DataType::FP8_E4M3_FNUZ, "fp8_e4m3_fnuz"},
                               {DataType::FP8_E5M2_FNUZ, "fp8_e5m2_fnuz"},
                           }

)

HIPDNN_JSON_SERIALIZE_ENUM(TensorValue,
                           {
                               {TensorValue::NONE, "NONE"},
                               {TensorValue::Float32Value, "Float32Value"},
                               {TensorValue::Float16Value, "Float16Value"},
                               {TensorValue::BFloat16Value, "BFloat16Value"},
                               {TensorValue::Float8Value, "Float8Value"},
                               {TensorValue::Int32Value, "Int32Value"},
                               {TensorValue::Int64Value, "Int64Value"},
                               {TensorValue::Float64Value, "Float64Value"},
                               {TensorValue::BoolValue, "BoolValue"},
                           }

)

HIPDNN_JSON_SERIALIZE_ENUM(ResampleMode,
                           {{ResampleMode::NOT_SET, "not_set"},
                            {ResampleMode::MAXPOOL, "maxpool"},
                            {ResampleMode::AVGPOOL_EXCLUDE_PADDING, "avgpool_exclude_padding"},
                            {ResampleMode::AVGPOOL_INCLUDE_PADDING, "avgpool_include_padding"}})

HIPDNN_JSON_SERIALIZE_ENUM(PaddingMode,
                           {{PaddingMode::PADDING_NOT_SET, "padding_not_set"},
                            {PaddingMode::NEG_INF_PAD, "neg_inf_pad"},
                            {PaddingMode::ZERO_PAD, "zero_pad"}})

HIPDNN_JSON_SERIALIZE_ENUM(GateDomain, {{GateDomain::LOG, "log"}, {GateDomain::LINEAR, "linear"}})
}

namespace hipdnn_flatbuffers_sdk::json
{

template <class T>
inline auto to(flatbuffers::FlatBufferBuilder& builder, const nlohmann::json& entry);

template <class T>
inline auto toVector(flatbuffers::FlatBufferBuilder& builder, const nlohmann::json& entry)
{
    if(!entry.is_array())
    {
        throw std::runtime_error(
            "hipdnn_flatbuffers_sdk::json::to<vector<T>>(): field is not an array");
    }
    std::vector<flatbuffers::Offset<T>> ret;
    for(const auto& v : entry)
    {
        ret.push_back(to<T>(builder, v));
    }

    return ret;
}

// Preserve the field-specific diagnostic used by the gate-domain readers.
inline data_objects::GateDomain parseGateDomain(const nlohmann::json& entry)
{
    try
    {
        return entry.get<data_objects::GateDomain>();
    }
    catch(const std::invalid_argument&)
    {
        throw std::runtime_error(
            "hipdnn_flatbuffers_sdk::json::parseGateDomain(): gate_domain must be \"log\" or "
            "\"linear\", got "
            + entry.dump());
    }
}

}

#endif // HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB
