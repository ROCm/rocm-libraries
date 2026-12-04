// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/CacheStore.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

/// @file CacheStoreHelperValues.hpp
/// @brief What TestFileCacheStore and hipdnn_cache_store_helper_test agree on: the contended
/// address and the values each writer process stores, so the test can tell a whole written value
/// from a torn one.
namespace hipdnn_backend::cache::test_helper
{

constexpr int WRITER_COUNT = 8;
constexpr int WRITES_PER_WRITER = 50;
constexpr std::string_view CONTENDED_NAMESPACE = "plugins/hip_kernel/code";
constexpr std::string_view CONTENDED_KEY = "contended";

inline CacheAddress contendedAddress()
{
    CacheAddress address;
    address.nameSpace = CONTENDED_NAMESPACE;
    address.digest = hipdnn_data_sdk::utilities::sha256(CONTENDED_KEY);
    return address;
}

/// A value that identifies its writer and write, with a length and contents derived from both.
inline std::vector<uint8_t> writerValue(int writer, int write)
{
    const auto length
        = static_cast<size_t>(64 + ((writer * WRITES_PER_WRITER + write) * 37) % 4000);
    std::vector<uint8_t> value(length);
    value[0] = static_cast<uint8_t>(writer);
    value[1] = static_cast<uint8_t>(write);
    for(size_t i = 2; i < length; ++i)
    {
        value[i] = static_cast<uint8_t>(
            (static_cast<size_t>(writer) * 131 + static_cast<size_t>(write) * 17 + i) & 0xFF);
    }
    return value;
}

/// True if @p value is exactly one value some writer stored.
inline bool isWrittenValue(const std::vector<uint8_t>& value)
{
    if(value.size() < 2 || value[0] >= WRITER_COUNT || value[1] >= WRITES_PER_WRITER)
    {
        return false;
    }
    return value == writerValue(value[0], value[1]);
}

} // namespace hipdnn_backend::cache::test_helper
