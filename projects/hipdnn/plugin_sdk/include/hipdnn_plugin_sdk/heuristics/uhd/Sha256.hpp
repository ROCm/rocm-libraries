// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <string>

/// @file Sha256.hpp
/// @brief Deprecated UHD SHA-256 forwarding header; include
///        `<hipdnn_data_sdk/utilities/Sha256.hpp>` instead.
namespace hipdnn_plugin_sdk::uhd
{

/// @brief SHA-256 of a byte buffer as 64 lowercase hex characters.
/// @deprecated Use `hipdnn_data_sdk::utilities::sha256Hex` from
///             `<hipdnn_data_sdk/utilities/Sha256.hpp>`.
[[deprecated("Use hipdnn_data_sdk::utilities::sha256Hex")]] inline std::string
    sha256(const uint8_t* data, size_t size)
{
    return hipdnn_data_sdk::utilities::sha256Hex(data, size);
}

/// @brief SHA-256 of a string as 64 lowercase hex characters.
/// @deprecated Use `hipdnn_data_sdk::utilities::sha256Hex` from
///             `<hipdnn_data_sdk/utilities/Sha256.hpp>`.
[[deprecated("Use hipdnn_data_sdk::utilities::sha256Hex")]] inline std::string
    sha256(const std::string& input)
{
    return hipdnn_data_sdk::utilities::sha256Hex(input);
}

} // namespace hipdnn_plugin_sdk::uhd

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
