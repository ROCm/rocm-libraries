// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheBytes.hpp>

#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

/// @file CacheKeyBuilder.hpp
/// @brief Builds cache keys from fields (RFC 0026 §7.1).
///
/// A key starts with a tag naming the namespace's key schema and its version, and every field
/// after it is framed with its length. Two different field lists therefore never produce the
/// same bytes, and changing what a namespace puts in its key is a new tag, not a silent clash.
/// The core compares these bytes in full on every read, so a key holds the field content itself,
/// or a SHA-256 of content too large to carry; never a 64-bit hash.
///
/// Introduced in hipdnn_data_sdk 0.3.0.
/// @since 0.3.0
namespace hipdnn_data_sdk::utilities::cache
{

class CacheKeyBuilder
{
public:
    /// Starts a key for the schema named @p schemaTag, for example "hip_mlops.code.v1".
    explicit CacheKeyBuilder(std::string_view schemaTag)
    {
        addBytes(schemaTag);
    }

    /// Appends a field of raw bytes.
    CacheKeyBuilder& addBytes(ConstBytes field)
    {
        detail::appendLittleEndian(_bytes, static_cast<uint64_t>(field.size));
        detail::appendBytes(_bytes, field);
        return *this;
    }

    /// Appends a text field.
    CacheKeyBuilder& addString(std::string_view field)
    {
        return addBytes(field);
    }

    /// Appends an unsigned integer field as 8 little-endian bytes.
    CacheKeyBuilder& addUnsigned(uint64_t field)
    {
        std::vector<uint8_t> encoded;
        detail::appendLittleEndian(encoded, field);
        return addBytes(encoded);
    }

    /// Appends a SHA-256 digest field.
    CacheKeyBuilder& addDigest(const Sha256Digest& digest)
    {
        return addBytes({digest.data(), digest.size()});
    }

    /// The key bytes built so far.
    const std::vector<uint8_t>& bytes() const
    {
        return _bytes;
    }

    /// Moves the key bytes out; the builder is spent afterwards.
    std::vector<uint8_t> take()
    {
        return std::move(_bytes);
    }

private:
    std::vector<uint8_t> _bytes;
};

} // namespace hipdnn_data_sdk::utilities::cache
