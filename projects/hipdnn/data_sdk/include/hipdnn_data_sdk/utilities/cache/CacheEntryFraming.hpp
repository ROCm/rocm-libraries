// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheBytes.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

/// @file CacheEntryFraming.hpp
/// @brief The envelope the cache core wraps around every value before a store sees it
/// (RFC 0026 §8.2).
///
/// A framed entry carries its full key, so a reader compares the key it asked for with the key
/// the entry was written under: a digest collision, a foreign file or a stale schema is then a
/// miss, never a wrong hit. A SHA-256 checksum over the whole frame turns truncation and bit
/// flips into a miss as well.
///
/// Layout, all integers little-endian:
///
/// | Field | Size |
/// |---|---|
/// | Magic `HDNC` | 4 |
/// | Format version | 2 |
/// | Flags (CacheEntryFlags) | 2 |
/// | Schema version | 4 |
/// | Namespace length, namespace | 2 + n |
/// | Key length, key | 4 + k |
/// | Value length, value | 4 + v |
/// | SHA-256 of every byte above | 32 |
namespace hipdnn_data_sdk::utilities::cache
{

/// The frame format this header writes and reads.
inline constexpr uint16_t CACHE_FRAME_FORMAT_VERSION = 1;

/// Flags stored with an entry (RFC 0026 §8.2).
enum CacheEntryFlags : uint16_t
{
    CACHE_ENTRY_FLAGS_NONE = 0,
    /// Kept within the pinned budget; evicted only after rotating entries (§8.7).
    CACHE_ENTRY_PINNED = 1U << 0U,
    /// The value may be replaced under the namespace's merge rule; otherwise it is write-once.
    CACHE_ENTRY_REPLACEABLE = 1U << 1U,
    /// Records a stable negative result, such as "unsupported on this target".
    CACHE_ENTRY_NEGATIVE = 1U << 2U,
};

/// Every flag this header defines. A frame carrying any other bit was written by a newer build
/// with an encoding this one does not know, so it is refused rather than misread.
inline constexpr uint16_t CACHE_ENTRY_KNOWN_FLAGS
    = CACHE_ENTRY_PINNED | CACHE_ENTRY_REPLACEABLE | CACHE_ENTRY_NEGATIVE;

/// Why a framed entry was accepted or refused. Every refusal is a miss to the caller.
enum class FrameCheck
{
    OK,
    TRUNCATED,
    BAD_MAGIC,
    UNSUPPORTED_FORMAT,
    UNSUPPORTED_FLAGS,
    BAD_CHECKSUM,
    NAMESPACE_MISMATCH,
    SCHEMA_MISMATCH,
    KEY_MISMATCH,
};

/// True when @p check means damaged or misaddressed bytes that a writable store should remove so
/// the next write replaces them (RFC 0026 §8.2). False for OK and for an intact entry written
/// with a newer format or flag bit, which a shared store keeps in place.
constexpr bool isCorruptFrameCheck(FrameCheck check) noexcept
{
    switch(check)
    {
    case FrameCheck::TRUNCATED:
    case FrameCheck::BAD_MAGIC:
    case FrameCheck::BAD_CHECKSUM:
    case FrameCheck::NAMESPACE_MISMATCH:
    case FrameCheck::SCHEMA_MISMATCH:
    case FrameCheck::KEY_MISMATCH:
        return true;
    case FrameCheck::OK:
    case FrameCheck::UNSUPPORTED_FORMAT:
    case FrameCheck::UNSUPPORTED_FLAGS:
    default:
        return false;
    }
}

/// The parts of a framed entry, viewing into the framed buffer.
struct FramedEntry
{
    FrameCheck check = FrameCheck::TRUNCATED;
    uint16_t flags = CACHE_ENTRY_FLAGS_NONE;
    ConstBytes value;
};

/// Every field of a framed entry, viewing into the framed buffer. Valid if check is OK.
struct FramedEntryFields
{
    FrameCheck check = FrameCheck::TRUNCATED;
    uint16_t flags = CACHE_ENTRY_FLAGS_NONE;
    uint32_t schemaVersion = 0;
    std::string_view nameSpace;
    ConstBytes key;
    ConstBytes value;
};

namespace detail
{

inline constexpr std::array<uint8_t, 4> CACHE_FRAME_MAGIC = {'H', 'D', 'N', 'C'};

} // namespace detail

/// Frames @p value under @p nameSpace, @p schemaVersion and @p key.
///
/// Returns nothing if a field does not fit its length field (namespace over 65535 bytes, key or
/// value over 4 GiB) or @p flags has a bit outside CACHE_ENTRY_KNOWN_FLAGS; the core never stores
/// such an entry.
inline std::optional<std::vector<uint8_t>> frameCacheEntry(std::string_view nameSpace,
                                                           uint32_t schemaVersion,
                                                           uint16_t flags,
                                                           ConstBytes key,
                                                           ConstBytes value)
{
    if(nameSpace.size() > std::numeric_limits<uint16_t>::max()
       || key.size > std::numeric_limits<uint32_t>::max()
       || value.size > std::numeric_limits<uint32_t>::max()
       || (flags & static_cast<uint16_t>(~CACHE_ENTRY_KNOWN_FLAGS)) != 0)
    {
        return std::nullopt;
    }

    std::vector<uint8_t> frame;
    frame.reserve(detail::CACHE_FRAME_MAGIC.size() + 2 + 2 + 4 + 2 + nameSpace.size() + 4 + key.size
                  + 4 + value.size + 32);
    frame.insert(frame.end(), detail::CACHE_FRAME_MAGIC.begin(), detail::CACHE_FRAME_MAGIC.end());
    detail::appendLittleEndian(frame, CACHE_FRAME_FORMAT_VERSION);
    detail::appendLittleEndian(frame, flags);
    detail::appendLittleEndian(frame, schemaVersion);
    detail::appendLittleEndian(frame, static_cast<uint16_t>(nameSpace.size()));
    detail::appendBytes(frame, nameSpace);
    detail::appendLittleEndian(frame, static_cast<uint32_t>(key.size));
    detail::appendBytes(frame, key);
    detail::appendLittleEndian(frame, static_cast<uint32_t>(value.size));
    detail::appendBytes(frame, value);

    const auto checksum = sha256(frame.data(), frame.size());
    frame.insert(frame.end(), checksum.begin(), checksum.end());
    return frame;
}

/// Checks the length, magic, format, checksum and flags of @p frame and returns its fields, for a
/// reader that does not know which key the entry holds (publish, import: RFC 0026 §8.6). The
/// check is never a NAMESPACE, SCHEMA or KEY mismatch; the caller compares what it expects.
inline FramedEntryFields parseFramedCacheEntry(ConstBytes frame)
{
    FramedEntryFields result;
    constexpr size_t CHECKSUM_BYTES = std::tuple_size_v<Sha256Digest>;
    if(frame.size < CHECKSUM_BYTES)
    {
        return result;
    }

    detail::ByteReader reader({frame.data, frame.size - CHECKSUM_BYTES});
    const auto magic = reader.readBytes(detail::CACHE_FRAME_MAGIC.size());
    if(!reader.ok())
    {
        return result;
    }
    if(!equalBytes(magic, {detail::CACHE_FRAME_MAGIC.data(), detail::CACHE_FRAME_MAGIC.size()}))
    {
        result.check = FrameCheck::BAD_MAGIC;
        return result;
    }
    const auto formatVersion = reader.read<uint16_t>();
    if(!reader.ok())
    {
        return result;
    }
    if(formatVersion != CACHE_FRAME_FORMAT_VERSION)
    {
        const auto checksum = sha256(frame.data, frame.size - CHECKSUM_BYTES);
        result.check = equalBytes({checksum.data(), checksum.size()},
                                  {frame.data + frame.size - CHECKSUM_BYTES, CHECKSUM_BYTES})
                           ? FrameCheck::UNSUPPORTED_FORMAT
                           : FrameCheck::BAD_CHECKSUM;
        return result;
    }
    const auto flags = reader.read<uint16_t>();
    const auto schemaVersion = reader.read<uint32_t>();
    const auto nameSpace = reader.readBytes(reader.read<uint16_t>());
    const auto key = reader.readBytes(reader.read<uint32_t>());
    const auto value = reader.readBytes(reader.read<uint32_t>());
    if(!reader.ok() || reader.remaining() != 0)
    {
        return result;
    }

    const auto checksum = sha256(frame.data, frame.size - CHECKSUM_BYTES);
    if(!equalBytes({checksum.data(), checksum.size()},
                   {frame.data + frame.size - CHECKSUM_BYTES, CHECKSUM_BYTES}))
    {
        result.check = FrameCheck::BAD_CHECKSUM;
        return result;
    }
    // Checked after the checksum, so damage reads as BAD_CHECKSUM and only an intact entry from
    // a newer build reads as UNSUPPORTED_FLAGS.
    if((flags & static_cast<uint16_t>(~CACHE_ENTRY_KNOWN_FLAGS)) != 0)
    {
        result.check = FrameCheck::UNSUPPORTED_FLAGS;
        return result;
    }

    result.check = FrameCheck::OK;
    result.flags = flags;
    result.schemaVersion = schemaVersion;
    result.nameSpace = {reinterpret_cast<const char*>(nameSpace.data), nameSpace.size};
    result.key = key;
    result.value = value;
    return result;
}

/// Checks @p frame and, if it holds the entry for @p nameSpace, @p schemaVersion and @p key,
/// returns its flags and a view of its value.
///
/// Checks run from cheapest to most specific: length, magic, format, checksum, flags, then the
/// namespace, schema and full key. Any failure is reported, and the caller treats it as a miss.
inline FramedEntry readFramedCacheEntry(ConstBytes frame,
                                        std::string_view nameSpace,
                                        uint32_t schemaVersion,
                                        ConstBytes key)
{
    FramedEntry result;
    const auto fields = parseFramedCacheEntry(frame);
    if(fields.check != FrameCheck::OK)
    {
        result.check = fields.check;
        return result;
    }
    if(fields.nameSpace != nameSpace)
    {
        result.check = FrameCheck::NAMESPACE_MISMATCH;
        return result;
    }
    if(fields.schemaVersion != schemaVersion)
    {
        result.check = FrameCheck::SCHEMA_MISMATCH;
        return result;
    }
    if(!equalBytes(fields.key, key))
    {
        result.check = FrameCheck::KEY_MISMATCH;
        return result;
    }

    result.check = FrameCheck::OK;
    result.flags = fields.flags;
    result.value = fields.value;
    return result;
}

/// The address a store keeps an entry under: SHA-256 of the namespace, schema version and key,
/// each length-framed so different field splits cannot give the same input.
inline Sha256Digest
    cacheEntryDigest(std::string_view nameSpace, uint32_t schemaVersion, ConstBytes key)
{
    std::vector<uint8_t> header;
    detail::appendLittleEndian(header, static_cast<uint64_t>(nameSpace.size()));
    detail::appendBytes(header, nameSpace);
    detail::appendLittleEndian(header, schemaVersion);
    detail::appendLittleEndian(header, static_cast<uint64_t>(key.size));

    Sha256 hasher;
    hasher.update(header.data(), header.size());
    hasher.update(key.data, key.size);
    return hasher.finish();
}

} // namespace hipdnn_data_sdk::utilities::cache
