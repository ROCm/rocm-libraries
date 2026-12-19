// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

/// @file CacheBytes.hpp
/// @brief Byte views and fixed-width little-endian encoding shared by the cache's key builder and
/// entry framing (RFC 0026 §7.1, §8.2). Every multi-byte integer the cache writes goes through
/// these helpers, so a key or a framed entry has the same bytes on every host.
///
/// Introduced in hipdnn_data_sdk 0.3.0.
/// @since 0.3.0
namespace hipdnn_data_sdk::utilities::cache
{

/// A non-owning view of bytes. C++17 has no std::span.
struct ConstBytes
{
    const uint8_t* data = nullptr;
    size_t size = 0;

    ConstBytes() = default;
    ConstBytes(const uint8_t* bytes, size_t length)
        : data(bytes)
        , size(length)
    {
    }
    ConstBytes(const std::vector<uint8_t>& bytes)
        : data(bytes.data())
        , size(bytes.size())
    {
    }
    ConstBytes(std::string_view text)
        : data(reinterpret_cast<const uint8_t*>(text.data()))
        , size(text.size())
    {
    }
};

/// True if @p a and @p b hold the same bytes.
inline bool equalBytes(ConstBytes a, ConstBytes b)
{
    if(a.size != b.size)
    {
        return false;
    }
    for(size_t i = 0; i < a.size; ++i)
    {
        if(a.data[i] != b.data[i])
        {
            return false;
        }
    }
    return true;
}

namespace detail
{

template <typename T>
void appendLittleEndian(std::vector<uint8_t>& out, T value)
{
    for(size_t i = 0; i < sizeof(T); ++i)
    {
        out.push_back(static_cast<uint8_t>(static_cast<uint64_t>(value) >> (i * 8)));
    }
}

inline void appendBytes(std::vector<uint8_t>& out, ConstBytes bytes)
{
    out.insert(out.end(), bytes.data, bytes.data + bytes.size);
}

/// Reads fixed-width little-endian integers and byte runs from a buffer, refusing to read past
/// its end. Once a read fails every later read fails, so a parser checks ok() once at the end.
class ByteReader
{
public:
    explicit ByteReader(ConstBytes bytes)
        : _bytes(bytes)
    {
    }

    template <typename T>
    T read()
    {
        if(!take(sizeof(T)))
        {
            return T{};
        }
        uint64_t value = 0;
        for(size_t i = 0; i < sizeof(T); ++i)
        {
            value |= static_cast<uint64_t>(_bytes.data[_offset - sizeof(T) + i]) << (i * 8);
        }
        return static_cast<T>(value);
    }

    ConstBytes readBytes(size_t count)
    {
        if(!take(count))
        {
            return {};
        }
        return {_bytes.data + _offset - count, count};
    }

    bool ok() const
    {
        return _ok;
    }

    size_t offset() const
    {
        return _offset;
    }

    size_t remaining() const
    {
        return _bytes.size - _offset;
    }

private:
    bool take(size_t count)
    {
        if(!_ok || count > _bytes.size - _offset)
        {
            _ok = false;
            return false;
        }
        _offset += count;
        return true;
    }

    ConstBytes _bytes;
    size_t _offset = 0;
    bool _ok = true;
};

} // namespace detail

} // namespace hipdnn_data_sdk::utilities::cache
