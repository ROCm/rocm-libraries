// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

/// @file Sha256.hpp
/// @brief Dependency-free SHA-256 (FIPS 180-4).
///
/// One implementation for every hipDNN use: UHD fingerprints (RFC 0019 §6.3), and the cache's
/// entry digest, checksum and content hashes (RFC 0026 §8.2). It is in-tree so a digest cannot
/// drift with a third-party library version, and it is not behind any build option.
///
/// Introduced in hipdnn_data_sdk 0.3.0.
/// @since 0.3.0
namespace hipdnn_data_sdk::utilities
{

/// A raw SHA-256 digest.
using Sha256Digest = std::array<uint8_t, 32>;

namespace detail
{

// `inline` gives the header-scope table one definition instead of one per TU.
inline constexpr std::array<uint32_t, 64> SHA256_K = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline constexpr std::array<uint32_t, 8> SHA256_INIT = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

inline constexpr size_t SHA256_BLOCK_BYTES = 64;

constexpr uint32_t sha256Rotr(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32 - n));
}

/// Compress one 64-byte block into @p h.
inline void sha256Block(std::array<uint32_t, 8>& h, const uint8_t* block)
{
    std::array<uint32_t, 64> w{};
    for(size_t i = 0; i < 16; ++i)
    {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24)
               | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
               | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
               | (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for(size_t i = 16; i < 64; ++i)
    {
        const auto gamma0 = sha256Rotr(w[i - 15], 7) ^ sha256Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const auto gamma1 = sha256Rotr(w[i - 2], 17) ^ sha256Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = gamma1 + w[i - 7] + gamma0 + w[i - 16];
    }

    auto a = h[0];
    auto b = h[1];
    auto c = h[2];
    auto d = h[3];
    auto e = h[4];
    auto f = h[5];
    auto g = h[6];
    auto hh = h[7];

    for(size_t i = 0; i < 64; ++i)
    {
        const uint32_t sigma1 = sha256Rotr(e, 6) ^ sha256Rotr(e, 11) ^ sha256Rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + sigma1 + ch + SHA256_K[i] + w[i];
        const uint32_t sigma0 = sha256Rotr(a, 2) ^ sha256Rotr(a, 13) ^ sha256Rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = sigma0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

} // namespace detail

/// Streaming SHA-256: feed bytes with update(), then read the digest once with finish().
class Sha256
{
public:
    /// Appends @p size bytes at @p data to the message.
    void update(const uint8_t* data, size_t size)
    {
        _length += size;
        if(_buffered > 0)
        {
            const auto take = std::min(size, detail::SHA256_BLOCK_BYTES - _buffered);
            std::copy(data, data + take, _buffer.begin() + static_cast<std::ptrdiff_t>(_buffered));
            _buffered += take;
            data += take;
            size -= take;
            if(_buffered < detail::SHA256_BLOCK_BYTES)
            {
                return;
            }
            detail::sha256Block(_state, _buffer.data());
            _buffered = 0;
        }
        // Whole blocks are compressed in place; only a partial tail is copied.
        while(size >= detail::SHA256_BLOCK_BYTES)
        {
            detail::sha256Block(_state, data);
            data += detail::SHA256_BLOCK_BYTES;
            size -= detail::SHA256_BLOCK_BYTES;
        }
        std::copy(data, data + size, _buffer.begin());
        _buffered = size;
    }

    /// Appends the bytes of @p text to the message.
    void update(std::string_view text)
    {
        update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    }

    /// Pads the message and returns its digest. The object is spent afterwards.
    Sha256Digest finish()
    {
        // The 0x80 marker and the 8-byte big-endian bit length follow the buffered tail: one
        // block if they fit after it, else two.
        std::array<uint8_t, 2 * detail::SHA256_BLOCK_BYTES> tail{};
        std::copy(_buffer.begin(),
                  _buffer.begin() + static_cast<std::ptrdiff_t>(_buffered),
                  tail.begin());
        tail[_buffered] = 0x80;
        const size_t tailBytes = _buffered < detail::SHA256_BLOCK_BYTES - 8
                                     ? detail::SHA256_BLOCK_BYTES
                                     : 2 * detail::SHA256_BLOCK_BYTES;
        const uint64_t bitLength = _length * 8;
        for(size_t i = 0; i < 8; ++i)
        {
            tail[tailBytes - 1 - i] = static_cast<uint8_t>(bitLength >> (i * 8));
        }
        for(size_t offset = 0; offset < tailBytes; offset += detail::SHA256_BLOCK_BYTES)
        {
            detail::sha256Block(_state, tail.data() + offset);
        }

        Sha256Digest digest{};
        for(size_t word = 0; word < _state.size(); ++word)
        {
            for(size_t byte = 0; byte < 4; ++byte)
            {
                digest[word * 4 + byte] = static_cast<uint8_t>(_state[word] >> (24 - byte * 8));
            }
        }
        return digest;
    }

private:
    std::array<uint32_t, 8> _state = detail::SHA256_INIT;
    std::array<uint8_t, detail::SHA256_BLOCK_BYTES> _buffer{};
    size_t _buffered = 0;
    uint64_t _length = 0;
};

/// SHA-256 of @p size bytes at @p data.
inline Sha256Digest sha256(const uint8_t* data, size_t size)
{
    Sha256 hasher;
    hasher.update(data, size);
    return hasher.finish();
}

/// SHA-256 of the bytes of @p text.
inline Sha256Digest sha256(std::string_view text)
{
    Sha256 hasher;
    hasher.update(text);
    return hasher.finish();
}

/// @p digest as 64 lowercase hex characters.
///
/// Formatted by hand rather than through a stream, whose global locale may group digits:
/// digests are compared as text against ones Python wrote.
inline std::string toHex(const Sha256Digest& digest)
{
    constexpr std::string_view HEX_DIGITS = "0123456789abcdef";
    std::string text;
    text.reserve(digest.size() * 2);
    for(const auto byte : digest)
    {
        text.push_back(HEX_DIGITS[static_cast<size_t>(byte >> 4)]);
        text.push_back(HEX_DIGITS[static_cast<size_t>(byte & 0xFU)]);
    }
    return text;
}

/// SHA-256 of @p size bytes at @p data, as 64 lowercase hex characters.
inline std::string sha256Hex(const uint8_t* data, size_t size)
{
    return toHex(sha256(data, size));
}

/// SHA-256 of the bytes of @p text, as 64 lowercase hex characters.
inline std::string sha256Hex(std::string_view text)
{
    return toHex(sha256(text));
}

} // namespace hipdnn_data_sdk::utilities
