// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Checked 64-bit integer arithmetic and the f32 -> f16 conversion, in standard C++20. The client
// library builds with GCC, Clang and MSVC, so it uses no __builtin_*_overflow, __int128 or _Float16.
// Every function here gives exactly the result those extensions give (tests/unit/test_portable_math.cpp
// compares them where the compiler has them).
#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace jitkc
{

// Each returns true on overflow; *r is then unspecified (the callers report the overflow and drop it).
// Otherwise *r = a op b.
inline bool addOverflow(int64_t a, int64_t b, int64_t* r)
{
    // Two's complement wrap through uint64_t (well defined), then the sign rule: a sum overflows iff
    // both operands have the same sign and the result's sign differs.
    const uint64_t u = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
    *r = static_cast<int64_t>(u);
    return ((a >= 0) == (b >= 0)) && ((*r >= 0) != (a >= 0));
}

inline bool subOverflow(int64_t a, int64_t b, int64_t* r)
{
    // a - b overflows iff the operands have different signs and the result's sign differs from a's.
    const uint64_t u = static_cast<uint64_t>(a) - static_cast<uint64_t>(b);
    *r = static_cast<int64_t>(u);
    return ((a >= 0) != (b >= 0)) && ((*r >= 0) != (a >= 0));
}

// Full 64 x 64 -> 128-bit unsigned product, high and low halves, from 32-bit limbs.
inline void mulU64Wide(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo)
{
    const uint64_t a0 = a & 0xffffffffu;
    const uint64_t a1 = a >> 32;
    const uint64_t b0 = b & 0xffffffffu;
    const uint64_t b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu); // < 3 * 2^32
    *lo = (mid << 32) | (p00 & 0xffffffffu);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

inline bool mulOverflow(int64_t a, int64_t b, int64_t* r)
{
    const bool neg = (a < 0) != (b < 0);
    // |x| as uint64_t: 0 - x in unsigned arithmetic is exact for INT64_MIN too.
    const uint64_t ua = a < 0 ? uint64_t(0) - static_cast<uint64_t>(a) : static_cast<uint64_t>(a);
    const uint64_t ub = b < 0 ? uint64_t(0) - static_cast<uint64_t>(b) : static_cast<uint64_t>(b);
    uint64_t hi = 0;
    uint64_t lo = 0;
    mulU64Wide(ua, ub, &hi, &lo);
    const uint64_t limit
        = neg ? uint64_t(1) << 63 : (uint64_t(1) << 63) - 1; // |INT64_MIN| or INT64_MAX
    *r = static_cast<int64_t>(neg ? uint64_t(0) - lo : lo);
    return hi != 0 || lo > limit;
}

// (a - b) % m == 0 without forming a - b (it can overflow int64_t), for m > 0.
inline bool congruent(int64_t a, int64_t b, int64_t m)
{
    const auto mod = [m](int64_t x) {
        const int64_t q = x % m;
        return q < 0 ? q + m : q; // q > -m, so q + m cannot overflow
    };
    return mod(a) == mod(b);
}

// IEEE 754 binary32 -> binary16 bits, round to nearest even, as a static_cast<_Float16>(f) gives:
// overflow to infinity, gradual underflow to subnormals and signed zero, NaN stays NaN (quiet bit set,
// the top 9 payload bits kept).
inline uint16_t floatToHalfBits(float f)
{
    const auto x = std::bit_cast<uint32_t>(f);
    const auto sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t man = x & 0x7fffffu;
    if(exp == 0xffu)
    { // inf / NaN
        return static_cast<uint16_t>(sign | 0x7c00u | ((man != 0u) ? 0x200u | (man >> 13) : 0u));
    }
    const int e = static_cast<int>(exp) - 127 + 15; // biased half exponent
    if(e >= 0x1f)
    {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if(e <= 0)
    {
        // Subnormal half (or zero): the result is h * 2^-24 with h = sig * 2^(e - 14), so shift the
        // 24-bit significand right by 14 - e and round to nearest even.
        if(e < -10)
        { // below 2^-25 (half the smallest subnormal), including f32 zeros and subnormals
            return sign;
        }
        const uint32_t sig = man | 0x800000u; // 24-bit significand (exp != 0 here)
        const int shift = 14 - e; // 14..24
        uint32_t h = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if(rem > half || (rem == half && ((h & 1u) != 0u)))
        {
            ++h; // may carry into the smallest normal: still the right bits
        }
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if(rem > 0x1000u || (rem == 0x1000u && ((h & 1u) != 0u)))
    {
        ++h; // may carry into the exponent, up to infinity: still the right bits
    }
    return static_cast<uint16_t>(sign | h);
}

// binary16 bits -> binary32 (exact). NaNs keep sign and payload and come out quiet, as GCC's
// static_cast<float>(_Float16) gives (Clang keeps a signaling NaN signaling; nothing here depends on it).
inline float halfBitsToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t x;
    if(exp == 0x1fu)
    {
        x = sign | 0x7f800000u | ((man != 0u) ? 0x400000u : 0u) | (man << 13);
    }
    else if(exp != 0)
    {
        x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    else if(man == 0)
    {
        x = sign;
    }
    else
    {
        int e = -1;
        do
        {
            man <<= 1;
            ++e;
        } while((man & 0x400u) == 0u);
        x = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
    }
    return std::bit_cast<float>(x);
}

} // namespace jitkc
