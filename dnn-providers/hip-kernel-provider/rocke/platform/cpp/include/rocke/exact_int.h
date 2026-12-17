/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/exact_int.h -- an exact signed integer of up to 127 bits, in plain C++
 * (no __int128, which MSVC lacks), for the validators that must print and
 * compare Python's unbounded ints: sums and products of a few C ints (a product
 * of four C ints is 124 bits). Sign and magnitude (hi:lo, 64 bits each).
 *
 * Only what the validators need: construction from int64, multiplication by an
 * int64, addition, comparison and decimal text. A result past 127 bits is out
 * of contract (no input of a few C ints reaches it); it saturates rather than
 * wrapping, so a comparison against it still has the right sign.
 */
#ifndef ROCKE_EXACT_INT_H
#define ROCKE_EXACT_INT_H

#include <stdint.h>
#include <stdio.h>

namespace rocke_exact
{

struct I128
{
    bool neg; /* only ever set for a nonzero magnitude */
    uint64_t hi;
    uint64_t lo;
};

inline I128 from_i64(int64_t v)
{
    I128 r;
    r.neg = v < 0;
    r.hi = 0;
    r.lo = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    return r;
}

/* a * b as a 128-bit magnitude (hi, lo). */
inline void mul_u64(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo)
{
    const uint64_t a0 = a & 0xffffffffu, a1 = a >> 32;
    const uint64_t b0 = b & 0xffffffffu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
    *lo = (p00 & 0xffffffffu) | (mid << 32);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

inline I128 mul(I128 a, int64_t b)
{
    const uint64_t m = b < 0 ? (uint64_t)0 - (uint64_t)b : (uint64_t)b;
    uint64_t lo_hi, lo_lo, hi_hi, hi_lo;
    mul_u64(a.lo, m, &lo_hi, &lo_lo);
    mul_u64(a.hi, m, &hi_hi, &hi_lo);
    I128 r;
    r.lo = lo_lo;
    r.hi = lo_hi + hi_lo;
    const bool over = hi_hi != 0 || r.hi < lo_hi || (r.hi >> 63) != 0;
    if(over)
    {
        r.hi = 0x7fffffffffffffffull;
        r.lo = 0xffffffffffffffffull;
    }
    r.neg = (a.neg != (b < 0)) && (r.hi != 0 || r.lo != 0);
    return r;
}

/* |a| < |b| */
inline bool mag_less(const I128& a, const I128& b)
{
    return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
}

inline I128 add(I128 a, I128 b)
{
    I128 r;
    if(a.neg == b.neg)
    {
        r.lo = a.lo + b.lo;
        r.hi = a.hi + b.hi + (r.lo < a.lo ? 1 : 0);
        if((r.hi >> 63) != 0)
        {
            r.hi = 0x7fffffffffffffffull;
            r.lo = 0xffffffffffffffffull;
        }
        r.neg = a.neg;
    }
    else
    {
        const I128& big = mag_less(a, b) ? b : a;
        const I128& small = mag_less(a, b) ? a : b;
        r.lo = big.lo - small.lo;
        r.hi = big.hi - small.hi - (big.lo < small.lo ? 1 : 0);
        r.neg = big.neg && (r.hi != 0 || r.lo != 0);
    }
    return r;
}

/* -1, 0, 1 */
inline int cmp(const I128& a, const I128& b)
{
    const bool az = a.hi == 0 && a.lo == 0, bz = b.hi == 0 && b.lo == 0;
    if(az && bz)
        return 0;
    if(a.neg != b.neg)
        return a.neg ? -1 : 1;
    if(a.hi == b.hi && a.lo == b.lo)
        return 0;
    const bool less = mag_less(a, b);
    return (less != a.neg) ? -1 : 1;
}

/* Parses an optionally signed decimal (at most 38 digits: it must fit 127
 * bits); false for anything else. */
inline bool from_decimal(const char* text, I128* out)
{
    if(text == nullptr)
        return false;
    bool neg = false;
    if(*text == '-' || *text == '+')
        neg = *text++ == '-';
    if(*text == '\0')
        return false;
    I128 v = from_i64(0);
    int digits = 0;
    for(; *text != '\0'; ++text)
    {
        if(*text < '0' || *text > '9' || ++digits > 38)
            return false;
        v = add(mul(v, 10), from_i64(*text - '0'));
    }
    v.neg = neg && (v.hi != 0 || v.lo != 0);
    *out = v;
    return true;
}

/* The decimal text of `v` in buf (at least 41 bytes). */
inline const char* to_str(I128 v, char* buf)
{
    uint32_t limb[4]
        = {(uint32_t)v.lo, (uint32_t)(v.lo >> 32), (uint32_t)v.hi, (uint32_t)(v.hi >> 32)};
    char tmp[48];
    int n = 0;
    for(;;)
    {
        uint64_t rem = 0;
        bool zero = true;
        for(int i = 3; i >= 0; --i)
        {
            const uint64_t cur = (rem << 32) | limb[i];
            limb[i] = (uint32_t)(cur / 10);
            rem = cur % 10;
            zero = zero && limb[i] == 0;
        }
        tmp[n++] = (char)('0' + (int)rem);
        if(zero)
            break;
    }
    int o = 0;
    if(v.neg)
        buf[o++] = '-';
    while(n > 0)
        buf[o++] = tmp[--n];
    buf[o] = '\0';
    return buf;
}

} /* namespace rocke_exact */

#endif /* ROCKE_EXACT_INT_H */
