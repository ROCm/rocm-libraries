/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/checked_arith.h -- checked signed 64-bit add and multiply in plain
 * C/C++, so no source depends on a compiler builtin (__builtin_*_overflow is
 * GCC/Clang only; the MSVC build compiles the same sources). Each returns true
 * on overflow (and leaves *out unspecified), false with the result in *out.
 */
#ifndef ROCKE_CHECKED_ARITH_H
#define ROCKE_CHECKED_ARITH_H

#include <stdbool.h>
#include <stdint.h>

static inline bool rocke_add_overflow_i64(int64_t a, int64_t b, int64_t* out)
{
    if((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b))
        return true;
    *out = a + b;
    return false;
}

static inline bool rocke_mul_overflow_i64(int64_t a, int64_t b, int64_t* out)
{
    if(a == 0 || b == 0)
    {
        *out = 0;
        return false;
    }
    if(a > 0)
    {
        if(b > 0 ? a > INT64_MAX / b : b < INT64_MIN / a)
            return true;
    }
    else if(b > 0)
    {
        if(a < INT64_MIN / b)
            return true;
    }
    else if(a == INT64_MIN || b == INT64_MIN || a < INT64_MAX / b)
    {
        return true;
    }
    *out = a * b;
    return false;
}

/* a * b * c * d of four C ints, clamped to INT_MIN..INT_MAX (the sign of the
 * true product decides the side); *in_range is false when the clamp applied. */
static inline int rocke_product4_clamped_i32(int a, int b, int c, int d, bool* in_range)
{
    const int64_t p1 = (int64_t)a * b; /* two C ints: fits 64 bits */
    const int64_t p2 = (int64_t)c * d;
    int64_t p = 0;
    if(rocke_mul_overflow_i64(p1, p2, &p))
    {
        if(in_range != 0)
            *in_range = false;
        return ((p1 < 0) != (p2 < 0)) ? INT32_MIN : INT32_MAX;
    }
    if(p > INT32_MAX || p < INT32_MIN)
    {
        if(in_range != 0)
            *in_range = false;
        return p < 0 ? INT32_MIN : INT32_MAX;
    }
    if(in_range != 0)
        *in_range = true;
    return (int)p;
}

#endif /* ROCKE_CHECKED_ARITH_H */
