/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// Checks rocwmma::convert<bfloat16_t>(double): it must round once, to nearest
// even, rather than rounding to float and then to bfloat16.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>

#include <rocwmma/internal/types.hpp>

namespace
{
    using rocwmma::bfloat16_t;

    uint16_t bitsOf(bfloat16_t v)
    {
        uint16_t b;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    }

    double fromBits(uint16_t b)
    {
        uint32_t u = uint32_t(b) << 16;
        float    f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    uint16_t convertBits(double d)
    {
        return bitsOf(rocwmma::convert<bfloat16_t>(d));
    }

    TEST(BFloat16Convert, IssueExample)
    {
        // 1 + 2^-8 + 2^-40 is above the midpoint between 1 and 1 + 2^-7.
        // Rounding to float first drops 2^-40 and leaves a tie, which rounds to even.
        double d = 1.0 + std::ldexp(1.0, -8) + std::ldexp(1.0, -40);
        EXPECT_EQ(0x3F81, convertBits(d));
        EXPECT_EQ(0xBF81, convertBits(-d));
    }

    // For every pair of adjacent finite bfloat16 values, check both values,
    // the midpoint (ties to even) and the midpoint +-1 ulp of double and float.
    TEST(BFloat16Convert, Midpoints)
    {
        int  failures = 0;
        auto check    = [&failures](double d, uint16_t expected, const char* what) {
            uint16_t got = convertBits(d);
            if(got != expected && failures++ < 16)
            {
                ADD_FAILURE() << what << " " << std::hexfloat << d << ": expected 0x" << std::hex
                              << expected << ", got 0x" << got;
            }
        };

        for(uint32_t sign : {0x0000u, 0x8000u})
        {
            // lo goes up to the largest finite magnitude, 0x7F7F
            for(uint32_t mag = 0; mag < 0x7F7F; ++mag)
            {
                uint16_t lo   = uint16_t(sign | mag);
                uint16_t hi   = uint16_t(sign | (mag + 1));
                double   a    = fromBits(lo);
                double   b    = fromBits(hi);
                double   mid  = (a + b) / 2; // exact in double
                uint16_t even = (mag & 1u) ? hi : lo;
                double   away = b > a ? std::numeric_limits<double>::infinity()
                                      : -std::numeric_limits<double>::infinity();

                check(a, lo, "value");
                check(mid, even, "midpoint");
                check(std::nextafter(mid, away), hi, "midpoint + 1 double ulp");
                check(std::nextafter(mid, -away), lo, "midpoint - 1 double ulp");
                check(std::nextafter(float(mid), float(away)), hi, "midpoint + 1 float ulp");
                check(std::nextafter(float(mid), float(-away)), lo, "midpoint - 1 float ulp");
            }
        }
        EXPECT_EQ(0, failures);
    }

    TEST(BFloat16Convert, OverflowAndSpecialValues)
    {
        double const maxBf16 = fromBits(0x7F7F);
        double const halfUlp = std::ldexp(1.0, 127 - 8); // half of the ulp at the max
        double const inf     = std::numeric_limits<double>::infinity();

        for(double s : {1.0, -1.0})
        {
            uint16_t const signBit = s < 0 ? 0x8000 : 0x0000;
            EXPECT_EQ(signBit | 0x7F7F, convertBits(s * maxBf16));
            EXPECT_EQ(signBit | 0x7F7F, convertBits(s * std::nextafter(maxBf16 + halfUlp, 0.0)));
            // The tie above the max rounds to even, which is Inf
            EXPECT_EQ(signBit | 0x7F80, convertBits(s * (maxBf16 + halfUlp)));
            EXPECT_EQ(signBit | 0x7F80, convertBits(s * double(std::numeric_limits<float>::max())));
            EXPECT_EQ(signBit | 0x7F80, convertBits(s * 1e39));
            EXPECT_EQ(signBit | 0x7F80, convertBits(s * std::numeric_limits<double>::max()));
            EXPECT_EQ(signBit | 0x7F80, convertBits(s * inf));

            // Below the bfloat16 subnormals, keeping the sign
            double const minSub = std::ldexp(1.0, -133);
            EXPECT_EQ(signBit | 0x0001, convertBits(s * minSub));
            EXPECT_EQ(signBit | 0x0000, convertBits(s * minSub / 2)); // tie to even
            EXPECT_EQ(signBit | 0x0001, convertBits(s * std::nextafter(minSub / 2, 1.0)));
            EXPECT_EQ(signBit | 0x0000, convertBits(s * std::ldexp(1.0, -200)));
            EXPECT_EQ(signBit | 0x0000, convertBits(s * std::numeric_limits<double>::denorm_min()));
            EXPECT_EQ(signBit | 0x0000, convertBits(s * 0.0));
        }

        // NaN stays NaN
        for(double nan : {std::numeric_limits<double>::quiet_NaN(),
                          -std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::signaling_NaN()})
        {
            uint16_t b = convertBits(nan);
            EXPECT_EQ(0x7F80, b & 0x7F80) << std::hex << b;
            EXPECT_NE(0, b & 0x007F) << std::hex << b;
        }
    }

} // namespace
