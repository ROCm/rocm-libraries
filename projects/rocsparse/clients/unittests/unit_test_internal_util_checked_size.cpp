/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

//
// Unit tests for the overflow-checked size helpers in rocsparse_checked_size.hpp.
//
// A failing helper must leave its output argument exactly as it was on entry, so no
// caller can ever read a partial value. On representable inputs the helpers return the
// values of the formulas they guard, in particular check_align_for_overflow<VALUE>
// returns the value of the unchecked rocsparse::align_size<VALUE>.
//

#include "unit_test_utils.hpp"

#include "rocsparse_checked_size.hpp"
#include "rocsparse_utility.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <limits>

namespace
{
    constexpr int64_t i64_max  = std::numeric_limits<int64_t>::max();
    constexpr size_t  size_max = std::numeric_limits<size_t>::max();
}

TEST(internal_util_checked_size, primitives_report_overflow_and_leave_output_unchanged)
{
    int64_t out = 7;
    EXPECT_TRUE(rocsparse::check_mul_for_overflow(int64_t{3}, int64_t{4}, out));
    EXPECT_EQ(out, int64_t{12});

    out = 7;
    EXPECT_FALSE(rocsparse::check_mul_for_overflow(i64_max, int64_t{2}, out));
    EXPECT_EQ(out, int64_t{7});

    out = 7;
    EXPECT_TRUE(rocsparse::check_add_for_overflow(i64_max - 1, int64_t{1}, out));
    EXPECT_EQ(out, i64_max);

    out = 7;
    EXPECT_FALSE(rocsparse::check_add_for_overflow(i64_max, int64_t{1}, out));
    EXPECT_EQ(out, int64_t{7});
}

TEST(internal_util_checked_size, three_operand_product_checks_both_multiplications)
{
    int64_t out = 7;
    EXPECT_TRUE(rocsparse::check_mul_for_overflow(int64_t{3}, int64_t{4}, int64_t{2}, out));
    EXPECT_EQ(out, int64_t{24});

    // The first product fits and the second does not: 2^31 * 2^31 * 2 = 2^63.
    out = 7;
    EXPECT_FALSE(
        rocsparse::check_mul_for_overflow(int64_t{1} << 31, int64_t{1} << 31, int64_t{2}, out));
    EXPECT_EQ(out, int64_t{7});

    // The first product already does not fit, although the last factor is 0.
    out = 7;
    EXPECT_FALSE(rocsparse::check_mul_for_overflow(i64_max, int64_t{2}, int64_t{0}, out));
    EXPECT_EQ(out, int64_t{7});

    // The same through the status helper, for example rows * cols * batch_count.
    int64_t count = 7;
    EXPECT_EQ(rocsparse::mul_count(int64_t{1} << 31, int64_t{1} << 31, int64_t{2}, count),
              rocsparse_status_invalid_size);
    EXPECT_EQ(count, int64_t{7});
    EXPECT_EQ(rocsparse::mul_count(3, 4, 2, count), rocsparse_status_success);
    EXPECT_EQ(count, int64_t{24});
}

TEST(internal_util_checked_size, check_align_returns_the_value_of_align_size)
{
    // Every size that rounds up without overflow gives the value of the unchecked
    // align_size<256>, including 0.
    const size_t sizes[] = {0, 1, 255, 256, 257, 1000, 4096, (size_t{1} << 40) + 1, size_max - 255};
    for(const size_t size : sizes)
    {
        size_t aligned = 99;
        EXPECT_TRUE(rocsparse::check_align_for_overflow(size, aligned)) << size;
        EXPECT_EQ(aligned, rocsparse::align_size<256>(size)) << size;
    }

    // The same for a different VALUE.
    size_t aligned = 99;
    EXPECT_TRUE(rocsparse::check_align_for_overflow<64>(65, aligned));
    EXPECT_EQ(aligned, rocsparse::align_size<64>(65));
    EXPECT_EQ(aligned, size_t{128});

    // The first size that does not round up is size_max - 254. align_size<256> wraps
    // around to 0 for it, the checked helper rejects it and leaves its output alone.
    for(const size_t size : {size_max - 254, size_max})
    {
        aligned = 99;
        EXPECT_FALSE(rocsparse::check_align_for_overflow(size, aligned)) << size;
        EXPECT_EQ(aligned, size_t{99}) << size;
        EXPECT_EQ(rocsparse::align_size<256>(size), size_t{0}) << size;
    }
}

TEST(internal_util_checked_size, aligned_byte_count_returns_the_value_of_align_size_of_t)
{
    // align_size<T>(n) = ceil(n * sizeof(T) / 256) * 256.
    for(const int64_t n :
        {int64_t{0}, int64_t{1}, int64_t{63}, int64_t{64}, int64_t{65}, int64_t{1000}})
    {
        size_t bytes = 99;
        EXPECT_EQ(rocsparse::aligned_byte_count(n, sizeof(float), bytes), rocsparse_status_success)
            << n;
        EXPECT_EQ(bytes, rocsparse::align_size<float>(static_cast<size_t>(n))) << n;
    }
}

TEST(internal_util_checked_size, status_helpers_leave_output_unchanged_on_failure)
{
    size_t total = 5;
    EXPECT_EQ(rocsparse::add_byte_count(total, size_max), rocsparse_status_invalid_size);
    EXPECT_EQ(total, size_t{5});

    // 2^61 * 8 bytes = 2^64 does not fit in size_t.
    size_t bytes = 99;
    EXPECT_EQ(rocsparse::byte_count(int64_t{1} << 61, 8, bytes), rocsparse_status_invalid_size);
    EXPECT_EQ(bytes, size_t{99});
    EXPECT_EQ(rocsparse::aligned_byte_count(int64_t{1} << 61, 8, bytes),
              rocsparse_status_invalid_size);
    EXPECT_EQ(bytes, size_t{99});

    // The product fits (2^64 - 2 bytes) but its rounding up to 256 does not.
    EXPECT_EQ(rocsparse::aligned_byte_count(i64_max, 2, bytes), rocsparse_status_invalid_size);
    EXPECT_EQ(bytes, size_t{99});

    // The aligned size fits, the sum with the running total does not.
    total = size_max - 100;
    EXPECT_EQ(rocsparse::add_aligned_byte_count(total, 1, 1), rocsparse_status_invalid_size);
    EXPECT_EQ(total, size_max - 100);

    int64_t count = 7;
    EXPECT_EQ(rocsparse::mul_count(i64_max, 2, count), rocsparse_status_invalid_size);
    EXPECT_EQ(count, int64_t{7});
}

TEST(internal_util_checked_size, status_helpers_agree_with_the_unchecked_formulas)
{
    // 3 * 4 * 2 elements of 8 bytes = 192 bytes, rounded up to 256.
    int64_t count = 0;
    EXPECT_EQ(rocsparse::mul_count(3, 4, 2, count), rocsparse_status_success);
    EXPECT_EQ(count, int64_t{24});

    size_t bytes = 0;
    EXPECT_EQ(rocsparse::byte_count(count, 8, bytes), rocsparse_status_success);
    EXPECT_EQ(bytes, size_t{192});
    EXPECT_EQ(rocsparse::aligned_byte_count(count, 8, bytes), rocsparse_status_success);
    EXPECT_EQ(bytes, size_t{256});

    size_t total = 100;
    EXPECT_EQ(rocsparse::add_byte_count(total, 28), rocsparse_status_success);
    EXPECT_EQ(total, size_t{128});
    EXPECT_EQ(rocsparse::add_aligned_byte_count(total, 24, 8), rocsparse_status_success);
    EXPECT_EQ(total, size_t{128 + 256});
}
