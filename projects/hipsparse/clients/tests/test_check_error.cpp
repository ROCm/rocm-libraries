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

#include "unit.hpp"
#include "utility.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>

// Host-only. The pre_checkin prefix is the name CI selects. TheRock matches
// pre_checkin/* and Jenkins matches *checkin*. A plain TEST() has no such
// prefix, so it never runs in either lane.
class check_error : public testing::TestWithParam<int>
{
};

namespace
{
    void expect_message_has_location_and_call(const std::runtime_error& error, const char* call)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find(__FILE__), std::string::npos) << message;
        EXPECT_NE(message.find(call), std::string::npos) << message;
    }
}

TEST_P(check_error, throws_with_location)
{
    EXPECT_NO_THROW(CHECK_HIP_ERROR(hipSuccess));
    EXPECT_THROW(CHECK_HIP_ERROR(hipErrorInvalidValue), std::runtime_error);
    try
    {
        CHECK_HIP_ERROR(hipErrorInvalidValue);
        FAIL() << "CHECK_HIP_ERROR did not throw";
    }
    catch(const std::runtime_error& error)
    {
        expect_message_has_location_and_call(error, "hipErrorInvalidValue");
    }

    EXPECT_NO_THROW(CHECK_HIPSPARSE_ERROR(HIPSPARSE_STATUS_SUCCESS));
    EXPECT_THROW(CHECK_HIPSPARSE_ERROR(HIPSPARSE_STATUS_INVALID_VALUE), std::runtime_error);
    try
    {
        CHECK_HIPSPARSE_ERROR(HIPSPARSE_STATUS_INVALID_VALUE);
        FAIL() << "CHECK_HIPSPARSE_ERROR did not throw";
    }
    catch(const std::runtime_error& error)
    {
        expect_message_has_location_and_call(error, "HIPSPARSE_STATUS_INVALID_VALUE");
    }
}

TEST_P(check_error, unit_check_reports_first_mismatch)
{
    // The third entry is padding, not part of the two-by-two matrix.
    const int cpu[] = {1, 2, -1, 3, 4};
    const int gpu[] = {1, 2, 99, 5, 6};
    EXPECT_NO_THROW(CHECK_UNIT_ERROR(unit_check_general(2, 1, 3, cpu, gpu)));
    EXPECT_FALSE(unit_check_near(2, 2, 3, cpu, gpu, 100.0, 100.0));

    try
    {
        CHECK_UNIT_ERROR(unit_check_general(2, 2, 3, cpu, gpu));
        FAIL() << "Verification continued after a mismatch";
    }
    catch(const std::runtime_error& error)
    {
        expect_message_has_location_and_call(error, "unit_check_general");
        const std::string message = error.what();
        EXPECT_NE(message.find("(0, 1)"), std::string::npos);
        EXPECT_NE(message.find("CPU=3"), std::string::npos);
        EXPECT_NE(message.find("GPU=5"), std::string::npos);
    }
}

namespace
{
    template <typename T>
    void check_ulp_boundary()
    {
        for(T cpu : {T(-1), T(0), T(1)})
        {
            T gpu = cpu;
            for(int i = 0; i < 4; ++i)
            {
                gpu = std::nextafter(gpu, T(2));
            }
            EXPECT_TRUE(unit_check_general(1, 1, 1, &cpu, &gpu));
            gpu = std::nextafter(gpu, T(2));
            EXPECT_FALSE(unit_check_general(1, 1, 1, &cpu, &gpu));
        }

        const T nan = std::numeric_limits<T>::quiet_NaN();
        EXPECT_FALSE(unit_check_general(1, 1, 1, &nan, &nan));
        EXPECT_FALSE(unit_check_near(1, 1, 1, &nan, &nan));
    }
}

TEST_P(check_error, unit_check_floating_point)
{
    check_ulp_boundary<float>();
    check_ulp_boundary<double>();

    const float cpu = 4.0f;
    const float gpu = 4.5f;
    EXPECT_TRUE(unit_check_near(1, 1, 1, &cpu, &gpu, 0.125, 0.0));
    EXPECT_TRUE(unit_check_near(1, 1, 1, &cpu, &gpu, 0.0, 0.5));
    EXPECT_THROW(CHECK_UNIT_ERROR(unit_check_near(1, 1, 1, &cpu, &gpu)), std::runtime_error);
}

namespace
{
    template <typename T>
    void check_complex_magnitude()
    {
        // |3 + 4i| = 5, so a relative tolerance of 1/8 permits an error of 0.625.
        const T cpu = make_DataType<T>(3.0, 4.0);
        T       gpu = make_DataType<T>(3.0, 4.625);
        EXPECT_FALSE(unit_check_general(1, 1, 1, &cpu, &gpu));
        EXPECT_TRUE(unit_check_near(1, 1, 1, &cpu, &gpu, 0.125, 0.0));

        // Neither component alone exceeds 0.625, but the complex difference does.
        gpu               = make_DataType<T>(3.5, 4.5);
        const auto result = unit_check_near(1, 1, 1, &cpu, &gpu, 0.125, 0.0);
        EXPECT_FALSE(result);
        EXPECT_NE(result.message.find("CPU=(3,4)"), std::string::npos);
        EXPECT_NE(result.message.find("GPU=(3.5,4.5)"), std::string::npos);
        EXPECT_NE(result.message.find("tolerance=0.625"), std::string::npos);

        // Equal magnitudes do not imply equal complex values.
        gpu = make_DataType<T>(3.0, -4.0);
        EXPECT_FALSE(unit_check_near(1, 1, 1, &cpu, &gpu));

        const T zero = make_DataType<T>(0.0);
        EXPECT_TRUE(unit_check_near(1, 1, 1, &zero, &gpu, 0.0, 5.0));
        EXPECT_FALSE(unit_check_near(1, 1, 1, &zero, &gpu, 0.0, 4.0));

        gpu = make_DataType<T>(3.0, std::numeric_limits<double>::quiet_NaN());
        EXPECT_FALSE(unit_check_near(1, 1, 1, &cpu, &gpu));
        gpu = make_DataType<T>(std::numeric_limits<double>::infinity(), 4.0);
        EXPECT_FALSE(unit_check_near(1, 1, 1, &gpu, &cpu));
    }
}

TEST_P(check_error, unit_check_complex_magnitude)
{
    check_complex_magnitude<hipComplex>();
    check_complex_magnitude<hipDoubleComplex>();

    const auto cpu = make_hipDoubleComplex(1e10, 2.0);
    const auto gpu = make_hipDoubleComplex(1e10, 2.5);
    EXPECT_FALSE(unit_check_general(1, 1, 1, &cpu, &gpu));
    EXPECT_TRUE(unit_check_near(1, 1, 1, &cpu, &gpu));
}

TEST_P(check_error, unit_check_low_precision)
{
    const hipsparseFloat16 half_cpu(1.0f);
    const hipsparseFloat16 half_gpu(1.005f);
    EXPECT_FALSE(unit_check_general(1, 1, 1, &half_cpu, &half_gpu));
    EXPECT_TRUE(unit_check_near(1, 1, 1, &half_cpu, &half_gpu));

    const hipsparseBfloat16 bf_cpu(1.0f);
    const hipsparseBfloat16 bf_gpu(1.05f);
    EXPECT_FALSE(unit_check_general(1, 1, 1, &bf_cpu, &bf_gpu));
    EXPECT_TRUE(unit_check_near(1, 1, 1, &bf_cpu, &bf_gpu));
    EXPECT_FALSE(unit_check_near(1, 1, 1, &bf_cpu, &bf_gpu, 0.01, 0.0));
}

INSTANTIATE_TEST_SUITE_P(pre_checkin, check_error, testing::Values(0));
