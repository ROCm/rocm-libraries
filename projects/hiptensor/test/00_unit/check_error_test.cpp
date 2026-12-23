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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// The error checks of the samples and tests (hiptensor_check_error.h): the library's header
// doesn't define them, and a check of a caller's variable named `status` checks that variable.
// No device work.

#include <hiptensor/hiptensor.h>

#if defined(CHECK_HIP_ERROR) || defined(CHECK_HIPTENSOR_ERROR)
#error "hiptensor.h defines CHECK_HIP_ERROR or CHECK_HIPTENSOR_ERROR"
#endif

#include "hiptensor_check_error.h"

#include <gtest/gtest.h>

#include <cstdlib>

namespace
{
    // Exits with 0 unless the check of `status` exits first.
    [[noreturn]] void checkHiptensorStatus(hiptensorStatus_t value)
    {
        hiptensorStatus_t status = value;
        CHECK_HIPTENSOR_ERROR(status);
        std::exit(0);
    }

    [[noreturn]] void checkHipStatus(hipError_t value)
    {
        hipError_t status = value;
        CHECK_HIP_ERROR(status);
        std::exit(0);
    }
} // namespace

// The check of a failed status named `status` prints that status and exits with EXIT_FAILURE.
TEST(CheckErrorDeathTest, CallerStatusNamedStatusIsChecked)
{
    EXPECT_EXIT(checkHiptensorStatus(HIPTENSOR_STATUS_INVALID_VALUE),
                ::testing::ExitedWithCode(EXIT_FAILURE),
                "hipTensor error: 'HIPTENSOR_STATUS_INVALID_VALUE'\\(7\\)");
    EXPECT_EXIT(checkHipStatus(hipErrorInvalidValue),
                ::testing::ExitedWithCode(EXIT_FAILURE),
                "hip error: .*\\(1\\)");
}

// The check of a successful status doesn't exit.
TEST(CheckErrorDeathTest, SuccessContinues)
{
    EXPECT_EXIT(checkHiptensorStatus(HIPTENSOR_STATUS_SUCCESS), ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(checkHipStatus(hipSuccess), ::testing::ExitedWithCode(0), "");
}

// A check is one statement, so it can be the branch of an if with an else.
TEST(CheckErrorTest, IsOneStatement)
{
    bool reached = false;
    if(reached)
        CHECK_HIPTENSOR_ERROR(HIPTENSOR_STATUS_SUCCESS);
    else
        reached = true;
    EXPECT_TRUE(reached);
}
