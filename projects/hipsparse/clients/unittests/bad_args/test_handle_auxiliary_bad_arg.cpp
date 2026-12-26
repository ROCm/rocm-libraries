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

#include "simple_test_helpers.hpp"

#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>

namespace
{
    class HandleAuxiliaryInvalidArgs : public ::testing::TestWithParam<int>
    {
    protected:
        hipsparseLocalHandle_t handle;
    };

    TEST_P(HandleAuxiliaryInvalidArgs, HandleLifecycleAndState)
    {
        hipStream_t            stream  = nullptr;
        hipsparsePointerMode_t mode    = HIPSPARSE_POINTER_MODE_HOST;
        const auto             badMode = static_cast<hipsparsePointerMode_t>(-1);
        int                    version = 0;
        char                   rev[64] = {};

        ASSERT_EQ(hipsparseCreate(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroy(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseSetStream(nullptr, stream), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseGetStream(nullptr, &stream), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseGetStream(handle, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseSetPointerMode(nullptr, mode), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSetPointerMode(handle, badMode), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseGetVersion(nullptr, &version), HIPSPARSE_STATUS_NOT_INITIALIZED);
        ASSERT_EQ(hipsparseGetVersion(handle, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseGetGitRevision(nullptr, rev), HIPSPARSE_STATUS_NOT_INITIALIZED);
        ASSERT_EQ(hipsparseGetGitRevision(handle, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(HandleAuxiliaryInvalidArgs, GetPointerMode)
    {
        hipsparsePointerMode_t mode = HIPSPARSE_POINTER_MODE_HOST;
        ASSERT_EQ(hipsparseGetPointerMode(nullptr, &mode), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseGetPointerMode(handle, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(HandleAuxiliaryInvalidArgs, ErrorNameAndString)
    {
        const auto badStatus = static_cast<hipsparseStatus_t>(-1);

        ASSERT_STREQ(hipsparseGetErrorName(badStatus), "Unrecognized status code");
        ASSERT_STREQ(hipsparseGetErrorString(badStatus), "Unrecognized status code");
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, HandleAuxiliaryInvalidArgs, ::testing::Values(0));
} // namespace
