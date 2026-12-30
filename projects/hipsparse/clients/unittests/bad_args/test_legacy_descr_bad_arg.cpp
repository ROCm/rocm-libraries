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
    using hipsparse_simple_test::LocalMatDescr;

    class LegacyDescrInvalidArgs : public ::testing::TestWithParam<int>
    {
    protected:
        LocalMatDescr descr;
    };

    TEST_P(LegacyDescrInvalidArgs, MatDescr)
    {
        ASSERT_EQ(hipsparseCreateMatDescr(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyMatDescr(nullptr), HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(hipsparseCopyMatDescr(nullptr, descr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCopyMatDescr(descr, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseSetMatType(nullptr, HIPSPARSE_MATRIX_TYPE_GENERAL),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSetMatType(descr, static_cast<hipsparseMatrixType_t>(-1)),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseSetMatFillMode(nullptr, HIPSPARSE_FILL_MODE_LOWER),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSetMatFillMode(descr, static_cast<hipsparseFillMode_t>(-1)),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseSetMatDiagType(nullptr, HIPSPARSE_DIAG_TYPE_NON_UNIT),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSetMatDiagType(descr, static_cast<hipsparseDiagType_t>(-1)),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseSetMatIndexBase(nullptr, HIPSPARSE_INDEX_BASE_ZERO),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSetMatIndexBase(descr, static_cast<hipsparseIndexBase_t>(-1)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(LegacyDescrInvalidArgs, HybAndInfoStructs)
    {
        ASSERT_EQ(hipsparseCreateHybMat(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyHybMat(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseCreateBsrsv2Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyBsrsv2Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateBsrsm2Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyBsrsm2Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateCsrsv2Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyCsrsv2Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateCsrsm2Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyCsrsm2Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateColorInfo(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyColorInfo(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateBsrilu02Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyBsrilu02Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateCsrilu02Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyCsrilu02Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateBsric02Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyBsric02Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateCsric02Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyCsric02Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateCsrgemm2Info(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyCsrgemm2Info(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreatePruneInfo(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyPruneInfo(nullptr), HIPSPARSE_STATUS_SUCCESS);

        ASSERT_EQ(hipsparseCreateCsru2csrInfo(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDestroyCsru2csrInfo(nullptr), HIPSPARSE_STATUS_SUCCESS);
    }

    // These getters return the property itself, so there is no status to report an error with.
    // A null descriptor must yield the default property rather than crash.
    TEST_P(LegacyDescrInvalidArgs, MatDescrGetters)
    {
        ASSERT_EQ(hipsparseGetMatType(nullptr), HIPSPARSE_MATRIX_TYPE_GENERAL);
        ASSERT_EQ(hipsparseGetMatFillMode(nullptr), HIPSPARSE_FILL_MODE_LOWER);
        ASSERT_EQ(hipsparseGetMatDiagType(nullptr), HIPSPARSE_DIAG_TYPE_NON_UNIT);
        ASSERT_EQ(hipsparseGetMatIndexBase(nullptr), HIPSPARSE_INDEX_BASE_ZERO);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, LegacyDescrInvalidArgs, ::testing::Values(0));
} // namespace
