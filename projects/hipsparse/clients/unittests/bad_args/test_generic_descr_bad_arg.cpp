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

#include "hipsparse_local_dnmat.hpp"
#include "hipsparse_local_spvec.hpp"
#include "simple_test_helpers.hpp"

#include <gtest/gtest.h>
#include <hipsparse/hipsparse.h>
#include <string>

namespace
{
    using hipsparse_simple_test::DeviceBuffer;
    using hipsparse_simple_test::expect_each_argument_checked;
    using hipsparse_simple_test::null_if;
    using hipsparse_simple_test::SmallSpMat;

    class GenericDescrInvalidArgs : public ::testing::TestWithParam<int>
    {
    protected:
        DeviceBuffer<int>   d_row_ptr;
        DeviceBuffer<int>   d_col_ind;
        DeviceBuffer<float> d_val;
        DeviceBuffer<float> d_dense;

        void SetUp() override
        {
            ASSERT_HIP_SUCCESS(d_row_ptr.copy_from_host({0, 1, 2, 3, 4}));
            ASSERT_HIP_SUCCESS(d_col_ind.copy_from_host({0, 1, 2, 3}));
            ASSERT_HIP_SUCCESS(d_val.copy_from_host({1.0f, 1.0f, 1.0f, 1.0f}));
            ASSERT_HIP_SUCCESS(d_dense.allocate(16));
        }
    };

    TEST_P(GenericDescrInvalidArgs, SpVec)
    {
        hipsparseSpVecDescr_t descr   = nullptr;
        const auto            badIdx  = static_cast<hipsparseIndexType_t>(-1);
        const auto            badBase = static_cast<hipsparseIndexBase_t>(-1);
        const auto            badType = static_cast<hipDataType>(-1);

        ASSERT_EQ(hipsparseCreateSpVec(nullptr,
                                       4,
                                       4,
                                       d_col_ind.data(),
                                       d_val.data(),
                                       HIPSPARSE_INDEX_32I,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateSpVec(&descr,
                                       -1,
                                       4,
                                       d_col_ind.data(),
                                       d_val.data(),
                                       HIPSPARSE_INDEX_32I,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateSpVec(&descr,
                                       4,
                                       -1,
                                       d_col_ind.data(),
                                       d_val.data(),
                                       HIPSPARSE_INDEX_32I,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateSpVec(&descr,
                                       4,
                                       4,
                                       nullptr,
                                       d_val.data(),
                                       HIPSPARSE_INDEX_32I,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateSpVec(&descr,
                                       4,
                                       4,
                                       d_col_ind.data(),
                                       nullptr,
                                       HIPSPARSE_INDEX_32I,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateSpVec(&descr,
                                       4,
                                       4,
                                       d_col_ind.data(),
                                       d_val.data(),
                                       badIdx,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateSpVec(&descr,
                                       4,
                                       4,
                                       d_col_ind.data(),
                                       d_val.data(),
                                       HIPSPARSE_INDEX_32I,
                                       badBase,
                                       HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateSpVec(&descr,
                                       4,
                                       4,
                                       d_col_ind.data(),
                                       d_val.data(),
                                       HIPSPARSE_INDEX_32I,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       badType),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseDestroySpVec(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        void*                vals = nullptr;
        hipsparseIndexBase_t base = HIPSPARSE_INDEX_BASE_ZERO;
        ASSERT_EQ(hipsparseSpVecGetIndexBase(nullptr, &base), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVecGetValues(nullptr, &vals), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVecSetValues(nullptr, d_val.data()), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, DnVec)
    {
        hipsparseDnVecDescr_t descr   = nullptr;
        const auto            badType = static_cast<hipDataType>(-1);

        ASSERT_EQ(hipsparseCreateDnVec(nullptr, 4, d_val.data(), HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateDnVec(&descr, -1, d_val.data(), HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateDnVec(&descr, 4, nullptr, HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateDnVec(&descr, 4, d_val.data(), badType),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseDestroyDnVec(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        void* vals = nullptr;
        ASSERT_EQ(hipsparseDnVecGetValues(nullptr, &vals), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnVecSetValues(nullptr, d_val.data()), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, DnMat)
    {
        hipsparseDnMatDescr_t descr    = nullptr;
        const auto            badType  = static_cast<hipDataType>(-1);
        const auto            badOrder = static_cast<hipsparseOrder_t>(-1);

        ASSERT_EQ(
            hipsparseCreateDnMat(nullptr, 4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseCreateDnMat(&descr, -1, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseCreateDnMat(&descr, 4, -1, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseCreateDnMat(&descr, 4, 4, 0, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateDnMat(&descr, 4, 4, 4, nullptr, HIP_R_32F, HIPSPARSE_ORDER_COL),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseCreateDnMat(&descr, 4, 4, 4, d_dense.data(), badType, HIPSPARSE_ORDER_COL),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateDnMat(&descr, 4, 4, 4, d_dense.data(), HIP_R_32F, badOrder),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseDestroyDnMat(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        void* vals = nullptr;
        ASSERT_EQ(hipsparseDnMatGetValues(nullptr, &vals), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatSetValues(nullptr, d_dense.data()), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, SpMat)
    {
        hipsparseSpMatDescr_t descr   = nullptr;
        const auto            badIdx  = static_cast<hipsparseIndexType_t>(-1);
        const auto            badBase = static_cast<hipsparseIndexBase_t>(-1);
        const auto            badType = static_cast<hipDataType>(-1);

        ASSERT_EQ(hipsparseCreateCsr(nullptr,
                                     4,
                                     4,
                                     4,
                                     d_row_ptr.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateCsr(&descr,
                                     -1,
                                     4,
                                     4,
                                     d_row_ptr.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateCsr(&descr,
                                     4,
                                     4,
                                     4,
                                     d_row_ptr.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     badIdx,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateCsr(&descr,
                                     4,
                                     4,
                                     4,
                                     d_row_ptr.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     badBase,
                                     HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateCsr(&descr,
                                     4,
                                     4,
                                     4,
                                     d_row_ptr.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     badType),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseCreateCsc(nullptr,
                                     4,
                                     4,
                                     4,
                                     d_row_ptr.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateCoo(nullptr,
                                     4,
                                     4,
                                     4,
                                     d_col_ind.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateCooAoS(nullptr,
                                        4,
                                        4,
                                        4,
                                        d_col_ind.data(),
                                        d_val.data(),
                                        HIPSPARSE_INDEX_32I,
                                        HIPSPARSE_INDEX_BASE_ZERO,
                                        HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateBlockedEll(nullptr,
                                            4,
                                            4,
                                            2,
                                            2,
                                            d_col_ind.data(),
                                            d_val.data(),
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_BASE_ZERO,
                                            HIP_R_32F),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCreateBsr(nullptr,
                                     2,
                                     2,
                                     2,
                                     2,
                                     2,
                                     d_row_ptr.data(),
                                     d_col_ind.data(),
                                     d_val.data(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     HIP_R_32F,
                                     HIPSPARSE_ORDER_ROW),
                  HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseDestroySpMat(nullptr), HIPSPARSE_STATUS_INVALID_VALUE);

        SmallSpMat           mat(HIPSPARSE_FORMAT_CSR);
        int64_t              r = 0, c = 0, nnz = 0;
        hipsparseFormat_t    fmt  = HIPSPARSE_FORMAT_CSR;
        hipsparseIndexBase_t base = HIPSPARSE_INDEX_BASE_ZERO;
        void*                vals = nullptr;
        hipsparseFillMode_t  fill = HIPSPARSE_FILL_MODE_LOWER;

        ASSERT_EQ(hipsparseSpMatGetSize(nullptr, &r, &c, &nnz), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatGetFormat(nullptr, &fmt), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatGetIndexBase(nullptr, &base), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatGetValues(nullptr, &vals), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatSetValues(nullptr, d_val.data()), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMatGetAttribute(nullptr, HIPSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(
            hipsparseSpMatSetAttribute(nullptr, HIPSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)),
            HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatSetAttribute(
                      mat, static_cast<hipsparseSpMatAttribute_t>(-1), &fill, sizeof(fill)),
                  HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, CreateSpMatEveryArgument)
    {
        hipsparseSpMatDescr_t descr    = nullptr;
        const auto            badIdx   = static_cast<hipsparseIndexType_t>(-1);
        const auto            badBase  = static_cast<hipsparseIndexBase_t>(-1);
        const auto            badType  = static_cast<hipDataType>(-1);
        const auto            badOrder = static_cast<hipsparseOrder_t>(-1);

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateCoo(null_if(bad == 0, &descr),
                                         bad == 1 ? -1 : 4,
                                         bad == 2 ? -1 : 4,
                                         bad == 3 ? -1 : 4,
                                         null_if(bad == 4, d_col_ind.data()),
                                         null_if(bad == 5, d_col_ind.data()),
                                         null_if(bad == 6, d_dense.data()),
                                         bad == 7 ? badIdx : HIPSPARSE_INDEX_32I,
                                         bad == 8 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                         bad == 9 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateCsc(null_if(bad == 0, &descr),
                                         bad == 1 ? -1 : 4,
                                         bad == 2 ? -1 : 4,
                                         bad == 3 ? -1 : 4,
                                         null_if(bad == 4, d_row_ptr.data()),
                                         null_if(bad == 5, d_col_ind.data()),
                                         null_if(bad == 6, d_dense.data()),
                                         bad == 7 ? badIdx : HIPSPARSE_INDEX_32I,
                                         bad == 8 ? badIdx : HIPSPARSE_INDEX_32I,
                                         bad == 9 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                         bad == 10 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateBlockedEll(null_if(bad == 0, &descr),
                                                bad == 1 ? -1 : 4,
                                                bad == 2 ? -1 : 4,
                                                bad == 3 ? 0 : 2,
                                                bad == 4 ? -1 : 2,
                                                null_if(bad == 5, d_col_ind.data()),
                                                null_if(bad == 6, d_dense.data()),
                                                bad == 7 ? badIdx : HIPSPARSE_INDEX_32I,
                                                bad == 8 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                                bad == 9 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 13; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateSlicedEll(null_if(bad == 0, &descr),
                                               bad == 1 ? -1 : 4,
                                               bad == 2 ? -1 : 4,
                                               bad == 3 ? -1 : 4,
                                               bad == 4 ? -1 : 4,
                                               bad == 5 ? 0 : 2,
                                               null_if(bad == 6, d_row_ptr.data()),
                                               null_if(bad == 7, d_col_ind.data()),
                                               null_if(bad == 8, d_dense.data()),
                                               bad == 9 ? badIdx : HIPSPARSE_INDEX_32I,
                                               bad == 10 ? badIdx : HIPSPARSE_INDEX_32I,
                                               bad == 11 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                               bad == 12 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 14; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateBsr(null_if(bad == 0, &descr),
                                         bad == 1 ? -1 : 2,
                                         bad == 2 ? -1 : 2,
                                         bad == 3 ? -1 : 2,
                                         bad == 4 ? 0 : 2,
                                         bad == 5 ? 0 : 2,
                                         null_if(bad == 6, d_row_ptr.data()),
                                         null_if(bad == 7, d_col_ind.data()),
                                         null_if(bad == 8, d_dense.data()),
                                         bad == 9 ? badIdx : HIPSPARSE_INDEX_32I,
                                         bad == 10 ? badIdx : HIPSPARSE_INDEX_32I,
                                         bad == 11 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                         bad == 12 ? badType : HIP_R_32F,
                                         bad == 13 ? badOrder : HIPSPARSE_ORDER_ROW),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 9; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateCooAoS(null_if(bad == 0, &descr),
                                            bad == 1 ? -1 : 4,
                                            bad == 2 ? -1 : 4,
                                            bad == 3 ? -1 : 4,
                                            null_if(bad == 4, d_col_ind.data()),
                                            null_if(bad == 5, d_dense.data()),
                                            bad == 6 ? badIdx : HIPSPARSE_INDEX_32I,
                                            bad == 7 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                            bad == 8 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    TEST_P(GenericDescrInvalidArgs, CreateConstEveryArgument)
    {
        hipsparseConstSpVecDescr_t spvec    = nullptr;
        hipsparseConstDnVecDescr_t dnvec    = nullptr;
        hipsparseConstDnMatDescr_t dnmat    = nullptr;
        hipsparseConstSpMatDescr_t descr    = nullptr;
        const auto                 badIdx   = static_cast<hipsparseIndexType_t>(-1);
        const auto                 badBase  = static_cast<hipsparseIndexBase_t>(-1);
        const auto                 badType  = static_cast<hipDataType>(-1);
        const auto                 badOrder = static_cast<hipsparseOrder_t>(-1);

        for(int bad = 0; bad < 8; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstSpVec(null_if(bad == 0, &spvec),
                                                bad == 1 ? -1 : 4,
                                                bad == 2 ? -1 : 4,
                                                null_if(bad == 3, d_col_ind.data()),
                                                null_if(bad == 4, d_dense.data()),
                                                bad == 5 ? badIdx : HIPSPARSE_INDEX_32I,
                                                bad == 6 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                                bad == 7 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 4; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstDnVec(null_if(bad == 0, &dnvec),
                                                bad == 1 ? -1 : 4,
                                                null_if(bad == 2, d_dense.data()),
                                                bad == 3 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 7; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstDnMat(null_if(bad == 0, &dnmat),
                                                bad == 1 ? -1 : 4,
                                                bad == 2 ? -1 : 4,
                                                bad == 3 ? 0 : 4,
                                                null_if(bad == 4, d_dense.data()),
                                                bad == 5 ? badType : HIP_R_32F,
                                                bad == 6 ? badOrder : HIPSPARSE_ORDER_ROW),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstCsr(null_if(bad == 0, &descr),
                                              bad == 1 ? -1 : 4,
                                              bad == 2 ? -1 : 4,
                                              bad == 3 ? -1 : 4,
                                              null_if(bad == 4, d_row_ptr.data()),
                                              null_if(bad == 5, d_col_ind.data()),
                                              null_if(bad == 6, d_dense.data()),
                                              bad == 7 ? badIdx : HIPSPARSE_INDEX_32I,
                                              bad == 8 ? badIdx : HIPSPARSE_INDEX_32I,
                                              bad == 9 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                              bad == 10 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstCoo(null_if(bad == 0, &descr),
                                              bad == 1 ? -1 : 4,
                                              bad == 2 ? -1 : 4,
                                              bad == 3 ? -1 : 4,
                                              null_if(bad == 4, d_col_ind.data()),
                                              null_if(bad == 5, d_col_ind.data()),
                                              null_if(bad == 6, d_dense.data()),
                                              bad == 7 ? badIdx : HIPSPARSE_INDEX_32I,
                                              bad == 8 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                              bad == 9 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstCsc(null_if(bad == 0, &descr),
                                              bad == 1 ? -1 : 4,
                                              bad == 2 ? -1 : 4,
                                              bad == 3 ? -1 : 4,
                                              null_if(bad == 4, d_row_ptr.data()),
                                              null_if(bad == 5, d_col_ind.data()),
                                              null_if(bad == 6, d_dense.data()),
                                              bad == 7 ? badIdx : HIPSPARSE_INDEX_32I,
                                              bad == 8 ? badIdx : HIPSPARSE_INDEX_32I,
                                              bad == 9 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                              bad == 10 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstBlockedEll(null_if(bad == 0, &descr),
                                                     bad == 1 ? -1 : 4,
                                                     bad == 2 ? -1 : 4,
                                                     bad == 3 ? 0 : 2,
                                                     bad == 4 ? -1 : 2,
                                                     null_if(bad == 5, d_col_ind.data()),
                                                     null_if(bad == 6, d_dense.data()),
                                                     bad == 7 ? badIdx : HIPSPARSE_INDEX_32I,
                                                     bad == 8 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                                     bad == 9 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 13; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstSlicedEll(null_if(bad == 0, &descr),
                                                    bad == 1 ? -1 : 4,
                                                    bad == 2 ? -1 : 4,
                                                    bad == 3 ? -1 : 4,
                                                    bad == 4 ? -1 : 4,
                                                    bad == 5 ? 0 : 2,
                                                    null_if(bad == 6, d_row_ptr.data()),
                                                    null_if(bad == 7, d_col_ind.data()),
                                                    null_if(bad == 8, d_dense.data()),
                                                    bad == 9 ? badIdx : HIPSPARSE_INDEX_32I,
                                                    bad == 10 ? badIdx : HIPSPARSE_INDEX_32I,
                                                    bad == 11 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                                    bad == 12 ? badType : HIP_R_32F),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 14; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCreateConstBsr(null_if(bad == 0, &descr),
                                              bad == 1 ? -1 : 2,
                                              bad == 2 ? -1 : 2,
                                              bad == 3 ? -1 : 2,
                                              bad == 4 ? 0 : 2,
                                              bad == 5 ? 0 : 2,
                                              null_if(bad == 6, d_row_ptr.data()),
                                              null_if(bad == 7, d_col_ind.data()),
                                              null_if(bad == 8, d_dense.data()),
                                              bad == 9 ? badIdx : HIPSPARSE_INDEX_32I,
                                              bad == 10 ? badIdx : HIPSPARSE_INDEX_32I,
                                              bad == 11 ? badBase : HIPSPARSE_INDEX_BASE_ZERO,
                                              bad == 12 ? badType : HIP_R_32F,
                                              bad == 13 ? badOrder : HIPSPARSE_ORDER_ROW),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
    }

    TEST_P(GenericDescrInvalidArgs, SpMatGetters)
    {
        SmallSpMat            csrMat(HIPSPARSE_FORMAT_CSR);
        hipsparseSpMatDescr_t csr = csrMat;
        SmallSpMat            cscMat(HIPSPARSE_FORMAT_CSC);
        hipsparseSpMatDescr_t csc = cscMat;
        SmallSpMat            cooMat(HIPSPARSE_FORMAT_COO);
        hipsparseSpMatDescr_t coo = cooMat;
        SmallSpMat            cooaosMat(HIPSPARSE_FORMAT_COO_AOS);
        hipsparseSpMatDescr_t cooaos = cooaosMat;
        SmallSpMat            bellMat(HIPSPARSE_FORMAT_BLOCKED_ELL);
        hipsparseSpMatDescr_t bell = bellMat;
        int64_t               rows = 0, cols = 0, nnz = 0, dim = 0;
        void*                 p1   = nullptr;
        void*                 p2   = nullptr;
        void*                 p3   = nullptr;
        const void*           c1   = nullptr;
        const void*           c2   = nullptr;
        const void*           c3   = nullptr;
        hipsparseIndexType_t  idx1 = HIPSPARSE_INDEX_32I;
        hipsparseIndexType_t  idx2 = HIPSPARSE_INDEX_32I;
        hipsparseIndexBase_t  base = HIPSPARSE_INDEX_BASE_ZERO;
        hipDataType           type = HIP_R_32F;

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCsrGet(null_if(bad == 0, csr),
                                      null_if(bad == 1, &rows),
                                      null_if(bad == 2, &cols),
                                      null_if(bad == 3, &nnz),
                                      null_if(bad == 4, &p1),
                                      null_if(bad == 5, &p2),
                                      null_if(bad == 6, &p3),
                                      null_if(bad == 7, &idx1),
                                      null_if(bad == 8, &idx2),
                                      null_if(bad == 9, &base),
                                      null_if(bad == 10, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseConstCsrGet(
                          null_if(bad == 0, static_cast<hipsparseConstSpMatDescr_t>(csr)),
                          null_if(bad == 1, &rows),
                          null_if(bad == 2, &cols),
                          null_if(bad == 3, &nnz),
                          null_if(bad == 4, &c1),
                          null_if(bad == 5, &c2),
                          null_if(bad == 6, &c3),
                          null_if(bad == 7, &idx1),
                          null_if(bad == 8, &idx2),
                          null_if(bad == 9, &base),
                          null_if(bad == 10, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCscGet(null_if(bad == 0, csc),
                                      null_if(bad == 1, &rows),
                                      null_if(bad == 2, &cols),
                                      null_if(bad == 3, &nnz),
                                      null_if(bad == 4, &p1),
                                      null_if(bad == 5, &p2),
                                      null_if(bad == 6, &p3),
                                      null_if(bad == 7, &idx1),
                                      null_if(bad == 8, &idx2),
                                      null_if(bad == 9, &base),
                                      null_if(bad == 10, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 11; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseConstCscGet(
                          null_if(bad == 0, static_cast<hipsparseConstSpMatDescr_t>(csc)),
                          null_if(bad == 1, &rows),
                          null_if(bad == 2, &cols),
                          null_if(bad == 3, &nnz),
                          null_if(bad == 4, &c1),
                          null_if(bad == 5, &c2),
                          null_if(bad == 6, &c3),
                          null_if(bad == 7, &idx1),
                          null_if(bad == 8, &idx2),
                          null_if(bad == 9, &base),
                          null_if(bad == 10, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCooGet(null_if(bad == 0, coo),
                                      null_if(bad == 1, &rows),
                                      null_if(bad == 2, &cols),
                                      null_if(bad == 3, &nnz),
                                      null_if(bad == 4, &p1),
                                      null_if(bad == 5, &p2),
                                      null_if(bad == 6, &p3),
                                      null_if(bad == 7, &idx1),
                                      null_if(bad == 8, &base),
                                      null_if(bad == 9, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseConstCooGet(
                          null_if(bad == 0, static_cast<hipsparseConstSpMatDescr_t>(coo)),
                          null_if(bad == 1, &rows),
                          null_if(bad == 2, &cols),
                          null_if(bad == 3, &nnz),
                          null_if(bad == 4, &c1),
                          null_if(bad == 5, &c2),
                          null_if(bad == 6, &c3),
                          null_if(bad == 7, &idx1),
                          null_if(bad == 8, &base),
                          null_if(bad == 9, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseBlockedEllGet(null_if(bad == 0, bell),
                                             null_if(bad == 1, &rows),
                                             null_if(bad == 2, &cols),
                                             null_if(bad == 3, &dim),
                                             null_if(bad == 4, &nnz),
                                             null_if(bad == 5, &p1),
                                             null_if(bad == 6, &p2),
                                             null_if(bad == 7, &idx1),
                                             null_if(bad == 8, &base),
                                             null_if(bad == 9, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 10; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseConstBlockedEllGet(
                          null_if(bad == 0, static_cast<hipsparseConstSpMatDescr_t>(bell)),
                          null_if(bad == 1, &rows),
                          null_if(bad == 2, &cols),
                          null_if(bad == 3, &dim),
                          null_if(bad == 4, &nnz),
                          null_if(bad == 5, &c1),
                          null_if(bad == 6, &c2),
                          null_if(bad == 7, &idx1),
                          null_if(bad == 8, &base),
                          null_if(bad == 9, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 9; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCooAoSGet(null_if(bad == 0, cooaos),
                                         null_if(bad == 1, &rows),
                                         null_if(bad == 2, &cols),
                                         null_if(bad == 3, &nnz),
                                         null_if(bad == 4, &p1),
                                         null_if(bad == 5, &p2),
                                         null_if(bad == 6, &idx1),
                                         null_if(bad == 7, &base),
                                         null_if(bad == 8, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        ASSERT_EQ(hipsparseConstSpMatGetValues(nullptr, &c1), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseConstSpMatGetValues(csr, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatGetValues(csr, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatGetFormat(csr, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatGetIndexBase(csr, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, DenseAndSparseVectorGetters)
    {
        hipsparseLocalSpVec   spvecLocal(4,
                                       4,
                                       d_col_ind.data(),
                                       d_val.data(),
                                       HIPSPARSE_INDEX_32I,
                                       HIPSPARSE_INDEX_BASE_ZERO,
                                       HIP_R_32F);
        hipsparseLocalDnVec   dnvecLocal(4, d_val.data(), HIP_R_32F);
        hipsparseLocalDnMat   dnmatLocal(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        hipsparseSpVecDescr_t spvec = spvecLocal;
        hipsparseDnVecDescr_t dnvec = dnvecLocal;
        hipsparseDnMatDescr_t dnmat = dnmatLocal;

        hipsparseConstSpVecDescr_t cspvec = spvec;
        hipsparseConstDnVecDescr_t cdnvec = dnvec;
        hipsparseConstDnMatDescr_t cdnmat = dnmat;

        int64_t              rows = 0, cols = 0, ld = 0;
        void*                p1    = nullptr;
        void*                p2    = nullptr;
        const void*          c1    = nullptr;
        const void*          c2    = nullptr;
        hipsparseIndexType_t idx   = HIPSPARSE_INDEX_32I;
        hipsparseIndexBase_t base  = HIPSPARSE_INDEX_BASE_ZERO;
        hipDataType          type  = HIP_R_32F;
        hipsparseOrder_t     order = HIPSPARSE_ORDER_COL;

        for(int bad = 0; bad < 8; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseSpVecGet(null_if(bad == 0, spvec),
                                        null_if(bad == 1, &rows),
                                        null_if(bad == 2, &cols),
                                        null_if(bad == 3, &p1),
                                        null_if(bad == 4, &p2),
                                        null_if(bad == 5, &idx),
                                        null_if(bad == 6, &base),
                                        null_if(bad == 7, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 8; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseConstSpVecGet(null_if(bad == 0, cspvec),
                                             null_if(bad == 1, &rows),
                                             null_if(bad == 2, &cols),
                                             null_if(bad == 3, &c1),
                                             null_if(bad == 4, &c2),
                                             null_if(bad == 5, &idx),
                                             null_if(bad == 6, &base),
                                             null_if(bad == 7, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 4; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseDnVecGet(null_if(bad == 0, dnvec),
                                        null_if(bad == 1, &rows),
                                        null_if(bad == 2, &p1),
                                        null_if(bad == 3, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 4; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseConstDnVecGet(null_if(bad == 0, cdnvec),
                                             null_if(bad == 1, &rows),
                                             null_if(bad == 2, &c1),
                                             null_if(bad == 3, &type)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 7; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseDnMatGet(null_if(bad == 0, dnmat),
                                        null_if(bad == 1, &rows),
                                        null_if(bad == 2, &cols),
                                        null_if(bad == 3, &ld),
                                        null_if(bad == 4, &p1),
                                        null_if(bad == 5, &type),
                                        null_if(bad == 6, &order)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 7; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseConstDnMatGet(null_if(bad == 0, cdnmat),
                                             null_if(bad == 1, &rows),
                                             null_if(bad == 2, &cols),
                                             null_if(bad == 3, &ld),
                                             null_if(bad == 4, &c1),
                                             null_if(bad == 5, &type),
                                             null_if(bad == 6, &order)),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        ASSERT_EQ(hipsparseSpVecGetValues(spvec, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVecSetValues(spvec, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseConstSpVecGetValues(nullptr, &c1), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseConstSpVecGetValues(cspvec, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnVecGetValues(dnvec, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnVecSetValues(dnvec, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseConstDnVecGetValues(nullptr, &c1), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseConstDnVecGetValues(cdnvec, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatGetValues(dnmat, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatSetValues(dnmat, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseConstDnMatGetValues(nullptr, &c1), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseConstDnMatGetValues(cdnmat, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpVecGetIndexBase(cspvec, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, SetPointers)
    {
        SmallSpMat            csrMat(HIPSPARSE_FORMAT_CSR);
        hipsparseSpMatDescr_t csr = csrMat;
        SmallSpMat            cscMat(HIPSPARSE_FORMAT_CSC);
        hipsparseSpMatDescr_t csc = cscMat;
        SmallSpMat            cooMat(HIPSPARSE_FORMAT_COO);
        hipsparseSpMatDescr_t coo = cooMat;
        SmallSpMat            bellMat(HIPSPARSE_FORMAT_BLOCKED_ELL);
        hipsparseSpMatDescr_t bell = bellMat;

        for(int bad = 0; bad < 4; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCsrSetPointers(null_if(bad == 0, csr),
                                              null_if(bad == 1, d_row_ptr.data()),
                                              null_if(bad == 2, d_col_ind.data()),
                                              null_if(bad == 3, d_val.data())),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 4; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCscSetPointers(null_if(bad == 0, csc),
                                              null_if(bad == 1, d_row_ptr.data()),
                                              null_if(bad == 2, d_col_ind.data()),
                                              null_if(bad == 3, d_val.data())),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 4; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseCooSetPointers(null_if(bad == 0, coo),
                                              null_if(bad == 1, d_col_ind.data()),
                                              null_if(bad == 2, d_col_ind.data()),
                                              null_if(bad == 3, d_val.data())),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }

        for(int bad = 0; bad < 3; ++bad)
        {
            SCOPED_TRACE("invalid argument index " + std::to_string(bad));
            ASSERT_EQ(hipsparseBlockedEllSetPointers(null_if(bad == 0, bell),
                                                     null_if(bad == 1, d_col_ind.data()),
                                                     null_if(bad == 2, d_dense.data())),
                      HIPSPARSE_STATUS_INVALID_VALUE);
        }
        ASSERT_EQ(hipsparseSpMatSetValues(csr, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, StridedBatch)
    {
        SmallSpMat          csr(HIPSPARSE_FORMAT_CSR);
        SmallSpMat          coo(HIPSPARSE_FORMAT_COO);
        hipsparseLocalDnMat dnmat(4, 4, 4, d_dense.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        int                 count  = 0;
        int64_t             stride = 0;

        ASSERT_EQ(hipsparseSpMatGetStridedBatch(nullptr, &count), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatGetStridedBatch(csr, nullptr), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatSetStridedBatch(nullptr, 2), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatSetStridedBatch(csr, 0), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseSpMatSetStridedBatch(csr, -1), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseCooSetStridedBatch(nullptr, 2, 4), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCooSetStridedBatch(coo, 0, 4), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCooSetStridedBatch(coo, -1, 4), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCooSetStridedBatch(coo, 2, -1), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseCsrSetStridedBatch(nullptr, 2, 5, 4), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCsrSetStridedBatch(csr, 0, 5, 4), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCsrSetStridedBatch(csr, -1, 5, 4), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCsrSetStridedBatch(csr, 2, -1, 4), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseCsrSetStridedBatch(csr, 2, 5, -1), HIPSPARSE_STATUS_INVALID_VALUE);

        ASSERT_EQ(hipsparseDnMatGetStridedBatch(nullptr, &count, &stride),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatGetStridedBatch(dnmat, nullptr, &stride),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatGetStridedBatch(dnmat, &count, nullptr),
                  HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatSetStridedBatch(nullptr, 2, 16), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatSetStridedBatch(dnmat, 0, 16), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatSetStridedBatch(dnmat, -1, 16), HIPSPARSE_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipsparseDnMatSetStridedBatch(dnmat, 2, -1), HIPSPARSE_STATUS_INVALID_VALUE);
    }

    TEST_P(GenericDescrInvalidArgs, CreateEachArgument)
    {
        hipsparseSpMatDescr_t      mat        = nullptr;
        hipsparseConstSpMatDescr_t constMat   = nullptr;
        hipsparseDnMatDescr_t      dense      = nullptr;
        hipsparseConstDnMatDescr_t constDense = nullptr;

        int*       ptr  = d_col_ind.data();
        int*       ind  = d_col_ind.data();
        auto*      val  = d_val.data();
        const auto i32  = HIPSPARSE_INDEX_32I;
        const auto base = HIPSPARSE_INDEX_BASE_ZERO;

        expect_each_argument_checked("hipsparseCreateCsr",
                                     hipsparseCreateCsr,
                                     {},
                                     &mat,
                                     4,
                                     4,
                                     4,
                                     ptr,
                                     ind,
                                     val,
                                     i32,
                                     i32,
                                     base,
                                     HIP_R_32F);
        expect_each_argument_checked("hipsparseCreateBlockedEll",
                                     hipsparseCreateBlockedEll,
                                     {},
                                     &mat,
                                     4,
                                     4,
                                     2,
                                     2,
                                     ind,
                                     val,
                                     i32,
                                     base,
                                     HIP_R_32F);
        expect_each_argument_checked("hipsparseCreateConstBlockedEll",
                                     hipsparseCreateConstBlockedEll,
                                     {},
                                     &constMat,
                                     4,
                                     4,
                                     2,
                                     2,
                                     ind,
                                     val,
                                     i32,
                                     base,
                                     HIP_R_32F);
        expect_each_argument_checked("hipsparseCreateDnMat",
                                     hipsparseCreateDnMat,
                                     {},
                                     &dense,
                                     4,
                                     4,
                                     4,
                                     val,
                                     HIP_R_32F,
                                     HIPSPARSE_ORDER_COL);
        expect_each_argument_checked("hipsparseCreateConstDnMat",
                                     hipsparseCreateConstDnMat,
                                     {},
                                     &constDense,
                                     4,
                                     4,
                                     4,
                                     val,
                                     HIP_R_32F,
                                     HIPSPARSE_ORDER_COL);

        SmallSpMat coo(HIPSPARSE_FORMAT_COO);
        int64_t    rows = 0;
        int64_t    cols = 0;
        int64_t    nnz  = 0;
        expect_each_argument_checked(
            "hipsparseSpMatGetSize", hipsparseSpMatGetSize, {}, coo, &rows, &cols, &nnz);
    }

    // Zero strides are valid for a single batch.
    TEST_P(GenericDescrInvalidArgs, StridedBatchZeroStride)
    {
        SmallSpMat          csr(HIPSPARSE_FORMAT_CSR);
        SmallSpMat          csc(HIPSPARSE_FORMAT_CSC);
        SmallSpMat          coo(HIPSPARSE_FORMAT_COO);
        hipsparseLocalDnMat dense(4, 4, 4, d_val.data(), HIP_R_32F, HIPSPARSE_ORDER_COL);
        ASSERT_EQ(hipsparseCsrSetStridedBatch(csr, 1, 0, 0), HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(hipsparseCsrSetStridedBatch(csc, 1, 0, 0), HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(hipsparseCooSetStridedBatch(coo, 1, 0), HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(hipsparseDnMatSetStridedBatch(dense, 1, 0), HIPSPARSE_STATUS_SUCCESS);
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, GenericDescrInvalidArgs, ::testing::Values(0));
} // namespace
