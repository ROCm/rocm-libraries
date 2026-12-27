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

#include "hipsparse_local_descr.hpp"
#include "hipsparse_local_dnmat.hpp"
#include "hipsparse_local_dnvec.hpp"
#include "hipsparse_local_handle.hpp"
#include "hipsparse_local_spmat.hpp"
#include "hipsparse_local_spvec.hpp"
#include "hipsparse_test_unique_ptr.hpp"
#include "utility.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <vector>

// Every public hipSPARSE routine that takes a hipDataType by value has one test
// here. Each test checks three kinds of value:
//
//   - a supported value (HIP_R_32F): the call succeeds,
//   - a valid hipDataType that hipSPARSE does not support (HIP_R_8U, HIP_C_16F):
//     the call returns HIPSPARSE_STATUS_NOT_SUPPORTED,
//   - a value outside the hipDataType enumeration (-1): the call returns
//     HIPSPARSE_STATUS_INVALID_VALUE.
//
// The compute routines receive otherwise valid arguments (a real handle, real
// descriptors and a real buffer), so the datatype is the only reason for the
// error. Each test loops over type_cases and calls the routine once per entry.
// The supported value comes last at every stage of a multi-stage routine, so a
// rejected call that modified a descriptor would break the supported call.
//
// The pre_checkin prefix is the name CI selects. TheRock matches pre_checkin/*
// and Jenkins matches *checkin*. A plain TEST() has no such prefix, so it never
// runs in either lane.

using namespace hipsparse_test;

namespace
{
    constexpr hipDataType supported_type = HIP_R_32F;
    const hipDataType     not_a_type     = static_cast<hipDataType>(-1);

    constexpr hipsparseOperation_t op_n  = HIPSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr hipsparseIndexType_t idx32 = HIPSPARSE_INDEX_32I;
    constexpr hipsparseIndexBase_t base0 = HIPSPARSE_INDEX_BASE_ZERO;

    // A hipDataType and the status that every routine returns for it.
    struct type_case
    {
        hipDataType       type;
        hipsparseStatus_t status;
    };

    // Every test calls its routine once for each entry. The supported type comes last, so a
    // rejected call that changed an argument would make the supported call fail.
    const type_case type_cases[] = {{HIP_R_8U, HIPSPARSE_STATUS_NOT_SUPPORTED},
                                    {HIP_C_16F, HIPSPARSE_STATUS_NOT_SUPPORTED},
                                    {not_a_type, HIPSPARSE_STATUS_INVALID_VALUE},
                                    {supported_type, HIPSPARSE_STATUS_SUCCESS}};

    // SpGEMM does not execute the integer types HIP_R_8I and HIP_R_32I, which are valid
    // hipDataType values that other routines accept.
    const type_case spgemm_type_cases[] = {{HIP_R_8U, HIPSPARSE_STATUS_NOT_SUPPORTED},
                                           {HIP_C_16F, HIPSPARSE_STATUS_NOT_SUPPORTED},
                                           {HIP_R_8I, HIPSPARSE_STATUS_NOT_SUPPORTED},
                                           {HIP_R_32I, HIPSPARSE_STATUS_NOT_SUPPORTED},
                                           {not_a_type, HIPSPARSE_STATUS_INVALID_VALUE},
                                           {supported_type, HIPSPARSE_STATUS_SUCCESS}};

    // A descriptor creation call that succeeds returns a descriptor. A rejected call leaves the
    // output descriptor untouched.
    template <typename Descr>
    void expect_created(const type_case& c, Descr descr)
    {
        if(c.status == HIPSPARSE_STATUS_SUCCESS)
        {
            EXPECT_NE(descr, nullptr);
        }
        else
        {
            EXPECT_EQ(descr, nullptr);
        }
    }

    template <typename T>
    hipsparse_unique_ptr make_device(const std::vector<T>& host)
    {
        const size_t         bytes = std::max<size_t>(sizeof(T) * host.size(), 1);
        hipsparse_unique_ptr ptr{device_malloc(bytes), device_free};
        if(!host.empty())
        {
            CHECK_HIP_ERROR(
                hipMemcpy(ptr.get(), host.data(), sizeof(T) * host.size(), hipMemcpyHostToDevice));
        }
        return ptr;
    }

    // A routine that needs no workspace expects a null buffer. device_malloc(0)
    // returns one.
    hipsparse_unique_ptr make_buffer(size_t bytes)
    {
        hipsparse_unique_ptr ptr{device_malloc(bytes), device_free};
        if(bytes > 0)
        {
            CHECK_HIP_ERROR(hipMemset(ptr.get(), 0, bytes));
        }
        return ptr;
    }

    // A 2x2 problem that every routine below can run on. A is diag(2, 3) in CSR
    // form, which is also a valid triangular matrix for the solvers.
    struct problem
    {
        hipsparseLocalHandle_t handle;

        hipsparse_unique_ptr ptr3          = make_device(std::vector<int>{0, 1, 2});
        hipsparse_unique_ptr idx2          = make_device(std::vector<int>{0, 1});
        hipsparse_unique_ptr idx4          = make_device(std::vector<int>{0, 1, 0, 1});
        hipsparse_unique_ptr idx1          = make_device(std::vector<int>{0});
        hipsparse_unique_ptr slice_offsets = make_device(std::vector<int>{0, 2});
        hipsparse_unique_ptr val1          = make_device(std::vector<float>{1});
        hipsparse_unique_ptr val2          = make_device(std::vector<float>{2, 3});
        hipsparse_unique_ptr val2_out      = make_device(std::vector<float>{0, 0});
        hipsparse_unique_ptr val4          = make_device(std::vector<float>{2, 0, 0, 3});
        hipsparse_unique_ptr vec_x         = make_device(std::vector<float>{1, 1});
        hipsparse_unique_ptr vec_y         = make_device(std::vector<float>{0, 0});
        hipsparse_unique_ptr mat_x         = make_device(std::vector<float>{1, 0, 0, 1});
        hipsparse_unique_ptr mat_y         = make_device(std::vector<float>{0, 0, 0, 0});

        hipsparseLocalCsr   A;
        hipsparseLocalCsr   C_pattern; // A's pattern with writable values, for SDDMM
        hipsparseLocalDnVec x;
        hipsparseLocalDnVec y;
        hipsparseLocalSpVec sx;
        hipsparseLocalDnMat X;
        hipsparseLocalDnMat Y;

        float alpha = 1.0f;
        float beta  = 0.0f;

        problem()
            : A(2, 2, 2, ptr3.get(), idx2.get(), val2.get(), idx32, idx32, base0, supported_type)
            , C_pattern(2,
                        2,
                        2,
                        ptr3.get(),
                        idx2.get(),
                        val2_out.get(),
                        idx32,
                        idx32,
                        base0,
                        supported_type)
            , x(2, vec_x.get(), supported_type)
            , y(2, vec_y.get(), supported_type)
            , sx(2, 1, idx1.get(), val1.get(), idx32, base0, supported_type)
            , X(2, 2, 2, mat_x.get(), supported_type, HIPSPARSE_ORDER_COL)
            , Y(2, 2, 2, mat_y.get(), supported_type, HIPSPARSE_ORDER_COL)
        {
        }
    };
}

class datatype_validation : public testing::TestWithParam<int>
{
};

//
// Descriptor creation
//

TEST_P(datatype_validation, hipsparseCreateSpVec)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpVecDescr_t descr = nullptr;
        EXPECT_EQ(
            hipsparseCreateSpVec(&descr, 2, 1, p.idx1.get(), p.val1.get(), idx32, base0, c.type),
            c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpVec(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateDnVec)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseDnVecDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateDnVec(&descr, 2, p.vec_x.get(), c.type), c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroyDnVec(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstSpVec)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstSpVecDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateConstSpVec(
                      &descr, 2, 1, p.idx1.get(), p.val1.get(), idx32, base0, c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpVec(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstDnVec)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstDnVecDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateConstDnVec(&descr, 2, p.vec_x.get(), c.type), c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroyDnVec(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstDnMat)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstDnMatDescr_t descr = nullptr;
        EXPECT_EQ(
            hipsparseCreateConstDnMat(&descr, 2, 2, 2, p.mat_x.get(), c.type, HIPSPARSE_ORDER_COL),
            c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroyDnMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstCoo)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstSpMatDescr_t descr = nullptr;
        EXPECT_EQ(
            hipsparseCreateConstCoo(
                &descr, 2, 2, 2, p.idx2.get(), p.idx2.get(), p.val2.get(), idx32, base0, c.type),
            c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstCsc)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateConstCsc(&descr,
                                          2,
                                          2,
                                          2,
                                          p.ptr3.get(),
                                          p.idx2.get(),
                                          p.val2.get(),
                                          idx32,
                                          idx32,
                                          base0,
                                          c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstBlockedEll)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateConstBlockedEll(
                      &descr, 2, 2, 1, 2, p.idx4.get(), p.val4.get(), idx32, base0, c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstCsr)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateConstCsr(&descr,
                                          2,
                                          2,
                                          2,
                                          p.ptr3.get(),
                                          p.idx2.get(),
                                          p.val2.get(),
                                          idx32,
                                          idx32,
                                          base0,
                                          c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateDnMat)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseDnMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateDnMat(&descr, 2, 2, 2, p.mat_x.get(), c.type, HIPSPARSE_ORDER_COL),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroyDnMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateCoo)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpMatDescr_t descr = nullptr;
        EXPECT_EQ(
            hipsparseCreateCoo(
                &descr, 2, 2, 2, p.idx2.get(), p.idx2.get(), p.val2.get(), idx32, base0, c.type),
            c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateCsr)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateCsr(&descr,
                                     2,
                                     2,
                                     2,
                                     p.ptr3.get(),
                                     p.idx2.get(),
                                     p.val2.get(),
                                     idx32,
                                     idx32,
                                     base0,
                                     c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateCooAoS)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateCooAoS(
                      &descr, 2, 2, 2, p.idx4.get(), p.val2.get(), idx32, base0, c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateCsc)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateCsc(&descr,
                                     2,
                                     2,
                                     2,
                                     p.ptr3.get(),
                                     p.idx2.get(),
                                     p.val2.get(),
                                     idx32,
                                     idx32,
                                     base0,
                                     c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateBlockedEll)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateBlockedEll(
                      &descr, 2, 2, 1, 2, p.idx4.get(), p.val4.get(), idx32, base0, c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateSlicedEll)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateSlicedEll(&descr,
                                           2,
                                           2,
                                           2,
                                           2,
                                           2,
                                           p.slice_offsets.get(),
                                           p.idx2.get(),
                                           p.val2.get(),
                                           idx32,
                                           idx32,
                                           base0,
                                           c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstSlicedEll)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateConstSlicedEll(&descr,
                                                2,
                                                2,
                                                2,
                                                2,
                                                2,
                                                p.slice_offsets.get(),
                                                p.idx2.get(),
                                                p.val2.get(),
                                                idx32,
                                                idx32,
                                                base0,
                                                c.type),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateBsr)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateBsr(&descr,
                                     1,
                                     1,
                                     1,
                                     2,
                                     2,
                                     p.ptr3.get(),
                                     p.idx2.get(),
                                     p.val4.get(),
                                     idx32,
                                     idx32,
                                     base0,
                                     c.type,
                                     HIPSPARSE_ORDER_ROW),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

TEST_P(datatype_validation, hipsparseCreateConstBsr)
{
    problem p;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        hipsparseConstSpMatDescr_t descr = nullptr;
        EXPECT_EQ(hipsparseCreateConstBsr(&descr,
                                          1,
                                          1,
                                          1,
                                          2,
                                          2,
                                          p.ptr3.get(),
                                          p.idx2.get(),
                                          p.val4.get(),
                                          idx32,
                                          idx32,
                                          base0,
                                          c.type,
                                          HIPSPARSE_ORDER_ROW),
                  c.status);
        expect_created(c, descr);
        if(descr != nullptr)
        {
            EXPECT_EQ(hipsparseDestroySpMat(descr), HIPSPARSE_STATUS_SUCCESS);
        }
    }
}

//
// Conversion
//

TEST_P(datatype_validation, hipsparseCsr2cscEx2_bufferSize)
{
    problem p;
    auto    csc_val = make_device(std::vector<float>{0, 0});
    auto    csc_ptr = make_device(std::vector<int>{0, 0, 0});
    auto    csc_ind = make_device(std::vector<int>{0, 0});
    size_t  size    = 0;

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(p.handle,
                                                 2,
                                                 2,
                                                 2,
                                                 p.val2.get(),
                                                 static_cast<const int*>(p.ptr3.get()),
                                                 static_cast<const int*>(p.idx2.get()),
                                                 csc_val.get(),
                                                 static_cast<int*>(csc_ptr.get()),
                                                 static_cast<int*>(csc_ind.get()),
                                                 c.type,
                                                 HIPSPARSE_ACTION_NUMERIC,
                                                 base0,
                                                 HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                                 &size),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseCsr2cscEx2)
{
    problem p;
    auto    csc_val = make_device(std::vector<float>{0, 0});
    auto    csc_ptr = make_device(std::vector<int>{0, 0, 0});
    auto    csc_ind = make_device(std::vector<int>{0, 0});
    size_t  size    = 0;

    ASSERT_EQ(hipsparseCsr2cscEx2_bufferSize(p.handle,
                                             2,
                                             2,
                                             2,
                                             p.val2.get(),
                                             static_cast<const int*>(p.ptr3.get()),
                                             static_cast<const int*>(p.idx2.get()),
                                             csc_val.get(),
                                             static_cast<int*>(csc_ptr.get()),
                                             static_cast<int*>(csc_ind.get()),
                                             supported_type,
                                             HIPSPARSE_ACTION_NUMERIC,
                                             base0,
                                             HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                             &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseCsr2cscEx2(p.handle,
                                      2,
                                      2,
                                      2,
                                      p.val2.get(),
                                      static_cast<const int*>(p.ptr3.get()),
                                      static_cast<const int*>(p.idx2.get()),
                                      csc_val.get(),
                                      static_cast<int*>(csc_ptr.get()),
                                      static_cast<int*>(csc_ind.get()),
                                      c.type,
                                      HIPSPARSE_ACTION_NUMERIC,
                                      base0,
                                      HIPSPARSE_CSR2CSC_ALG_DEFAULT,
                                      buffer.get()),
                  c.status);
    }
}

//
// SpVV
//

TEST_P(datatype_validation, hipsparseSpVV_bufferSize)
{
    problem p;
    float   result = 0;
    size_t  size   = 0;

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpVV_bufferSize(p.handle, op_n, p.sx, p.x, &result, c.type, &size),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpVV)
{
    problem p;
    float   result = 0;
    size_t  size   = 0;

    ASSERT_EQ(hipsparseSpVV_bufferSize(p.handle, op_n, p.sx, p.x, &result, supported_type, &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpVV(p.handle, op_n, p.sx, p.x, &result, c.type, buffer.get()),
                  c.status);
    }
}

//
// SpMV
//

TEST_P(datatype_validation, hipsparseSpMV_bufferSize)
{
    problem p;
    size_t  size = 0;

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpMV_bufferSize(p.handle,
                                           op_n,
                                           &p.alpha,
                                           p.A,
                                           p.x,
                                           &p.beta,
                                           p.y,
                                           c.type,
                                           HIPSPARSE_SPMV_ALG_DEFAULT,
                                           &size),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpMV_preprocess)
{
    problem p;
    size_t  size = 0;

    ASSERT_EQ(hipsparseSpMV_bufferSize(p.handle,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       p.x,
                                       &p.beta,
                                       p.y,
                                       supported_type,
                                       HIPSPARSE_SPMV_ALG_DEFAULT,
                                       &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpMV_preprocess(p.handle,
                                           op_n,
                                           &p.alpha,
                                           p.A,
                                           p.x,
                                           &p.beta,
                                           p.y,
                                           c.type,
                                           HIPSPARSE_SPMV_ALG_DEFAULT,
                                           buffer.get()),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpMV)
{
    problem p;
    size_t  size = 0;

    ASSERT_EQ(hipsparseSpMV_bufferSize(p.handle,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       p.x,
                                       &p.beta,
                                       p.y,
                                       supported_type,
                                       HIPSPARSE_SPMV_ALG_DEFAULT,
                                       &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpMV(p.handle,
                                op_n,
                                &p.alpha,
                                p.A,
                                p.x,
                                &p.beta,
                                p.y,
                                c.type,
                                HIPSPARSE_SPMV_ALG_DEFAULT,
                                buffer.get()),
                  c.status);
    }
}

//
// SpMM
//

TEST_P(datatype_validation, hipsparseSpMM_bufferSize)
{
    problem p;
    size_t  size = 0;

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpMM_bufferSize(p.handle,
                                           op_n,
                                           op_n,
                                           &p.alpha,
                                           p.A,
                                           p.X,
                                           &p.beta,
                                           p.Y,
                                           c.type,
                                           HIPSPARSE_SPMM_ALG_DEFAULT,
                                           &size),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpMM_preprocess)
{
    problem p;
    size_t  size = 0;

    ASSERT_EQ(hipsparseSpMM_bufferSize(p.handle,
                                       op_n,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       p.X,
                                       &p.beta,
                                       p.Y,
                                       supported_type,
                                       HIPSPARSE_SPMM_ALG_DEFAULT,
                                       &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpMM_preprocess(p.handle,
                                           op_n,
                                           op_n,
                                           &p.alpha,
                                           p.A,
                                           p.X,
                                           &p.beta,
                                           p.Y,
                                           c.type,
                                           HIPSPARSE_SPMM_ALG_DEFAULT,
                                           buffer.get()),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpMM)
{
    problem p;
    size_t  size = 0;

    ASSERT_EQ(hipsparseSpMM_bufferSize(p.handle,
                                       op_n,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       p.X,
                                       &p.beta,
                                       p.Y,
                                       supported_type,
                                       HIPSPARSE_SPMM_ALG_DEFAULT,
                                       &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpMM(p.handle,
                                op_n,
                                op_n,
                                &p.alpha,
                                p.A,
                                p.X,
                                &p.beta,
                                p.Y,
                                c.type,
                                HIPSPARSE_SPMM_ALG_DEFAULT,
                                buffer.get()),
                  c.status);
    }
}

//
// SDDMM
//

TEST_P(datatype_validation, hipsparseSDDMM_bufferSize)
{
    problem p;
    size_t  size = 0;

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSDDMM_bufferSize(p.handle,
                                            op_n,
                                            op_n,
                                            &p.alpha,
                                            p.X,
                                            p.Y,
                                            &p.beta,
                                            p.C_pattern,
                                            c.type,
                                            HIPSPARSE_SDDMM_ALG_DEFAULT,
                                            &size),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSDDMM_preprocess)
{
    problem p;
    size_t  size = 0;

    ASSERT_EQ(hipsparseSDDMM_bufferSize(p.handle,
                                        op_n,
                                        op_n,
                                        &p.alpha,
                                        p.X,
                                        p.Y,
                                        &p.beta,
                                        p.C_pattern,
                                        supported_type,
                                        HIPSPARSE_SDDMM_ALG_DEFAULT,
                                        &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSDDMM_preprocess(p.handle,
                                            op_n,
                                            op_n,
                                            &p.alpha,
                                            p.X,
                                            p.Y,
                                            &p.beta,
                                            p.C_pattern,
                                            c.type,
                                            HIPSPARSE_SDDMM_ALG_DEFAULT,
                                            buffer.get()),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSDDMM)
{
    problem p;
    size_t  size = 0;

    ASSERT_EQ(hipsparseSDDMM_bufferSize(p.handle,
                                        op_n,
                                        op_n,
                                        &p.alpha,
                                        p.X,
                                        p.Y,
                                        &p.beta,
                                        p.C_pattern,
                                        supported_type,
                                        HIPSPARSE_SDDMM_ALG_DEFAULT,
                                        &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSDDMM(p.handle,
                                 op_n,
                                 op_n,
                                 &p.alpha,
                                 p.X,
                                 p.Y,
                                 &p.beta,
                                 p.C_pattern,
                                 c.type,
                                 HIPSPARSE_SDDMM_ALG_DEFAULT,
                                 buffer.get()),
                  c.status);
    }
}

//
// SpSV
//

TEST_P(datatype_validation, hipsparseSpSV_bufferSize)
{
    problem                 p;
    hipsparseLocalSpSVDescr descr;
    size_t                  size = 0;

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpSV_bufferSize(p.handle,
                                           op_n,
                                           &p.alpha,
                                           p.A,
                                           p.x,
                                           p.y,
                                           c.type,
                                           HIPSPARSE_SPSV_ALG_DEFAULT,
                                           descr,
                                           &size),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpSV_analysis)
{
    problem                 p;
    hipsparseLocalSpSVDescr descr;
    size_t                  size = 0;

    ASSERT_EQ(hipsparseSpSV_bufferSize(p.handle,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       p.x,
                                       p.y,
                                       supported_type,
                                       HIPSPARSE_SPSV_ALG_DEFAULT,
                                       descr,
                                       &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpSV_analysis(p.handle,
                                         op_n,
                                         &p.alpha,
                                         p.A,
                                         p.x,
                                         p.y,
                                         c.type,
                                         HIPSPARSE_SPSV_ALG_DEFAULT,
                                         descr,
                                         buffer.get()),
                  c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpSV_solve)
{
    problem                 p;
    hipsparseLocalSpSVDescr descr;
    size_t                  size = 0;

    ASSERT_EQ(hipsparseSpSV_bufferSize(p.handle,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       p.x,
                                       p.y,
                                       supported_type,
                                       HIPSPARSE_SPSV_ALG_DEFAULT,
                                       descr,
                                       &size),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer = make_buffer(size);
    ASSERT_EQ(hipsparseSpSV_analysis(p.handle,
                                     op_n,
                                     &p.alpha,
                                     p.A,
                                     p.x,
                                     p.y,
                                     supported_type,
                                     HIPSPARSE_SPSV_ALG_DEFAULT,
                                     descr,
                                     buffer.get()),
              HIPSPARSE_STATUS_SUCCESS);

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(
            hipsparseSpSV_solve(
                p.handle, op_n, &p.alpha, p.A, p.x, p.y, c.type, HIPSPARSE_SPSV_ALG_DEFAULT, descr),
            c.status);
    }
}

//
// SpSM
//

namespace
{
    // Runs the stages of SpSM in order. Every member that takes a type returns
    // the status of that stage.
    struct spsm_problem
    {
        problem                 p;
        hipsparseLocalSpSMDescr descr;
        size_t                  size = 0;
        hipsparse_unique_ptr    buffer{nullptr, device_free};

        hipsparseStatus_t buffer_size(hipDataType t)
        {
            return hipsparseSpSM_bufferSize(p.handle,
                                            op_n,
                                            op_n,
                                            &p.alpha,
                                            p.A,
                                            p.X,
                                            p.Y,
                                            t,
                                            HIPSPARSE_SPSM_ALG_DEFAULT,
                                            descr,
                                            &size);
        }

        hipsparseStatus_t analysis(hipDataType t)
        {
            return hipsparseSpSM_analysis(p.handle,
                                          op_n,
                                          op_n,
                                          &p.alpha,
                                          p.A,
                                          p.X,
                                          p.Y,
                                          t,
                                          HIPSPARSE_SPSM_ALG_DEFAULT,
                                          descr,
                                          buffer.get());
        }

        hipsparseStatus_t solve(hipDataType t)
        {
            return hipsparseSpSM_solve(p.handle,
                                       op_n,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       p.X,
                                       p.Y,
                                       t,
                                       HIPSPARSE_SPSM_ALG_DEFAULT,
                                       descr,
                                       buffer.get());
        }

        hipsparseStatus_t solve_ex(hipDataType t)
        {
            return hipsparseSpSM_solve_ex(p.handle,
                                          op_n,
                                          op_n,
                                          &p.alpha,
                                          p.A,
                                          p.X,
                                          p.Y,
                                          t,
                                          HIPSPARSE_SPSM_ALG_DEFAULT,
                                          descr);
        }

        void prepare_buffer()
        {
            ASSERT_EQ(buffer_size(supported_type), HIPSPARSE_STATUS_SUCCESS);
            buffer = make_buffer(size);
        }

        void prepare_analysis()
        {
            ASSERT_NO_FATAL_FAILURE(prepare_buffer());
            ASSERT_EQ(analysis(supported_type), HIPSPARSE_STATUS_SUCCESS);
        }
    };
}

TEST_P(datatype_validation, hipsparseSpSM_bufferSize)
{
    spsm_problem s;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.buffer_size(c.type), c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpSM_analysis)
{
    spsm_problem s;
    ASSERT_NO_FATAL_FAILURE(s.prepare_buffer());
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.analysis(c.type), c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpSM_solve)
{
    spsm_problem s;
    ASSERT_NO_FATAL_FAILURE(s.prepare_analysis());
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.solve(c.type), c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpSM_solve_ex)
{
    spsm_problem s;
    ASSERT_NO_FATAL_FAILURE(s.prepare_analysis());
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.solve_ex(c.type), c.status);
    }
}

//
// SpGEMM
//

namespace
{
    // Runs the stages of SpGEMM in order. Every member that takes a type returns
    // the status of that stage.
    struct spgemm_problem
    {
        problem                   p;
        hipsparseLocalCsr         B;
        hipsparse_unique_ptr      c_ptr = make_device(std::vector<int>{0, 0, 0});
        hipsparseLocalCsr         C;
        hipsparseLocalSpGEMMDescr descr;

        size_t               size1 = 0;
        size_t               size2 = 0;
        hipsparse_unique_ptr buffer1{nullptr, device_free};
        hipsparse_unique_ptr buffer2{nullptr, device_free};
        hipsparse_unique_ptr c_col{nullptr, device_free};
        hipsparse_unique_ptr c_val{nullptr, device_free};

        spgemm_problem()
            : B(2,
                2,
                2,
                p.ptr3.get(),
                p.idx2.get(),
                p.val2.get(),
                idx32,
                idx32,
                base0,
                supported_type)
            , C(2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, supported_type)
        {
        }

        hipsparseStatus_t work_estimation(hipDataType t, void* buffer)
        {
            return hipsparseSpGEMM_workEstimation(p.handle,
                                                  op_n,
                                                  op_n,
                                                  &p.alpha,
                                                  p.A,
                                                  B,
                                                  &p.beta,
                                                  C,
                                                  t,
                                                  HIPSPARSE_SPGEMM_DEFAULT,
                                                  descr,
                                                  &size1,
                                                  buffer);
        }

        hipsparseStatus_t compute(hipDataType t, void* buffer)
        {
            return hipsparseSpGEMM_compute(p.handle,
                                           op_n,
                                           op_n,
                                           &p.alpha,
                                           p.A,
                                           B,
                                           &p.beta,
                                           C,
                                           t,
                                           HIPSPARSE_SPGEMM_DEFAULT,
                                           descr,
                                           &size2,
                                           buffer);
        }

        hipsparseStatus_t copy(hipDataType t, const void* alpha, const void* beta)
        {
            return hipsparseSpGEMM_copy(
                p.handle, op_n, op_n, alpha, p.A, B, beta, C, t, HIPSPARSE_SPGEMM_DEFAULT, descr);
        }

        hipsparseStatus_t copy(hipDataType t)
        {
            return copy(t, &p.alpha, &p.beta);
        }

        void run_work_estimation()
        {
            ASSERT_EQ(work_estimation(supported_type, nullptr), HIPSPARSE_STATUS_SUCCESS);
            buffer1 = make_buffer(size1);
            ASSERT_EQ(work_estimation(supported_type, buffer1.get()), HIPSPARSE_STATUS_SUCCESS);
        }

        void run_compute()
        {
            ASSERT_NO_FATAL_FAILURE(run_work_estimation());
            ASSERT_EQ(compute(supported_type, nullptr), HIPSPARSE_STATUS_SUCCESS);
            buffer2 = make_buffer(size2);
            ASSERT_EQ(compute(supported_type, buffer2.get()), HIPSPARSE_STATUS_SUCCESS);
        }

        void prepare_copy()
        {
            ASSERT_NO_FATAL_FAILURE(run_compute());

            int64_t rows = 0, cols = 0, nnz = 0;
            ASSERT_EQ(hipsparseSpMatGetSize(C, &rows, &cols, &nnz), HIPSPARSE_STATUS_SUCCESS);
            c_col = make_buffer(sizeof(int) * nnz);
            c_val = make_buffer(sizeof(float) * nnz);
            ASSERT_EQ(hipsparseCsrSetPointers(C, c_ptr.get(), c_col.get(), c_val.get()),
                      HIPSPARSE_STATUS_SUCCESS);
        }
    };
}

TEST_P(datatype_validation, hipsparseSpGEMM_workEstimation)
{
    spgemm_problem s;

    // The size query. Its supported call sets size1.
    for(const type_case& c : spgemm_type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.work_estimation(c.type, nullptr), c.status);
    }
    s.buffer1 = make_buffer(s.size1);

    // The call that runs with the buffer.
    for(const type_case& c : spgemm_type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.work_estimation(c.type, s.buffer1.get()), c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpGEMM_compute)
{
    spgemm_problem s;
    ASSERT_NO_FATAL_FAILURE(s.run_work_estimation());

    // The size query. Its supported call sets size2.
    for(const type_case& c : spgemm_type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.compute(c.type, nullptr), c.status);
    }
    s.buffer2 = make_buffer(s.size2);

    // The call that runs with the buffer.
    for(const type_case& c : spgemm_type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.compute(c.type, s.buffer2.get()), c.status);
    }
}

namespace
{
    std::vector<int> read_ints(const void* device, size_t count)
    {
        std::vector<int> host(count);
        CHECK_HIP_ERROR(hipMemcpy(host.data(), device, sizeof(int) * count, hipMemcpyDeviceToHost));
        return host;
    }

    std::vector<float> read_floats(const void* device, size_t count)
    {
        std::vector<float> host(count);
        CHECK_HIP_ERROR(
            hipMemcpy(host.data(), device, sizeof(float) * count, hipMemcpyDeviceToHost));
        return host;
    }

    // Scalars for a compute type that differs from the float value type of the matrices. The
    // calls that use them are rejected, so only their type matters. Each holds a scalar of the
    // largest type, a double complex.
    const double mismatched_scalar_one[2]  = {1.0, 0.0};
    const double mismatched_scalar_zero[2] = {0.0, 0.0};

    // Compute types that differ from the float value type of the matrices. SpGEMM supports only
    // matrices and a compute type of the same type, and the compute type selects the scalar
    // that is combined with the values of C, which are read with the value type of C.
    const hipDataType mismatched_compute_types[] = {HIP_R_64F, HIP_C_32F, HIP_C_64F, HIP_R_16F};
}

TEST_P(datatype_validation, hipsparseSpGEMM_copy)
{
    spgemm_problem s;
    ASSERT_NO_FATAL_FAILURE(s.prepare_copy());

    for(const type_case& c : spgemm_type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.copy(c.type), c.status);

        // A rejected copy leaves C untouched. C starts as all zeros, and a copy that ran would
        // write the row pointer array.
        if(c.status != HIPSPARSE_STATUS_SUCCESS)
        {
            EXPECT_EQ(read_ints(s.c_ptr.get(), 3), (std::vector<int>{0, 0, 0}));
            EXPECT_EQ(read_ints(s.c_col.get(), 2), (std::vector<int>{0, 0}));
        }
    }

    EXPECT_EQ(read_ints(s.c_ptr.get(), 3), (std::vector<int>{0, 1, 2}));
}

// The first two stages run with float, as does C. A copy with another compute type used to
// succeed and write zeros into C, because the scalar it combines with C was read as the wrong
// type. The copy is rejected before it touches C, and a copy with the matching type then gives
// A * B = diag(4, 9).
TEST_P(datatype_validation, hipsparseSpGEMM_copy_compute_type_differs_from_C)
{
    spgemm_problem s;
    ASSERT_NO_FATAL_FAILURE(s.prepare_copy());

    for(hipDataType type : mismatched_compute_types)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(type));
        EXPECT_EQ(s.copy(type, mismatched_scalar_one, mismatched_scalar_zero),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);

        EXPECT_EQ(read_ints(s.c_ptr.get(), 3), (std::vector<int>{0, 0, 0}));
        EXPECT_EQ(read_ints(s.c_col.get(), 2), (std::vector<int>{0, 0}));
        EXPECT_EQ(read_floats(s.c_val.get(), 2), (std::vector<float>{0, 0}));
    }

    EXPECT_EQ(s.copy(supported_type), HIPSPARSE_STATUS_SUCCESS);
    EXPECT_EQ(read_ints(s.c_ptr.get(), 3), (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(read_ints(s.c_col.get(), 2), (std::vector<int>{0, 1}));
    EXPECT_EQ(read_floats(s.c_val.get(), 2), (std::vector<float>{4, 9}));
}

// SpGEMM does not execute a C with integer values. Each stage checks the value type of C with a
// compute type that is supported.
TEST_P(datatype_validation, hipsparseSpGEMM_integer_value_type_of_C)
{
    const hipDataType integer_types[] = {HIP_R_8I, HIP_R_32I};

    problem           p;
    hipsparseLocalCsr B(
        2, 2, 2, p.ptr3.get(), p.idx2.get(), p.val2.get(), idx32, idx32, base0, supported_type);
    hipsparse_unique_ptr      c_ptr = make_device(std::vector<int>{0, 0, 0});
    hipsparseLocalSpGEMMDescr descr;
    size_t                    size = 0;

    for(hipDataType type : integer_types)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(type));
        hipsparseLocalCsr C(2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, type);

        EXPECT_EQ(hipsparseSpGEMM_workEstimation(p.handle,
                                                 op_n,
                                                 op_n,
                                                 &p.alpha,
                                                 p.A,
                                                 B,
                                                 &p.beta,
                                                 C,
                                                 supported_type,
                                                 HIPSPARSE_SPGEMM_DEFAULT,
                                                 descr,
                                                 &size,
                                                 nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMM_compute(p.handle,
                                          op_n,
                                          op_n,
                                          &p.alpha,
                                          p.A,
                                          B,
                                          &p.beta,
                                          C,
                                          supported_type,
                                          HIPSPARSE_SPGEMM_DEFAULT,
                                          descr,
                                          &size,
                                          nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMM_copy(p.handle,
                                       op_n,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       B,
                                       &p.beta,
                                       C,
                                       supported_type,
                                       HIPSPARSE_SPGEMM_DEFAULT,
                                       descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }
}

// The compute type comes before the algorithm in the parameter list, so an unsupported
// compute type is reported even when the algorithm is invalid. HIP_R_8I is valid for other
// routines but SpGEMM does not execute it, so it must match HIP_R_8U.
TEST_P(datatype_validation, hipsparseSpGEMM_unsupported_type_before_invalid_alg)
{
    const hipDataType types[]     = {HIP_R_8U, HIP_R_8I};
    const auto        invalid_alg = static_cast<hipsparseSpGEMMAlg_t>(-1);

    problem           p;
    hipsparseLocalCsr B(
        2, 2, 2, p.ptr3.get(), p.idx2.get(), p.val2.get(), idx32, idx32, base0, supported_type);
    auto              c_ptr = make_device(std::vector<int>{0, 0, 0});
    hipsparseLocalCsr C(
        2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, supported_type);
    hipsparseLocalSpGEMMDescr descr;
    size_t                    size1 = 0, size2 = 0;

    for(hipDataType type : types)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(type));
        EXPECT_EQ(hipsparseSpGEMM_workEstimation(p.handle,
                                                 op_n,
                                                 op_n,
                                                 &p.alpha,
                                                 p.A,
                                                 B,
                                                 &p.beta,
                                                 C,
                                                 type,
                                                 invalid_alg,
                                                 descr,
                                                 &size1,
                                                 nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMM_compute(p.handle,
                                          op_n,
                                          op_n,
                                          &p.alpha,
                                          p.A,
                                          B,
                                          &p.beta,
                                          C,
                                          type,
                                          invalid_alg,
                                          descr,
                                          &size2,
                                          nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMM_copy(
                      p.handle, op_n, op_n, &p.alpha, p.A, B, &p.beta, C, type, invalid_alg, descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                      p.handle, op_n, op_n, &p.alpha, p.A, B, &p.beta, C, type, invalid_alg, descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }
}

// C comes before the compute type and the algorithm in the parameter list, so an unsupported
// value type of C is reported even when the algorithm is invalid. SpGEMM does not execute the
// integer types. SpGEMMreuse also does not execute the 16 bit types.
TEST_P(datatype_validation, hipsparseSpGEMM_unsupported_C_type_before_invalid_alg)
{
    const auto invalid_alg = static_cast<hipsparseSpGEMMAlg_t>(-1);

    problem           p;
    hipsparseLocalCsr B(
        2, 2, 2, p.ptr3.get(), p.idx2.get(), p.val2.get(), idx32, idx32, base0, supported_type);
    auto                      c_ptr = make_device(std::vector<int>{0, 0, 0});
    hipsparseLocalSpGEMMDescr descr;
    size_t                    size1 = 0, size2 = 0, size3 = 0, size4 = 0;

    const hipDataType spgemm_c_types[] = {HIP_R_8I, HIP_R_32I};
    for(hipDataType c_type : spgemm_c_types)
    {
        SCOPED_TRACE(testing::Message() << "C hipDataType " << static_cast<int>(c_type));
        hipsparseLocalCsr C(2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, c_type);

        EXPECT_EQ(hipsparseSpGEMM_workEstimation(p.handle,
                                                 op_n,
                                                 op_n,
                                                 &p.alpha,
                                                 p.A,
                                                 B,
                                                 &p.beta,
                                                 C,
                                                 supported_type,
                                                 invalid_alg,
                                                 descr,
                                                 &size1,
                                                 nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMM_compute(p.handle,
                                          op_n,
                                          op_n,
                                          &p.alpha,
                                          p.A,
                                          B,
                                          &p.beta,
                                          C,
                                          supported_type,
                                          invalid_alg,
                                          descr,
                                          &size2,
                                          nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMM_copy(p.handle,
                                       op_n,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       B,
                                       &p.beta,
                                       C,
                                       supported_type,
                                       invalid_alg,
                                       descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    const hipDataType reuse_c_types[] = {HIP_R_8I, HIP_R_32I, HIP_R_16F, HIP_R_16BF};
    for(hipDataType c_type : reuse_c_types)
    {
        SCOPED_TRACE(testing::Message() << "C hipDataType " << static_cast<int>(c_type));
        hipsparseLocalCsr C(2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, c_type);

        EXPECT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      p.handle, op_n, op_n, p.A, B, C, invalid_alg, descr, &size1, nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMMreuse_nnz(p.handle,
                                           op_n,
                                           op_n,
                                           p.A,
                                           B,
                                           C,
                                           invalid_alg,
                                           descr,
                                           &size1,
                                           nullptr,
                                           &size2,
                                           nullptr,
                                           &size3,
                                           nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMMreuse_copy(
                      p.handle, op_n, op_n, p.A, B, C, invalid_alg, descr, &size4, nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMMreuse_compute(p.handle,
                                               op_n,
                                               op_n,
                                               &p.alpha,
                                               p.A,
                                               B,
                                               &p.beta,
                                               C,
                                               supported_type,
                                               invalid_alg,
                                               descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }
}

//
// SpGEMM with reuse
//

TEST_P(datatype_validation, hipsparseSpGEMMreuse_compute)
{
    problem           p;
    hipsparseLocalCsr B(
        2, 2, 2, p.ptr3.get(), p.idx2.get(), p.val2.get(), idx32, idx32, base0, supported_type);
    auto              c_ptr = make_device(std::vector<int>{0, 0, 0});
    hipsparseLocalCsr C(
        2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, supported_type);
    hipsparseLocalSpGEMMDescr descr;
    const auto                alg = HIPSPARSE_SPGEMM_DEFAULT;

    // Work estimation
    size_t size1 = 0;
    ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                  p.handle, op_n, op_n, p.A, B, C, alg, descr, &size1, nullptr),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer1 = make_buffer(size1);
    ASSERT_EQ(hipsparseSpGEMMreuse_workEstimation(
                  p.handle, op_n, op_n, p.A, B, C, alg, descr, &size1, buffer1.get()),
              HIPSPARSE_STATUS_SUCCESS);

    // Number of non-zeros
    size_t size2 = 0, size3 = 0, size4 = 0;
    ASSERT_EQ(hipsparseSpGEMMreuse_nnz(p.handle,
                                       op_n,
                                       op_n,
                                       p.A,
                                       B,
                                       C,
                                       alg,
                                       descr,
                                       &size2,
                                       nullptr,
                                       &size3,
                                       nullptr,
                                       &size4,
                                       nullptr),
              HIPSPARSE_STATUS_SUCCESS);
    auto buffer2 = make_buffer(size2);
    auto buffer3 = make_buffer(size3);
    auto buffer4 = make_buffer(size4);
    ASSERT_EQ(hipsparseSpGEMMreuse_nnz(p.handle,
                                       op_n,
                                       op_n,
                                       p.A,
                                       B,
                                       C,
                                       alg,
                                       descr,
                                       &size2,
                                       buffer2.get(),
                                       &size3,
                                       buffer3.get(),
                                       &size4,
                                       buffer4.get()),
              HIPSPARSE_STATUS_SUCCESS);

    // C pointers
    int64_t rows = 0, cols = 0, nnz = 0;
    ASSERT_EQ(hipsparseSpMatGetSize(C, &rows, &cols, &nnz), HIPSPARSE_STATUS_SUCCESS);
    auto c_col = make_buffer(sizeof(int) * nnz);
    auto c_val = make_buffer(sizeof(float) * nnz);
    ASSERT_EQ(hipsparseCsrSetPointers(C, c_ptr.get(), c_col.get(), c_val.get()),
              HIPSPARSE_STATUS_SUCCESS);

    // Copy
    size_t size5 = 0;
    ASSERT_EQ(
        hipsparseSpGEMMreuse_copy(p.handle, op_n, op_n, p.A, B, C, alg, descr, &size5, nullptr),
        HIPSPARSE_STATUS_SUCCESS);
    auto buffer5 = make_buffer(size5);
    ASSERT_EQ(hipsparseSpGEMMreuse_copy(
                  p.handle, op_n, op_n, p.A, B, C, alg, descr, &size5, buffer5.get()),
              HIPSPARSE_STATUS_SUCCESS);

    // A compute type that differs from the float value type of C is rejected before it writes
    // into C. It used to succeed and write zeros, because the scalar it combines with C was
    // read as the wrong type.
    for(hipDataType type : mismatched_compute_types)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(type));
        EXPECT_EQ(hipsparseSpGEMMreuse_compute(p.handle,
                                               op_n,
                                               op_n,
                                               mismatched_scalar_one,
                                               p.A,
                                               B,
                                               mismatched_scalar_zero,
                                               C,
                                               type,
                                               alg,
                                               descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(read_floats(c_val.get(), nnz), (std::vector<float>(nnz, 0.0f)));
    }

    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                      p.handle, op_n, op_n, &p.alpha, p.A, B, &p.beta, C, c.type, alg, descr),
                  c.status);
    }

    // A * B = diag(4, 9)
    EXPECT_EQ(read_floats(c_val.get(), nnz), (std::vector<float>{4, 9}));
}

// SpGEMMreuse does not execute the 16 bit floating point types or the integer types.
TEST_P(datatype_validation, hipsparseSpGEMMreuse_unsupported_valid_types)
{
    const hipDataType types[] = {HIP_R_16F, HIP_R_16BF, HIP_R_8I, HIP_R_32I};

    problem           p;
    hipsparseLocalCsr B(
        2, 2, 2, p.ptr3.get(), p.idx2.get(), p.val2.get(), idx32, idx32, base0, supported_type);
    auto                      c_ptr = make_device(std::vector<int>{0, 0, 0});
    hipsparseLocalSpGEMMDescr descr;
    const auto                alg   = HIPSPARSE_SPGEMM_DEFAULT;
    size_t                    size1 = 0, size2 = 0, size3 = 0, size4 = 0, size5 = 0;

    // The value type of C is checked at every stage.
    for(hipDataType type : types)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(type));
        hipsparseLocalCsr C(2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, type);

        EXPECT_EQ(hipsparseSpGEMMreuse_workEstimation(
                      p.handle, op_n, op_n, p.A, B, C, alg, descr, &size1, nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(hipsparseSpGEMMreuse_nnz(p.handle,
                                           op_n,
                                           op_n,
                                           p.A,
                                           B,
                                           C,
                                           alg,
                                           descr,
                                           &size2,
                                           nullptr,
                                           &size3,
                                           nullptr,
                                           &size4,
                                           nullptr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(
            hipsparseSpGEMMreuse_copy(p.handle, op_n, op_n, p.A, B, C, alg, descr, &size5, nullptr),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(
            hipsparseSpGEMMreuse_compute(
                p.handle, op_n, op_n, &p.alpha, p.A, B, &p.beta, C, supported_type, alg, descr),
            HIPSPARSE_STATUS_NOT_SUPPORTED);
    }

    // The compute type is checked with a C that has a supported value type.
    hipsparseLocalCsr C(
        2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, supported_type);
    for(hipDataType type : types)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(type));
        EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                      p.handle, op_n, op_n, &p.alpha, p.A, B, &p.beta, C, type, alg, descr),
                  HIPSPARSE_STATUS_NOT_SUPPORTED);
    }
}

//
// SpGEAM
//

namespace
{
    // Runs the stages of SpGEAM in order. Every member that takes a type returns
    // the status of that stage.
    struct spgeam_problem
    {
        problem                   p;
        hipsparseLocalCsr         B;
        hipsparse_unique_ptr      c_ptr = make_device(std::vector<int>{0, 0, 0});
        hipsparseLocalCsr         C;
        hipsparseLocalSpGEAMDescr descr;

        float                beta_geam = 1.0f;
        size_t               size      = 0;
        hipsparse_unique_ptr buffer{nullptr, device_free};
        hipsparse_unique_ptr c_col{nullptr, device_free};
        hipsparse_unique_ptr c_val{nullptr, device_free};

        spgeam_problem()
            : B(2,
                2,
                2,
                p.ptr3.get(),
                p.idx2.get(),
                p.val2.get(),
                idx32,
                idx32,
                base0,
                supported_type)
            , C(2, 2, 0, c_ptr.get(), nullptr, nullptr, idx32, idx32, base0, supported_type)
        {
        }

        hipsparseStatus_t buffer_size(hipDataType t)
        {
            return hipsparseSpGEAM_bufferSize(p.handle,
                                              op_n,
                                              op_n,
                                              &p.alpha,
                                              p.A,
                                              &beta_geam,
                                              B,
                                              C,
                                              t,
                                              HIPSPARSE_SPGEAM_ALG1,
                                              descr,
                                              &size);
        }

        hipsparseStatus_t nnz(hipDataType t)
        {
            return hipsparseSpGEAM_nnz(p.handle,
                                       op_n,
                                       op_n,
                                       &p.alpha,
                                       p.A,
                                       &beta_geam,
                                       B,
                                       C,
                                       t,
                                       HIPSPARSE_SPGEAM_ALG1,
                                       descr,
                                       buffer.get());
        }

        hipsparseStatus_t compute(hipDataType t)
        {
            return hipsparseSpGEAM(p.handle,
                                   op_n,
                                   op_n,
                                   &p.alpha,
                                   p.A,
                                   &beta_geam,
                                   B,
                                   C,
                                   t,
                                   HIPSPARSE_SPGEAM_ALG1,
                                   descr,
                                   buffer.get());
        }

        void prepare_buffer()
        {
            ASSERT_EQ(buffer_size(supported_type), HIPSPARSE_STATUS_SUCCESS);
            buffer = make_buffer(size);
        }

        void prepare_compute()
        {
            ASSERT_NO_FATAL_FAILURE(prepare_buffer());
            ASSERT_EQ(nnz(supported_type), HIPSPARSE_STATUS_SUCCESS);

            int64_t rows = 0, cols = 0, nnz_c = 0;
            ASSERT_EQ(hipsparseSpMatGetSize(C, &rows, &cols, &nnz_c), HIPSPARSE_STATUS_SUCCESS);
            c_col = make_buffer(sizeof(int) * nnz_c);
            c_val = make_buffer(sizeof(float) * nnz_c);
            ASSERT_EQ(hipsparseCsrSetPointers(C, c_ptr.get(), c_col.get(), c_val.get()),
                      HIPSPARSE_STATUS_SUCCESS);
        }
    };
}

TEST_P(datatype_validation, hipsparseSpGEAM_bufferSize)
{
    spgeam_problem s;
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.buffer_size(c.type), c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpGEAM_nnz)
{
    spgeam_problem s;
    ASSERT_NO_FATAL_FAILURE(s.prepare_buffer());
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.nnz(c.type), c.status);
    }
}

TEST_P(datatype_validation, hipsparseSpGEAM)
{
    spgeam_problem s;
    ASSERT_NO_FATAL_FAILURE(s.prepare_compute());
    for(const type_case& c : type_cases)
    {
        SCOPED_TRACE(testing::Message() << "hipDataType " << static_cast<int>(c.type));
        EXPECT_EQ(s.compute(c.type), c.status);
    }
}

INSTANTIATE_TEST_SUITE_P(pre_checkin, datatype_validation, testing::Values(0));
