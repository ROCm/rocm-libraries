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

#include "hipsparse_local_handle.hpp"
#include "hipsparse_local_spmat.hpp"

#include <gtest/gtest.h>
#include <type_traits>

// Every public hipSPARSE routine that takes an enumeration by value (hipDataType,
// hipsparseOperation_t, hipsparseFillMode_t, hipsparseOrder_t, the algorithm
// enumerations, and so on) has one test here. Each test calls the routine directly
// and passes
//
//   - a value outside the enumeration (-1), one parameter at a time: the call
//     returns HIPSPARSE_STATUS_INVALID_VALUE,
//   - a valid enumerator that the backend does not support (HIP_R_8U and HIP_C_16F
//     for hipDataType, HIPSPARSE_INDEX_16U for hipsparseIndexType_t), one
//     parameter at a time: the call returns HIPSPARSE_STATUS_NOT_SUPPORTED,
//   - an unsupported value in one parameter and an invalid value in another: the
//     enumerations are validated in parameter order, so the status belongs to the
//     first one in the parameter list.
//
// Every other argument is `any`. It is the handle of the fixture for a handle
// parameter, a non-null placeholder for a pointer, and zero for anything else. A
// routine validates its enumerations before it reads any other argument, so the
// placeholders are never dereferenced. The SpGEMM routines are the exception: they read
// the output matrix C before they check the compute type and the algorithm, so their tests
// pass a real descriptor for C.
//
// Supported enumerators run through real arguments elsewhere. The functional tests
// call the routines with real data, test_datatype_validation.cpp runs the
// hipDataType routines with real descriptors, and the round trip tests at the end
// of this file set and read back every supported value of the setters.
//
// The pre_checkin prefix is the name CI selects. TheRock matches pre_checkin/*
// and Jenkins matches *checkin*. A plain TEST() has no such prefix, so it never
// runs in either lane.

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace
{
    // Placeholder for every pointer argument. The routines under test return
    // before they read through it.
    alignas(64) unsigned char placeholder[4096];

    hipsparseHandle_t current_handle = nullptr;

    // Converts to whatever type a parameter has: the current handle for a handle,
    // the placeholder for any other pointer, and zero for the rest.
    struct any_argument
    {
        template <typename T>
        operator T() const
        {
            if constexpr(std::is_same_v<T, hipsparseHandle_t>)
            {
                return current_handle;
            }
            else if constexpr(std::is_pointer_v<T>)
            {
                return reinterpret_cast<T>(placeholder);
            }
            else
            {
                return T{};
            }
        }
    };

    // Converts to a value that no enumerator has.
    struct invalid_enumerator
    {
        template <typename T>
        operator T() const
        {
            return static_cast<T>(-1);
        }
    };

    // Converts to the enumerator with value zero, which is the default algorithm.
    struct default_algorithm
    {
        template <typename T>
        operator T() const
        {
            return static_cast<T>(0);
        }
    };

    constexpr any_argument       any{};
    constexpr invalid_enumerator invalid{};
    constexpr default_algorithm  default_alg{};

    constexpr hipsparseStatus_t invalid_value = HIPSPARSE_STATUS_INVALID_VALUE;
    constexpr hipsparseStatus_t not_supported = HIPSPARSE_STATUS_NOT_SUPPORTED;

    // Valid values for the parameters that a call does not make bad.
    constexpr hipsparseOperation_t      op_n            = HIPSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr hipsparseDirection_t      dir_row         = HIPSPARSE_DIRECTION_ROW;
    constexpr hipsparseSolvePolicy_t    policy_no_level = HIPSPARSE_SOLVE_POLICY_NO_LEVEL;
    constexpr hipsparseIndexBase_t      base_zero       = HIPSPARSE_INDEX_BASE_ZERO;
    constexpr hipDataType               type_f32        = HIP_R_32F;
    constexpr hipsparseIndexType_t      index_32i       = HIPSPARSE_INDEX_32I;
    constexpr hipsparseAction_t         action_numeric  = HIPSPARSE_ACTION_NUMERIC;
    constexpr hipsparseOrder_t          order_col       = HIPSPARSE_ORDER_COL;
    constexpr hipsparseHybPartition_t   hyb_auto        = HIPSPARSE_HYB_PARTITION_AUTO;
    constexpr hipsparseSpMatAttribute_t attr_fill_mode  = HIPSPARSE_SPMAT_FILL_MODE;
    constexpr hipsparseCsr2CscAlg_t     csr2csc_alg1    = HIPSPARSE_CSR2CSC_ALG1;
}

class enum_validation : public testing::TestWithParam<int>
{
protected:
    void SetUp() override
    {
        current_handle = handle;
    }

    void TearDown() override
    {
        current_handle = nullptr;
    }

    hipsparseLocalHandle_t handle;
};

TEST_P(enum_validation, hipsparseSetPointerMode)
{
    EXPECT_EQ(hipsparseSetPointerMode(any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSetMatType)
{
    EXPECT_EQ(hipsparseSetMatType(any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSetMatFillMode)
{
    EXPECT_EQ(hipsparseSetMatFillMode(any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSetMatDiagType)
{
    EXPECT_EQ(hipsparseSetMatDiagType(any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSetMatIndexBase)
{
    EXPECT_EQ(hipsparseSetMatIndexBase(any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseCreateSpVec)
{
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(
        hipsparseCreateSpVec(any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, type_f32),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateSpVec(any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, invalid),
        not_supported);
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateSpVec(any, any, any, any, any, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateConstSpVec)
{
    EXPECT_EQ(hipsparseCreateConstSpVec(any, any, any, any, any, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstSpVec(any, any, any, any, any, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstSpVec(any, any, any, any, any, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstSpVec(
                  any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstSpVec(any, any, any, any, any, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstSpVec(any, any, any, any, any, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseCreateConstSpVec(any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstSpVec(any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, invalid),
        not_supported);
    EXPECT_EQ(hipsparseCreateConstSpVec(any, any, any, any, any, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstSpVec(any, any, any, any, any, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateCoo)
{
    EXPECT_EQ(hipsparseCreateCoo(any, any, any, any, any, any, any, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCoo(any, any, any, any, any, any, any, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCoo(any, any, any, any, any, any, any, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCoo(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateCoo(any, any, any, any, any, any, any, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateCoo(any, any, any, any, any, any, any, index_32i, base_zero, HIP_C_16F),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateCoo(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateCoo(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateCoo(any, any, any, any, any, any, any, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCoo(any, any, any, any, any, any, any, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateConstCoo)
{
    EXPECT_EQ(
        hipsparseCreateConstCoo(any, any, any, any, any, any, any, invalid, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstCoo(any, any, any, any, any, any, any, index_32i, invalid, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstCoo(any, any, any, any, any, any, any, index_32i, base_zero, invalid),
        invalid_value);
    EXPECT_EQ(hipsparseCreateConstCoo(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, type_f32),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCoo(any, any, any, any, any, any, any, index_32i, base_zero, HIP_R_8U),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCoo(any, any, any, any, any, any, any, index_32i, base_zero, HIP_C_16F),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateConstCoo(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstCoo(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, invalid),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCoo(any, any, any, any, any, any, any, invalid, base_zero, HIP_R_8U),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstCoo(any, any, any, any, any, any, any, index_32i, invalid, HIP_R_8U),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCreateCooAoS)
{
    EXPECT_EQ(hipsparseCreateCooAoS(any, any, any, any, any, any, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCooAoS(any, any, any, any, any, any, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCooAoS(any, any, any, any, any, any, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCooAoS(
                  any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateCooAoS(any, any, any, any, any, any, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateCooAoS(any, any, any, any, any, any, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseCreateCooAoS(any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, type_f32),
        not_supported);
    EXPECT_EQ(hipsparseCreateCooAoS(
                  any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateCooAoS(any, any, any, any, any, any, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCooAoS(any, any, any, any, any, any, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateCsr)
{
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, invalid),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, invalid, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsr(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, invalid),
        not_supported);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateConstCsr)
{
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, invalid),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, invalid, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsr(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, invalid),
        not_supported);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsr(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateCsc)
{
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, invalid),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, invalid, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateCsc(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, invalid),
        not_supported);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateConstCsc)
{
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, base_zero, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, index_32i, base_zero, invalid),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, invalid, HIPSPARSE_INDEX_16U, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, invalid, type_f32),
        not_supported);
    EXPECT_EQ(
        hipsparseCreateConstCsc(
            any, any, any, any, any, any, any, index_32i, HIPSPARSE_INDEX_16U, base_zero, invalid),
        not_supported);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, invalid, index_32i, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, index_32i, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstCsc(
                  any, any, any, any, any, any, any, index_32i, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateBlockedEll)
{
    EXPECT_EQ(
        hipsparseCreateBlockedEll(any, any, any, any, any, any, any, invalid, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateBlockedEll(any, any, any, any, any, any, any, index_32i, invalid, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateBlockedEll(any, any, any, any, any, any, any, index_32i, base_zero, invalid),
        invalid_value);
    EXPECT_EQ(hipsparseCreateBlockedEll(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateBlockedEll(
                  any, any, any, any, any, any, any, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateBlockedEll(
                  any, any, any, any, any, any, any, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateBlockedEll(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateBlockedEll(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, invalid),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateBlockedEll(any, any, any, any, any, any, any, invalid, base_zero, HIP_R_8U),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateBlockedEll(any, any, any, any, any, any, any, index_32i, invalid, HIP_R_8U),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCreateConstBlockedEll)
{
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, invalid, base_zero, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, index_32i, invalid, type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, index_32i, base_zero, invalid),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, index_32i, base_zero, HIP_R_8U),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, index_32i, base_zero, HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, invalid, type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, HIPSPARSE_INDEX_16U, base_zero, invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, invalid, base_zero, HIP_R_8U),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBlockedEll(
                  any, any, any, any, any, any, any, index_32i, invalid, HIP_R_8U),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCreateSlicedEll)
{
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, invalid, index_32i, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, invalid, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, invalid, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, base_zero, invalid),
        invalid_value);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       HIPSPARSE_INDEX_16U,
                                       index_32i,
                                       base_zero,
                                       type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       index_32i,
                                       HIPSPARSE_INDEX_16U,
                                       base_zero,
                                       type_f32),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_R_8U),
        not_supported);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       index_32i,
                                       index_32i,
                                       base_zero,
                                       HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       HIPSPARSE_INDEX_16U,
                                       invalid,
                                       base_zero,
                                       type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       HIPSPARSE_INDEX_16U,
                                       index_32i,
                                       invalid,
                                       type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       HIPSPARSE_INDEX_16U,
                                       index_32i,
                                       base_zero,
                                       invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       invalid,
                                       HIPSPARSE_INDEX_16U,
                                       base_zero,
                                       type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       index_32i,
                                       HIPSPARSE_INDEX_16U,
                                       invalid,
                                       type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateSlicedEll(any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       any,
                                       index_32i,
                                       HIPSPARSE_INDEX_16U,
                                       base_zero,
                                       invalid),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, invalid, index_32i, base_zero, HIP_R_8U),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, invalid, base_zero, HIP_R_8U),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, invalid, HIP_R_8U),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCreateConstSlicedEll)
{
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, invalid, index_32i, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, invalid, base_zero, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, invalid, type_f32),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, base_zero, invalid),
        invalid_value);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            HIPSPARSE_INDEX_16U,
                                            index_32i,
                                            base_zero,
                                            type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            index_32i,
                                            HIPSPARSE_INDEX_16U,
                                            base_zero,
                                            type_f32),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, base_zero, HIP_R_8U),
        not_supported);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            index_32i,
                                            index_32i,
                                            base_zero,
                                            HIP_C_16F),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            HIPSPARSE_INDEX_16U,
                                            invalid,
                                            base_zero,
                                            type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            HIPSPARSE_INDEX_16U,
                                            index_32i,
                                            invalid,
                                            type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            HIPSPARSE_INDEX_16U,
                                            index_32i,
                                            base_zero,
                                            invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            invalid,
                                            HIPSPARSE_INDEX_16U,
                                            base_zero,
                                            type_f32),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            index_32i,
                                            HIPSPARSE_INDEX_16U,
                                            invalid,
                                            type_f32),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstSlicedEll(any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            any,
                                            index_32i,
                                            HIPSPARSE_INDEX_16U,
                                            base_zero,
                                            invalid),
              not_supported);
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, invalid, index_32i, base_zero, HIP_R_8U),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, invalid, base_zero, HIP_R_8U),
        invalid_value);
    EXPECT_EQ(
        hipsparseCreateConstSlicedEll(
            any, any, any, any, any, any, any, any, any, index_32i, index_32i, invalid, HIP_R_8U),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCreateBsr)
{
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 invalid,
                                 index_32i,
                                 base_zero,
                                 type_f32,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 invalid,
                                 base_zero,
                                 type_f32,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 index_32i,
                                 invalid,
                                 type_f32,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 index_32i,
                                 base_zero,
                                 invalid,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 index_32i,
                                 base_zero,
                                 type_f32,
                                 invalid),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 HIPSPARSE_INDEX_16U,
                                 index_32i,
                                 base_zero,
                                 type_f32,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 HIPSPARSE_INDEX_16U,
                                 base_zero,
                                 type_f32,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 index_32i,
                                 base_zero,
                                 HIP_R_8U,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 index_32i,
                                 base_zero,
                                 HIP_C_16F,
                                 order_col),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 HIPSPARSE_INDEX_16U,
                                 invalid,
                                 base_zero,
                                 type_f32,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 HIPSPARSE_INDEX_16U,
                                 index_32i,
                                 invalid,
                                 type_f32,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 HIPSPARSE_INDEX_16U,
                                 index_32i,
                                 base_zero,
                                 invalid,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 HIPSPARSE_INDEX_16U,
                                 index_32i,
                                 base_zero,
                                 type_f32,
                                 invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 invalid,
                                 HIPSPARSE_INDEX_16U,
                                 base_zero,
                                 type_f32,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 HIPSPARSE_INDEX_16U,
                                 invalid,
                                 type_f32,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 HIPSPARSE_INDEX_16U,
                                 base_zero,
                                 invalid,
                                 order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 HIPSPARSE_INDEX_16U,
                                 base_zero,
                                 type_f32,
                                 invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 invalid,
                                 index_32i,
                                 base_zero,
                                 HIP_R_8U,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 invalid,
                                 base_zero,
                                 HIP_R_8U,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 index_32i,
                                 invalid,
                                 HIP_R_8U,
                                 order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateBsr(any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 any,
                                 index_32i,
                                 index_32i,
                                 base_zero,
                                 HIP_R_8U,
                                 invalid),
              not_supported);
}

TEST_P(enum_validation, hipsparseCreateConstBsr)
{
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      invalid,
                                      index_32i,
                                      base_zero,
                                      type_f32,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      invalid,
                                      base_zero,
                                      type_f32,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      index_32i,
                                      invalid,
                                      type_f32,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      index_32i,
                                      base_zero,
                                      invalid,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      index_32i,
                                      base_zero,
                                      type_f32,
                                      invalid),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      HIPSPARSE_INDEX_16U,
                                      index_32i,
                                      base_zero,
                                      type_f32,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      HIPSPARSE_INDEX_16U,
                                      base_zero,
                                      type_f32,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      index_32i,
                                      base_zero,
                                      HIP_R_8U,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      index_32i,
                                      base_zero,
                                      HIP_C_16F,
                                      order_col),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      HIPSPARSE_INDEX_16U,
                                      invalid,
                                      base_zero,
                                      type_f32,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      HIPSPARSE_INDEX_16U,
                                      index_32i,
                                      invalid,
                                      type_f32,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      HIPSPARSE_INDEX_16U,
                                      index_32i,
                                      base_zero,
                                      invalid,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      HIPSPARSE_INDEX_16U,
                                      index_32i,
                                      base_zero,
                                      type_f32,
                                      invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      invalid,
                                      HIPSPARSE_INDEX_16U,
                                      base_zero,
                                      type_f32,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      HIPSPARSE_INDEX_16U,
                                      invalid,
                                      type_f32,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      HIPSPARSE_INDEX_16U,
                                      base_zero,
                                      invalid,
                                      order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      HIPSPARSE_INDEX_16U,
                                      base_zero,
                                      type_f32,
                                      invalid),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      invalid,
                                      index_32i,
                                      base_zero,
                                      HIP_R_8U,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      invalid,
                                      base_zero,
                                      HIP_R_8U,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      index_32i,
                                      invalid,
                                      HIP_R_8U,
                                      order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstBsr(any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      any,
                                      index_32i,
                                      index_32i,
                                      base_zero,
                                      HIP_R_8U,
                                      invalid),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpMatGetAttribute)
{
    EXPECT_EQ(hipsparseSpMatGetAttribute(any, invalid, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSpMatSetAttribute)
{
    EXPECT_EQ(hipsparseSpMatSetAttribute(any, invalid, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseCreateDnVec)
{
    EXPECT_EQ(hipsparseCreateDnVec(any, any, any, invalid), invalid_value);
    EXPECT_EQ(hipsparseCreateDnVec(any, any, any, HIP_R_8U), not_supported);
    EXPECT_EQ(hipsparseCreateDnVec(any, any, any, HIP_C_16F), not_supported);
}

TEST_P(enum_validation, hipsparseCreateConstDnVec)
{
    EXPECT_EQ(hipsparseCreateConstDnVec(any, any, any, invalid), invalid_value);
    EXPECT_EQ(hipsparseCreateConstDnVec(any, any, any, HIP_R_8U), not_supported);
    EXPECT_EQ(hipsparseCreateConstDnVec(any, any, any, HIP_C_16F), not_supported);
}

TEST_P(enum_validation, hipsparseCreateDnMat)
{
    EXPECT_EQ(hipsparseCreateDnMat(any, any, any, any, any, invalid, order_col), invalid_value);
    EXPECT_EQ(hipsparseCreateDnMat(any, any, any, any, any, type_f32, invalid), invalid_value);
    EXPECT_EQ(hipsparseCreateDnMat(any, any, any, any, any, HIP_R_8U, order_col), not_supported);
    EXPECT_EQ(hipsparseCreateDnMat(any, any, any, any, any, HIP_C_16F, order_col), not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateDnMat(any, any, any, any, any, HIP_R_8U, invalid), not_supported);
}

TEST_P(enum_validation, hipsparseCreateConstDnMat)
{
    EXPECT_EQ(hipsparseCreateConstDnMat(any, any, any, any, any, invalid, order_col),
              invalid_value);
    EXPECT_EQ(hipsparseCreateConstDnMat(any, any, any, any, any, type_f32, invalid), invalid_value);
    EXPECT_EQ(hipsparseCreateConstDnMat(any, any, any, any, any, HIP_R_8U, order_col),
              not_supported);
    EXPECT_EQ(hipsparseCreateConstDnMat(any, any, any, any, any, HIP_C_16F, order_col),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCreateConstDnMat(any, any, any, any, any, HIP_R_8U, invalid), not_supported);
}

TEST_P(enum_validation, hipsparseSbsr2csr)
{
    EXPECT_EQ(
        hipsparseSbsr2csr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDbsr2csr)
{
    EXPECT_EQ(
        hipsparseDbsr2csr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCbsr2csr)
{
    EXPECT_EQ(
        hipsparseCbsr2csr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZbsr2csr)
{
    EXPECT_EQ(
        hipsparseZbsr2csr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseXcoo2csr)
{
    EXPECT_EQ(hipsparseXcoo2csr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseXcsr2bsrNnz)
{
    EXPECT_EQ(hipsparseXcsr2bsrNnz(any, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsr2bsr)
{
    EXPECT_EQ(
        hipsparseScsr2bsr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDcsr2bsr)
{
    EXPECT_EQ(
        hipsparseDcsr2bsr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCcsr2bsr)
{
    EXPECT_EQ(
        hipsparseCcsr2bsr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZcsr2bsr)
{
    EXPECT_EQ(
        hipsparseZcsr2bsr(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseXcsr2coo)
{
    EXPECT_EQ(hipsparseXcsr2coo(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseScsr2csc)
{
    EXPECT_EQ(
        hipsparseScsr2csc(any, any, any, any, any, any, any, any, any, any, invalid, base_zero),
        invalid_value);
    EXPECT_EQ(hipsparseScsr2csc(
                  any, any, any, any, any, any, any, any, any, any, action_numeric, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsr2csc)
{
    EXPECT_EQ(
        hipsparseDcsr2csc(any, any, any, any, any, any, any, any, any, any, invalid, base_zero),
        invalid_value);
    EXPECT_EQ(hipsparseDcsr2csc(
                  any, any, any, any, any, any, any, any, any, any, action_numeric, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsr2csc)
{
    EXPECT_EQ(
        hipsparseCcsr2csc(any, any, any, any, any, any, any, any, any, any, invalid, base_zero),
        invalid_value);
    EXPECT_EQ(hipsparseCcsr2csc(
                  any, any, any, any, any, any, any, any, any, any, action_numeric, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsr2csc)
{
    EXPECT_EQ(
        hipsparseZcsr2csc(any, any, any, any, any, any, any, any, any, any, invalid, base_zero),
        invalid_value);
    EXPECT_EQ(hipsparseZcsr2csc(
                  any, any, any, any, any, any, any, any, any, any, action_numeric, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCsr2cscEx2_bufferSize)
{
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             invalid,
                                             action_numeric,
                                             base_zero,
                                             csr2csc_alg1,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             type_f32,
                                             invalid,
                                             base_zero,
                                             csr2csc_alg1,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             type_f32,
                                             action_numeric,
                                             invalid,
                                             csr2csc_alg1,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             type_f32,
                                             action_numeric,
                                             base_zero,
                                             invalid,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             HIP_R_8U,
                                             action_numeric,
                                             base_zero,
                                             csr2csc_alg1,
                                             any),
              not_supported);
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             HIP_C_16F,
                                             action_numeric,
                                             base_zero,
                                             csr2csc_alg1,
                                             any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             HIP_R_8U,
                                             invalid,
                                             base_zero,
                                             csr2csc_alg1,
                                             any),
              not_supported);
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             HIP_R_8U,
                                             action_numeric,
                                             invalid,
                                             csr2csc_alg1,
                                             any),
              not_supported);
    EXPECT_EQ(hipsparseCsr2cscEx2_bufferSize(any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             HIP_R_8U,
                                             action_numeric,
                                             base_zero,
                                             invalid,
                                             any),
              not_supported);
}

TEST_P(enum_validation, hipsparseCsr2cscEx2)
{
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  invalid,
                                  action_numeric,
                                  base_zero,
                                  csr2csc_alg1,
                                  any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  type_f32,
                                  invalid,
                                  base_zero,
                                  csr2csc_alg1,
                                  any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  type_f32,
                                  action_numeric,
                                  invalid,
                                  csr2csc_alg1,
                                  any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  type_f32,
                                  action_numeric,
                                  base_zero,
                                  invalid,
                                  any),
              invalid_value);
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  HIP_R_8U,
                                  action_numeric,
                                  base_zero,
                                  csr2csc_alg1,
                                  any),
              not_supported);
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  HIP_C_16F,
                                  action_numeric,
                                  base_zero,
                                  csr2csc_alg1,
                                  any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  HIP_R_8U,
                                  invalid,
                                  base_zero,
                                  csr2csc_alg1,
                                  any),
              not_supported);
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  HIP_R_8U,
                                  action_numeric,
                                  invalid,
                                  csr2csc_alg1,
                                  any),
              not_supported);
    EXPECT_EQ(hipsparseCsr2cscEx2(any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  any,
                                  HIP_R_8U,
                                  action_numeric,
                                  base_zero,
                                  invalid,
                                  any),
              not_supported);
}

TEST_P(enum_validation, hipsparseScsr2gebsr_bufferSize)
{
    EXPECT_EQ(
        hipsparseScsr2gebsr_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDcsr2gebsr_bufferSize)
{
    EXPECT_EQ(
        hipsparseDcsr2gebsr_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCcsr2gebsr_bufferSize)
{
    EXPECT_EQ(
        hipsparseCcsr2gebsr_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZcsr2gebsr_bufferSize)
{
    EXPECT_EQ(
        hipsparseZcsr2gebsr_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseXcsr2gebsrNnz)
{
    EXPECT_EQ(
        hipsparseXcsr2gebsrNnz(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseScsr2gebsr)
{
    EXPECT_EQ(hipsparseScsr2gebsr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsr2gebsr)
{
    EXPECT_EQ(hipsparseDcsr2gebsr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsr2gebsr)
{
    EXPECT_EQ(hipsparseCcsr2gebsr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsr2gebsr)
{
    EXPECT_EQ(hipsparseZcsr2gebsr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsr2hyb)
{
    EXPECT_EQ(hipsparseScsr2hyb(any, any, any, any, any, any, any, any, any, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsr2hyb)
{
    EXPECT_EQ(hipsparseDcsr2hyb(any, any, any, any, any, any, any, any, any, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsr2hyb)
{
    EXPECT_EQ(hipsparseCcsr2hyb(any, any, any, any, any, any, any, any, any, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsr2hyb)
{
    EXPECT_EQ(hipsparseZcsr2hyb(any, any, any, any, any, any, any, any, any, invalid),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSgebsr2csr)
{
    EXPECT_EQ(hipsparseSgebsr2csr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDgebsr2csr)
{
    EXPECT_EQ(hipsparseDgebsr2csr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCgebsr2csr)
{
    EXPECT_EQ(hipsparseCgebsr2csr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZgebsr2csr)
{
    EXPECT_EQ(hipsparseZgebsr2csr(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSgebsr2gebsc)
{
    EXPECT_EQ(
        hipsparseSgebsr2gebsc(
            any, any, any, any, any, any, any, any, any, any, any, any, invalid, base_zero, any),
        invalid_value);
    EXPECT_EQ(hipsparseSgebsr2gebsc(any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    action_numeric,
                                    invalid,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDgebsr2gebsc)
{
    EXPECT_EQ(
        hipsparseDgebsr2gebsc(
            any, any, any, any, any, any, any, any, any, any, any, any, invalid, base_zero, any),
        invalid_value);
    EXPECT_EQ(hipsparseDgebsr2gebsc(any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    action_numeric,
                                    invalid,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCgebsr2gebsc)
{
    EXPECT_EQ(
        hipsparseCgebsr2gebsc(
            any, any, any, any, any, any, any, any, any, any, any, any, invalid, base_zero, any),
        invalid_value);
    EXPECT_EQ(hipsparseCgebsr2gebsc(any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    action_numeric,
                                    invalid,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZgebsr2gebsc)
{
    EXPECT_EQ(
        hipsparseZgebsr2gebsc(
            any, any, any, any, any, any, any, any, any, any, any, any, invalid, base_zero, any),
        invalid_value);
    EXPECT_EQ(hipsparseZgebsr2gebsc(any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    action_numeric,
                                    invalid,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSgebsr2gebsr_bufferSize)
{
    EXPECT_EQ(hipsparseSgebsr2gebsr_bufferSize(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDgebsr2gebsr_bufferSize)
{
    EXPECT_EQ(hipsparseDgebsr2gebsr_bufferSize(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCgebsr2gebsr_bufferSize)
{
    EXPECT_EQ(hipsparseCgebsr2gebsr_bufferSize(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZgebsr2gebsr_bufferSize)
{
    EXPECT_EQ(hipsparseZgebsr2gebsr_bufferSize(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseXgebsr2gebsrNnz)
{
    EXPECT_EQ(
        hipsparseXgebsr2gebsrNnz(
            any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseSgebsr2gebsr)
{
    EXPECT_EQ(hipsparseSgebsr2gebsr(any,
                                    invalid,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDgebsr2gebsr)
{
    EXPECT_EQ(hipsparseDgebsr2gebsr(any,
                                    invalid,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCgebsr2gebsr)
{
    EXPECT_EQ(hipsparseCgebsr2gebsr(any,
                                    invalid,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZgebsr2gebsr)
{
    EXPECT_EQ(hipsparseZgebsr2gebsr(any,
                                    invalid,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any,
                                    any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSnnz)
{
    EXPECT_EQ(hipsparseSnnz(any, invalid, any, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseDnnz)
{
    EXPECT_EQ(hipsparseDnnz(any, invalid, any, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseCnnz)
{
    EXPECT_EQ(hipsparseCnnz(any, invalid, any, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseZnnz)
{
    EXPECT_EQ(hipsparseZnnz(any, invalid, any, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseXcsrgemmNnz)
{
    EXPECT_EQ(hipsparseXcsrgemmNnz(any,
                                   invalid,
                                   op_n,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any),
              invalid_value);
    EXPECT_EQ(hipsparseXcsrgemmNnz(any,
                                   op_n,
                                   invalid,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any,
                                   any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrgemm)
{
    EXPECT_EQ(hipsparseScsrgemm(any,
                                invalid,
                                op_n,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrgemm(any,
                                op_n,
                                invalid,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrgemm)
{
    EXPECT_EQ(hipsparseDcsrgemm(any,
                                invalid,
                                op_n,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrgemm(any,
                                op_n,
                                invalid,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrgemm)
{
    EXPECT_EQ(hipsparseCcsrgemm(any,
                                invalid,
                                op_n,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrgemm(any,
                                op_n,
                                invalid,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrgemm)
{
    EXPECT_EQ(hipsparseZcsrgemm(any,
                                invalid,
                                op_n,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrgemm(any,
                                op_n,
                                invalid,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any,
                                any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDenseToSparse_bufferSize)
{
    EXPECT_EQ(hipsparseDenseToSparse_bufferSize(any, any, any, invalid, any), invalid_value);
}

TEST_P(enum_validation, hipsparseDenseToSparse_analysis)
{
    EXPECT_EQ(hipsparseDenseToSparse_analysis(any, any, any, invalid, any), invalid_value);
}

TEST_P(enum_validation, hipsparseDenseToSparse_convert)
{
    EXPECT_EQ(hipsparseDenseToSparse_convert(any, any, any, invalid, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSDDMM_bufferSize)
{
    EXPECT_EQ(hipsparseSDDMM_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM_bufferSize(
                  any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSDDMM_bufferSize(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any),
        invalid_value);
    EXPECT_EQ(hipsparseSDDMM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSDDMM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSDDMM_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM_bufferSize(
                  any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSDDMM_bufferSize(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSDDMM_preprocess)
{
    EXPECT_EQ(hipsparseSDDMM_preprocess(
                  any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM_preprocess(
                  any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM_preprocess(
                  any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSDDMM_preprocess(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any),
        invalid_value);
    EXPECT_EQ(hipsparseSDDMM_preprocess(
                  any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSDDMM_preprocess(
                  any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSDDMM_preprocess(
                  any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM_preprocess(
                  any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSDDMM_preprocess(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSDDMM)
{
    EXPECT_EQ(
        hipsparseSDDMM(any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSDDMM(any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSDDMM(any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(hipsparseSDDMM(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSDDMM(any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSDDMM(any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSDDMM(any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSDDMM(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSparseToDense_bufferSize)
{
    EXPECT_EQ(hipsparseSparseToDense_bufferSize(any, any, any, invalid, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSparseToDense)
{
    EXPECT_EQ(hipsparseSparseToDense(any, any, any, invalid, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSpGEAM_bufferSize)
{
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              not_supported);
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpGEAM_nnz)
{
    EXPECT_EQ(hipsparseSpGEAM_nnz(
                  any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_nnz(
                  any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_nnz(
                  any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEAM_nnz(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_nnz(
                  any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              not_supported);
    EXPECT_EQ(hipsparseSpGEAM_nnz(
                  any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpGEAM_nnz(
                  any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM_nnz(
                  any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEAM_nnz(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSpGEAM)
{
    EXPECT_EQ(hipsparseSpGEAM(
                  any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM(
                  any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEAM(any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEAM(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEAM(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpGEAM(any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpGEAM(
                  any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEAM(
                  any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEAM(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSpGEMM_workEstimation)
{
    // The output matrix C is read before the compute type and the algorithm are checked, so
    // these calls pass a real descriptor for it.
    int               c_row_ptr[3] = {0, 0, 0};
    hipsparseLocalCsr c_real(
        2, 2, 0, c_row_ptr, nullptr, nullptr, index_32i, index_32i, base_zero, type_f32);

    EXPECT_EQ(
        hipsparseSpGEMM_workEstimation(
            any, invalid, op_n, any, any, any, any, c_real, type_f32, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_workEstimation(
            any, op_n, invalid, any, any, any, any, c_real, type_f32, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_workEstimation(
                  any, op_n, op_n, any, any, any, any, c_real, invalid, default_alg, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_workEstimation(
                  any, op_n, op_n, any, any, any, any, c_real, type_f32, invalid, any, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_workEstimation(
            any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any, any, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpGEMM_workEstimation(
            any, op_n, op_n, any, any, any, any, c_real, HIP_C_16F, default_alg, any, any, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpGEMM_workEstimation(
            any, invalid, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_workEstimation(
            any, op_n, invalid, any, any, any, any, c_real, HIP_R_8U, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_workEstimation(
                  any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, invalid, any, any, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpGEMM_compute)
{
    // The output matrix C is read before the compute type and the algorithm are checked, so
    // these calls pass a real descriptor for it.
    int               c_row_ptr[3] = {0, 0, 0};
    hipsparseLocalCsr c_real(
        2, 2, 0, c_row_ptr, nullptr, nullptr, index_32i, index_32i, base_zero, type_f32);

    EXPECT_EQ(
        hipsparseSpGEMM_compute(
            any, invalid, op_n, any, any, any, any, c_real, type_f32, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_compute(
            any, op_n, invalid, any, any, any, any, c_real, type_f32, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_compute(
                  any, op_n, op_n, any, any, any, any, c_real, invalid, default_alg, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_compute(
                  any, op_n, op_n, any, any, any, any, c_real, type_f32, invalid, any, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_compute(
            any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any, any, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpGEMM_compute(
            any, op_n, op_n, any, any, any, any, c_real, HIP_C_16F, default_alg, any, any, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpGEMM_compute(
            any, invalid, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_compute(
            any, op_n, invalid, any, any, any, any, c_real, HIP_R_8U, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_compute(
                  any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, invalid, any, any, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpGEMM_copy)
{
    // The output matrix C is read before the compute type and the algorithm are checked, so
    // these calls pass a real descriptor for it.
    int               c_row_ptr[3] = {0, 0, 0};
    hipsparseLocalCsr c_real(
        2, 2, 0, c_row_ptr, nullptr, nullptr, index_32i, index_32i, base_zero, type_f32);

    EXPECT_EQ(hipsparseSpGEMM_copy(
                  any, invalid, op_n, any, any, any, any, c_real, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_copy(
                  any, op_n, invalid, any, any, any, any, c_real, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_copy(
                  any, op_n, op_n, any, any, any, any, c_real, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_copy(any, op_n, op_n, any, any, any, any, c_real, type_f32, invalid, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_copy(
                  any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSpGEMM_copy(
                  any, op_n, op_n, any, any, any, any, c_real, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpGEMM_copy(
                  any, invalid, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMM_copy(
                  any, op_n, invalid, any, any, any, any, c_real, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMM_copy(any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, invalid, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSpGEMMreuse_workEstimation)
{
    // The output matrix C is read before the compute type and the algorithm are checked, so
    // these calls pass a real descriptor for it.
    int               c_row_ptr[3] = {0, 0, 0};
    hipsparseLocalCsr c_real(
        2, 2, 0, c_row_ptr, nullptr, nullptr, index_32i, index_32i, base_zero, type_f32);

    EXPECT_EQ(hipsparseSpGEMMreuse_workEstimation(
                  any, invalid, op_n, any, any, c_real, default_alg, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_workEstimation(
                  any, op_n, invalid, any, any, c_real, default_alg, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_workEstimation(
                  any, op_n, op_n, any, any, c_real, invalid, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSpGEMMreuse_nnz)
{
    // The output matrix C is read before the compute type and the algorithm are checked, so
    // these calls pass a real descriptor for it.
    int               c_row_ptr[3] = {0, 0, 0};
    hipsparseLocalCsr c_real(
        2, 2, 0, c_row_ptr, nullptr, nullptr, index_32i, index_32i, base_zero, type_f32);

    EXPECT_EQ(
        hipsparseSpGEMMreuse_nnz(
            any, invalid, op_n, any, any, c_real, default_alg, any, any, any, any, any, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMMreuse_nnz(
            any, op_n, invalid, any, any, c_real, default_alg, any, any, any, any, any, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_nnz(
                  any, op_n, op_n, any, any, c_real, invalid, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSpGEMMreuse_copy)
{
    // The output matrix C is read before the compute type and the algorithm are checked, so
    // these calls pass a real descriptor for it.
    int               c_row_ptr[3] = {0, 0, 0};
    hipsparseLocalCsr c_real(
        2, 2, 0, c_row_ptr, nullptr, nullptr, index_32i, index_32i, base_zero, type_f32);

    EXPECT_EQ(
        hipsparseSpGEMMreuse_copy(any, invalid, op_n, any, any, c_real, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpGEMMreuse_copy(any, op_n, invalid, any, any, c_real, default_alg, any, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_copy(any, op_n, op_n, any, any, c_real, invalid, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSpGEMMreuse_compute)
{
    // The output matrix C is read before the compute type and the algorithm are checked, so
    // these calls pass a real descriptor for it.
    int               c_row_ptr[3] = {0, 0, 0};
    hipsparseLocalCsr c_real(
        2, 2, 0, c_row_ptr, nullptr, nullptr, index_32i, index_32i, base_zero, type_f32);

    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, invalid, op_n, any, any, any, any, c_real, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, invalid, any, any, any, any, c_real, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, op_n, any, any, any, any, c_real, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, op_n, any, any, any, any, c_real, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, op_n, any, any, any, any, c_real, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, invalid, op_n, any, any, any, any, c_real, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, invalid, any, any, any, any, c_real, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, op_n, any, any, any, any, c_real, HIP_R_8U, invalid, any),
              not_supported);

    // C is checked for null before the compute type, so a null C is reported even when the
    // compute type is not supported.
    EXPECT_EQ(hipsparseSpGEMMreuse_compute(
                  any, op_n, op_n, any, any, any, any, nullptr, HIP_R_8U, default_alg, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSpMM_bufferSize)
{
    EXPECT_EQ(hipsparseSpMM_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM_bufferSize(
                  any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpMM_bufferSize(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSpMM_bufferSize(
                  any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpMM_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM_bufferSize(
                  any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpMM_bufferSize(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSpMM_preprocess)
{
    EXPECT_EQ(hipsparseSpMM_preprocess(
                  any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM_preprocess(
                  any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM_preprocess(
                  any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpMM_preprocess(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMM_preprocess(
                  any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSpMM_preprocess(
                  any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpMM_preprocess(
                  any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM_preprocess(
                  any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpMM_preprocess(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSpMM)
{
    EXPECT_EQ(
        hipsparseSpMM(any, invalid, op_n, any, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpMM(any, op_n, invalid, any, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMM(any, op_n, op_n, any, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM(any, op_n, op_n, any, any, any, any, any, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMM(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSpMM(any, op_n, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpMM(any, invalid, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpMM(any, op_n, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMM(any, op_n, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpMV_bufferSize)
{
    EXPECT_EQ(
        hipsparseSpMV_bufferSize(any, invalid, any, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpMV_bufferSize(any, op_n, any, any, any, any, any, invalid, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMV_bufferSize(any, op_n, any, any, any, any, any, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpMV_bufferSize(any, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpMV_bufferSize(any, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpMV_bufferSize(any, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMV_bufferSize(any, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpMV_preprocess)
{
    EXPECT_EQ(
        hipsparseSpMV_preprocess(any, invalid, any, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpMV_preprocess(any, op_n, any, any, any, any, any, invalid, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMV_preprocess(any, op_n, any, any, any, any, any, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpMV_preprocess(any, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpMV_preprocess(any, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpMV_preprocess(any, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpMV_preprocess(any, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpMV)
{
    EXPECT_EQ(hipsparseSpMV(any, invalid, any, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMV(any, op_n, any, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMV(any, op_n, any, any, any, any, any, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMV(any, op_n, any, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSpMV(any, op_n, any, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpMV(any, invalid, any, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpMV(any, op_n, any, any, any, any, any, HIP_R_8U, invalid, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpSM_bufferSize)
{
    EXPECT_EQ(hipsparseSpSM_bufferSize(
                  any, invalid, op_n, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_bufferSize(
                  any, op_n, invalid, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_bufferSize(
                  any, op_n, op_n, any, any, any, any, invalid, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_bufferSize(any, op_n, op_n, any, any, any, any, type_f32, invalid, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSM_bufferSize(
                  any, op_n, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
              not_supported);
    EXPECT_EQ(hipsparseSpSM_bufferSize(
                  any, op_n, op_n, any, any, any, any, HIP_C_16F, default_alg, any, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpSM_bufferSize(
                  any, invalid, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_bufferSize(
                  any, op_n, invalid, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_bufferSize(any, op_n, op_n, any, any, any, any, HIP_R_8U, invalid, any, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSpSM_analysis)
{
    EXPECT_EQ(hipsparseSpSM_analysis(
                  any, invalid, op_n, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_analysis(
                  any, op_n, invalid, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_analysis(any, op_n, op_n, any, any, any, any, invalid, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_analysis(any, op_n, op_n, any, any, any, any, type_f32, invalid, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSM_analysis(
                  any, op_n, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
              not_supported);
    EXPECT_EQ(hipsparseSpSM_analysis(
                  any, op_n, op_n, any, any, any, any, HIP_C_16F, default_alg, any, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpSM_analysis(
                  any, invalid, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_analysis(
                  any, op_n, invalid, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_analysis(any, op_n, op_n, any, any, any, any, HIP_R_8U, invalid, any, any),
        not_supported);
}

TEST_P(enum_validation, hipsparseSpSM_solve)
{
    EXPECT_EQ(hipsparseSpSM_solve(
                  any, invalid, op_n, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_solve(
                  any, op_n, invalid, any, any, any, any, type_f32, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_solve(any, op_n, op_n, any, any, any, any, invalid, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSM_solve(any, op_n, op_n, any, any, any, any, type_f32, invalid, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_solve(any, op_n, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpSM_solve(any, op_n, op_n, any, any, any, any, HIP_C_16F, default_alg, any, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpSM_solve(
                  any, invalid, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_solve(
                  any, op_n, invalid, any, any, any, any, HIP_R_8U, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSM_solve(any, op_n, op_n, any, any, any, any, HIP_R_8U, invalid, any, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpSM_solve_ex)
{
    EXPECT_EQ(
        hipsparseSpSM_solve_ex(any, invalid, op_n, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_solve_ex(any, op_n, invalid, any, any, any, any, type_f32, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_solve_ex(any, op_n, op_n, any, any, any, any, invalid, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSM_solve_ex(any, op_n, op_n, any, any, any, any, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_solve_ex(any, op_n, op_n, any, any, any, any, HIP_R_8U, default_alg, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpSM_solve_ex(any, op_n, op_n, any, any, any, any, HIP_C_16F, default_alg, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpSM_solve_ex(any, invalid, op_n, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpSM_solve_ex(any, op_n, invalid, any, any, any, any, HIP_R_8U, default_alg, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSM_solve_ex(any, op_n, op_n, any, any, any, any, HIP_R_8U, invalid, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpSV_bufferSize)
{
    EXPECT_EQ(
        hipsparseSpSV_bufferSize(any, invalid, any, any, any, any, type_f32, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(
        hipsparseSpSV_bufferSize(any, op_n, any, any, any, any, invalid, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSV_bufferSize(any, op_n, any, any, any, any, type_f32, invalid, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSV_bufferSize(any, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpSV_bufferSize(any, op_n, any, any, any, any, HIP_C_16F, default_alg, any, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpSV_bufferSize(any, invalid, any, any, any, any, HIP_R_8U, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSV_bufferSize(any, op_n, any, any, any, any, HIP_R_8U, invalid, any, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpSV_analysis)
{
    EXPECT_EQ(
        hipsparseSpSV_analysis(any, invalid, any, any, any, any, type_f32, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSV_analysis(any, op_n, any, any, any, any, invalid, default_alg, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSV_analysis(any, op_n, any, any, any, any, type_f32, invalid, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSpSV_analysis(any, op_n, any, any, any, any, HIP_R_8U, default_alg, any, any),
        not_supported);
    EXPECT_EQ(
        hipsparseSpSV_analysis(any, op_n, any, any, any, any, HIP_C_16F, default_alg, any, any),
        not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(
        hipsparseSpSV_analysis(any, invalid, any, any, any, any, HIP_R_8U, default_alg, any, any),
        invalid_value);
    EXPECT_EQ(hipsparseSpSV_analysis(any, op_n, any, any, any, any, HIP_R_8U, invalid, any, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpSV_solve)
{
    EXPECT_EQ(hipsparseSpSV_solve(any, invalid, any, any, any, any, type_f32, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSV_solve(any, op_n, any, any, any, any, invalid, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSV_solve(any, op_n, any, any, any, any, type_f32, invalid, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSV_solve(any, op_n, any, any, any, any, HIP_R_8U, default_alg, any),
              not_supported);
    EXPECT_EQ(hipsparseSpSV_solve(any, op_n, any, any, any, any, HIP_C_16F, default_alg, any),
              not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpSV_solve(any, invalid, any, any, any, any, HIP_R_8U, default_alg, any),
              invalid_value);
    EXPECT_EQ(hipsparseSpSV_solve(any, op_n, any, any, any, any, HIP_R_8U, invalid, any),
              not_supported);
}

TEST_P(enum_validation, hipsparseSpVV_bufferSize)
{
    EXPECT_EQ(hipsparseSpVV_bufferSize(any, invalid, any, any, any, type_f32, any), invalid_value);
    EXPECT_EQ(hipsparseSpVV_bufferSize(any, op_n, any, any, any, invalid, any), invalid_value);
    EXPECT_EQ(hipsparseSpVV_bufferSize(any, op_n, any, any, any, HIP_R_8U, any), not_supported);
    EXPECT_EQ(hipsparseSpVV_bufferSize(any, op_n, any, any, any, HIP_C_16F, any), not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpVV_bufferSize(any, invalid, any, any, any, HIP_R_8U, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSpVV)
{
    EXPECT_EQ(hipsparseSpVV(any, invalid, any, any, any, type_f32, any), invalid_value);
    EXPECT_EQ(hipsparseSpVV(any, op_n, any, any, any, invalid, any), invalid_value);
    EXPECT_EQ(hipsparseSpVV(any, op_n, any, any, any, HIP_R_8U, any), not_supported);
    EXPECT_EQ(hipsparseSpVV(any, op_n, any, any, any, HIP_C_16F, any), not_supported);

    // Two bad parameters: the status comes from the first one in the parameter list.
    EXPECT_EQ(hipsparseSpVV(any, invalid, any, any, any, HIP_R_8U, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSaxpyi)
{
    EXPECT_EQ(hipsparseSaxpyi(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseDaxpyi)
{
    EXPECT_EQ(hipsparseDaxpyi(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseCaxpyi)
{
    EXPECT_EQ(hipsparseCaxpyi(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseZaxpyi)
{
    EXPECT_EQ(hipsparseZaxpyi(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseCdotci)
{
    EXPECT_EQ(hipsparseCdotci(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseZdotci)
{
    EXPECT_EQ(hipsparseZdotci(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSdoti)
{
    EXPECT_EQ(hipsparseSdoti(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseDdoti)
{
    EXPECT_EQ(hipsparseDdoti(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseCdoti)
{
    EXPECT_EQ(hipsparseCdoti(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseZdoti)
{
    EXPECT_EQ(hipsparseZdoti(any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSgthr)
{
    EXPECT_EQ(hipsparseSgthr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseDgthr)
{
    EXPECT_EQ(hipsparseDgthr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseCgthr)
{
    EXPECT_EQ(hipsparseCgthr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseZgthr)
{
    EXPECT_EQ(hipsparseZgthr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSgthrz)
{
    EXPECT_EQ(hipsparseSgthrz(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseDgthrz)
{
    EXPECT_EQ(hipsparseDgthrz(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseCgthrz)
{
    EXPECT_EQ(hipsparseCgthrz(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseZgthrz)
{
    EXPECT_EQ(hipsparseZgthrz(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSroti)
{
    EXPECT_EQ(hipsparseSroti(any, any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseDroti)
{
    EXPECT_EQ(hipsparseDroti(any, any, any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSsctr)
{
    EXPECT_EQ(hipsparseSsctr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseDsctr)
{
    EXPECT_EQ(hipsparseDsctr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseCsctr)
{
    EXPECT_EQ(hipsparseCsctr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseZsctr)
{
    EXPECT_EQ(hipsparseZsctr(any, any, any, any, any, invalid), invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrmv)
{
    EXPECT_EQ(hipsparseSbsrmv(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSbsrmv(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrmv)
{
    EXPECT_EQ(hipsparseDbsrmv(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseDbsrmv(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrmv)
{
    EXPECT_EQ(hipsparseCbsrmv(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseCbsrmv(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrmv)
{
    EXPECT_EQ(hipsparseZbsrmv(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseZbsrmv(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseSbsrsv2_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsv2_bufferSize(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseDbsrsv2_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsv2_bufferSize(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseCbsrsv2_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsv2_bufferSize(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseZbsrsv2_bufferSize(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsv2_bufferSize(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseSbsrsv2_bufferSizeExt(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsv2_bufferSizeExt(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseDbsrsv2_bufferSizeExt(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsv2_bufferSizeExt(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseCbsrsv2_bufferSizeExt(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsv2_bufferSizeExt(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseZbsrsv2_bufferSizeExt(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsv2_bufferSizeExt(
                  any, dir_row, invalid, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrsv2_analysis)
{
    EXPECT_EQ(hipsparseSbsrsv2_analysis(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSbsrsv2_analysis(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseSbsrsv2_analysis(
                  any, dir_row, op_n, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrsv2_analysis)
{
    EXPECT_EQ(hipsparseDbsrsv2_analysis(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseDbsrsv2_analysis(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseDbsrsv2_analysis(
                  any, dir_row, op_n, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrsv2_analysis)
{
    EXPECT_EQ(hipsparseCbsrsv2_analysis(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseCbsrsv2_analysis(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseCbsrsv2_analysis(
                  any, dir_row, op_n, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrsv2_analysis)
{
    EXPECT_EQ(hipsparseZbsrsv2_analysis(
                  any, invalid, op_n, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseZbsrsv2_analysis(
            any, dir_row, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseZbsrsv2_analysis(
                  any, dir_row, op_n, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrsv2_solve)
{
    EXPECT_EQ(hipsparseSbsrsv2_solve(any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsv2_solve(any,
                                     dir_row,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsv2_solve(any,
                                     dir_row,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrsv2_solve)
{
    EXPECT_EQ(hipsparseDbsrsv2_solve(any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsv2_solve(any,
                                     dir_row,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsv2_solve(any,
                                     dir_row,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrsv2_solve)
{
    EXPECT_EQ(hipsparseCbsrsv2_solve(any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsv2_solve(any,
                                     dir_row,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsv2_solve(any,
                                     dir_row,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrsv2_solve)
{
    EXPECT_EQ(hipsparseZbsrsv2_solve(any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsv2_solve(any,
                                     dir_row,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsv2_solve(any,
                                     dir_row,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrxmv)
{
    EXPECT_EQ(hipsparseSbsrxmv(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrxmv(any,
                               dir_row,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrxmv)
{
    EXPECT_EQ(hipsparseDbsrxmv(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrxmv(any,
                               dir_row,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrxmv)
{
    EXPECT_EQ(hipsparseCbsrxmv(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrxmv(any,
                               dir_row,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrxmv)
{
    EXPECT_EQ(hipsparseZbsrxmv(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrxmv(any,
                               dir_row,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrmv)
{
    EXPECT_EQ(hipsparseScsrmv(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrmv)
{
    EXPECT_EQ(hipsparseDcsrmv(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrmv)
{
    EXPECT_EQ(hipsparseCcsrmv(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrmv)
{
    EXPECT_EQ(hipsparseZcsrmv(any, invalid, any, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseScsrsv2_bufferSize(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseDcsrsv2_bufferSize(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseCcsrsv2_bufferSize(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrsv2_bufferSize)
{
    EXPECT_EQ(hipsparseZcsrsv2_bufferSize(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseScsrsv2_bufferSizeExt(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseDcsrsv2_bufferSizeExt(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseCcsrsv2_bufferSizeExt(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrsv2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseZcsrsv2_bufferSizeExt(any, invalid, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrsv2_analysis)
{
    EXPECT_EQ(hipsparseScsrsv2_analysis(
                  any, invalid, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrsv2_analysis(any, op_n, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrsv2_analysis)
{
    EXPECT_EQ(hipsparseDcsrsv2_analysis(
                  any, invalid, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrsv2_analysis(any, op_n, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrsv2_analysis)
{
    EXPECT_EQ(hipsparseCcsrsv2_analysis(
                  any, invalid, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrsv2_analysis(any, op_n, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrsv2_analysis)
{
    EXPECT_EQ(hipsparseZcsrsv2_analysis(
                  any, invalid, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrsv2_analysis(any, op_n, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrsv2_solve)
{
    EXPECT_EQ(
        hipsparseScsrsv2_solve(
            any, invalid, any, any, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseScsrsv2_solve(
                  any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrsv2_solve)
{
    EXPECT_EQ(
        hipsparseDcsrsv2_solve(
            any, invalid, any, any, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseDcsrsv2_solve(
                  any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrsv2_solve)
{
    EXPECT_EQ(
        hipsparseCcsrsv2_solve(
            any, invalid, any, any, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseCcsrsv2_solve(
                  any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrsv2_solve)
{
    EXPECT_EQ(
        hipsparseZcsrsv2_solve(
            any, invalid, any, any, any, any, any, any, any, any, any, any, policy_no_level, any),
        invalid_value);
    EXPECT_EQ(hipsparseZcsrsv2_solve(
                  any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSgemvi_bufferSize)
{
    EXPECT_EQ(hipsparseSgemvi_bufferSize(any, invalid, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseDgemvi_bufferSize)
{
    EXPECT_EQ(hipsparseDgemvi_bufferSize(any, invalid, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseCgemvi_bufferSize)
{
    EXPECT_EQ(hipsparseCgemvi_bufferSize(any, invalid, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseZgemvi_bufferSize)
{
    EXPECT_EQ(hipsparseZgemvi_bufferSize(any, invalid, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSgemvi)
{
    EXPECT_EQ(hipsparseSgemvi(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, base_zero, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSgemvi(any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDgemvi)
{
    EXPECT_EQ(hipsparseDgemvi(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, base_zero, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseDgemvi(any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCgemvi)
{
    EXPECT_EQ(hipsparseCgemvi(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, base_zero, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseCgemvi(any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZgemvi)
{
    EXPECT_EQ(hipsparseZgemvi(
                  any, invalid, any, any, any, any, any, any, any, any, any, any, base_zero, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseZgemvi(any, op_n, any, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseShybmv)
{
    EXPECT_EQ(hipsparseShybmv(any, invalid, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseDhybmv)
{
    EXPECT_EQ(hipsparseDhybmv(any, invalid, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseChybmv)
{
    EXPECT_EQ(hipsparseChybmv(any, invalid, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseZhybmv)
{
    EXPECT_EQ(hipsparseZhybmv(any, invalid, any, any, any, any, any, any), invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrmm)
{
    EXPECT_EQ(hipsparseSbsrmm(any,
                              invalid,
                              op_n,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrmm(any,
                              dir_row,
                              invalid,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrmm(any,
                              dir_row,
                              op_n,
                              invalid,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrmm)
{
    EXPECT_EQ(hipsparseDbsrmm(any,
                              invalid,
                              op_n,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrmm(any,
                              dir_row,
                              invalid,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrmm(any,
                              dir_row,
                              op_n,
                              invalid,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrmm)
{
    EXPECT_EQ(hipsparseCbsrmm(any,
                              invalid,
                              op_n,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrmm(any,
                              dir_row,
                              invalid,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrmm(any,
                              dir_row,
                              op_n,
                              invalid,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrmm)
{
    EXPECT_EQ(hipsparseZbsrmm(any,
                              invalid,
                              op_n,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrmm(any,
                              dir_row,
                              invalid,
                              op_n,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrmm(any,
                              dir_row,
                              op_n,
                              invalid,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any,
                              any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrsm2_bufferSize)
{
    EXPECT_EQ(hipsparseSbsrsm2_bufferSize(
                  any, invalid, op_n, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsm2_bufferSize(
                  any, dir_row, invalid, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsm2_bufferSize(
                  any, dir_row, op_n, invalid, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrsm2_bufferSize)
{
    EXPECT_EQ(hipsparseDbsrsm2_bufferSize(
                  any, invalid, op_n, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsm2_bufferSize(
                  any, dir_row, invalid, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsm2_bufferSize(
                  any, dir_row, op_n, invalid, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrsm2_bufferSize)
{
    EXPECT_EQ(hipsparseCbsrsm2_bufferSize(
                  any, invalid, op_n, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsm2_bufferSize(
                  any, dir_row, invalid, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsm2_bufferSize(
                  any, dir_row, op_n, invalid, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrsm2_bufferSize)
{
    EXPECT_EQ(hipsparseZbsrsm2_bufferSize(
                  any, invalid, op_n, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsm2_bufferSize(
                  any, dir_row, invalid, op_n, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsm2_bufferSize(
                  any, dir_row, op_n, invalid, any, any, any, any, any, any, any, any, any, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrsm2_analysis)
{
    EXPECT_EQ(hipsparseSbsrsm2_analysis(any,
                                        invalid,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsm2_analysis(any,
                                        dir_row,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsm2_analysis(any,
                                        dir_row,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSbsrsm2_analysis(
            any, dir_row, op_n, op_n, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrsm2_analysis)
{
    EXPECT_EQ(hipsparseDbsrsm2_analysis(any,
                                        invalid,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsm2_analysis(any,
                                        dir_row,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsm2_analysis(any,
                                        dir_row,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(
        hipsparseDbsrsm2_analysis(
            any, dir_row, op_n, op_n, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrsm2_analysis)
{
    EXPECT_EQ(hipsparseCbsrsm2_analysis(any,
                                        invalid,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsm2_analysis(any,
                                        dir_row,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsm2_analysis(any,
                                        dir_row,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(
        hipsparseCbsrsm2_analysis(
            any, dir_row, op_n, op_n, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrsm2_analysis)
{
    EXPECT_EQ(hipsparseZbsrsm2_analysis(any,
                                        invalid,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsm2_analysis(any,
                                        dir_row,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsm2_analysis(any,
                                        dir_row,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(
        hipsparseZbsrsm2_analysis(
            any, dir_row, op_n, op_n, any, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrsm2_solve)
{
    EXPECT_EQ(hipsparseSbsrsm2_solve(any,
                                     invalid,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsm2_solve(any,
                                     dir_row,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrsm2_solve)
{
    EXPECT_EQ(hipsparseDbsrsm2_solve(any,
                                     invalid,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsm2_solve(any,
                                     dir_row,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrsm2_solve)
{
    EXPECT_EQ(hipsparseCbsrsm2_solve(any,
                                     invalid,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsm2_solve(any,
                                     dir_row,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrsm2_solve)
{
    EXPECT_EQ(hipsparseZbsrsm2_solve(any,
                                     invalid,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsm2_solve(any,
                                     dir_row,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrsm2_solve(any,
                                     dir_row,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrmm)
{
    EXPECT_EQ(
        hipsparseScsrmm(
            any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrmm)
{
    EXPECT_EQ(
        hipsparseDcsrmm(
            any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrmm)
{
    EXPECT_EQ(
        hipsparseCcsrmm(
            any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrmm)
{
    EXPECT_EQ(
        hipsparseZcsrmm(
            any, invalid, any, any, any, any, any, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseScsrmm2)
{
    EXPECT_EQ(hipsparseScsrmm2(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrmm2(any,
                               op_n,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrmm2)
{
    EXPECT_EQ(hipsparseDcsrmm2(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrmm2(any,
                               op_n,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrmm2)
{
    EXPECT_EQ(hipsparseCcsrmm2(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrmm2(any,
                               op_n,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrmm2)
{
    EXPECT_EQ(hipsparseZcsrmm2(any,
                               invalid,
                               op_n,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrmm2(any,
                               op_n,
                               invalid,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any,
                               any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrsm2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseScsrsm2_bufferSizeExt(any,
                                             any,
                                             invalid,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             invalid,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             invalid,
                                             any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrsm2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseDcsrsm2_bufferSizeExt(any,
                                             any,
                                             invalid,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             invalid,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             invalid,
                                             any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrsm2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseCcsrsm2_bufferSizeExt(any,
                                             any,
                                             invalid,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             invalid,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             invalid,
                                             any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrsm2_bufferSizeExt)
{
    EXPECT_EQ(hipsparseZcsrsm2_bufferSizeExt(any,
                                             any,
                                             invalid,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             invalid,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             policy_no_level,
                                             any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrsm2_bufferSizeExt(any,
                                             any,
                                             op_n,
                                             op_n,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             any,
                                             invalid,
                                             any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrsm2_analysis)
{
    EXPECT_EQ(hipsparseScsrsm2_analysis(any,
                                        any,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        invalid,
                                        any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrsm2_analysis)
{
    EXPECT_EQ(hipsparseDcsrsm2_analysis(any,
                                        any,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        invalid,
                                        any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrsm2_analysis)
{
    EXPECT_EQ(hipsparseCcsrsm2_analysis(any,
                                        any,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        invalid,
                                        any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrsm2_analysis)
{
    EXPECT_EQ(hipsparseZcsrsm2_analysis(any,
                                        any,
                                        invalid,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        invalid,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        policy_no_level,
                                        any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrsm2_analysis(any,
                                        any,
                                        op_n,
                                        op_n,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        any,
                                        invalid,
                                        any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrsm2_solve)
{
    EXPECT_EQ(hipsparseScsrsm2_solve(any,
                                     any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrsm2_solve(any,
                                     any,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseScsrsm2_solve(any,
                                     any,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrsm2_solve)
{
    EXPECT_EQ(hipsparseDcsrsm2_solve(any,
                                     any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrsm2_solve(any,
                                     any,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseDcsrsm2_solve(any,
                                     any,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrsm2_solve)
{
    EXPECT_EQ(hipsparseCcsrsm2_solve(any,
                                     any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrsm2_solve(any,
                                     any,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseCcsrsm2_solve(any,
                                     any,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrsm2_solve)
{
    EXPECT_EQ(hipsparseZcsrsm2_solve(any,
                                     any,
                                     invalid,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrsm2_solve(any,
                                     any,
                                     op_n,
                                     invalid,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     policy_no_level,
                                     any),
              invalid_value);
    EXPECT_EQ(hipsparseZcsrsm2_solve(any,
                                     any,
                                     op_n,
                                     op_n,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     any,
                                     invalid,
                                     any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsric02_bufferSize)
{
    EXPECT_EQ(
        hipsparseSbsric02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDbsric02_bufferSize)
{
    EXPECT_EQ(
        hipsparseDbsric02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCbsric02_bufferSize)
{
    EXPECT_EQ(
        hipsparseCbsric02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZbsric02_bufferSize)
{
    EXPECT_EQ(
        hipsparseZbsric02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseSbsric02_analysis)
{
    EXPECT_EQ(hipsparseSbsric02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsric02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsric02_analysis)
{
    EXPECT_EQ(hipsparseDbsric02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsric02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsric02_analysis)
{
    EXPECT_EQ(hipsparseCbsric02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsric02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsric02_analysis)
{
    EXPECT_EQ(hipsparseZbsric02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsric02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsric02)
{
    EXPECT_EQ(hipsparseSbsric02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsric02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsric02)
{
    EXPECT_EQ(hipsparseDbsric02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsric02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsric02)
{
    EXPECT_EQ(hipsparseCbsric02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsric02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsric02)
{
    EXPECT_EQ(hipsparseZbsric02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsric02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrilu02_bufferSize)
{
    EXPECT_EQ(
        hipsparseSbsrilu02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrilu02_bufferSize)
{
    EXPECT_EQ(
        hipsparseDbsrilu02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrilu02_bufferSize)
{
    EXPECT_EQ(
        hipsparseCbsrilu02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrilu02_bufferSize)
{
    EXPECT_EQ(
        hipsparseZbsrilu02_bufferSize(any, invalid, any, any, any, any, any, any, any, any, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrilu02_analysis)
{
    EXPECT_EQ(hipsparseSbsrilu02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseSbsrilu02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrilu02_analysis)
{
    EXPECT_EQ(hipsparseDbsrilu02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseDbsrilu02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrilu02_analysis)
{
    EXPECT_EQ(hipsparseCbsrilu02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseCbsrilu02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrilu02_analysis)
{
    EXPECT_EQ(hipsparseZbsrilu02_analysis(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(hipsparseZbsrilu02_analysis(
                  any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseSbsrilu02)
{
    EXPECT_EQ(hipsparseSbsrilu02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseSbsrilu02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseDbsrilu02)
{
    EXPECT_EQ(hipsparseDbsrilu02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseDbsrilu02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseCbsrilu02)
{
    EXPECT_EQ(hipsparseCbsrilu02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseCbsrilu02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseZbsrilu02)
{
    EXPECT_EQ(hipsparseZbsrilu02(
                  any, invalid, any, any, any, any, any, any, any, any, policy_no_level, any),
              invalid_value);
    EXPECT_EQ(
        hipsparseZbsrilu02(any, dir_row, any, any, any, any, any, any, any, any, invalid, any),
        invalid_value);
}

TEST_P(enum_validation, hipsparseScsric02_analysis)
{
    EXPECT_EQ(hipsparseScsric02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsric02_analysis)
{
    EXPECT_EQ(hipsparseDcsric02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsric02_analysis)
{
    EXPECT_EQ(hipsparseCcsric02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsric02_analysis)
{
    EXPECT_EQ(hipsparseZcsric02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsric02)
{
    EXPECT_EQ(hipsparseScsric02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsric02)
{
    EXPECT_EQ(hipsparseDcsric02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsric02)
{
    EXPECT_EQ(hipsparseCcsric02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsric02)
{
    EXPECT_EQ(hipsparseZcsric02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrilu02_analysis)
{
    EXPECT_EQ(hipsparseScsrilu02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrilu02_analysis)
{
    EXPECT_EQ(hipsparseDcsrilu02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrilu02_analysis)
{
    EXPECT_EQ(hipsparseCcsrilu02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrilu02_analysis)
{
    EXPECT_EQ(hipsparseZcsrilu02_analysis(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseScsrilu02)
{
    EXPECT_EQ(hipsparseScsrilu02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseDcsrilu02)
{
    EXPECT_EQ(hipsparseDcsrilu02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseCcsrilu02)
{
    EXPECT_EQ(hipsparseCcsrilu02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, hipsparseZcsrilu02)
{
    EXPECT_EQ(hipsparseZcsrilu02(any, any, any, any, any, any, any, any, invalid, any),
              invalid_value);
}

TEST_P(enum_validation, supported_values_round_trip)
{
    hipsparseLocalHandle_t handle;

    for(hipsparsePointerMode_t mode : {HIPSPARSE_POINTER_MODE_HOST, HIPSPARSE_POINTER_MODE_DEVICE})
    {
        hipsparsePointerMode_t got = HIPSPARSE_POINTER_MODE_HOST;
        EXPECT_EQ(hipsparseSetPointerMode(handle, mode), HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(hipsparseGetPointerMode(handle, &got), HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(got, mode);
    }
    EXPECT_EQ(hipsparseSetPointerMode(handle, HIPSPARSE_POINTER_MODE_HOST),
              HIPSPARSE_STATUS_SUCCESS);
    EXPECT_EQ(hipsparseSetPointerMode(handle, static_cast<hipsparsePointerMode_t>(-1)),
              HIPSPARSE_STATUS_INVALID_VALUE);
    {
        hipsparsePointerMode_t got = HIPSPARSE_POINTER_MODE_DEVICE;
        EXPECT_EQ(hipsparseGetPointerMode(handle, &got), HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(got, HIPSPARSE_POINTER_MODE_HOST);
    }

    hipsparseMatDescr_t descr = nullptr;
    ASSERT_EQ(hipsparseCreateMatDescr(&descr), HIPSPARSE_STATUS_SUCCESS);

    for(hipsparseMatrixType_t type : {HIPSPARSE_MATRIX_TYPE_GENERAL,
                                      HIPSPARSE_MATRIX_TYPE_SYMMETRIC,
                                      HIPSPARSE_MATRIX_TYPE_HERMITIAN,
                                      HIPSPARSE_MATRIX_TYPE_TRIANGULAR})
    {
        EXPECT_EQ(hipsparseSetMatType(descr, type), HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(hipsparseGetMatType(descr), type);
    }
    EXPECT_EQ(hipsparseSetMatType(descr, static_cast<hipsparseMatrixType_t>(-1)),
              HIPSPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipsparseGetMatType(descr), HIPSPARSE_MATRIX_TYPE_TRIANGULAR);

    for(hipsparseFillMode_t mode : {HIPSPARSE_FILL_MODE_LOWER, HIPSPARSE_FILL_MODE_UPPER})
    {
        EXPECT_EQ(hipsparseSetMatFillMode(descr, mode), HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(hipsparseGetMatFillMode(descr), mode);
    }
    EXPECT_EQ(hipsparseSetMatFillMode(descr, static_cast<hipsparseFillMode_t>(-1)),
              HIPSPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipsparseGetMatFillMode(descr), HIPSPARSE_FILL_MODE_UPPER);

    for(hipsparseDiagType_t diag : {HIPSPARSE_DIAG_TYPE_UNIT, HIPSPARSE_DIAG_TYPE_NON_UNIT})
    {
        EXPECT_EQ(hipsparseSetMatDiagType(descr, diag), HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(hipsparseGetMatDiagType(descr), diag);
    }
    EXPECT_EQ(hipsparseSetMatDiagType(descr, static_cast<hipsparseDiagType_t>(-1)),
              HIPSPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipsparseGetMatDiagType(descr), HIPSPARSE_DIAG_TYPE_NON_UNIT);

    for(hipsparseIndexBase_t base : {HIPSPARSE_INDEX_BASE_ZERO, HIPSPARSE_INDEX_BASE_ONE})
    {
        EXPECT_EQ(hipsparseSetMatIndexBase(descr, base), HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(hipsparseGetMatIndexBase(descr), base);
    }
    EXPECT_EQ(hipsparseSetMatIndexBase(descr, static_cast<hipsparseIndexBase_t>(-1)),
              HIPSPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipsparseGetMatIndexBase(descr), HIPSPARSE_INDEX_BASE_ONE);

    EXPECT_EQ(hipsparseDestroyMatDescr(descr), HIPSPARSE_STATUS_SUCCESS);
}

TEST_P(enum_validation, supported_values_round_trip_spmat_attribute)
{
    void* buffer = nullptr;
    ASSERT_EQ(hipMalloc(&buffer, 64), hipSuccess);

    hipsparseSpMatDescr_t mat = nullptr;
    ASSERT_EQ(hipsparseCreateCsr(&mat,
                                 2,
                                 2,
                                 2,
                                 buffer,
                                 buffer,
                                 buffer,
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_32I,
                                 HIPSPARSE_INDEX_BASE_ZERO,
                                 HIP_R_32F),
              HIPSPARSE_STATUS_SUCCESS);

    for(hipsparseFillMode_t fill : {HIPSPARSE_FILL_MODE_LOWER, HIPSPARSE_FILL_MODE_UPPER})
    {
        hipsparseFillMode_t got = HIPSPARSE_FILL_MODE_LOWER;
        EXPECT_EQ(hipsparseSpMatSetAttribute(mat, HIPSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)),
                  HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(hipsparseSpMatGetAttribute(mat, HIPSPARSE_SPMAT_FILL_MODE, &got, sizeof(got)),
                  HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(got, fill);
    }

    for(hipsparseDiagType_t diag : {HIPSPARSE_DIAG_TYPE_UNIT, HIPSPARSE_DIAG_TYPE_NON_UNIT})
    {
        hipsparseDiagType_t got = HIPSPARSE_DIAG_TYPE_UNIT;
        EXPECT_EQ(hipsparseSpMatSetAttribute(mat, HIPSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)),
                  HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(hipsparseSpMatGetAttribute(mat, HIPSPARSE_SPMAT_DIAG_TYPE, &got, sizeof(got)),
                  HIPSPARSE_STATUS_SUCCESS);
        EXPECT_EQ(got, diag);
    }

    const hipsparseSpMatAttribute_t invalid = static_cast<hipsparseSpMatAttribute_t>(-1);
    int                             value   = 0;
    EXPECT_EQ(hipsparseSpMatSetAttribute(mat, invalid, &value, sizeof(value)),
              HIPSPARSE_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipsparseSpMatGetAttribute(mat, invalid, &value, sizeof(value)),
              HIPSPARSE_STATUS_INVALID_VALUE);

    EXPECT_EQ(hipsparseDestroySpMat(mat), HIPSPARSE_STATUS_SUCCESS);
    EXPECT_EQ(hipFree(buffer), hipSuccess);
}

INSTANTIATE_TEST_SUITE_P(pre_checkin, enum_validation, testing::Values(0));
