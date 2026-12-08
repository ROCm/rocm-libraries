/*! \file */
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
// Bad-argument unit tests of rocsparse_copy_mat_info and rocsparse_copy_hyb_mat
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_copy_info.cpp.
//
// A missing source or destination is rejected with
// rocsparse_status_invalid_pointer. So is a destination that already holds the
// data of another matrix: the copy cannot reuse it. That case needs real
// information, built by an analysis and a conversion of two small diagonal
// matrices of different sizes.
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <vector>

namespace
{
#define COPY_INFO_OVERLOADS(TYPE, PFX)                                                 \
    inline rocsparse_status analysis(rocsparse_handle     handle,                      \
                                     int64_t              m,                           \
                                     int64_t              nnz,                         \
                                     rocsparse_mat_descr  descr,                       \
                                     const TYPE*          val,                         \
                                     const rocsparse_int* ptr,                         \
                                     const rocsparse_int* ind,                         \
                                     rocsparse_mat_info   info)                        \
    {                                                                                  \
        return rocsparse_##PFX##csrmv_analysis(                                        \
            handle, rocsparse_operation_none, m, m, nnz, descr, val, ptr, ind, info);  \
    }                                                                                  \
    inline rocsparse_status to_hyb(rocsparse_handle     handle,                        \
                                   int64_t              m,                             \
                                   rocsparse_mat_descr  descr,                         \
                                   const TYPE*          val,                           \
                                   const rocsparse_int* ptr,                           \
                                   const rocsparse_int* ind,                           \
                                   rocsparse_hyb_mat    hyb)                           \
    {                                                                                  \
        return rocsparse_##PFX##csr2hyb(                                               \
            handle, m, m, descr, val, ptr, ind, hyb, 1, rocsparse_hyb_partition_auto); \
    }

    COPY_INFO_OVERLOADS(float, s)
    COPY_INFO_OVERLOADS(double, d)
    COPY_INFO_OVERLOADS(rocsparse_float_complex, c)
    COPY_INFO_OVERLOADS(rocsparse_double_complex, z)
#undef COPY_INFO_OVERLOADS

    // A device copy of a host array, freed with the object.
    template <typename X>
    struct device_copy
    {
        X* ptr = nullptr;
        explicit device_copy(const std::vector<X>& host)
        {
            bad_arg_ut::hip_check(
                hipMalloc(reinterpret_cast<void**>(&ptr), sizeof(X) * host.size()), "hipMalloc");
            const hipError_t status
                = hipMemcpy(ptr, host.data(), sizeof(X) * host.size(), hipMemcpyHostToDevice);
            if(status != hipSuccess)
            {
                (void)hipFree(ptr);
            }
            bad_arg_ut::hip_check(status, "hipMemcpy");
        }
        ~device_copy()
        {
            (void)hipFree(ptr);
        }
        device_copy(const device_copy&)            = delete;
        device_copy& operator=(const device_copy&) = delete;
    };

    // The diagonal matrix of m rows, as device arrays.
    template <typename T>
    struct diagonal_matrix
    {
        device_copy<rocsparse_int> ptr;
        device_copy<rocsparse_int> ind;
        device_copy<T>             val;
        int64_t                    m;
        int64_t                    nnz;

        static std::vector<rocsparse_int> make_ptr(int64_t m)
        {
            std::vector<rocsparse_int> v(m + 1);
            for(int64_t i = 0; i <= m; ++i)
                v[i] = static_cast<rocsparse_int>(i);
            return v;
        }
        static std::vector<rocsparse_int> make_ind(int64_t m)
        {
            std::vector<rocsparse_int> v(m);
            for(int64_t i = 0; i < m; ++i)
                v[i] = static_cast<rocsparse_int>(i);
            return v;
        }
        explicit diagonal_matrix(int64_t rows)
            : ptr(make_ptr(rows))
            , ind(make_ind(rows))
            , val(std::vector<T>(rows, static_cast<T>(1)))
            , m(rows)
            , nnz(rows)
        {
        }
    };

    template <typename T>
    class CopyInfoBadArg : public ::testing::Test
    {
    protected:
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
    };

    TYPED_TEST_SUITE_P(CopyInfoBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CopyInfoBadArg, copy_mat_info)
    {
        using T = TypeParam;
        rocsparse_local_mat_info src;
        rocsparse_local_mat_info dest;

        // A source or a destination is missing.
        ASSERT_EQ(rocsparse_copy_mat_info(nullptr, src), rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_copy_mat_info(dest, nullptr), rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_copy_mat_info(nullptr, nullptr), rocsparse_status_invalid_pointer);

        // Both hold the analysis of a matrix, of different sparsity patterns.
        diagonal_matrix<T> A1(8);
        diagonal_matrix<T> A2(16);
        ASSERT_EQ(analysis(this->local_handle,
                           A1.m,
                           A1.nnz,
                           this->local_descr,
                           A1.val.ptr,
                           A1.ptr.ptr,
                           A1.ind.ptr,
                           src),
                  rocsparse_status_success);
        ASSERT_EQ(analysis(this->local_handle,
                           A2.m,
                           A2.nnz,
                           this->local_descr,
                           A2.val.ptr,
                           A2.ptr.ptr,
                           A2.ind.ptr,
                           dest),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_copy_mat_info(dest, src), rocsparse_status_invalid_pointer);
    }

    TYPED_TEST_P(CopyInfoBadArg, copy_hyb_mat)
    {
        using T = TypeParam;
        rocsparse_local_hyb_mat src;
        rocsparse_local_hyb_mat dest;

        // A source or a destination is missing.
        ASSERT_EQ(rocsparse_copy_hyb_mat(nullptr, src), rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_copy_hyb_mat(dest, nullptr), rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_copy_hyb_mat(nullptr, nullptr), rocsparse_status_invalid_pointer);

        // Both hold the conversion of a matrix, of different sparsity patterns.
        diagonal_matrix<T> A1(8);
        diagonal_matrix<T> A2(16);
        ASSERT_EQ(to_hyb(this->local_handle,
                         A1.m,
                         this->local_descr,
                         A1.val.ptr,
                         A1.ptr.ptr,
                         A1.ind.ptr,
                         src),
                  rocsparse_status_success);
        ASSERT_EQ(to_hyb(this->local_handle,
                         A2.m,
                         this->local_descr,
                         A2.val.ptr,
                         A2.ptr.ptr,
                         A2.ind.ptr,
                         dest),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_copy_hyb_mat(dest, src), rocsparse_status_invalid_pointer);
    }

    REGISTER_TYPED_TEST_SUITE_P(CopyInfoBadArg, copy_mat_info, copy_hyb_mat);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CopyInfoBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
