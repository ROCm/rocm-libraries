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
// Bad-argument unit tests of the compression of a CSR matrix:
//
//   rocsparse_Xnnz_compress, rocsparse_Xcsr2csr_compress
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csr2csr_compress.cpp, which was driven by the YAML integration
// suite through bad_arg_analysis.
//
// Every case starts from one set of arguments that passes validation, corrupts
// exactly ONE argument and checks the status the library returns for it. The
// valid set uses the fake address 0x4 for every array: the library must reject
// the call during argument validation, before any array is read or any kernel
// is launched, so no device memory is needed (a dereference would crash, which
// is itself a failure of the test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <numeric>
#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status nnz_compress_api(rocsparse_handle     handle,
                                      rocsparse_int        m,
                                      rocsparse_mat_descr  descr_A,
                                      const T*             csr_val_A,
                                      const rocsparse_int* csr_row_ptr_A,
                                      rocsparse_int*       nnz_per_row,
                                      rocsparse_int*       nnz_C,
                                      T                    tol);

    template <typename T>
    rocsparse_status csr2csr_compress_api(rocsparse_handle     handle,
                                          rocsparse_int        m,
                                          rocsparse_int        n,
                                          rocsparse_mat_descr  descr_A,
                                          const T*             csr_val_A,
                                          const rocsparse_int* csr_row_ptr_A,
                                          const rocsparse_int* csr_col_ind_A,
                                          rocsparse_int        nnz_A,
                                          const rocsparse_int* nnz_per_row,
                                          T*                   csr_val_C,
                                          rocsparse_int*       csr_row_ptr_C,
                                          rocsparse_int*       csr_col_ind_C,
                                          T                    tol);

#define UT_CSR2CSR_COMPRESS_API(T, PFX)                                                 \
    template <>                                                                         \
    inline rocsparse_status nnz_compress_api<T>(rocsparse_handle     handle,            \
                                                rocsparse_int        m,                 \
                                                rocsparse_mat_descr  descr_A,           \
                                                const T*             csr_val_A,         \
                                                const rocsparse_int* csr_row_ptr_A,     \
                                                rocsparse_int*       nnz_per_row,       \
                                                rocsparse_int*       nnz_C,             \
                                                T                    tol)               \
    {                                                                                   \
        return rocsparse_##PFX##nnz_compress(                                           \
            handle, m, descr_A, csr_val_A, csr_row_ptr_A, nnz_per_row, nnz_C, tol);     \
    }                                                                                   \
    template <>                                                                         \
    inline rocsparse_status csr2csr_compress_api<T>(rocsparse_handle     handle,        \
                                                    rocsparse_int        m,             \
                                                    rocsparse_int        n,             \
                                                    rocsparse_mat_descr  descr_A,       \
                                                    const T*             csr_val_A,     \
                                                    const rocsparse_int* csr_row_ptr_A, \
                                                    const rocsparse_int* csr_col_ind_A, \
                                                    rocsparse_int        nnz_A,         \
                                                    const rocsparse_int* nnz_per_row,   \
                                                    T*                   csr_val_C,     \
                                                    rocsparse_int*       csr_row_ptr_C, \
                                                    rocsparse_int*       csr_col_ind_C, \
                                                    T                    tol)           \
    {                                                                                   \
        return rocsparse_##PFX##csr2csr_compress(handle,                                \
                                                 m,                                     \
                                                 n,                                     \
                                                 descr_A,                               \
                                                 csr_val_A,                             \
                                                 csr_row_ptr_A,                         \
                                                 csr_col_ind_A,                         \
                                                 nnz_A,                                 \
                                                 nnz_per_row,                           \
                                                 csr_val_C,                             \
                                                 csr_row_ptr_C,                         \
                                                 csr_col_ind_C,                         \
                                                 tol);                                  \
    }
    UT_CSR2CSR_COMPRESS_API(float, s)
    UT_CSR2CSR_COMPRESS_API(double, d)
    UT_CSR2CSR_COMPRESS_API(rocsparse_float_complex, c)
    UT_CSR2CSR_COMPRESS_API(rocsparse_double_complex, z)
#undef UT_CSR2CSR_COMPRESS_API

    // The arguments of rocsparse_Xnnz_compress, in API order.
    template <typename T>
    struct nnz_compress_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_mat_descr  descr_A;
        const T*             csr_val_A;
        const rocsparse_int* csr_row_ptr_A;
        rocsparse_int*       nnz_per_row;
        rocsparse_int*       nnz_C;
        T                    tol;

        rocsparse_status call() const
        {
            return nnz_compress_api<T>(
                handle, m, descr_A, csr_val_A, csr_row_ptr_A, nnz_per_row, nnz_C, tol);
        }
    };

    // The arguments of rocsparse_Xcsr2csr_compress, in API order.
    template <typename T>
    struct csr2csr_compress_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  descr_A;
        const T*             csr_val_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        rocsparse_int        nnz_A;
        const rocsparse_int* nnz_per_row;
        T*                   csr_val_C;
        rocsparse_int*       csr_row_ptr_C;
        rocsparse_int*       csr_col_ind_C;
        T                    tol;

        rocsparse_status call() const
        {
            return csr2csr_compress_api<T>(handle,
                                           m,
                                           n,
                                           descr_A,
                                           csr_val_A,
                                           csr_row_ptr_A,
                                           csr_col_ind_A,
                                           nnz_A,
                                           nnz_per_row,
                                           csr_val_C,
                                           csr_row_ptr_C,
                                           csr_col_ind_C,
                                           tol);
        }
    };

    template <typename T>
    class Csr2csrCompressBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // The library reads these arrays during the validation: they are real device arrays
        // (a ramp 0, 1, 2, ... for the indices and zeros for the values) instead of a fake address.
        rocsparse_int*          dev_ramp   = nullptr;
        void*                   dev_zeros  = nullptr;
        static constexpr size_t zeros_size = 1 << 20;

        // Arguments that pass validation, one set per phase.
        nnz_compress_args<T>     valid_nnz_compress{};
        csr2csr_compress_args<T> valid_csr2csr_compress{};

        void SetUp() override
        {
            valid_nnz_compress.handle        = local_handle;
            valid_nnz_compress.m             = safe_size;
            valid_nnz_compress.descr_A       = local_descr;
            valid_nnz_compress.csr_val_A     = fake_pointer<const T*>();
            valid_nnz_compress.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_compress.nnz_per_row   = fake_pointer<rocsparse_int*>();
            valid_nnz_compress.nnz_C         = fake_pointer<rocsparse_int*>();
            valid_nnz_compress.tol           = static_cast<T>(0);

            valid_csr2csr_compress.handle        = local_handle;
            valid_csr2csr_compress.m             = safe_size;
            valid_csr2csr_compress.n             = safe_size;
            valid_csr2csr_compress.descr_A       = local_descr;
            valid_csr2csr_compress.csr_val_A     = fake_pointer<const T*>();
            valid_csr2csr_compress.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_csr2csr_compress.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_csr2csr_compress.nnz_A         = safe_size;
            valid_csr2csr_compress.nnz_per_row   = fake_pointer<const rocsparse_int*>();
            valid_csr2csr_compress.csr_val_C     = fake_pointer<T*>();
            valid_csr2csr_compress.csr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_csr2csr_compress.csr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_csr2csr_compress.tol           = static_cast<T>(0);

            {
                std::vector<rocsparse_int> ramp(4 * safe_size + 1);
                std::iota(ramp.begin(), ramp.end(), 0);
                ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&dev_ramp),
                                    sizeof(rocsparse_int) * ramp.size()),
                          hipSuccess);
                ASSERT_EQ(hipMemcpy(dev_ramp,
                                    ramp.data(),
                                    sizeof(rocsparse_int) * ramp.size(),
                                    hipMemcpyHostToDevice),
                          hipSuccess);
                ASSERT_EQ(hipMalloc(&dev_zeros, zeros_size), hipSuccess);
                ASSERT_EQ(hipMemset(dev_zeros, 0, zeros_size), hipSuccess);
            }
            valid_nnz_compress.csr_val_A
                = static_cast<decltype(valid_nnz_compress.csr_val_A)>(dev_zeros);
            valid_nnz_compress.csr_row_ptr_A
                = static_cast<decltype(valid_nnz_compress.csr_row_ptr_A)>(dev_ramp);
            valid_nnz_compress.nnz_per_row
                = static_cast<decltype(valid_nnz_compress.nnz_per_row)>(dev_ramp);
            valid_csr2csr_compress.csr_val_A
                = static_cast<decltype(valid_csr2csr_compress.csr_val_A)>(dev_zeros);
            valid_csr2csr_compress.csr_row_ptr_A
                = static_cast<decltype(valid_csr2csr_compress.csr_row_ptr_A)>(dev_ramp);
            valid_csr2csr_compress.csr_col_ind_A
                = static_cast<decltype(valid_csr2csr_compress.csr_col_ind_A)>(dev_ramp);
            valid_csr2csr_compress.nnz_per_row
                = static_cast<decltype(valid_csr2csr_compress.nnz_per_row)>(dev_ramp);
            valid_csr2csr_compress.csr_val_C
                = static_cast<decltype(valid_csr2csr_compress.csr_val_C)>(dev_zeros);
            valid_csr2csr_compress.csr_row_ptr_C
                = static_cast<decltype(valid_csr2csr_compress.csr_row_ptr_C)>(dev_ramp);
            valid_csr2csr_compress.csr_col_ind_C
                = static_cast<decltype(valid_csr2csr_compress.csr_col_ind_C)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xnnz_compress, in API order.
        static std::vector<bad_arg_case<nnz_compress_args<T>>> nnz_compress_cases()
        {
            using args = nnz_compress_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 2, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_A", 3, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 4, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_per_row", 5, [](args& a) { a.nnz_per_row = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 6, [](args& a) { a.nnz_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsr2csr_compress, in API order.
        static std::vector<bad_arg_case<csr2csr_compress_args<T>>> csr2csr_compress_cases()
        {
            using args = csr2csr_compress_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 3, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_A", 4, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 5, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 6, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 7, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"nnz_per_row", 8, [](args& a) { a.nnz_per_row = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_C", 9, [](args& a) { a.csr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 10, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 11, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csr2csrCompressBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csr2csrCompressBadArg, nnz_compress_invalid_argument)
    {
        for(const auto& c : TestFixture::nnz_compress_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            nnz_compress_args<TypeParam> args = this->valid_nnz_compress;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(Csr2csrCompressBadArg, csr2csr_compress_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2csr_compress_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2csr_compress_args<TypeParam> args = this->valid_csr2csr_compress;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(Csr2csrCompressBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_nnz_compress.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csr2csr_compress.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Csr2csrCompressBadArg,
                                nnz_compress_invalid_argument,
                                csr2csr_compress_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csr2csrCompressBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
