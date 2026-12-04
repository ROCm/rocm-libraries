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
// Bad-argument unit tests of the sum of two CSR matrices:
//
//   rocsparse_csrgeam_nnz, rocsparse_Xcsrgeam
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csrgeam.cpp, which was driven by the YAML integration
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
    rocsparse_status csrgeam_api(rocsparse_handle     handle,
                                 rocsparse_int        m,
                                 rocsparse_int        n,
                                 const T*             alpha,
                                 rocsparse_mat_descr  descr_A,
                                 rocsparse_int        nnz_A,
                                 const T*             csr_val_A,
                                 const rocsparse_int* csr_row_ptr_A,
                                 const rocsparse_int* csr_col_ind_A,
                                 const T*             beta,
                                 rocsparse_mat_descr  descr_B,
                                 rocsparse_int        nnz_B,
                                 const T*             csr_val_B,
                                 const rocsparse_int* csr_row_ptr_B,
                                 const rocsparse_int* csr_col_ind_B,
                                 rocsparse_mat_descr  descr_C,
                                 T*                   csr_val_C,
                                 const rocsparse_int* csr_row_ptr_C,
                                 rocsparse_int*       csr_col_ind_C);

#define UT_CSRGEAM_API(T, PFX)                                                 \
    template <>                                                                \
    inline rocsparse_status csrgeam_api<T>(rocsparse_handle     handle,        \
                                           rocsparse_int        m,             \
                                           rocsparse_int        n,             \
                                           const T*             alpha,         \
                                           rocsparse_mat_descr  descr_A,       \
                                           rocsparse_int        nnz_A,         \
                                           const T*             csr_val_A,     \
                                           const rocsparse_int* csr_row_ptr_A, \
                                           const rocsparse_int* csr_col_ind_A, \
                                           const T*             beta,          \
                                           rocsparse_mat_descr  descr_B,       \
                                           rocsparse_int        nnz_B,         \
                                           const T*             csr_val_B,     \
                                           const rocsparse_int* csr_row_ptr_B, \
                                           const rocsparse_int* csr_col_ind_B, \
                                           rocsparse_mat_descr  descr_C,       \
                                           T*                   csr_val_C,     \
                                           const rocsparse_int* csr_row_ptr_C, \
                                           rocsparse_int*       csr_col_ind_C) \
    {                                                                          \
        return rocsparse_##PFX##csrgeam(handle,                                \
                                        m,                                     \
                                        n,                                     \
                                        alpha,                                 \
                                        descr_A,                               \
                                        nnz_A,                                 \
                                        csr_val_A,                             \
                                        csr_row_ptr_A,                         \
                                        csr_col_ind_A,                         \
                                        beta,                                  \
                                        descr_B,                               \
                                        nnz_B,                                 \
                                        csr_val_B,                             \
                                        csr_row_ptr_B,                         \
                                        csr_col_ind_B,                         \
                                        descr_C,                               \
                                        csr_val_C,                             \
                                        csr_row_ptr_C,                         \
                                        csr_col_ind_C);                        \
    }
    UT_CSRGEAM_API(float, s)
    UT_CSRGEAM_API(double, d)
    UT_CSRGEAM_API(rocsparse_float_complex, c)
    UT_CSRGEAM_API(rocsparse_double_complex, z)
#undef UT_CSRGEAM_API

    // The arguments of rocsparse_csrgeam_nnz, in API order.
    struct csrgeam_nnz_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnz_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnz_B;
        const rocsparse_int* csr_row_ptr_B;
        const rocsparse_int* csr_col_ind_B;
        rocsparse_mat_descr  descr_C;
        rocsparse_int*       csr_row_ptr_C;
        rocsparse_int*       nnz_C;

        rocsparse_status call() const
        {
            return rocsparse_csrgeam_nnz(handle,
                                         m,
                                         n,
                                         descr_A,
                                         nnz_A,
                                         csr_row_ptr_A,
                                         csr_col_ind_A,
                                         descr_B,
                                         nnz_B,
                                         csr_row_ptr_B,
                                         csr_col_ind_B,
                                         descr_C,
                                         csr_row_ptr_C,
                                         nnz_C);
        }
    };

    // The arguments of rocsparse_Xcsrgeam, in API order.
    template <typename T>
    struct csrgeam_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        const T*             alpha;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnz_A;
        const T*             csr_val_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        const T*             beta;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnz_B;
        const T*             csr_val_B;
        const rocsparse_int* csr_row_ptr_B;
        const rocsparse_int* csr_col_ind_B;
        rocsparse_mat_descr  descr_C;
        T*                   csr_val_C;
        const rocsparse_int* csr_row_ptr_C;
        rocsparse_int*       csr_col_ind_C;

        rocsparse_status call() const
        {
            return csrgeam_api<T>(handle,
                                  m,
                                  n,
                                  alpha,
                                  descr_A,
                                  nnz_A,
                                  csr_val_A,
                                  csr_row_ptr_A,
                                  csr_col_ind_A,
                                  beta,
                                  descr_B,
                                  nnz_B,
                                  csr_val_B,
                                  csr_row_ptr_B,
                                  csr_col_ind_B,
                                  descr_C,
                                  csr_val_C,
                                  csr_row_ptr_C,
                                  csr_col_ind_C);
        }
    };

    template <typename T>
    class CsrgeamBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // The library reads these arrays during the validation: they are real device arrays
        // (a ramp 0, 1, 2, ... for the indices and zeros for the values) instead of a fake address.
        rocsparse_int*          dev_ramp   = nullptr;
        void*                   dev_zeros  = nullptr;
        static constexpr size_t zeros_size = 1 << 20;

        // Arguments that pass validation, one set per phase.
        csrgeam_nnz_args valid_csrgeam_nnz{};
        csrgeam_args<T>  valid_csrgeam{};

        void SetUp() override
        {
            valid_csrgeam_nnz.handle        = local_handle;
            valid_csrgeam_nnz.m             = safe_size;
            valid_csrgeam_nnz.n             = safe_size;
            valid_csrgeam_nnz.descr_A       = local_descr;
            valid_csrgeam_nnz.nnz_A         = safe_size;
            valid_csrgeam_nnz.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_csrgeam_nnz.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_csrgeam_nnz.descr_B       = local_descr;
            valid_csrgeam_nnz.nnz_B         = safe_size;
            valid_csrgeam_nnz.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_csrgeam_nnz.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_csrgeam_nnz.descr_C       = local_descr;
            valid_csrgeam_nnz.csr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_csrgeam_nnz.nnz_C         = fake_pointer<rocsparse_int*>();

            valid_csrgeam.handle        = local_handle;
            valid_csrgeam.m             = safe_size;
            valid_csrgeam.n             = safe_size;
            valid_csrgeam.alpha         = &h_alpha;
            valid_csrgeam.descr_A       = local_descr;
            valid_csrgeam.nnz_A         = safe_size;
            valid_csrgeam.csr_val_A     = fake_pointer<const T*>();
            valid_csrgeam.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_csrgeam.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_csrgeam.beta          = &h_beta;
            valid_csrgeam.descr_B       = local_descr;
            valid_csrgeam.nnz_B         = safe_size;
            valid_csrgeam.csr_val_B     = fake_pointer<const T*>();
            valid_csrgeam.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_csrgeam.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_csrgeam.descr_C       = local_descr;
            valid_csrgeam.csr_val_C     = fake_pointer<T*>();
            valid_csrgeam.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_csrgeam.csr_col_ind_C = fake_pointer<rocsparse_int*>();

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
            valid_csrgeam_nnz.csr_row_ptr_C
                = static_cast<decltype(valid_csrgeam_nnz.csr_row_ptr_C)>(dev_ramp);
            valid_csrgeam.csr_row_ptr_C
                = static_cast<decltype(valid_csrgeam.csr_row_ptr_C)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_csrgeam_nnz, in API order.
        static std::vector<bad_arg_case<csrgeam_nnz_args>> csrgeam_nnz_cases()
        {
            using args = csrgeam_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 3, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 4, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_A", 5, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 6, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 7, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 8, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_B", 9, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 10, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 11, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 12, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 13, [](args& a) { a.nnz_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgeam, in API order.
        static std::vector<bad_arg_case<csrgeam_args<T>>> csrgeam_cases()
        {
            using args = csrgeam_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"alpha", 3, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_A", 4, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 5, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_val_A", 6, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 7, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 8, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 9, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 10, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 11, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_val_B", 12, [](args& a) { a.csr_val_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_B", 13, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 14, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 15, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_C", 16, [](args& a) { a.csr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 17, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 18, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CsrgeamBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CsrgeamBadArg, csrgeam_nnz_invalid_argument)
    {
        for(const auto& c : TestFixture::csrgeam_nnz_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgeam_nnz_args args = this->valid_csrgeam_nnz;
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

    TYPED_TEST_P(CsrgeamBadArg, csrgeam_invalid_argument)
    {
        for(const auto& c : TestFixture::csrgeam_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgeam_args<TypeParam> args = this->valid_csrgeam;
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

    // The routine supports general matrices only.
    TYPED_TEST_P(CsrgeamBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_csrgeam_nnz.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_csrgeam.call(), rocsparse_status_not_implemented);
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(CsrgeamBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_csrgeam_nnz.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csrgeam.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrgeamBadArg,
                                csrgeam_nnz_invalid_argument,
                                csrgeam_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrgeamBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
