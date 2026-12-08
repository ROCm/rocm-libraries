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
// Bad-argument unit tests of the iterative incomplete LU factorization of a CSR matrix, extended compute:
//
//   rocsparse_Xcsritilu0_compute_ex
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csritilu0_ex.cpp, which was driven by the YAML integration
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

#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status csritilu0_compute_ex_api(rocsparse_handle     handle,
                                              rocsparse_itilu0_alg alg,
                                              rocsparse_int        option,
                                              rocsparse_int*       nmaxiter,
                                              rocsparse_int        nfreeiter,
                                              floating_data_t<T>   tol,
                                              rocsparse_int        m,
                                              rocsparse_int        nnz,
                                              const rocsparse_int* csr_row_ptr,
                                              const rocsparse_int* csr_col_ind,
                                              const T*             csr_val,
                                              T*                   ilu0,
                                              rocsparse_index_base idx_base,
                                              size_t               buffer_size,
                                              void*                buffer);

#define UT_CSRITILU0_EX_API(T, PFX)                                                       \
    template <>                                                                           \
    inline rocsparse_status csritilu0_compute_ex_api<T>(rocsparse_handle     handle,      \
                                                        rocsparse_itilu0_alg alg,         \
                                                        rocsparse_int        option,      \
                                                        rocsparse_int * nmaxiter,         \
                                                        rocsparse_int        nfreeiter,   \
                                                        floating_data_t<T>   tol,         \
                                                        rocsparse_int        m,           \
                                                        rocsparse_int        nnz,         \
                                                        const rocsparse_int* csr_row_ptr, \
                                                        const rocsparse_int* csr_col_ind, \
                                                        const T*             csr_val,     \
                                                        T*                   ilu0,        \
                                                        rocsparse_index_base idx_base,    \
                                                        size_t               buffer_size, \
                                                        void*                buffer)      \
    {                                                                                     \
        return rocsparse_##PFX##csritilu0_compute_ex(handle,                              \
                                                     alg,                                 \
                                                     option,                              \
                                                     nmaxiter,                            \
                                                     nfreeiter,                           \
                                                     tol,                                 \
                                                     m,                                   \
                                                     nnz,                                 \
                                                     csr_row_ptr,                         \
                                                     csr_col_ind,                         \
                                                     csr_val,                             \
                                                     ilu0,                                \
                                                     idx_base,                            \
                                                     buffer_size,                         \
                                                     buffer);                             \
    }
    UT_CSRITILU0_EX_API(float, s)
    UT_CSRITILU0_EX_API(double, d)
    UT_CSRITILU0_EX_API(rocsparse_float_complex, c)
    UT_CSRITILU0_EX_API(rocsparse_double_complex, z)
#undef UT_CSRITILU0_EX_API

    // The arguments of rocsparse_Xcsritilu0_compute_ex, in API order.
    template <typename T>
    struct csritilu0_compute_ex_args
    {
        rocsparse_handle     handle;
        rocsparse_itilu0_alg alg;
        rocsparse_int        option;
        rocsparse_int*       nmaxiter;
        rocsparse_int        nfreeiter;
        floating_data_t<T>   tol;
        rocsparse_int        m;
        rocsparse_int        nnz;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        const T*             csr_val;
        T*                   ilu0;
        rocsparse_index_base idx_base;
        size_t               buffer_size;
        void*                buffer;

        rocsparse_status call() const
        {
            return csritilu0_compute_ex_api<T>(handle,
                                               alg,
                                               option,
                                               nmaxiter,
                                               nfreeiter,
                                               tol,
                                               m,
                                               nnz,
                                               csr_row_ptr,
                                               csr_col_ind,
                                               csr_val,
                                               ilu0,
                                               idx_base,
                                               buffer_size,
                                               buffer);
        }
    };

    template <typename T>
    class Csritilu0ExBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        csritilu0_compute_ex_args<T> valid_csritilu0_compute_ex{};

        void SetUp() override
        {
            valid_csritilu0_compute_ex.handle      = local_handle;
            valid_csritilu0_compute_ex.alg         = rocsparse_itilu0_alg_default;
            valid_csritilu0_compute_ex.option      = safe_size;
            valid_csritilu0_compute_ex.nmaxiter    = fake_pointer<rocsparse_int*>();
            valid_csritilu0_compute_ex.nfreeiter   = safe_size;
            valid_csritilu0_compute_ex.tol         = static_cast<floating_data_t<T>>(1.0e-8);
            valid_csritilu0_compute_ex.m           = safe_size;
            valid_csritilu0_compute_ex.nnz         = safe_size;
            valid_csritilu0_compute_ex.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_compute_ex.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_compute_ex.csr_val     = fake_pointer<const T*>();
            valid_csritilu0_compute_ex.ilu0        = fake_pointer<T*>();
            valid_csritilu0_compute_ex.idx_base    = rocsparse_index_base_zero;
            valid_csritilu0_compute_ex.buffer_size = 1;
            valid_csritilu0_compute_ex.buffer      = fake_pointer();
        }

        // Every argument of rocsparse_Xcsritilu0_compute_ex, in API order.
        static std::vector<bad_arg_case<csritilu0_compute_ex_args<T>>> csritilu0_compute_ex_cases()
        {
            using args = csritilu0_compute_ex_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alg", 1, [](args& a) { a.alg = static_cast<rocsparse_itilu0_alg>(-1); }, rocsparse_status_invalid_value},
                {"options", 2, [](args& a) { a.option = -1; }, rocsparse_status_invalid_value},
                {"nmaxiter", 3, [](args& a) { a.nmaxiter = nullptr; }, rocsparse_status_invalid_pointer},
                {"nfreeiter", 4, [](args& a) { a.nfreeiter = -1; }, rocsparse_status_invalid_size},
                {"tol", 5, [](args& a) { a.tol = -1; }, rocsparse_status_invalid_value},
                {"m", 6, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 7, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"ptr", 8, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ind", 9, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"val", 10, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"ilu0", 11, [](args& a) { a.ilu0 = nullptr; }, rocsparse_status_invalid_pointer},
                {"base", 12, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"buffer", 14, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csritilu0ExBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csritilu0ExBadArg, csritilu0_compute_ex_invalid_argument)
    {
        for(const auto& c : TestFixture::csritilu0_compute_ex_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csritilu0_compute_ex_args<TypeParam> args = this->valid_csritilu0_compute_ex;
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

    REGISTER_TYPED_TEST_SUITE_P(Csritilu0ExBadArg, csritilu0_compute_ex_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csritilu0ExBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
