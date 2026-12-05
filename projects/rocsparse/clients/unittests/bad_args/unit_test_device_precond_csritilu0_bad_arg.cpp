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
// Bad-argument unit tests of the iterative incomplete LU factorization of a CSR matrix:
//
//   rocsparse_csritilu0_buffer_size, rocsparse_csritilu0_preprocess, rocsparse_Xcsritilu0_compute
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csritilu0.cpp, which was driven by the YAML integration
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
    rocsparse_status csritilu0_compute_api(rocsparse_handle     handle,
                                           rocsparse_itilu0_alg alg,
                                           rocsparse_int        option,
                                           rocsparse_int*       nmaxiter,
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

#define UT_CSRITILU0_API(T, PFX)                                                       \
    template <>                                                                        \
    inline rocsparse_status csritilu0_compute_api<T>(rocsparse_handle     handle,      \
                                                     rocsparse_itilu0_alg alg,         \
                                                     rocsparse_int        option,      \
                                                     rocsparse_int * nmaxiter,         \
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
    {                                                                                  \
        return rocsparse_##PFX##csritilu0_compute(handle,                              \
                                                  alg,                                 \
                                                  option,                              \
                                                  nmaxiter,                            \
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
    UT_CSRITILU0_API(float, s)
    UT_CSRITILU0_API(double, d)
    UT_CSRITILU0_API(rocsparse_float_complex, c)
    UT_CSRITILU0_API(rocsparse_double_complex, z)
#undef UT_CSRITILU0_API

    // The arguments of rocsparse_csritilu0_buffer_size, in API order.
    struct csritilu0_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_itilu0_alg alg;
        rocsparse_int        option;
        rocsparse_int        nmaxiter;
        rocsparse_int        m;
        rocsparse_int        nnz;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_index_base idx_base;
        rocsparse_datatype   datatype;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return rocsparse_csritilu0_buffer_size(handle,
                                                   alg,
                                                   option,
                                                   nmaxiter,
                                                   m,
                                                   nnz,
                                                   csr_row_ptr,
                                                   csr_col_ind,
                                                   idx_base,
                                                   datatype,
                                                   buffer_size);
        }
    };

    // The arguments of rocsparse_csritilu0_preprocess, in API order.
    struct csritilu0_preprocess_args
    {
        rocsparse_handle     handle;
        rocsparse_itilu0_alg alg;
        rocsparse_int        option;
        rocsparse_int        nmaxiter;
        rocsparse_int        m;
        rocsparse_int        nnz;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_index_base idx_base;
        rocsparse_datatype   datatype;
        size_t               buffer_size;
        void*                buffer;

        rocsparse_status call() const
        {
            return rocsparse_csritilu0_preprocess(handle,
                                                  alg,
                                                  option,
                                                  nmaxiter,
                                                  m,
                                                  nnz,
                                                  csr_row_ptr,
                                                  csr_col_ind,
                                                  idx_base,
                                                  datatype,
                                                  buffer_size,
                                                  buffer);
        }
    };

    // The arguments of rocsparse_Xcsritilu0_compute, in API order.
    template <typename T>
    struct csritilu0_compute_args
    {
        rocsparse_handle     handle;
        rocsparse_itilu0_alg alg;
        rocsparse_int        option;
        rocsparse_int*       nmaxiter;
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
            return csritilu0_compute_api<T>(handle,
                                            alg,
                                            option,
                                            nmaxiter,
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
    class Csritilu0BadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        csritilu0_buffer_size_args valid_csritilu0_buffer_size{};
        csritilu0_preprocess_args  valid_csritilu0_preprocess{};
        csritilu0_compute_args<T>  valid_csritilu0_compute{};

        void SetUp() override
        {
            valid_csritilu0_buffer_size.handle      = local_handle;
            valid_csritilu0_buffer_size.alg         = rocsparse_itilu0_alg_default;
            valid_csritilu0_buffer_size.option      = safe_size;
            valid_csritilu0_buffer_size.nmaxiter    = safe_size;
            valid_csritilu0_buffer_size.m           = safe_size;
            valid_csritilu0_buffer_size.nnz         = safe_size;
            valid_csritilu0_buffer_size.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_buffer_size.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_buffer_size.idx_base    = rocsparse_index_base_zero;
            valid_csritilu0_buffer_size.datatype    = rocsparse_datatype_f32_r;
            valid_csritilu0_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_csritilu0_preprocess.handle      = local_handle;
            valid_csritilu0_preprocess.alg         = rocsparse_itilu0_alg_default;
            valid_csritilu0_preprocess.option      = safe_size;
            valid_csritilu0_preprocess.nmaxiter    = safe_size;
            valid_csritilu0_preprocess.m           = safe_size;
            valid_csritilu0_preprocess.nnz         = safe_size;
            valid_csritilu0_preprocess.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_preprocess.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_preprocess.idx_base    = rocsparse_index_base_zero;
            valid_csritilu0_preprocess.datatype    = rocsparse_datatype_f32_r;
            valid_csritilu0_preprocess.buffer_size = 1;
            valid_csritilu0_preprocess.buffer      = fake_pointer();

            valid_csritilu0_compute.handle      = local_handle;
            valid_csritilu0_compute.alg         = rocsparse_itilu0_alg_default;
            valid_csritilu0_compute.option      = safe_size;
            valid_csritilu0_compute.nmaxiter    = fake_pointer<rocsparse_int*>();
            valid_csritilu0_compute.tol         = static_cast<floating_data_t<T>>(1.0e-8);
            valid_csritilu0_compute.m           = safe_size;
            valid_csritilu0_compute.nnz         = safe_size;
            valid_csritilu0_compute.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_compute.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csritilu0_compute.csr_val     = fake_pointer<const T*>();
            valid_csritilu0_compute.ilu0        = fake_pointer<T*>();
            valid_csritilu0_compute.idx_base    = rocsparse_index_base_zero;
            valid_csritilu0_compute.buffer_size = 1;
            valid_csritilu0_compute.buffer      = fake_pointer();
        }

        // Every argument of rocsparse_csritilu0_buffer_size, in API order.
        static std::vector<bad_arg_case<csritilu0_buffer_size_args>> csritilu0_buffer_size_cases()
        {
            using args = csritilu0_buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alg", 1, [](args& a) { a.alg = static_cast<rocsparse_itilu0_alg>(-1); }, rocsparse_status_invalid_value},
                {"options", 2, [](args& a) { a.option = -1; }, rocsparse_status_invalid_value},
                {"nmaxiter", 3, [](args& a) { a.nmaxiter = -1; }, rocsparse_status_invalid_value},
                {"m", 4, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 5, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"ptr", 6, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ind", 7, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"base", 8, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"datatype", 9, [](args& a) { a.datatype = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 10, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csritilu0_preprocess, in API order.
        static std::vector<bad_arg_case<csritilu0_preprocess_args>> csritilu0_preprocess_cases()
        {
            using args = csritilu0_preprocess_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alg", 1, [](args& a) { a.alg = static_cast<rocsparse_itilu0_alg>(-1); }, rocsparse_status_invalid_value},
                {"options", 2, [](args& a) { a.option = -1; }, rocsparse_status_invalid_value},
                {"nmaxiter", 3, [](args& a) { a.nmaxiter = -1; }, rocsparse_status_invalid_value},
                {"m", 4, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 5, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"ptr", 6, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ind", 7, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"base", 8, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"datatype", 9, [](args& a) { a.datatype = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"buffer", 11, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsritilu0_compute, in API order.
        static std::vector<bad_arg_case<csritilu0_compute_args<T>>> csritilu0_compute_cases()
        {
            using args = csritilu0_compute_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alg", 1, [](args& a) { a.alg = static_cast<rocsparse_itilu0_alg>(-1); }, rocsparse_status_invalid_value},
                {"options", 2, [](args& a) { a.option = -1; }, rocsparse_status_invalid_value},
                {"nmaxiter", 3, [](args& a) { a.nmaxiter = nullptr; }, rocsparse_status_invalid_pointer},
                {"tol", 4, [](args& a) { a.tol = -1; }, rocsparse_status_invalid_value},
                {"m", 5, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 6, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"ptr", 7, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ind", 8, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"val", 9, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"ilu0", 10, [](args& a) { a.ilu0 = nullptr; }, rocsparse_status_invalid_pointer},
                {"base", 11, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"buffer", 13, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csritilu0BadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csritilu0BadArg, csritilu0_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::csritilu0_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csritilu0_buffer_size_args args = this->valid_csritilu0_buffer_size;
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

    TYPED_TEST_P(Csritilu0BadArg, csritilu0_preprocess_invalid_argument)
    {
        for(const auto& c : TestFixture::csritilu0_preprocess_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csritilu0_preprocess_args args = this->valid_csritilu0_preprocess;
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

    TYPED_TEST_P(Csritilu0BadArg, csritilu0_compute_invalid_argument)
    {
        for(const auto& c : TestFixture::csritilu0_compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csritilu0_compute_args<TypeParam> args = this->valid_csritilu0_compute;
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

    REGISTER_TYPED_TEST_SUITE_P(Csritilu0BadArg,
                                csritilu0_buffer_size_invalid_argument,
                                csritilu0_preprocess_invalid_argument,
                                csritilu0_compute_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csritilu0BadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
