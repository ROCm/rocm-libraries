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
// Bad-argument unit tests of the CSR matrix vector product with an analysis:
//
//   rocsparse_Xcsrmv_analysis, rocsparse_Xcsrmv
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csrmv_managed.cpp, which was driven by the YAML integration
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
    rocsparse_status csrmv_analysis_api(rocsparse_handle     handle,
                                        rocsparse_operation  trans,
                                        rocsparse_int        m,
                                        rocsparse_int        n,
                                        rocsparse_int        nnz,
                                        rocsparse_mat_descr  descr,
                                        const T*             csr_val,
                                        const rocsparse_int* csr_row_ptr,
                                        const rocsparse_int* csr_col_ind,
                                        rocsparse_mat_info   info);

    template <typename T>
    rocsparse_status csrmv_api(rocsparse_handle     handle,
                               rocsparse_operation  trans,
                               rocsparse_int        m,
                               rocsparse_int        n,
                               rocsparse_int        nnz,
                               const T*             alpha,
                               rocsparse_mat_descr  descr,
                               const T*             csr_val,
                               const rocsparse_int* csr_row_ptr,
                               const rocsparse_int* csr_col_ind,
                               rocsparse_mat_info   info,
                               const T*             x,
                               const T*             beta,
                               T*                   y);

#define UT_CSRMV_MANAGED_API(T, PFX)                                                   \
    template <>                                                                        \
    inline rocsparse_status csrmv_analysis_api<T>(rocsparse_handle     handle,         \
                                                  rocsparse_operation  trans,          \
                                                  rocsparse_int        m,              \
                                                  rocsparse_int        n,              \
                                                  rocsparse_int        nnz,            \
                                                  rocsparse_mat_descr  descr,          \
                                                  const T*             csr_val,        \
                                                  const rocsparse_int* csr_row_ptr,    \
                                                  const rocsparse_int* csr_col_ind,    \
                                                  rocsparse_mat_info   info)           \
    {                                                                                  \
        return rocsparse_##PFX##csrmv_analysis(                                        \
            handle, trans, m, n, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info); \
    }                                                                                  \
    template <>                                                                        \
    inline rocsparse_status csrmv_api<T>(rocsparse_handle     handle,                  \
                                         rocsparse_operation  trans,                   \
                                         rocsparse_int        m,                       \
                                         rocsparse_int        n,                       \
                                         rocsparse_int        nnz,                     \
                                         const T*             alpha,                   \
                                         rocsparse_mat_descr  descr,                   \
                                         const T*             csr_val,                 \
                                         const rocsparse_int* csr_row_ptr,             \
                                         const rocsparse_int* csr_col_ind,             \
                                         rocsparse_mat_info   info,                    \
                                         const T*             x,                       \
                                         const T*             beta,                    \
                                         T*                   y)                       \
    {                                                                                  \
        return rocsparse_##PFX##csrmv(handle,                                          \
                                      trans,                                           \
                                      m,                                               \
                                      n,                                               \
                                      nnz,                                             \
                                      alpha,                                           \
                                      descr,                                           \
                                      csr_val,                                         \
                                      csr_row_ptr,                                     \
                                      csr_col_ind,                                     \
                                      info,                                            \
                                      x,                                               \
                                      beta,                                            \
                                      y);                                              \
    }
    UT_CSRMV_MANAGED_API(float, s)
    UT_CSRMV_MANAGED_API(double, d)
    UT_CSRMV_MANAGED_API(rocsparse_float_complex, c)
    UT_CSRMV_MANAGED_API(rocsparse_double_complex, z)
#undef UT_CSRMV_MANAGED_API

    // The arguments of rocsparse_Xcsrmv_analysis, in API order.
    template <typename T>
    struct csrmv_analysis_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        rocsparse_mat_descr  descr;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_mat_info   info;

        rocsparse_status call() const
        {
            return csrmv_analysis_api<T>(
                handle, trans, m, n, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info);
        }
    };

    // The arguments of rocsparse_Xcsrmv, in API order.
    template <typename T>
    struct csrmv_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        const T*             alpha;
        rocsparse_mat_descr  descr;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_mat_info   info;
        const T*             x;
        const T*             beta;
        T*                   y;

        rocsparse_status call() const
        {
            return csrmv_api<T>(handle,
                                trans,
                                m,
                                n,
                                nnz,
                                alpha,
                                descr,
                                csr_val,
                                csr_row_ptr,
                                csr_col_ind,
                                info,
                                x,
                                beta,
                                y);
        }
    };

    template <typename T>
    class CsrmvManagedBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        csrmv_analysis_args<T> valid_csrmv_analysis{};
        csrmv_args<T>          valid_csrmv{};

        void SetUp() override
        {
            valid_csrmv_analysis.handle      = local_handle;
            valid_csrmv_analysis.trans       = rocsparse_operation_none;
            valid_csrmv_analysis.m           = safe_size;
            valid_csrmv_analysis.n           = safe_size;
            valid_csrmv_analysis.nnz         = safe_size;
            valid_csrmv_analysis.descr       = local_descr;
            valid_csrmv_analysis.csr_val     = fake_pointer<const T*>();
            valid_csrmv_analysis.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csrmv_analysis.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csrmv_analysis.info        = local_info;

            valid_csrmv.handle      = local_handle;
            valid_csrmv.trans       = rocsparse_operation_none;
            valid_csrmv.m           = safe_size;
            valid_csrmv.n           = safe_size;
            valid_csrmv.nnz         = safe_size;
            valid_csrmv.alpha       = &h_alpha;
            valid_csrmv.descr       = local_descr;
            valid_csrmv.csr_val     = fake_pointer<const T*>();
            valid_csrmv.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csrmv.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csrmv.info        = local_info;
            valid_csrmv.x           = fake_pointer<const T*>();
            valid_csrmv.beta        = &h_beta;
            valid_csrmv.y           = fake_pointer<T*>();
        }

        // Every argument of rocsparse_Xcsrmv_analysis, in API order.
        static std::vector<bad_arg_case<csrmv_analysis_args<T>>> csrmv_analysis_cases()
        {
            using args = csrmv_analysis_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans", 1, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 4, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"descr", 5, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 6, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 7, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 8, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"info", 9, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrmv, in API order, except info: optional: a null info is valid for the product, which then runs without an analysis.
        static std::vector<bad_arg_case<csrmv_args<T>>> csrmv_cases()
        {
            using args = csrmv_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans", 1, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 4, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"alpha_device_host", 5, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 6, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 7, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 8, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 9, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"x", 11, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta_device_host", 12, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 13, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CsrmvManagedBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CsrmvManagedBadArg, csrmv_analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::csrmv_analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrmv_analysis_args<TypeParam> args = this->valid_csrmv_analysis;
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

    TYPED_TEST_P(CsrmvManagedBadArg, csrmv_invalid_argument)
    {
        for(const auto& c : TestFixture::csrmv_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrmv_args<TypeParam> args = this->valid_csrmv;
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

    // The routine supports general, symmetric and triangular matrices only.
    TYPED_TEST_P(CsrmvManagedBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_hermitian};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_csrmv_analysis.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_csrmv.call(), rocsparse_status_not_implemented);
        }
    }

    // rocsparse_csrmv_clear needs a handle and an info.
    TYPED_TEST_P(CsrmvManagedBadArg, clear_invalid_argument)
    {
        ASSERT_EQ(rocsparse_csrmv_clear(nullptr, this->local_info),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_csrmv_clear(this->local_handle, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(CsrmvManagedBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_csrmv_analysis.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csrmv.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrmvManagedBadArg,
                                csrmv_analysis_invalid_argument,
                                csrmv_invalid_argument,
                                reject_unsupported_matrix_type,
                                clear_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrmvManagedBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
