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
// Bad-argument unit tests of the COO matrix vector product:
//
//   rocsparse_Xcoomv
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_coomv.cpp, which was driven by the YAML integration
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
    rocsparse_status coomv_api(rocsparse_handle     handle,
                               rocsparse_operation  trans,
                               rocsparse_int        m,
                               rocsparse_int        n,
                               rocsparse_int        nnz,
                               const T*             alpha,
                               rocsparse_mat_descr  descr,
                               const T*             coo_val,
                               const rocsparse_int* coo_row_ind,
                               const rocsparse_int* coo_col_ind,
                               const T*             x,
                               const T*             beta,
                               T*                   y);

#define UT_COOMV_API(T, PFX)                                               \
    template <>                                                            \
    inline rocsparse_status coomv_api<T>(rocsparse_handle     handle,      \
                                         rocsparse_operation  trans,       \
                                         rocsparse_int        m,           \
                                         rocsparse_int        n,           \
                                         rocsparse_int        nnz,         \
                                         const T*             alpha,       \
                                         rocsparse_mat_descr  descr,       \
                                         const T*             coo_val,     \
                                         const rocsparse_int* coo_row_ind, \
                                         const rocsparse_int* coo_col_ind, \
                                         const T*             x,           \
                                         const T*             beta,        \
                                         T*                   y)           \
    {                                                                      \
        return rocsparse_##PFX##coomv(handle,                              \
                                      trans,                               \
                                      m,                                   \
                                      n,                                   \
                                      nnz,                                 \
                                      alpha,                               \
                                      descr,                               \
                                      coo_val,                             \
                                      coo_row_ind,                         \
                                      coo_col_ind,                         \
                                      x,                                   \
                                      beta,                                \
                                      y);                                  \
    }
    UT_COOMV_API(float, s)
    UT_COOMV_API(double, d)
    UT_COOMV_API(rocsparse_float_complex, c)
    UT_COOMV_API(rocsparse_double_complex, z)
#undef UT_COOMV_API

    // The arguments of rocsparse_Xcoomv, in API order.
    template <typename T>
    struct coomv_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        const T*             alpha;
        rocsparse_mat_descr  descr;
        const T*             coo_val;
        const rocsparse_int* coo_row_ind;
        const rocsparse_int* coo_col_ind;
        const T*             x;
        const T*             beta;
        T*                   y;

        rocsparse_status call() const
        {
            return coomv_api<T>(handle,
                                trans,
                                m,
                                n,
                                nnz,
                                alpha,
                                descr,
                                coo_val,
                                coo_row_ind,
                                coo_col_ind,
                                x,
                                beta,
                                y);
        }
    };

    template <typename T>
    class CoomvBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        coomv_args<T> valid_compute{};

        void SetUp() override
        {
            valid_compute.handle      = local_handle;
            valid_compute.trans       = rocsparse_operation_none;
            valid_compute.m           = safe_size;
            valid_compute.n           = safe_size;
            valid_compute.nnz         = safe_size;
            valid_compute.alpha       = &h_alpha;
            valid_compute.descr       = local_descr;
            valid_compute.coo_val     = fake_pointer<const T*>();
            valid_compute.coo_row_ind = fake_pointer<const rocsparse_int*>();
            valid_compute.coo_col_ind = fake_pointer<const rocsparse_int*>();
            valid_compute.x           = fake_pointer<const T*>();
            valid_compute.beta        = &h_beta;
            valid_compute.y           = fake_pointer<T*>();
        }

        // Every argument of rocsparse_Xcoomv, in API order.
        static std::vector<bad_arg_case<coomv_args<T>>> compute_cases()
        {
            using args = coomv_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans", 1, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 4, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"alpha_device_host", 5, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 6, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_val", 7, [](args& a) { a.coo_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_row_ind", 8, [](args& a) { a.coo_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_col_ind", 9, [](args& a) { a.coo_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"x", 10, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta_device_host", 11, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 12, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CoomvBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CoomvBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            coomv_args<TypeParam> args = this->valid_compute;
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
    TYPED_TEST_P(CoomvBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_compute.call(), rocsparse_status_not_implemented);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(CoomvBadArg,
                                compute_invalid_argument,
                                reject_unsupported_matrix_type);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CoomvBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
