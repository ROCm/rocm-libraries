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
// Bad-argument unit tests of the ELL matrix vector product:
//
//   rocsparse_Xellmv
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_ellmv.cpp, which was driven by the YAML integration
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
    rocsparse_status ellmv_api(rocsparse_handle     handle,
                               rocsparse_operation  trans,
                               rocsparse_int        m,
                               rocsparse_int        n,
                               const T*             alpha,
                               rocsparse_mat_descr  descr,
                               const T*             ell_val,
                               const rocsparse_int* ell_col_ind,
                               rocsparse_int        ell_width,
                               const T*             x,
                               const T*             beta,
                               T*                   y);

#define UT_ELLMV_API(T, PFX)                                                                 \
    template <>                                                                              \
    inline rocsparse_status ellmv_api<T>(rocsparse_handle     handle,                        \
                                         rocsparse_operation  trans,                         \
                                         rocsparse_int        m,                             \
                                         rocsparse_int        n,                             \
                                         const T*             alpha,                         \
                                         rocsparse_mat_descr  descr,                         \
                                         const T*             ell_val,                       \
                                         const rocsparse_int* ell_col_ind,                   \
                                         rocsparse_int        ell_width,                     \
                                         const T*             x,                             \
                                         const T*             beta,                          \
                                         T*                   y)                             \
    {                                                                                        \
        return rocsparse_##PFX##ellmv(                                                       \
            handle, trans, m, n, alpha, descr, ell_val, ell_col_ind, ell_width, x, beta, y); \
    }
    UT_ELLMV_API(float, s)
    UT_ELLMV_API(double, d)
    UT_ELLMV_API(rocsparse_float_complex, c)
    UT_ELLMV_API(rocsparse_double_complex, z)
#undef UT_ELLMV_API

    // The arguments of rocsparse_Xellmv, in API order.
    template <typename T>
    struct ellmv_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans;
        rocsparse_int        m;
        rocsparse_int        n;
        const T*             alpha;
        rocsparse_mat_descr  descr;
        const T*             ell_val;
        const rocsparse_int* ell_col_ind;
        rocsparse_int        ell_width;
        const T*             x;
        const T*             beta;
        T*                   y;

        rocsparse_status call() const
        {
            return ellmv_api<T>(
                handle, trans, m, n, alpha, descr, ell_val, ell_col_ind, ell_width, x, beta, y);
        }
    };

    template <typename T>
    class EllmvBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        ellmv_args<T> valid_compute{};

        void SetUp() override
        {
            valid_compute.handle      = local_handle;
            valid_compute.trans       = rocsparse_operation_none;
            valid_compute.m           = safe_size;
            valid_compute.n           = safe_size;
            valid_compute.alpha       = &h_alpha;
            valid_compute.descr       = local_descr;
            valid_compute.ell_val     = fake_pointer<const T*>();
            valid_compute.ell_col_ind = fake_pointer<const rocsparse_int*>();
            valid_compute.ell_width   = safe_size;
            valid_compute.x           = fake_pointer<const T*>();
            valid_compute.beta        = &h_beta;
            valid_compute.y           = fake_pointer<T*>();
        }

        // Every argument of rocsparse_Xellmv, in API order.
        static std::vector<bad_arg_case<ellmv_args<T>>> compute_cases()
        {
            using args = ellmv_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans", 1, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"alpha_device_host", 4, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 5, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_val", 6, [](args& a) { a.ell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_col_ind", 7, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_width", 8, [](args& a) { a.ell_width = -1; }, rocsparse_status_invalid_size},
                {"x", 9, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta_device_host", 10, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 11, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(EllmvBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(EllmvBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            ellmv_args<TypeParam> args = this->valid_compute;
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
    TYPED_TEST_P(EllmvBadArg, reject_unsupported_matrix_type)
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

    // The matrix must be stored sorted.
    TYPED_TEST_P(EllmvBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_compute.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(EllmvBadArg,
                                compute_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   EllmvBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
