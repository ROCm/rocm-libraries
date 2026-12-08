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
// Bad-argument unit tests of the legacy CSR matrix vector product:
//
//   rocsparse_Xcsrmv_analysis, rocsparse_Xcsrmv and rocsparse_csrmv_clear
//
// for the four precisions (s, d, c, z). They replace the bad-argument part of
// clients/testings/testing_csrmv.cpp, which was driven by the YAML integration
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

#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
#define UT_CSRMV_API(T, PFX)                                                           \
    inline rocsparse_status csrmv_analysis_api(rocsparse_handle          handle,       \
                                               rocsparse_operation       trans,        \
                                               rocsparse_int             m,            \
                                               rocsparse_int             n,            \
                                               rocsparse_int             nnz,          \
                                               const rocsparse_mat_descr descr,        \
                                               const T*                  csr_val,      \
                                               const rocsparse_int*      csr_row_ptr,  \
                                               const rocsparse_int*      csr_col_ind,  \
                                               rocsparse_mat_info        info)         \
    {                                                                                  \
        return rocsparse_##PFX##csrmv_analysis(                                        \
            handle, trans, m, n, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info); \
    }                                                                                  \
    inline rocsparse_status csrmv_api(rocsparse_handle          handle,                \
                                      rocsparse_operation       trans,                 \
                                      rocsparse_int             m,                     \
                                      rocsparse_int             n,                     \
                                      rocsparse_int             nnz,                   \
                                      const T*                  alpha,                 \
                                      const rocsparse_mat_descr descr,                 \
                                      const T*                  csr_val,               \
                                      const rocsparse_int*      csr_row_ptr,           \
                                      const rocsparse_int*      csr_col_ind,           \
                                      rocsparse_mat_info        info,                  \
                                      const T*                  x,                     \
                                      const T*                  beta,                  \
                                      T*                        y)                     \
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

    UT_CSRMV_API(float, s)
    UT_CSRMV_API(double, d)
    UT_CSRMV_API(rocsparse_float_complex, c)
    UT_CSRMV_API(rocsparse_double_complex, z)
#undef UT_CSRMV_API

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
            return csrmv_analysis_api(
                handle, trans, m, n, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info);
        }
    };

    // The arguments of rocsparse_Xcsrmv, in API order.
    template <typename T>
    struct csrmv_compute_args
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
            return csrmv_api(handle,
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

    // One corrupted argument of a phase (`Args` is that phase's argument struct), the
    // status it must produce, and the argument the library must blame for it.
    template <typename Args>
    struct bad_arg_case
    {
        // Name of the argument as the library spells it (not always the name of the
        // member of `Args`, e.g. the library calls alpha "alpha_device_host").
        const char*                name;
        int                        index; // 0 based
        std::function<void(Args&)> corrupt;
        rocsparse_status           expected;
    };

    // Names of the precisions in the test names: CsrmvBadArg/s, /d, /c, /z.
    struct precision_name
    {
        template <typename T>
        static std::string GetName(int)
        {
            if(std::is_same<T, float>{})
                return "s";
            if(std::is_same<T, double>{})
                return "d";
            if(std::is_same<T, rocsparse_float_complex>{})
                return "c";
            return "z";
        }
    };

    template <typename T>
    class CsrmvBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;

        T h_alpha = static_cast<T>(1);
        T h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        csrmv_analysis_args<T> valid_analysis{};
        csrmv_compute_args<T>  valid_compute{};

        void SetUp() override
        {
            valid_analysis.handle      = local_handle;
            valid_analysis.trans       = rocsparse_operation_none;
            valid_analysis.m           = safe_size;
            valid_analysis.n           = safe_size;
            valid_analysis.nnz         = safe_size;
            valid_analysis.descr       = local_descr;
            valid_analysis.csr_val     = fake_pointer<const T*>();
            valid_analysis.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_analysis.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_analysis.info        = local_info;

            valid_compute.handle      = local_handle;
            valid_compute.trans       = rocsparse_operation_none;
            valid_compute.m           = safe_size;
            valid_compute.n           = safe_size;
            valid_compute.nnz         = safe_size;
            valid_compute.alpha       = &h_alpha;
            valid_compute.descr       = local_descr;
            valid_compute.csr_val     = fake_pointer<const T*>();
            valid_compute.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_compute.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_compute.info        = local_info;
            valid_compute.x           = fake_pointer<const T*>();
            valid_compute.beta        = &h_beta;
            valid_compute.y           = fake_pointer<T*>();
        }

        // Every argument of rocsparse_Xcsrmv_analysis, in API order.
        static std::vector<bad_arg_case<csrmv_analysis_args<T>>> analysis_cases()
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
                // The analysis requires a mat_info to store its result in.
                {"info", 9, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrmv, in API order, except info: a null info
        // is valid for the product, which then runs the row split algorithm.
        static std::vector<bad_arg_case<csrmv_compute_args<T>>> compute_cases()
        {
            using args = csrmv_compute_args<T>;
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

    using precisions
        = ::testing::Types<float, double, rocsparse_float_complex, rocsparse_double_complex>;
    TYPED_TEST_SUITE_P(CsrmvBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CsrmvBadArg, analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrmv_analysis_args<TypeParam> args = this->valid_analysis;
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

    TYPED_TEST_P(CsrmvBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrmv_compute_args<TypeParam> args = this->valid_compute;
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

    TYPED_TEST_P(CsrmvBadArg, clear_invalid_argument)
    {
        ASSERT_EQ(rocsparse_csrmv_clear(nullptr, this->local_info),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_csrmv_clear(this->local_handle, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // ----- unsupported matrix types and storage ---------------------------------
    // csrmv supports general, symmetric and triangular matrices. Hermitian is the
    // only other matrix type.
    TYPED_TEST_P(CsrmvBadArg, analysis_and_compute_reject_unsupported_matrix_type)
    {
        ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, rocsparse_matrix_type_hermitian),
                  rocsparse_status_success);
        ASSERT_EQ(this->valid_analysis.call(), rocsparse_status_not_implemented);
        ASSERT_EQ(this->valid_compute.call(), rocsparse_status_not_implemented);
    }

    TYPED_TEST_P(CsrmvBadArg, analysis_and_compute_require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_analysis.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_compute.call(), rocsparse_status_requires_sorted_storage);
    }

    // ----- symmetric and triangular matrices must be square --------------------
    // The library blames the descriptor (argument 5 of the analysis, 6 of the product).
    TYPED_TEST_P(CsrmvBadArg, analysis_and_compute_require_square_symmetric_or_triangular)
    {
        const rocsparse_matrix_type types[]
            = {rocsparse_matrix_type_symmetric, rocsparse_matrix_type_triangular};
        // Both ways of being rectangular: more rows than columns, and the reverse.
        const rocsparse_int size_a     = TestFixture::safe_size;
        const rocsparse_int size_b     = TestFixture::safe_size - 1;
        const rocsparse_int sizes[][2] = {{size_a, size_b}, {size_b, size_a}};

        for(const rocsparse_matrix_type type : types)
        {
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);

            for(const auto& size : sizes)
            {
                SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type)
                                                  << ", m = " << size[0] << ", n = " << size[1]);
                {
                    csrmv_analysis_args<TypeParam> args = this->valid_analysis;
                    args.m                              = size[0];
                    args.n                              = size[1];
                    bad_arg_ut::bad_arg_recorder recorder;
                    const rocsparse_status       status = args.call();
                    ASSERT_EQ(status, rocsparse_status_invalid_size)
                        << "analysis returned " << rocsparse_get_status_name(status);
                    ASSERT_EQ(recorder.name(), "descr");
                    ASSERT_EQ(recorder.index(), 5);
                }

                // The shape does not depend on whether the matrix is transposed.
                for(const rocsparse_operation trans :
                    {rocsparse_operation_none, rocsparse_operation_transpose})
                {
                    csrmv_compute_args<TypeParam> args = this->valid_compute;
                    args.trans                         = trans;
                    args.m                             = size[0];
                    args.n                             = size[1];
                    bad_arg_ut::bad_arg_recorder recorder;
                    const rocsparse_status       status = args.call();
                    ASSERT_EQ(status, rocsparse_status_invalid_size)
                        << "product returned " << rocsparse_get_status_name(status)
                        << " for trans = " << static_cast<int>(trans);
                    ASSERT_EQ(recorder.name(), "descr");
                    ASSERT_EQ(recorder.index(), 6);
                }
            }
        }
    }

    // ----- the sizes of x and y depend on the operation -------------------------
    // x has n entries and y has m entries, except when the matrix is transposed,
    // where it is the reverse. The matrices below are empty on one side (m or n is
    // 0) so that the two sizes differ: an array that is null is an error only when
    // its size for the requested operation is not 0.
    //
    // The calls that are accepted reach the quick return (m or n is 0). beta is 1, so
    // the quick return leaves y alone and y can stay a fake address, as can every
    // other pointer. Calls that are rejected never touch memory either.
    TYPED_TEST_P(CsrmvBadArg, compute_x_size_follows_operation)
    {
        const rocsparse_int safe_rows = TestFixture::safe_size;

        // Not transposed: x has n = 0 entries, so a null x is accepted.
        {
            csrmv_compute_args<TypeParam> args = this->valid_compute;
            args.trans                         = rocsparse_operation_none;
            args.m                             = safe_rows;
            args.n                             = 0;
            args.nnz                           = 0;
            args.x                             = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_success)
                << "x was required although it has n = 0 entries";
        }

        // Transposed: x has m = safe_rows entries, so a null x is rejected.
        {
            csrmv_compute_args<TypeParam> args = this->valid_compute;
            args.trans                         = rocsparse_operation_transpose;
            args.m                             = safe_rows;
            args.n                             = 0;
            args.nnz                           = 0;
            args.x                             = nullptr;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_pointer)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "x");
            ASSERT_EQ(recorder.index(), 11);
        }
    }

    // The mirror image of the x test: y has m entries, or n entries when the matrix is
    // transposed. With m = 0 and n = safe_rows the two sizes are 0 and safe_rows. A
    // swapped size, or one that ignores the operation, fails one of the two calls.
    TYPED_TEST_P(CsrmvBadArg, compute_y_size_follows_operation)
    {
        const rocsparse_int safe_columns = TestFixture::safe_size;

        // Not transposed: y has m = 0 entries, so a null y is accepted.
        {
            csrmv_compute_args<TypeParam> args = this->valid_compute;
            args.trans                         = rocsparse_operation_none;
            args.m                             = 0;
            args.n                             = safe_columns;
            args.nnz                           = 0;
            args.y                             = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_success)
                << "y was required although it has m = 0 entries";
        }

        // Transposed: y has n = safe_columns entries, so a null y is rejected.
        {
            csrmv_compute_args<TypeParam> args = this->valid_compute;
            args.trans                         = rocsparse_operation_transpose;
            args.m                             = 0;
            args.n                             = safe_columns;
            args.nnz                           = 0;
            args.y                             = nullptr;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_pointer)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "y");
            ASSERT_EQ(recorder.index(), 13);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrmvBadArg,
                                analysis_invalid_argument,
                                compute_invalid_argument,
                                clear_invalid_argument,
                                analysis_and_compute_reject_unsupported_matrix_type,
                                analysis_and_compute_require_sorted_storage,
                                analysis_and_compute_require_square_symmetric_or_triangular,
                                compute_x_size_follows_operation,
                                compute_y_size_follows_operation);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin, CsrmvBadArg, precisions, precision_name);
}
