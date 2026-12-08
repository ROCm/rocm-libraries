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
// Bad-argument unit tests of the coloring of a CSR matrix:
//
//   rocsparse_Xcsrcolor
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csrcolor.cpp, which was driven by the YAML integration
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
    rocsparse_status csrcolor_api(rocsparse_handle          handle,
                                  rocsparse_int             m,
                                  rocsparse_int             nnz,
                                  rocsparse_mat_descr       descr,
                                  const T*                  csr_val,
                                  const rocsparse_int*      csr_row_ptr,
                                  const rocsparse_int*      csr_col_ind,
                                  const floating_data_t<T>* fraction_to_color,
                                  rocsparse_int*            ncolors,
                                  rocsparse_int*            coloring,
                                  rocsparse_int*            reordering,
                                  rocsparse_mat_info        info);

#define UT_CSRCOLOR_API(T, PFX)                                                          \
    template <>                                                                          \
    inline rocsparse_status csrcolor_api<T>(rocsparse_handle          handle,            \
                                            rocsparse_int             m,                 \
                                            rocsparse_int             nnz,               \
                                            rocsparse_mat_descr       descr,             \
                                            const T*                  csr_val,           \
                                            const rocsparse_int*      csr_row_ptr,       \
                                            const rocsparse_int*      csr_col_ind,       \
                                            const floating_data_t<T>* fraction_to_color, \
                                            rocsparse_int*            ncolors,           \
                                            rocsparse_int*            coloring,          \
                                            rocsparse_int*            reordering,        \
                                            rocsparse_mat_info        info)              \
    {                                                                                    \
        return rocsparse_##PFX##csrcolor(handle,                                         \
                                         m,                                              \
                                         nnz,                                            \
                                         descr,                                          \
                                         csr_val,                                        \
                                         csr_row_ptr,                                    \
                                         csr_col_ind,                                    \
                                         fraction_to_color,                              \
                                         ncolors,                                        \
                                         coloring,                                       \
                                         reordering,                                     \
                                         info);                                          \
    }
    UT_CSRCOLOR_API(float, s)
    UT_CSRCOLOR_API(double, d)
    UT_CSRCOLOR_API(rocsparse_float_complex, c)
    UT_CSRCOLOR_API(rocsparse_double_complex, z)
#undef UT_CSRCOLOR_API

    // The arguments of rocsparse_Xcsrcolor, in API order.
    template <typename T>
    struct csrcolor_args
    {
        rocsparse_handle          handle;
        rocsparse_int             m;
        rocsparse_int             nnz;
        rocsparse_mat_descr       descr;
        const T*                  csr_val;
        const rocsparse_int*      csr_row_ptr;
        const rocsparse_int*      csr_col_ind;
        const floating_data_t<T>* fraction_to_color;
        rocsparse_int*            ncolors;
        rocsparse_int*            coloring;
        rocsparse_int*            reordering;
        rocsparse_mat_info        info;

        rocsparse_status call() const
        {
            return csrcolor_api<T>(handle,
                                   m,
                                   nnz,
                                   descr,
                                   csr_val,
                                   csr_row_ptr,
                                   csr_col_ind,
                                   fraction_to_color,
                                   ncolors,
                                   coloring,
                                   reordering,
                                   info);
        }
    };

    template <typename T>
    class CsrcolorBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;

        // Arguments that pass validation, one set per phase.
        csrcolor_args<T> valid_csrcolor{};

        void SetUp() override
        {
            valid_csrcolor.handle            = local_handle;
            valid_csrcolor.m                 = safe_size;
            valid_csrcolor.nnz               = safe_size;
            valid_csrcolor.descr             = local_descr;
            valid_csrcolor.csr_val           = fake_pointer<const T*>();
            valid_csrcolor.csr_row_ptr       = fake_pointer<const rocsparse_int*>();
            valid_csrcolor.csr_col_ind       = fake_pointer<const rocsparse_int*>();
            valid_csrcolor.fraction_to_color = fake_pointer<const floating_data_t<T>*>();
            valid_csrcolor.ncolors           = fake_pointer<rocsparse_int*>();
            valid_csrcolor.coloring          = fake_pointer<rocsparse_int*>();
            valid_csrcolor.reordering        = fake_pointer<rocsparse_int*>();
            valid_csrcolor.info              = local_info;
        }

        // Every argument of rocsparse_Xcsrcolor, in API order, except reordering: optional: the coloring is returned without the reordering when it is null.
        static std::vector<bad_arg_case<csrcolor_args<T>>> csrcolor_cases()
        {
            using args = csrcolor_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 2, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"descr", 3, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 4, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 5, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 6, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"fraction_to_color", 7, [](args& a) { a.fraction_to_color = nullptr; }, rocsparse_status_invalid_pointer},
                {"ncolors", 8, [](args& a) { a.ncolors = nullptr; }, rocsparse_status_invalid_pointer},
                {"coloring", 9, [](args& a) { a.coloring = nullptr; }, rocsparse_status_invalid_pointer},
                {"info", 11, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CsrcolorBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CsrcolorBadArg, csrcolor_invalid_argument)
    {
        for(const auto& c : TestFixture::csrcolor_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrcolor_args<TypeParam> args = this->valid_csrcolor;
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
    TYPED_TEST_P(CsrcolorBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_csrcolor.call(), rocsparse_status_not_implemented);
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(CsrcolorBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_csrcolor.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrcolorBadArg,
                                csrcolor_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrcolorBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
