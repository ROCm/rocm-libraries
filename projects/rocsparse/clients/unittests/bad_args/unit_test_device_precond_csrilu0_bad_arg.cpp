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
// Bad-argument unit tests of the incomplete LU factorization of a CSR matrix:
//
//   rocsparse_Xcsrilu0_buffer_size, rocsparse_Xcsrilu0_analysis, rocsparse_Xcsrilu0
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csrilu0.cpp, which was driven by the YAML integration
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

#include "../../include/rocsparse.hpp"
#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status csrilu0_buffer_size_api(rocsparse_handle     handle,
                                             rocsparse_int        m,
                                             rocsparse_int        nnz,
                                             rocsparse_mat_descr  descr,
                                             const T*             csr_val,
                                             const rocsparse_int* csr_row_ptr,
                                             const rocsparse_int* csr_col_ind,
                                             rocsparse_mat_info   info,
                                             size_t*              buffer_size);

    template <typename T>
    rocsparse_status csrilu0_analysis_api(rocsparse_handle          handle,
                                          rocsparse_int             m,
                                          rocsparse_int             nnz,
                                          rocsparse_mat_descr       descr,
                                          const T*                  csr_val,
                                          const rocsparse_int*      csr_row_ptr,
                                          const rocsparse_int*      csr_col_ind,
                                          rocsparse_mat_info        info,
                                          rocsparse_analysis_policy analysis,
                                          rocsparse_solve_policy    solve,
                                          void*                     temp_buffer);

    template <typename T>
    rocsparse_status csrilu0_api(rocsparse_handle       handle,
                                 rocsparse_int          m,
                                 rocsparse_int          nnz,
                                 rocsparse_mat_descr    descr,
                                 T*                     csr_val,
                                 const rocsparse_int*   csr_row_ptr,
                                 const rocsparse_int*   csr_col_ind,
                                 rocsparse_mat_info     info,
                                 rocsparse_solve_policy policy,
                                 void*                  temp_buffer);

#define UT_CSRILU0_API(T, PFX)                                                                    \
    template <>                                                                                   \
    inline rocsparse_status csrilu0_buffer_size_api<T>(rocsparse_handle     handle,               \
                                                       rocsparse_int        m,                    \
                                                       rocsparse_int        nnz,                  \
                                                       rocsparse_mat_descr  descr,                \
                                                       const T*             csr_val,              \
                                                       const rocsparse_int* csr_row_ptr,          \
                                                       const rocsparse_int* csr_col_ind,          \
                                                       rocsparse_mat_info   info,                 \
                                                       size_t*              buffer_size)          \
    {                                                                                             \
        return rocsparse_##PFX##csrilu0_buffer_size(                                              \
            handle, m, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info, buffer_size);         \
    }                                                                                             \
    template <>                                                                                   \
    inline rocsparse_status csrilu0_analysis_api<T>(rocsparse_handle          handle,             \
                                                    rocsparse_int             m,                  \
                                                    rocsparse_int             nnz,                \
                                                    rocsparse_mat_descr       descr,              \
                                                    const T*                  csr_val,            \
                                                    const rocsparse_int*      csr_row_ptr,        \
                                                    const rocsparse_int*      csr_col_ind,        \
                                                    rocsparse_mat_info        info,               \
                                                    rocsparse_analysis_policy analysis,           \
                                                    rocsparse_solve_policy    solve,              \
                                                    void*                     temp_buffer)        \
    {                                                                                             \
        return rocsparse_##PFX##csrilu0_analysis(handle,                                          \
                                                 m,                                               \
                                                 nnz,                                             \
                                                 descr,                                           \
                                                 csr_val,                                         \
                                                 csr_row_ptr,                                     \
                                                 csr_col_ind,                                     \
                                                 info,                                            \
                                                 analysis,                                        \
                                                 solve,                                           \
                                                 temp_buffer);                                    \
    }                                                                                             \
    template <>                                                                                   \
    inline rocsparse_status csrilu0_api<T>(rocsparse_handle    handle,                            \
                                           rocsparse_int       m,                                 \
                                           rocsparse_int       nnz,                               \
                                           rocsparse_mat_descr descr,                             \
                                           T * csr_val,                                           \
                                           const rocsparse_int*   csr_row_ptr,                    \
                                           const rocsparse_int*   csr_col_ind,                    \
                                           rocsparse_mat_info     info,                           \
                                           rocsparse_solve_policy policy,                         \
                                           void*                  temp_buffer)                    \
    {                                                                                             \
        return rocsparse_##PFX##csrilu0(                                                          \
            handle, m, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info, policy, temp_buffer); \
    }
    UT_CSRILU0_API(float, s)
    UT_CSRILU0_API(double, d)
    UT_CSRILU0_API(rocsparse_float_complex, c)
    UT_CSRILU0_API(rocsparse_double_complex, z)
#undef UT_CSRILU0_API

    // The arguments of rocsparse_Xcsrilu0_buffer_size, in API order.
    template <typename T>
    struct csrilu0_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        nnz;
        rocsparse_mat_descr  descr;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_mat_info   info;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return csrilu0_buffer_size_api<T>(
                handle, m, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info, buffer_size);
        }
    };

    // The arguments of rocsparse_Xcsrilu0_analysis, in API order.
    template <typename T>
    struct csrilu0_analysis_args
    {
        rocsparse_handle          handle;
        rocsparse_int             m;
        rocsparse_int             nnz;
        rocsparse_mat_descr       descr;
        const T*                  csr_val;
        const rocsparse_int*      csr_row_ptr;
        const rocsparse_int*      csr_col_ind;
        rocsparse_mat_info        info;
        rocsparse_analysis_policy analysis;
        rocsparse_solve_policy    solve;
        void*                     temp_buffer;

        rocsparse_status call() const
        {
            return csrilu0_analysis_api<T>(handle,
                                           m,
                                           nnz,
                                           descr,
                                           csr_val,
                                           csr_row_ptr,
                                           csr_col_ind,
                                           info,
                                           analysis,
                                           solve,
                                           temp_buffer);
        }
    };

    // The arguments of rocsparse_Xcsrilu0, in API order.
    template <typename T>
    struct csrilu0_args
    {
        rocsparse_handle       handle;
        rocsparse_int          m;
        rocsparse_int          nnz;
        rocsparse_mat_descr    descr;
        T*                     csr_val;
        const rocsparse_int*   csr_row_ptr;
        const rocsparse_int*   csr_col_ind;
        rocsparse_mat_info     info;
        rocsparse_solve_policy policy;
        void*                  temp_buffer;

        rocsparse_status call() const
        {
            return csrilu0_api<T>(handle,
                                  m,
                                  nnz,
                                  descr,
                                  csr_val,
                                  csr_row_ptr,
                                  csr_col_ind,
                                  info,
                                  policy,
                                  temp_buffer);
        }
    };

    template <typename T>
    class Csrilu0BadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;

        // Arguments that pass validation, one set per phase.
        csrilu0_buffer_size_args<T> valid_csrilu0_buffer_size{};
        csrilu0_analysis_args<T>    valid_csrilu0_analysis{};
        csrilu0_args<T>             valid_csrilu0{};

        void SetUp() override
        {
            valid_csrilu0_buffer_size.handle      = local_handle;
            valid_csrilu0_buffer_size.m           = safe_size;
            valid_csrilu0_buffer_size.nnz         = safe_size;
            valid_csrilu0_buffer_size.descr       = local_descr;
            valid_csrilu0_buffer_size.csr_val     = fake_pointer<const T*>();
            valid_csrilu0_buffer_size.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csrilu0_buffer_size.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csrilu0_buffer_size.info        = local_info;
            valid_csrilu0_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_csrilu0_analysis.handle      = local_handle;
            valid_csrilu0_analysis.m           = safe_size;
            valid_csrilu0_analysis.nnz         = safe_size;
            valid_csrilu0_analysis.descr       = local_descr;
            valid_csrilu0_analysis.csr_val     = fake_pointer<const T*>();
            valid_csrilu0_analysis.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csrilu0_analysis.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csrilu0_analysis.info        = local_info;
            valid_csrilu0_analysis.analysis    = rocsparse_analysis_policy_reuse;
            valid_csrilu0_analysis.solve       = rocsparse_solve_policy_auto;
            valid_csrilu0_analysis.temp_buffer = fake_pointer();

            valid_csrilu0.handle      = local_handle;
            valid_csrilu0.m           = safe_size;
            valid_csrilu0.nnz         = safe_size;
            valid_csrilu0.descr       = local_descr;
            valid_csrilu0.csr_val     = fake_pointer<T*>();
            valid_csrilu0.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csrilu0.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csrilu0.info        = local_info;
            valid_csrilu0.policy      = rocsparse_solve_policy_auto;
            valid_csrilu0.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_Xcsrilu0_buffer_size, in API order.
        static std::vector<bad_arg_case<csrilu0_buffer_size_args<T>>> csrilu0_buffer_size_cases()
        {
            using args = csrilu0_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 2, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"descr", 3, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 4, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 5, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 6, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"info", 7, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 8, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrilu0_analysis, in API order.
        static std::vector<bad_arg_case<csrilu0_analysis_args<T>>> csrilu0_analysis_cases()
        {
            using args = csrilu0_analysis_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 2, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"descr", 3, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 4, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 5, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 6, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"info", 7, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"analysis", 8, [](args& a) { a.analysis = static_cast<rocsparse_analysis_policy>(-1); }, rocsparse_status_invalid_value},
                {"solve", 9, [](args& a) { a.solve = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 10, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrilu0, in API order.
        static std::vector<bad_arg_case<csrilu0_args<T>>> csrilu0_cases()
        {
            using args = csrilu0_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nnz", 2, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"descr", 3, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 4, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 5, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 6, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"info", 7, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"policy", 8, [](args& a) { a.policy = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 9, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csrilu0BadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csrilu0BadArg, csrilu0_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::csrilu0_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrilu0_buffer_size_args<TypeParam> args = this->valid_csrilu0_buffer_size;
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

    TYPED_TEST_P(Csrilu0BadArg, csrilu0_analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::csrilu0_analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrilu0_analysis_args<TypeParam> args = this->valid_csrilu0_analysis;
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

    TYPED_TEST_P(Csrilu0BadArg, csrilu0_invalid_argument)
    {
        for(const auto& c : TestFixture::csrilu0_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrilu0_args<TypeParam> args = this->valid_csrilu0;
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
    TYPED_TEST_P(Csrilu0BadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_csrilu0_buffer_size.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_csrilu0_analysis.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_csrilu0.call(), rocsparse_status_not_implemented);
        }
    }

    // rocsparse_csrilu0_zero_pivot needs a handle, an info and a position.
    TYPED_TEST_P(Csrilu0BadArg, zero_pivot_invalid_argument)
    {
        rocsparse_int position;
        ASSERT_EQ(rocsparse_csrilu0_zero_pivot(nullptr, this->local_info, &position),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_csrilu0_zero_pivot(this->local_handle, nullptr, &position),
                  rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_csrilu0_zero_pivot(this->local_handle, this->local_info, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // rocsparse_csrilu0_singular_pivot needs a handle, an info and a position.
    TYPED_TEST_P(Csrilu0BadArg, singular_pivot_invalid_argument)
    {
        rocsparse_int position;
        ASSERT_EQ(rocsparse_csrilu0_singular_pivot(nullptr, this->local_info, &position),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_csrilu0_singular_pivot(this->local_handle, nullptr, &position),
                  rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_csrilu0_singular_pivot(this->local_handle, this->local_info, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // rocsparse_csrilu0_clear needs a handle and an info.
    TYPED_TEST_P(Csrilu0BadArg, clear_invalid_argument)
    {
        ASSERT_EQ(rocsparse_csrilu0_clear(nullptr, this->local_info),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_csrilu0_clear(this->local_handle, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // Neither the values nor the column indices of the matrix may be missing together.
    TYPED_TEST_P(Csrilu0BadArg, reject_missing_values_and_columns)
    {
        {
            auto args        = this->valid_csrilu0_buffer_size;
            args.csr_val     = nullptr;
            args.csr_col_ind = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_pointer);
        }
        {
            auto args        = this->valid_csrilu0_analysis;
            args.csr_val     = nullptr;
            args.csr_col_ind = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_pointer);
        }
        {
            auto args        = this->valid_csrilu0;
            args.csr_val     = nullptr;
            args.csr_col_ind = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_pointer);
        }
    }

    // rocsparse_csrilu0_numeric_boost needs a handle, an info, a tolerance and a value.
    TYPED_TEST_P(Csrilu0BadArg, numeric_boost_invalid_argument)
    {
        using T                      = TypeParam;
        T                  boost_val = static_cast<T>(1);
        floating_data_t<T> boost_tol = 1;
        const auto*        tol       = &boost_tol;
        ASSERT_EQ(rocsparse_csrilu0_numeric_boost<T>(nullptr, this->local_info, 1, tol, &boost_val),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(
            rocsparse_csrilu0_numeric_boost<T>(this->local_handle, nullptr, 1, tol, &boost_val),
            rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_csrilu0_numeric_boost<T>(
                      this->local_handle, this->local_info, 1, nullptr, &boost_val),
                  rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_csrilu0_numeric_boost<T>(
                      this->local_handle, this->local_info, 1, tol, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(Csrilu0BadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_csrilu0_buffer_size.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csrilu0_analysis.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csrilu0.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Csrilu0BadArg,
                                csrilu0_buffer_size_invalid_argument,
                                csrilu0_analysis_invalid_argument,
                                csrilu0_invalid_argument,
                                reject_unsupported_matrix_type,
                                zero_pivot_invalid_argument,
                                singular_pivot_invalid_argument,
                                clear_invalid_argument,
                                reject_missing_values_and_columns,
                                numeric_boost_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csrilu0BadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
