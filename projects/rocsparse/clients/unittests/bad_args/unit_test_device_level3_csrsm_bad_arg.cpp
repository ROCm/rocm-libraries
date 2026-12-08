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
// Bad-argument unit tests of the CSR triangular solve with several right hand sides:
//
//   rocsparse_Xcsrsm_buffer_size, rocsparse_Xcsrsm_analysis, rocsparse_Xcsrsm_solve
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csrsm.cpp, which was driven by the YAML integration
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
    rocsparse_status csrsm_buffer_size_api(rocsparse_handle       handle,
                                           rocsparse_operation    trans_A,
                                           rocsparse_operation    trans_B,
                                           rocsparse_int          m,
                                           rocsparse_int          nrhs,
                                           rocsparse_int          nnz,
                                           const T*               alpha,
                                           rocsparse_mat_descr    descr,
                                           const T*               csr_val,
                                           const rocsparse_int*   csr_row_ptr,
                                           const rocsparse_int*   csr_col_ind,
                                           const T*               B,
                                           rocsparse_int          ldb,
                                           rocsparse_mat_info     info,
                                           rocsparse_solve_policy policy,
                                           size_t*                buffer_size);

    template <typename T>
    rocsparse_status csrsm_analysis_api(rocsparse_handle          handle,
                                        rocsparse_operation       trans_A,
                                        rocsparse_operation       trans_B,
                                        rocsparse_int             m,
                                        rocsparse_int             nrhs,
                                        rocsparse_int             nnz,
                                        const T*                  alpha,
                                        rocsparse_mat_descr       descr,
                                        const T*                  csr_val,
                                        const rocsparse_int*      csr_row_ptr,
                                        const rocsparse_int*      csr_col_ind,
                                        const T*                  B,
                                        rocsparse_int             ldb,
                                        rocsparse_mat_info        info,
                                        rocsparse_analysis_policy analysis,
                                        rocsparse_solve_policy    solve,
                                        void*                     temp_buffer);

    template <typename T>
    rocsparse_status csrsm_solve_api(rocsparse_handle       handle,
                                     rocsparse_operation    trans_A,
                                     rocsparse_operation    trans_B,
                                     rocsparse_int          m,
                                     rocsparse_int          nrhs,
                                     rocsparse_int          nnz,
                                     const T*               alpha,
                                     rocsparse_mat_descr    descr,
                                     const T*               csr_val,
                                     const rocsparse_int*   csr_row_ptr,
                                     const rocsparse_int*   csr_col_ind,
                                     T*                     B,
                                     rocsparse_int          ldb,
                                     rocsparse_mat_info     info,
                                     rocsparse_solve_policy policy,
                                     void*                  temp_buffer);

#define UT_CSRSM_API(T, PFX)                                                             \
    template <>                                                                          \
    inline rocsparse_status csrsm_buffer_size_api<T>(rocsparse_handle       handle,      \
                                                     rocsparse_operation    trans_A,     \
                                                     rocsparse_operation    trans_B,     \
                                                     rocsparse_int          m,           \
                                                     rocsparse_int          nrhs,        \
                                                     rocsparse_int          nnz,         \
                                                     const T*               alpha,       \
                                                     rocsparse_mat_descr    descr,       \
                                                     const T*               csr_val,     \
                                                     const rocsparse_int*   csr_row_ptr, \
                                                     const rocsparse_int*   csr_col_ind, \
                                                     const T*               B,           \
                                                     rocsparse_int          ldb,         \
                                                     rocsparse_mat_info     info,        \
                                                     rocsparse_solve_policy policy,      \
                                                     size_t*                buffer_size) \
    {                                                                                    \
        return rocsparse_##PFX##csrsm_buffer_size(handle,                                \
                                                  trans_A,                               \
                                                  trans_B,                               \
                                                  m,                                     \
                                                  nrhs,                                  \
                                                  nnz,                                   \
                                                  alpha,                                 \
                                                  descr,                                 \
                                                  csr_val,                               \
                                                  csr_row_ptr,                           \
                                                  csr_col_ind,                           \
                                                  B,                                     \
                                                  ldb,                                   \
                                                  info,                                  \
                                                  policy,                                \
                                                  buffer_size);                          \
    }                                                                                    \
    template <>                                                                          \
    inline rocsparse_status csrsm_analysis_api<T>(rocsparse_handle          handle,      \
                                                  rocsparse_operation       trans_A,     \
                                                  rocsparse_operation       trans_B,     \
                                                  rocsparse_int             m,           \
                                                  rocsparse_int             nrhs,        \
                                                  rocsparse_int             nnz,         \
                                                  const T*                  alpha,       \
                                                  rocsparse_mat_descr       descr,       \
                                                  const T*                  csr_val,     \
                                                  const rocsparse_int*      csr_row_ptr, \
                                                  const rocsparse_int*      csr_col_ind, \
                                                  const T*                  B,           \
                                                  rocsparse_int             ldb,         \
                                                  rocsparse_mat_info        info,        \
                                                  rocsparse_analysis_policy analysis,    \
                                                  rocsparse_solve_policy    solve,       \
                                                  void*                     temp_buffer) \
    {                                                                                    \
        return rocsparse_##PFX##csrsm_analysis(handle,                                   \
                                               trans_A,                                  \
                                               trans_B,                                  \
                                               m,                                        \
                                               nrhs,                                     \
                                               nnz,                                      \
                                               alpha,                                    \
                                               descr,                                    \
                                               csr_val,                                  \
                                               csr_row_ptr,                              \
                                               csr_col_ind,                              \
                                               B,                                        \
                                               ldb,                                      \
                                               info,                                     \
                                               analysis,                                 \
                                               solve,                                    \
                                               temp_buffer);                             \
    }                                                                                    \
    template <>                                                                          \
    inline rocsparse_status csrsm_solve_api<T>(rocsparse_handle       handle,            \
                                               rocsparse_operation    trans_A,           \
                                               rocsparse_operation    trans_B,           \
                                               rocsparse_int          m,                 \
                                               rocsparse_int          nrhs,              \
                                               rocsparse_int          nnz,               \
                                               const T*               alpha,             \
                                               rocsparse_mat_descr    descr,             \
                                               const T*               csr_val,           \
                                               const rocsparse_int*   csr_row_ptr,       \
                                               const rocsparse_int*   csr_col_ind,       \
                                               T*                     B,                 \
                                               rocsparse_int          ldb,               \
                                               rocsparse_mat_info     info,              \
                                               rocsparse_solve_policy policy,            \
                                               void*                  temp_buffer)       \
    {                                                                                    \
        return rocsparse_##PFX##csrsm_solve(handle,                                      \
                                            trans_A,                                     \
                                            trans_B,                                     \
                                            m,                                           \
                                            nrhs,                                        \
                                            nnz,                                         \
                                            alpha,                                       \
                                            descr,                                       \
                                            csr_val,                                     \
                                            csr_row_ptr,                                 \
                                            csr_col_ind,                                 \
                                            B,                                           \
                                            ldb,                                         \
                                            info,                                        \
                                            policy,                                      \
                                            temp_buffer);                                \
    }
    UT_CSRSM_API(float, s)
    UT_CSRSM_API(double, d)
    UT_CSRSM_API(rocsparse_float_complex, c)
    UT_CSRSM_API(rocsparse_double_complex, z)
#undef UT_CSRSM_API

    // The arguments of rocsparse_Xcsrsm_buffer_size, in API order.
    template <typename T>
    struct csrsm_buffer_size_args
    {
        rocsparse_handle       handle;
        rocsparse_operation    trans_A;
        rocsparse_operation    trans_B;
        rocsparse_int          m;
        rocsparse_int          nrhs;
        rocsparse_int          nnz;
        const T*               alpha;
        rocsparse_mat_descr    descr;
        const T*               csr_val;
        const rocsparse_int*   csr_row_ptr;
        const rocsparse_int*   csr_col_ind;
        const T*               B;
        rocsparse_int          ldb;
        rocsparse_mat_info     info;
        rocsparse_solve_policy policy;
        size_t*                buffer_size;

        rocsparse_status call() const
        {
            return csrsm_buffer_size_api<T>(handle,
                                            trans_A,
                                            trans_B,
                                            m,
                                            nrhs,
                                            nnz,
                                            alpha,
                                            descr,
                                            csr_val,
                                            csr_row_ptr,
                                            csr_col_ind,
                                            B,
                                            ldb,
                                            info,
                                            policy,
                                            buffer_size);
        }
    };

    // The arguments of rocsparse_Xcsrsm_analysis, in API order.
    template <typename T>
    struct csrsm_analysis_args
    {
        rocsparse_handle          handle;
        rocsparse_operation       trans_A;
        rocsparse_operation       trans_B;
        rocsparse_int             m;
        rocsparse_int             nrhs;
        rocsparse_int             nnz;
        const T*                  alpha;
        rocsparse_mat_descr       descr;
        const T*                  csr_val;
        const rocsparse_int*      csr_row_ptr;
        const rocsparse_int*      csr_col_ind;
        const T*                  B;
        rocsparse_int             ldb;
        rocsparse_mat_info        info;
        rocsparse_analysis_policy analysis;
        rocsparse_solve_policy    solve;
        void*                     temp_buffer;

        rocsparse_status call() const
        {
            return csrsm_analysis_api<T>(handle,
                                         trans_A,
                                         trans_B,
                                         m,
                                         nrhs,
                                         nnz,
                                         alpha,
                                         descr,
                                         csr_val,
                                         csr_row_ptr,
                                         csr_col_ind,
                                         B,
                                         ldb,
                                         info,
                                         analysis,
                                         solve,
                                         temp_buffer);
        }
    };

    // The arguments of rocsparse_Xcsrsm_solve, in API order.
    template <typename T>
    struct csrsm_solve_args
    {
        rocsparse_handle       handle;
        rocsparse_operation    trans_A;
        rocsparse_operation    trans_B;
        rocsparse_int          m;
        rocsparse_int          nrhs;
        rocsparse_int          nnz;
        const T*               alpha;
        rocsparse_mat_descr    descr;
        const T*               csr_val;
        const rocsparse_int*   csr_row_ptr;
        const rocsparse_int*   csr_col_ind;
        T*                     B;
        rocsparse_int          ldb;
        rocsparse_mat_info     info;
        rocsparse_solve_policy policy;
        void*                  temp_buffer;

        rocsparse_status call() const
        {
            return csrsm_solve_api<T>(handle,
                                      trans_A,
                                      trans_B,
                                      m,
                                      nrhs,
                                      nnz,
                                      alpha,
                                      descr,
                                      csr_val,
                                      csr_row_ptr,
                                      csr_col_ind,
                                      B,
                                      ldb,
                                      info,
                                      policy,
                                      temp_buffer);
        }
    };

    template <typename T>
    class CsrsmBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;
        T                         h_alpha = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        csrsm_buffer_size_args<T> valid_buffer_size{};
        csrsm_analysis_args<T>    valid_analysis{};
        csrsm_solve_args<T>       valid_solve{};

        void SetUp() override
        {
            valid_buffer_size.handle      = local_handle;
            valid_buffer_size.trans_A     = rocsparse_operation_none;
            valid_buffer_size.trans_B     = rocsparse_operation_none;
            valid_buffer_size.m           = safe_size;
            valid_buffer_size.nrhs        = safe_size;
            valid_buffer_size.nnz         = safe_size;
            valid_buffer_size.alpha       = &h_alpha;
            valid_buffer_size.descr       = local_descr;
            valid_buffer_size.csr_val     = fake_pointer<const T*>();
            valid_buffer_size.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_buffer_size.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_buffer_size.B           = fake_pointer<const T*>();
            valid_buffer_size.ldb         = safe_size;
            valid_buffer_size.info        = local_info;
            valid_buffer_size.policy      = rocsparse_solve_policy_auto;
            valid_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_analysis.handle      = local_handle;
            valid_analysis.trans_A     = rocsparse_operation_none;
            valid_analysis.trans_B     = rocsparse_operation_none;
            valid_analysis.m           = safe_size;
            valid_analysis.nrhs        = safe_size;
            valid_analysis.nnz         = safe_size;
            valid_analysis.alpha       = &h_alpha;
            valid_analysis.descr       = local_descr;
            valid_analysis.csr_val     = fake_pointer<const T*>();
            valid_analysis.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_analysis.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_analysis.B           = fake_pointer<const T*>();
            valid_analysis.ldb         = safe_size;
            valid_analysis.info        = local_info;
            valid_analysis.analysis    = rocsparse_analysis_policy_reuse;
            valid_analysis.solve       = rocsparse_solve_policy_auto;
            valid_analysis.temp_buffer = fake_pointer();

            valid_solve.handle      = local_handle;
            valid_solve.trans_A     = rocsparse_operation_none;
            valid_solve.trans_B     = rocsparse_operation_none;
            valid_solve.m           = safe_size;
            valid_solve.nrhs        = safe_size;
            valid_solve.nnz         = safe_size;
            valid_solve.alpha       = &h_alpha;
            valid_solve.descr       = local_descr;
            valid_solve.csr_val     = fake_pointer<const T*>();
            valid_solve.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_solve.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_solve.B           = fake_pointer<T*>();
            valid_solve.ldb         = safe_size;
            valid_solve.info        = local_info;
            valid_solve.policy      = rocsparse_solve_policy_auto;
            valid_solve.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_Xcsrsm_buffer_size, in API order.
        static std::vector<bad_arg_case<csrsm_buffer_size_args<T>>> buffer_size_cases()
        {
            using args = csrsm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nrhs", 4, [](args& a) { a.nrhs = -1; }, rocsparse_status_invalid_size},
                {"nnz", 5, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"alpha", 6, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 7, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 8, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 9, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 10, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 11, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"ldb", 12, [](args& a) { a.ldb = -1; }, rocsparse_status_invalid_size},
                {"info", 13, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"policy", 14, [](args& a) { a.policy = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 15, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrsm_analysis, in API order.
        static std::vector<bad_arg_case<csrsm_analysis_args<T>>> analysis_cases()
        {
            using args = csrsm_analysis_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nrhs", 4, [](args& a) { a.nrhs = -1; }, rocsparse_status_invalid_size},
                {"nnz", 5, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"alpha", 6, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 7, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 8, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 9, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 10, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 11, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"ldb", 12, [](args& a) { a.ldb = -1; }, rocsparse_status_invalid_size},
                {"info", 13, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"analysis", 14, [](args& a) { a.analysis = static_cast<rocsparse_analysis_policy>(-1); }, rocsparse_status_invalid_value},
                {"solve", 15, [](args& a) { a.solve = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 16, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrsm_solve, in API order.
        static std::vector<bad_arg_case<csrsm_solve_args<T>>> solve_cases()
        {
            using args = csrsm_solve_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"nrhs", 4, [](args& a) { a.nrhs = -1; }, rocsparse_status_invalid_size},
                {"nnz", 5, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"alpha", 6, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 7, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 8, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 9, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 10, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 11, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"ldb", 12, [](args& a) { a.ldb = -1; }, rocsparse_status_invalid_size},
                {"info", 13, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"policy", 14, [](args& a) { a.policy = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 15, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CsrsmBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CsrsmBadArg, buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrsm_buffer_size_args<TypeParam> args = this->valid_buffer_size;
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

    TYPED_TEST_P(CsrsmBadArg, analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrsm_analysis_args<TypeParam> args = this->valid_analysis;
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

    TYPED_TEST_P(CsrsmBadArg, solve_invalid_argument)
    {
        for(const auto& c : TestFixture::solve_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrsm_solve_args<TypeParam> args = this->valid_solve;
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
    TYPED_TEST_P(CsrsmBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_buffer_size.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_analysis.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_solve.call(), rocsparse_status_not_implemented);
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(CsrsmBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_buffer_size.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_analysis.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_solve.call(), rocsparse_status_requires_sorted_storage);
    }

    // ldb must be at least the number of rows of B.
    TYPED_TEST_P(CsrsmBadArg, buffer_size_reject_small_ldb)
    {
        const rocsparse_int m = 3, nrhs = 14;
        struct ld_case
        {
            rocsparse_operation trans[1];
            rocsparse_int       min_ld[1];
        };
        const ld_case ld_cases[] = {
            {{rocsparse_operation_none}, {m}},
            {{rocsparse_operation_transpose}, {nrhs}},
            {{rocsparse_operation_conjugate_transpose}, {nrhs}},
        };

        const char* const names[]   = {"ldb"};
        const int         indices[] = {12};

        for(const ld_case& c : ld_cases)
        {
            for(int which = 0; which < 1; ++which)
            {
                SCOPED_TRACE(::testing::Message() << "ld " << names[which] << " of operations "
                                                  << static_cast<int>(c.trans[0]));
                auto args                  = this->valid_buffer_size;
                args.m                     = m;
                args.nrhs                  = nrhs;
                args.trans_B               = c.trans[0];
                args.ldb                   = c.min_ld[0];
                rocsparse_int* const lds[] = {&args.ldb};
                *lds[which]                = c.min_ld[which] - 1;
                bad_arg_ut::bad_arg_recorder recorder;
                const rocsparse_status       status = args.call();
                ASSERT_EQ(status, rocsparse_status_invalid_size)
                    << "returned " << rocsparse_get_status_name(status);
                ASSERT_EQ(recorder.name(), names[which]);
                ASSERT_EQ(recorder.index(), indices[which]);
            }
        }
    }

    // ldb must be at least the number of rows of B.
    TYPED_TEST_P(CsrsmBadArg, analysis_reject_small_ldb)
    {
        const rocsparse_int m = 3, nrhs = 14;
        struct ld_case
        {
            rocsparse_operation trans[1];
            rocsparse_int       min_ld[1];
        };
        const ld_case ld_cases[] = {
            {{rocsparse_operation_none}, {m}},
            {{rocsparse_operation_transpose}, {nrhs}},
            {{rocsparse_operation_conjugate_transpose}, {nrhs}},
        };

        const char* const names[]   = {"ldb"};
        const int         indices[] = {12};

        for(const ld_case& c : ld_cases)
        {
            for(int which = 0; which < 1; ++which)
            {
                SCOPED_TRACE(::testing::Message() << "ld " << names[which] << " of operations "
                                                  << static_cast<int>(c.trans[0]));
                auto args                  = this->valid_analysis;
                args.m                     = m;
                args.nrhs                  = nrhs;
                args.trans_B               = c.trans[0];
                args.ldb                   = c.min_ld[0];
                rocsparse_int* const lds[] = {&args.ldb};
                *lds[which]                = c.min_ld[which] - 1;
                bad_arg_ut::bad_arg_recorder recorder;
                const rocsparse_status       status = args.call();
                ASSERT_EQ(status, rocsparse_status_invalid_size)
                    << "returned " << rocsparse_get_status_name(status);
                ASSERT_EQ(recorder.name(), names[which]);
                ASSERT_EQ(recorder.index(), indices[which]);
            }
        }
    }

    // ldb must be at least the number of rows of B.
    TYPED_TEST_P(CsrsmBadArg, solve_reject_small_ldb)
    {
        const rocsparse_int m = 3, nrhs = 14;
        struct ld_case
        {
            rocsparse_operation trans[1];
            rocsparse_int       min_ld[1];
        };
        const ld_case ld_cases[] = {
            {{rocsparse_operation_none}, {m}},
            {{rocsparse_operation_transpose}, {nrhs}},
            {{rocsparse_operation_conjugate_transpose}, {nrhs}},
        };

        const char* const names[]   = {"ldb"};
        const int         indices[] = {12};

        for(const ld_case& c : ld_cases)
        {
            for(int which = 0; which < 1; ++which)
            {
                SCOPED_TRACE(::testing::Message() << "ld " << names[which] << " of operations "
                                                  << static_cast<int>(c.trans[0]));
                auto args                  = this->valid_solve;
                args.m                     = m;
                args.nrhs                  = nrhs;
                args.trans_B               = c.trans[0];
                args.ldb                   = c.min_ld[0];
                rocsparse_int* const lds[] = {&args.ldb};
                *lds[which]                = c.min_ld[which] - 1;
                bad_arg_ut::bad_arg_recorder recorder;
                const rocsparse_status       status = args.call();
                ASSERT_EQ(status, rocsparse_status_invalid_size)
                    << "returned " << rocsparse_get_status_name(status);
                ASSERT_EQ(recorder.name(), names[which]);
                ASSERT_EQ(recorder.index(), indices[which]);
            }
        }
    }

    // rocsparse_csrsm_zero_pivot needs a handle, an info and a position.
    TYPED_TEST_P(CsrsmBadArg, zero_pivot_invalid_argument)
    {
        rocsparse_int position;
        ASSERT_EQ(rocsparse_csrsm_zero_pivot(nullptr, this->local_info, &position),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_csrsm_zero_pivot(this->local_handle, nullptr, &position),
                  rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_csrsm_zero_pivot(this->local_handle, this->local_info, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // rocsparse_csrsm_clear needs a handle and an info.
    TYPED_TEST_P(CsrsmBadArg, clear_invalid_argument)
    {
        ASSERT_EQ(rocsparse_csrsm_clear(nullptr, this->local_info),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_csrsm_clear(this->local_handle, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrsmBadArg,
                                buffer_size_invalid_argument,
                                analysis_invalid_argument,
                                solve_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage,
                                buffer_size_reject_small_ldb,
                                analysis_reject_small_ldb,
                                solve_reject_small_ldb,
                                zero_pivot_invalid_argument,
                                clear_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrsmBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
