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
// Bad-argument unit tests of the BSR triangular solve with several right hand sides:
//
//   rocsparse_Xbsrsm_buffer_size, rocsparse_Xbsrsm_analysis, rocsparse_Xbsrsm_solve
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_bsrsm.cpp, which was driven by the YAML integration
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
    rocsparse_status bsrsm_buffer_size_api(rocsparse_handle     handle,
                                           rocsparse_direction  dir,
                                           rocsparse_operation  trans_A,
                                           rocsparse_operation  trans_X,
                                           rocsparse_int        mb,
                                           rocsparse_int        nrhs,
                                           rocsparse_int        nnzb,
                                           rocsparse_mat_descr  descr,
                                           const T*             bsr_val,
                                           const rocsparse_int* bsr_row_ptr,
                                           const rocsparse_int* bsr_col_ind,
                                           rocsparse_int        block_dim,
                                           rocsparse_mat_info   info,
                                           size_t*              buffer_size);

    template <typename T>
    rocsparse_status bsrsm_analysis_api(rocsparse_handle          handle,
                                        rocsparse_direction       dir,
                                        rocsparse_operation       trans_A,
                                        rocsparse_operation       trans_X,
                                        rocsparse_int             mb,
                                        rocsparse_int             nrhs,
                                        rocsparse_int             nnzb,
                                        rocsparse_mat_descr       descr,
                                        const T*                  bsr_val,
                                        const rocsparse_int*      bsr_row_ptr,
                                        const rocsparse_int*      bsr_col_ind,
                                        rocsparse_int             block_dim,
                                        rocsparse_mat_info        info,
                                        rocsparse_analysis_policy analysis,
                                        rocsparse_solve_policy    solve,
                                        void*                     temp_buffer);

    template <typename T>
    rocsparse_status bsrsm_solve_api(rocsparse_handle       handle,
                                     rocsparse_direction    dir,
                                     rocsparse_operation    trans_A,
                                     rocsparse_operation    trans_X,
                                     rocsparse_int          mb,
                                     rocsparse_int          nrhs,
                                     rocsparse_int          nnzb,
                                     const T*               alpha,
                                     rocsparse_mat_descr    descr,
                                     const T*               bsr_val,
                                     const rocsparse_int*   bsr_row_ptr,
                                     const rocsparse_int*   bsr_col_ind,
                                     rocsparse_int          block_dim,
                                     rocsparse_mat_info     info,
                                     const T*               B,
                                     rocsparse_int          ldb,
                                     T*                     X,
                                     rocsparse_int          ldx,
                                     rocsparse_solve_policy policy,
                                     void*                  temp_buffer);

#define UT_BSRSM_API(T, PFX)                                                             \
    template <>                                                                          \
    inline rocsparse_status bsrsm_buffer_size_api<T>(rocsparse_handle     handle,        \
                                                     rocsparse_direction  dir,           \
                                                     rocsparse_operation  trans_A,       \
                                                     rocsparse_operation  trans_X,       \
                                                     rocsparse_int        mb,            \
                                                     rocsparse_int        nrhs,          \
                                                     rocsparse_int        nnzb,          \
                                                     rocsparse_mat_descr  descr,         \
                                                     const T*             bsr_val,       \
                                                     const rocsparse_int* bsr_row_ptr,   \
                                                     const rocsparse_int* bsr_col_ind,   \
                                                     rocsparse_int        block_dim,     \
                                                     rocsparse_mat_info   info,          \
                                                     size_t*              buffer_size)   \
    {                                                                                    \
        return rocsparse_##PFX##bsrsm_buffer_size(handle,                                \
                                                  dir,                                   \
                                                  trans_A,                               \
                                                  trans_X,                               \
                                                  mb,                                    \
                                                  nrhs,                                  \
                                                  nnzb,                                  \
                                                  descr,                                 \
                                                  bsr_val,                               \
                                                  bsr_row_ptr,                           \
                                                  bsr_col_ind,                           \
                                                  block_dim,                             \
                                                  info,                                  \
                                                  buffer_size);                          \
    }                                                                                    \
    template <>                                                                          \
    inline rocsparse_status bsrsm_analysis_api<T>(rocsparse_handle          handle,      \
                                                  rocsparse_direction       dir,         \
                                                  rocsparse_operation       trans_A,     \
                                                  rocsparse_operation       trans_X,     \
                                                  rocsparse_int             mb,          \
                                                  rocsparse_int             nrhs,        \
                                                  rocsparse_int             nnzb,        \
                                                  rocsparse_mat_descr       descr,       \
                                                  const T*                  bsr_val,     \
                                                  const rocsparse_int*      bsr_row_ptr, \
                                                  const rocsparse_int*      bsr_col_ind, \
                                                  rocsparse_int             block_dim,   \
                                                  rocsparse_mat_info        info,        \
                                                  rocsparse_analysis_policy analysis,    \
                                                  rocsparse_solve_policy    solve,       \
                                                  void*                     temp_buffer) \
    {                                                                                    \
        return rocsparse_##PFX##bsrsm_analysis(handle,                                   \
                                               dir,                                      \
                                               trans_A,                                  \
                                               trans_X,                                  \
                                               mb,                                       \
                                               nrhs,                                     \
                                               nnzb,                                     \
                                               descr,                                    \
                                               bsr_val,                                  \
                                               bsr_row_ptr,                              \
                                               bsr_col_ind,                              \
                                               block_dim,                                \
                                               info,                                     \
                                               analysis,                                 \
                                               solve,                                    \
                                               temp_buffer);                             \
    }                                                                                    \
    template <>                                                                          \
    inline rocsparse_status bsrsm_solve_api<T>(rocsparse_handle       handle,            \
                                               rocsparse_direction    dir,               \
                                               rocsparse_operation    trans_A,           \
                                               rocsparse_operation    trans_X,           \
                                               rocsparse_int          mb,                \
                                               rocsparse_int          nrhs,              \
                                               rocsparse_int          nnzb,              \
                                               const T*               alpha,             \
                                               rocsparse_mat_descr    descr,             \
                                               const T*               bsr_val,           \
                                               const rocsparse_int*   bsr_row_ptr,       \
                                               const rocsparse_int*   bsr_col_ind,       \
                                               rocsparse_int          block_dim,         \
                                               rocsparse_mat_info     info,              \
                                               const T*               B,                 \
                                               rocsparse_int          ldb,               \
                                               T*                     X,                 \
                                               rocsparse_int          ldx,               \
                                               rocsparse_solve_policy policy,            \
                                               void*                  temp_buffer)       \
    {                                                                                    \
        return rocsparse_##PFX##bsrsm_solve(handle,                                      \
                                            dir,                                         \
                                            trans_A,                                     \
                                            trans_X,                                     \
                                            mb,                                          \
                                            nrhs,                                        \
                                            nnzb,                                        \
                                            alpha,                                       \
                                            descr,                                       \
                                            bsr_val,                                     \
                                            bsr_row_ptr,                                 \
                                            bsr_col_ind,                                 \
                                            block_dim,                                   \
                                            info,                                        \
                                            B,                                           \
                                            ldb,                                         \
                                            X,                                           \
                                            ldx,                                         \
                                            policy,                                      \
                                            temp_buffer);                                \
    }
    UT_BSRSM_API(float, s)
    UT_BSRSM_API(double, d)
    UT_BSRSM_API(rocsparse_float_complex, c)
    UT_BSRSM_API(rocsparse_double_complex, z)
#undef UT_BSRSM_API

    // The arguments of rocsparse_Xbsrsm_buffer_size, in API order.
    template <typename T>
    struct bsrsm_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_X;
        rocsparse_int        mb;
        rocsparse_int        nrhs;
        rocsparse_int        nnzb;
        rocsparse_mat_descr  descr;
        const T*             bsr_val;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_col_ind;
        rocsparse_int        block_dim;
        rocsparse_mat_info   info;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return bsrsm_buffer_size_api<T>(handle,
                                            dir,
                                            trans_A,
                                            trans_X,
                                            mb,
                                            nrhs,
                                            nnzb,
                                            descr,
                                            bsr_val,
                                            bsr_row_ptr,
                                            bsr_col_ind,
                                            block_dim,
                                            info,
                                            buffer_size);
        }
    };

    // The arguments of rocsparse_Xbsrsm_analysis, in API order.
    template <typename T>
    struct bsrsm_analysis_args
    {
        rocsparse_handle          handle;
        rocsparse_direction       dir;
        rocsparse_operation       trans_A;
        rocsparse_operation       trans_X;
        rocsparse_int             mb;
        rocsparse_int             nrhs;
        rocsparse_int             nnzb;
        rocsparse_mat_descr       descr;
        const T*                  bsr_val;
        const rocsparse_int*      bsr_row_ptr;
        const rocsparse_int*      bsr_col_ind;
        rocsparse_int             block_dim;
        rocsparse_mat_info        info;
        rocsparse_analysis_policy analysis;
        rocsparse_solve_policy    solve;
        void*                     temp_buffer;

        rocsparse_status call() const
        {
            return bsrsm_analysis_api<T>(handle,
                                         dir,
                                         trans_A,
                                         trans_X,
                                         mb,
                                         nrhs,
                                         nnzb,
                                         descr,
                                         bsr_val,
                                         bsr_row_ptr,
                                         bsr_col_ind,
                                         block_dim,
                                         info,
                                         analysis,
                                         solve,
                                         temp_buffer);
        }
    };

    // The arguments of rocsparse_Xbsrsm_solve, in API order.
    template <typename T>
    struct bsrsm_solve_args
    {
        rocsparse_handle       handle;
        rocsparse_direction    dir;
        rocsparse_operation    trans_A;
        rocsparse_operation    trans_X;
        rocsparse_int          mb;
        rocsparse_int          nrhs;
        rocsparse_int          nnzb;
        const T*               alpha;
        rocsparse_mat_descr    descr;
        const T*               bsr_val;
        const rocsparse_int*   bsr_row_ptr;
        const rocsparse_int*   bsr_col_ind;
        rocsparse_int          block_dim;
        rocsparse_mat_info     info;
        const T*               B;
        rocsparse_int          ldb;
        T*                     X;
        rocsparse_int          ldx;
        rocsparse_solve_policy policy;
        void*                  temp_buffer;

        rocsparse_status call() const
        {
            return bsrsm_solve_api<T>(handle,
                                      dir,
                                      trans_A,
                                      trans_X,
                                      mb,
                                      nrhs,
                                      nnzb,
                                      alpha,
                                      descr,
                                      bsr_val,
                                      bsr_row_ptr,
                                      bsr_col_ind,
                                      block_dim,
                                      info,
                                      B,
                                      ldb,
                                      X,
                                      ldx,
                                      policy,
                                      temp_buffer);
        }
    };

    template <typename T>
    class BsrsmBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;
        T                         h_alpha = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        bsrsm_buffer_size_args<T> valid_buffer_size{};
        bsrsm_analysis_args<T>    valid_analysis{};
        bsrsm_solve_args<T>       valid_solve{};

        void SetUp() override
        {
            valid_buffer_size.handle      = local_handle;
            valid_buffer_size.dir         = rocsparse_direction_row;
            valid_buffer_size.trans_A     = rocsparse_operation_none;
            valid_buffer_size.trans_X     = rocsparse_operation_none;
            valid_buffer_size.mb          = safe_size;
            valid_buffer_size.nrhs        = safe_size;
            valid_buffer_size.nnzb        = safe_size;
            valid_buffer_size.descr       = local_descr;
            valid_buffer_size.bsr_val     = fake_pointer<const T*>();
            valid_buffer_size.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_buffer_size.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_buffer_size.block_dim   = safe_size;
            valid_buffer_size.info        = local_info;
            valid_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_analysis.handle      = local_handle;
            valid_analysis.dir         = rocsparse_direction_row;
            valid_analysis.trans_A     = rocsparse_operation_none;
            valid_analysis.trans_X     = rocsparse_operation_none;
            valid_analysis.mb          = safe_size;
            valid_analysis.nrhs        = safe_size;
            valid_analysis.nnzb        = safe_size;
            valid_analysis.descr       = local_descr;
            valid_analysis.bsr_val     = fake_pointer<const T*>();
            valid_analysis.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_analysis.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_analysis.block_dim   = safe_size;
            valid_analysis.info        = local_info;
            valid_analysis.analysis    = rocsparse_analysis_policy_reuse;
            valid_analysis.solve       = rocsparse_solve_policy_auto;
            valid_analysis.temp_buffer = fake_pointer();

            valid_solve.handle      = local_handle;
            valid_solve.dir         = rocsparse_direction_row;
            valid_solve.trans_A     = rocsparse_operation_none;
            valid_solve.trans_X     = rocsparse_operation_none;
            valid_solve.mb          = safe_size;
            valid_solve.nrhs        = safe_size;
            valid_solve.nnzb        = safe_size;
            valid_solve.alpha       = &h_alpha;
            valid_solve.descr       = local_descr;
            valid_solve.bsr_val     = fake_pointer<const T*>();
            valid_solve.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_solve.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_solve.block_dim   = safe_size;
            valid_solve.info        = local_info;
            valid_solve.B           = fake_pointer<const T*>();
            valid_solve.ldb         = safe_size * safe_size;
            valid_solve.X           = fake_pointer<T*>();
            valid_solve.ldx         = safe_size * safe_size;
            valid_solve.policy      = rocsparse_solve_policy_auto;
            valid_solve.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_Xbsrsm_buffer_size, in API order.
        static std::vector<bad_arg_case<bsrsm_buffer_size_args<T>>> buffer_size_cases()
        {
            using args = bsrsm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_X", 3, [](args& a) { a.trans_X = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nrhs", 5, [](args& a) { a.nrhs = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 6, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr", 7, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 8, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 9, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 10, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 11, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"info", 12, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 13, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrsm_analysis, in API order.
        static std::vector<bad_arg_case<bsrsm_analysis_args<T>>> analysis_cases()
        {
            using args = bsrsm_analysis_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_X", 3, [](args& a) { a.trans_X = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nrhs", 5, [](args& a) { a.nrhs = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 6, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr", 7, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 8, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 9, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 10, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 11, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"info", 12, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"analysis", 13, [](args& a) { a.analysis = static_cast<rocsparse_analysis_policy>(-1); }, rocsparse_status_invalid_value},
                {"solve", 14, [](args& a) { a.solve = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 15, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrsm_solve, in API order.
        static std::vector<bad_arg_case<bsrsm_solve_args<T>>> solve_cases()
        {
            using args = bsrsm_solve_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_X", 3, [](args& a) { a.trans_X = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nrhs", 5, [](args& a) { a.nrhs = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 6, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"alpha", 7, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 8, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 9, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 10, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 11, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 12, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"info", 13, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 14, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"ldb", 15, [](args& a) { a.ldb = -1; }, rocsparse_status_invalid_size},
                {"X", 16, [](args& a) { a.X = nullptr; }, rocsparse_status_invalid_pointer},
                {"ldx", 17, [](args& a) { a.ldx = -1; }, rocsparse_status_invalid_size},
                {"policy", 18, [](args& a) { a.policy = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 19, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(BsrsmBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(BsrsmBadArg, buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrsm_buffer_size_args<TypeParam> args = this->valid_buffer_size;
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

    TYPED_TEST_P(BsrsmBadArg, analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrsm_analysis_args<TypeParam> args = this->valid_analysis;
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

    TYPED_TEST_P(BsrsmBadArg, solve_invalid_argument)
    {
        for(const auto& c : TestFixture::solve_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrsm_solve_args<TypeParam> args = this->valid_solve;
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
    TYPED_TEST_P(BsrsmBadArg, reject_unsupported_matrix_type)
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
    TYPED_TEST_P(BsrsmBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_buffer_size.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_analysis.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_solve.call(), rocsparse_status_requires_sorted_storage);
    }

    // block_dim must not be 0.
    TYPED_TEST_P(BsrsmBadArg, reject_zero_block_dim)
    {
        {
            auto args      = this->valid_buffer_size;
            args.block_dim = 0;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_size)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "block_dim");
            ASSERT_EQ(recorder.index(), 11);
        }
        {
            auto args      = this->valid_analysis;
            args.block_dim = 0;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_size)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "block_dim");
            ASSERT_EQ(recorder.index(), 11);
        }
        {
            auto args      = this->valid_solve;
            args.block_dim = 0;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_size)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "block_dim");
            ASSERT_EQ(recorder.index(), 12);
        }
    }

    // ldb and ldx must be at least the number of rows of B and X.
    TYPED_TEST_P(BsrsmBadArg, solve_reject_small_leading_dimension)
    {
        const rocsparse_int mb = 3, nrhs = 14, block_dim = TestFixture::safe_size;
        struct ld_case
        {
            rocsparse_operation trans[1];
            rocsparse_int       min_ld[2];
        };
        const ld_case ld_cases[] = {
            {{rocsparse_operation_none}, {mb * block_dim, mb * block_dim}},
            {{rocsparse_operation_transpose}, {nrhs, nrhs}},
            {{rocsparse_operation_conjugate_transpose}, {nrhs, nrhs}},
        };

        const char* const names[]   = {"ldb", "ldx"};
        const int         indices[] = {15, 17};

        for(const ld_case& c : ld_cases)
        {
            for(int which = 0; which < 2; ++which)
            {
                SCOPED_TRACE(::testing::Message() << "ld " << names[which] << " of operations "
                                                  << static_cast<int>(c.trans[0]));
                auto args                  = this->valid_solve;
                args.mb                    = mb;
                args.nrhs                  = nrhs;
                args.block_dim             = block_dim;
                args.trans_X               = c.trans[0];
                args.ldb                   = c.min_ld[0];
                args.ldx                   = c.min_ld[1];
                rocsparse_int* const lds[] = {&args.ldb, &args.ldx};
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

    // rocsparse_bsrsm_zero_pivot needs a handle, an info and a position.
    TYPED_TEST_P(BsrsmBadArg, zero_pivot_invalid_argument)
    {
        rocsparse_int position;
        ASSERT_EQ(rocsparse_bsrsm_zero_pivot(nullptr, this->local_info, &position),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_bsrsm_zero_pivot(this->local_handle, nullptr, &position),
                  rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_bsrsm_zero_pivot(this->local_handle, this->local_info, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // rocsparse_bsrsm_clear needs a handle and an info.
    TYPED_TEST_P(BsrsmBadArg, clear_invalid_argument)
    {
        ASSERT_EQ(rocsparse_bsrsm_clear(nullptr, this->local_info),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_bsrsm_clear(this->local_handle, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    REGISTER_TYPED_TEST_SUITE_P(BsrsmBadArg,
                                buffer_size_invalid_argument,
                                analysis_invalid_argument,
                                solve_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage,
                                reject_zero_block_dim,
                                solve_reject_small_leading_dimension,
                                zero_pivot_invalid_argument,
                                clear_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   BsrsmBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
