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
// Bad-argument unit tests of the incomplete LU factorization of a BSR matrix:
//
//   rocsparse_Xbsrilu0_buffer_size, rocsparse_Xbsrilu0_analysis, rocsparse_Xbsrilu0
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_bsrilu0.cpp, which was driven by the YAML integration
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
    rocsparse_status bsrilu0_buffer_size_api(rocsparse_handle     handle,
                                             rocsparse_direction  dir,
                                             rocsparse_int        mb,
                                             rocsparse_int        nnzb,
                                             rocsparse_mat_descr  descr,
                                             const T*             bsr_val,
                                             const rocsparse_int* bsr_row_ptr,
                                             const rocsparse_int* bsr_col_ind,
                                             rocsparse_int        block_dim,
                                             rocsparse_mat_info   info,
                                             size_t*              buffer_size);

    template <typename T>
    rocsparse_status bsrilu0_analysis_api(rocsparse_handle          handle,
                                          rocsparse_direction       dir,
                                          rocsparse_int             mb,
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
    rocsparse_status bsrilu0_api(rocsparse_handle       handle,
                                 rocsparse_direction    dir,
                                 rocsparse_int          mb,
                                 rocsparse_int          nnzb,
                                 rocsparse_mat_descr    descr,
                                 T*                     bsr_val,
                                 const rocsparse_int*   bsr_row_ptr,
                                 const rocsparse_int*   bsr_col_ind,
                                 rocsparse_int          block_dim,
                                 rocsparse_mat_info     info,
                                 rocsparse_solve_policy policy,
                                 void*                  temp_buffer);

#define UT_BSRILU0_API(T, PFX)                                                             \
    template <>                                                                            \
    inline rocsparse_status bsrilu0_buffer_size_api<T>(rocsparse_handle     handle,        \
                                                       rocsparse_direction  dir,           \
                                                       rocsparse_int        mb,            \
                                                       rocsparse_int        nnzb,          \
                                                       rocsparse_mat_descr  descr,         \
                                                       const T*             bsr_val,       \
                                                       const rocsparse_int* bsr_row_ptr,   \
                                                       const rocsparse_int* bsr_col_ind,   \
                                                       rocsparse_int        block_dim,     \
                                                       rocsparse_mat_info   info,          \
                                                       size_t*              buffer_size)   \
    {                                                                                      \
        return rocsparse_##PFX##bsrilu0_buffer_size(handle,                                \
                                                    dir,                                   \
                                                    mb,                                    \
                                                    nnzb,                                  \
                                                    descr,                                 \
                                                    bsr_val,                               \
                                                    bsr_row_ptr,                           \
                                                    bsr_col_ind,                           \
                                                    block_dim,                             \
                                                    info,                                  \
                                                    buffer_size);                          \
    }                                                                                      \
    template <>                                                                            \
    inline rocsparse_status bsrilu0_analysis_api<T>(rocsparse_handle          handle,      \
                                                    rocsparse_direction       dir,         \
                                                    rocsparse_int             mb,          \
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
    {                                                                                      \
        return rocsparse_##PFX##bsrilu0_analysis(handle,                                   \
                                                 dir,                                      \
                                                 mb,                                       \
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
    }                                                                                      \
    template <>                                                                            \
    inline rocsparse_status bsrilu0_api<T>(rocsparse_handle    handle,                     \
                                           rocsparse_direction dir,                        \
                                           rocsparse_int       mb,                         \
                                           rocsparse_int       nnzb,                       \
                                           rocsparse_mat_descr descr,                      \
                                           T * bsr_val,                                    \
                                           const rocsparse_int*   bsr_row_ptr,             \
                                           const rocsparse_int*   bsr_col_ind,             \
                                           rocsparse_int          block_dim,               \
                                           rocsparse_mat_info     info,                    \
                                           rocsparse_solve_policy policy,                  \
                                           void*                  temp_buffer)             \
    {                                                                                      \
        return rocsparse_##PFX##bsrilu0(handle,                                            \
                                        dir,                                               \
                                        mb,                                                \
                                        nnzb,                                              \
                                        descr,                                             \
                                        bsr_val,                                           \
                                        bsr_row_ptr,                                       \
                                        bsr_col_ind,                                       \
                                        block_dim,                                         \
                                        info,                                              \
                                        policy,                                            \
                                        temp_buffer);                                      \
    }
    UT_BSRILU0_API(float, s)
    UT_BSRILU0_API(double, d)
    UT_BSRILU0_API(rocsparse_float_complex, c)
    UT_BSRILU0_API(rocsparse_double_complex, z)
#undef UT_BSRILU0_API

    // The arguments of rocsparse_Xbsrilu0_buffer_size, in API order.
    template <typename T>
    struct bsrilu0_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        mb;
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
            return bsrilu0_buffer_size_api<T>(handle,
                                              dir,
                                              mb,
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

    // The arguments of rocsparse_Xbsrilu0_analysis, in API order.
    template <typename T>
    struct bsrilu0_analysis_args
    {
        rocsparse_handle          handle;
        rocsparse_direction       dir;
        rocsparse_int             mb;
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
            return bsrilu0_analysis_api<T>(handle,
                                           dir,
                                           mb,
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

    // The arguments of rocsparse_Xbsrilu0, in API order.
    template <typename T>
    struct bsrilu0_args
    {
        rocsparse_handle       handle;
        rocsparse_direction    dir;
        rocsparse_int          mb;
        rocsparse_int          nnzb;
        rocsparse_mat_descr    descr;
        T*                     bsr_val;
        const rocsparse_int*   bsr_row_ptr;
        const rocsparse_int*   bsr_col_ind;
        rocsparse_int          block_dim;
        rocsparse_mat_info     info;
        rocsparse_solve_policy policy;
        void*                  temp_buffer;

        rocsparse_status call() const
        {
            return bsrilu0_api<T>(handle,
                                  dir,
                                  mb,
                                  nnzb,
                                  descr,
                                  bsr_val,
                                  bsr_row_ptr,
                                  bsr_col_ind,
                                  block_dim,
                                  info,
                                  policy,
                                  temp_buffer);
        }
    };

    template <typename T>
    class Bsrilu0BadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;

        // Arguments that pass validation, one set per phase.
        bsrilu0_buffer_size_args<T> valid_bsrilu0_buffer_size{};
        bsrilu0_analysis_args<T>    valid_bsrilu0_analysis{};
        bsrilu0_args<T>             valid_bsrilu0{};

        void SetUp() override
        {
            valid_bsrilu0_buffer_size.handle      = local_handle;
            valid_bsrilu0_buffer_size.dir         = rocsparse_direction_row;
            valid_bsrilu0_buffer_size.mb          = safe_size;
            valid_bsrilu0_buffer_size.nnzb        = safe_size;
            valid_bsrilu0_buffer_size.descr       = local_descr;
            valid_bsrilu0_buffer_size.bsr_val     = fake_pointer<const T*>();
            valid_bsrilu0_buffer_size.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_bsrilu0_buffer_size.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_bsrilu0_buffer_size.block_dim   = safe_size;
            valid_bsrilu0_buffer_size.info        = local_info;
            valid_bsrilu0_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_bsrilu0_analysis.handle      = local_handle;
            valid_bsrilu0_analysis.dir         = rocsparse_direction_row;
            valid_bsrilu0_analysis.mb          = safe_size;
            valid_bsrilu0_analysis.nnzb        = safe_size;
            valid_bsrilu0_analysis.descr       = local_descr;
            valid_bsrilu0_analysis.bsr_val     = fake_pointer<const T*>();
            valid_bsrilu0_analysis.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_bsrilu0_analysis.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_bsrilu0_analysis.block_dim   = safe_size;
            valid_bsrilu0_analysis.info        = local_info;
            valid_bsrilu0_analysis.analysis    = rocsparse_analysis_policy_reuse;
            valid_bsrilu0_analysis.solve       = rocsparse_solve_policy_auto;
            valid_bsrilu0_analysis.temp_buffer = fake_pointer();

            valid_bsrilu0.handle      = local_handle;
            valid_bsrilu0.dir         = rocsparse_direction_row;
            valid_bsrilu0.mb          = safe_size;
            valid_bsrilu0.nnzb        = safe_size;
            valid_bsrilu0.descr       = local_descr;
            valid_bsrilu0.bsr_val     = fake_pointer<T*>();
            valid_bsrilu0.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_bsrilu0.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_bsrilu0.block_dim   = safe_size;
            valid_bsrilu0.info        = local_info;
            valid_bsrilu0.policy      = rocsparse_solve_policy_auto;
            valid_bsrilu0.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_Xbsrilu0_buffer_size, in API order.
        static std::vector<bad_arg_case<bsrilu0_buffer_size_args<T>>> bsrilu0_buffer_size_cases()
        {
            using args = bsrilu0_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 3, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr", 4, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 5, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 6, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 7, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 8, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 8, [](args& a) { a.block_dim = 0; }, rocsparse_status_invalid_size},
                {"info", 9, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 10, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrilu0_analysis, in API order.
        static std::vector<bad_arg_case<bsrilu0_analysis_args<T>>> bsrilu0_analysis_cases()
        {
            using args = bsrilu0_analysis_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 3, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr", 4, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 5, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 6, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 7, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 8, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 8, [](args& a) { a.block_dim = 0; }, rocsparse_status_invalid_size},
                {"info", 9, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"analysis", 10, [](args& a) { a.analysis = static_cast<rocsparse_analysis_policy>(-1); }, rocsparse_status_invalid_value},
                {"solve", 11, [](args& a) { a.solve = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 12, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrilu0, in API order.
        static std::vector<bad_arg_case<bsrilu0_args<T>>> bsrilu0_cases()
        {
            using args = bsrilu0_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 3, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr", 4, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 5, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 6, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 7, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 8, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 8, [](args& a) { a.block_dim = 0; }, rocsparse_status_invalid_size},
                {"info", 9, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                {"policy", 10, [](args& a) { a.policy = static_cast<rocsparse_solve_policy>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 11, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Bsrilu0BadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Bsrilu0BadArg, bsrilu0_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::bsrilu0_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrilu0_buffer_size_args<TypeParam> args = this->valid_bsrilu0_buffer_size;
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

    TYPED_TEST_P(Bsrilu0BadArg, bsrilu0_analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::bsrilu0_analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrilu0_analysis_args<TypeParam> args = this->valid_bsrilu0_analysis;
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

    TYPED_TEST_P(Bsrilu0BadArg, bsrilu0_invalid_argument)
    {
        for(const auto& c : TestFixture::bsrilu0_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrilu0_args<TypeParam> args = this->valid_bsrilu0;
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

    // rocsparse_bsrilu0_zero_pivot needs a handle, an info and a position.
    TYPED_TEST_P(Bsrilu0BadArg, zero_pivot_invalid_argument)
    {
        rocsparse_int position;
        ASSERT_EQ(rocsparse_bsrilu0_zero_pivot(nullptr, this->local_info, &position),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_bsrilu0_zero_pivot(this->local_handle, nullptr, &position),
                  rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_bsrilu0_zero_pivot(this->local_handle, this->local_info, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // rocsparse_bsrilu0_clear needs a handle and an info.
    TYPED_TEST_P(Bsrilu0BadArg, clear_invalid_argument)
    {
        ASSERT_EQ(rocsparse_bsrilu0_clear(nullptr, this->local_info),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_bsrilu0_clear(this->local_handle, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // Neither the values nor the column indices of the matrix may be missing together.
    TYPED_TEST_P(Bsrilu0BadArg, reject_missing_values_and_columns)
    {
        {
            auto args        = this->valid_bsrilu0_buffer_size;
            args.bsr_val     = nullptr;
            args.bsr_col_ind = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_pointer);
        }
        {
            auto args        = this->valid_bsrilu0_analysis;
            args.bsr_val     = nullptr;
            args.bsr_col_ind = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_pointer);
        }
        {
            auto args        = this->valid_bsrilu0;
            args.bsr_val     = nullptr;
            args.bsr_col_ind = nullptr;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_pointer);
        }
    }

    // rocsparse_bsrilu0_numeric_boost needs a handle, an info, a tolerance and a value.
    TYPED_TEST_P(Bsrilu0BadArg, numeric_boost_invalid_argument)
    {
        using T                      = TypeParam;
        T                  boost_val = static_cast<T>(1);
        floating_data_t<T> boost_tol = 1;
        const auto*        tol       = &boost_tol;
        ASSERT_EQ(rocsparse_bsrilu0_numeric_boost<T>(nullptr, this->local_info, 1, tol, &boost_val),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(
            rocsparse_bsrilu0_numeric_boost<T>(this->local_handle, nullptr, 1, tol, &boost_val),
            rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_bsrilu0_numeric_boost<T>(
                      this->local_handle, this->local_info, 1, nullptr, &boost_val),
                  rocsparse_status_invalid_pointer);
        ASSERT_EQ(rocsparse_bsrilu0_numeric_boost<T>(
                      this->local_handle, this->local_info, 1, tol, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(Bsrilu0BadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_bsrilu0_buffer_size.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_bsrilu0_analysis.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_bsrilu0.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Bsrilu0BadArg,
                                bsrilu0_buffer_size_invalid_argument,
                                bsrilu0_analysis_invalid_argument,
                                bsrilu0_invalid_argument,
                                zero_pivot_invalid_argument,
                                clear_invalid_argument,
                                reject_missing_values_and_columns,
                                numeric_boost_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Bsrilu0BadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
