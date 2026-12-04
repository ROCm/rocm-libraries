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
// Bad-argument unit tests of the dense matrix times sparse vector product:
//
//   rocsparse_Xgemvi_buffer_size, rocsparse_Xgemvi
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_gemvi.cpp, which was driven by the YAML integration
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
    rocsparse_status gemvi_buffer_size_api(rocsparse_handle    handle,
                                           rocsparse_operation trans,
                                           rocsparse_int       m,
                                           rocsparse_int       n,
                                           rocsparse_int       nnz,
                                           size_t*             buffer_size);

    template <typename T>
    rocsparse_status gemvi_api(rocsparse_handle     handle,
                               rocsparse_operation  trans,
                               rocsparse_int        m,
                               rocsparse_int        n,
                               const T*             alpha,
                               const T*             A,
                               rocsparse_int        lda,
                               rocsparse_int        nnz,
                               const T*             x_val,
                               const rocsparse_int* x_ind,
                               const T*             beta,
                               T*                   y,
                               rocsparse_index_base idx_base,
                               void*                temp_buffer);

#define UT_GEMVI_API(T, PFX)                                                              \
    template <>                                                                           \
    inline rocsparse_status gemvi_buffer_size_api<T>(rocsparse_handle    handle,          \
                                                     rocsparse_operation trans,           \
                                                     rocsparse_int       m,               \
                                                     rocsparse_int       n,               \
                                                     rocsparse_int       nnz,             \
                                                     size_t * buffer_size)                \
    {                                                                                     \
        return rocsparse_##PFX##gemvi_buffer_size(handle, trans, m, n, nnz, buffer_size); \
    }                                                                                     \
    template <>                                                                           \
    inline rocsparse_status gemvi_api<T>(rocsparse_handle     handle,                     \
                                         rocsparse_operation  trans,                      \
                                         rocsparse_int        m,                          \
                                         rocsparse_int        n,                          \
                                         const T*             alpha,                      \
                                         const T*             A,                          \
                                         rocsparse_int        lda,                        \
                                         rocsparse_int        nnz,                        \
                                         const T*             x_val,                      \
                                         const rocsparse_int* x_ind,                      \
                                         const T*             beta,                       \
                                         T*                   y,                          \
                                         rocsparse_index_base idx_base,                   \
                                         void*                temp_buffer)                \
    {                                                                                     \
        return rocsparse_##PFX##gemvi(handle,                                             \
                                      trans,                                              \
                                      m,                                                  \
                                      n,                                                  \
                                      alpha,                                              \
                                      A,                                                  \
                                      lda,                                                \
                                      nnz,                                                \
                                      x_val,                                              \
                                      x_ind,                                              \
                                      beta,                                               \
                                      y,                                                  \
                                      idx_base,                                           \
                                      temp_buffer);                                       \
    }
    UT_GEMVI_API(float, s)
    UT_GEMVI_API(double, d)
    UT_GEMVI_API(rocsparse_float_complex, c)
    UT_GEMVI_API(rocsparse_double_complex, z)
#undef UT_GEMVI_API

    // The arguments of rocsparse_Xgemvi_buffer_size, in API order.
    template <typename T>
    struct gemvi_buffer_size_args
    {
        rocsparse_handle    handle;
        rocsparse_operation trans;
        rocsparse_int       m;
        rocsparse_int       n;
        rocsparse_int       nnz;
        size_t*             buffer_size;

        rocsparse_status call() const
        {
            return gemvi_buffer_size_api<T>(handle, trans, m, n, nnz, buffer_size);
        }
    };

    // The arguments of rocsparse_Xgemvi, in API order.
    template <typename T>
    struct gemvi_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans;
        rocsparse_int        m;
        rocsparse_int        n;
        const T*             alpha;
        const T*             A;
        rocsparse_int        lda;
        rocsparse_int        nnz;
        const T*             x_val;
        const rocsparse_int* x_ind;
        const T*             beta;
        T*                   y;
        rocsparse_index_base idx_base;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return gemvi_api<T>(handle,
                                trans,
                                m,
                                n,
                                alpha,
                                A,
                                lda,
                                nnz,
                                x_val,
                                x_ind,
                                beta,
                                y,
                                idx_base,
                                temp_buffer);
        }
    };

    template <typename T>
    class GemviBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;
        T                      h_alpha = static_cast<T>(1);
        T                      h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        gemvi_buffer_size_args<T> valid_buffer_size{};
        gemvi_args<T>             valid_compute{};

        void SetUp() override
        {
            valid_buffer_size.handle      = local_handle;
            valid_buffer_size.trans       = rocsparse_operation_none;
            valid_buffer_size.m           = safe_size;
            valid_buffer_size.n           = safe_size;
            valid_buffer_size.nnz         = safe_size;
            valid_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_compute.handle      = local_handle;
            valid_compute.trans       = rocsparse_operation_none;
            valid_compute.m           = safe_size;
            valid_compute.n           = safe_size;
            valid_compute.alpha       = &h_alpha;
            valid_compute.A           = fake_pointer<const T*>();
            valid_compute.lda         = safe_size;
            valid_compute.nnz         = safe_size;
            valid_compute.x_val       = fake_pointer<const T*>();
            valid_compute.x_ind       = fake_pointer<const rocsparse_int*>();
            valid_compute.beta        = &h_beta;
            valid_compute.y           = fake_pointer<T*>();
            valid_compute.idx_base    = rocsparse_index_base_zero;
            valid_compute.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_Xgemvi_buffer_size, in API order.
        static std::vector<bad_arg_case<gemvi_buffer_size_args<T>>> buffer_size_cases()
        {
            using args = gemvi_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans", 1, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 4, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"buffer_size", 5, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xgemvi, in API order, except temp_buffer: it is only required when the product needs a workspace.
        static std::vector<bad_arg_case<gemvi_args<T>>> compute_cases()
        {
            using args = gemvi_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans", 1, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"alpha_device_host", 4, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 5, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"lda", 6, [](args& a) { a.lda = -1; }, rocsparse_status_invalid_size},
                {"nnz", 7, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"x_val", 8, [](args& a) { a.x_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"x_ind", 9, [](args& a) { a.x_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta_device_host", 10, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 11, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 12, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(GemviBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(GemviBadArg, buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gemvi_buffer_size_args<TypeParam> args = this->valid_buffer_size;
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

    TYPED_TEST_P(GemviBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gemvi_args<TypeParam> args = this->valid_compute;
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

    // Only the non transposed product is implemented.
    TYPED_TEST_P(GemviBadArg, reject_unsupported_operation)
    {
        const rocsparse_operation ops[]
            = {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose};
        for(const rocsparse_operation op : ops)
        {
            SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op));
            {
                auto args  = this->valid_buffer_size;
                args.trans = op;
                ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
            }
            {
                auto args  = this->valid_compute;
                args.trans = op;
                ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
            }
        }
    }

    // The sparse vector cannot have more entries than the matrix has columns.
    TYPED_TEST_P(GemviBadArg, reject_nnz_larger_than_n)
    {
        auto args = this->valid_compute;
        args.nnz  = args.n + 1;
        bad_arg_ut::bad_arg_recorder recorder;
        const rocsparse_status       status = args.call();
        ASSERT_EQ(status, rocsparse_status_invalid_size);
        ASSERT_EQ(recorder.name(), "nnz");
        ASSERT_EQ(recorder.index(), 7);
    }

    // The leading dimension must be at least m.
    TYPED_TEST_P(GemviBadArg, reject_lda_smaller_than_m)
    {
        auto args = this->valid_compute;
        args.lda  = args.m - 1;
        bad_arg_ut::bad_arg_recorder recorder;
        const rocsparse_status       status = args.call();
        ASSERT_EQ(status, rocsparse_status_invalid_size);
        ASSERT_EQ(recorder.name(), "lda");
        ASSERT_EQ(recorder.index(), 6);
    }

    // A product that needs a workspace requires a temp_buffer.
    TYPED_TEST_P(GemviBadArg, require_temp_buffer_for_workspace)
    {
        auto args        = this->valid_compute;
        args.m           = 1;
        args.n           = 1024;
        args.lda         = 1;
        args.nnz         = 1024;
        args.temp_buffer = nullptr;
        bad_arg_ut::bad_arg_recorder recorder;
        const rocsparse_status       status = args.call();
        ASSERT_EQ(status, rocsparse_status_invalid_pointer);
        ASSERT_EQ(recorder.name(), "temp_buffer");
        ASSERT_EQ(recorder.index(), 13);
    }

    REGISTER_TYPED_TEST_SUITE_P(GemviBadArg,
                                buffer_size_invalid_argument,
                                compute_invalid_argument,
                                reject_unsupported_operation,
                                reject_nnz_larger_than_n,
                                reject_lda_smaller_than_m,
                                require_temp_buffer_for_workspace);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   GemviBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
