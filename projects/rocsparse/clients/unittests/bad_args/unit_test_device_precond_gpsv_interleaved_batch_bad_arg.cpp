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
// Bad-argument unit tests of the interleaved batch of pentadiagonal solves:
//
//   rocsparse_Xgpsv_interleaved_batch_buffer_size, rocsparse_Xgpsv_interleaved_batch
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_gpsv_interleaved_batch.cpp, which was driven by the YAML integration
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
    rocsparse_status gpsv_interleaved_batch_buffer_size_api(rocsparse_handle               handle,
                                                            rocsparse_gpsv_interleaved_alg alg,
                                                            rocsparse_int                  m,
                                                            const T*                       ds,
                                                            const T*                       dl,
                                                            const T*                       d,
                                                            const T*                       du,
                                                            const T*                       dw,
                                                            const T*                       x,
                                                            rocsparse_int batch_count,
                                                            rocsparse_int batch_stride,
                                                            size_t*       buffer_size);

    template <typename T>
    rocsparse_status gpsv_interleaved_batch_api(rocsparse_handle               handle,
                                                rocsparse_gpsv_interleaved_alg alg,
                                                rocsparse_int                  m,
                                                T*                             ds,
                                                T*                             dl,
                                                T*                             d,
                                                T*                             du,
                                                T*                             dw,
                                                T*                             x,
                                                rocsparse_int                  batch_count,
                                                rocsparse_int                  batch_stride,
                                                void*                          temp_buffer);

#define UT_GPSV_INTERLEAVED_BATCH_API(T, PFX)                                                    \
    template <>                                                                                  \
    inline rocsparse_status gpsv_interleaved_batch_buffer_size_api<T>(                           \
        rocsparse_handle               handle,                                                   \
        rocsparse_gpsv_interleaved_alg alg,                                                      \
        rocsparse_int                  m,                                                        \
        const T*                       ds,                                                       \
        const T*                       dl,                                                       \
        const T*                       d,                                                        \
        const T*                       du,                                                       \
        const T*                       dw,                                                       \
        const T*                       x,                                                        \
        rocsparse_int                  batch_count,                                              \
        rocsparse_int                  batch_stride,                                             \
        size_t*                        buffer_size)                                              \
    {                                                                                            \
        return rocsparse_##PFX##gpsv_interleaved_batch_buffer_size(                              \
            handle, alg, m, ds, dl, d, du, dw, x, batch_count, batch_stride, buffer_size);       \
    }                                                                                            \
    template <>                                                                                  \
    inline rocsparse_status gpsv_interleaved_batch_api<T>(rocsparse_handle               handle, \
                                                          rocsparse_gpsv_interleaved_alg alg,    \
                                                          rocsparse_int                  m,      \
                                                          T * ds,                                \
                                                          T * dl,                                \
                                                          T * d,                                 \
                                                          T * du,                                \
                                                          T * dw,                                \
                                                          T * x,                                 \
                                                          rocsparse_int batch_count,             \
                                                          rocsparse_int batch_stride,            \
                                                          void*         temp_buffer)             \
    {                                                                                            \
        return rocsparse_##PFX##gpsv_interleaved_batch(                                          \
            handle, alg, m, ds, dl, d, du, dw, x, batch_count, batch_stride, temp_buffer);       \
    }
    UT_GPSV_INTERLEAVED_BATCH_API(float, s)
    UT_GPSV_INTERLEAVED_BATCH_API(double, d)
    UT_GPSV_INTERLEAVED_BATCH_API(rocsparse_float_complex, c)
    UT_GPSV_INTERLEAVED_BATCH_API(rocsparse_double_complex, z)
#undef UT_GPSV_INTERLEAVED_BATCH_API

    // The arguments of rocsparse_Xgpsv_interleaved_batch_buffer_size, in API order.
    template <typename T>
    struct gpsv_interleaved_batch_buffer_size_args
    {
        rocsparse_handle               handle;
        rocsparse_gpsv_interleaved_alg alg;
        rocsparse_int                  m;
        const T*                       ds;
        const T*                       dl;
        const T*                       d;
        const T*                       du;
        const T*                       dw;
        const T*                       x;
        rocsparse_int                  batch_count;
        rocsparse_int                  batch_stride;
        size_t*                        buffer_size;

        rocsparse_status call() const
        {
            return gpsv_interleaved_batch_buffer_size_api<T>(
                handle, alg, m, ds, dl, d, du, dw, x, batch_count, batch_stride, buffer_size);
        }
    };

    // The arguments of rocsparse_Xgpsv_interleaved_batch, in API order.
    template <typename T>
    struct gpsv_interleaved_batch_args
    {
        rocsparse_handle               handle;
        rocsparse_gpsv_interleaved_alg alg;
        rocsparse_int                  m;
        T*                             ds;
        T*                             dl;
        T*                             d;
        T*                             du;
        T*                             dw;
        T*                             x;
        rocsparse_int                  batch_count;
        rocsparse_int                  batch_stride;
        void*                          temp_buffer;

        rocsparse_status call() const
        {
            return gpsv_interleaved_batch_api<T>(
                handle, alg, m, ds, dl, d, du, dw, x, batch_count, batch_stride, temp_buffer);
        }
    };

    template <typename T>
    class GpsvInterleavedBatchBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        gpsv_interleaved_batch_buffer_size_args<T> valid_gpsv_interleaved_batch_buffer_size{};
        gpsv_interleaved_batch_args<T>             valid_gpsv_interleaved_batch{};

        void SetUp() override
        {
            valid_gpsv_interleaved_batch_buffer_size.handle = local_handle;
            valid_gpsv_interleaved_batch_buffer_size.alg = rocsparse_gpsv_interleaved_alg_default;
            valid_gpsv_interleaved_batch_buffer_size.m   = safe_size;
            valid_gpsv_interleaved_batch_buffer_size.ds  = fake_pointer<const T*>();
            valid_gpsv_interleaved_batch_buffer_size.dl  = fake_pointer<const T*>();
            valid_gpsv_interleaved_batch_buffer_size.d   = fake_pointer<const T*>();
            valid_gpsv_interleaved_batch_buffer_size.du  = fake_pointer<const T*>();
            valid_gpsv_interleaved_batch_buffer_size.dw  = fake_pointer<const T*>();
            valid_gpsv_interleaved_batch_buffer_size.x   = fake_pointer<const T*>();
            valid_gpsv_interleaved_batch_buffer_size.batch_count  = safe_size;
            valid_gpsv_interleaved_batch_buffer_size.batch_stride = safe_size;
            valid_gpsv_interleaved_batch_buffer_size.buffer_size  = fake_pointer<size_t*>();

            valid_gpsv_interleaved_batch.handle       = local_handle;
            valid_gpsv_interleaved_batch.alg          = rocsparse_gpsv_interleaved_alg_default;
            valid_gpsv_interleaved_batch.m            = safe_size;
            valid_gpsv_interleaved_batch.ds           = fake_pointer<T*>();
            valid_gpsv_interleaved_batch.dl           = fake_pointer<T*>();
            valid_gpsv_interleaved_batch.d            = fake_pointer<T*>();
            valid_gpsv_interleaved_batch.du           = fake_pointer<T*>();
            valid_gpsv_interleaved_batch.dw           = fake_pointer<T*>();
            valid_gpsv_interleaved_batch.x            = fake_pointer<T*>();
            valid_gpsv_interleaved_batch.batch_count  = safe_size;
            valid_gpsv_interleaved_batch.batch_stride = safe_size;
            valid_gpsv_interleaved_batch.temp_buffer  = fake_pointer();
        }

        // Every argument of rocsparse_Xgpsv_interleaved_batch_buffer_size, in API order.
        static std::vector<bad_arg_case<gpsv_interleaved_batch_buffer_size_args<T>>>
            gpsv_interleaved_batch_buffer_size_cases()
        {
            using args = gpsv_interleaved_batch_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alg", 1, [](args& a) { a.alg = static_cast<rocsparse_gpsv_interleaved_alg>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"m", 2, [](args& a) { a.m = 2; }, rocsparse_status_invalid_size},
                {"ds", 3, [](args& a) { a.ds = nullptr; }, rocsparse_status_invalid_pointer},
                {"dl", 4, [](args& a) { a.dl = nullptr; }, rocsparse_status_invalid_pointer},
                {"d", 5, [](args& a) { a.d = nullptr; }, rocsparse_status_invalid_pointer},
                {"du", 6, [](args& a) { a.du = nullptr; }, rocsparse_status_invalid_pointer},
                {"dw", 7, [](args& a) { a.dw = nullptr; }, rocsparse_status_invalid_pointer},
                {"x", 8, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 9, [](args& a) { a.batch_count = -1; }, rocsparse_status_invalid_size},
                {"batch_stride", 10, [](args& a) { a.batch_stride = -1; }, rocsparse_status_invalid_size},
                {"batch_stride", 10, [](args& a) { a.batch_count = 4; a.batch_stride = 2; }, rocsparse_status_invalid_size},
                {"buffer_size", 11, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xgpsv_interleaved_batch, in API order.
        static std::vector<bad_arg_case<gpsv_interleaved_batch_args<T>>>
            gpsv_interleaved_batch_cases()
        {
            using args = gpsv_interleaved_batch_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alg", 1, [](args& a) { a.alg = static_cast<rocsparse_gpsv_interleaved_alg>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"m", 2, [](args& a) { a.m = 2; }, rocsparse_status_invalid_size},
                {"ds", 3, [](args& a) { a.ds = nullptr; }, rocsparse_status_invalid_pointer},
                {"dl", 4, [](args& a) { a.dl = nullptr; }, rocsparse_status_invalid_pointer},
                {"d", 5, [](args& a) { a.d = nullptr; }, rocsparse_status_invalid_pointer},
                {"du", 6, [](args& a) { a.du = nullptr; }, rocsparse_status_invalid_pointer},
                {"dw", 7, [](args& a) { a.dw = nullptr; }, rocsparse_status_invalid_pointer},
                {"x", 8, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 9, [](args& a) { a.batch_count = -1; }, rocsparse_status_invalid_size},
                {"batch_stride", 10, [](args& a) { a.batch_stride = -1; }, rocsparse_status_invalid_size},
                {"batch_stride", 10, [](args& a) { a.batch_count = 4; a.batch_stride = 2; }, rocsparse_status_invalid_size},
                {"temp_buffer", 11, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(GpsvInterleavedBatchBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(GpsvInterleavedBatchBadArg, gpsv_interleaved_batch_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::gpsv_interleaved_batch_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gpsv_interleaved_batch_buffer_size_args<TypeParam> args
                = this->valid_gpsv_interleaved_batch_buffer_size;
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

    TYPED_TEST_P(GpsvInterleavedBatchBadArg, gpsv_interleaved_batch_invalid_argument)
    {
        for(const auto& c : TestFixture::gpsv_interleaved_batch_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gpsv_interleaved_batch_args<TypeParam> args = this->valid_gpsv_interleaved_batch;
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

    REGISTER_TYPED_TEST_SUITE_P(GpsvInterleavedBatchBadArg,
                                gpsv_interleaved_batch_buffer_size_invalid_argument,
                                gpsv_interleaved_batch_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   GpsvInterleavedBatchBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
