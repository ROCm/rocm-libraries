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
// Bad-argument unit tests of the conversion of a CSR matrix to a general BSR matrix:
//
//   rocsparse_Xcsr2gebsr_buffer_size, rocsparse_csr2gebsr_nnz, rocsparse_Xcsr2gebsr
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csr2gebsr.cpp, which was driven by the YAML integration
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

#include <numeric>
#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status csr2gebsr_buffer_size_api(rocsparse_handle     handle,
                                               rocsparse_direction  dir,
                                               rocsparse_int        m,
                                               rocsparse_int        n,
                                               rocsparse_mat_descr  csr_descr,
                                               const T*             csr_val,
                                               const rocsparse_int* csr_row_ptr,
                                               const rocsparse_int* csr_col_ind,
                                               rocsparse_int        row_block_dim,
                                               rocsparse_int        col_block_dim,
                                               size_t*              buffer_size);

    template <typename T>
    rocsparse_status csr2gebsr_api(rocsparse_handle     handle,
                                   rocsparse_direction  dir,
                                   rocsparse_int        m,
                                   rocsparse_int        n,
                                   rocsparse_mat_descr  csr_descr,
                                   const T*             csr_val,
                                   const rocsparse_int* csr_row_ptr,
                                   const rocsparse_int* csr_col_ind,
                                   rocsparse_mat_descr  bsr_descr,
                                   T*                   bsr_val,
                                   rocsparse_int*       bsr_row_ptr,
                                   rocsparse_int*       bsr_col_ind,
                                   rocsparse_int        row_block_dim,
                                   rocsparse_int        col_block_dim,
                                   void*                temp_buffer);

#define UT_CSR2GEBSR_API(T, PFX)                                                             \
    template <>                                                                              \
    inline rocsparse_status csr2gebsr_buffer_size_api<T>(rocsparse_handle     handle,        \
                                                         rocsparse_direction  dir,           \
                                                         rocsparse_int        m,             \
                                                         rocsparse_int        n,             \
                                                         rocsparse_mat_descr  csr_descr,     \
                                                         const T*             csr_val,       \
                                                         const rocsparse_int* csr_row_ptr,   \
                                                         const rocsparse_int* csr_col_ind,   \
                                                         rocsparse_int        row_block_dim, \
                                                         rocsparse_int        col_block_dim, \
                                                         size_t*              buffer_size)   \
    {                                                                                        \
        return rocsparse_##PFX##csr2gebsr_buffer_size(handle,                                \
                                                      dir,                                   \
                                                      m,                                     \
                                                      n,                                     \
                                                      csr_descr,                             \
                                                      csr_val,                               \
                                                      csr_row_ptr,                           \
                                                      csr_col_ind,                           \
                                                      row_block_dim,                         \
                                                      col_block_dim,                         \
                                                      buffer_size);                          \
    }                                                                                        \
    template <>                                                                              \
    inline rocsparse_status csr2gebsr_api<T>(rocsparse_handle     handle,                    \
                                             rocsparse_direction  dir,                       \
                                             rocsparse_int        m,                         \
                                             rocsparse_int        n,                         \
                                             rocsparse_mat_descr  csr_descr,                 \
                                             const T*             csr_val,                   \
                                             const rocsparse_int* csr_row_ptr,               \
                                             const rocsparse_int* csr_col_ind,               \
                                             rocsparse_mat_descr  bsr_descr,                 \
                                             T*                   bsr_val,                   \
                                             rocsparse_int*       bsr_row_ptr,               \
                                             rocsparse_int*       bsr_col_ind,               \
                                             rocsparse_int        row_block_dim,             \
                                             rocsparse_int        col_block_dim,             \
                                             void*                temp_buffer)               \
    {                                                                                        \
        return rocsparse_##PFX##csr2gebsr(handle,                                            \
                                          dir,                                               \
                                          m,                                                 \
                                          n,                                                 \
                                          csr_descr,                                         \
                                          csr_val,                                           \
                                          csr_row_ptr,                                       \
                                          csr_col_ind,                                       \
                                          bsr_descr,                                         \
                                          bsr_val,                                           \
                                          bsr_row_ptr,                                       \
                                          bsr_col_ind,                                       \
                                          row_block_dim,                                     \
                                          col_block_dim,                                     \
                                          temp_buffer);                                      \
    }
    UT_CSR2GEBSR_API(float, s)
    UT_CSR2GEBSR_API(double, d)
    UT_CSR2GEBSR_API(rocsparse_float_complex, c)
    UT_CSR2GEBSR_API(rocsparse_double_complex, z)
#undef UT_CSR2GEBSR_API

    // The arguments of rocsparse_Xcsr2gebsr_buffer_size, in API order.
    template <typename T>
    struct csr2gebsr_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  csr_descr;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_int        row_block_dim;
        rocsparse_int        col_block_dim;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return csr2gebsr_buffer_size_api<T>(handle,
                                                dir,
                                                m,
                                                n,
                                                csr_descr,
                                                csr_val,
                                                csr_row_ptr,
                                                csr_col_ind,
                                                row_block_dim,
                                                col_block_dim,
                                                buffer_size);
        }
    };

    // The arguments of rocsparse_csr2gebsr_nnz, in API order.
    struct csr2gebsr_nnz_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  csr_descr;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_mat_descr  bsr_descr;
        rocsparse_int*       bsr_row_ptr;
        rocsparse_int        row_block_dim;
        rocsparse_int        col_block_dim;
        rocsparse_int*       bsr_nnz_devhost;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_csr2gebsr_nnz(handle,
                                           dir,
                                           m,
                                           n,
                                           csr_descr,
                                           csr_row_ptr,
                                           csr_col_ind,
                                           bsr_descr,
                                           bsr_row_ptr,
                                           row_block_dim,
                                           col_block_dim,
                                           bsr_nnz_devhost,
                                           temp_buffer);
        }
    };

    // The arguments of rocsparse_Xcsr2gebsr, in API order.
    template <typename T>
    struct csr2gebsr_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  csr_descr;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_mat_descr  bsr_descr;
        T*                   bsr_val;
        rocsparse_int*       bsr_row_ptr;
        rocsparse_int*       bsr_col_ind;
        rocsparse_int        row_block_dim;
        rocsparse_int        col_block_dim;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return csr2gebsr_api<T>(handle,
                                    dir,
                                    m,
                                    n,
                                    csr_descr,
                                    csr_val,
                                    csr_row_ptr,
                                    csr_col_ind,
                                    bsr_descr,
                                    bsr_val,
                                    bsr_row_ptr,
                                    bsr_col_ind,
                                    row_block_dim,
                                    col_block_dim,
                                    temp_buffer);
        }
    };

    template <typename T>
    class Csr2gebsrBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // The library reads these arrays during the validation: they are real device arrays
        // (a ramp 0, 1, 2, ... for the indices and zeros for the values) instead of a fake address.
        rocsparse_int*          dev_ramp   = nullptr;
        void*                   dev_zeros  = nullptr;
        static constexpr size_t zeros_size = 1 << 20;

        // Arguments that pass validation, one set per phase.
        csr2gebsr_buffer_size_args<T> valid_csr2gebsr_buffer_size{};
        csr2gebsr_nnz_args            valid_csr2gebsr_nnz{};
        csr2gebsr_args<T>             valid_csr2gebsr{};

        void SetUp() override
        {
            valid_csr2gebsr_buffer_size.handle        = local_handle;
            valid_csr2gebsr_buffer_size.dir           = rocsparse_direction_row;
            valid_csr2gebsr_buffer_size.m             = safe_size;
            valid_csr2gebsr_buffer_size.n             = safe_size;
            valid_csr2gebsr_buffer_size.csr_descr     = local_descr;
            valid_csr2gebsr_buffer_size.csr_val       = fake_pointer<const T*>();
            valid_csr2gebsr_buffer_size.csr_row_ptr   = fake_pointer<const rocsparse_int*>();
            valid_csr2gebsr_buffer_size.csr_col_ind   = fake_pointer<const rocsparse_int*>();
            valid_csr2gebsr_buffer_size.row_block_dim = safe_size;
            valid_csr2gebsr_buffer_size.col_block_dim = safe_size;
            valid_csr2gebsr_buffer_size.buffer_size   = fake_pointer<size_t*>();

            valid_csr2gebsr_nnz.handle          = local_handle;
            valid_csr2gebsr_nnz.dir             = rocsparse_direction_row;
            valid_csr2gebsr_nnz.m               = safe_size;
            valid_csr2gebsr_nnz.n               = safe_size;
            valid_csr2gebsr_nnz.csr_descr       = local_descr;
            valid_csr2gebsr_nnz.csr_row_ptr     = fake_pointer<const rocsparse_int*>();
            valid_csr2gebsr_nnz.csr_col_ind     = fake_pointer<const rocsparse_int*>();
            valid_csr2gebsr_nnz.bsr_descr       = local_descr;
            valid_csr2gebsr_nnz.bsr_row_ptr     = fake_pointer<rocsparse_int*>();
            valid_csr2gebsr_nnz.row_block_dim   = safe_size;
            valid_csr2gebsr_nnz.col_block_dim   = safe_size;
            valid_csr2gebsr_nnz.bsr_nnz_devhost = fake_pointer<rocsparse_int*>();
            valid_csr2gebsr_nnz.temp_buffer     = fake_pointer();

            valid_csr2gebsr.handle        = local_handle;
            valid_csr2gebsr.dir           = rocsparse_direction_row;
            valid_csr2gebsr.m             = safe_size;
            valid_csr2gebsr.n             = safe_size;
            valid_csr2gebsr.csr_descr     = local_descr;
            valid_csr2gebsr.csr_val       = fake_pointer<const T*>();
            valid_csr2gebsr.csr_row_ptr   = fake_pointer<const rocsparse_int*>();
            valid_csr2gebsr.csr_col_ind   = fake_pointer<const rocsparse_int*>();
            valid_csr2gebsr.bsr_descr     = local_descr;
            valid_csr2gebsr.bsr_val       = fake_pointer<T*>();
            valid_csr2gebsr.bsr_row_ptr   = fake_pointer<rocsparse_int*>();
            valid_csr2gebsr.bsr_col_ind   = fake_pointer<rocsparse_int*>();
            valid_csr2gebsr.row_block_dim = safe_size;
            valid_csr2gebsr.col_block_dim = safe_size;
            valid_csr2gebsr.temp_buffer   = fake_pointer();

            {
                std::vector<rocsparse_int> ramp(4 * safe_size + 1);
                std::iota(ramp.begin(), ramp.end(), 0);
                ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&dev_ramp),
                                    sizeof(rocsparse_int) * ramp.size()),
                          hipSuccess);
                ASSERT_EQ(hipMemcpy(dev_ramp,
                                    ramp.data(),
                                    sizeof(rocsparse_int) * ramp.size(),
                                    hipMemcpyHostToDevice),
                          hipSuccess);
                ASSERT_EQ(hipMalloc(&dev_zeros, zeros_size), hipSuccess);
                ASSERT_EQ(hipMemset(dev_zeros, 0, zeros_size), hipSuccess);
            }
            valid_csr2gebsr_buffer_size.csr_row_ptr
                = static_cast<decltype(valid_csr2gebsr_buffer_size.csr_row_ptr)>(dev_ramp);
            valid_csr2gebsr_nnz.csr_row_ptr
                = static_cast<decltype(valid_csr2gebsr_nnz.csr_row_ptr)>(dev_ramp);
            valid_csr2gebsr_nnz.bsr_row_ptr
                = static_cast<decltype(valid_csr2gebsr_nnz.bsr_row_ptr)>(dev_ramp);
            valid_csr2gebsr.csr_row_ptr
                = static_cast<decltype(valid_csr2gebsr.csr_row_ptr)>(dev_ramp);
            valid_csr2gebsr.bsr_row_ptr
                = static_cast<decltype(valid_csr2gebsr.bsr_row_ptr)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xcsr2gebsr_buffer_size, in API order.
        static std::vector<bad_arg_case<csr2gebsr_buffer_size_args<T>>>
            csr2gebsr_buffer_size_cases()
        {
            using args = csr2gebsr_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"csr_descr", 4, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 5, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 6, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 7, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim", 8, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 8, [](args& a) { a.row_block_dim = 0; }, rocsparse_status_invalid_size},
                {"col_block_dim", 9, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 9, [](args& a) { a.col_block_dim = 0; }, rocsparse_status_invalid_size},
                {"buffer_size", 10, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csr2gebsr_nnz, in API order, except temp_buffer: currently unused: the buffer size is always 0, so a null buffer is valid (invalid_pointer is only returned when the buffer size is greater than 0).
        static std::vector<bad_arg_case<csr2gebsr_nnz_args>> csr2gebsr_nnz_cases()
        {
            using args = csr2gebsr_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"csr_descr", 4, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 5, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 6, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_descr", 7, [](args& a) { a.bsr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 8, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim", 9, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 9, [](args& a) { a.row_block_dim = 0; }, rocsparse_status_invalid_size},
                {"col_block_dim", 10, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 10, [](args& a) { a.col_block_dim = 0; }, rocsparse_status_invalid_size},
                {"bsr_nnz_devhost", 11, [](args& a) { a.bsr_nnz_devhost = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsr2gebsr, in API order, except temp_buffer: currently unused: the buffer size is always 0, so a null buffer is valid (invalid_pointer is only returned when the buffer size is greater than 0).
        static std::vector<bad_arg_case<csr2gebsr_args<T>>> csr2gebsr_cases()
        {
            using args = csr2gebsr_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"csr_descr", 4, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 5, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 6, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 7, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_descr", 8, [](args& a) { a.bsr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 9, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 10, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 11, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim", 12, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 12, [](args& a) { a.row_block_dim = 0; }, rocsparse_status_invalid_size},
                {"col_block_dim", 13, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 13, [](args& a) { a.col_block_dim = 0; }, rocsparse_status_invalid_size},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csr2gebsrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csr2gebsrBadArg, csr2gebsr_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2gebsr_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2gebsr_buffer_size_args<TypeParam> args = this->valid_csr2gebsr_buffer_size;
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

    TYPED_TEST_P(Csr2gebsrBadArg, csr2gebsr_nnz_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2gebsr_nnz_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2gebsr_nnz_args args = this->valid_csr2gebsr_nnz;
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

    TYPED_TEST_P(Csr2gebsrBadArg, csr2gebsr_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2gebsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2gebsr_args<TypeParam> args = this->valid_csr2gebsr;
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

    // The matrix must be stored sorted.
    TYPED_TEST_P(Csr2gebsrBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_csr2gebsr_buffer_size.call(),
                  rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csr2gebsr_nnz.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csr2gebsr.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Csr2gebsrBadArg,
                                csr2gebsr_buffer_size_invalid_argument,
                                csr2gebsr_nnz_invalid_argument,
                                csr2gebsr_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csr2gebsrBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
