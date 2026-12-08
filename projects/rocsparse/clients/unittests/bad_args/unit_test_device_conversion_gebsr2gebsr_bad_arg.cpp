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
// Bad-argument unit tests of the conversion of a general BSR matrix to a general BSR matrix:
//
//   rocsparse_Xgebsr2gebsr_buffer_size, rocsparse_gebsr2gebsr_nnz, rocsparse_Xgebsr2gebsr
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_gebsr2gebsr.cpp, which was driven by the YAML integration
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
    rocsparse_status gebsr2gebsr_buffer_size_api(rocsparse_handle     handle,
                                                 rocsparse_direction  dir,
                                                 rocsparse_int        mb,
                                                 rocsparse_int        nb,
                                                 rocsparse_int        nnzb,
                                                 rocsparse_mat_descr  descr_A,
                                                 const T*             bsr_val_A,
                                                 const rocsparse_int* bsr_row_ptr_A,
                                                 const rocsparse_int* bsr_col_ind_A,
                                                 rocsparse_int        row_block_dim_A,
                                                 rocsparse_int        col_block_dim_A,
                                                 rocsparse_int        row_block_dim_C,
                                                 rocsparse_int        col_block_dim_C,
                                                 size_t*              buffer_size);

    template <typename T>
    rocsparse_status gebsr2gebsr_api(rocsparse_handle     handle,
                                     rocsparse_direction  dir,
                                     rocsparse_int        mb,
                                     rocsparse_int        nb,
                                     rocsparse_int        nnzb,
                                     rocsparse_mat_descr  descr_A,
                                     const T*             bsr_val_A,
                                     const rocsparse_int* bsr_row_ptr_A,
                                     const rocsparse_int* bsr_col_ind_A,
                                     rocsparse_int        row_block_dim_A,
                                     rocsparse_int        col_block_dim_A,
                                     rocsparse_mat_descr  descr_C,
                                     T*                   bsr_val_C,
                                     rocsparse_int*       bsr_row_ptr_C,
                                     rocsparse_int*       bsr_col_ind_C,
                                     rocsparse_int        row_block_dim_C,
                                     rocsparse_int        col_block_dim_C,
                                     void*                temp_buffer);

#define UT_GEBSR2GEBSR_API(T, PFX)                                                               \
    template <>                                                                                  \
    inline rocsparse_status gebsr2gebsr_buffer_size_api<T>(rocsparse_handle     handle,          \
                                                           rocsparse_direction  dir,             \
                                                           rocsparse_int        mb,              \
                                                           rocsparse_int        nb,              \
                                                           rocsparse_int        nnzb,            \
                                                           rocsparse_mat_descr  descr_A,         \
                                                           const T*             bsr_val_A,       \
                                                           const rocsparse_int* bsr_row_ptr_A,   \
                                                           const rocsparse_int* bsr_col_ind_A,   \
                                                           rocsparse_int        row_block_dim_A, \
                                                           rocsparse_int        col_block_dim_A, \
                                                           rocsparse_int        row_block_dim_C, \
                                                           rocsparse_int        col_block_dim_C, \
                                                           size_t*              buffer_size)     \
    {                                                                                            \
        return rocsparse_##PFX##gebsr2gebsr_buffer_size(handle,                                  \
                                                        dir,                                     \
                                                        mb,                                      \
                                                        nb,                                      \
                                                        nnzb,                                    \
                                                        descr_A,                                 \
                                                        bsr_val_A,                               \
                                                        bsr_row_ptr_A,                           \
                                                        bsr_col_ind_A,                           \
                                                        row_block_dim_A,                         \
                                                        col_block_dim_A,                         \
                                                        row_block_dim_C,                         \
                                                        col_block_dim_C,                         \
                                                        buffer_size);                            \
    }                                                                                            \
    template <>                                                                                  \
    inline rocsparse_status gebsr2gebsr_api<T>(rocsparse_handle     handle,                      \
                                               rocsparse_direction  dir,                         \
                                               rocsparse_int        mb,                          \
                                               rocsparse_int        nb,                          \
                                               rocsparse_int        nnzb,                        \
                                               rocsparse_mat_descr  descr_A,                     \
                                               const T*             bsr_val_A,                   \
                                               const rocsparse_int* bsr_row_ptr_A,               \
                                               const rocsparse_int* bsr_col_ind_A,               \
                                               rocsparse_int        row_block_dim_A,             \
                                               rocsparse_int        col_block_dim_A,             \
                                               rocsparse_mat_descr  descr_C,                     \
                                               T*                   bsr_val_C,                   \
                                               rocsparse_int*       bsr_row_ptr_C,               \
                                               rocsparse_int*       bsr_col_ind_C,               \
                                               rocsparse_int        row_block_dim_C,             \
                                               rocsparse_int        col_block_dim_C,             \
                                               void*                temp_buffer)                 \
    {                                                                                            \
        return rocsparse_##PFX##gebsr2gebsr(handle,                                              \
                                            dir,                                                 \
                                            mb,                                                  \
                                            nb,                                                  \
                                            nnzb,                                                \
                                            descr_A,                                             \
                                            bsr_val_A,                                           \
                                            bsr_row_ptr_A,                                       \
                                            bsr_col_ind_A,                                       \
                                            row_block_dim_A,                                     \
                                            col_block_dim_A,                                     \
                                            descr_C,                                             \
                                            bsr_val_C,                                           \
                                            bsr_row_ptr_C,                                       \
                                            bsr_col_ind_C,                                       \
                                            row_block_dim_C,                                     \
                                            col_block_dim_C,                                     \
                                            temp_buffer);                                        \
    }
    UT_GEBSR2GEBSR_API(float, s)
    UT_GEBSR2GEBSR_API(double, d)
    UT_GEBSR2GEBSR_API(rocsparse_float_complex, c)
    UT_GEBSR2GEBSR_API(rocsparse_double_complex, z)
#undef UT_GEBSR2GEBSR_API

    // The arguments of rocsparse_Xgebsr2gebsr_buffer_size, in API order.
    template <typename T>
    struct gebsr2gebsr_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        rocsparse_mat_descr  descr_A;
        const T*             bsr_val_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        rocsparse_int        row_block_dim_A;
        rocsparse_int        col_block_dim_A;
        rocsparse_int        row_block_dim_C;
        rocsparse_int        col_block_dim_C;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return gebsr2gebsr_buffer_size_api<T>(handle,
                                                  dir,
                                                  mb,
                                                  nb,
                                                  nnzb,
                                                  descr_A,
                                                  bsr_val_A,
                                                  bsr_row_ptr_A,
                                                  bsr_col_ind_A,
                                                  row_block_dim_A,
                                                  col_block_dim_A,
                                                  row_block_dim_C,
                                                  col_block_dim_C,
                                                  buffer_size);
        }
    };

    // The arguments of rocsparse_gebsr2gebsr_nnz, in API order.
    struct gebsr2gebsr_nnz_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        rocsparse_mat_descr  descr_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        rocsparse_int        row_block_dim_A;
        rocsparse_int        col_block_dim_A;
        rocsparse_mat_descr  descr_C;
        rocsparse_int*       bsr_row_ptr_C;
        rocsparse_int        row_block_dim_C;
        rocsparse_int        col_block_dim_C;
        rocsparse_int*       nnz_total_dev_host_ptr;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_gebsr2gebsr_nnz(handle,
                                             dir,
                                             mb,
                                             nb,
                                             nnzb,
                                             descr_A,
                                             bsr_row_ptr_A,
                                             bsr_col_ind_A,
                                             row_block_dim_A,
                                             col_block_dim_A,
                                             descr_C,
                                             bsr_row_ptr_C,
                                             row_block_dim_C,
                                             col_block_dim_C,
                                             nnz_total_dev_host_ptr,
                                             temp_buffer);
        }
    };

    // The arguments of rocsparse_Xgebsr2gebsr, in API order.
    template <typename T>
    struct gebsr2gebsr_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        rocsparse_mat_descr  descr_A;
        const T*             bsr_val_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        rocsparse_int        row_block_dim_A;
        rocsparse_int        col_block_dim_A;
        rocsparse_mat_descr  descr_C;
        T*                   bsr_val_C;
        rocsparse_int*       bsr_row_ptr_C;
        rocsparse_int*       bsr_col_ind_C;
        rocsparse_int        row_block_dim_C;
        rocsparse_int        col_block_dim_C;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return gebsr2gebsr_api<T>(handle,
                                      dir,
                                      mb,
                                      nb,
                                      nnzb,
                                      descr_A,
                                      bsr_val_A,
                                      bsr_row_ptr_A,
                                      bsr_col_ind_A,
                                      row_block_dim_A,
                                      col_block_dim_A,
                                      descr_C,
                                      bsr_val_C,
                                      bsr_row_ptr_C,
                                      bsr_col_ind_C,
                                      row_block_dim_C,
                                      col_block_dim_C,
                                      temp_buffer);
        }
    };

    template <typename T>
    class Gebsr2gebsrBadArg : public ::testing::Test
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
        gebsr2gebsr_buffer_size_args<T> valid_gebsr2gebsr_buffer_size{};
        gebsr2gebsr_nnz_args            valid_gebsr2gebsr_nnz{};
        gebsr2gebsr_args<T>             valid_gebsr2gebsr{};

        void SetUp() override
        {
            valid_gebsr2gebsr_buffer_size.handle          = local_handle;
            valid_gebsr2gebsr_buffer_size.dir             = rocsparse_direction_row;
            valid_gebsr2gebsr_buffer_size.mb              = safe_size;
            valid_gebsr2gebsr_buffer_size.nb              = safe_size;
            valid_gebsr2gebsr_buffer_size.nnzb            = safe_size;
            valid_gebsr2gebsr_buffer_size.descr_A         = local_descr;
            valid_gebsr2gebsr_buffer_size.bsr_val_A       = fake_pointer<const T*>();
            valid_gebsr2gebsr_buffer_size.bsr_row_ptr_A   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsr_buffer_size.bsr_col_ind_A   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsr_buffer_size.row_block_dim_A = safe_size;
            valid_gebsr2gebsr_buffer_size.col_block_dim_A = safe_size;
            valid_gebsr2gebsr_buffer_size.row_block_dim_C = safe_size;
            valid_gebsr2gebsr_buffer_size.col_block_dim_C = safe_size;
            valid_gebsr2gebsr_buffer_size.buffer_size     = fake_pointer<size_t*>();

            valid_gebsr2gebsr_nnz.handle                 = local_handle;
            valid_gebsr2gebsr_nnz.dir                    = rocsparse_direction_row;
            valid_gebsr2gebsr_nnz.mb                     = safe_size;
            valid_gebsr2gebsr_nnz.nb                     = safe_size;
            valid_gebsr2gebsr_nnz.nnzb                   = safe_size;
            valid_gebsr2gebsr_nnz.descr_A                = local_descr;
            valid_gebsr2gebsr_nnz.bsr_row_ptr_A          = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsr_nnz.bsr_col_ind_A          = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsr_nnz.row_block_dim_A        = safe_size;
            valid_gebsr2gebsr_nnz.col_block_dim_A        = safe_size;
            valid_gebsr2gebsr_nnz.descr_C                = local_descr;
            valid_gebsr2gebsr_nnz.bsr_row_ptr_C          = fake_pointer<rocsparse_int*>();
            valid_gebsr2gebsr_nnz.row_block_dim_C        = safe_size;
            valid_gebsr2gebsr_nnz.col_block_dim_C        = safe_size;
            valid_gebsr2gebsr_nnz.nnz_total_dev_host_ptr = fake_pointer<rocsparse_int*>();
            valid_gebsr2gebsr_nnz.temp_buffer            = fake_pointer();

            valid_gebsr2gebsr.handle          = local_handle;
            valid_gebsr2gebsr.dir             = rocsparse_direction_row;
            valid_gebsr2gebsr.mb              = safe_size;
            valid_gebsr2gebsr.nb              = safe_size;
            valid_gebsr2gebsr.nnzb            = safe_size;
            valid_gebsr2gebsr.descr_A         = local_descr;
            valid_gebsr2gebsr.bsr_val_A       = fake_pointer<const T*>();
            valid_gebsr2gebsr.bsr_row_ptr_A   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsr.bsr_col_ind_A   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsr.row_block_dim_A = safe_size;
            valid_gebsr2gebsr.col_block_dim_A = safe_size;
            valid_gebsr2gebsr.descr_C         = local_descr;
            valid_gebsr2gebsr.bsr_val_C       = fake_pointer<T*>();
            valid_gebsr2gebsr.bsr_row_ptr_C   = fake_pointer<rocsparse_int*>();
            valid_gebsr2gebsr.bsr_col_ind_C   = fake_pointer<rocsparse_int*>();
            valid_gebsr2gebsr.row_block_dim_C = safe_size;
            valid_gebsr2gebsr.col_block_dim_C = safe_size;
            valid_gebsr2gebsr.temp_buffer     = fake_pointer();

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
            valid_gebsr2gebsr_nnz.bsr_row_ptr_C
                = static_cast<decltype(valid_gebsr2gebsr_nnz.bsr_row_ptr_C)>(dev_ramp);
            valid_gebsr2gebsr.bsr_row_ptr_C
                = static_cast<decltype(valid_gebsr2gebsr.bsr_row_ptr_C)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xgebsr2gebsr_buffer_size, in API order.
        static std::vector<bad_arg_case<gebsr2gebsr_buffer_size_args<T>>>
            gebsr2gebsr_buffer_size_cases()
        {
            using args = gebsr2gebsr_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 4, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 5, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val_A", 6, [](args& a) { a.bsr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_A", 7, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 8, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim_A", 9, [](args& a) { a.row_block_dim_A = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim_A", 10, [](args& a) { a.col_block_dim_A = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim_C", 11, [](args& a) { a.row_block_dim_C = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim_C", 12, [](args& a) { a.col_block_dim_C = -1; }, rocsparse_status_invalid_size},
                {"buffer_size", 13, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_gebsr2gebsr_nnz, in API order.
        static std::vector<bad_arg_case<gebsr2gebsr_nnz_args>> gebsr2gebsr_nnz_cases()
        {
            using args = gebsr2gebsr_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 4, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 5, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_A", 6, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 7, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim_A", 8, [](args& a) { a.row_block_dim_A = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim_A", 9, [](args& a) { a.col_block_dim_A = -1; }, rocsparse_status_invalid_size},
                {"descr_C", 10, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 11, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim_C", 12, [](args& a) { a.row_block_dim_C = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim_C", 13, [](args& a) { a.col_block_dim_C = -1; }, rocsparse_status_invalid_size},
                {"nnz_total_dev_host_ptr", 14, [](args& a) { a.nnz_total_dev_host_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 15, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xgebsr2gebsr, in API order.
        static std::vector<bad_arg_case<gebsr2gebsr_args<T>>> gebsr2gebsr_cases()
        {
            using args = gebsr2gebsr_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 4, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 5, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val_A", 6, [](args& a) { a.bsr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_A", 7, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 8, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim_A", 9, [](args& a) { a.row_block_dim_A = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim_A", 10, [](args& a) { a.col_block_dim_A = -1; }, rocsparse_status_invalid_size},
                {"descr_C", 11, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val_C", 12, [](args& a) { a.bsr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 13, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_C", 14, [](args& a) { a.bsr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim_C", 15, [](args& a) { a.row_block_dim_C = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim_C", 16, [](args& a) { a.col_block_dim_C = -1; }, rocsparse_status_invalid_size},
                {"temp_buffer", 17, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Gebsr2gebsrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Gebsr2gebsrBadArg, gebsr2gebsr_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::gebsr2gebsr_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gebsr2gebsr_buffer_size_args<TypeParam> args = this->valid_gebsr2gebsr_buffer_size;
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

    TYPED_TEST_P(Gebsr2gebsrBadArg, gebsr2gebsr_nnz_invalid_argument)
    {
        for(const auto& c : TestFixture::gebsr2gebsr_nnz_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gebsr2gebsr_nnz_args args = this->valid_gebsr2gebsr_nnz;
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

    TYPED_TEST_P(Gebsr2gebsrBadArg, gebsr2gebsr_invalid_argument)
    {
        for(const auto& c : TestFixture::gebsr2gebsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gebsr2gebsr_args<TypeParam> args = this->valid_gebsr2gebsr;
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
    TYPED_TEST_P(Gebsr2gebsrBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_gebsr2gebsr_buffer_size.call(),
                  rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_gebsr2gebsr_nnz.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_gebsr2gebsr.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Gebsr2gebsrBadArg,
                                gebsr2gebsr_buffer_size_invalid_argument,
                                gebsr2gebsr_nnz_invalid_argument,
                                gebsr2gebsr_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Gebsr2gebsrBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
