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
// Bad-argument unit tests of the pruning of a CSR matrix:
//
//   rocsparse_Xprune_csr2csr_buffer_size, rocsparse_Xprune_csr2csr_nnz, rocsparse_Xprune_csr2csr
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_prune_csr2csr.cpp, which was driven by the YAML integration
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
    rocsparse_status prune_csr2csr_buffer_size_api(rocsparse_handle     handle,
                                                   rocsparse_int        m,
                                                   rocsparse_int        n,
                                                   rocsparse_int        nnz_A,
                                                   rocsparse_mat_descr  csr_descr_A,
                                                   const T*             csr_val_A,
                                                   const rocsparse_int* csr_row_ptr_A,
                                                   const rocsparse_int* csr_col_ind_A,
                                                   const T*             threshold,
                                                   rocsparse_mat_descr  csr_descr_C,
                                                   const T*             csr_val_C,
                                                   const rocsparse_int* csr_row_ptr_C,
                                                   const rocsparse_int* csr_col_ind_C,
                                                   size_t*              buffer_size);

    template <typename T>
    rocsparse_status prune_csr2csr_nnz_api(rocsparse_handle     handle,
                                           rocsparse_int        m,
                                           rocsparse_int        n,
                                           rocsparse_int        nnz_A,
                                           rocsparse_mat_descr  csr_descr_A,
                                           const T*             csr_val_A,
                                           const rocsparse_int* csr_row_ptr_A,
                                           const rocsparse_int* csr_col_ind_A,
                                           const T*             threshold,
                                           rocsparse_mat_descr  csr_descr_C,
                                           rocsparse_int*       csr_row_ptr_C,
                                           rocsparse_int*       nnz_total_dev_host_ptr,
                                           void*                temp_buffer);

    template <typename T>
    rocsparse_status prune_csr2csr_api(rocsparse_handle     handle,
                                       rocsparse_int        m,
                                       rocsparse_int        n,
                                       rocsparse_int        nnz_A,
                                       rocsparse_mat_descr  csr_descr_A,
                                       const T*             csr_val_A,
                                       const rocsparse_int* csr_row_ptr_A,
                                       const rocsparse_int* csr_col_ind_A,
                                       const T*             threshold,
                                       rocsparse_mat_descr  csr_descr_C,
                                       T*                   csr_val_C,
                                       const rocsparse_int* csr_row_ptr_C,
                                       rocsparse_int*       csr_col_ind_C,
                                       void*                temp_buffer);

#define UT_PRUNE_CSR2CSR_API(T, PFX)                                                              \
    template <>                                                                                   \
    inline rocsparse_status prune_csr2csr_buffer_size_api<T>(rocsparse_handle     handle,         \
                                                             rocsparse_int        m,              \
                                                             rocsparse_int        n,              \
                                                             rocsparse_int        nnz_A,          \
                                                             rocsparse_mat_descr  csr_descr_A,    \
                                                             const T*             csr_val_A,      \
                                                             const rocsparse_int* csr_row_ptr_A,  \
                                                             const rocsparse_int* csr_col_ind_A,  \
                                                             const T*             threshold,      \
                                                             rocsparse_mat_descr  csr_descr_C,    \
                                                             const T*             csr_val_C,      \
                                                             const rocsparse_int* csr_row_ptr_C,  \
                                                             const rocsparse_int* csr_col_ind_C,  \
                                                             size_t*              buffer_size)    \
    {                                                                                             \
        return rocsparse_##PFX##prune_csr2csr_buffer_size(handle,                                 \
                                                          m,                                      \
                                                          n,                                      \
                                                          nnz_A,                                  \
                                                          csr_descr_A,                            \
                                                          csr_val_A,                              \
                                                          csr_row_ptr_A,                          \
                                                          csr_col_ind_A,                          \
                                                          threshold,                              \
                                                          csr_descr_C,                            \
                                                          csr_val_C,                              \
                                                          csr_row_ptr_C,                          \
                                                          csr_col_ind_C,                          \
                                                          buffer_size);                           \
    }                                                                                             \
    template <>                                                                                   \
    inline rocsparse_status prune_csr2csr_nnz_api<T>(rocsparse_handle     handle,                 \
                                                     rocsparse_int        m,                      \
                                                     rocsparse_int        n,                      \
                                                     rocsparse_int        nnz_A,                  \
                                                     rocsparse_mat_descr  csr_descr_A,            \
                                                     const T*             csr_val_A,              \
                                                     const rocsparse_int* csr_row_ptr_A,          \
                                                     const rocsparse_int* csr_col_ind_A,          \
                                                     const T*             threshold,              \
                                                     rocsparse_mat_descr  csr_descr_C,            \
                                                     rocsparse_int*       csr_row_ptr_C,          \
                                                     rocsparse_int*       nnz_total_dev_host_ptr, \
                                                     void*                temp_buffer)            \
    {                                                                                             \
        return rocsparse_##PFX##prune_csr2csr_nnz(handle,                                         \
                                                  m,                                              \
                                                  n,                                              \
                                                  nnz_A,                                          \
                                                  csr_descr_A,                                    \
                                                  csr_val_A,                                      \
                                                  csr_row_ptr_A,                                  \
                                                  csr_col_ind_A,                                  \
                                                  threshold,                                      \
                                                  csr_descr_C,                                    \
                                                  csr_row_ptr_C,                                  \
                                                  nnz_total_dev_host_ptr,                         \
                                                  temp_buffer);                                   \
    }                                                                                             \
    template <>                                                                                   \
    inline rocsparse_status prune_csr2csr_api<T>(rocsparse_handle     handle,                     \
                                                 rocsparse_int        m,                          \
                                                 rocsparse_int        n,                          \
                                                 rocsparse_int        nnz_A,                      \
                                                 rocsparse_mat_descr  csr_descr_A,                \
                                                 const T*             csr_val_A,                  \
                                                 const rocsparse_int* csr_row_ptr_A,              \
                                                 const rocsparse_int* csr_col_ind_A,              \
                                                 const T*             threshold,                  \
                                                 rocsparse_mat_descr  csr_descr_C,                \
                                                 T*                   csr_val_C,                  \
                                                 const rocsparse_int* csr_row_ptr_C,              \
                                                 rocsparse_int*       csr_col_ind_C,              \
                                                 void*                temp_buffer)                \
    {                                                                                             \
        return rocsparse_##PFX##prune_csr2csr(handle,                                             \
                                              m,                                                  \
                                              n,                                                  \
                                              nnz_A,                                              \
                                              csr_descr_A,                                        \
                                              csr_val_A,                                          \
                                              csr_row_ptr_A,                                      \
                                              csr_col_ind_A,                                      \
                                              threshold,                                          \
                                              csr_descr_C,                                        \
                                              csr_val_C,                                          \
                                              csr_row_ptr_C,                                      \
                                              csr_col_ind_C,                                      \
                                              temp_buffer);                                       \
    }
    UT_PRUNE_CSR2CSR_API(float, s)
    UT_PRUNE_CSR2CSR_API(double, d)
#undef UT_PRUNE_CSR2CSR_API

    // The arguments of rocsparse_Xprune_csr2csr_buffer_size, in API order.
    template <typename T>
    struct prune_csr2csr_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz_A;
        rocsparse_mat_descr  csr_descr_A;
        const T*             csr_val_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        const T*             threshold;
        rocsparse_mat_descr  csr_descr_C;
        const T*             csr_val_C;
        const rocsparse_int* csr_row_ptr_C;
        const rocsparse_int* csr_col_ind_C;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return prune_csr2csr_buffer_size_api<T>(handle,
                                                    m,
                                                    n,
                                                    nnz_A,
                                                    csr_descr_A,
                                                    csr_val_A,
                                                    csr_row_ptr_A,
                                                    csr_col_ind_A,
                                                    threshold,
                                                    csr_descr_C,
                                                    csr_val_C,
                                                    csr_row_ptr_C,
                                                    csr_col_ind_C,
                                                    buffer_size);
        }
    };

    // The arguments of rocsparse_Xprune_csr2csr_nnz, in API order.
    template <typename T>
    struct prune_csr2csr_nnz_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz_A;
        rocsparse_mat_descr  csr_descr_A;
        const T*             csr_val_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        const T*             threshold;
        rocsparse_mat_descr  csr_descr_C;
        rocsparse_int*       csr_row_ptr_C;
        rocsparse_int*       nnz_total_dev_host_ptr;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return prune_csr2csr_nnz_api<T>(handle,
                                            m,
                                            n,
                                            nnz_A,
                                            csr_descr_A,
                                            csr_val_A,
                                            csr_row_ptr_A,
                                            csr_col_ind_A,
                                            threshold,
                                            csr_descr_C,
                                            csr_row_ptr_C,
                                            nnz_total_dev_host_ptr,
                                            temp_buffer);
        }
    };

    // The arguments of rocsparse_Xprune_csr2csr, in API order.
    template <typename T>
    struct prune_csr2csr_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz_A;
        rocsparse_mat_descr  csr_descr_A;
        const T*             csr_val_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        const T*             threshold;
        rocsparse_mat_descr  csr_descr_C;
        T*                   csr_val_C;
        const rocsparse_int* csr_row_ptr_C;
        rocsparse_int*       csr_col_ind_C;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return prune_csr2csr_api<T>(handle,
                                        m,
                                        n,
                                        nnz_A,
                                        csr_descr_A,
                                        csr_val_A,
                                        csr_row_ptr_A,
                                        csr_col_ind_A,
                                        threshold,
                                        csr_descr_C,
                                        csr_val_C,
                                        csr_row_ptr_C,
                                        csr_col_ind_C,
                                        temp_buffer);
        }
    };

    template <typename T>
    class PruneCsr2csrBadArg : public ::testing::Test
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
        prune_csr2csr_buffer_size_args<T> valid_prune_csr2csr_buffer_size{};
        prune_csr2csr_nnz_args<T>         valid_prune_csr2csr_nnz{};
        prune_csr2csr_args<T>             valid_prune_csr2csr{};

        void SetUp() override
        {
            valid_prune_csr2csr_buffer_size.handle        = local_handle;
            valid_prune_csr2csr_buffer_size.m             = safe_size;
            valid_prune_csr2csr_buffer_size.n             = safe_size;
            valid_prune_csr2csr_buffer_size.nnz_A         = safe_size;
            valid_prune_csr2csr_buffer_size.csr_descr_A   = local_descr;
            valid_prune_csr2csr_buffer_size.csr_val_A     = fake_pointer<const T*>();
            valid_prune_csr2csr_buffer_size.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr_buffer_size.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr_buffer_size.threshold     = fake_pointer<const T*>();
            valid_prune_csr2csr_buffer_size.csr_descr_C   = local_descr;
            valid_prune_csr2csr_buffer_size.csr_val_C     = fake_pointer<const T*>();
            valid_prune_csr2csr_buffer_size.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr_buffer_size.csr_col_ind_C = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr_buffer_size.buffer_size   = fake_pointer<size_t*>();

            valid_prune_csr2csr_nnz.handle                 = local_handle;
            valid_prune_csr2csr_nnz.m                      = safe_size;
            valid_prune_csr2csr_nnz.n                      = safe_size;
            valid_prune_csr2csr_nnz.nnz_A                  = safe_size;
            valid_prune_csr2csr_nnz.csr_descr_A            = local_descr;
            valid_prune_csr2csr_nnz.csr_val_A              = fake_pointer<const T*>();
            valid_prune_csr2csr_nnz.csr_row_ptr_A          = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr_nnz.csr_col_ind_A          = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr_nnz.threshold              = fake_pointer<const T*>();
            valid_prune_csr2csr_nnz.csr_descr_C            = local_descr;
            valid_prune_csr2csr_nnz.csr_row_ptr_C          = fake_pointer<rocsparse_int*>();
            valid_prune_csr2csr_nnz.nnz_total_dev_host_ptr = fake_pointer<rocsparse_int*>();
            valid_prune_csr2csr_nnz.temp_buffer            = fake_pointer();

            valid_prune_csr2csr.handle        = local_handle;
            valid_prune_csr2csr.m             = safe_size;
            valid_prune_csr2csr.n             = safe_size;
            valid_prune_csr2csr.nnz_A         = safe_size;
            valid_prune_csr2csr.csr_descr_A   = local_descr;
            valid_prune_csr2csr.csr_val_A     = fake_pointer<const T*>();
            valid_prune_csr2csr.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr.threshold     = fake_pointer<const T*>();
            valid_prune_csr2csr.csr_descr_C   = local_descr;
            valid_prune_csr2csr.csr_val_C     = fake_pointer<T*>();
            valid_prune_csr2csr.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_prune_csr2csr.csr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_prune_csr2csr.temp_buffer   = fake_pointer();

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
            valid_prune_csr2csr_buffer_size.csr_row_ptr_C
                = static_cast<decltype(valid_prune_csr2csr_buffer_size.csr_row_ptr_C)>(dev_ramp);
            valid_prune_csr2csr_nnz.csr_row_ptr_C
                = static_cast<decltype(valid_prune_csr2csr_nnz.csr_row_ptr_C)>(dev_ramp);
            valid_prune_csr2csr.csr_row_ptr_C
                = static_cast<decltype(valid_prune_csr2csr.csr_row_ptr_C)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xprune_csr2csr_buffer_size, in API order, except csr_val_C, csr_col_ind_C: unused by the buffer size computation, which always returns 0.
        static std::vector<bad_arg_case<prune_csr2csr_buffer_size_args<T>>>
            prune_csr2csr_buffer_size_cases()
        {
            using args = prune_csr2csr_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz_A", 3, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_descr_A", 4, [](args& a) { a.csr_descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_A", 5, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 6, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 7, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"threshold", 8, [](args& a) { a.threshold = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_descr_C", 9, [](args& a) { a.csr_descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 11, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 13, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xprune_csr2csr_nnz, in API order, except temp_buffer: currently unused: the buffer size is always 0, so a null buffer is valid (invalid_pointer is only returned when the buffer size is greater than 0).
        static std::vector<bad_arg_case<prune_csr2csr_nnz_args<T>>> prune_csr2csr_nnz_cases()
        {
            using args = prune_csr2csr_nnz_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz_A", 3, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_descr_A", 4, [](args& a) { a.csr_descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_A", 5, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 6, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 7, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"threshold", 8, [](args& a) { a.threshold = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_descr_C", 9, [](args& a) { a.csr_descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 10, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_total_dev_host_ptr", 11, [](args& a) { a.nnz_total_dev_host_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xprune_csr2csr, in API order, except temp_buffer: currently unused: the buffer size is always 0, so a null buffer is valid (invalid_pointer is only returned when the buffer size is greater than 0).
        static std::vector<bad_arg_case<prune_csr2csr_args<T>>> prune_csr2csr_cases()
        {
            using args = prune_csr2csr_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz_A", 3, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_descr_A", 4, [](args& a) { a.csr_descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_A", 5, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 6, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 7, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"threshold", 8, [](args& a) { a.threshold = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_descr_C", 9, [](args& a) { a.csr_descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val_C", 10, [](args& a) { a.csr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 11, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 12, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(PruneCsr2csrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(PruneCsr2csrBadArg, prune_csr2csr_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::prune_csr2csr_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            prune_csr2csr_buffer_size_args<TypeParam> args = this->valid_prune_csr2csr_buffer_size;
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

    TYPED_TEST_P(PruneCsr2csrBadArg, prune_csr2csr_nnz_invalid_argument)
    {
        for(const auto& c : TestFixture::prune_csr2csr_nnz_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            prune_csr2csr_nnz_args<TypeParam> args = this->valid_prune_csr2csr_nnz;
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

    TYPED_TEST_P(PruneCsr2csrBadArg, prune_csr2csr_invalid_argument)
    {
        for(const auto& c : TestFixture::prune_csr2csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            prune_csr2csr_args<TypeParam> args = this->valid_prune_csr2csr;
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
    TYPED_TEST_P(PruneCsr2csrBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_prune_csr2csr_buffer_size.call(),
                  rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_prune_csr2csr_nnz.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_prune_csr2csr.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(PruneCsr2csrBadArg,
                                prune_csr2csr_buffer_size_invalid_argument,
                                prune_csr2csr_nnz_invalid_argument,
                                prune_csr2csr_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   PruneCsr2csrBadArg,
                                   bad_arg_ut::real_precisions,
                                   bad_arg_ut::precision_name);
}
