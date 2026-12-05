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
// Bad-argument unit tests of the conversion of a CSR matrix to a HYB matrix:
//
//   rocsparse_Xcsr2hyb
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csr2hyb.cpp, which was driven by the YAML integration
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
    rocsparse_status csr2hyb_api(rocsparse_handle        handle,
                                 rocsparse_int           m,
                                 rocsparse_int           n,
                                 rocsparse_mat_descr     descr,
                                 const T*                csr_val,
                                 const rocsparse_int*    csr_row_ptr,
                                 const rocsparse_int*    csr_col_ind,
                                 rocsparse_hyb_mat       hyb,
                                 rocsparse_int           user_ell_width,
                                 rocsparse_hyb_partition partition_type);

#define UT_CSR2HYB_API(T, PFX)                                                     \
    template <>                                                                    \
    inline rocsparse_status csr2hyb_api<T>(rocsparse_handle        handle,         \
                                           rocsparse_int           m,              \
                                           rocsparse_int           n,              \
                                           rocsparse_mat_descr     descr,          \
                                           const T*                csr_val,        \
                                           const rocsparse_int*    csr_row_ptr,    \
                                           const rocsparse_int*    csr_col_ind,    \
                                           rocsparse_hyb_mat       hyb,            \
                                           rocsparse_int           user_ell_width, \
                                           rocsparse_hyb_partition partition_type) \
    {                                                                              \
        return rocsparse_##PFX##csr2hyb(handle,                                    \
                                        m,                                         \
                                        n,                                         \
                                        descr,                                     \
                                        csr_val,                                   \
                                        csr_row_ptr,                               \
                                        csr_col_ind,                               \
                                        hyb,                                       \
                                        user_ell_width,                            \
                                        partition_type);                           \
    }
    UT_CSR2HYB_API(float, s)
    UT_CSR2HYB_API(double, d)
    UT_CSR2HYB_API(rocsparse_float_complex, c)
    UT_CSR2HYB_API(rocsparse_double_complex, z)
#undef UT_CSR2HYB_API

    // The arguments of rocsparse_Xcsr2hyb, in API order.
    template <typename T>
    struct csr2hyb_args
    {
        rocsparse_handle        handle;
        rocsparse_int           m;
        rocsparse_int           n;
        rocsparse_mat_descr     descr;
        const T*                csr_val;
        const rocsparse_int*    csr_row_ptr;
        const rocsparse_int*    csr_col_ind;
        rocsparse_hyb_mat       hyb;
        rocsparse_int           user_ell_width;
        rocsparse_hyb_partition partition_type;

        rocsparse_status call() const
        {
            return csr2hyb_api<T>(handle,
                                  m,
                                  n,
                                  descr,
                                  csr_val,
                                  csr_row_ptr,
                                  csr_col_ind,
                                  hyb,
                                  user_ell_width,
                                  partition_type);
        }
    };

    template <typename T>
    class Csr2hybBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_hyb_mat   local_hyb;

        // The library reads these arrays during the validation: they are real device arrays
        // (a ramp 0, 1, 2, ... for the indices and zeros for the values) instead of a fake address.
        rocsparse_int*          dev_ramp   = nullptr;
        void*                   dev_zeros  = nullptr;
        static constexpr size_t zeros_size = 1 << 20;

        // Arguments that pass validation, one set per phase.
        csr2hyb_args<T> valid_csr2hyb{};

        void SetUp() override
        {
            valid_csr2hyb.handle         = local_handle;
            valid_csr2hyb.m              = safe_size;
            valid_csr2hyb.n              = safe_size;
            valid_csr2hyb.descr          = local_descr;
            valid_csr2hyb.csr_val        = fake_pointer<const T*>();
            valid_csr2hyb.csr_row_ptr    = fake_pointer<const rocsparse_int*>();
            valid_csr2hyb.csr_col_ind    = fake_pointer<const rocsparse_int*>();
            valid_csr2hyb.hyb            = local_hyb;
            valid_csr2hyb.user_ell_width = safe_size;
            valid_csr2hyb.partition_type = rocsparse_hyb_partition_auto;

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
            valid_csr2hyb.csr_row_ptr = static_cast<decltype(valid_csr2hyb.csr_row_ptr)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xcsr2hyb, in API order, except user_ell_width: only validated for the user partition, and against the data: see reject_invalid_user_ell_width.
        static std::vector<bad_arg_case<csr2hyb_args<T>>> csr2hyb_cases()
        {
            using args = csr2hyb_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"descr", 3, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 4, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 5, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 6, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"hyb", 7, [](args& a) { a.hyb = nullptr; }, rocsparse_status_invalid_pointer},
                {"partition_type", 9, [](args& a) { a.partition_type = static_cast<rocsparse_hyb_partition>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csr2hybBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csr2hybBadArg, csr2hyb_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2hyb_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2hyb_args<TypeParam> args = this->valid_csr2hyb;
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

    // user_ell_width is only validated for the user partition, and against the number of nonzeros
    // read from the row pointer. The library returns the status without recording an argument.
    TYPED_TEST_P(Csr2hybBadArg, reject_invalid_user_ell_width)
    {
        for(const rocsparse_int width : {-1, 1000})
        {
            SCOPED_TRACE(::testing::Message() << "user_ell_width " << width);
            auto args           = this->valid_csr2hyb;
            args.partition_type = rocsparse_hyb_partition_user;
            args.user_ell_width = width;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_value);
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(Csr2hybBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_csr2hyb.call(), rocsparse_status_requires_sorted_storage);
    }

    // The widths the user partition accepts run from 0 (the ELL part is empty and every nonzero goes
    // to the COO part) to 2 * (nnz - 1) / m + 1, the largest width allowed for the matrix below, and
    // the next width is rejected. These calls convert, so unlike the calls above they need a small
    // matrix in device memory: the identity of size 2 (nnz = 2, so the largest width is 2).
    TYPED_TEST_P(Csr2hybBadArg, user_ell_width_range)
    {
        const rocsparse_ut::device_vector<rocsparse_int> row_ptr(
            std::vector<rocsparse_int>{0, 1, 2});
        const rocsparse_ut::device_vector<rocsparse_int> col_ind(std::vector<rocsparse_int>{0, 1});

        auto args           = this->valid_csr2hyb;
        args.m              = 2;
        args.n              = 2;
        args.csr_val        = static_cast<const TypeParam*>(this->dev_zeros);
        args.csr_row_ptr    = row_ptr;
        args.csr_col_ind    = col_ind;
        args.partition_type = rocsparse_hyb_partition_user;

        for(const rocsparse_int width : {0, 2})
        {
            SCOPED_TRACE(::testing::Message() << "accepted user_ell_width " << width);
            args.user_ell_width           = width;
            const rocsparse_status status = args.call();
            ASSERT_EQ(status, rocsparse_status_success)
                << "returned " << rocsparse_get_status_name(status);
        }

        args.user_ell_width           = 3;
        const rocsparse_status status = args.call();
        ASSERT_EQ(status, rocsparse_status_invalid_value)
            << "returned " << rocsparse_get_status_name(status);
    }

    REGISTER_TYPED_TEST_SUITE_P(Csr2hybBadArg,
                                csr2hyb_invalid_argument,
                                reject_invalid_user_ell_width,
                                require_sorted_storage,
                                user_ell_width_range);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csr2hybBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
