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
// Bad-argument unit tests of the conversion of a general BSR matrix to a CSR matrix:
//
//   rocsparse_Xgebsr2csr
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_gebsr2csr.cpp, which was driven by the YAML integration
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
    rocsparse_status gebsr2csr_api(rocsparse_handle     handle,
                                   rocsparse_direction  dir,
                                   rocsparse_int        mb,
                                   rocsparse_int        nb,
                                   rocsparse_mat_descr  bsr_descr,
                                   const T*             bsr_val,
                                   const rocsparse_int* bsr_row_ptr,
                                   const rocsparse_int* bsr_col_ind,
                                   rocsparse_int        row_block_dim,
                                   rocsparse_int        col_block_dim,
                                   rocsparse_mat_descr  csr_descr,
                                   T*                   csr_val,
                                   rocsparse_int*       csr_row_ptr,
                                   rocsparse_int*       csr_col_ind);

#define UT_GEBSR2CSR_API(T, PFX)                                                 \
    template <>                                                                  \
    inline rocsparse_status gebsr2csr_api<T>(rocsparse_handle     handle,        \
                                             rocsparse_direction  dir,           \
                                             rocsparse_int        mb,            \
                                             rocsparse_int        nb,            \
                                             rocsparse_mat_descr  bsr_descr,     \
                                             const T*             bsr_val,       \
                                             const rocsparse_int* bsr_row_ptr,   \
                                             const rocsparse_int* bsr_col_ind,   \
                                             rocsparse_int        row_block_dim, \
                                             rocsparse_int        col_block_dim, \
                                             rocsparse_mat_descr  csr_descr,     \
                                             T*                   csr_val,       \
                                             rocsparse_int*       csr_row_ptr,   \
                                             rocsparse_int*       csr_col_ind)   \
    {                                                                            \
        return rocsparse_##PFX##gebsr2csr(handle,                                \
                                          dir,                                   \
                                          mb,                                    \
                                          nb,                                    \
                                          bsr_descr,                             \
                                          bsr_val,                               \
                                          bsr_row_ptr,                           \
                                          bsr_col_ind,                           \
                                          row_block_dim,                         \
                                          col_block_dim,                         \
                                          csr_descr,                             \
                                          csr_val,                               \
                                          csr_row_ptr,                           \
                                          csr_col_ind);                          \
    }
    UT_GEBSR2CSR_API(float, s)
    UT_GEBSR2CSR_API(double, d)
    UT_GEBSR2CSR_API(rocsparse_float_complex, c)
    UT_GEBSR2CSR_API(rocsparse_double_complex, z)
#undef UT_GEBSR2CSR_API

    // The arguments of rocsparse_Xgebsr2csr, in API order.
    template <typename T>
    struct gebsr2csr_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_mat_descr  bsr_descr;
        const T*             bsr_val;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_col_ind;
        rocsparse_int        row_block_dim;
        rocsparse_int        col_block_dim;
        rocsparse_mat_descr  csr_descr;
        T*                   csr_val;
        rocsparse_int*       csr_row_ptr;
        rocsparse_int*       csr_col_ind;

        rocsparse_status call() const
        {
            return gebsr2csr_api<T>(handle,
                                    dir,
                                    mb,
                                    nb,
                                    bsr_descr,
                                    bsr_val,
                                    bsr_row_ptr,
                                    bsr_col_ind,
                                    row_block_dim,
                                    col_block_dim,
                                    csr_descr,
                                    csr_val,
                                    csr_row_ptr,
                                    csr_col_ind);
        }
    };

    template <typename T>
    class Gebsr2csrBadArg : public ::testing::Test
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
        gebsr2csr_args<T> valid_gebsr2csr{};

        void SetUp() override
        {
            valid_gebsr2csr.handle        = local_handle;
            valid_gebsr2csr.dir           = rocsparse_direction_row;
            valid_gebsr2csr.mb            = safe_size;
            valid_gebsr2csr.nb            = safe_size;
            valid_gebsr2csr.bsr_descr     = local_descr;
            valid_gebsr2csr.bsr_val       = fake_pointer<const T*>();
            valid_gebsr2csr.bsr_row_ptr   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2csr.bsr_col_ind   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2csr.row_block_dim = safe_size;
            valid_gebsr2csr.col_block_dim = safe_size;
            valid_gebsr2csr.csr_descr     = local_descr;
            valid_gebsr2csr.csr_val       = fake_pointer<T*>();
            valid_gebsr2csr.csr_row_ptr   = fake_pointer<rocsparse_int*>();
            valid_gebsr2csr.csr_col_ind   = fake_pointer<rocsparse_int*>();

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
            valid_gebsr2csr.bsr_row_ptr
                = static_cast<decltype(valid_gebsr2csr.bsr_row_ptr)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xgebsr2csr, in API order.
        static std::vector<bad_arg_case<gebsr2csr_args<T>>> gebsr2csr_cases()
        {
            using args = gebsr2csr_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"bsr_descr", 4, [](args& a) { a.bsr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 5, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 6, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 7, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim", 8, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 8, [](args& a) { a.row_block_dim = 0; }, rocsparse_status_invalid_size},
                {"col_block_dim", 9, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 9, [](args& a) { a.col_block_dim = 0; }, rocsparse_status_invalid_size},
                {"csr_descr", 10, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 11, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 12, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 13, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Gebsr2csrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Gebsr2csrBadArg, gebsr2csr_invalid_argument)
    {
        for(const auto& c : TestFixture::gebsr2csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gebsr2csr_args<TypeParam> args = this->valid_gebsr2csr;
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
    TYPED_TEST_P(Gebsr2csrBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_gebsr2csr.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Gebsr2csrBadArg,
                                gebsr2csr_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Gebsr2csrBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
