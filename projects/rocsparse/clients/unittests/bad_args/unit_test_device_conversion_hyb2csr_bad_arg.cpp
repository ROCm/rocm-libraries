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
// Bad-argument unit tests of the conversion of a HYB matrix to a CSR matrix:
//
//   rocsparse_hyb2csr_buffer_size, rocsparse_Xhyb2csr
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_hyb2csr.cpp, which was driven by the YAML integration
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

#include <cstring>
#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status hyb2csr_api(rocsparse_handle    handle,
                                 rocsparse_mat_descr descr,
                                 rocsparse_hyb_mat   hyb,
                                 T*                  csr_val,
                                 rocsparse_int*      csr_row_ptr,
                                 rocsparse_int*      csr_col_ind,
                                 void*               temp_buffer);

#define UT_HYB2CSR_API(T, PFX)                                                   \
    template <>                                                                  \
    inline rocsparse_status hyb2csr_api<T>(rocsparse_handle    handle,           \
                                           rocsparse_mat_descr descr,            \
                                           rocsparse_hyb_mat   hyb,              \
                                           T * csr_val,                          \
                                           rocsparse_int * csr_row_ptr,          \
                                           rocsparse_int * csr_col_ind,          \
                                           void* temp_buffer)                    \
    {                                                                            \
        return rocsparse_##PFX##hyb2csr(                                         \
            handle, descr, hyb, csr_val, csr_row_ptr, csr_col_ind, temp_buffer); \
    }
    UT_HYB2CSR_API(float, s)
    UT_HYB2CSR_API(double, d)
    UT_HYB2CSR_API(rocsparse_float_complex, c)
    UT_HYB2CSR_API(rocsparse_double_complex, z)
#undef UT_HYB2CSR_API

    // The arguments of rocsparse_hyb2csr_buffer_size, in API order.
    struct hyb2csr_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_mat_descr  descr;
        rocsparse_hyb_mat    hyb;
        const rocsparse_int* csr_row_ptr;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return rocsparse_hyb2csr_buffer_size(handle, descr, hyb, csr_row_ptr, buffer_size);
        }
    };

    // The arguments of rocsparse_Xhyb2csr, in API order.
    template <typename T>
    struct hyb2csr_args
    {
        rocsparse_handle    handle;
        rocsparse_mat_descr descr;
        rocsparse_hyb_mat   hyb;
        T*                  csr_val;
        rocsparse_int*      csr_row_ptr;
        rocsparse_int*      csr_col_ind;
        void*               temp_buffer;

        rocsparse_status call() const
        {
            return hyb2csr_api<T>(
                handle, descr, hyb, csr_val, csr_row_ptr, csr_col_ind, temp_buffer);
        }
    };

    template <typename T>
    class Hyb2csrBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_hyb_mat   local_hyb;

        test_hyb& hyb_state()
        {
            return *reinterpret_cast<test_hyb*>(static_cast<rocsparse_hyb_mat>(local_hyb));
        }

        // Arguments that pass validation, one set per phase.
        hyb2csr_buffer_size_args valid_hyb2csr_buffer_size{};
        hyb2csr_args<T>          valid_hyb2csr{};

        void SetUp() override
        {
            valid_hyb2csr_buffer_size.handle      = local_handle;
            valid_hyb2csr_buffer_size.descr       = local_descr;
            valid_hyb2csr_buffer_size.hyb         = local_hyb;
            valid_hyb2csr_buffer_size.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_hyb2csr_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_hyb2csr.handle      = local_handle;
            valid_hyb2csr.descr       = local_descr;
            valid_hyb2csr.hyb         = local_hyb;
            valid_hyb2csr.csr_val     = fake_pointer<T*>();
            valid_hyb2csr.csr_row_ptr = fake_pointer<rocsparse_int*>();
            valid_hyb2csr.csr_col_ind = fake_pointer<rocsparse_int*>();
            valid_hyb2csr.temp_buffer = fake_pointer();

            // The library only reads the structure of the HYB matrix during the validation:
            // describe a matrix whose arrays are the fake address 0x4.
            hyb_state().m           = safe_size;
            hyb_state().n           = safe_size;
            hyb_state().ell_nnz     = safe_size;
            hyb_state().coo_nnz     = safe_size;
            hyb_state().ell_col_ind = fake_pointer<rocsparse_int*>();
            hyb_state().ell_val     = fake_pointer();
            hyb_state().coo_row_ind = fake_pointer<rocsparse_int*>();
            hyb_state().coo_col_ind = fake_pointer<rocsparse_int*>();
            hyb_state().coo_val     = fake_pointer();
        }

        void TearDown() override
        {
            // Forget the fake arrays, so the destruction of the HYB matrix does not free them.
            memset(&hyb_state(), 0, sizeof(test_hyb));
        }

        // Every argument of rocsparse_hyb2csr_buffer_size, in API order.
        static std::vector<bad_arg_case<hyb2csr_buffer_size_args>> hyb2csr_buffer_size_cases()
        {
            using args = hyb2csr_buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"hyb", 2, [](args& a) { a.hyb = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 3, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 4, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xhyb2csr, in API order.
        static std::vector<bad_arg_case<hyb2csr_args<T>>> hyb2csr_cases()
        {
            using args = hyb2csr_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"hyb", 2, [](args& a) { a.hyb = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 3, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 4, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 5, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 6, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Hyb2csrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Hyb2csrBadArg, hyb2csr_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::hyb2csr_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            hyb2csr_buffer_size_args args = this->valid_hyb2csr_buffer_size;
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

    TYPED_TEST_P(Hyb2csrBadArg, hyb2csr_invalid_argument)
    {
        for(const auto& c : TestFixture::hyb2csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            hyb2csr_args<TypeParam> args = this->valid_hyb2csr;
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
    TYPED_TEST_P(Hyb2csrBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_hyb2csr_buffer_size.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_hyb2csr.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Hyb2csrBadArg,
                                hyb2csr_buffer_size_invalid_argument,
                                hyb2csr_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Hyb2csrBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
