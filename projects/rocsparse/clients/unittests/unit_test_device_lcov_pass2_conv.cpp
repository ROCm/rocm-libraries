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

#include "unit_test_device_conv_common.hpp"

#include "rocsparse_internal_spmat_print.hpp"

#include <sstream>
#include <string>
#include <vector>

namespace
{
    using namespace convut;

    struct LcovPass2Conv : ConvTest
    {
    };

    const auto u16_idx = static_cast<rocsparse_indextype>(1); // deprecated_rocsparse_indextype_u16

    TEST_F(LcovPass2Conv, InternalSpmatPrintDeprecatedU16Index)
    {
        DevBuf<uint16_t> d_ptr(std::vector<uint16_t>{0, 1});
        DevBuf<uint16_t> d_ind(std::vector<uint16_t>{0});
        DevBuf<float>    d_val(std::vector<float>{1.0f});

        // CSR exercises internal_dnvec_print(indextype) with deprecated_rocsparse_indextype_u16.
        Spmat csr;
        ASSERT_EQ(
            rocsparse_create_csr_descr(&csr, 1, 1, 1, d_ptr, d_ind, d_val, i32, i32, base0, f32),
            st_ok);
        csr.get()->row_type = u16_idx;
        csr.get()->col_type = u16_idx;
        {
            std::ostringstream os;
            EXPECT_EQ(rocsparse::internal_spmat_print(os, csr, true, false), st_ok);
            const std::string out = os.str();
            EXPECT_NE(out.find("deprecated_rocsparse_indextype_u16"), std::string::npos);
            EXPECT_EQ(out.find("[0] ="), std::string::npos);
        }
        csr.get()->row_type = i32;
        csr.get()->col_type = i32;

        // ELL exercises internal_dnmat_print(indextype) with deprecated_rocsparse_indextype_u16.
        Spmat ell;
        ASSERT_EQ(rocsparse_create_ell_descr(&ell, 1, 1, d_ind, d_val, 1, i32, base0, f32), st_ok);
        ell.get()->row_type = u16_idx;
        {
            std::ostringstream os;
            EXPECT_EQ(rocsparse::internal_spmat_print(os, ell, true, false), st_ok);
            const std::string out = os.str();
            EXPECT_NE(out.find("deprecated_rocsparse_indextype_u16"), std::string::npos);
        }
        ell.get()->row_type = i32;
    }
} // namespace
