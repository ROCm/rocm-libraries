/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
#include "rocsparse_indextype_utils.hpp"

#include <limits>

template <>
rocsparse_indextype rocsparse::get_indextype<int32_t>()
{
    return rocsparse_indextype_i32;
}

template <>
rocsparse_indextype rocsparse::get_indextype<uint16_t>()
{
    return deprecated_rocsparse_indextype_u16;
}

template <>
rocsparse_indextype rocsparse::get_indextype<int64_t>()
{
    return rocsparse_indextype_i64;
}

size_t rocsparse::indextype_sizeof(rocsparse_indextype that)
{
    // Switch over the integer value: the deprecated u16 index type is
    // conditionally kept in the enum internally (ROCSPARSE_KEEP_INTERNAL_U16)
    // but removed from the public enum, so switching over the enum would trip
    // -Wswitch in one configuration or the other.
    switch(static_cast<int>(that))
    {

    case rocsparse_indextype_i32:
    {
        return sizeof(int32_t);
    }
    case rocsparse_indextype_i64:
    {
        return sizeof(int64_t);
    }
    }

    // deprecated_rocsparse_indextype_u16 (value 1) and any unrecognized value.
    // Handled here rather than as a case label because u16 may be absent from
    // the public enum, which would otherwise trigger -Wswitch.
    return sizeof(uint16_t);
}

int64_t rocsparse::indextype_max(rocsparse_indextype that)
{
    return that == rocsparse_indextype_i32   ? std::numeric_limits<int32_t>::max()
           : that == rocsparse_indextype_i64 ? std::numeric_limits<int64_t>::max()
                                             : std::numeric_limits<uint16_t>::max();
}
