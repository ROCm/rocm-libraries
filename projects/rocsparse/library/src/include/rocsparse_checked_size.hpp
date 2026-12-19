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

#pragma once

#include "rocsparse_common.hpp"
#include "rocsparse_utility.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace rocsparse
{
    //
    // Overflow-checked size arithmetic. It is used, for example, by the triangular
    // solve family (csrsm, csrsv, bsrsv, sptrsm, spsm).
    //
    // Workspace and grid sizes are products of 64-bit extents. Forming them with plain
    // operators wraps silently (and signed overflow is undefined behavior), so a wrapped
    // size can under-allocate a workspace. Every such size is formed with the helpers
    // below. The primitives report an overflow by returning false. The status helpers
    // built on them return rocsparse_status_invalid_size instead of a wrapped value.
    //
    // The helpers check overflow only. They do not check the sign of an extent: that is
    // a different failure, and it is checked separately by the argument validation of the
    // caller. Every extent passed to a helper below must be non-negative. A negative
    // extent is not detected and does not fail uniformly: the product of two negative
    // extents is positive and succeeds, and a negative count with an element size of 1
    // converts to a huge size_t and succeeds as well.
    //
    // Each helper computes into a local and assigns its output only on success, so a
    // failing call leaves its output argument exactly as it was on entry.
    //
    // The checked rounding reuses rocsparse::align_size from rocsparse_utility.hpp, so
    // any source can use this header without depending on the csrsm sources.
    //

    //
    // Primitives. They return true when the result is representable in T and was
    // written to out, and false on overflow.
    //
    template <typename T>
    inline bool check_mul_for_overflow(T a, T b, T& out)
    {
        T product{};
        if(__builtin_mul_overflow(a, b, &product))
        {
            return false;
        }
        out = product;
        return true;
    }

    // out = a * b * c, checking the product after each multiplication.
    template <typename T>
    inline bool check_mul_for_overflow(T a, T b, T c, T& out)
    {
        T product{};
        if(!rocsparse::check_mul_for_overflow(a, b, product)
           || !rocsparse::check_mul_for_overflow(product, c, product))
        {
            return false;
        }
        out = product;
        return true;
    }

    template <typename T>
    inline bool check_add_for_overflow(T a, T b, T& out)
    {
        T sum{};
        if(__builtin_add_overflow(a, b, &sum))
        {
            return false;
        }
        out = sum;
        return true;
    }

    // out = rocsparse::align_size<VALUE>(size), size rounded up to a multiple of VALUE.
    // A size of 0 gives 0, because VALUE is a power of two. A size above
    // SIZE_MAX - (VALUE - 1) is rejected: it is exactly the sizes for which
    // align_size<VALUE> wraps around to 0.
    template <uint32_t VALUE = 256>
    inline bool check_align_for_overflow(size_t size, size_t& out)
    {
        static_assert(VALUE > 0 && (VALUE & (VALUE - 1)) == 0,
                      "the alignment must be a power of two");
        if(size > std::numeric_limits<size_t>::max() - (VALUE - 1))
        {
            return false;
        }
        out = rocsparse::align_size<VALUE>(size);
        return true;
    }

    //
    // Status helpers built on the primitives. They return rocsparse_status_invalid_size
    // when the result is not representable.
    //

    // out = a * b.
    inline rocsparse_status mul_count(int64_t a, int64_t b, int64_t& out)
    {
        return rocsparse::check_mul_for_overflow(a, b, out) ? rocsparse_status_success
                                                            : rocsparse_status_invalid_size;
    }

    // out = a * b * c, for example rows * cols * batch_count.
    inline rocsparse_status mul_count(int64_t a, int64_t b, int64_t c, int64_t& out)
    {
        return rocsparse::check_mul_for_overflow(a, b, c, out) ? rocsparse_status_success
                                                               : rocsparse_status_invalid_size;
    }

    // bytes = count * elem_size.
    inline rocsparse_status byte_count(int64_t count, size_t elem_size, size_t& bytes)
    {
        return rocsparse::check_mul_for_overflow(static_cast<size_t>(count), elem_size, bytes)
                   ? rocsparse_status_success
                   : rocsparse_status_invalid_size;
    }

    // bytes = count * elem_size rounded up to a multiple of 256, the granularity
    // of the workspace layout.
    inline rocsparse_status aligned_byte_count(int64_t count, size_t elem_size, size_t& bytes)
    {
        size_t product{};
        if(rocsparse::byte_count(count, elem_size, product) != rocsparse_status_success
           || !rocsparse::check_align_for_overflow(product, bytes))
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse_status_success;
    }

    // total += bytes, rejecting a sum that does not fit in size_t.
    inline rocsparse_status add_byte_count(size_t& total, size_t bytes)
    {
        return rocsparse::check_add_for_overflow(total, bytes, total)
                   ? rocsparse_status_success
                   : rocsparse_status_invalid_size;
    }

    // total += aligned bytes of count elements of elem_size bytes.
    inline rocsparse_status add_aligned_byte_count(size_t& total, int64_t count, size_t elem_size)
    {
        size_t bytes{};
        if(rocsparse::aligned_byte_count(count, elem_size, bytes) != rocsparse_status_success)
        {
            return rocsparse_status_invalid_size;
        }
        return rocsparse::add_byte_count(total, bytes);
    }
}
