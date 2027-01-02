// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef DATA_SET_TEST_ACCESS_H
#define DATA_SET_TEST_ACCESS_H

#include "data_set.h"
#include <array>
#include <optional>
#include <vector>

// Befriended by data_set_t to let rocfft-internal-test drive its private members
struct data_set_test_access
{
    static void reorder_length_axes(data_set_t& data_set, const std::vector<size_t>& order)
    {
        data_set.reorder_length_axes(order);
    }
    static void clear(data_set_t& data_set)
    {
        data_set.clear();
    }
    static void full_range_reset(data_set_t&                data_set,
                                 const std::vector<size_t>& lengths,
                                 size_t                     batch,
                                 std::array<size_t, 2>      offsets = {0, 0})
    {
        data_set.full_range_reset(lengths, {}, {batch}, {}, false, offsets);
    }

    static data_set_t default_full_range(const std::vector<size_t>& lengths,
                                         const std::vector<size_t>& batches,
                                         rocfft_array_type          array_type
                                         = rocfft_array_type_complex_interleaved,
                                         rocfft_precision      precision = rocfft_precision_single,
                                         bool                  real_case_with_padding = false,
                                         std::array<size_t, 2> offsets                = {0, 0})
    {
        data_set_t ret;
        ret.set_array_type(array_type);
        ret.set_precision(precision);
        ret.full_range_reset(lengths, {}, batches, {}, real_case_with_padding, offsets);
        return ret;
    }
    static data_set_t default_full_range(const std::vector<size_t>& lengths,
                                         size_t                     batch,
                                         rocfft_array_type          array_type
                                         = rocfft_array_type_complex_interleaved,
                                         rocfft_precision      precision = rocfft_precision_single,
                                         bool                  real_case_with_padding = false,
                                         std::array<size_t, 2> offsets                = {0, 0})
    {
        return default_full_range(lengths,
                                  std::vector<size_t>{batch},
                                  array_type,
                                  precision,
                                  real_case_with_padding,
                                  offsets);
    }

    static data_set_t untyped(const std::vector<size_t>& lower,
                              const std::vector<size_t>& upper,
                              const std::vector<size_t>& strides,
                              size_t                     batch_rank = 1)
    {
        return data_set_t(lower, upper, strides, batch_rank);
    }
    static data_set_t with_type(data_set_t                      data_set,
                                rocfft_array_type               array_type,
                                std::optional<rocfft_precision> precision,
                                const std::array<size_t, 2>&    offsets = {0, 0})
    {
        data_set.set_offsets({0, 0});
        data_set.set_array_type(array_type);
        data_set.set_offsets(offsets);
        if(precision)
            data_set.set_precision(*precision);
        else
            data_set.precision = data_set_t::precision_unset;
        return data_set;
    }
    static void set_array_type(data_set_t& data_set, rocfft_array_type array_type)
    {
        data_set.set_array_type(array_type);
    }
    static void set_offsets(data_set_t& data_set, std::array<size_t, 2> offsets)
    {
        data_set.set_offsets(offsets);
    }
    static void set_offset(data_set_t& data_set, size_t offset)
    {
        data_set.set_offset(offset);
    }
};

#endif // DATA_SET_TEST_ACCESS_H
