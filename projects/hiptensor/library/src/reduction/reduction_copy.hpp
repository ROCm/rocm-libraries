/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
 *******************************************************************************/

#ifndef HIPTENSOR_REDUCTION_COPY_HPP
#define HIPTENSOR_REDUCTION_COPY_HPP

#include <cstddef>
#include <vector>

#include <hip/hip_runtime_api.h>

namespace hiptensor
{
    // Largest rank of a tensor copyTensor copies element by element.
    constexpr std::size_t kCopyTensorMaxRank = 8;

    // Copies the elements of `src` to `dst` on `stream`. Both tensors have the given lengths and
    // strides (in elements) and elements of `elementSize` bytes (1, 2, 4 or 8). Elements that fill
    // a contiguous range are copied with one asynchronous copy; otherwise they are copied one by
    // one, leaving the memory between the elements of `dst` untouched.
    // Returns hipErrorNotSupported for elements that are not contiguous with a rank above
    // kCopyTensorMaxRank or another element size.
    hipError_t copyTensor(void*                           dst,
                          void const*                     src,
                          std::vector<std::size_t> const& lengths,
                          std::vector<std::size_t> const& strides,
                          std::size_t                     elementSize,
                          hipStream_t                     stream);
} // namespace hiptensor

#endif // HIPTENSOR_REDUCTION_COPY_HPP
