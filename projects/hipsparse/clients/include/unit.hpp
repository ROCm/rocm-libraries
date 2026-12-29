/* ************************************************************************
 * Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
#ifndef UNIT_HPP
#define UNIT_HPP

#include <cstdint>
#include <hipsparse.h>
#include <string>

// An empty message indicates success. Otherwise it describes the first mismatch.
struct [[nodiscard]] unit_check_result
{
    std::string message;

    explicit operator bool() const
    {
        return message.empty();
    }
};

void throw_if_unit_error(const char*              call,
                         const unit_check_result& result,
                         const char*              file,
                         int                      line);

#define CHECK_UNIT_ERROR(CHECK) throw_if_unit_error(#CHECK, (CHECK), __FILE__, __LINE__)

// Exact integer and 16-bit storage comparisons; up to four ULPs per float/double component.
template <typename T>
unit_check_result
    unit_check_general(int64_t M, int64_t N, int64_t lda, const T* hCPU, const T* hGPU);

// Element-wise "approximately equal" check:
// |hCPU - hGPU| <= max(atol, rtol * |hCPU|)
//
// A negative rtol or atol selects that type's built-in default tolerance.
template <typename T>
unit_check_result unit_check_near(int64_t  M,
                                  int64_t  N,
                                  int64_t  lda,
                                  const T* hCPU,
                                  const T* hGPU,
                                  double   rtol = -1.0,
                                  double   atol = -1.0);

#endif // UNIT_HPP
