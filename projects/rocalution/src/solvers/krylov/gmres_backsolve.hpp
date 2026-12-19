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

#ifndef ROCALUTION_GMRES_BACKSOLVE_HPP_
#define ROCALUTION_GMRES_BACKSOLVE_HPP_

#include "../../base/matrix_formats_ind.hpp"
#include "../../utils/math_functions.hpp"

#include <algorithm>

namespace rocalution
{
    // Later rotations leave the leading triangular system and its right-hand
    // side unchanged. If a coefficient overflows, retry without the last column
    // until we have the longest usable prefix. No new Arnoldi steps are needed.
    template <typename T>
    int gmres_backsolve(int columns, int size, const T* H, const T* rhs, T* y)
    {
        for(int n = columns; n > 0; --n)
        {
            std::copy_n(rhs, n, y);
            int j = n - 1;
            for(; j >= 0; --j)
            {
                y[j] /= H[DENSE_IND(j, j, size + 1, size)];
                if(!rocalution_is_finite(y[j]))
                {
                    break;
                }

                for(int k = 0; k < j; ++k)
                {
                    y[k] -= H[DENSE_IND(k, j, size + 1, size)] * y[j];
                }
            }
            if(j < 0)
            {
                return n;
            }
        }
        return 0;
    }
} // namespace rocalution

#endif // ROCALUTION_GMRES_BACKSOLVE_HPP_
