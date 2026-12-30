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

// The compiled instances of the KE elementwise kernels (built for every target of GPU_TARGETS) and
// their host entry points.

#include "device/ke_ew_kernel.hpp"
#include "device/ke_ewt_kernel.hpp"
#include "ke_ew.hpp"

namespace hiptensor
{
    namespace ke
    {
        hipError_t
            launchEw(EwArgs const& args, EwVariant variant, uint32_t grid, hipStream_t stream)
        {
            dim3 const blocks(grid);
            dim3 const threads(kEwBlock);
            if(variant.f64)
            {
                if(variant.idx64)
                {
                    ewKernel<double, true><<<blocks, threads, 0, stream>>>(args);
                }
                else
                {
                    ewKernel<double, false><<<blocks, threads, 0, stream>>>(args);
                }
            }
            else if(variant.idx64)
            {
                ewKernel<float, true><<<blocks, threads, 0, stream>>>(args);
            }
            else
            {
                ewKernel<float, false><<<blocks, threads, 0, stream>>>(args);
            }
            return hipGetLastError();
        }

        hipError_t launchEwTiled(EwArgs const& args, bool f64, uint32_t grid, hipStream_t stream)
        {
            dim3 const blocks(grid);
            dim3 const threads(kEwBlock);
            if(f64)
            {
                ewTiledKernel<double, kEwTileF64><<<blocks, threads, 0, stream>>>(args);
            }
            else
            {
                ewTiledKernel<float, kEwTileF32><<<blocks, threads, 0, stream>>>(args);
            }
            return hipGetLastError();
        }

        bool ewAvailable()
        {
            hipFuncAttributes attributes{};
            return hipFuncGetAttributes(&attributes,
                                        reinterpret_cast<void const*>(&ewKernel<float, false>))
                   == hipSuccess;
        }
    } // namespace ke
} // namespace hiptensor
