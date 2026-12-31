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

// The elementwise kernels of the KE backend (permutation, elementwise binary and trinary
// operations): their argument block, shared by the host planner and the device code, and the host
// entry points of the device translation unit (ke_ew_kernels.cpp).
//
// The generic kernel decodes every output element into coordinates. The tiled kernel serves
// layouts where an input is contiguous along another dimension than the output (a transpose): each
// workgroup moves one tile of the output's fastest dimension (A) by that input's (B) through LDS,
// reading the input and writing D along their contiguous dimensions.
//
// D = opABC(opAB(alpha opA(A), beta opB(B)), gamma opC(C)) over the output's elements, with the
// inputs read through their own strides (a stride of 0 broadcasts). An input whose scale is zero
// (or NaN) contributes 0 and is not read. The kernel computes in f32, or in f64 when the problem
// has an f64 tensor or f64 scalars, and rounds once to the output's type.

#ifndef HIPTENSOR_BACKENDS_KE_KE_EW_HPP
#define HIPTENSOR_BACKENDS_KE_KE_EW_HPP

#include <cstdint>

#include <hip/hip_runtime_api.h>

#include "ke_args.hpp"

namespace hiptensor
{
    namespace ke
    {
        // The variants of the kernel: computing in f64, and 64-bit indexing (an element count or a
        // tensor span of 2^31 elements or more).
        struct EwVariant
        {
            bool f64   = false;
            bool idx64 = false;
        };

        // Launches the kernel on `stream` with `grid` workgroups of kEwBlock threads.
        hipError_t
            launchEw(EwArgs const& args, EwVariant variant, uint32_t grid, hipStream_t stream);

        // Launches the tiled kernel on `stream` with `grid` workgroups (tilesA * tilesB times the
        // elements of the batch dimensions) of kEwBlock threads.
        hipError_t launchEwTiled(EwArgs const& args, bool f64, uint32_t grid, hipStream_t stream);

        // Whether the kernels have code for the current device.
        bool ewAvailable();
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_EW_HPP
