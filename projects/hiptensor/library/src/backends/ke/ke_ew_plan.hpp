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

// The host plan of one elementwise launch (ke_ew.hpp), shared by the elementwise solution and the
// operand packs of the GEMM route (ke_gemm.cpp).

#ifndef HIPTENSOR_BACKENDS_KE_KE_EW_PLAN_HPP
#define HIPTENSOR_BACKENDS_KE_KE_EW_PLAN_HPP

#include <cstdint>
#include <vector>

#include "ke_ew.hpp"

namespace hiptensor
{
    namespace ke
    {
        // The launch of an elementwise problem.
        struct EwPlan
        {
            EwArgs           args;
            EwVariant        variant;
            bool             tiled = false; // the tiled kernel, else the generic one
            uint32_t         grid  = 1;
            std::vector<int> slots; // the problem slot of each kernel input
        };

        // Sets up the tiled kernel for the canonical dimensions of `plan` (args and variant set,
        // dimension 0 the output's fastest) when an input is contiguous along another dimension
        // than the output and the tile's dimensions are long enough; false otherwise (the generic
        // kernel serves it).
        bool planEwTiled(EwPlan& plan);

        // Launches `plan` with `args` (its own, with the buffers and scales of the run).
        hipError_t launchEwPlan(EwPlan const& plan, EwArgs const& args, hipStream_t stream);
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_EW_PLAN_HPP
