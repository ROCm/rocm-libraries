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

// The reduction kernels of the KE backend: their argument block, shared by the host planner
// (ke_reduce.cpp) and the device code, and the host entry points of the device translation unit
// (ke_reduce_kernels.cpp).
//
// D = alpha opReduce(opA(A)) + beta opC(C), opReduce over A's modes that D lacks (the reduced
// modes), at every index of D's modes (the kept modes). A is not read when alpha is zero and C
// when beta is zero. MAX and MIN propagate NaN. The kernels accumulate in f32 (f64 for f64 data)
// and round D once.
//
// The main kernel gives every output a group of G threads (G divides 32), which split the reduced
// elements and combine their results with cross-lane shuffles. When the outputs are too few to
// fill the device, the reduced elements are also split into `split` slices over the workgroups'
// y index: the main kernel then writes one partial result per slice to the workspace, and the
// final kernel combines them in slice order and applies the epilogue.

#ifndef HIPTENSOR_BACKENDS_KE_KE_REDUCE_HPP
#define HIPTENSOR_BACKENDS_KE_KE_REDUCE_HPP

#include <cstdint>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "../common/backend.hpp"

#include "ke_args.hpp"

namespace hiptensor
{
    namespace ke
    {
        // The variants of the kernels: computing in f64, and 64-bit indexing (an output count or
        // a reduced count of 2^31 or more).
        struct ReduceVariant
        {
            bool f64   = false;
            bool idx64 = false;
        };

        // Launches the main kernel (ceil(nOut / groupsPerBlock) x split workgroups) and, for
        // split > 1, the final kernel, on `stream`.
        hipError_t launchReduce(ReduceArgs const& args, ReduceVariant variant, hipStream_t stream);

        // The reduction solutions of the backend: the split one (with workspace) and the direct
        // one (none).
        std::unique_ptr<backend::ISolution> makeReduceSolution(bool split);
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_REDUCE_HPP
