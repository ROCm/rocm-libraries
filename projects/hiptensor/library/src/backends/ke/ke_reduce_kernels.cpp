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

// The compiled instances of the KE reduction kernels (built for every target of GPU_TARGETS) and
// their host entry point.

#include "device/ke_reduce_kernel.hpp"
#include "ke_reduce.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace
        {
            template <typename C, bool Idx64>
            hipError_t launch(ReduceArgs const& args, hipStream_t stream)
            {
                dim3 const blocks(static_cast<uint32_t>((args.nOut + args.groupsPerBlock - 1)
                                                        / args.groupsPerBlock),
                                  static_cast<uint32_t>(args.split));
                reduceKernel<C, Idx64><<<blocks, dim3(kRedBlock), 0, stream>>>(args);
                if(args.split > 1)
                {
                    dim3 const final(
                        static_cast<uint32_t>((args.nOut + kRedBlock - 1) / kRedBlock));
                    reduceFinalKernel<C, Idx64><<<final, dim3(kRedBlock), 0, stream>>>(args);
                }
                return hipGetLastError();
            }
        } // namespace

        hipError_t launchReduce(ReduceArgs const& args, ReduceVariant variant, hipStream_t stream)
        {
            if(variant.f64)
            {
                return variant.idx64 ? launch<double, true>(args, stream)
                                     : launch<double, false>(args, stream);
            }
            return variant.idx64 ? launch<float, true>(args, stream)
                                 : launch<float, false>(args, stream);
        }
    } // namespace ke
} // namespace hiptensor
