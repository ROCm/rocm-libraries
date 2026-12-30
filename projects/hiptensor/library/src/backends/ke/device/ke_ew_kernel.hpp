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

// The generic elementwise kernel of the KE backend (see ke_ew.hpp): every thread decodes output
// elements of a grid-stride loop into their coordinates (dimension 0 fastest) and reads its inputs
// and writes D through their own strides. With 32-bit indexing the coordinates come from magic
// divisions and the offsets are 32-bit; the host takes the 64-bit variant for larger tensors.

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_EW_KERNEL_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_EW_KERNEL_HPP

#include <hip/hip_runtime.h>

#include "../ke_ew.hpp"
#include "ke_ops.hpp"
#include "ke_types.hpp"

namespace hiptensor
{
    namespace ke
    {
        template <bool Idx64>
        struct EwIndex
        {
            using Index  = uint32_t;
            using Offset = int32_t;
        };

        template <>
        struct EwIndex<true>
        {
            using Index  = uint64_t;
            using Offset = int64_t;
        };

        // C: the compute type (float or double).
        template <typename C, bool Idx64>
        __global__ __launch_bounds__(kEwBlock) void ewKernel(EwArgs args)
        {
            using Index  = typename EwIndex<Idx64>::Index;
            using Offset = typename EwIndex<Idx64>::Offset;

            C    scale[kEwMaxInputs];
            bool live[kEwMaxInputs];
            for(int i = 0; i < kEwMaxInputs; i++)
            {
                scale[i] = static_cast<C>(args.scale[i]);
                // a zero or NaN scale: the term is 0 and its tensor is not read
                live[i] = scale[i] < C(0) || scale[i] > C(0);
            }

            Index const n    = static_cast<Index>(args.n);
            Index const step = static_cast<Index>(gridDim.x) * kEwBlock;
            for(Index t = static_cast<Index>(blockIdx.x) * kEwBlock + threadIdx.x; t < n; t += step)
            {
                Offset off[kEwMaxInputs + 1] = {};
                Index  rest                  = t;
                for(int d = 0; d < kEwMaxDims; d++)
                {
                    if(d >= args.rank)
                    {
                        break;
                    }
                    Index const extent = static_cast<Index>(args.extent[d]);
                    Index       q;
                    if constexpr(Idx64)
                    {
                        q = rest / extent;
                    }
                    else
                    {
                        q = args.magic[d] == 0 ? rest
                                               : __umulhi(rest, args.magic[d]) >> args.shift[d];
                    }
                    auto const coord = static_cast<Offset>(rest - q * extent);
                    for(int i = 0; i <= kEwMaxInputs; i++)
                    {
                        off[i] += coord * static_cast<Offset>(args.stride[i][d]);
                    }
                    rest = q;
                }

                C v[kEwMaxInputs];
                for(int i = 0; i < kEwMaxInputs; i++)
                {
                    v[i] = C(0);
                    if(i < args.nin && live[i])
                    {
                        C const x = loadAs<C>(args.in[i], off[i], args.inType[i]);
                        v[i]      = scale[i] * unaryOp(x, args.unaryOp[i]);
                    }
                }
                C out = v[0];
                if(args.nin >= 2)
                {
                    out = binaryOp(v[0], v[1], args.opAB);
                }
                if(args.nin == 3)
                {
                    out = binaryOp(out, v[2], args.opABC);
                }
                storeFrom(args.out, off[kEwMaxInputs], args.outType, out);
            }
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_EW_KERNEL_HPP
