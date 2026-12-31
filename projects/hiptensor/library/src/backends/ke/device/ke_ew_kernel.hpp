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

#include "ke_rtc.hpp"

#include "../ke_args.hpp"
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

        // The geometry, data types and operators of a launch, read from its argument block (the
        // AOT kernels).
        struct EwRuntime
        {
            static constexpr bool kFixed = false;
            __device__ static int rank(EwArgs const& a)
            {
                return a.rank;
            }
            __device__ static int64_t extent(EwArgs const& a, int d)
            {
                return a.extent[d];
            }
            __device__ static int64_t stride(EwArgs const& a, int i, int d)
            {
                return a.stride[i][d];
            }
            __device__ static int nin(EwArgs const& a)
            {
                return a.nin;
            }
            __device__ static int32_t inType(EwArgs const& a, int i)
            {
                return a.inType[i];
            }
            __device__ static int32_t outType(EwArgs const& a)
            {
                return a.outType;
            }
            __device__ static int32_t unaryOp(EwArgs const& a, int i)
            {
                return a.unaryOp[i];
            }
            __device__ static int32_t opAB(EwArgs const& a)
            {
                return a.opAB;
            }
            __device__ static int32_t opABC(EwArgs const& a)
            {
                return a.opABC;
            }
        };

        // The same, compile-time constants of a specialized kernel (ke_jit.cpp renders `Spec`:
        // kRank, kExtent[kEwMaxDims], kStride[kEwMaxInputs + 1][kEwMaxDims], kNin,
        // kInType[kEwMaxInputs], kOutType, kUnaryOp[kEwMaxInputs], kOpAB, kOpABC). The block's
        // values are ignored; the kernel divides by the constant extents.
        template <typename Spec>
        struct EwFixed
        {
            static constexpr bool           kFixed = true;
            __device__ static constexpr int rank(EwArgs const&)
            {
                return Spec::kRank;
            }
            __device__ static constexpr int64_t extent(EwArgs const&, int d)
            {
                return Spec::kExtent[d];
            }
            __device__ static constexpr int64_t stride(EwArgs const&, int i, int d)
            {
                return Spec::kStride[i][d];
            }
            __device__ static constexpr int nin(EwArgs const&)
            {
                return Spec::kNin;
            }
            __device__ static constexpr int32_t inType(EwArgs const&, int i)
            {
                return Spec::kInType[i];
            }
            __device__ static constexpr int32_t outType(EwArgs const&)
            {
                return Spec::kOutType;
            }
            __device__ static constexpr int32_t unaryOp(EwArgs const&, int i)
            {
                return Spec::kUnaryOp[i];
            }
            __device__ static constexpr int32_t opAB(EwArgs const&)
            {
                return Spec::kOpAB;
            }
            __device__ static constexpr int32_t opABC(EwArgs const&)
            {
                return Spec::kOpABC;
            }
        };

        // C: the compute type (float or double); G: EwRuntime or EwFixed<Spec>.
        template <typename C, bool Idx64, typename G>
        __device__ __forceinline__ void ewBody(EwArgs const& args)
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
#pragma unroll
                for(int d = 0; d < kEwMaxDims; d++)
                {
                    if(d >= G::rank(args))
                    {
                        break;
                    }
                    Index const extent = static_cast<Index>(G::extent(args, d));
                    Index       q;
                    if constexpr(Idx64 || G::kFixed)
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
                        off[i] += coord * static_cast<Offset>(G::stride(args, i, d));
                    }
                    rest = q;
                }

                C v[kEwMaxInputs];
                for(int i = 0; i < kEwMaxInputs; i++)
                {
                    v[i] = C(0);
                    if(i < G::nin(args) && live[i])
                    {
                        C const x = loadAs<C>(args.in[i], off[i], G::inType(args, i));
                        v[i]      = scale[i] * unaryOp(x, G::unaryOp(args, i));
                    }
                }
                C out = v[0];
                if(G::nin(args) >= 2)
                {
                    out = binaryOp(v[0], v[1], G::opAB(args));
                }
                if(G::nin(args) == 3)
                {
                    out = binaryOp(out, v[2], G::opABC(args));
                }
                storeFrom(args.out, off[kEwMaxInputs], G::outType(args), out);
            }
        }

        // The AOT kernel. C: the compute type (float or double).
        template <typename C, bool Idx64>
        __global__ __launch_bounds__(kEwBlock) void ewKernel(EwArgs args)
        {
            ewBody<C, Idx64, EwRuntime>(args);
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_EW_KERNEL_HPP
