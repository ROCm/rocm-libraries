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

// The reduction kernels of the KE backend (see ke_reduce.hpp).

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_REDUCE_KERNEL_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_REDUCE_KERNEL_HPP

#include <hip/hip_runtime.h>

#include "../ke_reduce.hpp"
#include "ke_ops.hpp"
#include "ke_types.hpp"

namespace hiptensor
{
    namespace ke
    {
        // The identity of a reduction operator.
        template <typename C>
        __device__ __forceinline__ C reduceInit(int32_t op)
        {
            switch(op)
            {
            case HIPTENSOR_OP_MUL:
                return C(1);
            case HIPTENSOR_OP_MAX:
                return -__builtin_huge_val();
            case HIPTENSOR_OP_MIN:
                return __builtin_huge_val();
            default:
                return C(0);
            }
        }

        // A reduction step; MAX and MIN propagate NaN.
        template <typename C>
        __device__ __forceinline__ C reduceCombine(C a, C b, int32_t op)
        {
            switch(op)
            {
            case HIPTENSOR_OP_MUL:
                return a * b;
            case HIPTENSOR_OP_MAX:
                return (a != a || b != b) ? a + b : fmax(a, b);
            case HIPTENSOR_OP_MIN:
                return (a != a || b != b) ? a + b : fmin(a, b);
            default:
                return a + b;
            }
        }

        // The quotient of x by extent: a magic division with 32-bit indexing.
        template <bool Idx64, typename Index>
        __device__ __forceinline__ Index
            divide(Index x, int64_t extent, uint32_t magic, uint32_t shift)
        {
            if constexpr(Idx64)
            {
                return x / static_cast<Index>(extent);
            }
            else
            {
                return magic == 0 ? x : __umulhi(x, magic) >> shift;
            }
        }

        // D = alpha r + beta opC(C), with r the reduction's result; a zero scale's term is not
        // computed (C is not read).
        template <typename C>
        __device__ __forceinline__ void
            reduceEpilogue(ReduceArgs const& args, C r, int64_t offC, int64_t offD)
        {
            C const alpha = static_cast<C>(args.alpha);
            C const beta  = static_cast<C>(args.beta);
            C       out   = C(0);
            if(alpha != C(0))
            {
                out = alpha * r;
            }
            if(beta != C(0))
            {
                out += beta * unaryOp(loadAs<C>(args.C, offC, args.typeC), args.opC);
            }
            storeFrom(args.D, offD, args.typeD, out);
        }

        // The offsets of output `o` in A, C and D.
        template <bool Idx64, typename Index>
        __device__ __forceinline__ void keptOffsets(
            ReduceArgs const& args, Index o, int64_t& offA, int64_t& offC, int64_t& offD)
        {
            offA = offC = offD = 0;
            for(int d = 0; d < kRedMaxDims; d++)
            {
                if(d >= args.keptRank)
                {
                    break;
                }
                Index const q
                    = divide<Idx64>(o, args.keptExtent[d], args.keptMagic[d], args.keptShift[d]);
                auto const coord
                    = static_cast<int64_t>(o - q * static_cast<Index>(args.keptExtent[d]));
                offA += coord * args.keptStrideA[d];
                offC += coord * args.keptStrideC[d];
                offD += coord * args.keptStrideD[d];
                o = q;
            }
        }

        template <typename C, bool Idx64>
        __global__ __launch_bounds__(kRedBlock) void reduceKernel(ReduceArgs args)
        {
            using Index = typename std::conditional<Idx64, uint64_t, uint32_t>::type;

            int const   group = args.group;
            int const   lane  = static_cast<int>(threadIdx.x) % group;
            Index const o     = static_cast<Index>(blockIdx.x) * args.groupsPerBlock
                            + static_cast<int>(threadIdx.x) / group;
            bool const    valid = o < static_cast<Index>(args.nOut);
            int32_t const op    = args.opReduce;

            C       acc  = reduceInit<C>(op);
            int64_t offA = 0, offC = 0, offD = 0;
            if(valid)
            {
                keptOffsets<Idx64>(args, o, offA, offC, offD);
            }
            if(valid && args.alpha != 0.0)
            {
                Index const begin
                    = static_cast<Index>(blockIdx.y) * static_cast<Index>(args.sliceLen);
                Index const end
                    = min(static_cast<Index>(args.nRed), begin + static_cast<Index>(args.sliceLen));
                for(Index r = begin + lane; r < end; r += group)
                {
                    int64_t off  = offA;
                    Index   rest = r;
                    for(int d = 0; d < kRedMaxDims; d++)
                    {
                        if(d >= args.redRank)
                        {
                            break;
                        }
                        Index const q = divide<Idx64>(
                            rest, args.redExtent[d], args.redMagic[d], args.redShift[d]);
                        off += static_cast<int64_t>(rest
                                                    - q * static_cast<Index>(args.redExtent[d]))
                               * args.redStrideA[d];
                        rest = q;
                    }
                    acc = reduceCombine(
                        acc, unaryOp(loadAs<C>(args.A, off, args.typeA), args.opA), op);
                }
            }
            // combine the group's lanes (a group never straddles a wavefront)
            for(int w = group / 2; w >= 1; w /= 2)
            {
                acc = reduceCombine(acc, __shfl_xor(acc, w, group), op);
            }
            if(!valid || lane != 0)
            {
                return;
            }
            if(args.split == 1)
            {
                reduceEpilogue(args, acc, offC, offD);
            }
            else
            {
                static_cast<C*>(args.work)[static_cast<int64_t>(blockIdx.y) * args.nOut
                                           + static_cast<int64_t>(o)]
                    = acc;
            }
        }

        // Combines the split partial results of each output in slice order and applies the
        // epilogue: one thread per output.
        template <typename C, bool Idx64>
        __global__ __launch_bounds__(kRedBlock) void reduceFinalKernel(ReduceArgs args)
        {
            using Index = typename std::conditional<Idx64, uint64_t, uint32_t>::type;

            Index const o = static_cast<Index>(blockIdx.x) * kRedBlock + threadIdx.x;
            if(o >= static_cast<Index>(args.nOut))
            {
                return;
            }
            C const* work = static_cast<C const*>(args.work);
            C        acc  = reduceInit<C>(args.opReduce);
            for(int s = 0; s < args.split; s++)
            {
                acc = reduceCombine(
                    acc, work[static_cast<int64_t>(s) * args.nOut + o], args.opReduce);
            }
            int64_t offA = 0, offC = 0, offD = 0;
            keptOffsets<Idx64>(args, o, offA, offC, offD);
            reduceEpilogue(args, acc, offC, offD);
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_REDUCE_KERNEL_HPP
