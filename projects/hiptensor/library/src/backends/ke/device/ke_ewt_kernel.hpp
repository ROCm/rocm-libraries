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

// The tiled elementwise kernel of the KE backend (see ke_ew.hpp). A workgroup computes one TILE x
// TILE tile of the output's dimensions A (the output's fastest) and B (the staged inputs' fastest)
// at one index of the other dimensions:
//  1. the staged inputs are read along B (consecutive threads, consecutive addresses), scaled and
//     transformed, into LDS (padded by one element per row against bank conflicts);
//  2. D is written along A: each thread takes the staged inputs from LDS, reads the other inputs
//     directly (they are contiguous along A or broadcast), and combines them.
// Edges are predicated, so tiles may overhang the extents. Offsets are 64-bit.

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_EWT_KERNEL_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_EWT_KERNEL_HPP

#include <hip/hip_runtime.h>

#include "../ke_ew.hpp"
#include "ke_ops.hpp"
#include "ke_types.hpp"

namespace hiptensor
{
    namespace ke
    {
        // C: the compute type (float or double); TILE: the tile edge in elements.
        template <typename C, int TILE>
        __global__ __launch_bounds__(kEwBlock) void ewTiledKernel(EwArgs args)
        {
            constexpr int kRows = kEwBlock / TILE;
            __shared__ C  tile[kEwMaxInputs][TILE][TILE + 1];

            C    scale[kEwMaxInputs];
            bool live[kEwMaxInputs];
            for(int i = 0; i < kEwMaxInputs; i++)
            {
                scale[i] = static_cast<C>(args.scale[i]);
                // a zero or NaN scale: the term is 0 and its tensor is not read
                live[i] = i < args.nin && (scale[i] < C(0) || scale[i] > C(0));
            }

            // the tile and the batch index of this workgroup
            int64_t       block = blockIdx.x;
            int64_t const ta    = block % args.tilesA;
            block /= args.tilesA;
            int64_t const tb = block % args.tilesB;
            block /= args.tilesB;
            int64_t base[kEwMaxInputs + 1] = {};
            for(int k = 0; k < args.nbatch; k++)
            {
                int const     d     = args.batchDim[k];
                int64_t const coord = block % args.extent[d];
                block /= args.extent[d];
                for(int i = 0; i <= kEwMaxInputs; i++)
                {
                    base[i] += coord * args.stride[i][d];
                }
            }

            int const     dA = args.dimA, dB = args.dimB;
            int64_t const eA = args.extent[dA], eB = args.extent[dB];
            int64_t const a0 = ta * TILE, b0 = tb * TILE;
            int const     tx = static_cast<int>(threadIdx.x) % TILE;
            int const     ty = static_cast<int>(threadIdx.x) / TILE;

            // 1. staged inputs, along B
            for(int i = 0; i < kEwMaxInputs; i++)
            {
                if(!live[i] || ((args.stagedMask >> i) & 1) == 0)
                {
                    continue;
                }
                int64_t const b = b0 + tx;
                for(int r = ty; r < TILE; r += kRows)
                {
                    int64_t const a = a0 + r;
                    if(a < eA && b < eB)
                    {
                        int64_t const off
                            = base[i] + a * args.stride[i][dA] + b * args.stride[i][dB];
                        C const x      = loadAs<C>(args.in[i], off, args.inType[i]);
                        tile[i][r][tx] = scale[i] * unaryOp(x, args.unaryOp[i]);
                    }
                }
            }
            __syncthreads();

            // 2. D, along A
            int64_t const a = a0 + tx;
            if(a >= eA)
            {
                return;
            }
            for(int r = ty; r < TILE; r += kRows)
            {
                int64_t const b = b0 + r;
                if(b >= eB)
                {
                    break;
                }
                C v[kEwMaxInputs];
                for(int i = 0; i < kEwMaxInputs; i++)
                {
                    v[i] = C(0);
                    if(!live[i])
                    {
                        continue;
                    }
                    if((args.stagedMask >> i) & 1)
                    {
                        v[i] = tile[i][tx][r];
                    }
                    else
                    {
                        int64_t const off
                            = base[i] + a * args.stride[i][dA] + b * args.stride[i][dB];
                        C const x = loadAs<C>(args.in[i], off, args.inType[i]);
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
                int64_t const off = base[kEwMaxInputs] + a * args.stride[kEwMaxInputs][dA]
                                    + b * args.stride[kEwMaxInputs][dB];
                storeFrom(args.out, off, args.outType, out);
            }
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_EWT_KERNEL_HPP
