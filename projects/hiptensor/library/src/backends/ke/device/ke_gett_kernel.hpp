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

// The direct contraction kernel of the KE backend (see ke_gett.hpp), with an FMA inner loop: each
// of the 16 x 16 threads accumulates a 4 x 4 block of the workgroup's 64 x 64 tile of D from the
// slices of A and B staged in LDS. Complex data hold their real and imaginary parts in separate
// LDS planes and accumulators.

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_GETT_KERNEL_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_GETT_KERNEL_HPP

#include <hip/hip_runtime.h>

#include "../ke_gett.hpp"
#include "ke_ops.hpp"
#include "ke_types.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace gett
        {
            constexpr int kMicro = 4; // a thread's block of D is kMicro x kMicro
            constexpr int kSide  = 16; // threads along each side of the tile

            // The coordinates of index x in group g (fastest first).
            template <bool Idx64, typename Index>
            __device__ __forceinline__ void
                coords(GettGroup const& g, Index x, Index (&c)[kGettMaxDims])
            {
                for(int d = 0; d < kGettMaxDims; d++)
                {
                    if(d >= g.rank)
                    {
                        break;
                    }
                    Index q;
                    if constexpr(Idx64)
                    {
                        q = x / static_cast<Index>(g.extent[d]);
                    }
                    else
                    {
                        q = g.magic[d] == 0 ? x : __umulhi(x, g.magic[d]) >> g.shift[d];
                    }
                    c[d] = x - q * static_cast<Index>(g.extent[d]);
                    x    = q;
                }
            }

            template <typename Index>
            __device__ __forceinline__ int64_t dot(int32_t rank,
                                                   Index const (&c)[kGettMaxDims],
                                                   int64_t const* stride)
            {
                int64_t off = 0;
                for(int d = 0; d < kGettMaxDims; d++)
                {
                    if(d >= rank)
                    {
                        break;
                    }
                    off += static_cast<int64_t>(c[d]) * stride[d];
                }
                return off;
            }

            // An operand value rounded once to the 16-bit compute type.
            template <typename Acc>
            __device__ __forceinline__ Acc roundOperand(Acc y, int32_t round)
            {
                if(round == static_cast<int32_t>(GettRound::F16))
                {
                    return static_cast<Acc>(static_cast<float>(static_cast<_Float16>(y)));
                }
                if(round == static_cast<int32_t>(GettRound::BF16))
                {
                    uint16_t const bits = sizeof(Acc) == 8 ? doubleToBf16Bits(y)
                                                           : floatToBf16Bits(static_cast<float>(y));
                    return static_cast<Acc>(bf16BitsToFloat(bits));
                }
                return y;
            }

            // Element `off` of a tensor (real: v[0]; complex: v[0] + i v[1]), transformed.
            template <typename Acc, bool Cplx>
            __device__ __forceinline__ void load(void const* p,
                                                 int64_t     off,
                                                 int32_t     type,
                                                 int32_t     op,
                                                 int32_t     conj,
                                                 int32_t     round,
                                                 Acc (&v)[2])
            {
                if constexpr(Cplx)
                {
                    if(type == HIPTENSOR_C_64F)
                    {
                        double const* q = static_cast<double const*>(p) + 2 * off;
                        v[0]            = static_cast<Acc>(q[0]);
                        v[1]            = static_cast<Acc>(q[1]);
                    }
                    else
                    {
                        float const* q = static_cast<float const*>(p) + 2 * off;
                        v[0]           = static_cast<Acc>(q[0]);
                        v[1]           = static_cast<Acc>(q[1]);
                    }
                    if(conj)
                    {
                        v[1] = -v[1];
                    }
                }
                else
                {
                    v[0] = roundOperand(unaryOp(loadAs<Acc>(p, off, type), op), round);
                    v[1] = Acc(0);
                }
            }

            template <typename Acc, bool Cplx>
            __device__ __forceinline__ void
                store(void* p, int64_t off, int32_t type, Acc const (&v)[2])
            {
                if constexpr(Cplx)
                {
                    if(type == HIPTENSOR_C_64F)
                    {
                        double* q = static_cast<double*>(p) + 2 * off;
                        q[0]      = static_cast<double>(v[0]);
                        q[1]      = static_cast<double>(v[1]);
                    }
                    else
                    {
                        float* q = static_cast<float*>(p) + 2 * off;
                        q[0]     = static_cast<float>(v[0]);
                        q[1]     = static_cast<float>(v[1]);
                    }
                }
                else
                {
                    storeFrom(p, off, type, v[0]);
                }
            }
        } // namespace gett

        // Acc: the accumulation type (float or double); Cplx: complex data.
        template <typename Acc, bool Cplx, bool Idx64>
        __global__ __launch_bounds__(kGettBlock) void gettKernel(GettArgs args)
        {
            using namespace gett;
            using Index         = typename std::conditional<Idx64, uint64_t, uint32_t>::type;
            constexpr int Parts = Cplx ? 2 : 1;

            __shared__ Acc sA[Parts][kGettBK][kGettBM + 1];
            __shared__ Acc sB[Parts][kGettBK][kGettBN + 1];

            int64_t const tile = blockIdx.x;
            int64_t const m0   = (tile / args.tilesN) * kGettBM;
            int64_t const n0   = (tile % args.tilesN) * kGettBN;

            // the batch index: offsets of A, B, C and D
            int64_t base[4] = {};
            {
                int64_t l = blockIdx.y;
                for(int d = 0; d < kGettMaxBatch; d++)
                {
                    if(d >= args.lRank)
                    {
                        break;
                    }
                    int64_t const c = l % args.lExtent[d];
                    l /= args.lExtent[d];
                    for(int t = 0; t < 4; t++)
                    {
                        base[t] += c * args.lStride[t][d];
                    }
                }
            }

            int const tid = static_cast<int>(threadIdx.x);
            int const tx  = tid % kSide;
            int const ty  = tid / kSide;

            Acc acc[Parts][kMicro][kMicro] = {};

            bool const alphaLive = args.alpha[0] != 0.0 || args.alpha[1] != 0.0;
            for(int64_t k0 = 0; alphaLive && k0 < args.nK; k0 += kGettBK)
            {
                // A's slice: kGettBM x kGettBK elements, along M or along K
                for(int e = tid; e < kGettBM * kGettBK; e += kGettBlock)
                {
                    int const     m  = args.aAlongM ? e % kGettBM : e / kGettBK;
                    int const     kk = args.aAlongM ? e / kGettBM : e % kGettBK;
                    int64_t const gm = m0 + m, gk = k0 + kk;
                    Acc           v[2] = {Acc(0), Acc(0)};
                    if(gm < args.nM && gk < args.nK)
                    {
                        Index cm[kGettMaxDims], ck[kGettMaxDims];
                        coords<Idx64>(args.m, static_cast<Index>(gm), cm);
                        coords<Idx64>(args.k, static_cast<Index>(gk), ck);
                        int64_t const off = base[0] + dot(args.m.rank, cm, args.mStrideA)
                                            + dot(args.k.rank, ck, args.kStrideA);
                        load<Acc, Cplx>(
                            args.A, off, args.type, args.opA, args.conjA, args.round, v);
                    }
                    for(int p = 0; p < Parts; p++)
                    {
                        sA[p][kk][m] = v[p];
                    }
                }
                // B's slice: kGettBN x kGettBK elements, along N or along K
                for(int e = tid; e < kGettBN * kGettBK; e += kGettBlock)
                {
                    int const     n  = args.bAlongN ? e % kGettBN : e / kGettBK;
                    int const     kk = args.bAlongN ? e / kGettBN : e % kGettBK;
                    int64_t const gn = n0 + n, gk = k0 + kk;
                    Acc           v[2] = {Acc(0), Acc(0)};
                    if(gn < args.nN && gk < args.nK)
                    {
                        Index cn[kGettMaxDims], ck[kGettMaxDims];
                        coords<Idx64>(args.n, static_cast<Index>(gn), cn);
                        coords<Idx64>(args.k, static_cast<Index>(gk), ck);
                        int64_t const off = base[1] + dot(args.n.rank, cn, args.nStrideB)
                                            + dot(args.k.rank, ck, args.kStrideB);
                        load<Acc, Cplx>(
                            args.B, off, args.type, args.opB, args.conjB, args.round, v);
                    }
                    for(int p = 0; p < Parts; p++)
                    {
                        sB[p][kk][n] = v[p];
                    }
                }
                __syncthreads();

                for(int kk = 0; kk < kGettBK; kk++)
                {
                    Acc a[Parts][kMicro], b[Parts][kMicro];
                    for(int i = 0; i < kMicro; i++)
                    {
                        for(int p = 0; p < Parts; p++)
                        {
                            a[p][i] = sA[p][kk][ty * kMicro + i];
                            b[p][i] = sB[p][kk][tx * kMicro + i];
                        }
                    }
                    for(int i = 0; i < kMicro; i++)
                    {
                        for(int j = 0; j < kMicro; j++)
                        {
                            if constexpr(Cplx)
                            {
                                acc[0][i][j] += a[0][i] * b[0][j];
                                acc[0][i][j] -= a[1][i] * b[1][j];
                                acc[1][i][j] += a[0][i] * b[1][j];
                                acc[1][i][j] += a[1][i] * b[0][j];
                            }
                            else
                            {
                                acc[0][i][j] += a[0][i] * b[0][j];
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // D = alpha acc + beta opC(C)
            Acc const  ar = static_cast<Acc>(args.alpha[0]), ai = static_cast<Acc>(args.alpha[1]);
            Acc const  br = static_cast<Acc>(args.beta[0]), bi = static_cast<Acc>(args.beta[1]);
            bool const betaLive = args.beta[0] != 0.0 || args.beta[1] != 0.0;
            for(int i = 0; i < kMicro; i++)
            {
                int64_t const gm = m0 + ty * kMicro + i;
                if(gm >= args.nM)
                {
                    break;
                }
                Index cm[kGettMaxDims];
                coords<Idx64>(args.m, static_cast<Index>(gm), cm);
                int64_t const mC = base[2] + dot(args.m.rank, cm, args.mStrideC);
                int64_t const mD = base[3] + dot(args.m.rank, cm, args.mStrideD);
                for(int j = 0; j < kMicro; j++)
                {
                    int64_t const gn = n0 + tx * kMicro + j;
                    if(gn >= args.nN)
                    {
                        break;
                    }
                    Index cn[kGettMaxDims];
                    coords<Idx64>(args.n, static_cast<Index>(gn), cn);
                    Acc out[2] = {Acc(0), Acc(0)};
                    if(alphaLive)
                    {
                        Acc const r = acc[0][i][j], im = Cplx ? acc[Parts - 1][i][j] : Acc(0);
                        out[0] = ar * r - ai * im;
                        out[1] = ar * im + ai * r;
                    }
                    if(betaLive)
                    {
                        Acc c[2];
                        load<Acc, Cplx>(args.C,
                                        mC + dot(args.n.rank, cn, args.nStrideC),
                                        args.type,
                                        args.opC,
                                        args.conjC,
                                        static_cast<int32_t>(GettRound::None),
                                        c);
                        out[0] += br * c[0] - bi * c[1];
                        out[1] += br * c[1] + bi * c[0];
                    }
                    store<Acc, Cplx>(
                        args.D, mD + dot(args.n.rank, cn, args.nStrideD), args.type, out);
                }
            }
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_GETT_KERNEL_HPP
