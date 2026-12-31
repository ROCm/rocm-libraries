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
#include "ke_mma.hpp"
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

            // The rounding of an operator's result on 16-bit data: to the data's type (the
            // operator maps an element of the tensor to an element of its type).
            __device__ __forceinline__ int32_t roundOfType(int32_t type, int32_t op)
            {
                if(op == HIPTENSOR_OP_IDENTITY || op == HIPTENSOR_OP_UNKNOWN)
                {
                    return static_cast<int32_t>(GettRound::None);
                }
                return type == HIPTENSOR_R_16F    ? static_cast<int32_t>(GettRound::F16)
                       : type == HIPTENSOR_R_16BF ? static_cast<int32_t>(GettRound::BF16)
                                                  : static_cast<int32_t>(GettRound::None);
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

        namespace gett
        {
            template <int Parts, typename Acc>
            using Slice = Acc[Parts][kGettBK][kGettBM + 1];

            // The batch offsets of A, B, C and D of workgroup y index `l`.
            __device__ __forceinline__ void
                batchBase(GettArgs const& args, int64_t l, int64_t (&base)[4])
            {
                for(int t = 0; t < 4; t++)
                {
                    base[t] = 0;
                }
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

            // Stages the K slice from k0 of A (rows m0..) into sA[.][k][m] and of B (columns n0..)
            // into sB[.][k][n], transformed and rounded; zero past the extents.
            template <typename Acc, bool Cplx, bool Idx64, int Parts>
            __device__ __forceinline__ void stage(GettArgs const& args,
                                                  int64_t         k0,
                                                  int64_t         m0,
                                                  int64_t         n0,
                                                  int64_t const (&base)[4],
                                                  Slice<Parts, Acc>& sA,
                                                  Slice<Parts, Acc>& sB)
            {
                using Index   = typename std::conditional<Idx64, uint64_t, uint32_t>::type;
                int const tid = static_cast<int>(threadIdx.x);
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
            }

            // D at (gm, gn) = alpha acc + beta opC(C); nothing past the extents.
            template <typename Acc, bool Cplx, bool Idx64>
            __device__ __forceinline__ void storeOutput(GettArgs const& args,
                                                        int64_t const (&base)[4],
                                                        int64_t gm,
                                                        int64_t gn,
                                                        Acc     re,
                                                        Acc     im)
            {
                using Index = typename std::conditional<Idx64, uint64_t, uint32_t>::type;
                if(gm >= args.nM || gn >= args.nN)
                {
                    return;
                }
                Index cm[kGettMaxDims], cn[kGettMaxDims];
                coords<Idx64>(args.m, static_cast<Index>(gm), cm);
                coords<Idx64>(args.n, static_cast<Index>(gn), cn);
                Acc const ar = static_cast<Acc>(args.alpha[0]),
                          ai = static_cast<Acc>(args.alpha[1]);
                Acc const br = static_cast<Acc>(args.beta[0]), bi = static_cast<Acc>(args.beta[1]);
                Acc       out[2] = {Acc(0), Acc(0)};
                if(args.alpha[0] != 0.0 || args.alpha[1] != 0.0)
                {
                    out[0] = ar * re - ai * im;
                    out[1] = ar * im + ai * re;
                }
                if(args.beta[0] != 0.0 || args.beta[1] != 0.0)
                {
                    Acc c[2];
                    load<Acc, Cplx>(args.C,
                                    base[2] + dot(args.m.rank, cm, args.mStrideC)
                                        + dot(args.n.rank, cn, args.nStrideC),
                                    args.type,
                                    args.opC,
                                    args.conjC,
                                    roundOfType(args.type, args.opC),
                                    c);
                    out[0] += br * c[0] - bi * c[1];
                    out[1] += br * c[1] + bi * c[0];
                }
                store<Acc, Cplx>(args.D,
                                 base[3] + dot(args.m.rank, cm, args.mStrideD)
                                     + dot(args.n.rank, cn, args.nStrideD),
                                 args.type,
                                 out);
            }

            // The FMA body: each of the 16 x 16 threads accumulates a kMicro x kMicro block.
            template <typename Acc, bool Cplx, bool Idx64>
            __device__ void fmaBody(GettArgs const& args)
            {
                constexpr int Parts = Cplx ? 2 : 1;
                __shared__ Slice<Parts, Acc> sA, sB;

                int64_t const tile = blockIdx.x;
                int64_t const m0   = (tile / args.tilesN) * kGettBM;
                int64_t const n0   = (tile % args.tilesN) * kGettBN;
                int64_t       base[4];
                batchBase(args, blockIdx.y, base);

                int const tid = static_cast<int>(threadIdx.x);
                int const tx  = tid % kSide;
                int const ty  = tid / kSide;

                Acc        acc[Parts][kMicro][kMicro] = {};
                bool const alphaLive = args.alpha[0] != 0.0 || args.alpha[1] != 0.0;
                for(int64_t k0 = 0; alphaLive && k0 < args.nK; k0 += kGettBK)
                {
                    stage<Acc, Cplx, Idx64, Parts>(args, k0, m0, n0, base, sA, sB);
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
                for(int i = 0; i < kMicro; i++)
                {
                    for(int j = 0; j < kMicro; j++)
                    {
                        storeOutput<Acc, Cplx, Idx64>(args,
                                                      base,
                                                      m0 + ty * kMicro + i,
                                                      n0 + tx * kMicro + j,
                                                      acc[0][i][j],
                                                      Cplx ? acc[Parts - 1][i][j] : Acc(0));
                    }
                }
            }

            // The matrix-core body: the wavefronts of the workgroup tile its 64 x 64 block of D
            // (wave64: 2 x 2 wavefronts of 32 x 32; wave32: 4 x 2 of 16 x 32), each a grid of
            // 16 x 16 atoms fed from the staged slices.
            template <typename Atom, bool Idx64>
            __device__ void mmaBody(GettArgs const& args)
            {
                using Acc             = typename Atom::AccT;
                constexpr int kWaves  = kGettBlock / Atom::kWave;
                constexpr int kWavesN = 2;
                constexpr int kWavesM = kWaves / kWavesN;
                constexpr int kTileM  = kGettBM / kWavesM;
                constexpr int kTileN  = kGettBN / kWavesN;
                constexpr int kAtomsM = kTileM / 16;
                constexpr int kAtomsN = kTileN / 16;
                __shared__ Slice<1, Acc> sA, sB;

                int64_t const tile = blockIdx.x;
                int64_t const m0   = (tile / args.tilesN) * kGettBM;
                int64_t const n0   = (tile % args.tilesN) * kGettBN;
                int64_t       base[4];
                batchBase(args, blockIdx.y, base);

                int const wave = static_cast<int>(threadIdx.x) / Atom::kWave;
                int const lane = static_cast<int>(threadIdx.x) % Atom::kWave;
                int const wm   = (wave / kWavesN) * kTileM;
                int const wn   = (wave % kWavesN) * kTileN;

                typename Atom::DFrag acc[kAtomsM][kAtomsN] = {};
                bool const           alphaLive = args.alpha[0] != 0.0 || args.alpha[1] != 0.0;
                for(int64_t k0 = 0; alphaLive && k0 < args.nK; k0 += kGettBK)
                {
                    stage<Acc, false, Idx64, 1>(args, k0, m0, n0, base, sA, sB);
                    __syncthreads();
                    for(int kk = 0; kk < kGettBK; kk += Atom::kK)
                    {
                        typename Atom::AFrag a[kAtomsM], b[kAtomsN];
                        for(int i = 0; i < kAtomsM; i++)
                        {
                            if constexpr(Atom::kAElems == 1)
                            {
                                a[i] = Atom::in(sA[0][kk + Atom::aK(lane, 0)]
                                                  [wm + 16 * i + Atom::aRow(lane, 0)]);
                            }
                            else
                            {
                                for(int j = 0; j < Atom::kAElems; j++)
                                {
                                    a[i][j] = Atom::in(sA[0][kk + Atom::aK(lane, j)]
                                                         [wm + 16 * i + Atom::aRow(lane, j)]);
                                }
                            }
                        }
                        for(int i = 0; i < kAtomsN; i++)
                        {
                            if constexpr(Atom::kAElems == 1)
                            {
                                b[i] = Atom::in(sB[0][kk + Atom::aK(lane, 0)]
                                                  [wn + 16 * i + Atom::aRow(lane, 0)]);
                            }
                            else
                            {
                                for(int j = 0; j < Atom::kAElems; j++)
                                {
                                    b[i][j] = Atom::in(sB[0][kk + Atom::aK(lane, j)]
                                                         [wn + 16 * i + Atom::aRow(lane, j)]);
                                }
                            }
                        }
                        for(int i = 0; i < kAtomsM; i++)
                        {
                            for(int j = 0; j < kAtomsN; j++)
                            {
                                acc[i][j] = Atom::mma(a[i], b[j], acc[i][j]);
                            }
                        }
                    }
                    __syncthreads();
                }
                for(int i = 0; i < kAtomsM; i++)
                {
                    for(int j = 0; j < kAtomsN; j++)
                    {
                        for(int e = 0; e < Atom::kDElems; e++)
                        {
                            storeOutput<Acc, false, Idx64>(args,
                                                           base,
                                                           m0 + wm + 16 * i + Atom::dRow(lane, e),
                                                           n0 + wn + 16 * j + Atom::dCol(lane, e),
                                                           acc[i][j][e],
                                                           Acc(0));
                        }
                    }
                }
            }
        } // namespace gett

        // Acc: the accumulation type (float or double); Cplx: complex data. The FMA kernel.
        template <typename Acc, bool Cplx, bool Idx64>
        __global__ __launch_bounds__(kGettBlock) void gettKernel(GettArgs args)
        {
            gett::fmaBody<Acc, Cplx, Idx64>(args);
        }

        // The matrix-core kernel of operand kind `Kind` (real data); on a target without an atom
        // for it, the FMA body with the kind's accumulation type.
        template <int Kind, bool Idx64>
        __global__ __launch_bounds__(kGettBlock) void gettMmaKernel(GettArgs args)
        {
            using Atom = mma::Atom<Kind>;
            if constexpr(Atom::kAvailable)
            {
                gett::mmaBody<Atom, Idx64>(args);
            }
            else
            {
                gett::fmaBody<std::conditional_t<Kind == mma::F64, double, float>, false, Idx64>(
                    args);
            }
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_GETT_KERNEL_HPP
