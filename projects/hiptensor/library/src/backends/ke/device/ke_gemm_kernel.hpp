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

// The GEMM kernel of the KE backend (see ke_gemm.hpp). Each workgroup of kGemmBlock threads
// computes a tile of D (gemmTile) at one batch index and one split-K range. Its wavefronts tile
// the tile as the direct kernel's matrix-core body does, each a grid of the target's 16 x 16
// atoms (ke_mma.hpp). The K steps of A and B go through two LDS buffers: while the wavefronts
// multiply the step in one, the next step's 16-byte loads are in registers, and are stored into
// the other buffer after. A is stored as rows of M with K consecutive, B as rows of N, so each
// lane reads its fragment with one LDS load.

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_GEMM_KERNEL_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_GEMM_KERNEL_HPP

#include <hip/hip_runtime.h>

#include "../ke_gemm.hpp"
#include "ke_gett_kernel.hpp"
#include "ke_mma.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace gemm
        {
            using Bytes16 = uint32_t __attribute__((ext_vector_type(4)));
            using Bytes8  = uint32_t __attribute__((ext_vector_type(2)));

            // The elements added to each LDS row: rows stay 16-byte aligned for the stores and
            // the fragment loads, and successive rows start in other banks.
            template <typename Atom>
            constexpr int padOf()
            {
                constexpr int frag = static_cast<int>(sizeof(typename Atom::AFrag));
                return (frag > 16 ? frag : 16) / static_cast<int>(sizeof(typename Atom::Elem));
            }

            // One K step of an operand, Rows x BK elements, held in registers between its global
            // loads and its LDS stores: kPer vectors of V elements per thread. Along K (K
            // contiguous) vector i of a thread is at row e / (BK / V), K (e % (BK / V)) V with
            // e = tid + i kGemmBlock; along the rows (rows contiguous) the thread's vectors are
            // rows rb V.., K kb kPer + i, so that each row's kPer elements are stored together.
            template <typename T, int Rows, int BK>
            struct Step
            {
                static constexpr int V          = 16 / static_cast<int>(sizeof(T));
                static constexpr int kPer       = Rows * BK / V / kGemmBlock;
                static constexpr int kRowBlocks = Rows / V;
                static_assert(Rows * BK % (V * kGemmBlock) == 0, "the step must fill the threads");
                static_assert(kGemmBlock % kRowBlocks == 0, "the row blocks must fill the threads");
                union
                {
                    Bytes16 raw[kPer];
                    T       e[kPer][V];
                };
            };

            // Loads the K step from k0 of an operand: rows r0.. (nRows of them), K up to kEnd,
            // zeros past them.
            template <typename T, int Rows, int BK>
            __device__ __forceinline__ void load(T const*           p,
                                                 int64_t            sRow,
                                                 int64_t            sK,
                                                 bool               alongK,
                                                 bool               vector,
                                                 int64_t            r0,
                                                 int64_t            nRows,
                                                 int64_t            k0,
                                                 int64_t            kEnd,
                                                 Step<T, Rows, BK>& s)
            {
                using S           = Step<T, Rows, BK>;
                constexpr int V   = S::V;
                int const     tid = static_cast<int>(threadIdx.x);
                for(int i = 0; i < S::kPer; i++)
                {
                    int64_t row, k;
                    if(alongK)
                    {
                        int const e = tid + i * kGemmBlock;
                        row         = r0 + e / (BK / V);
                        k           = k0 + (e % (BK / V)) * V;
                    }
                    else
                    {
                        row = r0 + (tid % S::kRowBlocks) * V;
                        k   = k0 + (tid / S::kRowBlocks) * S::kPer + i;
                    }
                    bool const full
                        = alongK ? row < nRows && k + V <= kEnd : row + V <= nRows && k < kEnd;
                    if(vector && full)
                    {
                        s.raw[i] = *reinterpret_cast<Bytes16 const*>(p + row * sRow + k * sK);
                        continue;
                    }
                    for(int j = 0; j < V; j++)
                    {
                        int64_t const rj = alongK ? row : row + j;
                        int64_t const kj = alongK ? k + j : k;
                        s.e[i][j]        = rj < nRows && kj < kEnd ? p[rj * sRow + kj * sK] : T(0);
                    }
                }
            }

            // Stores `n` consecutive elements at `dst` (aligned to their size, or to 16 bytes).
            template <typename T, int N>
            __device__ __forceinline__ void storeRun(T* dst, T const (&v)[N])
            {
                constexpr int bytes = N * static_cast<int>(sizeof(T));
                if constexpr(bytes == 4)
                {
                    uint32_t w;
                    __builtin_memcpy(&w, v, 4);
                    *reinterpret_cast<uint32_t*>(dst) = w;
                }
                else if constexpr(bytes == 8)
                {
                    Bytes8 w;
                    __builtin_memcpy(&w, v, 8);
                    *reinterpret_cast<Bytes8*>(dst) = w;
                }
                else if constexpr(bytes % 16 == 0)
                {
                    for(int c = 0; c < bytes / 16; c++)
                    {
                        Bytes16 w;
                        __builtin_memcpy(&w, reinterpret_cast<char const*>(v) + 16 * c, 16);
                        *reinterpret_cast<Bytes16*>(reinterpret_cast<char*>(dst) + 16 * c) = w;
                    }
                }
                else
                {
                    for(int j = 0; j < N; j++)
                    {
                        dst[j] = v[j];
                    }
                }
            }

            // Stores a loaded step into its LDS buffer (rows of BK + Pad elements, K
            // consecutive): along K one 16-byte store per vector; along the rows the thread's
            // kPer vectors transposed, one store of kPer elements per row.
            template <typename T, int Rows, int BK, int Pad>
            __device__ __forceinline__ void
                store(Step<T, Rows, BK> const& s, bool alongK, T (*lds)[BK + Pad])
            {
                using S           = Step<T, Rows, BK>;
                constexpr int V   = S::V;
                int const     tid = static_cast<int>(threadIdx.x);
                if(alongK)
                {
                    for(int i = 0; i < S::kPer; i++)
                    {
                        int const e = tid + i * kGemmBlock;
                        *reinterpret_cast<Bytes16*>(&lds[e / (BK / V)][(e % (BK / V)) * V])
                            = s.raw[i];
                    }
                    return;
                }
                int const row = (tid % S::kRowBlocks) * V;
                int const k   = (tid / S::kRowBlocks) * S::kPer;
                for(int j = 0; j < V; j++)
                {
                    T run[S::kPer];
                    for(int i = 0; i < S::kPer; i++)
                    {
                        run[i] = s.e[i][j];
                    }
                    storeRun(&lds[row + j][k], run);
                }
            }

            template <typename Atom, int Kind, int Config, bool Idx64>
            __device__ void body(GemmArgs const& args)
            {
                using T                    = typename Atom::Elem;
                using Acc                  = typename Atom::AccT;
                constexpr GemmTile t       = gemmTile(static_cast<GettKind>(Kind), Config);
                constexpr int      BM      = t.m;
                constexpr int      BN      = t.n;
                constexpr int      BK      = t.k;
                constexpr int      Bufs    = t.buffers;
                constexpr int      Pad     = padOf<Atom>();
                constexpr int      kWaves  = kGemmBlock / Atom::kWave;
                constexpr int      kWavesN = 2;
                constexpr int      kWavesM = kWaves / kWavesN;
                constexpr int      kTileM  = BM / kWavesM;
                constexpr int      kTileN  = BN / kWavesN;
                constexpr int      kAtomsM = kTileM / 16;
                constexpr int      kAtomsN = kTileN / 16;
                static_assert(kAtomsM > 0 && kAtomsN > 0, "the wave tile holds whole atoms");
                static_assert(BK % Atom::kK == 0, "the K step holds whole atoms");
                __shared__ T sA[Bufs][BM][BK + Pad];
                __shared__ T sB[Bufs][BN][BK + Pad];

                GettArgs const& o = args.out;
                // tiles in groups of 8 along M, for L2 reuse of B's columns
                int64_t const tile   = blockIdx.x;
                int64_t const per    = 8 * o.tilesN;
                int64_t const firstM = (tile / per) * 8;
                int64_t const gsize  = args.tilesM - firstM < 8 ? args.tilesM - firstM : 8;
                int64_t const m0     = (firstM + (tile % per) % gsize) * BM;
                int64_t const n0     = ((tile % per) / gsize) * BN;
                int64_t const l      = blockIdx.y;
                int64_t       base[4];
                gett::batchBase(o, l, base);
                T const* const pA
                    = static_cast<T const*>(args.a) + (args.aBatch < 0 ? base[0] : l * args.aBatch);
                T const* const pB
                    = static_cast<T const*>(args.b) + (args.bBatch < 0 ? base[1] : l * args.bBatch);
                bool const aAlongK = args.aStrideK == 1 || args.aStrideM != 1;
                bool const bAlongK = args.bStrideK == 1 || args.bStrideN != 1;

                int const wave = static_cast<int>(threadIdx.x) / Atom::kWave;
                int const lane = static_cast<int>(threadIdx.x) % Atom::kWave;
                int const wm   = (wave / kWavesN) * kTileM;
                int const wn   = (wave % kWavesN) * kTileN;

                int64_t const kBegin    = static_cast<int64_t>(blockIdx.z) * args.kChunk;
                int64_t const kEnd      = kBegin + args.kChunk < o.nK ? kBegin + args.kChunk : o.nK;
                bool const    alphaLive = o.alpha[0] != 0.0 || o.alpha[1] != 0.0;
                int64_t const steps
                    = alphaLive && kEnd > kBegin ? (kEnd - kBegin + BK - 1) / BK : 0;

                typename Atom::DFrag acc[kAtomsM][kAtomsN] = {};
                Step<T, BM, BK>      ra;
                Step<T, BN, BK>      rb;
                auto const           fetch = [&](int64_t k0) {
                    load(pA,
                         args.aStrideM,
                         args.aStrideK,
                         aAlongK,
                         args.aVector,
                         m0,
                         o.nM,
                         k0,
                         kEnd,
                         ra);
                    load(pB,
                         args.bStrideN,
                         args.bStrideK,
                         bAlongK,
                         args.bVector,
                         n0,
                         o.nN,
                         k0,
                         kEnd,
                         rb);
                };
                auto const put = [&](int buf) {
                    store<T, BM, BK, Pad>(ra, aAlongK, sA[buf]);
                    store<T, BN, BK, Pad>(rb, bAlongK, sB[buf]);
                };
                auto const multiply = [&](int buf) {
                    for(int kk = 0; kk < BK; kk += Atom::kK)
                    {
                        typename Atom::AFrag a[kAtomsM], b[kAtomsN];
                        for(int i = 0; i < kAtomsM; i++)
                        {
                            a[i] = *reinterpret_cast<typename Atom::AFrag const*>(
                                &sA[buf][wm + 16 * i + Atom::aRow(lane, 0)]
                                   [kk + Atom::aK(lane, 0)]);
                        }
                        for(int j = 0; j < kAtomsN; j++)
                        {
                            b[j] = *reinterpret_cast<typename Atom::AFrag const*>(
                                &sB[buf][wn + 16 * j + Atom::aRow(lane, 0)]
                                   [kk + Atom::aK(lane, 0)]);
                        }
                        for(int i = 0; i < kAtomsM; i++)
                        {
                            for(int j = 0; j < kAtomsN; j++)
                            {
                                acc[i][j] = Atom::mma(a[i], b[j], acc[i][j]);
                            }
                        }
                    }
                };

                if(steps > 0)
                {
                    fetch(kBegin);
                }
                if constexpr(Bufs == 2)
                {
                    // the next step's loads in flight while this one is multiplied, then stored
                    // into the other buffer
                    if(steps > 0)
                    {
                        put(0);
                        __syncthreads();
                    }
                    for(int64_t s = 0; s < steps; s++)
                    {
                        int const  cur  = static_cast<int>(s & 1);
                        bool const next = s + 1 < steps;
                        if(next)
                        {
                            fetch(kBegin + (s + 1) * BK);
                        }
                        multiply(cur);
                        if(next)
                        {
                            put(cur ^ 1);
                        }
                        __syncthreads();
                    }
                }
                else
                {
                    // one buffer: stored, then the next step's loads in flight while it is
                    // multiplied
                    for(int64_t s = 0; s < steps; s++)
                    {
                        put(0);
                        __syncthreads();
                        if(s + 1 < steps)
                        {
                            fetch(kBegin + (s + 1) * BK);
                        }
                        multiply(0);
                        __syncthreads();
                    }
                }

                for(int i = 0; i < kAtomsM; i++)
                {
                    for(int j = 0; j < kAtomsN; j++)
                    {
                        for(int e = 0; e < Atom::kDElems; e++)
                        {
                            int64_t const gm = m0 + wm + 16 * i + Atom::dRow(lane, e);
                            int64_t const gn = n0 + wn + 16 * j + Atom::dCol(lane, e);
                            if(args.split > 1)
                            {
                                if(gm < o.nM && gn < o.nN)
                                {
                                    int64_t const plane
                                        = static_cast<int64_t>(blockIdx.z) * gridDim.y + l;
                                    static_cast<Acc*>(args.partial)[(plane * o.nM + gm) * o.nN + gn]
                                        = acc[i][j][e];
                                }
                            }
                            else
                            {
                                gett::storeOutput<Acc, false, Idx64>(
                                    o, base, gm, gn, acc[i][j][e], Acc(0));
                            }
                        }
                    }
                }
            }
        } // namespace gemm

        // Kind: the operand kind (mma::Kind); Config: the index in kGemmTiles[Kind]. Compiles to
        // nothing on targets without the kind's atom (the planner does not launch it there).
        template <int Kind, int Config, bool Idx64>
        __global__ void __launch_bounds__(kGemmBlock) gemmKernel(GemmArgs args)
        {
            using Atom = mma::Atom<Kind>;
            if constexpr(Atom::kAvailable)
            {
                gemm::body<Atom, Kind, Config, Idx64>(args);
            }
        }

        // The split-K final kernel: D = alpha (the sum of the partial tiles) + beta opC(C) over
        // the nM x nN x batches outputs (a grid-stride loop).
        template <typename Acc, bool Idx64>
        __global__ void __launch_bounds__(kGemmBlock) gemmFinalKernel(GemmArgs args)
        {
            GettArgs const& o       = args.out;
            int64_t const   plane   = o.nM * o.nN;
            int64_t const   batches = gridDim.y;
            Acc const*      partial = static_cast<Acc const*>(args.partial);
            for(int64_t x = static_cast<int64_t>(blockIdx.x) * kGemmBlock + threadIdx.x; x < plane;
                x += static_cast<int64_t>(gridDim.x) * kGemmBlock)
            {
                int64_t const l = blockIdx.y;
                Acc           sum(0);
                for(int s = 0; s < args.split; s++)
                {
                    sum += partial[(s * batches + l) * plane + x];
                }
                int64_t base[4];
                gett::batchBase(o, l, base);
                gett::storeOutput<Acc, false, Idx64>(o, base, x / o.nN, x % o.nN, sum, Acc(0));
            }
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_GEMM_KERNEL_HPP
