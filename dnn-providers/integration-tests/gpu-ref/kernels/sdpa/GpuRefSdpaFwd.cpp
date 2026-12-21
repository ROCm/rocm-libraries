// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// GPU reference scaled-dot-product-attention forward kernel.
// Compiled via HipRTC with -DQ_TYPE=<type> -DK_TYPE=<type> -DV_TYPE=<type>
// -DO_TYPE=<type> -DCOMPUTE_TYPE=<type> -DMASK_TYPE=<type>.
// MASK_TYPE is the dtype of the additive attention mask (float, half or bfloat16);
// it is converted to float on read and is independent of COMPUTE_TYPE.
// One workgroup of SDPA_REF_TILE_SIZE threads per query row (b, h, sq) with LDS-tiled key
// scores, preserving three-pass fp32 softmax in exact skv order. Uses stride-based indexing.
// Default mode reproduces the fp32-softmax algorithm of CpuFpReferenceSdpa::forward.
// Provider-attuned modes can model lower-precision softmax-probability storage before P@V.
// FMA contraction is enabled so the matmuls round like provider asm kernels
// (fused multiply-add), which makes the GPU reference diverge from the CPU oracle by
// both FMA-vs-separate-multiply/add noise and host-libm-vs-device-math differences.

#include "GpuRefSdpaArgs.h"
#include "GpuRefSdpaCommon.hpp"
#include "GpuRefTypes.h"

using namespace gpu_ref;

// The kernel computes in float: expf, -__builtin_huge_valf(), and the std::exp-matching
// softmax all assume it. COMPUTE_TYPE is float by design (see buildSdpaDefines); enforce it
// so a non-float compute path fails loudly at compile time instead of silently truncating.
static_assert(__is_same(COMPUTE_TYPE, float), "GpuRefSdpaFwd requires COMPUTE_TYPE == float");

#define SDPA_SOFTMAX_PROBABILITY_FLOAT 0
#define SDPA_SOFTMAX_PROBABILITY_BFLOAT16_RTNE 1
#define SDPA_SOFTMAX_PROBABILITY_BFLOAT16_RTZ 2

#ifndef SDPA_SOFTMAX_PROBABILITY_MODE
#define SDPA_SOFTMAX_PROBABILITY_MODE SDPA_SOFTMAX_PROBABILITY_FLOAT
#endif

namespace
{

__device__ inline float truncatePositiveFloatToBfloat16(float value)
{
    // Softmax probabilities are non-negative, so clearing the low 16 mantissa bits
    // is exactly round-toward-zero for the bf16 P-storage cast.
    unsigned int bits = __builtin_bit_cast(unsigned int, value) & 0xFFFF0000U;
    return __builtin_bit_cast(float, bits);
}

__device__ inline COMPUTE_TYPE storeSoftmaxProbability(COMPUTE_TYPE probability)
{
#if SDPA_SOFTMAX_PROBABILITY_MODE == SDPA_SOFTMAX_PROBABILITY_FLOAT
    return probability;
#elif SDPA_SOFTMAX_PROBABILITY_MODE == SDPA_SOFTMAX_PROBABILITY_BFLOAT16_RTNE
    return static_cast<COMPUTE_TYPE>(static_cast<__bf16>(probability));
#elif SDPA_SOFTMAX_PROBABILITY_MODE == SDPA_SOFTMAX_PROBABILITY_BFLOAT16_RTZ
    // Softmax probabilities are non-negative, so truncating the low 16 mantissa bits
    // implements round-toward-zero for the provider's P-storage cast.
    return static_cast<COMPUTE_TYPE>(truncatePositiveFloatToBfloat16(probability));
#else
#error "Unsupported SDPA_SOFTMAX_PROBABILITY_MODE"
#endif
}

// Cooperative workgroup max-reduction over a power-of-two shared tile. Synchronizes before
// returning so callers can immediately reuse `sTile`.
__device__ inline COMPUTE_TYPE
    blockMax(COMPUTE_TYPE* sTile, int tid, int tileSize, COMPUTE_TYPE value)
{
    sTile[tid] = value;
    __syncthreads();
    for(int stride = tileSize / 2; stride > 0; stride /= 2)
    {
        if(tid < stride && sTile[tid + stride] > sTile[tid])
        {
            sTile[tid] = sTile[tid + stride];
        }
        __syncthreads();
    }
    const COMPUTE_TYPE result = sTile[0];
    __syncthreads();
    return result;
}

// cuDNN Max / Sum_exp outputs (CpuFpReferenceSdpa rowMax / rowSumExp), called by thread 0
// of each row workgroup like the LSE write.
__device__ inline void writeRowStats(const SdpaFwdArgs& args,
                                     long long b,
                                     long long h,
                                     long long sq,
                                     COMPUTE_TYPE maxVal,
                                     COMPUTE_TYPE sumExp)
{
    if(args.rowMax != nullptr)
    {
        static_cast<float*>(args.rowMax)[b * args.rowMaxStr.s[0] + h * args.rowMaxStr.s[1]
                                         + sq * args.rowMaxStr.s[2]]
            = static_cast<float>(maxVal);
    }
    if(args.rowSumExp != nullptr)
    {
        static_cast<float*>(args.rowSumExp)[b * args.rowSumExpStr.s[0] + h * args.rowSumExpStr.s[1]
                                            + sq * args.rowSumExpStr.s[2]]
            = static_cast<float>(sumExp);
    }
}

} // namespace

extern "C" __global__ void sdpaFwdRef(SdpaFwdArgs args)
{
    constexpr int TILE_K = SDPA_REF_TILE_SIZE;
    constexpr int MAX_DV_CHUNKS = 8;

    auto* q = static_cast<const Q_TYPE*>(args.q);
    auto* k = static_cast<const K_TYPE*>(args.k);
    auto* v = static_cast<const V_TYPE*>(args.v);
    auto* o = static_cast<O_TYPE*>(args.o);
    auto* lse = static_cast<float*>(args.lse);

    // One workgroup of TILE_K threads per (b, h, sq) query row. Each key score is
    // computed once cooperatively across the workgroup and shared in LDS, eliminating
    // headDimV-way redundant Q*K^T recomputation while preserving exact skv order.
    const long long totalRows = args.batch * args.numHeads * args.seqQ;
    const long long row = static_cast<long long>(blockIdx.x);
    if(row >= totalRows)
    {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const long long sq = row % args.seqQ;
    const long long tmp = row / args.seqQ;
    const long long h = tmp % args.numHeads;
    const long long b = tmp / args.numHeads;

    const long long kvHeadK = h / (args.numHeads / args.numHeadsK);
    const long long kvHeadV = h / (args.numHeads / args.numHeadsV);

    const long long liveQ = sdpa_common::liveLength(
        args.seqLenQ, args.seqLenQStride, b, args.seqQ, args.seqLenQIsCumulative);
    const long long liveKv = sdpa_common::liveLength(
        args.seqLenKv, args.seqLenKvStride, b, args.seqKv, args.seqLenKvIsCumulative);

    auto rowOffset = [&](const int* table,
                         long long strB,
                         long long strT,
                         long long blockSize,
                         const SdpaStrides& str,
                         long long skv) -> long long {
        if(table == nullptr)
        {
            return b * str.s[0] + skv * str.s[2];
        }
        long long block = static_cast<long long>(table[b * strB + (skv / blockSize) * strT]);
        return block * str.s[0] + (skv % blockSize) * str.s[2];
    };

    const COMPUTE_TYPE negInf = -__builtin_huge_valf();
    const long long qRowBase = b * args.qStr.s[0] + h * args.qStr.s[1] + sq * args.qStr.s[2];
    const long long oRowBase = b * args.oStr.s[0] + h * args.oStr.s[1] + sq * args.oStr.s[2];
    const long long lseIdx = b * args.lseStr.s[0] + h * args.lseStr.s[1] + sq * args.lseStr.s[2];
    O_TYPE* tag = nullptr;

    auto score = [&](long long skv) -> COMPUTE_TYPE {
        if(sdpa_common::bandMasked(args.score, sq, skv, liveQ, liveKv)
           || sdpa_common::blockMasked(args.score, b, h, sq, skv))
        {
            return negInf;
        }
        const long long kRowBase = rowOffset(args.pageTableK,
                                             args.pageTableKStrB,
                                             args.pageTableKStrT,
                                             args.blockSizeK,
                                             args.kStr,
                                             skv)
                                   + kvHeadK * args.kStr.s[1];
        COMPUTE_TYPE dot = static_cast<COMPUTE_TYPE>(0);
        for(long long d = 0; d < args.headDim; ++d)
        {
            dot += toAccum(q[qRowBase + d * args.qStr.s[3]])
                   * toAccum(k[kRowBase + d * args.kStr.s[3]]);
        }
        return sdpa_common::scoreFromDot(args.score, dot, b, h, sq, skv, args.numHeads);
    };

    auto writeEmptyRow = [&]() {
        for(long long dv = tid; dv < args.headDimV; dv += TILE_K)
        {
            o[oRowBase + dv * args.oStr.s[3]] = fromAccum(static_cast<COMPUTE_TYPE>(0), tag);
        }
        if(tid == 0)
        {
            if(lse != nullptr)
            {
                lse[lseIdx] = negInf;
            }
            writeRowStats(args, b, h, sq, negInf, static_cast<COMPUTE_TYPE>(0));
        }
    };

    if(sq >= liveQ)
    {
        writeEmptyRow();
        return;
    }

    __shared__ COMPUTE_TYPE sTile[TILE_K];
    __shared__ unsigned char sMasked[TILE_K];
    __shared__ COMPUTE_TYPE sSumExp;

    COMPUTE_TYPE sink = negInf;
    if(args.sink != nullptr)
    {
        sink = args.sinkIsFloat != 0
                   ? static_cast<const float*>(args.sink)[h * args.sinkStride]
                   : toAccum(static_cast<const Q_TYPE*>(args.sink)[h * args.sinkStride]);
    }

    // PASS 1: cooperative softmax maximum.
    COMPUTE_TYPE localMax = sink;
    for(long long base = 0; base < liveKv; base += TILE_K)
    {
        const long long skv = base + tid;
        if(skv < liveKv)
        {
            const COMPUTE_TYPE s = score(skv);
            if(s > localMax)
            {
                localMax = s;
            }
        }
    }
    const COMPUTE_TYPE maxVal = blockMax(sTile, tid, TILE_K, localMax);

    if(maxVal == negInf)
    {
        writeEmptyRow();
        return;
    }

    // PASS 2: cooperative softmax denominator in exact skv order.
    COMPUTE_TYPE runningSumExp
        = sink == negInf ? static_cast<COMPUTE_TYPE>(0) : expf(sink - maxVal);
    for(long long base = 0; base < liveKv; base += TILE_K)
    {
        const long long skv = base + tid;
        const int tileLen = static_cast<int>((liveKv - base) < TILE_K ? (liveKv - base) : TILE_K);
        sTile[tid] = (skv < liveKv) ? expf(score(skv) - maxVal) : static_cast<COMPUTE_TYPE>(0);
        __syncthreads();
        if(tid == 0)
        {
            for(int j = 0; j < tileLen; ++j)
            {
                runningSumExp += sTile[j];
            }
        }
        __syncthreads();
    }
    if(tid == 0)
    {
        sSumExp = runningSumExp;
    }
    __syncthreads();
    const COMPUTE_TYPE sumExp = sSumExp;

    // PASS 3: cooperative probability tile + exact-order weighted sum over V.
    COMPUTE_TYPE threadAmax = static_cast<COMPUTE_TYPE>(0);
    for(long long dvBase = 0; dvBase < args.headDimV;
        dvBase += static_cast<long long>(TILE_K) * MAX_DV_CHUNKS)
    {
        COMPUTE_TYPE weighted[MAX_DV_CHUNKS];
        for(int c = 0; c < MAX_DV_CHUNKS; ++c)
        {
            weighted[c] = static_cast<COMPUTE_TYPE>(0);
        }

        for(long long base = 0; base < liveKv; base += TILE_K)
        {
            const long long skv = base + tid;
            const int tileLen
                = static_cast<int>((liveKv - base) < TILE_K ? (liveKv - base) : TILE_K);
            if(skv < liveKv)
            {
                const bool masked = sdpa_common::bandMasked(args.score, sq, skv, liveQ, liveKv)
                                    || sdpa_common::blockMasked(args.score, b, h, sq, skv);
                sMasked[tid] = masked ? 1U : 0U;
                if(!masked)
                {
                    const COMPUTE_TYPE s = score(skv);
                    COMPUTE_TYPE e = expf(s - maxVal);
                    if(dvBase == 0 && e > threadAmax)
                    {
                        threadAmax = e;
                    }
                    if(args.pFp8Format != 0)
                    {
                        e = roundToFp8(e * args.scaleS, args.pFp8Format) * args.descaleS;
                    }
                    COMPUTE_TYPE probability = storeSoftmaxProbability(e / sumExp);
                    if(args.dropoutMask != nullptr)
                    {
                        probability *= static_cast<COMPUTE_TYPE>(args.dropoutScale)
                                       * sdpa_common::dropoutAt(
                                           args.dropoutMask, args.dropoutMaskStr, b, h, sq, skv);
                    }
                    sTile[tid] = probability;
                }
                else
                {
                    sTile[tid] = static_cast<COMPUTE_TYPE>(0);
                }
            }
            else
            {
                sMasked[tid] = 1U;
                sTile[tid] = static_cast<COMPUTE_TYPE>(0);
            }
            __syncthreads();

            for(int j = 0; j < tileLen; ++j)
            {
                if(sMasked[j] != 0U)
                {
                    continue;
                }
                const COMPUTE_TYPE probVal = sTile[j];
                const long long vRowBase = rowOffset(args.pageTableV,
                                                     args.pageTableVStrB,
                                                     args.pageTableVStrT,
                                                     args.blockSizeV,
                                                     args.vStr,
                                                     base + j)
                                           + kvHeadV * args.vStr.s[1];
                for(int c = 0; c < MAX_DV_CHUNKS; ++c)
                {
                    const long long dv = dvBase + static_cast<long long>(c) * TILE_K + tid;
                    if(dv < args.headDimV)
                    {
                        weighted[c] += probVal * toAccum(v[vRowBase + dv * args.vStr.s[3]]);
                    }
                }
            }
            __syncthreads();
        }

        for(int c = 0; c < MAX_DV_CHUNKS; ++c)
        {
            const long long dv = dvBase + static_cast<long long>(c) * TILE_K + tid;
            if(dv < args.headDimV)
            {
                o[oRowBase + dv * args.oStr.s[3]] = fromAccum(weighted[c], tag);
            }
        }
    }

    if(args.amaxS != nullptr)
    {
        const COMPUTE_TYPE rowAmax = blockMax(sTile, tid, TILE_K, threadAmax);
        if(tid == 0)
        {
            atomicMax(reinterpret_cast<unsigned int*>(args.amaxS),
                      __builtin_bit_cast(unsigned int, static_cast<float>(rowAmax)));
        }
    }

    if(tid == 0)
    {
        if(lse != nullptr)
        {
            lse[lseIdx] = static_cast<float>(maxVal) + logf(sumExp);
        }
        writeRowStats(args, b, h, sq, maxVal, sumExp);
    }
}
