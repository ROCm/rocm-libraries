// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// GPU reference scaled-dot-product-attention backward kernels.
// Compiled via HipRTC with -DQ_TYPE -DK_TYPE -DV_TYPE -DO_TYPE -DDO_TYPE -DDQ_TYPE -DDK_TYPE
// -DDV_TYPE -DMASK_TYPE -DCOMPUTE_TYPE (float).
//
// Mirrors CpuFpReferenceSdpa::backward exactly, without atomics: each output element is
// accumulated in the CPU's (b, hQ, sq, skv) order.
//   sdpaBwdRowStatsRef  one thread per (b, h, sq): D = sum(dO * O), and the row's LSE (given)
//                       or recomputed max / exp-sum.
//   sdpaBwdDqRef        one workgroup of SDPA_REF_TILE_SIZE threads per (b, h, sq) dQ row with
//                       LDS-tiled dS sharing across D.
//   sdpaBwdDkRef        one workgroup of SDPA_REF_TILE_SIZE threads per (b, hk, skv) dK row with
//                       LDS-tiled dS sharing across D (loops query heads of its KV group).
//   sdpaBwdDvRef        one workgroup of SDPA_REF_TILE_SIZE threads per (b, hv, skv) dV row with
//                       LDS-tiled P sharing across Dv (loops query heads of its KV group).
//   sdpaBwdDSinkRef     one thread per query head: dSink = -sum exp(sink - LSE) * D over the live
//                       rows, in the CPU's (b, sq) order, fp32 accumulate, one rounding.
//   sdpaBwdDBiasRef     one thread per dBias element (loops the dims the bias broadcasts).
// Padding (seq_len_q / seq_len_kv) is never read; padded rows and keys get exactly 0. A row with
// no live key (LSE +-inf, or every score -inf) contributes nothing.

#include "GpuRefSdpaArgs.h"
#include "GpuRefSdpaCommon.hpp"
#include "GpuRefTypes.h"

using namespace gpu_ref;

static_assert(__is_same(COMPUTE_TYPE, float), "GpuRefSdpaBwd requires COMPUTE_TYPE == float");

namespace
{

__device__ inline long long rowIndex(const SdpaBwdArgs& a, long long b, long long h, long long sq)
{
    return (b * a.numHeads + h) * a.seqQ + sq;
}

// The shared score pipeline (scale, softcap, bias, ALiBi) for an unmasked live (sq, skv).
__device__ COMPUTE_TYPE
    score(const SdpaBwdArgs& a, long long b, long long h, long long sq, long long skv)
{
    const auto* q = static_cast<const Q_TYPE*>(a.q);
    const auto* k = static_cast<const K_TYPE*>(a.k);
    const long long kvHeadK = h / (a.numHeads / a.numHeadsK);
    COMPUTE_TYPE dot = static_cast<COMPUTE_TYPE>(0);
    for(long long d = 0; d < a.headDim; ++d)
    {
        dot += toAccum(q[b * a.qStr.s[0] + h * a.qStr.s[1] + sq * a.qStr.s[2] + d * a.qStr.s[3]])
               * toAccum(k[b * a.kStr.s[0] + kvHeadK * a.kStr.s[1] + skv * a.kStr.s[2]
                           + d * a.kStr.s[3]]);
    }
    return sdpa_common::scoreFromDot(a.score, dot, b, h, sq, skv, a.numHeads);
}

// Softmax probability from the row's stats (LSE, or recomputed max and exp-sum).
__device__ COMPUTE_TYPE prob(const SdpaBwdArgs& a, long long row, COMPUTE_TYPE s)
{
    const COMPUTE_TYPE negInf = -__builtin_huge_valf();
    if(a.lse != nullptr)
    {
        const COMPUTE_TYPE lse = a.rowM[row];
        return (lse == negInf || lse == -negInf) ? static_cast<COMPUTE_TYPE>(0) : expf(s - lse);
    }
    if(s == negInf)
    {
        return static_cast<COMPUTE_TYPE>(0);
    }
    const COMPUTE_TYPE e = expf(s - a.rowM[row]);
    return a.rowL[row] > static_cast<COMPUTE_TYPE>(0) ? e / a.rowL[row] : e;
}

// dP = sum_dv dO * V for (b, h, sq, skv).
__device__ COMPUTE_TYPE
    dP(const SdpaBwdArgs& a, long long b, long long h, long long sq, long long skv)
{
    const auto* dO = static_cast<const DO_TYPE*>(a.dO);
    const auto* v = static_cast<const V_TYPE*>(a.v);
    const long long kvHeadV = h / (a.numHeads / a.numHeadsV);
    COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);
    for(long long dv = 0; dv < a.headDimV; ++dv)
    {
        acc += toAccum(
                   dO[b * a.dOStr.s[0] + h * a.dOStr.s[1] + sq * a.dOStr.s[2] + dv * a.dOStr.s[3]])
               * toAccum(v[b * a.vStr.s[0] + kvHeadV * a.vStr.s[1] + skv * a.vStr.s[2]
                           + dv * a.vStr.s[3]]);
    }
    return acc;
}

// Derivative of the logit softcap at (b, h, sq, skv): 1 - tanh^2(s / c) for the scaled score s
// (before bias), or 1 without softcap. dQ and dK take it; dBias and dV do not.
__device__ COMPUTE_TYPE
    softcapGrad(const SdpaBwdArgs& a, long long b, long long h, long long sq, long long skv)
{
    if(a.score.softcap <= 0.0f)
    {
        return static_cast<COMPUTE_TYPE>(1);
    }
    const auto* q = static_cast<const Q_TYPE*>(a.q);
    const auto* k = static_cast<const K_TYPE*>(a.k);
    const long long kvHeadK = h / (a.numHeads / a.numHeadsK);
    COMPUTE_TYPE dot = static_cast<COMPUTE_TYPE>(0);
    for(long long d = 0; d < a.headDim; ++d)
    {
        dot += toAccum(q[b * a.qStr.s[0] + h * a.qStr.s[1] + sq * a.qStr.s[2] + d * a.qStr.s[3]])
               * toAccum(k[b * a.kStr.s[0] + kvHeadK * a.kStr.s[1] + skv * a.kStr.s[2]
                           + d * a.kStr.s[3]]);
    }
    return sdpa_common::softcapGradFromDot(a.score, dot);
}

// Explicit dropout mask value for (b, h, sq, skv); 1 without dropout.
__device__ inline COMPUTE_TYPE
    dropoutMaskAt(const SdpaBwdArgs& a, long long b, long long h, long long sq, long long skv)
{
    return sdpa_common::dropoutAt(a.dropoutMask, a.dropoutMaskStr, b, h, sq, skv);
}

// dS = dropoutScale * P * (mask * dP - D), before the attention scale, for an unmasked live
// (sq, skv). Without dropout this is P * (dP - D).
__device__ COMPUTE_TYPE
    dS(const SdpaBwdArgs& a, long long b, long long h, long long sq, long long skv)
{
    const long long row = rowIndex(a, b, h, sq);
    const COMPUTE_TYPE p = prob(a, row, score(a, b, h, sq, skv));
    return static_cast<COMPUTE_TYPE>(a.dropoutScale) * p
           * (dropoutMaskAt(a, b, h, sq, skv) * dP(a, b, h, sq, skv) - a.rowD[row]);
}

// Sink logit of head h: float, or Q_TYPE (the graph I/O dtype), per the args' flag.
__device__ inline COMPUTE_TYPE sinkAt(const SdpaBwdArgs& a, long long h)
{
    if(a.sinkIsFloat != 0)
    {
        return static_cast<const float*>(a.sink)[h * a.sinkStride];
    }
    return toAccum(static_cast<const Q_TYPE*>(a.sink)[h * a.sinkStride]);
}

} // namespace

extern "C" __global__ void sdpaBwdRowStatsRef(SdpaBwdArgs a)
{
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(idx >= a.batch * a.numHeads * a.seqQ)
    {
        return;
    }
    const long long sq = idx % a.seqQ;
    const long long h = (idx / a.seqQ) % a.numHeads;
    const long long b = idx / (a.seqQ * a.numHeads);
    const long long liveQ = sdpa_common::liveLength(a.seqLenQ, a.seqLenQStride, b, a.seqQ);
    const long long liveKv = sdpa_common::liveLength(a.seqLenKv, a.seqLenKvStride, b, a.seqKv);
    // Padded query rows (sq >= liveQ) are never read by the dQ/dK/dV/dBias kernels.
    if(sq >= liveQ)
    {
        return;
    }
    const COMPUTE_TYPE negInf = -__builtin_huge_valf();
    a.rowD[idx] = 0.0f;
    a.rowDRaw[idx] = 0.0f;
    a.rowM[idx] = negInf;
    a.rowL[idx] = 0.0f;
    const auto* dO = static_cast<const DO_TYPE*>(a.dO);
    const auto* o = static_cast<const O_TYPE*>(a.o);
    COMPUTE_TYPE dVal = static_cast<COMPUTE_TYPE>(0);
    for(long long dv = 0; dv < a.headDimV; ++dv)
    {
        dVal += toAccum(
                    dO[b * a.dOStr.s[0] + h * a.dOStr.s[1] + sq * a.dOStr.s[2] + dv * a.dOStr.s[3]])
                * toAccum(
                    o[b * a.oStr.s[0] + h * a.oStr.s[1] + sq * a.oStr.s[2] + dv * a.oStr.s[3]]);
    }
    a.rowDRaw[idx] = dVal;
    a.rowD[idx] = dVal * static_cast<COMPUTE_TYPE>(a.dropoutScaleInv);
    if(a.lse != nullptr)
    {
        a.rowM[idx] = a.lse[b * a.lseStr.s[0] + h * a.lseStr.s[1] + sq * a.lseStr.s[2]];
        return;
    }
    COMPUTE_TYPE maxVal = negInf;
    for(long long skv = 0; skv < liveKv; ++skv)
    {
        if(!sdpa_common::bandMasked(a.score, sq, skv, liveQ, liveKv))
        {
            const COMPUTE_TYPE s = score(a, b, h, sq, skv);
            maxVal = s > maxVal ? s : maxVal;
        }
    }
    COMPUTE_TYPE sumExp = static_cast<COMPUTE_TYPE>(0);
    for(long long skv = 0; skv < liveKv; ++skv)
    {
        if(!sdpa_common::bandMasked(a.score, sq, skv, liveQ, liveKv))
        {
            const COMPUTE_TYPE s = score(a, b, h, sq, skv);
            if(s != negInf)
            {
                sumExp += expf(s - maxVal);
            }
        }
    }
    a.rowM[idx] = maxVal;
    a.rowL[idx] = sumExp;
}

extern "C" __global__ void sdpaBwdDqRef(SdpaBwdArgs a)
{
    constexpr int TILE = SDPA_REF_TILE_SIZE;
    constexpr int MAX_D_CHUNKS = 8;

    const long long row = static_cast<long long>(blockIdx.x);
    if(row >= a.batch * a.numHeads * a.seqQ)
    {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const long long sq = row % a.seqQ;
    const long long t = row / a.seqQ;
    const long long h = t % a.numHeads;
    const long long b = t / a.numHeads;
    const long long liveQ = sdpa_common::liveLength(a.seqLenQ, a.seqLenQStride, b, a.seqQ);
    const long long liveKv = sdpa_common::liveLength(a.seqLenKv, a.seqLenKvStride, b, a.seqKv);
    const auto* k = static_cast<const K_TYPE*>(a.k);
    const long long kvHeadK = h / (a.numHeads / a.numHeadsK);
    DQ_TYPE* dQ = static_cast<DQ_TYPE*>(a.dQ);
    const long long dqRowBase = b * a.dQStr.s[0] + h * a.dQStr.s[1] + sq * a.dQStr.s[2];

    if(sq >= liveQ)
    {
        for(long long d = tid; d < a.headDim; d += TILE)
        {
            dQ[dqRowBase + d * a.dQStr.s[3]] = fromAccum(static_cast<COMPUTE_TYPE>(0), dQ);
        }
        return;
    }

    __shared__ COMPUTE_TYPE sFactor[TILE];
    __shared__ unsigned char sMasked[TILE];

    for(long long dBase = 0; dBase < a.headDim;
        dBase += static_cast<long long>(TILE) * MAX_D_CHUNKS)
    {
        COMPUTE_TYPE acc[MAX_D_CHUNKS];
        for(int c = 0; c < MAX_D_CHUNKS; ++c)
        {
            acc[c] = static_cast<COMPUTE_TYPE>(0);
        }

        for(long long base = 0; base < liveKv; base += TILE)
        {
            const long long skv = base + tid;
            const int tileLen = static_cast<int>((liveKv - base) < TILE ? (liveKv - base) : TILE);
            if(skv < liveKv && !sdpa_common::bandMasked(a.score, sq, skv, liveQ, liveKv))
            {
                sMasked[tid] = 0U;
                sFactor[tid] = dS(a, b, h, sq, skv) * softcapGrad(a, b, h, sq, skv)
                               * static_cast<COMPUTE_TYPE>(a.score.scale);
            }
            else
            {
                sMasked[tid] = 1U;
                sFactor[tid] = static_cast<COMPUTE_TYPE>(0);
            }
            __syncthreads();

            for(int j = 0; j < tileLen; ++j)
            {
                if(sMasked[j] != 0U)
                {
                    continue;
                }
                const COMPUTE_TYPE factor = sFactor[j];
                const long long kRowBase
                    = b * a.kStr.s[0] + kvHeadK * a.kStr.s[1] + (base + j) * a.kStr.s[2];
                for(int c = 0; c < MAX_D_CHUNKS; ++c)
                {
                    const long long d = dBase + static_cast<long long>(c) * TILE + tid;
                    if(d < a.headDim)
                    {
                        acc[c] += factor * toAccum(k[kRowBase + d * a.kStr.s[3]]);
                    }
                }
            }
            __syncthreads();
        }

        for(int c = 0; c < MAX_D_CHUNKS; ++c)
        {
            const long long d = dBase + static_cast<long long>(c) * TILE + tid;
            if(d < a.headDim)
            {
                dQ[dqRowBase + d * a.dQStr.s[3]] = fromAccum(acc[c], dQ);
            }
        }
    }
}

extern "C" __global__ void sdpaBwdDkRef(SdpaBwdArgs a)
{
    constexpr int TILE = SDPA_REF_TILE_SIZE;
    constexpr int MAX_D_CHUNKS = 8;

    const long long keyRow = static_cast<long long>(blockIdx.x);
    if(keyRow >= a.batch * a.numHeadsK * a.seqKv)
    {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const long long skv = keyRow % a.seqKv;
    const long long t = keyRow / a.seqKv;
    const long long hk = t % a.numHeadsK;
    const long long b = t / a.numHeadsK;
    const long long liveQ = sdpa_common::liveLength(a.seqLenQ, a.seqLenQStride, b, a.seqQ);
    const long long liveKv = sdpa_common::liveLength(a.seqLenKv, a.seqLenKvStride, b, a.seqKv);
    const long long group = a.numHeads / a.numHeadsK;
    const auto* q = static_cast<const Q_TYPE*>(a.q);
    DK_TYPE* dK = static_cast<DK_TYPE*>(a.dK);
    const long long dkRowBase = b * a.dKStr.s[0] + hk * a.dKStr.s[1] + skv * a.dKStr.s[2];

    if(skv >= liveKv)
    {
        for(long long d = tid; d < a.headDim; d += TILE)
        {
            dK[dkRowBase + d * a.dKStr.s[3]] = fromAccum(static_cast<COMPUTE_TYPE>(0), dK);
        }
        return;
    }

    __shared__ COMPUTE_TYPE sFactor[TILE];
    __shared__ unsigned char sMasked[TILE];

    for(long long dBase = 0; dBase < a.headDim;
        dBase += static_cast<long long>(TILE) * MAX_D_CHUNKS)
    {
        COMPUTE_TYPE acc[MAX_D_CHUNKS];
        for(int c = 0; c < MAX_D_CHUNKS; ++c)
        {
            acc[c] = static_cast<COMPUTE_TYPE>(0);
        }

        for(long long h = hk * group; h < (hk + 1) * group; ++h)
        {
            for(long long base = 0; base < liveQ; base += TILE)
            {
                const long long sq = base + tid;
                const int tileLen = static_cast<int>((liveQ - base) < TILE ? (liveQ - base) : TILE);
                if(sq < liveQ && !sdpa_common::bandMasked(a.score, sq, skv, liveQ, liveKv))
                {
                    sMasked[tid] = 0U;
                    sFactor[tid] = dS(a, b, h, sq, skv) * softcapGrad(a, b, h, sq, skv)
                                   * static_cast<COMPUTE_TYPE>(a.score.scale);
                }
                else
                {
                    sMasked[tid] = 1U;
                    sFactor[tid] = static_cast<COMPUTE_TYPE>(0);
                }
                __syncthreads();

                for(int j = 0; j < tileLen; ++j)
                {
                    if(sMasked[j] != 0U)
                    {
                        continue;
                    }
                    const COMPUTE_TYPE factor = sFactor[j];
                    const long long qRowBase
                        = b * a.qStr.s[0] + h * a.qStr.s[1] + (base + j) * a.qStr.s[2];
                    for(int c = 0; c < MAX_D_CHUNKS; ++c)
                    {
                        const long long d = dBase + static_cast<long long>(c) * TILE + tid;
                        if(d < a.headDim)
                        {
                            acc[c] += factor * toAccum(q[qRowBase + d * a.qStr.s[3]]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        for(int c = 0; c < MAX_D_CHUNKS; ++c)
        {
            const long long d = dBase + static_cast<long long>(c) * TILE + tid;
            if(d < a.headDim)
            {
                dK[dkRowBase + d * a.dKStr.s[3]] = fromAccum(acc[c], dK);
            }
        }
    }
}

extern "C" __global__ void sdpaBwdDvRef(SdpaBwdArgs a)
{
    constexpr int TILE = SDPA_REF_TILE_SIZE;
    constexpr int MAX_D_CHUNKS = 8;

    const long long keyRow = static_cast<long long>(blockIdx.x);
    if(keyRow >= a.batch * a.numHeadsV * a.seqKv)
    {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const long long skv = keyRow % a.seqKv;
    const long long t = keyRow / a.seqKv;
    const long long hv = t % a.numHeadsV;
    const long long b = t / a.numHeadsV;
    const long long liveQ = sdpa_common::liveLength(a.seqLenQ, a.seqLenQStride, b, a.seqQ);
    const long long liveKv = sdpa_common::liveLength(a.seqLenKv, a.seqLenKvStride, b, a.seqKv);
    const long long group = a.numHeads / a.numHeadsV;
    const auto* dO = static_cast<const DO_TYPE*>(a.dO);
    DV_TYPE* dV = static_cast<DV_TYPE*>(a.dV);
    const long long dvRowBase = b * a.dVStr.s[0] + hv * a.dVStr.s[1] + skv * a.dVStr.s[2];

    if(skv >= liveKv)
    {
        for(long long dv = tid; dv < a.headDimV; dv += TILE)
        {
            dV[dvRowBase + dv * a.dVStr.s[3]] = fromAccum(static_cast<COMPUTE_TYPE>(0), dV);
        }
        return;
    }

    __shared__ COMPUTE_TYPE sProb[TILE];
    __shared__ unsigned char sMasked[TILE];

    for(long long dBase = 0; dBase < a.headDimV;
        dBase += static_cast<long long>(TILE) * MAX_D_CHUNKS)
    {
        COMPUTE_TYPE acc[MAX_D_CHUNKS];
        for(int c = 0; c < MAX_D_CHUNKS; ++c)
        {
            acc[c] = static_cast<COMPUTE_TYPE>(0);
        }

        for(long long h = hv * group; h < (hv + 1) * group; ++h)
        {
            for(long long base = 0; base < liveQ; base += TILE)
            {
                const long long sq = base + tid;
                const int tileLen = static_cast<int>((liveQ - base) < TILE ? (liveQ - base) : TILE);
                if(sq < liveQ && !sdpa_common::bandMasked(a.score, sq, skv, liveQ, liveKv))
                {
                    sMasked[tid] = 0U;
                    sProb[tid] = prob(a, rowIndex(a, b, h, sq), score(a, b, h, sq, skv))
                                 * static_cast<COMPUTE_TYPE>(a.dropoutScale)
                                 * dropoutMaskAt(a, b, h, sq, skv);
                }
                else
                {
                    sMasked[tid] = 1U;
                    sProb[tid] = static_cast<COMPUTE_TYPE>(0);
                }
                __syncthreads();

                for(int j = 0; j < tileLen; ++j)
                {
                    if(sMasked[j] != 0U)
                    {
                        continue;
                    }
                    const COMPUTE_TYPE p = sProb[j];
                    const long long doRowBase
                        = b * a.dOStr.s[0] + h * a.dOStr.s[1] + (base + j) * a.dOStr.s[2];
                    for(int c = 0; c < MAX_D_CHUNKS; ++c)
                    {
                        const long long dv = dBase + static_cast<long long>(c) * TILE + tid;
                        if(dv < a.headDimV)
                        {
                            acc[c] += p * toAccum(dO[doRowBase + dv * a.dOStr.s[3]]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        for(int c = 0; c < MAX_D_CHUNKS; ++c)
        {
            const long long dv = dBase + static_cast<long long>(c) * TILE + tid;
            if(dv < a.headDimV)
            {
                dV[dvRowBase + dv * a.dVStr.s[3]] = fromAccum(acc[c], dV);
            }
        }
    }
}

extern "C" __global__ void sdpaBwdDBiasRef(SdpaBwdArgs a)
{
    // Element of the bias tensor (rank maskRank, right-aligned onto (b, h, sq, skv)).
    long long count = 1;
    for(int i = 0; i < a.score.maskRank; ++i)
    {
        count *= a.score.maskDims[i];
    }
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(idx >= count)
    {
        return;
    }
    long long maskIdx[4] = {0, 0, 0, 0};
    long long rem = idx;
    for(int i = a.score.maskRank - 1; i >= 0; --i)
    {
        maskIdx[i] = rem % a.score.maskDims[i];
        rem /= a.score.maskDims[i];
    }
    // Per context dim: a fixed index, or the full range when the bias broadcasts over it.
    const long long extent[4] = {a.batch, a.numHeads, a.seqQ, a.seqKv};
    long long lo[4];
    long long hi[4];
    for(int c = 0; c < 4; ++c)
    {
        const int m = c - (4 - a.score.maskRank);
        if(m >= 0 && a.score.maskDims[m] != 1)
        {
            lo[c] = maskIdx[m];
            hi[c] = maskIdx[m] + 1;
        }
        else
        {
            lo[c] = 0;
            hi[c] = extent[c];
        }
    }
    COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);
    for(long long b = lo[0]; b < hi[0]; ++b)
    {
        const long long liveQ = sdpa_common::liveLength(a.seqLenQ, a.seqLenQStride, b, a.seqQ);
        const long long liveKv = sdpa_common::liveLength(a.seqLenKv, a.seqLenKvStride, b, a.seqKv);
        for(long long h = lo[1]; h < hi[1]; ++h)
        {
            for(long long sq = lo[2]; sq < hi[2] && sq < liveQ; ++sq)
            {
                for(long long skv = lo[3]; skv < hi[3] && skv < liveKv; ++skv)
                {
                    if(!sdpa_common::bandMasked(a.score, sq, skv, liveQ, liveKv))
                    {
                        acc += dS(a, b, h, sq, skv);
                    }
                }
            }
        }
    }
    MASK_TYPE* dBias = static_cast<MASK_TYPE*>(a.dBias);
    long long offset = 0;
    for(int i = 0; i < a.score.maskRank; ++i)
    {
        offset += maskIdx[i] * a.dBiasStr.s[i];
    }
    dBias[offset] = fromAccum(acc, dBias);
}

extern "C" __global__ void sdpaBwdDSinkRef(SdpaBwdArgs a)
{
    const long long h = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(h >= a.numHeads)
    {
        return;
    }
    const COMPUTE_TYPE negInf = -__builtin_huge_valf();
    const COMPUTE_TYPE sink = sinkAt(a, h);
    COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);
    for(long long b = 0; b < a.batch; ++b)
    {
        const long long liveQ = sdpa_common::liveLength(a.seqLenQ, a.seqLenQStride, b, a.seqQ);
        for(long long sq = 0; sq < liveQ; ++sq)
        {
            const long long row = rowIndex(a, b, h, sq);
            const COMPUTE_TYPE lse = a.rowM[row];
            // A row with neither a key nor a sink (LSE +-inf) has no probability mass.
            if(lse == negInf || lse == -negInf)
            {
                continue;
            }
            acc += expf(sink - lse) * a.rowDRaw[row];
        }
    }
    // dSink = -sum(P_sink * D); D is the raw rowsum, never scaled by the dropout inverse.
    if(a.dSinkIsFloat != 0)
    {
        static_cast<float*>(a.dSink)[h * a.dSinkStride] = -acc;
    }
    else
    {
        Q_TYPE* dSink = static_cast<Q_TYPE*>(a.dSink);
        dSink[h * a.dSinkStride] = fromAccum(-acc, dSink);
    }
}
