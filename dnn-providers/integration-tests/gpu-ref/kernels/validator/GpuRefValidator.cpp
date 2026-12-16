// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// GPU reference validator kernels - compiled at runtime via HipRTC.
// DATA_TYPE must be defined at compile time via -DDATA_TYPE=<type>.
// COMPUTE_TYPE must be defined for accumulation precision.
// LOCAL_SIZE must be defined as the launch block size (validateRms reduces per block).
//
// Both reference and implementation tensors share the same element type.
// validateAllClose/validateExact set a single atomic failureFlag (0 = all passed,
// 1 = any failed); validateRms accumulates the totals the host needs for the ratio.

#include "GpuRefTypes.h"
#include "GpuRefValidatorArgs.h"

#ifndef REF_PACKED
#define REF_PACKED 0
#endif

#ifndef IMPL_PACKED
#define IMPL_PACKED 0
#endif

using namespace gpu_ref;

// True when x is the value Tensor::fillWithSentinelValue() leaves in an unwritten integer
// output: the type's maximum. CpuIntReferenceValidation rejects it on either side, and so
// must validateExact or the two sites grade the same data differently. Floating-point
// types return false: their sentinel is NaN, which validateAllClose already rejects.
// Every kernel here is compiled for every DATA_TYPE, so this must compile for all of them.
template <typename T>
__device__ inline bool isIntegerSentinel(T x)
{
    if constexpr(__is_same(T, signed char))
    {
        return x == __INT8_MAX__;
    }
    else if constexpr(__is_same(T, unsigned char))
    {
        return x == __UINT8_MAX__;
    }
    else if constexpr(__is_same(T, int))
    {
        return x == __INT32_MAX__;
    }
    else if constexpr(__is_same(T, long long))
    {
        return x == __LONG_LONG_MAX__;
    }
    else
    {
        return false;
    }
}

// Decompose a linear element index into strided offsets for two tensors.
// Computes multi-dimensional coordinates from linearIdx using dims (innermost-last),
// then dot-products with each tensor's strides to get physical offsets.
__device__ inline void decomposeAndComputeOffsets(long long linearIdx,
                                                  const long long* dims,
                                                  const long long* refStrides,
                                                  const long long* implStrides,
                                                  int ndim,
                                                  long long& refOffset,
                                                  long long& implOffset)
{
    refOffset = 0;
    implOffset = 0;
    for(int d = ndim - 1; d >= 0; --d)
    {
        long long coord = linearIdx % dims[d];
        linearIdx /= dims[d];
        refOffset += coord * refStrides[d];
        implOffset += coord * implStrides[d];
    }
}

template <class Args>
__device__ inline void computeValidatorOffsets(long long linearIdx,
                                               const Args& args,
                                               long long& refOffset,
                                               long long& implOffset)
{
    refOffset = linearIdx;
    implOffset = linearIdx;
    if(args.ndim > 0)
    {
        const long long* dims = (args.ndim > 8) ? args.extDims : args.dims;
        const long long* refStrides = (args.ndim > 8) ? args.extRefStrides : args.refStrides;
        const long long* implStrides = (args.ndim > 8) ? args.extImplStrides : args.implStrides;
        decomposeAndComputeOffsets(
            linearIdx, dims, refStrides, implStrides, args.ndim, refOffset, implOffset);
    }
}

__device__ inline bool
    evalAllCloseElement(long long idx, const ValidatorArgs& args, MismatchRecord& rec)
{
    long long refIdx = idx;
    long long implIdx = idx;
    computeValidatorOffsets(idx, args, refIdx, implIdx);

    const auto refVal = toAccum(loadSubByteElement<DATA_TYPE, REF_PACKED>(args.reference, refIdx));
    const auto implVal
        = toAccum(loadSubByteElement<DATA_TYPE, IMPL_PACKED>(args.implementation, implIdx));

    if(args.matchInfinities != 0 && isinf(refVal) && isinf(implVal)
       && ((__builtin_signbit(refVal) != 0) == (__builtin_signbit(implVal) != 0)))
    {
        return false;
    }

    const auto absDiff = fabs(implVal - refVal);
    const auto threshold = static_cast<COMPUTE_TYPE>(args.absoluteTolerance)
                           + static_cast<COMPUTE_TYPE>(args.relativeTolerance) * fabs(refVal);

    if(isnan(refVal) || isnan(implVal) || isinf(refVal) || isinf(implVal))
    {
        rec.linearIdx = idx;
        rec.refVal = static_cast<double>(refVal);
        rec.implVal = static_cast<double>(implVal);
        rec.absDiff = static_cast<double>(absDiff);
        rec.threshold = static_cast<double>(threshold);
        rec.refInt = 0;
        rec.implInt = 0;
        rec.intAbsDiff = 0ULL;
        rec.kind = 1;
        rec.pad = 0;
        return true;
    }

    if(absDiff > threshold)
    {
        rec.linearIdx = idx;
        rec.refVal = static_cast<double>(refVal);
        rec.implVal = static_cast<double>(implVal);
        rec.absDiff = static_cast<double>(absDiff);
        rec.threshold = static_cast<double>(threshold);
        rec.refInt = 0;
        rec.implInt = 0;
        rec.intAbsDiff = 0ULL;
        rec.kind = 0;
        rec.pad = 0;
        return true;
    }

    return false;
}

__device__ inline bool isWorseAllCloseMismatch(const MismatchRecord& a, const MismatchRecord& b)
{
    const bool aSpecial = (a.kind != 0);
    const bool bSpecial = (b.kind != 0);
    if(aSpecial != bSpecial)
    {
        return aSpecial;
    }
    if(aSpecial)
    {
        return a.linearIdx < b.linearIdx;
    }
    const bool aNan = isnan(a.absDiff);
    const bool bNan = isnan(b.absDiff);
    if(aNan != bNan)
    {
        return aNan;
    }
    if(a.absDiff != b.absDiff)
    {
        return a.absDiff > b.absDiff;
    }
    return a.linearIdx < b.linearIdx;
}

__device__ inline bool isWorseExactMismatch(const MismatchRecord& a, const MismatchRecord& b)
{
    const bool aSentinel = (a.kind != 0);
    const bool bSentinel = (b.kind != 0);
    if(aSentinel != bSentinel)
    {
        return aSentinel;
    }
    if(a.intAbsDiff != b.intAbsDiff)
    {
        return a.intAbsDiff > b.intAbsDiff;
    }
    return a.linearIdx < b.linearIdx;
}

// Floating-point allClose validation kernel.
// For each element i: passes if |impl[i] - ref[i]| <= atol + rtol * |ref[i]|
// Fails on NaN or Inf in either tensor (unless matchInfinities accepts same-signed infinities).
// Sets failureFlag to 1 atomically if any element fails.
extern "C" __global__ void validateAllClose(ValidatorArgs args)
{
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < args.totalElements;
        idx += gridStride)
    {
        if(*args.failureFlag != 0)
        {
            return;
        }

        long long refIdx = idx;
        long long implIdx = idx;
        computeValidatorOffsets(idx, args, refIdx, implIdx);

        const auto refVal
            = toAccum(loadSubByteElement<DATA_TYPE, REF_PACKED>(args.reference, refIdx));
        const auto implVal
            = toAccum(loadSubByteElement<DATA_TYPE, IMPL_PACKED>(args.implementation, implIdx));

        if(args.matchInfinities != 0 && isinf(refVal) && isinf(implVal)
           && ((__builtin_signbit(refVal) != 0) == (__builtin_signbit(implVal) != 0)))
        {
            continue;
        }

        if(isnan(refVal) || isnan(implVal) || isinf(refVal) || isinf(implVal))
        {
            atomicMax(args.failureFlag, 1);
            return;
        }

        const auto absDiff = fabs(implVal - refVal);
        const auto threshold = static_cast<COMPUTE_TYPE>(args.absoluteTolerance)
                               + static_cast<COMPUTE_TYPE>(args.relativeTolerance) * fabs(refVal);

        if(absDiff > threshold)
        {
            atomicMax(args.failureFlag, 1);
            return;
        }
    }
}

// Top-N mismatch collection kernel for floating-point allClose (launched only on failure).
extern "C" __global__ void collectAllCloseMismatches(ValidatorArgs args)
{
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    if(args.totalElements <= static_cast<long long>(args.maxRecords))
    {
        for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                            + static_cast<long long>(threadIdx.x);
            idx < args.totalElements;
            idx += gridStride)
        {
            MismatchRecord rec{};
            if(evalAllCloseElement(idx, args, rec))
            {
                atomicAdd(args.totalMismatchCount, 1ULL);
                const unsigned int slot = atomicAdd(args.recordedCount, 1u);
                if(slot < static_cast<unsigned int>(args.maxRecords))
                {
                    args.mismatchRecords[slot] = rec;
                }
            }
        }
        return;
    }

    __shared__ MismatchRecord bestRec[LOCAL_SIZE];
    __shared__ int hasBest[LOCAL_SIZE];

    const unsigned int lid = threadIdx.x;

    MismatchRecord localRec{};
    int localHas = 0;
    const unsigned int halfCap = static_cast<unsigned int>(args.maxRecords) / 2u;

    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < args.totalElements;
        idx += gridStride)
    {
        MismatchRecord rec{};
        if(evalAllCloseElement(idx, args, rec))
        {
            atomicAdd(args.totalMismatchCount, 1ULL);

            if(halfCap > 0u)
            {
                const unsigned int slot = atomicAdd(&args.recordedCount[0], 1u);
                if(slot < halfCap)
                {
                    args.mismatchRecords[slot] = rec;
                }
            }

            if(localHas == 0 || isWorseAllCloseMismatch(rec, localRec))
            {
                localRec = rec;
                localHas = 1;
            }
        }
    }

    bestRec[lid] = localRec;
    hasBest[lid] = localHas;
    __syncthreads();

    for(unsigned int stride = LOCAL_SIZE >> 1; stride > 0; stride >>= 1)
    {
        if(lid < stride)
        {
            if(hasBest[lid + stride] != 0)
            {
                if(hasBest[lid] == 0
                   || isWorseAllCloseMismatch(bestRec[lid + stride], bestRec[lid]))
                {
                    bestRec[lid] = bestRec[lid + stride];
                    hasBest[lid] = 1;
                }
            }
        }
        __syncthreads();
    }

    if(lid == 0 && hasBest[0] != 0)
    {
        const unsigned int cap = static_cast<unsigned int>(args.maxRecords);
        const unsigned int halfCap = cap / 2u;
        const unsigned int slot = halfCap + atomicAdd(&args.recordedCount[1], 1u);
        if(slot < cap)
        {
            args.mismatchRecords[slot] = bestRec[0];
        }
    }
}

// Integer exact-equality validation kernel.
// Sets failureFlag to 1 atomically if any element differs, or if either side holds the
// unwritten-output sentinel (see isIntegerSentinel).
extern "C" __global__ void validateExact(ValidatorArgs args)
{
    if constexpr(__is_same(DATA_TYPE, bool) || __is_same(DATA_TYPE, signed char)
                 || __is_same(DATA_TYPE, unsigned char) || __is_same(DATA_TYPE, int)
                 || __is_same(DATA_TYPE, long long))
    {
        const auto* ref = static_cast<const DATA_TYPE*>(args.reference);
        const auto* impl = static_cast<const DATA_TYPE*>(args.implementation);
        const long long gridStride
            = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

        for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                            + static_cast<long long>(threadIdx.x);
            idx < args.totalElements;
            idx += gridStride)
        {
            if(*args.failureFlag != 0)
            {
                return;
            }

            long long refIdx = idx;
            long long implIdx = idx;
            computeValidatorOffsets(idx, args, refIdx, implIdx);

            const auto refVal = ref[refIdx];
            const auto implVal = impl[implIdx];
            if(isIntegerSentinel(refVal) || isIntegerSentinel(implVal) || refVal != implVal)
            {
                atomicMax(args.failureFlag, 1);
                return;
            }
        }
    }
}

// Top-N mismatch collection kernel for integer/boolean exact equality (launched only on failure).
extern "C" __global__ void collectExactMismatches(ValidatorArgs args)
{
    if constexpr(__is_same(DATA_TYPE, bool) || __is_same(DATA_TYPE, signed char)
                 || __is_same(DATA_TYPE, unsigned char) || __is_same(DATA_TYPE, int)
                 || __is_same(DATA_TYPE, long long))
    {
        const auto evalElement = [&](long long idx, MismatchRecord& rec) -> bool {
            const auto* ref = static_cast<const DATA_TYPE*>(args.reference);
            const auto* impl = static_cast<const DATA_TYPE*>(args.implementation);

            long long refIdx = idx;
            long long implIdx = idx;
            computeValidatorOffsets(idx, args, refIdx, implIdx);

            const auto refVal = ref[refIdx];
            const auto implVal = impl[implIdx];
            const bool sentinel = isIntegerSentinel(refVal) || isIntegerSentinel(implVal);
            if(!sentinel && refVal == implVal)
            {
                return false;
            }

            unsigned long long intAbsDiff = 0ULL;
            if constexpr(__is_same(DATA_TYPE, bool))
            {
                intAbsDiff = (refVal != implVal) ? 1ULL : 0ULL;
            }
            else
            {
                const auto refU = static_cast<unsigned long long>(refVal);
                const auto implU = static_cast<unsigned long long>(implVal);
                intAbsDiff = (refVal < implVal) ? (implU - refU) : (refU - implU);
            }

            rec.linearIdx = idx;
            rec.refVal = 0.0;
            rec.implVal = 0.0;
            rec.absDiff = static_cast<double>(intAbsDiff);
            rec.threshold = 0.0;
            rec.refInt = static_cast<long long>(refVal);
            rec.implInt = static_cast<long long>(implVal);
            rec.intAbsDiff = intAbsDiff;
            rec.kind = sentinel ? 2 : 0;
            rec.pad = 0;
            return true;
        };

        const long long gridStride
            = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

        if(args.totalElements <= static_cast<long long>(args.maxRecords))
        {
            for(long long idx
                = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                  + static_cast<long long>(threadIdx.x);
                idx < args.totalElements;
                idx += gridStride)
            {
                MismatchRecord rec{};
                if(evalElement(idx, rec))
                {
                    atomicAdd(args.totalMismatchCount, 1ULL);
                    const unsigned int slot = atomicAdd(args.recordedCount, 1u);
                    if(slot < static_cast<unsigned int>(args.maxRecords))
                    {
                        args.mismatchRecords[slot] = rec;
                    }
                }
            }
            return;
        }

        __shared__ MismatchRecord bestRec[LOCAL_SIZE];
        __shared__ int hasBest[LOCAL_SIZE];

        const unsigned int lid = threadIdx.x;

        MismatchRecord localRec{};
        int localHas = 0;
        const unsigned int halfCap = static_cast<unsigned int>(args.maxRecords) / 2u;

        for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                            + static_cast<long long>(threadIdx.x);
            idx < args.totalElements;
            idx += gridStride)
        {
            MismatchRecord rec{};
            if(evalElement(idx, rec))
            {
                atomicAdd(args.totalMismatchCount, 1ULL);

                if(halfCap > 0u)
                {
                    const unsigned int slot = atomicAdd(&args.recordedCount[0], 1u);
                    if(slot < halfCap)
                    {
                        args.mismatchRecords[slot] = rec;
                    }
                }

                if(localHas == 0 || isWorseExactMismatch(rec, localRec))
                {
                    localRec = rec;
                    localHas = 1;
                }
            }
        }

        bestRec[lid] = localRec;
        hasBest[lid] = localHas;
        __syncthreads();

        for(unsigned int stride = LOCAL_SIZE >> 1; stride > 0; stride >>= 1)
        {
            if(lid < stride)
            {
                if(hasBest[lid + stride] != 0)
                {
                    if(hasBest[lid] == 0
                       || isWorseExactMismatch(bestRec[lid + stride], bestRec[lid]))
                    {
                        bestRec[lid] = bestRec[lid + stride];
                        hasBest[lid] = 1;
                    }
                }
            }
            __syncthreads();
        }

        if(lid == 0 && hasBest[0] != 0)
        {
            const unsigned int cap = static_cast<unsigned int>(args.maxRecords);
            const unsigned int halfCap = cap / 2u;
            const unsigned int slot = halfCap + atomicAdd(&args.recordedCount[1], 1u);
            if(slot < cap)
            {
                args.mismatchRecords[slot] = bestRec[0];
            }
        }
    }
}

// validateRms's tree reduction halves its stride from LOCAL_SIZE / 2, so it needs
// LOCAL_SIZE to be a power of two and to equal blockDim.x (the host launches with the
// same constant it passes as LOCAL_SIZE).
static_assert((LOCAL_SIZE & (LOCAL_SIZE - 1)) == 0, "LOCAL_SIZE must be a power of two");

// Relative-RMS accumulation kernel: MIOpen's aggregate check, the device half of
// CpuFpReferenceMiopenRmsValidation. The host forms
//   sqrt(sum((ref - impl)^2)) / (sqrt(n) * max(max|ref|, max|impl|))
// from the totals this leaves in args.accumulators. Each block reduces its slice in
// shared memory and folds it in with one atomic per total, so a large tensor costs one
// atomic per block rather than per element. Any NaN/Inf fails the whole check, as on
// the host: an unwritten output element is still sentinel-filled.
extern "C" __global__ void validateRms(RmsValidatorArgs args)
{
    __shared__ double squareDifference[LOCAL_SIZE];
    __shared__ double maxRefMagnitude[LOCAL_SIZE];
    __shared__ double maxImplMagnitude[LOCAL_SIZE];

    const unsigned int lid = threadIdx.x;
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    double diffSquared = 0.0;
    double absRef = 0.0;
    double absImpl = 0.0;

    const auto* ref = static_cast<const DATA_TYPE*>(args.reference);
    const auto* impl = static_cast<const DATA_TYPE*>(args.implementation);

    // Out-of-range threads still take part in the reduction below, contributing zeros.
    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < args.totalElements;
        idx += gridStride)
    {
        long long refIdx = idx;
        long long implIdx = idx;
        computeValidatorOffsets(idx, args, refIdx, implIdx);

        const auto refVal = static_cast<double>(toAccum(ref[refIdx]));
        const auto implVal = static_cast<double>(toAccum(impl[implIdx]));

        if(isnan(refVal) || isnan(implVal) || isinf(refVal) || isinf(implVal))
        {
            atomicMax(&args.accumulators->nanOrInf, 1);
        }
        else
        {
            const double diff = refVal - implVal;
            diffSquared += diff * diff;
            absRef = fmax(absRef, fabs(refVal));
            absImpl = fmax(absImpl, fabs(implVal));
        }
    }

    squareDifference[lid] = diffSquared;
    maxRefMagnitude[lid] = absRef;
    maxImplMagnitude[lid] = absImpl;
    __syncthreads();

    for(unsigned int stride = LOCAL_SIZE >> 1; stride > 0; stride >>= 1)
    {
        if(lid < stride)
        {
            squareDifference[lid] += squareDifference[lid + stride];
            maxRefMagnitude[lid] = fmax(maxRefMagnitude[lid], maxRefMagnitude[lid + stride]);
            maxImplMagnitude[lid] = fmax(maxImplMagnitude[lid], maxImplMagnitude[lid + stride]);
        }
        __syncthreads();
    }

    if(lid == 0)
    {
        atomicAdd(&args.accumulators->squareDifference, squareDifference[0]);
        atomicMax(&args.accumulators->maxRefMagnitudeBits,
                  static_cast<unsigned long long>(__double_as_longlong(maxRefMagnitude[0])));
        atomicMax(&args.accumulators->maxImplMagnitudeBits,
                  static_cast<unsigned long long>(__double_as_longlong(maxImplMagnitude[0])));
    }
}
