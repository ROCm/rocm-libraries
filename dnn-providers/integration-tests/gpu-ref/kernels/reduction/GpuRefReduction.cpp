// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference reduction kernel.
// Compiled via HipRTC with -DINPUT_TYPE=<type> -DOUTPUT_TYPE=<type> -DCOMPUTE_TYPE=<type>
// -DMODE=<mode> -DLOCAL_SIZE=<value>.
// Each thread block computes one output element, reducing over the relevant
// reduction dimensions of the input tensor in parallel across the threads.

#include "GpuRefTypes.h"

using namespace gpu_ref;

constexpr ReductionMode mode = static_cast<ReductionMode>(MODE);

template <typename T>
__device__ inline bool isNanValue(T v)
{
    if constexpr(__is_same(T, double))
    {
        return isnan(v);
    }
    else
    {
        return isnan(static_cast<float>(v));
    }
}

__device__ inline COMPUTE_TYPE initAccumulator()
{
    if constexpr(mode == ReductionMode::MUL || mode == ReductionMode::MUL_NO_ZEROS)
    {
        return static_cast<COMPUTE_TYPE>(1);
    }
    else if constexpr(mode == ReductionMode::MIN_OP)
    {
        return safeConvert<COMPUTE_TYPE>(__builtin_inff());
    }
    else if constexpr(mode == ReductionMode::MAX_OP)
    {
        return safeConvert<COMPUTE_TYPE>(-__builtin_inff());
    }
    else
    {
        return static_cast<COMPUTE_TYPE>(0);
    }
}

__device__ inline void accumulate(COMPUTE_TYPE* acc, COMPUTE_TYPE val)
{
    if constexpr(mode == ReductionMode::ADD || mode == ReductionMode::AVG)
    {
        *acc = *acc + val;
    }
    else if constexpr(mode == ReductionMode::MUL)
    {
        *acc = *acc * val;
    }
    else if constexpr(mode == ReductionMode::MIN_OP)
    {
        if(isNanValue(*acc))
        {
            return;
        }
        if(isNanValue(val))
        {
            *acc = val;
            return;
        }
        *acc = (*acc < val) ? *acc : val;
    }
    else if constexpr(mode == ReductionMode::MAX_OP)
    {
        if(isNanValue(*acc))
        {
            return;
        }
        if(isNanValue(val))
        {
            *acc = val;
            return;
        }
        *acc = (*acc > val) ? *acc : val;
    }
    else if constexpr(mode == ReductionMode::AMAX)
    {
        if(isNanValue(*acc))
        {
            return;
        }
        if(isNanValue(val))
        {
            *acc = val;
            return;
        }
        const COMPUTE_TYPE absVal = (val < static_cast<COMPUTE_TYPE>(0)) ? -val : val;
        *acc = (*acc > absVal) ? *acc : absVal;
    }
    else if constexpr(mode == ReductionMode::NORM1)
    {
        const COMPUTE_TYPE absVal = (val < static_cast<COMPUTE_TYPE>(0)) ? -val : val;
        *acc = *acc + absVal;
    }
    else if constexpr(mode == ReductionMode::NORM2)
    {
        *acc = *acc + (val * val);
    }
    else if constexpr(mode == ReductionMode::MUL_NO_ZEROS)
    {
        if(val != static_cast<COMPUTE_TYPE>(0))
        {
            *acc = *acc * val;
        }
    }
}

__device__ inline void combine(COMPUTE_TYPE* acc, COMPUTE_TYPE val)
{
    if constexpr(mode == ReductionMode::ADD || mode == ReductionMode::AVG
                 || mode == ReductionMode::NORM1 || mode == ReductionMode::NORM2)
    {
        *acc = *acc + val;
    }
    else if constexpr(mode == ReductionMode::MUL || mode == ReductionMode::MUL_NO_ZEROS)
    {
        *acc = *acc * val;
    }
    else if constexpr(mode == ReductionMode::MIN_OP)
    {
        if(isNanValue(*acc))
        {
            return;
        }
        if(isNanValue(val))
        {
            *acc = val;
            return;
        }
        *acc = (*acc < val) ? *acc : val;
    }
    else if constexpr(mode == ReductionMode::MAX_OP || mode == ReductionMode::AMAX)
    {
        if(isNanValue(*acc))
        {
            return;
        }
        if(isNanValue(val))
        {
            *acc = val;
            return;
        }
        *acc = (*acc > val) ? *acc : val;
    }
}

__device__ inline COMPUTE_TYPE finalize(COMPUTE_TYPE acc, long long count)
{
    if constexpr(mode == ReductionMode::AVG)
    {
        return acc / static_cast<COMPUTE_TYPE>(count);
    }
    else if constexpr(mode == ReductionMode::NORM2)
    {
        return static_cast<COMPUTE_TYPE>(sqrt(static_cast<double>(acc)));
    }
    else
    {
        return acc;
    }
}

extern "C" __global__ void ReductionRef(ReductionArgs args)
{
    auto* input = static_cast<const INPUT_TYPE*>(args.input);
    auto* output = static_cast<OUTPUT_TYPE*>(args.output);
    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);

    // Each block handles output elements via a grid-stride loop.
    // Threads in the block collaboratively reduce over the relevant
    // reduction dimensions of the input tensor.
    const long long lid = static_cast<long long>(threadIdx.x);

    const int numDims = args.numDims;
    const long long* inputStrides = (numDims <= 8) ? args.inputStrides : args.extInputStrides;
    const long long* outputStrides = (numDims <= 8) ? args.outputStrides : args.extOutputStrides;
    const long long* outputLogicalStrides
        = (numDims <= 8) ? args.outputLogicalStrides : args.extOutputLogicalStrides;
    const long long* reductionDomainAxes
        = (numDims <= 8) ? args.reductionDomainAxes : args.extReductionDomainAxes;
    const long long* reductionDomainStride
        = (numDims <= 8) ? args.reductionDomainStride : args.extReductionDomainStride;

    const long long reductionRank = args.reductionRank;
    const long long reductionDomainSize = args.reductionDomainSize;

    __shared__ COMPUTE_TYPE ltmp[localSize];

    for(long long gid = static_cast<long long>(blockIdx.x); gid < args.outputCount;
        gid += static_cast<long long>(gridDim.x))
    {
        // Decompose the linear output index into output coordinates; reduced dims have output size 1
        // (coordinate 0), so baseInputOffset holds the fixed non-reduced offset across all flatIdx.
        long long baseInputOffset = 0;
        long long outputOffset = 0;
        {
            long long remaining = gid;
            for(int d = 0; d < numDims; ++d)
            {
                const long long stride = outputLogicalStrides[d];
                const long long idx = remaining / stride;
                remaining %= stride;
                baseInputOffset += idx * inputStrides[d];
                outputOffset += idx * outputStrides[d];
            }
        }

        COMPUTE_TYPE pacc = initAccumulator();

        for(long long flatIdx = lid; flatIdx < reductionDomainSize; flatIdx += localSize)
        {
            long long inputOffset = baseInputOffset;
            long long remaining = flatIdx;
            for(long long r = 0; r < reductionRank; ++r)
            {
                const long long stride = reductionDomainStride[r];
                const long long rIdx = remaining / stride;
                remaining %= stride;
                inputOffset += rIdx * inputStrides[reductionDomainAxes[r]];
            }

            const COMPUTE_TYPE val = toAccum(input[inputOffset]);
            accumulate(&pacc, val);
        }

        // Reduce the partial results from all threads in the block to compute
        // the final result for this output element
        ltmp[lid] = pacc;
        __syncthreads();
        for(long long i = localSize >> 1; i > 0; i >>= 1)
        {
            if(lid < i)
            {
                combine(&ltmp[lid], ltmp[lid + i]);
            }
            __syncthreads();
        }

        // Thread 0 writes the final result to the output tensor
        if(lid == 0)
        {
            const COMPUTE_TYPE result = finalize(ltmp[0], reductionDomainSize);

            OUTPUT_TYPE* tag = nullptr;
            output[outputOffset] = fromAccum(result, tag);
        }

        __syncthreads();
    }
}
