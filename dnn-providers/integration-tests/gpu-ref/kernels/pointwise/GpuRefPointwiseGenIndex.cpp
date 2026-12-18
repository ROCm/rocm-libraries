// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuRefPointwiseArgs.h"
#include "GpuRefTypes.h"

using namespace gpu_ref;

template <int Op, typename OutputType>
struct GenIndexOp
{
    static_assert(false, "This Op is not supported.");
};

template <typename OutputType>
struct GenIndexOp<POINTWISE_GEN_INDEX_OP, OutputType>
{
    long long _axis;

    __device__ GenIndexOp(long long axis)
        : _axis(axis)
    {
    }

    __forceinline__ __device__ OutputType impl(const long long indices[5])
    {
        // The axis is not checked here: the plan builder declines an axis outside [0, nDim) and
        // GpuReferencePointwise throws for one.
        return static_cast<OutputType>(indices[_axis]);
    }
};

extern "C" __global__ void PointwiseGenIndexRef(PointwiseGenIndexArgs args)
{
    auto* output = static_cast<OUTPUT_TYPE*>(args.output);
    long long totalSize = args.size;

    constexpr long long localSize = LOCAL_SIZE;
    long long lid = threadIdx.x;
    long long gid = blockIdx.x;

    long long index = lid + localSize * gid;
    if(index >= totalSize)
    {
        return;
    }

    long long outIdx = 0;

    long long remaining = index;
    long long indices[5];
    for(int d = args.nDim - 1; d >= 0; --d)
    {
        long long coord = remaining % args.outputDims[d];
        remaining /= args.outputDims[d];
        indices[d] = coord;
        outIdx += coord * args.outputStrides[d];
    }

    output[outIdx] = GenIndexOp<OP, OUTPUT_TYPE>(args.axis).impl(indices);
}
