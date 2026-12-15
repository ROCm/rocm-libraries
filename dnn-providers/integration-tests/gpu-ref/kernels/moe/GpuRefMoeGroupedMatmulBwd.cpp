// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference backward MoE grouped matmul kernel.
// Compiled via HipRTC with -DDOUTPUT_TYPE=<type> -DTOKEN_TYPE=<type> -DDWEIGHT_TYPE=<type> -DCOMPUTE_TYPE=<type>.

#include "GpuRefTypes.h"

using namespace gpu_ref;

extern "C" __global__ void MoeGroupedMatmulBwdRef(MoeGroupedMatmulBwdArgs args)
{
    const auto* doutput = static_cast<const DOUTPUT_TYPE*>(args.doutput);
    const auto* token = static_cast<const TOKEN_TYPE*>(args.token);
    auto* dweight = static_cast<DWEIGHT_TYPE*>(args.dweight);

    const long long kn = args.k * args.outputN;
    const long long totalElements = args.experts * kn;
    const long long tid = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                          + static_cast<long long>(threadIdx.x);
    const long long stride = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = tid; idx < totalElements; idx += stride)
    {
        const long long e = idx / kn;
        const long long rem = idx % kn;
        const long long k = rem / args.outputN;
        const long long n = rem % args.outputN;

        const long long startRow = static_cast<long long>(args.expertOffsets[e]);
        const long long endRow = static_cast<long long>(args.expertOffsets[e + 1]);

        COMPUTE_TYPE acc = toAccum(0.0f);
        for(long long r = startRow; r < endRow; ++r)
        {
            acc += toAccum(token[r * args.tokenStride1 + k * args.tokenStride2])
                   * toAccum(doutput[r * args.doutputStride1 + n * args.doutputStride2]);
        }

        dweight[e * args.dweightStride0 + k * args.dweightStride1 + n * args.dweightStride2]
            = fromAccum<DWEIGHT_TYPE>(acc);
    }
}
