// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference forward MoE grouped matmul kernel.
// Compiled via HipRTC with -DTOKEN_TYPE=<type> -DWEIGHT_TYPE=<type> -DOUTPUT_TYPE=<type> -DCOMPUTE_TYPE=<type>.

#include "GpuRefTypes.h"

using namespace gpu_ref;

extern "C" __global__ void MoeGroupedMatmulFwdRef(MoeGroupedMatmulFwdArgs args)
{
    const auto* token = static_cast<const TOKEN_TYPE*>(args.token);
    const auto* weight = static_cast<const WEIGHT_TYPE*>(args.weight);
    auto* output = static_cast<OUTPUT_TYPE*>(args.output);

    const long long totalOutputs = args.outputRows * args.outputN;
    const long long tid = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                          + static_cast<long long>(threadIdx.x);
    const long long stride = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = tid; idx < totalOutputs; idx += stride)
    {
        const long long o = idx / args.outputN;
        const long long n = idx % args.outputN;
        const int expert = args.expertOfRow[o];

        if(expert < 0)
        {
            output[o * args.outputStride1 + n * args.outputStride2]
                = fromAccum<OUTPUT_TYPE>(toAccum(0.0f));
            continue;
        }

        const int src = args.sourceRow[o];
        COMPUTE_TYPE acc = toAccum(0.0f);
        const TOKEN_TYPE* tokRow = token + static_cast<long long>(src) * args.tokenStride1;
        const WEIGHT_TYPE* wCol
            = weight + static_cast<long long>(expert) * args.weightStride0 + n * args.weightStride2;

        for(long long kIdx = 0; kIdx < args.k; ++kIdx)
        {
            acc += toAccum(tokRow[kIdx * args.tokenStride2])
                   * toAccum(wCol[kIdx * args.weightStride1]);
        }

        output[o * args.outputStride1 + n * args.outputStride2] = fromAccum<OUTPUT_TYPE>(acc);
    }
}
