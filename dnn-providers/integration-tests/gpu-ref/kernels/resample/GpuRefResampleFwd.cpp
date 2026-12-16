// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference resample forward kernel.
// Compiled via HipRTC with -DX_TYPE=<type> -DY_TYPE=<type> -DCOMPUTE_TYPE=<type>
// -DINDEX_TYPE=<type> -DHAS_INDEX=<0|1> -DSPATIAL_DIMS=<1|2|3> -DRESAMPLE_MODE=<mode>
// -DPADDING_MODE=<mode>.
// Each thread computes one output element by iterating over the resample window in the input tensor
// and applying the resample operation to produce the output element.

#include "GpuRefTypes.h"
#include "GpuRefUtils.hpp"
#include "ResampleCommon.hpp"

using namespace gpu_ref;

extern "C" __global__ void ResampleFwdRef(ResampleFwdArgs args)
{
    constexpr long long spatialDims = static_cast<long long>(SPATIAL_DIMS);

    long long ySpatialSize = 1;
    for(long long i = 0; i < spatialDims; ++i)
    {
        ySpatialSize *= args.ySpatialDims[i];
    }
    const long long totalElements = args.n * args.c * ySpatialSize;

    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* y = static_cast<Y_TYPE*>(args.y);
    [[maybe_unused]] auto* index = static_cast<INDEX_TYPE*>(args.index);

    constexpr ResampleMode resampleMode = static_cast<ResampleMode>(RESAMPLE_MODE);
    constexpr PaddingMode paddingMode = static_cast<PaddingMode>(PADDING_MODE);
    constexpr bool hasIndex = static_cast<bool>(HAS_INDEX);

    // Unpack spatial arrays
    long long xSpatial[3] = {1, 1, 1};
    long long ySpatial[3] = {1, 1, 1};
    long long window[3] = {1, 1, 1};
    long long stride[3] = {1, 1, 1};
    long long prePad[3] = {0, 0, 0};

    const long long offset = 3 - spatialDims;
    for(long long i = 0; i < spatialDims; ++i)
    {
        xSpatial[offset + i] = args.xSpatialDims[i];
        ySpatial[offset + i] = args.ySpatialDims[i];
        window[offset + i] = args.window[i];
        stride[offset + i] = args.stride[i];
        prePad[offset + i] = args.prePadding[i];
    }

    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for(long long tid = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        tid < totalElements;
        tid += gridStride)
    {
        // Compute the output indices for this work item
        long long remaining = tid;
        const long long outW = remaining % ySpatial[2];
        remaining /= ySpatial[2];
        const long long outH = remaining % ySpatial[1];
        remaining /= ySpatial[1];

        long long outD = 0;
        if constexpr(spatialDims == 3)
        {
            outD = remaining % ySpatial[0];
            remaining /= ySpatial[0];
        }

        const long long c = remaining % args.c;
        remaining /= args.c;
        const long long n = remaining;

        COMPUTE_TYPE result = resampleMode == ResampleMode::MAXPOOL
                                  ? NumericLimits<COMPUTE_TYPE>::minVal
                                  : static_cast<COMPUTE_TYPE>(0);
        long long validCount = 0;
        INDEX_TYPE selectedIndex = static_cast<INDEX_TYPE>(-1);
        bool selectedCandidate = false;

        // Iterate over the resample window and apply the resample operation
        for(long long kd = 0; kd < window[0]; ++kd)
        {
            const long long inD = outD * stride[0] + kd - prePad[0];
            const bool validD = (spatialDims < 3) || (inD >= 0 && inD < xSpatial[0]);

            for(long long kh = 0; kh < window[1]; ++kh)
            {
                const long long inH = outH * stride[1] + kh - prePad[1];
                const bool validH = (spatialDims == 1) || (inH >= 0 && inH < xSpatial[1]);

                for(long long kw = 0; kw < window[2]; ++kw)
                {
                    const long long inW = outW * stride[2] + kw - prePad[2];
                    const bool validW = (inW >= 0) && (inW < xSpatial[2]);
                    const bool valid = validD && validH && validW;

                    COMPUTE_TYPE candidate = static_cast<COMPUTE_TYPE>(0);
                    INDEX_TYPE candidateIndex = static_cast<INDEX_TYPE>(-1);

                    // If the input index is valid, read the input value and compute the flattened spatial index
                    if(valid)
                    {
                        const long long xOffset
                            = getOffset<spatialDims>(n, c, inD, inH, inW, args.xStrides);
                        candidate = toAccum(x[xOffset]);
                        candidateIndex = flattenSpatialIndex<INDEX_TYPE, spatialDims>(
                            inD, inH, inW, xSpatial[1], xSpatial[2]);
                        ++validCount;
                    }
                    else if constexpr(paddingMode == PaddingMode::NEG_INF_PAD
                                      && resampleMode == ResampleMode::MAXPOOL)
                    {
                        continue;
                    }

                    // Apply the resample operation based on the mode
                    // Get the maximum value for MAXPOOL, or accumulate for AVGPOOL modes
                    if constexpr(resampleMode == ResampleMode::MAXPOOL)
                    {
                        if(!selectedCandidate || candidate > result)
                        {
                            result = candidate;
                            selectedIndex = candidateIndex;
                            selectedCandidate = true;
                        }
                    }
                    else
                    {
                        result += candidate;
                    }
                }
            }
        }

        // Post-accumulation division for average pooling
        if constexpr(resampleMode == ResampleMode::AVGPOOL_EXCLUDE_PADDING)
        {
            const long long divisor = (validCount == 0) ? 1 : validCount;
            result /= static_cast<COMPUTE_TYPE>(divisor);
        }
        else if constexpr(resampleMode == ResampleMode::AVGPOOL_INCLUDE_PADDING)
        {
            result /= static_cast<COMPUTE_TYPE>(window[0] * window[1] * window[2]);
        }

        // Store output value and max-pool index output
        const long long yOffset = getOffset<spatialDims>(n, c, outD, outH, outW, args.yStrides);
        Y_TYPE* tag = nullptr;
        y[yOffset] = fromAccum(result, tag);

        if constexpr(hasIndex && resampleMode == ResampleMode::MAXPOOL)
        {
            const long long indexOffset
                = getOffset<spatialDims>(n, c, outD, outH, outW, args.indexStrides);
            index[indexOffset] = selectedIndex;
        }
    }
}
