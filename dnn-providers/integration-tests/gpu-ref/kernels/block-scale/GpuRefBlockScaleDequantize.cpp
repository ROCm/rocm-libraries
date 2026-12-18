// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuRefTypes.h"

using namespace gpu_ref;

#ifndef X_PACKED
#define X_PACKED 0
#endif

extern "C" __global__ void BlockScaleDequantizeRef(BlockScaleDequantizeArgs args)
{
    const long long* xDims = (args.nDim <= 8) ? args.xDims : args.extXDims;
    const long long* xStrides = (args.nDim <= 8) ? args.xStrides : args.extXStrides;
    const long long* yStrides = (args.nDim <= 8) ? args.yStrides : args.extYStrides;
    const long long* scaleStrides = (args.nDim <= 8) ? args.scaleStrides : args.extScaleStrides;
    const long long* effectiveBlockSize
        = (args.nDim <= 8) ? args.effectiveBlockSize : args.extEffectiveBlockSize;

    auto* scale = static_cast<const SCALE_TYPE*>(args.scale);
    auto* y = static_cast<Y_TYPE*>(args.y);

    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for(long long index = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                          + static_cast<long long>(threadIdx.x);
        index < args.elements;
        index += gridStride)
    {
        long long remaining = index;
        long long xOffset = 0;
        long long yOffset = 0;
        long long scaleOffset = 0;
        for(int dim = args.nDim - 1; dim >= 0; --dim)
        {
            const long long coordinate = remaining % xDims[dim];
            remaining /= xDims[dim];
            xOffset += coordinate * xStrides[dim];
            yOffset += coordinate * yStrides[dim];
            scaleOffset += (coordinate / effectiveBlockSize[dim]) * scaleStrides[dim];
        }

        const auto xValue = toAccum(loadSubByteElement<X_TYPE, X_PACKED>(args.x, xOffset));
        const auto scaleValue = toAccum(scale[scaleOffset]);
        const auto output
            = args.isNegativeScale != 0 ? xValue * exp2(-scaleValue) : xValue * scaleValue;
        y[yOffset] = fromAccum<Y_TYPE>(output);
    }
}
