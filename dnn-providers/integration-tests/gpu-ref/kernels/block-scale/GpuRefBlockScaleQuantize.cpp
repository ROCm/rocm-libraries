// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "GpuRefTypes.h"

using namespace gpu_ref;

#ifndef PACK_BITS_PER_ELEMENT
#define PACK_BITS_PER_ELEMENT 4
#endif

extern "C" __global__ void BlockScaleQuantizeRef(BlockScaleQuantizeArgs args)
{
    const long long* xDims = (args.nDim <= 8) ? args.xDims : args.extXDims;
    const long long* xStrides = (args.nDim <= 8) ? args.xStrides : args.extXStrides;
    const long long* yStrides = (args.nDim <= 8) ? args.yStrides : args.extYStrides;
    const long long* scaleDims = (args.nDim <= 8) ? args.scaleDims : args.extScaleDims;
    const long long* scaleStrides = (args.nDim <= 8) ? args.scaleStrides : args.extScaleStrides;

    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* y = static_cast<Y_TYPE*>(args.y);
    auto* scale = static_cast<SCALE_TYPE*>(args.scale);

    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for(long long scaleIndex
        = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
          + static_cast<long long>(threadIdx.x);
        scaleIndex < args.scaleElements;
        scaleIndex += gridStride)
    {
        long long remaining = scaleIndex;
        long long scaleOffset = 0;
        long long xOffset = 0;
        long long yOffset = 0;
        long long axisCoord = 0;
        for(int dim = args.nDim - 1; dim >= 0; --dim)
        {
            const long long coord = remaining % scaleDims[dim];
            remaining /= scaleDims[dim];
            scaleOffset += coord * scaleStrides[dim];
            if(dim == args.axis)
            {
                axisCoord = coord;
            }
            else
            {
                xOffset += coord * xStrides[dim];
                yOffset += coord * yStrides[dim];
            }
        }

        const long long blockStart = axisCoord * args.blockSize;
        const long long blockEnd = min(blockStart + args.blockSize, xDims[args.axis]);
        COMPUTE_TYPE maxAbs = COMPUTE_TYPE{0};

        for(long long element = blockStart; element < blockEnd; ++element)
        {
            const auto value = toAccum(x[xOffset + element * xStrides[args.axis]]);
            if(isnan(value) || isinf(value))
            {
                atomicExch(args.invalidInput, 1);
                return;
            }
            maxAbs = max(maxAbs, static_cast<COMPUTE_TYPE>(fabs(value)));
        }

        const double scaleValue = static_cast<double>(maxAbs) / args.outputMax;
        SCALE_TYPE storedScale = roundScaleUp<SCALE_TYPE>(scaleValue);
        scale[scaleOffset] = storedScale;

        const auto computeScale = safeConvert<COMPUTE_TYPE>(storedScale);
        for(long long element = blockStart; element < blockEnd; ++element)
        {
            const auto input = toAccum(x[xOffset + element * xStrides[args.axis]]);
            auto output = computeScale != COMPUTE_TYPE{0} ? input / computeScale : COMPUTE_TYPE{0};
            output = max(static_cast<COMPUTE_TYPE>(args.outputLowest),
                         min(output, static_cast<COMPUTE_TYPE>(args.outputMax)));
            if constexpr(__is_integral(Y_TYPE))
            {
                if(output <= static_cast<COMPUTE_TYPE>(args.outputLowest))
                {
                    y[yOffset + element * yStrides[args.axis]]
                        = static_cast<Y_TYPE>(args.outputLowest);
                }
                else if(output >= static_cast<COMPUTE_TYPE>(args.outputMax))
                {
                    y[yOffset + element * yStrides[args.axis]]
                        = static_cast<Y_TYPE>(args.outputMax);
                }
                else
                {
                    y[yOffset + element * yStrides[args.axis]]
                        = static_cast<Y_TYPE>(nearbyint(output));
                }
            }
            else
            {
                y[yOffset + element * yStrides[args.axis]] = static_cast<Y_TYPE>(output);
            }
        }
    }
}

extern "C" __global__ void BlockScalePackSubByteRef(BlockScalePackSubByteArgs args)
{
    constexpr int BITS = PACK_BITS_PER_ELEMENT;
    constexpr unsigned int CODE_MASK = (1u << BITS) - 1u;

    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for(long long byteIdx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                            + static_cast<long long>(threadIdx.x);
        byteIdx < args.packedBytes;
        byteIdx += gridStride)
    {
        const long long bitStart = byteIdx * 8;
        const long long bitEnd = bitStart + 8;
        unsigned int outByte = 0u;
        long long elem = bitStart / BITS;
        while(elem < args.elementSlots && elem * BITS < bitEnd)
        {
            const long long elemBitStart = elem * BITS;
            const unsigned int code = static_cast<unsigned int>(args.unpacked[elem]) & CODE_MASK;
            if(elemBitStart >= bitStart)
            {
                outByte |= (code << static_cast<unsigned int>(elemBitStart - bitStart)) & 0xFFu;
            }
            else
            {
                outByte |= (code >> static_cast<unsigned int>(bitStart - elemBitStart)) & 0xFFu;
            }
            ++elem;
        }
        args.packed[byteIdx] = static_cast<unsigned char>(outByte);
    }
}
