// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// GPU reference convolution backward weight (wgrad) kernels.
// Compiled via HipRTC with -DX_TYPE=<type> -DW_TYPE=<type> -DY_TYPE=<type> -DCOMPUTE_TYPE=<type>.
// One thread per weight gradient element. Uses stride-based indexing to handle any layout.
// W_TYPE is the dw (weight gradient) type, X_TYPE is the input type, Y_TYPE is the dy type.

#include "GpuRefTypes.h"

using namespace gpu_ref;

extern "C" __global__ void convWrwRef1d(ConvWrwArgs1d args)
{
    auto* dw = static_cast<W_TYPE*>(args.dw);
    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* dy = static_cast<const Y_TYPE*>(args.dy);

    const long long cPerGroup = args.C / args.groups;
    const long long kPerGroup = args.K / args.groups;
    const long long totalElements = args.K * cPerGroup * args.Kw;
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < totalElements;
        idx += gridStride)
    {
        // Decompose linear index into (k, localC, kw)
        long long kw = idx % args.Kw;
        long long tmp = idx / args.Kw;
        long long localC = tmp % cPerGroup;
        long long k = tmp / cPerGroup;

        // Group parameters
        long long g = k / kPerGroup;
        long long c = g * cPerGroup + localC;

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        long long effKw = args.flipFilter ? (args.Kw - 1 - kw) : kw;

        for(long long n = 0; n < args.N; ++n)
        {
            for(long long wo = 0; wo < args.Wo; ++wo)
            {
                long long xi = wo * args.strideW + effKw * args.dilW - args.padW;
                if(xi < 0 || xi >= args.Wi)
                {
                    continue;
                }

                long long dyIdx = n * args.dyStr.s[0] + k * args.dyStr.s[1] + wo * args.dyStr.s[2];
                long long xIdx = n * args.xStr.s[0] + c * args.xStr.s[1] + xi * args.xStr.s[2];

                acc += toAccum(dy[dyIdx]) * toAccum(x[xIdx]);
            }
        }

        long long dwIdx = k * args.dwStr.s[0] + localC * args.dwStr.s[1] + kw * args.dwStr.s[2];
        writeConvOutput(dw[dwIdx], acc, args.alpha, args.beta);
    }
}

extern "C" __global__ void convWrwRef2d(ConvWrwArgs2d args)
{
    auto* dw = static_cast<W_TYPE*>(args.dw);
    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* dy = static_cast<const Y_TYPE*>(args.dy);

    const long long cPerGroup = args.C / args.groups;
    const long long kPerGroup = args.K / args.groups;
    const long long totalElements = args.K * cPerGroup * args.Kh * args.Kw;
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < totalElements;
        idx += gridStride)
    {
        // Decompose linear index into (k, localC, kh, kw)
        long long kw = idx % args.Kw;
        long long tmp = idx / args.Kw;
        long long kh = tmp % args.Kh;
        tmp = tmp / args.Kh;
        long long localC = tmp % cPerGroup;
        long long k = tmp / cPerGroup;

        // Group parameters
        long long g = k / kPerGroup;
        long long c = g * cPerGroup + localC;

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        long long effKh = args.flipFilter ? (args.Kh - 1 - kh) : kh;
        long long effKw = args.flipFilter ? (args.Kw - 1 - kw) : kw;

        for(long long n = 0; n < args.N; ++n)
        {
            for(long long ho = 0; ho < args.Ho; ++ho)
            {
                long long hi = ho * args.strideH + effKh * args.dilH - args.padH;
                if(hi < 0 || hi >= args.Hi)
                {
                    continue;
                }

                for(long long wo = 0; wo < args.Wo; ++wo)
                {
                    long long wi = wo * args.strideW + effKw * args.dilW - args.padW;
                    if(wi < 0 || wi >= args.Wi)
                    {
                        continue;
                    }

                    long long dyIdx = n * args.dyStr.s[0] + k * args.dyStr.s[1]
                                      + ho * args.dyStr.s[2] + wo * args.dyStr.s[3];
                    long long xIdx = n * args.xStr.s[0] + c * args.xStr.s[1] + hi * args.xStr.s[2]
                                     + wi * args.xStr.s[3];

                    acc += toAccum(dy[dyIdx]) * toAccum(x[xIdx]);
                }
            }
        }

        long long dwIdx = k * args.dwStr.s[0] + localC * args.dwStr.s[1] + kh * args.dwStr.s[2]
                          + kw * args.dwStr.s[3];
        writeConvOutput(dw[dwIdx], acc, args.alpha, args.beta);
    }
}

extern "C" __global__ void convWrwRef3d(ConvWrwArgs3d args)
{
    auto* dw = static_cast<W_TYPE*>(args.dw);
    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* dy = static_cast<const Y_TYPE*>(args.dy);

    const long long cPerGroup = args.C / args.groups;
    const long long kPerGroup = args.K / args.groups;
    const long long totalElements = args.K * cPerGroup * args.Kd * args.Kh * args.Kw;
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < totalElements;
        idx += gridStride)
    {
        // Decompose linear index into (k, localC, kd, kh, kw)
        long long kw = idx % args.Kw;
        long long tmp = idx / args.Kw;
        long long kh = tmp % args.Kh;
        tmp = tmp / args.Kh;
        long long kd = tmp % args.Kd;
        tmp = tmp / args.Kd;
        long long localC = tmp % cPerGroup;
        long long k = tmp / cPerGroup;

        // Group parameters
        long long g = k / kPerGroup;
        long long c = g * cPerGroup + localC;

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        long long effKd = args.flipFilter ? (args.Kd - 1 - kd) : kd;
        long long effKh = args.flipFilter ? (args.Kh - 1 - kh) : kh;
        long long effKw = args.flipFilter ? (args.Kw - 1 - kw) : kw;

        for(long long n = 0; n < args.N; ++n)
        {
            for(long long do_ = 0; do_ < args.Do; ++do_)
            {
                long long di = do_ * args.strideD + effKd * args.dilD - args.padD;
                if(di < 0 || di >= args.Di)
                {
                    continue;
                }

                for(long long ho = 0; ho < args.Ho; ++ho)
                {
                    long long hi = ho * args.strideH + effKh * args.dilH - args.padH;
                    if(hi < 0 || hi >= args.Hi)
                    {
                        continue;
                    }

                    for(long long wo = 0; wo < args.Wo; ++wo)
                    {
                        long long wi = wo * args.strideW + effKw * args.dilW - args.padW;
                        if(wi < 0 || wi >= args.Wi)
                        {
                            continue;
                        }

                        long long dyIdx = n * args.dyStr.s[0] + k * args.dyStr.s[1]
                                          + do_ * args.dyStr.s[2] + ho * args.dyStr.s[3]
                                          + wo * args.dyStr.s[4];
                        long long xIdx = n * args.xStr.s[0] + c * args.xStr.s[1]
                                         + di * args.xStr.s[2] + hi * args.xStr.s[3]
                                         + wi * args.xStr.s[4];

                        acc += toAccum(dy[dyIdx]) * toAccum(x[xIdx]);
                    }
                }
            }
        }

        long long dwIdx = k * args.dwStr.s[0] + localC * args.dwStr.s[1] + kd * args.dwStr.s[2]
                          + kh * args.dwStr.s[3] + kw * args.dwStr.s[4];
        writeConvOutput(dw[dwIdx], acc, args.alpha, args.beta);
    }
}

extern "C" __global__ void convWrwRefNd(ConvNdArgs args)
{
    auto* x = static_cast<const X_TYPE*>(args.in0);
    auto* dy = static_cast<const Y_TYPE*>(args.in1);
    auto* dw = static_cast<W_TYPE*>(args.out);

    const int nSpatial = args.nSpatialDims;
    const long long* xDims = args.meta;
    const long long* xStrides = args.meta + nSpatial;
    const long long* wDims = args.meta + (2 * nSpatial);
    const long long* wStrides = args.meta + (3 * nSpatial);
    const long long* yDims = args.meta + (4 * nSpatial);
    const long long* yStrides = args.meta + (5 * nSpatial);
    const long long* convStrides = args.meta + (6 * nSpatial);
    const long long* dilations = args.meta + (7 * nSpatial);
    const long long* prePaddings = args.meta + (8 * nSpatial);

    const long long cPerGroup = args.cIn / args.nGroups;
    const long long kPerGroup = args.cOut / args.nGroups;

    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < args.totalWorkItems;
        idx += gridStride)
    {
        long long wSpatialLinear = idx % args.outerSpatialCount;
        long long tmp = idx / args.outerSpatialCount;
        long long localC = tmp % cPerGroup;
        long long k = tmp / cPerGroup;

        long long g = k / kPerGroup;
        long long c = g * cPerGroup + localC;

        long long dwIdx = k * args.wOutChannelStride + localC * args.wInChannelStride;
        {
            long long rem = wSpatialLinear;
            for(int d = nSpatial - 1; d >= 0; --d)
            {
                long long coord = rem % wDims[d];
                rem /= wDims[d];
                dwIdx += coord * wStrides[d];
            }
        }

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        for(long long ySpatialLinear = 0; ySpatialLinear < args.innerSpatialCount; ++ySpatialLinear)
        {
            long long wRem = wSpatialLinear;
            long long yRem = ySpatialLinear;
            long long xSpatialOff = 0;
            long long dySpatialOff = 0;
            bool inBounds = true;

            for(int d = nSpatial - 1; d >= 0; --d)
            {
                long long kw = wRem % wDims[d];
                wRem /= wDims[d];
                long long yo = yRem % yDims[d];
                yRem /= yDims[d];

                long long effKw = args.flipFilter ? (wDims[d] - 1 - kw) : kw;
                long long xi = yo * convStrides[d] + effKw * dilations[d] - prePaddings[d];
                if(xi < 0 || xi >= xDims[d])
                {
                    inBounds = false;
                    break;
                }
                xSpatialOff += xi * xStrides[d];
                dySpatialOff += yo * yStrides[d];
            }

            if(!inBounds)
            {
                continue;
            }

            for(long long n = 0; n < args.n; ++n)
            {
                long long dyIdx = n * args.yBatchStride + k * args.yChannelStride + dySpatialOff;
                long long xIdx = n * args.xBatchStride + c * args.xChannelStride + xSpatialOff;

                acc += toAccum(dy[dyIdx]) * toAccum(x[xIdx]);
            }
        }

        writeConvOutput(dw[dwIdx], acc, args.alpha, args.beta);
    }
}
