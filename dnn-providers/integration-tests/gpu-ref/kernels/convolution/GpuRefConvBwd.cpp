// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// GPU reference convolution backward data (dgrad) kernels.
// Compiled via HipRTC with -DX_TYPE=<type> -DW_TYPE=<type> -DY_TYPE=<type> -DCOMPUTE_TYPE=<type>.
// One thread per input gradient element. Uses stride-based indexing to handle any layout.
// X_TYPE is the dx (input gradient) type, Y_TYPE is the dy (output gradient) type.

#include "GpuRefTypes.h"

using namespace gpu_ref;

extern "C" __global__ void convBwdRef1d(ConvBwdArgs1d args)
{
    auto* dx = static_cast<X_TYPE*>(args.dx);
    auto* w = static_cast<const W_TYPE*>(args.w);
    auto* dy = static_cast<const Y_TYPE*>(args.dy);

    const long long totalElements = args.N * args.C * args.Wi;
    const long long kPerGroup = args.K / args.groups;
    const long long cPerGroup = args.C / args.groups;
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < totalElements;
        idx += gridStride)
    {
        // Decompose linear index into (n, c, wi)
        long long wi = idx % args.Wi;
        long long tmp = idx / args.Wi;
        long long c = tmp % args.C;
        long long n = tmp / args.C;

        // Group parameters
        long long g = c * args.groups / args.C;
        long long localC = c - g * cPerGroup;

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        for(long long kw = 0; kw < args.Kw; ++kw)
        {
            long long effKw = args.flipFilter ? (args.Kw - 1 - kw) : kw;
            long long tmpW = wi + args.padW - effKw * args.dilW;
            if(tmpW < 0 || tmpW % args.strideW != 0)
            {
                continue;
            }
            long long wo = tmpW / args.strideW;
            if(wo >= args.Wo)
            {
                continue;
            }

            for(long long k = 0; k < kPerGroup; ++k)
            {
                long long kIdx = g * kPerGroup + k;

                long long dyIdx
                    = n * args.dyStr.s[0] + kIdx * args.dyStr.s[1] + wo * args.dyStr.s[2];
                long long wIdx
                    = kIdx * args.wStr.s[0] + localC * args.wStr.s[1] + kw * args.wStr.s[2];

                acc += toAccum(dy[dyIdx]) * toAccum(w[wIdx]);
            }
        }

        long long dxIdx = n * args.dxStr.s[0] + c * args.dxStr.s[1] + wi * args.dxStr.s[2];
        writeConvOutput(dx[dxIdx], acc, args.alpha, args.beta);
    }
}

extern "C" __global__ void convBwdRef2d(ConvBwdArgs2d args)
{
    auto* dx = static_cast<X_TYPE*>(args.dx);
    auto* w = static_cast<const W_TYPE*>(args.w);
    auto* dy = static_cast<const Y_TYPE*>(args.dy);

    const long long totalElements = args.N * args.C * args.Hi * args.Wi;
    const long long kPerGroup = args.K / args.groups;
    const long long cPerGroup = args.C / args.groups;
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < totalElements;
        idx += gridStride)
    {
        // Decompose linear index into (n, c, hi, wi)
        long long wi = idx % args.Wi;
        long long tmp = idx / args.Wi;
        long long hi = tmp % args.Hi;
        tmp = tmp / args.Hi;
        long long c = tmp % args.C;
        long long n = tmp / args.C;

        // Group parameters
        long long g = c * args.groups / args.C;
        long long localC = c - g * cPerGroup;

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        for(long long kh = 0; kh < args.Kh; ++kh)
        {
            long long effKh = args.flipFilter ? (args.Kh - 1 - kh) : kh;
            long long tmpH = hi + args.padH - effKh * args.dilH;
            if(tmpH < 0 || tmpH % args.strideH != 0)
            {
                continue;
            }
            long long ho = tmpH / args.strideH;
            if(ho >= args.Ho)
            {
                continue;
            }

            for(long long kw = 0; kw < args.Kw; ++kw)
            {
                long long effKw = args.flipFilter ? (args.Kw - 1 - kw) : kw;
                long long tmpW = wi + args.padW - effKw * args.dilW;
                if(tmpW < 0 || tmpW % args.strideW != 0)
                {
                    continue;
                }
                long long wo = tmpW / args.strideW;
                if(wo >= args.Wo)
                {
                    continue;
                }

                for(long long k = 0; k < kPerGroup; ++k)
                {
                    long long kIdx = g * kPerGroup + k;

                    long long dyIdx = n * args.dyStr.s[0] + kIdx * args.dyStr.s[1]
                                      + ho * args.dyStr.s[2] + wo * args.dyStr.s[3];
                    long long wIdx = kIdx * args.wStr.s[0] + localC * args.wStr.s[1]
                                     + kh * args.wStr.s[2] + kw * args.wStr.s[3];

                    acc += toAccum(dy[dyIdx]) * toAccum(w[wIdx]);
                }
            }
        }

        long long dxIdx = n * args.dxStr.s[0] + c * args.dxStr.s[1] + hi * args.dxStr.s[2]
                          + wi * args.dxStr.s[3];
        writeConvOutput(dx[dxIdx], acc, args.alpha, args.beta);
    }
}

extern "C" __global__ void convBwdRef3d(ConvBwdArgs3d args)
{
    auto* dx = static_cast<X_TYPE*>(args.dx);
    auto* w = static_cast<const W_TYPE*>(args.w);
    auto* dy = static_cast<const Y_TYPE*>(args.dy);

    const long long totalElements = args.N * args.C * args.Di * args.Hi * args.Wi;
    const long long kPerGroup = args.K / args.groups;
    const long long cPerGroup = args.C / args.groups;
    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);

    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < totalElements;
        idx += gridStride)
    {
        // Decompose linear index into (n, c, di, hi, wi)
        long long wi = idx % args.Wi;
        long long tmp = idx / args.Wi;
        long long hi = tmp % args.Hi;
        tmp = tmp / args.Hi;
        long long di = tmp % args.Di;
        tmp = tmp / args.Di;
        long long c = tmp % args.C;
        long long n = tmp / args.C;

        // Group parameters
        long long g = c * args.groups / args.C;
        long long localC = c - g * cPerGroup;

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        for(long long kd = 0; kd < args.Kd; ++kd)
        {
            long long effKd = args.flipFilter ? (args.Kd - 1 - kd) : kd;
            long long tmpD = di + args.padD - effKd * args.dilD;
            if(tmpD < 0 || tmpD % args.strideD != 0)
            {
                continue;
            }
            long long do_ = tmpD / args.strideD;
            if(do_ >= args.Do)
            {
                continue;
            }

            for(long long kh = 0; kh < args.Kh; ++kh)
            {
                long long effKh = args.flipFilter ? (args.Kh - 1 - kh) : kh;
                long long tmpH = hi + args.padH - effKh * args.dilH;
                if(tmpH < 0 || tmpH % args.strideH != 0)
                {
                    continue;
                }
                long long ho = tmpH / args.strideH;
                if(ho >= args.Ho)
                {
                    continue;
                }

                for(long long kw = 0; kw < args.Kw; ++kw)
                {
                    long long effKw = args.flipFilter ? (args.Kw - 1 - kw) : kw;
                    long long tmpW = wi + args.padW - effKw * args.dilW;
                    if(tmpW < 0 || tmpW % args.strideW != 0)
                    {
                        continue;
                    }
                    long long wo = tmpW / args.strideW;
                    if(wo >= args.Wo)
                    {
                        continue;
                    }

                    for(long long k = 0; k < kPerGroup; ++k)
                    {
                        long long kIdx = g * kPerGroup + k;

                        long long dyIdx = n * args.dyStr.s[0] + kIdx * args.dyStr.s[1]
                                          + do_ * args.dyStr.s[2] + ho * args.dyStr.s[3]
                                          + wo * args.dyStr.s[4];
                        long long wIdx = kIdx * args.wStr.s[0] + localC * args.wStr.s[1]
                                         + kd * args.wStr.s[2] + kh * args.wStr.s[3]
                                         + kw * args.wStr.s[4];

                        acc += toAccum(dy[dyIdx]) * toAccum(w[wIdx]);
                    }
                }
            }
        }

        long long dxIdx = n * args.dxStr.s[0] + c * args.dxStr.s[1] + di * args.dxStr.s[2]
                          + hi * args.dxStr.s[3] + wi * args.dxStr.s[4];
        writeConvOutput(dx[dxIdx], acc, args.alpha, args.beta);
    }
}

extern "C" __global__ void convBwdRefNd(ConvNdArgs args)
{
    auto* dy = static_cast<const Y_TYPE*>(args.in0);
    auto* w = static_cast<const W_TYPE*>(args.in1);
    auto* dx = static_cast<X_TYPE*>(args.out);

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

    const long long kPerGroup = args.cOut / args.nGroups;
    const long long cPerGroup = args.cIn / args.nGroups;

    const long long gridStride
        = static_cast<long long>(gridDim.x) * static_cast<long long>(blockDim.x);
    for(long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                        + static_cast<long long>(threadIdx.x);
        idx < args.totalWorkItems;
        idx += gridStride)
    {
        long long xSpatialLinear = idx % args.outerSpatialCount;
        long long tmp = idx / args.outerSpatialCount;
        long long c = tmp % args.cIn;
        long long n = tmp / args.cIn;

        long long dxIdx = n * args.xBatchStride + c * args.xChannelStride;
        {
            long long rem = xSpatialLinear;
            for(int d = nSpatial - 1; d >= 0; --d)
            {
                long long coord = rem % xDims[d];
                rem /= xDims[d];
                dxIdx += coord * xStrides[d];
            }
        }

        long long g = c / cPerGroup;
        long long localC = c - g * cPerGroup;

        COMPUTE_TYPE acc = static_cast<COMPUTE_TYPE>(0);

        for(long long fLinear = 0; fLinear < args.innerSpatialCount; ++fLinear)
        {
            long long xRem = xSpatialLinear;
            long long fRem = fLinear;
            long long dySpatialOff = 0;
            long long wSpatialOff = 0;
            bool inBounds = true;

            for(int d = nSpatial - 1; d >= 0; --d)
            {
                long long xi = xRem % xDims[d];
                xRem /= xDims[d];
                long long kw = fRem % wDims[d];
                fRem /= wDims[d];

                long long effKw = args.flipFilter ? (wDims[d] - 1 - kw) : kw;
                long long tmpDim = xi + prePaddings[d] - effKw * dilations[d];
                if(tmpDim < 0 || tmpDim % convStrides[d] != 0)
                {
                    inBounds = false;
                    break;
                }
                long long yo = tmpDim / convStrides[d];
                if(yo >= yDims[d])
                {
                    inBounds = false;
                    break;
                }
                dySpatialOff += yo * yStrides[d];
                wSpatialOff += kw * wStrides[d];
            }

            if(!inBounds)
            {
                continue;
            }

            for(long long k = 0; k < kPerGroup; ++k)
            {
                long long kIdx = g * kPerGroup + k;
                long long dyIdx = n * args.yBatchStride + kIdx * args.yChannelStride + dySpatialOff;
                long long wIdx
                    = kIdx * args.wOutChannelStride + localC * args.wInChannelStride + wSpatialOff;

                acc += toAccum(dy[dyIdx]) * toAccum(w[wIdx]);
            }
        }

        writeConvOutput(dx[dxIdx], acc, args.alpha, args.beta);
    }
}
