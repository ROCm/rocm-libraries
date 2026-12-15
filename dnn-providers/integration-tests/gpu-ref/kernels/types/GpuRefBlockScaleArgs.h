// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

struct BlockScaleQuantizeArgs
{
    const void* x;
    void* y;
    void* scale;
    int* invalidInput;
    long long scaleElements;
    int nDim;
    int axis;
    int blockSize;
    double outputLowest;
    double outputMax;
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    long long xDims[8];
    long long xStrides[8];
    long long yStrides[8];
    long long scaleDims[8];
    long long scaleStrides[8];
    // NOLINTEND(modernize-avoid-c-arrays)
    const long long* extXDims;
    const long long* extXStrides;
    const long long* extYStrides;
    const long long* extScaleDims;
    const long long* extScaleStrides;
};

struct BlockScaleDequantizeArgs
{
    const void* x;
    const void* scale;
    void* y;
    long long elements;
    int nDim;
    int isNegativeScale;
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    long long xDims[8];
    long long xStrides[8];
    long long yStrides[8];
    long long scaleStrides[8];
    long long effectiveBlockSize[8];
    // NOLINTEND(modernize-avoid-c-arrays)
    const long long* extXDims;
    const long long* extXStrides;
    const long long* extYStrides;
    const long long* extScaleStrides;
    const long long* extEffectiveBlockSize;
};

struct BlockScalePackSubByteArgs
{
    const unsigned char* unpacked;
    unsigned char* packed;
    long long elementSlots;
    long long packedBytes;
};
