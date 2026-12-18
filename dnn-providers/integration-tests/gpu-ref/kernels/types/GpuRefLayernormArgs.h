// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Shared argument structs for GPU reference layernorm kernels.
// Included by both device code (HipRTC) and host launch code.
// Only POD types allowed — no host or device includes.

#pragma once

// --- Layernorm forward argument structs ---
// Shared between device kernels and host launch code for ABI compatibility.

struct LayernormFwdArgs
{
    const void* x;
    void* y;
    const void* scale;
    const void* bias;
    void* mean;
    void* rstd;
    double epsilon;
    int batchRank;
    int normRank;
    long long batchCount;
    long long normCount;
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    long long batchDims[8];
    long long normDims[8];
    long long xBatchStrides[8];
    long long xNormStrides[8];
    long long yBatchStrides[8];
    long long yNormStrides[8];
    long long scaleNormStrides[8];
    long long biasNormStrides[8];
    long long meanBatchStrides[8];
    long long rstdBatchStrides[8];
    // NOLINTEND(modernize-avoid-c-arrays)
    const long long* extBatchDims;
    const long long* extNormDims;
    const long long* extXBatchStrides;
    const long long* extXNormStrides;
    const long long* extYBatchStrides;
    const long long* extYNormStrides;
    const long long* extScaleNormStrides;
    const long long* extBiasNormStrides;
    const long long* extMeanBatchStrides;
    const long long* extRstdBatchStrides;
};

// --- Layernorm backward argument structs ---
// Shared between device kernels and host launch code for ABI compatibility.

struct LayernormBwdArgs
{
    const void* dy;
    const void* x;
    const void* scale;
    const void* mean;
    const void* rstd;
    void* dx;
    void* workspace;
    double epsilon;
    int batchRank;
    int normRank;
    long long batchCount;
    long long normCount;
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    long long batchDims[8];
    long long normDims[8];
    long long dyBatchStrides[8];
    long long dyNormStrides[8];
    long long xBatchStrides[8];
    long long xNormStrides[8];
    long long dxBatchStrides[8];
    long long dxNormStrides[8];
    long long scaleNormStrides[8];
    long long meanBatchStrides[8];
    long long rstdBatchStrides[8];
    // NOLINTEND(modernize-avoid-c-arrays)
    const long long* extBatchDims;
    const long long* extNormDims;
    const long long* extDyBatchStrides;
    const long long* extDyNormStrides;
    const long long* extXBatchStrides;
    const long long* extXNormStrides;
    const long long* extDxBatchStrides;
    const long long* extDxNormStrides;
    const long long* extScaleNormStrides;
    const long long* extMeanBatchStrides;
    const long long* extRstdBatchStrides;
};

// --- Layernorm backward weights argument structs ---
// Shared between device kernels and host launch code for ABI compatibility.

struct LayernormBwdWeightsArgs
{
    const void* dy;
    const void* x;
    const void* mean;
    const void* rstd;
    void* dscale;
    void* dbias;
    const void* workspace;
    int batchRank;
    int normRank;
    long long batchCount;
    long long normCount;
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    long long batchDims[8];
    long long normDims[8];
    long long dyBatchStrides[8];
    long long dyNormStrides[8];
    long long xBatchStrides[8];
    long long xNormStrides[8];
    long long dscaleNormStrides[8];
    long long dbiasNormStrides[8];
    long long meanBatchStrides[8];
    long long rstdBatchStrides[8];
    // NOLINTEND(modernize-avoid-c-arrays)
    const long long* extBatchDims;
    const long long* extNormDims;
    const long long* extDyBatchStrides;
    const long long* extDyNormStrides;
    const long long* extXBatchStrides;
    const long long* extXNormStrides;
    const long long* extDscaleNormStrides;
    const long long* extDbiasNormStrides;
    const long long* extMeanBatchStrides;
    const long long* extRstdBatchStrides;
};
