// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// --- RMSNorm argument structs ---
// Shared between device kernels and host launch code for ABI compatibility.

struct RMSNormFwdArgs
{
    const void* input;
    const void* scale;
    const void* bias;
    void* output;
    void* invRms;
    double eps;
    int leadRank;
    int redRank;
    long long leadCount;
    long long redCount;
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    long long leadDims[8];
    long long redDims[8];
    long long inputLeadStrides[8];
    long long inputRedStrides[8];
    long long outputLeadStrides[8];
    long long outputRedStrides[8];
    long long scaleRedStrides[8];
    long long biasRedStrides[8];
    long long invRmsLeadStrides[8];
    // NOLINTEND(modernize-avoid-c-arrays)
    const long long* extLeadDims;
    const long long* extRedDims;
    const long long* extInputLeadStrides;
    const long long* extInputRedStrides;
    const long long* extOutputLeadStrides;
    const long long* extOutputRedStrides;
    const long long* extScaleRedStrides;
    const long long* extBiasRedStrides;
    const long long* extInvRmsLeadStrides;
};

struct RMSNormBwdArgs
{
    const void* gradOutput;
    const void* input;
    const void* scale;
    const void* invRms;
    void* gradInput;
    void* gradScale;
    void* gradBias;
    int leadRank;
    int redRank;
    long long leadCount;
    long long redCount;
    // NOLINTBEGIN(modernize-avoid-c-arrays)
    long long leadDims[8];
    long long redDims[8];
    long long gradOutputLeadStrides[8];
    long long gradOutputRedStrides[8];
    long long inputLeadStrides[8];
    long long inputRedStrides[8];
    long long gradInputLeadStrides[8];
    long long gradInputRedStrides[8];
    long long scaleRedStrides[8];
    long long gradScaleRedStrides[8];
    long long gradBiasRedStrides[8];
    long long invRmsLeadStrides[8];
    // NOLINTEND(modernize-avoid-c-arrays)
    const long long* extLeadDims;
    const long long* extRedDims;
    const long long* extGradOutputLeadStrides;
    const long long* extGradOutputRedStrides;
    const long long* extInputLeadStrides;
    const long long* extInputRedStrides;
    const long long* extGradInputLeadStrides;
    const long long* extGradInputRedStrides;
    const long long* extScaleRedStrides;
    const long long* extGradScaleRedStrides;
    const long long* extGradBiasRedStrides;
    const long long* extInvRmsLeadStrides;
};
