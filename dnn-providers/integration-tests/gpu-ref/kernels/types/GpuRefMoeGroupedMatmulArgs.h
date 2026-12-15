// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Shared argument structs for GPU reference MoE grouped matmul kernels.
// Included by both device code (HipRTC) and host launch code.
// Only POD types allowed — no host or device includes.

#pragma once

// --- MoE grouped matmul argument structs ---
// Shared between device kernels and host launch code for ABI compatibility.

struct MoeGroupedMatmulFwdArgs
{
    const void* token;
    const void* weight;
    void* output;
    const int* sourceRow;
    const int* expertOfRow;
    long long outputRows;
    long long k;
    long long outputN;
    long long tokenStride1;
    long long tokenStride2;
    long long weightStride0;
    long long weightStride1;
    long long weightStride2;
    long long outputStride1;
    long long outputStride2;
};

struct MoeGroupedMatmulBwdArgs
{
    const void* doutput;
    const void* token;
    void* dweight;
    const int* expertOffsets;
    long long experts;
    long long k;
    long long outputN;
    long long doutputStride1;
    long long doutputStride2;
    long long tokenStride1;
    long long tokenStride2;
    long long dweightStride0;
    long long dweightStride1;
    long long dweightStride2;
};
