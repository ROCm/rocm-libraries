// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference matrix multiplication kernel.
// Compiled via HipRTC with -DA_TYPE=<type> -DB_TYPE=<type> -DC_TYPE=<type> -DCOMPUTE_TYPE=<type> -DTILE_SIZE=<value>. For each batch of matrices, each thread block computes a TILE_SIZE by TILE_SIZE tile of matrix C, which is the matrix multiplication of matrix A and matrix B.

#include "GpuRefTypes.h"

using namespace gpu_ref;

extern "C" __global__ void MatmulRef(MatmulArgs args)
{
    auto* a = static_cast<const A_TYPE*>(args.a);
    auto* b = static_cast<const B_TYPE*>(args.b);
    auto* c = static_cast<C_TYPE*>(args.c);

    const long long* aDims = (args.rank <= 5) ? args.aDims : args.extADims;
    const long long* aStrides = (args.rank <= 5) ? args.aStrides : args.extAStrides;
    const long long* bDims = (args.rank <= 5) ? args.bDims : args.extBDims;
    const long long* bStrides = (args.rank <= 5) ? args.bStrides : args.extBStrides;
    const long long* cDims = (args.rank <= 5) ? args.cDims : args.extCDims;
    const long long* cStrides = (args.rank <= 5) ? args.cStrides : args.extCStrides;

    const int batchRank = args.rank - 2;
    const long long matmulM = aDims[batchRank];
    const long long matmulK = aDims[batchRank + 1];
    const long long matmulN = bDims[batchRank + 1];

    const long long lidM = static_cast<long long>(threadIdx.x);
    const long long lidN = static_cast<long long>(threadIdx.y);
    const long long lid = TILE_SIZE * lidM + lidN;
    const long long mTiles = (matmulM > 0) ? (((matmulM - 1) / TILE_SIZE) + 1) : 0;
    const long long nTiles = (matmulN > 0) ? (((matmulN - 1) / TILE_SIZE) + 1) : 0;

    __shared__ COMPUTE_TYPE aTile[TILE_SIZE * TILE_SIZE];
    __shared__ COMPUTE_TYPE bTile[TILE_SIZE * TILE_SIZE];

    for(long long gidM = static_cast<long long>(blockIdx.x); gidM < mTiles;
        gidM += static_cast<long long>(gridDim.x))
    {
        const long long idxM = TILE_SIZE * gidM + lidM;
        for(long long gidN = static_cast<long long>(blockIdx.y); gidN < nTiles;
            gidN += static_cast<long long>(gridDim.y))
        {
            const long long idxN = TILE_SIZE * gidN + lidN;
            for(long long batchIdx = static_cast<long long>(blockIdx.z);
                batchIdx < args.totalBatches;
                batchIdx += static_cast<long long>(gridDim.z))
            {
                long long aBatchIdx = 0;
                long long bBatchIdx = 0;
                long long cBatchIdx = 0;
                long long remainingBatch = batchIdx;
                for(int d = batchRank - 1; d >= 0; --d)
                {
                    const long long cDim = cDims[d];
                    const long long idxCD = remainingBatch % cDim;
                    remainingBatch /= cDim;
                    aBatchIdx += aStrides[d] * (idxCD * aDims[d] / cDim);
                    bBatchIdx += bStrides[d] * (idxCD * bDims[d] / cDim);
                    cBatchIdx += cStrides[d] * idxCD;
                }

                auto value = toAccum(0.0f);
                const long long kTiles = (matmulK > 0) ? (((matmulK - 1) / TILE_SIZE) + 1) : 0;
                for(long long k = 0; k < kTiles; ++k)
                {
                    if(TILE_SIZE * k + lidN < matmulK && idxM < matmulM)
                    {
                        const long long idxA = aBatchIdx + idxM * aStrides[batchRank]
                                               + (TILE_SIZE * k + lidN) * aStrides[batchRank + 1];
                        aTile[lid] = toAccum(a[idxA]);
                    }
                    else
                    {
                        aTile[lid] = toAccum(0.0f);
                    }
                    if(TILE_SIZE * k + lidM < matmulK && idxN < matmulN)
                    {
                        const long long idxB = bBatchIdx
                                               + (TILE_SIZE * k + lidM) * bStrides[batchRank]
                                               + idxN * bStrides[batchRank + 1];
                        bTile[lid] = toAccum(b[idxB]);
                    }
                    else
                    {
                        bTile[lid] = toAccum(0.0f);
                    }
                    __syncthreads();

                    for(long long i = 0; i < TILE_SIZE; ++i)
                    {
                        const long long idxATile = TILE_SIZE * lidM + i;
                        const long long idxBTile = TILE_SIZE * i + lidN;
                        value += aTile[idxATile] * bTile[idxBTile];
                    }
                    __syncthreads();
                }

                if(idxM < matmulM && idxN < matmulN)
                {
                    const long long idxC
                        = cBatchIdx + idxM * cStrides[batchRank] + idxN * cStrides[batchRank + 1];
                    c[idxC] = fromAccum<C_TYPE>(value);
                }
            }
        }
    }
}
