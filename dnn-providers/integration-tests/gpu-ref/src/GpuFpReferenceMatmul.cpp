// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <hip/amd_detail/amd_hip_runtime.h>
#include <hipdnn-gpu-ref/GpuFpReferenceMatmul.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>

#include "hipdnn-gpu-ref/detail/GpuRefHelpers.hpp"
#include "hipdnn-gpu-ref/detail/GpuRefHipError.hpp"
#include "hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp"
#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>

namespace
{

// Shared argument and stride structs — single definition used by both host and device (HipRTC).
#include <GpuRefMatmulArgs.h> // NOLINT(misc-include-cleaner)

} // namespace

namespace hipdnn_gpu_ref
{

void GpuFpReferenceMatmul::launchMatmul(const void* aPtr,
                                        const std::vector<int64_t>& aDims,
                                        const std::vector<int64_t>& aStrides,
                                        const void* bPtr,
                                        const std::vector<int64_t>& bDims,
                                        const std::vector<int64_t>& bStrides,
                                        void* cPtr,
                                        const std::vector<int64_t>& cDims,
                                        const std::vector<int64_t>& cStrides,
                                        const int64_t tileSize,
                                        const std::vector<std::string>& defines)
{
    const size_t rank = aDims.size();
    if(rank < 2 || bDims.size() != rank || cDims.size() != rank || aStrides.size() != rank
       || bStrides.size() != rank || cStrides.size() != rank)
    {
        throw std::invalid_argument(
            "Matmul requires matching dimension and stride ranks >= 2 for A, B and C");
    }

    const int64_t m = aDims[rank - 2];
    const int64_t n = bDims[rank - 1];
    int64_t totalBatches = 1;
    for(size_t i = 0; i < rank - 2; ++i)
    {
        if(cDims[i] <= 0)
        {
            return;
        }
        if(totalBatches > std::numeric_limits<int64_t>::max() / cDims[i])
        {
            throw std::invalid_argument("Matmul batch dimension product exceeds int64_t range");
        }
        totalBatches *= cDims[i];
    }

    if(totalBatches <= 0 || m <= 0 || n <= 0)
    {
        return;
    }

    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefMatmul.cpp", defines, "MatmulRef");

    MatmulArgs args{};
    static_assert(std::size(args.aDims) == 5);
    static_assert(std::size(args.aStrides) == 5);
    static_assert(std::size(args.bDims) == 5);
    static_assert(std::size(args.bStrides) == 5);
    static_assert(std::size(args.cDims) == 5);
    static_assert(std::size(args.cStrides) == 5);
    args.a = aPtr;
    args.b = bPtr;
    args.c = cPtr;
    args.rank = static_cast<int>(rank);
    args.totalBatches = static_cast<long long>(totalBatches);

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    if(rank <= 5)
    {
        for(size_t i = 0; i < rank; ++i)
        {
            args.aDims[i] = static_cast<long long>(aDims[i]);
            args.aStrides[i] = static_cast<long long>(aStrides[i]);
            args.bDims[i] = static_cast<long long>(bDims[i]);
            args.bStrides[i] = static_cast<long long>(bStrides[i]);
            args.cDims[i] = static_cast<long long>(cDims[i]);
            args.cStrides[i] = static_cast<long long>(cStrides[i]);
        }
    }
    else
    {
        extMetadata.resize(6 * rank);
        long long* hostBuf = extMetadata.hostData();
        for(size_t i = 0; i < rank; ++i)
        {
            hostBuf[(0 * rank) + i] = static_cast<long long>(aDims[i]);
            hostBuf[(1 * rank) + i] = static_cast<long long>(aStrides[i]);
            hostBuf[(2 * rank) + i] = static_cast<long long>(bDims[i]);
            hostBuf[(3 * rank) + i] = static_cast<long long>(bStrides[i]);
            hostBuf[(4 * rank) + i] = static_cast<long long>(cDims[i]);
            hostBuf[(5 * rank) + i] = static_cast<long long>(cStrides[i]);
        }
        extMetadata.markHostModified();
        const auto* devPtr = static_cast<const long long*>(extMetadata.deviceData());
        args.extADims = devPtr + (0 * rank);

        args.extAStrides = devPtr + (1 * rank);
        args.extBDims = devPtr + (2 * rank);
        args.extBStrides = devPtr + (3 * rank);
        args.extCDims = devPtr + (4 * rank);
        args.extCStrides = devPtr + (5 * rank);
    }

    const int64_t mTiles = ((m - 1) / tileSize) + 1;
    const int64_t nTiles = ((n - 1) / tileSize) + 1;
    const int64_t gridX = detail::cappedGridBlocks(mTiles);
    const int64_t gridY = detail::cappedGridBlocks(nTiles);
    const int64_t gridZ = detail::cappedGridBlocks(totalBatches);

    detail::launchKernel(
        kernel.function(), {gridX, gridY, gridZ}, {tileSize, tileSize, 1}, &args, sizeof(args));
}

} // namespace hipdnn_gpu_ref
