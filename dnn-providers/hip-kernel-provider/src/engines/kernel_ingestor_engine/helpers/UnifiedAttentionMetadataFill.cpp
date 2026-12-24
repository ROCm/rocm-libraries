// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Kernel source, not a host translation unit: the build embeds this file as a string and the
// provider compiles it with hipRTC when a plan is prepared (see MetadataFillProgram.cpp).
// Nothing in the host build compiles it, so it must stay free of standard headers.
//
// The unified-attention engines need small int32 arrays in the workspace that the graph does
// not provide: block tables, sequence lengths, query offsets. Each one is an arithmetic
// progression, so one launch on the plan's stream can write them all, in place of a host
// copy that would make execute() wait on pageable memory.

#include "UnifiedAttentionMetadataFillContract.hpp"

namespace metadata_fill = hip_kernel_provider::kernel_ingestor_engine::metadata_fill;

/// Writes dst[i] = start + i * step for every section, in a grid-stride loop.
///
/// The index and the product are 64-bit. The host refuses a section longer than
/// MAX_SECTION_ENTRIES, which is what keeps a 32-bit index (that advances by the grid's
/// thread count a pass) from wrapping, so the width costs nothing and does not depend on that
/// check. The stored value is narrowed to int, and the host has already checked that the
/// first and last values of every section fit. Bytes between sections are never written or
/// read.
extern "C" __global__ void __launch_bounds__(metadata_fill::BLOCK_THREADS)
    unified_attention_metadata_fill(metadata_fill::Args args)
{
    const long long firstIndex
        = static_cast<long long>(blockIdx.x) * metadata_fill::BLOCK_THREADS + threadIdx.x;
    const long long stride = args.gridThreads;
    for(int section = 0; section < args.numSections; ++section)
    {
        int* const dst = args.sections[section].dst;
        const long long count = args.sections[section].count;
        const long long start = args.sections[section].start;
        const long long step = args.sections[section].step;
        for(long long i = firstIndex; i < count; i += stride)
        {
            dst[i] = static_cast<int>(start + i * step);
        }
    }
}
