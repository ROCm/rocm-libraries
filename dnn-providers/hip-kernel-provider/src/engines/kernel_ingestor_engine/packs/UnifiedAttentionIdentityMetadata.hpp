// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <hip/hip_runtime_api.h>

#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "compilation/KernelCompileOptions.hpp"
#include "engines/hip_mlops_engine/HipMlopsKernelCompiler.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"

/**
 * @file UnifiedAttentionIdentityMetadata.hpp
 * @brief The identity paged-KV metadata of the unified attention packs (gfx950 2D and 3D,
 *        gfx942 2D and 3D), written on the device by one small kernel at the head of each
 *        launch.
 *
 * Every value is a function of four scalars (batch, seqlen_q, seqlen_kv, block size), so
 * the kernel takes them as arguments and writes the arrays into the caller's workspace on
 * the launch stream. The launch path therefore makes no host-to-device copy: it neither waits
 * for the stream on the host (which a copy from pageable memory does, and which deadlocks
 * behind any stream gate the host itself must release), nor needs a host buffer the engine
 * would have to allocate and pin. It is also safe under stream capture: the arguments are
 * captured by value.
 *
 * The kernel is embedded source (kernels/UnifiedAttentionIdentityMetadata.cpp), compiled
 * with HIPRTC for the plan's device at prepare and memoized per architecture in the process,
 * so a plan build compiles it at most once and an execute never does.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The embedded-source key and entry point of the identity-metadata kernel.
inline constexpr const char* UNIFIED_ATTENTION_IDENTITY_SOURCE
    = "UnifiedAttentionIdentityMetadata.cpp";
inline constexpr const char* UNIFIED_ATTENTION_IDENTITY_ENTRY = "unifiedAttentionIdentityMetadata";

/// Work-items per block, and the most blocks one fill launches (the kernel strides the rest).
inline constexpr unsigned UNIFIED_ATTENTION_IDENTITY_BLOCK = 256;
inline constexpr unsigned UNIFIED_ATTENTION_IDENTITY_MAX_BLOCKS = 1024;

/// The scalars the identity-metadata kernel writes from, and its grid.
struct UnifiedAttentionIdentityFill
{
    int32_t blockTableEntries = 0;
    int32_t batch = 0;
    int32_t seqLenKv = 0;
    int32_t seqLenQ = 0;
    unsigned gridX = 1;

    friend bool operator==(const UnifiedAttentionIdentityFill& a,
                           const UnifiedAttentionIdentityFill& b)
    {
        return a.blockTableEntries == b.blockTableEntries && a.batch == b.batch
               && a.seqLenKv == b.seqLenKv && a.seqLenQ == b.seqLenQ && a.gridX == b.gridX;
    }
};

namespace detail
{

/// Blocks for @p items work-items, capped: the kernel strides whatever the grid leaves.
inline unsigned unifiedAttentionIdentityGrid(int64_t items)
{
    const int64_t blocks = (items + UNIFIED_ATTENTION_IDENTITY_BLOCK - 1)
                           / static_cast<int64_t>(UNIFIED_ATTENTION_IDENTITY_BLOCK);
    return static_cast<unsigned>(std::clamp<int64_t>(
        blocks, 1, static_cast<int64_t>(UNIFIED_ATTENTION_IDENTITY_MAX_BLOCKS)));
}

} // namespace detail

/**
 * @brief The fill that writes only the lengths, seq_lens[batch] = seqLenKv and
 *        query_start_len[batch + 1] = b * seqLenQ, with no block table; nullopt for a
 *        non-positive dimension or a value that does not fit int32.
 *
 * For a pack that addresses K/V by stride rather than through a block table (gfx942 3D's
 * seqused_k and cu_seqlens_q). Host-only and pure.
 */
inline std::optional<UnifiedAttentionIdentityFill>
    unifiedAttentionLengthsFill(int64_t batch, int64_t seqLenQ, int64_t seqLenKv)
{
    int64_t totalQ = 0;
    if(batch <= 0 || seqLenQ <= 0 || seqLenKv <= 0 || seqLenKv > INT32_MAX
       || __builtin_mul_overflow(batch, seqLenQ, &totalQ) || totalQ > INT32_MAX)
    {
        return std::nullopt;
    }

    UnifiedAttentionIdentityFill fill;
    fill.batch = static_cast<int32_t>(batch);
    fill.seqLenKv = static_cast<int32_t>(seqLenKv);
    fill.seqLenQ = static_cast<int32_t>(seqLenQ);
    fill.gridX = detail::unifiedAttentionIdentityGrid(batch + 1);
    return fill;
}

/**
 * @brief The fill that writes exactly what unifiedAttentionWorkspaceImage() describes, or
 *        nullopt when that image is nullopt and for a seqlen_kv past int32, which the
 *        int32 seq_lens cannot hold.
 *
 * Host-only and pure: a plan built on one machine carries it to another unchanged.
 */
inline std::optional<UnifiedAttentionIdentityFill> unifiedAttentionIdentityFill(int64_t batch,
                                                                                int64_t seqLenQ,
                                                                                int64_t seqLenKv,
                                                                                int64_t blockSize)
{
    const auto layout = unifiedAttentionWorkspaceLayout(batch, seqLenKv, blockSize);
    auto fill = unifiedAttentionLengthsFill(batch, seqLenQ, seqLenKv);
    if(!layout.has_value() || !fill.has_value())
    {
        return std::nullopt;
    }

    // The layout bounds batch * blocksPerSeq by INT32_MAX.
    fill->blockTableEntries = static_cast<int32_t>(batch * layout->blocksPerSeq);
    // The longest array sets the grid: block_tables, or query_start_len's batch + 1.
    fill->gridX = detail::unifiedAttentionIdentityGrid(
        std::max<int64_t>(fill->blockTableEntries, batch + 1));
    return fill;
}

/**
 * @brief The identity-metadata kernel compiled for the plan's device, with its block and
 *        @p fill's grid set.
 *
 * HIPRTC through the provider's module cache, keyed by source and options (which carry the
 * architecture), so every plan on one architecture shares one compile.
 *
 * @throws HipdnnPluginException when the compile or the module load fails.
 */
inline IngestorKernelCode
    compileUnifiedAttentionIdentityKernel(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                          const UnifiedAttentionIdentityFill& fill)
{
    static const HipMlopsKernelCompiler s_compiler;
    const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
    auto program = s_compiler.compile(UNIFIED_ATTENTION_IDENTITY_SOURCE, options);
    auto kernel = program->getKernel(UNIFIED_ATTENTION_IDENTITY_ENTRY);
    IngestorKernelCode code{std::move(program), std::move(kernel)};
    code.setBlockSize(UNIFIED_ATTENTION_IDENTITY_BLOCK, 1, 1);
    code.setGridSize(fill.gridX, 1, 1);
    return code;
}

/**
 * @brief Enqueues the fill on @p stream: no host wait, no host memory, nothing allocated.
 *
 * A null destination is skipped by the kernel; a pack passes null for an array it does not
 * use. Every launch rewrites the arrays, since a caller may reuse or clobber its workspace
 * between launches.
 */
inline void launchUnifiedAttentionIdentityKernel(const IngestorKernelCode& code,
                                                 hipStream_t stream,
                                                 const UnifiedAttentionIdentityFill& fill,
                                                 void* blockTables,
                                                 void* seqLens,
                                                 void* queryStartLen)
{
    code.kernelForStream(stream).launch(stream,
                                        blockTables,
                                        fill.blockTableEntries,
                                        seqLens,
                                        queryStartLen,
                                        fill.batch,
                                        fill.seqLenKv,
                                        fill.seqLenQ);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
