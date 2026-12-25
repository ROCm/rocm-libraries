// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"

/**
 * @file UnifiedAttentionWorkspaceImageOracle.hpp
 * @brief The reference image the fill sections must reproduce: the identity paged-KV metadata
 *        at the head of a unified-attention workspace, built on the host byte by byte.
 *
 * No engine builds or copies this image: the metadata fill kernel writes the three arrays on
 * the stream (unifiedAttentionIdentityMetadataSections()). The tests build the image
 * independently of the sections and compare the two, so a section that is mis-sized,
 * mis-placed or mis-stepped shows up as a byte difference. The names sit in the engine's
 * namespace, next to the layout functions they are built on.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/**
 * @brief The reference image: what the fill sections must reproduce in the workspace, the
 *        identity paged-KV metadata.
 *
 *   block_tables[b][j] = b * blocksPerSeq + j        (the cache IS the K/V tensor)
 *   seq_lens[b]        = seqLenKv
 *   query_start_len[b] = b * seqLenQ                 (b = 0..batch)
 *
 * Padding between sections is zero. nullopt exactly when unifiedAttentionWorkspaceLayout()
 * is, and when `batch * seqLenQ` does not fit int32.
 */
inline std::optional<std::vector<unsigned char>> unifiedAttentionWorkspaceImage(int64_t batch,
                                                                                int64_t seqLenQ,
                                                                                int64_t seqLenKv,
                                                                                int64_t blockSize)
{
    const auto layout = unifiedAttentionWorkspaceLayout(batch, seqLenKv, blockSize);
    int64_t totalQ = 0;
    if(!layout.has_value() || seqLenQ <= 0 || __builtin_mul_overflow(batch, seqLenQ, &totalQ)
       || totalQ > INT32_MAX)
    {
        return std::nullopt;
    }

    std::vector<unsigned char> image(layout->totalBytes, 0);
    const auto put = [&image](std::size_t offset, std::size_t index, int64_t value) {
        const auto narrow = static_cast<int32_t>(value);
        std::memcpy(image.data() + offset + index * sizeof(int32_t), &narrow, sizeof(narrow));
    };

    for(int64_t b = 0; b < batch; ++b)
    {
        for(int64_t j = 0; j < layout->blocksPerSeq; ++j)
        {
            put(layout->blockTablesOffset,
                static_cast<std::size_t>(b * layout->blocksPerSeq + j),
                b * layout->blocksPerSeq + j);
        }
        put(layout->seqLensOffset, static_cast<std::size_t>(b), seqLenKv);
    }
    for(int64_t b = 0; b <= batch; ++b)
    {
        put(layout->queryStartLenOffset, static_cast<std::size_t>(b), b * seqLenQ);
    }
    return image;
}

/// `unifiedAttentionWorkspaceImage`, named for the gfx942 2D pack.
inline std::optional<std::vector<unsigned char>> gfx942Unified2DWorkspaceImage(int64_t batch,
                                                                               int64_t seqLenQ,
                                                                               int64_t seqLenKv,
                                                                               int64_t blockSize)
{
    return unifiedAttentionWorkspaceImage(batch, seqLenQ, seqLenKv, blockSize);
}

/// `unifiedAttentionWorkspaceImage`, named for the gfx950 2D pack.
inline std::optional<std::vector<unsigned char>> gfx950Unified2DWorkspaceImage(int64_t batch,
                                                                               int64_t seqLenQ,
                                                                               int64_t seqLenKv,
                                                                               int64_t blockSize)
{
    return unifiedAttentionWorkspaceImage(batch, seqLenQ, seqLenKv, blockSize);
}

/**
 * @brief The reference image of the head of the gfx950 3D workspace: the identity paged-KV
 *        metadata, exactly as gfx950Unified2DWorkspaceImage() builds it. What the fill
 *        sections must reproduce.
 *
 * Its size is `layout.identity.totalBytes`, which is `layout.segmOutputOffset`: the scratch
 * after it is not part of it.
 */
inline std::optional<std::vector<unsigned char>> gfx950Unified3DWorkspaceImage(int64_t batch,
                                                                               int64_t seqLenQ,
                                                                               int64_t seqLenKv,
                                                                               int64_t blockSize)
{
    return gfx950Unified2DWorkspaceImage(batch, seqLenQ, seqLenKv, blockSize);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
