// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <limits>
#include <string>

#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"

/**
 * @file UnifiedAttentionMetadataSections.hpp
 * @brief Which workspace arrays each unified-attention engine has the fill kernel write, as
 *        MetadataFillSections: where each starts, how many entries, and its progression.
 *
 * One function per workspace layout. Each states the int32 arrays the attention kernels read
 * from the head of the workspace, which the fill kernel writes on every execute. The tests
 * compare the sections with reference images built independently on the host. The offsets come
 * from the engine's own workspace layout, so the sections cannot drift from where the attention
 * kernels read.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

namespace detail
{

/// @p value as int32, or a BAD_PARAM refusal naming @p what.
inline int32_t narrowForFill(int64_t value, const char* what)
{
    if(value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string("unified attention metadata fill: ") + what + " " + std::to_string(value)
                + " does not fit int32");
    }
    return static_cast<int32_t>(value);
}

/// @p a * @p b as int32, or a BAD_PARAM refusal naming @p what (also for a product that
/// overflows int64).
inline int32_t narrowProductForFill(int64_t a, int64_t b, const char* what)
{
    int64_t product = 0;
    if(__builtin_mul_overflow(a, b, &product))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string("unified attention metadata fill: ") + what + " overflows int64");
    }
    return narrowForFill(product, what);
}

} // namespace detail

/**
 * @brief The two arrays the gfx942 unified 3D engine writes before its segment launch.
 *
 *   seqused_k[b]    = seqLenKv   b in [0, batch)     every sequence has all Skv keys
 *   cu_seqlens_q[b] = b          b in [0, batch]     one query token per sequence
 *
 * Offsets are those of @p workspace, so the two arrays sit where the engine's workspace
 * layout placed them. Padding between them is not written.
 *
 * @throws HipdnnPluginException (BAD_PARAM) when batch + 1 or @p seqLenKv does not fit int32.
 */
inline std::array<MetadataFillSection, 2> gfx942Unified3dMetadataSections(
    const Gfx942AttentionUnified3dWorkspace& workspace, int64_t batch, int64_t seqLenKv)
{
    std::array<MetadataFillSection, 2> sections;
    sections[0] = MetadataFillSection{static_cast<std::size_t>(workspace.sequsedK),
                                      detail::narrowForFill(batch, "batch"),
                                      detail::narrowForFill(seqLenKv, "the key/value length"),
                                      0};
    sections[1] = MetadataFillSection{static_cast<std::size_t>(workspace.cuSeqlensQ),
                                      detail::narrowForFill(batch + 1, "batch + 1"),
                                      0,
                                      1};
    return sections;
}

/**
 * @brief The three identity paged-KV arrays the gfx942 and gfx950 2D engines and the gfx950 3D
 *        engine have the cache indexed by:
 *
 *   block_tables[b][j] = b * blocksPerSeq + j   one array of batch * blocksPerSeq entries
 *   seq_lens[b]        = seqLenKv               b in [0, batch)
 *   query_start_len[b] = b * seqLenQ            b in [0, batch]
 *
 * The block table is one progression (entry e holds e) because the cache IS the K/V tensor:
 * sequence b's blocks are the blocksPerSeq blocks after the previous sequence's. Offsets are
 * those of @p layout, so the arrays sit where the engine's workspace layout placed them; the
 * padding between them is not written.
 *
 * The last query_start_len value is batch * seqLenQ. That product is not checked here:
 * makeMetadataFillPlan refuses a section whose last value does not fit int32, so a
 * batch * seqLenQ past int32 is refused when the plan is built.
 *
 * @throws HipdnnPluginException (BAD_PARAM) for a non-positive @p batch, @p seqLenQ or
 *         @p seqLenKv, or when batch * blocksPerSeq, batch + 1, @p seqLenQ or @p seqLenKv does
 *         not fit int32.
 */
inline std::array<MetadataFillSection, 3> unifiedAttentionIdentityMetadataSections(
    const UnifiedAttentionWorkspaceLayout& layout, int64_t batch, int64_t seqLenQ, int64_t seqLenKv)
{
    if(batch <= 0 || seqLenQ <= 0 || seqLenKv <= 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "unified attention metadata fill: batch, seqlen_q and seqlen_kv must be positive, got "
                + std::to_string(batch) + ", " + std::to_string(seqLenQ) + " and "
                + std::to_string(seqLenKv));
    }

    // Narrowed first, so that batch + 1 below cannot overflow.
    const int32_t narrowedBatch = detail::narrowForFill(batch, "batch");

    std::array<MetadataFillSection, 3> sections;
    sections[0] = MetadataFillSection{
        layout.blockTablesOffset,
        detail::narrowProductForFill(batch, layout.blocksPerSeq, "batch * blocks per sequence"),
        0,
        1};
    sections[1] = MetadataFillSection{layout.seqLensOffset,
                                      narrowedBatch,
                                      detail::narrowForFill(seqLenKv, "the key/value length"),
                                      0};
    sections[2]
        = MetadataFillSection{layout.queryStartLenOffset,
                              detail::narrowForFill(int64_t{narrowedBatch} + 1, "batch + 1"),
                              0,
                              detail::narrowForFill(seqLenQ, "the query length")};
    return sections;
}

/// The fill plan for the identity sections of @p layout, or a BAD_PARAM refusal worded
/// "<refusalPrefix>cannot stage paged-KV metadata for this graph: <reason>". The reason is
/// whichever check refused: a non-positive extent, a value that does not fit int32, or a
/// section longer than one fill launch writes.
inline MetadataFillPlan
    unifiedAttentionIdentityFillPlan(const UnifiedAttentionWorkspaceLayout& layout,
                                     int64_t batch,
                                     int64_t seqLenQ,
                                     int64_t seqLenKv,
                                     const std::string& refusalPrefix)
{
    try
    {
        const auto sections
            = unifiedAttentionIdentityMetadataSections(layout, batch, seqLenQ, seqLenKv);
        return makeMetadataFillPlan(sections.data(), sections.size());
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& refusal)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            refusalPrefix + "cannot stage paged-KV metadata for this graph: " + refusal.what());
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
