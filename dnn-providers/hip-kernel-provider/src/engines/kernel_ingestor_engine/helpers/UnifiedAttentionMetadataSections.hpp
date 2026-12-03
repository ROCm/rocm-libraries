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

/**
 * @file UnifiedAttentionMetadataSections.hpp
 * @brief Which workspace arrays each unified-attention engine has the fill kernel write, as
 *        MetadataFillSections: where each starts, how many entries, and its progression.
 *
 * One function per engine, each restating the image that engine used to copy from the host.
 * The offsets come from the engine's own workspace layout, so the sections cannot drift from
 * where the attention kernels read.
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

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
