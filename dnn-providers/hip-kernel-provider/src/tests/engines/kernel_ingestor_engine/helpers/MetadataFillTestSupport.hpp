// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dQueryOffsets.hpp"
#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"

/**
 * @file MetadataFillTestSupport.hpp
 * @brief Host-side stand-ins for the fill kernel and for the images it replaces, so a test can
 *        compare the two without a device.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// What a fill launch leaves in a workspace of @p workspaceBytes, computed on the host the way
/// the kernel computes it: every entry is `start + i * step` taken in 64 bits and narrowed to
/// int32. Bytes no section covers stay zero here; the kernel leaves them untouched, so only
/// section bytes are comparable.
inline std::vector<unsigned char> expandSections(const MetadataFillPlan& plan,
                                                 std::size_t workspaceBytes)
{
    std::vector<unsigned char> bytes(workspaceBytes, 0);
    for(int n = 0; n < plan.n; ++n)
    {
        const MetadataFillSection& section = plan.s[static_cast<std::size_t>(n)];
        const std::size_t end
            = section.offsetBytes + static_cast<std::size_t>(section.count) * sizeof(int32_t);
        if(end > workspaceBytes)
        {
            throw std::out_of_range("section " + std::to_string(n) + " ends at byte "
                                    + std::to_string(end) + ", past the workspace of "
                                    + std::to_string(workspaceBytes));
        }
        for(int64_t i = 0; i < section.count; ++i)
        {
            const auto value = static_cast<int32_t>(static_cast<int64_t>(section.start)
                                                    + i * static_cast<int64_t>(section.step));
            std::memcpy(bytes.data() + section.offsetBytes + static_cast<std::size_t>(i) * 4,
                        &value,
                        sizeof(value));
        }
    }
    return bytes;
}

/// Passes when @p expanded and @p image agree on every byte a section of @p plan covers, and
/// the image holds only zero outside them. The second half is what shows the sections are
/// complete: the image builders zero the padding between arrays, so a non-zero byte outside
/// every section is data the fill would not write.
inline ::testing::AssertionResult sectionBytesMatchImage(const MetadataFillPlan& plan,
                                                         const std::vector<unsigned char>& expanded,
                                                         const std::vector<unsigned char>& image)
{
    if(expanded.size() != image.size())
    {
        return ::testing::AssertionFailure()
               << "expanded " << expanded.size() << " bytes, image " << image.size();
    }
    std::vector<bool> covered(image.size(), false);
    for(int n = 0; n < plan.n; ++n)
    {
        const MetadataFillSection& section = plan.s[static_cast<std::size_t>(n)];
        const std::size_t end
            = section.offsetBytes + static_cast<std::size_t>(section.count) * sizeof(int32_t);
        for(std::size_t b = section.offsetBytes; b < end; ++b)
        {
            covered[b] = true;
            if(expanded[b] != image[b])
            {
                return ::testing::AssertionFailure()
                       << "section " << n << " differs at byte " << b << " (entry "
                       << (b - section.offsetBytes) / sizeof(int32_t) << "): fill writes "
                       << static_cast<int>(expanded[b]) << ", image has "
                       << static_cast<int>(image[b]);
            }
        }
    }
    for(std::size_t b = 0; b < image.size(); ++b)
    {
        if(!covered[b] && image[b] != 0)
        {
            return ::testing::AssertionFailure()
                   << "byte " << b << " is " << static_cast<int>(image[b])
                   << " in the image and no section covers it";
        }
    }
    return ::testing::AssertionSuccess();
}

/// The sections of the identity paged-KV image (`unifiedAttentionWorkspaceImage`), as the 2D and
/// gfx950 3D engines would give the fill kernel: the block table, seq_lens and
/// query_start_len. Test-only until those engines move to the fill kernel.
inline std::array<MetadataFillSection, 3> identityImageSections(
    const UnifiedAttentionWorkspaceLayout& layout, int64_t batch, int64_t seqLenQ, int64_t seqLenKv)
{
    return {
        MetadataFillSection{
            layout.blockTablesOffset, static_cast<int32_t>(batch * layout.blocksPerSeq), 0, 1},
        MetadataFillSection{
            layout.seqLensOffset, static_cast<int32_t>(batch), static_cast<int32_t>(seqLenKv), 0},
        MetadataFillSection{layout.queryStartLenOffset,
                            static_cast<int32_t>(batch + 1),
                            0,
                            static_cast<int32_t>(seqLenQ)}};
}

/// Host memory for Gfx942GrowOnlyArange. The arange never frees a block it hands out, so the
/// blocks are held here until the process ends.
inline void* allocateArangeBlock(std::size_t bytes)
{
    static std::mutex s_mutex;
    static std::vector<std::vector<int32_t>> s_blocks;
    const std::lock_guard<std::mutex> lock(s_mutex);
    // Each block's storage stays where it is when the list of blocks grows.
    s_blocks.emplace_back(bytes / sizeof(int32_t));
    return s_blocks.back().data();
}

/// What the gfx942 3D engine's launch() used to leave in the workspace, built from the real
/// pieces it used: seqused_k = a 32-bit memset of the key length over `batch` entries, and
/// cu_seqlens_q = the first `batch + 1` entries of Gfx942GrowOnlyArange. Padding is zero.
inline std::vector<unsigned char> gfx942Unified3dOldImage(
    const Gfx942AttentionUnified3dWorkspace& ws, int64_t batch, int64_t seqLenKv)
{
    std::vector<unsigned char> image(static_cast<std::size_t>(ws.totalBytes), 0);

    const auto keyLength = static_cast<int32_t>(seqLenKv);
    for(int64_t b = 0; b < batch; ++b)
    {
        std::memcpy(image.data() + ws.sequsedK + static_cast<std::size_t>(b) * sizeof(int32_t),
                    &keyLength,
                    sizeof(keyLength));
    }

    Gfx942GrowOnlyArange arange(&allocateArangeBlock);
    const std::size_t entries = static_cast<std::size_t>(batch) + 1;
    std::memcpy(image.data() + ws.cuSeqlensQ, arange.acquire(entries), entries * sizeof(int32_t));
    return image;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
