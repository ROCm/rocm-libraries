// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine::conv_cold_refusal
{

/// The kernel ids the gfx950 NHWC 3x3 stride-1 forward and dgrad packs refuse as
/// candidates: ids whose median cold time over the measured corpus rows is well above their
/// warm time. The autotuner ranks candidates by warm samples, so such a kernel wins warm
/// near-ties and then runs slower in a cold call. The list is ConvColdRefusalIds.inc, one
/// quoted kernel id per line followed by a comma, taken from cold and warm timings measured
/// outside this repository (no generator ships here); an empty list refuses nothing.
inline const std::unordered_set<std::string>& refusedIds()
{
    static const std::unordered_set<std::string> s_ids{
#include "engines/kernel_ingestor_engine/packs/ConvColdRefusalIds.inc"
    };
    return s_ids;
}

/// Clears @p keep for every candidate whose id is in @p ids, even when that leaves no
/// candidate. Returns whether any candidate is still kept.
inline bool clearRefused(
    const std::unordered_set<std::string>& ids,
    const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
    std::vector<bool>& keep)
{
    bool any = false;
    for(size_t i = 0; i < candidates.size() && i < keep.size(); ++i)
    {
        if(!keep[i])
        {
            continue;
        }
        if(ids.count(hipdnn_plugin_sdk::ingestor::toString(candidates[i]->kernelId)) != 0)
        {
            keep[i] = false;
        }
        any = any || keep[i];
    }
    return any;
}

/// Drops the candidates whose ids are in @p ids from @p keep. When every kept candidate
/// would go, keeps them all: a cold refusal re-ranks, it never takes away support.
inline void
    dropRefused(const std::unordered_set<std::string>& ids,
                const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
                std::vector<bool>& keep)
{
    if(ids.empty())
    {
        return;
    }
    std::vector<bool> next = keep;
    if(clearRefused(ids, candidates, next))
    {
        keep = std::move(next);
    }
}

/// Drops the refused candidates (refusedIds) from @p keep when the problem is in scope
/// (@p inScope: a 3x3 stride-1, dilation-1 convolution on NHWC tensors).
inline void
    apply(bool inScope,
          const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
          std::vector<bool>& keep)
{
    if(inScope)
    {
        dropRefused(refusedIds(), candidates, keep);
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_cold_refusal
