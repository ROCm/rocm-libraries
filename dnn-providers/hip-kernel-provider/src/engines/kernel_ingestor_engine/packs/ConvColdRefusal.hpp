// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine::conv_cold_refusal
{

/// The kernel ids the gfx950 NHWC 3x3 stride-1 forward and dgrad packs refuse as candidates:
/// ids whose median cold / warm time over the swept corpus rows exceeds a threshold. The tuner
/// ranks candidates by warm samples, so such a kernel wins near-ties warm and then runs 15-40 %
/// slower in a cold call. The list is ConvColdRefusalIds.inc, written by a script from the
/// sweep data (regenerate, do not edit). HKP_COLD_REFUSE=0 turns the refusal off.
inline const std::unordered_set<std::string>& refusedIds()
{
    static const std::unordered_set<std::string> ids{
#include "engines/kernel_ingestor_engine/packs/ConvColdRefusalIds.inc"
    };
    return ids;
}

inline bool enabled()
{
    static const bool on = [] {
        const char* v = std::getenv("HKP_COLD_REFUSE");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

/// Drops the refused candidates from @p keep when the problem is a 3x3 stride-1,
/// dilation-1 convolution on NHWC tensors. When every kept candidate would go, keeps all
/// (the refusal only re-ranks, it never takes away support).
inline void apply(bool inScope,
                  const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
                  std::vector<bool>& keep)
{
    if(!inScope || !enabled())
    {
        return;
    }
    std::vector<bool> next = keep;
    bool any = false;
    for(size_t i = 0; i < candidates.size(); ++i)
    {
        if(!keep[i])
        {
            continue;
        }
        if(refusedIds().count(hipdnn_plugin_sdk::ingestor::toString(candidates[i]->kernelId)) != 0)
        {
            next[i] = false;
        }
        any = any || next[i];
    }
    if(any)
    {
        keep = std::move(next);
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_cold_refusal
