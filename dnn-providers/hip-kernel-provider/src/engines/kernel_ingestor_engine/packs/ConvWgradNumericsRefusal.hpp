// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal
{

/// Correctness refusal of the gfx950 bf16 NHWC 3x3 wgrad pack: on the big reductions
/// (0.07-4.7 M terms per dW element) every fp32 accumulation order the kernels use rounds at
/// the magnitude of the running sums, so a dW element near zero can land past the bf16
/// tolerance (1e-3 + 3e-2 |ref|) of a float64 reference. ConvWgradNumericsRefusalIds.inc lists,
/// per problem (n, c, k, h, w), the kernel ids measured to miss that tolerance, or to pass it
/// with under 10 % margin, on the validation input; it is written by a script from the
/// validation sweeps (regenerate, do not edit). HKP_WGRAD_NUMERICS_REFUSE=0 turns it off.
struct Entry
{
    const char* shape;
    const char* id;
};

inline const std::unordered_map<std::string, std::unordered_set<std::string>>& refused()
{
    static const auto table = [] {
        static const Entry entries[] = {
#include "engines/kernel_ingestor_engine/packs/ConvWgradNumericsRefusalIds.inc"
            {nullptr, nullptr}, // end (keeps an empty table well-formed)
        };
        std::unordered_map<std::string, std::unordered_set<std::string>> t;
        for(const auto& e : entries)
        {
            if(e.shape != nullptr)
            {
                t[e.shape].insert(e.id);
            }
        }
        return t;
    }();
    return table;
}

inline bool enabled()
{
    static const bool on = [] {
        const char* v = std::getenv("HKP_WGRAD_NUMERICS_REFUSE");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline std::string shapeKey(int64_t n, int64_t c, int64_t k, int64_t h, int64_t w)
{
    return std::to_string(n) + "," + std::to_string(c) + "," + std::to_string(k) + ","
           + std::to_string(h) + "," + std::to_string(w);
}

/// Drops the refused candidates of problem @p key from @p keep. When every kept candidate
/// would go, keeps all (a refusal never takes away support).
inline void
    apply(bool inScope,
          const std::string& key,
          const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
          std::vector<bool>& keep)
{
    if(!inScope || !enabled())
    {
        return;
    }
    const auto it = refused().find(key);
    if(it == refused().end())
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
        if(it->second.count(hipdnn_plugin_sdk::ingestor::toString(candidates[i]->kernelId)) != 0)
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

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal
