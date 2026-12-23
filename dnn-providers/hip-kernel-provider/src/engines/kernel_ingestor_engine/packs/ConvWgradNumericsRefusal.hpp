// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal
{

/// Correctness refusal of the gfx950 bf16 3x3 wgrad pack. On large reductions every
/// fp32 accumulation order the kernels use rounds at the magnitude of the running sums, so
/// a dW element near zero can land past the bf16 tolerance of a float64 reference.
/// ConvWgradNumericsRefusalIds.inc lists, per problem (n, c, k, h, w), the kernel ids
/// measured to miss that tolerance, or to pass it with too small a margin, on the
/// validation input, as {"n,c,k,h,w", "kernel id"} pairs (shapeKey), each followed by a
/// comma, taken from validation sweeps run outside this repository (no generator ships
/// here); an empty list refuses nothing. The key carries no padding: an entry applies to
/// every padding of its n, c, k, h and w that the engine matches as a 3x3 problem. An
/// unpadded filter over the whole image is matched as a 1x1 view (conv_aot::fullWindowView)
/// and is out of scope.
struct Entry
{
    const char* shape;
    const char* id;
};

inline const std::unordered_map<std::string, std::unordered_set<std::string>>& refused()
{
    static const auto s_table = [] {
        // The table is a generated list of string pairs.
        // NOLINTNEXTLINE(modernize-avoid-c-arrays)
        static const Entry s_entries[] = {
#include "engines/kernel_ingestor_engine/packs/ConvWgradNumericsRefusalIds.inc"
            {nullptr, nullptr}, // end (keeps an empty table well-formed)
        };
        std::unordered_map<std::string, std::unordered_set<std::string>> t;
        for(const auto& e : s_entries)
        {
            if(e.shape != nullptr)
            {
                t[e.shape].insert(e.id);
            }
        }
        return t;
    }();
    return s_table;
}

/// The table key of problem (@p n, @p c, @p k, @p h, @p w).
inline std::string shapeKey(int64_t n, int64_t c, int64_t k, int64_t h, int64_t w)
{
    return std::to_string(n) + "," + std::to_string(c) + "," + std::to_string(k) + ","
           + std::to_string(h) + "," + std::to_string(w);
}

/// Drops the refused candidates of problem @p key from @p keep when the problem is in
/// scope (@p inScope). Unlike the cold re-rank (conv_cold_refusal::dropRefused), this is a
/// correctness refusal: when every kept candidate is refused, none is kept, and another
/// engine serves the problem.
inline void
    apply(bool inScope,
          const std::string& key,
          const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
          std::vector<bool>& keep)
{
    if(!inScope)
    {
        return;
    }
    const auto it = refused().find(key);
    if(it != refused().end())
    {
        conv_cold_refusal::clearRefused(it->second, candidates, keep);
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal
