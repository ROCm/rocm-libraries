// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal
{

/// Correctness refusal of the gfx950 16-bit wgrad pack. Every instance accumulates dW in
/// fp32, but on a long reduction (N * Ho * Wo) the running sums of a dW element near zero
/// grow far past its value, so the rounding of any fp32 accumulation order can land that
/// element outside the 16-bit tolerance of a float64 reference. Which kernels miss it
/// depends on their accumulation order, so the refusal is per problem and kernel:
/// ConvWgradNumericsRefusalIds.inc lists {"problem key", "kernel id"} pairs (problemKey)
/// measured to miss that tolerance, or to pass it with too small a margin, on the
/// validation input, each followed by a comma. IngestorGenerator's
/// tools/make_conv_wgrad_numerics_refusal.py writes the list from the pairs' measurements
/// (its docstring states the rules, the input format and the command); the sweeps
/// themselves run outside this repository. It covers only the problems swept, on their own
/// padding -- except the bf16 3x3 stride-1 ones, whose rows hold for every padding
/// (anyPaddingKey). An empty list refuses nothing.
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

/// The table key of the matched problem: "n,c,k,hi,wi,y,x,strideH,strideW,padH,padW,
/// dilationH,dilationW,groups,dtype" with dtype fp16 or bf16. It reads the problem the
/// engine matched, so a full-window graph (conv_aot::fullWindowView) is keyed as the 1x1
/// problem it runs. The key leaves out the operand layouts, as on gfx942
/// (gfx942_conv_wgrad_numerics_refusal::problemKey): an NCHW graph runs the NHWC kernels on
/// copies of its operands with the same dW, and the native NCHW kernels have ids of their
/// own, so the table holds the union of the NHWC and NCHW sweeps' rows.
inline std::string problemKey(int64_t n,
                              int64_t c,
                              int64_t k,
                              int64_t hi,
                              int64_t wi,
                              int64_t y,
                              int64_t x,
                              int64_t strideH,
                              int64_t strideW,
                              int64_t padH,
                              int64_t padW,
                              int64_t dilationH,
                              int64_t dilationW,
                              int64_t groups,
                              const std::string& dtype)
{
    std::string key;
    for(const auto v :
        {n, c, k, hi, wi, y, x, strideH, strideW, padH, padW, dilationH, dilationW, groups})
    {
        key += std::to_string(v) + ",";
    }
    return key + dtype;
}

/// @p key (problemKey) with "*" for both paddings: the key of a row that refuses its kernel
/// at every padding of the problem. A few rows of padding change neither the length of a
/// reduction this long nor a kernel's accumulation order, so a kernel that misses the
/// tolerance on one padding is not trusted on another.
inline std::string anyPaddingKey(const std::string& key)
{
    constexpr int PADDING_FIELD = 9; // padH, then padW
    size_t begin = 0;
    for(int field = 0; field < PADDING_FIELD; ++field)
    {
        begin = key.find(',', begin) + 1;
    }
    const auto end = key.find(',', key.find(',', begin) + 1);
    return key.substr(0, begin) + "*,*" + key.substr(end);
}

/// Drops the refused candidates of problem @p key (its rows and the any-padding ones) from
/// @p keep. Unlike the cold re-rank (conv_cold_refusal::dropRefused), this is a
/// correctness refusal: when every kept candidate is refused, none is kept, and another
/// engine serves the problem.
inline void
    apply(const std::string& key,
          const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
          std::vector<bool>& keep)
{
    for(const auto& row : {key, anyPaddingKey(key)})
    {
        const auto it = refused().find(row);
        if(it != refused().end())
        {
            conv_cold_refusal::clearRefused(it->second, candidates, keep);
        }
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal
