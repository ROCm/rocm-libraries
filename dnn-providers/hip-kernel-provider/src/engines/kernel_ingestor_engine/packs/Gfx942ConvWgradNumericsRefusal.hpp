// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradGeometry.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad_numerics_refusal
{

/// Correctness refusal of the gfx942 16-bit wgrad pack. Every instance accumulates dW in
/// fp32, but on a long reduction (N * Ho * Wo) the running sums of a dW element near zero
/// grow far past its value, so the rounding of any fp32 accumulation order can land that
/// element outside the 16-bit tolerance of a float64 reference. Which kernels miss it
/// depends on their accumulation order, so the refusal is per problem and kernel:
/// Gfx942ConvWgradNumericsRefusalIds.inc lists {"problem key", "kernel id"} pairs measured
/// to miss that tolerance, or to pass it with too small a margin, on the validation input
/// (written by a script from validation sweeps; regenerate, do not edit). An empty list
/// refuses nothing.
struct Entry
{
    const char* problem;
    const char* id;
};

inline const std::unordered_map<std::string, std::unordered_set<std::string>>& refused()
{
    static const auto table = [] {
        // The table is a generated list of string pairs.
        // NOLINTNEXTLINE(modernize-avoid-c-arrays)
        static const Entry entries[] = {
#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradNumericsRefusalIds.inc"
            {nullptr, nullptr}, // end (keeps an empty table well-formed)
        };
        std::unordered_map<std::string, std::unordered_set<std::string>> t;
        for(const auto& e : entries)
        {
            if(e.problem != nullptr)
            {
                t[e.problem].insert(e.id);
            }
        }
        return t;
    }();
    return table;
}

/// The table key of @p p: "n,c,k,hi,wi,y,x,strideH,strideW,padH,padW,dilationH,dilationW,
/// groups,dtype,dw" with dtype fp16 or bf16 and dw f32 (an fp32 graph dW) or a. The key
/// leaves out the operand layouts on purpose: an NCHW graph runs the same kernels on NHWC
/// copies of its operands, and its fused tail (ConvNchwTail) sums the workspace slabs in
/// the order of the fold or cast it replaces, rounding once, so a kernel's dW is the same
/// value on either layout. The table holds the union of the NHWC and NCHW sweeps' rows.
inline std::string problemKey(const gfx942_conv_wgrad::Problem& p)
{
    std::string key;
    for(const auto v : {p.n,
                        p.c,
                        p.k,
                        p.hi,
                        p.wi,
                        p.y,
                        p.x,
                        p.strideH,
                        p.strideW,
                        p.padH,
                        p.padW,
                        p.dilationH,
                        p.dilationW,
                        p.groups})
    {
        key += std::to_string(v) + ",";
    }
    key += p.dtype == gfx942_conv_wgrad::ElementType::BF16 ? "bf16," : "fp16,";
    key += p.dwFloat ? "f32" : "a";
    return key;
}

/// Drops from @p keep the candidates @p ids refuses. When every kept candidate would go,
/// keeps them all: a refusal re-ranks, it never takes away support.
inline void
    dropRefused(const std::unordered_set<std::string>& ids,
                const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
                std::vector<bool>& keep)
{
    std::vector<bool> next = keep;
    bool any = false;
    for(size_t i = 0; i < candidates.size() && i < next.size(); ++i)
    {
        if(next[i]
           && ids.count(hipdnn_plugin_sdk::ingestor::toString(candidates[i]->kernelId)) != 0)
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

/// Drops the refused candidates of problem @p p from @p keep.
inline void
    apply(const gfx942_conv_wgrad::Problem& p,
          const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
          std::vector<bool>& keep)
{
    const auto it = refused().find(problemKey(p));
    if(it != refused().end())
    {
        dropRefused(it->second, candidates, keep);
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad_numerics_refusal
