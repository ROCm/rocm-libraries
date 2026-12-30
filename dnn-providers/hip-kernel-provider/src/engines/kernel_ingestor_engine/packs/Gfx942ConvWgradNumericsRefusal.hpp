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
#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradGeometry.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad_numerics_refusal
{

/// Correctness refusal of the gfx942 16-bit wgrad pack. Every instance sums its share of
/// the reduction (N * Ho * Wo) in fp32 (a single-stage split-K instance then adds each
/// split's partial sums into the 16-bit dW, see usesPacked16BitAtomic), but on a long
/// reduction the running sums of a dW element near zero grow far past its value, so the
/// rounding of any accumulation order can land that element outside the 16-bit tolerance
/// of a float64 reference. Which kernels miss it
/// depends on their accumulation order, so the refusal is per problem and kernel:
/// Gfx942ConvWgradNumericsRefusalIds.inc lists {"problem key", "kernel id"} pairs measured
/// to miss that tolerance, or to pass it with too small a margin, on the validation input.
/// The list is taken from gfx942 validation sweeps run outside this repository (no
/// generator ships here): replace it from a new sweep rather than edit rows by hand. It
/// covers only the problems swept; a neighbouring shape on the same long-reduction path is
/// not refused (a rule-based gate on the reduction is a follow-up). An empty list refuses
/// nothing.
struct Entry
{
    const char* problem;
    const char* id;
};

inline const std::unordered_map<std::string, std::unordered_set<std::string>>& refused()
{
    static const auto s_table = [] {
        // The table is a generated list of string pairs.
        // NOLINTNEXTLINE(modernize-avoid-c-arrays)
        static const Entry s_entries[] = {
#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradNumericsRefusalIds.inc"
            {nullptr, nullptr}, // end (keeps an empty table well-formed)
        };
        std::unordered_map<std::string, std::unordered_set<std::string>> t;
        for(const auto& e : s_entries)
        {
            if(e.problem != nullptr)
            {
                t[e.problem].insert(e.id);
            }
        }
        return t;
    }();
    return s_table;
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

/// Drops the refused candidates of problem @p p from @p keep. This is a correctness
/// refusal, as on gfx950 (conv_wgrad_numerics_refusal::apply): when every kept candidate is
/// refused, none is kept, and another engine serves the problem.
inline void
    apply(const gfx942_conv_wgrad::Problem& p,
          const std::vector<const hipdnn_plugin_sdk::ingestor::KernelDefinition*>& candidates,
          std::vector<bool>& keep)
{
    const auto it = refused().find(problemKey(p));
    if(it != refused().end())
    {
        conv_cold_refusal::clearRefused(it->second, candidates, keep);
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad_numerics_refusal
