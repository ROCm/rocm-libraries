// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWinogradGeometry.hpp"

/// @file ConvWinogradLaunch.hpp
/// Loading and launching a Winograd instance's plan (ConvWinogradGeometry.hpp) in the conv
/// AOT engines: one code object per launch of the kernel's sources, each step's arguments
/// bound to the conv's X / W / Y (the graph's tensors or their NHWC copies) and to the
/// U / V / M / e regions at the start of the workspace.
namespace hip_kernel_provider::kernel_ingestor_engine::conv_wino
{

/// The kernel ABI of a launch: pointers (global_buffer, 8 bytes) then i32s (by_value).
inline std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>
    kernelSignature(const std::vector<std::pair<std::string, bool>>& names)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument> signature;
    uint32_t offset = 0;
    for(const auto& [name, pointer] : names)
    {
        const auto size = pointer ? static_cast<uint32_t>(sizeof(void*))
                                  : static_cast<uint32_t>(sizeof(int32_t));
        offset = (offset + size - 1) / size * size;
        signature.push_back({pointer ? "global_buffer" : "by_value", size, offset, name});
        offset += size;
    }
    return signature;
}

inline std::vector<std::pair<std::string, bool>> launchSignature(const Instance& in,
                                                                 const std::string& launch)
{
    if(launch == "k1")
    {
        return transformSignature(in.k1);
    }
    if(launch == "k2a")
    {
        return transformSignature(*in.k2a);
    }
    if(launch == "k2")
    {
        return transformSignature(in.k2);
    }
    if(launch == "k3")
    {
        return k3Signature();
    }
    return transformSignature(in.k4);
}

/// A loaded plan: the code of each launch, by launch name.
struct PreparedPlan
{
    Plan plan;
    std::map<std::string, IngestorKernelCode> codes;
};

/// Loads every launch of @p kernel's sources that @p plan runs (each launch's grid is the
/// same in every chunk, so one code object per launch serves all its steps).
inline PreparedPlan prepare(const compilation::KpackKernelLoader& loader,
                            const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                            const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                            const Instance& in,
                            const Plan& plan)
{
    PreparedPlan prepared{plan, {}};
    for(const auto& step : plan.steps)
    {
        if(prepared.codes.count(step.launch) != 0)
        {
            continue;
        }
        auto code = buildIngestorKernelCode(loader,
                                            context,
                                            launchKernelDefinition(kernel, step.launch),
                                            kernelSignature(launchSignature(in, step.launch)));
        code.setBlockSize(static_cast<unsigned int>(step.block), 1, 1);
        code.setGridSize(static_cast<unsigned int>(step.grid[0]),
                         static_cast<unsigned int>(step.grid[1]),
                         static_cast<unsigned int>(step.grid[2]));
        code.setSharedMemBytes(0);
        prepared.codes.emplace(step.launch, std::move(code));
    }
    return prepared;
}

/// Runs @p prepared on @p stream: @p x / @p w / @p y the conv's NHWC (or, for an nchw K2,
/// NCHW X) operands, @p workspace holding U / V / M / e at the plan's offsets.
inline void launch(const PreparedPlan& prepared,
                   hipStream_t stream,
                   void* x,
                   void* w,
                   void* y,
                   void* workspace)
{
    auto* ws = static_cast<char*>(workspace);
    const auto& plan = prepared.plan;
    for(const auto& step : plan.steps)
    {
        std::vector<void*> pointers;
        std::vector<int32_t> values;
        pointers.reserve(step.args.size());
        values.reserve(step.args.size());
        for(const auto& arg : step.args)
        {
            if(!arg.pointer)
            {
                values.push_back(arg.value);
                continue;
            }
            char* base = nullptr;
            switch(arg.buf)
            {
            case Buf::X:
                base = static_cast<char*>(x);
                break;
            case Buf::W:
                base = static_cast<char*>(w);
                break;
            case Buf::Y:
                base = static_cast<char*>(y);
                break;
            case Buf::U:
                base = ws + plan.workspace[0].first;
                break;
            case Buf::V:
                base = ws + plan.workspace[1].first;
                break;
            case Buf::M:
                base = ws + plan.workspace[2].first;
                break;
            case Buf::E:
            default:
                base = ws + plan.workspace[3].first;
                break;
            }
            pointers.push_back(base + arg.offset);
        }
        std::vector<void*> params;
        params.reserve(step.args.size());
        size_t p = 0;
        size_t v = 0;
        for(const auto& arg : step.args)
        {
            params.push_back(arg.pointer ? static_cast<void*>(&pointers[p++])
                                         : static_cast<void*>(&values[v++]));
        }
        const auto it = prepared.codes.find(step.launch);
        if(it == prepared.codes.end())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "Winograd plan launch " + step.launch + " was not loaded");
        }
        it->second.kernelForStream(stream).launchWithParams(stream, params.data());
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_wino
