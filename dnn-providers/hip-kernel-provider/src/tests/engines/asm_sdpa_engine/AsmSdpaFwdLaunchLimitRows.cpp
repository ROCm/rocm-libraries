// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Kept apart from AsmSdpaConfigHelpers.cpp, which the integration test binary also
// compiles: that binary links only the SDKs, not the engine, so it cannot resolve
// fwdConfigBlockDimX. Unlike AsmSdpaConfigHelpers.cpp, this file builds when hipDNN has
// SDPA off, because TestAsmKpackLoading, which builds either way, reads these rows.

#include "../../../engines/asm_sdpa_engine/asm/AsmKernelPath.hpp"
#include "../../../engines/asm_sdpa_engine/plans/SdpaFwdPlanBuilder.hpp"
#include "AsmSdpaConfigHelpers.hpp"
#include "AsmSdpaTestSupport.hpp"

namespace asm_sdpa_engine
{

std::vector<std::string> getFwdKernelTocKeys(const fmha_v3_fwdConfig& config,
                                             const std::string& arch)
{
    std::vector<std::string> tocKeys{asm_kernels::getFwdKernelTocKey(config.co_name, arch, false)};
    if(arch == "gfx942")
    {
        tocKeys.push_back(asm_kernels::getFwdKernelTocKey(config.co_name, arch, true));
    }
    return tocKeys;
}

std::vector<AsmKernelTocEntry> getFwdKernelTocEntries(const std::string& arch)
{
    std::vector<AsmKernelTocEntry> entries;
    for(const auto& [key, config] : cfg_fmha_fwd)
    {
        if(config.arch != arch)
        {
            continue;
        }
        for(auto& tocKey : getFwdKernelTocKeys(config, arch))
        {
            entries.push_back({std::move(tocKey), config.knl_name});
        }
    }
    return entries;
}

std::vector<AsmFwdLaunchLimitRow> getFwdLaunchLimitRows(const std::string& arch)
{
    std::vector<AsmFwdLaunchLimitRow> rows;
    for(const auto& [key, config] : cfg_fmha_fwd)
    {
        if(config.arch != arch)
        {
            continue;
        }
        rows.push_back({config.knl_name,
                        getFwdKernelTocKeys(config, arch),
                        config.max_flat_workgroup_size,
                        fwdConfigBlockDimX(config)});
    }
    return rows;
}

} // namespace asm_sdpa_engine
