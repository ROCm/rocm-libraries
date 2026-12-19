// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file JitkcConvStemTestSupport.hpp
 * @brief What the STEM lane's engine tests share (jitkc:conv_smallc_{fwd,bwd}, jitkc:conv_stem_bwd):
 *        their packs by the symbols the descriptors name, and `jitkc` UKDs of the source tree's
 *        descriptors with a knob vector and the auxiliary kernel the generated KDP names.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test
{

/// The pack of the engine whose descriptor is @p name ("conv_smallc_fwd").
inline PackSymbols packOf(const std::string& name)
{
    // The views must outlive the call: one interned set of strings per name.
    static std::map<std::string, std::vector<std::string>> s_strings;
    auto& strings = s_strings[name];
    if(strings.empty())
    {
        strings = {"jitkc:" + name,
                   "jitkc." + name + ".graph_match",
                   "jitkc." + name + ".kernel_match",
                   "jitkc." + name + ".score",
                   "jitkc." + name + ".dispatch"};
    }
    return {strings[0],
            strings[1],
            "",
            strings[2],
            strings[3],
            strings[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// The engine family whose kernels/ holds descriptor @p name: smallc for conv_smallc_*, else
/// stem_bwd (conv_stem_bwd and its transform).
inline std::string familyOf(const std::string& name)
{
    return name.rfind("conv_smallc_", 0) == 0 ? "smallc" : "stem_bwd";
}

/// The directory of descriptor @p name in the jitkc source tree; empty without the tree.
inline std::filesystem::path descriptorDirectory(const std::string& name)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / familyOf(name)
                           / "kernels" / name;
    if(std::filesystem::is_regular_file(directory / (name + ".jitkcd.json")))
    {
        return directory;
    }
#endif
    (void)name;
    return {};
}

using Knob = std::variant<int64_t, std::string>;

/// A `jitkc` UKD of descriptor @p name with knob vector @p knobs, naming its auxiliary kernel
/// @p auxiliary (a sibling descriptor directory) as the generated KDP does.
inline hipdnn_plugin_sdk::ingestor::KernelDefinition
    stemKernel(const std::string& name,
               const std::vector<std::pair<std::string, Knob>>& knobs,
               const std::string& auxiliary)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = name;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    for(const auto& [knob, value] : knobs)
    {
        kernel.name += "." + knob + "=";
        if(const auto* text = std::get_if<std::string>(&value))
        {
            kernel.metadata[knob] = *text;
            kernel.name += *text;
        }
        else
        {
            kernel.metadata[knob] = std::get<int64_t>(value);
            kernel.name += std::to_string(std::get<int64_t>(value));
        }
    }
    kernel.metadata[jitkc_conv::AUXILIARIES_FIELD]
        = "{\"" + auxiliary + "\":\"../" + auxiliary + "/" + auxiliary + ".jitkcd.json\"}";
    kernel.originDirectory = descriptorDirectory(name);
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

/// Properties of a device of target @p arch (the kernel matcher evaluates the descriptor for it).
inline hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOfArch(const std::string& arch)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = 64;
    properties.warpSize = arch.rfind("gfx9", 0) == 0 ? 64 : 32;
    return properties;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
