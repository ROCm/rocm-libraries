// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file JitkcConvGroupTestSupport.hpp
 * @brief The jitkc:conv_group engines' symbols and `jitkc` UKDs of their descriptors in the jitkc
 *        source tree, for the host and device tests (TestJitkcConvGroup, TestGpuJitkcConvGroup).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_group_test
{

/// The engine of @p name ("conv_group_fwd", "conv_group_bwd_tf32", ...), by its descriptor's
/// symbols.
inline PackSymbols groupPack(const std::string& name)
{
    static std::map<std::string, std::vector<std::string>> s_symbols;
    auto& sym = s_symbols[name];
    if(sym.empty())
    {
        sym = {"jitkc:" + name,
               "jitkc." + name + ".graph_match",
               "jitkc." + name + ".kernel_match",
               "jitkc." + name + ".score",
               "jitkc." + name + ".dispatch"};
    }
    return {sym[0],
            sym[1],
            "",
            sym[2],
            sym[3],
            sym[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// The conv_group directory of the jitkc source tree, or empty when this binary runs without it.
inline std::filesystem::path groupDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                      / "group" / "kernels" / "conv_group";
    if(std::filesystem::is_regular_file(directory / "conv_group_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

using Knobs = std::vector<std::pair<std::string, hipdnn_plugin_sdk::ingestor::MetadataValue>>;

/// A `jitkc` UKD of descriptor @p name with knob vector @p knobs (the UKD metadata), naming the
/// engine's auxiliary kernels as `jitkc hipdnn` does (paths in the source tree; every K4 engine's set).
inline hipdnn_plugin_sdk::ingestor::KernelDefinition groupKernel(const std::string& name,
                                                                 const Knobs& knobs)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = name;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    for(const auto& [k, v] : knobs)
    {
        kernel.metadata[k] = v;
        kernel.name += "." + k;
    }
    kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = std::string(
        R"({"conv_copy_strided":)"
        R"("../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json",)"
        R"("conv_group_expand":"conv_group_expand.jitkcd.json",)"
        R"("conv_split_reduce":)"
        R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json",)"
        R"("conv_tf32_split":"../../../common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json",)"
        R"("conv_transpose":"../../../common/kernels/conv_transpose/conv_transpose.jitkcd.json"})");
    // conv_group_wrw and conv_group_wrw_tf32 have their own directory beside conv_group.
    kernel.originDirectory = name.rfind("conv_group_wrw", 0) == 0 && !groupDirectory().empty()
                                 ? groupDirectory().parent_path() / "conv_group_wrw"
                                 : groupDirectory();
    kernel.treeRoot = jitkc_conv_tree_test::convTreeRoot(kernel.originDirectory);
    return kernel;
}

/// The knob vector of a config: the tile knobs plus the case's dtype and filter / stride classes.
struct GroupConfig
{
    std::string form = "halo";
    int64_t th = 4, wp = 2, cb = 2, cf = 0, pf = 0, nbi = 0, nbo = 0, rs = 0, cg = 0, oc = 0,
            px = 0;
};

inline Knobs groupKnobs(const std::string& dir,
                        const std::string& dtype,
                        const GroupConfig& c,
                        int64_t t,
                        int64_t stride,
                        int64_t dstride,
                        bool tf32)
{
    Knobs k{{"dir", dir},
            {"dtype", dtype},
            {"form", c.form},
            {"t", t},
            {"r", int64_t{3}},
            {"s", int64_t{3}},
            {"stride", stride},
            {"th", c.th},
            {"wp", c.wp},
            {"cb", c.cb},
            {"cf", c.cf},
            {"nbi", c.nbi},
            {"nbo", c.nbo},
            {"rs", c.rs},
            {"cg", c.cg},
            {"oc", c.oc},
            {"px", c.px}};
    if(dir == "bwd")
    {
        k.emplace_back("dstride", dstride);
        k.emplace_back("pf", c.pf);
    }
    if(tf32)
    {
        k.emplace_back("math", int64_t{1});
    }
    return k;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_group_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
