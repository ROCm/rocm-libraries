// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file JitkcConvDepthwiseTestSupport.hpp
 * @brief What the jitkc depthwise engine tests share: the engines' symbols, the UKDs of a
 *        descriptor's shipped catalog read from the jitkc source tree (each hipdnn.catalog entry's
 *        product; an unnamed enum knob over its domain, any other unnamed knob at 0, as the
 *        descriptors pin unused knobs), and depthwise graph shapes.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test
{

using jitkc_conv::ConvDirection;
using jitkc_conv_test::ConvShape;

/// The engine `jitkc:<name>` by the symbols its descriptor names.
inline PackSymbols packOf(const std::string& name)
{
    // The views must outlive every PackSymbols: one stable string per name and symbol.
    static std::vector<std::unique_ptr<std::string>> s_storage;
    const auto keep = [](std::string s) -> std::string_view {
        s_storage.push_back(std::make_unique<std::string>(std::move(s)));
        return *s_storage.back();
    };
    return {keep("jitkc:" + name),
            keep("jitkc." + name + ".graph_match"),
            "",
            keep("jitkc." + name + ".kernel_match"),
            keep("jitkc." + name + ".score"),
            keep("jitkc." + name + ".dispatch"),
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// The descriptor directory of `name` in the jitkc source tree; empty when this binary runs
/// without the tree beside it.
inline std::filesystem::path descriptorDirectory(const std::string& name)
{
#ifdef HKP_JITKC_ENGINES_DIR
    std::filesystem::path directory
        = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "depthwise" / "kernels" / name;
    if(std::filesystem::is_regular_file(directory / (name + ".jitkcd.json")))
    {
        return directory;
    }
#endif
    (void)name;
    return {};
}

/// A `jitkc` UKD of descriptor `name` with knob vector @p knobs (its metadata).
inline hipdnn_plugin_sdk::ingestor::KernelDefinition kernelOf(const std::string& name,
                                                              const nlohmann::json& knobs)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = name + "." + knobs.dump();
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    for(auto it = knobs.begin(); it != knobs.end(); ++it)
    {
        if(it.value().is_string())
        {
            kernel.metadata[it.key()] = it.value().get<std::string>();
        }
        else
        {
            kernel.metadata[it.key()] = it.value().get<int64_t>();
        }
    }
    kernel.originDirectory = descriptorDirectory(name);
    kernel.treeRoot = kernel.originDirectory.parent_path();
    // The descriptor's auxiliary kernels by name, as `jitkc hipdnn` writes them into every UKD
    // (here at their source-tree paths, relative to the UKD's directory).
    if(!kernel.originDirectory.empty())
    {
        std::ifstream file(kernel.originDirectory / kernel.source.sourceFile);
        const nlohmann::json descriptor = nlohmann::json::parse(file, nullptr, false);
        if(descriptor.is_object() && descriptor.contains("hipdnn")
           && descriptor.at("hipdnn").contains("auxiliaries"))
        {
            nlohmann::json paths = nlohmann::json::object();
            for(const auto& path : descriptor.at("hipdnn").at("auxiliaries"))
            {
                std::string stem = std::filesystem::path(path.get<std::string>()).filename();
                stem = stem.substr(0, stem.find(".jitkcd.json"));
                paths[stem] = path;
            }
            kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = paths.dump();
        }
    }
    return kernel;
}

/// The knob vectors of descriptor `name`'s hipdnn.catalog (before the constraints; a vector a
/// device's constraints reject is declined by the kernel matcher like any other). Empty without
/// the source tree.
inline std::vector<nlohmann::json> catalogVectors(const std::string& name)
{
    const auto directory = descriptorDirectory(name);
    if(directory.empty())
    {
        return {};
    }
    std::ifstream file(directory / (name + ".jitkcd.json"));
    const nlohmann::json descriptor = nlohmann::json::parse(file);
    std::vector<nlohmann::json> out;
    for(const auto& entry : descriptor.at("hipdnn").at("catalog"))
    {
        std::vector<std::vector<std::pair<std::string, nlohmann::json>>> axes;
        for(const auto& knob : descriptor.at("knobs"))
        {
            const std::string n = knob.at("name");
            std::vector<std::pair<std::string, nlohmann::json>> values;
            if(entry.contains(n))
            {
                const auto& v = entry.at(n);
                for(const auto& e : v.is_array() ? v : nlohmann::json::array({v}))
                {
                    values.emplace_back(n, e);
                }
            }
            else if(knob.value("type", "int") == "enum")
            {
                for(const auto& e : knob.at("values"))
                {
                    values.emplace_back(n, e);
                }
            }
            else
            {
                values.emplace_back(n, 0);
            }
            axes.push_back(values);
        }
        std::vector<size_t> index(axes.size(), 0);
        for(bool more = true; more;)
        {
            nlohmann::json vector = nlohmann::json::object();
            for(size_t i = 0; i < axes.size(); ++i)
            {
                vector[axes[i][index[i]].first] = axes[i][index[i]].second;
            }
            if(std::find(out.begin(), out.end(), vector) == out.end())
            {
                out.push_back(vector);
            }
            more = false;
            for(size_t i = 0; i < axes.size() && !more; ++i)
            {
                if(++index[i] < axes[i].size())
                {
                    more = true;
                }
                else
                {
                    index[i] = 0;
                }
            }
        }
    }
    return out;
}

/// A depthwise shape: groups = C = K, packed in one layout.
inline ConvShape depthwiseShape(int64_t n,
                                int64_t c,
                                std::vector<int64_t> input,
                                std::vector<int64_t> filter,
                                std::vector<int64_t> pre,
                                std::vector<int64_t> post,
                                std::vector<int64_t> stride,
                                std::vector<int64_t> dilation,
                                bool channelsLast)
{
    ConvShape shape;
    shape.n = n;
    shape.c = c;
    shape.k = c;
    shape.groups = c;
    shape.input = std::move(input);
    shape.filter = std::move(filter);
    shape.prePadding = std::move(pre);
    shape.postPadding = std::move(post);
    shape.stride = std::move(stride);
    shape.dilation = std::move(dilation);
    shape.channelsLast = channelsLast;
    return shape;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
