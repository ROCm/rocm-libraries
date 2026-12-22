// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <nlohmann/json.hpp>

#include "IngestorIntegrationSupport.hpp"

/// @file IntegrationGpuConvAotCommon.hpp
/// What the forward and dgrad conv AOT GPU suites share: the kernel id a plan build logged,
/// the dtype token of a descriptor, the knob-refusal check, and the shipped catalog of a
/// conv AOT bundle read from the product tree main() loads (HIPDNN_DESCRIPTOR_RUNTIME_DIR).
namespace hip_kernel_provider::kernel_ingestor_engine::integration::conv_aot_common
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_test_sdk::utilities;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

inline constexpr const char* KERNEL_FAMILY_KNOB = "kernel_family";
inline constexpr const char* DIRECT_VARIANT_KNOB = "direct_variant";
inline constexpr int64_t IMPLICIT_GEMM_FAMILY = 0;
inline constexpr int64_t DIRECT_FAMILY = 1;
inline constexpr int64_t HELPER_FAMILY = 2;

/// Whether a plan build failed because no candidate carries the requested knob values: the
/// frontend checks each value against the values the engine advertises for the graph, and
/// the engine checks the combination.
inline bool knobsUnsatisfiable(const std::string& error, const LogRecorderBase& recorder)
{
    for(const auto* marker :
        {"no kernel satisfying the requested knob setting", "is not in the list of valid values"})
    {
        if(error.find(marker) != std::string::npos || recorder.hasLogContaining(marker))
        {
            return true;
        }
    }
    return false;
}

inline std::string dtypeToken(DataType dtype)
{
    return dtype == DataType::HALF ? "fp16" : "bf16";
}

/// The kernel id following @p marker (one of detail::KERNEL_SELECTION_LOG_MARKERS) in the
/// last log that carries it, or empty.
inline std::string loggedKernel(const LogRecorderBase& recorder, std::string_view marker)
{
    std::string kernel;
    for(const auto& log : recorder.getRecordedLogs())
    {
        const auto at = log.message.find(marker);
        if(at != std::string::npos)
        {
            kernel = log.message.substr(at + marker.size(), detail::KERNEL_ID_LENGTH);
        }
    }
    return kernel;
}

inline std::string selectedKernel(const LogRecorderBase& recorder)
{
    return loggedKernel(recorder, detail::SELECTED_KERNEL_LOG);
}

inline std::string servedKernel(const LogRecorderBase& recorder)
{
    return loggedKernel(recorder, detail::KERNEL_SELECTION_LOG_MARKERS[1]);
}

inline std::string canonicalUuid(const std::string& text)
{
    return ingestor::toString(hipdnn_flatbuffers_sdk::utilities::parseUuid(text));
}

// ---- The shipped catalog, read from the product tree main() loads ----

/// One kernel of a shipped conv AOT bundle (forward or dgrad): what the test needs to pin it and to know which
/// graphs it could serve.
struct CatalogKernel
{
    std::string id;
    std::string name;
    std::string dtype;
    int64_t family = 0;
    std::string variant;
    int64_t filterH = 0;
    int64_t filterW = 0;
    int64_t strideH = 0;
    int64_t strideW = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationH = 0;
    int64_t dilationW = 0;
    int64_t cpg = 0;
    int64_t kpg = 0;
    /// Every UED knob, at the kernel's value (an ordinal for a string field).
    std::vector<KnobSetting> knobs;

    /// Whether the kernel's pinned build-time capability is the graph's. A direct kernel
    /// bakes its whole geometry (0 channel counts are runtime); an implicit GEMM kernel at
    /// most its filter and stride (0 is runtime), and the engine judges the rest. Kernels
    /// that differ only in baked geometry share every knob, so pinning one on a graph it
    /// cannot serve would select its sibling.
    template <typename Problem>
    bool capabilityAdmits(const Problem& problem) const
    {
        if(family == IMPLICIT_GEMM_FAMILY)
        {
            const auto admits
                = [](int64_t baked, int64_t actual) { return baked == 0 || baked == actual; };
            return admits(filterH, problem.y) && admits(filterW, problem.x)
                   && admits(strideH, problem.strideH) && admits(strideW, problem.strideW);
        }
        const bool geometry = filterH == problem.y && filterW == problem.x
                              && strideH == problem.strideH && strideW == problem.strideW
                              && padH == problem.padH && padW == problem.padW
                              && dilationH == problem.dilationH && dilationW == problem.dilationW;
        return geometry && (cpg == 0 || cpg == problem.cpg()) && (kpg == 0 || kpg == problem.kpg());
    }
};

struct ShippedCatalog
{
    std::filesystem::path directory;
    std::vector<CatalogKernel> kernels;
    /// The ordinal of every value of each non-integer KMD field, as the engine numbers
    /// them: the sorted distinct values over the engine's whole catalog, defaults applied.
    std::map<std::string, std::map<std::string, int64_t>> ordinals;

    std::optional<int64_t> ordinal(const std::string& field, const std::string& value) const
    {
        const auto domain = ordinals.find(field);
        if(domain == ordinals.end())
        {
            return std::nullopt;
        }
        const auto found = domain->second.find(value);
        return found == domain->second.end() ? std::nullopt : std::optional{found->second};
    }

    const CatalogKernel* find(const std::string& id) const
    {
        const auto found = std::find_if(
            kernels.begin(), kernels.end(), [&](const auto& kernel) { return kernel.id == id; });
        return found == kernels.end() ? nullptr : &*found;
    }
};

inline nlohmann::json readJson(const std::filesystem::path& path)
{
    std::ifstream stream(path);
    return nlohmann::json::parse(stream);
}

/// The shipped bundle whose descriptors are named @p prefix (its slug), under
/// HIPDNN_DESCRIPTOR_RUNTIME_DIR. Empty when it is not there.
inline ShippedCatalog readShippedCatalog(const std::string& prefix)
{
    ShippedCatalog catalog;
    const std::filesystem::path root
        = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR");
    std::error_code error;
    if(root.empty() || !std::filesystem::is_directory(root, error))
    {
        return catalog;
    }
    const std::string kmdName = prefix + ".kmd.json";
    for(auto it = std::filesystem::recursive_directory_iterator(root, error);
        !error && it != std::filesystem::recursive_directory_iterator();
        it.increment(error))
    {
        if(it->path().filename() == kmdName)
        {
            catalog.directory = it->path().parent_path();
            break;
        }
    }
    if(catalog.directory.empty())
    {
        return catalog;
    }

    const auto kmd = readJson(catalog.directory / kmdName);
    const auto ued = readJson(catalog.directory / (prefix + ".ued.json"));
    std::vector<std::pair<std::string, nlohmann::json>> fields;
    for(const auto& field : kmd.at("fields"))
    {
        fields.emplace_back(field.at("name").get<std::string>(),
                            field.contains("default_value") ? field.at("default_value")
                                                            : nlohmann::json());
    }

    // Every kernel's metadata with the KMD defaults filled in, in a fixed order.
    std::vector<std::pair<std::string, nlohmann::json>> documents;
    const std::string shardPrefix = prefix + "_";
    const std::string suffix = ".kdp.json";
    std::vector<std::filesystem::path> shards;
    // Recursive: the kdp.json shards live under the bundle's artifacts/ (DVC-pulled), not
    // directly beside the kmd.json.
    for(const auto& file : std::filesystem::recursive_directory_iterator(catalog.directory, error))
    {
        const auto name = file.path().filename().string();
        if(name.size() > shardPrefix.size() + suffix.size() && name.rfind(shardPrefix, 0) == 0
           && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
        {
            shards.push_back(file.path());
        }
    }
    std::sort(shards.begin(), shards.end());
    for(const auto& shard : shards)
    {
        // Held by name: a range over a member of a temporary would dangle.
        const auto document = readJson(shard);
        for(const auto& kernel : document.at("kernelDescriptors"))
        {
            auto metadata = kernel.at("metadata");
            for(const auto& [field, defaultValue] : fields)
            {
                if(!metadata.contains(field) && !defaultValue.is_null())
                {
                    metadata[field] = defaultValue;
                }
            }
            metadata["__id"] = kernel.at("id");
            metadata["__name"] = kernel.at("name");
            documents.emplace_back(kernel.at("id").get<std::string>(), std::move(metadata));
        }
    }

    for(const auto& [field, unused] : fields)
    {
        std::set<std::string> values;
        for(const auto& [id, metadata] : documents)
        {
            if(metadata.contains(field) && metadata.at(field).is_string())
            {
                values.insert(metadata.at(field).get<std::string>());
            }
        }
        int64_t index = 0;
        for(const auto& value : values)
        {
            catalog.ordinals[field][value] = index++;
        }
    }

    for(const auto& [id, metadata] : documents)
    {
        CatalogKernel kernel;
        kernel.id = canonicalUuid(id);
        kernel.name = metadata.at("__name").get<std::string>();
        kernel.dtype = metadata.at("dtype").get<std::string>();
        kernel.family = metadata.at("kernel_family").get<int64_t>();
        kernel.variant = metadata.at("direct_variant").get<std::string>();
        kernel.filterH = metadata.at("filter_h").get<int64_t>();
        kernel.filterW = metadata.at("filter_w").get<int64_t>();
        kernel.strideH = metadata.at("stride_h").get<int64_t>();
        kernel.strideW = metadata.at("stride_w").get<int64_t>();
        kernel.padH = metadata.at("pad_h").get<int64_t>();
        kernel.padW = metadata.at("pad_w").get<int64_t>();
        kernel.dilationH = metadata.at("dilation_h").get<int64_t>();
        kernel.dilationW = metadata.at("dilation_w").get<int64_t>();
        kernel.cpg = metadata.at("cpg").get<int64_t>();
        kernel.kpg = metadata.at("kpg").get<int64_t>();
        for(const auto& knob : ued.at("knobs"))
        {
            const auto name = knob.get<std::string>();
            const auto& value = metadata.at(name);
            if(value.is_string())
            {
                kernel.knobs.emplace_back(name,
                                          catalog.ordinals.at(name).at(value.get<std::string>()));
            }
            else
            {
                kernel.knobs.emplace_back(name, value.get<int64_t>());
            }
        }
        catalog.kernels.push_back(std::move(kernel));
    }
    return catalog;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration::conv_aot_common
