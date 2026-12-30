// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <nlohmann/json.hpp>

#include "IngestorIntegrationSupport.hpp"

/// @file IntegrationGpuConvAotCommon.hpp
/// What the forward and dgrad conv AOT GPU suites share: the kernel id a plan build logged,
/// the dtype token of a descriptor, the knob-refusal check, the shipped catalog of a
/// conv AOT bundle read from the product tree main() loads (HIPDNN_DESCRIPTOR_RUNTIME_DIR),
/// and the per-instance loop over its native NCHW instances.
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
    /// From a label-carried pack (<prefix>_<pack>_<dtype>.kdp.json) rather than the
    /// catalog's <prefix>_<dtype>_*.kdp.json shards: the graph tables count the shards only.
    bool pack = false;
    /// The pack's name, its descriptor file's between "<prefix>_" and ".kdp.json" with the
    /// "_<dtype>" suffix dropped ("nchw_flex", "label_rr"); empty for a catalog shard.
    std::string packName;
    /// The kernel's own layout field (NHWC or NCHW), the operands its pack serves.
    std::string layout;
    /// The rocKE instance id (instance_id), whose leading direction names the conv the
    /// kernel computes: "fwd-" in a dgrad pack is a forward kernel serving dgrad on a
    /// flipped filter.
    std::string label;
    /// The named launches of a multi-launch kernel ("conv+reduce"), sorted and joined by
    /// '+'; empty for a single-launch kernel.
    std::string launches;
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
    const auto catalogShard = [&](const std::string& name) {
        return name.rfind(prefix + "_fp16_", 0) == 0 || name.rfind(prefix + "_bf16_", 0) == 0;
    };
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
            metadata["__pack"] = !catalogShard(shard.filename().string());
            std::string launches;
            if(kernel.contains("sources") && kernel.at("sources").is_object())
            {
                // nlohmann's object iterates its keys sorted.
                for(const auto& launch : kernel.at("sources").items())
                {
                    launches += (launches.empty() ? "" : "+") + launch.key();
                }
            }
            metadata["__launches"] = launches;
            auto packName = shard.filename().string();
            packName = packName.substr(shardPrefix.size(),
                                       packName.size() - shardPrefix.size() - suffix.size());
            for(const std::string dtype : {"_fp16", "_bf16"})
            {
                if(packName.size() > dtype.size()
                   && packName.compare(packName.size() - dtype.size(), dtype.size(), dtype) == 0)
                {
                    packName.resize(packName.size() - dtype.size());
                }
            }
            metadata["__packName"] = catalogShard(shard.filename().string()) ? "" : packName;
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
        kernel.pack = metadata.at("__pack").get<bool>();
        kernel.packName = metadata.at("__packName").get<std::string>();
        kernel.layout = metadata.value("layout", std::string());
        kernel.label = metadata.value("instance_id", std::string());
        kernel.launches = metadata.at("__launches").get<std::string>();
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

/// The native NCHW instances (single-launch and split-C) of @p dtype in @p catalog.
inline std::vector<const CatalogKernel*> nativeNchwKernels(const ShippedCatalog& catalog,
                                                           DataType dtype)
{
    std::vector<const CatalogKernel*> natives;
    for(const auto& kernel : catalog.kernels)
    {
        if(kernel.dtype == dtypeToken(dtype)
           && kernel.name.find("_nchw_native_") != std::string::npos)
        {
            natives.push_back(&kernel);
        }
    }
    return natives;
}

/// The NCHW-output instances of @p dtype in @p catalog: implicit-GEMM kernels whose label
/// carries an "-onchw<width>" token (conv_nchw::labelOutNchw) and which store the graph's
/// NCHW output (forward Y, dgrad dX) themselves, so that operand takes no NHWC copy.
inline std::vector<const CatalogKernel*> outNchwKernels(const ShippedCatalog& catalog,
                                                        DataType dtype)
{
    std::vector<const CatalogKernel*> kernels;
    for(const auto& kernel : catalog.kernels)
    {
        if(kernel.dtype == dtypeToken(dtype) && kernel.label.find("-onchw") != std::string::npos)
        {
            kernels.push_back(&kernel);
        }
    }
    return kernels;
}

/// Whether a native instance pinned on a graph may refuse it: no engine serves the graph,
/// the plugin does not offer the engine for it, or none of the engine's candidates carries
/// the pinned knob values. Any other build error is a failure.
inline bool nativePinRefusalExpected(const std::string& error, const LogRecorderBase& recorder)
{
    return knobsUnsatisfiable(error, recorder)
           || error.find("No engine configurations available") != std::string::npos
           || error.find("did not offer") != std::string::npos;
}

/// One graph a native NCHW instance is tried on: its channel class and the width the caller
/// sizes from (the forward input's, the dgrad output's), with its operands' storage.
struct NativeNchwGraph
{
    int64_t c = 0;
    int64_t k = 0;
    int64_t groups = 1;
    int64_t width = 0;
    NchwOperands storage{};
};

/// The forward and dgrad per-instance native NCHW checks: each of @p natives is pinned by
/// its knobs on graphs of @p channels (C, K, groups) that its baked channels per group
/// admit, at widths 32 and 30, with W stored KCYX and then KYXC, until one serves it.
/// @p build(kernel, graph) builds that graph pinned to the kernel: std::nullopt when the
/// geometry has no such graph, else the build error, empty on success. On success the
/// engine must have selected exactly that instance, and @p run(seed) executes the graph
/// last built and checks it against the reference. Every instance must serve at least
/// once. @p recorder is the plan builds' log capture; @p tag labels the summary line.
template <typename Build, typename Run>
inline void everyNativeNchwInstanceServes(const std::vector<const CatalogKernel*>& natives,
                                          const std::vector<std::array<int64_t, 3>>& channels,
                                          LogRecorderBase& recorder,
                                          const std::string& tag,
                                          Build&& build,
                                          Run&& run)
{
    const std::array<int64_t, 2> widths{32, 30};
    const std::array<NchwOperands, 2> storages{
        {NchwOperands{true, true, true}, NchwOperands{true, false, true}}};
    std::vector<std::string> never;
    size_t served = 0;
    unsigned int seed = 131;
    for(const auto* kernel : natives)
    {
        SCOPED_TRACE(kernel->name);
        bool ran = false;
        for(size_t i = 0; i < channels.size() * widths.size() * storages.size() && !ran; ++i)
        {
            const auto& [c, k, groups] = channels[i / (widths.size() * storages.size())];
            // A kernel that bakes its channels per group serves no other: pinned there, its
            // knobs would select a sibling of other baked channels.
            if((kernel->cpg != 0 && kernel->cpg != c / groups)
               || (kernel->kpg != 0 && kernel->kpg != k / groups))
            {
                continue;
            }
            const NativeNchwGraph graph{c,
                                        k,
                                        groups,
                                        widths[(i / storages.size()) % widths.size()],
                                        storages[i % storages.size()]};
            recorder.clearLogs();
            const std::optional<std::string> error = build(*kernel, graph);
            if(::testing::Test::HasFatalFailure())
            {
                return;
            }
            if(!error)
            {
                continue;
            }
            if(!error->empty())
            {
                if(!nativePinRefusalExpected(*error, recorder))
                {
                    ADD_FAILURE() << *error << "\n" << recorder.getRecordedLogsAsString();
                }
                continue;
            }
            ASSERT_EQ(selectedKernel(recorder), kernel->id) << recorder.getRecordedLogsAsString();
            ASSERT_NO_FATAL_FAILURE(run(seed++));
            ran = true;
            ++served;
        }
        if(!ran)
        {
            never.push_back(kernel->name);
        }
    }
    std::string unserved;
    for(const auto& name : never)
    {
        unserved += "\n  " + name;
    }
    EXPECT_TRUE(never.empty()) << never.size() << " native instance(s) never served:" << unserved;
    std::cout << tag << served << " of " << natives.size()
              << " native NCHW instances checked against the CPU reference\n";
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration::conv_aot_common
