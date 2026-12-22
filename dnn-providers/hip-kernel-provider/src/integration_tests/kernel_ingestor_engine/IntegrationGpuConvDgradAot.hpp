// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PathSanitizer.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/ConvolutionDgradAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/ingestor/WinnerCacheFile.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScopedTestCacheDir.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>
#include <nlohmann/json.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvDgradAotGeometry.hpp"

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"
#include "ScopedPluginLogCapture.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"

/// @file IntegrationGpuConvDgradAot.hpp
/// The GPU suites of the dgrad AOT-instance engines (one per Target: gfx950, gfx942,
/// gfx1250), shared: a backward-data graph, the shipped catalog read from the product tree
/// main() loads, the CPU reference, and ConvDgradAotHarness, whose members are the suites'
/// test bodies. Each engine's file supplies its Traits -- the engine, its architecture, its
/// direct_variant families and its graphs, each with how many catalog instances of every
/// family serve it as conv_dgrad_aot_plan in
/// rocke/library/builders/common/convolution_backward_data.py counts them -- and
/// instantiates the suites.
///
/// The UED knobs make every per-graph candidate tuple unique, so pinning all of a kernel's
/// knobs selects exactly that kernel. The catalog suite pins every selectable instance of a
/// dtype on every graph whose capability it could serve, executes each one the engine
/// accepts with dX poisoned (NaN) beforehand, checks it against CpuReferenceGraphExecutor,
/// and requires every instance to have run at least once. The per-graph suite runs an
/// unbenchmarked plan (whole-catalog and per-family counts) and a benchmark under
/// HIPDNN_INGESTOR_SHORTLIST_LIMIT.
namespace hip_kernel_provider::kernel_ingestor_engine::integration::conv_dgrad_aot_test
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
inline constexpr size_t BENCHMARK_LIMIT = 64;
/// The NaN tail executeAndVerify places after dX: a kernel's store past dX's end lands in
/// it. Wider than any one workgroup's dX tile row.
inline constexpr size_t DX_GUARD_BYTES = static_cast<const size_t>(64 * 1024);
inline constexpr int64_t DY_UID = 1;
inline constexpr int64_t W_UID = 2;
inline constexpr int64_t DX_UID = 3;

using Names = std::vector<std::string>;

inline bool among(const Names& names, const std::string& name)
{
    return std::find(names.begin(), names.end(), name) != names.end();
}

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

struct DgradProblem
{
    int64_t n = 2;
    int64_t c = 32;
    int64_t k = 32;
    int64_t hi = 14;
    int64_t wi = 14;
    int64_t y = 3;
    int64_t x = 3;
    int64_t strideH = 1;
    int64_t strideW = 1;
    int64_t padH = 1;
    int64_t padW = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    // hipDNN carries no group attribute: groups = dX channels / W dims[1].
    int64_t groups = 1;

    int64_t cpg() const
    {
        return c / groups;
    }
    int64_t kpg() const
    {
        return k / groups;
    }
    int64_t ho() const
    {
        return (hi + 2 * padH - dilationH * (y - 1) - 1) / strideH + 1;
    }
    int64_t wo() const
    {
        return (wi + 2 * padW - dilationW * (x - 1) - 1) / strideW + 1;
    }
};

/// One graph and how many catalog instances of each direct_variant (its engine's
/// Traits::variants() order) serve it in each dtype.
struct DgradGraph
{
    std::string name;
    DgradProblem problem;
    std::vector<size_t> fp16;
    std::vector<size_t> bf16;

    const std::vector<size_t>& counts(DataType dtype) const
    {
        return dtype == DataType::HALF ? fp16 : bf16;
    }
};

struct DgradVariant
{
    std::string name;
    DataType dtype;
    /// Index into the engine's graphs; the catalog suite runs every graph and leaves it
    /// empty.
    std::optional<size_t> graph;
};

// gtest prints a parameter on failure; the name says everything about it.
// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
inline void PrintTo(const DgradVariant& variant, std::ostream* stream)
{
    *stream << variant.name;
}

inline std::string dtypeToken(DataType dtype)
{
    return dtype == DataType::HALF ? "fp16" : "bf16";
}

/// Every graph of @p graphs in each dtype, for the per-graph suite.
inline std::vector<DgradVariant> graphVariants(const std::vector<DgradGraph>& graphs)
{
    std::vector<DgradVariant> variants;
    for(size_t index = 0; index < graphs.size(); ++index)
    {
        for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
        {
            variants.push_back({graphs[index].name + dtypeSuffix(dtype), dtype, index});
        }
    }
    return variants;
}

/// The two dtypes, for the catalog suite.
inline std::vector<DgradVariant> dtypeVariants()
{
    return {DgradVariant{"Fp16", DataType::HALF, std::nullopt},
            DgradVariant{"Bf16", DataType::BFLOAT16, std::nullopt}};
}

/// @p alignment is each tensor's declared byte alignment; anything but 16 makes the graph
/// need graph schema 1.3.0. @p nchw marks the operands stored NCHW.
inline std::shared_ptr<Graph> buildDgradGraph(DataType dtype,
                                              const DgradProblem& problem,
                                              const std::string& name,
                                              int64_t alignment = 16,
                                              const NchwOperands& nchw = {})
{
    auto graph = std::make_shared<Graph>();
    graph->set_name(name)
        .set_io_data_type(dtype)
        .set_intermediate_data_type(dtype)
        .set_compute_data_type(DataType::FLOAT);

    const auto ho = problem.ho();
    const auto wo = problem.wo();
    // dY [N, K, Ho, Wo] stored NHWK (or NKHW).
    const auto dy = std::make_shared<TensorAttributes>();
    dy->set_uid(DY_UID)
        .set_name("DY")
        .set_dim({problem.n, problem.k, ho, wo})
        .set_stride(packedStrides({problem.n, problem.k, ho, wo}, nchw[0]))
        .set_data_type(dtype)
        .set_alignment(alignment);
    // W [K, C/groups, Y, X] stored KYXC (or KCYX) over the group's channels.
    const auto cpg = problem.cpg();
    const auto w = std::make_shared<TensorAttributes>();
    w->set_uid(W_UID)
        .set_name("W")
        .set_dim({problem.k, cpg, problem.y, problem.x})
        .set_stride(packedStrides({problem.k, cpg, problem.y, problem.x}, nchw[1]))
        .set_data_type(dtype)
        .set_alignment(alignment);

    ConvDgradAttributes attributes;
    attributes.set_name(name)
        .set_padding({problem.padH, problem.padW})
        .set_stride({problem.strideH, problem.strideW})
        .set_dilation({problem.dilationH, problem.dilationW});
    const auto dx = graph->conv_dgrad(dy, w, attributes);
    // dX [N, C, Hi, Wi] stored NHWC (or NCHW).
    dx->set_uid(DX_UID)
        .set_name("DX")
        .set_dim({problem.n, problem.c, problem.hi, problem.wi})
        .set_stride(packedStrides({problem.n, problem.c, problem.hi, problem.wi}, nchw[2]))
        .set_output(true)
        .set_data_type(dtype)
        .set_alignment(alignment);
    return graph;
}

inline KnobSetting benchmarkingKnob(bool enabled)
{
    return KnobSetting(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME, int64_t{enabled ? 1 : 0});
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

/// One kernel of a shipped dgrad bundle: what the test needs to pin it and to know which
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
    bool capabilityAdmits(const DgradProblem& problem) const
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

struct DgradCatalog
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
inline DgradCatalog readShippedCatalog(const std::string& prefix)
{
    DgradCatalog catalog;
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

/// dY and W randomized once, dX computed once on the host; the GPU side is reused by every
/// plan of the graph, with dX poisoned before each execution.
struct Reference
{
    std::unique_ptr<GraphTensorBundle> gpu;
    std::unique_ptr<GraphTensorBundle> cpu;
    std::vector<uint8_t> serialized;
};

enum class PinOutcome
{
    SERVED,
    REFUSED,
    FAILED
};

/// RAII: lowers the loaded provider's own batch-chunk byte limit so a small batch
/// exercises the chunked-launch device path (per-slice record tables, views into dY/dX),
/// which no test otherwise reaches -- the kernels' real 32-bit ABI limit needs a multi-GiB
/// image per batch element to trigger naturally.
///
/// Goes through the plugin's exported
/// hipdnnEnginePluginSetConvDgradAotBatchChunkByteLimitForTesting symbol
/// (setProviderDgradBatchChunkByteLimit; every dgrad engine shares the limit), not the
/// header's inline batchChunkByteLimitForTesting() directly: this TU and the loaded
/// provider .so are separate binaries, each with its own copy of that function-local
/// static, so setting this TU's copy would leave the provider's own limit at I32_MAX and
/// the chunk path untested.
class ScopedBatchChunkLimit
{
public:
    explicit ScopedBatchChunkLimit(int64_t limit)
    {
        // EXPECT_, not ASSERT_: gtest's ASSERT_* macros expand to a bare `return;`, which
        // a constructor (no return type, not even void) cannot contain.
        EXPECT_EQ(detail::setProviderDgradBatchChunkByteLimit(limit), "");
    }
    ~ScopedBatchChunkLimit()
    {
        // The documented production default (ConvDgradAotGeometry.hpp): production
        // code never touches the limit, so restoring it here is restoring the only value
        // any other test can observe.
        EXPECT_EQ(detail::setProviderDgradBatchChunkByteLimit(conv_dgrad_aot::I32_MAX), "");
    }
    ScopedBatchChunkLimit(const ScopedBatchChunkLimit&) = delete;
    ScopedBatchChunkLimit& operator=(const ScopedBatchChunkLimit&) = delete;
};

/// The direct_variant lists of the wave64 MFMA engines (gfx950, gfx942), whose Traits
/// derive from it: they package the same direct pipelines.
struct MfmaDgradVariants
{
    /// Every direct_variant a selectable kernel carries, "none" being implicit GEMM; the
    /// order of a DgradGraph's counts.
    static const Names& variants()
    {
        static const Names s_variants{"none",
                                      "depthwise_dgrad",
                                      "depthwise_dgrad_win",
                                      "grouped_dgrad_fused",
                                      "grouped_dgrad_4c",
                                      "grouped_dgrad_mfma",
                                      "dgrad_mfma_rtc"};
        return s_variants;
    }
    /// The single-kernel direct pipelines, which the fallback score ranks first.
    static const Names& singleKernelVariants()
    {
        static const Names s_variants{
            "depthwise_dgrad", "depthwise_dgrad_win", "grouped_dgrad_fused", "grouped_dgrad_4c"};
        return s_variants;
    }
    /// The MFMA pipelines, which launch weight transforms before their compute pass.
    static const Names& mfmaVariants()
    {
        static const Names s_variants{"grouped_dgrad_mfma", "dgrad_mfma_rtc"};
        return s_variants;
    }
};

/// The harness of one engine's suites. @p Traits supplies:
///   ENGINE_NAME, DESCRIPTOR_PREFIX (the bundle slug), ARCH, GRAPH_NAME, CACHE_TAG,
///   SELECTABLE_INSTANCES and HELPER_INSTANCES per dtype, variants() (every direct_variant
///   a selectable kernel carries, "none" first), singleKernelVariants() and mfmaVariants()
///   (the fallback score's tiers: single-kernel direct pipelines above the MFMA ones above
///   implicit GEMM; MfmaDgradVariants' for the wave64 MFMA engines), and graphs().
template <typename Traits>
class ConvDgradAotHarness
    : public test_utilities::IntegrationGraphVerificationHarness<float, DgradVariant>
{
protected:
    using Base = test_utilities::IntegrationGraphVerificationHarness<float, DgradVariant>;

    void SetUp() override
    {
        Base::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, _deviceId), hipSuccess);
        _arch = properties.gcnArchName;
        if(!hipdnn_plugin_sdk::archMatches(
               _arch, Traits::ARCH, hipdnn_plugin_sdk::ArchMatchMode::PREFIX))
        {
            GTEST_SKIP() << "The packaged convolution family requires " << Traits::ARCH;
        }
    }

    void TearDown() override
    {
        if(_workspace != nullptr)
        {
            EXPECT_EQ(hipFree(_workspace), hipSuccess);
            _workspace = nullptr;
        }
        Base::TearDown();
    }

    static int64_t engineId()
    {
        return hipdnn_data_sdk::utilities::engineNameToId(Traits::ENGINE_NAME);
    }

    /// The engine's shipped bundle, read once.
    static const DgradCatalog& shippedCatalog()
    {
        static const DgradCatalog s_catalog = readShippedCatalog(Traits::DESCRIPTOR_PREFIX);
        return s_catalog;
    }

    static const DgradGraph& graphOf(const DgradVariant& variant)
    {
        return Traits::graphs().at(variant.graph.value());
    }

    static std::shared_ptr<Graph> buildGraph(DataType dtype,
                                             const DgradProblem& problem,
                                             int64_t alignment = 16,
                                             const NchwOperands& nchw = {})
    {
        return buildDgradGraph(dtype, problem, Traits::GRAPH_NAME, alignment, nchw);
    }

    /// How many catalog instances of @p variant serve @p graph in @p dtype.
    static size_t count(const DgradGraph& graph, DataType dtype, const std::string& variant)
    {
        const auto& variants = Traits::variants();
        for(size_t i = 0; i < variants.size(); ++i)
        {
            if(variant == variants[i])
            {
                return graph.counts(dtype).at(i);
            }
        }
        return 0;
    }

    static size_t count(const DgradGraph& graph, DataType dtype, const Names& variants)
    {
        size_t total = 0;
        for(const auto& variant : variants)
        {
            total += count(graph, dtype, variant);
        }
        return total;
    }

    static size_t total(const DgradGraph& graph, DataType dtype)
    {
        return count(graph, dtype, Traits::variants());
    }

    /// Whether the cold-refusal table drops @p kernel on @p problem: it lists catalog
    /// instances the engine refuses on 3x3 stride-1 NHWC graphs (the suites' graphs are NHWC).
    static bool coldRefused(const CatalogKernel& kernel, const DgradProblem& problem)
    {
        return problem.y == 3 && problem.x == 3 && problem.strideH == 1 && problem.strideW == 1
               && problem.dilationH == 1 && problem.dilationW == 1
               && conv_cold_refusal::refusedIds().count(kernel.id) != 0;
    }

    /// The engine's candidates for @p problem in @p dtype under @p scope: the instances of
    /// the catalog shards, which the tables count (less what the cold-refusal table drops),
    /// plus those of the label-carried packs (CatalogKernel::pack). With @p tableShare,
    /// checks the shards' share against it. Every enumerated id must be a shipped kernel of
    /// the graph's dtype carrying every @p scope knob value in its own metadata, and under a
    /// scope the pack share must be exactly the unscoped pack candidates whose metadata
    /// carries it: an engine whose knob filter drops or over-matches pack kernels fails.
    size_t enumeratedCandidates(DataType dtype,
                                const DgradProblem& problem,
                                const std::vector<KnobSetting>& scope = {},
                                std::optional<size_t> tableShare = std::nullopt)
    {
        const auto graph = buildGraph(dtype, problem);
        const auto result = graph->build_operation_graph(_handle);
        EXPECT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        if(result.code != ErrorCode::OK)
        {
            return 0;
        }
        const auto& catalog = shippedCatalog();
        const auto carriesScope = [&](const CatalogKernel& kernel) {
            return std::all_of(scope.begin(), scope.end(), [&](const KnobSetting& setting) {
                return std::find(kernel.knobs.begin(), kernel.knobs.end(), setting)
                       != kernel.knobs.end();
            });
        };
        size_t packs = 0;
        size_t shards = 0;
        for(const auto& id : enumeratedKernelIds(*graph, engineId(), scope))
        {
            const auto* kernel = catalog.find(canonicalUuid(id));
            if(kernel == nullptr)
            {
                ADD_FAILURE() << "enumerated kernel " << canonicalUuid(id)
                              << " is in no shipped catalog shard or pack";
                continue;
            }
            EXPECT_EQ(kernel->dtype, dtypeToken(dtype)) << kernel->name;
            EXPECT_TRUE(carriesScope(*kernel)) << kernel->name << " enumerated outside its knobs";
            ++(kernel->pack ? packs : shards);
        }
        if(!scope.empty())
        {
            size_t expected = 0;
            for(const auto& id : enumeratedKernelIds(*graph, engineId()))
            {
                const auto* kernel = catalog.find(canonicalUuid(id));
                expected += kernel != nullptr && kernel->pack && carriesScope(*kernel) ? 1 : 0;
            }
            EXPECT_EQ(packs, expected) << "pack candidates under the scoped knobs";
        }
        if(tableShare)
        {
            size_t refused = 0;
            for(const auto& kernel : catalog.kernels)
            {
                refused += !kernel.pack && kernel.dtype == dtypeToken(dtype)
                                   && coldRefused(kernel, problem)
                               ? 1
                               : 0;
            }
            EXPECT_LE(shards, *tableShare);
            EXPECT_GE(shards + refused, *tableShare);
        }
        return shards + packs;
    }

    /// Builds @p graph's plan for this engine with @p knobs. Returns the error text of the
    /// first failing stage, empty on success.
    std::string tryBuild(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        auto result = graph.build_operation_graph(_handle);
        if(result.code != ErrorCode::OK)
        {
            return "build_operation_graph: " + result.err_msg;
        }
        std::vector<int64_t> engineIds;
        result = graph.get_ranked_engine_ids(engineIds);
        if(result.code != ErrorCode::OK)
        {
            return "get_ranked_engine_ids: " + result.err_msg;
        }
        if(std::find(engineIds.begin(), engineIds.end(), engineId()) == engineIds.end())
        {
            return std::string("the plugin did not offer ") + Traits::ENGINE_NAME;
        }
        // Hard selection: a preferred-engine hint can fall back silently to another
        // provider.
        result = graph.create_execution_plan_ext(engineId(), knobs);
        if(result.code != ErrorCode::OK)
        {
            return "create_execution_plan_ext: " + result.err_msg;
        }
        result = graph.check_support();
        if(result.code != ErrorCode::OK)
        {
            return "check_support: " + result.err_msg;
        }
        result = graph.build_plans();
        if(result.code != ErrorCode::OK)
        {
            return "build_plans: " + result.err_msg;
        }
        int64_t selected = 0;
        result = graph.get_execution_plan_engine_id(selected);
        if(result.code != ErrorCode::OK || selected != engineId())
        {
            return "the plan's engine is not " + std::string(Traits::ENGINE_NAME);
        }
        return {};
    }

    void buildAndCompile(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        const auto error = tryBuild(graph, knobs);
        ASSERT_TRUE(error.empty()) << error;
    }

    Reference makeReference(const DgradVariant& variant,
                            const DgradProblem& problem,
                            unsigned seed,
                            const NchwOperands& nchw = {})
    {
        // Any built graph of the problem has the same tensors as every plan's graph.
        const auto graph = buildGraph(variant.dtype, problem, 16, nchw);
        const auto built = graph->build_operation_graph(_handle);
        EXPECT_EQ(built.code, ErrorCode::OK) << built.err_msg;
        Reference reference;
        auto [serialized, serializationError] = graph->to_binary();
        EXPECT_TRUE(serializationError.is_good()) << serializationError.get_message();
        reference.serialized.assign(serialized.begin(), serialized.end());
        const auto wrapper
            = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper::fromSerializedBlob(
                reference.serialized.data(), reference.serialized.size());
        reference.gpu = std::make_unique<GraphTensorBundle>(wrapper.getTensorMap());
        reference.cpu = std::make_unique<GraphTensorBundle>(wrapper.getTensorMap());
        for(const auto uid : {DY_UID, W_UID})
        {
            const auto tensorSeed = seed + static_cast<unsigned int>(uid);
            reference.gpu->randomizeTensor(uid, -1.0F, 1.0F, tensorSeed);
            reference.cpu->randomizeTensor(uid, -1.0F, 1.0F, tensorSeed);
        }
        reference.cpu->getTensor(DX_UID).fillWithSentinelValue();
        CpuReferenceGraphExecutor().execute(reference.serialized.data(),
                                            reference.serialized.size(),
                                            reference.cpu->toHostVariantPack());
        return reference;
    }

    /// Executes @p graph's plan with dX poisoned to NaN and compares dX with the reference.
    void executeAndVerify(Graph& graph, DataType dtype, Reference& reference)
    {
        int64_t workspaceSize = -1;
        auto result = graph.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_GE(workspaceSize, 0);
        if(static_cast<size_t>(workspaceSize) > _workspaceSize)
        {
            if(_workspace != nullptr)
            {
                ASSERT_EQ(hipFree(_workspace), hipSuccess);
                _workspace = nullptr;
            }
            ASSERT_EQ(hipMalloc(&_workspace, static_cast<size_t>(workspaceSize)), hipSuccess);
            _workspaceSize = static_cast<size_t>(workspaceSize);
        }
        if(_workspace != nullptr)
        {
            // _workspace (sub_gemm/ws_t/ws_coa) is reused, never reallocated, across every
            // instance this harness runs in a test process: an MFMA instance's
            // transpose/reorganize under-writing it (or an implicit-GEMM launch skipping its
            // table upload) would otherwise read a previous sibling's correct data and pass.
            // 0xFF bytes are NaN in both fp16 and bf16.
            ASSERT_EQ(hipMemsetAsync(_workspace, 0xFF, _workspaceSize, _stream), hipSuccess);
        }
        // Every dX element the kernel does not write stays NaN and fails the comparison.
        auto& dx = reference.gpu->getTensor(DX_UID);
        dx.fillWithSentinelValue();
        auto buffers = reference.gpu->toDeviceVariantPack();
        // dX runs in a copy followed by a NaN guard tail, which a write past its end would
        // change: the comparison below sees only dX itself.
        const auto dxBytes = dx.elementSpace() * dx.elementSize();
        void* guarded = nullptr;
        ASSERT_EQ(hipMalloc(&guarded, dxBytes + DX_GUARD_BYTES), hipSuccess);
        const std::unique_ptr<void, hipError_t (*)(void*)> guardedOwner(guarded, hipFree);
        auto* tail = static_cast<char*>(guarded) + dxBytes;
        ASSERT_EQ(
            hipMemcpyAsync(guarded, buffers.at(DX_UID), dxBytes, hipMemcpyDeviceToDevice, _stream),
            hipSuccess);
        ASSERT_EQ(hipMemsetAsync(tail, 0xFF, DX_GUARD_BYTES, _stream), hipSuccess);
        buffers[DX_UID] = guarded;
        result = graph.execute(_handle, buffers, workspaceSize > 0 ? _workspace : nullptr);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(
            hipMemcpyAsync(dx.rawDeviceData(), guarded, dxBytes, hipMemcpyDeviceToDevice, _stream),
            hipSuccess);
        std::vector<unsigned char> guard(DX_GUARD_BYTES);
        ASSERT_EQ(
            hipMemcpyAsync(guard.data(), tail, DX_GUARD_BYTES, hipMemcpyDeviceToHost, _stream),
            hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        dx.markDeviceModified();
        const auto written
            = std::find_if(guard.begin(), guard.end(), [](unsigned char b) { return b != 0xFF; });
        EXPECT_EQ(written, guard.end())
            << "the plan wrote " << (written - guard.begin()) << " byte(s) past the end of dX";
        expectDxMatchesReference(dtype, reference);
    }

    /// Compares the device dX of @p reference with its CPU result.
    static void expectDxMatchesReference(DataType dtype, Reference& reference)
    {
        // FP32 accumulation followed by a low-precision store; inputs bounded to [-1,1].
        const float relativeTolerance = dtype == DataType::HALF ? 0.002F : 0.016F;
        const auto validator
            = createAllCloseValidator(frontendToSdkDataType(dtype), 0.001F, relativeTolerance);
        EXPECT_TRUE(validator->allClose(reference.cpu->getTensor(DX_UID),
                                        reference.gpu->getTensor(DX_UID)));
    }

    /// Pins every knob of @p kernel on a fresh graph of @p problem. SERVED: the engine
    /// selected exactly that kernel and its dX matched the reference; REFUSED: no candidate
    /// satisfied the knobs; FAILED: anything else (recorded as a test failure).
    PinOutcome pinAndVerify(const DgradVariant& variant,
                            const DgradProblem& problem,
                            const CatalogKernel& kernel,
                            Reference& reference,
                            IsolatedLogRecorder& recorder,
                            size_t expectedBeforeFiltering)
    {
        recorder.clearLogs();
        const auto graph = buildGraph(variant.dtype, problem);
        auto knobs = kernel.knobs;
        knobs.push_back(benchmarkingKnob(false));
        const auto error = tryBuild(*graph, knobs);
        if(!error.empty())
        {
            if(knobsUnsatisfiable(error, recorder))
            {
                return PinOutcome::REFUSED;
            }
            ADD_FAILURE() << kernel.name << ": " << error << "\n"
                          << recorder.getRecordedLogsAsString();
            return PinOutcome::FAILED;
        }
        const auto expected = "at rank 0 from 1 candidate(s) ("
                              + std::to_string(expectedBeforeFiltering) + " before knob filtering)";
        if(selectedKernel(recorder) != kernel.id || !recorder.hasLogContaining(expected))
        {
            ADD_FAILURE() << kernel.name << " pinned, but expected '" << kernel.id << "' "
                          << expected << ": " << recorder.getRecordedLogsAsString();
            return PinOutcome::FAILED;
        }
        const auto failuresBefore
            = ::testing::UnitTest::GetInstance()->current_test_info()->result()->total_part_count();
        executeAndVerify(*graph, variant.dtype, reference);
        const auto* result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
        for(int part = failuresBefore; part < result->total_part_count(); ++part)
        {
            if(result->GetTestPartResult(part).failed())
            {
                ADD_FAILURE() << "wrong dX from " << kernel.name << " (" << kernel.id << ")";
                return PinOutcome::FAILED;
            }
        }
        return PinOutcome::SERVED;
    }

    // ---- Winner-record plumbing for the benchmarked plan, as the forward suite ----

    std::filesystem::path winnerShardPath() const
    {
        return integration::winnerShardPath(Traits::ENGINE_NAME, _arch);
    }

    std::optional<ingestor::WinnerRecord> persistedRanking() const
    {
        std::ifstream stream(winnerShardPath());
        std::string line;
        std::optional<ingestor::WinnerRecord> ranking;
        while(std::getline(stream, line))
        {
            if(const auto entry = ingestor::decodeWinnerRecordLine(line))
            {
                EXPECT_FALSE(ranking.has_value());
                ranking = entry->second;
            }
        }
        return ranking;
    }

    // ---- The suites' bodies ----

    /// The whole catalog's count, each family's and each pipeline's count through the
    /// kernel_family and direct_variant knobs, and the family an unbenchmarked plan prefers
    /// when the fallback score decides: a single-kernel direct pipeline, then an MFMA
    /// pipeline, then implicit GEMM (planScore).
    void unbenchmarkedPlanServesFromTheWholeCatalog(const DgradVariant& variant)
    {
        const auto& graphCase = graphOf(variant);
        const auto& catalog = shippedCatalog();
        ASSERT_FALSE(catalog.kernels.empty()) << "the shipped dgrad bundle was not found";
        const auto shards = total(graphCase, variant.dtype);
        const auto all = enumeratedCandidates(variant.dtype, graphCase.problem, {}, shards);
        if(all == 0)
        {
            GTEST_SKIP() << "no catalog instance serves " << graphCase.name;
        }
        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        auto reference = makeReference(variant, graphCase.problem, 53);

        auto graph = buildGraph(variant.dtype, graphCase.problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(false)}));
        // Only "before knob filtering" (the pack-admitted total, independent of ranking) is
        // pinned here: with no knob requested, shadowByArchTier can rank fewer than `all`
        // candidates (one per arch tier), so "at rank 0 from N" does not have to equal it.
        EXPECT_TRUE(
            recorder.hasLogContaining("(" + std::to_string(all) + " before knob filtering)"))
            << recorder.getRecordedLogsAsString();
        const auto* selected = catalog.find(selectedKernel(recorder));
        ASSERT_NE(selected, nullptr) << recorder.getRecordedLogsAsString();
        EXPECT_EQ(selected->dtype, dtypeToken(variant.dtype));
        EXPECT_NE(selected->family, HELPER_FAMILY);
        // The tables and the family order below are the catalog shards'; a pack instance
        // may outrank them.
        EXPECT_TRUE(selected->pack || count(graphCase, variant.dtype, selected->variant) > 0)
            << selected->name;
        // The family order is the fallback score's (planScore); a trained model installed
        // in the arch root decides by its own ranking, so then only require that the
        // selected kernel comes from a pipeline that serves this graph (above).
        if(!selected->pack && recorder.hasLogContaining("decided_by=native"))
        {
            if(count(graphCase, variant.dtype, Traits::singleKernelVariants()) > 0)
            {
                EXPECT_TRUE(selected->family == DIRECT_FAMILY
                            && among(Traits::singleKernelVariants(), selected->variant))
                    << selected->name;
            }
            else if(count(graphCase, variant.dtype, Traits::mfmaVariants()) > 0)
            {
                EXPECT_TRUE(selected->family == DIRECT_FAMILY
                            && among(Traits::mfmaVariants(), selected->variant))
                    << selected->name;
            }
            else
            {
                EXPECT_EQ(selected->family, IMPLICIT_GEMM_FAMILY) << selected->name;
            }
        }
        ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
        graph.reset();

        const auto implicitGemm = count(graphCase, variant.dtype, "none");
        std::vector<std::pair<KnobSetting, size_t>> forced{
            {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY), implicitGemm},
            {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY), shards - implicitGemm},
            // Helpers are never candidates.
            {KnobSetting(KERNEL_FAMILY_KNOB, HELPER_FAMILY), 0}};
        const auto& variants = Traits::variants();
        for(size_t i = 1; i < variants.size(); ++i)
        {
            const auto ordinal = catalog.ordinal(DIRECT_VARIANT_KNOB, variants[i]);
            ASSERT_TRUE(ordinal) << variants[i];
            forced.emplace_back(KnobSetting(DIRECT_VARIANT_KNOB, *ordinal),
                                graphCase.counts(variant.dtype).at(i));
        }
        for(auto& [knob, served] : forced)
        {
            served = enumeratedCandidates(variant.dtype, graphCase.problem, {knob}, served);
            recorder.clearLogs();
            const auto pinned = buildGraph(variant.dtype, graphCase.problem);
            const auto error = tryBuild(*pinned, {knob, benchmarkingKnob(false)});
            if(served == 0)
            {
                EXPECT_TRUE(knobsUnsatisfiable(error, recorder)) << knob.knobId() << ": " << error;
                continue;
            }
            ASSERT_TRUE(error.empty()) << knob.knobId() << ": " << error;
            EXPECT_TRUE(recorder.hasLogContaining("at rank 0 from " + candidateCount(served) + " ("
                                                  + std::to_string(all)
                                                  + " before knob filtering)"))
                << knob.knobId() << ": " << recorder.getRecordedLogsAsString();
            ASSERT_NO_FATAL_FAILURE(executeAndVerify(*pinned, variant.dtype, reference));
        }
    }

    /// Benchmarking under HIPDNN_INGESTOR_SHORTLIST_LIMIT measures only the best-ranked
    /// candidates, and its record serves the next build of the graph.
    void cappedBenchmarkMatchesCpuReference(const DgradVariant& variant)
    {
        const auto& graphCase = graphOf(variant);
        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        const auto all = enumeratedCandidates(variant.dtype, graphCase.problem);
        if(all == 0)
        {
            GTEST_SKIP() << "no catalog instance serves " << graphCase.name;
        }
        auto reference = makeReference(variant, graphCase.problem, 71);
        const auto capped = std::min(BENCHMARK_LIMIT, all);
        _shortlistLimit.setValue(std::to_string(BENCHMARK_LIMIT));

        auto graph = buildGraph(variant.dtype, graphCase.problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(true)}));
        EXPECT_TRUE(recorder.hasLogContaining("will benchmark " + candidateCount(capped) + " ("
                                              + std::to_string(all) + " before knob filtering)"))
            << recorder.getRecordedLogsAsString();
        ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
        graph.reset();

        const auto ranking = persistedRanking();
        ASSERT_TRUE(ranking) << "Benchmarking did not persist its measured candidate ranking";
        ASSERT_EQ(ranking->size(), capped);
        for(const auto& candidate : *ranking)
        {
            EXPECT_TRUE(std::isfinite(candidate.timeMs));
            EXPECT_GT(candidate.timeMs, 0.0);
        }
        const std::string winner = ingestor::toString(ranking->front().kernelId);
        EXPECT_TRUE(recorder.hasLogContaining("benchmarking selected kernel " + winner))
            << recorder.getRecordedLogsAsString();

        recorder.clearLogs();
        const auto recreated = buildGraph(variant.dtype, graphCase.problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*recreated, {benchmarkingKnob(true)}));
        EXPECT_EQ(servedKernel(recorder), winner) << recorder.getRecordedLogsAsString();
        const auto entries = std::to_string(capped);
        EXPECT_TRUE(recorder.hasLogContaining("from a benchmarked record of " + entries
                                              + " entry(s) for " + entries + " candidate(s)"))
            << recorder.getRecordedLogsAsString();
        EXPECT_FALSE(recorder.hasLogContaining("will benchmark"));
        ASSERT_NO_FATAL_FAILURE(executeAndVerify(*recreated, variant.dtype, reference));
    }

    /// The batch-chunk device path (per-slice record tables, step.views into dY/dX at an
    /// n0/n offset) never otherwise runs: every other case's images fit the kernels' 32-bit
    /// ABI whole.
    /// With the chunk limit lowered for the test alone, N=3 of a 64x64x64 fp16 image (one
    /// image 524288 bytes; the limit below fits one but not two) splits into three
    /// single-image launches, each checked against the CPU reference. Only the
    /// implicit-GEMM plan slices, so the family is pinned, and the provider's launch count
    /// must grow by three: an unsliced launch of the graph fails it.
    void aBatchPastTheChunkLimitRunsAsSlicesOnDevice()
    {
        constexpr int64_t CHUNK_LIMIT = 600000;
        const DgradVariant variant{"BatchChunk", DataType::HALF, std::nullopt};
        const DgradProblem problem{3, 64, 64, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
        {
            // The geometry's own slicing at this limit, in this binary's copy of it.
            auto& limit = ::hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot::
                batchChunkByteLimitForTesting();
            const auto saved = limit;
            limit = CHUNK_LIMIT;
            const ::hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot::Problem p{
                problem.n,
                problem.c,
                problem.k,
                problem.hi,
                problem.wi,
                problem.y,
                problem.x,
                problem.strideH,
                problem.strideW,
                problem.padH,
                problem.padW,
                problem.dilationH,
                problem.dilationW,
                problem.groups};
            const auto geometry
                = ::hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot::deriveGeometry(p);
            const auto chunks
                = geometry
                      ? ::hip_kernel_provider::kernel_ingestor_engine::conv_dgrad_aot::batchChunks(
                            p, *geometry)
                      : std::nullopt;
            limit = saved;
            ASSERT_TRUE(chunks);
            ASSERT_EQ(chunks->size(), 3U);
        }
        const ScopedBatchChunkLimit chunkLimit(CHUNK_LIMIT);
        auto reference = makeReference(variant, problem, 97);

        const auto graph = buildGraph(variant.dtype, problem);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(
            *graph,
            {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY), benchmarkingKnob(false)}));
        std::string error;
        const auto before = detail::providerDgradImplicitLaunchCount(error);
        ASSERT_GE(before, 0) << error;
        ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
        EXPECT_EQ(detail::providerDgradImplicitLaunchCount(error) - before, 3)
            << "the plan did not run as three slices";
    }

    /// Building and destroying a plan must not touch device memory outside the caller's
    /// buffers: a hipMalloc, hipFree or blocking copy there invalidates a global-mode stream
    /// capture another thread holds open (PyTorch's default mode). The implicit-GEMM plan
    /// carries record tables, which live in the caller's workspace and are uploaded on the
    /// launch stream, so while this thread captures, another one builds and destroys that
    /// plan, and both the build and the capture succeed. A stride-2 problem makes several
    /// sub-GEMM records. The plan is built once beforehand without a capture, as a control.
    void buildingAPlanKeepsAnotherThreadsCaptureValid()
    {
        const DgradVariant variant{"CrossThreadCapture", DataType::HALF, std::nullopt};
        const DgradProblem problem{2, 128, 128, 32, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1};
        const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                             benchmarkingKnob(false)};
        auto reference = makeReference(variant, problem, 41);
        {
            const auto control = buildGraph(variant.dtype, problem);
            ASSERT_NO_FATAL_FAILURE(buildAndCompile(*control, knobs));
            ASSERT_NO_FATAL_FAILURE(executeAndVerify(*control, variant.dtype, reference));
        }

        hipStream_t captured = nullptr;
        ASSERT_EQ(hipStreamCreateWithFlags(&captured, hipStreamNonBlocking), hipSuccess);
        const std::unique_ptr<std::remove_pointer_t<hipStream_t>, hipError_t (*)(hipStream_t)>
            capturedOwner(captured, hipStreamDestroy);
        ASSERT_EQ(hipStreamBeginCapture(captured, hipStreamCaptureModeGlobal), hipSuccess);
        std::string buildError;
        std::thread builder([&] {
            // HIP's current device is per thread.
            if(hipSetDevice(_deviceId) != hipSuccess)
            {
                buildError = "hipSetDevice failed on the building thread";
                return;
            }
            const auto graph = buildGraph(variant.dtype, problem);
            buildError = tryBuild(*graph, knobs);
        });
        builder.join();
        hipGraph_t graph = nullptr;
        const auto ended = hipStreamEndCapture(captured, &graph);
        if(graph != nullptr)
        {
            EXPECT_EQ(hipGraphDestroy(graph), hipSuccess);
        }
        EXPECT_TRUE(buildError.empty()) << buildError;
        EXPECT_EQ(ended, hipSuccess) << "building or destroying the plan on another thread "
                                        "invalidated the capture: "
                                     << hipGetErrorString(ended);
    }

    /// An implicit-GEMM execution captured into a HIP graph must restore its record tables
    /// in the caller's workspace on every replay: the caller may reuse the workspace between
    /// replays. The captured execution is instantiated and replayed twice while the plan
    /// stays alive, with the workspace and dX poisoned to 0xFF (NaN in fp16) before each
    /// replay, and each replay's dX is checked against the reference. Stride 6 with a 6x6
    /// filter makes 36 tilde sub-GEMMs, whose 1080 table words take more than one
    /// table-upload launch; padding 1 keeps the width from folding into the channels.
    /// With @p nchw operands the captured plan also replays the transposes around the
    /// convolution, reading and writing their NHWC copies in the same workspace.
    void aCapturedPlanRestoresItsTablesOnEveryReplay(const NchwOperands& nchw = {})
    {
        const DgradVariant variant{"GraphReplay", DataType::HALF, std::nullopt};
        const DgradProblem problem{2, 32, 32, 36, 36, 6, 6, 6, 6, 1, 1, 1, 1, 1};
        const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                             benchmarkingKnob(false)};
        auto reference = makeReference(variant, problem, 43, nchw);
        const auto graph = buildGraph(variant.dtype, problem, 16, nchw);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, knobs));

        int64_t workspaceSize = -1;
        const auto sized = graph->get_workspace_size(workspaceSize);
        ASSERT_EQ(sized.code, ErrorCode::OK) << sized.err_msg;
        ASSERT_GE(workspaceSize, int64_t{36} * (22 + 8) * 4) << "the plan has no record tables";
        void* workspace = nullptr;
        ASSERT_EQ(hipMalloc(&workspace, static_cast<size_t>(workspaceSize)), hipSuccess);
        const std::unique_ptr<void, hipError_t (*)(void*)> workspaceOwner(workspace, hipFree);
        auto& dx = reference.gpu->getTensor(DX_UID);
        const auto dxBytes = dx.elementSpace() * dx.elementSize();
        auto buffers = reference.gpu->toDeviceVariantPack();

        hipGraph_t captured = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(_stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        const auto executed = graph->execute(_handle, buffers, workspace);
        const auto ended = hipStreamEndCapture(_stream, &captured);
        const std::unique_ptr<std::remove_pointer_t<hipGraph_t>, hipError_t (*)(hipGraph_t)>
            capturedOwner(captured, hipGraphDestroy);
        ASSERT_EQ(executed.code, ErrorCode::OK) << executed.err_msg;
        ASSERT_EQ(ended, hipSuccess) << hipGetErrorString(ended);
        hipGraphExec_t instance = nullptr;
        ASSERT_EQ(hipGraphInstantiate(&instance, captured, nullptr, nullptr, 0), hipSuccess);
        const std::unique_ptr<std::remove_pointer_t<hipGraphExec_t>, hipError_t (*)(hipGraphExec_t)>
            instanceOwner(instance, hipGraphExecDestroy);

        for(int replay = 0; replay < 2; ++replay)
        {
            SCOPED_TRACE("replay " + std::to_string(replay));
            ASSERT_EQ(hipMemsetAsync(workspace, 0xFF, static_cast<size_t>(workspaceSize), _stream),
                      hipSuccess);
            ASSERT_EQ(hipMemsetAsync(buffers.at(DX_UID), 0xFF, dxBytes, _stream), hipSuccess);
            ASSERT_EQ(hipGraphLaunch(instance, _stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
            dx.markDeviceModified();
            expectDxMatchesReference(variant.dtype, reference);
        }
    }

    /// A graph whose tensors declare 32- or 64-byte alignment needs graph schema 1.3.0. The
    /// engine's graph matcher gates alignment (multiples of 16 bytes) and ragged tensors,
    /// and its UED claims 1.3.0, so neither the provider's schema guard
    /// (ApplicabilityManager) nor the plan builder holds it back: the plan is built on this
    /// engine and matches the reference.
    void servesGraphsDeclaringWiderAlignments()
    {
        const DgradProblem problem{2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1};
        for(const int64_t alignment : {32, 64})
        {
            SCOPED_TRACE("alignment " + std::to_string(alignment));
            const DgradVariant variant{"Aligned", DataType::HALF, std::nullopt};
            auto reference = makeReference(variant, problem, 61);
            const auto graph = buildGraph(variant.dtype, problem, alignment);
            ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(false)}));
            ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
        }
    }

    /// An implicit-GEMM plan that zero-fills dX and writes a one-chunk record table: on an
    /// engine whose bundle ships ConvNchwPrep, both run as one launch when the table fits
    /// its argument block (prep::TABLE_WORDS, 960 words: 32 sub-GEMM records of 30 words),
    /// and as the separate zero fill and table upload when it does not (33 records, 990
    /// words, still one upload chunk). Padded, so not a patch problem, each graph has one
    /// sub-GEMM per stride phase that holds a filter tap (y x x of them), and a stride past
    /// the filter's height leaves dX rows no phase writes, which the plan zero-fills
    /// (dxFullyWritten). dX starts NaN and the workspace 0xFF, so a skipped fill or a table
    /// the kernels read unwritten fails the reference.
    void aZeroFillAndOneChunkTableRunMergedOrSeparately()
    {
        struct TableCase
        {
            const char* name;
            DgradProblem problem;
        };
        const std::array<TableCase, 2> cases{{
            {"32 records, merged", {2, 32, 32, 21, 24, 4, 8, 5, 8, 1, 1, 1, 1, 1}},
            {"33 records, separate", {2, 32, 32, 21, 44, 3, 11, 4, 11, 1, 1, 1, 1, 1}},
        }};
        unsigned int seed = 71;
        for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
        {
            for(const auto& testCase : cases)
            {
                SCOPED_TRACE(std::string(testCase.name)
                             + (dtype == DataType::HALF ? " fp16" : " bf16"));
                const DgradVariant variant{testCase.name, dtype, std::nullopt};
                auto reference = makeReference(variant, testCase.problem, seed++);
                const auto graph = buildGraph(dtype, testCase.problem, 16);
                ASSERT_NO_FATAL_FAILURE(
                    buildAndCompile(*graph,
                                    {benchmarkingKnob(false),
                                     KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                     KnobSetting("patch", int64_t{0})}));
                ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, dtype, reference));
            }
        }
    }

    /// A graph holding dY, W or dX packed NCHW (W as KCYX) is served through NHWC copies
    /// in the workspace: the plan transposes its NCHW inputs in, runs the NHWC kernels,
    /// and transposes an NCHW dX out. The problems make the run-time choice of vector
    /// width land on each shipped width (rows and cols of 64 x 196, 64 x 256, 64 x 210 and
    /// 64 x 225 choose 4, 8, 2 and 1; a 3x3 filter's [C, 9] always 1), each operand NCHW
    /// alone and all together, dense, grouped and depthwise, and an NCHW dX the plan
    /// zero-fills (a stride larger than the filter), in both dtypes.
    void servesNchwOperandsThroughTransposes()
    {
        struct NchwCase
        {
            std::string name;
            DgradProblem problem;
            NchwOperands nchw;
        };
        const NchwOperands all{true, true, true};
        const std::vector<NchwCase> cases{
            {"Width4", {2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}, all},
            {"Width8", {2, 64, 64, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1}, all},
            {"Width2", {2, 64, 64, 14, 15, 3, 3, 1, 1, 1, 1, 1, 1, 1}, all},
            {"Width1Strided", {2, 64, 64, 29, 29, 3, 3, 2, 2, 1, 1, 1, 1, 1}, all},
            {"DyOnly", {2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}, {true, false, false}},
            {"WOnly", {2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}, {false, true, false}},
            {"DxOnly", {2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}, {false, false, true}},
            {"Pointwise", {2, 64, 128, 14, 14, 1, 1, 1, 1, 0, 0, 1, 1, 1}, all},
            // Stride 2 over a 1x1 filter leaves dX rows and columns no record writes: the
            // plan zero-fills dX's NHWC copy before the kernels and transposes it out.
            {"PointwiseStride2DxOnly",
             {2, 32, 64, 14, 13, 1, 1, 2, 2, 0, 0, 1, 1, 1},
             {false, false, true}},
            {"Grouped", {2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 4}, all},
            {"Depthwise", {2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 64}, all}};
        unsigned int seed = 211;
        for(const auto& variant : dtypeVariants())
        {
            for(const auto& nchwCase : cases)
            {
                SCOPED_TRACE(variant.name + " " + nchwCase.name);
                auto reference = makeReference(variant, nchwCase.problem, seed++, nchwCase.nchw);
                const auto graph = buildGraph(variant.dtype, nchwCase.problem, 16, nchwCase.nchw);
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(false)}));
                int64_t workspaceSize = -1;
                ASSERT_EQ(graph->get_workspace_size(workspaceSize).code, ErrorCode::OK);
                // Every case holds an NCHW operand with several channels and spatial elements, so a copy.
                EXPECT_GT(workspaceSize, 0);
                ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
            }
        }
    }

    /// A filter covering its whole unpadded NCHW dX (H = Y, W = X) is planned as a 1x1 conv on
    /// C * H * W channels over the same bytes (conv_aot::fullWindowView), which changes the
    /// problem the kernels compute. On NCHW dY, W and dX, at stride 1 and 2 (the view sets the
    /// stride to 1), on C * H * W = 147 (only width-1 stores) and on C * H * W = 50176: dX
    /// checked against the reference, and the plan checked to be the view's, with the
    /// candidate count and workspace (no NHWC copies) of the explicit 1x1 graph. The winner
    /// itself can differ: the engine's trained ranker reads the graph's own extents.
    void aFullWindowNchwConvRunsAsAOneByOneConv()
    {
        // The "from <n> candidate(s)" count of the last selection log.
        const auto candidates = [](const LogRecorderBase& recorder) {
            std::string count;
            for(const auto& log : recorder.getRecordedLogs())
            {
                const auto at = log.message.find(detail::SELECTED_KERNEL_LOG);
                const auto from = log.message.find(" from ", at == std::string::npos ? 0 : at);
                if(at != std::string::npos && from != std::string::npos)
                {
                    count
                        = log.message.substr(from + 6, log.message.find(' ', from + 6) - from - 6);
                }
            }
            return count;
        };
        struct Case
        {
            const char* name;
            DgradProblem problem;
        };
        const std::vector<Case> cases{
            {"7x7", {2, 32, 64, 7, 7, 7, 7, 1, 1, 0, 0, 1, 1, 1}},
            {"5x5 stride 2", {2, 16, 32, 5, 5, 5, 5, 2, 2, 0, 0, 1, 1, 1}},
            {"C3 7x7", {2, 3, 16, 7, 7, 7, 7, 1, 1, 0, 0, 1, 1, 1}},
            {"C256 14x14", {2, 256, 32, 14, 14, 14, 14, 1, 1, 0, 0, 1, 1, 1}},
        };
        const NchwOperands all{true, true, true};
        unsigned int seed = 251;
        for(const auto& variant : dtypeVariants())
        {
            for(const auto& testCase : cases)
            {
                SCOPED_TRACE(variant.name + " " + testCase.name);
                const auto& p = testCase.problem;
                DgradProblem view = p;
                view.c = p.c * p.hi * p.wi;
                view.hi = view.wi = view.y = view.x = 1;
                view.strideH = view.strideW = 1;
                const ScopedPluginLogCapture capture(this);
                auto& recorder = capture.recorder();

                const auto pointwise = buildGraph(variant.dtype, view);
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*pointwise, {benchmarkingKnob(false)}));
                const auto pointwiseCandidates = candidates(recorder);
                ASSERT_FALSE(pointwiseCandidates.empty()) << recorder.getRecordedLogsAsString();
                int64_t pointwiseWorkspace = -1;
                ASSERT_EQ(pointwise->get_workspace_size(pointwiseWorkspace).code, ErrorCode::OK);

                recorder.clearLogs();
                auto reference = makeReference(variant, p, seed++, all);
                const auto graph = buildGraph(variant.dtype, p, 16, all);
                ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(false)}));
                EXPECT_EQ(candidates(recorder), pointwiseCandidates)
                    << recorder.getRecordedLogsAsString();
                int64_t workspaceSize = -1;
                ASSERT_EQ(graph->get_workspace_size(workspaceSize).code, ErrorCode::OK);
                EXPECT_EQ(workspaceSize, pointwiseWorkspace);
                ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
            }
        }
    }

    /// An NCHW operand's NHWC copy lives in the caller's workspace, so a plan that copies
    /// one refuses to launch without a workspace, with one off 16-byte alignment, or with
    /// one over a graph tensor, before any kernel runs.
    void refusesNchwOperandsWithoutAnAlignedWorkspace()
    {
        const auto variant = dtypeVariants().front();
        const DgradProblem problem{2, 64, 64, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1};
        const NchwOperands all{true, true, true};
        auto reference = makeReference(variant, problem, 307, all);
        const auto graph = buildGraph(variant.dtype, problem, 16, all);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(false)}));
        int64_t workspaceSize = -1;
        ASSERT_EQ(graph->get_workspace_size(workspaceSize).code, ErrorCode::OK);
        ASSERT_GT(workspaceSize, 0);
        auto buffers = reference.gpu->toDeviceVariantPack();
        const auto missing = graph->execute(_handle, buffers, nullptr);
        EXPECT_NE(missing.code, ErrorCode::OK) << "a null workspace";
        void* workspace = nullptr;
        ASSERT_EQ(hipMalloc(&workspace, static_cast<size_t>(workspaceSize) + 16), hipSuccess);
        const std::unique_ptr<void, hipError_t (*)(void*)> workspaceOwner(workspace, hipFree);
        const auto misaligned = graph->execute(_handle, buffers, static_cast<char*>(workspace) + 8);
        EXPECT_NE(misaligned.code, ErrorCode::OK) << "a workspace 8 bytes off alignment";
        EXPECT_NE(misaligned.err_msg.find("requires a workspace aligned to 16 bytes"),
                  std::string::npos)
            << misaligned.err_msg;
        // A workspace over dY: the input transpose would overwrite dY before reading it.
        const auto overlapping = graph->execute(_handle, buffers, buffers.at(DY_UID));
        EXPECT_NE(overlapping.code, ErrorCode::OK) << "a workspace over dY";
        EXPECT_NE(overlapping.err_msg.find("requires a workspace that overlaps no gradient, "
                                           "filter, or input-gradient tensor"),
                  std::string::npos)
            << overlapping.err_msg;
        // The refusals launched nothing; the aligned workspace still serves the graph.
        const auto served = graph->execute(_handle, buffers, workspace);
        EXPECT_EQ(served.code, ErrorCode::OK) << served.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
    }

    /// Every selectable instance of the dtype is pinned on every graph whose capability it
    /// could serve; the engine must accept exactly the counts of the graphs, each accepted
    /// instance must match the reference, and every instance must run at least once.
    void everyInstanceMatchesCpuReference(const DgradVariant& variant)
    {
        const auto& catalog = shippedCatalog();
        ASSERT_FALSE(catalog.kernels.empty()) << "the shipped dgrad bundle was not found";
        std::vector<const CatalogKernel*> selectable;
        size_t helpers = 0;
        for(const auto& kernel : catalog.kernels)
        {
            if(kernel.dtype != dtypeToken(variant.dtype))
            {
                continue;
            }
            if(kernel.family == HELPER_FAMILY)
            {
                // The table-upload kernel copies int32 words and the NCHW transposes
                // 16-bit elements whatever the dtype; their fp16 tag only fills the KMD
                // field, so they are not among the dtype's helpers. The native NCHW
                // kernels are plans of their own (NCHW operands), not helpers of the
                // NHWC instances this test runs; everyNativeInstanceServingAGraph-
                // MatchesCpuReference runs them.
                if(kernel.name.find("_nchw_native_") != std::string::npos)
                {
                    continue;
                }
                if(kernel.variant != "table_upload" && kernel.variant != "nchw_transpose")
                {
                    ++helpers;
                }
                continue;
            }
            // The packs' instances are validated per graph by their own corpus runs; this
            // suite walks the catalog shards, whose counts the graph tables state.
            if(kernel.pack)
            {
                continue;
            }
            selectable.push_back(&kernel);
        }
        EXPECT_EQ(selectable.size(), Traits::SELECTABLE_INSTANCES);
        EXPECT_EQ(helpers, Traits::HELPER_INSTANCES);

        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        std::set<std::string> covered;
        size_t executions = 0;
        unsigned int seed = 101;
        for(const auto& graphCase : Traits::graphs())
        {
            SCOPED_TRACE(graphCase.name);
            auto reference = makeReference(variant, graphCase.problem, seed++);
            // A pinned build still counts the packs' candidates before knob filtering.
            const auto candidates = enumeratedCandidates(variant.dtype, graphCase.problem);
            std::map<std::string, size_t> refused;
            std::map<std::string, size_t> served;
            for(const auto* kernel : selectable)
            {
                if(!kernel->capabilityAdmits(graphCase.problem))
                {
                    continue;
                }
                if(coldRefused(*kernel, graphCase.problem))
                {
                    ++refused[kernel->variant];
                    continue;
                }
                const auto outcome = pinAndVerify(
                    variant, graphCase.problem, *kernel, reference, recorder, candidates);
                if(outcome != PinOutcome::SERVED)
                {
                    continue;
                }
                ++executions;
                covered.insert(kernel->id);
                ++served[kernel->variant];
            }
            for(const auto& name : Traits::variants())
            {
                EXPECT_LE(served[name], count(graphCase, variant.dtype, name)) << name;
                EXPECT_GE(served[name] + refused[name], count(graphCase, variant.dtype, name))
                    << name;
            }
        }

        std::vector<std::string> missing;
        for(const auto* kernel : selectable)
        {
            // A refused instance may serve only graphs the cold-refusal table covers.
            if(covered.count(kernel->id) == 0
               && conv_cold_refusal::refusedIds().count(kernel->id) == 0)
            {
                missing.push_back(kernel->name);
            }
        }
        EXPECT_TRUE(missing.empty()) << missing.size() << " instance(s) never ran, first "
                                     << (missing.empty() ? "" : missing.front());
        std::cout << "[ dgrad    ] " << variant.name << ": " << covered.size() << " of "
                  << selectable.size() << " instances ran, " << executions
                  << " pinned executions checked against the CPU reference\n";
    }

    /// The native-NCHW kernels (layout NCHW, kernel_family 2, direct_variant "none"), which
    /// everyInstanceMatchesCpuReference leaves out: they serve graphs whose operands are
    /// all NCHW. Each one of the dtype whose baked geometry @p graphs admit is pinned on
    /// that graph (every operand NCHW), and each plan the engine builds must select it and
    /// match the CPU reference with dX poisoned and guarded. Every graph must be served by
    /// at least one native kernel. The engine judges the channel and spatial rules, so a
    /// kernel it declines for a graph is not a failure; at least @p minimumKernelsRun
    /// distinct native kernels must run, so a new engine refusal that drops shipped
    /// kernels does fail.
    void everyNativeInstanceServingAGraphMatchesCpuReference(const DgradVariant& variant,
                                                             const std::vector<DgradGraph>& graphs,
                                                             size_t minimumKernelsRun)
    {
        const auto& catalog = shippedCatalog();
        ASSERT_FALSE(catalog.kernels.empty()) << "the shipped dgrad bundle was not found";
        std::vector<const CatalogKernel*> natives;
        for(const auto& kernel : catalog.kernels)
        {
            if(kernel.dtype == dtypeToken(variant.dtype) && kernel.family == HELPER_FAMILY
               && kernel.variant == "none"
               && kernel.name.find("_nchw_native_") != std::string::npos)
            {
                natives.push_back(&kernel);
            }
        }
        ASSERT_FALSE(natives.empty()) << "no native NCHW kernel in the shipped dgrad bundle";

        const NchwOperands all{true, true, true};
        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        std::set<std::string> covered;
        size_t executions = 0;
        unsigned int seed = 401;
        for(const auto& graphCase : graphs)
        {
            SCOPED_TRACE(graphCase.name);
            auto reference = makeReference(variant, graphCase.problem, seed++, all);
            size_t served = 0;
            // A 1-D row (H == KH == 1, no row padding) runs at its column stride
            // (foldRowStride in ConvNchwNativeDgradGeometry.hpp): rocKE's problem holds one
            // stride, so a native kernel bakes the column stride twice.
            auto baked = graphCase.problem;
            if(baked.hi == 1 && baked.y == 1 && baked.padH == 0)
            {
                baked.strideH = baked.strideW;
            }
            for(const auto* kernel : natives)
            {
                if(!kernel->capabilityAdmits(baked))
                {
                    continue;
                }
                recorder.clearLogs();
                const auto graph = buildGraph(variant.dtype, graphCase.problem, 16, all);
                auto knobs = kernel->knobs;
                knobs.push_back(benchmarkingKnob(false));
                const auto error = tryBuild(*graph, knobs);
                if(!error.empty())
                {
                    EXPECT_TRUE(knobsUnsatisfiable(error, recorder))
                        << kernel->name << ": " << error << "\n"
                        << recorder.getRecordedLogsAsString();
                    continue;
                }
                if(selectedKernel(recorder) != kernel->id)
                {
                    ADD_FAILURE() << kernel->name << " pinned, but '" << selectedKernel(recorder)
                                  << "' selected: " << recorder.getRecordedLogsAsString();
                    continue;
                }
                const auto partsBefore = ::testing::UnitTest::GetInstance()
                                             ->current_test_info()
                                             ->result()
                                             ->total_part_count();
                executeAndVerify(*graph, variant.dtype, reference);
                const auto* result
                    = ::testing::UnitTest::GetInstance()->current_test_info()->result();
                for(int part = partsBefore; part < result->total_part_count(); ++part)
                {
                    if(result->GetTestPartResult(part).failed())
                    {
                        ADD_FAILURE()
                            << "wrong dX from " << kernel->name << " (" << kernel->id << ")";
                        break;
                    }
                }
                ++served;
                ++executions;
                covered.insert(kernel->id);
            }
            EXPECT_GT(served, 0U) << "no native NCHW kernel served " << graphCase.name;
            std::cout << "[ dgrad    ] " << variant.name << " " << graphCase.name << ": " << served
                      << " native NCHW kernel(s) served\n";
        }
        std::cout << "[ dgrad    ] " << variant.name << ": " << covered.size() << " of "
                  << natives.size() << " native NCHW kernels ran, " << executions
                  << " pinned executions checked against the CPU reference\n";
        EXPECT_GE(covered.size(), minimumKernelsRun)
            << "fewer native NCHW kernels ran than the graphs covered before";
    }

    /// The rungs packGraphOf climbs for a kernel the engine declines: channels (each side,
    /// ungrouped) and the input's extent. 64 serves most; split-C needs 64 channels per
    /// slab, the rr kernels an even (256) or odd (192) count of 64-channel chunks, and the
    /// rr chunk kernels at least 256 channels over 4096 output pixels.
    static constexpr std::array<std::pair<int64_t, int64_t>, 4> PACK_GRAPH_RUNGS{
        {{64, 16}, {256, 16}, {192, 16}, {256, 48}}};

    /// The graph a pack-carried kernel's baked capability names at @p rung of
    /// PACK_GRAPH_RUNGS: its filter, stride, padding and dilation (a runtime 0 filter is 3x3
    /// p1, a runtime stride or dilation 1), the rung's channels each side (grouped 4 ways at
    /// baked per-group channels, depthwise at 1/1), on a batch of 2 at the rung's extent.
    static DgradProblem packGraphOf(const CatalogKernel& kernel, size_t rung)
    {
        const auto [channels, extent] = PACK_GRAPH_RUNGS.at(rung);
        DgradProblem problem;
        problem.n = 2;
        problem.hi = extent;
        problem.wi = extent;
        const auto or1 = [](int64_t baked) { return baked > 0 ? baked : int64_t{1}; };
        problem.y = kernel.filterH > 0 ? kernel.filterH : 3;
        problem.x = kernel.filterW > 0 ? kernel.filterW : 3;
        problem.padH = kernel.filterH > 0 ? kernel.padH : 1;
        problem.padW = kernel.filterW > 0 ? kernel.padW : 1;
        problem.strideH = or1(kernel.strideH);
        problem.strideW = or1(kernel.strideW);
        problem.dilationH = or1(kernel.dilationH);
        problem.dilationW = or1(kernel.dilationW);
        problem.c = channels;
        problem.k = channels;
        problem.groups = 1;
        if(kernel.cpg > 0 || kernel.kpg > 0)
        {
            const auto cpg = kernel.cpg > 0 ? kernel.cpg : 16;
            const auto kpg = kernel.kpg > 0 ? kernel.kpg : 16;
            problem.groups = cpg == 1 && kpg == 1 ? 64 : 4;
            problem.c = cpg * problem.groups;
            problem.k = kpg * problem.groups;
        }
        return problem;
    }

    static std::vector<int64_t> problemKey(const DgradProblem& p)
    {
        return {p.n,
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
                p.groups};
    }

    /// Every pack-carried (non-helper) kernel of the dtype, which everyInstanceMatches-
    /// CpuReference leaves out, pinned on the graph its baked capability names (packGraphOf),
    /// with every operand in its own layout and, where the engine declines that, in the
    /// other; a kernel declined on both climbs to the next rung. Each plan the engine builds
    /// must select the kernel (or a sibling with every knob equal) and match the CPU
    /// reference with dX poisoned and guarded. Coverage is the pinned kernel's own: a run a
    /// sibling served counts for no pack, launch shape, family or flip layout (it would
    /// otherwise hide a pack whose own kernels never serve). The engine judges the channel and spatial
    /// rules, so a declined kernel is not a failure; but every pack and every launch shape
    /// (the named launches of the multi-launch kernels) must run at least once, each
    /// multi-launch family (kernel_family and launches, e.g. the split-C reduce into an
    /// NCHW or an NHWC dX) with operands in both layouts -- a multi-launch kernel
    /// that ran in one layout is also pinned in the other until its family has --, a
    /// forward kernel serving dgrad on the filter the prep launch flips must run with
    /// operands in each layout those kernels carry, and at least @p minimumKernelsRun
    /// distinct kernels must run, so a new engine refusal that drops shipped kernels fails.
    void everyPackInstanceServingItsGraphMatchesCpuReference(const DgradVariant& variant,
                                                             size_t minimumKernelsRun)
    {
        const auto& catalog = shippedCatalog();
        ASSERT_FALSE(catalog.kernels.empty()) << "the shipped dgrad bundle was not found";
        std::vector<const CatalogKernel*> pending;
        std::set<std::string> packs;
        std::set<std::string> shapes;
        std::set<std::string> flipLayouts;
        // A multi-launch family: its kernel_family and named launches, and the operand
        // layout it ran with.
        const auto familyKey = [](const CatalogKernel& kernel, bool nchw) {
            return std::to_string(kernel.family) + " " + kernel.launches
                   + (nchw ? " on NCHW" : " on NHWC");
        };
        std::set<std::string> families;
        // A forward kernel of one launch that does not transpose its own filter (no wt)
        // reads the filter the merged ConvNchwPrep launch flips (FLIP_SWAP).
        const auto flips = [](const CatalogKernel& kernel) {
            return kernel.label.rfind("fwd-", 0) == 0 && kernel.launches.empty()
                   && kernel.label.find("-wt=true") == std::string::npos;
        };
        for(const auto& kernel : catalog.kernels)
        {
            if(!kernel.pack || kernel.dtype != dtypeToken(variant.dtype)
               || kernel.family == HELPER_FAMILY)
            {
                continue;
            }
            pending.push_back(&kernel);
            packs.insert(kernel.packName);
            shapes.insert(kernel.launches);
            if(!kernel.launches.empty())
            {
                families.insert(familyKey(kernel, true));
                families.insert(familyKey(kernel, false));
            }
            if(flips(kernel))
            {
                flipLayouts.insert(kernel.layout);
            }
        }
        ASSERT_FALSE(packs.empty()) << "no pack-carried kernel in the shipped dgrad bundle";
        const auto candidates = pending.size();

        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        std::set<std::string> covered;
        std::map<std::string, size_t> perPack;
        std::set<std::string> ranShapes;
        std::set<std::string> ranFlipLayouts;
        std::set<std::string> ranFamilies;
        std::set<std::string> bySibling;
        size_t executions = 0;
        unsigned int seed = 701;
        for(size_t rung = 0; rung < PACK_GRAPH_RUNGS.size() && !pending.empty(); ++rung)
        {
            // Grouped by graph, so each graph's references are built once; a kernel whose
            // graph this rung does not change was declined on it already.
            std::map<std::vector<int64_t>, std::vector<const CatalogKernel*>> graphs;
            for(const auto* kernel : pending)
            {
                const auto key = problemKey(packGraphOf(*kernel, rung));
                if(rung == 0 || key != problemKey(packGraphOf(*kernel, rung - 1)))
                {
                    graphs[key].push_back(kernel);
                }
            }
            std::set<const CatalogKernel*> served;
            for(const auto& [key, kernels] : graphs)
            {
                const auto problem = packGraphOf(*kernels.front(), rung);
                SCOPED_TRACE(kernels.front()->name + " rung " + std::to_string(rung));
                std::map<bool, Reference> references;
                for(const auto* kernel : kernels)
                {
                    const bool own = kernel->layout == "NCHW";
                    bool ran = false;
                    for(const bool nchw : {own, !own})
                    {
                        // A kernel that ran goes on to the other layout only while its
                        // multi-launch family has not run there.
                        if(ran
                           && (kernel->launches.empty()
                               || ranFamilies.count(familyKey(*kernel, nchw)) > 0))
                        {
                            break;
                        }
                        const NchwOperands operands{nchw, nchw, nchw};
                        recorder.clearLogs();
                        const auto graph = buildGraph(variant.dtype, problem, 16, operands);
                        auto knobs = kernel->knobs;
                        knobs.push_back(benchmarkingKnob(false));
                        const auto error = tryBuild(*graph, knobs);
                        if(!error.empty())
                        {
                            EXPECT_TRUE(knobsUnsatisfiable(error, recorder))
                                << kernel->name << ": " << error << "\n"
                                << recorder.getRecordedLogsAsString();
                            continue;
                        }
                        served.insert(kernel);
                        // Kernels that differ only in what no knob names share every knob;
                        // the engine may serve the pin with a sibling.
                        const auto* selected = catalog.find(selectedKernel(recorder));
                        const auto sameKnobs = [&] {
                            return std::equal(selected->knobs.begin(),
                                              selected->knobs.end(),
                                              kernel->knobs.begin(),
                                              kernel->knobs.end(),
                                              [](const auto& lhs, const auto& rhs) {
                                                  return lhs.knobId() == rhs.knobId()
                                                         && lhs.value() == rhs.value();
                                              });
                        };
                        if(selected == nullptr || !sameKnobs())
                        {
                            ADD_FAILURE()
                                << kernel->name << " pinned, but '" << selectedKernel(recorder)
                                << "' selected: " << recorder.getRecordedLogsAsString();
                            break;
                        }
                        if(references.count(nchw) == 0)
                        {
                            references.emplace(nchw,
                                               makeReference(variant, problem, seed++, operands));
                        }
                        const auto partsBefore = ::testing::UnitTest::GetInstance()
                                                     ->current_test_info()
                                                     ->result()
                                                     ->total_part_count();
                        executeAndVerify(*graph, variant.dtype, references.at(nchw));
                        const auto* result
                            = ::testing::UnitTest::GetInstance()->current_test_info()->result();
                        for(int part = partsBefore; part < result->total_part_count(); ++part)
                        {
                            if(result->GetTestPartResult(part).failed())
                            {
                                ADD_FAILURE()
                                    << "wrong dX from " << selected->name << " (" << selected->id
                                    << ") on " << (nchw ? "NCHW" : "NHWC") << " operands";
                                break;
                            }
                        }
                        ++executions;
                        ran = true;
                        if(selected->id != kernel->id)
                        {
                            bySibling.insert(kernel->name);
                            continue;
                        }
                        if(covered.insert(kernel->id).second)
                        {
                            ++perPack[kernel->packName];
                        }
                        ranShapes.insert(kernel->launches);
                        if(flips(*kernel))
                        {
                            ranFlipLayouts.insert(nchw ? "NCHW" : "NHWC");
                        }
                        if(!kernel->launches.empty())
                        {
                            ranFamilies.insert(familyKey(*kernel, nchw));
                        }
                    }
                }
            }
            pending.erase(std::remove_if(pending.begin(),
                                         pending.end(),
                                         [&](const auto* kernel) { return served.count(kernel); }),
                          pending.end());
        }
        for(const auto& pack : packs)
        {
            EXPECT_GT(perPack[pack], 0U) << "no kernel of the " << pack << " pack ran";
            std::cout << "[ dgrad    ] " << variant.name << " pack " << pack << ": "
                      << perPack[pack] << " kernel(s) ran\n";
        }
        for(const auto& shape : shapes)
        {
            EXPECT_EQ(ranShapes.count(shape), 1U)
                << "no kernel launching '" << (shape.empty() ? "one kernel" : shape) << "' ran";
        }
        for(const auto& family : families)
        {
            EXPECT_EQ(ranFamilies.count(family), 1U)
                << "no kernel of the multi-launch family (kernel_family, launches) " << family
                << " operands ran";
        }
        for(const auto& layout : flipLayouts)
        {
            EXPECT_EQ(ranFlipLayouts.count(layout), 1U)
                << "no forward kernel served dgrad on a prep-flipped filter with " << layout
                << " operands";
        }
        std::cout << "[ dgrad    ] " << variant.name << ": " << covered.size() << " of "
                  << candidates << " pack kernels ran, " << bySibling.size()
                  << " pin(s) served by a sibling, " << executions
                  << " pinned executions checked against the CPU reference\n";
        EXPECT_GE(covered.size(), minimumKernelsRun)
            << "fewer pack kernels ran than their graphs covered before";
    }

    /// A native NCHW kernel that stages its filter in the workspace, pinned on @p problem
    /// (every operand NCHW): a missing workspace, one 8 bytes off alignment (launchNative's
    /// own error text) and one over dY are refused before any kernel runs; the aligned
    /// workspace then serves the graph. The first native kernel of the
    /// dtype that the engine plans for @p problem with a workspace is the one checked.
    void aStagedNativeKernelRefusesAMissingMisalignedOrOverlappingWorkspace(
        const DgradVariant& variant, const DgradProblem& problem)
    {
        const auto& catalog = shippedCatalog();
        ASSERT_FALSE(catalog.kernels.empty()) << "the shipped dgrad bundle was not found";
        const NchwOperands all{true, true, true};
        const ScopedPluginLogCapture capture(this);
        auto& recorder = capture.recorder();
        auto reference = makeReference(variant, problem, 503, all);
        std::shared_ptr<Graph> graph;
        int64_t workspaceSize = 0;
        std::string pinned;
        for(const auto& kernel : catalog.kernels)
        {
            if(kernel.dtype != dtypeToken(variant.dtype) || kernel.family != HELPER_FAMILY
               || kernel.variant != "none" || kernel.name.find("_nchw_native_") == std::string::npos
               || !kernel.capabilityAdmits(problem))
            {
                continue;
            }
            recorder.clearLogs();
            graph = buildGraph(variant.dtype, problem, 16, all);
            auto knobs = kernel.knobs;
            knobs.push_back(benchmarkingKnob(false));
            if(!tryBuild(*graph, knobs).empty() || selectedKernel(recorder) != kernel.id)
            {
                continue;
            }
            ASSERT_EQ(graph->get_workspace_size(workspaceSize).code, ErrorCode::OK);
            if(workspaceSize > 0)
            {
                pinned = kernel.name;
                break;
            }
        }
        ASSERT_FALSE(pinned.empty()) << "no native NCHW kernel stages its filter on this graph";
        SCOPED_TRACE(pinned);
        auto buffers = reference.gpu->toDeviceVariantPack();
        const std::string unaligned = "native NCHW requires a workspace aligned to 16 bytes";
        const auto missing = graph->execute(_handle, buffers, nullptr);
        EXPECT_NE(missing.code, ErrorCode::OK) << "a null workspace";
        void* workspace = nullptr;
        ASSERT_EQ(hipMalloc(&workspace, static_cast<size_t>(workspaceSize) + 16), hipSuccess);
        const std::unique_ptr<void, hipError_t (*)(void*)> workspaceOwner(workspace, hipFree);
        const auto misaligned = graph->execute(_handle, buffers, static_cast<char*>(workspace) + 8);
        EXPECT_NE(misaligned.code, ErrorCode::OK) << "a workspace 8 bytes off alignment";
        EXPECT_NE(misaligned.err_msg.find(unaligned), std::string::npos) << misaligned.err_msg;
        // A workspace over dY: the filter staging would write it before the conv reads it.
        const auto overlapping = graph->execute(_handle, buffers, buffers.at(DY_UID));
        EXPECT_NE(overlapping.code, ErrorCode::OK) << "a workspace over dY";
        EXPECT_NE(overlapping.err_msg.find("requires a workspace that overlaps no gradient, "
                                           "filter, or input-gradient tensor"),
                  std::string::npos)
            << overlapping.err_msg;
        // The refusals launched nothing; the aligned workspace still serves the graph.
        const auto served = graph->execute(_handle, buffers, workspace);
        EXPECT_EQ(served.code, ErrorCode::OK) << served.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
    }

    ScopedTestCacheDir _cacheDir{Traits::CACHE_TAG, ScopedTestCacheDir::Scope::TEST};
    ScopedEnvironmentVariableSetter _forceBenchmarking{"HIPDNN_FORCE_BENCHMARKING", ""};
    ScopedEnvironmentVariableSetter _cacheEnabled{"HIPDNN_DISABLE_CACHE", ""};
    ScopedEnvironmentVariableSetter _shortlistLimit{
        hipdnn_plugin_sdk::INGESTOR_SHORTLIST_LIMIT_ENV_NAME, ""};
    std::string _arch;
    void* _workspace = nullptr;
    size_t _workspaceSize = 0;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration::conv_dgrad_aot_test
