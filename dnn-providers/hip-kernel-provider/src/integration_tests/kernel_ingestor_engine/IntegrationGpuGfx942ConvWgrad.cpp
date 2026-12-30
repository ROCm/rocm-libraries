// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX942_CONV_WGRAD_AOT)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PathSanitizer.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/ConvolutionWgradAttributes.hpp>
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

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"
#include "ScopedPluginLogCapture.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradGeometry.hpp"

// ---- hipkernel:Gfx942ConvWgradAot: the shipped wgrad catalog on the GPU ----
//
// The wgrad sibling of IntegrationGpuGfx950ConvDgrad.cpp. The engine ships the pruned cover
// of the rocKE wgrad sweep that the measured fast-rank sweep kept
// (IngestorGenerator/configs/gfx942_conv_wgrad_aot_{fp16,bf16}.instances.json):
// shape-generic implicit-GEMM instances (kernel_family 0, which bake no geometry at all and
// therefore admit every problem of their dtype -- unlike dgrad there is no tilde/halo/patch
// capability to gate on) and, of the direct wgrad pipelines the packaged launch can run
// (kernel_family 1), the direct_wgrad_dw_cols instances only, plus the helpers
// (kernel_family 2: the direct_wgrad_fold of the folded pipelines and the
// direct_wgrad_ws_reduce Stage 2 of the two-stage implicit-GEMM instances) the engine never
// offers as candidates.
//
// Unlike dgrad's suite, this one does not hardcode a per-graph instance census against the
// Python builder: because an implicit-GEMM wgrad instance bakes nothing, "how many catalog
// instances serve graph G" is computed here directly from the shipped catalog's own baked
// fields (the same predicate the native kernel matcher applies), not restated as a literal.
// The graph set is small, but every selectable catalog instance is admitted by at least one
// of its graphs (the stem graph reaches the two bf16 direct_wgrad_dw_cols instances, which
// bake C = 3, 11x11, pad 5), and the catalog suite below fails unless each one runs.
//
// The UED knobs make every per-graph candidate tuple unique, so pinning all of a kernel's
// knobs selects exactly that kernel. Each pinned instance runs with dW poisoned (NaN)
// beforehand and is checked against CpuReferenceGraphExecutor.
//
// The bundle's native-NCHW packs (make_conv_nchw_native_kdp.py: layout NCHW, kernel_family
// 2 like the helpers, direct_variant "none") serve all-NCHW graphs only; the catalog suite
// pins each one on a graph its plan (ConvNchwNativeWgradGeometry.hpp) accepts.

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_test_sdk::utilities;
namespace ingestor = hipdnn_plugin_sdk::ingestor;

namespace
{

constexpr const char* ENGINE_NAME = "hipkernel:Gfx942ConvWgradAot";
constexpr const char* DESCRIPTOR_PREFIX = "gfx942_conv_wgrad_aot";
constexpr const char* KERNEL_FAMILY_KNOB = "kernel_family";
constexpr const char* DIRECT_VARIANT_KNOB = "direct_variant";
constexpr int64_t IMPLICIT_GEMM_FAMILY = 0;
constexpr int64_t DIRECT_FAMILY = 1;
constexpr int64_t HELPER_FAMILY = 2;
/// Every direct_variant a selectable kernel carries, "none" being implicit GEMM: the
/// packaged wgrad direct pipelines of builders/common/convolution_backward_filter_gfx942.py
/// (AOT_WGRAD_DIRECT_ALGORITHMS), less the helpers, which never serve a problem.
constexpr std::array<const char*, 8> VARIANTS{"none",
                                              "direct_wgrad",
                                              "direct_wgrad_tiled",
                                              "direct_wgrad_dw",
                                              "direct_wgrad_dw_cols",
                                              "direct_wgrad_dw_mfma",
                                              "direct_wgrad_gather",
                                              "direct_wgrad_grouped_mfma"};
constexpr size_t BENCHMARK_LIMIT = 32;

template <size_t Count>
bool among(const std::array<const char*, Count>& names, const std::string& name)
{
    return std::find_if(
               names.begin(), names.end(), [&](const char* entry) { return name == entry; })
           != names.end();
}

/// Whether a plan build failed because no candidate carries the requested knob values: the
/// frontend checks each value against the values the engine advertises for the graph, and
/// the engine checks the combination.
bool knobsUnsatisfiable(const std::string& error, const LogRecorderBase& recorder)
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

constexpr int64_t X_UID = 1;
constexpr int64_t DY_UID = 2;
constexpr int64_t DW_UID = 3;

/// Which of dY, X and dW a graph stores packed NCHW (dW as KCYX) rather than NHWC.
using NchwOperands = std::array<bool, 3>;

/// Packed strides of hipDNN [outer, channels, H, W] @p dims: NCHW order when @p nchw, else
/// channels innermost (NHWC, or KYXC for a filter).
std::vector<int64_t> packedStrides(const std::array<int64_t, 4>& dims, bool nchw)
{
    const auto [n, c, h, w] = dims;
    if(nchw)
    {
        return {c * h * w, h * w, w, 1};
    }
    return {c * h * w, 1, w * c, c};
}

struct WgradProblem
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
    // hipDNN carries no group attribute: groups = X channels / dW dims[1].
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

struct WgradGraph
{
    std::string name;
    WgradProblem problem;
};

// N is 2 wherever the kernel's grid allows it, so a write past the last dW row lands in the
// next one and fails. Dense unit stride, strided, dilated, a nonsquare filter, several
// group/channel shapes, and the depthwise C = 3 11x11 pad-5 stem the shipped direct
// instances bake (Wo 32: a multiple of their 16-column strip, and W*C of 8), and a
// pointwise problem whose reduction (N * Ho * Wo) reaches ACC_F64_REDUCTION, the only one
// the f64-accumulator instances serve. Together they admit every selectable catalog
// instance; see the file header.
// clang-format off
const std::vector<WgradGraph>& wgradGraphs()
{
    static const std::vector<WgradGraph> s_graphs{
        {"Dense", {2, 32, 32, 14, 14, 3, 3, 1, 1, 1, 1, 1, 1, 1}},
        {"Strided", {2, 32, 48, 15, 13, 3, 3, 2, 2, 1, 1, 1, 1, 1}},
        {"Dilated2", {2, 32, 32, 15, 17, 3, 3, 1, 1, 2, 2, 2, 2, 1}},
        {"NonsquareFilterStride1x2", {2, 24, 40, 11, 17, 3, 5, 1, 2, 1, 2, 1, 1, 1}},
        {"PointwiseStride2", {2, 32, 64, 14, 13, 1, 1, 2, 2, 0, 0, 1, 1, 1}},
        {"GroupedG4", {2, 64, 96, 13, 13, 3, 3, 1, 1, 1, 1, 1, 1, 4}},
        {"DepthwiseLikeG32", {2, 32, 32, 14, 15, 3, 3, 1, 1, 1, 1, 1, 1, 32}},
        {"C16K20", {2, 16, 20, 11, 13, 3, 3, 1, 1, 1, 1, 1, 1, 1}},
        {"Filter1x7", {2, 128, 128, 9, 17, 1, 7, 1, 1, 0, 3, 1, 1, 1}},
        {"HaloWo32", {2, 128, 128, 12, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1}},
        {"StemC3Filter11x11G3", {2, 3, 3, 32, 32, 11, 11, 1, 1, 5, 5, 1, 1, 3}},
        {"LongReduction", {2, 16, 16, 1024, 1024, 1, 1, 1, 1, 0, 0, 1, 1, 1}},
    };
    return s_graphs;
}
// clang-format on

struct WgradVariant
{
    std::string name;
    DataType dtype;
    /// Index into wgradGraphs(); the catalog suite runs every graph and leaves it empty.
    std::optional<size_t> graph;
};

// gtest prints a parameter on failure; the name says everything about it.
// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const WgradVariant& variant, std::ostream* stream)
{
    *stream << variant.name;
}

std::string dtypeSuffix(DataType dtype)
{
    return dtype == DataType::HALF ? "Fp16" : "Bf16";
}

std::string dtypeToken(DataType dtype)
{
    return dtype == DataType::HALF ? "fp16" : "bf16";
}

std::vector<WgradVariant> graphVariants()
{
    std::vector<WgradVariant> variants;
    for(size_t index = 0; index < wgradGraphs().size(); ++index)
    {
        for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
        {
            variants.push_back({wgradGraphs()[index].name + dtypeSuffix(dtype), dtype, index});
        }
    }
    return variants;
}

/// The wgrad graph of @p problem; @p computeType is FLOAT for every graph the engine plans
/// and DOUBLE for the CPU reference's.
std::shared_ptr<Graph> buildWgradGraph(DataType dtype,
                                       const WgradProblem& problem,
                                       const NchwOperands& nchw = {},
                                       DataType computeType = DataType::FLOAT)
{
    auto graph = std::make_shared<Graph>();
    graph->set_name("gfx942_conv_wgrad")
        .set_io_data_type(dtype)
        .set_intermediate_data_type(dtype)
        .set_compute_data_type(computeType);

    // X [N, C, Hi, Wi] stored NHWC (or NCHW).
    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(X_UID)
        .set_name("X")
        .set_dim({problem.n, problem.c, problem.hi, problem.wi})
        .set_stride(packedStrides({problem.n, problem.c, problem.hi, problem.wi}, nchw[1]))
        .set_data_type(dtype);
    const auto ho = problem.ho();
    const auto wo = problem.wo();
    // dY [N, K, Ho, Wo] stored NHWK (or NKHW).
    const auto dy = std::make_shared<TensorAttributes>();
    dy->set_uid(DY_UID)
        .set_name("DY")
        .set_dim({problem.n, problem.k, ho, wo})
        .set_stride(packedStrides({problem.n, problem.k, ho, wo}, nchw[0]))
        .set_data_type(dtype);

    ConvWgradAttributes attributes;
    attributes.set_name("gfx942_conv_wgrad")
        .set_padding({problem.padH, problem.padW})
        .set_stride({problem.strideH, problem.strideW})
        .set_dilation({problem.dilationH, problem.dilationW});
    const auto dw = graph->conv_wgrad(dy, x, attributes);
    // dW [K, C/groups, Y, X] stored KYXC (or KCYX) over the group's channels.
    const auto cpg = problem.cpg();
    dw->set_uid(DW_UID)
        .set_name("DW")
        .set_dim({problem.k, cpg, problem.y, problem.x})
        .set_stride(packedStrides({problem.k, cpg, problem.y, problem.x}, nchw[2]))
        .set_output(true)
        .set_data_type(dtype);
    return graph;
}

KnobSetting benchmarkingKnob(bool enabled)
{
    return KnobSetting(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME, int64_t{enabled ? 1 : 0});
}

/// The kernel id following @p marker in the last log that carries it, or empty.
std::string loggedKernel(const LogRecorderBase& recorder, const std::string& marker)
{
    std::string kernel;
    for(const auto& log : recorder.getRecordedLogs())
    {
        const auto at = log.message.find(marker);
        if(at == std::string::npos)
        {
            continue;
        }
        const auto begin = at + marker.size();
        kernel = log.message.substr(begin, log.message.find(' ', begin) - begin);
    }
    return kernel;
}

std::string selectedKernel(const LogRecorderBase& recorder)
{
    return loggedKernel(recorder, "' selected kernel ");
}

std::string servedKernel(const LogRecorderBase& recorder)
{
    return loggedKernel(recorder, "' served kernel ");
}

std::string canonicalUuid(const std::string& text)
{
    return ingestor::toString(hipdnn_flatbuffers_sdk::utilities::parseUuid(text));
}

// ---- The shipped catalog, read from the product tree main() loads ----

/// One kernel of the shipped wgrad bundle: what the test needs to pin it and to know which
/// graphs it could serve. An implicit-GEMM kernel bakes none of the geometry fields below
/// (they read 0, the KMD's builder_default for a non-direct kernel), so it admits every
/// problem of its dtype; a direct or helper kernel bakes every one of them.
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
    /// The instance its metadata describes, as the engine parses it (std::nullopt for
    /// a helper or a malformed one).
    std::optional<hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad::AotInstance>
        instance;
    /// Every UED knob, at the kernel's value (an ordinal for a string field).
    std::vector<KnobSetting> knobs;
    /// A native-NCHW kernel (layout NCHW, kernel_family 2, direct_variant "none"): its
    /// instance_id, the split it is catalogued at and the launches it packages.
    bool native = false;
    std::string label;
    int64_t splitK = 0;
    std::set<std::string> launches;

    /// Whether the engine plans @p problem on this kernel: the pack's own geometry
    /// (Gfx942ConvWgradGeometry.hpp, golden-tested against rocKE's adapter) decides, so
    /// every admission rule -- capability, group merge, vector widths, split-K -- counts.
    bool capabilityAdmits(const WgradProblem& problem) const
    {
        namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad;
        if(!instance)
        {
            return false;
        }
        const wgrad::Problem p{problem.n,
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
                               problem.groups,
                               dtype == "bf16" ? wgrad::ElementType::BF16
                                               : wgrad::ElementType::FP16,
                               false};
        return wgrad::instancePlan(p, *instance).has_value() && !refusedOnLongReduction(p);
    }

    /// Whether the engine's candidate filter drops this kernel on @p p by the long-reduction
    /// numerics rule (wgrad::refusedOnLongReduction over N * Ho * Wo).
    bool refusedOnLongReduction(
        const hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad::Problem& p) const
    {
        namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad;
        if(!instance || !instance->implicit)
        {
            return false;
        }
        auto oneImage = p;
        oneImage.n = 1;
        const auto g = wgrad::deriveGeometry(oneImage);
        return g && wgrad::refusedOnLongReduction(*instance->implicit, p.n * g->ho * g->wo);
    }

    /// Whether the engine's plan for @p problem on this kernel, with the operands @p nchw
    /// marks NCHW (dY, X, dW), ends in the workspace fold on a staged KCYX dW that the
    /// fused ConvNchwTail replaces: the conditions Gfx942ConvWgradNative's prepareFoldTail
    /// reads (the last step the WS_REDUCE helper, a tail source over the staged dW, and a
    /// tail plan within its limits), over the same staging stagingOf lays out.
    bool foldsThroughTheTail(const WgradProblem& problem, const NchwOperands& nchw) const
    {
        namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad;
        namespace conv_nchw = hip_kernel_provider::kernel_ingestor_engine::conv_nchw;
        using hip_kernel_provider::kernel_ingestor_engine::conv_aot::Layout;
        if(!instance)
        {
            return false;
        }
        const bool bf16 = dtype == "bf16";
        const wgrad::Problem p{problem.n,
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
                               problem.groups,
                               bf16 ? wgrad::ElementType::BF16 : wgrad::ElementType::FP16,
                               false};
        const auto plan = wgrad::instancePlan(p, *instance);
        if(!plan || plan->steps.empty())
        {
            return false;
        }
        const auto& last = plan->steps.back();
        if(last.kernel != wgrad::PlanKernel::WS_REDUCE || last.abi != wgrad::Abi::WS_REDUCE
           || last.values.size() != wgrad::WS_REDUCE_KERNARG_NAMES.size())
        {
            return false;
        }
        const auto& g = plan->geometry;
        const auto layout = [&](size_t i) { return nchw[i] ? Layout::NCHW : Layout::NHWC; };
        const auto staging = conv_nchw::stageWgrad(
            plan->workspaceBytes(),
            {layout(0), layout(1), layout(2)},
            {p.n, p.c, p.k, g.cpg, g.ho * g.wo, p.hi * p.wi, p.y * p.x},
            {p.n * g.ho * g.wo * p.k * 2, p.n * p.hi * p.wi * p.c * 2, g.dwElements * 2});
        const int64_t replicas = instance->implicit
                                     ? wgrad::effectiveWsReplicas(*instance->implicit)
                                     : wgrad::CAST_WS_REPLICAS;
        const auto source = conv_nchw::wgradFoldTailSource(
            staging, replicas, last.values[0], last.values[1], last.values[4], bf16);
        return source && conv_nchw::planTail(staging, *source);
    }
};

/// intField / stringField over a kernel's KDP metadata, as parseAotInstance reads it.
struct JsonMetadata
{
    const nlohmann::json& fields;
    std::vector<std::string> strings;

    explicit JsonMetadata(const nlohmann::json& f)
        : fields(f)
    {
    }

    std::optional<int64_t> intField(std::string_view name) const
    {
        const auto found = fields.find(std::string(name));
        if(found == fields.end() || !found->is_number_integer())
        {
            return std::nullopt;
        }
        return found->get<int64_t>();
    }

    const std::string* stringField(std::string_view name) const
    {
        const auto found = fields.find(std::string(name));
        if(found == fields.end() || !found->is_string())
        {
            return nullptr;
        }
        return found->get_ptr<const std::string*>();
    }
};

struct WgradCatalog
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

    /// How many kernels of @p dtype admit @p problem, per direct_variant (VARIANTS order).
    std::array<size_t, VARIANTS.size()> counts(const std::string& dtype,
                                               const WgradProblem& problem) const
    {
        std::array<size_t, VARIANTS.size()> result{};
        for(const auto& kernel : kernels)
        {
            if(kernel.dtype != dtype || kernel.family == HELPER_FAMILY
               || !kernel.capabilityAdmits(problem))
            {
                continue;
            }
            for(size_t i = 0; i < VARIANTS.size(); ++i)
            {
                if(kernel.variant == VARIANTS[i])
                {
                    ++result[i];
                    break;
                }
            }
        }
        return result;
    }

    size_t total(const std::string& dtype, const WgradProblem& problem) const
    {
        size_t sum = 0;
        for(const auto count : counts(dtype, problem))
        {
            sum += count;
        }
        return sum;
    }
};

nlohmann::json readJson(const std::filesystem::path& path)
{
    std::ifstream stream(path);
    return nlohmann::json::parse(stream);
}

/// The shipped wgrad bundle under HIPDNN_DESCRIPTOR_RUNTIME_DIR, read once. Empty when it
/// is not there (e.g. no kdp.json/compiled artifacts were packaged for this build, which is
/// expected until the Phase 6 GPU session produces and DVC-registers them).
const WgradCatalog& shippedCatalog()
{
    static const WgradCatalog s_catalog = [] {
        WgradCatalog catalog;
        const std::filesystem::path root
            = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR");
        std::error_code error;
        if(root.empty() || !std::filesystem::is_directory(root, error))
        {
            return catalog;
        }
        const std::string kmdName = std::string(DESCRIPTOR_PREFIX) + ".kmd.json";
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
        const auto ued
            = readJson(catalog.directory / (std::string(DESCRIPTOR_PREFIX) + ".ued.json"));
        std::vector<std::pair<std::string, nlohmann::json>> fields;
        for(const auto& field : kmd.at("fields"))
        {
            fields.emplace_back(field.at("name").get<std::string>(),
                                field.contains("default_value") ? field.at("default_value")
                                                                : nlohmann::json());
        }

        // Every kernel's metadata with the KMD defaults filled in, in a fixed order.
        std::vector<std::pair<std::string, nlohmann::json>> documents;
        const std::string prefix = std::string(DESCRIPTOR_PREFIX) + "_";
        const std::string suffix = ".kdp.json";
        std::vector<std::filesystem::path> shards;
        // Recursive: the kdp.json shards live under the bundle's artifacts/ (DVC-pulled),
        // not directly beside the kmd.json.
        for(const auto& file :
            std::filesystem::recursive_directory_iterator(catalog.directory, error))
        {
            const auto name = file.path().filename().string();
            if(name.size() > prefix.size() + suffix.size() && name.rfind(prefix, 0) == 0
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
                nlohmann::json launches = nlohmann::json::array();
                if(kernel.contains("sources"))
                {
                    for(const auto& [launch, unused] : kernel.at("sources").items())
                    {
                        launches.push_back(launch);
                    }
                }
                metadata["__launches"] = launches;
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
            kernel.native = metadata.value("layout", std::string()) == "NCHW"
                            && kernel.family == HELPER_FAMILY && kernel.variant == "none";
            kernel.label = metadata.value("instance_id", std::string());
            kernel.splitK = metadata.value("split_k", int64_t{0});
            for(const auto& launch : metadata.at("__launches"))
            {
                kernel.launches.insert(launch.get<std::string>());
            }
            kernel.instance
                = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad::parseAotInstance(
                    JsonMetadata(metadata));
            for(const auto& knob : ued.at("knobs"))
            {
                const auto name = knob.get<std::string>();
                const auto& value = metadata.at(name);
                if(value.is_string())
                {
                    kernel.knobs.emplace_back(
                        name, catalog.ordinals.at(name).at(value.get<std::string>()));
                }
                else
                {
                    kernel.knobs.emplace_back(name, value.get<int64_t>());
                }
            }
            catalog.kernels.push_back(std::move(kernel));
        }
        return catalog;
    }();
    return s_catalog;
}

/// X and dY randomized once, dW computed once on the host; the GPU side is reused by every
/// plan of the graph, with dW poisoned before each execution.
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

} // namespace

class IntegrationGpuGfx942ConvWgrad
    : public test_utilities::IntegrationGraphVerificationHarness<float, WgradVariant>
{
protected:
    using Base = test_utilities::IntegrationGraphVerificationHarness<float, WgradVariant>;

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
               _arch, "gfx942", hipdnn_plugin_sdk::ArchMatchMode::PREFIX))
        {
            GTEST_SKIP() << "The packaged convolution family requires gfx942";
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
        return hipdnn_data_sdk::utilities::engineNameToId(ENGINE_NAME);
    }

    static const WgradGraph& graphOf(const WgradVariant& variant)
    {
        return wgradGraphs().at(variant.graph.value());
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
            return std::string("the plugin did not offer ") + ENGINE_NAME;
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
            return "the plan's engine is not " + std::string(ENGINE_NAME);
        }
        return {};
    }

    void buildAndCompile(Graph& graph, const std::vector<KnobSetting>& knobs)
    {
        const auto error = tryBuild(graph, knobs);
        ASSERT_TRUE(error.empty()) << error;
    }

    Reference makeReference(const WgradVariant& variant,
                            const WgradProblem& problem,
                            unsigned seed,
                            const NchwOperands& nchw = {})
    {
        // Any built graph of the problem in @p nchw's layouts has the same tensors as every
        // plan's graph. The CPU reference sums in double: an f32 running sum over a long
        // reduction (N * Ho * Wo) rounds dW elements near zero past the tolerance itself.
        const auto graph = buildWgradGraph(variant.dtype, problem, nchw, DataType::DOUBLE);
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
        for(const auto uid : {X_UID, DY_UID})
        {
            const auto tensorSeed = seed + static_cast<unsigned int>(uid);
            reference.gpu->randomizeTensor(uid, -1.0F, 1.0F, tensorSeed);
            reference.cpu->randomizeTensor(uid, -1.0F, 1.0F, tensorSeed);
        }
        reference.cpu->getTensor(DW_UID).fillWithSentinelValue();
        CpuReferenceGraphExecutor().execute(reference.serialized.data(),
                                            reference.serialized.size(),
                                            reference.cpu->toHostVariantPack());
        return reference;
    }

    /// Executes @p graph's plan with dW poisoned to NaN and compares dW with the reference.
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
            // 0xFF bytes are NaN in both fp16 and bf16; a direct pipeline that folds
            // partial slots through this scratch must not read a previous instance's.
            ASSERT_EQ(hipMemsetAsync(_workspace, 0xFF, _workspaceSize, _stream), hipSuccess);
        }
        // Every dW element the kernel does not write stays NaN and fails the comparison.
        reference.gpu->getTensor(DW_UID).fillWithSentinelValue();
        auto buffers = reference.gpu->toDeviceVariantPack();
        result = graph.execute(_handle, buffers, workspaceSize > 0 ? _workspace : nullptr);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        reference.gpu->getTensor(DW_UID).markDeviceModified();

        // FP32 accumulation followed by a low-precision store; inputs bounded to [-1,1].
        const float relativeTolerance = dtype == DataType::HALF ? 0.002F : 0.016F;
        const auto validator
            = createAllCloseValidator(frontendToSdkDataType(dtype), 0.001F, relativeTolerance);
        EXPECT_TRUE(validator->allClose(reference.cpu->getTensor(DW_UID),
                                        reference.gpu->getTensor(DW_UID)));
    }

    /// Pins every knob of @p kernel on a fresh graph of @p problem (@p nchw's operands packed
    /// NCHW). SERVED: the engine selected exactly that kernel and its dW matched the
    /// reference; REFUSED: no candidate satisfied the knobs; FAILED: anything else (recorded
    /// as a test failure). On NHWC operands the candidate count before knob filtering must be
    /// @p expectedBeforeFiltering; an all-NCHW graph also offers the native-NCHW kernels,
    /// which that count leaves out, so only the single pinned candidate is checked there.
    PinOutcome pinAndVerify(const WgradVariant& variant,
                            const WgradProblem& problem,
                            const CatalogKernel& kernel,
                            Reference& reference,
                            IsolatedLogRecorder& recorder,
                            size_t expectedBeforeFiltering,
                            const NchwOperands& nchw = {})
    {
        recorder.clearLogs();
        const auto graph = buildWgradGraph(variant.dtype, problem, nchw);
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
        const bool allNchw = nchw == NchwOperands{true, true, true};
        const auto expected = allNchw ? std::string("at rank 0 from 1 candidate(s) (")
                                      : "at rank 0 from 1 candidate(s) ("
                                            + std::to_string(expectedBeforeFiltering)
                                            + " before knob filtering)";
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
                ADD_FAILURE() << "wrong dW from " << kernel.name << " (" << kernel.id << ")";
                return PinOutcome::FAILED;
            }
        }
        return PinOutcome::SERVED;
    }

    /// Pins every knob of @p kernel on a graph of @p problem in @p nchw's layouts and checks
    /// dW against @p reference (made in the same layouts). False when no candidate
    /// satisfied the knobs.
    bool pinLayoutsAndVerify(const WgradVariant& variant,
                             const WgradProblem& problem,
                             const NchwOperands& nchw,
                             const CatalogKernel& kernel,
                             Reference& reference,
                             IsolatedLogRecorder& recorder)
    {
        recorder.clearLogs();
        const auto graph = buildWgradGraph(variant.dtype, problem, nchw);
        auto knobs = kernel.knobs;
        knobs.push_back(benchmarkingKnob(false));
        const auto error = tryBuild(*graph, knobs);
        if(!error.empty())
        {
            EXPECT_TRUE(knobsUnsatisfiable(error, recorder)) << kernel.name << ": " << error << "\n"
                                                             << recorder.getRecordedLogsAsString();
            return false;
        }
        EXPECT_EQ(selectedKernel(recorder), kernel.id) << recorder.getRecordedLogsAsString();
        executeAndVerify(*graph, variant.dtype, reference);
        return true;
    }

    /// Runs @p problem (its n replaced) on a batch whose dY or X passes 2 GiB with every
    /// knob of @p kernel pinned and checks dW exactly. The engine runs the compute steps
    /// once per batch slice over windows of dY and X, adding into one zeroed workspace, and
    /// the helper steps once (wgrad::batchSplitPlan). Too large for the CPU reference, so
    /// the inputs make dW exact: X is all ones and dY is zero except a few marked images,
    /// which are all ones. @p problem is unpadded and its output 8 x 8, so every dW element
    /// counts the marked images' output pixels, 4 x 64 = 256: a sum fp32 holds exactly and
    /// both 16-bit types store exactly. The marked images are the first and last of each
    /// slice: a slice reading the wrong window, or a helper folding before every slice has
    /// added, changes the count.
    void verifyBatchSlices(DataType dtype, WgradProblem problem, const CatalogKernel& kernel)
    {
        ASSERT_EQ(problem.padH, 0);
        ASSERT_EQ(problem.padW, 0);
        ASSERT_EQ(problem.groups, 1);
        const int64_t dyImageElements = problem.ho() * problem.wo() * problem.k;
        const int64_t xImageElements = problem.hi * problem.wi * problem.c;
        // The engine's slicing (wgrad::batchSliceImages): the fewest slices whose dY and X
        // windows pass the ABI, balanced.
        const int64_t i32Images
            = std::numeric_limits<int32_t>::max() / (std::max(dyImageElements, xImageElements) * 2);
        problem.n = i32Images + 4096;
        const int64_t slices = (problem.n + i32Images - 1) / i32Images;
        const int64_t sliceImages = (problem.n + slices - 1) / slices;
        ASSERT_EQ(slices, 2);
        const std::vector<int64_t> marked{0, sliceImages - 1, sliceImages, problem.n - 1};

        const ScopedPluginLogCapture capture(this);
        const auto& recorder = capture.recorder();
        const auto graph = buildWgradGraph(dtype, problem);
        auto knobs = kernel.knobs;
        knobs.push_back(benchmarkingKnob(false));
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, knobs));
        ASSERT_EQ(selectedKernel(recorder), kernel.id) << recorder.getRecordedLogsAsString();
        int64_t workspaceSize = 0;
        auto result = graph->get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        const auto xBytes = static_cast<size_t>(problem.n * xImageElements * 2);
        const auto dyBytes = static_cast<size_t>(problem.n * dyImageElements * 2);
        const auto dwElements
            = static_cast<size_t>(problem.k * problem.cpg() * problem.y * problem.x);
        const hipdnn_data_sdk::utilities::Workspace<> x(xBytes);
        const hipdnn_data_sdk::utilities::Workspace<> dy(dyBytes);
        const hipdnn_data_sdk::utilities::Workspace<> dw(dwElements * 2);
        const hipdnn_data_sdk::utilities::Workspace<> workspace(
            static_cast<size_t>(std::max<int64_t>(workspaceSize, 1)));
        const uint16_t one = dtype == DataType::BFLOAT16 ? 0x3F80 : 0x3C00;
        ASSERT_EQ(hipMemsetD16Async(static_cast<hipDeviceptr_t>(x.get()), one, xBytes / 2, _stream),
                  hipSuccess);
        ASSERT_EQ(hipMemsetAsync(dy.get(), 0, dyBytes, _stream), hipSuccess);
        // dW and the workspace poisoned: the plan must zero what it adds into.
        ASSERT_EQ(hipMemsetAsync(dw.get(), 0xFF, dwElements * 2, _stream), hipSuccess);
        ASSERT_EQ(
            hipMemsetAsync(workspace.get(), 0xFF, static_cast<size_t>(workspaceSize), _stream),
            hipSuccess);
        for(const auto image : marked)
        {
            auto* at = static_cast<char*>(dy.get()) + image * dyImageElements * 2;
            ASSERT_EQ(hipMemsetD16Async(static_cast<hipDeviceptr_t>(at),
                                        one,
                                        static_cast<size_t>(dyImageElements),
                                        _stream),
                      hipSuccess);
        }
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

        std::unordered_map<int64_t, void*> variantPack{
            {DY_UID, dy.get()}, {X_UID, x.get()}, {DW_UID, dw.get()}};
        result = graph->execute(_handle, variantPack, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

        // 256: 0x5C00 in fp16, 0x4380 in bf16.
        ASSERT_EQ(static_cast<int64_t>(marked.size()) * problem.ho() * problem.wo(), 256);
        const uint16_t expected = dtype == DataType::BFLOAT16 ? 0x4380 : 0x5C00;
        std::vector<uint16_t> host(dwElements);
        ASSERT_EQ(hipMemcpy(host.data(), dw.get(), dwElements * 2, hipMemcpyDeviceToHost),
                  hipSuccess);
        size_t wrong = 0;
        for(const auto bits : host)
        {
            wrong += bits != expected ? 1 : 0;
        }
        EXPECT_EQ(wrong, 0U) << "dW elements other than 256 from " << kernel.name;
    }

    // ---- Winner-record plumbing for the benchmarked plan, as the dgrad suite ----

    std::filesystem::path winnerShardPath() const
    {
        const auto engineDir = hipdnn_data_sdk::utilities::cacheRoot() / "ingestor-winners"
                               / std::string(ingestor::winnerCacheVersion())
                               / hipdnn_data_sdk::utilities::sanitizeForPath(ENGINE_NAME);
        const std::string arch(hipdnn_plugin_sdk::stripArchFeatures(_arch));
        std::vector<std::filesystem::path> shards;
        std::error_code error;
        for(auto it = std::filesystem::recursive_directory_iterator(engineDir, error);
            !error && it != std::filesystem::recursive_directory_iterator();
            it.increment(error))
        {
            const auto& path = it->path();
            if(path.filename() == "winners.jsonl" && path.parent_path().filename() == arch)
            {
                shards.push_back(path);
            }
        }
        EXPECT_LE(shards.size(), 1U) << "more than one winner shard under " << engineDir;
        return shards.empty() ? std::filesystem::path{} : shards.front();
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

    ScopedTestCacheDir _cacheDir{"gfx942-conv-wgrad", ScopedTestCacheDir::Scope::TEST};
    ScopedEnvironmentVariableSetter _forceBenchmarking{"HIPDNN_FORCE_BENCHMARKING", ""};
    ScopedEnvironmentVariableSetter _cacheEnabled{"HIPDNN_DISABLE_CACHE", ""};
    ScopedEnvironmentVariableSetter _shortlistLimit{
        hipdnn_plugin_sdk::INGESTOR_SHORTLIST_LIMIT_ENV_NAME, ""};
    std::string _arch;
    void* _workspace = nullptr;
    size_t _workspaceSize = 0;
};

// ---- Per graph: the unbenchmarked plan and a capped benchmark ----

class IntegrationGpuGfx942ConvWgradAot : public IntegrationGpuGfx942ConvWgrad
{
};

// The whole catalog's count (computed from the shipped catalog's own baked fields, not a
// literal) and the family the fallback score prefers when deciding, plus each
// kernel_family/direct_variant knob slice.
TEST_P(IntegrationGpuGfx942ConvWgradAot, UnbenchmarkedPlanServesFromTheWholeCatalog)
{
    const auto& variant = GetParam();
    const auto& graphCase = graphOf(variant);
    const auto& catalog = shippedCatalog();
    ASSERT_FALSE(catalog.kernels.empty()) << "the shipped wgrad bundle was not found";
    const auto dtype = dtypeToken(variant.dtype);
    const auto total = catalog.total(dtype, graphCase.problem);
    if(total == 0)
    {
        GTEST_SKIP() << "no catalog instance serves " << graphCase.name;
    }
    const ScopedPluginLogCapture capture(this);
    auto& recorder = capture.recorder();
    auto reference = makeReference(variant, graphCase.problem, 53);

    auto graph = buildWgradGraph(variant.dtype, graphCase.problem);
    ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(false)}));
    EXPECT_TRUE(recorder.hasLogContaining("(" + std::to_string(total) + " before knob filtering)"))
        << recorder.getRecordedLogsAsString();
    const auto* selected = catalog.find(selectedKernel(recorder));
    ASSERT_NE(selected, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(selected->dtype, dtype);
    EXPECT_NE(selected->family, HELPER_FAMILY);
    ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
    graph.reset();

    const auto counts = catalog.counts(dtype, graphCase.problem);
    const auto implicitGemm = counts[0];
    std::vector<std::pair<KnobSetting, size_t>> forced{
        {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY), implicitGemm},
        {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY), total - implicitGemm},
        // Helpers are never candidates.
        {KnobSetting(KERNEL_FAMILY_KNOB, HELPER_FAMILY), 0}};
    for(size_t i = 1; i < VARIANTS.size(); ++i)
    {
        const auto ordinal = catalog.ordinal(DIRECT_VARIANT_KNOB, VARIANTS[i]);
        if(!ordinal)
        {
            // A direct pipeline the shipped catalog does not carry has no knob value.
            ASSERT_EQ(counts[i], 0U) << VARIANTS[i];
            continue;
        }
        forced.emplace_back(KnobSetting(DIRECT_VARIANT_KNOB, *ordinal), counts[i]);
    }
    for(const auto& [knob, count] : forced)
    {
        recorder.clearLogs();
        const auto pinned = buildWgradGraph(variant.dtype, graphCase.problem);
        const auto error = tryBuild(*pinned, {knob, benchmarkingKnob(false)});
        if(count == 0)
        {
            EXPECT_TRUE(knobsUnsatisfiable(error, recorder)) << knob.knobId() << ": " << error;
            continue;
        }
        ASSERT_TRUE(error.empty()) << knob.knobId() << ": " << error;
        EXPECT_TRUE(recorder.hasLogContaining("at rank 0 from " + candidateCount(count) + " ("
                                              + std::to_string(total) + " before knob filtering)"))
            << knob.knobId() << ": " << recorder.getRecordedLogsAsString();
        ASSERT_NO_FATAL_FAILURE(executeAndVerify(*pinned, variant.dtype, reference));
    }
}

// Benchmarking under HIPDNN_INGESTOR_SHORTLIST_LIMIT measures only the best-ranked
// candidates, and its record serves the next build of the graph.
TEST_P(IntegrationGpuGfx942ConvWgradAot, CappedBenchmarkMatchesCpuReference)
{
    const auto& variant = GetParam();
    const auto& graphCase = graphOf(variant);
    const ScopedPluginLogCapture capture(this);
    auto& recorder = capture.recorder();
    const auto total = shippedCatalog().total(dtypeToken(variant.dtype), graphCase.problem);
    if(total == 0)
    {
        GTEST_SKIP() << "no catalog instance serves " << graphCase.name;
    }
    auto reference = makeReference(variant, graphCase.problem, 71);
    const auto capped = std::min(BENCHMARK_LIMIT, total);
    _shortlistLimit.setValue(std::to_string(BENCHMARK_LIMIT));

    auto graph = buildWgradGraph(variant.dtype, graphCase.problem);
    ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(true)}));
    EXPECT_TRUE(recorder.hasLogContaining("will benchmark " + candidateCount(capped) + " ("
                                          + std::to_string(total) + " before knob filtering)"))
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
    const auto recreated = buildWgradGraph(variant.dtype, graphCase.problem);
    ASSERT_NO_FATAL_FAILURE(buildAndCompile(*recreated, {benchmarkingKnob(true)}));
    EXPECT_EQ(servedKernel(recorder), winner) << recorder.getRecordedLogsAsString();
    const auto count = std::to_string(capped);
    EXPECT_TRUE(recorder.hasLogContaining("from a benchmarked record of " + count + " entry(s) for "
                                          + count + " candidate(s)"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining("will benchmark"));
    ASSERT_NO_FATAL_FAILURE(executeAndVerify(*recreated, variant.dtype, reference));
}

// ---- Per dtype: every catalog instance admitted by at least one of wgradGraphs() ----

class IntegrationGpuGfx942ConvWgradAotCatalog : public IntegrationGpuGfx942ConvWgrad
{
};

// Pins every catalog instance of the dtype that at least one of wgradGraphs() admits, on
// every such graph, and checks it against the CPU reference. An instance the pack's own
// geometry admits but the engine refuses to select fails, and so does a selectable instance
// no graph reached: wgradGraphs() admits every one (see the file header).
TEST_P(IntegrationGpuGfx942ConvWgradAotCatalog, EveryAdmittedInstanceMatchesCpuReference)
{
    const auto& variant = GetParam();
    const auto& catalog = shippedCatalog();
    ASSERT_FALSE(catalog.kernels.empty()) << "the shipped wgrad bundle was not found";
    const auto dtype = dtypeToken(variant.dtype);
    std::vector<const CatalogKernel*> selectable;
    size_t helpers = 0;
    for(const auto& kernel : catalog.kernels)
    {
        if(kernel.dtype != dtype)
        {
            continue;
        }
        if(kernel.native)
        {
            continue; // EveryNativeNchwInstanceMatchesCpuReference
        }
        if(kernel.name.find("_conv3d_grp_wgrad_") != std::string::npos)
        {
            // The grouped NCDHW kernels serve 3-D graphs only and wgradGraphs() is 2-D;
            // the pack census lists every one of them.
            continue;
        }
        if(kernel.name.find("_aot_3d_wan_") != std::string::npos)
        {
            // These kernels serve NDHWC 3x3x3 graphs only and wgradGraphs() is 2-D.
            continue;
        }
        if(kernel.family == HELPER_FAMILY)
        {
            ++helpers;
            continue;
        }
        if(kernel.name.find("_3d_few_channels_") != std::string::npos)
        {
            // These kernels serve 3x3x3 graphs only and wgradGraphs() is 2-D; the pack census
            // lists every one of them.
            continue;
        }
        selectable.push_back(&kernel);
    }
    ASSERT_FALSE(selectable.empty());

    const ScopedPluginLogCapture capture(this);
    auto& recorder = capture.recorder();
    std::set<std::string> covered;
    size_t executions = 0;
    unsigned int seed = 101;
    for(const auto& graphCase : wgradGraphs())
    {
        SCOPED_TRACE(graphCase.name);
        const auto total = catalog.total(dtype, graphCase.problem);
        if(total == 0)
        {
            continue;
        }
        auto reference = makeReference(variant, graphCase.problem, seed++);
        for(const auto* kernel : selectable)
        {
            if(!kernel->capabilityAdmits(graphCase.problem))
            {
                continue;
            }
            const auto outcome
                = pinAndVerify(variant, graphCase.problem, *kernel, reference, recorder, total);
            if(outcome == PinOutcome::SERVED)
            {
                ++executions;
                covered.insert(kernel->id);
            }
            else if(outcome == PinOutcome::REFUSED)
            {
                ADD_FAILURE() << kernel->name << " (" << kernel->id
                              << ") is admitted by the pack's geometry but the engine refused "
                                 "to select it when pinned\n"
                              << recorder.getRecordedLogsAsString();
            }
        }
    }

    std::vector<std::string> uncovered;
    for(const auto* kernel : selectable)
    {
        if(covered.count(kernel->id) == 0)
        {
            uncovered.push_back(kernel->name);
        }
    }
    std::cout << "[ wgrad    ] " << variant.name << ": " << covered.size() << " of "
              << selectable.size() << " instances (" << helpers << " helper(s) excluded) ran, "
              << executions << " pinned executions checked against the CPU reference\n";
    EXPECT_GT(executions, 0U);
    EXPECT_TRUE(uncovered.empty())
        << uncovered.size() << " selectable instance(s) ran on no graph, e.g. "
        << uncovered.front();
}

// NCHW operands (dW as KCYX) run the NHWC catalog instances through NHWC copies in the
// caller's workspace: dY and X transposed in by the merged prep launch, dW out through the
// fused tail (a two-stage reduce or a direct cast) or an output transpose. Pins every
// admitted (non-native) catalog instance on every graph with the graph's operand mix (all
// three NCHW, dW alone, dY and X alone, in turn) and checks it against the CPU reference.
// A pinned instance may be refused -- a single-stage instance whose packed 16-bit atomics
// an NCHW plan cannot take -- but never serve a wrong dW, and each mix must serve at least
// one instance. NchwOperandsMatchCpuReference covers the engine's own pick per layout.
TEST_P(IntegrationGpuGfx942ConvWgradAotCatalog, EveryAdmittedInstanceServesNchwOperands)
{
    const auto& variant = GetParam();
    const auto& catalog = shippedCatalog();
    ASSERT_FALSE(catalog.kernels.empty()) << "the shipped wgrad bundle was not found";
    const auto dtype = dtypeToken(variant.dtype);
    const std::array<NchwOperands, 3> mixes{
        {{true, true, true}, {false, false, true}, {true, true, false}}};

    const ScopedPluginLogCapture capture(this);
    auto& recorder = capture.recorder();
    std::array<size_t, 3> executions{};
    size_t refused = 0;
    unsigned int seed = 301;
    for(size_t index = 0; index < wgradGraphs().size(); ++index)
    {
        const auto& graphCase = wgradGraphs()[index];
        SCOPED_TRACE(graphCase.name);
        const auto total = catalog.total(dtype, graphCase.problem);
        if(total == 0)
        {
            continue;
        }
        const auto mix = index % mixes.size();
        auto reference = makeReference(variant, graphCase.problem, seed++, mixes[mix]);
        for(const auto& kernel : catalog.kernels)
        {
            if(kernel.dtype != dtype || kernel.native || kernel.family == HELPER_FAMILY
               || !kernel.capabilityAdmits(graphCase.problem))
            {
                continue;
            }
            const auto outcome = pinAndVerify(
                variant, graphCase.problem, kernel, reference, recorder, total, mixes[mix]);
            if(outcome == PinOutcome::SERVED)
            {
                ++executions[mix];
            }
            else if(outcome == PinOutcome::REFUSED)
            {
                ++refused;
            }
        }
    }
    std::cout << "[ wgrad    ] " << variant.name << " NCHW: " << executions[0] << " / "
              << executions[1] << " / " << executions[2]
              << " pinned executions (all NCHW / dW / dY and X) checked against the CPU "
                 "reference, "
              << refused << " refused\n";
    for(size_t mix = 0; mix < mixes.size(); ++mix)
    {
        EXPECT_GT(executions[mix], 0U) << "operand mix " << mix;
    }
}

namespace
{

/// The problems a native-NCHW wgrad @p instance is tried on, cheapest first: its baked
/// filter, padding, stride and dilation (a pw: / pwf: entry the 1x1 stride-2 problem it
/// subsamples, a stem: entry the stride-2 R x R stem of C = 3 its T x T phase kernel
/// serves), over channel classes (multiples of the tiles, of 8 only, of neither; dense,
/// grouped, depthwise, the patch kernel's baked C), batches and image sizes (W a multiple
/// of 8 or not) enough for every catalogued split.
std::vector<WgradProblem> nativeProblems(
    const hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native::WgradInstance& s)
{
    namespace native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;
    const auto& caps = s.label.caps;
    WgradProblem base;
    base.y = caps.kh;
    base.x = caps.kw;
    base.padH = caps.padH;
    base.padW = caps.padW;
    base.strideH = caps.strideH;
    base.strideW = caps.strideW;
    base.dilationH = caps.dilH;
    base.dilationW = caps.dilW;
    std::vector<std::array<int64_t, 3>> channels;
    if(s.recipe == native::WgradRecipe::PW || s.recipe == native::WgradRecipe::PWF)
    {
        base.strideH = base.strideW = 2;
    }
    if(s.recipe == native::WgradRecipe::STEM)
    {
        base.y = base.x = 2 * caps.kh - 1;
        base.padH = base.padW = caps.kh - 1;
        base.strideH = base.strideW = 2;
        channels = {{3, 16, 1}, {3, 32, 1}, {3, 64, 1}};
    }
    else if(s.family == native::WgradFamily::DEPTHWISE)
    {
        channels = {{32, 32, 32}, {64, 64, 64}, {16, 16, 16}};
    }
    else if(caps.cpg != 0)
    {
        channels = {{caps.cpg, 64, 1}, {caps.cpg, 128, 1}, {caps.cpg, 256, 1}};
    }
    else if(s.grouped)
    {
        channels = {{64, 64, 2},
                    {64, 64, 4},
                    {32, 32, 2},
                    {128, 128, 4},
                    {256, 256, 32},
                    {36, 36, 2},
                    {40, 40, 4},
                    {24, 24, 8}};
    }
    else
    {
        channels = {{64, 64, 1},
                    {32, 32, 1},
                    {128, 64, 1},
                    {64, 128, 1},
                    {128, 128, 1},
                    {72, 40, 1},
                    {48, 36, 1},
                    {3, 20, 1},
                    {256, 256, 1}};
    }
    std::vector<WgradProblem> problems;
    for(const auto& [c, k, groups] : channels)
    {
        for(const int64_t n : {2, 8, 32})
        {
            for(const auto& [h, w] : std::vector<std::pair<int64_t, int64_t>>{{16, 16},
                                                                              {14, 14},
                                                                              {32, 32},
                                                                              {30, 30},
                                                                              {1, 256},
                                                                              {64, 64},
                                                                              {62, 62},
                                                                              {128, 128}})
            {
                auto problem = base;
                problem.n = n;
                problem.c = c;
                problem.k = k;
                problem.groups = groups;
                problem.hi = h;
                problem.wi = w;
                if(problem.ho() >= 1 && problem.wo() >= 1)
                {
                    problems.push_back(problem);
                }
            }
        }
    }
    const auto macs
        = [](const WgradProblem& p) { return p.n * p.k * p.cpg() * p.ho() * p.wo() * p.y * p.x; };
    std::stable_sort(problems.begin(), problems.end(), [&](const auto& a, const auto& b) {
        return macs(a) < macs(b);
    });
    return problems;
}

} // namespace

// Every native-NCHW instance of the dtype is pinned on the cheapest all-NCHW graph its plan
// accepts (ConvNchwNativeWgradGeometry.hpp, the engine's own): the engine must select
// exactly that instance and its dW must match the CPU reference, dW and the workspace
// poisoned. Every native instance must serve. A bundle without native instances of the
// dtype skips.
TEST_P(IntegrationGpuGfx942ConvWgradAotCatalog, EveryNativeNchwInstanceMatchesCpuReference)
{
    namespace native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;
    const auto& variant = GetParam();
    const auto& catalog = shippedCatalog();
    ASSERT_FALSE(catalog.kernels.empty()) << "the shipped wgrad bundle was not found";
    const auto dtype = dtypeToken(variant.dtype);
    std::vector<const CatalogKernel*> natives;
    for(const auto& kernel : catalog.kernels)
    {
        if(kernel.dtype == dtype && kernel.native)
        {
            natives.push_back(&kernel);
        }
    }
    if(natives.empty())
    {
        GTEST_SKIP() << "no native NCHW instance of " << variant.name;
    }
    const ScopedPluginLogCapture capture(this);
    auto& recorder = capture.recorder();
    const NchwOperands allNchw{true, true, true};
    std::map<std::array<int64_t, 14>, Reference> references;
    std::vector<std::string> never;
    size_t checked = 0;
    unsigned int seed = 211;
    for(const auto* kernel : natives)
    {
        SCOPED_TRACE(kernel->name + " " + kernel->label);
        const auto instance = native::parseWgradInstance(kernel->label, kernel->splitK);
        if(!instance)
        {
            ADD_FAILURE() << "the engine's parser rejects " << kernel->label;
            continue;
        }
        std::optional<WgradProblem> served;
        for(const auto& problem : nativeProblems(*instance))
        {
            const auto plan = native::wgradPlan(*instance,
                                                native::Problem{problem.n,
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
                                                                problem.groups});
            if(plan && native::planLaunchNames(*plan) == kernel->launches)
            {
                served = problem;
                break;
            }
        }
        if(!served)
        {
            never.push_back(kernel->label + "@split=" + std::to_string(kernel->splitK));
            continue;
        }
        const auto& p = *served;
        const std::array<int64_t, 14> key{p.n,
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
        auto reference = references.find(key);
        if(reference == references.end())
        {
            reference = references.emplace(key, makeReference(variant, p, seed++, allNchw)).first;
        }
        // EXPECT, not ASSERT: one failing instance must not hide the later ones.
        const bool verified
            = pinLayoutsAndVerify(variant, p, allNchw, *kernel, reference->second, recorder);
        EXPECT_TRUE(verified) << kernel->label << " was not offered on the graph its plan accepts";
        if(!verified)
        {
            continue;
        }
        ++checked;
    }
    std::cout << "[ wgrad    ] " << variant.name << ": " << checked << " of " << natives.size()
              << " native NCHW instances pinned and checked against the CPU reference\n";
    EXPECT_TRUE(never.empty()) << never.size() << " native instance(s) found no graph, e.g. "
                               << never.front();
}

// ---- NCHW operands: NHWC copies in the workspace, the merged prep and the fused tail ----

// An NCHW dY or X, or a KCYX dW, runs through an NHWC copy after the plan's own workspace:
// the merged ConvNchwPrep launch makes the input copies and zeroes what the plan adds into,
// and a plan that ends in the two-stage reduce on a KCYX dW folds, casts and transposes dW
// in one ConvNchwTail launch. Each layout mix runs the unbenchmarked plan, then a pinned
// two-stage instance (the fused tail), against the CPU reference over a poisoned workspace.
TEST_P(IntegrationGpuGfx942ConvWgradAot, NchwOperandsMatchCpuReference)
{
    namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad;
    const auto& variant = GetParam();
    const auto& graphCase = graphOf(variant);
    const auto& catalog = shippedCatalog();
    ASSERT_FALSE(catalog.kernels.empty()) << "the shipped wgrad bundle was not found";
    const auto dtype = dtypeToken(variant.dtype);
    if(catalog.total(dtype, graphCase.problem) == 0)
    {
        GTEST_SKIP() << "no catalog instance serves " << graphCase.name;
    }
    const CatalogKernel* twoStage = nullptr;
    for(const auto& kernel : catalog.kernels)
    {
        if(kernel.dtype == dtype && kernel.instance && kernel.instance->implicit
           && kernel.instance->implicit->twoStage && kernel.capabilityAdmits(graphCase.problem))
        {
            twoStage = &kernel;
            break;
        }
    }
    const ScopedPluginLogCapture capture(this);
    auto& recorder = capture.recorder();
    const std::vector<std::pair<const char*, NchwOperands>> layouts{
        {"all NCHW", {true, true, true}},
        {"NCHW dY", {true, false, false}},
        {"NCHW X", {false, true, false}},
        {"KCYX dW", {false, false, true}},
    };
    unsigned seed = 97;
    size_t tails = 0;
    for(const auto& [name, nchw] : layouts)
    {
        SCOPED_TRACE(name);
        auto reference = makeReference(variant, graphCase.problem, seed++, nchw);
        recorder.clearLogs();
        auto graph = buildWgradGraph(variant.dtype, graphCase.problem, nchw);
        ASSERT_NO_FATAL_FAILURE(buildAndCompile(*graph, {benchmarkingKnob(false)}));
        const auto* selected = catalog.find(selectedKernel(recorder));
        ASSERT_NE(selected, nullptr) << recorder.getRecordedLogsAsString();
        // An all-NCHW graph may run a native-NCHW kernel (no copies; checked below
        // against the reference all the same). Otherwise NCHW operands take only the
        // instances that round dW once (as on gfx950).
        ASSERT_TRUE(selected->instance
                    || (selected->native && nchw == NchwOperands{true, true, true}))
            << selected->name;
        EXPECT_FALSE(selected->instance && selected->instance->implicit
                     && wgrad::usesPacked16BitAtomic(*selected->instance->implicit))
            << selected->name;
        ASSERT_NO_FATAL_FAILURE(executeAndVerify(*graph, variant.dtype, reference));
        graph.reset();
        if(twoStage != nullptr
           && pinLayoutsAndVerify(variant, graphCase.problem, nchw, *twoStage, reference, recorder)
           && nchw[2])
        {
            // A plan ending in the fold on a KCYX dW: the fused ConvNchwTail replaces the
            // fold and dW's transpose, so the check above is the tail's dW, not the
            // separate fold's.
            EXPECT_TRUE(twoStage->foldsThroughTheTail(graphCase.problem, nchw)) << twoStage->name;
            ++tails;
        }
    }
    if(twoStage != nullptr)
    {
        EXPECT_GT(tails, 0U) << twoStage->name << " served no KCYX dW";
    }
}

// A batch whose dY or X passes the i32 kernel ABI runs as batch slices into one accumulator
// (wgrad::batchSplitPlan): every catalog instance of the dtype the geometry slices on the
// problem below, pinned, computes the exact dW. Single-stage split-K instances never run
// sliced; TestGfx942ConvWgradGeometry checks the refusals on the host.
TEST_P(IntegrationGpuGfx942ConvWgradAotCatalog, ABatchPastTheI32AbiRunsAsSlicesIntoOneAccumulator)
{
    namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad;
    const auto& variant = GetParam();
    const auto& catalog = shippedCatalog();
    ASSERT_FALSE(catalog.kernels.empty()) << "the shipped wgrad bundle was not found";
    // 64 channels over an 8 x 8 image under a 1x1 filter.
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.hi = 8;
    problem.wi = 8;
    problem.y = 1;
    problem.x = 1;
    problem.padH = 0;
    problem.padW = 0;
    const int64_t i32Images = std::numeric_limits<int32_t>::max() / (64 * 64 * 2);
    const wgrad::Problem whole{i32Images + 4096,
                               64,
                               64,
                               8,
                               8,
                               1,
                               1,
                               1,
                               1,
                               0,
                               0,
                               1,
                               1,
                               1,
                               variant.dtype == DataType::BFLOAT16 ? wgrad::ElementType::BF16
                                                                   : wgrad::ElementType::FP16,
                               false};
    const auto dtype = dtypeToken(variant.dtype);
    std::vector<const CatalogKernel*> sliced;
    for(const auto& kernel : catalog.kernels)
    {
        if(kernel.dtype == dtype && kernel.family != HELPER_FAMILY && kernel.instance
           && wgrad::batchSplitPlan(whole, *kernel.instance)
           && !kernel.refusedOnLongReduction(whole))
        {
            sliced.push_back(&kernel);
        }
    }
    ASSERT_FALSE(sliced.empty()) << "no " << dtype << " instance runs the batch as slices";
    // A few instances of each family: every one allocates the whole batch.
    std::map<std::string, size_t> perVariant;
    for(const auto* kernel : sliced)
    {
        if(perVariant[kernel->variant]++ >= 2)
        {
            continue;
        }
        SCOPED_TRACE(kernel->name);
        ASSERT_NO_FATAL_FAILURE(verifyBatchSlices(variant.dtype, problem, *kernel));
    }
}

INSTANTIATE_TEST_SUITE_P(AotCatalog,
                         IntegrationGpuGfx942ConvWgradAot,
                         ::testing::ValuesIn(graphVariants()),
                         [](const auto& info) { return info.param.name; });

INSTANTIATE_TEST_SUITE_P(AotInstances,
                         IntegrationGpuGfx942ConvWgradAotCatalog,
                         ::testing::Values(WgradVariant{"Fp16", DataType::HALF, std::nullopt},
                                           WgradVariant{"Bf16", DataType::BFLOAT16, std::nullopt}),
                         [](const auto& info) { return info.param.name; });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX942_CONV_WGRAD_AOT
