// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <nlohmann/json.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/common/JitkcConvXf32.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file JitkcConvSiblingTestSupport.hpp
 * @brief Device runs of a TF32-class sibling engine (`*_tf32` three-bf16, `*_xf32` native xf32) on
 *        an f32 graph, through the engine's own graph match, kernel match, score, workspace query,
 *        prepare (JIT compiles of the main kernel and its auxiliaries) and launch, against hipDNN's
 *        CPU reference (fprop, dgrad, wgrad). The UKDs come from the sibling's descriptor as the
 *        shipped KDP has them: its `hipdnn.catalog` (list-valued fields expanded), or, for a
 *        descriptor without a catalog, its knob domains; the best-scored ones the device admits
 *        run. Each run is relaunched over a re-filled workspace and must reproduce its bits.
 *
 * A sibling must run on the architectures the case names (SiblingCase::mustRunOn); elsewhere a
 * device it does not serve skips the case. Without JITKC_WORKER_PATH the cases skip when the
 * compile is unavailable; with it set, a failed compile fails the case.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_sibling_test
{

/// One sibling engine on one f32 problem.
struct SiblingCase
{
    /// The family directory and kernel directory under src/engines/jitkc/conv
    /// (<family>/kernels/<kernelDirectory>/<name>.jitkcd.json).
    std::string family;
    std::string kernelDirectory;
    /// The engine's descriptor stem, e.g. "conv_igemm_fwd_tf32".
    std::string name;
    jitkc_conv::ConvDirection direction = jitkc_conv::ConvDirection::FORWARD;
    jitkc_conv_test::ConvShape shape;
    /// Metadata every candidate carries (e.g. the igemm `dir` knob), and knobs a
    /// catalog-less descriptor does not enumerate.
    nlohmann::json fixed = nlohmann::json::object();
    /// The accumulation bound per reduction term.
    float perTerm = 3e-5f;
    /// At most this many admitted UKDs run, best-scored first.
    size_t maxRuns = 3;
    /// Architecture prefixes (gcnArchName without features) where at least one UKD must run.
    std::vector<std::string> mustRunOn;
    /// Set HIP_KERNEL_PROVIDER_JITKC_CONV_XF32=1 (the xf32 siblings' opt-in) for the run.
    bool xf32OptIn = false;
};

/// The engine's symbols. PackSymbols holds views: the names live as long as the process.
inline PackSymbols siblingPack(const std::string& name)
{
    static std::map<std::string, std::array<std::string, 5>> s_names;
    auto& n = s_names[name];
    if(n[0].empty())
    {
        n = {"jitkc:" + name,
             "jitkc." + name + ".graph_match",
             "jitkc." + name + ".kernel_match",
             "jitkc." + name + ".score",
             "jitkc." + name + ".dispatch"};
    }
    return {n[0],
            n[1],
            "",
            n[2],
            n[3],
            n[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// The kernel directory of @p c in the jitkc source tree, or empty when the binary runs
/// without it.
inline std::filesystem::path siblingDirectory(const SiblingCase& c)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / c.family
                           / "kernels" / c.kernelDirectory;
    if(std::filesystem::is_regular_file(directory / (c.name + ".jitkcd.json")))
    {
        return directory;
    }
#endif
    (void)c;
    return {};
}

/// Every combination of @p entry's list-valued fields, each a plain knob object.
inline std::vector<nlohmann::json> expandEntry(const nlohmann::json& entry)
{
    std::vector<nlohmann::json> out{nlohmann::json::object()};
    for(const auto& [key, value] : entry.items())
    {
        std::vector<nlohmann::json> next;
        const auto values = value.is_array() ? value : nlohmann::json::array({value});
        for(const auto& partial : out)
        {
            for(const auto& v : values)
            {
                auto knobs = partial;
                knobs[key] = v;
                next.push_back(std::move(knobs));
            }
        }
        out = std::move(next);
    }
    return out;
}

/// The knob vectors of @p descriptor's shipped set: its catalog, else every combination of its
/// knob domains (knobs @p fixed names are not enumerated).
inline std::vector<nlohmann::json> knobVectors(const nlohmann::json& descriptor,
                                               const nlohmann::json& fixed)
{
    std::vector<nlohmann::json> out;
    const auto& hipdnn = descriptor.at("hipdnn");
    if(hipdnn.contains("catalog"))
    {
        for(const auto& entry : hipdnn.at("catalog"))
        {
            for(auto& knobs : expandEntry(entry))
            {
                out.push_back(std::move(knobs));
            }
        }
        return out;
    }
    nlohmann::json domains = nlohmann::json::object();
    for(const auto& knob : descriptor.at("knobs"))
    {
        const auto name = knob.at("name").get<std::string>();
        if(!fixed.contains(name) && knob.contains("values"))
        {
            domains[name] = knob.at("values");
        }
    }
    return expandEntry(domains);
}

/// A `jitkc` UKD of @p c's descriptor with @p knobs (and SiblingCase::fixed; every other knob at
/// its default), naming the descriptor's auxiliaries as `jitkc hipdnn` writes them.
inline hipdnn_plugin_sdk::ingestor::KernelDefinition siblingKernel(const SiblingCase& c,
                                                                   const nlohmann::json& descriptor,
                                                                   const nlohmann::json& knobs)
{
    const auto directory = siblingDirectory(c);
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = c.name + ".jitkcd.json";
    auto all = knobs;
    for(const auto& [key, value] : c.fixed.items())
    {
        all[key] = value;
    }
    // A knob the entry leaves out takes its default, as in the shipped UKD's full knob vector.
    for(const auto& knob : descriptor.at("knobs"))
    {
        const auto name = knob.at("name").get<std::string>();
        if(!all.contains(name) && knob.contains("default"))
        {
            all[name] = knob.at("default");
        }
    }
    kernel.name = c.name + "." + all.dump();
    for(const auto& [key, value] : all.items())
    {
        if(value.is_string())
        {
            kernel.metadata[key] = value.get<std::string>();
        }
        else if(value.is_boolean())
        {
            kernel.metadata[key] = int64_t{value.get<bool>() ? 1 : 0};
        }
        else
        {
            kernel.metadata[key] = value.get<int64_t>();
        }
    }
    const auto& hipdnn = descriptor.at("hipdnn");
    if(hipdnn.contains("auxiliaries"))
    {
        nlohmann::json aux = nlohmann::json::object();
        for(const auto& path : hipdnn.at("auxiliaries"))
        {
            auto stem = std::filesystem::path(path.get<std::string>()).filename().string();
            stem = stem.substr(0, stem.find(".jitkcd.json"));
            aux[stem] = path;
        }
        kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = aux.dump();
    }
    kernel.originDirectory = directory;
    kernel.treeRoot = jitkc_conv_tree_test::convTreeRoot(directory);
    return kernel;
}

/// Calls @p visit with every multi-index of @p dims, last axis fastest.
inline void forEachSiblingIndex(const std::vector<int64_t>& dims,
                                const std::function<void(const std::vector<int64_t>&)>& visit)
{
    std::vector<int64_t> index(dims.size(), 0);
    while(true)
    {
        visit(index);
        size_t axis = dims.size();
        while(axis > 0)
        {
            --axis;
            if(++index[axis] < dims[axis])
            {
                break;
            }
            index[axis] = 0;
            if(axis == 0)
            {
                return;
            }
        }
    }
}

inline int64_t siblingOffset(const std::vector<int64_t>& index, const std::vector<int64_t>& strides)
{
    int64_t offset = 0;
    for(size_t axis = 0; axis < index.size(); ++axis)
    {
        offset += index[axis] * strides[axis];
    }
    return offset;
}

/// True when @p arch starts with one of @p prefixes.
inline bool archIn(const std::string& arch, const std::vector<std::string>& prefixes)
{
    return std::any_of(prefixes.begin(), prefixes.end(), [&](const std::string& prefix) {
        return arch.rfind(prefix, 0) == 0;
    });
}

/// Runs @p c on the device (see the file comment). Skips, or fails where the sibling must run,
/// when the device serves it with no UKD.
inline void runSibling(const SiblingCase& c)
{
    using jitkc_conv::ConvDirection;
    using Tensor = hipdnn_data_sdk::utilities::Tensor<float>;
    using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
    const auto directory = siblingDirectory(c);
    if(directory.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    std::optional<hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter> optIn;
    if(c.xf32OptIn)
    {
        optIn.emplace(jitkc_conv::XF32_OPT_IN_ENV, "1");
    }
    const auto arch
        = std::string(hipdnn_plugin_sdk::stripArchFeatures(currentDeviceProperties().gcnArchName));
    const bool mustRun = archIn(arch, c.mustRunOn);

    auto shape = c.shape;
    shape.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    const auto spec = jitkc_conv_test::specFor(shape, c.direction);
    const GraphFixture fixture(jitkc_conv_test::buildGraph(spec), currentDeviceProperties());
    const auto pack = siblingPack(c.name);
    const auto bound = matchesGraph(pack, fixture.context());
    if(!bound.has_value())
    {
        if(mustRun)
        {
            ADD_FAILURE() << c.name << " refused an f32 graph it should serve on " << arch;
            return;
        }
        GTEST_SKIP() << c.name << " does not serve the graph on " << arch;
    }

    std::ifstream file(directory / (c.name + ".jitkcd.json"));
    const auto descriptor = nlohmann::json::parse(file, nullptr, false);
    ASSERT_FALSE(descriptor.is_discarded()) << c.name << ": malformed descriptor";
    std::vector<std::pair<double, hipdnn_plugin_sdk::ingestor::KernelDefinition>> admitted;
    for(const auto& knobs : knobVectors(descriptor, c.fixed))
    {
        auto kernel = siblingKernel(c, descriptor, knobs);
        if(matchesKernel(pack, fixture.context(), kernel, *bound))
        {
            const double score = scoreKernel(pack, fixture.context(), kernel, *bound);
            admitted.emplace_back(score, std::move(kernel));
        }
    }
    if(admitted.empty())
    {
        if(mustRun)
        {
            ADD_FAILURE() << "no UKD of " << c.name << " serves the case on " << arch;
            return;
        }
        GTEST_SKIP() << "no UKD of " << c.name << " ships to " << arch << " for the case";
    }
    std::stable_sort(admitted.begin(), admitted.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    if(admitted.size() > c.maxRuns)
    {
        admitted.resize(c.maxRuns);
    }

    const bool forward = c.direction == ConvDirection::FORWARD;
    const bool weights = c.direction == ConvDirection::BACKWARD_WEIGHTS;
    Tensor x(spec.x.dims, spec.x.strides);
    Tensor w(spec.w.dims, spec.w.strides);
    Tensor y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 2468;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 2);
    Tensor* writtenPtr = forward ? &y : &x;
    if(weights)
    {
        writtenPtr = &w;
    }
    Tensor& written = *writtenPtr;
    Tensor reference(written.dims(), written.strides());
    if(weights)
    {
        CpuFpReferenceConvolution::wgrad(
            x, reference, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    else if(forward)
    {
        CpuFpReferenceConvolution::fprop(
            x, w, reference, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    else
    {
        CpuFpReferenceConvolution::dgrad(
            reference, w, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    int64_t taps = 1;
    for(const auto f : shape.filter)
    {
        taps *= f;
    }
    int64_t outElements = 1;
    for(const auto e : shape.output())
    {
        outElements *= e;
    }
    int64_t reduction = shape.n * outElements;
    if(!weights)
    {
        reduction = taps * (forward ? shape.c : shape.k) / shape.groups;
    }
    const float accumulationBound = c.perTerm * static_cast<float>(reduction);
    constexpr float F32_EPSILON = 1.2e-7f;

    const auto& handler = dispatchHandler(pack);
    const Handle handle;
    for(const auto& entry : admitted)
    {
        const auto& kernel = entry.second;
        SCOPED_TRACE(kernel.name);
        std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
        try
        {
            prepared = handler.prepare(fixture.context(), *bound, kernel);
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
               && std::getenv("JITKC_WORKER_PATH") == nullptr)
            {
                GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
            }
            ADD_FAILURE() << "prepare: " << e.what();
            continue;
        }
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
        void* workspace = nullptr;
        if(workspaceBytes > 0)
        {
            ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
        }
        // The sentinel goes to the device now: the tensor syncs host data at its next
        // rawDeviceData(), which would otherwise land on the first launch's output.
        written.fillWithSentinelValue();
        const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
            hipdnnPluginDeviceBuffer_t{jitkc_conv_test::X_UID, x.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{jitkc_conv_test::W_UID, w.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{jitkc_conv_test::Y_UID, y.rawDeviceData()}};
        const auto launch = [&] {
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), written, workspace, workspaceBytes));
        written.markDeviceModified();
        const auto* actual = static_cast<const float*>(written.rawHostData());
        const auto* expected = static_cast<const float*>(reference.rawHostData());
        int64_t mismatches = 0;
        forEachSiblingIndex(written.dims(), [&](const std::vector<int64_t>& index) {
            const float got = actual[siblingOffset(index, written.strides())];
            const float want = expected[siblingOffset(index, reference.strides())];
            const float tolerance
                = accumulationBound + 2.0f * F32_EPSILON * (std::fabs(want) + 1e-3f);
            if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at " << siblingOffset(index, written.strides()) << ": got " << got
                              << ", want " << want << ", tolerance " << tolerance;
            }
        });
        EXPECT_EQ(mismatches, 0);
        if(workspace != nullptr)
        {
            (void)hipFree(workspace);
        }
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_sibling_test

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
