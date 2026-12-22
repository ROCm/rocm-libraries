// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/EnginePluginApi.h>
#include <hipdnn_plugin_sdk/GpuGenericTargets.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/OperationFamily.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "LazyEngineTestSupport.hpp"
#include "TestDescriptorRoot.hpp"
#include "core/ApplicabilityManager.hpp"
#include "core/ApplicabilityPool.hpp"
#include "core/Container.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/LazyIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/PackedPlanTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/PointwisePackedCase.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AttentionDenseTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified2DTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified2DTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950AttentionUnified3DTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"

#ifdef HIPDNN_ENGINE_FLYDSL
#include "tests/engines/kernel_ingestor_engine/packs/FlydslRmsNormBwdTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/FlydslRmsNormTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/FlydslSdpaBwdTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#endif

/**
 * @file TestLazyEngineSelection.cpp
 * @brief The cross-cutting cases of RFC 0028 § 7.1 over the engines this build ships: the
 *        census of the production root, a plugin load that reads none of its descriptors but
 *        the UEDs, the mis-tag guard (the admitted ids with the operation gate equal those
 *        without it and those of the real engines, for every shipped engine, every
 *        architecture its packs claim and a corpus of graphs), parity of the three
 *        applicability paths, concurrent first use of a shared Container, a by-id call that
 *        completes only the engine it names, host-only by-id completion of every shipped
 *        engine on every architecture it claims (Linux), a plan restore that completes
 *        nothing, and a declined engine that leaves every other engine as it was.
 *
 * The shipped engines are the UED records whose file lies under the production root the
 * binary adds (main.cpp, HIPKERNELPROVIDER_ADDITIVE_PRODUCT_DESCRIPTOR_RELDIR). The unit-root
 * fixtures are outside every case here. Device facts come from a scripted resolver per
 * architecture (setDeviceResolverForTesting), so no case needs a GPU but the restore case.
 *
 * The cases that walk the shipped tree or build its engines are TestLazyShippedEngineSelection
 * and the restore case is TestGpuLazyPlanRestore; HIP_KERNEL_PROVIDER_test_categories.yaml runs
 * both from the standard tier up. TestLazyEngineSelection keeps the census check over a
 * synthetic root, which runs in quick and starts no runtime.
 *
 * Completion is memoized for the plugin-library load, so every case that observes it starts
 * from a fresh runtime and reads completionState(), which completes nothing.
 * TestLazyShippedEngineSelection and TestGpuLazyPlanRestore start from
 * rediscoverSharedStatesForTesting(), which re-validates every descriptor root.
 * TestLazyDeclineEngineSelection observes the lazy runtime alone, so it starts from
 * resetLazyRuntimeForTesting(), which reads only the UEDs.
 *
 * The TestLazyDecline* case needs the decline fixture root on the descriptor path from the
 * start of the process (LazyEngineTestSupport.hpp); every other run skips it.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using hip_kernel_provider::core::ApplicabilityManager;
using hip_kernel_provider::core::ApplicabilityPool;
using hip_kernel_provider::core::Container;
using hip_kernel_provider::core::WorkerBudget;
using hipdnn_plugin_sdk::ingestor::CompletionState;
using hipdnn_plugin_sdk::ingestor::OperationsMatch;
using hipdnn_plugin_sdk::ingestor::UedRecord;
using hipdnn_test_sdk::utilities::SharedLogRecorder;

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace test_graphs = hipdnn_test_sdk::utilities;
namespace packs = hip_kernel_provider::kernel_ingestor_engine::testing;

using namespace hip_kernel_provider::testing;

using Engine = hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>;

/// A helper engine of RFC 0028 § 6 and the family of the engines that launch its kernels.
struct HelperEngine
{
    std::string_view name;
    std::string_view family;
};

/// The helper engines of RFC 0028 § 6: their `graph_match` admits no graph, and the engines
/// they serve load their kernels directly. Named, never derived from behavior, so a new engine
/// that no graph admits still fails the mis-tag guard.
constexpr std::array<HelperEngine, 3> HELPER_ENGINES{
    HelperEngine{"hipkernel:flydsl_sdpa_dropout_mask", "sdpa"},
    HelperEngine{"hipkernel:flydsl_sdpa_head_pad", "sdpa"},
    HelperEngine{"hipkernel:gfx1250_bwd_pitch_copy", "sdpa_bwd"}};

/// The helper engine named @p name, or nullptr when @p name is no helper engine.
const HelperEngine* findHelperEngine(const std::string& name)
{
    const auto it = std::find_if(HELPER_ENGINES.begin(),
                                 HELPER_ENGINES.end(),
                                 [&](const HelperEngine& helper) { return helper.name == name; });
    return it == HELPER_ENGINES.end() ? nullptr : &*it;
}

/// The comma-separated items of @p list.
std::set<std::string> splitList(std::string_view list)
{
    std::set<std::string> items;
    std::size_t start = 0;
    while(start <= list.size())
    {
        const auto end = std::min(list.find(',', start), list.size());
        if(end > start)
        {
            items.emplace(list.substr(start, end - start));
        }
        start = end + 1;
    }
    return items;
}

std::string joined(const std::set<std::string>& items)
{
    std::ostringstream text;
    for(const auto& item : items)
    {
        text << (text.tellp() > 0 ? ", " : "") << item;
    }
    return text.str();
}

/// @p path with its symlinks and dot segments resolved, and no trailing separator.
std::filesystem::path normalized(const std::filesystem::path& path)
{
    std::error_code failed;
    auto resolved = std::filesystem::weakly_canonical(path, failed);
    if(failed)
    {
        resolved = path.lexically_normal();
    }
    if(resolved.filename().empty())
    {
        resolved = resolved.parent_path();
    }
    return resolved;
}

bool isUnder(const std::filesystem::path& path, const std::filesystem::path& root)
{
    const auto file = normalized(path);
    const auto directory = normalized(root);
    return std::mismatch(directory.begin(), directory.end(), file.begin(), file.end()).first
           == directory.end();
}

/// The production descriptor root this binary adds beside the unit root (main.cpp), or
/// nullopt when the configuration names none or staged nothing there.
std::optional<std::filesystem::path> productionRoot()
{
#ifdef HIPKERNELPROVIDER_ADDITIVE_PRODUCT_DESCRIPTOR_RELDIR
    const auto root = hip_kernel_provider::testing::descriptorSetRoot(
        HIPKERNELPROVIDER_ADDITIVE_PRODUCT_DESCRIPTOR_RELDIR);
    std::error_code absent;
    if(!root.empty() && std::filesystem::is_directory(root, absent))
    {
        return normalized(root);
    }
#endif
    return std::nullopt;
}

constexpr const char* NO_PRODUCTION_ROOT
    = "this configuration adds no staged production root to the binary "
      "(HIPKERNELPROVIDER_ADDITIVE_PRODUCT_DESCRIPTOR_RELDIR), so no shipped engine is covered";

/// HKP_PRODUCT_ENGINES_BY_ARCH: for each architecture, the engines its product shard carries,
/// as the packer answered at configure time for every architecture it names, not only this
/// build's targets.
std::map<std::string, std::set<std::string>> productEnginesByArch()
{
    std::map<std::string, std::set<std::string>> byArch;
    for(const auto& pair : splitList(HKP_PRODUCT_ENGINES_BY_ARCH))
    {
        const auto split = pair.find('=');
        if(split == std::string::npos)
        {
            ADD_FAILURE() << "HKP_PRODUCT_ENGINES_BY_ARCH entry without '=': " << pair;
            continue;
        }
        byArch[pair.substr(0, split)].insert(pair.substr(split + 1));
    }
    return byArch;
}

/// The architecture shards staged under @p root: its immediate `gfx*` subdirectories.
std::set<std::string> stagedShards(const std::filesystem::path& root)
{
    std::set<std::string> shards;
    std::error_code failed;
    for(const auto& entry : std::filesystem::directory_iterator(root, failed))
    {
        const auto name = entry.path().filename().string();
        std::error_code notDirectory;
        if(entry.is_directory(notDirectory) && name.rfind("gfx", 0) == 0)
        {
            shards.insert(name);
        }
    }
    EXPECT_FALSE(failed) << "listing " << root << ": " << failed.message();
    return shards;
}

/// The `name` of every `*.ued.json` under @p directory, recursively.
std::set<std::string> stagedUedNames(const std::filesystem::path& directory)
{
    std::set<std::string> names;
    const std::string suffix = ".ued.json";
    std::error_code failed;
    for(auto entry = std::filesystem::recursive_directory_iterator(directory, failed);
        !failed && entry != std::filesystem::recursive_directory_iterator();
        entry.increment(failed))
    {
        const auto name = entry->path().filename().string();
        if(name.size() <= suffix.size()
           || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
        {
            continue;
        }
        std::ifstream file(entry->path(), std::ios::binary);
        const auto document = nlohmann::json::parse(file);
        names.insert(document.at("name").get<std::string>());
    }
    EXPECT_FALSE(failed) << "walking " << directory << ": " << failed.message();
    return names;
}

/// Cross-checks every shard staged under @p root that @p byArch names against the packer's
/// answer for its architecture: the UEDs it stages must be exactly those engines, so an empty
/// shard fails too. Returns the staged shards @p byArch does not name, which are not
/// cross-checked: a shard only wildcard packs reach has no key in the packer's answer.
std::set<std::string> crossCheckShards(const std::filesystem::path& root,
                                       const std::map<std::string, std::set<std::string>>& byArch)
{
    std::set<std::string> notCrossChecked;
    for(const auto& shard : stagedShards(root))
    {
        const auto own = byArch.find(shard);
        if(own == byArch.end())
        {
            notCrossChecked.insert(shard);
            continue;
        }
        const auto inShard = stagedUedNames(root / shard);
        EXPECT_EQ(inShard, own->second) << "shard " << shard << " stages: " << joined(inShard)
                                        << "\npacker: " << joined(own->second);
    }
    return notCrossChecked;
}

/// The current runtime's UED records whose file lies under @p root, in record order.
std::vector<UedRecord> recordsUnder(const std::filesystem::path& root)
{
    const auto runtime = lazyRuntime();
    const auto& all = runtime->catalog().records();
    std::vector<UedRecord> records;
    records.reserve(all.size());
    for(const auto& record : all)
    {
        if(isUnder(record.path, root))
        {
            records.push_back(record);
        }
    }
    return records;
}

/// @p arch as a device reports it: a generic target (`gfx11-generic`) becomes its first
/// member, every other entry stays as written.
std::string deviceArchFor(const std::string& arch)
{
    if(hipdnn_plugin_sdk::isGenericShapedArchName(arch))
    {
        const auto* row = hipdnn_plugin_sdk::findGenericTarget(arch);
        if(row != nullptr && row->memberCount > 0)
        {
            return std::string(row->members[0]);
        }
    }
    return arch;
}

/// Every architecture a pack of @p records claims, read from the lazy descriptor index (the
/// eager set's packs for a pack whose `arch` follows its kernels), each as a device of that
/// architecture reports it.
std::vector<std::string> claimedArches(const std::vector<UedRecord>& records)
{
    const auto runtime = lazyRuntime();
    const auto index
        = hipdnn_plugin_sdk::ingestor::detail::buildDescriptorIndex(runtime->catalog().roots());
    std::set<std::string> arches;
    for(const auto& record : records)
    {
        const auto packs = index.enginePacks.find(record.id);
        if(packs != index.enginePacks.end())
        {
            for(const auto& key : packs->second)
            {
                for(const auto& arch : key.second)
                {
                    arches.insert(deviceArchFor(arch));
                }
            }
        }
        if(index.engineArchDeferredPacks.count(record.id) == 0)
        {
            continue;
        }
        for(const auto& set : discoverDescriptorSets())
        {
            if(set.engine.name != record.name)
            {
                continue;
            }
            for(const auto& pack : set.packs)
            {
                for(const auto& arch : pack.arch)
                {
                    arches.insert(deviceArchFor(arch));
                }
            }
        }
    }
    return {arches.begin(), arches.end()};
}

struct CorpusGraph
{
    std::string label;
    flatbuffers::FlatBufferBuilder graph;
};

/// A composed PReLU graph in the shape hipkernel:PRelu matches (TestHipMlopsPreluPack.cpp),
/// FLOAT storage over a 2x3x5x7 input with per-channel alpha. Forward is
/// y = select(x, x * alpha, x > zero): three pointwise nodes. Backward is
/// dx = select(dy, dy * alpha, x > zero) and dalpha = sum(select(zero, dy * x, x > zero)):
/// five pointwise nodes and an ADD reduction.
flatbuffers::FlatBufferBuilder buildPreluGraph(bool backward)
{
    using data_objects::DataType;
    using data_objects::PointwiseMode;
    constexpr int64_t X = 1;
    constexpr int64_t ALPHA = 2;
    constexpr int64_t ZERO = 3;
    constexpr int64_t DY = 4;
    constexpr int64_t Y = 5;
    constexpr int64_t DX = 6;
    constexpr int64_t DALPHA = 7;
    constexpr int64_t MASK = 10;
    const std::vector<int64_t> dims{2, 3, 5, 7};
    const std::vector<int64_t> alphaDims{1, 3, 1, 1};
    const std::vector<int64_t> scalarDims{1, 1, 1, 1};

    data_objects::GraphT graph;
    const auto addTensor
        = [&](int64_t uid, const std::vector<int64_t>& tensorDims, bool isVirtual) {
              auto tensor = std::make_unique<data_objects::TensorAttributesT>();
              tensor->uid = uid;
              tensor->data_type = uid == MASK ? DataType::BOOLEAN : DataType::FLOAT;
              tensor->dims = tensorDims;
              tensor->strides = hipdnn_data_sdk::utilities::generateStrides(tensorDims);
              tensor->virtual_ = isVirtual;
              graph.tensors.push_back(std::move(tensor));
          };
    const auto addNode = [&graph](auto attributes) {
        auto node = std::make_unique<data_objects::NodeT>();
        node->compute_data_type = DataType::FLOAT;
        node->attributes.Set(std::move(attributes));
        graph.nodes.push_back(std::move(node));
    };
    const auto pointwise = [&](PointwiseMode mode,
                               int64_t in0,
                               int64_t in1,
                               int64_t out,
                               std::optional<int64_t> mask = std::nullopt) {
        data_objects::PointwiseAttributesT attributes;
        attributes.operation = mode;
        attributes.in_0_tensor_uid = in0;
        attributes.in_1_tensor_uid = in1;
        attributes.in_2_tensor_uid = mask;
        attributes.out_0_tensor_uid = out;
        addNode(attributes);
        if(out >= MASK)
        {
            addTensor(out, dims, true);
        }
    };

    addTensor(X, dims, false);
    addTensor(ALPHA, alphaDims, false);
    addTensor(ZERO, scalarDims, false);
    pointwise(PointwiseMode::CMP_GT, X, ZERO, MASK);
    if(backward)
    {
        addTensor(DY, dims, false);
        addTensor(DX, dims, false);
        addTensor(DALPHA, alphaDims, false);
        pointwise(PointwiseMode::MUL, DY, ALPHA, 11);
        pointwise(PointwiseMode::BINARY_SELECT, DY, 11, DX, MASK);
        pointwise(PointwiseMode::MUL, DY, X, 12);
        pointwise(PointwiseMode::BINARY_SELECT, ZERO, 12, 13, MASK);
        data_objects::ReductionAttributesT reduction;
        reduction.mode = data_objects::ReductionMode::ADD;
        reduction.in_tensor_uid = 13;
        reduction.out_tensor_uid = DALPHA;
        reduction.is_deterministic = true;
        addNode(reduction);
    }
    else
    {
        addTensor(Y, dims, false);
        pointwise(PointwiseMode::MUL, X, ALPHA, 11);
        pointwise(PointwiseMode::BINARY_SELECT, X, 11, Y, MASK);
    }

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(data_objects::CreateGraph(builder, &graph));
    return builder;
}

/// @p source with a RELU_FWD pointwise node appended that reads its tensor @p uid, which turns
/// virtual, and writes a new tensor of the same shape: a fused graph holding the families of
/// @p source and pointwise.
flatbuffers::FlatBufferBuilder withReluEpilogue(const flatbuffers::FlatBufferBuilder& source,
                                                int64_t uid)
{
    auto graph = data_objects::UnPackGraph(source.GetBufferPointer());
    int64_t outputUid = 1;
    data_objects::TensorAttributesT* input = nullptr;
    for(auto& tensor : graph->tensors)
    {
        outputUid = std::max(outputUid, tensor->uid + 1);
        if(tensor->uid == uid)
        {
            input = tensor.get();
        }
    }
    EXPECT_NE(input, nullptr) << "the graph holds no tensor " << uid;
    if(input != nullptr)
    {
        input->virtual_ = true;
        auto output = std::make_unique<data_objects::TensorAttributesT>();
        output->uid = outputUid;
        output->name = "relu_out";
        output->data_type = input->data_type;
        output->dims = input->dims;
        output->strides = input->strides;
        graph->tensors.push_back(std::move(output));
    }

    data_objects::PointwiseAttributesT relu;
    relu.operation = data_objects::PointwiseMode::RELU_FWD;
    relu.in_0_tensor_uid = uid;
    relu.out_0_tensor_uid = outputUid;
    auto node = std::make_unique<data_objects::NodeT>();
    node->name = "relu";
    node->compute_data_type = data_objects::DataType::FLOAT;
    node->attributes.Set(relu);
    graph->nodes.push_back(std::move(node));

    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(data_objects::CreateGraph(builder, graph.get()));
    return builder;
}

/// The graphs every shipped engine is asked about: each `NodeAttributes` arm the shipped
/// engines serve, in the shapes and dtypes their own suites serve, the fused graphs of
/// RFC 0028 § 7.1 (at least one per shipped `"only"` engine that holds its family beside
/// another), and a family no ingestor engine claims.
std::vector<CorpusGraph> corpusGraphs()
{
    using data_objects::DataType;
    std::vector<CorpusGraph> graphs;
    graphs.reserve(48);
    const auto add = [&graphs](std::string label, flatbuffers::FlatBufferBuilder graph) {
        graphs.push_back(CorpusGraph{std::move(label), std::move(graph)});
    };

    add("matmul", test_graphs::createValidMatmulGraph());
    add("matmul + bias + activation", test_graphs::createValidMatmulBiasActivGraph());

    add("pointwise add (one node)", packs::buildPointwiseGraph());
    add("pointwise relu (one node)",
        test_graphs::createPointwiseGraph(test_graphs::PointwiseGraphSpec::unary()));

    // Convolution, NCHW FLOAT and the NHWC 16-bit 3x3 shape of the AOT-instance engines.
    const std::vector<int64_t> nhwcImage{2, 32, 14, 14};
    const std::vector<int64_t> nhwcImageStrides{6272, 1, 448, 32};
    const std::vector<int64_t> nhwcFilter{32, 32, 3, 3};
    const std::vector<int64_t> nhwcFilterStrides{288, 1, 96, 32};
    const std::vector<int64_t> unitPad{1, 1};
    const std::vector<int64_t> unitStep{1, 1};
    add("convolution forward", test_graphs::createValidConvFwdGraph());
    add("convolution backward data", test_graphs::createValidConvBwdGraph());
    add("convolution backward filter", test_graphs::createValidConvWrwGraph());
    for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
    {
        const std::string suffix
            = std::string(", NHWC 3x3 ") + data_objects::EnumNameDataType(dtype);
        add("convolution forward" + suffix,
            test_graphs::createValidConvFwdGraph(nhwcImage,
                                                 nhwcImageStrides,
                                                 nhwcFilter,
                                                 nhwcFilterStrides,
                                                 nhwcImage,
                                                 nhwcImageStrides,
                                                 unitPad,
                                                 unitPad,
                                                 unitStep,
                                                 unitStep,
                                                 dtype));
        add("convolution backward data" + suffix,
            test_graphs::createValidConvBwdGraph(nhwcImage,
                                                 nhwcImageStrides,
                                                 nhwcFilter,
                                                 nhwcFilterStrides,
                                                 nhwcImage,
                                                 nhwcImageStrides,
                                                 unitPad,
                                                 unitPad,
                                                 unitStep,
                                                 unitStep,
                                                 dtype));
    }
    // dx (uid 3) feeds a RELU: convolution backward data beside pointwise.
    add("convolution backward data + activation, NHWC 3x3 HALF",
        withReluEpilogue(test_graphs::createValidConvBwdGraph(nhwcImage,
                                                              nhwcImageStrides,
                                                              nhwcFilter,
                                                              nhwcFilterStrides,
                                                              nhwcImage,
                                                              nhwcImageStrides,
                                                              unitPad,
                                                              unitPad,
                                                              unitStep,
                                                              unitStep,
                                                              DataType::HALF),
                         3));
    add("convolution + activation", test_graphs::createValidConvFwdActivGraph());
    add("convolution + bias + activation", test_graphs::createValidConvFwdBiasActivGraph());

    add("batchnorm inference", test_graphs::createValidBatchnormInferenceGraph());
    add("batchnorm inference (variance ext)",
        test_graphs::createValidBatchnormWithVarianceInferenceGraph());
    add("batchnorm inference + activation", test_graphs::createValidBatchnormFwdInferActGraph());
    add("batchnorm training", test_graphs::createValidBatchnormFwdTrainingGraph());
    add("batchnorm backward", test_graphs::createValidBatchnormBwdGraph());

    add("layernorm forward", test_graphs::createValidLayernormFpropGraph());
    add("layernorm backward", test_graphs::createValidLayernormBwdGraph());
    add("rmsnorm forward", test_graphs::createValidRMSNormGraph());
    add("rmsnorm forward + activation", test_graphs::createValidRMSNormActivationGraph());
    add("rmsnorm backward", test_graphs::createValidRMSNormBwdGraph());
    add("rmsnorm backward + activation backward",
        test_graphs::createValidRMSNormBwdActivationGraph());
    add("resample forward", test_graphs::createValidResampleFwdGraph());
    add("resample backward", test_graphs::createValidResampleBwdGraph());
    add("prelu forward (composed pointwise)", buildPreluGraph(false));
    add("prelu backward (composed pointwise + ADD reduction)", buildPreluGraph(true));

    // SDPA forward: the test SDK's graphs, then the default graph of each attention family.
    const std::vector<int64_t> sdpaDims{4, 8, 256, 128};
    const auto sdpaStrides = hipdnn_data_sdk::utilities::generateStrides(sdpaDims);
    add("sdpa forward", test_graphs::createValidSdpaFwdGraph());
    add("sdpa forward, BFLOAT16 head dim 128",
        test_graphs::createValidSdpaFwdGraph(sdpaDims,
                                             sdpaStrides,
                                             sdpaDims,
                                             sdpaStrides,
                                             sdpaDims,
                                             sdpaStrides,
                                             sdpaDims,
                                             sdpaStrides,
                                             DataType::BFLOAT16,
                                             DataType::FLOAT));
    add("sdpa backward", test_graphs::createValidSdpaBwdGraph());
    for(const auto dtype : {DataType::BFLOAT16, DataType::HALF})
    {
        const std::string suffix = std::string(", ") + data_objects::EnumNameDataType(dtype);
        packs::attention_dense_graphs::GraphSpec dense;
        dense.dataType = dtype;
        add("sdpa forward, dense top-left causal" + suffix,
            packs::attention_dense_graphs::buildGraph(dense));
        packs::unified2d::GraphSpec prefill;
        prefill.dataType = dtype;
        add("sdpa forward, unified prefill" + suffix,
            packs::unified_attention::buildSdpaGraph(prefill));
        packs::gfx942_unified2d::GraphSpec bottomRight;
        bottomRight.dataType = dtype;
        add("sdpa forward, unified bottom-right prefill" + suffix,
            packs::unified_attention::buildSdpaGraph(bottomRight));
        packs::unified3d::GraphSpec decode;
        decode.dataType = dtype;
        add("sdpa forward, unified decode" + suffix,
            packs::unified_attention::buildSdpaGraph(decode));
        packs::gfx942_unified_3d::GraphSpec paged;
        paged.dataType = dtype;
        add("sdpa forward, decode bottom-right causal" + suffix,
            packs::gfx942_unified_3d::buildGraph(paged));
    }

#ifdef HIPDNN_ENGINE_FLYDSL
    for(const auto dtype : {DataType::BFLOAT16, DataType::HALF})
    {
        const std::string suffix = std::string(", ") + data_objects::EnumNameDataType(dtype);
        packs::SdpaGraphSpec prefill;
        prefill.dataType = dtype;
        add("sdpa forward, FlyDSL prefill head dim 64" + suffix,
            packs::buildFlydslSdpaRdnaGraph(prefill));
        packs::SdpaGraphSpec wide = prefill;
        wide.headDim = 128;
        add("sdpa forward, FlyDSL prefill head dim 128" + suffix,
            packs::buildFlydslSdpaRdnaGraph(wide));
        packs::SdpaGraphSpec decode = wide;
        decode.seqLenQ = 1;
        decode.seqLenKv = 512;
        add("sdpa forward, FlyDSL decode" + suffix, packs::buildFlydslSdpaRdnaGraph(decode));
        packs::SdpaBwdSpec backward;
        backward.dtype = dtype;
        add("sdpa backward, FlyDSL" + suffix, packs::buildSdpaBwdGraph(backward));
        add("rmsnorm forward, FlyDSL" + suffix, packs::buildFlydslRmsNormGraph(dtype));
        packs::RmsNormBwdGraphSpec rmsnormBackward;
        rmsnormBackward.dataType = dtype;
        add("rmsnorm backward, FlyDSL" + suffix,
            packs::buildFlydslRmsNormBwdGraph(rmsnormBackward));
    }
#endif
    return graphs;
}

/// The engine the eager loader builds for @p record: makeEngine over the eager set and its
/// discovered shared state, as a Container built before the lazy runtime held it. Null when
/// the eager loader keeps no set of that name.
std::unique_ptr<Engine> eagerEngineFor(const UedRecord& record)
{
    for(const auto& set : discoverDescriptorSets())
    {
        if(set.engine.name == record.name)
        {
            return hipdnn_plugin_sdk::ingestor::makeEngine<Handle, Settings, Context>(
                withComputedBehaviorNotes(set),
                discoveredSharedState(set.engine.id),
                deviceResolver());
        }
    }
    return nullptr;
}

std::set<int64_t> asSet(const std::vector<int64_t>& ids)
{
    return {ids.begin(), ids.end()};
}

/// The shipped engines of the current runtime, the architectures their packs claim, and the
/// corpus. Empty records when this configuration loads no production root.
struct ShippedSetup
{
    std::optional<std::filesystem::path> root;
    std::vector<UedRecord> records;
    std::vector<std::string> arches;
};

ShippedSetup shippedSetup()
{
    ShippedSetup setup;
    setup.root = productionRoot();
    if(setup.root)
    {
        setup.records = recordsUnder(*setup.root);
        setup.arches = claimedArches(setup.records);
    }
    return setup;
}

/// A fresh runtime and fresh eager reference states for every case.
class RediscoveredEngineSelection : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // A fresh runtime: no engine completed, no index, no decline.
        rediscoverSharedStatesForTesting();
    }

    Handle _handle;
};

/// The cases that walk the shipped tree or build its engines; standard tier.
class TestLazyShippedEngineSelection : public RediscoveredEngineSelection
{
};

/// The plan restore case, which needs a device; standard tier.
class TestGpuLazyPlanRestore : public RediscoveredEngineSelection
{
};

// RFC 0028 § 7.1 census: the engines loaded from the production root are exactly the
// UEDs staged in it, over every shard directory (one only wildcard packs reach included), and
// each carries a valid `operations`. A family that is dropped, or one that appears unbidden,
// fails here instead of changing every case below. Each shard the packer's per-architecture
// answer (hkp_product_engines_by_arch()) names is cross-checked against it exactly; a shard
// it does not name is reported as not cross-checked, which is neither a failure nor a skip.
TEST_F(TestLazyShippedEngineSelection, TheEnginesLoadedFromTheProductionRootAreEveryUedStagedThere)
{
    const auto root = productionRoot();
    if(!root)
    {
        GTEST_SKIP() << NO_PRODUCTION_ROOT;
    }

    const auto runtime = lazyRuntime();
    const auto& roots = runtime->catalog().roots();
    EXPECT_TRUE(
        std::any_of(roots.begin(),
                    roots.end(),
                    [&root](const auto& searched) { return normalized(searched) == *root; }))
        << "the lazy runtime does not search the production root " << *root;

    std::set<std::string> loaded;
    for(const auto& record : recordsUnder(*root))
    {
        loaded.insert(record.name);
        EXPECT_FALSE(record.operations.empty())
            << "'" << record.name << "' ships without `operations`";
        hipdnn_plugin_sdk::ingestor::EngineDescriptor engine{};
        engine.name = record.name;
        engine.operations = record.operations;
        EXPECT_NO_THROW(static_cast<void>(hipdnn_plugin_sdk::ingestor::engineOperationMask(engine)))
            << "'" << record.name << "' names an opcode outside the vocabulary";
    }

    const auto staged = stagedUedNames(*root);
    EXPECT_FALSE(staged.empty()) << "the production root " << *root << " stages no UED";
    EXPECT_EQ(loaded, staged) << "loaded: " << joined(loaded) << "\nstaged: " << joined(staged);

    std::string notCrossChecked = "every staged shard";
    if(HKP_PRODUCT_ENGINES_BY_ARCH_KNOWN != 0)
    {
        notCrossChecked = joined(crossCheckShards(*root, productEnginesByArch()));
    }
    if(!notCrossChecked.empty())
    {
        RecordProperty("not_cross_checked", notCrossChecked);
        std::cout << "not cross-checked: " << notCrossChecked << '\n';
    }
}

// RFC 0028 § 3.1 and § 7.1 (zero-non-UED-at-load): plugin load opens no descriptor file of the
// shipped tree but its UEDs, and builds no descriptor index. What plugin load constructs (the
// lazy runtime, whose UED stage walks every root, and a Container with every engine of its
// table) runs under an INFO recorder, and no recorded line may name a non-UED descriptor file
// under the production root. A read is seen through what the loader logs: the eager load names
// every file it reads, a healthy one at INFO ("loaded"), and the positive control at the end
// requires that of every file checked here, so the check can fail for each of them. A read
// that logs nothing and builds no index is not seen.
TEST_F(TestLazyShippedEngineSelection, PluginLoadOpensNoShippedDescriptorButTheUeds)
{
    const auto root = productionRoot();
    if(!root)
    {
        GTEST_SKIP() << NO_PRODUCTION_ROOT;
    }

    // The loader's own walk decides what is a descriptor file; it opens none of them. Logged
    // paths are quoted and escaped, so a file is matched by its name.
    std::set<std::string> others;
    for(const auto& [path, type] : hipdnn_plugin_sdk::ingestor::detail::descriptorFilesUnder(*root))
    {
        if(type->suffix != hipdnn_plugin_sdk::ingestor::detail::SUFFIX_UED)
        {
            others.insert(path.filename().string());
        }
    }
    ASSERT_FALSE(others.empty()) << "the production root " << *root
                                 << " stages no descriptor file but UEDs";
    const auto named = [&others](const auto& logs) {
        std::set<std::string> found;
        for(const auto& log : logs)
        {
            for(const auto& name : others)
            {
                if(log.message.find(name) != std::string::npos)
                {
                    found.insert(name);
                }
            }
        }
        return found;
    };

    auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    // What plugin load runs, whatever an earlier case left: the native symbols, then the UED
    // stage over every root.
    resetLazyRuntimeForTesting();
    const auto runtime = lazyRuntime();
    {
        const Container container;
    }
    const auto atLoad = named(recorder.getRecordedLogs());
    EXPECT_TRUE(atLoad.empty()) << "plugin load named " << atLoad.size()
                                << " non-UED descriptor file(s) under " << *root << ": "
                                << joined(atLoad);
    EXPECT_FALSE(runtime->catalog().indexBuilt()) << "plugin load built the descriptor index";

    // Positive control: the eager load reads every one of them and names it.
    recorder.clearLogs();
    static_cast<void>(hipdnn_plugin_sdk::ingestor::loadDescriptorCatalog(*root));
    const auto eager = named(recorder.getRecordedLogs());
    std::set<std::string> unnamed;
    std::set_difference(others.begin(),
                        others.end(),
                        eager.begin(),
                        eager.end(),
                        std::inserter(unnamed, unnamed.end()));
    EXPECT_TRUE(unnamed.empty()) << "the eager load logged no line naming " << unnamed.size()
                                 << " of the " << others.size()
                                 << " non-UED descriptor file(s): " << joined(unnamed);
}

// The per-shard cross-check on a synthetic root: a shard the packer names must stage exactly
// its engines (a mismatch, an empty shard included, fails), a shard for an architecture the
// answer does not name is returned as not cross-checked without failing, and a directory that
// is not an architecture shard is no shard.
TEST(TestLazyEngineSelection, TheCensusCrossChecksNamedShardsAndReportsTheOthers)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("lazycensus");
    const auto& root = scratch.path();
    const auto stage = [&root](const char* shard, const char* file, const char* name) {
        std::filesystem::create_directories(root / shard);
        std::ofstream(root / shard / file, std::ios::binary)
            << R"({"version": "1.2", "name": ")" << name << R"("})";
    };
    stage("gfx942", "tagged.ued.json", "hipkernel:Tagged");
    stage("gfx942", "wildcard.ued.json", "hipkernel:Wildcard");
    stage("gfx9999", "wildcard.ued.json", "hipkernel:Wildcard");
    std::filesystem::create_directories(root / "gfx950");
    std::filesystem::create_directories(root / "asm_sdpa");
    EXPECT_EQ(stagedShards(root), (std::set<std::string>{"gfx942", "gfx950", "gfx9999"}));

    const std::map<std::string, std::set<std::string>> matching{
        {"gfx942", {"hipkernel:Tagged", "hipkernel:Wildcard"}}};
    EXPECT_EQ(crossCheckShards(root, matching), (std::set<std::string>{"gfx950", "gfx9999"}));

    const std::map<std::string, std::set<std::string>> missingOne{
        {"gfx942", {"hipkernel:Tagged", "hipkernel:Other", "hipkernel:Wildcard"}}};
    EXPECT_NONFATAL_FAILURE(static_cast<void>(crossCheckShards(root, missingOne)),
                            "shard gfx942 stages");

    const std::map<std::string, std::set<std::string>> emptyShard{
        {"gfx942", {"hipkernel:Tagged", "hipkernel:Wildcard"}}, {"gfx950", {"hipkernel:Other"}}};
    EXPECT_NONFATAL_FAILURE(static_cast<void>(crossCheckShards(root, emptyShard)),
                            "shard gfx950 stages");
}

// RFC 0028 § 7.1 census: a shipped UED the production root does not load is reported as not
// covered, never as passed.
TEST_F(TestLazyShippedEngineSelection, EveryShippedEngineThisBuildDoesNotPackIsReportedNotCovered)
{
    const auto shipped = splitList(HKP_SHIPPED_UED_NAMES);
    ASSERT_FALSE(shipped.empty()) << "no shipped UED was found at configure time";

    std::set<std::string> covered;
    const auto root = productionRoot();
    if(root)
    {
        for(const auto& record : recordsUnder(*root))
        {
            covered.insert(record.name);
        }
    }
    std::set<std::string> notCovered;
    std::set_difference(shipped.begin(),
                        shipped.end(),
                        covered.begin(),
                        covered.end(),
                        std::inserter(notCovered, notCovered.end()));
    if(!notCovered.empty())
    {
        GTEST_SKIP() << notCovered.size() << " shipped engine(s) the production root does not "
                     << "load, so not covered by the cases here: " << joined(notCovered);
    }
}

// RFC 0028 § 7.1 mis-tag guard. For every shipped engine, every architecture its packs claim
// and every corpus graph, the ids admitted by proxies behind the operation gate equal, order
// included, those admitted by proxies registered without it and those admitted by the real
// engines built from the same records (same keys, same insertion order, so the iteration
// orders are comparable). Every engine but the helper engines is admitted somewhere, so the
// equality cannot hold by absence; the helper engines are compared like every other engine.
TEST_F(TestLazyShippedEngineSelection, TheOperationGateAdmitsWhatEveryShippedEngineAdmitsWithoutIt)
{
    const auto setup = shippedSetup();
    if(!setup.root)
    {
        GTEST_SKIP() << NO_PRODUCTION_ROOT;
    }
    ASSERT_FALSE(setup.records.empty()) << "no UED record lies under " << *setup.root;
    ASSERT_FALSE(setup.arches.empty()) << "no pack of a shipped engine claims an architecture";

    const auto corpus = corpusGraphs();
    std::map<int64_t, std::size_t> admissions;
    for(const auto& arch : setup.arches)
    {
        SCOPED_TRACE(arch);
        rediscoverSharedStatesForTesting();
        const ArchDeviceResolver resolver(arch);
        const ScopedDeviceResolver substituted(resolver);
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager gated{pool};
        ApplicabilityManager bypassed{pool};
        ApplicabilityManager real{pool};
        bool everyEngineBuilt = true;
        for(const auto& record : recordsUnder(*setup.root))
        {
            addLazyIngestorEngine(gated, record, lazyRuntime());
            // Registered without a gate, so every graph reaches the proxy's own matcher: the
            // reference the gated admissions are compared against.
            bypassed.addEngine(
                makeLazyIngestorEngine(record, lazyRuntime()), record.name, record.sdkVersion);
            auto engine = eagerEngineFor(record);
            if(engine == nullptr)
            {
                ADD_FAILURE() << "the eager loader keeps no engine for '" << record.name << "'";
                everyEngineBuilt = false;
                continue;
            }
            real.addEngine(std::move(engine), record.name, record.sdkVersion);
        }
        ASSERT_EQ(gated.getAllEngineIds(), bypassed.getAllEngineIds());
        if(everyEngineBuilt)
        {
            ASSERT_EQ(gated.getAllEngineIds(), real.getAllEngineIds());
        }

        for(const auto& entry : corpus)
        {
            SCOPED_TRACE(entry.label);
            const auto graph = wrap(entry.graph);
            const auto withGate = gated.getApplicableEngineIds(_handle, graph);
            const auto withoutGate = bypassed.getApplicableEngineIds(_handle, graph);
            EXPECT_EQ(withGate, withoutGate) << "a tag omits a family its engine serves";
            if(everyEngineBuilt)
            {
                EXPECT_EQ(withGate, real.getApplicableEngineIds(_handle, graph))
                    << "the proxies admit other ids, or in another order, than the real engines";
            }
            for(const auto engineId : withoutGate)
            {
                ++admissions[engineId];
            }
        }
    }

    for(const auto& record : setup.records)
    {
        const auto admitted = admissions[record.engineId];
        if(const auto* helper = findHelperEngine(record.name))
        {
            EXPECT_EQ(record.operations, std::vector<std::string>{std::string(helper->family)})
                << "the helper engine '" << record.name << "' is tagged for another family";
            EXPECT_EQ(admitted, 0u)
                << "the helper engine '" << record.name
                << "' admits a graph; it no longer belongs on the exemption list";
            continue;
        }
        EXPECT_GT(admitted, 0u) << "'" << record.name
                                << "' is admitted by no corpus graph on any claimed architecture: "
                                   "the corpus misses its shape, or no claimed device serves it";
    }
}

// RFC 0028 § 2.1 and § 6: a shipped `"only"` engine is never asked about a corpus graph that
// holds its family beside another one (a fused graph of its family), so such a graph completes
// nothing of it, on any claimed architecture; and a corpus graph of its family alone is asked
// and admitted on at least one. The corpus must hold both a fused graph of its family and a
// graph of its family alone for every such engine; an engine that lacks either fails. Covers
// every shipped engine whose `operations_match` is `"only"`, read from its record rather than
// named here.
TEST_F(TestLazyShippedEngineSelection, EveryShippedOnlyEngineSkipsFusedGraphsAndServesItsOwnFamily)
{
    const auto setup = shippedSetup();
    if(!setup.root)
    {
        GTEST_SKIP() << NO_PRODUCTION_ROOT;
    }
    ASSERT_FALSE(setup.arches.empty());
    std::vector<UedRecord> onlyEngines;
    std::copy_if(
        setup.records.begin(),
        setup.records.end(),
        std::back_inserter(onlyEngines),
        [](const UedRecord& record) { return record.operationsMatch == OperationsMatch::ONLY; });
    if(onlyEngines.empty())
    {
        GTEST_SKIP() << "this build packs no \"only\" engine, so the mode is not covered";
    }

    const auto corpus = corpusGraphs();
    for(const auto& record : onlyEngines)
    {
        SCOPED_TRACE(record.name);
        hipdnn_plugin_sdk::ingestor::EngineDescriptor descriptor{};
        descriptor.name = record.name;
        descriptor.operations = record.operations;
        const auto engineMask = hipdnn_plugin_sdk::ingestor::engineOperationMask(descriptor);
        std::vector<const CorpusGraph*> fused;
        std::vector<const CorpusGraph*> own;
        fused.reserve(corpus.size());
        own.reserve(corpus.size());
        for(const auto& entry : corpus)
        {
            const auto graphMask
                = hipdnn_plugin_sdk::ingestor::graphOperationMask(wrap(entry.graph));
            if(hipdnn_plugin_sdk::ingestor::considered(
                   engineMask, OperationsMatch::ONLY, graphMask))
            {
                own.push_back(&entry);
            }
            else if((engineMask & graphMask).any())
            {
                fused.push_back(&entry);
            }
        }
        if(own.empty())
        {
            ADD_FAILURE() << "the corpus holds no graph of this engine's family alone";
            continue;
        }
        if(fused.empty())
        {
            ADD_FAILURE() << "the corpus holds no fused graph of this engine's family";
            continue;
        }

        bool admitted = false;
        for(const auto& arch : setup.arches)
        {
            SCOPED_TRACE(arch);
            rediscoverSharedStatesForTesting();
            const ArchDeviceResolver resolver(arch);
            const ScopedDeviceResolver substituted(resolver);
            WorkerBudget budget{8};
            ApplicabilityPool pool{budget};
            ApplicabilityManager manager{pool};
            addLazyIngestorEngine(manager, record, lazyRuntime());
            for(const auto* entry : fused)
            {
                SCOPED_TRACE(entry->label);
                EXPECT_TRUE(manager.getApplicableEngineIds(_handle, wrap(entry->graph)).empty());
                EXPECT_EQ(lazyRuntime()->catalog().completionState(record.engineId),
                          CompletionState::NOT_STARTED)
                    << "a fused graph of its family completed an \"only\" engine";
            }
            for(const auto* entry : own)
            {
                const auto ids = manager.getApplicableEngineIds(_handle, wrap(entry->graph));
                admitted
                    = admitted || std::find(ids.begin(), ids.end(), record.engineId) != ids.end();
            }
        }
        EXPECT_TRUE(admitted) << "no corpus graph of its family alone is admitted on any "
                                 "claimed architecture";
    }
}

// RFC 0028 § 4.1 parity: over every shipped engine, every claimed architecture and every corpus
// graph, the staged walk of one manager holding every proxy admits the same ids as the guarded
// sequential loop and the base loop. A proxy is always staged, so those two take one proxy per
// manager, and their union is compared as a set.
TEST_F(TestLazyShippedEngineSelection, EveryApplicabilityPathAdmitsTheSameShippedEngines)
{
    const auto setup = shippedSetup();
    if(!setup.root)
    {
        GTEST_SKIP() << NO_PRODUCTION_ROOT;
    }
    ASSERT_GE(setup.records.size(), 2u) << "the staged walk needs two shipped engines";
    ASSERT_FALSE(setup.arches.empty());

    const auto corpus = corpusGraphs();
    for(const auto& arch : setup.arches)
    {
        SCOPED_TRACE(arch);
        rediscoverSharedStatesForTesting();
        const ArchDeviceResolver resolver(arch);
        const ScopedDeviceResolver substituted(resolver);
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        const auto records = recordsUnder(*setup.root);

        ApplicabilityManager staged{pool};
        std::vector<std::unique_ptr<ApplicabilityManager>> guarded;
        std::vector<std::unique_ptr<ApplicabilityManager>> base;
        guarded.reserve(records.size());
        base.reserve(records.size());
        for(const auto& record : records)
        {
            addLazyIngestorEngine(staged, record, lazyRuntime());

            auto sequential = std::make_unique<ApplicabilityManager>(pool);
            addBelowTheFloorEngine(*sequential);
            addLazyIngestorEngine(*sequential, record, lazyRuntime());
            EXPECT_EQ(sequential->stagedEngineCount(), 1u);
            guarded.push_back(std::move(sequential));

            auto lone = std::make_unique<ApplicabilityManager>(pool);
            addLazyIngestorEngine(*lone, record, lazyRuntime());
            base.push_back(std::move(lone));
        }
        ASSERT_GE(staged.stagedEngineCount(), 2u);

        for(const auto& entry : corpus)
        {
            SCOPED_TRACE(entry.label);
            const auto graph = wrap(entry.graph);
            const auto stagedIds = asSet(staged.getApplicableEngineIds(_handle, graph));
            std::set<int64_t> guardedIds;
            for(const auto& manager : guarded)
            {
                const auto ids = manager->getApplicableEngineIds(_handle, graph);
                guardedIds.insert(ids.begin(), ids.end());
            }
            guardedIds.erase(BELOW_THE_FLOOR_ID);
            std::set<int64_t> baseIds;
            for(const auto& manager : base)
            {
                const auto ids = manager->getApplicableEngineIds(_handle, graph);
                baseIds.insert(ids.begin(), ids.end());
            }
            EXPECT_EQ(guardedIds, stagedIds) << "the guarded sequential loop";
            EXPECT_EQ(baseIds, stagedIds) << "the base loop";
        }
    }
}

// RFC 0028 § 4.4: threads with handles of their own race first graph queries and
// first by-id calls on two Containers of one load. Each engine completes once (one completion
// line), and each Container builds one engine object per engine. The race itself is checked
// only by a ThreadSanitizer build of this binary; elsewhere this case finds a double
// completion or a double build, not a data race.
TEST_F(TestLazyShippedEngineSelection,
       ConcurrentFirstUseCompletesEachEngineOnceAndBuildsOnePerContainer)
{
    const auto setup = shippedSetup();
    const ArchDeviceResolver resolver(setup.arches.empty() ? "gfx942" : setup.arches.front());
    const ScopedDeviceResolver substituted(resolver);
    rediscoverSharedStatesForTesting();
    const auto runtime = lazyRuntime();
    const auto& records = runtime->catalog().records();
    ASSERT_FALSE(records.empty());

    std::mutex buildsMutex;
    std::map<int64_t, std::size_t> builds;
    runtime->setEngineBuilderForTesting(
        [&buildsMutex, &builds](const LazyRuntime::Ready& ready) -> std::unique_ptr<Engine> {
            {
                const std::lock_guard<std::mutex> guard(buildsMutex);
                ++builds[hipdnn_data_sdk::utilities::engineNameToId(ready.engine.name)];
            }
            return hipdnn_plugin_sdk::ingestor::makeEngine<Handle, Settings, Context>(
                ready.engine, ready.completed->set, ready.state, deviceResolver());
        });

    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto corpus = corpusGraphs();
    const auto byIdGraph = test_graphs::createValidMatmulGraph();
    {
        Container first;
        Container second;
        const std::vector<ApplicabilityManager*> managers{&first.getEngineManager(),
                                                          &second.getEngineManager()};
        constexpr std::size_t THREADS = 8;
        std::atomic<std::size_t> waiting{THREADS};
        std::vector<std::thread> threads;
        threads.reserve(THREADS);
        for(std::size_t t = 0; t < THREADS; ++t)
        {
            threads.emplace_back([&, t] {
                Handle handle;
                auto& manager = *managers[t % managers.size()];
                waiting.fetch_sub(1, std::memory_order_acq_rel);
                while(waiting.load(std::memory_order_acquire) != 0)
                {
                    std::this_thread::yield();
                }
                for(std::size_t i = 0; i < records.size(); ++i)
                {
                    const auto engineId = records[(i + t) % records.size()].engineId;
                    static_cast<void>(exceptionMessageOf([&] {
                        hipdnnPluginConstData_t details{};
                        manager.getEngineDetails(handle, wrap(byIdGraph), engineId, details);
                    }));
                    const auto& entry = corpus[(i + t) % corpus.size()];
                    static_cast<void>(exceptionMessageOf([&] {
                        static_cast<void>(
                            manager.getApplicableEngineIds(handle, wrap(entry.graph)));
                    }));
                }
            });
        }
        for(auto& thread : threads)
        {
            thread.join();
        }
    }
    runtime->setEngineBuilderForTesting(nullptr);

    for(const auto& record : records)
    {
        SCOPED_TRACE(record.name);
        const auto state = runtime->catalog().completionState(record.engineId);
        ASSERT_NE(state, CompletionState::NOT_STARTED) << "no thread completed the engine";
        const auto built = builds[record.engineId];
        if(state == CompletionState::DECLINED)
        {
            EXPECT_EQ(built, 0u);
            EXPECT_EQ(countLogsContaining(HIPDNN_SEV_ERROR, "'" + record.name + "' declined"), 1u)
                << recorder.getRecordedLogsAsString();
            continue;
        }
        EXPECT_EQ(built, 2u) << "one engine object per Container";
        EXPECT_EQ(countLogsContaining(HIPDNN_SEV_INFO,
                                      "ingestor: engine '" + record.name + "' completed ("),
                  1u)
            << recorder.getRecordedLogsAsString();
    }
}

// RFC 0028 § 4.3: a by-id call on an engine no query has reached completes that engine and
// no other, with no graph that passes its gate.
TEST_F(TestLazyShippedEngineSelection, AByIdCallCompletesTheEngineItNamesAndNoOther)
{
    const auto graph = test_graphs::createValidMatmulGraph();
    const auto firstRecords = lazyRuntime()->catalog().records();
    ASSERT_FALSE(firstRecords.empty());
    for(const auto& target : {firstRecords.front(), firstRecords.back()})
    {
        SCOPED_TRACE(target.name);
        rediscoverSharedStatesForTesting();
        const auto runtime = lazyRuntime();
        Container container;
        // What the completed engine answers for a matmul graph is not asserted here.
        static_cast<void>(exceptionMessageOf([&] {
            hipdnnPluginConstData_t details{};
            container.getEngineManager().getEngineDetails(
                _handle, wrap(graph), target.engineId, details);
        }));
        EXPECT_EQ(runtime->catalog().completionState(target.engineId), CompletionState::COMPLETED);
        EXPECT_TRUE(runtime->catalog().indexBuilt());
        for(const auto& record : runtime->catalog().records())
        {
            if(record.engineId != target.engineId)
            {
                EXPECT_EQ(runtime->catalog().completionState(record.engineId),
                          CompletionState::NOT_STARTED)
                    << "'" << record.name << "' completed for a by-id call naming another engine";
            }
        }
    }
}

// RFC 0028 § 3.3 and § 7.1: completing a shipped engine by id, on every architecture its packs
// claim, makes none of the HIP calls the interposers of TestLazyHostOnlyCompletion.cpp count:
// no device, managed or pinned-host allocation or release, no device memory fill or copy, no
// code-object load and no synchronization. Every engine claiming an architecture must complete
// on it inside a counted window, so the case cannot pass on windows that completed nothing.
TEST_F(TestLazyShippedEngineSelection, CompletingEveryShippedEngineByIdMakesNoCountedHipCall)
{
#if defined(__linux__)
    const auto setup = shippedSetup();
    if(!setup.root)
    {
        GTEST_SKIP() << NO_PRODUCTION_ROOT;
    }
    ASSERT_FALSE(setup.records.empty()) << "no UED record lies under " << *setup.root;
    ASSERT_FALSE(setup.arches.empty()) << "no pack of a shipped engine claims an architecture";

    std::map<int64_t, std::set<std::string>> archesOf;
    for(const auto& record : setup.records)
    {
        const auto claimed = claimedArches({record});
        archesOf[record.engineId] = {claimed.begin(), claimed.end()};
    }

    const auto graph = test_graphs::createValidMatmulGraph();
    for(const auto& arch : setup.arches)
    {
        SCOPED_TRACE(arch);
        rediscoverSharedStatesForTesting();
        const ArchDeviceResolver resolver(arch);
        const ScopedDeviceResolver substituted(resolver);
        const auto runtime = lazyRuntime();
        Container container;
        auto& manager = container.getEngineManager();
        std::size_t expected = 0;
        std::size_t completed = 0;
        for(const auto& record : setup.records)
        {
            if(archesOf[record.engineId].count(arch) == 0)
            {
                continue;
            }
            SCOPED_TRACE(record.name);
            ++expected;
            HipCallCounts counted{};
            {
                const HipCallCounting counting;
                // What the completed engine answers for a matmul graph is not asserted here.
                static_cast<void>(exceptionMessageOf([&] {
                    hipdnnPluginConstData_t details{};
                    manager.getEngineDetails(_handle, wrap(graph), record.engineId, details);
                }));
                counted = HipCallCounting::counts();
            }
            EXPECT_EQ(counted, HipCallCounts{})
                << "completing '" << record.name << "' on " << arch << " made these HIP calls:\n"
                << nonZeroCounts(counted);
            const auto state = runtime->catalog().completionState(record.engineId);
            EXPECT_EQ(state, CompletionState::COMPLETED)
                << "'" << record.name << "' claims " << arch << " but did not complete";
            if(state == CompletionState::COMPLETED)
            {
                ++completed;
            }
        }
        EXPECT_GT(expected, 0u) << "no shipped engine claims " << arch;
        EXPECT_EQ(completed, expected);
    }
#else
    GTEST_SKIP() << "HIP call interposition needs ELF symbol resolution (Linux only)";
#endif
}

/// Destroys a saved plan's bytes and a restored context through the plugin API.
struct SavedPlanCleanup
{
    explicit SavedPlanCleanup(Handle& owner)
        : handle(&owner)
    {
    }

    ~SavedPlanCleanup()
    {
        if(context != nullptr)
        {
            static_cast<void>(hipdnnEnginePluginDestroyExecutionContext(handle, context));
        }
        if(bytes.ptr != nullptr)
        {
            static_cast<void>(hipdnnEnginePluginDestroySerializedExecutionContext(handle, &bytes));
        }
    }

    SavedPlanCleanup(const SavedPlanCleanup&) = delete;
    SavedPlanCleanup& operator=(const SavedPlanCleanup&) = delete;
    SavedPlanCleanup(SavedPlanCleanup&&) = delete;
    SavedPlanCleanup& operator=(SavedPlanCleanup&&) = delete;

    Handle* handle;
    hipdnnPluginConstData_t bytes{};
    hipdnnEnginePluginExecutionContext_t context = nullptr;
};

// RFC 0028 § 4.3: restoring a saved plan in a fresh load completes no engine and builds
// no descriptor index: the restore never consults the engine manager. Uses the packed
// Pointwise plan of the existing restore tests (TestPluginSerialization.cpp), so it needs a
// device the archive fixture was packed for.
TEST_F(TestGpuLazyPlanRestore, RestoringASavedPlanCompletesNoEngine)
{
    SKIP_IF_NO_DEVICES();
    const auto& packedCase = packs::POINTWISE_PACKED_PLAN_CASE;
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("lazyengineselection");
    packs::PackedPlan built;
    ASSERT_NO_FATAL_FAILURE(
        packs::buildPackedPlan(packedCase, packedCase.roundTripGraph(), scratch.path(), built));
    if(built.plan == nullptr)
    {
        GTEST_SKIP() << "nothing was packed for this device (" << built.deviceProperties.gcnArchName
                     << ")";
    }
    packedCase.fillInputs(built.tensors);

    Handle saveHandle;
    saveHandle.container = std::make_shared<Container>();
    std::vector<uint8_t> output;
    ASSERT_NO_FATAL_FAILURE(packs::runPlan(*built.plan, saveHandle, built.tensors, output));
    auto context = std::make_unique<Context>();
    context->setPlan(std::move(built.plan));

    Handle loadHandle;
    SavedPlanCleanup saved(loadHandle);
    ASSERT_EQ(hipdnnEnginePluginSerializeExecutionContext(&saveHandle, context.get(), &saved.bytes),
              HIPDNN_PLUGIN_STATUS_SUCCESS);
    ASSERT_NE(saved.bytes.ptr, nullptr);

    // A fresh load: what the restore completes is all that can be completed.
    rediscoverSharedStatesForTesting();
    const auto runtime = lazyRuntime();
    loadHandle.container = std::make_shared<Container>();
    ASSERT_EQ(hipdnnEnginePluginCreateExecutionContextFromSerialized(
                  &loadHandle, &saved.bytes, &saved.context),
              HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_NE(saved.context, nullptr);

    for(const auto& record : runtime->catalog().records())
    {
        EXPECT_EQ(runtime->catalog().completionState(record.engineId), CompletionState::NOT_STARTED)
            << "the restore completed '" << record.name << "'";
    }
    EXPECT_FALSE(runtime->catalog().indexBuilt()) << "the restore built the descriptor index";
}

class TestLazyDeclineEngineSelection : public ::testing::Test
{
protected:
    void SetUp() override
    {
        requireLazyDeclineRoot();
        if(IsSkipped() || HasFatalFailure())
        {
            return;
        }
        resetLazyRuntimeForTesting();
    }

    Handle _handle;
};

// RFC 0028 § 4.2: an engine that declines at completion leaves every other engine as it was:
// each engine the graph reaches still completes, the admitted ids are those of a manager that
// never held the declining engines, the declined ids stay advertised and out of every later
// query, in every Container of the load, and each decline is logged once.
TEST_F(TestLazyDeclineEngineSelection, ADeclinedEngineLeavesEveryOtherEngineAsItWas)
{
    const ArchDeviceResolver resolver("gfx942");
    const ScopedDeviceResolver substituted(resolver);
    const auto runtime = lazyRuntime();
    std::set<int64_t> declining;
    const auto& all = runtime->catalog().records();
    std::vector<UedRecord> others;
    others.reserve(all.size());
    for(const auto& record : all)
    {
        if(std::find(LAZY_DECLINE_ENGINES.begin(), LAZY_DECLINE_ENGINES.end(), record.name)
           != LAZY_DECLINE_ENGINES.end())
        {
            declining.insert(record.engineId);
        }
        else
        {
            others.push_back(record);
        }
    }
    ASSERT_EQ(declining.size(), LAZY_DECLINE_ENGINES.size());

    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto graph = packs::buildPointwiseGraph();
    const auto graphMask = hipdnn_plugin_sdk::ingestor::graphOperationMask(wrap(graph));
    std::set<int64_t> otherIds;
    for(const auto& record : others)
    {
        otherIds.insert(record.engineId);
    }
    const auto onlyRecords = [&otherIds](const std::vector<int64_t>& ids) {
        std::set<int64_t> kept;
        for(const auto engineId : ids)
        {
            if(otherIds.count(engineId) != 0)
            {
                kept.insert(engineId);
            }
        }
        return kept;
    };

    {
        Container container;
        auto& manager = container.getEngineManager();
        const auto first = manager.getApplicableEngineIds(_handle, wrap(graph));
        for(const auto engineId : declining)
        {
            EXPECT_EQ(runtime->catalog().completionState(engineId), CompletionState::DECLINED);
            EXPECT_EQ(std::find(first.begin(), first.end(), engineId), first.end());
        }
        for(const auto& record : others)
        {
            const auto gate = operationGateOf(record);
            if(hipdnn_plugin_sdk::ingestor::considered(gate.mask, gate.match, graphMask))
            {
                EXPECT_EQ(runtime->catalog().completionState(record.engineId),
                          CompletionState::COMPLETED)
                    << "'" << record.name << "' did not complete beside a declining engine";
            }
        }

        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager reference{pool};
        for(const auto& record : others)
        {
            addLazyIngestorEngine(reference, record, runtime);
        }
        EXPECT_EQ(onlyRecords(first),
                  onlyRecords(reference.getApplicableEngineIds(_handle, wrap(graph))))
            << "a declining engine changed what the other engines admit";

        for(int repeat = 0; repeat < 2; ++repeat)
        {
            const auto again = manager.getApplicableEngineIds(_handle, wrap(graph));
            EXPECT_EQ(asSet(again), asSet(first)) << "repeat " << repeat;
        }
    }
    {
        Container second;
        const auto ids = second.getEngineManager().getApplicableEngineIds(_handle, wrap(graph));
        for(const auto engineId : declining)
        {
            EXPECT_EQ(std::find(ids.begin(), ids.end(), engineId), ids.end())
                << "a second Container admitted a declined engine";
        }
    }

    const auto advertised = advertisedEngineIds();
    for(const auto engineId : declining)
    {
        EXPECT_NE(std::find(advertised.begin(), advertised.end(), engineId), advertised.end())
            << "a declined engine is no longer advertised";
    }
    for(const char* name : LAZY_DECLINE_ENGINES)
    {
        EXPECT_EQ(countLogsContaining(HIPDNN_SEV_ERROR,
                                      "'" + std::string(name) + "' declined at completion"),
                  1u)
            << recorder.getRecordedLogsAsString();
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
