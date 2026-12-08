// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlanBuilder.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelHeuristicFactory.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/EmptyDescriptorTree.hpp"

/**
 * @file TestPointwiseKpackDispatch.cpp
 * @brief The pointwise pack seen from the dispatch side once a kernel's code comes from
 *        a kpack archive rather than embedded source.
 *
 * Two questions, neither of which needs a device:
 *  - the workspace query is unchanged by the new source kind;
 *  - a kpack whose archive is absent costs only itself, and a sibling still serves
 *    -- the failure is raised at archive-open, before any HIP call.
 *
 * Both build their kpack coordinates by hand, because a path that never resolves is the
 * point of each. The case that needs a real archive -- two dispatches over one
 * (archive, toc_key, arch) loading one module -- is in TestConvFwdPack.cpp, against the
 * packed set this binary's own descriptor root carries.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using hip_kernel_provider::kernel_ingestor_engine::testing::BLOCK_SIZE_FIELD;
using hip_kernel_provider::kernel_ingestor_engine::testing::buildPointwiseGraph;
using hip_kernel_provider::kernel_ingestor_engine::testing::dispatchHandler;
using hip_kernel_provider::kernel_ingestor_engine::testing::DTYPE_FIELD;
using hip_kernel_provider::kernel_ingestor_engine::testing::emptyDescriptorTree;
using hip_kernel_provider::kernel_ingestor_engine::testing::GraphFixture;
using hip_kernel_provider::kernel_ingestor_engine::testing::matchesGraph;
using hip_kernel_provider::kernel_ingestor_engine::testing::POINTWISE_ADD;
using hip_kernel_provider::kernel_ingestor_engine::testing::testDeviceProperties;
using hipdnn_test_sdk::utilities::claimScratchDirectory;
using hipdnn_test_sdk::utilities::ScopedDirectory;

constexpr const char* SCRATCH_LABEL = "pointwisekpack";

DescriptorId id(uint8_t seed)
{
    DescriptorId value{};
    value.fill(seed);
    return value;
}

/// What the pointwise pack's own pointwiseKernelSignature() declares: three device
/// pointers. A descriptor built here has to agree with it or the dispatch is refused
/// before the archive is ever opened, which would mask the failure each case is after.
const std::vector<KernelArgument>& pointwiseSignature()
{
    static const KernelArgument s_buffer{
        "global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    static const std::vector<KernelArgument> s_signature{s_buffer, s_buffer, s_buffer};
    return s_signature;
}

/// A KernelDefinition whose code comes from a kpack archive at
/// `originDirectory / library`. Metadata carries exactly what the pointwise handler
/// reads, so the only thing that differs from the embedded-source path is the source.
///
/// `treeRoot` is the containment boundary the loader would have stamped. Passed
/// separately from originDirectory because they differ for a nested descriptor, which is
/// exactly the case whose archive lives at the arch root above it.
///
/// `sha256` defaults to empty for the cases that only read metadata -- workspace sizing
/// reaches no archive, so there are no bytes for a digest to describe. A case that
/// prepares a dispatch must pass the descriptor's own digest, which the loader checks.
KernelDefinition makeKpackKernel(const std::filesystem::path& originDirectory,
                                 const std::filesystem::path& treeRoot,
                                 const std::string& library,
                                 const std::string& tocKey,
                                 const std::string& symbol,
                                 int64_t blockSize,
                                 uint8_t seed,
                                 const std::string& sha256 = {})
{
    KernelDefinition kernel;
    kernel.kernelId = id(seed);
    kernel.packId = id(static_cast<uint8_t>(seed + 1));
    kernel.dispatchId = id(static_cast<uint8_t>(seed + 2));
    kernel.name = "pointwise_add_f32_kpack";
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = library;
    kernel.source.tocKey = tocKey;
    kernel.source.symbol = symbol;
    kernel.source.sha256 = sha256;
    kernel.source.signature = pointwiseSignature();
    kernel.originDirectory = originDirectory;
    kernel.treeRoot = treeRoot;
    kernel.metadata = {{std::string(BLOCK_SIZE_FIELD), blockSize},
                       {std::string(DTYPE_FIELD), std::string("FLOAT")}};
    return kernel;
}

// ---------------------------------------------------------------------------
// The workspace seam, unchanged
// ---------------------------------------------------------------------------

TEST(TestPointwiseKpackDispatch, QueriesWorkspaceForAKpackKernel)
{
    const GraphFixture fixture(buildPointwiseGraph(), testDeviceProperties());
    const auto bound = matchesGraph(POINTWISE_ADD, fixture.context());
    ASSERT_TRUE(bound.has_value());

    const auto& handler = dispatchHandler(POINTWISE_ADD);

    // 256 is the pack's large-block kernel, the one that reports scratch; 64 is not.
    // Not named `small`: Windows' rpcndr.h defines that as a macro.
    const auto& tree = emptyDescriptorTree();
    const auto largeBlock
        = makeKpackKernel(tree, tree, "pack.kpack", "toc#0", "PointwiseAdd", 256, 0x40);
    const auto smallBlock
        = makeKpackKernel(tree, tree, "pack.kpack", "toc#0", "PointwiseAdd", 64, 0x50);

    // Metadata only, so this never reaches a loader and needs no device.
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, largeBlock), 1024U);
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, smallBlock), 0U);
}

// ---------------------------------------------------------------------------
// A kpack that cannot load costs only itself
// ---------------------------------------------------------------------------

/// Prepares without touching HIP at all.
///
/// The sibling cannot be an EMBEDDED_SOURCE or a second kpack kernel -- both need a
/// device, which would make the case below [GPU]. So the sibling is a test-local
/// handler: the *failing* half is the real pointwise handler on the real loader against
/// a real absent path, and the serving half only has to succeed.
class NoHipDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& /*kernel*/) const override
    {
        return std::make_unique<PreparedDispatch>();
    }

    void launch(const Handle& /*handle*/,
                const PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
    }
};

/// A fixed, device-less machine identity. The arch is testDeviceProperties()' gfx000,
/// which no kpack archive claims -- irrelevant here, because the archive this test names
/// does not exist and the failure is raised before any arch is consulted.
class FixedDeviceResolver : public IDeviceResolver<Handle>
{
public:
    DeviceId deviceId(const Handle& /*handle*/) const override
    {
        return 0;
    }

    const DeviceProperties& deviceProperties(DeviceId /*deviceId*/) const override
    {
        return _properties;
    }

private:
    DeviceProperties _properties = testDeviceProperties();
};

struct KpackSettings
{
    IngestorSettings ingestorSettings;
};

/// The minimum a GenericPlanBuilder asks of its context. The provider's real Context is
/// not used because it needs a live Container and handle; nothing below reads anything
/// the real one would have added.
class KpackContext
{
public:
    const KpackSettings& executionSettings() const
    {
        return _settings;
    }

    void setPlan(std::unique_ptr<hipdnn_plugin_sdk::IPlan<Handle>> plan)
    {
        _plan = std::move(plan);
    }

    bool hasPlan() const
    {
        return _plan != nullptr;
    }

private:
    KpackSettings _settings;
    std::unique_ptr<hipdnn_plugin_sdk::IPlan<Handle>> _plan;
};

using KpackPlanBuilder = GenericPlanBuilder<Handle, KpackSettings, KpackContext>;

constexpr const char* SIBLING_DISPATCH_SYMBOL = "hipkernel.pointwise.kpack_fallback_probe";

/// Two packs, not one. A KernelDefinition takes its dispatchId from its pack, so two
/// kernels reached through two different handlers cannot share a pack -- two
/// single-kernel packs over one graph express the same intent. The real graph_match
/// still runs, because the pointwise handler reads the tokens it binds and would
/// otherwise fail for the wrong reason.
DescriptorSet makeTwoPackSet(const std::filesystem::path& emptyDirectory)
{
    DescriptorSet set;
    set.engine.id = id(0x10);
    set.engine.name = "hipkernel:PointwiseKpackProbe";
    set.engine.metadataSchemaId = id(0x11);
    set.engine.graphMatchNativeSymbol = std::string(POINTWISE_ADD.graphMatcher);

    set.schema.id = id(0x11);
    set.schema.name = "pointwise kpack probe";
    set.schema.fields
        = {MetadataField{std::string(BLOCK_SIZE_FIELD), MetadataType::INT, std::nullopt},
           MetadataField{std::string(DTYPE_FIELD), MetadataType::STRING, std::nullopt}};

    DispatchDescriptor kpackDispatch;
    kpackDispatch.id = id(0x20);
    kpackDispatch.name = "the real pointwise dispatch";
    kpackDispatch.dispatchSymbol = std::string(POINTWISE_ADD.dispatch);

    DispatchDescriptor siblingDispatch;
    siblingDispatch.id = id(0x21);
    siblingDispatch.name = "a dispatch that needs no device";
    siblingDispatch.dispatchSymbol = SIBLING_DISPATCH_SYMBOL;

    set.dispatches = {kpackDispatch, siblingDispatch};

    KernelDescriptor failing;
    failing.id = id(0x30);
    failing.name = "pointwise_add_f32_kpack";
    failing.source.kind = KernelSourceKind::KPACK;
    // Relative, resolved against originDirectory, and naming nothing: the directory
    // exists so the failure is the archive's absence and not a missing parent.
    failing.source.library = "there-is-no-archive-here.kpack";
    failing.source.tocKey = "lib/libhip.so#0";
    failing.source.symbol = "PointwiseAdd";
    failing.source.signature = pointwiseSignature();
    failing.originDirectory = emptyDirectory;
    failing.metadata = {{std::string(BLOCK_SIZE_FIELD), int64_t{256}},
                        {std::string(DTYPE_FIELD), std::string("FLOAT")}};
    // Ranked first: the heuristic is absent, so rank() falls through to priority
    // descending, and the whole point is that the *front* candidate is the broken one.
    failing.priority = 100;

    KernelDescriptor sibling;
    sibling.id = id(0x31);
    sibling.name = "the kernel that still serves";
    sibling.source.kind = KernelSourceKind::EMBEDDED_SOURCE;
    sibling.source.sourceFile = "kernels/PointwiseAdd.cpp";
    sibling.source.entryPoint = "PointwiseAdd";
    sibling.metadata = {{std::string(BLOCK_SIZE_FIELD), int64_t{64}},
                        {std::string(DTYPE_FIELD), std::string("FLOAT")}};
    sibling.priority = 1;

    KernelDescriptorPack kpackPack;
    kpackPack.id = id(0x40);
    kpackPack.name = "the kpack pack";
    kpackPack.engineId = set.engine.id;
    kpackPack.dispatchId = kpackDispatch.id;
    kpackPack.kernels = {failing};

    KernelDescriptorPack siblingPack;
    siblingPack.id = id(0x41);
    siblingPack.name = "the pack that serves";
    siblingPack.engineId = set.engine.id;
    siblingPack.dispatchId = siblingDispatch.id;
    siblingPack.kernels = {sibling};

    set.packs = {kpackPack, siblingPack};
    return set;
}

TEST(TestPointwiseKpackDispatch, SurvivesAKpackWhoseArchiveIsAbsent)
{
    registerNativeIngestorSymbols();

    SymbolScope<Handle> scope;
    const NoHipDispatchHandler siblingHandler;
    scope.add(SIBLING_DISPATCH_SYMBOL, &siblingHandler);

    // The front-ranked candidate names an archive that is not there. Reported at
    // archive-open, before HIP is involved, so this whole path runs without a device.
    const ScopedDirectory emptyDirectory = claimScratchDirectory(SCRATCH_LABEL);

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);

    const auto set = makeTwoPackSet(emptyDirectory.path());
    const KernelIngestorStateManager<Handle> stateManager(set.schema,
                                                          set.matchers,
                                                          set.dispatches,
                                                          set.packs,
                                                          makeKernelHeuristic(set.heuristic),
                                                          set.engine.graphMatchNativeSymbol);

    const FixedDeviceResolver resolver;
    const KpackPlanBuilder builder(set.engine, stateManager, resolver);

    const GraphFixture fixture(buildPointwiseGraph(), testDeviceProperties());
    const auto bound = matchesGraph(POINTWISE_ADD, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the probe set relies on the real graph match binding tokens";

    const Handle handle;
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper noConfig(nullptr, 0);
    KpackContext context;

    builder.buildPlan(handle, fixture.context().graph, noConfig, context);

    // The sibling serves...
    EXPECT_TRUE(context.hasPlan());

    // ...and the kernel that could not is named, with the reason, rather than dropped
    // silently: a plan built from the sibling with no diagnostic would be
    // indistinguishable from the broken kernel never having been a candidate.
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, toString(id(0x30))));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "does not exist"));
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
