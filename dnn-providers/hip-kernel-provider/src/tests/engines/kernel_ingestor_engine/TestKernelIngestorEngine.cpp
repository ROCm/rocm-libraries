// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineDetailsWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlan.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "core/Container.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvFwdTestGraphs.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"

/**
 * @file TestKernelIngestorEngine.cpp
 * @brief Tests registerNativeIngestorSymbols(), makePointwiseAddEngine(), the computed
 *        execution plan serialization note and engineRevisions();
 *        GenericEngine itself is covered by the SDK's suite. The ingestor engine tests go
 *        through Container and EngineManager, since makePointwiseAddEngine() takes no
 *        injectable seams.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hip_kernel_provider::core::Container;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_plugin_sdk::ingestor::DescriptorSet;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_test_sdk::utilities::claimScratchDirectory;
using hipdnn_test_sdk::utilities::MockEngineConfig;
using hipdnn_test_sdk::utilities::ScopedDirectory;

namespace packs = hip_kernel_provider::kernel_ingestor_engine::testing;

constexpr const char* SCRATCH_LABEL = "ingestorengine";

GraphWrapper wrap(const flatbuffers::FlatBufferBuilder& builder)
{
    return GraphWrapper(builder.GetBufferPointer(), builder.GetSize());
}

// SymbolScope stand-ins: content-indifferent, and a pack's real functions are internal
// to their native file and unreachable from here.
std::optional<hipdnn_plugin_sdk::ingestor::BoundTokens>
    acceptAnyGraph(const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/)
{
    return hipdnn_plugin_sdk::ingestor::BoundTokens{};
}

double scoreNothing(const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                    const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
{
    return 0.0;
}

/// Keyed the way getMaxWorkspaceSize()/initializeExecutionContext() look it up.
void stubAsThisEnginesConfig(MockEngineConfig& config)
{
    EXPECT_CALL(config, isValid()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(config, engineId())
        .WillRepeatedly(::testing::Return(
            hipdnn_data_sdk::utilities::engineNameToId(POINTWISE_ADD.engineName)));
}

// registerNativeIngestorSymbols(): idempotent across repeated calls

TEST(TestKernelIngestorEngine, RegisterNativeIngestorSymbolsIsIdempotentAcrossRepeatedCalls)
{
    // once_flag-guarded; Container's constructor calls this on every Container built.
    EXPECT_NO_THROW(registerNativeIngestorSymbols());
    EXPECT_NO_THROW(registerNativeIngestorSymbols());
    EXPECT_NO_THROW(registerNativeIngestorSymbols());
}

TEST(TestKernelIngestorEngine, AFailedPackUnregistersItsOwnSymbolsAndLeavesOthersAlone)
{
    using hipdnn_plugin_sdk::ingestor::GraphMatchRegistry;
    using hipdnn_plugin_sdk::ingestor::ScoreRegistry;
    using hipdnn_plugin_sdk::ingestor::SymbolScope;

    // A neighbour pack's symbol, committed before the failing pack runs.
    const std::string neighbourSymbol = "test.neighbour.graph_match";
    SymbolScope<Handle> neighbour;
    neighbour.add(neighbourSymbol, &acceptAnyGraph);
    neighbour.commit();

    // Occupies the symbol the failing pack tries second, forcing a partial registration.
    const std::string contendedSymbol = "test.contended.score";
    SymbolScope<Handle> squatter;
    squatter.add(contendedSymbol, &scoreNothing);
    squatter.commit();

    const std::string firstSymbol = "test.failing.graph_match";
    {
        SymbolScope<Handle> failing;
        failing.add(firstSymbol, &acceptAnyGraph);
        EXPECT_THROW(failing.add(contendedSymbol, &scoreNothing), std::runtime_error);
    }

    EXPECT_THROW(GraphMatchRegistry::resolve(firstSymbol), std::runtime_error);
    // ...while the neighbour's survives: one pack failing must not affect others.
    EXPECT_NO_THROW(GraphMatchRegistry::resolve(neighbourSymbol));
    EXPECT_NO_THROW(ScoreRegistry::resolve(contendedSymbol));

    GraphMatchRegistry::unregisterSymbol(neighbourSymbol);
    ScoreRegistry::unregisterSymbol(contendedSymbol);
}

TEST(TestKernelIngestorEngine, ACommittedScopeKeepsItsSymbols)
{
    using hipdnn_plugin_sdk::ingestor::GraphMatchRegistry;
    using hipdnn_plugin_sdk::ingestor::SymbolScope;

    const std::string symbol = "test.committed.graph_match";
    {
        SymbolScope<Handle> scope;
        scope.add(symbol, &acceptAnyGraph);
        scope.commit();
    }

    EXPECT_NO_THROW(GraphMatchRegistry::resolve(symbol));

    GraphMatchRegistry::unregisterSymbol(symbol);
}

// makePointwiseAddEngine(): a working GenericEngine, reached through Container

TEST(TestKernelIngestorEngine, MakePointwiseAddEngineIsReachableWithTheDescriptorEngineId)
{
    Container container;
    const auto& engineManager = container.getEngineManager();

    const auto allEngineIds = engineManager.getAllEngineIds();
    EXPECT_NE(std::find(allEngineIds.begin(),
                        allEngineIds.end(),
                        hipdnn_data_sdk::utilities::engineNameToId(POINTWISE_ADD.engineName)),
              allEngineIds.end());
}

TEST(TestKernelIngestorEngine, IsApplicableAcceptsAGraphThisPacksMatchersAccept)
{
    SKIP_IF_NO_DEVICES();

    Container container;
    auto& engineManager = container.getEngineManager();
    Handle handle;

    const auto graph = buildPointwiseGraph();
    const auto applicable = engineManager.getApplicableEngineIds(handle, wrap(graph));

    EXPECT_NE(std::find(applicable.begin(),
                        applicable.end(),
                        hipdnn_data_sdk::utilities::engineNameToId(POINTWISE_ADD.engineName)),
              applicable.end());
}

TEST(TestKernelIngestorEngine, GetEngineDetailsReportsTheBlockSizeKnob)
{
    SKIP_IF_NO_DEVICES();

    Container container;
    auto& engineManager = container.getEngineManager();
    Handle handle;

    const auto graph = buildPointwiseGraph();
    hipdnnPluginConstData_t details{};
    engineManager.getEngineDetails(
        handle,
        wrap(graph),
        hipdnn_data_sdk::utilities::engineNameToId(POINTWISE_ADD.engineName),
        details);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineDetailsWrapper wrapper(details.ptr,
                                                                                     details.size);
    // block_size plus the benchmarking knob every descriptor-backed engine advertises
    // out-of-band; looked up by name, since that knob is prepended.
    ASSERT_EQ(wrapper.knobCount(), 2U);
    EXPECT_EQ(wrapper.getKnobByName("block_size").knobId(), "block_size");
    EXPECT_EQ(wrapper.getKnobByName(hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME).knobId(),
              hipdnn_plugin_sdk::BENCHMARKING_KNOB_NAME);
}

TEST(TestKernelIngestorEngine, GetMaxWorkspaceSizeReportsTheLargerBlocksRequirement)
{
    SKIP_IF_NO_DEVICES();

    Container container;
    const auto& engineManager = container.getEngineManager();
    const Handle handle;

    const auto graph = buildPointwiseGraph();
    MockEngineConfig engineConfig;
    stubAsThisEnginesConfig(engineConfig);

    // Two surviving FLOAT kernels report 0 and 1024 bytes; answer is a max across both.
    const auto workspaceSize = engineManager.getMaxWorkspaceSize(handle, wrap(graph), engineConfig);
    EXPECT_EQ(workspaceSize, 1024U);
}

TEST(TestKernelIngestorEngine, InitializeExecutionContextBuildsAPlanForTheTopRankedKernel)
{
    // Compiles the selected kernel through hiprtc, so unlike the tests above needs a device.
    SKIP_IF_NO_DEVICES();

    Container container;
    const auto& engineManager = container.getEngineManager();
    const Handle handle;

    const auto graph = buildPointwiseGraph();
    MockEngineConfig engineConfig;
    stubAsThisEnginesConfig(engineConfig);

    Context context;
    ASSERT_NO_THROW(
        engineManager.initializeExecutionContext(handle, wrap(graph), engineConfig, context));
    ASSERT_TRUE(context.hasValidPlan());

    // pointwiseAddScore ranks on block size; both FLOAT kernels admitted, 256 wins.
    const auto& plan
        = dynamic_cast<const hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>&>(context.plan());
    EXPECT_EQ(plan.kernel().getIntMetadata(std::string(BLOCK_SIZE_FIELD)), 256);
}

// ---------------------------------------------------------------------------
// Three packs under one engine, end to end
// ---------------------------------------------------------------------------

TEST(TestKernelIngestorEngine, ServesAllItsPacksOperationsUnderOneEngineId)
{
    // Matchers decline outright with no device resolved, so an accept is only
    // meaningful where there is one.
    SKIP_IF_NO_DEVICES();

    Container container;
    auto& engineManager = container.getEngineManager();
    Handle handle;

    // The whole point of the multi-pack topology: one engine id answers for every
    // operation, reached through a shared graph matcher and three different kernels.
    const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(POINTWISE_ADD.engineName);

    for(const auto operation : {hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD,
                                hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::MUL,
                                hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SUB})
    {
        const auto graph = buildPointwiseGraph(operation);
        const auto applicable = engineManager.getApplicableEngineIds(handle, wrap(graph));

        EXPECT_NE(std::find(applicable.begin(), applicable.end(), engineId), applicable.end())
            << "engine did not claim operation " << static_cast<int>(operation);
    }
}

TEST(TestKernelIngestorEngine, DeclinesAGraphNoPackOfItsClaims)
{
    // Matchers decline outright with no device resolved, so a decline here would be
    // vacuous rather than proof the operation matchers refused DIV.
    SKIP_IF_NO_DEVICES();

    Container container;
    auto& engineManager = container.getEngineManager();
    Handle handle;

    // DIV passes the shared shape matcher, but every pack's operation matcher declines
    // it -- distinguishing "no pack claims this op" from "the matcher rejected the
    // shape" outright. Not SUB: that's now one of the three claimed operations.
    const auto graph
        = buildPointwiseGraph(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::DIV);
    const auto applicable = engineManager.getApplicableEngineIds(handle, wrap(graph));

    EXPECT_EQ(std::find(applicable.begin(),
                        applicable.end(),
                        hipdnn_data_sdk::utilities::engineNameToId(POINTWISE_ADD.engineName)),
              applicable.end());
}

// ---------------------------------------------------------------------------
// descriptorSearchDirectory(): which of the three sources answers
// ---------------------------------------------------------------------------

/// The env override is what every test and every run-from-build-dir depends on, so a real
/// directory there has to beat both the module-relative path and the configure-time one.
TEST(TestKernelIngestorEngine, PrefersHipdnnDescriptorDirOverEverything)
{
    const ScopedDirectory existing = claimScratchDirectory(SCRATCH_LABEL);
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter override(
        "HIPDNN_DESCRIPTOR_DIR", existing.path().string());

    EXPECT_EQ(descriptorSearchDirectory(), existing.path());
}

/// A stale override must be ignored, not obeyed: the install-tree CTestTestfile.cmake
/// bakes in this build's absolute staging path via ENVIRONMENT, which won't exist on
/// another machine -- without this guard the installed suite would silently load zero
/// descriptor sets.
TEST(TestKernelIngestorEngine, IgnoresAHipdnnDescriptorDirThatDoesNotExist)
{
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter stale(
        "HIPDNN_DESCRIPTOR_DIR", "/nowhere/in/particular");

    const auto resolved = descriptorSearchDirectory();

    EXPECT_NE(resolved, std::filesystem::path("/nowhere/in/particular"));
    EXPECT_TRUE(resolved.generic_string().find(HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR)
                != std::string::npos)
        << "resolved to " << resolved;
}

/// With the env unset, resolution falls through to step 2 or 3, both ending in the same
/// fixed suffix. Pinning that suffix catches a silent fallthrough to an empty path,
/// which would otherwise be indistinguishable from a real resolved directory.
TEST(TestKernelIngestorEngine, FallsBackToAModuleRelativeOrInstalledPath)
{
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter unset("HIPDNN_DESCRIPTOR_DIR",
                                                                            "");

    const auto resolved = descriptorSearchDirectory();

    ASSERT_FALSE(resolved.empty());
    EXPECT_TRUE(resolved.generic_string().find(HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR)
                != std::string::npos)
        << "resolved to " << resolved << ", which does not end in "
        << HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR;
}

/// Asserts the mechanism step 2 rests on: an address resolves to the module containing
/// it. Keyed on address rather than symbol name because every provider exports the same
/// plugin entry points, so a name lookup could answer for the wrong module.
TEST(TestKernelIngestorEngine, ResolvesAModuleDirectoryFromAnAddressWithinIt)
{
    const auto directory = hipdnn_data_sdk::utilities::getLoadedLibraryDirectoryForAddress(
        reinterpret_cast<const void*>(&descriptorSearchDirectory));

    std::error_code exists;
    EXPECT_TRUE(std::filesystem::is_directory(directory, exists)) << directory;
}

// ---------------------------------------------------------------------------
// descriptorSearchDirectories(): appending the runtime drop-in root
// ---------------------------------------------------------------------------

/// With no runtime dir set, the provider's own tree is the only root -- no phantom
/// second entry. HIPDNN_DESCRIPTOR_RUNTIME_DIR and HIPDNN_DESCRIPTOR_PATH may already be
/// set from an outer shell, so both are cleared here the same way
/// FallsBackToAModuleRelativeOrInstalledPath clears HIPDNN_DESCRIPTOR_DIR: an explicit
/// empty value, which the loader treats as absent. Every test below that counts roots
/// clears HIPDNN_DESCRIPTOR_PATH for the same reason: each of its entries is another root.
TEST(TestKernelIngestorEngine, ReturnsOnlyTheProviderTreeWhenRuntimeDirIsUnset)
{
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter unset(
        "HIPDNN_DESCRIPTOR_RUNTIME_DIR", "");
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter noSearchPath(
        "HIPDNN_DESCRIPTOR_PATH", "");

    const auto roots = descriptorSearchDirectories();

    ASSERT_EQ(roots.size(), 1U);
    EXPECT_EQ(roots.front(), descriptorSearchDirectory());
}

/// A real runtime dir is additive, not a replacement: the provider's own tree still
/// leads, the runtime dir lands second. Order matters to the loader's incumbent-wins
/// duplicate rule, so it's asserted position by position rather than as a set.
TEST(TestKernelIngestorEngine, AppendsHipdnnDescriptorRuntimeDirAfterTheProviderTree)
{
    const ScopedDirectory runtimeDir = claimScratchDirectory(SCRATCH_LABEL);
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter override(
        "HIPDNN_DESCRIPTOR_RUNTIME_DIR", runtimeDir.path().string());
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter noSearchPath(
        "HIPDNN_DESCRIPTOR_PATH", "");

    const auto roots = descriptorSearchDirectories();

    ASSERT_EQ(roots.size(), 2U);
    EXPECT_EQ(roots[0], descriptorSearchDirectory());
    EXPECT_EQ(roots[1], runtimeDir.path());
}

/// A stale runtime dir must not add a root at all: the loader treats a missing root as
/// "nothing to add", so a typo would otherwise silently vanish instead of failing loud.
TEST(TestKernelIngestorEngine, IgnoresAHipdnnDescriptorRuntimeDirThatDoesNotExist)
{
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter stale(
        "HIPDNN_DESCRIPTOR_RUNTIME_DIR", "/nowhere/in/particular");
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter noSearchPath(
        "HIPDNN_DESCRIPTOR_PATH", "");

    const auto roots = descriptorSearchDirectories();

    ASSERT_EQ(roots.size(), 1U);
    EXPECT_EQ(roots.front(), descriptorSearchDirectory());
}

// ---------------------------------------------------------------------------
// The execution plan serialization note
// ---------------------------------------------------------------------------

constexpr int32_t SERIALIZATION_NOTE
    = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION);
constexpr int32_t RUNTIME_COMPILATION_NOTE
    = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION);

constexpr const char* GFX1151_WMMA_ATTENTION_DISPATCH_SYMBOL
    = "hipkernel.gfx1151_wmma_attention.dispatch";

// A set with one pack for each entry of `packs`, and one kernel for each source kind in it.
// Each pack has its own dispatch, which names `dispatchSymbol`.
DescriptorSet setWithKernels(const std::vector<std::vector<KernelSourceKind>>& packs,
                             std::string_view dispatchSymbol)
{
    DescriptorSet set{};
    for(const auto& kinds : packs)
    {
        hipdnn_plugin_sdk::ingestor::DispatchDescriptor dispatch{};
        dispatch.id.back() = static_cast<uint8_t>(set.dispatches.size() + 1);
        dispatch.dispatchSymbol = std::string(dispatchSymbol);

        hipdnn_plugin_sdk::ingestor::KernelDescriptorPack pack{};
        pack.dispatchId = dispatch.id;
        for(const auto kind : kinds)
        {
            pack.kernels.emplace_back().source.kind = kind;
        }
        set.dispatches.push_back(std::move(dispatch));
        set.packs.push_back(std::move(pack));
    }
    return set;
}

TEST(TestKernelIngestorEngine, SupportsSerializationOnlyWhenEveryKernelPassesTheGate)
{
    EXPECT_TRUE(supportsExecutionPlanSerialization(setWithKernels(
        {{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK, KernelSourceKind::KPACK}},
        CONV_FWD.dispatch)));

    // Saving accepts only kpack kernels: embedded_source kernels have no recorded argument
    // signature, and their code bytes are not exposed.
    EXPECT_FALSE(supportsExecutionPlanSerialization(setWithKernels(
        {{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK, KernelSourceKind::EMBEDDED_SOURCE}},
        CONV_FWD.dispatch)));

    EXPECT_FALSE(supportsExecutionPlanSerialization(DescriptorSet{}));
    EXPECT_FALSE(supportsExecutionPlanSerialization(setWithKernels({{}, {}}, CONV_FWD.dispatch)));
}

// A handler that saves, and opts in to saving every launch of a multi-launch kernel or does not.
class SavingStubHandler : public packs::StubDispatchHandler
{
public:
    explicit SavingStubHandler(bool savesAllLaunches)
        : _savesAllLaunches(savesAllLaunches)
    {
    }

    bool supportsSaving() const override
    {
        return true;
    }

    bool supportsSavingAllLaunches() const override
    {
        return _savesAllLaunches;
    }

private:
    bool _savesAllLaunches;
};

// A set whose one kernel has two launches, each a kpack entry. `source` stays kpack as well, so a
// gate that read it instead of the launches would accept the set on that evidence alone.
DescriptorSet multiLaunchSet(std::string_view dispatchSymbol)
{
    DescriptorSet set = setWithKernels({{KernelSourceKind::KPACK}}, dispatchSymbol);
    auto& kernel = set.packs.front().kernels.front();
    kernel.sources["decode"].kind = KernelSourceKind::KPACK;
    kernel.sources["merge"].kind = KernelSourceKind::KPACK;
    return set;
}

TEST(TestKernelIngestorEngine, ReportsTheNoteForAMultiLaunchKernelOfAnOptedInHandler)
{
    using hipdnn_plugin_sdk::ingestor::SymbolScope;

    const std::string symbol = "hipkernel.engine_test.opted_in.dispatch";
    const SavingStubHandler handler(true);
    // Not committed: the symbol is unregistered again when the scope ends.
    SymbolScope<Handle> scope;
    scope.add(symbol, &handler);

    DescriptorSet set = multiLaunchSet(symbol);
    EXPECT_TRUE(supportsExecutionPlanSerialization(set));

    // The opt-in covers the saving of every launch, not the saving of a launch the source
    // kind gate refuses.
    set.packs.front().kernels.front().sources["merge"].kind = KernelSourceKind::EMBEDDED_SOURCE;
    EXPECT_FALSE(supportsExecutionPlanSerialization(set));
}

TEST(TestKernelIngestorEngine, NoNoteForAMultiLaunchKernelOfAHandlerThatDoesNotOptIn)
{
    using hipdnn_plugin_sdk::ingestor::SymbolScope;

    const std::string symbol = "hipkernel.engine_test.saves_one_launch.dispatch";
    const SavingStubHandler handler(false);
    SymbolScope<Handle> scope;
    scope.add(symbol, &handler);

    // The same handler saves a kernel with one launch.
    ASSERT_TRUE(
        supportsExecutionPlanSerialization(setWithKernels({{KernelSourceKind::KPACK}}, symbol)));
    EXPECT_FALSE(supportsExecutionPlanSerialization(multiLaunchSet(symbol)));
}

TEST(TestKernelIngestorEngine, NoNoteWhenAHandlerCannotSave)
{
    using hipdnn_plugin_sdk::ingestor::DispatchRegistry;
    using hipdnn_plugin_sdk::ingestor::SymbolScope;

    const std::string symbol = "hipkernel.engine_test.no_save.dispatch";
    const packs::StubDispatchHandler handler;
    // Not committed: the symbol is unregistered again when the scope ends.
    SymbolScope<Handle> scope;
    scope.add(symbol, &handler);

    EXPECT_FALSE(
        supportsExecutionPlanSerialization(setWithKernels({{KernelSourceKind::KPACK}}, symbol)));

    DescriptorSet oneHandlerCannotSave
        = setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch);
    oneHandlerCannotSave.dispatches.back().dispatchSymbol = symbol;
    EXPECT_FALSE(supportsExecutionPlanSerialization(oneHandlerCannotSave));

    registerNativeIngestorSymbols();
    ASSERT_NE(DispatchRegistry<Handle>::tryResolve(GFX1151_WMMA_ATTENTION_DISPATCH_SYMBOL),
              nullptr);
    EXPECT_FALSE(supportsExecutionPlanSerialization(
        setWithKernels({{KernelSourceKind::KPACK}}, GFX1151_WMMA_ATTENTION_DISPATCH_SYMBOL)));
}

TEST(TestKernelIngestorEngine, NoNoteWithoutAResolvableDispatch)
{
    using hipdnn_plugin_sdk::ingestor::DispatchRegistry;

    DescriptorSet missingDispatch
        = setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch);
    missingDispatch.dispatches.pop_back();
    EXPECT_FALSE(supportsExecutionPlanSerialization(missingDispatch));

    const std::string unregistered = "hipkernel.engine_test.unregistered.dispatch";
    ASSERT_EQ(DispatchRegistry<Handle>::tryResolve(unregistered), nullptr);
    EXPECT_FALSE(supportsExecutionPlanSerialization(
        setWithKernels({{KernelSourceKind::KPACK}}, unregistered)));
}

// A slotted set with one slot for each pack of `unslotted`: the packs sit under their slots, as
// the loader places them, and `packs` stays empty.
DescriptorSet slottedFrom(const DescriptorSet& unslotted)
{
    DescriptorSet slotted;
    slotted.dispatches = unslotted.dispatches;
    for(const auto& pack : unslotted.packs)
    {
        slotted.slots.emplace_back().packs.push_back(pack);
    }
    slotted.engine.behaviorNotes = {RUNTIME_COMPILATION_NOTE};
    return slotted;
}

TEST(TestKernelIngestorEngine, ReportsTheNoteForASlottedSetWhoseEverySlotSaves)
{
    const DescriptorSet slotted = slottedFrom(
        setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch));
    ASSERT_TRUE(slotted.packs.empty());

    EXPECT_TRUE(supportsExecutionPlanSerialization(slotted));
    EXPECT_EQ(withComputedBehaviorNotes(slotted).engine.behaviorNotes,
              (std::vector<int32_t>{RUNTIME_COMPILATION_NOTE, SERIALIZATION_NOTE}));
}

TEST(TestKernelIngestorEngine, NoNoteForASlottedSetWithOneSlotThatCannotSave)
{
    using hipdnn_plugin_sdk::ingestor::SymbolScope;

    const DescriptorSet unslotted
        = setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch);
    ASSERT_TRUE(supportsExecutionPlanSerialization(slottedFrom(unslotted)));

    // A kernel of the second slot that saving does not support.
    DescriptorSet embedded = unslotted;
    embedded.packs.back().kernels.front().source.kind = KernelSourceKind::EMBEDDED_SOURCE;
    EXPECT_FALSE(supportsExecutionPlanSerialization(slottedFrom(embedded)));

    // A second slot whose handler cannot save.
    const std::string symbol = "hipkernel.engine_test.slot_no_save.dispatch";
    const packs::StubDispatchHandler handler;
    SymbolScope<Handle> scope;
    scope.add(symbol, &handler);
    DescriptorSet unsaving = unslotted;
    unsaving.dispatches.back().dispatchSymbol = symbol;
    const DescriptorSet slottedUnsaving = slottedFrom(unsaving);
    EXPECT_FALSE(supportsExecutionPlanSerialization(slottedUnsaving));
    EXPECT_EQ(withComputedBehaviorNotes(slottedUnsaving).engine.behaviorNotes,
              std::vector<int32_t>{RUNTIME_COMPILATION_NOTE});

    // A slot whose kernel has several launches under a handler that does not opt in.
    const std::string multiSymbol = "hipkernel.engine_test.slot_one_launch.dispatch";
    const SavingStubHandler savesOneLaunch(false);
    scope.add(multiSymbol, &savesOneLaunch);
    const DescriptorSet multi = multiLaunchSet(multiSymbol);
    EXPECT_FALSE(supportsExecutionPlanSerialization(slottedFrom(multi)));
}

TEST(TestKernelIngestorEngine, WithComputedBehaviorNotesAddsTheNoteOnce)
{
    DescriptorSet saveable
        = setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch);
    saveable.engine.behaviorNotes = {RUNTIME_COMPILATION_NOTE};

    const std::vector<int32_t> expected{RUNTIME_COMPILATION_NOTE, SERIALIZATION_NOTE};
    const DescriptorSet once = withComputedBehaviorNotes(saveable);
    EXPECT_EQ(once.engine.behaviorNotes, expected);
    EXPECT_EQ(withComputedBehaviorNotes(once).engine.behaviorNotes, expected);

    DescriptorSet mixed = setWithKernels(
        {{KernelSourceKind::KPACK}, {KernelSourceKind::EMBEDDED_SOURCE}}, CONV_FWD.dispatch);
    mixed.engine.behaviorNotes = {RUNTIME_COMPILATION_NOTE};
    EXPECT_EQ(withComputedBehaviorNotes(mixed).engine.behaviorNotes,
              std::vector<int32_t>{RUNTIME_COMPILATION_NOTE});
}

// `set` with every launch of every kernel, its slots' included, recorded by a code-object digest
// as the packager records a kpack entry.
DescriptorSet withRecordedCodeObjects(DescriptorSet set)
{
    using hipdnn_plugin_sdk::ingestor::KernelDescriptorPack;
    const auto record = [](std::vector<KernelDescriptorPack>& packs) {
        for(auto& pack : packs)
        {
            for(auto& kernel : pack.kernels)
            {
                kernel.source.sha256 = std::string(64, 'a');
                for(auto& launch : kernel.sources)
                {
                    launch.second.sha256 = std::string(64, 'b');
                }
            }
        }
    };
    record(set.packs);
    for(auto& slot : set.slots)
    {
        record(slot.packs);
    }
    return set;
}

void expectDescriptorRevisions(const DescriptorSet& set)
{
    const auto revisions = engineRevisions(set);
    ASSERT_TRUE(revisions.has_value());
    EXPECT_EQ(revisions->selector, hipdnn_plugin_sdk::ingestor::engineSelectorRevision(set));
    EXPECT_EQ(revisions->codegen, hipdnn_plugin_sdk::ingestor::engineCodegenRevision(set));
}

TEST(TestKernelIngestorEngine, EngineRevisionsAreTheDescriptorRevisionsWhenEveryLaunchIsRecorded)
{
    const DescriptorSet unslotted
        = setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch);
    {
        SCOPED_TRACE("unslotted");
        expectDescriptorRevisions(withRecordedCodeObjects(unslotted));
    }
    {
        SCOPED_TRACE("slotted");
        expectDescriptorRevisions(withRecordedCodeObjects(slottedFrom(unslotted)));
    }
    {
        SCOPED_TRACE("multi-launch");
        expectDescriptorRevisions(withRecordedCodeObjects(multiLaunchSet(CONV_FWD.dispatch)));
    }
}

TEST(TestKernelIngestorEngine, NoEngineRevisionsWhenSomeLaunchIsNotARecordedCodeObject)
{
    // Compiled at plan-build time: neither digest sees its source or the runtime compiler.
    const DescriptorSet mixed = withRecordedCodeObjects(setWithKernels(
        {{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK, KernelSourceKind::EMBEDDED_SOURCE}},
        CONV_FWD.dispatch));
    EXPECT_FALSE(engineRevisions(mixed).has_value());

    // A kpack entry without its digest: engineCodegenRevision would hash an empty string.
    DescriptorSet undigested = withRecordedCodeObjects(
        setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch));
    undigested.packs.back().kernels.front().source.sha256.clear();
    EXPECT_FALSE(engineRevisions(undigested).has_value());

    // One slot's kernel.
    DescriptorSet embedded
        = setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch);
    embedded.packs.back().kernels.front().source.kind = KernelSourceKind::EMBEDDED_SOURCE;
    EXPECT_FALSE(engineRevisions(withRecordedCodeObjects(slottedFrom(embedded))).has_value());

    // One launch of a multi-launch kernel; its unused `source` stays a recorded kpack entry, so
    // a check that read `source` instead of the launches would accept the set.
    DescriptorSet multi = multiLaunchSet(CONV_FWD.dispatch);
    multi.packs.front().kernels.front().sources["merge"].kind = KernelSourceKind::EMBEDDED_SOURCE;
    EXPECT_FALSE(engineRevisions(withRecordedCodeObjects(multi)).has_value());
}

TEST(TestKernelIngestorEngine, NoEngineRevisionsWhenTheSelectorCannotBeDigested)
{
    DescriptorSet set
        = withRecordedCodeObjects(setWithKernels({{KernelSourceKind::KPACK}}, CONV_FWD.dispatch));
    // An adapter with no selector code, which engineSelectorRevision throws on.
    set.heuristic.emplace().adapter = static_cast<hipdnn_plugin_sdk::ingestor::UhdAdapter>(99);
    EXPECT_FALSE(engineRevisions(set).has_value());
}

TEST(TestKernelIngestorEngine, EngineRevisionsTrackMissingArtifactsAndDeclineUnidentifiedOnes)
{
    DescriptorSet unhashed
        = withRecordedCodeObjects(setWithKernels({{KernelSourceKind::KPACK}}, CONV_FWD.dispatch));
    auto& ranker = unhashed.heuristic.emplace();
    ranker.adapter = hipdnn_plugin_sdk::ingestor::UhdAdapter::TREE_DATA;
    ranker.modelArtifactPath = "/nonexistent/hipdnn_test_missing_model.bin";
    EXPECT_FALSE(engineRevisions(unhashed).has_value());

    DescriptorSet awaiting = unhashed;
    awaiting.heuristic->modelHash = std::string(64, 'a');
    const auto awaitingRev = engineRevisions(awaiting);
    ASSERT_TRUE(awaitingRev.has_value());
    EXPECT_NE(awaitingRev->selector, hipdnn_plugin_sdk::ingestor::engineSelectorRevision(awaiting));
}

TEST(TestKernelIngestorEngine,
     EngineRevisionsAppendFeatureSemanticsForTopOrSlotRankersAndCanonicalizeAwaitingIds)
{
    const std::string expectedFsrSuffix
        = ";fsr=" + std::to_string(hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION);

    // Top-level fallback ranker with featuresSignature.
    {
        DescriptorSet topFallback = withRecordedCodeObjects(
            setWithKernels({{KernelSourceKind::KPACK}}, CONV_FWD.dispatch));
        auto& ranker = topFallback.heuristic.emplace();
        ranker.adapter = hipdnn_plugin_sdk::ingestor::UhdAdapter::LINEAR_DATA;
        ranker.featuresSignature = {nlohmann::json("sig_v2")};
        const auto rev = engineRevisions(topFallback);
        ASSERT_TRUE(rev.has_value());
        EXPECT_EQ(rev->selector,
                  hipdnn_plugin_sdk::ingestor::engineSelectorRevision(topFallback)
                      + expectedFsrSuffix);
    }

    // Top-level metric-keyed ranker with featuresSignature.
    {
        DescriptorSet topMetric = withRecordedCodeObjects(
            setWithKernels({{KernelSourceKind::KPACK}}, CONV_FWD.dispatch));
        hipdnn_plugin_sdk::ingestor::HeuristicDescriptor ranker;
        ranker.adapter = hipdnn_plugin_sdk::ingestor::UhdAdapter::LINEAR_DATA;
        ranker.featuresSignature = {nlohmann::json("sig_v2")};
        topMetric.heuristicsByMetric["tflops"]["gfx942"] = ranker;
        const auto rev = engineRevisions(topMetric);
        ASSERT_TRUE(rev.has_value());
        EXPECT_EQ(rev->selector,
                  hipdnn_plugin_sdk::ingestor::engineSelectorRevision(topMetric)
                      + expectedFsrSuffix);
    }

    // Slot-level ranker with featuresSignature.
    {
        DescriptorSet slotted = withRecordedCodeObjects(slottedFrom(setWithKernels(
            {{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch)));
        ASSERT_FALSE(slotted.slots.empty());
        hipdnn_plugin_sdk::ingestor::HeuristicDescriptor slotRanker;
        slotRanker.adapter = hipdnn_plugin_sdk::ingestor::UhdAdapter::LINEAR_DATA;
        slotRanker.featuresSignature = {nlohmann::json("slot_sig_v2")};
        slotted.slots.front().heuristicsByMetric["tflops"]["gfx942"] = slotRanker;
        const auto rev = engineRevisions(slotted);
        ASSERT_TRUE(rev.has_value());
        EXPECT_EQ(rev->selector,
                  hipdnn_plugin_sdk::ingestor::engineSelectorRevision(slotted) + expectedFsrSuffix);
    }

    // Duplicate and reordered missing-artifact rankers produce identical ";awaiting=" suffixes.
    const auto makeMissingRanker = [](uint8_t tag) {
        hipdnn_plugin_sdk::ingestor::HeuristicDescriptor r;
        r.id.fill(tag);
        r.adapter = hipdnn_plugin_sdk::ingestor::UhdAdapter::TREE_DATA;
        r.modelArtifactPath = "/nonexistent/hipdnn_test_missing_model.bin";
        r.modelHash = std::string(64, static_cast<char>('a' + (tag % 6)));
        return r;
    };
    DescriptorSet orderA = withRecordedCodeObjects(slottedFrom(
        setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch)));
    orderA.heuristicsByMetric["tflops"]["gfx942"] = makeMissingRanker(2);
    orderA.heuristicsByMetric["latency"]["gfx942"] = makeMissingRanker(1);
    orderA.slots.front().heuristic = makeMissingRanker(2);

    DescriptorSet orderB = withRecordedCodeObjects(slottedFrom(
        setWithKernels({{KernelSourceKind::KPACK}, {KernelSourceKind::KPACK}}, CONV_FWD.dispatch)));
    orderB.heuristicsByMetric["tflops"]["gfx90a"] = makeMissingRanker(1);
    orderB.slots.front().heuristic = makeMissingRanker(2);

    const auto revA = engineRevisions(orderA);
    const auto revB = engineRevisions(orderB);
    ASSERT_TRUE(revA.has_value());
    ASSERT_TRUE(revB.has_value());
    const auto awaitingPosA = revA->selector.find(";awaiting=");
    const auto awaitingPosB = revB->selector.find(";awaiting=");
    ASSERT_NE(awaitingPosA, std::string::npos);
    ASSERT_NE(awaitingPosB, std::string::npos);
    EXPECT_EQ(revA->selector.substr(awaitingPosA), revB->selector.substr(awaitingPosB));
}

TEST(TestKernelIngestorEngine, ReportsTheSerializationNoteOnlyOnSaveableEngines)
{
    // getDetails reads the knob values from the device.
    SKIP_IF_NO_DEVICES();

    ASSERT_TRUE(supportsExecutionPlanSerialization(loadedSet(CONV_FWD.engineName)));
    ASSERT_FALSE(supportsExecutionPlanSerialization(loadedSet(POINTWISE_ADD.engineName)));

    Handle handle;

    const auto notesOf = [&handle](Container& container,
                                   std::string_view engineName,
                                   const flatbuffers::FlatBufferBuilder& graph) {
        hipdnnPluginConstData_t details{};
        container.getEngineManager().getEngineDetails(
            handle,
            wrap(graph),
            hipdnn_data_sdk::utilities::engineNameToId(std::string(engineName)),
            details);
        return hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineDetailsWrapper(details.ptr,
                                                                                  details.size)
            .behaviorNotes();
    };
    const auto expectTheNoteOnlyOnConvFwd = [&notesOf](Container& container) {
        const auto convFwdNotes = notesOf(container, CONV_FWD.engineName, buildConvFwdGraph());
        EXPECT_EQ(std::count(convFwdNotes.begin(), convFwdNotes.end(), SERIALIZATION_NOTE), 1);

        const auto pointwiseNotes
            = notesOf(container, POINTWISE_ADD.engineName, buildPointwiseGraph());
        EXPECT_EQ(std::count(pointwiseNotes.begin(), pointwiseNotes.end(), SERIALIZATION_NOTE), 0);
    };

    // Every Container reads the shared state discovery built, the first and a later one
    // alike. Both must report the note.
    rediscoverSharedStatesForTesting();
    {
        SCOPED_TRACE("first Container");
        Container container;
        ASSERT_NE(discoveredSharedState(loadedSet(CONV_FWD.engineName).engine.id), nullptr);
        expectTheNoteOnlyOnConvFwd(container);
    }
    {
        SCOPED_TRACE("later Container");
        Container container;
        expectTheNoteOnlyOnConvFwd(container);
    }
}

// The SDK defaults return nullopt and nullptr without throwing, so only a throw is
// evidence of an override. A handler's own save down-casts the prepared dispatch, which
// rejects a foreign one with std::bad_cast; its own restore runs the shared restore checks,
// which refuse an empty saved plan with HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE. Both reject
// before any GPU work. The registry has no enumeration, so the handlers come from the
// discovered sets and from one dispatch symbol for each pack.
TEST(TestKernelIngestorEngine, EveryHandlerReportsSupportsSavingExactlyWhenItSavesAndRestores)
{
    using hipdnn_plugin_sdk::HipdnnPluginException;
    using hipdnn_plugin_sdk::ingestor::DispatchRegistry;
    using hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler;
    using hipdnn_plugin_sdk::ingestor::PreparedDispatch;
    using hipdnn_plugin_sdk::ingestor::SavedKernelCode;
    using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;

    const std::vector<std::string_view> packDispatchSymbols{
        "hipkernel.pointwise.dispatch",
        "hipkernel.standalone_pointwise.dispatch.v1",
        "hipkernel.gfx1250_sdpa_split_kv.dispatch",
        "hipkernel.gfx1250_sdpa_grouped_bwd.dispatch",
        "hipkernel.gfx1250_bwd_pitch_copy.dispatch",
        "hipkernel.batchnorm_inference_pointwise.dispatch",
        // The HIP MLOps engines, one pack table row each.
        "hipkernel.prelu.dispatch",
        "hipkernel.resample_fwd.dispatch",
        "hipkernel.resample_bwd.dispatch",
        "hipkernel.layernorm_fwd.dispatch",
        "hipkernel.layernorm_bwd.dispatch",
        "hipkernel.rms_norm_fwd.dispatch",
        "hipkernel.rms_norm_bwd.dispatch",
        "hipkernel.batchnorm_inference.dispatch",
        "hipkernel.batchnorm_training.dispatch",
        "hipkernel.batchnorm_backward.dispatch",
        "hipkernel.conv_fwd.dispatch",
        "hipkernel.gfx950_conv_dgrad_aot.dispatch",
        "hipkernel.gfx1250_conv_dgrad_aot.dispatch",
        "hipkernel.gfx942_attention_unified3d.dispatch",
        "hipkernel.standalone_pointwise.dispatch.v2",

#ifdef HIPDNN_ENGINE_FLYDSL
        // FlyDSL's packs, compiled in whenever the production root has FlyDSL content.
        "hipkernel.flydsl_rmsnorm.dispatch",
        "hipkernel.flydsl_rmsnorm_bwd.dispatch",
        "hipkernel.flydsl_sdpa_rdna.dispatch",
        "hipkernel.flydsl_sdpa_rdna_decode.dispatch",
        "hipkernel.flydsl_sdpa_aiw.dispatch",
        "hipkernel.flydsl_sdpa_cdna.dispatch",
        "hipkernel.flydsl_sdpa_cdna_dualwave.dispatch",
        "hipkernel.flydsl_sdpa_cdna_decode.dispatch",
        "hipkernel.flydsl_sdpa_gfx1250.dispatch",
        "hipkernel.flydsl_sdpa_gfx1250_prefill.dispatch",
        "hipkernel.flydsl_sdpa_dropout_mask.dispatch",
        "hipkernel.flydsl_sdpa_head_pad.dispatch",
        "hipkernel.flydsl_sdpa_bwd_merged.dispatch",
        // The split engine is one pack with a handler per slot: the first slot stands for
        // the pack above, the others are probed beside it.
        "hipkernel.flydsl_sdpa_bwd_split.prep.dispatch",
#endif
        "hipkernel.gfx950_attention_dense.dispatch",
        "hipkernel.gfx950_attention_unified_2d.dispatch",
        "hipkernel.gfx950_attention_unified_3d.dispatch",
        "hipkernel.gfx942_attention_unified_2d.dispatch",
        "hipkernel.gfx950_conv_fwd_aot.dispatch",
        "hipkernel.gfx942_attention_dense.dispatch",
        "hipkernel.gfx1151_wmma_attention.dispatch",
        "hipkernel.gfx1151_wmma_attention_decode.dispatch",
        "hipkernel.attention_general_bwd.main_dispatch",
    };
    // Standalone pointwise retains the v1 handler for saved plans.
    EXPECT_EQ(packDispatchSymbols.size(), ingestorPacks().size() + 1)
        << "add the dispatch symbol of each new pack to this list";
    const std::vector<std::string_view> additionalDispatchSymbols{
#ifdef HIPDNN_ENGINE_FLYDSL
        "hipkernel.flydsl_sdpa_bwd_split.dkdv.dispatch",
        "hipkernel.flydsl_sdpa_bwd_split.dq.dispatch",
        "hipkernel.flydsl_sdpa_bwd_split.dq_reduce.dispatch",
        "hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch",
        "hipkernel.flydsl_sdpa_bwd_split.dkdv_u2.dispatch",
        "hipkernel.flydsl_sdpa_bwd_split.dq_u2.dispatch",
        "hipkernel.flydsl_sdpa_bwd_direct.dkdv.dispatch",
        "hipkernel.flydsl_sdpa_bwd_direct.dq.dispatch",
        "hipkernel.flydsl_sdpa_bwd_decode.dispatch",
#endif
    };

    // Each handler once, with the first symbol that resolved to it.
    std::map<const IKernelDispatchHandler<Handle>*, std::string> handlers;
    for(const auto& set : discoverDescriptorSets())
    {
        const auto collect = [&](const auto& packs) {
            for(const auto& pack : packs)
            {
                const auto dispatch = std::find_if(
                    set.dispatches.begin(), set.dispatches.end(), [&pack](const auto& entry) {
                        return entry.id == pack.dispatchId;
                    });
                ASSERT_NE(dispatch, set.dispatches.end()) << set.engine.name << ": " << pack.name;
                const auto* handler = DispatchRegistry<Handle>::resolve(dispatch->dispatchSymbol);
                ASSERT_NE(handler, nullptr) << dispatch->dispatchSymbol;
                handlers.emplace(handler, dispatch->dispatchSymbol);
            }
        };
        ASSERT_NO_FATAL_FAILURE(collect(set.packs));
        for(const auto& slot : set.slots)
        {
            ASSERT_NO_FATAL_FAILURE(collect(slot.packs));
        }
    }
    registerNativeIngestorSymbols();
    for(const auto* symbols : {&packDispatchSymbols, &additionalDispatchSymbols})
    {
        for(const auto symbol : *symbols)
        {
            const auto* handler = DispatchRegistry<Handle>::tryResolve(std::string(symbol));
            ASSERT_NE(handler, nullptr) << symbol;
            handlers.emplace(handler, std::string(symbol));
        }
    }

    size_t saving = 0;
    size_t notSaving = 0;
    for(const auto& [handler, symbol] : handlers)
    {
        bool saves = false;
        try
        {
            const PreparedDispatch foreign{};
            static_cast<void>(handler->saveLaunchInputs(foreign));
        }
        catch(const std::bad_cast&)
        {
            saves = true;
        }

        bool restores = false;
        try
        {
            static_cast<void>(handler->restoreLaunch(SavedLaunchInputs{}, SavedKernelCode{}, 0));
        }
        catch(const HipdnnPluginException& refusal)
        {
            EXPECT_EQ(refusal.getStatus(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE)
                << symbol << ": " << refusal.getMessage();
            restores = true;
        }

        EXPECT_EQ(saves, restores) << symbol << ": saves " << saves << ", restores " << restores;
        EXPECT_EQ(handler->supportsSaving(), saves && restores)
            << symbol << ": supportsSaving() disagrees with the save and restore overrides";

        // The same probe for the several-launch restore: the default returns nullptr without
        // throwing, and an override refuses an empty set of codes.
        bool restoresAllLaunches = false;
        try
        {
            static_cast<void>(handler->restoreLaunches(SavedLaunchInputs{}, {}, 0));
        }
        catch(const HipdnnPluginException& refusal)
        {
            EXPECT_EQ(refusal.getStatus(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE)
                << symbol << ": " << refusal.getMessage();
            restoresAllLaunches = true;
        }
        EXPECT_EQ(handler->supportsSavingAllLaunches(), restoresAllLaunches)
            << symbol
            << ": supportsSavingAllLaunches() disagrees with the restoreLaunches override";
        if(restoresAllLaunches)
        {
            EXPECT_TRUE(saves && restores) << symbol << ": restores several launches but not one";
        }
        if(saves && restores)
        {
            ++saving;
        }
        else
        {
            ++notSaving;
        }
    }
    EXPECT_GT(saving, 0U) << "no handler that saves was probed";
    EXPECT_GT(notSaving, 0U) << "no handler that cannot save was probed";
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
