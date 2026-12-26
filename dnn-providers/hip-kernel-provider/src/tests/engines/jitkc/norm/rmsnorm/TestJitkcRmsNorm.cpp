// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hip/hip_runtime_api.h>
#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/rmsnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/GpuGenericTargets.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlan.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <jitkc/jitkc.h>

#include "PackedKernelSource.hpp"
#include "TestDescriptorRoot.hpp"
#include "core/ApplicabilityManager.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "core/Settings.hpp"
#include "engines/jitkc/adapter/JitkcEnginePacks.hpp"
#include "engines/jitkc/adapter/JitkcFamilyPack.hpp"
#include "engines/jitkc/adapter/JitkcKernelCode.hpp"
#include "engines/jitkc/norm/JitkcNormEngines.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslRmsNormTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcRmsNorm.cpp
 * @brief jitkc:rmsnorm (src/engines/jitkc/norm/rmsnorm): its registration, its fallback order
 *        rows, its descriptor as the jitkc adapter reads it, and its catalog as the build staged it
 *        into the product root: prebuilt objects of the default knob vectors (L1) and JIT entries
 *        of every other shipped vector (L2), compiled at plan build.
 *
 * The host cases never load code. The device cases (Standard/TestJitkcRmsNormOnDevice, the
 * standard tier) run the adapter on the staged objects, and plan and execute graphs through the
 * engine against a host reference: an unfused graph on a prebuilt object, an unfused graph only a
 * JIT entry serves, and a fused RMS norm + ReLU graph, the last two compiled in jitkc-worker. The
 * adapter's handling of every UKD shape on the host is TestJitkcPrebuilt.cpp's.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_plugin_sdk::HipdnnPluginException;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;

constexpr std::string_view ENGINE = "jitkc:rmsnorm";
constexpr std::string_view DISPATCH = "jitkc.rmsnorm.dispatch";
constexpr std::string_view SCORE = "jitkc.rmsnorm.score";
/// The norm family's pack (src/engines/jitkc/norm/hkp_engine.cmake), which carries this engine.
constexpr std::string_view FAMILY_PACK = "jitkc:norm";

/// A fusion request the rmsnorm descriptor serves.
constexpr const char* RELU_FUSION = R"({"schema":"jitkc.fusion/v0","hooks":{"y":[{"op":"relu"}]}})";
/// A fusion request jitkc refuses (no such op), so its compile always fails and declines.
constexpr const char* FAILING_FUSION
    = R"({"schema":"jitkc.fusion/v0","hooks":{"y":[{"op":"no_such_op"}]}})";

/// An empty graph: the adapter reads only the device from a MatchContext.
class Context
{
public:
    explicit Context(std::string arch, int deviceId = 0)
        : _builder(buildEmptyGraph())
        , _graph(_builder.GetBufferPointer(), _builder.GetSize())
        , _deviceId(deviceId)
    {
        _properties.gcnArchName = std::move(arch);
        _properties.warpSize = 64;
    }

    MatchContext get() const
    {
        return MatchContext{_graph, _deviceId, _properties};
    }

private:
    static flatbuffers::FlatBufferBuilder buildEmptyGraph()
    {
        flatbuffers::FlatBufferBuilder builder;
        const data_objects::GraphT graph;
        builder.Finish(data_objects::CreateGraph(builder, &graph));
        return builder;
    }

    flatbuffers::FlatBufferBuilder _builder;
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper _graph;
    DeviceProperties _properties;
    int _deviceId;
};

/// Problem values every rmsnorm knob vector serves (cols divides by every vec).
JitkcArgs rmsnormProblem()
{
    auto args = makeJitkcArgs();
    jitkcArgsSetInt(args.get(), "rows", 8);
    jitkcArgsSetInt(args.get(), "cols", 4096);
    return args;
}

const JitkcEnginePack* findPack()
{
    const auto& packs = jitkcEnginePacks();
    const auto it = std::find_if(packs.begin(), packs.end(), [](const JitkcEnginePack& p) {
        return p.pack.label == FAMILY_PACK;
    });
    return it == packs.end() ? nullptr : &*it;
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

/// The arches the catalog compiled for (HKP_JITKC_AOT_ARCHS_RMSNORM).
std::vector<std::string> catalogArchs()
{
    std::vector<std::string> out;
#ifdef HKP_JITKC_AOT_ARCHS_RMSNORM
    const std::string archs = HKP_JITKC_AOT_ARCHS_RMSNORM;
    size_t start = 0;
    while(start < archs.size())
    {
        const size_t comma = std::min(archs.find(',', start), archs.size());
        if(comma > start)
        {
            out.push_back(archs.substr(start, comma - start));
        }
        start = comma + 1;
    }
#endif
    return out;
}

/// The target the catalog compiled @p arch's objects for, restated from cmake/HkpJitkc.cmake's
/// rule for an engine with ARCHS ALL: an RDNA arch's plugin SDK generic target, else the arch.
std::string catalogTarget(const std::string& arch)
{
    if(arch.rfind("gfx1", 0) == 0)
    {
        for(const auto& row : hipdnn_plugin_sdk::generated::GENERIC_TARGET_ROWS)
        {
            if(hipdnn_plugin_sdk::genericTargetContains(row.name, arch))
            {
                return std::string(row.name);
            }
        }
    }
    return arch;
}

// ---------------------------------------------------------------------------
// Registration: hkp_jitkc_engine() in the hkp_engine.cmake beside the engine, its host code
// in the norm family's pack (src/engines/jitkc/norm/hkp_engine.cmake).
// ---------------------------------------------------------------------------

TEST(TestJitkcRmsNorm, ItsFamilyPackIsInThePackTable)
{
    const auto* pack = findPack();
    ASSERT_NE(pack, nullptr) << "no jitkc pack labelled " << FAMILY_PACK;
    EXPECT_EQ(std::count(pack->dispatchSymbols.begin(), pack->dispatchSymbols.end(), DISPATCH), 1)
        << "the " << FAMILY_PACK << " pack does not list " << DISPATCH << " once";
    ASSERT_NE(pack->pack.registerSymbols, nullptr);
    // The pack's reset runs its engines' resets; the engine loads through the jitkc adapter.
    EXPECT_NE(pack->pack.resetModuleCache, nullptr);
    const auto engine = jitkcRmsNormEngine();
    EXPECT_EQ(engine.engine, ENGINE);
    EXPECT_EQ(engine.resetModuleCache, &resetJitkcPrebuiltCaches);
    EXPECT_EQ(engine.dispatchSymbols, (std::vector<std::string_view>{DISPATCH}));

    const auto& table = ingestorPacks();
    EXPECT_EQ(std::count_if(table.begin(),
                            table.end(),
                            [](const IngestorPack& p) { return p.label == FAMILY_PACK; }),
              1);
    // The engine is carried by its family's pack, never by a pack of its own.
    EXPECT_EQ(std::count_if(table.begin(),
                            table.end(),
                            [](const IngestorPack& p) { return p.label == ENGINE; }),
              0);
}

// The engine test definitions cmake/HkpJitkc.cmake derives from the registration: the directory
// of this engine's hkp_engine.cmake.
TEST(TestJitkcRmsNorm, ItsEngineDefinitionsNameItsDirectory)
{
#if !defined(HKP_JITKC_ENGINE_DIR_RMSNORM) || !defined(HKP_JITKC_ENGINES_DIR)
    GTEST_FAIL() << "HKP_JITKC_ENGINE_DIR_RMSNORM or HKP_JITKC_ENGINES_DIR is not defined: "
                    "jitkc:rmsnorm is not registered";
#else
    const std::filesystem::path dir = HKP_JITKC_ENGINE_DIR_RMSNORM;
    EXPECT_EQ(dir, std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "norm" / "rmsnorm");
#endif
}

TEST(TestJitkcRmsNorm, ItsSymbolsRegister)
{
    registerNativeIngestorSymbols();
    EXPECT_NE(DispatchRegistry<Handle>::tryResolve(std::string(DISPATCH)), nullptr);
    // Its score symbol carries jitKC engines' instance ranking, registered by the family pack, with
    // the engine's own score as the tie-break (JitkcFamilyPack.hpp).
    const auto engine = jitkcRmsNormEngine();
    EXPECT_EQ(engine.scoreSymbol, SCORE);
    EXPECT_NE(engine.tieBreak, nullptr);
    EXPECT_EQ(ScoreRegistry::tryResolve(std::string(SCORE)),
              &detail::jitkcInstanceScore<&jitkcRmsNormEngine>);
}

// ---------------------------------------------------------------------------
// Engine order: two fallback rows of ENGINE_ORDER_RULES (IngestorPacks.hpp) place the engine after
// the hand-written and the FlyDSL RMSNorm forward engines until a UHD engine heuristic orders
// them. Without them the three would follow the engine map's hash order.
// ---------------------------------------------------------------------------

TEST(TestJitkcRmsNorm, FallbackOrderRowsLeadTheTable)
{
    ASSERT_GE(ENGINE_ORDER_RULES.size(), 2U);
    EXPECT_EQ(ENGINE_ORDER_RULES[0].preferred, "hipkernel:RmsNormFwd");
    EXPECT_EQ(ENGINE_ORDER_RULES[0].other, ENGINE);
    EXPECT_EQ(ENGINE_ORDER_RULES[1].preferred, "hipkernel:flydsl_rmsnorm");
    EXPECT_EQ(ENGINE_ORDER_RULES[1].other, ENGINE);
}

TEST(TestJitkcRmsNorm, ComesAfterTheHandWrittenAndFlydslEnginesInEveryArrangement)
{
    const auto jitkc = hipdnn_data_sdk::utilities::engineNameToId(std::string(ENGINE));
    const auto hipFwd = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:RmsNormFwd");
    const auto flydsl = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:flydsl_rmsnorm");
    // Every arrangement of the three and a bystander: the jitkc engine goes last and the FlyDSL
    // engine stays ahead of the hand-written one.
    std::vector<int64_t> arrangement{0x41, jitkc, hipFwd, flydsl};
    std::sort(arrangement.begin(), arrangement.end());
    do
    {
        auto ids = arrangement;
        core::applyEngineOrderRules(ids);
        EXPECT_LT(position(ids, hipFwd), position(ids, jitkc));
        EXPECT_LT(position(ids, flydsl), position(ids, jitkc));
        EXPECT_LT(position(ids, flydsl), position(ids, hipFwd));
    } while(std::next_permutation(arrangement.begin(), arrangement.end()));
}

// ---------------------------------------------------------------------------
// The engine's descriptor, staged beside this binary, read by the adapter. No code loads.
// ---------------------------------------------------------------------------

#ifdef HKP_JITKC_TEST_DATA_RELDIR

/// The directory of the copy of the engine's rmsnorm descriptor staged beside this binary
/// (cmake/HkpJitkc.cmake), in the build tree and in an install alike.
std::filesystem::path rmsnormSourceDirectory()
{
    return hip_kernel_provider::testing::descriptorSetRoot(HKP_JITKC_TEST_DATA_RELDIR) / "engines"
           / "rmsnorm" / "kernels" / "rmsnorm";
}

/// The staged copy is part of the test binary's data: without it the binary is installed wrong.
#define REQUIRE_RMSNORM_SOURCE(directory)                                                   \
    do                                                                                      \
    {                                                                                       \
        if(!std::filesystem::is_regular_file((directory) / "rmsnorm.jitkcd.json"))          \
        {                                                                                   \
            GTEST_FAIL() << "the rmsnorm descriptor staged beside this binary is missing: " \
                         << (directory);                                                    \
        }                                                                                   \
    } while(false)

nlohmann::json defaultKnobs()
{
    return {{"dtype", "f16"}, {"block", 256}, {"vec", 4}};
}

/// A `jitkc` UKD: one knob vector of the rmsnorm descriptor.
KernelDefinition jitDefinition(const std::filesystem::path& directory, uint8_t id)
{
    KernelDefinition kernel;
    kernel.kernelId[0] = id;
    kernel.name = "rmsnorm.jit";
    kernel.source.kind = KernelSourceKind::JITKC;
    kernel.source.sourceFile = "rmsnorm.jitkcd.json";
    kernel.metadata = {{"dtype", std::string("f16")},
                       {"block", int64_t{256}},
                       {"vec", int64_t{4}},
                       {"jitkc_artifact", std::string()},
                       {"jitkc_descriptor", std::string()}};
    kernel.originDirectory = directory;
    kernel.treeRoot = directory.parent_path();
    return kernel;
}

/// A `kpack` UKD naming the rmsnorm descriptor through `jitkc_descriptor`, its artifact
/// compiled for @p target from @p artifactKnobs. The archive does not exist.
KernelDefinition aotDefinition(const std::filesystem::path& directory,
                               uint8_t id,
                               const std::string& target,
                               const nlohmann::json& artifactKnobs)
{
    const nlohmann::json artifact = {{"schema", "jitkc.artifact/v0"},
                                     {"symbol", "rmsnorm"},
                                     {"target", target},
                                     {"knobs", artifactKnobs}};
    KernelDefinition kernel;
    kernel.kernelId[0] = id;
    kernel.name = "rmsnorm.aot";
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = "../kpack/absent.kpack";
    kernel.source.symbol = "rmsnorm";
    kernel.metadata = {{"dtype", std::string("f16")},
                       {"block", int64_t{256}},
                       {"vec", int64_t{4}},
                       {"jitkc_artifact", artifact.dump()},
                       {"jitkc_descriptor", std::string("rmsnorm.jitkcd.json")}};
    kernel.originDirectory = directory;
    kernel.treeRoot = directory.parent_path();
    return kernel;
}

TEST(TestJitkcRmsNorm, DescriptorNamesTheEngineAndThePacksSymbols)
{
    const auto directory = rmsnormSourceDirectory();
    REQUIRE_RMSNORM_SOURCE(directory);
    const auto descriptor
        = nlohmann::json::parse(std::ifstream(directory / "rmsnorm.jitkcd.json")).at("hipdnn");
    EXPECT_EQ(descriptor.at("engine").get<std::string>(), ENGINE);
    EXPECT_EQ(descriptor.at("symbols").at("dispatch").get<std::string>(), DISPATCH);
}

TEST(TestJitkcRmsNorm, JitEntryMatchesTheDefaultKnobs)
{
    const auto directory = rmsnormSourceDirectory();
    REQUIRE_RMSNORM_SOURCE(directory);
    const Context context("gfx942");
    EXPECT_EQ(checkJitkcMatch(context.get(), jitDefinition(directory, 0x01), *rmsnormProblem()),
              "");
}

TEST(TestJitkcRmsNorm, KpackEntryResolvesItsDescriptorThroughJitkcDescriptor)
{
    const auto directory = rmsnormSourceDirectory();
    REQUIRE_RMSNORM_SOURCE(directory);
    const Context context("gfx942");
    const auto problem = rmsnormProblem();

    EXPECT_EQ(checkJitkcMatch(context.get(),
                              aotDefinition(directory, 0x02, "gfx942", defaultKnobs()),
                              *problem),
              "");

    // The descriptor's constraints apply to the artifact's knobs: block 96 is not a
    // multiple of gfx942's wave size.
    auto badKnobs = defaultKnobs();
    badKnobs["block"] = 96;
    EXPECT_NE(checkJitkcMatch(
                  context.get(), aotDefinition(directory, 0x03, "gfx942", badKnobs), *problem),
              "");
}

TEST(TestJitkcRmsNorm, ColumnsTheVectorWidthDoesNotDivideAreRefused)
{
    const auto directory = rmsnormSourceDirectory();
    REQUIRE_RMSNORM_SOURCE(directory);
    const Context context("gfx942");
    const auto problem = makeJitkcArgs();
    jitkcArgsSetInt(problem.get(), "rows", 8);
    jitkcArgsSetInt(problem.get(), "cols", 4098);
    EXPECT_NE(checkJitkcMatch(context.get(), jitDefinition(directory, 0x04), *problem), "");
}

#endif // HKP_JITKC_TEST_DATA_RELDIR

// ---------------------------------------------------------------------------
// The catalog the build staged into the product root: one prebuilt object per dtype at the
// default knobs (L1), every other shipped vector as a JIT entry (L2).
// ---------------------------------------------------------------------------

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR

/// The jitkc:rmsnorm set staged for @p arch, validated as the provider validates its own, or
/// nullopt when the product root holds none for it.
std::optional<ValidatedSet<Handle>> loadStagedSet(const std::string& arch)
{
    registerNativeIngestorSymbols();
    const auto shard = hip_kernel_provider::testing::descriptorSetRoot(
                           HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR)
                       / arch;
    if(!std::filesystem::is_directory(shard))
    {
        return std::nullopt;
    }
    auto sets = loadValidatedDescriptorSets<Handle>(shard);
    for(auto& validated : sets)
    {
        if(validated.set.engine.name == ENGINE)
        {
            return std::move(validated);
        }
    }
    return std::nullopt;
}

/// The product root beside this binary.
std::filesystem::path productRoot()
{
    return hip_kernel_provider::testing::descriptorSetRoot(
        HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR);
}

/// The target of the prebuilt jitkc:rmsnorm KDP staged in @p arch's shard of @p root: the file
/// jitkc/rmsnorm/rmsnorm.<target>.kdp.json whose target is @p arch itself or a generic target
/// with @p arch as a member (an RDNA shard carries its generic target's objects). Empty when the
/// shard stages no rmsnorm content usable on @p arch.
std::string stagedTarget(const std::filesystem::path& root, const std::string& arch)
{
    const auto directory = root / arch / "jitkc" / "rmsnorm";
    std::error_code ec;
    if(!std::filesystem::is_directory(directory, ec))
    {
        return {};
    }
    const std::string prefix = "rmsnorm.";
    const std::string suffix = ".kdp.json";
    std::vector<std::string> targets;
    for(const auto& entry : std::filesystem::directory_iterator(directory, ec))
    {
        const std::string name = entry.path().filename().string();
        if(name.size() <= prefix.size() + suffix.size() || name.rfind(prefix, 0) != 0
           || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
        {
            continue;
        }
        // rmsnorm.<target>.kdp.json; the JIT KDPs (rmsnorm.kdp.json, rmsnorm.<generic>.jit.kdp.json)
        // carry no single target.
        const std::string target
            = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        if(target.find('.') == std::string::npos
           && (target == arch || hipdnn_plugin_sdk::genericTargetContains(target, arch)))
        {
            targets.push_back(target);
        }
    }
    std::sort(targets.begin(), targets.end());
    return targets.empty() ? std::string() : targets.front();
}

/// The processors whose shard of the product root stages jitkc:rmsnorm content usable on them,
/// read from the root itself, not from the arch list of the build that compiled this binary: an
/// install split by GPU family (TheRock's per-family artifacts) pairs one family's shards with a
/// test binary another family's build may have compiled. Fails the calling test when the product
/// root itself is missing.
std::vector<std::string> stagedArchs()
{
    const auto root = productRoot();
    std::vector<std::string> out;
    std::error_code ec;
    if(!std::filesystem::is_directory(root, ec))
    {
        ADD_FAILURE() << "the product root beside this binary is missing: " << root;
        return out;
    }
    for(const auto& entry : std::filesystem::directory_iterator(root, ec))
    {
        const std::string arch = entry.path().filename().string();
        if(entry.is_directory() && !stagedTarget(root, arch).empty())
        {
            out.push_back(arch);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

/// Skips (testing-strategy.md S1) when the product root stages jitkc:rmsnorm for no processor;
/// otherwise sets @p archs to the processors it stages it for.
#define REQUIRE_INSTALLED_CATALOG_ARCHS(archs)                                \
    do                                                                        \
    {                                                                         \
        (archs) = stagedArchs();                                              \
        if(::testing::Test::HasFailure())                                     \
        {                                                                     \
            return;                                                           \
        }                                                                     \
        if((archs).empty())                                                   \
        {                                                                     \
            GTEST_SKIP() << "the product root " << productRoot()              \
                         << " stages jitkc:rmsnorm content for no processor"; \
        }                                                                     \
    } while(false)

DeviceProperties deviceFor(const std::string& arch)
{
    DeviceProperties properties;
    properties.gcnArchName = arch;
    properties.warpSize = arch.rfind("gfx1", 0) == 0 && arch.size() >= 6 ? 32 : 64;
    return properties;
}

// Whether a device has rmsnorm content is read from the shard staged for it, whatever arch list
// the build that compiled this binary had: a gfx950 shard with its own object, an RDNA member's
// shard with its generic target's object, and not a member of another generic target, a shard
// with only JIT KDPs, or a missing shard.
TEST(TestJitkcRmsNorm, ADevicesStagedContentIsReadFromItsShard)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcrmsnormshard");
    const auto& root = scratch.path();
    const auto stage = [&](const std::string& arch, const std::vector<std::string>& files) {
        const auto directory = root / arch / "jitkc" / "rmsnorm";
        std::filesystem::create_directories(directory);
        for(const auto& file : files)
        {
            std::ofstream(directory / file) << "{}\n";
        }
    };
    stage("gfx950", {"rmsnorm.gfx950.kdp.json", "rmsnorm.kdp.json"});
    stage("gfx1100", {"rmsnorm.gfx11-generic.kdp.json", "rmsnorm.gfx11-generic.jit.kdp.json"});
    stage("gfx1201", {"rmsnorm.gfx11-generic.kdp.json"});
    stage("gfx90a", {"rmsnorm.kdp.json"});
    EXPECT_EQ(stagedTarget(root, "gfx950"), "gfx950");
    EXPECT_EQ(stagedTarget(root, "gfx1100"), "gfx11-generic");
    EXPECT_EQ(stagedTarget(root, "gfx1201"), "");
    EXPECT_EQ(stagedTarget(root, "gfx90a"), "");
    EXPECT_EQ(stagedTarget(root, "gfx942"), "");
}

// jitkc:rmsnorm is registered for every arch (ARCHS ALL), so every processor shard of the product
// root that jitkc compiles for stages rmsnorm content usable on it, and so does the shard of every
// arch the build that compiled this binary catalogued, when the root carries that shard (an install
// split by GPU family carries its own family's only). A shard without it is a staging or arch
// mapping regression, which would otherwise surface only as a skipped device case.
TEST(TestJitkcRmsNorm, ItsStagedRootCarriesTheCatalogForEveryJitkcProcessor)
{
    const auto root = productRoot();
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::is_directory(root, ec))
        << "the product root beside this binary is missing: " << root;
    std::vector<std::string> shards;
    for(const auto& entry : std::filesystem::directory_iterator(root, ec))
    {
        const std::string arch = entry.path().filename().string();
        if(entry.is_directory() && jitkcTargetFactsJson(arch.c_str()) != nullptr)
        {
            shards.push_back(arch);
        }
    }
    for(const auto& arch : catalogArchs())
    {
        if(std::filesystem::is_directory(root / arch, ec)
           && std::find(shards.begin(), shards.end(), arch) == shards.end())
        {
            shards.push_back(arch);
        }
    }
    if(shards.empty())
    {
        GTEST_SKIP() << "the product root " << root << " carries no shard of a jitkc target";
    }
    for(const auto& arch : shards)
    {
        EXPECT_FALSE(stagedTarget(root, arch).empty())
            << "the product root carries a " << arch << " shard, but no jitkc:rmsnorm content "
            << "usable on " << arch << " under " << root / arch / "jitkc" / "rmsnorm";
    }
}

// For every arch the catalog compiled for, the packed engine and dispatch descriptors name the
// pack's engine and dispatch symbol, so the descriptors and the host code agree.
TEST(TestJitkcRmsNorm, ItsPackedDescriptorsNameThePacksSymbols)
{
#ifndef HKP_JITKC_AOT_ARCHS_RMSNORM
    GTEST_FAIL() << "HKP_JITKC_AOT_ARCHS_RMSNORM is not defined: jitkc:rmsnorm is not registered";
#else
    std::vector<std::string> archs;
    REQUIRE_INSTALLED_CATALOG_ARCHS(archs);
    const auto root = hip_kernel_provider::testing::descriptorSetRoot(
        HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR);
    for(const auto& arch : archs)
    {
        SCOPED_TRACE(arch);
        const auto directory = root / arch / "jitkc" / "rmsnorm";
        ASSERT_TRUE(std::filesystem::is_directory(directory)) << directory << " is missing";
        std::filesystem::path ued;
        std::filesystem::path udd;
        for(const auto& entry : std::filesystem::recursive_directory_iterator(directory))
        {
            if(entry.path().filename() == "rmsnorm.ued.json")
            {
                ued = entry.path();
            }
            else if(entry.path().filename() == "rmsnorm.udd.json")
            {
                udd = entry.path();
            }
        }
        ASSERT_FALSE(ued.empty()) << "no packed rmsnorm.ued.json under " << directory;
        ASSERT_FALSE(udd.empty()) << "no packed rmsnorm.udd.json under " << directory;
        EXPECT_EQ(nlohmann::json::parse(std::ifstream(ued)).at("name").get<std::string>(), ENGINE);
        EXPECT_EQ(
            nlohmann::json::parse(std::ifstream(udd)).at("dispatch_symbol").get<std::string>(),
            DISPATCH);
    }
#endif
}

// Every arch's staged catalog loads through the SDK with both kinds: three prebuilt objects, the
// default knob vector of each dtype, and the JIT entries of every other shipped vector. One entry
// of each kind matches on the host, the JIT one without compiling.
TEST(TestJitkcRmsNorm, ItsStagedCatalogShipsTheDefaultsPrebuiltAndTheRestAsJitEntries)
{
    std::vector<std::string> archs;
    REQUIRE_INSTALLED_CATALOG_ARCHS(archs);
    for(const auto& arch : archs)
    {
        SCOPED_TRACE(arch);
        const auto validated = loadStagedSet(arch);
        ASSERT_TRUE(validated.has_value()) << "no staged jitkc:rmsnorm set for " << arch;
        size_t prebuilt = 0;
        size_t jit = 0;
        std::vector<std::string> dtypes;
        for(const auto& pack : validated->set.packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                if(kernel.source.kind == KernelSourceKind::KPACK)
                {
                    ++prebuilt;
                    EXPECT_EQ(kernel.metadata.count("jitkc_artifact"), 1U) << kernel.name;
                    EXPECT_EQ(kernel.metadata.count("jitkc_descriptor"), 1U) << kernel.name;
                    const auto dtype = kernel.metadata.find("dtype");
                    if(dtype != kernel.metadata.end())
                    {
                        if(const auto* text = std::get_if<std::string>(&dtype->second))
                        {
                            dtypes.push_back(*text);
                        }
                    }
                }
                else if(kernel.source.kind == KernelSourceKind::JITKC)
                {
                    ++jit;
                    EXPECT_FALSE(kernel.source.sourceFile.empty()) << kernel.name;
                }
                else
                {
                    ADD_FAILURE() << kernel.name << " is neither kpack nor jitkc";
                }
            }
        }
        RecordProperty("jitkc_rmsnorm_" + arch + "_prebuilt", static_cast<int>(prebuilt));
        RecordProperty("jitkc_rmsnorm_" + arch + "_jit", static_cast<int>(jit));
        EXPECT_EQ(prebuilt, 3U);
        EXPECT_GT(jit, 0U);
        std::sort(dtypes.begin(), dtypes.end());
        EXPECT_EQ(dtypes, (std::vector<std::string>{"bf16", "f16", "f32"}));

        // The first UKD of each kind, as the provider reads it.
        const auto shard = hip_kernel_provider::testing::descriptorSetRoot(
                               HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR)
                           / arch;
        // Each instance keeps the target it was compiled for: on an RDNA member the generic
        // target's object runs as shipped, and the JIT entries, staged from the generic target's
        // JIT KDP, compile for the generic target their `jitkc_target` names. Every pack in the
        // shard is stamped for the processor, never with a generic target's name.
        const std::string target = catalogTarget(arch);
        EXPECT_EQ(stagedTarget(productRoot(), arch), target);
        const bool generic = target != arch;
        const std::string jitKdpFile
            = generic ? "rmsnorm." + target + ".jit.kdp.json" : std::string("rmsnorm.kdp.json");
        KernelDefinition prebuiltEntry;
        ASSERT_NO_FATAL_FAILURE(hip_kernel_provider::testing::readPackedKernelDefinition(
            shard, "rmsnorm." + target + ".kdp.json", prebuiltEntry));
        ASSERT_EQ(prebuiltEntry.source.kind, KernelSourceKind::KPACK);
        KernelDefinition jitEntry;
        ASSERT_NO_FATAL_FAILURE(
            hip_kernel_provider::testing::readPackedKernelDefinition(shard, jitKdpFile, jitEntry));
        ASSERT_EQ(jitEntry.source.kind, KernelSourceKind::JITKC);
        // A JIT UKD has no `arch` of its own; the loader gives it its pack's.
        ASSERT_TRUE(jitEntry.arch.empty());
        for(const auto& file : std::filesystem::directory_iterator(shard / "jitkc" / "rmsnorm"))
        {
            const std::string name = file.path().filename().string();
            if(name.size() > 9 && name.compare(name.size() - 9, 9, ".kdp.json") == 0)
            {
                EXPECT_EQ(nlohmann::json::parse(std::ifstream(file.path())).at("arch"),
                          nlohmann::json::array({arch}))
                    << name;
            }
        }
        const nlohmann::json jitKdp
            = nlohmann::json::parse(std::ifstream(shard / "jitkc" / "rmsnorm" / jitKdpFile));
        jitEntry.arch = jitKdp.at("arch").get<std::vector<std::string>>();
        const auto declared = jitEntry.metadata.find("jitkc_target");
        if(generic)
        {
            ASSERT_NE(declared, jitEntry.metadata.end());
            EXPECT_EQ(std::get<std::string>(declared->second), target);
        }
        else
        {
            EXPECT_EQ(declared, jitEntry.metadata.end());
        }
        const Context context(arch);
        const auto problem = rmsnormProblem();
        EXPECT_TRUE(isJitkcShippedFor(context.get(), prebuiltEntry));
        EXPECT_EQ(jitkcInstanceTarget(context.get(), prebuiltEntry), target);
        EXPECT_EQ(jitkcInstanceTarget(context.get(), jitEntry), target);
        EXPECT_EQ(checkJitkcMatch(context.get(), prebuiltEntry, *problem), "");
        EXPECT_EQ(checkJitkcMatch(context.get(), jitEntry, *problem), "");
    }
}

/// The first @p count entries of @p ranked as "<name> (shipped|jit)", for the failure message and
/// the log.
std::string describeRanking(const std::vector<const KernelDefinition*>& ranked, size_t count = 7)
{
    std::string text;
    for(size_t i = 0; i < ranked.size() && i < count; ++i)
    {
        text += (i == 0 ? "" : ", ") + ranked[i]->name
                + (ranked[i]->source.kind == KernelSourceKind::KPACK ? " (shipped)" : " (jit)");
    }
    return text;
}

int64_t knob(const KernelDefinition& kernel, const char* name)
{
    return kernel.getIntMetadata(name);
}

// The engine's state manager over the staged set, ranked by jitKC engines' instance ranking
// (docs/jitkc-engines.md, "Instance ranking"): the most specific entry first, here the widest vec
// dividing the row (`cols % vec == 0`), then the engine's tie-break (the block giving each thread
// about four row strides), then shipped before JIT.
//   - f32, 4096 columns: vec 4 is the widest f32 vector and block 256 the tie-break's pick, the
//     shipped default, so the shipped object leads (no compile at plan build);
//   - f16, 4096 columns: every vec 8 JIT entry (block 128 first) leads the shipped vec 4 object;
//   - f16, 4100 columns (a multiple of 4, not of 8): the shipped vec 4 object leads;
//   - f16, 4098 columns (no vec of 4 or 8 divides them): JIT entries alone, vec 2 first.
TEST(TestJitkcRmsNorm, ItsStagedCatalogRanksTheMostSpecificEntryFirst)
{
    std::vector<std::string> archs;
    REQUIRE_INSTALLED_CATALOG_ARCHS(archs);
    const std::string& arch = archs.front();
    const auto validated = loadStagedSet(arch);
    ASSERT_TRUE(validated.has_value()) << "no staged jitkc:rmsnorm set for " << arch;
    const auto& manager = *validated->stateManager;

    const GraphFixture shipped(buildFlydslRmsNormGraph(DataType::FLOAT, {8, 4096}),
                               deviceFor(arch));
    ASSERT_TRUE(manager.isApplicable(shipped.context()));
    const auto sorted = manager.sortedDefinitions(shipped.context());
    ASSERT_FALSE(sorted.empty());
    std::cout << "[ranking] " << arch << " f32 4096: " << describeRanking(sorted) << "\n";
    EXPECT_EQ(sorted.front()->source.kind, KernelSourceKind::KPACK) << describeRanking(sorted);
    EXPECT_EQ(knob(*sorted.front(), "vec"), 4);
    EXPECT_EQ(knob(*sorted.front(), "block"), 256);

    const GraphFixture wide(buildFlydslRmsNormGraph(DataType::HALF, {8, 4096}), deviceFor(arch));
    const auto ranked = manager.sortedDefinitions(wide.context());
    ASSERT_FALSE(ranked.empty());
    std::cout << "[ranking] " << arch << " f16 4096: " << describeRanking(ranked) << "\n";
    EXPECT_EQ(ranked.front()->source.kind, KernelSourceKind::JITKC) << describeRanking(ranked);
    EXPECT_EQ(knob(*ranked.front(), "vec"), 8);
    EXPECT_EQ(knob(*ranked.front(), "block"), 128);
    // Specificity first: every vec 8 entry before any narrower one, and the vec 4 entries led by
    // the shipped object.
    const auto firstNarrow
        = std::find_if(ranked.begin(), ranked.end(), [](const KernelDefinition* k) {
              return k->getIntMetadata("vec") != 8;
          });
    EXPECT_TRUE(std::all_of(firstNarrow, ranked.end(), [](const KernelDefinition* k) {
        return k->getIntMetadata("vec") < 8;
    })) << describeRanking(ranked, ranked.size());
    ASSERT_NE(firstNarrow, ranked.end());
    EXPECT_EQ((*firstNarrow)->source.kind, KernelSourceKind::KPACK)
        << describeRanking(ranked, ranked.size());

    const GraphFixture quad(buildFlydslRmsNormGraph(DataType::HALF, {8, 4100}), deviceFor(arch));
    const auto quadRanked = manager.sortedDefinitions(quad.context());
    ASSERT_FALSE(quadRanked.empty());
    std::cout << "[ranking] " << arch << " f16 4100: " << describeRanking(quadRanked) << "\n";
    EXPECT_EQ(quadRanked.front()->source.kind, KernelSourceKind::KPACK)
        << describeRanking(quadRanked);

    // Graph schema 1.3.0 declares each tensor's alignment: an operand not on a 16-byte boundary
    // declines, since the kernel loads up to 16 bytes at a time.
    for(const int64_t uid : {FLYDSL_X_UID, FLYDSL_SCALE_UID, FLYDSL_Y_UID})
    {
        RmsNormGraphExtras extras;
        extras.alignment[uid] = 8;
        const GraphFixture misaligned(buildFlydslRmsNormGraph(DataType::FLOAT,
                                                              {8, 4096},
                                                              FLYDSL_TEST_EPSILON,
                                                              false,
                                                              std::nullopt,
                                                              std::nullopt,
                                                              std::nullopt,
                                                              false,
                                                              false,
                                                              data_objects::NormFwdPhase::NOT_SET,
                                                              extras),
                                      deviceFor(arch));
        EXPECT_FALSE(manager.isApplicable(misaligned.context())) << "uid " << uid;
    }

    const GraphFixture narrow(buildFlydslRmsNormGraph(DataType::HALF, {8, 4098}), deviceFor(arch));
    ASSERT_TRUE(manager.isApplicable(narrow.context()));
    const auto served = manager.sortedDefinitions(narrow.context());
    ASSERT_FALSE(served.empty());
    std::cout << "[ranking] " << arch << " f16 4098: " << describeRanking(served) << "\n";
    EXPECT_EQ(knob(*served.front(), "vec"), 2) << describeRanking(served);
    for(const auto* kernel : served)
    {
        EXPECT_EQ(kernel->source.kind, KernelSourceKind::JITKC) << kernel->name;
    }
}

// ---------------------------------------------------------------------------
// Device: the adapter on the staged objects, and graphs planned and executed through the engine.
// ---------------------------------------------------------------------------

/// The status of loadJitkcKernel, or SUCCESS with @p loaded set.
hipdnnPluginStatus_t tryLoad(const MatchContext& context,
                             const KernelDefinition& kernel,
                             const char* fusion,
                             std::optional<JitkcLoadedKernel>& loaded)
{
    try
    {
        loaded.emplace(loadJitkcKernel(context, kernel, fusion));
    }
    catch(const HipdnnPluginException& e)
    {
        return e.getStatus();
    }
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

// A shipped object whose descriptor declares another digest is refused as an invalid descriptor
// on its first load, before any code loads, so the case needs no GPU: the archive is read and
// verified on the host.
TEST(TestJitkcRmsNorm, ACorruptShippedObjectIsRefusedOnItsFirstLoad)
{
    std::vector<std::string> archs;
    REQUIRE_INSTALLED_CATALOG_ARCHS(archs);
    const std::string& arch = archs.front();
    const auto shard = productRoot() / arch;
    KernelDefinition kernel;
    ASSERT_NO_FATAL_FAILURE(hip_kernel_provider::testing::readPackedKernelDefinition(
        shard, "rmsnorm." + stagedTarget(productRoot(), arch) + ".kdp.json", kernel));
    ASSERT_EQ(kernel.source.kind, KernelSourceKind::KPACK);
    // An id no other case loads, so no memo answers for it.
    kernel.kernelId[15] ^= 0xc0;
    kernel.source.sha256 = std::string(64, '0');
    const Context context(arch);
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context.get(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

/// A JIT compile needs jitkc-worker. The device CTest entry requires hkp_jitkc_prerequisite_worker;
/// run any other way, a missing worker fails here, naming it.
void requireJit()
{
    const std::string unavailable = jitkcWorkerUnavailableReason();
    ASSERT_TRUE(unavailable.empty()) << "jitkc-worker is unavailable: " << unavailable;
}

/// The pointwise output of the fused graph, past the RMS norm's virtual y.
constexpr int64_t FUSED_OUT_UID = 7;

/// An inference RMS norm whose y feeds one ReLU through a virtual tensor: the fusion jitkc:rmsnorm
/// compiles at plan build. x uid 1, gamma 2, epsilon 3 (baked), virtual y 4, output 7.
flatbuffers::FlatBufferBuilder fusedRmsNormReluGraph(DataType dataType,
                                                     const std::vector<int64_t>& xDims)
{
    const auto xStrides = flydslPackedStrides(xDims);
    const std::vector<int64_t> scaleDims{xDims.back()};
    const auto scaleStrides = flydslPackedStrides(scaleDims);
    const std::vector<int64_t> scalar{1};
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, FLYDSL_X_UID, "x", dataType, &xStrides, &xDims));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, FLYDSL_SCALE_UID, "scale", dataType, &scaleStrides, &scaleDims));
    const data_objects::Float32Value epsilon(FLYDSL_TEST_EPSILON);
    tensors.push_back(
        data_objects::CreateTensorAttributesDirect(builder,
                                                   FLYDSL_EPSILON_UID,
                                                   "epsilon",
                                                   DataType::FLOAT,
                                                   &scalar,
                                                   &scalar,
                                                   false,
                                                   data_objects::TensorValue::Float32Value,
                                                   builder.CreateStruct(epsilon).Union()));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, FLYDSL_Y_UID, "y", dataType, &xStrides, &xDims, /*virtual_=*/true));
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder, FUSED_OUT_UID, "out", dataType, &xStrides, &xDims));

    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    const auto norm = data_objects::CreateRMSNormAttributes(
        builder, FLYDSL_X_UID, FLYDSL_SCALE_UID, FLYDSL_EPSILON_UID, FLYDSL_Y_UID);
    nodes.push_back(data_objects::CreateNodeDirect(builder,
                                                   "rmsnorm",
                                                   dataType,
                                                   data_objects::NodeAttributes::RMSNormAttributes,
                                                   norm.Union()));
    const auto relu
        = data_objects::CreatePointwiseAttributes(builder,
                                                  data_objects::PointwiseMode::RELU_FWD,
                                                  flatbuffers::nullopt, // relu_lower_clip
                                                  flatbuffers::nullopt, // relu_upper_clip
                                                  flatbuffers::nullopt, // lower_clip_slope
                                                  flatbuffers::nullopt, // axis_tensor_uid
                                                  FLYDSL_Y_UID, // in_0_tensor_uid
                                                  flatbuffers::nullopt, // in_1_tensor_uid
                                                  flatbuffers::nullopt, // in_2_tensor_uid
                                                  FUSED_OUT_UID); // out_0_tensor_uid
    nodes.push_back(
        data_objects::CreateNodeDirect(builder,
                                       "relu",
                                       dataType,
                                       data_objects::NodeAttributes::PointwiseAttributes,
                                       relu.Union()));

    const auto name = builder.CreateString("jitkc_rmsnorm_relu_test");
    const auto tensorsVector = builder.CreateVector(tensors);
    const auto nodesVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graphBuilder(builder);
    graphBuilder.add_name(name);
    graphBuilder.add_tensors(tensorsVector);
    graphBuilder.add_nodes(nodesVector);
    builder.Finish(graphBuilder.Finish());
    return builder;
}

// The fused graph the device case plans is one the engine serves: graph_match binds it (a packed
// gamma among the checks) and the staged entries match it for a JIT compile, on every installed
// catalog arch, without a GPU.
TEST(TestJitkcRmsNorm, ItsStagedCatalogServesTheFusedGraph)
{
    std::vector<std::string> archs;
    REQUIRE_INSTALLED_CATALOG_ARCHS(archs);
    ASSERT_NO_FATAL_FAILURE(requireJit());
    for(const auto& arch : archs)
    {
        SCOPED_TRACE(arch);
        const auto validated = loadStagedSet(arch);
        ASSERT_TRUE(validated.has_value()) << "no staged jitkc:rmsnorm set for " << arch;
        const GraphFixture fused(fusedRmsNormReluGraph(DataType::HALF, {8, 4096}), deviceFor(arch));
        EXPECT_TRUE(validated->stateManager->isApplicable(fused.context()));
        EXPECT_FALSE(validated->stateManager->sortedDefinitions(fused.context()).empty());
    }
}

/// x, gamma and the output on the device for a rows x cols problem in element type T. The output
/// starts as NaN, so an element the kernel does not write fails the comparison.
template <typename T>
class Operands
{
public:
    Operands(int64_t rows, int64_t columns, int64_t outUid = FLYDSL_Y_UID, bool relu = false)
        : _rows(rows)
        , _columns(columns)
        , _outUid(outUid)
        , _relu(relu)
        , _x(static_cast<size_t>(rows * columns), T(0.0F))
        , _gamma(static_cast<size_t>(columns), T(0.0F))
    {
        for(int64_t row = 0; row < rows; ++row)
        {
            for(int64_t column = 0; column < columns; ++column)
            {
                // Eighths times a power of two, half of them negative so ReLU has work: exact in
                // bf16.
                const float sign = (row + column) % 2 == 0 ? 1.0F : -1.0F;
                _x[static_cast<size_t>(row * columns + column)]
                    = T(sign
                        * std::ldexp(0.5F + static_cast<float>((row + column) % 8) * 0.125F,
                                     static_cast<int>(row % 4) - 1));
            }
        }
        for(int64_t column = 0; column < columns; ++column)
        {
            _gamma[static_cast<size_t>(column)] = T(0.5F + static_cast<float>(column % 4) * 0.25F);
        }
        EXPECT_EQ(hipSuccess, hipMalloc(&_xDevice, bytes(_x.size())));
        EXPECT_EQ(hipSuccess, hipMalloc(&_gammaDevice, bytes(_gamma.size())));
        EXPECT_EQ(hipSuccess, hipMalloc(&_yDevice, bytes(_x.size())));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(_xDevice, _x.data(), bytes(_x.size()), hipMemcpyHostToDevice));
        EXPECT_EQ(
            hipSuccess,
            hipMemcpy(_gammaDevice, _gamma.data(), bytes(_gamma.size()), hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess, hipMemset(_yDevice, 0xFF, bytes(_x.size())));
    }

    ~Operands()
    {
        static_cast<void>(hipFree(_xDevice));
        static_cast<void>(hipFree(_gammaDevice));
        static_cast<void>(hipFree(_yDevice));
    }

    Operands(const Operands&) = delete;
    Operands& operator=(const Operands&) = delete;

    std::vector<hipdnnPluginDeviceBuffer_t> buffers() const
    {
        return {hipdnnPluginDeviceBuffer_t{FLYDSL_X_UID, _xDevice},
                hipdnnPluginDeviceBuffer_t{FLYDSL_SCALE_UID, _gammaDevice},
                hipdnnPluginDeviceBuffer_t{_outUid, _yDevice}};
    }

    /// The largest relative error of the output against the host reference (in double from the
    /// quantised inputs, ReLU applied when fused), with an absolute floor of 1e-3.
    double worstError(double epsilon) const
    {
        std::vector<T> y(_x.size(), T(0.0F));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(y.data(), _yDevice, bytes(y.size()), hipMemcpyDeviceToHost));
        double worst = 0.0;
        for(int64_t row = 0; row < _rows; ++row)
        {
            double sumOfSquares = 0.0;
            for(int64_t column = 0; column < _columns; ++column)
            {
                const auto v = static_cast<double>(
                    static_cast<float>(_x[static_cast<size_t>(row * _columns + column)]));
                sumOfSquares += v * v;
            }
            const double scale
                = 1.0 / std::sqrt(sumOfSquares / static_cast<double>(_columns) + epsilon);
            for(int64_t column = 0; column < _columns; ++column)
            {
                const auto index = static_cast<size_t>(row * _columns + column);
                double expected = static_cast<double>(static_cast<float>(_x[index])) * scale
                                  * static_cast<double>(
                                      static_cast<float>(_gamma[static_cast<size_t>(column)]));
                if(_relu)
                {
                    expected = std::max(expected, 0.0);
                }
                const auto actual = static_cast<double>(static_cast<float>(y[index]));
                const double error
                    = std::isfinite(actual)
                          ? std::abs(actual - expected) / std::max(std::abs(expected), 1e-3)
                          : std::numeric_limits<double>::infinity();
                worst = std::isnan(error) || error > worst ? error : worst;
            }
        }
        return worst;
    }

private:
    static size_t bytes(size_t elements)
    {
        return elements * sizeof(T);
    }

    int64_t _rows;
    int64_t _columns;
    int64_t _outUid;
    bool _relu;
    std::vector<T> _x;
    std::vector<T> _gamma;
    void* _xDevice = nullptr;
    void* _gammaDevice = nullptr;
    void* _yDevice = nullptr;
};

/// Device 0's staged rmsnorm catalog: the first prebuilt object of its arch, and the engine built
/// over the set. Instantiated as Standard/..., so it runs in the standard tier (the quick tier
/// excludes Standard*), which the device CTest entry and TheRock's standard runs select.
class TestJitkcRmsNormOnDevice : public ::testing::TestWithParam<int>
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, 0), hipSuccess);
        _device.gcnArchName = properties.gcnArchName;
        _device.warpSize = properties.warpSize;
        _device.multiProcessorCount = properties.multiProcessorCount;
        _arch = std::string(hipdnn_plugin_sdk::stripArchFeatures(_device.gcnArchName));

        // What the product root stages for this device decides, not the arch list of the build
        // that compiled this binary: a per-family install may pair them across families. A
        // missing shard for a processor the root carries fails
        // ItsStagedRootCarriesTheCatalogForEveryJitkcProcessor.
        const auto root = productRoot();
        const std::string target = stagedTarget(root, _arch);
        if(target.empty())
        {
            GTEST_SKIP() << "the product root " << root
                         << " stages no jitkc:rmsnorm content usable on " << _arch;
        }
        const auto shard = root / _arch;
        const std::string kdp = "rmsnorm." + target + ".kdp.json";
        ASSERT_NO_FATAL_FAILURE(
            hip_kernel_provider::testing::readPackedKernelDefinition(shard, kdp, _kernel));
        _context.emplace(_device.gcnArchName);
        ASSERT_EQ(_kernel.source.kind, KernelSourceKind::KPACK);
        ASSERT_FALSE(_kernel.getStringMetadata("jitkc_artifact").empty());
        ASSERT_FALSE(_kernel.getStringMetadata("jitkc_descriptor").empty());
    }

    MatchContext context() const
    {
        return _context->get();
    }

    /// The staged UKD, under another id so no earlier case's memo answers for it.
    KernelDefinition variant(uint8_t id) const
    {
        KernelDefinition copy = _kernel;
        copy.kernelId[15] ^= id;
        return copy;
    }

    nlohmann::json artifactKnobs() const
    {
        return nlohmann::json::parse(_kernel.getStringMetadata("jitkc_artifact")).at("knobs");
    }

    /// Builds the engine over the staged set, plans @p builder's graph and executes it on
    /// @p operands; returns the kernel the plan runs.
    template <typename T>
    KernelDefinition planAndExecute(const flatbuffers::FlatBufferBuilder& builder,
                                    const Operands<T>& operands)
    {
        auto validated = loadStagedSet(_arch);
        EXPECT_TRUE(validated.has_value());
        if(!validated.has_value())
        {
            return {};
        }
        const auto engine = makeEngine<Handle, Settings, ::Context>(
            validated->set, std::move(validated->stateManager), deviceResolver());
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        Handle handle;
        EXPECT_TRUE(engine->isApplicable(handle, graph));

        const hipdnn_test_sdk::utilities::MockEngineConfig engineConfig;
        EXPECT_CALL(engineConfig, isValid()).WillRepeatedly(::testing::Return(false));
        EXPECT_CALL(engineConfig, engineId())
            .WillRepeatedly(
                ::testing::Return(hipdnn_data_sdk::utilities::engineNameToId(std::string(ENGINE))));
        ::Context context;
        EXPECT_NO_THROW(engine->initializeExecutionContext(handle, graph, engineConfig, context));
        if(!context.hasValidPlan())
        {
            ADD_FAILURE() << "jitkc:rmsnorm built no plan";
            return {};
        }
        auto buffers = operands.buffers();
        EXPECT_NO_THROW(context.plan().execute(
            handle, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr));
        EXPECT_EQ(hipSuccess, hipStreamSynchronize(handle.getStream()));
        return dynamic_cast<const GenericPlan<Handle>&>(context.plan()).kernel();
    }

    DeviceProperties _device;
    std::string _arch;
    KernelDefinition _kernel;
    std::optional<Context> _context;
};

TEST_P(TestJitkcRmsNormOnDevice, UnfusedPlanRunsTheShippedObject)
{
    const auto kernel = variant(0x01);
    EXPECT_EQ(checkJitkcMatch(context(), kernel, *rmsnormProblem()), "");
    std::optional<JitkcLoadedKernel> loaded;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(loaded->prebuilt);
    EXPECT_EQ(std::string(jitkcArtifactSymbol(loaded->artifact.get())), kernel.source.symbol);

    // Memoized per (UKD id, target): a second load answers from the memo.
    std::optional<JitkcLoadedKernel> again;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, again), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(again->prebuilt);
    EXPECT_EQ(again->artifact, loaded->artifact);

    // The adapter's cache reset forgets the prebuilt artifact: the next load reads the object
    // again and builds a new one. The plan holding the old one keeps it.
    resetJitkcPrebuiltCaches();
    std::optional<JitkcLoadedKernel> reloaded;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, reloaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(reloaded->prebuilt);
    EXPECT_NE(reloaded->artifact, loaded->artifact);
    EXPECT_EQ(std::string(jitkcArtifactSymbol(loaded->artifact.get())), kernel.source.symbol);
}

TEST_P(TestJitkcRmsNormOnDevice, FusedPlanJitCompilesTheArtifactKnobs)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    std::optional<JitkcLoadedKernel> loaded;
    ASSERT_EQ(tryLoad(context(), variant(0x02), RELU_FUSION, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_FALSE(loaded->prebuilt);
    const auto metadata = nlohmann::json::parse(jitkcArtifactMetadataJson(loaded->artifact.get()));
    EXPECT_EQ(metadata.at("knobs"), artifactKnobs());
}

TEST_P(TestJitkcRmsNormOnDevice, AnotherTargetsArtifactIsNotPrebuilt)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    auto kernel = variant(0x03);
    auto artifact = nlohmann::json::parse(kernel.getStringMetadata("jitkc_artifact"));
    artifact["target"] = _arch == "gfx942" ? "gfx950" : "gfx942";
    kernel.metadata["jitkc_artifact"] = artifact.dump();
    std::optional<JitkcLoadedKernel> loaded;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_FALSE(loaded->prebuilt);
}

TEST_P(TestJitkcRmsNormOnDevice, CorruptObjectIsRefused)
{
    auto kernel = variant(0x04);
    kernel.source.sha256 = std::string(64, '0');
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_P(TestJitkcRmsNormOnDevice, ArgumentLayoutMismatchIsRefused)
{
    auto kernel = variant(0x05);
    ASSERT_FALSE(kernel.source.signature.empty());
    kernel.source.signature.pop_back();
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_P(TestJitkcRmsNormOnDevice, SymbolMismatchIsRefused)
{
    auto kernel = variant(0x06);
    auto artifact = nlohmann::json::parse(kernel.getStringMetadata("jitkc_artifact"));
    artifact["symbol"] = "not_the_shipped_symbol";
    kernel.metadata["jitkc_artifact"] = artifact.dump();
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_P(TestJitkcRmsNormOnDevice, FusedFailureThenUnfusedStillRunsPrebuilt)
{
    const auto kernel = variant(0x07);
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, FAILING_FUSION, loaded),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
    EXPECT_EQ(checkJitkcMatch(context(), kernel, *rmsnormProblem()), "");
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(loaded->prebuilt);
}

// L1 end to end: an f32 graph whose first-ranked vector is the default plans on the shipped object
// and matches the host reference.
TEST_P(TestJitkcRmsNormOnDevice, TheEnginePlansAnUnfusedGraphOnAShippedObject)
{
    const Operands<float> operands(8, 4096);
    const auto kernel
        = planAndExecute(buildFlydslRmsNormGraph(DataType::FLOAT, {8, 4096}), operands);
    EXPECT_EQ(kernel.source.kind, KernelSourceKind::KPACK) << kernel.name;
    EXPECT_LE(operands.worstError(static_cast<double>(FLYDSL_TEST_EPSILON)), 1e-4);
}

// L2 end to end: no shipped object serves 4098 columns (the defaults' vec of 4 does not divide
// them), so the plan takes a JIT entry, compiled in jitkc-worker at plan build.
TEST_P(TestJitkcRmsNormOnDevice, TheEnginePlansAnUnfusedGraphOnAJitEntryThroughTheWorker)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    const Operands<hipdnn_data_sdk::types::half> operands(8, 4098);
    const auto kernel
        = planAndExecute(buildFlydslRmsNormGraph(DataType::HALF, {8, 4098}), operands);
    EXPECT_EQ(kernel.source.kind, KernelSourceKind::JITKC) << kernel.name;
    EXPECT_LE(operands.worstError(static_cast<double>(FLYDSL_TEST_EPSILON)), 2e-3);
}

// Runtime fusion: RMS norm + ReLU compiles in jitkc-worker at plan build, from the first ranked
// entry's knob vector, and matches the host reference with ReLU applied.
TEST_P(TestJitkcRmsNormOnDevice, TheEnginePlansAFusedGraphThroughTheWorker)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    const Operands<hipdnn_data_sdk::types::half> operands(8, 4096, FUSED_OUT_UID, /*relu=*/true);
    planAndExecute(fusedRmsNormReluGraph(DataType::HALF, {8, 4096}), operands);
    EXPECT_LE(operands.worstError(static_cast<double>(FLYDSL_TEST_EPSILON)), 2e-3);
}

INSTANTIATE_TEST_SUITE_P(Standard, TestJitkcRmsNormOnDevice, ::testing::Values(0));

#endif // HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
