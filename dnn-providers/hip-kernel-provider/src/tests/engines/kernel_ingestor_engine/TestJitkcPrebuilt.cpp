// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hip/hip_runtime_api.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <jitkc/jitkc.h>

#include "TestDescriptorRoot.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#ifdef HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR
#include "PackedKernelSource.hpp"
#endif

/**
 * @file TestJitkcPrebuilt.cpp
 * @brief The jitkc adapter's two UKD shapes: a `kpack` UKD carrying `jitkc_artifact` and
 *        `jitkc_descriptor` runs its shipped object for an unfused plan on its target and is
 *        JIT-compiled from its descriptor otherwise; a `jitkc` UKD is always JIT-compiled.
 *
 * Both use rownorm, a test kernel of jitkc (jitkc/tests/kernels/rownorm) that no engine ships.
 * The host cases read its descriptor from the jitkc source tree and never load code. The
 * device cases read the AOT rownorm KDP this build packed for the local arch into the jitkc
 * test fixture root (hkp_add_jitkc_test_fixtures, HkpJitkcAot.cmake), which no Container loads.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_plugin_sdk::ingestor::MatchContext;

/// A fusion request jitkc refuses (no such op), so its compile always fails and declines.
constexpr const char* FAILING_FUSION
    = R"({"schema":"jitkc.fusion/v0","hooks":{"y":[{"op":"no_such_op"}]}})";
/// A fusion request the rownorm descriptor serves.
constexpr const char* RELU_FUSION = R"({"schema":"jitkc.fusion/v0","hooks":{"y":[{"op":"relu"}]}})";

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
        const hipdnn_flatbuffers_sdk::data_objects::GraphT graph;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder, &graph));
        return builder;
    }

    flatbuffers::FlatBufferBuilder _builder;
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper _graph;
    DeviceProperties _properties;
    int _deviceId;
};

/// Problem values every rownorm knob vector serves (cols divides by every vec).
JitkcArgs rownormProblem()
{
    auto args = makeJitkcArgs();
    jitkcArgsSetInt(args.get(), "rows", 8);
    jitkcArgsSetInt(args.get(), "cols", 4096);
    return args;
}

hipdnnPluginStatus_t statusOf(const std::function<void()>& call)
{
    try
    {
        call();
    }
    catch(const HipdnnPluginException& e)
    {
        return e.getStatus();
    }
    return HIPDNN_PLUGIN_STATUS_SUCCESS;
}

#ifdef HKP_JITKC_TEST_KERNELS_DIR

/// The rownorm descriptor's directory in the jitkc source tree, or empty when this binary
/// runs without the source tree beside it.
std::filesystem::path rownormSourceDirectory()
{
    const std::filesystem::path directory
        = std::filesystem::path(HKP_JITKC_TEST_KERNELS_DIR) / "rownorm";
    return std::filesystem::is_regular_file(directory / "rownorm.jitkcd.json")
               ? directory
               : std::filesystem::path{};
}

#define SKIP_WITHOUT_ROWNORM_SOURCE(directory)                                 \
    do                                                                         \
    {                                                                          \
        if((directory).empty())                                                \
        {                                                                      \
            GTEST_SKIP() << "the jitkc source tree is not beside this binary"; \
        }                                                                      \
    } while(false)

/// A `jitkc` UKD: one knob vector of the rownorm descriptor. The KMD fields `jitkc_*` hold
/// their empty defaults, as the loader fills them for a JIT UKD.
KernelDefinition jitDefinition(const std::filesystem::path& directory, uint8_t id)
{
    KernelDefinition kernel;
    kernel.kernelId[0] = id;
    kernel.name = "rownorm.jit";
    kernel.source.kind = KernelSourceKind::JITKC;
    kernel.source.sourceFile = "rownorm.jitkcd.json";
    kernel.metadata = {{"dtype", std::string("f16")},
                       {"block", int64_t{256}},
                       {"vec", int64_t{4}},
                       {"jitkc_artifact", std::string()},
                       {"jitkc_descriptor", std::string()}};
    kernel.originDirectory = directory;
    kernel.treeRoot = directory.parent_path();
    return kernel;
}

/// A `kpack` UKD naming the rownorm descriptor through `jitkc_descriptor`, its artifact
/// compiled for @p target from @p artifactKnobs. The archive does not exist: no host case
/// loads code.
KernelDefinition aotDefinition(const std::filesystem::path& directory,
                               uint8_t id,
                               const std::string& target,
                               const nlohmann::json& artifactKnobs)
{
    const nlohmann::json artifact = {{"schema", "jitkc.artifact/v0"},
                                     {"symbol", "rownorm"},
                                     {"target", target},
                                     {"knobs", artifactKnobs}};
    KernelDefinition kernel;
    kernel.kernelId[0] = id;
    kernel.name = "rownorm.aot";
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = "../kpack/absent.kpack";
    kernel.source.symbol = "rownorm";
    kernel.metadata = {{"dtype", std::string("f16")},
                       {"block", int64_t{256}},
                       {"vec", int64_t{4}},
                       {"jitkc_artifact", artifact.dump()},
                       {"jitkc_descriptor", std::string("rownorm.jitkcd.json")}};
    kernel.originDirectory = directory;
    kernel.treeRoot = directory.parent_path();
    return kernel;
}

nlohmann::json defaultKnobs()
{
    return {{"dtype", "f16"}, {"block", 256}, {"vec", 4}};
}

TEST(TestJitkcPrebuilt, KpackEntryResolvesItsDescriptorThroughJitkcDescriptor)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    const auto problem = rownormProblem();

    EXPECT_EQ(checkJitkcMatch(context.get(),
                              aotDefinition(directory, 0x01, "gfx942", defaultKnobs()),
                              *problem),
              "");

    // The descriptor's constraints apply to the artifact's knobs: block 96 is not a
    // multiple of gfx942's wave size.
    auto badKnobs = defaultKnobs();
    badKnobs["block"] = 96;
    EXPECT_NE(checkJitkcMatch(
                  context.get(), aotDefinition(directory, 0x02, "gfx942", badKnobs), *problem),
              "");
}

TEST(TestJitkcPrebuilt, KpackEntryWithoutJitkcDescriptorIsRefused)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    auto kernel = aotDefinition(directory, 0x03, "gfx942", defaultKnobs());
    kernel.metadata["jitkc_descriptor"] = std::string();
    EXPECT_EQ(statusOf([&] { checkJitkcMatch(context.get(), kernel, *rownormProblem()); }),
              HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST(TestJitkcPrebuilt, DescriptorOutsideTheTreeIsRefused)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    auto kernel = aotDefinition(directory, 0x04, "gfx942", defaultKnobs());
    kernel.treeRoot = directory;
    kernel.metadata["jitkc_descriptor"] = std::string("../rownorm/../../outside.jitkcd.json");
    EXPECT_EQ(statusOf([&] { checkJitkcMatch(context.get(), kernel, *rownormProblem()); }),
              HIPDNN_PLUGIN_STATUS_INVALID_VALUE);

    auto jit = jitDefinition(directory, 0x05);
    jit.treeRoot = directory;
    jit.source.sourceFile = "../outside.jitkcd.json";
    EXPECT_EQ(statusOf([&] { checkJitkcMatch(context.get(), jit, *rownormProblem()); }),
              HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST(TestJitkcPrebuilt, MalformedArtifactIsRefused)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    for(const std::string& text :
        {std::string("not json"),
         std::string(R"({"symbol":"rownorm","target":"gfx942"})"),
         std::string(R"({"symbol":1,"target":"gfx942","knobs":{}})"),
         // A knob value jitkc has no setter for is refused, not
         // dropped from the vector.
         std::string(R"({"symbol":"rownorm","target":"gfx942",)"
                     R"("knobs":{"dtype":"f16","block":2.5,"vec":4}})"),
         std::string(R"({"symbol":"rownorm","target":"gfx942",)"
                     R"("knobs":{"dtype":"f16","block":[256],"vec":4}})")})
    {
        SCOPED_TRACE(text);
        auto kernel = aotDefinition(directory, 0x06, "gfx942", defaultKnobs());
        kernel.metadata["jitkc_artifact"] = text;
        EXPECT_EQ(statusOf([&] { checkJitkcMatch(context.get(), kernel, *rownormProblem()); }),
                  HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    }
}

/// Copies the rownorm descriptor and its kernel file into @p directory.
void copyRmsnormBundle(const std::filesystem::path& source, const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    for(const char* file : {"rownorm.jitkcd.json", "rownorm.jitkc"})
    {
        std::filesystem::copy_file(source / file, directory / file);
    }
}

// The jitkc descriptor path follows the kpack library's tree rule: a link inside the tree is
// refused, whether it leads out of the tree or stays in it, and a directory whose name only
// starts with two dots is inside the tree.
TEST(TestJitkcPrebuilt, DescriptorReachedThroughALinkIsRefused)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcprebuilt");
    const std::filesystem::path tree = scratch.path() / "tree";
    ASSERT_NO_THROW(copyRmsnormBundle(directory, tree / "real"));

    std::error_code error;
    std::filesystem::create_directory_symlink(tree / "real", tree / "inside", error);
    if(!error)
    {
        std::filesystem::create_directory_symlink(directory, tree / "outside", error);
    }
    if(error || !std::filesystem::is_symlink(tree / "inside"))
    {
        GTEST_SKIP() << "could not create a directory link here: " << error.message();
    }

    const Context context("gfx942");
    for(const char* through : {"inside", "outside"})
    {
        SCOPED_TRACE(through);
        auto kernel = aotDefinition(tree, 0x0D, "gfx942", defaultKnobs());
        kernel.originDirectory = tree;
        kernel.treeRoot = tree;
        kernel.metadata["jitkc_descriptor"] = std::string(through) + "/rownorm.jitkcd.json";
        EXPECT_EQ(statusOf([&] { checkJitkcMatch(context.get(), kernel, *rownormProblem()); }),
                  HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    }
}

TEST(TestJitkcPrebuilt, DotDotPrefixedDirectoryIsInsideTheTree)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcprebuilt");
    const std::filesystem::path tree = scratch.path() / "tree";
    ASSERT_NO_THROW(copyRmsnormBundle(directory, tree / "..bundle"));

    const Context context("gfx942");
    auto kernel = aotDefinition(tree, 0x0E, "gfx942", defaultKnobs());
    kernel.originDirectory = tree;
    kernel.treeRoot = tree;
    kernel.metadata["jitkc_descriptor"] = std::string("..bundle/rownorm.jitkcd.json");
    EXPECT_EQ(checkJitkcMatch(context.get(), kernel, *rownormProblem()), "");
}

// The descriptor path goes to jitkc as UTF-8: a tree under a directory the Windows ANSI code page
// cannot represent still loads.
TEST(TestJitkcPrebuilt, NonAsciiDirectoryLoads)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcprebuilt");
    const std::filesystem::path tree
        = scratch.path() / std::filesystem::path(u8"caf\u00e9-\u65e5\u672c");
    ASSERT_NO_THROW(copyRmsnormBundle(directory, tree / "bundle"));

    const Context context("gfx942");
    auto kernel = aotDefinition(tree, 0x0F, "gfx942", defaultKnobs());
    kernel.originDirectory = tree;
    kernel.treeRoot = tree;
    kernel.metadata["jitkc_descriptor"] = std::string("bundle/rownorm.jitkcd.json");
    EXPECT_EQ(checkJitkcMatch(context.get(), kernel, *rownormProblem()), "");
}

TEST(TestJitkcPrebuilt, JitkcFieldsAreAbsentFromEveryKey)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const auto aot = aotDefinition(directory, 0x07, "gfx942", defaultKnobs());
    const auto jit = jitDefinition(directory, 0x08);
    for(const char* fusion : {static_cast<const char*>(nullptr), RELU_FUSION})
    {
        for(const auto* kernel : {&aot, &jit})
        {
            const std::string key = computeJitkcCompileKey(*kernel, "gfx942", fusion);
            EXPECT_EQ(key.find("jitkc_"), std::string::npos) << key;
            EXPECT_EQ(key.find("schema\":\"jitkc.artifact"), std::string::npos) << key;
        }
        // The same descriptor, knob vector, target and fusion: one key, whichever shape.
        EXPECT_EQ(computeJitkcCompileKey(aot, "gfx942", fusion),
                  computeJitkcCompileKey(jit, "gfx942", fusion));
    }
}

TEST(TestJitkcPrebuilt, KeysSeparateFusionAndTarget)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const auto aot = aotDefinition(directory, 0x09, "gfx942", defaultKnobs());
    const std::string unfused = computeJitkcCompileKey(aot, "gfx942", nullptr);
    EXPECT_NE(unfused, computeJitkcCompileKey(aot, "gfx942", RELU_FUSION));
    EXPECT_NE(unfused, computeJitkcCompileKey(aot, "gfx950", nullptr));
    EXPECT_EQ(unfused.substr(unfused.size() - 5), "|none");
}

TEST(TestJitkcPrebuilt, TargetKeepsTheDevicesSrameccAndXnack)
{
    EXPECT_EQ(jitkcTargetOf("gfx942:sramecc+:xnack-"), "gfx942:sramecc+:xnack-");
    EXPECT_EQ(jitkcTargetOf("gfx90a:xnack+:sramecc-"), "gfx90a:sramecc-:xnack+");
    EXPECT_EQ(jitkcTargetOf("gfx950:sramecc+:xnack-:other"), "gfx950:sramecc+:xnack-");
    EXPECT_EQ(jitkcTargetOf("gfx908:xnack-"), "gfx908:xnack-");
    EXPECT_EQ(jitkcTargetOf("gfx1201"), "gfx1201");
    EXPECT_EQ(deviceJitkcTarget(Context("gfx942:sramecc+:xnack-").get()), "gfx942:sramecc+:xnack-");

    // A kpack entry built for the processor still runs prebuilt on a device reporting features,
    // and the descriptor's checks read the processor's facts.
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942:sramecc+:xnack-");
    EXPECT_EQ(checkJitkcMatch(context.get(),
                              aotDefinition(directory, 0x0a, "gfx942", defaultKnobs()),
                              *rownormProblem()),
              "");
    auto badKnobs = defaultKnobs();
    badKnobs["block"] = 96;
    EXPECT_NE(checkJitkcMatch(context.get(),
                              aotDefinition(directory, 0x0b, "gfx942", badKnobs),
                              *rownormProblem()),
              "");
    const auto jit = jitDefinition(directory, 0x0c);
    EXPECT_NE(computeJitkcCompileKey(jit, "gfx942", nullptr),
              computeJitkcCompileKey(jit, "gfx942:sramecc+:xnack-", nullptr));
}

TEST(TestJitkcPrebuilt, ArtifactKnobsAreTheKnobVector)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    // The UKD's metadata holds a subset of the vector the object was compiled from; the key
    // and the JIT compile use the artifact's full vector.
    auto knobs = defaultKnobs();
    knobs["block"] = 512;
    const auto aot = aotDefinition(directory, 0x0A, "gfx942", knobs);
    const std::string key = computeJitkcCompileKey(aot, "gfx942", nullptr);
    EXPECT_NE(key.find("\"block\":512"), std::string::npos) << key;
    EXPECT_EQ(key.find("\"block\":256"), std::string::npos) << key;
}

/// A `jitkc` UKD whose source names its own knob vector: the rownorm defaults with @p block.
KernelDefinition
    explicitKnobsDefinition(const std::filesystem::path& directory, uint8_t id, int64_t block)
{
    auto kernel = jitDefinition(directory, id);
    kernel.source.knobs = {{"dtype", std::string("f16")}, {"block", block}, {"vec", int64_t{4}}};
    return kernel;
}

TEST(TestJitkcPrebuilt, ExplicitKnobsOverrideTheMetadata)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    const auto problem = rownormProblem();

    // The metadata's block 96 is not one of the descriptor's block values; the source's own
    // knobs say 512, and those are the vector that is checked and keyed.
    auto kernel = explicitKnobsDefinition(directory, 0x0F, 512);
    kernel.metadata["block"] = int64_t{96};
    EXPECT_EQ(checkJitkcMatch(context.get(), kernel, *problem), "");
    const std::string key = computeJitkcCompileKey(kernel, "gfx942", nullptr);
    EXPECT_NE(key.find("\"block\":512"), std::string::npos) << key;
    EXPECT_EQ(key.find("\"block\":96"), std::string::npos) << key;

    kernel.source.knobs.clear();
    EXPECT_NE(checkJitkcMatch(context.get(), kernel, *problem), "");
}

TEST(TestJitkcPrebuilt, ExplicitKnobsSeparateCompileKeys)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    // Equal metadata, different knob vectors: two compiles.
    const auto block256 = explicitKnobsDefinition(directory, 0x10, 256);
    const auto block512 = explicitKnobsDefinition(directory, 0x11, 512);
    ASSERT_TRUE(block256.metadata == block512.metadata);
    EXPECT_NE(computeJitkcCompileKey(block256, "gfx942", nullptr),
              computeJitkcCompileKey(block512, "gfx942", nullptr));
    // The same vector spelled as knobs or as metadata is one compile.
    EXPECT_EQ(computeJitkcCompileKey(block256, "gfx942", nullptr),
              computeJitkcCompileKey(jitDefinition(directory, 0x12), "gfx942", nullptr));
}

// Explicit knobs are strict: a name the descriptor does not declare, or a value jitkc has no
// setter for, refuses the kernel. The same field in the metadata is a graph-matching fact
// and is skipped.
TEST(TestJitkcPrebuilt, ExplicitKnobTheDescriptorCannotTakeIsRefused)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    const auto problem = rownormProblem();

    auto lenient = jitDefinition(directory, 0x13);
    lenient.metadata["no_such_knob"] = int64_t{1};
    EXPECT_EQ(checkJitkcMatch(context.get(), lenient, *problem), "");

    auto undeclared = explicitKnobsDefinition(directory, 0x14, 256);
    undeclared.source.knobs["no_such_knob"] = int64_t{1};
    const std::string reason = checkJitkcMatch(context.get(), undeclared, *problem);
    EXPECT_NE(reason.find("no_such_knob"), std::string::npos) << reason;
    EXPECT_NE(reason.find("rownorm.jit"), std::string::npos) << reason;
    // Declined before any compile starts.
    EXPECT_EQ(statusOf([&] { loadJitkcKernel(context.get(), undeclared, nullptr); }),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);

    auto mistyped = explicitKnobsDefinition(directory, 0x15, 256);
    mistyped.source.knobs["block"] = 2.5;
    const std::string typeReason = checkJitkcMatch(context.get(), mistyped, *problem);
    EXPECT_NE(typeReason.find("knob 'block'"), std::string::npos) << typeReason;
}

// A fused compile that fails declines that fused plan only: the same entry still matches
// unfused graphs (it runs prebuilt on its target), and the unfused key of its knob vector
// is not marked failed.
TEST(TestJitkcPrebuilt, FusedFailureLeavesTheUnfusedMatch)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    const auto aot = aotDefinition(directory, 0x0B, "gfx942", defaultKnobs());
    const auto problem = rownormProblem();

    EXPECT_EQ(statusOf([&] { loadJitkcKernel(context.get(), aot, FAILING_FUSION); }),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
    // Remembered under the fused key: the second attempt declines without compiling.
    EXPECT_EQ(statusOf([&] { loadJitkcKernel(context.get(), aot, FAILING_FUSION); }),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);

    EXPECT_EQ(checkJitkcMatch(context.get(), aot, *problem), "");
    // The JIT twin shares the unfused key, which the fused failure did not touch.
    EXPECT_EQ(checkJitkcMatch(context.get(), jitDefinition(directory, 0x0C), *problem), "");
}

// When no compile worker is present, JIT-requiring and fused matches decline up front during
// applicability (via jitkcContextJitAvailable) and loadJitkcKernel declines with NOT_APPLICABLE,
// while unfused prebuilt AOT entries for the device target remain applicable.
TEST(TestJitkcPrebuilt, MissingWorkerDeclinesJitAndFusedButKeepsPrebuilt)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const bool hadWorkerBefore = jitkcWorkerUnavailableReason().empty();
    {
        const std::string missingPath = (directory / "nonexistent-jitkc-worker").string();
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter missingWorker(
            "JITKC_WORKER_PATH", missingPath);
        const Context context("gfx942");
        const auto problem = rownormProblem();
        const auto aotSameArch = aotDefinition(directory, 0x20, "gfx942", defaultKnobs());
        const auto aotOtherArch = aotDefinition(directory, 0x21, "gfx950", defaultKnobs());
        const auto jitOnly = jitDefinition(directory, 0x22);

        const std::string unavailable = jitkcWorkerUnavailableReason();
        EXPECT_NE(unavailable.find("nonexistent-jitkc-worker"), std::string::npos) << unavailable;
        EXPECT_EQ(checkJitkcMatch(context.get(), aotSameArch, *problem, /*requiresJit=*/false), "");
        EXPECT_NE(checkJitkcMatch(context.get(), aotSameArch, *problem, /*requiresJit=*/true), "");
        EXPECT_NE(checkJitkcMatch(context.get(), aotOtherArch, *problem, /*requiresJit=*/false),
                  "");
        EXPECT_NE(checkJitkcMatch(context.get(), jitOnly, *problem, /*requiresJit=*/false), "");
        EXPECT_EQ(statusOf([&] { loadJitkcKernel(context.get(), aotSameArch, RELU_FUSION); }),
                  HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
    }
    if(hadWorkerBefore)
    {
        EXPECT_EQ(jitkcWorkerUnavailableReason(), "");
    }
}

// HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1 (the jitkc integration lanes' environment): a missing worker
// is not a decline. JIT and fused matches are accepted, and the plan build's compile then fails
// (NOT_APPLICABLE after acceptance, which an engine-pinned lane reports as a failure).
TEST(TestJitkcPrebuilt, MissingWorkerWithRequireJitMatchesAndFailsAtPlanBuild)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const std::string missingPath = (directory / "nonexistent-jitkc-worker-required").string();
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter missingWorker(
        "JITKC_WORKER_PATH", missingPath);
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter requireJit(
        "HIPKERNELPROVIDER_JITKC_REQUIRE_JIT", "1");
    const Context context("gfx942");
    const auto problem = rownormProblem();
    const auto aotSameArch = aotDefinition(directory, 0x23, "gfx942", defaultKnobs());
    const auto jitOnly = jitDefinition(directory, 0x24);

    EXPECT_NE(jitkcWorkerUnavailableReason(), "");
    EXPECT_EQ(checkJitkcMatch(context.get(), aotSameArch, *problem, /*requiresJit=*/true), "");
    EXPECT_EQ(checkJitkcMatch(context.get(), jitOnly, *problem, /*requiresJit=*/false), "");
    EXPECT_EQ(statusOf([&] { loadJitkcKernel(context.get(), aotSameArch, RELU_FUSION); }),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
}

// Even when a file exists at JITKC_WORKER_PATH (and is executable on POSIX), jitkcContextJitAvailable
// detects that it cannot start as a compile worker, so applicability and loadJitkcKernel both
// decline JIT/fused entries while unfused prebuilt AOT entries remain applicable.
TEST(TestJitkcPrebuilt, UnrunnableWorkerFileDeclinesJitAndFusedButKeepsPrebuilt)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcunrunnable");
    const std::filesystem::path dummyWorker
        = scratch.path() / hipdnn_data_sdk::utilities::getExecutableName("dummy-jitkc-worker");
    {
        std::ofstream out(dummyWorker);
        ASSERT_TRUE(out.is_open());
        out << "not a jitkc worker\n";
    }
#ifndef _WIN32
    std::filesystem::permissions(
        dummyWorker, std::filesystem::perms::owner_exec, std::filesystem::perm_options::add);
#endif

    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter badWorker(
        "JITKC_WORKER_PATH", dummyWorker.string());
    const Context context("gfx942");
    const auto problem = rownormProblem();
    const auto aotSameArch = aotDefinition(directory, 0x23, "gfx942", defaultKnobs());
    const auto aotOtherArch = aotDefinition(directory, 0x24, "gfx950", defaultKnobs());
    const auto jitOnly = jitDefinition(directory, 0x25);

    const std::string unavailable = jitkcWorkerUnavailableReason();
    EXPECT_FALSE(unavailable.empty());
    EXPECT_EQ(checkJitkcMatch(context.get(), aotSameArch, *problem, /*requiresJit=*/false), "");
    EXPECT_NE(checkJitkcMatch(context.get(), aotSameArch, *problem, /*requiresJit=*/true), "");
    EXPECT_NE(checkJitkcMatch(context.get(), aotOtherArch, *problem, /*requiresJit=*/false), "");
    EXPECT_NE(checkJitkcMatch(context.get(), jitOnly, *problem, /*requiresJit=*/false), "");
    EXPECT_EQ(statusOf([&] { loadJitkcKernel(context.get(), aotSameArch, RELU_FUSION); }),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
}

// A worker spawn failure during loadJitkcKernel() records worker unavailability for the active
// JITKC_WORKER_PATH without poisoning per-kernel failure state, so restoring JITKC_WORKER_PATH
// leaves the unfused JIT compile key eligible again.
TEST(TestJitkcPrebuilt, SpawnFailureRecordsWorkerUnavailabilityWithoutPoisoningKey)
{
    const auto directory = rownormSourceDirectory();
    SKIP_WITHOUT_ROWNORM_SOURCE(directory);
    const bool hadWorkerBefore = jitkcWorkerUnavailableReason().empty();
    const Context context("gfx942");
    const auto problem = rownormProblem();
    const auto jitOnly = jitDefinition(directory, 0x26);
    {
        const std::string missingPath
            = (directory / "nonexistent-jitkc-worker-spawn-recovery").string();
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter missingWorker(
            "JITKC_WORKER_PATH", missingPath);

        // Do not call jitkcWorkerUnavailableReason() first: compileEntry() must populate
        // workerAvailability on JITKC_FAILURE_SPAWN without inserting into failed compile keys.
        EXPECT_EQ(statusOf([&] { loadJitkcKernel(context.get(), jitOnly, nullptr); }),
                  HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
        EXPECT_FALSE(jitkcWorkerUnavailableReason().empty());
        const std::string duringMatch
            = checkJitkcMatch(context.get(), jitOnly, *problem, /*requiresJit=*/false);
        EXPECT_FALSE(duringMatch.empty());
        EXPECT_EQ(duringMatch.find("an earlier JIT compile of this kernel failed"),
                  std::string::npos)
            << duringMatch;
    }
    const std::string afterMatch
        = checkJitkcMatch(context.get(), jitOnly, *problem, /*requiresJit=*/false);
    EXPECT_EQ(afterMatch.find("an earlier JIT compile of this kernel failed"), std::string::npos)
        << afterMatch;
    if(hadWorkerBefore)
    {
        EXPECT_EQ(afterMatch, "");
    }
}

#endif // HKP_JITKC_TEST_KERNELS_DIR

#ifdef HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR

/// The device cases: the first AOT rownorm UKD this build packed for device 0's arch.
class TestJitkcPrebuiltOnDevice : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, 0), hipSuccess);
        _deviceArch = properties.gcnArchName;
        _arch = std::string(hipdnn_plugin_sdk::stripArchFeatures(_deviceArch));

        const auto shard
            = testing::descriptorSetRoot(HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR) / _arch;
        const auto directory = shard / "jitkc" / "rownorm";
        const std::string kdp = "rownorm." + _arch + ".kdp.json";
        if(!std::filesystem::is_regular_file(directory / kdp))
        {
#ifdef HKP_JITKC_AOT_ARCHS_ROWNORM
            // An arch the rownorm catalog is built for must have its packed objects: their
            // absence is a packing regression, not an arch this build does not target.
            const std::string built = std::string(",") + HKP_JITKC_AOT_ARCHS_ROWNORM + ",";
            if(built.find("," + _arch + ",") != std::string::npos)
            {
                GTEST_FAIL() << "the rownorm AOT catalog is built for " << _arch << " ("
                             << HKP_JITKC_AOT_ARCHS_ROWNORM << "), but " << (directory / kdp)
                             << " is missing";
            }
#endif
            GTEST_SKIP() << "this build packed no AOT rownorm objects for " << _arch
                         << " (not an arch the rownorm test catalog is built for)";
        }
        ASSERT_NO_FATAL_FAILURE(testing::readPackedKernelDefinition(shard, kdp, _kernel));
        _context.emplace(_deviceArch);
        ASSERT_EQ(_kernel.source.kind, KernelSourceKind::KPACK);
        ASSERT_FALSE(_kernel.getStringMetadata("jitkc_artifact").empty());
        ASSERT_FALSE(_kernel.getStringMetadata("jitkc_descriptor").empty());
    }

    MatchContext context() const
    {
        return _context->get();
    }

    /// The UKD as packed, under another id so no earlier case's memo answers for it.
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

    std::string _deviceArch;
    std::string _arch;
    KernelDefinition _kernel;
    std::optional<Context> _context;
};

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

/// Checks that jitkc's compile worker can start. Fails loudly when JIT is unavailable unless
/// JITKC_TEST_ALLOW_NO_JIT=1 is explicitly set (matching jitkc/tests/common/test_util.h).
void requireJit()
{
    const std::string unavailable = jitkcWorkerUnavailableReason();
    if(unavailable.empty())
    {
        return;
    }
    if(hipdnn_data_sdk::utilities::getEnv("JITKC_TEST_ALLOW_NO_JIT") == "1")
    {
        GTEST_SKIP() << "JIT unavailable (JITKC_TEST_ALLOW_NO_JIT=1): " << unavailable;
    }
    FAIL() << "JIT unavailable (set JITKC_TEST_ALLOW_NO_JIT=1 to skip): " << unavailable;
}

TEST_F(TestJitkcPrebuiltOnDevice, UnfusedPlanRunsTheShippedObject)
{
    const auto kernel = variant(0x01);
    EXPECT_EQ(checkJitkcMatch(context(), kernel, *rownormProblem()), "");
    std::optional<JitkcLoadedKernel> loaded;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(loaded->prebuilt);
    EXPECT_EQ(std::string(jitkcArtifactSymbol(loaded->artifact.get())), kernel.source.symbol);

    // Memoized per (UKD id, target): a second load answers from the memo.
    std::optional<JitkcLoadedKernel> again;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, again), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(again->prebuilt);
    EXPECT_EQ(again->artifact, loaded->artifact);

    // The adapter's cache reset forgets the prebuilt artifact: the next load reads the
    // object again and builds a new one. The plan holding the old one keeps it.
    resetJitkcPrebuiltCaches();
    std::optional<JitkcLoadedKernel> reloaded;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, reloaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(reloaded->prebuilt);
    EXPECT_NE(reloaded->artifact, loaded->artifact);
    EXPECT_EQ(std::string(jitkcArtifactSymbol(loaded->artifact.get())), kernel.source.symbol);
}

TEST_F(TestJitkcPrebuiltOnDevice, FusedPlanJitCompilesTheArtifactKnobs)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    if(IsSkipped())
    {
        return;
    }
    std::optional<JitkcLoadedKernel> loaded;
    ASSERT_EQ(tryLoad(context(), variant(0x02), RELU_FUSION, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_FALSE(loaded->prebuilt);
    const auto metadata = nlohmann::json::parse(jitkcArtifactMetadataJson(loaded->artifact.get()));
    EXPECT_EQ(metadata.at("knobs"), artifactKnobs());
}

TEST_F(TestJitkcPrebuiltOnDevice, AnotherTargetsArtifactIsNotPrebuilt)
{
    ASSERT_NO_FATAL_FAILURE(requireJit());
    if(IsSkipped())
    {
        return;
    }
    auto kernel = variant(0x03);
    auto artifact = nlohmann::json::parse(kernel.getStringMetadata("jitkc_artifact"));
    artifact["target"] = _arch == "gfx942" ? "gfx950" : "gfx942";
    kernel.metadata["jitkc_artifact"] = artifact.dump();
    std::optional<JitkcLoadedKernel> loaded;
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_FALSE(loaded->prebuilt);
}

TEST_F(TestJitkcPrebuiltOnDevice, CorruptObjectIsRefused)
{
    auto kernel = variant(0x04);
    kernel.source.sha256 = std::string(64, '0');
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_F(TestJitkcPrebuiltOnDevice, ArgumentLayoutMismatchIsRefused)
{
    auto kernel = variant(0x05);
    ASSERT_FALSE(kernel.source.signature.empty());
    kernel.source.signature.pop_back();
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_F(TestJitkcPrebuiltOnDevice, SymbolMismatchIsRefused)
{
    auto kernel = variant(0x06);
    auto artifact = nlohmann::json::parse(kernel.getStringMetadata("jitkc_artifact"));
    artifact["symbol"] = "not_the_shipped_symbol";
    kernel.metadata["jitkc_artifact"] = artifact.dump();
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST_F(TestJitkcPrebuiltOnDevice, FusedFailureThenUnfusedStillRunsPrebuilt)
{
    const auto kernel = variant(0x07);
    std::optional<JitkcLoadedKernel> loaded;
    EXPECT_EQ(tryLoad(context(), kernel, FAILING_FUSION, loaded),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
    EXPECT_EQ(checkJitkcMatch(context(), kernel, *rownormProblem()), "");
    ASSERT_EQ(tryLoad(context(), kernel, nullptr, loaded), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(loaded->prebuilt);
}

#endif // HIPKERNELPROVIDER_JITKC_FIXTURES_RELDIR

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
