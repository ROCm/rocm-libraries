// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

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
#include "engines/jitkc/adapter/JitkcKernelCode.hpp"

/**
 * @file TestJitkcPrebuilt.cpp
 * @brief The jitkc adapter's two UKD shapes: a `kpack` UKD carrying `jitkc_artifact` and
 *        `jitkc_descriptor` runs its shipped object for an unfused plan on its target and is
 *        JIT-compiled from its descriptor otherwise; a `jitkc` UKD is always JIT-compiled.
 *
 * These host cases use rownorm, a test kernel of jitkc that no engine ships, from the copy of the
 * jitkc package's test kernels the provider stages beside this binary (HKP_JITKC_TEST_DATA_RELDIR,
 * cmake/HkpJitkc.cmake), and never load code. The device cases run on jitkc:rmsnorm's objects in the product root
 * (TestJitkcRmsNorm.cpp).
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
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

std::string takeDiagText(jitkcDiag_t* diag)
{
    std::string text = diag != nullptr ? jitkcDiagMessage(diag) : "";
    jitkcDiagDestroy(diag);
    return text;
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

#ifdef HKP_JITKC_TEST_DATA_RELDIR

/// The directory of the rownorm descriptor staged beside this binary, in the build tree and in an
/// install alike.
std::filesystem::path rownormSourceDirectory()
{
    return hip_kernel_provider::testing::descriptorSetRoot(HKP_JITKC_TEST_DATA_RELDIR)
           / "test_kernels" / "rownorm";
}

/// The staged copy is part of the test binary's data: without it the binary is installed wrong.
#define REQUIRE_ROWNORM_SOURCE(directory)                                                    \
    do                                                                                       \
    {                                                                                        \
        if(!std::filesystem::is_regular_file((directory) / "rownorm.jitkcd.json"))           \
        {                                                                                    \
            GTEST_FAIL() << "the rownorm test kernel staged beside this binary is missing: " \
                         << (directory);                                                     \
        }                                                                                    \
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    auto kernel = aotDefinition(directory, 0x03, "gfx942", defaultKnobs());
    kernel.metadata["jitkc_descriptor"] = std::string();
    EXPECT_EQ(statusOf([&] { checkJitkcMatch(context.get(), kernel, *rownormProblem()); }),
              HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
}

TEST(TestJitkcPrebuilt, DescriptorOutsideTheTreeIsRefused)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
    const auto aot = aotDefinition(directory, 0x09, "gfx942", defaultKnobs());
    const std::string unfused = computeJitkcCompileKey(aot, "gfx942", nullptr);
    EXPECT_NE(unfused, computeJitkcCompileKey(aot, "gfx942", RELU_FUSION));
    EXPECT_NE(unfused, computeJitkcCompileKey(aot, "gfx950", nullptr));
    EXPECT_EQ(unfused.substr(unfused.size() - 5), "|none");
}

TEST(TestJitkcPrebuilt, ArtifactKnobsAreTheKnobVector)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    // The UKD's metadata holds a subset of the vector the object was compiled from; the key
    // and the JIT compile use the artifact's full vector.
    auto knobs = defaultKnobs();
    knobs["block"] = 512;
    const auto aot = aotDefinition(directory, 0x0A, "gfx942", knobs);
    const std::string key = computeJitkcCompileKey(aot, "gfx942", nullptr);
    EXPECT_NE(key.find("\"block\":512"), std::string::npos) << key;
    EXPECT_EQ(key.find("\"block\":256"), std::string::npos) << key;
}
// A fused compile that fails declines that fused plan only: the same entry still matches
// unfused graphs (it runs prebuilt on its target), and the unfused key of its knob vector
// is not marked failed.
TEST(TestJitkcPrebuilt, FusedFailureLeavesTheUnfusedMatch)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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
    REQUIRE_ROWNORM_SOURCE(directory);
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

// A `jitkc_artifact` nested past jitkc's 64 levels is refused before it is parsed: a refusal
// message dumps the offending knob value, and a recursive dump of a value nested 200,000 levels
// deep would overflow the native stack.
TEST(TestJitkcPrebuilt, DeeplyNestedArtifactIsRefusedBeforeItIsParsed)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    constexpr size_t DEPTH = 200000;
    auto kernel = aotDefinition(directory, 0x30, "gfx942", defaultKnobs());
    kernel.metadata["jitkc_artifact"]
        = std::string(R"({"schema":"jitkc.artifact/v0","symbol":"rownorm","target":"gfx942",)")
          + R"("knobs":{"block":)" + std::string(DEPTH, '[') + std::string(DEPTH, ']') + "}}";
    std::string message;
    try
    {
        checkJitkcMatch(context.get(), kernel, *rownormProblem());
    }
    catch(const HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        message = e.what();
    }
    EXPECT_NE(message.find("nests deeper than 64 levels"), std::string::npos) << message;

    // 64 levels are within the bound: the knob is refused for its value, not its depth.
    kernel.kernelId[1] = 0x31;
    kernel.metadata["jitkc_artifact"]
        = std::string(R"({"schema":"jitkc.artifact/v0","symbol":"rownorm","target":"gfx942",)")
          + R"("knobs":{"block":)" + std::string(62, '[') + std::string(62, ']') + "}}";
    message.clear();
    try
    {
        checkJitkcMatch(context.get(), kernel, *rownormProblem());
    }
    catch(const HipdnnPluginException& e)
    {
        message = e.what();
    }
    EXPECT_NE(message.find("which is not a string, an integer or a bool"), std::string::npos)
        << message;
}

/// rownorm compiled in jitkc-worker for gfx942 at its default knobs (no GPU).
std::shared_ptr<jitkcArtifact_t> compileRownorm(const std::filesystem::path& directory)
{
    jitkcContext_t* ctx = nullptr;
    EXPECT_EQ(jitkcContextCreate(nullptr, &ctx), JITKC_STATUS_SUCCESS);
    const std::shared_ptr<jitkcContext_t> context(ctx, &jitkcContextDestroy);
    jitkcKernel_t* k = nullptr;
    jitkcDiag_t* diag = nullptr;
    const auto path = (directory / "rownorm.jitkcd.json").string();
    if(jitkcKernelLoadFile(ctx, path.c_str(), &k, &diag) != JITKC_STATUS_SUCCESS)
    {
        ADD_FAILURE() << "rownorm does not load: " << takeDiagText(diag);
        return nullptr;
    }
    const std::shared_ptr<jitkcKernel_t> kernel(k, &jitkcKernelDestroy);
    jitkcKnobs_t* kn = nullptr;
    EXPECT_EQ(jitkcKnobsCreate(k, &kn), JITKC_STATUS_SUCCESS);
    const std::shared_ptr<jitkcKnobs_t> knobs(kn, &jitkcKnobsDestroy);
    jitkcCompileOptions_t options{};
    options.structSize = sizeof(options);
    jitkcArtifact_t* artifact = nullptr;
    diag = nullptr;
    if(jitkcCompile(ctx, k, kn, "gfx942", &options, &artifact, &diag) != JITKC_STATUS_SUCCESS)
    {
        ADD_FAILURE() << "rownorm does not compile: " << takeDiagText(diag);
        return nullptr;
    }
    // The artifact keeps the context it was compiled in alive.
    return {artifact, [context](jitkcArtifact_t* a) { jitkcArtifactDestroy(a); }};
}

// A signature entry of size 0 is no argument layout of a compiled kernel. The SDK accepts any
// size, and a size of 0 would otherwise be an alignment of 0.
TEST(TestJitkcPrebuilt, AZeroSizeSignatureEntryIsNoArgumentLayout)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const auto artifact = compileRownorm(directory);
    ASSERT_NE(artifact, nullptr);
    // rownorm's arguments: x, gamma, y (pointers), rows, cols (i32), eps (f32).
    const std::vector<KernelArgument> signature{{"global_buffer", 8, 0, "x"},
                                                {"global_buffer", 8, 0, "gamma"},
                                                {"global_buffer", 8, 0, "y"},
                                                {"by_value", 4, 0, "rows"},
                                                {"by_value", 4, 0, "cols"},
                                                {"by_value", 4, 0, "eps"}};
    EXPECT_TRUE(hasArgumentLayout(*artifact, signature));
    for(const size_t at : {size_t{0}, size_t{4}})
    {
        auto zero = signature;
        zero[at].size = 0;
        EXPECT_FALSE(hasArgumentLayout(*artifact, zero)) << "argument " << at;
    }
}

// ---------------------------------------------------------------------------------------------
// Generic targets (the plugin SDK's table): an instance compiles for exactly the target it
// declares. A gfx11-generic object runs as it is on any member; a gfx11-generic JIT entry compiles
// for gfx11-generic, never for the member it runs on.
// ---------------------------------------------------------------------------------------------

/// The message of the HipdnnPluginException @p call throws, or empty.
std::string exceptionText(const std::function<void()>& call)
{
    try
    {
        call();
    }
    catch(const HipdnnPluginException& e)
    {
        return e.what();
    }
    return {};
}

// A gfx11-generic object on a simulated gfx1101: it is the device's shipped object, and an
// unfused match needs no compile, so it matches with no compile worker at all. On a processor
// outside gfx11-generic it is not shipped, and its match needs the (missing) worker.
TEST(TestJitkcPrebuilt, AGenericObjectRunsPrebuiltOnAMemberWithoutCompiling)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter missingWorker(
        "JITKC_WORKER_PATH", (directory / "nonexistent-jitkc-worker-generic").string());
    const auto problem = rownormProblem();
    const auto generic = aotDefinition(directory, 0x30, "gfx11-generic", defaultKnobs());

    for(const char* member : {"gfx1101", "gfx1151", "gfx1101:xnack-"})
    {
        SCOPED_TRACE(member);
        const Context context(member);
        EXPECT_TRUE(isJitkcShippedFor(context.get(), generic));
        EXPECT_FALSE(isJitkcProcessorSpecificFor(context.get(), generic));
        EXPECT_EQ(jitkcInstanceTarget(context.get(), generic), "gfx11-generic");
        EXPECT_EQ(checkJitkcMatch(context.get(), generic, *problem, /*requiresJit=*/false), "");
    }
    for(const char* other : {"gfx1201", "gfx942"})
    {
        SCOPED_TRACE(other);
        const Context context(other);
        EXPECT_FALSE(isJitkcShippedFor(context.get(), generic));
        EXPECT_NE(checkJitkcMatch(context.get(), generic, *problem, /*requiresJit=*/false), "");
    }
}

// A JIT entry whose `jitkc_target` is gfx11-generic, staged into the gfx1101 shard (its `arch`
// the processor), on gfx1101: its instance target, its compile key and the compile itself are
// gfx11-generic. The compile is made to fail (a fusion jitkc refuses) so no code loads; its
// diagnostic names the target the worker was asked to compile for.
TEST(TestJitkcPrebuilt, AGenericJitEntryCompilesForTheGenericTarget)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const Context context("gfx1101");
    auto jit = jitDefinition(directory, 0x31);
    jit.arch = {"gfx1101"};
    jit.metadata["jitkc_target"] = std::string("gfx11-generic");

    const std::string target = jitkcInstanceTarget(context.get(), jit);
    EXPECT_EQ(target, "gfx11-generic");
    EXPECT_FALSE(isJitkcProcessorSpecificFor(context.get(), jit));
    const std::string key = computeJitkcCompileKey(jit, target, nullptr);
    EXPECT_NE(key.find("|gfx11-generic|"), std::string::npos) << key;
    EXPECT_EQ(key.find("gfx1101"), std::string::npos) << key;
    EXPECT_EQ(key.find("jitkc_target"), std::string::npos) << key;
    EXPECT_EQ(checkJitkcMatch(context.get(), jit, *rownormProblem()), "");

    const std::string why
        = exceptionText([&] { loadJitkcKernel(context.get(), jit, FAILING_FUSION); });
    EXPECT_NE(why.find(" on gfx11-generic"), std::string::npos) << why;
    EXPECT_EQ(why.find("gfx1101"), std::string::npos) << why;

    // Another member compiles for the same target, so the members share one compile key and object.
    const Context other("gfx1151:xnack-");
    EXPECT_EQ(jitkcInstanceTarget(other.get(), jit), "gfx11-generic");
}

// A JIT entry whose `jitkc_target` the device cannot run (another family's generic target,
// another processor, an unknown target) is declined with the reason, and never compiled.
TEST(TestJitkcPrebuilt, AJitTargetNotContainingTheDeviceIsDeclined)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const Context context("gfx1101");
    for(const char* declared : {"gfx12-generic", "gfx1100", "gfx942", "gfx9999"})
    {
        SCOPED_TRACE(declared);
        auto jit = jitDefinition(directory, 0x35);
        jit.metadata["jitkc_target"] = std::string(declared);
        const std::string why = checkJitkcMatch(context.get(), jit, *rownormProblem());
        EXPECT_NE(why.find("jitkc_target '" + std::string(declared) + "'"), std::string::npos)
            << why;
        EXPECT_NE(why.find("'gfx1101'"), std::string::npos) << why;
        try
        {
            loadJitkcKernel(context.get(), jit, nullptr);
            ADD_FAILURE() << "loadJitkcKernel compiled an entry for " << declared;
        }
        catch(const HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);
            EXPECT_NE(std::string(e.what()).find("jitkc_target"), std::string::npos) << e.what();
        }
    }
}

// A fused plan of a prebuilt gfx11-generic entry compiles for gfx11-generic too.
TEST(TestJitkcPrebuilt, AFusedGenericObjectCompilesForTheGenericTarget)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const Context context("gfx1101");
    const auto generic = aotDefinition(directory, 0x32, "gfx11-generic", defaultKnobs());
    const std::string why
        = exceptionText([&] { loadJitkcKernel(context.get(), generic, FAILING_FUSION); });
    EXPECT_NE(why.find(" on gfx11-generic"), std::string::npos) << why;
    EXPECT_EQ(why.find("gfx1101"), std::string::npos) << why;
}

// A JIT entry without `jitkc_target` (or with it empty, the KMD default) compiles for the
// device's processor, whatever its `arch` names: the compile target is never taken from `arch`.
// A `jitkc_target` naming the processor is the processor too.
TEST(TestJitkcPrebuilt, AJitEntryWithoutAJitkcTargetCompilesForTheProcessor)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const Context context("gfx1101");
    auto generic = jitDefinition(directory, 0x33);
    generic.arch = {"gfx11-generic"};
    EXPECT_EQ(jitkcInstanceTarget(context.get(), generic), "gfx1101");
    EXPECT_TRUE(isJitkcProcessorSpecificFor(context.get(), generic));
    const std::string key = computeJitkcCompileKey(generic, "gfx1101", nullptr);
    EXPECT_NE(key.find("|gfx1101|"), std::string::npos) << key;
    const std::string why
        = exceptionText([&] { loadJitkcKernel(context.get(), generic, FAILING_FUSION); });
    EXPECT_NE(why.find(" on gfx1101"), std::string::npos) << why;
    EXPECT_EQ(why.find("gfx11-generic"), std::string::npos) << why;

    auto empty = jitDefinition(directory, 0x34);
    empty.metadata["jitkc_target"] = std::string();
    EXPECT_EQ(jitkcInstanceTarget(context.get(), empty), "gfx1101");
    auto processor = jitDefinition(directory, 0x36);
    processor.metadata["jitkc_target"] = std::string("gfx1101");
    EXPECT_EQ(jitkcInstanceTarget(context.get(), processor), "gfx1101");
    EXPECT_TRUE(isJitkcProcessorSpecificFor(context.get(), processor));
}

/// Expects @p kernel declined at match and at plan build, with a reason naming the kernel and
/// @p field: it never compiles with the descriptor's default in the field's place. The plan
/// build asks for a fusion jitkc refuses, so an entry wrongly accepted fails in the compiler
/// (another reason) and no code ever loads.
void expectKnobRefused(const KernelDefinition& kernel, const std::string& field)
{
    const Context context("gfx942");
    const std::string why = checkJitkcMatch(context.get(), kernel, *rownormProblem());
    EXPECT_NE(why.find(field), std::string::npos) << why;
    EXPECT_NE(why.find(kernel.name), std::string::npos) << why;
    try
    {
        loadJitkcKernel(context.get(), kernel, FAILING_FUSION);
        ADD_FAILURE() << "loadJitkcKernel accepted " << field;
    }
    catch(const HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE) << e.what();
        EXPECT_NE(std::string(e.what()).find(field), std::string::npos) << e.what();
    }
}

// A metadata field that names no knob of the descriptor (a misspelt `block`) is refused on a JIT
// entry and on a prebuilt one; so is an artifact knob the descriptor does not declare.
TEST(TestJitkcPrebuilt, AnUndeclaredKnobIsRefused)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    {
        SCOPED_TRACE("JIT metadata");
        auto jit = jitDefinition(directory, 0x40);
        jit.metadata["blok"] = int64_t{64};
        expectKnobRefused(jit, "metadata field 'blok' is not a knob");
    }
    {
        SCOPED_TRACE("prebuilt metadata");
        auto aot = aotDefinition(directory, 0x41, "gfx942", defaultKnobs());
        aot.metadata["blok"] = int64_t{64};
        const Context context("gfx942");
        const std::string why = checkJitkcMatch(context.get(), aot, *rownormProblem());
        EXPECT_NE(why.find("metadata field 'blok' is not a knob"), std::string::npos) << why;
    }
    {
        SCOPED_TRACE("artifact knob");
        auto knobs = defaultKnobs();
        knobs["blok"] = 64;
        const auto aot = aotDefinition(directory, 0x42, "gfx950", knobs);
        expectKnobRefused(aot, "jitkc_artifact knob 'blok' is not a knob");
    }
}

// A metadata field whose value is not a string, an integer or a bool, or is of another type
// than its knob, is refused.
TEST(TestJitkcPrebuilt, AWrongTypedKnobIsRefused)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const std::vector<std::pair<std::string, hipdnn_plugin_sdk::ingestor::MetadataValue>> cases
        = {{"block", 256.0},
           {"block", std::vector<int64_t>{256}},
           {"vec", std::string("4")},
           {"dtype", true}};
    uint8_t id = 0x43;
    for(const auto& [name, value] : cases)
    {
        SCOPED_TRACE(name);
        auto jit = jitDefinition(directory, id++);
        jit.metadata[name] = value;
        expectKnobRefused(jit, "metadata field '" + name + "'");
    }
}

// A valid entry matches and its compile reaches jitkc (made to fail on its fusion so no code
// loads); `jitkc_*` fields of any type are not knobs and are never checked as knobs.
TEST(TestJitkcPrebuilt, AValidEntryWithReservedFieldsCompiles)
{
    const auto directory = rownormSourceDirectory();
    REQUIRE_ROWNORM_SOURCE(directory);
    const Context context("gfx942");
    auto jit = jitDefinition(directory, 0x48);
    jit.metadata["jitkc_reserved"] = 1.5;
    jit.metadata["jitkc_target"] = std::string();
    EXPECT_EQ(checkJitkcMatch(context.get(), jit, *rownormProblem()), "");
    const std::string why
        = exceptionText([&] { loadJitkcKernel(context.get(), jit, FAILING_FUSION); });
    EXPECT_NE(why.find("no_such_op"), std::string::npos) << why;
    EXPECT_EQ(why.find("jitkc_reserved"), std::string::npos) << why;

    const auto aot = aotDefinition(directory, 0x49, "gfx950", defaultKnobs());
    EXPECT_NE(exceptionText([&] {
                  loadJitkcKernel(context.get(), aot, FAILING_FUSION);
              }).find("no_such_op"),
              std::string::npos);
}

#endif // HKP_JITKC_TEST_DATA_RELDIR

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
