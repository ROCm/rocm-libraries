// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "compilation/ICompiledProgram.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "device/ScopedDevice.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdPitchCopy.hpp"
#ifdef HIPDNN_ENGINE_FLYDSL
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDump.hpp"
#endif
#include "engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanTestUtilities.hpp"
#include "tests/engines/kernel_ingestor_engine/EmptyDescriptorTree.hpp"

/**
 * @file TestIngestorKernelCode.cpp
 * @brief The checks buildIngestorKernelCode makes before loading anything: path
 *        confinement, the packaged-versus-marshalled argument signature, and whether a
 *        source-compiled kernel reaches the compiler -- compiled when the pack supplies one,
 *        refused when it supplies none. Called rather than copied.
 *
 * TestPackedDescriptorLoad.cpp reproduces the confinement rule inline, so deleting the
 * guard leaves that suite green; these cases turn red. No device and no archive on disk are
 * needed: a case that reaches the loader stops at the missing archive, before any HIP call,
 * and the compile case uses a recording compiler.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using hip_kernel_provider::kernel_ingestor_engine::testing::buildPointwiseGraph;
using hip_kernel_provider::kernel_ingestor_engine::testing::emptyDescriptorTree;
using hip_kernel_provider::kernel_ingestor_engine::testing::GraphFixture;
using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_test_sdk::utilities::claimScratchDirectory;
using hipdnn_test_sdk::utilities::ScopedDirectory;

constexpr const char* SCRATCH_LABEL = "ingestorkernelcode";

/// One unnamed device pointer, the shape clang records for a HIP kernel parameter.
KernelArgument buffer(uint32_t offset)
{
    return KernelArgument{"global_buffer", 8, offset, ""};
}

/// What both sides of the signature comparison say unless a case overrides one of them:
/// three device pointers, as the pointwise pack marshals.
std::vector<KernelArgument> threeBuffers()
{
    return {buffer(0), buffer(8), buffer(16)};
}

/// Nothing it names has to exist on disk.
KernelDefinition makeKpackKernel(const std::filesystem::path& originDirectory,
                                 const std::filesystem::path& treeRoot,
                                 const std::string& library,
                                 const std::vector<KernelArgument>& signature = threeBuffers())
{
    KernelDefinition kernel;
    kernel.kernelId.fill(0x21);
    kernel.packId.fill(0x22);
    kernel.dispatchId.fill(0x23);
    kernel.name = "pointwise_add_f32_kpack";
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = library;
    kernel.source.tocKey = "PointwiseAdd/block64";
    kernel.source.symbol = "PointwiseAdd";
    kernel.source.signature = signature;
    kernel.originDirectory = originDirectory;
    kernel.treeRoot = treeRoot;
    return kernel;
}

/// Everything buildIngestorKernelCode needs except the kernel, held together so each case
/// is the one KernelDefinition it is about.
class GuardHarness
{
public:
    IngestorKernelCode build(const KernelDefinition& kernel,
                             const std::vector<KernelArgument>& expected = threeBuffers())
    {
        return buildIngestorKernelCode(_loader, _fixture.context(), kernel, expected);
    }

private:
    compilation::KpackModuleCache _cache;
    compilation::KpackKernelLoader _loader{_cache};
    GraphFixture _fixture{buildPointwiseGraph()};
};

constexpr const char* OUTSIDE_THE_TREE = "outside the descriptor tree";

// ---------------------------------------------------------------------------
// Path confinement
// ---------------------------------------------------------------------------

TEST(TestIngestorKernelCode, RejectsALibraryThatEscapesTheDescriptorTree)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    ASSERT_TRUE(std::filesystem::create_directory(tree));

    GuardHarness harness;
    const auto kernel = makeKpackKernel(tree, tree, "../outside/x.kpack");

    try
    {
        harness.build(kernel);
        FAIL() << "expected a library outside the descriptor tree to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        // Both halves: the resolved path says what was asked for, the boundary says what it
        // was measured against, and a reader needs the pair to place the fault.
        const std::string what = error.what();
        EXPECT_NE(what.find(OUTSIDE_THE_TREE), std::string::npos) << what;
        EXPECT_NE(what.find("x.kpack"), std::string::npos) << what;
        EXPECT_NE(what.find(tree.filename().string()), std::string::npos) << what;
    }
}

/// A kernel that still carries its `sources` has no `source` of its own to load: building it
/// whole would read the default one and fail as a missing file. Refused with the name of the
/// helper that returns one launch's definition, before anything is resolved.
TEST(TestIngestorKernelCode, RejectsAKernelThatStillCarriesItsLaunches)
{
    GuardHarness harness;
    auto kernel = makeKpackKernel(emptyDescriptorTree(), emptyDescriptorTree(), "absent.kpack");
    kernel.sources.emplace("decode", kernel.source);
    kernel.sources.emplace("merge", kernel.source);
    kernel.source = KernelSource{};

    try
    {
        harness.build(kernel);
        FAIL() << "expected a kernel that still carries its launches to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(error.what()).find("launchKernelDefinition"), std::string::npos)
            << error.what();
    }
}

TEST(TestIngestorKernelCode, RejectsAnAbsoluteLibraryOutsideTheTree)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path elsewhere = scratch.path() / "elsewhere";
    ASSERT_TRUE(std::filesystem::create_directory(tree));
    ASSERT_TRUE(std::filesystem::create_directory(elsewhere));

    GuardHarness harness;
    // An absolute path bypasses originDirectory entirely, and weakly_canonical normalises it
    // rather than rejecting it.
    const auto kernel = makeKpackKernel(tree, tree, (elsewhere / "x.kpack").generic_string());

    try
    {
        harness.build(kernel);
        FAIL() << "expected an absolute library outside the tree to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(error.what()).find(OUTSIDE_THE_TREE), std::string::npos)
            << error.what();
    }
}

TEST(TestIngestorKernelCode, AcceptsALibraryThatClimbsOutOfItsOwnDirectoryButStaysInTheTree)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path nested = tree / "pointwise";
    ASSERT_TRUE(std::filesystem::create_directory(tree));
    ASSERT_TRUE(std::filesystem::create_directory(nested));

    GuardHarness harness;
    // Packing preserves the authored subpath, so a boundary at originDirectory rather than
    // the tree root would reject this while flat fixture trees stayed green.
    const auto kernel = makeKpackKernel(nested, tree, "../absent.kpack");

    try
    {
        harness.build(kernel);
        FAIL() << "expected the absent archive to be reported";
    }
    catch(const HipdnnPluginException& error)
    {
        const std::string what = error.what();
        EXPECT_EQ(what.find(OUTSIDE_THE_TREE), std::string::npos)
            << "the guard rejected a path that stays inside the tree: " << what;
        EXPECT_NE(what.find("does not exist"), std::string::npos) << what;
    }
}

TEST(TestIngestorKernelCode, DoesNotConfuseASiblingPrefixWithTheTree)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "base";
    const std::filesystem::path sibling = scratch.path() / "base-evil";
    ASSERT_TRUE(std::filesystem::create_directory(tree));
    ASSERT_TRUE(std::filesystem::create_directory(sibling));

    GuardHarness harness;
    // A string-prefix containment test would read `/base-evil` as inside `/base`;
    // lexically_relative walks components instead.
    const auto kernel = makeKpackKernel(tree, tree, "../base-evil/x.kpack");

    try
    {
        harness.build(kernel);
        FAIL() << "expected a sibling directory sharing the tree's prefix to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(error.what()).find(OUTSIDE_THE_TREE), std::string::npos)
            << error.what();
    }
}

// ---------------------------------------------------------------------------
// Link substitution -- a symlink or junction inside the tree
// ---------------------------------------------------------------------------

/// One mechanism everywhere: Windows needs Developer Mode or SeCreateSymbolicLinkPrivilege,
/// and without either the case skips rather than silently falling back to a junction.
bool createDirectoryLink(const std::filesystem::path& link,
                         const std::filesystem::path& target,
                         std::string& failure)
{
    std::error_code error;
    std::filesystem::create_directory_symlink(target, link, error);
    if(error)
    {
        failure = "create_directory_symlink: " + error.message();
        return false;
    }

    // Confirmed rather than inferred from the absent error_code: a creation that silently
    // did nothing and a platform that cannot see links both leave is_symlink(link) false
    // below, and those two want opposite responses.
    if(!std::filesystem::exists(std::filesystem::symlink_status(link)))
    {
        failure
            = "create_directory_symlink reported success but created nothing at " + link.string();
        return false;
    }
    return true;
}

TEST(TestIngestorKernelCode, RejectsALibraryReachedThroughALinkInsideTheTree)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path real = tree / "real";
    const std::filesystem::path link = tree / "link";
    ASSERT_TRUE(std::filesystem::create_directory(tree));
    ASSERT_TRUE(std::filesystem::create_directory(real));

    std::string failure;
    if(!createDirectoryLink(link, real, failure))
    {
        GTEST_SKIP() << "could not create a directory link, so link rejection has no executed "
                        "evidence on this machine: "
                     << failure;
    }

    // Asserted rather than skipped on: the guard reads the same standard library's
    // symlink_status, so a link this does not see is a link the guard cannot see either --
    // a real gap in the mitigation. Creation is confirmed above, so that is all this can
    // mean.
    ASSERT_TRUE(std::filesystem::is_symlink(link))
        << "the platform does not report the created component as a link, which means the "
           "production guard cannot see it either: "
        << link;

    GuardHarness harness;
    // Both paths stay inside the tree, so the containment check passes and only the symlink
    // walk can reject this.
    const auto kernel = makeKpackKernel(tree, tree, "link/x.kpack");

    try
    {
        harness.build(kernel);
        FAIL() << "expected a library reached through a link inside the tree to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        const std::string what = error.what();
        EXPECT_NE(what.find("through the link"), std::string::npos) << what;
        EXPECT_NE(what.find("link"), std::string::npos) << what;
    }
}

#ifdef _WIN32
TEST(TestIngestorKernelCode, RejectsALibraryReachedThroughAJunctionInsideTheTree)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path real = tree / "real";
    const std::filesystem::path junction = tree / "junction";
    ASSERT_TRUE(std::filesystem::create_directory(tree));
    ASSERT_TRUE(std::filesystem::create_directory(real));

    // mklink /J needs no privilege, so it is the substitution a Windows caller can actually
    // perform on the machines where the symlink case skips. It is a cmd builtin, hence system().
    const std::string command
        = "mklink /J \"" + junction.string() + "\" \"" + real.string() + "\" >nul 2>&1";
    if(std::system(command.c_str()) != 0)
    {
        GTEST_SKIP() << "mklink /J failed, so the junction half of the guard has no executed "
                        "evidence on this machine";
    }

    // MSVC gives a junction its own file_type, so is_symlink answers false -- which is why the
    // guard tests the kind rather than asking is_symlink.
    const std::filesystem::file_type kind = std::filesystem::symlink_status(junction).type();
    ASSERT_EQ(kind, std::filesystem::file_type::junction) << junction;
    ASSERT_FALSE(std::filesystem::is_symlink(junction)) << junction;

    GuardHarness harness;
    const auto kernel = makeKpackKernel(tree, tree, "junction/x.kpack");

    try
    {
        harness.build(kernel);
        FAIL() << "expected a library reached through a junction inside the tree to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        const std::string what = error.what();
        EXPECT_NE(what.find("through the link"), std::string::npos) << what;
    }
}
#endif // _WIN32

// ---------------------------------------------------------------------------
// Signature comparison
// ---------------------------------------------------------------------------

/// A library that does not exist is enough for these: the comparison runs before the load,
/// so a case that reaches the loader has already failed to be rejected.
constexpr const char* ABSENT_LIBRARY = "absent.kpack";

TEST(TestIngestorKernelCode, RejectsAPackagedKernelTakingMoreArgumentsThanThePackMarshals)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    GuardHarness harness;
    auto signature = threeBuffers();
    signature.push_back(KernelArgument{"by_value", 4, 24, ""});
    const auto kernel = makeKpackKernel(scratch.path(), scratch.path(), ABSENT_LIBRARY, signature);

    try
    {
        harness.build(kernel);
        FAIL() << "expected a fourth packaged argument to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        // Both lists, not just the verdict: the reader has to see which side gained the
        // argument without opening the archive.
        const std::string what = error.what();
        EXPECT_NE(what.find("by_value:4@24"), std::string::npos) << what;
        EXPECT_NE(what.find("this pack launches it with"), std::string::npos) << what;
        EXPECT_NE(what.find("PointwiseAdd"), std::string::npos) << what;
    }
}

TEST(TestIngestorKernelCode, RejectsAByValueArgumentWhoseWidthDiffers)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    GuardHarness harness;
    const auto kernel = makeKpackKernel(scratch.path(),
                                        scratch.path(),
                                        ABSENT_LIBRARY,
                                        {buffer(0), KernelArgument{"by_value", 8, 8, ""}});

    try
    {
        harness.build(kernel, {buffer(0), KernelArgument{"by_value", 4, 8, ""}});
        FAIL() << "expected a widened by-value argument to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(error.what()).find("by_value:8@8"), std::string::npos)
            << error.what();
    }
}

TEST(TestIngestorKernelCode, RejectsAnEqualArityPermutationWhenBothSidesRecordNames)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    GuardHarness harness;
    // Both sides must keep their names: stripping them to HIP shape would leave this case
    // passing for having nothing to disagree about rather than for detecting the swap.
    const std::vector<KernelArgument> marshalled = {{"global_buffer", 8, 0, "inputA"},
                                                    {"global_buffer", 8, 8, "inputB"},
                                                    {"global_buffer", 8, 16, "output"}};
    const std::vector<KernelArgument> packaged = {{"global_buffer", 8, 0, "output"},
                                                  {"global_buffer", 8, 8, "inputA"},
                                                  {"global_buffer", 8, 16, "inputB"}};
    const auto kernel = makeKpackKernel(scratch.path(), scratch.path(), ABSENT_LIBRARY, packaged);

    try
    {
        harness.build(kernel, marshalled);
        FAIL() << "expected a permuted argument list to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        const std::string what = error.what();
        EXPECT_NE(what.find("'output', global_buffer:8@8 'inputA'"), std::string::npos) << what;
        EXPECT_NE(what.find("'inputA', global_buffer:8@8 'inputB'"), std::string::npos) << what;
    }
}

TEST(TestIngestorKernelCode, AcceptsAMatchWhereOnlyOneSideRecordsNames)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    GuardHarness harness;
    const auto kernel = makeKpackKernel(scratch.path(), scratch.path(), ABSENT_LIBRARY);

    try
    {
        harness.build(kernel,
                      {{"global_buffer", 8, 0, "inputA"},
                       {"global_buffer", 8, 8, "inputB"},
                       {"global_buffer", 8, 16, "output"}});
        FAIL() << "expected the absent archive to be what fails, not the signature";
    }
    catch(const HipdnnPluginException& error)
    {
        // Reaching the loader IS the pass: the comparison let this through and the missing
        // file is the next thing to go wrong.
        EXPECT_NE(std::string(error.what()).find("does not exist"), std::string::npos)
            << error.what();
    }
}

TEST(TestIngestorKernelCode, DoesNotCompareOffsets)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    GuardHarness harness;
    const auto kernel = makeKpackKernel(scratch.path(), scratch.path(), ABSENT_LIBRARY);

    try
    {
        harness.build(kernel, {buffer(0), buffer(0), buffer(0)});
        FAIL() << "expected the absent archive to be what fails, not the signature";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_NE(std::string(error.what()).find("does not exist"), std::string::npos)
            << error.what();
    }
}

// ---------------------------------------------------------------------------
// Per-device resolution
// ---------------------------------------------------------------------------
//
// A plan is re-usable across handles, and a handle names its device only through its
// stream, so which device launches is not known until execute(). These cases pin which
// ordinal is admitted, which is refused, and which is answered without touching hardware
// at all.
//
// Faked rather than measured: proving that a second ordinal of ANOTHER architecture is
// refused needs a host holding two architectures at once, and no such host exists. The
// subclass below stands in for the two steps a new device needs -- reading its
// architecture, and loading its module -- so the decision logic above them is exercised
// on any machine, including one with no GPU.

/// Counts launches so a test can tell which device's kernel it was handed back.
class CountingKernel : public compilation::IRunnableKernel
{
public:
    explicit CountingKernel(int ordinal)
        : _ordinal(ordinal)
    {
    }

    void setBlockSize(unsigned int x, unsigned int y, unsigned int z) override
    {
        blockX = x;
        blockY = y;
        blockZ = z;
    }

    void setGridSize(unsigned int x, unsigned int y, unsigned int z) override
    {
        gridX = x;
        gridY = y;
        gridZ = z;
    }

    void setSharedMemBytes(unsigned int bytes) override
    {
        sharedMemBytes = bytes;
    }

    int ordinal() const
    {
        return _ordinal;
    }

    unsigned int blockX = 0;
    unsigned int blockY = 0;
    unsigned int blockZ = 0;
    unsigned int gridX = 0;
    unsigned int gridY = 0;
    unsigned int gridZ = 0;
    unsigned int sharedMemBytes = 0;

private:
    // Never reached: no case here launches. Present because the interface demands it.
    void launchImpl(hipStream_t /*stream*/, void** /*kernelParams*/) const override
    {
        FAIL() << "no case in this fixture launches";
    }

    int _ordinal;
};

class CountingProgram : public compilation::ICompiledProgram
{
public:
    explicit CountingProgram(int ordinal)
        : _ordinal(ordinal)
    {
    }

    std::unique_ptr<compilation::IRunnableKernel>
        getKernel(const std::string& /*kernelName*/) const override
    {
        return std::make_unique<CountingKernel>(_ordinal);
    }

private:
    int _ordinal;
};

// The architecture of each ordinal of a fake machine. An absent ordinal names no device.
hipError_t reportArchitecture(const std::map<int, std::string>& architectures,
                              int deviceOrdinal,
                              std::string& reportedArch)
{
    const auto found = architectures.find(deviceOrdinal);
    if(found == architectures.end())
    {
        return hipErrorInvalidDevice;
    }
    reportedArch = found->second;
    return hipSuccess;
}

/// Stands in for a machine: every ordinal's architecture is dictated, and loading a
/// module is recorded rather than performed.
class FakeDeviceCode : public IngestorKernelCode
{
public:
    FakeDeviceCode(std::map<int, std::string> architectures, int firstOrdinal)
        : IngestorKernelCode(std::make_unique<CountingProgram>(firstOrdinal),
                             std::make_unique<CountingKernel>(firstOrdinal),
                             firstOrdinal,
                             architectures.at(firstOrdinal))
        , _architectures(std::move(architectures))
    {
    }

    // Mutated from the const resolution path, which is what the object under test calls.
    mutable std::vector<int> archQueries;
    mutable std::vector<int> resolves;

protected:
    hipError_t queryDeviceArch(int deviceOrdinal, std::string& reportedArch) const override
    {
        archQueries.push_back(deviceOrdinal);
        return reportArchitecture(_architectures, deviceOrdinal, reportedArch);
    }

    Resolved resolveForDevice(int deviceOrdinal, const std::string& /*reportedArch*/) const override
    {
        resolves.push_back(deviceOrdinal);
        return Resolved{std::make_unique<CountingProgram>(deviceOrdinal),
                        std::make_unique<CountingKernel>(deviceOrdinal)};
    }

private:
    std::map<int, std::string> _architectures;
};

TEST(TestIngestorKernelCodeDevice, ResolvesASecondOrdinalOfTheSameArchitecture)
{
    FakeDeviceCode code({{0, "gfx942:sramecc+:xnack-"}, {1, "gfx942:sramecc+:xnack-"}}, 0);
    code.setBlockSize(64, 1, 1);
    code.setGridSize(7, 1, 1);

    const auto& first = dynamic_cast<const CountingKernel&>(code.kernelFor(0));
    const auto& second = dynamic_cast<const CountingKernel&>(code.kernelFor(1));

    // Device 1 gets its own module rather than device 0's: a hipModule_t belongs to the
    // device it was loaded on.
    EXPECT_EQ(first.ordinal(), 0);
    EXPECT_EQ(second.ordinal(), 1);
    EXPECT_EQ(code.resolves, std::vector<int>{1});

    // Configured identically. Without the recorded geometry the second device would
    // launch 1x1x1 and quietly compute a fraction of the output.
    EXPECT_EQ(second.blockX, 64U);
    EXPECT_EQ(second.gridX, 7U);
}

TEST(TestIngestorKernelCodeDevice, RefusesAnOrdinalOfAnotherArchitecture)
{
    const FakeDeviceCode code({{0, "gfx942:sramecc+:xnack-"}, {1, "gfx950"}}, 0);

    try
    {
        code.kernelFor(1);
        FAIL() << "expected a device of another architecture to be refused";
    }
    catch(const HipdnnPluginException& error)
    {
        // Author-facing, not an internal inconsistency: the caller paired a plan with a
        // handle on an architecture it was never matched for.
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        EXPECT_NE(std::string(error.what()).find("gfx950"), std::string::npos) << error.what();
        EXPECT_NE(std::string(error.what()).find("gfx942"), std::string::npos) << error.what();
    }

    // Refused before anything was loaded for it.
    EXPECT_TRUE(code.resolves.empty());
}

TEST(TestIngestorKernelCodeDevice, AnswersASeenOrdinalWithoutQueryingOrLoading)
{
    const FakeDeviceCode code({{0, "gfx942:sramecc+:xnack-"}, {1, "gfx942:sramecc+:xnack-"}}, 0);

    code.kernelFor(1);
    const size_t queriesAfterFirst = code.archQueries.size();
    const size_t resolvesAfterFirst = code.resolves.size();

    const auto& repeat = dynamic_cast<const CountingKernel&>(code.kernelFor(1));

    // The fast path this exists for: a dispatch on a device already seen touches neither
    // HIP nor the archive.
    EXPECT_EQ(repeat.ordinal(), 1);
    EXPECT_EQ(code.archQueries.size(), queriesAfterFirst);
    EXPECT_EQ(code.resolves.size(), resolvesAfterFirst);

    // The ordinal the object was built for is likewise never re-queried.
    code.kernelFor(0);
    EXPECT_EQ(code.archQueries.size(), queriesAfterFirst);
}

/// A program that runs anywhere is answered without resolving a device at all. The
/// non-kpack path could not fail here before and must not start.
class AnyDeviceCode : public IngestorKernelCode
{
public:
    AnyDeviceCode()
        : IngestorKernelCode(std::make_unique<CountingProgram>(99),
                             std::make_unique<CountingKernel>(99))
    {
    }

    mutable int ordinalResolutions = 0;

protected:
    int resolveLaunchOrdinal(hipStream_t stream) const override
    {
        ++ordinalResolutions;
        return IngestorKernelCode::resolveLaunchOrdinal(stream);
    }
};

TEST(TestIngestorKernelCodeDevice, AnswersANonDeviceBoundProgramWithoutResolvingADevice)
{
    const AnyDeviceCode code;

    // A stream token that names no device: were the ordinal resolved eagerly, this would
    // query HIP and could throw. It must not be reached at all.
    const auto& kernel
        = dynamic_cast<const CountingKernel&>(code.kernelForStream(hipStreamPerThread));

    EXPECT_EQ(kernel.ordinal(), 99);

    // The discriminating assertion: resolving eagerly would consult HIP on a path that
    // has no device to resolve and previously could not fail here.
    EXPECT_EQ(code.ordinalResolutions, 0);
}

TEST(TestIngestorKernelCodeDevice, ReportsADeviceItCannotQuery)
{
    const FakeDeviceCode code({{0, "gfx942:sramecc+:xnack-"}}, 0);

    try
    {
        code.kernelFor(4);
        FAIL() << "expected an unqueryable device to be reported";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    }
    EXPECT_TRUE(code.resolves.empty());
}

// ---------------------------------------------------------------------------
// Code restored from a saved plan on a new device
// ---------------------------------------------------------------------------

constexpr const char* STORED_LABEL = "stored pointwise kernel";

// What one load of the stored bytes received.
struct StoredLoad
{
    std::vector<uint8_t> bytes;
    std::string symbol;
    std::string label;
    int deviceOrdinal = 0;
};

// Holds stored bytes as a restored plan does. Every ordinal's architecture is dictated,
// and the load of the stored bytes is recorded rather than performed. The real
// resolution step runs, so the test covers its target check and its call to the load step.
class FakeStoredCode : public IngestorKernelCode
{
public:
    FakeStoredCode(SavedKernelCode code, std::map<int, std::string> architectures, int firstOrdinal)
        : IngestorKernelCode(std::make_shared<const SavedKernelCode>(std::move(code)),
                             STORED_LABEL,
                             firstOrdinal,
                             Resolved{std::make_unique<CountingProgram>(firstOrdinal),
                                      std::make_unique<CountingKernel>(firstOrdinal)})
        , _architectures(std::move(architectures))
    {
    }

    mutable std::vector<StoredLoad> loads;

    // When true, the load step returns no program and no kernel.
    bool loadsNothing = false;

    // The load step sleeps this long before it records the load.
    std::chrono::milliseconds loadDelay{0};

protected:
    hipError_t queryDeviceArch(int deviceOrdinal, std::string& reportedArch) const override
    {
        return reportArchitecture(_architectures, deviceOrdinal, reportedArch);
    }

    Resolved loadStoredOnDevice(const SavedKernelCode& code,
                                const std::string& label,
                                int deviceOrdinal) const override
    {
        std::this_thread::sleep_for(loadDelay);
        {
            const std::lock_guard<std::mutex> lock(_loadsMutex);
            loads.push_back(StoredLoad{code.codeObject, code.symbol, label, deviceOrdinal});
        }
        if(loadsNothing)
        {
            return Resolved{};
        }
        return Resolved{std::make_unique<CountingProgram>(deviceOrdinal),
                        std::make_unique<CountingKernel>(deviceOrdinal)};
    }

private:
    std::map<int, std::string> _architectures;
    // Keeps the record of loads intact when several threads load at the same time.
    mutable std::mutex _loadsMutex;
};

// Opens a start gate and joins every started thread when it goes out of scope.
struct ThreadGateCloser
{
    std::mutex& gateMutex;
    std::condition_variable& gate;
    bool& released;
    std::vector<std::thread>& threads;

    ~ThreadGateCloser()
    {
        {
            const std::lock_guard<std::mutex> lock(gateMutex);
            released = true;
        }
        gate.notify_all();
        for(auto& thread : threads)
        {
            if(thread.joinable())
            {
                thread.join();
            }
        }
    }
};

SavedKernelCode storedKpackCode(const std::string& target)
{
    SavedKernelCode code;
    code.codeObject = {0x10, 0x20, 0x30, 0x40};
    code.sourceKind = KernelSourceKind::KPACK;
    code.target = target;
    code.symbol = "PointwiseAdd";
    return code;
}

TEST(TestIngestorKernelCodeReload, LoadsTheStoredBytesOnANewDevice)
{
    const std::string target = "gfx942:sramecc+:xnack-";
    FakeStoredCode code(storedKpackCode(target), {{0, target}, {1, target}}, 0);
    code.setBlockSize(64, 1, 1);
    code.setGridSize(7, 1, 1);

    const auto& second = dynamic_cast<const CountingKernel&>(code.kernelFor(1));

    EXPECT_EQ(second.ordinal(), 1);
    ASSERT_EQ(code.loads.size(), 1U);
    EXPECT_EQ(code.loads[0].bytes, (std::vector<uint8_t>{0x10, 0x20, 0x30, 0x40}));
    EXPECT_EQ(code.loads[0].symbol, "PointwiseAdd");
    EXPECT_EQ(code.loads[0].label, "stored pointwise kernel");
    EXPECT_EQ(code.loads[0].deviceOrdinal, 1);

    // The new device launches with the recorded geometry, not with 1x1x1.
    EXPECT_EQ(second.blockX, 64U);
    EXPECT_EQ(second.gridX, 7U);
}

TEST(TestIngestorKernelCodeReload, ReusesTheEntryOfAKnownDevice)
{
    const std::string target = "gfx942:sramecc+:xnack-";
    const FakeStoredCode code(storedKpackCode(target), {{0, target}, {1, target}}, 0);

    const auto& first = code.kernelFor(1);
    const auto& repeat = code.kernelFor(1);
    const auto& restored = dynamic_cast<const CountingKernel&>(code.kernelFor(0));

    EXPECT_EQ(&first, &repeat);
    EXPECT_EQ(restored.ordinal(), 0);

    // Only the new device loads the stored bytes, and only once.
    ASSERT_EQ(code.loads.size(), 1U);
    EXPECT_EQ(code.loads[0].deviceOrdinal, 1);
}

TEST(TestIngestorKernelCodeReload, LoadsANewDeviceOnceWhenManyThreadsAskAtOnce)
{
    const std::string target = "gfx942:sramecc+:xnack-";
    FakeStoredCode code(storedKpackCode(target), {{0, target}, {1, target}}, 0);
    // A slow load keeps the first caller inside the load while the other callers arrive.
    code.loadDelay = std::chrono::milliseconds(5);

    constexpr int THREAD_COUNT = 16;
    std::vector<int> ordinals(THREAD_COUNT);
    std::vector<const compilation::IRunnableKernel*> got(THREAD_COUNT, nullptr);

    // Each thread checks in and waits. The test thread releases all of them only after
    // every thread has checked in.
    std::mutex gateMutex;
    std::condition_variable gate;
    int checkedIn = 0;
    bool released = false;

    std::vector<std::exception_ptr> errors(THREAD_COUNT);

    std::vector<std::thread> threads;
    threads.reserve(THREAD_COUNT);
    {
        const ThreadGateCloser closer{gateMutex, gate, released, threads};
        for(int i = 0; i < THREAD_COUNT; ++i)
        {
            // Every fourth thread asks for the device that is already loaded.
            ordinals[static_cast<size_t>(i)] = (i % 4 == 0) ? 0 : 1;
            threads.emplace_back([&, i]() {
                {
                    std::unique_lock<std::mutex> lock(gateMutex);
                    ++checkedIn;
                    gate.notify_all();
                    gate.wait(lock, [&]() { return released; });
                }
                const auto index = static_cast<size_t>(i);
                try
                {
                    got[index] = &code.kernelFor(ordinals[index]);
                }
                catch(...)
                {
                    errors[index] = std::current_exception();
                }
            });
        }

        std::unique_lock<std::mutex> lock(gateMutex);
        gate.wait(lock, [&]() { return checkedIn == THREAD_COUNT; });
    }

    for(size_t i = 0; i < errors.size(); ++i)
    {
        if(errors[i] == nullptr)
        {
            continue;
        }
        try
        {
            std::rethrow_exception(errors[i]);
        }
        catch(const std::exception& e)
        {
            ADD_FAILURE() << "thread " << i << " threw: " << e.what();
        }
        catch(...)
        {
            ADD_FAILURE() << "thread " << i << " threw a non-standard exception";
        }
    }
    ASSERT_FALSE(::testing::Test::HasFailure());

    ASSERT_EQ(code.loads.size(), 1U);
    EXPECT_EQ(code.loads[0].deviceOrdinal, 1);
    for(const auto& load : code.loads)
    {
        EXPECT_NE(load.deviceOrdinal, 0);
    }

    const compilation::IRunnableKernel* newDeviceKernel = nullptr;
    for(size_t i = 0; i < got.size(); ++i)
    {
        ASSERT_NE(got[i], nullptr) << "thread " << i;
        if(ordinals[i] != 1)
        {
            continue;
        }
        if(newDeviceKernel == nullptr)
        {
            newDeviceKernel = got[i];
        }
        EXPECT_EQ(got[i], newDeviceKernel) << "thread " << i;
    }
    ASSERT_NE(newDeviceKernel, nullptr);
    EXPECT_EQ(dynamic_cast<const CountingKernel&>(*newDeviceKernel).ordinal(), 1);
}

TEST(TestIngestorKernelCodeReload, RefusesADeviceThatCannotRunTheExactTarget)
{
    // Both devices report gfx942, so the architecture check admits device 1. A kpack
    // target needs a device whose name starts with that target. Device 1 does not.
    const FakeStoredCode code(
        storedKpackCode("gfx942:xnack-"), {{0, "gfx942:xnack-"}, {1, "gfx942:sramecc+:xnack-"}}, 0);

    const std::string what
        = serialization::expectPluginException([&]() { static_cast<void>(code.kernelFor(1)); },
                                               HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                               "",
                                               "'gfx942:xnack-'");
    EXPECT_NE(what.find("'gfx942:sramecc+:xnack-'"), std::string::npos) << what;

    EXPECT_TRUE(code.loads.empty());
}

TEST(TestIngestorKernelCodeReload, LaunchesARestoredPlanOnItsSavedBaseArchOnly)
{
    const FakeStoredCode code(storedKpackCode("gfx1151"),
                              {{0, "gfx1151:xnack-"}, {1, "gfx1151:xnack-"}, {2, "gfx1100"}},
                              0);

    const auto& sameBaseArch = dynamic_cast<const CountingKernel&>(code.kernelFor(1));
    EXPECT_EQ(sameBaseArch.ordinal(), 1);

    const std::string what
        = serialization::expectPluginException([&]() { static_cast<void>(code.kernelFor(2)); },
                                               HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                               "",
                                               "of another architecture");
    EXPECT_NE(what.find("'gfx1100'"), std::string::npos) << what;

    ASSERT_EQ(code.loads.size(), 1U);
    EXPECT_EQ(code.loads[0].deviceOrdinal, 1);
}

// Gives the stored-bytes constructor a first entry with no program and no kernel.
class EmptyStoredCode : public IngestorKernelCode
{
public:
    explicit EmptyStoredCode(SavedKernelCode code)
        : IngestorKernelCode(
              std::make_shared<const SavedKernelCode>(std::move(code)), STORED_LABEL, 0, Resolved{})
    {
    }
};

TEST(TestIngestorKernelCodeReload, RefusesARestoredEntryWithoutAKernel)
{
    const std::string what = serialization::expectPluginInternalError(
        []() { const EmptyStoredCode code(storedKpackCode("gfx942:sramecc+:xnack-")); },
        "stored pointwise kernel");
    EXPECT_NE(what.find("'PointwiseAdd'"), std::string::npos) << what;
    EXPECT_NE(what.find("device 0"), std::string::npos) << what;
}

TEST(TestIngestorKernelCodeReload, RefusesALoadThatGivesNoKernel)
{
    const std::string target = "gfx942:sramecc+:xnack-";
    FakeStoredCode code(storedKpackCode(target), {{0, target}, {1, target}}, 0);
    code.loadsNothing = true;

    serialization::expectPluginInternalError([&]() { static_cast<void>(code.kernelFor(1)); },
                                             "device 1");

    // The memo does not keep the refused load, so the next call loads the stored bytes again.
    code.loadsNothing = false;
    const auto& second = dynamic_cast<const CountingKernel&>(code.kernelFor(1));
    EXPECT_EQ(second.ordinal(), 1);
    EXPECT_EQ(code.loads.size(), 2U);
}

// ---------------------------------------------------------------------------
// Source-compiled kernels
// ---------------------------------------------------------------------------

/// Records which source files it is asked to build and hands back a program no device ever
/// loads.
class RecordingCompiler : public compilation::IKernelCompiler
{
public:
    std::unique_ptr<compilation::ICompiledProgram>
        compile(const std::string& kernelFileName,
                const std::vector<std::string>& /*options*/) const override
    {
        compiledFiles.push_back(kernelFileName);
        // The device a real compiler would load the program on: the current one.
        int current = -1;
        if(hipGetDevice(&current) != hipSuccess)
        {
            current = -1;
        }
        compiledOnDevices.push_back(current);
        return std::make_unique<CountingProgram>(0);
    }

    mutable std::vector<std::string> compiledFiles;
    mutable std::vector<int> compiledOnDevices;
};

KernelDefinition makeSourceKernel()
{
    auto kernel = makeKpackKernel({}, {}, ABSENT_LIBRARY);
    kernel.name = "pointwise_add_f32_embedded";
    kernel.source.kind = KernelSourceKind::EMBEDDED_SOURCE;
    kernel.source.sourceFile = "kernels/PointwiseAdd.cpp";
    kernel.source.entryPoint = "PointwiseAdd";
    return kernel;
}

TEST(TestIngestorKernelCode, RefusesASourceKernelWithoutSourceCompilationInputs)
{
    GuardHarness harness;
    const auto kernel = makeSourceKernel();

    // The KPACK cases above use this same harness and reach their own checks, so the refusal
    // is not thrown for every kernel.
    try
    {
        harness.build(kernel);
        FAIL() << "expected an embedded_source kernel without compile inputs to be refused";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
        const std::string what = error.what();
        EXPECT_NE(what.find("'embedded_source'"), std::string::npos) << what;
        EXPECT_NE(what.find(kernel.name), std::string::npos) << what;
    }
}

TEST(TestIngestorKernelCode, CompilesASourceKernelWhenThePackSuppliesACompiler)
{
    const GraphFixture fixture{buildPointwiseGraph()};
    const auto& tensors = fixture.context().graph.getTensorMap();
    ASSERT_FALSE(tensors.empty());
    ASSERT_NE(tensors.begin()->second, nullptr);
    const compilation::KernelCompileOptions options(tensors.begin()->second,
                                                    fixture.deviceProperties().gcnArchName);
    const RecordingCompiler compiler;
    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader{cache};

    static_cast<void>(buildIngestorKernelCode(
        compiler, loader, fixture.context(), makeSourceKernel(), options, threeBuffers()));

    ASSERT_EQ(compiler.compiledFiles.size(), 1U);
    EXPECT_EQ(compiler.compiledFiles.front(), "kernels/PointwiseAdd.cpp");
}

// Which device an embedded-source compile runs on: the context's device is made current
// for the compile, and the caller's device is restored afterwards.
struct CompileDeviceCase
{
    const char* name;
    // Whether the context names device 1, a real second device, rather than an ordinal one
    // past the last device.
    bool peerDevice;
};

class TestGpuIngestorKernelCodeCompileDevice : public ::testing::TestWithParam<CompileDeviceCase>
{
};

TEST_P(TestGpuIngestorKernelCodeCompileDevice, CompilesOnTheContextDeviceOrFallsBack)
{
    SKIP_IF_NO_DEVICES();

    int devices = 0;
    ASSERT_EQ(hipSuccess, hipGetDeviceCount(&devices));
    if(GetParam().peerDevice && devices < 2)
    {
        GTEST_SKIP() << "needs a second device";
    }

    // Restores the caller's device on every exit, a failed assertion included.
    const device::ScopedDevice onDeviceZero(0);
    ASSERT_TRUE(onDeviceZero.bound());

    const GraphFixture fixture{buildPointwiseGraph()};
    const auto& tensors = fixture.context().graph.getTensorMap();
    ASSERT_FALSE(tensors.empty());
    ASSERT_NE(tensors.begin()->second, nullptr);
    const compilation::KernelCompileOptions options(tensors.begin()->second,
                                                    fixture.deviceProperties().gcnArchName);
    const RecordingCompiler compiler;
    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader{cache};

    // Device 0 stays current, so only the build's own bind can move the compile.
    auto context = fixture.context();
    context.deviceId = GetParam().peerDevice ? 1 : devices;

    static_cast<void>(buildIngestorKernelCode(
        compiler, loader, context, makeSourceKernel(), options, threeBuffers()));
    if(!GetParam().peerDevice)
    {
        // The refused bind leaves hipErrorInvalidDevice as HIP's last error; it is the
        // expected outcome here, not a failure of this test.
        static_cast<void>(hipGetLastError());
    }

    ASSERT_EQ(compiler.compiledOnDevices.size(), 1U);
    // An ordinal that names no device cannot be made current: the compile still runs, on
    // the caller's device.
    EXPECT_EQ(compiler.compiledOnDevices.front(), GetParam().peerDevice ? 1 : 0);

    int after = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&after));
    EXPECT_EQ(after, 0) << "the compile's device switch leaked into the caller";
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuIngestorKernelCodeCompileDevice,
                         ::testing::Values(CompileDeviceCase{"PeerDevice", true},
                                           CompileDeviceCase{"OutOfRangeDevice", false}),
                         [](const ::testing::TestParamInfo<CompileDeviceCase>& info) {
                             return std::string(info.param.name);
                         });

// ---------------------------------------------------------------------------
// Reading the code object for a save
// ---------------------------------------------------------------------------

TEST(TestIngestorKernelCode, DoesNotExposeTheBytesOfANonKpackProgram)
{
    const IngestorKernelCode code(std::make_unique<CountingProgram>(99),
                                  std::make_unique<CountingKernel>(99));

    serialization::expectPluginInternalError([&]() { static_cast<void>(code.readCodeObject()); },
                                             "not exposed");
}

TEST(TestIngestorKernelCode, RefusesWithoutArchiveCoordinates)
{
    const FakeDeviceCode code({{0, "gfx942:sramecc+:xnack-"}}, 0);

    serialization::expectPluginInternalError([&]() { static_cast<void>(code.readCodeObject()); },
                                             "no archive coordinates");
}

TEST(TestIngestorKernelCode, MapsReadFailuresToSaveRefusals)
{
    using compilation::KpackLoadStage;
    using serialization::IngestorPlanRefusal;

    EXPECT_EQ(detail::kpackSaveRefusal(KpackLoadStage::DIGEST_MISMATCH),
              IngestorPlanRefusal::DAMAGED);
    for(const auto stage : {KpackLoadStage::OPEN_ARCHIVE,
                            KpackLoadStage::ARCH_LOOKUP,
                            KpackLoadStage::ENTRY_LOOKUP,
                            KpackLoadStage::DECOMPRESS,
                            KpackLoadStage::MODULE_LOAD})
    {
        EXPECT_EQ(detail::kpackSaveRefusal(stage), IngestorPlanRefusal::INCOMPATIBLE)
            << detail::kpackLoadStageName(stage);
    }
}

// The kpack constructor stores what it is given and loads nothing, so this needs no device.
TEST(TestIngestorKernelCode, RefusesToSaveWhenTheArchiveIsAbsent)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path absent = scratch.path() / "absent.kpack";

    compilation::KpackModuleCache cache;
    const compilation::KpackKernelLoader loader(cache);
    KpackSource source;
    source.archive = absent;
    source.tocKey = "PointwiseAdd/block64";
    source.symbol = "PointwiseAdd";
    source.sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    source.label = "kernel 'pointwise_add_f32_kpack'";
    source.strippedArch = "gfx942";
    source.deviceArch = "gfx942:sramecc+:xnack-";
    const IngestorKernelCode code(loader,
                                  source,
                                  0,
                                  std::make_unique<CountingProgram>(0),
                                  std::make_unique<CountingKernel>(0));

    const std::string what = serialization::expectIngestorPlanSaveRefusal(
        [&]() { static_cast<void>(code.readCodeObject()); },
        HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
        "OPEN_ARCHIVE");
    EXPECT_NE(what.find(absent.string()), std::string::npos) << what;
    EXPECT_NE(what.find("PointwiseAdd"), std::string::npos) << what;
}

// ---------------------------------------------------------------------------
// Shared kpack path verification, pitch-copy helper, and FlyDSL helper packs
// ---------------------------------------------------------------------------

TEST(TestIngestorKernelCode, ResolveVerifiedKpackArchiveRejectsTraversalAndSymlinks)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path sub = tree / "sub";
    const std::filesystem::path outside = scratch.path() / "outside";
    ASSERT_TRUE(std::filesystem::create_directories(sub));
    ASSERT_TRUE(std::filesystem::create_directories(outside));

    EXPECT_THROW(static_cast<void>(resolveVerifiedKpackArchive(
                     sub, tree, "../../outside/evil.kpack", "test-kernel")),
                 HipdnnPluginException);

    const std::filesystem::path link = tree / "link";
    std::string failure;
    if(!createDirectoryLink(link, outside, failure))
    {
        GTEST_SKIP() << "could not create directory link: " << failure;
    }
    EXPECT_THROW(static_cast<void>(
                     resolveVerifiedKpackArchive(tree, tree, "link/evil.kpack", "test-kernel")),
                 HipdnnPluginException);
}

TEST(TestIngestorKernelCode, BwdPitchCopyPreservesTreeRootAndRejectsEscapesAndSymlinks)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path kdpDir = tree / "HipGfx1250Sdpa" / "bwd_pitch_copy";
    const std::filesystem::path kpackDir = tree / "kpack";
    const std::filesystem::path outside = scratch.path() / "outside";
    ASSERT_TRUE(std::filesystem::create_directories(kdpDir));
    ASSERT_TRUE(std::filesystem::create_directories(kpackDir));
    ASSERT_TRUE(std::filesystem::create_directories(outside));

    const auto writeKdp = [](const std::filesystem::path& path, const std::string& library) {
        std::ofstream out(path);
        out << R"({"kernelDescriptors":[{"name":"pitch_copy","metadata":{"module":"FlydslSdpaBwdPitchCopy"},"kernel_source":{"kind":"kpack","library":")"
            << library
            << R"(","toc_key":"k","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}}]})";
    };

    const std::filesystem::path validArchive = kpackDir / "ok.kpack";
    const std::filesystem::path outsideArchive = outside / "evil.kpack";
    std::ofstream(validArchive).close();
    std::ofstream(outsideArchive).close();

    const std::filesystem::path kdpPath = kdpDir / "gfx1250_bwd_pitch_copy.kdp.json";
    KernelDefinition attention;
    attention.treeRoot = tree;
    attention.originDirectory = tree / "FlyDSL" / "sdpa_bwd_dq" / "gfx1250";

    // Valid in-tree archive preserves the real descriptor treeRoot (not archive.parent_path()).
    writeKdp(kdpPath, "../../kpack/ok.kpack");
    const auto validDef = bwdPitchCopyKernelDefinition(59, true, attention);
    ASSERT_TRUE(validDef.has_value());
    EXPECT_EQ(validDef->treeRoot, tree);
    EXPECT_EQ(validDef->originDirectory, std::filesystem::canonical(kdpDir));
    EXPECT_EQ(validDef->source.library, "../../kpack/ok.kpack");

    // Out-of-tree traversal library is rejected.
    writeKdp(kdpPath, "../../../outside/evil.kpack");
    EXPECT_FALSE(bwdPitchCopyKernelDefinition(59, true, attention).has_value());

    // Symlinked kdp.json pointing outside treeRoot (referencing an existing in-tree archive)
    // is rejected.
    std::error_code ec;
    const std::filesystem::path outsideKdp = outside / "evil.kdp.json";
    writeKdp(outsideKdp, "../../kpack/ok.kpack");
    std::filesystem::remove(kdpPath, ec);
    std::filesystem::create_symlink(outsideKdp, kdpPath, ec);
    if(ec)
    {
        GTEST_SKIP() << "cannot create file symlink: " << ec.message();
    }
    EXPECT_FALSE(bwdPitchCopyKernelDefinition(59, true, attention).has_value());

    // Regular kdp.json referencing a symlinked .kpack inside treeRoot is rejected.
    std::filesystem::remove(kdpPath, ec);
    const std::filesystem::path linkedArchive = kpackDir / "linked.kpack";
    std::filesystem::create_symlink(outsideArchive, linkedArchive, ec);
    ASSERT_FALSE(ec);
    writeKdp(kdpPath, "../../kpack/linked.kpack");
    EXPECT_FALSE(bwdPitchCopyKernelDefinition(59, true, attention).has_value());

    // Empty attention.treeRoot with originDirectory at HipGfx1250Sdpa still rejects escaping
    // library paths (and admits valid in-directory archives).
    KernelDefinition noTreeRootAttention;
    noTreeRootAttention.originDirectory = tree / "HipGfx1250Sdpa";
    writeKdp(kdpPath, "../../kpack/ok.kpack");
    if(const auto noTreeRootDef = bwdPitchCopyKernelDefinition(59, true, noTreeRootAttention);
       noTreeRootDef.has_value())
    {
        EXPECT_NE(noTreeRootDef->originDirectory, std::filesystem::canonical(kdpDir));
    }
}

#ifdef HIPDNN_ENGINE_FLYDSL
TEST(TestIngestorKernelCode, FlydslHelperPackRejectsOutOfTreeAndSymlinkedDescriptors)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path tree = scratch.path() / "tree";
    const std::filesystem::path outside = scratch.path() / "outside";
    const std::filesystem::path outsideHelperDir = outside / "sdpa_dropout_mask" / "gfx1250";
    const std::filesystem::path inTreeHelperDir = tree / "sdpa_dropout_mask" / "gfx1250";
    ASSERT_TRUE(std::filesystem::create_directories(tree / "sdpa_rdna" / "gfx1250"));
    ASSERT_TRUE(std::filesystem::create_directories(outsideHelperDir));
    ASSERT_TRUE(std::filesystem::create_directories(inTreeHelperDir));

    constexpr const char* VALID_HELPER_PACK = R"({
      "arch": ["gfx1250"],
      "kernelDescriptors": [{
        "id": "01234567-89ab-cdef-0123-456789abcdef",
        "name": "dropout_mask_helper",
        "kernel_source": {
          "kind": "kpack",
          "library": "ok.kpack",
          "toc_key": "k",
          "symbol": "s",
          "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
          "signature": []
        },
        "metadata": {"threads": 256}
      }]
    })";

    const std::filesystem::path outsidePack
        = outsideHelperDir / "flydsl_sdpa_dropout_mask.kdp.json";
    std::ofstream(outsidePack) << VALID_HELPER_PACK;

    // Shallow originDirectory whose parent_path().parent_path() escapes attention.treeRoot.
    KernelDefinition shallowAttention;
    shallowAttention.treeRoot = tree / "sdpa_rdna";
    shallowAttention.originDirectory = tree / "sdpa_rdna" / "gfx1250";
    const std::filesystem::path inTreePack = inTreeHelperDir / "flydsl_sdpa_dropout_mask.kdp.json";
    std::ofstream(inTreePack) << VALID_HELPER_PACK;
    EXPECT_FALSE(flydsl_sdpa::hasDropoutMaskWriter(shallowAttention));
    try
    {
        static_cast<void>(flydsl_sdpa::dropoutMaskKernel(shallowAttention, "gfx1250"));
        FAIL() << "expected out-of-tree helper pack to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_NE(std::string(error.what()).find("outside the descriptor tree"), std::string::npos)
            << error.what();
    }

    // Symlinked helper pack inside treeRoot pointing outside treeRoot is rejected.
    std::error_code ec;
    std::filesystem::remove(inTreePack, ec);
    std::filesystem::create_symlink(outsidePack, inTreePack, ec);
    if(ec)
    {
        GTEST_SKIP() << "cannot create file symlink: " << ec.message();
    }
    KernelDefinition attention;
    attention.treeRoot = tree;
    attention.originDirectory = tree / "sdpa_rdna" / "gfx1250";
    EXPECT_FALSE(flydsl_sdpa::hasDropoutMaskWriter(attention));
    try
    {
        static_cast<void>(flydsl_sdpa::dropoutMaskKernel(attention, "gfx1250"));
        FAIL() << "expected symlinked helper pack to be rejected";
    }
    catch(const HipdnnPluginException& error)
    {
        EXPECT_NE(std::string(error.what()).find("reaches its target through the link"),
                  std::string::npos)
            << error.what();
    }
}
#endif

TEST(TestIngestorKernelCode,
     VerifyPathWithinTreeBlocksMissingParentFoldDotDotPrefixAndSymlinkedRoot)
{
    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    const std::filesystem::path realRoot = scratch.path() / "real_root";
    const std::filesystem::path tree = realRoot / "tree";
    const std::filesystem::path outside = scratch.path() / "outside";
    ASSERT_TRUE(std::filesystem::create_directories(tree));
    ASSERT_TRUE(std::filesystem::create_directories(outside));

    const std::filesystem::path outsideFile = outside / "evil.kpack";
    std::ofstream(outsideFile).close();

    std::error_code ec;
    const std::filesystem::path evilLink = tree / "evil.kpack";
    std::filesystem::create_symlink(outsideFile, evilLink, ec);
    if(ec)
    {
        GTEST_SKIP() << "cannot create file symlink: " << ec.message();
    }

    // 1. missing/../evil.kpack must not fold across non-existent component onto a symlink.
    EXPECT_THROW(static_cast<void>(resolveVerifiedKpackArchive(
                     tree, tree, "missing/../evil.kpack", "test-kernel")),
                 HipdnnPluginException);

    // 2. '..'-prefixed symlink name must not bypass component walk.
    const std::filesystem::path dotDotLink = tree / "..link";
    std::filesystem::create_directory_symlink(outside, dotDotLink, ec);
    ASSERT_FALSE(ec);
    EXPECT_THROW(static_cast<void>(
                     resolveVerifiedKpackArchive(tree, tree, "..link/evil.kpack", "test-kernel")),
                 HipdnnPluginException);

    // 3. Symlinked ancestor above treeRoot (e.g. /opt/rocm -> /opt/rocm-X.Y.Z) must still
    // enforce intermediate directory symlink checks inside treeRoot.
    const std::filesystem::path rocmLink = scratch.path() / "rocm_link";
    std::filesystem::create_directory_symlink(realRoot, rocmLink, ec);
    ASSERT_FALSE(ec);
    const std::filesystem::path viaAncestor = rocmLink / "tree";
    EXPECT_FALSE(
        verifyPathWithinTree(viaAncestor, viaAncestor / "..link" / "evil.kpack", {}, false).ok());

    // Trailing slash on rawTreeRoot with a symlinked ancestor must still admit valid regular files.
    const std::filesystem::path okFile = tree / "ok.kpack";
    std::ofstream(okFile).close();
    EXPECT_TRUE(verifyPathWithinTree(viaAncestor / "", viaAncestor / "ok.kpack", {}, false).ok());

    // 5. '..' inside rawOrigin below treeRoot is rejected, while '..' inside rawTreeRoot itself
    // (e.g. HIPDNN_DESCRIPTOR_DIR=/opt/rocm/share/../descriptors) is preserved and accepted.
    EXPECT_FALSE(verifyPathWithinTree(tree, tree / "..link" / ".." / "ok.kpack", {}, false).ok());
    const std::filesystem::path dotDotRoot = realRoot / "dummy" / ".." / "tree";
    ASSERT_TRUE(std::filesystem::create_directories(realRoot / "dummy"));
    EXPECT_TRUE(verifyPathWithinTree(dotDotRoot, dotDotRoot / "ok.kpack", {}, false).ok());

    // 4. Empty originDirectory or '.' resolving to treeRoot itself must be rejected.

    // 6. '..' in rawOrigin or absolute rawRelative when rawTreeRoot prefix does not match
    // lexically (symlinked ancestor) must be rejected (kills hasParentTraversal mutant).
    EXPECT_FALSE(
        verifyPathWithinTree(viaAncestor, tree / "missing" / ".." / "ok.kpack", {}, false).ok());
    EXPECT_FALSE(
        verifyPathWithinTree(viaAncestor, viaAncestor, tree / "missing" / ".." / "ok.kpack", true)
            .ok());

    // 7. In-tree absolute rawRelative is accepted; out-of-tree absolute rawRelative and '/' root
    // are rejected.
    EXPECT_TRUE(verifyPathWithinTree(tree, tree, okFile, false).ok());
    EXPECT_FALSE(verifyPathWithinTree(tree, tree, outsideFile, false).ok());
    EXPECT_FALSE(verifyPathWithinTree(tree.root_path(), tree, "ok.kpack", false).ok());
    EXPECT_THROW(
        static_cast<void>(resolveVerifiedKpackArchive({}, tree, "evil.kpack", "test-kernel")),
        HipdnnPluginException);
    EXPECT_THROW(static_cast<void>(resolveVerifiedKpackArchive(tree, tree, ".", "test-kernel")),
                 HipdnnPluginException);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
