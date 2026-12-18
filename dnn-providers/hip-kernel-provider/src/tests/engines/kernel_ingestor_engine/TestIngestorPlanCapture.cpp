// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>

#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/ingestor/BenchmarkPlan.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlan.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/SavedDispatch.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>

#include "PackedKernelSource.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPlanCapture.hpp"
#include "engines/kernel_ingestor_engine/PackedPlanTestSupport.hpp"
#include "engines/kernel_ingestor_engine/RestoredIngestorPlan.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFwdPackedCase.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFwdTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/PointwisePackedCase.hpp"
#include "engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanCodec.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanTestUtilities.hpp"
#include "utilities/Digest.hpp"
#include "version.h"

/**
 * @file TestIngestorPlanCapture.cpp
 * @brief captureIngestorPlan: which plan a save stores, the refusals for a plan it cannot
 *        store, and the payload it collects from a real kpack plan.
 *
 * Every case that reads a packed archive reads a copy of the packed set in a scratch
 * directory. Other suites corrupt or delete the staged archives.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using hipdnn_data_sdk::utilities::Workspace;
using hipdnn_plugin_sdk::ingestor::BenchmarkPlan;
using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::GenericPlan;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
using hipdnn_plugin_sdk::ingestor::PreparedDispatch;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;
using hipdnn_test_sdk::utilities::claimScratchDirectory;
using hipdnn_test_sdk::utilities::GraphTensorBundle;
using hipdnn_test_sdk::utilities::ScopedDirectory;
using serialization::IngestorPlanPayload;

namespace fixtures = hip_kernel_provider::testing;
namespace packs = hip_kernel_provider::kernel_ingestor_engine::testing;

using packs::makeStubPlan;
using packs::NO_WINNER_PHRASE;
using packs::NOT_AN_INGESTOR_ENGINE_PHRASE;
using packs::PackedPlan;
using packs::PackedPlanCase;

constexpr const char* SCRATCH_LABEL = "ingestorplancapture";

auto captureOf(const hipdnn_plugin_sdk::IPlan<Handle>& plan)
{
    return [&plan]() {
        const Handle handle;
        static_cast<void>(captureIngestorPlan(plan, handle));
    };
}

std::string expectSaveRefusal(const hipdnn_plugin_sdk::IPlan<Handle>& plan,
                              hipdnnPluginStatus_t status,
                              const std::string& phrase)
{
    return serialization::expectIngestorPlanSaveRefusal(captureOf(plan), status, phrase);
}

// ---------------------------------------------------------------------------
// Refusals that need no device
// ---------------------------------------------------------------------------

// Saves its launch inputs under a name no handler is registered under.
class UnregisteredAliasHandler : public packs::StubDispatchHandler
{
public:
    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& /*prepared*/) const override
    {
        return SavedLaunchInputs{"hipkernel.capture_test.unregistered.dispatch.v1", {}};
    }
};

TEST(TestIngestorPlanCapture, RefusesABenchmarkPlanWithoutAWinner)
{
    // Real GenericPlans: a benchmarking plan that answered before a winner exists would
    // hand capture a plan to save, and the refusal would come from a later step.
    const packs::StubDispatchHandler handler;
    std::vector<BenchmarkPlan<Handle>::Candidate> candidates;
    candidates.push_back({{}, makeStubPlan(handler, 0x01)});
    candidates.push_back({{}, makeStubPlan(handler, 0x02)});

    const Handle handle;
    const BenchmarkPlan<Handle> plan(std::move(candidates), handle);

    expectSaveRefusal(plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "execute it once");
    expectSaveRefusal(plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "benchmarking off");
    const std::string message
        = expectSaveRefusal(plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, NO_WINNER_PHRASE);
    EXPECT_EQ(message.find(NOT_AN_INGESTOR_ENGINE_PHRASE), std::string::npos) << message;
}

TEST(TestIngestorPlanCapture, RefusesAPlanNoIngestorEngineBuilt)
{
    const packs::NonIngestorPlan plan;

    const std::string message = expectSaveRefusal(
        plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, NOT_AN_INGESTOR_ENGINE_PHRASE);
    EXPECT_EQ(message.find(NO_WINNER_PHRASE), std::string::npos) << message;
}

TEST(TestIngestorPlanCapture, RefusesAHandlerThatSavesNothing)
{
    const packs::StubDispatchHandler handler;
    const auto plan = makeStubPlan(handler, 0x03);

    expectSaveRefusal(*plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "does not support saving");
}

TEST(TestIngestorPlanCapture, RefusesAnAliasThatIsNotRegisteredToTheHandler)
{
    const UnregisteredAliasHandler handler;
    const auto plan = makeStubPlan(handler, 0x04);

    serialization::expectPluginInternalError(captureOf(*plan), "is not registered to this handler");
}

TEST(TestIngestorPlanCapture, RefusesARestoredPlan)
{
    const packs::StubDispatchHandler handler;
    const RestoredIngestorPlan<Handle> plan(
        handler, std::make_unique<PreparedDispatch>(), 0, "restored test plan");

    expectSaveRefusal(plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "loaded from a saved payload");
    const std::string message = expectSaveRefusal(
        plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "does not call the provider");

    // The benchmarking advice does not apply to a restored plan.
    EXPECT_EQ(message.find(NO_WINNER_PHRASE), std::string::npos) << message;
}

// A kpack kernel whose code was compiled in this process (a jitkc entry JIT-compiled for a fused
// plan) exposes no code bytes. Saving refuses it as incompatible, even from a handler that reports
// supportsSaving(), rather than failing inside readCodeObject() with INTERNAL_ERROR.
TEST(TestIngestorPlanCapture, RefusesAPlanCompiledInProcess)
{
    packs::MultiKernelStubHandler::Config config;
    config.alias = "hipkernel.capture_test.in_process.dispatch.v1";
    config.tag = "stub";
    config.compiledInProcess = true;
    const packs::RegisteredStubHandler stub(config);
    ASSERT_TRUE(stub.handler.supportsSaving());
    const auto plan = makeStubPlan(stub.handler, packs::stubKernel(0x07, KernelSourceKind::KPACK));

    expectSaveRefusal(*plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "compiled in this process");
}

// Saving accepts only kpack kernels: embedded_source kernels have no recorded argument
// signature, and their code bytes are not exposed. When either fact changes, change this
// test together with the gate.
class TestIngestorPlanCaptureGate : public ::testing::TestWithParam<KernelSourceKind>
{
};

TEST_P(TestIngestorPlanCaptureGate, AppliesTheSourceKindGate)
{
    const packs::StubDispatchHandler handler;
    const auto plan = makeStubPlan(handler, 0x05, GetParam());

    if(GetParam() == KernelSourceKind::KPACK)
    {
        const std::string message
            = expectSaveRefusal(*plan,
                                HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                "this dispatch handler does not support saving");
        EXPECT_EQ(message.find("which saving does not yet support"), std::string::npos) << message;
        return;
    }

    const std::string message
        = expectSaveRefusal(*plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "embedded_source");
    EXPECT_NE(message.find("which saving does not yet support"), std::string::npos) << message;
}

INSTANTIATE_TEST_SUITE_P(,
                         TestIngestorPlanCaptureGate,
                         ::testing::Values(KernelSourceKind::KPACK,
                                           KernelSourceKind::EMBEDDED_SOURCE),
                         [](const ::testing::TestParamInfo<KernelSourceKind>& info) {
                             return info.param == KernelSourceKind::KPACK
                                        ? std::string("KPACK")
                                        : std::string("EMBEDDED_SOURCE");
                         });

// Needs no packed shard: the kernel is built in memory and the handler is the stub that reports
// no launches.
TEST(TestIngestorPlanCapture, RefusesAMultiLaunchPlanOfAHandlerThatDoesNotOptIn)
{
    // A handler that is unaware of the launches of a `sources` kernel reports none, so saving
    // would read the kernel's unused `source`. It is refused, and `source`, which is left
    // default as the loader leaves it, is not read: every launch is a kpack entry, and a capture
    // that read `source` would refuse the kernel as embedded_source.
    hipdnn_plugin_sdk::ingestor::KernelSource launch;
    launch.kind = KernelSourceKind::KPACK;
    auto kernel = packs::stubKernel(0x06, KernelSourceKind::KPACK);
    kernel.source = {};
    kernel.sources = {{"produce", launch}, {"consume", launch}};

    const packs::StubDispatchHandler handler;
    const auto plan = makeStubPlan(handler, std::move(kernel));

    const std::string message
        = expectSaveRefusal(*plan, HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "several launches");
    EXPECT_EQ(message.find("embedded_source"), std::string::npos) << message;
}

// Plans of the stub handlers, which prepare real code objects of the packed multi_launch
// shard and need no device. A launch is a `source` of the packed kernel.
class TestIngestorPlanCaptureStub : public ::testing::Test
{
protected:
    using Config = packs::MultiKernelStubHandler::Config;
    using Launch = packs::MultiKernelStubHandler::Launch;

    void SetUp() override
    {
        ASSERT_NO_FATAL_FAILURE(packs::loadPackedLaunchSource(_source));
    }

    static Config configFor(const std::string& alias)
    {
        Config config;
        config.alias = alias;
        config.tag = "stub";
        return config;
    }

    static IngestorPlanPayload captureKindOne(const hipdnn_plugin_sdk::IPlan<Handle>& plan)
    {
        const Handle handle;
        const auto saved = captureIngestorPlan(plan, handle);
        const auto* payload = std::get_if<IngestorPlanPayload>(&saved);
        EXPECT_NE(payload, nullptr) << "expected a kind 1 payload";
        return payload != nullptr ? *payload : IngestorPlanPayload{};
    }

    const hipdnn_plugin_sdk::ingestor::KernelSource& sourceOf(const std::string& launch) const
    {
        return _source.kernel.sources.at(launch);
    }

    packs::PackedLaunchSource _source;
};

TEST_F(TestIngestorPlanCaptureStub, SavesASingleLaunchPlanAsKindOne)
{
    // The handler opts in, and launches one kernel: the plan is still a kind 1 payload.
    auto config = configFor("hipkernel.capture_test.single.dispatch.v1");
    config.optsIn = true;
    config.workspaceBytes = 512;
    const packs::RegisteredStubHandler stub(config, _source.arch);
    const auto kernel = _source.singleLaunchKernel();
    const auto plan = makeStubPlan(stub.handler, kernel);

    const auto payload = captureKindOne(*plan);

    EXPECT_EQ(payload.kernelDescriptorId, kernel.kernelId);
    EXPECT_EQ(payload.workspaceBytes, 512U);
    EXPECT_EQ(payload.dispatchSymbol, config.alias);
    EXPECT_EQ(payload.launchValues, (MetadataValues{{"tag", std::string("stub")}}));
    EXPECT_EQ(payload.sourceKind, KernelSourceKind::KPACK);
    EXPECT_EQ(payload.symbol, sourceOf(packs::PACKED_PRODUCE_LAUNCH).symbol);
    EXPECT_EQ(payload.sha256, sourceOf(packs::PACKED_PRODUCE_LAUNCH).sha256);
    EXPECT_EQ(utilities::sha256Hex(payload.codeObject.data(), payload.codeObject.size()),
              payload.sha256);
    EXPECT_TRUE(serialization::detail::sameKernelSignature(
        payload.recordedSignature, sourceOf(packs::PACKED_PRODUCE_LAUNCH).signature));
}

TEST_F(TestIngestorPlanCaptureStub, SavesAHandlerLaunchingOneKernelFromASourcesKernelAsKindOne)
{
    // The kernel declares two launches, and the handler launches one of them for this
    // problem, as the split SDPA backward `dq` does without a broadcast dBias. It reports a
    // one-entry launch list with no name. It saves without the multi-kernel opt-in.
    auto config = configFor("hipkernel.capture_test.one_of_sources.dispatch.v1");
    config.launches = {Launch{"", packs::PACKED_CONSUME_LAUNCH}};
    const packs::RegisteredStubHandler stub(config, _source.arch);
    const auto plan = makeStubPlan(stub.handler, _source.kernel);

    const auto payload = captureKindOne(*plan);

    EXPECT_EQ(payload.symbol, sourceOf(packs::PACKED_CONSUME_LAUNCH).symbol);
    EXPECT_EQ(payload.sha256, sourceOf(packs::PACKED_CONSUME_LAUNCH).sha256);
    EXPECT_TRUE(serialization::detail::sameKernelSignature(
        payload.recordedSignature, sourceOf(packs::PACKED_CONSUME_LAUNCH).signature));
}

TEST_F(TestIngestorPlanCaptureStub, RecordsTheUserSuppliedUidsOfAKindOnePlan)
{
    auto config = configFor("hipkernel.capture_test.kind_one_uids.dispatch.v1");
    config.uids = {5, 9};
    const packs::RegisteredStubHandler stub(config, _source.arch);
    const auto plan = makeStubPlan(stub.handler, _source.singleLaunchKernel());

    const auto payload = captureKindOne(*plan);

    EXPECT_EQ(payload.runtimePassByValueUids, (std::vector<int64_t>{5, 9}));
    // The saved inputs hold the stub's tag and nothing for a user-supplied scalar.
    EXPECT_EQ(payload.launchValues, (MetadataValues{{"tag", std::string("stub")}}));
}

TEST_F(TestIngestorPlanCaptureStub, FillsNoUidForAPlanWithoutUserSuppliedScalars)
{
    const packs::RegisteredStubHandler stub(configFor("hipkernel.capture_test.no_uids.dispatch.v1"),
                                            _source.arch);
    const auto plan = makeStubPlan(stub.handler, _source.singleLaunchKernel());

    EXPECT_TRUE(captureKindOne(*plan).runtimePassByValueUids.empty());
}

// ---------------------------------------------------------------------------
// Real kpack plans
// ---------------------------------------------------------------------------

struct CaptureCase
{
    const PackedPlanCase* packedCase;
    std::string alias;
    MetadataValues launchValues;
    uint64_t workspaceBytes;
};

class TestIngestorPlanCaptureKpack : public ::testing::TestWithParam<CaptureCase>
{
};

TEST_P(TestIngestorPlanCaptureKpack, CapturesAKpackPlan)
{
    SKIP_IF_NO_DEVICES();
    const auto& param = GetParam();

    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    PackedPlan built;
    ASSERT_NO_FATAL_FAILURE(packs::buildPackedPlan(
        *param.packedCase, param.packedCase->captureGraph(), scratch.path(), built));
    if(built.plan == nullptr)
    {
        GTEST_SKIP() << "nothing was packed for this device (" << built.deviceProperties.gcnArchName
                     << ")";
    }
    const KernelDefinition& kernel = built.kernel;
    const auto& plan = built.plan;

    const Handle handle;
    const IngestorPlanPayload payload
        = std::get<IngestorPlanPayload>(captureIngestorPlan(*plan, handle));

    EXPECT_EQ(payload.kernelDescriptorId, kernel.kernelId);
    EXPECT_EQ(payload.workspaceBytes, param.workspaceBytes);
    EXPECT_EQ(payload.workspaceBytes, plan->getWorkspaceSize(handle));
    EXPECT_TRUE(payload.runtimePassByValueUids.empty());
    EXPECT_EQ(payload.dispatchSymbol, param.alias);
    EXPECT_EQ(payload.launchValues, param.launchValues);
    EXPECT_EQ(payload.sourceKind, KernelSourceKind::KPACK);
    EXPECT_EQ(payload.symbol, kernel.source.symbol);
    EXPECT_EQ(payload.sha256, kernel.source.sha256);
    EXPECT_EQ(utilities::sha256Hex(payload.codeObject.data(), payload.codeObject.size()),
              kernel.source.sha256);
    EXPECT_TRUE(hipdnn_plugin_sdk::archMatches(built.deviceProperties.gcnArchName,
                                               payload.target,
                                               hipdnn_plugin_sdk::ArchMatchMode::PREFIX))
        << payload.target << " does not serve " << built.deviceProperties.gcnArchName;
    EXPECT_TRUE(serialization::detail::sameKernelSignature(payload.recordedSignature,
                                                           kernel.source.signature));
    EXPECT_EQ(payload.providerVersion, HIP_KERNEL_PROVIDER_VERSION_STRING);

    const auto encoded = serialization::encodeIngestorPlan(payload);
    EXPECT_TRUE(serialization::decodeIngestorPlan(encoded.data(), encoded.size()) == payload);
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestIngestorPlanCaptureKpack,
    ::testing::Values(CaptureCase{&packs::POINTWISE_PACKED_PLAN_CASE,
                                  "hipkernel.pointwise.dispatch.v1",
                                  {{"input_a.uid", int64_t{packs::INPUT_A_UID}},
                                   {"input_b.uid", int64_t{packs::INPUT_B_UID}},
                                   {"output.uid", int64_t{packs::OUTPUT_UID}},
                                   {"block_size", int64_t{256}}},
                                  1024},
                      CaptureCase{&packs::CONV_FWD_PACKED_PLAN_CASE,
                                  "hipkernel.conv_fwd.dispatch.v1",
                                  {{"x.uid", int64_t{packs::CONV_X_UID}},
                                   {"w.uid", int64_t{packs::CONV_W_UID}},
                                   {"y.uid", int64_t{packs::CONV_Y_UID}},
                                   {"n", int64_t{1}},
                                   {"c", int64_t{1}},
                                   {"h", int64_t{3}},
                                   {"width", int64_t{3}},
                                   {"k", int64_t{1}},
                                   {"r", int64_t{2}},
                                   {"s", int64_t{2}},
                                   {"block_size", int64_t{64}}},
                                  0}),
    [](const ::testing::TestParamInfo<CaptureCase>& info) {
        return std::string(info.param.packedCase->name);
    });

TEST(TestIngestorPlanCapture, CapturesTheBenchmarkWinnersOwnWorkspace)
{
    SKIP_IF_NO_DEVICES();

    const ScopedDirectory scratch = claimScratchDirectory(SCRATCH_LABEL);
    DeviceProperties deviceProperties;
    std::filesystem::path packed;
    ASSERT_NO_FATAL_FAILURE(packs::copyPackedArchForDevice(
        packs::POINTWISE_PACKED_PLAN_CASE.root(), scratch.path(), deviceProperties, packed));
    if(packed.empty())
    {
        GTEST_SKIP() << "nothing was packed for this device (" << deviceProperties.gcnArchName
                     << ")";
    }

    KernelDefinition smallKernel;
    KernelDefinition largeKernel;
    ASSERT_NO_FATAL_FAILURE(
        fixtures::readPackedKernelDefinition(packed, packs::POINTWISE_B64_DESCRIPTOR, smallKernel));
    ASSERT_NO_FATAL_FAILURE(fixtures::readPackedKernelDefinition(
        packed, packs::POINTWISE_B256_DESCRIPTOR, largeKernel));
    ASSERT_NE(smallKernel.kernelId, largeKernel.kernelId);

    std::unique_ptr<GenericPlan<Handle>> smallPlan;
    std::unique_ptr<GenericPlan<Handle>> largePlan;
    GraphTensorBundle tensors;
    ASSERT_NO_FATAL_FAILURE(packs::makePackedPlan(packs::POINTWISE_PACKED_PLAN_CASE,
                                                  packs::POINTWISE_PACKED_PLAN_CASE.captureGraph(),
                                                  deviceProperties,
                                                  smallKernel,
                                                  smallPlan,
                                                  tensors));
    ASSERT_NO_FATAL_FAILURE(packs::makePackedPlan(packs::POINTWISE_PACKED_PLAN_CASE,
                                                  packs::POINTWISE_PACKED_PLAN_CASE.captureGraph(),
                                                  deviceProperties,
                                                  largeKernel,
                                                  largePlan,
                                                  tensors));
    const Handle handle;
    ASSERT_EQ(smallPlan->getWorkspaceSize(handle), 0U);
    ASSERT_EQ(largePlan->getWorkspaceSize(handle), 1024U);
    const hipdnn_plugin_sdk::IPlan<Handle>* const winner = smallPlan.get();

    // The winner is the candidate with the smaller workspace, so its own size differs from
    // the largest size the benchmarking plan reports.
    std::vector<BenchmarkPlan<Handle>::Candidate> candidates;
    candidates.push_back({largeKernel.kernelId, std::move(largePlan)});
    candidates.push_back({smallKernel.kernelId, std::move(smallPlan)});
    const BenchmarkPlan<Handle> plan(std::move(candidates),
                                     handle,
                                     [winner](const hipdnn_plugin_sdk::IPlan<Handle>& candidate,
                                              const Handle& /*handle*/,
                                              const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                                              uint32_t /*numDeviceBuffers*/,
                                              void* /*workspace*/) -> std::optional<double> {
                                         return &candidate == winner ? 1.0 : 5.0;
                                     });
    ASSERT_EQ(plan.getWorkspaceSize(handle), 1024U);

    const auto buffers = packs::deviceBuffersOf(tensors);
    const Workspace<> workspace(plan.getWorkspaceSize(handle));
    ASSERT_NE(workspace.get(), nullptr);
    plan.execute(handle, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace.get());
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    const auto payload = std::get<IngestorPlanPayload>(captureIngestorPlan(plan, handle));
    EXPECT_EQ(payload.kernelDescriptorId, smallKernel.kernelId);
    EXPECT_EQ(payload.workspaceBytes, 0U);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
