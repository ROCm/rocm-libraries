// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// What hipdnn_golden_data_tests registers is decided by planGoldenDataValidation():
// these bundles in this session produce these tests. The contract is the list of
// test kinds and names, so that is what these cases compare.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include "ReferenceGraphFixtures.hpp"
#include "harness/bundle/BundleRegistration.hpp"
#include "harness/bundle/IntegrationTestBundle.hpp"
#include "harness/reference-validation/GoldenDataPlan.hpp"

using hipdnn_integration_tests::ReferenceExecutorType;
using namespace hipdnn_integration_tests::bundle;
using hipdnn_integration_tests::bundle::fixtures::buildSdpaGraph;

// NOLINTBEGIN(readability-identifier-naming)

namespace
{

using Planned = std::tuple<PlannedKind, std::string, std::string>;

std::shared_ptr<IntegrationTestBundle> graphBundle(flatbuffers::DetachedBuffer graph,
                                                   bool hasGoldenOutputs)
{
    auto bundle = std::make_shared<IntegrationTestBundle>();
    bundle->graphBuffer = std::move(graph);
    bundle->hasGoldenOutputs = hasGoldenOutputs;
    return bundle;
}

detail::LoadedBundle loaded(const std::string& suite,
                            const std::string& test,
                            flatbuffers::DetachedBuffer graph,
                            bool hasGoldenOutputs = true)
{
    detail::LoadedBundle bundle;
    bundle.jsonPath = std::filesystem::path("bundles") / (suite + ".json");
    bundle.suiteName = suite;
    bundle.testName = test;
    bundle.bundle = graphBundle(std::move(graph), hasGoldenOutputs);
    return bundle;
}

// Pointwise is in the CPU op set only (outside the GPU op set).
flatbuffers::DetachedBuffer buildPointwiseGraph()
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 10, "in", DataType::FLOAT, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 11, "out", DataType::FLOAT, &strides, &dims));

    const auto pw = CreatePointwiseAttributes(builder,
                                              PointwiseMode::RELU_FWD,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              10,
                                              flatbuffers::nullopt,
                                              flatbuffers::nullopt,
                                              11);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "pw_node", DataType::FLOAT, NodeAttributes::PointwiseAttributes, pw.Union()));
    const auto graph = CreateGraphDirect(builder,
                                         "PointwiseGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);
    return builder.Release();
}

// CustomOp is in neither reference's op set, so no lane can cover it.
flatbuffers::DetachedBuffer buildCustomOpGraph()
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 10, "in", DataType::FLOAT, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 11, "out", DataType::FLOAT, &strides, &dims));

    const std::vector<int64_t> inputUids = {10};
    const std::vector<int64_t> outputUids = {11};
    const std::vector<uint8_t> data;
    const auto custom
        = CreateCustomOpAttributesDirect(builder, "test.custom_op", &inputUids, &outputUids, &data);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "custom_op_node",
                                     DataType::FLOAT,
                                     NodeAttributes::CustomOpAttributes,
                                     custom.Union()));
    const auto graph = CreateGraphDirect(builder,
                                         "CustomOpGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);
    return builder.Release();
}

// The live gap table may be empty, so the gap path runs against this one: a GPU gap the
// fixture bundles hit, and a CPU gap on a shape the CPU lane finds too costly.
const std::vector<KnownReferenceGap>& fixtureGaps()
{
    static const std::vector<KnownReferenceGap> s_gaps = {
        {ReferenceExecutorType::GPU, "quick_SdpaFwd_gpu_gap_Small.Small", "fixture GPU gap"},
        {ReferenceExecutorType::CPU, "quick_SdpaFwd_costly_cpu_gap.Small", "fixture CPU gap"},
    };
    return s_gaps;
}

GoldenDataSession session(bool cpu, bool gpu, bool gpuHasDevice)
{
    GoldenDataSession s;
    s.cpuSelected = cpu;
    s.gpuSelected = gpu;
    s.gpuHasDevice = gpuHasDevice;
    s.gaps = &fixtureGaps();
    return s;
}

std::vector<Planned> kindsAndNames(const GoldenDataPlan& plan)
{
    std::vector<Planned> out;
    out.reserve(plan.tests.size());
    for(const auto& test : plan.tests)
    {
        out.emplace_back(test.kind, test.suiteName, test.testName);
    }
    return out;
}

class TestGoldenDataPlan : public ::testing::Test
{
protected:
    // One bundle for each way a lane can judge a bundle:
    //   0 pointwise            CPU validates; outside the GPU set
    //   1 costly Sdpa          too costly for CPU; GPU validates
    //   2 ragged Sdpa          both validate (no gap entry)
    //   3 GPU-gap Sdpa         CPU validates; a known gap for GPU (fixtureGaps())
    //   4 no golden outputs    nothing to validate
    //   5 custom op            outside both sets
    std::vector<detail::LoadedBundle> _bundles;

    void SetUp() override
    {
        _bundles.push_back(loaded("quick_Pointwise_x", "Small", buildPointwiseGraph()));
        _bundles.push_back(loaded("quick_SdpaFwd_x", "Large", buildSdpaGraph(8192)));
        _bundles.push_back(loaded(
            "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small", "Small", buildSdpaGraph(256)));
        _bundles.push_back(loaded("quick_SdpaFwd_gpu_gap_Small", "Small", buildSdpaGraph(256)));
        _bundles.push_back(loaded("quick_SdpaFwd_y", "Small", buildSdpaGraph(256), false));
        _bundles.push_back(loaded("quick_CustomOp_x", "Small", buildCustomOpGraph()));
    }
};

} // namespace

// The common CI shape. The costly bundle is left to the GPU lane, which runs, so
// the CPU lane registers nothing for it. Both lanes validate the ragged bundle; the GPU-gap
// bundle is a known gap for the GPU lane, which asserts the decline. Only the custom op,
// which no lane covers, fails.
TEST_F(TestGoldenDataPlan, BothLanesWithADeviceCoverEachBundleOnceOrFailIt)
{
    const auto plan = planGoldenDataValidation(_bundles, session(true, true, true));

    const std::vector<Planned> expected{
        {PlannedKind::VALIDATE, "quick_Pointwise_x_CpuRef", "Small"},
        {PlannedKind::VALIDATE,
         "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small_CpuRef",
         "Small"},
        {PlannedKind::VALIDATE, "quick_SdpaFwd_gpu_gap_Small_CpuRef", "Small"},
        {PlannedKind::VALIDATE, "quick_SdpaFwd_x_GpuRef", "Large"},
        {PlannedKind::VALIDATE,
         "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small_GpuRef",
         "Small"},
        {PlannedKind::EXPECT_DECLINE, "quick_SdpaFwd_gpu_gap_Small_GpuRef", "Small"},
        {PlannedKind::FAIL, "quick_CustomOp_x_Unvalidated", "Small"},
    };
    EXPECT_EQ(kindsAndNames(plan), expected);
}

// A selected GPU lane with no device covers nothing, so the CPU lane can no longer
// leave the costly bundle to it: that bundle gets a skipping test naming the gap.
// The GPU lane still registers its tests; they skip in SetUp().
TEST_F(TestGoldenDataPlan, NoDeviceTurnsTheCostExclusionIntoASkipNamingTheGap)
{
    const auto plan = planGoldenDataValidation(_bundles, session(true, true, false));

    const std::vector<Planned> expected{
        {PlannedKind::VALIDATE, "quick_Pointwise_x_CpuRef", "Small"},
        {PlannedKind::SKIP, "quick_SdpaFwd_x_CpuRef", "Large"},
        {PlannedKind::VALIDATE,
         "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small_CpuRef",
         "Small"},
        {PlannedKind::VALIDATE, "quick_SdpaFwd_gpu_gap_Small_CpuRef", "Small"},
        {PlannedKind::VALIDATE, "quick_SdpaFwd_x_GpuRef", "Large"},
        {PlannedKind::VALIDATE,
         "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small_GpuRef",
         "Small"},
        {PlannedKind::EXPECT_DECLINE, "quick_SdpaFwd_gpu_gap_Small_GpuRef", "Small"},
        {PlannedKind::FAIL, "quick_CustomOp_x_Unvalidated", "Small"},
    };
    EXPECT_EQ(kindsAndNames(plan), expected);
}

// With one --reference the other lane is out of scope by the caller's choice, so
// nothing is cross-checked: the custom op gets no _Unvalidated failure.
TEST_F(TestGoldenDataPlan, ASingleLaneChecksNothingAcrossLanes)
{
    const std::vector<Planned> cpuOnly{
        {PlannedKind::VALIDATE, "quick_Pointwise_x_CpuRef", "Small"},
        {PlannedKind::SKIP, "quick_SdpaFwd_x_CpuRef", "Large"},
        {PlannedKind::VALIDATE,
         "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small_CpuRef",
         "Small"},
        {PlannedKind::VALIDATE, "quick_SdpaFwd_gpu_gap_Small_CpuRef", "Small"},
    };
    EXPECT_EQ(kindsAndNames(planGoldenDataValidation(_bundles, session(true, false, true))),
              cpuOnly);

    const std::vector<Planned> gpuOnly{
        {PlannedKind::VALIDATE, "quick_SdpaFwd_x_GpuRef", "Large"},
        {PlannedKind::VALIDATE,
         "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small_GpuRef",
         "Small"},
        {PlannedKind::EXPECT_DECLINE, "quick_SdpaFwd_gpu_gap_Small_GpuRef", "Small"},
    };
    EXPECT_EQ(kindsAndNames(planGoldenDataValidation(_bundles, session(false, true, true))),
              gpuOnly);
}

// The harness asserts whatever entry the plan hands it and looks nothing up, so the
// entry has to be the one for that test's own lane and bundle.
TEST_F(TestGoldenDataPlan, EachExpectedDeclineCarriesItsOwnLanesGapEntry)
{
    const auto plan = planGoldenDataValidation(_bundles, session(true, true, true));

    for(const auto& test : plan.tests)
    {
        SCOPED_TRACE(test.suiteName + "." + test.testName);
        if(test.kind != PlannedKind::EXPECT_DECLINE)
        {
            EXPECT_FALSE(test.gap.has_value());
            continue;
        }
        const auto& bundle = _bundles.at(test.bundleIndex);
        ASSERT_TRUE(test.gap.has_value());
        ASSERT_TRUE(test.reference.has_value());
        EXPECT_EQ(test.gap->reference, *test.reference);
        EXPECT_EQ(std::string(test.gap->bundleId), bundle.suiteName + "." + bundle.testName);
    }
}

// The failure has to say what each lane did with the bundle, or it cannot be acted
// on: "outside both op sets" and "left to a GPU lane that cannot run it" are fixed
// in different places.
TEST_F(TestGoldenDataPlan, AnUnvalidatedFailureNamesEachLanesVerdictAndTheBundle)
{
    const auto plan = planGoldenDataValidation(_bundles, session(true, true, true));

    ASSERT_FALSE(plan.tests.empty());
    const auto& failure = plan.tests.back();
    ASSERT_EQ(failure.kind, PlannedKind::FAIL);
    EXPECT_NE(failure.message.find(std::string("CpuRef: ") + toString(LaneVerdict::OUTSIDE_OP_SET)),
              std::string::npos)
        << failure.message;
    EXPECT_NE(failure.message.find(std::string("GpuRef: ") + toString(LaneVerdict::OUTSIDE_OP_SET)),
              std::string::npos)
        << failure.message;
    EXPECT_NE(failure.message.find(_bundles.at(failure.bundleIndex).jsonPath.string()),
              std::string::npos)
        << failure.message;
}

// What one lane makes of one bundle, before any session fact is applied. The order
// matters: a gap entry only changes the outcome for a bundle the lane would
// otherwise validate, so a costly shape stays TOO_COSTLY even when it is listed.
TEST(TestGoldenDataPlanJudgeLane, EachBundleGetsTheVerdictItsLaneEarns)
{
    struct Row
    {
        const char* label;
        std::shared_ptr<IntegrationTestBundle> bundle;
        const char* bundleId;
        ReferenceExecutorType reference;
        LaneVerdict expected;
    };

    const std::vector<Row> rows{
        {"no golden outputs",
         graphBundle(buildSdpaGraph(256), false),
         "quick_SdpaFwd_x.Small",
         ReferenceExecutorType::CPU,
         LaneVerdict::NO_GOLDEN_OUTPUTS},
        {"op outside the reference's set",
         graphBundle(buildPointwiseGraph(), true),
         "quick_Pointwise_x.Small",
         ReferenceExecutorType::GPU,
         LaneVerdict::OUTSIDE_OP_SET},
        {"too costly for the CPU reference",
         graphBundle(buildSdpaGraph(8192), true),
         "quick_SdpaFwd_x.Small",
         ReferenceExecutorType::CPU,
         LaneVerdict::TOO_COSTLY},
        {"cost is checked before a gap entry",
         graphBundle(buildSdpaGraph(8192), true),
         "quick_SdpaFwd_costly_cpu_gap.Small",
         ReferenceExecutorType::CPU,
         LaneVerdict::TOO_COSTLY},
        {"a gap entry for this reference",
         graphBundle(buildSdpaGraph(256), true),
         "quick_SdpaFwd_gpu_gap_Small.Small",
         ReferenceExecutorType::GPU,
         LaneVerdict::KNOWN_GAP},
        {"a gap entry for the other reference only",
         graphBundle(buildSdpaGraph(256), true),
         "quick_SdpaFwd_gpu_gap_Small.Small",
         ReferenceExecutorType::CPU,
         LaneVerdict::VALIDATE},
        {"the cost gate is CPU-only",
         graphBundle(buildSdpaGraph(8192), true),
         "standard_SdpaFwd_x.Medium",
         ReferenceExecutorType::GPU,
         LaneVerdict::VALIDATE},
    };

    for(const auto& row : rows)
    {
        SCOPED_TRACE(row.label);
        EXPECT_EQ(judgeLane(*row.bundle, row.bundleId, row.reference, fixtureGaps()), row.expected);
    }
}

// A bundle that switches a reference off has said it does not want that lane to grade
// it. The lane says so out loud under the bundle's own name, and the bundle still
// counts as accounted for: a deliberate opt-out is not an `_Unvalidated` failure.
TEST(TestGoldenDataPlanDisabledLane, ADisabledLaneIsAVisibleSkipNotAnUnvalidatedFailure)
{
    const auto bundle = loaded("quick_Pointwise_x", "Small", buildPointwiseGraph());
    bundle.bundle->metadata.noCpuReference = true;

    const auto plan = planGoldenDataValidation({bundle}, session(true, true, true));

    // The GpuRef lane has no pointwise coverage, so nothing else could account for it.
    ASSERT_EQ(plan.tests.size(), 1u);
    EXPECT_EQ(plan.tests.front().kind, PlannedKind::SKIP);
    EXPECT_EQ(plan.tests.front().suiteName, "quick_Pointwise_x_CpuRef");
    EXPECT_NE(plan.tests.front().message.find("no_cpu_reference"), std::string::npos)
        << plan.tests.front().message;
    EXPECT_EQ(plan.lanes.at(0).disabledByMetadata, 1u);
    EXPECT_EQ(plan.lanes.at(0).validated, 0u);
}

// The flag stands in for the lane's run, so a gap entry for the same lane would never
// be consulted again and could never go stale. That has to be loud.
TEST(TestGoldenDataPlanDisabledLane, AFlagBesideAKnownGapEntryFailsNamingBoth)
{
    const auto bundle = loaded("quick_SdpaFwd_gpu_gap_Small", "Small", buildSdpaGraph(256));
    bundle.bundle->metadata.noGpuReference = true;

    const auto plan = planGoldenDataValidation({bundle}, session(true, true, true));

    // fixtureGaps() lists the GPU lane of this bundle only, so the CPU lane is unaffected.
    const std::vector<Planned> expected{
        {PlannedKind::VALIDATE, "quick_SdpaFwd_gpu_gap_Small_CpuRef", "Small"},
        {PlannedKind::FAIL, "quick_SdpaFwd_gpu_gap_Small_GpuRef", "Small"},
    };
    EXPECT_EQ(kindsAndNames(plan), expected);
    const auto& failure = plan.tests.back();
    EXPECT_NE(failure.message.find("no_gpu_reference"), std::string::npos) << failure.message;
    EXPECT_NE(failure.message.find("knownReferenceGaps()"), std::string::npos) << failure.message;
}

TEST(TestGoldenDataPlanJudgeLane, ADisabledReferenceIsJudgedBeforeItsOpSetOrCost)
{
    const auto costly = graphBundle(buildSdpaGraph(8192), true);
    costly->metadata.noCpuReference = true;
    EXPECT_EQ(judgeLane(*costly, "quick_SdpaFwd_x.Small", ReferenceExecutorType::CPU),
              LaneVerdict::DISABLED_BY_METADATA);
    // The other lane is untouched.
    EXPECT_EQ(judgeLane(*costly, "quick_SdpaFwd_x.Small", ReferenceExecutorType::GPU),
              LaneVerdict::VALIDATE);

    const auto outsideOpSet = graphBundle(buildPointwiseGraph(), true);
    outsideOpSet->metadata.noGpuReference = true;
    EXPECT_EQ(judgeLane(*outsideOpSet, "quick_Pointwise_x.Small", ReferenceExecutorType::GPU),
              LaneVerdict::DISABLED_BY_METADATA);

    const auto gap = graphBundle(buildSdpaGraph(256), true);
    gap->metadata.noGpuReference = true;
    EXPECT_EQ(
        judgeLane(
            *gap, "quick_SdpaFwd_gpu_gap_Small.Small", ReferenceExecutorType::GPU, fixtureGaps()),
        LaneVerdict::DISABLED_WITH_GAP_ENTRY);
}

// NOLINTEND(readability-identifier-naming)
