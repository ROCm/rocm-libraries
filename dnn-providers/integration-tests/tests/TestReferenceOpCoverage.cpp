// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The reference supported-op sets are a commitment: a bundle inside a set gets a
// validation test with no skip path, and one outside it is silently absent from the
// suite. Both halves of that need pinning.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include "ReferenceGraphFixtures.hpp"
#include "harness/bundle/BundleDiscovery.hpp"
#include "harness/reference-validation/ReferenceOpCoverage.hpp"

using hipdnn_integration_tests::ReferenceExecutorType;
using hipdnn_integration_tests::bundle::deriveTestName;
using hipdnn_integration_tests::bundle::discoverBundles;
using hipdnn_integration_tests::bundle::findKnownReferenceGap;
using hipdnn_integration_tests::bundle::formatUncoveredOps;
using hipdnn_integration_tests::bundle::graphNodeTypes;
using hipdnn_integration_tests::bundle::K_UNREADABLE_GRAPH;
using hipdnn_integration_tests::bundle::KnownReferenceGap;
using hipdnn_integration_tests::bundle::knownReferenceGaps;
using hipdnn_integration_tests::bundle::NodeAttributes;
using hipdnn_integration_tests::bundle::referenceCoversGraph;
using hipdnn_integration_tests::bundle::referenceShapeIsAffordable;
using hipdnn_integration_tests::bundle::referenceSupportedOps;
using hipdnn_integration_tests::bundle::uncoveredNodeTypes;
using hipdnn_integration_tests::bundle::fixtures::buildBatchnormGraph;
using hipdnn_integration_tests::bundle::fixtures::buildSdpaBackwardGraph;
using hipdnn_integration_tests::bundle::fixtures::buildSdpaGraph;

// NOLINTBEGIN(readability-identifier-naming)

// ---------------------------------------------------------------------------
// The sets themselves
// ---------------------------------------------------------------------------

TEST(TestReferenceOpCoverage, BothReferenceSetsAreNonEmpty)
{
    EXPECT_FALSE(referenceSupportedOps(ReferenceExecutorType::CPU).empty());
    EXPECT_FALSE(referenceSupportedOps(ReferenceExecutorType::GPU).empty());
}

// The two references cover different ops on purpose — the GPU one dispatches
// through a signature-keyed plan registry and grows only as builders are written.
// If these ever became identical the split would be pointless, so it is worth
// noticing.
TEST(TestReferenceOpCoverage, SetsAreIndependent)
{
    EXPECT_NE(referenceSupportedOps(ReferenceExecutorType::CPU),
              referenceSupportedOps(ReferenceExecutorType::GPU));
}

// ---------------------------------------------------------------------------
// Graph inspection
// ---------------------------------------------------------------------------

TEST(TestReferenceOpCoverage, NodeTypesAreReadFromTheGraph)
{
    const auto graph = buildBatchnormGraph();
    const auto types = graphNodeTypes(graph.data(), graph.size());

    ASSERT_TRUE(types.has_value());
    ASSERT_EQ(types->size(), 1u);
    EXPECT_EQ(*types->begin(), NodeAttributes::BatchnormInferenceAttributes);
}

// An unreadable buffer must not be treated as "covered by everything" — that would
// register a validation test for a bundle nobody can run.
TEST(TestReferenceOpCoverage, UnreadableGraphIsNotCovered)
{
    const std::vector<uint8_t> garbage(64, 0xAB);

    EXPECT_FALSE(graphNodeTypes(garbage.data(), garbage.size()).has_value());
    EXPECT_FALSE(referenceCoversGraph(ReferenceExecutorType::CPU, garbage.data(), garbage.size()));
    EXPECT_FALSE(referenceCoversGraph(ReferenceExecutorType::GPU, garbage.data(), garbage.size()));
}

// "Not covered" and "nothing is uncovered" must not both be true of one graph: the
// registration log prints an exclusion count next to the ops responsible for it, so
// an unreadable graph that named no ops would report a gap with no reason attached.
TEST(TestReferenceOpCoverage, UnreadableGraphNamesItselfAsTheReason)
{
    const std::vector<uint8_t> garbage(64, 0xAB);

    const auto uncovered
        = uncoveredNodeTypes(ReferenceExecutorType::CPU, garbage.data(), garbage.size());
    ASSERT_EQ(uncovered.size(), 1u);
    EXPECT_EQ(uncovered.front(), K_UNREADABLE_GRAPH);
}

// ---------------------------------------------------------------------------
// Coverage decision
// ---------------------------------------------------------------------------

TEST(TestReferenceOpCoverage, CpuCoversBatchnormInference)
{
    const auto graph = buildBatchnormGraph();
    EXPECT_TRUE(referenceCoversGraph(ReferenceExecutorType::CPU, graph.data(), graph.size()));
    EXPECT_TRUE(uncoveredNodeTypes(ReferenceExecutorType::CPU, graph.data(), graph.size()).empty());
}

// The CPU reference covers all 22 operations; the GPU reference covers the 21 non-Pointwise
// operations (including Batchnorm) and leaves PointwiseAttributes and unsupported ops (e.g.
// CustomOpAttributes) uncovered.
TEST(TestReferenceOpCoverage,
     DeviceCoversBatchnormAndAllNonPointwiseOpsExcludesPointwiseAndCustomOp)
{
    const std::set<NodeAttributes> expectedGpuOps = {
        NodeAttributes::BatchnormInferenceAttributes,
        NodeAttributes::BatchnormInferenceAttributesVarianceExt,
        NodeAttributes::BatchnormAttributes,
        NodeAttributes::BatchnormBackwardAttributes,
        NodeAttributes::BlockScaleQuantizeAttributes,
        NodeAttributes::BlockScaleDequantizeAttributes,
        NodeAttributes::ConvolutionFwdAttributes,
        NodeAttributes::ConvolutionBwdAttributes,
        NodeAttributes::ConvolutionWrwAttributes,
        NodeAttributes::LayernormAttributes,
        NodeAttributes::LayernormBackwardAttributes,
        NodeAttributes::MatmulAttributes,
        NodeAttributes::MoeGroupedMatmulAttributes,
        NodeAttributes::MoeGroupedMatmulBwdAttributes,
        NodeAttributes::ReductionAttributes,
        NodeAttributes::ResampleFwdAttributes,
        NodeAttributes::ResampleBwdAttributes,
        NodeAttributes::RMSNormAttributes,
        NodeAttributes::RMSNormBackwardAttributes,
        NodeAttributes::SdpaAttributes,
        NodeAttributes::SdpaBackwardAttributes,
    };
    std::set<NodeAttributes> expectedCpuOps = expectedGpuOps;
    expectedCpuOps.insert(NodeAttributes::PointwiseAttributes);

    EXPECT_EQ(referenceSupportedOps(ReferenceExecutorType::CPU), expectedCpuOps);
    EXPECT_EQ(referenceSupportedOps(ReferenceExecutorType::GPU), expectedGpuOps);

    const auto batchnormGraph = buildBatchnormGraph();
    EXPECT_TRUE(referenceCoversGraph(
        ReferenceExecutorType::GPU, batchnormGraph.data(), batchnormGraph.size()));
    EXPECT_TRUE(
        uncoveredNodeTypes(ReferenceExecutorType::GPU, batchnormGraph.data(), batchnormGraph.size())
            .empty());

    const auto buildSingleNodeGraph = [](NodeAttributes attrType) {
        using namespace hipdnn_flatbuffers_sdk::data_objects;
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> dims = {1, 2, 2, 2};
        const auto strides = hipdnn_data_sdk::utilities::generateStrides(dims);
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(
            CreateTensorAttributesDirect(builder, 1, "in", DataType::FLOAT, &strides, &dims));
        tensors.push_back(
            CreateTensorAttributesDirect(builder, 2, "out", DataType::FLOAT, &strides, &dims));

        std::vector<flatbuffers::Offset<Node>> nodes;
        if(attrType == NodeAttributes::PointwiseAttributes)
        {
            const auto pw = CreatePointwiseAttributes(builder,
                                                      PointwiseMode::RELU_FWD,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      1,
                                                      flatbuffers::nullopt,
                                                      flatbuffers::nullopt,
                                                      2);
            nodes.push_back(CreateNodeDirect(builder, "pw", DataType::FLOAT, attrType, pw.Union()));
        }
        else
        {
            const std::vector<int64_t> inputUids = {1};
            const std::vector<int64_t> outputUids = {2};
            const std::vector<uint8_t> data;
            const auto custom = CreateCustomOpAttributesDirect(
                builder, "test.custom_op", &inputUids, &outputUids, &data);
            nodes.push_back(
                CreateNodeDirect(builder, "custom", DataType::FLOAT, attrType, custom.Union()));
        }
        const auto graph = CreateGraphDirect(
            builder, "g", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
        builder.Finish(graph);
        return builder.Release();
    };

    const auto pointwiseGraph = buildSingleNodeGraph(NodeAttributes::PointwiseAttributes);
    EXPECT_TRUE(referenceCoversGraph(
        ReferenceExecutorType::CPU, pointwiseGraph.data(), pointwiseGraph.size()));
    EXPECT_FALSE(referenceCoversGraph(
        ReferenceExecutorType::GPU, pointwiseGraph.data(), pointwiseGraph.size()));
    const auto uncoveredPw = uncoveredNodeTypes(
        ReferenceExecutorType::GPU, pointwiseGraph.data(), pointwiseGraph.size());
    ASSERT_EQ(uncoveredPw.size(), 1u);
    EXPECT_EQ(uncoveredPw.front(), "PointwiseAttributes");

    const auto customGraph = buildSingleNodeGraph(NodeAttributes::CustomOpAttributes);
    EXPECT_FALSE(
        referenceCoversGraph(ReferenceExecutorType::CPU, customGraph.data(), customGraph.size()));
    EXPECT_FALSE(
        referenceCoversGraph(ReferenceExecutorType::GPU, customGraph.data(), customGraph.size()));
    EXPECT_EQ(
        referenceSupportedOps(ReferenceExecutorType::GPU).count(NodeAttributes::CustomOpAttributes),
        0u);
}

// ---------------------------------------------------------------------------
// Registration diagnostic
//
// The exclusion tally alone says a gap exists without saying which op to
// implement to close it, which is what made uncoveredNodeTypes() dead code.
// ---------------------------------------------------------------------------

TEST(TestReferenceOpCoverage, NoExclusionsAddsNothingToTheSummary)
{
    EXPECT_EQ(formatUncoveredOps({}), "");
}

TEST(TestReferenceOpCoverage, ExcludedOpsAreNamedAndSeparated)
{
    EXPECT_EQ(formatUncoveredOps({"BatchnormInferenceAttributes"}),
              " (BatchnormInferenceAttributes)");
    EXPECT_EQ(formatUncoveredOps({"ReductionAttributes", "ConvolutionBwdDataAttributes"}),
              " (ConvolutionBwdDataAttributes, ReductionAttributes)");
}

// The gap table is load-bearing: an entry inverts a bundle's expectation, so a
// malformed one silently stops validating real data. These pin its shape.
//
// A bundle id may legitimately appear under both references — the varlen bundles
// are declined by each for its own reason — so the invariant is that a lookup
// returns an entry belonging to the reference asked for, not that the other
// reference has none.
TEST(TestReferenceOpCoverage, KnownGapLookupIsScopedToTheReferenceAsked)
{
    for(const auto& gap : knownReferenceGaps())
    {
        const auto* found = findKnownReferenceGap(gap.reference, gap.bundleId);
        ASSERT_NE(found, nullptr) << gap.bundleId << " is not findable under its own reference";
        EXPECT_EQ(found->reference, gap.reference);
        EXPECT_EQ(found->bundleId, gap.bundleId);
    }
}

// Both references run the fp8 forward bundles (the GPU plan dequantizes first, as the CPU one
// does), so neither may list them: a gap entry would stop validating them against golden data.
TEST(TestReferenceOpCoverage, Fp8BundlesAreNotListedAsGaps)
{
    for(const char* bundleId : {"quick_SdpaFwd_bhsd_fp8_hd128_causal_group_Small.Small",
                                "quick_SdpaFwd_bhsd_fp8_hd128_causal_batch_Small.Small",
                                "quick_SdpaFwd_bhsd_fp8_hd128_nomask_batch_Small.Small"})
    {
        EXPECT_EQ(findKnownReferenceGap(ReferenceExecutorType::CPU, bundleId), nullptr) << bundleId;
        EXPECT_EQ(findKnownReferenceGap(ReferenceExecutorType::GPU, bundleId), nullptr) << bundleId;
    }
}

// Both references run every BSHD forward bundle: ragged (native ragged plans), paged and ragged Q
// over paged K/V (the dense plan and the ragged-as-dense rewrite), with or without sinks, and
// dense graphs with a stats (LSE) output. So neither may list them: a gap entry would stop
// validating them against golden data. The ids
// come from discovering the bundles the build copies next to the test binary, so the expected
// list must name exactly the registered BSHD bundles.
TEST(TestReferenceOpCoverage, RaggedBundlesAreNotListedAsGaps)
{
    const auto dataDir = hipdnn_data_sdk::utilities::getCurrentExecutableDirectory()
                         / "../lib/integration-test-bundles";
    const auto raggedDir = dataDir / "quick" / "SdpaFwd" / "bshd";
    ASSERT_TRUE(std::filesystem::is_directory(raggedDir))
        << "Ragged bundle directory not found: " << raggedDir;

    // Discovery is scoped to the ragged subtree, so names are derived again against the data
    // root, the way registration names them.
    std::set<std::string> discovered;
    for(const auto& bundle : discoverBundles(raggedDir))
    {
        const auto name = deriveTestName(bundle.jsonPath, dataDir);
        discovered.insert(name.suiteName + "." + name.testName);
    }

    const std::set<std::string> expected = {
        "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_Small.Small",
        "quick_SdpaFwd_bshd_bf16_hd128_nomask_ragged_Small.Small",
        "quick_SdpaFwd_bshd_bf16_hd192_causal_ragged_Small.Small",
        "quick_SdpaFwd_bshd_bf16_hd192_nomask_ragged_Small.Small",
        "quick_SdpaFwd_bshd_bf16_hd128_causal_paged_Decode.Decode",
        "quick_SdpaFwd_bshd_bf16_hd128_causal_ragged_paged_Mixed.Mixed",
        "quick_SdpaFwd_bshd_bf16_hd64_causal_paged_sinks_Decode.Decode",
        "quick_SdpaFwd_bshd_bf16_hd64_window_ragged_paged_sinks_Mixed.Mixed",
        "quick_SdpaFwd_bshd_fp16_hd64_causal_paged_SpecDecode.SpecDecode",
        "quick_SdpaFwd_bshd_fp16_hd64_causal_paged_sinks_Decode.Decode",
        "quick_SdpaFwd_bshd_fp16_hd64_window_ragged_paged_Mixed.Mixed",
        "quick_SdpaFwd_bshd_bf16_hd128_causal_gqa_stats_Small.Small",
        "quick_SdpaFwd_bshd_fp16_hd64_nomask_stats_Small.Small",
    };
    EXPECT_EQ(discovered, expected);

    for(const auto& bundleId : discovered)
    {
        EXPECT_EQ(findKnownReferenceGap(ReferenceExecutorType::CPU, bundleId), nullptr) << bundleId;
        EXPECT_EQ(findKnownReferenceGap(ReferenceExecutorType::GPU, bundleId), nullptr) << bundleId;
    }
}

// The live table may be empty, so the scoping is also pinned on a table of our own with one id
// under both references.
TEST(TestReferenceOpCoverage, KnownGapTableLookupIsScopedToTheReferenceAsked)
{
    const std::vector<KnownReferenceGap> gaps = {
        {ReferenceExecutorType::CPU, "a.Small", "cpu reason"},
        {ReferenceExecutorType::GPU, "a.Small", "gpu reason"},
    };
    for(const auto type : {ReferenceExecutorType::CPU, ReferenceExecutorType::GPU})
    {
        const auto* found = findKnownReferenceGap(gaps, type, "a.Small");
        ASSERT_NE(found, nullptr);
        EXPECT_EQ(found->reference, type);
    }
    EXPECT_EQ(findKnownReferenceGap(gaps, ReferenceExecutorType::GPU, "b.Small"), nullptr);
}

TEST(TestReferenceOpCoverage, KnownGapLookupMissesAreNull)
{
    EXPECT_EQ(findKnownReferenceGap(ReferenceExecutorType::GPU, "no_such_bundle.Case"), nullptr);
    EXPECT_EQ(findKnownReferenceGap(ReferenceExecutorType::CPU, ""), nullptr);
}

// A gap with no reason is just a silently disabled bundle, which is the thing the
// list exists to avoid. A duplicated one means two entries disagree about why.
TEST(TestReferenceOpCoverage, EveryKnownGapCarriesAReasonAndIsUnique)
{
    std::set<std::pair<int, std::string>> seen;
    for(const auto& gap : knownReferenceGaps())
    {
        EXPECT_FALSE(gap.bundleId.empty());
        EXPECT_FALSE(gap.reason.empty()) << gap.bundleId << " has no reason recorded";
        EXPECT_TRUE(seen.emplace(static_cast<int>(gap.reference), std::string(gap.bundleId)).second)
            << "duplicate gap entry for " << gap.bundleId;
    }
}

// The CPU reference is scalar, so it validates Sdpa only for quick-tier bundles at
// modest shapes. Both caps are needed: tier alone would keep the seq-4096 bundle
// (it lives in quick and takes minutes), and size alone would keep the whole
// standard tier. Neither excluded bundle goes unverified -- the GPU lane has them.
TEST(TestReferenceOpCoverage, CpuSdpaIsLimitedToQuickTier)
{
    const auto graph = buildSdpaGraph(256);

    EXPECT_TRUE(referenceShapeIsAffordable(
        ReferenceExecutorType::CPU, "quick_SdpaFwd_x.Small", graph.data(), graph.size()));
    EXPECT_FALSE(referenceShapeIsAffordable(
        ReferenceExecutorType::CPU, "standard_SdpaFwd_x.Medium", graph.data(), graph.size()));
}

TEST(TestReferenceOpCoverage, CpuSdpaIsLimitedByWorkingSet)
{
    // Not named `small`: <rpcndr.h> defines that as a macro on Windows.
    const auto smallGraph = buildSdpaGraph(256);
    const auto hugeGraph = buildSdpaGraph(8192);

    EXPECT_TRUE(referenceShapeIsAffordable(
        ReferenceExecutorType::CPU, "quick_SdpaFwd_x.Small", smallGraph.data(), smallGraph.size()));
    EXPECT_FALSE(referenceShapeIsAffordable(
        ReferenceExecutorType::CPU, "quick_SdpaFwd_x.Small", hugeGraph.data(), hugeGraph.size()));
}

// The scalar CPU backward costs far more than the forward at the same element count, so it
// has its own cap in multiply-accumulates. The two shapes are the checked-in quick
// SdpaBackward bundles on either side of it: the 64-row padded/GQA bundles (about a
// second) and the 256x128 head bundles (tens of seconds each, enough together to time out
// the whole quick suite).
TEST(TestReferenceOpCoverage, CpuSdpaBackwardIsLimitedByCost)
{
    const auto cheap = buildSdpaBackwardGraph(2, 4, 64, 96, 64);
    const auto costly = buildSdpaBackwardGraph(1, 1, 256, 256, 128);

    EXPECT_TRUE(referenceShapeIsAffordable(
        ReferenceExecutorType::CPU, "quick_SdpaBackward_x.Small", cheap.data(), cheap.size()));
    EXPECT_FALSE(referenceShapeIsAffordable(
        ReferenceExecutorType::CPU, "quick_SdpaBackward_x.Small", costly.data(), costly.size()));
}

TEST(TestReferenceOpCoverage, CpuSdpaBackwardIsLimitedToQuickTier)
{
    const auto cheap = buildSdpaBackwardGraph(2, 4, 64, 96, 64);

    EXPECT_FALSE(referenceShapeIsAffordable(
        ReferenceExecutorType::CPU, "standard_SdpaBackward_x.Small", cheap.data(), cheap.size()));
}

TEST(TestReferenceOpCoverage, SdpaBackwardCostGateIsCpuOnly)
{
    const auto costly = buildSdpaBackwardGraph(1, 1, 256, 256, 128);

    EXPECT_TRUE(referenceShapeIsAffordable(
        ReferenceExecutorType::GPU, "quick_SdpaBackward_x.Small", costly.data(), costly.size()));
}

// The gate is CPU-only: the GPU reference runs every one of these in milliseconds
// and is what keeps the excluded bundles covered.
TEST(TestReferenceOpCoverage, OnlyTheCpuReferenceIsGatedOnCost)
{
    const auto huge = buildSdpaGraph(8192);

    EXPECT_TRUE(referenceShapeIsAffordable(
        ReferenceExecutorType::GPU, "standard_SdpaFwd_x.Medium", huge.data(), huge.size()));
}

// Non-Sdpa ops are cheap at every checked-in shape, so neither cap applies to them
// -- a standard-tier batchnorm bundle must still be validated on CPU.
TEST(TestReferenceOpCoverage, NonSdpaGraphsAreNeverGated)
{
    const auto graph = buildBatchnormGraph();

    EXPECT_TRUE(referenceShapeIsAffordable(ReferenceExecutorType::CPU,
                                           "standard_BatchnormFwdInference_x.Large",
                                           graph.data(),
                                           graph.size()));
}

// NOLINTEND(readability-identifier-naming)
