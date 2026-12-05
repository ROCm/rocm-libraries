// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <limits>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslNormDeviceTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using hipdnn_flatbuffers_sdk::data_objects::DataType;

void expectPrefillMatchesReference(const SdpaGraphSpec& spec)
{
    const auto& engine = FLYDSL_SDPA_GFX1250_PREFILL;
    const GraphFixture graph(buildFlydslSdpaRdnaGraph(spec), packedArchDeviceProperties());
    const auto bound = matchesGraph(engine, graph.context());
    ASSERT_TRUE(bound.has_value());
    const auto& schema = loadedSet(engine.engineName).schema;
    std::optional<KernelDefinition> selected;
    for(auto& kernel : stagedKernels(engine.engineName))
    {
        fillStagedMetadataDefaults(kernel, schema);
        if(matchesKernel(engine, graph.context(), kernel, *bound)
           && (!selected.has_value() || kernel.priority > selected->priority))
        {
            selected = kernel;
        }
    }
    ASSERT_TRUE(selected.has_value()) << "no staged gfx1250 prefill object for this graph";
    expectRdnaObjectMatchesReference(spec, RdnaObjectEngine::GFX1250_PREFILL, *selected);
}

TEST(TestGpuFlydslSdpaGfx1250RemovedValues, ExcludesNonfiniteValuesBeforeThePvProduct)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }

    SdpaGraphSpec base;
    base.batch = 1;
    base.heads = 4;
    base.kvHeads = 1;
    base.headDim = 128;
    base.seqLenQ = 1;
    base.seqLenKv = 64;
    base.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
    base.leftBound = 1;
    base.rightBound = 0;
    base.stats = SdpaStats::LSE;
    std::vector<SdpaGraphSpec> cases;
    // Only key 63 is visible. The other rows of the same loaded tile must be zero V.
    cases.push_back(base);
    auto right = base;
    right.mask = SdpaMask::TOP_LEFT_CAUSAL;
    right.leftBound.reset();
    cases.push_back(right);
    auto multi = base;
    multi.seqLenKv = 193;
    multi.leftBound = 3;
    // The left edge straddles a tile; the tail and clamped prefetch must remain bounded.
    cases.push_back(multi);
    auto twoEdges = base;
    twoEdges.seqLenQ = 17;
    twoEdges.headDim = 256;
    twoEdges.seqLenKv = 193;
    twoEdges.leftBound = 5;
    twoEdges.rightBound = 3;
    twoEdges.valueHeadDim = 256;
    cases.push_back(twoEdges);
    auto compact = multi;
    compact.seqLenQ = 9;
    compact.seqLenKv = 193;
    setPacked(compact, {1, 9}, {193, 71});
    cases.push_back(compact);
    auto pitches = twoEdges;
    pitches.querySequenceStride = 1040;
    pitches.keySequenceStride = 272;
    pitches.valueSequenceStride = 272;
    pitches.outputSequenceStride = 1040;
    pitches.queryBatchStride = 1040 * pitches.seqLenQ;
    pitches.keyBatchStride = 272 * pitches.seqLenKv;
    pitches.valueBatchStride = 272 * pitches.seqLenKv;
    pitches.outputBatchStride = 1040 * pitches.seqLenQ;
    cases.push_back(pitches);

    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        for(size_t i = 0; i < cases.size(); ++i)
        {
            for(const float poison : {std::numeric_limits<float>::quiet_NaN(),
                                      std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity()})
            {
                SCOPED_TRACE(::testing::Message()
                             << "case=" << i << " dtype=" << static_cast<int>(type)
                             << " removed V=" << poison);
                auto spec = cases[i];
                spec.dataType = type;
                spec.unseenValue = poison;
                expectPrefillMatchesReference(spec);
            }
        }
    }
}

TEST(TestGpuFlydslSdpaGfx1250RemovedValues, KeylessRowsStayZeroBesideVisibleNanValues)
{
    SKIP_IF_NO_DEVICES();
    if(packedArchDeviceProperties().gcnArchName != "gfx1250")
    {
        GTEST_SKIP() << "the gfx1250 objects require gfx1250";
    }
    for(const auto type : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const bool sink : {false, true})
        {
            for(const int64_t queries : {65, 300})
            {
                SCOPED_TRACE(::testing::Message() << "queries=" << queries << " sink=" << sink
                                                  << " dtype=" << static_cast<int>(type));
                SdpaGraphSpec spec;
                spec.dataType = type;
                spec.batch = 1;
                spec.heads = 1;
                spec.kvHeads = 1;
                spec.headDim = 128;
                spec.seqLenQ = queries;
                spec.seqLenKv = 1;
                spec.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
                spec.stats = SdpaStats::LSE;
                spec.withSink = sink;
                spec.valueNanPosition = 0;
                // Only the final query sees key 0: its O must remain NaN, while every
                // preceding query is exactly zero, including a whole empty workgroup.
                expectPrefillMatchesReference(spec);
            }
        }
        SdpaGraphSpec leadingPv;
        leadingPv.dataType = type;
        leadingPv.batch = 1;
        leadingPv.heads = 4;
        leadingPv.kvHeads = 1;
        leadingPv.headDim = 128;
        leadingPv.seqLenQ = 1;
        leadingPv.seqLenKv = 193;
        leadingPv.mask = SdpaMask::BOTTOM_RIGHT_CAUSAL;
        leadingPv.leftBound = 3;
        leadingPv.stats = SdpaStats::LSE;
        leadingPv.valueNanPosition = 190;
        // A visible NaN must not be removed by the workgroup-union bound.
        expectPrefillMatchesReference(leadingPv);
    }
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
