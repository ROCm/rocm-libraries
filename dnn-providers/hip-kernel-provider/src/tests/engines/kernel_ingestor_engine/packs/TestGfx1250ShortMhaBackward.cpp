// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <optional>

#include "engines/gfx1250_sdpa_engine/AlgorithmPlans.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdTestGraphs.hpp"
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{
namespace native = gfx1250_sdpa_engine;
namespace fb = hipdnn_flatbuffers_sdk::data_objects;

SdpaBwdSpec shortSpec(int64_t heads = 8)
{
    SdpaBwdSpec spec;
    spec.batch = 1;
    spec.heads = spec.kvHeads = heads;
    spec.dtype = fb::DataType::BFLOAT16;
    return spec.withEdit([](SdpaBwdGraph& graph) {
        graph.attributes.attnScaleValue = 0.125F;
        for(auto& tensor : graph.tensors)
        {
            if(tensor.name != "stats")
            {
                const auto& dims = tensor.dims;
                tensor.strides = {dims[1] * dims[2] * dims[3], dims[3], dims[1] * dims[3], 1};
            }
        }
    });
}

std::optional<native::BackwardPreview>
    preview(const SdpaBwdSpec& spec, const char* arch = "gfx1250", int warp = 32, size_t cap = 0)
{
    const auto builder = buildSdpaBwdGraph(spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties;
    properties.gcnArchName = arch;
    properties.warpSize = warp;
    return native::previewBackward({graph, 0, properties}, cap);
}

bool selectsShort(const SdpaBwdSpec& spec, const char* arch = "gfx1250", int warp = 32)
{
    const auto result = preview(spec, arch, warp);
    return result && result->preferredTier == native::BackwardTier::SHORT_MHA;
}

TEST(TestGfx1250ShortMhaBackward, QualifiedHeadsSelectDirectTierAtZeroWorkspaceCap)
{
    for(const auto heads : {4, 8, 16, 32})
    {
        SCOPED_TRACE(heads);
        const auto result = preview(shortSpec(heads));
        ASSERT_TRUE(result);
        EXPECT_EQ(result->preferredTier, native::BackwardTier::SHORT_MHA);
        EXPECT_EQ(result->maxWorkspaceBytes, 0);
    }
    EXPECT_FALSE(selectsShort(shortSpec(), "gfx1251"));
    EXPECT_FALSE(selectsShort(shortSpec(), "gfx1250", 64));
}

TEST(TestGfx1250ShortMhaBackward, KvOwnedRequiresExactWorkspaceFit)
{
    for(const auto [seq, heads, bytes] :
        std::array<std::array<int64_t, 3>, 8>{{{32, 16, 264192},
                                               {64, 16, 1052672},
                                               {128, 16, 4202496},
                                               {256, 8, 8396800},
                                               {64, 8, 526336},
                                               {128, 8, 2101248},
                                               {64, 32, 2105344},
                                               {128, 32, 8404992}}})
    {
        SCOPED_TRACE(seq);
        constexpr int64_t WORKSPACE_SLACK = 31;
        const auto expected = static_cast<size_t>(bytes + WORKSPACE_SLACK);
        auto spec = shortSpec(heads);
        spec.seqQ = spec.seqKv = seq;
        const auto fit = preview(spec, "gfx1250", 32, expected);
        ASSERT_TRUE(fit.has_value());
        EXPECT_EQ(fit->preferredTier, native::BackwardTier::SHORT_MHA);
        EXPECT_EQ(fit->maxWorkspaceBytes, expected);
        EXPECT_FALSE(preview(spec, "gfx1250", 32, expected - 1).has_value());
        EXPECT_FALSE(preview(withCausal(spec), "gfx1250", 32, expected));
    }
}

TEST(TestGfx1250ShortMhaBackward, DeclinesUnmeasuredGeometryAndNonPlainGraphs)
{
    EXPECT_FALSE(selectsShort(shortSpec(12)));
    auto batch = shortSpec();
    batch.batch = 2;
    EXPECT_FALSE(selectsShort(batch));
    auto longer = shortSpec();
    longer.seqQ = longer.seqKv = 32;
    EXPECT_FALSE(selectsShort(longer));
    auto unmeasured = shortSpec(16);
    unmeasured.seqQ = unmeasured.seqKv = 256;
    EXPECT_FALSE(selectsShort(unmeasured));
    auto rectangular = shortSpec();
    rectangular.seqKv = 32;
    EXPECT_FALSE(selectsShort(rectangular));
    auto gqa = shortSpec();
    gqa.kvHeads = 4;
    EXPECT_FALSE(selectsShort(gqa));
    auto wider = shortSpec();
    wider.headDimQk = wider.headDimV = 128;
    EXPECT_FALSE(selectsShort(wider));
    auto half = shortSpec();
    half.dtype = fb::DataType::HALF;
    EXPECT_FALSE(selectsShort(half));
    EXPECT_FALSE(selectsShort(withCausal(shortSpec())));
    EXPECT_FALSE(selectsShort(withBias(shortSpec(), false)));
    EXPECT_FALSE(selectsShort(
        shortSpec().withEdit([](SdpaBwdGraph& graph) { graph.attributes.rightBound = 0; })));
    EXPECT_FALSE(selectsShort(shortSpec().withEdit([](SdpaBwdGraph& graph) {
        graph.attributes.diagonalAlignment = fb::DiagonalAlignment::BOTTOM_RIGHT;
    })));
    EXPECT_FALSE(selectsShort(
        shortSpec().withEdit([](SdpaBwdGraph& graph) { graph.overrideShape = true; })));
}

TEST(TestGfx1250ShortMhaBackward, EveryDataRoleRequiresPackedBshdAndLseRequiresHeadMajor)
{
    for(const auto* name : {"q", "k", "v", "o", "do", "dq", "dk", "dv"})
    {
        SCOPED_TRACE(name);
        EXPECT_FALSE(selectsShort(shortSpec().withEdit([=](SdpaBwdGraph& graph) {
            auto& tensor = graph.tensor(name);
            tensor.strides = denseStrides(tensor.dims);
        })));
    }
    EXPECT_FALSE(selectsShort(shortSpec().withEdit(
        [](SdpaBwdGraph& graph) { graph.tensor("stats").strides = {128, 1, 8, 1}; })));
    EXPECT_FALSE(selectsShort(shortSpec().withEdit(
        [](SdpaBwdGraph& graph) { graph.tensor("stats").strides = {256, 32, 1, 1}; })));
}

std::optional<size_t> floatFallback(const SdpaBwdSpec& spec, size_t cap = 4096)
{
    const auto builder = buildSdpaBwdGraph(spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties;
    properties.gcnArchName = "gfx1250";
    properties.warpSize = 32;
    return native::fp32FallbackWorkspace({graph, 0, properties}, cap);
}

SdpaBwdSpec floatGroupedSpec()
{
    SdpaBwdSpec spec;
    spec.dtype = fb::DataType::FLOAT;
    spec.batch = 1;
    spec.heads = 8;
    spec.kvHeads = 8;
    spec.seqQ = 16;
    spec.seqKv = 16;
    spec.headDimQk = 64;
    spec.headDimV = 64;
    return spec.withEdit([](SdpaBwdGraph& graph) { graph.attributes.attnScaleValue = 0.125F; });
}

SdpaBwdSpec singleVisibleDenseSpec()
{
    SdpaBwdSpec spec;
    spec.dtype = fb::DataType::BFLOAT16;
    spec.batch = 1;
    spec.heads = 8;
    spec.kvHeads = 1;
    spec.seqQ = 1;
    spec.seqKv = 64;
    spec.headDimQk = 576;
    spec.headDimV = 512;
    return withCausal(spec).withEdit([](SdpaBwdGraph& graph) {
        graph.attributes.attnScaleValue = 0.125F;
        for(auto& tensor : graph.tensors)
        {
            const auto& d = tensor.dims;
            tensor.strides = {d[1] * d[2] * d[3], d[3], d[1] * d[3], 1};
        }
    });
}

SdpaBwdSpec singleVisiblePaddedSpec()
{
    SdpaBwdSpec spec;
    spec.dtype = fb::DataType::BFLOAT16;
    spec.batch = 4;
    spec.heads = 9;
    spec.kvHeads = 9;
    spec.seqQ = 1;
    spec.seqKv = 147;
    spec.headDimQk = 128;
    spec.headDimV = 128;
    return withCausal(spec).withEdit([](SdpaBwdGraph& graph) {
        graph.attributes.attnScaleValue = 0.125F;
        addSeqLens(graph);
        for(auto& tensor : graph.tensors)
        {
            if(tensor.name != "seq_len_q" && tensor.name != "seq_len_kv")
            {
                const auto& d = tensor.dims;
                tensor.strides = {d[1] * d[2] * d[3], d[3], d[1] * d[3], 1};
            }
        }
    });
}

void addRngDump(SdpaBwdGraph& graph)
{
    SdpaBwdTensor tensor;
    tensor.uid = sdpa_bwd_uid::RNG_DUMP;
    tensor.name = "rng_dump";
    tensor.dtype = fb::DataType::FLOAT;
    tensor.dims = {graph.batch, graph.heads, graph.seqQ, graph.seqKv};
    tensor.strides = denseStrides(tensor.dims);
    graph.attributes.rngDumpUid = tensor.uid;
    graph.tensors.push_back(std::move(tensor));
}

TEST(TestGfx1250ShortMhaBackward, GroupedAcceptsReadOnlyBiasAndDeclinesSinkTokens)
{
    constexpr size_t CAP = size_t{16} * 1024 * 1024;
    const auto control = floatGroupedSpec();
    const auto base = preview(control, "gfx1250", 32, CAP);
    ASSERT_TRUE(base.has_value());
    EXPECT_EQ(base->preferredTier, native::BackwardTier::ROW_DELTA);

    const auto withReadOnlyBias = preview(withBias(control, false), "gfx1250", 32, CAP);
    ASSERT_TRUE(withReadOnlyBias.has_value());
    EXPECT_EQ(withReadOnlyBias->preferredTier, native::BackwardTier::ROW_DELTA);

    EXPECT_FALSE(preview(control.withEdit([](SdpaBwdGraph& g) { addSink(g, fb::DataType::FLOAT); }),
                         "gfx1250",
                         32,
                         CAP)
                     .has_value());
    EXPECT_FALSE(preview(control.withEdit([](SdpaBwdGraph& g) {
                     addSink(g, fb::DataType::FLOAT);
                     addDsink(g, fb::DataType::FLOAT);
                 }),
                         "gfx1250",
                         32,
                         CAP)
                     .has_value());
    EXPECT_FALSE(preview(control.withEdit(addRngDump), "gfx1250", 32, CAP).has_value());
}

TEST(TestGfx1250ShortMhaBackward, SingleVisibleDeclinesMisalignedMultiplierAndUnsupportedTokens)
{
    const auto dense = singleVisibleDenseSpec();
    const auto base = preview(dense);
    ASSERT_TRUE(base.has_value());
    EXPECT_EQ(base->preferredTier, native::BackwardTier::SINGLE_VISIBLE_KEY);

    EXPECT_FALSE(
        preview(dense.withEdit([](SdpaBwdGraph& g) { g.tensor("q").alignment = 1; })).has_value());
    EXPECT_FALSE(preview(dense.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("stats").alignment = 2;
                 })).has_value());
    EXPECT_FALSE(preview(dense.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("q").raggedOffsetMultiplier = 2;
                 })).has_value());
    EXPECT_FALSE(preview(dense.withEdit([](SdpaBwdGraph& g) {
                     addSink(g, fb::DataType::BFLOAT16);
                 })).has_value());
    EXPECT_FALSE(preview(dense.withEdit([](SdpaBwdGraph& g) {
                     addSink(g, fb::DataType::BFLOAT16);
                     addDsink(g, fb::DataType::BFLOAT16);
                 })).has_value());
    EXPECT_FALSE(preview(dense.withEdit(addRngDump)).has_value());

    const auto padded = singleVisiblePaddedSpec();
    const auto paddedBase = preview(padded);
    ASSERT_TRUE(paddedBase.has_value());
    EXPECT_EQ(paddedBase->preferredTier, native::BackwardTier::PADDED_SINGLE_VISIBLE_KEY);

    EXPECT_FALSE(preview(padded.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("seq_len_q").alignment = 2;
                 })).has_value());
    EXPECT_FALSE(preview(padded.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("seq_len_q").raggedOffsetMultiplier = 2;
                 })).has_value());
}

TEST(TestGfx1250ShortMhaBackward, FloatFallbackDeclinesMisalignedMultiplierAndUnsupportedTokens)
{
    SdpaBwdSpec control;
    control.dtype = fb::DataType::FLOAT;
    control.batch = 1;
    control.heads = 2;
    control.kvHeads = 2;
    control.seqQ = 8;
    control.seqKv = 8;
    control.headDimQk = 16;
    control.headDimV = 16;
    control = control.withEdit([](SdpaBwdGraph& g) { g.attributes.attnScaleValue = 0.25F; });
    ASSERT_TRUE(floatFallback(control).has_value());

    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("q").alignment = 2;
                 })).has_value());
    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("q").raggedOffsetMultiplier = 2;
                 })).has_value());

    const auto padded = control.withEdit(addSeqLens);
    ASSERT_TRUE(floatFallback(padded).has_value());
    EXPECT_FALSE(floatFallback(padded.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("seq_len_q").alignment = 2;
                 })).has_value());
    EXPECT_FALSE(floatFallback(padded.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("seq_len_q").raggedOffsetMultiplier = 2;
                 })).has_value());

    const auto raggedInt64 = control.withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        addRagged(g, "q");
        auto& off = g.tensor("q_offset");
        off.dtype = fb::DataType::INT64;
        off.alignment = 8;
    });
    ASSERT_TRUE(floatFallback(raggedInt64).has_value());
    EXPECT_FALSE(floatFallback(raggedInt64.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("q_offset").alignment = 4;
                 })).has_value());

    const auto deviceScale = control.withEdit([](SdpaBwdGraph& g) {
        g.attributes.attnScaleValue.reset();
        SdpaBwdTensor scale;
        scale.uid = sdpa_bwd_uid::SCALE;
        scale.name = "scale";
        scale.dtype = fb::DataType::FLOAT;
        scale.dims = {1};
        scale.strides = {1};
        scale.alignment = 4;
        g.attributes.scaleUid = scale.uid;
        g.tensors.push_back(std::move(scale));
    });
    ASSERT_TRUE(floatFallback(deviceScale).has_value());
    EXPECT_FALSE(floatFallback(deviceScale.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("scale").alignment = 2;
                 })).has_value());
    EXPECT_FALSE(floatFallback(deviceScale.withEdit([](SdpaBwdGraph& g) {
                     g.tensor("scale").raggedOffsetMultiplier = 2;
                 })).has_value());

    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     addSink(g, fb::DataType::FLOAT);
                 })).has_value());
    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     addSink(g, fb::DataType::FLOAT);
                     addDsink(g, fb::DataType::FLOAT);
                 })).has_value());
    EXPECT_FALSE(floatFallback(control.withEdit(addRngDump)).has_value());
}

TEST(TestGfx1250ShortMhaBackward, FloatFallbackRejectsNonFiniteAndOversizeAttnScale)
{
    SdpaBwdSpec control;
    control.dtype = fb::DataType::FLOAT;
    control.batch = 1;
    control.heads = 2;
    control.kvHeads = 2;
    control.seqQ = 8;
    control.seqKv = 8;
    control.headDimQk = 16;
    control.headDimV = 16;
    control = control.withEdit([](SdpaBwdGraph& g) { g.attributes.attnScaleValue = 0.25F; });
    ASSERT_TRUE(floatFallback(control).has_value());

    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     g.attributes.attnScaleValue = std::numeric_limits<float>::quiet_NaN();
                 })).has_value());
    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     g.attributes.attnScaleValue = std::numeric_limits<float>::infinity();
                 })).has_value());
    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     g.attributes.attnScaleValue = -std::numeric_limits<float>::infinity();
                 })).has_value());
    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     g.attributes.attnScaleValue = 1e7F;
                 })).has_value());
    EXPECT_FALSE(floatFallback(control.withEdit([](SdpaBwdGraph& g) {
                     g.attributes.attnScaleValue = -1e7F;
                 })).has_value());
}

TEST(TestGfx1250ShortMhaBackward, FloatFallbackRejectsNonFiniteAndOversizeBakedScaleTensor)
{
    SdpaBwdSpec base;
    base.dtype = fb::DataType::FLOAT;
    base.batch = 1;
    base.heads = 2;
    base.kvHeads = 2;
    base.seqQ = 8;
    base.seqKv = 8;
    base.headDimQk = 16;
    base.headDimV = 16;

    const auto withBakedScale = [&](float value) {
        return base.withEdit([value](SdpaBwdGraph& g) {
            g.attributes.attnScaleValue.reset();
            addScaleTensor(g, value);
        });
    };

    ASSERT_TRUE(floatFallback(withBakedScale(0.25F)).has_value());
    EXPECT_FALSE(
        floatFallback(withBakedScale(std::numeric_limits<float>::quiet_NaN())).has_value());
    EXPECT_FALSE(floatFallback(withBakedScale(std::numeric_limits<float>::infinity())).has_value());
    EXPECT_FALSE(
        floatFallback(withBakedScale(-std::numeric_limits<float>::infinity())).has_value());
    EXPECT_FALSE(floatFallback(withBakedScale(1e10F)).has_value());
    EXPECT_FALSE(floatFallback(withBakedScale(-1e10F)).has_value());
}

TEST(TestGfx1250ShortMhaBackward, GroupedBwdNativeHooksScoreAndMatchTiers)
{
    registerNativeIngestorSymbols();
    const auto kernelMatch = hipdnn_plugin_sdk::ingestor::KernelMatcherRegistry::resolve(
        "hipkernel.gfx1250_sdpa_grouped_bwd.kernel_match");
    const auto score = hipdnn_plugin_sdk::ingestor::ScoreRegistry::resolve(
        "hipkernel.gfx1250_sdpa_grouped_bwd.score");

    const auto makeCandidate = [](std::string moduleName, std::string tierName) {
        hipdnn_plugin_sdk::ingestor::KernelDefinition def;
        def.metadata["module"] = std::move(moduleName);
        def.metadata["tier"] = std::move(tierName);
        return def;
    };

    SdpaBwdSpec fp32Spec;
    fp32Spec.dtype = fb::DataType::FLOAT;
    fp32Spec.batch = 1;
    fp32Spec.heads = 2;
    fp32Spec.kvHeads = 2;
    fp32Spec.seqQ = 8;
    fp32Spec.seqKv = 8;
    fp32Spec.headDimQk = 16;
    fp32Spec.headDimV = 16;
    const auto builder = buildSdpaBwdGraph(fp32Spec);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    hipdnn_plugin_sdk::ingestor::DeviceProperties properties;
    properties.gcnArchName = "gfx1250";
    properties.warpSize = 32;
    const hipdnn_plugin_sdk::ingestor::MatchContext fp32Ctx{graph, 0, properties};
    const hipdnn_plugin_sdk::ingestor::BoundTokens emptyBound;
    const auto shortMha = makeCandidate("Gfx1250ShortMhaBackward", "short_mha");
    const auto singleVis = makeCandidate("Gfx1250SingleVisibleBackward", "single_visible");
    const auto fp32Bias = makeCandidate("Gfx1250Fp32Backward", "bias_partials");
    const auto fp32RowDelta = makeCandidate("Gfx1250Fp32Backward", "row_delta");
    const auto fp32Scalar = makeCandidate("Gfx1250Fp32Backward", "scalar");
    const auto unknown = makeCandidate("Gfx1250Fp32Backward", "bogus");

    EXPECT_DOUBLE_EQ(score(fp32Ctx, emptyBound, shortMha), 300.0);
    EXPECT_DOUBLE_EQ(score(fp32Ctx, emptyBound, singleVis), 200.0);
    EXPECT_DOUBLE_EQ(score(fp32Ctx, emptyBound, fp32Bias), 120.0);
    EXPECT_DOUBLE_EQ(score(fp32Ctx, emptyBound, fp32RowDelta), 110.0);
    EXPECT_DOUBLE_EQ(score(fp32Ctx, emptyBound, fp32Scalar), 100.0);
    EXPECT_DOUBLE_EQ(score(fp32Ctx, emptyBound, unknown), 0.0);

    EXPECT_FALSE(kernelMatch(fp32Ctx, emptyBound, shortMha));
    EXPECT_FALSE(kernelMatch(fp32Ctx, emptyBound, singleVis));
    EXPECT_TRUE(kernelMatch(fp32Ctx, emptyBound, fp32RowDelta));
    EXPECT_TRUE(kernelMatch(fp32Ctx, emptyBound, fp32Scalar));
    EXPECT_FALSE(kernelMatch(fp32Ctx, emptyBound, unknown));
}

TEST(TestGfx1250ShortMhaBackward, GroupedDeclinesNegativeSingletonAxisStrideOnSeqLenQ)
{
    constexpr size_t CAP = size_t{16} * 1024 * 1024;
    const auto base = floatGroupedSpec();
    const auto validWithSeqLen = base.withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    const auto negativeSingletonStride = validWithSeqLen.withEdit([](SdpaBwdGraph& g) {
        for(auto& tensor : g.tensors)
        {
            if(tensor.name == "seq_len_q")
            {
                tensor.strides = {1, -1, 1, 1};
            }
        }
    });
    EXPECT_TRUE(preview(validWithSeqLen, "gfx1250", 32, CAP).has_value());
    EXPECT_FALSE(preview(negativeSingletonStride, "gfx1250", 32, CAP).has_value());
}
} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing
