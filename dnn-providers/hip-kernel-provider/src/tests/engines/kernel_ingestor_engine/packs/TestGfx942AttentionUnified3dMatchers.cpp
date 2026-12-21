// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "Gfx942AttentionUnified3dTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx942AttentionUnified3dGeometry.hpp"

/**
 * @file TestGfx942AttentionUnified3dMatchers.cpp
 * @brief Matcher acceptance/refusal for hipkernel:Gfx942AttentionUnified3d beyond what the
 *        admission table can express: tensor layouts (Q/O contiguity, the strided K/V
 *        contract of `kernels/common/attention_kv_cache.py::KvTensorLayout`), every v1
 *        refusal, and the kernel match's field comparisons.
 *
 * CPU-only: no device, no compile, no launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::gfx942_unified_3d
{
namespace
{

using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;

constexpr std::string_view SCALE_BITS_TOKEN = "gfx942_attention_unified3d.scale_bits";

GraphSpec base()
{
    return GraphSpec{};
}

GraphSpec withExtra(std::function<void(data_objects::SdpaAttributesBuilder&)> extra)
{
    GraphSpec spec;
    spec.extra = std::move(extra);
    return spec;
}

// =============================================================================
// Accepted graphs
// =============================================================================

TEST(TestGfx942AttentionUnified3dMatchers, AcceptsTheBaseDecodeGraph)
{
    EXPECT_TRUE(graphMatches(base()));
}

TEST(TestGfx942AttentionUnified3dMatchers, AcceptsNoMaskAndBottomRightCausal)
{
    // Identical at Sq = 1: the single query row is the last row and sees every key.
    auto spec = base();
    spec.mask = Mask::NO_MASK;
    EXPECT_TRUE(graphMatches(spec));
    spec.mask = Mask::BOTTOM_RIGHT_CAUSAL;
    EXPECT_TRUE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, AcceptsBf16AndEveryHeadSizeAndGqaRatio)
{
    const std::vector<int64_t> narrowRatios{1, 2, 3, 4, 5, 6, 7, 8, 16};
    const std::vector<int64_t> d256Ratios{1, 2, 4, 8, 16};
    for(const int64_t headSize : {64, 128, 256})
    {
        for(const int64_t ratio : headSize == 256 ? d256Ratios : narrowRatios)
        {
            auto spec = base();
            spec.dataType = data_objects::DataType::BFLOAT16;
            spec.headSize = headSize;
            spec.numKvHeads = 2;
            spec.numQueryHeads = 2 * ratio;
            EXPECT_TRUE(graphMatches(spec)) << "D" << headSize << " ratio " << ratio;
        }
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, AcceptsAnyBatchAndKvLength)
{
    for(const int64_t batch : {1, 3, 64, 1024})
    {
        for(const int64_t seqLenKv : {1, 17, 8192, 131072})
        {
            auto spec = base();
            spec.batch = batch;
            spec.seqLenKv = seqLenKv;
            EXPECT_TRUE(graphMatches(spec)) << "B" << batch << " Skv" << seqLenKv;
        }
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, AcceptsBshdBhsdMixedAndPaddedKvViews)
{
    auto spec = base();
    spec.kStrides = sdpaStrides(SdpaLayout::BSHD, spec.numKvHeads, spec.seqLenKv, spec.headSize);
    spec.vStrides = sdpaStrides(SdpaLayout::BHSD, spec.numKvHeads, spec.seqLenKv, spec.headSize);
    EXPECT_TRUE(graphMatches(spec)) << "K BSHD, V BHSD";

    // A KV cache allocated for 1024 tokens with 512 valid: the batch and head strides
    // span the capacity, the logical Skv is 512.
    constexpr int64_t CAPACITY = 1024;
    spec.kStrides = sdpaStrides(SdpaLayout::BHSD, spec.numKvHeads, CAPACITY, spec.headSize);
    spec.vStrides = spec.kStrides;
    EXPECT_TRUE(graphMatches(spec)) << "capacity-padded BHSD";

    // Token rows padded by 8 elements (16 bytes) in BSHD.
    const int64_t row = spec.numKvHeads * spec.headSize + 8;
    spec.kStrides = std::vector<int64_t>{spec.seqLenKv * row, spec.headSize, row, 1};
    spec.vStrides = spec.kStrides;
    EXPECT_TRUE(graphMatches(spec)) << "row-padded BSHD";
}

TEST(TestGfx942AttentionUnified3dMatchers, AcceptsQoUnitAxesWithAnyStride)
{
    // B = 1 and Sq = 1: those axes' strides are never multiplied by a non-zero index.
    auto spec = base();
    spec.batch = 1;
    spec.qStrides = std::vector<int64_t>{12345, spec.headSize, 777, 1};
    spec.oStrides = spec.qStrides;
    EXPECT_TRUE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, BindsTheScaleAndDefaultsAnAbsentOneToOne)
{
    auto spec = base();
    spec.attnScaleValue = 0.125F;
    {
        const auto graph = fixture(spec);
        const auto bound = matchesGraph(PACK, graph.context());
        ASSERT_TRUE(bound.has_value());
        const auto bits = tryGetBoundInt(*bound, SCALE_BITS_TOKEN);
        ASSERT_TRUE(bits.has_value());
        float scale = 0.0F;
        const auto raw = static_cast<int32_t>(*bits);
        std::memcpy(&scale, &raw, sizeof(scale));
        EXPECT_EQ(scale, 0.125F);
    }
    spec.attnScaleValue.reset();
    {
        const auto graph = fixture(spec);
        const auto bound = matchesGraph(PACK, graph.context());
        ASSERT_TRUE(bound.has_value());
        float scale = 0.0F;
        const auto raw = static_cast<int32_t>(*tryGetBoundInt(*bound, SCALE_BITS_TOKEN));
        std::memcpy(&scale, &raw, sizeof(scale));
        EXPECT_EQ(scale, 1.0F) << "an absent attn_scale_value is cuDNN's 1.0, not 1/sqrt(D)";
    }
}

// =============================================================================
// Q / O layout: contiguous [B, Hq, 1, D]
// =============================================================================

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesANonContiguousQuery)
{
    auto spec = base();
    // Head-padded rows: the kernel indexes (token * Hq + head) * D with no strides.
    spec.qStrides
        = std::vector<int64_t>{spec.numQueryHeads * (spec.headSize + 8), spec.headSize + 8, 1, 1};
    EXPECT_FALSE(graphMatches(spec));

    spec = base();
    // Batch stride past Hq * D.
    spec.qStrides = std::vector<int64_t>{
        2 * spec.numQueryHeads * spec.headSize, spec.headSize, spec.headSize, 1};
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesANonContiguousOutput)
{
    auto spec = base();
    // Head-major [B, D, Hq] storage of O.
    spec.oStrides = std::vector<int64_t>{spec.numQueryHeads * spec.headSize,
                                         1,
                                         spec.numQueryHeads * spec.headSize,
                                         spec.numQueryHeads};
    EXPECT_FALSE(graphMatches(spec));
}

// =============================================================================
// K / V: KvTensorLayout's contract
// =============================================================================

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesANonUnitHeadSizeStride)
{
    auto spec = base();
    spec.kStrides = std::vector<int64_t>{spec.numKvHeads * spec.seqLenKv * spec.headSize,
                                         spec.seqLenKv * spec.headSize,
                                         1,
                                         spec.seqLenKv};
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesNonPositiveStrides)
{
    for(const int64_t bad : {0, -1})
    {
        auto spec = base();
        auto strides = sdpaStrides(SdpaLayout::BHSD, spec.numKvHeads, spec.seqLenKv, spec.headSize);
        strides[1] = bad;
        spec.vStrides = strides;
        EXPECT_FALSE(graphMatches(spec)) << bad;
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesAMisalignedOuterStride)
{
    // A token stride of D + 4 elements is 8 bytes off a 16-byte row boundary.
    auto spec = base();
    const int64_t token = spec.headSize + 4;
    spec.kStrides = std::vector<int64_t>{
        spec.numKvHeads * spec.seqLenKv * token, spec.seqLenKv * token, token, 1};
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesAnOverlappingView)
{
    // Every head aliases the first: head stride 0 is refused as non-positive, so alias
    // through a head stride shorter than one row.
    auto spec = base();
    spec.kStrides = std::vector<int64_t>{
        spec.numKvHeads * spec.seqLenKv * spec.headSize, 8, spec.headSize, 1};
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesAPerHeadSpanPastTheBufferOffsetLimit)
{
    // BHSD at Skv = 2^23, D = 128: per-head span 2 * 2^23 * 128 = 2^31 bytes > 0x7FFF0000.
    auto spec = base();
    spec.batch = 1;
    spec.numKvHeads = 1;
    spec.numQueryHeads = 1;
    spec.seqLenKv = int64_t{1} << 23;
    EXPECT_FALSE(graphMatches(spec));

    // One token fewer than the limit allows is accepted: 0x7FFF0000 / 256 = 8388352 tokens.
    spec.seqLenKv = 0x7FFF0000 / (2 * spec.headSize);
    EXPECT_TRUE(graphMatches(spec));
    spec.seqLenKv += 1;
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesATokenStridePastTheBufferOffsetLimit)
{
    // Skv = 1 keeps the span tiny; the token stride alone is past 0x7FFF0000 bytes.
    auto spec = base();
    spec.seqLenKv = 1;
    const int64_t token = 0x40000000; // 2^31 bytes
    spec.kStrides = std::vector<int64_t>{spec.numKvHeads * token, token, token, 1};
    EXPECT_FALSE(graphMatches(spec));
}

// =============================================================================
// Shape and capability
// =============================================================================

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesMoreThanOneQueryToken)
{
    auto spec = base();
    spec.seqLenQ = 2;
    spec.qStrides = std::vector<int64_t>{2 * spec.numQueryHeads * spec.headSize,
                                         spec.headSize,
                                         spec.numQueryHeads * spec.headSize,
                                         1};
    spec.oStrides = spec.qStrides;
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesUnsupportedHeadSizesAndGqaRatios)
{
    // rocKE admits 192 at every ratio; the catalog builds none of it.
    for(const int64_t headSize : {32, 96, 192, 512})
    {
        for(const int64_t ratio : {1, 3, 4, 16})
        {
            auto spec = base();
            spec.headSize = headSize;
            spec.numKvHeads = 2;
            spec.numQueryHeads = 2 * ratio;
            EXPECT_FALSE(graphMatches(spec)) << "D" << headSize << " ratio " << ratio;
        }
    }
    // D128: ratios 9 to 15 and past 16, non-dividing pairs, Hkv > Hq.
    for(const auto& [hq, hkv] : std::vector<std::pair<int64_t, int64_t>>{
            {72, 8}, {18, 2}, {15, 1}, {32, 1}, {64, 2}, {6, 4}, {8, 16}, {12, 8}})
    {
        auto spec = base();
        spec.numQueryHeads = hq;
        spec.numKvHeads = hkv;
        EXPECT_FALSE(graphMatches(spec)) << "D128 " << hq << "/" << hkv;
    }
    // D256 ships only ratios 1, 2, 4, 8 and 16.
    for(const auto& [hq, hkv] :
        std::vector<std::pair<int64_t, int64_t>>{{24, 8}, {40, 8}, {12, 2}, {28, 4}, {72, 8}})
    {
        auto spec = base();
        spec.headSize = 256;
        spec.numQueryHeads = hq;
        spec.numKvHeads = hkv;
        EXPECT_FALSE(graphMatches(spec)) << "D256 " << hq << "/" << hkv;
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesUnsupportedOrMixedDataTypes)
{
    auto spec = base();
    spec.dataType = data_objects::DataType::FLOAT;
    EXPECT_FALSE(graphMatches(spec));
    spec = base();
    spec.oDataType = data_objects::DataType::BFLOAT16;
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesInconsistentOperandShapes)
{
    auto spec = base();
    spec.vDims
        = std::vector<int64_t>{spec.batch, spec.numKvHeads, spec.seqLenKv + 1, spec.headSize};
    EXPECT_FALSE(graphMatches(spec)) << "V's Skv differs from K's";
    spec = base();
    spec.oDims = std::vector<int64_t>{spec.batch, spec.numQueryHeads, 1, spec.headSize / 2};
    EXPECT_FALSE(graphMatches(spec)) << "O's D differs from Q's";
    spec = base();
    spec.twoNodes = true;
    EXPECT_FALSE(graphMatches(spec)) << "two nodes";
}

// =============================================================================
// Masks and every v1 refusal
// =============================================================================

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesTopLeftCausal)
{
    auto spec = base();
    spec.mask = Mask::TOP_LEFT_CAUSAL;
    EXPECT_FALSE(graphMatches(spec));
    // Even where top-left and bottom-right coincide (Skv = Sq = 1): rocKE refuses it.
    spec.seqLenKv = 1;
    EXPECT_FALSE(graphMatches(spec));
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesEverySlidingWindowInV1)
{
    // rocKE admits these; the engine refuses them (see the admission test's exception).
    auto spec = base();
    spec.mask = Mask::WINDOW_128;
    EXPECT_FALSE(graphMatches(spec));
    for(const auto& [left, right] :
        std::vector<std::pair<int64_t, int64_t>>{{0, 0}, {127, 0}, {-1, 5}, {64, -1}})
    {
        spec = base();
        spec.bounds = std::pair{left, right};
        EXPECT_FALSE(graphMatches(spec)) << left << "," << right;
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesEveryUnsupportedOptionalFeature)
{
    using Builder = data_objects::SdpaAttributesBuilder;
    const std::vector<std::pair<const char*, std::function<void(Builder&)>>> cases = {
        {"attn_mask", [](Builder& b) { b.add_attn_mask_tensor_uid(EXTRA_UID); }},
        {"scale tensor", [](Builder& b) { b.add_scale_tensor_uid(EXTRA_UID); }},
        {"dropout probability", [](Builder& b) { b.add_dropout_probability(0.1F); }},
        {"dropout seed", [](Builder& b) { b.add_seed_tensor_uid(EXTRA_UID); }},
        {"dropout mask", [](Builder& b) { b.add_dropout_mask_tensor_uid(EXTRA_UID); }},
        {"stats", [](Builder& b) { b.add_stats_tensor_uid(EXTRA_UID); }},
        {"generate_stats", [](Builder& b) { b.add_generate_stats(true); }},
        {"max", [](Builder& b) { b.add_max_tensor_uid(EXTRA_UID); }},
        {"sum_exp", [](Builder& b) { b.add_sum_exp_tensor_uid(EXTRA_UID); }},
        {"sinks", [](Builder& b) { b.add_sink_token_tensor_uid(EXTRA_UID); }},
        {"page table k", [](Builder& b) { b.add_page_table_k_tensor_uid(EXTRA_UID); }},
        {"page table v", [](Builder& b) { b.add_page_table_v_tensor_uid(EXTRA_UID); }},
        {"max_seq_len_kv", [](Builder& b) { b.add_max_seq_len_kv(512); }},
        {"ragged seq_len_q", [](Builder& b) { b.add_seq_len_q_tensor_uid(EXTRA_UID); }},
        {"ragged seq_len_kv", [](Builder& b) { b.add_seq_len_kv_tensor_uid(EXTRA_UID); }},
        {"cumulative cu_seq_len_q", [](Builder& b) { b.add_cu_seq_len_q_tensor_uid(EXTRA_UID); }},
        {"cumulative cu_seq_len_kv", [](Builder& b) { b.add_cu_seq_len_kv_tensor_uid(EXTRA_UID); }},
        {"block mask", [](Builder& b) { b.add_block_mask_tensor_uid(EXTRA_UID); }},
        {"fp8 descale q", [](Builder& b) { b.add_descale_q_tensor_uid(EXTRA_UID); }},
        {"fp8 descale k", [](Builder& b) { b.add_descale_k_tensor_uid(EXTRA_UID); }},
        {"fp8 scale o", [](Builder& b) { b.add_scale_o_tensor_uid(EXTRA_UID); }},
        {"fp8 amax o", [](Builder& b) { b.add_amax_o_tensor_uid(EXTRA_UID); }},
    };
    // hipDNN's SdpaAttributes has no softcap field, so there is no softcap graph to refuse.
    for(const auto& [what, extra] : cases)
    {
        EXPECT_FALSE(graphMatches(withExtra(extra))) << what;
    }

    auto spec = base();
    spec.alibiMask = true;
    EXPECT_FALSE(graphMatches(spec)) << "alibi";
    spec = base();
    spec.paddingMask = true;
    EXPECT_FALSE(graphMatches(spec)) << "padding mask";
    spec = base();
    spec.mmaCoreMode = data_objects::DataType::FLOAT;
    EXPECT_FALSE(graphMatches(spec)) << "mma_core_mode";
}

TEST(TestGfx942AttentionUnified3dMatchers, DeclinesANonFiniteScale)
{
    for(const float scale :
        {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
    {
        auto spec = base();
        spec.attnScaleValue = scale;
        EXPECT_FALSE(graphMatches(spec)) << scale;
    }
}

// =============================================================================
// Kernel match
// =============================================================================

TEST(TestGfx942AttentionUnified3dMatchers, KernelMatchAcceptsTheGraphsCellAtAnyKnob)
{
    for(const int64_t block : {16, 32, 64})
    {
        for(const int64_t segments : {2, 7, 16, 57, 128})
        {
            KernelSpec kernel;
            kernel.blockSize = block;
            kernel.numSegments = segments;
            EXPECT_TRUE(kernelMatchesGraph(base(), kernel)) << block << "/" << segments;
        }
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, KernelMatchComparesEveryFeatureField)
{
    const auto refused = [](auto mutate, const char* what) {
        KernelSpec kernel;
        mutate(kernel);
        EXPECT_FALSE(kernelMatchesGraph(base(), kernel)) << what;
    };
    refused([](KernelSpec& k) { k.dtype = "BF16"; }, "dtype");
    refused([](KernelSpec& k) { k.headSize = 64; }, "head_size");
    refused([](KernelSpec& k) { k.numQueriesPerKv = 2; }, "num_queries_per_kv 2 vs ratio 4");
    refused([](KernelSpec& k) { k.numQueriesPerKv = 8; }, "num_queries_per_kv 8 vs ratio 4");
    refused([](KernelSpec& k) { k.slidingWindow = 128; }, "sliding_window");
}

// The kernel bakes only the GQA ratio and reads both head counts at runtime, so a ratio-4
// kernel serves every ratio-4 head pair, including pairs no catalog cell ever listed.
TEST(TestGfx942AttentionUnified3dMatchers, KernelMatchAcceptsEveryHeadPairOfItsRatio)
{
    for(const auto& [hq, hkv] :
        std::vector<std::pair<int64_t, int64_t>>{{32, 8}, {8, 2}, {4, 1}, {24, 6}, {64, 16}})
    {
        auto spec = base();
        spec.numQueryHeads = hq;
        spec.numKvHeads = hkv;
        ASSERT_TRUE(graphMatches(spec)) << hq << "/" << hkv;
        EXPECT_TRUE(kernelMatchesGraph(spec, KernelSpec{})) << hq << "/" << hkv;
    }
    for(const int64_t ratio : {1, 2, 3, 5, 6, 7, 8, 16})
    {
        auto spec = base();
        spec.numKvHeads = 2;
        spec.numQueryHeads = 2 * ratio;
        KernelSpec kernel;
        EXPECT_FALSE(kernelMatchesGraph(spec, kernel)) << "ratio-4 kernel, graph ratio " << ratio;
        kernel.numQueriesPerKv = ratio;
        EXPECT_TRUE(kernelMatchesGraph(spec, kernel)) << "ratio " << ratio;
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, KernelMatchNeverComparesBatchOrKvLength)
{
    // The canonical build records num_seqs 32; batch and Skv are runtime.
    for(const int64_t batch : {1, 32, 333})
    {
        for(const int64_t seqLenKv : {1, 4096, 100000})
        {
            auto spec = base();
            spec.batch = batch;
            spec.seqLenKv = seqLenKv;
            EXPECT_TRUE(kernelMatchesGraph(spec, KernelSpec{})) << batch << "/" << seqLenKv;
        }
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, KernelMatchDeclinesMalformedRecords)
{
    KernelSpec kernel;
    kernel.blockSize = 128;
    EXPECT_FALSE(kernelMatchesGraph(base(), kernel)) << "block_size outside {16, 32, 64}";
    kernel = KernelSpec{};
    kernel.blockSize = 32;
    kernel.tileSizeOverride = 32; // D128 block 32 builds with tile 16
    EXPECT_FALSE(kernelMatchesGraph(base(), kernel)) << "tile disagrees with rocKE's rule";
    kernel = KernelSpec{};
    kernel.numSegments = 0;
    EXPECT_FALSE(kernelMatchesGraph(base(), kernel)) << "num_segments 0";
    for(const int64_t ratio : {0, -4, 9, 15, 32})
    {
        kernel = KernelSpec{};
        kernel.numQueriesPerKv = ratio;
        EXPECT_FALSE(kernelMatchesGraph(base(), kernel))
            << "num_queries_per_kv " << ratio << " is not a supported GQA ratio";
    }
    // A record outside the shipped cells, checked against a graph of its own head size and
    // ratio so only the cell rule can decline it (graph_match would refuse such a graph, so
    // the tokens are bound through base(), whose operands carry the same UIDs).
    const auto baseGraph = fixture(base());
    const auto baseBound = matchesGraph(PACK, baseGraph.context());
    ASSERT_TRUE(baseBound.has_value());
    const auto recordMatchesItsOwnShape = [&](int64_t headSize, int64_t ratio) {
        auto spec = base();
        spec.headSize = headSize;
        spec.numQueryHeads = ratio * spec.numKvHeads;
        const auto graph = fixture(spec);
        KernelSpec record;
        record.headSize = headSize;
        record.numQueriesPerKv = ratio;
        return matchesKernel(PACK, graph.context(), makeKernel(record), *baseBound);
    };
    EXPECT_TRUE(recordMatchesItsOwnShape(128, 3)) << "D128 ratio 3 is a shipped cell";
    for(const int64_t ratio : {3, 5, 6, 7})
    {
        EXPECT_FALSE(recordMatchesItsOwnShape(256, ratio))
            << "D256 num_queries_per_kv " << ratio << " is not a shipped cell";
    }
    EXPECT_FALSE(recordMatchesItsOwnShape(192, 4)) << "head_size 192 is not a shipped cell";
    EXPECT_FALSE(recordMatchesItsOwnShape(128, 12)) << "ratio 12 is not a shipped cell";

    const auto graph = fixture(base());
    const auto bound = matchesGraph(PACK, graph.context());
    ASSERT_TRUE(bound.has_value());
    for(const char* field : {"num_segments", "num_queries_per_kv"})
    {
        auto definition = makeKernel(KernelSpec{});
        definition.metadata.erase(field);
        EXPECT_FALSE(matchesKernel(PACK, graph.context(), definition, *bound))
            << "missing " << field;
    }
}

// The base cell (Hq 32, D128) puts 32 * 16 * 128 = 2^16 segm_output elements in each batch
// row of a 16-segment kernel. Batch 2^15 is exactly 2^31 elements: its last offset is
// INT32_MAX, so it still addresses. One more batch row goes past it and the kernels' i32
// offsets would wrap. graph_match still accepts the graph, and a kernel with fewer segments
// still serves it.
constexpr int64_t I32_AT_LIMIT_BATCH = int64_t{1} << 15;
constexpr int64_t I32_WRAP_BATCH = I32_AT_LIMIT_BATCH + 1;

TEST(TestGfx942AttentionUnified3dMatchers, KernelMatchDeclinesACandidateWhoseIndicesWrapInt32)
{
    auto spec = base();
    spec.batch = I32_WRAP_BATCH;
    EXPECT_TRUE(graphMatches(spec));
    KernelSpec kernel;
    kernel.numSegments = 8; // 2^30 + 2^15 elements
    EXPECT_TRUE(kernelMatchesGraph(spec, kernel)) << "8 segments fit";
    kernel.numSegments = 16; // 2^31 + 2^16 elements
    EXPECT_FALSE(kernelMatchesGraph(spec, kernel)) << "16 segments go past 2^31";

    spec.batch = I32_AT_LIMIT_BATCH; // exactly 2^31 elements
    EXPECT_TRUE(kernelMatchesGraph(spec, kernel)) << "exactly 2^31 elements still addresses";
}

/// The message prepare() throws for @p kernel against @p spec; empty if it returned.
std::string prepareFailure(const GraphSpec& spec, const KernelSpec& kernel)
{
    const auto graph = fixture(spec);
    const auto bound = matchesGraph(PACK, graph.context());
    EXPECT_TRUE(bound.has_value());
    if(!bound.has_value())
    {
        return {};
    }
    try
    {
        static_cast<void>(
            dispatchHandler(PACK).prepare(graph.context(), *bound, makeKernel(kernel)));
    }
    catch(const std::exception& error)
    {
        return error.what();
    }
    return {};
}

/// Defence in depth: prepare() refuses the same candidate kernelMatches declines, for a
/// caller that reaches the handler without matching. The controls (8 segments, and 16
/// segments at exactly 2^31 elements) fail later (no archive), never on the index limit.
TEST(TestGfx942AttentionUnified3dMatchers, PrepareRefusesACandidateWhoseIndicesWrapInt32)
{
    constexpr const char* MARKER = "past 2^31 elements";
    auto spec = base();
    spec.batch = I32_WRAP_BATCH;
    KernelSpec kernel;
    kernel.numSegments = 16;
    const std::string refused = prepareFailure(spec, kernel);
    EXPECT_NE(refused.find(MARKER), std::string::npos) << refused;

    kernel.numSegments = 8;
    const std::string control = prepareFailure(spec, kernel);
    ASSERT_FALSE(control.empty()) << "prepare() cannot succeed without an archive";
    EXPECT_EQ(control.find(MARKER), std::string::npos) << control;

    spec.batch = I32_AT_LIMIT_BATCH;
    kernel.numSegments = 16;
    const std::string atLimit = prepareFailure(spec, kernel);
    ASSERT_FALSE(atLimit.empty()) << "prepare() cannot succeed without an archive";
    EXPECT_EQ(atLimit.find(MARKER), std::string::npos) << atLimit;
}

/// A head pair that does not divide floors onto a shipped ratio (25 / 8 = 3) and would leave a
/// query head unwritten, so kernel match and prepare() refuse it themselves. Graph match refuses
/// it first, so the tokens are bound through base(), whose operands carry the same UIDs; the
/// 24 / 8 control shows that only divisibility declines.
TEST(TestGfx942AttentionUnified3dMatchers, KernelMatchAndPrepareRefuseANonDividingHeadPair)
{
    constexpr const char* MARKER = "do not form";
    const auto baseGraph = fixture(base());
    const auto bound = matchesGraph(PACK, baseGraph.context());
    ASSERT_TRUE(bound.has_value());
    KernelSpec kernel;
    kernel.numQueriesPerKv = 3;
    const auto attempt = [&](int64_t numQueryHeads) {
        auto spec = base();
        spec.numQueryHeads = numQueryHeads;
        const auto graph = fixture(spec);
        const bool matched = matchesKernel(PACK, graph.context(), makeKernel(kernel), *bound);
        std::string refused;
        try
        {
            static_cast<void>(
                dispatchHandler(PACK).prepare(graph.context(), *bound, makeKernel(kernel)));
        }
        catch(const std::exception& error)
        {
            refused = error.what();
        }
        return std::make_pair(matched, refused);
    };

    const auto [nonDividingMatched, nonDividingRefused] = attempt(25);
    EXPECT_FALSE(nonDividingMatched) << "25 query heads over 8 KV heads";
    EXPECT_NE(nonDividingRefused.find(MARKER), std::string::npos) << nonDividingRefused;

    const auto [dividingMatched, dividingRefused] = attempt(24);
    EXPECT_TRUE(dividingMatched) << "24 query heads over 8 KV heads";
    ASSERT_FALSE(dividingRefused.empty()) << "prepare() cannot succeed without an archive";
    EXPECT_EQ(dividingRefused.find(MARKER), std::string::npos) << dividingRefused;
}

// =============================================================================
// Dispatch handler surface that needs no device
// =============================================================================

TEST(TestGfx942AttentionUnified3dMatchers, DeclaresTheSegmentAndReduceLaunches)
{
    EXPECT_EQ(dispatchHandler(PACK).launchNames(), (std::set<std::string>{"segment", "reduce"}));
}

TEST(TestGfx942AttentionUnified3dMatchers, WorkspaceIsTheGeometryHeadersLayoutForTheCandidate)
{
    auto spec = base();
    spec.batch = 3;
    const auto graph = fixture(spec);
    const auto bound = matchesGraph(PACK, graph.context());
    ASSERT_TRUE(bound.has_value());
    for(const int64_t segments : {2, 16, 128})
    {
        KernelSpec kernel;
        kernel.numSegments = segments;
        const auto bytes
            = dispatchHandler(PACK).workspaceBytes(graph.context(), *bound, makeKernel(kernel));
        EXPECT_EQ(static_cast<int64_t>(bytes),
                  gfx942AttentionUnified3dWorkspace(3, spec.numQueryHeads, segments, spec.headSize)
                      .totalBytes)
            << segments;
    }
}

TEST(TestGfx942AttentionUnified3dMatchers, ComputeDataTypeMustBeServedByFloatAccumulation)
{
    // The kernels accumulate and keep the softmax statistics in FLOAT, which meets an unset,
    // FLOAT, HALF or BFLOAT16 compute type; a wider or non-floating one asks for a computation
    // they do not perform.
    for(const auto computeType : {data_objects::DataType::UNSET,
                                  data_objects::DataType::FLOAT,
                                  data_objects::DataType::HALF,
                                  data_objects::DataType::BFLOAT16})
    {
        auto spec = base();
        spec.computeDataType = computeType;
        EXPECT_TRUE(graphMatches(spec)) << data_objects::EnumNameDataType(computeType);
    }
    for(const auto computeType : {data_objects::DataType::DOUBLE,
                                  data_objects::DataType::INT32,
                                  data_objects::DataType::FP8_E4M3})
    {
        auto spec = base();
        spec.computeDataType = computeType;
        EXPECT_FALSE(graphMatches(spec)) << data_objects::EnumNameDataType(computeType);
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::gfx942_unified_3d

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
