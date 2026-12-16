// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdTestGraphs.hpp"

/**
 * The shared FlyDSL SDPA backward matcher, one test per rule. A test's name begins with its
 * rule's id with the hyphen dropped (MW-9 is MW9); FlydslSdpaBwdCommon.hpp documents each
 * rule id beside its check. A decline test asserts the cause and a substring of the detail,
 * and sits beside an accepting control that differs from it in one field. An accept test
 * asserts what the problem records.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using flydsl_sdpa_bwd::Decline;
using flydsl_sdpa_bwd::MatchOptions;
using flydsl_sdpa_bwd::NO_UID;
using flydsl_sdpa_bwd::NO_WINDOW;
using flydsl_sdpa_bwd::ScaleSource;
using flydsl_sdpa_bwd::SdpaBwdProblem;
using flydsl_sdpa_bwd::SeedForm;
using flydsl_sdpa_bwd::SeedWidth;
using flydsl_sdpa_bwd::Strides;

constexpr float TWO_POW_20 = 1048576.0F;

/// The options of an engine that serves fp32.
constexpr MatchOptions ACCEPT_FLOAT{true};

/// The options of an engine that serves an f32 bias beside a 16-bit query.
constexpr MatchOptions ACCEPT_F32_BIAS = [] {
    MatchOptions options;
    options.acceptF32Bias = true;
    return options;
}();

/// The options of an engine that serves V heads of their own.
constexpr MatchOptions ACCEPT_VALUE_HEADS = [] {
    MatchOptions options;
    options.acceptValueHeads = true;
    return options;
}();

/// The problem the matcher computed, or a failure carrying its decline.
std::optional<SdpaBwdProblem> accepted(const SdpaBwdSpec& spec, const MatchOptions& options = {})
{
    const auto result = matchSdpaBwdSpec(spec, options);
    if(const auto* decline = std::get_if<Decline>(&result))
    {
        ADD_FAILURE() << "declined [" << decline->cause << "]: " << decline->detail;
        return std::nullopt;
    }
    return std::get<SdpaBwdProblem>(result);
}

void declined(const SdpaBwdSpec& spec,
              std::string_view cause,
              std::string_view detail,
              const MatchOptions& options = {})
{
    const auto result = matchSdpaBwdSpec(spec, options);
    const auto* decline = std::get_if<Decline>(&result);
    if(decline == nullptr)
    {
        ADD_FAILURE() << "accepted; expected a decline [" << cause << "] naming '" << detail << "'";
        return;
    }
    EXPECT_EQ(decline->cause, cause) << decline->detail;
    EXPECT_NE(decline->detail.find(detail), std::string::npos)
        << "detail '" << decline->detail << "' does not name '" << detail << "'";
}

void expectStrides(const Strides& actual, int64_t batch, int64_t head, int64_t seq)
{
    EXPECT_EQ(actual.batch, batch);
    EXPECT_EQ(actual.head, head);
    EXPECT_EQ(actual.seq, seq);
}

SdpaBwdSpec baseline()
{
    return SdpaBwdSpec{};
}

struct NamedOperand
{
    const char* tensor;
    const char* label;
};

/// The eight data tensors, then the statistics.
constexpr std::array<NamedOperand, 9> OPERANDS{{{"q", "Q"},
                                                {"k", "K"},
                                                {"v", "V"},
                                                {"o", "O"},
                                                {"do", "dO"},
                                                {"dq", "dQ"},
                                                {"dk", "dK"},
                                                {"dv", "dV"},
                                                {"stats", "stats"}}};

// ---------------------------------------------------------------------------
// Baseline
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, BaselineSdkGraphIsAccepted)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidSdpaBwdGraph();
    const auto result = matchSdpaBwdBuffer(builder);
    const auto* problem = std::get_if<SdpaBwdProblem>(&result);
    ASSERT_NE(problem, nullptr) << std::get<Decline>(result).cause << ": "
                                << std::get<Decline>(result).detail;
    EXPECT_EQ(problem->dtype, data_objects::DataType::HALF);
    EXPECT_EQ(problem->batch, 2);
    EXPECT_EQ(problem->numHeads, 8);
    EXPECT_EQ(problem->numKvHeads, 8);
    EXPECT_EQ(problem->seqLenQ, 16);
    EXPECT_EQ(problem->seqLenKv, 16);
    EXPECT_EQ(problem->headDimQk, 64);
    EXPECT_EQ(problem->headDimV, 64);
    expectStrides(problem->q, 8192, 1024, 64);
    expectStrides(problem->dV, 8192, 1024, 64);
    EXPECT_EQ(problem->scaleSource, ScaleSource::VALUE);
    EXPECT_EQ(problem->scaleValue, 1.0F);
    EXPECT_FALSE(problem->masked);
    EXPECT_FALSE(problem->paddingMask);
    EXPECT_EQ(problem->biasUid, NO_UID);
    EXPECT_EQ(problem->dropoutP, 0.0F);
}

TEST(TestFlydslSdpaBwdMatcher, BaselineDefaultSpecMatchesTheSdkGraph)
{
    const auto problem = accepted(baseline());
    ASSERT_TRUE(problem.has_value());
    const auto builder = hipdnn_test_sdk::utilities::createValidSdpaBwdGraph();
    const auto sdkResult = matchSdpaBwdBuffer(builder);
    const auto* sdkProblem = std::get_if<SdpaBwdProblem>(&sdkResult);
    ASSERT_NE(sdkProblem, nullptr);
    EXPECT_EQ(problem->dtype, sdkProblem->dtype);
    EXPECT_EQ(problem->batch, sdkProblem->batch);
    EXPECT_EQ(problem->seqLenQ, sdkProblem->seqLenQ);
    EXPECT_EQ(problem->q.seq, sdkProblem->q.seq);
}

// ---------------------------------------------------------------------------
// Structure
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, ST1NodeCountOrKindOtherThanOneBackwardNodeDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.nodeCount = 2; }),
             "node",
             "2 nodes, expected 1");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.nodeKind = SdpaBwdNodeKind::FORWARD; }),
             "node",
             "not an SDPA backward node");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.nodeCount = 1; })));
}

TEST(TestFlydslSdpaBwdMatcher, ST2OverrideShapeGraphDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.overrideShape = true; }),
             "node",
             "override shapes");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.overrideShape = false; })));
}

TEST(TestFlydslSdpaBwdMatcher, ST3ComputeTypeOutsideUnsetFloatHalfBf16Declines)
{
    for(const auto type : {data_objects::DataType::UNSET,
                           data_objects::DataType::FLOAT,
                           data_objects::DataType::HALF,
                           data_objects::DataType::BFLOAT16})
    {
        SCOPED_TRACE(data_objects::EnumNameDataType(type));
        EXPECT_TRUE(
            accepted(baseline().withEdit([type](SdpaBwdGraph& g) { g.computeType = type; })));
    }
    for(const auto type : {data_objects::DataType::DOUBLE,
                           data_objects::DataType::INT32,
                           data_objects::DataType::FP8_E4M3})
    {
        SCOPED_TRACE(data_objects::EnumNameDataType(type));
        declined(baseline().withEdit([type](SdpaBwdGraph& g) { g.computeType = type; }),
                 "node",
                 "compute type is " + std::string(data_objects::EnumNameDataType(type)));
    }
}

TEST(TestFlydslSdpaBwdMatcher, ST4MissingVirtualOrPassByValueOperandDeclines)
{
    for(const auto& operand : OPERANDS)
    {
        SCOPED_TRACE(operand.tensor);
        const std::string tensor = operand.tensor;
        const std::string label = std::string(operand.label) + " (uid ";
        declined(
            baseline().withEdit([tensor](SdpaBwdGraph& g) { g.tensor(tensor).isVirtual = true; }),
            "operand",
            label);
        declined(baseline().withEdit(
                     [tensor](SdpaBwdGraph& g) { g.tensor(tensor).runtimePassByValue = true; }),
                 "operand",
                 "is pass-by-value");
        declined(baseline().withEdit([tensor](SdpaBwdGraph& g) { g.tensor(tensor).value = 1.0F; }),
                 "operand",
                 "is pass-by-value");
    }
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.q = 999; }),
             "operand",
             "Q (uid 999) is not in the graph");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.stats = 999; }),
             "operand",
             "stats (uid 999) is not in the graph");
    EXPECT_TRUE(accepted(baseline()));
}

TEST(TestFlydslSdpaBwdMatcher, ST5OutputUidSharedWithAnotherRoleDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.dQ = sdpa_bwd_uid::Q; }),
             "operand",
             "dQ (uid 1) shares its uid with Q");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.dV = sdpa_bwd_uid::DK; }),
             "operand",
             "dK (uid 8) shares its uid with dV");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
        g.attributes.dbiasUid = sdpa_bwd_uid::BIAS;
    }),
             "operand",
             "dBias (uid 11) shares its uid with bias");
    // Inputs may share a uid among themselves.
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.k = sdpa_bwd_uid::Q;
        g.attributes.v = sdpa_bwd_uid::Q;
    })));
}

// ---------------------------------------------------------------------------
// Dtype and shape
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, DT1F16OrBf16OnEveryTensorAcceptsAndMixedDeclines)
{
    for(const auto type : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        SCOPED_TRACE(data_objects::EnumNameDataType(type));
        SdpaBwdSpec spec;
        spec.dtype = type;
        const auto problem = accepted(spec);
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->dtype, type);
    }
    SdpaBwdSpec bf16;
    bf16.dtype = data_objects::DataType::BFLOAT16;
    declined(
        bf16.withEdit([](SdpaBwdGraph& g) { g.tensor("v").dtype = data_objects::DataType::HALF; }),
        "data_type",
        "V (uid 3) is HALF, but Q is BFLOAT16");
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { g.tensor("dk").dtype = data_objects::DataType::BFLOAT16; }),
             "data_type",
             "dK (uid 8) is BFLOAT16, but Q is HALF");
}

TEST(TestFlydslSdpaBwdMatcher, DT2FloatDeclines)
{
    SdpaBwdSpec fp32;
    fp32.dtype = data_objects::DataType::FLOAT;
    declined(fp32, "data_type", "Q (uid 1) is FLOAT, not f16/bf16");
    EXPECT_TRUE(accepted(baseline()));
}

TEST(TestFlydslSdpaBwdMatcher, DT2FloatIsServedOnlyWhenTheEngineOptsIn)
{
    const auto half = accepted(baseline());
    ASSERT_TRUE(half.has_value());
    EXPECT_EQ(half->elementBytes, 2U);
    SdpaBwdSpec bf16;
    bf16.dtype = data_objects::DataType::BFLOAT16;
    const auto bfloat = accepted(bf16, ACCEPT_FLOAT);
    ASSERT_TRUE(bfloat.has_value());
    EXPECT_EQ(bfloat->elementBytes, 2U);

    declined(fp32Spec(), "data_type", "Q (uid 1) is FLOAT, not f16/bf16");
    const auto problem = accepted(fp32Spec(), ACCEPT_FLOAT);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->dtype, data_objects::DataType::FLOAT);
    EXPECT_EQ(problem->elementBytes, 4U);
    expectStrides(problem->q, 8192, 1024, 64);

    // One dtype on every tensor, bias and dBias included; FP8 stays declined.
    declined(fp32Spec().withEdit(
                 [](SdpaBwdGraph& g) { g.tensor("dk").dtype = data_objects::DataType::HALF; }),
             "data_type",
             "dK (uid 8) is HALF, but Q is FLOAT",
             ACCEPT_FLOAT);
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { g.tensor("v").dtype = data_objects::DataType::FLOAT; }),
             "data_type",
             "V (uid 3) is FLOAT, but Q is HALF",
             ACCEPT_FLOAT);
    SdpaBwdSpec fp8;
    fp8.dtype = data_objects::DataType::FP8_E4M3;
    declined(fp8, "data_type", "FP8_E4M3", ACCEPT_FLOAT);

    const auto withBias = fp32Spec().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
    });
    const auto biased = accepted(withBias, ACCEPT_FLOAT);
    ASSERT_TRUE(biased.has_value());
    EXPECT_EQ(biased->dbiasUid, sdpa_bwd_uid::DBIAS);
    declined(fp32Spec().withEdit(
                 [](SdpaBwdGraph& g) { addBias(g).dtype = data_objects::DataType::HALF; }),
             "attn_mask",
             "bias (uid 11) is HALF, but Q is FLOAT",
             ACCEPT_FLOAT);
}

TEST(TestFlydslSdpaBwdMatcher, DT3Fp8Declines)
{
    SdpaBwdSpec fp8;
    fp8.dtype = data_objects::DataType::FP8_E4M3;
    declined(fp8, "data_type", "FP8_E4M3");
    EXPECT_TRUE(accepted(baseline()));
}

TEST(TestFlydslSdpaBwdMatcher, DT4HeadDimAbove512Declines)
{
    SdpaBwdSpec wideQk;
    wideQk.headDimQk = 520;
    declined(wideQk, "head_size", "exceed 512");
    SdpaBwdSpec wideV;
    wideV.headDimV = 520;
    declined(wideV, "head_size", "exceed 512");
    SdpaBwdSpec limit;
    limit.headDimQk = 512;
    limit.headDimV = 512;
    EXPECT_TRUE(accepted(limit));
}

TEST(TestFlydslSdpaBwdMatcher, DT5UnequalQkAndVHeadDimsAccept)
{
    SdpaBwdSpec spec;
    spec.headDimQk = 128;
    spec.headDimV = 64;
    auto problem = accepted(spec);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->headDimQk, 128);
    EXPECT_EQ(problem->headDimV, 64);
    expectStrides(problem->q, 16384, 2048, 128);
    expectStrides(problem->v, 8192, 1024, 64);

    spec.headDimQk = 64;
    spec.headDimV = 128;
    problem = accepted(spec);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->headDimQk, 64);
    EXPECT_EQ(problem->headDimV, 128);
}

TEST(TestFlydslSdpaBwdMatcher, DT6GqaAndMqaAcceptAndNonMultipleHeadCountsDecline)
{
    SdpaBwdSpec ragged;
    ragged.heads = 8;
    ragged.kvHeads = 3;
    declined(ragged, "gqa", "key/value heads 3");
    SdpaBwdSpec moreKv;
    moreKv.heads = 4;
    moreKv.kvHeads = 8;
    declined(moreKv, "gqa", "key/value heads 8");

    const std::vector<std::pair<int64_t, int64_t>> served{{8, 2}, {8, 1}, {9, 1}, {16, 1}, {18, 2}};
    for(const auto& [heads, kvHeads] : served)
    {
        SCOPED_TRACE(std::to_string(heads) + " query heads, " + std::to_string(kvHeads) + " kv");
        SdpaBwdSpec spec;
        spec.heads = heads;
        spec.kvHeads = kvHeads;
        const auto problem = accepted(spec);
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->numHeads, heads);
        EXPECT_EQ(problem->numKvHeads, kvHeads);
    }
}

TEST(TestFlydslSdpaBwdMatcher, DT7SequenceAbove8192AndTensorAbove4GiBAccept)
{
    SdpaBwdSpec longSequence;
    longSequence.seqQ = 16384;
    longSequence.seqKv = 16384;
    auto problem = accepted(longSequence);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->seqLenQ, 16384);
    EXPECT_EQ(problem->seqLenKv, 16384);

    // 512 * 8 * 16384 * 64 elements of 2 bytes is 8 GiB per tensor; each slab is small.
    SdpaBwdSpec huge = longSequence;
    huge.batch = 512;
    problem = accepted(huge);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->batch, 512);
}

TEST(TestFlydslSdpaBwdMatcher, DT8HeadDimNotAMultipleOf8NeedsRowStrideOfThePaddedWidth)
{
    for(const int64_t headDim : {7, 12, 23, 37})
    {
        SCOPED_TRACE(headDim);
        SdpaBwdSpec padded;
        padded.headDimQk = headDim;
        padded.headDimV = headDim;
        const auto problem = accepted(padded);
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->headDimQk, headDim);
        EXPECT_EQ(problem->q.seq, (headDim + 7) / 8 * 8);
    }
    SdpaBwdSpec tight;
    tight.headDimQk = 12;
    tight.headDimV = 12;
    declined(tight.withEdit([](SdpaBwdGraph& g) { g.tensor("q").strides = {1024, 128, 8, 1}; }),
             "layout",
             "head dim 12 is not a multiple of 8");
    declined(tight.withEdit([](SdpaBwdGraph& g) { g.tensor("dv").strides = {1024, 128, 8, 1}; }),
             "layout",
             "dV (uid 9) head dim 12");

    // One row of one head has no row stride to carry the padding.
    SdpaBwdSpec singleRow;
    singleRow.batch = 1;
    singleRow.heads = 1;
    singleRow.kvHeads = 1;
    singleRow.seqQ = 1;
    singleRow.seqKv = 1;
    singleRow.headDimQk = 12;
    singleRow.headDimV = 12;
    declined(singleRow, "layout", "smallest row stride does not exist");
    singleRow.seqQ = 2;
    singleRow.seqKv = 2;
    EXPECT_TRUE(accepted(singleRow));
}

TEST(TestFlydslSdpaBwdMatcher, DT9SlabAbove32BitByteOffsetsDeclines)
{
    const auto withQStride = [](int64_t seqStride) {
        return baseline().withEdit(
            [seqStride](SdpaBwdGraph& g) { g.tensor("q").strides[2] = seqStride; });
    };
    // 255 * 8421504 + 64 = 2147483584 -> 4294967168 B (< 2^32); 8421512 -> 4294971248 B (>= 2^32).
    declined(withQStride(134217728), "layout", "4 GiB byte offset limit");
    EXPECT_TRUE(accepted(withQStride(8421504)));
    declined(withQStride(8421512), "layout", "4 GiB byte offset limit");
    EXPECT_TRUE(accepted(withQStride(1048576)));

    for(const auto& operand : OPERANDS)
    {
        if(std::string_view(operand.tensor) == "stats")
        {
            continue;
        }
        SCOPED_TRACE(operand.tensor);
        const std::string tensor = operand.tensor;
        const auto withSeqStride = [tensor](int64_t seqStride) {
            return baseline().withEdit(
                [tensor, seqStride](SdpaBwdGraph& g) { g.tensor(tensor).strides[2] = seqStride; });
        };
        declined(withSeqStride(134217728), "layout", std::string(operand.label) + " (uid ");
        declined(withSeqStride(134217728), "layout", "4 GiB byte offset limit");
        EXPECT_TRUE(accepted(withSeqStride(8421504)));
        declined(withSeqStride(8421512), "layout", "4 GiB byte offset limit");
    }

    // Bias checks the query-tile span (< 2^31): (127 * 8454656 + 256) * 2 < 2^31, while
    // 8454664 reaches >= 2^31. dBias keeps the full slab (< 2^31): (255 * 4210752 + 256) * 2 = 2^31.
    const auto withBiasStride = [](int64_t seqStride, bool dbias) {
        return baseline().withEdit([seqStride, dbias](SdpaBwdGraph& g) {
            addBias(g);
            if(!dbias)
            {
                g.tensor("bias").strides[2] = seqStride;
            }
            else
            {
                addDbias(g);
                g.tensor("dbias").strides[2] = seqStride;
            }
        });
    };
    declined(withBiasStride(134217728, false), "layout", "bias (uid 11) per-head slab");
    declined(withBiasStride(134217728, true), "layout", "dBias (uid 12) per-head slab");
    EXPECT_TRUE(accepted(withBiasStride(8454656, false)));
    EXPECT_TRUE(accepted(withBiasStride(4210744, true)));
    declined(withBiasStride(8454664, false), "layout", "bias (uid 11) per-head slab");
    declined(withBiasStride(4210752, true), "layout", "dBias (uid 12) per-head slab");
}

TEST(TestFlydslSdpaBwdMatcher, DT9SlabCountsTheRowsTheKernelsAddressPastTheSequence)
{
    // One head of Sq = Skv = 1000 at head dim 64, f16. The query axis addresses 1216 rows (1000
    // rounded up to 64, plus three tiles of 64) and the key axis 1024 (1000 rounded up to 128).
    // Data tensors fit below 2^32 bytes; bias, dBias and stats keep the 2^31 - 1 byte limit.
    // Query data stride 1767472: (1215 * 1767472 + 64) * 2 = 4294957088 < 2^32.
    // Key data stride 2099200: (1023 * 2099200 + 64) * 2 = 4294963328 < 2^32.
    // Bias stride 883736: (1215 * 883736 + 1024) * 2 <= 2^31 - 1.
    const auto longSequence = [] {
        SdpaBwdSpec spec;
        spec.batch = 1;
        spec.heads = 1;
        spec.kvHeads = 1;
        spec.seqQ = 1000;
        spec.seqKv = 1000;
        return spec;
    };
    const auto withSeqStride = [&](const std::string& tensor, int64_t seqStride) {
        return longSequence().withEdit(
            [tensor, seqStride](SdpaBwdGraph& g) { g.tensor(tensor).strides[2] = seqStride; });
    };
    for(const char* tensor : {"q", "o", "do", "dq"})
    {
        SCOPED_TRACE(tensor);
        EXPECT_TRUE(accepted(withSeqStride(tensor, 1767472)));
        declined(withSeqStride(tensor, 1767480), "layout", "1216 addressed rows");
    }
    for(const char* tensor : {"k", "v", "dk", "dv"})
    {
        SCOPED_TRACE(tensor);
        EXPECT_TRUE(accepted(withSeqStride(tensor, 2099200)));
        declined(withSeqStride(tensor, 2099208), "layout", "1024 addressed rows");
    }

    // Bias and dBias: 1216 query rows by 1024 key columns, at 2 bytes: stride 883736.
    const auto withBiasStride = [&](int64_t seqStride, bool dbias) {
        return longSequence().withEdit([seqStride, dbias](SdpaBwdGraph& g) {
            addBias(g);
            addDbias(g);
            if(dbias)
            {
                g.tensor("dbias").strides[2] = seqStride;
            }
            else
            {
                g.tensor("bias").strides[2] = seqStride;
            }
        });
    };
    EXPECT_TRUE(accepted(withBiasStride(883736, false)));
    EXPECT_TRUE(accepted(withBiasStride(883736, true)));
    EXPECT_TRUE(accepted(withBiasStride(883744, false)));
    declined(withBiasStride(883744, true), "layout", "dBias (uid 12) per-head slab");

    // Stats: 1216 rows at the token stride, 4 bytes each; 441505 is the largest that fits.
    const auto withStatsStride = [&](int64_t tokenStride) {
        return longSequence().withEdit([tokenStride](SdpaBwdGraph& g) {
            g.tensor("stats").strides
                = {g.heads * g.seqQ * tokenStride, g.seqQ * tokenStride, tokenStride, 1};
        });
    };
    EXPECT_TRUE(accepted(withStatsStride(441505)));
    declined(withStatsStride(441506), "layout", "put one head's rows beyond");
}

TEST(TestFlydslSdpaBwdMatcher, DT9SequenceExtentNearInt64MaxDeclinesAtTheSlab)
{
    // Padding such an extent to a tile overflows int64; it must still fail the slab check of
    // the operand that carries it, not wrap into one that passes.
    constexpr int64_t HUGE_EXTENT = std::numeric_limits<int64_t>::max() - 10;
    const auto withExtent = [](const std::vector<std::string>& tensors) {
        return baseline().withEdit([tensors](SdpaBwdGraph& g) {
            for(const auto& tensor : tensors)
            {
                g.tensor(tensor).dims[2] = HUGE_EXTENT;
            }
        });
    };
    declined(withExtent({"q", "o", "do", "dq", "stats"}), "layout", "Q (uid 1) per-head slab of");
    declined(withExtent({"k", "v", "dk", "dv"}), "layout", "K (uid 2) per-head slab of");
}

TEST(TestFlydslSdpaBwdMatcher, DT9AcceptsBshdSlabsBetweenTwoAndFourGiB)
{
    const auto bshd = [](data_objects::DataType dtype,
                         int64_t batch,
                         int64_t heads,
                         int64_t kvHeads,
                         int64_t seqQ,
                         int64_t seqKv,
                         int64_t headDim,
                         bool causal) {
        SdpaBwdSpec spec;
        spec.dtype = dtype;
        spec.batch = batch;
        spec.heads = heads;
        spec.kvHeads = kvHeads;
        spec.seqQ = seqQ;
        spec.seqKv = seqKv;
        spec.headDimQk = headDim;
        spec.headDimV = headDim;
        return spec.withEdit([=](SdpaBwdGraph& g) {
            g.attributes.causalMask = causal;
            const int64_t qSeqStride = heads * headDim;
            const int64_t kvSeqStride = kvHeads * headDim;
            for(const char* name : {"q", "o", "do", "dq"})
            {
                g.tensor(name).strides = {seqQ * qSeqStride, headDim, qSeqStride, 1};
            }
            for(const char* name : {"k", "v", "dk", "dv"})
            {
                g.tensor(name).strides = {seqKv * kvSeqStride, headDim, kvSeqStride, 1};
            }
            g.tensor("stats").strides = {heads * seqQ, seqQ, 1, 1};
        });
    };

    EXPECT_TRUE(
        accepted(bshd(data_objects::DataType::BFLOAT16, 2, 128, 1, 16384, 16384, 512, true)));
    EXPECT_TRUE(
        accepted(bshd(data_objects::DataType::BFLOAT16, 1, 128, 1, 32768, 32768, 256, true)));
    EXPECT_TRUE(
        accepted(bshd(data_objects::DataType::BFLOAT16, 2, 128, 1, 16383, 16383, 512, true)));
    EXPECT_TRUE(accepted(bshd(data_objects::DataType::FLOAT, 1, 128, 1, 8192, 8192, 512, false),
                         ACCEPT_FLOAT));
}

TEST(TestFlydslSdpaBwdMatcher, DT9KeyAxisStoreSuppressionSentinelBelow32BitLimit)
{
    // BSHD f16 with Hkv=32, D=60 (padded to 64), headStride=64, seqStride=2048:
    // at Skv = 2^20, addressedKeyRows(Skv) == Skv and ((2^20 - 1) * 2048 + 64) * 2 < 2^32,
    // while the gfx950 dK/dV store-suppression sentinel 2^20 * 2048 * 2 == 2^32.
    const auto makeBshdSpec = [](int64_t seqKv, bool allKeyStrides2048) {
        SdpaBwdSpec spec;
        spec.dtype = data_objects::DataType::HALF;
        spec.batch = 1;
        spec.heads = 32;
        spec.kvHeads = 32;
        spec.seqQ = 64;
        spec.seqKv = seqKv;
        spec.headDimQk = 60;
        spec.headDimV = 60;
        return spec.withEdit([seqKv, allKeyStrides2048](SdpaBwdGraph& g) {
            for(const char* name : {"q", "o", "do", "dq"})
            {
                g.tensor(name).strides = {int64_t{64} * 2048, 64, 2048, 1};
            }
            for(const char* name : {"k", "v", "dk", "dv"})
            {
                g.tensor(name).strides
                    = allKeyStrides2048 ? std::vector<int64_t>{seqKv * 2048, 64, 2048, 1}
                                        : std::vector<int64_t>{seqKv * 32 * 64, seqKv * 64, 64, 1};
            }
            g.tensor("stats").strides = {int64_t{32} * 64, 64, 1, 1};
        });
    };

    constexpr int64_t SENTINEL_LIMIT_SKV = int64_t{1} << 20;
    declined(makeBshdSpec(SENTINEL_LIMIT_SKV, true), "layout", "4 GiB byte offset limit");
    ASSERT_TRUE(accepted(makeBshdSpec(SENTINEL_LIMIT_SKV, false)));
    for(const auto& [tensor, label] :
        {std::pair{"k", "K"}, std::pair{"v", "V"}, std::pair{"dk", "dK"}, std::pair{"dv", "dV"}})
    {
        const char* const tensorName = tensor;
        SCOPED_TRACE(tensorName);
        const auto singleKey
            = makeBshdSpec(SENTINEL_LIMIT_SKV, false).withEdit([tensorName](SdpaBwdGraph& g) {
                  g.tensor(tensorName).strides = {g.seqKv * 2048, 64, 2048, 1};
              });
        declined(singleKey, "layout", std::string(label) + " (uid ");
        declined(singleKey, "layout", "4 GiB byte offset limit");
    }
    EXPECT_TRUE(accepted(makeBshdSpec(SENTINEL_LIMIT_SKV - 128, true)));
}

TEST(TestFlydslSdpaBwdMatcherFp32, DT8HeadDimNotAMultipleOf4NeedsRowStrideOfThePaddedWidth)
{
    // A FLOAT vector is 4 elements: D = 60 needs no slack, D = 61 needs rows 64 apart.
    SdpaBwdSpec dim60 = fp32Spec();
    dim60.headDimQk = 60;
    dim60.headDimV = 60;
    const auto problem = accepted(dim60, ACCEPT_FLOAT);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->q.seq, 60);
    // 60 is no multiple of 8, so the same strides decline on f16 (LY-3).
    SdpaBwdSpec half60 = baseline();
    half60.headDimQk = 60;
    half60.headDimV = 60;
    EXPECT_TRUE(accepted(half60));
    declined(half60.withEdit([](SdpaBwdGraph& g) {
        g.tensor("q").strides = {int64_t{8} * 16 * 60, int64_t{16} * 60, 60, 1};
    }),
             "layout",
             "multiple of 8 elements");

    SdpaBwdSpec dim61 = fp32Spec();
    dim61.headDimQk = 61;
    dim61.headDimV = 61;
    const auto padded = accepted(dim61, ACCEPT_FLOAT);
    ASSERT_TRUE(padded.has_value());
    EXPECT_EQ(padded->q.seq, 64);
    declined(dim61.withEdit([](SdpaBwdGraph& g) {
        g.tensor("q").strides = {int64_t{8} * 16 * 60, int64_t{16} * 60, 60, 1};
    }),
             "layout",
             "Q (uid 1) head dim 61 is not a multiple of 4 and its smallest row stride 60 is "
             "below the padded width 64",
             ACCEPT_FLOAT);
}

TEST(TestFlydslSdpaBwdMatcherFp32, LY3StrideOfANonUnitAxisNeedsAMultipleOf4)
{
    const auto withQRowStride = [](const SdpaBwdSpec& spec, int64_t rowStride) {
        return spec.withEdit([rowStride](SdpaBwdGraph& g) {
            g.tensor("q").strides
                = {int64_t{8} * 16 * rowStride, int64_t{16} * rowStride, rowStride, 1};
        });
    };
    EXPECT_TRUE(accepted(withQRowStride(fp32Spec(), 68), ACCEPT_FLOAT));
    declined(withQRowStride(fp32Spec(), 66),
             "layout",
             "Q (uid 1) stride 66 on axis 2 (extent 16) is not a non-negative multiple of 4 "
             "elements",
             ACCEPT_FLOAT);
    declined(withQRowStride(baseline(), 68), "layout", "multiple of 8 elements");
    EXPECT_TRUE(accepted(withQRowStride(baseline(), 72)));
}

TEST(TestFlydslSdpaBwdMatcherFp32, DT9SlabIsBoundedByTheByteOffsetAtFourBytesPerElement)
{
    // 255 rows at the stride plus the 64-element row (the 16 query rows plus the kernels'
    // padding, 256 addressed rows): 4-byte elements reach 2^32 bytes at half the stride 2-byte
    // elements do. Stride 4210752 hits exactly 2^32 bytes for FLOAT and fits for f16.
    const auto withQStride = [](const SdpaBwdSpec& spec, int64_t seqStride) {
        return spec.withEdit(
            [seqStride](SdpaBwdGraph& g) { g.tensor("q").strides[2] = seqStride; });
    };
    EXPECT_TRUE(accepted(withQStride(fp32Spec(), 4210748), ACCEPT_FLOAT));
    declined(withQStride(fp32Spec(), 4210752),
             "layout",
             "Q (uid 1) per-head slab of 256 addressed rows (16 plus the kernels' padding) at "
             "stride 4210752 exceeds the 4 GiB byte offset limit",
             ACCEPT_FLOAT);
    EXPECT_TRUE(accepted(withQStride(baseline(), 4210752)));

    const auto withBiasStride = [](int64_t seqStride) {
        return fp32Spec().withEdit(
            [seqStride](SdpaBwdGraph& g) { addBias(g).strides[2] = seqStride; });
    };
    // 127 tile rows at the stride plus the 256 addressed key columns, at 4 bytes each (< 2^31).
    EXPECT_TRUE(accepted(withBiasStride(2105376), ACCEPT_FLOAT));
    EXPECT_TRUE(accepted(withBiasStride(4227324), ACCEPT_FLOAT));
    declined(withBiasStride(4227328), "layout", "bias (uid 11) per-head slab", ACCEPT_FLOAT);
}

TEST(TestFlydslSdpaBwdMatcher, DT9LargeBiasTileSpanAcceptsWithoutDbiasAndDeclinesOverflow)
{
    const auto largeBiasSpec = [](int64_t seqQ, int64_t seqKv, int64_t rowStride, bool withDbias) {
        SdpaBwdSpec spec;
        spec.dtype = data_objects::DataType::BFLOAT16;
        spec.batch = 1;
        spec.heads = 1;
        spec.kvHeads = 1;
        spec.seqQ = seqQ;
        spec.seqKv = seqKv;
        spec.headDimQk = 16;
        spec.headDimV = 16;
        return spec.withEdit([=](SdpaBwdGraph& g) {
            auto& bias = addBias(g, {1, 1, seqQ, seqKv});
            bias.dtype = data_objects::DataType::BFLOAT16;
            bias.strides = {0, 0, rowStride, 1};
            if(withDbias)
            {
                auto& dbias = addDbias(g);
                dbias.dims = {1, 1, seqQ, seqKv};
                dbias.dtype = data_objects::DataType::BFLOAT16;
                dbias.strides = {0, 0, rowStride, 1};
            }
        });
    };
    // 66000x66000 and 49999x49999 (row stride 50000) bf16 D16 slabs > 2 GiB accept without dBias.
    EXPECT_TRUE(accepted(largeBiasSpec(66000, 66000, 66000, false)));
    EXPECT_TRUE(accepted(largeBiasSpec(49999, 49999, 50000, false)));
    // A tile-span overflow (127 * 8500000 * 2 > 2^31 - 1) declines even without dBias.
    declined(largeBiasSpec(256, 66000, 8500000, false), "layout", "bias (uid 11) per-head slab");
    // dBias > 2 GiB stays declined.
    declined(largeBiasSpec(49999, 49999, 50000, true), "layout", "dBias (uid 12) per-head slab");
}

TEST(TestFlydslSdpaBwdMatcherFp32, DT5UnequalQkAndVHeadDimsAcceptDenseAndRagged)
{
    for(const auto& [qk, v] : {std::pair<int64_t, int64_t>{64, 32}, {64, 96}, {32, 24}})
    {
        SCOPED_TRACE(std::to_string(qk) + "/" + std::to_string(v));
        SdpaBwdSpec dense = fp32Spec();
        dense.headDimQk = qk;
        dense.headDimV = v;
        const auto denseProblem = accepted(dense, flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS);
        ASSERT_TRUE(denseProblem.has_value());
        EXPECT_EQ(denseProblem->headDimQk, qk);
        EXPECT_EQ(denseProblem->headDimV, v);

        const auto ragged = raggedOf(dense);
        const auto raggedProblem = accepted(ragged, flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS);
        ASSERT_TRUE(raggedProblem.has_value());
        EXPECT_EQ(raggedProblem->headDimQk, qk);
        EXPECT_EQ(raggedProblem->headDimV, v);
    }
}

TEST(TestFlydslSdpaBwdMatcher, SH1ShapeDisagreementDeclines)
{
    struct Case
    {
        const char* tensor;
        std::vector<int64_t> dims;
        const char* detail;
    };
    const std::vector<Case> cases{
        {"dq", {2, 4, 16, 64}, "dQ (uid 7) dims [2,4,16,64] != [2,8,16,64]"},
        {"dk", {2, 8, 8, 64}, "dK (uid 8)"},
        {"dv", {2, 8, 16, 32}, "dV (uid 9)"},
        {"o", {2, 8, 16, 32}, "O (uid 4)"},
        {"do", {2, 8, 8, 64}, "dO (uid 5)"},
        {"v", {2, 4, 16, 64}, "V (uid 3)"},
        {"k", {2, 8, 16, 32}, "K (uid 2)"},
        {"stats", {2, 8, 16, 2}, "stats (uid 6)"},
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.tensor);
        const std::string tensor = c.tensor;
        const auto dims = c.dims;
        declined(
            baseline().withEdit([tensor, dims](SdpaBwdGraph& g) { g.tensor(tensor).dims = dims; }),
            "shape",
            c.detail);
    }
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("q").dims[2] = 0; }),
             "shape",
             "non-positive extent");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.tensor("q").dims = {8, 16, 64};
        g.tensor("q").strides = {1024, 64, 1};
    }),
             "shape",
             "not rank 4");
    EXPECT_TRUE(accepted(baseline()));
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, LY1AlignmentBelow16BytesDeclinesOnEveryDataTensorBiasAndDbias)
{
    for(const auto& operand : OPERANDS)
    {
        if(std::string_view(operand.tensor) == "stats")
        {
            continue;
        }
        SCOPED_TRACE(operand.tensor);
        const std::string tensor = operand.tensor;
        declined(baseline().withEdit([tensor](SdpaBwdGraph& g) { g.tensor(tensor).alignment = 8; }),
                 "operand",
                 std::string(operand.label) + " (uid " + "");
        EXPECT_TRUE(accepted(
            baseline().withEdit([tensor](SdpaBwdGraph& g) { g.tensor(tensor).alignment = 32; })));
    }
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("q").alignment = 24; }),
             "operand",
             "declares alignment 24");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g).alignment = 8; }),
             "operand",
             "bias (uid 11) declares alignment 8");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g).alignment = 8;
    }),
             "operand",
             "dBias (uid 12) declares alignment 8");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g).alignment = 16;
        addDbias(g);
    })));
}

TEST(TestFlydslSdpaBwdMatcher, LY2LastStrideOtherThanOneDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("k").strides[3] = 2; }),
             "layout",
             "K (uid 2) last stride is 2, not 1");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g).strides[3] = 2; }),
             "layout",
             "bias (uid 11) last stride is 2");
    EXPECT_TRUE(
        accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("k").strides[3] = 1; })));
}

TEST(TestFlydslSdpaBwdMatcher, LY3StrideOfANonUnitAxisNotAMultipleOf8Declines)
{
    const auto withQSeqStride = [](int64_t stride) {
        return baseline().withEdit(
            [stride](SdpaBwdGraph& g) { g.tensor("q").strides[2] = stride; });
    };
    declined(withQSeqStride(68), "layout", "multiple of 8 elements");
    declined(withQSeqStride(-64), "layout", "multiple of 8 elements");
    const auto problem = accepted(withQSeqStride(72));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->q.seq, 72);

    // A unit-extent axis has no stride the kernels read.
    SdpaBwdSpec unitBatch;
    unitBatch.batch = 1;
    const auto unit
        = accepted(unitBatch.withEdit([](SdpaBwdGraph& g) { g.tensor("q").strides[0] = 3; }));
    ASSERT_TRUE(unit.has_value());
    EXPECT_EQ(unit->q.batch, 0);
}

TEST(TestFlydslSdpaBwdMatcher, LY4PackedQkvViewsAndOneBufferGradientsAccept)
{
    // Q, K and V (and dQ, dK, dV) as strided views into one [B, S, 3, H, D] buffer.
    const std::vector<int64_t> packed{int64_t{16} * 3 * 8 * 64, 64, int64_t{3} * 8 * 64, 1};
    const auto problem = accepted(baseline().withEdit([packed](SdpaBwdGraph& g) {
        for(const char* name : {"q", "k", "v", "dq", "dk", "dv"})
        {
            g.tensor(name).strides = packed;
        }
    }));
    ASSERT_TRUE(problem.has_value());
    expectStrides(problem->q, 24576, 64, 1536);
    expectStrides(problem->dK, 24576, 64, 1536);
    expectStrides(problem->o, 8192, 1024, 64);
}

TEST(TestFlydslSdpaBwdMatcher, LY5OverlappingOutputElementsDecline)
{
    for(const auto& operand :
        {NamedOperand{"dq", "dQ"}, NamedOperand{"dk", "dK"}, NamedOperand{"dv", "dV"}})
    {
        SCOPED_TRACE(operand.tensor);
        const std::string tensor = operand.tensor;
        declined(baseline().withEdit(
                     [tensor](SdpaBwdGraph& g) { g.tensor(tensor).strides = {1024, 128, 8, 1}; }),
                 "layout",
                 std::string(operand.label) + " (uid ");
    }
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g).strides = {2048, 256, 8, 1};
    }),
             "layout",
             "dBias (uid 12) elements overlap");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
    })));
}

TEST(TestFlydslSdpaBwdMatcher, LY6ZeroSequenceStrideOnAMultiRowAxisDeclines)
{
    for(const auto& operand : {NamedOperand{"q", "Q"},
                               NamedOperand{"k", "K"},
                               NamedOperand{"v", "V"},
                               NamedOperand{"o", "O"},
                               NamedOperand{"do", "dO"}})
    {
        SCOPED_TRACE(operand.tensor);
        const std::string tensor = operand.tensor;
        declined(
            baseline().withEdit([tensor](SdpaBwdGraph& g) { g.tensor(tensor).strides[2] = 0; }),
            "layout",
            std::string(operand.label) + " (uid ");
    }
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("do").strides[2] = 0; }),
             "layout",
             "sequence axis (extent 16) has stride 0");

    // The contiguous stride of the same tensor, and zero batch and head strides, stay legal.
    EXPECT_TRUE(accepted(baseline()));
    const auto broadcast = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        g.tensor("v").strides[0] = 0;
        g.tensor("v").strides[1] = 0;
    }));
    ASSERT_TRUE(broadcast.has_value());
    expectStrides(broadcast->v, 0, 0, 64);

    // A single-row axis has no row to alias.
    SdpaBwdSpec singleRow;
    singleRow.seqKv = 1;
    const auto single
        = accepted(singleRow.withEdit([](SdpaBwdGraph& g) { g.tensor("v").strides[2] = 0; }));
    ASSERT_TRUE(single.has_value());
    EXPECT_EQ(single->v.seq, 0);
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, SS1DenseStatsAcceptPackedAndPaddedStridesAndRecordThem)
{
    const auto withStrides = [](const std::vector<int64_t>& strides) {
        return baseline().withEdit(
            [strides](SdpaBwdGraph& g) { g.tensor("stats").strides = strides; });
    };
    // Packed (B*H, Sq) and packed (B, Sq, H), and the same two with padded batch strides.
    for(const auto& strides : {std::vector<int64_t>{128, 16, 1, 1},
                               std::vector<int64_t>{int64_t{16} * 8, 1, 8, 1},
                               std::vector<int64_t>{139, 17, 1, 1},
                               std::vector<int64_t>{int64_t{16} * 8 + 5, 1, 8, 1},
                               std::vector<int64_t>{256, 32, 2, 1}})
    {
        SCOPED_TRACE(flydsl_sdpa_bwd::detail::listOf(strides));
        const auto problem = accepted(withStrides(strides));
        ASSERT_TRUE(problem.has_value());
        expectStrides(problem->stats, strides[0], strides[1], strides[2]);
    }

    // The padded example of a (2, 4, 128, 1) stats tensor with 544-element batches.
    SdpaBwdSpec padded;
    padded.batch = 2;
    padded.heads = 4;
    padded.kvHeads = 4;
    padded.seqQ = 128;
    const auto problem = accepted(
        padded.withEdit([](SdpaBwdGraph& g) { g.tensor("stats").strides = {544, 136, 1, 1}; }));
    ASSERT_TRUE(problem.has_value());
    expectStrides(problem->stats, 544, 136, 1);

    // A unit axis is exempt whatever its stride.
    SdpaBwdSpec singleHead;
    singleHead.heads = 1;
    singleHead.kvHeads = 1;
    EXPECT_TRUE(accepted(
        singleHead.withEdit([](SdpaBwdGraph& g) { g.tensor("stats").strides = {16, 0, 1, 1}; })));

    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.tensor("stats").dtype = data_objects::DataType::BFLOAT16;
    }),
             "layout",
             "stats (uid 6) is BFLOAT16, not FLOAT");
}

TEST(TestFlydslSdpaBwdMatcher, SS1DenseStatsThatAliasOrRunBackwardDecline)
{
    const auto withStrides = [](const std::vector<int64_t>& strides) {
        return baseline().withEdit(
            [strides](SdpaBwdGraph& g) { g.tensor("stats").strides = strides; });
    };
    // A zero stride on an axis of more than one element aliases its elements.
    declined(withStrides({128, 0, 1, 1}), "layout", "stats (uid 6) elements overlap");
    declined(withStrides({128, 16, 0, 1}), "layout", "stats (uid 6) elements overlap");
    declined(withStrides({0, 16, 1, 1}), "layout", "stats (uid 6) elements overlap");
    // Pitched heads that step less than a head's rows overlap, as do batches inside a batch.
    declined(withStrides({128, 8, 1, 1}), "layout", "stats (uid 6) elements overlap");
    declined(withStrides({127, 16, 1, 1}), "layout", "stats (uid 6) elements overlap");
    // A negative stride on a non-unit axis.
    declined(withStrides({128, -16, 1, 1}),
             "layout",
             "stats (uid 6) strides [128,-16,1,1] have a negative stride");
    declined(withStrides({128, 16, -1, 1}), "layout", "have a negative stride");
}

TEST(TestFlydslSdpaBwdMatcher, SS3StatsAlignmentBelow16BytesDeclines)
{
    EXPECT_TRUE(
        accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("stats").alignment = 16; })));
    EXPECT_TRUE(
        accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("stats").alignment = 32; })));
    for(const int64_t alignment : {4, 8, 24})
    {
        SCOPED_TRACE(alignment);
        declined(baseline().withEdit(
                     [alignment](SdpaBwdGraph& g) { g.tensor("stats").alignment = alignment; }),
                 "operand",
                 "stats (uid 6) declares alignment " + std::to_string(alignment) + " bytes");
    }
    EXPECT_TRUE(
        accepted(fp32Spec().withEdit([](SdpaBwdGraph& g) { g.tensor("stats").alignment = 16; }),
                 ACCEPT_FLOAT));
    declined(fp32Spec().withEdit([](SdpaBwdGraph& g) { g.tensor("stats").alignment = 8; }),
             "operand",
             "stats (uid 6) declares alignment 8 bytes",
             ACCEPT_FLOAT);
}

TEST(TestFlydslSdpaBwdMatcher, SS1StatsRowsOfAHeadAbove32BitByteOffsetsDecline)
{
    // Nine query heads of head dim 16: each per-head slab of every data tensor fits 32 bits at
    // these lengths, so only the stats can decline. Stats packed (B, Sq, H) have token stride
    // H, so a head's addressed rows (Sq rounded up to 64, plus three tiles of 64) span that
    // many * 9 FLOAT elements: 59652323 rows * 9 * 4 bytes is the most 32-bit byte offsets
    // address, so Sq = 59652096 is the largest served. The grouped-query case shows the span
    // counts query heads.
    const auto tokenMajor = [](int64_t seqQ, int64_t kvHeads) {
        SdpaBwdSpec spec;
        spec.batch = 1;
        spec.heads = 9;
        spec.kvHeads = kvHeads;
        spec.headDimQk = 16;
        spec.headDimV = 16;
        spec.seqQ = seqQ;
        return spec.withEdit(
            [](SdpaBwdGraph& g) { g.tensor("stats").strides = {g.seqQ * g.heads, 1, g.heads, 1}; });
    };
    for(const int64_t kvHeads : {9, 3})
    {
        SCOPED_TRACE(kvHeads);
        EXPECT_TRUE(accepted(tokenMajor(59652096, kvHeads)));
        declined(tokenMajor(59652097, kvHeads),
                 "layout",
                 "stats (uid 6) strides [536868873,1,9,1] put one head's rows beyond");
    }
    // Packed (B*H, Sq) has token stride 1, so the same lengths stay inside.
    SdpaBwdSpec headMajor;
    headMajor.batch = 1;
    headMajor.heads = 9;
    headMajor.kvHeads = 9;
    headMajor.headDimQk = 16;
    headMajor.headDimV = 16;
    headMajor.seqQ = 59652324;
    EXPECT_TRUE(accepted(headMajor));
}

// ---------------------------------------------------------------------------
// Mask and window
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, MW1BothDeprecatedCausalFlagsDecline)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMask = true;
        g.attributes.causalMaskBottomRight = true;
    }),
             "mask",
             "both causal_mask and causal_mask_bottom_right set");
    EXPECT_TRUE(
        accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.causalMask = true; })));
    EXPECT_TRUE(accepted(
        baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.causalMaskBottomRight = true; })));
}

TEST(TestFlydslSdpaBwdMatcher, MW2CausalFlagImpliesRightBoundZeroUnlessRightBoundIsSet)
{
    auto problem
        = accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.causalMask = true; }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->masked);
    EXPECT_EQ(problem->windowRight, 0);
    EXPECT_EQ(problem->windowLeft, NO_WINDOW);
    EXPECT_EQ(problem->diagonalOffset, 0);

    problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMask = true;
        g.attributes.rightBound = 3;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->windowRight, 3);

    problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMask = true;
        g.attributes.leftBound = 5;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->windowLeft, 5);
    EXPECT_EQ(problem->windowRight, 0);
}

TEST(TestFlydslSdpaBwdMatcher, MW3BoundBelowMinusOneDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.rightBound = -2; }),
             "mask",
             "right_bound -2 is below -1");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.leftBound = -5; }),
             "mask",
             "left_bound -5 is below -1");
    const auto unset = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.leftBound = -1;
        g.attributes.rightBound = -1;
    }));
    ASSERT_TRUE(unset.has_value());
    EXPECT_FALSE(unset->masked);
}

TEST(TestFlydslSdpaBwdMatcher,
     MW4AlignmentOtherThanTopLeftOrBottomRightDeclinesAndFlagsKeepOrForceIt)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMask = true;
        g.attributes.diagonalAlignment = static_cast<data_objects::DiagonalAlignment>(2);
    }),
             "mask",
             "diagonal_alignment 2");
    SdpaBwdSpec rect;
    rect.seqQ = 8;
    rect.seqKv = 16;
    auto problem = accepted(rect.withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMask = true;
        g.attributes.diagonalAlignment = data_objects::DiagonalAlignment::TOP_LEFT;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_FALSE(problem->alignBottomRight);
    EXPECT_EQ(problem->diagonalOffset, 0);

    problem = accepted(rect.withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMask = true;
        g.attributes.diagonalAlignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->alignBottomRight);
    EXPECT_EQ(problem->diagonalOffset, 8);

    problem = accepted(rect.withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMaskBottomRight = true;
        g.attributes.diagonalAlignment = data_objects::DiagonalAlignment::TOP_LEFT;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->alignBottomRight);
    EXPECT_EQ(problem->diagonalOffset, 8);

    // Square dims give offset 0 either way; the alignment bit still tells them apart.
    problem = accepted(
        baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.causalMaskBottomRight = true; }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->alignBottomRight);
    EXPECT_EQ(problem->diagonalOffset, 0);
}

TEST(TestFlydslSdpaBwdMatcher, MW5LeftBoundWithoutRightAccepts)
{
    auto problem
        = accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.leftBound = 128; }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->masked);
    EXPECT_EQ(problem->windowLeft, 128);
    EXPECT_EQ(problem->windowRight, NO_WINDOW);
    EXPECT_EQ(problem->diagonalOffset, 0);

    SdpaBwdSpec rect;
    rect.seqQ = 300;
    rect.seqKv = 588;
    problem = accepted(rect.withEdit([](SdpaBwdGraph& g) {
        g.attributes.leftBound = 300;
        g.attributes.diagonalAlignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->windowLeft, 300);
    EXPECT_EQ(problem->windowRight, NO_WINDOW);
    EXPECT_EQ(problem->diagonalOffset, 288);
}

TEST(TestFlydslSdpaBwdMatcher, MW6NonCausalBandWithRightBoundAboveZeroAccepts)
{
    auto problem
        = accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.rightBound = 4; }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->masked);
    EXPECT_EQ(problem->windowRight, 4);
    EXPECT_EQ(problem->windowLeft, NO_WINDOW);

    problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.leftBound = 2;
        g.attributes.rightBound = 4;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->windowLeft, 2);
    EXPECT_EQ(problem->windowRight, 4);
}

TEST(TestFlydslSdpaBwdMatcher, MW7DiagonalOffsetPastSkvMinusSqAccepts)
{
    SdpaBwdSpec rect;
    rect.seqQ = 300;
    rect.seqKv = 588;
    const auto problem = accepted(rect.withEdit([](SdpaBwdGraph& g) {
        g.attributes.rightBound = 4096;
        g.attributes.diagonalAlignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->windowRight, 4096);
    EXPECT_EQ(problem->diagonalOffset, 288);
}

TEST(TestFlydslSdpaBwdMatcher, MW8LeftBoundIsRecordedInTheCudnnWindowConvention)
{
    // left_bound L keeps the L keys up to the diagonal; the engine derives the kernel's left
    // as L - 1 - diagonalOffset, so the problem carries L itself and the offset.
    SdpaBwdSpec rect;
    rect.seqQ = 8;
    rect.seqKv = 16;
    const auto topLeft
        = accepted(rect.withEdit([](SdpaBwdGraph& g) { g.attributes.leftBound = 4; }));
    ASSERT_TRUE(topLeft.has_value());
    EXPECT_EQ(topLeft->windowLeft, 4);
    EXPECT_EQ(topLeft->diagonalOffset, 0);

    const auto bottomRight = accepted(rect.withEdit([](SdpaBwdGraph& g) {
        g.attributes.leftBound = 4;
        g.attributes.diagonalAlignment = data_objects::DiagonalAlignment::BOTTOM_RIGHT;
    }));
    ASSERT_TRUE(bottomRight.has_value());
    EXPECT_EQ(bottomRight->windowLeft, 4);
    EXPECT_EQ(bottomRight->diagonalOffset, 8);
}

TEST(TestFlydslSdpaBwdMatcher, MW9EveryLeftBoundOfZeroDeclines)
{
    const auto leftZero = [](std::optional<int64_t> right) {
        return baseline().withEdit([right](SdpaBwdGraph& g) {
            g.attributes.leftBound = 0;
            g.attributes.rightBound = right;
        });
    };
    // Right bound 0, unbounded, and above 0 all decline, as does a causal flag beside it.
    declined(leftZero(0), "mask", "left_bound 0");
    declined(leftZero(std::nullopt), "mask", "left_bound 0");
    declined(leftZero(1), "mask", "left_bound 0");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.leftBound = 0;
        g.attributes.causalMask = true;
    }),
             "mask",
             "left_bound 0");
    // The smallest valid left bound is served.
    const auto control
        = accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.leftBound = 1; }));
    ASSERT_TRUE(control.has_value());
    EXPECT_EQ(control->windowLeft, 1);
    EXPECT_EQ(control->windowRight, NO_WINDOW);
}

TEST(TestFlydslSdpaBwdMatcher, MW10AnyMaskWithBiasDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        g.attributes.causalMask = true;
    }),
             "mask",
             "bias (uid 11)");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        g.attributes.leftBound = 4;
    }),
             "mask",
             "bias (uid 11)");
    const auto biasOnly = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g); }));
    ASSERT_TRUE(biasOnly.has_value());
    EXPECT_EQ(biasOnly->biasUid, sdpa_bwd_uid::BIAS);
    EXPECT_FALSE(biasOnly->masked);
}

TEST(TestFlydslSdpaBwdMatcher, MW11BottomRightCausalWithDropoutAccepts)
{
    const auto problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.causalMaskBottomRight = true;
        addDropout(g, 0.25F);
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->masked);
    EXPECT_EQ(problem->windowRight, 0);
    EXPECT_EQ(problem->dropoutP, 0.25F);
}

TEST(TestFlydslSdpaBwdMatcher, MW12AlibiMaskDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.alibiMask = true; }),
             "alibi_mask",
             "alibi_mask");
    EXPECT_TRUE(
        accepted(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.alibiMask = false; })));
}

SdpaBwdSpec raggedSpec(const std::vector<std::string>& names,
                       int64_t multiplier = 1,
                       const SdpaBwdSpec& base = baseline());

TEST(TestFlydslSdpaBwdMatcher, MW13WindowWithBottomRightAlignmentUnderPaddingMaskAccepts)
{
    const auto bottomRightCausal = [](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.attributes.causalMaskBottomRight = true;
    };
    const auto paddedLeft
        = accepted(baseline().withEdit(bottomRightCausal).withEdit([](SdpaBwdGraph& g) {
              g.attributes.leftBound = 4;
          }));
    ASSERT_TRUE(paddedLeft.has_value());
    EXPECT_TRUE(paddedLeft->alignBottomRight);
    EXPECT_TRUE(paddedLeft->paddingMask);
    EXPECT_EQ(paddedLeft->windowLeft, 4);

    const auto paddedRight
        = accepted(baseline().withEdit(bottomRightCausal).withEdit([](SdpaBwdGraph& g) {
              g.attributes.rightBound = 2;
          }));
    ASSERT_TRUE(paddedRight.has_value());
    EXPECT_TRUE(paddedRight->alignBottomRight);
    EXPECT_TRUE(paddedRight->paddingMask);
    EXPECT_EQ(paddedRight->windowRight, 2);

    // Ragged bottom-right window also accepts.
    const auto raggedRight = accepted(
        raggedSpec({"q", "k", "v", "o", "do", "dq", "dk", "dv"}).withEdit([](SdpaBwdGraph& g) {
            g.attributes.causalMaskBottomRight = true;
            g.attributes.leftBound = 4;
            g.attributes.rightBound = 2;
        }));
    ASSERT_TRUE(raggedRight.has_value());
    EXPECT_TRUE(raggedRight->alignBottomRight);
    EXPECT_TRUE(raggedRight->paddingMask);

    // Plain bottom-right causal stays servable through the sentinel.
    const auto plain = accepted(baseline().withEdit(bottomRightCausal));
    ASSERT_TRUE(plain.has_value());
    EXPECT_TRUE(plain->alignBottomRight);
    EXPECT_TRUE(plain->paddingMask);
    // Top-left window under padding_mask stays servable.
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.attributes.leftBound = 4;
    })));
}

// ---------------------------------------------------------------------------
// Padding and varlen
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, PV1PaddingMaskWithBothLengthTensorsAccepts)
{
    const auto problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addSeqLens(g); }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->paddingMask);
    EXPECT_EQ(problem->seqLenQUid, sdpa_bwd_uid::SEQ_LEN_Q);
    EXPECT_EQ(problem->seqLenKvUid, sdpa_bwd_uid::SEQ_LEN_KV);
}

TEST(TestFlydslSdpaBwdMatcher, PV2PaddingFlagAndLengthTensorsMustComeTogether)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.paddingMask = true; }),
             "varlen",
             "padding_mask is set without seq_len tensors");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.attributes.paddingMask = false;
    }),
             "varlen",
             "seq_len tensors are set without padding_mask");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.attributes.seqLenKvUid.reset();
    }),
             "varlen",
             "only one of seq_len_q and seq_len_kv");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { addSeqLens(g); })));
}

/// A padded graph whose tensors named in @p names are ragged, each with an offset tensor of its
/// own and the multiplier @p multiplier. A ragged Q brings ragged stats packed (H, T), as the
/// matcher pairs them.
SdpaBwdSpec
    raggedSpec(const std::vector<std::string>& names, int64_t multiplier, const SdpaBwdSpec& base)
{
    return raggedOf(base, names, multiplier);
}

TEST(TestFlydslSdpaBwdMatcher, PV3EveryDataTensorMayBeRaggedWithAnOffsetTensorOfItsOwn)
{
    const auto dense = accepted(baseline());
    ASSERT_TRUE(dense.has_value());
    EXPECT_FALSE(dense->ragged.any());

    const auto problem = accepted(raggedSpec({"q", "k", "v", "o", "do", "dq", "dk", "dv"}, 8));
    ASSERT_TRUE(problem.has_value());
    const auto& ragged = problem->ragged;
    EXPECT_EQ(ragged.q.uid, sdpa_bwd_uid::RAGGED_OFFSET_Q);
    EXPECT_EQ(ragged.k.uid, sdpa_bwd_uid::RAGGED_OFFSET_K);
    EXPECT_EQ(ragged.v.uid, sdpa_bwd_uid::RAGGED_OFFSET_V);
    EXPECT_EQ(ragged.o.uid, sdpa_bwd_uid::RAGGED_OFFSET_O);
    EXPECT_EQ(ragged.dO.uid, sdpa_bwd_uid::RAGGED_OFFSET_DO);
    EXPECT_EQ(ragged.dQ.uid, sdpa_bwd_uid::RAGGED_OFFSET_DQ);
    EXPECT_EQ(ragged.dK.uid, sdpa_bwd_uid::RAGGED_OFFSET_DK);
    EXPECT_EQ(ragged.dV.uid, sdpa_bwd_uid::RAGGED_OFFSET_DV);
    EXPECT_EQ(ragged.stats.uid, sdpa_bwd_uid::RAGGED_OFFSET_STATS);
    for(const auto* offset : {&ragged.q,
                              &ragged.k,
                              &ragged.v,
                              &ragged.o,
                              &ragged.dO,
                              &ragged.dQ,
                              &ragged.dK,
                              &ragged.dV})
    {
        EXPECT_EQ(offset->multiplier, 8);
    }
    // A ragged tensor's batch stride is never read: the problem records 0.
    expectStrides(problem->q, 0, 1024, 64);
    expectStrides(problem->dV, 0, 1024, 64);
    EXPECT_TRUE(problem->paddingMask);
}

TEST(TestFlydslSdpaBwdMatcher, PV3RaggedTensorsAreIndependentOfEachOtherAndOfDenseOnes)
{
    // Only the gradients of K and V are ragged; Q is dense, so the stats are too.
    const auto gradients = accepted(raggedSpec({"dk", "dv"}));
    ASSERT_TRUE(gradients.has_value());
    EXPECT_FALSE(gradients->ragged.q.ragged());
    EXPECT_FALSE(gradients->ragged.k.ragged());
    EXPECT_FALSE(gradients->ragged.dQ.ragged());
    EXPECT_TRUE(gradients->ragged.dK.ragged());
    EXPECT_TRUE(gradients->ragged.dV.ragged());
    EXPECT_FALSE(gradients->ragged.stats.ragged());
    expectStrides(gradients->dQ, 8192, 1024, 64);
    expectStrides(gradients->dK, 0, 1024, 64);

    // Q, O, dO and dQ ragged with K and V dense.
    const auto queries = accepted(raggedSpec({"q", "o", "do", "dq"}));
    ASSERT_TRUE(queries.has_value());
    EXPECT_TRUE(queries->ragged.q.ragged());
    EXPECT_FALSE(queries->ragged.k.ragged());
    EXPECT_FALSE(queries->ragged.v.ragged());
    EXPECT_TRUE(queries->ragged.stats.ragged());
    expectStrides(queries->k, 8192, 1024, 64);

    // Offset tensors may be shared: the same uid on two tensors.
    EXPECT_TRUE(accepted(raggedSpec({"k"}).withEdit([](SdpaBwdGraph& g) {
        auto& v = g.tensor("v");
        v.raggedOffsetUid = sdpa_bwd_uid::RAGGED_OFFSET_K;
        v.raggedOffsetMultiplier = 8;
    })));
}

TEST(TestFlydslSdpaBwdMatcher, PV3RaggedOffsetMultiplierIsAtLeastOneAndRecorded)
{
    const auto problem = accepted(raggedSpec({"k"}, 64));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->ragged.k.multiplier, 64);
    for(const int64_t multiplier : {int64_t{0}, int64_t{-3}})
    {
        SCOPED_TRACE(multiplier);
        declined(raggedSpec({"k"}).withEdit([multiplier](SdpaBwdGraph& g) {
            g.tensor("k").raggedOffsetMultiplier = multiplier;
        }),
                 "varlen",
                 "K (uid 2) ragged_offset_multiplier " + std::to_string(multiplier)
                     + " is below 1");
    }
}

struct RaggedDataTensor
{
    const char* name;
    const char* label;
    int64_t uid;
};

constexpr std::array<RaggedDataTensor, 8> RAGGED_DATA_TENSORS{{{"q", "Q", sdpa_bwd_uid::Q},
                                                               {"k", "K", sdpa_bwd_uid::K},
                                                               {"v", "V", sdpa_bwd_uid::V},
                                                               {"o", "O", sdpa_bwd_uid::O},
                                                               {"do", "dO", sdpa_bwd_uid::DO},
                                                               {"dq", "dQ", sdpa_bwd_uid::DQ},
                                                               {"dk", "dK", sdpa_bwd_uid::DK},
                                                               {"dv", "dV", sdpa_bwd_uid::DV}}};

TEST(TestFlydslSdpaBwdMatcher, PV3RaggedDataTensorMultiplierOfAtLeastOneIsAccepted)
{
    // The multiplier only scales the offset table: whether offset * multiplier keeps a batch base
    // aligned is the caller's precondition, so every multiplier from 1 up is served.
    struct Dtype
    {
        const char* name;
        SdpaBwdSpec base;
        int64_t width;
    };
    const std::array<Dtype, 2> dtypes{{{"f16", baseline(), 8}, {"fp32", fp32Spec(), 4}}};
    for(const auto& dtype : dtypes)
    {
        for(const auto& tensor : RAGGED_DATA_TENSORS)
        {
            SCOPED_TRACE(std::string(dtype.name) + " " + tensor.label);
            for(const int64_t multiplier :
                {int64_t{1}, int64_t{3}, dtype.width, dtype.width * 3, dtype.width + 1})
            {
                SCOPED_TRACE(multiplier);
                const auto problem
                    = accepted(raggedSpec({tensor.name}, multiplier, dtype.base), ACCEPT_FLOAT);
                ASSERT_TRUE(problem.has_value());
            }
            declined(raggedSpec({tensor.name}, 0, dtype.base),
                     "varlen",
                     std::string(tensor.label) + " (uid " + std::to_string(tensor.uid)
                         + ") ragged_offset_multiplier 0 is below 1",
                     ACCEPT_FLOAT);
        }
    }
}

TEST(TestFlydslSdpaBwdMatcher, PV3RaggedStatsMultiplierIsAtLeastOne)
{
    // A ragged Q brings ragged stats at multiplier 1; any multiplier from 1 up is served.
    const auto problem = accepted(raggedSpec({"q"}, 3));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->ragged.q.multiplier, 3);
    EXPECT_EQ(problem->ragged.stats.multiplier, 1);
    const auto fp32 = accepted(raggedSpec({"q"}, 4, fp32Spec()), ACCEPT_FLOAT);
    ASSERT_TRUE(fp32.has_value());
    EXPECT_EQ(fp32->ragged.stats.multiplier, 1);
    for(const int64_t multiplier : {int64_t{3}, int64_t{8}})
    {
        SCOPED_TRACE(multiplier);
        const auto scaled = accepted(raggedSpec({"q"}).withEdit([multiplier](SdpaBwdGraph& g) {
            g.tensor("stats").raggedOffsetMultiplier = multiplier;
        }));
        ASSERT_TRUE(scaled.has_value());
        EXPECT_EQ(scaled->ragged.stats.multiplier, multiplier);
    }
    declined(raggedSpec({"q"}).withEdit(
                 [](SdpaBwdGraph& g) { g.tensor("stats").raggedOffsetMultiplier = 0; }),
             "varlen",
             "stats (uid 6) ragged_offset_multiplier 0 is below 1");
}

TEST(TestFlydslSdpaBwdMatcher, PV3RaggedDataTensorSequenceStrideIsAPositiveVectorMultiple)
{
    // The sequence-axis stride is the row pitch the batch bases are built from, so it is checked
    // even when the sequence axis has one row (S_max = 1), where the generic stride check skips
    // the axis. The stats are exempt: they are packed with stride 1.
    SdpaBwdSpec oneRow;
    oneRow.seqQ = 1;
    oneRow.seqKv = 1;
    for(const auto& tensor : RAGGED_DATA_TENSORS)
    {
        SCOPED_TRACE(tensor.label);
        EXPECT_TRUE(accepted(raggedSpec({tensor.name}, 1, oneRow)).has_value());
        for(const int64_t stride : {int64_t{3}, int64_t{12}, int64_t{0}, int64_t{-8}})
        {
            SCOPED_TRACE(stride);
            declined(raggedSpec({tensor.name}, 1, oneRow).withEdit([&](SdpaBwdGraph& g) {
                g.tensor(tensor.name).strides[2] = stride;
            }),
                     "layout",
                     std::string(tensor.label) + " (uid " + std::to_string(tensor.uid)
                         + ") is ragged and its sequence-axis stride " + std::to_string(stride)
                         + " is not a positive multiple of 8 elements (extent 1)");
        }
        // A multi-row sequence axis declines on the same rule.
        declined(raggedSpec({tensor.name}).withEdit([&](SdpaBwdGraph& g) {
            g.tensor(tensor.name).strides[2] = 66;
        }),
                 "layout",
                 "is ragged and its sequence-axis stride 66 is not a positive multiple of 8");

        SdpaBwdSpec fp32OneRow = fp32Spec();
        fp32OneRow.seqQ = 1;
        fp32OneRow.seqKv = 1;
        for(const int64_t stride : {int64_t{4}, int64_t{12}})
        {
            SCOPED_TRACE(stride);
            EXPECT_TRUE(
                accepted(raggedSpec({tensor.name}, 1, fp32OneRow).withEdit([&](SdpaBwdGraph& g) {
                    g.tensor(tensor.name).strides[2] = stride;
                }),
                         ACCEPT_FLOAT)
                    .has_value());
        }
        for(const int64_t stride : {int64_t{6}, int64_t{0}, int64_t{-4}})
        {
            SCOPED_TRACE(stride);
            declined(raggedSpec({tensor.name}, 1, fp32OneRow).withEdit([&](SdpaBwdGraph& g) {
                g.tensor(tensor.name).strides[2] = stride;
            }),
                     "layout",
                     std::string(tensor.label) + " (uid " + std::to_string(tensor.uid)
                         + ") is ragged and its sequence-axis stride " + std::to_string(stride)
                         + " is not a positive multiple of 4 elements (extent 1)",
                     ACCEPT_FLOAT);
        }
        declined(raggedSpec({tensor.name}, 1, fp32Spec()).withEdit([&](SdpaBwdGraph& g) {
            g.tensor(tensor.name).strides[2] = 66;
        }),
                 "layout",
                 "is ragged and its sequence-axis stride 66 is not a positive multiple of 4",
                 ACCEPT_FLOAT);
    }
}

TEST(TestFlydslSdpaBwdMatcher, PV3MultiplierWithoutAnOffsetTensorDeclines)
{
    // A multiplier means nothing on a tensor with no ragged offset tensor, whichever role it has.
    for(const auto& tensor : RAGGED_DATA_TENSORS)
    {
        SCOPED_TRACE(tensor.label);
        declined(baseline().withEdit([&tensor](SdpaBwdGraph& g) {
            g.tensor(tensor.name).raggedOffsetMultiplier = 8;
        }),
                 "varlen",
                 std::string(tensor.label) + " (uid " + std::to_string(tensor.uid)
                     + ") has ragged_offset_multiplier 8 but no ragged offset tensor");
    }
    declined(
        baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("stats").raggedOffsetMultiplier = 8; }),
        "varlen",
        "has ragged_offset_multiplier 8 but no ragged offset tensor");
}

TEST(TestFlydslSdpaBwdMatcher, PV3MultiplierWithoutAnOffsetTensorOnNonDataTensorsDeclines)
{
    for(const int64_t multiplier : {int64_t{0}, int64_t{8}, int64_t{-1}})
    {
        SCOPED_TRACE(multiplier);
        const std::string reason = "has ragged_offset_multiplier " + std::to_string(multiplier)
                                   + " but no ragged offset tensor";
        declined(baseline().withEdit([multiplier](SdpaBwdGraph& g) {
            addBias(g).raggedOffsetMultiplier = multiplier;
        }),
                 "varlen",
                 reason);
        declined(baseline().withEdit([multiplier](SdpaBwdGraph& g) {
            addBias(g);
            addDbias(g).raggedOffsetMultiplier = multiplier;
        }),
                 "varlen",
                 reason);
        for(const char* name : {"seq_len_q", "seq_len_kv"})
        {
            SCOPED_TRACE(name);
            declined(baseline().withEdit([name, multiplier](SdpaBwdGraph& g) {
                addSeqLens(g);
                g.tensor(name).raggedOffsetMultiplier = multiplier;
            }),
                     "varlen",
                     reason);
        }
        for(const char* name : {"seed", "offset"})
        {
            SCOPED_TRACE(name);
            declined(baseline().withEdit([name, multiplier](SdpaBwdGraph& g) {
                addDropout(g, 0.25F);
                g.tensor(name).raggedOffsetMultiplier = multiplier;
            }),
                     "varlen",
                     reason);
        }
        declined(baseline().withEdit([multiplier](SdpaBwdGraph& g) {
            addScaleTensor(g, 0.25F).raggedOffsetMultiplier = multiplier;
        }),
                 "varlen",
                 reason);
        // The ragged offset tensor is itself a dense tensor: its own multiplier means nothing.
        declined(baseline().withEdit([multiplier](SdpaBwdGraph& g) {
            addRagged(g, "k");
            g.tensor("k_offset").raggedOffsetMultiplier = multiplier;
        }),
                 "varlen",
                 reason);
    }
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addScaleTensor(g, 0.25F).raggedOffsetUid = sdpa_bwd_uid::RAGGED_OFFSET_Q;
    }),
             "scale",
             "has a ragged offset tensor");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addRagged(g, "k");
        g.tensor("k_offset").raggedOffsetUid = sdpa_bwd_uid::RAGGED_OFFSET_Q;
    }),
             "varlen",
             "has a ragged offset tensor");
}

TEST(TestFlydslSdpaBwdMatcher, PV3RaggedTensorWithoutPaddingMaskAndLengthTensorsDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addRagged(g, "dk"); }),
             "varlen",
             "padding_mask and the seq_len tensors are not set");
    EXPECT_TRUE(accepted(raggedSpec({"dk"})));
}

TEST(TestFlydslSdpaBwdMatcher, PV4RaggedOffsetTensorIsADenseDeviceInt32ArrayOfBatchPlusOne)
{
    const auto offsetUid = std::to_string(sdpa_bwd_uid::RAGGED_OFFSET_K);
    const auto edited = [](auto edit) {
        return raggedSpec({"k"}).withEdit([edit](SdpaBwdGraph& g) { edit(g.tensor("k_offset")); });
    };
    declined(edited([](SdpaBwdTensor& t) { t.dtype = data_objects::DataType::INT64; }),
             "varlen",
             "ragged_offset (uid " + offsetUid + ") of K (uid 2) is INT64, not INT32");
    declined(edited([](SdpaBwdTensor& t) { t.dims = {2, 1, 1, 1}; }),
             "varlen",
             "dims [2,1,1,1] != [3,1,1,1]");
    declined(edited([](SdpaBwdTensor& t) { t.isVirtual = true; }),
             "varlen",
             "ragged_offset (uid " + offsetUid + ") is virtual");
    declined(edited([](SdpaBwdTensor& t) { t.runtimePassByValue = true; }),
             "varlen",
             "ragged_offset (uid " + offsetUid + ") is pass-by-value");
    declined(edited([](SdpaBwdTensor& t) { t.alignment = 2; }),
             "varlen",
             "declares alignment 2 bytes, below its element size 4");
    declined(edited([](SdpaBwdTensor& t) { t.strides = {2, 1, 1, 1}; }),
             "varlen",
             "strides [2,1,1,1] are not dense");
    declined(
        raggedSpec({"k"}).withEdit([](SdpaBwdGraph& g) { g.tensor("k").raggedOffsetUid = 99; }),
        "varlen",
        "ragged_offset (uid 99) is not in the graph");
    EXPECT_TRUE(accepted(edited([](SdpaBwdTensor& t) { t.alignment = 4; })));
}

TEST(TestFlydslSdpaBwdMatcher, SS4StatsAreRaggedExactlyWhenQIs)
{
    // Dense stats beside a ragged Q decline: cuDNN accepts the pair, AOTriton and this engine
    // do not.
    declined(raggedSpec({"q"}).withEdit([](SdpaBwdGraph& g) {
        g.tensor("stats").raggedOffsetUid.reset();
        g.tensor("stats").strides = {128, 16, 1, 1};
    }),
             "varlen",
             "stats (uid 6) is dense but Q is ragged");
    // Packed stats with an offset of their own beside a dense Q decline.
    declined(raggedSpec({"k"}).withEdit([](SdpaBwdGraph& g) { addRagged(g, "stats"); }),
             "varlen",
             "stats (uid 6) has a ragged offset but Q does not");
    EXPECT_TRUE(accepted(raggedSpec({"q"})));
    EXPECT_TRUE(accepted(raggedSpec({"k"})));
}

TEST(TestFlydslSdpaBwdMatcher, SS5RaggedStatsArePackedOverTokensInEitherOrder)
{
    const auto withStrides = [](const std::vector<int64_t>& strides) {
        return raggedSpec({"q"}).withEdit(
            [strides](SdpaBwdGraph& g) { g.tensor("stats").strides = strides; });
    };
    // (H, T): sequence stride 1, head stride the token count; the batch stride is unread.
    auto problem = accepted(withStrides({7, 100, 1, 1}));
    ASSERT_TRUE(problem.has_value());
    expectStrides(problem->stats, 0, 100, 1);
    // (T, H): head stride 1, sequence stride H.
    problem = accepted(withStrides({7, 1, 8, 1}));
    ASSERT_TRUE(problem.has_value());
    expectStrides(problem->stats, 0, 1, 8);
    declined(withStrides({7, 5, 2, 1}),
             "layout",
             "stats (uid 6) strides [7,5,2,1] are neither packed (H, T) nor packed (T, H)");
    declined(withStrides({7, 0, 1, 1}), "layout", "neither packed (H, T) nor packed (T, H)");
}

TEST(TestFlydslSdpaBwdMatcher, LY5RaggedOutputsIgnoreTheirBatchStrideDenseOnesDoNot)
{
    // A ragged dQ places its batches by its offsets, so a batch stride that would make the
    // batches overlap, or that breaks the vector multiple, is never read.
    EXPECT_TRUE(accepted(
        raggedSpec({"dq"}).withEdit([](SdpaBwdGraph& g) { g.tensor("dq").strides[0] = 0; })));
    EXPECT_TRUE(accepted(
        raggedSpec({"dq"}).withEdit([](SdpaBwdGraph& g) { g.tensor("dq").strides[0] = 3; })));
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("dq").strides[0] = 0; }),
             "layout",
             "elements overlap");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("dq").strides[0] = 3; }),
             "layout",
             "stride 3 on axis 0");
    // The head and sequence axes of a ragged tensor are still checked.
    declined(raggedSpec({"dq"}).withEdit([](SdpaBwdGraph& g) { g.tensor("dq").strides[1] = 3; }),
             "layout",
             "stride 3 on axis 1");
}

TEST(TestFlydslSdpaBwdMatcher, ST5DistinctOutputsSharingAUidStillDecline)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.dK = g.attributes.dQ; }),
             "operand",
             "shares its uid");
    declined(raggedSpec({"dk", "dv"}).withEdit([](SdpaBwdGraph& g) {
        g.attributes.dV = g.attributes.dK;
    }),
             "operand",
             "shares its uid");
}

TEST(TestFlydslSdpaBwdMatcher, PV4SeqLenOtherThanInt32Declines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_q").dtype = data_objects::DataType::INT64;
    }),
             "varlen",
             "seq_len_q (uid 13) is INT64, not INT32");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_kv").dims = {1, 1, 1, 1};
    }),
             "varlen",
             "seq_len_kv (uid 14) dims [1,1,1,1] != [2,1,1,1]");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_q").strides = {2, 1, 1, 1};
    }),
             "varlen",
             "seq_len_q (uid 13) batch stride 2 is not 1");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_q").dtype = data_objects::DataType::INT32;
    })));
}

TEST(TestFlydslSdpaBwdMatcher, PV11SeqLenMustBeDenseAndAlignedToItsElementSize)
{
    for(const char* tensor : {"seq_len_q", "seq_len_kv"})
    {
        SCOPED_TRACE(tensor);
        const std::string name = tensor;
        const auto withAlignment = [name](int64_t alignment) {
            return baseline().withEdit([name, alignment](SdpaBwdGraph& g) {
                addSeqLens(g);
                g.tensor(name).alignment = alignment;
            });
        };
        EXPECT_TRUE(accepted(withAlignment(4)));
        declined(withAlignment(2), "varlen", name + " (uid ");
        declined(
            withAlignment(2), "varlen", "declares alignment 2 bytes, below its element size 4");
    }
    const auto withStrides = [](int64_t batch, const std::vector<int64_t>& strides) {
        SdpaBwdSpec spec;
        spec.batch = batch;
        return spec.withEdit([strides](SdpaBwdGraph& g) {
            addSeqLens(g);
            g.tensor("seq_len_kv").strides = strides;
        });
    };
    EXPECT_TRUE(accepted(withStrides(2, {1, 1, 1, 1})));
    declined(withStrides(2, {1, 3, 1, 1}),
             "varlen",
             "seq_len_kv (uid 14) strides [1,3,1,1] are not dense for dims [2,1,1,1]");
    // A single batch has no batch stride to compare, but the strides are still dense.
    EXPECT_TRUE(accepted(withStrides(1, {1, 1, 1, 1})));
    declined(withStrides(1, {5, 1, 1, 1}), "varlen", "strides [5,1,1,1] are not dense");
}

TEST(TestFlydslSdpaBwdMatcher, PV7SeqLenMustBeADeviceTensorWithoutRaggedOffsets)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_q").isVirtual = true;
    }),
             "varlen",
             "seq_len_q (uid 13) is virtual");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_kv").runtimePassByValue = true;
    }),
             "varlen",
             "seq_len_kv (uid 14) is pass-by-value");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_q").value = int32_t{3};
    }),
             "varlen",
             "seq_len_q (uid 13) is pass-by-value");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        g.tensor("seq_len_kv").raggedOffsetUid = 99;
    }),
             "varlen",
             "seq_len_kv (uid 14) has a ragged offset tensor");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { addSeqLens(g); })));
}

TEST(TestFlydslSdpaBwdMatcher, PV8RaggedOffsetOnBiasDbiasOrSeedOffsetDeclines)
{
    const auto withBias = [](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
    };
    declined(baseline().withEdit(withBias).withEdit(
                 [](SdpaBwdGraph& g) { g.tensor("bias").raggedOffsetUid = 99; }),
             "varlen",
             "bias (uid 11) has a ragged offset tensor");
    declined(baseline().withEdit(withBias).withEdit(
                 [](SdpaBwdGraph& g) { g.tensor("dbias").raggedOffsetUid = 99; }),
             "varlen",
             "dBias (uid 12) has a ragged offset tensor");
    const auto withDropout = [](SdpaBwdGraph& g) { addDropout(g); };
    declined(baseline().withEdit(withDropout).withEdit([](SdpaBwdGraph& g) {
        g.tensor("seed").raggedOffsetUid = 99;
    }),
             "varlen",
             "seed (uid 15) has a ragged offset tensor");
    declined(baseline().withEdit(withDropout).withEdit([](SdpaBwdGraph& g) {
        g.tensor("offset").raggedOffsetUid = 99;
    }),
             "varlen",
             "offset (uid 16) has a ragged offset tensor");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.tensor("stats").raggedOffsetUid = 99; }),
             "varlen",
             "ragged_offset (uid 99) is not in the graph");
    EXPECT_TRUE(accepted(baseline().withEdit(withBias).withEdit(withDropout)));
}

TEST(TestFlydslSdpaBwdMatcher, PV10BiasOrDbiasWithPaddingMaskDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        addBias(g);
    }),
             "varlen",
             "bias (uid 11) with padding_mask");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        addBias(g);
        addDbias(g);
    }),
             "varlen",
             "bias (uid 11) with padding_mask");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
    })));
}

// ---------------------------------------------------------------------------
// Bias and dBias
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, BI1BiasRankUpToFourRightAlignedWithBroadcastBatchHeadAndRows)
{
    struct Case
    {
        std::vector<int64_t> dims;
        bool broadcastBatch;
        bool broadcastHead;
        int64_t seqStride;
    };
    const std::vector<Case> accepts{
        {{2, 8, 16, 16}, false, false, 16},
        {{1, 8, 16, 16}, true, false, 16},
        {{2, 1, 16, 16}, false, true, 16},
        {{2, 8, 1, 16}, false, false, 0},
        {{8, 16, 16}, true, false, 16},
        {{16, 16}, true, true, 16},
        {{16}, true, true, 0},
    };
    for(const auto& c : accepts)
    {
        SCOPED_TRACE(flydsl_sdpa_bwd::detail::listOf(c.dims));
        const auto dims = c.dims;
        const auto problem
            = accepted(baseline().withEdit([dims](SdpaBwdGraph& g) { addBias(g, dims); }));
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->biasUid, sdpa_bwd_uid::BIAS);
        EXPECT_EQ(problem->biasBroadcastBatch, c.broadcastBatch);
        EXPECT_EQ(problem->biasBroadcastHead, c.broadcastHead);
        EXPECT_EQ(problem->biasStrides.seq, c.seqStride);
        EXPECT_EQ(problem->biasAlignmentBytes, 16);
    }
    // The key axis does not broadcast, and the rank stops at four.
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g, {2, 8, 16, 1}); }),
             "attn_mask",
             "do not broadcast to [2,8,16,16]");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g, {2, 8, 16, 8}); }),
             "attn_mask",
             "do not broadcast");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g, {1, 2, 8, 16, 16}); }),
             "attn_mask",
             "rank 5");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g).strides[2] = -16; }),
             "layout",
             "bias (uid 11) has a negative stride");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g).strides[2] = 16; })));
}

TEST(TestFlydslSdpaBwdMatcher, BI2BiasDtypeOtherThanQsDeclines)
{
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addBias(g).dtype = data_objects::DataType::BFLOAT16; }),
             "attn_mask",
             "bias (uid 11) is BFLOAT16, but Q is HALF");
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addBias(g).dtype = data_objects::DataType::BOOLEAN; }),
             "attn_mask",
             "BOOLEAN");
    EXPECT_TRUE(accepted(baseline().withEdit(
        [](SdpaBwdGraph& g) { addBias(g).dtype = data_objects::DataType::HALF; })));
}

TEST(TestFlydslSdpaBwdMatcher, BI2AnF32BiasBesideA16BitQueryNeedsTheEnginesOptIn)
{
    const auto f32Bias = [](data_objects::DataType queryType, bool withDbias) {
        SdpaBwdSpec spec;
        spec.dtype = queryType;
        return spec.withEdit([=](SdpaBwdGraph& g) {
            addBias(g).dtype = data_objects::DataType::FLOAT;
            if(withDbias)
            {
                addDbias(g);
            }
        });
    };
    for(const auto queryType : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        SCOPED_TRACE(static_cast<int>(queryType));
        declined(f32Bias(queryType, false),
                 "attn_mask",
                 "does not accept an f32 bias beside a 16-bit Q");
        declined(f32Bias(queryType, false),
                 "attn_mask",
                 "does not accept an f32 bias beside a 16-bit Q",
                 ACCEPT_FLOAT);
        const auto problem = accepted(f32Bias(queryType, true), ACCEPT_F32_BIAS);
        ASSERT_TRUE(problem.has_value());
        // The bias and dBias are 4 bytes wide beside a 2-byte query; the dBias keeps the bias's
        // dtype (BI-7).
        EXPECT_EQ(problem->elementBytes, 2U);
        EXPECT_EQ(problem->biasElementBytes, 4U);
        EXPECT_EQ(problem->dbiasUid, sdpa_bwd_uid::DBIAS);
    }
    // Only FLOAT beside a 16-bit Q is opened: another dtype still declines, as does a FLOAT
    // bias beside a query that is neither.
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addBias(g).dtype = data_objects::DataType::BFLOAT16; }),
             "attn_mask",
             "bias (uid 11) is BFLOAT16, but Q is HALF",
             ACCEPT_F32_BIAS);
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addBias(g).dtype = data_objects::DataType::BOOLEAN; }),
             "attn_mask",
             "BOOLEAN",
             ACCEPT_F32_BIAS);
    // A FLOAT bias beside a FLOAT query is the query's dtype and needs no opt-in beyond FLOAT.
    const auto fp32
        = accepted(fp32Spec().withEdit([](SdpaBwdGraph& g) { addBias(g); }), ACCEPT_FLOAT);
    ASSERT_TRUE(fp32.has_value());
    EXPECT_EQ(fp32->biasElementBytes, 4U);
    // A 16-bit bias is 2 bytes, and a graph without one reads the query's width.
    const auto half = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g); }));
    ASSERT_TRUE(half.has_value());
    EXPECT_EQ(half->biasElementBytes, 2U);
    const auto none = accepted(fp32Spec(), ACCEPT_FLOAT);
    ASSERT_TRUE(none.has_value());
    EXPECT_EQ(none->biasElementBytes, 4U);
    // A mask or padding with an f32 bias declines as with any bias (MW-10, PV-10).
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g).dtype = data_objects::DataType::FLOAT;
        g.attributes.causalMask = true;
    }),
             "mask",
             "a causal or window mask with bias",
             ACCEPT_F32_BIAS);
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g).dtype = data_objects::DataType::FLOAT;
        addSeqLens(g);
    }),
             "varlen",
             "with padding_mask",
             ACCEPT_F32_BIAS);
}

TEST(TestFlydslSdpaBwdMatcher,
     BI9AnF32DbiasStrideIsAMultipleOfFourElementsAndTheSlabIsBoundedAtFourBytes)
{
    const auto f32DbiasRowStride = [](int64_t rowStride) {
        return baseline().withEdit([rowStride](SdpaBwdGraph& g) {
            addBias(g).dtype = data_objects::DataType::FLOAT;
            addDbias(g).strides
                = {int64_t{8} * 16 * rowStride, int64_t{16} * rowStride, rowStride, 1};
        });
    };
    // 20 elements are 80 bytes: whole 16-byte vectors of FLOAT, though not of f16.
    const auto problem = accepted(f32DbiasRowStride(20), ACCEPT_F32_BIAS);
    ASSERT_TRUE(problem.has_value());
    expectStrides(problem->dbiasStrides, int64_t{8} * 16 * 20, int64_t{16} * 20, 20);
    declined(f32DbiasRowStride(18),
             "layout",
             "dBias (uid 12) stride 18 on axis 2 (extent 16) is not a non-negative multiple of 4 "
             "elements",
             ACCEPT_F32_BIAS);

    // 127 tile rows at the stride plus the 256 addressed key columns, at 4 bytes each beside an
    // f16 query: the bound that serves an f16 bias at twice the stride.
    const auto withBiasStride = [](data_objects::DataType biasType, int64_t seqStride) {
        return baseline().withEdit([=](SdpaBwdGraph& g) {
            auto& bias = addBias(g);
            bias.dtype = biasType;
            bias.strides[2] = seqStride;
        });
    };
    EXPECT_TRUE(accepted(withBiasStride(data_objects::DataType::FLOAT, 2105376), ACCEPT_F32_BIAS));
    EXPECT_TRUE(accepted(withBiasStride(data_objects::DataType::FLOAT, 4227324), ACCEPT_F32_BIAS));
    declined(withBiasStride(data_objects::DataType::FLOAT, 4227328),
             "layout",
             "bias (uid 11) per-head slab",
             ACCEPT_F32_BIAS);
    EXPECT_TRUE(accepted(withBiasStride(data_objects::DataType::HALF, 4210744)));
}

TEST(TestFlydslSdpaBwdMatcher, SH1ValueHeadsOfTheirOwnNeedTheEnginesOptInAndTheirConditions)
{
    const auto valueHeads = [](int64_t kvHeads, int64_t heads) {
        return baseline().withEdit([=](SdpaBwdGraph& g) {
            g.tensor("k").dims[1] = kvHeads;
            g.tensor("dk").dims[1] = kvHeads;
            g.tensor("v").dims[1] = heads;
            g.tensor("dv").dims[1] = heads;
        });
    };
    // Without the opt-in V's heads must equal K's.
    declined(valueHeads(4, 2), "shape", "V (uid 3) dims [2,2,16,64] != [2,4,16,64]");
    declined(valueHeads(4, 2), "shape", "V (uid 3)", ACCEPT_F32_BIAS);
    const auto problem = accepted(valueHeads(4, 2), ACCEPT_VALUE_HEADS);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->numHeads, 8);
    EXPECT_EQ(problem->numKvHeads, 4);
    EXPECT_EQ(problem->numVHeads, 2);
    // V heads above K's are served too while Hq divides by both.
    EXPECT_EQ(accepted(valueHeads(2, 4), ACCEPT_VALUE_HEADS)->numVHeads, 4);
    // With the opt-in, V heads that equal K's are the old graph.
    EXPECT_EQ(accepted(valueHeads(4, 4), ACCEPT_VALUE_HEADS)->numVHeads, 4);
    EXPECT_EQ(accepted(baseline())->numVHeads, 8);

    // dV has V's dims, not K's.
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.tensor("v").dims[1] = 2;
        g.tensor("dv").dims[1] = 4;
    }),
             "shape",
             "dV (uid 9)",
             ACCEPT_VALUE_HEADS);
    // Hq must be a multiple of Hv as well as of Hk.
    declined(valueHeads(4, 3), "gqa", "are not a multiple of value heads 3", ACCEPT_VALUE_HEADS);
    declined(
        valueHeads(3, 2), "gqa", "are not a multiple of key/value heads 3", ACCEPT_VALUE_HEADS);
    // No bias, not FLOAT, not ragged.
    declined(valueHeads(4, 2).withEdit([](SdpaBwdGraph& g) { addBias(g); }),
             "shape",
             "differ from key heads 4 with a bias",
             ACCEPT_VALUE_HEADS);
    declined(fp32Spec().withEdit([](SdpaBwdGraph& g) {
        g.tensor("k").dims[1] = 4;
        g.tensor("dk").dims[1] = 4;
        g.tensor("v").dims[1] = 2;
        g.tensor("dv").dims[1] = 2;
    }),
             "shape",
             "differ from key heads 4 under FLOAT",
             flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS);
    declined(valueHeads(4, 2).withEdit([](SdpaBwdGraph& g) {
        addSeqLens(g);
        addRagged(g, "k");
        addRagged(g, "v");
        addRagged(g, "dk");
        addRagged(g, "dv");
    }),
             "shape",
             "with a ragged tensor",
             ACCEPT_VALUE_HEADS);
    // Padding and a mask are served.
    EXPECT_TRUE(accepted(valueHeads(4, 2).withEdit([](SdpaBwdGraph& g) { addSeqLens(g); }),
                         ACCEPT_VALUE_HEADS));
    EXPECT_TRUE(
        accepted(valueHeads(4, 2).withEdit([](SdpaBwdGraph& g) { g.attributes.causalMask = true; }),
                 ACCEPT_VALUE_HEADS));
}

TEST(TestFlydslSdpaBwdMatcher, BI3BiasBroadcastOverBatchOrHeadWithDbiasAccepts)
{
    auto problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g, {1, 8, 16, 16});
        addDbias(g);
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(problem->biasBroadcastBatch);
    EXPECT_FALSE(problem->biasBroadcastHead);
    EXPECT_EQ(problem->dbiasUid, sdpa_bwd_uid::DBIAS);
    expectStrides(problem->dbiasStrides, 0, 256, 16);

    problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g, {2, 1, 16, 16});
        addDbias(g);
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_FALSE(problem->biasBroadcastBatch);
    EXPECT_TRUE(problem->biasBroadcastHead);
    EXPECT_EQ(problem->dbiasUid, sdpa_bwd_uid::DBIAS);
}

TEST(TestFlydslSdpaBwdMatcher, BI4RowBroadcastBiasWithDbiasDeclinesAndBiasAloneAccepts)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g, {2, 8, 1, 16});
        addDbias(g);
    }),
             "dbias",
             "row-broadcast bias");
    const auto biasOnly
        = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addBias(g, {2, 8, 1, 16}); }));
    ASSERT_TRUE(biasOnly.has_value());
    EXPECT_EQ(biasOnly->biasUid, sdpa_bwd_uid::BIAS);
    EXPECT_EQ(biasOnly->dbiasUid, NO_UID);
}

TEST(TestFlydslSdpaBwdMatcher, BI5DbiasShapeOtherThanBiasShapeDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g).dims = {1, 8, 16, 16};
    }),
             "dbias",
             "dBias dims [1,8,16,16] != bias dims [2,8,16,16]");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
    })));
}

TEST(TestFlydslSdpaBwdMatcher, BI6DbiasWithoutBiasDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
        g.attributes.biasUid.reset();
    }),
             "dbias",
             "without a bias");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g);
    })));
}

TEST(TestFlydslSdpaBwdMatcher, BI7DbiasDtypeOtherThanBiasDtypeDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g).dtype = data_objects::DataType::BFLOAT16;
    }),
             "dbias",
             "dBias (uid 12) is BFLOAT16, but bias is HALF");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g).dtype = data_objects::DataType::HALF;
    })));
}

TEST(TestFlydslSdpaBwdMatcher, BI9DbiasStridesOfNonUnitAxesNeedAMultipleOfTheVectorWidth)
{
    const auto withDbiasRowStride = [](const SdpaBwdSpec& spec, int64_t rowStride) {
        return spec.withEdit([rowStride](SdpaBwdGraph& g) {
            addBias(g);
            addDbias(g).strides
                = {int64_t{8} * 16 * rowStride, int64_t{16} * rowStride, rowStride, 1};
        });
    };
    const auto problem = accepted(withDbiasRowStride(baseline(), 24));
    ASSERT_TRUE(problem.has_value());
    expectStrides(problem->dbiasStrides, int64_t{8} * 16 * 24, int64_t{16} * 24, 24);
    declined(withDbiasRowStride(baseline(), 20),
             "layout",
             "dBias (uid 12) stride 20 on axis 2 (extent 16) is not a non-negative multiple of 8 "
             "elements");
    // The input bias at the same stride is the engine's chunk contract, not the matcher's.
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g).strides = {int64_t{8} * 16 * 20, int64_t{16} * 20, 20, 1};
        addDbias(g).strides = {int64_t{8} * 16 * 24, int64_t{16} * 24, 24, 1};
    })));

    // The batch and head strides are checked too.
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g);
        addDbias(g).strides = {int64_t{8} * 16 * 16 + 4, int64_t{16} * 16, 16, 1};
    }),
             "layout",
             "dBias (uid 12) stride 2052 on axis 0");
    // An axis of one element has no stride to align.
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addBias(g, {1, 8, 16, 16});
        addDbias(g).strides = {7, 256, 16, 1};
    })));

    // FLOAT vectors are 4 elements wide.
    const auto fp32 = accepted(withDbiasRowStride(fp32Spec(), 20), ACCEPT_FLOAT);
    ASSERT_TRUE(fp32.has_value());
    expectStrides(fp32->dbiasStrides, int64_t{8} * 16 * 20, int64_t{16} * 20, 20);
    declined(withDbiasRowStride(fp32Spec(), 18),
             "layout",
             "dBias (uid 12) stride 18 on axis 2 (extent 16) is not a non-negative multiple of 4 "
             "elements",
             ACCEPT_FLOAT);
}

// ---------------------------------------------------------------------------
// Dropout and seed
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, DR1NullOrZeroProbabilityIsOffAndOpenUnitIntervalIsOn)
{
    auto problem = accepted(baseline());
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->dropoutP, 0.0F);
    EXPECT_EQ(problem->seedWidth, SeedWidth::NONE);
    EXPECT_EQ(problem->seedForm, SeedForm::NONE);

    problem = accepted(
        baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.dropoutProbability = 0.0F; }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->dropoutP, 0.0F);
    EXPECT_EQ(problem->seedUid, NO_UID);

    problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addDropout(g, 0.5F); }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->dropoutP, 0.5F);
    EXPECT_EQ(problem->seedUid, sdpa_bwd_uid::SEED);
    EXPECT_EQ(problem->offsetUid, sdpa_bwd_uid::OFFSET);
}

TEST(TestFlydslSdpaBwdMatcher, DR2ProbabilityOutsideZeroToOneDeclines)
{
    for(const float p : {1.0F, 1.5F, -0.1F, std::numeric_limits<float>::quiet_NaN()})
    {
        SCOPED_TRACE(p);
        declined(baseline().withEdit([p](SdpaBwdGraph& g) { addDropout(g, p); }),
                 "dropout",
                 "is outside [0, 1)");
    }
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { addDropout(g, 0.999F); })));
}

TEST(TestFlydslSdpaBwdMatcher, DR3ProbabilityNeedsBothSeedAndOffsetAndTheyNeedProbability)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.attributes.offsetUid.reset();
    }),
             "dropout",
             "needs both seed and offset");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.attributes.seedUid.reset();
    }),
             "dropout",
             "needs both seed and offset");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.dropoutProbability = 0.3F; }),
             "dropout",
             "needs both seed and offset");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.attributes.dropoutProbability.reset();
    }),
             "dropout",
             "without dropout_probability > 0");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { addDropout(g); })));
}

TEST(TestFlydslSdpaBwdMatcher, DR9ProbabilityZeroIsNoDropoutWhateverSeedAndOffsetAreNamed)
{
    const auto plain = accepted(baseline());
    ASSERT_TRUE(plain.has_value());
    const auto zero = [](float p = 0.0F) {
        return baseline().withEdit([p](SdpaBwdGraph& g) { g.attributes.dropoutProbability = p; });
    };
    const auto expectPlain = [&](const std::optional<SdpaBwdProblem>& problem) {
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->dropoutP, 0.0F);
        EXPECT_EQ(problem->seedWidth, SeedWidth::NONE);
        EXPECT_EQ(problem->seedForm, SeedForm::NONE);
        EXPECT_EQ(problem->seedUid, NO_UID);
        EXPECT_EQ(problem->offsetUid, NO_UID);
    };
    expectPlain(accepted(zero()));
    // Named seed and offset: a device INT64 pair, or a pass-by-value INT32 or INT64 pair.
    for(const bool passByValue : {false, true})
    {
        for(const auto type : {data_objects::DataType::INT32, data_objects::DataType::INT64})
        {
            if(type == data_objects::DataType::INT32 && !passByValue)
            {
                continue;
            }
            SCOPED_TRACE(std::string(data_objects::EnumNameDataType(type))
                         + (passByValue ? " by value" : " device"));
            expectPlain(accepted(baseline().withEdit(
                [=](SdpaBwdGraph& g) { addDropout(g, 0.0F, type, passByValue); })));
        }
    }
    // Either one alone is not read, so it is allowed.
    expectPlain(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.attributes.offsetUid.reset();
    })));
    expectPlain(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.attributes.seedUid.reset();
    })));

    // A named seed or offset is gated as at p > 0.
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addDropout(g, 0.0F, data_objects::DataType::INT32); }),
             "dropout",
             "seed (uid 15) is a device INT32 tensor");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.tensor("offset").dtype = data_objects::DataType::INT32;
    }),
             "dropout",
             "offset (uid 16) is a device INT32 tensor");
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addDropout(g, 0.0F, data_objects::DataType::FLOAT); }),
             "dropout",
             "is FLOAT, not INT32 or INT64");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.tensor("seed").dims = {1, 1, 1, 2};
    }),
             "dropout",
             "are not a scalar");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.tensor("seed").isVirtual = true;
    }),
             "dropout",
             "seed (uid 15) is virtual");
    // A named seed that is not in the graph is declined.
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.dropoutProbability = 0.0F;
        g.attributes.seedUid = 99;
    }),
             "dropout",
             "seed (uid 99)");

    // The mask, scale and inverse-scale tensors keep their rule beside probability 0.
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.attributes.dropoutMaskUid = sdpa_bwd_uid::DROPOUT_MASK;
    }),
             "dropout",
             "dropout_mask_tensor_uid is set");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.attributes.dropoutScaleUid = sdpa_bwd_uid::DROPOUT_SCALE;
    }),
             "dropout",
             "dropout_scale_tensor_uid is set");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.0F);
        g.attributes.dropoutScaleInvUid = sdpa_bwd_uid::DROPOUT_SCALE_INV;
    }),
             "dropout",
             "dropout_scale_inv_tensor_uid is set");
    // Probability unset with a seed stays half-stated.
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.attributes.dropoutProbability.reset();
    }),
             "dropout",
             "without dropout_probability > 0");
}

TEST(TestFlydslSdpaBwdMatcher, DR4Int32AndInt64SeedAndOffsetAcceptAndRecordTheWidth)
{
    auto problem = accepted(baseline().withEdit(
        [](SdpaBwdGraph& g) { addDropout(g, 0.2F, data_objects::DataType::INT32, true); }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->seedWidth, SeedWidth::INT32);

    problem = accepted(baseline().withEdit(
        [](SdpaBwdGraph& g) { addDropout(g, 0.2F, data_objects::DataType::INT64); }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->seedWidth, SeedWidth::INT64);

    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addDropout(g, 0.2F, data_objects::DataType::FLOAT); }),
             "dropout",
             "is FLOAT, not INT32 or INT64");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.2F, data_objects::DataType::INT64, true);
        g.tensor("offset").dtype = data_objects::DataType::INT32;
    }),
             "dropout",
             "seed (uid 15) is INT64 but offset (uid 16) is INT32");
}

TEST(TestFlydslSdpaBwdMatcher, DR4ADeviceInt32SeedOrOffsetDeclinesAndAPassByValueInt32IsServed)
{
    // The kernels read 8 bytes at a device seed or offset, as the forward engine's do.
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { addDropout(g, 0.2F, data_objects::DataType::INT32); }),
             "dropout",
             "seed (uid 15) is a device INT32 tensor");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.tensor("offset").dtype = data_objects::DataType::INT32;
    }),
             "dropout",
             "offset (uid 16) is a device INT32 tensor");
    // A constant or runtime pass-by-value INT32 is served.
    const auto constant = accepted(baseline().withEdit(
        [](SdpaBwdGraph& g) { addDropout(g, 0.2F, data_objects::DataType::INT32, true); }));
    ASSERT_TRUE(constant.has_value());
    EXPECT_EQ(constant->seedForm, SeedForm::PASS_BY_VALUE);
    EXPECT_EQ(constant->seedWidth, SeedWidth::INT32);
    const auto runtime = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.2F, data_objects::DataType::INT32);
        g.tensor("seed").runtimePassByValue = true;
        g.tensor("offset").runtimePassByValue = true;
    }));
    ASSERT_TRUE(runtime.has_value());
    EXPECT_EQ(runtime->seedForm, SeedForm::PASS_BY_VALUE);
    EXPECT_EQ(runtime->seedWidth, SeedWidth::INT32);
}

TEST(TestFlydslSdpaBwdMatcher, DR6SeedAndOffsetAsDeviceOrPassByValueScalarsAccept)
{
    auto problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addDropout(g); }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->seedForm, SeedForm::DEVICE);

    for(const auto type : {data_objects::DataType::INT32, data_objects::DataType::INT64})
    {
        SCOPED_TRACE(data_objects::EnumNameDataType(type));
        problem = accepted(
            baseline().withEdit([type](SdpaBwdGraph& g) { addDropout(g, 0.2F, type, true); }));
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->seedForm, SeedForm::PASS_BY_VALUE);
        EXPECT_EQ(problem->seedWidth,
                  type == data_objects::DataType::INT32 ? SeedWidth::INT32 : SeedWidth::INT64);
    }
    problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.tensor("seed").runtimePassByValue = true;
        g.tensor("offset").runtimePassByValue = true;
    }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->seedForm, SeedForm::PASS_BY_VALUE);

    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.tensor("seed").isVirtual = true;
    }),
             "dropout",
             "seed (uid 15) is virtual");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.tensor("seed").dims = {1, 1, 1, 2};
    }),
             "dropout",
             "seed (uid 15) dims [1,1,1,2] are not a scalar (every extent 1)");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.tensor("offset").dims = {2};
        g.tensor("offset").strides = {1};
    }),
             "dropout",
             "offset (uid 16) dims [2] are not a scalar (every extent 1)");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g);
        g.tensor("seed").value = int64_t{7};
    }),
             "dropout",
             "differ");
}

TEST(TestFlydslSdpaBwdMatcher, DR6SeedAndOffsetOfAnyRankWithEveryExtentOneAccept)
{
    // The frontend's constant form carries dims [1]; a device tensor may have any scalar rank.
    for(const auto& dims : {std::vector<int64_t>{1}, {1, 1}, {1, 1, 1}, {1, 1, 1, 1}})
    {
        SCOPED_TRACE(dims.size());
        const auto rank = [&dims](SdpaBwdGraph& g) {
            for(const char* name : {"seed", "offset"})
            {
                g.tensor(name).dims = dims;
                g.tensor(name).strides = std::vector<int64_t>(dims.size(), 1);
            }
        };
        for(const auto type : {data_objects::DataType::INT32, data_objects::DataType::INT64})
        {
            const auto width
                = type == data_objects::DataType::INT32 ? SeedWidth::INT32 : SeedWidth::INT64;
            // Device (INT64 only), constant-valued and runtime pass-by-value.
            std::optional<SdpaBwdProblem> problem;
            if(type == data_objects::DataType::INT64)
            {
                problem = accepted(baseline().withEdit([=](SdpaBwdGraph& g) {
                    addDropout(g, 0.2F, type, false);
                    rank(g);
                }));
                ASSERT_TRUE(problem.has_value());
                EXPECT_EQ(problem->seedForm, SeedForm::DEVICE);
                EXPECT_EQ(problem->seedWidth, width);
            }
            problem = accepted(baseline().withEdit([=](SdpaBwdGraph& g) {
                addDropout(g, 0.2F, type, true);
                rank(g);
            }));
            ASSERT_TRUE(problem.has_value());
            EXPECT_EQ(problem->seedForm, SeedForm::PASS_BY_VALUE);
            EXPECT_EQ(problem->seedWidth, width);
            problem = accepted(baseline().withEdit([=](SdpaBwdGraph& g) {
                addDropout(g, 0.2F, type, false);
                rank(g);
                g.tensor("seed").runtimePassByValue = true;
                g.tensor("offset").runtimePassByValue = true;
            }));
            ASSERT_TRUE(problem.has_value());
            EXPECT_EQ(problem->seedForm, SeedForm::PASS_BY_VALUE);
        }
    }
}

TEST(TestFlydslSdpaBwdMatcher, DR8DeviceSeedAndOffsetMustBeDenseAndAlignedToTheirElementSize)
{
    struct Case
    {
        data_objects::DataType type;
        int64_t elementBytes;
    };
    for(const Case entry : {Case{data_objects::DataType::INT64, 8}})
    {
        const auto type = entry.type;
        const auto elementBytes = entry.elementBytes;
        for(const char* tensor : {"seed", "offset"})
        {
            SCOPED_TRACE(std::string(data_objects::EnumNameDataType(type)) + " " + tensor);
            const std::string name = tensor;
            const auto withAlignment = [type, name](int64_t alignment) {
                return baseline().withEdit([type, name, alignment](SdpaBwdGraph& g) {
                    addDropout(g, 0.2F, type);
                    g.tensor(name).alignment = alignment;
                });
            };
            EXPECT_TRUE(accepted(withAlignment(elementBytes)));
            declined(withAlignment(elementBytes / 2),
                     "dropout",
                     name + " (uid " + (name == "seed" ? "15" : "16") + ") declares alignment "
                         + std::to_string(elementBytes / 2) + " bytes, below its element size "
                         + std::to_string(elementBytes));
        }
    }
    const auto withStrides = [](const std::vector<int64_t>& strides) {
        return baseline().withEdit([strides](SdpaBwdGraph& g) {
            addDropout(g);
            g.tensor("offset").strides = strides;
        });
    };
    EXPECT_TRUE(accepted(withStrides({1, 1, 1, 1})));
    declined(withStrides({2, 1, 1, 1}),
             "dropout",
             "offset (uid 16) strides [2,1,1,1] are not dense for dims [1,1,1,1]");

    // A pass-by-value scalar is uploaded by value: it has no memory to align.
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) {
        addDropout(g, 0.2F, data_objects::DataType::INT64, true);
        g.tensor("seed").alignment = 1;
        g.tensor("offset").strides = {2, 2, 2, 2};
    })));
}

TEST(TestFlydslSdpaBwdMatcher, DR7DropoutMaskScaleAndScaleInvTensorsDecline)
{
    declined(baseline().withEdit(
                 [](SdpaBwdGraph& g) { g.attributes.dropoutMaskUid = sdpa_bwd_uid::DROPOUT_MASK; }),
             "dropout",
             "dropout_mask_tensor_uid");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.dropoutScaleUid = sdpa_bwd_uid::DROPOUT_SCALE;
    }),
             "dropout",
             "dropout_scale_tensor_uid");
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.dropoutScaleInvUid = sdpa_bwd_uid::DROPOUT_SCALE_INV;
    }),
             "dropout",
             "dropout_scale_inv_tensor_uid");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { addDropout(g); })));
}

// ---------------------------------------------------------------------------
// Scale
// ---------------------------------------------------------------------------

TEST(TestFlydslSdpaBwdMatcher, SC1ScaleValueOrPassByValueTensorAcceptsAndAbsentIsOne)
{
    auto problem = accepted(baseline());
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->scaleSource, ScaleSource::VALUE);
    EXPECT_EQ(problem->scaleValue, 1.0F);

    problem = accepted(
        baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.attnScaleValue = 0.125F; }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->scaleSource, ScaleSource::VALUE);
    EXPECT_EQ(problem->scaleValue, 0.125F);
    EXPECT_EQ(problem->scaleUid, NO_UID);

    problem = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addScaleTensor(g, 0.25F); }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->scaleSource, ScaleSource::TENSOR);
    EXPECT_EQ(problem->scaleUid, sdpa_bwd_uid::SCALE);
    EXPECT_EQ(problem->scaleValue, 0.25F);

    problem
        = accepted(baseline().withEdit([](SdpaBwdGraph& g) { addScaleTensor(g, std::nullopt); }));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->scaleSource, ScaleSource::TENSOR);
    EXPECT_EQ(problem->scaleUid, sdpa_bwd_uid::SCALE);
}

TEST(TestFlydslSdpaBwdMatcher, SC2DeviceScaleTensorDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        auto& scale = addScaleTensor(g, std::nullopt);
        scale.runtimePassByValue = false;
    }),
             "scale",
             "scale (uid 10) is a device tensor");
    EXPECT_TRUE(accepted(baseline().withEdit([](SdpaBwdGraph& g) { addScaleTensor(g, 0.25F); })));
}

TEST(TestFlydslSdpaBwdMatcher, SC3ScaleValueAndScaleTensorTogetherDecline)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addScaleTensor(g, 0.25F);
        g.attributes.attnScaleValue = 0.125F;
    }),
             "scale",
             "both attn_scale_value and scale_tensor_uid set");
    EXPECT_TRUE(accepted(
        baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.attnScaleValue = 0.125F; })));
}

TEST(TestFlydslSdpaBwdMatcher, SC4ZeroAndNegativeScalesAccept)
{
    for(const float scale : {0.0F, -1.2F, 1.2F})
    {
        SCOPED_TRACE(scale);
        auto problem = accepted(
            baseline().withEdit([scale](SdpaBwdGraph& g) { g.attributes.attnScaleValue = scale; }));
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->scaleSource, ScaleSource::VALUE);
        EXPECT_EQ(problem->scaleValue, scale);

        problem
            = accepted(baseline().withEdit([scale](SdpaBwdGraph& g) { addScaleTensor(g, scale); }));
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->scaleSource, ScaleSource::TENSOR);
        EXPECT_EQ(problem->scaleValue, scale);
    }
}

TEST(TestFlydslSdpaBwdMatcher, SC5ScaleBeyond2Pow20InMagnitudeOrNonFiniteDeclines)
{
    for(const float scale : {TWO_POW_20 + 1.0F,
                             -2.0F * TWO_POW_20,
                             std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()})
    {
        SCOPED_TRACE(scale);
        declined(
            baseline().withEdit([scale](SdpaBwdGraph& g) { g.attributes.attnScaleValue = scale; }),
            "scale",
            "attn_scale_value");
        declined(baseline().withEdit([scale](SdpaBwdGraph& g) { addScaleTensor(g, scale); }),
                 "scale",
                 "scale (uid 10) value");
    }
    for(const float scale : {TWO_POW_20, -TWO_POW_20})
    {
        SCOPED_TRACE(scale);
        EXPECT_TRUE(accepted(baseline().withEdit(
            [scale](SdpaBwdGraph& g) { g.attributes.attnScaleValue = scale; })));
        EXPECT_TRUE(
            accepted(baseline().withEdit([scale](SdpaBwdGraph& g) { addScaleTensor(g, scale); })));
    }
}

// ---------------------------------------------------------------------------
// Sink, dSink, rng_dump, deterministic, max_total_seq_len
// ---------------------------------------------------------------------------

/// The options of an engine that serves a dSink (and so a sink) beside a 16-bit query.
constexpr MatchOptions ACCEPT_DSINK = [] {
    MatchOptions options;
    options.acceptDsink = true;
    return options;
}();

constexpr auto F16 = data_objects::DataType::HALF;
constexpr auto BF16 = data_objects::DataType::BFLOAT16;
constexpr auto F32 = data_objects::DataType::FLOAT;

SdpaBwdSpec withSink(const SdpaBwdSpec& spec = baseline(), data_objects::DataType dtype = F16)
{
    return spec.withEdit([dtype](SdpaBwdGraph& g) { addSink(g, dtype); });
}

SdpaBwdSpec withSinkAndDsink(const SdpaBwdSpec& spec = baseline(),
                             data_objects::DataType dtype = F16)
{
    return spec.withEdit([dtype](SdpaBwdGraph& g) {
        addSink(g, dtype);
        addDsink(g, dtype);
    });
}

TEST(TestFlydslSdpaBwdMatcher, RN1RngDumpDeclinesOnEveryEngine)
{
    const auto spec = baseline().withEdit(
        [](SdpaBwdGraph& g) { g.attributes.rngDumpUid = sdpa_bwd_uid::RNG_DUMP; });
    declined(spec, "rng_dump", "rng_dump_tensor_uid");
    declined(spec, "rng_dump", "rng_dump_tensor_uid", ACCEPT_DSINK);
    declined(spec, "rng_dump", "rng_dump_tensor_uid", flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS);
}

TEST(TestFlydslSdpaBwdMatcher, SK0DsinkDeclinesWithDefaultOptionsAndASinkAloneAccepts)
{
    // A sink without dSink is already in the caller's LSE: every engine serves it.
    const auto sinkOnly = accepted(withSink());
    ASSERT_TRUE(sinkOnly.has_value());
    EXPECT_EQ(sinkOnly->sinkUid, sdpa_bwd_uid::SINK);
    EXPECT_EQ(sinkOnly->dsinkUid, NO_UID);
    // A dSink needs the engine's sink twin.
    declined(withSinkAndDsink(), "sink", "no sink term");
    EXPECT_TRUE(accepted(withSinkAndDsink(), ACCEPT_DSINK));
}

TEST(TestFlydslSdpaBwdMatcher, SK1SK2ASinkAloneIsHeldToTheSinkRulesOnEveryEngine)
{
    declined(withSink(baseline(), BF16), "sink", "BFLOAT16");
    declined(withSink(baseline(), data_objects::DataType::FP8_E4M3), "sink", "neither FLOAT");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addSink(g, F16).alignment = 8; }),
             "sink",
             "declares alignment 8");
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addSink(g, F16).dims = {1, 4, 1, 1}; }),
             "sink",
             "are not [8] or [1,8,1,1]");
}

TEST(TestFlydslSdpaBwdMatcher, SK1SinkAcceptsInTheIoDtypeAndRecordsItsUids)
{
    for(const auto dtype : {F16, BF16})
    {
        SCOPED_TRACE(static_cast<int>(dtype));
        SdpaBwdSpec spec;
        spec.dtype = dtype;
        const auto sinkOnly = accepted(withSink(spec, dtype), ACCEPT_DSINK);
        ASSERT_TRUE(sinkOnly.has_value());
        EXPECT_EQ(sinkOnly->sinkUid, sdpa_bwd_uid::SINK);
        EXPECT_EQ(sinkOnly->sinkDtype, dtype);
        EXPECT_EQ(sinkOnly->dsinkUid, NO_UID);
        const auto both = accepted(withSinkAndDsink(spec, dtype), ACCEPT_DSINK);
        ASSERT_TRUE(both.has_value());
        EXPECT_EQ(both->sinkUid, sdpa_bwd_uid::SINK);
        EXPECT_EQ(both->dsinkUid, sdpa_bwd_uid::DSINK);
        EXPECT_EQ(both->sinkDtype, dtype);
    }
    const auto plain = accepted(baseline(), ACCEPT_DSINK);
    ASSERT_TRUE(plain.has_value());
    EXPECT_EQ(plain->sinkUid, NO_UID);
}

TEST(TestFlydslSdpaBwdMatcher, SK1FloatSinkWithDsinkAcceptsOnSixteenBitAndInvalidSinkDtypesDecline)
{
    for(const auto ioDtype : {F16, BF16})
    {
        SCOPED_TRACE(static_cast<int>(ioDtype));
        SdpaBwdSpec spec;
        spec.dtype = ioDtype;
        const auto problem = accepted(withSinkAndDsink(spec, F32), ACCEPT_DSINK);
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->sinkUid, sdpa_bwd_uid::SINK);
        EXPECT_EQ(problem->dsinkUid, sdpa_bwd_uid::DSINK);
        EXPECT_EQ(problem->sinkDtype, F32);
    }
    declined(withSink(baseline(), BF16), "sink", "neither FLOAT nor the I/O dtype", ACCEPT_DSINK);
    declined(withSinkAndDsink(baseline(), BF16),
             "sink",
             "neither FLOAT nor the I/O dtype",
             ACCEPT_DSINK);
    declined(withSinkAndDsink(baseline(), data_objects::DataType::FP8_E4M3),
             "sink",
             "neither FLOAT",
             ACCEPT_DSINK);
}

TEST(TestFlydslSdpaBwdMatcher, SK1AFloatSinkWithoutDsinkAcceptsOnEveryEngine)
{
    // No kernel reads a sink without a dSink, so its dtype only has to be one the frontend allows.
    for(const auto& options : {MatchOptions{}, ACCEPT_DSINK})
    {
        const auto problem = accepted(withSink(baseline(), F32), options);
        ASSERT_TRUE(problem.has_value());
        EXPECT_EQ(problem->sinkUid, sdpa_bwd_uid::SINK);
        EXPECT_EQ(problem->dsinkUid, NO_UID);
        EXPECT_EQ(problem->sinkDtype, F32);
    }
}

TEST(TestFlydslSdpaBwdMatcher, SK1FloatGraphAcceptsFloatSinkWithAndWithoutDsink)
{
    const auto both
        = accepted(withSinkAndDsink(fp32Spec(), F32), flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS);
    ASSERT_TRUE(both.has_value());
    EXPECT_EQ(both->sinkUid, sdpa_bwd_uid::SINK);
    EXPECT_EQ(both->dsinkUid, sdpa_bwd_uid::DSINK);
    EXPECT_EQ(both->sinkDtype, F32);
    EXPECT_TRUE(accepted(withSink(fp32Spec(), F32), flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS));
    EXPECT_TRUE(accepted(fp32Spec(), flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS));
    declined(withSinkAndDsink(fp32Spec(), F16),
             "sink",
             "neither FLOAT nor the I/O dtype",
             flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS);
}

TEST(TestFlydslSdpaBwdMatcher, SK2SinkMustBeADeviceTensorOfTheServedShapeStrideAndAlignment)
{
    const auto edit = [](const std::function<void(SdpaBwdTensor&)>& change) {
        return baseline().withEdit([change](SdpaBwdGraph& g) { change(addSink(g, F16)); });
    };
    declined(edit([](SdpaBwdTensor& t) { t.dims = {1, 4, 1, 1}; }),
             "sink",
             "are not [8] or [1,8,1,1]",
             ACCEPT_DSINK);
    declined(edit([](SdpaBwdTensor& t) { t.dims = {2, 8, 1, 1}; }),
             "sink",
             "are not [8] or [1,8,1,1]",
             ACCEPT_DSINK);
    declined(edit([](SdpaBwdTensor& t) { t.strides = {16, 2, 1, 1}; }),
             "sink",
             "head stride 2",
             ACCEPT_DSINK);
    declined(edit([](SdpaBwdTensor& t) { t.alignment = 8; }),
             "sink",
             "declares alignment 8",
             ACCEPT_DSINK);
    declined(
        edit([](SdpaBwdTensor& t) { t.isVirtual = true; }), "sink", "is virtual", ACCEPT_DSINK);
    declined(edit([](SdpaBwdTensor& t) { t.runtimePassByValue = true; }),
             "sink",
             "is pass-by-value",
             ACCEPT_DSINK);
    declined(edit([](SdpaBwdTensor& t) { t.raggedOffsetUid = 99; }),
             "sink",
             "ragged offset",
             ACCEPT_DSINK);
    // [Hq] is served as well as [1, Hq, 1, 1].
    EXPECT_TRUE(accepted(edit([](SdpaBwdTensor& t) {
                             t.dims = {8};
                             t.strides = {1};
                         }),
                         ACCEPT_DSINK));
}

TEST(TestFlydslSdpaBwdMatcher, SK2DsinkIsHeldToTheSinkTensorRules)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSink(g, F16);
        addDsink(g, F16).alignment = 4;
    }),
             "sink",
             "dSink (uid 30) declares alignment 4",
             ACCEPT_DSINK);
}

TEST(TestFlydslSdpaBwdMatcher, SK2SinkAndDsinkMultiplierWithoutAnOffsetTensorDeclines)
{
    for(const int64_t multiplier : {int64_t{0}, int64_t{8}, int64_t{-1}})
    {
        SCOPED_TRACE(multiplier);
        const std::string reason = "has ragged_offset_multiplier " + std::to_string(multiplier)
                                   + " but no ragged offset tensor";
        declined(baseline().withEdit([multiplier](SdpaBwdGraph& g) {
            addSink(g, F16).raggedOffsetMultiplier = multiplier;
        }),
                 "varlen",
                 reason);
        declined(baseline().withEdit([multiplier](SdpaBwdGraph& g) {
            addSink(g, F16).raggedOffsetMultiplier = multiplier;
            addDsink(g, F16);
        }),
                 "varlen",
                 reason,
                 ACCEPT_DSINK);
        declined(baseline().withEdit([multiplier](SdpaBwdGraph& g) {
            addSink(g, F16);
            addDsink(g, F16).raggedOffsetMultiplier = multiplier;
        }),
                 "varlen",
                 reason,
                 ACCEPT_DSINK);
    }
}

TEST(TestFlydslSdpaBwdMatcher, SK3DsinkMustHaveTheSinksDtype)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSink(g, F16);
        addDsink(g, BF16);
    }),
             "sink",
             "differs from the sink's",
             ACCEPT_DSINK);
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSink(g, F16);
        addDsink(g, F32);
    }),
             "sink",
             "differs from the sink's",
             ACCEPT_DSINK);
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSink(g, F32);
        addDsink(g, F16);
    }),
             "sink",
             "differs from the sink's",
             ACCEPT_DSINK);
}

TEST(TestFlydslSdpaBwdMatcher, SK3DsinkMustHaveTheSinksDims)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSink(g, F16);
        auto& dsink = addDsink(g, F16);
        dsink.dims = {8};
        dsink.strides = {1};
    }),
             "sink",
             "differ from the sink's",
             ACCEPT_DSINK);
}

TEST(TestFlydslSdpaBwdMatcher, SK4DsinkWithoutSinkDeclines)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) { addDsink(g, F16); }),
             "sink",
             "without a sink_token",
             ACCEPT_DSINK);
}

TEST(TestFlydslSdpaBwdMatcher, SK5DsinkWithValueHeadDimBetween192And224Accepts)
{
    const auto atDim = [](int64_t dim) {
        SdpaBwdSpec spec;
        spec.headDimQk = dim;
        spec.headDimV = dim;
        return spec;
    };
    EXPECT_TRUE(accepted(withSinkAndDsink(atDim(192)), ACCEPT_DSINK));
    EXPECT_TRUE(accepted(withSinkAndDsink(atDim(200)), ACCEPT_DSINK));
    EXPECT_TRUE(accepted(withSinkAndDsink(atDim(208)), ACCEPT_DSINK));
    EXPECT_TRUE(accepted(withSinkAndDsink(atDim(224)), ACCEPT_DSINK));
    EXPECT_TRUE(accepted(withSinkAndDsink(atDim(232)), ACCEPT_DSINK));
    EXPECT_TRUE(accepted(withSink(atDim(200)), ACCEPT_DSINK));
}

TEST(TestFlydslSdpaBwdMatcher, ST5DsinkAndRngDumpAreOutputsSoTheyCannotShareAUid)
{
    declined(baseline().withEdit([](SdpaBwdGraph& g) {
        addSink(g, F16);
        addDsink(g, F16);
        g.attributes.dsinkUid = sdpa_bwd_uid::SINK;
    }),
             "operand",
             "dSink (uid 29) shares its uid with sink",
             ACCEPT_DSINK);
    declined(
        baseline().withEdit([](SdpaBwdGraph& g) { g.attributes.rngDumpUid = sdpa_bwd_uid::Q; }),
        "operand",
        "rng_dump (uid 1) shares its uid with Q",
        ACCEPT_DSINK);
}

TEST(TestFlydslSdpaBwdMatcher, DE1DeterministicAlgorithmAcceptsOnEveryEngine)
{
    const auto spec = baseline().withEdit(
        [](SdpaBwdGraph& g) { g.attributes.isDeterministicAlgorithm = true; });
    EXPECT_TRUE(accepted(spec));
    EXPECT_TRUE(accepted(spec, flydsl_sdpa_bwd::SPLIT_MATCH_OPTIONS));
}

TEST(TestFlydslSdpaBwdMatcher, MT1MaxTotalSeqLenAcceptsAndIsIgnored)
{
    const auto spec = baseline().withEdit([](SdpaBwdGraph& g) {
        g.attributes.maxTotalSeqLenQ = 1024;
        g.attributes.maxTotalSeqLenKv = 2048;
    });
    const auto problem = accepted(spec);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(problem->seqLenQ, 16);
    EXPECT_EQ(problem->seqLenKv, 16);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
