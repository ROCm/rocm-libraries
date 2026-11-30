// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/attributes/SdpaAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/node/SdpaFwdNode.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace
{
// Helper: create a rank-4 tensor with given dims [batch, heads, seq, head_dim]
std::shared_ptr<TensorAttributes>
    makeTensor4D(int64_t batch, int64_t heads, int64_t seq, int64_t headDim)
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_dim({batch, heads, seq, headDim});
    return t;
}

SdpaAttributes makeMinimalAttrs(const std::shared_ptr<TensorAttributes>& q,
                                const std::shared_ptr<TensorAttributes>& k,
                                const std::shared_ptr<TensorAttributes>& v)
{
    SdpaAttributes attrs;
    attrs.set_q(q);
    attrs.set_k(k);
    attrs.set_v(v);
    attrs.set_o(std::make_shared<TensorAttributes>());
    return attrs;
}
} // namespace

TEST(TestSdpaFwdNode, PreValidateSucceedsMinimal)
{
    // batch=2, num_heads=8, seq_q=16, head_dim=64
    // num_kv_heads=8, seq_kv=32
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateChecksDiagonalBandBounds)
{
    // left_bound must be positive or -1 (unbounded); right_bound must be >= -1.
    const auto validate = [](std::optional<int64_t> left, std::optional<int64_t> right) {
        auto attrs = makeMinimalAttrs(
            makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
        if(left.has_value())
        {
            attrs.set_diagonal_band_left_bound(*left);
        }
        if(right.has_value())
        {
            attrs.set_diagonal_band_right_bound(*right);
        }
        const GraphAttributes graphAttrs;
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    EXPECT_EQ(validate(1, 0), error_code_t::OK);
    EXPECT_EQ(validate(-1, 0), error_code_t::OK);
    EXPECT_EQ(validate(std::nullopt, -1), error_code_t::OK);
    EXPECT_EQ(validate(0, 0), error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(-2, std::nullopt), error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(std::nullopt, -2), error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateRejectsBothDeprecatedCausalFlags)
{
    // causal_mask and causal_mask_bottom_right name different alignments; either alone is valid.
    const auto validate = [](bool causalMask, bool causalMaskBottomRight) {
        auto attrs = makeMinimalAttrs(
            makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
        attrs.causal_mask = causalMask;
        attrs.causal_mask_bottom_right = causalMaskBottomRight;
        const GraphAttributes graphAttrs;
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node();
    };
    EXPECT_EQ(validate(false, false).code, error_code_t::OK);
    EXPECT_EQ(validate(true, false).code, error_code_t::OK);
    EXPECT_EQ(validate(false, true).code, error_code_t::OK);

    const auto err = validate(true, true);
    EXPECT_EQ(err.code, error_code_t::GRAPH_NOT_SUPPORTED);
    EXPECT_NE(err.err_msg.find("causal_mask_bottom_right"), std::string::npos) << err.err_msg;
    EXPECT_NE(err.err_msg.find("diagonal_alignment"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSetterCallsForBothCausalMasksStayValid)
{
    // The setters write diagonal_alignment and right_bound, not the deprecated members, so
    // calling both leaves the later alignment in effect and the node valid.
    auto attrs = makeMinimalAttrs(
        makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
    attrs.set_causal_mask(true).set_causal_mask_bottom_right(true);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
    EXPECT_EQ(node.attributes.diagonal_alignment, DiagonalAlignment::BOTTOM_RIGHT);
    ASSERT_TRUE(node.attributes.right_bound.has_value());
    EXPECT_EQ(node.attributes.right_bound.value(), 0);
}

TEST(TestSdpaFwdNode, PreValidateSucceedsGQA)
{
    // num_heads=8, num_kv_heads=2 — 8 % 2 == 0, GQA valid
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 2, 32, 64);
    const auto v = makeTensor4D(2, 2, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsMQA)
{
    // MQA: num_kv_heads=1
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 1, 32, 64);
    const auto v = makeTensor4D(2, 1, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsGQADifferentKVHeads)
{
    // Q=32 heads, K=8, V=4 — independent GQA broadcast
    const auto q = makeTensor4D(2, 32, 128, 64);
    const auto k = makeTensor4D(2, 8, 128, 64);
    const auto v = makeTensor4D(2, 4, 128, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsInvalidGQAVHeads)
{
    // Q=8 heads, K=2 (valid), V=3 (8%3!=0)
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 2, 32, 64);
    const auto v = makeTensor4D(2, 3, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsZeroKvHeads)
{
    // K has 0 heads — should fail positivity check before divisibility
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 0, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsZeroVHeads)
{
    // V has 0 heads — should fail positivity check
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 0, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsInvalidGQAKHeads)
{
    // Q=8 heads, K=3 (8%3!=0), V=4 (8%4==0) — K invalid, V valid
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 3, 32, 64);
    const auto v = makeTensor4D(2, 4, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsMissingQ)
{
    SdpaAttributes attrs;
    attrs.set_k(makeTensor4D(2, 8, 32, 64));
    attrs.set_v(makeTensor4D(2, 8, 32, 64));
    attrs.set_o(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaFwdNode, PreValidateFailsMissingK)
{
    SdpaAttributes attrs;
    attrs.set_q(makeTensor4D(2, 8, 16, 64));
    attrs.set_v(makeTensor4D(2, 8, 32, 64));
    attrs.set_o(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaFwdNode, PreValidateFailsMissingV)
{
    SdpaAttributes attrs;
    attrs.set_q(makeTensor4D(2, 8, 16, 64));
    attrs.set_k(makeTensor4D(2, 8, 32, 64));
    attrs.set_o(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaFwdNode, PreValidateFailsRankLessThan4)
{
    // Q is rank-3, should fail
    const auto q = std::make_shared<TensorAttributes>();
    q->set_dim({2, 8, 64}); // rank-3
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsRankGreaterThan4)
{
    // Q is rank-5, should fail
    const auto q = std::make_shared<TensorAttributes>();
    q->set_dim({1, 2, 8, 16, 64}); // rank-5
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateSucceedsDifferentHeadDimV)
{
    // V head_dim=32 differs from Q/K head_dim=64 — valid, headDimV is independent
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 32);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsHeadDimMismatch)
{
    // K head_dim=32, Q head_dim=64 — mismatch
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 32);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsOutputShapeMismatch)
{
    // O shape [2, 8, 16, 99] but headDimV=64 — mismatch
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaAttributes attrs;
    attrs.set_q(q);
    attrs.set_k(k);
    attrs.set_v(v);
    const auto o = makeTensor4D(2, 8, 16, 99); // wrong head_dim
    attrs.set_o(o);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateSucceedsCorrectOutputShape)
{
    // O shape matches [batch, num_heads, seq_q, headDimV]
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 32); // headDimV=32

    SdpaAttributes attrs;
    attrs.set_q(q);
    attrs.set_k(k);
    attrs.set_v(v);
    const auto o = makeTensor4D(2, 8, 16, 32); // correct: matches headDimV
    attrs.set_o(o);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsSeqKvMismatch)
{
    // K seq_kv=32, V seq_kv=16 — mismatch
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 16, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsInvalidGQA)
{
    // num_heads=8, num_kv_heads=3 — 8 % 3 != 0
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 3, 32, 64);
    const auto v = makeTensor4D(2, 3, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateSucceedsWithAttnMask)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    // Valid mask: [2, 8, 16, 32] — exact match
    const auto mask = std::make_shared<TensorAttributes>();
    mask->set_dim({2, 8, 16, 32});
    attrs.set_bias(mask);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsWithBroadcastAttnMask)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    // Broadcast mask: last two dims are 1
    const auto mask = std::make_shared<TensorAttributes>();
    mask->set_dim({1, 1});
    attrs.set_bias(mask);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsAttnMaskRankTooLarge)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    // Rank-5 mask is invalid
    const auto mask = std::make_shared<TensorAttributes>();
    mask->set_dim({1, 2, 8, 16, 32});
    attrs.set_bias(mask);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

// ATTN_MASK leading dims, right-aligned to the score [B, H_q, S_q, S_kv], broadcast: batch is
// B or 1, heads is H_q or 1.
namespace
{
Error preValidateWithAttnMask(const std::vector<int64_t>& maskDims)
{
    auto attrs = makeMinimalAttrs(
        makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
    const auto mask = std::make_shared<TensorAttributes>();
    mask->set_dim(maskDims);
    attrs.set_bias(mask);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    return node.pre_validate_node();
}
} // namespace

TEST(TestSdpaFwdNode, PreValidateFailsAttnMaskBatchDimMismatch)
{
    const auto err = preValidateWithAttnMask({3, 8, 16, 32});
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
    EXPECT_NE(err.err_msg.find("batch"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsAttnMaskHeadsDimMismatch)
{
    for(const auto& maskDims :
        {std::vector<int64_t>{2, 4, 16, 32}, std::vector<int64_t>{4, 16, 32}})
    {
        const auto err = preValidateWithAttnMask(maskDims);
        EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
        EXPECT_NE(err.err_msg.find("num_heads"), std::string::npos) << err.err_msg;
    }
}

TEST(TestSdpaFwdNode, PreValidateSucceedsAttnMaskBroadcastLeadingDims)
{
    for(const auto& maskDims : {std::vector<int64_t>{1, 1, 16, 32},
                                std::vector<int64_t>{2, 1, 16, 32},
                                std::vector<int64_t>{1, 8, 16, 32},
                                std::vector<int64_t>{8, 16, 32},
                                std::vector<int64_t>{1, 16, 32},
                                std::vector<int64_t>{16, 32}})
    {
        const auto err = preValidateWithAttnMask(maskDims);
        EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
    }
}

// A positive dropout_probability needs the seed and offset tensors its Philox mask is drawn
// from; probability 0 and a custom dropout mask with its scale need neither. A custom mask
// with any dropout_probability is rejected.
namespace
{
SdpaAttributes makeDropoutAttrs()
{
    return makeMinimalAttrs(
        makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
}

// A Philox seed or offset that passes its own rule (INT64, one element), so these tests
// reach the dropout rule rather than the seed and offset type check.
std::shared_ptr<TensorAttributes> makePhiloxScalar()
{
    auto t = makeTensor4D(1, 1, 1, 1);
    t->set_data_type(DataType::INT64);
    return t;
}

Error preValidateDropout(SdpaAttributes attrs)
{
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    return node.pre_validate_node();
}
} // namespace

TEST(TestSdpaFwdNode, PreValidateFailsDropoutWithoutSeedAndOffset)
{
    auto attrs = makeDropoutAttrs();
    attrs.set_dropout_probability(0.1f);

    const auto err = preValidateDropout(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET) << err.err_msg;
    EXPECT_NE(err.err_msg.find("seed and offset"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsDropoutWithoutOffset)
{
    auto attrs = makeDropoutAttrs();
    attrs.set_dropout_probability(0.1f);
    attrs.set_seed(makePhiloxScalar());

    const auto err = preValidateDropout(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET) << err.err_msg;
}

// Fails if the `!attributes.get_seed()` term of the dropout rule is removed.
TEST(TestSdpaFwdNode, PreValidateFailsDropoutWithoutSeed)
{
    auto attrs = makeDropoutAttrs();
    attrs.set_dropout_probability(0.1f);
    attrs.set_offset(makePhiloxScalar());

    const auto err = preValidateDropout(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET) << err.err_msg;
    EXPECT_NE(err.err_msg.find("seed and offset"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsDropoutWithSeedAndOffset)
{
    auto attrs = makeDropoutAttrs();
    attrs.set_dropout(0.1f, makePhiloxScalar(), makePhiloxScalar());

    const auto err = preValidateDropout(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsZeroDropoutWithoutSeed)
{
    auto attrs = makeDropoutAttrs();
    attrs.set_dropout_probability(0.0f);

    const auto err = preValidateDropout(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsCustomDropoutMaskWithoutSeed)
{
    auto attrs = makeDropoutAttrs();
    attrs.set_dropout(makeTensor4D(2, 8, 16, 32), makeTensor4D(1, 1, 1, 1));

    const auto err = preValidateDropout(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsDropoutProbabilityWithCustomMask)
{
    auto attrs = makeDropoutAttrs();
    attrs.set_dropout_probability(0.1f);
    attrs.set_dropout(makeTensor4D(2, 8, 16, 32), makeTensor4D(1, 1, 1, 1));

    const auto err = preValidateDropout(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET) << err.err_msg;
    EXPECT_NE(err.err_msg.find("custom dropout mask and dropout_probability"), std::string::npos)
        << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsAttnScaleTensorAndValueBothSet)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    // Rule 6: attn_scale tensor and attn_scale_value are mutually exclusive.
    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_dim({1}).set_is_pass_by_value(true);
    attrs.set_attn_scale(scale);
    attrs.attn_scale_value = 1.0f;

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, InferPropertiesSetsOutputShape)
{
    // headDimV=64, so O shape should be [2, 8, 16, 64]
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const auto o = attrs.get_o();

    const GraphAttributes graphAttrs;
    SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto dims = o->get_dim();
    ASSERT_EQ(dims.size(), 4u);
    EXPECT_EQ(dims[0], 2);
    EXPECT_EQ(dims[1], 8);
    EXPECT_EQ(dims[2], 16);
    EXPECT_EQ(dims[3], 64); // headDimV
}

TEST(TestSdpaFwdNode, InferPropertiesSetsOutputShapeDifferentHeadDimV)
{
    // headDimV=32 (different from headDimQK=64), O shape should be [2, 8, 16, 32]
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 32); // headDimV=32
    auto attrs = makeMinimalAttrs(q, k, v);
    const auto o = attrs.get_o();

    const GraphAttributes graphAttrs;
    SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto dims = o->get_dim();
    ASSERT_EQ(dims.size(), 4u);
    EXPECT_EQ(dims[0], 2);
    EXPECT_EQ(dims[1], 8);
    EXPECT_EQ(dims[2], 16);
    EXPECT_EQ(dims[3], 32); // headDimV, not headDimQK
}

TEST(TestSdpaFwdNode, InferPropertiesSetsStatsShape)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const auto stats = std::make_shared<TensorAttributes>();
    attrs.set_stats(stats);

    const GraphAttributes graphAttrs;
    SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    // Stats shape: [batch, num_heads, seq_q, 1]
    auto dims = stats->get_dim();
    ASSERT_EQ(dims.size(), 4u);
    EXPECT_EQ(dims[0], 2);
    EXPECT_EQ(dims[1], 8);
    EXPECT_EQ(dims[2], 16);
    EXPECT_EQ(dims[3], 1);

    // Stats strides should be set
    EXPECT_FALSE(stats->get_stride().empty());
}

TEST(TestSdpaFwdNode, InferPropertiesSetsOutputStrides)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const auto o = attrs.get_o();

    const GraphAttributes graphAttrs;
    SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto strides = o->get_stride();
    ASSERT_EQ(strides.size(), 4u);
    // Row-major strides for [2, 8, 16, 64]: [8*16*64, 16*64, 64, 1]
    EXPECT_EQ(strides[3], 1);
    EXPECT_EQ(strides[2], 64);
    EXPECT_EQ(strides[1], 16 * 64);
    EXPECT_EQ(strides[0], 8 * 16 * 64);
}

TEST(TestSdpaFwdNode, InferPropertiesPreservesExplicitOutputShape)
{
    // If O dims are already set, they should not be overwritten
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaAttributes attrs;
    attrs.set_q(q);
    attrs.set_k(k);
    attrs.set_v(v);

    const auto o = std::make_shared<TensorAttributes>();
    o->set_dim({2, 8, 16, 64});
    o->set_stride({8192, 1024, 64, 1});
    attrs.set_o(o);

    const GraphAttributes graphAttrs;
    SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    // Dims should remain unchanged
    EXPECT_EQ(o->get_dim(), (std::vector<int64_t>{2, 8, 16, 64}));
    // Strides should remain unchanged (they were already set)
    EXPECT_EQ(o->get_stride(), (std::vector<int64_t>{8192, 1024, 64, 1}));
}

TEST(TestSdpaFwdNode, PreValidateFailsBatchMismatchQK)
{
    // K batch=4 differs from Q batch=2
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(4, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsBatchMismatchQV)
{
    // V batch=4 differs from Q batch=2
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(4, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

// Paged K/V (cuDNN layout): containers [num_blocks, H, block_size, D] with page tables
// [B, 1, table_size, 1]. The container's leading dim is a block count and dim 2 a block size,
// so neither is compared with Q's batch or between K and V. The node applies cuDNN's paged rules
// (INT32 tables of width ceil(max_seq_len_kv / block_size), both seq_len tensors); whether an
// engine supports paging is the engine's decision.
namespace
{
std::shared_ptr<TensorAttributes> makePageTable(int64_t batch, int64_t tableSize)
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_dim({batch, 1, tableSize, 1}).set_data_type(DataType::INT32);
    return t;
}

std::shared_ptr<TensorAttributes> makeSeqLen(int64_t batch)
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_dim({batch, 1, 1, 1}).set_data_type(DataType::INT32);
    return t;
}

// The minimal attributes plus the seq_len tensors that paging needs.
SdpaAttributes makePaddedAttrs(const std::shared_ptr<TensorAttributes>& q,
                               const std::shared_ptr<TensorAttributes>& k,
                               const std::shared_ptr<TensorAttributes>& v)
{
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_seq_len_q(makeSeqLen(q->get_dim()[0]));
    attrs.set_seq_len_kv(makeSeqLen(q->get_dim()[0]));
    return attrs;
}
} // namespace

TEST(TestSdpaFwdNode, PreValidateSucceedsPagedKvWithBlockCountUnlikeBatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(37, 2, 16, 64); // 37 blocks of 16 keys
    const auto v = makeTensor4D(37, 2, 16, 64);
    auto attrs = makePaddedAttrs(q, k, v);
    attrs.set_paged_attention_k_table(makePageTable(2, 8));
    attrs.set_paged_attention_v_table(makePageTable(2, 8));
    attrs.set_paged_attention_max_seq_len_kv(128); // ceil(128 / 16) = 8 table entries

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsPagedKWithDenseV)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(9, 2, 4, 64); // paged container, block size 4
    const auto v = makeTensor4D(2, 2, 32, 64); // dense V, 32 keys
    auto attrs = makePaddedAttrs(q, k, v);
    attrs.set_paged_attention_k_table(makePageTable(2, 8));

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsPagedDenseSideBatchMismatch)
{
    // K is paged, but the dense V still has to carry Q's batch.
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(9, 2, 4, 64);
    const auto v = makeTensor4D(3, 2, 32, 64);
    auto attrs = makePaddedAttrs(q, k, v);
    attrs.set_paged_attention_k_table(makePageTable(2, 8));

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    EXPECT_EQ(node.pre_validate_node().code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidateFailsPageTableBatchMismatch)
{
    // Every batch needs a page-table row.
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(9, 2, 4, 64);
    const auto v = makeTensor4D(9, 2, 4, 64);
    auto attrs = makePaddedAttrs(q, k, v);
    attrs.set_paged_attention_k_table(makePageTable(2, 8));
    attrs.set_paged_attention_v_table(makePageTable(3, 8));

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    EXPECT_EQ(node.pre_validate_node().code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaFwdNode, PreValidatePagedBiasMustMatchMaxSeqLenKv)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(9, 2, 4, 64);
    const auto v = makeTensor4D(9, 2, 4, 64);
    for(const auto& [biasKv, maxSeqLenKv, ok] :
        {std::tuple{int64_t{30}, std::optional<int32_t>{30}, true},
         std::tuple{int64_t{31}, std::optional<int32_t>{30}, false},
         std::tuple{int64_t{1}, std::optional<int32_t>{30}, true},
         // Without max_seq_len_kv the key length is not known to the node: the engine checks.
         std::tuple{int64_t{31}, std::optional<int32_t>{}, true}})
    {
        auto attrs = makePaddedAttrs(q, k, v);
        attrs.set_paged_attention_k_table(makePageTable(2, 8));
        attrs.set_paged_attention_v_table(makePageTable(2, 8));
        if(maxSeqLenKv.has_value())
        {
            attrs.set_paged_attention_max_seq_len_kv(maxSeqLenKv.value());
        }
        attrs.set_bias(makeTensor4D(2, 8, 16, biasKv));

        const GraphAttributes graphAttrs;
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        EXPECT_EQ(node.pre_validate_node().code == error_code_t::OK, ok)
            << "bias last dim " << biasKv;
    }
}

// cuDNN's paged rules, one field at a time from an accepted graph: INT32 [B, 1, M, 1] tables
// (packed or not, as cuDNN 9.10.2+ accepts both) with M > 0, M == ceil(max_seq_len_kv / block_size) when max_seq_len_kv is given, a
// positive block size, both seq_len tensors, and no max_seq_len_kv without paging.
TEST(TestSdpaFwdNode, PreValidatePagedRulesFollowCudnn)
{
    auto q = makeTensor4D(2, 8, 16, 64);
    auto k = makeTensor4D(9, 2, 4, 64); // block size 4
    auto v = makeTensor4D(9, 2, 4, 64);
    const auto validate = [](SdpaAttributes attrs) {
        const GraphAttributes graphAttrs;
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    const auto paged = [&](int64_t tableSize, std::optional<int32_t> maxSeqLenKv) {
        auto attrs = makePaddedAttrs(q, k, v);
        attrs.set_paged_attention_k_table(makePageTable(2, tableSize));
        attrs.set_paged_attention_v_table(makePageTable(2, tableSize));
        if(maxSeqLenKv.has_value())
        {
            attrs.set_paged_attention_max_seq_len_kv(maxSeqLenKv.value());
        }
        return attrs;
    };

    EXPECT_EQ(validate(paged(8, 30)), error_code_t::OK);
    EXPECT_EQ(validate(paged(8, std::nullopt)), error_code_t::OK) << "the engine infers the extent";
    EXPECT_EQ(validate(paged(9, 30)), error_code_t::INVALID_VALUE) << "table wider than ceil(30/4)";
    EXPECT_EQ(validate(paged(7, 30)), error_code_t::INVALID_VALUE) << "table narrower";
    EXPECT_EQ(validate(paged(8, 0)), error_code_t::INVALID_VALUE) << "non-positive extent";

    auto floatTable = paged(8, 30);
    const auto floatK = makePageTable(2, 8);
    floatK->set_data_type(DataType::FLOAT);
    floatTable.set_paged_attention_k_table(floatK);
    EXPECT_EQ(validate(floatTable), error_code_t::INVALID_VALUE) << "INT32 tables";

    auto rank3Table = paged(8, 30);
    const auto rank3 = std::make_shared<TensorAttributes>();
    rank3->set_dim({2, 1, 8}).set_data_type(DataType::INT32);
    rank3Table.set_paged_attention_v_table(rank3);
    EXPECT_EQ(validate(rank3Table), error_code_t::INVALID_VALUE) << "rank-4 tables";

    for(const auto& dims : {std::vector<int64_t>{2, 2, 8, 1}, std::vector<int64_t>{2, 1, 8, 2}})
    {
        auto wideTable = paged(8, 30);
        const auto table = std::make_shared<TensorAttributes>();
        table->set_dim(dims).set_data_type(DataType::INT32);
        wideTable.set_paged_attention_k_table(table);
        EXPECT_EQ(validate(wideTable), error_code_t::INVALID_VALUE)
            << "tables are [B, 1, M, 1], got dims " << dims[1] << ", " << dims[3];
    }
    EXPECT_EQ(validate(paged(0, std::nullopt)), error_code_t::INVALID_VALUE)
        << "at least one table entry";

    auto packedTable = paged(8, 30);
    const auto packedK = makePageTable(2, 8);
    packedK->set_ragged_offset(makeSeqLen(3));
    packedTable.set_paged_attention_k_table(packedK);
    EXPECT_EQ(validate(packedTable), error_code_t::OK)
        << "a packed table is accepted, as cuDNN 9.10.2+ does; an engine that cannot read it "
           "declines";

    auto zeroBlocks = makePaddedAttrs(q, makeTensor4D(9, 2, 0, 64), v);
    zeroBlocks.set_paged_attention_k_table(makePageTable(2, 8));
    zeroBlocks.set_paged_attention_v_table(makePageTable(2, 8));
    EXPECT_EQ(validate(zeroBlocks), error_code_t::INVALID_VALUE) << "positive block size";

    auto noSeqLens = paged(8, 30);
    noSeqLens.set_seq_len_q(nullptr);
    EXPECT_EQ(validate(noSeqLens), error_code_t::ATTRIBUTE_NOT_SET) << "paging needs padding";
    auto noSeqLenKv = paged(8, 30);
    noSeqLenKv.set_seq_len_kv(nullptr);
    EXPECT_EQ(validate(noSeqLenKv), error_code_t::ATTRIBUTE_NOT_SET) << "paging needs seq_len_kv";

    auto unpaged = makeMinimalAttrs(q, makeTensor4D(2, 2, 32, 64), makeTensor4D(2, 2, 32, 64));
    unpaged.set_paged_attention_max_seq_len_kv(32);
    EXPECT_EQ(validate(unpaged), error_code_t::INVALID_VALUE) << "max_seq_len_kv needs paging";
}

// cuDNN's seq_len_q / seq_len_kv: INT32 [B, 1, 1, 1].
TEST(TestSdpaFwdNode, PreValidateSeqLenShapeAndType)
{
    auto q = makeTensor4D(2, 8, 16, 64);
    auto k = makeTensor4D(2, 8, 32, 64);
    auto v = makeTensor4D(2, 8, 32, 64);
    const auto validate = [&](const std::shared_ptr<TensorAttributes>& seqLenQ,
                              const std::shared_ptr<TensorAttributes>& seqLenKv) {
        auto attrs = makePaddedAttrs(q, k, v);
        attrs.set_seq_len_q(seqLenQ);
        attrs.set_seq_len_kv(seqLenKv);
        const GraphAttributes graphAttrs;
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    const auto withDims = [](const std::vector<int64_t>& dims) {
        auto t = std::make_shared<TensorAttributes>();
        t->set_dim(dims).set_data_type(DataType::INT32);
        return t;
    };
    const auto valid = makeSeqLen(2);
    EXPECT_EQ(validate(valid, valid), error_code_t::OK);

    // Each invalid tensor is rejected as seq_len_q and as seq_len_kv.
    const auto int64Len = makeSeqLen(2);
    int64Len->set_data_type(DataType::INT64);
    for(const auto& [invalid, rule] : {std::pair{makeSeqLen(3), "batch"},
                                       std::pair{withDims({2}), "rank"},
                                       std::pair{withDims({2, 2, 1, 1}), "dim 1"},
                                       std::pair{withDims({2, 1, 2, 1}), "dim 2"},
                                       std::pair{withDims({2, 1, 1, 2}), "dim 3"},
                                       std::pair{int64Len, "INT32"}})
    {
        EXPECT_EQ(validate(invalid, valid), error_code_t::INVALID_VALUE) << "seq_len_q " << rule;
        EXPECT_EQ(validate(valid, invalid), error_code_t::INVALID_VALUE) << "seq_len_kv " << rule;
    }
}

// Sink: [1, H_q, 1, 1], FLOAT (cuDNN), or BFLOAT16/HALF equal to Q's data type set on the sink itself; an untyped sink
// takes the io type and must then be FLOAT.
TEST(TestSdpaFwdNode, PreValidateSinkShapeAndType)
{
    auto q = makeTensor4D(2, 8, 16, 64);
    auto k = makeTensor4D(2, 2, 32, 64);
    auto v = makeTensor4D(2, 2, 32, 64);
    const auto validate = [&](const std::vector<int64_t>& dims, DataType type, DataType io) {
        auto attrs = makeMinimalAttrs(q, k, v);
        const auto sink = std::make_shared<TensorAttributes>();
        sink->set_dim(dims).set_data_type(type);
        attrs.set_sink_token(sink);
        GraphAttributes graphAttrs;
        graphAttrs.set_io_data_type(io);
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    EXPECT_EQ(validate({1, 8, 1, 1}, DataType::FLOAT, DataType::HALF), error_code_t::OK);
    EXPECT_EQ(validate({1, 2, 1, 1}, DataType::FLOAT, DataType::HALF), error_code_t::INVALID_VALUE)
        << "one logit per query head";
    for(const auto& dims : {std::vector<int64_t>{2, 8, 1, 1},
                            std::vector<int64_t>{1, 8, 2, 1},
                            std::vector<int64_t>{1, 8, 1, 2},
                            std::vector<int64_t>{1, 8, 1, 1, 1},
                            std::vector<int64_t>{1, 8, 1}})
    {
        EXPECT_EQ(validate(dims, DataType::FLOAT, DataType::HALF), error_code_t::INVALID_VALUE)
            << "dims other than H_q are 1, rank 4, got rank " << dims.size();
    }
    EXPECT_EQ(validate({8}, DataType::FLOAT, DataType::HALF), error_code_t::INVALID_VALUE)
        << "rank 4";
    EXPECT_EQ(validate({1, 8, 1, 1}, DataType::HALF, DataType::HALF), error_code_t::OK)
        << "the io dtype is accepted";
    EXPECT_EQ(validate({1, 8, 1, 1}, DataType::BFLOAT16, DataType::HALF),
              error_code_t::INVALID_VALUE)
        << "neither FLOAT nor the io dtype";
    EXPECT_EQ(validate({1, 8, 1, 1}, DataType::INT32, DataType::HALF), error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate({1, 8, 1, 1}, DataType::NOT_SET, DataType::BFLOAT16),
              error_code_t::INVALID_VALUE)
        << "an untyped sink takes the io type, which must be FLOAT";
    EXPECT_EQ(validate({1, 8, 1, 1}, DataType::NOT_SET, DataType::FLOAT), error_code_t::OK);
}

// The non-FLOAT sink type is compared with Q's effective type, not the graph io type.
TEST(TestSdpaFwdNode, PreValidateSinkDataTypeReferentIsQ)
{
    const auto validate = [](DataType qType, DataType sinkType, DataType io) {
        const auto q = makeTensor4D(2, 8, 16, 64);
        q->set_data_type(qType);
        auto attrs = makeMinimalAttrs(q, makeTensor4D(2, 2, 32, 64), makeTensor4D(2, 2, 32, 64));
        const auto sink = std::make_shared<TensorAttributes>();
        sink->set_dim({1, 8, 1, 1}).set_data_type(sinkType);
        attrs.set_sink_token(sink);
        GraphAttributes graphAttrs;
        graphAttrs.set_io_data_type(io);
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    EXPECT_EQ(validate(DataType::BFLOAT16, DataType::BFLOAT16, DataType::HALF), error_code_t::OK)
        << "Q's explicit type, io type differs";
    EXPECT_EQ(validate(DataType::BFLOAT16, DataType::BFLOAT16, DataType::NOT_SET), error_code_t::OK)
        << "Q's explicit type, io type unset";
    EXPECT_EQ(validate(DataType::BFLOAT16, DataType::HALF, DataType::HALF),
              error_code_t::INVALID_VALUE)
        << "equal to the io type but not to Q's explicit type";
    EXPECT_EQ(validate(DataType::NOT_SET, DataType::NOT_SET, DataType::NOT_SET),
              error_code_t::INVALID_VALUE)
        << "sink and Q both unset: nothing to compare against";
    EXPECT_EQ(validate(DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::FP8_E4M3),
              error_code_t::INVALID_VALUE)
        << "Q's type is only an option for BFLOAT16 and HALF";
    EXPECT_EQ(validate(DataType::FP8_E4M3, DataType::FLOAT, DataType::FP8_E4M3), error_code_t::OK)
        << "a FLOAT sink serves an FP8 graph";
}

// A sink type supplied by fill_from_context counts as untyped; set on the sink afterwards, the
// same type is accepted.
TEST(TestSdpaFwdNode, PreValidateSinkTypeFilledFromTheGraphIsUntyped)
{
    GraphAttributes graphAttrs;
    graphAttrs.set_io_data_type(DataType::HALF);
    const auto validate = [&](const std::shared_ptr<TensorAttributes>& sink) {
        auto attrs = makeMinimalAttrs(
            makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 2, 32, 64), makeTensor4D(2, 2, 32, 64));
        attrs.set_sink_token(sink);
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    const auto sink = std::make_shared<TensorAttributes>();
    sink->set_dim({1, 8, 1, 1});
    sink->fill_from_context(graphAttrs);
    ASSERT_EQ(sink->get_data_type(), DataType::HALF);
    EXPECT_EQ(validate(sink), error_code_t::INVALID_VALUE) << "HALF came from the graph";
    sink->set_data_type(DataType::HALF);
    EXPECT_EQ(validate(sink), error_code_t::OK) << "HALF set on the sink";
}

// Philox seed / offset: INT32 or INT64, exactly one element (same rule as SdpaBwdNode).
TEST(TestSdpaFwdNode, PreValidateSeedOffsetShapeAndType)
{
    const auto validate = [](const std::shared_ptr<TensorAttributes>& seed,
                             const std::shared_ptr<TensorAttributes>& offset) {
        auto attrs = makeMinimalAttrs(
            makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
        attrs.set_dropout(0.1f, seed, offset);
        GraphAttributes graphAttrs;
        graphAttrs.set_io_data_type(DataType::HALF);
        const SdpaFwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    const auto typed = [](const std::vector<int64_t>& dims, DataType type) {
        auto t = std::make_shared<TensorAttributes>();
        t->set_dim(dims).set_data_type(type);
        return t;
    };
    const auto hostSeed = std::make_shared<TensorAttributes>();
    hostSeed->set_value(int32_t{42});
    const auto hostOffset = std::make_shared<TensorAttributes>();
    hostOffset->set_value(int32_t{0});
    EXPECT_EQ(validate(hostSeed, hostOffset), error_code_t::OK);
    EXPECT_EQ(validate(typed({1, 1, 1, 1}, DataType::INT64), typed({1, 1, 1, 1}, DataType::INT64)),
              error_code_t::OK);
    EXPECT_EQ(validate(typed({1}, DataType::INT64), typed({1}, DataType::INT32)), error_code_t::OK);
    EXPECT_EQ(validate(typed({1}, DataType::FLOAT), typed({1}, DataType::INT64)),
              error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(typed({1}, DataType::NOT_SET), typed({1}, DataType::INT64)),
              error_code_t::INVALID_VALUE)
        << "an unset dtype becomes the io type";
    EXPECT_EQ(validate(typed({2}, DataType::INT64), typed({1}, DataType::INT64)),
              error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(typed({1}, DataType::INT64), typed({1}, DataType::HALF)),
              error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(typed({1, 1, 1, 1, 1}, DataType::INT64), typed({1}, DataType::INT64)),
              error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(typed({}, DataType::INT64), typed({1}, DataType::INT64)),
              error_code_t::INVALID_VALUE)
        << "empty seed dims";
    EXPECT_EQ(validate(typed({1}, DataType::INT64), typed({}, DataType::INT64)),
              error_code_t::INVALID_VALUE)
        << "empty offset dims";
}

// Through Graph::validate(): an untyped input takes the graph's io type before nodes are checked,
// so a sink without an explicit FLOAT dtype in a HALF graph is rejected (cuDNN behaves the same
// way); with FLOAT set, the same graph validates.
TEST(TestSdpaFwdNode, GraphValidateRejectsUntypedSinkInAHalfGraph)
{
#ifndef HIPDNN_ENABLE_SDPA
    GTEST_SKIP() << "Skipping test, hipDNN built without SDPA enabled";
#else
    for(const bool setFloat : {false, true})
    {
        Graph graph;
        graph.set_io_data_type(DataType::HALF)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);

        const auto makeInput = [](int64_t uid, const std::vector<int64_t>& dims) {
            auto t = std::make_shared<TensorAttributes>();
            t->set_uid(uid).set_dim(dims).set_stride(
                hipdnn_data_sdk::utilities::generateStrides(dims));
            return t;
        };
        const auto sink = makeInput(4, {1, 8, 1, 1});
        if(setFloat)
        {
            sink->set_data_type(DataType::FLOAT);
        }

        SdpaAttributes attrs;
        attrs.set_sink_token(sink);
        auto [o, stats] = graph.sdpa(makeInput(1, {2, 8, 16, 64}),
                                     makeInput(2, {2, 8, 32, 64}),
                                     makeInput(3, {2, 8, 32, 64}),
                                     attrs);
        o->set_uid(5).set_output(true);

        const auto err = graph.validate();
        if(setFloat)
        {
            EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
        }
        else
        {
            EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
            EXPECT_NE(err.err_msg.find("sink_token must have FLOAT data type"), std::string::npos)
                << err.err_msg;
        }
    }
#endif // HIPDNN_ENABLE_SDPA
}

// Through Graph::validate(): a sink typed HALF on the tensor itself in a HALF graph is Q's data
// type set explicitly, so it validates (hipDNN extension, KNOWN_DIVERGENCES.md).
TEST(TestSdpaFwdNode, GraphValidateAcceptsASinkTypedInQsDataType)
{
    Graph graph;
    graph.set_io_data_type(DataType::HALF)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto makeInput = [](int64_t uid, const std::vector<int64_t>& dims) {
        auto t = std::make_shared<TensorAttributes>();
        t->set_uid(uid).set_dim(dims).set_stride(hipdnn_data_sdk::utilities::generateStrides(dims));
        return t;
    };
    const auto sink = makeInput(4, {1, 8, 1, 1});
    sink->set_data_type(DataType::HALF);
    SdpaAttributes attrs;
    attrs.set_sink_token(sink);
    auto [o, stats] = graph.sdpa(makeInput(1, {2, 8, 16, 64}),
                                 makeInput(2, {2, 8, 32, 64}),
                                 makeInput(3, {2, 8, 32, 64}),
                                 attrs);
    o->set_uid(5).set_output(true);
    const auto err = graph.validate();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, GetNodeTypeReturnsSdpaFwd)
{
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(SdpaAttributes{}, graphAttrs);
    EXPECT_EQ(node.getNodeType(), NodeType::SDPA_FWD);
}

//==============================================================================
// Fail-loudly drain of unsupported cuDNN-compat setters
//==============================================================================

TEST(TestSdpaFwdNode, PreValidateFailsUnsupportedScoreMod)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_score_mod([](int) { return 0; });

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("score modifier"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateDrainRunsBeforeShapeChecks)
{
    // Q is rank-3 (shape-invalid) AND an unsupported setter is present. The drain
    // must run first, so the surfaced message is the unsupported one.
    const auto q = std::make_shared<TensorAttributes>();
    q->set_dim({2, 8, 16});
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_score_mod([](int) { return 0; });

    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("score modifier"), std::string::npos) << err.err_msg;
    EXPECT_EQ(err.err_msg.find("rank"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PostValidateFailsNegativeStrideOnO)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    q->set_stride({8192, 1024, 64, 1});
    const auto k = makeTensor4D(2, 8, 32, 64);
    k->set_stride({16384, 2048, 64, 1});
    const auto v = makeTensor4D(2, 8, 32, 64);
    v->set_stride({16384, 2048, 64, 1});

    SdpaAttributes attrs;
    attrs.set_name("SdpaNode");
    attrs.set_q(q);
    attrs.set_k(k);
    attrs.set_v(v);
    const auto o = makeTensor4D(2, 8, 16, 64);
    o->set_stride({8192, 1024, 64, -1});
    attrs.set_o(o);

    GraphAttributes graphAttrs;
    graphAttrs.set_io_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT);
    SdpaFwdNode node(std::move(attrs), graphAttrs);

    auto err = node.pre_validate_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;
    err = node.infer_properties_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

    err = node.post_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
    EXPECT_NE(err.err_msg.find("got -1 on axis 3"), std::string::npos) << err.err_msg;
}

// -- Rule 6c: cu_seq_len_q / cu_seq_len_kv --

namespace
{
std::shared_ptr<TensorAttributes> makeCuSeqLen(const std::vector<int64_t>& dims,
                                               DataType dataType = DataType::INT32)
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_dim(dims);
    t->set_data_type(dataType);
    return t;
}

// batch=2 attributes with valid (3,1,1,1) INT32 cu_seq_len tensors and padding_mask.
SdpaAttributes makeCuSeqLenAttrs()
{
    auto attrs = makeMinimalAttrs(
        makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
    attrs.set_padding_mask(true);
    attrs.set_cu_seq_len_q(makeCuSeqLen({3, 1, 1, 1}));
    attrs.set_cu_seq_len_kv(makeCuSeqLen({3, 1, 1, 1}));
    return attrs;
}

Error preValidate(SdpaAttributes&& attrs)
{
    const GraphAttributes graphAttrs;
    const SdpaFwdNode node(std::move(attrs), graphAttrs);
    return node.pre_validate_node();
}
} // namespace

TEST(TestSdpaFwdNode, PreValidateSucceedsWithCuSeqLen)
{
    const auto err = preValidate(makeCuSeqLenAttrs());
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

// cuDNN 9.25+ mixed form: each side carries its lengths as seq_len_* or cu_seq_len_*.
TEST(TestSdpaFwdNode, PreValidateSucceedsWithCuSeqLenQAndSeqLenKv)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.inputs.erase(SdpaAttributes::InputNames::CU_SEQ_LEN_KV);
    attrs.set_seq_len_kv(makeCuSeqLen({2, 1, 1, 1}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsWithSeqLenQAndCuSeqLenKv)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.inputs.erase(SdpaAttributes::InputNames::CU_SEQ_LEN_Q);
    attrs.set_seq_len_q(makeCuSeqLen({2, 1, 1, 1}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsMixedFormWithoutPaddingMask)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.inputs.erase(SdpaAttributes::InputNames::CU_SEQ_LEN_KV);
    attrs.set_seq_len_kv(makeCuSeqLen({2, 1, 1, 1}));
    attrs.set_padding_mask(false);
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("padding_mask"), std::string::npos) << err.err_msg;
}

// A cumulative side needs a length tensor on the other side too, in either form.
TEST(TestSdpaFwdNode, PreValidateFailsWhenKvSideHasNoLengths)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.inputs.erase(SdpaAttributes::InputNames::CU_SEQ_LEN_KV);
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("provided together"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsWhenQSideHasNoLengths)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.inputs.erase(SdpaAttributes::InputNames::CU_SEQ_LEN_Q);
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("provided together"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsCuSeqLenWithoutPaddingMask)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_padding_mask(false);
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("padding_mask"), std::string::npos) << err.err_msg;
}

// One side may not carry both forms.
TEST(TestSdpaFwdNode, PreValidateFailsCuSeqLenQWithSeqLenQ)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_seq_len_q(makeCuSeqLen({2, 1, 1, 1}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("seq_len_q and cu_seq_len_q cannot both be set"), std::string::npos)
        << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsCuSeqLenKvWithSeqLenKv)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_seq_len_kv(makeCuSeqLen({2, 1, 1, 1}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("seq_len_kv and cu_seq_len_kv cannot both be set"),
              std::string::npos)
        << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsCuSeqLenFirstDimEqualsBatch)
{
    // A per-batch lengths tensor (B,1,1,1) is the seq_len_* shape, not the cu_seq_len one.
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_cu_seq_len_kv(makeCuSeqLen({2, 1, 1, 1}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("cu_seq_len_kv dim[0]"), std::string::npos) << err.err_msg;
}

// cuDNN's 1-D (B+1) form is promoted to (B+1,1,1,1) during validation, so it validates.
TEST(TestSdpaFwdNode, PreValidateSucceedsWithOneDimCuSeqLen)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_cu_seq_len_q(makeCuSeqLen({3}));
    attrs.set_cu_seq_len_kv(makeCuSeqLen({3}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

// The promoted 1-D tensor still has to be B+1 long.
TEST(TestSdpaFwdNode, PreValidateFailsOneDimCuSeqLenOfWrongLength)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_cu_seq_len_q(makeCuSeqLen({2}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("cu_seq_len_q dim[0]"), std::string::npos) << err.err_msg;
}

// Only rank 1 is promoted; any other non-4 rank is rejected.
TEST(TestSdpaFwdNode, PreValidateFailsCuSeqLenNotRank4)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_cu_seq_len_q(makeCuSeqLen({3, 1}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("cu_seq_len_q must be rank-4"), std::string::npos) << err.err_msg;
}

// Promotion happens at validation, so the order of the setter and the dims does not matter.
TEST(TestSdpaFwdNode, PreValidateSucceedsWhenOneDimCuSeqLenDimsAreSetAfterTheSetter)
{
    auto attrs = makeCuSeqLenAttrs();
    const auto cuQ = std::make_shared<TensorAttributes>();
    cuQ->set_data_type(DataType::INT32);
    attrs.set_cu_seq_len_q(cuQ);
    cuQ->set_dim({3});
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

// The caller's handle (and so its uid) stays valid: the promotion edits the tensor in place and
// keeps a given leading stride.
TEST(TestSdpaFwdNode, PreValidatePromotesOneDimCuSeqLenInPlaceKeepingTheLeadingStride)
{
    auto attrs = makeCuSeqLenAttrs();
    const auto cuQ = makeCuSeqLen({3});
    cuQ->set_stride({4});
    const auto cuKv = makeCuSeqLen({3});
    attrs.set_cu_seq_len_q(cuQ);
    attrs.set_cu_seq_len_kv(cuKv);
    ASSERT_EQ(preValidate(std::move(attrs)).code, error_code_t::OK);

    EXPECT_EQ(cuQ->get_dim(), (std::vector<int64_t>{3, 1, 1, 1}));
    EXPECT_EQ(cuQ->get_stride(), (std::vector<int64_t>{4, 1, 1, 1}));
    EXPECT_EQ(cuKv->get_dim(), (std::vector<int64_t>{3, 1, 1, 1}));
    EXPECT_EQ(cuKv->get_stride(), (std::vector<int64_t>{1, 1, 1, 1}));
}

// A tensor that is already rank-4 keeps its dims and strides.
TEST(TestSdpaFwdNode, PreValidateLeavesFourDimCuSeqLenUntouched)
{
    auto attrs = makeCuSeqLenAttrs();
    const auto cuQ = makeCuSeqLen({3, 1, 1, 1});
    cuQ->set_stride({2, 1, 1, 1});
    attrs.set_cu_seq_len_q(cuQ);
    ASSERT_EQ(preValidate(std::move(attrs)).code, error_code_t::OK);

    EXPECT_EQ(cuQ->get_stride(), (std::vector<int64_t>{2, 1, 1, 1}));
}

TEST(TestSdpaFwdNode, PreValidateFailsCuSeqLenTrailingDimNotOne)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_cu_seq_len_q(makeCuSeqLen({3, 1, 2, 1}));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("cu_seq_len_q dim[2]"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsCuSeqLenNotInt32)
{
    auto attrs = makeCuSeqLenAttrs();
    attrs.set_cu_seq_len_kv(makeCuSeqLen({3, 1, 1, 1}, DataType::INT64));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("cu_seq_len_kv must have INT32"), std::string::npos) << err.err_msg;
}

// padding_mask needs a Q-side length (seq_len_q, cu_seq_len_q or a ragged Q's offsets) and a
// KV-side length (seq_len_kv or cu_seq_len_kv), as cuDNN does.
namespace
{
SdpaAttributes makePaddingMaskAttrs()
{
    auto attrs = makeMinimalAttrs(
        makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
    attrs.set_padding_mask(true);
    return attrs;
}
} // namespace

TEST(TestSdpaFwdNode, PreValidateFailsPaddingMaskWithoutSeqLens)
{
    const auto err = preValidate(makePaddingMaskAttrs());
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET) << err.err_msg;
    EXPECT_NE(err.err_msg.find("padding_mask requires"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateFailsPaddingMaskWithOnlySeqLenQ)
{
    auto attrs = makePaddingMaskAttrs();
    attrs.set_seq_len_q(makeSeqLen(2));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET) << err.err_msg;
    EXPECT_NE(err.err_msg.find("padding_mask requires"), std::string::npos) << err.err_msg;
}

// A KV-side length without a Q-side one, with a non-ragged Q: fails if `!hasQLengths ||` is
// removed from the padding_mask rule. (cu_seq_len_kv alone is rejected earlier, by the
// cu_seq_len rule that a Q-side and a KV-side length are provided together.)
TEST(TestSdpaFwdNode, PreValidateFailsPaddingMaskWithOnlySeqLenKv)
{
    auto attrs = makePaddingMaskAttrs();
    attrs.set_seq_len_kv(makeSeqLen(2));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET) << err.err_msg;
    EXPECT_NE(err.err_msg.find("padding_mask requires"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaFwdNode, PreValidateSucceedsPaddingMaskWithSeqLens)
{
    auto attrs = makePaddingMaskAttrs();
    attrs.set_seq_len_q(makeSeqLen(2));
    attrs.set_seq_len_kv(makeSeqLen(2));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

// SdpaSemanticsRegister SEM-028: a ragged Q's offsets give the query lengths.
TEST(TestSdpaFwdNode, PreValidateSucceedsPaddingMaskRaggedQWithSeqLenKv)
{
    auto attrs = makePaddingMaskAttrs();
    attrs.get_q()->set_ragged_offset(makeCuSeqLen({3, 1, 1, 1}));
    attrs.set_seq_len_kv(makeSeqLen(2));
    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}
