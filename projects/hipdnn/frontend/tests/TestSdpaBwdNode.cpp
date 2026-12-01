// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/attributes/SdpaBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/node/SdpaBwdNode.hpp>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace
{
std::shared_ptr<TensorAttributes>
    makeTensor4D(int64_t batch, int64_t heads, int64_t seq, int64_t headDim)
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_dim({batch, heads, seq, headDim});
    return t;
}

SdpaBackwardAttributes makeMinimalAttrs(const std::shared_ptr<TensorAttributes>& q,
                                        const std::shared_ptr<TensorAttributes>& k,
                                        const std::shared_ptr<TensorAttributes>& v)
{
    SdpaBackwardAttributes attrs;
    attrs.set_q(q);
    attrs.set_k(k);
    attrs.set_v(v);
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_do(std::make_shared<TensorAttributes>());
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());
    return attrs;
}
} // namespace

TEST(TestSdpaBwdNode, PreValidateSucceedsMinimal)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateChecksDiagonalBandBounds)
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
        const SdpaBwdNode node(std::move(attrs), graphAttrs);
        return node.pre_validate_node().code;
    };
    EXPECT_EQ(validate(1, 0), error_code_t::OK);
    EXPECT_EQ(validate(-1, 0), error_code_t::OK);
    EXPECT_EQ(validate(std::nullopt, -1), error_code_t::OK);
    EXPECT_EQ(validate(0, 0), error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(-2, std::nullopt), error_code_t::INVALID_VALUE);
    EXPECT_EQ(validate(std::nullopt, -2), error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateRejectsBothDeprecatedCausalFlags)
{
    // causal_mask and causal_mask_bottom_right name different alignments; either alone is valid.
    const auto validate = [](bool causalMask, bool causalMaskBottomRight) {
        auto attrs = makeMinimalAttrs(
            makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
        attrs.causal_mask = causalMask;
        attrs.causal_mask_bottom_right = causalMaskBottomRight;
        const GraphAttributes graphAttrs;
        const SdpaBwdNode node(std::move(attrs), graphAttrs);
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

TEST(TestSdpaBwdNode, PreValidateSetterCallsForBothCausalMasksStayValid)
{
    // The setters write diagonal_alignment and right_bound, not the deprecated members, so
    // calling both leaves the later alignment in effect and the node valid.
    auto attrs = makeMinimalAttrs(
        makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 8, 32, 64), makeTensor4D(2, 8, 32, 64));
    attrs.set_causal_mask(true).set_causal_mask_bottom_right(true);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
    EXPECT_EQ(node.attributes.diagonal_alignment, DiagonalAlignment::BOTTOM_RIGHT);
    ASSERT_TRUE(node.attributes.right_bound.has_value());
    EXPECT_EQ(node.attributes.right_bound.value(), 0);
}

TEST(TestSdpaBwdNode, PreValidateSucceedsGQA)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 2, 32, 64);
    const auto v = makeTensor4D(2, 2, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateSucceedsMQA)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 1, 32, 64);
    const auto v = makeTensor4D(2, 1, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateFailsZeroKvHeads)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 0, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsZeroVHeads)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 0, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsInvalidGQAKHeads)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 3, 32, 64);
    const auto v = makeTensor4D(2, 4, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsMissingQ)
{
    SdpaBackwardAttributes attrs;
    attrs.set_k(makeTensor4D(2, 8, 32, 64));
    attrs.set_v(makeTensor4D(2, 8, 32, 64));
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_do(std::make_shared<TensorAttributes>());
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsMissingK)
{
    SdpaBackwardAttributes attrs;
    attrs.set_q(makeTensor4D(2, 8, 16, 64));
    attrs.set_v(makeTensor4D(2, 8, 32, 64));
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_do(std::make_shared<TensorAttributes>());
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsMissingV)
{
    SdpaBackwardAttributes attrs;
    attrs.set_q(makeTensor4D(2, 8, 16, 64));
    attrs.set_k(makeTensor4D(2, 8, 32, 64));
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_do(std::make_shared<TensorAttributes>());
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsMissingDo)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaBackwardAttributes attrs;
    attrs.set_q(q).set_k(k).set_v(v);
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsMissingStats)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaBackwardAttributes attrs;
    attrs.set_q(q).set_k(k).set_v(v);
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_do(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsMissingDq)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaBackwardAttributes attrs;
    attrs.set_q(q).set_k(k).set_v(v);
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_do(std::make_shared<TensorAttributes>());
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsRankLessThan4)
{
    const auto q = std::make_shared<TensorAttributes>();
    q->set_dim({2, 8, 64});
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsRankGreaterThan4)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = std::make_shared<TensorAttributes>();
    k->set_dim({1, 2, 8, 32, 64});
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsBatchMismatchQK)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(4, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsBatchMismatchQV)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(4, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsHeadDimMismatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 32);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsSeqKvMismatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 16, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateSucceedsGQADifferentKVHeads)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 2, 32, 64);
    const auto v = makeTensor4D(2, 4, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateFailsInvalidGQAVHeads)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 2, 32, 64);
    const auto v = makeTensor4D(2, 3, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsInvalidGQA)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 3, 32, 64);
    const auto v = makeTensor4D(2, 3, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateSuccessDoMatchesOShape)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaBackwardAttributes attrs;
    attrs.set_q(q).set_k(k).set_v(v);
    const auto o = makeTensor4D(2, 8, 16, 64);
    attrs.set_o(o);
    const auto dOut = makeTensor4D(2, 8, 16, 64);
    attrs.set_do(dOut);
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateFailsDoShapeMismatchWithO)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaBackwardAttributes attrs;
    attrs.set_q(q).set_k(k).set_v(v);
    const auto o = makeTensor4D(2, 8, 16, 64);
    attrs.set_o(o);
    const auto dOut = makeTensor4D(2, 8, 16, 99);
    attrs.set_do(dOut);
    attrs.set_stats(std::make_shared<TensorAttributes>());
    attrs.set_dq(std::make_shared<TensorAttributes>());
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateSucceedsDropoutMaskExactShape)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(2, 8, 16, 32));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateSucceedsDropoutMaskBroadcastBatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(1, 8, 16, 32));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateSucceedsDropoutMaskBroadcastHeads)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(2, 1, 16, 32));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateSucceedsDropoutMaskBroadcastBothOuter)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(1, 1, 16, 32));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateFailsDropoutMaskWrongRank)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const auto mask = std::make_shared<TensorAttributes>();
    mask->set_dim({8, 16, 32});
    attrs.set_dropout_mask(mask);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsDropoutMaskBatchMismatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(3, 8, 16, 32));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsDropoutMaskHeadsMismatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(2, 4, 16, 32));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsDropoutMaskSeqQMismatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(2, 8, 8, 32));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsDropoutMaskSeqKvMismatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_dropout_mask(makeTensor4D(2, 8, 16, 16));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

namespace
{
std::shared_ptr<TensorAttributes> makeSeqLenTensor(int64_t batch)
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_dim({batch, 1, 1, 1});
    t->set_data_type(DataType::INT32);
    return t;
}
} // namespace

TEST(TestSdpaBwdNode, PreValidateSucceedsPaddingMaskWithValidSeqLens)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);
    attrs.set_seq_len_q(makeSeqLenTensor(2));
    attrs.set_seq_len_kv(makeSeqLenTensor(2));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateSucceedsNoPaddingMaskNoSeqLens)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateFailsPaddingMaskMissingSeqLenQ)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);
    attrs.set_seq_len_kv(makeSeqLenTensor(2));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsPaddingMaskMissingSeqLenKv)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);
    attrs.set_seq_len_q(makeSeqLenTensor(2));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestSdpaBwdNode, PreValidateFailsPaddingMaskSeqLenQWrongRank)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);

    const auto seqLenQ = std::make_shared<TensorAttributes>();
    seqLenQ->set_dim({2});
    seqLenQ->set_data_type(DataType::INT32);
    attrs.set_seq_len_q(seqLenQ);
    attrs.set_seq_len_kv(makeSeqLenTensor(2));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsPaddingMaskSeqLenQBatchMismatch)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);
    attrs.set_seq_len_q(makeSeqLenTensor(4));
    attrs.set_seq_len_kv(makeSeqLenTensor(2));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsPaddingMaskSeqLenQNonOneDim)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);

    const auto seqLenQ = std::make_shared<TensorAttributes>();
    seqLenQ->set_dim({2, 8, 1, 1});
    seqLenQ->set_data_type(DataType::INT32);
    attrs.set_seq_len_q(seqLenQ);
    attrs.set_seq_len_kv(makeSeqLenTensor(2));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsPaddingMaskSeqLenQWrongDataType)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);

    const auto seqLenQ = std::make_shared<TensorAttributes>();
    seqLenQ->set_dim({2, 1, 1, 1});
    seqLenQ->set_data_type(DataType::FLOAT);
    attrs.set_seq_len_q(seqLenQ);
    attrs.set_seq_len_kv(makeSeqLenTensor(2));

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsPaddingMaskSeqLenKvWrongDataType)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_padding_mask(true);
    attrs.set_seq_len_q(makeSeqLenTensor(2));

    const auto seqLenKv = std::make_shared<TensorAttributes>();
    seqLenKv->set_dim({2, 1, 1, 1});
    seqLenKv->set_data_type(DataType::HALF);
    attrs.set_seq_len_kv(seqLenKv);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, PreValidateFailsAttnScaleTensorAndValueBothSet)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);

    // Rule 10: attn_scale tensor and attn_scale_value are mutually exclusive.
    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_dim({1}).set_is_pass_by_value(true);
    attrs.set_attn_scale(scale);
    attrs.attn_scale_value = 1.0f;

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestSdpaBwdNode, InferPropertiesSetsDqShape)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const auto dq = attrs.get_dq();

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto dims = dq->get_dim();
    ASSERT_EQ(dims.size(), 4u);
    EXPECT_EQ(dims[0], 2);
    EXPECT_EQ(dims[1], 8);
    EXPECT_EQ(dims[2], 16);
    EXPECT_EQ(dims[3], 64);
}

TEST(TestSdpaBwdNode, InferPropertiesSetsDkShape)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 4, 32, 64);
    const auto v = makeTensor4D(2, 4, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const auto dk = attrs.get_dk();

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto dims = dk->get_dim();
    ASSERT_EQ(dims.size(), 4u);
    EXPECT_EQ(dims[0], 2);
    EXPECT_EQ(dims[1], 4);
    EXPECT_EQ(dims[2], 32);
    EXPECT_EQ(dims[3], 64);
}

TEST(TestSdpaBwdNode, InferPropertiesSetsDvShape)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 32);
    auto attrs = makeMinimalAttrs(q, k, v);
    const auto dv = attrs.get_dv();

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto dims = dv->get_dim();
    ASSERT_EQ(dims.size(), 4u);
    EXPECT_EQ(dims[0], 2);
    EXPECT_EQ(dims[1], 8);
    EXPECT_EQ(dims[2], 32);
    EXPECT_EQ(dims[3], 32);
}

TEST(TestSdpaBwdNode, InferPropertiesSetsStrides)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    const auto dq = attrs.get_dq();

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    node.infer_properties_node();

    auto strides = dq->get_stride();
    ASSERT_EQ(strides.size(), 4u);
    EXPECT_EQ(strides[3], 1);
    EXPECT_EQ(strides[2], 64);
    EXPECT_EQ(strides[1], 16 * 64);
    EXPECT_EQ(strides[0], 8 * 16 * 64);
}

TEST(TestSdpaBwdNode, InferPropertiesPreservesExplicitShape)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);

    SdpaBackwardAttributes attrs;
    attrs.set_q(q).set_k(k).set_v(v);
    attrs.set_o(std::make_shared<TensorAttributes>());
    attrs.set_do(std::make_shared<TensorAttributes>());
    attrs.set_stats(std::make_shared<TensorAttributes>());

    const auto dq = std::make_shared<TensorAttributes>();
    dq->set_dim({2, 8, 16, 64});
    dq->set_stride({8192, 1024, 64, 1});
    attrs.set_dq(dq);
    attrs.set_dk(std::make_shared<TensorAttributes>());
    attrs.set_dv(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    node.infer_properties_node();

    EXPECT_EQ(dq->get_dim(), (std::vector<int64_t>{2, 8, 16, 64}));
    EXPECT_EQ(dq->get_stride(), (std::vector<int64_t>{8192, 1024, 64, 1}));
}

namespace
{
// GQA with a value head dim unlike the query/key one, so every gradient has its own shape:
// Q [2, 8, 16, 64], K [2, 4, 32, 64], V [2, 4, 32, 32].
SdpaBackwardAttributes makeGqaAttrs()
{
    return makeMinimalAttrs(
        makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 4, 32, 64), makeTensor4D(2, 4, 32, 32));
}

// A bias that broadcasts over batch: [1, H_q, S_q, S_kv] for the makeGqaAttrs() shapes.
std::shared_ptr<TensorAttributes> makeBroadcastBias()
{
    return makeTensor4D(1, 8, 16, 32);
}

enum class Gradient
{
    DQ,
    DK,
    DV
};

std::shared_ptr<TensorAttributes> pickGradient(const SdpaBackwardAttributes& attrs,
                                               Gradient gradient)
{
    if(gradient == Gradient::DQ)
    {
        return attrs.get_dq();
    }
    if(gradient == Gradient::DK)
    {
        return attrs.get_dk();
    }
    return attrs.get_dv();
}

Error preValidate(SdpaBackwardAttributes&& attrs)
{
    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    return node.pre_validate_node();
}
} // namespace

TEST(TestSdpaBwdNode, InferPropertiesGradientsFollowTheirOwnSource)
{
    auto attrs = makeGqaAttrs();
    const auto dq = attrs.get_dq();
    const auto dk = attrs.get_dk();
    const auto dv = attrs.get_dv();

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    ASSERT_EQ(node.pre_validate_node().code, error_code_t::OK);
    ASSERT_EQ(node.infer_properties_node().code, error_code_t::OK);

    // dK and dV keep the key/value head count, and dV keeps the value head dim.
    EXPECT_EQ(dq->get_dim(), (std::vector<int64_t>{2, 8, 16, 64}));
    EXPECT_EQ(dk->get_dim(), (std::vector<int64_t>{2, 4, 32, 64}));
    EXPECT_EQ(dv->get_dim(), (std::vector<int64_t>{2, 4, 32, 32}));
}

TEST(TestSdpaBwdNode, InferPropertiesMissingStridesArePackedWhateverTheSourceLayout)
{
    // Missing gradient strides are packed row-major over the gradient's own dims. They do not
    // copy the source tensor's layout: Q here is stored sequence-major (BSHD order).
    auto attrs = makeGqaAttrs();
    attrs.get_q()->set_stride({8192, 64, 512, 1});
    const auto dq = attrs.get_dq();

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    ASSERT_EQ(node.infer_properties_node().code, error_code_t::OK);

    EXPECT_EQ(dq->get_stride(), (std::vector<int64_t>{8192, 1024, 64, 1}));
}

TEST(TestSdpaBwdNode, PreValidateAcceptsGradientDimsThatMatchTheirSource)
{
    auto attrs = makeGqaAttrs();
    attrs.get_dq()->set_dim({2, 8, 16, 64});
    attrs.get_dk()->set_dim({2, 4, 32, 64});
    attrs.get_dv()->set_dim({2, 4, 32, 32});

    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateRejectsGradientDimsThatDifferFromTheirSource)
{
    const auto validate = [](Gradient gradient, const std::vector<int64_t>& dims) {
        auto attrs = makeGqaAttrs();
        pickGradient(attrs, gradient)->set_dim(dims);
        return preValidate(std::move(attrs));
    };

    EXPECT_EQ(validate(Gradient::DQ, {2, 8, 16, 32}).code, error_code_t::INVALID_VALUE)
        << "dQ head dim";
    EXPECT_EQ(validate(Gradient::DQ, {2, 8, 16}).code, error_code_t::INVALID_VALUE) << "dQ rank";
    // The query head count on a key/value gradient is the GQA mistake.
    EXPECT_EQ(validate(Gradient::DK, {2, 8, 32, 64}).code, error_code_t::INVALID_VALUE)
        << "dK head count";
    EXPECT_EQ(validate(Gradient::DV, {2, 8, 32, 32}).code, error_code_t::INVALID_VALUE)
        << "dV head count";
    // The query/key head dim on dV is the Dv != Dqk mistake.
    EXPECT_EQ(validate(Gradient::DV, {2, 4, 32, 64}).code, error_code_t::INVALID_VALUE)
        << "dV head dim";

    const auto err = validate(Gradient::DK, {2, 8, 32, 64});
    EXPECT_NE(err.err_msg.find("dK dim[1]"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateGradientsFollowSourcesWithDifferentKeyAndValueHeads)
{
    // K and V need not share a head count: 8 query heads are divisible by 4 and by 2.
    const auto makeAttrs = [] {
        return makeMinimalAttrs(
            makeTensor4D(2, 8, 16, 64), makeTensor4D(2, 4, 32, 64), makeTensor4D(2, 2, 32, 32));
    };

    auto attrs = makeAttrs();
    const auto dk = attrs.get_dk();
    const auto dv = attrs.get_dv();
    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    ASSERT_EQ(node.pre_validate_node().code, error_code_t::OK);
    ASSERT_EQ(node.infer_properties_node().code, error_code_t::OK);
    EXPECT_EQ(dk->get_dim(), (std::vector<int64_t>{2, 4, 32, 64}));
    EXPECT_EQ(dv->get_dim(), (std::vector<int64_t>{2, 2, 32, 32}));

    const auto validate = [&makeAttrs](Gradient gradient, const std::vector<int64_t>& dims) {
        auto explicitAttrs = makeAttrs();
        pickGradient(explicitAttrs, gradient)->set_dim(dims);
        return preValidate(std::move(explicitAttrs)).code;
    };
    EXPECT_EQ(validate(Gradient::DK, {2, 4, 32, 64}), error_code_t::OK);
    EXPECT_EQ(validate(Gradient::DV, {2, 2, 32, 32}), error_code_t::OK);
    EXPECT_EQ(validate(Gradient::DV, {2, 4, 32, 32}), error_code_t::INVALID_VALUE)
        << "dV with the key head count";
    EXPECT_EQ(validate(Gradient::DK, {2, 2, 32, 64}), error_code_t::INVALID_VALUE)
        << "dK with the value head count";
}

TEST(TestSdpaBwdNode, PreValidateChecksGradientStrides)
{
    // makeGqaAttrs() shapes: dQ [2, 8, 16, 64], dK [2, 4, 32, 64], dV [2, 4, 32, 32].
    struct Case
    {
        Gradient gradient;
        const char* name;
        std::vector<int64_t> packed;
        std::vector<int64_t> sequenceMajor; // BSHD order, head dim still contiguous
    };
    const std::vector<Case> cases = {
        {Gradient::DQ, "dQ", {8192, 1024, 64, 1}, {8192, 64, 512, 1}},
        {Gradient::DK, "dK", {8192, 2048, 64, 1}, {8192, 64, 256, 1}},
        {Gradient::DV, "dV", {4096, 1024, 32, 1}, {4096, 32, 128, 1}},
    };

    for(const auto& c : cases)
    {
        const auto validate = [&c](const std::vector<int64_t>& strides) {
            auto attrs = makeGqaAttrs();
            pickGradient(attrs, c.gradient)->set_stride(strides);
            return preValidate(std::move(attrs)).code;
        };
        const auto with = [&c](size_t index, int64_t value) {
            auto strides = c.packed;
            strides[index] = value;
            return strides;
        };

        EXPECT_EQ(validate(c.packed), error_code_t::OK) << c.name;
        EXPECT_EQ(validate(c.sequenceMajor), error_code_t::OK) << c.name;

        EXPECT_EQ(validate({c.packed[1], c.packed[2], 1}), error_code_t::INVALID_VALUE)
            << c.name << ": one stride per dim";
        EXPECT_EQ(validate(with(2, 0)), error_code_t::INVALID_VALUE) << c.name << ": zero stride";
        EXPECT_EQ(validate(with(1, -c.packed[1])), error_code_t::INVALID_VALUE)
            << c.name << ": negative stride";
        EXPECT_EQ(validate(with(3, 2)), error_code_t::GRAPH_NOT_SUPPORTED)
            << c.name << ": head dim not contiguous";
    }
}

TEST(TestSdpaBwdNode, PreValidateRequiresContiguousLastDimOnInputs)
{
    using Getter = std::function<std::shared_ptr<TensorAttributes>(const SdpaBackwardAttributes&)>;
    struct Case
    {
        const char* name;
        Getter get;
        std::vector<int64_t> packed;
    };
    // Packed strides for the makeGqaAttrs() shapes, with O and dO [2, 8, 16, 32], a
    // [1, 8, 16, 32] bias and rank-4 Stats [2, 8, 16, 1].
    const std::vector<Case> cases = {
        {"Q", [](const auto& attrs) { return attrs.get_q(); }, {8192, 1024, 64, 1}},
        {"K", [](const auto& attrs) { return attrs.get_k(); }, {8192, 2048, 64, 1}},
        {"V", [](const auto& attrs) { return attrs.get_v(); }, {4096, 1024, 32, 1}},
        {"O", [](const auto& attrs) { return attrs.get_o(); }, {4096, 512, 32, 1}},
        {"dO", [](const auto& attrs) { return attrs.get_do(); }, {4096, 512, 32, 1}},
        {"Bias", [](const auto& attrs) { return attrs.get_bias(); }, {4096, 512, 32, 1}},
        {"Stats", [](const auto& attrs) { return attrs.get_stats(); }, {128, 16, 1, 1}},
    };

    for(const auto& c : cases)
    {
        const auto validate = [&c](const std::vector<int64_t>& strides) {
            auto attrs = makeGqaAttrs();
            attrs.get_o()->set_dim({2, 8, 16, 32});
            attrs.get_do()->set_dim({2, 8, 16, 32});
            attrs.get_stats()->set_dim({2, 8, 16, 1});
            attrs.set_bias(makeBroadcastBias());
            c.get(attrs)->set_stride(strides);
            return preValidate(std::move(attrs)).code;
        };

        EXPECT_EQ(validate(c.packed), error_code_t::OK) << c.name;

        auto notContiguous = c.packed;
        notContiguous.back() = 2;
        EXPECT_EQ(validate(notContiguous), error_code_t::GRAPH_NOT_SUPPORTED) << c.name;

        // Only the last stride is checked on an input: a zero stride is a broadcast.
        auto broadcast = c.packed;
        broadcast.front() = 0;
        EXPECT_EQ(validate(broadcast), error_code_t::OK) << c.name << ": zero stride";
    }
}

TEST(TestSdpaBwdNode, PreValidateLeavesRank3StatsStridesUnchecked)
{
    auto attrs = makeGqaAttrs();
    attrs.get_stats()->set_dim({2, 8, 16}).set_stride({256, 32, 2});

    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateRejectsDBiasWithoutBias)
{
    auto attrs = makeGqaAttrs();
    attrs.set_dbias(makeBroadcastBias());

    const auto err = preValidate(std::move(attrs));
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
    EXPECT_NE(err.err_msg.find("dBias requires a Bias"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateChecksDBiasAgainstBias)
{
    const auto validate
        = [](const std::vector<int64_t>& dims, const std::vector<int64_t>& strides) {
              auto attrs = makeGqaAttrs();
              attrs.set_bias(makeBroadcastBias());
              const auto dBias = std::make_shared<TensorAttributes>();
              dBias->set_dim(dims).set_stride(strides);
              attrs.set_dbias(dBias);
              return preValidate(std::move(attrs)).code;
          };

    EXPECT_EQ(validate({}, {}), error_code_t::OK) << "left to inference";
    EXPECT_EQ(validate({1, 8, 16, 32}, {4096, 512, 32, 1}), error_code_t::OK);
    // cuDNN's last-stride-1 check does not list dBias, so its last stride is not held to 1.
    EXPECT_EQ(validate({1, 8, 16, 32}, {8192, 1024, 64, 2}), error_code_t::OK);

    // The expanded [B, H_q, S_q, S_kv] gradient is not the broadcast bias's shape.
    EXPECT_EQ(validate({2, 8, 16, 32}, {}), error_code_t::INVALID_VALUE) << "expanded batch";
    EXPECT_EQ(validate({8, 16, 32}, {}), error_code_t::INVALID_VALUE) << "rank";
    EXPECT_EQ(validate({1, 8, 16, 32}, {4096, 512, 0, 1}), error_code_t::INVALID_VALUE)
        << "zero stride";
}

TEST(TestSdpaBwdNode, InferPropertiesSetsDBiasFromBias)
{
    auto attrs = makeGqaAttrs();
    attrs.set_bias(makeBroadcastBias());
    const auto dBias = std::make_shared<TensorAttributes>();
    attrs.set_dbias(dBias);

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    ASSERT_EQ(node.pre_validate_node().code, error_code_t::OK);
    ASSERT_EQ(node.infer_properties_node().code, error_code_t::OK);

    // The bias's broadcast shape, not [B, H_q, S_q, S_kv] from Q, K and V.
    EXPECT_EQ(dBias->get_dim(), (std::vector<int64_t>{1, 8, 16, 32}));
    EXPECT_EQ(dBias->get_stride(), (std::vector<int64_t>{4096, 512, 32, 1}));
}

TEST(TestSdpaBwdNode, InferPropertiesKeepsExplicitDBiasStrides)
{
    auto attrs = makeGqaAttrs();
    attrs.set_bias(makeBroadcastBias());
    const auto dBias = std::make_shared<TensorAttributes>();
    dBias->set_stride({4096, 32, 256, 1});
    attrs.set_dbias(dBias);

    const GraphAttributes graphAttrs;
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    ASSERT_EQ(node.pre_validate_node().code, error_code_t::OK);
    ASSERT_EQ(node.infer_properties_node().code, error_code_t::OK);

    EXPECT_EQ(dBias->get_dim(), (std::vector<int64_t>{1, 8, 16, 32}));
    EXPECT_EQ(dBias->get_stride(), (std::vector<int64_t>{4096, 32, 256, 1}));
}

TEST(TestSdpaBwdNode, PreValidateRejectsDBiasDataTypeUnlikeBias)
{
    const auto validate = [](DataType biasType, DataType dBiasType) {
        auto attrs = makeGqaAttrs();
        const auto bias = makeBroadcastBias();
        bias->set_data_type(biasType);
        attrs.set_bias(bias);
        const auto dBias = std::make_shared<TensorAttributes>();
        dBias->set_data_type(dBiasType);
        attrs.set_dbias(dBias);
        return preValidate(std::move(attrs));
    };

    EXPECT_EQ(validate(DataType::FLOAT, DataType::FLOAT).code, error_code_t::OK);
    // An unset dtype on either side is left to inference.
    EXPECT_EQ(validate(DataType::FLOAT, DataType::NOT_SET).code, error_code_t::OK);
    EXPECT_EQ(validate(DataType::NOT_SET, DataType::HALF).code, error_code_t::OK);

    const auto err = validate(DataType::FLOAT, DataType::HALF);
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("dBias data type"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaBwdNode, InferPropertiesSetsDBiasDataTypeFromBias)
{
    // The graph IO type is HALF, the bias FLOAT: dBias follows the bias.
    auto attrs = makeGqaAttrs();
    const auto bias = makeBroadcastBias();
    bias->set_data_type(DataType::FLOAT);
    attrs.set_bias(bias);
    const auto dBias = std::make_shared<TensorAttributes>();
    attrs.set_dbias(dBias);
    const auto dq = attrs.get_dq();

    GraphAttributes graphAttrs;
    graphAttrs.set_io_data_type(DataType::HALF);
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    ASSERT_EQ(node.pre_validate_node().code, error_code_t::OK);
    ASSERT_EQ(node.infer_properties_node().code, error_code_t::OK);

    EXPECT_EQ(dBias->get_data_type(), DataType::FLOAT);
    EXPECT_EQ(dq->get_data_type(), DataType::HALF);
}

TEST(TestSdpaBwdNode, InferPropertiesKeepsExplicitDBiasDataType)
{
    auto attrs = makeGqaAttrs();
    attrs.set_bias(makeBroadcastBias());
    const auto dBias = std::make_shared<TensorAttributes>();
    dBias->set_data_type(DataType::FLOAT);
    attrs.set_dbias(dBias);

    GraphAttributes graphAttrs;
    graphAttrs.set_io_data_type(DataType::HALF);
    SdpaBwdNode node(std::move(attrs), graphAttrs);
    ASSERT_EQ(node.infer_properties_node().code, error_code_t::OK);

    EXPECT_EQ(dBias->get_data_type(), DataType::FLOAT);
}

TEST(TestSdpaBwdNode, GetNodeTypeReturnsSdpaBwd)
{
    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(SdpaBackwardAttributes{}, graphAttrs);
    EXPECT_EQ(node.getNodeType(), NodeType::SDPA_BWD);
}

TEST(TestSdpaBwdNode, PreValidateFailsUnsupportedDeterministic)
{
    const auto q = makeTensor4D(2, 8, 16, 64);
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_deterministic_algorithm(true);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("Deterministic"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateDrainRunsBeforeShapeChecks)
{
    // Q is rank-3 (shape-invalid) AND an unsupported setter is present. The drain
    // must run first, so the surfaced message is the unsupported one.
    const auto q = std::make_shared<TensorAttributes>();
    q->set_dim({2, 8, 16});
    const auto k = makeTensor4D(2, 8, 32, 64);
    const auto v = makeTensor4D(2, 8, 32, 64);
    auto attrs = makeMinimalAttrs(q, k, v);
    attrs.set_deterministic_algorithm(true);

    const GraphAttributes graphAttrs;
    const SdpaBwdNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
    EXPECT_NE(err.err_msg.find("Deterministic"), std::string::npos) << err.err_msg;
    EXPECT_EQ(err.err_msg.find("rank"), std::string::npos) << err.err_msg;
}

TEST(TestSdpaBwdNode, PreValidateFailsEachUnsupportedSetter)
{
    const auto expectUnsupported
        = [](const std::function<void(SdpaBackwardAttributes&)>& applyUnsupported,
             const std::string& expectedFragment) {
              const auto q = makeTensor4D(2, 8, 16, 64);
              const auto k = makeTensor4D(2, 8, 32, 64);
              const auto v = makeTensor4D(2, 8, 32, 64);
              auto attrs = makeMinimalAttrs(q, k, v);
              applyUnsupported(attrs);

              const GraphAttributes graphAttrs;
              const SdpaBwdNode node(std::move(attrs), graphAttrs);
              const auto err = node.pre_validate_node();
              EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << expectedFragment;
              EXPECT_NE(err.err_msg.find(expectedFragment), std::string::npos) << err.err_msg;
          };

    expectUnsupported(
        [](SdpaBackwardAttributes& a) { a.set_score_mod([](auto, auto t) { return t; }); },
        "score modifier");
    expectUnsupported(
        [](SdpaBackwardAttributes& a) { a.set_score_mod_bprop([](auto, auto t) { return t; }); },
        "score-modifier backprop");
    expectUnsupported([](SdpaBackwardAttributes& a) { a.set_max_total_seq_len_q(128); },
                      "max_total_seq_len_q");
    expectUnsupported([](SdpaBackwardAttributes& a) { a.set_max_total_seq_len_kv(128); },
                      "max_total_seq_len_kv");
    expectUnsupported([](SdpaBackwardAttributes& a) { a.set_deterministic_algorithm(true); },
                      "Deterministic");
    expectUnsupported(
        [](SdpaBackwardAttributes& a) { a.set_rng_dump(std::make_shared<TensorAttributes>()); },
        "RNG dump");
    expectUnsupported(
        [](SdpaBackwardAttributes& a) { a.set_sink_token(std::make_shared<TensorAttributes>()); },
        "sink token");
    expectUnsupported(
        [](SdpaBackwardAttributes& a) { a.set_dsink_token(std::make_shared<TensorAttributes>()); },
        "sink-token gradient");
}
