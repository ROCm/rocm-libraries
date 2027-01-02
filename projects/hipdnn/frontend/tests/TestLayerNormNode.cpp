// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "hipdnn_data_sdk/utilities/Constants.hpp"
#include <gtest/gtest.h>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/attributes/LayernormAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/node/LayerNormNode.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace
{
std::shared_ptr<TensorAttributes> makeTensor(const std::vector<int64_t>& dims,
                                             const std::vector<int64_t>& strides = {})
{
    auto t = std::make_shared<TensorAttributes>();
    t->set_dim(dims);
    if(!strides.empty())
    {
        t->set_stride(strides);
    }
    return t;
}

LayernormAttributes makeMinimalAttrs(const std::shared_ptr<TensorAttributes>& x)
{
    LayernormAttributes attrs;
    attrs.set_x(x);
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());

    const auto scale = makeTensor({x->get_dim().back()});
    const auto bias = makeTensor({x->get_dim().back()});
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    return attrs;
}

// Attributes with scale and bias of the given dims; with statsDims, also TRAINING-phase
// mean and inv_variance of those dims.
LayernormAttributes makeShapedAttrs(const std::vector<int64_t>& xDims,
                                    const std::vector<int64_t>& scaleDims,
                                    const std::vector<int64_t>& statsDims = {})
{
    auto attrs = makeMinimalAttrs(makeTensor(xDims));
    attrs.set_scale(makeTensor(scaleDims));
    attrs.set_bias(makeTensor(scaleDims));
    if(!statsDims.empty())
    {
        attrs.set_forward_phase(NormFwdPhase::TRAINING);
        attrs.set_mean(makeTensor(statsDims));
        attrs.set_inv_variance(makeTensor(statsDims));
    }
    return attrs;
}
} // namespace

TEST(TestLayerNormNode, PreValidateSucceedsMinimal)
{
    const auto x = makeTensor({10});
    auto attrs = makeMinimalAttrs(x);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateSucceeds2D)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateSucceeds4D)
{
    const auto x = makeTensor({2, 64, 28, 28});
    auto attrs = makeMinimalAttrs(x);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateSucceedsWithScaleAndBias)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);

    const auto scale = makeTensor({512});
    const auto bias = makeTensor({512});
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsForwardPhaseNotSet)
{
    const auto x = makeTensor({32, 512});
    LayernormAttributes attrs;
    attrs.set_x(x);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, PreValidateFailsMissingX)
{
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, PreValidateFailsMissingY)
{
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    const auto x = makeTensor({32, 512});
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_x(x);
    attrs.set_epsilon(epsilon);
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, PreValidateFailsMissingEpsilon)
{
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    const auto x = makeTensor({32, 512});
    attrs.set_x(x);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, PreValidateFailsMissingScale)
{
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    const auto x = makeTensor({32, 512});
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_x(x);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, PreValidateFailsMissingBias)
{
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    const auto x = makeTensor({32, 512});
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_x(x);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, PreValidateFailsScaleBiasMismatch)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);

    const auto scale = makeTensor({512});
    const auto bias = makeTensor({256});
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestLayerNormNode, InferPropertiesSetsOutputShape)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    const auto y = attrs.get_y();

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto dims = y->get_dim();
    ASSERT_EQ(dims.size(), 2u);
    EXPECT_EQ(dims[0], 32);
    EXPECT_EQ(dims[1], 512);
}

TEST(TestLayerNormNode, InferPropertiesSetsOutputStrides)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    const auto y = attrs.get_y();

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    auto strides = y->get_stride();
    ASSERT_EQ(strides.size(), 2u);
    EXPECT_EQ(strides[1], 1);
    EXPECT_EQ(strides[0], 512);
}

TEST(TestLayerNormNode, InferPropertiesInfersScaleDimsFromX)
{
    const auto x = makeTensor({32, 512}, {512, 1});

    LayernormAttributes attrs;
    attrs.set_x(x);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());

    const auto scale = std::make_shared<TensorAttributes>();
    const auto bias = std::make_shared<TensorAttributes>();
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(scale->get_dim(), (std::vector<int64_t>{1, 512}));
    EXPECT_FALSE(scale->get_stride().empty());

    EXPECT_EQ(bias->get_dim(), (std::vector<int64_t>{1, 512}));
    EXPECT_FALSE(bias->get_stride().empty());
}

TEST(TestLayerNormNode, InferPropertiesInfersScaleDimsFromX4D)
{
    const auto x = makeTensor({2, 64, 28, 28}, {50176, 784, 28, 1});

    LayernormAttributes attrs;
    attrs.set_x(x);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());

    const auto scale = std::make_shared<TensorAttributes>();
    const auto bias = std::make_shared<TensorAttributes>();
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(scale->get_dim(), (std::vector<int64_t>{1, 64, 28, 28}));
    EXPECT_FALSE(scale->get_stride().empty());
    EXPECT_EQ(bias->get_dim(), (std::vector<int64_t>{1, 64, 28, 28}));
}

TEST(TestLayerNormNode, InferPropertiesPreservesNhwcStrideOrder)
{
    const auto x = makeTensor({2, 64, 28, 28}, {50176, 1, 1792, 64});

    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    attrs.set_x(x);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());

    const auto scale = std::make_shared<TensorAttributes>();
    const auto bias = std::make_shared<TensorAttributes>();
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(node.attributes.get_y()->get_stride(), (std::vector<int64_t>{50176, 1, 1792, 64}));

    EXPECT_EQ(scale->get_dim(), (std::vector<int64_t>{1, 64, 28, 28}));
    EXPECT_EQ(scale->get_stride(), (std::vector<int64_t>{50176, 1, 1792, 64}));
    EXPECT_EQ(bias->get_dim(), (std::vector<int64_t>{1, 64, 28, 28}));
    EXPECT_EQ(bias->get_stride(), (std::vector<int64_t>{50176, 1, 1792, 64}));

    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{2, 1, 1, 1}));
    EXPECT_EQ(invVariance->get_dim(), (std::vector<int64_t>{2, 1, 1, 1}));
}

TEST(TestLayerNormNode, InferPropertiesNhwcScaleStridesMatchX)
{
    const auto x = makeTensor({4, 32, 16, 16}, {8192, 1, 512, 32});

    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    attrs.set_x(x);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());

    const auto scale = std::make_shared<TensorAttributes>();
    const auto bias = std::make_shared<TensorAttributes>();
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(scale->get_dim(), (std::vector<int64_t>{1, 32, 16, 16}));
    EXPECT_EQ(scale->get_stride(), (std::vector<int64_t>{8192, 1, 512, 32}));
    EXPECT_EQ(bias->get_dim(), (std::vector<int64_t>{1, 32, 16, 16}));
    EXPECT_EQ(bias->get_stride(), (std::vector<int64_t>{8192, 1, 512, 32}));
}

TEST(TestLayerNormNode, InferPropertiesSetsNormalizedDimCount)
{
    const auto x = makeTensor({2, 3, 5, 7}, {105, 35, 7, 1});

    const auto scale = makeTensor({1, 3, 5, 7}, {105, 35, 7, 1});
    const auto bias = makeTensor({1, 3, 5, 7}, {105, 35, 7, 1});

    auto attrs = makeMinimalAttrs(x);
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 3);
}

TEST(TestLayerNormNode, InferPropertiesSetsAmbiguousNormalizedDimCount)
{
    const auto x = makeTensor({2, 1, 5, 7}, {35, 35, 7, 1});

    const auto scale = makeTensor({1, 1, 5, 7}, {35, 35, 7, 1});
    const auto bias = makeTensor({1, 1, 5, 7}, {35, 35, 7, 1});

    auto attrs = makeMinimalAttrs(x);
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 2);
}

TEST(TestLayerNormNode, InferPropertiesSetsNormalizedDimCountWithAlternativeLayoutConvention)
{
    const auto x = makeTensor({2, 3, 5, 7}, {105, 35, 7, 1});

    const auto scale = makeTensor({3, 5, 7}, {35, 7, 1});
    const auto bias = makeTensor({3, 5, 7}, {35, 7, 1});

    auto attrs = makeMinimalAttrs(x);
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 3);
}

TEST(TestLayerNormNode, InferPropertiesSetsNormalizedDimCountForRankReducedAllOnesScale)
{
    // x and scale all-ones, scale rank below rank(x): the scale equals x's own trailing
    // dims (both all 1s), so normalizedDimCount takes the scale's rank directly (rule 2 of
    // deriveLayernormNormalizedDimCount). Mirrors test_sdk's layer-norm backward graphs (x
    // [1,1,1,1], scale [1,1,1]), which develop accepted via k = scale rank; the PR's
    // right-aligned-only rule previously defaulted this case to k = 1 and rejected the
    // (also rank-reduced) saved-stats tensors.
    const auto x = makeTensor({1, 1, 1, 1});

    const auto scale = makeTensor({1, 1, 1});
    const auto bias = makeTensor({1, 1, 1});

    auto attrs = makeMinimalAttrs(x);
    attrs.set_scale(scale);
    attrs.set_bias(bias);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 3);
}

TEST(TestLayerNormNode, InferPropertiesStatsSkippedInInferenceMode)
{
    const auto x = makeTensor({32, 512}, {512, 1});
    auto attrs = makeMinimalAttrs(x);

    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_TRUE(mean->get_dim().empty());
    EXPECT_TRUE(invVariance->get_dim().empty());
}

TEST(TestLayerNormNode, InferPropertiesSetsMeanShape)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const auto mean = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    const auto dims = mean->get_dim();
    EXPECT_FALSE(dims.empty());
}

TEST(TestLayerNormNode, InferPropertiesSetsInvVarianceShape)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    const auto dims = invVariance->get_dim();
    EXPECT_FALSE(dims.empty());
}

TEST(TestLayerNormNode, InferPropertiesPreservesExplicitOutputShape)
{
    const auto x = makeTensor({32, 512});

    LayernormAttributes attrs;
    attrs.set_x(x);
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const auto y = std::make_shared<TensorAttributes>();
    y->set_dim({32, 512});
    y->set_stride({512, 1});
    attrs.set_y(y);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(y->get_dim(), (std::vector<int64_t>{32, 512}));
    EXPECT_EQ(y->get_stride(), (std::vector<int64_t>{512, 1}));
}

TEST(TestLayerNormNode, PreValidateFailsXWithNoDimensions)
{
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    attrs.set_x(std::make_shared<TensorAttributes>());

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestLayerNormNode, PreValidateFailsEpsilonNotScalar)
{
    const auto x = makeTensor({32, 512});
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    attrs.set_x(x);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    // Epsilon with more than one element.
    // set_value must be called before set_dim because set_value resets dim to {1}.
    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    epsilon->set_dim({2});
    attrs.set_epsilon(epsilon);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestLayerNormNode, PreValidateFailsEpsilonNotPassByValue)
{
    const auto x = makeTensor({32, 512});
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    attrs.set_x(x);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    attrs.set_epsilon(epsilon);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestLayerNormNode, PreValidateFailsEpsilonWithNoDimensions)
{
    const auto x = makeTensor({32, 512});
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    attrs.set_x(x);
    attrs.set_y(std::make_shared<TensorAttributes>());
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    attrs.set_epsilon(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, PreValidateFailsXYShapeMismatch)
{
    const auto x = makeTensor({32, 512});
    LayernormAttributes attrs;
    attrs.set_forward_phase(NormFwdPhase::INFERENCE);
    attrs.set_x(x);
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);

    const auto y = makeTensor({32, 256});
    attrs.set_y(y);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE);
}

TEST(TestLayerNormNode, PreValidateAcceptsScaleWithNoDimensions)
{
    // infer_properties_node() fills the scale dims with [1, 512]
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_scale(std::make_shared<TensorAttributes>());
    attrs.set_bias(makeTensor({1, 512}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateAcceptsBiasWithNoDimensions)
{
    // infer_properties_node() fills the bias dims with [1, 512]
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_scale(makeTensor({1, 512}));
    attrs.set_bias(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsBiasNotMatchingInferredScale)
{
    // The unset scale is inferred as [1, 512], which a rank-reduced bias [512] does not match
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_scale(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
    EXPECT_NE(err.err_msg.find("inferred"), std::string::npos) << err.err_msg;
}

// Fails if the `setTensor->get_dim() != inferredAffineDims` check is removed.
TEST(TestLayerNormNode, PreValidateFailsScaleNotMatchingInferredBias)
{
    // The unset bias is inferred as [1, 512], which a rank-reduced scale [512] does not match
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_bias(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
    EXPECT_NE(err.err_msg.find("dims inferred from x for the unset bias tensor"), std::string::npos)
        << err.err_msg;
}

TEST(TestLayerNormNode, ValidateInfersUnsetScaleAndBias)
{
    // pre_validate_node() then infer_properties_node(), the order validate() runs them in
    const auto x = makeTensor({32, 512}, {512, 1});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    const auto scale = std::make_shared<TensorAttributes>();
    const auto bias = std::make_shared<TensorAttributes>();
    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_scale(scale);
    attrs.set_bias(bias);
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    auto err = node.pre_validate_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;
    err = node.infer_properties_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(scale->get_dim(), (std::vector<int64_t>{1, 512}));
    EXPECT_EQ(bias->get_dim(), (std::vector<int64_t>{1, 512}));
    EXPECT_EQ(scale->get_stride(), (std::vector<int64_t>{512, 1}));
    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{32, 1}));
    EXPECT_EQ(invVariance->get_dim(), (std::vector<int64_t>{32, 1}));

    err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, ValidateInfersUnsetScaleAndBiasFromExplicitNormalizedDimCount)
{
    // With normalized_dim_count 2, x [2, 3, 5, 7] gives scale and bias [1, 1, 5, 7]; the
    // cuDNN form [1, 3, 5, 7] would conflict with the count
    const auto x = makeTensor({2, 3, 5, 7}, {105, 35, 7, 1});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    attrs.set_normalized_dim_count(2);
    const auto scale = std::make_shared<TensorAttributes>();
    const auto bias = std::make_shared<TensorAttributes>();
    const auto mean = std::make_shared<TensorAttributes>();
    attrs.set_scale(scale);
    attrs.set_bias(bias);
    attrs.set_mean(mean);
    attrs.set_inv_variance(std::make_shared<TensorAttributes>());

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    auto err = node.pre_validate_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;
    err = node.infer_properties_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(scale->get_dim(), (std::vector<int64_t>{1, 1, 5, 7}));
    EXPECT_EQ(bias->get_dim(), (std::vector<int64_t>{1, 1, 5, 7}));
    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 2);
    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{2, 3, 1, 1}));

    err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, InferPropertiesFailsMissingX)
{
    LayernormAttributes attrs;
    attrs.set_y(std::make_shared<TensorAttributes>());

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, InferPropertiesFailsMissingY)
{
    const auto x = makeTensor({32, 512});
    LayernormAttributes attrs;
    attrs.set_x(x);

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_dim({1});
    epsilon->set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);
    attrs.set_epsilon(epsilon);
    attrs.set_scale(makeTensor({512}));
    attrs.set_bias(makeTensor({512}));

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::ATTRIBUTE_NOT_SET);
}

TEST(TestLayerNormNode, InferPropertiesCopiesStridesFromX)
{
    const auto x = makeTensor({32, 512}, {512, 1});
    auto attrs = makeMinimalAttrs(x);
    const auto y = attrs.get_y();

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(y->get_dim(), (std::vector<int64_t>{32, 512}));
    EXPECT_EQ(y->get_stride(), (std::vector<int64_t>{512, 1}));
}

TEST(TestLayerNormNode, InferPropertiesMeanStrideFromXStrideOrder)
{
    const auto x = makeTensor({32, 512}, {512, 1});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const auto mean = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{32, 1}));
    EXPECT_FALSE(mean->get_stride().empty());
}

TEST(TestLayerNormNode, InferPropertiesInvVarianceStrideFromXStrideOrder)
{
    const auto x = makeTensor({32, 512}, {512, 1});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(invVariance->get_dim(), (std::vector<int64_t>{32, 1}));
    EXPECT_FALSE(invVariance->get_stride().empty());
}

TEST(TestLayerNormNode, InferPropertiesPreservesExplicitMeanDims)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const auto mean = std::make_shared<TensorAttributes>();
    mean->set_dim({32});
    attrs.set_mean(mean);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{32}));
    EXPECT_FALSE(mean->get_stride().empty());
}

TEST(TestLayerNormNode, InferPropertiesPreservesExplicitStatStrides)
{
    const auto x = makeTensor({32, 512});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const auto mean = std::make_shared<TensorAttributes>();
    mean->set_dim({32, 1});
    mean->set_stride({1, 1});
    attrs.set_mean(mean);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{32, 1}));
    EXPECT_EQ(mean->get_stride(), (std::vector<int64_t>{1, 1}));
}

TEST(TestLayerNormNode, InferPropertiesSetsBothMeanAndInvVariance)
{
    const auto x = makeTensor({32, 512}, {512, 1});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.infer_properties_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_FALSE(mean->get_dim().empty());
    EXPECT_FALSE(mean->get_stride().empty());
    EXPECT_FALSE(invVariance->get_dim().empty());
    EXPECT_FALSE(invVariance->get_stride().empty());
}

TEST(TestLayerNormNode, PreValidateFailsScaleTrailingDimMismatch)
{
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({4, 6, 8, 8}, {1, 6, 8, 4}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsRankReducedScaleMismatch)
{
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({2, 5, 7}, {8}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsAllOnesScaleOnNonUnitX)
{
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({4, 6, 8, 8}, {1, 1, 1, 1}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsStatsBatchExtentMismatch)
{
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({4, 6, 8, 8}, {1, 6, 8, 8}, {2, 1, 1, 1}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsStatsNotOneOnNormalizedDims)
{
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({4, 6, 8, 8}, {1, 6, 8, 8}, {4, 6, 1, 1}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsRankReducedScaleStatsMissingBatchDim)
{
    // x [B, S, D] with scale [D] has batch dims [B, S]
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({2, 5, 7}, {7}, {2, 1, 1}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsStatsRankAboveX)
{
    // x [B, S, D] with scale [D]: statistics have rank 2 or 3
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({2, 5, 7}, {7}, {2, 5, 1, 1}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsStatsRankBetweenBatchDimsAndX)
{
    // x [N, C, H, W] with scale [1, C, H, W]: statistics have rank 1 or 4
    const GraphAttributes graphAttrs;
    const LayerNormNode node(makeShapedAttrs({4, 6, 8, 8}, {1, 6, 8, 8}, {4, 1, 1}), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateFailsNormalizedDimCountOutOfRange)
{
    const GraphAttributes graphAttrs;
    for(const int64_t count : {int64_t{-1}, int64_t{5}})
    {
        auto attrs = makeShapedAttrs({4, 6, 8, 8}, {1, 6, 8, 8});
        attrs.set_normalized_dim_count(count);
        const LayerNormNode node(std::move(attrs), graphAttrs);
        const auto err = node.pre_validate_node();
        EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << "count " << count;
    }
}

TEST(TestLayerNormNode, PreValidateFailsNormalizedDimCountConflictingWithScale)
{
    // A count of 1 leaves the scale's non-1 channel dim before the normalized dims
    auto attrs = makeShapedAttrs({4, 8, 1, 1}, {1, 8, 1, 1});
    attrs.set_normalized_dim_count(1);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
    EXPECT_NE(err.err_msg.find("normalized_dim_count 1"), std::string::npos) << err.err_msg;
}

TEST(TestLayerNormNode, InferPropertiesRankReducedScaleInfersStatsPerRow)
{
    // x [B, S, D] with scale [D]: one statistic per row, B * S rows
    auto attrs = makeShapedAttrs({2, 5, 7}, {7});
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    auto err = node.infer_properties_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 1);
    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{2, 5, 1}));
    EXPECT_EQ(invVariance->get_dim(), (std::vector<int64_t>{2, 5, 1}));

    err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, NormalizedDimCountSpansUnitDimsAfterFirstNormalizedDim)
{
    struct Case
    {
        std::vector<int64_t> xDims;
        std::vector<int64_t> scaleDims;
        std::vector<int64_t> statsDims;
    };
    const std::vector<Case> cases = {{{4, 16, 1, 1}, {1, 16, 1, 1}, {4, 1, 1, 1}},
                                     {{2, 3, 1, 129}, {1, 3, 1, 129}, {2, 1, 1, 1}}};

    for(const auto& testCase : cases)
    {
        auto attrs = makeShapedAttrs(testCase.xDims, testCase.scaleDims);
        attrs.set_forward_phase(NormFwdPhase::TRAINING);
        const auto mean = std::make_shared<TensorAttributes>();
        const auto invVariance = std::make_shared<TensorAttributes>();
        attrs.set_mean(mean);
        attrs.set_inv_variance(invVariance);

        const GraphAttributes graphAttrs;
        LayerNormNode node(std::move(attrs), graphAttrs);
        auto err = node.pre_validate_node();
        ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

        err = node.infer_properties_node();
        ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;
        EXPECT_EQ(node.attributes.get_normalized_dim_count(), 3);
        EXPECT_EQ(mean->get_dim(), testCase.statsDims);
        EXPECT_EQ(invVariance->get_dim(), testCase.statsDims);

        err = node.pre_validate_node();
        EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
    }
}

TEST(TestLayerNormNode, InferPropertiesRightAlignsLowerRankScaleWithLeadingOnes)
{
    // x [2, 3, 4, 5] with scale/bias [1, 5]: right-aligned to [1, 1, 1, 5], the first non-1
    // dim is the last one, so k = 1 and stats keep the batch dims with the last dim set to 1.
    // Develop previously compared the scale's own leading 1 against x's extent 4 and rejected
    // this valid graph.
    auto attrs = makeShapedAttrs({2, 3, 4, 5}, {1, 5});
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    auto err = node.pre_validate_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

    err = node.infer_properties_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;
    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 1);
    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{2, 3, 4, 1}));
    EXPECT_EQ(invVariance->get_dim(), (std::vector<int64_t>{2, 3, 4, 1}));

    err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateAcceptsRankReducedScaleEqualToXTrailingDimsWithBatchStats)
{
    // x [2, 1, 14, 14] with scale/bias [1, 14, 14]: the scale equals x's own trailing 3
    // dims, so normalizedDimCount takes the scale's rank directly (rule 2), k = 3, and the
    // mean/inv_variance [2] (batch dims only) are valid. The right-aligned-only rule
    // previously inferred k = 2 (the first non-1 padded dim is at index 2) and rejected
    // these rank-1 saved statistics.
    auto attrs = makeShapedAttrs({2, 1, 14, 14}, {1, 14, 14}, {2});

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, PreValidateAcceptsLowerRankScaleCoveringOnlyXUnitDim)
{
    // x [2, 3, 4, 1]: a scale of [1, 1] does not equal x's trailing 2 dims ([4, 1]), so
    // rule 2 does not apply; right-aligning to [1, 1, 1, 1] and scanning for a non-1 dim
    // (rule 3) finds none, so k stays at its default of 1 and the graph is accepted, the
    // same as the already-accepted full-rank [1] and [1, 1, 1, 1] scales.
    for(const std::vector<int64_t>& scaleDims :
        {std::vector<int64_t>{1, 1}, std::vector<int64_t>{1}, std::vector<int64_t>{1, 1, 1, 1}})
    {
        auto attrs = makeShapedAttrs({2, 3, 4, 1}, scaleDims);
        const GraphAttributes graphAttrs;
        const LayerNormNode node(std::move(attrs), graphAttrs);
        const auto err = node.pre_validate_node();
        EXPECT_EQ(err.code, error_code_t::OK)
            << "scale rank " << scaleDims.size() << ": " << err.err_msg;
    }
}

TEST(TestLayerNormNode, PreValidateFailsChannelsFirstScale)
{
    // x [N, C, H, W] with scale [1, C, 1, 1] (channels-first layout) derives k = 3 and is
    // rejected: the normalized dims must be trailing, and no provider normalizes axis 1 alone.
    auto attrs = makeShapedAttrs({2, 6, 8, 8}, {1, 6, 1, 1});
    attrs.set_forward_phase(NormFwdPhase::TRAINING);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
}

// makeShapedAttrs gives mean and inv_variance the same stats dims, so a deleted inv_variance
// check would stay hidden behind the mean check failing first; this gives mean a valid shape
// and only inv_variance a bad one.
TEST(TestLayerNormNode, PreValidateFailsInvVarianceWithValidMean)
{
    auto attrs = makeShapedAttrs({4, 6, 8, 8}, {1, 6, 8, 8});
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    attrs.set_mean(makeTensor({4, 1, 1, 1}));
    attrs.set_inv_variance(makeTensor({4, 6, 1, 1}));

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);
    const auto err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::INVALID_VALUE) << err.err_msg;
    EXPECT_NE(err.err_msg.find("Inverse variance"), std::string::npos) << err.err_msg;
}

// normalized_dim_count equal to rank(x) is the accepting boundary of
// deriveLayernormNormalizedDimCount's explicitCount > rank check; changing it to >= would
// reject this.
TEST(TestLayerNormNode, PreValidateAcceptsNormalizedDimCountEqualToRank)
{
    auto attrs = makeShapedAttrs({2, 3, 5, 7}, {2, 3, 5, 7});
    attrs.set_normalized_dim_count(4);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    auto err = node.pre_validate_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

    err = node.infer_properties_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;
    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{1, 1, 1, 1}));
    EXPECT_EQ(invVariance->get_dim(), (std::vector<int64_t>{1, 1, 1, 1}));

    err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

// Same boundary as above, with scale/bias dims unset so infer_properties_node derives them
// from normalized_dim_count alone: k == rank(x) leaves no leading 1s to prepend, so scale and
// bias infer to x's own dims, and the stats still collapse to [1, 1, 1, 1].
TEST(TestLayerNormNode, PreValidateAcceptsNormalizedDimCountEqualToRankWithUnsetScale)
{
    const auto x = makeTensor({2, 3, 5, 7}, {105, 35, 7, 1});
    auto attrs = makeMinimalAttrs(x);
    attrs.set_forward_phase(NormFwdPhase::TRAINING);
    attrs.set_normalized_dim_count(4);
    const auto scale = std::make_shared<TensorAttributes>();
    const auto bias = std::make_shared<TensorAttributes>();
    const auto mean = std::make_shared<TensorAttributes>();
    const auto invVariance = std::make_shared<TensorAttributes>();
    attrs.set_scale(scale);
    attrs.set_bias(bias);
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    LayerNormNode node(std::move(attrs), graphAttrs);
    auto err = node.pre_validate_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;

    err = node.infer_properties_node();
    ASSERT_EQ(err.code, error_code_t::OK) << err.err_msg;
    EXPECT_EQ(scale->get_dim(), (std::vector<int64_t>{2, 3, 5, 7}));
    EXPECT_EQ(bias->get_dim(), (std::vector<int64_t>{2, 3, 5, 7}));
    EXPECT_EQ(node.attributes.get_normalized_dim_count(), 4);
    EXPECT_EQ(mean->get_dim(), (std::vector<int64_t>{1, 1, 1, 1}));
    EXPECT_EQ(invVariance->get_dim(), (std::vector<int64_t>{1, 1, 1, 1}));

    err = node.pre_validate_node();
    EXPECT_EQ(err.code, error_code_t::OK) << err.err_msg;
}

TEST(TestLayerNormNode, GatherHipdnnTensors)
{
    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1).set_name("X");

    const auto y = std::make_shared<TensorAttributes>();
    y->set_uid(2).set_name("Y");

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(3).set_name("Scale");

    const auto bias = std::make_shared<TensorAttributes>();
    bias->set_uid(4).set_name("Bias");

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_uid(5).set_name("Epsilon").set_value(
        hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);

    const auto mean = std::make_shared<TensorAttributes>();
    mean->set_uid(6).set_name("Mean");

    const auto invVariance = std::make_shared<TensorAttributes>();
    invVariance->set_uid(7).set_name("InvVariance");

    LayernormAttributes attrs;
    attrs.set_x(x);
    attrs.set_y(y);
    attrs.set_scale(scale);
    attrs.set_bias(bias);
    attrs.set_epsilon(epsilon);
    attrs.set_mean(mean);
    attrs.set_inv_variance(invVariance);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);

    hipdnn_frontend::detail::OrderedTensorSet allTensors;
    node.gather_hipdnn_tensors(allTensors);

    EXPECT_TRUE(allTensors.find(x) != allTensors.end());
    EXPECT_TRUE(allTensors.find(y) != allTensors.end());
    EXPECT_TRUE(allTensors.find(scale) != allTensors.end());
    EXPECT_TRUE(allTensors.find(bias) != allTensors.end());
    EXPECT_TRUE(allTensors.find(epsilon) != allTensors.end());
    EXPECT_TRUE(allTensors.find(mean) != allTensors.end());
    EXPECT_TRUE(allTensors.find(invVariance) != allTensors.end());
    EXPECT_EQ(allTensors.size(), 7u);
}

TEST(TestLayerNormNode, GatherHipdnnTensorsRequired)
{
    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(1);

    const auto y = std::make_shared<TensorAttributes>();
    y->set_uid(2);

    const auto scale = std::make_shared<TensorAttributes>();
    scale->set_uid(3);

    const auto bias = std::make_shared<TensorAttributes>();
    bias->set_uid(4);

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_uid(5).set_value(hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON);

    LayernormAttributes attrs;
    attrs.set_x(x);
    attrs.set_y(y);
    attrs.set_scale(scale);
    attrs.set_bias(bias);
    attrs.set_epsilon(epsilon);

    const GraphAttributes graphAttrs;
    const LayerNormNode node(std::move(attrs), graphAttrs);

    hipdnn_frontend::detail::OrderedTensorSet allTensors;
    node.gather_hipdnn_tensors(allTensors);

    EXPECT_TRUE(allTensors.find(x) != allTensors.end());
    EXPECT_TRUE(allTensors.find(y) != allTensors.end());
    EXPECT_TRUE(allTensors.find(scale) != allTensors.end());
    EXPECT_TRUE(allTensors.find(bias) != allTensors.end());
    EXPECT_TRUE(allTensors.find(epsilon) != allTensors.end());
    EXPECT_EQ(allTensors.size(), 5u);
}

TEST(TestLayerNormNode, GetNodeTypeReturnsLayerNorm)
{
    const GraphAttributes graphAttrs;
    const LayerNormNode node(LayernormAttributes{}, graphAttrs);
    EXPECT_EQ(node.getNodeType(), NodeType::LAYER_NORM);
}
