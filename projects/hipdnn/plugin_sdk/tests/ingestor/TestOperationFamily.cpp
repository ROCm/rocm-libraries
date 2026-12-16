// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include <flatbuffers/flatbuffers.h>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/OperationFamily.hpp>

/**
 * @file TestOperationFamily.cpp
 * @brief The `operations` vocabulary (RFC 0028 § 2.3) and the operation masks a provider gates
 * an engine with (RFC 0028 § 4.1).
 */
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using hipdnn_plugin_sdk::ingestor::detail::intersects;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace flatbuffer_utilities = hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using data_objects::DataType;
using data_objects::EnumNameNodeAttributes;
using data_objects::EnumValuesNodeAttributes;
using data_objects::NodeAttributes;

/// RFC 0028 § 2.3, written out so the SDK table is checked against the RFC rather than
/// against itself.
const std::map<std::string, NodeAttributes>& rfcVocabulary()
{
    static const std::map<std::string, NodeAttributes> s_vocabulary{
        {"batchnorm", NodeAttributes::BatchnormAttributes},
        {"batchnorm_bwd", NodeAttributes::BatchnormBackwardAttributes},
        {"batchnorm_inference", NodeAttributes::BatchnormInferenceAttributes},
        {"batchnorm_inference_variance_ext",
         NodeAttributes::BatchnormInferenceAttributesVarianceExt},
        {"block_scale_dequantize", NodeAttributes::BlockScaleDequantizeAttributes},
        {"block_scale_quantize", NodeAttributes::BlockScaleQuantizeAttributes},
        {"convolution", NodeAttributes::ConvolutionFwdAttributes},
        {"convolution_bwd_data", NodeAttributes::ConvolutionBwdAttributes},
        {"convolution_bwd_filter", NodeAttributes::ConvolutionWrwAttributes},
        {"custom_op", NodeAttributes::CustomOpAttributes},
        {"gdn", NodeAttributes::GdnAttributes},
        {"kda", NodeAttributes::KdaAttributes},
        {"layernorm", NodeAttributes::LayernormAttributes},
        {"layernorm_bwd", NodeAttributes::LayernormBackwardAttributes},
        {"matmul", NodeAttributes::MatmulAttributes},
        {"moe_grouped_matmul", NodeAttributes::MoeGroupedMatmulAttributes},
        {"moe_grouped_matmul_bwd", NodeAttributes::MoeGroupedMatmulBwdAttributes},
        {"pointwise", NodeAttributes::PointwiseAttributes},
        {"reduction", NodeAttributes::ReductionAttributes},
        {"resample", NodeAttributes::ResampleFwdAttributes},
        {"resample_bwd", NodeAttributes::ResampleBwdAttributes},
        {"rmsnorm", NodeAttributes::RMSNormAttributes},
        {"rmsnorm_bwd", NodeAttributes::RMSNormBackwardAttributes},
        {"sdpa", NodeAttributes::SdpaAttributes},
        {"sdpa_bwd", NodeAttributes::SdpaBackwardAttributes},
    };
    return s_vocabulary;
}

constexpr auto MAX_ARM = static_cast<uint8_t>(NodeAttributes::MAX);

/// The mask holding exactly @p arms, built without the code under test.
OperationMask maskOf(std::initializer_list<NodeAttributes> arms)
{
    OperationMask mask;
    for(const auto arm : arms)
    {
        mask.set(static_cast<size_t>(arm));
    }
    return mask;
}

OperationMask anyMask()
{
    return OperationMask{}.set();
}

EngineDescriptor taggedEngine(std::vector<std::string> operations)
{
    EngineDescriptor engine{};
    engine.name = "test:operation_family";
    engine.operations = std::move(operations);
    return engine;
}

std::vector<uint8_t> tagsOf(const std::vector<NodeAttributes>& arms)
{
    std::vector<uint8_t> tags;
    tags.reserve(arms.size());
    for(const auto arm : arms)
    {
        tags.push_back(static_cast<uint8_t>(arm));
    }
    return tags;
}

/// A graph that carries only its nodes' `NodeAttributes` tags, each over an empty attributes
/// table. A raw tag may lie above `NodeAttributes::MAX`, as one serialized by a newer build
/// does. TestGraph (KernelIngestorTestFixtures.hpp) holds no nodes, so it cannot serve here.
class NodeTagGraph : public flatbuffer_utilities::IGraph
{
public:
    explicit NodeTagGraph(const std::vector<uint8_t>& tags)
    {
        flatbuffers::FlatBufferBuilder builder;
        std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
        for(const auto tag : tags)
        {
            const auto type = static_cast<NodeAttributes>(tag);
            flatbuffers::Offset<void> attributes;
            if(type != NodeAttributes::NONE)
            {
                const auto start = builder.StartTable();
                attributes = flatbuffers::Offset<void>(builder.EndTable(start));
            }
            nodes.push_back(
                data_objects::CreateNode(builder, 0, DataType::FLOAT, type, attributes));
        }
        const auto nodeVector = builder.CreateVector(nodes);
        data_objects::GraphBuilder graph(builder);
        graph.add_nodes(nodeVector);
        builder.Finish(graph.Finish());
        _buffer = builder.Release();
        _graph = flatbuffers::GetRoot<data_objects::Graph>(_buffer.data());
    }

    const data_objects::Graph& getGraph() const override
    {
        return *_graph;
    }

    bool isValid() const override
    {
        return true;
    }

    uint32_t nodeCount() const override
    {
        return _graph->nodes() == nullptr ? 0 : _graph->nodes()->size();
    }

    bool hasOnlySupportedAttributes(std::set<NodeAttributes> /*supported*/) const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

    const data_objects::Node& getNode(uint32_t index) const override
    {
        return *_graph->nodes()->Get(index);
    }

    const flatbuffer_utilities::INodeWrapper& getNodeWrapper(uint32_t /*index*/) const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

    const std::vector<std::unique_ptr<flatbuffer_utilities::INodeWrapper>>&
        nodeWrappers() const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

    const std::unordered_map<int64_t, const data_objects::TensorAttributes*>&
        getTensorMap() const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

private:
    flatbuffers::DetachedBuffer _buffer;
    const data_objects::Graph* _graph = nullptr;
};

/// graphOperationMask of a NodeTagGraph holding @p arms.
OperationMask graphMaskOf(const std::vector<NodeAttributes>& arms)
{
    return graphOperationMask(NodeTagGraph(tagsOf(arms)));
}

} // namespace

// The vocabulary.

TEST(TestOperationFamily, TableEqualsTheRfc0028Vocabulary)
{
    std::map<std::string, NodeAttributes> table;
    for(const auto& family : OPERATION_FAMILIES)
    {
        EXPECT_TRUE(table.emplace(std::string(family.opcode), family.arm).second)
            << "opcode '" << family.opcode << "' is listed twice";
    }
    EXPECT_EQ(table, rfcVocabulary());
}

// Cross-checks operationOpcode and findOperationArm against EnumValuesNodeAttributes(): every
// arm but NONE has exactly one opcode, and the opcode maps back to it.
TEST(TestOperationFamily, EveryNodeAttributesArmHasExactlyOneOpcode)
{
    size_t arms = 0;
    for(const auto arm : EnumValuesNodeAttributes())
    {
        if(arm == NodeAttributes::NONE)
        {
            continue;
        }
        SCOPED_TRACE(EnumNameNodeAttributes(arm));
        ++arms;
        const auto opcode = operationOpcode(arm);
        ASSERT_FALSE(opcode.empty()) << "NodeAttributes arm has no opcode in OPERATION_FAMILIES";
        const auto found = findOperationArm(opcode);
        ASSERT_TRUE(found.has_value());
        EXPECT_EQ(*found, arm);
        EXPECT_EQ(std::count_if(OPERATION_FAMILIES.begin(),
                                OPERATION_FAMILIES.end(),
                                [arm](const OperationFamily& family) { return family.arm == arm; }),
                  1);
    }
    EXPECT_EQ(arms, static_cast<size_t>(MAX_ARM));
    EXPECT_EQ(OPERATION_FAMILIES.size(), arms);
}

TEST(TestOperationFamily, NoneHasNoOpcode)
{
    EXPECT_TRUE(operationOpcode(NodeAttributes::NONE).empty());
    for(const auto& family : OPERATION_FAMILIES)
    {
        EXPECT_NE(family.arm, NodeAttributes::NONE) << family.opcode;
    }
}

TEST(TestOperationFamily, OpcodesFollowTheNamingRules)
{
    ASSERT_FALSE(OPERATION_FAMILIES.empty());
    const std::regex snakeCase("^[a-z][a-z0-9]*(_[a-z0-9]+)*$");
    std::set<std::string> folded;
    for(const auto& family : OPERATION_FAMILIES)
    {
        const std::string opcode(family.opcode);
        EXPECT_TRUE(std::regex_match(opcode, snakeCase)) << opcode;
        std::string lower = opcode;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        EXPECT_TRUE(folded.insert(lower).second) << opcode << " repeats case-insensitively";
    }
}

// Absence of the key is the only wildcard; no opcode spells it, and a near miss is not an
// opcode.
TEST(TestOperationFamily, FindsNoArmForAStringOutsideTheVocabulary)
{
    for(const std::string_view text :
        {"*", "", "none", "NONE", "SDPA", "Sdpa", "convolution_fwd", "rms_norm", " sdpa", "sdpa "})
    {
        EXPECT_FALSE(findOperationArm(text).has_value()) << "'" << text << "'";
    }
}

// The operation mask of a graph.

namespace
{

struct GraphMaskCase
{
    std::string name;
    std::vector<NodeAttributes> nodes;
    OperationMask expected;
};

class TestOperationFamilyGraphMask : public ::testing::TestWithParam<GraphMaskCase>
{
};

} // namespace

TEST_P(TestOperationFamilyGraphMask, HoldsTheArmOfEveryNode)
{
    const NodeTagGraph graph(tagsOf(GetParam().nodes));

    const auto mask = graphOperationMask(graph);

    EXPECT_EQ(mask, GetParam().expected) << mask.to_string();
}

INSTANTIATE_TEST_SUITE_P(
    Representative,
    TestOperationFamilyGraphMask,
    ::testing::Values(GraphMaskCase{"SdpaForward",
                                    {NodeAttributes::SdpaAttributes},
                                    maskOf({NodeAttributes::SdpaAttributes})},
                      GraphMaskCase{"SdpaBackward",
                                    {NodeAttributes::SdpaBackwardAttributes},
                                    maskOf({NodeAttributes::SdpaBackwardAttributes})},
                      GraphMaskCase{"ConvolutionForward",
                                    {NodeAttributes::ConvolutionFwdAttributes},
                                    maskOf({NodeAttributes::ConvolutionFwdAttributes})},
                      GraphMaskCase{"ConvolutionBackwardData",
                                    {NodeAttributes::ConvolutionBwdAttributes},
                                    maskOf({NodeAttributes::ConvolutionBwdAttributes})},
                      GraphMaskCase{"ConvolutionBackwardFilter",
                                    {NodeAttributes::ConvolutionWrwAttributes},
                                    maskOf({NodeAttributes::ConvolutionWrwAttributes})},
                      // Conv + bias + activation: the repeated pointwise arm is one bit.
                      GraphMaskCase{"FusedConvolutionPointwise",
                                    {NodeAttributes::ConvolutionFwdAttributes,
                                     NodeAttributes::PointwiseAttributes,
                                     NodeAttributes::PointwiseAttributes},
                                    maskOf({NodeAttributes::ConvolutionFwdAttributes,
                                            NodeAttributes::PointwiseAttributes})}),
    [](const ::testing::TestParamInfo<GraphMaskCase>& info) { return info.param.name; });

TEST(TestOperationFamily, AGraphWithNoNodesHasAnEmptyMask)
{
    const NodeTagGraph graph(std::vector<uint8_t>{});

    EXPECT_TRUE(graphOperationMask(graph).none());
}

// RFC 0028 § 2.1: a node this build cannot classify sets no specific bit. It makes the
// graph match every tagged engine, so each engine's own isApplicable decides.
TEST(TestOperationFamily, ANoneNodeMakesTheGraphMatchEveryTaggedEngine)
{
    for(const auto& nodes : std::vector<std::vector<NodeAttributes>>{
            {NodeAttributes::NONE}, {NodeAttributes::SdpaAttributes, NodeAttributes::NONE}})
    {
        const NodeTagGraph graph(tagsOf(nodes));

        const auto mask = graphOperationMask(graph);

        EXPECT_EQ(mask, anyMask()) << mask.to_string();
        for(const auto& [opcode, arm] : rfcVocabulary())
        {
            EXPECT_TRUE(intersects(engineOperationMask(taggedEngine({opcode})), mask)) << opcode;
        }
    }
}

// The tag is a runtime byte from a serialized graph. A value at or above the mask width
// must not reach a shift.
TEST(TestOperationFamily, AnArmAboveThisBuildMakesTheGraphMatchEveryTaggedEngine)
{
    for(const unsigned tag : {MAX_ARM + 1U, 63U, 64U, 65U, 255U})
    {
        SCOPED_TRACE(tag);
        for(const auto& tags : std::vector<std::vector<uint8_t>>{
                {static_cast<uint8_t>(tag)},
                {static_cast<uint8_t>(NodeAttributes::SdpaAttributes), static_cast<uint8_t>(tag)}})
        {
            const NodeTagGraph graph(tags);

            const auto mask = graphOperationMask(graph);

            EXPECT_EQ(mask, anyMask()) << mask.to_string();
            EXPECT_TRUE(intersects(engineOperationMask(taggedEngine({"matmul"})), mask));
            EXPECT_TRUE(intersects(engineOperationMask(taggedEngine({"convolution"})), mask));
        }
    }
}

// The operation mask of an engine, and the gate.

TEST(TestOperationFamily, AnUntaggedEngineIsConsideredForEveryGraph)
{
    const auto engineMask = engineOperationMask(taggedEngine({}));

    EXPECT_EQ(engineMask, anyMask());
    // Including a graph whose mask is empty.
    EXPECT_TRUE(intersects(engineMask, graphMaskOf({})));
    EXPECT_TRUE(intersects(engineMask, graphMaskOf({NodeAttributes::SdpaAttributes})));
    EXPECT_TRUE(intersects(engineMask, OperationMask{}));
}

TEST(TestOperationFamily, ATaggedEngineHoldsExactlyItsArms)
{
    std::vector<std::string> every;
    OperationMask expected;
    for(const auto& [opcode, arm] : rfcVocabulary())
    {
        every.push_back(opcode);
        expected.set(static_cast<size_t>(arm));
    }

    EXPECT_EQ(engineOperationMask(taggedEngine({"convolution"})),
              maskOf({NodeAttributes::ConvolutionFwdAttributes}));
    // Tagged with the whole vocabulary, an engine still skips a graph no arm of which it
    // names: only an untagged engine is the "any" mask.
    const auto everyMask = engineOperationMask(taggedEngine(every));
    EXPECT_EQ(everyMask, expected);
    EXPECT_NE(everyMask, anyMask());
    EXPECT_FALSE(intersects(everyMask, OperationMask{}));
}

// The loader refuses a UED naming an unknown opcode, so only a hand-built descriptor reaches
// the mask with one; widening it to "any" would hide the mistake.
TEST(TestOperationFamily, RefusesAHandBuiltEngineNamingAnUnknownOpcode)
{
    // The std::invalid_argument message, or empty when nothing of that type is thrown.
    const auto refusal = [](const EngineDescriptor& engine) -> std::string {
        try
        {
            static_cast<void>(engineOperationMask(engine));
        }
        catch(const std::invalid_argument& error)
        {
            return error.what();
        }
        return {};
    };

    const auto convolution = refusal(taggedEngine({"sdpa", "convolution_fwd"}));
    EXPECT_NE(convolution.find("unknown operation 'convolution_fwd'"), std::string::npos)
        << "'" << convolution << "'";
    const auto wildcard = refusal(taggedEngine({"*"}));
    EXPECT_NE(wildcard.find("unknown operation '*'"), std::string::npos) << "'" << wildcard << "'";
}

// A Conv + bias engine is tagged `convolution` and is considered for any graph holding a
// convolution, whatever else the graph holds.
TEST(TestOperationFamily, ATaggedEngineIsConsideredOnlyForGraphsHoldingOneOfItsArms)
{
    const auto engineMask = engineOperationMask(taggedEngine({"convolution"}));

    EXPECT_TRUE(intersects(engineMask,
                           graphMaskOf({NodeAttributes::ConvolutionFwdAttributes,
                                        NodeAttributes::PointwiseAttributes})));
    EXPECT_TRUE(intersects(engineMask, graphMaskOf({NodeAttributes::ConvolutionFwdAttributes})));
    EXPECT_FALSE(intersects(engineMask, graphMaskOf({NodeAttributes::SdpaAttributes})));
    EXPECT_FALSE(intersects(engineMask, graphMaskOf({NodeAttributes::ConvolutionBwdAttributes})));
    EXPECT_FALSE(intersects(engineMask, graphMaskOf({})));
}

// Any-of presence: one listed arm in the graph is enough.
TEST(TestOperationFamily, AnEngineListingTwoArmsIsConsideredForAGraphHoldingEither)
{
    const auto engineMask = engineOperationMask(
        taggedEngine({"batchnorm_inference", "batchnorm_inference_variance_ext"}));

    EXPECT_TRUE(
        intersects(engineMask, graphMaskOf({NodeAttributes::BatchnormInferenceAttributes})));
    EXPECT_TRUE(intersects(engineMask,
                           graphMaskOf({NodeAttributes::BatchnormInferenceAttributesVarianceExt})));
    EXPECT_FALSE(intersects(engineMask, graphMaskOf({NodeAttributes::BatchnormAttributes})));
}

// `operations_match`: considered() under each match mode.

TEST(TestOperationFamily, AnEngineDefaultsToMatchingAny)
{
    EXPECT_EQ(EngineDescriptor{}.operationsMatch, OperationsMatch::ANY);
}

TEST(TestOperationFamily, AnUntaggedEngineIsConsideredUnderEitherMatch)
{
    const auto engineMask = engineOperationMask(taggedEngine({}));

    for(const auto match : {OperationsMatch::ANY, OperationsMatch::ONLY})
    {
        EXPECT_TRUE(considered(engineMask, match, graphMaskOf({})));
        EXPECT_TRUE(considered(engineMask, match, graphMaskOf({NodeAttributes::SdpaAttributes})));
        EXPECT_TRUE(considered(engineMask,
                               match,
                               graphMaskOf({NodeAttributes::ConvolutionFwdAttributes,
                                            NodeAttributes::PointwiseAttributes})));
    }
}

// ANY gives the verdict of detail::intersects() on every graph.
TEST(TestOperationFamily, MatchingAnyIsTheIntersection)
{
    const auto engineMask = engineOperationMask(taggedEngine({"convolution"}));

    for(const auto& graph :
        std::vector<OperationMask>{graphMaskOf({NodeAttributes::ConvolutionFwdAttributes}),
                                   graphMaskOf({NodeAttributes::ConvolutionFwdAttributes,
                                                NodeAttributes::PointwiseAttributes}),
                                   graphMaskOf({NodeAttributes::PointwiseAttributes}),
                                   graphMaskOf({NodeAttributes::SdpaAttributes}),
                                   graphMaskOf({}),
                                   anyMask()})
    {
        EXPECT_EQ(considered(engineMask, OperationsMatch::ANY, graph),
                  intersects(engineMask, graph))
            << graph.to_string();
    }
    EXPECT_TRUE(considered(engineMask,
                           OperationsMatch::ANY,
                           graphMaskOf({NodeAttributes::ConvolutionFwdAttributes,
                                        NodeAttributes::PointwiseAttributes})));
    EXPECT_FALSE(considered(
        engineMask, OperationsMatch::ANY, graphMaskOf({NodeAttributes::SdpaAttributes})));
}

// A standalone pointwise engine: `["pointwise"]` with `"only"`.
TEST(TestOperationFamily, MatchingOnlyNeedsEveryFamilyOfTheGraphListed)
{
    const auto engineMask = engineOperationMask(taggedEngine({"pointwise"}));

    EXPECT_TRUE(considered(
        engineMask, OperationsMatch::ONLY, graphMaskOf({NodeAttributes::PointwiseAttributes})));
    EXPECT_TRUE(considered(
        engineMask,
        OperationsMatch::ONLY,
        graphMaskOf({NodeAttributes::PointwiseAttributes, NodeAttributes::PointwiseAttributes})));
    EXPECT_FALSE(considered(engineMask,
                            OperationsMatch::ONLY,
                            graphMaskOf({NodeAttributes::PointwiseAttributes,
                                         NodeAttributes::ConvolutionFwdAttributes})));
    EXPECT_FALSE(considered(engineMask,
                            OperationsMatch::ONLY,
                            graphMaskOf({NodeAttributes::ConvolutionFwdAttributes})));
    EXPECT_FALSE(considered(engineMask, OperationsMatch::ONLY, graphMaskOf({})));
}

// A node this build cannot classify keeps the engine, so its own matcher decides.
TEST(TestOperationFamily, MatchingOnlyConsidersAGraphWithAnUnknownArm)
{
    const auto engineMask = engineOperationMask(taggedEngine({"pointwise"}));

    for(const auto& tags : std::vector<std::vector<uint8_t>>{
            {static_cast<uint8_t>(NodeAttributes::NONE)},
            {static_cast<uint8_t>(NodeAttributes::PointwiseAttributes),
             static_cast<uint8_t>(MAX_ARM + 1U)},
            {static_cast<uint8_t>(NodeAttributes::ConvolutionFwdAttributes),
             static_cast<uint8_t>(MAX_ARM + 1U)}})
    {
        const NodeTagGraph graph(tags);

        EXPECT_TRUE(considered(engineMask, OperationsMatch::ONLY, graphOperationMask(graph)));
    }
}

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
