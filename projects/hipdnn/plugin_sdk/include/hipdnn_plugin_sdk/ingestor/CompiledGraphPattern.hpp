// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_flatbuffers_sdk/data_objects/op_schema_registry_generated.h>
#include <hipdnn_plugin_sdk/ingestor/DescriptorJsonRules.hpp>
#include <hipdnn_plugin_sdk/ingestor/GraphPattern.hpp>

/// @file CompiledGraphPattern.hpp
/// @brief A `graph_match.nodes` pattern resolved against the op-schema registry (RFC 0020
///        §4.3.3).
///
/// Patterns compile once at load. Each pattern edge then points at the registry accessor
/// that reads its tensor uid, so matching a graph needs no string lookups.

namespace hipdnn_plugin_sdk::ingestor
{

namespace detail
{
struct CompiledGraphPatternAccess;

/// A pattern variable.
struct PatternVariable
{
    std::string name;
    /// No pattern node produces it, so it names a graph input bound by exactly one operand.
    bool graphInput = false;
    /// Bound with `?`. If the graph omits it, the match succeeds and publishes nothing for it.
    bool optional = false;
};

/// One opcode a pattern node may match, with its edges resolved.
struct CompiledPatternCandidate
{
    const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::OpSchema* schema = nullptr;
    /// Index-aligned with CompiledPatternNode::operandVariables.
    std::vector<const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::EdgeSchema*>
        operands;
    /// Index-aligned with CompiledPatternNode::resultVariables.
    std::vector<const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::EdgeSchema*> results;
    /// Optional edges the pattern does not name. A graph node that supplies one does not
    /// match.
    std::vector<const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::EdgeSchema*>
        unnamedOptionalEdges;
    /// Index-aligned with CompiledPatternNode::attributes.
    std::vector<const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::AttributeSchema*>
        attributes;
};

/// An attribute a pattern node publishes. Every candidate declares it with the same
/// value kind.
struct CompiledPatternAttribute
{
    /// `<node id>.<attribute>`.
    std::string token;
    bool optional = false;
};

struct CompiledPatternNode
{
    std::string id;
    /// Indices into CompiledGraphPatternAccess::variables(), one per named operand.
    std::vector<size_t> operandVariables;
    /// Indices into CompiledGraphPatternAccess::variables(), one per named result.
    std::vector<size_t> resultVariables;
    /// Attributes every candidate declares with the same kind.
    std::vector<CompiledPatternAttribute> attributes;
    /// In authored opcode order.
    std::vector<CompiledPatternCandidate> candidates;
};

} // namespace detail

class CompiledGraphPattern;

/// Parses @p nodes, the value of `graph_match.nodes`, and resolves it against the op-schema
/// registry. Grammar and well-formedness errors are reported before resolution errors.
/// @p where names the UED in every error.
/// @throws HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE) naming the UED, the
///         node, and the offending name or value.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
inline std::shared_ptr<const CompiledGraphPattern> compileGraphPattern(const nlohmann::json& nodes,
                                                                       const std::string& where);

/// A resolved pattern. It is immutable, so threads can share one instance. Integrators treat
/// a pattern as opaque: they compile it, share it, and compare it.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
class CompiledGraphPattern
{
public:
    /// The UED this pattern came from, for diagnostics.
    const std::string& where() const noexcept
    {
        return _where;
    }

    size_t nodeCount() const noexcept
    {
        return _nodes.size();
    }

private:
    friend struct detail::CompiledGraphPatternAccess;

    CompiledGraphPattern(std::string where,
                         std::vector<detail::CompiledPatternNode> nodes,
                         std::vector<size_t> matchOrder,
                         std::vector<detail::PatternVariable> variables,
                         std::vector<std::string> rootOpcodes)
        : _where(std::move(where))
        , _nodes(std::move(nodes))
        , _matchOrder(std::move(matchOrder))
        , _variables(std::move(variables))
        , _rootOpcodes(std::move(rootOpcodes))
    {
    }

    std::string _where;
    std::vector<detail::CompiledPatternNode> _nodes;
    std::vector<size_t> _matchOrder;
    std::vector<detail::PatternVariable> _variables;
    std::vector<std::string> _rootOpcodes;
};

namespace detail
{

/// Internal access to CompiledGraphPattern's compiled representation and factory.
/// Keeps detail types out of CompiledGraphPattern's public interface.
struct CompiledGraphPatternAccess
{
    /// Nodes in authored order.
    static const std::vector<CompiledPatternNode>&
        nodes(const CompiledGraphPattern& pattern) noexcept
    {
        return pattern._nodes;
    }

    /// Indices into nodes(), with each producer before the nodes that read its results.
    /// Each step takes the first unplaced node, in authored order, whose producers are all
    /// placed. A pattern has no dependency cycles, so such a node always exists.
    static const std::vector<size_t>& matchOrder(const CompiledGraphPattern& pattern) noexcept
    {
        return pattern._matchOrder;
    }

    /// Sorted by name.
    static const std::vector<PatternVariable>&
        variables(const CompiledGraphPattern& pattern) noexcept
    {
        return pattern._variables;
    }

    /// Opcodes a graph's root node may carry. This is the union of the opcode sets of the
    /// nodes that read no variable another node produces. Sorted and distinct. The matcher
    /// declines a graph with a root outside this set before it searches.
    static const std::vector<std::string>& rootOpcodes(const CompiledGraphPattern& pattern) noexcept
    {
        return pattern._rootOpcodes;
    }

    static std::shared_ptr<const CompiledGraphPattern>
        create(std::string where,
               std::vector<CompiledPatternNode> nodes,
               std::vector<size_t> matchOrder,
               std::vector<PatternVariable> variables,
               std::vector<std::string> rootOpcodes)
    {
        return std::make_shared<Constructible>(std::move(where),
                                               std::move(nodes),
                                               std::move(matchOrder),
                                               std::move(variables),
                                               std::move(rootOpcodes));
    }

private:
    struct Constructible : CompiledGraphPattern
    {
        Constructible(std::string where,
                      std::vector<CompiledPatternNode> nodes,
                      std::vector<size_t> matchOrder,
                      std::vector<PatternVariable> variables,
                      std::vector<std::string> rootOpcodes)
            : CompiledGraphPattern(std::move(where),
                                   std::move(nodes),
                                   std::move(matchOrder),
                                   std::move(variables),
                                   std::move(rootOpcodes))
        {
        }
    };
};

/// What decides what a pattern matches and publishes, as JSON. where() is excluded.
/// Two patterns are equal exactly when their identities are equal.
///
/// Nodes keep authored order and variables keep sorted order. Candidates are sorted by
/// opcode, and a node's attributes and each candidate's attributes are sorted by name. A
/// graph node's attributes table belongs to one opcode, so at most one `one_of` member can
/// match it, and member order cannot change what a node matches or publishes; it decides
/// only the order of those lists. A `one_of` lists each opcode once. Opcode, edge and
/// attribute names come from the single op-schema registry, so a name identifies the same
/// entry its schema pointer does. matchOrder and rootOpcodes derive from nodes and
/// variables, so they are not part of it.
inline nlohmann::json compiledPatternIdentity(const CompiledGraphPattern& pattern)
{
    namespace op_schema = hipdnn_flatbuffers_sdk::data_objects::detail::op_schema;

    const auto& variables = CompiledGraphPatternAccess::variables(pattern);
    const auto variableNames = [&variables](const std::vector<size_t>& indices) {
        auto names = nlohmann::json::array();
        for(const auto index : indices)
        {
            names.push_back(variables[index].name);
        }
        return names;
    };
    const auto edgeNames = [](const std::vector<const op_schema::EdgeSchema*>& edges) {
        auto names = nlohmann::json::array();
        for(const auto* edge : edges)
        {
            names.push_back(std::string(edge->name));
        }
        return names;
    };

    auto nodes = nlohmann::json::array();
    for(const auto& node : CompiledGraphPatternAccess::nodes(pattern))
    {
        auto attributes = nlohmann::json::array();
        for(const auto& attribute : node.attributes)
        {
            attributes.push_back({{"token", attribute.token}, {"optional", attribute.optional}});
        }
        std::sort(attributes.begin(), attributes.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.at("token") < rhs.at("token");
        });
        auto candidates = nlohmann::json::array();
        for(const auto& candidate : node.candidates)
        {
            auto candidateAttributes = nlohmann::json::array();
            for(const auto* attribute : candidate.attributes)
            {
                candidateAttributes.push_back(std::string(attribute->name));
            }
            std::sort(candidateAttributes.begin(), candidateAttributes.end());
            candidates.push_back({{"opcode", std::string(candidate.schema->opcode)},
                                  {"operands", edgeNames(candidate.operands)},
                                  {"results", edgeNames(candidate.results)},
                                  {"unnamed_optional", edgeNames(candidate.unnamedOptionalEdges)},
                                  {"attributes", std::move(candidateAttributes)}});
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.at("opcode") < rhs.at("opcode");
        });
        nodes.push_back({{"id", node.id},
                         {"operands", variableNames(node.operandVariables)},
                         {"results", variableNames(node.resultVariables)},
                         {"attributes", std::move(attributes)},
                         {"candidates", std::move(candidates)}});
    }

    auto variableIdentities = nlohmann::json::array();
    for(const auto& variable : variables)
    {
        variableIdentities.push_back({{"name", variable.name},
                                      {"graph_input", variable.graphInput},
                                      {"optional", variable.optional}});
    }

    return nlohmann::json{{"nodes", std::move(nodes)},
                          {"variables", std::move(variableIdentities)}};
}

} // namespace detail

/// Structural equality, defined by detail::compiledPatternIdentity(). It ignores where(),
/// which names the file the pattern came from, so two copies of one UED compare equal.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
inline bool operator==(const CompiledGraphPattern& lhs, const CompiledGraphPattern& rhs)
{
    return detail::compiledPatternIdentity(lhs) == detail::compiledPatternIdentity(rhs);
}

/// Introduced in hipdnn_plugin_sdk 1.2.0.
inline bool operator!=(const CompiledGraphPattern& lhs, const CompiledGraphPattern& rhs)
{
    return !(lhs == rhs);
}

namespace detail
{

inline const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::EdgeSchema*
    findEdgeSchema(hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::SchemaSpan<
                       hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::EdgeSchema> edges,
                   std::string_view name)
{
    const auto it = std::find_if(
        edges.begin(), edges.end(), [name](const auto& edge) { return edge.name == name; });
    return it == edges.end() ? nullptr : it;
}

/// Resolves one named edge on every candidate. Checks the edge direction, the `?` marker,
/// and that all `one_of` members agree.
inline void resolvePatternEdge(const PatternNode& node,
                               const PatternEdge& edge,
                               bool operand,
                               std::vector<CompiledPatternCandidate>& candidates,
                               const std::string& where)
{
    const std::string_view kind = operand ? "operand" : "result";
    const std::string_view otherKind = operand ? "a result" : "an operand";
    const std::string_view otherSection = operand ? "results" : "operands";
    const std::string locator = patternNodeLocator(node.id, where);
    const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::EdgeSchema* first = nullptr;
    for(auto& candidate : candidates)
    {
        const auto& schema = *candidate.schema;
        const auto* resolved
            = findEdgeSchema(operand ? schema.operands : schema.results, edge.name);
        if(resolved == nullptr)
        {
            std::string message = locator;
            message += ": opcode '";
            message += schema.opcode;
            message += "' declares no ";
            message += kind;
            message += " '";
            message += edge.name;
            message += '\'';
            if(findEdgeSchema(operand ? schema.results : schema.operands, edge.name) != nullptr)
            {
                message += "; it is ";
                message += otherKind;
                message += ", so it belongs under '";
                message += otherSection;
                message += '\'';
            }
            fail(message);
        }
        if(edge.binding.optional && !resolved->optional)
        {
            fail(locator + ": operand '" + edge.name + "' of opcode '" + std::string(schema.opcode)
                 + "' is required, so binding '$" + edge.binding.variable
                 + "?' cannot be optional");
        }
        if(first == nullptr)
        {
            first = resolved;
        }
        else if(first->optional != resolved->optional)
        {
            std::string message = locator;
            message += ": one_of members disagree on ";
            message += kind;
            message += " '";
            message += edge.name;
            message += "': opcode '";
            message += candidates.front().schema->opcode;
            message += "' declares it ";
            message += first->optional ? "optional" : "required";
            message += ", opcode '";
            message += schema.opcode;
            message += "' declares it ";
            message += resolved->optional ? "optional" : "required";
            fail(message);
        }
        (operand ? candidate.operands : candidate.results).push_back(resolved);
    }
}

/// Collects the attributes every candidate declares with the same kind. An attribute is
/// optional if any candidate declares it optional. Order follows the first candidate.
inline void resolvePatternAttributes(const PatternNode& node, CompiledPatternNode& compiled)
{
    const auto& firstSchema = *compiled.candidates.front().schema;
    for(const auto& attribute : firstSchema.attributes)
    {
        bool optional = attribute.optional;
        std::vector<const hipdnn_flatbuffers_sdk::data_objects::detail::op_schema::AttributeSchema*>
            perCandidate;
        for(const auto& candidate : compiled.candidates)
        {
            const auto& attributes = candidate.schema->attributes;
            const auto it = std::find_if(
                attributes.begin(), attributes.end(), [&attribute](const auto& other) {
                    return other.name == attribute.name && other.kind == attribute.kind;
                });
            if(it == attributes.end())
            {
                break;
            }
            optional = optional || it->optional;
            perCandidate.push_back(it);
        }
        if(perCandidate.size() != compiled.candidates.size())
        {
            continue;
        }
        compiled.attributes.push_back(
            CompiledPatternAttribute{node.id + "." + std::string(attribute.name), optional});
        for(size_t i = 0; i < perCandidate.size(); ++i)
        {
            compiled.candidates[i].attributes.push_back(perCandidate[i]);
        }
    }
}

inline void collectUnnamedOptionalEdges(const PatternNode& node,
                                        CompiledPatternCandidate& candidate)
{
    const auto named = [](const std::vector<PatternEdge>& edges, std::string_view name) {
        return std::any_of(edges.begin(), edges.end(), [name](const PatternEdge& edge) {
            return edge.name == name;
        });
    };
    for(const auto& edge : candidate.schema->operands)
    {
        if(edge.optional && !named(node.operands, edge.name))
        {
            candidate.unnamedOptionalEdges.push_back(&edge);
        }
    }
    for(const auto& edge : candidate.schema->results)
    {
        if(edge.optional && !named(node.results, edge.name))
        {
            candidate.unnamedOptionalEdges.push_back(&edge);
        }
    }
}

inline std::vector<PatternVariable> collectPatternVariables(const std::vector<PatternNode>& nodes)
{
    std::map<std::string, PatternVariable> variables;
    for(const auto& node : nodes)
    {
        for(const auto& edge : node.results)
        {
            variables.emplace(edge.binding.variable,
                              PatternVariable{edge.binding.variable, false, false});
        }
    }
    // A variable a result binds is already present, and parsePatternNodes() gives a graph
    // input exactly one operand, so each operand adds at most one variable.
    for(const auto& node : nodes)
    {
        for(const auto& edge : node.operands)
        {
            variables.emplace(edge.binding.variable,
                              PatternVariable{edge.binding.variable, true, edge.binding.optional});
        }
    }
    std::vector<PatternVariable> sorted;
    sorted.reserve(variables.size());
    for(auto& entry : variables)
    {
        sorted.push_back(std::move(entry.second));
    }
    return sorted;
}

/// Returns, for each node, the other nodes that produce a variable it reads.
inline std::vector<std::vector<size_t>>
    patternProducers(const std::vector<CompiledPatternNode>& nodes,
                     const std::vector<PatternVariable>& variables)
{
    std::vector<size_t> producerOf(variables.size(), nodes.size());
    for(size_t node = 0; node < nodes.size(); ++node)
    {
        for(const auto variable : nodes[node].resultVariables)
        {
            producerOf[variable] = node;
        }
    }
    std::vector<std::vector<size_t>> producers(nodes.size());
    for(size_t node = 0; node < nodes.size(); ++node)
    {
        for(const auto variable : nodes[node].operandVariables)
        {
            const auto producer = producerOf[variable];
            if(producer != nodes.size() && producer != node)
            {
                producers[node].push_back(producer);
            }
        }
    }
    return producers;
}

inline std::vector<size_t> patternMatchOrder(const std::vector<std::vector<size_t>>& producers)
{
    const size_t count = producers.size();
    std::vector<bool> placed(count, false);
    std::vector<size_t> order;
    order.reserve(count);
    while(order.size() < count)
    {
        size_t next = count;
        for(size_t node = 0; node < count && next == count; ++node)
        {
            if(!placed[node]
               && std::all_of(producers[node].begin(),
                              producers[node].end(),
                              [&placed](size_t producer) { return placed[producer]; }))
            {
                next = node;
            }
        }
        if(next == count)
        {
            // parsePatternNodes() rejects dependency cycles, so some node is always ready.
            fail("graph pattern has no node ready to place; its dependencies are cyclic");
        }
        placed[next] = true;
        order.push_back(next);
    }
    return order;
}

} // namespace detail

inline std::shared_ptr<const CompiledGraphPattern> compileGraphPattern(const nlohmann::json& nodes,
                                                                       const std::string& where)
{
    namespace op_schema = hipdnn_flatbuffers_sdk::data_objects::detail::op_schema;

    const auto pattern = detail::parsePatternNodes(nodes, where);
    auto variables = detail::collectPatternVariables(pattern);
    const auto variableIndex = [&variables](const std::string& name) {
        return static_cast<size_t>(
            std::lower_bound(variables.begin(),
                             variables.end(),
                             name,
                             [](const detail::PatternVariable& variable, const std::string& key) {
                                 return variable.name < key;
                             })
            - variables.begin());
    };

    std::vector<detail::CompiledPatternNode> compiled;
    compiled.reserve(pattern.size());
    for(const auto& node : pattern)
    {
        detail::CompiledPatternNode resolved;
        resolved.id = node.id;
        for(const auto& opcode : node.opcodes)
        {
            const auto* schema = op_schema::findOpSchema(opcode);
            if(schema == nullptr)
            {
                detail::fail(detail::patternNodeLocator(node.id, where) + ": opcode '" + opcode
                             + "' is not in the op-schema registry");
            }
            resolved.candidates.push_back(detail::CompiledPatternCandidate{schema, {}, {}, {}, {}});
        }
        for(const auto& edge : node.operands)
        {
            detail::resolvePatternEdge(node, edge, true, resolved.candidates, where);
            resolved.operandVariables.push_back(variableIndex(edge.binding.variable));
        }
        for(const auto& edge : node.results)
        {
            detail::resolvePatternEdge(node, edge, false, resolved.candidates, where);
            resolved.resultVariables.push_back(variableIndex(edge.binding.variable));
        }
        for(auto& candidate : resolved.candidates)
        {
            detail::collectUnnamedOptionalEdges(node, candidate);
        }
        detail::resolvePatternAttributes(node, resolved);
        compiled.push_back(std::move(resolved));
    }

    const auto producers = detail::patternProducers(compiled, variables);
    auto matchOrder = detail::patternMatchOrder(producers);

    std::vector<std::string> rootOpcodes;
    for(size_t node = 0; node < compiled.size(); ++node)
    {
        if(producers[node].empty())
        {
            const auto& opcodes = pattern[node].opcodes;
            rootOpcodes.insert(rootOpcodes.end(), opcodes.begin(), opcodes.end());
        }
    }
    std::sort(rootOpcodes.begin(), rootOpcodes.end());
    rootOpcodes.erase(std::unique(rootOpcodes.begin(), rootOpcodes.end()), rootOpcodes.end());

    return detail::CompiledGraphPatternAccess::create(where,
                                                      std::move(compiled),
                                                      std::move(matchOrder),
                                                      std::move(variables),
                                                      std::move(rootOpcodes));
}

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
