// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_plugin_sdk/heuristics/uhd/Expressions.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <variant>
#include <vector>

/// @file OperationMetadata.hpp
/// @brief The declared problem space of an operation (RFC 0019.13 §4).
/// Per §4.3.2 it neither bounds numeric dimensions nor defines cost quantities.
namespace hipdnn_corpus_gen
{

/// A parameter value; enums are held as their declared strings.
using ParameterValue = std::variant<int64_t, double, bool, std::string>;

/// One parameter assignment: a corpus entry and the `q.*` half of a training row.
using ProblemPoint = std::map<std::string, ParameterValue>;

enum class ParameterType
{
    INT64,
    FLOAT64,
    ENUM,
    BOOL
};

/// One declared parameter of the problem space (§4.3.2).
struct Parameter
{
    std::string name;
    ParameterType type = ParameterType::INT64;

    /// A semantic bound only (e.g. one dim cannot exceed another), never "expected sizes".
    std::optional<std::pair<int64_t, int64_t>> range;

    /// The multiple an `int64` parameter must be by the operation's own definition, derived at
    /// load from a top-level constraint that makes it a multiple of a constant (detail::
    /// requiredMultiple; MX's K by its block of 32): random starts, walk steps and neighbourhood
    /// moves land on multiples of it, so the search does not propose problems the declaration
    /// refuses. Never declared, so it cannot encode a guess about what kernels prefer. 1 (no such
    /// constraint) is every integer.
    int64_t step = 1;

    /// Required for ENUM; a BOOL has an implicit [false, true].
    std::vector<std::string> values;

    /// Representative values (§5.2); used for weighting, not bounding.
    std::vector<ParameterValue> commonValues;

    /// Relative frequency of an ENUM's values, by value; a value not listed weighs 1, and no
    /// entries means every value is equally frequent. Validated at load: each key is a declared
    /// value and each weight is positive.
    std::map<std::string, double> weights;

    std::string description;

    /// The values of an ENUM or BOOL parameter; empty for numeric types.
    std::vector<ParameterValue> enumerable() const
    {
        std::vector<ParameterValue> result;
        if(type == ParameterType::ENUM)
        {
            for(const auto& value : values)
            {
                result.emplace_back(value);
            }
        }
        else if(type == ParameterType::BOOL)
        {
            result.emplace_back(false);
            result.emplace_back(true);
        }
        return result;
    }

    double weightOf(const std::string& value) const
    {
        const auto found = weights.find(value);
        return found == weights.end() ? 1.0 : found->second;
    }

    /// How many times more often than average (over the declared values) @p value occurs: 1 for
    /// every value of an unweighted parameter.
    double relativeWeight(const std::string& value) const
    {
        if(weights.empty() || values.empty())
        {
            return 1.0;
        }
        double total = 0.0;
        for(const auto& declared : values)
        {
            total += weightOf(declared);
        }
        return weightOf(value) * static_cast<double>(values.size()) / total;
    }
};

/// How a tensor's contents must be produced, where contents affect the work (e.g. MoE routing).
/// Proposed addition to RFC 0019.13 §4. A generator that cannot produce a declared fill must
/// refuse the operation rather than substitute another.
enum class FillKind
{
    ZEROS, ///< Default; for contents that do not affect the work done.
    UNIFORM, ///< Uniform random over the tensor's dtype range.
    SEQUENCE, ///< 0, 1, 2, ... useful for index tensors that must be in range.
    ROUTING_OFFSETS, ///< Per-expert first-token offsets, skewed by `skew` (§12.2).
    EXPERT_ASSIGNMENT ///< Per-token expert index, consistent with the offsets.
};

/// One tensor's declared contents.
struct TensorFill
{
    /// Tensor name as the graph builder assigns it (not its uid).
    std::string tensor;
    FillKind kind = FillKind::ZEROS;

    /// `$q.*` references or literals, resolved like builder arguments.
    std::vector<std::string> arguments;
};

/// One argument of the graph builder call (§4.3.6).
struct BuilderArgument
{
    enum class Kind
    {
        DIRECT, ///< Copy the named `$q.*` value.
        EXPR, ///< Evaluate an expression; arrays yield dims lists.
        STRIDES_OF, ///< Row-major contiguous strides for a previously-named argument.
        SAME_AS, ///< The value of a previously-named argument (a gradient laid out as its input).
        DTYPE_OF, ///< Map a dtype string to the FlatBuffers DataType enumerator.
        CONSTANT ///< Literal.
    };

    std::string name;
    Kind kind = Kind::DIRECT;
    std::string source; ///< DIRECT, DTYPE_OF
    /// DTYPE_OF: the source's declared values this argument spells as another dtype; a value
    /// not listed is its own spelling.
    std::map<std::string, std::string> dtypeMap;
    /// One expression per element, followed by the elements' `when` conditions.
    hipdnn_plugin_sdk::uhd::ExpressionSet expressions;
    /// Scalar EXPR: resolves to an unfloored double (e.g. a softmax scale), not a dim.
    bool scalarExpression = false;
    /// Number of list elements in an array EXPR.
    size_t elementCount = 0;
    /// Per element, the index of its `when` condition; a false condition omits the element,
    /// letting one declaration cover several ranks.
    std::vector<std::optional<size_t>> elementConditions;
    std::string of; ///< STRIDES_OF, SAME_AS
    nlohmann::json constant; ///< CONSTANT
};

/// How a parameter assignment becomes a graph (§4.3.6).
struct GraphBuilderSpec
{
    std::string function;
    std::string source;
    /// Values derived from the point once and bound as `$let.<name>` before any argument
    /// resolves: `lets.resolve(i, ...)` binds `letNames[i]`. A let reads `$q.*` and the lets
    /// declared before it; the arguments read every let.
    std::vector<std::string> letNames;
    hipdnn_plugin_sdk::uhd::ExpressionSet lets;
    std::vector<BuilderArgument> arguments;
};

/// A stratification bucket set (§4.3.5).
struct Regime
{
    std::string parameter;
    std::vector<nlohmann::json> buckets;
    std::string derived; ///< "alignment" when the buckets are labels rather than values
    std::string description;
};

/// One facet of a corpus entry's regime label (see RegimeLabel.hpp): ordered, labelled
/// conditions over the whole point, first match winning. The label joins facets with `_`.
struct RegimeAxis
{
    std::string name;

    /// The label each clause of @ref clauses assigns, in the same order.
    std::vector<std::string> labels;

    /// §6.2 boolean expressions, same evaluator as @ref OperationMetadata::constraints.
    hipdnn_plugin_sdk::uhd::ExpressionSet clauses;

    /// Each clause as declared, for generating matching points (RegimeFocus.hpp).
    std::vector<nlohmann::json> whens;

    /// The label when no clause matches; must be declared explicitly.
    std::string otherwise;
};

/// Maps a kernel descriptor pack's metadata fields to declared parameters, so the pack's
/// geometries read back as problem points. An operation without one has no kernel pool.
struct KernelCatalog
{
    /// Declared parameter -> pack field. A descriptor missing any field contributes nothing.
    std::map<std::string, std::string> fields;

    /// Declared parameter -> pack spelling -> declared value. Unmapped values are skipped and
    /// counted, never guessed.
    std::map<std::string, std::map<std::string, std::string>> enums;

    /// Declared parameter -> value every kernel in the pack has, for parameters the pack has
    /// no field for. Validated and typed at load; not allowed for parameters in `fields`.
    std::map<std::string, ParameterValue> constants;

    bool empty() const
    {
        return fields.empty();
    }
};

/// How a sampled value may drift from an archetype's and still be a plausible problem.
/// Structured per parameter, since uniform noise yields shapes no real workload contains.
struct Neighbourhood
{
    enum class Kind
    {
        SCALE, ///< multiply by one of `factors` (rounded, kept >= 1)
        MULTIPLE, ///< move by whole steps of `of`
        VALUES, ///< take one of an explicit list
        MIRROR ///< follow another parameter at the anchor's proportion to it, times one of `ratios`
    };

    std::string parameter;
    Kind kind = Kind::SCALE;
    std::vector<double> factors; ///< SCALE
    int64_t of = 0; ///< MULTIPLE: the alignment
    std::vector<int64_t> steps; ///< MULTIPLE: how many multiples to move
    std::string alignTo; ///< MULTIPLE: parameter whose value combines with `of` via lcm
    /// MULTIPLE with `alignTo`: keep a value strictly above `alignTo` strictly above it
    /// (at least `2 * alignTo`, aligned), preventing grouped channels from collapsing to depthwise.
    bool keepAboveAlign = false;
    /// MULTIPLE with `alignTo`: when the anchor sets this parameter equal to `alignTo` (> 1),
    /// track the perturbed `alignTo` value directly (e.g. depthwise `K == groups == C`).
    bool tieWhenEqual = false;
    std::vector<int64_t> values; ///< VALUES
    std::string mirrors; ///< MIRROR: the parameter followed
    std::vector<double> ratios; ///< MIRROR: spreads applied to the anchor's proportion
    /// MIRROR: follow only when the anchor holds `parameter == of`; leave alone otherwise.
    bool whenEqual = false;
    /// Any kind: an anchor at one of these values holds it, a value that is a form rather than a
    /// size (a sequence's one-row height); a follower still mirrors it.
    std::vector<int64_t> hold;
};

/// Values recorded from a real workload (§12.2, §12.3), one list per parameter. A draw picks
/// from each list independently; a value `$q.<other>` copies that parameter's draw instead,
/// which is the only way an archetype ties two parameters together. The referent must be set
/// by the archetype and references must be acyclic (both checked at load).
struct Archetype
{
    std::string name;
    std::string source; ///< provenance of the shape
    std::string note;
    std::map<std::string, std::vector<nlohmann::json>> values;

    /// Indices into `OperationMetadata::parameters`, referents before their copies.
    std::vector<size_t> drawOrder;
};

/// Fractions of a combination's budget drawn from archetypes, neighbourhoods and exploration.
struct Mixture
{
    double archetypes = 0.0;
    double neighbourhood = 0.0;
    double exploration = 1.0;

    /// True when no mixture was declared.
    bool isExplorationOnly() const
    {
        return archetypes <= 0.0 && neighbourhood <= 0.0;
    }
};

/// One operation's declared space.
struct OperationMetadata
{
    std::string schemaVersion;
    std::string operation;
    std::string displayName;
    std::string description;
    std::vector<Parameter> parameters;
    std::string stratificationAxis;
    std::map<std::string, Regime> regimes;

    /// Facets of each entry's regime label, in join order. Empty means empty labels.
    std::vector<RegimeAxis> regimeLabel;

    /// Facets of each entry's form: which optional attributes and tensors its graph binds. Not
    /// part of @ref regimeLabel, so regime names (and the quotas keyed on them) do not change
    /// when an operation starts declaring forms; each axis is reported as a facet of its own.
    std::vector<RegimeAxis> formLabel;

    /// See KernelCatalogSource.hpp. Empty means the operation has no kernel pool.
    KernelCatalog kernelCatalog;

    /// Parameters a model-shape CSV may lack a column for, and what its rows then mean. Distinct
    /// from the pack constants: a parameter absent from both is still refused.
    std::map<std::string, ParameterValue> modelShapeDefaults;

    GraphBuilderSpec graphBuilder;

    /// Declared tensor contents (proposed §4 addition). Absent means all zeros.
    std::vector<TensorFill> variantPack;

    /// Cross-parameter relations a point must satisfy (proposed §4 addition), as boolean §6.2
    /// expressions; a failing point is never proposed. A `range` cannot express these.
    hipdnn_plugin_sdk::uhd::ExpressionSet constraints;

    /// Top-level `(dividend, divisor)` parameter pairs constrained by `divisible($q.X, $q.Y)` or
    /// `($q.X % $q.Y) == 0`, both declared `int64` parameters. Used by focused regime searches to
    /// snap free dividends onto multiples of their divisor instead of rejecting nearly every draw.
    std::vector<std::pair<std::string, std::string>> parameterDivisors;

    /// Recorded workload shapes and allowed drift (proposed §4 addition). Empty means the
    /// corpus is exploration only.
    std::vector<Archetype> archetypes;
    std::map<std::string, Neighbourhood> neighbourhood;

    /// Indices into `parameters`, each `mirror` or `align_to` dependency before its dependent.
    std::vector<size_t> perturbationOrder;
    Mixture mixture;

    const Parameter* find(const std::string& name) const
    {
        for(const auto& parameter : parameters)
        {
            if(parameter.name == name)
            {
                return &parameter;
            }
        }
        return nullptr;
    }
};

/// What a load produced, or why it did not.
struct MetadataLoad
{
    std::optional<OperationMetadata> metadata;

    /// Every problem found, not just the first.
    std::vector<std::string> errors;

    bool ok() const
    {
        return metadata.has_value() && errors.empty();
    }
};

namespace detail
{

/// The `$q.<name>` a reference names, or empty if it is not a query reference.
inline std::string queryReference(const std::string& text)
{
    constexpr std::string_view PREFIX = "$q.";
    return text.rfind(PREFIX, 0) == 0 ? text.substr(PREFIX.size()) : std::string();
}

/// The `$let.<name>` a reference names, or empty if it is not a graph_builder `let`.
inline std::string letReference(const std::string& text)
{
    constexpr std::string_view PREFIX = "$let.";
    return text.rfind(PREFIX, 0) == 0 ? text.substr(PREFIX.size()) : std::string();
}

/// The parameter @p clause requires to be a multiple of a constant, and that constant:
/// `{"divisible": ["$q.X", c]}` or `{"==": [{"%": ["$q.X", c]}, 0]}`, either side of the `==`,
/// with c an integer of 2 or more; nullopt for any other clause, including a divisor that is
/// another parameter (`C % groups`), which is a coupling and not a fixed multiple.
inline std::optional<std::pair<std::string, int64_t>> requiredMultiple(const nlohmann::json& clause)
{
    const auto multiple
        = [](const nlohmann::json& operands) -> std::optional<std::pair<std::string, int64_t>> {
        if(!operands.is_array() || operands.size() != 2 || !operands[0].is_string()
           || !operands[1].is_number_integer() || operands[1].get<int64_t>() < 2)
        {
            return std::nullopt;
        }
        const auto name = queryReference(operands[0].get<std::string>());
        if(name.empty())
        {
            return std::nullopt;
        }
        return std::make_pair(name, operands[1].get<int64_t>());
    };
    if(!clause.is_object() || clause.size() != 1)
    {
        return std::nullopt;
    }
    if(clause.contains("divisible"))
    {
        return multiple(clause.at("divisible"));
    }
    if(clause.contains("=="))
    {
        const auto& sides = clause.at("==");
        if(!sides.is_array() || sides.size() != 2)
        {
            return std::nullopt;
        }
        for(const size_t side : {size_t{0}, size_t{1}})
        {
            const auto& remainder = sides[side];
            const auto& zero = sides[1 - side];
            if(zero.is_number_integer() && zero.get<int64_t>() == 0 && remainder.is_object()
               && remainder.size() == 1 && remainder.contains("%"))
            {
                return multiple(remainder.at("%"));
            }
        }
    }
    return std::nullopt;
}

/// The `(dividend, divisor)` parameter pair @p clause constrains via `{"divisible": ["$q.X",
/// "$q.Y"]}` or `{"==": [{"%": ["$q.X", "$q.Y"]}, 0]}` (either side of `==`), with `X != Y`;
/// nullopt for any other clause.
inline std::optional<std::pair<std::string, std::string>>
    requiredParameterDivisor(const nlohmann::json& clause)
{
    const auto pairOf
        = [](const nlohmann::json& operands) -> std::optional<std::pair<std::string, std::string>> {
        if(!operands.is_array() || operands.size() != 2 || !operands[0].is_string()
           || !operands[1].is_string())
        {
            return std::nullopt;
        }
        const auto dividend = queryReference(operands[0].get<std::string>());
        const auto divisor = queryReference(operands[1].get<std::string>());
        if(dividend.empty() || divisor.empty() || dividend == divisor)
        {
            return std::nullopt;
        }
        return std::make_pair(dividend, divisor);
    };
    if(!clause.is_object() || clause.size() != 1)
    {
        return std::nullopt;
    }
    if(clause.contains("divisible"))
    {
        return pairOf(clause.at("divisible"));
    }
    if(clause.contains("=="))
    {
        const auto& sides = clause.at("==");
        if(!sides.is_array() || sides.size() != 2)
        {
            return std::nullopt;
        }
        for(const size_t side : {size_t{0}, size_t{1}})
        {
            const auto& remainder = sides[side];
            const auto& zero = sides[1 - side];
            if(zero.is_number_integer() && zero.get<int64_t>() == 0 && remainder.is_object()
               && remainder.size() == 1 && remainder.contains("%"))
            {
                return pairOf(remainder.at("%"));
            }
        }
    }
    return std::nullopt;
}

/// @brief @p parameters' indices in an order where each comes after every parameter it reads.
/// @p reads maps a parameter to those it copies; ties keep declaration order so seeds stay
/// reproducible. Needed because the JSON parser does not preserve key order.
/// @return nullopt on a cycle, with @p unresolved listing the unplaced parameters.
inline std::optional<std::vector<size_t>>
    dependencyOrder(const std::vector<Parameter>& parameters,
                    const std::map<std::string, std::vector<std::string>>& reads,
                    std::string& unresolved)
{
    std::vector<size_t> order;
    order.reserve(parameters.size());
    std::vector<bool> placed(parameters.size(), false);

    const auto isPlaced = [&](const std::string& name) {
        for(size_t index = 0; index < parameters.size(); ++index)
        {
            if(parameters[index].name == name)
            {
                return static_cast<bool>(placed[index]);
            }
        }
        return true; // undeclared: refused by the caller, not an ordering constraint
    };
    const auto ready = [&](size_t index) {
        const auto found = reads.find(parameters[index].name);
        return found == reads.end()
               || std::all_of(found->second.begin(), found->second.end(), isPlaced);
    };

    while(order.size() < parameters.size())
    {
        size_t next = 0;
        while(next < parameters.size() && (placed[next] || !ready(next)))
        {
            ++next;
        }
        if(next == parameters.size())
        {
            unresolved.clear();
            for(size_t index = 0; index < parameters.size(); ++index)
            {
                if(!placed[index])
                {
                    unresolved += (unresolved.empty() ? "'" : ", '") + parameters[index].name + "'";
                }
            }
            return std::nullopt;
        }
        placed[next] = true;
        order.push_back(next);
    }
    return order;
}

/// The neighbourhood kind a declaration names, or nullopt.
inline std::optional<Neighbourhood::Kind> parseNeighbourhoodKind(const std::string& text)
{
    if(text == "scale")
    {
        return Neighbourhood::Kind::SCALE;
    }
    if(text == "multiple")
    {
        return Neighbourhood::Kind::MULTIPLE;
    }
    if(text == "values")
    {
        return Neighbourhood::Kind::VALUES;
    }
    if(text == "mirror")
    {
        return Neighbourhood::Kind::MIRROR;
    }
    return std::nullopt;
}

inline std::optional<ParameterType> parseParameterType(const std::string& text)
{
    if(text == "int64")
    {
        return ParameterType::INT64;
    }
    if(text == "float64")
    {
        return ParameterType::FLOAT64;
    }
    if(text == "enum")
    {
        return ParameterType::ENUM;
    }
    if(text == "bool")
    {
        return ParameterType::BOOL;
    }
    return std::nullopt;
}

inline std::optional<FillKind> parseFillKind(const std::string& text)
{
    if(text == "zeros")
    {
        return FillKind::ZEROS;
    }
    if(text == "uniform")
    {
        return FillKind::UNIFORM;
    }
    if(text == "sequence")
    {
        return FillKind::SEQUENCE;
    }
    if(text == "routing_offsets")
    {
        return FillKind::ROUTING_OFFSETS;
    }
    if(text == "expert_assignment")
    {
        return FillKind::EXPERT_ASSIGNMENT;
    }
    return std::nullopt;
}

inline std::optional<BuilderArgument::Kind> parseArgumentKind(const std::string& text)
{
    if(text == "direct")
    {
        return BuilderArgument::Kind::DIRECT;
    }
    if(text == "expr")
    {
        return BuilderArgument::Kind::EXPR;
    }
    if(text == "strides_of")
    {
        return BuilderArgument::Kind::STRIDES_OF;
    }
    if(text == "same_as")
    {
        return BuilderArgument::Kind::SAME_AS;
    }
    if(text == "dtype_of")
    {
        return BuilderArgument::Kind::DTYPE_OF;
    }
    if(text == "constant")
    {
        return BuilderArgument::Kind::CONSTANT;
    }
    return std::nullopt;
}

inline ParameterValue jsonToValue(const nlohmann::json& value)
{
    if(value.is_boolean())
    {
        return value.get<bool>();
    }
    if(value.is_number_integer())
    {
        return value.get<int64_t>();
    }
    if(value.is_number_float())
    {
        return value.get<double>();
    }
    return value.is_string() ? value.get<std::string>() : std::string();
}

/// @brief Checks an axis that labels the values of one enum parameter, one `==` clause each
/// (`{"==": ["$q.form", "padded"]}`).
///
/// Such an axis spells the parameter's vocabulary a second time, so each clause must compare a
/// value the parameter declares, and each declared value must be compared by a clause or be the
/// `otherwise` label: a value left out would be labelled `otherwise`, a misspelt one would
/// never match. An axis with any other clause is not of this shape and is not checked.
inline void checkEnumAxis(const RegimeAxis& axis,
                          const std::string& block,
                          const OperationMetadata& metadata,
                          MetadataLoad& load)
{
    const Parameter* parameter = nullptr;
    std::vector<std::string> compared;
    for(const auto& when : axis.whens)
    {
        const auto operands = when.is_object() && when.size() == 1 && when.contains("==")
                                  ? when.at("==")
                                  : nlohmann::json();
        if(!operands.is_array() || operands.size() != 2 || !operands[0].is_string()
           || !operands[1].is_string())
        {
            return;
        }
        const auto* compares = metadata.find(queryReference(operands[0].get<std::string>()));
        if(compares == nullptr || compares->type != ParameterType::ENUM
           || (parameter != nullptr && compares != parameter))
        {
            return;
        }
        parameter = compares;
        compared.push_back(operands[1].get<std::string>());
    }
    if(parameter == nullptr)
    {
        return;
    }

    const auto declares = [&](const std::string& value) {
        return std::find(parameter->values.begin(), parameter->values.end(), value)
               != parameter->values.end();
    };
    for(const auto& value : compared)
    {
        if(!declares(value))
        {
            auto error = block;
            error.append(" axis '").append(axis.name).append("' compares '");
            error.append(parameter->name).append("' to '").append(value);
            load.errors.push_back(error.append("', which it does not declare"));
        }
    }
    for(const auto& value : parameter->values)
    {
        if(value != axis.otherwise
           && std::find(compared.begin(), compared.end(), value) == compared.end())
        {
            auto error = block;
            error.append(" axis '").append(axis.name).append("' has no clause for '");
            error.append(parameter->name).append("' value '").append(value);
            load.errors.push_back(error.append("' and does not name it 'otherwise'"));
        }
    }
}

/// @brief The axes of a `regime_label` or `form_label` block, in declaration order.
///
/// @p block names the block in an error. An array, not an object: axis order is part of the
/// joined label.
inline std::vector<RegimeAxis> parseLabelAxes(const nlohmann::json& axes,
                                              const std::string& block,
                                              const OperationMetadata& metadata,
                                              MetadataLoad& load)
{
    std::vector<RegimeAxis> parsed;
    for(const auto& entry : axes)
    {
        RegimeAxis axis;
        axis.name = entry.value("name", "");
        axis.otherwise = entry.value("otherwise", "");
        if(axis.otherwise.empty())
        {
            load.errors.push_back(block + " axis '" + axis.name
                                  + "' declares no 'otherwise' label");
        }

        std::vector<nlohmann::json> clauses;
        for(const auto& clause : entry.value("labels", nlohmann::json::array()))
        {
            axis.labels.push_back(clause.value("label", ""));
            clauses.push_back(clause.value("when", nlohmann::json()));
        }
        axis.whens = clauses;

        // A form's quota key is `<axis>:<label>` (see formQuotaKey), so a ':' in any of the three
        // would let a form key read as a regime, or as another form.
        for(const auto* spelling : {&axis.name, &axis.otherwise})
        {
            if(spelling->find(':') != std::string::npos)
            {
                load.errors.push_back(block + " axis '" + axis.name + "': '" + *spelling
                                      + "' contains ':'");
            }
        }
        for(const auto& label : axis.labels)
        {
            if(label.find(':') != std::string::npos)
            {
                auto error = block;
                error.append(" axis '").append(axis.name).append("': label '").append(label);
                load.errors.push_back(error.append("' contains ':'"));
            }
        }

        try
        {
            axis.clauses = hipdnn_plugin_sdk::uhd::ExpressionSet(clauses);
            for(const auto& variable : axis.clauses.variables())
            {
                const auto name = queryReference(variable);
                if(!name.empty() && metadata.find(name) == nullptr)
                {
                    auto error = block;
                    error.append(" axis '").append(axis.name);
                    error.append("' references undeclared parameter '").append(name);
                    load.errors.push_back(error.append("'"));
                }
            }
        }
        catch(const std::exception& error)
        {
            load.errors.push_back(block + " axis '" + axis.name
                                  + "': " + std::string(error.what()));
        }
        checkEnumAxis(axis, block, metadata, load);
        parsed.push_back(std::move(axis));
    }
    return parsed;
}

/// @brief Compiles `graph_builder.let` into @p spec: an array of `{"name", "value"}`, a §6.2
/// expression each, bound as `$let.<name>` before the arguments resolve.
///
/// An array, not an object: a let reads the `$q.*` parameters and only the lets declared
/// before it, so declaration order is the resolution order and no cycle can be written.
inline void parseLets(const nlohmann::json& lets,
                      const OperationMetadata& metadata,
                      GraphBuilderSpec& spec,
                      MetadataLoad& load)
{
    if(!lets.is_array())
    {
        load.errors.emplace_back("graph_builder 'let' is not an array");
        return;
    }
    std::vector<nlohmann::json> program;
    for(const auto& let : lets)
    {
        const auto name = let.is_object() ? let.value("name", "") : std::string();
        if(name.empty() || !let.contains("value"))
        {
            load.errors.emplace_back("graph_builder 'let' holds an entry without a name or value");
            continue;
        }
        if(std::find(spec.letNames.begin(), spec.letNames.end(), name) != spec.letNames.end())
        {
            load.errors.push_back("let '" + name + "' is declared twice");
            continue;
        }
        spec.letNames.push_back(name);
        program.push_back(let.at("value"));
    }
    try
    {
        spec.lets = hipdnn_plugin_sdk::uhd::ExpressionSet(program);
    }
    catch(const std::exception& error)
    {
        load.errors.push_back("graph_builder 'let': " + std::string(error.what()));
        spec.letNames.clear();
        return;
    }
    for(size_t i = 0; i < spec.letNames.size(); ++i)
    {
        const auto before = spec.letNames.begin() + static_cast<std::ptrdiff_t>(i);
        for(const auto& variable : spec.lets.variables(i))
        {
            const auto parameter = queryReference(variable);
            if(!parameter.empty() && metadata.find(parameter) == nullptr)
            {
                load.errors.push_back("let '" + spec.letNames[i]
                                      + "' references undeclared parameter '" + parameter + "'");
            }
            const auto let = letReference(variable);
            if(!let.empty() && std::find(spec.letNames.begin(), before, let) == before)
            {
                // Lets resolve in declaration order: a later let, or this one, is not bound yet.
                load.errors.push_back("let '" + spec.letNames[i] + "' reads '" + variable
                                      + "', which is not declared before it");
            }
        }
    }
}

} // namespace detail

/// The three axes §4.3.4 permits.
inline bool isPermittedStratificationAxis(const std::string& axis)
{
    return axis == "arithmetic_intensity" || axis == "working_set" || axis == "reduction_ratio";
}

/// @brief Parses and validates operation metadata (§4.2, §4.4).
/// Every `$q.*` reference in `graph_builder` must name a declared parameter.
inline MetadataLoad parseOperationMetadata(const nlohmann::json& root)
{
    MetadataLoad load;
    OperationMetadata metadata;

    const auto require = [&](const char* field, bool present) {
        if(!present)
        {
            load.errors.emplace_back(std::string("missing required field '") + field + "'");
        }
        return present;
    };

    require("schema_version", root.contains("schema_version"));
    require("operation", root.contains("operation"));
    require("parameters", root.contains("parameters"));
    require("stratification_axis", root.contains("stratification_axis"));
    require("graph_builder", root.contains("graph_builder"));

    metadata.schemaVersion = root.value("schema_version", "");
    metadata.operation = root.value("operation", "");
    metadata.displayName = root.value("display_name", "");
    metadata.description = root.value("description", "");
    metadata.stratificationAxis = root.value("stratification_axis", "");

    if(!metadata.stratificationAxis.empty()
       && !isPermittedStratificationAxis(metadata.stratificationAxis))
    {
        load.errors.push_back("stratification_axis '" + metadata.stratificationAxis
                              + "' is not one of arithmetic_intensity, working_set, "
                                "reduction_ratio");
    }

    if(root.contains("parameters"))
    {
        for(const auto& [name, body] : root.at("parameters").items())
        {
            Parameter parameter;
            parameter.name = name;
            parameter.description = body.value("description", "");

            const auto type = detail::parseParameterType(body.value("type", ""));
            if(!type.has_value())
            {
                load.errors.push_back("parameter '" + name + "' has no valid type");
                continue;
            }
            parameter.type = *type;

            if(body.contains("values"))
            {
                for(const auto& value : body.at("values"))
                {
                    parameter.values.push_back(value.get<std::string>());
                }
            }
            if(parameter.type == ParameterType::ENUM && parameter.values.empty())
            {
                load.errors.push_back("enum parameter '" + name + "' declares no values");
            }

            if(body.contains("range") && body.at("range").size() == 2)
            {
                // A null upper bound means only the floor is semantic (e.g. padding, §4.3.2).
                const auto& range = body.at("range");
                const auto low = range[0].get<int64_t>();
                parameter.range = {low,
                                   range[1].is_null() ? std::numeric_limits<int64_t>::max()
                                                      : range[1].get<int64_t>()};
            }
            if(body.contains("weights"))
            {
                if(parameter.type != ParameterType::ENUM)
                {
                    load.errors.push_back("parameter '" + name
                                          + "' declares weights but is not an enum");
                }
                else
                {
                    for(const auto& [value, weight] : body.at("weights").items())
                    {
                        if(std::find(parameter.values.begin(), parameter.values.end(), value)
                           == parameter.values.end())
                        {
                            std::string message = "parameter '";
                            message.append(name)
                                .append("' weights undeclared value '")
                                .append(value)
                                .append("'");
                            load.errors.push_back(std::move(message));
                        }
                        else if(!weight.is_number() || !(weight.get<double>() > 0.0))
                        {
                            std::string message = "parameter '";
                            message.append(name)
                                .append("' weight for '")
                                .append(value)
                                .append("' must be a number above 0");
                            load.errors.push_back(std::move(message));
                        }
                        else
                        {
                            parameter.weights[value] = weight.get<double>();
                        }
                    }
                }
            }
            if(body.contains("common_values"))
            {
                for(const auto& value : body.at("common_values"))
                {
                    parameter.commonValues.push_back(detail::jsonToValue(value));
                }
            }
            metadata.parameters.push_back(std::move(parameter));
        }
    }

    if(root.contains("regimes"))
    {
        for(const auto& [name, body] : root.at("regimes").items())
        {
            Regime regime;
            regime.parameter = body.value("parameter", "");
            regime.derived = body.value("derived", "");
            regime.description = body.value("description", "");
            if(body.contains("buckets"))
            {
                for(const auto& bucket : body.at("buckets"))
                {
                    regime.buckets.push_back(bucket);
                }
            }
            // §4.4 check 3.
            if(metadata.find(regime.parameter) == nullptr)
            {
                load.errors.push_back("regime '" + name + "' stratifies undeclared parameter '"
                                      + regime.parameter + "'");
            }
            metadata.regimes.emplace(name, std::move(regime));
        }
    }

    if(root.contains("regime_label"))
    {
        metadata.regimeLabel
            = detail::parseLabelAxes(root.at("regime_label"), "regime_label", metadata, load);
    }

    if(root.contains("form_label"))
    {
        metadata.formLabel
            = detail::parseLabelAxes(root.at("form_label"), "form_label", metadata, load);
    }

    if(root.contains("kernel_catalog"))
    {
        const auto& catalog = root.at("kernel_catalog");

        // Named objects: `value()` returns a temporary, and `items()` over one dangles.
        const auto fields = catalog.value("metadata", nlohmann::json::object());
        const auto enums = catalog.value("enums", nlohmann::json::object());
        const auto constants = catalog.value("constants", nlohmann::json::object());

        for(const auto& field : fields.items())
        {
            // Otherwise the pack would silently look like it carries no geometry.
            if(metadata.find(field.key()) == nullptr)
            {
                load.errors.push_back("kernel_catalog maps undeclared parameter '" + field.key()
                                      + "'");
                continue;
            }
            metadata.kernelCatalog.fields[field.key()] = field.value().get<std::string>();
        }

        for(const auto& mapping : enums.items())
        {
            const auto* parameter = metadata.find(mapping.key());
            if(parameter == nullptr)
            {
                load.errors.push_back("kernel_catalog declares values for undeclared parameter '"
                                      + mapping.key() + "'");
                continue;
            }
            if(metadata.kernelCatalog.fields.count(mapping.key()) == 0)
            {
                load.errors.push_back("kernel_catalog declares values for '" + mapping.key()
                                      + "' but maps no pack field to it");
            }

            for(const auto& value : mapping.value().items())
            {
                const auto declared = value.value().get<std::string>();
                // The target must be one of the parameter's declared values.
                if(parameter->type == ParameterType::ENUM
                   && std::find(parameter->values.begin(), parameter->values.end(), declared)
                          == parameter->values.end())
                {
                    load.errors.push_back("kernel_catalog maps '" + mapping.key() + "' onto '"
                                          + declared + "', which it does not declare");
                }
                metadata.kernelCatalog.enums[mapping.key()][value.key()] = declared;
            }
        }

        for(const auto& constant : constants.items())
        {
            const auto* parameter = metadata.find(constant.key());
            if(parameter == nullptr)
            {
                load.errors.push_back("kernel_catalog declares a constant for undeclared "
                                      "parameter '"
                                      + constant.key() + "'");
                continue;
            }
            if(metadata.kernelCatalog.fields.count(constant.key()) != 0)
            {
                load.errors.push_back("kernel_catalog declares a constant for '" + constant.key()
                                      + "', which it also reads from the pack");
                continue;
            }
            const auto& json = constant.value();
            const auto printed = json.is_string() ? json.get<std::string>() : json.dump();
            const auto wrongType = [&load, &constant, &printed](const char* expected) {
                load.errors.push_back("kernel_catalog fixes '" + constant.key() + "' at '" + printed
                                      + "', which is not " + expected);
            };

            switch(parameter->type)
            {
            // Unreachable today; required by the build, and refuses any future unhandled type.
            default:
                wrongType("a value of a type this loader can check");
                continue;

            case ParameterType::INT64:
                if(!json.is_number_integer() && !json.is_number_unsigned())
                {
                    wrongType("an integer");
                    continue;
                }
                metadata.kernelCatalog.constants[constant.key()] = json.get<int64_t>();
                break;

            case ParameterType::FLOAT64:
                if(!json.is_number())
                {
                    wrongType("a number");
                    continue;
                }
                metadata.kernelCatalog.constants[constant.key()] = json.get<double>();
                break;

            case ParameterType::BOOL:
                if(!json.is_boolean())
                {
                    wrongType("a boolean");
                    continue;
                }
                metadata.kernelCatalog.constants[constant.key()] = json.get<bool>();
                break;

            case ParameterType::ENUM:
                // Must be a declared value, as for an `enums` target.
                if(!json.is_string()
                   || std::find(parameter->values.begin(), parameter->values.end(), printed)
                          == parameter->values.end())
                {
                    wrongType("one of its declared values");
                    continue;
                }
                metadata.kernelCatalog.constants[constant.key()] = printed;
                break;
            }
        }
    }

    // What a model-shape file that predates a parameter means by it. Enums only, and each value
    // must be a declared one: a default no shape could take would be a corpus of other problems.
    // Named: `items()` over the temporary `value()` returns would dangle.
    const auto shapeDefaults = root.value("model_shape_defaults", nlohmann::json::object());
    for(const auto& [key, value] : shapeDefaults.items())
    {
        const auto* parameter = metadata.find(key);
        if(parameter == nullptr || parameter->type != ParameterType::ENUM)
        {
            load.errors.push_back("model_shape_defaults names '" + key
                                  + "', which is not a declared enum parameter");
        }
        else if(!value.is_string()
                || std::find(
                       parameter->values.begin(), parameter->values.end(), value.get<std::string>())
                       == parameter->values.end())
        {
            load.errors.push_back("model_shape_defaults sets '" + key
                                  + "' to a value it does not declare");
        }
        else
        {
            metadata.modelShapeDefaults[key] = value.get<std::string>();
        }
    }
    if(root.contains("graph_builder"))
    {
        const auto& builder = root.at("graph_builder");
        metadata.graphBuilder.function = builder.value("function", "");
        metadata.graphBuilder.source = builder.value("source", "");
        if(metadata.graphBuilder.function.empty())
        {
            load.errors.emplace_back("graph_builder declares no function");
        }
        if(builder.contains("let"))
        {
            detail::parseLets(builder.at("let"), metadata, metadata.graphBuilder, load);
        }

        std::vector<std::string> declared;
        for(const auto& argument : builder.value("arguments", nlohmann::json::array()))
        {
            BuilderArgument resolved;
            resolved.name = argument.value("name", "");

            const auto kind = detail::parseArgumentKind(argument.value("kind", ""));
            if(!kind.has_value())
            {
                load.errors.push_back("argument '" + resolved.name + "' has no valid kind");
                continue;
            }
            resolved.kind = *kind;
            resolved.source = argument.value("source", "");
            resolved.of = argument.value("of", "");
            if(argument.contains("map"))
            {
                // `map` re-spells the source's declared values for this argument alone: a role
                // whose type differs from the declared one (an fp8 forward's bf16 output).
                const auto* source = metadata.find(detail::queryReference(resolved.source));
                if(resolved.kind != BuilderArgument::Kind::DTYPE_OF
                   || !argument.at("map").is_object())
                {
                    load.errors.push_back("argument '" + resolved.name
                                          + "': 'map' is an object on a dtype_of argument");
                }
                else
                {
                    for(const auto& [from, to] : argument.at("map").items())
                    {
                        if(!to.is_string() || to.get<std::string>().empty())
                        {
                            load.errors.push_back("argument '" + resolved.name + "' maps '" + from
                                                  + "' to something that is not a dtype name");
                        }
                        else if(source == nullptr || source->type != ParameterType::ENUM
                                || std::find(source->values.begin(), source->values.end(), from)
                                       == source->values.end())
                        {
                            load.errors.push_back("argument '" + resolved.name + "' maps '" + from
                                                  + "', which '" + resolved.source
                                                  + "' does not declare");
                        }
                        else
                        {
                            resolved.dtypeMap[from] = to.get<std::string>();
                        }
                    }
                }
            }
            if(argument.contains("constant"))
            {
                resolved.constant = argument.at("constant");
            }
            else if(argument.contains("value") && resolved.kind == BuilderArgument::Kind::CONSTANT)
            {
                resolved.constant = argument.at("value");
            }

            if(resolved.kind == BuilderArgument::Kind::EXPR && argument.contains("value"))
            {
                try
                {
                    const auto& value = argument.at("value");
                    resolved.scalarExpression = !value.is_array();
                    std::vector<nlohmann::json> program;
                    std::vector<nlohmann::json> conditions;
                    if(resolved.scalarExpression)
                    {
                        program.push_back(value);
                    }
                    else
                    {
                        for(const auto& element : value)
                        {
                            const bool conditional = element.is_object() && element.size() == 2
                                                     && element.contains("when")
                                                     && element.contains("value");
                            program.push_back(conditional ? element.at("value") : element);
                            resolved.elementConditions.push_back(
                                conditional ? std::optional<size_t>(conditions.size())
                                            : std::nullopt);
                            if(conditional)
                            {
                                conditions.push_back(element.at("when"));
                            }
                        }
                        resolved.elementCount = program.size();
                        for(auto& condition : resolved.elementConditions)
                        {
                            if(condition.has_value())
                            {
                                *condition += resolved.elementCount;
                            }
                        }
                        program.insert(program.end(), conditions.begin(), conditions.end());
                    }
                    resolved.expressions = hipdnn_plugin_sdk::uhd::ExpressionSet(program);
                }
                catch(const std::exception& error)
                {
                    load.errors.push_back("argument '" + resolved.name + "': " + error.what());
                }
            }

            // §4.4 check 2: every $q.* reference resolves to a declared parameter.
            const auto checkReference = [&](const std::string& text) {
                const auto name = detail::queryReference(text);
                if(!name.empty() && metadata.find(name) == nullptr)
                {
                    load.errors.push_back("argument '" + resolved.name
                                          + "' references undeclared "
                                            "parameter '"
                                          + name + "'");
                }
            };
            checkReference(resolved.source);
            // Variables come from the evaluator, so nested expressions are covered too.
            const auto& lets = metadata.graphBuilder.letNames;
            for(const auto& variable : resolved.expressions.variables())
            {
                checkReference(variable);
                const auto let = detail::letReference(variable);
                if(!let.empty() && std::find(lets.begin(), lets.end(), let) == lets.end())
                {
                    load.errors.push_back("argument '" + resolved.name + "' reads '" + variable
                                          + "', which graph_builder's 'let' does not declare");
                }
            }

            if((resolved.kind == BuilderArgument::Kind::STRIDES_OF
                || resolved.kind == BuilderArgument::Kind::SAME_AS)
               && std::find(declared.begin(), declared.end(), resolved.of) == declared.end())
            {
                // Arguments resolve in declaration order; a forward reference cannot resolve.
                load.errors.push_back("argument '" + resolved.name + "' takes "
                                      + argument.value("kind", "") + " '" + resolved.of
                                      + "', which is not declared before it");
            }

            declared.push_back(resolved.name);
            metadata.graphBuilder.arguments.push_back(std::move(resolved));
        }
    }

    if(root.contains("constraints"))
    {
        try
        {
            metadata.constraints = hipdnn_plugin_sdk::uhd::ExpressionSet(
                root.at("constraints").get<std::vector<nlohmann::json>>());
            for(const auto& variable : metadata.constraints.variables())
            {
                const auto name = detail::queryReference(variable);
                if(!name.empty() && metadata.find(name) == nullptr)
                {
                    load.errors.push_back("constraint references undeclared parameter '" + name
                                          + "'");
                }
            }
            // A top-level clause that makes a parameter a multiple of a constant is part of
            // the problem's definition: the search draws and walks that parameter at that
            // multiple (Parameter::step), the least common multiple when several apply.
            for(const auto& clause : root.at("constraints"))
            {
                if(const auto required = detail::requiredMultiple(clause))
                {
                    for(auto& parameter : metadata.parameters)
                    {
                        if(parameter.name == required->first
                           && parameter.type == ParameterType::INT64)
                        {
                            parameter.step = std::lcm(parameter.step, required->second);
                        }
                    }
                }
                if(const auto divisor = detail::requiredParameterDivisor(clause))
                {
                    const auto* lhs = metadata.find(divisor->first);
                    const auto* rhs = metadata.find(divisor->second);
                    if(lhs != nullptr && rhs != nullptr && lhs->type == ParameterType::INT64
                       && rhs->type == ParameterType::INT64
                       && std::find(metadata.parameterDivisors.begin(),
                                    metadata.parameterDivisors.end(),
                                    *divisor)
                              == metadata.parameterDivisors.end())
                    {
                        metadata.parameterDivisors.push_back(*divisor);
                    }
                }
            }
        }
        catch(const std::exception& error)
        {
            load.errors.push_back("constraint: " + std::string(error.what()));
        }
    }

    if(root.contains("archetypes"))
    {
        for(const auto& entry : root.at("archetypes"))
        {
            Archetype archetype;
            archetype.name = entry.value("name", "");
            archetype.source = entry.value("source", "");
            archetype.note = entry.value("note", "");

            if(archetype.name.empty())
            {
                load.errors.emplace_back("an archetype declares no name");
            }

            // Named object: `items()` over a temporary dangles.
            const nlohmann::json declaredValues = entry.value("values", nlohmann::json::object());
            for(const auto& [name, list] : declaredValues.items())
            {
                // Catches a renamed parameter that would otherwise silently lose its anchor.
                if(metadata.find(name) == nullptr)
                {
                    load.errors.push_back("archetype '" + archetype.name
                                          + "' sets undeclared parameter '" + name + "'");
                    continue;
                }
                if(!list.is_array() || list.empty())
                {
                    load.errors.push_back("archetype '" + archetype.name + "' gives '" + name
                                          + "' no values");
                    continue;
                }
                archetype.values.emplace(name, list.get<std::vector<nlohmann::json>>());
            }

            // References must name a parameter the archetype sets; referents are drawn first.
            std::map<std::string, std::vector<std::string>> reads;
            for(const auto& parameter : metadata.parameters)
            {
                const auto found = archetype.values.find(parameter.name);
                if(found == archetype.values.end())
                {
                    continue;
                }
                for(const auto& value : found->second)
                {
                    if(!value.is_string())
                    {
                        continue;
                    }
                    const auto referenced = detail::queryReference(value.get<std::string>());
                    if(referenced.empty())
                    {
                        continue;
                    }
                    if(metadata.find(referenced) == nullptr)
                    {
                        load.errors.push_back("archetype '" + archetype.name + "' has '"
                                              + parameter.name + "' follow undeclared parameter '"
                                              + referenced + "'");
                    }
                    else if(archetype.values.count(referenced) == 0)
                    {
                        load.errors.push_back("archetype '" + archetype.name + "' has '"
                                              + parameter.name + "' follow '" + referenced
                                              + "', which the archetype does not set");
                    }
                    else
                    {
                        reads[parameter.name].push_back(referenced);
                    }
                }
            }
            std::string unresolved;
            if(auto order = detail::dependencyOrder(metadata.parameters, reads, unresolved))
            {
                archetype.drawOrder = std::move(*order);
            }
            else
            {
                load.errors.push_back("archetype '" + archetype.name
                                      + "' has references that form a cycle among " + unresolved);
            }
            metadata.archetypes.push_back(std::move(archetype));
        }
    }

    if(root.contains("neighbourhood"))
    {
        for(const auto& [name, body] : root.at("neighbourhood").items())
        {
            if(metadata.find(name) == nullptr)
            {
                load.errors.push_back("neighbourhood describes undeclared parameter '" + name
                                      + "'");
                continue;
            }

            Neighbourhood hood;
            hood.parameter = name;
            const auto kind = detail::parseNeighbourhoodKind(body.value("kind", ""));
            if(!kind.has_value())
            {
                load.errors.push_back("parameter '" + name
                                      + "' declares unknown neighbourhood kind '"
                                      + body.value("kind", "") + "'");
                continue;
            }
            hood.kind = *kind;
            hood.factors = body.value("factors", std::vector<double>{});
            // `of` is an alignment for "multiple" and a name for "mirror"; read by JSON type so
            // a mismatch is reported by the per-kind checks below rather than throwing.
            if(body.contains("of") && body.at("of").is_number_integer())
            {
                hood.of = body.at("of").get<int64_t>();
            }
            hood.steps = body.value("steps", std::vector<int64_t>{});
            hood.values = body.value("values", std::vector<int64_t>{});
            hood.ratios = body.value("ratios", std::vector<double>{});
            hood.hold = body.value("hold", std::vector<int64_t>{});
            if(body.contains("of") && body.at("of").is_string())
            {
                hood.mirrors = body.at("of").get<std::string>();
            }

            // Each kind must have something to move by; a no-op neighbourhood is an error.
            const std::string parameterName = name;
            const auto complain = [&load, &parameterName](const std::string& what) {
                std::string message = "parameter '";
                message += parameterName;
                message += "' neighbourhood ";
                message += what;
                load.errors.push_back(std::move(message));
            };
            if(body.contains("align_to"))
            {
                if(!body.at("align_to").is_string()
                   || body.at("align_to").get<std::string>().empty())
                {
                    complain("'align_to' must be a non-empty parameter name");
                }
                else
                {
                    hood.alignTo = body.at("align_to").get<std::string>();
                }
            }
            const auto& hoodBody = body;
            const auto parseBool = [&hoodBody, &complain](const char* key, bool& out) {
                if(!hoodBody.contains(key))
                {
                    return;
                }
                if(!hoodBody.at(key).is_boolean())
                {
                    complain(std::string("'") + key + "' must be a boolean");
                }
                else
                {
                    out = hoodBody.at(key).get<bool>();
                }
            };
            parseBool("keep_above_align", hood.keepAboveAlign);
            parseBool("tie_when_equal", hood.tieWhenEqual);
            parseBool("when_equal", hood.whenEqual);
            if(hood.kind != Neighbourhood::Kind::MULTIPLE
               && (!hood.alignTo.empty() || hood.keepAboveAlign || hood.tieWhenEqual))
            {
                complain(
                    "only 'multiple' accepts 'align_to', 'keep_above_align' or 'tie_when_equal'");
            }
            if(hood.kind != Neighbourhood::Kind::MIRROR && hood.whenEqual)
            {
                complain("only 'mirror' accepts 'when_equal'");
            }
            switch(hood.kind)
            {
            case Neighbourhood::Kind::SCALE:
                if(hood.factors.empty())
                {
                    complain("is 'scale' with no factors");
                }
                break;
            case Neighbourhood::Kind::MULTIPLE:
                if(hood.of <= 0)
                {
                    complain("is 'multiple' with no positive alignment");
                }
                if(hood.steps.empty())
                {
                    complain("is 'multiple' with no steps");
                }
                if((hood.keepAboveAlign || hood.tieWhenEqual) && hood.alignTo.empty())
                {
                    complain("sets 'keep_above_align' or 'tie_when_equal' without 'align_to'");
                }
                if(!hood.alignTo.empty())
                {
                    const auto* target = metadata.find(hood.alignTo);
                    if(target == nullptr)
                    {
                        complain("aligns to undeclared parameter '" + hood.alignTo + "'");
                    }
                    else if(target->type != ParameterType::INT64)
                    {
                        complain("aligns to non-integer parameter '" + hood.alignTo + "'");
                    }
                    else if(hood.alignTo == name)
                    {
                        complain("cannot align to itself");
                    }
                }
                break;
            case Neighbourhood::Kind::VALUES:
                if(hood.values.empty())
                {
                    complain("is 'values' with no values");
                }
                break;
            case Neighbourhood::Kind::MIRROR:
                if(hood.mirrors.empty())
                {
                    complain("is 'mirror' with no parameter to follow");
                }
                else if(metadata.find(hood.mirrors) == nullptr)
                {
                    {
                        std::string what = "follows undeclared parameter '";
                        what += hood.mirrors;
                        what += '\'';
                        complain(what);
                    }
                }
                break;
            default:
                break;
            }
            metadata.neighbourhood.emplace(name, std::move(hood));
        }
    }

    // A dependent moves after what it mirrors or aligns to, regardless of parsed key order.
    {
        std::map<std::string, std::vector<std::string>> reads;
        for(const auto& [name, hood] : metadata.neighbourhood)
        {
            if(hood.kind == Neighbourhood::Kind::MIRROR && !hood.mirrors.empty())
            {
                reads[name].push_back(hood.mirrors);
            }
            if(hood.kind == Neighbourhood::Kind::MULTIPLE && !hood.alignTo.empty())
            {
                // When alignTo conditionally mirrors this parameter (e.g. groups mirrors C when
                // equal), this parameter moves first: by base `of` on active-mirror anchors (where
                // the mirror then follows), and by the anchor's alignTo value on non-mirroring
                // anchors (where alignTo stays fixed). Otherwise move after alignTo to read its
                // perturbed value.
                const auto aligned = metadata.neighbourhood.find(hood.alignTo);
                const bool alignedMirrorsThis
                    = aligned != metadata.neighbourhood.end()
                      && aligned->second.kind == Neighbourhood::Kind::MIRROR
                      && aligned->second.mirrors == name;
                if(alignedMirrorsThis)
                {
                    const auto& mirrorHood = aligned->second;
                    if(!mirrorHood.whenEqual)
                    {
                        load.errors.push_back("parameter '" + name
                                              + "' neighbourhood cannot align to '" + hood.alignTo
                                              + "', which unconditionally mirrors it");
                    }
                    const bool hasNonUnitRatio = std::any_of(mirrorHood.ratios.begin(),
                                                             mirrorHood.ratios.end(),
                                                             [](double r) { return r != 1.0; });
                    if(hasNonUnitRatio)
                    {
                        load.errors.push_back("parameter '" + name
                                              + "' neighbourhood cannot align to '" + hood.alignTo
                                              + "', whose mirror uses non-unit ratios");
                    }
                    if(hood.tieWhenEqual)
                    {
                        load.errors.push_back("parameter '" + name
                                              + "' neighbourhood cannot set 'tie_when_equal' when '"
                                              + hood.alignTo + "' mirrors it");
                    }
                }
                else
                {
                    reads[name].push_back(hood.alignTo);
                }
            }
        }
        std::string unresolved;
        if(auto order = detail::dependencyOrder(metadata.parameters, reads, unresolved))
        {
            metadata.perturbationOrder = std::move(*order);
        }
        else
        {
            load.errors.push_back("neighbourhood dependencies form a cycle among " + unresolved);
        }
    }

    if(root.contains("mixture"))
    {
        const auto& body = root.at("mixture");
        metadata.mixture.archetypes = body.value("archetypes", 0.0);
        metadata.mixture.neighbourhood = body.value("neighbourhood", 0.0);
        metadata.mixture.exploration = body.value("exploration", 0.0);

        const auto total = metadata.mixture.archetypes + metadata.mixture.neighbourhood
                           + metadata.mixture.exploration;
        if(std::abs(total - 1.0) > 1e-6)
        {
            // Not normalised: shares must be declared exactly.
            load.errors.push_back("mixture shares total " + std::to_string(total) + ", not 1.0");
        }
    }
    else if(!metadata.archetypes.empty())
    {
        // Default shares when archetypes are declared without a mixture.
        metadata.mixture = Mixture{0.20, 0.60, 0.20};
    }

    if(metadata.mixture.neighbourhood > 0.0 && metadata.neighbourhood.empty())
    {
        load.errors.emplace_back(
            "mixture asks for neighbourhood samples but no neighbourhood is declared");
    }
    if((metadata.mixture.archetypes > 0.0 || metadata.mixture.neighbourhood > 0.0)
       && metadata.archetypes.empty())
    {
        load.errors.emplace_back("mixture asks for archetype samples but none are declared");
    }

    if(root.contains("variant_pack"))
    {
        for(const auto& entry : root.at("variant_pack"))
        {
            TensorFill fill;
            fill.tensor = entry.value("tensor", "");

            const auto kind = detail::parseFillKind(entry.value("fill", "zeros"));
            if(!kind.has_value())
            {
                // Refused, not defaulted to zeros.
                load.errors.push_back("tensor '" + fill.tensor + "' declares unknown fill '"
                                      + entry.value("fill", "") + "'");
                continue;
            }
            fill.kind = *kind;

            for(const auto& argument : entry.value("arguments", nlohmann::json::array()))
            {
                const auto text
                    = argument.is_string() ? argument.get<std::string>() : argument.dump();
                const auto name = detail::queryReference(text);
                if(!name.empty() && metadata.find(name) == nullptr)
                {
                    load.errors.push_back("tensor '" + fill.tensor
                                          + "' fill references "
                                            "undeclared parameter '"
                                          + name + "'");
                }
                fill.arguments.push_back(text);
            }
            metadata.variantPack.push_back(std::move(fill));
        }
    }

    load.metadata = std::move(metadata);
    return load;
}

} // namespace hipdnn_corpus_gen
