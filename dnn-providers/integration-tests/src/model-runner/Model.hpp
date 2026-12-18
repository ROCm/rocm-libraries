// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "model-runner/Positions.hpp"
#include "model-runner/ShapeExpr.hpp"

namespace hipdnn_integration_tests::model_runner
{

enum class Usage : std::uint8_t
{
    Common = 0,
    Rare = 1,
    Fringe = 2
};

struct AxisValue
{
    std::string id;
    Usage usage = Usage::Common;
    // Only the shapes generator picks a shapes-only value.
    bool shapesOnly = false;
};

struct Axis
{
    std::string id;
    std::vector<AxisValue> values;
    // The plain-base value. A child axis takes it when its parent starts to hold it.
    int baseValue = -1;
    // A child axis is held only when its parent holds a value marked true here.
    int parent = -1;
    std::vector<bool> activatingParentValues;
};

// Terms of axis and marked values. The condition holds when every axis is held with a marked value.
using Condition = std::vector<std::pair<int, std::vector<bool>>>;

enum class ExclusionCategory
{
    // The setting is not part of this operation.
    NotApplicable,
    // A real feature that the GPU reference cannot check.
    ReferenceUnsupported,
    // A real feature that the GPU reference checks but the runner cannot generate yet.
    BlockedByFramework
};

// Why a rule record is a declared limit and not a legality rule.
struct RuleGap
{
    ExclusionCategory category = ExclusionCategory::ReferenceUnsupported;
    std::string reason;
    // For each term of the record, the values that it marks, in the order the entry lists them.
    std::vector<std::vector<int>> declaredValues;
};

// A case breaks the rule when every term matches: the axis is held and its value is marked. A rule
// with no gap says what a graph can hold; a rule with a gap is a combination that the model
// declines to test.
struct ForbidRule
{
    std::string id;
    Condition terms;
    std::optional<RuleGap> gap = std::nullopt;
};

// A case breaks the limit when the expression, evaluated on the case's variables, is above max.
struct NumericLimit
{
    std::string id;
    ShapeExpr expr;
    std::int64_t max = 0;
};

// Axes that count as one setting. Bit t of `tiers` selects tier t of TIER_NAMES. A group with no
// bits set applies in every tier.
struct AxisGroup
{
    std::string id;
    std::vector<int> axes;
    unsigned tiers = 0;
};

// Fixed values of shape axes that the shapes generator puts into its cases together.
struct ShapeGroup
{
    std::string id;
    std::vector<std::pair<int, int>> values;
    // The first tier, as an index into TIER_NAMES, whose list can hold the group's cases.
    std::size_t minTier = 0;
};

// Which cases a run keeps: the real-model ones (shape group cases and pins with real_model), the
// others, or both.
enum class ShapesMode : std::uint8_t
{
    All,
    Real,
    Synthetic,
};

// One value index per axis. INACTIVE marks an axis that the case does not hold.
using Case = std::vector<int>;
inline constexpr int INACTIVE = -1;

// An integer that shapes and bindings read. It is one expression, or one expression per value
// of an axis (with an optional fallback for the other values).
struct Variable
{
    std::string id;
    int axis = -1;
    std::vector<std::optional<ShapeExpr>> byValue;
    std::optional<ShapeExpr> expr;
};

struct TensorDef
{
    std::string id;
    std::int64_t uid = 0;
    // The tensor exists only when this holds; an empty condition always holds.
    Condition when;
    std::vector<ShapeExpr> dims;
    // With dimsAxis >= 0, the dims list comes from dimsByValue at the case's value of that axis,
    // and `dims` is not used.
    int dimsAxis = -1;
    std::vector<std::vector<ShapeExpr>> dimsByValue;
    // Either one strides(perm, pad, view) form or one expression per dimension.
    std::vector<ShapeExpr> strides;
    // The data type: the value of dtypeAxis, else the fixed value id dtypeValue.
    int dtypeAxis = -1;
    std::string dtypeValue;
};

// A template value: an integer expression, a JSON literal, or per value of an axis a JSON literal
// or a list of integer expressions (a JSON array).
struct Binding
{
    std::string id;
    int axis = -1;
    std::vector<std::optional<std::string>> byValue;
    std::vector<std::optional<std::vector<ShapeExpr>>> listByValue;
    // Literal for the values that byValue does not list, or for a binding without an axis.
    std::optional<std::string> fallback;
    std::optional<ShapeExpr> expr;
};

// Fill recipes by tensor id. Each value is the JSON text of a bundle case's `inputs` entry.
using FillRecipes = std::map<std::string, std::string>;

// The fill profiles of one axis: per value of the axis, the recipes it sets, or nothing for a
// value that leaves the default fill.
struct FillProfileSet
{
    int axis = -1;
    std::vector<std::optional<FillRecipes>> byValue;
};

struct NamedBase
{
    std::string id;
    Case values;
};

struct SchemaExclusion
{
    std::string field;
    ExclusionCategory category = ExclusionCategory::NotApplicable;
    // BlockedByFramework only: what the runner needs to generate the setting.
    std::string needs;
    std::string reason;
};

struct Model
{
    std::string operation;
    std::vector<Axis> axes;
    TierCounts tierCounts{};
    std::uint64_t seed = 0;
    std::uint64_t generatorVersion = 0;
    // The first axis whose id starts with "dtype"; it names the case. -1 when there is none.
    int dtypeAxis = -1;
    std::vector<ForbidRule> rules;
    // Checked after the rules. firstViolatedRule gives limit k the index rules.size() + k.
    std::vector<NumericLimit> limits;
    std::vector<AxisGroup> groups;
    // The axis that the size classes form; -1 when the model has no size classes.
    int sizeClassAxis = -1;
    // Size class axis values of the shape tiers S, H, M and L, in that order. Only the
    // settings_stepwise_near_base generator puts a shape tier in a case. Empty when the model has
    // no shape tiers.
    std::vector<int> shapeTiers;
    // The axes that the shapes generator changes. It keeps every other axis at the base.
    std::vector<int> shapeAxes;
    // Shape axes whose values the shapes generator takes one at a time as a context. An axis of a
    // group stands for the whole group.
    std::vector<int> shapeContexts;
    // The shape group file in the model folder. Empty when the model names none.
    std::string shapeGroupsFile;
    std::vector<ShapeGroup> shapeGroups;
    // The settings that the shapes generator pairs with each shape group: an axis and its values.
    std::vector<std::pair<int, std::vector<int>>> shapeGroupPairs;
    // The cost of one case, and the largest cost of a case per tier in TIER_NAMES order.
    std::optional<ShapeExpr> cost;
    std::array<std::uint64_t, TIER_NAMES.size()> costLimits{};
    std::vector<Variable> variables;
    std::vector<TensorDef> tensors;
    std::vector<Binding> bindings;
    std::vector<FillProfileSet> fillProfiles;
    // Data-type value id to the graph JSON data-type name.
    std::map<std::string, std::string> dataTypes;
    std::vector<NamedBase> namedBases;
    std::vector<SchemaExclusion> schemaExclusions;

    // Filled by finalizeModel().
    std::vector<int> topoOrder;
    std::vector<std::vector<int>> children;
    std::vector<std::vector<int>> rulesOfAxis;
    // The builder and the sampler never pick a dead value. A value is dead when a one-term rule
    // forbids it, when it is a shape tier, or when it is shapes-only.
    std::vector<std::vector<bool>> dead;
    std::vector<int> settingOfAxis;
    std::vector<std::vector<int>> settingAxes;

    int axisIndex(const std::string& id) const;
    int variableIndex(const std::string& id) const;

    // The plain base: every top-level axis at its base value, child axes held as the parents say.
    Case baseCase() const;

    // The plain base when `name` is empty, else the named base. Throws std::runtime_error for an
    // unknown name.
    Case baseCase(const std::string& name) const;
};

// True when every term of the condition matches the case.
bool conditionHolds(const Condition& condition, const Case& c);

// Completes a partial case: unset axes take plain-base values, child axes follow their parents.
// `partial` holds INACTIVE for unset axes. Throws std::runtime_error when an explicitly set axis
// is not held under its parent, or when the result breaks a rule.
Case completeFromPlainBase(const Model& model, const Case& partial, const std::string& what);

// Sets dtypeAxis from the axis ids.
void assignDtypeAxis(Model& model);

// A "requires" rule as a forbid rule: when every `when` term matches, `axis` must hold a value
// marked in `allowed`. With an empty `when`, the rule applies whenever the case holds `axis`.
ForbidRule
    requiresRule(const std::string& id, Condition when, int axis, const std::vector<bool>& allowed);

// Fills the derived fields. Throws std::runtime_error on a parent cycle or an invalid base. With
// `checkPlainBase` false, the plain base may break a rule.
void finalizeModel(Model& model, bool checkPlainBase = true);

// A copy of the model whose settings also join the axes of the groups that apply in `tier`.
Model modelForTier(const Model& model, std::size_t tier);

bool ruleMatches(const ForbidRule& rule, const Case& c);

// Index of the first broken rule, or -1. A broken limit k gives model.rules.size() + k.
int firstViolatedRule(const Model& model, const Case& c);

// The id of the rule or limit at an index that firstViolatedRule gives.
const std::string& violatedRuleId(const Model& model, int index);

// True when the case is above none of the limits.
bool limitsHold(const std::vector<NumericLimit>& limits, const Model& model, const Case& c);

// True when no rule that names `axis` is broken and no limit is broken.
bool rulesOfAxisHold(const Model& model, const Case& c, int axis);

// True when an axis of the setting holds a value in both c and base, and the values differ.
// An axis that only one of them holds does not count.
bool settingDiffers(const Model& model, const Case& c, const Case& base, int setting);

// Number of settings (a group counts once) that differ from base.
std::size_t settingChanges(const Model& model, const Case& c, const Case& base);

std::uint64_t caseKeyOf(const Model& model, const Case& c);

// The key of a case that carries inline fill recipes. A case without them has the key that
// caseKeyOf(model, c) gives.
std::uint64_t caseKeyOf(const Model& model, const Case& c, const FillRecipes& pinFill);

// The recipe text of each tensor that the case fills, by tensor uid: the recipes of the profile
// that each held axis value names, then `pinFill`. A tensor that the case does not hold is
// skipped. The texts point into `model` and `pinFill`.
std::map<std::int64_t, const std::string*>
    fillRecipesOf(const Model& model, const Case& c, const FillRecipes& pinFill);

// The compact JSON text of `text` with object keys sorted. Throws std::runtime_error naming
// `where` when `text` is not a JSON object or when the input fill parser of the harness refuses
// it (an unknown kind, an unknown key, a malformed `values` list).
std::string canonicalFillRecipe(const std::string& text, const std::string& where);

// <operation>.<dtype value>_<key16>
std::string caseName(const Model& model, const Case& c, std::uint64_t key);

// axis=value pairs of the held axes, in model order, joined by commas.
std::string caseValues(const Model& model, const Case& c);

} // namespace hipdnn_integration_tests::model_runner
