// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/ModelLoader.hpp"

#include <algorithm>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <nlohmann/json.hpp>

#include "model-runner/CaseScope.hpp"
#include "model-runner/OpHooks.hpp"
#include "model-runner/detail/CaseBuilder.hpp"
#include "model-runner/detail/ShapesView.hpp"
#include "model-runner/detail/Yaml.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

using detail::YamlNode;

const std::string SIZE_CLASS_AXIS = "size_class";

std::uint64_t toCount(const YamlNode& node, const std::string& where)
{
    const std::string& text = node.asScalar(where);
    std::size_t used = 0;
    unsigned long long value = 0;
    try
    {
        value = std::stoull(text, &used);
    }
    catch(const std::exception&)
    {
        used = 0;
    }
    if(text.empty() || used != text.size() || text[0] == '-')
    {
        throw std::runtime_error(where + ": expected a non-negative integer, got '" + text + "'");
    }
    return value;
}

Usage toUsage(const std::string& text, const std::string& where)
{
    if(text == "common")
    {
        return Usage::Common;
    }
    if(text == "rare")
    {
        return Usage::Rare;
    }
    if(text == "fringe")
    {
        return Usage::Fringe;
    }
    throw std::runtime_error(where + ": usage must be common, rare or fringe, got '" + text + "'");
}

bool readShapesOnly(const YamlNode& node, const std::string& where)
{
    const YamlNode* flag = node.find("shapes_only");
    if(flag == nullptr)
    {
        return false;
    }
    const std::string& text = flag->asScalar(where + ".shapes_only");
    if(text != "true" && text != "false")
    {
        throw std::runtime_error(where + ": shapes_only must be true or false, got '" + text + "'");
    }
    return text == "true";
}

int valueIndex(const Axis& axis, const std::string& id)
{
    for(std::size_t v = 0; v < axis.values.size(); ++v)
    {
        if(axis.values[v].id == id)
        {
            return static_cast<int>(v);
        }
    }
    return -1;
}

int requireAxis(const Model& model, const std::string& id, const std::string& where)
{
    const int a = model.axisIndex(id);
    if(a < 0)
    {
        throw std::runtime_error(where + ": unknown axis '" + id + "'");
    }
    return a;
}

int requireValue(const Axis& axis, const std::string& id, const std::string& where)
{
    const int v = valueIndex(axis, id);
    if(v < 0)
    {
        throw std::runtime_error(where + ": axis " + axis.id + " has no value '" + id + "'");
    }
    return v;
}

// A value id or a list of value ids, as a mask over the axis values.
std::vector<bool> valueMask(const Axis& axis, const YamlNode& node, const std::string& where)
{
    std::vector<bool> mask(axis.values.size(), false);
    if(node.isSeq())
    {
        for(const YamlNode& item : node.seq)
        {
            mask[static_cast<std::size_t>(requireValue(axis, item.asScalar(where), where))] = true;
        }
    }
    else
    {
        mask[static_cast<std::size_t>(requireValue(axis, node.asScalar(where), where))] = true;
    }
    return mask;
}

Condition readCondition(const Model& model, const YamlNode& node, const std::string& where)
{
    if(!node.isMap() || node.map.empty())
    {
        throw std::runtime_error(where + ": a condition must be a non-empty map of axis to values");
    }
    Condition condition;
    for(const auto& [axisId, values] : node.map)
    {
        const int a = requireAxis(model, axisId, where);
        condition.emplace_back(a,
                               valueMask(model.axes[static_cast<std::size_t>(a)], values, where));
    }
    return condition;
}

// The values that each axis of a condition map marks, in the order the map lists them, without
// repeats. One list per axis, in the order of the map.
std::vector<std::vector<int>>
    declaredValues(const Model& model, const YamlNode& node, const std::string& where)
{
    std::vector<std::vector<int>> out;
    for(const auto& [axisId, values] : node.map)
    {
        const Axis& axis = model.axes[static_cast<std::size_t>(requireAxis(model, axisId, where))];
        std::vector<int> order;
        const auto add = [&](const YamlNode& item) {
            const int v = requireValue(axis, item.asScalar(where), where);
            if(std::find(order.begin(), order.end(), v) == order.end())
            {
                order.push_back(v);
            }
        };
        if(values.isSeq())
        {
            for(const YamlNode& item : values.seq)
            {
                add(item);
            }
        }
        else
        {
            add(values);
        }
        out.push_back(std::move(order));
    }
    return out;
}

ShapeExpr readExpr(const YamlNode& node, const std::string& where)
{
    try
    {
        return ShapeExpr::parse(node.asScalar(where));
    }
    catch(const std::runtime_error& e)
    {
        throw std::runtime_error(where + ": " + e.what());
    }
}

Axis readAxis(const YamlNode& node, const std::string& where)
{
    Axis axis;
    axis.id = node.at("id", where).asScalar(where + ".id");
    if(axis.id.rfind('#', 0) == 0)
    {
        throw std::runtime_error(where + ".id must not start with '#': '" + axis.id + "'");
    }
    const std::string axisWhere = where + " (" + axis.id + ")";
    const YamlNode& values = node.at("values", axisWhere);
    if(!values.isSeq() || values.seq.empty())
    {
        throw std::runtime_error(axisWhere + ": values must be a non-empty list");
    }
    for(const YamlNode& v : values.seq)
    {
        AxisValue value;
        value.id = v.at("id", axisWhere).asScalar(axisWhere + ".values.id");
        value.usage
            = toUsage(v.at("usage", axisWhere).asScalar(axisWhere + ".values.usage"), axisWhere);
        value.shapesOnly = readShapesOnly(v, axisWhere + " (" + value.id + ")");
        if(valueIndex(axis, value.id) >= 0)
        {
            throw std::runtime_error(axisWhere + ": duplicate value '" + value.id + "'");
        }
        axis.values.push_back(value);
    }
    const YamlNode* base = node.find("base");
    if(base == nullptr)
    {
        if(node.find("parent") == nullptr)
        {
            throw std::runtime_error(axisWhere + ": a top-level axis needs a base value");
        }
    }
    else
    {
        axis.baseValue = requireValue(axis, base->asScalar(axisWhere + ".base"), axisWhere);
    }
    return axis;
}

void readParents(Model& model, const YamlNode& axes, const std::string& where)
{
    for(std::size_t i = 0; i < axes.seq.size(); ++i)
    {
        const YamlNode* parent = axes.seq[i].find("parent");
        if(parent == nullptr)
        {
            continue;
        }
        Axis& axis = model.axes[i];
        const std::string axisWhere = where + ": axis " + axis.id;
        if(!parent->isMap() || parent->map.size() != 1)
        {
            throw std::runtime_error(axisWhere + ": parent must name one axis");
        }
        const int p = requireAxis(model, parent->map[0].first, axisWhere);
        axis.parent = p;
        axis.activatingParentValues
            = valueMask(model.axes[static_cast<std::size_t>(p)], parent->map[0].second, axisWhere);
    }
}

void readSizeClasses(Model& model, const YamlNode& node, const std::string& where)
{
    if(model.axisIndex(SIZE_CLASS_AXIS) >= 0)
    {
        throw std::runtime_error(where + ": axis id " + SIZE_CLASS_AXIS
                                 + " is reserved for the size classes");
    }
    const YamlNode& classes = node.at("classes", where);
    if(!classes.isSeq() || classes.seq.empty())
    {
        throw std::runtime_error(where + ": classes must be a non-empty list");
    }
    Axis axis;
    axis.id = SIZE_CLASS_AXIS;
    std::vector<Variable> variables;
    for(std::size_t c = 0; c < classes.seq.size(); ++c)
    {
        const YamlNode& entry = classes.seq[c];
        AxisValue value;
        value.id = entry.at("id", where).asScalar(where + ".classes.id");
        const std::string classWhere = where + " (" + value.id + ")";
        value.usage = toUsage(entry.at("usage", classWhere).asScalar(classWhere), classWhere);
        value.shapesOnly = readShapesOnly(entry, classWhere);
        if(valueIndex(axis, value.id) >= 0)
        {
            throw std::runtime_error(classWhere + ": duplicate size class");
        }
        axis.values.push_back(value);
        const YamlNode& values = entry.at("values", classWhere);
        if(c == 0)
        {
            for(const auto& item : values.map)
            {
                Variable v;
                v.id = item.first;
                variables.push_back(std::move(v));
            }
        }
        if(values.map.size() != variables.size())
        {
            throw std::runtime_error(classWhere + ": every size class must name the same values");
        }
        for(Variable& v : variables)
        {
            v.byValue.push_back(readExpr(values.at(v.id, classWhere), classWhere + "." + v.id));
        }
    }
    axis.baseValue = requireValue(axis, node.at("base", where).asScalar(where + ".base"), where);
    model.sizeClassAxis = static_cast<int>(model.axes.size());
    model.axes.push_back(std::move(axis));
    for(Variable& v : variables)
    {
        v.axis = model.sizeClassAxis;
        model.variables.push_back(std::move(v));
    }
}

void readShapeTiers(Model& model, const YamlNode& node, const std::string& where)
{
    if(model.sizeClassAxis < 0)
    {
        throw std::runtime_error(where + ": shape tiers need size_classes");
    }
    static const char* const SHAPE_TIER_IDS[] = {"S", "H", "M", "L"};
    if(!node.isSeq() || node.seq.size() != std::size(SHAPE_TIER_IDS))
    {
        throw std::runtime_error(where + ": give the shape tiers S, H, M and L in that order");
    }
    Axis& axis = model.axes[static_cast<std::size_t>(model.sizeClassAxis)];
    for(std::size_t t = 0; t < node.seq.size(); ++t)
    {
        const YamlNode& entry = node.seq[t];
        const std::string id = entry.at("id", where).asScalar(where + ".id");
        const std::string tierWhere = where + " (" + id + ")";
        if(id != SHAPE_TIER_IDS[t] || valueIndex(axis, id) >= 0)
        {
            throw std::runtime_error(tierWhere
                                     + ": give the shape tiers S, H, M and L in that order");
        }
        const YamlNode& values = entry.at("values", tierWhere);
        std::size_t named = 0;
        for(Variable& v : model.variables)
        {
            if(v.axis != model.sizeClassAxis)
            {
                continue;
            }
            v.byValue.push_back(readExpr(values.at(v.id, tierWhere), tierWhere + "." + v.id));
            ++named;
        }
        if(values.map.size() != named)
        {
            throw std::runtime_error(tierWhere + ": a shape tier must name the size class values");
        }
        model.shapeTiers.push_back(static_cast<int>(axis.values.size()));
        axis.values.push_back({id, Usage::Common});
    }
}

void readVariables(Model& model, const YamlNode& node, const std::string& where)
{
    for(const auto& [name, entry] : node.map)
    {
        if(model.variableIndex(name) >= 0)
        {
            throw std::runtime_error(where + ": duplicate variable '" + name + "'");
        }
        const std::string varWhere = where + "." + name;
        Variable v;
        v.id = name;
        if(entry.isScalar())
        {
            v.expr = readExpr(entry, varWhere);
        }
        else
        {
            v.axis = requireAxis(model, entry.at("by", varWhere).asScalar(varWhere), varWhere);
            const Axis& axis = model.axes[static_cast<std::size_t>(v.axis)];
            v.byValue.resize(axis.values.size());
            for(const auto& [valueId, expr] : entry.at("values", varWhere).map)
            {
                v.byValue[static_cast<std::size_t>(requireValue(axis, valueId, varWhere))]
                    = readExpr(expr, varWhere + "." + valueId);
            }
            if(const YamlNode* fallback = entry.find("default"); fallback != nullptr)
            {
                v.expr = readExpr(*fallback, varWhere + ".default");
            }
        }
        model.variables.push_back(std::move(v));
    }
}

void readBindings(Model& model,
                  const YamlNode& node,
                  const std::string& where,
                  std::vector<Binding>& out)
{
    for(const auto& [name, entry] : node.map)
    {
        const std::string bindWhere = where + "." + name;
        for(const Binding& seen : out)
        {
            if(seen.id == name)
            {
                throw std::runtime_error(bindWhere + ": duplicate binding");
            }
        }
        Binding b;
        b.id = name;
        if(entry.isScalar())
        {
            b.expr = readExpr(entry, bindWhere);
        }
        else if(const YamlNode* literal = entry.find("literal"); literal != nullptr)
        {
            b.fallback = literal->asScalar(bindWhere + ".literal");
        }
        else
        {
            b.axis = requireAxis(model, entry.at("by", bindWhere).asScalar(bindWhere), bindWhere);
            const Axis& axis = model.axes[static_cast<std::size_t>(b.axis)];
            b.byValue.resize(axis.values.size());
            b.listByValue.resize(axis.values.size());
            for(const auto& [valueId, text] : entry.at("values", bindWhere).map)
            {
                const auto v = static_cast<std::size_t>(requireValue(axis, valueId, bindWhere));
                if(text.isSeq())
                {
                    std::vector<ShapeExpr> list;
                    for(const YamlNode& e : text.seq)
                    {
                        list.push_back(readExpr(e, bindWhere + "." + valueId));
                    }
                    b.listByValue[v] = std::move(list);
                }
                else
                {
                    b.byValue[v] = text.asScalar(bindWhere + "." + valueId);
                }
            }
            if(const YamlNode* fallback = entry.find("default"); fallback != nullptr)
            {
                b.fallback = fallback->asScalar(bindWhere + ".default");
            }
        }
        out.push_back(std::move(b));
    }
}

// The fill profiles: per axis, per value of the axis, a recipe per tensor id. A recipe is the
// JSON text of a bundle case's `inputs` entry. A value without a profile leaves the default fill.
void readFillProfiles(Model& model, const YamlNode& node, const std::string& where)
{
    if(!node.isMap())
    {
        throw std::runtime_error(where + ": must be a map");
    }
    std::map<std::string, std::string> axisOfTensor;
    for(const auto& [axisId, profiles] : node.map)
    {
        const std::string axisWhere = where + "." + axisId;
        const int a = requireAxis(model, axisId, axisWhere);
        const Axis& axis = model.axes[static_cast<std::size_t>(a)];
        if(!profiles.isMap())
        {
            throw std::runtime_error(axisWhere + ": must be a map");
        }
        FillProfileSet set;
        set.axis = a;
        set.byValue.resize(axis.values.size());
        for(const auto& [profileId, tensors] : profiles.map)
        {
            const std::string profileWhere = axisWhere + "." + profileId;
            const auto v = static_cast<std::size_t>(requireValue(axis, profileId, profileWhere));
            if(!tensors.isMap())
            {
                throw std::runtime_error(profileWhere + ": must be a map");
            }
            if(tensors.map.empty())
            {
                throw std::runtime_error(profileWhere + ": needs a tensor");
            }
            FillRecipes recipes;
            for(const auto& [tensorId, recipe] : tensors.map)
            {
                const std::string tensorWhere = profileWhere + "." + tensorId;
                if(findTensor(model, tensorId) == nullptr)
                {
                    throw std::runtime_error(tensorWhere + ": no tensor with this id");
                }
                const auto [owner, added] = axisOfTensor.emplace(tensorId, axisId);
                if(!added && owner->second != axisId)
                {
                    throw std::runtime_error(tensorWhere + ": tensor " + tensorId
                                             + " is filled by axes " + owner->second + " and "
                                             + axisId);
                }
                const std::string& text = recipe.asScalar(tensorWhere);
                canonicalFillRecipe(text, tensorWhere);
                recipes.emplace(tensorId, text);
            }
            set.byValue[v] = std::move(recipes);
        }
        model.fillProfiles.push_back(std::move(set));
    }
}

void readTensors(Model& model, const YamlNode& node, const std::string& where)
{
    if(!node.isSeq())
    {
        throw std::runtime_error(where + ": tensors must be a list");
    }
    for(const YamlNode& entry : node.seq)
    {
        TensorDef t;
        t.id = entry.at("id", where).asScalar(where + ".id");
        const std::string tWhere = where + " (" + t.id + ")";
        for(const TensorDef& seen : model.tensors)
        {
            if(seen.id == t.id)
            {
                throw std::runtime_error(tWhere + ": duplicate tensor");
            }
        }
        t.uid = static_cast<std::int64_t>(toCount(entry.at("uid", tWhere), tWhere + ".uid"));
        if(const YamlNode* when = entry.find("when"); when != nullptr)
        {
            t.when = readCondition(model, *when, tWhere + ".when");
        }
        const YamlNode& dims = entry.at("dims", tWhere);
        if(dims.isSeq())
        {
            for(const YamlNode& d : dims.seq)
            {
                t.dims.push_back(readExpr(d, tWhere + ".dims"));
            }
        }
        else
        {
            const std::string dWhere = tWhere + ".dims";
            t.dimsAxis = requireAxis(model, dims.at("by", dWhere).asScalar(dWhere), dWhere);
            const Axis& axis = model.axes[static_cast<std::size_t>(t.dimsAxis)];
            t.dimsByValue.resize(axis.values.size());
            for(const auto& [valueId, list] : dims.at("values", dWhere).map)
            {
                auto& out
                    = t.dimsByValue[static_cast<std::size_t>(requireValue(axis, valueId, dWhere))];
                for(const YamlNode& d : list.seq)
                {
                    out.push_back(readExpr(d, dWhere + "." + valueId));
                }
            }
            for(std::size_t v = 0; v < axis.values.size(); ++v)
            {
                if(t.dimsByValue[v].empty())
                {
                    throw std::runtime_error(dWhere + ": no list for value " + axis.values[v].id);
                }
            }
        }
        const YamlNode& strides = entry.at("strides", tWhere);
        if(strides.isSeq())
        {
            for(const YamlNode& s : strides.seq)
            {
                t.strides.push_back(readExpr(s, tWhere + ".strides"));
            }
        }
        else
        {
            t.strides.push_back(readExpr(strides, tWhere + ".strides"));
            if(!t.strides[0].isStrides())
            {
                throw std::runtime_error(tWhere + ": strides must be a list or strides(...)");
            }
        }
        const YamlNode& dtype = entry.at("dtype", tWhere);
        if(dtype.isScalar())
        {
            t.dtypeAxis = requireAxis(model, dtype.scalar, tWhere + ".dtype");
        }
        else
        {
            t.dtypeValue = dtype.at("value", tWhere + ".dtype").asScalar(tWhere + ".dtype.value");
        }
        model.tensors.push_back(std::move(t));
    }
}

std::vector<int> readAxisList(const Model& model, const YamlNode& node, const std::string& where)
{
    if(!node.isSeq())
    {
        throw std::runtime_error(where + ": expected a list of axis ids");
    }
    std::vector<int> axes;
    for(const YamlNode& item : node.seq)
    {
        const std::string id = item.asScalar(where);
        const int a = requireAxis(model, id, where);
        for(const int seen : axes)
        {
            if(seen == a)
            {
                throw std::runtime_error(where + ": duplicate axis '" + id + "'");
            }
        }
        axes.push_back(a);
    }
    return axes;
}

void readShapeKeys(Model& model, const YamlNode& root, const std::string& where)
{
    if(const YamlNode* node = root.find("shape_axes"); node != nullptr)
    {
        model.shapeAxes = readAxisList(model, *node, where + ": shape_axes");
    }
    const auto isShapeAxis = [&model](int a) {
        return std::find(model.shapeAxes.begin(), model.shapeAxes.end(), a)
               != model.shapeAxes.end();
    };
    if(const YamlNode* node = root.find("shape_contexts"); node != nullptr)
    {
        model.shapeContexts = readAxisList(model, *node, where + ": shape_contexts");
        for(const int a : model.shapeContexts)
        {
            if(!isShapeAxis(a))
            {
                throw std::runtime_error(where + ": shape_contexts: axis "
                                         + model.axes[static_cast<std::size_t>(a)].id
                                         + " is not in shape_axes");
            }
        }
    }
    for(const AxisGroup& group : model.groups)
    {
        const auto inside = std::count_if(group.axes.begin(), group.axes.end(), isShapeAxis);
        if(inside != 0 && static_cast<std::size_t>(inside) != group.axes.size())
        {
            throw std::runtime_error(where + ": group " + group.id
                                     + " has axes inside and outside shape_axes");
        }
    }
}

bool isShapeAxis(const Model& model, int a)
{
    return std::find(model.shapeAxes.begin(), model.shapeAxes.end(), a) != model.shapeAxes.end();
}

void readShapeGroups(Model& model,
                     const YamlNode& node,
                     const std::string& where,
                     const ModelFileReader& readFile)
{
    model.shapeGroupsFile = node.at("file", where).asScalar(where + ".file");
    for(const auto& [id, values] : node.at("pair_with", where).map)
    {
        const std::string pairWhere = where + ".pair_with." + id;
        const int a = requireAxis(model, id, pairWhere);
        if(!isShapeAxis(model, a))
        {
            throw std::runtime_error(pairWhere + ": axis " + id + " is not in shape_axes");
        }
        std::vector<int> picked;
        for(const YamlNode& value : values.seq)
        {
            picked.push_back(requireValue(
                model.axes[static_cast<std::size_t>(a)], value.asScalar(pairWhere), pairWhere));
        }
        model.shapeGroupPairs.emplace_back(a, std::move(picked));
    }
    const std::optional<std::string> text
        = readFile ? readFile(model.shapeGroupsFile) : std::nullopt;
    if(!text)
    {
        throw std::runtime_error(where + ": the file " + model.shapeGroupsFile + " is missing");
    }
    const YamlNode groups = detail::parseYaml(*text, model.shapeGroupsFile);
    std::set<std::vector<std::pair<int, int>>> seen;
    for(const YamlNode& entry : groups.seq)
    {
        ShapeGroup group;
        group.id = entry.at("id", model.shapeGroupsFile).asScalar(model.shapeGroupsFile);
        const std::string groupWhere = model.shapeGroupsFile + ": group " + group.id;
        for(const auto& [axisId, value] : entry.at("values", groupWhere).map)
        {
            const int a = requireAxis(model, axisId, groupWhere);
            if(!isShapeAxis(model, a))
            {
                throw std::runtime_error(groupWhere + ": axis " + axisId + " is not in shape_axes");
            }
            for(const auto& pair : model.shapeGroupPairs)
            {
                if(pair.first == a)
                {
                    throw std::runtime_error(groupWhere + ": axis " + axisId
                                             + " is also in shape_groups.pair_with");
                }
            }
            group.values.emplace_back(a,
                                      requireValue(model.axes[static_cast<std::size_t>(a)],
                                                   value.asScalar(groupWhere),
                                                   groupWhere));
        }
        std::vector<std::pair<int, int>> sorted = group.values;
        std::sort(sorted.begin(), sorted.end());
        if(!seen.insert(sorted).second)
        {
            throw std::runtime_error(groupWhere + ": another group has the same values");
        }
        if(const YamlNode* tier = entry.find("min_tier"); tier != nullptr)
        {
            const std::string& name = tier->asScalar(groupWhere + ".min_tier");
            const auto at = std::find(TIER_NAMES.begin(), TIER_NAMES.end(), name);
            if(at == TIER_NAMES.end())
            {
                throw std::runtime_error(groupWhere + ": min_tier " + name
                                         + " is not quick, standard, comprehensive or full");
            }
            group.minTier = static_cast<std::size_t>(at - TIER_NAMES.begin());
        }
        model.shapeGroups.push_back(std::move(group));
    }
}

// A shape axis value with no entry in a variable that maps the axis values and has no default
// leaves that variable without a size.
void checkShapeAxisVariables(const Model& model, const std::string& where)
{
    for(const Variable& v : model.variables)
    {
        if(v.axis < 0 || v.expr || !isShapeAxis(model, v.axis))
        {
            continue;
        }
        const Axis& axis = model.axes[static_cast<std::size_t>(v.axis)];
        for(std::size_t i = 0; i < axis.values.size(); ++i)
        {
            if(!v.byValue[i])
            {
                throw std::runtime_error(where + ": variables." + v.id + ": shape axis " + axis.id
                                         + " value " + axis.values[i].id
                                         + " has no entry and the variable has no default");
            }
        }
    }
}

void checkShapeGroupsBuild(const Model& model)
{
    const Model view = detail::shapesView(model);
    const detail::CaseBuilder builder(view, model.baseCase());
    for(const ShapeGroup& group : model.shapeGroups)
    {
        Case c;
        if(!builder.buildWithRetries(group.values, detail::BuildLimits{}, 4, c))
        {
            throw std::runtime_error(model.shapeGroupsFile + ": group " + group.id
                                     + " has no valid case");
        }
    }
}

void readCost(Model& model, const YamlNode& node, const std::string& where)
{
    model.cost = readExpr(node.at("expression", where), where + ".expression");
    const YamlNode& limits = node.at("limits", where);
    for(std::size_t t = 0; t < TIER_NAMES.size(); ++t)
    {
        const std::string name(TIER_NAMES[t]);
        const std::string limitWhere = where + ".limits." + name;
        model.costLimits[t] = toCount(limits.at(name, where + ".limits"), limitWhere);
        if(model.costLimits[t] == 0)
        {
            throw std::runtime_error(limitWhere + " must be at least 1");
        }
        if(t > 0 && model.costLimits[t] < model.costLimits[t - 1])
        {
            throw std::runtime_error(where + ": the cost limit of tier " + name
                                     + " is smaller than the tier below it");
        }
    }
}

void readRules(Model& model, const YamlNode& node, const std::string& where)
{
    std::vector<ForbidRule> rules;
    for(const YamlNode& rule : node.seq)
    {
        readRule(model, rule, where, RuleSource::Model, rules);
    }
    model.rules.insert(model.rules.end(), rules.begin(), rules.end());
}

// Reads the keys that every form of an exclusions entry shares: the category, its needs, and the
// reason. `field` stays empty.
SchemaExclusion readExclusionKeys(const YamlNode& entry, const std::string& entryWhere)
{
    if(entry.find("reference") != nullptr)
    {
        throw std::runtime_error(entryWhere
                                 + ": reference is not a key of an exclusion: "
                                   "reference_unsupported means the GPU reference cannot check it");
    }
    SchemaExclusion exclusion;
    exclusion.reason = entry.at("reason", entryWhere).asScalar(entryWhere + ".reason");
    if(exclusion.reason.find_first_not_of(" \t\r\n") == std::string::npos)
    {
        throw std::runtime_error(entryWhere + ": reason must not be empty");
    }
    const std::string& category
        = entry.at("category", entryWhere).asScalar(entryWhere + ".category");
    if(category == "not_applicable")
    {
        exclusion.category = ExclusionCategory::NotApplicable;
    }
    else if(category == "reference_unsupported")
    {
        exclusion.category = ExclusionCategory::ReferenceUnsupported;
    }
    else if(category == "blocked_by_framework")
    {
        exclusion.category = ExclusionCategory::BlockedByFramework;
        exclusion.needs = entry.at("needs", entryWhere).asScalar(entryWhere + ".needs");
        if(exclusion.needs.find_first_not_of(" \t\r\n") == std::string::npos)
        {
            throw std::runtime_error(entryWhere + ": needs must not be empty");
        }
    }
    else
    {
        throw std::runtime_error(entryWhere
                                 + ": category must be not_applicable, reference_unsupported or "
                                   "blocked_by_framework, got '"
                                 + category + "'");
    }
    return exclusion;
}

// Reads `exclusions:`. A field-form and a hybrid entry go to model.schemaExclusions. The records
// of a rule-form and a hybrid entry follow the records of `rules:`, in the order of the entries,
// each with the gap of its entry.
void readExclusions(Model& model, const YamlNode& node, const std::string& where)
{
    std::vector<ForbidRule> gapRules;
    if(!node.isSeq())
    {
        throw std::runtime_error(where + " must be a list of entries");
    }
    for(const YamlNode& entry : node.seq)
    {
        const YamlNode* field = entry.find("field");
        const YamlNode* forbid = entry.find("forbid");
        if(field == nullptr && forbid == nullptr)
        {
            throw std::runtime_error(where + ": give field, forbid, or both");
        }
        const std::string name = field != nullptr ? field->asScalar(where + ".field")
                                                  : entry.at("id", where).asScalar(where + ".id");
        const std::string entryWhere = where + " " + name;
        SchemaExclusion exclusion = readExclusionKeys(entry, entryWhere);
        if(forbid != nullptr)
        {
            if(entry.find("requires") != nullptr || entry.find("only") != nullptr
               || entry.find("gpus") != nullptr)
            {
                throw std::runtime_error(entryWhere + ": exclusion entries take forbid only");
            }
            if(exclusion.category == ExclusionCategory::NotApplicable)
            {
                throw std::runtime_error(
                    entryWhere
                    + ": a combination that no graph can hold is a rule, not a not_applicable "
                      "exclusion");
            }
            if(field == nullptr && exclusion.category == ExclusionCategory::BlockedByFramework)
            {
                throw std::runtime_error(entryWhere
                                         + ": a rule-form entry must be reference_unsupported");
            }
            const std::string id = entry.at("id", entryWhere).asScalar(entryWhere + ".id");
            if(id.find_first_not_of(" \t\r\n") == std::string::npos)
            {
                throw std::runtime_error(entryWhere + ": id must not be empty");
            }
            if(forbid->isSeq() && forbid->seq.empty())
            {
                throw std::runtime_error(entryWhere + ": forbid must not be empty");
            }
            const auto add = [&](const YamlNode& item) {
                Condition terms = readCondition(model, item, entryWhere);
                if(field != nullptr && terms.size() != 1)
                {
                    throw std::runtime_error(
                        entryWhere
                        + ": the forbid of a hybrid entry must name exactly one axis in each map");
                }
                gapRules.push_back({id,
                                    std::move(terms),
                                    RuleGap{exclusion.category,
                                            exclusion.reason,
                                            declaredValues(model, item, entryWhere)}});
            };
            if(forbid->isSeq())
            {
                for(const YamlNode& item : forbid->seq)
                {
                    add(item);
                }
            }
            else
            {
                add(*forbid);
            }
        }
        if(field != nullptr)
        {
            exclusion.field = name;
            model.schemaExclusions.push_back(std::move(exclusion));
        }
    }
    model.rules.insert(model.rules.end(), gapRules.begin(), gapRules.end());
}

std::vector<NamedBase> readBases(const Model& model, const YamlNode& node, const std::string& where)
{
    std::vector<NamedBase> bases;
    for(const auto& [name, values] : node.map)
    {
        const std::string baseWhere = where + "." + name;
        Case partial(model.axes.size(), INACTIVE);
        for(const auto& [axisId, value] : values.map)
        {
            const int a = requireAxis(model, axisId, baseWhere);
            partial[static_cast<std::size_t>(a)] = requireValue(
                model.axes[static_cast<std::size_t>(a)], value.asScalar(baseWhere), baseWhere);
        }
        bases.push_back({name, completeFromPlainBase(model, partial, "base " + name)});
    }
    return bases;
}

// Checks that every name an expression reads is a variable, and evaluates every tensor, every
// binding and the cost of the plain base.
void checkNames(const Model& model, const std::string& where)
{
    auto check = [&](const ShapeExpr& e, const std::string& owner) {
        for(const std::string& n : e.names())
        {
            if(model.variableIndex(n) < 0)
            {
                throw std::runtime_error(where + ": " + owner + " reads unknown variable '" + n
                                         + "'");
            }
        }
    };
    for(const Variable& v : model.variables)
    {
        if(v.expr)
        {
            check(*v.expr, "variable " + v.id);
        }
        for(const auto& e : v.byValue)
        {
            if(e)
            {
                check(*e, "variable " + v.id);
            }
        }
    }
    for(const TensorDef& t : model.tensors)
    {
        for(const ShapeExpr& e : t.dims)
        {
            check(e, "tensor " + t.id);
        }
        for(const auto& list : t.dimsByValue)
        {
            for(const ShapeExpr& e : list)
            {
                check(e, "tensor " + t.id);
            }
        }
        for(const ShapeExpr& e : t.strides)
        {
            check(e, "tensor " + t.id);
        }
    }
    if(model.cost)
    {
        check(*model.cost, "cost");
    }
    for(const Binding& b : model.bindings)
    {
        if(b.expr)
        {
            check(*b.expr, "binding " + b.id);
        }
        for(const auto& list : b.listByValue)
        {
            for(const ShapeExpr& e : list.value_or(std::vector<ShapeExpr>{}))
            {
                check(e, "binding " + b.id);
            }
        }
    }
    const Case base = model.baseCase();
    const CaseScope scope(model, base);
    for(const TensorDef& t : model.tensors)
    {
        scope.tensor(t);
    }
    for(const Binding& b : model.bindings)
    {
        scope.binding(b);
    }
    if(model.cost)
    {
        caseCost(model, base);
    }
}

} // namespace

void refuseGapKeys(const YamlNode& rule, const std::string& ruleWhere)
{
    if(rule.find("category") != nullptr || rule.find("reference") != nullptr
       || rule.find("needs") != nullptr)
    {
        throw std::runtime_error(
            ruleWhere
            + ": category, reference and needs are not keys of a rule: declare reference gaps "
              "under exclusions:");
    }
}

void readRule(const Model& model,
              const YamlNode& rule,
              const std::string& where,
              RuleSource source,
              std::vector<ForbidRule>& out)
{
    const std::string id = rule.at("id", where).asScalar(where + ".id");
    const std::string ruleWhere = where + " (" + id + ")";
    refuseGapKeys(rule, ruleWhere);
    const bool envelope = source == RuleSource::Envelope;
    const YamlNode* forbid = rule.find("forbid");
    const YamlNode* requiresNode = rule.find("requires");
    const YamlNode* only = rule.find("only");
    if(!envelope && (only != nullptr || rule.find("gpus") != nullptr))
    {
        throw std::runtime_error(ruleWhere + ": only and gpus are accepted only in envelope files");
    }
    const int forms = (forbid != nullptr ? 1 : 0) + (requiresNode != nullptr ? 1 : 0)
                      + (only != nullptr ? 1 : 0);
    if(forms != 1)
    {
        throw std::runtime_error(ruleWhere
                                 + (envelope ? ": give exactly one of forbid, requires and only"
                                             : ": give exactly one of forbid and requires"));
    }
    if(forbid != nullptr)
    {
        if(forbid->isSeq())
        {
            for(const YamlNode& item : forbid->seq)
            {
                out.push_back({id, readCondition(model, item, ruleWhere)});
            }
        }
        else
        {
            out.push_back({id, readCondition(model, *forbid, ruleWhere)});
        }
        return;
    }
    if(only != nullptr)
    {
        if(!only->isMap() || only->map.empty())
        {
            throw std::runtime_error(ruleWhere
                                     + ": only must be a non-empty map of axis to values");
        }
        for(const auto& [axisId, values] : only->map)
        {
            const int axis = requireAxis(model, axisId, ruleWhere + ".only");
            out.push_back(requiresRule(id,
                                       {},
                                       axis,
                                       valueMask(model.axes[static_cast<std::size_t>(axis)],
                                                 values,
                                                 ruleWhere + ".only")));
        }
        return;
    }
    Condition when;
    if(const YamlNode* whenNode = requiresNode->find("when"); whenNode != nullptr)
    {
        when = readCondition(model, *whenNode, ruleWhere + ".when");
    }
    else if(!envelope)
    {
        throw std::runtime_error(ruleWhere
                                 + ": requires needs when; a requires without when is accepted "
                                   "only in envelope files");
    }
    const YamlNode& then = requiresNode->at("then", ruleWhere);
    if(!then.isMap() || then.map.size() != 1)
    {
        throw std::runtime_error(ruleWhere + ": then must name one axis");
    }
    const int axis = requireAxis(model, then.map[0].first, ruleWhere + ".then");
    out.push_back(requiresRule(id,
                               std::move(when),
                               axis,
                               valueMask(model.axes[static_cast<std::size_t>(axis)],
                                         then.map[0].second,
                                         ruleWhere + ".then")));
}

std::filesystem::path modelDirectory(const std::string& op)
{
    std::string dir = op;
    for(std::size_t i = 1; i < dir.size(); ++i)
    {
        if(dir[i] == '_')
        {
            dir[i] = '-';
        }
    }
    return hipdnn_data_sdk::utilities::getCurrentExecutableDirectory()
           / "../lib/integration-test-bundles/models" / dir;
}

Model loadModel(const std::filesystem::path& dir)
{
    const std::filesystem::path file = dir / "model.yaml";
    return parseModel(detail::readFileBytes(file), file.string(), [&dir](const std::string& name) {
        const std::filesystem::path path = dir / name;
        return std::filesystem::exists(path)
                   ? std::optional<std::string>(detail::readFileBytes(path))
                   : std::nullopt;
    });
}

Model parseModel(const std::string& text, const std::string& where, const ModelFileReader& readFile)
{
    const YamlNode root = detail::parseYaml(text, where);

    Model model;
    model.operation = root.at("operation", where).asScalar(where + ": operation");

    const YamlNode& axes = root.at("axes", where);
    if(!axes.isSeq() || axes.seq.empty())
    {
        throw std::runtime_error(where + ": axes must be a non-empty list");
    }
    for(std::size_t i = 0; i < axes.seq.size(); ++i)
    {
        Axis axis = readAxis(axes.seq[i], where + ": axes[" + std::to_string(i) + "]");
        if(model.axisIndex(axis.id) >= 0)
        {
            throw std::runtime_error(where + ": duplicate axis '" + axis.id + "'");
        }
        model.axes.push_back(std::move(axis));
    }
    readParents(model, axes, where);

    if(const YamlNode* sizes = root.find("size_classes"); sizes != nullptr)
    {
        readSizeClasses(model, *sizes, where + ": size_classes");
    }
    if(const YamlNode* shapes = root.find("shape_tiers"); shapes != nullptr)
    {
        readShapeTiers(model, *shapes, where + ": shape_tiers");
    }

    if(const YamlNode* groups = root.find("groups"); groups != nullptr)
    {
        for(const YamlNode& entry : groups->seq)
        {
            AxisGroup group;
            group.id = entry.at("id", where + ": groups").asScalar(where + ": groups.id");
            for(const YamlNode& member : entry.at("axes", where + ": groups").seq)
            {
                group.axes.push_back(
                    requireAxis(model, member.asScalar(where + ": groups"), where + ": groups"));
            }
            if(const YamlNode* tiers = entry.find("tiers"); tiers != nullptr)
            {
                for(const YamlNode& tierNode : tiers->seq)
                {
                    const std::string tier = tierNode.asScalar(where + ": groups.tiers");
                    std::size_t t = 0;
                    while(t < TIER_NAMES.size() && TIER_NAMES[t] != tier)
                    {
                        ++t;
                    }
                    if(t == TIER_NAMES.size())
                    {
                        throw std::runtime_error(where + ": group " + group.id + ": unknown tier '"
                                                 + tier + "'");
                    }
                    group.tiers |= 1U << t;
                }
            }
            model.groups.push_back(std::move(group));
        }
    }
    readShapeKeys(model, root, where);
    if(const YamlNode* groups = root.find("shape_groups"); groups != nullptr)
    {
        readShapeGroups(model, *groups, where + ": shape_groups", readFile);
    }

    if(const YamlNode* rules = root.find("rules"); rules != nullptr)
    {
        readRules(model, *rules, where + ": rules");
    }

    if(const YamlNode* types = root.find("data_types"); types != nullptr)
    {
        for(const auto& [valueId, name] : types->map)
        {
            model.dataTypes[valueId] = name.asScalar(where + ": data_types");
        }
    }
    if(const YamlNode* variables = root.find("variables"); variables != nullptr)
    {
        readVariables(model, *variables, where + ": variables");
    }
    checkShapeAxisVariables(model, where);
    if(const YamlNode* tensors = root.find("tensors"); tensors != nullptr)
    {
        readTensors(model, *tensors, where + ": tensors");
    }
    if(const YamlNode* bindings = root.find("bindings"); bindings != nullptr)
    {
        readBindings(model, *bindings, where + ": bindings", model.bindings);
    }
    if(root.find("fills") != nullptr)
    {
        throw std::runtime_error(where
                                 + ": fills is not a key of a model: the key is fill_profiles");
    }
    if(const YamlNode* profiles = root.find("fill_profiles"); profiles != nullptr)
    {
        readFillProfiles(model, *profiles, where + ": fill_profiles");
    }
    if(root.find("schema_exclusions") != nullptr)
    {
        throw std::runtime_error(where
                                 + ": schema_exclusions is not a key of a model: the key is "
                                   "exclusions");
    }
    if(const YamlNode* exclusions = root.find("exclusions"); exclusions != nullptr)
    {
        readExclusions(model, *exclusions, where + ": exclusions");
    }

    const YamlNode& tiers = root.at("tiers", where);
    for(std::size_t t = 0; t < TIER_NAMES.size(); ++t)
    {
        const std::string name(TIER_NAMES[t]);
        model.tierCounts[t] = toCount(tiers.at(name, where + ": tiers"), where + ": tiers." + name);
        if(t > 0 && model.tierCounts[t] < model.tierCounts[t - 1])
        {
            throw std::runtime_error(where + ": tier " + name
                                     + " has fewer cases than the tier below it");
        }
    }

    if(const YamlNode* cost = root.find("cost"); cost != nullptr)
    {
        readCost(model, *cost, where + ": cost");
    }

    const YamlNode& generation = root.at("generation", where);
    model.seed
        = toCount(generation.at("seed", where + ": generation"), where + ": generation.seed");
    model.generatorVersion = toCount(generation.at("generator_version", where + ": generation"),
                                     where + ": generation.generator_version");

    assignDtypeAxis(model);
    finalizeModel(model);
    if(const YamlNode* bases = root.find("bases"); bases != nullptr)
    {
        model.namedBases = readBases(model, *bases, where + ": bases");
    }
    checkNames(model, where);
    checkShapeGroupsBuild(model);
    return model;
}

} // namespace hipdnn_integration_tests::model_runner
