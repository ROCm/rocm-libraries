// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/GraphTemplate.hpp"

#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "model-runner/OpHooks.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

constexpr const char* PREFIX = "${case.";

enum class Action
{
    Keep,
    RemoveMember,
    RemoveElement
};

class Expander
{
public:
    Expander(const Model& model,
             const CaseScope& scope,
             const std::map<std::string, std::string>& extra)
        : _model(model)
        , _scope(scope)
        , _extra(extra)
    {
    }

    Action expand(nlohmann::json& node)
    {
        if(node.is_string())
        {
            return expandString(node);
        }
        if(node.is_object())
        {
            for(auto it = node.begin(); it != node.end();)
            {
                const Action action = expand(it.value());
                if(action == Action::RemoveElement)
                {
                    return Action::RemoveElement;
                }
                it = action == Action::RemoveMember ? node.erase(it) : std::next(it);
            }
            return Action::Keep;
        }
        if(node.is_array())
        {
            for(std::size_t i = 0; i < node.size();)
            {
                if(expand(node[i]) == Action::Keep)
                {
                    ++i;
                }
                else
                {
                    node.erase(i);
                }
            }
        }
        return Action::Keep;
    }

private:
    const std::optional<TensorShape>& shapeOf(const TensorDef& def)
    {
        const auto it = _shapes.find(def.id);
        if(it != _shapes.end())
        {
            return it->second;
        }
        return _shapes.emplace(def.id, _scope.tensor(def)).first->second;
    }

    const TensorDef& tensorNamed(const std::string& id, const std::string& placeholder) const
    {
        const TensorDef* def = findTensor(_model, id);
        if(def == nullptr)
        {
            throw std::runtime_error("template placeholder " + placeholder + ": unknown tensor '"
                                     + id + "'");
        }
        return *def;
    }

    Action expandString(nlohmann::json& node)
    {
        const std::string& text = node.get_ref<const std::string&>();
        if(text.rfind(PREFIX, 0) != 0 || text.back() != '}')
        {
            return Action::Keep;
        }
        const std::string name
            = text.substr(std::string(PREFIX).size(), text.size() - std::string(PREFIX).size() - 1);
        const std::size_t dot = name.find('.');
        if(dot == std::string::npos)
        {
            for(const Binding& b : _model.bindings)
            {
                if(b.id == name)
                {
                    if(const auto list = _scope.bindingList(b); list.has_value())
                    {
                        node = *list;
                        return Action::Keep;
                    }
                }
            }
            node = literalToJson(bindingText(name, text));
            return Action::Keep;
        }
        const std::string field = name.substr(name.rfind('.') + 1);
        if((field == "uid" || field == "ref") && name.find('|') != std::string::npos)
        {
            std::stringstream alternatives(name);
            std::string item;
            while(std::getline(alternatives, item, '|'))
            {
                const std::size_t itemDot = item.find('.');
                if(itemDot == std::string::npos || item.substr(itemDot + 1) != field)
                {
                    throw std::runtime_error("template placeholder " + text
                                             + ": alternatives must all be <tensor>." + field);
                }
                const TensorDef& def = tensorNamed(item.substr(0, itemDot), text);
                if(shapeOf(def))
                {
                    node = def.uid;
                    return Action::Keep;
                }
            }
            if(field == "ref")
            {
                return Action::RemoveMember;
            }
            node = nullptr;
            return Action::Keep;
        }
        const TensorDef& def = tensorNamed(name.substr(0, dot), text);
        const std::optional<TensorShape>& shape = shapeOf(def);
        if(field == "uid")
        {
            node = shape ? nlohmann::json(def.uid) : nlohmann::json(nullptr);
            return Action::Keep;
        }
        if(field == "ref")
        {
            if(!shape)
            {
                return Action::RemoveMember;
            }
            node = def.uid;
            return Action::Keep;
        }
        if(!shape)
        {
            return Action::RemoveElement;
        }
        if(field == "dims")
        {
            node = shape->dims;
        }
        else if(field == "strides")
        {
            node = shape->strides;
        }
        else if(field == "data_type")
        {
            node = shape->dtype;
        }
        else
        {
            throw std::runtime_error("template placeholder " + text + ": unknown tensor field '"
                                     + field + "'");
        }
        return Action::Keep;
    }

    std::string bindingText(const std::string& name, const std::string& placeholder) const
    {
        for(const Binding& b : _model.bindings)
        {
            if(b.id == name)
            {
                return _scope.binding(b);
            }
        }
        const auto it = _extra.find(name);
        if(it == _extra.end())
        {
            throw std::runtime_error("template placeholder " + placeholder + ": no binding named '"
                                     + name + "'");
        }
        return it->second;
    }

    const Model& _model;
    const CaseScope& _scope;
    const std::map<std::string, std::string>& _extra;
    std::map<std::string, std::optional<TensorShape>> _shapes;
};

} // namespace

nlohmann::json literalToJson(const std::string& text)
{
    nlohmann::json value = nlohmann::json::parse(text, nullptr, false);
    if(value.is_discarded() || value.is_object() || value.is_array() || value.is_string())
    {
        return nlohmann::json(text);
    }
    return value;
}

GraphTemplate::GraphTemplate(nlohmann::json tmpl)
    : _tmpl(std::move(tmpl))
{
}

GraphTemplate GraphTemplate::load(const std::filesystem::path& file)
{
    std::ifstream in(file, std::ios::binary);
    if(!in)
    {
        throw std::runtime_error("cannot read " + file.string());
    }
    nlohmann::json tmpl = nlohmann::json::parse(in, nullptr, false);
    if(tmpl.is_discarded())
    {
        throw std::runtime_error(file.string() + " is not valid JSON");
    }
    return GraphTemplate(std::move(tmpl));
}

nlohmann::json GraphTemplate::expand(const Model& model,
                                     const CaseScope& scope,
                                     const std::map<std::string, std::string>& extraBindings) const
{
    nlohmann::json graph = _tmpl;
    Expander expander(model, scope, extraBindings);
    if(expander.expand(graph) != Action::Keep)
    {
        throw std::runtime_error("the template root holds an absent tensor");
    }
    return graph;
}

} // namespace hipdnn_integration_tests::model_runner
