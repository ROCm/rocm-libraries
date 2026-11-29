// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/ShapeExpr.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace hipdnn_integration_tests::model_runner
{

struct ShapeExpr::Node
{
    enum class Kind
    {
        Number,
        Name,
        Negate,
        Binary,
        Call
    };

    Kind kind = Kind::Number;
    std::int64_t number = 0;
    std::string name;
    char op = 0;
    std::vector<std::shared_ptr<const Node>> args;
};

namespace
{

using NodePtr = std::shared_ptr<const ShapeExpr::Node>;
using Kind = ShapeExpr::Node::Kind;

class Parser
{
public:
    explicit Parser(const std::string& text)
        : _text(text)
    {
    }

    NodePtr parseAll()
    {
        NodePtr node = parseSum();
        skipSpace();
        if(_pos != _text.size())
        {
            fail("unexpected '" + std::string(1, _text[_pos]) + "'");
        }
        return node;
    }

private:
    [[noreturn]] void fail(const std::string& what) const
    {
        throw std::runtime_error("shape expression '" + _text + "': " + what);
    }

    void skipSpace()
    {
        while(_pos < _text.size() && std::isspace(static_cast<unsigned char>(_text[_pos])) != 0)
        {
            ++_pos;
        }
    }

    bool accept(char c)
    {
        skipSpace();
        if(_pos < _text.size() && _text[_pos] == c)
        {
            ++_pos;
            return true;
        }
        return false;
    }

    NodePtr binary(char op, NodePtr left, NodePtr right)
    {
        auto node = std::make_shared<ShapeExpr::Node>();
        node->kind = Kind::Binary;
        node->op = op;
        node->args = {std::move(left), std::move(right)};
        return node;
    }

    NodePtr parseSum()
    {
        NodePtr left = parseProduct();
        for(;;)
        {
            if(accept('+'))
            {
                left = binary('+', left, parseProduct());
            }
            else if(accept('-'))
            {
                left = binary('-', left, parseProduct());
            }
            else
            {
                return left;
            }
        }
    }

    NodePtr parseProduct()
    {
        NodePtr left = parseUnary();
        for(;;)
        {
            if(accept('*'))
            {
                left = binary('*', left, parseUnary());
            }
            else if(accept('/'))
            {
                left = binary('/', left, parseUnary());
            }
            else if(accept('%'))
            {
                left = binary('%', left, parseUnary());
            }
            else
            {
                return left;
            }
        }
    }

    NodePtr parseUnary()
    {
        if(accept('-'))
        {
            auto node = std::make_shared<ShapeExpr::Node>();
            node->kind = Kind::Negate;
            node->args = {parseUnary()};
            return node;
        }
        return parsePrimary();
    }

    NodePtr parsePrimary()
    {
        skipSpace();
        if(accept('('))
        {
            NodePtr inner = parseSum();
            if(!accept(')'))
            {
                fail("missing ')'");
            }
            return inner;
        }
        if(_pos >= _text.size())
        {
            fail("unexpected end");
        }
        const char c = _text[_pos];
        if(std::isdigit(static_cast<unsigned char>(c)) != 0)
        {
            std::int64_t value = 0;
            while(_pos < _text.size() && std::isdigit(static_cast<unsigned char>(_text[_pos])) != 0)
            {
                value = value * 10 + (_text[_pos] - '0');
                ++_pos;
            }
            auto node = std::make_shared<ShapeExpr::Node>();
            node->kind = Kind::Number;
            node->number = value;
            return node;
        }
        if(std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_')
        {
            const std::size_t begin = _pos;
            while(_pos < _text.size()
                  && (std::isalnum(static_cast<unsigned char>(_text[_pos])) != 0
                      || _text[_pos] == '_' || _text[_pos] == '.'))
            {
                ++_pos;
            }
            const std::string name = _text.substr(begin, _pos - begin);
            if(accept('('))
            {
                auto node = std::make_shared<ShapeExpr::Node>();
                node->kind = Kind::Call;
                node->name = name;
                if(!accept(')'))
                {
                    do
                    {
                        node->args.push_back(parseSum());
                    } while(accept(','));
                    if(!accept(')'))
                    {
                        fail("missing ')' after the arguments of " + name);
                    }
                }
                checkCall(*node);
                return node;
            }
            auto node = std::make_shared<ShapeExpr::Node>();
            node->kind = Kind::Name;
            node->name = name;
            return node;
        }
        fail("unexpected '" + std::string(1, c) + "'");
    }

    void checkCall(const ShapeExpr::Node& node) const
    {
        const std::size_t n = node.args.size();
        if(node.name == "ceil_div" && n == 2)
        {
            return;
        }
        if((node.name == "min" || node.name == "max") && n >= 1)
        {
            return;
        }
        if(node.name == "strides" && n == 3)
        {
            return;
        }
        fail("unknown function " + node.name + " with " + std::to_string(n) + " arguments");
    }

    const std::string& _text;
    std::size_t _pos = 0;
};

std::int64_t
    eval(const ShapeExpr::Node& node, const ShapeExpr::Lookup& lookup, const std::string& text)
{
    auto fail = [&](const std::string& what) -> std::int64_t {
        throw std::runtime_error("shape expression '" + text + "': " + what);
    };
    switch(node.kind)
    {
    case Kind::Number:
        return node.number;
    case Kind::Name:
        return lookup(node.name);
    case Kind::Negate:
        return -eval(*node.args[0], lookup, text);
    case Kind::Binary:
    {
        const std::int64_t a = eval(*node.args[0], lookup, text);
        const std::int64_t b = eval(*node.args[1], lookup, text);
        switch(node.op)
        {
        case '+':
            return a + b;
        case '-':
            return a - b;
        case '*':
            return a * b;
        case '/':
            return b == 0 ? fail("division by zero") : a / b;
        default:
            return b == 0 ? fail("division by zero") : a % b;
        }
    }
    case Kind::Call:
    {
        if(node.name == "strides")
        {
            return fail("strides() is only valid as a whole strides field");
        }
        std::vector<std::int64_t> values;
        for(const auto& arg : node.args)
        {
            values.push_back(eval(*arg, lookup, text));
        }
        if(node.name == "ceil_div")
        {
            return values[1] == 0 ? fail("division by zero")
                                  : (values[0] + values[1] - 1) / values[1];
        }
        if(node.name == "min")
        {
            return *std::min_element(values.begin(), values.end());
        }
        return *std::max_element(values.begin(), values.end());
    }
    default:
        return fail("unknown node");
    }
}

void collectNames(const ShapeExpr::Node& node, std::vector<std::string>& out)
{
    if(node.kind == Kind::Name && std::find(out.begin(), out.end(), node.name) == out.end())
    {
        out.push_back(node.name);
    }
    for(const auto& arg : node.args)
    {
        collectNames(*arg, out);
    }
}

} // namespace

ShapeExpr ShapeExpr::parse(const std::string& text)
{
    ShapeExpr expr;
    expr._text = text;
    Parser parser(expr._text);
    expr._root = parser.parseAll();
    return expr;
}

std::int64_t ShapeExpr::evaluate(const Lookup& lookup) const
{
    return eval(*_root, lookup, _text);
}

bool ShapeExpr::isStrides() const
{
    return _root->kind == Node::Kind::Call && _root->name == "strides";
}

std::vector<std::int64_t> ShapeExpr::evaluateStrides(const std::vector<std::int64_t>& dims,
                                                     const Lookup& lookup) const
{
    if(!isStrides())
    {
        throw std::runtime_error("shape expression '" + _text + "' is not strides(...)");
    }
    std::int64_t perm = eval(*_root->args[0], lookup, _text);
    const std::int64_t pad = eval(*_root->args[1], lookup, _text);
    const std::int64_t view = eval(*_root->args[2], lookup, _text);
    const std::size_t rank = dims.size();
    std::vector<std::size_t> order(rank);
    std::vector<bool> used(rank, false);
    for(std::size_t k = rank; k > 0; --k)
    {
        const std::int64_t digit = perm % 10;
        perm /= 10;
        if(digit < 1 || static_cast<std::size_t>(digit) > rank
           || used[static_cast<std::size_t>(digit - 1)])
        {
            throw std::runtime_error("shape expression '" + _text
                                     + "': perm is not a permutation of 1.."
                                     + std::to_string(rank));
        }
        used[static_cast<std::size_t>(digit - 1)] = true;
        order[k - 1] = static_cast<std::size_t>(digit - 1);
    }
    if(perm != 0 || pad < 0 || view < 1)
    {
        throw std::runtime_error("shape expression '" + _text
                                 + "': perm has extra digits, pad < 0 or view < 1");
    }
    std::vector<std::int64_t> extent(rank);
    for(std::size_t k = 0; k < rank; ++k)
    {
        extent[k] = dims[order[k]];
    }
    if(rank > 0)
    {
        extent[rank - 1] += pad;
    }
    if(rank > 1)
    {
        extent[1] *= view;
    }
    std::vector<std::int64_t> strides(rank, 1);
    std::int64_t stride = 1;
    for(std::size_t k = rank; k > 0; --k)
    {
        strides[order[k - 1]] = stride;
        stride *= extent[k - 1];
    }
    return strides;
}

std::vector<std::string> ShapeExpr::names() const
{
    std::vector<std::string> out;
    collectNames(*_root, out);
    return out;
}

} // namespace hipdnn_integration_tests::model_runner
