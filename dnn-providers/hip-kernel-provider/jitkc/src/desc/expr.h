// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The one expression language used by descriptors: constraints, applicability, launch formulas
// and param facts. Values are int64, bool or string; there is no floating point.
//   literals: 42, true, false, "f16"     identifiers: knob/param/target names (target.wave_size)
//   ops: ?: || && == != < <= > >= + - * / % ! unary-   functions: ceil_div min max log2 is_pow2 align_up
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace jitkc::desc
{

using Val = std::variant<int64_t, bool, std::string>;

std::string valStr(const Val& v);

struct Node;

class Expr
{
public:
    // Parses; on failure returns nullopt and fills err.
    static std::optional<Expr> parse(const std::string& text, std::string& err);

    // Looks up an identifier; returns nullopt when unknown.
    using Env = std::function<std::optional<Val>(const std::string&)>;
    // Evaluates; on failure returns nullopt and fills err (unknown name, type mismatch, div by zero).
    std::optional<Val> eval(const Env& env, std::string& err) const;

    const std::string& text() const
    {
        return _text;
    }
    // Identifiers referenced anywhere in the expression (collected once, at parse).
    const std::vector<std::string>& names() const;
    // Whether the expression can still evaluate to true when the names unknown(n) accepts take values not known
    // yet (any value: evaluate() later binds them). false: it evaluates to false or fails whatever they take, so
    // a constraint that reads them already fails (the knob-space walk prunes on it). Over-approximates: true
    // may also mean "cannot tell".
    bool mayHold(const Env& env, const std::function<bool(const std::string&)>& unknown) const;

private:
    std::string _text;
    std::shared_ptr<Node> _root;
    std::shared_ptr<const std::vector<std::string>> _names;
};

} // namespace jitkc::desc
