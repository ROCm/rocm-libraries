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
        return text_;
    }
    // Identifiers referenced anywhere in the expression.
    std::vector<std::string> names() const;

private:
    std::string text_;
    std::shared_ptr<Node> root_;
};

} // namespace jitkc::desc
