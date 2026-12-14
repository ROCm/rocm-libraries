// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hipdnn_integration_tests::model_runner
{

// Integer expression: decimal integers, names, + - * / % (C semantics on int64), unary -,
// parentheses, ceil_div(a, b), min(a, ...), max(a, ...). A whole expression can also be
// strides(perm, pad, view), which only a tensor's strides field accepts.
class ShapeExpr
{
public:
    using Lookup = std::function<std::int64_t(const std::string&)>;

    // Throws std::runtime_error on a syntax error.
    static ShapeExpr parse(const std::string& text);

    // Throws std::runtime_error on division by zero, a strides() form, or a lookup failure.
    std::int64_t evaluate(const Lookup& lookup) const;

    // True when the expression is strides(perm, pad, view).
    bool isStrides() const;

    // Strides of a tensor with logical `dims`. perm lists the storage order, outermost first,
    // as 1-based logical dimension digits (1234 keeps the order, 1324 swaps dimensions 2 and 3).
    // pad elements are added to the innermost storage extent. view multiplies the second
    // storage extent, so the outermost dimension has gaps.
    std::vector<std::int64_t> evaluateStrides(const std::vector<std::int64_t>& dims,
                                              const Lookup& lookup) const;

    // Names the expression reads.
    std::vector<std::string> names() const;

    const std::string& text() const
    {
        return _text;
    }

    struct Node;

private:
    std::string _text;
    std::shared_ptr<const Node> _root;
};

} // namespace hipdnn_integration_tests::model_runner
