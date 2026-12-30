// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>

#include <cstddef>
#include <set>

#include <roc/hostnumerics/index_range.hpp>

namespace roc::hostnumerics::python_bindings {
using SelectedIndices = nanobind::typed<nanobind::iterable, size_t>;

// Resolve the overload before reading a one-shot iterator. Converting a set
// during overload resolution can consume indices even when a later argument
// fails to match. Keep ranges compact and validate the whole set before use.
template <typename Operation>
auto withSelectedIndices(const SelectedIndices& indices, Operation operation) {
    if (nanobind::isinstance<IndexRange>(indices))
        return operation(nanobind::cast<const IndexRange&>(indices));

    std::set<size_t> selected;
    for (nanobind::handle value : indices) {
        size_t index;
        if (!nanobind::try_cast(value, index))
            throw nanobind::type_error("Explicit indices must be nonnegative integers.");
        selected.insert(index);
    }
    return operation(selected);
}
}  // namespace roc::hostnumerics::python_bindings
