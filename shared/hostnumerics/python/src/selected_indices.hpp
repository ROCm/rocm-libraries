// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include <cstddef>
#include <optional>
#include <set>

#include <roc/hostnumerics/index_range.hpp>
#include <roc/hostnumerics/permutation.hpp>

namespace roc::hostnumerics::python_bindings {
using SelectedIndices = nanobind::typed<nanobind::iterable, size_t>;

// Resolve the full or selected call before reading a one-shot iterator.
// Keep ranges compact and validate the whole set before any writes.
template <typename Operation>
auto withSelectedIndices(const std::optional<SelectedIndices>& indices,
                         const std::optional<Permutation>& order, Operation operation) {
    if (indices.has_value() != order.has_value())
        throw nanobind::type_error("indices and index_order must be supplied together");
    if (!indices) return operation();
    if (nanobind::isinstance<IndexRange>(*indices))
        return operation(nanobind::cast<const IndexRange&>(*indices), *order);

    std::set<size_t> selected;
    for (nanobind::handle value : *indices) {
        size_t index;
        if (!nanobind::try_cast(value, index))
            throw nanobind::type_error("Explicit indices must be nonnegative integers.");
        selected.insert(index);
    }
    return operation(selected, *order);
}
}  // namespace roc::hostnumerics::python_bindings
