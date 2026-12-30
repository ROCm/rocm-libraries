// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <roc/hostnumerics/gemm.hpp>
#include <roc/hostnumerics/permutation.hpp>

namespace roc::hostnumerics {
void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options);
void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options, const IndexRange& indices,
                               const Permutation& order);
void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options, const std::set<size_t>& indices,
                               const Permutation& order);
Tensor matmulWithBlasBackend(const Tensor& a, const Tensor& b, ScalarType outputType,
                             const MatmulOptions& options,
                             std::optional<Layout> outputLayout = std::nullopt);

template <typename Indices>
void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options, const Indices& indices,
                               LastDimensionFastest) {
    matmulIntoWithBlasBackend(a, b, output, options, indices,
                              Permutation::identity(output.shape().rank()));
}

}  // namespace roc::hostnumerics
