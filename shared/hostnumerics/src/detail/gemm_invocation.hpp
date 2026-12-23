// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <utility>

#include <roc/hostnumerics/gemm.hpp>

#include "index_selection.hpp"

namespace roc::hostnumerics::detail {
struct GemmSupportInfo {
    bool supported = false;
    std::string reason;
    bool preferredForAutomaticExecution = true;

    explicit operator bool() const {
        return supported;
    }
};

// Bound matrix-multiplication state shared by the built-in and optional BLAS
// implementations. Epilogue inputs are intentionally absent: callers compose
// coefficient, addend, bias, activation, and output conversion operations.
struct GemmInvocation : MatmulOptions {
    template <typename Indices, typename Order>
    GemmInvocation(Tensor aTensor, Tensor bTensor, Tensor dTensor, const MatmulOptions& options,
                   const Indices& indices, const Order& order)
        : MatmulOptions(options),
          a(std::move(aTensor)),
          b(std::move(bTensor)),
          d(std::move(dTensor)),
          selection(d.shape(), indices, order) {}

    Tensor a;
    Tensor b;
    Tensor d;
    IndexSelection selection;
};

struct GemmExecutionInfo {
    GemmBackend backendUsed = GemmBackend::Blocked;
    std::optional<std::string> fallbackReason;
    size_t outputElementsWritten = 0;
    size_t outputElementsCovered = 0;
};

Tensor allocateMatmulOutput(const Tensor& a, const Tensor& b, ScalarType outputType,
                            const std::optional<Layout>& outputLayout);
GemmSupportInfo checkRuntimeGemm(const GemmInvocation& invocation);
GemmSupportInfo queryGemmSupport(const GemmInvocation& invocation, GemmBackend backend);
GemmExecutionInfo executeGemm(const GemmInvocation& invocation, GemmBackend backend);
GemmExecutionInfo executeValidatedBlockedGemm(const GemmInvocation& invocation);
GemmSupportInfo queryBlasGemmSupport(const GemmInvocation& invocation, GemmBackend backend);
GemmExecutionInfo executeBlasGemm(const GemmInvocation& invocation, GemmBackend backend);
}  // namespace roc::hostnumerics::detail

// Short implementation-only aliases used by compiled source files.
namespace roc::hostnumerics {
using GemmInvocation = detail::GemmInvocation;
using GemmExecutionInfo = detail::GemmExecutionInfo;
}  // namespace roc::hostnumerics
