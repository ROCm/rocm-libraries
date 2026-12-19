// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "blas_transforming.hpp"

namespace roc::hostnumerics {
void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options, const IndexRange& indices,
                               const Permutation& order) {
    (void)detail::executeBlasGemm(GemmInvocation(a, b, std::move(output), options, indices, order),
                                  GemmBackend::Automatic);
}
void matmulIntoWithBlasBackend(const Tensor& a, const Tensor& b, Tensor output,
                               const MatmulOptions& options, const std::set<size_t>& indices,
                               const Permutation& order) {
    (void)detail::executeBlasGemm(GemmInvocation(a, b, std::move(output), options, indices, order),
                                  GemmBackend::Automatic);
}

Tensor matmulWithBlasBackend(const Tensor& a, const Tensor& b, ScalarType outputType,
                             const MatmulOptions& options, std::optional<Layout> outputLayout) {
    Tensor output = detail::allocateMatmulOutput(a, b, outputType, outputLayout);
    matmulIntoWithBlasBackend(a, b, output, options, IndexRange::all(output.elementCount()),
                              Permutation::identity(output.shape().rank()));
    return output;
}

GemmSupportInfo detail::queryBlasGemmSupport(const GemmInvocation& problem, GemmBackend backend) {
    if (backend == GemmBackend::Blas) return queryTransformingBlasGemmSupport(problem);
    return detail::queryGemmSupport(problem, backend);
}

detail::GemmExecutionInfo detail::executeBlasGemm(const GemmInvocation& problem,
                                                  GemmBackend backend) {
    if (backend == GemmBackend::Blas) {
        const GemmSupportInfo support = queryTransformingBlasGemmSupport(problem);
        if (!support) throw std::runtime_error(support.reason);
        return runTransformingBlasGemm(problem);
    }
    if (backend != GemmBackend::Automatic) return detail::executeGemm(problem, backend);

    const GemmSupportInfo blasSupport = queryTransformingBlasGemmSupport(problem);
    if (blasSupport && blasSupport.preferredForAutomaticExecution)
        return runTransformingBlasGemm(problem);

    GemmExecutionInfo runInfo = detail::executeGemm(problem, GemmBackend::Automatic);
    if (!blasSupport) runInfo.fallbackReason = blasSupport.reason;
    return runInfo;
}

}  // namespace roc::hostnumerics
