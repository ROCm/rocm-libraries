// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <set>
#include <stdexcept>
#include <utility>

#include "detail/operation_conversion.hpp"
#include "detail/reference_epilogue.hpp"

namespace roc::hostnumerics {
EpilogueOptions::EpilogueOptions(ScalarType compute)
    : computeType(compute),
      outputScale(Tensor::scalar(compute, 1, detail::operationStoreOptions(compute))),
      auxiliaryScale(Tensor::scalar(compute, 1, detail::operationStoreOptions(compute))) {}

template <typename Indices>
static void epilogueInto(const Tensor& input, EpilogueOutputs outputs,
                         const EpilogueOptions& options, const Indices& indices,
                         const Permutation& order) {
    const detail::EpilogueInvocation invocation(input, std::move(outputs), options,
                                                {input.shape(), indices, order});
    detail::validateEpilogue(invocation);
    switch (options.computeType) {
        case ScalarType::Float16:
        case ScalarType::BFloat16:
            return detail::referenceEpilogueTyped<float, true>(invocation);
        case ScalarType::Float32:
            return detail::referenceEpilogueTyped<float, false>(invocation);
        case ScalarType::Float64:
            return detail::referenceEpilogueTyped<double, false>(invocation);
        case ScalarType::Int32:
            return detail::referenceEpilogueTyped<int32_t, false>(invocation);
        case ScalarType::ComplexFloat32:
            return detail::referenceEpilogueTyped<std::complex<float>, false>(invocation);
        case ScalarType::ComplexFloat64:
            return detail::referenceEpilogueTyped<std::complex<double>, false>(invocation);
        default:
            throw std::runtime_error("Unsupported reference epilogue compute type.");
    }
}

template <typename Indices>
static EpilogueOutputs epilogueOwned(const Tensor& input, const EpilogueOutputTypes& outputTypes,
                                     const EpilogueOptions& options, const Indices& indices,
                                     const Permutation& order) {
    EpilogueOutputs outputs{.output = Tensor(outputTypes.output, input.shape())};
    if (outputTypes.rawOutput) outputs.rawOutput.emplace(*outputTypes.rawOutput, input.shape());
    if (outputTypes.auxiliaryOutput)
        outputs.auxiliaryOutput.emplace(*outputTypes.auxiliaryOutput, input.shape());
    if (outputTypes.amax) outputs.amax.emplace(*outputTypes.amax, Shape{1});
    epilogueInto(input, outputs, options, indices, order);
    return outputs;
}

void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options) {
    epilogueInto(input, std::move(outputs), options, IndexRange::all(input.elementCount()),
                 Permutation::identity(input.shape().rank()));
}
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& types,
                                  const EpilogueOptions& options) {
    return epilogueOwned(input, types, options, IndexRange::all(input.elementCount()),
                         Permutation::identity(input.shape().rank()));
}
void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options, const IndexRange& range,
                           const Permutation& order) {
    epilogueInto(input, std::move(outputs), options, range, order);
}
void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options, const std::set<size_t>& indices,
                           const Permutation& order) {
    epilogueInto(input, std::move(outputs), options, indices, order);
}
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& types,
                                  const EpilogueOptions& options, const IndexRange& range,
                                  const Permutation& order) {
    return epilogueOwned(input, types, options, range, order);
}
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& types,
                                  const EpilogueOptions& options, const std::set<size_t>& indices,
                                  const Permutation& order) {
    return epilogueOwned(input, types, options, indices, order);
}

}  // namespace roc::hostnumerics
