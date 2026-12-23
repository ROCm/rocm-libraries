// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/reduction.hpp>

#include "detail/index_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/reduction_slices.hpp"
#include "detail/reference_validation.hpp"
#include "detail/runtime_tensor_io.hpp"
#include "detail/wrapping_arithmetic.hpp"

namespace roc::hostnumerics {
namespace {
using detail::ReductionPlan;

template <typename T, ReductionOperation Operation = ReductionOperation::Sum>
void reduce(const ReductionPlan& plan, const Tensor& output) {
    const auto& input = plan.input;
    const auto storage = input.rawEncodedBackingStorage();
    using Tag = detail::ScalarTag<nativeScalarType<T>>;
    const bool native = input.type() == Tag::type;
    const auto load = detail::runtimeLoadFunction<T>(input.type());
    const auto target = output.rawEncodedBackingStorage();
    const auto store = detail::runtimeStoreFunction<T>(output.type());
    plan.forEachSlice(output.layout(), [&](ptrdiff_t base, ptrdiff_t destination) {
        T result{};
        plan.forEachRun(base, [&](detail::StridedOffsets offsets, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                const T value = native ? detail::preparedReadCode<Tag>(storage, offsets[i])
                                       : load(storage, offsets[i]);
                if constexpr (Operation == ReductionOperation::Sum) {
                    result = detail::wrappingAdd(result, value);
                } else if (!std::isnan(value)) {
                    result = std::max(result, std::abs(value));
                }
            }
        });
        store(target, destination, result);
    });
}

auto reductionKernel(ScalarType input, ScalarType output, ReductionOperation operation,
                     ScalarType accumulator) {
    if (!isConcreteScalarType(output))
        throw std::runtime_error("Reference reduction output type is invalid.");
    const bool complex =
        accumulator == ScalarType::ComplexFloat32 || accumulator == ScalarType::ComplexFloat64;
    if (!complex && detail::isComplexScalarType(input))
        throw std::runtime_error("Real reference reduction cannot consume a complex input tensor.");
    if (complex != detail::isComplexScalarType(output))
        throw std::runtime_error("Reference reduction accumulator/output complexity mismatch.");

    switch (operation) {
        case ReductionOperation::Sum:
            switch (accumulator) {
                case ScalarType::Float32:
                    return &reduce<float>;
                case ScalarType::Float64:
                    return &reduce<double>;
                case ScalarType::Int32:
                    return &reduce<int32_t>;
                case ScalarType::ComplexFloat32:
                    return &reduce<std::complex<float>>;
                case ScalarType::ComplexFloat64:
                    return &reduce<std::complex<double>>;
                default:
                    throw std::runtime_error(
                        "Reference sum supports F32, F64, I32, C64, and C128 accumulators.");
            }
        case ReductionOperation::MaximumAbsolute:
            switch (accumulator) {
                case ScalarType::Float16:
                case ScalarType::BFloat16:
                case ScalarType::Float32:
                    return &reduce<float, ReductionOperation::MaximumAbsolute>;
                case ScalarType::Float64:
                    return &reduce<double, ReductionOperation::MaximumAbsolute>;
                default:
                    throw std::runtime_error(
                        "Maximum-absolute reduction supports F16, BF16, F32, and F64 "
                        "accumulators.");
            }
        default:
            throw std::runtime_error("Reference reduction operation is invalid.");
    }
}
}  // namespace

void referenceReduceInto(Tensor input, Tensor output, std::vector<size_t> axes,
                         ReductionOperation operation, ScalarType accumulatorType) {
    const auto kernel = reductionKernel(input.type(), output.type(), operation, accumulatorType);
    const ReductionPlan plan(std::move(input), std::move(axes));
    if (output.shape() != plan.outputShape())
        throw std::runtime_error("Reference reduction output shape mismatch.");
    detail::requireProvablyDistinctDestinationElementOffsets(output, "Reference reduction",
                                                             "output");
    detail::rejectOverlappingTensorStorageUnlessIdenticallyMapped(
        output, plan.input,
        "Reference reduction output overlaps input with a different storage mapping.");
    kernel(plan, output);
}

Tensor referenceReduce(Tensor input, std::vector<size_t> axes, ReductionOperation operation,
                       ScalarType outputType, ScalarType accumulatorType) {
    const auto kernel = reductionKernel(input.type(), outputType, operation, accumulatorType);
    const ReductionPlan plan(std::move(input), std::move(axes));
    Tensor output(outputType, plan.outputShape());
    kernel(plan, output);
    return output;
}

void referenceSumInto(Tensor input, Tensor output, std::vector<size_t> axes,
                      ScalarType accumulatorType) {
    referenceReduceInto(std::move(input), std::move(output), std::move(axes),
                        ReductionOperation::Sum, accumulatorType);
}

Tensor referenceSum(Tensor input, std::vector<size_t> axes, ScalarType outputType,
                    ScalarType accumulatorType) {
    return referenceReduce(std::move(input), std::move(axes), ReductionOperation::Sum, outputType,
                           accumulatorType);
}

void referenceMaximumAbsoluteInto(Tensor input, Tensor output, ScalarType accumulatorType) {
    auto axes = detail::ascendingIndexOrder(input.shape().rank());
    referenceReduceInto(std::move(input), std::move(output), std::move(axes),
                        ReductionOperation::MaximumAbsolute, accumulatorType);
}

Tensor referenceMaximumAbsolute(Tensor input, ScalarType outputType, ScalarType accumulatorType) {
    auto axes = detail::ascendingIndexOrder(input.shape().rank());
    return referenceReduce(std::move(input), std::move(axes), ReductionOperation::MaximumAbsolute,
                           outputType, accumulatorType);
}

}  // namespace roc::hostnumerics
