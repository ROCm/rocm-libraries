// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/reduction.hpp>

#include "reduction_slices.hpp"
#include "reference_common.hpp"

namespace roc::hostnumerics {
namespace detail {
struct ReductionInvocation {
    Tensor input;
    Tensor output;
    std::vector<size_t> axes;
    ReductionOperation operation;
    ScalarType accumulatorType;
};

inline ReductionPlan validateReductionArguments(const Tensor& input,
                                                const std::vector<size_t>& axes,
                                                ReductionOperation operation, ScalarType outputType,
                                                ScalarType accumulatorType) {
    if (!isConcreteScalarType(outputType))
        throw std::runtime_error("Reference reduction output type is invalid.");

    const bool complexAccumulator = accumulatorType == ScalarType::ComplexFloat32 ||
                                    accumulatorType == ScalarType::ComplexFloat64;
    if (operation == ReductionOperation::MaximumAbsolute &&
        (complexAccumulator || isComplexScalarType(input.type()) ||
         isComplexScalarType(outputType)))
        throw std::runtime_error("Maximum-absolute reduction currently requires real tensors.");
    if (!complexAccumulator && isComplexScalarType(input.type()))
        throw std::runtime_error("Real reference reduction cannot consume a complex input tensor.");
    if (complexAccumulator != isComplexScalarType(outputType))
        throw std::runtime_error("Reference reduction accumulator/output complexity mismatch.");

    switch (operation) {
        case ReductionOperation::Sum:
            switch (accumulatorType) {
                case ScalarType::Float32:
                case ScalarType::Float64:
                case ScalarType::Int32:
                case ScalarType::ComplexFloat32:
                case ScalarType::ComplexFloat64:
                    break;
                default:
                    throw std::runtime_error(
                        "Reference sum supports F32, F64, I32, C64, and C128 accumulators.");
            }
            break;
        case ReductionOperation::MaximumAbsolute:
            switch (accumulatorType) {
                case ScalarType::Float16:
                case ScalarType::BFloat16:
                case ScalarType::Float32:
                case ScalarType::Float64:
                    break;
                default:
                    throw std::runtime_error(
                        "Maximum-absolute reduction supports F16, BF16, F32, and F64 "
                        "accumulators.");
            }
            break;
        default:
            throw std::runtime_error("Reference reduction operation is invalid.");
    }

    return ReductionPlan(input.shape(), axes);
}

inline ReductionPlan validateReductionInvocation(const ReductionInvocation& invocation) {
    ReductionPlan plan =
        validateReductionArguments(invocation.input, invocation.axes, invocation.operation,
                                   invocation.output.type(), invocation.accumulatorType);
    if (invocation.output.shape() != plan.outputShape)
        throw std::runtime_error("Reference reduction output shape mismatch.");
    requireProvablyDistinctDestinationElementOffsets(invocation.output, "Reference reduction",
                                                     "output");
    rejectOverlappingTensorStorageUnlessIdenticallyMapped(
        invocation.output, invocation.input,
        "Reference reduction output overlaps input with a different storage mapping.");
    return plan;
}

template <typename Accumulator>
void referenceReductionTyped(const ReductionInvocation& invocation, const ReductionPlan& plan) {
    const RuntimeTensorReader<Accumulator> input(invocation.input);
    const RuntimeTensorWriter<Accumulator> output(invocation.output);

    plan.forEachSlice([&](auto destination, auto visit) {
        Accumulator result{};
        visit([&](auto index) {
            const Accumulator value = input(index);
            if constexpr (IsComplex<Accumulator>::value) {
                result += value;
            } else if (invocation.operation == ReductionOperation::Sum) {
                result = wrappingAdd(result, value);
            } else if constexpr (std::is_floating_point_v<Accumulator>) {
                if (!std::isnan(value)) result = std::max(result, std::abs(value));
            }
        });
        output.store(destination, result);
    });
}
}  // namespace detail
}  // namespace roc::hostnumerics
