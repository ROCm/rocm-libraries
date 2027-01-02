// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <set>
#include <variant>
#include <vector>

#include <roc/hostnumerics/activation.hpp>
#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// For an intermediate value x, a function computes f(x). An activation factor
// computes x * f(input) after broadcasting input to the matrix shape. For
// example, with the ReLU derivative, x = [10, 20] and input = [-1, 2] give [0, 20].
struct ActivationFactor {
    ActivationFunction function;
    Tensor input;
};
using EpilogueActivation = std::variant<ActivationFunction, ActivationFactor>;

// Broadcast scale and offset independently. Round the product to the compute
// type before adding the offset. For raw values [[1, 2], [3, 4]], scale
// [[2], [3]] and offset [0, -1], the result is [[2, 3], [9, 11]].
struct AffineTransform {
    Tensor scale;
    Tensor offset;
};

// Numerical policy and optional inputs for the standalone rank-two epilogue.
// Real computation requires real matrix operands. Complex computation accepts
// real or complex operands, uses the identity activation and omits amax. Each
// matrix output must be complex exactly when the computation is complex.
struct EpilogueOptions {
    explicit EpilogueOptions(ScalarType compute);

    ScalarType computeType;
    // Ordered broadcast factors are combined first, then applied to the input.
    // inputScale is an additional rank-zero factor applied afterward.
    std::vector<Tensor> inputScaleFactors;
    std::optional<Tensor> inputScale;
    std::optional<Tensor> addend;       // Optional matrix added before bias and activation.
    std::optional<Tensor> addendScale;  // Optional rank-zero factor applied to addend.
    std::optional<Tensor> bias;         // Any shape broadcast-compatible with input.
    EpilogueActivation activation;
    Tensor outputScale;
    Tensor auxiliaryScale;
    // Capture auxiliaryScale * x before activation and amax after activation.
    // rawOutput captures the result after outputScale. The optional transform
    // then computes scale * raw + offset before the final store.
    std::optional<AffineTransform> outputTransform;
    // Final stores use the same conversion options as Tensor. By default, integer
    // outputs truncate and wrap, except packed integers which saturate. For example,
    // nearest-even rounding with saturation stores [-9, 2.5, 7.5] as [-8, 2, 7]
    // in Int4. InfinityToNaN requires an output with NaN and no infinity.
    std::optional<ScalarConversionOptions> outputConversion;
    std::optional<ScalarConversionOptions> auxiliaryOutputConversion;
    bool accumulateAmax = false;

    [[nodiscard]] bool hasIdentityActivation() const noexcept {
        const auto* function = std::get_if<ActivationFunction>(&activation);
        return function && function->isIdentity();
    }
};

// Scalar types to allocate for an owning epilogue call. Optional types request
// the corresponding additional result tensor.
struct EpilogueOutputTypes {
    ScalarType output;
    std::optional<ScalarType> rawOutput;
    std::optional<ScalarType> auxiliaryOutput;
    std::optional<ScalarType> amax;
};

struct EpilogueOutputs {
    Tensor output;
    std::optional<Tensor> rawOutput;
    std::optional<Tensor> auxiliaryOutput;
    // Int32 computation reduces the full magnitude of INT32_MIN. An integer amax
    // destination saturates when it cannot represent that magnitude.
    std::optional<Tensor> amax;
};

// Owning calls leave unselected coordinates zero-initialized.
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& outputTypes,
                                  const EpilogueOptions& options);

EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& outputTypes,
                                  const EpilogueOptions& options, const IndexRange& range,
                                  const Permutation& order);
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& outputTypes,
                                  const EpilogueOptions& options, const std::set<size_t>& indices,
                                  const Permutation& order);

// Writes selected coordinates into caller-owned destinations. The primary
// output may exactly alias input or addend; other overlapping input/output or
// output/output storage is rejected.
void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options);
void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options, const IndexRange& range,
                           const Permutation& order);
void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options, const std::set<size_t>& indices,
                           const Permutation& order);
}  // namespace roc::hostnumerics
