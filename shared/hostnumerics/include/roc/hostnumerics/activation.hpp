// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <utility>
#include <variant>

namespace roc::hostnumerics {
// Each activation carries its own parameters. A default-constructed
// ActivationFunction is the identity. Integer computation requires integral
// parameters and supports identity, absolute, ReLU and its variants, and clamp.
struct IdentityActivation {};
struct AbsoluteActivation {};
struct ReluActivation {};
struct SigmoidActivation {};

struct ClippedReluActivation {
    double lower = 0.0;
    double upper = 0.0;
};

struct GeluActivation {
    double scale = 1.0;
};

struct LeakyReluActivation {
    double negativeSlope = 0.0;
};

struct TanhActivation {
    double inputScale = 1.0;
    double outputScale = 1.0;
};

struct SwishActivation {
    // beta = 1 gives SiLU.
    double beta = 1.0;
};

struct ClampActivation {
    double minimum = 0.0;
    double maximum = 0.0;
};

class ActivationFunction {
   public:
    using Operation =
        std::variant<IdentityActivation, AbsoluteActivation, ClippedReluActivation, ReluActivation,
                     GeluActivation, LeakyReluActivation, SigmoidActivation, TanhActivation,
                     SwishActivation, ClampActivation>;

    ActivationFunction() = default;

    template <typename F>
        requires std::constructible_from<Operation, F>
    ActivationFunction(F operation) : operation_(std::move(operation)) {}

    // The first derivative uses the same parameters as the original function.
    // For example, the derivative of ReLU on [-1, 0, 2] gives [0, 0, 1].
    // Requesting a second derivative throws.
    [[nodiscard]] ActivationFunction derivative() const;

    [[nodiscard]] const Operation& operation() const noexcept {
        return operation_;
    }
    [[nodiscard]] bool isDerivative() const noexcept {
        return derivative_;
    }
    [[nodiscard]] bool isIdentity() const noexcept {
        return !derivative_ && std::holds_alternative<IdentityActivation>(operation_);
    }

   private:
    Operation operation_;
    bool derivative_ = false;
};
}  // namespace roc::hostnumerics
