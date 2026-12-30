// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <variant>

namespace roc::hostnumerics {
// Each activation carries its own parameters. A default-constructed
// ActivationFunction is the identity. Integer computation requires integral
// parameters and supports identity, absolute, ReLU and its variants, and clamp.
struct IdentityActivation {};
struct AbsoluteActivation {};
struct ReluActivation {};
struct GeluActivation {};
struct GeluDerivativeActivation {};
struct ReluDerivativeActivation {};
struct SigmoidActivation {};
struct SiluActivation {};

struct ClippedReluActivation {
    double lower = 0.0;
    double upper = 0.0;
};

struct GeluScalingActivation {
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
    double beta = 1.0;
};

struct ClampActivation {
    double minimum = 0.0;
    double maximum = 0.0;
};

using ActivationFunction =
    std::variant<IdentityActivation, AbsoluteActivation, ClippedReluActivation, ReluActivation,
                 GeluActivation, GeluDerivativeActivation, GeluScalingActivation,
                 LeakyReluActivation, ReluDerivativeActivation, SigmoidActivation, TanhActivation,
                 SiluActivation, SwishActivation, ClampActivation>;
}  // namespace roc::hostnumerics
