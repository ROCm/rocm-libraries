// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <roc/hostnumerics/scalar_type.hpp>

namespace roc::hostnumerics {
/// Stored fraction bits per real component of a concrete scalar type.
/// Integer, Boolean and exponent-only formats return zero.
int ulpMantissaBits(ScalarType type);

/// Divide the absolute difference by the hipBLASLt reference-relative step.
/// The step is the smallest power of two at least as large as |exact|, scaled by
/// 2^(-mantissaBits). For an exact value of zero, the unscaled step is one.
/// Supply a supported fraction width using ulpMantissaBits.
/// Equal inputs (including signed zeros and equal infinities) give zero.
/// Other pairs containing a non-finite value give infinity, as do finite pairs
/// whose ratio overflows double.
double ulpDistance(double exact, double approximation, int mantissaBits);

/// Distance between ordered encodings after round-to-nearest conversion to the concrete type.
/// Inputs to a complex type represent one real component each. Integer and
/// Boolean types use absolute difference on the supplied values. E8M0 and
/// E8M0Zero use ulpDistance with zero fraction bits.
/// Uses the same non-finite input rules as ulpDistance.
/// For unsigned formats that encode values (E4M3 and E5M3), negative zero is
/// treated as zero and unequal pairs containing a negative input give infinity.
/// Invalid ScalarType values throw std::runtime_error.
///
/// For FP32 1.5 and its next representable value, ulpDistance gives 0.5 and
/// encodedUlpDistance gives 1. See ScalarUlpTutorial for the executable example.
double encodedUlpDistance(double exact, double approximation, ScalarType type);
}  // namespace roc::hostnumerics
