// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include <roc/hostnumerics/scalar_type.hpp>
#include <roc/hostnumerics/tensor.hpp>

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

/// Decoded value for diagnostics. Conversion to double can round wide integers.
struct ComparisonValue {
    double real = 0.0;
    double imaginary = 0.0;
    bool complex = false;
};

/// Location supplied by the caller. Inside denotes padding or holes in the allocation.
enum class SentinelRegion { Unspecified, Before, Inside, After };

/// One overwritten sentinel. `index` is always an element offset from the start of the storage
/// span passed to the sentinel routine, independent of `region` and the checked range's start.
struct SentinelMismatch {
    SentinelRegion region = SentinelRegion::Unspecified;
    size_t index = 0;
    ComparisonValue observed;
};

struct SentinelReport {
    size_t checked = 0;
    /// Total mismatches, including those beyond the reporting limit.
    size_t mismatches = 0;
    /// The first mismatches in increasing storage order, up to the requested limit.
    std::vector<SentinelMismatch> reportedMismatches;

    bool passed() const {
        return mismatches == 0;
    }
};

/// Checks `[firstElement, firstElement + elementCount)` and reports absolute storage indices.
///
/// With `std::nullopt`, the sentinel is the minimum signed integer, maximum unsigned integer,
/// either sign of infinity for floating types that support it, or any NaN for floating types
/// that support only NaN. Complex sentinels require both components to be infinite. Each
/// Boolean and finite-only floating-point element is a mismatch in this mode.
///
/// With `expectedEncoding`, compares stored bits. A Float8E4M3 guard of 0x7f detects a write of
/// 0xff even though both decode as NaN. Supply exactly ceil(storageBits / 8) bytes in the
/// scalar's storage byte order. Packed scalars use the low storageBits of the supplied byte.
///
/// Throws `std::runtime_error` for an invalid type, an unrepresentable range, insufficient
/// storage, or an encoding of the wrong size. See SentinelTutorial for an executable example.
SentinelReport checkUnwrittenSentinel(
    ScalarType type, std::span<const std::byte> storage, size_t firstElement, size_t elementCount,
    SentinelRegion region, size_t maxReportedMismatches,
    std::optional<std::span<const std::byte>> expectedEncoding = std::nullopt);

/// Checks every element in `[0, allocatedElements)` that is not addressed by `logicalTensor`.
/// Reported indices are storage offsets in that same range. Uses the same sentinel defaults,
/// encoding rules, and range validation as checkUnwrittenSentinel. Throws `std::runtime_error`
/// if any logical tensor coordinate addresses outside the allocated range.
SentinelReport checkUnusedTensorStorage(
    const Tensor& logicalTensor, size_t allocatedElements, SentinelRegion region,
    size_t maxReportedMismatches,
    std::optional<std::span<const std::byte>> expectedEncoding = std::nullopt);
}  // namespace roc::hostnumerics
