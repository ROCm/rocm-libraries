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
    size_t mismatches = 0;
    std::vector<SentinelMismatch> reportedMismatches;

    bool passed() const {
        return mismatches == 0;
    }
};

/// Checks `[firstElement, firstElement + elementCount)` for the type's unwritten sentinel and
/// reports absolute storage element indices. Integer sentinels are the signed minimum or the
/// unsigned maximum. Floating types use infinity if supported, otherwise NaN. Complex sentinels
/// require both components to be infinite. Every Boolean element is a mismatch.
///
/// Throws `std::runtime_error` when the scalar type has no storage, the element range
/// overflows, or the storage span does not contain the complete range.
SentinelReport checkUnwrittenSentinel(ScalarType type, std::span<const std::byte> storage,
                                      size_t firstElement, size_t elementCount,
                                      SentinelRegion region, size_t maxReportedMismatches);

/// With an expectedEncoding, compares each element's stored bits with one encoded
/// scalar. For example, a Float8E4M3 guard of 0x7f detects a write of 0xff even though both decode
/// as NaN. The encoding must occupy exactly ceil(storageBits / 8) bytes. Packed scalars use
/// the low storageBits of the first byte.
/// std::nullopt uses the default unwritten sentinel for the type. An engaged empty span throws.
SentinelReport checkUnwrittenSentinel(ScalarType type, std::span<const std::byte> storage,
                                      size_t firstElement, size_t elementCount,
                                      SentinelRegion region, size_t maxReportedMismatches,
                                      std::optional<std::span<const std::byte>> expectedEncoding);

/// Checks every element in `[0, allocatedElements)` that is not addressed by `logicalTensor`.
/// Reported indices are storage element offsets in that same range. Throws `std::runtime_error`
/// if the allocated range exceeds storage or any logical tensor coordinate addresses outside it.
SentinelReport checkUnusedTensorStorage(const Tensor& logicalTensor, size_t allocatedElements,
                                        SentinelRegion region, size_t maxReportedMismatches);

/// Uses the same exact-encoding rules as checkUnwrittenSentinel for unused tensor storage.
SentinelReport checkUnusedTensorStorage(const Tensor& logicalTensor, size_t allocatedElements,
                                        SentinelRegion region, size_t maxReportedMismatches,
                                        std::optional<std::span<const std::byte>> expectedEncoding);
}  // namespace roc::hostnumerics
