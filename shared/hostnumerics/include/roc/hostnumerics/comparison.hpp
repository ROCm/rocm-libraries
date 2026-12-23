// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

#include <roc/hostnumerics/index_range.hpp>
#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
enum class UlpComparisonMode {
    /// `|expected - observed|` divided by the spacing at `expected`.
    RelativeSpacing,
    /// Distance between ordered encodings after conversion to `ulpType`; integer types use exact
    /// absolute difference before the result is represented as double, and types without an
    /// encoded-distance implementation use `RelativeSpacing`.
    EncodedDistance,
};

enum class ComplexComparisonMode {
    /// Compare real and imaginary components independently. Both component comparisons must pass.
    Componentwise,

    /// Compare the complex-difference magnitude against a tolerance scaled by the expected
    /// complex-value magnitude.
    Magnitude,
};

enum class ElementwiseToleranceModel {
    /// absoluteTolerance + relativeTolerance * |expected|.
    ExpectedScaled,
    /// absoluteTolerance + relativeTolerance * (|observed| + |expected| + 1).
    SymmetricUnitScaled,
};

enum class ComparisonArithmeticPrecision {
    Float32,
    Float64,
};

/// Configures three independent comparison criteria plus optional evidence and reporting.
///
/// For each finite real component, let
///
///   difference = |observed - expected|
///   tolerance = absoluteTolerance + relativeTolerance * |expected|
///
/// A finite component passes when `difference <= tolerance` by default. Signed zeros compare equal.
/// NaNs pass only when both values are NaN and `equalNaNs` is true. Infinities pass only when they
/// are equal. The default is NumPy's asymmetric real-valued `isclose` rule: expected is the
/// reference value. `SymmetricUnitScaled` instead uses
/// `absoluteTolerance + relativeTolerance * (|observed| + |expected| + 1)`; callers can select
/// strict inequality and float arithmetic to reproduce comparison rules evaluated in float.
/// With both tolerances zero, finite values must be equal before any conversion to the comparison
/// precision. Asking for statistics or mismatch examples never changes the decision.
///
/// A mixed integer/floating comparison forms the double-precision difference from the stored
/// operands. Float32 tolerance arithmetic rounds that difference to float. With zero tolerances,
/// UInt64(2^53 + 1) differs from Float64(2^53) by one. The same difference contributes to norms,
/// discrepancy reports and integer ULP distances. Floating encoded ULP distances use the selected
/// encoding.
///
/// In `ComplexComparisonMode::Magnitude`, difference and the values used by the selected tolerance
/// model are complex magnitudes. The default model is NumPy's finite complex `isclose` formula.
/// Magnitude mode decodes components to double for reporting and evaluates pass/fail in the
/// selected arithmetic precision, so storage-type rounding at a boundary can differ from NumPy.
/// A complex value containing any NaN is
/// one logical NaN; when `equalNaNs` is true, two such values match before signed-zero and infinity
/// classification. Non-NaN infinities match only when both complex components are exactly equal.
///
/// Pass/fail criteria are:
///
/// - `allClose`: every selected logical element must pass the component rule above.
/// - `relativeFrobeniusTolerance`: `||observed - expected||F / ||expected||F` must satisfy the
///   configured inclusive tolerance. By default, a zero expected norm produces 0 for a
///   zero difference and infinity otherwise. This criterion requires `computeFrobenius`.
/// - `maximumUlpTolerance`: the maximum component ULP distance must be less than or equal to the
///   configured tolerance. This criterion requires `computeUlp` and a concrete `ulpType`.
struct ComparisonOptions {
    // Criteria. `allClose` directly enables the elementwise criterion. The Frobenius and ULP
    // criteria are enabled by their optional tolerance fields below.
    bool allClose = true;
    double absoluteTolerance = 0.0;
    double relativeTolerance = 0.0;
    ElementwiseToleranceModel elementwiseToleranceModel = ElementwiseToleranceModel::ExpectedScaled;
    /// Floating comparisons use this arithmetic; integer differences retain exact integer values.
    ComparisonArithmeticPrecision arithmeticPrecision = ComparisonArithmeticPrecision::Float64;
    bool strictElementwiseTolerance = false;
    bool equalNaNs = false;
    /// Preserve IEEE 0/0 = NaN instead of defining an exact zero norm ratio as zero.
    bool zeroExpectedNormIsNaN = false;
    /// Make relative norm evidence NaN when either tensor contains any non-finite value.
    bool nonFiniteValuesInvalidateRelativeNorms = false;
    ComplexComparisonMode complexComparisonMode = ComplexComparisonMode::Componentwise;

    // Evidence. These fields do not affect pass/fail by themselves.
    /// Collect non-finite counters and maximum elementwise differences.
    bool computeElementwiseStatistics = true;
    /// Collect observed, expected, and difference Frobenius norms and maximum magnitudes.
    bool computeFrobenius = true;
    /// Collect maximum, sum, average, and component count in the configured ULP representation.
    bool computeUlp = false;
    /// `std::nullopt` means no ULP representation is configured. `ScalarType::Count` is invalid.
    std::optional<ScalarType> ulpType;
    UlpComparisonMode ulpMode = UlpComparisonMode::EncodedDistance;

    // Criteria over collected evidence. A configured tolerance requires its compute flag.
    std::optional<double> relativeFrobeniusTolerance;
    std::optional<double> maximumUlpTolerance;

    // Reporting. `reportMatchingElements` records visited comparisons, including mismatches, in
    // `reportedComparisons`. `maxReportedMismatches` caps each reported vector independently.
    bool reportMatchingElements = false;
    size_t maxReportedMismatches = 10;
};

/// Decoded value for diagnostics. Conversion to double can round wide integers.
struct ComparisonValue {
    double real = 0.0;
    double imaginary = 0.0;
    bool complex = false;
};

/// One reported logical tensor element. `index` is the selected element's linear logical index in
/// the supplied traversal order; `coordinates` are tensor coordinates; offsets
/// are element offsets from the start of each tensor's storage, not byte offsets. Reported values
/// are normalized to double and can round wide integers, while comparison retains integer precision
/// when computing `absoluteDifference`. For a complex value, `absoluteDifference` is the
/// complex-difference magnitude. `tolerance` is the larger component tolerance in componentwise
/// mode and the complex-value tolerance in magnitude mode.
struct Mismatch {
    size_t index = 0;
    std::vector<size_t> coordinates;
    ptrdiff_t observedOffset = 0;
    ptrdiff_t expectedOffset = 0;
    double observed = 0.0;
    double expected = 0.0;
    double observedImaginary = 0.0;
    double expectedImaginary = 0.0;
    double absoluteDifference = 0.0;
    double tolerance = 0.0;
    bool matched = false;
};

/// Comparison outcome, collected evidence, and bounded reports.
///
/// `allCloseEvaluated`, `frobeniusEvaluated`, and `ulpEvaluated` state whether the corresponding
/// criterion contributed to `passed()`. An unevaluated criterion retains a `...Passed` value of
/// true for source compatibility. Evidence can be present while its criterion is unevaluated.
struct ComparisonReport {
    /// Number of selected logical tensor elements. A complex element counts once.
    size_t compared = 0;

    /// Number of logical elements that failed the elementwise criterion; zero if it was disabled.
    size_t mismatches = 0;

    // Elementwise evidence. matchedNaNs and matchedInfinities count real components in
    // componentwise mode and logical values in magnitude mode. nonFiniteMismatches always counts
    // logical values. For complex values, maxAbsoluteDifference uses the complex-difference
    // magnitude. Relative evidence uses expected as the reference.
    size_t matchedNaNs = 0;
    size_t matchedInfinities = 0;
    size_t nonFiniteMismatches = 0;
    double maxAbsoluteDifference = 0.0;
    double maxRelativeDifference = 0.0;

    // Norm evidence over selected finite values. Matched non-finite values are excluded.
    // A non-finite mismatch makes the difference and relative errors infinite unless
    // nonFiniteValuesInvalidateRelativeNorms requests NaN relative errors.
    double maximumObservedMagnitude = 0.0;
    double maximumExpectedMagnitude = 0.0;
    double frobeniusDifference = 0.0;
    double frobeniusObserved = 0.0;
    double frobeniusExpected = 0.0;
    double relativeFrobeniusError = 0.0;
    double relativeMaximumError = 0.0;

    // ULP evidence counts real components; each complex element contributes two components.
    // Matched NaNs and infinities count as compared components with zero distance. Integer input
    // differences for an integer ulpType are computed exactly before conversion to double.
    double maximumUlp = 0.0;
    double sumUlp = 0.0;
    double averageUlp = 0.0;
    size_t ulpCompared = 0;

    bool allCloseEvaluated = false;
    bool frobeniusEvaluated = false;
    bool ulpEvaluated = false;
    bool allClosePassed = true;
    bool frobeniusPassed = true;
    bool ulpPassed = true;
    std::vector<Mismatch> reportedMismatches;
    std::vector<Mismatch> reportedComparisons;

    /// Conjunction of the three `...Passed` fields. `compare` leaves an unevaluated criterion true,
    /// so this is the conjunction of enabled criteria and is true when none were enabled.
    bool passed() const {
        return allClosePassed && frobeniusPassed && ulpPassed;
    }
};

struct ComparisonTolerance {
    double absolute = 0.0;
    double relative = 0.0;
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

/// Absolute-only elementwise comparison that treats NaNs as equal.
ComparisonOptions nearComparisonOptions(double absoluteTolerance);

/// Uses NumPy's finite-value allclose formula with caller-supplied tolerances.
/// Complex values use double-precision magnitude comparison as documented on ComparisonOptions.
ComparisonOptions allCloseComparisonOptions(double absoluteTolerance, double relativeTolerance,
                                            bool equalNaNs);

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

ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options);

ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const IndexRange& range,
                         const Permutation& order);
ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const std::set<size_t>& indices,
                         const Permutation& order);

ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const IndexRange& indices,
                         LastDimensionFastest);
ComparisonReport compare(const Tensor& observed, const Tensor& expected,
                         const ComparisonOptions& options, const std::set<size_t>& indices,
                         LastDimensionFastest);

/// Formats aggregate comparison evidence and any recorded mismatch samples.
/// Callers may prepend product-specific context to the returned text.
std::string formatComparisonReport(const ComparisonReport& report);

/// Returns the first candidate pair, in absolute-major then relative-minor input order, for which
/// all enabled criteria pass. The search sets the asymmetric absolute and relative tolerances and
/// all other supplied options remain active, including the complex-value policy.
std::optional<ComparisonTolerance> findAllCloseTolerance(const Tensor& observed,
                                                         const Tensor& expected,
                                                         std::span<const double> absoluteCandidates,
                                                         std::span<const double> relativeCandidates,
                                                         ComparisonOptions options);

std::optional<ComparisonTolerance> findAllCloseTolerance(
    const Tensor& observed, const Tensor& expected, std::span<const double> absoluteCandidates,
    std::span<const double> relativeCandidates, ComparisonOptions options,
    const IndexRange& indices, const Permutation& order);
std::optional<ComparisonTolerance> findAllCloseTolerance(
    const Tensor& observed, const Tensor& expected, std::span<const double> absoluteCandidates,
    std::span<const double> relativeCandidates, ComparisonOptions options,
    const std::set<size_t>& indices, const Permutation& order);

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
