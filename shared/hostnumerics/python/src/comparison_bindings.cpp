// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include <roc/hostnumerics/comparison.hpp>
#include <roc/hostnumerics/permutation.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
std::optional<std::span<const std::byte>> sentinelEncoding(const std::optional<nb::bytes>& bytes) {
    if (!bytes) return std::nullopt;
    return std::as_bytes(std::span(bytes->c_str(), bytes->size()));
}
}  // namespace

void registerComparisonBindings(nb::module_& module) {
    nb::enum_<UlpComparisonMode>(module, "UlpComparisonMode")
        .value("RelativeSpacing", UlpComparisonMode::RelativeSpacing)
        .value("EncodedDistance", UlpComparisonMode::EncodedDistance);

    nb::enum_<ComplexComparisonMode>(module, "ComplexComparisonMode")
        .value("Componentwise", ComplexComparisonMode::Componentwise)
        .value("Magnitude", ComplexComparisonMode::Magnitude);

    nb::enum_<ElementwiseToleranceModel>(module, "ElementwiseToleranceModel")
        .value("ExpectedScaled", ElementwiseToleranceModel::ExpectedScaled)
        .value("SymmetricUnitScaled", ElementwiseToleranceModel::SymmetricUnitScaled);

    nb::enum_<ComparisonArithmeticPrecision>(module, "ComparisonArithmeticPrecision")
        .value("Float32", ComparisonArithmeticPrecision::Float32)
        .value("Float64", ComparisonArithmeticPrecision::Float64);

    nb::class_<ComparisonOptions>(module, "ComparisonOptions")
        .def(nb::init<>())
        .def_rw("all_close", &ComparisonOptions::allClose)
        .def_rw("absolute_tolerance", &ComparisonOptions::absoluteTolerance)
        .def_rw("relative_tolerance", &ComparisonOptions::relativeTolerance)
        .def_rw("elementwise_tolerance_model", &ComparisonOptions::elementwiseToleranceModel)
        .def_rw("arithmetic_precision", &ComparisonOptions::arithmeticPrecision)
        .def_rw("strict_elementwise_tolerance", &ComparisonOptions::strictElementwiseTolerance)
        .def_rw("equal_nans", &ComparisonOptions::equalNaNs)
        .def_rw("zero_expected_norm_is_nan", &ComparisonOptions::zeroExpectedNormIsNaN)
        .def_rw("non_finite_values_invalidate_relative_norms",
                &ComparisonOptions::nonFiniteValuesInvalidateRelativeNorms)
        .def_rw("complex_comparison_mode", &ComparisonOptions::complexComparisonMode)
        .def_rw("compute_elementwise_statistics", &ComparisonOptions::computeElementwiseStatistics)
        .def_rw("compute_frobenius", &ComparisonOptions::computeFrobenius)
        .def_rw("compute_ulp", &ComparisonOptions::computeUlp)
        .def_rw("ulp_type", &ComparisonOptions::ulpType)
        .def_rw("ulp_mode", &ComparisonOptions::ulpMode)
        .def_rw("relative_frobenius_tolerance", &ComparisonOptions::relativeFrobeniusTolerance)
        .def_rw("maximum_ulp_tolerance", &ComparisonOptions::maximumUlpTolerance)
        .def_rw("report_matching_elements", &ComparisonOptions::reportMatchingElements)
        .def_rw("max_reported_mismatches", &ComparisonOptions::maxReportedMismatches);

    nb::class_<ComparisonValue>(module, "ComparisonValue")
        .def_ro("real", &ComparisonValue::real)
        .def_ro("imaginary", &ComparisonValue::imaginary)
        .def_ro("complex", &ComparisonValue::complex);

    nb::class_<Mismatch>(module, "Mismatch")
        .def_ro("index", &Mismatch::index)
        .def_ro("coordinates", &Mismatch::coordinates)
        .def_ro("observed_offset", &Mismatch::observedOffset)
        .def_ro("expected_offset", &Mismatch::expectedOffset)
        .def_ro("observed", &Mismatch::observed)
        .def_ro("expected", &Mismatch::expected)
        .def_ro("observed_imaginary", &Mismatch::observedImaginary)
        .def_ro("expected_imaginary", &Mismatch::expectedImaginary)
        .def_ro("absolute_difference", &Mismatch::absoluteDifference)
        .def_ro("tolerance", &Mismatch::tolerance)
        .def_ro("matched", &Mismatch::matched);

    nb::class_<ComparisonReport>(module, "ComparisonReport")
        .def_ro("compared", &ComparisonReport::compared)
        .def_ro("mismatches", &ComparisonReport::mismatches)
        .def_ro("matched_nans", &ComparisonReport::matchedNaNs)
        .def_ro("matched_infinities", &ComparisonReport::matchedInfinities)
        .def_ro("non_finite_mismatches", &ComparisonReport::nonFiniteMismatches)
        .def_ro("max_absolute_difference", &ComparisonReport::maxAbsoluteDifference)
        .def_ro("max_relative_difference", &ComparisonReport::maxRelativeDifference)
        .def_ro("maximum_observed_magnitude", &ComparisonReport::maximumObservedMagnitude)
        .def_ro("maximum_expected_magnitude", &ComparisonReport::maximumExpectedMagnitude)
        .def_ro("frobenius_difference", &ComparisonReport::frobeniusDifference)
        .def_ro("frobenius_observed", &ComparisonReport::frobeniusObserved)
        .def_ro("frobenius_expected", &ComparisonReport::frobeniusExpected)
        .def_ro("relative_frobenius_error", &ComparisonReport::relativeFrobeniusError)
        .def_ro("relative_maximum_error", &ComparisonReport::relativeMaximumError)
        .def_ro("maximum_ulp", &ComparisonReport::maximumUlp)
        .def_ro("sum_ulp", &ComparisonReport::sumUlp)
        .def_ro("average_ulp", &ComparisonReport::averageUlp)
        .def_ro("ulp_compared", &ComparisonReport::ulpCompared)
        .def_ro("all_close_passed", &ComparisonReport::allClosePassed)
        .def_ro("frobenius_passed", &ComparisonReport::frobeniusPassed)
        .def_ro("ulp_passed", &ComparisonReport::ulpPassed)
        .def_ro("reported_mismatches", &ComparisonReport::reportedMismatches)
        .def_ro("reported_comparisons", &ComparisonReport::reportedComparisons)
        .def_prop_ro("passed", &ComparisonReport::passed)
        .def("__str__", &formatComparisonReport);

    nb::class_<ComparisonTolerance>(module, "ComparisonTolerance")
        .def_ro("absolute", &ComparisonTolerance::absolute)
        .def_ro("relative", &ComparisonTolerance::relative);

    nb::enum_<SentinelRegion>(module, "SentinelRegion")
        .value("Unspecified", SentinelRegion::Unspecified)
        .value("Before", SentinelRegion::Before)
        .value("Inside", SentinelRegion::Inside)
        .value("After", SentinelRegion::After);

    nb::class_<SentinelMismatch>(module, "SentinelMismatch")
        .def_ro("region", &SentinelMismatch::region)
        .def_ro("index", &SentinelMismatch::index)
        .def_ro("observed", &SentinelMismatch::observed);

    nb::class_<SentinelReport>(module, "SentinelReport")
        .def_ro("checked", &SentinelReport::checked)
        .def_ro("mismatches", &SentinelReport::mismatches)
        .def_ro("reported_mismatches", &SentinelReport::reportedMismatches)
        .def_prop_ro("passed", &SentinelReport::passed);

    module.def(
        "compare",
        [](const Tensor& observed, const Tensor& expected, const ComparisonOptions& options) {
            return compare(observed, expected, options);
        },
        "observed"_a, "expected"_a, "options"_a);
    module.def(
        "compare",
        [](const Tensor& observed, const Tensor& expected, const ComparisonOptions& options,
           const IndexRange& indices, const Permutation& order) {
            return compare(observed, expected, options, indices, order);
        },
        "observed"_a, "expected"_a, "options"_a, "indices"_a, "index_order"_a);
    module.def(
        "compare",
        [](const Tensor& observed, const Tensor& expected, const ComparisonOptions& options,
           const IndexRange& indices, const LastDimensionFastest& order) {
            return compare(observed, expected, options, indices, order);
        },
        "observed"_a, "expected"_a, "options"_a, "indices"_a, "index_order"_a);
    module.def(
        "compare",
        [](const Tensor& observed, const Tensor& expected, const ComparisonOptions& options,
           const std::set<size_t>& indices, const Permutation& order) {
            return compare(observed, expected, options, indices, order);
        },
        "observed"_a, "expected"_a, "options"_a, "indices"_a, "index_order"_a);
    module.def(
        "compare",
        [](const Tensor& observed, const Tensor& expected, const ComparisonOptions& options,
           const std::set<size_t>& indices, const LastDimensionFastest& order) {
            return compare(observed, expected, options, indices, order);
        },
        "observed"_a, "expected"_a, "options"_a, "indices"_a, "index_order"_a);
    module.def("near_comparison_options", &nearComparisonOptions, "absolute_tolerance"_a);
    module.def("allclose_comparison_options", &allCloseComparisonOptions, "absolute_tolerance"_a,
               "relative_tolerance"_a, "equal_nans"_a);
    module.def("ulp_mantissa_bits", &ulpMantissaBits, "type"_a);
    module.def("ulp_distance", &ulpDistance, "exact"_a, "approximation"_a, "mantissa_bits"_a);
    module.def("encoded_ulp_distance", &encodedUlpDistance, "exact"_a, "approximation"_a, "type"_a);
    module.def(
        "find_allclose_tolerance",
        [](const Tensor& observed, const Tensor& expected,
           const std::vector<double>& absoluteCandidates,
           const std::vector<double>& relativeCandidates, const ComparisonOptions& options) {
            return findAllCloseTolerance(observed, expected,
                                         std::span<const double>(absoluteCandidates),
                                         std::span<const double>(relativeCandidates), options);
        },
        "observed"_a, "expected"_a, "absolute_candidates"_a, "relative_candidates"_a, "options"_a);
    module.def(
        "check_unwritten_sentinel",
        [](const Tensor& tensor, SentinelRegion region, size_t maxReportedMismatches,
           const std::optional<nb::bytes>& expectedEncoding) {
            return checkUnwrittenSentinel(
                tensor.type(), tensor.rawEncodedBackingStorage(), 0, tensor.shape().elementCount(),
                region, maxReportedMismatches, sentinelEncoding(expectedEncoding));
        },
        "tensor"_a, "region"_a, "max_reported_mismatches"_a, "expected_encoding"_a = nb::none());
    module.def(
        "check_unused_tensor_storage",
        [](const Tensor& tensor, size_t allocatedElements, SentinelRegion region,
           size_t maxReportedMismatches, const std::optional<nb::bytes>& expectedEncoding) {
            return checkUnusedTensorStorage(tensor, allocatedElements, region,
                                            maxReportedMismatches,
                                            sentinelEncoding(expectedEncoding));
        },
        "tensor"_a, "allocated_elements"_a, "region"_a, "max_reported_mismatches"_a,
        "expected_encoding"_a = nb::none());
}
}  // namespace roc::hostnumerics::python_bindings
