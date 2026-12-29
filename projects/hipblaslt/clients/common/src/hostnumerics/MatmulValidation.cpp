// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipblaslt/hostnumerics/MatmulValidation.hpp>
#include <hipblaslt/hostnumerics/norm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace hipblaslt::hostnumerics
{
    using roc::hostnumerics::allCloseComparisonOptions;
    using roc::hostnumerics::compare;
    using roc::hostnumerics::ComparisonOptions;
    using roc::hostnumerics::ComparisonReport;
    using roc::hostnumerics::ComparisonTolerance;
    using roc::hostnumerics::findAllCloseTolerance;

    using roc::hostnumerics::ScalarType;
    using roc::hostnumerics::Tensor;
    using roc::hostnumerics::UlpComparisonMode;

    namespace
    {
        using TensorPair = MatmulValidationCase::TensorPair;
        using Output     = MatmulOutputCheckFailure::Output;
        using Kind       = MatmulOutputCheckFailure::Kind;

        bool worseError(double candidate, double current)
        {
            return (std::isnan(candidate) && !std::isnan(current)) || candidate > current;
        }

        MatmulAllCloseFailure describeAllCloseFailure(const Tensor& expected,
                                                      const Tensor& observed,
                                                      const roc::hostnumerics::Permutation& order)
        {
            const bool complex = roc::hostnumerics::scalarTypeInfo(expected.type()).category
                                 == roc::hostnumerics::ScalarCategory::Complex;
            const size_t          components = complex ? 2 : 1;
            MatmulAllCloseFailure failure;
            failure.comparedCount                = expected.elementCount() * components;
            auto options                         = allCloseComparisonOptions(0.1, 0.1, false);
            options.computeElementwiseStatistics = false;
            options.computeFrobenius             = false;

            // Bound diagnostic storage even when every component of a large output fails.
            constexpr size_t chunkSize = 2048;
            for(size_t first = 0; first < expected.elementCount();)
            {
                const size_t        count = std::min(chunkSize, expected.elementCount() - first);
                std::vector<double> reference(count * components), result(count * components);
                expected.shape().forEachCoordinate(
                    roc::hostnumerics::IndexRange{first, first + count, 1},
                    order,
                    [&](size_t index, std::span<const size_t> coordinates) {
                        const size_t offset = (index - first) * components;
                        if(complex)
                        {
                            const auto want = expected.loadAs<std::complex<double>>(
                                coordinates, hipblaslt::hostnumerics::castConversion);
                            const auto got = observed.loadAs<std::complex<double>>(
                                coordinates, hipblaslt::hostnumerics::castConversion);
                            reference[offset]     = want.real();
                            reference[offset + 1] = want.imag();
                            result[offset]        = got.real();
                            result[offset + 1]    = got.imag();
                        }
                        else
                        {
                            reference[offset] = expected.loadAs<double>(
                                coordinates, hipblaslt::hostnumerics::castConversion);
                            result[offset] = observed.loadAs<double>(
                                coordinates, hipblaslt::hostnumerics::castConversion);
                        }
                    });
                options.maxReportedMismatches = reference.size();
                // The benchmark's relative tolerance is scaled by the GPU result.
                const auto report = compare(Tensor::copyNativeStorage(std::span(reference)),
                                            Tensor::copyNativeStorage(std::span(result)),
                                            options);
                for(const auto& sample : report.reportedMismatches)
                {
                    const double error = std::abs(sample.observed - sample.expected);
                    if(failure.badCount == 0 || worseError(error, failure.error))
                    {
                        const auto coordinates = expected.shape().coordinates(
                            first + sample.index / components, order);
                        failure.row       = coordinates.empty() ? 0 : coordinates[0];
                        failure.column    = coordinates.size() < 2 ? 0 : coordinates[1];
                        failure.batch     = coordinates.size() < 3 ? 0 : coordinates[2];
                        failure.imaginary = sample.index % components != 0;
                        failure.observed  = sample.expected;
                        failure.expected  = sample.observed;
                        failure.error     = error;
                    }
                    ++failure.badCount;
                }
                first += count;
            }
            return failure;
        }

        ComparisonReport compareOutput(const Tensor&            observed,
                                       const Tensor&            expected,
                                       const ComparisonOptions& options)
        {
            return compare(observed,
                           expected,
                           options,
                           roc::hostnumerics::IndexRange::all(observed.elementCount()),
                           roc::hostnumerics::Permutation::reverse(expected.shape().rank()));
        }

        bool passesUnitCheck(const TensorPair&                         tensors,
                             const std::optional<ComparisonTolerance>& tolerance)
        {
            const auto& [expected, observed] = tensors;
            const auto        type           = expected.type();
            ComparisonOptions options;
            if(tolerance)
                options = allCloseComparisonOptions(tolerance->absolute, tolerance->relative, true);
            else if(type == ScalarType::Float32 || type == ScalarType::Float64
                    || type == ScalarType::ComplexFloat32 || type == ScalarType::ComplexFloat64)
            {
                options.allClose            = false;
                options.computeUlp          = true;
                options.ulpType             = type;
                options.maximumUlpTolerance = 4.0;
            }
            options.equalNaNs                    = true;
            options.computeElementwiseStatistics = false;
            options.computeFrobenius             = false;
            options.maxReportedMismatches        = 0;
            return compareOutput(observed, expected, options).passed();
        }

        ComparisonReport measureBatchNorm(const Tensor& observed,
                                          const Tensor& expected,
                                          bool          checkSpecialValues)
        {
            ComparisonOptions options;
            options.allClose                     = false;
            options.equalNaNs                    = true;
            options.computeElementwiseStatistics = false;
            // Ask the norm pass to flag a non-finite input. Only those batches need
            // a second pass to classify the values and recover the finite-part norm.
            options.nonFiniteValuesInvalidateRelativeNorms = checkSpecialValues;
            auto report = compareOutput(observed, expected, options);
            if(!checkSpecialValues || !std::isnan(report.relativeFrobeniusError))
                return report;

            options.nonFiniteValuesInvalidateRelativeNorms = false;
            options.computeElementwiseStatistics           = true;
            return compareOutput(observed, expected, options);
        }

        // A pointer array supplies one matrix per batch. A strided output supplies
        // one rank-three tensor. Both report the sum and enforce the worst batch.
        void validateNorm(std::span<const TensorPair>    outputs,
                          Output                         name,
                          size_t                         gemm,
                          std::optional<double>          limit,
                          const MatmulValidationOptions& options,
                          MatmulValidationSummary&       summary)
        {
            const bool checkSpecialValues = name == Output::D && !options.compareAllClose;
            double     worstError         = 0.0;
            size_t     worstBatch         = 0;
            for(size_t i = 0; i < outputs.size(); ++i)
            {
                const auto& [expected, observed] = outputs[i];
                if(observed.shape() != expected.shape())
                    throw std::runtime_error("HostNumerics tensor comparison shape mismatch.");
                if(expected.elementCount() == 0)
                    continue;
                const bool   batched     = expected.shape().rank() == 3;
                const size_t batches     = batched ? expected.shape()[2] : size_t{1};
                double       outputError = 0.0;
                for(size_t batch = 0; batch < batches; ++batch)
                {
                    const auto report
                        = batched ? measureBatchNorm(observed.select(2, batch),
                                                     expected.select(2, batch),
                                                     checkSpecialValues)
                                  : measureBatchNorm(observed, expected, checkSpecialValues);
                    // Norm-only D accepts matching infinities and rejects even matching
                    // NaNs, independently of whether the norm limit is asserted.
                    if(checkSpecialValues && (report.nonFiniteMismatches || report.matchedNaNs))
                        summary.passed = false;
                    outputError += report.relativeFrobeniusError;
                    const double error = std::abs(report.relativeFrobeniusError);
                    if(worseError(error, worstError))
                    {
                        worstError = error;
                        worstBatch = batched ? batch : i;
                    }
                }
                summary.relativeFrobeniusError += std::abs(outputError);
            }

            if(limit && worstError < *limit)
                return;
            if(options.assertNorm)
                summary.passed = false;
            if(!limit)
                summary.outputCheckFailures.push_back(
                    {.kind = Kind::NormUnavailable, .output = name, .gemm = gemm});
            else
                summary.outputCheckFailures.push_back({.kind   = Kind::Norm,
                                                       .output = name,
                                                       .gemm   = gemm,
                                                       .batch  = worstBatch,
                                                       .error  = worstError,
                                                       .limit  = *limit});
        }

        // Take the componentwise maxima of accepted tolerances. A failed search on
        // any output dominates the aggregate, even when a later output passes.
        size_t searchAllClose(std::span<const TensorPair> outputs,
                              size_t                      gemm,
                              bool                        assertAllClose,
                              MatmulValidationSummary&    summary)
        {
            constexpr std::array<double, 6> candidates{1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
            size_t                          compared = 0;
            bool                            failed   = false;
            for(size_t i = 0; i < outputs.size(); ++i)
            {
                const auto& [expected, observed] = outputs[i];
                if(expected.elementCount() == 0)
                    continue;
                const bool complex = roc::hostnumerics::scalarTypeInfo(expected.type()).category
                                     == roc::hostnumerics::ScalarCategory::Complex;
                compared += expected.elementCount() * (complex ? 2 : 1);
                const auto order = roc::hostnumerics::Permutation::reverse(expected.shape().rank());
                // The benchmark scales its tolerance by the GPU result, component by component.
                const auto tolerance = findAllCloseTolerance(
                    expected,
                    observed,
                    candidates,
                    candidates,
                    ComparisonOptions{},
                    roc::hostnumerics::IndexRange::all(observed.elementCount()),
                    order);
                if(tolerance)
                {
                    summary.absoluteTolerance
                        = std::max(summary.absoluteTolerance, tolerance->absolute);
                    summary.relativeTolerance
                        = std::max(summary.relativeTolerance, tolerance->relative);
                    continue;
                }

                failed       = true;
                auto failure = describeAllCloseFailure(expected, observed, order);
                failure.gemm = gemm;
                if(expected.shape().rank() != 3)
                    failure.batch = i;
                auto&        worst    = summary.allCloseFailure;
                const size_t badCount = failure.badCount + (worst ? worst->badCount : 0);
                if(!worst || worseError(failure.error, worst->error))
                    worst = failure;
                worst->badCount = badCount;
            }
            if(failed)
            {
                if(assertAllClose)
                    summary.passed = false;
                summary.outputCheckFailures.push_back({.kind = Kind::AllClose, .gemm = gemm});
            }
            return compared;
        }
    } // namespace

    MatmulValidationSummary validateMatmulOutputs(const MatmulValidationOptions&        options,
                                                  std::span<const MatmulValidationCase> cases)
    {
        MatmulValidationSummary summary;
        double                  ulpSum             = 0.0;
        size_t                  ulpCount           = 0;
        size_t                  allCloseComponents = 0;
        const auto              gemmLimit          = [&](ScalarType type) {
            return norm_tolerance(
                type, options.computeType, options.inputTypeA, options.inputTypeB);
        };

        for(size_t gemm = 0; gemm < cases.size(); ++gemm)
        {
            const auto& problem = cases[gemm];
            for(const auto& output : problem.outputs)
            {
                if(options.compareAllClose && !passesUnitCheck(output, problem.allCloseTolerance))
                    summary.passed = false;
                if(options.computeUlp)
                {
                    const auto& [expected, observed] = output;
                    ComparisonOptions ulp;
                    ulp.allClose                     = false;
                    ulp.computeElementwiseStatistics = false;
                    ulp.computeFrobenius             = false;
                    ulp.computeUlp                   = true;
                    // --ulp reports the hipBLASLt reference-relative step: the successor of
                    // FP32 1.5 is 0.5 away, against 1 for the encoded distance.
                    ulp.ulpMode                      = UlpComparisonMode::RelativeSpacing;
                    ulp.ulpType                      = expected.type();
                    const auto report                = compareOutput(observed, expected, ulp);
                    summary.maximumUlp = std::max(summary.maximumUlp, report.maximumUlp);
                    ulpSum += report.sumUlp;
                    ulpCount += report.ulpCompared;
                }
            }
            if(options.compareNorm && !problem.outputs.empty())
                validateNorm(problem.outputs,
                             Output::D,
                             gemm,
                             gemmLimit(problem.outputs.front().first.type()),
                             options,
                             summary);
            if(options.searchAllClose)
                allCloseComponents
                    += searchAllClose(problem.outputs, gemm, options.assertAllClose, summary);

            const auto validateSideOutput
                = [&](const std::optional<MatmulValidationCase::SideOutput>& output, Output name) {
                      if(!output)
                          return;
                      if(options.compareAllClose
                         && !passesUnitCheck(output->selected, problem.allCloseTolerance))
                          summary.passed = false;
                      if(options.compareNorm)
                      {
                          const auto type  = output->norm.first.type();
                          const auto limit = output->useComputeNormPolicy ? gemmLimit(type)
                                                                          : norm_tolerance(type);
                          validateNorm(
                              std::span(&output->norm, 1), name, gemm, limit, options, summary);
                      }
                  };
            validateSideOutput(problem.maximum, Output::Maximum);
            validateSideOutput(problem.auxiliary, Output::Auxiliary);
            validateSideOutput(problem.bias, Output::Bias);
        }

        if(summary.allCloseFailure)
        {
            summary.absoluteTolerance              = 1.0;
            summary.relativeTolerance              = 1.0;
            summary.allCloseFailure->comparedCount = allCloseComponents;
        }
        if(ulpCount != 0)
            summary.averageUlp = ulpSum / ulpCount;
        return summary;
    }

    const char* outputName(MatmulOutputCheckFailure::Output output)
    {
        switch(output)
        {
        case MatmulOutputCheckFailure::Output::D:
            return "D";
        case MatmulOutputCheckFailure::Output::Maximum:
            return "amaxD";
        case MatmulOutputCheckFailure::Output::Auxiliary:
            return "E";
        case MatmulOutputCheckFailure::Output::Bias:
            return "the bias gradient";
        }
        return "an unknown output";
    }

    std::string formatAllCloseFailure(const MatmulAllCloseFailure& failure)
    {
        std::ostringstream output;
        output << std::setprecision(9) << failure.badCount << " of " << failure.comparedCount
               << " elements are outside atol 0.1 + rtol 0.1 * |result|; the worst is GEMM "
               << failure.gemm << ", batch " << failure.batch << ", row " << failure.row
               << ", column " << failure.column << (failure.imaginary ? " (imaginary part)" : "")
               << ": result " << failure.observed << ", reference " << failure.expected;
        return output.str();
    }
} // namespace hipblaslt::hostnumerics
