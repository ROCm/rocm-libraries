// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <complex>
#include <hipblaslt/hostnumerics/Types.hpp>
#include <optional>
#include <roc/hostnumerics/comparison.hpp>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hipblaslt::hostnumerics
{
    enum class ReferenceProduct
    {
        Zero,
        Final,
        NeedsEpilogue
    };

    ReferenceProduct referenceProduct(size_t               k,
                                      std::complex<double> alpha,
                                      std::complex<double> beta,
                                      bool                 unitOutputScale,
                                      ScalarType           outputType);

    // Peak matrix workspace for one reference batch, including any staging the BLAS
    // backend may need for its operands and output.
    size_t referenceWorkspaceBytes(
        ReferenceProduct product, size_t m, size_t n, size_t k, ScalarType accumulatorType);

    struct MatmulValidationOptions
    {
        bool compareAllClose = false;
        bool compareNorm     = false;
        bool searchAllClose  = false;
        bool computeUlp      = false;
        bool assertNorm      = false;
        // Fail the summary when the all-close search finds no accepted tolerance for an output.
        bool                          assertAllClose = false;
        hipblasComputeType_t          computeType    = HIPBLAS_COMPUTE_32F;
        roc::hostnumerics::ScalarType inputTypeA     = roc::hostnumerics::ScalarType::Float32;
        roc::hostnumerics::ScalarType inputTypeB     = roc::hostnumerics::ScalarType::Float32;
    };

    struct MatmulValidationCase
    {
        using TensorPair = std::pair<roc::hostnumerics::Tensor, roc::hostnumerics::Tensor>;

        std::vector<TensorPair> outputs;
        struct SideOutput
        {
            TensorPair selected;
            TensorPair norm;
            bool       useComputeNormPolicy = false;
        };
        std::optional<SideOutput> maximum;
        std::optional<SideOutput> auxiliary;
        std::optional<SideOutput> bias;
        // The element tolerance of the all-close check. Unset selects the unit
        // check: exact equality, or at most 4 ULP for FP32, FP64 and their
        // complex types.
        std::optional<roc::hostnumerics::ComparisonTolerance> allCloseTolerance;
    };

    struct MatmulAllCloseFailure
    {
        // Complex real and imaginary components are counted separately.
        size_t badCount      = 0;
        size_t comparedCount = 0;
        size_t gemm          = 0;
        size_t batch         = 0;
        size_t row           = 0;
        size_t column        = 0;
        bool   imaginary     = false;
        double observed      = 0.0;
        double expected      = 0.0;
        double error         = 0.0;
    };

    [[nodiscard]] std::string formatAllCloseFailure(const MatmulAllCloseFailure& failure);

    // A failed norm or all-close check of a case's output. These are recorded
    // whether or not assertNorm is set, so a benchmark can count them. All-close
    // failures are recorded only for the primary outputs, D.
    struct MatmulOutputCheckFailure
    {
        enum class Kind
        {
            Norm, // The worst batch reaches the norm limit.
            NormUnavailable, // No norm limit exists for the output type.
            AllClose, // No candidate all-close tolerance accepts the output.
        };
        enum class Output
        {
            D,
            Maximum, // MatmulValidationCase::maximum, amaxD.
            Auxiliary, // MatmulValidationCase::auxiliary, E.
            Bias, // MatmulValidationCase::bias, the bias gradient.
        };
        Kind   kind   = Kind::Norm;
        Output output = Output::D;
        size_t gemm   = 0;
        size_t batch  = 0; // Norm: the worst batch.
        double error  = 0.0; // Norm: that batch's relative Frobenius error.
        double limit  = 0.0; // Norm: the limit for the output's types.
    };

    // The name of output in diagnostics: "D", "amaxD", "E" or "the bias gradient".
    [[nodiscard]] const char* outputName(MatmulOutputCheckFailure::Output output);

    struct MatmulValidationSummary
    {
        bool passed = true;
        // Sum over outputs and batches; the norm limit applies to each batch.
        double                                relativeFrobeniusError = 0.0;
        double                                absoluteTolerance      = 0.0;
        double                                relativeTolerance      = 0.0;
        double                                maximumUlp             = 0.0;
        double                                averageUlp             = 0.0;
        std::optional<MatmulAllCloseFailure>  allCloseFailure;
        std::vector<MatmulOutputCheckFailure> outputCheckFailures;
    };

    [[nodiscard]] MatmulValidationSummary
        validateMatmulOutputs(const MatmulValidationOptions&        options,
                              std::span<const MatmulValidationCase> cases);
} // namespace hipblaslt::hostnumerics
