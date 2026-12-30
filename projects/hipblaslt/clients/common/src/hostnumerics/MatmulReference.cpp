// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipblaslt/hostnumerics/MatmulReference.hpp>
#include <roc/hostnumerics/backends/blas.hpp>
#include <roc/hostnumerics/reduction.hpp>
#include <roc/hostnumerics/tensor_operations.hpp>

#include <algorithm>
#include <complex>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace hipblaslt::hostnumerics
{
    using namespace roc::hostnumerics;

    ActivationFunction referenceActivation(hipblaslt_activation_type activation,
                                           double                    parameter0,
                                           double                    parameter1)
    {
        switch(activation)
        {
        case hipblaslt_activation_type::gelu:
            return GeluActivation{};
        case hipblaslt_activation_type::relu:
            return ReluActivation{};
        case hipblaslt_activation_type::swish:
            // The historical SWISH_EXT path implements SiLU and ignores the parameter.
            return SiluActivation{};
        case hipblaslt_activation_type::clamp:
            return ClampActivation{parameter0, parameter1};
        case hipblaslt_activation_type::none:
        case hipblaslt_activation_type::sigmoid:
            return IdentityActivation{};
        default:
            throw std::invalid_argument("Invalid hipBLASLt activation type.");
        }
    }

    namespace
    {
        struct ReferenceSteps
        {
            bool multiply;
            bool addC;
            bool direct;
            bool roundBeforeEpilogue;
        };

        ReferenceSteps referenceSteps(size_t           k,
                                      const Tensor&    alpha,
                                      const Tensor&    beta,
                                      ReferenceStorage storage)
        {
            const auto a        = alpha.item<std::complex<double>>(castConversion);
            const bool addC     = beta.item<std::complex<double>>(castConversion) != 0.0;
            const bool multiply = k != 0 && a != 0.0;
            // A plain product can go straight to D or the epilogue input.
            // Int8 D needs saturating conversion, not a wrapping store.
            const bool direct = multiply && a == 1.0 && !storage.scaleProduct && !addC
                                && (storage.epilogue
                                    || (!storage.scaleD && storage.outputType != ScalarType::Int8));
            // Only elide a proven identity boundary. Half and integer
            // coefficients in particular use a wider host accumulator.
            const bool round = storage.epilogue && !direct
                               && !(storage.accumulatorType == ScalarType::Float32
                                    && alpha.type() == ScalarType::Float32);
            return {multiply, addC, direct, round};
        }

        size_t totalBytes(std::initializer_list<size_t> sizes)
        {
            size_t total = 0;
            for(const auto size : sizes)
            {
                if(size > std::numeric_limits<size_t>::max() - total)
                    throw std::overflow_error("hipBLASLt reference workspace size overflow.");
                total += size;
            }
            return total;
        }
    } // namespace

    size_t referenceWorkspaceBytes(size_t           m,
                                   size_t           n,
                                   size_t           k,
                                   const Tensor&    alpha,
                                   const Tensor&    beta,
                                   ReferenceStorage storage)
    {
        if(m == 0 || n == 0)
            return 0;
        const auto steps = referenceSteps(k, alpha, beta, storage);
        const auto bytes = [](ScalarType type, size_t rows, size_t columns) {
            return storageBytesForLayout(type,
                                         Layout::contiguousFirstDimensionFastest({rows, columns}));
        };
        const auto   accumulator  = storage.accumulatorType;
        const size_t matrix       = bytes(accumulator, m, n);
        const size_t intermediate = storage.epilogue ? bytes(alpha.type(), m, n) : 0;
        // BLAS staging, narrowing, and D-gradient capture occur at distinct times.
        const size_t product = steps.direct ? intermediate : matrix;
        const size_t multiplying
            = steps.multiply
                  ? totalBytes(
                        {bytes(accumulator, m, k), bytes(accumulator, k, n), matrix, product})
                  : 0;
        const size_t rounding = steps.roundBeforeEpilogue ? totalBytes({matrix, intermediate}) : 0;
        const size_t finalInput = steps.roundBeforeEpilogue ? intermediate : product;
        const size_t raw        = storage.reduceD ? intermediate : 0;
        return std::max({multiplying, rounding, totalBytes({finalInput, raw})});
    }

    void referenceMatmulInto(const Tensor&                        a,
                             const Tensor&                        b,
                             const Tensor&                        c,
                             const MatmulOptions&                 matmul,
                             const MatmulScalars&                 scalars,
                             Tensor                               d,
                             const std::optional<MatmulEpilogue>& epilogue)
    {
        const auto accumulator = matmul.accumulatorType;
        const auto steps       = referenceSteps(
            a.shape().extent(1),
            scalars.alpha,
            scalars.beta,
            {.accumulatorType = accumulator,
                   .outputType      = d.type(),
                   .scaleD
                   = scalars.scaleD && scalars.scaleD->item<std::complex<double>>(castConversion) != 1.0,
                   .scaleProduct = scalars.productScales.has_value(),
                   .epilogue     = epilogue.has_value()});
        const auto productInto = [&](Tensor destination) {
            matmulIntoWithBlasBackend(a,
                                      b,
                                      destination,
                                      matmul,
                                      IndexRange::all(destination.elementCount()),
                                      LastDimensionFastest{});
        };
        if(steps.direct && !epilogue)
        {
            productInto(d);
            return;
        }

        // Only the final writes need the user's leading dimension and batch stride.
        const auto layout  = Layout::contiguousFirstDimensionFastest(d.shape());
        const auto compute = epilogue ? scalars.alpha.type() : accumulator;
        const auto type    = steps.direct ? compute : accumulator;
        Tensor     product
            = steps.multiply ? Tensor::allocateUninitialized(type, layout) : Tensor(type, layout);
        if(steps.multiply)
            productInto(product);

        EpilogueOptions options(type);
        if(!steps.direct)
        {
            if(steps.multiply)
            {
                options.inputScale = scalars.alpha;
                if(scalars.productScales)
                {
                    // Scaling the operands first can move an FP8 result across a
                    // rounding midpoint. Match the kernel's FP32 multiplication order.
                    const auto& scales = *scalars.productScales;
                    options.inputScale = Tensor(scalars.alpha.item<float>(castConversion)
                                                * scales.a.item<float>(castConversion)
                                                * scales.b.item<float>(castConversion));
                }
            }
            if(steps.addC)
            {
                options.addend = c;
                // Preserve the accumulator-typed multiplication by 1 + 0i
                // even when no C scale was requested.
                const auto scaleC = scalars.scaleC ? *scalars.scaleC
                                                   : Tensor::scalar(accumulator, 1, castConversion);
                options.addendScale
                    = multiply(scalars.beta, scaleC, accumulator, accumulator, std::nullopt);
            }
        }
        if(steps.roundBeforeEpilogue)
        {
            auto rounded = Tensor::allocateUninitialized(compute, layout);
            referenceEpilogueInto(product, {.output = rounded}, options);
            product = std::move(rounded);
            options = EpilogueOptions(compute);
        }

        EpilogueOutputs outputs{.output = d};
        if(scalars.scaleD)
            options.outputScale = *scalars.scaleD;
        if(d.type() == ScalarType::Int8)
            options.outputConversion = OutputConversion::SaturatingInt8;
        if(epilogue)
        {
            options.activation = epilogue->activation;
            options.bias       = epilogue->bias;
            if(epilogue->activationGradient)
            {
                options.activationApplication = ActivationApplication::Gradient;
                options.auxiliaryInput        = epilogue->auxiliary;
            }
            else
                outputs.auxiliaryOutput = epilogue->auxiliary;
            if(epilogue->auxiliaryScale)
                options.auxiliaryScale = *epilogue->auxiliaryScale;
            outputs.amax           = epilogue->amax;
            options.accumulateAmax = outputs.amax.has_value();
            if(epilogue->biasGradient && epilogue->biasGradient->source == hipblaslt_bias_source::d)
                outputs.rawOutput = Tensor::allocateUninitialized(compute, layout);
        }
        referenceEpilogueInto(product, outputs, options);
        if(!epilogue || !epilogue->biasGradient)
            return;

        const auto& gradient = *epilogue->biasGradient;
        switch(gradient.source)
        {
        case hipblaslt_bias_source::a:
            referenceSumInto(a, gradient.output, {1}, ScalarType::Float32);
            break;
        case hipblaslt_bias_source::b:
            referenceSumInto(b, gradient.output, {0}, ScalarType::Float32);
            break;
        case hipblaslt_bias_source::d:
            referenceSumInto(*outputs.rawOutput, gradient.output, {1}, ScalarType::Float32);
            break;
        }
    }
} // namespace hipblaslt::hostnumerics
