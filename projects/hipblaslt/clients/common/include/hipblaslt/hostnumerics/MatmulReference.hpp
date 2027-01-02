// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "hipblaslt_datatype2string.hpp"
#include <hipblaslt/hostnumerics/Types.hpp>
#include <optional>
#include <roc/hostnumerics/epilogue.hpp>
#include <roc/hostnumerics/gemm.hpp>

namespace hipblaslt::hostnumerics
{
    roc::hostnumerics::ActivationFunction referenceActivation(hipblaslt_activation_type activation,
                                                              double                    parameter0,
                                                              double                    parameter1);

    // Matching E4M3 inputs use a single FP32 multiplier on the dot product.
    struct Fp8ProductScales
    {
        Tensor a;
        Tensor b;
    };

    // Scalars shared by all batches. The D scale applies after any activation.
    struct MatmulScalars
    {
        Tensor                          alpha;
        Tensor                          beta;
        std::optional<Tensor>           scaleC;
        std::optional<Tensor>           scaleD;
        std::optional<Fp8ProductScales> productScales;
    };

    struct BiasGradient
    {
        hipblaslt_bias_source source;
        Tensor                output;
    };

    // Product-specific side operands. E is the input to an activation gradient
    // or a forward output. AMAX accumulates across batches, before D scaling.
    struct MatmulEpilogue
    {
        roc::hostnumerics::ActivationFunction activation;
        bool                                  activationGradient = false;
        std::optional<Tensor>                 bias;
        std::optional<Tensor>                 auxiliary;
        std::optional<Tensor>                 auxiliaryScale;
        std::optional<Tensor>                 amax;
        std::optional<BiasGradient>           biasGradient;
    };

    // One logical matrix per input. The optional hipBLASLt epilogue consumes
    // alpha * AB + (beta * scaleC) * C in the coefficient type.
    void referenceMatmulInto(const Tensor&                           a,
                             const Tensor&                           b,
                             const Tensor&                           c,
                             const roc::hostnumerics::MatmulOptions& matmul,
                             const MatmulScalars&                    scalars,
                             Tensor                                  d,
                             const std::optional<MatmulEpilogue>&    epilogue = {});

    // Preflight runs before scales are generated: reserve for a non-unit value
    // if requested. The coefficient type is the type of alpha.
    struct ReferenceStorage
    {
        ScalarType accumulatorType;
        ScalarType outputType;
        bool       scaleD       = false;
        bool       scaleProduct = false;
        bool       epilogue     = false;
        bool       reduceD      = false;
    };

    // Upper bound for live matrix scratch in one reference batch.
    size_t referenceWorkspaceBytes(size_t           m,
                                   size_t           n,
                                   size_t           k,
                                   const Tensor&    alpha,
                                   const Tensor&    beta,
                                   ReferenceStorage storage);
} // namespace hipblaslt::hostnumerics
