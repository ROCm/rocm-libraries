// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipblaslt/hostnumerics/Types.hpp>
#include <roc/hostnumerics/arithmetic.hpp>
#include <roc/hostnumerics/axis_reduction.hpp>

namespace hipblaslt::hostnumerics
{
    struct LayerNormResult
    {
        roc::hostnumerics::Tensor output;
        roc::hostnumerics::Tensor mean;
        roc::hostnumerics::Tensor inverseStdDev;
    };

    // The extension normalizes rows of an FP32 matrix. Round the statistics for
    // comparison only after centering: a row's mean can lie between two floats.
    inline LayerNormResult layerNorm(const roc::hostnumerics::Tensor& input,
                                     const roc::hostnumerics::Tensor* gamma,
                                     const roc::hostnumerics::Tensor* beta,
                                     double                           epsilon)
    {
        using namespace roc::hostnumerics;
        const auto wide = [](const Tensor& t) {
            return t.copyConvertedTo(ScalarType::Float64, castConversion);
        };
        const auto narrow = [](const Tensor& t) {
            return t.copyConvertedTo(ScalarType::Float32, castConversion);
        };
        const Tensor x      = wide(input);
        const Tensor mu     = mean(x, 1);
        const Tensor d      = x - mu.expandDims(1);
        const Tensor invStd = 1.0 / sqrt(mean(d * d, 1) + epsilon);
        Tensor       y      = d * invStd.expandDims(1);
        if(gamma)
            y = y * wide(*gamma);
        if(beta)
            y = y + wide(*beta);
        return {narrow(y), narrow(mu), narrow(invStd)};
    }
}
