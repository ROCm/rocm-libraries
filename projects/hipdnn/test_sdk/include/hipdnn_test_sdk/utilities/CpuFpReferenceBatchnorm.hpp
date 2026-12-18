// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>
#include <numeric>
#include <type_traits>
#include <vector>

namespace hipdnn_test_sdk::utilities
{

class CpuFpReferenceBatchnorm
{
public:
    // Uses pre-computed invVariance from fwdTraining (epsilon already baked in as 1/sqrt(var+eps)).
    template <class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType,
              class YDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void fwdInference(
        const hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& bias,
        const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& estimatedMean,
        const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& invVariance,
        hipdnn_data_sdk::utilities::TensorBase<YDataType>& y)
    {
        if(x.dims().size() < 2)
        {
            throw std::runtime_error(
                "Batchnorm inference requires at least 2D tensor (batch and channel).");
        }

        const auto batchnormFwdInferenceFunc = [&](const std::vector<int64_t>& indices) {
            const auto cidx = indices[1];
            const auto mean = static_cast<ComputeDataType>(estimatedMean.getHostValue(0, cidx));
            const auto invVarianceValue
                = static_cast<ComputeDataType>(invVariance.getHostValue(0, cidx));

            //There is some extra casting in here to deal with double -> float implicit casts.
            const auto inVal = static_cast<ComputeDataType>(x.getHostValue(indices));
            ComputeDataType elemStd = inVal - mean;
            ComputeDataType inhat = elemStd * invVarianceValue;

            y.setHostValue(static_cast<YDataType>(
                               (static_cast<ComputeDataType>(scale.getHostValue(0, cidx)) * inhat)
                               + static_cast<ComputeDataType>(bias.getHostValue(0, cidx))),
                           indices);
        };

        // Iterate all indices in parallel
        const auto parallelFunc = hipdnn_test_sdk::detail::makeParallelTensorFunctor(
            batchnormFwdInferenceFunc, x.dims());
        parallelFunc(std::thread::hardware_concurrency());

        y.memory().markHostModified(); // Mark y memory as modified on host
    }

    // Uses raw variance from fwdTraining runningVariance. Computes invVariance=1/sqrt(var+eps).
    template <class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType,
              class YDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void fwdInferenceWithVariance(
        const hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& bias,
        const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& estimatedMean,
        const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& variance,
        hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
        double epsilon = hipdnn_data_sdk::utilities::BATCHNORM_DEFAULT_EPSILON)
    {
        if(x.dims().size() < 2)
        {
            throw std::runtime_error(
                "Batchnorm inference with variance requires at least 2D tensor (batch and "
                "channel).");
        }

        auto epsilonCompute = static_cast<ComputeDataType>(epsilon);

        const auto batchnormFwdInferenceWithVarianceFunc =
            [&](const std::vector<int64_t>& indices) {
                const auto cidx = indices[1];
                const auto mean = static_cast<ComputeDataType>(estimatedMean.getHostValue(0, cidx));
                const auto varianceValue
                    = static_cast<ComputeDataType>(variance.getHostValue(0, cidx));

                // Compute inv_variance = 1 / sqrt(variance + epsilon)
                const auto invVarianceValue
                    = static_cast<ComputeDataType>(1.0)
                      / hipdnn_data_sdk::types::sqrt(varianceValue + epsilonCompute);

                //There is some extra casting in here to deal with double -> float implicit casts.
                const auto inVal = static_cast<ComputeDataType>(x.getHostValue(indices));
                ComputeDataType elemStd = inVal - mean;
                ComputeDataType inhat = elemStd * invVarianceValue;

                y.setHostValue(
                    static_cast<YDataType>(
                        (static_cast<ComputeDataType>(scale.getHostValue(0, cidx)) * inhat)
                        + static_cast<ComputeDataType>(bias.getHostValue(0, cidx))),
                    indices);
            };

        // Iterate all indices in parallel
        const auto parallelFunc = hipdnn_test_sdk::detail::makeParallelTensorFunctor(
            batchnormFwdInferenceWithVarianceFunc, x.dims());
        parallelFunc(std::thread::hardware_concurrency());

        y.memory().markHostModified(); // Mark y memory as modified on host
    }

    template <class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType = ScaleBiasDataType,
              class YDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void fwdTraining(
        const hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
        const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& bias,
        hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
        double epsilon,
        double momentum,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* mean = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* invVariance = nullptr,
        const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* prevRunningMean
        = nullptr,
        const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* prevRunningVariance
        = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* nextRunningMean = nullptr,
        hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* nextRunningVariance = nullptr)
    {
        if(x.dims().size() < 2)
        {
            throw std::runtime_error(
                "Batchnorm training requires at least 2D tensor (batch and channel).");
        }

        using AccumType = std::conditional_t<std::is_same_v<ComputeDataType, float>
                                                 || std::is_same_v<ComputeDataType, double>,
                                             double,
                                             ComputeDataType>;

        const int64_t elementsPerChannel = calculateElementsPerChannel(x.dims());

        const auto nhwAccum = static_cast<AccumType>(elementsPerChannel);
        const auto epsilonAccum = static_cast<AccumType>(epsilon);
        const auto momentumAccum = static_cast<AccumType>(momentum);

        // Build dimensions for iteration: [batch, spatial...]
        std::vector<int64_t> batchAndSpatial = {x.dims()[0]};
        batchAndSpatial.insert(batchAndSpatial.end(), x.dims().begin() + 2, x.dims().end());

        const auto batchnormFwdTrainingFunc = [&](const std::vector<int64_t>& indices) {
            auto cidx = indices[0];
            auto welfordMean = static_cast<AccumType>(0.0);
            auto welfordM2 = static_cast<AccumType>(0.0);
            int64_t count = 0;

            // Welford's online algorithm for mean and variance
            hipdnn_data_sdk::utilities::iterateAlongDimensions(
                batchAndSpatial, [&](const std::vector<int64_t>& batchSpatialIndices) {
                    const auto fullIndices = hipdnn_data_sdk::utilities::buildTensorIndices(
                        batchSpatialIndices[0], cidx, batchSpatialIndices, 1);
                    const auto inVal = static_cast<AccumType>(x.getHostValue(fullIndices));
                    ++count;
                    const auto delta = inVal - welfordMean;
                    welfordMean = welfordMean + (delta / static_cast<AccumType>(count));
                    const auto delta2 = inVal - welfordMean;
                    welfordM2 = welfordM2 + (delta * delta2);
                });

            const auto zeroAccum = static_cast<AccumType>(0.0);
            if(welfordM2 < zeroAccum)
            {
                welfordM2 = zeroAccum;
            }

            const auto channelVarianceAccum = welfordM2 / nhwAccum;
            const auto invVarAccum
                = static_cast<AccumType>(1.0)
                  / hipdnn_data_sdk::types::sqrt(channelVarianceAccum + epsilonAccum);

            // Apply normalization with scale and bias
            const auto channelScale = static_cast<ComputeDataType>(scale.getHostValue(0, cidx));
            const auto channelBias = static_cast<ComputeDataType>(bias.getHostValue(0, cidx));
            hipdnn_data_sdk::utilities::iterateAlongDimensions(
                batchAndSpatial, [&](const std::vector<int64_t>& batchSpatialIndices) {
                    const auto fullIndices = hipdnn_data_sdk::utilities::buildTensorIndices(
                        batchSpatialIndices[0], cidx, batchSpatialIndices, 1);
                    const auto xVal = static_cast<AccumType>(x.getHostValue(fullIndices));
                    const auto xHat
                        = static_cast<ComputeDataType>((xVal - welfordMean) * invVarAccum);

                    y.setHostValue(static_cast<YDataType>(channelScale * xHat + channelBias),
                                   fullIndices);
                });

            // Save mean and inverse variance for backward pass if provided
            if(mean != nullptr)
            {
                mean->setHostValue(static_cast<MeanVarianceDataType>(welfordMean), 0, cidx);
            }

            if(invVariance != nullptr)
            {
                invVariance->setHostValue(static_cast<MeanVarianceDataType>(invVarAccum), 0, cidx);
            }

            // Update running statistics if all required tensors are provided
            if(prevRunningMean != nullptr && prevRunningVariance != nullptr
               && nextRunningMean != nullptr && nextRunningVariance != nullptr)
            {
                const auto oneAccum = static_cast<AccumType>(1.0);
                const auto currentMean
                    = static_cast<AccumType>(prevRunningMean->getHostValue(0, cidx));
                const auto newMean = static_cast<MeanVarianceDataType>(
                    (oneAccum - momentumAccum) * currentMean + momentumAccum * welfordMean);
                nextRunningMean->setHostValue(newMean, 0, cidx);

                const auto currentVar
                    = static_cast<AccumType>(prevRunningVariance->getHostValue(0, cidx));
                // Apply Bessel's correction for unbiased variance estimate
                const AccumType adjustedVariance
                    = (elementsPerChannel == 1)
                          ? channelVarianceAccum
                          : (nhwAccum / (nhwAccum - oneAccum)) * channelVarianceAccum;
                const auto newVar = static_cast<MeanVarianceDataType>(
                    (oneAccum - momentumAccum) * currentVar + momentumAccum * adjustedVariance);
                nextRunningVariance->setHostValue(newVar, 0, cidx);
            }
        };

        // Build dimensions for parallel iteration
        const auto nChannels = x.dims().at(1);
        const std::vector<int64_t> parallelDims = {nChannels};

        const auto parallelFunc = hipdnn_test_sdk::detail::makeParallelTensorFunctor(
            batchnormFwdTrainingFunc, parallelDims);
        parallelFunc(std::thread::hardware_concurrency());

        // Mark all modified tensors as host-modified
        y.memory().markHostModified();

        if(mean != nullptr)
        {
            mean->memory().markHostModified();
        }

        if(invVariance != nullptr)
        {
            invVariance->memory().markHostModified();
        }

        if(nextRunningMean != nullptr)
        {
            nextRunningMean->memory().markHostModified();
        }

        if(nextRunningVariance != nullptr)
        {
            nextRunningVariance->memory().markHostModified();
        }
    }

    template <class DyDataType,
              class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType = ScaleBiasDataType,
              class DxDataType = XDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void
        backward(const hipdnn_data_sdk::utilities::TensorBase<DyDataType>& dy,
                 const hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                 const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
                 hipdnn_data_sdk::utilities::TensorBase<DxDataType>& dx,
                 hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& dscale,
                 hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& dbias,
                 const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* mean = nullptr,
                 const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>* invVariance
                 = nullptr,
                 double epsilon = 1e-5)
    {
        if(x.dims().size() < 2)
        {
            throw std::runtime_error(
                "Batchnorm backward requires at least 2D tensor (batch and channel).");
        }

        if((mean == nullptr) != (invVariance == nullptr))
        {
            throw std::runtime_error("Batchnorm backward requires both mean and invVariance to be "
                                     "provided, or neither.");
        }

        using AccumType = std::conditional_t<std::is_same_v<ComputeDataType, float>
                                                 || std::is_same_v<ComputeDataType, double>,
                                             double,
                                             ComputeDataType>;

        const int64_t elementsPerChannel = calculateElementsPerChannel(x.dims());
        const auto nhwAccum = static_cast<AccumType>(elementsPerChannel);
        const auto epsilonAccum = static_cast<AccumType>(epsilon);

        // Include batch dimension with spatial dimensions for iteration
        std::vector<int64_t> batchAndSpatial = {x.dims()[0]}; // batch dimension
        batchAndSpatial.insert(batchAndSpatial.end(), x.dims().begin() + 2, x.dims().end());

        const auto batchnormBwdFunc = [&](const std::vector<int64_t>& indices) {
            auto cidx = indices[0];

            AccumType channelMeanAccum;
            AccumType channelInvVarAccum;

            // Compute mean and invVariance via Welford if either is not provided
            if(mean == nullptr || invVariance == nullptr)
            {
                auto welfordMean = static_cast<AccumType>(0.0);
                auto welfordM2 = static_cast<AccumType>(0.0);
                int64_t count = 0;

                hipdnn_data_sdk::utilities::iterateAlongDimensions(
                    batchAndSpatial, [&](const std::vector<int64_t>& batchSpatialIndices) {
                        const auto fullIndices = hipdnn_data_sdk::utilities::buildTensorIndices(
                            batchSpatialIndices[0], cidx, batchSpatialIndices, 1);
                        const auto inVal = static_cast<AccumType>(x.getHostValue(fullIndices));
                        ++count;
                        const auto delta = inVal - welfordMean;
                        welfordMean = welfordMean + (delta / static_cast<AccumType>(count));
                        const auto delta2 = inVal - welfordMean;
                        welfordM2 = welfordM2 + (delta * delta2);
                    });

                const auto zeroAccum = static_cast<AccumType>(0.0);
                if(welfordM2 < zeroAccum)
                {
                    welfordM2 = zeroAccum;
                }

                channelMeanAccum = welfordMean;
                const auto calculatedVarianceAccum = welfordM2 / nhwAccum;
                const auto denominatorAccum
                    = hipdnn_data_sdk::types::sqrt(calculatedVarianceAccum + epsilonAccum);
                channelInvVarAccum = static_cast<AccumType>(1.0) / denominatorAccum;
            }
            else
            {
                channelMeanAccum = static_cast<AccumType>(mean->getHostValue(0, cidx));
                channelInvVarAccum = static_cast<AccumType>(invVariance->getHostValue(0, cidx));
            }

            const auto channelScale = static_cast<AccumType>(scale.getHostValue(0, cidx));

            // Calculate dot product for (x - mean) * channelInvVarAccum * dy and ∑ dy for this channel
            auto dotProduct = static_cast<AccumType>(0.0);
            auto sumDy = static_cast<AccumType>(0.0);

            hipdnn_data_sdk::utilities::iterateAlongDimensions(
                batchAndSpatial, [&](const std::vector<int64_t>& batchSpatialIndices) {
                    const auto fullIndices = hipdnn_data_sdk::utilities::buildTensorIndices(
                        batchSpatialIndices[0], cidx, batchSpatialIndices, 1);
                    const auto xVal = static_cast<AccumType>(x.getHostValue(fullIndices));
                    const auto dyVal = static_cast<AccumType>(dy.getHostValue(fullIndices));

                    const auto xHat = (xVal - channelMeanAccum) * channelInvVarAccum;
                    // for half no += operator exists
                    dotProduct = dotProduct + (xHat * dyVal);
                    sumDy = sumDy + dyVal;
                });

            // Per channel:
            // - dscale = ∑ (xHat * dy)
            // - dbias = ∑ dy
            // - dx = scale * invVariance * (dy - mean(dy) - xHat * mean(dy * xHat))

            dscale.setHostValue(static_cast<ScaleBiasDataType>(dotProduct), 0, cidx);
            dbias.setHostValue(static_cast<ScaleBiasDataType>(sumDy), 0, cidx);

            const auto meanDy = sumDy / nhwAccum;
            const auto meanDyXhat = dotProduct / nhwAccum;
            const auto scalarCoef = channelScale * channelInvVarAccum;

            hipdnn_data_sdk::utilities::iterateAlongDimensions(
                batchAndSpatial, [&](const std::vector<int64_t>& batchSpatialIndices) {
                    const auto fullIndices = hipdnn_data_sdk::utilities::buildTensorIndices(
                        batchSpatialIndices[0], cidx, batchSpatialIndices, 1);

                    const auto xVal = static_cast<AccumType>(x.getHostValue(fullIndices));
                    const auto dyVal = static_cast<AccumType>(dy.getHostValue(fullIndices));

                    const auto xHat = (xVal - channelMeanAccum) * channelInvVarAccum;
                    const auto dxVal = (dyVal - meanDy - xHat * meanDyXhat) * scalarCoef;

                    dx.setHostValue(static_cast<DxDataType>(dxVal), fullIndices);
                });
        };

        // Build dimensions for parallel iteration - only channels
        const auto nChannels = x.dims().at(1);
        const std::vector<int64_t> parallelDims = {nChannels};

        const auto parallelFunc
            = hipdnn_test_sdk::detail::makeParallelTensorFunctor(batchnormBwdFunc, parallelDims);
        parallelFunc(std::thread::hardware_concurrency());

        dx.memory().markHostModified();
        dscale.memory().markHostModified();
        dbias.memory().markHostModified();
    }

    // Backwards compatible overload for old function signature
    template <class DyDataType,
              class XDataType,
              class ScaleBiasDataType,
              class MeanVarianceDataType = ScaleBiasDataType,
              class DxDataType = XDataType,
              class ComputeDataType = MeanVarianceDataType>
    static void
        backward(const hipdnn_data_sdk::utilities::TensorBase<DyDataType>& dy,
                 const hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                 const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& mean,
                 const hipdnn_data_sdk::utilities::TensorBase<MeanVarianceDataType>& invVariance,
                 const hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& scale,
                 hipdnn_data_sdk::utilities::TensorBase<DxDataType>& dx,
                 hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& dscale,
                 hipdnn_data_sdk::utilities::TensorBase<ScaleBiasDataType>& dbias)
    {
        backward<DyDataType,
                 XDataType,
                 ScaleBiasDataType,
                 MeanVarianceDataType,
                 DxDataType,
                 ComputeDataType>(dy, x, scale, dx, dscale, dbias, &mean, &invVariance);
    }

private:
    static int64_t calculateElementsPerChannel(const std::vector<int64_t>& dims)
    {
        if(dims.size() < 2)
        {
            throw std::runtime_error("Tensor must have at least 2 dimensions (batch and channel).");
        }

        int64_t elementsPerChannel = dims.at(0); // batch dimension
        for(size_t i = 2; i < dims.size(); ++i)
        {
            elementsPerChannel *= dims.at(i);
        }
        return elementsPerChannel;
    }
};

} // namespace hipdnn_test_sdk::utilities
