#pragma once

#include "conv_kernel.h"
#include "hipconv/conv_params.hpp"
#include "hipconv/device.hpp"

#include <vector>

namespace hipconv
{

// Set the predicted time of each of a layer's valid configs: the prediction of the performance
// model of the device's architecture, PREDICTED_TIME_UNAVAILABLE where it has none or for a family
// the model was not trained on.
HIPCONV_INTERNAL_API void
predict_configs(const Device& dev, const ConvParams& par, std::vector<ScoredKernel>& scored);

// The predicted time of config `kernel` on layer `par`, as predict_configs sets it.
HIPCONV_INTERNAL_API float
predicted_time(ConvKernel* kernel, const Device& dev, const ConvParams& par);

} // namespace hipconv
