#pragma once

// The gfx1250 model's config inputs (config_inputs.h).

#include "perf_model/config_inputs.h"
#include "perf_model/gfx1250_weights.h"

#include <iterator>
#include <string_view>

namespace hipconv::perf_model::gfx1250
{
namespace weights = gfx1250;
#include "perf_model/model_inputs.inc"
} // namespace hipconv::perf_model::gfx1250
