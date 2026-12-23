#pragma once

// The gfx950 model's config inputs (config_inputs.h).

#include "perf_model/config_inputs.h"
#include "perf_model/gfx950_weights.h"

#include <iterator>
#include <string_view>

namespace hipconv::perf_model::gfx950
{
namespace weights = gfx950;
#include "perf_model/model_inputs.inc"
} // namespace hipconv::perf_model::gfx950
