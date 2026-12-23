#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "stem_config_fields.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna5::stem
{

// perf_model/model_inputs.inc calls it unqualified, which finds it here by Config's namespace.
using hipconv::stem::visit_config_fields;

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::stem
