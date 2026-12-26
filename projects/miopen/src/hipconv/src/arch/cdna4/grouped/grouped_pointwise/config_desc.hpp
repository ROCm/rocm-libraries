#pragma once

#include "config.hpp"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::grouped_pointwise
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("group_size", cfg.group_size);
    f.direction_field(cfg.direction);
    f.int_field("pixels_per_lane", cfg.pixels_per_lane, /*default=*/1);
}


hipconv::KVDescriptor config_fields(const Config& cfg);

} // namespace hipconv::cdna4::grouped_pointwise
