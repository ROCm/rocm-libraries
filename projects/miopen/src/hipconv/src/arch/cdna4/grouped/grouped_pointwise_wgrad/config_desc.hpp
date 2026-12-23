#pragma once

#include "config.hpp"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::grouped_pointwise_wgrad
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("group_size", cfg.group_size);
    f.int_field("wgs_per_cu", cfg.wgs_per_cu, /*default=*/1);
    f.int_field("unroll", cfg.unroll, /*default=*/4);
}


hipconv::KVDescriptor config_fields(const Config& cfg);

} // namespace hipconv::cdna4::grouped_pointwise_wgrad
