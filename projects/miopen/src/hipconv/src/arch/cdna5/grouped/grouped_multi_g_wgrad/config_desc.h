#pragma once

#include "config.hpp"
#include "kv_descriptor.h"

namespace hipconv::cdna5::grouped_multi_g_wgrad
{
// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("group_size", cfg.group_size);
    f.int_field("waves_per_wg", cfg.waves_per_wg);
    f.bool_field("split_k", cfg.split_k, /*default=*/false);
    f.int_field("prefetch_depth", cfg.prefetch_depth, /*default=*/3);
    f.int_field("kh", cfg.kh, /*default=*/3);
    f.int_field("kw", cfg.kw, /*default=*/3);
    f.direction_field(cfg.direction, Direction::Wgrad);
}

hipconv::KVDescriptor config_fields(const Config& cfg);
} // namespace hipconv::cdna5::grouped_multi_g_wgrad
