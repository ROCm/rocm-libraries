#pragma once

#include "config_table.hpp"
#include "kv_descriptor.h"

namespace hipconv::cdna5::stream_pointwise
{
// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("c_g", cfg.c_g);
    f.int_field("k_g", cfg.k_g);
    f.direction_field(cfg.direction);
    f.int_field("prefetch_depth", cfg.prefetch_depth);
    f.int_field("stage_depth", cfg.stage_depth);
    f.int_field("wave_x16", cfg.wave_x16, 1);
    f.int_field("store_row", cfg.store_row, 0);
    f.int_field("c_tile", cfg.c_tile, 0);
    f.bool_field("k_blocked", cfg.k_blocked, false);
    f.bool_field("red_padded", cfg.red_padded, false);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::stream_pointwise
