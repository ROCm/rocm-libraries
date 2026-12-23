#pragma once

#include "config.hpp"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::grouped_4c_wgrad_tf32
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("group_size", GROUP_SIZE);
    f.int_field("waves_g", cfg.waves_g);
    f.int_field("waves_q", cfg.waves_q);
    f.int_field("wave_q4", cfg.wave_q4, /*default=*/8);
    f.int_field("kh", cfg.kh, /*default=*/3);
    f.int_field("kw", cfg.kw, /*default=*/3);
    f.int_field("stride", cfg.stride, /*default=*/1);
    f.int_field("elem_bytes", 4, /*default=*/2);
    f.direction_field(cfg.direction, Direction::Wgrad);
}


hipconv::KVDescriptor config_fields(const Config& cfg);

} // namespace hipconv::cdna4::grouped_4c_wgrad_tf32
