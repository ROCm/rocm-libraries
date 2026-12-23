#pragma once

#include "config.hpp"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::grouped_32c_wgrad_tf32
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("group_size", GROUP_SIZE);
    f.int_field("groups_per_wg", cfg.groups_per_wg);
    f.int_field("wave_q32", cfg.wave_q32, /*default=*/1);
    f.int_field("wave_n", cfg.wave_n, /*default=*/1);
    f.int_field("kh", cfg.kh, /*default=*/3);
    f.int_field("kw", cfg.kw, /*default=*/3);
    f.int_field("stride", cfg.stride, /*default=*/1);
    f.int_field("elem_bytes", 4, /*default=*/2);
}


hipconv::KVDescriptor config_fields(const Config& cfg);

} // namespace hipconv::cdna4::grouped_32c_wgrad_tf32
