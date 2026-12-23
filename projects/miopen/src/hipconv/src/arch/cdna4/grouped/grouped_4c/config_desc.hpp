#pragma once

#include "config.hpp"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::grouped_4c
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("group_size", GROUP_SIZE);
    f.int_field("waves_c64", cfg.waves_c64);
    f.int_field("waves_q4", cfg.waves_q4);
    f.int_field("stride", cfg.stride, /*default=*/1);
    f.int_field("dilation", cfg.dilation, /*default=*/1);
    f.direction_field(cfg.direction);
    f.int_field("kh", cfg.kh, /*default=*/3);
    f.int_field("kw", cfg.kw, /*default=*/3);
    f.int_field("kd", cfg.kd, /*default=*/1);
    f.int_field("n_fold", cfg.n_fold, /*default=*/8);
    f.bool_field("per_row", cfg.per_row, /*default=*/false);
}


hipconv::KVDescriptor config_fields(const Config& cfg);

} // namespace hipconv::cdna4::grouped_4c
