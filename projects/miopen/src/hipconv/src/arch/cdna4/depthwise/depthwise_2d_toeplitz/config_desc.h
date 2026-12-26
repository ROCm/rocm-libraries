#pragma once

#include "kv_descriptor.h"
#include "config_table.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::depthwise_2d_toeplitz
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("stride", cfg.stride);
    f.direction_field(cfg.direction);
    f.int_field("waves_per_wg", cfg.waves_per_wg);
    f.int_field("subgroups", cfg.subgroups, /*default=*/2);
    f.bool_field("dense", cfg.dense, /*default=*/false);
    f.int_field("tpr", cfg.tpr, /*default=*/16);
}

hipconv::KVDescriptor config_fields(const Config& cfg);
} // namespace hipconv::cdna4::depthwise_2d_toeplitz
