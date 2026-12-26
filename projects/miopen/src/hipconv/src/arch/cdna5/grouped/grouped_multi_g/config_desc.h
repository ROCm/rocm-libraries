#pragma once

#include "config.hpp"
#include "kv_descriptor.h"

namespace hipconv::cdna5::grouped_multi_g
{
// Visits the descriptor fields of cfg; see config_fields.h.
// A stride-2 dgrad entry is stride=1,dilation=2 here, the Config's encoding, not the layer's.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("group_size", cfg.group_size);
    f.int_field("waves_per_wg", cfg.waves_per_wg);
    f.int_field("stride", cfg.stride, /*default=*/1);
    f.int_field("dilation", cfg.dilation, /*default=*/1);
    f.direction_field(cfg.direction);
    f.int_field("prefetch_depth", cfg.prefetch_depth, /*default=*/2);
    f.int_field("h_split", cfg.h_split, /*default=*/1);
    f.int_field("waves_per_simd", cfg.waves_per_simd, /*default=*/4);
    f.int_field("kh", cfg.kh, /*default=*/3);
    f.int_field("kw", cfg.kw, /*default=*/3);
    f.int_field("tiles", cfg.tiles, /*default=*/1);
    f.bool_field("pertile", cfg.pertile, /*default=*/false);
    f.bool_field("lds_store", cfg.lds_store, /*default=*/false);
}

hipconv::KVDescriptor config_fields(const Config& cfg);
} // namespace hipconv::cdna5::grouped_multi_g
