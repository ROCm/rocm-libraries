#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::direct_wgrad
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("wave_c16", cfg.wave_c16);
    f.int_field("wave_k16", cfg.wave_k16);
    f.int_field("waves_c", cfg.waves_c);
    f.int_field("waves_k", cfg.waves_k);
    f.int_field("waves_q", cfg.waves_q, /*default=*/1);
    f.int_field("waves_g", cfg.waves_g, /*default=*/1);
    f.int_field("unfold_n", cfg.unfold_n, /*default=*/1);
    f.int_field("prefetch_rows", cfg.prefetch_rows, /*default=*/2);
    f.int_field("elem_bytes", cfg.elem_bytes, /*default=*/2);
    f.int_field("rows_per_tile", cfg.rows_per_tile, /*default=*/0);
    f.bool_field("no_splits", cfg.no_splits, /*default=*/false);
    f.bool_field("row_segments", cfg.row_segments, /*default=*/false);
    f.bool_field("exchange_hw", cfg.exchange_hw, /*default=*/false);
    f.bool_field("conv3d", cfg.conv3d, /*default=*/false);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::direct_wgrad
