#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::direct_flex_wgrad
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("taps", cfg.taps);
    f.int_field("stages", cfg.stages, /*default=*/3);
    f.bool_field("no_splits", cfg.no_splits, /*default=*/true);
    f.bool_field("rebase", cfg.rebase, /*default=*/false);
    f.bool_field("depth", cfg.depth, /*default=*/false);
    f.int_field("rows", cfg.rows, /*default=*/1);
    f.int_field("tile_c", cfg.tile_c, /*default=*/128);
    f.int_field("tile_k", cfg.tile_k, /*default=*/128);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::direct_flex_wgrad
