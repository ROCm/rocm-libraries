#pragma once

#include "config_table.hpp"
#include "kv_descriptor.h"

namespace hipconv::cdna5::stream_pointwise_wgrad
{
// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("c_tile", cfg.c_tile);
    f.int_field("k_tile", cfg.k_tile);
    f.int_field("waves_c", cfg.waves_c);
    f.int_field("waves_k", cfg.waves_k);
    f.int_field("x_tile", cfg.x_tile);
    f.int_field("prefetch_depth", cfg.prefetch_depth);
    f.bool_field("diag", cfg.diag, false);
    f.int_field("pack", cfg.pack, 1);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::stream_pointwise_wgrad
