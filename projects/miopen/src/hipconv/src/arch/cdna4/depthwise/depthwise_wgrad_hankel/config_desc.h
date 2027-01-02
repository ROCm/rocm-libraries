#pragma once

#include "config_table.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::depthwise_wgrad_hankel
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("q_tiles", cfg.q_tiles);
    f.int_field("rows_per_chunk", cfg.rows_per_chunk);
    f.int_field("stage_depth", cfg.stage_depth, /*default=*/2);
    f.int_field("stride", cfg.stride, /*default=*/1);
    f.int_field("chan_vec", cfg.chan_vec, /*default=*/8);
    f.int_field("elem_bytes", cfg.elem_bytes, /*default=*/2);
    f.direction_field(cfg.direction, Direction::Wgrad);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::depthwise_wgrad_hankel
