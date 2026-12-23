#pragma once

#include "config_table.h"
#include "kv_descriptor.h"

namespace hipconv::cdna5::depthwise_wgrad_hankel
{
// Visits the descriptor fields of cfg; see config_fields.h.
//
// make_configs varies kh, kw, stride, q_cols, wmmas_per_wave, waves_per_wg and
// n_per_block, so those seven pin exactly one entry. channels_per_wave follows from kh, kw and
// wmmas_per_wave; it is registered to be read rather than to select, a tile
// being easier to recognise by the channels a wave carries than by the two
// numbers behind them.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("stride", cfg.stride);
    f.int_field("q_cols", cfg.q_cols);
    f.int_field("channels_per_wave", cfg.channels_per_wave());
    f.int_field("wmmas_per_wave", cfg.wmmas_per_wave);
    f.int_field("waves_per_wg", cfg.waves_per_wg);
    f.int_field("n_per_block", cfg.n_per_block, /*default=*/1);
    f.int_field("prefetch_depth", cfg.prefetch_depth, /*default=*/4);
    f.int_field("min_rows_per_chunk", cfg.min_rows_per_chunk, /*default=*/4);
    f.direction_field(cfg.direction, Direction::Wgrad);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::depthwise_wgrad_hankel
