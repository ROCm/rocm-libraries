#pragma once

#include "config_table.h"
#include "kv_descriptor.h"

namespace hipconv::cdna5::depthwise_1d_toeplitz
{
// Visits the descriptor fields of cfg; see config_fields.h.
//
// Every knob in Config is registered, so describe() is a unique name for a table entry and
// --config can always pin exactly one.
//
// The fields carry the Config's own encoding, not the layer's: a stride-2 dgrad entry is
// stride=1,dilation=2 here (see the Config comment), so it answers to that rather than to
// stride=2.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("stride", cfg.stride);
    f.int_field("dilation", cfg.dilation, /*default=*/1);
    f.direction_field(cfg.direction);
    f.int_field("waves_per_wg", cfg.waves_per_wg);
    f.bool_field("narrow_c", cfg.narrow_c, /*default=*/false);
    f.int_field("w_fold", cfg.w_fold, /*default=*/1);
    f.int_field("prefetch_depth", cfg.prefetch_depth, /*default=*/3);
    f.int_field("n_fold", cfg.n_fold, /*default=*/8);
    f.int_field("elem_bytes", cfg.elem_bytes, /*default=*/2);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::depthwise_1d_toeplitz
