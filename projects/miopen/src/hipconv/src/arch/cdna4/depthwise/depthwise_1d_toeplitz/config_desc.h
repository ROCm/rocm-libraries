#pragma once

#include "kv_descriptor.h"
#include "config_table.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::depthwise_1d_toeplitz
{

// Visits the descriptor fields of cfg; see config_fields.h.
// A stride-2 dgrad entry is stride=1,dilation=2 here, the Config's encoding, not the layer's.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("stride", cfg.stride);
    f.int_field("dilation", cfg.dilation, /*default=*/1);
    f.direction_field(cfg.direction);
    f.int_field("waves_per_wg", cfg.waves_per_wg);
    f.int_field("group_size", cfg.group_size, /*default=*/8);
    f.bool_field("narrow_c", cfg.narrow_c, /*default=*/false);
    f.int_field("w_fold", cfg.w_fold, /*default=*/1);
    f.int_field("lds_buffers", cfg.lds_buffers, /*default=*/3);
    f.int_field("n_fold", cfg.n_fold, /*default=*/8);
    f.int_field("elem_bytes", cfg.elem_bytes, /*default=*/2);
    f.int_field("kd", cfg.kd, /*default=*/1);
}

hipconv::KVDescriptor config_fields(const Config& cfg);
} // namespace hipconv::cdna4::depthwise_1d_toeplitz
