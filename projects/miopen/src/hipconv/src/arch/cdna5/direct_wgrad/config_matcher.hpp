#pragma once

#include "config.hpp"
#include "kv_descriptor.h"

namespace hipconv::cdna5::direct_wgrad
{
// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("tile_size_c", cfg.tile_size_c);
    f.int_field("tile_size_k", cfg.tile_size_k);

    f.int_field("wmma_size_c", cfg.wmma_size_c, /*default=*/16);
    f.int_field("wmma_size_k", cfg.wmma_size_k, /*default=*/16);
    f.int_field("wmma_size_q", cfg.wmma_size_q, /*default=*/32);
    f.int_field("tiles_c", cfg.tiles_c, /*default=*/2);
    f.int_field("tiles_k", cfg.tiles_k, /*default=*/4);
    f.int_field("tiles_p", cfg.tiles_p, /*default=*/1);
    f.int_field("ring_size_p", cfg.ring_size_p, /*default=*/16);
    f.int_field("chunk_size_p", cfg.chunk_size_p, /*default=*/4);
    f.int_field("elem_bytes", cfg.elem_bytes, /*default=*/2);
    f.int_field("tile_size_r", cfg.tile_size_r, /*default=*/cfg.kh);
    f.int_field("stride_h", cfg.stride_h, /*default=*/1);
    f.int_field("stride_w", cfg.stride_w, /*default=*/1);
    f.int_field("dilation_h", cfg.dilation_h, /*default=*/1);
    f.int_field("dilation_w", cfg.dilation_w, /*default=*/1);
    f.int_field("ring_size_h", cfg.ring_size_h, /*default=*/0);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::direct_wgrad
