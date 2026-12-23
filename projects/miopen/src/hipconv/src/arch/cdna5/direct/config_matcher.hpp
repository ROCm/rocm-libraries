#pragma once

#include "config.hpp"
#include "kv_descriptor.h"

#include <limits>


namespace hipconv::cdna5::direct
{
// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("tile_size_k", cfg.tile_size_k);
    f.int_field("tile_size_n", cfg.tile_size_n);
    f.int_field("tile_size_h", cfg.tile_size_h);
    f.int_field("tile_size_w", cfg.tile_size_w);
    // Defaulted, so the 2-byte configs' descriptors are unchanged by tf32's arrival.
    f.int_field("elem_bytes", cfg.elem_bytes, 2);
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("strided", cfg.strided, /*default=*/0);
    f.int_field("box_taps", cfg.box_taps, /*default=*/3);
    f.direction_field(cfg.direction, Direction::Fprop);
    f.int_field("tile_size_c", cfg.tile_size_c, /*default=*/128);
    f.int_field("wmma_size_j", cfg.wmma_size_j, /*default=*/16);
    f.int_field("wmma_size_k", cfg.wmma_size_k, /*default=*/16);
    f.int_field("wmma_size_c", cfg.wmma_size_c, /*default=*/32);
    f.int_field("reg_tiles_c", cfg.reg_tiles_c, /*default=*/2);
    f.int_field("tile_size_c_pad_amount", cfg.tile_size_c_pad_amount, /*default=*/4);
    f.int_field("tile_size_k_pad_amount", cfg.tile_size_k_pad_amount, /*default=*/4);
    f.int_field("tile_size_k_pad_out", cfg.tile_size_k_pad_out, /*default=*/4);
    f.int_field("tiles_j", cfg.tiles_j, /*default=*/4);
    f.int_field("tiles_k", cfg.tiles_k, /*default=*/2);
    f.int_field("max_px", cfg.max_px, /*default=*/std::numeric_limits<int>::max());
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::direct
