#pragma once

#include "config.hpp"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"


namespace hipconv::cdna4::direct
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("tile_size_k", cfg.tile_size_k);
    f.int_field("tile_size_c", cfg.tile_size_c);
    f.int_field("tile_size_n", cfg.tile_size_n);
    f.int_field("tile_size_h", cfg.tile_size_h);
    f.int_field("tile_size_w", cfg.tile_size_w);
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.direction_field(cfg.direction, Direction::Fprop);
    f.data_type_field("type", cfg.type, DataType::fp16);
    f.int_field("tiles_j", cfg.tiles_j, /*default=*/2);
    f.int_field("tiles_k", cfg.tiles_k, /*default=*/4);
    f.int_field("wmma_size_j", cfg.wmma_size_j, /*default=*/16);
    f.int_field("wmma_size_k", cfg.wmma_size_k, /*default=*/16);
    f.int_field("wmma_size_c", cfg.wmma_size_c, /*default=*/32);
    f.int_field("k_pad", cfg.k_pad, /*default=*/4);
    f.int_field("k_parts", cfg.k_parts, /*default=*/2);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::direct
