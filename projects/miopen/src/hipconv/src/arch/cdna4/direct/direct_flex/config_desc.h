#pragma once

#include "config_table.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::direct_flex
{

// Visits the descriptor fields of v; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Variant& v, Fields& f)
{
    f.int_field("x_tile16", v.tile.x_tile16);
    f.int_field("k_tile16", v.tile.k_tile16);
    f.int_field("waves_x", v.tile.waves_x);
    f.int_field("waves_k", v.tile.waves_k);
    f.int_field("csplit", v.tile.csplit, 1);
    f.data_type_field("type", v.type, DataType::fp16);
    f.direction_field(v.direction, Direction::Fprop);
    f.bool_field("narrow_k", v.narrow_k, false);
    f.bool_field("c_tail", v.c_tail, false);
    f.int_field("sweep", v.sweep, 0);
    f.bool_field("one_ftile", v.one_ftile, false);
    f.bool_field("depth", v.depth, false);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Variant& v);
};
} // namespace hipconv::cdna4::direct_flex
