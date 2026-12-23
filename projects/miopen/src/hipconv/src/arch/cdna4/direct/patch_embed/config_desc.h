#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::patch_embed
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("m_tile16", cfg.m_tile16);
    f.int_field("n_tile16", cfg.n_tile16);
    f.int_field("k_chunk", cfg.k_chunk);
    f.int_field("waves_m", cfg.waves_m);
    f.int_field("waves_n", cfg.waves_n);
    f.bool_field("row_pad", cfg.row_pad, /*default=*/false);
    f.int_field("elem_bytes", cfg.elem_bytes, /*default=*/2);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::patch_embed
