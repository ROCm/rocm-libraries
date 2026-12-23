#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"


namespace hipconv::cdna4::direct_l1
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("waves_k", cfg.waves_k);
    f.int_field("wave_k16", cfg.wave_k16);
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("kd", cfg.kd, /*default=*/1);
    f.direction_field(cfg.direction);
    f.int_field("unfold_n", cfg.unfold_n, /*default=*/1);
    f.bool_field("k_divisible", cfg.k_divisible, /*default=*/true);
    f.bool_field("single_c", cfg.single_c, /*default=*/false);
    f.bool_field("large_tensor", cfg.large_tensor, /*default=*/false);
    f.int_field("elem_bytes", cfg.elem_bytes, /*default=*/2);
    f.int_field("wave_q16", cfg.wave_q16, /*default=*/1);
    f.int_field("wave_p", cfg.wave_p, /*default=*/8);
    f.int_field("waves_p", cfg.waves_p, /*default=*/2);
    f.int_field("waves_q", cfg.waves_q, /*default=*/2);
    f.bool_field("split_k", cfg.split_k, /*default=*/false);
    f.bool_field("unfold_chunks", cfg.unfold_chunks, /*default=*/false);
    f.bool_field("c64_step", cfg.c64_step, /*default=*/false);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::direct_l1
