#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::stem_dgrad
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("stride", cfg.stride);
    f.int_field("kbw", cfg.kbw);
    f.int_field("wk", cfg.wk, /*default=*/1);
    f.int_field("mb", cfg.mb, /*default=*/1);
    f.int_field("r", cfg.r, /*default=*/2);
    f.int_field("dg", cfg.dg, /*default=*/2);
    f.int_field("occ", cfg.occ, /*default=*/1);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::stem_dgrad
