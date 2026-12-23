#pragma once

#include "config.h"
#include "kv_descriptor.h"

namespace hipconv::cdna4::stem_wgrad
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("kw", cfg.kw);
    f.int_field("stride", cfg.stride);
    f.int_field("kt", cfg.kt);
    f.int_field("c", cfg.c, /*default=*/3);
    f.int_field("tw", cfg.tw, /*default=*/64);
    f.int_field("cs", cfg.cs);
    f.int_field("ts", cfg.ts, /*default=*/1);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::stem_wgrad
