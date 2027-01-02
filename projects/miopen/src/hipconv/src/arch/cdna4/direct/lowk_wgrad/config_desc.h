#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::lowk_wgrad
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("k", cfg.k);
    f.int_field("nb", cfg.nb);
    f.int_field("nw", cfg.nw, /*default=*/2);
    f.int_field("np", cfg.np, /*default=*/2);
    f.int_field("xdg", cfg.xdg, /*default=*/3);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::lowk_wgrad
