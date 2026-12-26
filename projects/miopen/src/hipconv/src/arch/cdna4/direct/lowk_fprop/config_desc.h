#pragma once

#include "config.h"
#include "kv_descriptor.h"
#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::lowk_fprop
{

// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("kh", cfg.kh);
    f.int_field("sh", cfg.sh);
    f.bool_field("pack", cfg.pack, false);
    f.int_field("qt", cfg.qt);
    f.int_field("ni", cfg.ni);
    f.int_field("nw", cfg.nw);
    f.int_field("nks", cfg.nks);
    f.int_field("dg", cfg.dg);
    f.int_field("nslot", cfg.nslot);
}

// A descriptor for the kernel's configuration class.
class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna4::lowk_fprop
