#pragma once

#include "config_table.hpp"
#include "kv_descriptor.h"

namespace hipconv::cdna5::cook_toom_f43
{
// Visits the descriptor fields of cfg; see config_fields.h.
template <class Fields>
constexpr void visit_config_fields(const Config& cfg, Fields& f)
{
    f.int_field("bufs", cfg.bufs, /*default=*/3);
    f.int_field("nest", cfg.nest, /*default=*/0);
}

class ConfigMatcher : public hipconv::KVDescriptor
{
public:
    explicit ConfigMatcher(const Config& cfg);
};
} // namespace hipconv::cdna5::cook_toom_f43
