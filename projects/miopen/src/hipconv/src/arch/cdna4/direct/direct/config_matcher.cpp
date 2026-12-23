#include "config_matcher.hpp"
#include "config_fields.h"

namespace hipconv::cdna4::direct
{

ConfigMatcher::ConfigMatcher(const Config& cfg)
{
    KVDescriptorFields f(*this);
    visit_config_fields(cfg, f);
}

} // namespace hipconv::cdna4::direct
