#include "config_matcher.hpp"
#include "config_fields.h"

namespace hipconv::cdna5::depthwise_wgrad_hankel
{

ConfigMatcher::ConfigMatcher(const Config& cfg)
{
    KVDescriptorFields f(*this);
    visit_config_fields(cfg, f);
}

} // namespace hipconv::cdna5::depthwise_wgrad_hankel
