#include "config_desc.h"
#include "config_fields.h"

namespace hipconv::cdna4::depthwise_wgrad_hankel
{

ConfigMatcher::ConfigMatcher(const Config& cfg)
{
    KVDescriptorFields f(*this);
    visit_config_fields(cfg, f);
}

} // namespace hipconv::cdna4::depthwise_wgrad_hankel
