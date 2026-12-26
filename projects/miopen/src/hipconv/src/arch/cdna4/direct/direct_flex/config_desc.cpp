#include "config_desc.h"
#include "config_fields.h"

namespace hipconv::cdna4::direct_flex
{

ConfigMatcher::ConfigMatcher(const Variant& v)
{
    KVDescriptorFields f(*this);
    visit_config_fields(v, f);
}

} // namespace hipconv::cdna4::direct_flex
