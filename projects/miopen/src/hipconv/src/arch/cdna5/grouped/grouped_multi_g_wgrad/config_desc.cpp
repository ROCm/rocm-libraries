#include "config_desc.h"
#include "config_fields.h"

namespace hipconv::cdna5::grouped_multi_g_wgrad
{

hipconv::KVDescriptor config_fields(const Config& cfg)
{
    hipconv::KVDescriptor d;
    KVDescriptorFields f(d);
    visit_config_fields(cfg, f);
    return d;
}

} // namespace hipconv::cdna5::grouped_multi_g_wgrad
