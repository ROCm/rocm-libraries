#include "config_desc.hpp"
#include "config_fields.h"

namespace hipconv::cdna4::grouped_pointwise_wgrad
{

hipconv::KVDescriptor config_fields(const Config& cfg)
{
    KVDescriptor d;
    KVDescriptorFields f(d);
    visit_config_fields(cfg, f);
    return d;
}

} // namespace hipconv::cdna4::grouped_pointwise_wgrad
