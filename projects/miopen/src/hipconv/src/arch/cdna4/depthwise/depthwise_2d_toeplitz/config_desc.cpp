#include "config_desc.h"
#include "config_fields.h"

namespace hipconv::cdna4::depthwise_2d_toeplitz
{

hipconv::KVDescriptor config_fields(const Config& cfg)
{
    KVDescriptor d;
    KVDescriptorFields f(d);
    visit_config_fields(cfg, f);
    return d;
}

} // namespace hipconv::cdna4::depthwise_2d_toeplitz
