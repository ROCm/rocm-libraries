#pragma once

// A family declares its config's descriptor fields once, as
//
//     template <class Fields>
//     constexpr void visit_config_fields(const Config& cfg, Fields& f);
//
// which calls f.int_field, f.bool_field, f.direction_field and f.data_type_field once per field,
// in descriptor order, with the arguments of KVDescriptor's method of the same name.
// KVDescriptorFields registers the fields on a KVDescriptor; perf_model/model_inputs.inc reads
// their values at compile time.

#include "data_type_field.h"
#include "direction_field.h"
#include "kv_descriptor.h"

#include <string_view>

namespace hipconv
{

class KVDescriptorFields
{
public:
    explicit KVDescriptorFields(KVDescriptor& d) : d_(d) {}

    void int_field(std::string_view key, int value) { d_.int_field(key, value); }
    void int_field(std::string_view key, int value, int default_value)
    {
        d_.int_field(key, value, default_value);
    }
    void bool_field(std::string_view key, bool value) { d_.bool_field(key, value); }
    void bool_field(std::string_view key, bool value, bool default_value)
    {
        d_.bool_field(key, value, default_value);
    }
    void direction_field(Direction value) { hipconv::direction_field(d_, value); }
    void direction_field(Direction value, Direction default_value)
    {
        hipconv::direction_field(d_, value, default_value);
    }
    void data_type_field(std::string_view key, DataType value, DataType default_value)
    {
        hipconv::data_type_field(d_, key, value, default_value);
    }

private:
    KVDescriptor& d_;
};

} // namespace hipconv
