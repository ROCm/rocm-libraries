// One model's config inputs (config_inputs.h).
//
// perf_model/<arch>_inputs.h includes this file in the namespace of the model's weights, where
// `weights` names that namespace.

static_assert(
    [] {
        for(int f = 0; f <= weights::NUM_FAMILIES; ++f)
            if(weights::FIELD_GROUP_BEGIN[f + 1] - weights::FIELD_GROUP_BEGIN[f] >
               MAX_FIELD_GROUPS)
                return false;
        return true;
    }(),
    "raise MAX_FIELD_GROUPS to the model's most field groups of a family");

namespace detail
{
using namespace ::hipconv::perf_model::detail;

constexpr int family_index(std::string_view family)
{
    for(int f = 0; f < weights::NUM_FAMILIES; ++f)
        if(weights::FAMILIES[f] == family)
            return f;
    return weights::NUM_FAMILIES;
}

// The visitor that visit_config_fields calls to build a ConfigInputs.
class FieldInputs
{
public:
    constexpr explicit FieldInputs(std::string_view family)
        : family_(family)
        , begin_(weights::FIELD_BEGIN[family_index(family)])
        , end_(weights::FIELD_END[family_index(family)])
    {
        in_.family = family_index(family);
        for(int i = begin_; i < end_; ++i)
            in_.fields[i - begin_] = quantize_field(i, 0.0f);
    }

    constexpr void int_field(std::string_view key, int value, int /*default_value*/ = 0)
    {
        set(key, value);
    }
    constexpr void bool_field(std::string_view key, bool value, bool /*default_value*/ = false)
    {
        set(key, value ? 1 : 0);
    }
    template <class... Args>
    constexpr void direction_field(Args...)
    {
    }
    template <class... Args>
    constexpr void data_type_field(Args...)
    {
    }

    constexpr const ConfigInputs& inputs() const { return in_; }

private:
    // FIELD_KEYS[begin_, end_) are "<family>.<key>".
    constexpr void set(std::string_view key, int value)
    {
        for(int i = begin_; i < end_; ++i)
        {
            const std::string_view k = weights::FIELD_KEYS[i];
            if(k.size() == family_.size() + 1 + key.size() && k.substr(family_.size() + 1) == key)
            {
                const float x =
                    value > 1 ? static_cast<float>(log2_at_least_1(value + 1.0)) : value;
                in_.fields[i - begin_] = quantize_field(i, x);
                return;
            }
        }
    }

    static constexpr std::uint8_t quantize_field(int i, float x)
    {
        const weights::Params& P = weights::PARAMS;
        const int k              = weights::NUM_COST + i;
        return quantize((x - P.MEAN[k]) / P.STD[k], P.IN_SCALE[k], P.IN_ZERO[k]);
    }

    std::string_view family_;
    int begin_;
    int end_;
    ConfigInputs in_;
};

// The inputs of config cfg of family `family`.
template <class Config>
constexpr ConfigInputs make_config_inputs(std::string_view family, const Config& cfg)
{
    FieldInputs in(family);
    visit_config_fields(cfg, in);
    return in.inputs();
}

// The inputs of a config of a family without descriptor fields.
constexpr ConfigInputs make_config_inputs(std::string_view family)
{
    return FieldInputs(family).inputs();
}

// The inputs of a config whose kernel has none, or of a family the model was not trained on.
inline constexpr ConfigInputs UNTRAINED_FAMILY{{}, weights::NUM_FAMILIES};

// The inputs of each family that a code below zero stands for, at index -1 - code.
inline constexpr ConfigInputs FIELDLESS_INPUTS[] = {
    make_config_inputs(FIELDLESS_FAMILIES[0]), make_config_inputs(FIELDLESS_FAMILIES[1])};
static_assert(std::size(FIELDLESS_INPUTS) == std::size(FIELDLESS_FAMILIES));
} // namespace detail

// The inputs of config cfg of kernel class Kernel; cfg's kernel-table entry holds their address.
template <class Kernel, auto cfg>
inline constexpr ConfigInputs CONFIG_INPUTS = detail::make_config_inputs(Kernel::FAMILY, cfg);

// The model's inputs of a kernel whose model_inputs() is `in`.
// `in` comes from this model's CONFIG_INPUTS, or holds a code below zero, or is null.
constexpr const ConfigInputs& resolve_inputs(const ConfigInputs* in)
{
    if(in == nullptr)
        return detail::UNTRAINED_FAMILY;
    if(in->family < 0)
        return detail::FIELDLESS_INPUTS[-1 - in->family];
    if(in->family >= weights::NUM_FAMILIES)
        return detail::UNTRAINED_FAMILY;
    return *in;
}
