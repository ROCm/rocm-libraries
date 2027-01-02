#pragma once

// Evaluation of the performance model, the int8 MLP of tools/perf_model/train.py --quant int8.
//
// The inputs follow train.py's order: cost features, the config's descriptor fields, layer
// features, each normalized by the mean and standard deviation of its training rows, then quantized
// to uint8. With train.py --field-norm family, a descriptor field's training rows are those of its
// own kernel family. tools/perf_model/int8.py's int8_predict computes the same in NumPy.
//
// gfx950 and gfx1250 each have a model with weights of its own; predict_layer evaluates the
// device's.

#include "arch_rates.h"
#include "conv_kernel.h"
#include "hipconv/hipconv.hpp"
#include "perf_model/features.h"
#include "perf_model/gfx1250_inputs.h"
#include "perf_model/gfx950_inputs.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string_view>

// 1 where mlp.h compiles mlp_network.inc a second time as AVX-512 VNNI code, which use_vnni()
// selects on a CPU that supports it.
// Clang only, for `#pragma clang attribute`; GCC would need `#pragma GCC target`.
#if defined(__x86_64__) && defined(__clang__)
#define HIPCONV_PERF_MODEL_BUILD_VNNI 1
#include <immintrin.h>
#else
#define HIPCONV_PERF_MODEL_BUILD_VNNI 0
#endif

namespace hipconv::perf_model
{

namespace detail
{
// Configs evaluated together, as independent chains.
inline constexpr int BATCH = 4;

inline float activation(float v)
{
    return std::max(v, 0.0f);
}

// Whether this CPU runs the vnni namespace's code.
inline bool use_vnni()
{
#if HIPCONV_PERF_MODEL_BUILD_VNNI
    static const bool vnni =
        __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw");
    return vnni;
#else
    return false;
#endif
}
} // namespace detail

// Which compilation of mlp_network.inc predict_layer runs. Fastest and Vnni both run the
// portable code where use_vnni() is false.
enum class Network
{
    Fastest,
    Portable,
    Vnni,
};

} // namespace hipconv::perf_model

namespace hipconv::perf_model::gfx950
{
#include "perf_model/mlp_model.inc"
} // namespace hipconv::perf_model::gfx950

namespace hipconv::perf_model::gfx1250
{
#include "perf_model/mlp_model.inc"
} // namespace hipconv::perf_model::gfx1250

namespace hipconv::perf_model
{

enum class Model
{
    None,
    Gfx950,
    Gfx1250,
};

// The model of dev's architecture; None where it has none.
inline Model model_of(const Device& dev)
{
    if(dev.arch != nullptr && dev.arch->name == std::string_view("gfx950"))
        return Model::Gfx950;
    if(is_gfx1250(dev))
        return Model::Gfx1250;
    return Model::None;
}

// Whether the model of dev's architecture was trained on k's family; false where it has no model.
inline bool is_trained(const Device& dev, const ConvKernel* k)
{
    switch(model_of(dev))
    {
    case Model::Gfx950:
        return gfx950::is_trained(k);
    case Model::Gfx1250:
        return gfx1250::is_trained(k);
    case Model::None:
        break;
    }
    return false;
}

// The prediction of log(time in µs) of each of the n configs on layer par by the model of dev's
// architecture. Call only where model_of(dev) is not Model::None; without a model the
// predictions are NaN, which no sort orders.
//
// `costs`, if not null, holds the n configs' launch costs in place of get_launch_cost's, so that
// perf_model_test can evaluate the inputs recorded by `train.py --export-check`.
inline void predict_layer(const Device& dev,
                          const ConvParams& par,
                          const ConvKernel* const* configs,
                          std::size_t n,
                          float* out,
                          Network network         = Network::Fastest,
                          const LaunchCost* costs = nullptr)
{
    switch(model_of(dev))
    {
    case Model::Gfx950:
        return gfx950::predict_layer(dev, par, configs, n, out, network, costs);
    case Model::Gfx1250:
        return gfx1250::predict_layer(dev, par, configs, n, out, network, costs);
    case Model::None:
        break;
    }
    assert(!"predict_layer needs an architecture with a model");
    std::fill(out, out + n, NAN);
}

// The prediction of log(time in µs) of config k on layer par.
inline float predict_log_time_us(const Device& dev, const ConvParams& par, ConvKernel* k)
{
    const ConvKernel* const configs[] = {k};
    float y;
    predict_layer(dev, par, configs, 1, &y);
    return y;
}

} // namespace hipconv::perf_model
