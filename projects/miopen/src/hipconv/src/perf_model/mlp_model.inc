// One model's network and predictions (mlp.h).
//
// mlp.h includes this file in the namespace of each model's weights, after
// perf_model/<arch>_inputs.h, which defines `weights` there.

static_assert(weights::NUM_COST == std::size(COST_FEATURES),
              "re-export the weights after changing the cost features");
static_assert(weights::NUM_LAYER == std::size(LAYER_FEATURES),
              "re-export the weights after changing the layer features");

namespace detail
{
// Configs evaluated together: BATCH × HIDDEN int32 accumulators, independent chains.
using Acc = std::array<std::array<std::int32_t, weights::HIDDEN>, BATCH>;
// A layer's uint8 inputs for BATCH configs, padded with zeros to whole groups of 4.
template <int N>
using Bytes = std::array<std::array<std::uint8_t, (N + 3) / 4 * 4>, BATCH>;

// The whole parameter block, so it arrives while the caller does other work.
inline void prefetch_weights()
{
    const char* p = reinterpret_cast<const char*>(&weights::PARAMS);
    for(std::size_t b = 0; b < sizeof(weights::PARAMS); b += 64)
        __builtin_prefetch(p + b);
}

namespace portable
{
#define HIPCONV_PERF_MODEL_VNNI 0
#include "perf_model/mlp_network.inc"
#undef HIPCONV_PERF_MODEL_VNNI
} // namespace portable

#if HIPCONV_PERF_MODEL_BUILD_VNNI
// The same code compiled for AVX-512 VNNI, whatever the build's -march.
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma"))), \
                             apply_to = function)
namespace vnni
{
#define HIPCONV_PERF_MODEL_VNNI 1
#include "perf_model/mlp_network.inc"
#undef HIPCONV_PERF_MODEL_VNNI
} // namespace vnni
#pragma clang attribute pop
#endif

inline std::array<std::int32_t, weights::HIDDEN>
layer_term(const std::array<std::uint8_t, weights::LAYER_GROUPS * 4>& xl, bool with_vnni)
{
#if HIPCONV_PERF_MODEL_BUILD_VNNI
    if(with_vnni)
        return vnni::layer_term(xl);
#endif
    return portable::layer_term(xl);
}

inline void evaluate(const Bytes<weights::NUM_COST>& xc,
                     const ConfigInputs* const* in,
                     const std::array<std::int32_t, weights::HIDDEN>& layer,
                     float* out,
                     bool with_vnni)
{
#if HIPCONV_PERF_MODEL_BUILD_VNNI
    if(with_vnni)
        return vnni::evaluate(xc, in, layer, out);
#endif
    portable::evaluate(xc, in, layer, out);
}
} // namespace detail

// Whether the model was trained on k's family.
inline bool is_trained(const ConvKernel* k)
{
    return resolve_inputs(k->model_inputs()).family < weights::NUM_FAMILIES;
}

// The model's prediction of log(time in µs) of each of the n configs on layer par.
//
// `costs`, if not null, holds the n configs' launch costs in place of get_launch_cost's, so that
// perf_model_test can evaluate the inputs recorded by `train.py --export-check`.
inline void predict_layer(const Device& dev,
                          const ConvParams& par,
                          const ConvKernel* const* configs,
                          std::size_t n,
                          float* out,
                          Network network,
                          const LaunchCost* costs)
{
    using namespace weights;
    using detail::BATCH;
    const bool with_vnni   = network != Network::Portable && detail::use_vnni();
    const Params& P        = PARAMS;
    const LayerFeatures l  = layer_features(par);
    const double min_flops = minimal_flops(par);
    const double comp      = compulsory_bytes(par);

    std::array<std::uint8_t, LAYER_GROUPS * 4> xl{};
    for(int j = 0; j < NUM_LAYER; ++j)
    {
        const int k = NUM_COST + NUM_FIELDS + j;
        xl[j]       = detail::quantize(
            (static_cast<float>(l[j]) - P.MEAN[k]) / P.STD[k], P.IN_SCALE[k], P.IN_ZERO[k]);
    }
    const std::array<std::int32_t, HIDDEN> layer = detail::layer_term(xl, with_vnni);

    for(std::size_t c0 = 0; c0 < n; c0 += BATCH)
    {
        const int m = static_cast<int>(std::min<std::size_t>(BATCH, n - c0));
        detail::Bytes<NUM_COST> xc{};
        const ConfigInputs* in[BATCH];
        for(int t = 0; t < m; ++t)
        {
            ConvKernel* k         = const_cast<ConvKernel*>(configs[c0 + t]);
            const LaunchCost cost = costs ? costs[c0 + t] : k->get_launch_cost(dev, par);
            in[t]                 = &resolve_inputs(k->model_inputs());
            const CostFeatures c =
                cost_features(dev, cost, min_flops, comp, par.input_type == DataType::tf32);
            for(int i = 0; i < NUM_COST; ++i)
                xc[t][i] = detail::quantize(
                    (static_cast<float>(c[i]) - P.MEAN[i]) / P.STD[i], P.IN_SCALE[i], P.IN_ZERO[i]);
        }
        // A partial batch repeats its first config.
        for(int t = m; t < BATCH; ++t)
        {
            in[t] = in[0];
            xc[t] = xc[0];
        }
        float y[BATCH];
        detail::evaluate(xc, in, layer, y, with_vnni);
        std::copy(y, y + m, out + c0);
    }
}
