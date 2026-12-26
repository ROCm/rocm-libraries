#pragma once

// Performance model inputs for one config on one layer: the layer's parameters and its LaunchCost.
//
// tools/perf_model trains on the values `launch_costs --features` writes, so training and ranking
// use identical inputs.

#include "arch/cdna4/mfma_flops.h"
#include "arch_rates.h"
#include "conv_kernel.h"
#include "hipconv/conv_params.hpp"
#include "hipconv/device.hpp"
#include "layer_work.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace hipconv::perf_model
{

namespace detail
{
inline double log2p(double x)
{
    return std::log2(std::max(x, 1.0));
}
inline double ln1p(double x)
{
    return std::log1p(std::max(x, 0.0));
}

// Storage type of a tensor: tf32 is stored as fp32.
inline DataType storage(DataType t)
{
    return t == DataType::tf32 ? DataType::fp32 : t;
}

// Storage type for the f_* features: dW's in wgrad, the filter's otherwise.
inline DataType filter_storage(const ConvParams& par)
{
    return storage(par.direction == Direction::Wgrad ? par.weight_grad_type : par.weight_type);
}

// Sums over a launch's passes, a pointer to the main pass (the pass with the most MFMA FLOPs), and
// the logs of the layer's minimal FLOPs, compulsory bytes and minimal MFMA cycles.
struct CostTotals
{
    double cu_count  = 0;
    double wave_size = 0;
    int passes       = 0;
    // Points to a zero PassCost when the launch has no pass.
    const PassCost* main = nullptr;
    double flops = 0, cycles = 0, reads = 0, writes = 0, atomics = 0;
    double aux_flops = 0, aux_read = 0, aux_write = 0, aux_atomic = 0, aux_grid = 0;
    double log_min_flops = 0, log_comp = 0, log_min_cycles = 0;

    bool grid_known() const { return main->grid > 0; }
    bool occupancy_known() const { return grid_known() && main->waves_per_simd > 0; }
    double cu_fraction() const
    {
        return grid_known()
                   ? std::min(std::min<double>(main->grid, double(main->tasks)) / cu_count, 1.0)
                   : 0.0;
    }
    // Main pass: tasks / (ceil(tasks / grid) × grid).
    double main_fill() const
    {
        if(main->grid == 0 || main->tasks == 0)
            return 0.0;
        const double rounds = std::ceil(double(main->tasks) / main->grid);
        return double(main->tasks) / (rounds * main->grid);
    }
    // Main pass: tasks / concurrent workgroup slots.
    double rounds() const
    {
        if(!occupancy_known())
            return 0;
        constexpr double SIMDS_PER_CU = 4;
        const double slots =
            cu_count * SIMDS_PER_CU * main->waves_per_simd / std::max(main->block / wave_size, 1.0);
        return double(main->tasks) / slots;
    }
};

template <class In>
struct Feature
{
    std::string_view name;
    double (*value)(const In&);
};
} // namespace detail

using LayerFeature = detail::Feature<ConvParams>;
using CostFeature  = detail::Feature<detail::CostTotals>;

// The order matches tools/perf_model/data.py.
inline constexpr LayerFeature LAYER_FEATURES[] = {
    {"log2_n", [](const auto& p) { return detail::log2p(p.n); }},
    {"log2_h", [](const auto& p) { return detail::log2p(p.h); }},
    {"log2_w", [](const auto& p) { return detail::log2p(p.w); }},
    {"log2_d", [](const auto& p) { return detail::log2p(p.d); }},
    {"log2_cg", [](const auto& p) { return detail::log2p(p.channels_per_group()); }},
    {"log2_kg", [](const auto& p) { return detail::log2p(p.filters_per_group()); }},
    {"log2_g", [](const auto& p) { return detail::log2p(p.groups); }},
    {"log2_p", [](const auto& p) { return detail::log2p(p.p); }},
    {"log2_q", [](const auto& p) { return detail::log2p(p.q); }},
    {"log2_e", [](const auto& p) { return detail::log2p(p.e); }},
    {"kh", [](const auto& p) { return double(p.kh); }},
    {"kw", [](const auto& p) { return double(p.kw); }},
    {"kd", [](const auto& p) { return double(p.kd); }},
    {"stride_h", [](const auto& p) { return double(p.stride_h); }},
    {"stride_w", [](const auto& p) { return double(p.stride_w); }},
    {"stride_d", [](const auto& p) { return double(p.stride_d); }},
    {"dilation_h", [](const auto& p) { return double(p.dilation_h); }},
    {"dilation_w", [](const auto& p) { return double(p.dilation_w); }},
    {"dilation_d", [](const auto& p) { return double(p.dilation_d); }},
    {"pad_h", [](const auto& p) { return double(p.pad_h); }},
    {"pad_w", [](const auto& p) { return double(p.pad_w); }},
    {"pad_d", [](const auto& p) { return double(p.pad_d); }},
    {"cg_div8", [](const auto& p) { return double(p.channels_per_group() % 8 == 0); }},
    {"cg_div16", [](const auto& p) { return double(p.channels_per_group() % 16 == 0); }},
    {"cg_div64", [](const auto& p) { return double(p.channels_per_group() % 64 == 0); }},
    {"kg_div8", [](const auto& p) { return double(p.filters_per_group() % 8 == 0); }},
    {"kg_div16", [](const auto& p) { return double(p.filters_per_group() % 16 == 0); }},
    {"kg_div64", [](const auto& p) { return double(p.filters_per_group() % 64 == 0); }},
    {"dir_fprop", [](const auto& p) { return double(p.direction == Direction::Fprop); }},
    {"dir_dgrad", [](const auto& p) { return double(p.direction == Direction::Dgrad); }},
    {"dir_wgrad", [](const auto& p) { return double(p.direction == Direction::Wgrad); }},
    {"x_fp16",
     [](const auto& p) { return double(detail::storage(p.input_type) == DataType::fp16); }},
    {"x_bf16",
     [](const auto& p) { return double(detail::storage(p.input_type) == DataType::bf16); }},
    {"x_fp32",
     [](const auto& p) { return double(detail::storage(p.input_type) == DataType::fp32); }},
    {"f_fp16", [](const auto& p) { return double(detail::filter_storage(p) == DataType::fp16); }},
    {"f_bf16", [](const auto& p) { return double(detail::filter_storage(p) == DataType::bf16); }},
    {"f_fp32", [](const auto& p) { return double(detail::filter_storage(p) == DataType::fp32); }},
    {"y_fp16",
     [](const auto& p) { return double(detail::storage(p.output_type) == DataType::fp16); }},
    {"y_bf16",
     [](const auto& p) { return double(detail::storage(p.output_type) == DataType::bf16); }},
    {"y_fp32",
     [](const auto& p) { return double(detail::storage(p.output_type) == DataType::fp32); }},
    {"min_fp16", [](const auto& p) { return double(p.input_type == DataType::fp16); }},
    {"min_bf16", [](const auto& p) { return double(p.input_type == DataType::bf16); }},
    {"min_tf32", [](const auto& p) { return double(p.input_type == DataType::tf32); }},
};

// The order matches tools/perf_model/data.py.
inline constexpr CostFeature COST_FEATURES[] = {
    {"log_min_flops", [](const auto& t) { return t.log_min_flops; }},
    {"log_compulsory_bytes", [](const auto& t) { return t.log_comp; }},
    {"cu_fraction", [](const auto& t) { return t.cu_fraction(); }},
    {"waves_per_simd",
     [](const auto& t) { return t.occupancy_known() ? double(t.main->waves_per_simd) : 0.0; }},
    {"rounds", [](const auto& t) { return t.rounds(); }},
    {"rounds_frac", [](const auto& t) { return t.rounds() - std::floor(t.rounds()); }},
    {"passes", [](const auto& t) { return double(t.passes); }},
    {"grid_unknown", [](const auto& t) { return double(!t.grid_known()); }},
    {"occupancy_unknown", [](const auto& t) { return double(!t.occupancy_known()); }},
    {"main_log_matrix", [](const auto& t) { return detail::ln1p(t.main->matrix_flops); }},
    {"main_log_other", [](const auto& t) { return detail::ln1p(t.main->other_flops); }},
    {"main_log_read", [](const auto& t) { return detail::ln1p(t.main->bytes_read); }},
    {"main_log_write", [](const auto& t) { return detail::ln1p(t.main->bytes_written); }},
    {"main_log_atomic", [](const auto& t) { return detail::ln1p(t.main->atomic_bytes); }},
    {"main_log_tasks", [](const auto& t) { return detail::ln1p(double(t.main->tasks)); }},
    {"main_log_grid", [](const auto& t) { return detail::ln1p(t.main->grid); }},
    {"main_fill", [](const auto& t) { return t.main_fill(); }},
    {"aux_log_flops", [](const auto& t) { return detail::ln1p(t.aux_flops); }},
    {"aux_log_read", [](const auto& t) { return detail::ln1p(t.aux_read); }},
    {"aux_log_write", [](const auto& t) { return detail::ln1p(t.aux_write); }},
    {"aux_log_atomic", [](const auto& t) { return detail::ln1p(t.aux_atomic); }},
    {"aux_log_grid", [](const auto& t) { return detail::ln1p(t.aux_grid); }},
    {"log_flops_ratio",
     [](const auto& t) { return std::log(std::max(t.flops, 1.0)) - t.log_min_flops; }},
    // 0 for a launch without MFMA, whose overcompute is undefined.
    {"log_matrix_overcompute",
     [](const auto& t) { return t.cycles > 0 ? std::log(t.cycles) - t.log_min_cycles : 0.0; }},
    {"log_read_ratio", [](const auto& t) { return detail::ln1p(t.reads) - t.log_comp; }},
    {"log_write_ratio", [](const auto& t) { return detail::ln1p(t.writes) - t.log_comp; }},
    // log1p of the ratio, so that a launch without atomics gives 0.
    {"log_atomic_ratio",
     [](const auto& t) { return detail::ln1p(t.atomics * std::exp(-t.log_comp)); }},
};

using LayerFeatures = std::array<double, std::size(LAYER_FEATURES)>;
using CostFeatures  = std::array<double, std::size(COST_FEATURES)>;

inline LayerFeatures layer_features(const ConvParams& par)
{
    LayerFeatures f;
    for(std::size_t i = 0; i < f.size(); ++i)
        f[i] = LAYER_FEATURES[i].value(par);
    return f;
}

// The index of the main pass of `cost`: the first of the passes with the most MFMA FLOPs; -1 for a
// launch with no pass.
inline int main_pass(const LaunchCost& cost)
{
    int main = cost.passes > 0 ? 0 : -1;
    for(int p = 1; p < cost.passes; ++p)
        if(cost.pass[p].matrix_flops > cost.pass[main].matrix_flops)
            main = p;
    return main;
}

// `tf32` marks a layer whose products take three bf16 MFMAs each, which triples its minimal
// MFMA cycles.
inline CostFeatures
cost_features(const Device& dev, const LaunchCost& cost, double min_flops, double comp, bool tf32)
{
    static constexpr PassCost NO_PASS{};
    detail::CostTotals t;
    t.cu_count     = dev.cu_count;
    t.wave_size    = wave_size(dev);
    t.passes       = cost.passes;
    const int main = main_pass(cost);
    t.main         = main < 0 ? &NO_PASS : &cost.pass[main];
    for(int p = 0; p < cost.passes; ++p)
    {
        const PassCost& c = cost.pass[p];
        t.flops += c.matrix_flops + c.other_flops;
        t.cycles += c.matrix_cycles;
        t.reads += c.bytes_read;
        t.writes += c.bytes_written;
        t.atomics += c.atomic_bytes;
    }
    for(int p = 0; p < cost.passes; ++p)
    {
        const PassCost& c = cost.pass[p];
        if(&c == t.main)
            continue;
        t.aux_flops += c.matrix_flops + c.other_flops;
        t.aux_read += c.bytes_read;
        t.aux_write += c.bytes_written;
        t.aux_atomic += c.atomic_bytes;
        t.aux_grid += c.grid;
    }
    t.log_min_flops = std::log(std::max(min_flops, 1.0));
    t.log_comp      = std::log(std::max(comp, 1.0));
    // The cycles the minimal FLOPs take at the dense 16-bit rate.
    const double min_cycles =
        cdna4::mfmas_per_product(tf32) * min_flops * dense_16bit_cycles_per_flop(dev);
    t.log_min_cycles = std::log(std::max(min_cycles, 1.0));

    CostFeatures f;
    for(std::size_t i = 0; i < f.size(); ++i)
        f[i] = COST_FEATURES[i].value(t);
    return f;
}

inline CostFeatures cost_features(const Device& dev, const ConvParams& par, const LaunchCost& cost)
{
    return cost_features(
        dev, cost, minimal_flops(par), compulsory_bytes(par), par.input_type == DataType::tf32);
}

} // namespace hipconv::perf_model
