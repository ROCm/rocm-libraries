// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Leveled coarse-to-fine GEMM estimation. A cheap context-free pass scores every
// config, the best ones are kept, and only those pay for the context build and
// the full analytical latency.

#include "origami/leveled.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>

#include "origami/gemm.hpp"
#include "origami/heuristics.hpp"
#include "origami/logger.hpp"
#include "origami/math.hpp"

#if defined(__clang__) || defined(__GNUC__)
  #define ORIGAMI_FORCE_INLINE [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
  #define ORIGAMI_FORCE_INLINE __forceinline
#else
  #define ORIGAMI_FORCE_INLINE inline
#endif

#if defined(__x86_64__) && defined(__linux__) && defined(__has_attribute)
  #if __has_attribute(target_clones)
    #define ORIGAMI_MULTIVERSION __attribute__((target_clones("avx512f", "avx2", "default")))
  #endif
#endif
#ifndef ORIGAMI_MULTIVERSION
  #define ORIGAMI_MULTIVERSION
#endif

namespace origami {
namespace gemm {

namespace {

// Sort key of a candidate config: the bits of its proxy cost in the high half, its index in the
// low half. Proxy costs are non-negative, so their bit patterns order like the values and
// ordering the keys is ordering by (proxy cost, index). A NaN or negative cost sorts last.
std::uint64_t make_key(float cost, std::uint32_t index) {
  std::uint32_t bits;
  std::memcpy(&bits, &cost, sizeof(bits));
  return (static_cast<std::uint64_t>(bits) << 32) | index;
}
std::uint32_t key_bits(std::uint64_t key) { return static_cast<std::uint32_t>(key >> 32); }
float key_cost(std::uint64_t key) {
  const std::uint32_t bits = key_bits(key);
  float cost;
  std::memcpy(&cost, &bits, sizeof(cost));
  return cost;
}
std::uint32_t key_index(std::uint64_t key) { return static_cast<std::uint32_t>(key); }

// MI-latency memo keyed by packed (mi.m, mi.n, mi.k). One call fixes the arch and
// mi_dtype, and a config list has only a few distinct MIs, so a linear scan is enough.
struct mi_latency_cache {
  std::vector<std::pair<std::uint64_t, std::size_t>> entries;
  std::size_t get(const hardware_t& hardware, const dim3_t& mi, data_type_t mi_dtype) {
    const std::uint64_t key = static_cast<std::uint64_t>(mi.m) |
                              (static_cast<std::uint64_t>(mi.n) << 21) |
                              (static_cast<std::uint64_t>(mi.k) << 42);
    for (const auto& e : entries)
      if (e.first == key) return e.second;
    const std::size_t v = hardware.get_mi_latency(mi.m, mi.n, mi.k, mi_dtype);
    entries.emplace_back(key, v);
    return v;
  }
};

// Split-K-prone test: a reference tiling of kRefTile x kRefTile output tiles underfills the CU
// budget, and K has at least kMinKIters iterations of a kRefDepth-deep k-tile. The stream-K grid
// selection (grid_k_split_aware) starts splitting K at 16 iterations of a config's own MT_K.
// These shapes keep a larger floor.
bool split_k_prone(const problem_t& problem, const hardware_t& hardware, std::size_t n_cu) {
  // gfx1250 has as many CUs as a 256-wide tiling has tiles, and its largest tiles (512) leave
  // most CUs idle, so those shapes split K as well.
  const std::size_t kRefTile = hardware.is_cdna5() ? 512 : 256;
  constexpr std::size_t kRefDepth  = 16;
  constexpr std::size_t kMinKIters = 16;
  const std::size_t ref_tiles = math::safe_ceil_div(problem.size.m, kRefTile) *
                                math::safe_ceil_div(problem.size.n, kRefTile) * problem.batch;
  return ref_tiles < n_cu && problem.size.k / kRefDepth >= kMinKIters;
}

void log_leveled_rejection(bool enabled, const config_t& config, int level, const char* reason) {
  if (!enabled) return;
  OLOG_DEBUG("  [leveled] Config MT=(" << config.mt.m << "," << config.mt.n << "," << config.mt.k
                                       << ") MI=(" << config.mi.m << "," << config.mi.n << ","
                                       << config.mi.k << ") REJECTED at level " << level << ": "
                                       << reason);
}

// Tensile params of a config, or the defaults when it has none (as in the full model).
const tensile_params_t& proxy_tparams(const config_t& config) {
  static const tensile_params_t kDefaultTensile{};
  return config.has_tensile_params() ? config.tensile() : kDefaultTensile;
}

// Fraction of a tile's store bytes on the epilogue critical path, as in compute_epilogue_latency():
// the waves of the M x N wave group issue their stores on different SIMDs, so the critical path is
// max(one wave's bytes * rounds of waves, total bytes / SIMDs used) = total * max(ceil(W/par)/W, 1/par)
// for W equal waves and par = min(W, SIMDs per CU).
float epilogue_store_factor(const tensile_params_t& tp, const hardware_t& hardware) {
  const double W   = static_cast<double>(std::max(tp.wave_group_m, 1)) *
                     static_cast<double>(std::max(tp.wave_group_n, 1));
  const double par = std::min(W, static_cast<double>(hardware.simds_per_cu()));
  return static_cast<float>(std::max(std::ceil(W / par) / W, 1.0 / par));
}

// Configs scored per call of the proxy kernel. The input table (row::count rows of
// kProxyBlock floats) lives on the stack; longer lists are scored block by block.
constexpr std::size_t kProxyBlock = 256;

// Rows of the per-config input table of the proxy kernel (struct of arrays, one float
// row of `stride` entries each).
namespace row {
enum : std::size_t {
  mt_m,  // macro tile
  mt_n,
  mt_k,
  mi_m,  // matrix instruction
  mi_n,
  mi_k,
  mi_latency,  // latency of one matrix instruction
  occupancy,   // CU occupancy
  waves,       // waves per workgroup (wave group M x N x LocalSplitU)
  pgr,         // PrefetchGlobalRead
  efficiency,  // main-loop efficiency of hand-optimized kernels (1 otherwise)
  // Stream-K / split-K launch of the full model. Only filled for split-K-prone shapes.
  timesteps,
  active_cus,
  split,       // splitting factor
  wgs_per_cu,  // ceil(workgroups / active CUs)
  parallel,    // 1 for the parallel (PostGSU) reduction
  epi_factor,  // fraction of the tile's store bytes on the epilogue critical path
  olds,        // 1 for a single LDS buffer (OneLDSBuffer)
  wg_m,        // waves along M of the wave group
  wg_n,        // waves along N of the wave group
  nt_a,        // 1 if A is loaded non-temporally (bypasses L2)
  nt_b,        // 1 if B is loaded non-temporally
  store_rate,  // gfx1250: store rate of one workgroup (B/clk), 0 elsewhere
  edge_coef,   // gfx1250: clk per element of the M-edge tile's guarded stores
  edge_n_coef, // gfx1250: clk per element of the N-edge tile's stores (full-width path)
  tdm,         // gfx1250: 1 if A/B move by tensor DMA
  gl2,         // gfx1250: PrefetchGL2 (tiles the GL2 prefetch runs ahead)
  count
};
}  // namespace row

// Level-1 context-free proxy, in cycles: the full model's tile latency (compute_tile_latency)
// computed without a context, times the number of output-tile waves, plus the quick epilogue.
//
//   score = timesteps * (prologue + mainloop + epilogue [+ gfx1250 per-tile fixed cost])
//           [+ PostGSU reduction kernel] + per-kernel fixed cost
//
// The per-kernel fixed cost is the launch overhead; on gfx1250 it is the fitted launch cost plus
// terms that grow with the tile size and the occupancy.
//
// For split-K-prone shapes the stream-K / split-K launch (grid, splitting factor, timesteps,
// reduction) comes from compute_launch_parameters(), which needs no context; other shapes use
// the data-parallel launch, which avoids its cost. K-iterations per workgroup are divided
// by the splitting factor, and the epilogue stores f32 partials and pays the in-kernel
// K-split reduction, as in the full model.
//
// It keeps the full model's structure per tile: floor(K/MT_K) K-iterations of which the last
// PGR are compute-only (drain and terminal iterations), the partial K tail, the PGR stall,
// the per-iteration loop overhead, the DepthU, M-edge and batched-fill waste, and the exposed
// LDS write of single-buffered kernels. Compute is scaled by the
// same SIMD occupancy (waves of a WG x resident WGs) and by the compute tile penalty, which
// charges M/N edge waste beyond whole MFMAs. Memory is the A/B bytes of the active part of
// one tile per K-iteration at L2 bandwidth with every CU loading, plus the L2 misses of the
// temporal operands at MALL (or DRAM) bandwidth, from an L2 hit rate that assumes the best
// workgroup mapping. Non-temporal operands bypass L2 and are charged at DRAM bandwidth.
//
// Hand-optimized kernels scale the K-loop terms by their main-loop efficiency, as the full model
// does. Terms that need the context stay out: the exact cache hit rates and the workgroup
// mapping, and, except on gfx1250, edge-tile epilogues (gfx1250 prices the M-edge and N-edge
// tile stores).
//
// The Cdna5 instantiation follows the gfx1250 model instead: tensor-DMA and per-lane load
// latencies, soft maxima of compute with the L2 and DRAM read times, the BF16 WMMA rate, the
// device store ceiling, and the fixed per-tile and per-kernel costs. It has no DepthU, M-edge or
// batched-fill waste and no cross-workgroup overlap factor, as in the full model.
//
// The config is valid (config_t::is_valid(), checked by the level-0 filter) and the problem
// sizes are non-zero (leveled_estimation_applies()), so no divisor below can be zero.
//
// The proxy is evaluated in single precision for all configs at once. All of it, including the
// integer grid, tile and iteration counts, is branch-free float arithmetic over the rows of
// the table `in` (row::count rows of `stride` floats, `n` valid), so the compiler vectorizes
// the loop. Branches of the scalar formulation are selects, and select lanes that are not
// taken still compute finite values (denominators are kept non-zero). Data-parallel shapes
// derive their launch in the loop; split-K-prone shapes read it from the table.
template <bool LaunchAware, bool Cdna5> ORIGAMI_FORCE_INLINE
void proxy_score(const problem_t& problem,
                 const hardware_t& hardware,
                 std::size_t n_cu_count,
                 const float* __restrict in,
                 std::size_t stride,
                 std::size_t n,
                 float* __restrict out) {
  using hd = heuristic_defaults_t;
  const auto c = [](double x) { return static_cast<float>(x); };

  // Loop-invariant constants of the problem and the hardware. Sizes and byte sizes are small
  // integers or powers of two, so the conversions to float are exact below 2^24.
  const float M = static_cast<float>(problem.size.m), N = static_cast<float>(problem.size.n),
              K = static_cast<float>(problem.size.k), batch = static_cast<float>(problem.batch);
  const float n_cu    = static_cast<float>(n_cu_count);
  const float volume  = M * N * K;  // the useful work
  const float a_bytes = c(data_type_to_bytes(problem.a_dtype));
  const float b_bytes = c(data_type_to_bytes(problem.b_dtype));
  const float d_bytes = c(data_type_to_bytes(problem.d_dtype));
  const float simds_per_cu = static_cast<float>(hardware.simds_per_cu());
  const float hw_cus       = static_cast<float>(hardware.N_CU);
  // L2 bandwidth term: bytes * hw_cus / mem1_ratio (0 without an L2 bandwidth ratio).
  const float mem_scale =
      (hardware.mem1_perf_ratio > 0.0) ? c(hardware.N_CU / hardware.mem1_perf_ratio) : 0.0f;
  const float mem3 = c(hardware.mem3_perf_ratio);
  // Bandwidth ratio of the level that serves L2 misses: MALL if present, else DRAM.
  const float miss_ratio = hardware.has_MALL() ? c(hardware.mem2_perf_ratio) : mem3;
  const float num_xcd    = static_cast<float>(std::max<std::size_t>(hardware.NUM_XCD, 1));
  const float bw0 = c(std::get<0>(hardware.mem_bw_per_wg_coefficients));
  const float bw1 = c(std::get<1>(hardware.mem_bw_per_wg_coefficients));
  const float bw2 = c(std::get<2>(hardware.mem_bw_per_wg_coefficients));
  const float tiny = std::numeric_limits<float>::min();

  // The PostGSU reduction kernel: its grid depends on the output size only, so all that
  // varies per config is the splitting factor sf. Its cost is pg_const + sf * pg_per_sf.
  float pg_per_sf = 0.0f, pg_const = 0.0f;
  if constexpr (LaunchAware) {
    const double d_b            = data_type_to_bytes(problem.d_dtype);
    const std::size_t VW        = std::max<std::size_t>(1, static_cast<std::size_t>(4.0 / d_b));
    const std::size_t out_elems = problem.size.m * problem.size.n * problem.batch;
    const std::size_t total_wgs = math::safe_ceil_div(out_elems, hd::POSTGSU_THREADS_PER_WG * VW);
    const std::size_t act       = std::min(total_wgs, n_cu_count);
    const double pg_bw =
        std::max(hardware.mem2_perf_ratio * compute_mem_bw_from_occupancy(hardware, act), 1e-12);
    const double pg_elems_ts  = static_cast<double>(act) * hd::POSTGSU_THREADS_PER_WG * VW;
    const double pg_timesteps = static_cast<double>(math::safe_ceil_div(total_wgs, n_cu_count));
    pg_per_sf = c(pg_elems_ts * hd::POSTGSU_COMPUTE_BYTES / pg_bw * pg_timesteps);
    pg_const  = c(hd::POSTGSU_KERNEL_LAUNCH_OVERHEAD + pg_elems_ts * d_b / pg_bw * pg_timesteps);
  }

  const float target_wg_slots   = c(hd::TARGET_WG_SLOTS_PER_CU);
  const float loop_overhead     = c(hd::K_ITER_LOOP_OVERHEAD);
  const float oversize_weight   = c(hd::OVERSIZE_WASTE_WEIGHT);
  const float tail_waste        = c(hd::TAIL_WASTE_PENALTY);
  const float m_edge_penalty    = c(hd::M_EDGE_PENALTY);
  const float fill_target       = c(hd::BATCHED_FILL_ITER_TARGET);
  const float fill_penalty      = c(hd::BATCHED_FILL_PENALTY);
  const float epi_occ_sat       = c(hd::EPILOGUE_OCC_SATURATION);
  const float workspace_bytes   = c(hd::EPILOGUE_WORKSPACE_BYTES_PER_ELEM);
  const float reduce_fixed      = c(hd::EPILOGUE_SALU_OVERHEAD + 2.0 * hd::L_BARRIER + hd::EPILOGUE_L_SMEM);
  const float lds_xfer          = c(hd::LDS_XFER_BYTES);
  const float l_barrier         = c(hd::L_BARRIER);
  const float launch_overhead   = c(hd::KERNEL_LAUNCH_OVERHEAD);
  const float amp_split         = c(hd::L2_AMP_CEILING_K_SPLIT);
  const float amp_batched       = c(hd::L2_AMP_CEILING_BATCHED);

  const float* __restrict mt_m_a = in + row::mt_m * stride;
  const float* __restrict mt_n_a = in + row::mt_n * stride;
  const float* __restrict mt_k_a = in + row::mt_k * stride;
  const float* __restrict mi_m_a = in + row::mi_m * stride;
  const float* __restrict mi_n_a = in + row::mi_n * stride;
  const float* __restrict mi_k_a = in + row::mi_k * stride;
  const float* __restrict lmi_a  = in + row::mi_latency * stride;
  const float* __restrict occ_a  = in + row::occupancy * stride;
  const float* __restrict wav_a  = in + row::waves * stride;
  const float* __restrict pgr_a  = in + row::pgr * stride;
  const float* __restrict eff_a  = in + row::efficiency * stride;
  const float* __restrict ts_a   = in + row::timesteps * stride;
  const float* __restrict act_a  = in + row::active_cus * stride;
  const float* __restrict sf_a   = in + row::split * stride;
  const float* __restrict wgs_a  = in + row::wgs_per_cu * stride;
  const float* __restrict par_a  = in + row::parallel * stride;
  const float* __restrict epf_a  = in + row::epi_factor * stride;
  const float* __restrict olds_a = in + row::olds * stride;
  const float* __restrict wgm_a  = in + row::wg_m * stride;
  const float* __restrict wgn_a  = in + row::wg_n * stride;
  const float* __restrict nta_a  = in + row::nt_a * stride;
  const float* __restrict ntb_a  = in + row::nt_b * stride;
  const float* __restrict srt_a  = in + row::store_rate * stride;
  const float* __restrict edc_a  = in + row::edge_coef * stride;
  const float* __restrict edn_a  = in + row::edge_n_coef * stride;
  const float* __restrict tdm_a  = in + row::tdm * stride;
  const float* __restrict gl2_a  = in + row::gl2 * stride;

  // gfx1250 epilogue (see compute_epilogue_latency_cdna5): the device store ceiling and the
  // tile-size dependent cost outside the K-loop that the tile model leaves out.
  // Compile-time: the other architectures' loops do not carry the gfx1250 terms.
  constexpr bool cdna5    = Cdna5;
  const float store_ceil  = c(hd::GFX1250_STORE_PEAK_B_PER_CLK * hardware.mem3_perf_ratio /
                              hd::GFX1250_STORE_REF_DRAM_B_PER_CLK);
  const float fixed_d     = c(hd::GFX1250_TILE_FIXED_CLK_PER_KIB_D);
  const float fixed_op    = c(hd::GFX1250_TILE_FIXED_CLK_PER_KIB_OP);
  const float kiter_fixed = c(hd::GFX1250_KITER_FIXED_CLK);
  const float epi_occ_fit = c(hd::GFX1250_FIT_EPILOGUE_OCC_SATURATION);
  const float epi_occ_dev = c(hd::GFX1250_FIT_EPILOGUE_OCC_SATURATION_DEV);
  // gfx1250 refit scales of the read time and the per-K-iteration compute time (1 elsewhere).
  const float mem_fit     = cdna5 ? c(hd::GFX1250_FIT_MEM_SCALE) : 1.0f;
  const float comp_fit    = cdna5 ? c(hd::GFX1250_FIT_COMPUTE_SCALE) : 1.0f;
  // gfx1250 per-kernel cost outside the tile model (see compute_total_latency).
  const float k_launch    = c(hd::GFX1250_KERNEL_LAUNCH_CLK + hd::GFX1250_KERNEL_FIXED_CLK);
  const float k_fix_d     = c(hd::GFX1250_KERNEL_FIXED_CLK_PER_KIB_D);
  const float k_fix_op    = c(hd::GFX1250_KERNEL_FIXED_CLK_PER_KIB_OP);
  const float k_fix_occ   = c(hd::GFX1250_KERNEL_FIXED_CLK_PER_LOG2_OCC);
  // gfx1250 load-to-use latencies of the prologue's first load, and the K-tail window rate.
  const float lat_l2      = c(hd::GFX1250_L2_LATENCY_CLK * hd::GFX1250_FIT_LATENCY_SCALE);
  const float lat_dram    = c(hd::GFX1250_DRAM_LATENCY_CLK * hd::GFX1250_FIT_LATENCY_SCALE);
  const float tail_rate   = c(hd::GFX1250_TAIL_WINDOW_B_PER_CLK);
  // gfx1250 K-loop: compute overlaps the L2 and the DRAM read times as soft maxima.
  const float ovl_l2      = c(hd::GFX1250_KLOOP_L2_OVERLAP);
  const float ovl_dram    = c(hd::GFX1250_KLOOP_DRAM_OVERLAP);
  // gfx1250 tensor-DMA loaded latency: lat0 + coefficient * (bytes per K-iteration) / (iteration time).
  const float tdm_l2_lat0   = c(hd::GFX1250_FIT_LATENCY_SCALE * hd::GFX1250_TDM_L2_LAT0_CLK);
  const float tdm_dram_lat0 = c(hd::GFX1250_FIT_LATENCY_SCALE * hd::GFX1250_TDM_DRAM_LAT0_CLK);
  const float tdm_l2_coef   = c(hd::GFX1250_FIT_LATENCY_SCALE * hd::GFX1250_TDM_L2_LAT_CLK_PER_BPC);
  const float tdm_dram_coef = c(hd::GFX1250_FIT_LATENCY_SCALE * hd::GFX1250_TDM_DRAM_LAT_CLK_PER_BPC);
  // gfx1250 tensor-DMA L2 read time: a row holds a WGP's DMA path for max(row bytes, DRAM block) / row rate.
  const bool  a_is_t        = problem.a_transpose == transpose_t::T;
  const bool  b_is_t        = problem.b_transpose == transpose_t::T;
  const float tdm_l2_row    = c(hd::GFX1250_TDM_L2_ROW_B_PER_CLK);
  const float tdm_l2_sharp  = c(hd::GFX1250_TDM_L2_SHARPNESS);
  const float dram_block    = c(hd::GFX1250_DRAM_BLOCK_BYTES);
  const float cache_line    = c(hd::CACHE_LINE_BYTES);
  const float l2_peak       = c(hardware.mem1_perf_ratio);
  const bool  wmma_dtype  = cdna5 && problem.mi_dtype == data_type_t::BFloat16;
  const float wmma_clk    = c(hd::GFX1250_WMMA_BF16_CLK);
  const float max_resident = c(hd::GFX1250_MAX_MEASURED_RESIDENT_WGS);
  const float store_sharp = c(hd::GFX1250_STORE_SHARPNESS);
  const float lds_rd_clk  = c(hardware_t::get_lds_read_bytes_per_clk(hardware.arch));

  // Memory bandwidth fraction of a number of active CUs (compute_mem_bw_from_occupancy()).
  const auto mem_bw = [=](float cus) {
    const float p = bw0 * cus * cus + bw1 * cus + bw2;
    return cus > hw_cus ? 1.0f : std::min(p, 1.0f);
  };

#if defined(__clang__)
#pragma clang loop vectorize(enable) interleave(enable)
#endif
  for (std::size_t i = 0; i < n; ++i) {
    const float mt_m = mt_m_a[i], mt_n = mt_n_a[i], mt_k = mt_k_a[i];
    const float mi_m = mi_m_a[i], mi_n = mi_n_a[i], mi_k = mi_k_a[i];
    const float pgr = pgr_a[i], eff_scale = eff_a[i];

    // Matrix instructions per tile iteration.
    const float N_MI = std::ceil(mt_m / mi_m) * std::ceil(mt_n / mi_n) * std::ceil(mt_k / mi_k);
    float L_compute  = N_MI * lmi_a[i];

    const float grid_m           = std::ceil(M / mt_m);
    const float grid_n           = std::ceil(N / mt_n);
    const float num_output_tiles = grid_m * grid_n * batch;

    // Launch: the full model's stream-K / split-K launch for split-K-prone shapes, otherwise
    // plain data-parallel (one output tile per workgroup, no K split).
    float active_cus, timesteps, sf, wgs_per_cu_raw, parallel;
    if constexpr (LaunchAware) {
      active_cus     = act_a[i];
      timesteps      = ts_a[i];
      sf             = sf_a[i];
      wgs_per_cu_raw = wgs_a[i];
      parallel       = par_a[i];
    } else {
      active_cus     = std::min(num_output_tiles, n_cu);
      timesteps      = std::ceil(num_output_tiles / n_cu);
      sf             = 1.0f;
      wgs_per_cu_raw = timesteps;
      parallel       = 0.0f;
    }

    // K loop: floor(K/MT_K) full iterations plus a partial tail (as the full model).
    const float full_iters = std::floor(K / mt_k);
    const float tail_k     = std::max(K - full_iters * mt_k, 0.0f);
    float k_iters;
    if constexpr (LaunchAware) k_iters = std::ceil(full_iters / sf);
    else k_iters = full_iters;
    const float tail_fraction = tail_k / mt_k;
    const float main_iters    = std::max(k_iters - pgr, 0.0f);
    const float ngll_iters =
        (k_iters > 0.0f && pgr > 1.0f) ? std::min(pgr - 1.0f, k_iters - 1.0f) : 0.0f;

    // Memory per K-iteration: A/B bytes of the active part of the tile at L2 bandwidth. A tile
    // deeper than the K range of a workgroup only loads that range (as the full model's traffic).
    // Non-temporal operands bypass L2 and are charged at DRAM bandwidth, the others at L2
    // bandwidth, and the slowest of these and the L2 misses (below) sets the time.
    const float k_depth    = std::min(mt_k, std::ceil(K / sf));
    const float a_iter     = std::min(M, mt_m) * a_bytes * k_depth;
    const float b_iter     = std::min(N, mt_n) * b_bytes * k_depth;
    const float temporal   = (nta_a[i] > 0.0f ? 0.0f : a_iter) + (ntb_a[i] > 0.0f ? 0.0f : b_iter);
    const float nontemp    = (nta_a[i] > 0.0f ? a_iter : 0.0f) + (ntb_a[i] > 0.0f ? b_iter : 0.0f);
    const float dram_bw    = std::max(mem3 * mem_bw(active_cus), tiny);
    // L2 hit rate of the temporal operands. The CUs of one XCD share its L2 and run a p x q block
    // of output tiles (p * q = CUs per XCD, p <= grid_m, q <= grid_n). Per K-iteration the block
    // loads p A tiles and q B tiles (a and b bytes each) and requests p*q*(a+b) bytes, so
    //   hit = 1 - (a/q + b/p) / (a+b).
    // The best block shape is p = sqrt(b * c / a) for c CUs per XCD, limited by the grid. This is
    // the hit rate of the best workgroup mapping; capacity and K-split alignment are ignored.
    const float tile_a  = std::min(M, mt_m) * a_bytes;
    const float tile_b  = std::min(N, mt_n) * b_bytes;
    // K-splits and batches share no tiles, so the block cannot exceed the tiles of one batch.
    const float c_xcd   = std::max(std::min(active_cus / num_xcd / sf, grid_m * grid_n), 1.0f);
    const float p_lo    = std::max(c_xcd / grid_n, 1.0f);
    const float p_hi    = std::min(grid_m, c_xcd);
    const float p_blk   = std::min(std::max(std::sqrt(tile_b * c_xcd / tile_a), p_lo), p_hi);
    const float q_blk   = c_xcd / p_blk;
    const float l2_phys = std::min(std::max(1.0f - (tile_a / q_blk + tile_b / p_blk) / (tile_a + tile_b), 0.0f), 1.0f);
    // The full model lifts the rate of batched and of small-block split-K shapes toward a ceiling
    // (L1 misses of a tile's waves hit L2); the proxy assumes the full lift.
    const float l2_split = (sf > 1.0f && c_xcd < 5.0f) ? std::max(l2_phys, amp_split) : l2_phys;
    const float l2_hit   = (batch > 1.0f) ? std::max(l2_split, amp_batched) : l2_split;
    // L2 misses go to MALL (or DRAM) at that level's bandwidth.
    const float miss_bw = std::max(miss_ratio * mem_bw(active_cus), tiny);
    const float L_miss  = (1.0f - l2_hit) * temporal * active_cus / miss_bw;
    // Per-lane loads: L2 time from the temporal bytes; tensor DMA: Ld_l2 over a soft minimum of the row rate and the peak.
    const float tdm_mk     = std::min(M, mt_m), tdm_nk = std::min(N, mt_n);
    const float a_rows     = a_is_t ? tdm_mk : mt_k;
    const float a_row      = (a_is_t ? mt_k : tdm_mk) * a_bytes;
    const float b_rows     = b_is_t ? mt_k : tdm_nk;
    const float b_row      = (b_is_t ? tdm_nk : mt_k) * b_bytes;
    const float a_l2_wg    = a_rows * std::ceil(a_row / cache_line) * cache_line;
    const float b_l2_wg    = b_rows * std::ceil(b_row / cache_line) * cache_line;
    const float cus_w      = std::max(active_cus, 1.0f);
    const float ld_l2      = cus_w * (a_l2_wg * std::min(1.0f, M * a_bytes / 128.0f) + b_l2_wg * std::min(1.0f, N * b_bytes / 128.0f));
    const float row_clk    = (a_rows * std::max(a_row, dram_block) + b_rows * std::max(b_row, dram_block)) / tdm_l2_row;
    const float wgp_rate   = cus_w * (a_l2_wg + b_l2_wg) / std::max(row_clk, tiny);
    const float s_lo2      = std::min(wgp_rate, l2_peak), s_hi2 = std::max(std::max(wgp_rate, l2_peak), tiny);
    const float tdm_l2_bw  = s_lo2 * std::pow(1.0f + std::pow(s_lo2 / s_hi2, tdm_l2_sharp), -1.0f / tdm_l2_sharp);
    const float L_l2_tdm   = ld_l2 / std::max(tdm_l2_bw, tiny);
    const float L_l2       = mem_fit * ((cdna5 && tdm_a[i] > 0.0f) ? L_l2_tdm : temporal * mem_scale);
    const float L_dram  = mem_fit * std::max(nontemp * active_cus / dram_bw, L_miss);
    const float L_mem   = std::max(L_l2, L_dram);

    // Workgroup co-residency: SIMDs the resident waves occupy, and the cross-WG overlap score.
    const float wgs_per_cu     = std::min(std::max(wgs_per_cu_raw, 1.0f), occ_a[i]);
    const float wg_score       = std::min(std::max(wgs_per_cu / target_wg_slots, 0.0f), 1.0f);
    // gfx1250 has no cross-WG overlap factor in the full model (per_wave_score is 1).
    const float per_wave_score = cdna5 ? 1.0f : std::max(wg_score, 1.0f / 1.5f);
    const float simds_busy     = std::min(simds_per_cu, wav_a[i] * wgs_per_cu);
    // gfx1250 BF16 16x16x32 WMMA: the workgroup's waves issue on their own SIMDs at the measured
    // interval, and co-resident workgroups are not priced here.
    const bool  wmma_bf16 = wmma_dtype && mi_m == 16.0f && mi_n == 16.0f && mi_k == 32.0f;
    const float wg_simds  = std::min(simds_per_cu, wav_a[i]);
    L_compute = comp_fit * (wmma_bf16 ? N_MI / wg_simds * wmma_clk
                                      : L_compute / per_wave_score * (simds_per_cu / simds_busy));

    // Edge / depth waste: compute pays whole MFMAs, so an M or N narrower than one MFMA
    // counts as one MFMA wide for the compute penalty.
    const float launched_m      = grid_m * mt_m;
    const float launched_n      = grid_n * mt_n;
    const float launched_k      = (full_iters + (tail_k > 0.0f ? 1.0f : 0.0f)) * mt_k;
    const float launched_volume = launched_m * launched_n * launched_k;
    // Edge penalty: launched volume / useful volume.
    const float etp = launched_volume / volume;
    const float um  = std::min(launched_m, std::max(M, mi_m));
    const float un  = std::min(launched_n, std::max(N, mi_n));

    // L_compute scaled by the compute tile penalty, launched volume / useful compute volume.
    const float Lc_eff      = L_compute * launched_volume / (um * un * K);
    // gfx1250 issues the prologue's prefetch even when K is shorter than DepthU, and waits its
    // load-to-use latency.
    const float lat_first   = l2_hit * lat_l2 + (1.0f - l2_hit) * lat_dram;
    const float L_prologue  = cdna5 ? L_mem + lat_first : ((k_iters > 0.0f) ? L_mem : 0.0f);
    const float mem_stream  = L_mem * main_iters;
    const float comp_stream = Lc_eff * main_iters;
    // gfx1250 with PGR > 1: soft maxima of the math with the L2 and DRAM times, plus the load
    // latency an iteration leaves uncovered (lat + L2 time - (PGR - 1) iterations).
    const auto soft_max = [tiny](float x, float y, float s) {
      const float hi = std::max(std::max(x, y), tiny);
      const float lo = std::min(x, y);
      return hi * std::pow(1.0f + std::pow(lo / hi, s), 1.0f / s);
    };
    const float L_iter_k   = std::max(L_mem, Lc_eff);
    // Per-lane loads: the PrefetchGL2 lead shortens the load latency a tile waits.
    const float gl2_lead   = gl2_a[i] * L_iter_k;
    const float lat_eff    = std::max(lat_l2, lat_first - gl2_lead);
    const float lat_lane   = std::max(0.0f, lat_eff + L_l2 - (pgr - 1.0f) * L_iter_k);
    // Tensor-DMA loads: the stall of the issue/wait recurrence (see compute_total_latency).
    const float c_it       = Lc_eff + kiter_fixed;
    const float T_nostall  = std::max(soft_max(Lc_eff, L_l2, ovl_l2), soft_max(Lc_eff, L_dram, ovl_dram)) + kiter_fixed;
    const float l2_bytes   = temporal * active_cus;
    const float dram_bytes = ((1.0f - l2_hit) * temporal + nontemp) * active_cus;
    const auto  period     = [&](float lat0, float load, float lead) {
      const float a = c_it + L_l2 + lat0;
      const float d = pgr + lead;
      return (a + std::sqrt(a * a + 4.0f * d * load)) / (2.0f * d);
    };
    const float T_l2       = period(tdm_l2_lat0, tdm_l2_coef * l2_bytes, 0.0f);
    const float T_load     = period(l2_hit * tdm_l2_lat0 + (1.0f - l2_hit) * tdm_dram_lat0,
                                    l2_hit * tdm_l2_coef * l2_bytes + (1.0f - l2_hit) * tdm_dram_coef * dram_bytes,
                                    gl2_a[i]);
    const float lat_tdm    = std::max(std::max(T_nostall, T_l2), T_load) - T_nostall;
    const float lat_exp    = (tdm_a[i] > 0.0f) ? lat_tdm : lat_lane;
    const float L_main_c5  = std::max(soft_max(comp_stream, L_l2 * main_iters, ovl_l2),
                                      soft_max(comp_stream, L_dram * main_iters, ovl_dram)) +
                             lat_exp * main_iters;
    const float L_main =
        eff_scale * ((pgr <= 1.0f) ? (mem_stream + comp_stream)
                                   : (cdna5 ? L_main_c5 : std::max(mem_stream, comp_stream)));
    const float L_ngll = ngll_iters * Lc_eff * eff_scale;
    const float L_nll  = (k_iters > 0.0f) ? Lc_eff * eff_scale : 0.0f;
    const float L_ce   = L_compute * etp;
    const float L_iter = eff_scale * ((pgr <= 1.0f) ? (L_mem + L_ce) : std::max(L_mem, L_ce));
    // tail_fraction is 0 without a tail.
    // gfx1250: the tail loop moves the whole DepthU window of A and B at its measured rate.
    const float L_tail =
        cdna5 ? ((tail_k > 0.0f) ? (mt_m * a_bytes + mt_n * b_bytes) * mt_k / tail_rate : 0.0f)
              : (tail_fraction * L_mem + tail_fraction * Lc_eff) * eff_scale;

    const float pgr_unamort  = std::min(k_iters, pgr + 1.0f - main_iters);
    const float mem_exposure = L_mem / std::max(L_mem + L_compute, tiny);
    const float L_pgr_stall =
        (pgr > 1.0f && pgr_unamort > 0.0f)
            ? (pgr_unamort + (main_iters == 0.0f ? tail_fraction : 0.0f)) * L_mem * mem_exposure * eff_scale
            : 0.0f;

    const float loop_overlap = (pgr >= 3.0f) ? 1.0f / std::max(pgr - 1.0f, 1.0f) : 1.0f;
    // gfx1250: measured fixed cost of a K-iteration, with no PGR overlap.
    const float L_loop       = cdna5 ? kiter_fixed * k_iters : loop_overhead * k_iters * loop_overlap;

    const float oversize           = (mt_k > K) ? oversize_weight : 1.0f;
    const float depth_waste_ratio  = std::min((launched_k - K) / K * oversize, 1.0f);
    const float m_edge_ratio       = (M <= mt_m) ? (mt_m - M) / M : 0.0f;
    // Batched problems pay the PGR fill/drain once per tile, so a K-loop shorter than a target
    // length is penalized (as the full model).
    const float k_loop_len = k_iters + (tail_k > 0.0f ? 1.0f : 0.0f);
    const float batched_fill_ratio =
        (batch > 1.0f && k_loop_len >= 1.0f) ? std::max(0.0f, fill_target - k_loop_len) * fill_penalty : 0.0f;
    // gfx1250 charges none of these in the full model.
    const float L_du_waste =
        cdna5 ? 0.0f
              : (depth_waste_ratio * tail_waste + m_edge_ratio * m_edge_penalty + batched_fill_ratio) *
                    (L_iter + loop_overhead);

    // Single LDS buffer: the next tile can only be written once every wave has read the current
    // one, so the write is exposed in every iteration that writes LDS when it outlasts one K-step
    // of MFMAs and no other workgroup is resident to fill it (as the full model).
    const float kstep_mfma = std::floor(mt_m / wgm_a[i]) / mi_m *
                             (std::floor(mt_n / wgn_a[i]) / mi_n) * lmi_a[i];
    const float tile_write = (mt_m * a_bytes + mt_n * b_bytes) * mt_k / lds_xfer;
    const bool single_lds  = olds_a[i] > 0.0f && tile_write > kstep_mfma && wgs_per_cu <= 1.0f;
    const float L_single_lds =
        single_lds ? (tile_write + 2.0f * l_barrier) * (main_iters + ngll_iters) : 0.0f;

    const float L_mainloop =
        L_main + L_ngll + L_nll + L_tail + L_pgr_stall + L_loop + L_du_waste + L_single_lds;

    // Store latency of one interior MT_M x MT_N output tile. Ignores edge tiles, ACC->VGPR
    // transfer and alignment. Split-K main kernels store f32 partials to the workspace.
    const float store_bw        = mem3 * mem_bw(active_cus);
    const float per_cu_store_bw = store_bw / active_cus;
    const float tile_elems      = mt_m * mt_n;
    float epi_bytes             = d_bytes;
    if constexpr (LaunchAware) epi_bytes = (sf > 1.0f) ? workspace_bytes : d_bytes;
    float epilogue = tile_elems * epi_bytes / per_cu_store_bw * epf_a[i];
    if constexpr (LaunchAware) {
      // In-kernel K-split reduction: poll for the peers, then read and accumulate their partials.
      const float n_partials   = sf - 1.0f;
      const float reduce_bw    = mem3 * mem_bw(num_output_tiles);
      const float per_cu_red   = reduce_bw / num_output_tiles;
      const float reduction =
          tile_elems * epi_bytes / per_cu_store_bw + n_partials * reduce_fixed +
          (n_partials * tile_elems * workspace_bytes + tile_elems * d_bytes) / per_cu_red;
      epilogue += (sf > 1.0f && parallel == 0.0f) ? reduction : 0.0f;
    }
    epilogue = (store_bw > 0.0f) ? epilogue : 0.0f;
    if constexpr (cdna5) {
      // Stores at the workgroup's rate, capped by the device ceiling. A tile on the last row of M
      // (M % MT_M != 0) also pays the guarded edge-path stores; they set the time when the grid
      // fits the CUs, else they weigh 1/grid_m.
      const float writers  = std::max(active_cus, 1.0f);
      // Soft minimum (x^-s + y^-s)^(-1/s) of the workgroups' rate and the device ceiling.
      const float s_lo     = std::min(writers * srt_a[i], store_ceil);
      const float s_hi     = std::max(std::max(writers * srt_a[i], store_ceil), tiny);
      const float device   = s_lo * std::pow(1.0f + std::pow(s_lo / s_hi, store_sharp), -1.0f / store_sharp);
      const float m_rem    = M - std::floor(M / mt_m) * mt_m;
      const float w_m_edge = (m_rem > 0.0f) ? ((num_output_tiles <= n_cu) ? 1.0f : 1.0f / grid_m) : 0.0f;
      // With more tiles than CUs the full model averages the tile types: the last row (column) of
      // tiles stores only its m_rem (n_rem) rows (columns). Within one wave the full tile is slowest.
      const float n_rem    = N - std::floor(N / mt_n) * mt_n;
      const bool  many     = num_output_tiles > n_cu;
      const float f_m      = (many && m_rem > 0.0f) ? 1.0f / grid_m : 0.0f;
      const float f_n      = (many && n_rem > 0.0f) ? 1.0f / grid_n : 0.0f;
      const float elems_w  = tile_elems * (1.0f - f_m * (1.0f - m_rem / mt_m)) * (1.0f - f_n * (1.0f - n_rem / mt_n));
      epilogue = elems_w * epi_bytes / (device / writers) + w_m_edge * m_rem * mt_n * edc_a[i] +
                 (1.0f - f_m) * f_n * mt_m * n_rem * edn_a[i];
    }
    // gfx1250 moves the saturation from its device value to the fitted one, as a ratio.
    epilogue *= cdna5 ? std::max(1.0f, epi_occ_fit / wgs_per_cu) / std::max(1.0f, epi_occ_dev / wgs_per_cu)
                      : std::max(1.0f, epi_occ_sat / wgs_per_cu);

    // gfx1250: cost per tile round that grows with the output tile and one K-iteration of A and B.
    const float tile_fixed =
        cdna5 ? fixed_d * tile_elems * d_bytes / 1024.0f +
                    fixed_op * (mt_m * a_bytes + mt_n * b_bytes) * mt_k / 1024.0f
              : 0.0f;
    float tile_total = L_prologue + L_mainloop + epilogue + tile_fixed;
    // gfx1250 BF16 WMMA: r resident workgroups overlap everything but the WGP's shared LDS port and
    // matrix pipes, so r of them take one tile's time plus r - 1 such busy times.
    {
      const float r      = std::min(wgs_per_cu, max_resident);
      const float lds_b  = (mt_m * (wgn_a[i] + 1.0f) + mt_n * (wgm_a[i] + 1.0f)) * mt_k * a_bytes;
      const float busy   = lds_b / lds_rd_clk + N_MI / wg_simds * wmma_clk;
      const float shared = (tile_total + (r - 1.0f) * (busy * k_iters + epilogue)) / r;
      tile_total         = (wmma_bf16 && wgs_per_cu > 1.0f && k_iters > 0.0f) ? shared : tile_total;
    }
    float total = timesteps * tile_total;

    // Separate PostGSU reduction kernel: launch plus reading all sf partials.
    if constexpr (LaunchAware) total += (sf > 1.0f && parallel != 0.0f) ? pg_const + sf * pg_per_sf : 0.0f;

    const float kernel_fixed =
        cdna5 ? k_launch + k_fix_d * tile_elems * d_bytes / 1024.0f +
                    k_fix_op * (mt_m * a_bytes + mt_n * b_bytes) * mt_k / 1024.0f +
                    k_fix_occ * std::log2(std::max(occ_a[i], 1.0f))
              : launch_overhead;
    out[i] = total + kernel_fixed;
  }
}

ORIGAMI_MULTIVERSION
void proxy_score_la_c5(const problem_t& problem,
                 const hardware_t& hardware,
                 std::size_t n_cu_count,
                 const float* __restrict in,
                 std::size_t stride,
                 std::size_t n,
                 float* __restrict out) {
  proxy_score<true, true>(problem, hardware, n_cu_count, in, stride, n, out);
}

ORIGAMI_MULTIVERSION
void proxy_score_la_std(const problem_t& problem,
                 const hardware_t& hardware,
                 std::size_t n_cu_count,
                 const float* __restrict in,
                 std::size_t stride,
                 std::size_t n,
                 float* __restrict out) {
  proxy_score<true, false>(problem, hardware, n_cu_count, in, stride, n, out);
}

ORIGAMI_MULTIVERSION
void proxy_score_nla_c5(const problem_t& problem,
                 const hardware_t& hardware,
                 std::size_t n_cu_count,
                 const float* __restrict in,
                 std::size_t stride,
                 std::size_t n,
                 float* __restrict out) {
  proxy_score<false, true>(problem, hardware, n_cu_count, in, stride, n, out);
}

ORIGAMI_MULTIVERSION
void proxy_score_nla_std(const problem_t& problem,
                 const hardware_t& hardware,
                 std::size_t n_cu_count,
                 const float* __restrict in,
                 std::size_t stride,
                 std::size_t n,
                 float* __restrict out) {
  proxy_score<false, false>(problem, hardware, n_cu_count, in, stride, n, out);
}

}  // namespace

bool leveled_estimation_applies(const problem_t& problem,
                                const hardware_t& hardware,
                                const std::vector<config_t>& configs) {
  const leveled_params_t& lp = runtime_options::get().leveled_params;
  // Lists of at most lp.max_eval configs are never pruned, so the cascade would only
  // add its proxy pass.
  if (configs.size() <= lp.max_eval) return false;

  // The cascade handles estimation-mode lists only.
  if (!std::all_of(configs.begin(), configs.end(), [](const config_t& config) {
        return config.prediction_mode == prediction_modes_t::estimation;
      }))
    return false;

  // W4A16 decode kernels have their own model, which the proxy does not describe.
  if (is_w4a16(problem, hardware)) return false;

  // Empty problems: the proxy divides by the sizes.
  if (problem.size.m == 0 || problem.size.n == 0 || problem.size.k == 0 || problem.batch == 0)
    return false;

  // Invalid operand or output types have no byte size (datatype_to_bits() is negative).
  if (datatype_to_bits(problem.a_dtype) <= 0 || datatype_to_bits(problem.b_dtype) <= 0 ||
      datatype_to_bits(problem.d_dtype) <= 0)
    return false;

  // XFloat32 compute. The full model charges conversion overhead and hand-optimized-kernel
  // discounts for it that the proxy does not model, and the proxy ranks these lists poorly.
  if (problem.mi_dtype == data_type_t::XFloat32) return false;

  // Complex types. The proxy ranks these worse than the real types.
  auto is_complex = [](data_type_t t) {
    return t == data_type_t::ComplexFloat || t == data_type_t::ComplexDouble;
  };
  if (is_complex(problem.a_dtype) || is_complex(problem.b_dtype) ||
      is_complex(problem.d_dtype) || is_complex(problem.mi_dtype))
    return false;

  // GEMV shapes (M == 1 or N == 1). The full model has GEMV and M-edge terms the proxy
  // cannot model, and hipBLASLt's predicates reject most configs of these lists after the
  // ranking, so a pruned list may keep few runnable configs.
  if (problem.size.m == 1 || problem.size.n == 1) return false;

  return true;
}

leveled_estimation_result_t rank_leveled_estimation(const problem_t& problem,
                                                    const hardware_t& hardware,
                                                    const std::vector<config_t>& configs) {
  leveled_params_t lp = runtime_options::get().leveled_params;
  if (hardware.is_cdna5()) {
    // The gfx1250 proxy is not a lower bound of the full model: for some shapes it prices the
    // best configs up to 2x above it. A config's proxy cost therefore overstates its full
    // latency, and the stopping rule needs a smaller margin to keep scoring.
    lp.stop_margin = std::min(lp.stop_margin, 0.8);
  }
  const std::size_t n_cu = resolve_num_cus(problem.num_cus, hardware.N_CU);
  assert(n_cu > 0);

  const std::size_t cap = configs.size();
  assert(cap <= std::numeric_limits<std::uint32_t>::max());

  // Level 0: reject exactly what the single-pass ranking rejects before building a context,
  // and gather the per-config inputs of the proxy for the rest. The configs that pass fill the
  // columns of a stack table (row::count input rows plus one output row), which the proxy
  // kernel scores whenever it is full and at the end. Sort keys: the proxy cost bits in the
  // high half, the config index in the low half. Proxy costs are non-negative, so the bit
  // pattern orders like the value, and ordering the keys is ordering by (proxy cost, index).
  // A NaN or negative cost sorts last.
  alignas(64) float table[(row::count + 1) * kProxyBlock];
  std::uint32_t block_index[kProxyBlock];  // config index of each table column
  std::size_t col = 0;
  std::vector<std::uint64_t> candidates;
  candidates.reserve(cap);

  mi_latency_cache lmi;
  const bool launch_aware = split_k_prone(problem, hardware, n_cu);
  const bool cdna5_proxy  = hardware.is_cdna5();
  const bool log_on = Logger::instance().is_enabled();

  // Level 1: score the columns gathered so far with the proxy.
  const auto score_block = [&]() {
    float* const proxy = table + row::count * kProxyBlock;
    if (launch_aware) {
      if (cdna5_proxy) proxy_score_la_c5(problem, hardware, n_cu, table, kProxyBlock, col, proxy);
      else proxy_score_la_std(problem, hardware, n_cu, table, kProxyBlock, col, proxy);
    } else {
      if (cdna5_proxy) proxy_score_nla_c5(problem, hardware, n_cu, table, kProxyBlock, col, proxy);
      else proxy_score_nla_std(problem, hardware, n_cu, table, kProxyBlock, col, proxy);
    }
    for (std::size_t i = 0; i < col; ++i) {
      candidates.push_back(make_key(proxy[i], block_index[i]));
    }
    col = 0;
  };

  // Store one input of the config in the current column of the table.
  const auto put = [&](std::size_t r, auto value) {
    table[r * kProxyBlock + col] = static_cast<float>(value);
  };

  // Per-problem part of the short-circuit rules of compute_total_latency(), hoisted out of the config loop.
  const std::size_t sc_M = problem.size.m, sc_N = problem.size.n, sc_K = problem.size.k;
  const int sc_a_bits = datatype_to_bits(problem.a_dtype);
  const int sc_b_bits = datatype_to_bits(problem.b_dtype);
  const bool sc_dot2        = sc_M > 2;  // Dot2 (MI 1x1x64) only for M < 3
  const bool sc_nt_rules    = !hardware.is_cdna5();
  constexpr std::size_t sc_line_bits = heuristic_defaults_t::CACHE_LINE_BYTES * 8;
  const bool sc_k_aligned   = sc_nt_rules && (sc_K * sc_a_bits) % sc_line_bits == 0;
  const bool sc_nt_b_case   = !(problem.b_transpose == transpose_t::T) &&
                              ((sc_N * sc_b_bits) / (sc_M * sc_a_bits) > 5);
  const bool sc_nt_a_case   = problem.a_transpose == transpose_t::T &&
                              ((sc_M * sc_a_bits) / (sc_N * sc_b_bits) > 5);
  const auto short_circuit = [&](const config_t& c) {
    if (c.mi.m == 1 && c.mi.n == 1 && c.mi.k == 64 && sc_dot2) return true;
    if (!sc_nt_rules) return false;
    if (sc_k_aligned && (c.mt.k * sc_a_bits) % sc_line_bits == 0) {
      if (sc_M <= c.mt.m * 2 && sc_nt_b_case)
        return c.non_temporal_b_available && !(c.cache_hints_b == 4);
      if (sc_N <= c.mt.n * 2 && sc_nt_a_case)
        return c.non_temporal_a_available && !(c.cache_hints_a == 4);
      return c.cache_hints_a || c.cache_hints_b;
    }
    return c.cache_hints_a || c.cache_hints_b;
  };

  // Per-problem part of check_lds_capacity() and the ANALYTICAL_GEMM_PICK rejection, hoisted out of the loop.
  const auto lds_a_bytes = data_type_to_bytes(problem.a_dtype);
  const auto lds_b_bytes = data_type_to_bytes(problem.b_dtype);
  const dim3_t pick      = runtime_options::get().gemm_pick;
  const bool pick_on     = pick.m > 0;
  const auto lds_fits    = [&](const config_t& c) {
    return c.mt.mk() * lds_a_bytes + c.mt.nk() * lds_b_bytes <= hardware.lds_capacity;
  };
  const auto pick_rejects = [&](const config_t& c) {
    return pick_on && (c.mt.m != pick.m || c.mt.n != pick.n || c.mt.k != pick.k);
  };

  for (std::size_t idx = 0; idx < cap; ++idx) {
    const config_t& config = configs[idx];
    if (!lds_fits(config)) {
      log_leveled_rejection(log_on, config, 0, "LDS capacity exceeded");
      continue;
    }
    // The rejections of compute_total_latency(), before the proxy. The cheap checks come first;
    // the heuristics lookup is kept for the main-loop efficiency below.
    if (!config.is_valid() || pick_rejects(config) || short_circuit(config)) {
      log_leveled_rejection(log_on, config, 0, "reject filter");
      continue;
    }
    const auto heuristic = get_heuristic_params(problem, hardware, config);
    if (heuristic.reject) {
      log_leveled_rejection(log_on, config, 0, "reject filter");
      continue;
    }

    const tensile_params_t& tp = proxy_tparams(config);
    std::size_t sf             = 1;
    if (launch_aware) {
      // The full model's stream-K / split-K launch.
      const auto launch = compute_launch_parameters(problem, hardware, config, config.grid_selection);
      const std::size_t num_wgs     = std::get<1>(launch);
      const std::size_t active_cus  = std::get<2>(launch);
      sf                            = std::get<4>(launch);
      put(row::timesteps, std::get<3>(launch));
      put(row::active_cus, active_cus);
      put(row::split, sf);
      put(row::wgs_per_cu, math::safe_ceil_div(num_wgs, active_cus));
      put(row::parallel, std::get<0>(launch) == reduction_t::parallel ? 1.0f : 0.0f);
    }

    // K-loop issue efficiency of hand-optimized (custom main loop scheduling) kernels, from the
    // heuristics database as in the full model: 1.0 for other kernels and for K-splits above 4.
    const double eff_scale = (config.hand_optimized_main_loop && sf <= 4)
                                 ? heuristic.main_loop_efficiency
                                 : 1.0;

    put(row::mt_m, config.mt.m);
    put(row::mt_n, config.mt.n);
    put(row::mt_k, config.mt.k);
    put(row::mi_m, config.mi.m);
    put(row::mi_n, config.mi.n);
    put(row::mi_k, config.mi.k);
    put(row::mi_latency, lmi.get(hardware, config.mi, problem.mi_dtype));
    put(row::occupancy, config.occupancy);
    put(row::waves,
        static_cast<float>(std::max(tp.wave_group_m, 1)) *
            static_cast<float>(std::max(tp.wave_group_n, 1)) *
            static_cast<float>(std::max(tp.local_split_u, 1)));
    put(row::pgr, tp.prefetch_global_read);
    put(row::efficiency, eff_scale);
    put(row::epi_factor, epilogue_store_factor(tp, hardware));
    put(row::olds, tp.one_lds_buffer ? 1.0f : 0.0f);
    put(row::wg_m, std::max(tp.wave_group_m, 1));
    put(row::wg_n, std::max(tp.wave_group_n, 1));
    put(row::nt_a, config.cache_hints_a > 3 ? 1.0f : 0.0f);
    put(row::nt_b, config.cache_hints_b > 3 ? 1.0f : 0.0f);
    if (hardware.is_cdna5()) {
      using h               = heuristic_defaults_t;
      const double d_b      = data_type_to_bytes(problem.d_dtype);
      const double lanes    = tp.wavefront_size > 0 ? tp.wavefront_size : 32;
      const double waves_e  = static_cast<double>(std::max(tp.wave_group_m, 1) * std::max(tp.wave_group_n, 1));
      const double max_vw   = std::max(1.0, std::floor(h::EPILOGUE_BYTES_PER_VECTORIZED_STORE / d_b));
      const double vw_full  = std::clamp<double>(config.gwvw_d > 0 ? config.gwvw_d : max_vw, 1.0, max_vw);
      // Vector width of an M-edge store: one element per lane, or with AdaptiveGemm the widest
      // width of the ladder (full, full / 2, ..., 1) that divides M.
      double vw_edge = 1.0;
      if (tp.adaptive_gemm != 0) {
        if (tp.local_split_u > 1) {
          vw_edge = (problem.size.m % static_cast<std::size_t>(vw_full) == 0) ? vw_full : 1.0;
        } else {
          for (double v = vw_full; v > 1.0; v /= 2.0)
            if (problem.size.m % static_cast<std::size_t>(v) == 0) { vw_edge = v; break; }
        }
      }
      const double inst_b = lanes * std::min(vw_full * d_b, static_cast<double>(h::EPILOGUE_BYTES_PER_VECTORIZED_STORE));
      put(row::store_rate, 1.0 / ((h::GFX1250_STORE_INST_CLK + inst_b / h::GFX1250_STORE_WAVE_B_PER_CLK) /
                                      (waves_e * inst_b) + 1.0 / h::GFX1250_STORE_WGP_B_PER_CLK));
      // Extra time of an edge-path store instruction by its bytes per lane, per element stored.
      const double eb = std::min(vw_edge * d_b, static_cast<double>(h::EPILOGUE_BYTES_PER_VECTORIZED_STORE));
      double extra;
      if (eb <= 2.0) extra = h::GFX1250_EDGE_STORE_EXTRA_CLK_2B;
      else if (eb <= 4.0) extra = h::GFX1250_EDGE_STORE_EXTRA_CLK_2B + (eb - 2.0) / 2.0 * (h::GFX1250_EDGE_STORE_EXTRA_CLK_4B - h::GFX1250_EDGE_STORE_EXTRA_CLK_2B);
      else if (eb <= 8.0) extra = h::GFX1250_EDGE_STORE_EXTRA_CLK_4B + (eb - 4.0) / 4.0 * (h::GFX1250_EDGE_STORE_EXTRA_CLK_8B - h::GFX1250_EDGE_STORE_EXTRA_CLK_4B);
      else extra = h::GFX1250_EDGE_STORE_EXTRA_CLK_8B + (eb - 8.0) / 8.0 * (h::GFX1250_EDGE_STORE_EXTRA_CLK_16B - h::GFX1250_EDGE_STORE_EXTRA_CLK_8B);
      put(row::edge_coef, extra / (lanes * waves_e * vw_edge));
      put(row::edge_n_coef, h::GFX1250_EDGE_STORE_EXTRA_CLK_N / (lanes * waves_e * vw_full));
      put(row::tdm, tp.tdm_inst != 0 ? 1.0f : 0.0f);
      put(row::gl2, std::max(tp.prefetch_gl2, 0));
    }
    // The rows above are read by the cdna5 instantiation of the proxy only.
    block_index[col] = static_cast<std::uint32_t>(idx);
    if (++col == kProxyBlock) score_block();
  }
  score_block();

  leveled_estimation_result_t result;
  if (candidates.empty()) return result;

  // Cap on the configs the full model may score: the cheapest max(floor, n * fraction) by proxy
  // cost. Configs with the same proxy cost as the last one under the cap are under it as well:
  // the proxy only sees MT, MI, occupancy, the wave group, LocalSplitU, PGR and the data types,
  // so variants that differ in other parameters tie, and the tie-breakers in rank_configs() need
  // the whole group. The capped set therefore depends on proxy values only, not on the order of
  // the config list.
  std::size_t cap_keep =
      std::max<std::size_t>(1,
                            std::max(launch_aware ? lp.max_eval_split_k : lp.max_eval,
                                     static_cast<std::size_t>(
                                         static_cast<double>(candidates.size()) *
                                         lp.max_eval_fraction)));
  // The floor can exceed the number of candidates (e.g. when level 0 rejects most of a long
  // list), and the scoring below indexes candidates[0, cap_keep).
  cap_keep = std::min(cap_keep, candidates.size());
  std::sort(candidates.begin(), candidates.end());

  // Extend a prefix of the proxy order to the end of its group of equal proxy cost (below the
  // cap), so the scored set never splits such a group.
  const auto close_group = [&](std::size_t cnt) {
    while (cnt > 0 && cnt < candidates.size() && key_bits(candidates[cnt]) == key_bits(candidates[cnt - 1])) ++cnt;
    return cnt;
  };

  // Full level. The configs score one at a time in proxy order (a group of equal proxy cost
  // together). top_k holds the best `depth` latencies so far.
  // The depth of the protected ranking cannot exceed the number of configs always scored.
  const std::size_t depth = std::max<std::size_t>(1, std::min(lp.top_k, lp.min_eval));
  std::vector<double> top_k_storage;
  top_k_storage.reserve(depth);
  std::priority_queue<double> top_k(std::less<double>(), std::move(top_k_storage));

  // TODO reserve result?
  const auto score = [&](std::size_t from, std::size_t to) {
    for (std::size_t t = from; t < to; ++t) {
      const std::size_t idx  = key_index(candidates[t]);
      const config_t& config = configs[idx];
      const double latency = compute_total_latency(problem, hardware, config);
      result.scored.push_back({latency, idx});
      // Keep the `depth` smallest latencies; the top of the max-heap is the k-th best.
      if (top_k.size() < depth) {
        top_k.push(latency);
      } else if (latency < top_k.top()) {
        top_k.pop();
        top_k.push(latency);
      }
    }
  };

  // min_eval == 0 skips the full level: every config stays unscored, in proxy order.
  result.proxy_only = (lp.min_eval == 0);
  std::size_t cnt = result.proxy_only ? 0 : close_group(std::min(lp.min_eval, cap_keep));
  score(0, cnt);
  while (!result.proxy_only && cnt < cap_keep) {
    const double kth = top_k.size() == depth ? top_k.top() : std::numeric_limits<double>::max();
    if (static_cast<double>(key_cost(candidates[cnt])) * lp.stop_margin > kth) break;
    const std::size_t next = close_group(cnt + 1);
    score(cnt, next);
    cnt = next;
  }
  // The cap, not the stopping rule, ended the scoring while configs remain unscored.
  if (log_on && !result.proxy_only && cnt >= cap_keep && cap_keep < candidates.size())
    OLOG_DEBUG("  [leveled] full level stopped at the cap of " << cap_keep << " configs ("
                                                               << candidates.size() - cnt
                                                               << " pruned) before the stopping rule fired");
  // `scored` is in scoring (proxy) order. argsort_configs() orders by (latency, index), so equal
  // latencies come out in the caller's config order whatever the order here.

  // The pruned tail, in proxy order.
  result.pruned.reserve(candidates.size() - cnt);
  for (std::size_t t = cnt; t < candidates.size(); ++t) {
    const std::size_t idx = key_index(candidates[t]);
    if (!result.proxy_only) log_leveled_rejection(log_on, configs[idx], 1, "pruned by proxy");
    result.pruned.push_back({static_cast<double>(key_cost(candidates[t])), idx});
  }
  return result;
}

}  // namespace gemm
}  // namespace origami
