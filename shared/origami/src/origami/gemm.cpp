// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "origami/hardware.hpp"
#include "origami/heuristics.hpp"
#include "origami/logger.hpp"
#include "origami/math.hpp"
#include "origami/types.hpp"

#include "origami/gemm.hpp"

#include <optional>
#include "origami/origami.hpp"
#include "origami/simulator/tensilelite/formocast_simulator.hpp"
#include "origami/streamk.hpp"

namespace origami {
namespace gemm {

// Forward declaration for internal Formocast latency computation
static double compute_formocast_latency(const problem_t& problem,
                                        const hardware_t& hardware,
                                        const config_t& config);

// Forward declarations (defined later; used by the context_t constructor).
operand_traffic_t compute_operand_traffic(
    const problem_t& problem,
    const config_t& config,
    const context_t& context,
    size_t transaction_bytes = heuristic_defaults_t::DRAM_SECTOR_BYTES);

// Lockstep factor of a multicast cluster's K-loop of `k_iters` iterations with `peers` workgroups along its larger
// axis: measured lambda for 2, 4 and 8 peers, interpolated in log2(peers), the 8-peer value beyond.
static double cluster_lockstep_factor(double peers, double k_iters) {
  using h = heuristic_defaults_t;
  if (peers <= 1.0) return 1.0;
  const double x = std::log2(peers);
  double lam     = h::GFX1250_CLUSTER_LOCKSTEP_8;
  if (x <= 1.0) lam = x * h::GFX1250_CLUSTER_LOCKSTEP_2;
  else if (x <= 2.0) lam = h::GFX1250_CLUSTER_LOCKSTEP_2;  // 2 and 4 peers fit the same value
  else if (x <= 3.0) lam = h::GFX1250_CLUSTER_LOCKSTEP_2 + (x - 2.0) * (h::GFX1250_CLUSTER_LOCKSTEP_8 - h::GFX1250_CLUSTER_LOCKSTEP_2);
  return 1.0 + lam * k_iters / (k_iters + h::GFX1250_CLUSTER_LOCKSTEP_K0);
}

// Issue interval of a BF16 16x16x32 WMMA per SIMD, cycles.  Uses the 1-wave measurement for
// every wave count; the faster 2- and 4-wave rates are not applied.
static double wmma_bf16_issue(double) { return heuristic_defaults_t::GFX1250_WMMA_BF16_CLK; }

// Safe Tensile-params accessor: config's params if present, else a default.
// The model must not throw for configs without a Tensile backend (tests,
// Python bindings, direct callers); only PredictionLibrary populates it.
static const tensile_params_t& tparams(const config_t& config) {
  static const tensile_params_t kDefaultTensile{};
  return config.has_tensile_params() ? config.tensile() : kDefaultTensile;
}

// Threads per wavefront of the kernel: the WavefrontSize it was built with when the config
// carries it, otherwise the architecture's default.
static size_t kernel_wavefront_size(const hardware_t& hardware, const config_t& config) {
  const int built = tparams(config).wavefront_size;
  return (built > 0) ? static_cast<size_t>(built) : hardware.wavefront_size();
}

// Clocks one vector-ALU instruction of the kernel's wavefront occupies its SIMD.
static size_t kernel_valu_cycles(const hardware_t& hardware, const config_t& config) {
  return std::max<size_t>(kernel_wavefront_size(hardware, config) / hardware.simd_lanes(), 1);
}

// Workgroups resident on one CU at a time: the kernel's occupancy caps them, and so does the
// grid when it hands an active CU fewer.  The dynamic stream-K sub-path launches its own grid,
// min(tiles, CUs x min(occupancy, DYNAMIC_MAX_WGS_PER_CU)), not num_wgs.
static double resident_wgs_per_cu(double occupancy, hybrid_mode_t tile_schedule, size_t num_wgs, size_t active_cus) {
  if (tile_schedule == hybrid_mode_t::dynamic)
    return std::min(occupancy, static_cast<double>(streamk_hybrid_defaults_t::DYNAMIC_MAX_WGS_PER_CU));
  const double wgs_per_cu =
      static_cast<double>(math::safe_ceil_div(std::max<size_t>(num_wgs, 1), std::max<size_t>(active_cus, 1)));
  return std::min(wgs_per_cu, occupancy);
}

/* ---------------------------------------------------------------------------------------- */
/* context_t constructor                                                                    */
/* ---------------------------------------------------------------------------------------- */
context_t::context_t(const problem_t& problem, const hardware_t& hardware, const config_t& config) {
  // Effective usable CU count. Decided once here and consumed across the model
  // (launch params, occupancy, cache/epilogue/reduction estimates). A non-zero
  // problem.num_cus caps the count; 0 falls back to the full hardware count.
  n_cu = resolve_num_cus(problem.num_cus, hardware.N_CU);

  const size_t M     = problem.size.m;
  const size_t N     = problem.size.n;
  const size_t batch = problem.batch;

  const size_t MT_M = config.mt.m;
  const size_t MT_N = config.mt.n;

  // Heuristic parameters
  heuristic = get_heuristic_params(problem, hardware, config);

  // Element sizes
  a_bytes = data_type_to_bytes(problem.a_dtype);
  b_bytes = data_type_to_bytes(problem.b_dtype);
  d_bytes = data_type_to_bytes(problem.d_dtype);

  // Grid dimensions
  grid_m           = math::safe_ceil_div(M, MT_M);
  grid_n           = math::safe_ceil_div(N, MT_N);
  num_output_tiles = grid_m * grid_n * batch;

  auto [reduction, wgs, cus, timesteps, split] =
      compute_launch_parameters(problem, hardware, config, config.grid_selection);
  tile_schedule      = streamk::select_hybrid_mode(problem, hardware, config, problem.num_cus);
  reduction_strategy = reduction;
  num_wgs            = wgs;
  num_timesteps      = timesteps;
  splitting_factor   = split;
  k_per_split        = math::safe_ceil_div(problem.size.k, splitting_factor);
  // A Stream-K grid of more workgroups than tiles shares out the K of the tiles evenly, also
  // when the workgroups are not a multiple of the tiles: each gets K x tiles / workgroups
  // (counted so where the tile terms are measured; the split count above rounds up, which
  // drops work when it does not divide).
  if (heuristic_defaults_t::has_measured_tile_terms(hardware.arch) && config.stream_k > 0 &&
      num_wgs > num_output_tiles)
    k_per_split = std::max<size_t>(math::safe_ceil_div(problem.size.k * num_output_tiles, num_wgs), 1);
  k_iters            = math::safe_ceil_div(k_per_split, config.mt.k);

  // Per-operand DRAM traffic: pure function of the values set above; computed
  // once here and shared by the cache-hit and memory-latency models.
  traffic =
      compute_operand_traffic(problem,
                              config,
                              *this,
                              hardware.is_cdna5() ? heuristic_defaults_t::GFX1250_DRAM_BLOCK_BYTES
                                                  : heuristic_defaults_t::DRAM_SECTOR_BYTES);

  // Hardware-derived values
  active_cus           = cus;
  // CUOccupancy counts the workgroups on hardware_t::OCCUPANCY_SIMDS SIMDs; a CU has simds_per_cu.
  resident_wgs         = resident_wgs_per_cu(static_cast<double>(std::max(config.occupancy, 1)) *
                                                 static_cast<double>(hardware.simds_per_cu()) /
                                                 static_cast<double>(hardware_t::OCCUPANCY_SIMDS),
                                             tile_schedule, num_wgs, active_cus);
  // A grid of fewer workgroups than CUs does not leave SIMDs idle while a workgroup has waves
  // for them: the workgroups spread over the WGPs, and one that is alone on its WGP runs its
  // waves on all of its hardware_t::OCCUPANCY_SIMDS SIMDs, two CUs' worth (measured: 20
  // workgroups on the 40 CUs of gfx1151 take the time of 40 with the same work).  The
  // workgroups then count as a fraction per CU and keep every CU they can fill active.
  if (heuristic_defaults_t::has_measured_tile_terms(hardware.arch) && tile_schedule != hybrid_mode_t::dynamic &&
      num_wgs < n_cu) {
    const double waves = static_cast<double>(std::max(tparams(config).wave_group_m, 1) *
                                             std::max(tparams(config).wave_group_n, 1) *
                                             std::max(tparams(config).local_split_u, 1));
    const double spread = static_cast<double>(hardware.simds_per_cu()) /
                          std::min(waves, static_cast<double>(hardware_t::OCCUPANCY_SIMDS));
    // The kernel ends with its slowest workgroup: one on the group of SIMDs that holds the
    // most.  Up to one workgroup per group each has its group to itself; one more and two
    // share a group.
    const double cus_per_group = static_cast<double>(hardware_t::OCCUPANCY_SIMDS) / static_cast<double>(hardware.simds_per_cu());
    const size_t groups        = std::max<size_t>(static_cast<size_t>(static_cast<double>(n_cu) / cus_per_group), 1);
    const double per_cu        = std::clamp(static_cast<double>(math::safe_ceil_div(num_wgs, groups)) / cus_per_group,
                                            std::min(spread, 1.0), 1.0);
    if (per_cu < resident_wgs) resident_wgs = per_cu;
    // A workgroup that takes more than a CU (by its spread here, or by its occupancy: a 16-wave
    // workgroup per WGP) keeps all the CUs it runs on active: their traffic is that of as many
    // CU shares of a tile, as when the kernel is launched with one workgroup per tile.
    if (resident_wgs < 1.0)
      active_cus = std::min<size_t>(n_cu, static_cast<size_t>(std::llround(static_cast<double>(num_wgs) / resident_wgs)));
  }
  mem_bw_limited       = compute_mem_bw_from_occupancy(hardware, active_cus);
  write_mem_bw_limited = compute_mem_bw_from_occupancy(hardware, num_output_tiles);

  // Tile-derived values
  tile_elements     = MT_M * MT_N;
  output_tile_bytes = tile_elements * d_bytes;
  wave_group        = {static_cast<size_t>(std::max(tparams(config).wave_group_m, 1)),
                       static_cast<size_t>(std::max(tparams(config).wave_group_n, 1)),
                       static_cast<size_t>(std::max(tparams(config).local_split_u, 1))};

  // Workgroup mapping
  wgm = predict_workgroup_mapping(problem, hardware, config, grid_m, grid_n, splitting_factor);

  // Debug flag (cached to avoid repeated singleton lookups)
  debug = runtime_options::get().debug_enabled;

  // Cache tile dimensions
  if (debug) {
    const size_t K    = problem.size.k;
    const size_t MT_K = config.mt.k;
    const size_t MI_M = config.mi.m;
    const size_t MI_N = config.mi.n;
    const size_t MI_K = config.mi.k;
    const auto a_bits = datatype_to_bits(problem.a_dtype);
    const auto b_bits = datatype_to_bits(problem.b_dtype);

    OLOG_DEBUG("======== Origami Debug Info ========");  // This signature indicates the start of
                                                         // the debug information.
    OLOG_DEBUG("ProblemSize (MxNxBxK): " << int(M) << "x" << int(N) << "x" << int(batch) << "x"
                                         << int(K));
    OLOG_DEBUG("transpose: " << (problem.a_transpose == transpose_t::T ? "T" : "N") << (problem.b_transpose == transpose_t::T ? "T" : "N"));
    OLOG_DEBUG("MacroTile: " << int(MT_M) << "x" << int(MT_N) << "x" << int(MT_K));
    OLOG_DEBUG("MatrixInstruction: " << int(MI_M) << "x" << int(MI_N) << "x" << int(MI_K));
    OLOG_DEBUG("ClusterDimX: " << int(config.cluster_dim.m));
    OLOG_DEBUG("ClusterDimY: " << int(config.cluster_dim.n));
    OLOG_DEBUG("ClusterDimZ: " << int(config.cluster_dim.k));
    OLOG_DEBUG("ElementSizeA (bits): " << int(a_bits));
    OLOG_DEBUG("ElementSizeB (bits): " << int(b_bits));
    OLOG_DEBUG("CacheHintsA: " << int(config.cache_hints_a));
    OLOG_DEBUG("CacheHintsB: " << int(config.cache_hints_b));
    OLOG_DEBUG("CacheHintsD: " << int(config.cache_hints_d));
    OLOG_DEBUG("DirectToLdsA: " << int(tparams(config).direct_to_lds_a));
    OLOG_DEBUG("DirectToLdsB: " << int(tparams(config).direct_to_lds_b));
    OLOG_DEBUG("DirectToVgprA: " << int(tparams(config).direct_to_vgpr_a));
    OLOG_DEBUG("DirectToVgprB: " << int(tparams(config).direct_to_vgpr_b));
    OLOG_DEBUG("VectorWidth: " << config.vector_width_a << "x" << config.vector_width_b);
    OLOG_DEBUG("UnrollMajorLDS: " << tparams(config).unroll_major_lds_a << "x"
                                  << tparams(config).unroll_major_lds_b);
    OLOG_DEBUG("LDSTransposeRead: " << int(tparams(config).lds_transpose_read_a) << "x"
                                    << int(tparams(config).lds_transpose_read_b));
    OLOG_DEBUG("CUOccupancy(cfg): " << int(config.occupancy));
    OLOG_DEBUG("LocalSplitU: " << int(tparams(config).local_split_u));
    OLOG_DEBUG("OneLDSBuffer: " << int(tparams(config).one_lds_buffer));
    OLOG_DEBUG("PrefetchGlobalRead: " << int(tparams(config).prefetch_global_read));
    OLOG_DEBUG("Wave: " << int(tparams(config).wave_group_m) << "x" << int(tparams(config).wave_group_n));
    OLOG_DEBUG("StreamK: " << int(config.stream_k));

    OLOG_DEBUG("Grid: " << int(grid_m) << "x" << int(grid_n));
    OLOG_DEBUG("NumOutputTiles: " << int(num_output_tiles));
    OLOG_DEBUG("NumWGs: " << int(num_wgs));
    OLOG_DEBUG("NumTimesteps: " << int(num_timesteps));
    OLOG_DEBUG("SplittingFactor: " << int(splitting_factor));
    OLOG_DEBUG("ReductionStrategy: " << int(reduction_strategy));
    OLOG_DEBUG("TileSchedule: " << hybrid_mode_to_string(tile_schedule));

    OLOG_DEBUG("ActiveCUs: " << int(active_cus));
    OLOG_DEBUG("ResidentWGs: " << resident_wgs);
    OLOG_DEBUG("ReadMemBWFactor: " << mem_bw_limited);
    OLOG_DEBUG("WriteMemBWFactor: " << write_mem_bw_limited);

    OLOG_DEBUG("CHUNKxXCCxWGM: " << int(wgm.wgmxccchunk) << "x" << int(wgm.wgmxcc) << "x"
                                 << int(wgm.wgm));
  }
}

bool context_t::is_valid() const {
  return grid_m > 0 && grid_n > 0 && num_output_tiles > 0 && splitting_factor > 0 && num_wgs > 0 &&
         num_timesteps > 0 && active_cus > 0 && mem_bw_limited > 0.0 && tile_elements > 0 &&
         output_tile_bytes > 0 && a_bytes > 0 && b_bytes > 0 && d_bytes > 0;
}

/* ---------------------------------------------------------------------------------------- */
/* Helper functions                                                                         */
/* ---------------------------------------------------------------------------------------- */
// Calculate the work utilization which is the ratio of the useful problem volume to the
// total scheduled volume.
double calculate_work_utilization(const problem_t& problem, const config_t& config) {
  const size_t M = problem.size.m;
  const size_t N = problem.size.n;
  const size_t K = problem.size.k;

  const size_t MT_M = config.mt.m;
  const size_t MT_N = config.mt.n;
  const size_t MT_K = config.mt.k;

  if (MT_M <= 0 || MT_N <= 0) return 1.0;

  // Calculate the full dimensions covered by the launched grid of tiles (spatial).
  const double launched_M =
      static_cast<double>(math::safe_ceil_div(M, MT_M)) * static_cast<double>(MT_M);
  const double launched_N =
      static_cast<double>(math::safe_ceil_div(N, MT_N)) * static_cast<double>(MT_N);

  // Calculate the full depth covered by the k-loop iterations (temporal).
  const double launched_K =
      static_cast<double>(math::safe_ceil_div(K, MT_K)) * static_cast<double>(MT_K);

  // The utilization is the ratio of the useful problem volume to the total scheduled volume.
  const double useful_volume   = static_cast<double>(M * N * K);
  const double launched_volume = launched_M * launched_N * launched_K;

  if (launched_volume < 1.0) return 1.0;  // Avoid division by zero for tiny/empty problems

  const double utilization = useful_volume / launched_volume;

  return utilization;
}

// calculate_work_utilization for the compute terms, which already charge whole MFMAs:
// an M or N narrower than one MFMA wastes nothing beyond what every kernel using that
// MFMA pays, so it counts as one MFMA wide.
static double calculate_compute_utilization(const problem_t& problem, const config_t& config) {
  const size_t MT_M = config.mt.m;
  const size_t MT_N = config.mt.n;
  const size_t MT_K = config.mt.k;

  if (MT_M <= 0 || MT_N <= 0) return 1.0;

  auto launched = [](size_t x, size_t tile) {
    return static_cast<double>(math::safe_ceil_div(x, tile)) * static_cast<double>(tile);
  };
  const double launched_M      = launched(problem.size.m, MT_M);
  const double launched_N      = launched(problem.size.n, MT_N);
  const double launched_volume = launched_M * launched_N * launched(problem.size.k, MT_K);
  if (launched_volume < 1.0) return 1.0;

  const double useful_M =
      std::min(launched_M, static_cast<double>(std::max(problem.size.m, config.mi.m)));
  const double useful_N =
      std::min(launched_N, static_cast<double>(std::max(problem.size.n, config.mi.n)));
  return useful_M * useful_N * static_cast<double>(problem.size.k) / launched_volume;
}

// Calculate the output utilization which is the ratio of the useful problem volume to the
// total scheduled volume.
double calculate_output_utilization(const problem_t& problem,
                                    const config_t& config,
                                    size_t vector_elems = 1) {
  const size_t M = problem.size.m;
  const size_t N = problem.size.n;

  const size_t MT_M = config.mt.m;
  const size_t MT_N = config.mt.n;

  if (MT_M <= 0 || MT_N <= 0) return 1.0;

  // Tiled coverage in M/N
  const double launched_M =
      static_cast<double>(math::safe_ceil_div(M, MT_M)) * static_cast<double>(MT_M);
  const double launched_N =
      static_cast<double>(math::safe_ceil_div(N, MT_N)) * static_cast<double>(MT_N);

  // Optional: model vectorization/alignment remainders (e.g., ld/st width)
  // This assumes vectors must be fully inside bounds; tail elements are scalarized.
  const size_t M_vec = (vector_elems > 1) ? math::safe_ceil_div(M, vector_elems) * vector_elems : M;
  const size_t N_vec = (vector_elems > 1) ? math::safe_ceil_div(N, vector_elems) * vector_elems : N;

  const double useful   = static_cast<double>(M_vec) * static_cast<double>(N_vec);
  const double launched = launched_M * launched_N;

  if (launched < 1.0) return 1.0;
  return useful / launched;
}

// Round element count up to a multiple of `transaction_bytes`, since the
// coalesced load width is not always a full 128-byte L1 line.
size_t round_elements_to_NB(size_t elements,
                            size_t element_size_bits,
                            size_t transaction_bytes) {
  if (element_size_bits == 0 || transaction_bytes == 0) return elements;
  auto round_up_mul             = [](size_t x, size_t m) { return (x + m - 1) / m * m; };
  const size_t transaction_bits = transaction_bytes * 8u;
  const size_t g                = std::gcd(element_size_bits, transaction_bits);
  const size_t E_block          = transaction_bits / g;
  return round_up_mul(elements, E_block);
}

/* ---------------------------------------------------------------------------------------- */
/* Misc. functions                                                                          */
/* ---------------------------------------------------------------------------------------- */
// WGM a gfx1250 launch without clusters walks tiles with, as
// ContractionSolution::calculateAutoWGM picks it: a fixed config.workgroup_mapping if set; a
// StreamK auto mapping (WGM 0, WGMXCC -1) on a nonzero launch grid takes
// select_workgroup_mapping on the solution's tile and hints; any other WGM 0 takes
// ceil(sqrt(N_CU / NUM_XCD)) of the whole device, whatever the problem's CU budget.  A config
// without TensileLite params declares no mapping and takes select_workgroup_mapping.  A
// cluster kernel is dispatched whole and bypasses WGM.  WGMXCC, chunk and split-K stay off.
// The pick builds a context_t, whose constructor predicts a WGM again; the selector gives its own
// context a config with a fixed mapping, which takes the cheap fixed branch below, so the pick
// never recurses.
static workgroup_mapping_t predict_workgroup_mapping_cdna5(const problem_t& problem,
                                                           const hardware_t& hardware,
                                                           const config_t& config,
                                                           size_t grid_m,
                                                           size_t grid_n,
                                                           size_t splitting_factor) {
  if (std::max<size_t>(config.cluster_dim.m, 1) * std::max<size_t>(config.cluster_dim.n, 1) > 1)
    return {0, 0, 1, 1};

  const tensile_params_t& tp = tparams(config);
  // The launch grid is nonzero exactly when the problem has tiles.
  const bool grid_nonzero = grid_m * grid_n * splitting_factor * problem.batch != 0;
  const bool selected     = !config.has_tensile_params() ||
                        (config.workgroup_mapping == 0 && tp.workgroup_mapping_xcc == -1 &&
                         config.stream_k > 0 && grid_nonzero);
  if (selected) {
    config_t host;
    host.mt                 = config.mt;
    host.cache_hints_a      = config.cache_hints_a;
    host.cache_hints_b      = config.cache_hints_b;
    host.tensile().tdm_inst = tp.tdm_inst;
    return {0, 0, 1, select_workgroup_mapping(problem, hardware, host, 0).wgm};
  }
  if (config.workgroup_mapping != 0) return {0, 0, 1, config.workgroup_mapping};
  const size_t num_xcd = std::max<size_t>(hardware.NUM_XCD, 1);
  return {0,
          0,
          1,
          static_cast<int>(std::ceil(std::sqrt(static_cast<double>(hardware.N_CU / num_xcd))))};
}

// Fast WGM prediction: mirrors select_workgroup_mapping's cheap paths, then
// evaluates L2 working set cost for the last XCD in the first timestep.  gfx1250 returns the
// WGM its kernels launch with (predict_workgroup_mapping_cdna5).
workgroup_mapping_t predict_workgroup_mapping(const problem_t& problem,
                                              const hardware_t& hardware,
                                              const config_t& config,
                                              size_t grid_m,
                                              size_t grid_n,
                                              size_t splitting_factor) {
  if (hardware.is_cdna5())
    return predict_workgroup_mapping_cdna5(
        problem, hardware, config, grid_m, grid_n, splitting_factor);

  // A TensileLite kernel without StreamK launches with its own mapping, as
  // ContractionSolution::calculateAutoWGM picks it: the fixed WorkGroupMapping, or
  // ceil(sqrt(N_CU / NUM_XCD)) for WGM 0.  Only a StreamK auto mapping is re-picked per problem.
  if (config.has_tensile_params() && config.stream_k == 0) {
    const size_t num_xcd = std::max<size_t>(hardware.NUM_XCD, 1);
    const int xcc        = tparams(config).workgroup_mapping_xcc;
    const int wgm        = (config.workgroup_mapping != 0)
                               ? config.workgroup_mapping
                               : static_cast<int>(std::ceil(
                                     std::sqrt(static_cast<double>(hardware.N_CU / num_xcd))));
    return {0, 0, (xcc == -1) ? num_xcd : static_cast<size_t>(std::max(xcc, 0)), wgm};
  }

  // Extract parameters
  const size_t batch = problem.batch;

  // Honor the caller's CU budget (problem.num_cus); 0 means use all CUs. Keeps
  // the predicted mapping consistent with the capped model (context.n_cu).
  const size_t N_CU    = resolve_num_cus(problem.num_cus, hardware.N_CU);
  const size_t NUM_XCD = hardware.NUM_XCD;

  const size_t MT_M = config.mt.m;
  const size_t MT_N = config.mt.n;

  const auto a_bytes = data_type_to_bytes(problem.a_dtype);
  const auto b_bytes = data_type_to_bytes(problem.b_dtype);

  // Set up parameters
  const size_t numMTs      = grid_m * grid_n;
  const size_t cus_per_xcd = N_CU / NUM_XCD;

  // Batch case
  if (batch > 1) {
    const size_t numMTs_total = numMTs * batch;
    if (numMTs == 1 || numMTs_total <= NUM_XCD)
      return {0, 0, 0, 1};
    const int32_t default_wgm = static_cast<int32_t>(std::ceil(std::sqrt(cus_per_xcd)));
    const int32_t wgm = (grid_m > 1 && grid_n > 1)
        ? std::min(default_wgm, static_cast<int32_t>(grid_n)) : 1;
    return {0, (cus_per_xcd / numMTs) * numMTs, NUM_XCD, wgm};
  }


  // Non-temporal
  const int nta = config.cache_hints_a;
  const int ntb = config.cache_hints_b;
  if (nta > 3 || ntb > 3) {
    bool use_wgmxcc   = (grid_m != 1 && grid_n != 1);
    size_t out_wgmxcc = use_wgmxcc ? NUM_XCD : 1;
    bool use_chunk =
        use_wgmxcc && ((numMTs < N_CU && numMTs % NUM_XCD == 0) || (numMTs % N_CU == 0));
    size_t out_chunk = use_chunk ? std::min(math::safe_ceil_div(numMTs, NUM_XCD), cus_per_xcd) : 0;

    if (nta > 3 && ntb < 4)
      return {0, out_chunk, out_wgmxcc, use_wgmxcc ? static_cast<int32_t>(grid_n) : 1};
    else if (nta < 4 && ntb > 3)
      return {0, out_chunk, out_wgmxcc, use_wgmxcc ? -static_cast<int32_t>(grid_m) : 1};
    else
      return {0, 0, NUM_XCD, 1};
  }

  // WGMXCC
  size_t out_wgmxcc;
  if (splitting_factor % NUM_XCD == 0)
    out_wgmxcc = 0;
  else if (numMTs <= NUM_XCD)
    out_wgmxcc = 0;
  else
    out_wgmxcc = NUM_XCD;

  // WGM shortcuts
  if (out_wgmxcc == 0 || grid_m == 1 || grid_n == 1) return {0, 0, out_wgmxcc, 1};

  // If the grid is large, use the square root of the number of CUs as the WGM.
  // Solution is not very sensitive to the WGM value in this case.
  const size_t grid_threshold = std::sqrt(N_CU);
  if (grid_m > grid_threshold && grid_n > grid_threshold)
    return {0, 0, out_wgmxcc, static_cast<int32_t>(std::ceil(std::sqrt(N_CU / NUM_XCD)))};

  size_t numWGsPerXCD = std::min(math::safe_ceil_div(numMTs, NUM_XCD), cus_per_xcd);
  // If there is enough work per L2 and the grid_n is small, use the grid_n as the WGM.
  if (numWGsPerXCD >= cus_per_xcd / 2 && grid_n <= 8)
    return {0, 0, out_wgmxcc, static_cast<int32_t>(grid_n)};

  // Build candidate list
  size_t wgm_cap = std::min(grid_n, numWGsPerXCD / 2);
  if (wgm_cap == 0) return {0, 0, out_wgmxcc, 1};

  // Bitmask of candidates: bit i set means i is a WGM candidate.
  // Drawback: cannot handle values more than 64.
  uint64_t cmask = 0;
  for (size_t v : {1, 4, 6})
    if (v <= wgm_cap) cmask |= (1ULL << v);
  for (size_t i = 1; i * i <= wgm_cap; ++i) {
    if (wgm_cap % i == 0) {
      cmask |= (1ULL << i);
      cmask |= (1ULL << (wgm_cap / i));
    }
  }

  // Evaluate L2 cost for last XCD in the first timestep
  const size_t total          = numMTs;
  const size_t last_xcd       = NUM_XCD - 2;
  const size_t group_size     = total >= NUM_XCD ? total / NUM_XCD : total;
  const size_t tiles_this_xcd = std::min(cus_per_xcd, group_size);
  const size_t start          = last_xcd * group_size;
  const size_t count          = (start < total) ? std::min(tiles_this_xcd, total - start) : 0;

  const double a_cost = static_cast<double>(MT_M) * a_bytes;
  const double b_cost = static_cast<double>(MT_N) * b_bytes;

  size_t best_wgm  = 1;
  double best_cost = std::numeric_limits<double>::max();
  for (uint64_t m = cmask; m; m &= m - 1) {
    size_t wgm_candidate = static_cast<size_t>(__builtin_ctzll(m));
    size_t slab_tiles    = grid_m * wgm_candidate;
    size_t first_slab    = start / slab_tiles;
    size_t last_slab     = (start + count - 1) / slab_tiles;
    size_t first_row     = (start % slab_tiles) / wgm_candidate;
    size_t last_row      = ((start + count - 1) % slab_tiles) / wgm_candidate;

    size_t unique_rows, unique_cols;
    if (first_slab == last_slab) {
      unique_rows = last_row - first_row + 1;
      unique_cols = (unique_rows > 1) ? wgm_candidate : std::min(count, wgm_candidate);
    } else {
      unique_rows = (last_slab - first_slab > 1)
                        ? grid_m
                        : std::min(grid_m, (grid_m - first_row) + (last_row + 1));
      unique_cols = std::min((last_slab - first_slab + 1) * wgm_candidate, grid_n);
    }
    unique_rows = std::min(unique_rows, grid_m);
    unique_cols = std::min(unique_cols, grid_n);

    double cost = unique_rows * a_cost + unique_cols * b_cost;
    if (cost < best_cost) {
      best_cost = cost;
      best_wgm  = wgm_candidate;
    }
  }

  return {0, 0, out_wgmxcc, static_cast<int32_t>(best_wgm)};
}

// Workgroups per cluster (Cs along M by Ck along N); 1 where the hardware has no clusters.
static size_t cluster_size(const hardware_t& hardware, const config_t& config) {
  if (!hardware.is_cdna5()) return 1;
  return std::max<size_t>(config.cluster_dim.m, 1) * std::max<size_t>(config.cluster_dim.n, 1);
}

// Clusters running at once: each is placed whole inside one shader engine (two per XCD).
static size_t clusters_per_wave(const hardware_t& hardware, size_t usable_cus, size_t cluster) {
  const size_t num_se     = std::max<size_t>(hardware.NUM_XCD * 2, 1);
  const size_t wgp_per_se = std::max<size_t>(usable_cus / num_se, 1);
  return std::max<size_t>(num_se * (wgp_per_se / std::max<size_t>(cluster, 1)), 1);
}

// Cs x Ck blocks of output tiles covering the grid; boundary blocks are padded.
static size_t cluster_blocks(const problem_t& problem, const config_t& config) {
  return math::safe_ceil_div(math::safe_ceil_div(problem.size.m, config.mt.m),
                             std::max<size_t>(config.cluster_dim.m, 1)) *
         math::safe_ceil_div(math::safe_ceil_div(problem.size.n, config.mt.n),
                             std::max<size_t>(config.cluster_dim.n, 1)) *
         std::max<size_t>(problem.batch, 1);
}

struct spatial_streamk_launch_t {
  size_t num_wgs;
  size_t tiles;
  reduction_t reduction;
};

// Static StreamK with a cluster runs TensileLite's spatial schedule
// (resolveClusteredStreamKSettings): each cluster works a K range of one block, and boundary
// blocks keep all their peers, which load and synchronize but own no output.  The grid chosen
// for the real tiles is re-cut into whole clusters over the padded blocks.  A whole-tile grid
// becomes whole blocks, and a parallel split keeps its split count per block while the
// resident WGs allow it.  Otherwise the tree schedule follows the uniform summation order
// hipBLASLt requests by default: every block takes the same number of K chunks, at least 8
// iterations each, or the blocks run whole, at most one cluster each.
static spatial_streamk_launch_t spatial_streamk_launch(const problem_t& problem,
                                                       const hardware_t& hardware,
                                                       const config_t& config,
                                                       size_t c,
                                                       size_t num_mts,
                                                       size_t grid,
                                                       reduction_t reduction) {
  const size_t blocks = cluster_blocks(problem, config);
  const size_t padded = blocks * c;
  if (grid == num_mts) return {padded, padded, reduction_t::tree};

  const size_t iters = std::max<size_t>(math::safe_ceil_div(problem.size.k, config.mt.k), 1);
  size_t budget      = grid;
  if (grid > num_mts)
    budget = (reduction == reduction_t::parallel) ? padded * std::min(grid / num_mts, iters)
                                                  : std::max(grid, padded);
  const size_t resident = hardware.N_CU * std::max<size_t>(config.occupancy, 1);
  const size_t clusters =
      std::max<size_t>(std::min({std::max(budget, c) / c, resident / c, blocks * iters}), 1);

  size_t splits = std::min(clusters / blocks, iters);
  if (reduction == reduction_t::parallel && splits >= 2)
    return {padded * splits, padded, reduction};
  if (clusters % blocks != 0)
    while (splits >= 2 && (iters % splits != 0 || iters / splits < 8)) --splits;
  if (splits >= 2) return {padded * splits, padded, reduction_t::tree};
  return {std::min(clusters, blocks) * c, padded, reduction_t::tree};
}

// Compute the launch parameters for the kernel.
std::tuple<reduction_t, size_t, size_t, size_t, size_t> compute_launch_parameters(
    const problem_t& problem,
    const hardware_t& hardware,
    const config_t& config,
    grid_selection_t grid_selection) {
  const size_t num_mts = streamk::compute_number_of_output_tiles(
      config.mt.m, config.mt.n, problem.size.m, problem.size.n, problem.batch);
  size_t num_wgs                 = num_mts;
  reduction_t reduction_strategy = reduction_t::none;

  if (config.stream_k > 0) {
    // A config that names its reduction keeps it (a handwritten kernel reduces in the kernel:
    // it has no separate reduction launch to select).
    reduction_strategy = (config.reduction_strategy != reduction_t::none)
                             ? config.reduction_strategy
                             : streamk::select_reduction(problem, hardware, config, grid_selection);
    auto config_with_reduction               = config;
    config_with_reduction.reduction_strategy = reduction_strategy;
    num_wgs = (config.launch_grid > 0)
                  ? config.launch_grid
                  : streamk::select_grid_size(problem, hardware, config_with_reduction, grid_selection);
  }

  // There are cases in which StreamK combines multiple output MTs and assigns to 1 WG.
  // That means, we artifically observe one full timesteps, but that is not what actually happens
  // under the hood. From a theoretical point of view, these distributions change all of the
  // computations in Origami. With current implementation, it is hard to capture that
  // behaviour analytically. So for now, if the num_wgs is less than the num_mts, we calculate
  // num_timesteps based on the num_mts. Otherwise, we use num_wgs to compute num_timesteps.
  // Usable CU count: derived from the problem's CU budget (problem.num_cus).
  const size_t usable_cus = resolve_num_cus(problem.num_cus, hardware.N_CU);
  size_t num_timesteps    = num_wgs > num_mts ? math::safe_ceil_div(num_wgs, usable_cus)
                                              : math::safe_ceil_div(num_mts, usable_cus);
  size_t scheduled_tiles  = num_mts;

  // Cluster kernels run in waves of whole clusters.  Static StreamK re-cuts its grid into the
  // spatial schedule, and a non-persistent kernel pads its grid to whole clusters; padded
  // workgroups exit at once but are charged their slot.
  const size_t c = cluster_size(hardware, config);
  if (c > 1 && config.stream_k == 3) {
    const auto spatial = spatial_streamk_launch(
        problem, hardware, config, c, num_mts, num_wgs, reduction_strategy);
    reduction_strategy = spatial.reduction;
    num_wgs            = spatial.num_wgs;
    scheduled_tiles    = spatial.tiles;
    const size_t wave  = std::min(num_wgs, clusters_per_wave(hardware, usable_cus, c) * c);
    num_timesteps      = math::safe_ceil_div(std::max(num_wgs, scheduled_tiles), wave);
  } else if (c > 1 && config.stream_k == 0) {
    num_timesteps = math::safe_ceil_div(cluster_blocks(problem, config),
                                        clusters_per_wave(hardware, usable_cus, c));
  }
  const size_t num_active_cus   = num_wgs < usable_cus ? num_wgs : usable_cus;
  const size_t splitting_factor = math::safe_ceil_div(num_wgs, scheduled_tiles);

  return std::make_tuple(
      reduction_strategy, num_wgs, num_active_cus, num_timesteps, splitting_factor);
}

// Check if MT fits in LDS
bool check_lds_capacity(const hardware_t& hardware,
                        const dim3_t& mt,
                        const data_type_t& a_dtype,
                        const data_type_t& b_dtype) {
  const auto a_loads_in_bytes = mt.mk() * data_type_to_bytes(a_dtype);
  const auto b_loads_in_bytes = mt.nk() * data_type_to_bytes(b_dtype);
  const auto LDS_usage        = a_loads_in_bytes + b_loads_in_bytes;

  return LDS_usage <= hardware.lds_capacity;
}

// Compute limited achievable memory bandwidth based on active CUs
double compute_mem_bw_from_occupancy(const hardware_t& hardware, size_t num_active_cus) {
  if (num_active_cus > hardware.N_CU) return 1.0;

  // gfx1250's quadratic is in WGPs of the part it was fit on; other parts reach the same
  // fraction of their peak at the same fraction of their CUs.
  double CUs = static_cast<double>(num_active_cus);
  if (hardware.is_cdna5() && hardware.N_CU > 0)
    CUs = CUs * heuristic_defaults_t::GFX1250_BW_FIT_WGPS / static_cast<double>(hardware.N_CU);
  const double bw_limited = std::get<0>(hardware.mem_bw_per_wg_coefficients) * CUs * CUs +
                            std::get<1>(hardware.mem_bw_per_wg_coefficients) * CUs +
                            std::get<2>(hardware.mem_bw_per_wg_coefficients);
  return std::min(bw_limited, 1.0);
}

// Map a linear workgroup ID to 4D tile coordinates (k, m, n, b).
dim4_t wgm_to_grid(const dim4_t& grid, const workgroup_mapping_t& wgm_mapping, size_t id) {
  // Dispatch layout (outermost to innermost): batch -> MN slabs -> K splits.
  // WGM > 0 (row-major): slabs of WGM columns, M varies fastest within each slab.
  // WGM < 0 (col-major): slabs of |WGM| rows, N varies fastest within each slab.
  // Negative WGM is equivalent to transposing M/N, applying row-major, and swapping back.

  // Extract parameters
  const size_t wgmxcc     = wgm_mapping.wgmxcc;
  const size_t slab_width = static_cast<size_t>(std::abs(wgm_mapping.wgm));
  const bool col_major    = wgm_mapping.wgm < 0;

  // WGMXCC: remap dispatch ID so consecutive IDs land on the same XCD.
  if (wgmxcc > 1) {
    const size_t total      = grid.total();
    const size_t group_size = total / wgmxcc;
    id                      = (id / wgmxcc) + (id % wgmxcc) * group_size;
    if (id >= total) id = total - 1;
  }

  // For col-major, swap M and N so the same slab logic applies.
  const size_t g_m = col_major ? grid.n : grid.m;
  const size_t g_n = col_major ? grid.m : grid.n;

  dim4_t tile;
  const size_t tiles_per_batch = grid.mnk();
  tile.b                       = id / tiles_per_batch;
  const size_t within_batch    = id % tiles_per_batch;
  const size_t mn_linear       = within_batch / grid.k;
  tile.k                       = within_batch % grid.k;

  // Decode MN slab position from the linear MN index.
  if (slab_width == 0) {
    tile.m = 0;
    tile.n = 0;
    return tile;
  }
  const size_t tiles_per_slab      = g_m * slab_width;
  const size_t num_full_slabs      = g_n / slab_width;
  const size_t full_slabs_coverage = num_full_slabs * tiles_per_slab;

  size_t out_m, out_n;
  if (mn_linear < full_slabs_coverage) {
    const size_t slab_idx       = mn_linear / tiles_per_slab;
    const size_t offset_in_slab = mn_linear % tiles_per_slab;
    out_m                       = offset_in_slab / slab_width;
    out_n                       = slab_idx * slab_width + offset_in_slab % slab_width;
  } else {
    const size_t remainder_width = g_n - num_full_slabs * slab_width;
    if (remainder_width == 0) {
      out_m = g_m - 1;
      out_n = g_n - 1;
    } else {
      const size_t offset_in_remainder = mn_linear - full_slabs_coverage;
      out_m                            = offset_in_remainder / remainder_width;
      out_n = num_full_slabs * slab_width + offset_in_remainder % remainder_width;
    }
  }

  // Swap back for col-major.
  tile.m = col_major ? out_n : out_m;
  tile.n = col_major ? out_m : out_n;
  return tile;
}

// Count unique tile coordinates (k, m, n, b) touched by a contiguous range of
// workgroup IDs in raw dispatch order (no WGMXCC).
// Negative wgm means column-major (N varies fastest), handled by swapping M/N.
dim4_t count_unique_range(const dim4_t& grid, int wgm, size_t start, size_t count) {
  const bool col_major = wgm < 0;
  dim4_t unique;
  const size_t end             = start + count - 1;
  const size_t tiles_per_batch = grid.mnk();

  // First find the batch index.
  const size_t first_batch = start / tiles_per_batch;
  const size_t last_batch  = end / tiles_per_batch;
  unique.b                 = std::min(last_batch - first_batch + 1, grid.b);

  // Next find the K-split index. If the range stays within one MN tile and one batch,
  // only a subset of K-splits are touched; otherwise all K-splits are covered.
  const size_t first_within_batch = start % tiles_per_batch;
  const size_t last_within_batch  = end % tiles_per_batch;
  const size_t first_mn           = first_within_batch / grid.k;
  const size_t last_mn            = last_within_batch / grid.k;
  if (first_mn == last_mn && unique.b == 1) {
    unique.k = std::min((last_within_batch % grid.k) - (first_within_batch % grid.k) + 1, grid.k);
  } else {
    unique.k = grid.k;
  }

  // Early exit: if multiple batches or all MN tiles are covered:
  const size_t num_mn_tiles = math::safe_ceil_div(count, grid.k);
  if (unique.b > 1 || num_mn_tiles >= grid.mn()) {
    unique.m = grid.m;
    unique.n = grid.n;
    return unique;
  }

  // For col-major (negative WGM), swap M/N so the same slab logic applies.
  const size_t g_m     = col_major ? grid.n : grid.m;
  const size_t g_n     = col_major ? grid.m : grid.n;
  const size_t abs_wgm = static_cast<size_t>(std::abs(wgm));

  const size_t slab_width = std::min(abs_wgm, g_n);
  if (slab_width == 0) {
    unique.m = 0;
    unique.n = 0;
    return unique;
  }
  const size_t tiles_per_slab      = g_m * slab_width;
  const size_t num_full_slabs      = g_n / slab_width;
  const size_t full_slabs_coverage = num_full_slabs * tiles_per_slab;
  const size_t remainder_width     = g_n - num_full_slabs * slab_width;

  size_t first_fast, first_slow;
  if (first_mn < full_slabs_coverage) {
    size_t offset = first_mn % tiles_per_slab;
    first_fast    = offset / slab_width;
    first_slow    = (first_mn / tiles_per_slab) * slab_width + offset % slab_width;
  } else if (remainder_width > 0) {
    size_t offset = first_mn - full_slabs_coverage;
    first_fast    = offset / remainder_width;
    first_slow    = num_full_slabs * slab_width + offset % remainder_width;
  } else {
    first_fast = g_m - 1;
    first_slow = g_n - 1;
  }

  size_t last_fast, last_slow;
  if (last_mn < full_slabs_coverage) {
    size_t offset = last_mn % tiles_per_slab;
    last_fast     = offset / slab_width;
    last_slow     = (last_mn / tiles_per_slab) * slab_width + offset % slab_width;
  } else if (remainder_width > 0) {
    size_t offset = last_mn - full_slabs_coverage;
    last_fast     = offset / remainder_width;
    last_slow     = num_full_slabs * slab_width + offset % remainder_width;
  } else {
    last_fast = g_m - 1;
    last_slow = g_n - 1;
  }

  size_t unique_fast, unique_slow;
  const size_t first_slab = first_slow / slab_width;
  const size_t last_slab  = last_slow / slab_width;
  if (first_slab == last_slab) {
    unique_fast = last_fast - first_fast + 1;
    const size_t actual_slab_w =
        std::min((first_slab + 1) * slab_width, g_n) - first_slab * slab_width;
    unique_slow = (unique_fast > 1) ? actual_slab_w : (last_slow - first_slow + 1);
  } else {
    unique_fast =
        (last_slab - first_slab > 1) ? g_m : std::min(g_m, (g_m - first_fast) + (last_fast + 1));

    // Account for partial slab occupancy at boundaries instead of taking the
    // full bounding-box span from first_slab start to last_slab end.
    const size_t first_slab_w =
        std::min((first_slab + 1) * slab_width, g_n) - first_slab * slab_width;
    const size_t last_slab_w = std::min((last_slab + 1) * slab_width, g_n) - last_slab * slab_width;
    const size_t first_in_slab = first_slow - first_slab * slab_width;
    const size_t last_in_slab  = last_slow - last_slab * slab_width;

    // First slab: if >1 M-row remains, all N columns are visited; otherwise only the tail.
    const size_t n_first = (first_fast < g_m - 1) ? first_slab_w : (first_slab_w - first_in_slab);
    // Last slab: if >1 M-row is used, all N columns are visited; otherwise only the head.
    const size_t n_last = (last_fast > 0) ? last_slab_w : (last_in_slab + 1);
    // Middle slabs are fully covered.
    const size_t n_mid =
        (last_slab > first_slab + 1) ? (last_slab - first_slab - 1) * slab_width : 0;

    unique_slow = std::min(n_first + n_mid + n_last, g_n);
  }

  unique_fast = std::min(unique_fast, g_m);
  unique_slow = std::min(unique_slow, g_n);

  // Swap back for col-major.
  unique.m = col_major ? unique_slow : unique_fast;
  unique.n = col_major ? unique_fast : unique_slow;
  return unique;
}

// Count unique tiles for a specific XCD during a specific timestep.
// With wgmxcc: XCD x sees cus_per_xcd consecutive tiles in raw dispatch order.
// Without wgmxcc: XCD x gets every num_xcd-th tile (round-robin), so the tiles
// are strided — we compute unique k/m/n/b analytically for the strided set.
dim4_t count_unique_tiles(const dim4_t& grid,
                          const workgroup_mapping_t& wgm_mapping,
                          size_t N_CU,
                          size_t num_xcd,
                          size_t xcd_id,
                          size_t timestep_id) {
  // wgmxcc is either num_xcd (contiguous blocks) or 0 (round-robin).
  //
  // Contiguous (wgmxcc = num_xcd):
  // Each XCD gets a contiguous block of total/num_xcd tiles in dispatch order.
  // Round-robin (wgmxcc = 0):
  // Happens when splitting_factor % num_xcd == 0 (or tiny grids).
  // XCD x gets tiles x, x+num_xcd, x+2*num_xcd, ...
  // Since grid.k is a multiple of num_xcd, gcd(stride, grid.k) = num_xcd,
  // so mn_stride = 1: MN tiles are visited consecutively (only K is strided).
  // This is equivalent to a contiguous range in a grid with reduced K.

  if (N_CU == 0 || num_xcd == 0 || grid.m == 0 || grid.n == 0 || grid.k == 0) return {0, 0, 0, 0};

  const int signed_wgm       = wgm_mapping.wgm;
  const size_t total         = grid.total();
  const size_t cus_per_xcd   = N_CU / num_xcd;
  const size_t tiles_per_xcd = total / num_xcd;
  const size_t tiles_per_ts  = std::min(cus_per_xcd, tiles_per_xcd);

  if (wgm_mapping.wgmxcc > 1) {
    const size_t xcd_base = xcd_id * tiles_per_xcd;
    const size_t start    = xcd_base + timestep_id * tiles_per_ts;
    const size_t remaining =
        (start < xcd_base + tiles_per_xcd) ? xcd_base + tiles_per_xcd - start : 0;
    const size_t count = std::min(tiles_per_ts, remaining);
    if (count == 0) return {0, 0, 0, 0};
    return count_unique_range(grid, signed_wgm, start, count);
  }

  // Round-robin: XCD x gets tiles x, x+num_xcd, x+2*num_xcd, ...
  const size_t stride     = num_xcd;
  const size_t first_tile = timestep_id * N_CU + xcd_id;
  if (first_tile >= total) return {0, 0, 0, 0};
  const size_t count = std::min(cus_per_xcd, (total - first_tile + stride - 1) / stride);
  if (count == 0) return {0, 0, 0, 0};

  // When grid.k >= num_xcd (split-K with splitting_factor % num_xcd == 0),
  // gcd(stride, grid.k) = num_xcd, so mn_stride = 1: MN tiles are consecutive.
  // Treat as contiguous range in a reduced-K grid.
  if (grid.k >= num_xcd) {
    const size_t k_per_xcd     = math::safe_ceil_div(grid.k, num_xcd);
    const dim4_t reduced_grid  = {k_per_xcd, grid.m, grid.n, grid.b};
    const size_t reduced_total = reduced_grid.total();
    const size_t rs            = timestep_id * tiles_per_ts;
    const size_t rcount =
        std::min(tiles_per_ts, (rs < reduced_total) ? reduced_total - rs : static_cast<size_t>(0));
    if (rcount == 0) return {0, 0, 0, 0};
    dim4_t unique = count_unique_range(reduced_grid, signed_wgm, rs, rcount);
    unique.k      = std::min(unique.k, k_per_xcd);
    return unique;
  }

  // Small grid (numMTs <= num_xcd): stride jumps across batches.
  // Use GCD-based analysis since MN tiles are strided, not consecutive.
  const size_t tiles_per_batch = grid.mnk();
  const size_t mn              = grid.mn();
  dim4_t unique;

  const size_t gcd_k = std::gcd(stride, grid.k);
  unique.k           = std::min(count, grid.k / gcd_k);

  const size_t mn_stride = stride / gcd_k;
  const size_t gcd_mn    = std::gcd(mn_stride, mn);
  size_t unique_mn       = std::min(count / unique.k, mn / gcd_mn);
  if (unique_mn == 0 && count > 0) unique_mn = 1;

  // count unique batches from strided tile IDs.
  {
    size_t prev_b         = SIZE_MAX;
    size_t unique_batches = 0;
    for (size_t i = 0; i < count; ++i) {
      size_t b = (first_tile + i * stride) / tiles_per_batch;
      if (b != prev_b) {
        ++unique_batches;
        prev_b = b;
      }
    }
    unique.b = std::min(unique_batches, grid.b);
  }

  // With small grids (numMTs < num_xcd), unique_mn is tiny — direct computation is fast.
  if (unique_mn >= mn) {
    unique.m = grid.m;
    unique.n = grid.n;
  } else if (signed_wgm == 0) {
    unique.m = 0;
    unique.n = 0;
  } else {
    unique.m = std::min(unique_mn, grid.m);
    unique.n = std::min(unique_mn, grid.n);
  }
  return unique;
}

// Count unique tiles for an entire timestep (all XCDs combined).
dim4_t count_unique_tiles_timestep(const dim4_t& grid,
                                   const workgroup_mapping_t& wgm_mapping,
                                   size_t N_CU,
                                   size_t timestep_id) {
  const size_t total = grid.total();
  const size_t start = timestep_id * N_CU;
  const size_t count = std::min(N_CU, total > start ? total - start : static_cast<size_t>(0));

  return count_unique_range(grid, wgm_mapping.wgm, start, count);
}

/* ---------------------------------------------------------------------------------------- */
/* First-wave footprint on one L2 domain                                                    */
/* ---------------------------------------------------------------------------------------- */
// Share of a wave's keys (A rows or B columns of one K split and batch) that domain 0 requests,
// when each key has n ids `stride` apart in each of `slabs` slabs `slab_ids` apart, at a random
// phase of the dispatch cycle: domain 0 owns `on` consecutive XCDs of every `period`, and a key
// is requested once one of its ids lands there.  The ids fall on at most period / gap phases,
// gap = gcd of the period and the strides in use.
static double domain_key_share(size_t n,
                               size_t stride,
                               size_t slabs,
                               size_t slab_ids,
                               size_t on,
                               size_t period) {
  if (on >= period || n == 0 || slabs == 0) return 1.0;
  size_t gap = period;
  if (n > 1) gap = std::gcd(gap, stride);
  if (slabs > 1) gap = std::gcd(gap, slab_ids);
  const size_t phases  = std::min(n * slabs, period / gap);
  const size_t covered = on + (phases - 1) * std::min(gap, on);
  return std::min(static_cast<double>(covered) / static_cast<double>(period), 1.0);
}

cache_hit_rates_t estimate_l2_hit_cdna5(const problem_t& problem,
                                        const hardware_t& hardware,
                                        const config_t& config,
                                        const context_t& context,
                                        double* unique_bytes) {
  if (unique_bytes) *unique_bytes = 0.0;
  int wgm = context.wgm.wgm;
  const size_t n_cu   = std::max<size_t>(context.n_cu, 1);
  const size_t grid_m = std::max<size_t>(context.grid_m, 1);
  const size_t grid_n = std::max<size_t>(context.grid_n, 1);
  const size_t splits = std::max<size_t>(context.splitting_factor, 1);
  const size_t batch  = std::max<size_t>(problem.batch, 1);
  const size_t cs     = std::max<size_t>(config.cluster_dim.m, 1);
  const size_t ck     = std::max<size_t>(config.cluster_dim.n, 1);
  const operand_traffic_t& traffic = context.traffic;
  const double l2_capacity         = static_cast<double>(hardware.l2_domain_capacity());

  // A cluster is dispatched whole and bypasses WGM: cluster ids walk the cluster grid M-first,
  // one column-major slab spanning every cluster row, each cluster covering (on average)
  // grid_m / cx_n rows and grid_n / cy_n columns.
  dim4_t grid         = {splits, grid_m, grid_n, batch};
  size_t wave         = std::min(grid.total(), n_cu);
  double rows_per_wg  = 1.0;
  double cols_per_wg  = 1.0;
  if (cs * ck > 1) {
    const size_t cx_n = math::safe_ceil_div(grid_m, cs);
    const size_t cy_n = math::safe_ceil_div(grid_n, ck);
    grid              = {1, cx_n, cy_n, batch};
    wgm               = -static_cast<int>(cx_n);
    wave              = std::min({cx_n * cy_n * batch,
                                  clusters_per_wave(hardware, n_cu, cs * ck),
                                  std::max<size_t>(context.num_wgs / (cs * ck), 1)});
    rows_per_wg       = static_cast<double>(grid_m) / static_cast<double>(cx_n);
    cols_per_wg       = static_cast<double>(grid_n) / static_cast<double>(cy_n);
  }
  if (wave == 0 || grid.k == 0 || grid.m == 0 || grid.n == 0 || grid.b == 0) return {};
  if (wgm == 0) wgm = 1;
  // Dispatch rotates the XCDs, so domain 0 runs the ids whose residue lies in [first, first + on)
  // (mod period), first = the first id that lands on XCD 0.
  const size_t period = std::max<size_t>(hardware.NUM_XCD, 1);
  const size_t on     = std::min(hardware.xcd_per_l2_domain(), period);
  const size_t first  = (period - hardware.dispatch_xcd(0)) % period;
  const size_t tail   = wave % period;
  const size_t wrap   = first + on > period ? first + on - period : 0;
  const size_t in_tail =
      std::min(tail > first ? tail - first : 0, on - wrap) + std::min(tail, wrap);
  double requests = static_cast<double>(wave / period * on + in_tail);
  if (!(requests > 0.0)) return {};

  // A slab row (an A row; a B column for column-major slabs) is `width` consecutive tiles in
  // every slab the wave reaches, and a slab column one tile per slab row of a single slab;
  // K splits interleave each tile's ids.
  const bool col_major  = wgm < 0;
  const dim4_t unique   = count_unique_range(grid, wgm, 0, wave);
  const size_t g_rows   = col_major ? grid.n : grid.m;
  const size_t g_cols   = col_major ? grid.m : grid.n;
  const size_t width    = std::min<size_t>(std::abs(wgm), g_cols);
  const size_t mn_tiles = math::safe_ceil_div(wave, grid.k);
  const size_t slab_rows =
      std::min(std::max<size_t>(math::safe_ceil_div(mn_tiles, width), 1), g_rows);
  const size_t slabs =
      std::min(math::safe_ceil_div(mn_tiles, g_rows * width), math::safe_ceil_div(g_cols, width));
  const double row_share = domain_key_share(
      std::min(width, mn_tiles), grid.k, slabs, g_rows * width * grid.k, on, period);
  const double col_share = domain_key_share(slab_rows, width * grid.k, 1, 0, on, period);
  const double planes    = static_cast<double>(unique.k * unique.b);
  const double a_share   = col_major ? col_share : row_share;
  const double b_share   = col_major ? row_share : col_share;
  double a_unique = std::min(planes * static_cast<double>(unique.m) * a_share, requests);
  double b_unique = std::min(planes * static_cast<double>(unique.n) * b_share, requests);
  // A cluster workgroup covers several tiles.
  requests *= rows_per_wg * cols_per_wg;
  a_unique *= rows_per_wg;
  b_unique *= cols_per_wg;

  // A request hits when another workgroup of the domain already brought its tile, and the
  // domain keeps the share of the footprint that fits its L2.
  const double a_load = a_unique * traffic.a_iter_bytes;
  const double b_load = b_unique * traffic.b_iter_bytes;
  const double load   = a_load + b_load;
  if (unique_bytes) *unique_bytes = load;
  auto hit = [&](double tiles, double own, double other) {
    if (!(own > 0.0)) return 0.0;
    const double residency = std::min(l2_capacity / (own + other * own / load), 1.0);
    return residency * std::max(1.0 - tiles / requests, 0.0);
  };
  return {hit(a_unique, a_load, b_load), hit(b_unique, b_load, a_load), 0.0, 0.0};
}

/* ---------------------------------------------------------------------------------------- */
/* Compute-related functions                                                                */
/* ---------------------------------------------------------------------------------------- */
// Compute the number of matrix instructions required to compute a single MT_MXMT_NXMT_K tile.
size_t compute_number_matrix_instructions(dim3_t mt, dim3_t mi) {
  // Compute the number of Matrix Instructions required in each dim.
  size_t num_m_instrs = math::safe_ceil_div(mt.m, mi.m);
  size_t num_n_instrs = math::safe_ceil_div(mt.n, mi.n);
  size_t num_k_instrs = math::safe_ceil_div(mt.k, mi.k);

  // Total number of matrix instructions.
  size_t num_matrix_instrs = num_m_instrs * num_n_instrs * num_k_instrs;

  return num_matrix_instrs;
}

// Compute arithmic intensity
double arithmetic_intensity(double m, double n, double k, double bytes_per_element) {
  // Numerator: 2.0 * m * n * k
  // Denominator: (m*n + n*k + m*k) * bytes_per_element
  double numerator   = 2.0 * m * n * k;
  double denominator = (m * n + n * k + m * k) * bytes_per_element;

  if (denominator == 0) return 0.0;
  return numerator / denominator;
}

// Computes Emulated arithmetic intensity for TF32 (assumes 3xBF16).
double emulated_tf32_arithmetic_intensity(double m, double n, double k, double bytes_per_element) {
  // Numerator: 3.0 * 2.0 * m * n * k
  // Denominator: (m*n + n*k + m*k) * bytes_per_element
  double numerator   = 3.0 * 2.0 * m * n * k;
  double denominator = (m * n + n * k + m * k) * bytes_per_element;

  if (denominator == 0) return 0.0;
  return numerator / denominator;
}

// The part of one DepthU iteration a single wave works on.  Each of the
// wave_group_m x wave_group_n waves of a LocalSplitU group owns
// MT_M/wave_group_m x MT_N/wave_group_n of the tile, and each of the
// local_split_u groups takes MT_K/local_split_u of the iteration's K.
static dim3_t compute_wave_share(const config_t& config) {
  const auto& tp = tparams(config);
  return {config.mt.m / static_cast<size_t>(std::max(tp.wave_group_m, 1)),
          config.mt.n / static_cast<size_t>(std::max(tp.wave_group_n, 1)),
          config.mt.k / static_cast<size_t>(std::max(tp.local_split_u, 1))};
}

// Compute cvt overhead in x1 tf32 emulation
// TODO: We can generalize the same routine to cover more GEMMs that perform conversion
double compute_cvt_overhead_x1(const problem_t& problem,
                               const hardware_t& hardware,
                               const config_t& config) {
  // In X1 TF32 GEMMs, we do:
  // v_cvt_pk_bf16_f32  (convert/pack fp32 to bf16)
  // v_cvt_pk_bf16_f32  (convert/pack fp32 to bf16)
  // ds_write_b64
  // That is, the extra instructions that we need to account for are the two cvt_pk ops
  // per wavefront tile

  // However, these extra ops should not be added up to the overal tile latency becuase
  // they can be run in parallel to Matix and Memory operations (given they are not dependent).
  // So, We should ideally take L_tile = max{Mem, Comp, Vec (cvt latencies)}.
  // Since, Vec latency is not modeled yet, we somehow model that into the current logic
  // by scaling according to MFMA latencies and putting some heuristics to model the fact
  // that these vector operations can be hidden (read interleaved) with the other memory
  // or MFMA instructions.

  // --- Shorthands -----------------------------------------------------------
  const double MI_M = static_cast<double>(config.mi.m);
  const double MI_N = static_cast<double>(config.mi.n);
  const double MI_K = static_cast<double>(config.mi.k);

  const auto a_bytes = data_type_to_bytes(problem.a_dtype);
  const auto b_bytes = data_type_to_bytes(problem.b_dtype);

  const dim3_t wave        = compute_wave_share(config);
  const double wave_tile_m = static_cast<double>(wave.m);
  const double wave_tile_n = static_cast<double>(wave.n);
  const double wave_tile_k = static_cast<double>(wave.k) / MI_K;

  // MFMA count
  const double N_MI     = (wave_tile_m / MI_M) * (wave_tile_n / MI_N) * wave_tile_k;
  const double num_mfma = 1.0 * N_MI;
  // Cycle scale per MI
  const double L_MI        = hardware.get_mi_latency(MI_M, MI_N, MI_K, problem.mi_dtype);

  // 2) Bytes (per K-slice), using ceil-div to whole bytes
  const double bytesA = wave_tile_m * wave.k * static_cast<double>(a_bytes);
  const double bytesB = wave_tile_n * wave.k * static_cast<double>(b_bytes);

  // 3) Modeled transfer quanta (LDS->VGPR transfer width)
  //      dsA = bytesA / (LDS_XFER * MI_M)
  //      dsB = bytesB / (LDS_XFER * MI_N)
  //      GR  = dsA  (global->LDS modeled equal to A-side DS)
  constexpr double lds_xfer = static_cast<double>(heuristic_defaults_t::LDS_XFER_BYTES);
  const double dsA = (bytesA / lds_xfer) / MI_M;  // LDS->VGPR for A
  const double dsB = (bytesB / lds_xfer) / MI_N;  // LDS->VGPR for B
  const double GR  = dsA;                         // Global->LDS reads
  const double LR  = dsA + dsB;                   // total DS->VGPR

  // 5) Exposed vs hidden CVT
  // spare MFMA
  const double spare_mfma = std::max(0.0, num_mfma - LR - GR);
  // 2 cvt per each ds_write (this for SS_BSS -- should be revised for other datatypes)
  // Each cvt occupies the SIMD for one vector-ALU instruction (4 clocks for wave64
  // on SIMD16). It is scaled by the MI Latency
  // Note: change 16.0 based on mi_data_type if we want to generalize this for all
  // casting GEMMs.
  const double cvt =
      (2.0 * static_cast<double>(kernel_valu_cycles(hardware, config)) / 16.0 * L_MI) * LR;
  // cvt ops are interleaved in main loop and don't stall matrix or memory units.
  // Heuristically, we set
  const double H        = (8.0 / 16.0 * L_MI) * spare_mfma + (4.0 / 16.0) * L_MI * (LR + GR);
  const double overhead = std::max(cvt - H, 0.0);

  return overhead;
}

// The type A has in LDS. A kernel writes A to LDS as it reads it, unless it converts it in
// between: a W4A16 kernel dequantizes its int4 A between the global read and the LDS write, so
// the tile sits in LDS (and is read from it) as the MI type. Any other quantized-A scheme
// (W4A8, ...) belongs here.
data_type_t lds_dtype_a(const problem_t& problem, const hardware_t& hardware) {
  return is_w4a16(problem, hardware) ? problem.mi_dtype : problem.a_dtype;
}

// W4A16 dequantize cost per MT_MxMT_NxMT_K iteration, in the cycles of
// compute_mt_compute_latency. Every workgroup expands its MT_M x MT_K int4 A tile into the MI
// type after the global read, with VALU instructions that issue on the SIMDs that run the MIs
// (RDNA has no separate matrix pipe), so the cost adds to the MI time rather than hiding under
// it. The A tile is expanded once per output tile, so a wider N tile spreads it over more MI
// work. The instructions are counted in the kernels and, like the MIs, issue on any of the
// CU's SIMDs. Only for W4A16 problems: the caller checks is_w4a16.
static double compute_w4a16_dequant_latency(const problem_t& problem,
                                            const hardware_t& hardware,
                                            const config_t& config) {
  assert(is_w4a16(problem, hardware));
  using D                = w4a16_params_t;
  const bool bf16        = problem.mi_dtype == data_type_t::BFloat16;
  const bool dot2        = config.mi.m == 1 && config.mi.n == 1 && config.mi.k == 64;
  const double per_elem  = dot2 ? (bf16 ? D::BF16_DOT2_DEQUANT_VALU_PER_ELEM : D::F16_DOT2_DEQUANT_VALU_PER_ELEM)
                                : (bf16 ? D::BF16_DEQUANT_VALU_PER_ELEM : D::F16_DEQUANT_VALU_PER_ELEM);
  constexpr double lanes = 32.0;  // wave32: one VALU instruction covers 32 elements
  return static_cast<double>(config.mt.m) * static_cast<double>(config.mt.k) * per_elem / lanes /
         static_cast<double>(hardware.parallel_mi_cu);
}

// Compute cvt overhead in tf32 emulation
double compute_cvt_overhead(const problem_t& problem,
                            const hardware_t& hardware,
                            const config_t& config) {
  // Wavefront tile sizes
  const dim3_t wave        = compute_wave_share(config);
  const double wave_tile_m = static_cast<double>(wave.m);
  const double wave_tile_n = static_cast<double>(wave.n);
  const double wave_tile_k = static_cast<double>(wave.k) / static_cast<double>(config.mi.k);

  // MFMA count and cycles
  const double N_MI = (wave_tile_m / config.mi.m) * (wave_tile_n / config.mi.n) * wave_tile_k;

  // TF32 emu: 3× BF16 MI issue slots
  const double num_mfma = 3.0 * static_cast<double>(N_MI);

  // Cycle scale per MI (use BF16 MI latency as the basic timing quantum)
  const double L_MI_bf16 =
      hardware.get_mi_latency(config.mi.m, config.mi.n, config.mi.k, data_type_t::BFloat16);

  // 2) Bytes (per K-slice), using ceil-div to whole bytes
  auto a_bytes = data_type_to_bytes(problem.a_dtype);
  auto b_bytes = data_type_to_bytes(problem.b_dtype);

  const double bytesA = static_cast<double>(wave_tile_m) * wave.k * a_bytes;
  const double bytesB = static_cast<double>(wave_tile_n) * wave.k * b_bytes;

  // 3) Modeled transfer quanta (LDS->VGPR transfer width)
  //      dsA = bytesA / (LDS_XFER * MI_M)
  //      dsB = bytesB / (LDS_XFER * MI_N)
  //      GR  = dsA  (global->LDS modeled equal to A-side DS)
  constexpr double lds_xfer = static_cast<double>(heuristic_defaults_t::LDS_XFER_BYTES);
  const double dsA = (bytesA / lds_xfer) / static_cast<double>(config.mi.m);  // LDS->VGPR for A
  const double dsB = (bytesB / lds_xfer) / static_cast<double>(config.mi.n);  // LDS->VGPR for B
  const double GR  = dsA;                                                  // Global->LDS reads
  const double LR  = dsA + dsB;                                            // total DS->VGPR

  // 4) Heuristic weights, scaled to MI latency (calibrated at L_MI_bf16 == 16 to
  //    A = 26 vector-ALU instructions, B = 8 and C = 4 cycles).
  // CVT per LR-sized chunk (DS->VGPR).
  const double A =
      (26.0 / 16.0) * L_MI_bf16 * static_cast<double>(kernel_valu_cycles(hardware, config));
  const double B = (8.0 / 16.0) * L_MI_bf16;    // hidden per spare MFMA slot
  const double C = (4.0 / 16.0) * L_MI_bf16;    // hidden per (LR+GR) slot

  // 5) Exposed vs hidden CVT
  const double spare_mfma = std::max(0.0, num_mfma - LR - GR);
  const double cvt        = A * dsA;                         // only DS->VGPR contributes CVT
  const double H          = B * spare_mfma + C * (LR + GR);  // hidden cycles
  const double overhead   = std::max(cvt - H, 0.0);

  return overhead;
}

// Determine the compute latency per MT_MxMT_NxMT_K Macro Tile (L_MT).
double compute_mt_compute_latency(const problem_t& problem,
                                  const hardware_t& hardware,
                                  const config_t& config) {
  // Compute the number of matrix instructions
  size_t N_MI = compute_number_matrix_instructions(config.mt, config.mi);
  // Latency of a single MT_MxMT_NxMT_k tile is the latency of one MI multiplied by
  // number of MI per MT_MxMT_NxMT_k.
  const double L_MI = hardware.get_mi_latency(config.mi.m, config.mi.n, config.mi.k, problem.mi_dtype);

  return L_MI * static_cast<double>(N_MI);
}

double compute_local_read_latency(const problem_t& problem,
                                  const hardware_t& hardware,
                                  const config_t& config,
                                  bool full_width) {
  const auto& tp    = tparams(config);
  const double wg_m = std::max(1.0, static_cast<double>(tp.wave_group_m));
  const double wg_n = std::max(1.0, static_cast<double>(tp.wave_group_n));
  const double mt_k = static_cast<double>(config.mt.k);
  // A lane's LDS access occupies a whole bank, so a read narrower than one bank
  // (e.g. a VW=1 16-bit read) still costs a full bank slot.
  constexpr double lds_bank_bytes = 4.0;

  auto operand_bytes = [&](double mt_x,
                           double wave_rereads,
                           data_type_t dtype,
                           bool direct_to_vgpr,
                           int unroll_major,
                           bool default_unroll_major,
                           bool lds_transpose_read,
                           int vector_width) {
    if (direct_to_vgpr) return 0.0;
    const double bpe   = data_type_to_bytes(dtype);
    const double bytes = wave_rereads * mt_x * mt_k * bpe;
    const bool tile_major =
        !lds_transpose_read && (unroll_major < 0 ? !default_unroll_major : unroll_major == 0);
    if (full_width || !tile_major) return bytes;
    const double read_bytes = static_cast<double>(std::max(vector_width, 1)) * bpe;
    return bytes * std::max(1.0, lds_bank_bytes / read_bytes);
  };

  // TensileLite's default TransposeLDS keeps each operand in its global layout:
  // A is K-contiguous when transposed, B when not.
  const double lds_a = operand_bytes(static_cast<double>(config.mt.m),
                                     wg_n,
                                     lds_dtype_a(problem, hardware),
                                     tp.direct_to_vgpr_a,
                                     tp.unroll_major_lds_a,
                                     problem.a_transpose == transpose_t::T,
                                     tp.lds_transpose_read_a,
                                     config.vector_width_a);
  const double lds_b = operand_bytes(static_cast<double>(config.mt.n),
                                     wg_m,
                                     problem.b_dtype,
                                     tp.direct_to_vgpr_b,
                                     tp.unroll_major_lds_b,
                                     problem.b_transpose == transpose_t::N,
                                     tp.lds_transpose_read_b,
                                     config.vector_width_b);
  return (lds_a + lds_b) /
         static_cast<double>(hardware_t::get_lds_read_bytes_per_clk(hardware.arch));
}

// LocalSplitU reduction cost: the lsu waves' partial MT_MxMT_N tiles are reduced
// through LDS (write -> barrier -> read + accumulate). Raw cycles to match
// L_compute; charged once per output tile. Zero when lsu <= 1.
static double compute_lsu_reduction_latency(const problem_t& problem,
                                            const hardware_t& hardware,
                                            const config_t& config,
                                            const context_t& context) {
  const dim3_t& waves = context.wave_group;
  if (waves.k <= 1) return 0.0;

  // gfx1250: the other split groups pass their f32 partial tiles through LDS at its read bandwidth
  // (write, barrier, read), and one group adds them with one vector-ALU instruction per element.
  if (hardware.is_cdna5()) {
    const double partial_bytes = static_cast<double>(waves.k - 1) * static_cast<double>(config.mt.m) *
                                 static_cast<double>(config.mt.n) *
                                 heuristic_defaults_t::EPILOGUE_WORKSPACE_BYTES_PER_ELEM;
    const double lanes = static_cast<double>(waves.m * waves.n) *
                         static_cast<double>(kernel_wavefront_size(hardware, config));
    return 2.0 * partial_bytes / static_cast<double>(hardware_t::get_lds_read_bytes_per_clk(hardware.arch)) +
           heuristic_defaults_t::L_BARRIER +
           static_cast<double>(config.mt.m * config.mt.n) * static_cast<double>(waves.k - 1) / lanes *
               static_cast<double>(kernel_valu_cycles(hardware, config));
  }

  const double num_threads = static_cast<double>(waves.m * waves.n * waves.k) *
                             static_cast<double>(kernel_wavefront_size(hardware, config));
  const double tile_elems =
      static_cast<double>(config.mt.m) * static_cast<double>(config.mt.n);
  const double elems_per_thread = tile_elems / num_threads;

  const double svw = std::max(1.0, static_cast<double>(config.gwvw_d));
  const double bpe = std::max(1.0, static_cast<double>(data_type_to_bytes(problem.mi_dtype)));

  // Local-write cost per element (cycles), keyed on store-width x bytes-per-elem,
  // then doubled for the write pass.
  double lw_cycle;
  switch (static_cast<int>(svw * bpe)) {
    case 32: lw_cycle = 20.0 * 2.0; break;  // widest store splits into two
    case 16: lw_cycle = 20.0; break;
    case 8:  lw_cycle = 12.0; break;
    default: lw_cycle = 8.0; break;
  }
  // The LDS costs were fitted for wave64 and scale with the lanes one instruction
  // moves; the adds are vector-ALU instructions.
  const double lds_lane_scale =
      static_cast<double>(kernel_wavefront_size(hardware, config)) /
      static_cast<double>(hardware_t::get_wavefront_size(hardware_t::architecture_t::gfx950));
  const double local_write = elems_per_thread * lw_cycle * 2.0 * lds_lane_scale;
  const double local_read  = elems_per_thread / svw * 4.0 * 2.0 * lds_lane_scale;
  const double reduction   = elems_per_thread * static_cast<double>(waves.k - 1) *
                           static_cast<double>(kernel_valu_cycles(hardware, config));

  return local_write + local_read + reduction;
}

/* ---------------------------------------------------------------------------------------- */
/* Memory-related functions                                                                 */
/* ---------------------------------------------------------------------------------------- */
// Per-operand DRAM bytes one WG pulls for A/B over its K range (transaction-aligned rows).
operand_traffic_t compute_operand_traffic(const problem_t& problem,
                                          const config_t& config,
                                          const context_t& context,
                                          size_t transaction_bytes) {
  const double cl = static_cast<double>(transaction_bytes);
  const bool a_trans = (problem.a_transpose == transpose_t::T);
  const bool b_trans = (problem.b_transpose == transpose_t::T);

  const double mt_m_active = static_cast<double>(
      std::min(static_cast<size_t>(problem.size.m), config.mt.m));
  const double mt_n_active = static_cast<double>(
      std::min(static_cast<size_t>(problem.size.n), config.mt.n));
  const double k_per_wg = static_cast<double>(std::max(context.k_per_split, size_t{1}));
  const double mt_k     = static_cast<double>(config.mt.k);

  operand_traffic_t traffic{};
  traffic.k_iters = std::max(k_per_wg / mt_k, 1.0);

  const double a_row_count = a_trans ? mt_m_active : k_per_wg;
  const double a_row_bytes = a_trans ? k_per_wg * context.a_bytes : mt_m_active * context.a_bytes;
  traffic.a_tile_bytes     = a_row_count * std::ceil(a_row_bytes / cl) * cl;

  const double b_row_count = b_trans ? k_per_wg : mt_n_active;
  const double b_row_bytes = b_trans ? mt_n_active * context.b_bytes : k_per_wg * context.b_bytes;
  traffic.b_tile_bytes     = b_row_count * std::ceil(b_row_bytes / cl) * cl;

  traffic.a_iter_bytes = traffic.a_tile_bytes / traffic.k_iters;
  traffic.b_iter_bytes = traffic.b_tile_bytes / traffic.k_iters;
  traffic.a_cl_share   = std::min(1.0, problem.size.m * context.a_bytes / cl);
  traffic.b_cl_share   = std::min(1.0, problem.size.n * context.b_bytes / cl);

  return traffic;
}

// Total A+B bytes loaded for a single K-window of MT_M x MT_N tile (transaction-aligned).
static double compute_operand_window_bytes(const problem_t& problem,
                                           const config_t& config,
                                           const context_t& context,
                                           size_t k_window,
                                           size_t transaction_bytes) {
  const int a_bits = datatype_to_bits(problem.a_dtype);
  const int b_bits = datatype_to_bits(problem.b_dtype);
  const bool a_trans = (problem.a_transpose == transpose_t::T);
  const bool b_trans = (problem.b_transpose == transpose_t::T);

  const size_t Ld_A = a_trans
      ? config.mt.m * round_elements_to_NB(k_window, a_bits, transaction_bytes)
      : round_elements_to_NB(config.mt.m, a_bits, transaction_bytes) * k_window;
  const size_t Ld_B = b_trans
      ? round_elements_to_NB(config.mt.n, b_bits, transaction_bytes) * k_window
      : config.mt.n * round_elements_to_NB(k_window, b_bits, transaction_bytes);

  return static_cast<double>(Ld_A) * context.a_bytes
       + static_cast<double>(Ld_B) * context.b_bytes;
}

// MALL tile dimensions: how many concurrent M/N tiles fit when all CUs share MALL.
// The MALL sees all CUs' traffic, so the tile footprint spans the full active_cus range.
std::pair<size_t, size_t> compute_mall_tiles(size_t grid_m,
                                             size_t grid_n,
                                             size_t active_cus,
                                             size_t wgm_value) {
  if (grid_m == 0 || grid_n == 0 || active_cus == 0) return {0, 0};

  const size_t slab_width = std::min(std::max(wgm_value, static_cast<size_t>(1)), grid_n);
  const size_t full_slabs = std::min(active_cus / (grid_m * slab_width), grid_n / slab_width);
  const size_t mall_n     = std::min((full_slabs + 1) * slab_width, grid_n);
  const size_t mall_m =
      std::min(math::safe_ceil_div(active_cus, (mall_n / slab_width) * slab_width), grid_m);
  return {mall_m, mall_n};
}

// L2 tile dimensions: how many tiles share one XCD's L2, shrunk to fit capacity.
// Each XCD has its own L2; only CUs on that XCD contribute traffic.
std::pair<size_t, size_t> compute_l2_tiles(const problem_t& problem,
                                           const hardware_t& hardware,
                                           const config_t& config,
                                           size_t grid_m,
                                           size_t grid_n,
                                           size_t active_cus,
                                           size_t splitting_factor,
                                           size_t wgm_value) {
  if (grid_m == 0 || grid_n == 0 || active_cus == 0) return {0, 0};

  const size_t num_xcd = hardware.NUM_XCD;
  const size_t sf      = std::max(splitting_factor, static_cast<size_t>(1));
  // With splitting, total WGs = grid_m * grid_n * splitting_factor.
  // Each XCD sees its share of those WGs.
  const size_t total_wgs   = grid_m * grid_n * sf;
  const size_t wgs_per_xcd = std::min(active_cus / num_xcd, total_wgs / num_xcd);
  if (wgs_per_xcd == 0) return {1, 1};

  // Per-XCD footprint in MN space (splitting doesn't add new M/N tiles, but
  // each XCD may process fewer MN tiles when splitting increases total WGs)
  const size_t effective_mn_per_xcd = math::safe_ceil_div(wgs_per_xcd, sf);
  auto [mall_m, mall_n] = compute_mall_tiles(grid_m, grid_n, effective_mn_per_xcd, wgm_value);

  // Capacity check: shrink if the working set exceeds L2
  const size_t split_K = math::safe_ceil_div(problem.size.k, sf);
  const double a_bytes =
      static_cast<double>(config.mt.m) * split_K * data_type_to_bytes(problem.a_dtype);
  const double b_bytes =
      static_cast<double>(config.mt.n) * split_K * data_type_to_bytes(problem.b_dtype);
  const double l2_cap = static_cast<double>(hardware.L2_capacity);

  size_t l2_m = mall_m;
  size_t l2_n = mall_n;
  while (l2_m * a_bytes + l2_n * b_bytes > l2_cap && (l2_m > 1 || l2_n > 1)) {
    if (l2_m * a_bytes > l2_n * b_bytes && l2_m > 1)
      --l2_m;
    else if (l2_n > 1)
      --l2_n;
    else
      --l2_m;
  }
  return {l2_m, l2_n};
}

// Utility function to aggregate cache hit rates for debugging.
static std::tuple<double, double> aggregate_cache_hit_rates_for_debug(double H_mem_l2_A,
                                                                      double H_mem_l2_B,
                                                                      double H_mem_mall_A,
                                                                      double H_mem_mall_B,
                                                                      double Ld_A_total,
                                                                      double Ld_B_total,
                                                                      bool a_temporal,
                                                                      bool b_temporal) {
  const double Ld_A_to_l2       = a_temporal ? Ld_A_total : 0.0;
  const double Ld_B_to_l2       = b_temporal ? Ld_B_total : 0.0;
  const double l2_input_total   = Ld_A_to_l2 + Ld_B_to_l2;
  const double Ld_A_to_mall     = a_temporal ? (1.0 - H_mem_l2_A) * Ld_A_to_l2 : 0.0;
  const double Ld_B_to_mall     = b_temporal ? (1.0 - H_mem_l2_B) * Ld_B_to_l2 : 0.0;
  const double mall_input_total = Ld_A_to_mall + Ld_B_to_mall;

  const double H_mem_l2 =
  (l2_input_total > 0.0)
  ? ((H_mem_l2_A * Ld_A_to_l2) + (H_mem_l2_B * Ld_B_to_l2)) / l2_input_total
  : 0.0;
  const double H_mem_mall =
  (mall_input_total > 0.0)
  ? ((H_mem_mall_A * Ld_A_to_mall) + (H_mem_mall_B * Ld_B_to_mall)) / mall_input_total
  : 0.0;

  return {H_mem_l2, H_mem_mall};
}

// Estimate per-operand cache hit rates for L2 and MALL.
cache_hit_rates_t estimate_cache_hit_rates(const problem_t& problem,
                                           const hardware_t& hardware,
                                           const config_t& config,
                                           const context_t& context) {
  // Extract parameters
  const size_t num_xcd     = hardware.NUM_XCD;
  // The tiles in flight at a time are those of the resident workgroups: where the tile terms
  // are measured, a CU that holds several workgroups has that many tiles sharing A and B.
  const size_t N_CU = heuristic_defaults_t::has_measured_tile_terms(hardware.arch)
                          ? std::max<size_t>(static_cast<size_t>(std::llround(
                                                 static_cast<double>(context.n_cu) * context.resident_wgs)), 1)
                          : context.n_cu;
  const double l2_cap      = static_cast<double>(hardware.L2_capacity);
  const auto& wgm          = context.wgm;
  const bool debug         = context.debug;

  // Setup
  const dim4_t grid  = {context.splitting_factor, context.grid_m, context.grid_n, problem.batch};
  const size_t total = grid.total();
  const size_t cus_per_xcd   = N_CU / num_xcd;
  const size_t tiles_per_xcd = total / num_xcd;

  // Helper function to clamp values between 0 and 1
  auto clamp01 = [](double v) { return std::max(0.0, std::min(v, 1.0)); };

  if (N_CU == 0 || total == 0 || grid.m == 0 || grid.n == 0) return {0.0, 0.0, 0.0, 0.0};

  // Per-tile data volumes (from context.traffic).  Cache-line round-up is
  // applied once on the full contig extent a WG processes, not per K-iter:
  // adjacent K-iters' rows are contiguous in DRAM and share cache lines.
  // min(M, MT_M) / min(N, MT_N) excludes OOB rows/cols (bounded buffer_load),
  // and natural leading dims (unpadded lda) are assumed.
  const bool a_temporal = config.cache_hints_a < 4;
  const bool b_temporal = config.cache_hints_b < 4;
  const operand_traffic_t& traffic = context.traffic;
  const double a_tile = traffic.a_tile_bytes;
  const double b_tile = traffic.b_tile_bytes;
  const double a_iter = traffic.a_iter_bytes;
  const double b_iter = traffic.b_iter_bytes;

  // ----
  // MALL
  double mall_rate_a = 0.0;
  double mall_rate_b = 0.0;
  dim4_t mall_tiles;
  if (hardware.has_MALL()) {
    // Count unique tiles for the first timestep
    mall_tiles = count_unique_tiles_timestep(grid, wgm, N_CU, 0);

    // Calculate the unique bytes loaded
    const double mall_total_a = a_temporal ? std::min(N_CU, total) * a_tile : 0.0;
    const double mall_total_b = b_temporal ? std::min(N_CU, total) * b_tile : 0.0;
    const double mall_total_pb_a =
        a_temporal ? static_cast<double>(mall_tiles.m) * mall_tiles.n * a_tile : 0.0;
    const double mall_total_pb_b =
        b_temporal ? static_cast<double>(mall_tiles.m) * mall_tiles.n * b_tile : 0.0;
    const double mall_unique_a = a_temporal ? mall_tiles.m * a_tile : 0.0;
    const double mall_unique_b = b_temporal ? mall_tiles.n * b_tile : 0.0;
    const double mall_reused_a = mall_total_pb_a - mall_unique_a;
    const double mall_reused_b = mall_total_pb_b - mall_unique_b;
    const double mall_cached_a =
        (mall_total_pb_a > 0) ? (mall_reused_a / mall_total_pb_a) * mall_total_a : 0.0;
    const double mall_cached_b =
        (mall_total_pb_b > 0) ? (mall_reused_b / mall_total_pb_b) * mall_total_b : 0.0;
    mall_rate_a = (mall_total_a > 0) ? clamp01(mall_cached_a / mall_total_a) : 0.0;
    mall_rate_b = (mall_total_b > 0) ? clamp01(mall_cached_b / mall_total_b) : 0.0;
  }

  // ----
  // L2
  // Pick only one XCD. Herein, we pick the second to last XCD.
  // First and last XCDs are not used because they are bounded by the grid dimensions.
  const size_t xcd_id = (num_xcd > 2) ? num_xcd - 2 : 0;
  // Count the unique tiles on the XCD
  const dim4_t l2_tiles = count_unique_tiles(grid, wgm, N_CU, num_xcd, xcd_id, 0);
  // Calculate the concurrent load/store on the XCD
  const double a_conc          = a_temporal ? static_cast<double>(l2_tiles.m) * a_iter : 0.0;
  const double b_conc          = b_temporal ? static_cast<double>(l2_tiles.n) * b_iter : 0.0;
  const double total_conc_load = a_conc + b_conc;
  const double concurrent_load = total_conc_load * l2_tiles.k * l2_tiles.b;

  // Count each tile's full unique bytes here; sub-line cross-tile sharing is
  // applied to load volume in compute_memory_latency().

  // Spatial Reuse:
  const size_t rectangular_mn = l2_tiles.m * l2_tiles.n;
  const size_t tiles_on_xcd   = std::min(cus_per_xcd, tiles_per_xcd);
  const size_t kb             = std::max(l2_tiles.k * l2_tiles.b, static_cast<size_t>(1));
  const size_t actual_mn      = std::min(math::safe_ceil_div(tiles_on_xcd, kb), rectangular_mn);

  double l2_unique_a    = a_temporal ? l2_tiles.m * a_tile : 0.0;
  double l2_unique_b    = b_temporal ? l2_tiles.n * b_tile : 0.0;
  double l2_requested_a = a_temporal ? static_cast<double>(actual_mn) * a_tile : 0.0;
  double l2_requested_b = b_temporal ? static_cast<double>(actual_mn) * b_tile : 0.0;
  double spatial_reuse_a =
      (l2_requested_a > 0) ? std::max(1.0 - l2_unique_a / l2_requested_a, 0.0) : 0.0;
  double spatial_reuse_b =
      (l2_requested_b > 0) ? std::max(1.0 - l2_unique_b / l2_requested_b, 0.0) : 0.0;

  // K-split alignment penalty for round-robin dispatch:
  // In round-robin, different MN tiles land on different K-split offsets when
  // grid.k is not a multiple of num_xcd. Only MN tiles at the SAME K-split
  // share A/B data. If they're at different K-splits, no sharing occurs.
  if (wgm.wgmxcc <= 1 && grid.k >= num_xcd) {
    const size_t g                 = std::gcd(context.splitting_factor, num_xcd);
    const size_t mn_sharing_period = num_xcd / g;
    const size_t mn_on_xcd         = l2_tiles.m * l2_tiles.n;
    if (mn_sharing_period > 1 && mn_on_xcd > 1) {
      const size_t sharing_group = std::max(mn_on_xcd / mn_sharing_period, static_cast<size_t>(1));
      const double align_factor =
          static_cast<double>(sharing_group - 1) / static_cast<double>(mn_on_xcd - 1);
      spatial_reuse_a *= align_factor;
      spatial_reuse_b *= align_factor;
    }
  }

  // L2 capacity / residency:
  // Estimate per-operand effective working sets so a small reused operand is
  // not penalized as strongly by a large competing stream. Each operand sees
  // its own load plus a share-weighted portion of the other's pressure.
  const double a_load           = a_conc * static_cast<double>(l2_tiles.k * l2_tiles.b);
  const double b_load           = b_conc * static_cast<double>(l2_tiles.k * l2_tiles.b);
  const double total_load       = a_load + b_load;
  const double a_share          = (total_load > 0.0) ? a_load / total_load : 0.0;
  const double b_share          = (total_load > 0.0) ? b_load / total_load : 0.0;
  const double a_interference   = b_load * a_share;
  const double b_interference   = a_load * b_share;
  const double effective_load_a = a_load + a_interference;
  const double effective_load_b = b_load + b_interference;
  const double l2_residency_a   = (a_load > 0.0) ? std::min(l2_cap / effective_load_a, 1.0) : 1.0;
  const double l2_residency_b   = (b_load > 0.0) ? std::min(l2_cap / effective_load_b, 1.0) : 1.0;

  // L2 hit rate
  double l2_rate_a = l2_residency_a * spatial_reuse_a;
  double l2_rate_b = l2_residency_b * spatial_reuse_b;

  // Request amplification (batched GEMMs only):
  // When the per-iteration working set fits in L2, intra-tile multi-wavefront
  // L1 misses all hit L2 (nothing evicts them), lifting the effective rate
  // toward ~0.9 regardless of spatial sharing.
  bool enable_batched_amp = (problem.batch > 1);
  if (enable_batched_amp && concurrent_load < l2_cap) {
    const double amp_ceiling = heuristic_defaults_t::L2_AMP_CEILING_BATCHED;
    const double headroom    = 1.0 - concurrent_load / l2_cap;
    const double amp_boost   = headroom * headroom;
    l2_rate_a += amp_boost * std::max(amp_ceiling - l2_rate_a, 0.0);
    l2_rate_b += amp_boost * std::max(amp_ceiling - l2_rate_b, 0.0);
  }

  // Request amplification (small-tile split-K GEMMs only):
  // When the per-iteration working set fits in L2, intra-tile multi-wavefront
  // L1 misses all hit L2 (nothing evicts them), lifting the effective rate
  // toward ~0.4 regardless of spatial sharing.
  bool enable_split_k_amp = (l2_tiles.k > 1 && l2_tiles.m * l2_tiles.n < 5);
  if (enable_split_k_amp && concurrent_load < l2_cap) {
    const double amp_ceiling = heuristic_defaults_t::L2_AMP_CEILING_K_SPLIT;
    const double headroom    = 1.0 - concurrent_load / l2_cap;
    const double amp_boost   = headroom;
    l2_rate_a += amp_boost * std::max(amp_ceiling - l2_rate_a, 0.0);
    l2_rate_b += amp_boost * std::max(amp_ceiling - l2_rate_b, 0.0);
  }

  cache_hit_rates_t rates{};
  auto& [H_mem_l2_A, H_mem_l2_B, H_mem_mall_A, H_mem_mall_B] = rates;
  H_mem_l2_A   = a_temporal ? clamp01(l2_rate_a) : 0.0;
  H_mem_l2_B   = b_temporal ? clamp01(l2_rate_b) : 0.0;
  H_mem_mall_A = a_temporal ? clamp01(mall_rate_a) : 0.0;
  H_mem_mall_B = b_temporal ? clamp01(mall_rate_b) : 0.0;

  if (debug) {
    OLOG_DEBUG("MallTiles: " << mall_tiles.k << " " << mall_tiles.m << " " << mall_tiles.n << " "
                             << mall_tiles.b);
    OLOG_DEBUG("L2Tiles: " << l2_tiles.k << " " << l2_tiles.m << " " << l2_tiles.n << " "
                           << l2_tiles.b);
    OLOG_DEBUG("SpatialReuseA: " << spatial_reuse_a);
    OLOG_DEBUG("SpatialReuseB: " << spatial_reuse_b);
    OLOG_DEBUG("L2ResidencyA: " << l2_residency_a);
    OLOG_DEBUG("L2ResidencyB: " << l2_residency_b);
    OLOG_DEBUG("H_mem_l2_A: " << H_mem_l2_A);
    OLOG_DEBUG("H_mem_l2_B: " << H_mem_l2_B);
    OLOG_DEBUG("H_mem_mall_A: " << H_mem_mall_A);
    OLOG_DEBUG("H_mem_mall_B: " << H_mem_mall_B);
    const double Ld_A_total =
        traffic.a_iter_bytes * static_cast<double>(context.active_cus) * traffic.a_cl_share;
    const double Ld_B_total =
        traffic.b_iter_bytes * static_cast<double>(context.active_cus) * traffic.b_cl_share;
    const auto [H_mem_l2, H_mem_mall] = aggregate_cache_hit_rates_for_debug(H_mem_l2_A,
                                                                            H_mem_l2_B,
                                                                            H_mem_mall_A,
                                                                            H_mem_mall_B,
                                                                            Ld_A_total,
                                                                            Ld_B_total,
                                                                            a_temporal,
                                                                            b_temporal);
    OLOG_DEBUG("H_mem_l2: " << H_mem_l2);
    OLOG_DEBUG("H_mem_mall: " << H_mem_mall);
  }

  return rates;
}

// Smooth minimum (x^-s + y^-s)^(-1/s), evaluated relative to the smaller value.
static double soft_min(double x, double y, double sharpness) {
  const double lo = std::min(x, y);
  const double hi = std::max(x, y);
  if (!(lo > 0.0)) return std::max(lo, 0.0);
  return lo * std::pow(1.0 + std::pow(lo / hi, sharpness), -1.0 / sharpness);
}

// gfx1250 A/B memory latency per K-iteration, in four steps:
//   1. L2 hit rates of A and B (no MALL) from the tiles the launch's first wave places on one
//      L2 domain (the XCDs of an AID), against the domain's capacity.
//   2. L2 and DRAM read times: L2 bytes in 128 B lines per K-iteration, DRAM bytes in 256 B
//      blocks, at the measured tensor-DMA (or per-lane) bandwidths.
//   3. Multicast clusters cut the L2 request bytes.  Every peer still receives its whole tile,
//      so *delivery_floor bounds the time from below at the measured multicast delivery rates.
//   4. TemporalHint is not modeled: no isolated measurement explains its effect on GEMMs.
// Load latency is charged by compute_tile_latency from *l2_hit_rate, *l2_cycles and the per-
// iteration bytes; *dram_cycles is the DRAM read time alone.
static double compute_memory_latency_cdna5(const problem_t& problem,
                                           const hardware_t& hardware,
                                           const config_t& config,
                                           const context_t& context,
                                           double* l2_hit_rate,
                                           double* l2_cycles,
                                           double* delivery_floor = nullptr,
                                           double* l2_bytes       = nullptr,
                                           double* dram_bytes     = nullptr,
                                           double* dram_cycles    = nullptr) {
  using h                 = heuristic_defaults_t;
  const size_t grid_m     = std::max<size_t>(context.grid_m, 1);
  const size_t grid_n     = std::max<size_t>(context.grid_n, 1);
  const size_t cs         = std::max<size_t>(config.cluster_dim.m, 1);
  const size_t ck         = std::max<size_t>(config.cluster_dim.n, 1);
  const bool multicast = cs * ck > 1 && (!config.has_tensile_params() || tparams(config).multicast);
  const bool tdm       = tparams(config).tdm_inst != 0;

  // 1. L2 hit rates.  Workgroup i runs on XCD dispatch_xcd(i) and the launch's WGM
  //    (context.wgm, from predict_workgroup_mapping) orders the ids into slabs.  WGMXCC is not
  //    modeled: persistent kernels reread their rank from the hardware id, so it has no effect
  //    there, but non-persistent kernels apply it and are priced as if it were 1.  A cluster c
  //    is dispatched whole onto XCD dispatch_xcd(c), two shader engines per XCD, bypassing WGM.
  //    A load hits when another tile on the domain already brought that A row / B column (same
  //    K split and batch); estimate_l2_hit_cdna5 estimates how many distinct ones there are.
  const operand_traffic_t& traffic = context.traffic;
  const double l2_cap              = static_cast<double>(hardware.l2_domain_capacity());
  double load                      = 0.0;
  const cache_hit_rates_t hits = estimate_l2_hit_cdna5(problem, hardware, config, context, &load);
  double H_a = std::get<0>(hits);
  double H_b = std::get<1>(hits);

  // 2. Read times.  Per WG and K-iteration: DRAM bytes in 256 B blocks over the WG's K range
  //    (context traffic), L2 bytes in 128 B lines per K-iteration; cross-tile line sharing for
  //    small M / N at each granule.
  const bool a_trans    = (problem.a_transpose == transpose_t::T);
  const bool b_trans    = (problem.b_transpose == transpose_t::T);
  const double mt_m     = static_cast<double>(std::min<size_t>(problem.size.m, config.mt.m));
  const double mt_n     = static_cast<double>(std::min<size_t>(problem.size.n, config.mt.n));
  const double mt_k     = static_cast<double>(std::max<size_t>(config.mt.k, 1));
  const double a_rows   = a_trans ? mt_m : mt_k;
  const double a_row    = (a_trans ? mt_k : mt_m) * context.a_bytes;
  const double b_rows   = b_trans ? mt_k : mt_n;
  const double b_row    = (b_trans ? mt_n : mt_k) * context.b_bytes;
  const double line     = static_cast<double>(h::CACHE_LINE_BYTES);
  const double a_l2_wg  = a_rows * std::ceil(a_row / line) * line;
  const double b_l2_wg  = b_rows * std::ceil(b_row / line) * line;
  const double cus      = static_cast<double>(context.active_cus);
  double Ld_a_l2        = cus * a_l2_wg * std::min(1.0, problem.size.m * context.a_bytes / 128.0);
  double Ld_b_l2        = cus * b_l2_wg * std::min(1.0, problem.size.n * context.b_bytes / 128.0);
  double Ld_dram        = cus * ((1.0 - H_a) * traffic.a_iter_bytes * traffic.a_cl_share +
                                (1.0 - H_b) * traffic.b_iter_bytes * traffic.b_cl_share);
  // TH_LOAD_NT on both tensor-DMA operands: a row narrower than the DRAM block leaves the rest of the block for
  // the next K-iterations, which L2 keeps only while little other traffic arrives.
  if (tdm && (tparams(config).tdm_inst & 3) == 3 && config.cache_hints_a >= 4 &&
      config.cache_hints_b >= 4 && cus > 0.0) {
    const double block = static_cast<double>(h::GFX1250_DRAM_BLOCK_BYTES);
    const double D1    = cus * (a_l2_wg + b_l2_wg) / static_cast<double>(1 << 20);
    auto refetch = [&](double row) {
      double f = 1.0;
      for (int j = 1; row > 0.0 && j < static_cast<int>(block / row); ++j)
        f += 1.0 / (1.0 + std::pow(h::GFX1250_TDM_NT_REFETCH_D0_MIB / (j * D1), h::GFX1250_TDM_NT_REFETCH_N));
      return f;
    };
    Ld_dram = cus * ((1.0 - H_a) * traffic.a_iter_bytes * traffic.a_cl_share * refetch(a_row) +
                     (1.0 - H_b) * traffic.b_iter_bytes * traffic.b_cl_share * refetch(b_row));
  }

  // Tensor DMA, measured with tensor loads on gfx1250: a row holds a WGP's DMA path for
  // max(row bytes, the level's minimum) / its row rate, and the WGPs' rate meets the level's
  // peak in a soft minimum.  Per-lane loads: L2 scales with the active CUs, DRAM with the
  // occupancy quadratic.
  // Everything below is in engine cycles and bytes per engine cycle (B/clk), the units of
  // hardware.mem1_perf_ratio / mem3_perf_ratio.
  double l2_bw   = hardware.mem1_perf_ratio * cus / static_cast<double>(hardware.N_CU);
  double dram_bw = hardware.mem3_perf_ratio * context.mem_bw_limited;
  const double block = static_cast<double>(h::GFX1250_DRAM_BLOCK_BYTES);
  if (tdm && cus > 0.0) {
    const double l2_row_clk = (a_rows * std::max(a_row, block) +
                               b_rows * std::max(b_row, block)) /
                              h::GFX1250_TDM_L2_ROW_B_PER_CLK;
    const double dram_row_clk = (a_rows * std::max(a_row, block) +
                                 b_rows * std::max(b_row, block)) /
                                h::GFX1250_TDM_DRAM_ROW_B_PER_CLK;
    l2_bw = soft_min(cus * (a_l2_wg + b_l2_wg) / l2_row_clk,
                     hardware.mem1_perf_ratio,
                     h::GFX1250_TDM_L2_SHARPNESS);
    dram_bw = std::min(cus * (traffic.a_iter_bytes + traffic.b_iter_bytes) / dram_row_clk, hardware.mem3_perf_ratio);
  }

  // 3. Multicast: a cluster requests each A tile once per cluster row and each B tile once per
  //    cluster column.  The requests set the L2 pressure the K-loop overlaps with its MFMAs, but
  //    the peers wait on each other's loads: delivery into LDS gains only
  //    GFX1250_MULTICAST_L2_GAIN from L2 and loses GFX1250_MULTICAST_DRAM_GAIN from DRAM.
  const double Ld_delivered = Ld_a_l2 + Ld_b_l2;
  if (multicast) {
    Ld_a_l2 *= static_cast<double>(math::safe_ceil_div(grid_n, ck)) / static_cast<double>(grid_n);
    Ld_b_l2 *= static_cast<double>(math::safe_ceil_div(grid_m, cs)) / static_cast<double>(grid_m);
  }
  const double Ld_l2      = Ld_a_l2 + Ld_b_l2;
  double L_mem_l2         = (l2_bw > 0.0) ? Ld_l2 / l2_bw : 0.0;
  const double L_mem_dram = (dram_bw > 0.0) ? Ld_dram / dram_bw : 0.0;
  // A tensor-DMA peer fills its whole tile at the WGP row rate; only the requests meet the peak.
  if (multicast && tdm && cus > 0.0 && Ld_l2 > 0.0) {
    const double l2_row_clk = (a_rows * std::max(a_row, block) +
                               b_rows * std::max(b_row, block)) /
                              h::GFX1250_TDM_L2_ROW_B_PER_CLK;
    L_mem_l2 = Ld_delivered / soft_min(cus * (a_l2_wg + b_l2_wg) / l2_row_clk,
                                       hardware.mem1_perf_ratio * Ld_delivered / Ld_l2,
                                       h::GFX1250_TDM_L2_SHARPNESS);
  }
  if (delivery_floor) {
    *delivery_floor = 0.0;
    if (multicast && Ld_l2 > 0.0 && l2_bw > 0.0)
      *delivery_floor =
          std::max(Ld_delivered / l2_bw / std::min(Ld_delivered / Ld_l2, h::GFX1250_MULTICAST_L2_GAIN),
                   L_mem_dram / h::GFX1250_MULTICAST_DRAM_GAIN);
  }

  if (l2_bytes) *l2_bytes = Ld_l2;
  if (dram_bytes) *dram_bytes = Ld_dram;
  if (dram_cycles) *dram_cycles = L_mem_dram;
  if (l2_hit_rate) *l2_hit_rate = (Ld_l2 > 0.0) ? (H_a * Ld_a_l2 + H_b * Ld_b_l2) / Ld_l2 : 0.0;
  if (l2_cycles) *l2_cycles = L_mem_l2;
  if (context.debug) {
    OLOG_DEBUG("L2HitA: " << H_a);
    OLOG_DEBUG("L2HitB: " << H_b);
    OLOG_DEBUG("Ld_l2: " << Ld_l2);
    OLOG_DEBUG("Ld_dram: " << Ld_dram);
    OLOG_DEBUG("L2BW: " << l2_bw);
    OLOG_DEBUG("DramBW: " << dram_bw);
    OLOG_DEBUG("L_mem_l2: " << L_mem_l2);
    OLOG_DEBUG("L_mem_dram: " << L_mem_dram);
  }
  return std::max(L_mem_l2, L_mem_dram);
}

// Determine the memory latency
double compute_memory_latency(const problem_t& problem,
                              const hardware_t& hardware,
                              const config_t& config,
                              const context_t& context) {
  if (hardware.is_cdna5())
    return compute_memory_latency_cdna5(problem, hardware, config, context, nullptr, nullptr);
  const bool debug = context.debug;

  // Extract parameters from structured types
  const auto a_bits = datatype_to_bits(problem.a_dtype);
  const auto b_bits = datatype_to_bits(problem.b_dtype);

  const size_t num_active_cus = context.active_cus;
  double bw_limited           = context.mem_bw_limited;

  // 1) Estimate per-operand MALL/L2 hit-rates using the analytical model
  const auto [H_mem_l2_A, H_mem_l2_B, H_mem_mall_A, H_mem_mall_B] =
      estimate_cache_hit_rates(problem, hardware, config, context);

  // 2) Total loads per CU per K-iter (A + B, with MX scale bytes).  Same
  // formulation as estimate_cache_hit_rates (whole-tile bytes / K-iters), keeping
  // L_mem in per-K-iter cycles so L_mem_stream = L_mem * num_main_iters is consistent.
  const operand_traffic_t& traffic = context.traffic;
  double Ld_CU_bytes = traffic.a_iter_bytes + traffic.b_iter_bytes;

  // Block scaled datatypes (MX): add scale bytes
  if (a_bits < 8 && problem.a_mx_block_size != 0)
    Ld_CU_bytes += math::safe_ceil_div(config.mt.mk(), problem.a_mx_block_size);
  if (b_bits < 8 && problem.b_mx_block_size != 0)
    Ld_CU_bytes += math::safe_ceil_div(config.mt.nk(), problem.b_mx_block_size);

  // 3) Total loads by all CUs, split by operand (per K-iter).  Cross-tile
  // cache-line sharing is modeled on load volume (cl_share): when M/N is small,
  // neighbouring tiles pack into the same cache line, cutting unique bytes.
  double Ld_A_total =
      traffic.a_iter_bytes * static_cast<double>(num_active_cus) * traffic.a_cl_share;
  double Ld_B_total =
      traffic.b_iter_bytes * static_cast<double>(num_active_cus) * traffic.b_cl_share;

  double total_Ld   = Ld_A_total + Ld_B_total;

  const bool a_nontemporal = config.cache_hints_a > 3;
  const bool b_nontemporal = config.cache_hints_b > 3;
  const bool a_temporal    = !a_nontemporal;
  const bool b_temporal    = !b_nontemporal;

  // 4) L2 latency (bandwidth-limited by CU occupancy ratio)
  double l2_bw = hardware.mem1_perf_ratio * static_cast<double>(num_active_cus) /
                 static_cast<double>(hardware.N_CU);

  // Nontemporal traffic bypasses L2/MALL caching and is charged directly to DRAM.
  double Ld_A_to_l2 = a_temporal ? Ld_A_total : 0.0;
  double Ld_B_to_l2 = b_temporal ? Ld_B_total : 0.0;

  double Ld_l2 = Ld_A_to_l2 + Ld_B_to_l2;
  double L_mem_l2   = (l2_bw > 0) ? (Ld_l2 / l2_bw) : 0.0;

  double Ld_A_after_l2 = a_temporal ? (1.0 - H_mem_l2_A) * Ld_A_to_l2 : 0.0;
  double Ld_B_after_l2 = b_temporal ? (1.0 - H_mem_l2_B) * Ld_B_to_l2 : 0.0;

  double Ld_A_mall = hardware.has_MALL() ? Ld_A_after_l2 : 0.0;
  double Ld_B_mall = hardware.has_MALL() ? Ld_B_after_l2 : 0.0;
  double Ld_mall   = Ld_A_mall + Ld_B_mall;

  double Ld_A_dram = a_nontemporal
                         ? Ld_A_total
                         : (hardware.has_MALL() ? (1.0 - H_mem_mall_A) * Ld_A_mall : Ld_A_after_l2);
  double Ld_B_dram = b_nontemporal
                         ? Ld_B_total
                         : (hardware.has_MALL() ? (1.0 - H_mem_mall_B) * Ld_B_mall : Ld_B_after_l2);
  double Ld_dram   = Ld_A_dram + Ld_B_dram;

  // 7) MALL latency
  double mall_bw    = hardware.mem2_perf_ratio * bw_limited;
  double L_mem_mall = (mall_bw > 0) ? (Ld_mall / mall_bw) : 0.0;

  // 8) DRAM latency
  double dram_bw    = hardware.mem3_perf_ratio * bw_limited;
  double L_mem_dram = (dram_bw > 0) ? (Ld_dram / dram_bw) : 0.0;
  // 9) Worst-case across all memory levels.  A K-iteration's loads are all in flight together,
  // so one that is served from the caches still takes a load round trip on top of its L2
  // transfer; a MALL- or DRAM-bound stream overlaps that latency.  So do the loads of the
  // workgroups resident on the CU: each waits its own round trip while the others' are in
  // flight, so a tile's share of the CU's time is the round trip over the resident workgroups.
  const double L_load_latency =
      heuristic_defaults_t::load_latency_cycles(hardware.arch) / context.resident_wgs;
  double L_mem = std::max({L_mem_l2 + L_load_latency, L_mem_mall, L_mem_dram});

  if (debug) {
    OLOG_DEBUG("Ld_CU_bytes: " << Ld_CU_bytes);
    OLOG_DEBUG("total_Ld: " << total_Ld);
    OLOG_DEBUG("Ld_l2: " << Ld_l2);
    OLOG_DEBUG("Ld_dram: " << Ld_dram);
    OLOG_DEBUG("Ld_mall: " << Ld_mall);
    OLOG_DEBUG("L_mem_l2: " << L_mem_l2);
    OLOG_DEBUG("L_mem_mall: " << L_mem_mall);
    OLOG_DEBUG("L_mem_dram: " << L_mem_dram);
    OLOG_DEBUG("L_load_latency: " << L_load_latency);
  }

  return L_mem;
}

/* ---------------------------------------------------------------------------------------- */
/* Tile-related functions                                                                   */
/* ---------------------------------------------------------------------------------------- */
// gfx1250 epilogue of one tile, from the measured epilogue-store curve.  TensileLite writes D
// from VGPRs, one buffer_store of VW elements per lane.  The last tile row (column) takes the guarded
// edge store path when M % MT0 (N % MT1) is nonzero; with a cluster, an M remainder sends every tile
// down the M-edge path.  M-edge tiles store one element per lane, or with AdaptiveGemm the widest
// vector width of the store ladder (full, full / 2, ..., 1; only full and 1 with LocalSplitU) that
// divides M; N-only edge tiles store at full width.  An edge tile costs its full-width store plus
// the measured in-kernel extra time of each edge-path store instruction at its width.
// A K-split partial tile is stored as f32.  With the in-kernel fixup it goes to the flat workspace layout and
// the tile's owner waits for the peers' flags (a DRAM round trip), reads their partials with per-lane loads
// and then stores D.  With parallel (post-kernel) reduction it goes through the D store code instead.
static double compute_epilogue_latency_cdna5(const problem_t& problem,
                                             const hardware_t& hardware,
                                             const config_t& config,
                                             const context_t& context) {
  using h               = heuristic_defaults_t;
  const double d_bytes  = context.d_bytes;
  // An unset D type (data_type_t::None) has a negative size.
  if (!(d_bytes > 0.0) || !(hardware.mem3_perf_ratio > 0.0)) return 0.0;
  const size_t M = problem.size.m, N = problem.size.n;
  const size_t MT_M = config.mt.m, MT_N = config.mt.n;
  const double lanes     = static_cast<double>(kernel_wavefront_size(hardware, config));
  const double waves     = static_cast<double>(context.wave_group.m * context.wave_group.n);
  const double dram_peak = hardware.mem3_perf_ratio;  // B/clk
  const double scale     = dram_peak / h::GFX1250_STORE_REF_DRAM_B_PER_CLK;

  const size_t max_vw = static_cast<size_t>(
      std::max(1.0, std::floor(static_cast<double>(h::EPILOGUE_BYTES_PER_VECTORIZED_STORE) / d_bytes)));
  const size_t vw_full = std::clamp<size_t>(config.gwvw_d > 0 ? config.gwvw_d : max_vw, 1, max_vw);
  size_t vw_edge       = 1;
  if (tparams(config).adaptive_gemm != 0) {
    if (context.wave_group.k > 1)
      vw_edge = (M % vw_full == 0) ? vw_full : 1;
    else
      for (size_t v = vw_full; v > 1; v /= 2)
        if (M % v == 0) { vw_edge = v; break; }
  }

  const double writers = static_cast<double>(std::max<size_t>(context.active_cus, 1));
  size_t vw            = vw_full;
  // Without SourceSwap a 16 B-lane store instruction writes 32 B into each of 16 columns: each instruction
  // takes longer, the device ceiling is lower (both per TemporalHintD), and a column that is not a whole
  // number of 128 B lines touches more lines than it fills.
  const bool d_nt = config.cache_hints_d >= 4;
  auto nonswap_line_eff = [&](double col_bytes) {
    const double line = static_cast<double>(h::CACHE_LINE_BYTES);
    if (std::fmod(col_bytes, line) == 0.0) return 1.0;
    double touched = 0.0;
    for (double o = 0.0; o < line; o += h::GFX1250_NONSWAP_STORE_COLUMN_BYTES)
      touched += std::ceil((o + col_bytes) / line);
    return (col_bytes / line) / (touched / (line / h::GFX1250_NONSWAP_STORE_COLUMN_BYTES));
  };
  // Cycles to store `elems` elements of `elem_bytes` from one WGP at full width (lanes of min(vw x bytes, 16 B));
  // `rows`: the tile's rows (M) for the non-SourceSwap D layout, 0 for the SourceSwap layout.
  auto store_clk = [&](double elems, double elem_bytes, size_t rows = 0) {
    if (!(elems > 0.0)) return 0.0;
    const double lane_bytes = std::min(static_cast<double>(vw) * elem_bytes,
                                       static_cast<double>(h::EPILOGUE_BYTES_PER_VECTORIZED_STORE));
    const double inst_bytes = lanes * lane_bytes;
    const double bytes      = elems * elem_bytes;
    const bool nonswap      = rows > 0 && lane_bytes == h::EPILOGUE_BYTES_PER_VECTORIZED_STORE;
    const double extra_clk  = !nonswap ? 0.0
                              : d_nt   ? h::GFX1250_NONSWAP_STORE_EXTRA_CLK_NT
                                       : h::GFX1250_NONSWAP_STORE_EXTRA_CLK_RT;
    const double peak       = !nonswap ? h::GFX1250_STORE_PEAK_B_PER_CLK
                              : d_nt   ? h::GFX1250_NONSWAP_STORE_PEAK_B_PER_CLK_NT
                                       : h::GFX1250_NONSWAP_STORE_PEAK_B_PER_CLK_RT;
    // The wave and WGP rates are the WGP's own (the same on the 8- and 6-XCD parts); only the
    // device ceiling scales with the part's DRAM peak.
    const double wgp_rate =  // B/clk
        1.0 / ((h::GFX1250_STORE_INST_CLK + extra_clk + inst_bytes / h::GFX1250_STORE_WAVE_B_PER_CLK) /
                   (waves * inst_bytes) +
               1.0 / h::GFX1250_STORE_WGP_B_PER_CLK);
    double device = soft_min(writers * wgp_rate, peak * scale, h::GFX1250_STORE_SHARPNESS);
    if (nonswap) device *= nonswap_line_eff(static_cast<double>(rows) * elem_bytes);
    return bytes / (device / writers);
  };
  // Extra time of a wave's edge-path store instruction of `lane_bytes` per lane, cycles.
  auto edge_extra_clk = [&](double lane_bytes) {
    if (lane_bytes <= 2.0) return h::GFX1250_EDGE_STORE_EXTRA_CLK_2B;
    if (lane_bytes <= 4.0) return h::GFX1250_EDGE_STORE_EXTRA_CLK_2B + (lane_bytes - 2.0) / 2.0 * (h::GFX1250_EDGE_STORE_EXTRA_CLK_4B - h::GFX1250_EDGE_STORE_EXTRA_CLK_2B);
    if (lane_bytes <= 8.0) return h::GFX1250_EDGE_STORE_EXTRA_CLK_4B + (lane_bytes - 4.0) / 4.0 * (h::GFX1250_EDGE_STORE_EXTRA_CLK_8B - h::GFX1250_EDGE_STORE_EXTRA_CLK_4B);
    if (lane_bytes <= 16.0) return h::GFX1250_EDGE_STORE_EXTRA_CLK_8B + (lane_bytes - 8.0) / 8.0 * (h::GFX1250_EDGE_STORE_EXTRA_CLK_16B - h::GFX1250_EDGE_STORE_EXTRA_CLK_8B);
    return h::GFX1250_EDGE_STORE_EXTRA_CLK_16B;
  };
  const bool cluster_m_edge =
      std::max<size_t>(config.cluster_dim.m, 1) * std::max<size_t>(config.cluster_dim.n, 1) > 1 && M % MT_M != 0;

  // m_path: the tile stores through the M-edge path (last row, or any tile of a cluster kernel with an M
  // remainder); otherwise a tile narrower than MT_N takes the full-width N-edge path.
  auto tile_clk = [&](size_t tm, size_t tn, bool m_path) {
    const double elems = static_cast<double>(tm) * static_cast<double>(tn);
    vw                 = vw_full;
    const bool nonswap = config.has_tensile_params() && !config.tensile().source_swap;
    const size_t ew    = m_path ? vw_edge : vw_full;
    // The D store path with elements of `elem_bytes`: the full-width store in the kernel's lane layout plus,
    // on an edge path, the extra time of each edge-path store instruction (lanes of min(ew x bytes, 16 B)).
    auto store_path_clk = [&](double elem_bytes) {
      double clk = store_clk(elems, elem_bytes, nonswap ? tm : 0);
      if (m_path || tn < MT_N) {
        const double lane_bytes = std::min(static_cast<double>(ew) * elem_bytes,
                                           static_cast<double>(h::EPILOGUE_BYTES_PER_VECTORIZED_STORE));
        const double insts      = elems / (lanes * waves * (lane_bytes / elem_bytes));
        clk += insts * (m_path ? edge_extra_clk(lane_bytes) : h::GFX1250_EDGE_STORE_EXTRA_CLK_N);
      }
      return clk;
    };
    const double t = store_path_clk(d_bytes);
    if (context.splitting_factor <= 1) return t;
    const double ws = static_cast<double>(h::EPILOGUE_WORKSPACE_BYTES_PER_ELEM);
    // Parallel reduction: every split workgroup stores its f32 partial through the D store code (SrdD moved
    // to the split's slice of the workspace): D's lane layout, edge paths and temporal hint, 4 B elements.
    if (context.reduction_strategy == reduction_t::parallel) return store_path_clk(ws);
    // In-kernel linear fixup (Components/StreamK.py storeBranchesCommon): peers store their f32 partials in the
    // flat workspace layout and set a device-scope flag; the tile's owner then, once per peer, busy-polls that
    // flag, resets it and reads the partial with per-lane loads, and finally stores D.  The handshake repeats
    // for each of the F - 1 partials (measured: fixed time per partial, linear in F - 1, the same for 1x1 and
    // cluster kernels); only the tiles' owners read, so they share the per-lane L2 peak.
    const double n_partials = static_cast<double>(context.splitting_factor - 1);
    const double partials   = n_partials * elems * ws;
    const double owners     = std::max(writers / static_cast<double>(context.splitting_factor), 1.0);
    const double read_bw    = std::min(h::GFX1250_LANE_LOAD_WGP_B_PER_CLK, h::GFX1250_LANE_LOAD_L2_B_PER_CLK / owners);
    return store_clk(elems, ws) + (h::GFX1250_DRAM_LATENCY_CLK + n_partials * h::GFX1250_SK_FIXUP_HANDSHAKE_CLK +
                                   partials / read_bw + t);
  };

  // A grid within one wave finishes with its slowest tile; a longer one averages the tile types.
  const size_t mr = (M % MT_M) ? M % MT_M : MT_M, nr = (N % MT_N) ? N % MT_N : MT_N;
  const bool me = M % MT_M != 0, ne = N % MT_N != 0;
  const double fm = (me && context.grid_m > 1) ? 1.0 / static_cast<double>(context.grid_m) : (me ? 1.0 : 0.0);
  const double fn = (ne && context.grid_n > 1) ? 1.0 / static_cast<double>(context.grid_n) : (ne ? 1.0 : 0.0);
  const double t_in = (fm < 1.0 && fn < 1.0) ? tile_clk(MT_M, MT_N, cluster_m_edge) : 0.0;
  const double t_m  = (me && fn < 1.0) ? tile_clk(mr, MT_N, true) : 0.0;
  const double t_n  = (ne && fm < 1.0) ? tile_clk(MT_M, nr, cluster_m_edge) : 0.0;
  const double t_mn = (me && ne) ? tile_clk(mr, nr, true) : 0.0;
  return (context.num_output_tiles <= context.n_cu)
             ? std::max({t_in, t_m, t_n, t_mn})
             : (1 - fm) * (1 - fn) * t_in + fm * (1 - fn) * t_m + (1 - fm) * fn * t_n + fm * fn * t_mn;
}

// Determine the epilogue latency of a single tile.
double compute_epilogue_latency(const problem_t& problem,
                                const hardware_t& hardware,
                                const config_t& config,
                                const context_t& context,
                                double* scalar_store_fraction) {
  if (hardware.is_cdna5()) {
    if (scalar_store_fraction) *scalar_store_fraction = 0.0;
    return compute_epilogue_latency_cdna5(problem, hardware, config, context);
  }
  // In epilogue:
  // 1. ACC -> VGPR
  // 2. Alpha/beta scaling
  // 3. Bias operations
  // 4. Activation functions
  // 5. Accumulator conversions
  // 6. Global memory stores

  // Items 2, 3, 4 are conditionally executed based on the problem.
  // For instance, if Beta=0, we skip a bunch of operations.
  // We skip bias and activation functions if they are not present.
  // Herein, we consider the simplest case for now: Alpha=1, Beta=0, and no bias/activation
  // functions. Skipping items 2, 3, 4, and 5 for now.

  // Extract parameters
  const size_t M = problem.size.m;
  const size_t N = problem.size.n;

  const size_t N_CU = context.n_cu;

  const size_t MT_M = config.mt.m;
  const size_t MT_N = config.mt.n;

  const size_t num_active_cus          = context.active_cus;
  const size_t splitting_factor        = context.splitting_factor;
  const double d_bytes                 = context.d_bytes;
  const size_t grid_m                  = context.grid_m;
  const size_t grid_n                  = context.grid_n;
  const size_t num_output_tiles        = context.num_output_tiles;
  const bool debug                     = context.debug;
  const reduction_t reduction_strategy = context.reduction_strategy;
  const bool is_parallel_reduction     = (reduction_strategy == reduction_t::parallel);

  if (d_bytes == 0.0) return 0.0;

  const size_t WAVEFRONT_SIZE = kernel_wavefront_size(hardware, config);
  constexpr size_t STORE_PATTERN_IDEAL = 0;
  constexpr size_t STORE_PATTERN_NARROW = 1;
  constexpr size_t STORE_PATTERN_WIDE_SPLIT = 2;
  constexpr size_t STORE_PATTERN_SCALAR_EDGE = 3;

  const size_t wave_group_m_epi       = context.wave_group.m;
  const size_t wave_group_n_epi       = context.wave_group.n;
  const size_t wave_num_epi           = wave_group_m_epi * wave_group_n_epi;
  const size_t wave_issue_parallelism = std::min(wave_num_epi, hardware.simds_per_cu());
  const double wave_batches =
      std::ceil(static_cast<double>(wave_num_epi) / static_cast<double>(wave_issue_parallelism));

  // ACC->VGPR drain: keep this as a per-wave cost because waves can issue on
  // different SIMDs. Store issue below uses max(per-wave work, total work/SIMDs).
  const double acc_elems_per_thread =
      static_cast<double>(MT_M * MT_N) / (WAVEFRONT_SIZE * wave_num_epi);
  const double mi_reg_per_out = std::max(1.0, data_type_to_bytes(problem.mi_dtype) / 4.0);
  const double reads_per_wave = acc_elems_per_thread * mi_reg_per_out;
  // ACC reads and the bounds checks below are vector-ALU instructions.  Without
  // separate accumulation registers the results are already in VGPRs.
  const double valu_cycles = static_cast<double>(kernel_valu_cycles(hardware, config));
  const double L_acc_transfer =
      hardware.has_accumulation_registers()
          ? reads_per_wave * heuristic_defaults_t::EPILOGUE_VALU_INSTS_PER_ACC_READ * valu_cycles
          : 0.0;

  const size_t max_isa_store_elems = static_cast<size_t>(
      std::ceil(heuristic_defaults_t::EPILOGUE_BYTES_PER_VECTORIZED_STORE / d_bytes));
  const size_t requested_svw =
      (config.gwvw_d > 0) ? static_cast<size_t>(config.gwvw_d) : max_isa_store_elems;
  const size_t sector_bytes = heuristic_defaults_t::CACHE_LINE_BYTES;

  // TensileLite stores gwvw_d contiguous M elements per lane in both SourceSwap
  // modes, so a store only splits when it is wider than one buffer_store.
  const size_t natural_svw = max_isa_store_elems;

  // Device write bandwidth: mem3 x the occupancy quadratic, or on gfx1250 the epilogue-store
  // curve measured with plain stores: a wave's store instruction of B bytes takes a fixed time
  // plus B at the wave's rate, a WGP's waves share the WGP's rate, and the device meets its
  // store ceiling in a soft minimum.  The rates scale with mem3 as fractions of the measured
  // DRAM peak.  The K-split reduction reads its partials at the read bandwidth and writes D at
  // the store one.
  // Where the tile terms are measured, the stores land in the MALL when the device has one
  // (gfx1151 stores a tile at about twice its DRAM rate) and in DRAM when it has none.
  const bool measured_terms = heuristic_defaults_t::has_measured_tile_terms(hardware.arch);
  double store_bw           = ((measured_terms && hardware.has_MALL()) ? hardware.mem2_perf_ratio
                                                                        : hardware.mem3_perf_ratio) *
                              context.mem_bw_limited;
  // A device without a MALL stores the output's bytes at its measured rate.
  const double store_gb_per_s = heuristic_defaults_t::output_store_gb_per_s(hardware.arch);
  const bool   measured_store = measured_terms && !hardware.has_MALL() && store_gb_per_s > 0.0;
  if (measured_store) store_bw = store_gb_per_s / hardware.compute_clock_ghz * context.mem_bw_limited;
  const double reduce_bw    = hardware.mem3_perf_ratio * context.write_mem_bw_limited;
  double reduce_write_bw    = reduce_bw;

  // Per-CU write bandwidth: total write BW shared among all writers.
  const size_t num_writers = std::max(num_active_cus, static_cast<size_t>(1));
  const double per_cu_store_bw =
      (store_bw > 0.0) ? store_bw / static_cast<double>(num_writers) : 0.0;

  struct wave_store_plan_t {
    double active_elements = 0.0;
    double store_insts = 0.0;
    double issue_insts = 0.0;
    double sectors = 0.0;
    double useful_bytes = 0.0;
    double sector_bytes = 0.0;
    size_t pattern = STORE_PATTERN_IDEAL;
  };

  struct tile_epilogue_plan_t {
    // Per-wave store metrics summed over all waves of the tile (store_insts,
    // issue_insts, sectors, useful_bytes, sector_bytes, pattern).
    wave_store_plan_t store{};
    double acc_read = 0.0;
    double bounds = 0.0;
    double store_issue = 0.0;
    double store_memory = 0.0;
    double reduction = 0.0;
    double sector_efficiency = 1.0;
    double active_waves = 0.0;
    double max_wave_issue = 0.0;

    double total() const { return acc_read + bounds + store_issue + store_memory + reduction; }
  };

  auto wave_range = [](size_t extent, size_t parts, size_t idx) {
    const size_t begin = (extent * idx) / parts;
    const size_t end   = (extent * (idx + 1)) / parts;
    return std::pair<size_t, size_t>{begin, std::max(begin, end)};
  };

  auto active_extent = [](std::pair<size_t, size_t> r, size_t valid) {
    if (r.first >= valid) return static_cast<size_t>(0);
    return std::min(r.second, valid) - r.first;
  };

  auto compute_wave_store_plan = [&](size_t active_m,
                                     size_t active_n,
                                     bool scalar_path,
                                     double store_elem_bytes) -> wave_store_plan_t {
    wave_store_plan_t plan{};
    const size_t active_elements = active_m * active_n;
    if (active_elements == 0) return plan;

    const size_t axis_natural = std::min(natural_svw, active_m);
    const size_t logical_svw = scalar_path ? static_cast<size_t>(1) : requested_svw;
    const size_t contiguous_svw = scalar_path ? static_cast<size_t>(1) : std::min(logical_svw, axis_natural);
    const size_t split_count =
        scalar_path ? static_cast<size_t>(1) : math::safe_ceil_div(logical_svw, contiguous_svw);

    if (scalar_path) {
      plan.pattern = STORE_PATTERN_SCALAR_EDGE;
    } else if (logical_svw < axis_natural) {
      plan.pattern = STORE_PATTERN_NARROW;
    } else if (logical_svw > axis_natural) {
      plan.pattern = STORE_PATTERN_WIDE_SPLIT;
    } else {
      plan.pattern = STORE_PATTERN_IDEAL;
    }

    const double logical_groups =
        std::ceil(static_cast<double>(active_elements) /
                  (static_cast<double>(WAVEFRONT_SIZE) * static_cast<double>(logical_svw)));
    plan.store_insts = logical_groups * static_cast<double>(split_count);

    // Split stores pay extra address/exec manipulation per sub-store.
    double address_issue = 0.0;
    if (plan.pattern == STORE_PATTERN_WIDE_SPLIT) address_issue = plan.store_insts;
    plan.issue_insts = plan.store_insts + address_issue;

    plan.useful_bytes = static_cast<double>(active_elements) * store_elem_bytes;

    // Count memory sectors per logical store group.  Ideal/narrow paths coalesce
    // the group payload; wide-split paths touch one sector group per contiguous
    // sub-run.
    const double useful_per_group  = plan.useful_bytes / logical_groups;
    const double subrun_bytes = useful_per_group / static_cast<double>(split_count);
    const double sectors_per_group = static_cast<double>(split_count) *
                                     std::ceil(subrun_bytes / static_cast<double>(sector_bytes));
    plan.sectors = logical_groups * sectors_per_group;

    if (!scalar_path && !tparams(config).source_swap)
      plan.sectors *= heuristic_defaults_t::EPILOGUE_NONSWAP_STORE_TRAFFIC;

    plan.sector_bytes = plan.sectors * static_cast<double>(sector_bytes);
    plan.active_elements = static_cast<double>(active_elements);
    return plan;
  };

  // Edge tile detection
  const bool has_interior  = (M >= MT_M && N >= MT_N);
  const bool has_m_edge    = (M % MT_M != 0);
  const bool has_n_edge    = (N % MT_N != 0);
  const size_t m_remainder = has_m_edge ? (M % MT_M) : MT_M;
  const size_t n_remainder = has_n_edge ? (N % MT_N) : MT_N;

  auto compute_tile_epilogue =
      [&](size_t tile_m, size_t tile_n, bool scalar_path) -> tile_epilogue_plan_t {
    tile_epilogue_plan_t tile{};
    tile.acc_read = L_acc_transfer;
    const bool edge_path = scalar_path || tile_m != MT_M || tile_n != MT_N;
    // Split-K main kernels write an f32 partial to workspace (not the final
    // output), for BOTH the in-kernel tree reduction and the separate parallel
    // (PostGSU) reduction.
    const double store_elem_bytes =
        (splitting_factor > 1)
            ? static_cast<double>(heuristic_defaults_t::EPILOGUE_WORKSPACE_BYTES_PER_ELEM)
            : d_bytes;

    double max_wave_store_insts  = 0.0;
    double max_wave_sector_bytes = 0.0;
    for (size_t wg_m = 0; wg_m < wave_group_m_epi; ++wg_m) {
      const auto m_range = wave_range(MT_M, wave_group_m_epi, wg_m);
      const size_t active_m = active_extent(m_range, tile_m);
      for (size_t wg_n = 0; wg_n < wave_group_n_epi; ++wg_n) {
        const auto n_range = wave_range(MT_N, wave_group_n_epi, wg_n);
        const size_t active_n = active_extent(n_range, tile_n);
        wave_store_plan_t wave =
            compute_wave_store_plan(active_m, active_n, scalar_path, store_elem_bytes);
        if (wave.active_elements == 0.0) continue;

        tile.active_waves += 1.0;
        tile.store.store_insts += wave.store_insts;
        tile.store.issue_insts += wave.issue_insts;
        tile.store.sectors += wave.sectors;
        tile.store.useful_bytes += wave.useful_bytes;
        tile.store.sector_bytes += wave.sector_bytes;
        tile.max_wave_issue  = std::max(tile.max_wave_issue, wave.issue_insts);
        max_wave_store_insts  = std::max(max_wave_store_insts, wave.store_insts);
        max_wave_sector_bytes = std::max(max_wave_sector_bytes, wave.sector_bytes);
        tile.store.pattern = std::max(tile.store.pattern, wave.pattern);
      }
    }

    // Critical path over SIMD-issue lanes: max of the serialized-batch bound
    // (wave_batches x max_wave, since waves run in ceil(wave_num/simds) rounds)
    // and the throughput bound (total / wave_issue_parallelism).
    auto critical_path = [&](double max_wave, double total) {
      return std::max(max_wave * wave_batches,
                      total / static_cast<double>(wave_issue_parallelism));
    };

    tile.bounds                       = edge_path
                                            ? heuristic_defaults_t::EPILOGUE_VALU_INSTS_PER_BOUNDS_CHECK * valu_cycles *
                            critical_path(max_wave_store_insts, tile.store.store_insts)
                                            : 0.0;
    const double store_issue_parallel = critical_path(tile.max_wave_issue, tile.store.issue_insts);
    tile.store_issue                  = store_issue_parallel;
    // The traffic of the stores is all their sectors: the SIMDs issuing in parallel shorten
    // the issue, not the bytes (charged as such where the tile terms are measured).  Where the
    // store rate is measured it is the rate of the output's own bytes.
    const double store_memory_bytes = measured_store   ? tile.store.useful_bytes
                                      : measured_terms ? tile.store.sector_bytes
                                                       : critical_path(max_wave_sector_bytes, tile.store.sector_bytes);
    tile.store_memory = (per_cu_store_bw > 0.0)
        ? store_memory_bytes / per_cu_store_bw
        : 0.0;
    tile.sector_efficiency =
        (tile.store.sector_bytes > 0.0) ? tile.store.useful_bytes / tile.store.sector_bytes : 1.0;

    // Per-tile K-split reduction (in-kernel: spinlock/tree/atomic).  This still
    // uses byte movement plus fixed sync terms because the reduction path is
    // serialized by inter-WG handoff rather than by D-store coalescing alone.
    // (Where the fixup is measured it is charged once for the kernel, in compute_total_latency.)
    if (splitting_factor > 1 && !is_parallel_reduction && !measured_terms) {
      size_t n_partials = splitting_factor - 1;
      double per_cu_reduce_bw = reduce_bw / static_cast<double>(num_output_tiles);
      double partial_bytes    = static_cast<double>(n_partials) * tile_m * tile_n *
                             heuristic_defaults_t::EPILOGUE_WORKSPACE_BYTES_PER_ELEM;
      double store_bytes = static_cast<double>(tile_m) * tile_n * store_elem_bytes;

      double L_poll_wait = store_bytes / per_cu_store_bw;
      double L_sync      = L_poll_wait + static_cast<double>(n_partials) *
                                        (heuristic_defaults_t::EPILOGUE_SALU_OVERHEAD +
                                         2.0 * heuristic_defaults_t::L_BARRIER +
                                         heuristic_defaults_t::EPILOGUE_L_SMEM);

      double L_partial_read = partial_bytes / per_cu_reduce_bw;
      double L_accumulate =
          static_cast<double>(n_partials * tile_m * tile_n) / WAVEFRONT_SIZE;
      double L_partial_write = static_cast<double>(tile_m) * tile_n * d_bytes /
                               (reduce_write_bw / static_cast<double>(num_output_tiles));
      tile.reduction         = L_sync + L_partial_read + L_accumulate + L_partial_write;
    }

    return tile;
  };

  // Evaluate all tile types
  tile_epilogue_plan_t epilogue_interior;
  tile_epilogue_plan_t epilogue_n_edge;
  tile_epilogue_plan_t epilogue_m_edge;
  tile_epilogue_plan_t epilogue_corner;
  if (has_interior) epilogue_interior = compute_tile_epilogue(MT_M, MT_N, false);
  // Where the tile terms are measured, a tile with fewer columns of N than its width costs what
  // a whole one does: 2560 rows x 4, 16, 64, 128 and 256 tokens, 19 kernels at one workgroup per
  // tile, take the same within 10% up to the tile's width on gfx1150 (64x256x64 at K = 256: 49,
  // 51, 50, 56, 55 us), and on gfx1151 a tile with 4 tokens takes what a full one does.
  const size_t n_edge_cols = measured_terms ? MT_N : n_remainder;
  if (has_n_edge) epilogue_n_edge = compute_tile_epilogue(MT_M, n_edge_cols, false);
  if (has_m_edge) epilogue_m_edge = compute_tile_epilogue(m_remainder, MT_N, true);
  if (has_m_edge && has_n_edge)
    epilogue_corner = compute_tile_epilogue(m_remainder, n_edge_cols, true);

  // Aggregate per-tile-type costs into a representative per-tile epilogue.  At
  // most one M-row and one N-column are partial (edge/scalar) tiles; their weight
  // depends on tile count.  Few tiles (<= N_CU) run concurrently so the slowest
  // sets wall-clock (max); many tiles pipeline, so weight by count-fraction
  // (1/grid per edge direction) so a lone scalar edge can't dominate a big grid.
  const double f_m_edge          = has_m_edge ? 1.0 / static_cast<double>(grid_m) : 0.0;
  const double f_n_edge          = has_n_edge ? 1.0 / static_cast<double>(grid_n) : 0.0;
  const double w_interior = (1.0 - f_m_edge) * (1.0 - f_n_edge);
  const double w_m_edge   = f_m_edge * (1.0 - f_n_edge);
  const double w_n_edge   = (1.0 - f_m_edge) * f_n_edge;
  const double w_corner   = f_m_edge * f_n_edge;
  const double weighted_epilogue = w_interior * epilogue_interior.total() +
                                   w_m_edge * epilogue_m_edge.total() +
                                   w_n_edge * epilogue_n_edge.total() +
                                   w_corner * epilogue_corner.total();
  const double max_epilogue = std::max({epilogue_interior.total(), epilogue_n_edge.total(),
                                        epilogue_m_edge.total(), epilogue_corner.total()});

  const bool few_tiles = (num_output_tiles <= N_CU);
  double L_epilogue = few_tiles ? max_epilogue : weighted_epilogue;

  // selected_epilogue is only used for the debug term breakdown below.
  tile_epilogue_plan_t selected_epilogue = epilogue_interior;
  if (few_tiles) {
    for (const auto& c : {epilogue_interior, epilogue_m_edge, epilogue_n_edge, epilogue_corner})
      if (c.total() == max_epilogue) selected_epilogue = c;
  } else {
    double best_w = -1.0;
    const std::pair<const tile_epilogue_plan_t*, double> cands[4] = {
        {&epilogue_interior, w_interior}, {&epilogue_m_edge, w_m_edge},
        {&epilogue_n_edge, w_n_edge},     {&epilogue_corner, w_corner}};
    for (const auto& c : cands)
      if (c.second > best_w) { best_w = c.second; selected_epilogue = *c.first; }
  }

  // Fraction of the representative epilogue that is scalar-edge store work: a
  // serialized per-element predicated loop exposed only when store-bound.
  // Reported so compute_tile_latency can gate its amplification on store_exposure.
  if (scalar_store_fraction != nullptr) {
    auto store_terms = [](const tile_epilogue_plan_t& p) {
      return p.bounds + p.store_issue + p.store_memory;
    };
    double scalar_store_cost = 0.0;
    if (few_tiles) {
      if (selected_epilogue.store.pattern == STORE_PATTERN_SCALAR_EDGE)
        scalar_store_cost = store_terms(selected_epilogue);
    } else {
      scalar_store_cost = w_m_edge * store_terms(epilogue_m_edge) +
                          w_corner * store_terms(epilogue_corner);
    }
    *scalar_store_fraction =
        (L_epilogue > 0.0) ? std::clamp(scalar_store_cost / L_epilogue, 0.0, 1.0) : 0.0;
  }

  if (debug) {
    OLOG_DEBUG("epi_wave_num: " << int(wave_num_epi));
    OLOG_DEBUG("epi_acc_elems_per_thread: " << acc_elems_per_thread);
    OLOG_DEBUG("epi_mi_reg_per_out: " << mi_reg_per_out);
    OLOG_DEBUG("epi_reads_per_wave: " << reads_per_wave);
    OLOG_DEBUG("L_epilogue_interior: " << epilogue_interior.total());
    OLOG_DEBUG("L_epilogue_n_edge: " << epilogue_n_edge.total());
    OLOG_DEBUG("L_epilogue_m_edge: " << epilogue_m_edge.total());
    OLOG_DEBUG("L_epilogue_corner: " << epilogue_corner.total());
    OLOG_DEBUG("epi_requested_svw: " << requested_svw);
    OLOG_DEBUG("epi_natural_svw: " << natural_svw);
    OLOG_DEBUG("epi_max_isa_svw: " << max_isa_store_elems);
    OLOG_DEBUG("epi_store_svw_meta: " << config.gwvw_d);
    OLOG_DEBUG("epi_wave_issue_parallelism: " << wave_issue_parallelism);
    OLOG_DEBUG("epi_wave_batches: " << wave_batches);
    OLOG_DEBUG("epi_store_pattern: " << selected_epilogue.store.pattern);
    OLOG_DEBUG("epi_store_insts: " << selected_epilogue.store.store_insts);
    OLOG_DEBUG("epi_store_issue_insts: " << selected_epilogue.store.issue_insts);
    OLOG_DEBUG("epi_store_sectors: " << selected_epilogue.store.sectors);
    OLOG_DEBUG("epi_store_useful_bytes: " << selected_epilogue.store.useful_bytes);
    OLOG_DEBUG("epi_store_sector_bytes: " << selected_epilogue.store.sector_bytes);
    OLOG_DEBUG("epi_store_sector_efficiency: " << selected_epilogue.sector_efficiency);
    OLOG_DEBUG("epi_active_waves: " << selected_epilogue.active_waves);
    OLOG_DEBUG("epi_L_acc_read: " << selected_epilogue.acc_read);
    OLOG_DEBUG("epi_L_bounds: " << selected_epilogue.bounds);
    OLOG_DEBUG("epi_L_store_issue: " << selected_epilogue.store_issue);
    OLOG_DEBUG("epi_L_store_memory: " << selected_epilogue.store_memory);
    OLOG_DEBUG("epi_L_reduce: " << selected_epilogue.reduction);
  }

  return L_epilogue;
}

// Resident workgroups of the co-residency terms of the tile model.  W4A16 logic entries declare
// CUOccupancy per WGP, so they take the context's count, which can be a fraction (one 16-wave
// workgroup per WGP is half a workgroup per CU).  The terms were fitted for every other kernel
// with the occupancy taken per CU, and keep it.
static double compute_resident_wgs(const problem_t& problem,
                                   const hardware_t& hardware,
                                   const config_t& config,
                                   const context_t& context) {
  if (is_w4a16(problem, hardware)) return context.resident_wgs;
  return resident_wgs_per_cu(static_cast<double>(config.occupancy), context.tile_schedule, context.num_wgs,
                             context.active_cus);
}

// Compute the latency to compute a tile.
//
// Kernel structure (per WG):
//   Prologue  -- first-load stall (PGR prefetches)
//   MainLoop  -- L_main (steady-state) + L_ngll (drain) + L_nll (terminal)
//                + L_tail (partial K-tail iter) + K-loop penalties
//   Epilogue  -- per-tile output stores
//   Total     -- Prologue + MainLoop + Epilogue
double compute_tile_latency(const problem_t& problem,
                            const hardware_t& hardware,
                            const config_t& config,
                            const context_t& context) {
  assert(config.mt.m > 0 && config.mt.n > 0 && config.mt.k > 0);
  assert(config.mi.m > 0 && config.mi.n > 0 && config.mi.k > 0);
  assert(problem.size.m > 0 && problem.size.n > 0);
  assert(context.a_bytes > 0 && context.b_bytes > 0);
  assert(context.splitting_factor > 0);

  // ---------------------------------------------------------------------------
  // 0. Extract parameters and compute per-K-iter base costs
  // ---------------------------------------------------------------------------
  const size_t K      = problem.size.k;
  const size_t MT_K   = config.mt.k;
  const int    a_bits = datatype_to_bits(problem.a_dtype);
  const int    b_bits = datatype_to_bits(problem.b_dtype);
  const long   pgr    = static_cast<long>(tparams(config).prefetch_global_read);

  const size_t splitting_factor = context.splitting_factor;
  const size_t k_per_split      = context.k_per_split;
  const auto&  heuristic        = context.heuristic;
  const bool   debug            = context.debug;

  // Per-K-iter cycle costs (simple MFMA-only compute model; bytes/BW memory).
  double L_compute = compute_mt_compute_latency(problem, hardware, config);
  if (is_w4a16(problem, hardware)) L_compute += compute_w4a16_dequant_latency(problem, hardware, config);
  double l2_hit = 0.0, l2_cycles = 0.0, L_mem_floor = 0.0, l2_iter_bytes = 0.0, dram_iter_bytes = 0.0,
         dram_cycles = 0.0;
  double L_mem  = hardware.is_cdna5()
                      ? compute_memory_latency_cdna5(problem, hardware, config, context, &l2_hit,
                                                     &l2_cycles, &L_mem_floor, &l2_iter_bytes,
                                                     &dram_iter_bytes, &dram_cycles)
                      : compute_memory_latency(problem, hardware, config, context);
  // gfx1250 refit: scale of the read times (L_mem is the max of the L2 and DRAM times).
  if (hardware.is_cdna5()) {
    const double mem_scale = heuristic_defaults_t::GFX1250_FIT_MEM_SCALE;
    L_mem *= mem_scale;
    l2_cycles *= mem_scale;
    dram_cycles *= mem_scale;
    L_mem_floor *= mem_scale;
  }

  // LDS read time that narrow M/N-contiguous reads (VectorWidth * bpe below a
  // bank) add over the full-width floor.  The LDS pipe feeds the MFMAs, so only
  // the part that outlasts both the floor and the MFMA work is exposed.
  const double L_lds_read   = compute_local_read_latency(problem, hardware, config);
  const double L_lds_floor  = compute_local_read_latency(problem, hardware, config, true);
  const double L_local_read = std::max(0.0, L_lds_read - std::max(L_compute, L_lds_floor));

  // ---------------------------------------------------------------------------
  // Workgroup co-residency.  The MFMA-only L_compute spreads a tile's MFMAs over
  // every SIMD of the CU and ignores how many WGs overlap across WG boundaries.
  //  - Only SIMDs that resident waves occupy run MFMAs; a WG brings
  //    wave_group_m x wave_group_n x local_split_u waves.
  //  - wg_score in [0,1] scales L_compute for cross-WG overlap; the 1/score
  //    multiplier is capped at 1.5x so it can't dominate the prediction.
  // Both count the WGs actually resident, which the kernel's occupancy caps, so
  // register-starved kernels are still penalised.
  // ---------------------------------------------------------------------------
  const double wgs_per_cu = compute_resident_wgs(problem, hardware, config, context);
  const auto& tp            = tparams(config);
  const dim3_t& waves       = context.wave_group;
  const double simds_per_cu = static_cast<double>(hardware.simds_per_cu());
  const double waves_per_wg = static_cast<double>(waves.m * waves.n * waves.k);
  // W4A16 counts the co-residency target in waves (the workgroup slots on every SIMD): its
  // one-WG/CU kernels are the 16-wave tiles.
  const bool w4 = is_w4a16(problem, hardware);
  const double wg_score = w4
      ? std::clamp(wgs_per_cu * waves_per_wg / (heuristic_defaults_t::TARGET_WG_SLOTS_PER_CU * simds_per_cu), 0.0, 1.0)
      : std::clamp(wgs_per_cu / heuristic_defaults_t::TARGET_WG_SLOTS_PER_CU, 0.0, 1.0);
  constexpr double PER_WAVE_MIN_SCORE = 1.0 / 1.5;
  const double per_wave_score =
      hardware.is_cdna5() ? 1.0 : std::max(wg_score, PER_WAVE_MIN_SCORE);

  const double simds_busy = std::min(simds_per_cu, waves_per_wg * wgs_per_cu);

  // gfx1250 BF16 WMMA: the workgroup's waves issue on their own SIMDs at the measured interval for the number of
  // its waves sharing a SIMD; co-resident workgroups are priced at the end of the tile.
  const bool wmma_bf16 = hardware.is_cdna5() && config.mi.m == 16 && config.mi.n == 16 && config.mi.k == 32 &&
                         problem.mi_dtype == data_type_t::BFloat16;
  const double wg_simds = std::min(simds_per_cu, waves_per_wg);
  const double wg_wps   = std::max(1.0, waves_per_wg / simds_per_cu);
  const double n_mi     = static_cast<double>(compute_number_matrix_instructions(config.mt, config.mi));
  if (wmma_bf16)
    L_compute = n_mi / wg_simds * wmma_bf16_issue(wg_wps);
  else
    L_compute = L_compute / per_wave_score * (simds_per_cu / simds_busy);
  L_compute += L_local_read;

  // LDS-read latency the WMMAs of one sub-iteration (MI_K of K) leave uncovered.
  // PrefetchLocalRead issues the next sub-iteration's reads before this one's WMMAs; HalfPLR
  // (1 = A, 2 = B, 3 = both) issues only half of the selected operand's reads early and the
  // rest mid-MAC, giving that operand half the WMMA time.  Each operand's exposure is weighted
  // by its share of the sub-iteration's LDS reads (wave.m rows of A, wave.n rows of B).
  double L_lds_latency          = 0.0;
  const double lds_read_latency =
      hardware.is_cdna5() ? heuristic_defaults_t::GFX1250_LDS_READ_LATENCY_CLK : 0.0;
  if (lds_read_latency > 0.0 && tp.prefetch_local_read >= 0) {
    const dim3_t wave        = compute_wave_share(config);
    const double sub_iters   = std::max(1.0, static_cast<double>(wave.k) / config.mi.k);
    const double wmma_cycles = static_cast<double>(hardware.get_mi_latency(
                                   config.mi.m, config.mi.n, config.mi.k, problem.mi_dtype)) *
                               static_cast<double>(hardware.parallel_mi_cu);
    const double sub_iter_wmma = (static_cast<double>(wave.m) / config.mi.m) *
                                 (static_cast<double>(wave.n) / config.mi.n) * wmma_cycles;
    auto exposed = [&](bool half) {
      const double cover = (tp.prefetch_local_read == 0) ? 0.0
                           : half                         ? 0.5 * sub_iter_wmma
                                                          : sub_iter_wmma;
      return std::max(0.0, lds_read_latency - cover);
    };
    const double share_a = static_cast<double>(wave.m) / static_cast<double>(wave.m + wave.n);
    L_lds_latency = (share_a * exposed(tp.half_plr & 1) + (1.0 - share_a) * exposed(tp.half_plr & 2)) *
                    sub_iters;
  }
  L_compute += L_lds_latency;
  // gfx1250 refit: scale of the per-K-iteration compute time.
  if (hardware.is_cdna5()) L_compute *= heuristic_defaults_t::GFX1250_FIT_COMPUTE_SCALE;

  // XF32 / BF16-from-f32 conversion, charged per main-loop iter.
  // TODO: gfx90a also lacks native TF32 and should get CVT overhead, but
  // enabling it changes rankings — address in a separate PR.
  double L_cvt = 0.0;
  if (!hardware.has_native_TF32() &&
      hardware.arch != hardware_t::architecture_t::gfx90a) {
    if (problem.mi_dtype == data_type_t::XFloat32)
      L_cvt = compute_cvt_overhead(problem, hardware, config);
    else if (a_bits == 32 && b_bits == 32 &&
             problem.mi_dtype == data_type_t::BFloat16)
      L_cvt = compute_cvt_overhead_x1(problem, hardware, config);
  }

  // K-loop structure.  ISA splits K into floor(K/MT_K) full iters + a tail;
  // split-K shards the full iters across WGs.  The tail iter is charged to
  // every WG (a uniform charge that models better than StreamK's per-tile tail).
  const long total_full_iters = static_cast<long>(K / MT_K);
  // (Where the tile terms are measured, a Stream-K grid of more workgroups than tiles gives
  // each workgroup its even share of the iterations, as context_t::k_per_split.)
  const bool even_k_share = heuristic_defaults_t::has_measured_tile_terms(hardware.arch) &&
                            config.stream_k > 0 && context.num_wgs > context.num_output_tiles;
  const long k_iters          = even_k_share
                                    ? std::max<long>(static_cast<long>(math::safe_ceil_div(
                                          static_cast<size_t>(total_full_iters) * context.num_output_tiles,
                                          context.num_wgs)), total_full_iters > 0 ? 1 : 0)
                                    : (splitting_factor > 1)
                                    ? static_cast<long>(math::safe_ceil_div(
                                 static_cast<size_t>(total_full_iters), splitting_factor))
                                    : total_full_iters;
  const long num_main_iters = std::max<long>(k_iters - pgr, 0);
  const long num_ngll_iters = (k_iters > 0 && pgr > 1)
      ? std::min<long>(pgr - 1, k_iters - 1) : 0;
  const size_t tail_k = K % MT_K;

  // Tail-iter shape, shared by L_tail and the PGR fill term below.  Both are
  // tail_k / MT_K; computing once keeps them in sync (zero when K % MT_K == 0).
  const double tail_fraction = static_cast<double>(tail_k) / static_cast<double>(MT_K);

  // K-loop issue-efficiency scale.
  const double eff_scale =
      (splitting_factor > 4) ? 1.0 : heuristic.main_loop_efficiency;

  // Edge / spatial waste penalty.  utilization is the ratio
  // of useful problem volume to launched volume; the kernel still pays for
  // the launched volume, so per-iter latency scales by 1/utilization.
  // Where the tile terms are measured there is no penalty: a tile that the problem does not
  // fill runs every instruction of a full one, which L_compute already charges, and no more
  // (measured: the time of a partly used tile is that of a full one, not 1/utilization of it).
  const bool   wg_costs    = heuristic_defaults_t::has_measured_tile_terms(hardware.arch);
  const double utilization = wg_costs ? 1.0 : calculate_work_utilization(problem, config);
  const double effective_tile_penalty =
      (utilization > 1e-9) ? (1.0 / utilization) : 1.0;
  // The compute terms' penalty leaves out sub-MFMA waste, which L_compute already pays.
  const double compute_utilization = wg_costs ? 1.0 : calculate_compute_utilization(problem, config);
  const double compute_tile_penalty =
      (compute_utilization > 1e-9) ? (1.0 / compute_utilization) : 1.0;

  // ---------------------------------------------------------------------------
  // 1. Prologue (PGR first-load stall)
  // ---------------------------------------------------------------------------
  // Load-to-use latency the global-read prefetch leaves uncovered (zero unless the hardware
  // has measured memory latencies).  A tile's load issues PGR-1 iterations before the tile is
  // used and lands after its latency plus its own transfer through L2.  While the device is
  // DRAM-bound the other CUs' loads overlap that latency, so the shared DRAM time is not part
  // of it.  PrefetchGL2 pulls the tile into L2 that many iterations earlier, so its load then
  // sees only L2 latency.  (Tensor-DMA kernels with PGR >= 2 replace L_latency_iter in the L_main
  // block below with the stall of the kernel's issue/wait recurrence.)
  double L_latency_iter  = 0.0;
  double L_latency_first = 0.0;
  if (hardware.is_cdna5()) {
    const double L_iter   = (pgr <= 1) ? L_mem + L_compute * compute_tile_penalty
                                       : std::max(L_mem, L_compute * compute_tile_penalty);
    double lat_l2   = heuristic_defaults_t::GFX1250_L2_LATENCY_CLK;
    double lat_dram = heuristic_defaults_t::GFX1250_DRAM_LATENCY_CLK;
    // A tensor-DMA load waits its measured loaded latency, which grows with the device's
    // throughput at that level (bytes per K-iteration over the iteration time, B/clk).
    if (tp.tdm_inst != 0 && L_iter > 0.0) {
      lat_l2   = heuristic_defaults_t::GFX1250_TDM_L2_LAT0_CLK +
                 heuristic_defaults_t::GFX1250_TDM_L2_LAT_CLK_PER_BPC * l2_iter_bytes / L_iter;
      lat_dram = heuristic_defaults_t::GFX1250_TDM_DRAM_LAT0_CLK +
                 heuristic_defaults_t::GFX1250_TDM_DRAM_LAT_CLK_PER_BPC * dram_iter_bytes / L_iter;
    }
    // gfx1250 refit: scale of the load-to-use latencies.
    lat_l2 *= heuristic_defaults_t::GFX1250_FIT_LATENCY_SCALE;
    lat_dram *= heuristic_defaults_t::GFX1250_FIT_LATENCY_SCALE;
    const double lat_load = l2_hit * lat_l2 + (1.0 - l2_hit) * lat_dram;
    const double gl2_lead = hardware.is_cdna5()
                                ? static_cast<double>(std::max(tp.prefetch_gl2, 0)) * L_iter
                                : 0.0;
    const double lat_eff  = std::max(lat_l2, lat_load - gl2_lead);
    L_latency_iter =
        (pgr <= 1)
            ? lat_eff
            : std::max(0.0, lat_eff + l2_cycles - static_cast<double>(pgr - 1) * L_iter);
    L_latency_first = lat_load;
  }

  // The prologue stalls at vmcnt only on the oldest PGR load (~1 x L_mem);
  // skipped when k_iters == 0.  No ETP: loads are bounded to active lanes, so
  // OOB lanes generate no DRAM traffic (compute-only ETP is applied below).
  // On gfx1250 the prologue's prefetch is issued and waited on even when K is shorter than DepthU;
  // the tail loop then loads the window again.
  // A kernel without prefetch (PGR 0) has no load ahead of its loop: each main iteration loads
  // its own tile and computes it, so there is neither a prologue load nor a terminal iteration
  // on a tile loaded earlier.  (Charged as such where the per-workgroup costs are measured; the
  // other architectures keep the terms their constants were fitted with.)
  const double resident     = context.resident_wgs;
  const bool   no_prefetch  = wg_costs && pgr == 0;
  // The dot2 kernels have no tail loop: they run K % DepthU as one more iteration of the main
  // loop with the lanes past K masked.
  const bool   masked_tail  = wg_costs && config.mi.m == 1 && config.mi.n == 1 && config.mi.k == 64;
  const double L_load_round_trip = heuristic_defaults_t::load_latency_cycles(hardware.arch) / resident;
  // Rounds of resident workgroups the kernel takes.
  const double resident_rounds   = std::max(static_cast<double>(context.num_timesteps) / resident, 1.0);
  const bool prologue_any = hardware.is_cdna5() && problem.size.k > 0;
  const double L_prologue =
      ((k_iters > 0 && !no_prefetch) || prologue_any) ? L_mem + L_latency_first : 0.0;

  // ---------------------------------------------------------------------------
  // 2. MainLoop = L_main + L_ngll + L_nll + L_tail + L_pgr_stall + bookkeeping
  //
  // ETP (= 1/utilization) applies only to compute terms: MFMA/LDS pipes spend
  // cycles on every wave-wide lane, so OOB lanes inflate compute time.  Memory
  // is bounded to active lanes, so its bytes are not ETP-scaled.
  // ---------------------------------------------------------------------------

  // L_main — steady-state main iters with load + compute overlap.  Falls
  // back to additive (non-overlapped) mode when pgr <= 1.  On gfx1151 a PGR 1 kernel was
  // measured to overlap as well (full kernel time = compute-only time).
  // Where the tile terms are measured, so do the kernels of matrix instructions without
  // prefetch: per K iteration the W4A16 WMMA kernels with PGR 0 take the time of their
  // instructions, alone on a WGP as with another workgroup on it (their operands go through
  // LDS, which holds an iteration while the next loads).  Only a kernel without that stage,
  // dot2, waits for its loads before it works.
  const bool lds_staged = wg_costs && !masked_tail;
  const bool additive_iter =
      (pgr <= 0 || (pgr == 1 && hardware.arch != hardware_t::architecture_t::gfx1151)) && !lds_staged;
  const double L_mem_stream         = L_mem * static_cast<double>(num_main_iters);
  const double L_compute_stream     = L_compute * static_cast<double>(num_main_iters);
  const double L_compute_stream_eff = L_compute_stream * compute_tile_penalty;
  // The workgroup's time on the tile outside the K loop: the resident workgroups spend theirs
  // side by side.
  const double L_setup = heuristic_defaults_t::tile_setup_cycles(hardware.arch) / resident;
  double L_main = additive_iter
      ? (L_mem_stream + L_compute_stream_eff)
      : std::max(L_mem_stream, L_compute_stream_eff);
  // Where it is measured, the memory stream and the compute of the K loop overlap as a soft
  // maximum (as on gfx1250 below): a loop whose memory time is a good part of its compute time
  // takes more than the larger of the two.
  if (!additive_iter && wg_costs) {
    const double sharpness = heuristic_defaults_t::kloop_overlap_sharpness(hardware.arch);
    const double hi = std::max(L_mem_stream, L_compute_stream_eff), lo = std::min(L_mem_stream, L_compute_stream_eff);
    if (sharpness > 0.0 && hi > 0.0) L_main = hi * std::pow(1.0 + std::pow(lo / hi, sharpness), 1.0 / sharpness);
  }
  L_main += L_setup;
  // gfx1250: the math overlaps the L2 and the DRAM read times as soft maxima, as measured on a K-loop of
  // tensor loads, LDS reads and WMMAs, and multicast delivery bounds the loop from below.
  if (hardware.is_cdna5() && pgr > 1) {
    const double c = L_compute_stream_eff;
    const double d = dram_cycles * static_cast<double>(num_main_iters);
    const double l = l2_cycles * static_cast<double>(num_main_iters);
    auto smax = [](double x, double y, double s) {
      const double hi = std::max(x, y), lo = std::min(x, y);
      return (hi > 0.0) ? hi * std::pow(1.0 + std::pow(lo / hi, s), 1.0 / s) : 0.0;
    };
    L_main = std::max({smax(c, l, heuristic_defaults_t::GFX1250_KLOOP_L2_OVERLAP),
                       smax(c, d, heuristic_defaults_t::GFX1250_KLOOP_DRAM_OVERLAP),
                       L_mem_floor * static_cast<double>(num_main_iters)});
    // gfx1250 tensor-DMA load-latency stall, from the kernel's issue/wait recurrence.
    // Code fact (KernelWriter.py: "wait for previous set of global reads", tdmWait(PGR - 1), then the
    // workgroup barrier; in the disassembled gfx1250 library kernels the loop is  tensor_load_to_lds ...
    // s_wait_tensorcnt 1 ... s_barrier ... ds_load): an iteration issues the load of the tile PGR
    // iterations ahead and then waits only for the load issued PGR-1 iterations earlier; the prologue
    // issues PGR loads back to back.  With e[j] the issue time in iteration j, c_it the wave's own time
    // per iteration (math + the iteration's fixed cost) and a load landing lat + S after its issue,
    //     e[j+1] = max(e[j], e[j-PGR+1] + lat + S) + c_it,
    // so PGR iterations span one load:  T = max(T_nostall, (c_it + lat + S) / PGR).  The former charge
    // (lat + S - (PGR-1) * L_iter) priced every iteration as if its own load had to land within it.
    // Microbenchmark (tensor-DMA bandwidth): without math (c_it = 0) this is the fitted
    // latency-bound law T = (lat0 + c X + S) / depth, where the loaded latency grows with the device
    // throughput X = bytes per iteration / T; T therefore solves a quadratic, as in the fit.
    // PrefetchGL2 issues the L2 prefetch of a tile that many iterations (of T) before its load, which then
    // waits the L2 latency at least.  No constant is introduced: lat0, c, S and the fixed cost are the
    // existing tensor-DMA bandwidth / K-loop numbers.  Per-lane loads and PGR <= 1 keep the charge above.
    if (tp.tdm_inst != 0) {
      const double depth = static_cast<double>(pgr);
      const double c1    = L_compute * compute_tile_penalty;
      const double fixed = heuristic_defaults_t::GFX1250_KITER_FIXED_CLK;
      const double c_it  = c1 + fixed;
      // Iteration time without a latency stall: what L_main and L_loop_overhead charge per iteration.
      const double T_nostall = std::max({smax(c1, l2_cycles, heuristic_defaults_t::GFX1250_KLOOP_L2_OVERLAP),
                                         smax(c1, dram_cycles, heuristic_defaults_t::GFX1250_KLOOP_DRAM_OVERLAP),
                                         L_mem_floor}) +
                               fixed;
      // Loaded latency in cycles at iteration time T: lat0 + clk_per_bpc * bytes / T.
      // (gfx1250 refit: the latencies, lat0 and the throughput-dependent part, are scaled.)
      const double lat_scale = heuristic_defaults_t::GFX1250_FIT_LATENCY_SCALE;
      const double l2_lat0   = lat_scale * heuristic_defaults_t::GFX1250_TDM_L2_LAT0_CLK;
      const double dram_lat0 = lat_scale * heuristic_defaults_t::GFX1250_TDM_DRAM_LAT0_CLK;
      const double l2_load   = lat_scale * heuristic_defaults_t::GFX1250_TDM_L2_LAT_CLK_PER_BPC * l2_iter_bytes;
      const double dram_load = lat_scale * heuristic_defaults_t::GFX1250_TDM_DRAM_LAT_CLK_PER_BPC * dram_iter_bytes;
      // Root of  (depth + lead) T = c_it + S + lat0 + load / T.
      auto period = [&](double lat0, double load, double lead) {
        const double a = c_it + l2_cycles + lat0;
        const double d = depth + lead;
        return (a + std::sqrt(a * a + 4.0 * d * load)) / (2.0 * d);
      };
      const double T_l2   = period(l2_lat0, l2_load, 0.0);
      const double T_load = period(l2_hit * l2_lat0 + (1.0 - l2_hit) * dram_lat0,
                                   l2_hit * l2_load + (1.0 - l2_hit) * dram_load,
                                   static_cast<double>(std::max(tp.prefetch_gl2, 0)));
      L_latency_iter = std::max({T_nostall, T_l2, T_load}) - T_nostall;
    }
  }
  L_main += L_latency_iter * static_cast<double>(num_main_iters);
  // gfx1250: a multicast cluster's peers advance through the K-loop in lockstep, so its main loop runs slower than
  // its 1x1 twin's by the measured factor for the peers along the cluster's larger axis.
  if (hardware.is_cdna5() && config.cluster_dim.m * config.cluster_dim.n > 1 &&
      (!config.has_tensile_params() || tp.multicast))
    L_main *= cluster_lockstep_factor(
        static_cast<double>(std::max(config.cluster_dim.m, config.cluster_dim.n)), static_cast<double>(k_iters));
  L_main *= eff_scale;
  L_main += L_cvt * static_cast<double>(num_main_iters) * compute_tile_penalty;

  // L_ngll — drain iters (compute while consuming in-flight prefetches).
  const double L_ngll =
      static_cast<double>(num_ngll_iters) * L_compute * eff_scale * compute_tile_penalty;

  // L_nll — terminal pure-compute iter from already-resident LDS.
  const double L_nll =
      (k_iters > 0 && !no_prefetch) ? (L_compute * eff_scale * compute_tile_penalty) : 0.0;

  // Cost of one full DepthU (MT_K-wide) K-iteration.  Used by the DepthU
  // waste charge further down, which is calibrated against the full edge
  // penalty, sub-MFMA waste included.
  const double L_main_per_iter =
      additive_iter ? (L_mem + L_compute * effective_tile_penalty) * eff_scale +
                       L_cvt * effective_tile_penalty
                 : std::max(L_mem, L_compute * effective_tile_penalty) * eff_scale +
                       L_cvt * effective_tile_penalty;

  // L_tail — the residual partial-K window (K % MT_K > 0).  Memory share uses
  // actual bytes (so 128B alignment can't make a half-size tail look free) and
  // is not ETP-scaled; compute is.
  double L_tail = 0.0, L_tail_mem_part = 0.0;
  if (tail_k > 0) {
    constexpr size_t alignment_bytes = heuristic_defaults_t::DRAM_SECTOR_BYTES;
    // Sector-rounded A+B bytes for a K-window of `k` slices, rounded on the
    // DRAM-contiguous axis; shared by the tail and full iters.
    auto iter_bytes = [&](size_t k) -> double {
      return compute_operand_window_bytes(problem, config, context, k, alignment_bytes);
    };
    const double tail_mem_fraction = iter_bytes(tail_k) / iter_bytes(MT_K);

    double L_tail_mem     = tail_mem_fraction * L_mem;
    double L_tail_compute = tail_fraction * L_compute * compute_tile_penalty;
    // A masked tail is one more iteration of the main loop: its loads take a whole round trip
    // and it runs every instruction.
    if (masked_tail) {
      L_tail_mem     = std::max(L_tail_mem, std::min(L_mem, L_load_round_trip));
      L_tail_compute = L_compute * compute_tile_penalty;
    }
    L_tail_mem_part = L_tail_mem * eff_scale;
    L_tail          = (L_tail_mem + L_tail_compute) * eff_scale;
    // gfx1250: the tail loop moves the whole DepthU window of A and B at its measured per-WGP rate.
    if (hardware.is_cdna5())
      L_tail = (static_cast<double>(config.mt.m) * context.a_bytes + static_cast<double>(config.mt.n) * context.b_bytes) *
               static_cast<double>(MT_K) / heuristic_defaults_t::GFX1250_TAIL_WINDOW_B_PER_CLK;

    // (The unamortised remainder of an oversized/partial DepthU window is
    // charged uniformly by depth_waste_ratio in the L_du_waste block below,
    // covering both k_iters == 0 and the k_iters >= 1 tail consistently.)
  }

  // L_pgr_stall — PGR fill/drain exposure: PGR only pays off after ~pgr+1 main
  // iters; below that, expose a fading count of L_mem chunks scaled by a K-iter's
  // memory share.  Capped at k_iters (can't stall on more fills than iters of
  // work).  No ETP: pure memory.
  const double pgr_unamortized_iters =
      std::min(static_cast<double>(k_iters),
               static_cast<double>(pgr + 1) - static_cast<double>(num_main_iters));
  const double pgr_mem_exposure = L_mem / (L_mem + L_compute);
  const double L_pgr_stall = (pgr > 1 && pgr_unamortized_iters > 0.0)
      ? (pgr_unamortized_iters + ((num_main_iters == 0) ? tail_fraction : 0.0))
            * L_mem * pgr_mem_exposure * eff_scale
      : 0.0;

  // Per-K-iter loop bookkeeping (branch / counter / barrier).  Deeper PGR keeps
  // more reads in flight and overlaps most of this, so expose only a fraction.  gfx1250: the
  // measured fixed cost of a K-iteration, which grows with the workgroup's waves.
  const double pgr_loop_overlap =
      (pgr >= 3) ? (1.0 / static_cast<double>(pgr - 1)) : 1.0;
  // Where it was measured as one workgroup's loop skeleton, the resident workgroups run theirs
  // side by side.
  const double k_iter_loop_overhead =
      heuristic_defaults_t::k_iter_loop_overhead(hardware.arch) / (wg_costs ? resident : 1.0);
  const double L_loop_overhead =
      hardware.is_cdna5()
          ? heuristic_defaults_t::GFX1250_KITER_FIXED_CLK *
                static_cast<double>(k_iters)
          : k_iter_loop_overhead * static_cast<double>(k_iters) * pgr_loop_overlap;

  // A multicast load completes only when every peer has issued it, so cluster peers advance in
  // lockstep through a cluster-barrier handshake at each in-loop tensor load, plus one before
  // the first load.  The handshake runs behind the iteration's loads and MFMAs: only the part
  // of the round trip an iteration cannot cover is exposed.
  using h              = heuristic_defaults_t;
  const bool multicast = hardware.is_cdna5() && config.cluster_dim.m * config.cluster_dim.n > 1 &&
                         (!config.has_tensile_params() || tp.multicast);
  const double L_cluster_sync =
      (multicast && k_iters > 0)
          ? (static_cast<double>(k_iters) + 1.0) *
                std::max(0.0, h::L_BARRIER - std::max(L_mem, L_compute))
          : 0.0;

  // With one LDS buffer the next iteration's tile can only be written once every wave has read
  // the current one, so the writes fit only between the MFMAs of the last K-step.  When writing
  // the tile at LDS bandwidth outlasts that K-step, the writes and the barriers on either side
  // are exposed in every iteration that writes LDS, unless another WG on the CU fills them.
  double L_single_lds_buffer = 0.0;
  if (tp.one_lds_buffer) {
    const dim3_t wave       = compute_wave_share(config);
    const double kstep_mfma = (static_cast<double>(wave.m) / static_cast<double>(config.mi.m)) *
                              (static_cast<double>(wave.n) / static_cast<double>(config.mi.n)) *
                              static_cast<double>(hardware.get_mi_latency(
                                  config.mi.m, config.mi.n, config.mi.k, problem.mi_dtype));
    const double tile_write = (static_cast<double>(config.mt.m) * data_type_to_bytes(lds_dtype_a(problem, hardware)) +
                               static_cast<double>(config.mt.n) * context.b_bytes) *
                              static_cast<double>(MT_K) /
                              static_cast<double>(heuristic_defaults_t::LDS_XFER_BYTES);
    // (Not where the tile terms are measured: the time per K iteration of the gfx1151 kernels
    // with one LDS buffer and one workgroup per CU is that of their instructions.)
    if (tile_write > kstep_mfma && wgs_per_cu <= 1.0 && !wg_costs)
      L_single_lds_buffer = (tile_write + 2.0 * heuristic_defaults_t::L_BARRIER) *
                            static_cast<double>(num_main_iters + num_ngll_iters);
  }

  // DepthU load waste: an MT_K that doesn't divide K loads ceil(K/MT_K)*MT_K deep
  // but uses only K; the extra depth is wasted, measured the same whether it's an
  // oversized window (MT_K > K) or a partial tail.  Zero when MT_K divides K.
  const double mt_k_dd      = static_cast<double>(MT_K);
  const double K_problem    = static_cast<double>(K);
  const double loaded_depth = (K_problem > 0.0)
      ? std::ceil(K_problem / mt_k_dd) * mt_k_dd : 0.0;
  // MT_K > K (a window wider than the whole problem) is strictly worse than a
  // tail, so weight its waste more heavily to keep a smaller tail-leaving MT_K
  // preferred over an oversized one when K has no clean divisor.
  const double oversize_weight = (mt_k_dd > K_problem)
      ? heuristic_defaults_t::OVERSIZE_WASTE_WEIGHT : 1.0;
  // Capped at one iteration: the unused depth is under one MT_K-deep iteration and
  // the charge is denominated in K-iterations.  Only binds when MT_K > K, where
  // normalising by K rather than by the loaded depth diverges as K shrinks.
  // (A masked tail loads only the K it uses.)
  const double depth_waste_ratio =
      (K_problem > 0.0 && !masked_tail)
          ? std::min((loaded_depth - K_problem) / K_problem * oversize_weight, 1.0)
          : 0.0;

  // Batched few-iteration fill/drain penalty.  A batched GEMM pays PGR fill/drain
  // once per tile; a short K-loop amortizes it poorly, so HW prefers shallower
  // MT_K.  Penalize by how far the K-loop length falls short of a target; gated
  // to batch > 1 so streaming batch==1 large-N shapes are untouched.
  const double k_loop_len = static_cast<double>(k_iters) + (tail_k > 0 ? 1.0 : 0.0);
  const double batched_fill_ratio =
      (problem.batch > 1 && k_loop_len >= 1.0)
          ? std::max(0.0, heuristic_defaults_t::BATCHED_FILL_ITER_TARGET - k_loop_len)
                * heuristic_defaults_t::BATCHED_FILL_PENALTY
          : 0.0;

  // M-edge waste: when the whole M fits one tile (grid_M == 1, M <= MT_M), an
  // oversized MT_M computes rows it doesn't use with nothing to amortize against,
  // and ETP under-charges this single-tile case.  Restricted to grid_M == 1 (for
  // grid_M >= 2 ETP already covers the partial tile).  Zero when MT_M divides M.
  //
  // GEMV in M (M == 1) with a deep enough K-loop: the m_edge waste is unavoidable
  // (every candidate uses MT_M >= MI_M > 1) and identical across tiles, so applying
  // it only mis-ranks by per-iter cost -- penalizing the deep-K tiles these
  // memory-bound reductions actually want.
  const double m_dd      = static_cast<double>(config.mt.m);
  const double M_problem = static_cast<double>(problem.size.m);
  const bool submi_gemv =
      (problem.size.m == 1 && problem.size.k >= heuristic_defaults_t::SUBMI_GEMV_K_MIN);
  const double m_edge_ratio = (!submi_gemv && M_problem > 0.0 && M_problem <= m_dd)
      ? (m_dd - M_problem) / M_problem : 0.0;

  const double L_du_waste =
      hardware.is_cdna5() ? 0.0 :
      (depth_waste_ratio * heuristic_defaults_t::TAIL_WASTE_PENALTY +
       m_edge_ratio * heuristic_defaults_t::M_EDGE_PENALTY + batched_fill_ratio) *
      (L_main_per_iter + k_iter_loop_overhead);

  // MainLoop subtotal.
  const double L_mainloop = L_main + L_ngll + L_nll + L_tail + L_pgr_stall + L_loop_overhead +
                            L_single_lds_buffer + L_du_waste + L_cluster_sync;

  // ---------------------------------------------------------------------------
  // 3. Epilogue (per-tile store; compute is already covered by NLL)
  // ---------------------------------------------------------------------------
  // Below the occupancy that saturates the store/return pipeline, un-overlapped
  // epilogue store latency is exposed and scales ~1/(resident WGs per CU).  (Not where the
  // tile terms are measured: the time per tile left at zero K iterations is that of the
  // stores at the DRAM rate, at one workgroup per WGP as at four.)
  // Multiplies only the epilogue term, so it bites store-bound shapes but not
  // mainloop-bound ones.
  const double cu_occ_epi = wgs_per_cu;
  // gfx1250 has no such factor; the refit moves the base model's saturation S_dev to S_fit, applied as the ratio.
  const double epi_occ_exposure =
      hardware.is_cdna5()
          ? (cu_occ_epi > 0.0
                 ? std::max(1.0, heuristic_defaults_t::GFX1250_FIT_EPILOGUE_OCC_SATURATION / cu_occ_epi) /
                       std::max(1.0, heuristic_defaults_t::GFX1250_FIT_EPILOGUE_OCC_SATURATION_DEV / cu_occ_epi)
                 : 1.0)
          : (wg_costs ? 1.0 : std::max(1.0, heuristic_defaults_t::EPILOGUE_OCC_SATURATION / cu_occ_epi));
  double scalar_store_fraction = 0.0;
  double L_epilogue =
      compute_epilogue_latency(problem, hardware, config, context, &scalar_store_fraction) *
      epi_occ_exposure;
  const double store_exposure_den = L_mainloop + L_epilogue;
  const double store_exposure = (store_exposure_den > 0.0) ? L_epilogue / store_exposure_den : 0.0;

  // Scalar/edge stores (a serialized per-element predicated loop) are exposed
  // only when store-bound; amplify them in proportion to store_exposure rather
  // than occupancy (which stays healthy even at CUOccupancy=1).
  const double scalar_store_mult =
      1.0 + (heuristic_defaults_t::SCALAR_STORE_EXPOSED_PENALTY - 1.0) * scalar_store_fraction * store_exposure;
  L_epilogue *= scalar_store_mult;

  // ---------------------------------------------------------------------------
  // 4. Total tile latency
  // ---------------------------------------------------------------------------
  // Discount for hand-optimized kernels that beat the model (set by
  // apply_tf32_heuristics); 1.0 otherwise.  The speedup only holds for
  // XCD-aligned split-K, so suppress it when sf and NUM_XCD don't divide.
  double weight_tile_total = heuristic.weight_tile_total;
  if (weight_tile_total < 1.0) {  // a hand-opt discount is in effect
    const size_t sf        = context.splitting_factor;
    const size_t xcd       = hardware.NUM_XCD;
    const bool xcd_aligned = (sf % xcd == 0) || (xcd % sf == 0);
    if (!xcd_aligned) weight_tile_total = 1.0;
  }
  // LocalSplitU LDS reduction, charged once per tile (0 when lsu <= 1).
  const double L_lsu_reduce = compute_lsu_reduction_latency(problem, hardware, config, context);
  double L_tile_total = (L_prologue + L_mainloop + L_epilogue + L_lsu_reduce) * weight_tile_total;
  // A workgroup that does not overlap its own loads with the rest of its work (no prefetch)
  // waits for memory and then works.  Alone on its SIMDs the two phases add up, as above.  The
  // workgroups that share its SIMDs (those of the hardware_t::OCCUPANCY_SIMDS SIMDs the
  // occupancy counts: a WGP on RDNA, which is two CUs) work while it waits, so the SIMDs stay
  // busy unless the wait outlasts the others' work: a tile takes the longer of the work and of
  // the wait plus one workgroup's share of the work.  The exception is the first round, below.
  const double sharing = resident * static_cast<double>(hardware_t::OCCUPANCY_SIMDS) /
                         static_cast<double>(hardware.simds_per_cu());
  if (wg_costs && additive_iter && sharing > 1.0) {
    const double mem_phase   = (L_mem_stream * eff_scale + L_tail_mem_part + L_prologue) * weight_tile_total;
    const double own_phase   = L_tile_total - mem_phase;
    const double interleaved = std::max(own_phase, mem_phase + own_phase / sharing);
    // First round: the set-up and the stores of the workgroups launched together are not
    // behind anybody's loads; their K loops interleave as the loads come back one by one.
    const double fixed   = std::min((L_setup * eff_scale + L_epilogue + L_lsu_reduce) * weight_tile_total, own_phase);
    const double in_step = std::max(own_phase, mem_phase + fixed + (own_phase - fixed) / sharing);
    L_tile_total = interleaved + (in_step - interleaved) / resident_rounds;
  }
  // gfx1250: work outside the tile model that every tile round repeats, growing with the output tile and one
  // K-iteration of A and B (time vs tile rounds of real kernels).
  if (hardware.is_cdna5()) {
    const double d_kib  = static_cast<double>(config.mt.m) * static_cast<double>(config.mt.n) * context.d_bytes / 1024.0;
    const double op_kib = (static_cast<double>(config.mt.m) * context.a_bytes +
                           static_cast<double>(config.mt.n) * context.b_bytes) *
                          static_cast<double>(MT_K) / 1024.0;
    L_tile_total +=
                    heuristic_defaults_t::GFX1250_TILE_FIXED_CLK_PER_KIB_D * d_kib +
                    heuristic_defaults_t::GFX1250_TILE_FIXED_CLK_PER_KIB_OP * op_kib;
  }
  // gfx1250: rows of A and B that are not 4 B aligned (odd bf16 K) take a slow path, measured per KiB of the DepthU
  // window: a part per tile and a part per K-iteration.
  if (hardware.is_cdna5() && (problem.size.k * static_cast<size_t>(datatype_to_bits(problem.a_dtype))) % 32 != 0) {
    const double win_kib = (static_cast<double>(config.mt.m) * context.a_bytes +
                            static_cast<double>(config.mt.n) * context.b_bytes) *
                           static_cast<double>(MT_K) / 1024.0;
    L_tile_total += (heuristic_defaults_t::GFX1250_ODD_K_CLK_PER_KIB +
                     heuristic_defaults_t::GFX1250_ODD_K_CLK_PER_KIB_ITER * static_cast<double>(k_iters)) *
                    win_kib;
  }
  // gfx1250: r workgroups resident on a WGP overlap everything but the WGP's shared LDS port (operand reads and
  // tensor-DMA writes at its bandwidth), matrix pipes and store path, so r of them take one tile's time plus r - 1
  // such busy times (measured up to 4 workgroups per WGP).
  if (wmma_bf16 && wgs_per_cu > 1.0 && k_iters > 0) {
    const double r     = std::min(wgs_per_cu, heuristic_defaults_t::GFX1250_MAX_MEASURED_RESIDENT_WGS);
    const double mt_k  = static_cast<double>(MT_K);
    const double lds_b = (static_cast<double>(config.mt.m) * (static_cast<double>(waves.n) + 1.0) +
                          static_cast<double>(config.mt.n) * (static_cast<double>(waves.m) + 1.0)) *
                         mt_k * context.a_bytes;
    const double busy  = lds_b / static_cast<double>(hardware_t::get_lds_read_bytes_per_clk(hardware.arch)) +
                        n_mi / wg_simds * wmma_bf16_issue(wg_wps * r);
    L_tile_total = (L_tile_total + (r - 1.0) * (busy * static_cast<double>(k_iters) + L_epilogue)) / r;
  }

  if (debug) {
    OLOG_DEBUG("per_wave wgs_per_cu: " << wgs_per_cu);
    OLOG_DEBUG("per_wave simds_busy: " << simds_busy);
    OLOG_DEBUG("per_wave wg_score: " << wg_score);
    OLOG_DEBUG("per_wave_score: " << per_wave_score);

    OLOG_DEBUG("utilization: " << utilization);
    OLOG_DEBUG("effective_tile_penalty: " << effective_tile_penalty);
    OLOG_DEBUG("compute_tile_penalty: " << compute_tile_penalty);
    OLOG_DEBUG("L_mem: " << L_mem);
    OLOG_DEBUG("L_lds_read: " << L_lds_read);
    OLOG_DEBUG("L_lds_floor: " << L_lds_floor);
    OLOG_DEBUG("L_local_read: " << L_local_read);
    OLOG_DEBUG("L_lds_latency: " << L_lds_latency);
    OLOG_DEBUG("l2_hit: " << l2_hit);
    OLOG_DEBUG("L_latency_iter: " << L_latency_iter);
    OLOG_DEBUG("L_latency_first: " << L_latency_first);
    OLOG_DEBUG("L_cluster_sync: " << L_cluster_sync);
    OLOG_DEBUG("L_compute: " << L_compute);
    OLOG_DEBUG("L_cvt: " << L_cvt);
    OLOG_DEBUG("k_per_split: " << k_per_split);
    OLOG_DEBUG("k_iters: " << int(k_iters));
    OLOG_DEBUG("num_main_iters: " << int(num_main_iters));
    OLOG_DEBUG("num_ngll_iters: " << int(num_ngll_iters));
    OLOG_DEBUG("L_mem_stream: " << L_mem_stream);
    OLOG_DEBUG("L_compute_stream: " << L_compute_stream);

    OLOG_DEBUG("L_prologue: " << L_prologue);
    OLOG_DEBUG("L_main: " << L_main);
    OLOG_DEBUG("L_ngll: " << L_ngll);
    OLOG_DEBUG("L_nll: " << L_nll);
    OLOG_DEBUG("tail_k: " << tail_k);
    OLOG_DEBUG("L_tail: " << L_tail);
    OLOG_DEBUG("pgr_unamortized_iters: " << pgr_unamortized_iters);
    OLOG_DEBUG("pgr_mem_exposure: " << pgr_mem_exposure);
    OLOG_DEBUG("L_pgr_stall: " << L_pgr_stall);
    OLOG_DEBUG("L_loop_overhead: " << L_loop_overhead);
    OLOG_DEBUG("L_single_lds_buffer: " << L_single_lds_buffer);
    OLOG_DEBUG("depth_waste_ratio: " << depth_waste_ratio);
    OLOG_DEBUG("batched_fill_ratio: " << batched_fill_ratio);
    OLOG_DEBUG("L_du_waste: " << L_du_waste);
    OLOG_DEBUG("L_mainloop: " << L_mainloop);

    OLOG_DEBUG("epi_cu_occupancy: " << cu_occ_epi);
    OLOG_DEBUG("epi_occ_exposure: " << epi_occ_exposure);
    OLOG_DEBUG("store_exposure: " << store_exposure);
    OLOG_DEBUG("scalar_store_fraction: " << scalar_store_fraction);
    OLOG_DEBUG("scalar_store_mult: " << scalar_store_mult);
    OLOG_DEBUG("L_epilogue: " << L_epilogue);
    OLOG_DEBUG("L_lsu_reduce: " << L_lsu_reduce);
    // Both hand-tuning discounts, to check for double-counting on hand-opt tiles.
    OLOG_DEBUG("eff_scale (main_loop_efficiency): " << eff_scale);
    OLOG_DEBUG("weight_tile_total: " << weight_tile_total);
    OLOG_DEBUG("L_tile_total: " << L_tile_total);
  }

  return L_tile_total;
}

// Compute the latency of a timestep.
double compute_timestep_latency(const problem_t& problem,
                                const hardware_t& hardware,
                                const config_t& config,
                                const context_t& context) {
  // Assume latency of a timestep is latency of a single K-complete output tile computed on one CU.
  double L_timestep = compute_tile_latency(problem, hardware, config, context);

  return L_timestep;
}

// Compute the latency of the PostGSU parallel reduction kernel.
double compute_parallel_reduction_latency(const problem_t& problem,
                                          const hardware_t& hardware,
                                          const config_t& config,
                                          const context_t& context) {
  // Single kernel launch and flat reduction.
  // Each thread reads ALL splitting_factor partials from workspace (f32),
  // accumulates them sequentially, and writes one output element (d_dtype).
  // For small GSU (4/8/16) the reads are fully unrolled; for larger GSU a loop is used.

  // Only applies to parallel reduction with splitting
  if (context.splitting_factor <= 1 || context.reduction_strategy != reduction_t::parallel)
    return 0.0;

  // Extract parameters
  const size_t M               = problem.size.m;
  const size_t N               = problem.size.n;
  const size_t batch           = problem.batch;
  const size_t output_elements = M * N * batch;

  const size_t splitting_factor = context.splitting_factor;
  const double d_bytes          = context.d_bytes;

  if (d_bytes == 0.0) return 0.0;

  // Each thread processes VW output elements.
  const size_t VW = std::max(static_cast<size_t>(1), static_cast<size_t>(4.0 / d_bytes));
  const size_t total_wgs =
      math::safe_ceil_div(output_elements, heuristic_defaults_t::POSTGSU_THREADS_PER_WG * VW);
  const size_t active_wgs = std::min(total_wgs, context.n_cu);
  const size_t timesteps  = math::safe_ceil_div(total_wgs, context.n_cu);

  // Bandwidth based on occupancy of the reduction kernel.  Workspace
  // partials are served at MALL bandwidth (mem2) regardless of the
  // main-kernel cache_hints_d setting; without a MALL they come from DRAM.
  const double bw_per_cu = compute_mem_bw_from_occupancy(hardware, active_wgs);
  const double partials_ratio =
      hardware.has_MALL() ? hardware.mem2_perf_ratio : hardware.mem3_perf_ratio;
  double read_bw = std::max(partials_ratio * bw_per_cu, 1e-12);

  // Total data movement per timestep:
  //   Read:  active_wgs × threads_per_wg × VW × splitting_factor × compute_bytes
  //   Write: active_wgs × threads_per_wg × VW × d_bytes
  double elements_per_ts =
      static_cast<double>(active_wgs) * heuristic_defaults_t::POSTGSU_THREADS_PER_WG * VW;
  double read_bytes_per_ts =
      elements_per_ts * splitting_factor * heuristic_defaults_t::POSTGSU_COMPUTE_BYTES;
  double write_bytes_per_ts = elements_per_ts * d_bytes;

  // Per-timestep latency: read + accumulate + write
  double L_read  = read_bytes_per_ts / read_bw;
  double L_write = write_bytes_per_ts / read_bw;
  // Accumulate: each lane adds splitting_factor - 1 partials into each of its VW
  // outputs, one vector-ALU instruction apiece, and a WG's waves share the CU's SIMDs.
  const size_t waves_per_wg = math::safe_ceil_div(heuristic_defaults_t::POSTGSU_THREADS_PER_WG,
                                                  kernel_wavefront_size(hardware, config));
  const double waves_per_simd =
      static_cast<double>(math::safe_ceil_div(waves_per_wg, hardware.simds_per_cu()));
  double L_acc = static_cast<double>((splitting_factor - 1) * VW) *
                 static_cast<double>(kernel_valu_cycles(hardware, config)) * waves_per_simd;

  const double L_launch = hardware.is_cdna5()
                              ? heuristic_defaults_t::GFX1250_KERNEL_LAUNCH_CLK
                              : heuristic_defaults_t::POSTGSU_KERNEL_LAUNCH_OVERHEAD;
  double L_total = L_launch + (L_read + L_acc + L_write) * timesteps;

  if (context.debug) {
    OLOG_DEBUG("L_parallel_reduce_launch: " << L_launch);
    OLOG_DEBUG("L_parallel_reduce_active_wgs: " << active_wgs);
    OLOG_DEBUG("L_parallel_reduce_timesteps: " << timesteps);
    OLOG_DEBUG("L_parallel_reduce_bw: " << read_bw);
    OLOG_DEBUG("L_parallel_reduce_reads: " << L_read);
    OLOG_DEBUG("L_parallel_reduce_accumulates: " << L_acc);
    OLOG_DEBUG("L_parallel_reduce_writes: " << L_write);
  }

  return L_total;
}

/**
 * @brief Latency of a TensileLite WMMA kernel from counts and micro-benchmark costs (counted model).
 *
 * Applies where the architecture has counted costs (heuristics.hpp, counted_costs), to kernels of
 * the 16x16x16 matrix instruction launched one workgroup per tile.  Terms:
 *
 *  - K loop of a wave, per 16 of K: its a*b WMMAs on the SIMD; on the WGP's LDS its 2*(a+b) loads
 *    of 16 B per lane and its stores; on the WGP's load path the row segments it gathers.
 *    (a, b: 16x16 blocks of the tile a wave holds.)
 *  - A workgroup of W waves puts W / simds_per_wgp waves on each SIMD of its WGP and a SIMD runs
 *    one WMMA at a time, so a tile occupies its WGP for (W / simds) wave loops.  With
 *    overlap_waves_per_simd waves on a SIMD the resources overlap; a wave alone runs WMMAs and
 *    memory in turn; in between the wave pays its load groups.
 *  - Rounds: the WGPs hold occupancy workgroups each.  The first round spreads the tiles over the
 *    WGPs; a later partial round fills WGPs to their occupancy, so it lasts as long as a full one.
 *  - DRAM: the bytes of the problem come from DRAM once, at the DRAM rate (the rate of rows a
 *    power of two apart where an operand's stride is one).
 *  - Epilogue: the vector ALU of the store path and the store groups on the SIMDs, and the output
 *    at the DRAM store rate.
 *  - The launch floor of a kernel.
 *
 * @return cycles of the clock the device reports, as compute_total_latency does.
 */
static double compute_counted_latency(const problem_t& problem,
                                      const hardware_t& device,
                                      const config_t& config,
                                      const counted_costs_t& cost) {
  const auto&  tp    = config.tensile();
  const double M     = static_cast<double>(problem.size.m);
  const double N     = static_cast<double>(problem.size.n);
  const double K     = static_cast<double>(problem.size.k);
  const double mt_m  = static_cast<double>(config.mt.m);
  const double mt_n  = static_cast<double>(config.mt.n);
  const double du    = static_cast<double>(config.mt.k);
  const double waves = std::max(1, tp.wave_group_m) * std::max(1, tp.wave_group_n) * std::max(1, tp.local_split_u);
  const double a     = mt_m / (16.0 * std::max(1, tp.wave_group_m));
  const double b     = mt_n / (16.0 * std::max(1, tp.wave_group_n));
  const double wgps  = static_cast<double>(device.N_CU) / 2.0;  // a WGP is two CUs
  const double simds = cost.simds_per_wgp;
  const double occ   = std::max<double>(1.0, static_cast<double>(config.occupancy));
  const double tiles = std::ceil(M / mt_m) * std::ceil(N / mt_n);
  const double k16   = std::ceil(K / du) * du / 16.0;  // K steps of the matrix instruction, tail rounded up

  // Global loads.  T/N: rows of A (weights) and columns of B (activations) are K elements long.
  const double bytes_a   = data_type_to_bytes(problem.a_dtype);
  const double bytes_b   = data_type_to_bytes(problem.b_dtype);
  const double bytes_d   = data_type_to_bytes(problem.d_dtype);
  const double stride_a  = problem.a_stride_bytes ? static_cast<double>(problem.a_stride_bytes) : K * bytes_a;
  const double stride_b  = problem.b_stride_bytes ? static_cast<double>(problem.b_stride_bytes) : K * bytes_b;
  auto pow2_stride = [](double s) {
    const double l = std::log2(s);
    return s >= 2048.0 && l == std::floor(l);
  };
  // Rows a multiple of 4096 B apart (and 2048 B apart) land on the same offsets of the caches.
  auto page_multiple = [](double s) { return s == 2048.0 || (s >= 4096.0 && std::fmod(s, 4096.0) == 0.0); };

  // K loop of one wave per 16 of K (ns of SIMD time).  Three serial resources:
  //  - the SIMD's WMMAs: a*b per wave;
  //  - the WGP's LDS: the wave's 2*(a+b) loads of 16 B per lane and its share of the stores that fill
  //    the buffers (512 B per store);
  //  - the WGP's path global load -> LDS store, which costs per row segment (one row of an operand,
  //    DepthU elements long), not per byte.  Rows a multiple of 4096 B apart cost more.
  // With overlap_waves_per_simd waves on the SIMD they run in parallel (the maximum).  A wave alone
  // on its SIMD runs WMMAs and memory in turn (the sum).  In between, the wave's load groups (issued
  // in pairs) do not run under other waves' WMMAs and add their time.
  auto segment_ns = [&](double bytes) {
    return cost.row_segment_ns_64 + (cost.row_segment_ns_128 - cost.row_segment_ns_64) * (bytes - 64.0) / 64.0;
  };
  const double loads       = 2.0 * (a + b);
  const double stores      = (mt_m * bytes_a + mt_n * bytes_b) * 16.0 / (512.0 * waves);
  const double seg_a       = segment_ns(du * bytes_a) * (page_multiple(stride_a) ? cost.row_segment_page_alias : 1.0);
  const double seg_b       = segment_ns(du * bytes_b) * (page_multiple(stride_b) ? cost.row_segment_page_alias : 1.0);
  const double step_wmma   = a * b * cost.wmma_ns;
  const double step_lds    = loads * cost.lds_load_ns + stores * cost.lds_store_ns;
  const double step_seg    = (mt_m * seg_a + mt_n * seg_b) / waves * 16.0 / du;
  const double step_mem    = std::max(step_lds, step_seg);
  const double step_shared = std::max(step_wmma, step_mem);
  const double step_few    = std::max(step_wmma + (a + b) * cost.mem_group_ns, step_mem);
  const double step_alone  = step_wmma + step_mem;
  const double per_simd    = waves / simds;  // waves of one workgroup on a SIMD
  // A workgroup's waves must be a multiple of the SIMDs to load them evenly; otherwise the
  // fullest SIMD holds ceil(W / simds) of them.
  // Fewer waves than SIMDs: the workgroups of a WGP share its SIMDs, and are not spread evenly
  // over them (measured: up to twice the time), so such a workgroup counts as twice its share.
  const double simd_waves  = per_simd >= 1.0 ? std::ceil(per_simd) : std::min(1.0, 2.0 * per_simd);

  auto tile_ns = [&](double wgs_on_wgp) {
    const double on_simd = wgs_on_wgp * waves / simds;  // waves a SIMD holds
    const double step    = on_simd >= cost.overlap_waves_per_simd ? step_shared : on_simd > 1.0 ? step_few : step_alone;
    return k16 * step * simd_waves;
  };

  // Rounds of the resident slots.
  const double slots = wgps * occ;
  const double full  = std::floor(tiles / slots);
  const double rem   = tiles - full * slots;
  double       loop  = full * occ * tile_ns(occ);
  if (rem > 0.0) {
    const double on_wgp = full == 0.0 ? std::ceil(rem / wgps) : occ;
    loop += on_wgp * tile_ns(on_wgp);
  }

  // The problem's bytes come from DRAM once; rows a power of two apart are read at a lower rate.
  const double dram = M * K * bytes_a / (pow2_stride(stride_a) ? cost.dram_pow2_stride_gb_per_s : cost.dram_read_gb_per_s)
                      + N * K * bytes_b / (pow2_stride(stride_b) ? cost.dram_pow2_stride_gb_per_s : cost.dram_read_gb_per_s);
  loop = std::max(loop, dram);

  // Epilogue: the vector ALU of the store path per accumulator register, on all SIMDs, and the
  // output at the DRAM store rate.  A store writes, per output column, a segment of 16 rows x VW
  // elements, VW being the power of two in the wave's a blocks (at most 4): a wave with an odd a
  // stores one element at a time.  A segment costs a whole store block however short it is.
  const double a_blocks  = std::round(a);
  const double store_vw  = std::fmod(a_blocks, 4.0) == 0.0 ? 4.0 : std::fmod(a_blocks, 2.0) == 0.0 ? 2.0 : 1.0;
  const double seg_bytes = 16.0 * store_vw * bytes_d;
  const double regs      = tiles * mt_m * mt_n / 32.0;
  const double epilogue  = regs * cost.epilogue_valu_per_reg * cost.valu_ns / (wgps * simds);
  const double store     = M * N * bytes_d * std::max(1.0, cost.store_block_bytes / seg_bytes) / cost.dram_store_gb_per_s;

  const double total_ns = cost.launch_floor_ns + loop + epilogue + store;
  return total_ns * device.compute_clock_ghz;
}

double compute_total_latency(const problem_t& problem,
                             const hardware_t& device,
                             const config_t& config) {
  if (!config.is_valid()) return std::numeric_limits<double>::max();

  // Counted model: TensileLite kernels of the 16x16x16 matrix instruction, one workgroup per tile,
  // on architectures whose costs were measured by micro-benchmarks.  (W4A16 keeps its own terms.)
  if (const auto cost = counted_costs(device.arch);
      cost && config.has_tensile_params() && config.stream_k == 0 && config.mi.m == 16 && config.mi.n == 16
      && config.mi.k == 16 && !is_w4a16(problem, device)
      && problem.a_dtype == problem.b_dtype
      && (problem.mi_dtype == data_type_t::BFloat16 || problem.mi_dtype == data_type_t::Half)) {
    return compute_counted_latency(problem, device, config, *cost);
  }

  // Heuristic-driven kernel rejection (e.g. subtile kernels with small K).
  // When a matching heuristic marks the config as rejected, report the maximum
  // latency so rank_configs() drops the kernel from selection entirely.
  if (get_heuristic_params(problem, device, config).reject) {
    return std::numeric_limits<double>::max();
  }

  // ANALYTICAL_GEMM_PICK: force a specific MT size for solution selection.
  {
    const auto& pick = runtime_options::get().gemm_pick;
    if (pick.m > 0 && (config.mt.m != pick.m || config.mt.n != pick.n || config.mt.k != pick.k)) {
      return std::numeric_limits<double>::max();
    }
  }


  // Use Formocast simulation model if prediction_mode is set to simulation
  if (config.prediction_mode == prediction_modes_t::simulation) {
    return compute_formocast_latency(problem, device, config);
  }

  // Extract parameters from structured types
  size_t M     = problem.size.m;
  size_t N     = problem.size.n;
  size_t K     = problem.size.k;

  bool a_trans = problem.a_transpose == transpose_t::T;
  bool b_trans = problem.b_transpose == transpose_t::T;

  size_t MT_M = config.mt.m;
  size_t MT_N = config.mt.n;
  size_t MT_K = config.mt.k;
  size_t MI_M = config.mi.m;
  size_t MI_N = config.mi.n;
  size_t MI_K = config.mi.k;

  const int a_bits  = datatype_to_bits(problem.a_dtype);
  const int b_bits  = datatype_to_bits(problem.b_dtype);

  // 0) Short-circuit
  // We don't need to compute latency for all MTs. With this, we can shortcut.
  bool shortCircuit = true;
  if (shortCircuit) {
    // Use Dot2 only for M < 3.  The rule is for kernels whose few rows are along M; the W4A16
    // dot2 kernels are TN with the tokens along N and any number of weight rows along M.
    if (MI_M == 1 && MI_N == 1 && MI_K == 64 && M > 2 && !is_w4a16(problem, device))
      return std::numeric_limits<double>::max();

    // gfx1250 loads carry TemporalHints, not the glc/slc/nt bits these rules were fit on.
    const bool nt_rules              = !device.is_cdna5();
    constexpr size_t cache_line_bits = heuristic_defaults_t::CACHE_LINE_BYTES * 8;  // 128 B in bits
    size_t K_mod_128bytes    = K * a_bits % cache_line_bits;
    size_t MT_K_mod_128bytes = MT_K * a_bits % cache_line_bits;
    if (nt_rules && K_mod_128bytes == 0 && MT_K_mod_128bytes == 0) {
      // avoid division by 0 if K == 0
      if (M <= MT_M * 2 && !b_trans && ((N * b_bits) / (M * a_bits) > 5)) {
        // Use nontemporal B, if the library has one to use
        if (config.non_temporal_b_available && !(config.cache_hints_b == 4)) {
          return std::numeric_limits<double>::max();
        }
      } else if (N <= MT_N * 2 && a_trans && ((M * a_bits) / (N * b_bits) > 5)) {
        // Use Non Temporal A, if the library has one to use
        if (config.non_temporal_a_available && !(config.cache_hints_a == 4)) {
          return std::numeric_limits<double>::max();
        }
      } else {
        // Never use Non Temporal
        if (config.cache_hints_a || config.cache_hints_b) {
          return std::numeric_limits<double>::max();
        }
      }
    } else if (nt_rules && (config.cache_hints_a || config.cache_hints_b)) {
      return std::numeric_limits<double>::max();
    }
  }

  // The kernel runs at its own clock where the architecture slows kernels of matrix
  // instructions down: the model runs in that clock's cycles (the memory rates keep their
  // bandwidths) and the kernel's time is converted to cycles of the device's clock at the end,
  // so that kernels at different clocks compare.
  const double kernel_clock_ghz = heuristic_defaults_t::matrix_kernel_clock_ghz(device.arch);
  const bool   matrix_kernel    = !(MI_M == 1 && MI_N == 1 && MI_K == 64);
  const bool   slowed           = matrix_kernel && kernel_clock_ghz > 0.0 && kernel_clock_ghz < device.compute_clock_ghz;
  std::optional<hardware_t> at_kernel_clock;
  if (slowed) at_kernel_clock.emplace(device.at_compute_clock(kernel_clock_ghz));
  const hardware_t& hardware = slowed ? *at_kernel_clock : device;
  const double clock_ratio   = slowed ? device.compute_clock_ghz / kernel_clock_ghz : 1.0;

  // 1) Setup context (computes grid dims, launch params, WGM, etc.)
  context_t context(problem, hardware, config);

  // 2) Compute latency of a timestep
  double L_timestep = compute_timestep_latency(problem, hardware, config, context);

  // 3) Latency for all scheduling rounds.  num_timesteps = WG waves passing
  // through the CUs.  Occupancy hides stalls inside a tile but doesn't cut the
  // round count, so it belongs in the per-tile model, not as a divisor here.
  double timesteps = static_cast<double>(context.num_timesteps);
  // A W4A16 Stream-K grid of at most one workgroup per CU that shares more tiles
  // than workgroups runs tiles / workgroups tiles per workgroup (its partial tiles
  // are charged below), not whole waves: below a few tiles per CU, where data
  // parallel pays a partly idle last wave, counting it as whole waves made Origami
  // pick the data-parallel kernel, measured up to 2x slower on gfx1151.
  // Token-tile grids (one workgroup per SIMD, streamk.cpp) are left out and charged whole
  // waves: two workgroups share a CU's SIMDs, so each runs its tiles at half the rate.
  const size_t usable_cus = resolve_num_cus(problem.num_cus, hardware.N_CU);
  const bool w4 = is_w4a16(problem, hardware);
  if (w4 && config.stream_k > 0 && context.num_wgs < context.num_output_tiles
      && context.num_wgs <= usable_cus)
    timesteps = static_cast<double>(context.num_output_tiles) / static_cast<double>(context.num_wgs);
  // A timestep is the time of a tile on one CU.  Workgroups that take more than a CU each (a
  // fraction resident per CU) run a tile that much faster, in as many batches as their
  // resident slots need.
  if (heuristic_defaults_t::has_measured_tile_terms(hardware.arch) && context.resident_wgs < 1.0 &&
      context.num_wgs <= usable_cus) {
    const double slots = static_cast<double>(usable_cus) * static_cast<double>(std::max(config.occupancy, 1)) *
                         static_cast<double>(hardware.simds_per_cu()) / static_cast<double>(hardware_t::OCCUPANCY_SIMDS);
    timesteps *= context.resident_wgs * std::ceil(static_cast<double>(context.num_wgs) / std::max(slots, 1.0));
  }
  double total_latency             = L_timestep * timesteps;

  // Stream-K partial tiles, where the fixup is measured: the workgroup that owns a tile waits
  // for, reads and adds the whole MT_M x MT_N f32 partial of every other workgroup that worked
  // on it, on the critical path.  A tile split over s workgroups has s - 1 partials; a grid
  // that shares tiles unevenly has one.
  double L_fixup = 0.0;
  if (heuristic_defaults_t::has_measured_tile_terms(hardware.arch) && config.stream_k > 0 &&
      context.reduction_strategy != reduction_t::parallel && context.num_wgs != context.num_output_tiles) {
    const double tiles    = static_cast<double>(context.num_output_tiles);
    const double wgs      = static_cast<double>(context.num_wgs);
    // (A tile cannot be split over more workgroups than it has K iterations.)
    const double tile_iters = static_cast<double>(std::max<size_t>(math::safe_ceil_div(K, MT_K), 1));
    const double partials = wgs > tiles ? std::min(std::ceil(wgs / tiles), tile_iters) - 1.0
                                        : (context.num_output_tiles % context.num_wgs ? 1.0 : 0.0);
    // The owner's loads of each partial, one after another, are a measured rate.  The partials do not go through the caches (their stores and loads are glc slc):
    // every partial of the kernel is stored and then loaded through the device's memory, which
    // bounds the fixup when many tiles are split at once.  A workgroup leaves a partial where
    // it starts inside a tile: workgroups - gcd(workgroups, tiles) of them.  In the device's
    // cycles, after the kernel's clock.
    const double partial_bytes = static_cast<double>(config.mt.m * config.mt.n) * 4.0;
    const double clock_hz      = device.compute_clock_ghz * 1e9;
    // The owner polls each peer's flag with a load that goes to memory (s_load glc dlc): a
    // load round trip per partial, at the kernel's clock.
    const double L_handshake   = partials * heuristic_defaults_t::load_latency_cycles(hardware.arch) * clock_ratio;
    const double L_owner       = partials * partial_bytes / (w4a16_params_t::SK_FIXUP_GB_PER_S * 1e9) * clock_hz;
    const double kernel_partials =
        static_cast<double>(context.num_wgs - std::gcd(context.num_wgs, context.num_output_tiles));
    const double device_bw = device.mem3_perf_ratio * compute_mem_bw_from_occupancy(device, usable_cus);
    const double L_device  = device_bw > 0.0 ? 2.0 * kernel_partials * partial_bytes / device_bw : 0.0;
    L_fixup = L_handshake + std::max(L_owner, L_device);
  }

  // Workgroups that advance through K in step read, at any time, the same offset of every
  // stored vector.  When the vectors are a whole number of 4 KB pages apart those reads do not
  // spread over the memory, and the operand comes from DRAM at the rate of one CU instead of
  // the device's.  Measured on gfx1151 (cold activations of K = 2048 or 4096 bf16, 4 or 8 KB
  // apart, at 42 GB/s where K = 1984 or 4032 streams at over 200), and the kernel waits for
  // it: 16 kernel and shape pairs at one workgroup per tile take 3 to 79 us more at K = 2048
  // than at K = 1920, whether they prefetch or not and although their compute bounds them, in
  // proportion to the operand's bytes (23 to 146 GB/s, 42 in the middle).  So the excess over
  // a normal stream of the operand's bytes is added to the kernel, once.  It is charged where
  // it was measured, behind a MALL: gfx1150, which has none, times K = 2048 and 4096 as any
  // other K (per-kernel campaign, 2000 timings each).
  // Which workgroups are in step follows the launch (TensileLite StreamK::Static::computeSplit,
  // the two-tile schedule).  A grid of fewer workgroups than tiles that does not divide them
  // streams workgroups + tiles % workgroups tiles and runs the rest whole, one after another
  // in every workgroup at once: those are read in step.  The streamed tiles (all of them when
  // the workgroups are not fewer than the tiles) are handed out in order, workgroup i starting
  // at i x streamed / workgroups tiles: workgroups / gcd(workgroups, streamed) K positions.
  double L_in_step = 0.0;
  if (heuristic_defaults_t::has_measured_tile_terms(device.arch) && device.has_MALL()) {
    const size_t wgs = std::max<size_t>(context.num_wgs, 1), tiles = std::max<size_t>(context.num_output_tiles, 1);
    const size_t streamed    = (wgs >= tiles) ? tiles : (tiles % wgs == 0) ? 0 : std::min(wgs + tiles % wgs, tiles);
    const size_t k_positions = streamed > 0 ? wgs / std::gcd(wgs, streamed) : 1;
    constexpr size_t page_bytes = 4096;
    // Bytes of an operand whose vectors are a whole number of pages apart (0 otherwise).
    auto aligned_bytes = [&](size_t given, bool vectors_along_k, size_t other_dim, double elem_bytes) {
      const double natural = static_cast<double>(vectors_along_k ? K : other_dim) * elem_bytes;
      const size_t stride  = given > 0 ? given : static_cast<size_t>(natural);
      const double vectors = static_cast<double>(vectors_along_k ? other_dim : K);
      return (stride > 0 && stride % page_bytes == 0) ? vectors * natural : 0.0;
    };
    const double bytes = aligned_bytes(problem.a_stride_bytes, problem.a_transpose == transpose_t::T, M, context.a_bytes) +
                         aligned_bytes(problem.b_stride_bytes, problem.b_transpose != transpose_t::T, N, context.b_bytes);
    const double dram_bw = device.mem3_perf_ratio * compute_mem_bw_from_occupancy(device, usable_cus);
    const double cu_bw   = device.mem3_perf_ratio * compute_mem_bw_from_occupancy(device, 1);
    // Excess of the operand's bytes at the rate of `positions` CUs over the device's.
    auto wait = [&](double share, size_t positions) {
      const double bw = static_cast<double>(positions) * cu_bw;
      return (share > 0.0 && bw > 0.0 && bw < dram_bw) ? share * bytes * (1.0 / bw - 1.0 / dram_bw) : 0.0;
    };
    const double streamed_share = static_cast<double>(streamed) / static_cast<double>(tiles);
    if (bytes > 0.0) L_in_step = wait(1.0 - streamed_share, 1) + wait(streamed_share, k_positions);
  }

  total_latency *= clock_ratio;
  total_latency += L_fixup + L_in_step;

  //  4) Kernel launch overhead
  total_latency += hardware.is_cdna5() ? heuristic_defaults_t::GFX1250_KERNEL_LAUNCH_CLK
                                       : heuristic_defaults_t::KERNEL_LAUNCH_OVERHEAD;
  // gfx1250: the measured cost outside the K-loop that the tile model leaves out (argument and descriptor setup,
  // first load, store drain), which grows with the output tile and with one K-iteration of A and B.
  if (hardware.is_cdna5()) {
    using h = heuristic_defaults_t;
    const double d_kib  = static_cast<double>(config.mt.m * config.mt.n) * context.d_bytes / 1024.0;
    const double op_kib = (static_cast<double>(config.mt.m) * context.a_bytes +
                           static_cast<double>(config.mt.n) * context.b_bytes) *
                          static_cast<double>(config.mt.k) / 1024.0;
    const double occ = static_cast<double>(std::max(config.occupancy, 1));
    total_latency += h::GFX1250_KERNEL_FIXED_CLK + h::GFX1250_KERNEL_FIXED_CLK_PER_KIB_D * d_kib +
                     h::GFX1250_KERNEL_FIXED_CLK_PER_KIB_OP * op_kib +
                     h::GFX1250_KERNEL_FIXED_CLK_PER_LOG2_OCC * std::log2(occ);
  }

  //  5) Add parallel reduction kernel cost (separate kernel launch, 0 if not parallel)
  double L_parallel_reduce = compute_parallel_reduction_latency(problem, hardware, config, context);
  total_latency += L_parallel_reduce;

  if (context.debug) {
    OLOG_DEBUG("L_parallel_reduce: " << L_parallel_reduce);
    OLOG_DEBUG("total_latency: " << total_latency);
    OLOG_DEBUG("=================================");
  }

  return total_latency;
}

static double compute_formocast_latency(const problem_t& problem,
                                        const hardware_t& hardware,
                                        const config_t& config) {
  // Create Formocast simulator instance
  Formocast formocast;

  // Convert problem_t to Formocast::ProblemInfo
  Formocast::ProblemInfo prob_info;
  prob_info.M              = static_cast<double>(problem.size.m);
  prob_info.N              = static_cast<double>(problem.size.n);
  prob_info.K              = static_cast<double>(problem.size.k);
  prob_info.NumBatches     = static_cast<double>(problem.batch);
  prob_info.bpeA           = static_cast<uint32_t>(datatype_to_bits(problem.a_dtype) / 8);
  prob_info.bpeB           = static_cast<uint32_t>(datatype_to_bits(problem.b_dtype) / 8);
  prob_info.bpeD           = static_cast<uint32_t>(datatype_to_bits(problem.d_dtype) / 8);
  prob_info.bpeCompute     = static_cast<uint32_t>(datatype_to_bits(problem.mi_dtype) / 8);
  prob_info.transA         = (problem.a_transpose == transpose_t::T);
  prob_info.transB         = (problem.b_transpose == transpose_t::T);
  prob_info.swizzleTensorA = tparams(config).swizzle_a;
  prob_info.swizzleTensorB = tparams(config).swizzle_b;
  prob_info.dataType       = problem.mi_dtype;

  // Convert config_t to Formocast::SizeMapping
  Formocast::SizeMapping size_mapping;
  size_mapping.macroTile[0]         = static_cast<int>(config.mt.m);
  size_mapping.macroTile[1]         = static_cast<int>(config.mt.n);
  size_mapping.macroTile[2]         = static_cast<int>(config.mt.k);
  size_mapping.matrixInstruction[0] = static_cast<int>(config.mi.m);
  size_mapping.matrixInstruction[1] = static_cast<int>(config.mi.n);
  size_mapping.matrixInstruction[2] = static_cast<int>(config.mi.k);
  size_mapping.matrixInstruction[3] = 1;  // Default

  // Use depth_u if set, otherwise use mt.k
  size_mapping.depthU = (tparams(config).depth_u > 0) ? tparams(config).depth_u : config.mt.k;

  size_mapping.globalSplitU       = tparams(config).global_split_u;
  size_mapping.globalAccumulation = tparams(config).global_accumulation;
  size_mapping.LocalSplitU        = tparams(config).local_split_u;

  size_mapping.DirectToVgprA = tparams(config).direct_to_vgpr_a;
  size_mapping.DirectToVgprB = tparams(config).direct_to_vgpr_b;
  size_mapping.DirectToLdsA  = tparams(config).direct_to_lds_a;
  size_mapping.DirectToLdsB  = tparams(config).direct_to_lds_b;

  size_mapping.NumLoadsCoalescedA = tparams(config).num_loads_coalesced_a;
  size_mapping.NumLoadsCoalescedB = tparams(config).num_loads_coalesced_b;
  size_mapping.VectorWidthA       = config.vector_width_a;
  size_mapping.VectorWidthB       = config.vector_width_b;

  size_mapping.waveNum      = tparams(config).wave_num;
  size_mapping.waveGroup[0] = static_cast<int>(tparams(config).wave_group_m);
  size_mapping.waveGroup[1] = static_cast<int>(tparams(config).wave_group_n);

  size_mapping.workGroupMapping         = config.workgroup_mapping;
  size_mapping.workGroupMappingXCC      = tparams(config).workgroup_mapping_xcc;
  size_mapping.workGroupMappingXCCGroup = tparams(config).workgroup_mapping_xcc_group;
  size_mapping.globalSplitUCoalesced    = tparams(config).global_split_u_coalesced;
  size_mapping.globalSplitUWorkGroupMappingRoundRobin =
      tparams(config).global_split_u_wgm_round_robin;

  size_mapping.CUOccupancy            = config.occupancy;
  size_mapping.PrefetchGlobalRead     = tparams(config).prefetch_global_read;
  size_mapping.MathClocksUnrolledLoop = tparams(config).math_clocks_unrolled_loop;

  // Set problem, solution, and hardware in Formocast
  formocast.setProblem(prob_info);
  formocast.setSolution(size_mapping);
  formocast.setHardware(hardware.arch);

  // Get predicted performance
  Formocast::PredictedPerformance perf = formocast.predictedPerformance();

  // Return latency in microseconds
  return perf.microSeconds;
}

/* ---------------------------------------------------------------------------------------- */
/* Deprecated cache-hit helpers                                                             */
/* ---------------------------------------------------------------------------------------- */
// Kept for tests, Python bindings, and external callers. The active latency
// model uses estimate_cache_hit_rates(), which returns per-operand L1/L2/MALL rates.
double estimate_l2_hit(const problem_t& problem,
                       const hardware_t& hardware,
                       const config_t& config,
                       const context_t& context) {
  const size_t wgm_val = static_cast<size_t>(std::abs(context.wgm.wgm));
  auto [l2_m, l2_n]    = compute_l2_tiles(problem,
                                       hardware,
                                       config,
                                       context.grid_m,
                                       context.grid_n,
                                       context.active_cus,
                                       context.splitting_factor,
                                       wgm_val);

  const long long uA = static_cast<long long>(l2_m) * config.mt.mk();
  const long long uB = static_cast<long long>(l2_n) * config.mt.nk();
  const long long total =
      std::max(uA * static_cast<long long>(l2_n) + uB * static_cast<long long>(l2_m), 1LL);
  const long long cached = total - (uA + uB);

  return std::max(0.0, std::min(static_cast<double>(cached) / total, 1.0));
}

// Deprecated compatibility wrapper; see estimate_cache_hit_rates().
double estimate_mall_hit(const problem_t& problem,
                         const hardware_t& hardware,
                         const config_t& config,
                         const context_t& context) {
  const size_t wgm_val = static_cast<size_t>(std::abs(context.wgm.wgm));
  auto [mall_m, mall_n] =
      compute_mall_tiles(context.grid_m, context.grid_n, context.active_cus, wgm_val);

  const long long uA = static_cast<long long>(mall_m) * config.mt.mk();
  const long long uB = static_cast<long long>(mall_n) * config.mt.nk();
  const long long total =
      std::max(uA * static_cast<long long>(mall_n) + uB * static_cast<long long>(mall_m), 1LL);
  const long long cached = total - (uA + uB);

  return std::max(0.0, std::min(static_cast<double>(cached) / total, 1.0));
}

// Deprecated compatibility helper; the active model uses per-operand cache rates.
double compute_l2_hit_rate_global(const problem_t& problem,
                                  const hardware_t& hardware,
                                  const config_t& config,
                                  size_t l2_capacity_bytes) {
  if (l2_capacity_bytes == 0) throw std::runtime_error("L2 Capacity is zero");

  const size_t grid_m = math::safe_ceil_div(problem.size.m, config.mt.m);
  const size_t grid_n = math::safe_ceil_div(problem.size.n, config.mt.n);

  if (grid_m == 0 || grid_n == 0)
    throw std::runtime_error("estimate_l2_hit grid dimensions can not be zero");

  const double a_bytes = data_type_to_bytes(problem.a_dtype);
  const double b_bytes = data_type_to_bytes(problem.b_dtype);

  const double a_working_set           = static_cast<double>(grid_m * config.mt.mk()) * a_bytes;
  const double b_working_set           = static_cast<double>(grid_n * config.mt.nk()) * b_bytes;
  const double total_working_set_bytes = a_working_set + b_working_set;

  if (total_working_set_bytes > l2_capacity_bytes) return 0.1;

  const double total_A_reads = static_cast<double>(grid_m * grid_n * config.mt.mk());
  const double total_B_reads = static_cast<double>(grid_m * grid_n * config.mt.nk());
  const double uncached_A_reads = static_cast<double>(grid_m * config.mt.mk());
  const double uncached_B_reads = static_cast<double>(grid_n * config.mt.nk());

  const double total_reads = total_A_reads + total_B_reads;
  if (total_reads == 0) return 1.0;

  const double cached_reads =
      (total_A_reads - uncached_A_reads) + (total_B_reads - uncached_B_reads);

  return cached_reads / total_reads;
}

}  // namespace gemm
}  // namespace origami
