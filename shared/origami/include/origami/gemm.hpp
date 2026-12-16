// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <tuple>
#include <utility>
#include <vector>
#include "origami/hardware.hpp"
#include "origami/heuristics.hpp"
#include "origami/types.hpp"
#include "origami/origami_export.h"

namespace origami {
namespace gemm {

/**
 * @brief Per-operand cache hit rates for L2 and MALL.
 *
 * Tuple layout:
 *   (H_mem_l2_A, H_mem_l2_B, H_mem_mall_A, H_mem_mall_B)
 */
using cache_hit_rates_t = std::tuple<double, double, double, double>;

/**
 * @brief A resolved kernel launch: the grid and what follows from it.
 *
 * The latency model reads the grid only through these values, so a caller that wants to price a
 * specific grid builds one with finalize_launch() and passes it to compute_total_latency_for_launch().
 */
struct ORIGAMI_EXPORT launch_parameters_t {
  reduction_t reduction_strategy = reduction_t::none;
  size_t num_wgs                 = 0;  ///< Workgroups launched (after any uniform-order or cluster re-cut).
  size_t num_active_cus          = 0;  ///< min(num_wgs, usable CUs).
  size_t num_timesteps           = 0;  ///< Waves of workgroups through the CUs.
  size_t splitting_factor        = 0;  ///< ceil(num_wgs / scheduled tiles): the K split of a tile.
};

/**
 * @brief Context for kernel execution.
 *
 * Holds derived/computed values for a GEMM kernel execution.
 * This struct bundles grid dimensions, occupancy info, and other
 * values computed from problem, config, and hardware.
 */
struct ORIGAMI_EXPORT context_t {
  /// Heuristic parameters (cached to avoid repeated lookups).
  heuristic_params_t heuristic{};

  /// Element sizes (fractional for sub-byte types like FP4).
  double a_bytes = 0.0;
  double b_bytes = 0.0;
  double d_bytes = 0.0;

  /// Grid dimensions.
  size_t grid_m           = 0;
  size_t grid_n           = 0;
  size_t num_output_tiles = 0;

  /// Launch parameters.
  reduction_t reduction_strategy = reduction_t::none;
  size_t splitting_factor        = 0;
  size_t num_wgs                 = 0;
  size_t num_timesteps           = 0;

  /// Tile-scheduling mode.
  hybrid_mode_t tile_schedule = hybrid_mode_t::none;

  /// Hardware-derived values.
  /// Number of compute units usable for this problem. Equals hardware.N_CU
  /// unless problem.num_cus caps it lower (@see origami::problem_t::num_cus).
  /// This is the effective CU count the whole model schedules against.
  size_t n_cu                 = 0;
  size_t active_cus           = 0;
  double mem_bw_limited       = 0.0;
  double write_mem_bw_limited = 0.0;

  /// Tile-derived values.
  size_t k_per_split       = 0;
  size_t k_iters           = 0;
  size_t tile_elements     = 0;
  double output_tile_bytes = 0.0;

  /// Waves per workgroup along M and N, and LocalSplitU groups along K.  Each is at
  /// least 1: non-MFMA kernels report a 0x0 wave group.
  dim3_t wave_group{1, 1, 1};

  /// Per-operand DRAM traffic (cache/mem model input).
  operand_traffic_t traffic{};

  /// Workgroup mapping parameters.
  workgroup_mapping_t wgm{0, 8, 1};

  /// Debug flag (cached from runtime_options to avoid repeated singleton lookups).
  bool debug = false;

  /// Default constructor.
  context_t() = default;

  /**
   * @brief Constructor from config, problem, and hardware.
   *
   * @param problem Problem description (M, N, K, etc.)
   * @param hardware Hardware characteristics (@see origami::hardware_t)
   * @param config Kernel configuration.
   */
  context_t(const problem_t& problem, const hardware_t& hardware, const config_t& config);

  /**
   * @brief Constructor from an explicit launch.
   *
   * Same as the constructor above, except the grid is the one given instead of the one
   * select_launch() picks with config.grid_selection.  It never calls select_grid_size, so a grid
   * selection algorithm can price its candidates with it (@see compute_total_latency_for_launch).
   *
   * @param launch A launch from select_launch() or finalize_launch().
   */
  context_t(const problem_t& problem,
            const hardware_t& hardware,
            const config_t& config,
            const launch_parameters_t& launch);

  /**
   * @brief Check if the context is valid.
   *
   * @return bool True if the context is valid, false otherwise.
   */
  bool is_valid() const;
};

/**
 * @brief calculate the work utilization which is the ratio of the useful problem volume to the
 * total scheduled volume.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param config Kernel configuration.
 * @return double ratio of the useful problem volume to the total scheduled volume.
 */
ORIGAMI_EXPORT double calculate_work_utilization(const problem_t& problem, const config_t& config);

/**
 * @brief calculate_work_utilization for the compute terms of compute_tile_latency: an M or N
 * narrower than one MFMA counts as one MFMA wide, since every kernel using that MFMA pays it.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param config Kernel configuration.
 * @return double ratio of the useful compute volume to the launched volume.
 */
ORIGAMI_EXPORT double calculate_compute_utilization(const problem_t& problem, const config_t& config);

/**
 * @brief The part of one DepthU iteration a single wave works on: MT_M/wave_group_m x
 * MT_N/wave_group_n x MT_K/local_split_u.
 *
 * @param config Kernel configuration.
 * @return dim3_t per-wave share of the macro tile.
 */
ORIGAMI_EXPORT dim3_t compute_wave_share(const config_t& config);

/**
 * @brief LocalSplitU reduction cost: the lsu waves' partial MT_M x MT_N tiles reduced through
 * LDS (write, barrier, read and accumulate), charged once per output tile. Zero when lsu <= 1.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Precomputed context; context.wave_group.k is the LocalSplitU factor.
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_lsu_reduction_latency(const problem_t& problem,
                                                    const hardware_t& hardware,
                                                    const config_t& config,
                                                    const context_t& context);

/**
 * @brief calculate the output utilization which is the ratio of the useful problem volume to the
 * total scheduled volume.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param config Kernel configuration.
 * @param vector_elems elements in the vector.
 * @return double ratio of the useful problem volume to the total scheduled volume.
 */
ORIGAMI_EXPORT double calculate_output_utilization(const problem_t& problem,
                                    const config_t& config,
                                    size_t vector_elems);

/**
 * @brief This function rounds the number of elements up to the smallest value whose total size
 * (given the element bit-width) is an exact multiple of a `transaction_bytes` memory transaction.
 *
 * @param elements Macro tile dimension
 * @param element_size_bits size in bits
 * @param transaction_bytes memory transaction granularity in bytes (e.g. 128 for an L1 line,
 *                          64 for a DRAM sector)
 * @return size_t
 */
ORIGAMI_EXPORT size_t round_elements_to_NB(size_t elements,
                                           size_t element_size_bits,
                                           size_t transaction_bytes);

/**
 * @brief Fast WGM prediction based on last-XCD L2 working set minimization.
 *
 * Evaluates a small set of WGM candidates and picks the one that minimizes
 * the L2 working set for the last XCD in the first timestep.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param grid_m Number of workgroups in M dimension.
 * @param grid_n Number of workgroups in N dimension.
 * @param splitting_factor K-split factor.
 * @return workgroup_mapping_t Predicted workgroup mapping.
 */
ORIGAMI_EXPORT workgroup_mapping_t predict_workgroup_mapping(const problem_t& problem,
                                              const hardware_t& hardware,
                                              const config_t& config,
                                              size_t grid_m,
                                              size_t grid_n,
                                              size_t splitting_factor);
/**
 * @brief Computes the launch parameters for the kernel.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param grid_selection Different algorithms to select the grid size for kernel execution.
 * @return tuple<reduction_t, size_t, size_t, size_t, size_t>
 *         (reduction_strategy, num_wgs, num_active_cus, num_timesteps, split_factor)
 */
ORIGAMI_EXPORT std::tuple<reduction_t, size_t, size_t, size_t, size_t> compute_launch_parameters(
    const problem_t& problem,
    const hardware_t& hardware,
    const config_t& config,
    grid_selection_t grid_selection);

/**
 * @brief The launch the kernel makes when the grid is chosen by grid_selection: the reduction and
 *        grid select_reduction and select_grid_size pick, then finalize_launch().
 *
 * compute_launch_parameters() returns the same values as a tuple.
 */
ORIGAMI_EXPORT launch_parameters_t select_launch(const problem_t& problem,
                                                 const hardware_t& hardware,
                                                 const config_t& config,
                                                 grid_selection_t grid_selection);

/**
 * @brief The launch of a given reduction and grid.
 *
 * Applies what the launch does to a selected grid: under uniform summation order a static
 * two-tile launch is snapped onto a row-uniform grid and parallel reduction is demoted to tree
 * when the grid leaves fewer than two workgroups per tile; a cluster kernel re-cuts the grid into
 * whole clusters.  Then the timesteps, active CUs and K split follow.  Does not call
 * select_grid_size, so a grid selection algorithm may call it for each candidate.
 *
 * @param reduction Reduction strategy before the launch's own adjustments (none for stream_k == 0).
 * @param num_wgs   Requested workgroup count (not clamped; the caller owns feasibility).
 */
ORIGAMI_EXPORT launch_parameters_t finalize_launch(const problem_t& problem,
                                                   const hardware_t& hardware,
                                                   const config_t& config,
                                                   reduction_t reduction,
                                                   size_t num_wgs);

/**
 * @brief Workgroups per cluster of a kernel (Cs along M by Ck along N); 1 where the hardware
 *        has no clusters.
 */
ORIGAMI_EXPORT size_t cluster_size(const hardware_t& hardware, const config_t& config);

/**
 * @brief Data type operand A has in LDS
 *
 * The type of A in global memory, unless the kernel converts A before writing it to LDS (a
 * W4A16 kernel dequantizes its int4 A to the MI type).
 *
 * @param problem Problem characteristics (@see origami::problem_t)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @return data_type_t Type of A's elements in LDS
 */
ORIGAMI_EXPORT data_type_t lds_dtype_a(const problem_t& problem, const hardware_t& hardware);

/**
 * @brief Check if MT fits in LDS
 *
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param mt Macro tile dimensions
 * @param a_dtype Data type of operand A
 * @param b_dtype Data type of operand B
 * @return bool True if MT fits in LDS, false otherwise
 */
ORIGAMI_EXPORT bool check_lds_capacity(const hardware_t& hardware,
                        const dim3_t& mt,
                        const data_type_t& a_dtype,
                        const data_type_t& b_dtype);

/**
 * @brief Check kernel feasibility short-circuit rules used before latency ranking.
 *
 * Mirrors the pre-latency rejection rules in compute_total_latency (small-tile,
 * dot2, and cache-hint gates). Returns false when the config should be dropped.
 */
ORIGAMI_EXPORT bool is_config_feasible(const problem_t& problem,
                                       const hardware_t& hardware,
                                       const config_t& config);

/**
 * @brief Compute limited achievable memory bandwidth based on active CUs
 *
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param num_active_cus number of CU's
 * @return double memory bandwidth
 */
ORIGAMI_EXPORT double compute_mem_bw_from_occupancy(const hardware_t& hardware, size_t num_active_cus);

/**
 * @brief Compute MALL tile dimensions: how many concurrent workgroup tiles fit in MALL.
 *
 * @param grid_m Number of workgroups in M dimension.
 * @param grid_n Number of workgroups in N dimension.
 * @param active_cus Number of active compute units.
 * @param wgm_value Workgroup mapping slab width.
 * @return std::pair<size_t, size_t> (mall_tile_m, mall_tile_n).
 */
ORIGAMI_EXPORT std::pair<size_t, size_t> compute_mall_tiles(size_t grid_m,
                                             size_t grid_n,
                                             size_t active_cus,
                                             size_t wgm_value);

/**
 * @brief Compute L2 tile dimensions: how many tiles share one XCD's L2, shrunk to fit capacity.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param grid_m Number of workgroups in M dimension.
 * @param grid_n Number of workgroups in N dimension.
 * @param active_cus Number of active compute units.
 * @param splitting_factor K-split factor.
 * @param wgm_value Workgroup mapping slab width.
 * @return std::pair<size_t, size_t> (l2_tile_m, l2_tile_n).
 */
ORIGAMI_EXPORT std::pair<size_t, size_t> compute_l2_tiles(const problem_t& problem,
                                           const hardware_t& hardware,
                                           const config_t& config,
                                           size_t grid_m,
                                           size_t grid_n,
                                           size_t active_cus,
                                           size_t splitting_factor,
                                           size_t wgm_value);

/**
 * @brief Map a linear workgroup ID to 4D tile coordinates (k, m, n, b) using WGM slab ordering.
 *
 * Dispatch order: k (innermost) -> mn (WGM slab ordering) -> b (outermost).
 * Within the mn space, slabs of width min(wgm, grid.n) are laid out N-first, then M.
 *
 * @param grid Grid dimensions (k, m, n, b).
 * @param wgm_mapping Workgroup mapping parameters (wgmxcc, wgm).
 * @param id Linear workgroup ID.
 * @return dim4_t 4D tile coordinate.
 */
ORIGAMI_EXPORT dim4_t wgm_to_grid(const dim4_t& grid, const workgroup_mapping_t& wgm_mapping, size_t id);

/**
 * @brief Count unique tile coordinates touched by a contiguous range of workgroup IDs.
 *
 * Computes how many distinct rows (m), columns (n), K-splits (k), and batches (b)
 * appear in the range [start, start+count) under raw dispatch order (no WGMXCC).
 *
 * @param grid Grid dimensions (k, m, n, b).
 * @param wgm WGM slab width (absolute value).
 * @param start First workgroup ID in the range.
 * @param count Number of workgroups in the range.
 * @return dim4_t Unique tile counts in each dimension.
 */
ORIGAMI_EXPORT dim4_t count_unique_range(const dim4_t& grid, int wgm, size_t start, size_t count);

/**
 * @brief Count unique tiles for a specific XCD during a specific timestep.
 *
 * With wgmxcc, XCD x in timestep ts sees cus_per_xcd consecutive tiles
 * in raw dispatch order. Without wgmxcc, falls back to even division.
 *
 * @param grid Grid dimensions (k, m, n, b).
 * @param wgm_mapping Workgroup mapping parameters (wgmxcc, wgm).
 * @param N_CU Total number of CUs.
 * @param num_xcd Number of XCDs.
 * @param xcd_id XCD index (0-based).
 * @param timestep_id Timestep index (0-based).
 * @return dim4_t Unique tile counts in each dimension.
 */
ORIGAMI_EXPORT dim4_t count_unique_tiles(const dim4_t& grid,
                          const workgroup_mapping_t& wgm_mapping,
                          size_t N_CU,
                          size_t num_xcd,
                          size_t xcd_id,
                          size_t timestep_id);

/**
 * @brief Count unique tiles for an entire timestep (all XCDs combined).
 *
 * @param grid Grid dimensions (k, m, n, b).
 * @param wgm_mapping Workgroup mapping parameters (wgmxcc, wgm).
 * @param N_CU Total number of CUs.
 * @param timestep_id Timestep index (0-based).
 * @return dim4_t Unique tile counts in each dimension.
 */
ORIGAMI_EXPORT dim4_t count_unique_tiles_timestep(const dim4_t& grid,
                                   const workgroup_mapping_t& wgm_mapping,
                                   size_t N_CU,
                                   size_t timestep_id);

/**
 * @brief Estimate the L2 hit rates of A and B on gfx1250 from the first launch wave (ids
 * [0, wave), WGMXCC off) on one L2 domain.
 *
 * An approximation, not a per-workgroup count: the wave's distinct rows and columns come from
 * count_unique_range, and each is kept with the chance that one of its ids lands on the
 * domain, which owns xcd_per_l2_domain consecutive XCDs of every NUM_XCD in the round-robin
 * dispatch (dispatch_xcd), at a random phase of the cycle.  The domain's request count is exact.
 * A request hits when another workgroup of the domain already brought its tile, and the domain
 * keeps the share of the footprint that fits its L2.
 *
 * A cluster kernel is dispatched whole and bypasses WGM: the footprint is taken over the
 * cluster grid, each cluster covering several tiles.
 *
 * @param problem Problem description.
 * @param hardware Hardware characteristics (XCD count and L2 domains).
 * @param config Kernel configuration (cluster dimensions).
 * @param context Context computed from the three above (grid, CU budget, per-tile traffic, and
 * context.wgm.wgm, the workgroup mapping: slab width, negative for column-major slabs; 0 is
 * priced as 1).  A cluster kernel overrides it with its column-major cluster slab.
 * @param unique_bytes If set, receives the A + B bytes of the domain's distinct tiles.
 * @return (L2 A, L2 B, MALL A, MALL B) hit rates; there is no MALL, so its rates are 0.
 */
ORIGAMI_EXPORT cache_hit_rates_t estimate_l2_hit_cdna5(const problem_t& problem,
                                                       const hardware_t& hardware,
                                                       const config_t& config,
                                                       const context_t& context,
                                                       double* unique_bytes = nullptr);

/**
 * @brief Compute the number of matrix instructions required to compute a single MT_MXMT_NXMT_K
 * tile.
 *
 * @param mt Macro tile dimensions
 * @param mi Micro tile dimensions
 * @return size_t Number of matrix instructions
 */
ORIGAMI_EXPORT size_t compute_number_matrix_instructions(dim3_t mt, dim3_t mi);

/**
 * @brief Compute arithmetic intensity.
 *
 * @param m problem size M
 * @param n problem size N
 * @param k problem size K
 * @param bytes_per_element bytes per element
 * @return double arithmetic intensity.
 */
ORIGAMI_EXPORT double arithmetic_intensity(double m, double n, double k, double bytes_per_element);

/**
 * @brief Emulated tf32 arithmetic intensity.
 *
 * @param m problem size M
 * @param n problem size N
 * @param k problem size K
 * @param bytes_per_element bytes per element
 * @return double arithmetic intensity.
 */
ORIGAMI_EXPORT double emulated_tf32_arithmetic_intensity(double m, double n, double k, double bytes_per_element);

/**
 * @brief Compute TF32 X1 conversion overhead (SS_BSS path).
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_cvt_overhead_x1(const problem_t& problem,
                               const hardware_t& hardware,
                               const config_t& config);

/**
 * @brief Compute TF32 X3 conversion overhead.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_cvt_overhead(const problem_t& problem,
                            const hardware_t& hardware,
                            const config_t& config);

/**
 * @brief Compute the latency to process a single macro-tile for the given problem and hardware.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @return size_t Latency in cycles.
 */
ORIGAMI_EXPORT size_t compute_mt_compute_latency(const problem_t& problem,
                                  const hardware_t& hardware,
                                  const config_t& config);

/**
 * @brief A linear-estimation method for estimating L2-hitrate.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return double Predicted L2-hitrate.
 */
ORIGAMI_EXPORT double estimate_l2_hit(const problem_t& problem,
                       const hardware_t& hardware,
                       const config_t& config,
                       const context_t& context);

/**
 * @brief Estimate the MALL-hitrate (last-level cache.)
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return double Predicted MALL-hitrate.
 */
ORIGAMI_EXPORT double estimate_mall_hit(const problem_t& problem,
                         const hardware_t& hardware,
                         const config_t& config,
                         const context_t& context);

/**
 * @brief Estimate per-operand L2 and MALL hit rates using the analytical model.
 *
 * Computes unique tiles counts for the first two timesteps using WGM,
 * then estimates temporal reuse from T0->T1 overlap. Extrapolates to all timesteps.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return cache_hit_rates_t
 */
ORIGAMI_EXPORT cache_hit_rates_t estimate_cache_hit_rates(const problem_t& problem,
                                           const hardware_t& hardware,
                                           const config_t& config,
                                           const context_t& context);

/**
 * @brief L2 hit rate from a global (problem-wide) perspective using the refactored API.
 *        Computes in BYTES to correctly handle differing A/B dtypes.
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param l2_capacity_bytes l2 capacity in bytes
 * @return double
 */
ORIGAMI_EXPORT double compute_l2_hit_rate_global(const problem_t& problem,
                                  const hardware_t& hardware,
                                  const config_t& config,
                                  size_t l2_capacity_bytes);

/**
 * @brief Total A+B bytes loaded for one K-window of an MT_M x MT_N tile, with rows rounded up
 * to whole memory transactions on the contiguous axis.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @param k_window K extent of the window (elements).
 * @param transaction_bytes transaction granularity in bytes (e.g. 64 for a DRAM sector).
 * @return double Bytes.
 */
ORIGAMI_EXPORT double compute_operand_window_bytes(const problem_t& problem,
                                                   const config_t& config,
                                                   const context_t& context,
                                                   size_t k_window,
                                                   size_t transaction_bytes);

/**
 * @brief Determine the memory latency per MT_M x MT_N x MT_K Macro Tile (L_MT).
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_memory_latency(const problem_t& problem,
                              const hardware_t& hardware,
                              const config_t& config,
                              const context_t& context);

/**
 * @brief The terms compute_memory_latency combines, as it computes them.
 *
 * Latencies are cycles per K-iteration of one tile on every active CU; L_mem is the largest of
 * the three level latencies and equals compute_memory_latency.
 */
struct ORIGAMI_EXPORT memory_latency_terms_t {
  double H_mem_l2_A   = 0.0;  ///< L2 hit rate of A (estimate_cache_hit_rates)
  double H_mem_l2_B   = 0.0;  ///< L2 hit rate of B
  double H_mem_mall_A = 0.0;  ///< MALL hit rate of A
  double H_mem_mall_B = 0.0;  ///< MALL hit rate of B
  double L_mem_l2     = 0.0;  ///< temporal A/B loads at the occupancy-scaled L2 bandwidth
  double L_mem_mall   = 0.0;  ///< L2 misses at MALL bandwidth (0 without a MALL)
  double L_mem_dram   = 0.0;  ///< MALL misses and non-temporal loads at DRAM bandwidth
  double L_mem        = 0.0;  ///< max(L_mem_l2, L_mem_mall, L_mem_dram)
};

/**
 * @brief compute_memory_latency with its terms.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return memory_latency_terms_t; L_mem is bit-identical to compute_memory_latency.
 */
ORIGAMI_EXPORT memory_latency_terms_t compute_memory_latency_terms(const problem_t& problem,
                                                                  const hardware_t& hardware,
                                                                  const config_t& config,
                                                                  const context_t& context);

/**
 * @brief Compute the epilogue latency for a single tile.
 *
 * Models the cost of writing output (or workspace partials) after the main loop:
 * ACC->VGPR transfer, edge-tile bounds checking, global memory stores, and
 * in-kernel serial reduction (if applicable).
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return double Epilogue latency in cycles.
 */
ORIGAMI_EXPORT double compute_epilogue_latency(const problem_t& problem,
                                const hardware_t& hardware,
                                const config_t& config,
                                const context_t& context,
                                double* scalar_store_fraction = nullptr);

/**
 * @brief LDS->VGPR read time of one MT_K-deep K-iteration of a tile.
 *
 * Mirrors TensileLite's local reads: every wave reads its own M (or N) slice, so
 * A is read once per wave column and B once per wave row.  An operand whose M/N
 * axis is contiguous in LDS is read VectorWidth elements per lane, i.e.
 * LoopIters * MIWaveTile * MIInputPerThread / VW reads per wave.  Unroll-major and
 * LDS-transpose operands read along K at full width; DirectToVgpr operands skip LDS.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param full_width Charge every read at full bank width (the VectorWidth-independent floor).
 * @return double LDS cycles per K-iteration, in the units of compute_mt_compute_latency.
 */
ORIGAMI_EXPORT double compute_local_read_latency(const problem_t& problem,
                                                 const hardware_t& hardware,
                                                 const config_t& config,
                                                 bool full_width = false);

/**
 * @brief Computes the latency to compute a K-COMPLETE tile.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_tile_latency(const problem_t& problem,
                            const hardware_t& hardware,
                            const config_t& config,
                            const context_t& context);

/**
 * @brief The terms compute_tile_latency combines, as it computes them.
 *
 * Cycles unless noted. L_tile_total = (L_prologue + L_mainloop + L_epilogue + L_lsu_reduce) *
 * weight_tile_total, and L_mainloop is the sum of its eight terms (L_main ... L_du_waste).
 */
struct ORIGAMI_EXPORT tile_latency_terms_t {
  memory_latency_terms_t memory{};  ///< L_mem of one K-iteration and its terms

  /// Per-K-iteration compute.
  double L_mt_compute = 0.0;  ///< MFMA time of one MT_M x MT_N x MT_K step (compute_mt_compute_latency)
  double L_lds_read   = 0.0;  ///< compute_local_read_latency(full_width = false)
  double L_lds_floor  = 0.0;  ///< compute_local_read_latency(full_width = true)
  double L_local_read = 0.0;  ///< exposed LDS read: max(0, L_lds_read - max(L_mt_compute, L_lds_floor))
  double wgs_per_cu   = 0.0;  ///< workgroups resident on one CU (occupancy- and grid-capped)
  double L_compute    = 0.0;  ///< L_mt_compute after co-residency scaling, plus L_local_read
  double L_cvt        = 0.0;  ///< TF32 / f32-to-BF16 conversion per main-loop iteration

  /// K-loop structure.
  long   k_iters        = 0;    ///< full MT_K iterations per workgroup (split-K sharded)
  long   num_main_iters = 0;    ///< max(k_iters - PGR, 0)
  long   num_ngll_iters = 0;    ///< drain iterations
  size_t tail_k         = 0;    ///< K % MT_K
  double tail_fraction  = 0.0;  ///< tail_k / MT_K
  double eff_scale      = 1.0;  ///< main-loop issue efficiency (1 when splitting_factor > 4)
  double utilization         = 1.0;  ///< calculate_work_utilization
  double compute_utilization = 1.0;  ///< calculate_compute_utilization

  /// Prologue and main loop.
  double L_prologue          = 0.0;  ///< L_mem when k_iters > 0
  double L_main              = 0.0;  ///< steady-state iterations
  double L_ngll              = 0.0;  ///< drain iterations
  double L_nll               = 0.0;  ///< terminal compute iteration
  double L_main_per_iter     = 0.0;  ///< one full MT_K iteration (DepthU-waste unit)
  double L_tail              = 0.0;  ///< partial-K window
  double L_pgr_stall         = 0.0;  ///< PGR fill/drain exposure
  double L_loop_overhead     = 0.0;  ///< per-iteration bookkeeping
  double L_single_lds_buffer = 0.0;  ///< exposed tile writes with one LDS buffer
  double depth_waste_ratio   = 0.0;  ///< unused DepthU depth, in K-iterations
  double batched_fill_ratio  = 0.0;  ///< batched few-iteration fill/drain
  double m_edge_ratio        = 0.0;  ///< single-tile M overshoot
  double L_du_waste          = 0.0;  ///< the three waste ratios charged at L_main_per_iter
  double L_mainloop          = 0.0;  ///< sum of the eight main-loop terms

  /// Epilogue and total.
  double epi_occ_exposure      = 1.0;  ///< max(1, EPILOGUE_OCC_SATURATION / wgs_per_cu)
  double scalar_store_fraction = 0.0;  ///< from compute_epilogue_latency
  double store_exposure        = 0.0;  ///< epilogue share of main loop + epilogue
  double scalar_store_mult     = 1.0;  ///< exposed scalar-store penalty
  double L_epilogue            = 0.0;  ///< final epilogue (occupancy exposure and scalar stores)
  double L_lsu_reduce          = 0.0;  ///< compute_lsu_reduction_latency
  double weight_tile_total     = 1.0;  ///< hand-opt discount after the XCD-alignment rule
  double L_tile_total          = 0.0;  ///< compute_tile_latency
};

/**
 * @brief compute_tile_latency with its terms, in one evaluation.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return tile_latency_terms_t; L_tile_total is bit-identical to compute_tile_latency and
 *         memory.L_mem to compute_memory_latency.
 */
ORIGAMI_EXPORT tile_latency_terms_t compute_tile_latency_terms(const problem_t& problem,
                                                              const hardware_t& hardware,
                                                              const config_t& config,
                                                              const context_t& context);

/**
 * @brief Computes the latency per K-complete macro-tile timestep.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_timestep_latency(const problem_t& problem,
                                const hardware_t& hardware,
                                const config_t& config,
                                const context_t& context);

/**
 * @brief Compute the latency of the parallel reduction kernel (separate kernel launch).
 *
 * For parallel reduction, the GEMM kernel writes partials to workspace and a second
 * kernel is launched to read all partials, accumulate, and write the final output.
 * This function estimates the latency of that second kernel including launch overhead.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param context Execution context with derived parameters.
 * @return double Latency in cycles (0 if no parallel reduction).
 */
ORIGAMI_EXPORT double compute_parallel_reduction_latency(const problem_t& problem,
                                          const hardware_t& hardware,
                                          const config_t& config,
                                          const context_t& context);

/**
 * @brief Compute the total latency of a gemm based on the latency of one timestep multiplied by the
 * number of timesteps. (@see compute_timestep_latency)
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration. Non-temporal availability is read from
 * config.non_temporal_a_available and config.non_temporal_b_available.
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_total_latency(const problem_t& problem,
                                            const hardware_t& hardware,
                                            const config_t& config);

/**
 * @brief compute_total_latency for an explicit launch instead of the one config.grid_selection picks.
 *
 * Use it to price a candidate grid (@see finalize_launch).  The launch is ignored by the paths that
 * do not model a grid: the simulation prediction mode and W4A16 decode kernels, which return the
 * same latency for any launch, and rejected configs, which return the maximum.
 *
 * @param launch A launch from finalize_launch() or select_launch().
 * @return double Latency in cycles.
 */
ORIGAMI_EXPORT double compute_total_latency_for_launch(const problem_t& problem,
                                                       const hardware_t& hardware,
                                                       const config_t& config,
                                                       const launch_parameters_t& launch);

}  // namespace gemm
}  // namespace origami
