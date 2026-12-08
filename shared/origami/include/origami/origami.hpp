/*******************************************************************************
 *
 * MIT License
 *
 * Copyright 2025 AMD ROCm(TM) Software
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <functional>
#include <set>
#include <tuple>
#include <vector>

#include "origami/hardware.hpp"
#include "origami/types.hpp"
#include "origami/origami_export.h"

namespace origami {

/**
 * @brief Based on the provided problem and configs; selects the best config.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param configs Vector of all possible valid configurations.
 * @return prediction_result_t Configurations with best latency.
 */
ORIGAMI_EXPORT prediction_result_t select_config(const problem_t& problem,
                                  const hardware_t& hardware,
                                  const std::vector<config_t>& configs,
                                  model_t model = model_t::gemm);

/**
 * @brief Select best workgroup-mapping for the given tile size.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @param skGrid StreamK grid size.
 * @return workgroup_mapping_t Workgroup mapping parameters (wgmxccchunk, wgmxcc, wgm).
 */
ORIGAMI_EXPORT workgroup_mapping_t select_workgroup_mapping(const problem_t& problem,
                                             const hardware_t& hardware,
                                             const config_t& config,
                                             size_t skGrid);

/**
 * @brief Rank the candidate ClusterDims [Cm, Cn] for the given tile size (gfx1250 only).
 *
 * The candidates are the ClusterDims with sides in heuristic_defaults_t::GFX1250_CLUSTER_DIM_SIDES.
 * Each is scored as the time of its launch in rounds (@see origami::cluster_dim_score_t).  The
 * launch is the one Origami computes for @p config with that ClusterDim (@see gemm::context_t,
 * gemm::compute_cluster_schedule), so @p config must carry what the launch reads: the kernel's
 * stream_k (3: static StreamK, 0: non-persistent), occupancy, and the launch's workspace_size and
 * workspace_size_per_elem_c (the bytes of a partial-tile element).  The ranking values of these
 * two (SIZE_MAX) and the config_t defaults (0) take K splits from the 1x1 candidate and change
 * picks on small grids.  PrefetchGL2 is read from config.tensile(); a config without TensileLite
 * params counts as PrefetchGL2 0.  The config's own cluster_dim is not read.
 * The leading dimensions of A and B are taken as the default, so K is their stride: when it is
 * not a multiple of 8 B (K not a multiple of 4 for BF16) only 1x1 is ranked.
 * Measured for BF16 TN only; other data types and transposes are still to be verified.
 * Not covered: a problem.num_cus cap (or a hardware) that leaves fewer WGPs per shader engine
 * than a candidate cluster has workgroups; such a cluster is scored with one worker per wave.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @return std::vector<cluster_dim_score_t> Candidates with their scores, best first; ties go to
 * the smaller [Cm, Cn].  Empty off gfx1250, for invalid sizes and for kernels without a cluster
 * schedule (stream_k other than 0 and 3).
 */
ORIGAMI_EXPORT std::vector<cluster_dim_score_t> rank_cluster_dims(const problem_t& problem,
                                                                  const hardware_t& hardware,
                                                                  const config_t& config);

/**
 * @brief Select best ClusterDim for the given tile size.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration.
 * @return dim3_t ClusterDim {Cm, Cn, 1}: the first entry of rank_cluster_dims(), {1, 1, 1} when
 * it is empty.
 */
ORIGAMI_EXPORT dim3_t select_cluster_dim(const problem_t& problem,
                                         const hardware_t& hardware,
                                         const config_t& config);

/**
 * @brief Select best staggerU for the given tile size.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param config Kernel configuration
 * @param skGrid StreamK grid size
 * @param wgm Workgroup mapping
 * @return staggerU_t StaggerU parameters (staggerUMapping, staggerU, staggerUStrideShift).
 */
ORIGAMI_EXPORT staggerU_t select_staggerU(const problem_t& problem,
                           const hardware_t& hardware,
                           const config_t& config,
                           size_t skGrid,
                           int32_t wgm);

/**
 * @brief Rank configurations based on predicted performance.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param configs List of candidate configurations to rank
 * @param model Model type to use for ranking (gemm or attention)
 * @return std::vector<prediction_result_t> Configurations with latencies ranked by performance
 * (best first). If every candidate is rejected, returns a ranking of the rejected configs
 * (max latency) instead of throwing.
 *
 * Non-temporal availability is read from each config
 * (config_t::non_temporal_a_available / non_temporal_b_available). Call
 * memoize_non_temporal_availability() once when the candidate list is built.
 * @throws std::runtime_error if @p configs is empty.
 */
ORIGAMI_EXPORT std::vector<prediction_result_t> rank_configs(const problem_t& problem,
                                              const hardware_t& hardware,
                                              const std::vector<config_t>& configs,
                                              model_t model = model_t::gemm);

/**
 * @brief Record per-macro-tile non-temporal availability on each config.
 *
 * A non-temporal read (cache hint 4) counts only for configs with the same
 * mt.m, mt.n, and mt.k. Call once when @p configs is assembled. rank_configs()
 * then loads the two bools and does not rebuild this map.
 */
ORIGAMI_EXPORT void memoize_non_temporal_availability(std::vector<config_t>& configs);

/**
 * @brief Rank configurations using analytical or ML inference options.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param configs List of candidate configurations to rank
 * @param options Inference mode, backend selection, and NN knobs
 * @return std::vector<prediction_result_t> Configurations ranked by predicted performance
 */
ORIGAMI_EXPORT std::vector<prediction_result_t> rank_configs(const problem_t& problem,
                                              const hardware_t& hardware,
                                              const std::vector<config_t>& configs,
                                              rank_options_t options);

/**
 * @brief Select best configuration based only on M, N, K dimensions with default settings.
 *
 * @param M Problem dimension M
 * @param N Problem dimension N
 * @param K Problem dimension K
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param configs List of candidate configurations
 * @return prediction_result_t Configurations with best latency.
 */
ORIGAMI_EXPORT prediction_result_t select_config_mnk(std::size_t M,
                                      std::size_t N,
                                      std::size_t K,
                                      const hardware_t& hardware,
                                      const std::vector<config_t>& configs);

/**
 * @brief Select top K configurations based on performance ranking.
 *
 * @param problem Problem description (M, N, K, etc.)
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param configs List of candidate configurations to rank
 * @param topk Number of top configurations to return
 * @return std::vector<prediction_result_t> Top K configurations ranked by performance (best first)
 */
ORIGAMI_EXPORT std::vector<prediction_result_t> select_topk_configs(const problem_t& problem,
                                                     const hardware_t& hardware,
                                                     const std::vector<config_t>& configs,
                                                     std::size_t topk,
                                                     model_t model = model_t::gemm);

/**
 * @brief Given a latency, compute the achieved throughput in gflops.
 *
 * @param hardware Hardware characteristics (@see origami::hardware_t)
 * @param problem Problem description (M, N, K, etc.)
 * @param latency Kernel latency.
 * @return double Throughput in gflops/s.
 */
ORIGAMI_EXPORT double compute_perf_gflops(const hardware_t& hardware,
                           const problem_t& problem,
                           const double latency);

}  // namespace origami
