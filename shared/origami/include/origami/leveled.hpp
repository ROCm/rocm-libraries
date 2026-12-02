// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The leveled estimation cascade used by argsort_configs() (and so rank_configs()) when
// ORIGAMI_LEVELED_ESTIMATION is set.

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "origami/hardware.hpp"
#include "origami/origami_export.h"
#include "origami/types.hpp"

namespace origami {
namespace gemm {

/// Output of rank_leveled_estimation().
struct leveled_estimation_result_t {
  /// (latency, index into the configs) for the configs scored with the full model, in scoring
  /// (proxy) order. The caller orders them (argsort_configs() sorts by latency, then index).
  std::vector<argsort_result_t> scored;
  /// (proxy cost, index) of the configs that passed level 0 but were not scored with the
  /// full model, in proxy order (cheapest first, index order on equal proxy cost). The proxy
  /// cost is in cycles, like a full latency, but only approximates it (it is usually below the
  /// full latency, but not always: on gfx1250 it can be well above), so it must not be compared
  /// with the latencies in `scored`.
  std::vector<argsort_result_t> pruned;
  /// True when the full level was skipped on purpose (leveled_params_t::min_eval == 0): nothing
  /// is scored and `pruned` holds every config that passed level 0, to be ranked by proxy cost.
  bool proxy_only = false;
};

/**
 * @brief Whether argsort_configs() should run the leveled cascade for this problem and list.
 *
 * False when the cascade could not prune anything, so it would only add its proxy pass
 * and the single pass gives the same ranking:
 * - the list has at most leveled_params_t::max_eval configs,
 * - a config is not in estimation mode (the cascade handles estimation-mode lists only),
 * - the problem is empty (M, N, K or batch is zero),
 * - the problem is W4A16 (its decode kernels have their own model),
 * - the A, B or D type is invalid (it has no byte size),
 * - the compute type is XFloat32 (the proxy does not model its conversion overhead),
 * - an operand, output or compute type is complex (the proxy ranks these lists poorly),
 * - the shape is GEMV (M == 1 or N == 1).
 *
 * Split-K-prone shapes are pruned with a larger keep floor (leveled_params_t::max_eval_split_k).
 */
ORIGAMI_EXPORT bool leveled_estimation_applies(const problem_t& problem,
                                const hardware_t& hardware,
                                const std::vector<config_t>& configs);

/**
 * @brief Score configs with the leveled (coarse-to-fine) estimation cascade.
 *
 * 1. Level 0: drop configs that the single-pass ranking rejects without running the
 *    model (LDS capacity, then the invalid, heuristic, ANALYTICAL_GEMM_PICK and short-circuit rejections of compute_total_latency()).
 * 2. Level 1: score the rest with a cheap context-free proxy, which orders them and caps the
 *    configs the full model may score at max(max_eval, n * max_eval_fraction), where n is the
 *    number of configs that passed level 0 and max_eval is leveled_params_t::max_eval_split_k
 *    for split-K-prone shapes (at least 1, at most n).
 *    Configs whose proxy cost equals that of the last config under the cap are under it too,
 *    so the cut never splits a group of equal proxy cost.
 * 3. Full level: in the proxy order, build the context and score the configs with
 *    compute_total_latency(), the same latency the single-pass ranking computes.
 *    It starts with leveled_params_t::min_eval configs (a group of equal proxy cost together)
 *    and goes on one group at a time until the next config's proxy cost (scaled by
 *    leveled_params_t::stop_margin; an approximate lower bound of its full latency) is too high
 *    for it to rank among the best leveled_params_t::top_k full latencies, or the cap is reached.
 *    The unscored configs are returned in proxy order.
 *    With leveled_params_t::min_eval == 0 this level is skipped (proxy-only ranking).
 *
 * The caller checks leveled_estimation_applies() first. Every config that passes level 0
 * appears in exactly one of the two output lists.
 *
 * @return The scored survivors and the pruned configs. Both are empty if every config is
 *         rejected at level 0.
 */
ORIGAMI_EXPORT leveled_estimation_result_t rank_leveled_estimation(const problem_t& problem,
                                                    const hardware_t& hardware,
                                                    const std::vector<config_t>& configs);

}  // namespace gemm
}  // namespace origami
