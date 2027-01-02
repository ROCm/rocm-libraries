// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <map>
#include <string>
#include <string_view>

#include "origami/hardware.hpp"
#include "origami/types.hpp"

/// Predicted latency change of an edit to one TensileLite GEMM grid kernel.
///
/// score compares two launches of one kernel. score_kernels compares a kernel with the kernel a
/// structural edit turns it into. Neither ranks candidate kernels (origami::rank_configs does),
/// and neither checks that an edit is legal.
namespace origami::edit_delta {

/// ok means both latencies were predicted. unsupported means the inputs are invalid or outside
/// what the backend models. error means the backend failed.
enum class status_t { ok, unsupported, error };

/// The latencies and the delta are set only when the status is ok.
struct result_t {
  status_t status = status_t::unsupported;
  std::string detail;              ///< The reason for a refusal or a failure.
  double base_us             = 0;  ///< Predicted latency of the base config in microseconds.
  double edit_us             = 0;  ///< Predicted latency of the edited config in microseconds.
  double predicted_delta_pct = 0;  ///< 100 * (edit_us - base_us) / base_us. Negative is faster.
};

/// A latency model the scorer can use.
struct backend_t {
  std::string kind;           ///< "analytical" or "simulation".
  double eval_ms_median = 0;  ///< Reference CPU cost of scoring one pair in milliseconds.
  std::string accuracy_ref;   ///< A measured accuracy for edits, or a note that there is none.
  /// Latency of one config in microseconds. A launch the model does not cover is reported by
  /// std::invalid_argument or by a result that is not positive, not finite or the largest double.
  double (*evaluate_us)(const problem_t&, const hardware_t&, config_t) = nullptr;
  /// Optional. Returns why the model cannot tell the two configs apart, or nullptr.
  const char* (*unsupported_reason)(const hardware_t&, const config_t&, const config_t&) = nullptr;
};

using registry_t = std::map<std::string, backend_t, std::less<>>;

/// The built-in backends. "origami-analytical" is the estimator and "formocast" the simulator.
ORIGAMI_EXPORT const registry_t& backends();

/// Score a launch edit of one kernel. The edited config may differ from the base in at most one
/// of GlobalSplitU (config_t::tensile().global_split_u) and config_t::workgroup_mapping. The
/// prediction mode of a config is ignored, because the backend sets it. Both configs are
/// resolved TensileLite grid kernels without Stream-K or clusters, and each is validated before
/// a backend evaluates it. The analytical backend refuses an edit of a field its estimator does
/// not read. The Formocast backend needs the loop clocks of the kernel
/// (tensile().math_clocks_unrolled_loop). To add a model, pass a copy of backends() with one
/// more entry.
ORIGAMI_EXPORT result_t score(const problem_t& problem,
                              const hardware_t& hardware,
                              const config_t& base,
                              const config_t& edited,
                              std::string_view backend   = "origami-analytical",
                              const registry_t& registry = backends());

/// Compare the incumbent with the same solution after a structural edit, such as a different
/// tile. Both kernels take the same launch. A pair that differs in the split, the workgroup
/// mapping, the occupancy, the workspace or the solution index is refused. So is a pair of
/// configs that compare equal, because the edit then changes no input of the model. Two
/// configs that differ only in fields a model leaves unused are scored, and the delta is zero.
ORIGAMI_EXPORT result_t score_kernels(const problem_t& problem,
                                      const hardware_t& hardware,
                                      const config_t& base,
                                      const config_t& edited,
                                      std::string_view backend   = "origami-analytical",
                                      const registry_t& registry = backends());

}  // namespace origami::edit_delta
