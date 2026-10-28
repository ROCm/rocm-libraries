/*******************************************************************************
 *
 * MIT License
 *
 * Copyright 2025-2026 AMD ROCm(TM) Software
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

#include "origami/hardware.hpp"
#include "origami/nn/types.hpp"
#include "origami/types.hpp"

#include <optional>
#include <vector>

namespace origami::nn::detail {

class IRecommender {
 public:
  virtual ~IRecommender() = default;
  virtual model_info_t info() const           = 0;
  virtual std::vector<prediction_result_t> rank(const problem_t& problem,
                                                const hardware_t& hardware,
                                                const std::vector<config_t>& configs,
                                                const inference_options_t& options) = 0;
};

/// A backend that re-orders the analytical ranking (inference_mode_t::analytical_rerank).
class IReranker {
 public:
  virtual ~IReranker()              = default;
  virtual model_info_t info() const = 0;
  /// Re-order @p results in place; false leaves them unchanged.
  virtual bool rerank(const problem_t& problem,
                      const hardware_t& hardware,
                      std::vector<prediction_result_t>& results,
                      const inference_options_t& options) = 0;
};

std::optional<std::vector<prediction_result_t>> try_rank_with_model(
    model_handle_t handle,
    const problem_t& problem,
    const hardware_t& hardware,
    const std::vector<config_t>& configs,
    const inference_options_t& options);

/// Hands @p results to options.rerank_source->prepare(), then re-ranks them with @p handle's model.
bool try_rerank_with_model(model_handle_t handle,
                           const problem_t& problem,
                           const hardware_t& hardware,
                           std::vector<prediction_result_t>& results,
                           const inference_options_t& options);

model_handle_t resolve_model_handle(const rank_options_t& options);

/// The analytical_rerank handle: nn_model, else library_models->olc, else the session default.
model_handle_t resolve_rerank_handle(const rank_options_t& options);

rank_options_t resolve_rank_options(rank_options_t options);

}  // namespace origami::nn::detail
