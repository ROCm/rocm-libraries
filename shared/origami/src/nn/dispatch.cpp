// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "origami/nn/detail/recommender.hpp"

#include "origami/nn/detail/model_store.hpp"
#include "origami/nn/nn.hpp"
#if ORIGAMI_ENABLE_OLC
#include "origami/nn/olc/rank.hpp"
#endif
#if ORIGAMI_ENABLE_NN
#include "origami/nn/twrec/rank.hpp"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace origami::nn::detail {
namespace {

model_handle_t first_valid(model_handle_t a, model_handle_t b, model_handle_t c) {
  if (a >= 0) return a;
  if (b >= 0) return b;
  return c;
}

#if ORIGAMI_ENABLE_NN
bool any_scored(const std::vector<prediction_result_t>& results) {
  for (const auto& r : results) {
    if (std::isfinite(r.score)) return true;
  }
  return false;
}

class TilewrightRecommender final : public IRecommender {
 public:
  TilewrightRecommender(model_handle_t handle,
                        std::shared_ptr<const twrec::detail::LoadedModel> model)
      : handle_(handle), model_(std::move(model)) {}

  model_info_t info() const override {
    if (std::optional<model_info_t> registered = nn::model_info(handle_)) {
      return *registered;
    }
    model_info_t fallback;
    fallback.backend = backend_id_t::tilewright_v1;
    return fallback;
  }

  std::vector<prediction_result_t> rank(const problem_t& problem,
                                        const hardware_t& hardware,
                                        const std::vector<config_t>& configs,
                                        const inference_options_t& options) override {
    if (model_ == nullptr) return {};

    const std::vector<twrec::rank_entry_t> tw_results =
        twrec::rank_configs(*model_, problem, hardware, configs, options);

    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    std::vector<prediction_result_t> results;
    results.reserve(tw_results.size());
    // The model produces a score, not a time, so latency stays NaN. An unscored entry has
    // neither a latency nor a score.
    for (const twrec::rank_entry_t& r : tw_results) {
      results.push_back(
          prediction_result_t{kNaN, configs[r.config_index], r.scored ? r.score : kNaN});
    }
    return results;
  }

 private:
  model_handle_t handle_;
  // Held for the whole call so unload_model cannot free the model mid-rank.
  std::shared_ptr<const twrec::detail::LoadedModel> model_;
};
#endif

#if ORIGAMI_ENABLE_OLC
class OlcReranker final : public IReranker {
 public:
  OlcReranker(model_handle_t handle, std::shared_ptr<const olc::corrector_t> corrector)
      : handle_(handle), corrector_(std::move(corrector)) {}

  model_info_t info() const override {
    if (std::optional<model_info_t> registered = nn::model_info(handle_)) {
      return *registered;
    }
    model_info_t fallback;
    fallback.backend = backend_id_t::olc_v1;
    return fallback;
  }

  bool rerank(const problem_t& problem,
              const hardware_t& hardware,
              std::vector<prediction_result_t>& results,
              const inference_options_t& options) override {
    return olc::rerank_configs(*corrector_, problem, hardware, results, options.rerank_source);
  }

 private:
  model_handle_t handle_;
  // Held for the whole call so unload_model cannot free the model mid-rank.
  std::shared_ptr<const olc::corrector_t> corrector_;
};
#endif

}  // namespace

std::optional<std::vector<prediction_result_t>> try_rank_with_model(
    model_handle_t handle,
    const problem_t& problem,
    const hardware_t& hardware,
    const std::vector<config_t>& configs,
    const inference_options_t& options) {
#if ORIGAMI_ENABLE_NN
  if (handle < 0) return std::nullopt;

  // One lookup, taken before ranking. The registry only stores tilewright payloads, so a
  // non-null payload implies the tilewright backend.
  std::shared_ptr<const twrec::detail::LoadedModel> model = model_payload(handle);
  if (model == nullptr) return std::nullopt;

  // The weights are fit to one architecture. Checked here, not at load, because one process
  // can serve several devices. A mismatch declines the model, so nn_fallback goes analytical.
  const std::string_view hardware_arch = hardware_t::arch_enum_to_name(hardware.arch);
  if (model->arch != hardware_arch) {
    if (nn::diagnostics_enabled()) {
      std::fprintf(stderr,
                   "[ORIGAMI_NN_DIAG] model arch %s does not match hardware %.*s; not using NN\n",
                   model->arch.c_str(),
                   static_cast<int>(hardware_arch.size()),
                   hardware_arch.data());
    }
    return std::nullopt;
  }

  TilewrightRecommender recommender(handle, std::move(model));
  auto results = recommender.rank(problem, hardware, configs, options);
  if (!any_scored(results)) return std::nullopt;
  return results;
#else
  (void)handle, (void)problem, (void)hardware, (void)configs, (void)options;
  return std::nullopt;
#endif
}

bool try_rerank_with_model(model_handle_t handle,
                           const problem_t& problem,
                           const hardware_t& hardware,
                           std::vector<prediction_result_t>& results,
                           const inference_options_t& options) {
#if ORIGAMI_ENABLE_OLC
  if (options.rerank_source) options.rerank_source->prepare(results);
  if (handle < 0) return false;

  std::shared_ptr<const olc::corrector_t> corrector = olc_payload(handle);
  if (corrector == nullptr) return false;

  OlcReranker reranker(handle, std::move(corrector));
  return reranker.rerank(problem, hardware, results, options);
#else
  (void)handle, (void)problem, (void)hardware, (void)results, (void)options;
  return false;
#endif
}

model_handle_t resolve_rerank_handle(const rank_options_t& options) {
  // olc_v1 is the re-rank backend, so auto_select resolves to it.
  if (options.nn_backend != nn_backend_t::auto_select && options.nn_backend != nn_backend_t::olc)
    return invalid_handle;
  return first_valid(options.nn_model,
                     options.library_models ? options.library_models->get(backend_id_t::olc_v1)
                                            : invalid_handle,
                     nn::default_model(backend_id_t::olc_v1));
}

model_handle_t resolve_model_handle(const rank_options_t& options) {
  // auto_select and tilewright resolve the same way while tilewright is the only backend: the
  // per-call handle, then the library's, then the session default.
  switch (options.nn_backend) {
    case nn_backend_t::auto_select:
    case nn_backend_t::tilewright:
      return first_valid(options.nn_model,
                         options.library_models
                             ? options.library_models->get(backend_id_t::tilewright_v1)
                             : invalid_handle,
                         nn::default_model(backend_id_t::tilewright_v1));
    case nn_backend_t::olc:
      return resolve_rerank_handle(options);
  }
  return invalid_handle;
}

rank_options_t resolve_rank_options(rank_options_t options) {
  // Only a caller that did not choose a mode reads the environment. An explicit request,
  // analytical included, is left alone. After this block `inference` is never from_env, so
  // callers can compare it against analytical to mean "skip the NN".
  if (options.inference == inference_mode_t::from_env) {
    options.inference = inference_mode_t::analytical;
    if (const char* mode = std::getenv("ORIGAMI_INFERENCE_MODE")) {
      if (std::string(mode) == "nn") {
        options.inference = inference_mode_t::nn;
      } else if (std::string(mode) == "nn_fallback") {
        options.inference = inference_mode_t::nn_fallback;
      }
    }
  }

  if (const char* backend = std::getenv("ORIGAMI_NN_BACKEND")) {
    if (options.nn_backend == nn_backend_t::auto_select) {
      const std::string value(backend);
      if (value == "tilewright") {
        options.nn_backend = nn_backend_t::tilewright;
      }
    }
  }
  return options;
}

}  // namespace origami::nn::detail

namespace origami::nn {

bool nn_inference_requested(inference_mode_t requested) {
  rank_options_t options;
  options.inference = requested;
  return detail::resolve_rank_options(options).inference != inference_mode_t::analytical;
}

bool diagnostics_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("ORIGAMI_NN_DIAG");
    return value != nullptr && value[0] != '\0' && std::string_view(value) != "0";
  }();
  return enabled;
}

}  // namespace origami::nn
