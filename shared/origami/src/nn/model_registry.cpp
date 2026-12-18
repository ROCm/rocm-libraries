// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "origami/nn/nn.hpp"

#include "origami/nn/detail/model_store.hpp"
#if ORIGAMI_ENABLE_OLC
#include "origami/nn/features/gemm_olc.hpp"
#include "origami/nn/olc/load_validate.hpp"
#endif
#if ORIGAMI_ENABLE_NN
#include "origami/nn/features/gemm_tilewright.hpp"
#include "origami/nn/twrec/twrec_loader.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace origami::nn {
namespace {

std::mutex g_mutex;
// shared_ptr so a ranking call that obtained a payload keeps it alive across unload_model.
// A handle is an index into g_models. An OLC model takes a slot too (left null) so the two
// backends share one handle space; its payload is in g_olc_models.
std::vector<std::shared_ptr<const twrec::detail::LoadedModel>> g_models;
#if ORIGAMI_ENABLE_OLC
std::unordered_map<model_handle_t, std::shared_ptr<const olc::corrector_t>> g_olc_models;
model_handle_t g_default_olc = invalid_handle;
#endif
std::unordered_map<std::string, model_handle_t> g_path_to_handle;
// Index lookups by (weights dir, backend, logic stem). A miss is stored as invalid_handle, so a
// logic file with no model is not re-read from disk for every library that asks. Entries live
// for the process: weights are expected to be in place before the first lookup.
std::unordered_map<std::string, model_handle_t> g_index_lookup;
// Manifests that failed to load, so a bad file referenced by several stems is parsed once.
std::unordered_set<std::string> g_failed_manifests;
std::unordered_map<model_handle_t, model_info_t> g_infos;
model_handle_t g_default_tilewright = invalid_handle;

constexpr const char* kOrigamiNnIndex = "origami_nn_index";

const char* backend_name(backend_id_t backend) {
  switch (backend) {
    case backend_id_t::tilewright_v1:
      return "tilewright";
    case backend_id_t::olc_v1:
      return "olc";
  }
  return nullptr;
}

std::string resolve_weights_dir(const std::string& hint_dir) {
  if (!hint_dir.empty()) return hint_dir;
  if (const char* env = std::getenv("ORIGAMI_NN_WEIGHTS_DIR")) return env;
  return {};
}

#if ORIGAMI_ENABLE_NN
bool ends_with(const std::string& value, const std::string& suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_yaml_manifest(const std::string& path) { return ends_with(path, ".tilewright.yaml"); }

model_info_t make_tilewright_info(const twrec::detail::LoadedModel& model) {
  model_info_t info;
  info.backend                     = backend_id_t::tilewright_v1;
  info.arch                        = model.arch;
  info.features.catalog_id         = features::gemm_tilewright::catalog_id;
  info.features.feature_names_hash = model.feature_names_hash;  // the manifest's, not the build's
  info.features.query_dim          = model.q_dim;
  info.features.item_dim           = model.i_dim;
  info.features.interaction_dim    = model.x_dim;
  info.n_cells                     = static_cast<std::uint32_t>(model.cells.size());
  info.n_splits                    = static_cast<std::uint32_t>(model.splits.size());
  return info;
}

void print_load_diag(model_handle_t handle,
                     const std::string& path,
                     const twrec::detail::LoadedModel& model) {
  if (!diagnostics_enabled()) {
    return;
  }
  std::fprintf(stderr,
               "[ORIGAMI_NN_DIAG] handle=%d path=%s arch=%s qhash=%s qdim=%u idim=%u xdim=%u "
               "n_cells=%zu n_splits=%zu\n",
               handle,
               path.c_str(),
               model.arch.c_str(),
               model.feature_names_hash.c_str(),
               model.q_dim,
               model.i_dim,
               model.x_dim,
               model.cells.size(),
               model.splits.size());
  std::fflush(stderr);
}

model_handle_t load_tilewright_manifest(const std::string& path) {
  if (!is_yaml_manifest(path)) return invalid_handle;

  {
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_path_to_handle.find(path);
    if (it != g_path_to_handle.end()) return it->second;
    if (g_failed_manifests.count(path) != 0) return invalid_handle;
  }

  auto model = std::make_unique<twrec::detail::LoadedModel>();
  if (!twrec::load_twrec_yaml(path, model.get())) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_failed_manifests.insert(path);
    return invalid_handle;
  }

  std::lock_guard<std::mutex> lock(g_mutex);
  const auto it = g_path_to_handle.find(path);
  if (it != g_path_to_handle.end()) return it->second;

  const model_handle_t handle = static_cast<model_handle_t>(g_models.size());
  g_models.push_back(std::move(model));
  g_path_to_handle[path] = handle;
  const model_info_t info = make_tilewright_info(*g_models[static_cast<std::size_t>(handle)]);
  g_infos[handle]         = info;
  print_load_diag(handle, path, *g_models[static_cast<std::size_t>(handle)]);
  return handle;
}

#endif

#if ORIGAMI_ENABLE_OLC
model_info_t make_olc_info(const olc::corrector_t& corrector) {
  const olc::ensemble_t& model  = corrector.model();
  model_info_t           info;
  info.backend                  = backend_id_t::olc_v1;
  info.arch                     = model.head_string("arch");
  info.features.catalog_id      = features::gemm_olc::catalog_id;
  info.features.feature_names_hash = model.head_string("feature_schema_hash");
  info.features.interaction_dim = static_cast<std::uint32_t>(model.features().size());
  return info;
}

void print_olc_load_diag(model_handle_t handle,
                         const std::string& path,
                         const olc::corrector_t& corrector) {
  if (!diagnostics_enabled()) {
    return;
  }
  const olc::ensemble_t& model = corrector.model();
  std::fprintf(stderr,
               "[ORIGAMI_NN_DIAG] handle=%d path=%s backend=olc arch=%s dtype=%s "
               "schema=%s columns=%zu trees=%zu top_n=%zu\n",
               handle,
               path.c_str(),
               model.head_string("arch").c_str(),
               model.head_string("dtype").c_str(),
               model.head_string("feature_schema_id").c_str(),
               model.features().size(),
               model.num_trees(),
               model.top_n());
  std::fflush(stderr);
}
#endif

// Weights file the index in @p dir maps (logic_stem, backend) to, relative to @p dir, or "".
std::string find_in_origami_nn_index(const std::string& dir,
                                     const std::string& logic_stem,
                                     const char* backend_str) {
  std::ifstream idx(dir + "/" + kOrigamiNnIndex);
  if (!idx) return {};

  std::string line;
  while (std::getline(idx, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::size_t hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);

    std::istringstream ls(line);
    std::string stem;
    std::string indexed_backend;
    std::string weights_file;
    if (!(ls >> stem >> indexed_backend >> weights_file)) continue;
    if (stem != logic_stem || indexed_backend != backend_str) continue;
    return weights_file;
  }

  return {};
}

model_handle_t load_from_origami_nn_index(const std::string& logic_stem,
                                          backend_id_t backend,
                                          const std::string& hint_dir) {
  const std::string dir = resolve_weights_dir(hint_dir);
  if (dir.empty()) return invalid_handle;

  const char* backend_str = backend_name(backend);
  if (backend_str == nullptr) return invalid_handle;

  const std::string key = dir + '\n' + backend_str + '\n' + logic_stem;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_index_lookup.find(key);
    if (it != g_index_lookup.end()) return it->second;
  }

  // Not under the lock: loading a manifest takes it. Only tilewright loads from the index alone;
  // an OLC model needs its deployment checks (load_olc_model).
  model_handle_t handle = invalid_handle;
#if ORIGAMI_ENABLE_NN
  if (backend == backend_id_t::tilewright_v1) {
    const std::string weights_file = find_in_origami_nn_index(dir, logic_stem, backend_str);
    if (!weights_file.empty()) handle = load_tilewright_manifest(dir + "/" + weights_file);
  }
#endif

  std::lock_guard<std::mutex> lock(g_mutex);
  g_index_lookup[key] = handle;
  return handle;
}

}  // namespace

model_handle_t load_model(const std::string& path) {
#if ORIGAMI_ENABLE_NN
  return load_tilewright_manifest(path);
#else
  (void)path;
  return invalid_handle;
#endif
}

model_handle_t load_model_by_index(const std::string& logic_stem,
                                   backend_id_t backend,
                                   const std::string& hint_dir) {
  return load_from_origami_nn_index(logic_stem, backend, hint_dir);
}

library_models_t load_models_for_logic(const std::string& logic_stem,
                                       const std::string& hint_dir) {
  library_models_t models;
  models.tilewright =
      load_from_origami_nn_index(logic_stem, backend_id_t::tilewright_v1, hint_dir);
  return models;
}

std::string index_weights_path(const std::string& logic_stem,
                               backend_id_t backend,
                               const std::string& hint_dir) {
  const std::string dir = resolve_weights_dir(hint_dir);
  const char* backend_str = backend_name(backend);
  if (dir.empty() || backend_str == nullptr) return {};
  const std::string weights_file = find_in_origami_nn_index(dir, logic_stem, backend_str);
  // Joined as a path so the separator is the platform's (the caller compares and caches by it).
  return weights_file.empty() ? std::string{}
                              : (std::filesystem::path(dir) / weights_file).string();
}

#if ORIGAMI_ENABLE_OLC
model_handle_t load_olc_model(const std::string& path,
                              const olc::deployment_t& target,
                              olc::status_t* status,
                              std::string* detail) {
  return load_olc_model(path, target, olc::build_identity(), status, detail);
}

model_handle_t load_olc_model(const std::string& path,
                              const olc::deployment_t& target,
                              const olc::build_identity_t& identity,
                              olc::status_t* status,
                              std::string* detail) {
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_path_to_handle.find(path);
    if (it != g_path_to_handle.end()) {
      if (status) *status = olc::status_t::ok;
      if (detail) detail->clear();
      return it->second;
    }
  }

  olc::status_t st = olc::status_t::ok;
  std::string why;
  auto corrector = olc::corrector_t::create(path, target, identity, st, why);
  if (status) *status = st;
  if (!corrector) {
    if (detail) *detail = why;
    return invalid_handle;
  }
  if (detail) {
    const olc::ensemble_t& model = corrector->model();
    *detail = "loaded " + std::to_string(model.num_trees()) + " trees, " +
              std::to_string(model.features().size()) + " features, schema " +
              model.head_string("feature_schema_id") + ", trained on " +
              model.head_string("training_data_id") + "; " + why;
  }

  std::lock_guard<std::mutex> lock(g_mutex);
  const auto it = g_path_to_handle.find(path);
  if (it != g_path_to_handle.end()) return it->second;

  const model_handle_t handle = static_cast<model_handle_t>(g_models.size());
  g_models.push_back(nullptr);
  g_path_to_handle[path] = handle;
  g_infos[handle]        = make_olc_info(*corrector);
  print_olc_load_diag(handle, path, *corrector);
  g_olc_models[handle] = std::move(corrector);
  return handle;
}
#endif

void unload_model(model_handle_t handle) {
  if (handle < 0) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  const auto idx = static_cast<std::size_t>(handle);

  for (auto it = g_path_to_handle.begin(); it != g_path_to_handle.end();) {
    if (it->second == handle) {
      it = g_path_to_handle.erase(it);
    } else {
      ++it;
    }
  }
  // Forget lookups that resolved to this handle so the next one reloads. Cached misses stay.
  for (auto it = g_index_lookup.begin(); it != g_index_lookup.end();) {
    if (it->second == handle) {
      it = g_index_lookup.erase(it);
    } else {
      ++it;
    }
  }

  if (idx < g_models.size()) {
    g_models[idx].reset();
  }

  g_infos.erase(handle);
  if (g_default_tilewright == handle) g_default_tilewright = invalid_handle;
#if ORIGAMI_ENABLE_OLC
  g_olc_models.erase(handle);
  if (g_default_olc == handle) g_default_olc = invalid_handle;
#endif
}

std::optional<model_info_t> model_info(model_handle_t handle) {
  if (handle < 0) return std::nullopt;
  std::lock_guard<std::mutex> lock(g_mutex);
  const auto it = g_infos.find(handle);
  if (it == g_infos.end()) return std::nullopt;
  return it->second;
}

void set_default_model(model_handle_t handle) {
  if (handle < 0) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  const auto it = g_infos.find(handle);
  if (it == g_infos.end()) return;
  if (it->second.backend == backend_id_t::tilewright_v1) {
    g_default_tilewright = handle;
  }
#if ORIGAMI_ENABLE_OLC
  if (it->second.backend == backend_id_t::olc_v1) {
    g_default_olc = handle;
  }
#endif
}

model_handle_t default_model(backend_id_t backend) {
  std::lock_guard<std::mutex> lock(g_mutex);
  switch (backend) {
    case backend_id_t::tilewright_v1:
      return g_default_tilewright;
    case backend_id_t::olc_v1:
#if ORIGAMI_ENABLE_OLC
      return g_default_olc;
#else
      return invalid_handle;
#endif
  }
  return invalid_handle;
}

namespace detail {

std::shared_ptr<const twrec::detail::LoadedModel> model_payload(model_handle_t handle) {
  if (handle < 0) return nullptr;
  std::lock_guard<std::mutex> lock(g_mutex);
  const auto idx = static_cast<std::size_t>(handle);
  if (idx >= g_models.size()) return nullptr;
  return g_models[idx];
}

#if ORIGAMI_ENABLE_OLC
std::shared_ptr<const olc::corrector_t> olc_payload(model_handle_t handle) {
  if (handle < 0) return nullptr;
  std::lock_guard<std::mutex> lock(g_mutex);
  const auto it = g_olc_models.find(handle);
  if (it == g_olc_models.end()) return nullptr;
  return it->second;
}
#endif

}  // namespace detail
}  // namespace origami::nn
