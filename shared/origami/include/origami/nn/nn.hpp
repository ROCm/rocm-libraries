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

#if !ORIGAMI_ENABLE_NN && !ORIGAMI_ENABLE_OLC
#  error "origami::nn requires ORIGAMI_ENABLE_NN=ON or ORIGAMI_ENABLE_OLC=ON"
#endif

#if ORIGAMI_ENABLE_OLC
#include "origami/nn/olc/types.hpp"
#endif
#include "origami/nn/types.hpp"
#include "origami/types.hpp"
#include "origami/origami_export.h"

#include <optional>
#include <string>

namespace origami::nn {

ORIGAMI_EXPORT model_handle_t load_model(const std::string& path);

ORIGAMI_EXPORT model_handle_t load_model_by_index(const std::string& logic_stem,
                                                  backend_id_t backend,
                                                  const std::string& hint_dir = "");

ORIGAMI_EXPORT library_models_t load_models_for_logic(const std::string& logic_stem,
                                                      const std::string& hint_dir = "");

/// True when rank_configs would use ML for a call that requests `requested`. Only
/// `inference_mode_t::from_env` consults ORIGAMI_INFERENCE_MODE; an explicit mode is returned as
/// is. Callers use it to defer loading weights until a call can actually use them. The default
/// is `from_env`, which is what a default-constructed rank_options_t asks for.
ORIGAMI_EXPORT bool nn_inference_requested(inference_mode_t requested = inference_mode_t::from_env);

/// True when ORIGAMI_NN_DIAG is set to anything other than "" or "0". Read once per process.
/// Gates every NN diagnostic line (model loads, architecture declines, the [TW_PICK] line),
/// here and in hipBLASLt, so they agree on what counts as on.
ORIGAMI_EXPORT bool diagnostics_enabled();

/// Path of the weights origami_nn_index maps (logic_stem, backend) to, or "" if none.
ORIGAMI_EXPORT std::string index_weights_path(const std::string& logic_stem,
                                              backend_id_t backend,
                                              const std::string& hint_dir = "");

#if ORIGAMI_ENABLE_OLC
/**
 * @brief Load an OLC model (ORIOLC .orr) for the library it serves.
 *
 * An OLC model is checked against this build and against @p target (arch, dtype class, the
 * kernel library's manifest; nn/olc/load_validate.hpp), so load_model_by_index cannot load
 * one. Cached by path; a cached path skips the checks. @p status and @p detail report a load.
 */
ORIGAMI_EXPORT model_handle_t load_olc_model(const std::string&       path,
                                             const olc::deployment_t& target,
                                             olc::status_t*           status = nullptr,
                                             std::string*             detail = nullptr);

/// Same, against @p identity instead of this build's (tests, tools).
ORIGAMI_EXPORT model_handle_t load_olc_model(const std::string&           path,
                                             const olc::deployment_t&     target,
                                             const olc::build_identity_t& identity,
                                             olc::status_t*               status = nullptr,
                                             std::string*                 detail = nullptr);
#endif

ORIGAMI_EXPORT void unload_model(model_handle_t handle);

/// Copy of the registered info for `handle`, or nullopt if it is not loaded. Returned by value so
/// it stays valid if the handle is unloaded afterwards, on this thread or another.
ORIGAMI_EXPORT std::optional<model_info_t> model_info(model_handle_t handle);

ORIGAMI_EXPORT void set_default_model(model_handle_t handle);

ORIGAMI_EXPORT model_handle_t default_model(backend_id_t backend);

}  // namespace origami::nn
