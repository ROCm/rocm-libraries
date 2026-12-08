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

#if !ORIGAMI_ENABLE_NN
#  error "origami::nn requires ORIGAMI_ENABLE_NN=ON"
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

ORIGAMI_EXPORT void unload_model(model_handle_t handle);

/// Copy of the registered info for `handle`, or nullopt if it is not loaded. Returned by value so
/// it stays valid if the handle is unloaded afterwards, on this thread or another.
ORIGAMI_EXPORT std::optional<model_info_t> model_info(model_handle_t handle);

ORIGAMI_EXPORT void set_default_model(model_handle_t handle);

ORIGAMI_EXPORT model_handle_t default_model(backend_id_t backend);

}  // namespace origami::nn
