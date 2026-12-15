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

#include <cstddef>
#include <cstdint>
#include <string>

namespace origami::nn {

namespace olc {
class rerank_source_t;
}

using model_handle_t = int;

constexpr model_handle_t invalid_handle = -1;

enum class backend_id_t : std::uint8_t {
  tilewright_v1,
  olc_v1,
};

struct feature_layout_t {
  std::string catalog_id;
  std::string feature_names_hash;
  std::uint32_t query_dim       = 0;
  std::uint32_t item_dim        = 0;
  std::uint32_t interaction_dim = 0;
};

struct model_info_t {
  backend_id_t     backend = backend_id_t::tilewright_v1;
  std::string      arch;
  feature_layout_t features;
  std::uint32_t    n_cells  = 0;
  std::uint32_t    n_splits = 0;
};

/// Backend-specific knobs passed through rank_options_t::nn.
struct inference_options_t {
  std::size_t min_scored            = 0;
  int         force_cell            = -1;
  bool        use_smart_k_whitelist = true;
  /// olc: the caller's candidates and kernel fields for analytical_rerank (nn/olc/types.hpp).
  olc::rerank_source_t* rerank_source = nullptr;
};

/// Per-library handles for the ML backends (each may be invalid_handle).
struct library_models_t {
  model_handle_t tilewright = invalid_handle;
  model_handle_t olc        = invalid_handle;

  /// Handle for `backend`, or invalid_handle. Inline so callers need neither the NN sources
  /// nor an exported symbol.
  model_handle_t get(backend_id_t backend) const {
    switch (backend) {
      case backend_id_t::tilewright_v1:
        return tilewright;
      case backend_id_t::olc_v1:
        return olc;
    }
    return invalid_handle;
  }

  bool has(backend_id_t backend) const { return get(backend) >= 0; }
};

}  // namespace origami::nn
