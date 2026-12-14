// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#if ORIGAMI_ENABLE_OLC
#include "origami/nn/olc/loaded_model.hpp"
#endif
#include "origami/nn/twrec/loaded_model.hpp"
#include "origami/nn/types.hpp"

#include <memory>

namespace origami::nn::detail {

/// Returns a shared reference so an in-flight rank call keeps the model alive even if
/// unload_model runs concurrently. Null when the handle is invalid or unloaded.
std::shared_ptr<const twrec::detail::LoadedModel> model_payload(model_handle_t handle);

#if ORIGAMI_ENABLE_OLC
/// The OLC model of @p handle, kept alive the same way. Null when the handle is invalid,
/// unloaded or another backend's.
std::shared_ptr<const olc::corrector_t> olc_payload(model_handle_t handle);
#endif

}  // namespace origami::nn::detail
