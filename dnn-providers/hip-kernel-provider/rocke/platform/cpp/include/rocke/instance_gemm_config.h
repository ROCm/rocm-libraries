/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gemm_config.h -- the selector's config strings
 * (dispatch/gemm/selector.parse_config) as universal GEMM tile + trait specs,
 * for C++ callers that build a dispatcher body by its config string.
 */
#ifndef ROCKE_INSTANCE_GEMM_CONFIG_H
#define ROCKE_INSTANCE_GEMM_CONFIG_H

#include "rocke/instance_gemm_universal.h"

#ifdef __cplusplus

#include <string>

namespace rocke
{

/* dispatch/gemm/selector.parse_config(cfg) into a tile + trait (over the
 * TraitSpec defaults); false with the reason (unknown or Python-engine-only
 * trait fields included). */
bool parse_universal_config(const std::string& cfg,
                            rocke_gemm_tile_spec_t* tile,
                            rocke_gemm_trait_spec_t* trait,
                            std::string* why);

} // namespace rocke

#endif /* __cplusplus */

#endif /* ROCKE_INSTANCE_GEMM_CONFIG_H */
