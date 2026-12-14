// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "origami/hardware.hpp"
#include "origami/nn/olc/types.hpp"
#include "origami/origami_export.h"
#include "origami/types.hpp"

// Feature extractor of OLC: feature schema v5.1 (c6-5.1), one row of float64 columns
// per (problem, candidate) from Origami's own intermediates, the candidate's config and the
// caller's kernel fields (olc::kernel_fields_t).
namespace origami::nn::features::gemm_olc {

constexpr std::size_t num_columns = 163;

constexpr const char* catalog_id         = "gemm_olc";
constexpr const char* schema_id          = "origami-olc-c6@5.1";
constexpr const char* feature_names_hash =
    "sha256:6806e39b1dd4d533f408a9296d214183831b3318686b3c48f6e6131864d43b33";

/// Schema v5 (c6-5, "origami-olc-gfx950-c6@5"): the first 159 columns of v5.1, under the same
/// names. A model stamped with it reads only those columns, so a build of v5.1 accepts it too.
constexpr std::size_t v5_num_columns        = 159;
constexpr const char* v5_feature_names_hash =
    "sha256:c2eb5fa5276cb5926ce9c8d7a76e8ab12e0b5a165bb446ec668ff7436653f0f3";

/// The compiled feature schema (c6-5.1, 163 columns: c6-5 plus the problem's K alignment,
/// p_k_mod2 = K mod 2 and p_k_mod4 = K mod 4, and the kernel's multicast cluster, g1_cluster_m and
/// g1_cluster_n = config_t::cluster_dim.m / .n, at least 1).
ORIGAMI_EXPORT const olc::feature_schema_t& schema();

/// Every column the extractor computes, in schema order.
ORIGAMI_EXPORT const std::vector<std::string>& slot_names();

/// Index of @p name in slot_names(), or -1 if the extractor does not compute it.
ORIGAMI_EXPORT int slot_index(const std::string& name);

/**
 * @brief Compute every schema feature for one candidate.
 *
 * @param out slot_names().size() doubles (NaN where a definition yields NaN).
 * @param available optional slot_names().size() flags; 0 marks a feature whose input
 *        kernel field the caller did not provide (its value is NaN and must not be used).
 * @return false if the candidate is unusable (Origami rejected it); @p why says why.
 */
ORIGAMI_EXPORT bool extract(const problem_t&          problem,
                            const hardware_t&         hardware,
                            const olc::candidate_t& candidate,
                            double*                   out,
                            std::string*              why       = nullptr,
                            std::uint8_t*             available = nullptr);

}  // namespace origami::nn::features::gemm_olc
