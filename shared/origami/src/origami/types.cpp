// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "origami/types.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace origami {

runtime_options::runtime_options() { update_from_env(); }

runtime_options::runtime_options(bool debug, bool heuristics, double variance)
    : debug_enabled(debug), heuristics_enabled(heuristics), heuristics_variance(variance) {}

bool runtime_options::read_debug_from_env() {
  const char* env = std::getenv("ANALYTICAL_GEMM_DEBUG");
  return env && std::string(env) == "1";
}

bool runtime_options::read_heuristics_from_env() {
  const char* env = std::getenv("ANALYTICAL_GEMM_HEURISTICS");
  return !(env && std::string(env) == "0");
}

double runtime_options::read_heuristics_variance_from_env() {
  constexpr double default_variance = 0.0;  // Disabled by default

  if (const char* env = std::getenv("ANALYTICAL_GEMM_HEURISTICS_VARIANCE")) {
    try {
      double val = std::stod(env);
      if (std::isfinite(val) && val >= 0.0) { return val; }
    } catch (...) {
      // fall through to default
    }
  }
  return default_variance;
}

dim3_t runtime_options::read_gemm_pick_from_env() {
  if (const char* env = std::getenv("ANALYTICAL_GEMM_PICK")) {
    size_t m = 0, n = 0, k = 0;
    if (std::sscanf(env, "%zux%zux%zu", &m, &n, &k) == 3) { return {m, n, k}; }
  }
  return {0, 0, 0};
}

namespace {

// Non-negative decimal integer from an environment variable; false if unset or malformed.
bool env_size(const char* name, std::size_t& out) {
  const char* env = std::getenv(name);
  if (env == nullptr || *env == '\0') return false;
  char* end         = nullptr;
  const long long v = std::strtoll(env, &end, 10);
  if (end == env || *end != '\0' || v < 0) return false;
  out = static_cast<std::size_t>(v);
  return true;
}

// Finite floating-point number from an environment variable; false if unset or malformed.
bool env_double(const char* name, double& out) {
  const char* env = std::getenv(name);
  if (env == nullptr || *env == '\0') return false;
  char* end      = nullptr;
  const double v = std::strtod(env, &end);
  if (end == env || *end != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

}  // namespace

bool runtime_options::read_leveled_estimation_from_env() {
  const char* env = std::getenv("ORIGAMI_LEVELED_ESTIMATION");
  return env != nullptr && std::strtol(env, nullptr, 10) != 0;
}

leveled_params_t runtime_options::read_leveled_params_from_env() {
  leveled_params_t p;
  std::size_t s = 0;
  double d      = 0.0;
  if (env_size("ORIGAMI_LEVELED_MAX_EVAL", s)) p.max_eval = s;
  if (env_size("ORIGAMI_LEVELED_MAX_EVAL_SPLITK", s)) p.max_eval_split_k = s;
  if (env_size("ORIGAMI_LEVELED_MIN_EVAL", s)) p.min_eval = s;
  if (env_size("ORIGAMI_LEVELED_TOP_K", s) && s >= 1) p.top_k = s;
  if (env_double("ORIGAMI_LEVELED_MAX_EVAL_FRACTION", d) && d > 0.0 && d <= 1.0) p.max_eval_fraction = d;
  if (env_double("ORIGAMI_LEVELED_STOP_MARGIN", d) && d > 0.0) p.stop_margin = d;
  // The cap can never be below the configs that are always scored.
  if (p.max_eval < p.min_eval) p.max_eval = p.min_eval;
  if (p.max_eval_split_k < p.min_eval) p.max_eval_split_k = p.min_eval;
  return p;
}

void runtime_options::update_from_env() {
  debug_enabled       = read_debug_from_env();
  heuristics_enabled  = read_heuristics_from_env();
  heuristics_variance = read_heuristics_variance_from_env();
  gemm_pick           = read_gemm_pick_from_env();
  leveled_enabled     = read_leveled_estimation_from_env();
  leveled_params      = read_leveled_params_from_env();
}

std::string datatype_to_string(data_type_t type) {
  switch (type) {
    case data_type_t::Float: return "Float";
    case data_type_t::Double: return "Double";
    case data_type_t::ComplexFloat: return "ComplexFloat";
    case data_type_t::ComplexDouble: return "ComplexDouble";
    case data_type_t::Half: return "Half";
    case data_type_t::Int8x4: return "Int8x4";
    case data_type_t::Int32: return "Int32";
    case data_type_t::BFloat16: return "BFloat16";
    case data_type_t::Int8: return "Int8";
    case data_type_t::Int4: return "Int4";
    case data_type_t::Int64: return "Int64";
    case data_type_t::XFloat32: return "XFloat32";
    case data_type_t::Float8_fnuz: return "Float8_fnuz";
    case data_type_t::BFloat8_fnuz: return "BFloat8_fnuz";
    case data_type_t::Float8BFloat8_fnuz: return "Float8BFloat8_fnuz";
    case data_type_t::BFloat8Float8_fnuz: return "BFloat8Float8_fnuz";
    case data_type_t::Float8: return "Float8";
    case data_type_t::BFloat8: return "BFloat8";
    case data_type_t::Float8BFloat8: return "Float8BFloat8";
    case data_type_t::BFloat8Float8: return "BFloat8Float8";
    case data_type_t::Float6: return "Float6";
    case data_type_t::BFloat6: return "BFloat6";
    case data_type_t::Float4: return "Float4";
    default: return "Invalid";
  }
}

std::string hybrid_mode_to_string(hybrid_mode_t mode) {
  switch (mode) {
    case hybrid_mode_t::static_: return "static";
    case hybrid_mode_t::dynamic: return "dynamic";
    case hybrid_mode_t::none: return "none";
    default: return "Invalid";
  }
}

data_type_t string_to_datatype(std::string s) {
  if (s == "f32") return data_type_t::Float;
  if (s == "c32") return data_type_t::ComplexFloat;
  if (s == "c64") return data_type_t::ComplexDouble;
  if (s == "f64") return data_type_t::Double;
  if (s == "f16") return data_type_t::Half;
  if (s == "i32") return data_type_t::Int32;
  if (s == "bf16") return data_type_t::BFloat16;
  if (s == "i8") return data_type_t::Int8;
  if (s == "i4") return data_type_t::Int4;
  if (s == "xf32") return data_type_t::XFloat32;
  if (s == "f8") return data_type_t::Float8;
  if (s == "bf8") return data_type_t::BFloat8;
  if (s == "f6") return data_type_t::Float6;
  if (s == "bf6") return data_type_t::BFloat6;
  if (s == "f4") return data_type_t::Float4;
  return data_type_t::None;
}

}  // namespace origami
