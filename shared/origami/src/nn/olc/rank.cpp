// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "origami/nn/olc/rank.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "origami/nn/features/gemm_olc.hpp"
#include "origami/origami.hpp"

namespace origami::nn::olc {

namespace features = nn::features::gemm_olc;

// Developer tooling (README, "Origami Learned Correction"): the training-data capture, off unless
// ORIGAMI_OLC_DUMP_FEATURES names a file.
namespace {
std::FILE* dump_file() {
  static std::FILE* f = [] {
    const char* path = std::getenv("ORIGAMI_OLC_DUMP_FEATURES");
    return (path && *path) ? std::fopen(path, "a") : nullptr;
  }();
  return f;
}
std::mutex& dump_mutex() {
  static std::mutex m;
  return m;
}

bool feature_dump_enabled() { return dump_file() != nullptr; }

// Appends rows the caller has finished ("C" rows).
void feature_dump_write(const std::string& text) {
  std::FILE* f = dump_file();
  if (!f) return;
  std::lock_guard<std::mutex> lock(dump_mutex());
  std::fputs(text.c_str(), f);
  std::fflush(f);
}

// Appends one re-rank's "F" rows; the process's first call writes the "H" header before them.
// The header decision is made under the dump mutex.
void dump_feature_rows(const std::string& rows) {
  std::FILE* f = dump_file();
  if (!f) return;
  std::lock_guard<std::mutex> lock(dump_mutex());
  static bool header_written = false;
  if (!header_written) {
    header_written = true;
    std::string header =
        "H\tM\tN\tK\tbatch\ttransA\ttransB\tnum_cus\tcand\tconfig_index\torigami_latency";
    for (const auto& name : features::slot_names()) header += "\t" + name;
    header += "\n";
    std::fputs(header.c_str(), f);
  }
  std::fputs(rows.c_str(), f);
  std::fflush(f);
}
}  // namespace

status_t corrector_t::check_problem(const problem_t&  problem,
                                  const hardware_t& hardware,
                                  std::string*      detail) const {
  // The model's dtype class: bf16 = A and B BFloat16; tf32 = A/B/C/D Float with XFloat32
  // math (strict f32 is a different problem and never uses a tf32 model); fp8 = F8BS, A and B
  // Float8 into Float8 math with BFloat16 C and D and no MX blocks; fp16 = A and B Half
  // (experimental); mxfp4 = A and B Float4 with MX blocks of 32 (experimental). Any other class
  // is refused.
  const char* not_in_class = nullptr;
  switch (dtype_class_) {
    case dtype_class_t::bf16:
      if (!(problem.a_dtype == data_type_t::BFloat16 && problem.b_dtype == data_type_t::BFloat16))
        not_in_class = "problem is not bf16";
      break;
    case dtype_class_t::tf32:
      if (!(problem.a_dtype == data_type_t::Float && problem.b_dtype == data_type_t::Float &&
            problem.c_dtype == data_type_t::Float && problem.d_dtype == data_type_t::Float &&
            problem.mi_dtype == data_type_t::XFloat32))
        not_in_class = "problem is not tf32 (A/B/C/D f32 with xf32 math)";
      break;
    case dtype_class_t::fp8:
      if (!(problem.a_dtype == data_type_t::Float8 && problem.b_dtype == data_type_t::Float8 &&
            problem.c_dtype == data_type_t::BFloat16 && problem.d_dtype == data_type_t::BFloat16 &&
            problem.mi_dtype == data_type_t::Float8 && problem.a_mx_block_size == 0 &&
            problem.b_mx_block_size == 0))
        not_in_class =
            "problem is not fp8 (F8BS: A/B Float8 with Float8 math, C/D BFloat16, no MX)";
      break;
    case dtype_class_t::fp16:
      if (!(problem.a_dtype == data_type_t::Half && problem.b_dtype == data_type_t::Half))
        not_in_class = "problem is not fp16";
      break;
    case dtype_class_t::mxfp4:
      if (!(problem.a_dtype == data_type_t::Float4 && problem.b_dtype == data_type_t::Float4 &&
            problem.a_mx_block_size == 32 && problem.b_mx_block_size == 32))
        not_in_class = "problem is not mxfp4 (A/B Float4 with MX blocks of 32)";
      break;
    case dtype_class_t::unknown:
      not_in_class = "unknown dtype class";
      break;
  }
  if (not_in_class) {
    if (detail) *detail = not_in_class;
    return status_t::out_of_range;
  }
  if (!d_dtypes_.empty() &&
      std::find(d_dtypes_.begin(), d_dtypes_.end(), problem.d_dtype) == d_dtypes_.end()) {
    if (detail) *detail = "d dtype not trained";
    return status_t::out_of_range;
  }
  // The loader admits exactly M, N, K and batch. A CU budget is not a training range: the
  // features carry it (f_cu_util, sk_*).
  const double dims[] = {static_cast<double>(problem.size.m), static_cast<double>(problem.size.n),
                         static_cast<double>(problem.size.k), static_cast<double>(problem.batch)};
  for (const auto& rc : range_checks_) {
    const auto&  rg = *rc.range;
    const double v  = dims[rc.dim];
    if (v < rg.min || v > rg.max) {
      if (detail) {
        std::ostringstream os;
        os << rg.name << "=" << v << " outside [" << rg.min << ", " << rg.max << "]";
        *detail = os.str();
      }
      return status_t::out_of_range;
    }
  }
  return status_t::ok;
}

bool corrector_t::model_features(const problem_t& problem, const hardware_t& hardware,
                               const candidate_t& candidate, double* row, std::string* why) const {
  thread_local std::vector<double>       all;
  thread_local std::vector<std::uint8_t> available;
  all.resize(features::num_columns);
  available.resize(all.size());
  if (!features::extract(problem, hardware, candidate, all.data(), why, available.data()))
    return false;
  for (std::size_t j = 0; j < slot_.size(); ++j) {
    if (!available[slot_[j]]) {
      if (why) *why = "caller did not provide the kernel field behind " + model_->features()[j].name;
      return false;
    }
    row[j] = all[slot_[j]];
  }
  return true;
}

olc_result_t corrector_t::rank(const problem_t& problem, const hardware_t& hardware,
                               const candidate_t* candidates, std::size_t num_candidates) const {
  olc_result_t res;
  const std::size_t n = std::min(num_candidates, model_->top_n());
  if (n < 2) {
    res.order.resize(num_candidates);
    std::iota(res.order.begin(), res.order.end(), std::size_t{0});
    res.status = status_t::too_few_candidates;
    return res;
  }
  res.status = check_problem(problem, hardware, &res.detail);
  if (res.status != status_t::ok) {
    res.order.resize(num_candidates);
    std::iota(res.order.begin(), res.order.end(), std::size_t{0});
    return res;
  }
  rank_checked(problem, hardware, candidates, num_candidates, true, res);
  return res;
}

void corrector_t::rank_checked(const problem_t& problem, const hardware_t& hardware,
                             const candidate_t* candidates, std::size_t num_candidates,
                             bool corrected, olc_result_t& res) const {
  res.status = status_t::ok;
  res.detail.clear();
  res.yhat.clear();
  res.corrected.clear();
  res.order.resize(num_candidates);
  std::iota(res.order.begin(), res.order.end(), std::size_t{0});
  const std::size_t n = std::min(num_candidates, model_->top_n());
  if (n < 2) {
    res.status = status_t::too_few_candidates;
    return;
  }

  const std::size_t                      nf = slot_.size();
  thread_local std::vector<double>       rows;
  thread_local std::vector<double>       all;
  thread_local std::vector<std::uint8_t> available;
  rows.resize(n * nf);
  all.resize(features::num_columns);
  available.resize(features::num_columns);
  for (std::size_t i = 0; i < n; ++i) {
    const candidate_t& c   = candidates[i];
    double*            row = rows.data() + i * nf;
    std::string        why;
    if (c.config == nullptr || !(c.origami_latency > 0.0) ||
        c.origami_latency >= std::numeric_limits<double>::max()) {
      res.status = status_t::missing_feature;
      res.detail = "candidate " + std::to_string(i) + " has no Origami latency";
      return;
    }
    // model_features and prepare() in one pass over the model's columns.
    if (!features::extract(problem, hardware, c, all.data(), &why, available.data())) {
      res.status = status_t::missing_feature;
      res.detail = "candidate " + std::to_string(i) + ": " + why;
      return;
    }
    for (std::size_t j = 0; j < nf; ++j) {
      const std::size_t s = slot_[j];
      if (!available[s]) {
        res.status = status_t::missing_feature;
        res.detail = "candidate " + std::to_string(i) +
                     ": caller did not provide the kernel field behind " +
                     model_->features()[j].name;
        return;
      }
      row[j] = std::isfinite(all[s]) ? all[s] : 0.0;
    }
  }
  if (feature_dump_enabled()) {
    std::string text;
    char buf[64];
    for (std::size_t i = 0; i < n; ++i) {
      const candidate_t& c = candidates[i];
      features::extract(problem, hardware, c, all.data(), nullptr, available.data());
      text += "F\t" + std::to_string(problem.size.m) + "\t" + std::to_string(problem.size.n) + "\t" +
              std::to_string(problem.size.k) + "\t" + std::to_string(problem.batch) + "\t" +
              (problem.a_transpose == transpose_t::T ? "T" : "N") + "\t" +
              (problem.b_transpose == transpose_t::T ? "T" : "N") + "\t" +
              std::to_string(problem.num_cus) + "\t" + std::to_string(i) + "\t" +
              std::to_string(c.config->index);
      std::snprintf(buf, sizeof(buf), "\t%.17g", c.origami_latency);
      text += buf;
      for (std::size_t s = 0; s < features::num_columns; ++s) {
        if (!available[s]) {
          text += "\tNA";
          continue;
        }
        std::snprintf(buf, sizeof(buf), "\t%.17g", all[s]);
        text += buf;
      }
      text += "\n";
    }
    dump_feature_rows(text);
  }
  res.yhat.resize(n);
  model_->evaluate_batch(rows.data(), n, res.yhat.data());
  if (corrected) {
    res.corrected.resize(n);
    for (std::size_t i = 0; i < n; ++i)
      res.corrected[i] = candidates[i].origami_latency * std::exp(res.yhat[i]);
  }
  // Same key and rounding as training's argmin(log(cycles) + yhat); this orders exactly like
  // origami_latency * exp(yhat) without overflow.
  thread_local std::vector<double> key;
  key.resize(n);
  for (std::size_t i = 0; i < n; ++i) key[i] = std::log(candidates[i].origami_latency) + res.yhat[i];
  std::stable_sort(res.order.begin(), res.order.begin() + static_cast<std::ptrdiff_t>(n),
                   [&](std::size_t a, std::size_t b) { return key[a] < key[b]; });
}

bool rerank_configs(const corrector_t&                  corrector,
                    const problem_t&                  problem,
                    const hardware_t&                 hardware,
                    std::vector<prediction_result_t>& results,
                    rerank_source_t*                  source) {
  static const std::vector<std::size_t> kNoOrder;
  std::string                           detail;
  const status_t problem_status = corrector.check_problem(problem, hardware, &detail);
  if (problem_status != status_t::ok) {
    if (source) source->outcome(problem_status, detail, kNoOrder);
    return false;
  }

  // The first top_n results the caller accepts, in analytical order.
  thread_local std::vector<candidate_t> candidates;
  thread_local std::vector<std::size_t> positions;
  candidates.clear();
  positions.clear();
  const std::size_t top_n = corrector.model().top_n();
  for (std::size_t i = 0; i < results.size() && candidates.size() < top_n; ++i) {
    candidate_t c;
    c.config          = &results[i].config;
    c.origami_latency = results[i].latency;
    if (source && !source->candidate(results[i].config, c.fields)) continue;
    candidates.push_back(c);
    positions.push_back(i);
  }
  // check_problem passed above.
  thread_local olc_result_t res;
  corrector.rank_checked(problem, hardware, candidates.data(), candidates.size(), false, res);
  if (res.status != status_t::ok) {
    if (source) source->outcome(res.status, res.detail, kNoOrder);
    return false;
  }

  // The capture's "C" rows: what the caller calls each candidate of the "F" rows above. Before
  // the results move: a candidate points at its result.
  if (source && feature_dump_enabled()) {
    std::string text;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      const std::string label = source->label(*candidates[i].config);
      if (label.empty()) continue;
      text += "C\t" + std::to_string(problem.size.m) + "\t" + std::to_string(problem.size.n) +
              "\t" + std::to_string(problem.size.k) + "\t" + std::to_string(problem.batch) + "\t" +
              std::to_string(i) + "\t" + label + "\n";
    }
    feature_dump_write(text);
  }

  // Candidates to the front in the model's order; the results between them shift back.
  thread_local std::vector<prediction_result_t> ranked;
  ranked.clear();
  for (const std::size_t k : res.order) ranked.push_back(results[positions[k]]);
  std::size_t write = positions.back();
  for (std::size_t read = positions.back() + 1, k = positions.size(); read-- > 0;) {
    if (k > 0 && positions[k - 1] == read) {
      --k;
      continue;
    }
    results[write--] = results[read];
  }
  std::copy(ranked.begin(), ranked.end(), results.begin());
  if (source) source->outcome(status_t::ok, res.detail, res.order);
  return true;
}

}  // namespace origami::nn::olc
