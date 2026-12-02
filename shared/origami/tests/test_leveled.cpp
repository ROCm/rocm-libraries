// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include "common.hpp"
#include "origami/logger.hpp"

// Tests for the leveled estimation cascade that rank_configs() uses when
// ORIGAMI_LEVELED_ESTIMATION is set.

namespace {

constexpr double kRejected = std::numeric_limits<double>::max();

// Cascade tunables: the defaults of leveled_params_t.
const origami::leveled_params_t kDefaults;
const size_t kMaxEval       = kDefaults.max_eval;
const size_t kMaxEvalSplitK = kDefaults.max_eval_split_k;  // split-K-prone shapes
const double kMaxEvalFraction  = kDefaults.max_eval_fraction;
// Adaptive full level: at least this many configs are scored with the full model (up to the
// completion of a proxy-cost tie group), at most the keep cap (plus a tie group).
const size_t kMinEval = kDefaults.min_eval;

// Sets the leveled tuning parameters for the scope and restores the prior values on exit.
struct LeveledParamsGuard {
  explicit LeveledParamsGuard(const origami::leveled_params_t& p)
      : prev_(origami::runtime_options::get().leveled_params) {
    origami::runtime_options::get().leveled_params = p;
  }
  ~LeveledParamsGuard() { origami::runtime_options::get().leveled_params = prev_; }
  origami::leveled_params_t prev_;
};

// Sets the leveled-estimation option for the scope and restores the prior value on exit.
struct LeveledGuard {
  explicit LeveledGuard(bool enabled) : prev_(origami::runtime_options::get().leveled_enabled) {
    origami::runtime_options::get().leveled_enabled = enabled;
  }
  ~LeveledGuard() { origami::runtime_options::get().leveled_enabled = prev_; }
  bool prev_;
};

std::vector<origami::prediction_result_t> rank(const origami::problem_t& problem,
                                               const origami::hardware_t& hardware,
                                               const std::vector<origami::config_t>& configs,
                                               bool leveled) {
  LeveledGuard guard(leveled);
  return origami::rank_configs(problem, hardware, configs);
}

// A sweep large enough that the keep fraction, not the floor, sets the prune size.
std::vector<origami::config_t> sweep_configs() {
  std::vector<origami::config_t> configs;
  for (size_t mt_m : {16, 32, 64, 96, 128, 192, 256})
    for (size_t mt_n : {16, 32, 64, 96, 128, 192, 256})
      for (size_t mt_k : {32, 64, 128, 256})
        for (int occupancy : {1, 2})
          for (int wgm : {1, 8}) {
            configs.push_back(make_config(mt_m, mt_n, mt_k, 16, 16, 16, false, wgm, occupancy));
            configs.push_back(make_config(mt_m, mt_n, mt_k, 32, 32, 8, false, wgm, occupancy));
          }
  for (size_t i = 0; i < configs.size(); ++i) configs[i].index = i;
  return configs;
}

std::vector<origami::config_t> sample_configs() {
  std::vector<origami::config_t> configs;
  configs.push_back(make_config(256, 256, 32, 32, 32, 8, false, 1, 6, 0, 0));
  configs.push_back(make_config(128, 128, 64, 32, 32, 8, false, 1, 6, 0, 0));
  configs.push_back(make_config(64, 64, 64, 32, 32, 8, false, 1, 6, 0, 0));
  return configs;
}

// Number of configs the single-pass ranking does not reject.
size_t count_accepted(const origami::problem_t& problem,
                      const origami::hardware_t& hardware,
                      const std::vector<origami::config_t>& configs) {
  return std::count_if(configs.begin(), configs.end(), [&](const origami::config_t& config) {
    return origami::gemm::check_lds_capacity(
               hardware, config.mt, problem.a_dtype, problem.b_dtype) &&
           origami::gemm::compute_total_latency(problem, hardware, config) != kRejected;
  });
}

size_t expected_keep(size_t accepted, bool split_k_prone = false) {
  return std::max(split_k_prone ? kMaxEvalSplitK : kMaxEval,
                  static_cast<size_t>(static_cast<double>(accepted) * kMaxEvalFraction));
}

void require_same_ranking(const std::vector<origami::prediction_result_t>& a,
                          const std::vector<origami::prediction_result_t>& b) {
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    REQUIRE(a[i].config == b[i].config);
    REQUIRE(a[i].config.index == b[i].config.index);
    REQUIRE(a[i].latency == b[i].latency);
  }
}

// Number of leading leveled results scored with the full model. The configs pruned by
// the proxy follow them with the rejected latency.
size_t count_scored(const std::vector<origami::prediction_result_t>& leveled) {
  auto is_rejected = [](const origami::prediction_result_t& r) { return r.latency == kRejected; };
  return std::find_if(leveled.begin(), leveled.end(), is_rejected) - leveled.begin();
}

// The leveled ranking holds the same configs as the single pass. The scored survivors
// come first, in ascending latency, each with the single-pass latency. The pruned configs
// follow, all with the rejected latency.
void require_leveled_ranking(const std::vector<origami::prediction_result_t>& leveled,
                             const std::vector<origami::prediction_result_t>& flat) {
  REQUIRE(leveled.size() == flat.size());

  std::vector<size_t> leveled_indices, flat_indices;
  for (const auto& r : leveled) leveled_indices.push_back(r.config.index);
  for (const auto& r : flat) flat_indices.push_back(r.config.index);
  std::sort(leveled_indices.begin(), leveled_indices.end());
  std::sort(flat_indices.begin(), flat_indices.end());
  REQUIRE(leveled_indices == flat_indices);

  const size_t scored = count_scored(leveled);
  REQUIRE(scored > 0);
  for (size_t i = 0; i < scored; ++i) {
    auto it = std::find_if(flat.begin(), flat.end(), [&](const origami::prediction_result_t& f) {
      return f.config.index == leveled[i].config.index;
    });
    REQUIRE(it != flat.end());
    REQUIRE(it->latency == leveled[i].latency);
    if (i > 0) REQUIRE(leveled[i - 1].latency <= leveled[i].latency);
  }
  for (size_t i = scored; i < leveled.size(); ++i) REQUIRE(leveled[i].latency == kRejected);
}

// The proxy sees only MT, MI, occupancy, the Tensile wave group, LocalSplitU and PGR, and the
// data types, so configs that share them have the same proxy cost. The test configs carry no
// Tensile params, so those are the defaults for all. The cut must keep or prune each such
// group as a whole.
void require_whole_proxy_groups(const std::vector<origami::prediction_result_t>& leveled) {
  const size_t scored = count_scored(leveled);
  auto same_group     = [](const origami::config_t& a, const origami::config_t& b) {
    return a.mt == b.mt && a.mi == b.mi && a.occupancy == b.occupancy;
  };
  for (size_t i = 0; i < scored; ++i)
    for (size_t j = scored; j < leveled.size(); ++j)
      REQUIRE_FALSE(same_group(leveled[i].config, leveled[j].config));
}

std::vector<size_t> scored_indices(const std::vector<origami::prediction_result_t>& leveled) {
  std::vector<size_t> indices;
  for (size_t i = 0; i < count_scored(leveled); ++i) indices.push_back(leveled[i].config.index);
  std::sort(indices.begin(), indices.end());
  return indices;
}

}  // namespace

TEST_CASE("Leveled: ORIGAMI_LEVELED_ESTIMATION parsing", "[origami][leveled]") {
  portable_unsetenv("ORIGAMI_LEVELED_ESTIMATION");
  REQUIRE_FALSE(origami::runtime_options::read_leveled_estimation_from_env());
  portable_setenv("ORIGAMI_LEVELED_ESTIMATION", "1", 1);
  REQUIRE(origami::runtime_options::read_leveled_estimation_from_env());
  portable_setenv("ORIGAMI_LEVELED_ESTIMATION", "0", 1);
  REQUIRE_FALSE(origami::runtime_options::read_leveled_estimation_from_env());
  // Decimal: a leading zero does not switch to octal.
  portable_setenv("ORIGAMI_LEVELED_ESTIMATION", "08", 1);
  REQUIRE(origami::runtime_options::read_leveled_estimation_from_env());
  portable_setenv("ORIGAMI_LEVELED_ESTIMATION", "00", 1);
  REQUIRE_FALSE(origami::runtime_options::read_leveled_estimation_from_env());
  portable_setenv("ORIGAMI_LEVELED_ESTIMATION", "on", 1);
  REQUIRE_FALSE(origami::runtime_options::read_leveled_estimation_from_env());
  portable_unsetenv("ORIGAMI_LEVELED_ESTIMATION");

  const bool prev = origami::runtime_options::get().leveled_enabled;
  origami::runtime_options::get().update_from_env();
  REQUIRE_FALSE(origami::runtime_options::get().leveled_enabled);
  origami::runtime_options::get().leveled_enabled = prev;

  // The explicit-value constructor leaves the cascade off.
  origami::runtime_options explicit_options(false, true, 0.0);
  REQUIRE_FALSE(explicit_options.leveled_enabled);
}

TEST_CASE("Leveled: tuning parameters from the environment", "[origami][leveled]") {
  const char* names[] = {"ORIGAMI_LEVELED_MAX_EVAL",       "ORIGAMI_LEVELED_MAX_EVAL_FRACTION",
                         "ORIGAMI_LEVELED_MAX_EVAL_SPLITK", "ORIGAMI_LEVELED_MIN_EVAL",
                         "ORIGAMI_LEVELED_TOP_K",
                         "ORIGAMI_LEVELED_STOP_MARGIN"};
  auto clear = [&]() { for (const char* n : names) portable_unsetenv(n); };
  clear();

  // Unset: the defaults.
  auto p = origami::runtime_options::read_leveled_params_from_env();
  REQUIRE(p.max_eval == kDefaults.max_eval);
  REQUIRE(p.max_eval_split_k == kDefaults.max_eval_split_k);
  REQUIRE(p.max_eval_fraction == kDefaults.max_eval_fraction);
  REQUIRE(p.min_eval == kDefaults.min_eval);
  REQUIRE(p.top_k == kDefaults.top_k);
  REQUIRE(p.stop_margin == kDefaults.stop_margin);

  // Valid values.
  portable_setenv("ORIGAMI_LEVELED_MAX_EVAL", "40", 1);
  portable_setenv("ORIGAMI_LEVELED_MAX_EVAL_SPLITK", "80", 1);
  portable_setenv("ORIGAMI_LEVELED_MAX_EVAL_FRACTION", "0.1", 1);
  portable_setenv("ORIGAMI_LEVELED_MIN_EVAL", "4", 1);
  portable_setenv("ORIGAMI_LEVELED_TOP_K", "3", 1);
  portable_setenv("ORIGAMI_LEVELED_STOP_MARGIN", "0.75", 1);
  p = origami::runtime_options::read_leveled_params_from_env();
  REQUIRE(p.max_eval == 40);
  REQUIRE(p.max_eval_split_k == 80);
  REQUIRE(p.max_eval_fraction == 0.1);
  REQUIRE(p.min_eval == 4);
  REQUIRE(p.top_k == 3);
  REQUIRE(p.stop_margin == 0.75);

  // Invalid values keep the defaults.
  portable_setenv("ORIGAMI_LEVELED_MAX_EVAL", "abc", 1);
  portable_setenv("ORIGAMI_LEVELED_MAX_EVAL_SPLITK", "-5", 1);
  portable_setenv("ORIGAMI_LEVELED_MAX_EVAL_FRACTION", "2.0", 1);
  portable_setenv("ORIGAMI_LEVELED_MIN_EVAL", "-3", 1);
  portable_setenv("ORIGAMI_LEVELED_TOP_K", "0", 1);
  portable_setenv("ORIGAMI_LEVELED_STOP_MARGIN", "nan", 1);
  p = origami::runtime_options::read_leveled_params_from_env();
  REQUIRE(p.max_eval == kDefaults.max_eval);
  REQUIRE(p.max_eval_split_k == kDefaults.max_eval_split_k);
  REQUIRE(p.max_eval_fraction == kDefaults.max_eval_fraction);
  REQUIRE(p.min_eval == kDefaults.min_eval);
  REQUIRE(p.top_k == kDefaults.top_k);
  REQUIRE(p.stop_margin == kDefaults.stop_margin);

  // The cap floors are raised to min_eval.
  clear();
  portable_setenv("ORIGAMI_LEVELED_MIN_EVAL", "30", 1);
  p = origami::runtime_options::read_leveled_params_from_env();
  REQUIRE(p.min_eval == 30);
  REQUIRE(p.max_eval == 30);
  REQUIRE(p.max_eval_split_k == 48);

  clear();
}

TEST_CASE("Leveled: non-default tuning parameters", "[origami][leveled]") {
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(8192, 8192, 4096);
      auto flat     = rank(problem, hardware, configs, false);

      // Fewer full evaluations: the ranking still holds every config, scored ones carry the
      // single-pass latencies, and the scored count respects the new floor and cap.
      {
        origami::leveled_params_t p;
        p.max_eval = 6;
        p.max_eval_split_k = 6;
        p.min_eval = 4;
        p.top_k = 1;
        LeveledParamsGuard guard(p);
        auto leveled = rank(problem, hardware, configs, true);
        require_leveled_ranking(leveled, flat);
        const size_t scored = count_scored(leveled);
        REQUIRE(scored >= p.min_eval);
        REQUIRE(scored <= 2 * expected_keep(flat.size()));
        REQUIRE(scored < flat.size());
      }

      // A list no longer than max_eval skips the cascade: the single-pass ranking.
      {
        origami::leveled_params_t p;
        p.max_eval = configs.size();
        p.max_eval_split_k = configs.size();
        LeveledParamsGuard guard(p);
        require_same_ranking(rank(problem, hardware, configs, true), flat);
      }

      // A keep fraction of 1 lifts the cap to the whole list; an always-continue margin (the
      // proxy times a huge margin never stops) scores every config.
      {
        origami::leveled_params_t p;
        p.max_eval_fraction = 1.0;
        p.stop_margin   = 0.0;  // the stop test never fires
        LeveledParamsGuard guard(p);
        auto leveled = rank(problem, hardware, configs, true);
        require_leveled_ranking(leveled, flat);
        REQUIRE(count_scored(leveled) == flat.size());
        require_same_ranking(leveled, flat);
      }
    }
  }
}

TEST_CASE("Leveled: off by default ranks every accepted config", "[origami][leveled]") {
  // The ranking baselines are the main check that the default path is unchanged;
  // this checks the default path still scores every accepted config.
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(8192, 8192, 4096);
      LeveledGuard guard(false);
      auto results = origami::rank_configs(problem, hardware, configs);
      REQUIRE(results.size() == count_accepted(problem, hardware, configs));
      for (const auto& result : results) {
        REQUIRE(result.latency ==
                origami::gemm::compute_total_latency(problem, hardware, result.config));
      }
    }
  }
}

TEST_CASE("Leveled: small config lists match the single pass", "[origami][leveled]") {
  // At most kMaxEval accepted configs are never pruned, so the cascade scores the
  // same set with the same latencies and the ranking is identical.
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(1024, 1024, 4096);
      auto configs  = sample_configs();
      require_same_ranking(rank(problem, hardware, configs, true),
                           rank(problem, hardware, configs, false));
    }
  }
}

TEST_CASE("Leveled: whenever nothing is pruned the ranking matches the single pass",
          "[origami][leveled]") {
  // Sweep shapes (including M=1, N=1 and split-K-prone ones), all four transpose
  // combinations, and config lists of every size class: windows of the sweep small
  // enough that the floor keeps them whole, the same windows reversed, and the whole
  // sweep. The windows contain variants that differ only in WGM and occupancy, so latency
  // ties reach the tie-breakers. Whenever the cascade prunes nothing, it must return the
  // single-pass ranking exactly: same order, same configs, same latencies.
  const auto sweep         = sweep_configs();
  constexpr size_t kWindow = 12;
  static_assert(kWindow <= 24, "windows must never be pruned");

  std::vector<std::vector<origami::config_t>> lists;
  for (size_t begin = 0; begin < sweep.size(); begin += kWindow) {
    const size_t end = std::min(begin + kWindow, sweep.size());
    lists.emplace_back(sweep.begin() + begin, sweep.begin() + end);
    lists.emplace_back(sweep.rbegin() + (sweep.size() - end),
                       sweep.rbegin() + (sweep.size() - begin));
  }
  lists.push_back(sweep);

  const std::vector<std::array<size_t, 4>> shapes = {
      {1, 1, 4096, 1},        {1, 8192, 4096, 1},   {8192, 1, 4096, 1},    {540080, 1, 6768, 1},
      {1, 596864, 11200, 1},  {42720, 1, 18784, 1}, {1, 4096, 262144, 1},  {2, 1024, 512, 1},
      {64, 64, 64, 1},        {96, 224, 240, 1},    {688, 768, 912, 1},    {3760, 1168, 2176, 1},
      {1024, 1024, 16384, 1}, {256, 256, 65536, 1}, {8192, 8192, 4096, 1}, {1, 2048, 1024, 8},
      {2048, 1, 1024, 8},     {128, 128, 8192, 16}};

  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware         = make_hardware(gpu_arch);
      size_t unpruned       = 0;
      size_t unpruned_m1_n1 = 0;
      size_t unpruned_whole = 0;
      for (const auto& [m, n, k, batch] : shapes)
        for (auto ta : {origami::transpose_t::N, origami::transpose_t::T})
          for (auto tb : {origami::transpose_t::N, origami::transpose_t::T}) {
            const auto problem = make_problem(m, n, k, ta, tb, batch);
            for (size_t l = 0; l < lists.size(); ++l) {
              const auto& configs = lists[l];
              auto flat           = rank(problem, hardware, configs, false);
              auto leveled        = rank(problem, hardware, configs, true);

              // Pruned: a config that the single pass scores carries the rejected latency
              // in the leveled ranking, because the proxy cut it.
              bool pruned = false;
              for (const auto& r : leveled) {
                if (r.latency != kRejected) continue;
                auto it = std::find_if(flat.begin(), flat.end(), [&](const auto& f) {
                  return f.config.index == r.config.index;
                });
                if (it != flat.end() && it->latency != kRejected) pruned = true;
              }

              // Lists no larger than the floor are never pruned.
              if (configs.size() <= kMaxEval) REQUIRE_FALSE(pruned);
              if (pruned) continue;

              INFO("shape " << m << "x" << n << "x" << k << "x" << batch << " list " << l
                            << " size " << configs.size());
              require_same_ranking(leveled, flat);
              ++unpruned;
              if (m == 1 || n == 1) ++unpruned_m1_n1;
              if (configs.size() == sweep.size()) ++unpruned_whole;
            }
          }
      // The sweep must exercise the property, including M=1/N=1 shapes and the
      // split-K-prone skip on the whole sweep.
      REQUIRE(unpruned_m1_n1 > 0);
      REQUIRE(unpruned_whole > 0);
      REQUIRE(unpruned > 2 * shapes.size());
    }
  }
}

TEST_CASE("Leveled: level 0 and the full level reproduce the single-pass latencies",
          "[origami][leveled]") {
  // The cascade rejects configs at level 0 without a context and scores the survivors from
  // their context, two pieces split out of the single-pass latency. On lists small enough
  // that nothing is pruned, the ranking must match the single pass exactly: the same
  // rejected configs (each short-circuit rule, with and without non-temporal variants) and
  // the same latency for every accepted one. No problem is GEMV or split-K-prone, so the
  // cascade runs on each list.
  const std::vector<origami::problem_t> problems = {
      // Small batched problem.
      make_problem(128, 128, 512, origami::transpose_t::T, origami::transpose_t::N, 4),
      // Wide N with M covered by the tile: non-temporal B rule.
      make_problem(64, 8192, 2048, origami::transpose_t::N, origami::transpose_t::N),
      // Wide M with N covered by the tile: non-temporal A rule.
      make_problem(8192, 64, 2048, origami::transpose_t::T, origami::transpose_t::T),
      // M < 3: Dot2 rule.
      make_problem(2, 4096, 2048),
      // K not a multiple of the cache line.
      make_problem(4096, 4096, 2052),
      make_problem(4096, 4096, 2048),
  };

  // MT x MI x non-temporal hint variants. Non-temporal availability is memoized per
  // macro tile, the same way callers prepare a config list.
  std::vector<origami::config_t> configs;
  for (size_t mt_m : {16, 64, 128, 256})
    for (size_t mt_n : {16, 64, 128, 256})
      for (size_t mt_k : {64, 128})
        for (int nt_a : {0, 4})
          for (int nt_b : {0, 4}) {
            configs.push_back(make_config(mt_m, mt_n, mt_k, 16, 16, 16, false, 1, 1, nt_a, nt_b));
            configs.push_back(make_config(mt_m, mt_n, mt_k, 1, 1, 64, false, 1, 1, nt_a, nt_b));
          }
  // Only some tiles have a non-temporal variant, so both availability paths are covered.
  configs.erase(std::remove_if(configs.begin(),
                               configs.end(),
                               [](const origami::config_t& c) {
                                 return c.mt.m == 128 &&
                                        (c.cache_hints_a == 4 || c.cache_hints_b == 4);
                               }),
                configs.end());
  origami::memoize_non_temporal_availability(configs);
  // An invalid config, which both paths reject before any model runs.
  configs.push_back(make_config(128, 128, 64));
  configs.back().mt.m = 0;
  for (size_t i = 0; i < configs.size(); ++i) configs[i].index = i;

  constexpr size_t kWindow = 12;
  static_assert(kWindow <= 24, "windows must never be pruned");

  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware   = make_hardware(gpu_arch);
      size_t rejected = 0;
      size_t accepted = 0;
      for (const auto& problem : problems) {
        for (size_t begin = 0; begin < configs.size(); begin += kWindow) {
          const std::vector<origami::config_t> window(
              configs.begin() + begin, configs.begin() + std::min(begin + kWindow, configs.size()));
          INFO("problem " << problem.size.m << "x" << problem.size.n << "x" << problem.size.k
                          << " window " << begin);
          require_same_ranking(rank(problem, hardware, window, true),
                               rank(problem, hardware, window, false));
        }
        for (const auto& config : configs) {
          if (origami::gemm::compute_total_latency(problem, hardware, config) == kRejected)
            ++rejected;
          else
            ++accepted;
        }
      }
      REQUIRE(rejected > 0);
      REQUIRE(accepted > 0);
    }
  }
}

TEST_CASE("Leveled: split-K-prone shapes are pruned with the larger floor",
          "[origami][leveled]") {
  // Few output tiles and a deep K: the proxy models the K-split launch, and the cascade
  // keeps at least kMaxEvalSplitK configs.
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      for (const auto& problem : {make_problem(1024, 1024, 16384),
                                  make_problem(512, 2048, 8192, origami::transpose_t::N),
                                  make_problem(256, 256, 65536)}) {
        auto flat = rank(problem, hardware, configs, false);
        auto leveled = rank(problem, hardware, configs, true);
        require_leveled_ranking(leveled, flat);
        REQUIRE(count_scored(leveled) >= kMinEval);
        REQUIRE(count_scored(leveled) <= 2 * expected_keep(flat.size(), true));
        REQUIRE(count_scored(leveled) < flat.size());
      }
    }
  }
}

TEST_CASE("Leveled: GEMV shapes skip the prune", "[origami][leveled]") {
  // M == 1 or N == 1 with a K below the split-K-prone threshold (under 256), so only the
  // GEMV skip applies: the cascade does not prune and the ranking is the single pass. The
  // same shapes with M or N of 2 are pruned, so the GEMV skip is what keeps these lists
  // whole.
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      for (const auto& [m, n, batch] : std::vector<std::array<size_t, 3>>{
               {1, 65536, 1}, {65536, 1, 1}, {1, 2048, 8}, {2048, 1, 8}}) {
        INFO("shape " << m << "x" << n << "x128x" << batch);
        const auto gemv =
            make_problem(m, n, 128, origami::transpose_t::T, origami::transpose_t::N, batch);
        auto flat = rank(gemv, hardware, configs, false);
        REQUIRE(flat.size() > expected_keep(flat.size()));
        require_same_ranking(rank(gemv, hardware, configs, true), flat);

        {
          const auto not_gemv = make_problem(std::max<size_t>(m, 2),
                                             std::max<size_t>(n, 2),
                                             128,
                                             origami::transpose_t::T,
                                             origami::transpose_t::N,
                                             batch);
          auto leveled        = rank(not_gemv, hardware, configs, true);
          REQUIRE(count_scored(leveled) < leveled.size());
        }
      }
    }
  }
}

TEST_CASE("Leveled: min_eval of 0 ranks by proxy cost only", "[origami][leveled]") {
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto flat     = rank(problem, hardware, configs, false);

      origami::leveled_params_t p;
      p.min_eval = 0;
      LeveledParamsGuard guard(p);
      auto proxy = rank(problem, hardware, configs, true);

      // Same configs as the single pass, ranked by proxy cost: finite latencies, ascending
      // up to the tie-breaking of near-equal costs.
      REQUIRE(proxy.size() == flat.size());
      REQUIRE(proxy.size() == count_accepted(problem, hardware, configs));
      for (const auto& r : proxy) REQUIRE(r.latency < std::numeric_limits<double>::max());
      // The top-ranked config has the lowest proxy cost up to the tie-break tolerance.
      REQUIRE(proxy.front().latency <= proxy.back().latency);
    }
  }
}

TEST_CASE("Leveled: batched problems are pruned", "[origami][leveled]") {
  // Batched problems take the cascade like the others: the ranking holds the same configs, the
  // scored ones carry the single-pass latencies, and the rest is pruned.
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      for (const auto& [m, n, k, batch] : std::vector<std::array<size_t, 4>>{
               {2800, 64, 128, 2}, {128, 128, 8192, 16}, {1024, 1024, 1024, 4}, {16, 2720, 16, 6}}) {
        INFO("shape " << m << "x" << n << "x" << k << "x" << batch);
        const auto problem =
            make_problem(m, n, k, origami::transpose_t::T, origami::transpose_t::N, batch);
        auto flat    = rank(problem, hardware, configs, false);
        auto leveled = rank(problem, hardware, configs, true);
        require_leveled_ranking(leveled, flat);
        REQUIRE(count_scored(leveled) < leveled.size());
      }
    }
  }
}

TEST_CASE("Leveled: empty problems skip the prune", "[origami][leveled]") {
  // The proxy divides by the problem sizes, so an empty problem (K == 0 here) takes the
  // single pass: the list is long enough to be pruned otherwise, and the ranking is the
  // single pass exactly.
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware     = make_hardware(gpu_arch);
      const auto empty  = make_problem(4096, 4096, 0);
      auto flat         = rank(empty, hardware, configs, false);
      REQUIRE(flat.size() > expected_keep(flat.size()));
      require_same_ranking(rank(empty, hardware, configs, true), flat);

      // An invalid output type has no byte size either.
      auto no_d_type    = make_problem(4096, 4096, 4096);
      no_d_type.d_dtype = origami::data_type_t::None;
      auto flat_no_d    = rank(no_d_type, hardware, configs, false);
      require_same_ranking(rank(no_d_type, hardware, configs, true), flat_no_d);

      // XFloat32 compute is not modeled by the proxy, so it takes the single pass too.
      auto xf32      = make_problem(4096, 4096, 4096);
      xf32.mi_dtype  = origami::data_type_t::XFloat32;
      auto flat_xf32 = rank(xf32, hardware, configs, false);
      REQUIRE(flat_xf32.size() > expected_keep(flat_xf32.size()));
      require_same_ranking(rank(xf32, hardware, configs, true), flat_xf32);

      // Complex types take the single pass too.
      for (auto type : {origami::data_type_t::ComplexFloat, origami::data_type_t::ComplexDouble}) {
        auto cplx      = make_problem(4096, 4096, 4096);
        cplx.a_dtype   = type;
        cplx.b_dtype   = type;
        cplx.c_dtype   = type;
        cplx.d_dtype   = type;
        cplx.mi_dtype  = type;
        auto flat_cplx = rank(cplx, hardware, configs, false);
        REQUIRE(flat_cplx.size() > expected_keep(flat_cplx.size()));
        require_same_ranking(rank(cplx, hardware, configs, true), flat_cplx);
      }
    }
  }
}

TEST_CASE("Leveled: shapes without a prune skip the cascade entirely", "[origami][leveled]") {
  // GEMV shapes, and lists of at most kMaxEval configs, go straight to
  // the single pass: the cascade's level 0 never runs, so it logs nothing. A shape the
  // cascade prunes, with a long enough list, logs its level-0 rejections. The lists hold a
  // config that exceeds LDS on every architecture, which level 0 rejects.
  // Per-process name, so that concurrent test runs do not share the log.
#ifdef _WIN32
  const auto pid = _getpid();
#else
  const auto pid = getpid();
#endif
  const std::string log_path = (std::filesystem::temp_directory_path() /
                                ("origami_leveled_skip_" + std::to_string(pid) + ".log"))
                                   .string();
  std::remove(log_path.c_str());
  portable_setenv("ORIGAMI_LOG_FILE", log_path.c_str(), 1);
  portable_setenv("ANALYTICAL_GEMM_DEBUG", "1", 1);
  origami::Logger::instance().update_from_env();
  origami::runtime_options::get().update_from_env();

  auto configs = sample_configs();
  configs.push_back(make_config(512, 512, 256, 32, 32, 8, false, 1, 6, 0, 0));
  for (size_t i = 0; i < configs.size(); ++i) configs[i].index = i;

  auto sweep = sweep_configs();  // long list; includes configs that exceed LDS

  auto leveled_log = [&](const origami::problem_t& problem,
                         const origami::hardware_t& hardware,
                         const std::vector<origami::config_t>& list,
                         bool pruned) {
    std::remove(log_path.c_str());
    origami::Logger::instance().update_from_env();
    auto flat = rank(problem, hardware, list, false);
    auto lev  = rank(problem, hardware, list, true);
    if (pruned)
      require_leveled_ranking(lev, flat);
    else
      require_same_ranking(lev, flat);
    origami::Logger::instance().flush();
    std::ifstream ifs(log_path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str().find("[leveled]") != std::string::npos;
  };

  auto hardware      = make_hardware(950);
  bool gemv_logged   = leveled_log(make_problem(1, 4096, 1024), hardware, sweep, false);
  bool gemv_n_logged = leveled_log(make_problem(4096, 1, 1024), hardware, sweep, false);
  bool split_logged  = leveled_log(make_problem(1024, 1024, 16384), hardware, sweep, true);
  bool short_logged  = leveled_log(make_problem(8192, 8192, 4096), hardware, configs, false);
  bool pruned_logged = leveled_log(make_problem(8192, 8192, 4096), hardware, sweep, true);

  std::remove(log_path.c_str());
  portable_unsetenv("ORIGAMI_LOG_FILE");
  portable_unsetenv("ANALYTICAL_GEMM_DEBUG");
  origami::Logger::instance().update_from_env();
  origami::runtime_options::get().update_from_env();

  REQUIRE_FALSE(gemv_logged);
  REQUIRE_FALSE(gemv_n_logged);
  REQUIRE(split_logged);
  REQUIRE_FALSE(short_logged);
  REQUIRE(pruned_logged);
}

TEST_CASE("Leveled: small-grid shapes keep the single-pass pick", "[origami][leveled]") {
  // A small output grid and a shallow K. Large tiles leave CUs idle or need a K-split with a
  // reduction, and the proxy charges them the full-model launch and a whole round each. A proxy
  // that spreads the K-iterations evenly over the CUs instead ranks them first and prunes the
  // single-pass pick.
  auto configs  = sweep_configs();
  auto hardware = make_hardware(950);
  for (const auto& problem :
       {make_problem(688, 768, 240, origami::transpose_t::N), make_problem(688, 768, 240)}) {
    auto flat    = rank(problem, hardware, configs, false);
    auto leveled = rank(problem, hardware, configs, true);
    require_leveled_ranking(leveled, flat);
    REQUIRE(count_scored(leveled) < leveled.size());
    REQUIRE(leveled.front().config.index == flat.front().config.index);
    REQUIRE(leveled.front().latency == flat.front().latency);
  }
}

TEST_CASE("Leveled: prune keeps max(floor, fraction) of the accepted configs",
          "[origami][leveled]") {
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      for (const auto& problem :
           {make_problem(8192, 8192, 4096),
            make_problem(4096, 16384, 1024, origami::transpose_t::N),
            make_problem(8192, 8192, 8192, origami::transpose_t::T, origami::transpose_t::T)}) {
        auto flat             = rank(problem, hardware, configs, false);
        auto leveled          = rank(problem, hardware, configs, true);
        const size_t accepted = count_accepted(problem, hardware, configs);
        REQUIRE(flat.size() == accepted);
        require_leveled_ranking(leveled, flat);
        require_whole_proxy_groups(leveled);

        // The full model scores at least kMinEval configs and at most the keep cap; both
        // only grow to finish a proxy-cost tie group (at most a factor of two here).
        const size_t scored = count_scored(leveled);
        REQUIRE(scored >= kMinEval);
        REQUIRE(scored <= 2 * expected_keep(accepted));
        REQUIRE(scored < flat.size());

        // The cascade scores a subset, so it cannot find a lower latency than the single pass.
        REQUIRE(leveled.front().latency >= flat.front().latency);
      }
    }
  }
}

TEST_CASE("Leveled: hand-optimized kernels keep their efficiency in the proxy",
          "[origami][leveled]") {
  // The BF16 TN 256x256x64 tile on gfx950 has a hand-optimized main loop whose efficiency the
  // full model applies (1.15x speedup). A proxy without it ranks that tile below the cut on
  // large problems, so the cascade would not pick what the single pass picks.
  auto configs  = sweep_configs();
  size_t marked = 0;
  for (auto& config : configs) {
    if (config.mt.m == 256 && config.mt.n == 256 && config.mt.k == 64) {
      config.hand_optimized_main_loop = true;
      ++marked;
    }
  }
  REQUIRE(marked > 0);

  auto hardware              = make_hardware(950);
  size_t hand_optimized_wins = 0;
  for (const auto& [m, n, k] : std::vector<std::array<size_t, 3>>{{721520, 6032, 1072},
                                                                  {563008, 2192, 8080},
                                                                  {56848, 44448, 1280},
                                                                  {36912, 62832, 4448},
                                                                  {11312, 12368, 8928},
                                                                  {13328, 15344, 10080}}) {
    INFO("shape " << m << "x" << n << "x" << k);
    auto problem     = make_problem(m, n, k, origami::transpose_t::T, origami::transpose_t::N);
    problem.a_dtype  = origami::data_type_t::BFloat16;
    problem.b_dtype  = origami::data_type_t::BFloat16;
    problem.c_dtype  = origami::data_type_t::BFloat16;
    problem.d_dtype  = origami::data_type_t::BFloat16;
    problem.mi_dtype = origami::data_type_t::BFloat16;
    auto flat        = rank(problem, hardware, configs, false);
    auto leveled     = rank(problem, hardware, configs, true);
    require_leveled_ranking(leveled, flat);
    REQUIRE(leveled.front().config.index == flat.front().config.index);
    if (flat.front().config.hand_optimized_main_loop) ++hand_optimized_wins;
  }
  // The property is only tested if the discounted tile wins somewhere.
  REQUIRE(hand_optimized_wins > 0);
}

TEST_CASE("Leveled: kept set does not depend on config order", "[origami][leveled]") {
  // Proxy-cost ties at the cut are kept whole, so reversing the list keeps the same configs.
  auto configs  = sweep_configs();
  auto reversed = configs;
  std::reverse(reversed.begin(), reversed.end());
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(8192, 8192, 4096);
      auto forward  = rank(problem, hardware, configs, true);
      auto backward = rank(problem, hardware, reversed, true);
      REQUIRE(forward.size() == backward.size());
      REQUIRE(scored_indices(forward) == scored_indices(backward));
    }
  }
}

TEST_CASE("Leveled: split-K-prone test uses the problem's CU budget", "[origami][leveled]") {
  // 2560x2560 has 100 reference tiles: fewer than the hardware model's CU count, more
  // than a 64-CU budget. With all CUs the shape is split-K-prone (floor kMaxEvalSplitK). With
  // the budget it is not, and the plain floor applies.
  auto configs  = sweep_configs();
  auto hardware = make_hardware(950);
  auto problem  = make_problem(2560, 2560, 8192);

  problem.num_cus = 0;
  {
    auto flat0    = rank(problem, hardware, configs, false);
    auto leveled0 = rank(problem, hardware, configs, true);
    require_leveled_ranking(leveled0, flat0);
    REQUIRE(count_scored(leveled0) >= kMinEval);
    REQUIRE(count_scored(leveled0) <= 2 * expected_keep(flat0.size(), true));
  }

  problem.num_cus       = 64;
  auto flat             = rank(problem, hardware, configs, false);
  auto leveled          = rank(problem, hardware, configs, true);
  const size_t accepted = count_accepted(problem, hardware, configs);
  REQUIRE(flat.size() == accepted);
  require_leveled_ranking(leveled, flat);
  require_whole_proxy_groups(leveled);
  REQUIRE(count_scored(leveled) >= kMinEval);
  REQUIRE(count_scored(leveled) <= 2 * expected_keep(accepted));
  REQUIRE(count_scored(leveled) < accepted);

  // A budget at or above the physical CU count is the same as no budget.
  problem.num_cus = 0;
  auto no_budget  = rank(problem, hardware, configs, true);
  problem.num_cus = 1024;
  require_same_ranking(rank(problem, hardware, configs, true), no_budget);
}

TEST_CASE("Leveled: lists with a simulation-mode config take the single pass",
          "[origami][leveled]") {
  // The cascade only handles estimation-mode lists. One simulation-mode config sends the
  // whole list through the single pass, so the ranking is identical even for a list
  // large enough to be pruned.
  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    if (gpu_arch == 1250) continue;  // Formocast not yet supported on gfx1250
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware                      = make_hardware(gpu_arch);
      auto problem                       = make_problem(8192, 8192, 4096);
      auto mixed                         = configs;
      auto& sim                          = mixed.front();
      sim.prediction_mode                = origami::prediction_modes_t::simulation;
      sim.tensile().depth_u              = sim.mt.k;
      sim.tensile().global_split_u       = 1;
      sim.grvw_a                         = 4;
      sim.grvw_b                         = 4;
      sim.gwvw_d                         = 4;
      sim.tensile().wave_num             = 4;
      sim.tensile().wave_group_m         = 2;
      sim.tensile().wave_group_n         = 2;
      sim.tensile().prefetch_global_read = 2;
      auto flat                          = rank(problem, hardware, mixed, false);
      REQUIRE(flat.size() > expected_keep(flat.size()));
      require_same_ranking(rank(problem, hardware, mixed, true), flat);
    }
  }
}

TEST_CASE("Leveled: level 0 applies the ANALYTICAL_GEMM_PICK filter", "[origami][leveled]") {
  // The pick filter rejects every config with another MT before the model runs. Level 0
  // must reject the same configs, so the few that match are ranked like the single pass.
  struct PickGuard {
    origami::dim3_t prev = origami::runtime_options::get().gemm_pick;
    ~PickGuard() { origami::runtime_options::get().gemm_pick = prev; }
  } pick_guard;
  const origami::dim3_t pick                = {128, 128, 64};
  origami::runtime_options::get().gemm_pick = pick;

  auto configs = sweep_configs();
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(8192, 8192, 4096);
      auto flat     = rank(problem, hardware, configs, false);
      REQUIRE(!flat.empty());
      REQUIRE(flat.size() < configs.size());
      for (const auto& r : flat) REQUIRE(r.config.mt == pick);
      require_same_ranking(rank(problem, hardware, configs, true), flat);
    }
  }
}

TEST_CASE("Leveled: no valid configs falls back like the single pass", "[origami][leveled]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - all configs exceed LDS") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(1024, 1024, 1024);
      std::vector<origami::config_t> configs;
      if (gpu_arch == 942) {
        configs.push_back(make_config(256, 256, 128, 32, 32, 8, false, 1, 6, 0, 0));
        configs.push_back(make_config(128, 128, 256, 32, 32, 8, false, 1, 6, 0, 0));
      } else {
        configs.push_back(make_config(512, 512, 256, 32, 32, 8, false, 1, 6, 0, 0));
        configs.push_back(make_config(128, 128, 512, 32, 32, 8, false, 1, 6, 0, 0));
      }
      auto flat = rank(problem, hardware, configs, false);
      REQUIRE(flat.size() == configs.size());
      REQUIRE(flat.front().latency == kRejected);
      require_same_ranking(rank(problem, hardware, configs, true), flat);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - all configs fast-rejected") {
      // Dot2 (MI 1x1x64) is only allowed for M < 3, so every config is short-circuited.
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(128, 128, 512);
      std::vector<origami::config_t> configs;
      configs.push_back(make_config(64, 64, 64, 1, 1, 64));
      configs.push_back(make_config(32, 64, 64, 1, 1, 64));
      configs.push_back(make_config(64, 32, 64, 1, 1, 64));
      auto flat = rank(problem, hardware, configs, false);
      REQUIRE(flat.size() == configs.size());
      REQUIRE(flat.front().latency == kRejected);
      require_same_ranking(rank(problem, hardware, configs, true), flat);
    }
  }
}

TEST_CASE("Leveled: empty config list still throws", "[origami][leveled]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 1024);
  std::vector<origami::config_t> empty_configs;
  LeveledGuard guard(true);
  REQUIRE_THROWS_WITH(origami::rank_configs(problem, hardware, empty_configs),
                      "No configurations provided.");
}
