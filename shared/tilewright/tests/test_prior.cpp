// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model_impl.hpp"
#include "model_writer.hpp"
#include "test_util.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace tw = tilewright;
using namespace tilewright_test;

namespace {

constexpr std::size_t kAll   = static_cast<std::size_t>(-1);
constexpr std::size_t kTerms = static_cast<std::size_t>(tw::PriorFeature::Count);

const std::vector<AttrSpec>& cluster_spec() {
  static const std::vector<AttrSpec> spec = {{"cluster_dim_x", 1, 0, {}}, {"cluster_dim_y", 1, 0, {}}};
  return spec;
}

// Kernels of distinct macro tiles, depths and cluster dims, so that each is
// a key of its own; index i.
std::vector<tw::Config> distinct_kernels(std::mt19937_64& rng, std::size_t n) {
  const std::size_t tiles[]        = {16, 32, 48, 64, 96, 128, 160, 256};
  const std::size_t depths[]       = {32, 64, 128, 256};
  const std::pair<int, int> dims[] = {{1, 1}, {1, 2}, {2, 1}, {2, 2}, {1, 4}, {4, 4}, {2, 8}, {3, 1}};
  std::set<std::tuple<std::size_t, std::size_t, std::size_t, int, int>> seen;
  std::vector<tw::Config> out;
  while (out.size() < n) {
    const std::size_t m = tiles[rng() % 8], nn = tiles[rng() % 8], d = depths[rng() % 4];
    const auto cd       = dims[rng() % 8];
    if (!seen.emplace(m, nn, d, cd.first, cd.second).second) continue;
    tw::Config c = make_config(m, nn, d);
    c.attributes = {{"cluster_dim_x", cd.first}, {"cluster_dim_y", cd.second}};
    c.index      = out.size();
    out.push_back(c);
  }
  return out;
}

// `kinds`, each repeated with other occupancies (configs of one key).
std::vector<tw::Config> with_repeats(std::mt19937_64& rng, const std::vector<tw::Config>& kinds, std::size_t n) {
  std::vector<tw::Config> out;
  for (std::size_t i = 0; i < n; ++i) {
    tw::Config c = kinds[rng() % kinds.size()];
    c.occupancy  = 1 + static_cast<int>(rng() % 3);
    c.index      = i;
    out.push_back(c);
  }
  return out;
}

tw::Problem random_problem(std::mt19937_64& rng) {
  const auto below = [&](std::size_t k) { return static_cast<std::size_t>(rng() % k); };
  return make_problem(1 + below(9000), 1 + below(9000), 1 + below(9000), below(5) == 0 ? 1 + below(6) : 1);
}

std::shared_ptr<tw::FirstPassPrior> random_prior(std::mt19937_64& rng, tw::FirstPassPrior::Scale scale) {
  auto p = std::make_shared<tw::FirstPassPrior>();
  std::uniform_real_distribution<double> w(-4.0, 7.0);
  for (double& x : p->weights) x = w(rng);
  p->scale_by = scale;
  p->scale    = 1.0;
  return p;
}

// Synthetic weights for the six generic terms, of the signs and sizes a fit
// can give.
std::shared_ptr<tw::FirstPassPrior> generic_prior() {
  auto p        = std::make_shared<tw::FirstPassPrior>();
  p->weights[0] = 3.5;
  p->weights[1] = -2.5;
  p->weights[2] = 2.5;
  p->weights[3] = 6.5;
  p->weights[4] = 5.5;
  p->weights[5] = 1.5;
  return p;
}

// A v3 cascade model whose contexts cover a quarter of the CUs and up; with
// `flat`, every item embedding is 0, so that every embedding term is 0.
tw::ModelPtr cascade_model(std::uint32_t cascade, bool flat) {
  ModelSpec spec       = as_v3(grid_model(), cluster_spec());
  spec.v3_cascade_keys = cascade;
  spec.min_cu_fraction = 0.25;
  if (flat)
    for (CellSpec& cell : spec.cells)
      cell.edit = [](CellTensors& t) {
        std::fill(t.i_w2.begin(), t.i_w2.end(), 0.0f);
        std::fill(t.i_b2.begin(), t.i_b2.end(), 0.0f);
      };
  return load_spec(spec);
}

double reference_term(const tw::Problem& p, const tw::Config& c, std::size_t usable, std::size_t f) {
  const auto ceil_div = [](double a, double b) { return std::ceil(a / b); };
  const double M = static_cast<double>(std::max<std::size_t>(p.size.m, 1));
  const double N = static_cast<double>(std::max<std::size_t>(p.size.n, 1));
  const double K = static_cast<double>(std::max<std::size_t>(p.size.k, 1));
  const double B = static_cast<double>(std::max<std::size_t>(p.batch, 1));
  const double U = static_cast<double>(usable);
  double x = 1, y = 1;
  for (const tw::Attribute& a : c.attributes) {
    if (a.name == "cluster_dim_x") x = static_cast<double>(std::max<std::int64_t>(a.value, 1));
    if (a.name == "cluster_dim_y") y = static_cast<double>(std::max<std::int64_t>(a.value, 1));
  }
  const double tm = ceil_div(M, c.mt.m), tn = ceil_div(N, c.mt.n), tiles = tm * tn * B;
  const double clusters = ceil_div(tm, x) * ceil_div(tn, y) * B, size = x * y;
  const double slots    = std::max(std::floor(U / size), 1.0);
  const double v[kTerms] = {M * N / (tm * c.mt.m * tn * c.mt.n),
                            tiles / (ceil_div(tiles, U) * U),
                            K / (ceil_div(K, c.mt.k) * c.mt.k),
                            tiles / (clusters * size),
                            clusters / (ceil_div(clusters, slots) * slots),
                            static_cast<double>(c.mt.m * c.mt.n) / (M * N + 1.0),
                            size};
  return std::log(f == 5 || f == 6 ? v[f] : std::max(v[f], 1e-9));
}

}  // namespace

TEST_CASE("prior files", "[prior]") {
  const std::string good =
      "# a comment\n"
      "\n"
      "tilewright_first_pass_prior 1\n"
      "catalog b8b9f4a518add96f\n"
      "spec_hash 4242\n"
      "trained_keys 321\n"
      "training_data sha256:abc\n"
      "scale std_e 0.5\n"
      "weight log_tile_fit 3.25\n"
      "  weight log_cluster_size -1e-3\n";
  std::string error;
  const auto p = tw::parse_first_pass_prior(good, &error);
  REQUIRE(p);
  CHECK(p->weights[0] == 3.25);
  CHECK(p->weights[6] == -1e-3);
  for (std::size_t f = 1; f < 6; ++f) CHECK(p->weights[f] == 0.0);
  CHECK(p->scale_by == tw::FirstPassPrior::Scale::StdE);
  CHECK(p->scale == 0.5);
  CHECK(p->catalog == "b8b9f4a518add96f");
  CHECK(p->spec_hash == 4242u);
  CHECK(p->trained_keys == 321);
  CHECK(p->training_data == "sha256:abc");
  for (std::size_t f = 0; f < kTerms; ++f) {
    const auto one = tw::parse_first_pass_prior(
        std::string("tilewright_first_pass_prior 1\nscale unit 2\nweight ") +
        tw::prior_feature_name(static_cast<tw::PriorFeature>(f)) + " 1.5\n");
    REQUIRE(one);
    CHECK(one->weights[f] == 1.5);
    CHECK(one->scale_by == tw::FirstPassPrior::Scale::Unit);
  }
  CHECK(std::string(tw::prior_feature_name(tw::PriorFeature::Count)).empty());
  const std::string head = "tilewright_first_pass_prior 1\n";
  for (const std::string& bad : {std::string("weight log_tile_fit 1\n"),
                                 std::string("tilewright_first_pass_prior 2\nweight log_tile_fit 1\n"),
                                 head,
                                 head + "weight log_tile_fat 1\n",
                                 head + "weight log_tile_fit 1\nweight log_tile_fit 2\n",
                                 head + "weight log_tile_fit nan\n",
                                 head + "weight log_tile_fit 1e999\n",
                                 head + "weight log_tile_fit 1x\n",
                                 head + "weight log_tile_fit\n",
                                 head + "weight log_tile_fit 1\nscale linear 1\n",
                                 head + "weight log_tile_fit 1\nscale std_e 1\nscale std_e 1\n",
                                 head + "weight log_tile_fit 1\nspec_hash -1\n",
                                 head + "weight log_tile_fit 1\nspec_hash 99999999999999999999\n",
                                 head + "weight log_tile_fit 1\ncatalog a b\n",
                                 head + "weight log_tile_fit 1\nbias 3\n"}) {
    error.clear();
    CHECK_FALSE(tw::parse_first_pass_prior(bad, &error));
    CHECK(error.rfind("line ", 0) == 0);
  }
  const std::filesystem::path file = std::filesystem::temp_directory_path() / "tw_test_prior.tilewright.prior";
  write_text(file, good);
  const auto loaded = tw::load_first_pass_prior(file.string(), &error);
  REQUIRE(loaded);
  CHECK(loaded->weights[0] == 3.25);
  std::filesystem::remove(file);
  error.clear();
  CHECK_FALSE(tw::load_first_pass_prior(file.string(), &error));
  CHECK(error.find("cannot read") != std::string::npos);
}

TEST_CASE("prior terms are their closed forms", "[prior]") {
  std::mt19937_64 rng(3);
  const std::vector<tw::Config> kernels = distinct_kernels(rng, 60);
  for (int i = 0; i < 400; ++i) {
    const tw::Problem p      = random_problem(rng);
    const std::size_t usable = std::size_t{1} + rng() % 300;
    for (const tw::Config& c : kernels) {
      const std::vector<double> t = tw::prior_terms(p, c, usable);
      REQUIRE(t.size() == kTerms);
      for (std::size_t f = 0; f < kTerms; ++f) CHECK(std::fabs(t[f] - reference_term(p, c, usable, f)) < 1e-12);
    }
  }
}

TEST_CASE("a cascade's prior terms are their closed forms", "[prior][v3]") {
  std::mt19937_64 rng(4242);
  const tw::ModelPtr m = cascade_model(4, false);
  for (int round = 0; round < 4; ++round) {
    const std::vector<tw::Config> pool = with_repeats(rng, distinct_kernels(rng, 50), 120);
    const tw::detail::PoolKeys keys    = tw::detail::pool_keys(*m, pool);
    const auto prior                   = random_prior(rng, tw::FirstPassPrior::Scale::StdE);
    for (int i = 0; i < 100; ++i) {
      const tw::Problem p         = random_problem(rng);
      const std::size_t usable    = std::size_t{1} + rng() % 400;
      const std::vector<double> t = tw::detail::first_pass_terms(*prior, pool, keys, p, usable);
      REQUIRE(t.size() == keys.first.size());
      for (std::size_t key = 0; key < keys.first.size(); ++key) {
        const std::vector<double> r = tw::prior_terms(p, pool[keys.first[key]], usable);
        double want                 = 0.0;
        for (std::size_t f = 0; f < kTerms; ++f) want += prior->weights[f] * r[f];
        CHECK(std::fabs(t[key] - want) < 1e-10);
      }
    }
  }
}

TEST_CASE("a cascade's sums of prior terms per pair and side are its sums per key, bit for bit", "[prior][v3]") {
  // Pools of every kind of key, also clusters large enough for the floors of
  // the cluster terms to bind, against problems from one element to large
  // batched ones, on CU counts that are and are not powers of two.
  std::mt19937_64 rng(5);
  const tw::ModelPtr m = cascade_model(4, false);
  std::size_t compared = 0, floored = 0;
  for (int round = 0; round < 12; ++round) {
    std::vector<tw::Config> kinds = distinct_kernels(rng, 30 + rng() % 40);
    if (round % 3 == 2)
      for (tw::Config& c : kinds)
        if (rng() % 4 == 0) {
          c.attributes[0].value = std::int64_t{1} << (rng() % 21);
          c.attributes[1].value = std::int64_t{1} << (rng() % 21);
        }
    const std::vector<tw::Config> pool = with_repeats(rng, kinds, 2 * kinds.size());
    const tw::detail::PoolKeys keys    = tw::detail::pool_keys(*m, pool);
    const auto prior =
        round == 0 ? generic_prior() : random_prior(rng, tw::FirstPassPrior::Scale::StdE);
    for (int i = 0; i < 60; ++i) {
      tw::Problem p = random_problem(rng);
      if (i % 10 == 0) p = make_problem(1 + rng() % 3, 1 + rng() % 3, 1 + rng() % 3, 1);
      if (i % 10 == 1) p = make_problem(1 + rng() % 200000, 1 + rng() % 200000, 1 + rng() % 70000, 1 + rng() % 64);
      const std::size_t usable     = i % 4 == 0 ? std::size_t{512} : std::size_t{1} + rng() % 400;
      const std::vector<double> by = tw::detail::first_pass_terms(*prior, pool, keys, p, usable);
      const std::vector<double> each = tw::detail::first_pass_terms_per_key(*prior, pool, keys, p, usable);
      REQUIRE(by.size() == each.size());
      REQUIRE(by.size() == keys.first.size());
      for (std::size_t key = 0; key < by.size(); ++key) {
        REQUIRE(std::memcmp(&by[key], &each[key], sizeof(double)) == 0);
        ++compared;
      }
      for (std::size_t key = 0; key < keys.first.size(); ++key) {
        const std::vector<double> t = tw::prior_terms(p, pool[keys.first[key]], usable);
        floored += t[3] <= std::log(1e-9) || t[4] <= std::log(1e-9) ? 1 : 0;
      }
    }
  }
  CHECK(compared > 20000);
  CHECK(floored > 0);
}

TEST_CASE("a cascade keeps the candidates of the largest first-pass scores, ties to the earlier", "[prior]") {
  // Values with many ties, both zeros and -inf, few and many candidates.
  std::mt19937_64 rng(77);
  const float levels[] = {-std::numeric_limits<float>::infinity(), -2.5f, -0.0f, 0.0f, 1e-30f, 0.75f, 3.0f};
  for (int round = 0; round < 3000; ++round) {
    const std::size_t n_keys = 2 + rng() % 400;
    std::vector<float> by(n_keys);
    for (float& v : by)
      v = rng() % 3 == 0 ? levels[rng() % 7] : std::ldexp(static_cast<float>(rng() % 2001) - 1000.0f, -5);
    std::vector<std::size_t> candidates;
    for (std::size_t c = 0; c < n_keys; ++c)
      if (rng() % 5 != 0) candidates.push_back(c);
    if (candidates.size() < 2) continue;
    const std::size_t width = 1 + rng() % std::min<std::size_t>(candidates.size() - 1, 48);
    std::vector<std::size_t> want = candidates;
    std::sort(want.begin(), want.end(), [&](std::size_t a, std::size_t b) {
      const float x = by[a] == 0.0f ? 0.0f : by[a], y = by[b] == 0.0f ? 0.0f : by[b];
      return x > y || (x == y && a < b);
    });
    want.resize(width);
    std::sort(want.begin(), want.end());
    for (const auto isa : {tw::detail::Isa::Scalar, tw::detail::Isa::Avx2, tw::detail::Isa::Avx512})
      if (const tw::detail::Kernels* k = tw::detail::kernels_for(isa))
        CHECK(tw::detail::cascade_keeps(by, candidates, width, *k) == want);
  }
}

TEST_CASE("a cascade keeps the candidates the prior prefers", "[prior][v3]") {
  // Every embedding term is 0, so with Scale::Unit a candidate's first-pass
  // score is the prior's sum of terms, rounded to float.
  std::mt19937_64 rng(13);
  const std::size_t width = 7;
  const tw::ModelPtr m    = cascade_model(width, true);
  std::size_t strict = 0, near_ties = 0;
  for (int round = 0; round < 6; ++round) {
    const std::vector<tw::Config> pool = distinct_kernels(rng, 40 + rng() % 30);
    const auto prior                   = random_prior(rng, tw::FirstPassPrior::Scale::Unit);
    tw::PoolOptions options;
    options.first_pass_prior = prior;
    const tw::CandidateSet set(m, pool, options);
    if (round % 2 == 1) set.prepare();
    for (int i = 0; i < 40; ++i) {
      const tw::Problem p = random_problem(rng);
      tw::ExecutionContext ctx;
      const std::size_t budgets[] = {0, 16, 32, 48, 63};
      ctx.cu_budget               = budgets[rng() % 5];
      const std::size_t usable    = ctx.cu_budget == 0 ? test_hardware().N_CU : ctx.cu_budget;
      const std::vector<std::size_t> feasible = scored_indices(set.rank(p, test_hardware(), ctx, kAll));
      if (feasible.size() <= width) continue;
      std::vector<std::pair<float, std::size_t>> want;
      for (const std::size_t j : feasible) {
        const std::vector<double> t = tw::prior_terms(p, pool[j], usable);
        double sum                  = 0.0;
        for (std::size_t f = 0; f < kTerms; ++f) sum += prior->weights[f] * t[f];
        want.emplace_back(static_cast<float>(sum), j);
      }
      std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
      });
      std::vector<std::size_t> got = scored_indices(set.rank(p, test_hardware(), ctx, 1));
      std::sort(got.begin(), got.end());
      REQUIRE(got.size() == width);
      if (std::fabs(want[width - 1].first - want[width].first) <=
          1e-5f * std::max(1.0f, std::fabs(want[width].first))) {
        ++near_ties;
        continue;
      }
      std::vector<std::size_t> top;
      for (std::size_t j = 0; j < width; ++j) top.push_back(want[j].second);
      std::sort(top.begin(), top.end());
      CHECK(got == top);
      ++strict;
    }
  }
  CHECK(strict > 200);
  CHECK(near_ties < 10);
}

TEST_CASE("a prior of zero weights ranks exactly as none", "[prior][v3]") {
  std::mt19937_64 rng(7);
  const tw::ModelPtr m              = cascade_model(4, false);
  const std::vector<tw::Config> pool = with_repeats(rng, distinct_kernels(rng, 30), 60);
  for (const auto scale : {tw::FirstPassPrior::Scale::StdE, tw::FirstPassPrior::Scale::Unit}) {
    tw::PoolOptions none, zero;
    auto z                = std::make_shared<tw::FirstPassPrior>();
    z->scale_by           = scale;
    zero.first_pass_prior = z;
    const tw::CandidateSet a(m, pool, none), b(m, pool, zero);
    b.prepare();
    for (int i = 0; i < 40; ++i) {
      const tw::Problem p = random_problem(rng);
      tw::ExecutionContext ctx;
      ctx.cu_budget = rng() % 2 == 0 ? 0 : 40;
      for (std::size_t min_scored : {std::size_t{0}, std::size_t{1}, std::size_t{9}, kAll}) {
        const std::vector<tw::Result> want = a.rank(p, test_hardware(), ctx, min_scored);
        CHECK(same_results(b.rank(p, test_hardware(), ctx, min_scored), want));
        CHECK(same_results(b.rank_top(p, test_hardware(), ctx, 3), a.rank_top(p, test_hardware(), ctx, 3)));
        CHECK(same_results(tw::rank_configs(*m, p, test_hardware(), ctx, pool, zero, min_scored), want));
      }
    }
  }
}

TEST_CASE("a prior changes what the cascade keeps, not the scores", "[prior][v3]") {
  std::mt19937_64 rng(31);
  const std::size_t width            = 5;
  const tw::ModelPtr m               = cascade_model(width, false);
  const std::vector<tw::Config> kinds = distinct_kernels(rng, 40);
  const std::vector<tw::Config> pool  = with_repeats(rng, kinds, 90);
  tw::PoolOptions none, generic;
  generic.first_pass_prior = generic_prior();
  const tw::CandidateSet a(m, pool, none), b(m, pool, generic);
  std::size_t changed = 0;
  for (int i = 0; i < 60; ++i) {
    const tw::Problem p              = random_problem(rng);
    const tw::ExecutionContext ctx;
    const std::vector<tw::Result> ra = a.rank(p, test_hardware(), ctx, 1);
    const std::vector<tw::Result> rb = b.rank(p, test_hardware(), ctx, 1);
    REQUIRE(ra.size() == pool.size());
    REQUIRE(rb.size() == pool.size());
    std::vector<double> score(pool.size(), std::nan(""));
    std::set<std::size_t> keys_a, keys_b;
    for (const tw::Result& r : ra)
      if (r.scored) score[r.config_index] = r.score;
    for (const tw::Result& r : rb) {
      if (!r.scored) continue;
      if (!std::isnan(score[r.config_index])) CHECK(score[r.config_index] == r.score);
    }
    for (std::size_t j : scored_indices(ra)) keys_a.insert(j);
    for (std::size_t j : scored_indices(rb)) keys_b.insert(j);
    changed += keys_a != keys_b ? 1 : 0;
    for (std::size_t j = 1; j < rb.size(); ++j)
      if (rb[j].scored) CHECK(rb[j - 1].score >= rb[j].score);
  }
  CHECK(changed > 0);
}

TEST_CASE("a prior ranks alike through every path, with a filter and a cluster bound", "[prior][v3]") {
  std::mt19937_64 rng(99);
  const tw::ModelPtr m               = cascade_model(4, false);
  const std::vector<tw::Config> kinds = distinct_kernels(rng, 25);
  const std::vector<tw::Config> pool  = with_repeats(rng, kinds, 70);
  const auto drops                    = [pool](const tw::Problem& p) {
    std::mt19937_64 r(p.size.m * 1000003u + p.size.n * 7919u + p.size.k);
    std::vector<std::size_t> out;
    for (const tw::Config& c : pool)
      if (r() % 3 == 0) out.push_back(c.index);
    return out;
  };
  struct Drop final : tw::ConfigFilter {
    std::function<std::vector<std::size_t>(const tw::Problem&)> pick;
    void drop(const tw::Problem& p,
              const tw::Hardware&,
              const tw::ExecutionContext&,
              std::vector<std::size_t>& out) const override {
      const std::vector<std::size_t> d = pick(p);
      out.insert(out.end(), d.begin(), d.end());
    }
  };
  auto filter  = std::make_shared<Drop>();
  filter->pick = drops;
  tw::PoolOptions prior_only, both;
  prior_only.first_pass_prior = generic_prior();
  both                        = prior_only;
  both.filter                 = filter;
  const tw::CandidateSet a(m, pool, prior_only), b(m, pool, both);
  a.prepare();
  for (const std::size_t bound : {std::size_t{0}, std::size_t{4}}) {
    tw::Hardware hw      = test_hardware();
    hw.device.wgp_per_se = bound;
    for (int i = 0; i < 30; ++i) {
      const tw::Problem p = random_problem(rng);
      const tw::ExecutionContext ctx;
      for (std::size_t min_scored : {std::size_t{1}, std::size_t{6}, kAll}) {
        CHECK(same_results(a.rank(p, hw, ctx, min_scored),
                           tw::rank_configs(*m, p, hw, ctx, pool, prior_only, min_scored)));
        std::vector<bool> out(pool.size(), false);
        for (std::size_t j : drops(p)) out[j] = true;
        std::vector<std::size_t> kept;
        std::vector<tw::Config> rest;
        for (std::size_t j = 0; j < pool.size(); ++j)
          if (!out[j] && (bound == 0 || static_cast<std::size_t>(pool[j].attributes[0].value *
                                                                 pool[j].attributes[1].value) <= bound)) {
            kept.push_back(j);
            rest.push_back(pool[j]);
          }
        std::vector<tw::Result> want;
        std::vector<bool> scored(pool.size(), false);
        if (!rest.empty())
          for (const tw::Result& r : tw::rank_configs(*m, p, hw, ctx, rest, prior_only, min_scored)) {
            if (!r.scored) break;
            want.push_back(tw::Result{kept[r.config_index], r.score, true});
            scored[kept[r.config_index]] = true;
          }
        for (std::size_t j = 0; j < pool.size(); ++j)
          if (!scored[j]) want.push_back(tw::Result{j, 0.0, false});
        CHECK(same_results(b.rank(p, hw, ctx, min_scored), want));
        if (min_scored != kAll)
          CHECK(same_results(b.rank_top(p, hw, ctx, min_scored), scored_prefix(want, min_scored)));
      }
    }
  }
}

TEST_CASE("int8 first-pass rows change what a cascade keeps, never a kept key's score", "[prior][v3][int8]") {
  std::mt19937_64 rng(17);
  const std::size_t width             = 5;
  const tw::ModelPtr m                = cascade_model(width, false);
  const std::vector<tw::Config> kinds = distinct_kernels(rng, 40);
  const std::vector<tw::Config> pool  = with_repeats(rng, kinds, 90);
  for (const bool with_prior : {false, true}) {
    tw::PoolOptions fp32, int8;
    if (with_prior) fp32.first_pass_prior = generic_prior();
    int8                 = fp32;
    int8.first_pass_rows = tw::FirstPassRows::Int8;
    const tw::CandidateSet a(m, pool, fp32), b(m, pool, int8);
    if (with_prior) b.prepare();
    std::size_t same = 0, compared = 0;
    for (int i = 0; i < 60; ++i) {
      const tw::Problem p = random_problem(rng);
      tw::ExecutionContext ctx;
      ctx.cu_budget                    = rng() % 2 == 0 ? 0 : 40;
      const std::vector<tw::Result> ra = a.rank(p, test_hardware(), ctx, 1);
      const std::vector<tw::Result> rb = b.rank(p, test_hardware(), ctx, 1);
      REQUIRE(ra.size() == pool.size());
      REQUIRE(rb.size() == pool.size());
      std::vector<double> score(pool.size(), std::nan(""));
      for (const tw::Result& r : ra)
        if (r.scored) score[r.config_index] = r.score;
      for (const tw::Result& r : rb) {
        if (!r.scored || std::isnan(score[r.config_index])) continue;
        CHECK(score[r.config_index] == r.score);
        ++compared;
      }
      for (std::size_t j = 1; j < rb.size(); ++j)
        if (rb[j].scored) CHECK(rb[j - 1].score >= rb[j].score);
      const std::vector<std::size_t> ka = scored_indices(ra), kb = scored_indices(rb);
      same += std::set<std::size_t>(ka.begin(), ka.end()) == std::set<std::size_t>(kb.begin(), kb.end()) ? 1 : 0;
      CHECK(same_results(b.rank_top(p, test_hardware(), ctx, 3),
                         scored_prefix(b.rank(p, test_hardware(), ctx, 3), 3)));
    }
    CHECK(same > 0);
    CHECK(compared > 0);
  }
}

TEST_CASE("int8 first-pass rows rank flat embeddings exactly as fp32", "[prior][v3][int8]") {
  std::mt19937_64 rng(8);
  const tw::ModelPtr m               = cascade_model(4, true);
  const std::vector<tw::Config> pool = with_repeats(rng, distinct_kernels(rng, 30), 60);
  tw::PoolOptions fp32, int8;
  fp32.first_pass_prior = generic_prior();
  int8                  = fp32;
  int8.first_pass_rows  = tw::FirstPassRows::Int8;
  const tw::CandidateSet a(m, pool, fp32), b(m, pool, int8);
  for (int i = 0; i < 40; ++i) {
    const tw::Problem p = random_problem(rng);
    const tw::ExecutionContext ctx;
    for (std::size_t min_scored : {std::size_t{1}, std::size_t{9}, kAll})
      CHECK(same_results(b.rank(p, test_hardware(), ctx, min_scored), a.rank(p, test_hardware(), ctx, min_scored)));
  }
}

TEST_CASE("a prior fit for another model is refused", "[prior][v3]") {
  const tw::ModelPtr m         = cascade_model(4, false);
  const tw::ModelInfo info     = tw::describe(*m);
  const std::vector<tw::Config> pool = {make_config(64, 64, 64)};
  auto fits                    = generic_prior();
  fits->catalog                = info.feature_catalog_hash;
  fits->spec_hash              = info.feature_spec_hash;
  std::string why;
  CHECK(tw::first_pass_prior_fits(*m, *fits, &why));
  CHECK(tw::first_pass_prior_fits(*m, *generic_prior(), &why));
  for (int field = 0; field < 4; ++field) {
    auto other = std::make_shared<tw::FirstPassPrior>(*fits);
    if (field == 0) other->catalog = "0000000000000000";
    if (field == 1) other->spec_hash = info.feature_spec_hash + 1;
    if (field == 2) other->trained_keys = info.trained_keys + 7;
    if (field == 3) other->training_data = "sha256:other";
    why.clear();
    CHECK_FALSE(tw::first_pass_prior_fits(*m, *other, &why));
    CHECK_FALSE(why.empty());
    tw::PoolOptions options;
    options.first_pass_prior = other;
    CHECK_THROWS_AS(tw::CandidateSet(m, pool, options), std::invalid_argument);
    CHECK_THROWS_AS(tw::rank_configs(*m, make_problem(64, 64, 64), test_hardware(), tw::ExecutionContext{}, pool,
                                     options, 1),
                    std::invalid_argument);
  }
}
