// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model_impl.hpp"
#include "model_writer.hpp"
#include "test_util.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tw = tilewright;
using namespace tilewright_test;

namespace {

constexpr std::size_t kAll = static_cast<std::size_t>(-1);

// Leaves out of every ranking the configs whose indices `pick` gives for its
// problem.
class PickFilter final : public tw::ConfigFilter {
 public:
  using Pick = std::function<std::vector<std::size_t>(const tw::Problem&)>;
  explicit PickFilter(Pick pick) : pick_(std::move(pick)) {}
  void drop(const tw::Problem& problem,
            const tw::Hardware&,
            const tw::ExecutionContext&,
            std::vector<std::size_t>& dropped) const override {
    const std::vector<std::size_t> out = pick_(problem);
    dropped.insert(dropped.end(), out.begin(), out.end());
  }

 private:
  Pick pick_;
};

// Plans by occupancy and grvw_a, which the view key leaves out, so that the
// configs of one key plan differently; its launch key is their pair.
struct KnobLaunch final : tw::LaunchModel {
  mutable std::vector<std::size_t> planned;  // the indices of the configs planned
  tw::LaunchPlan plan(const tw::Config& c,
                      const tw::Problem& p,
                      const tw::ExecutionContext&) const override {
    planned.push_back(c.index);
    const std::size_t tiles = ((p.size.m + c.mt.m - 1) / c.mt.m) *
                              ((p.size.n + c.mt.n - 1) / c.mt.n) * p.batch;
    tw::LaunchPlan plan;
    plan.dynamic_queue = c.occupancy > 2;
    plan.grid_wgs      = std::max<std::size_t>(1, tiles / c.grvw_a);
    if (c.grvw_a > 1 && tiles % c.grvw_a != 0) plan.partial_reduction = tw::PartialReduction::Tree;
    return plan;
  }
  std::uint64_t launch_key(const tw::Config& c) const override {
    return static_cast<std::uint64_t>(c.occupancy) * 64 + c.grvw_a;
  }
};

const std::vector<AttrSpec>& cluster_spec() {
  static const std::vector<AttrSpec> spec = {{"cluster_dim_x", 1, 0, {}}, {"cluster_dim_y", 1, 0, {}}};
  return spec;
}

std::uint64_t view_hash(const tw::Config& c) {
  std::vector<std::int64_t> v = {static_cast<std::int64_t>(c.mt.m),
                                 static_cast<std::int64_t>(c.mt.n),
                                 static_cast<std::int64_t>(c.mt.k),
                                 static_cast<std::int64_t>(c.mi.m),
                                 static_cast<std::int64_t>(c.mi.n),
                                 static_cast<std::int64_t>(c.mi.k),
                                 c.cache_hints_a,
                                 c.cache_hints_b};
  for (const AttrSpec& a : cluster_spec()) {
    std::int64_t x = a.default_value;
    for (const tw::Attribute& b : c.attributes)
      if (b.name == a.name) x = b.value;
    v.push_back(x);
  }
  std::uint64_t h = 0xCBF29CE484222325ull;
  for (std::int64_t x : v)
    for (int b = 0; b < 8; ++b)
      h = (h ^ static_cast<unsigned char>(static_cast<std::uint64_t>(x) >> (8 * b))) *
          0x100000001B3ull;
  return h;
}

// Kernels that differ in their cluster dims, some cache-hinted.
std::vector<tw::Config> kinds(std::mt19937_64& rng, std::size_t n) {
  const auto below           = [&](std::size_t k) { return static_cast<std::size_t>(rng() % k); };
  const std::size_t tiles[]  = {16, 32, 64, 128, 256};
  const std::size_t depths[] = {32, 64, 128};
  const std::pair<int, int> dims[] = {{1, 1}, {1, 2}, {2, 1}, {2, 2}, {4, 4}, {2, 8}};
  std::vector<tw::Config> out;
  for (std::size_t i = 0; i < n; ++i) {
    tw::Config c = make_config(tiles[below(5)], tiles[below(5)], depths[below(3)]);
    if (below(5) == 0) c.cache_hints_a = below(2) == 0 ? 1 : 4;
    const auto d = dims[below(6)];
    c.attributes = {{"cluster_dim_x", d.first}, {"cluster_dim_y", d.second}, {"unread", 7}};
    out.push_back(c);
  }
  return out;
}

// `n` configs of `kinds`, each with an occupancy and grvw_a of its own, so
// that the keys hold several configs that plan differently; index i.
std::vector<tw::Config> pool_of(std::mt19937_64& rng,
                                const std::vector<tw::Config>& kinds,
                                std::size_t n) {
  std::vector<tw::Config> out;
  for (std::size_t i = 0; i < n; ++i) {
    tw::Config c = kinds[rng() % kinds.size()];
    c.occupancy  = 1 + static_cast<int>(rng() % 3);
    c.grvw_a     = std::size_t{1} << (rng() % 3);
    c.index      = i;
    out.push_back(c);
  }
  return out;
}

// What a ranking of `pool` that leaves out the configs `out` flags must give:
// `rank` of the pool without them, mapped back, and every other config
// unscored in input order.
template <class Rank>
std::vector<tw::Result> expected_without(const std::vector<tw::Config>& pool,
                                         const std::vector<bool>& out,
                                         Rank rank) {
  std::vector<std::size_t> kept;
  std::vector<tw::Config> rest;
  for (std::size_t i = 0; i < pool.size(); ++i)
    if (!out[i]) {
      kept.push_back(i);
      rest.push_back(pool[i]);
    }
  std::vector<tw::Result> result;
  std::vector<bool> scored(pool.size(), false);
  if (!rest.empty())
    for (const tw::Result& r : rank(rest, kept)) {
      if (!r.scored) break;
      result.push_back(tw::Result{kept[r.config_index], r.score, true});
      scored[kept[r.config_index]] = true;
    }
  for (std::size_t i = 0; i < pool.size(); ++i)
    if (!scored[i]) result.push_back(tw::Result{i, 0.0, false});
  return result;
}

// A drop set for `p`, a function of the problem alone: about a third of the
// configs of `pool`, by index, every config of some keys and the first of
// others.
std::vector<std::size_t> drops_for(const tw::Problem& p, const std::vector<tw::Config>& pool) {
  std::mt19937_64 rng(p.size.m * 1000003u + p.size.n * 7919u + p.size.k);
  std::vector<std::size_t> out;
  for (const tw::Config& c : pool)
    if (rng() % 3 == 0) out.push_back(c.index);
  if (!out.empty()) out.push_back(out.front());  // repeated
  return out;
}

tw::Problem random_problem(std::mt19937_64& rng) {
  const auto below = [&](std::size_t k) { return static_cast<std::size_t>(rng() % k); };
  return make_problem(1 + below(6000), 1 + below(6000), 1 + below(6000), below(4) == 0 ? 2 : 1);
}

}  // namespace

TEST_CASE("a filtered ranking ranks the pool without the configs it leaves out",
          "[filter][v3]") {
  std::mt19937_64 rng(19);
  // Variants: cascade or none, the whitelist tier or none, launch keys, the
  // trained-key gate.
  for (int variant = 0; variant < 16; ++variant) {
    const std::vector<tw::Config> base = kinds(rng, 6 + rng() % 10);
    ModelSpec spec                     = as_v3(grid_model(), cluster_spec());
    spec.v3_cascade_keys               = variant % 2 == 0 ? 3 : 0;
    if ((variant & 2) != 0) spec.v3_serving_flags |= 0x08;
    if ((variant & 4) != 0) spec.v3_serving_flags |= 0x10;
    if ((variant & 8) != 0) {
      spec.v3_serving_flags |= 0x80;
      for (std::size_t i = 0; i < base.size(); i += 2) spec.trained_keys.push_back(view_hash(base[i]));
      std::sort(spec.trained_keys.begin(), spec.trained_keys.end());
      spec.trained_keys.erase(std::unique(spec.trained_keys.begin(), spec.trained_keys.end()),
                              spec.trained_keys.end());
    }
    for (CellSpec& cell : spec.cells) {
      if (cell.seed % 3 == 0) cell.signatures = {{64, 64, 64, 16, 16, 32, 0, 0}};
      if (cell.seed % 4 == 1) cell.view_key_hashes = {view_hash(base[0]), view_hash(base[1])};
      std::sort(cell.view_key_hashes.begin(), cell.view_key_hashes.end());
    }
    const tw::ModelPtr m = load_spec(spec);
    const auto launch    = std::make_shared<KnobLaunch>();
    for (int round = 0; round < 3; ++round) {
      std::vector<tw::Config> pool = pool_of(rng, base, 8 + rng() % 40);
      pool.push_back(make_config(64, 64, 64));
      pool.back().index        = pool.size() - 1;
      tw::PoolOptions plain    = {tw::TieBreak::PoolOrder, launch};
      tw::PoolOptions filtered = plain;
      filtered.filter =
          std::make_shared<PickFilter>([pool](const tw::Problem& p) { return drops_for(p, pool); });
      const tw::CandidateSet set(m, pool, filtered);
      if (round == 1) set.prepare();
      for (int i = 0; i < 12; ++i) {
        const tw::Problem p = random_problem(rng);
        std::vector<bool> out(pool.size(), false);
        for (std::size_t index : drops_for(p, pool)) out[index] = true;
        tw::ExecutionContext ctx;
        ctx.cu_budget = rng() % 2 == 0 ? 0 : 32;
        for (std::size_t min_scored : {std::size_t{0}, std::size_t{1}, std::size_t{5}, kAll}) {
          const std::vector<tw::Result> want =
              expected_without(pool, out, [&](const std::vector<tw::Config>& rest, const auto&) {
                return tw::rank_configs(*m, p, test_hardware(), ctx, rest, plain, min_scored);
              });
          CHECK(same_results(set.rank(p, test_hardware(), ctx, min_scored), want));
          CHECK(same_results(set.rank_top(p, test_hardware(), ctx, min_scored),
                             scored_prefix(want, min_scored)));
          CHECK(same_results(
              tw::rank_configs(*m, p, test_hardware(), ctx, pool, filtered, min_scored), want));
        }
      }
    }
  }
}

TEST_CASE("a filtered ranking orders ties by the prior of the configs it keeps", "[filter][v3]") {
  std::mt19937_64 rng(77);
  const std::vector<tw::Config> base = kinds(rng, 8);
  ModelSpec spec                     = as_v3(grid_model(), cluster_spec());
  spec.v3_cascade_keys               = 4;
  const tw::ModelPtr m               = load_spec(spec);
  const std::vector<tw::Config> pool = pool_of(rng, base, 40);
  std::vector<double> prior;
  for (std::size_t i = 0; i < pool.size(); ++i) prior.push_back(static_cast<double>(rng() % 5));
  tw::PoolOptions plain{tw::TieBreak::Prior};
  tw::PoolOptions filtered = plain;
  filtered.filter =
      std::make_shared<PickFilter>([pool](const tw::Problem& p) { return drops_for(p, pool); });
  const tw::CandidateSet set(m, pool, filtered);
  for (int i = 0; i < 20; ++i) {
    const tw::Problem p = random_problem(rng);
    std::vector<bool> out(pool.size(), false);
    for (std::size_t index : drops_for(p, pool)) out[index] = true;
    const tw::ExecutionContext ctx;
    const std::vector<tw::Result> want = expected_without(
        pool, out, [&](const std::vector<tw::Config>& rest, const std::vector<std::size_t>& kept) {
          std::vector<double> sub;
          for (std::size_t k : kept) sub.push_back(prior[k]);
          return tw::rank_configs(*m, p, test_hardware(), ctx, rest, plain, kAll, &sub);
        });
    CHECK(same_results(set.rank(p, test_hardware(), ctx, kAll, &prior), want));
  }
}

TEST_CASE("a filter names configs by their index, also in a cluster-fit pool", "[filter][v3]") {
  std::mt19937_64 rng(5);
  const std::vector<tw::Config> base = kinds(rng, 10);
  ModelSpec spec                     = as_v3(grid_model(), cluster_spec());
  spec.v3_cascade_keys               = 3;
  const tw::ModelPtr m               = load_spec(spec);
  std::vector<tw::Config> pool       = pool_of(rng, base, 50);
  // Indices that are not positions.
  for (std::size_t i = 0; i < pool.size(); ++i) pool[i].index = 1000 + (i * 37) % pool.size();
  const auto drops = [pool](const tw::Problem& p) {
    std::vector<std::size_t> out = drops_for(p, pool);
    out.push_back(7);  // no config has it
    return out;
  };
  tw::PoolOptions filtered;
  filtered.filter = std::make_shared<PickFilter>(drops);
  const tw::CandidateSet set(m, pool, filtered);
  for (const std::size_t bound : {std::size_t{0}, std::size_t{4}}) {
    tw::Hardware hw         = test_hardware();
    hw.device.wgp_per_se    = bound;
    for (int i = 0; i < 15; ++i) {
      const tw::Problem p = random_problem(rng);
      std::vector<bool> out(pool.size(), false);
      const std::vector<std::size_t> named = drops(p);
      for (std::size_t j = 0; j < pool.size(); ++j) {
        const std::int64_t x = pool[j].attributes[0].value, y = pool[j].attributes[1].value;
        out[j] = std::find(named.begin(), named.end(), pool[j].index) != named.end() ||
                 (bound != 0 && static_cast<std::size_t>(x * y) > bound);
      }
      const tw::ExecutionContext ctx;
      const std::vector<tw::Result> want =
          expected_without(pool, out, [&](const std::vector<tw::Config>& rest, const auto&) {
            return tw::rank_configs(*m, p, hw, ctx, rest, kAll);
          });
      CHECK(same_results(set.rank(p, hw, ctx, kAll), want));
      CHECK(same_results(set.rank_top(p, hw, ctx, 3), scored_prefix(want, 3)));
      CHECK(same_results(tw::rank_configs(*m, p, hw, ctx, pool, filtered, kAll), want));
    }
  }
}

TEST_CASE("a filter that leaves nothing out ranks exactly as no filter", "[filter][v3]") {
  std::mt19937_64 rng(11);
  const std::vector<tw::Config> base = kinds(rng, 8);
  ModelSpec spec                     = as_v3(grid_model(), cluster_spec());
  spec.v3_cascade_keys               = 3;
  const tw::ModelPtr m               = load_spec(spec);
  const std::vector<tw::Config> pool = pool_of(rng, base, 30);
  tw::PoolOptions none;
  none.launch = std::make_shared<KnobLaunch>();
  tw::PoolOptions empty = none, unknown = none;
  empty.filter = std::make_shared<PickFilter>([](const tw::Problem&) { return std::vector<std::size_t>{}; });
  unknown.filter = std::make_shared<PickFilter>([](const tw::Problem&) { return std::vector<std::size_t>{999, 1u << 30}; });
  const tw::CandidateSet a(m, pool, none), b(m, pool, empty), c(m, pool, unknown);
  for (int i = 0; i < 20; ++i) {
    const tw::Problem p = random_problem(rng);
    const tw::ExecutionContext ctx;
    for (std::size_t min_scored : {std::size_t{1}, kAll}) {
      const std::vector<tw::Result> want = a.rank(p, test_hardware(), ctx, min_scored);
      CHECK(same_results(b.rank(p, test_hardware(), ctx, min_scored), want));
      CHECK(same_results(c.rank(p, test_hardware(), ctx, min_scored), want));
    }
  }
}

TEST_CASE("a key is planned and served with its first config left in", "[filter][v3][launch]") {
  ModelSpec spec       = as_v3(grid_model(), cluster_spec());
  const tw::ModelPtr m = load_spec(spec);
  std::vector<tw::Config> pool;
  for (int occupancy : {1, 2, 3}) {
    tw::Config c = make_config(64, 64, 64);
    c.occupancy  = occupancy;
    c.index      = pool.size();
    pool.push_back(c);
  }
  pool.push_back(make_config(128, 64, 64));
  pool.back().index = 3;
  const auto launch = std::make_shared<KnobLaunch>();
  tw::PoolOptions options{tw::TieBreak::PoolOrder, launch};
  options.filter = std::make_shared<PickFilter>([](const tw::Problem&) { return std::vector<std::size_t>{0}; });
  const tw::CandidateSet set(m, pool, options);
  const tw::Problem p = make_problem(1000, 1000, 1000);
  launch->planned.clear();
  const std::vector<tw::Result> r = set.rank(p, test_hardware(), tw::ExecutionContext{}, kAll);
  CHECK(std::find(launch->planned.begin(), launch->planned.end(), 0u) == launch->planned.end());
  CHECK(std::find(launch->planned.begin(), launch->planned.end(), 1u) != launch->planned.end());
  REQUIRE(r.size() == pool.size());
  CHECK_FALSE(r.back().scored);
  CHECK(r.back().config_index == 0);
  CHECK(scored_indices(r).size() == 3);
}

#if TW_LEVER_MEMO
TEST_CASE("the memo answers no ranking that leaves configs out", "[filter][v3][levers]") {
  ModelSpec spec = as_v3(grid_model(), cluster_spec());
  for (CellSpec& cell : spec.cells) cell.signatures = {{64, 64, 64, 16, 16, 32, 0, 0}};
  const tw::ModelPtr m = load_spec(spec);
  std::vector<tw::Config> pool;
  for (int occupancy : {1, 2}) {
    tw::Config c = make_config(64, 64, 64);
    c.occupancy  = occupancy;
    c.index      = pool.size();
    pool.push_back(c);
  }
  tw::PoolOptions cut, keep;
  cut.filter  = std::make_shared<PickFilter>([](const tw::Problem&) { return std::vector<std::size_t>{0}; });
  keep.filter = std::make_shared<PickFilter>([](const tw::Problem&) { return std::vector<std::size_t>{}; });
  const tw::CandidateSet filtered(m, pool, cut), unfiltered(m, pool, keep);
  const tw::Problem p = make_problem(512, 512, 512);
  const tw::ExecutionContext ctx;
  const std::uint64_t before = tw::detail::memo_counts().replays;
  const std::vector<tw::Result> first = filtered.rank(p, test_hardware(), ctx, 1);
  CHECK(same_results(filtered.rank(p, test_hardware(), ctx, 1), first));
  CHECK(tw::detail::memo_counts().replays == before);
  unfiltered.rank(p, test_hardware(), ctx, 1);
  unfiltered.rank(p, test_hardware(), ctx, 1);
  CHECK(tw::detail::memo_counts().replays == before + 1);
}
#endif

namespace {

// `h` as a cell veto file spells a view-key hash: 16 lowercase hex digits.
std::string hex16(std::uint64_t h) {
  char text[17];
  std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(h));
  return text;
}

// A cell veto of about a third of the cells of `m`, each naming about a third
// of the keys of `kinds` and a hash no key has.
std::shared_ptr<tw::CellVeto> some_veto(std::mt19937_64& rng,
                                        const tw::Model& m,
                                        const std::vector<tw::Config>& kinds) {
  auto veto = std::make_shared<tw::CellVeto>();
  for (std::size_t c = 0; c < tw::describe(m).n_cells; ++c) {
    if (rng() % 3 != 0) continue;
    std::vector<std::uint64_t> hashes = {c + 1};
    for (const tw::Config& k : kinds)
      if (rng() % 3 == 0) hashes.push_back(view_hash(k));
    std::sort(hashes.begin(), hashes.end());
    hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
    veto->cells.emplace_back(tw::cell_label(m, static_cast<int>(c)), std::move(hashes));
  }
  return veto;
}

// Which configs of `pool` `veto` names for the cell `p` reaches in `m`.
std::vector<bool> vetoed_for(const tw::Model& m,
                             const tw::CellVeto& veto,
                             const std::vector<tw::Config>& pool,
                             const tw::Problem& p) {
  std::vector<bool> out(pool.size(), false);
  const std::string label = tw::cell_label(m, tw::route(m, p));
  for (const auto& cell : veto.cells) {
    if (cell.first != label) continue;
    for (std::size_t j = 0; j < pool.size(); ++j)
      out[j] = std::binary_search(cell.second.begin(), cell.second.end(), view_hash(pool[j]));
  }
  return out;
}

}  // namespace

TEST_CASE("cell veto files", "[filter][veto]") {
  const std::string good =
      "# a comment\n"
      "\n"
      "tilewright_cell_veto 1\n"
      "catalog b8b9f4a518add96f\n"
      "spec_hash 4242\n"
      "trained_keys 321\n"
      "training_data sha256:abc\n"
      "cell Large|Large|LargeK|Bnone " + hex16(768) + " " + hex16(32) + " " + hex16(768) + "\n"
      "  cell Small|Large|SmallK|B2 " + hex16(1) + "\n";
  std::string error;
  const auto v = tw::parse_cell_veto(good, &error);
  REQUIRE(v);
  REQUIRE(v->cells.size() == 2);
  CHECK(v->cells[0].first == "Large|Large|LargeK|Bnone");
  CHECK(v->cells[0].second == std::vector<std::uint64_t>{32, 768});
  CHECK(v->cells[1].first == "Small|Large|SmallK|B2");
  CHECK(v->cells[1].second == std::vector<std::uint64_t>{1});
  CHECK(v->catalog == "b8b9f4a518add96f");
  CHECK(v->spec_hash == 4242u);
  CHECK(v->trained_keys == 321);
  CHECK(v->training_data == "sha256:abc");
  const auto bare = tw::parse_cell_veto("tilewright_cell_veto 1\n", &error);
  REQUIRE(bare);
  CHECK(bare->cells.empty());
  CHECK(bare->catalog.empty());
  CHECK(bare->spec_hash == 0u);
  const std::string head = "tilewright_cell_veto 1\n";
  const std::string one  = hex16(1);
  for (const std::string& bad : {std::string(),
                                 "cell A " + one + "\n",
                                 std::string("tilewright_cell_veto 2\n"),
                                 head + "cell A\n",
                                 head + "cell A " + one + "\ncell A " + hex16(2) + "\n",
                                 head + "cell A " + one.substr(0, 15) + "A\n",
                                 head + "cell A " + one.substr(1) + "\n",
                                 head + "cell A 0" + one + "\n",
                                 head + "cell A " + one.substr(0, 15) + "g\n",
                                 head + "catalog a b\n",
                                 head + "catalog a\ncatalog b\n",
                                 head + "spec_hash -1\n",
                                 head + "trained_keys many\n",
                                 head + "weight log_tile_fit 1\n",
                                 head + "bias 3\n"}) {
    error.clear();
    CHECK_FALSE(tw::parse_cell_veto(bad, &error));
    CHECK(error.rfind("line ", 0) == 0);
  }
  const std::filesystem::path file = std::filesystem::temp_directory_path() / "tw_test_veto.tilewright.veto";
  write_text(file, good);
  const auto loaded = tw::load_cell_veto(file.string(), &error);
  REQUIRE(loaded);
  CHECK(loaded->cells == v->cells);
  std::filesystem::remove(file);
  error.clear();
  CHECK_FALSE(tw::load_cell_veto(file.string(), &error));
  CHECK(error.find("cannot read") != std::string::npos);
}

TEST_CASE("a cell veto fits the model it was built for", "[filter][veto][v3]") {
  ModelSpec spec = as_v3(grid_model(), cluster_spec());
  spec.v3_serving_flags |= 0x80;
  spec.trained_keys        = {11, 22, 33};
  spec.provenance          = {{"training_data_hash", "sha256:synthetic"}};
  const tw::ModelPtr m     = load_spec(spec);
  const tw::ModelInfo info = tw::describe(*m);
  REQUIRE(info.trained_keys == 3);
  REQUIRE(info.provenance.training_data_hash == "sha256:synthetic");
  tw::CellVeto fits;
  fits.catalog       = info.feature_catalog_hash;
  fits.spec_hash     = info.feature_spec_hash;
  fits.trained_keys  = info.trained_keys;
  fits.training_data = info.provenance.training_data_hash;
  fits.cells         = {{tw::cell_label(*m, 0), {1}}, {tw::cell_label(*m, 5), {2, 3}}};
  const std::vector<tw::Config> pool = {make_config(64, 64, 64)};
  std::string why;
  CHECK(tw::cell_veto_fits(*m, fits, &why));
  CHECK(tw::cell_veto_fits(*m, tw::CellVeto{}, &why));
  CHECK(tw::cell_veto_filter(m, std::make_shared<tw::CellVeto>(fits), pool));
  for (int field = 0; field < 5; ++field) {
    tw::CellVeto other = fits;
    if (field == 0) other.catalog = "0000000000000000";
    if (field == 1) other.spec_hash = info.feature_spec_hash + 1;
    if (field == 2) other.trained_keys = info.trained_keys + 7;
    if (field == 3) other.training_data = "sha256:other";
    if (field == 4) other.cells.emplace_back("no-such-cell", std::vector<std::uint64_t>{1});
    why.clear();
    CHECK_FALSE(tw::cell_veto_fits(*m, other, &why));
    CHECK_FALSE(why.empty());
    CHECK_THROWS_AS(tw::cell_veto_filter(m, std::make_shared<tw::CellVeto>(other), pool),
                    std::invalid_argument);
  }
  const auto veto = std::make_shared<tw::CellVeto>(fits);
  CHECK_THROWS_AS(tw::cell_veto_filter(nullptr, veto, pool), std::invalid_argument);
  CHECK_THROWS_AS(tw::cell_veto_filter(m, nullptr, pool), std::invalid_argument);
  // An MLREC_v2 model has no view keys a veto could name.
  const tw::ModelPtr v2 = load_spec(grid_model());
  tw::CellVeto unbound;
  unbound.cells = {{tw::cell_label(*v2, 0), {1}}};
  CHECK(tw::cell_veto_fits(*v2, unbound, &why));
  CHECK_THROWS_AS(tw::cell_veto_filter(v2, std::make_shared<tw::CellVeto>(unbound), pool),
                  std::invalid_argument);
  tw::Config twice = make_config(64, 64, 64);
  twice.attributes = {{"cluster_dim_x", 1}, {"cluster_dim_x", 2}};
  CHECK_THROWS_AS(tw::cell_veto_filter(m, veto, {twice}), std::invalid_argument);
}

TEST_CASE("a cell veto leaves out every config of the keys it names, in the cells it names",
          "[filter][veto][v3]") {
  std::mt19937_64 rng(31);
  const tw::ModelPtr m     = load_spec(as_v3(grid_model(), cluster_spec()));
  const tw::ModelPtr other = load_spec(as_v3(grid_model(), cluster_spec()));
  const std::vector<tw::Config> base = kinds(rng, 12);
  std::vector<tw::Config> pool       = pool_of(rng, base, 60);
  // Indices that are not positions.
  for (std::size_t i = 0; i < pool.size(); ++i) pool[i].index = 500 + 3 * i;
  const auto veto   = some_veto(rng, *m, base);
  const auto filter = tw::cell_veto_filter(m, veto, pool);
  CHECK(filter->by_cell());
  std::size_t named = 0;
  for (std::size_t c = 0; c < tw::describe(*m).n_cells; ++c) {
    std::vector<std::size_t> want;
    for (const auto& cell : veto->cells)
      if (cell.first == tw::cell_label(*m, static_cast<int>(c)))
        for (const tw::Config& k : pool)
          if (std::binary_search(cell.second.begin(), cell.second.end(), view_hash(k)))
            want.push_back(k.index);
    std::sort(want.begin(), want.end());
    std::vector<std::size_t> got, none;
    filter->cell_drops(*m, static_cast<int>(c), got);
    CHECK(got == want);
    filter->cell_drops(*other, static_cast<int>(c), none);
    CHECK(none.empty());
    named += want.size();
  }
  CHECK(named > 0);
  for (int i = 0; i < 50; ++i) {
    const tw::Problem p = random_problem(rng);
    std::vector<std::size_t> dropped, want;
    filter->drop(p, test_hardware(), tw::ExecutionContext{}, dropped);
    filter->cell_drops(*m, tw::route(*m, p), want);
    CHECK(dropped == want);
  }
}

TEST_CASE("a cell veto never scores a key it names and ranks alike through every path",
          "[filter][veto][v3]") {
  std::mt19937_64 rng(23);
  std::size_t left_out = 0, compared = 0;
  // Variants: cascade or none, the whitelist tier or none, launch keys, the
  // trained-key gate. Without a whitelist tier and the gate, whose fallbacks
  // still count the keys a veto names, the veto ranks as the pool without the
  // configs it names.
  for (int variant = 0; variant < 16; ++variant) {
    const bool as_without = (variant & 2) != 0 && (variant & 8) == 0;
    const std::vector<tw::Config> base = kinds(rng, 6 + rng() % 10);
    ModelSpec spec                     = as_v3(grid_model(), cluster_spec());
    spec.v3_cascade_keys               = variant % 2 == 0 ? 3 : 0;
    if ((variant & 2) != 0) spec.v3_serving_flags |= 0x08;
    if ((variant & 4) != 0) spec.v3_serving_flags |= 0x10;
    if ((variant & 8) != 0) {
      spec.v3_serving_flags |= 0x80;
      for (std::size_t i = 0; i < base.size(); i += 2) spec.trained_keys.push_back(view_hash(base[i]));
      std::sort(spec.trained_keys.begin(), spec.trained_keys.end());
      spec.trained_keys.erase(std::unique(spec.trained_keys.begin(), spec.trained_keys.end()),
                              spec.trained_keys.end());
    }
    for (CellSpec& cell : spec.cells) {
      if (cell.seed % 3 == 0) cell.signatures = {{64, 64, 64, 16, 16, 32, 0, 0}};
      if (cell.seed % 4 == 1) cell.view_key_hashes = {view_hash(base[0]), view_hash(base[1])};
      std::sort(cell.view_key_hashes.begin(), cell.view_key_hashes.end());
    }
    const tw::ModelPtr m = load_spec(spec);
    const auto launch    = std::make_shared<KnobLaunch>();
    for (int round = 0; round < 3; ++round) {
      std::vector<tw::Config> pool = pool_of(rng, base, 8 + rng() % 40);
      pool.push_back(make_config(64, 64, 64));
      pool.back().index      = pool.size() - 1;
      const auto veto        = some_veto(rng, *m, base);
      tw::PoolOptions plain  = {tw::TieBreak::PoolOrder, launch};
      tw::PoolOptions vetoed = plain;
      vetoed.filter          = tw::cell_veto_filter(m, veto, pool);
      const tw::CandidateSet set(m, pool, vetoed);
      if (round == 1) set.prepare();
      for (int i = 0; i < 12; ++i) {
        const tw::Problem p         = random_problem(rng);
        const std::vector<bool> out = vetoed_for(*m, *veto, pool, p);
        left_out += static_cast<std::size_t>(std::count(out.begin(), out.end(), true));
        tw::ExecutionContext ctx;
        ctx.cu_budget = rng() % 2 == 0 ? 0 : 32;
        for (std::size_t min_scored : {std::size_t{0}, std::size_t{1}, std::size_t{5}, kAll}) {
          const std::vector<tw::Result> got = set.rank(p, test_hardware(), ctx, min_scored);
          CHECK(same_results(
              got, tw::rank_configs(*m, p, test_hardware(), ctx, pool, vetoed, min_scored)));
          CHECK(same_results(set.rank_top(p, test_hardware(), ctx, min_scored),
                             scored_prefix(got, min_scored)));
          for (const std::size_t j : scored_indices(got)) CHECK_FALSE(out[j]);
          if (!as_without) continue;
          CHECK(same_results(
              got, expected_without(pool, out, [&](const std::vector<tw::Config>& rest, const auto&) {
                return tw::rank_configs(*m, p, test_hardware(), ctx, rest, plain, min_scored);
              })));
          ++compared;
        }
      }
    }
  }
  CHECK(left_out > 0);
  CHECK(compared > 0);
}

TEST_CASE("the keys a cell veto names still decide the tiers of a cell, not its fallbacks",
          "[filter][veto][v3]") {
  // One key, 64x64x64, is the whitelist of every cell (or, with the gate, the
  // one trained key), beside two others. A filter that drops its configs
  // leaves the cell to fall back to the other keys; a veto of the key leaves
  // it in the tier, so the cell ranks no other key in its place: with the
  // whitelist, tier 2 still joins once min_scored exceeds what the whitelist
  // keeps; with the gate, no untrained key joins.
  std::vector<tw::Config> pool = {make_config(64, 64, 64), make_config(128, 64, 64),
                                  make_config(64, 128, 64)};
  for (std::size_t i = 0; i < pool.size(); ++i) pool[i].index = i;
  const tw::Problem p = make_problem(1000, 1000, 1000);
  const tw::ExecutionContext ctx;
  for (const bool gate : {false, true}) {
    ModelSpec spec = as_v3(grid_model(), cluster_spec());
    if (gate) {
      spec.v3_serving_flags |= 0x88;
      spec.trained_keys = {view_hash(pool[0])};
    } else {
      for (CellSpec& cell : spec.cells) cell.view_key_hashes = {view_hash(pool[0])};
    }
    const tw::ModelPtr m = load_spec(spec);
    auto veto            = std::make_shared<tw::CellVeto>();
    veto->cells          = {{tw::cell_label(*m, tw::route(*m, p)), {view_hash(pool[0])}}};
    tw::PoolOptions vetoed, dropped;
    vetoed.filter  = tw::cell_veto_filter(m, veto, pool);
    dropped.filter = std::make_shared<PickFilter>(
        [](const tw::Problem&) { return std::vector<std::size_t>{0}; });
    const tw::CandidateSet a(m, pool, vetoed), d(m, pool, dropped);
    for (std::size_t min_scored : {std::size_t{0}, std::size_t{1}, kAll}) {
      const std::vector<tw::Result> r = a.rank(p, test_hardware(), ctx, min_scored);
      CHECK(same_results(r, tw::rank_configs(*m, p, test_hardware(), ctx, pool, vetoed, min_scored)));
      CHECK(scored_indices(d.rank(p, test_hardware(), ctx, min_scored)).size() == 2);
      const std::vector<std::size_t> scored = scored_indices(r);
      if (gate || min_scored == 0)
        CHECK(scored.empty());
      else
        CHECK(same_results(r, d.rank(p, test_hardware(), ctx, min_scored)));
    }
  }
}

TEST_CASE("with a prior and int8 rows, a cell veto never scores a key it names and ranks alike "
          "through every path",
          "[filter][veto][v3]") {
  std::mt19937_64 rng(37);
  ModelSpec spec       = as_v3(grid_model(), cluster_spec());
  spec.v3_cascade_keys = 4;
  const tw::ModelPtr m               = load_spec(spec);
  const std::vector<tw::Config> base = kinds(rng, 30);
  const std::vector<tw::Config> pool = pool_of(rng, base, 90);
  const auto veto                    = some_veto(rng, *m, base);
  std::size_t left_out = 0, compared = 0;
  for (const auto scale : {tw::FirstPassPrior::Scale::StdE, tw::FirstPassPrior::Scale::Unit}) {
    auto prior = std::make_shared<tw::FirstPassPrior>();
    std::uniform_real_distribution<double> w(-4.0, 7.0);
    for (double& x : prior->weights) x = w(rng);
    prior->scale_by = scale;
    tw::PoolOptions plain;
    plain.first_pass_prior = prior;
    tw::PoolOptions both   = plain;
    both.filter            = tw::cell_veto_filter(m, veto, pool);
    tw::PoolOptions int8   = both;
    int8.first_pass_rows   = tw::FirstPassRows::Int8;
    const tw::CandidateSet whole(m, pool, plain), a(m, pool, both), b(m, pool, int8);
    if (scale == tw::FirstPassPrior::Scale::Unit) a.prepare();
    for (int i = 0; i < 40; ++i) {
      const tw::Problem p = random_problem(rng);
      tw::ExecutionContext ctx;
      ctx.cu_budget               = rng() % 2 == 0 ? 0 : 40;
      const std::vector<bool> out = vetoed_for(*m, *veto, pool, p);
      left_out += static_cast<std::size_t>(std::count(out.begin(), out.end(), true));
      std::vector<double> full(pool.size(), std::nan(""));
      for (const tw::Result& r : whole.rank(p, test_hardware(), ctx, kAll))
        if (r.scored) full[r.config_index] = r.score;
      for (std::size_t min_scored : {std::size_t{1}, std::size_t{6}, kAll}) {
        const std::vector<tw::Result> ra = a.rank(p, test_hardware(), ctx, min_scored);
        const std::vector<tw::Result> rb = b.rank(p, test_hardware(), ctx, min_scored);
        CHECK(same_results(ra, tw::rank_configs(*m, p, test_hardware(), ctx, pool, both, min_scored)));
        // With the unit scale the first pass reads no spread, so the veto
        // ranks as the pool without the configs it names.
        if (scale == tw::FirstPassPrior::Scale::Unit)
          CHECK(same_results(
              ra, expected_without(pool, out, [&](const std::vector<tw::Config>& rest, const auto&) {
                return tw::rank_configs(*m, p, test_hardware(), ctx, rest, plain, min_scored);
              })));
        for (const std::vector<tw::Result>* ranked : {&ra, &rb})
          for (const tw::Result& r : *ranked) {
            if (!r.scored) continue;
            CHECK_FALSE(out[r.config_index]);
            if (std::isnan(full[r.config_index])) continue;
            CHECK(r.score == full[r.config_index]);
            ++compared;
          }
        if (min_scored != kAll)
          CHECK(same_results(b.rank_top(p, test_hardware(), ctx, min_scored),
                             scored_prefix(rb, min_scored)));
      }
    }
  }
  CHECK(left_out > 0);
  CHECK(compared > 0);
}
