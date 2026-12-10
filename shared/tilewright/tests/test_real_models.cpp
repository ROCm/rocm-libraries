// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Loads every shipped model under TILEWRIGHT_TEST_WEIGHTS_DIR (the weights, whose
// <arch>/<subtree> directories hold them); pointer files are skipped.

#include "features.hpp"
#include "test_util.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef TILEWRIGHT_TEST_WEIGHTS_DIR
#define TILEWRIGHT_TEST_WEIGHTS_DIR ""
#endif
#ifndef TILEWRIGHT_TEST_KERNELS
#define TILEWRIGHT_TEST_KERNELS ""
#endif

namespace tw = tilewright;
namespace fs = std::filesystem;
using namespace tilewright_test;

namespace {

bool is_lfs_pointer(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  char head[40] = {};
  f.read(head, sizeof head);
  return std::strncmp(head, "version https://git-lfs.github.com/spec/", 40) == 0;
}

std::vector<fs::path> shipped_models(std::size_t* pointers) {
  std::vector<fs::path> out;
  *pointers = 0;
  const fs::path root(TILEWRIGHT_TEST_WEIGHTS_DIR);
  std::error_code ec;
  if (root.empty() || !fs::is_directory(root, ec)) return out;
  for (const auto& e : fs::recursive_directory_iterator(root)) {
    const std::string name = e.path().filename().string();
    if (!e.is_regular_file() || name.size() < 15 ||
        name.compare(name.size() - 15, 15, ".tilewright.bin") != 0)
      continue;
    if (is_lfs_pointer(e.path()))
      ++*pointers;
    else
      out.push_back(e.path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

// Kernel pool of real Tensile kernel parameters (tests/data/sample_kernels.tsv).
std::vector<tw::Config> sample_pool() {
  std::vector<tw::Config> pool;
  std::ifstream in(TILEWRIGHT_TEST_KERNELS);
  std::string line;
  bool in_configs = false;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream s(line);
    if (line.rfind("NCONFIGS", 0) == 0) {
      in_configs = true;
      continue;
    }
    if (!in_configs) continue;
    long v[12];
    for (long& x : v) s >> x;
    if (!s) continue;
    tw::Config c = make_config(static_cast<std::size_t>(v[0]),
                               static_cast<std::size_t>(v[1]),
                               static_cast<std::size_t>(v[2]),
                               static_cast<std::size_t>(v[3]),
                               static_cast<std::size_t>(v[4]),
                               static_cast<std::size_t>(v[5]),
                               static_cast<int>(v[7]),
                               static_cast<int>(v[8]),
                               static_cast<int>(std::max(1L, v[6])));
    c.grvw_a     = static_cast<std::size_t>(std::max(1L, v[9]));
    c.grvw_b     = static_cast<std::size_t>(std::max(1L, v[10]));
    c.gwvw_d     = static_cast<std::size_t>(std::max(1L, v[11]));
    c.index      = pool.size();
    pool.push_back(c);
  }
  return pool;
}

std::vector<tw::Config> synthetic_pool() {
  std::vector<tw::Config> pool;
  for (std::size_t mt_m : {32, 64, 128, 256})
    for (std::size_t mt_n : {32, 64, 128, 256})
      for (std::size_t mt_k : {32, 64})
        for (const tw::Dim3& mi :
             {tw::Dim3{16, 16, 32}, tw::Dim3{16, 16, 128}, tw::Dim3{32, 32, 64}})
          for (int ch : {0, 4}) {
            tw::Config c = make_config(mt_m, mt_n, mt_k, mi.m, mi.n, mi.k, ch, 0);
            c.index      = pool.size();
            pool.push_back(c);
          }
  return pool;
}

// The launch model a shipped model names in its provenance. The engine holds
// no framework's launch rule, so every config gets the default plan and launch
// key 0; a candidate set refuses a model that names one when it has none.
struct ShippedLaunch final : tw::LaunchModel {
  explicit ShippedLaunch(std::string name) : name(std::move(name)) {}
  std::string name;
  tw::LaunchPlan plan(const tw::Config&,
                      const tw::Problem&,
                      const tw::ExecutionContext&) const override {
    return {};
  }
  std::string id() const override { return name; }
};

tw::PoolOptions shipped_options(const tw::Model& model) {
  tw::PoolOptions options;
  const std::string name = tw::describe(model).provenance.launch_model;
  if (!name.empty()) options.launch = std::make_shared<ShippedLaunch>(name);
  return options;
}

// The context these cases rank a shipped model in: exclusive use of the device
// with the default schedule and the workspace that holds every partial tile,
// in a uniform summation order the model declares (off when it serves it,
// else on). A model scores nothing in an order it does not declare.
tw::ExecutionContext served_context(const tw::Model& model) {
  tw::ExecutionContext context;
  context.uniform_summation_order = (tw::describe(model).uso_modes & 0x1u) == 0;
  return context;
}

// A context the model scores nothing in, when it has one: a schedule it does
// not list (MLREC_v2 models: the default only; MLREC_v3 models: those their
// file declares), in the order served_context() gives. A CU budget alone never
// leaves a ranking unscored.
bool unsupported_context(const tw::Model& model,
                         const tw::Hardware& hw,
                         tw::ExecutionContext* context) {
  for (const tw::Schedule schedule : {tw::Schedule::Dynamic, tw::Schedule::Auto}) {
    tw::ExecutionContext c = served_context(model);
    c.schedule             = schedule;
    if (!tw::scoring_context(model, c, hw)) {
      *context = c;
      return true;
    }
  }
  return false;
}

// One group per config, with what pool_keys records for the model's groups:
// spec attributes, whether the trained-key gate lists the view key, and the
// configs of one view key as the keys of one view, which a cascade keeps or
// drops together.
tw::detail::PoolKeys one_group_per_config(const tw::Model& model,
                                          const std::vector<tw::Config>& pool) {
  const tw::detail::PoolKeys grouped = tw::detail::pool_keys(model, pool);
  const std::size_t n                = pool.size();
  tw::detail::PoolKeys k             = singleton_keys(pool);
  k.attribute_count                  = model.attribute_reads.size();
  k.attribute_values.resize(n * k.attribute_count);
  for (std::size_t i = 0; i < n; ++i) {
    tw::detail::read_attributes(model, pool[i], k.attribute_values.data() + i * k.attribute_count);
    if (grouped.trained.empty()) continue;
    k.trained.push_back(grouped.trained[grouped.key_of[i]]);
    k.untrained += grouped.trained[grouped.key_of[i]] != 0 ? 0 : 1;
  }
  const std::size_t views = grouped.first.size();
  if (views == n) return k;
  k.view_of = grouped.key_of;
  k.view_begin.assign(views + 1, 0);
  for (std::size_t i = 0; i < n; ++i) ++k.view_begin[k.view_of[i] + 1];
  for (std::size_t v = 0; v < views; ++v) k.view_begin[v + 1] += k.view_begin[v];
  k.view_keys.resize(n);
  std::vector<std::size_t> next(k.view_begin.begin(), k.view_begin.end() - 1);
  for (std::size_t i = 0; i < n; ++i) k.view_keys[next[k.view_of[i]]++] = i;
  return k;
}

// The shipped model no case serves with a serving flag it does not ship with
// (the TF32 TT one).
constexpr const char kNotFlagged[] =
    "gfx950_Cijk_Alik_Bjlk_S_MX_B_Bias_HAS_SAV_UserArgs.tilewright.bin";

// The shipped gfx950 model that declares a quarter of the device and up (the
// TF32 TT one); every other shipped gfx950 model declares every CU count.
constexpr const char kQuarterOfTheDevice[] =
    "gfx950_Cijk_Alik_Bjlk_S_MX_B_Bias_HAS_SAV_UserArgs.tilewright.bin";

// An MLREC_v3 image that declares `fraction` as its smallest share of the
// device (the f64 after the serving flags and the cascade width) and is
// otherwise `image`: the CRC covers the payload alone, so the image still
// loads. Empty when `image` is not an MLREC_v3 file whose header can be
// walked.
std::vector<unsigned char> with_min_cu_fraction(std::vector<unsigned char> image, double fraction) {
  std::size_t flags_at = 0, veto_at = 0;
  std::uint32_t flags = 0;
  if (!alignment_veto_offsets(image, &flags_at, &flags, &veto_at)) return {};
  std::uint64_t bits = 0;
  std::memcpy(&bits, &fraction, sizeof bits);
  for (std::size_t b = 0; b < sizeof bits; ++b)
    image[flags_at + 8 + b] = static_cast<unsigned char>(bits >> (8 * b));
  return image;
}

// The device the shipped models rank on. The descriptor serves a catalog-v5
// model; the other catalogs ignore it.
tw::Hardware shipped_hardware() {
  return {128, 65536, 4u << 20, {128, 4, 65536, 4u << 20, 1000000, 4096, 2000000}};
}

}  // namespace

TEST_CASE("shipped models load, route and rank", "[real]") {
  std::size_t pointers               = 0;
  const std::vector<fs::path> models = shipped_models(&pointers);
  if (pointers > 0) WARN(pointers << " shipped model(s) are Git LFS pointers; skipped");
  if (models.empty()) SKIP("no materialized shipped models under " TILEWRIGHT_TEST_WEIGHTS_DIR);

  const std::vector<tw::Config> real_pool  = sample_pool();
  const std::vector<tw::Config> synth_pool = synthetic_pool();
  REQUIRE_FALSE(real_pool.empty());
  const tw::Hardware hw = shipped_hardware();
  std::size_t one_order = 0;
  for (const fs::path& path : models) {
    INFO(path.string());
    std::string err;
    const tw::ModelPtr model = tw::load_model(path.string(), &err);
    INFO(err);
    REQUIRE(model);
    const tw::ModelInfo info = tw::describe(*model);
    REQUIRE((info.uso_modes == 0x1 || info.uso_modes == 0x2 || info.uso_modes == 0x3));
    // <arch>/<subtree>/<model>: the subtree names the arch.
    const std::string subtree = path.parent_path().filename().string();
    CHECK(info.arch.rfind(subtree.substr(0, 6), 0) == 0);
    REQUIRE(info.format_version >= 2);
    REQUIRE(info.format_version <= 3);
    // MLREC_v2 files name the first catalog, MLREC_v3 files one of the others.
    const std::vector<std::string> catalogs = tw::feature_catalog_hashes();
    if (info.format_version == 2)
      CHECK(info.feature_catalog_hash == catalogs.front());
    else
      CHECK(std::find(catalogs.begin() + 1, catalogs.end(), info.feature_catalog_hash) !=
            catalogs.end());
    CHECK(info.n_cells > 0);
    // A model that declares the alignment veto is one the veto can serve.
    if (info.alignment_veto.on) {
      CHECK(info.format_version == 3);
      CHECK_FALSE(info.non_temporal_rule);
    }

    const tw::PoolOptions options     = shipped_options(*model);
    const tw::ExecutionContext served = served_context(*model);
    const tw::CandidateSet real(model, real_pool, options);
    const tw::CandidateSet synth(model, synth_pool, options);
    // A model that declares one summation order scores no call in the other,
    // at any budget, and TensileLite ranks such a call with origami.
    const bool declares_one       = info.uso_modes != 0x3;
    tw::ExecutionContext other    = served;
    other.uniform_summation_order = !served.uniform_summation_order;
    if (declares_one) {
      ++one_order;
      for (const std::size_t budget : {std::size_t{0}, std::size_t{1}, hw.N_CU / 2}) {
        tw::ExecutionContext c = other;
        c.cu_budget            = budget;
        CHECK_FALSE(tw::supports(*model, c, hw));
        CHECK_FALSE(tw::scoring_context(*model, c, hw).has_value());
      }
    }
    std::size_t routed = 0, scored = 0;
    for (std::size_t m : {1, 64, 777, 4096, 12345})
      for (std::size_t n : {16, 640, 9000})
        for (std::size_t k : {16, 1000, 16384})
          for (std::size_t b : {1, 4}) {
            const tw::Problem p = make_problem(m, n, k, b, tw::DataType::BFloat16);
            const int cell      = tw::route(*model, p);
            REQUIRE(cell >= -1);
            REQUIRE(cell < static_cast<int>(info.n_cells));
            if (cell < 0) continue;
            ++routed;
            REQUIRE_FALSE(tw::cell_label(*model, cell).empty());
            for (const tw::CandidateSet* set : {&real, &synth}) {
              const std::size_t min_scored    = b == 4 ? 1000 : 0;
              const std::vector<tw::Result> r = set->rank(p, hw, served, min_scored);
              REQUIRE(r.size() == set->configs().size());
              REQUIRE(same_results(
                  r, tw::rank_configs(*model, p, hw, served, set->configs(), options, min_scored)));
              bool tail = false;
              for (const tw::Result& x : r) {
                if (!x.scored) {
                  tail = true;
                  continue;
                }
                REQUIRE_FALSE(tail);
                REQUIRE(std::isfinite(x.score));
                ++scored;
              }
              if (!declares_one) continue;
              const std::vector<tw::Result> none = set->rank(p, hw, other, min_scored);
              REQUIRE(none.size() == set->configs().size());
              for (std::size_t j = 0; j < none.size(); ++j) {
                REQUIRE_FALSE(none[j].scored);
                REQUIRE(none[j].config_index == j);
              }
              REQUIRE(set->rank_top(p, hw, other, 4).empty());
            }
          }
    CHECK(routed > 0);
    CHECK(scored > 0);
  }
  if (one_order == 0) WARN("no shipped model declares one uniform summation order");
}

TEST_CASE("shipped models given the alignment veto rank as without the kernels it names",
          "[real]") {
  std::size_t pointers               = 0;
  const std::vector<fs::path> models = shipped_models(&pointers);
  if (models.empty()) SKIP("no materialized shipped models under " TILEWRIGHT_TEST_WEIGHTS_DIR);
  // The synthetic pool with each kernel's non-temporal B sibling as well.
  std::vector<tw::Config> pool = synthetic_pool();
  for (std::size_t i = 0, n = pool.size(); i < n; ++i)
    if (pool[i].cache_hints_a == 0) {
      tw::Config c    = pool[i];
      c.cache_hints_b = 4;
      pool.push_back(c);
    }
  for (std::size_t i = 0; i < pool.size(); ++i) pool[i].index = i;
  const tw::Hardware hw = shipped_hardware();
  std::size_t flagged = 0, changed = 0;
  for (const fs::path& path : models) {
    INFO(path.string());
    if (path.filename() == kNotFlagged) continue;
    std::ifstream in(path, std::ios::binary);
    const std::vector<unsigned char> shipped((std::istreambuf_iterator<char>(in)),
                                             std::istreambuf_iterator<char>());
    // The model without the drift fallback, whose degraded cells the pool
    // decides (the reference below ranks the pool less the kernels the veto
    // names), and without the veto, whether or not it ships with them.
    const std::vector<unsigned char> undrifted = without_drift_fallback(shipped);
    const std::vector<unsigned char> stripped  = without_alignment_veto(undrifted);
    const std::vector<unsigned char>& bytes    = stripped.empty() ? undrifted : stripped;
    std::string err;
    const tw::ModelPtr plain = tw::load_model_from_memory(bytes.data(), bytes.size(), &err);
    INFO(err);
    REQUIRE(plain);
    const tw::ModelInfo info = tw::describe(*plain);
    REQUIRE_FALSE(info.alignment_veto.on);
    if (bytes.size() != undrifted.size()) {
      // A model shipped with the veto is the model without it, the veto added.
      const tw::ModelPtr as_shipped =
          tw::load_model_from_memory(undrifted.data(), undrifted.size(), &err);
      REQUIRE(as_shipped);
      const tw::AlignmentVeto v = tw::describe(*as_shipped).alignment_veto;
      REQUIRE(v.on);
      CHECK(with_alignment_veto(bytes, v.k_min, v.align_bits) == undrifted);
    }
    const std::vector<unsigned char> veto = with_alignment_veto(bytes, 512, 1024);
    if (info.format_version < 3) {
      CHECK(veto.empty());
      continue;
    }
    REQUIRE_FALSE(veto.empty());
    const tw::ModelPtr with = tw::load_model_from_memory(veto.data(), veto.size(), &err);
    if (info.non_temporal_rule) {
      // The veto is never served with the non-temporal rule.
      CHECK_FALSE(with);
      continue;
    }
    INFO(err);
    REQUIRE(with);
    REQUIRE(tw::describe(*with).alignment_veto.on);
    ++flagged;
    const tw::PoolOptions options     = shipped_options(*plain);
    const tw::ExecutionContext served = served_context(*plain);
    const tw::CandidateSet set(with, pool, options);
    for (const tw::Transpose ta : {tw::Transpose::T, tw::Transpose::N})
      for (const tw::Transpose tb : {tw::Transpose::T, tw::Transpose::N})
        for (std::size_t m : {64, 4096})
          for (std::size_t k : {1000, 1024, 4100})
            for (std::size_t min_scored : {std::size_t{1}, std::size_t{1000}}) {
              const tw::Problem p = make_problem(m, 9000, k, 1, tw::DataType::BFloat16, ta, tb);
              INFO("m " << m << " k " << k << " layout " << static_cast<int>(ta)
                        << static_cast<int>(tb) << " min_scored " << min_scored);
              const std::vector<tw::Result> got =
                  tw::rank_configs(*with, p, hw, served, pool, options, min_scored);
              const std::vector<tw::Result> want =
                  expected_with_veto(p, pool, [&](const std::vector<tw::Config>& configs) {
                    return tw::rank_configs(*plain, p, hw, served, configs, options, min_scored);
                  });
              CHECK(same_results(got, want));
              CHECK(same_results(set.rank(p, hw, served, min_scored), got));
              if (!same_results(got,
                                tw::rank_configs(*plain, p, hw, served, pool, options, min_scored)))
                ++changed;
            }
  }
  if (flagged == 0) SKIP("no shipped model is served without the non-temporal rule");
  CHECK(changed > 0);
}

TEST_CASE("shipped models rank repeated kernels like kernels scored one by one", "[real]") {
  std::size_t pointers               = 0;
  const std::vector<fs::path> models = shipped_models(&pointers);
  if (models.empty()) SKIP("no materialized shipped models under " TILEWRIGHT_TEST_WEIGHTS_DIR);

  std::vector<tw::Config> pool;
  const std::vector<tw::Config> real_pool = sample_pool();
  for (std::int64_t copy = 0; copy < 3; ++copy)
    for (std::size_t i = 0; i < real_pool.size(); ++i) {
      tw::Config c = real_pool[(i * 5 + static_cast<std::size_t>(copy)) % real_pool.size()];
      c.index      = pool.size();
      c.attributes = {{"workgroup_mapping", copy}, {"wave_num", 4}};
      pool.push_back(c);
    }
  const tw::Hardware hw = shipped_hardware();
  for (const fs::path& path : models) {
    INFO(path.string());
    const tw::ModelPtr model = tw::load_model(path.string());
    REQUIRE(model);
    const tw::PoolOptions options     = shipped_options(*model);
    const tw::ExecutionContext served = served_context(*model);
    const tw::CandidateSet set(model, pool, options);
    // The same pool prepared: its rankings read the copy prepare() keeps.
    const tw::CandidateSet prepared(model, pool, options);
    prepared.prepare();
    const tw::detail::PoolKeys one_by_one = one_group_per_config(*model, pool);
    tw::ExecutionContext unsupported;
    const bool has_unsupported = unsupported_context(*model, hw, &unsupported);
    std::size_t scored         = 0;
    for (std::size_t m : {1, 300, 4096})
      for (std::size_t n : {16, 2048})
        for (std::size_t k : {64, 8192})
          for (std::size_t b : {1, 2}) {
            const tw::Problem p = make_problem(m, n, k, b, tw::DataType::BFloat16);
            for (std::size_t min_scored :
                 {std::size_t{0}, std::size_t{1}, std::size_t{32}, std::size_t{1000}}) {
              const std::vector<tw::Result> expect = tw::detail::rank_keys(*model,
                                                                           p,
                                                                           hw,
                                                                           served,
                                                                           pool,
                                                                           one_by_one,
                                                                           min_scored,
                                                                           tw::TieBreak::PoolOrder,
                                                                           nullptr,
                                                                           options.launch.get());
              REQUIRE(same_results(set.rank(p, hw, served, min_scored), expect));
              REQUIRE(same_results(prepared.rank(p, hw, served, min_scored), expect));
              REQUIRE(same_results(
                  tw::rank_configs(*model, p, hw, served, pool, options, min_scored), expect));
              REQUIRE(same_results(set.rank_top(p, hw, served, min_scored),
                                   scored_prefix(expect, min_scored)));
              REQUIRE(same_results(prepared.rank_top(p, hw, served, min_scored),
                                   scored_prefix(expect, min_scored)));
              // A call without a context ranks as the default context does.
              REQUIRE(same_results(set.rank(p, hw, min_scored),
                                   set.rank(p, hw, tw::ExecutionContext{}, min_scored)));
              for (const tw::Result& x : expect) scored += x.scored ? 1 : 0;
              // A budget ranks bit for bit as at the context scoring_context()
              // gives it, prepared or not: the budget itself when the model
              // declares it, else the nearest budget the model declares.
              for (std::size_t budget : {std::size_t{1}, hw.N_CU / 8, hw.N_CU / 2}) {
                tw::ExecutionContext small = served;
                small.cu_budget            = budget;
                const std::optional<tw::ExecutionContext> at =
                    tw::scoring_context(*model, small, hw);
                REQUIRE(at.has_value());
                const std::vector<tw::Result> ranked = set.rank(p, hw, *at, min_scored);
                REQUIRE(same_results(set.rank(p, hw, small, min_scored), ranked));
                REQUIRE(same_results(prepared.rank(p, hw, small, min_scored), ranked));
                REQUIRE(same_results(prepared.rank_top(p, hw, small, min_scored),
                                     scored_prefix(ranked, min_scored)));
              }
              if (!has_unsupported) continue;
              const std::vector<tw::Result> none = set.rank(p, hw, unsupported, min_scored);
              for (std::size_t j = 0; j < none.size(); ++j) {
                REQUIRE_FALSE(none[j].scored);
                REQUIRE(none[j].config_index == j);
              }
            }
          }
    CHECK(scored > 0);
  }
}

// The CU range is a field of the model file's header, and a model the training
// pipeline deploys declares the range it was trained on: a change that ships
// one of these models with another range updates this case.
TEST_CASE("shipped gfx950 models but the TF32 TT one declare every CU count", "[real]") {
  std::size_t pointers               = 0;
  const std::vector<fs::path> models = shipped_models(&pointers);
  if (models.empty()) SKIP("no materialized shipped models under " TILEWRIGHT_TEST_WEIGHTS_DIR);

  const std::vector<tw::Config> real_pool  = sample_pool();
  const std::vector<tw::Config> synth_pool = synthetic_pool();
  std::vector<tw::Problem> problems;
  for (std::size_t m : {64, 4096})
    for (std::size_t n : {640, 9000})
      problems.push_back(make_problem(m, n, 1000, 1, tw::DataType::BFloat16));
  problems.push_back(make_problem(777, 16, 16384, 4, tw::DataType::BFloat16));
  std::size_t pinned = 0, below = 0, moved = 0;
  for (const fs::path& path : models) {
    INFO(path.string());
    const tw::ModelPtr shipped = tw::load_model(path.string());
    REQUIRE(shipped);
    const tw::ModelInfo info = tw::describe(*shipped);
    if (info.arch != "gfx950" || info.format_version != 3) continue;
    ++pinned;
    const bool quarter = path.filename() == kQuarterOfTheDevice;
    // A changed image of the TF32 TT model is never ranked: its range is
    // required before its image is made, and the image's equality to the
    // file before the image is loaded.
    if (quarter)
      REQUIRE(info.min_cu_fraction == 0.25);
    else
      CHECK(info.min_cu_fraction == 1.0 / 256);
    CHECK(info.max_cu_fraction == 1.0);
    CHECK(info.min_effective_cus == 0);
    // The model as it would declare a quarter of the device and up.
    std::ifstream in(path, std::ios::binary);
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)),
                                           std::istreambuf_iterator<char>());
    const std::vector<unsigned char> image = with_min_cu_fraction(bytes, 0.25);
    REQUIRE_FALSE(image.empty());
    // A bool, so that a failure does not print the files' bytes.
    if (quarter) REQUIRE(std::equal(image.begin(), image.end(), bytes.begin(), bytes.end()));
    std::string err;
    const tw::ModelPtr narrow = tw::load_model_from_memory(image.data(), image.size(), &err);
    INFO(err);
    REQUIRE(narrow);
    REQUIRE(tw::describe(*narrow).min_cu_fraction == 0.25);
    const tw::PoolOptions options = shipped_options(*shipped);
    for (const std::vector<tw::Config>* pool : {&real_pool, &synth_pool}) {
      const tw::CandidateSet set(shipped, *pool, options), narrow_set(narrow, *pool, options);
      // A device, and devices the size of its compute partitions.
      for (const std::size_t n_cu :
           {std::size_t{256}, std::size_t{128}, std::size_t{64}, std::size_t{32}}) {
        const tw::Hardware hw{n_cu, 65536, 4u << 20};
        const std::size_t lowest = (n_cu + 3) / 4;
        for (std::size_t budget = 0; budget <= n_cu; ++budget) {
          INFO("N_CU " << n_cu << " cu_budget " << budget);
          const tw::ExecutionContext context{budget, tw::Schedule::Default};
          const std::optional<tw::ExecutionContext> at = tw::scoring_context(*shipped, context, hw);
          const std::optional<tw::ExecutionContext> narrow_at =
              tw::scoring_context(*narrow, context, hw);
          REQUIRE(at.has_value());
          REQUIRE(narrow_at.has_value());
          // Both declare the exclusive context and every budget from a
          // quarter of the device up, so both rank them alike.
          const bool both = budget == 0 || budget >= lowest;
          CHECK(tw::supports(*shipped, context, hw) == (both || !quarter));
          CHECK(tw::supports(*narrow, context, hw) == both);
          CHECK(at->cu_budget == (both || !quarter ? budget : lowest));
          CHECK(narrow_at->cu_budget == (both ? budget : lowest));
          for (const tw::Problem& p : problems) {
            const std::vector<tw::Result> ranked = set.rank(p, hw, context, 1);
            if (both) {
              REQUIRE(same_results(narrow_set.rank(p, hw, context, 1), ranked));
              continue;
            }
            ++below;
            REQUIRE(
                same_results(ranked, tw::rank_configs(*shipped, p, hw, *at, *pool, options, 1)));
            const std::vector<tw::Result> clamped = narrow_set.rank(p, hw, context, 1);
            REQUIRE(same_results(clamped, narrow_set.rank(p, hw, *narrow_at, 1)));
            if (!same_results(ranked, clamped)) ++moved;
          }
        }
      }
    }
  }
  if (pinned == 0) SKIP("no shipped gfx950 MLREC_v3 model");
  CHECK(below > 0);
  CHECK(moved > 0);
}

TEST_CASE("shipped cells whose occupancy never varied score unseen occupancies alike", "[real]") {
  std::size_t pointers               = 0;
  const std::vector<fs::path> models = shipped_models(&pointers);
  if (models.empty()) SKIP("no materialized shipped models under " TILEWRIGHT_TEST_WEIGHTS_DIR);

  constexpr std::size_t kOccupancy        = 8;
  const std::vector<tw::Config> real_pool = sample_pool();
  std::vector<tw::Config> pool;
  for (std::size_t i = 0; i < real_pool.size(); i += 4)
    for (int occ = 1; occ <= 6; ++occ) {
      tw::Config c = real_pool[i];
      c.occupancy  = occ;
      pool.push_back(c);
    }
  const tw::Hardware hw = shipped_hardware();
  std::size_t constant_cells = 0;
  for (const fs::path& path : models) {
    INFO(path.string());
    const tw::ModelPtr model = tw::load_model(path.string());
    REQUIRE(model);
    // kOccupancy indexes the MLREC_v2 item features; MLREC_v3 item features
    // read no occupancy.
    if (tw::describe(*model).format_version != 2) continue;
    for (std::size_t m : {64, 777, 4096, 12345})
      for (std::size_t n : {16, 640, 9000})
        for (std::size_t k : {16, 1000, 16384}) {
          const tw::Problem p = make_problem(m, n, k, 1, tw::DataType::BFloat16);
          const int cell      = tw::route(*model, p);
          if (cell < 0 || !model->weights(static_cast<std::size_t>(cell))->i_constant[kOccupancy])
            continue;
          ++constant_cells;
          std::vector<double> score(pool.size(), std::nan(""));
          for (const tw::Result& r : tw::rank_configs(*model, p, hw, pool, 1000))
            if (r.scored) score[r.config_index] = r.score;
          for (std::size_t base = 0; base < pool.size(); base += 6)
            for (std::size_t occ = 2; occ < 6; ++occ) {
              const double a = score[base + 1], b = score[base + occ];
              if (!std::isnan(a) && !std::isnan(b)) CHECK(std::memcmp(&a, &b, sizeof a) == 0);
            }
        }
  }
  if (constant_cells == 0) WARN("no shipped cell has a constant occupancy feature");
}

TEST_CASE("every tilewright_index entry resolves to its model", "[real]") {
  const fs::path root(TILEWRIGHT_TEST_WEIGHTS_DIR);
  std::error_code ec;
  if (root.empty() || !fs::is_directory(root, ec)) SKIP("no weights directory");
  std::size_t entries = 0;
  for (const auto& e : fs::recursive_directory_iterator(root)) {
    if (e.path().filename() != "tilewright_index") continue;
    const fs::path dir = e.path().parent_path();
    std::ifstream in(e.path());
    std::string line;
    std::set<std::pair<std::string, std::uint32_t>> seen;
    while (std::getline(in, line)) {
      const std::size_t hash = line.find('#');
      if (hash != std::string::npos) line.resize(hash);
      std::istringstream s(line);
      std::string stem, file, chip;
      if (!(s >> stem >> file)) continue;
      std::uint32_t id = 0;
      const bool keyed = static_cast<bool>(s >> chip);
      INFO(e.path().string() << ": " << stem << " " << chip);
      if (keyed) {
        REQUIRE(chip.rfind("chip=0x", 0) == 0);
        id = static_cast<std::uint32_t>(std::stoul(chip.substr(7), nullptr, 16));
        REQUIRE(id != 0);
      }
      REQUIRE(fs::is_regular_file(dir / file));
      ++entries;
      if (!seen.emplace(stem, id).second || is_lfs_pointer(dir / file)) continue;
      std::string err;
      const tw::ModelPtr model = tw::load_model_by_index(stem, dir.string(), id, &err);
      INFO(err);
      REQUIRE(model);
      CHECK(model == tw::load_model((dir / file).string()));
    }
  }
  CHECK(entries > 0);
}

TEST_CASE("shipped models served with the drift fallback rank as its rule says", "[real][drift]") {
  std::size_t pointers               = 0;
  const std::vector<fs::path> models = shipped_models(&pointers);
  if (models.empty()) SKIP("no materialized shipped models under " TILEWRIGHT_TEST_WEIGHTS_DIR);
  const std::vector<tw::Config> real_pool  = sample_pool();
  const std::vector<tw::Config> synth_pool = synthetic_pool();
  const tw::Hardware hw = shipped_hardware();
  // bf16 problems with A transposed and B not, and some with both transposed and with
  // neither, whose K-contiguous operand an alignment veto a model ships with reads (K 1000
  // leaves it short of whole lines).
  std::vector<tw::Problem> problems;
  for (std::size_t m : {1, 64, 777, 4096})
    for (std::size_t n : {16, 640, 9000})
      for (std::size_t k : {16, 1000, 16384})
        for (std::size_t b : {1, 4})
          problems.push_back(make_problem(m, n, k, b, tw::DataType::BFloat16));
  for (const tw::Transpose t : {tw::Transpose::T, tw::Transpose::N})
    for (std::size_t m : {64, 4096})
      for (std::size_t k : {1000, 16384})
        problems.push_back(make_problem(m, 640, k, 1, tw::DataType::BFloat16, t, t));
  std::size_t flagged = 0, degraded_rankings = 0, merged = 0, kept = 0;
  for (const fs::path& path : models) {
    INFO(path.string());
    if (path.filename() == kNotFlagged) continue;
    std::ifstream in(path, std::ios::binary);
    const std::vector<unsigned char> shipped((std::istreambuf_iterator<char>(in)),
                                             std::istreambuf_iterator<char>());
    // The model without the fallback, whether or not it ships with one.
    const std::vector<unsigned char> bytes = without_drift_fallback(shipped);
    const tw::ModelPtr plain               = tw::load_model_from_memory(bytes.data(), bytes.size());
    REQUIRE(plain);
    const tw::ModelInfo info = tw::describe(*plain);
    if (info.format_version < 3 || !info.whitelist_tier || info.launch_keys) continue;
    if (std::any_of(plain->cells.begin(), plain->cells.end(), [](const tw::detail::Cell& c) {
          return !c.signatures.empty();
        }))
      continue;
    ++flagged;
    const tw::ExecutionContext ctx = served_context(*plain);
    // The view-key hash of a config under the model's spec.
    const auto hash_of = [&](const tw::Config& c) {
      std::int64_t attrs[tw::detail::kMaxAttributeReads];
      std::uint64_t key[tw::detail::kMaxViewKeySize];
      tw::detail::read_attributes(*plain, c, attrs);
      plain->catalog->view_key(*plain, c, attrs, key);
      return tw::detail::view_key_hash(key, plain->view_key_size);
    };
    const tw::PoolOptions options = shipped_options(*plain);
    // At the largest share a pool lacking one trained whitelisted key degrades a cell; at the
    // smallest only a pool lacking all of them does, so other cells keep their whitelist.
    for (const std::uint32_t keep : {std::uint32_t{1000000}, std::uint32_t{1}}) {
      INFO("keep_ppm " << keep);
      const std::vector<unsigned char> image = with_drift_fallback(bytes, keep);
      std::string err;
      const tw::ModelPtr drift = tw::load_model_from_memory(image.data(), image.size(), &err);
      INFO(err);
      REQUIRE(drift);
      CHECK(tw::describe(*drift).drift_keep_ppm == keep);
      for (const std::vector<tw::Config>* pool : {&real_pool, &synth_pool}) {
        const tw::CandidateSet set(drift, *pool, options), ready(drift, *pool, options),
            base(plain, *pool, options);
        ready.prepare();
        const std::vector<std::size_t> degraded = set.degraded_cells();
        CHECK(ready.degraded_cells() == degraded);
        CHECK(base.degraded_cells().empty());
        for (const tw::Problem& p : problems) {
          const int cell = tw::route(*drift, p);
          if (cell < 0) continue;
          const bool is_degraded =
              std::binary_search(degraded.begin(), degraded.end(), static_cast<std::size_t>(cell));
          // The cell's whitelisted view keys the model lists as trained.
          std::vector<std::uint64_t> listed;
          for (const std::uint64_t h : plain->cells[static_cast<std::size_t>(cell)].view_key_hashes)
            if (!plain->trained_key_gate ||
                std::binary_search(plain->trained_keys.begin(), plain->trained_keys.end(), h))
              listed.push_back(h);
          std::sort(listed.begin(), listed.end());
          for (const std::size_t min_scored : {std::size_t{0}, std::size_t{1}, std::size_t{1000}}) {
            const std::vector<tw::Result> r = set.rank(p, hw, ctx, min_scored);
            REQUIRE(
                same_results(r, tw::rank_configs(*drift, p, hw, ctx, *pool, options, min_scored)));
            REQUIRE(same_results(ready.rank(p, hw, ctx, min_scored), r));
            if (!is_degraded) {
              REQUIRE(same_results(base.rank(p, hw, ctx, min_scored), r));
              ++kept;
              continue;
            }
            ++degraded_rankings;
            // Tier 2 is built behind a whitelist tier 1 and both rank as one tier.
            const std::vector<std::size_t> tier1 = scored_indices(base.rank(p, hw, ctx, 1));
            const bool whitelist =
                !tier1.empty() && std::all_of(tier1.begin(), tier1.end(), [&](std::size_t c) {
                  return std::binary_search(listed.begin(), listed.end(), hash_of((*pool)[c]));
                });
            std::vector<tw::Result> want = base.rank(
                p, hw, ctx, whitelist ? std::max(min_scored, tier1.size() + 1) : min_scored);
            if (whitelist) {
              ++merged;
              const auto tail = std::stable_partition(
                  want.begin(), want.end(), [](const tw::Result& x) { return x.scored; });
              std::stable_sort(want.begin(), tail, [](const tw::Result& a, const tw::Result& b) {
                return a.score > b.score || (a.score == b.score && a.config_index < b.config_index);
              });
            }
            REQUIRE(same_results(r, want));
          }
        }
      }
    }
  }
  if (flagged == 0) SKIP("no shipped model takes the drift fallback");
  CHECK(degraded_rankings > 0);
  CHECK(merged > 0);
  CHECK(kept > 0);
}

TEST_CASE("shipped models served with stand-ins rank as their rule says", "[real][standins]") {
  std::size_t pointers               = 0;
  const std::vector<fs::path> models = shipped_models(&pointers);
  if (models.empty()) SKIP("no materialized shipped models under " TILEWRIGHT_TEST_WEIGHTS_DIR);
  const std::vector<tw::Config> real_pool  = sample_pool();
  const std::vector<tw::Config> synth_pool = synthetic_pool();
  const tw::Hardware hw = shipped_hardware();
  std::vector<tw::Problem> problems;
  for (std::size_t m : {1, 64, 777, 4096})
    for (std::size_t n : {16, 640, 9000})
      for (std::size_t k : {16, 1000, 16384})
        for (std::size_t b : {1, 4})
          problems.push_back(make_problem(m, n, k, b, tw::DataType::BFloat16));
  std::size_t flagged = 0, joined_rankings = 0, rule2 = 0, kept = 0;
  for (const fs::path& path : models) {
    INFO(path.string());
    if (path.filename() == kNotFlagged) continue;
    std::ifstream in(path, std::ios::binary);
    const std::vector<unsigned char> shipped((std::istreambuf_iterator<char>(in)),
                                             std::istreambuf_iterator<char>());
    // The model without stand-ins or the drift fallback, whether or not it ships with them.
    const std::vector<unsigned char> bytes = without_drift_fallback(without_standins(shipped));
    const tw::ModelPtr plain               = tw::load_model_from_memory(bytes.data(), bytes.size());
    REQUIRE(plain);
    const tw::ModelInfo info = tw::describe(*plain);
    if (info.format_version < 3 || !info.whitelist_tier || info.launch_keys ||
        !info.trained_key_gate)
      continue;
    if (std::any_of(plain->cells.begin(), plain->cells.end(), [](const tw::detail::Cell& c) {
          return !c.signatures.empty();
        }))
      continue;
    ++flagged;
    const auto hash_of = [&](const tw::Config& c) {
      std::int64_t attrs[tw::detail::kMaxAttributeReads];
      std::uint64_t key[tw::detail::kMaxViewKeySize];
      tw::detail::read_attributes(*plain, c, attrs);
      plain->catalog->view_key(*plain, c, attrs, key);
      return tw::detail::view_key_hash(key, plain->view_key_size);
    };
    // The model with every feasible key fully scored: no whitelist tier, and min_scored above
    // the pool. A ranking of a whitelist tier holds the same scores of its keys, in this order.
    std::size_t flags_at = 0, veto_at = 0;
    std::uint32_t flags = 0;
    REQUIRE(alignment_veto_offsets(bytes, &flags_at, &flags, &veto_at));
    std::vector<unsigned char> open = bytes;
    le32_put(open, flags_at, flags | 0x08);
    const tw::ModelPtr every = tw::load_model_from_memory(open.data(), open.size());
    REQUIRE(every);
    const tw::PoolOptions options  = shipped_options(*plain);
    const tw::ExecutionContext ctx = served_context(*plain);
    for (const std::vector<tw::Config>* pool : {&real_pool, &synth_pool}) {
      std::vector<std::uint64_t> held;
      for (const tw::Config& c : *pool) held.push_back(hash_of(c));
      std::sort(held.begin(), held.end());
      held.erase(std::unique(held.begin(), held.end()), held.end());
      const std::vector<StandInRecord> records = synthetic_standins(*plain, held);
      REQUIRE_FALSE(records.empty());
      const std::vector<unsigned char> image = with_standins(bytes, records);
      std::string err;
      const tw::ModelPtr model = tw::load_model_from_memory(image.data(), image.size(), &err);
      INFO(err);
      REQUIRE(model);
      CHECK(tw::describe(*model).standin_lists == records.size());
      CHECK(standin_records(image).size() == records.size());
      const tw::CandidateSet set(model, *pool, options), ready(model, *pool, options),
          base(plain, *pool, options), full(every, *pool, options);
      ready.prepare();
      // The stand-ins of each cell, by the rule's arithmetic.
      for (std::size_t c = 0; c < plain->cells.size(); ++c) {
        std::vector<std::uint64_t> want;
        const std::vector<std::uint64_t>& listed = plain->cells[c].view_key_hashes;
        for (std::size_t i = 0; i < listed.size(); ++i) {
          const std::uint64_t h = listed[i];
          if ((i > 0 && h == listed[i - 1]) || std::binary_search(held.begin(), held.end(), h) ||
              !std::binary_search(plain->trained_keys.begin(), plain->trained_keys.end(), h))
            continue;
          for (const StandInRecord& r : records) {
            if (r.cell != c || r.key != h) continue;
            for (const std::uint64_t s : r.standins)
              if (std::binary_search(held.begin(), held.end(), s) &&
                  std::find(want.begin(), want.end(), s) == want.end()) {
                want.push_back(s);
                break;
              }
          }
        }
        std::sort(want.begin(), want.end());
        REQUIRE(set.standins(c) == want);
        REQUIRE(ready.standins(c) == want);
      }
      for (const tw::Problem& p : problems) {
        const int cell = tw::route(*model, p);
        if (cell < 0) continue;
        const std::vector<std::uint64_t> joins = set.standins(static_cast<std::size_t>(cell));
        std::vector<std::uint64_t> listed;
        for (const std::uint64_t h : plain->cells[static_cast<std::size_t>(cell)].view_key_hashes)
          if (std::binary_search(plain->trained_keys.begin(), plain->trained_keys.end(), h))
            listed.push_back(h);
        for (const std::size_t min_scored : {std::size_t{0}, std::size_t{1}, std::size_t{1000}}) {
          const std::vector<tw::Result> r = set.rank(p, hw, ctx, min_scored);
          REQUIRE(
              same_results(r, tw::rank_configs(*model, p, hw, ctx, *pool, options, min_scored)));
          REQUIRE(same_results(ready.rank(p, hw, ctx, min_scored), r));
          if (joins.empty()) {
            REQUIRE(same_results(base.rank(p, hw, ctx, min_scored), r));
            ++kept;
          }
        }
        if (joins.empty()) continue;
        // The survivors: the tier 1 of the model without stand-ins, when it is the whitelist.
        const std::vector<std::size_t> tier1 = scored_indices(base.rank(p, hw, ctx, 1));
        const bool survivors =
            !tier1.empty() && std::all_of(tier1.begin(), tier1.end(), [&](std::size_t c) {
              return std::binary_search(listed.begin(), listed.end(), hash_of((*pool)[c]));
            });
        if (!survivors) {
          for (const std::size_t min_scored : {std::size_t{0}, std::size_t{1}, std::size_t{1000}})
            REQUIRE(
                same_results(set.rank(p, hw, ctx, min_scored), base.rank(p, hw, ctx, min_scored)));
          ++rule2;
          continue;
        }
        // With survivors, tier 1 is them and the stand-ins, as the model that scores every
        // feasible key ranks them.
        std::vector<tw::Result> want;
        for (const tw::Result& x : full.rank(p, hw, ctx, pool->size())) {
          if (!x.scored) break;
          const std::uint64_t h = hash_of((*pool)[x.config_index]);
          if (std::binary_search(listed.begin(), listed.end(), h) ||
              std::binary_search(joins.begin(), joins.end(), h))
            want.push_back(x);
        }
        REQUIRE(same_results(scored_prefix(set.rank(p, hw, ctx, 1), pool->size()), want));
        ++joined_rankings;
      }
    }
  }
  if (flagged == 0) SKIP("no shipped model takes stand-ins");
  CHECK(joined_rankings > 0);
  CHECK(kept > 0);
}
