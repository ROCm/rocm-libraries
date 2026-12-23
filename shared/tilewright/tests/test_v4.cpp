// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "features.hpp"
#include "model_impl.hpp"
#include "model_writer.hpp"
#include "test_util.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace tw = tilewright;
using namespace tilewright_test;

namespace {

constexpr std::size_t kAll = static_cast<std::size_t>(-1);
// Where the v4 features follow v3's: the row alignments of A and B in the
// query, the cluster features in the interaction.
constexpr std::size_t kRowAlignA = kV3Q;
constexpr std::size_t kRowAlignB = kV3Q + 1;
constexpr std::size_t kCluster   = kV3X;
constexpr std::size_t kClusterN  = kV4X - kV3X;

const tw::Hardware kHardware{304, 65536, 4194304};

std::vector<AttrSpec> cluster_attributes() {
  return {{"cluster_dim_x", 1, 0, {}}, {"cluster_dim_y", 1, 0, {}}};
}

// test_v3.cpp's sample spec.
std::vector<AttrSpec> sample_attributes() {
  return {{"param_a", 0, 1, {}},
          {"param_b", 8, 0, {}},
          {"param_c", 0, 2, {}},
          {"param_d", -1, 3, {-1, 1, 2, 4, 8}}};
}

ModelSpec one_cell(ModelSpec spec, const std::string& label = "Large|Large|LargeK|Bnone") {
  CellSpec c;
  c.label = label;
  spec.cells.push_back(c);
  return spec;
}

ModelSpec v4_one_cell(std::vector<AttrSpec> attributes = cluster_attributes()) {
  return one_cell(as_v4(ModelSpec{}, std::move(attributes)));
}

ModelSpec v3_one_cell(std::vector<AttrSpec> attributes = cluster_attributes()) {
  return one_cell(as_v3(ModelSpec{}, std::move(attributes)));
}

tw::Config clustered(tw::Config c, std::int64_t x, std::int64_t y) {
  c.attributes = {{"cluster_dim_x", x}, {"cluster_dim_y", y}};
  return c;
}

std::string load_error(const Image& image) {
  std::string err;
  const tw::ModelPtr m = tw::load_model_from_memory(image.bytes.data(), image.bytes.size(), &err);
  if (m) return std::string();
  return err.empty() ? std::string("<no message>") : err;
}

bool mentions(const std::string& text, const std::string& what) {
  return text.find(what) != std::string::npos;
}

std::string spec_error(const ModelSpec& spec) { return load_error(write_model(spec)); }

double bytes_per_element(tw::DataType d) {
  switch (d) {
    case tw::DataType::Float:
    case tw::DataType::XFloat32: return 4.0;
    case tw::DataType::Float8:
    case tw::DataType::BFloat8: return 1.0;
    default: return 2.0;
  }
}

// The row alignment as the README states it: the largest power of two, in
// bytes, that divides a row of `lead` elements, at most 256 bytes.
double row_align(std::uint64_t lead, tw::DataType d) {
  const std::uint64_t bits = lead * static_cast<std::uint64_t>(bytes_per_element(d) * 8.0);
  if (bits == 0) return 256.0;
  std::uint64_t line = 1;
  while (line < 2048 && bits % (2 * line) == 0) line *= 2;
  return static_cast<double>(line) / 8.0;
}

double row_align_a(const tw::Problem& p) {
  return row_align(p.a_transpose == tw::Transpose::T ? p.size.k : p.size.m, p.a_dtype);
}

double row_align_b(const tw::Problem& p) {
  return row_align(p.b_transpose == tw::Transpose::T ? p.size.n : p.size.k, p.b_dtype);
}

// The cluster features as the README states them, for a cluster of x tiles
// along M and y along N and `usable` CUs.
std::array<float, kClusterN> reference_cluster(const tw::Problem& p,
                                               const tw::Config& c,
                                               std::int64_t x,
                                               std::int64_t y,
                                               double usable) {
  const double cdx      = static_cast<double>(std::max<std::int64_t>(x, 1));
  const double cdy      = static_cast<double>(std::max<std::int64_t>(y, 1));
  const double mt_m     = static_cast<double>(c.mt.m);
  const double mt_n     = static_cast<double>(c.mt.n);
  const double mt_k     = static_cast<double>(c.mt.k);
  const double nt_m     = std::ceil(static_cast<double>(p.size.m) / mt_m);
  const double nt_n     = std::ceil(static_cast<double>(p.size.n) / mt_n);
  const double k_iters  = std::ceil(static_cast<double>(p.size.k) / mt_k);
  const double batch    = static_cast<double>(p.batch);
  const double size     = cdx * cdy;
  const double blocks_m = std::ceil(nt_m / cdx);
  const double blocks_n = std::ceil(nt_n / cdy);
  const double fill     = (nt_m * nt_n) / std::max(blocks_m * cdx * blocks_n * cdy, 1.0);
  const double ratio    = (mt_m / cdy + mt_n / cdx) / (mt_m + mt_n);
  const double traffic  = batch * nt_m * nt_n * k_iters * mt_k *
                         (mt_m * bytes_per_element(p.a_dtype) / cdy +
                          mt_n * bytes_per_element(p.b_dtype) / cdx);
  const double worst = std::min(std::max(std::min(row_align_a(p), row_align_b(p)), 1.0), 16.0);
  const double misaligned = size > 1.0 ? 1.0 - std::log2(worst) / std::log2(16.0) : 0.0;
  const std::uint64_t slots =
      std::max<std::uint64_t>(static_cast<std::uint64_t>(usable) / static_cast<std::uint64_t>(size), 1);
  const double waves = std::ceil(blocks_m * blocks_n * batch / static_cast<double>(slots));
  return {static_cast<float>(std::log2(size)),
          static_cast<float>(fill),
          static_cast<float>(std::log2(ratio)),
          static_cast<float>(std::log2(std::max(traffic / usable, 1.0))),
          static_cast<float>(misaligned),
          static_cast<float>(std::log2(std::max(waves, 1.0)))};
}

std::array<float, kClusterN> cluster_of(const tw::Features& f) {
  std::array<float, kClusterN> out{};
  std::copy(f.interaction.begin() + kCluster, f.interaction.end(), out.begin());
  return out;
}

std::string golden_line(int index, const tw::Features& f) {
  std::string line          = "golden\t" + std::to_string(index) + "\t";
  std::vector<float> values = f.query;
  values.insert(values.end(), f.item.begin(), f.item.end());
  values.insert(values.end(), f.interaction.begin(), f.interaction.end());
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint32_t bits;
    std::memcpy(&bits, &values[i], sizeof bits);
    char hex[16];
    std::snprintf(hex, sizeof hex, "%s%08x", i > 0 ? "," : "", static_cast<unsigned>(bits));
    line += hex;
  }
  return line + "\n";
}

struct Random {
  std::mt19937_64 rng;

  explicit Random(std::uint64_t seed) : rng(seed) {}

  std::size_t below(std::size_t n) { return static_cast<std::size_t>(rng() % n); }

  template <typename T>
  T pick(std::initializer_list<T> values) {
    return *(values.begin() + below(values.size()));
  }

  tw::Problem problem() {
    const tw::DataType dts[] = {
        tw::DataType::BFloat16, tw::DataType::Half, tw::DataType::Float, tw::DataType::Float8};
    const auto dim = [&]() -> std::size_t {
      switch (below(4)) {
        case 0: return 1 + below(9000);
        case 1: return 128 * (1 + below(64));
        case 2: return 128 * (1 + below(64)) - 1;
        default: return 8 * (1 + below(2048));
      }
    };
    const std::size_t m = dim(), n = dim(), k = dim();
    return make_problem(m,
                        n,
                        k,
                        pick<std::size_t>({1, 1, 2, 8}),
                        dts[below(4)],
                        below(2) ? tw::Transpose::T : tw::Transpose::N,
                        below(2) ? tw::Transpose::T : tw::Transpose::N);
  }

  tw::Config config() {
    tw::Config c = make_config(pick<std::size_t>({16, 64, 128, 256}),
                               pick<std::size_t>({16, 64, 128, 256}),
                               pick<std::size_t>({32, 64, 128}));
    return clustered(c, pick<std::int64_t>({-1, 0, 1, 1, 2, 4, 8, 16}), pick<std::int64_t>({0, 1, 1, 2, 4}));
  }
};

}  // namespace

TEST_CASE("v4 models load and describe themselves", "[v4][loader]") {
  const tw::ModelPtr m     = load_spec(v4_one_cell());
  const tw::ModelInfo info = tw::describe(*m);
  CHECK(info.format_version == 3);
  CHECK(info.feature_catalog_hash == kV4Hash);
  CHECK(info.feature_spec_hash == spec_hash(cluster_attributes(), kV4Hash));
  CHECK(info.query_dim == kV4Q);
  CHECK(info.item_dim == kV4I + 2);
  CHECK(info.inter_dim == kV4X);
  CHECK(tw::feature_catalog_hashes() ==
        std::vector<std::string>{tw::feature_catalog_hash(), kV3Hash, kV4Hash, kV5Hash, "3fa1c4384ef42bfd"});
  CHECK(m->cluster_reads == std::array<int, 2>{{0, 1}});

  // The cluster dims are found wherever the spec lists them, and read as 1
  // where it does not.
  std::vector<AttrSpec> spec = sample_attributes();
  spec.insert(spec.begin() + 1, AttrSpec{"cluster_dim_y", 1, 0, {}});
  CHECK(load_spec(v4_one_cell(spec))->cluster_reads == std::array<int, 2>{{-1, 1}});
  CHECK(load_spec(v4_one_cell({}))->cluster_reads == std::array<int, 2>{{-1, -1}});
  CHECK(tw::describe(*load_spec(v4_one_cell({}))).item_dim == kV4I);
}

// Frozen: a trainer that writes v4 files computes the same values. A new
// value means the v4 features changed, which needs every v4 model to be
// trained again.
// Catalog v4p is v4 with the row alignments of the operands' pitch: on every
// golden case without a padded pitch its features are v4's, bit for bit, and
// it adds a TN case whose A and B are padded.
TEST_CASE("v4p is v4 with the pitch's row alignment", "[v4][catalog]") {
  const auto golden_lines = [](const std::string& text) {
    std::vector<std::string> out;
    for (std::size_t at = text.find("\ngolden\t"); at != std::string::npos;
         at = text.find("\ngolden\t", at + 1))
      out.push_back(text.substr(at + 1, text.find('\n', at + 1) - at - 1));
    return out;
  };
  const auto spec      = attribute_features(cluster_attributes());
  const std::string v4  = tw::detail::feature_spec_text(tw::detail::v4_catalog(), spec);
  const std::string v4p = tw::detail::feature_spec_text(tw::detail::v4p_catalog(), spec);
  const std::vector<std::string> a = golden_lines(v4), b = golden_lines(v4p);
  REQUIRE(a.size() == 6);
  REQUIRE(b.size() == 7);
  for (std::size_t c = 0; c < a.size(); ++c) CHECK(b[c] == a[c]);
  CHECK(v4p.rfind("3fa1c4384ef42bfd\nversion\t3\nquery\tlog2_m,log2_n,", 0) == 0);
  CHECK(mentions(v4p, ",schedule_auto,a_pitch_align,b_pitch_align\nitem\tlog2_mt_m,"));
  CHECK(mentions(v4p, ",log2_mc_bytes_per_cu,cluster_pitch_misaligned,log2_cluster_waves\n"));
  CHECK(tw::detail::find_catalog("3fa1c4384ef42bfd") == &tw::detail::v4p_catalog());
}

TEST_CASE("the v4 feature spec hash covers names, the spec and golden features", "[v4][catalog]") {
  CHECK(spec_hash({}, kV4Hash) == 0x1c45a079905d0d31ull);
  CHECK(spec_hash(sample_attributes(), kV4Hash) == 0x99596337cecee52cull);
  CHECK(spec_hash(cluster_attributes(), kV4Hash) == 0x3fd9692d0529ff98ull);
  // v3's are unchanged.
  CHECK(spec_hash({}) == 0x640b5d2e92a9f47full);
  CHECK(spec_hash(sample_attributes()) == 0x40d53a0bf908f951ull);
  CHECK(spec_hash(cluster_attributes()) == 0x3a58f7b49da57c41ull);
  CHECK(spec_hash(cluster_attributes(), kV3Hash) == spec_hash(cluster_attributes()));

  const std::string text = tw::detail::feature_spec_text(tw::detail::v4_catalog(),
                                                         attribute_features(cluster_attributes()));
  CHECK(text.rfind(std::string(kV4Hash) + "\nversion\t3\nquery\tlog2_m,log2_n,", 0) == 0);
  CHECK(mentions(text, ",schedule_auto,a_row_align,b_row_align\nitem\tlog2_mt_m,"));
  CHECK(mentions(text, ",ntb_norm,attr_cluster_dim_x,attr_cluster_dim_y\ninteraction\t"));
  CHECK(mentions(text,
                 ",reduction_atomic,log2_cluster_wgs,cluster_fill,log2_mc_traffic_ratio,"
                 "log2_mc_bytes_per_cu,cluster_misaligned,log2_cluster_waves\n"
                 "cluster_dim_x\t1\tidentity\ncluster_dim_y\t1\tidentity\ngolden\t0\t"));
  CHECK(mentions(text, "\ngolden\t5\t"));
  CHECK_FALSE(mentions(text, "\ngolden\t6\t"));

  // Golden cases 4 (a TN problem whose K rows are 2-byte aligned) and 5 (an
  // fp8 NN problem under a CU budget, with a tree reduction) are the features
  // compute_features gives for their inputs on a model with the golden arch
  // constants; case c sets spec entry j to (7j + 3c) mod 17 - 4.
  ModelSpec golden         = v4_one_cell();
  golden.parallel_mi_cu    = 4.0;
  golden.mi_default_cycles = 64.0;
  golden.mi_table          = {{16, 16, 32, static_cast<int>(tw::DataType::BFloat16), 16.0},
                              {16, 16, 128, static_cast<int>(tw::DataType::Float8), 16.0},
                              {16, 16, 4, static_cast<int>(tw::DataType::XFloat32), 32.0}};
  const tw::ModelPtr m     = load_spec(golden);
  const tw::Features f4    = tw::compute_features(*m,
                                               make_problem(8192, 7168, 4095),
                                               clustered(make_config(256, 256, 64), 8, -2),
                                               kHardware,
                                               tw::ExecutionContext{},
                                               tw::LaunchPlan{false, 304, tw::PartialReduction::None});
  tw::Problem p5 =
      make_problem(1000, 3000, 8192, 2, tw::DataType::Float8, tw::Transpose::N, tw::Transpose::N);
  p5.c_dtype            = tw::DataType::BFloat16;
  p5.d_dtype            = tw::DataType::BFloat16;
  const tw::Features f5 = tw::compute_features(*m,
                                               p5,
                                               clustered(make_config(128, 256, 128, 16, 16, 128), 11, 1),
                                               kHardware,
                                               tw::ExecutionContext{100, tw::Schedule::Default},
                                               tw::LaunchPlan{false, 240, tw::PartialReduction::Tree});
  CHECK(mentions(text, golden_line(4, f4) + golden_line(5, f5)));
}

TEST_CASE("v4 extends the v3 features bit for bit", "[v4][features]") {
  Random rnd(7);
  const tw::ModelPtr v4 = load_spec(v4_one_cell());
  const tw::ModelPtr v3 = load_spec(v3_one_cell());
  for (int i = 0; i < 400; ++i) {
    const tw::Problem p   = rnd.problem();
    const tw::Config c    = rnd.config();
    const tw::ExecutionContext ctx{rnd.pick<std::size_t>({0, 64, 200}),
                                   rnd.pick<tw::Schedule>({tw::Schedule::Default, tw::Schedule::Dynamic})};
    const tw::LaunchPlan plan{rnd.below(2) == 0, rnd.pick<std::size_t>({0, 304, 1000}),
                              rnd.pick<tw::PartialReduction>({tw::PartialReduction::None,
                                                              tw::PartialReduction::Tree})};
    const tw::Features f4 = tw::compute_features(*v4, p, c, kHardware, ctx, plan);
    const tw::Features f3 = tw::compute_features(*v3, p, c, kHardware, ctx, plan);
    REQUIRE(f4.query.size() == kV4Q);
    REQUIRE(f4.interaction.size() == kV4X);
    CHECK(std::equal(f3.query.begin(), f3.query.end(), f4.query.begin()));
    CHECK(f3.item == f4.item);
    CHECK(std::equal(f3.interaction.begin(), f3.interaction.end(), f4.interaction.begin()));
  }
}

TEST_CASE("v4 query features hold each operand's row alignment", "[v4][features]") {
  const tw::ModelPtr m = load_spec(v4_one_cell());
  const tw::Config c   = clustered(make_config(256, 256, 64), 1, 1);
  const auto q         = [&](const tw::Problem& p) {
    const tw::Features f = tw::compute_features(*m, p, c, kHardware);
    return std::make_pair(f.query[kRowAlignA], f.query[kRowAlignB]);
  };
  // BF16 TN: rows of A and B run along K; an odd K gives 2-byte rows, K a
  // multiple of 128 rows of 256 bytes or more (the cap).
  CHECK(q(make_problem(4096, 4096, 4095)) == std::make_pair(0.125f, 0.125f));
  CHECK(q(make_problem(4096, 4096, 4096)) == std::make_pair(1.0f, 1.0f));
  CHECK(q(make_problem(4096, 4096, 136)) == std::make_pair(0.5f, 0.5f));
  // NN: A's rows run along M, B's along K; NT: B's along N.
  CHECK(q(make_problem(1000, 4096, 4096, 1, tw::DataType::BFloat16, tw::Transpose::N,
                       tw::Transpose::N)) == std::make_pair(0.5f, 1.0f));
  CHECK(q(make_problem(1000, 4097, 4096, 1, tw::DataType::BFloat16, tw::Transpose::N,
                       tw::Transpose::T)) == std::make_pair(0.5f, 0.125f));
  // One-byte elements: an odd K is a 1-byte row.
  CHECK(q(make_problem(4096, 4096, 4095, 1, tw::DataType::Float8)) == std::make_pair(0.0f, 0.0f));

  Random rnd(11);
  for (int i = 0; i < 400; ++i) {
    const tw::Problem p = rnd.problem();
    INFO(p.size.m << "x" << p.size.n << "x" << p.size.k);
    CHECK(q(p) == std::make_pair(static_cast<float>(std::log2(row_align_a(p)) / 8.0),
                                 static_cast<float>(std::log2(row_align_b(p)) / 8.0)));
  }
}

TEST_CASE("v4 cluster features follow the kernel's cluster", "[v4][features]") {
  const tw::ModelPtr m = load_spec(v4_one_cell());
  const auto cluster   = [&](const tw::Problem& p, const tw::Config& c,
                           const tw::ExecutionContext& ctx = tw::ExecutionContext{}) {
    return cluster_of(tw::compute_features(*m, p, c, kHardware, ctx));
  };
  // A 4 x 2 cluster of 256 x 256 tiles on 32 x 28 tiles: 8 workgroups, the
  // tile grid fills whole clusters, A is read once per 2 tiles and B once per
  // 4, and the 112 clusters run in 3 waves of 38.
  const tw::Config c42 = clustered(make_config(256, 256, 64), 4, 2);
  const std::array<float, kClusterN> aligned = cluster(make_problem(8192, 7168, 4096), c42);
  CHECK(aligned[0] == 3.0f);
  CHECK(aligned[1] == 1.0f);
  CHECK(aligned[2] == static_cast<float>(std::log2(0.375)));
  CHECK(aligned[4] == 0.0f);
  CHECK(aligned[5] == static_cast<float>(std::log2(3.0)));
  // K rows of 2 bytes: the misaligned term of a clustered kernel.
  CHECK(cluster(make_problem(8192, 7168, 4095), c42)[4] == 0.75f);
  // A kernel without a cluster, and the cluster dims a spec does not read,
  // have neither the misaligned term nor a multicast cut.
  for (const tw::Config& c : {clustered(make_config(256, 256, 64), 1, 1), make_config(256, 256, 64)}) {
    const std::array<float, kClusterN> plain = cluster(make_problem(8192, 7168, 4095), c);
    CHECK(plain[0] == 0.0f);
    CHECK(plain[1] == 1.0f);
    CHECK(plain[2] == 0.0f);
    CHECK(plain[4] == 0.0f);
  }
  const tw::ModelPtr unread = load_spec(v4_one_cell(sample_attributes()));
  CHECK(cluster_of(tw::compute_features(*unread, make_problem(8192, 7168, 4095), c42, kHardware)) ==
        cluster(make_problem(8192, 7168, 4095), clustered(make_config(256, 256, 64), 1, 1)));
  // cluster_dim_x spans M tiles: 3 tiles along M leave a quarter of 2 x 1
  // clusters empty, while the even N tiles fill 1 x 2 clusters.
  CHECK(cluster(make_problem(768, 4096, 4096), clustered(make_config(256, 256, 64), 2, 1))[1] == 0.75f);
  CHECK(cluster(make_problem(768, 4096, 4096), clustered(make_config(256, 256, 64), 1, 2))[1] == 1.0f);
  // Waves count whole clusters on the usable CUs.
  CHECK(cluster(make_problem(8192, 7168, 4096), c42, tw::ExecutionContext{64})[5] ==
        static_cast<float>(std::log2(14.0)));

  Random rnd(13);
  for (int i = 0; i < 400; ++i) {
    const tw::Problem p = rnd.problem();
    const tw::Config c  = rnd.config();
    const std::size_t budget = rnd.pick<std::size_t>({0, 0, 64, 100, 303});
    const double usable      = budget == 0 ? 304.0 : static_cast<double>(budget);
    INFO(p.size.m << "x" << p.size.n << "x" << p.size.k << " batch " << p.batch << " MT" << c.mt.m
                  << "x" << c.mt.n << "x" << c.mt.k << " CD" << c.attributes[0].value << "_"
                  << c.attributes[1].value << " budget " << budget);
    CHECK(cluster(p, c, tw::ExecutionContext{budget}) ==
          reference_cluster(p, c, c.attributes[0].value, c.attributes[1].value, usable));
  }
}

TEST_CASE("v4 header defects are rejected", "[v4][loader]") {
  const ModelSpec good = v4_one_cell();
  REQUIRE(spec_error(good).empty());
  const auto with = [&](void (*edit)(ModelSpec&)) {
    ModelSpec s = good;
    edit(s);
    return spec_error(s);
  };
  // A v4 file whose hash covers the v3 features, or the v3 dims.
  CHECK(mentions(with([](ModelSpec& s) { s.spec_hash_override = spec_hash(cluster_attributes()); }),
                 "feature_spec_hash does not match"));
  CHECK(mentions(with([](ModelSpec& s) { s.q_dim = kV3Q; }), "feature dims"));
  CHECK(mentions(with([](ModelSpec& s) { s.x_dim = kV3X; }), "feature dims"));
  CHECK(mentions(with([](ModelSpec& s) { s.feature_hash = "ed2a43d8dd66ca6d"; }), "MLREC_v3 catalog"));
  // A v3 file with v4's dims or v4's spec hash.
  ModelSpec v3 = v3_one_cell();
  REQUIRE(spec_error(v3).empty());
  v3.q_dim = kV4Q;
  CHECK(mentions(spec_error(v3), "feature dims"));
  v3                    = v3_one_cell();
  v3.spec_hash_override = spec_hash(cluster_attributes(), kV4Hash);
  CHECK(mentions(spec_error(v3), "feature_spec_hash does not match"));
}

TEST_CASE("v4 rankings tell kernels apart by their cluster", "[v4][rank]") {
  // Two kernels that differ only in their cluster: one candidate each to a
  // model that reads the cluster dims, with scores that differ, and one
  // candidate to a model that does not.
  std::vector<tw::Config> pool = {clustered(make_config(256, 256, 64), 1, 1),
                                  clustered(make_config(256, 256, 64), 4, 2)};
  pool[1].index                = 1;
  const tw::Problem p          = make_problem(8192, 7168, 4096);
  const std::vector<tw::Result> reads =
      tw::rank_configs(*load_spec(v4_one_cell()), p, kHardware, tw::ExecutionContext{}, pool, kAll);
  REQUIRE(reads.size() == 2);
  CHECK(reads[0].scored);
  CHECK(reads[1].scored);
  CHECK(reads[0].score != reads[1].score);
  const std::vector<tw::Result> blind =
      tw::rank_configs(*load_spec(v4_one_cell({})), p, kHardware, tw::ExecutionContext{}, pool, kAll);
  REQUIRE(blind.size() == 2);
  CHECK(blind[0].score == blind[1].score);
  CHECK(blind[0].config_index == 0);
}

TEST_CASE("v4 pools rank alike through every entry point", "[v4][pool]") {
  Random rnd(37);
  std::vector<AttrSpec> spec = cluster_attributes();
  spec.push_back({"param_d", -1, 3, {-1, 1, 8, 16}});
  ModelSpec grid       = as_v4(grid_model(), spec);
  grid.schedules       = 0x7;
  grid.min_cu_fraction = 1.0 / 64.0;
  grid.v3_cascade_keys = 5;
  for (CellSpec& cell : grid.cells)
    if (cell.seed % 3 == 0) cell.signatures = {{128, 128, 64, 16, 16, 32, 0, 0}};
  const tw::ModelPtr m = load_spec(grid);
  for (int round = 0; round < 6; ++round) {
    std::vector<tw::Config> pool;
    const std::size_t n = 2 + rnd.below(40);
    for (std::size_t i = 0; i < n; ++i) {
      tw::Config c = rnd.config();
      if (rnd.below(4) == 0) c = clustered(make_config(128, 128, 64), rnd.pick<std::int64_t>({1, 2, 4}), 1);
      c.attributes.push_back({"param_d", rnd.pick<std::int64_t>({-1, 1, 8, 16})});
      c.index = pool.size();
      pool.push_back(c);
    }
    const tw::CandidateSet set(m, pool);
    if (round % 2 == 0) set.prepare();
    for (int i = 0; i < 20; ++i) {
      const tw::Problem p = rnd.problem();
      const tw::ExecutionContext ctx{rnd.pick<std::size_t>({0, 8, 32, 64}),
                                     rnd.pick<tw::Schedule>({tw::Schedule::Default,
                                                             tw::Schedule::Dynamic,
                                                             tw::Schedule::Auto})};
      for (std::size_t min_scored :
           {std::size_t{0}, std::size_t{3}, std::size_t{7}, std::size_t{20}, kAll}) {
        const std::vector<tw::Result> a = set.rank(p, test_hardware(), ctx, min_scored);
        CHECK(same_results(
            a,
            tw::rank_configs(
                *m, p, test_hardware(), ctx, pool, min_scored, tw::TieBreak::PoolOrder)));
        CHECK(same_results(set.rank_top(p, test_hardware(), ctx, min_scored),
                           scored_prefix(a, min_scored)));
      }
    }
  }
}
