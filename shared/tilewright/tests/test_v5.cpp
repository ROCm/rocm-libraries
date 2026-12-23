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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tw = tilewright;
using namespace tilewright_test;

namespace {

constexpr std::size_t kAll = static_cast<std::size_t>(-1);
// Where the v5 features follow v4's.
constexpr std::size_t kDeviceQ = kV4Q;
constexpr std::size_t kDeviceX = kV4X;

// A synthetic device: 120 CUs over 4 XCCs.
constexpr tw::DeviceDescriptor kDevice{120, 4, 65536, 2u << 20, 1000000, 4096, 2000000};

tw::Hardware hardware_of(const tw::DeviceDescriptor& d) {
  return tw::Hardware{d.cus, d.lds_bytes, d.l2_bytes, d};
}

const tw::Hardware kHardware = hardware_of(kDevice);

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

ModelSpec v5_one_cell(std::vector<AttrSpec> attributes = cluster_attributes(),
                      std::vector<tw::AxisRange> envelope = {}) {
  return one_cell(as_v5(ModelSpec{}, std::move(attributes), std::move(envelope)));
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

// The row alignment as the README states it, of a row pitch of `lead`
// elements.
double row_align(std::uint64_t lead, tw::DataType d) {
  const std::uint64_t bits = lead * static_cast<std::uint64_t>(bytes_per_element(d) * 8.0);
  if (bits == 0) return 256.0;
  std::uint64_t line = 1;
  while (line < 2048 && bits % (2 * line) == 0) line *= 2;
  return static_cast<double>(line) / 8.0;
}

double pitch_a(const tw::Problem& p) {
  return p.lda != 0 ? static_cast<double>(p.lda)
                    : static_cast<double>(p.a_transpose == tw::Transpose::T ? p.size.k : p.size.m);
}

double pitch_b(const tw::Problem& p) {
  return p.ldb != 0 ? static_cast<double>(p.ldb)
                    : static_cast<double>(p.b_transpose == tw::Transpose::T ? p.size.n : p.size.k);
}

// The device a v5 model's features read, as the README states it, on a
// device inside the model's envelope with `usable` CUs.
struct Device {
  double usable, cus_per_xcc, xccs, bandwidth, engine_hz, l2_total;
};

Device device_of(const tw::DeviceDescriptor& d, double usable) {
  Device v;
  v.usable      = usable;
  v.cus_per_xcc = usable / static_cast<double>(d.xccs);
  v.xccs        = static_cast<double>(d.xccs);
  v.engine_hz   = static_cast<double>(d.engine_clock_khz) * 1000.0;
  v.bandwidth   = static_cast<double>(d.memory_clock_khz) * 1000.0 *
                static_cast<double>(d.memory_bus_bits) / 8.0;
  v.l2_total = static_cast<double>(d.xccs) * static_cast<double>(d.l2_bytes);
  return v;
}

// Floats of `x` close to `y` (a reference computed in another order).
bool close(float x, double y) {
  return std::fabs(static_cast<double>(x) - y) <= 1e-5 * std::max(1.0, std::fabs(y));
}

// The v5 query features after v4's, by the README's definitions.
std::array<double, 4> reference_query(const tw::Problem& p, const Device& d) {
  const double m = static_cast<double>(p.size.m), n = static_cast<double>(p.size.n),
               k = static_cast<double>(p.size.k), b = static_cast<double>(p.batch);
  const double bytes = b * (m * k * bytes_per_element(p.a_dtype) + n * k * bytes_per_element(p.b_dtype) +
                            m * n * (bytes_per_element(p.c_dtype) + bytes_per_element(p.d_dtype)));
  return {std::log2(std::max(d.cus_per_xcc, 1.0)),
          std::log2(std::max(d.l2_total / d.usable, 1.0)),
          std::log2(std::max(d.bandwidth / (d.usable * d.engine_hz), 1e-3)),
          std::log2(std::max(bytes / d.bandwidth * 1e6, 1e-3))};
}

// The v5 interaction features after v4's, by the README's definitions, for a
// kernel of `mi_cycles` per instruction on a model with `parallel` MIs per CU.
std::array<double, 6> reference_pair(const tw::Problem& p,
                                     const tw::Config& c,
                                     std::int64_t x,
                                     std::int64_t y,
                                     const Device& d,
                                     double mi_cycles,
                                     double parallel) {
  const double cdx = static_cast<double>(std::max<std::int64_t>(x, 1));
  const double cdy = static_cast<double>(std::max<std::int64_t>(y, 1));
  const double mt_m = static_cast<double>(c.mt.m), mt_n = static_cast<double>(c.mt.n),
               mt_k = static_cast<double>(c.mt.k);
  const double nt_m    = std::ceil(static_cast<double>(p.size.m) / mt_m);
  const double nt_n    = std::ceil(static_cast<double>(p.size.n) / mt_n);
  const double k_iters = std::ceil(static_cast<double>(p.size.k) / mt_k);
  const double batch   = static_cast<double>(p.batch);
  const double size    = cdx * cdy;
  const double blocks  = std::ceil(nt_m / cdx) * std::ceil(nt_n / cdy);
  const double slots   = std::max(std::floor(d.cus_per_xcc / size), 1.0);
  const double waves   = std::ceil(blocks * batch / (d.xccs * slots));
  const double instructions =
      std::ceil(mt_m / static_cast<double>(c.mi.m)) * std::ceil(mt_n / static_cast<double>(c.mi.n)) *
      std::ceil(mt_k / static_cast<double>(c.mi.k));
  const double t_cmp = nt_m * nt_n * batch * k_iters * instructions * mi_cycles / parallel /
                       (d.usable * d.engine_hz) * 1e6;
  const double operands = batch * nt_m * nt_n * k_iters * mt_k *
                          (mt_m * bytes_per_element(p.a_dtype) / cdy +
                           mt_n * bytes_per_element(p.b_dtype) / cdx);
  const double out_bytes = static_cast<double>(p.size.m) * static_cast<double>(p.size.n) * batch *
                           (bytes_per_element(p.c_dtype) + bytes_per_element(p.d_dtype));
  const double t_traffic = (operands + out_bytes) / d.bandwidth * 1e6;
  const double working_set =
      nt_m * mt_m * mt_k * bytes_per_element(p.a_dtype) + nt_n * mt_n * mt_k * bytes_per_element(p.b_dtype);
  return {std::log2(slots),
          std::log2(std::max(waves, 1.0)),
          std::log2(std::max(t_cmp, 1e-3)),
          std::log2(std::max(t_traffic, 1e-3)),
          t_traffic / (t_traffic + t_cmp),
          std::min(working_set / d.l2_total, 2.0) / 2.0};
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

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool same_features(const tw::Features& a, const tw::Features& b) {
  return same_bits(a.query, b.query) && same_bits(a.item, b.item) &&
         same_bits(a.interaction, b.interaction);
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

  // `p` with padded leading dimensions about half the time.
  tw::Problem padded(tw::Problem p) {
    const std::size_t lead_a = p.a_transpose == tw::Transpose::T ? p.size.k : p.size.m;
    const std::size_t lead_b = p.b_transpose == tw::Transpose::T ? p.size.n : p.size.k;
    if (below(2) == 0) p.lda = lead_a + pick<std::size_t>({0, 1, 8, 64, 3});
    if (below(2) == 0) p.ldb = lead_b + pick<std::size_t>({0, 1, 8, 64, 5});
    if (below(3) == 0) p.ldc = p.ldd = p.size.m + 4;
    if (p.batch > 1 && below(2) == 0) p.stride_a = 1u << 26;
    return p;
  }

  tw::Config config() {
    tw::Config c = make_config(pick<std::size_t>({16, 64, 128, 256}),
                               pick<std::size_t>({16, 64, 128, 256}),
                               pick<std::size_t>({32, 64, 128}));
    return clustered(c, pick<std::int64_t>({-1, 0, 1, 1, 2, 4, 8, 16}), pick<std::int64_t>({0, 1, 1, 2, 4}));
  }

  tw::DeviceDescriptor device() {
    tw::DeviceDescriptor d;
    d.xccs             = pick<std::size_t>({1, 2, 3, 4, 6});
    d.cus              = d.xccs * pick<std::size_t>({8, 10, 20, 30});
    d.lds_bytes        = pick<std::size_t>({65536, 163840});
    d.l2_bytes         = pick<std::size_t>({1u << 20, 2u << 20, 6u << 20});
    d.memory_clock_khz = pick<std::size_t>({800000, 1000000, 1300000});
    d.memory_bus_bits  = pick<std::size_t>({2048, 4096, 8192});
    d.engine_clock_khz = pick<std::size_t>({1500000, 2000000, 2100000});
    return d;
  }
};

}  // namespace

TEST_CASE("v5 models load and describe their device envelope", "[v5][loader]") {
  const std::vector<tw::AxisRange> envelope = {{tw::DeviceAxis::UsableCus, 16, 128},
                                               {tw::DeviceAxis::CusPerXcc, 4, 32},
                                               {tw::DeviceAxis::EngineClockKhz, 1500000, 2100000}};
  const tw::ModelPtr m     = load_spec(v5_one_cell(cluster_attributes(), envelope));
  const tw::ModelInfo info = tw::describe(*m);
  CHECK(info.format_version == 3);
  CHECK(info.feature_catalog_hash == kV5Hash);
  CHECK(info.feature_spec_hash == spec_hash(cluster_attributes(), kV5Hash));
  CHECK(info.query_dim == kV5Q);
  CHECK(info.item_dim == kV5I + 2);
  CHECK(info.inter_dim == kV5X);
  CHECK(tw::feature_catalog_hashes() ==
        std::vector<std::string>{tw::feature_catalog_hash(), kV3Hash, kV4Hash, kV5Hash, "3fa1c4384ef42bfd"});
  REQUIRE(info.device_envelope.size() == 3);
  for (std::size_t i = 0; i < envelope.size(); ++i) {
    CHECK(info.device_envelope[i].axis == envelope[i].axis);
    CHECK(info.device_envelope[i].lo == envelope[i].lo);
    CHECK(info.device_envelope[i].hi == envelope[i].hi);
  }
  CHECK(tw::describe(*load_spec(v4_one_cell())).device_envelope.empty());
  const tw::DeviceDescriptor& t = info.training_device;
  const tw::DeviceDescriptor& w = ModelSpec{}.training_device;
  CHECK((t.cus == w.cus && t.xccs == w.xccs && t.lds_bytes == w.lds_bytes && t.l2_bytes == w.l2_bytes &&
         t.memory_clock_khz == w.memory_clock_khz && t.memory_bus_bits == w.memory_bus_bits &&
         t.engine_clock_khz == w.engine_clock_khz));
  CHECK(tw::describe(*load_spec(v4_one_cell())).training_device.cus == 0);
  CHECK(std::string(tw::device_axis_name(tw::DeviceAxis::MemoryBytesPerCuCycle)) ==
        "memory_bytes_per_cu_cycle");
  CHECK(std::string(tw::device_axis_name(tw::DeviceAxis::WgpPerSe)) == "wgp_per_se");
  CHECK(std::string(tw::device_axis_name(tw::DeviceAxis::LlcBytesPerCu)) == "llc_bytes_per_cu");
  CHECK(std::string(tw::device_axis_name(tw::DeviceAxis::Count)).empty());
  // A file that records none of the training device's further values.
  CHECK((t.se_per_xcc == 0 && t.wgp_per_se == 0 && t.memory_partitions == 0 && t.llc_bytes == 0));
}

TEST_CASE("v5 files record the training device's shader engines, partitions and cache",
          "[v5][loader]") {
  ModelSpec spec = v5_one_cell();
  spec.v3_serving_flags |= 0x8000;
  spec.device_extras = {{0, 2}, {1, 12}, {2, 4}, {3, std::uint64_t{64} << 20}};
  tw::DeviceDescriptor t = tw::describe(*load_spec(spec)).training_device;
  CHECK(t.se_per_xcc == 2);
  CHECK(t.wgp_per_se == 12);
  CHECK(t.memory_partitions == 4);
  CHECK(t.llc_bytes == (std::size_t{64} << 20));
  CHECK(t.cus == ModelSpec{}.training_device.cus);
  spec.device_extras = {{1, 12}};
  t                  = tw::describe(*load_spec(spec)).training_device;
  CHECK((t.se_per_xcc == 0 && t.wgp_per_se == 12 && t.memory_partitions == 0 && t.llc_bytes == 0));

  const auto with = [&](void (*edit)(ModelSpec&)) {
    ModelSpec s = spec;
    edit(s);
    return spec_error(s);
  };
  CHECK(mentions(with([](ModelSpec& s) { s.device_extras.clear(); }), "training device value count 0"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_extras = {{0, 1}, {1, 1}, {2, 1}, {3, 1}, {3, 1}}; }),
                 "training device value count 5"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_extras = {{4, 1}}; }),
                 "unknown training device value field 4"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_extras = {{2, 1}, {1, 1}}; }), "not strictly ascending"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_extras = {{1, 1}, {1, 1}}; }), "not strictly ascending"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_extras = {{1, 0}}; }), "the training device has wgp_per_se 0"));
  // Only with a device envelope.
  ModelSpec v4 = v4_one_cell();
  v4.v3_serving_flags |= 0x8000;
  v4.device_extras = {{1, 12}};
  CHECK(mentions(spec_error(v4), "record training device values without a device envelope"));
}

TEST_CASE("v5 headers without a valid device envelope are rejected", "[v5][loader]") {
  const ModelSpec good = v5_one_cell();
  REQUIRE(spec_error(good).empty());
  const auto with = [&](void (*edit)(ModelSpec&)) {
    ModelSpec s = good;
    edit(s);
    return spec_error(s);
  };
  CHECK(mentions(with([](ModelSpec& s) { s.v3_serving_flags &= ~0x4000u; }),
                 "must declare its device envelope"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_envelope.clear(); }), "device envelope count 0"));
  CHECK(mentions(with([](ModelSpec& s) {
                   const tw::AxisRange first = s.device_envelope[0];
                   s.device_envelope.resize(11, first);
                 }),
                 "device envelope count 11"));
  CHECK(mentions(with([](ModelSpec& s) {
                   s.device_envelope = {{static_cast<tw::DeviceAxis>(10), 1, 2}};
                 }),
                 "unknown device envelope axis 10"));
  CHECK(mentions(with([](ModelSpec& s) {
                   s.device_envelope = {{tw::DeviceAxis::Xccs, 1, 7}, {tw::DeviceAxis::UsableCus, 1, 7}};
                 }),
                 "not strictly ascending"));
  CHECK(mentions(with([](ModelSpec& s) {
                   s.device_envelope = {{tw::DeviceAxis::Xccs, 1, 7}, {tw::DeviceAxis::Xccs, 1, 7}};
                 }),
                 "not strictly ascending"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_envelope = {{tw::DeviceAxis::Xccs, 7, 5}}; }),
                 "range of xccs must satisfy 0 < lo <= hi"));
  CHECK(mentions(with([](ModelSpec& s) { s.device_envelope = {{tw::DeviceAxis::Xccs, 0, 4}}; }),
                 "0 < lo <= hi"));
  CHECK(mentions(with([](ModelSpec& s) {
                   s.device_envelope = {{tw::DeviceAxis::Xccs, 1, std::nan("")}};
                 }),
                 "non-finite device envelope upper bound"));
  CHECK(mentions(with([](ModelSpec& s) { s.training_device.xccs = 0; }),
                 "the device envelope's training device has xccs 0"));
  CHECK(mentions(with([](ModelSpec& s) { s.training_device.engine_clock_khz = 0; }),
                 "training device has engine_clock_khz 0"));
  // A v5 file whose hash covers the v4 features, or the v4 dims.
  CHECK(mentions(with([](ModelSpec& s) { s.spec_hash_override = spec_hash(cluster_attributes(), kV4Hash); }),
                 "feature_spec_hash does not match"));
  CHECK(mentions(with([](ModelSpec& s) { s.q_dim = kV4Q; }), "feature dims"));
  CHECK(mentions(with([](ModelSpec& s) { s.x_dim = kV4X; }), "feature dims"));
  // A v3 or v4 file that declares an envelope.
  for (ModelSpec s : {v3_one_cell(), v4_one_cell()}) {
    REQUIRE(spec_error(s).empty());
    s.v3_serving_flags |= 0x4000;
    s.device_envelope = wide_envelope();
    CHECK(mentions(spec_error(s), "reads no device descriptor"));
  }
}

// A header that ends anywhere inside the device envelope, the training
// device or the training device's extra values is refused: the loader never
// reads past the header.
TEST_CASE("v5 headers cut inside the device sections are rejected", "[v5][loader]") {
  ModelSpec spec = v5_one_cell();
  spec.v3_serving_flags |= 0x8000;
  spec.device_extras = {{0, 2}, {1, 12}};
  const Image full   = write_model(spec);
  REQUIRE(load_error(full).empty());
  const std::size_t begin = full.at.at("n_device_axes");
  const std::size_t end =
      full.at.count("n_provenance") != 0 ? full.at.at("n_provenance") : full.header_size;
  REQUIRE(begin < full.at.at("n_device_extras"));
  REQUIRE(full.at.at("n_device_extras") < end);
  for (std::size_t cut = begin; cut < end; ++cut) {
    Image image = full;
    image.bytes.assign(full.bytes.begin(), full.bytes.begin() + static_cast<std::ptrdiff_t>(cut));
    image.bytes.insert(image.bytes.end(),
                       full.bytes.begin() + static_cast<std::ptrdiff_t>(full.header_size),
                       full.bytes.end());
    image.header_size = cut;
    put_u32(image, full.at.at("header_size"), static_cast<std::uint32_t>(cut));
    INFO("header cut at byte " << cut << " of " << end);
    CHECK_FALSE(load_error(image).empty());
  }
}

// Frozen: a trainer that writes v5 files computes the same values. A new
// value means the v5 features changed, which needs every v5 model to be
// trained again.
TEST_CASE("the v5 feature spec hash covers names, the spec and golden features", "[v5][catalog]") {
  CHECK(spec_hash({}, kV5Hash) == 0xa889566bb44b662eull);
  CHECK(spec_hash(sample_attributes(), kV5Hash) == 0x715013765f1550d4ull);
  CHECK(spec_hash(cluster_attributes(), kV5Hash) == 0x8ba1f0d77cadff83ull);
  // v3's and v4's are unchanged.
  CHECK(spec_hash({}) == 0x640b5d2e92a9f47full);
  CHECK(spec_hash(cluster_attributes(), kV4Hash) == 0x3fd9692d0529ff98ull);

  const std::string text = tw::detail::feature_spec_text(tw::detail::v5_catalog(),
                                                         attribute_features(cluster_attributes()));
  CHECK(text.rfind(std::string(kV5Hash) + "\nversion\t3\nquery\tlog2_m,log2_n,", 0) == 0);
  CHECK(mentions(text,
                 ",schedule_auto,a_row_align,b_row_align,log2_cus_per_xcc,log2_l2_per_cu,"
                 "log2_mem_bytes_per_cu_cycle,log2_t_mem\nitem\tlog2_mt_m,"));
  CHECK(mentions(text, ",ntb_norm,attr_cluster_dim_x,attr_cluster_dim_y\ninteraction\t"));
  CHECK(mentions(text,
                 ",cluster_misaligned,log2_cluster_waves,log2_cluster_slots_xcc,"
                 "log2_cluster_waves_xcc,log2_t_cmp,log2_t_traffic,mem_bound_share,l2_fit_total\n"
                 "cluster_dim_x\t1\tidentity\ncluster_dim_y\t1\tidentity\ngolden\t0\t"));
  CHECK(mentions(text, "\ngolden\t7\t"));
  CHECK_FALSE(mentions(text, "\ngolden\t8\t"));

  // Golden cases 6 (a padded TN problem) and 7 (a batched fp8 NN problem
  // under a CU budget) are the features compute_features gives for their
  // inputs on a model with the golden arch constants and no envelope to
  // leave; case c sets spec entry j to (7j + 3c) mod 17 - 4.
  ModelSpec golden         = v5_one_cell();
  golden.parallel_mi_cu    = 4.0;
  golden.mi_default_cycles = 64.0;
  golden.mi_table          = {{16, 16, 32, static_cast<int>(tw::DataType::BFloat16), 16.0},
                              {16, 16, 128, static_cast<int>(tw::DataType::Float8), 16.0},
                              {16, 16, 4, static_cast<int>(tw::DataType::XFloat32), 32.0}};
  const tw::ModelPtr m = load_spec(golden);
  tw::Problem p6       = make_problem(4096, 5120, 8192);
  p6.lda               = 8200;
  p6.ldb               = 8193;
  const tw::Features f6 =
      tw::compute_features(*m,
                           p6,
                           clustered(make_config(256, 256, 64), -3, 4),
                           hardware_of({240, 6, 65536, 2097152, 1500000, 6144, 2100000}),
                           tw::ExecutionContext{},
                           tw::LaunchPlan{false, 240, tw::PartialReduction::None});
  tw::Problem p7 =
      make_problem(2000, 1000, 4096, 4, tw::DataType::Float8, tw::Transpose::N, tw::Transpose::N);
  p7.c_dtype            = tw::DataType::BFloat16;
  p7.d_dtype            = tw::DataType::BFloat16;
  const tw::Features f7 = tw::compute_features(
      *m,
      p7,
      clustered(make_config(128, 128, 128, 16, 16, 128), 0, 7),
      hardware_of({120, 5, 65536, 1048576, 900000, 2048, 1700000}),
      tw::ExecutionContext{50, tw::Schedule::Default},
      tw::LaunchPlan{true, 100, tw::PartialReduction::Parallel});
  CHECK(mentions(text, golden_line(6, f6) + golden_line(7, f7)));
}

TEST_CASE("v5 extends v4 on tight problems with the device's own CUs, LDS and L2", "[v5][features]") {
  Random rnd(5);
  const tw::ModelPtr v5 = load_spec(v5_one_cell());
  const tw::ModelPtr v4 = load_spec(v4_one_cell());
  for (int i = 0; i < 400; ++i) {
    const tw::Problem p          = rnd.problem();
    const tw::Config c           = rnd.config();
    const tw::DeviceDescriptor d = rnd.device();
    const tw::ExecutionContext ctx{rnd.pick<std::size_t>({0, 0, 16, 50}),
                                   rnd.pick<tw::Schedule>({tw::Schedule::Default, tw::Schedule::Dynamic})};
    const tw::LaunchPlan plan{rnd.below(2) == 0, rnd.pick<std::size_t>({0, 120, 1000}),
                              rnd.pick<tw::PartialReduction>({tw::PartialReduction::None,
                                                              tw::PartialReduction::Tree})};
    const tw::Features f5 = tw::compute_features(*v5, p, c, hardware_of(d), ctx, plan);
    const tw::Features f4 = tw::compute_features(*v4, p, c, hardware_of(d), ctx, plan);
    REQUIRE(f5.query.size() == kV5Q);
    REQUIRE(f5.interaction.size() == kV5X);
    CHECK(std::equal(f4.query.begin(), f4.query.end(), f5.query.begin()));
    CHECK(f4.item == f5.item);
    CHECK(std::equal(f4.interaction.begin(), f4.interaction.end(), f5.interaction.begin()));
  }
}

TEST_CASE("v5 reads the device descriptor in place of the hardware's other fields", "[v5][features]") {
  Random rnd(17);
  const tw::ModelPtr m = load_spec(v5_one_cell());
  for (int i = 0; i < 100; ++i) {
    const tw::Problem p          = rnd.padded(rnd.problem());
    const tw::Config c           = rnd.config();
    const tw::DeviceDescriptor d = rnd.device();
    const tw::ExecutionContext ctx{rnd.pick<std::size_t>({0, 16, 50})};
    tw::Hardware other{999, 12345, 777, d};
    CHECK(same_features(tw::compute_features(*m, p, c, other, ctx),
                        tw::compute_features(*m, p, c, hardware_of(d), ctx)));
    CHECK(tw::supports(*m, ctx, other) == tw::supports(*m, ctx, hardware_of(d)));
  }
  // The CU range is the descriptor's: a budget of 16 of the descriptor's 120
  // CUs is a fraction the model does not declare, whatever N_CU says.
  const tw::ExecutionContext sixteen{16};
  CHECK_FALSE(tw::supports(*m, sixteen, tw::Hardware{16, 65536, 2u << 20, kDevice}));
  CHECK(tw::supports(*m, tw::ExecutionContext{}, tw::Hardware{16, 65536, 2u << 20, kDevice}));
  // A value the descriptor leaves unknown is the training device's (unknown
  // CUs N_CU's first): the model ranks as on a device with that value.
  const tw::DeviceDescriptor trained = tw::describe(*m).training_device;
  REQUIRE(trained.cus == ModelSpec{}.training_device.cus);
  const std::vector<tw::Config> pool = {make_config(256, 256, 64), make_config(128, 256, 64),
                                        make_config(64, 64, 32)};
  for (int i = 0; i < 20; ++i) {
    const tw::Problem p = rnd.padded(rnd.problem());
    const tw::ExecutionContext ctx{rnd.pick<std::size_t>({0, 50})};
    for (std::size_t field = 0; field < 7; ++field) {
      tw::DeviceDescriptor unknown = kDevice;
      tw::DeviceDescriptor known   = kDevice;
      std::size_t* blank[]         = {&unknown.cus,
                                      &unknown.xccs,
                                      &unknown.lds_bytes,
                                      &unknown.l2_bytes,
                                      &unknown.memory_clock_khz,
                                      &unknown.memory_bus_bits,
                                      &unknown.engine_clock_khz};
      std::size_t* fill[]          = {&known.cus,
                                      &known.xccs,
                                      &known.lds_bytes,
                                      &known.l2_bytes,
                                      &known.memory_clock_khz,
                                      &known.memory_bus_bits,
                                      &known.engine_clock_khz};
      const std::size_t from[]     = {77,
                                      trained.xccs,
                                      trained.lds_bytes,
                                      trained.l2_bytes,
                                      trained.memory_clock_khz,
                                      trained.memory_bus_bits,
                                      trained.engine_clock_khz};
      *blank[field]                = 0;
      *fill[field]                 = from[field];
      INFO("field " << field);
      const tw::Hardware given{77, 999, 555, unknown};
      const tw::Features f = tw::compute_features(*m, p, pool[0], given, ctx);
      REQUIRE_FALSE(f.query.empty());
      CHECK(same_features(f, tw::compute_features(*m, p, pool[0], hardware_of(known), ctx)));
      const std::vector<tw::Result> got  = tw::rank_configs(*m, p, given, ctx, pool, kAll);
      const std::vector<tw::Result> want = tw::rank_configs(*m, p, hardware_of(known), ctx, pool, kAll);
      REQUIRE(got.size() == want.size());
      CHECK(got[0].scored);
      for (std::size_t j = 0; j < got.size(); ++j) {
        CHECK(got[j].config_index == want[j].config_index);
        CHECK(got[j].scored == want[j].scored);
        CHECK(got[j].score == want[j].score);
      }
    }
  }
  // Nothing known at all: the training device itself, its CUs too.
  const tw::Problem p = make_problem(4096, 4096, 4096);
  CHECK(same_features(tw::compute_features(*m, p, pool[0], tw::Hardware{}),
                      tw::compute_features(*m, p, pool[0], hardware_of(trained))));
  CHECK(tw::rank_configs(*m, p, tw::Hardware{}, pool)[0].scored);
}

TEST_CASE("v3 and v4 read no leading dimension and no device descriptor", "[v5][features]") {
  Random rnd(23);
  for (const tw::ModelPtr& m : {load_spec(v3_one_cell()), load_spec(v4_one_cell())}) {
    for (int i = 0; i < 300; ++i) {
      const tw::Problem tight = rnd.problem();
      const tw::Problem p     = rnd.padded(tight);
      const tw::Config c      = rnd.config();
      const tw::ExecutionContext ctx{rnd.pick<std::size_t>({0, 16, 50})};
      const tw::Hardware plain{120, 65536, 2u << 20};
      tw::Hardware described = plain;
      described.device       = rnd.device();
      const tw::Features want = tw::compute_features(*m, tight, c, plain, ctx);
      CHECK(same_features(tw::compute_features(*m, p, c, plain, ctx), want));
      CHECK(same_features(tw::compute_features(*m, p, c, described, ctx), want));
    }
  }
}

TEST_CASE("v5 row alignments read the operands' real pitch", "[v5][features]") {
  const tw::ModelPtr m = load_spec(v5_one_cell());
  const tw::Config c42 = clustered(make_config(256, 256, 64), 4, 2);
  const auto align     = [&](const tw::Problem& p) {
    const tw::Features f = tw::compute_features(*m, p, c42, kHardware);
    return std::make_pair(f.query[kV3Q], f.query[kV3Q + 1]);
  };
  const auto misaligned = [&](const tw::Problem& p) {
    return tw::compute_features(*m, p, c42, kHardware).interaction[kV3X + 4];
  };
  // BF16 TN with K a multiple of 128: tight rows of 256 bytes or more.
  tw::Problem p = make_problem(8192, 7168, 4096);
  CHECK(align(p) == std::make_pair(1.0f, 1.0f));
  CHECK(misaligned(p) == 0.0f);
  // A's pitch padded by one element: 2-byte rows of A, and the clustered
  // kernel's misaligned term of 2-byte rows.
  p.lda = 4097;
  CHECK(align(p) == std::make_pair(0.125f, 1.0f));
  CHECK(misaligned(p) == 0.75f);
  // B's padded to a 128-byte multiple: aligned again.
  p.lda = 0;
  p.ldb = 4160;
  CHECK(align(p) == std::make_pair(1.0f, 0.875f));
  CHECK(misaligned(p) == 0.0f);
  // NN: A's pitch is the one of its M rows.
  tw::Problem nn =
      make_problem(1000, 4096, 4096, 1, tw::DataType::BFloat16, tw::Transpose::N, tw::Transpose::N);
  nn.lda = 1001;
  CHECK(align(nn) == std::make_pair(0.125f, 1.0f));
  // ldc, ldd and the batch strides enter no feature.
  tw::Problem cd = make_problem(8192, 7168, 4096, 2);
  const tw::Features plain = tw::compute_features(*m, cd, c42, kHardware);
  cd.ldc = cd.ldd = 8200;
  cd.stride_a = cd.stride_b = cd.stride_c = cd.stride_d = 1u << 28;
  CHECK(same_features(tw::compute_features(*m, cd, c42, kHardware), plain));

  Random rnd(29);
  for (int i = 0; i < 400; ++i) {
    const tw::Problem q = rnd.padded(rnd.problem());
    INFO(q.size.m << "x" << q.size.n << "x" << q.size.k << " lda " << q.lda << " ldb " << q.ldb);
    CHECK(align(q) == std::make_pair(static_cast<float>(std::log2(row_align(pitch_a(q), q.a_dtype)) / 8.0),
                                     static_cast<float>(std::log2(row_align(pitch_b(q), q.b_dtype)) / 8.0)));
  }
}

TEST_CASE("v5 device features follow the device descriptor", "[v5][features]") {
  ModelSpec spec         = v5_one_cell();
  spec.parallel_mi_cu    = 4.0;
  spec.mi_default_cycles = 64.0;
  spec.mi_table          = {{16, 16, 32, static_cast<int>(tw::DataType::BFloat16), 16.0},
                            {16, 16, 128, static_cast<int>(tw::DataType::Float8), 8.0}};
  const tw::ModelPtr m   = load_spec(spec);
  const auto cycles      = [](const tw::Problem& p, const tw::Config& c) {
    if (c.mi.m == 16 && c.mi.n == 16 && c.mi.k == 32 && p.mi_dtype == tw::DataType::BFloat16)
      return 16.0;
    if (c.mi.m == 16 && c.mi.n == 16 && c.mi.k == 128 && p.mi_dtype == tw::DataType::Float8)
      return 8.0;
    return 64.0;
  };
  // A 2 x 2 cluster on 30 CUs per XCC: 7 clusters per XCC at once.
  const tw::Config c22 = clustered(make_config(256, 256, 64), 2, 2);
  const tw::Problem p  = make_problem(8192, 8192, 4096);
  const tw::Features f = tw::compute_features(*m, p, c22, kHardware);
  CHECK(f.query[kDeviceQ] == static_cast<float>(std::log2(30.0)));
  CHECK(close(f.query[kDeviceQ + 1], std::log2(4.0 * (2u << 20) / 120.0)));
  CHECK(f.interaction[kDeviceX] == static_cast<float>(std::log2(7.0)));
  // 32 x 32 tiles make 256 clusters, in ceil(256 / 28) = 10 waves.
  CHECK(f.interaction[kDeviceX + 1] == static_cast<float>(std::log2(10.0)));
  // A cluster larger than an XCC's CUs holds one slot.
  const tw::Config c88 = clustered(make_config(256, 256, 64), 8, 8);
  CHECK(tw::compute_features(*m, p, c88, kHardware).interaction[kDeviceX] == 0.0f);
  // Under a budget, each XCC keeps its share of the usable CUs.
  CHECK(tw::compute_features(*m, p, c22, kHardware, tw::ExecutionContext{60}).query[kDeviceQ] ==
        static_cast<float>(std::log2(15.0)));

  Random rnd(31);
  for (int i = 0; i < 600; ++i) {
    const tw::Problem q          = rnd.padded(rnd.problem());
    const tw::Config c           = rnd.config();
    const tw::DeviceDescriptor d = rnd.device();
    const std::size_t budget     = rnd.pick<std::size_t>({0, 0, d.cus / 2, d.cus - 1});
    const tw::ExecutionContext ctx{budget};
    const double usable = budget == 0 || budget >= d.cus ? static_cast<double>(d.cus)
                                                         : static_cast<double>(budget);
    INFO(q.size.m << "x" << q.size.n << "x" << q.size.k << " batch " << q.batch << " MT" << c.mt.m << "x"
                  << c.mt.n << "x" << c.mt.k << " CD" << c.attributes[0].value << "_"
                  << c.attributes[1].value << " cus " << d.cus << " xccs " << d.xccs << " budget "
                  << budget);
    const tw::Features g             = tw::compute_features(*m, q, c, hardware_of(d), ctx);
    const Device dev                 = device_of(d, usable);
    const std::array<double, 4> want = reference_query(q, dev);
    for (std::size_t j = 0; j < want.size(); ++j) CHECK(close(g.query[kDeviceQ + j], want[j]));
    const std::array<double, 6> pair =
        reference_pair(q, c, c.attributes[0].value, c.attributes[1].value, dev, cycles(q, c), 4.0);
    for (std::size_t j = 0; j < pair.size(); ++j) {
      INFO("pair feature " << j);
      CHECK(close(g.interaction[kDeviceX + j], pair[j]));
    }
  }
}

TEST_CASE("outside its device envelope a v5 ranking clamps the device axes", "[v5][envelope]") {
  // Trained on 8 to 30 CUs per XCC, 30 to 120 usable CUs and one engine clock.
  const std::vector<tw::AxisRange> envelope = {{tw::DeviceAxis::UsableCus, 30, 120},
                                               {tw::DeviceAxis::Xccs, 4, 4},
                                               {tw::DeviceAxis::CusPerXcc, 8, 30},
                                               {tw::DeviceAxis::EngineClockKhz, 2000000, 2000000}};
  ModelSpec spec           = v5_one_cell(cluster_attributes(), envelope);
  spec.min_cu_fraction     = 0.125;
  const tw::ModelPtr m     = load_spec(spec);
  const tw::ModelPtr wide  = load_spec(v5_one_cell());
  const tw::Problem p      = make_problem(8192, 8192, 4096);
  const tw::Config c       = clustered(make_config(256, 256, 64), 4, 4);
  const auto values        = [&](const tw::Hardware& h, const tw::ExecutionContext& ctx) {
    return tw::device_envelope_check(*m, h, ctx);
  };
  // Inside: every axis as the device gives it, and the features of a model
  // with no envelope to leave.
  std::vector<tw::DeviceAxisValue> in = values(kHardware, tw::ExecutionContext{});
  REQUIRE(in.size() == envelope.size());
  for (const tw::DeviceAxisValue& v : in) {
    INFO(tw::device_axis_name(v.axis));
    CHECK_FALSE(v.outside);
    CHECK(v.served == v.value);
  }
  CHECK(in[0].value == 120.0);
  CHECK(in[1].value == 4.0);
  CHECK(in[2].value == 30.0);
  CHECK(same_features(tw::compute_features(*m, p, c, kHardware), tw::compute_features(*wide, p, c, kHardware)));

  // A device of 64 CUs per XCC on 2 XCCs at a higher clock: the CUs per XCC
  // and the clock are clamped, the usable CUs and the XCC count reported.
  const tw::Hardware big = hardware_of({128, 2, 65536, 2u << 20, 1000000, 4096, 2200000});
  std::vector<tw::DeviceAxisValue> out = values(big, tw::ExecutionContext{});
  REQUIRE(out.size() == 4);
  CHECK(out[0].outside);
  CHECK(out[0].served == 128.0);
  CHECK(out[1].outside);
  CHECK(out[1].served == 2.0);
  CHECK(out[2].outside);
  CHECK(out[2].value == 64.0);
  CHECK(out[2].served == 30.0);
  CHECK(out[3].outside);
  CHECK(out[3].served == 2000000.0);
  // The features: per XCC 30 CUs, so 128 / 30 XCCs, at 2 GHz, with the
  // device's own memory bytes per CU cycle and L2 per CU.
  const tw::Features f = tw::compute_features(*m, p, c, big);
  CHECK(f.query[kDeviceQ] == static_cast<float>(std::log2(30.0)));
  CHECK(close(f.query[kDeviceQ + 1], std::log2(2.0 * (2u << 20) / 128.0)));
  const double bytes_per_cycle = 1000000.0 * 1000.0 * 4096.0 / 8.0 / (128.0 * 2200000.0 * 1000.0);
  CHECK(close(f.query[kDeviceQ + 2], std::log2(bytes_per_cycle)));
  CHECK(f.interaction[kDeviceX] == static_cast<float>(std::log2(std::floor(30.0 / 16.0))));
  CHECK(close(f.interaction[kDeviceX + 1], std::log2(std::ceil(64.0 / (128.0 / 30.0)))));
  // The features of v4 the device keeps: its own usable CUs.
  const tw::Features unclamped = tw::compute_features(*wide, p, c, big);
  CHECK(same_bits(std::vector<float>(f.query.begin(), f.query.begin() + kV4Q),
                  std::vector<float>(unclamped.query.begin(), unclamped.query.begin() + kV4Q)));
  CHECK(same_bits(std::vector<float>(f.interaction.begin(), f.interaction.begin() + kV4X),
                  std::vector<float>(unclamped.interaction.begin(), unclamped.interaction.begin() + kV4X)));

  // The usable CUs are those of the scoring context.
  std::vector<tw::DeviceAxisValue> budget = values(kHardware, tw::ExecutionContext{60});
  REQUIRE(budget.size() == 4);
  CHECK(budget[0].value == 60.0);
  CHECK(budget[2].value == 15.0);
  CHECK_FALSE(budget[2].outside);
  // No envelope: none.
  CHECK(tw::device_envelope_check(*load_spec(v4_one_cell()), kHardware, tw::ExecutionContext{}).empty());
  // A schedule the model does not serve: the axes of the one it does.
  const std::vector<tw::DeviceAxisValue> dynamic =
      values(kHardware, tw::ExecutionContext{60, tw::Schedule::Dynamic});
  REQUIRE(dynamic.size() == budget.size());
  for (std::size_t i = 0; i < dynamic.size(); ++i) {
    CHECK(dynamic[i].value == budget[i].value);
    CHECK(dynamic[i].outside == budget[i].outside);
  }
  // No descriptor: the training device's values with the hardware's CUs.
  tw::DeviceDescriptor trained = spec.training_device;
  trained.cus                  = 120;
  const std::vector<tw::DeviceAxisValue> blind = values(tw::Hardware{120, 65536, 2u << 20}, tw::ExecutionContext{});
  const std::vector<tw::DeviceAxisValue> own   = values(hardware_of(trained), tw::ExecutionContext{});
  REQUIRE(blind.size() == own.size());
  REQUIRE_FALSE(blind.empty());
  for (std::size_t i = 0; i < blind.size(); ++i) {
    CHECK(blind[i].value == own[i].value);
    CHECK(blind[i].served == own[i].served);
  }
}

TEST_CASE("outside its envelope a v5 pool can keep more keys for the full score", "[v5][envelope][rank]") {
  const std::vector<tw::AxisRange> envelope = {{tw::DeviceAxis::CusPerXcc, 8, 30}};
  ModelSpec spec       = v5_one_cell(cluster_attributes(), envelope);
  spec.v3_cascade_keys = 2;
  const tw::ModelPtr m = load_spec(spec);
  std::vector<tw::Config> pool;
  for (std::size_t mt : {64, 128, 256})
    for (std::int64_t x : {1, 2, 4}) {
      tw::Config c = clustered(make_config(mt, mt, 64), x, 1);
      c.index      = pool.size();
      pool.push_back(c);
    }
  const tw::Problem p     = make_problem(8192, 8192, 4096);
  const tw::Hardware big  = hardware_of({128, 2, 65536, 2u << 20, 1000000, 4096, 2000000});
  const auto scored_count = [](const std::vector<tw::Result>& r) {
    return std::count_if(r.begin(), r.end(), [](const tw::Result& x) { return x.scored; });
  };
  for (const std::size_t widen : {std::size_t{0}, std::size_t{5}}) {
    INFO("envelope_cascade_keys " << widen);
    const tw::PoolOptions options{tw::TieBreak::PoolOrder, nullptr, widen};
    const tw::CandidateSet set(m, pool, options);
    // Inside the envelope the model's cascade of 2, outside the wider one.
    const std::vector<tw::Result> inside = set.rank(p, kHardware, tw::ExecutionContext{}, 0);
    const std::vector<tw::Result> out    = set.rank(p, big, tw::ExecutionContext{}, 0);
    CHECK(scored_count(inside) == 2);
    CHECK(scored_count(out) == (widen == 0 ? 2 : 5));
    // Every entry point ranks alike.
    for (const tw::Hardware& h : {kHardware, big})
      for (std::size_t min_scored : {std::size_t{0}, std::size_t{1}, std::size_t{4}, kAll}) {
        const std::vector<tw::Result> a = set.rank(p, h, tw::ExecutionContext{}, min_scored);
        CHECK(same_results(a, tw::rank_configs(*m, p, h, tw::ExecutionContext{}, pool, options, min_scored)));
        CHECK(same_results(set.rank_top(p, h, tw::ExecutionContext{}, min_scored), scored_prefix(a, min_scored)));
      }
  }
}

TEST_CASE("v5 pools rank alike through every entry point", "[v5][pool]") {
  Random rnd(41);
  std::vector<AttrSpec> spec = cluster_attributes();
  spec.push_back({"param_d", -1, 3, {-1, 1, 8, 16}});
  ModelSpec grid       = as_v5(grid_model(), spec, {{tw::DeviceAxis::CusPerXcc, 4, 30}});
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
    const tw::PoolOptions options{tw::TieBreak::PoolOrder, nullptr, round % 3 == 0 ? std::size_t{9} : 0};
    const tw::CandidateSet set(m, pool, options);
    if (round % 2 == 0) set.prepare();
    for (int i = 0; i < 20; ++i) {
      const tw::Problem p = rnd.padded(rnd.problem());
      const tw::Hardware h = hardware_of(rnd.device());
      const tw::ExecutionContext ctx{rnd.pick<std::size_t>({0, 8, 32, 64}),
                                     rnd.pick<tw::Schedule>({tw::Schedule::Default,
                                                             tw::Schedule::Dynamic,
                                                             tw::Schedule::Auto})};
      for (std::size_t min_scored :
           {std::size_t{0}, std::size_t{3}, std::size_t{7}, std::size_t{20}, kAll}) {
        const std::vector<tw::Result> a = set.rank(p, h, ctx, min_scored);
        CHECK(same_results(a, tw::rank_configs(*m, p, h, ctx, pool, options, min_scored)));
        CHECK(same_results(set.rank_top(p, h, ctx, min_scored), scored_prefix(a, min_scored)));
      }
    }
  }
}

TEST_CASE("the envelope check reports every axis whatever mode the context asks for", "[v5][envelope]") {
  const std::vector<tw::AxisRange> envelope = {{tw::DeviceAxis::UsableCus, 30, 120},
                                               {tw::DeviceAxis::Xccs, 4, 4},
                                               {tw::DeviceAxis::CusPerXcc, 8, 30},
                                               {tw::DeviceAxis::WgpPerSe, 15, 15},
                                               {tw::DeviceAxis::MemoryPartitions, 1, 1}};
  ModelSpec spec       = v5_one_cell(cluster_attributes(), envelope);
  spec.min_cu_fraction = 0.125;
  // A model that serves calls with a uniform summation order only.
  spec.v3_serving_flags |= 0x2000 | 0x8000;
  spec.uso_modes       = 0x2;
  spec.device_extras   = {{1, 15}, {2, 1}};
  const tw::ModelPtr m = load_spec(spec);
  tw::ExecutionContext on;
  on.uniform_summation_order = true;
  const tw::ExecutionContext off;
  REQUIRE_FALSE(tw::scoring_context(*m, off, kHardware));
  // Fewer XCCs and more CUs per XCC than the model was trained on.
  const tw::Hardware few = hardware_of({64, 2, 65536, 2u << 20, 1000000, 4096, 2000000});
  for (const tw::Hardware& h : {kHardware, few}) {
    const std::vector<tw::DeviceAxisValue> a = tw::device_envelope_check(*m, h, off);
    const std::vector<tw::DeviceAxisValue> b = tw::device_envelope_check(*m, h, on);
    REQUIRE(a.size() == envelope.size());
    REQUIRE(b.size() == envelope.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      INFO(tw::device_axis_name(a[i].axis));
      CHECK(a[i].axis == b[i].axis);
      CHECK(a[i].value == b[i].value);
      CHECK(a[i].served == b[i].served);
      CHECK(a[i].outside == b[i].outside);
    }
  }
  const std::vector<tw::DeviceAxisValue> c = tw::device_envelope_check(*m, few, on);
  CHECK(c[1].outside);
  CHECK(c[2].outside);
  CHECK(c[2].served == 30.0);
  // Unknown WGPs per shader engine and memory partitions: the training
  // device's, inside the envelope.
  CHECK(c[3].value == 15.0);
  CHECK_FALSE(c[3].outside);
  CHECK(c[4].value == 1.0);
  // Known and outside: reported, not clamped, and read by no feature.
  tw::Hardware masked             = few;
  masked.device.wgp_per_se        = 8;
  masked.device.memory_partitions = 4;
  const std::vector<tw::DeviceAxisValue> d = tw::device_envelope_check(*m, masked, on);
  CHECK(d[3].outside);
  CHECK(d[3].served == 8.0);
  CHECK(d[4].outside);
  CHECK(d[4].served == 4.0);
  const tw::Problem p  = make_problem(8192, 8192, 4096);
  const tw::Config c22 = clustered(make_config(256, 256, 64), 2, 2);
  CHECK(same_features(tw::compute_features(*m, p, c22, masked, on), tw::compute_features(*m, p, c22, few, on)));
  // The model ranks nothing in the mode it does not serve and every config
  // in the one it does, on either device.
  const std::vector<tw::Config> pool = {make_config(256, 256, 64), make_config(128, 128, 64), c22};
  for (const tw::Hardware& h : {kHardware, few, masked}) {
    for (const tw::Result& r : tw::rank_configs(*m, p, h, off, pool, kAll)) CHECK_FALSE(r.scored);
    for (const tw::Result& r : tw::rank_configs(*m, p, h, on, pool, kAll)) CHECK(r.scored);
  }
}

TEST_CASE("a v5 model ranks on any device, inside its envelope or far outside it", "[v5][envelope][rank]") {
  const std::vector<tw::AxisRange> envelope = {{tw::DeviceAxis::UsableCus, 60, 120},
                                               {tw::DeviceAxis::Xccs, 4, 4},
                                               {tw::DeviceAxis::CusPerXcc, 15, 30},
                                               {tw::DeviceAxis::MemoryBytesPerCuCycle, 1, 2},
                                               {tw::DeviceAxis::L2BytesPerCu, 65536, 131072},
                                               {tw::DeviceAxis::EngineClockKhz, 2000000, 2000000},
                                               {tw::DeviceAxis::SePerXcc, 2, 2},
                                               {tw::DeviceAxis::WgpPerSe, 15, 15},
                                               {tw::DeviceAxis::MemoryPartitions, 1, 1},
                                               {tw::DeviceAxis::LlcBytesPerCu, 262144, 524288}};
  ModelSpec spec       = v5_one_cell(cluster_attributes(), envelope);
  spec.min_cu_fraction = 1.0 / 64.0;
  spec.v3_serving_flags |= 0x8000;
  spec.device_extras   = {{0, 2}, {1, 15}, {2, 1}, {3, std::uint64_t{40} << 20}};
  const tw::ModelPtr m = load_spec(spec);
  std::vector<tw::Config> pool;
  for (std::size_t mt : {64, 128, 256})
    for (std::int64_t x : {1, 2, 4}) {
      tw::Config c = clustered(make_config(mt, mt, 64), x, 1);
      c.index      = pool.size();
      pool.push_back(c);
    }
  // Far below and far above every axis; the LDS still holds the pool's
  // tiles, which no envelope bounds.
  std::vector<tw::Hardware> devices = {
      kHardware,
      tw::Hardware{},
      tw::Hardware{8, 0, 0, {8, 1, 163840, 1u << 18, 200000, 128, 500000, 1, 8, 8, 1u << 16}},
      tw::Hardware{1024, 0, 0, {1024, 16, 262144, 1u << 26, 4000000, 65536, 4000000, 8, 64, 1, 1u << 30}},
      tw::Hardware{200, 65536, 2u << 20, {0, 6, 0, 0, 3000000, 0, 0, 0, 4, 0, 0}}};
  Random rnd(43);
  for (int i = 0; i < 40; ++i) devices.push_back(hardware_of(rnd.device()));
  for (const tw::Problem& p : {make_problem(8192, 8192, 4096), make_problem(4096, 2048, 8192)}) {
    for (const tw::Hardware& h : devices) {
      for (const std::size_t budget : {std::size_t{0}, std::size_t{4}, std::size_t{100000}}) {
        INFO("cus " << h.device.cus << " xccs " << h.device.xccs << " budget " << budget);
        const tw::ExecutionContext ctx{budget};
        const std::vector<tw::Result> r = tw::rank_configs(*m, p, h, ctx, pool, kAll);
        REQUIRE(r.size() == pool.size());
        for (const tw::Result& x : r) CHECK(x.scored);
        CHECK(tw::device_envelope_check(*m, h, ctx).size() == envelope.size());
      }
    }
  }
}

TEST_CASE("the cluster fit leaves out the configs whose clusters a device cannot place",
          "[v5][cluster_fit][rank]") {
  // Clusters of 1, 2, 4, 8 and 16 workgroups on each of three tiles.
  std::vector<tw::Config> pool;
  for (std::size_t mt : {64, 128, 256})
    for (const auto& [x, y] : {std::pair<std::int64_t, std::int64_t>{1, 1}, {2, 1}, {2, 2}, {4, 2}, {4, 4}}) {
      tw::Config c = clustered(make_config(mt, mt, 64), x, y);
      c.index      = pool.size();
      pool.push_back(c);
    }
  const auto workgroups = [&](std::size_t i) {
    return static_cast<std::size_t>(pool[i].attributes[0].value * pool[i].attributes[1].value);
  };
  // A config with a third cluster dimension, and one with no cluster
  // attribute at all (one workgroup).
  tw::Config deep = clustered(make_config(128, 64, 64), 2, 2);
  deep.attributes.push_back({"cluster_dim_z", 2});
  deep.index = pool.size();
  pool.push_back(deep);
  tw::Config bare = make_config(64, 128, 64);
  bare.index      = pool.size();
  pool.push_back(bare);
  const auto size_of = [&](std::size_t i) {
    return i == pool.size() - 2 ? std::size_t{8} : i == pool.size() - 1 ? std::size_t{1} : workgroups(i);
  };
  const tw::Problem p = make_problem(8192, 8192, 4096);
  const tw::ExecutionContext ctx;
  for (const tw::ModelPtr& m : {load_spec(v3_one_cell()),
                                load_spec(v3_one_cell(sample_attributes())),
                                load_spec(v4_one_cell()),
                                load_spec(v5_one_cell())}) {
    const tw::CandidateSet set(m, pool);
    const tw::CandidateSet prior_set(m, pool, tw::PoolOptions{tw::TieBreak::Prior});
    const std::vector<tw::Result> unbounded = tw::rank_configs(*m, p, kHardware, ctx, pool, kAll);
    REQUIRE(unbounded.size() == pool.size());
    for (const std::size_t wgp : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8},
                                  std::size_t{15}, std::size_t{16}, std::size_t{64}}) {
      INFO("wgp_per_se " << wgp);
      tw::Hardware h        = kHardware;
      h.device.wgp_per_se   = wgp;
      const std::vector<tw::Result> got = tw::rank_configs(*m, p, h, ctx, pool, kAll);
      REQUIRE(got.size() == pool.size());
      // Each config once; the scored ones fit, the others are unscored.
      std::vector<char> seen(pool.size(), 0);
      for (const tw::Result& r : got) {
        REQUIRE(r.config_index < pool.size());
        CHECK(seen[r.config_index] == 0);
        seen[r.config_index] = 1;
        if (size_of(r.config_index) > wgp) CHECK_FALSE(r.scored);
      }
      // The ranking of the configs that fit, as if the pool held them alone.
      std::vector<tw::Config> fit;
      std::vector<std::size_t> position;
      for (std::size_t i = 0; i < pool.size(); ++i)
        if (size_of(i) <= wgp) {
          fit.push_back(pool[i]);
          position.push_back(i);
        }
      std::vector<tw::Result> alone = tw::rank_configs(*m, p, h, ctx, fit, kAll);
      std::vector<tw::Result> want;
      for (const tw::Result& r : alone)
        if (r.scored) want.push_back(tw::Result{position[r.config_index], r.score, true});
      for (std::size_t i = 0; i < pool.size(); ++i)
        if (std::none_of(want.begin(), want.end(), [&](const tw::Result& r) { return r.config_index == i; }))
          want.push_back(tw::Result{i, 0.0, false});
      CHECK(same_results(got, want));
      // A bound every cluster fits changes nothing.
      if (wgp >= 16) CHECK(same_results(got, unbounded));
      // Every entry point ranks alike.
      CHECK(same_results(set.rank(p, h, ctx, kAll), got));
      for (const std::size_t k : {std::size_t{1}, std::size_t{3}, kAll})
        CHECK(same_results(set.rank_top(p, h, ctx, k), scored_prefix(got, k)));
      std::vector<double> prior(pool.size());
      for (std::size_t i = 0; i < prior.size(); ++i) prior[i] = static_cast<double>(pool.size() - i);
      CHECK(same_results(prior_set.rank(p, h, ctx, kAll, &prior),
                         tw::rank_configs(*m, p, h, ctx, pool, kAll, tw::TieBreak::Prior, &prior)));
      const std::vector<double> short_prior(pool.size() - 1, 0.0);
      CHECK_THROWS_AS(prior_set.rank(p, h, ctx, kAll, &short_prior), std::invalid_argument);
    }
    // Without a bound (0): every config, as before.
    CHECK(same_results(set.rank(p, kHardware, ctx, kAll), unbounded));
  }
}

TEST_CASE("a v5 spec naming temporal_hint_d keys and scores kernels by that hint",
          "[v5][attributes]") {
  // The cluster identity rule's spec, the cluster shape and the raw temporal
  // hints, without and with the hint of D.
  std::vector<AttrSpec> without = cluster_attributes();
  without.push_back({"temporal_hint_a", 0, 0, {}});
  without.push_back({"temporal_hint_b", 0, 0, {}});
  std::vector<AttrSpec> with = without;
  with.push_back({"temporal_hint_d", 0, 0, {}});
  // Three configs that only the hint of D tells apart: 0, 1, and none, as a
  // TensileLite that does not hand it to the engine describes a kernel.
  std::vector<tw::Config> pool;
  for (const std::int64_t hint : {0, 1, -1}) {
    tw::Config c = clustered(make_config(128, 128, 64), 2, 1);
    c.attributes.push_back({"temporal_hint_a", 1});
    c.attributes.push_back({"temporal_hint_b", 0});
    if (hint >= 0) c.attributes.push_back({"temporal_hint_d", hint});
    c.index = pool.size();
    pool.push_back(c);
  }
  const tw::Problem p = make_problem(4096, 4096, 4096);
  const tw::ExecutionContext ctx;
  for (const bool named : {false, true}) {
    INFO((named ? "the spec names temporal_hint_d" : "the spec leaves it out"));
    const tw::ModelPtr m                 = load_spec(v5_one_cell(named ? with : without));
    const std::vector<std::string> names = tw::attribute_names(*m);
    CHECK(std::count(names.begin(), names.end(), "temporal_hint_d") == (named ? 1 : 0));
    const tw::Features none = tw::compute_features(*m, p, pool[2], kHardware);
    CHECK(same_features(tw::compute_features(*m, p, pool[0], kHardware), none));
    CHECK(same_features(tw::compute_features(*m, p, pool[1], kHardware), none) == !named);
    std::vector<double> score(pool.size(), 0.0);
    for (const tw::Result& r : tw::rank_configs(*m, p, kHardware, ctx, pool, kAll)) {
      CHECK(r.scored);
      score[r.config_index] = r.score;
    }
    // A config without the hint is one candidate with the config whose hint
    // is the spec's default.
    CHECK(score[0] == score[2]);
    CHECK((score[0] == score[1]) == !named);
  }
}
