// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "common.hpp"
#include "origami/edit_delta.hpp"
#include "origami/simulator/tensilelite/formocast_simulator.hpp"

namespace {
using namespace origami;
using namespace origami::edit_delta;

const auto hardware = hardware_t::get_hardware_for_arch(hardware_t::architecture_t::gfx942,
                                                        304,
                                                        65536,
                                                        524288,
                                                        4194304,
                                                        2100000);
const auto problem  = make_problem(2048, 512, 1024);

config_t incumbent() {
  auto config                          = make_config(128, 128, 32, 32, 32, 8, false, 4, 2, 0, 0, 0);
  config.tensile().global_split_u      = 4;
  config.tensile().global_accumulation = 3;
  config.tensile().math_clocks_unrolled_loop = 2048;
  return config;
}

const auto gfx1250 = hardware_t::get_hardware_for_arch(hardware_t::architecture_t::gfx1250,
                                                       256,
                                                       327680,
                                                       512 * 1024,
                                                       4 << 20,
                                                       2400000);

config_t fixed_mapping() {
  auto config                  = make_config(128, 128, 32, 16, 16, 32, false, 4, 1, 0, 0, 0);
  config.tensile().tdm_inst    = 3;
  config.tensile().source_swap = true;
  return config;
}

TEST_CASE("Edit delta: endpoints match the selected backend in microseconds", "[edit_delta]") {
  const auto base = incumbent();
  auto edited     = base;
  SECTION("GSU removal") { edited.tensile().global_split_u = 1; }
  SECTION("WGM change") { edited.workgroup_mapping = 1; }

  for (const auto& [name, backend] : backends()) {
    CAPTURE(name);
    const bool simulated = name == "formocast";
    const auto result    = score(problem, hardware, base, edited, name);
    CAPTURE(result.detail);
    if (!simulated) {
      const char* field =
          edited.workgroup_mapping == base.workgroup_mapping ? "GlobalSplitU" : "WorkGroupMapping";
      CHECK(result.status == status_t::unsupported);
      CHECK(result.detail.find(field) != std::string::npos);
      CHECK(backend.accuracy_ref == "not applicable");
      continue;
    }
    auto expected = [&](config_t config) {
      config.prediction_mode = prediction_modes_t::simulation;
      return gemm::compute_total_latency(problem, hardware, config);
    };
    REQUIRE(result.status == status_t::ok);
    CHECK(result.base_us == expected(base));
    CHECK(result.edit_us == expected(edited));
    CHECK(std::isfinite(result.predicted_delta_pct));
    CHECK(result.predicted_delta_pct == Catch::Approx(100 * (result.edit_us / result.base_us - 1)));
    CHECK(result.base_us != result.edit_us);
    const auto repeat = score(problem, hardware, base, edited, name);
    CHECK(result.base_us == repeat.base_us);
    CHECK(result.edit_us == repeat.edit_us);
    CHECK(result.predicted_delta_pct == repeat.predicted_delta_pct);
    CHECK(result.detail == repeat.detail);
    CHECK_FALSE(backend.accuracy_ref.empty());
    CHECK(backend.eval_ms_median > 0);
  }
  CHECK(base == incumbent());
}

TEST_CASE("Edit delta: estimation observes fixed gfx1250 WGM, not GSU", "[edit_delta]") {
  const auto base          = fixed_mapping();
  auto edited              = base;
  edited.workgroup_mapping = 1;
  const auto result        = score(problem, gfx1250, base, edited);
  CAPTURE(result.detail);
  REQUIRE(result.status == status_t::ok);
  const double divisor = gfx1250.compute_clock_ghz * 1000;
  CHECK(result.base_us == gemm::compute_total_latency(problem, gfx1250, base) / divisor);
  CHECK(result.edit_us == gemm::compute_total_latency(problem, gfx1250, edited) / divisor);
  CHECK(score(problem, gfx1250, base, edited).predicted_delta_pct == result.predicted_delta_pct);
  edited                          = base;
  edited.tensile().global_split_u = 2;
  CHECK(score(problem, gfx1250, base, edited).status == status_t::unsupported);
}

TEST_CASE("Edit delta: reject invalid or substituted launches before scoring", "[edit_delta]") {
  auto shape  = problem;
  auto device = hardware;
  auto base   = incumbent();
  auto edited = base;
  SECTION("zero M") { shape.size.m = 0; }
  SECTION("missing type") { shape.mi_dtype = data_type_t::None; }
  SECTION("bad clock") { device.compute_clock_ghz = 0; }
  SECTION("invalid hardware") { device.NUM_XCD = 0; }
  SECTION("invalid shape for simulator allocations") {
    shape.batch = std::numeric_limits<size_t>::max();
  }
  SECTION("tile changed") { edited.mt.m = 64; }
  SECTION("solution changed") { ++edited.index; }
  SECTION("occupancy changed") { ++edited.occupancy; }
  SECTION("multiple edits") {
    edited.tensile().global_split_u = 1;
    edited.workgroup_mapping        = 1;
  }
  SECTION("invalid split") { edited.tensile().global_split_u = 0; }
  SECTION("invalid mapping") { edited.workgroup_mapping = std::numeric_limits<int>::min(); }
  SECTION("unresolved mapping") { base.workgroup_mapping = 0; }
  SECTION("invalid XCC group") {
    base.tensile().workgroup_mapping_xcc_group = edited.tensile().workgroup_mapping_xcc_group = -2;
  }
  SECTION("invalid wave count") { base.tensile().wave_num = edited.tensile().wave_num = 0; }
  SECTION("wave32 on gfx942") {
    base.tensile().wavefront_size = edited.tensile().wavefront_size = 32;
  }
  SECTION("inconsistent wave group") {
    base.tensile().wave_group_m = edited.tensile().wave_group_m = 1;
    base.tensile().wave_group_n = edited.tensile().wave_group_n = 1;
  }
  SECTION("oversized wave group") {
    base.tensile().wave_group_m = edited.tensile().wave_group_m = 33;
  }
  SECTION("oversized local split") {
    base.tensile().local_split_u = edited.tensile().local_split_u = 32;
  }
  SECTION("invalid operand layout") { shape.a_transpose = transpose_t::Count; }
  SECTION("invalid wavefront") {
    base.tensile().wavefront_size = edited.tensile().wavefront_size = 1;
  }
  SECTION("oversized vector") { base.gwvw_d = edited.gwvw_d = std::numeric_limits<size_t>::max(); }
  SECTION("invalid instruction") { base.mi = edited.mi = {3, 5, 7}; }
  SECTION("unsupported Stream-K kernel") { base.stream_k = edited.stream_k = 3; }
  SECTION("no TensileLite parameters") { base.backend = edited.backend = std::monostate{}; }
  for (const auto& [name, backend] : backends()) {
    const auto result = score(shape, device, base, edited, name);
    CAPTURE(name, result.detail);
    CHECK(result.status == status_t::unsupported);
    CHECK_FALSE(result.detail.empty());
  }
}

TEST_CASE("Edit delta: filter both backends' finite rejection sentinels", "[edit_delta]") {
  auto config          = incumbent();
  config.cache_hints_a = 4;
  CHECK(score(problem, hardware, config, config).status == status_t::unsupported);
  config.cache_hints_a = 0;
  const auto small     = make_problem(8, 512, 1024);
  CHECK(score(small, hardware, config, config, "formocast").status == status_t::unsupported);
  auto smaller = hardware;
  smaller.N_CU = 228;
  CHECK(score(problem, smaller, config, config, "formocast").status == status_t::unsupported);
  config.tensile().workgroup_mapping_xcc = 3;
  CHECK(score(problem, hardware, config, config, "formocast").status == status_t::unsupported);
  config.tensile().workgroup_mapping_xcc       = 2;
  config.tensile().workgroup_mapping_xcc_group = 3;
  const auto uneven = score(problem, hardware, config, config, "formocast");
  CHECK(uneven.status == status_t::unsupported);
  CHECK(uneven.detail.find("XCC group") != std::string::npos);
  config = incumbent();
  CHECK(score(problem, make_hardware(1250), config, config, "formocast").status ==
        status_t::unsupported);
}

TEST_CASE("Edit delta: Formocast needs the loop clocks of a kernel", "[edit_delta]") {
  auto base                                = incumbent();
  base.tensile().math_clocks_unrolled_loop = 0;
  auto edited                              = base;
  edited.tensile().global_split_u          = 1;
  const auto result                        = score(problem, hardware, base, edited, "formocast");
  CHECK(result.status == status_t::unsupported);
  CHECK(result.detail.find("loop clocks") != std::string::npos);
}

TEST_CASE("Edit delta: Formocast's own table says which architectures it simulates",
          "[edit_delta]") {
  using arch_t     = hardware_t::architecture_t;
  size_t simulated = 0, refused_by_name = 0;
  for (int index = 0; index < static_cast<int>(arch_t::Count); ++index) {
    const auto arch = static_cast<arch_t>(index);
    CAPTURE(hardware_t::arch_enum_to_name(arch));
    bool known = true;
    try {
      Formocast{}.getHardwareConstants(arch);
    } catch (const std::runtime_error&) { known = false; }
    simulated += known;
    const auto device =
        hardware_t::get_hardware_for_arch(arch, 64, 65536, 524288, 4194304, 2400000);
    const auto result  = score(problem, device, incumbent(), incumbent(), "formocast");
    const bool by_name = result.detail == "unsupported Formocast architecture";
    // An architecture Formocast lacks is refused and is never an error. One it has is not
    // refused as missing.
    if (!known) CHECK(result.status == status_t::unsupported);
    if (known) CHECK(!by_name);
    refused_by_name += by_name;
  }
  CHECK(simulated > 0);
  CHECK(refused_by_name > 0);
}

TEST_CASE("Edit delta: 4- and 6-bit operands are scored where Origami lists their instruction",
          "[edit_delta]") {
  using arch_t = hardware_t::architecture_t;
  const auto gfx950 =
      hardware_t::get_hardware_for_arch(arch_t::gfx950, 256, 163840, 524288, 4194304, 2400000);
  auto base                          = make_config(64, 64, 128, 16, 16, 128, false, 4, 2, 0, 0, 0);
  base.tensile().global_split_u      = 1;
  base.tensile().global_accumulation = 0;
  base.tensile().wavefront_size      = 64;
  base.tensile().wave_num            = 4;
  base.tensile().wave_group_m        = 2;
  base.tensile().wave_group_n        = 2;
  base.tensile().depth_u             = 128;
  auto deeper                        = base;
  deeper.mt.k = deeper.tensile().depth_u = 256;
  for (auto [a, b] : {std::pair{data_type_t::Float4, data_type_t::Float8},
                      std::pair{data_type_t::Float8, data_type_t::Float4},
                      std::pair{data_type_t::Float6, data_type_t::BFloat6},
                      std::pair{data_type_t::BFloat6, data_type_t::Float6}}) {
    CAPTURE(datatype_to_string(a), datatype_to_string(b));
    auto narrow    = make_problem(4096, 4096, 4096, transpose_t::T, transpose_t::N, 1, 32);
    narrow.a_dtype = narrow.mi_dtype = a;
    narrow.b_dtype                   = b;
    narrow.c_dtype = narrow.d_dtype = data_type_t::Float;
    const auto scored               = score_kernels(narrow, gfx950, base, deeper);
    CAPTURE(scored.detail);
    CHECK(scored.status == status_t::ok);
    CHECK(scored.base_us > 0);
    // Formocast sizes operands in whole bytes, so it refuses sub-byte types.
    const auto simulated = score_kernels(narrow, gfx950, base, deeper, "formocast");
    CHECK(simulated.status == status_t::unsupported);
    CHECK(simulated.detail.find("whole-byte types") != std::string::npos);
    // The same types on an architecture without the instruction are refused as such.
    const auto refused = score_kernels(narrow, hardware, base, deeper);
    CHECK(refused.status == status_t::unsupported);
    CHECK(refused.detail == "unsupported matrix instruction");
  }
  auto untyped    = make_problem(4096, 4096, 4096);
  untyped.b_dtype = data_type_t::None;
  CHECK(score_kernels(untyped, gfx950, base, deeper).detail == "unsupported data type");
}

TEST_CASE("Edit delta: never omit the cost of an unmodeled reduction", "[edit_delta]") {
  for (int method : {0, 1, 4}) {
    auto split                          = incumbent();
    split.tensile().global_accumulation = method;
    auto grid                           = split;
    grid.tensile().global_split_u       = 1;
    const auto removal                  = score(problem, hardware, split, grid, "formocast");
    const auto addition                 = score(problem, hardware, grid, split, "formocast");
    CHECK(removal.status == status_t::unsupported);
    CHECK(addition.status == status_t::unsupported);
    CHECK(addition.detail.find(method == 4 ? "PartialsBuffer" : "_GlobalAccumulation") !=
          std::string::npos);
  }
}

TEST_CASE("Edit delta: a local registry can extend but not mutate the defaults", "[edit_delta]") {
  const auto config = incumbent();
  auto registry     = backends();
  registry.emplace(
      "broken",
      backend_t{
          "analytical", 0, "test", [](const problem_t&, const hardware_t&, config_t) -> double {
            throw std::runtime_error("test failure");
          }});
  CHECK(score(problem, hardware, config, config, "broken", registry).status == status_t::error);
  CHECK(score(problem, hardware, config, config, "broken").status == status_t::unsupported);
  CHECK(backends().at("origami-analytical").kind == "analytical");
  CHECK(backends().at("formocast").kind == "simulation");
  CHECK(backends().at("formocast").accuracy_ref == "unmeasured");
}

TEST_CASE("Edit delta: a structural edit compares two kernels for one launch", "[edit_delta]") {
  const auto base = incumbent();
  auto edited     = base;
  SECTION("narrower tile") { edited.mt.m = 64; }
  SECTION("wider tile") { edited.mt.n = 256; }
  SECTION("deeper loop") {
    edited.mt.k              = 64;
    edited.tensile().depth_u = 64;
  }

  for (const auto& [name, backend] : backends()) {
    CAPTURE(name);
    const auto result = score_kernels(problem, hardware, base, edited, name);
    CAPTURE(result.detail);
    const bool simulated = name == "formocast";
    auto expected        = [&](config_t config) {
      config.prediction_mode =
          simulated ? prediction_modes_t::simulation : prediction_modes_t::estimation;
      const double value = gemm::compute_total_latency(problem, hardware, config);
      return simulated ? value : value / (hardware.compute_clock_ghz * 1000);
    };
    REQUIRE(result.status == status_t::ok);
    CHECK(result.base_us == expected(base));
    CHECK(result.edit_us == expected(edited));
    CHECK(result.base_us != result.edit_us);
    CHECK(result.predicted_delta_pct == Catch::Approx(100 * (result.edit_us / result.base_us - 1)));
    const auto repeat = score_kernels(problem, hardware, base, edited, name);
    CHECK(result.edit_us == repeat.edit_us);
    // The launch scorer refuses a kernel that is not the incumbent.
    CHECK(score(problem, hardware, base, edited, name).status == status_t::unsupported);
  }
  CHECK(base == incumbent());
}

TEST_CASE("Edit delta: structural scoring refuses what it cannot compare", "[edit_delta]") {
  const auto base = incumbent();
  auto edited     = base;
  std::string expected;
  SECTION("the model cannot tell the kernels apart") { expected = "reads no field"; }
  SECTION("another split") {
    edited.mt.m                     = 64;
    edited.tensile().global_split_u = 1;
    expected                        = "same launch";
  }
  SECTION("another mapping") {
    edited.mt.m              = 64;
    edited.workgroup_mapping = 1;
    expected                 = "same launch";
  }
  SECTION("another solution") {
    edited.mt.m = 64;
    ++edited.index;
    expected = "same launch";
  }
  SECTION("a tile the scorer does not accept") {
    edited.mt.m = 2048;
    expected    = "unclustered TensileLite grid kernel";
  }
  SECTION("an inconsistent depth") {
    edited.mt.k              = 64;
    edited.tensile().depth_u = 32;
    expected                 = "invalid TensileLite parameters";
  }
  for (const auto& [name, backend] : backends()) {
    const auto result = score_kernels(problem, hardware, base, edited, name);
    CAPTURE(name, result.detail);
    CHECK(result.status == status_t::unsupported);
    CHECK(result.detail.find(expected) != std::string::npos);
  }
  CHECK(score_kernels(problem, hardware, base, edited, "missing").status == status_t::unsupported);
}

TEST_CASE("Edit delta: a config field no model uses gives a delta of zero", "[edit_delta]") {
  // The scorer refuses a pair of equal configs. It cannot tell that a field which differs is
  // one the models leave unused.
  const auto base                      = incumbent();
  auto edited                          = base;
  edited.tensile().prefetch_local_read = 3;
  for (const auto& [name, backend] : backends()) {
    CAPTURE(name);
    const auto result = score_kernels(problem, hardware, base, edited, name);
    CAPTURE(result.detail);
    REQUIRE(result.status == status_t::ok);
    CHECK(result.base_us == result.edit_us);
    CHECK(result.predicted_delta_pct == 0);
  }
}

TEST_CASE("Edit delta: CPU median per supported pair", "[edit_delta][latency]") {
  using clock = std::chrono::steady_clock;
  for (const auto& [name, backend] : backends()) {
    const bool simulated = name == "formocast";
    const auto& device   = simulated ? hardware : gfx1250;
    const auto base      = simulated ? incumbent() : fixed_mapping();
    auto edited          = base;
    if (simulated)
      edited.tensile().global_split_u = 1;
    else
      edited.workgroup_mapping = 1;
    REQUIRE(score(problem, device, base, edited, name).status == status_t::ok);
    std::array<double, 101> times;
    for (auto& ms : times) {
      const auto start  = clock::now();
      const auto result = score(problem, device, base, edited, name);
      ms                = std::chrono::duration<double, std::milli>(clock::now() - start).count();
      REQUIRE(result.status == status_t::ok);
    }
    std::sort(times.begin(), times.end());
    std::cout << name << " median ms per pair: " << times[times.size() / 2] << '\n';
  }
}

}  // namespace
