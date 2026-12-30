/*******************************************************************************
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>
#include <vector>
#include "common.hpp"

using Catch::Approx;
using arch_t = origami::hardware_t::architecture_t;
using origami::data_type_t;

namespace {

constexpr double kRejected = std::numeric_limits<double>::max();

// CUs, LDS bytes, register file bytes, L2 bytes, clock (kHz).
origami::hardware_t device(arch_t arch) {
  using hw = origami::hardware_t;
  switch (arch) {
    case arch_t::gfx90a:
      return hw::get_hardware_for_arch(arch, 110, 65536, 524288, 8388608, 1700000);
    case arch_t::gfx942:
      return hw::get_hardware_for_arch(arch, 304, 65536, 524288, 4194304, 2100000);
    case arch_t::gfx950:
      return hw::get_hardware_for_arch(arch, 256, 163840, 524288, 4194304, 2400000);
    case arch_t::gfx1100:
      return hw::get_hardware_for_arch(arch, 96, 65536, 393216, 6291456, 2500000);
    case arch_t::gfx1250:
      return hw::get_hardware_for_arch(arch, 256, 327680, 524288, 100663296, 2400000);
    case arch_t::gfx1201:
    default: return hw::get_hardware_for_arch(arch, 64, 131072, 524288, 8388608, 2970000);
  }
}

origami::problem_t problem(size_t m, size_t n, size_t k, data_type_t type) {
  origami::problem_t p;
  p.size        = {m, n, k};
  p.batch       = 1;
  p.a_transpose = origami::transpose_t::T;
  p.b_transpose = origami::transpose_t::N;
  p.a_dtype = p.b_dtype = p.mi_dtype = type;
  p.c_dtype = p.d_dtype = (type == data_type_t::Double) ? type : data_type_t::Float;
  return p;
}

origami::config_t kernel(size_t mt_m,
                         size_t mt_n,
                         size_t mt_k,
                         origami::dim3_t mi,
                         int one_lds_buffer = 0) {
  origami::config_t c;
  c.mt              = {mt_m, mt_n, mt_k};
  c.mi              = mi;
  c.occupancy       = (mt_m * mt_n <= 64 * 64) ? 2 : 1;
  c.stream_k        = 0;
  c.grid_selection  = origami::grid_selection_t::data_parallel;
  auto& tp          = c.tensile();
  tp.one_lds_buffer = one_lds_buffer;
  tp.wave_group_m   = (mt_m >= 64) ? 2 : 1;
  tp.wave_group_n   = (mt_n >= 64) ? 2 : 1;
  return c;
}

// TensileLite gives a 16 x 16 workgroup a wave group of [0, 16].
origami::config_t tensilelite_mac(size_t mt_m, size_t mt_n, size_t mt_k, size_t wg0, size_t wg1) {
  origami::config_t c;
  c.mt             = {mt_m, mt_n, mt_k};
  c.mi             = {1, 1, 64};
  c.occupancy      = 1;
  c.stream_k       = 0;
  c.grid_selection = origami::grid_selection_t::data_parallel;
  c.grvw_a = c.grvw_b     = 1;
  auto& tp                = c.tensile();
  tp.wavefront_size       = 32;
  tp.wave_group_m         = static_cast<int>(wg0 / 32);
  tp.wave_group_n         = static_cast<int>(wg1);
  tp.prefetch_global_read = 2;
  return c;
}

constexpr origami::dim3_t kNoMI{1, 1, 64};

}  // namespace

TEST_CASE("Vector FMA: per-CU rates", "[gemm][vector_fma]") {
  using hw = origami::hardware_t;
  // RDNA: 2 SIMD32 per CU; f64 at 1/16 of f32.
  for (auto arch : {arch_t::gfx1100,
                    arch_t::gfx1101,
                    arch_t::gfx1150,
                    arch_t::gfx1151,
                    arch_t::gfx1152,
                    arch_t::gfx1153,
                    arch_t::gfx1170,
                    arch_t::gfx1171,
                    arch_t::gfx1200,
                    arch_t::gfx1201}) {
    REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch, data_type_t::Float) == 64);
    REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch, data_type_t::Double) == 4);
  }
  // CDNA: 4 SIMD16 per CU; f64 at the f32 rate.
  for (auto arch : {arch_t::gfx90a, arch_t::gfx942, arch_t::gfx950}) {
    REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch, data_type_t::Float) == 64);
    REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch, data_type_t::Double) == 64);
  }
  // gfx1250: 4 SIMD32 per CU; f64 at 1/32 of f32.
  REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch_t::gfx1250, data_type_t::Float) == 128);
  REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch_t::gfx1250, data_type_t::Double) == 4);
  REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch_t::gfx1251, data_type_t::Double) == 0);
  REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch_t::Count, data_type_t::Float) == 0);
  REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch_t::gfx1201, data_type_t::Half) == 0);
  REQUIRE(hw::get_vector_fma_per_clk_per_cu(arch_t::gfx1201, data_type_t::BFloat16) == 0);
}

TEST_CASE("Vector FMA: config classification", "[gemm][vector_fma]") {
  // At M > 2 only a vector FMA kernel escapes the dot2 rule.
  const auto gfx1201 = device(arch_t::gfx1201);
  const auto gfx1100 = device(arch_t::gfx1100);
  for (auto type : {data_type_t::Float, data_type_t::Double}) {
    const auto p = problem(1024, 1024, 1024, type);
    REQUIRE(origami::gemm::is_config_feasible(p, gfx1201, kernel(64, 64, 16, kNoMI)));
    REQUIRE(origami::gemm::is_config_feasible(p, gfx1100, kernel(64, 64, 16, kNoMI)));
    // CDNA has f32 and f64 matrix instructions.
    for (auto arch : {arch_t::gfx90a, arch_t::gfx942, arch_t::gfx950})
      REQUIRE_FALSE(origami::gemm::is_config_feasible(p, device(arch), kernel(64, 64, 16, kNoMI)));
    // gfx1250 has an f32 matrix instruction and none for f64.
    REQUIRE(
        origami::gemm::is_config_feasible(p, device(arch_t::gfx1250), kernel(64, 64, 16, kNoMI)) ==
        (type == data_type_t::Double));
  }
  // RDNA supports WMMA for f16 and bf16.
  for (auto type : {data_type_t::Half, data_type_t::BFloat16})
    REQUIRE_FALSE(origami::gemm::is_config_feasible(
        problem(1024, 1024, 1024, type), gfx1201, kernel(64, 64, 16, kNoMI)));
  // {0, 0, 0} is config_t's default, not the vector FMA encoding: no vector cost.
  const auto p32 = problem(1024, 1024, 1024, data_type_t::Float);
  const auto c   = kernel(64, 64, 16, kNoMI);
  auto c0        = c;
  c0.mi          = {0, 0, 0};
  REQUIRE(origami::gemm::compute_mt_compute_latency(p32, gfx1201, c) == 1024);
  REQUIRE(origami::gemm::compute_mt_compute_latency(p32, gfx1201, c0) != 1024);
}

TEST_CASE("Vector FMA: gfx1201 f32 and f64 feasibility", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  for (auto type : {data_type_t::Float, data_type_t::Double}) {
    for (size_t m : {1, 2, 3, 64, 4096}) {
      const auto p = problem(m, 4096, 4096, type);
      for (const auto& c : {kernel(16, 16, 8, kNoMI),
                            kernel(64, 64, 16, kNoMI),
                            kernel(128, 128, 16, kNoMI),
                            tensilelite_mac(64, 64, 16, 16, 16)}) {
        INFO("type " << origami::datatype_to_string(type) << " M " << m << " MT " << c.mt.m << "x"
                     << c.mt.n << "x" << c.mt.k);
        REQUIRE(origami::gemm::is_config_feasible(p, hw, c));
        const double latency = origami::gemm::compute_total_latency(p, hw, c);
        REQUIRE(latency > 0.0);
        REQUIRE(latency < kRejected);
      }
    }
  }
}

TEST_CASE("Vector FMA: gfx1250 f64 feasibility", "[gemm][vector_fma]") {
  // gfx1250 has no f64 matrix instruction, so DGEMM runs v_fma_f64.
  const auto hw     = device(arch_t::gfx1250);
  const double peak = static_cast<double>(hw.N_CU) *
                      static_cast<double>(origami::hardware_t::get_vector_fma_per_clk_per_cu(
                          hw.arch, data_type_t::Double));
  for (size_t m : {1, 2, 3, 64, 4096}) {
    const auto p = problem(m, 4096, 4096, data_type_t::Double);
    for (const auto& c : {kernel(16, 16, 8, kNoMI),
                          kernel(64, 64, 16, kNoMI),
                          kernel(128, 128, 16, kNoMI),
                          tensilelite_mac(64, 64, 16, 16, 16)}) {
      INFO("M " << m << " MT " << c.mt.m << "x" << c.mt.n << "x" << c.mt.k);
      REQUIRE(origami::gemm::is_config_feasible(p, hw, c));
      const double latency = origami::gemm::compute_total_latency(p, hw, c);
      REQUIRE(latency < kRejected);
      // The device cannot issue the FMAs faster than its peak rate.
      REQUIRE(latency > static_cast<double>(m) * 4096.0 * 4096.0 / peak);
      // The WMMA-fit compute scale does not apply to vector FMAs.
      const auto t = origami::gemm::compute_tile_latency_terms(p, hw, c, {p, hw, c});
      REQUIRE(t.L_compute >= t.L_mt_compute);
    }
  }
}

TEST_CASE("Vector FMA: dot2 requires M < 3", "[gemm][vector_fma]") {
  for (auto arch : {arch_t::gfx942, arch_t::gfx950}) {
    const auto hw = device(arch);
    for (auto type : {data_type_t::Half, data_type_t::Float, data_type_t::Double}) {
      INFO("arch " << origami::hardware_t::arch_enum_to_name(arch) << " type "
                   << origami::datatype_to_string(type));
      REQUIRE(origami::gemm::is_config_feasible(
          problem(2, 4096, 4096, type), hw, kernel(16, 64, 64, kNoMI)));
      REQUIRE_FALSE(origami::gemm::is_config_feasible(
          problem(512, 512, 512, type), hw, kernel(64, 64, 16, kNoMI)));
      REQUIRE(origami::gemm::compute_total_latency(
                  problem(512, 512, 512, type), hw, kernel(64, 64, 16, kNoMI)) == kRejected);
    }
  }
  REQUIRE_FALSE(origami::gemm::is_config_feasible(problem(512, 512, 512, data_type_t::Half),
                                                  device(arch_t::gfx1201),
                                                  kernel(64, 64, 16, kNoMI)));
}

TEST_CASE("Vector FMA: compute cycles per tile", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  const auto c  = kernel(64, 64, 16, kNoMI);
  // 64 x 64 x 16 = 65536 FMAs; 64 f32 FMAs per clock per CU, 4 in f64.
  REQUIRE(origami::gemm::compute_mt_compute_latency(
              problem(4096, 4096, 4096, data_type_t::Float), hw, c) == 1024);
  REQUIRE(origami::gemm::compute_mt_compute_latency(
              problem(4096, 4096, 4096, data_type_t::Double), hw, c) == 16384);
  REQUIRE(origami::gemm::compute_mt_compute_latency(
              problem(4096, 4096, 4096, data_type_t::Float), hw, kernel(64, 64, 8, kNoMI)) == 512);
  REQUIRE(origami::gemm::compute_mt_compute_latency(
              problem(4096, 4096, 4096, data_type_t::Float), hw, kernel(16, 16, 8, kNoMI)) == 32);
  // gfx1250 f64 also runs at 4 FMAs per clock per CU.
  REQUIRE(origami::gemm::compute_mt_compute_latency(
              problem(4096, 4096, 4096, data_type_t::Double), device(arch_t::gfx1250), c) == 16384);
}

TEST_CASE("Vector FMA: gfx1201 throughput bounds", "[gemm][vector_fma]") {
  const auto hw          = device(arch_t::gfx1201);
  const double cus       = static_cast<double>(hw.N_CU);
  using hw_t             = origami::hardware_t;
  auto achieved_fraction = [&](data_type_t type, size_t s, const origami::config_t& c) {
    const auto p        = problem(s, s, s, type);
    const double cycles = origami::gemm::compute_total_latency(p, hw, c);
    const double fmas   = static_cast<double>(s) * s * s;
    const double peak =
        cus * static_cast<double>(hw_t::get_vector_fma_per_clk_per_cu(hw.arch, type));
    return (fmas / peak) / cycles;
  };
  for (auto type : {data_type_t::Float, data_type_t::Double}) {
    INFO("type " << origami::datatype_to_string(type));
    const double large = achieved_fraction(type, 4096, tensilelite_mac(128, 128, 16, 32, 32));
    REQUIRE(large < 1.0);
    REQUIRE(large > 0.4);
    // Launch and memory costs dominate small GEMMs.
    const double small = achieved_fraction(type, 64, tensilelite_mac(16, 16, 8, 8, 8));
    REQUIRE(small > 0.0);
    REQUIRE(small < 0.1);
  }
  const auto p32     = problem(4096, 4096, 4096, data_type_t::Float);
  const auto p64     = problem(4096, 4096, 4096, data_type_t::Double);
  const auto c       = tensilelite_mac(128, 128, 16, 32, 32);
  const double ratio = origami::gemm::compute_total_latency(p64, hw, c) /
                       origami::gemm::compute_total_latency(p32, hw, c);
  REQUIRE(ratio > 8.0);
  REQUIRE(ratio < 17.0);
  REQUIRE(
      origami::gemm::compute_total_latency(problem(1024, 1024, 1024, data_type_t::Float), hw, c) <
      origami::gemm::compute_total_latency(p32, hw, c));
}

TEST_CASE("Vector FMA: gfx1201 tile ranking", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  // Tiles of the shipped gfx1201 SGEMM logic (ThreadTile 2 x 2 and 4 x 4).
  std::vector<origami::config_t> configs = {tensilelite_mac(16, 16, 8, 8, 8),
                                            tensilelite_mac(32, 32, 8, 16, 16),
                                            tensilelite_mac(64, 64, 16, 16, 16),
                                            tensilelite_mac(128, 128, 16, 32, 32)};
  for (size_t i = 0; i < configs.size(); ++i) configs[i].index = i;

  for (auto type : {data_type_t::Float, data_type_t::Double}) {
    INFO("type " << origami::datatype_to_string(type));
    auto best = [&](size_t m, size_t n, size_t k) {
      const auto ranked = origami::rank_configs(problem(m, n, k, type), hw, configs);
      REQUIRE(ranked.size() == configs.size());
      for (const auto& r : ranked) REQUIRE(r.latency < kRejected);
      for (size_t i = 1; i < ranked.size(); ++i)
        REQUIRE(ranked[i - 1].latency <= ranked[i].latency);
      return ranked.front().config.index;
    };
    // Small tiles spread work across CUs. Large tiles reuse more data per FMA.
    REQUIRE(best(64, 64, 64) == 0);
    REQUIRE(best(1, 1024, 1024) == 0);
    REQUIRE(best(4096, 4096, 4096) == 3);
    REQUIRE(best(1024, 1024, 1024) == 3);
  }
}

TEST_CASE("Vector FMA: edge rows count once", "[gemm][vector_fma]") {
  // At M = 1 the kernel still issues FMAs for all 128 rows.
  const auto hw = device(arch_t::gfx1201);
  const auto p  = problem(1, 1024, 1024, data_type_t::Float);
  const auto c  = tensilelite_mac(128, 128, 16, 32, 32);
  const double fma_cycles =
      static_cast<double>(origami::gemm::compute_mt_compute_latency(p, hw, c)) * (1024.0 / 16.0);
  const double total = origami::gemm::compute_total_latency(p, hw, c);
  REQUIRE(total > fma_cycles);
  REQUIRE(total < 4.0 * fma_cycles);
}

TEST_CASE("Vector FMA: single-buffer LDS stalls", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  const auto p  = problem(2048, 2048, 2048, data_type_t::Float);
  {
    // The 256-cycle LDS write fits exactly in the last K step.
    const double two = origami::gemm::compute_total_latency(p, hw, kernel(128, 128, 32, kNoMI, 0));
    const double one = origami::gemm::compute_total_latency(p, hw, kernel(128, 128, 32, kNoMI, 1));
    REQUIRE(two < kRejected);
    REQUIRE(one < kRejected);
    REQUIRE(one >= two);
  }
  // 16632 cycles = (62 main + 1 drain) * (64 for the write + 2 * 100 for barriers).
  auto c                           = kernel(32, 32, 32, kNoMI, 0);
  c.occupancy                      = 1;
  c.tensile().prefetch_global_read = 2;
  auto c1                          = c;
  c1.tensile().one_lds_buffer      = 1;
  const auto two = origami::gemm::compute_tile_latency_terms(p, hw, c, {p, hw, c});
  const auto one = origami::gemm::compute_tile_latency_terms(p, hw, c1, {p, hw, c1});
  REQUIRE(two.L_single_lds_buffer == 0.0);
  REQUIRE(one.L_single_lds_buffer == Approx(16632.0));
  REQUIRE(one.L_tile_total > two.L_tile_total);
}

TEST_CASE("Vector FMA: no AccVGPR copy", "[gemm][vector_fma]") {
  const auto hw   = device(arch_t::gfx1201);
  const auto p    = problem(1024, 1024, 1024, data_type_t::Float);
  auto p_dot2     = p;
  p_dot2.mi_dtype = data_type_t::Half;
  const auto c    = kernel(64, 64, 16, kNoMI);
  REQUIRE(origami::gemm::is_config_feasible(p, hw, c));
  REQUIRE_FALSE(origami::gemm::is_config_feasible(p_dot2, hw, c));
  const double vector = origami::gemm::compute_epilogue_latency(p, hw, c, {p, hw, c});
  const double dot2   = origami::gemm::compute_epilogue_latency(p_dot2, hw, c, {p_dot2, hw, c});
  REQUIRE(vector > 0.0);
  REQUIRE(vector < dot2);
}

TEST_CASE("Vector FMA: baseline matrix and dot2 latencies", "[gemm][vector_fma]") {
  // Expected latencies from c4336f39213.
  struct golden {
    arch_t arch;
    data_type_t type;
    origami::dim3_t mi, mt, size;
    int one_lds;
    size_t mt_compute;
    double latency;
  };
  const golden cases[] = {
      {arch_t::gfx942,
       data_type_t::BFloat16,
       {32, 32, 8},
       {256, 256, 64},
       {4096, 4096, 4096},
       0,
       4096,
       456217.14635294117},
      {arch_t::gfx942,
       data_type_t::Double,
       {16, 16, 4},
       {64, 64, 16},
       {4096, 4096, 4096},
       0,
       512,
       4031716.7807999998},
      {arch_t::gfx950,
       data_type_t::Half,
       {1, 1, 64},
       {16, 64, 64},
       {1, 4096, 4096},
       0,
       4096,
       12625150.037775574},
      {arch_t::gfx1100,
       data_type_t::Half,
       {16, 16, 16},
       {128, 64, 32},
       {127, 255, 33},
       0,
       1024,
       30273.955053738686},
      {arch_t::gfx1201,
       data_type_t::Half,
       {16, 16, 16},
       {128, 128, 32},
       {4096, 4096, 4096},
       0,
       1024,
       4627382.5931034479},
      {arch_t::gfx1201,
       data_type_t::BFloat16,
       {16, 16, 16},
       {64, 64, 32},
       {1024, 4096, 1024},
       1,
       256,
       463492.1796506067},
      {arch_t::gfx1250,
       data_type_t::BFloat16,
       {16, 16, 32},
       {256, 256, 64},
       {4096, 4096, 4096},
       0,
       1024,
       253841.34603054379},
  };
  for (const auto& g : cases) {
    INFO("arch " << origami::hardware_t::arch_enum_to_name(g.arch) << " type "
                 << origami::datatype_to_string(g.type) << " MI " << g.mi.m << "x" << g.mi.n << "x"
                 << g.mi.k);
    const auto hw = device(g.arch);
    const auto p  = problem(g.size.m, g.size.n, g.size.k, g.type);
    const auto c  = kernel(g.mt.m, g.mt.n, g.mt.k, g.mi, g.one_lds);
    REQUIRE(origami::gemm::is_config_feasible(p, hw, c));
    REQUIRE(origami::gemm::compute_mt_compute_latency(p, hw, c) == g.mt_compute);
    REQUIRE(origami::gemm::compute_total_latency(p, hw, c) == Approx(g.latency).epsilon(1e-12));
  }
}

TEST_CASE("Vector FMA: analytical Stream-K avoids recursion", "[gemm][vector_fma][streamk]") {
  const auto hw = device(arch_t::gfx1201);
  for (auto type : {data_type_t::Float, data_type_t::Double}) {
    for (size_t mn : {64, 256}) {  // one tile, and 16 tiles on 64 CUs
      INFO("type " << origami::datatype_to_string(type) << " M=N=" << mn);
      auto c                      = kernel(64, 64, 16, kNoMI);
      c.stream_k                  = 3;
      c.grid_selection            = origami::grid_selection_t::analytical;
      c.workspace_size            = size_t{1} << 30;
      c.workspace_size_per_elem_c = 4;
      const auto p                = problem(mn, mn, 1024, type);
      const double latency        = origami::gemm::compute_total_latency(p, hw, c);
      REQUIRE(latency > 0.0);
      REQUIRE(latency < kRejected);
      const auto ranked = origami::rank_configs(p, hw, {c});
      REQUIRE(ranked.size() == 1);
      REQUIRE(ranked.front().latency == Approx(latency));
    }
  }
  auto c                      = kernel(64, 64, 32, {16, 16, 16});
  c.stream_k                  = 3;
  c.grid_selection            = origami::grid_selection_t::analytical;
  c.workspace_size            = size_t{1} << 30;
  c.workspace_size_per_elem_c = 4;
  REQUIRE(origami::gemm::compute_total_latency(problem(64, 64, 1024, data_type_t::Half), hw, c) <
          kRejected);
}

TEST_CASE("Vector FMA: empty outputs and K = 0", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  for (auto type : {data_type_t::Float, data_type_t::Double}) {
    for (size_t mt_k : {16, 32}) {  // A 128-byte line holds 32 f32 or 16 f64 values.
      for (auto a_t : {origami::transpose_t::N, origami::transpose_t::T}) {
        for (auto b_t : {origami::transpose_t::N, origami::transpose_t::T}) {
          for (int sk : {0, 5}) {
            auto c           = kernel(64, 64, mt_k, kNoMI);
            c.stream_k       = sk;
            c.grid_selection = sk ? origami::grid_selection_t::k_split_aware
                                  : origami::grid_selection_t::data_parallel;
            for (auto [m, n, batch] :
                 {std::tuple<size_t, size_t, size_t>{0, 64, 1}, {64, 0, 1}, {64, 64, 0}}) {
              INFO("type " << origami::datatype_to_string(type) << " MT_K " << mt_k << " M " << m
                           << " N " << n << " batch " << batch << " StreamK " << sk);
              auto p        = problem(m, n, 1024, type);
              p.a_transpose = a_t;
              p.b_transpose = b_t;
              p.batch       = batch;
              REQUIRE_FALSE(origami::gemm::is_config_feasible(p, hw, c));
              REQUIRE(origami::gemm::compute_total_latency(p, hw, c) == kRejected);
              REQUIRE(origami::rank_configs(p, hw, {c}).size() == 1);
            }
          }
        }
      }
    }
    const double k0 = origami::gemm::compute_total_latency(
        problem(64, 64, 0, type), hw, kernel(64, 64, 16, kNoMI));
    REQUIRE(k0 > 0.0);
    REQUIRE(k0 < kRejected);
  }
}

TEST_CASE("Vector FMA: Stream-K cost on the busiest CU", "[gemm][vector_fma][streamk]") {
  // Each tile has 256 iterations (4096 / 16) of 16384 cycles (64 * 64 * 16 / 4).
  const auto hw = device(arch_t::gfx1201);
  for (size_t tiles : {63, 64, 65}) {
    for (bool uniform : {false, true}) {
      for (int sk : {0, 3, 5}) {
        auto c                      = kernel(64, 64, 16, kNoMI);
        c.occupancy                 = 1;
        c.stream_k                  = sk;
        c.grid_selection            = sk ? origami::grid_selection_t::number_of_cus
                                         : origami::grid_selection_t::data_parallel;
        c.workspace_size            = size_t{1} << 30;
        c.workspace_size_per_elem_c = 8;
        auto p                      = problem(64, 64 * tiles, 4096, data_type_t::Double);
        p.uniform_summation_order   = uniform;
        INFO("tiles " << tiles << " uniform " << uniform << " StreamK " << sk);
        const double latency = origami::gemm::compute_total_latency(p, hw, c);
        REQUIRE(latency < kRejected);
        const double iters        = static_cast<double>(tiles) * 256.0;
        const double busiest_iter = std::ceil(iters / 64.0);
        REQUIRE(latency >= busiest_iter * 16384.0);
      }
    }
  }
  auto c                      = kernel(64, 64, 16, kNoMI);
  c.occupancy                 = 1;
  c.stream_k                  = 3;
  c.grid_selection            = origami::grid_selection_t::number_of_cus;
  c.workspace_size            = size_t{1} << 30;
  c.workspace_size_per_elem_c = 8;
  auto p                      = problem(64, 64 * 63, 4096, data_type_t::Double);
  p.num_cus                   = 32;
  REQUIRE(origami::gemm::compute_total_latency(p, hw, c) >=
          std::ceil(63.0 * 256.0 / 32.0) * 16384.0);
}

TEST_CASE("Vector FMA: full K iterations count once", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  for (size_t k : {8, 16, 17, 32, 160}) {
    for (int pgr : {0, 1, 2}) {
      INFO("K " << k << " PGR " << pgr);
      const auto p                     = problem(64, 64, k, data_type_t::Double);
      auto c                           = kernel(64, 64, 16, kNoMI);
      c.tensile().prefetch_global_read = pgr;
      const auto t   = origami::gemm::compute_tile_latency_terms(p, hw, c, {p, hw, c});
      const long nll = t.k_iters > 0 ? 1 : 0;
      REQUIRE(t.num_main_iters + t.num_ngll_iters + nll == t.k_iters);
    }
  }
}

TEST_CASE("Vector FMA: depth waste fits one K window", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  const auto c  = kernel(64, 64, 16, kNoMI);
  for (auto type : {data_type_t::Float, data_type_t::Double}) {
    INFO("type " << origami::datatype_to_string(type));
    auto latency = [&](size_t k, size_t batch) {
      auto p  = problem(64, 64, k, type);
      p.batch = batch;
      return origami::gemm::compute_total_latency(p, hw, c);
    };
    REQUIRE(latency(1, 1) <= latency(16, 1));
    REQUIRE(latency(15, 1) <= latency(16, 1));
    // At K = 17 the tail load cannot overlap compute.
    REQUIRE(latency(17, 1) <= 1.05 * latency(32, 1));
    // Both batches fit in one timestep.
    REQUIRE(latency(16, 2) <= 2.0 * latency(16, 1));
    REQUIRE(latency(32, 2) <= 2.0 * latency(32, 1));
    const auto p = problem(64, 64, 1, type);
    const auto t = origami::gemm::compute_tile_latency_terms(p, hw, c, {p, hw, c});
    REQUIRE(t.L_du_waste == Approx(15.0 / 16.0 * t.L_compute * t.eff_scale));
  }
}

TEST_CASE("Vector FMA: occupancy per WGP", "[gemm][vector_fma]") {
  // An RDNA WGP spans two CUs.
  const auto hw = device(arch_t::gfx1201);
  const auto p  = problem(4096, 4096, 4096, data_type_t::Float);
  for (int occupancy : {1, 2, 4}) {
    auto c       = kernel(64, 64, 16, kNoMI);
    c.occupancy  = occupancy;
    const auto t = origami::gemm::compute_tile_latency_terms(p, hw, c, {p, hw, c});
    REQUIRE(t.wgs_per_cu == Approx(occupancy / 2.0));
  }
}

TEST_CASE("Vector FMA: invalid launches", "[gemm][vector_fma]") {
  const auto hw = device(arch_t::gfx1201);
  const auto c  = kernel(64, 64, 16, kNoMI);
  for (size_t m : {1, 64}) {
    INFO("M " << m);
    const auto ok = problem(m, 64, 64, data_type_t::Float);
    REQUIRE(origami::gemm::is_config_feasible(ok, hw, c));
    auto w7                     = c;
    w7.tensile().wavefront_size = 7;
    REQUIRE_FALSE(origami::gemm::is_config_feasible(ok, hw, w7));
    REQUIRE(origami::gemm::compute_total_latency(ok, hw, w7) == kRejected);
    for (int w : {32, 64}) {
      auto cw                     = c;
      cw.tensile().wavefront_size = w;
      REQUIRE(origami::gemm::is_config_feasible(ok, hw, cw));
    }
    auto no_d    = ok;
    no_d.d_dtype = data_type_t::None;
    REQUIRE_FALSE(origami::gemm::is_config_feasible(no_d, hw, c));
    auto i8    = ok;
    i8.a_dtype = i8.b_dtype = data_type_t::Int8;
    REQUIRE_FALSE(origami::gemm::is_config_feasible(i8, hw, c));
    auto wide    = ok;
    wide.b_dtype = data_type_t::Double;
    REQUIRE_FALSE(origami::gemm::is_config_feasible(wide, hw, c));
    auto half    = ok;
    half.a_dtype = data_type_t::Half;
    REQUIRE(origami::gemm::is_config_feasible(half, hw, c));
  }
}
