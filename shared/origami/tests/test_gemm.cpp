/*******************************************************************************
 *
 * MIT License
 *
 * Copyright 2025-2026 AMD ROCm(TM) Software
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <limits>
#include "common.hpp"
#include "origami/gemm_intermediates.hpp"

using Catch::Approx;

namespace {

void set_problem_dtypes(origami::problem_t& problem, origami::data_type_t mi_dtype) {
  problem.mi_dtype = mi_dtype;
  if (mi_dtype == origami::data_type_t::XFloat32) {
    problem.a_dtype = origami::data_type_t::Float;
    problem.b_dtype = origami::data_type_t::Float;
    problem.c_dtype = origami::data_type_t::Float;
    problem.d_dtype = origami::data_type_t::Float;
    return;
  }

  problem.a_dtype = mi_dtype;
  problem.b_dtype = mi_dtype;
  problem.c_dtype = mi_dtype;
  problem.d_dtype = mi_dtype;
}

double lookup_cms_main_loop_efficiency(origami::data_type_t mi_dtype,
                                       origami::transpose_t trans_a,
                                       origami::transpose_t trans_b,
                                       size_t mt_m,
                                       size_t mt_n,
                                       size_t mt_k) {
  auto& db      = origami::heuristics_database_t::get_instance();
  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 1024, trans_a, trans_b);
  auto config   = make_config(mt_m, mt_n, mt_k, 16, 16, 16, true);

  set_problem_dtypes(problem, mi_dtype);

  return db.lookup(problem, hardware, config).main_loop_efficiency;
}

}  // namespace

// Test functions for gemm.hpp/cpp

TEST_CASE("GEMM: compute_num_matrix_instructions", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - 128x128x64 with 16x16x16") {
      auto hardware = make_hardware(gpu_arch);
      origami::dim3_t mt{128, 128, 64};
      origami::dim3_t mi{16, 16, 16};
      auto num_instructions = origami::gemm::compute_number_matrix_instructions(mt, mi);
      REQUIRE(num_instructions == 256);  // 8 * 8 * 4
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - 16x16x64 with 16x16x32") {
      auto hardware = make_hardware(gpu_arch);
      origami::dim3_t mt{16, 16, 64};
      origami::dim3_t mi{16, 16, 32};
      auto num_instructions = origami::gemm::compute_number_matrix_instructions(mt, mi);
      REQUIRE(num_instructions == 2);  // 1 * 1 * 2
    }
  }
}

TEST_CASE("GEMM: compute_mt_compute_latency", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - transA=T transB=N") {
      auto hardware = make_hardware(gpu_arch);
      auto problem =
          make_problem(4096, 4096, 1024, origami::transpose_t::T, origami::transpose_t::N);
      auto config = make_config(128, 128, 64, 32, 32, 8, false, 1);

      auto latency = origami::gemm::compute_mt_compute_latency(problem, hardware, config);
      REQUIRE(latency == 4096);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - transA=N transB=T") {
      auto hardware = make_hardware(gpu_arch);
      auto problem =
          make_problem(4096, 4096, 1024, origami::transpose_t::N, origami::transpose_t::T);
      auto config = make_config(128, 128, 64, 32, 32, 8, false, 1);

      auto latency = origami::gemm::compute_mt_compute_latency(problem, hardware, config);
      REQUIRE(latency == 4096);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - transA=N transB=N") {
      auto hardware = make_hardware(gpu_arch);
      auto problem =
          make_problem(4096, 4096, 1024, origami::transpose_t::N, origami::transpose_t::N);
      auto config = make_config(128, 128, 64, 32, 32, 8, false, 1);

      auto latency = origami::gemm::compute_mt_compute_latency(problem, hardware, config);
      REQUIRE(latency == 4096);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - transA=T transB=T") {
      auto hardware = make_hardware(gpu_arch);
      auto problem =
          make_problem(4096, 4096, 1024, origami::transpose_t::T, origami::transpose_t::T);
      auto config = make_config(128, 128, 64, 32, 32, 8, false, 1);

      auto latency = origami::gemm::compute_mt_compute_latency(problem, hardware, config);
      REQUIRE(latency == 4096);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - different MT_K") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(128, 128, 32, 32, 32, 8, false, 1);

      auto latency = origami::gemm::compute_mt_compute_latency(problem, hardware, config);
      REQUIRE(latency == 2048);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - larger tile") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(224, 224, 64, 32, 32, 8, false, 1);

      auto latency = origami::gemm::compute_mt_compute_latency(problem, hardware, config);
      REQUIRE(latency > 12543);
    }
  }
}

TEST_CASE("GEMM: compute_memory_latency", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - verify smaller tiles have lower latency") {
      auto hardware = make_hardware(gpu_arch);
      auto problem =
          make_problem(4096, 4096, 1024, origami::transpose_t::T, origami::transpose_t::N, 1);
      auto config_small = make_config(128, 128, 64, 32, 32, 8, false, 8);
      auto config_large = make_config(256, 256, 128, 32, 32, 8, false, 8);

      auto mem_latency_small = origami::gemm::compute_memory_latency(
          problem, hardware, config_small, origami::gemm::context_t(problem, hardware, config_small));
      auto mem_latency_large = origami::gemm::compute_memory_latency(
          problem, hardware, config_large, origami::gemm::context_t(problem, hardware, config_large));

      REQUIRE(mem_latency_small < mem_latency_large);
    }
  }
}

TEST_CASE("GEMM: compute_tile_latency", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - verify larger tiles have higher latency") {
      auto hardware = make_hardware(gpu_arch);
      auto problem =
          make_problem(4096, 4096, 1024, origami::transpose_t::T, origami::transpose_t::N, 2);
      auto config_small = make_config(128, 128, 64, 32, 32, 8, false, 6);
      auto config_large = make_config(256, 256, 128, 32, 32, 8, false, 6);

      auto tile_latency_small = origami::gemm::compute_tile_latency(
          problem, hardware, config_small, origami::gemm::context_t(problem, hardware, config_small));
      auto tile_latency_large = origami::gemm::compute_tile_latency(
          problem, hardware, config_large, origami::gemm::context_t(problem, hardware, config_large));

      REQUIRE(tile_latency_large > tile_latency_small);
    }
  }
}

// gfx1151 (Strix Halo, 40 CUs) as hipBLASLt's device path builds it (2900 / 1000 MHz): L2, MALL
// and DRAM in bytes per compute cycle (2470, 1133 and 215 GB/s).
static origami::hardware_t make_w4a16_gfx1151_hardware() {
  return origami::hardware_t(origami::hardware_t::architecture_t::gfx1151,
                             40,
                             65536,
                             786432,
                             1,
                             851.72,
                             1.21875121875121875122 * 930.0 / 2.9,
                             215.0 / 2.9,
                             2097152,
                             2.9,
                             2,
                             std::make_tuple(0.0, 0.22, 0.0));
}

// The same device with MALL and DRAM 100x faster: tiles bound by compute or by their L2 transfer.
static origami::hardware_t with_fast_mall_and_dram(origami::hardware_t hardware) {
  hardware.mem2_perf_ratio *= 100.0;
  hardware.mem3_perf_ratio *= 100.0;
  return hardware;
}

TEST_CASE("GEMM: gfx1151 W4A16 tiles overlap PGR 1 and hide the load latency", "[gemm][w4a16][gfx1151]") {
  // W4A16 uses the measured memory rates and, as other gfx1151 problems, overlaps the loads and
  // compute of a PGR 1 kernel; unlike them it does not pay the load latency on top of its L2
  // transfer, but takes at least the round trip of its loads per K-iteration.
  const auto gfx1151 = with_fast_mall_and_dram(make_w4a16_gfx1151_hardware());
  auto latencies     = [&](origami::data_type_t a_dtype, int pgr) {
    auto problem    = make_problem(4096, 16, 4096);
    problem.a_dtype = a_dtype;
    problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = origami::data_type_t::BFloat16;
    auto config     = make_config(64, 96, 128, 16, 16, 16, false, 1, 2, 0, 0, 0);
    config.tensile().prefetch_global_read = pgr;
    origami::gemm::context_t ctx(problem, gfx1151, config);
    return std::make_pair(origami::gemm::compute_memory_latency_terms(problem, gfx1151, config, ctx),
                          origami::gemm::compute_tile_latency(problem, gfx1151, config, ctx));
  };
  // A small tile: its L2 transfer alone is well below the load latency, which bf16 adds to it;
  // W4A16 takes the round trip instead.
  const auto w4 = latencies(origami::data_type_t::Int4, 2);
  CAPTURE(w4.first.L_mem, w4.first.L_mem_l2, w4.second, latencies(origami::data_type_t::Int4, 1).second);
  REQUIRE(w4.first.L_mem_l2 < origami::heuristic_defaults_t::GFX1151_LOAD_LATENCY_CYCLES);
  REQUIRE(w4.first.L_load_latency == 0.0);
  REQUIRE(w4.first.L_mem == Approx(w4.first.L_round_trip));
  const auto bf = latencies(origami::data_type_t::BFloat16, 2).first;
  REQUIRE(bf.L_round_trip == 0.0);
  REQUIRE(bf.L_mem == Approx(bf.L_mem_l2 + origami::heuristic_defaults_t::GFX1151_LOAD_LATENCY_CYCLES));
  // PGR 1 and PGR 2 differ only by the one drain iteration PGR 2 charges compute alone.
  for (auto a_dtype : {origami::data_type_t::Int4, origami::data_type_t::BFloat16})
    REQUIRE(latencies(a_dtype, 1).second == Approx(latencies(a_dtype, 2).second).epsilon(0.05));
}

TEST_CASE("GEMM: W4A16 compute does not grow with fewer resident waves", "[gemm][w4a16][gfx1151]") {
  // A W4A16 tile's MI and dequantize work takes the same time per K-iteration whether one
  // 4-wave workgroup or several share the CU, and the resident workgroups share the loop
  // bookkeeping.  Data parallel, 26 tiles per CU: occupancy 1 holds half a workgroup per CU
  // (counted on 4 SIMDs, a CU has 2), occupancy 4 two.  The tile's compute outlasts the load
  // round trip, which the resident workgroups also share.
  const auto gfx1151 = with_fast_mall_and_dram(make_w4a16_gfx1151_hardware());
  auto tile          = [&](origami::data_type_t a_dtype, int occupancy) {
    auto problem    = make_problem(4096, 4096, 4096);
    problem.a_dtype = a_dtype;
    problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = origami::data_type_t::BFloat16;
    problem.num_cus = 40;
    auto config     = make_config(128, 128, 64, 16, 16, 16, false, 1, occupancy, 0, 0, 0);
    origami::gemm::context_t ctx(problem, gfx1151, config);
    return origami::gemm::compute_tile_latency_terms(problem, gfx1151, config, ctx);
  };
  const auto lone = tile(origami::data_type_t::Int4, 1), shared = tile(origami::data_type_t::Int4, 4);
  CAPTURE(lone.L_main, shared.L_main, lone.L_loop_overhead, shared.L_loop_overhead);
  // The main loop is the same (the per-wave score charged the lone workgroup 1.5x the compute);
  // the bookkeeping of the 64 K-iterations is shared by the resident workgroups.
  CHECK(lone.L_main == Approx(shared.L_main));
  CHECK(lone.L_loop_overhead - shared.L_loop_overhead ==
        Approx(origami::w4a16_params_t::GFX1151_K_ITER_CYCLES * 64.0 * (1.0 / 0.5 - 1.0 / 2.0)).epsilon(0.01));
}

TEST_CASE("GEMM: W4A16 epilogue does not depend on the resident workgroups", "[gemm][w4a16][gfx1151]") {
  // Only the per-K-iteration bookkeeping separates a lone workgroup from four sharing the CU,
  // so the difference grows with K from zero; a bf16 tile also exposes a lone workgroup's stores.
  const auto gfx1151 = with_fast_mall_and_dram(make_w4a16_gfx1151_hardware());
  auto gap           = [&](origami::data_type_t a_dtype, size_t k) {
    auto tile = [&](int occupancy) {
      auto problem    = make_problem(4096, 4096, k);
      problem.a_dtype = a_dtype;
      problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = origami::data_type_t::BFloat16;
      problem.num_cus = 40;
      auto config     = make_config(64, 64, 64, 16, 16, 16, false, 1, occupancy, 0, 0, 0);
      origami::gemm::context_t ctx(problem, gfx1151, config);
      return origami::gemm::compute_tile_latency(problem, gfx1151, config, ctx);
    };
    return tile(1) - tile(4);
  };
  const double w4_short = gap(origami::data_type_t::Int4, 1024), w4_long = gap(origami::data_type_t::Int4, 4096);
  const double bf_short = gap(origami::data_type_t::BFloat16, 1024), bf_long = gap(origami::data_type_t::BFloat16, 4096);
  CAPTURE(w4_short, w4_long, bf_short, bf_long);
  // 16 and 64 K-iterations.
  CHECK(w4_long / w4_short == Approx(64.0 / 16.0).epsilon(0.05));
  CHECK(bf_short - (bf_long - bf_short) / 3.0 > 0.0);
}

TEST_CASE("GEMM: W4A16 epilogue is the tile's work plus its stores", "[gemm][w4a16][gfx1151]") {
  // The K-independent part of a W4A16 tile: per-tile epilogue work at core clock (EPI_TILE_CYCLES +
  // EPI_CYCLES_PER_ELEMENT per output element) plus the stores at the memory rate.  With DRAM and MALL
  // 100x faster the stores are nearly free, so the extrapolation of the tile time to zero K-iterations
  // grows with the tile's elements at EPI_CYCLES_PER_ELEMENT (plus the prologue's one K-iteration).
  const auto gfx1151 = with_fast_mall_and_dram(make_w4a16_gfx1151_hardware());
  auto tile          = [&](size_t mt_m, size_t mt_n, size_t k) {
    auto problem    = make_problem(4096, 4096, k);
    problem.a_dtype = origami::data_type_t::Int4;
    problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = origami::data_type_t::BFloat16;
    problem.num_cus = 40;
    auto config     = make_config(mt_m, mt_n, 64, 16, 16, 16, false, 1, 2, 0, 0, 0);
    origami::gemm::context_t ctx(problem, gfx1151, config);
    return origami::gemm::compute_tile_latency(problem, gfx1151, config, ctx);
  };
  auto intercept = [&](size_t mt_m, size_t mt_n) {
    const double t1 = tile(mt_m, mt_n, 2048), t2 = tile(mt_m, mt_n, 4096);
    return t1 - (t2 - t1);
  };
  const double small = intercept(64, 64), big = intercept(128, 128);
  CAPTURE(small, big, tile(64, 64, 2048), tile(128, 128, 2048));
  const double per_element = origami::w4a16_params_t::EPI_CYCLES_PER_ELEMENT;
  CHECK(small > origami::w4a16_params_t::EPI_TILE_CYCLES + per_element * 64 * 64);
  CHECK(big - small == Approx(per_element * (128 * 128 - 64 * 64)).epsilon(0.5));
}

TEST_CASE("GEMM: gfx1150 W4A16 sharers lose L2 reuse over long K", "[gemm][w4a16][gfx1150]") {
  // Measured: MT48x192x64 (1.5 workgroups per CU) on 5376x3072x16384 bf16 read 6.3 GB from
  // memory where the lockstep model predicts 1.4 GB; the 1-per-CU MT96x256x64 read 1.09x its
  // prediction.  Sharing is kept at short K and lost faster with more workgroups per CU.
  const auto gfx1150 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1150, 16, 65536, 512 * 1024, 2 << 20, 2'100'000);
  const auto gfx1151 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1151, 40, 65536, 786432, 2 << 20, 2'100'000);
  auto hit_b = [](const origami::hardware_t& hw, size_t k, size_t mt_m, size_t mt_n, int occupancy) {
    auto p    = make_problem(5376, 3072, k);
    p.a_dtype = origami::data_type_t::Int4;
    p.b_dtype = p.c_dtype = p.d_dtype = p.mi_dtype = origami::data_type_t::BFloat16;
    const auto c = make_config(mt_m, mt_n, 64, 16, 16, 16, false, 1, occupancy, 0, 0, 0);
    const origami::gemm::context_t ctx(p, hw, c);
    return std::get<1>(origami::gemm::estimate_cache_hit_rates(p, hw, c, ctx));
  };
  // 32 K-iterations: before the drift onset, as the first timestep shows.
  const double short_multi = hit_b(gfx1150, 2048, 48, 192, 3);
  REQUIRE(short_multi > 0.9);
  // 256 K-iterations: one workgroup per CU keeps most of it, 1.5 per CU loses a fifth.
  const double long_one   = hit_b(gfx1150, 16384, 96, 256, 2);
  const double long_multi = hit_b(gfx1150, 16384, 48, 192, 3);
  CHECK(long_one == Approx(short_multi * (1.0 - (256.0 - 64.0) / 3000.0)).epsilon(0.02));
  CHECK(long_multi == Approx(short_multi * (1.0 - (256.0 - 96.0) / 768.0)).epsilon(0.02));
  REQUIRE(long_multi < long_one);
  // gfx1151 (MALL behind the L2) is not affected.
  REQUIRE(hit_b(gfx1151, 16384, 48, 192, 3) == hit_b(gfx1151, 2048, 48, 192, 3));
}

TEST_CASE("GEMM: W4A16 tiles pay the in-kernel dequantize", "[gemm][w4a16]") {
  auto config = make_config(64, 128, 64, 16, 16, 16, false, 1, 1, 0, 0, 0);
  auto tile   = [&](const origami::hardware_t& hardware, origami::data_type_t mi_dtype) {
    auto problem    = make_problem(4096, 4096, 4096);
    problem.a_dtype = origami::data_type_t::Int4;
    problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = mi_dtype;
    return origami::gemm::compute_tile_latency(
        problem, hardware, config, origami::gemm::context_t(problem, hardware, config));
  };
  // Same tile and traffic: the bf16 dequantize (rounded f32 products) takes more VALU per
  // element than the fp16 one (packed halves): 3.5 against 2.25.
  const auto gfx1151 = make_w4a16_gfx1151_hardware();
  REQUIRE(tile(gfx1151, origami::data_type_t::BFloat16) > tile(gfx1151, origami::data_type_t::Half));
  // gfx1150 runs the same kernels, so it takes the same dequantize constants.
  // gfx1150 (Strix Point) as Origami derives it from the device: 16 CUs, 2 MB L2, 2.9 GHz.
  const auto gfx1150 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1150, 16, 65536, 262144, 2097152, 2900000);
  auto small = [&](origami::data_type_t mi_dtype) {
    auto problem    = make_problem(4096, 96, 2048);
    problem.a_dtype = origami::data_type_t::Int4;
    problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = mi_dtype;
    auto c          = make_config(128, 96, 128, 16, 16, 16, false, 1, 1, 0, 0, 0);
    return origami::gemm::compute_total_latency(problem, gfx1150, c);
  };
  REQUIRE(small(origami::data_type_t::BFloat16) > small(origami::data_type_t::Half));
  // The conversion was measured on gfx1150 and gfx1151 only; elsewhere int4 A stays int4 in LDS and
  // costs no conversion, as before.
  auto int4_problem = make_problem(4096, 4096, 4096);
  int4_problem.a_dtype = origami::data_type_t::Int4;
  int4_problem.b_dtype = int4_problem.c_dtype = int4_problem.d_dtype = int4_problem.mi_dtype =
      origami::data_type_t::BFloat16;
  for (int arch : {942, 950, 1250})
    REQUIRE(origami::gemm::lds_dtype_a(int4_problem, make_hardware(arch)) == origami::data_type_t::Int4);
  REQUIRE(origami::gemm::lds_dtype_a(int4_problem, gfx1151) == origami::data_type_t::BFloat16);
}

// A W4A16 decode kernel as hipBLASLt describes it: dot2 (MI 1x1x64), MT_M weight rows x
// MT_N tokens x DepthU, one wave per workgroup, non-temporal A.
static origami::config_t make_w4a16_decode_config(size_t mt_m, size_t mt_n, size_t depth_u, int occupancy) {
  return make_config(mt_m, mt_n, depth_u, 1, 1, 64, false, 1, occupancy, 6, 0, 0);
}

static origami::problem_t make_w4a16_decode_problem(size_t rows, size_t tokens, size_t k,
                                                    origami::data_type_t mi_dtype) {
  auto problem    = make_problem(rows, tokens, k);
  problem.a_dtype = origami::data_type_t::Int4;
  problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = mi_dtype;
  return problem;
}

TEST_CASE("GEMM: W4A16 decode kernels are ranked, not rejected", "[gemm][w4a16][decode]") {
  const auto hardware = make_w4a16_gfx1151_hardware();
  const auto problem  = make_w4a16_decode_problem(4096, 2, 4096, origami::data_type_t::Half);
  const double latency
      = origami::gemm::compute_total_latency(problem, hardware, make_w4a16_decode_config(2, 2, 512, 32));
  REQUIRE(latency < std::numeric_limits<double>::max());
  // Streaming 8.4 MB of weights at about 230 GB/s, plus the fixed time: 30-60 us
  // (2900 cycles per us, the device clock).
  REQUIRE(latency > 30.0 * 2900.0);
  REQUIRE(latency < 60.0 * 2900.0);
  // Only gfx1150 and gfx1151 have the model: elsewhere the tile model rejects a dot2 W4A16 config.
  const double other = origami::gemm::compute_total_latency(problem, make_hardware(950),
                                                            make_w4a16_decode_config(2, 2, 512, 32));
  REQUIRE(other == std::numeric_limits<double>::max());
}

TEST_CASE("GEMM: dot-product kernels are modelled for any narrow A type", "[gemm][dot]") {
  // The dot-kernel model is not W4A16-specific: an int8 A streams twice the bytes of an int4 one,
  // so a DRAM-bound problem takes about twice as long.  A plain VALU MAC kernel (A as wide as B)
  // is not a dot kernel and stays rejected by the tile model.
  const auto hardware = make_w4a16_gfx1151_hardware();
  const auto config   = make_w4a16_decode_config(2, 2, 512, 32);
  auto latency        = [&](origami::data_type_t a_dtype) {
    auto problem    = make_w4a16_decode_problem(16384, 2, 16384, origami::data_type_t::BFloat16);
    problem.a_dtype = a_dtype;
    return origami::gemm::compute_total_latency(problem, hardware, config);
  };
  const double int4 = latency(origami::data_type_t::Int4);
  const double int8 = latency(origami::data_type_t::Int8);
  REQUIRE(int8 < std::numeric_limits<double>::max());
  REQUIRE(int8 / int4 == Approx(2.0).epsilon(0.05));
  REQUIRE(latency(origami::data_type_t::BFloat16) == std::numeric_limits<double>::max());
}

TEST_CASE("GEMM: W4A16 decode kernels are ranked on gfx1150", "[gemm][w4a16][decode]") {
  auto hardware = make_w4a16_gfx1151_hardware();
  hardware.arch = origami::hardware_t::architecture_t::gfx1150;
  hardware.N_CU = 16;
  hardware.mem3_perf_ratio = 60.0 / 2.9;  // gfx1150's DRAM stream rate, 60 GB/s at 2.9 GHz
  // fp16 too: the decode model does not depend on the tile model's fp16 switch.
  for (auto mi_dtype : {origami::data_type_t::Half, origami::data_type_t::BFloat16}) {
    const auto problem = make_w4a16_decode_problem(4096, 2, 4096, mi_dtype);
    const double latency
        = origami::gemm::compute_total_latency(problem, hardware, make_w4a16_decode_config(2, 2, 512, 32));
    // 8.4 MB of weights at gfx1150's DRAM bandwidth (60 GB/s): 100-160 us.
    REQUIRE(latency > 100.0 * 2900.0);
    REQUIRE(latency < 160.0 * 2900.0);
  }
}

TEST_CASE("GEMM: W4A16 decode model terms", "[gemm][w4a16][decode]") {
  const auto hardware = make_w4a16_gfx1151_hardware();
  auto latency        = [&](size_t rows, size_t tokens, size_t k, size_t mt_m, size_t mt_n, size_t du,
                     int occupancy = 6, origami::data_type_t t = origami::data_type_t::Half) {
    return origami::gemm::compute_total_latency(make_w4a16_decode_problem(rows, tokens, k, t), hardware,
                                                make_w4a16_decode_config(mt_m, mt_n, du, occupancy));
  };
  // A token tile narrower than the tokens re-reads the weights once per token tile.
  REQUIRE(latency(16384, 4, 8192, 2, 2, 512) > 1.5 * latency(16384, 4, 8192, 2, 4, 512));
  // DepthU that does not divide K pays a whole last iteration: at low occupancy, a
  // DepthU of 1024 costs more per K at K = 2560 (2.5 iterations) than at K = 3072 (3).
  REQUIRE(latency(4096, 1, 2560, 2, 1, 1024, 1) / 2560.0 > latency(4096, 1, 3072, 2, 1, 1024, 1) / 3072.0);
  // More resident waves finish the rounds sooner when the grid is latency bound.
  REQUIRE(latency(1024, 1, 16384, 2, 1, 512, 2) > latency(1024, 1, 16384, 2, 1, 512, 8));
  // The occupancy counts workgroups per WGP (two CUs): 20 WGPs x 32 workgroups hold the 512
  // waves of 1024 rows in one round, and 16 per WGP need two.
  const double launch = origami::heuristic_defaults_t::KERNEL_LAUNCH_OVERHEAD;
  REQUIRE(latency(1024, 1, 512, 2, 1, 512, 16) - launch == Catch::Approx(2.0 * (latency(1024, 1, 512, 2, 1, 512, 32) - launch)));
  REQUIRE(latency(1024, 1, 512, 2, 1, 512, 32) == latency(1024, 1, 512, 2, 1, 512, 26));
  // The decode model has no term of the activation type: the same kernel shape costs the same.
  REQUIRE(latency(4096, 1, 16384, 2, 1, 2048, 1, origami::data_type_t::BFloat16)
          == latency(4096, 1, 16384, 2, 1, 2048, 1, origami::data_type_t::Half));
}

TEST_CASE("GEMM: W4A16 Stream-K sharing tiles is not charged whole waves", "[gemm][w4a16]") {
  auto hardware = make_w4a16_gfx1151_hardware();
  auto latency  = [&](size_t m, int stream_k) {
    auto problem    = make_problem(m, 1536, 2048);
    problem.a_dtype = origami::data_type_t::Int4;
    problem.num_cus = 40;
    auto config     = make_config(256, 96, 64, 16, 16, 16, false, 1, 2, 0, 0, stream_k);
    config.workspace_size            = std::numeric_limits<size_t>::max() / 2;
    config.workspace_size_per_elem_c = 4;
    return origami::gemm::compute_total_latency(problem, hardware, config);
  };
  // 64 tiles on 40 CUs: data parallel runs a second, mostly idle wave; Stream-K
  // shares 1.6 tiles per CU (measured 2x faster on gfx1151).
  REQUIRE(latency(1024, 3) < latency(1024, 0));
  // 256 tiles (6.4 per CU): launched data parallel either way, no Stream-K advantage
  // to model.
  REQUIRE(latency(1024 * 4, 3) >= 0.9 * latency(1024 * 4, 0));
}

TEST_CASE("GEMM: gfx115x Stream-K workgroups run their share of all tiles' iterations", "[gemm][w4a16]") {
  // 4096 x 1 x 11008 int4 on gfx1151 with 64 x 32 tiles: Stream-K launches more workgroups than the
  // 64 tiles, and each runs tiles x iterations / workgroups iterations.  Charging iterations /
  // splitting_factor put the kernel below the time to stream its weights once from DRAM.
  const auto hardware = make_w4a16_gfx1151_hardware();
  auto problem        = make_problem(4096, 1, 11008);
  problem.a_dtype     = origami::data_type_t::Int4;
  problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = origami::data_type_t::BFloat16;
  problem.num_cus = 40;
  auto config     = make_config(64, 32, 128, 16, 16, 16, false, 1, 2, 0, 0, 3);
  config.workspace_size            = std::numeric_limits<size_t>::max() / 2;
  config.workspace_size_per_elem_c = 4;
  const origami::gemm::context_t ctx(problem, hardware, config);
  REQUIRE(ctx.num_wgs > ctx.num_output_tiles);
  REQUIRE(ctx.num_wgs % ctx.num_output_tiles != 0);
  const double weight_cycles = 4096.0 * 11008.0 / 2.0 / hardware.mem3_perf_ratio;
  const double latency       = origami::gemm::compute_total_latency(problem, hardware, config);
  CAPTURE(ctx.num_wgs, ctx.num_output_tiles, weight_cycles, latency);
  CHECK(latency > weight_cycles);
}

TEST_CASE("GEMM: W4A16 Stream-K charges the partial tiles of a split", "[gemm][w4a16]") {
  auto hardware = make_w4a16_gfx1151_hardware();
  auto latency  = [&](size_t mt_m, size_t mt_n) {
    auto problem    = make_problem(896, 128, 4864);
    problem.a_dtype = origami::data_type_t::Int4;
    problem.num_cus = 40;
    auto config     = make_config(mt_m, mt_n, 64, 16, 16, 16, false, 1, 2, 0, 0, 3);
    config.workspace_size            = std::numeric_limits<size_t>::max() / 2;
    config.workspace_size_per_elem_c = 4;
    return origami::gemm::compute_total_latency(problem, hardware, config);
  };
  // 896x128 output on 40 CUs: 7 tiles of 128x128 split six ways each against 28
  // tiles of 64x64 shared over the CUs; the split was measured 2.3x slower on gfx1151.
  REQUIRE(latency(128, 128) > latency(64, 64));
}

TEST_CASE("GEMM: compute_timestep_latency", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - timestep latency equals tile latency") {
      auto hardware = make_hardware(gpu_arch);
      auto problem =
          make_problem(4096, 4096, 1024, origami::transpose_t::T, origami::transpose_t::N, 2);
      auto config = make_config(128, 128, 64, 32, 32, 8, false, 8);

      auto tile_latency = origami::gemm::compute_tile_latency(
          problem, hardware, config, origami::gemm::context_t(problem, hardware, config));
      auto timestep_latency = origami::gemm::compute_timestep_latency(
          problem, hardware, config, origami::gemm::context_t(problem, hardware, config));

      REQUIRE(timestep_latency == Approx(tile_latency));
    }
  }
}

TEST_CASE("GEMM: compute_total_latency", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - smaller tiles have lower total latency") {
      auto hardware = make_hardware(gpu_arch);
      auto problem_small =
          make_problem(4096, 4096, 1024, origami::transpose_t::T, origami::transpose_t::N, 2);
      auto problem_large =
          make_problem(8192, 8192, 2048, origami::transpose_t::T, origami::transpose_t::N, 2);
      auto config = make_config(128, 128, 64, 32, 32, 8, false, 1);

      auto latency_small =
          origami::gemm::compute_total_latency(problem_small, hardware, config);
      auto latency_large =
          origami::gemm::compute_total_latency(problem_large, hardware, config);

      REQUIRE(latency_small < latency_large);
    }
  }
}

TEST_CASE("GEMM: check_lds_capacity", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - 256x256x64 tile fits in LDS") {
      auto hardware = make_hardware(gpu_arch);
      origami::dim3_t mt{256, 256, 64};

      auto fits = origami::gemm::check_lds_capacity(
          hardware, mt, origami::data_type_t::BFloat16, origami::data_type_t::BFloat16);

      REQUIRE(fits == true);
    }
  }
}

TEST_CASE("GEMM: estimate_l2_hit", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - L2 hit rate in valid range") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

      for (int wgm = 1; wgm < 1025; wgm++) {
        config.workgroup_mapping = wgm;
        auto l2_hit              = origami::gemm::estimate_l2_hit(
            problem, hardware, config, origami::gemm::context_t(problem, hardware, config));
        REQUIRE(l2_hit > 0.0);
        REQUIRE(l2_hit < 1.0);
      }
    }
  }
}

TEST_CASE("GEMM: estimate_mall_hit", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - Mall hit rate is positive") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

      for (int wgm = 1; wgm < 1025; wgm++) {
        config.workgroup_mapping = wgm;
        auto mall_hit            = origami::gemm::estimate_mall_hit(
            problem, hardware, config, origami::gemm::context_t(problem, hardware, config));
        REQUIRE(mall_hit > 0.0);
      }
    }
  }
}

// Unit tests
TEST_CASE("GEMM: calculate_work_utilization unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - calculate_work_utilization unit test") {
      auto problem = make_problem(4096, 4096, 1024);
      auto config  = make_config(256, 256, 64, 32, 32, 8, false, 1);

      // Test 1: Test with perfect tile alignment (should return 1.0)
      auto result = origami::gemm::calculate_work_utilization(problem, config);
      REQUIRE(result == 1.0);

      // Test 2: Test with non-aligned dimensions
      auto problem_non_aligned = make_problem(4351, 3839, 959);
      auto result_non_aligned  = origami::gemm::calculate_work_utilization(problem_non_aligned, config);
      REQUIRE(result_non_aligned == Approx(0.998).epsilon(1e-3));

      // Test 3: Test with zero dimensions (should return 1.0)
      auto problem_zero_dimensions = make_problem(0, 3839, 959);
      auto result_zero_dimensions =
          origami::gemm::calculate_work_utilization(problem_zero_dimensions, config);
      REQUIRE(result_zero_dimensions == 1.0);

      // Test 4: Test with very small problems
      auto problem_very_small = make_problem(10, 20, 15);
      auto result_very_small  = origami::gemm::calculate_work_utilization(problem_very_small, config);
      REQUIRE(result_very_small == Approx(0.0007152).epsilon(1e-4));

      // Test 5: Test with very large problems
      auto problem_very_large = make_problem(409601, 409601, 4095);
      auto result_very_large  = origami::gemm::calculate_work_utilization(problem_very_large, config);
      REQUIRE(result_very_large == Approx(0.998).epsilon(1e-3));

      // Test 6: Test with skinny matrices
      auto problem_skinny = make_problem(128, 81920, 1024);  // Small M, Big N
      auto result_skinny  = origami::gemm::calculate_work_utilization(problem_skinny, config);
      REQUIRE(result_skinny == 0.5);

      problem_skinny = make_problem(81920, 128, 1024);  // Small N, Big M
      result_skinny  = origami::gemm::calculate_work_utilization(problem_skinny, config);
      REQUIRE(result_skinny == 0.5);
    }
  }
}

TEST_CASE("GEMM: calculate_output_utilization unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - calculate_output_utilization unit test") {
      auto problem = make_problem(4096, 4096, 1024);
      auto config  = make_config(256, 256, 64, 32, 32, 8, false, 1);

      // Test 1: Test with perfect tile alignment (should return 1.0)
      auto result = origami::gemm::calculate_output_utilization(problem, config, 1UL);
      REQUIRE(result == 1.0);

      // Test 2: Test with non-aligned dimensions
      auto problem_non_aligned = make_problem(4351, 3839, 959);
      auto result_non_aligned =
          origami::gemm::calculate_output_utilization(problem_non_aligned, config, 1UL);
      REQUIRE(result_non_aligned == Approx(0.999).epsilon(1e-3));

      // Test 3: Test with vector_elems > 1
      auto result_with_vector_elems = origami::gemm::calculate_output_utilization(problem, config, 23UL);
      REQUIRE(result_with_vector_elems == Approx(1.010).epsilon(1e-3));

      // Test 4: Test with zero dimensions (should return 1.0)
      auto problem_zero_dimensions = make_problem(0, 3839, 959);
      auto result_zero_dimensions =
          origami::gemm::calculate_output_utilization(problem_zero_dimensions, config, 1UL);
      REQUIRE(result_zero_dimensions == 1.0);

      // Test 5: Test with different problem sizes
      auto problem_very_small = make_problem(10, 20, 15);
      auto result_very_small =
          origami::gemm::calculate_output_utilization(problem_very_small, config, 1UL);
      REQUIRE(result_very_small == Approx(0.003051).epsilon(1e-3));

      auto problem_very_large = make_problem(409601, 409601, 4095);
      auto result_very_large =
          origami::gemm::calculate_output_utilization(problem_very_large, config, 1UL);
      REQUIRE(result_very_large == Approx(0.998).epsilon(1e-3));

      auto problem_skinny = make_problem(64, 81920, 1024);  // Small M, Big N
      auto result_skinny  = origami::gemm::calculate_output_utilization(problem_skinny, config, 1UL);
      REQUIRE(result_skinny == 0.25);

      problem_skinny = make_problem(81920, 64, 1024);  // Small N, Big M
      result_skinny  = origami::gemm::calculate_output_utilization(problem_skinny, config, 1UL);
      REQUIRE(result_skinny == 0.25);
    }
  }
}

TEST_CASE("GEMM: compute_launch_parameters unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - compute_launch_parameters unit test") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

      // Returns: (reduction_t, num_wgs, num_active_cus, num_timesteps, split_factor)
      auto [reduction, num_wgs, num_active_cus, num_timesteps, split_factor] =
          origami::gemm::compute_launch_parameters(
              problem, hardware, config, origami::grid_selection_t::k_split_aware);
      REQUIRE(num_wgs > 0);
      REQUIRE(num_active_cus > 0);
      REQUIRE(num_timesteps >= 1);
      REQUIRE(split_factor >= 1);

      // Test with different grid selection algorithms
      auto result_analytical = origami::gemm::compute_launch_parameters(
          problem, hardware, config, origami::grid_selection_t::analytical);
      REQUIRE(std::get<1>(result_analytical) > 0);

      // The CU budget now comes from problem.num_cus: capping it below the
      // physical CU count must bound the number of active CUs accordingly.
      auto capped_problem    = problem;
      capped_problem.num_cus = 150;
      auto result_max_cus    = origami::gemm::compute_launch_parameters(
          capped_problem, hardware, config, origami::grid_selection_t::k_split_aware);
      REQUIRE(std::get<2>(result_max_cus) <= 150);
    }
  }
}

TEST_CASE("GEMM: count_unique_range unit test", "[gemm]") {
  // Test 1: Single tile — range covers exactly one WG
  {
    origami::dim4_t grid{1, 4, 8, 1};  // k=1, m=4, n=8, b=1
    auto u = origami::gemm::count_unique_range(grid, 8, 0, 1);
    REQUIRE(u.m == 1);
    REQUIRE(u.n == 1);
    REQUIRE(u.k == 1);
    REQUIRE(u.b == 1);
  }

  // Test 2: Full grid coverage — all tiles
  {
    origami::dim4_t grid{1, 4, 8, 1};
    auto u = origami::gemm::count_unique_range(grid, 8, 0, 32);
    REQUIRE(u.m == 4);
    REQUIRE(u.n == 8);
    REQUIRE(u.k == 1);
    REQUIRE(u.b == 1);
  }

  // Test 3: Within one slab (wgm=4), partial M
  {
    origami::dim4_t grid{1, 8, 16, 1};  // k=1, m=8, n=16, b=1
    auto u = origami::gemm::count_unique_range(grid, 4, 0, 3);
    REQUIRE(u.m == 1);
    REQUIRE(u.n == 3);
    REQUIRE(u.k == 1);
  }

  // Test 4: Within one slab, spans multiple rows
  {
    origami::dim4_t grid{1, 8, 16, 1};
    // wgm=4: slab has 8*4=32 tiles. IDs 0..7 = row0 cols 0-3, row1 cols 0-3
    auto u = origami::gemm::count_unique_range(grid, 4, 0, 8);
    REQUIRE(u.m == 2);
    REQUIRE(u.n == 4);  // full slab width
  }

  // Test 5: Across two slabs
  {
    origami::dim4_t grid{1, 4, 8, 1};
    // wgm=4: slab0 has 4*4=16 tiles (cols 0-3), slab1 has 16 tiles (cols 4-7)
    auto u = origami::gemm::count_unique_range(grid, 4, 14, 4);
    REQUIRE(u.m >= 1);
    REQUIRE(u.n >= 2);  // spans across slab boundary
  }

  // Test 6: K-split dimension
  {
    origami::dim4_t grid{4, 2, 2, 1};  // k=4 splits, m=2, n=2, b=1
    // First 4 IDs = same MN tile, different K splits
    auto u = origami::gemm::count_unique_range(grid, 2, 0, 4);
    REQUIRE(u.m == 1);
    REQUIRE(u.n == 1);
    REQUIRE(u.k == 4);
  }

  // Test 7: K-split spanning multiple MN tiles -> all K covered
  {
    origami::dim4_t grid{4, 2, 2, 1};
    auto u = origami::gemm::count_unique_range(grid, 2, 0, 5);
    REQUIRE(u.k == 4);  // crossed MN boundary, all K touched
  }

  // Test 8: Batch dimension
  {
    origami::dim4_t grid{1, 4, 4, 3};  // k=1, m=4, n=4, b=3
    // 16 tiles per batch, 48 total. Range covering 2 batches:
    auto u = origami::gemm::count_unique_range(grid, 4, 0, 32);
    REQUIRE(u.b == 2);
    REQUIRE(u.m == 4);  // multiple batches -> full M
    REQUIRE(u.n == 4);  // multiple batches -> full N
  }

  // Test 9: wgm=1 (column-first, each slab is 1 column)
  {
    origami::dim4_t grid{1, 4, 8, 1};
    auto u = origami::gemm::count_unique_range(grid, 1, 0, 4);
    REQUIRE(u.m == 4);  // 4 rows in one column
    REQUIRE(u.n == 1);  // single column slab
  }
}

TEST_CASE("GEMM: wgm_to_grid unit test", "[gemm]") {
  // Test 1: Simple 2x4 grid, wgm=4 (single slab covers all N)
  {
    origami::dim4_t grid{1, 2, 4, 1};
    origami::workgroup_mapping_t wgm{0, 0, 0, 4};
    // slab_width=4, tiles_per_slab=2*4=8. All 8 tiles in one slab.
    // offset 0: m=0,n=0  offset 1: m=0,n=1  offset 2: m=0,n=2  offset 3: m=0,n=3
    // offset 4: m=1,n=0  offset 5: m=1,n=1  offset 6: m=1,n=2  offset 7: m=1,n=3
    auto t0 = origami::gemm::wgm_to_grid(grid, wgm, 0);
    REQUIRE(t0.m == 0);
    REQUIRE(t0.n == 0);
    REQUIRE(t0.k == 0);
    REQUIRE(t0.b == 0);
    auto t3 = origami::gemm::wgm_to_grid(grid, wgm, 3);
    REQUIRE(t3.m == 0);
    REQUIRE(t3.n == 3);
    auto t4 = origami::gemm::wgm_to_grid(grid, wgm, 4);
    REQUIRE(t4.m == 1);
    REQUIRE(t4.n == 0);
    auto t7 = origami::gemm::wgm_to_grid(grid, wgm, 7);
    REQUIRE(t7.m == 1);
    REQUIRE(t7.n == 3);
  }

  // Test 2: Two slabs — 4x6 grid, wgm=3
  {
    origami::dim4_t grid{1, 4, 6, 1};
    origami::workgroup_mapping_t wgm{0, 0, 0, 3};
    // slab0 (cols 0-2): 4*3=12 tiles, slab1 (cols 3-5): 12 tiles
    auto t0 = origami::gemm::wgm_to_grid(grid, wgm, 0);
    REQUIRE(t0.m == 0);
    REQUIRE(t0.n == 0);
    auto t2 = origami::gemm::wgm_to_grid(grid, wgm, 2);
    REQUIRE(t2.m == 0);
    REQUIRE(t2.n == 2);
    auto t3 = origami::gemm::wgm_to_grid(grid, wgm, 3);
    REQUIRE(t3.m == 1);
    REQUIRE(t3.n == 0);
    auto t11 = origami::gemm::wgm_to_grid(grid, wgm, 11);
    REQUIRE(t11.m == 3);
    REQUIRE(t11.n == 2);
    // slab1 starts at id=12
    auto t12 = origami::gemm::wgm_to_grid(grid, wgm, 12);
    REQUIRE(t12.m == 0);
    REQUIRE(t12.n == 3);
    auto t23 = origami::gemm::wgm_to_grid(grid, wgm, 23);
    REQUIRE(t23.m == 3);
    REQUIRE(t23.n == 5);
  }

  // Test 3: K-splits — each MN tile has k splits
  {
    origami::dim4_t grid{4, 2, 3, 1};  // k=4, m=2, n=3, b=1
    origami::workgroup_mapping_t wgm{0, 0, 0, 3};
    // First MN tile (m=0,n=0) has ids 0..3 (k=0..3)
    auto t0 = origami::gemm::wgm_to_grid(grid, wgm, 0);
    REQUIRE(t0.m == 0);
    REQUIRE(t0.n == 0);
    REQUIRE(t0.k == 0);
    auto t3 = origami::gemm::wgm_to_grid(grid, wgm, 3);
    REQUIRE(t3.m == 0);
    REQUIRE(t3.n == 0);
    REQUIRE(t3.k == 3);
    // Second MN tile (m=0,n=1) starts at id=4
    auto t4 = origami::gemm::wgm_to_grid(grid, wgm, 4);
    REQUIRE(t4.m == 0);
    REQUIRE(t4.n == 1);
    REQUIRE(t4.k == 0);
  }

  // Test 4: Batch dimension
  {
    origami::dim4_t grid{1, 2, 2, 3};  // k=1, m=2, n=2, b=3
    origami::workgroup_mapping_t wgm{0, 0, 0, 2};
    // 4 tiles per batch. batch 0: ids 0-3, batch 1: ids 4-7, batch 2: ids 8-11
    auto t0 = origami::gemm::wgm_to_grid(grid, wgm, 0);
    REQUIRE(t0.b == 0);
    REQUIRE(t0.m == 0);
    REQUIRE(t0.n == 0);
    auto t4 = origami::gemm::wgm_to_grid(grid, wgm, 4);
    REQUIRE(t4.b == 1);
    REQUIRE(t4.m == 0);
    REQUIRE(t4.n == 0);
    auto t11 = origami::gemm::wgm_to_grid(grid, wgm, 11);
    REQUIRE(t11.b == 2);
    REQUIRE(t11.m == 1);
    REQUIRE(t11.n == 1);
  }

  // Test 5: WGMXCC interleaving
  {
    origami::dim4_t grid{1, 4, 4, 1};               // 16 tiles total
    origami::workgroup_mapping_t wgm_xcc{0, 0, 8, 4};
    origami::workgroup_mapping_t wgm_no{0, 0, 0, 4};

    // With WGMXCC, consecutive IDs should map to different XCD groups.
    // ID 0 and ID 1 should land in different XCD regions.
    auto t0_xcc = origami::gemm::wgm_to_grid(grid, wgm_xcc, 0);
    auto t1_xcc = origami::gemm::wgm_to_grid(grid, wgm_xcc, 1);
    auto t0_no  = origami::gemm::wgm_to_grid(grid, wgm_no, 0);

    // Without WGMXCC, id 0 and 1 are adjacent; with WGMXCC they're spread apart
    REQUIRE(t0_xcc.m == t0_no.m);
    REQUIRE(t0_xcc.n == t0_no.n);
    // id=1 with xcc should NOT be the same as id=1 without xcc (it gets remapped)
    auto t1_no = origami::gemm::wgm_to_grid(grid, wgm_no, 1);
    bool same  = (t1_xcc.m == t1_no.m && t1_xcc.n == t1_no.n);
    REQUIRE_FALSE(same);
  }

  // Test 6: wgm=1 — each slab is one column, M varies fastest
  {
    origami::dim4_t grid{1, 4, 3, 1};
    origami::workgroup_mapping_t wgm{0, 0, 0, 1};
    // slab_width=1, tiles_per_slab=4. Col 0: ids 0-3, col 1: ids 4-7, col 2: ids 8-11
    auto t0 = origami::gemm::wgm_to_grid(grid, wgm, 0);
    REQUIRE(t0.m == 0);
    REQUIRE(t0.n == 0);
    auto t3 = origami::gemm::wgm_to_grid(grid, wgm, 3);
    REQUIRE(t3.m == 3);
    REQUIRE(t3.n == 0);
    auto t4 = origami::gemm::wgm_to_grid(grid, wgm, 4);
    REQUIRE(t4.m == 0);
    REQUIRE(t4.n == 1);
  }

  // Test 7: Remainder slab — grid.n not divisible by wgm
  {
    origami::dim4_t grid{1, 3, 5, 1};  // 5 cols, wgm=2 -> 2 full slabs + remainder of 1
    origami::workgroup_mapping_t wgm{0, 0, 0, 2};
    // slab0: cols 0,1 (6 tiles), slab1: cols 2,3 (6 tiles), remainder: col 4 (3 tiles)
    auto t12 = origami::gemm::wgm_to_grid(grid, wgm, 12);
    REQUIRE(t12.m == 0);
    REQUIRE(t12.n == 4);
    auto t14 = origami::gemm::wgm_to_grid(grid, wgm, 14);
    REQUIRE(t14.m == 2);
    REQUIRE(t14.n == 4);
  }

  // Test 8: Brute-force 'bijection' test — every id maps to a unique (m,n,k,b) and back
  {
    origami::dim4_t grid{2, 3, 4, 2};
    origami::workgroup_mapping_t wgm{0, 0, 0, 2};
    size_t total = grid.total();

    std::set<std::tuple<size_t, size_t, size_t, size_t>> seen;
    for (size_t id = 0; id < total; ++id) {
      auto t = origami::gemm::wgm_to_grid(grid, wgm, id);
      REQUIRE(t.m < grid.m);
      REQUIRE(t.n < grid.n);
      REQUIRE(t.k < grid.k);
      REQUIRE(t.b < grid.b);
      auto key = std::make_tuple(t.m, t.n, t.k, t.b);
      REQUIRE(seen.count(key) == 0);
      seen.insert(key);
    }
    REQUIRE(seen.size() == total);
  }
}

TEST_CASE("GEMM: compute_mall_tiles unit test", "[gemm]") {
  // Test 1: Basic case — all CUs fit in one slab
  {
    auto [m, n] = origami::gemm::compute_mall_tiles(16, 32, 256, 6);
    REQUIRE(m >= 1);
    REQUIRE(m <= 16);
    REQUIRE(n >= 1);
    REQUIRE(n <= 32);
  }

  // Test 2: wgm_value == 1 → slab width 1, all CUs in M dimension
  {
    auto [m, n] = origami::gemm::compute_mall_tiles(128, 128, 256, 1);
    REQUIRE(m <= 128);
    REQUIRE(n >= 1);
  }

  // Test 3: Large wgm → slab covers entire N
  {
    auto [m, n] = origami::gemm::compute_mall_tiles(16, 8, 64, 16);
    REQUIRE(n <= 8);
    REQUIRE(m <= 16);
  }

  // Test 4: active_cus > grid tiles → wrap around
  {
    auto [m, n] = origami::gemm::compute_mall_tiles(4, 4, 256, 4);
    REQUIRE(m == 4);
    REQUIRE(n == 4);
  }

  // Test 5: Single tile grid
  {
    auto [m, n] = origami::gemm::compute_mall_tiles(1, 1, 256, 6);
    REQUIRE(m == 1);
    REQUIRE(n == 1);
  }
}

TEST_CASE("GEMM: compute_l2_tiles unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - compute_l2_tiles") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

      size_t grid_m = (4096 + 255) / 256;
      size_t grid_n = (4096 + 255) / 256;

      // Test 1: Basic — result should be in valid range
      auto [m, n] = origami::gemm::compute_l2_tiles(problem, hardware, config, grid_m, grid_n, 256, 1, 6);
      REQUIRE(m >= 1);
      REQUIRE(m <= grid_m);
      REQUIRE(n >= 1);
      REQUIRE(n <= grid_n);

      // Test 2: Larger WGM → wider slab → more N reuse
      auto [m1, n1] =
          origami::gemm::compute_l2_tiles(problem, hardware, config, grid_m, grid_n, 256, 1, 1);
      auto [m2, n2] =
          origami::gemm::compute_l2_tiles(problem, hardware, config, grid_m, grid_n, 256, 1, 8);
      // Wider slab should not have fewer N columns
      REQUIRE(n2 >= n1);

      // Test 3: With splitting factor > 1 → fewer effective CUs per XCD → smaller tile
      auto [m3, n3] =
          origami::gemm::compute_l2_tiles(problem, hardware, config, grid_m, grid_n, 256, 4, 6);
      REQUIRE(m3 <= m);  // Splitting should not increase tile size

      // Test 4: Single tile grid
      auto [m4, n4] = origami::gemm::compute_l2_tiles(problem, hardware, config, 1, 1, 256, 1, 6);
      REQUIRE(m4 == 1);
      REQUIRE(n4 == 1);
    }
  }
}

TEST_CASE("GEMM: compute_mem_bw_from_occupancy unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - compute_mem_bw_from_occupancy unit test") {
      auto hardware = make_hardware(gpu_arch);

      // Test 1: Test with various num_active_cus values
      auto result_various_num_active_cus =
          origami::gemm::compute_mem_bw_from_occupancy(hardware, hardware.N_CU);
      REQUIRE(result_various_num_active_cus == 1.0);

      // Test 2: Test with different mem_bw_per_wg_coefficients
      hardware.mem_bw_per_wg_coefficients = std::make_tuple(0, 0.008, 0);
      auto result_different_mem_bw_per_wg_coefficients =
          origami::gemm::compute_mem_bw_from_occupancy(hardware, hardware.N_CU);
      REQUIRE(result_different_mem_bw_per_wg_coefficients == 1.0);

      hardware.mem_bw_per_wg_coefficients = std::make_tuple(0, 0.17, 0);
      result_different_mem_bw_per_wg_coefficients =
          origami::gemm::compute_mem_bw_from_occupancy(hardware, hardware.N_CU);
      REQUIRE(result_different_mem_bw_per_wg_coefficients == 1.0);

      hardware.mem_bw_per_wg_coefficients = std::make_tuple(0, 0.22, 0);
      result_different_mem_bw_per_wg_coefficients =
          origami::gemm::compute_mem_bw_from_occupancy(hardware, hardware.N_CU);
      REQUIRE(result_different_mem_bw_per_wg_coefficients == 1.0);

      // Test 3: Test with values less than 1
      hardware.mem_bw_per_wg_coefficients = std::make_tuple(0.000001, 0.001, 0);
      auto result_value_less_than_one =
          origami::gemm::compute_mem_bw_from_occupancy(hardware, hardware.N_CU);
      if (gpu_arch == 942)
        REQUIRE(result_value_less_than_one == Approx(0.3964).epsilon(1e-3));
      else if (gpu_arch == 950)
        REQUIRE(result_value_less_than_one == Approx(0.32153).epsilon(1e-3));

      hardware.mem_bw_per_wg_coefficients = std::make_tuple(0.000002, 0.002, 0);
      result_value_less_than_one = origami::gemm::compute_mem_bw_from_occupancy(hardware, hardware.N_CU);
      if (gpu_arch == 942)
        REQUIRE(result_value_less_than_one == Approx(0.7928).epsilon(1e-3));
      else if (gpu_arch == 950)
        REQUIRE(result_value_less_than_one == Approx(0.64307).epsilon(1e-3));

      // Reset the value of mem_bw_per_wg_coefficients back
      if (gpu_arch == 942)
        hardware.mem_bw_per_wg_coefficients = std::make_tuple(0, 0.015, 0);
      else if (gpu_arch == 950)
        hardware.mem_bw_per_wg_coefficients = std::make_tuple(0, 0.008, 0);

      // Test 4: Verify calculation correctness (TODO)
    }
  }
}

TEST_CASE("GEMM: compute_l2_hit_rate_global unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - compute_l2_hit_rate_global unit test") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(2047, 2047, 4096);
      auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

      // Test 1: Test with various problem sizes
      auto result_various_problem_sizes = origami::gemm::compute_l2_hit_rate_global(
          problem, hardware, config, hardware.L2_capacity * 1024);
      REQUIRE(result_various_problem_sizes == 0.875);

      auto problem_small           = make_problem(331, 4077, 547);
      result_various_problem_sizes = origami::gemm::compute_l2_hit_rate_global(
          problem_small, hardware, config, hardware.L2_capacity * 1024);
      REQUIRE(result_various_problem_sizes == 0.71875);

      auto problem_large           = make_problem(8193, 4077, 7453);
      result_various_problem_sizes = origami::gemm::compute_l2_hit_rate_global(
          problem_large, hardware, config, hardware.L2_capacity * 1024);
      REQUIRE(result_various_problem_sizes == Approx(0.953).epsilon(1e-3));

      // Test 2: Test with different splitting factors (TODO)(is this a valid test case as this
      // function does not use splitting factors) Test 3: Test edge cases
      REQUIRE_THROWS_WITH(origami::gemm::compute_l2_hit_rate_global(problem, hardware, config, 0UL),
                          "L2 Capacity is zero");

      auto problem_zero = make_problem(0, 0, 7453);
      REQUIRE_THROWS_WITH(origami::gemm::compute_l2_hit_rate_global(
                              problem_zero, hardware, config, hardware.L2_capacity * 1024),
                          "estimate_l2_hit grid dimensions can not be zero");
    }
  }
}

TEST_CASE("GEMM: round_elements_to_NB unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - round_elements_to_NB unit test") {
      // Test 1: Test with various element sizes (128-byte transaction)
      auto result_various_element_sizes =
          origami::gemm::round_elements_to_NB(196, 32, 128);  // element size in bits - 32
      REQUIRE(result_various_element_sizes == 224);

      result_various_element_sizes =
          origami::gemm::round_elements_to_NB(225, 16, 128);  // element size in bits - 16
      REQUIRE(result_various_element_sizes == 256);

      result_various_element_sizes =
          origami::gemm::round_elements_to_NB(90, 8, 128);  // element size in bits - 8
      REQUIRE(result_various_element_sizes == 128);

      // Test 2: Test alignment to 128-byte boundary (TODO) (Was already covered in the above
      // example, could be skipped) Test 3: Test edge cases
      auto result_edge_cases = origami::gemm::round_elements_to_NB(0, 32, 128);
      REQUIRE(result_edge_cases == 0);

      result_edge_cases = origami::gemm::round_elements_to_NB(256, 0, 128);
      REQUIRE(result_edge_cases == 256);
    }
  }
}

TEST_CASE("GEMM: compute_cvt_overhead unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - compute_cvt_overhead unit test") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(2047, 2047, 4096);
      auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

      // Test 1: Test with Float data type
      origami::problem_t problem_Float = {
          .size            = {4097, 8001, 4096},
          .batch           = 1,
          .a_transpose     = origami::transpose_t::N,
          .b_transpose     = origami::transpose_t::T,
          .a_dtype         = origami::data_type_t::Float,
          .b_dtype         = origami::data_type_t::Float,
          .mi_dtype        = origami::data_type_t::Float,
          .a_mx_block_size = 0,
          .b_mx_block_size = 0,
      };
      auto result_test_with_Float = origami::gemm::compute_cvt_overhead(problem_Float, hardware, config);
      REQUIRE(result_test_with_Float == 0.0);

      // Test 2: Test with XFloat32 as mi_dtype and BFloat16 as a_dtype and b_dtype
      origami::problem_t problem_XFloat32 = {
          .size            = {8097, 8001, 4096},
          .batch           = 1,
          .a_transpose     = origami::transpose_t::N,
          .b_transpose     = origami::transpose_t::T,
          .a_dtype         = origami::data_type_t::BFloat16,
          .b_dtype         = origami::data_type_t::BFloat16,
          .mi_dtype        = origami::data_type_t::XFloat32,
          .a_mx_block_size = 0,
          .b_mx_block_size = 0,
      };
      auto result_test_with_XFloat32 =
          origami::gemm::compute_cvt_overhead(problem_XFloat32, hardware, config);
      REQUIRE(result_test_with_XFloat32 == 0.0);

      // Test 3: Test conversion overhead calculation (TODO) (Need more clarification)
      // Test 4: Test with different tile sizes
      auto result_with_different_tile_sizes =
          origami::gemm::compute_cvt_overhead(problem, hardware, config);
      REQUIRE(result_with_different_tile_sizes == 0.0);

      config                           = make_config(128, 128, 64, 32, 32, 8, false, 1);
      result_with_different_tile_sizes = origami::gemm::compute_cvt_overhead(problem, hardware, config);
      REQUIRE(result_with_different_tile_sizes == 0.0);

      config                           = make_config(64, 64, 256, 32, 32, 8, false, 1);
      result_with_different_tile_sizes = origami::gemm::compute_cvt_overhead(problem, hardware, config);
      REQUIRE(result_with_different_tile_sizes == 0.0);
    }
  }
}

TEST_CASE("GEMM: tf32 conversion cost follows the kernel's wave layout", "[gemm][cvt]") {
  auto hardware = make_hardware(950);
  auto x3       = make_problem(4096, 4096, 4096, origami::transpose_t::N, origami::transpose_t::N);
  x3.a_dtype    = origami::data_type_t::Float;
  x3.b_dtype    = origami::data_type_t::Float;
  x3.c_dtype    = origami::data_type_t::Float;
  x3.d_dtype    = origami::data_type_t::Float;
  x3.mi_dtype   = origami::data_type_t::XFloat32;
  auto x1       = x3;
  x1.mi_dtype   = origami::data_type_t::BFloat16;

  auto with_waves = [](int wave_group_m, int wave_group_n, int local_split_u) {
    auto config      = make_config(64, 32, 128, 16, 16, 32);
    auto& tp         = config.tensile();
    tp.wave_group_m  = wave_group_m;
    tp.wave_group_n  = wave_group_n;
    tp.local_split_u = local_split_u;
    return config;
  };
  using cvt_fn =
      double (*)(const origami::problem_t&, const origami::hardware_t&, const origami::config_t&);
  const std::vector<std::pair<const char*, std::pair<cvt_fn, origami::problem_t>>> variants = {
      {"x3", {&origami::gemm::compute_cvt_overhead, x3}},
      {"x1", {&origami::gemm::compute_cvt_overhead_x1, x1}}};
  for (const auto& [label, fn_problem] : variants) {
    DYNAMIC_SECTION(label) {
      const auto& [cvt, problem]  = fn_problem;
      const double default_layout = cvt(problem, hardware, make_config(64, 32, 128, 16, 16, 32));
      const double two_by_two     = cvt(problem, hardware, with_waves(2, 2, 1));
      const double one_wave       = cvt(problem, hardware, with_waves(1, 1, 1));
      const double one_wave_lsu4  = cvt(problem, hardware, with_waves(1, 1, 4));

      // Without Tensile params the kernel is taken as the default 2x2 wave group.
      REQUIRE(default_layout == two_by_two);
      REQUIRE(two_by_two > 0.0);
      // A single wave converts the whole tile's operands, not a quarter of them.
      REQUIRE(one_wave > two_by_two);
      // Each LocalSplitU group converts only its share of the K-slice.
      REQUIRE(one_wave_lsu4 < one_wave);
    }
  }
}

TEST_CASE("GEMM: LocalSplitU waves fill SIMDs a single-wave group leaves idle", "[gemm][lsu]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      // A single output tile: no CU holds more than one WG, so only that WG's waves run.
      auto problem = make_problem(128, 128, 8192);
      auto latency = [&](int wave_group_m, int wave_group_n, int local_split_u) {
        auto config      = make_config(128, 128, 64, 16, 16, 16, false, 1, 1, 0, 0, 0);
        auto& tp         = config.tensile();
        tp.wave_group_m  = wave_group_m;
        tp.wave_group_n  = wave_group_n;
        tp.local_split_u = local_split_u;
        return origami::gemm::compute_total_latency(problem, hardware, config);
      };
      REQUIRE(latency(1, 1, 4) < latency(1, 1, 1));
    }
  }
}

TEST_CASE("GEMM: occupancy only helps when the grid fills it", "[gemm][occupancy]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      auto latency  = [&](size_t m, size_t n, int occupancy) {
        auto config = make_config(128, 128, 64, 16, 16, 16, false, 1, occupancy, 0, 0, 0);
        return origami::gemm::compute_total_latency(make_problem(m, n, 4096), hardware, config);
      };
      // Four tiles: no CU gets a second WG, whatever the kernel's occupancy allows.  gfx1250 kernels built
      // for a higher occupancy carry a measured per-kernel cost per doubling of it.
      if (hardware.is_cdna5())
        REQUIRE(latency(256, 256, 2) - latency(256, 256, 1) ==
                Approx(origami::heuristic_defaults_t::GFX1250_KERNEL_FIXED_CLK_PER_LOG2_OCC));
      else
        REQUIRE(latency(256, 256, 2) == latency(256, 256, 1));
      // Thousands of tiles: a second resident WG hides cross-WG stalls.  gfx1250 has no measured
      // co-residency gain, so its tile time does not depend on occupancy.
      if (hardware.is_cdna5())
        REQUIRE(latency(8192, 8192, 2) - latency(8192, 8192, 1) ==
                Approx(origami::heuristic_defaults_t::GFX1250_KERNEL_FIXED_CLK_PER_LOG2_OCC));
      else
        REQUIRE(latency(8192, 8192, 2) < latency(8192, 8192, 1));
    }
  }
}

TEST_CASE("GEMM: a problem narrower than one MFMA isn't charged twice for its padding",
          "[gemm][etp]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware = make_hardware(gpu_arch);
      // A 16-wide tile does the same MFMA work for N=1 as for N=16, and N=1 moves less data.
      auto latency = [&](size_t n) {
        auto config = make_config(256, 16, 64, 16, 16, 16, false, 1, 2, 0, 0, 0);
        auto problem =
            make_problem(4096, n, 4096, origami::transpose_t::N, origami::transpose_t::N);
        return origami::gemm::compute_total_latency(problem, hardware, config);
      };
      REQUIRE(latency(1) <= latency(16));
    }
  }
}

TEST_CASE("GEMM: arithmetic_intensity and emulated_tf32_arithmetic_intensity unit case test",
          "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION(
        "gfx" << gpu_arch
              << " - arithmetic_intensity and emulated_tf32_arithmetic_intensity unit case test") {
      // Test 1: Test calculation correctness
      auto result = origami::gemm::arithmetic_intensity(2047, 2047, 4096, 2);
      REQUIRE(result == Approx(818.879).epsilon(1e-3));

      result = origami::gemm::emulated_tf32_arithmetic_intensity(2047, 2047, 4096, 2);
      REQUIRE(result == Approx(2456.639).epsilon(1e-3));

      // Test 2: Test with various m, n, k, bytes_per_element
      auto result_various_problem_size = origami::gemm::arithmetic_intensity(127, 4097, 8193, 2);
      REQUIRE(result_various_problem_size == Approx(121.356).epsilon(1e-3));

      result_various_problem_size = origami::gemm::arithmetic_intensity(4097, 4097, 257, 4);
      REQUIRE(result_various_problem_size == Approx(114.175).epsilon(1e-3));

      result_various_problem_size = origami::gemm::arithmetic_intensity(237, 4097, 8183, 4);
      REQUIRE(result_various_problem_size == Approx(109.034).epsilon(1e-3));

      result_various_problem_size = origami::gemm::emulated_tf32_arithmetic_intensity(127, 4097, 8193, 2);
      REQUIRE(result_various_problem_size == Approx(364.0709).epsilon(1e-3));

      result_various_problem_size = origami::gemm::emulated_tf32_arithmetic_intensity(4097, 4097, 257, 4);
      REQUIRE(result_various_problem_size == Approx(342.527).epsilon(1e-3));

      result_various_problem_size = origami::gemm::emulated_tf32_arithmetic_intensity(237, 4097, 8183, 4);
      REQUIRE(result_various_problem_size == Approx(327.104).epsilon(1e-3));

      // Test 3: Test edge cases (zero values)
      auto result_zero_value = origami::gemm::arithmetic_intensity(0, 0, 0, 4);
      REQUIRE(result_zero_value == 0.0);

      result_zero_value = origami::gemm::emulated_tf32_arithmetic_intensity(0, 0, 0, 2);
      REQUIRE(result_zero_value == 0.0);
    }
  }
}

TEST_CASE("GEMM: check_lds_capacity unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - check_lds_capacity unit test") {
      auto hardware = make_hardware(gpu_arch);

      if (gpu_arch == 942) {
        // Test 1: Test with tiles that exceed LDS capacity
        auto result_tiles_exceed_LDS_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {256, 256, 256},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);
        REQUIRE(result_tiles_exceed_LDS_capacity == false);

        result_tiles_exceed_LDS_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {128, 128, 256},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);
        REQUIRE(result_tiles_exceed_LDS_capacity == false);

        result_tiles_exceed_LDS_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {64, 128, 256},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);
        REQUIRE(result_tiles_exceed_LDS_capacity == false);

        // Test 2: Test with different data type combinations
        auto result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {64, 64, 256}, origami::data_type_t::Half, origami::data_type_t::Half);
        REQUIRE(result_different_data_type == true);

        result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {256, 256, 512}, origami::data_type_t::Double, origami::data_type_t::Double);
        REQUIRE(result_different_data_type == false);

        result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {128, 128, 64}, origami::data_type_t::Int8, origami::data_type_t::Int8);
        REQUIRE(result_different_data_type == true);

        result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {128, 128, 32}, origami::data_type_t::Int64, origami::data_type_t::Int64);
        REQUIRE(result_different_data_type == true);

        // Test 3: Test with Float (element_size = 16) (TODO: Need more clarification)

        // Test 4: Test edge cases (exactly at capacity, just over)
        auto result_exactly_at_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {256, 256, 64},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::Float8);  // exactly at capacity
        REQUIRE(result_exactly_at_capacity == true);

        result_exactly_at_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {192, 96, 128},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);  // just over
        REQUIRE(result_exactly_at_capacity == false);
      } else if (gpu_arch == 950) {
        // Test 1: Test with tiles that exceed LDS capacity
        auto result_tiles_exceed_LDS_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {512, 512, 256},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);
        REQUIRE(result_tiles_exceed_LDS_capacity == false);

        result_tiles_exceed_LDS_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {256, 256, 512},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);
        REQUIRE(result_tiles_exceed_LDS_capacity == false);

        result_tiles_exceed_LDS_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {512, 128, 256},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);
        REQUIRE(result_tiles_exceed_LDS_capacity == false);

        // Test 2: Test with different data type combinations
        auto result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {64, 64, 256}, origami::data_type_t::Half, origami::data_type_t::Half);
        REQUIRE(result_different_data_type == true);

        result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {256, 256, 512}, origami::data_type_t::Double, origami::data_type_t::Double);
        REQUIRE(result_different_data_type == false);

        result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {256, 256, 64}, origami::data_type_t::Int8, origami::data_type_t::Int8);
        REQUIRE(result_different_data_type == true);

        result_different_data_type = origami::gemm::check_lds_capacity(
            hardware, {256, 256, 32}, origami::data_type_t::Int64, origami::data_type_t::Int64);
        REQUIRE(result_different_data_type == true);

        // Test 3: Test with Float (element_size = 16) (TODO: Need more clarification)

        // Test 4: Test edge cases (exactly at capacity, just over)
        auto result_exactly_at_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {512, 128, 256},
                                        origami::data_type_t::Float8,
                                        origami::data_type_t::Float8);  // exactly at capacity
        REQUIRE(result_exactly_at_capacity == true);

        result_exactly_at_capacity =
            origami::gemm::check_lds_capacity(hardware,
                                        {512, 192, 256},
                                        origami::data_type_t::BFloat16,
                                        origami::data_type_t::BFloat16);  // just over
        REQUIRE(result_exactly_at_capacity == false);
      }
    }
  }
}

TEST_CASE("GEMM: estimate_l2_hit and estimate_mall_hit unit test", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch
                          << " - estimate_l2_hit and estimate_mall_hit with context_t") {
      auto hardware = make_hardware(gpu_arch);

      auto check_rates = [&](origami::problem_t& p, origami::config_t& c) {
        origami::gemm::context_t ctx(p, hardware, c);
        auto l2   = origami::gemm::estimate_l2_hit(p, hardware, c, ctx);
        auto mall = origami::gemm::estimate_mall_hit(p, hardware, c, ctx);
        REQUIRE(l2 >= 0.0);
        REQUIRE(l2 <= 1.0);
        REQUIRE(mall >= 0.0);
        REQUIRE(mall <= 1.0);
      };

      // Various problem/config combinations
      auto p1 = make_problem(2047, 2047, 4096);
      auto c1 = make_config(256, 256, 64, 32, 32, 8, false, 1);
      check_rates(p1, c1);

      auto p2 = make_problem(8193, 2047, 4096);
      auto c2 = make_config(128, 128, 128, 32, 32, 8, 1);
      check_rates(p2, c2);

      auto p3 = make_problem(8193, 4093, 1024);
      auto c3 = make_config(64, 128, 128, 32, 32, 8, 1);
      check_rates(p3, c3);

      // Edge cases
      auto p_small = make_problem(10, 11, 253);
      auto c_edge  = make_config(256, 256, 64, 32, 32, 8, 1);
      check_rates(p_small, c_edge);

      auto p_large = make_problem(81930, 40930, 10240);
      check_rates(p_large, c_edge);
    }
  }
}

TEST_CASE("GEMM: count_unique_tiles unit test", "[gemm]") {
  const size_t N_CU    = 256;
  const size_t num_xcd = 8;

  SECTION("grid_b=64, grid_k=1, wgmxcc=1 — round-robin strided across batches") {
    // Grid: 2×2×1×64, wgm=1, wgmxcc=1 (no wgmxcc)
    // stride=8, mnk=4, each strided tile lands in a different batch
    auto u = origami::gemm::count_unique_tiles({1, 2, 2, 64}, {0, 0, 1, 1}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 1);
    CHECK(u.m == 1);
    CHECK(u.n == 1);
    CHECK(u.b == 32);
  }

  SECTION("grid_b=64, grid_k=1, wgmxcc=8 — contiguous block spans all mn per batch") {
    // Grid: 2×2×1×64, wgm=1, wgmxcc=8
    // Each XCD gets 32 contiguous tiles -> 4 mn × 8 batches
    auto u = origami::gemm::count_unique_tiles({1, 2, 2, 64}, {0, 0, 8, 1}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 1);
    CHECK(u.m == 2);
    CHECK(u.n == 2);
    CHECK(u.b == 8);
  }

  SECTION("grid_k=64, grid_b=1, wgmxcc=1 — round-robin strided across k-splits") {
    // Grid: 2×2×64×1, wgm=1, wgmxcc=1
    // stride=8 cycles through k: unique_k = 64/gcd(8,64) = 8
    auto u = origami::gemm::count_unique_tiles({64, 2, 2, 1}, {0, 0, 1, 1}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 8);
    CHECK(u.m == 2);
    CHECK(u.n == 2);
    CHECK(u.b == 1);
  }

  SECTION("grid_k=64, grid_b=1, wgmxcc=8 — contiguous block within one mn tile") {
    // Grid: 2×2×64×1, wgm=1, wgmxcc=8
    // Each XCD gets 32 contiguous tiles -> 32 k-splits in mn_id=0
    auto u = origami::gemm::count_unique_tiles({64, 2, 2, 1}, {0, 0, 8, 1}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 32);
    CHECK(u.m == 1);
    CHECK(u.n == 1);
    CHECK(u.b == 1);
  }

  SECTION("16×16 grid, wgmxcc=8, wgm=4 — contiguous block in first WGM slab") {
    // Grid: 16×16×1×1, wgm=4, wgmxcc=8
    // 32 contiguous tiles → 8 m-rows × 4 n-columns (one slab)
    auto u = origami::gemm::count_unique_tiles({1, 16, 16, 1}, {0, 0, 8, 4}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 1);
    CHECK(u.m == 8);
    CHECK(u.n == 4);
    CHECK(u.b == 1);
  }

  SECTION("8×8 grid with k=4, wgmxcc=8, wgm=2 — mixed k and mn") {
    // Grid: 8×8×4×1, wgm=2, wgmxcc=8
    // 32 contiguous tiles → 4 k-splits × 4 m-rows × 2 n-columns
    auto u = origami::gemm::count_unique_tiles({4, 8, 8, 1}, {0, 0, 8, 2}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 4);
    CHECK(u.m == 4);
    CHECK(u.n == 2);
    CHECK(u.b == 1);
  }

  SECTION("All XCDs report the same unique counts") {
    // With wgmxcc=8, all XCDs should see the same tile structure
    for (size_t xcd = 0; xcd < num_xcd; ++xcd) {
      auto u = origami::gemm::count_unique_tiles({1, 16, 16, 1}, {0, 0, 8, 4}, N_CU, num_xcd, xcd, 0);
      CHECK(u.k == 1);
      CHECK(u.m == 8);
      CHECK(u.n == 4);
      CHECK(u.b == 1);
    }
  }

  SECTION("Zero/degenerate inputs return zeros") {
    CHECK(origami::gemm::count_unique_tiles({1, 4, 4, 1}, {0, 0, 8, 4}, 0, 8, 0, 0).m == 0);
    CHECK(origami::gemm::count_unique_tiles({1, 4, 4, 1}, {0, 0, 8, 4}, 256, 0, 0, 0).m == 0);
    CHECK(origami::gemm::count_unique_tiles({1, 0, 4, 1}, {0, 0, 8, 4}, 256, 8, 0, 0).m == 0);
    CHECK(origami::gemm::count_unique_tiles({0, 4, 4, 1}, {0, 0, 8, 4}, 256, 8, 0, 0).k == 0);
  }

  SECTION("Timestep beyond available tiles returns zeros") {
    // 16 tiles total, 256 CUs -> 1 timestep. Timestep 1 should be empty.
    origami::dim4_t grid{1, 4, 4, 1};
    auto u = origami::gemm::count_unique_tiles(grid, {0, 0, 1, 4}, N_CU, num_xcd, 0, 1);
    CHECK(u.m == 0);
    CHECK(u.n == 0);
    CHECK(u.k == 0);
    CHECK(u.b == 0);
  }

  SECTION("Single tile grid — all XCDs see at most 1 tile") {
    origami::dim4_t grid{1, 1, 1, 1};
    auto u0 = origami::gemm::count_unique_tiles(grid, {0, 0, 1, 1}, N_CU, num_xcd, 0, 0);
    CHECK(u0.m == 1);
    CHECK(u0.n == 1);
    CHECK(u0.k == 1);
    CHECK(u0.b == 1);
    // XCD 1 should get nothing (only 1 tile, XCD 0 gets it)
    auto u1 = origami::gemm::count_unique_tiles(grid, {0, 0, 1, 1}, N_CU, num_xcd, 1, 0);
    CHECK(u1.m == 0);
  }

  SECTION("Round-robin: large grid, all MN tiles covered per XCD") {
    // 32x32 grid = 1024 tiles, 256 CUs, 8 XCDs -> 32 tiles/XCD.
    // stride=8 across 1024 MN tiles -> each XCD sees many M and N values.
    origami::dim4_t grid{1, 32, 32, 1};
    auto u = origami::gemm::count_unique_tiles(grid, {0, 0, 1, 4}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 1);
    CHECK(u.m >= 1);
    CHECK(u.m <= 32);
    CHECK(u.n >= 1);
    CHECK(u.n <= 32);
    CHECK(u.b == 1);
  }

  SECTION("Round-robin: stride aligns with grid.k") {
    // grid.k=8, stride=8 -> gcd=8, unique_k = 8/8 = 1.
    // Each XCD sees a single K-split but many MN tiles.
    origami::dim4_t grid{8, 4, 4, 1};
    auto u = origami::gemm::count_unique_tiles(grid, {0, 0, 1, 4}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 1);
    CHECK(u.m >= 1);
    CHECK(u.n >= 1);
  }

  SECTION("Round-robin: stride coprime with grid.k") {
    // grid.k=3, stride=8 -> gcd(8,3)=1, unique_k = 3/1 = 3 (all K-splits).
    origami::dim4_t grid{3, 4, 4, 1};
    auto u = origami::gemm::count_unique_tiles(grid, {0, 0, 1, 4}, N_CU, num_xcd, 0, 0);
    CHECK(u.k == 3);
  }

  SECTION("WGMXCC: last XCD gets correct tiles") {
    // 256 tiles, 8 XCDs -> 32 per XCD. Last XCD starts at 7*32=224.
    origami::dim4_t grid{1, 16, 16, 1};
    auto u_first = origami::gemm::count_unique_tiles(grid, {0, 0, 8, 4}, N_CU, num_xcd, 0, 0);
    auto u_last  = origami::gemm::count_unique_tiles(grid, {0, 0, 8, 4}, N_CU, num_xcd, 7, 0);
    // Both should get same structure with symmetric grid
    CHECK(u_first.k == u_last.k);
    CHECK(u_first.b == u_last.b);
    // M/N may differ since they're at different positions, but should be valid
    CHECK(u_last.m >= 1);
    CHECK(u_last.m <= 16);
    CHECK(u_last.n >= 1);
    CHECK(u_last.n <= 16);
  }

  SECTION("Unique counts never exceed grid dimensions") {
    // Fuzz-like: various grid shapes should never produce out-of-range results
    std::vector<origami::dim4_t> grids             = {{1, 3, 7, 1},
                                                      {4, 5, 5, 2},
                                                      {1, 1, 64, 1},
                                                      {1, 64, 1, 1},
                                                      {8, 4, 4, 4},
                                                      {1, 16, 16, 1},
                                                      {2, 8, 8, 3}};
    std::vector<origami::workgroup_mapping_t> wgms = {
        {0, 0, 8, 1}, {0, 0, 8, 4}, {0, 0, 8, 8}, {0, 0, 1, 1}, {0, 0, 0, 6}};
    for (auto& g : grids) {
      for (auto& w : wgms) {
        for (size_t xcd = 0; xcd < num_xcd; ++xcd) {
          auto u = origami::gemm::count_unique_tiles(g, w, N_CU, num_xcd, xcd, 0);
          CHECK(u.m <= g.m);
          CHECK(u.n <= g.n);
          CHECK(u.k <= g.k);
          CHECK(u.b <= g.b);
        }
      }
    }
  }
}

TEST_CASE("Heuristics: Default parameters", "[heuristics]") {
  origami::heuristic_params_t defaults;

  REQUIRE(defaults.weight_tile_total == 1.0);
  REQUIRE(defaults.main_loop_efficiency == 1.0);
  REQUIRE_FALSE(defaults.reject);
}

TEST_CASE("Heuristics: Parameter merging", "[heuristics]") {
  origami::heuristic_params_t base;
  origami::heuristic_params_t override;

  // Set a non-default value in override
  override.weight_tile_total = 2.0;

  // Merge override into base
  base.merge_with(override);

  // Check that the overridden value changed
  REQUIRE(base.weight_tile_total == 2.0);

  // Check that non-overridden values remain default
  REQUIRE(base.main_loop_efficiency == origami::heuristic_defaults_t::MAIN_LOOP_EFFICIENCY);
  REQUIRE_FALSE(base.reject);
}

TEST_CASE("Heuristics: Key matching - exact match", "[heuristics]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 1024);
  auto config   = make_config(256, 256, 64, 16, 16, 16);

  problem.mi_dtype    = origami::data_type_t::BFloat16;
  problem.a_transpose = origami::transpose_t::T;
  problem.b_transpose = origami::transpose_t::N;

  origami::heuristic_key_t key;
  key.arch        = origami::hardware_t::architecture_t::gfx950;
  key.mi_dtype    = origami::data_type_t::BFloat16;
  key.a_transpose = origami::transpose_t::T;
  key.b_transpose = origami::transpose_t::N;
  key.mt_m        = 256;
  key.mt_n        = 256;
  key.mt_k        = 64;

  REQUIRE(key.matches(problem, hardware, config) == true);
}

TEST_CASE("Heuristics: Key matching - wildcard", "[heuristics]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 1024);
  auto config   = make_config(256, 256, 64, 16, 16, 16);

  problem.mi_dtype    = origami::data_type_t::BFloat16;
  problem.a_transpose = origami::transpose_t::N;
  problem.b_transpose = origami::transpose_t::T;

  origami::heuristic_key_t key;
  key.arch     = origami::hardware_t::architecture_t::gfx950;
  key.mi_dtype = origami::data_type_t::BFloat16;
  // a_transpose, b_transpose, and tile sizes are wildcards (not set)

  REQUIRE(key.matches(problem, hardware, config) == true);
}

TEST_CASE("Heuristics: Key matching - mismatch", "[heuristics]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 1024);
  auto config   = make_config(256, 256, 64, 16, 16, 16);

  problem.mi_dtype    = origami::data_type_t::BFloat16;
  problem.a_transpose = origami::transpose_t::N;
  problem.b_transpose = origami::transpose_t::T;

  origami::heuristic_key_t key;
  key.arch        = origami::hardware_t::architecture_t::gfx950;
  key.mi_dtype    = origami::data_type_t::BFloat16;
  key.a_transpose = origami::transpose_t::T;  // Mismatch!
  key.b_transpose = origami::transpose_t::T;

  REQUIRE(key.matches(problem, hardware, config) == false);
}

TEST_CASE("Heuristics: Key matching - problem size ranges", "[heuristics]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 4096);
  auto config   = make_config(256, 256, 64, 16, 16, 16);

  origami::heuristic_key_t key;
  key.min_k = 2048;
  key.max_k = 8192;

  REQUIRE(key.matches(problem, hardware, config) == true);

  // Test below minimum
  problem = make_problem(1024, 1024, 1024);
  REQUIRE(key.matches(problem, hardware, config) == false);

  // Test above maximum
  problem = make_problem(1024, 1024, 16384);
  REQUIRE(key.matches(problem, hardware, config) == false);
}

TEST_CASE("Heuristics: Key specificity", "[heuristics]") {
  origami::heuristic_key_t key1;
  key1.arch = origami::hardware_t::architecture_t::gfx950;
  REQUIRE(key1.specificity() == 1);

  origami::heuristic_key_t key2;
  key2.arch     = origami::hardware_t::architecture_t::gfx950;
  key2.mi_dtype = origami::data_type_t::BFloat16;
  key2.mt_m     = 256;
  key2.mt_n     = 256;
  key2.mt_k     = 64;
  REQUIRE(key2.specificity() == 5);

  // More specific key should have higher specificity
  REQUIRE(key2.specificity() > key1.specificity());
}

TEST_CASE("Heuristics: Database lookup - successful call", "[heuristics]") {
  auto& db = origami::heuristics_database_t::get_instance();

  auto hardware = make_hardware(942);
  auto problem  = make_problem(128, 128, 128);
  auto config   = make_config(64, 64, 32, 16, 16, 16);

  problem.a_dtype     = origami::data_type_t::Half;
  problem.b_dtype     = origami::data_type_t::Half;
  problem.mi_dtype    = origami::data_type_t::Half;
  problem.a_transpose = origami::transpose_t::N;
  problem.b_transpose = origami::transpose_t::N;

  // Test that lookup completes without error
  auto params = db.lookup(problem, hardware, config);

  // Verify that we got some parameters back
  REQUIRE(params.weight_tile_total > 0.0);
  REQUIRE(params.main_loop_efficiency > 0.0);
  REQUIRE(params.main_loop_efficiency <= 1.0);
}

TEST_CASE("Heuristics: Optimized kernel efficiency lookup", "[heuristics]") {
  auto& db = origami::heuristics_database_t::get_instance();

  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 1024);
  auto config   = make_config(256, 256, 64, 16, 16, 16);

  problem.a_dtype                 = origami::data_type_t::BFloat16;
  problem.b_dtype                 = origami::data_type_t::BFloat16;
  problem.mi_dtype                = origami::data_type_t::BFloat16;
  problem.a_transpose             = origami::transpose_t::N;
  problem.b_transpose             = origami::transpose_t::T;
  config.hand_optimized_main_loop = true;

  auto params = db.lookup(problem, hardware, config);

  REQUIRE(params.main_loop_efficiency == Approx(100.0 / 115.0).epsilon(1e-6));
}

TEST_CASE("Heuristics: CMS macrotile differentiation", "[heuristics]") {
  const double bf16_nt_160 =
      lookup_cms_main_loop_efficiency(origami::data_type_t::BFloat16,
                                        origami::transpose_t::N,
                                        origami::transpose_t::T,
                                        160,
                                        256,
                                        64);
  const double bf16_nt_192 =
      lookup_cms_main_loop_efficiency(origami::data_type_t::BFloat16,
                                        origami::transpose_t::N,
                                        origami::transpose_t::T,
                                        192,
                                        256,
                                        64);
  const double bf16_nt_256 =
      lookup_cms_main_loop_efficiency(origami::data_type_t::BFloat16,
                                        origami::transpose_t::N,
                                        origami::transpose_t::T,
                                        256,
                                        256,
                                        64);

  REQUIRE(bf16_nt_160 == Approx(100.0 / 120.0).epsilon(1e-6));
  REQUIRE(bf16_nt_192 == Approx(100.0 / 110.0).epsilon(1e-6));
  REQUIRE(bf16_nt_256 == Approx(100.0 / 115.0).epsilon(1e-6));
  REQUIRE(bf16_nt_160 != Approx(bf16_nt_192));
  REQUIRE(bf16_nt_192 != Approx(bf16_nt_256));

  const double tf32_tn_128 =
      lookup_cms_main_loop_efficiency(origami::data_type_t::XFloat32,
                                        origami::transpose_t::T,
                                        origami::transpose_t::N,
                                        128,
                                        256,
                                        32);
  const double tf32_tn_192 =
      lookup_cms_main_loop_efficiency(origami::data_type_t::XFloat32,
                                        origami::transpose_t::T,
                                        origami::transpose_t::N,
                                        192,
                                        256,
                                        32);

  REQUIRE(tf32_tn_128 == Approx(100.0 / 126.0).epsilon(1e-6));
  REQUIRE(tf32_tn_192 == Approx(100.0 / 123.0).epsilon(1e-6));
  REQUIRE(tf32_tn_128 != Approx(tf32_tn_192));
}

TEST_CASE("Heuristics: CMS dtype differentiation", "[heuristics]") {
  const double bf16_nt_160 =
      lookup_cms_main_loop_efficiency(origami::data_type_t::BFloat16,
                                        origami::transpose_t::N,
                                        origami::transpose_t::T,
                                        160,
                                        256,
                                        64);
  const double fp16_nt_160 = lookup_cms_main_loop_efficiency(origami::data_type_t::Half,
                                                               origami::transpose_t::N,
                                                               origami::transpose_t::T,
                                                               160,
                                                               256,
                                                               64);

  REQUIRE(bf16_nt_160 == Approx(100.0 / 120.0).epsilon(1e-6));
  REQUIRE(fp16_nt_160 == Approx(1.0).epsilon(1e-6));
  REQUIRE(bf16_nt_160 != Approx(fp16_nt_160));

  const double fp16_nt_unique =
      lookup_cms_main_loop_efficiency(origami::data_type_t::Half,
                                        origami::transpose_t::N,
                                        origami::transpose_t::T,
                                        192,
                                        320,
                                        64);
  const double bf16_nt_missing =
      lookup_cms_main_loop_efficiency(origami::data_type_t::BFloat16,
                                        origami::transpose_t::N,
                                        origami::transpose_t::T,
                                        192,
                                        320,
                                        64);

  REQUIRE(fp16_nt_unique == Approx(100.0 / 110.0).epsilon(1e-6));
  REQUIRE(bf16_nt_missing == Approx(1.0).epsilon(1e-6));
  REQUIRE(fp16_nt_unique != Approx(bf16_nt_missing));

  const double tf32_tn =
      lookup_cms_main_loop_efficiency(origami::data_type_t::XFloat32,
                                        origami::transpose_t::T,
                                        origami::transpose_t::N,
                                        128,
                                        256,
                                        32);
  const double bf16_tn =
      lookup_cms_main_loop_efficiency(origami::data_type_t::BFloat16,
                                        origami::transpose_t::T,
                                        origami::transpose_t::N,
                                        256,
                                        256,
                                        64);

  REQUIRE(tf32_tn == Approx(100.0 / 126.0).epsilon(1e-6));
  REQUIRE(bf16_tn == Approx(100.0 / 115.0).epsilon(1e-6));
  REQUIRE(tf32_tn != Approx(bf16_tn));
}

TEST_CASE("Heuristics: CMS unregistered hand-optimized kernel", "[heuristics]") {
  const double efficiency = lookup_cms_main_loop_efficiency(origami::data_type_t::BFloat16,
                                                              origami::transpose_t::N,
                                                              origami::transpose_t::T,
                                                              128,
                                                              256,
                                                              64);

  REQUIRE(efficiency == Approx(1.0).epsilon(1e-6));
}

TEST_CASE("Heuristics: TF32 emulation - memory bound", "[heuristics]") {
  auto& db = origami::heuristics_database_t::get_instance();

  auto hardware = make_hardware(950);
  // Small problem: arith intensity = (3*2*512*512*512) / ((512*512 + 512*512 + 512*512) * 4) = 256
  // < 1000
  auto problem = make_problem(512, 512, 512);
  auto config  = make_config(256, 256, 32, 16, 16, 16);

  problem.a_dtype     = origami::data_type_t::Float;
  problem.b_dtype     = origami::data_type_t::Float;
  problem.mi_dtype    = origami::data_type_t::XFloat32;
  problem.a_transpose = origami::transpose_t::N;
  problem.b_transpose = origami::transpose_t::T;

  auto params = db.lookup(problem, hardware, config);

  // Should have optimization for memory-bound TF32 (arith < 1000)
  REQUIRE(params.weight_tile_total == 0.6);
}

TEST_CASE("Heuristics: TF32 emulation - compute bound", "[heuristics]") {
  auto& db = origami::heuristics_database_t::get_instance();

  auto hardware = make_hardware(950);
  // Large problem: arith intensity = (3*2*2048*2048*2048) / ((3 * 2048*2048) * 4) = 2048 > 1000
  auto problem = make_problem(2048, 2048, 2048);
  auto config  = make_config(256, 256, 32, 16, 16, 16);

  problem.a_dtype     = origami::data_type_t::Float;
  problem.b_dtype     = origami::data_type_t::Float;
  problem.mi_dtype    = origami::data_type_t::XFloat32;
  problem.a_transpose = origami::transpose_t::N;
  problem.b_transpose = origami::transpose_t::T;

  auto params = db.lookup(problem, hardware, config);

  // Should have stronger optimization for compute-bound TF32 (arith >= 1000)
  REQUIRE(params.weight_tile_total == 0.4);
}

TEST_CASE("Heuristics: Helper functions - make_kernel_variant_key", "[heuristics]") {
  auto key = origami::make_hand_optimized_kernel_key(origami::hardware_t::architecture_t::gfx950,
                                                     origami::data_type_t::BFloat16,
                                                     origami::transpose_t::N,
                                                     origami::transpose_t::T,
                                                     256,
                                                     256,
                                                     64);

  REQUIRE(key.arch.has_value());
  REQUIRE(key.arch.value() == origami::hardware_t::architecture_t::gfx950);
  REQUIRE(key.mi_dtype.has_value());
  REQUIRE(key.mi_dtype.value() == origami::data_type_t::BFloat16);
  REQUIRE(key.a_transpose.has_value());
  REQUIRE(key.a_transpose.value() == origami::transpose_t::N);
  REQUIRE(key.b_transpose.has_value());
  REQUIRE(key.b_transpose.value() == origami::transpose_t::T);
  REQUIRE(key.mt_m.has_value());
  REQUIRE(key.mt_m.value() == 256);
  REQUIRE(key.mt_n.has_value());
  REQUIRE(key.mt_n.value() == 256);
  REQUIRE(key.mt_k.has_value());
  REQUIRE(key.mt_k.value() == 64);
  REQUIRE(key.hand_optimized_main_loop.has_value());
  REQUIRE(key.hand_optimized_main_loop.value() == true);
}

TEST_CASE("Heuristics: Helper functions - make_tile_key", "[heuristics]") {
  auto key = origami::make_tile_key(128, 128, 32);

  REQUIRE(key.mt_m.has_value());
  REQUIRE(key.mt_m.value() == 128);
  REQUIRE(key.mt_n.has_value());
  REQUIRE(key.mt_n.value() == 128);
  REQUIRE(key.mt_k.has_value());
  REQUIRE(key.mt_k.value() == 32);
  REQUIRE(!key.a_transpose.has_value());
  REQUIRE(!key.b_transpose.has_value());
}

TEST_CASE("Heuristics: Helper functions - make_arch_dtype_key", "[heuristics]") {
  auto key = origami::make_arch_dtype_key(origami::hardware_t::architecture_t::gfx950,
                                          origami::data_type_t::XFloat32);

  REQUIRE(key.arch.has_value());
  REQUIRE(key.arch.value() == origami::hardware_t::architecture_t::gfx950);
  REQUIRE(key.mi_dtype.has_value());
  REQUIRE(key.mi_dtype.value() == origami::data_type_t::XFloat32);
  REQUIRE(!key.a_transpose.has_value());
  REQUIRE(!key.mt_m.has_value());
}

TEST_CASE("Heuristics: get_heuristic_params integration", "[heuristics]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(1024, 1024, 1024);
  auto config   = make_config(256, 256, 64, 16, 16, 16);

  problem.a_dtype                 = origami::data_type_t::BFloat16;
  problem.b_dtype                 = origami::data_type_t::BFloat16;
  problem.mi_dtype                = origami::data_type_t::BFloat16;
  problem.a_transpose             = origami::transpose_t::N;
  problem.b_transpose             = origami::transpose_t::T;
  config.hand_optimized_main_loop = true;

  // Test the main entry point function
  auto params = origami::get_heuristic_params(problem, hardware, config);

  REQUIRE(params.main_loop_efficiency == Approx(100.0 / 115.0).epsilon(1e-6));
}

TEST_CASE("Heuristics: Database add_entry and lookup", "[heuristics]") {
  auto& db = origami::heuristics_database_t::get_instance();

  // Create a very specific custom heuristic entry that won't conflict
  origami::heuristic_key_t key;
  key.arch     = origami::hardware_t::architecture_t::gfx942;
  key.mi_dtype = origami::data_type_t::Int8;  // Unusual dtype
  key.mt_m     = 777;                         // Unique tile size

  origami::heuristic_params_t params;
  params.weight_tile_total = 7.77;  // Unique value

  db.add_entry(key, params);

  // Try to lookup this entry
  auto hardware    = make_hardware(942);
  auto problem     = make_problem(1024, 1024, 1024);
  auto config      = make_config(777, 128, 64, 16, 16, 16);
  problem.mi_dtype = origami::data_type_t::Int8;

  auto result = db.lookup(problem, hardware, config);

  // Should find our custom entry
  REQUIRE(result.weight_tile_total == 7.77);
}

TEST_CASE("Heuristics: Hierarchical lookup (most specific wins)", "[heuristics]") {
  auto& db = origami::heuristics_database_t::get_instance();

  // Add a general rule
  origami::heuristic_key_t general_key;
  general_key.arch     = origami::hardware_t::architecture_t::gfx942;
  general_key.mi_dtype = origami::data_type_t::Float;
  general_key.mt_n     = 144;  // Unique tile width so the entry can't leak into other tests

  origami::heuristic_params_t general_params;
  general_params.weight_tile_total = 3.33;

  db.add_entry(general_key, general_params);

  // Add a more specific rule
  origami::heuristic_key_t specific_key;
  specific_key.arch     = origami::hardware_t::architecture_t::gfx942;
  specific_key.mi_dtype = origami::data_type_t::Float;
  specific_key.mt_n     = 144;
  specific_key.mt_m     = 555;  // Unique value

  origami::heuristic_params_t specific_params;
  specific_params.weight_tile_total = 5.55;  // More specific value

  db.add_entry(specific_key, specific_params);

  // Lookup with matching specific case
  auto hardware    = make_hardware(942);
  auto problem     = make_problem(1024, 1024, 1024);
  auto config      = make_config(555, 144, 64, 16, 16, 16);
  problem.mi_dtype = origami::data_type_t::Float;

  auto result = db.lookup(problem, hardware, config);

  // Should use more specific rule
  REQUIRE(result.weight_tile_total == 5.55);
}

TEST_CASE("GEMM: compute_parallel_reduction_latency", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - returns zero when splitting_factor <= 1") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx(problem, hardware, config);
      ctx.splitting_factor    = 1;
      ctx.reduction_strategy  = origami::reduction_t::parallel;

      auto latency = origami::gemm::compute_parallel_reduction_latency(problem, hardware, config, ctx);
      REQUIRE(latency == 0.0);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - returns zero for non-parallel reduction") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx(problem, hardware, config);
      ctx.splitting_factor    = 4;
      ctx.reduction_strategy  = origami::reduction_t::none;

      auto latency = origami::gemm::compute_parallel_reduction_latency(problem, hardware, config, ctx);
      REQUIRE(latency == 0.0);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - positive latency for parallel split") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 8192);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx(problem, hardware, config);
      ctx.splitting_factor    = 4;
      ctx.reduction_strategy  = origami::reduction_t::parallel;

      auto latency = origami::gemm::compute_parallel_reduction_latency(problem, hardware, config, ctx);
      REQUIRE(latency > 0.0);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - higher split factor increases latency") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 8192);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx_lo(problem, hardware, config);
      ctx_lo.splitting_factor    = 2;
      ctx_lo.reduction_strategy  = origami::reduction_t::parallel;

      origami::gemm::context_t ctx_hi(problem, hardware, config);
      ctx_hi.splitting_factor    = 8;
      ctx_hi.reduction_strategy  = origami::reduction_t::parallel;

      auto lat_lo = origami::gemm::compute_parallel_reduction_latency(problem, hardware, config, ctx_lo);
      auto lat_hi = origami::gemm::compute_parallel_reduction_latency(problem, hardware, config, ctx_hi);
      REQUIRE(lat_hi > lat_lo);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - larger output increases latency") {
      auto hardware      = make_hardware(gpu_arch);
      auto problem_small = make_problem(1024, 1024, 8192);
      auto problem_large = make_problem(8192, 8192, 8192);
      auto config        = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx_small(problem_small, hardware, config);
      ctx_small.splitting_factor    = 4;
      ctx_small.reduction_strategy  = origami::reduction_t::parallel;

      origami::gemm::context_t ctx_large(problem_large, hardware, config);
      ctx_large.splitting_factor    = 4;
      ctx_large.reduction_strategy  = origami::reduction_t::parallel;

      auto lat_small = origami::gemm::compute_parallel_reduction_latency(
          problem_small, hardware, config, ctx_small);
      auto lat_large = origami::gemm::compute_parallel_reduction_latency(
          problem_large, hardware, config, ctx_large);
      REQUIRE(lat_large > lat_small);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - batched problem scales latency") {
      auto hardware = make_hardware(gpu_arch);
      auto problem1 = make_problem(2048, 2048, 4096, origami::transpose_t::T, origami::transpose_t::N, 1);
      auto problem4 = make_problem(2048, 2048, 4096, origami::transpose_t::T, origami::transpose_t::N, 4);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx1(problem1, hardware, config);
      ctx1.splitting_factor    = 4;
      ctx1.reduction_strategy  = origami::reduction_t::parallel;

      origami::gemm::context_t ctx4(problem4, hardware, config);
      ctx4.splitting_factor    = 4;
      ctx4.reduction_strategy  = origami::reduction_t::parallel;

      auto lat1 = origami::gemm::compute_parallel_reduction_latency(problem1, hardware, config, ctx1);
      auto lat4 = origami::gemm::compute_parallel_reduction_latency(problem4, hardware, config, ctx4);
      REQUIRE(lat4 > lat1);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - positive when splitting") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(64, 64, 4096);
      auto config   = make_config(64, 64, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx(problem, hardware, config);
      ctx.splitting_factor    = 2;
      ctx.reduction_strategy  = origami::reduction_t::parallel;

      auto latency = origami::gemm::compute_parallel_reduction_latency(problem, hardware, config, ctx);
      REQUIRE(latency > 0.0);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - tiny output still pays the second launch") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(32, 1, 2048);
      auto config   = make_config(32, 32, 32, 16, 16, 16, false, 1);

      origami::gemm::context_t ctx(problem, hardware, config);
      ctx.splitting_factor    = 8;
      ctx.reduction_strategy  = origami::reduction_t::parallel;

      auto latency = origami::gemm::compute_parallel_reduction_latency(problem, hardware, config, ctx);
      REQUIRE(latency >= origami::heuristic_defaults_t::POSTGSU_KERNEL_LAUNCH_OVERHEAD);
    }
  }
}

TEST_CASE("GEMM: compute_epilogue_latency", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch << " - positive for aligned interior tiles") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx(problem, hardware, config);
      auto latency = origami::gemm::compute_epilogue_latency(problem, hardware, config, ctx);
      REQUIRE(latency > 0.0);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - edge tiles produce a valid epilogue cost") {
      auto hardware = make_hardware(gpu_arch);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      auto problem_aligned = make_problem(4096, 4096, 1024);
      origami::gemm::context_t ctx_aligned(problem_aligned, hardware, config);
      auto lat_aligned =
          origami::gemm::compute_epilogue_latency(problem_aligned, hardware, config, ctx_aligned);

      auto problem_edge = make_problem(4097, 4097, 1024);
      origami::gemm::context_t ctx_edge(problem_edge, hardware, config);
      auto lat_edge = origami::gemm::compute_epilogue_latency(problem_edge, hardware, config, ctx_edge);

      // Ported model: the +1 remainder produces cheap partial edge tiles, so the
      // edge problem's modeled epilogue cost is no higher than the aligned one.
      REQUIRE(lat_edge > 0.0);
      REQUIRE(lat_edge <= lat_aligned);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - larger tiles have higher epilogue cost") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);

      auto config_small = make_config(64, 64, 64, 32, 32, 8, false, 1);
      auto config_large = make_config(256, 256, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx_small(problem, hardware, config_small);
      origami::gemm::context_t ctx_large(problem, hardware, config_large);

      auto lat_small = origami::gemm::compute_epilogue_latency(problem, hardware, config_small, ctx_small);
      auto lat_large = origami::gemm::compute_epilogue_latency(problem, hardware, config_large, ctx_large);
      REQUIRE(lat_large > lat_small);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - serial split-K adds reduction cost") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 8192);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx_nosplit(problem, hardware, config);
      ctx_nosplit.splitting_factor   = 1;
      ctx_nosplit.reduction_strategy = origami::reduction_t::none;

      origami::gemm::context_t ctx_spinlock(problem, hardware, config);
      ctx_spinlock.splitting_factor   = 4;
      ctx_spinlock.reduction_strategy = origami::reduction_t::spinlock;

      auto lat_nosplit  = origami::gemm::compute_epilogue_latency(problem, hardware, config, ctx_nosplit);
      auto lat_spinlock = origami::gemm::compute_epilogue_latency(problem, hardware, config, ctx_spinlock);
      REQUIRE(lat_spinlock > lat_nosplit);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - parallel reduction skips in-kernel reduce") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 8192);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx_spinlock(problem, hardware, config);
      ctx_spinlock.splitting_factor   = 4;
      ctx_spinlock.reduction_strategy = origami::reduction_t::spinlock;

      origami::gemm::context_t ctx_parallel(problem, hardware, config);
      ctx_parallel.splitting_factor   = 4;
      ctx_parallel.reduction_strategy = origami::reduction_t::parallel;

      auto lat_spinlock = origami::gemm::compute_epilogue_latency(problem, hardware, config, ctx_spinlock);
      auto lat_parallel = origami::gemm::compute_epilogue_latency(problem, hardware, config, ctx_parallel);
      REQUIRE(lat_spinlock > lat_parallel);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - returns zero when d_bytes is zero") {
      auto hardware = make_hardware(gpu_arch);
      auto problem  = make_problem(4096, 4096, 1024);
      auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1);

      origami::gemm::context_t ctx(problem, hardware, config);
      ctx.d_bytes = 0;

      auto latency = origami::gemm::compute_epilogue_latency(problem, hardware, config, ctx);
      REQUIRE(latency == 0.0);
    }
  }
}

namespace {

// 22x22 = 484 tiles of 128x128, over MIN_TILES_FOR_DYNAMIC (360), so the
// tile-count gate in select_hybrid_mode() lets the other gates decide.
inline origami::problem_t make_problem_above_dynamic_tile_gate() {
  return make_problem(/*m=*/128 * 22, /*n=*/128 * 22, /*k=*/4096);
}

}  // namespace

TEST_CASE("GEMM: context_t::tile_schedule records the StreamK sub-path", "[gemm][hybrid]") {
  // gfx950 with a cotenant holding CUs away, a grid above the tile gate and low
  // occupancy is the case the SK4 work-queue path exists for.
  auto hardware = make_hardware(950);
  auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1, /*occupancy=*/1);

  SECTION("cotenant present on gfx950 selects the dynamic work queue") {
    auto problem     = make_problem_above_dynamic_tile_gate();
    problem.num_cus  = hardware.N_CU / 2;
    origami::gemm::context_t ctx(problem, hardware, config);
    REQUIRE(ctx.tile_schedule == origami::hybrid_mode_t::dynamic);
  }

  SECTION("no CU budget means no cotenant to rebalance against, so static") {
    auto problem    = make_problem_above_dynamic_tile_gate();
    problem.num_cus = 0;
    origami::gemm::context_t ctx(problem, hardware, config);
    REQUIRE(ctx.tile_schedule == origami::hybrid_mode_t::static_);
  }

  SECTION("no CU budget with unknown contention judges every CU") {
    // 24x24 = 576 tiles over 256 CUs clears the tiles-per-CU floor.
    auto problem               = make_problem(128 * 24, 128 * 24, 4096);
    problem.num_cus            = 0;
    problem.contention_unknown = true;
    origami::gemm::context_t ctx(problem, hardware, config);
    REQUIRE(ctx.tile_schedule == origami::hybrid_mode_t::dynamic);
  }

  SECTION("grid at or below the tile gate stays static even with a cotenant") {
    auto problem    = make_problem(128, 128, 4096);
    problem.num_cus = hardware.N_CU / 2;
    origami::gemm::context_t ctx(problem, hardware, config);
    REQUIRE(ctx.tile_schedule == origami::hybrid_mode_t::static_);
  }

  SECTION("grid selection is a separate axis and does not move the sub-path") {
    // select_hybrid_mode() never reads config.grid_selection, and hipBLASLt
    // settles the sub-path before grid sizing consumes it: in
    // ContractionSolution the streamK5EffectiveDynamic() result is computed
    // first, and skDynamicGrid (which is cast straight to grid_selection_t) is
    // only honoured on the static branch. A data-parallel grid therefore has to
    // leave the answer alone.
    auto problem    = make_problem_above_dynamic_tile_gate();
    problem.num_cus = hardware.N_CU / 2;
    origami::gemm::context_t ctx_k_split(problem, hardware, config);

    auto dp_config           = config;
    dp_config.grid_selection = origami::grid_selection_t::data_parallel;
    origami::gemm::context_t ctx_dp(problem, hardware, dp_config);

    REQUIRE(ctx_dp.tile_schedule == ctx_k_split.tile_schedule);
    // Pinned so the comparison above cannot pass by both sides degrading.
    REQUIRE(ctx_dp.tile_schedule == origami::hybrid_mode_t::dynamic);
  }

  SECTION("agrees with select_hybrid_mode fed problem.num_cus as sm_count_target") {
    // Pins the source of truth: hipBLASLt's streamK5EffectiveDynamic() passes
    // smCountTarget() both as problem.num_cus and as sm_count_target, so the
    // context must not diverge from the heuristic it delegates to.
    for (size_t num_cus : {size_t{0}, hardware.N_CU / 4, hardware.N_CU / 2, hardware.N_CU}) {
      DYNAMIC_SECTION("num_cus=" << num_cus) {
        auto problem               = make_problem(128 * 24, 128 * 24, 4096);
        problem.num_cus            = num_cus;
        problem.contention_unknown = (num_cus == 0);
        origami::gemm::context_t ctx(problem, hardware, config);
        REQUIRE(ctx.tile_schedule
                == origami::streamk::select_hybrid_mode(problem, hardware, config, num_cus));
      }
    }
  }
}

TEST_CASE("GEMM: dynamic StreamK residency follows the kernel occupancy", "[gemm][hybrid]") {
  // hipBLASLt launches the dynamic work queue as min(tiles, CUs x occupancy), so a
  // CU holds as many WGs as the occupancy allows.  With one-wave WGs every resident
  // WG busies another SIMD, so the residency shows in the tile latency.
  auto hardware = make_hardware(950);
  auto config   = make_config(128, 128, 64, 32, 32, 8, false, 1, /*occupancy=*/3);
  config.tensile().wave_group_m = 1;
  config.tensile().wave_group_n = 1;
  auto problem    = make_problem_above_dynamic_tile_gate();
  problem.num_cus = 32;

  origami::gemm::context_t ctx(problem, hardware, config);
  REQUIRE(ctx.tile_schedule == origami::hybrid_mode_t::dynamic);
  REQUIRE(ctx.active_cus == ctx.n_cu);

  // A static grid that leaves `per_cu` WGs on every active CU.
  auto static_latency = [&](size_t per_cu) {
    auto ctx_static          = ctx;
    ctx_static.tile_schedule = origami::hybrid_mode_t::static_;
    ctx_static.num_wgs       = ctx.n_cu * per_cu;
    return origami::gemm::compute_tile_latency(problem, hardware, config, ctx_static);
  };
  const double dynamic_latency = origami::gemm::compute_tile_latency(problem, hardware, config, ctx);
  REQUIRE(dynamic_latency == static_latency(3));
  REQUIRE(dynamic_latency != static_latency(2));
}

TEST_CASE("GEMM: context_t::tile_schedule reports static on untuned architectures",
          "[gemm][hybrid]") {
  // select_hybrid_mode() is only fit on gfx950 and answers static_ elsewhere,
  // which is what those kernels really launch: streamK5EffectiveDynamic() feeds
  // that same return value straight into its effective-dynamic decision. The
  // context reports it verbatim rather than downgrading it to none, so that when
  // another architecture is tuned the real answer flows through unchanged.
  for (int gpu_arch : {942, 1250}) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hardware   = make_hardware(gpu_arch);
      auto config     = make_config(128, 128, 64, 32, 32, 8, false, 1, /*occupancy=*/1);
      auto problem    = make_problem_above_dynamic_tile_gate();
      problem.num_cus = hardware.N_CU / 2;

      origami::gemm::context_t ctx(problem, hardware, config);
      REQUIRE(ctx.tile_schedule == origami::hybrid_mode_t::static_);
      REQUIRE(ctx.tile_schedule
              == origami::streamk::select_hybrid_mode(
                     problem, hardware, config, problem.num_cus));
    }
  }
}

TEST_CASE("GEMM: context_t::tile_schedule is none only before construction", "[gemm][hybrid]") {
  // A constructed context always carries the heuristic's answer, so none is left
  // to mean "no problem examined yet".
  origami::gemm::context_t ctx;
  REQUIRE(ctx.tile_schedule == origami::hybrid_mode_t::none);
}

// Skinny TN shapes hit the non-temporal short circuit. The filter may reject a
// temporal kernel only when the caller says a non-temporal variant exists.
// Square problems, and K that misses the 128B line, never use non-temporal.
TEST_CASE("GEMM: non-temporal shortcut honors variant availability", "[gemm][cache-hints]") {
  const double rejected = std::numeric_limits<double>::max();

  for (int gpu_arch : test_architectures) {
    // These admission rules were fit on CDNA glc/slc/nt loads; see the TemporalHint case below.
    if (make_hardware(gpu_arch).is_cdna5()) continue;
    DYNAMIC_SECTION("gfx" << gpu_arch << " - operand B") {
      auto hardware = make_hardware(gpu_arch);
      // M <= 2*MT_M, B is not transposed, and N/M > 5, so B must be non-temporal.
      auto problem =
          make_problem(256, 8192, 4096, origami::transpose_t::T, origami::transpose_t::N);
      auto temporal    = make_config(128, 256, 64, 16, 16, 16, false, 1, 1, 0, 0);
      auto nontemporal = make_config(128, 256, 64, 16, 16, 16, false, 1, 1, 0, 4);

      temporal.non_temporal_b_available = true;
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, temporal) == rejected);
      temporal.non_temporal_b_available = false;
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, temporal) < rejected);
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, nontemporal) < rejected);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - operand A") {
      auto hardware = make_hardware(gpu_arch);
      // N <= 2*MT_N, A is transposed, and M/N > 5, so A must be non-temporal.
      auto problem =
          make_problem(8192, 256, 4096, origami::transpose_t::T, origami::transpose_t::N);
      auto temporal    = make_config(256, 128, 64, 16, 16, 16, false, 1, 1, 0, 0);
      auto nontemporal = make_config(256, 128, 64, 16, 16, 16, false, 1, 1, 4, 0);

      temporal.non_temporal_a_available = true;
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, temporal) == rejected);
      temporal.non_temporal_a_available = false;
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, temporal) < rejected);
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, nontemporal) < rejected);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - square problems never use non-temporal") {
      auto hardware = make_hardware(gpu_arch);
      // Neither skinny branch applies, so the "never use Non Temporal" arm runs.
      auto problem =
          make_problem(4096, 4096, 4096, origami::transpose_t::T, origami::transpose_t::N);
      auto temporal    = make_config(128, 128, 64, 16, 16, 16, false, 1, 1, 0, 0);
      auto nontemporal = make_config(128, 128, 64, 16, 16, 16, false, 1, 1, 0, 4);

      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, nontemporal) == rejected);
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, temporal) < rejected);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - misaligned K rejects non-temporal") {
      auto hardware = make_hardware(gpu_arch);
      // K * 16 bits is not a multiple of the 128B line, so the trailing
      // else-if rejects any non-temporal hint. A cached read still runs.
      auto problem = make_problem(256, 8192, 12, origami::transpose_t::T, origami::transpose_t::N);
      auto temporal    = make_config(128, 256, 64, 16, 16, 16, false, 1, 1, 0, 0);
      auto nontemporal = make_config(128, 256, 64, 16, 16, 16, false, 1, 1, 0, 4);

      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, nontemporal) == rejected);
      REQUIRE(origami::gemm::compute_total_latency(problem, hardware, temporal) < rejected);
    }
  }
}

TEST_CASE("GEMM: hybrid_mode_to_string", "[gemm][hybrid]") {
  REQUIRE(origami::hybrid_mode_to_string(origami::hybrid_mode_t::static_) == "static");
  REQUIRE(origami::hybrid_mode_to_string(origami::hybrid_mode_t::dynamic) == "dynamic");
  REQUIRE(origami::hybrid_mode_to_string(origami::hybrid_mode_t::none) == "none");
}

// Verify skinny-M TN and skinny-N NT predicted latencies are finite and not
// wildly inflated relative to equivalent NN shapes after the L1 headroom fix.
//
// Shape selection rationale (to satisfy the short-circuit guard):
//   TN skinny-M: M=256 (grid_m=2), N=8192 (grid_n=32) → skinny_m fires.
//     Short-circuit sees M<=MT_M*2 && !b_trans && N/M>5 → forces hints_b=4
//     for both TN and NN, so both configs use hints_b=4.
//   NT skinny-N: M=8192 (grid_m=32), N=256 (grid_n=2) → skinny_n fires.
//     No NT condition fires for NT layout → hints_a=hints_b=0 for both.
TEST_CASE("GEMM: skinny TN/NT L1 headroom fix", "[gemm]") {
  for (int gpu_arch : test_architectures) {
    DYNAMIC_SECTION("gfx" << gpu_arch) {
      auto hw = make_hardware(gpu_arch);

      // skinny-M TN vs NN: both use hints_b=4 (short-circuit requirement).
      auto prob_tn = make_problem(256, 8192, 4096, origami::transpose_t::T, origami::transpose_t::N);
      auto prob_nn = make_problem(256, 8192, 4096, origami::transpose_t::N, origami::transpose_t::N);
      // make_config: mt_m, mt_n, mt_k, mi_m, mi_n, mi_k, hand_opt, wgm, occ, hints_a, hints_b
      auto cfg_skinny_m = make_config(128, 256, 64, 16, 16, 16, false, 1, 1, 0, /*hints_b=*/4);

      double lat_tn = origami::gemm::compute_total_latency(prob_tn, hw, cfg_skinny_m);
      double lat_nn = origami::gemm::compute_total_latency(prob_nn, hw, cfg_skinny_m);

      INFO("TN lat=" << lat_tn << "  NN lat=" << lat_nn << "  ratio=" << lat_tn / lat_nn);
      REQUIRE(lat_tn < std::numeric_limits<double>::max());
      REQUIRE(lat_nn < std::numeric_limits<double>::max());
      REQUIRE(lat_tn / lat_nn < 2.0);

      // skinny-N NT vs NN: hints=0 for both (no NT short-circuit fires for NT layout).
      auto prob_nt   = make_problem(8192, 256, 4096, origami::transpose_t::N, origami::transpose_t::T);
      auto prob_nn_n = make_problem(8192, 256, 4096, origami::transpose_t::N, origami::transpose_t::N);
      auto cfg_skinny_n = make_config(256, 128, 64, 16, 16, 16, false, 1, 1, 0, 0);

      double lat_nt   = origami::gemm::compute_total_latency(prob_nt, hw, cfg_skinny_n);
      double lat_nn_n = origami::gemm::compute_total_latency(prob_nn_n, hw, cfg_skinny_n);

      INFO("NT lat=" << lat_nt << "  NN lat=" << lat_nn_n << "  ratio=" << lat_nt / lat_nn_n);
      REQUIRE(lat_nt < std::numeric_limits<double>::max());
      REQUIRE(lat_nn_n < std::numeric_limits<double>::max());
      REQUIRE(lat_nt / lat_nn_n < 2.0);
    }
  }
}

// PrefetchGlobalRead directional truth: PGR2 double-buffers the global->LDS
// prefetch, overlapping the next K-tile's loads behind the current tile's
// MFMA.  Physically that pays off only once the main loop is deep enough to
// amortize the fill/drain; on a single-iter (or k_iters <= pgr) loop the extra
// buffer is pure overhead.  Grid pinned to data-parallel (stream_k=0) so the
// delta is a pure K-loop effect, not a StreamK grid change.
TEST_CASE("GEMM: PrefetchGlobalRead PGR2 vs PGR1 latency ordering", "[gemm][pgr]") {
  for (int gpu_arch : test_architectures) {
    auto hw = make_hardware(gpu_arch);
    // make_config(..., wgm, occ, hints_a, hints_b, stream_k); stream_k=0 -> data-parallel.
    auto cfg = make_config(128, 128, 64, 16, 16, 16, false, 1, 1, 0, 0, 0);

    // Latency of `cfg` with prefetch_global_read forced to `pgr`, everything
    // else held constant -- the pure PGR delta for this (size, config).
    auto latency_with_pgr = [&](origami::problem_t p, int pgr) {
      auto c                           = cfg;
      c.tensile().prefetch_global_read = pgr;
      return origami::gemm::compute_total_latency(p, hw, c);
    };

    DYNAMIC_SECTION("gfx" << gpu_arch << " - deep K (128 iters): PGR2 wins") {
      auto p = make_problem(4096, 4096, 8192);
      double l1 = latency_with_pgr(p, 1);
      double l2 = latency_with_pgr(p, 2);
      INFO("PGR1=" << l1 << "  PGR2=" << l2);
      REQUIRE(l2 < l1);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - single K iter: PGR2 not better") {
      auto p = make_problem(4096, 4096, 64);
      double l1 = latency_with_pgr(p, 1);
      double l2 = latency_with_pgr(p, 2);
      INFO("PGR1=" << l1 << "  PGR2=" << l2);
      REQUIRE(l1 <= l2);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - k_iters <= pgr (2 iters): PGR2 not better") {
      auto p = make_problem(4096, 4096, 128);
      double l1 = latency_with_pgr(p, 1);
      double l2 = latency_with_pgr(p, 2);
      INFO("PGR1=" << l1 << "  PGR2=" << l2);
      REQUIRE(l1 <= l2);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - mid K (16 iters): PGR2 amortized") {
      auto p = make_problem(4096, 4096, 1024);
      double l1 = latency_with_pgr(p, 1);
      double l2 = latency_with_pgr(p, 2);
      INFO("PGR1=" << l1 << "  PGR2=" << l2);
      REQUIRE(l2 <= l1);
    }
  }
}

// Single K iteration (k_iters == 1, no tail): PGR>1 has no next tile to
// prefetch, so its double-buffer is pure overhead (extra registers + an
// unamortized fill/drain).  PGR1 must strictly win.  The model expresses this
// via L_pgr_stall, which charges PGR2 an unamortized fill that PGR1 skips.
TEST_CASE("GEMM: PGR1 wins for single-K-iter tiles", "[gemm][pgr]") {
  for (int gpu_arch : test_architectures) {
    auto hw = make_hardware(gpu_arch);

    // K == MT_K => exactly one full K-iter and no tail.  stream_k=0 isolates
    // the PGR delta on a data-parallel grid.
    auto require_pgr1_wins = [&](size_t mt_k, origami::transpose_t ta, origami::transpose_t tb) {
      auto c = make_config(128, 128, mt_k, 16, 16, 16, false, 1, 1, 0, 0, 0);
      auto p = make_problem(4096, 4096, mt_k, ta, tb);
      auto lat = [&](int pgr) {
        c.tensile().prefetch_global_read = pgr;
        return origami::gemm::compute_total_latency(p, hw, c);
      };
      double l1 = lat(1), l2 = lat(2);
      INFO("MT_K=" << mt_k << "  PGR1=" << l1 << "  PGR2=" << l2);
      REQUIRE(l1 < l2);
    };

    DYNAMIC_SECTION("gfx" << gpu_arch << " - single-iter PGR1 strictly wins") {
      using T = origami::transpose_t;
      require_pgr1_wins(32,  T::T, T::N);   // TN, shallow DepthU
      require_pgr1_wins(64,  T::T, T::N);   // TN
      require_pgr1_wins(128, T::T, T::N);   // TN, deep DepthU
      require_pgr1_wins(64,  T::N, T::T);   // NT
      require_pgr1_wins(64,  T::N, T::N);   // NN
    }
  }
}

TEST_CASE("GEMM: one LDS buffer exposes the next tile's writes once they outlast a K-step",
          "[gemm][lds]") {
  // bf16 MT128x128, MI16x16x32 on 2x2 waves: a K-step is 16 MFMAs of 16 cycles, and writing the
  // next tile takes 256 cycles at DepthU 64 and 512 at DepthU 128.
  auto latency = [](size_t depth_u, bool one_buffer) {
    auto hw                    = make_hardware(950);
    auto c                     = make_config(128, 128, depth_u, 16, 16, 32, false, 1, 1, 0, 0, 0);
    c.tensile().one_lds_buffer = one_buffer;
    return origami::gemm::compute_total_latency(make_problem(128, 8192, 8192), hw, c);
  };

  SECTION("writes that fit in the last K-step cost nothing") {
    REQUIRE(latency(64, true) == latency(64, false));
  }

  SECTION("writes that outlast it are exposed") {
    REQUIRE(latency(128, true) > latency(128, false));
  }
}

TEST_CASE("GEMM: W4A16 single LDS buffer writes are filled by another workgroup on the WGP",
          "[gemm][lds][w4a16][gfx1151]") {
  // Measured (gfx1151, mask 2, K sweep at 16384x3072): single-buffer kernels at two workgroups per
  // WGP ran as fast per K-iteration, relative to the model, as the double-buffered ones.
  const auto gfx1151 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1151, 40, 65536, 786432, 2 << 20, 2'100'000);
  auto latency = [&](int occupancy, bool one_buffer) {
    auto p    = make_problem(16384, 3072, 5376);
    p.a_dtype = origami::data_type_t::Int4;
    auto c    = make_config(96, 256, 64, 16, 16, 16, false, 1, occupancy, 0, 0, 0);
    c.tensile().one_lds_buffer = one_buffer;
    c.tensile().wave_group_n   = 4;  // the library's 2x4 waves
    return origami::gemm::compute_total_latency(p, gfx1151, c);
  };
  // Two per WGP (one per CU): no charge.
  CHECK(latency(2, true) == latency(2, false));
  // Alone on its WGP: charged.
  CHECK(latency(1, true) > latency(1, false));
}

TEST_CASE("GEMM: SourceSwap changes only epilogue store traffic", "[gemm][sourceswap]") {
  for (int gpu_arch : test_architectures) {
    auto hw             = make_hardware(gpu_arch);
    auto hw_issue_bound = make_hardware(gpu_arch);
    hw_issue_bound.mem3_perf_ratio *= 1.0e9;

    auto epi_with_swap =
        [&](const origami::hardware_t& h, origami::problem_t p, origami::config_t c, bool swap) {
          c.tensile().source_swap = swap;
          origami::gemm::context_t ctx(p, h, c);
          return origami::gemm::compute_epilogue_latency(p, h, c, ctx);
        };

    // gfx1250's measured store curve charges a fixed time per store instruction, which an
    // inflated mem3 does not remove, so the issue-bound comparison only holds elsewhere.
    if (!hw.is_cdna5())
    DYNAMIC_SECTION("gfx" << gpu_arch << " - same store issue with and without SourceSwap") {
      for (size_t svw : {1, 4, 8}) {
        auto c   = make_config(128, 128, 64, 16, 16, 16, false, 1, 1, 0, 0, 0);
        c.gwvw_d = svw;
        for (auto p : {make_problem(4096, 4096, 1024), make_problem(4100, 4090, 1024)}) {
          INFO("svw=" << svw << " M=" << p.size.m << " N=" << p.size.n);
          REQUIRE(epi_with_swap(hw_issue_bound, p, c, false) ==
                  Approx(epi_with_swap(hw_issue_bound, p, c, true)).epsilon(1e-3));
        }
      }
    }

    // gfx1250's store curve was measured for M-contiguous lane stores only.
    if (!hw.is_cdna5())
    DYNAMIC_SECTION("gfx" << gpu_arch << " - scattered non-SourceSwap stores cost more traffic") {
      auto c   = make_config(128, 128, 64, 16, 16, 16, false, 1, 1, 0, 0, 0);
      c.gwvw_d = 4;
      auto p   = make_problem(4096, 4096, 1024);
      REQUIRE(epi_with_swap(hw, p, c, false) > epi_with_swap(hw, p, c, true));
    }
  }
}

// With store bandwidth removed, the epilogue is store-issue-bound: a wider gwvw_d
// issues fewer stores until one buffer_store (16 B) is full, and only a store
// wider than that splits into several.
TEST_CASE("GEMM: epilogue store issue follows gwvw_d", "[gemm][sourceswap]") {
  for (int gpu_arch : test_architectures) {
    auto hw = make_hardware(gpu_arch);
    hw.mem3_perf_ratio *= 1.0e6;

    auto lat_epi = [&](origami::problem_t p, size_t svw) {
      // make_config: mt_m, mt_n, mt_k, mi_m, mi_n, mi_k, hand_opt, wgm, occ,
      //              hints_a, hints_b, stream_k
      auto c   = make_config(256, 256, 32, 16, 16, 16, false, 1, 2, 0, 0, 0);
      c.gwvw_d = svw;
      c.tensile().source_swap = true;
      origami::gemm::context_t ctx(p, hw, c);
      return origami::gemm::compute_epilogue_latency(p, hw, c, ctx);
    };

    DYNAMIC_SECTION("gfx" << gpu_arch << " - bf16: 8 elements fill one store") {
      auto p = make_problem(4096, 4096, 128);
      INFO("svw1=" << lat_epi(p, 1) << " svw2=" << lat_epi(p, 2) << " svw4=" << lat_epi(p, 4)
                   << " svw8=" << lat_epi(p, 8));
      REQUIRE(lat_epi(p, 2) < lat_epi(p, 1));
      REQUIRE(lat_epi(p, 4) < lat_epi(p, 2));
      REQUIRE(lat_epi(p, 8) < lat_epi(p, 4));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - f32: 8 elements split into two stores") {
      auto p = make_problem(4096, 4096, 128);
      set_problem_dtypes(p, origami::data_type_t::Float);
      INFO("svw4=" << lat_epi(p, 4) << " svw8=" << lat_epi(p, 8));
      // gfx1250 issues the split as 16 B stores at the measured per-instruction rate.
      if (hw.is_cdna5())
        REQUIRE(lat_epi(p, 8) == Approx(lat_epi(p, 4)));
      else
        REQUIRE(lat_epi(p, 8) > lat_epi(p, 4));
    }
  }
}

// Wave-group layout controls how many epilogue waves run per SIMD batch.
// simds_per_cu=4 for CDNA; wave_batches = ceil(wave_num / min(wave_num, 4)).
//
// Key invariants from the wave_batches fix (gemm.cpp:1778):
//   - Within one batch (waves <= 4): doubling waves halves epilogue (pure parallelism).
//   - Doubling into a new batch (e.g. 4→8): same batch count, same epilogue as the
//     un-doubled config because the extra waves fill the new batch at equal cost.
//   - Same wave count, different layout (1x3 vs 3x1): epilogue equal (wave_range
//     partitions MT_M/MT_N identically, only total count matters for batching).
TEST_CASE("GEMM: epilogue wave-group batch scheduling", "[gemm][wavebatch]") {
  for (int gpu_arch : test_architectures) {
    auto hw = make_hardware(gpu_arch);

    auto epi_wg = [&](int wg_m, int wg_n) {
      auto c = make_config(128, 128, 64, 16, 16, 16, false, 1, 1, 0, 0, 0);
      c.tensile().wave_group_m = wg_m;
      c.tensile().wave_group_n = wg_n;
      auto p = make_problem(4096, 4096, 1024);
      origami::gemm::context_t ctx(p, hw, c);
      return origami::gemm::compute_epilogue_latency(p, hw, c, ctx);
    };

    DYNAMIC_SECTION("gfx" << gpu_arch << " - doubling waves within one batch halves epilogue") {
      double e1 = epi_wg(1, 1);  // 1 wave,  batch=1
      double e2 = epi_wg(2, 1);  // 2 waves, batch=1
      double e4 = epi_wg(2, 2);  // 4 waves, batch=1
      INFO("1w=" << e1 << "  2w=" << e2 << "  4w=" << e4);
      REQUIRE(e2 < e1);
      REQUIRE(e4 < e2);
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - 4-wave and 8-wave equal (same batch count, double parallelism)") {
      // 8-wave: wave_batches=2, wave_issue_parallelism=4.
      // 4-wave: wave_batches=1, wave_issue_parallelism=4.
      // critical_path(8w) = max(2×max_wave_8w, total_8w/4)
      //                   = max(2×C/2,  8×(C/2)/4) = max(C, C) = C  (same as 4w).
      double e4 = epi_wg(2, 2);  // 4 waves
      double e8 = epi_wg(4, 2);  // 8 waves
      INFO("4w=" << e4 << "  8w=" << e8);
      if (hw.is_cdna5())
        REQUIRE(e8 < e4);  // gfx1250: a WGP's store rate grows with its waves (measured)
      else
        REQUIRE(std::abs(e4 - e8) / e4 < 0.01);  // within 1%
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - wave layout (1x4 vs 4x1 vs 2x2) does not affect epilogue cost") {
      double e_1x4 = epi_wg(1, 4);
      double e_4x1 = epi_wg(4, 1);
      double e_2x2 = epi_wg(2, 2);
      INFO("1x4=" << e_1x4 << "  4x1=" << e_4x1 << "  2x2=" << e_2x2);
      REQUIRE(std::abs(e_1x4 - e_4x1) / e_1x4 < 0.01);
      REQUIRE(std::abs(e_1x4 - e_2x2) / e_1x4 < 0.01);
    }
  }
}

// TensileLite reads an operand VectorWidth elements per lane only when its M/N
// axis is contiguous in LDS (lrvwTile); K-contiguous, LDS-transpose and
// DirectToVgpr operands must not depend on VectorWidth.
TEST_CASE("GEMM: local-read latency follows the TensileLite LDS layout", "[gemm][localread]") {
  using origami::transpose_t;
  using arch_t = origami::hardware_t::architecture_t;

  REQUIRE(origami::hardware_t::get_lds_read_bytes_per_clk(arch_t::gfx942) == 128);
  REQUIRE(origami::hardware_t::get_lds_read_bytes_per_clk(arch_t::gfx950) == 256);

  for (int gpu_arch : test_architectures) {
    auto hw  = make_hardware(gpu_arch);
    auto cfg = [](int vwa, int vwb) {
      auto c           = make_config(64, 64, 64);
      c.vector_width_a = vwa;
      c.vector_width_b = vwb;
      return c;
    };
    auto lr = [&](const origami::problem_t& p, const origami::config_t& c) {
      return origami::gemm::compute_local_read_latency(p, hw, c, false);
    };
    auto lr_floor = [&](const origami::problem_t& p, const origami::config_t& c) {
      return origami::gemm::compute_local_read_latency(p, hw, c, true);
    };
    const auto tn = make_problem(4096, 4096, 4096, transpose_t::T, transpose_t::N);
    const auto nn = make_problem(4096, 4096, 4096, transpose_t::N, transpose_t::N);
    const auto nt = make_problem(4096, 4096, 4096, transpose_t::N, transpose_t::T);

    DYNAMIC_SECTION("gfx" << gpu_arch << " - TN reads both operands along K") {
      REQUIRE(lr(tn, cfg(1, 1)) == Approx(lr(tn, cfg(8, 8))));
      REQUIRE(lr(tn, cfg(1, 1)) == Approx(lr_floor(tn, cfg(1, 1))));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - NN: only the M-contiguous A depends on VW") {
      REQUIRE(lr(nn, cfg(8, 1)) == Approx(lr(nn, cfg(8, 8))));
      // bf16 at VW=1 reads 2 B per lane, under one 4 B bank; VW=2 fills it.
      REQUIRE(lr(nn, cfg(1, 8)) > lr(nn, cfg(2, 8)));
      REQUIRE(lr(nn, cfg(2, 8)) == Approx(lr(nn, cfg(8, 8))));
      REQUIRE(lr(nn, cfg(8, 8)) == Approx(lr_floor(nn, cfg(1, 1))));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - NT: both operands depend on VW") {
      REQUIRE(lr(nt, cfg(1, 8)) > lr(nt, cfg(8, 8)));
      REQUIRE(lr(nt, cfg(8, 1)) > lr(nt, cfg(8, 8)));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - element size sets the VW that fills a bank") {
      auto nn_f32 = nn;
      set_problem_dtypes(nn_f32, origami::data_type_t::Float);
      REQUIRE(lr(nn_f32, cfg(1, 1)) == Approx(lr(nn_f32, cfg(4, 4))));

      auto nn_f8 = nn;
      set_problem_dtypes(nn_f8, origami::data_type_t::Float8);
      REQUIRE(lr(nn_f8, cfg(2, 8)) > lr(nn_f8, cfg(4, 8)));
      REQUIRE(lr(nn_f8, cfg(4, 8)) == Approx(lr(nn_f8, cfg(16, 8))));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - plumbed layout flags override the transpose default") {
      auto unroll_a = [&](int vwa) {
        auto c                         = cfg(vwa, 8);
        c.tensile().unroll_major_lds_a = 1;
        return c;
      };
      auto tile_a = [&](int vwa) {
        auto c                         = cfg(vwa, 8);
        c.tensile().unroll_major_lds_a = 0;
        return c;
      };
      auto ldstr_a = [&](int vwa) {
        auto c                           = cfg(vwa, 8);
        c.tensile().lds_transpose_read_a = true;
        return c;
      };
      auto dtv_a = [&](int vwa) {
        auto c                       = cfg(vwa, 8);
        c.tensile().direct_to_vgpr_a = true;
        return c;
      };
      REQUIRE(lr(nn, unroll_a(1)) == Approx(lr(nn, unroll_a(8))));
      REQUIRE(lr(tn, tile_a(1)) > lr(tn, tile_a(8)));
      REQUIRE(lr(nn, ldstr_a(1)) == Approx(lr(nn, cfg(8, 8))));
      REQUIRE(lr(nn, dtv_a(1)) == Approx(lr(nn, dtv_a(8))));
      REQUIRE(lr(nn, dtv_a(1)) < lr(nn, cfg(8, 8)));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - read time scales with MT_K") {
      auto c64  = cfg(1, 1);
      auto c128 = cfg(1, 1);
      c128.mt.k = 128;
      REQUIRE(lr(nn, c128) == Approx(2.0 * lr(nn, c64)));
    }
  }
}

// The LDS pipe feeds the MFMAs, so narrow reads may only cost tile latency when
// the LDS time outlasts both the MFMA work and the full-width floor.
TEST_CASE("GEMM: narrow local reads cost latency only when LDS-bound", "[gemm][localread]") {
  using origami::transpose_t;
  for (int gpu_arch : test_architectures) {
    auto hw = make_hardware(gpu_arch);
    // get_hardware_for_arch models four MFMA pipes per CDNA CU.
    hw.parallel_mi_cu = 4;
    const size_t mi_k = (gpu_arch == 942) ? 16 : 32;
    const auto nn     = make_problem(4096, 4096, 4096, transpose_t::N, transpose_t::N);
    const auto tn     = make_problem(4096, 4096, 4096, transpose_t::T, transpose_t::N);

    auto tile =
        [&](const origami::problem_t& p, size_t mt_m, size_t mt_n, int wg_m, int wg_n, int vwa) {
          auto c                   = make_config(mt_m, mt_n, 64, 16, 16, mi_k);
          c.vector_width_a         = vwa;
          c.vector_width_b         = 8;
          c.tensile().wave_group_m = wg_m;
          c.tensile().wave_group_n = wg_n;
          origami::gemm::context_t ctx(p, hw, c);
          return origami::gemm::compute_tile_latency(p, hw, c, ctx);
        };

    DYNAMIC_SECTION("gfx" << gpu_arch << " - TN tile latency ignores VW") {
      REQUIRE(tile(tn, 16, 64, 1, 4, 1) == tile(tn, 16, 64, 1, 4, 8));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - MFMA-bound NN tile ignores VW") {
      REQUIRE(tile(nn, 256, 256, 2, 2, 1) == tile(nn, 256, 256, 2, 2, 8));
    }

    DYNAMIC_SECTION("gfx" << gpu_arch << " - LDS-bound NN tile pays for VW=1") {
      // Four wave columns each re-read the 16-row A slice, so LDS outlasts the MFMAs.
      REQUIRE(tile(nn, 16, 64, 1, 4, 1) > tile(nn, 16, 64, 1, 4, 8));
    }
  }
}

// ---------------------------------------------------------------------------------------
// gfx1250 memory system: shared per-AID L2 domains, tensor-DMA operands, clusters,
// PrefetchGL2 and PrefetchLocalRead.
// ---------------------------------------------------------------------------------------
namespace {
origami::config_t gfx1250_config(size_t mt_m, size_t mt_n, size_t mt_k, int stream_k = 0) {
  auto c               = make_config(mt_m, mt_n, mt_k, 16, 16, 32, false, 1, 1, 0, 0, stream_k);
  c.tensile().tdm_inst = 3;
  c.tensile().prefetch_global_read = 2;
  c.tensile().source_swap = true;
  return c;
}

// gfx1250 with its architecture constants (make_hardware(1250) reuses the gfx950 placeholders).
origami::hardware_t gfx1250_hardware() {
  return origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1250, 256, 327680, 512 * 1024, 4 << 20, 2400000);
}
}  // namespace

TEST_CASE("GEMM: gfx1250 hardware describes per-AID L2 domains", "[gemm][gfx1250]") {
  const auto gfx1250 = make_hardware(1250);
  REQUIRE(gfx1250.is_cdna5());
  REQUIRE(gfx1250.xcd_per_l2_domain() == 4);
  REQUIRE(gfx1250.num_l2_domains() == 2);
  REQUIRE(gfx1250.l2_domain_capacity() == (96ull << 20));

  const auto gfx950 = make_hardware(950);
  REQUIRE_FALSE(gfx950.is_cdna5());
  REQUIRE(gfx950.num_l2_domains() == gfx950.NUM_XCD);
  REQUIRE(gfx950.l2_domain_capacity() == gfx950.L2_capacity);
}

TEST_CASE("GEMM: tensor-DMA TemporalHint (1,1) refetches narrow rows", "[gemm][gfx1250][cache-hints]") {
  const auto hw = make_hardware(1250);

  auto tdm          = gfx1250_config(256, 256, 64);
  tdm.cache_hints_a = 4;
  tdm.cache_hints_b = 4;
  auto ratio = [&](const origami::problem_t& p, const origami::config_t& c) {
    auto temporal          = c;
    temporal.cache_hints_a = 0;
    temporal.cache_hints_b = 0;
    return origami::gemm::compute_total_latency(p, hw, c) /
           origami::gemm::compute_total_latency(p, hw, temporal);
  };

  // Compute-bound shapes do not see the DRAM bytes the hint adds.
  const auto small = make_problem(4096, 4096, 4096);
  const auto below = make_problem(8192, 8192, 8192);
  const auto mid   = make_problem(8192, 8192, 16384);
  const auto above = make_problem(16384, 16384, 16384);
  for (const auto& p : {small, below, mid, above}) REQUIRE(ratio(p, tdm) == Approx(1.0));

  // Streaming A of a GEMV-like shape: 128 B rows refetch the rest of their 256 B block, 512 B rows do not.
  const auto gemv = make_problem(32768, 16, 65536);
  auto narrow     = gfx1250_config(256, 16, 64);
  auto wide       = gfx1250_config(256, 16, 256);
  for (auto* c : {&narrow, &wide}) c->cache_hints_a = c->cache_hints_b = 4;
  REQUIRE(ratio(gemv, narrow) > 1.01);
  REQUIRE(ratio(gemv, wide) == Approx(1.0));

  // One-wave and subtile kernels load A and B separately, so an NT A next to an RT B keeps its
  // refetch charge; the shared load of a multi-wave TDMFuse 0 kernel drops the hint.
  auto nt_a_rt_b = [&](int wave_group, bool subtile) {
    auto c                   = narrow;
    c.cache_hints_a          = 4;
    c.cache_hints_b          = 0;
    c.tensile().wave_group_m = wave_group;
    c.tensile().wave_group_n = wave_group;
    c.subtile                = subtile;
    return ratio(gemv, c);
  };
  REQUIRE(nt_a_rt_b(2, false) == Approx(1.0));
  REQUIRE(nt_a_rt_b(1, false) > 1.01);
  REQUIRE(nt_a_rt_b(2, true) > 1.01);

  // A hint on one operand only costs the same as none (a shared A+B load drops it; separate
  // descriptors were not measured).
  for (const auto& p : {below, above}) {
    const double latency = origami::gemm::compute_total_latency(p, hw, [&] {
      auto c          = tdm;
      c.cache_hints_a = 0;
      c.cache_hints_b = 0;
      return c;
    }());
    for (int nta = 0; nta < 8; ++nta) {
      for (int ntb = 0; ntb < 8; ++ntb) {
        if (nta > 3 && ntb > 3) continue;
        auto c          = tdm;
        c.cache_hints_a = nta;
        c.cache_hints_b = ntb;
        REQUIRE(origami::gemm::compute_total_latency(p, hw, c) == latency);
      }
    }
  }

  // Only kernels that move both A and B by tensor DMA.
  auto per_lane               = tdm;
  per_lane.tensile().tdm_inst = 0;
  auto a_only                 = tdm;
  a_only.tensile().tdm_inst   = 1;
  REQUIRE(ratio(below, per_lane) == 1.0);
  REQUIRE(ratio(below, a_only) == 1.0);
  REQUIRE(ratio(above, per_lane) == 1.0);
}

TEST_CASE("GEMM: TemporalHint archs skip the CDNA non-temporal admission rules",
          "[gemm][gfx1250][cache-hints]") {
  const double rejected = std::numeric_limits<double>::max();
  const auto hw         = make_hardware(1250);

  // Skinny shape where CDNA would reject the temporal kernel when an NT variant exists.
  auto skinny   = make_problem(256, 8192, 4096, origami::transpose_t::T, origami::transpose_t::N);
  auto temporal = make_config(128, 256, 64, 16, 16, 32, false, 1, 1, 0, 0);
  temporal.non_temporal_b_available = true;
  REQUIRE(origami::gemm::compute_total_latency(skinny, hw, temporal) < rejected);

  // K that misses the 128 B line, and a square shape: CDNA rejects any NT hint for both.
  auto nontemporal = make_config(128, 256, 64, 16, 16, 32, false, 1, 1, 0, 4);
  REQUIRE(origami::gemm::compute_total_latency(
              make_problem(256, 8192, 12, origami::transpose_t::T, origami::transpose_t::N),
              hw,
              nontemporal) < rejected);
  REQUIRE(origami::gemm::compute_total_latency(make_problem(4096, 4096, 4096), hw, nontemporal) <
          rejected);
}

TEST_CASE("GEMM: multicast clusters request each tile once per cluster row and column",
          "[gemm][gfx1250][cluster]") {
  const auto hw      = make_hardware(1250);
  const auto problem = make_problem(2048, 2048, 4096);

  // A 4x4 cluster requests each A and B tile a quarter as often; this L2-bound memory term
  // drops by the same factor.
  auto with_mc                   = gfx1250_config(128, 128, 64);
  with_mc.cluster_dim            = {4, 4, 1};
  with_mc.tensile().multicast    = true;
  auto without_mc                = with_mc;
  without_mc.tensile().multicast = false;
  origami::gemm::context_t ctx_mc(problem, hw, with_mc);
  origami::gemm::context_t ctx_no(problem, hw, without_mc);
  const double mem_mc = origami::gemm::compute_memory_latency(problem, hw, with_mc, ctx_mc);
  const double mem_no = origami::gemm::compute_memory_latency(problem, hw, without_mc, ctx_no);
  REQUIRE(mem_mc == Catch::Approx(mem_no / 4.0).epsilon(1e-9));
}

TEST_CASE("GEMM: gfx1250 dispatch starts on the last XCD", "[gemm][gfx1250][placement]") {
  const auto hw = gfx1250_hardware();
  REQUIRE(hw.dispatch_xcd(0) == 7);
  REQUIRE(hw.dispatch_xcd(1) == 0);
  REQUIRE(hw.dispatch_xcd(8) == 7);
  REQUIRE(hw.dispatch_xcd(12) == 3);
  REQUIRE(make_hardware(950).dispatch_xcd(9) == 1);
}

TEST_CASE("GEMM: static StreamK clusters launch whole clusters over padded blocks",
          "[gemm][gfx1250][cluster]") {
  const auto hw = gfx1250_hardware();
  auto launch   = [&](size_t m, size_t n, size_t k, origami::dim3_t cluster) {
    auto c        = gfx1250_config(256, 256, 64, 3);
    c.cluster_dim = cluster;
    return origami::gemm::compute_launch_parameters(
        make_problem(m, n, k), hw, c, origami::grid_selection_t::k_split_aware);
  };

  // 16 x 16 tiles: one wave of 1x1 workgroups or of 2x2 clusters.
  const auto [r1, wgs1, cus1, ts1, sf1] = launch(4096, 4096, 16384, {1, 1, 1});
  const auto [r2, wgs2, cus2, ts2, sf2] = launch(4096, 4096, 16384, {2, 2, 1});
  REQUIRE(wgs2 == 256);
  REQUIRE(ts2 == ts1);
  REQUIRE(sf2 == 1);

  // 3x3 clusters pad 16 x 16 tiles to 6 x 6 blocks (324 WGs); a shader engine holds one 3x3
  // cluster of its 16 WGPs, so 16 clusters run at a time: three waves.
  const auto [r3, wgs3, cus3, ts3, sf3] = launch(4096, 4096, 16384, {3, 3, 1});
  REQUIRE(wgs3 == 324);
  REQUIRE(ts3 == 3);
  REQUIRE(sf3 == 1);
}

TEST_CASE("GEMM: the cluster barrier hides behind long iterations", "[gemm][gfx1250][cluster]") {
  const auto hw      = gfx1250_hardware();
  const auto problem = make_problem(4096, 4096, 16384);
  auto with_mc                   = gfx1250_config(256, 256, 64, 3);
  with_mc.cluster_dim            = {2, 2, 1};
  with_mc.tensile().multicast    = true;
  auto without_mc                = with_mc;
  without_mc.tensile().multicast = false;
  REQUIRE(origami::gemm::compute_total_latency(problem, hw, with_mc) <=
          origami::gemm::compute_total_latency(problem, hw, without_mc));
}

TEST_CASE("GEMM: multicast delivery gains little when memory-bound", "[gemm][gfx1250][cluster]") {
  const auto hw      = gfx1250_hardware();
  const auto problem = make_problem(8192, 8192, 8192);
  // A 64x64 tile is memory-bound: the 4x4 cluster cuts its requests to a quarter, but the bytes
  // landing in LDS rise by at most GFX1250_MULTICAST_L2_GAIN, and the peers' measured lockstep can
  // cost more than that.
  auto with_mc                   = gfx1250_config(64, 64, 64, 3);
  with_mc.cluster_dim            = {4, 4, 1};
  with_mc.tensile().multicast    = true;
  auto without_mc                = with_mc;
  without_mc.tensile().multicast = false;
  const double ratio = origami::gemm::compute_total_latency(problem, hw, with_mc) /
                       origami::gemm::compute_total_latency(problem, hw, without_mc);
  REQUIRE(ratio >= 1.0 / origami::heuristic_defaults_t::GFX1250_MULTICAST_L2_GAIN - 1e-9);
}

TEST_CASE("GEMM: gfx1250 multicast cuts the L2 requests of a 256x256 K-loop",
          "[gemm][gfx1250][cluster]") {
  const auto hw      = gfx1250_hardware();
  const auto problem = make_problem(4096, 4096, 16384);
  // Cutting the L2 requests by multicast saves time; measured 4x4 / 1x1 0.78 on this shape
  // (cluster_wgm_issue, MT 256x256x64).
  auto with_mc                   = gfx1250_config(256, 256, 64, 3);
  with_mc.cluster_dim            = {4, 4, 1};
  with_mc.tensile().multicast    = true;
  auto without_mc                = with_mc;
  without_mc.tensile().multicast = false;
  const double ratio = origami::gemm::compute_total_latency(problem, hw, with_mc) /
                       origami::gemm::compute_total_latency(problem, hw, without_mc);
  REQUIRE(ratio < 0.99);
  REQUIRE(ratio > 0.70);
}

TEST_CASE("GEMM: co-resident BF16 WMMA workgroups share only LDS and the matrix pipes",
          "[gemm][gfx1250][occupancy]") {
  const auto hw = gfx1250_hardware();
  auto one      = gfx1250_config(128, 128, 32, 3);
  auto two      = one;
  two.occupancy = 2;
  // Thousands of tiles: two resident workgroups per WGP hide each other's waits, here the fixed
  // cost of each K-iteration, which is long next to the LDS reads and WMMAs of a DepthU-32
  // iteration.
  const auto big = make_problem(8192, 8192, 4096);
  REQUIRE(origami::gemm::compute_total_latency(big, hw, two) <
          origami::gemm::compute_total_latency(big, hw, one));
  // A 256x256x64 tile keeps LDS and the matrix pipes busy for most of its iteration: the second
  // workgroup queues behind the first and gains nothing.
  auto one_wide      = gfx1250_config(256, 256, 64, 3);
  auto two_wide      = one_wide;
  two_wide.occupancy = 2;
  REQUIRE(origami::gemm::compute_total_latency(big, hw, two_wide) >
          origami::gemm::compute_total_latency(big, hw, one_wide));
  // One wave of tiles: no WGP holds a second workgroup; only the per-kernel occupancy cost differs.
  const auto one_wave = make_problem(2048, 2048, 4096);
  REQUIRE(origami::gemm::compute_total_latency(one_wave, hw, two) - origami::gemm::compute_total_latency(one_wave, hw, one) ==
          Approx(origami::heuristic_defaults_t::GFX1250_KERNEL_FIXED_CLK_PER_LOG2_OCC));
}

TEST_CASE("GEMM: gfx1250 cluster lockstep, tail loop and odd K", "[gemm][gfx1250][cluster]") {
  const auto hw = gfx1250_hardware();
  auto lat = [&](const origami::problem_t& p, const origami::config_t& c) {
    return origami::gemm::compute_total_latency(p, hw, c);
  };
  // Lockstep grows with the peers along the cluster's larger axis.
  const auto big = make_problem(8192, 8192, 16384);
  auto c2 = gfx1250_config(256, 256, 64, 3), c8 = c2;
  c2.cluster_dim = {2, 1, 1};
  c8.cluster_dim = {8, 1, 1};
  c2.tensile().multicast = c8.tensile().multicast = true;
  REQUIRE(lat(big, c8) > lat(big, c2));
  // A K tail costs its DepthU window; an odd K (rows not 4 B aligned) costs much more.
  const auto one = gfx1250_config(256, 256, 64, 3);
  const double full = lat(make_problem(4096, 4096, 128), one);
  const double tail = lat(make_problem(4096, 4096, 160), one);
  const double odd  = lat(make_problem(4096, 4096, 129), one);
  REQUIRE(tail > full);
  REQUIRE(odd > tail);
}

TEST_CASE("GEMM: gfx1250 edge-tile store widths follow TensileLite's store paths", "[gemm][gfx1250][adaptive]") {
  const auto hw = gfx1250_hardware();
  auto plain    = gfx1250_config(256, 256, 64, 3);
  plain.gwvw_d  = 8;
  auto adaptive = plain;
  adaptive.tensile().adaptive_gemm = 1;
  auto epi = [&](const origami::problem_t& p, const origami::config_t& c) {
    origami::gemm::context_t ctx(p, hw, c);
    return origami::gemm::compute_epilogue_latency(p, hw, c, ctx);
  };
  // N-only edge tiles store at full width with or without AdaptiveGemm; only an M remainder narrows them.
  const auto n_edge = make_problem(4096, 4000, 256);
  const auto m_edge = make_problem(4000 + 4, 4096, 256);
  REQUIRE(epi(n_edge, adaptive) == Approx(epi(n_edge, plain)));
  REQUIRE(epi(m_edge, plain) > epi(n_edge, plain));
  // M = 4004: AdaptiveGemm stores the M-edge tiles at width 4; with LocalSplitU the ladder is full or 1 only.
  REQUIRE(epi(m_edge, adaptive) < epi(m_edge, plain));
  auto lsu_plain    = plain;
  lsu_plain.tensile().local_split_u = 2;
  auto lsu_adaptive = adaptive;
  lsu_adaptive.tensile().local_split_u = 2;
  REQUIRE(epi(m_edge, lsu_adaptive) == Approx(epi(m_edge, lsu_plain)));
}

TEST_CASE("GEMM: gfx1250 non-SourceSwap D stores and per-round fixed cost", "[gemm][gfx1250][sourceswap]") {
  const auto hw = gfx1250_hardware();
  auto swap     = gfx1250_config(256, 256, 64, 3);
  swap.gwvw_d   = 8;
  auto nonswap  = swap;
  nonswap.tensile().source_swap = false;
  auto epi = [&](const origami::problem_t& p, const origami::config_t& c) {
    origami::gemm::context_t ctx(p, hw, c);
    return origami::gemm::compute_epilogue_latency(p, hw, c, ctx);
  };
  const auto p = make_problem(8192, 8192, 1);
  // 32 B into each of 16 columns per instruction: slower, and slower again with a non-temporal D.
  REQUIRE(epi(p, nonswap) > 2.0 * epi(p, swap));
  auto nonswap_nt = nonswap;
  nonswap_nt.cache_hints_d = 4;
  REQUIRE(epi(p, nonswap_nt) > 2.0 * epi(p, nonswap));
  // A config without TensileLite parameters keeps the SourceSwap store.
  auto bare = make_config(256, 256, 64, 16, 16, 32, false, 1, 1, 0, 0, 3);
  bare.gwvw_d = 8;
  REQUIRE(!bare.has_tensile_params());
  REQUIRE(epi(p, bare) < epi(p, nonswap));
  // Columns of 208 rows (416 B) span 4 lines for 3.25 lines of data.
  auto ns208 = gfx1250_config(208, 256, 64, 3);
  ns208.gwvw_d = 8;
  ns208.tensile().source_swap = false;
  const auto p208 = make_problem(208 * 64, 8192, 1), p256 = make_problem(256 * 64, 8192, 1);
  REQUIRE(epi(p208, ns208) / (208.0 * 64) > 1.15 * epi(p256, nonswap) / (256.0 * 64));
  // A raw TemporalHintD decides before the cache_hints code: 1 is priced as NT, 3 (WB) as RT.
  auto raw_thd = [&](int thd) {
    auto c                      = nonswap;
    c.tensile().temporal_hint_d = thd;
    return epi(p, c);
  };
  REQUIRE(raw_thd(1) == epi(p, nonswap_nt));
  REQUIRE(raw_thd(3) == epi(p, nonswap));
  REQUIRE(raw_thd(0) == epi(p, nonswap));
  // Columns under a line (bf16 M < 64): the instruction's 32 B column chunks sit M elements apart.
  // At M = 16 they form one contiguous run, which stores like the SourceSwap layout; at M = 32
  // they pack into fewer lines than at M = 64, where each chunk takes its own line.
  auto nonswap_over_swap = [&](size_t m) {
    auto s                   = gfx1250_config(m, 256, 64, 3);
    s.gwvw_d                 = 8;
    auto ns                  = s;
    ns.tensile().source_swap = false;
    const auto small_m       = make_problem(m, 8192, 1);
    return epi(small_m, ns) / epi(small_m, s);
  };
  REQUIRE(nonswap_over_swap(16) == Approx(1.0));
  REQUIRE(nonswap_over_swap(32) > 1.2);
  REQUIRE(nonswap_over_swap(64) > 1.2 * nonswap_over_swap(32));
  // Every tile round repeats a fixed cost that grows with the output tile: 16 rounds cost more than 16x the
  // per-round tile model alone would add.
  const auto one = make_problem(256 * 16, 256 * 16, 64), sixteen = make_problem(256 * 16 * 16, 256 * 16, 64);
  const double per_round = (origami::gemm::compute_total_latency(sixteen, hw, swap) -
                            origami::gemm::compute_total_latency(one, hw, swap)) / 15.0;
  const double d_kib = 256.0 * 256.0 * 2.0 / 1024.0, op_kib = (256.0 + 256.0) * 64.0 * 2.0 / 1024.0;
  REQUIRE(per_round > (origami::heuristic_defaults_t::GFX1250_TILE_FIXED_CLK_PER_KIB_D * d_kib +
                       origami::heuristic_defaults_t::GFX1250_TILE_FIXED_CLK_PER_KIB_OP * op_kib));
}

TEST_CASE("GEMM: AdaptiveGemm widens the edge-tile stores", "[gemm][gfx1250][adaptive]") {
  const auto hw = gfx1250_hardware();
  auto plain    = gfx1250_config(256, 256, 64, 3);
  plain.gwvw_d  = 8;
  auto adaptive = plain;
  adaptive.tensile().adaptive_gemm = 1;
  auto ratio = [&](size_t m, size_t k) {
    const auto p = make_problem(m, 4096, k);
    return origami::gemm::compute_total_latency(p, hw, adaptive) /
           origami::gemm::compute_total_latency(p, hw, plain);
  };
  // No M remainder, or one no vector width divides: both store the edge tiles the same way.
  REQUIRE(ratio(4096, 4096) == 1.0);
  REQUIRE(ratio(4001, 256) == 1.0);
  // M = 4000: the edge tiles store 8 elements per lane instead of 1; a single wave of tiles
  // finishes with its slowest tile.
  REQUIRE(ratio(4000, 256) < 1.0);
  REQUIRE(ratio(4000, 256) < ratio(4000, 65536));
  REQUIRE(ratio(4000, 65536) <= 1.0);
}

TEST_CASE("GEMM: PrefetchLocalRead and HalfPLR do not change the latency", "[gemm][gfx1250][plr]") {
  const auto hw      = make_hardware(1250);
  const auto problem = make_problem(4096, 4096, 4096);

  // No LDS-read latency is charged on gfx1250, so neither knob changes the prediction.
  auto latency = [&](int plr, int half_plr) {
    auto c                          = gfx1250_config(128, 128, 64);
    c.tensile().wave_group_m        = 4;
    c.tensile().wave_group_n        = 4;  // 32 x 32 per wave: 4 WMMAs per sub-iteration
    c.tensile().prefetch_local_read = plr;
    c.tensile().half_plr            = half_plr;
    return origami::gemm::compute_total_latency(problem, hw, c);
  };
  for (int plr : {-1, 0, 1})
    for (int half_plr : {0, 1, 2, 3}) {
      INFO("PrefetchLocalRead " << plr << " HalfPLR " << half_plr);
      REQUIRE(latency(plr, half_plr) == latency(1, 0));
    }

  // The same holds on architectures without a measured LDS latency.
  const auto gfx950                          = make_hardware(950);
  auto c950                                  = make_config(128, 128, 64, 16, 16, 32);
  c950.tensile().prefetch_local_read         = 0;
  auto c950_unknown                          = c950;
  c950_unknown.tensile().prefetch_local_read = -1;
  REQUIRE(origami::gemm::compute_total_latency(problem, gfx950, c950) ==
          origami::gemm::compute_total_latency(problem, gfx950, c950_unknown));
}

TEST_CASE("GEMM: PrefetchGL2 does not change the latency", "[gemm][gfx1250][prefetch]") {
  const auto hw      = gfx1250_hardware();
  const auto problem = make_problem(1024, 1024, 16384);

  // No load-to-use latency is charged on gfx1250, so the L2 prefetch has nothing to hide.
  auto latency = [&](const origami::hardware_t& h, int pgr, int prefetch_gl2) {
    auto c                           = gfx1250_config(128, 128, 64);
    c.tensile().prefetch_global_read = pgr;
    c.tensile().prefetch_gl2         = prefetch_gl2;
    return origami::gemm::compute_total_latency(problem, h, c);
  };
  for (int pgr : {1, 2}) {
    INFO("PrefetchGlobalRead " << pgr);
    REQUIRE(latency(hw, pgr, 2) == latency(hw, pgr, 0));
    REQUIRE(latency(hw, pgr, 1) == latency(hw, pgr, 0));
  }

  // No GL2 prefetch and no memory latency on CDNA.
  const auto gfx950 = make_hardware(950);
  REQUIRE(latency(gfx950, 1, 2) == latency(gfx950, 1, 0));
}

TEST_CASE("GEMM: gfx1250 tensor-DMA bandwidth follows the per-WGP DMA rate",
          "[gemm][gfx1250][bandwidth]") {
  const auto hw    = gfx1250_hardware();
  const double clk = hw.compute_clock_ghz;

  // Effective bandwidth (B/ns of L2 request bytes) a TN bf16 config gets with grid x grid output
  // tiles; with 64 WGPs (8 x 8 tiles) the L2 term binds.
  auto bandwidth = [&](size_t grid, size_t mt, size_t mt_k, int pgr = 2, int tdm_inst = 3) {
    const auto problem               = make_problem(grid * mt, grid * mt, 16384);
    auto c                           = gfx1250_config(mt, mt, mt_k);
    c.tensile().prefetch_global_read = pgr;
    c.tensile().tdm_inst             = tdm_inst;
    origami::gemm::context_t ctx(problem, hw, c);
    const double ld = 2.0 * static_cast<double>(mt * mt_k * 2) * static_cast<double>(ctx.active_cus);
    return ld / origami::gemm::compute_memory_latency(problem, hw, c, ctx) * clk;
  };

  // Each WGP's DMA path moves a row per max(row bytes, 256 B) beat, so 256 B rows and larger
  // tiles stream faster.  Tensor loads on gfx1250 reached 16.0-16.4 TB/s from L2 for
  // 128 x 64 bf16 A + B tiles and 30.9-32.1 TB/s for 256 x 128.  The WGPs' rate meets the L2 peak
  // in a hard minimum, so 64 WGPs get 64 x their row rate (17.8 TB/s for the small tile, above the
  // measured 16.0-16.4).  The prefetch depth does not change this rate.
  const double small = bandwidth(8, 128, 64);
  const double large = bandwidth(8, 256, 128);
  REQUIRE(small == Catch::Approx(17.8e3).epsilon(0.02));
  REQUIRE(large == Catch::Approx(35.6e3).epsilon(0.02));          // measured 30.9-32.1 TB/s
  REQUIRE(bandwidth(8, 128, 128) > 1.7 * bandwidth(8, 256, 64));  // 256 B rows
  REQUIRE(bandwidth(8, 128, 64, 1) == small);
  REQUIRE(hw.mem1_perf_ratio * clk == Catch::Approx(41.93e3));
  REQUIRE(hw.mem3_perf_ratio * clk == Catch::Approx(17.13e3));
  REQUIRE(bandwidth(16, 256, 128) <= hw.mem1_perf_ratio * clk);

  // Per-lane loads on gfx1250 keep the occupancy-scaled L2 peak.
  REQUIRE(bandwidth(8, 128, 64, 2, 0) == Catch::Approx(hw.mem1_perf_ratio * clk * 64 / 256));

  // CDNA has no tensor DMA: the TDM flag changes nothing.
  const auto gfx950 = make_hardware(950);
  const auto problem950       = make_problem(1024, 1024, 16384);
  auto tdm950                 = gfx1250_config(128, 128, 64);
  auto plain950               = tdm950;
  plain950.tensile().tdm_inst = 0;
  REQUIRE(origami::gemm::compute_total_latency(problem950, gfx950, tdm950) ==
          origami::gemm::compute_total_latency(problem950, gfx950, plain950));
}

TEST_CASE("GEMM: gfx1250 L2 domains follow the part's XCD count", "[gemm][gfx1250]") {
  auto part = [](size_t num_xcd, size_t l2_capacity) {
    return origami::hardware_t(origami::hardware_t::architecture_t::gfx1250,
                               32 * num_xcd,
                               327680,
                               512 * 1024,
                               num_xcd,
                               1.0,
                               1.0,
                               1.0,
                               l2_capacity,
                               2.4,
                               1,
                               std::make_tuple(0.0, 0.016, 0.0));
  };
  for (auto [xcd, domains, per_domain] :
       {std::tuple<size_t, size_t, size_t>{8, 2, 4}, {6, 2, 3}, {4, 1, 4}, {3, 1, 3}, {1, 1, 1}}) {
    INFO(xcd << " XCDs");
    const auto hw = part(xcd, 96ull << 20);
    REQUIRE(hw.num_l2_domains() == domains);
    REQUIRE(hw.xcd_per_l2_domain() == per_domain);
    REQUIRE(hw.l2_domain_capacity() == hw.L2_capacity);
  }
  // From the architecture table, HIP's reported 4 MiB is a placeholder: one AID's L2 holds the
  // measured 96 MiB.  A larger reported total is split over the AIDs.
  REQUIRE(gfx1250_hardware().L2_capacity == (96ull << 20));
  REQUIRE(origami::hardware_t::get_hardware_for_arch(
              origami::hardware_t::architecture_t::gfx1250, 256, 327680, 512 * 1024, 512 << 20, 2400000)
              .L2_capacity == (256ull << 20));
}

TEST_CASE("GEMM: gfx1250 DRAM occupancy curve scales with the part's CUs", "[gemm][gfx1250]") {
  auto part = [](size_t n_cu) {
    return origami::hardware_t::get_hardware_for_arch(
        origami::hardware_t::architecture_t::gfx1250, n_cu, 327680, 512 * 1024, 4 << 20, 2400000);
  };
  const auto full = part(256);
  const auto p128 = part(128);
  const auto p96  = part(96);
  const auto p192 = part(192);
  using origami::gemm::compute_mem_bw_from_occupancy;
  // An 8-XCD partition reaches the same fraction at the same fraction of its CUs.
  REQUIRE(compute_mem_bw_from_occupancy(p128, 64) == compute_mem_bw_from_occupancy(full, 128));
  REQUIRE(compute_mem_bw_from_occupancy(full, 256) > 0.95);
  // The 6-XCD part has its own curve (measured on 96 WGPs), the same for its whole part.
  REQUIRE(compute_mem_bw_from_occupancy(p96, 48) == compute_mem_bw_from_occupancy(p192, 96));
  REQUIRE(compute_mem_bw_from_occupancy(p96, 96) == 1.0);
  REQUIRE(compute_mem_bw_from_occupancy(p96, 48) == Approx(0.745).margin(0.01));
  REQUIRE(compute_mem_bw_from_occupancy(p96, 97) == 1.0);
}

namespace {
// The WGM ContractionSolution::calculateAutoWGM launches: a StreamK auto mapping (WGM 0,
// WGMXCC -1) on a nonzero grid asks select_workgroup_mapping with the tile, the cache hints and
// TDMInst; any other WGM 0 is ceil(sqrt(N_CU / NUM_XCD)), whatever the CU budget.
int host_launch_wgm(const origami::problem_t& problem,
                    const origami::hardware_t& hw,
                    const origami::config_t& config,
                    size_t grid) {
  const auto& tp = config.tensile();
  if (config.stream_k > 0 && config.workgroup_mapping == 0 && tp.workgroup_mapping_xcc == -1 &&
      grid != 0) {
    origami::config_t host;
    host.mt                 = config.mt;
    host.cache_hints_a      = config.cache_hints_a;
    host.cache_hints_b      = config.cache_hints_b;
    host.tensile().tdm_inst = tp.tdm_inst;
    return origami::select_workgroup_mapping(problem, hw, host, grid).wgm;
  }
  if (config.workgroup_mapping != 0) return config.workgroup_mapping;
  return static_cast<int>(std::ceil(std::sqrt(static_cast<double>(hw.N_CU / hw.NUM_XCD))));
}
}  // namespace

TEST_CASE("GEMM: gfx1250 ranking prices the WGM the host launches", "[gemm][gfx1250][wgm]") {
  const auto hw = gfx1250_hardware();
  auto latency  = [&](const origami::problem_t& p, const origami::config_t& c) {
    return origami::gemm::compute_total_latency(p, hw, c);
  };
  // The same config with its mapping fixed to `wgm`.
  auto fixed = [](origami::config_t c, int wgm) {
    c.tensile();
    c.workgroup_mapping = wgm;
    return c;
  };

  auto auto_sk                               = gfx1250_config(256, 256, 64, 3);
  auto_sk.workgroup_mapping                  = 0;
  auto_sk.tensile().workgroup_mapping_xcc    = -1;
  auto_sk.stream_k                           = 3;
  auto auto_th                               = auto_sk;
  auto_th.cache_hints_a                      = 4;
  auto_th.cache_hints_b                      = 4;
  auto auto_tile                             = auto_sk;
  auto_tile.mt                               = {128, 320, 64};
  auto default_sk                            = auto_sk;  // StreamK, fixed WGMXCC: not auto
  default_sk.tensile().workgroup_mapping_xcc = 1;
  auto plain                                 = gfx1250_config(256, 256, 64, 0);  // not StreamK
  plain.workgroup_mapping                    = 0;
  plain.tensile().workgroup_mapping_xcc      = -1;

  bool discriminates = false;
  for (auto [m, n, k, b] : {std::tuple<size_t, size_t, size_t, size_t>{4096, 4096, 4096, 1},
                            {36912, 62832, 4448, 1},
                            {7040, 6912, 6256, 1},
                            {12912, 36976, 64, 1},
                            {2048, 2048, 1024, 8}}) {
    for (size_t budget : {size_t{0}, size_t{96}}) {
      auto p    = make_problem(m, n, k, origami::transpose_t::T, origami::transpose_t::N, b);
      p.num_cus = budget;
      for (const auto& c : {auto_sk, auto_th, auto_tile, default_sk, plain}) {
        const size_t grid = origami::gemm::context_t(p, hw, c).num_wgs;
        const int launch  = host_launch_wgm(p, hw, c, grid);
        INFO(m << "x" << n << "x" << k << "x" << b << " budget " << budget << " mt " << c.mt.m
               << "x" << c.mt.n << " launch WGM " << launch);
        REQUIRE(latency(p, c) == latency(p, fixed(c, launch)));
        if (latency(p, c) != latency(p, fixed(c, launch == 1 ? 2 : 1))) discriminates = true;
      }
      // Not auto: the whole-device default, not one capped by the CU budget.
      REQUIRE(host_launch_wgm(p, hw, default_sk, 1) == 6);

      // A config without TensileLite params takes the gfx1250 selector.
      auto bare = make_config(256, 256, 64, 16, 16, 32, false, 1, 1, 0, 0, 3);
      origami::config_t host;
      host.mt                 = bare.mt;
      host.tensile().tdm_inst = 0;
      const size_t grid       = origami::gemm::context_t(p, hw, bare).num_wgs;
      const int selected      = origami::select_workgroup_mapping(p, hw, host, grid).wgm;
      REQUIRE(latency(p, bare) == latency(p, fixed(bare, selected)));
    }
  }
  REQUIRE(discriminates);
}

TEST_CASE("GEMM: gfx1250 TemporalHint does not change the L2 hit rates",
          "[gemm][gfx1250][cache-hints]") {
  const auto hw = gfx1250_hardware();
  auto with     = [](origami::config_t c, int tha, int thb, int tdm_fuse) {
    c.tensile().temporal_hint_a = tha;
    c.tensile().temporal_hint_b = thb;
    c.tensile().tdm_fuse        = tdm_fuse;
    return c;
  };
  auto hits = [&](const origami::problem_t& p, const origami::config_t& c) {
    origami::gemm::context_t ctx(p, hw, c);
    return origami::gemm::estimate_l2_hit_cdna5(p, hw, c, ctx, nullptr);
  };
  const auto base = gfx1250_config(256, 256, 64, 3);
  // One tile column: no tile reuses an A slab (A streams), every tile reads the same B slab.
  const auto skinny = make_problem(256 * 256, 256, 8192);
  const auto rt     = hits(skinny, with(base, 0, 0, 0));
  REQUIRE(std::get<1>(rt) > 0.9);

  // The first wave's A and B fit the L2 of an AID, so the retention priority of a hint (NT and LU
  // low, RT and HT regular) has nothing to evict: the hit rates are the same for every hint pair,
  // with a shared load (TDMFuse 0) and with separate ones (TDMFuse 1).
  for (int tdm_fuse : {0, 1})
    for (int tha = 0; tha < 8; ++tha)
      for (int thb = 0; thb < 8; ++thb) REQUIRE(hits(skinny, with(base, tha, thb, tdm_fuse)) == rt);
  auto coded          = base;
  coded.cache_hints_a = coded.cache_hints_b = 4;
  REQUIRE(hits(skinny, coded) == rt);

  // TH 3 is a value of its own: the config does not equal its TH 1 twin.
  REQUIRE_FALSE(with(base, 3, 3, 0) == with(base, 1, 1, 0));
  REQUIRE(with(base, 3, 3, 0).hash() != with(base, 1, 1, 0).hash());
}

TEST_CASE("GEMM: gfx1250 TemporalHintD does not change the SourceSwap D store",
          "[gemm][gfx1250][cache-hints]") {
  const auto hw = gfx1250_hardware();
  auto epi      = [&](const origami::problem_t& p, origami::config_t c, int thd, size_t gwvw) {
    c.gwvw_d                    = gwvw;
    c.tensile().temporal_hint_d = thd;
    origami::gemm::context_t ctx(p, hw, c);
    return origami::gemm::compute_epilogue_latency(p, hw, c, ctx);
  };
  // The model charges a SourceSwap D store the same under every TemporalHintD (the per-instruction
  // extras of NT / HT / WB and the half-block ceiling of RT / HT / WB stores are not modeled).
  const auto p64  = gfx1250_config(64, 256, 64, 3);
  const auto p256 = gfx1250_config(256, 256, 64, 3);
  const auto prob = make_problem(8192, 8192, 64);
  const auto odd  = make_problem(8192 + 64, 8192, 64);
  for (int thd : {1, 2, 3}) {
    INFO("TemporalHintD " << thd);
    REQUIRE(epi(prob, p64, thd, 8) == epi(prob, p64, 0, 8));
    REQUIRE(epi(prob, p256, thd, 8) == epi(prob, p256, 0, 8));
    REQUIRE(epi(odd, p256, thd, 8) == epi(odd, p256, 0, 8));
    REQUIRE(epi(prob, p256, thd, 1) == epi(prob, p256, 0, 1));
  }
  // Without a raw hint the cache_hints code decides.
  auto coded          = p64;
  coded.cache_hints_d = 4;
  REQUIRE(epi(prob, coded, -1, 8) == Approx(epi(prob, p64, 1, 8)));
}

TEST_CASE("GEMM: latency terms are the stock latencies' own", "[gemm][intermediates]") {
  // compute_tile_latency_terms / compute_memory_latency_terms evaluate the same code as
  // compute_tile_latency / compute_memory_latency, so the totals are bit-identical, and the
  // recorded terms recombine to the tile total as gemm.cpp sums them.
  int n = 0, tails = 0, lsus = 0, one_lds = 0, tf32 = 0;
  for (int arch : test_architectures) {
    const auto hw = make_hardware(arch);
    for (const auto& s : std::vector<std::array<size_t, 4>>{
             {4096, 4096, 4096, 1}, {8192, 1024, 4127, 1}, {7, 4096, 2050, 1}, {1024, 1024, 8192, 4}})
      for (bool xf32 : {false, true})
        for (const auto& t : std::vector<std::array<size_t, 6>>{{256, 256, 64, 16, 16, 32},
                                                                {128, 128, 64, 16, 16, 32},
                                                                {256, 128, 128, 32, 32, 16},
                                                                {256, 256, 32, 16, 16, 32}})
          for (int lsu : {1, 2})
            for (bool one : {false, true}) {
              auto p = make_problem(s[0], s[1], s[2], origami::transpose_t::N,
                                    origami::transpose_t::T, s[3]);
              set_problem_dtypes(p, xf32 ? origami::data_type_t::XFloat32
                                         : origami::data_type_t::BFloat16);
              auto c = make_config(t[0], t[1], t[2], t[3], t[4], t[5], false, 8, 2, 0, 0, 0);
              auto& tp                = c.tensile();
              tp.wave_group_m         = 2;
              tp.wave_group_n         = 2;
              tp.local_split_u        = lsu;
              tp.one_lds_buffer       = one;
              tp.prefetch_global_read = 2;
              const origami::gemm::context_t ctx(p, hw, c);
              if (!ctx.is_valid()) continue;
              const auto terms = origami::gemm::compute_tile_latency_terms(p, hw, c, ctx);
              REQUIRE(terms.L_tile_total == origami::gemm::compute_tile_latency(p, hw, c, ctx));
              REQUIRE(terms.memory.L_mem == origami::gemm::compute_memory_latency(p, hw, c, ctx));
              const auto mem = origami::gemm::compute_memory_latency_terms(p, hw, c, ctx);
              REQUIRE(mem.L_mem == terms.memory.L_mem);
              // The recorded terms describe the CDNA3/CDNA4 model; gfx1250 has only the totals.
              if (hw.is_cdna5()) continue;
              REQUIRE(mem.L_mem == std::max({mem.L_mem_l2 + mem.L_load_latency, mem.L_mem_mall,
                                             mem.L_mem_dram, mem.L_round_trip}) +
                                       mem.L_camp);
              REQUIRE(terms.L_mt_compute ==
                      static_cast<double>(origami::gemm::compute_mt_compute_latency(p, hw, c)));
              REQUIRE(terms.L_mainloop == terms.L_main + terms.L_ngll + terms.L_nll + terms.L_tail +
                                              terms.L_pgr_stall + terms.L_loop_overhead +
                                              terms.L_single_lds_buffer + terms.L_du_waste);
              REQUIRE(terms.L_tile_total == (terms.L_prologue + terms.L_mainloop +
                                             terms.L_epilogue + terms.L_lsu_reduce) *
                                                terms.weight_tile_total);

              const double total = origami::gemm::compute_total_latency(p, hw, c);
              const auto   I     = origami::gemm::compute_gemm_intermediates(p, hw, c, total);
              REQUIRE(I.tile.L_tile_total == terms.L_tile_total);
              REQUIRE(I.context.num_output_tiles == ctx.num_output_tiles);
              REQUIRE(I.total_latency == total);
              REQUIRE(I.tile_waves_304 == static_cast<double>(ctx.num_output_tiles) / 304.0);
              ++n;
              tails += terms.L_tail > 0.0;
              lsus += terms.L_lsu_reduce > 0.0;
              one_lds += terms.L_single_lds_buffer > 0.0;
              tf32 += terms.L_cvt > 0.0;
            }
  }
  REQUIRE(n > 0);
  REQUIRE(tails > 0);
  REQUIRE(lsus > 0);
  REQUIRE(one_lds > 0);
  REQUIRE(tf32 > 0);
}

// ---------------------------------------------------------------------------------------
// A TensileLite kernel launches with its own WorkGroupMapping (ContractionSolution::
// calculateAutoWGM) unless it is persistent with WGM 0 and WGMXCC -1; only then is the mapping
// picked per problem.  A spatial-cluster StreamK kernel always launches with WGM 1.
// The model follows that on gfx1150/51/52/53 only; other architectures keep the predicted
// mapping for now.
// ---------------------------------------------------------------------------------------
namespace {
// bf16 TN MT128x112x32 as shipped for gfx1151.
origami::config_t fixed_wgm_config(int wgm, int wgm_xcc, int stream_k, bool persistent = false) {
  origami::config_t c;
  c.mt                = {128, 112, 32};
  c.mi                = {16, 16, 16};
  c.occupancy         = 2;
  c.workgroup_mapping = wgm;
  c.stream_k          = stream_k;
  c.grvw_a            = 8;
  c.grvw_b            = 4;
  origami::tensile_params_t t;
  t.wavefront_size        = 32;
  t.wave_group_m          = 4;
  t.wave_group_n          = 1;
  t.prefetch_global_read  = 2;
  t.prefetch_local_read   = 0;
  t.workgroup_mapping_xcc = wgm_xcc;
  t.source_swap           = true;
  t.persistent            = persistent || stream_k > 0;
  c.backend               = t;
  return c;
}
}  // namespace

TEST_CASE("GEMM: a gfx115x kernel is modeled with the workgroup mapping it launches with",
          "[gemm][wgm]") {
  using arch_t       = origami::hardware_t::architecture_t;
  const auto problem = make_problem(16384, 779, 5376);  // 128 x 7 tiles of 128 x 112

  // One L2 domain.
  const auto gfx1151 = origami::hardware_t::get_hardware_for_arch(
      arch_t::gfx1151, 40, 65536, 512 * 1024, 2 << 20, 2100000);
  REQUIRE(gfx1151.NUM_XCD == 1);
  auto ctx_wgm = [&](const origami::hardware_t& hw, const origami::config_t& c) {
    return origami::gemm::context_t(problem, hw, c).wgm;
  };
  auto mapping = [&](const origami::hardware_t& hw, int wgm, int wgm_xcc, int stream_k) {
    return ctx_wgm(hw, fixed_wgm_config(wgm, wgm_xcc, stream_k));
  };
  // The model's per-problem estimate (predict_workgroup_mapping): the same tile without a
  // declared mapping.
  auto predicted = [&](const origami::hardware_t& hw, int stream_k) {
    auto c    = fixed_wgm_config(0, -1, stream_k);
    c.backend = std::monostate{};
    return ctx_wgm(hw, c);
  };
  auto same = [](const origami::workgroup_mapping_t& a, const origami::workgroup_mapping_t& b) {
    return a.wgm == b.wgm && a.wgmxcc == b.wgmxcc && a.wgmxccchunk == b.wgmxccchunk &&
           a.wgmxccsplitk == b.wgmxccsplitk;
  };
  const int gfx1151_default_wgm = 7;  // ceil(sqrt(40 / 1))

  // Not persistent.
  REQUIRE(mapping(gfx1151, 8, 1, 0).wgm == 8);
  REQUIRE(mapping(gfx1151, -4, 1, 0).wgm == -4);
  REQUIRE(mapping(gfx1151, 0, 1, 0).wgm == gfx1151_default_wgm);
  REQUIRE(mapping(gfx1151, 8, 1, 0).wgmxcc == 1);
  // WGMXCC -1 on a non-persistent kernel launches with NUM_XCD groups.
  REQUIRE(mapping(gfx1151, 0, -1, 0).wgm == gfx1151_default_wgm);
  REQUIRE(mapping(gfx1151, 0, -1, 0).wgmxcc == 1);
  REQUIRE(mapping(gfx1151, 8, -1, 0).wgm == 8);

  // StreamK with a fixed WGM or WGMXCC launches with it, like a non-persistent kernel.
  for (int sk : {3, 4, 5}) {
    REQUIRE(mapping(gfx1151, 8, 1, sk).wgm == 8);
    REQUIRE(mapping(gfx1151, 8, 1, sk).wgmxcc == 1);
    REQUIRE(mapping(gfx1151, 0, 1, sk).wgm == gfx1151_default_wgm);
  }

  // Only a persistent kernel with WGM 0 and WGMXCC -1 keeps the per-problem estimate, StreamK or
  // DataParallel.
  REQUIRE(predicted(gfx1151, 3).wgm != gfx1151_default_wgm);
  REQUIRE(same(mapping(gfx1151, 0, -1, 3), predicted(gfx1151, 3)));
  const auto dp_auto = fixed_wgm_config(0, -1, 0, /*persistent=*/true);
  REQUIRE(same(ctx_wgm(gfx1151, dp_auto), predicted(gfx1151, 0)));

  // A spatial-cluster StreamK kernel launches with WGM 1 and WGMXCC 1, auto mapping or not.
  for (int wgm : {0, 8}) {
    auto c                               = fixed_wgm_config(wgm, -1, 3);
    c.tensile().stream_k_spatial_cluster = true;
    const auto m                         = ctx_wgm(gfx1151, c);
    REQUIRE(m.wgm == 1);
    REQUIRE(m.wgmxcc == 1);
  }

  // With WGM 8 seven workgroups share each A tile instead of none.
  const auto c = fixed_wgm_config(8, 1, 0);
  origami::gemm::context_t ctx(problem, gfx1151, c);
  const auto rates = origami::gemm::estimate_cache_hit_rates(problem, gfx1151, c, ctx);
  REQUIRE(std::get<0>(rates) > 0.8);  // H_mem_l2_A
  REQUIRE(std::get<2>(rates) > 0.8);  // H_mem_mall_A
  const auto c1 = fixed_wgm_config(1, 1, 0);
  origami::gemm::context_t ctx1(problem, gfx1151, c1);
  const auto rates1 = origami::gemm::estimate_cache_hit_rates(problem, gfx1151, c1, ctx1);
  REQUIRE(std::get<0>(rates1) < 0.1);
  REQUIRE(std::get<2>(rates1) < 0.1);

  // The four gfx115x parts are opted in.
  for (auto arch : {arch_t::gfx1150, arch_t::gfx1152, arch_t::gfx1153}) {
    const auto hw =
        origami::hardware_t::get_hardware_for_arch(arch, 16, 65536, 512 * 1024, 2 << 20, 2100000);
    REQUIRE(mapping(hw, 8, 1, 0).wgm == 8);
    REQUIRE(mapping(hw, 0, 1, 0).wgm == 4);  // ceil(sqrt(16 / 1))
    REQUIRE(mapping(hw, 8, 1, 3).wgm == 8);
  }

  // Architectures that have not opted in keep the predicted mapping, whatever the kernel
  // declares: one L2 domain (gfx1100, gfx1201) and several (gfx942, gfx950).
  auto ignores_declared_mapping = [&](const origami::hardware_t& hw) {
    for (int sk : {0, 3}) {
      const auto predicted = mapping(hw, 0, -1, sk);
      REQUIRE(same(mapping(hw, 6, -1, sk), predicted));
      REQUIRE(same(mapping(hw, 8, 1, sk), predicted));
      REQUIRE(same(mapping(hw, 0, 8, sk), predicted));
    }
  };
  for (auto arch : {arch_t::gfx1100, arch_t::gfx1201}) {
    const auto hw =
        origami::hardware_t::get_hardware_for_arch(arch, 60, 65536, 512 * 1024, 6 << 20, 2500000);
    REQUIRE(hw.NUM_XCD == 1);
    ignores_declared_mapping(hw);
    REQUIRE(mapping(hw, 8, 1, 0).wgm == 1);
  }
  for (int arch : {942, 950}) {
    const auto hw = make_hardware(arch);
    REQUIRE(hw.NUM_XCD > 1);
    ignores_declared_mapping(hw);
  }
}

// ---------------------------------------------------------------------------------------
// gfx1151 L_mem reference.  Shipped gfx1151 TN kernels on the problems they are tuned for,
// timed with the TensileLite client at a 2100 MHz shader clock, 512 MB rotating buffer and all
// leading dimensions padded to an odd multiple of 128 B.  Memory-only is the kernel with its
// WMMA instructions removed, compute-only the kernel with its global and LDS loads and stores
// removed.  Cycles are per K-iteration: kernel time * clock / (timesteps * K / DepthU), with
// timesteps = ceil(workgroups / 40).
// ---------------------------------------------------------------------------------------
namespace {
struct gfx1151_reference_t {
  size_t m, n, k;
  bool f16;
  size_t mt_m, mt_n, depth_u;
  int wgm;
  size_t grvw_a, grvw_b, gwvw_d;
  int vw_a, vw_b;
  int wave_group_m, wave_group_n;
  int pgr, plr;
  bool one_lds_buffer;
  // Measured.
  int roofline_pct;  // of 43.0 TFLOP/s
  double full, compute_only, memory_only;
};

// clang-format off
const gfx1151_reference_t gfx1151_reference[] = {
    {12288, 1024,  1536, false,  96, 128, 32, 5, 8, 8, 1, 1, 4, 2, 2, 2, 0, false, 80, 1890, 1701, 1487},
    {37888, 1606,  3584, false, 128,  96, 32, 0, 8, 8, 4, 4, 1, 2, 2, 1, 0, false, 90, 1668, 1603, 1673},
    { 2560,  428,  9728, false, 128, 112, 32, 8, 8, 4, 1, 1, 1, 4, 1, 2, 0, false, 84, 2027, 1903, 1521},
    {16384,  779,  5376, false, 128, 112, 32, 8, 8, 4, 1, 1, 1, 4, 1, 2, 0, false, 89, 1953, 1861, 1447},
    {20480,  775,  2560, false, 128, 112, 32, 8, 8, 4, 1, 1, 1, 4, 1, 2, 0, false, 82, 2163, 1970, 1551},
    { 2560, 1322,  9728, false, 128,  96, 64, 8, 8, 8, 1, 1, 1, 2, 2, 2, 0, false, 91, 3314, 3172, 2335},
    // One N tile: no workgroup shares A, so this one is DRAM-bound.
    { 3584,  128, 18944, false,  96, 128, 32, 0, 8, 8, 1, 1, 4, 2, 2, 2, 0, false, 60, 2392, 1597, 2305},
    { 9216, 1214,  3072, false, 128,  96, 32, 8, 8, 8, 2, 2, 1, 2, 2, 2, 1, false, 86, 1694, 1626, 1590},
    { 1152, 3200,  4304, true,   96, 128, 32, 8, 8, 8, 1, 1, 1, 2, 2, 2, 1, true,  78, 1851, 1690, 1764},
};
// clang-format on

// The config as Serialization/PredictionLibrary.hpp builds it from the solution.
origami::config_t gfx1151_reference_config(const gfx1151_reference_t& r) {
  origami::config_t c;
  c.mt                = {r.mt_m, r.mt_n, r.depth_u};
  c.mi                = {16, 16, 16};
  c.occupancy         = 2;
  c.workgroup_mapping = r.wgm;
  c.stream_k          = 0;
  c.grvw_a            = r.grvw_a;
  c.grvw_b            = r.grvw_b;
  c.gwvw_d            = r.gwvw_d;
  c.vector_width_a    = r.vw_a;
  c.vector_width_b    = r.vw_b;
  origami::tensile_params_t t;
  t.wavefront_size              = 32;
  t.wave_group_m                = r.wave_group_m;
  t.wave_group_n                = r.wave_group_n;
  t.prefetch_global_read        = r.pgr;
  t.prefetch_local_read         = r.plr;
  t.workgroup_mapping_xcc       = 1;
  t.workgroup_mapping_xcc_group = -1;
  t.one_lds_buffer              = r.one_lds_buffer;
  t.source_swap                 = true;
  t.unroll_major_lds_a          = 1;
  t.unroll_major_lds_b          = 1;
  c.backend                     = t;
  return c;
}
}  // namespace

TEST_CASE("GEMM: gfx1151 L_mem follows measured memory-only kernels", "[gemm][gfx1151]") {
  const auto hw = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1151, 40, 65536, 512 * 1024, 2 << 20, 2100000);

  for (const auto& r : gfx1151_reference) {
    CAPTURE(r.m, r.n, r.k, r.mt_m, r.mt_n, r.depth_u, r.roofline_pct);
    auto problem = make_problem(r.m, r.n, r.k);
    if (r.f16)
      problem.a_dtype = problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype =
          origami::data_type_t::Half;
    const auto config = gfx1151_reference_config(r);
    origami::gemm::context_t ctx(problem, hw, config);
    const double L_mem = origami::gemm::compute_memory_latency(problem, hw, config, ctx);
    CAPTURE(L_mem, r.memory_only, r.compute_only, r.full);
    REQUIRE(L_mem == Approx(r.memory_only).epsilon(0.20));
  }
}

TEST_CASE("GEMM: gfx1151 PGR 1 overlaps loads and compute", "[gemm][gfx1151]") {
  // The measured PGR 1 kernel (37888 x 1606 x 3584) runs at about its compute-only time, so a PGR 1
  // iteration is modelled like PGR 2, not as loads plus compute as with PGR 0.
  const auto& r = gfx1151_reference[1];
  REQUIRE(r.pgr == 1);
  auto tile = [&](origami::hardware_t::architecture_t arch, int pgr) {
    const auto hw = origami::hardware_t::get_hardware_for_arch(arch, 40, 65536, 512 * 1024, 2 << 20, 2100000);
    const auto problem = make_problem(r.m, r.n, r.k);
    auto config        = gfx1151_reference_config(r);
    config.tensile().prefetch_global_read = pgr;
    origami::gemm::context_t ctx(problem, hw, config);
    return origami::gemm::compute_tile_latency(problem, hw, config, ctx);
  };
  using arch_t = origami::hardware_t::architecture_t;
  CAPTURE(tile(arch_t::gfx1151, 0), tile(arch_t::gfx1151, 1), tile(arch_t::gfx1151, 2));
  REQUIRE(tile(arch_t::gfx1151, 1) == Approx(tile(arch_t::gfx1151, 2)));
  REQUIRE(tile(arch_t::gfx1151, 1) < 0.8 * tile(arch_t::gfx1151, 0));
  // Other architectures keep PGR 1 additive.
  CAPTURE(tile(arch_t::gfx1150, 1), tile(arch_t::gfx1150, 2));
  REQUIRE(tile(arch_t::gfx1150, 1) > 1.2 * tile(arch_t::gfx1150, 2));
}

TEST_CASE("GEMM: gfx1150 W4A16 PGR 1 overlaps loads and compute", "[gemm][w4a16][gfx1150]") {
  // The gfx1150 PGR 1 W4A16 kernels run at 1.01-1.18 x max(no-load, pure-memory) time
  // (DebugDisableInstrMask 2 and 57), like their PGR 2 neighbours, not at the sum.
  using arch_t  = origami::hardware_t::architecture_t;
  const auto hw = origami::hardware_t::get_hardware_for_arch(arch_t::gfx1150, 16, 65536, 512 * 1024, 2 << 20, 2200000);
  auto tile     = [&](origami::data_type_t a_dtype, int pgr) {
    auto problem    = make_problem(4096, 512, 4096);
    problem.a_dtype = a_dtype;
    problem.b_dtype = problem.c_dtype = problem.d_dtype = problem.mi_dtype = origami::data_type_t::BFloat16;
    auto config     = make_config(128, 96, 128, 16, 16, 16, false, 1, 2, 0, 0, 0);
    config.tensile().prefetch_global_read = pgr;
    origami::gemm::context_t ctx(problem, hw, config);
    return origami::gemm::compute_tile_latency(problem, hw, config, ctx);
  };
  CAPTURE(tile(origami::data_type_t::Int4, 1), tile(origami::data_type_t::Int4, 2),
          tile(origami::data_type_t::BFloat16, 1), tile(origami::data_type_t::BFloat16, 2));
  // PGR 1 and PGR 2 differ only by the one drain iteration PGR 2 charges compute alone.
  REQUIRE(tile(origami::data_type_t::Int4, 1) == Approx(tile(origami::data_type_t::Int4, 2)).epsilon(0.05));
  // bf16 on gfx1150 was not measured and stays additive.
  REQUIRE(tile(origami::data_type_t::BFloat16, 1) > 1.2 * tile(origami::data_type_t::BFloat16, 2));
}

TEST_CASE("GEMM: gfx115x charges DRAM channel camping by row stride", "[gemm][camping]") {
  using arch_t       = origami::hardware_t::architecture_t;
  const auto gfx1150 = origami::hardware_t::get_hardware_for_arch(
      arch_t::gfx1150, 16, 65536, 512 * 1024, 2 << 20, 2900000);
  REQUIRE(gfx1150.dram_channels() == 4);
  REQUIRE(gfx1150.dram_interleave_bytes() == 256);
  auto mem = [&](const origami::hardware_t& hw, size_t mt_m, size_t mt_n, size_t lda, size_t ldb) {
    auto problem = make_problem(1536, 352, 1536);  // bf16 TN
    problem.lda  = lda;
    problem.ldb  = ldb;
    auto config  = make_config(mt_m, mt_n, 64, 16, 16, 16, false, 8, 2, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, hw, config, origami::gemm::context_t(problem, hw, config));
  };
  const double base = mem(gfx1150, 256, 96, 0, 0);
  // Unknown strides, or strides that are no multiple of the 256 B interleave, spread a tile's
  // rows over all channels.
  REQUIRE(mem(gfx1150, 256, 96, 1600, 1600) == base);  // 3200 B
  // A at 3072 B (3 x 1024 B): every row on one channel.  At 3584 B (7 x 512 B) the rows
  // alternate between two channels and the tile streams twice as fast.
  const double one_channel  = mem(gfx1150, 256, 96, 1536, 1600) - base;
  const double two_channels = mem(gfx1150, 256, 96, 1792, 1600) - base;
  REQUIRE(one_channel > 0);
  REQUIRE(one_channel == Approx(2 * two_channels));
  // A row longer than the 256 B interleave spans more channels: 512 B rows (DepthU 256) at a
  // 1024 B-multiple stride hit two channels, 1024 B rows (DepthU 512) all four.
  auto mem_du = [&](size_t du, size_t lda) {
    auto problem = make_problem(1536, 352, 1536);
    problem.lda  = lda;
    problem.ldb  = 1600;
    auto config  = make_config(256, 96, du, 16, 16, 16, false, 8, 2, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, gfx1150, config, origami::gemm::context_t(problem, gfx1150, config));
  };
  REQUIRE(mem_du(512, 1536) == mem_du(512, 0));
  const double du256_one   = mem_du(256, 1536) - mem_du(256, 0);
  const double du256_two   = mem_du(256, 1792) - mem_du(256, 0);
  REQUIRE(du256_one > 0);
  REQUIRE(du256_two == 0);
  // The camped tile is serialized: a 256-row A tile costs more than a 192-row one.
  REQUIRE(one_channel > mem(gfx1150, 192, 128, 1536, 1600) - mem(gfx1150, 192, 128, 0, 0));
  // B is charged the same way: B at 3072 B (ldb 1536) with A padded.
  REQUIRE(mem(gfx1150, 256, 96, 1600, 1536) > base);
  // Non-transposed A is contiguous along M: a 256-row bf16 tile loads 512 B per row, two
  // channels at a 1024 B-multiple stride, like a 128 B row at an odd 512 B-multiple stride.
  auto mem_nn = [&](size_t mt_m, size_t lda) {
    auto problem = make_problem(1536, 352, 1536, origami::transpose_t::N, origami::transpose_t::N);
    problem.lda  = lda;
    problem.ldb  = 1600;
    auto config  = make_config(mt_m, 96, 64, 16, 16, 16, false, 8, 2, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, gfx1150, config, origami::gemm::context_t(problem, gfx1150, config));
  };
  REQUIRE(mem_nn(256, 1536) > mem_nn(256, 0));
  // A 192 B row (MT_M 96) straddles 256 B blocks in half the tiles: those touch two channels at a
  // 1024 B-multiple stride (else one), and at an odd 512 B multiple two of the starting offsets
  // still leave the tile on two channels.
  auto mem_nn96 = [&](size_t lda) {
    auto problem = make_problem(1536, 352, 1536, origami::transpose_t::N, origami::transpose_t::N);
    problem.lda  = lda;
    auto config  = make_config(96, 96, 64, 16, 16, 16, false, 8, 2, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, gfx1150, config, origami::gemm::context_t(problem, gfx1150, config));
  };
  const double nn96_camped = mem_nn96(1536) - mem_nn96(0);
  const double nn96_odd512 = mem_nn96(1792) - mem_nn96(0);
  REQUIRE(nn96_camped > nn96_odd512);
  REQUIRE(nn96_odd512 > 0);
  // A 384 B row (MT_M 192) starts at offset 0 or 128 of a 256 B block and touches two
  // channels in either case: half the cost of the single-channel 128 B row.
  const double nn192 = mem_nn(192, 1536) - mem_nn(192, 0);
  REQUIRE(nn192 == Approx(0.5 * (mem(gfx1150, 192, 96, 1536, 1600) - mem(gfx1150, 192, 96, 0, 0))).epsilon(0.02));
  // Rows are clamped to the problem: with M = 128 a MT256 tile loads 256 B rows, as MT128 does.
  auto mem_m128 = [&](size_t mt_m, size_t lda) {
    auto problem = make_problem(128, 352, 1536, origami::transpose_t::N, origami::transpose_t::N);
    problem.lda  = lda;
    auto config  = make_config(mt_m, 96, 64, 16, 16, 16, false, 8, 2, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, gfx1150, config, origami::gemm::context_t(problem, gfx1150, config));
  };
  REQUIRE(mem_m128(256, 1536) - mem_m128(256, 0) == Approx(mem_m128(128, 1536) - mem_m128(128, 0)));
  // K shorter than DepthU: rows are K long.  K = 128 bf16 with DepthU 256 loads 256 B rows (one
  // channel), not 512 B.
  auto mem_shortk = [&](size_t lda) {
    auto problem = make_problem(1536, 352, 128);
    problem.lda  = lda;
    problem.ldb  = 1600;
    auto config  = make_config(256, 96, 256, 16, 16, 16, false, 8, 2, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, gfx1150, config, origami::gemm::context_t(problem, gfx1150, config));
  };
  REQUIRE(mem_shortk(1536) > mem_shortk(0));
  // W4A16 keeps its calibrated memory model: int4 A at 1536 B (lda 3072) is not charged.
  auto w4 = [&](size_t lda) {
    auto problem    = make_problem(8192, 256, 2816);
    problem.a_dtype = origami::data_type_t::Int4;
    problem.lda     = lda;
    auto config     = make_config(96, 256, 64, 16, 16, 16, false, 1, 1, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, gfx1150, config, origami::gemm::context_t(problem, gfx1150, config));
  };
  REQUIRE(w4(3072) == w4(0));
  // gfx1151: 16 channels wrapping at 4 KiB.  Rows 8 KiB apart all hit one channel, 6 KiB apart
  // two; a padded stride spreads them over all 16.
  const auto gfx1151 = origami::hardware_t::get_hardware_for_arch(
      arch_t::gfx1151, 40, 65536, 512 * 1024, 2 << 20, 2900000);
  REQUIRE(gfx1151.dram_channels() == 16);
  REQUIRE(gfx1151.dram_interleave_bytes() == 256);
  auto mem51 = [&](size_t lda) {
    auto problem = make_problem(2560, 1024, 4096);
    problem.lda  = lda;
    problem.ldb  = 4160;
    auto config  = make_config(128, 96, 64, 16, 16, 16, false, 8, 2, 0, 0, 0);
    return origami::gemm::compute_memory_latency(
        problem, gfx1151, config, origami::gemm::context_t(problem, gfx1151, config));
  };
  const double g51_pad = mem51(4160);
  REQUIRE(mem51(4096) > mem51(2048 + 1024));  // 8 KiB stride: 1 channel; 6 KiB: 2 channels
  REQUIRE(mem51(2048 + 1024) > g51_pad);
  // A 16-row tile of 128 B rows is 2 KiB, but the tiles next to it in M load the following rows
  // at the same time: padded, the run reaches all 16 channels; a stride of 512 mod 4096 B only 8.
  {
    auto small = [&](size_t lda) {
      auto problem = make_problem(2560, 1024, 4096);
      problem.lda  = lda;
      problem.ldb  = 4160;
      auto config  = make_config(16, 64, 64, 16, 16, 16, false, 4, 2, 0, 0, 0);  // A: 16 rows x 128 B
      return origami::gemm::compute_memory_latency(
          problem, gfx1151, config, origami::gemm::context_t(problem, gfx1151, config));
    };
    REQUIRE(small(4160) == small(0));
    REQUIRE(small(2304) > small(0));
    REQUIRE(small(4096) > small(2304));
  }
  // A problem 3 rows tall (384 B, two blocks' worth) is not charged at a padded stride; at
  // 8 KiB all its rows share one channel.
  {
    auto few = [&](size_t lda) {
      auto problem = make_problem(3, 1024, 4096);
      problem.lda  = lda;
      problem.ldb  = 4160;
      auto config  = make_config(16, 64, 64, 16, 16, 16, false, 4, 2, 0, 0, 0);
      return origami::gemm::compute_memory_latency(
          problem, gfx1151, config, origami::gemm::context_t(problem, gfx1151, config));
    };
    REQUIRE(few(4160) == few(0));
    REQUIRE(few(4096) > few(0));
  }
  // Architectures without a known channel layout are unchanged.
  const auto gfx1152 = origami::hardware_t::get_hardware_for_arch(
      arch_t::gfx1152, 8, 65536, 512 * 1024, 2 << 20, 2900000);
  REQUIRE(gfx1152.dram_channels() == 0);
  REQUIRE(mem(gfx1152, 256, 96, 1536, 1536) == mem(gfx1152, 256, 96, 0, 0));
}

TEST_CASE("GEMM: gfx115X gives a workgroup alone on its WGP both CUs' SIMDs", "[gemm][coresidency]") {
  using arch_t = origami::hardware_t::architecture_t;
  using Catch::Approx;
  const auto hw1150 = origami::hardware_t::get_hardware_for_arch(
      arch_t::gfx1150, 16, 65536, 512 * 1024, 2 << 20, 2900000);
  const auto hw1151 = origami::hardware_t::get_hardware_for_arch(
      arch_t::gfx1151, 40, 65536, 512 * 1024, 2 << 20, 2900000);
  // MT256x128, 8 waves, occupancy 2.
  auto config = make_config(256, 128, 64, 16, 16, 16, false, 4, 2, 0, 0, 0);
  origami::tensile_params_t t;
  t.wave_group_m   = 4;
  t.wave_group_n   = 2;
  t.wavefront_size = 32;
  config.backend   = t;
  // The rule switches on the grid against the WGPs of the CU budget, so a budget one WGP short
  // of the grid is the same launch without it.
  auto tile = [&](const origami::hardware_t& hw, size_t m, size_t n, size_t cus) {
    auto problem    = make_problem(m, n, 8192);
    problem.num_cus = cus;
    return origami::gemm::compute_tile_latency(problem, hw, config,
                                               origami::gemm::context_t(problem, hw, config));
  };
  // gfx1150, 1024 x 256: 8 workgroups on 8 WGPs.  Each has both CUs' SIMDs; this grid is
  // compute bound, so the tile takes about two thirds of the time it takes when two workgroups
  // share a WGP (half the compute time in place of the old 1.5x charge).
  const double alone = tile(hw1150, 1024, 256, 16) / tile(hw1150, 1024, 256, 14);
  REQUIRE(alone < 0.72);
  REQUIRE(alone > 0.62);
  // The grid decides, not the occupancy.
  config.occupancy = 1;
  REQUIRE(tile(hw1150, 1024, 256, 16) / tile(hw1150, 1024, 256, 14) < 0.72);
  config.occupancy = 2;
  // gfx1152 and gfx1153 are WGP-mode gfx115X parts too.
  for (auto arch : {arch_t::gfx1152, arch_t::gfx1153}) {
    auto hw = hw1150;
    hw.arch = arch;
    REQUIRE(tile(hw, 1024, 256, 16) / tile(hw, 1024, 256, 14) == Approx(alone).epsilon(0.01));
  }
  // gfx1151, 40 CUs: 16 workgroups get it with a budget of 32 CUs and with all 40 (20 WGPs).
  REQUIRE(tile(hw1151, 2048, 256, 32) < 0.72 * tile(hw1151, 2048, 256, 30));
  REQUIRE(tile(hw1151, 2048, 256, 40) < 0.72 * tile(hw1151, 2048, 256, 30));
  // A 2-wave workgroup cannot use the second CU's SIMDs: the budget changes nothing.
  t.wave_group_m = 2;
  t.wave_group_n = 1;
  config.backend = t;
  REQUIRE(tile(hw1150, 1024, 256, 16) == tile(hw1150, 1024, 256, 14));
  REQUIRE(tile(hw1151, 2048, 256, 32) == tile(hw1151, 2048, 256, 30));
}

TEST_CASE("GEMM: gfx115x memory terms explain L_mem", "[gemm][intermediates][gfx1150][gfx1151]") {
  // gfx1151 adds a load round trip to the L2 transfer, gfx1150 charges DRAM channel camping; both
  // are recorded, so the terms recombine to L_mem.
  const auto gfx1151 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1151, 40, 65536, 512 * 1024, 2 << 20, 2'100'000);
  const auto gfx1150 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1150, 16, 65536, 512 * 1024, 2 << 20, 2'100'000);
  auto terms = [](const origami::hardware_t& hw, size_t lda) {
    auto p = make_problem(2560, 1024, 4096, origami::transpose_t::T, origami::transpose_t::N);
    set_problem_dtypes(p, origami::data_type_t::BFloat16);
    p.lda       = lda;
    p.ldb       = 4096 + 64;
    const auto c = make_config(128, 96, 32, 16, 16, 16, false, 1, 1, 0, 0, 0);
    const origami::gemm::context_t ctx(p, hw, c);
    const auto t = origami::gemm::compute_memory_latency_terms(p, hw, c, ctx);
    REQUIRE(t.L_mem == origami::gemm::compute_memory_latency(p, hw, c, ctx));
    REQUIRE(t.L_mem ==
            std::max({t.L_mem_l2 + t.L_load_latency, t.L_mem_mall, t.L_mem_dram, t.L_round_trip}) +
                t.L_camp);
    return t;
  };
  REQUIRE(terms(gfx1151, 4096 + 64).L_load_latency > 0.0);
  REQUIRE(terms(gfx1150, 4096 + 64).L_load_latency == 0.0);
  // An 8 KiB row stride puts every row of the A tile on one DRAM channel.
  REQUIRE(terms(gfx1150, 4096).L_camp > terms(gfx1150, 4096 + 64).L_camp);
}

TEST_CASE("GEMM: gfx1151 W4A16 K-iterations take a load round trip", "[gemm][w4a16][gfx1151]") {
  // Measured: MT32x64x64 on 64x1024x2048 reads the 4.3 MB the model counts, but in 68-75 us of
  // memory-only time (about 4800 cycles per K-iteration at 2100 MHz), not the 20 us of its bytes.
  const auto gfx1151 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1151, 40, 65536, 786432, 2 << 20, 2'100'000);
  const auto gfx1150 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1150, 16, 65536, 512 * 1024, 2 << 20, 2'100'000);
  auto terms = [](const origami::hardware_t& hw, origami::data_type_t a, int occupancy, size_t n = 1024) {
    auto p    = make_problem(64, n, 2048);
    p.a_dtype = a;
    p.b_dtype = p.c_dtype = p.d_dtype = p.mi_dtype = origami::data_type_t::Half;
    const auto c = make_config(32, 64, 64, 16, 16, 16, false, 1, occupancy, 0, 0, 0);
    const origami::gemm::context_t ctx(p, hw, c);
    return origami::gemm::compute_memory_latency_terms(p, hw, c, ctx);
  };
  using w        = origami::w4a16_params_t;
  const auto one = terms(gfx1151, origami::data_type_t::Int4, 2);
  // B misses L2 (each workgroup reads its own columns): well above the hit round trip, and it binds
  // over the bandwidth terms.
  CHECK(one.L_round_trip > w::GFX1151_ROUND_TRIP_HIT_CYCLES +
                               0.3 * (w::GFX1151_ROUND_TRIP_MISS_CYCLES - w::GFX1151_ROUND_TRIP_HIT_CYCLES));
  REQUIRE(one.L_mem == Approx(one.L_round_trip));
  REQUIRE(one.L_round_trip > std::max({one.L_mem_l2, one.L_mem_mall, one.L_mem_dram}));
  // Two workgroups on a CU overlap their round trips (N = 4096: 128 tiles, enough for two per CU).
  const auto lone = terms(gfx1151, origami::data_type_t::Int4, 2, 4096);
  const auto two  = terms(gfx1151, origami::data_type_t::Int4, 4, 4096);
  CHECK(two.L_round_trip == Approx(lone.L_round_trip / 2).epsilon(0.15));
  // Not for gfx1150, nor for an fp16 A.
  REQUIRE(terms(gfx1150, origami::data_type_t::Int4, 2).L_round_trip == 0.0);
  REQUIRE(terms(gfx1151, origami::data_type_t::Half, 2).L_round_trip == 0.0);
}

TEST_CASE("GEMM: gfx115x W4A16 grids past one residency round run whole rounds", "[gemm][w4a16][gfx1151]") {
  // Measured (gfx1151 ATT): 120 MT64x128x64 workgroups at 4 per WGP land 4 to 8 per WGP, and the
  // kernel lasts two full rounds, not the 1.5 rounds of an even spread.
  const auto gfx1151 = origami::hardware_t::get_hardware_for_arch(
      origami::hardware_t::architecture_t::gfx1151, 40, 65536, 786432, 2 << 20, 2'100'000);
  auto total = [&](size_t m, int occupancy, origami::data_type_t a) {
    auto p    = make_problem(m, 640, 6144);
    p.a_dtype = a;
    p.b_dtype = p.c_dtype = p.d_dtype = p.mi_dtype = origami::data_type_t::Half;
    const auto c = make_config(64, 128, 64, 16, 16, 16, false, 1, occupancy, 0, 0, 0);
    return origami::gemm::compute_total_latency(p, gfx1151, c);
  };
  const auto i4 = origami::data_type_t::Int4;
  // 1536 rows: 120 tiles, two rounds of 80 slots; 1024 rows: 80 tiles, one round.
  CHECK(total(1536, 4, i4) / total(1024, 4, i4) == Approx(2.0).epsilon(0.1));
  // Six per WGP hold all 120 tiles at once: the CU count still sets three timesteps to two.
  CHECK(total(1536, 6, i4) / total(1024, 6, i4) == Approx(1.5).epsilon(0.1));
  // Not for an fp16 A.
  const auto f16 = origami::data_type_t::Half;
  CHECK(total(1536, 4, f16) / total(1024, 4, f16) == Approx(1.5).epsilon(0.1));
}
