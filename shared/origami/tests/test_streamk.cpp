/*******************************************************************************
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/

#include <catch2/catch_test_macros.hpp>
#include <limits>
#include "common.hpp"

namespace {

using origami::streamk_hybrid_defaults_t;

// Builds a problem with exactly `tiles` output tiles for the given macrotile
// (a single row of `tiles` tile columns), so callers get precise control over
// the tile count fed into select_hybrid_mode's gates.
inline origami::problem_t make_problem_with_tile_count(size_t mt_m,
                                                       size_t mt_n,
                                                       size_t tiles,
                                                       size_t batch = 1) {
  return make_problem(/*m=*/mt_m,
                      /*n=*/mt_n * tiles,
                      /*k=*/64,
                      origami::transpose_t::T,
                      origami::transpose_t::N,
                      batch);
}

}  // namespace

TEST_CASE("Origami streamk: select_hybrid_mode tile-count gate is inclusive of the threshold",
          "[origami][streamk][hybrid]") {
  // Even with a cotenant and occupancy low enough to otherwise force dynamic
  // unconditionally, a grid at or below MIN_TILES_FOR_DYNAMIC stays static_.
  auto hardware = make_hardware(950);
  auto config   = make_config(1, 1, 32, 16, 16, 16, false, 1, /*occupancy=*/1);
  auto at_gate =
      make_problem_with_tile_count(1, 1, streamk_hybrid_defaults_t::MIN_TILES_FOR_DYNAMIC);
  REQUIRE(origami::streamk::select_hybrid_mode(at_gate, hardware, config, hardware.N_CU / 2) ==
          origami::hybrid_mode_t::static_);

  auto above_gate =
      make_problem_with_tile_count(1, 1, streamk_hybrid_defaults_t::MIN_TILES_FOR_DYNAMIC + 1);
  REQUIRE(origami::streamk::select_hybrid_mode(above_gate, hardware, config, hardware.N_CU / 2) ==
          origami::hybrid_mode_t::dynamic);
}

TEST_CASE("Origami streamk: select_hybrid_mode requires a cotenant to go dynamic",
          "[origami][streamk][hybrid]") {
  // Large grid and low occupancy alone aren't enough: with no cotenant
  // holding any CU away from this kernel, static_ is already optimal.
  auto hardware = make_hardware(950);
  auto config   = make_config(128, 128, 32, 16, 16, 16, false, 1, /*occupancy=*/1);
  auto problem =
      make_problem_with_tile_count(128, 128, streamk_hybrid_defaults_t::MIN_TILES_FOR_DYNAMIC + 1);

  REQUIRE(origami::streamk::select_hybrid_mode(problem, hardware, config, /*sm_count_target=*/0) ==
          origami::hybrid_mode_t::static_);
  REQUIRE(origami::streamk::select_hybrid_mode(
              problem, hardware, config, /*sm_count_target=*/hardware.N_CU / 2) ==
          origami::hybrid_mode_t::dynamic);
}

TEST_CASE("Origami streamk: select_hybrid_mode low occupancy goes dynamic unconditionally",
          "[origami][streamk][hybrid]") {
  auto hardware = make_hardware(950);
  auto problem =
      make_problem_with_tile_count(128, 128, streamk_hybrid_defaults_t::MIN_TILES_FOR_DYNAMIC + 1);

  for (int occupancy = 1;
       occupancy <= streamk_hybrid_defaults_t::MAX_OCCUPANCY_FOR_UNCONDITIONAL_DYNAMIC;
       ++occupancy) {
    DYNAMIC_SECTION("occupancy=" << occupancy) {
      auto config = make_config(128, 128, 32, 16, 16, 16, false, 1, occupancy);
      REQUIRE(origami::streamk::select_hybrid_mode(problem, hardware, config, hardware.N_CU / 2) ==
              origami::hybrid_mode_t::dynamic);
    }
  }
}

TEST_CASE("Origami streamk: select_hybrid_mode falls back to tiles_per_cu "
          "once occupancy alone isn't decisive",
          "[origami][streamk][hybrid]") {
  // Occupancy above MAX_OCCUPANCY_FOR_UNCONDITIONAL_DYNAMIC, and occupancy
  // reported as unknown (<= 0), both defer to the tiles_per_cu threshold.
  auto hardware      = make_hardware(950);
  auto available_cus = hardware.N_CU / 2;
  auto small = make_problem_with_tile_count(128, 128, static_cast<size_t>(available_cus * 8.0));
  auto big   = make_problem_with_tile_count(128, 128, static_cast<size_t>(available_cus * 9.0));

  for (int occupancy :
       {0, streamk_hybrid_defaults_t::MAX_OCCUPANCY_FOR_UNCONDITIONAL_DYNAMIC + 1}) {
    DYNAMIC_SECTION("occupancy=" << occupancy) {
      auto config = make_config(128, 128, 32, 16, 16, 16, false, 1, occupancy);
      REQUIRE(origami::streamk::select_hybrid_mode(small, hardware, config, available_cus) ==
              origami::hybrid_mode_t::static_);
      REQUIRE(origami::streamk::select_hybrid_mode(big, hardware, config, available_cus) ==
              origami::hybrid_mode_t::dynamic);
    }
  }
}

TEST_CASE("Origami streamk: select_hybrid_mode non-gfx950 always static",
          "[origami][streamk][hybrid]") {
  // Large grid, cotenant present, low occupancy: would select dynamic on
  // gfx950, but the architecture guard forces static_ elsewhere.
  auto config = make_config(128, 128, 32, 16, 16, 16, false, 1, /*occupancy=*/1);
  auto problem =
      make_problem_with_tile_count(128, 128, streamk_hybrid_defaults_t::MIN_TILES_FOR_DYNAMIC + 1);

  auto hardware_gfx950 = make_hardware(950);
  REQUIRE(origami::streamk::select_hybrid_mode(
              problem, hardware_gfx950, config, hardware_gfx950.N_CU / 2) ==
          origami::hybrid_mode_t::dynamic);

  auto hardware_gfx942 = make_hardware(942);
  REQUIRE(origami::streamk::select_hybrid_mode(
              problem, hardware_gfx942, config, hardware_gfx942.N_CU / 2) ==
          origami::hybrid_mode_t::static_);
}

TEST_CASE("Origami streamk: select_hybrid_mode batch multiplies tiles, crossing the gate",
          "[origami][streamk][hybrid]") {
  auto hardware = make_hardware(950);
  auto config   = make_config(128, 128, 32, 16, 16, 16, false, 1, /*occupancy=*/1);
  auto base     = make_problem_with_tile_count(
      128, 128, streamk_hybrid_defaults_t::MIN_TILES_FOR_DYNAMIC, /*batch=*/1);
  REQUIRE(origami::streamk::select_hybrid_mode(base, hardware, config, hardware.N_CU / 2) ==
          origami::hybrid_mode_t::static_);

  auto base_b4  = base;
  base_b4.batch = 4;
  REQUIRE(origami::streamk::select_hybrid_mode(base_b4, hardware, config, hardware.N_CU / 2) ==
          origami::hybrid_mode_t::dynamic);
}

TEST_CASE("Origami streamk: select_hybrid_mode sm_count_target=0 uses N_CU",
          "[origami][streamk][hybrid]") {
  auto hardware = make_hardware(950);
  auto config   = make_config(128, 128, 32);
  auto problem  = make_problem(4096, 4096, 64);
  auto a        = origami::streamk::select_hybrid_mode(problem, hardware, config, 0);
  auto b        = origami::streamk::select_hybrid_mode(problem, hardware, config, hardware.N_CU);
  REQUIRE(a == b);
}

TEST_CASE("Origami streamk: stream_k=0 uses one WG per output tile", "[origami][streamk][flag]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(/*m=*/512, /*n=*/512, /*k=*/8192);
  auto config   = make_config(256,
                            256,
                            64,
                            32,
                            32,
                            8,
                            false,
                            1,
                            /*occupancy=*/1,
                            /*non_temporal_a=*/0,
                            /*non_temporal_b=*/0,
                            /*stream_k=*/0);

  const size_t tiles = origami::streamk::compute_number_of_output_tiles(
      config.mt.m, config.mt.n, problem.size.m, problem.size.n, problem.batch);

  auto [reduction, num_wgs, num_active_cus, num_timesteps, split_factor] =
      origami::gemm::compute_launch_parameters(problem, hardware, config, config.grid_selection);

  REQUIRE(num_wgs == tiles);
  REQUIRE(split_factor == 1);
  REQUIRE(reduction == origami::reduction_t::none);
  REQUIRE(num_active_cus > 0);
  REQUIRE(num_timesteps >= 1);
}

TEST_CASE("Origami streamk: stream_k=5 K-splits when tiles << CUs", "[origami][streamk][flag]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(512, 512, 8192);
  auto config   = make_config(256,
                            256,
                            64,
                            32,
                            32,
                            8,
                            false,
                            1,
                            /*occupancy=*/1,
                            /*non_temporal_a=*/0,
                            /*non_temporal_b=*/0,
                            /*stream_k=*/5);

  const size_t tiles = origami::streamk::compute_number_of_output_tiles(
      config.mt.m, config.mt.n, problem.size.m, problem.size.n, problem.batch);

  auto [reduction, num_wgs, num_active_cus, num_timesteps, split_factor] =
      origami::gemm::compute_launch_parameters(problem, hardware, config, config.grid_selection);

  REQUIRE(num_wgs > tiles);
  REQUIRE(split_factor > 1);
  REQUIRE(split_factor == origami::math::safe_ceil_div(num_wgs, tiles));
  REQUIRE(reduction != origami::reduction_t::none);
  REQUIRE(num_active_cus > 0);
  REQUIRE(num_timesteps >= 1);
}

TEST_CASE("Origami streamk: stream_k=0 vs 5 launch divergence on underloaded grid",
          "[origami][streamk][flag]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(512, 512, 8192);

  auto config_dp            = make_config(256,
                               256,
                               64,
                               32,
                               32,
                               8,
                               false,
                               1,
                               /*occupancy=*/1,
                               /*non_temporal_a=*/0,
                               /*non_temporal_b=*/0,
                               /*stream_k=*/0);
  auto config_sk5           = config_dp;
  config_sk5.stream_k       = 5;
  config_sk5.grid_selection = origami::grid_selection_t::k_split_aware;

  const auto launch = [&](const origami::config_t& c) {
    return origami::gemm::compute_launch_parameters(problem, hardware, c, c.grid_selection);
  };

  const auto result0 = launch(config_dp);
  const auto result5 = launch(config_sk5);

  REQUIRE(std::get<1>(result0) < std::get<1>(result5));
  REQUIRE(std::get<4>(result0) == 1);
  REQUIRE(std::get<4>(result5) > 1);
  REQUIRE(std::get<0>(result0) == origami::reduction_t::none);
  REQUIRE(std::get<0>(result5) != origami::reduction_t::none);
}

TEST_CASE("Origami streamk: context_t reflects stream_k flag", "[origami][streamk][flag]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(512, 512, 8192);
  auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

  config.stream_k = 0;
  origami::gemm::context_t ctx0(problem, hardware, config);
  REQUIRE(ctx0.splitting_factor == 1);
  REQUIRE(ctx0.num_wgs == ctx0.num_output_tiles);

  config.stream_k       = 5;
  config.grid_selection = origami::grid_selection_t::k_split_aware;
  origami::gemm::context_t ctx5(problem, hardware, config);
  REQUIRE(ctx5.splitting_factor > 1);
  REQUIRE(ctx5.num_wgs > ctx0.num_wgs);
}

TEST_CASE("Origami streamk: compute_total_latency differs for stream_k=0 vs 5",
          "[origami][streamk][flag]") {
  auto hardware = make_hardware(950);
  auto problem  = make_problem(512, 512, 8192);
  auto config   = make_config(256, 256, 64, 32, 32, 8, false, 1);

  config.stream_k       = 0;
  const double latency0 = origami::gemm::compute_total_latency(problem, hardware, config);

  config.stream_k       = 5;
  config.grid_selection = origami::grid_selection_t::k_split_aware;
  const double latency5 = origami::gemm::compute_total_latency(problem, hardware, config);

  REQUIRE(latency0 != latency5);
  REQUIRE(latency0 < std::numeric_limits<double>::max());
  REQUIRE(latency5 < std::numeric_limits<double>::max());
}

TEST_CASE("Origami streamk: grid_k_split_aware partial-tile correction", "[streamk]") {
  // Verifies that grid_k_split_aware returns the correct grid (SK or DP) for
  // shapes where the partial-tile/DP-efficiency correction logic determines the
  // outcome.  These cases were identified during the WorkStealing investigation.
  //
  //   ipt      = iters_per_tile = floor(K / MT_K)
  //   DP_eff   = tiles / (ceil(tiles/cu_count) * cu_count)
  //
  // Helper: build a problem+config from (tiles, ipt, cu_count, batch) and call
  // grid_k_split_aware.  MT_K=32; K = ipt*32 so floor(K/MT_K) == ipt exactly.
  // M=16, N=16*tiles/batch gives exactly `tiles` output tiles for batch==1 and
  // tiles/batch tiles-per-batch for batched shapes.  cu_budget=0 (no cap).

  auto run = [](size_t tiles, size_t ipt, size_t cu_count, size_t batch = 1) {
    constexpr size_t MT_M = 16, MT_N = 16, MT_K = 32;
    const size_t K = std::max<size_t>(ipt, 1) * MT_K;
    auto p = make_problem(MT_M, MT_N * tiles / batch, K,
                          origami::transpose_t::T, origami::transpose_t::N, batch);
    auto c = make_config(MT_M, MT_N, MT_K);
    c.workspace_size            = std::numeric_limits<size_t>::max();
    c.workspace_size_per_elem_c = std::numeric_limits<size_t>::max();
    p.num_cus = cu_count;
    return origami::streamk::select_grid_size(p, make_hardware(950), c,
                                              origami::grid_selection_t::k_split_aware);
  };

  // ---- Group A: ipt == 1 (tile-streaming, no K-split) --------------------
  // Force DP when sk_grid > 2*cu_count.  All three cases pass cu_count below
  // N_CU, which caps sk_grid at one WG per CU, so all three keep SK.

  // [16, 884736, 32] and tile 16x256x32: tiles=3456, ipt=1.
  // sk_grid=224 is one WG per CU, below the threshold → keep SK.  A CU budget
  // with nothing else running makes DP look faster here, but with a co-tenant
  // on the other CUs SK is the same or faster.
  REQUIRE(run(3456, 1, 224) == 224);

  // [12, 33554432, 32] and tile 16x448x32: tiles=74899, ipt=1.
  // sk_grid=224 is one WG per CU → keep SK; SK tile-streaming (sequential
  // B-panel reuse) wins.  Measured: forcing DP +462µs slower.
  REQUIRE(run(74899, 1, 224) == 224);

  // tiles=400, ipt=1: sk_grid=224 is one WG per CU → keep SK.
  // Few tiles per WG; SK setup amortization beats a shallow DP wave.
  REQUIRE(run(400, 1, 224) == 224);

  // ---- Group B: batched shapes → always keep SK (cross-tile A/B reuse) -----
  // DYNAMIC_GRID=4 sweep confirmed: batched tiny GEMMs (e.g. tf32 N,N,8192,32,25,25)
  // see no improvement from k_split_aware grid — the SK grid is not the issue.
  // The batch>1 gate correctly preserves SK tile-streaming for A/B L1/L2 reuse.

  // [16, 96, 32] batch=9216 and tile 16x128x32: tiles=9216, ipt=1.
  // Batched: SK preserves cross-tile A/B reuse across the batch dimension.
  REQUIRE(run(9216, 1, 224, 9216) == 224);

  // Batched K-splitting shape: batch=4096, ipt=4.
  // batch>1 gate fires before DP_eff check → always keep SK.
  // First argument is not the tile count here: 16*384/4096 truncates to one tile
  // column, so this shape has 4096 tiles.  Safe only because the gate returns first.
  REQUIRE(run(384, 4, 224, 4096) == 224);

  // ---- Group C: ipt > 1, DP_eff < 80% → keep SK -------------------------
  // tiles barely above cu_count: DP last wave too thin, SK utilization wins.

  // [4096, 4096, 4096] and tile 256x256x32: tiles=256, ipt=128.
  // DP_eff = 256 / (ceil(256/224)*224) = 256/448 = 57% < 80% → SK preserved.
  REQUIRE(run(256, 128, 224) == 224);

  // [2048, 8192, 5640] and tile 256x256x32: tiles=256, ipt=176. DP_eff=57%.
  // Same low-efficiency regime; SK avoids the thin last DP wave.
  REQUIRE(run(256, 176, 224) == 224);

  // ---- Group D: ipt > 1, DP_eff >= 80%, partial tiles → force DP ---------
  // Confirmed by DYNAMIC_GRID=4 sweep: grid_k_split_aware returns tiles for
  // all these shapes, recovering to base latency.

  // [160, 107005, 160] and tile 160x256x32: tiles=419, ipt=5, DP_eff=93%.
  // floor(419*5/224)=9, 9%5=4 → partial tile → DP.
  // Measured: SK 44µs, DP 30µs (L2 hit rate 40% vs 73%).
  REQUIRE(run(419, 5, 224) == 419);

  // [160, 73390, 320] and tile 160x192x64: tiles=382, ipt=5, DP_eff=85%.
  // Measured: SK 36.9µs, DP 26.3µs ≈ base 26.6µs.
  REQUIRE(run(382, 5, 224) == 382);

  // [160, 73390, 320] and tile 160x192x64: tiles=382, ipt=5, cu_count=256 (gfx950 full).
  // sk_grid=224 < cu_count=256 → SK leaves 32 CUs idle → force DP.
  // Measured: DYNAMIC_GRID=4 sweep confirmed recovery to base latency.
  REQUIRE(run(382, 5, 256) == 382);

  // [160, 73390, 320] and tile 160x192x64: tiles=382, ipt=5, cu_count=224 (cotenant).
  // DP_eff: 382/448=85% >= 80% → DP.
  REQUIRE(run(382, 5, 224) == 382);

  // [256, 98304, 128] and tile 256x256x32: tiles=384, ipt=4, DP_eff=85.7%.
  // Measured: SK 65µs, DP 47.8µs ≈ base 46.9µs.
  REQUIRE(run(384, 4, 224) == 384);

  // [2048, 9216, 1480] and tile 256x192x64: tiles=384, ipt=23, DP_eff=85.7%.
  // Measured: SK 98.1µs, DP 78.8µs ≈ base 78.3µs.
  REQUIRE(run(384, 23, 224) == 384);

  // [128, 98304, 256] and tile 128x256x32: tiles=384, ipt=8, DP_eff=85.7%.
  // Measured: SK 48.6µs, DP 40.5µs ≈ base 40.9µs.
  REQUIRE(run(384, 8, 224) == 384);

  // [9984, 2048, 32768] and tile 192x256x64: tiles=416, ipt=512, DP_eff=92%.
  // floor(416*512/224)=951, 951%512=439 → partial tile → DP.
  // Measured: keeping SK here regresses 1.5x (SK 1857µs vs DP 1235µs).
  REQUIRE(run(416, 512, 224) == 416);

  // ---- Group E: DP_eff < 80% → keep SK (tiles barely above cu_count) ------

  // tiles=300, ipt=5: DP_eff = 300/(2*224)=67% < 80% → SK preserved.
  REQUIRE(run(300, 5, 224) < 300);

  // ---- Edge cases ---------------------------------------------------------

  // ipt=0: degenerate K (no full K-tiles), no-op → keep whatever grid was found.
  REQUIRE(run(419, 0, 224) == 224);

  // [4352, 128, 8192] and tile 256x128x32: tiles=17 < cu_count=224.
  // tiles < cu_count → K-split branch: grid > tiles (multiple K-splits launched).
  REQUIRE(run(17, 256, 224) > 17);
}

TEST_CASE("Origami streamk: ipt <= 1 switches to DP above two waves of workgroups", "[streamk]") {
  // At ipt <= 1 the choice between the SK grid and one workgroup per output
  // tile depends on sk_grid, not the tile count: DP above 2*cu_count, SK at or
  // below.  Helper: one tile row of `tiles` columns, no CU cap and unbounded
  // workspace, so occupancy is the only input that changes sk_grid.

  auto run = [](size_t tiles, size_t k, int occupancy) {
    constexpr size_t MT_M = 16, MT_N = 16, MT_K = 32;
    auto p                      = make_problem(MT_M, MT_N * tiles, k);
    auto c                      = make_config(MT_M, MT_N, MT_K, 16, 16, 16, false, 1, occupancy);
    c.workspace_size            = std::numeric_limits<size_t>::max();
    c.workspace_size_per_elem_c = std::numeric_limits<size_t>::max();
    p.num_cus                   = 0;  // use all 256 CUs
    return origami::streamk::select_grid_size(
        p, make_hardware(950), c, origami::grid_selection_t::k_split_aware);
  };

  // K=32 gives ipt == 1 throughout; only the occupancy changes.

  // --- at or below two waves: keep SK -------------------------------------
  // occupancy 1 → SK grid 256 = 1 wave → keep SK.
  REQUIRE(run(12288, 32, 1) == 256);
  // occupancy 2 → SK grid 512 = exactly 2 waves → keep SK (threshold is exclusive).
  REQUIRE(run(12288, 32, 2) == 512);

  // --- above two waves: force DP ------------------------------------------
  // occupancy 3 → SK grid 768 = 3 waves → one workgroup per output tile.
  REQUIRE(run(12288, 32, 3) == 12288);
  // occupancy 6 → SK grid 1536 = 6 waves → DP.
  REQUIRE(run(12288, 32, 6) == 12288);

  // K == 1 is not special: it is ipt <= 1, decided by the same threshold.
  REQUIRE(run(12288, 1, 2) == 512);
  REQUIRE(run(12288, 1, 3) == 12288);

  // The tile count is not an input: at occupancy 3 the SK grid stays above 2
  // waves, so DP is chosen even past 32*cu_count, where the old window stopped.
  REQUIRE(run(6144, 32, 3) == 6144);
  REQUIRE(run(24576, 32, 3) == 24576);
  REQUIRE(run(98304, 32, 3) == 98304);

  // ipt >= 2 takes a different branch: K=64 fills its DP waves → keeps SK.
  REQUIRE(run(12288, 64, 3) < 12288);

  // batch > 1 still returns early, ahead of the ipt branch.
  {
    constexpr size_t MT_M = 16, MT_N = 16, MT_K = 32, TILES = 12288, BATCH = 4;
    auto p = make_problem(
        MT_M, MT_N * TILES / BATCH, MT_K, origami::transpose_t::T, origami::transpose_t::N, BATCH);
    auto c                      = make_config(MT_M, MT_N, MT_K, 16, 16, 16, false, 1, 3);
    c.workspace_size            = std::numeric_limits<size_t>::max();
    c.workspace_size_per_elem_c = std::numeric_limits<size_t>::max();
    p.num_cus                   = 0;
    REQUIRE(origami::streamk::select_grid_size(
                p, make_hardware(950), c, origami::grid_selection_t::k_split_aware) == 768);
  }
}

TEST_CASE("Origami streamk: select_grid_size reduction strategy", "[streamk]") {
  // 50 tiles on 256 CUs with deep K: parallel reduction splits K by floor(256/50)=5 (grid 250),
  // while the tree path picks the largest fraction that fits (4 -> grid 200).
  constexpr size_t MT_M = 16, MT_N = 16, MT_K = 32, TILES = 50, ITERS = 128;
  auto hardware = make_hardware(950);
  auto problem  = make_problem(MT_M, MT_N * TILES, MT_K * ITERS);
  problem.num_cus = 0;
  auto config     = make_config(MT_M, MT_N, MT_K);
  config.workspace_size            = std::numeric_limits<size_t>::max();
  config.workspace_size_per_elem_c = 0;

  const auto algo = origami::grid_selection_t::k_split_aware;

  SECTION("config.reduction_strategy selects the strategy when set") {
    config.reduction_strategy = origami::reduction_t::parallel;
    REQUIRE(origami::streamk::select_grid_size(problem, hardware, config, algo) == 250);
    config.reduction_strategy = origami::reduction_t::tree;
    REQUIRE(origami::streamk::select_grid_size(problem, hardware, config, algo) == 200);
  }

  SECTION("an unset strategy behaves like tree in the public select_grid_size()") {
    // select_reduction() would pick parallel for this problem, but the public entry point
    // only honors config.reduction_strategy; none means "not parallel".
    REQUIRE(origami::streamk::select_reduction(problem, hardware, config, algo) ==
            origami::reduction_t::parallel);
    config.reduction_strategy = origami::reduction_t::none;
    REQUIRE(origami::streamk::select_grid_size(problem, hardware, config, algo) == 200);
  }

  SECTION("other algorithms ignore the reduction strategy") {
    for (auto a : {origami::grid_selection_t::number_of_cus, origami::grid_selection_t::min_resources,
                   origami::grid_selection_t::energy_aware,
                   origami::grid_selection_t::reduction_cost_aware,
                   origami::grid_selection_t::data_parallel}) {
      config.reduction_strategy = origami::reduction_t::parallel;
      const auto with_parallel  = origami::streamk::select_grid_size(problem, hardware, config, a);
      config.reduction_strategy = origami::reduction_t::tree;
      REQUIRE(origami::streamk::select_grid_size(problem, hardware, config, a) == with_parallel);
    }
  }
}

TEST_CASE("Origami streamk: compute_launch_parameters ignores a preset reduction_strategy",
          "[streamk]") {
  // compute_launch_parameters sizes the grid for the strategy select_reduction() picks and
  // reports that same strategy, whatever config.reduction_strategy was preset to.
  auto base                      = make_config(128, 128, 64);
  base.stream_k                  = 5;
  base.grid_selection            = origami::grid_selection_t::k_split_aware;
  base.workspace_size            = 1ull << 28;
  base.workspace_size_per_elem_c = 4;

  const auto launch = [](const origami::problem_t& p,
                         const origami::hardware_t& h,
                         origami::config_t c,
                         origami::reduction_t preset) {
    c.reduction_strategy = preset;
    return origami::gemm::compute_launch_parameters(p, h, c, c.grid_selection);
  };

  SECTION("preset parallel with a small K does not divide by zero") {
    const auto problem  = make_problem(1024, 1024, 64);
    const auto hardware = make_hardware(950);
    const auto expected = launch(problem, hardware, base, origami::reduction_t::none);
    REQUIRE(std::get<0>(expected) == origami::reduction_t::tree);
    REQUIRE(std::get<1>(expected) == 64);

    const auto result = launch(problem, hardware, base, origami::reduction_t::parallel);
    REQUIRE(result == expected);
  }

  SECTION("preset tree with a large K keeps the grid and reported strategy consistent") {
    const auto problem  = make_problem(1, 1, 65536);
    const auto hardware = make_hardware(942);
    const auto expected = launch(problem, hardware, base, origami::reduction_t::none);
    REQUIRE(std::get<0>(expected) == origami::reduction_t::parallel);
    REQUIRE(std::get<1>(expected) == 128);

    const auto result = launch(problem, hardware, base, origami::reduction_t::tree);
    REQUIRE(result == expected);
  }
}

TEST_CASE("Origami streamk: W4A16 on gfx1151 shares partial waves over the CUs",
          "[streamk][grid][w4a16]") {
  auto hw = make_hardware(950);
  hw.arch = origami::hardware_t::architecture_t::gfx1151;
  auto grid = [&](size_t m,
                  size_t n,
                  size_t mt_m,
                  size_t mt_n,
                  origami::data_type_t a_dtype,
                  size_t k   = 4096) {
    auto p    = make_problem(m, n, k);
    p.a_dtype = a_dtype;
    p.num_cus = 40;
    auto c    = make_config(mt_m, mt_n, 64);
    c.workspace_size            = std::numeric_limits<size_t>::max() / 2;
    c.workspace_size_per_elem_c = 4;
    return origami::streamk::select_grid_size(p, hw, c, origami::grid_selection_t::k_split_aware);
  };
  const auto i4 = origami::data_type_t::Int4;

  // 64 tiles on 40 CUs: one workgroup per CU sharing them, not 24 CUs with two.
  REQUIRE(grid(4096, 128, 64, 128, i4) == 40);
  // Tiles that already fill the CUs evenly stay data parallel.
  REQUIRE(grid(10240, 128, 64, 128, i4) == 160);
  // Token tiles of at most 48 stream weights: two workgroups per CU.
  REQUIRE(grid(4096, 32, 32, 32, i4) == 80);
  // Past five tiles per CU nothing is shared: 204 tiles run data parallel.
  REQUIRE(grid(13056, 128, 64, 128, i4) == 204);
  // Other A types keep the generic rule.
  REQUIRE(grid(4096, 128, 64, 128, origami::data_type_t::BFloat16) != 40);

  // At most a tile per CU: one workgroup per CU, the tiles' K split over all of
  // them ...
  REQUIRE(grid(1024, 128, 64, 128, i4) == 40);
  // ... unless K is short: 32 tiles (over half the CUs) with 64 K iterations run
  // data parallel, with 65 they split; 16 tiles split from 9.
  REQUIRE(grid(2048, 128, 64, 128, i4, 4160) == 40);
  REQUIRE(grid(2048, 128, 64, 128, i4, 4096) == 32);
  REQUIRE(grid(1024, 128, 64, 128, i4, 576) == 40);
  REQUIRE(grid(1024, 128, 64, 128, i4, 512) == 16);
  // Over five tiles per CU with at most 16 K iterations: data parallel, here where the
  // base choice gives the 32-wide token tiles two workgroups per CU.
  REQUIRE(grid(12928, 32, 64, 32, i4, 1024) == 202);
  REQUIRE(grid(12928, 32, 64, 32, i4, 1088) == 80);
}

TEST_CASE("Origami streamk: W4A16 on gfx1151 with at most a tile per CU",
          "[streamk][grid][w4a16]") {
  auto hw = make_hardware(950);
  hw.arch = origami::hardware_t::architecture_t::gfx1151;
  auto grid = [&](size_t m, size_t mt_m, int waves, size_t workspace = 0,
                  origami::data_type_t a_dtype = origami::data_type_t::Int4) {
    auto p    = make_problem(m, 256, 4096);
    p.a_dtype = a_dtype;
    p.num_cus = 40;
    auto c    = make_config(mt_m, 256, 64);
    c.workspace_size            = workspace ? workspace : std::numeric_limits<size_t>::max() / 2;
    c.workspace_size_per_elem_c = 4;
    c.tensile().wave_group_m    = waves / 2;
    c.tensile().wave_group_n    = 2;
    return origami::streamk::select_grid_size(p, hw, c, origami::grid_selection_t::k_split_aware);
  };
  // 4- and 8-wave workgroups: one per CU, the K of 10 or 16 tiles split over all. 32 tiles
  // (over half the CUs) with these 64 K iterations stay data parallel.
  REQUIRE(grid(640, 64, 4) == 40);
  REQUIRE(grid(1024, 64, 8) == 40);
  REQUIRE(grid(2048, 64, 8) == 32);
  // 16-wave workgroups have a CU each anyway: data parallel.
  REQUIRE(grid(2048, 64, 16) == 32);
  REQUIRE(grid(1536, 64, 16) == 24);
  REQUIRE(grid(1024, 64, 16) == 16);
  // Partial tiles that do not fit in the workspace: data parallel.
  REQUIRE(grid(1024, 64, 8, 1) == 16);
}

TEST_CASE("Origami streamk: the W4A16 grid needs a bf16/fp16 MI type",
          "[streamk][grid][w4a16]") {
  // The grid rule and the W4A16 latency model share is_w4a16(): an
  // int4-A problem on gfx1151 with another MI type (W4A8, say) gets neither.
  auto hw = make_hardware(950);
  hw.arch = origami::hardware_t::architecture_t::gfx1151;
  auto grid = [&](origami::data_type_t a_dtype, origami::data_type_t mi_dtype) {
    auto p     = make_problem(256, 256, 4096);
    p.a_dtype  = a_dtype;
    p.mi_dtype = mi_dtype;
    p.num_cus  = 40;
    auto c     = make_config(64, 256, 64);
    c.workspace_size            = std::numeric_limits<size_t>::max() / 2;
    c.workspace_size_per_elem_c = 4;
    c.tensile().wave_group_m    = 2;
    c.tensile().wave_group_n    = 2;
    return origami::streamk::select_grid_size(p, hw, c, origami::grid_selection_t::k_split_aware);
  };
  using dt = origami::data_type_t;
  // 4 tiles of 4-wave workgroups: the W4A16 rule splits their K over all 40 CUs.
  REQUIRE(grid(dt::Int4, dt::BFloat16) == 40);
  REQUIRE(grid(dt::Int4, dt::Half) == 40);
  // With an int8 MI it is not W4A16: the generic grid, as for a bf16 problem.
  REQUIRE(grid(dt::Int4, dt::Int8) == grid(dt::BFloat16, dt::BFloat16));
  REQUIRE(grid(dt::Int4, dt::Int8) != 40);
}

TEST_CASE("Origami streamk: W4A16 on gfx1151 runs data parallel when its last wave wastes little",
          "[streamk][grid][w4a16]") {
  auto hw = make_hardware(950);
  hw.arch = origami::hardware_t::architecture_t::gfx1151;
  auto grid = [&](size_t m, size_t n, size_t mt_m, size_t mt_n, int waves) {
    auto p    = make_problem(m, n, 4096);
    p.a_dtype = origami::data_type_t::Int4;
    p.num_cus = 40;
    auto c    = make_config(mt_m, mt_n, 64);
    c.workspace_size            = std::numeric_limits<size_t>::max() / 2;
    c.workspace_size_per_elem_c = 4;
    c.tensile().wave_group_m    = waves / 2;
    c.tensile().wave_group_n    = 2;
    return origami::streamk::select_grid_size(p, hw, c, origami::grid_selection_t::k_split_aware);
  };

  // 192 tiles of 96x256 (4.8 per CU, 5 waves): data parallel.
  REQUIRE(grid(1536, 3072, 96, 256, 8) == 192);
  // 168 tiles (4.2 per CU): the last wave is mostly idle, so one workgroup per CU.
  REQUIRE(grid(1344, 3072, 96, 256, 8) == 40);
  // 148 tiles (3.7 per CU): shared with 8-wave workgroups, data parallel with
  // 16-wave ones.
  REQUIRE(grid(37888, 160, 256, 160, 8) == 40);
  REQUIRE(grid(37888, 160, 256, 160, 16) == 148);
  // One row of 32-wide token tiles shares 192 tiles (4.8 per CU) over two
  // workgroups per CU; with two rows, or 768 tiles in one row, data parallel.
  REQUIRE(grid(6144, 32, 32, 32, 8) == 80);
  REQUIRE(grid(3072, 64, 32, 32, 8) == 192);
  REQUIRE(grid(24576, 32, 32, 32, 8) == 768);
}

TEST_CASE("Origami streamk: W4A16 on gfx1150 follows gfx1151's rules, without sharing tiles",
          "[streamk][grid][w4a16]") {
  auto grid = [&](origami::hardware_t::architecture_t arch, size_t m, size_t n, size_t mt_m,
                  size_t mt_n, int waves) {
    auto hw   = make_hardware(950);
    hw.arch   = arch;
    auto p    = make_problem(m, n, 4096);
    p.a_dtype = origami::data_type_t::Int4;
    p.num_cus = 16;
    auto c    = make_config(mt_m, mt_n, 64);
    c.workspace_size            = std::numeric_limits<size_t>::max() / 2;
    c.workspace_size_per_elem_c = 4;
    c.tensile().wave_group_m    = waves / 2;
    c.tensile().wave_group_n    = 2;
    return origami::streamk::select_grid_size(p, hw, c, origami::grid_selection_t::k_split_aware);
  };
  const auto gfx1150 = origami::hardware_t::architecture_t::gfx1150;
  const auto gfx1151 = origami::hardware_t::architecture_t::gfx1151;

  // 40 tiles on 16 CUs (2.5 per CU): with a MALL (gfx1151) they are shared over one
  // workgroup per CU; without one (gfx1150) the fixup of the shared tiles costs more than
  // data parallel's last wave.
  REQUIRE(grid(gfx1151, 2560, 128, 64, 128, 8) == 16);
  REQUIRE(grid(gfx1150, 2560, 128, 64, 128, 8) == 40);
  // 8 tiles of 8-wave workgroups (half the CUs): both split their K over all the CUs.
  REQUIRE(grid(gfx1151, 512, 128, 64, 128, 8) == 16);
  REQUIRE(grid(gfx1150, 512, 128, 64, 128, 8) == 16);
  // 16-wave workgroups fill a CU on both: data parallel.
  REQUIRE(grid(gfx1150, 512, 128, 64, 128, 16) == 8);
}
