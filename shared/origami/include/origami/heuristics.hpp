/*******************************************************************************
 *
 * MIT License
 *
 * Copyright 2026 AMD ROCm(TM) Software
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

#pragma once

#include <functional>
#include <optional>
#include <string_view>
#include <unordered_map>

#include "origami/hardware.hpp"
#include "origami/math.hpp"
#include "origami/types.hpp"
#include "origami/origami_export.h"

namespace origami {
/**
 * @brief Default values for heuristic parameters.
 * Centralized location for all default constants.
 */
struct heuristic_defaults_t {
  // Latency Component Weights
  static constexpr double WEIGHT_TILE_TOTAL    = 1.0;
  static constexpr size_t CACHE_LINE_BYTES       = 128;
  static constexpr size_t DRAM_SECTOR_BYTES      = 64;
  // gfx1250: aligned block DRAM reads and L2 misses move.
  static constexpr size_t GFX1250_DRAM_BLOCK_BYTES = 256;
  static constexpr size_t LDS_XFER_BYTES         = 128;
  static constexpr double KERNEL_LAUNCH_OVERHEAD = 4.5 * 2200.0;
  static constexpr double POSTGSU_KERNEL_LAUNCH_OVERHEAD = 1.6 * 2200.0;
  static constexpr size_t POSTGSU_THREADS_PER_WG = 256;

  // Empirical Constants
  static constexpr double L2_AMP_CEILING_BATCHED = 0.9;
  static constexpr double L2_AMP_CEILING_K_SPLIT = 0.4;
  // Vector-ALU instructions charged per edge-store bounds check and per AccVGPR read;
  // fractional because they absorb overlap with other work.
  static constexpr double EPILOGUE_VALU_INSTS_PER_BOUNDS_CHECK = 1.25;
  static constexpr double EPILOGUE_VALU_INSTS_PER_ACC_READ     = 0.25;
  static constexpr size_t EPILOGUE_BYTES_PER_VECTORIZED_STORE  = 16;  // buffer_store_dwordx4
  static constexpr double EPILOGUE_NONSWAP_STORE_TRAFFIC       = 1.5;
  static constexpr size_t EPILOGUE_WORKSPACE_BYTES_PER_ELEM    = 4;
  static constexpr double EPILOGUE_SALU_OVERHEAD               = 35.0;
  static constexpr double L_BARRIER                            = 100.0;
  static constexpr double EPILOGUE_L_SMEM       = 1900.0;  // s_load_dword(glc) cross-XCD flag poll
  static constexpr size_t POSTGSU_COMPUTE_BYTES = 4;       // workspace partials stored as f32

  // Main Loop Efficiency
  static constexpr double MAIN_LOOP_EFFICIENCY = 1.0;

  // TF32 Emulation Constants
  static constexpr double TF32_ARITH_INTENSITY_THRESHOLD = 1000.0;

  // Model tuning constants (relocated from gemm.cpp)
  static constexpr double TARGET_WG_SLOTS_PER_CU       = 2.0;
  static constexpr double K_ITER_LOOP_OVERHEAD         = 500.0;
  /// gfx115x (RDNA3.5): slope of the loop-skeleton time (WMMA, loads, stores and LDS
  /// removed) over K-iterations, fit on 14 shipped gfx1150/gfx1151 kernels.
  static constexpr double GFX115X_K_ITER_LOOP_OVERHEAD = 120.0;
  static constexpr double BATCHED_FILL_ITER_TARGET     = 4.0;
  static constexpr double BATCHED_FILL_PENALTY         = 4.0;
  static constexpr double TAIL_WASTE_PENALTY           = 4.0;
  static constexpr double OVERSIZE_WASTE_WEIGHT        = 3.0;
  static constexpr double M_EDGE_PENALTY               = 2.0;
  static constexpr size_t SUBMI_GEMV_K_MIN             = 256;
  static constexpr double EPILOGUE_OCC_SATURATION      = 2.0;
  static constexpr double SCALAR_STORE_EXPOSED_PENALTY = 4.0;

  // gfx1250 (CDNA5) constants, read only where hardware.is_cdna5().  Each is a hardware fact or
  // comes from a microbenchmark of the one mechanism it describes (named with it).
  //
  // Units: the model works in engine-clock cycles, so every time is in cycles (_CLK) and every
  // rate in bytes per cycle (_B_PER_CLK), like the generic constants above.  The microbenchmarks
  // report wall time on a 2.4 GHz engine clock / 1.9 GHz memory clock part; each value is written
  // as <measured ns> * 2.4 or <measured B/ns> / 2.4 so the measured number stays visible, with the
  // cycle value in the comment.  Nothing here is rescaled by hardware_t::compute_clock_ghz.

  /// Tensor-DMA row service rate of one WGP from L2, B/clk, and the minimum bytes a row costs: a
  /// row narrower than the 256 B block L2 serves still costs a whole block.
  static constexpr double GFX1250_TDM_L2_ROW_B_PER_CLK = 557.0 / 2.4;  // 232.08 B/clk (557 B/ns)
  /// Tensor-DMA row service rate of one WGP from DRAM, B/clk; a row costs at least one 256 B DRAM
  /// block (fitted to a tensor-DMA bandwidth microbenchmark, q fixed at the block).
  static constexpr double GFX1250_TDM_DRAM_ROW_B_PER_CLK = 420.0 / 2.4;  // 175.0 B/clk (420 B/ns)
  /// Soft-minimum sharpness of the WGPs' tensor-DMA rate against the L2 peak (same fits; the DRAM peak is met
  /// in a hard minimum, which fits the sweep as well).
  static constexpr double GFX1250_TDM_L2_SHARPNESS   = 3.30;
  /// Fixed time of one wave's epilogue store instruction, cycles.
  static constexpr double GFX1250_STORE_INST_CLK = 14.31 * 2.4;  // 34.344 clk (14.31 ns)
  /// Store bandwidth of one wave's instruction stream, B/clk.
  static constexpr double GFX1250_STORE_WAVE_B_PER_CLK = 29.2 / 2.4;  // 12.167 B/clk (29.2 B/ns)
  /// Store bandwidth one WGP's waves share, B/clk.
  static constexpr double GFX1250_STORE_WGP_B_PER_CLK = 216.0 / 2.4;  // 90.0 B/clk (216 B/ns)
  /// Device store bandwidth ceiling, B/clk, and the soft-minimum sharpness it is met with.
  static constexpr double GFX1250_STORE_PEAK_B_PER_CLK = 20950.0 / 2.4;  // 8729.2 B/clk (20950 B/ns)
  static constexpr double GFX1250_STORE_SHARPNESS      = 2.17;
  /// Bytes landing in LDS with multicast and the cluster barrier over those without, two
  /// tensor loads in flight per wave: L2-resident 37.1 / 32.7 TB/s, DRAM-streaming 17.2 /
  /// 22.2 TB/s (multicast microbenchmark, 4x4 clusters of MT 128, DU 64).
  static constexpr double GFX1250_MULTICAST_L2_GAIN   = 37.1 / 32.7;
  static constexpr double GFX1250_MULTICAST_DRAM_GAIN = 17.2 / 22.2;
  /// WGPs of the part hardware_t::mem_bw_per_wg_coefficients was fit on; compute_mem_bw_from_
  /// occupancy rescales the active CU count by this over the part's N_CU.
  static constexpr double GFX1250_BW_FIT_WGPS = 256.0;
  /// Non-SourceSwap D store (fitted to a store-layout microbenchmark): a wave32 16x16 WMMA accumulator
  /// stored with 16 B lanes writes 32 B (COLUMN_BYTES) into each of 16 columns per instruction.  Extra time of such
  /// an instruction over the SourceSwap one, cycles, and the device ceiling it reaches, B/clk, for TemporalHintD
  /// RT / NT.
  static constexpr double GFX1250_NONSWAP_STORE_COLUMN_BYTES     = 32.0;
  static constexpr double GFX1250_NONSWAP_STORE_EXTRA_CLK_RT     = 61.4 * 2.4;    // 147.36 clk (61.4 ns)
  static constexpr double GFX1250_NONSWAP_STORE_EXTRA_CLK_NT     = 152.3 * 2.4;   // 365.52 clk (152.3 ns)
  static constexpr double GFX1250_NONSWAP_STORE_PEAK_B_PER_CLK_RT = 4674.0 / 2.4;  // 1947.5 B/clk (4674 B/ns)
  static constexpr double GFX1250_NONSWAP_STORE_PEAK_B_PER_CLK_NT = 1432.0 / 2.4;  // 596.67 B/clk (1432 B/ns)
  /// Sustained DRAM read bandwidth (B/clk) the GFX1250_*STORE_PEAK ceilings were measured at; the
  /// store model scales the ceilings by the part's DRAM peak (hardware_t::mem3_perf_ratio, B/clk)
  /// over this.
  static constexpr double GFX1250_STORE_REF_DRAM_B_PER_CLK = 17130.0 / 2.4;  // 7137.5 B/clk (17130 B/ns)
  /// Load-to-use latency of a DRAM access (single-wave pointer chase), cycles.
  static constexpr double GFX1250_DRAM_LATENCY_CLK = 180.0 * 2.4;  // 432 clk (180 ns)
  /// Load-to-use latency of an L2 hit, cycles.
  static constexpr double GFX1250_L2_LATENCY_CLK = 125.0 * 2.4;  // 300 clk (125 ns)
  /// Dependent LDS read latency in cycles the matrix pipe must cover.
  static constexpr double GFX1250_LDS_READ_LATENCY_CLK = 70.0;
  /// Per-lane vector loads (one 16 B load per lane in flight): one WGP's ceiling and the device's
  /// L2-resident peak, B/clk (bandwidth microbenchmark).
  static constexpr double GFX1250_LANE_LOAD_WGP_B_PER_CLK = 91.0 / 2.4;     // 37.917 B/clk (91 B/ns)
  static constexpr double GFX1250_LANE_LOAD_L2_B_PER_CLK  = 21100.0 / 2.4;  // 8791.7 B/clk (21100 B/ns)
  /// StreamK in-kernel linear fixup: time per partial that does not depend on its size (the owner's flag
  /// poll, flag reset, barrier and read set-up), cycles, with the partial's bytes read at
  /// GFX1250_LANE_LOAD_WGP_B_PER_CLK (StreamK fixup microbenchmark: 1.52 +- 0.07 us over 31 kernels,
  /// F = 2..4; no separate peer-release time was found).
  static constexpr double GFX1250_SK_FIXUP_HANDSHAKE_CLK = 1520.0 * 2.4;  // 3648 clk (1520 ns)
  /// Loaded tensor-DMA load latency, lat0 + c x device throughput: cycles and cycles per (B/clk) of device
  /// throughput, from L2 and from DRAM (fitted to a tensor-DMA bandwidth microbenchmark with the 256 B row minimum;
  /// measured as ns and ns per TB/s; 1 TB/s = 1000 B/ns, so ns per TB/s x 2.4^2 / 1000 = clk per B/clk).
  static constexpr double GFX1250_TDM_L2_LAT0_CLK        = 216.9 * 2.4;                // 520.56 clk (216.9 ns)
  static constexpr double GFX1250_TDM_L2_LAT_CLK_PER_BPC = 1.076 * 2.4 * 2.4 / 1000.0;  // 0.00619776 (1.076 ns per TB/s)
  static constexpr double GFX1250_TDM_DRAM_LAT0_CLK        = 630.6 * 2.4;                // 1513.44 clk (630.6 ns)
  static constexpr double GFX1250_TDM_DRAM_LAT_CLK_PER_BPC = 18.35 * 2.4 * 2.4 / 1000.0;  // 0.105696 (18.35 ns per TB/s)
  /// Interval between back-to-back kernel launches on one stream, cycles, for 1 to 1024 workgroups
  /// (kernel-launch microbenchmark).  Host / driver time, not clocked by the engine.
  static constexpr double GFX1250_KERNEL_LAUNCH_CLK = 2080.0 * 2.4;  // 4992 clk (2080 ns)
  /// TH_LOAD_NT tensor loads of rows narrower than the 256 B DRAM block: the block's other part is refetched with
  /// probability 1 / (1 + (D0 / D)^n) when D bytes of tensor-DMA traffic reach the device between the two uses
  /// (D0 in MiB; fitted to a tensor-DMA stride microbenchmark).
  static constexpr double GFX1250_TDM_NT_REFETCH_D0_MIB = 34.2;
  static constexpr double GFX1250_TDM_NT_REFETCH_N      = 1.6;
  /// Extra time of one wave's edge-path store instruction over the full-width store, measured inside real BF16 TN
  /// kernels (AdaptiveGemm twins on M-remainder grids), cycles: M-edge path by lane bytes
  /// (2, 4, 8, 16 B), and the full-width N-only edge path.
  static constexpr double GFX1250_EDGE_STORE_EXTRA_CLK_2B  = 94.8 * 2.4;  // 227.52 clk (94.8 ns)
  static constexpr double GFX1250_EDGE_STORE_EXTRA_CLK_4B  = 71.2 * 2.4;  // 170.88 clk (71.2 ns)
  static constexpr double GFX1250_EDGE_STORE_EXTRA_CLK_8B  = 47.6 * 2.4;  // 114.24 clk (47.6 ns)
  static constexpr double GFX1250_EDGE_STORE_EXTRA_CLK_16B = 33.7 * 2.4;  // 80.88 clk (33.7 ns)
  static constexpr double GFX1250_EDGE_STORE_EXTRA_CLK_N   = 38.6 * 2.4;  // 92.64 clk (38.6 ns)
  /// Soft-maximum sharpness of a TDM + LDS-read + WMMA K-loop's memory and math times, L2-resident and
  /// DRAM-streaming (fitted to a K-loop microbenchmark).
  static constexpr double GFX1250_KLOOP_L2_OVERLAP   = 1.93;
  static constexpr double GFX1250_KLOOP_DRAM_OVERLAP = 1.73;
  /// Fixed cost of one K-iteration (two barriers, tensor waits, TDM issue), cycles: intercept of a K-loop DepthU
  /// sweep for 4 waves, which nearly all gfx1250 library kernels use (8 waves measured 314 clk).
  /// The microbenchmark intercept alone is 207 clk; the value used is refit on the 145-size N-sweep (see
  /// GFX1250_FIT_* below).
  static constexpr double GFX1250_KITER_FIXED_CLK = 263.43924868273393;
  /// v_wmma_f32_16x16x32_bf16 issue interval per SIMD with 1, 2 and 4 waves on the SIMD, cycles at the engine
  /// clock (WMMA-rate microbenchmark, independent accumulators).
  static constexpr double GFX1250_WMMA_BF16_CLK = 10.1;  // 1 wave per SIMD; 2 / 4 waves measured 7.5 / 6.05
  /// Most workgroups per WGP the co-residency law was measured for (1..4 workgroups per WGP).
  static constexpr double GFX1250_MAX_MEASURED_RESIDENT_WGS = 4.0;
  /// K-loop slowdown of a multicast cluster over its exact 1x1 twin beyond the microbenchmarked multicast model:
  /// 1 + lambda x k / (k + K0) for k K-iterations, lambda by workgroups along the cluster's larger axis (2, 4, 8)
  /// (fitted to real BBS TN kernels on synthetic shapes).
  /// Model-relative: measured / predicted cluster-to-twin ratio of this model without the term, so it is refitted
  /// from the stored ratios after any change of the K-loop model (here: against the issue/wait-recurrence stall;
  /// rms log 0.140 over 768 cases; K0 = 64 is the last value of the fit's grid, 48 fits equally).
  static constexpr double GFX1250_CLUSTER_LOCKSTEP_2  = 0.132;
  static constexpr double GFX1250_CLUSTER_LOCKSTEP_8  = 0.624;
  static constexpr double GFX1250_CLUSTER_LOCKSTEP_K0 = 64.0;
  /// Rate at which a WGP's tail loop (K % DepthU != 0, including K < DepthU) moves the whole DepthU window of A and
  /// B, B/clk, with every WGP busy (measured as K = n DU + 8 / + 32 vs n DU).
  static constexpr double GFX1250_TAIL_WINDOW_B_PER_CLK = 66.8 / 2.4;  // 27.833 B/clk (66.8 B/ns)
  /// Odd K (A and B rows not 4 B aligned): extra time per tile, a constant plus a part per K-iteration, cycles per
  /// KiB of the DepthU window (measured as K = n DU + 1 vs n DU and K = 1).
  static constexpr double GFX1250_ODD_K_CLK_PER_KIB      = 92.0 * 2.4;  // 220.8 clk/KiB (92.0 ns/KiB)
  static constexpr double GFX1250_ODD_K_CLK_PER_KIB_ITER = 26.9 * 2.4;  // 64.56 clk/KiB (26.9 ns/KiB)
  /// Cost outside the K-loop that the tile model leaves out, in cycles, as a constant plus growth per KiB of the
  /// output tile and per KiB of one K-iteration of A and B.  Per tile round (slope of time vs tile
  /// rounds of real kernels; the constant fits ~0) and once per kernel (one-wave
  /// intercepts less one round).  The per-kernel cost also grows per doubling of CUOccupancy (measured with one WG
  /// per WGP; the mechanism is not isolated).  Model-relative (measured minus this model with every fixed term at
  /// zero): refitted against the issue/wait-recurrence stall, which moves the model's one-wave intercepts (per
  /// kernel rms 2.4 us, n 405); the per-round fit (K = 1 and K = DU slopes, rms 2.6 us, n 162) is unchanged by it.
  static constexpr double GFX1250_KERNEL_FIXED_CLK              = 569.0 * 2.4;  // 1365.6 clk (569 ns)
  static constexpr double GFX1250_KERNEL_FIXED_CLK_PER_KIB_D    = 28.1 * 2.4;   // 67.44 clk/KiB (28.1 ns/KiB)
  static constexpr double GFX1250_KERNEL_FIXED_CLK_PER_KIB_OP   = 6.7 * 2.4;    // 16.08 clk/KiB (6.7 ns/KiB)
  static constexpr double GFX1250_KERNEL_FIXED_CLK_PER_LOG2_OCC = 680.0 * 2.4;  // 1632 clk (680 ns)
  static constexpr double GFX1250_TILE_FIXED_CLK_PER_KIB_D    = 15.2 * 2.4;  // 36.48 clk/KiB (15.2 ns/KiB)
  static constexpr double GFX1250_TILE_FIXED_CLK_PER_KIB_OP   = 16.8 * 2.4;  // 40.32 clk/KiB (16.8 ns/KiB)

  /// gfx1250 refit of the model's relative-cost constants on the measured top-30 candidates of the 145-size
  /// (5 shapes x N = 64..512) bf16 TN N-sweep (centered objective, all data).  The fit
  /// was made on the base model without the gfx1250 terms, so the values that are multipliers on a model
  /// term are applied as such (1.0 = unchanged): the K-iteration fixed cost (GFX1250_KITER_FIXED_CLK
  /// above) and the 6-XCD peaks (hardware.hpp) are changed in place.
  /// Scale of the L2 / DRAM read times (L_mem, L2 cycles, DRAM cycles and the floor).
  static constexpr double GFX1250_FIT_MEM_SCALE = 1.1005829744282523;
  /// Scale of the per-K-iteration compute time L_compute (WMMA issue, LDS-read exposure).
  static constexpr double GFX1250_FIT_COMPUTE_SCALE = 0.7766234901999738;
  /// Scale of the load-to-use latencies of the K-loop (L2 and DRAM, flat and tensor-DMA loaded).
  static constexpr double GFX1250_FIT_LATENCY_SCALE = 0.821273602515649;
  /// Epilogue 1/occupancy exposure max(1, S / resident WGs per CU): fitted S, and the S (= EPILOGUE_OCC_SATURATION)
  /// of the base model it was fitted against.  The gfx1250 model has no such factor (it is 1), so the fit is
  /// applied as its ratio, max(1, S_fit / occ) / max(1, S_dev / occ).
  static constexpr double GFX1250_FIT_EPILOGUE_OCC_SATURATION     = 2.5326976116052373;
  static constexpr double GFX1250_FIT_EPILOGUE_OCC_SATURATION_DEV = 2.0;

  /// Per-K-iteration loop bookkeeping (branch / counter / barrier) for an architecture.
  static constexpr double k_iter_loop_overhead(hardware_t::architecture_t arch) noexcept {
    switch (arch) {
      case hardware_t::architecture_t::gfx1150:
      case hardware_t::architecture_t::gfx1151:
      case hardware_t::architecture_t::gfx1152:
      case hardware_t::architecture_t::gfx1153: return GFX115X_K_ITER_LOOP_OVERHEAD;
      default: return K_ITER_LOOP_OVERHEAD;
    }
  }

  /// gfx1151: round trip of one K-iteration's global loads that hit the caches, in compute
  /// cycles (it tracks the shader clock).  Fitted to memory-only kernel timings
  /// (tests/test_gemm.cpp, gfx1151 L_mem reference).
  static constexpr double GFX1151_LOAD_LATENCY_CYCLES = 1050.0;
  /// gfx1150: the same round trip, fitted to the W4A16 dot2 kernels (one wave per workgroup, 8 to
  /// 16 workgroups per CU) on 1 to 5 token shapes that DRAM does not bound; 850 to 1250 fit
  /// alike, and so does the gfx1151 value on the gfx1151 timings of those kernels.
  static constexpr double GFX1150_LOAD_LATENCY_CYCLES = 1050.0;

  /// Round trip of one K-iteration's global loads of a workgroup, in compute cycles; 0 where it
  /// has not been measured.
  static constexpr double load_latency_cycles(hardware_t::architecture_t arch) noexcept {
    switch (arch) {
      case hardware_t::architecture_t::gfx1151: return GFX1151_LOAD_LATENCY_CYCLES;
      case hardware_t::architecture_t::gfx1150: return GFX1150_LOAD_LATENCY_CYCLES;
      default: return 0.0;
    }
  }

  /// Soft-maximum sharpness with which the memory and the compute time of a K loop overlap; 0
  /// where they overlap fully (the loop takes the larger of the two).
  /// gfx1150 [MEASURED]: the eight 8-wave W4A16 kernels with 8 workgroups (each alone on a WGP,
  /// on its four SIMDs) against 16 (two per WGP), one tile each, K 3968 and 8064: alone a
  /// workgroup is 1.65 to 1.9x faster, not 2x, because its memory time, which does not shrink,
  /// is then half or more of its compute.  A sharpness of 3 gives both launches within 7% (a
  /// plain maximum has the 16 right and the 8 6 to 22% under), and brings the per-kernel
  /// campaigns from 0.90 to 0.93 of measured to 0.97 to 0.99; 2.5 to 4 fit alike.
  /// gfx1151: the same measurement gives 1.9 to 2.1x and the plain maximum is within 7% on
  /// both launches (its memory is three times faster, behind a MALL): full overlap.
  static constexpr double GFX1150_KLOOP_OVERLAP = 3.0;
  static constexpr double kloop_overlap_sharpness(hardware_t::architecture_t arch) noexcept {
    return arch == hardware_t::architecture_t::gfx1150 ? GFX1150_KLOOP_OVERLAP : 0.0;
  }

  /// Rate at which the kernels of a device without a MALL store their output, in GB/s of the
  /// output's bytes; 0 where it is not measured (the store then goes at the DRAM rate of the
  /// sectors it touches).
  /// gfx1150 [MEASURED]: 2560 rows x 256 to 4096 tokens (an output of 1.3 to 21 MB) at K 64 and
  /// 256, seven tile kernels of 128 and 256 columns at one workgroup per tile: the kernel time
  /// is linear in the tokens and the same for every kernel, 0.075 to 0.082 us per token at
  /// K 64 and 0.136 to 0.150 at K 256, which leaves 0.055 us per token (5120 B) that does not
  /// depend on K: 93 GB/s.  The model had 0.146 (the sectors of the stores, twice the bytes,
  /// at the 70 GB/s of its DRAM).
  static constexpr double GFX1150_OUTPUT_STORE_GB_PER_S = 93.0;
  static constexpr double output_store_gb_per_s(hardware_t::architecture_t arch) noexcept {
    return arch == hardware_t::architecture_t::gfx1150 ? GFX1150_OUTPUT_STORE_GB_PER_S : 0.0;
  }

  /// Time a workgroup spends on a tile outside its K loop (argument and address set-up,
  /// reduction and store), in compute cycles; 0 where it has not been measured.  Fitted to the
  /// same dot2 kernel timings as the round trip above: the time left at zero K iterations.
  static constexpr double GFX1151_TILE_SETUP_CYCLES = 3500.0;
  static constexpr double GFX1150_TILE_SETUP_CYCLES = 5000.0;
  static constexpr double tile_setup_cycles(hardware_t::architecture_t arch) noexcept {
    switch (arch) {
      case hardware_t::architecture_t::gfx1150: return GFX1150_TILE_SETUP_CYCLES;
      case hardware_t::architecture_t::gfx1151: return GFX1151_TILE_SETUP_CYCLES;
      default: return 0.0;
    }
  }

  /// Compute clock at which the architecture runs a kernel of matrix instructions, in GHz; 0
  /// where it runs it at the clock the device reports.  gfx1150 and gfx1151 report their
  /// maximum (2.9 GHz) and run WMMA kernels at 2.1: the time per K iteration of 44 W4A16 WMMA
  /// kernels in the compute-bound regime gives 16 x 2.9 / 22 cycles per WMMA on both, the
  /// gfx1151 WMMA roofline (43 TFLOP/s) gives the same, and the shader clock read on a gfx1151
  /// stays near 2.3 GHz under a WMMA kernel and reaches 2.9 under a dot2 one.  The cycle
  /// constants of these architectures (MI table, loop skeleton, load round trip) are cycles of
  /// the clock the kernel runs at.
  static constexpr double GFX115X_MATRIX_CLOCK_GHZ = 2.1;
  static constexpr double matrix_kernel_clock_ghz(hardware_t::architecture_t arch) noexcept {
    switch (arch) {
      case hardware_t::architecture_t::gfx1150:
      case hardware_t::architecture_t::gfx1151: return GFX115X_MATRIX_CLOCK_GHZ;
      default: return 0.0;
    }
  }

  /// Whether the terms of the tile model were checked on the architecture against kernels
  /// timed one by one, with the per-workgroup costs above measured as what one workgroup waits
  /// or spends.  The tile model then shares those costs among the workgroups resident on a CU,
  /// whose waits overlap, and charges a launched tile what it runs.  Elsewhere the costs are
  /// charges fitted per tile, with the corrections fitted along with them, and stay as they are.
  static constexpr bool has_measured_tile_terms(hardware_t::architecture_t arch) noexcept {
    return load_latency_cycles(arch) > 0.0;
  }
};

/**
 * @brief W4A16 (int4 A dequantized to a bf16/fp16 MI type) on gfx1150 and gfx1151: what the
 *        tile model has to know about the kernels.
 *
 * The two architectures run the same kernels on the same ISA, so every constant that describes
 * the kernels is the same on both.  What differs is read from hardware_t (CUs, SIMDs per CU,
 * MALL, memory rates, per-workgroup costs) and from the kernel's CUOccupancy.  None of the
 * constants is fitted to the picks: [KERNEL] marks a property of the kernels of the set, counted
 * in them, and [MEASURED] a rate timed on the device.
 */
struct w4a16_params_t {

  // --- Tile latency model ---
  // Instructions a K iteration issues on the SIMDs other than the matrix instruction, per
  // weight of a lane, counted in the kernels' K loops (the model does not see the zero point
  // and takes the middle of the kernels with and without it).  The WMMA kernels dequantize
  // into LDS: VALU (bf16 3.50 and 3.94, fp16 2.25 and 2.48), LDS reads and writes (0.6 to 1.0)
  // and global loads (0.2 to 0.3).  The dot2 kernels dequantize into registers: VALU other
  // than the dot2 (bf16 2.05 and 3.10, fp16 2.19 and 2.34).
  static constexpr double BF16_DEQUANT_VALU_PER_ELEM      = 4.7;  // [KERNEL]
  static constexpr double F16_DEQUANT_VALU_PER_ELEM       = 3.4;  // [KERNEL]
  static constexpr double BF16_DOT2_DEQUANT_VALU_PER_ELEM = 2.6;  // [KERNEL]
  static constexpr double F16_DOT2_DEQUANT_VALU_PER_ELEM  = 2.3;  // [KERNEL]

  // Stream-K fixup (Components/StreamK.py, linear reduction): the workgroup that owns a tile
  // waits for the flag of each other workgroup that worked on it, loads that workgroup's whole
  // MT_M x MT_N f32 partial from the workspace and adds it, one partial after another.
  // [MEASURED] on a gfx1151: one tile split over 2 to 6 workgroups with the same K each (so the
  // K loops do not change), seven kernels of 4, 8 and 16 waves and partials of 2 to 197 KB:
  // the kernel grows per partial by 0.3 us for 2 KB, 1.6 for 98 KB, 3.2 for 197 KB, whatever
  // part of the tile lies inside the problem: the bytes at 69 GB/s, on top of the flag poll.
  // The poll is a load that goes to memory, charged as a load round trip: with the CUs shared
  // a partial of 2 KB costs 0.4 to 0.65 us (80 and 40 workgroups of 32x16x128 as 2 to 40
  // splits per tile, the same K each), 0.3 with the device idle.  (128x128x64 and 160x128x64
  // loaded a partial 2 accumulators at a time, 32 and 40 serialized batches, and cost 3.7 and
  // 4.45 us per partial; their fixup now loads it in 2 to 4 batches and they are on the line:
  // 1.1 to 1.5 us.)
  // That is the owner's rate with the device idle.  With every CU busy the fixup is bound by
  // the device's memory instead, through which all the partials are stored and loaded (40
  // workgroups of 96x256x64, same K each: 20 tiles split in 2 take 15.6 us more than 40 whole
  // tiles, 10 split in 4 25.8, 5 split in 8 30: 2 to 3.4 MB of partials at 115 to 125 GB/s,
  // half the DRAM rate); that bound is computed from the hardware's bandwidth.
  static constexpr double SK_FIXUP_GB_PER_S       = 69.0;  // [MEASURED]
};

/**
 * @brief Device costs measured by named micro-benchmarks, for the counted kernel model.
 *
 * The counted model (gemm.cpp, compute_counted_latency) prices a TensileLite WMMA kernel as counts
 * of its instructions and bytes times the costs below.  No value here is fitted to GEMM kernel
 * timings.  Tags: [S] hardware specification, [M] measured once by the micro-benchmark named
 * (hand-written one-wave kernels, at the pinned clock), [C] counted in the generated kernel.
 * See projects/hipblaslt/docs/gemm-kernel-methodology.md.
 */
struct counted_costs_t {
  double pinned_clock_ghz;         ///< [S] clock the costs were measured at
  double wmma_ns;                  ///< [M] ub_wmma8: one WMMA 16x16x16 on a SIMD
  double valu_ns;                  ///< [M] ub_w24_valu: one vector ALU instruction, never hidden
  double mem_group_ns;             ///< [M] ub_w24_dsload: a memory-op group a WMMA does not hide
  double lds_load_ns;              ///< [M] ub_ldsl: SIMD time of one LDS load of 16 B per lane with 4 rows of the layout on a
                                   ///<     bank (1.9 ns per row on the same bank: 5.7 to 30.5 ns for 3 to 16 rows).  The kernels
                                   ///<     of a counted library must have such a layout (LdsPad 8 in TensileLite).  The LDS is
                                   ///<     one serial resource of the WGP (1.9 ns of WGP time per load at every load level).
  double lds_store_ns;             ///< [M] ub_ldsst: SIMD time of one LDS store of 16 B per lane (1.19 ns of WGP time)
  double row_segment_ns_64;        ///< [M] abl_glst (DepthU 32): SIMD time of the path global load -> LDS store per row
  double row_segment_ns_128;       ///<     segment of 64 B and of 128 B (DepthU 64); other lengths on the line through both
  double row_segment_page_alias;   ///< [M] abl_glst_pow2: factor on a row segment of an operand whose rows are a multiple of
                                   ///<     4096 B apart
  double overlap_waves_per_simd;   ///< [M] abl_occupancy: waves a SIMD must hold for a wave's loads to run under the others' WMMAs
  double dram_read_gb_per_s;       ///< [M] ub_stream_load8: DRAM read rate of the device
  double dram_store_gb_per_s;      ///< [M] ub_stream_store8: DRAM store rate of the device
  double dram_pow2_stride_gb_per_s;///< [M] ub_gather (stride a power of two >= 2048 B): DRAM read rate of rows that far apart
  double launch_floor_ns;          ///< [M] ub_disp: time of an empty kernel
  double simds_per_wgp;            ///< [S] SIMDs a workgroup's waves are spread over
  double epilogue_valu_per_reg;    ///< [C] vector ALU instructions per accumulator register in the store path (873 for the 96
                                   ///<     registers of a 4x3 block)
  double store_block_bytes;        ///< [M] abl_store_vw: bytes a store segment (16 rows of one output column x the store's vector
                                   ///<     width) costs at the DRAM store rate, however short it is
};
inline std::optional<counted_costs_t> counted_costs(hardware_t::architecture_t arch) noexcept {
  switch (arch) {
    case hardware_t::architecture_t::gfx1151:
      // gfx1151 at 2100 MHz (soft pin), LSF boards xconucstrhalo54/55/63/64/65, 2026-11-25/26.
      // Micro-benchmarks (hand-written kernels): WMMA 16.03 to 16.31 ns; v_xor 1.3 ns; ds_load group after a
      // WMMA 11.6 ns; LDS load 1.9 ns of WGP time per row of the layout on a bank (5.7, 7.6, 15.2, 30.5 ns
      // of SIMD time for 3, 4, 8, 16 rows); LDS store 1.19 ns of WGP time; DRAM read 236 to 241 GB/s; DRAM
      // store 218 to 223 GB/s; gather from DRAM at strides of 2048 to 32768 B 43 to 103 GB/s; empty kernel
      // 11.1 us (host launch path).
      // Ablations of 103 generated kernels (LdsPad 8) on 3840x768 and 2560x640:
      //  - abl_glst (no WMMA, no LDS loads): 1.51 ns of WGP time per row segment of 64 B, 1.76 ns per 128 B;
      //  - abl_ld (LDS loads only): 7.5 ns of SIMD time per load, as ub_ldsl;
      //  - abl_glst_pow2 (the same at K = 1024 to 8192 against K + 64): a row segment of the activations
      //    costs 1.88x (median of 408 points; 1.65 to 2.10 by stride) when their stride is a multiple of 4096 B;
      //  - abl_occupancy: 3 workgroups of 4 waves per WGP run at the WMMA rate, 2 are 16 to 24% slower;
      //  - abl_store_vw: the output is written at 203 / 113 / 49 GB/s by stores of 128 / 64 / 32 B segments.
      return counted_costs_t{2.1, 16.1, 1.3, 11.6, 7.6, 4.75, 6.04, 7.04, 1.88, 3.0, 238.0, 218.0, 60.0, 11100.0, 4.0, 9.1, 128.0};
    default:
      return std::nullopt;
  }
}

/// Whether the W4A16 terms apply to @p problem on @p hardware. The latency model and the
/// Stream-K launch grid both use it, so they apply together.
inline bool is_w4a16(const problem_t& problem, const hardware_t& hardware) {
  if (problem.a_dtype != data_type_t::Int4) return false;
  if (problem.mi_dtype != data_type_t::BFloat16 && problem.mi_dtype != data_type_t::Half) return false;
  switch (hardware.arch) {
    case hardware_t::architecture_t::gfx1150:
    case hardware_t::architecture_t::gfx1151:
      return true;
    default:
      return false;
  }
}

/**
 * @brief StreamK=5 hybrid-mode (SK3 static vs SK4 dynamic) selection thresholds.
 *
 * Fit to measured SK5 on(SK4)/off(SK3) sweeps on MI350X (gfx950); see
 * origami::streamk::select_hybrid_mode() for what each threshold gates and
 * why. Other architectures keep the static (SK3) sub-path until they are
 * tuned in a follow-up PR.
 */
struct streamk_hybrid_defaults_t {
  static constexpr size_t MIN_TILES_FOR_DYNAMIC                 = 480;
  static constexpr int MAX_OCCUPANCY_FOR_UNCONDITIONAL_DYNAMIC  = 3;
  static constexpr double TILES_PER_CU_THRESHOLD_HIGH_OCCUPANCY = 8.41;
  static constexpr size_t DYNAMIC_MAX_WGS_PER_CU                = 3;
};

/**
 * @brief Structure containing all trainable heuristic parameters.
 *
 * This structure consolidates all empirical constants and weights used in
 * the latency model, making them trainable and configuration-driven.
 */
struct ORIGAMI_EXPORT heuristic_params_t {
  // === Latency Component Weights ===
  double weight_tile_total = heuristic_defaults_t::WEIGHT_TILE_TOTAL;

  // === Main Loop Efficiency ===
  double main_loop_efficiency = heuristic_defaults_t::MAIN_LOOP_EFFICIENCY;

  // === Kernel Rejection ===
  /// When true, the kernel is rejected: its predicted latency is forced to the
  /// maximum so that rank_configs() drops it from selection entirely.
  bool reject = false;

  /**
   * @brief Merge this parameter set with another (for hierarchical lookup).
   * Only non-default values from 'other' override values in 'this'.
   */
  void merge_with(const heuristic_params_t& other);
};

/**
 * @brief Key structure for looking up heuristics in the unified map.
 *
 * This key captures all relevant characteristics that might affect
 * heuristic parameter selection. Fields can be wildcards (using optional).
 */
struct ORIGAMI_EXPORT heuristic_key_t {
  std::optional<hardware_t::architecture_t> arch;
  std::optional<data_type_t> a_dtype;
  std::optional<data_type_t> b_dtype;
  std::optional<data_type_t> mi_dtype;
  std::optional<transpose_t> a_transpose;
  std::optional<transpose_t> b_transpose;
  std::optional<size_t> mt_m;
  std::optional<size_t> mt_n;
  std::optional<size_t> mt_k;
  std::optional<bool> hand_optimized_main_loop;
  std::optional<bool> subtile;

  // For problem-size dependent heuristics
  std::optional<size_t> min_m;
  std::optional<size_t> max_m;
  std::optional<size_t> min_n;
  std::optional<size_t> max_n;
  std::optional<size_t> min_k;
  std::optional<size_t> max_k;

  /**
   * @brief Check if this key matches the given problem/hardware/config.
   * @return true if all specified fields match (wildcards match everything)
   */
  bool matches(const problem_t& problem, const hardware_t& hardware, const config_t& config) const;

  /**
   * @brief Get specificity score (number of non-wildcard fields).
   * Used for prioritizing more specific matches over general ones.
   */
  size_t specificity() const;
};

/**
 * @brief Key for hand-optimized kernels.
 *
 * Hand-optimized kernels such as CMS(Custom Main-loop Scheduling) kernels have fully specified
 * characteristics (arch, dtype, layout, MT sizes).
 */
struct hand_optimized_kernel_key_t {
  hardware_t::architecture_t arch;
  data_type_t mi_dtype;
  transpose_t a_transpose;
  transpose_t b_transpose;
  size_t mt_m;
  size_t mt_n;
  size_t mt_k;

  std::string to_string() const {
    return std::string(hardware_t::arch_enum_to_name(arch)) + "_" +
           origami::datatype_to_string(mi_dtype) + "_" +
           (a_transpose == transpose_t::T ? "T" : "N") +
           (b_transpose == transpose_t::T ? "T" : "N") + "_" + std::to_string(mt_m) + "x" +
           std::to_string(mt_n) + "x" + std::to_string(mt_k);
  }

  bool operator==(const hand_optimized_kernel_key_t& other) const {
    return arch == other.arch && mi_dtype == other.mi_dtype && a_transpose == other.a_transpose &&
           b_transpose == other.b_transpose && mt_m == other.mt_m && mt_n == other.mt_n &&
           mt_k == other.mt_k;
  }

  std::size_t hash() const {
    return math::hash_combine(static_cast<int>(arch),
                              static_cast<int>(mi_dtype),
                              static_cast<int>(a_transpose),
                              static_cast<int>(b_transpose),
                              mt_m,
                              mt_n,
                              mt_k);
  }
};

struct hand_optimized_kernel_key_hash {
  std::size_t operator()(const hand_optimized_kernel_key_t& k) const { return k.hash(); }
};

/**
 * @brief Unified heuristics database.
 *
 * This is the single source of truth for all heuristic parameters.
 * Maps from heuristic keys (problem characteristics) to parameter sets.
 *
 * @note Thread Safety:
 * - Singleton initialization is thread-safe (C++11 magic statics)
 * - lookup() is thread-safe for concurrent reads (const method)
 * - add_entry() is NOT thread-safe and should only be called during
 *   initialization (from constructor) before any concurrent access
 * - Do NOT call add_entry() after the singleton is initialized and
 *   multiple threads may be accessing the database
 */
class ORIGAMI_EXPORT heuristics_database_t {
 public:
  /**
   * @brief Lookup heuristic parameters for given problem/hardware/config.
   *
   * Performs hierarchical lookup:
   * 1. For hand-optimized kernels: O(1) hash map lookup
   * 2. For general heuristics: Linear search with specificity ordering
   * 3. Falls back to default parameters
   *
   * @param problem Problem definition
   * @param hardware Hardware characteristics
   * @param config Kernel configuration
   * @return heuristic_params_t Merged parameter set
   */
  heuristic_params_t lookup(const problem_t& problem,
                            const hardware_t& hardware,
                            const config_t& config) const;

  /**
   * @brief Add or update a heuristic entry.
   */
  void add_entry(const heuristic_key_t& key, const heuristic_params_t& params);

  /**
   * @brief Add or update a hand-optimized kernel efficiency entry.
   *
   * Writes directly to the fast lookup map. Intended for initialization only.
   */
  void add_hand_optimized_efficiency(hand_optimized_kernel_key_t key, double main_loop_efficiency);

  /**
   * @brief Return true if the database has a hand-optimized entry for the given (arch, dtype,
   * layout, MT).
   */
  bool has_hand_optimized_entry(hardware_t::architecture_t arch,
                                data_type_t mi_dtype,
                                transpose_t transA,
                                transpose_t transB,
                                size_t mt_m,
                                size_t mt_n,
                                size_t mt_k) const;

  /**
   * @brief Get the global heuristics database instance.
   */
  static heuristics_database_t& get_instance();

 private:
  heuristics_database_t();  // Private constructor for singleton

  // General heuristics storage (linear search)
  std::vector<std::pair<heuristic_key_t, heuristic_params_t>> entries_;

  // unordered_map for hand-optimized kernels
  std::
      unordered_map<hand_optimized_kernel_key_t, heuristic_params_t, hand_optimized_kernel_key_hash>
          hand_optimized_map_;

  heuristic_params_t default_params_;

  // Initialize with default heuristics
  void initialize_defaults();
};

/**
 * @brief Convenience function to get heuristic parameters.
 *
 * This is the main entry point that replaces compute_heuristic_weights().
 */
inline heuristic_params_t get_heuristic_params(const problem_t& problem,
                                               const hardware_t& hardware,
                                               const config_t& config) {
  return heuristics_database_t::get_instance().lookup(problem, hardware, config);
}

/**
 * @brief Helper to create a key for hand-optimized kernels
 */
ORIGAMI_EXPORT heuristic_key_t make_hand_optimized_kernel_key(hardware_t::architecture_t arch,
                                               data_type_t mi_dtype,
                                               transpose_t transA,
                                               transpose_t transB,
                                               size_t MT_M,
                                               size_t MT_N,
                                               size_t MT_K);

/**
 * @brief Helper to create a key for tile configuration.
 */
ORIGAMI_EXPORT heuristic_key_t make_tile_key(size_t MT_M,
                              size_t MT_N,
                              size_t MT_K,
                              std::optional<transpose_t> transA = std::nullopt,
                              std::optional<transpose_t> transB = std::nullopt);

/**
 * @brief Helper to create a key for architecture/datatype combination.
 */
ORIGAMI_EXPORT heuristic_key_t make_arch_dtype_key(hardware_t::architecture_t arch, data_type_t mi_dtype);

}  // namespace origami
