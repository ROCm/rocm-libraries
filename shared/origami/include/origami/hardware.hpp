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

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime.h>

#include "origami/types.hpp"
#include "origami/origami_export.h"

namespace origami {

/**
 * @brief Represents hardware characteristics and capabilities of GPU architectures.
 *
 */
class ORIGAMI_EXPORT hardware_t {
 public:
  /**
   * @brief Enumeration of supported GPU architectures.
   *
   */
  enum class architecture_t {
    gfx90a,
    gfx942,
    gfx950,
    gfx1200,
    gfx1201,
    gfx1170,
    gfx1171,
    gfx1100,
    gfx1101,
    gfx1150,
    gfx1151,
    gfx1152,
    gfx1153,
    gfx1250,
    gfx1251,
    Count
  };

  /**
   * @brief Convert architecture name string to architecture_t enum.
   *
   * @param str Architecture name as string (e.g., "gfx90a", "gfx942")
   * @return architecture_t Corresponding enum value, or Count if not recognized
   */
  static constexpr architecture_t arch_name_to_enum(std::string_view str) noexcept {
    if (str == "gfx90a") return architecture_t::gfx90a;
    if (str == "gfx942") return architecture_t::gfx942;
    if (str == "gfx950") return architecture_t::gfx950;
    if (str == "gfx1200") return architecture_t::gfx1200;
    if (str == "gfx1201") return architecture_t::gfx1201;
    if (str == "gfx1170") return architecture_t::gfx1170;
    if (str == "gfx1171") return architecture_t::gfx1171;
    if (str == "gfx1100") return architecture_t::gfx1100;
    if (str == "gfx1101") return architecture_t::gfx1101;
    if (str == "gfx1150") return architecture_t::gfx1150;
    if (str == "gfx1151") return architecture_t::gfx1151;
    if (str == "gfx1152") return architecture_t::gfx1152;
    if (str == "gfx1153") return architecture_t::gfx1153;
    if (str == "gfx1250") return architecture_t::gfx1250;
    if (str == "gfx1251") return architecture_t::gfx1251;
    return architecture_t::Count;
  }

  /**
   * @brief Convert architecture_t to string (e.g. for logging).
   *
   * @param a Architecture enum value
   * @return std::string_view Corresponding string value
   */
  static constexpr std::string_view arch_enum_to_name(architecture_t a) noexcept {
    switch (a) {
      case architecture_t::gfx90a: return "gfx90a";
      case architecture_t::gfx942: return "gfx942";
      case architecture_t::gfx950: return "gfx950";
      case architecture_t::gfx1200: return "gfx1200";
      case architecture_t::gfx1201: return "gfx1201";
      case architecture_t::gfx1170: return "gfx1170";
      case architecture_t::gfx1171: return "gfx1171";
      case architecture_t::gfx1100: return "gfx1100";
      case architecture_t::gfx1101: return "gfx1101";
      case architecture_t::gfx1150: return "gfx1150";
      case architecture_t::gfx1151: return "gfx1151";
      case architecture_t::gfx1152: return "gfx1152";
      case architecture_t::gfx1153: return "gfx1153";
      case architecture_t::gfx1250: return "gfx1250";
      case architecture_t::gfx1251: return "gfx1251";
      default: return "unknown";
    }
  }

  /**
   * @brief Architecture-specific constants for memory and compute characteristics.
   *
   */
  struct architecture_constants {
    double mem1_perf_ratio;
    double mem2_perf_ratio;
    double mem3_perf_ratio;
    size_t parallel_mi_cu;  ///< Number of parallel matrix instructions per compute unit
    std::tuple<double, double, double>
        mem_bw_per_wg_coefficients;  ///< Memory bandwidth coefficients per workgroup
    double mem_clock_ratio;          ///< Memory clock ratio relative to compute clock
    size_t simds_per_cu;   ///< SIMD units per Compute Unit (CDNA: 4 SIMD16, RDNA3/4: 2 SIMD32)
    size_t l1_capacity;    ///< L1 data cache capacity per CU in bytes (shared across all SIMDs)
    /// Fraction of the DRAM peak (mem3_perf_ratio) at which a kernel can stream operand bytes
    /// it has not read before, measured as the largest such rate seen over whole kernels.
    /// Sets the operand stream floor of gemm::compute_total_latency (see
    /// hardware_t::operand_stream_bw).  0 (the default) leaves the architecture without a floor.
    double operand_stream_bw_fraction = 0.0;
    constexpr architecture_constants(double mem1_perf_ratio,
                                     double mem2_perf_ratio,
                                     double mem3_perf_ratio,
                                     size_t parallel_mi_cu,
                                     std::tuple<double, double, double> mem_bw_per_wg_coefficients,
                                     double mem_clock_ratio,  // Obtained through microbenchmarking
                                     size_t simds_per_cu,
                                     size_t l1_capacity)
        : mem1_perf_ratio(mem1_perf_ratio)
        , mem2_perf_ratio(mem2_perf_ratio)
        , mem3_perf_ratio(mem3_perf_ratio)
        , parallel_mi_cu(parallel_mi_cu)
        , mem_bw_per_wg_coefficients(mem_bw_per_wg_coefficients)
        , mem_clock_ratio(mem_clock_ratio)
        , simds_per_cu(simds_per_cu)
        , l1_capacity(l1_capacity) {}
  };

  /**
   * MALL value for those architectures that do not support it.
   */
  static constexpr double NO_MALL_AVAILABLE = 1.21875121875121875122 * 1000;

  /**
   * @brief Return the number of SIMD units per Compute Unit for a given architecture.
   *
   * CDNA (gfx90a/942/950): 4 SIMD16 per CU.
   * RDNA3/4 (gfx11xx/gfx12xx): 2 SIMD32 per CU.
   * gfx1250: 4 SIMD32 per CU.
   */
  static constexpr size_t get_simds_per_cu(architecture_t arch) noexcept {
    return get_arch_constants(arch).simds_per_cu;
  }

  /**
   * @brief SIMDs whose workgroups a kernel's CUOccupancy counts.
   *
   * TensileLite's occupancy (and hipModuleOccupancyMaxActiveBlocksPerMultiprocessor) is per
   * CU on CDNA and per WGP on RDNA: 4 SIMDs and one LDS pool either way.  N_CU counts
   * physical CUs, and an RDNA WGP is two of them (simds_per_cu() is 2 there).
   */
  static constexpr size_t OCCUPANCY_SIMDS = 4;

  /**
   * @brief SIMD units per Compute Unit for this hardware instance's architecture.
   */
  constexpr size_t simds_per_cu() const noexcept { return get_simds_per_cu(arch); }

  /**
   * @brief Threads per wavefront TensileLite builds for an architecture by default: wave32
   *        wherever the ISA supports it (gfx10/11/12), wave64 on CDNA (gfx90a/942/950).
   *
   * A kernel built with another WavefrontSize carries it in tensile_params_t::wavefront_size.
   */
  static constexpr size_t get_wavefront_size(architecture_t arch) noexcept {
    switch (arch) {
      case architecture_t::gfx90a:
      case architecture_t::gfx942:
      case architecture_t::gfx950: return 64;
      default: return 32;
    }
  }

  /**
   * @brief Default threads per wavefront for this hardware instance's architecture.
   */
  constexpr size_t wavefront_size() const noexcept { return get_wavefront_size(arch); }

  /**
   * @brief Lanes per SIMD: 16 on CDNA (gfx90a/942/950), 32 on RDNA and gfx1250.
   */
  static constexpr size_t get_simd_lanes(architecture_t arch) noexcept {
    switch (arch) {
      case architecture_t::gfx90a:
      case architecture_t::gfx942:
      case architecture_t::gfx950: return 16;
      default: return 32;
    }
  }

  /**
   * @brief Lanes per SIMD for this hardware instance's architecture.
   */
  constexpr size_t simd_lanes() const noexcept { return get_simd_lanes(arch); }

  /**
   * @brief Clocks one vector-ALU instruction of a wavefront occupies its SIMD.
   *
   * wave64 on SIMD16 (gfx950) takes 4; wave32 on SIMD32 (gfx1250) takes 1.
   */
  static constexpr size_t get_valu_cycles_per_instruction(architecture_t arch) noexcept {
    return get_wavefront_size(arch) / get_simd_lanes(arch);
  }

  /**
   * @brief Vector-ALU clocks per wavefront instruction for this hardware instance.
   */
  constexpr size_t valu_cycles_per_instruction() const noexcept {
    return get_valu_cycles_per_instruction(arch);
  }

  /**
   * @brief Whether matrix results land in separate accumulation registers that the
   *        epilogue has to copy out (CDNA's AccVGPRs).
   *
   * gfx1250 keeps them in its unified VGPR file, so it has no such copy.
   */
  static constexpr bool get_has_accumulation_registers(architecture_t arch) noexcept {
    return arch != architecture_t::gfx1250;
  }

  /**
   * @brief Whether this hardware instance copies matrix results out of accumulation registers.
   */
  constexpr bool has_accumulation_registers() const noexcept {
    return get_has_accumulation_registers(arch);
  }

  /**
   * @brief gfx950-only architecture constants from optional PCI chip id.
   *
   * When @p pci_chip_id is @c std::nullopt, uses the primary (id75a0) microbenchmark row.
   * When the chip id’s low 16 bits equal @c 0x75a8 (PCI device id as from e.g.
   * @c hipDeviceAttributePciChipId), uses the alternate (id75a8) row. Other values use
   * the id75a0 row. ISA and instruction map stay gfx950.
   */
  static constexpr architecture_constants get_gfx950_arch_constants(
      std::optional<int> pci_chip_id = std::nullopt) noexcept {
    if (gfx950_pci_chip_selects_id75a8(pci_chip_id)) {
      return {8.5,
              1.21875121875121875122 * 3.6,
              2.55,
              4,
              std::make_tuple(-0.000098, 0.02011, 0),
              1.5,
              4,
              32 * 1024};
    }
    architecture_constants c{17,
                             1.21875121875121875122 * 7,
                             6,
                             4,
                             std::make_tuple(-0.0000194, 0.008772, 0.007898),
                             1.5,
                             4,
                             32 * 1024};
    // id75a0 (MI355X), MXFP8 GEMM, 8,763 timings of pinned kernels over 421 problem sizes: in
    // the model's cycles (2,294 per microsecond over those timings) no kernel moved the A and
    // B bytes of its problem faster than 0.856 of the DRAM peak.  The id75a8 row is not
    // measured and keeps no floor.
    c.operand_stream_bw_fraction = 0.86;
    return c;
  }

  /**
   * @brief Whether a gfx1250 device with @p n_cu WGPs is the 6-XCD part: 192 WGPs, or 96 in a
   *        DPX partition.  No 8-XCD partition has these counts; 64 and 32 WGPs are ambiguous
   *        and keep the 8-XCD row.
   */
  static constexpr bool gfx1250_wgps_select_6xcd(size_t n_cu) noexcept {
    return n_cu == 192 || n_cu == 96;
  }

  /**
   * @brief gfx1250-only architecture constants, by the device's WGP count (@p n_cu, 0 = the
   *        8-XCD part).
   *
   * 8-XCD part (256 WGPs, 1.9 GHz memory): peak tensor-DMA read bandwidth L2 41.93 TB/s,
   * sustained DRAM 17.13 TB/s.  6-XCD part (1.65 GHz memory), measured on a 96-WGP DPX/NPS2
   * partition: L2 14.75 TB/s, DRAM 8.64 TB/s; both scale with the WGPs of the partition
   * (192 WGPs unmeasured).  The quadratic is the fraction of the DRAM peak reached vs active
   * WGPs in 256-WGP units (compute_mem_bw_from_occupancy rescales to the part's N_CU).  mem3 is
   * the DRAM peak scaled by memory/engine clock, and mem_clock_ratio is engine/memory clock.
   */
  static constexpr architecture_constants get_gfx1250_arch_constants(size_t n_cu = 0) noexcept {
    auto c            = get_gfx950_arch_constants(std::nullopt);
    c.mem2_perf_ratio = NO_MALL_AVAILABLE;
    c.simds_per_cu    = 4;
    c.l1_capacity     = 0;  // tensor-DMA loads bypass L1
    c.operand_stream_bw_fraction = 0.0;  // measured on gfx950 only
    if (gfx1250_wgps_select_6xcd(n_cu)) {
      const double partition       = static_cast<double>(n_cu) / 96.0;
      // Refit on the 145-size N-sweep of this part: the fit moved the base model's peaks (L2 41.93,
      // DRAM 19.725 TB/s) to 41.302 and 18.383 TB/s; applied here as those ratios.
      c.mem1_perf_ratio            = 14.75 * (41301.81761089743 / 41930.0) * partition;
      c.mem3_perf_ratio            = 8.637 * (18382.976995668938 / 19725.454545454544) * 1.65 / 2.4 * partition;
      std::get<0>(c.mem_bw_per_wg_coefficients) = -1.447e-5;
      std::get<1>(c.mem_bw_per_wg_coefficients) = 7.683e-3;
      std::get<2>(c.mem_bw_per_wg_coefficients) = -1.314e-3;
      c.mem_clock_ratio            = 2.4 / 1.65;
      return c;
    }
    c.mem1_perf_ratio            = 41.93;
    c.mem3_perf_ratio            = 17.13 * 1.9 / 2.4;
    std::get<0>(c.mem_bw_per_wg_coefficients) = -1.81e-5;
    std::get<1>(c.mem_bw_per_wg_coefficients) = 8.43e-3;
    std::get<2>(c.mem_bw_per_wg_coefficients) = -1.42e-3;
    c.mem_clock_ratio            = 2.4 / 1.9;
    return c;
  }

  /**
   * @brief Get architecture-specific constants for a given architecture.
   *
   * Returns the pre-configured constants (memory performance ratios, bandwidth
   * coefficients, etc.) for the specified architecture. These values are
   * determined through microbenchmarking.
   *
   * @param arch Architecture enum value
   * @param pci_chip_id For gfx950 only: optional PCI chip id; @c std::nullopt selects the
   *                    default id75a0 row; low 16 bits @c 0x75a8 selects the id75a8 row.
   *                    Ignored for all other architectures.
   * @param n_cu For gfx1250 only: the device's WGP count, which selects the part's row
   *             (see @ref get_gfx1250_arch_constants); 0 selects the 8-XCD part.
   * @return architecture_constants Constants for the specified architecture
   */
  static constexpr architecture_constants get_arch_constants(
      architecture_t arch,
      std::optional<int> pci_chip_id = std::nullopt,
      size_t n_cu = 0) noexcept {
    switch (arch) {
      case architecture_t::gfx90a:
        return {5.5, 1.21875121875121875122 * 1.2, 1.2, 4, std::make_tuple(0, 0.03, 0), 1.5, 4, 16 * 1024};
      case architecture_t::gfx942:
        return {17, 1.21875121875121875122 * 6, 4, 4, std::make_tuple(0, 0.015, 0), 1.5, 4, 32 * 1024};
      case architecture_t::gfx950:
        return get_gfx950_arch_constants(pci_chip_id);
      case architecture_t::gfx1200:
        return {3.28, 1.21875121875121875122 * 1.45, 0.280, 2, std::make_tuple(0, 0.31, 0), 1.5, 2, 64 * 1024};
      case architecture_t::gfx1201:
        return {5.74, 1.21875121875121875122 * 2.41, 0.464, 2, std::make_tuple(0, 0.17, 0), 1.5, 2, 64 * 1024};
      case architecture_t::gfx1170:
        return {1.5696, NO_MALL_AVAILABLE, 0.140156, 2, std::make_tuple(0, 0.26025, 0), 1.5, 2, 32 * 1024};
      case architecture_t::gfx1171: {
        // TODO: Double-check gfx117x constants when measured values are available.
        auto c            = get_arch_constants(architecture_t::gfx1201);
        c.mem2_perf_ratio = NO_MALL_AVAILABLE;
        return c;
      }
      case architecture_t::gfx1100:
        return {7.12, 1.21875121875121875122 * 3.48, 0.732, 2, std::make_tuple(0, 0.11, 0), 1.5, 2, 32 * 1024};
      case architecture_t::gfx1101:
        // AMD Navi 32
        return {4.86133, 1.21875121875121875122 * 1.28305, 0.420583, 2, std::make_tuple(0, 0.13169, 0), 1.5, 2, 32 * 1024};
      case architecture_t::gfx1150:
        // AMD Strix Point iGPU
        return {1.497, NO_MALL_AVAILABLE, 0.0300383, 2, std::make_tuple(0, 0.18, 0), 1.5, 2, 32 * 1024};
      case architecture_t::gfx1151:
        // AMD Strix Halo iGPU
        return {2.47, 1.21875121875121875122 * 0.93, 0.215, 2, std::make_tuple(0, 0.22, 0), 1.5, 2, 32 * 1024};
      case architecture_t::gfx1152:
        // AMD Radeon 840M iGPU
        return {0.849, NO_MALL_AVAILABLE, 0.096, 4, std::make_tuple(0, 0.13, 0), 1.5, 2, 32 * 1024};
      case architecture_t::gfx1153:
        // AMD Radeon 820M iGPU
        return {0.240, NO_MALL_AVAILABLE, 0.066, 2, std::make_tuple(0, 0.19, 0), 1.5, 2, 32 * 1024};
      case architecture_t::gfx1250:
        return get_gfx1250_arch_constants(n_cu);
      case architecture_t::gfx1251: {
        // TODO: Update with real gfx125x constants when available
        auto c                       = get_gfx950_arch_constants(std::nullopt);
        c.mem2_perf_ratio            = NO_MALL_AVAILABLE;
        c.mem_bw_per_wg_coefficients = std::make_tuple(0, 0.016, 0);
        return c;
      }
      default: return {0, 0, 0, 0, std::make_tuple(0, 0, 0), 0, 4, 32 * 1024};
    }
  }

  /**
   * @brief Map of matrix instruction latencies by architecture.
   *
   * Inline to prevent ODR violations when included in multiple shared libraries.
   * This ensures only one definition exists across all translation units. (PR#1862)
   */
  static inline const std::unordered_map<architecture_t,
                                         std::unordered_map<matrix_instruction, size_t>>
      INSTRUCTION_MAP = {
          // clang-format off
        {architecture_t::gfx90a,
         {
             // F32
             {matrix_instruction(32, 32, 2, data_type_t::Float), 64}, // v_mfma_f32_32x32x2_f32
             {matrix_instruction(32, 32, 1, data_type_t::Float), 64}, // v_mfma_f32_32x32x1_2b_f32
             {matrix_instruction(16, 16, 4, data_type_t::Float), 32}, // v_mfma_f32_16x16x4_f32
             {matrix_instruction(16, 16, 1, data_type_t::Float), 32}, // v_mfma_f32_16x16x1_4b_f32
             {matrix_instruction(4, 4, 1, data_type_t::Float), 8}, // v_mfma_f32_4x4x1_16b_f32

             // F64
             {matrix_instruction(16, 16, 4, data_type_t::Double), 32}, // v_mfma_f64_16x16x4_f64
             {matrix_instruction(4, 4, 4, data_type_t::Double), 16}, // v_mfma_f64_4x4x4_4b_f64

             // TODO ComplexFloat
             // TODO ComplexDouble

             // F16
             {matrix_instruction(32, 32, 4, data_type_t::Half), 64}, // v_mfma_f32_32x32x4_2b_f16
             {matrix_instruction(32, 32, 8, data_type_t::Half), 64}, // v_mfma_f32_32x32x8_f16
             {matrix_instruction(16, 16, 4, data_type_t::Half), 32}, // v_mfma_f32_16x16x4_4b_f16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 32}, // v_mfma_f32_16x16x16_f16
             {matrix_instruction(4, 4, 4, data_type_t::Half), 8}, // v_mfma_f32_4x4x4_16b_f16

             // BF16
             {matrix_instruction(32, 32, 4, data_type_t::BFloat16), 64}, // v_mfma_f32_32x32x4_2b_bf16
             {matrix_instruction(32, 32, 8, data_type_t::BFloat16), 32}, // v_mfma_f32_32x32x8_bf16
             {matrix_instruction(16, 16, 4, data_type_t::BFloat16), 32}, // v_mfma_f32_16x16x4_4b_bf16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 16}, // v_mfma_f32_16x16x16_bf16
             {matrix_instruction(4, 4, 4, data_type_t::BFloat16), 8}, // v_mfma_f32_4x4x4_16b_bf16

             // I8
             {matrix_instruction(32, 32, 8, data_type_t::Int8), 64}, // v_mfma_f32_32x32x16_f8
             {matrix_instruction(32, 32, 4, data_type_t::Int8), 64}, // v_mfma_i32_32x32x4_2b_i8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 32}, // v_mfma_f32_16x16x32_i8
             {matrix_instruction(16, 16, 4, data_type_t::Int8), 32}, // v_mfma_i32_16x16x4_4b_i8
             {matrix_instruction(4, 4, 4, data_type_t::Int8), 8}, // v_mfma_i32_4x4x4_16b_i8

             // XF32
             {matrix_instruction(32, 32, 8, data_type_t::XFloat32), 96}, // v_mfma_f32_32x32x8_bf16 * 3
             {matrix_instruction(32, 32, 16, data_type_t::XFloat32), 96}, // v_mfma_f32_32x32x16_bf16 * 3
             {matrix_instruction(16, 16, 16, data_type_t::XFloat32), 48}, // v_mfma_f32_16x16x16_bf16 * 3
             {matrix_instruction(16, 16, 32, data_type_t::XFloat32), 48}, // v_mfma_f32_16x16x16_bf16 * 3
         }},
        {architecture_t::gfx942,
         {
             // F32
             {matrix_instruction(32, 32, 2, data_type_t::Float), 64}, // v_mfma_f32_32x32x2_f32
             {matrix_instruction(32, 32, 1, data_type_t::Float), 64}, // v_mfma_f32_32x32x1_2b_f32
             {matrix_instruction(16, 16, 4, data_type_t::Float), 32}, // v_mfma_f32_16x16x4_f32
             {matrix_instruction(16, 16, 1, data_type_t::Float), 32}, // v_mfma_f32_16x16x1_4b_f32
             {matrix_instruction(4, 4, 1, data_type_t::Float), 8}, // v_mfma_f32_4x4x1_16b_f32

             // F64
             {matrix_instruction(16, 16, 4, data_type_t::Double), 32}, // v_mfma_f64_16x16x4_f64
             {matrix_instruction(4, 4, 4, data_type_t::Double), 16}, // v_mfma_f64_4x4x4_4b_f64

             // TODO ComplexFloat
             // TODO ComplexDouble

             // F16
             {matrix_instruction(32, 32, 4, data_type_t::Half), 64}, // v_mfma_f32_32x32x4_2b_f16
             {matrix_instruction(32, 32, 8, data_type_t::Half), 32}, // v_mfma_f32_32x32x8_f16
             {matrix_instruction(16, 16, 4, data_type_t::Half), 32}, // v_mfma_f32_16x16x4_4b_f16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 16}, // v_mfma_f32_16x16x16_f16
             {matrix_instruction(4, 4, 4, data_type_t::Half), 8}, // v_mfma_f32_4x4x4_16b_f16

             // BF16
             {matrix_instruction(32, 32, 4, data_type_t::BFloat16), 64}, // v_mfma_f32_32x32x4_2b_bf16
             {matrix_instruction(32, 32, 8, data_type_t::BFloat16), 32}, // v_mfma_f32_32x32x8_bf16
             {matrix_instruction(16, 16, 4, data_type_t::BFloat16), 32}, // v_mfma_f32_16x16x4_4b_bf16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 16}, // v_mfma_f32_16x16x16_bf16
             {matrix_instruction(4, 4, 4, data_type_t::BFloat16), 8}, // v_mfma_f32_4x4x4_16b_bf16

             // F8
             {matrix_instruction(32, 32, 16, data_type_t::Float8_fnuz), 32}, // v_mfma_f32_32x32x16_f8
             {matrix_instruction(16, 16, 32, data_type_t::Float8_fnuz), 16}, // v_mfma_f32_16x16x32_f8

             // BF8
             {matrix_instruction(32, 32, 16, data_type_t::BFloat8_fnuz), 32}, // v_mfma_f32_32x32x16_bf8
             {matrix_instruction(16, 16, 32, data_type_t::BFloat8_fnuz), 16}, // v_mfma_f32_16x16x32_bf8

             // F8B8
             {matrix_instruction(32, 32, 16, data_type_t::Float8BFloat8_fnuz), 32}, // v_mfma_f32_32x32x16_f8_bf8
             {matrix_instruction(16, 16, 32, data_type_t::Float8BFloat8_fnuz), 16}, // v_mfma_f32_16x16x32_f8_bf8

             // B8F8
             {matrix_instruction(32, 32, 16, data_type_t::BFloat8Float8_fnuz), 32}, // v_mfma_f32_32x32x16_bf8_f8
             {matrix_instruction(16, 16, 32, data_type_t::BFloat8Float8_fnuz), 16}, // v_mfma_f32_16x16x32_bf8_f8

             // I8
             {matrix_instruction(32, 32, 16, data_type_t::Int8), 32}, // v_mfma_f32_32x32x16_f8
             {matrix_instruction(32, 32, 4, data_type_t::Int8), 64}, // v_mfma_i32_32x32x4_2b_i8
             {matrix_instruction(16, 16, 32, data_type_t::Int8), 16}, // v_mfma_f32_16x16x32_i8
             {matrix_instruction(16, 16, 4, data_type_t::Int8), 32}, // v_mfma_i32_16x16x4_4b_i8
             {matrix_instruction(4, 4, 4, data_type_t::Int8), 8}, // v_mfma_i32_4x4x4_16b_i8

             // XF32
             {matrix_instruction(32, 32, 4, data_type_t::XFloat32), 32}, // v_mfma_f32_32x32x4_xf32
             {matrix_instruction(16, 16, 32, data_type_t::XFloat32), 16}, // v_mfma_f32_16x16x8_xf32
         }},
        {architecture_t::gfx950,
         {
             // F32
             {matrix_instruction(32, 32, 2, data_type_t::Float), 64}, // v_mfma_f32_32x32x2_f32
             {matrix_instruction(32, 32, 1, data_type_t::Float), 64}, // v_mfma_f32_32x32x1_2b_f32
             {matrix_instruction(16, 16, 4, data_type_t::Float), 32}, // v_mfma_f32_16x16x4_f32
             {matrix_instruction(16, 16, 1, data_type_t::Float), 32}, // v_mfma_f32_16x16x1_4b_f32
             {matrix_instruction(4, 4, 1, data_type_t::Float), 8}, // v_mfma_f32_4x4x1_16b_f32

             // F64
             {matrix_instruction(16, 16, 4, data_type_t::Double), 64}, // v_mfma_f64_16x16x4_f64
             {matrix_instruction(4, 4, 4, data_type_t::Double), 16}, // v_mfma_f64_4x4x4_4b_f64

             // TODO ComplexFloat
             // TODO ComplexDouble

             // F16
             {matrix_instruction(32, 32, 8, data_type_t::Half), 32}, // v_mfma_f32_32x32x8_f16
             {matrix_instruction(32, 32, 16, data_type_t::Half), 32}, // v_mfma_f32_32x32x16_f16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 16}, // v_mfma_f32_16x16x16_f16
             {matrix_instruction(16, 16, 32, data_type_t::Half), 16}, // v_mfma_f32_16x16x32_f16

             // BF16
             {matrix_instruction(32, 32, 8, data_type_t::BFloat16), 32}, // v_mfma_f32_32x32x8_bf16
             {matrix_instruction(32, 32, 16, data_type_t::BFloat16), 32}, // v_mfma_f32_32x32x16_bf16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 16}, // v_mfma_f32_16x16x16_bf16
             {matrix_instruction(16, 16, 32, data_type_t::BFloat16), 16}, // v_mfma_f32_16x16x16_bf16

             // F8
             {matrix_instruction(32, 32, 64, data_type_t::Float8), 64}, // v_mfma_f32_32x32x64_f8
             {matrix_instruction(32, 32, 16, data_type_t::Float8), 32}, // v_mfma_f32_32x32x16_f8
             {matrix_instruction(16, 16, 128, data_type_t::Float8), 32}, // v_mfma_f32_16x16x128_f8
             {matrix_instruction(16, 16, 32, data_type_t::Float8), 16}, // v_mfma_f32_16x16x32_f8

             // BF8
             {matrix_instruction(32, 32, 64, data_type_t::BFloat8), 64}, // v_mfma_f32_32x32x64_bf8
             {matrix_instruction(32, 32, 16, data_type_t::BFloat8), 32}, // v_mfma_f32_32x32x16_bf8
             {matrix_instruction(16, 16, 128, data_type_t::BFloat8), 32}, // v_mfma_f32_16x16x128_bf8
             {matrix_instruction(16, 16, 32, data_type_t::BFloat8), 16}, // v_mfma_f32_16x16x32_bf8

             // F8B8
             {matrix_instruction(32, 32, 64, data_type_t::Float8BFloat8), 64}, // v_mfma_f32_32x32x64_f8_bf8
             {matrix_instruction(32, 32, 16, data_type_t::Float8BFloat8), 32}, // v_mfma_f32_32x32x16_f8_bf8
             {matrix_instruction(16, 16, 128, data_type_t::Float8BFloat8), 32}, // v_mfma_f32_16x16x128_f8_bf8
             {matrix_instruction(16, 16, 32, data_type_t::Float8BFloat8), 16}, // v_mfma_f32_16x16x32_f8_bf8

             // B8F8
             {matrix_instruction(32, 32, 64, data_type_t::BFloat8Float8), 64}, // v_mfma_f32_32x32x64_bf8_f8
             {matrix_instruction(32, 32, 16, data_type_t::BFloat8Float8), 32}, // v_mfma_f32_32x32x16_bf8_f8
             {matrix_instruction(16, 16, 128, data_type_t::BFloat8Float8), 32}, // v_mfma_f32_16x16x128_bf8_f8
             {matrix_instruction(16, 16, 32, data_type_t::BFloat8Float8), 16}, // v_mfma_f32_16x16x32_bf8_f8

             // I8
             {matrix_instruction(32, 32, 16, data_type_t::Int8), 32}, // v_mfma_i32_32x32x16_i8
             {matrix_instruction(32, 32, 32, data_type_t::Int8), 32}, // v_mfma_i32_32x32x32_i8
             {matrix_instruction(32, 32, 4, data_type_t::Int8), 64}, // v_mfma_i32_32x32x4_2b_i8
             {matrix_instruction(16, 16, 32, data_type_t::Int8), 16}, // v_mfma_i32_16x16x32_i8
             {matrix_instruction(16, 16, 64, data_type_t::Int8), 16}, // v_mfma_i32_16x16x64_i8
             {matrix_instruction(16, 16, 4, data_type_t::Int8), 32}, // v_mfma_i32_16x16x4_4b_i8
             {matrix_instruction(4, 4, 4, data_type_t::Int8), 8}, // v_mfma_i32_4x4x4_16b_i8

             // XF32
             {matrix_instruction(32, 32, 8, data_type_t::XFloat32), 96}, // v_mfma_f32_32x32x8_bf16 * 3
             {matrix_instruction(32, 32, 16, data_type_t::XFloat32), 96}, // v_mfma_f32_32x32x16_bf16 * 3
             {matrix_instruction(16, 16, 16, data_type_t::XFloat32), 48}, // v_mfma_f32_16x16x16_bf16 * 3
             {matrix_instruction(16, 16, 32, data_type_t::XFloat32), 48}, // v_mfma_f32_16x16x16_bf16 * 3

             // F6
             {matrix_instruction(32, 32, 64, data_type_t::Float6), 32}, // v_mfma_f32_32x32x64_f6
             {matrix_instruction(16, 16, 128, data_type_t::Float6), 16}, // v_mfma_f32_16x16x128_f6

             // BF6
             {matrix_instruction(32, 32, 64, data_type_t::BFloat6), 32}, // v_mfma_f32_32x32x64_bf6
             {matrix_instruction(16, 16, 128, data_type_t::BFloat6), 16}, // v_mfma_f32_16x16x128_bf6

             // F4
             {matrix_instruction(32, 32, 64, data_type_t::Float4), 32}, // v_mfma_f32_32x32x64_f4
             {matrix_instruction(16, 16, 128, data_type_t::Float4), 16}, // v_mfma_f32_16x16x128_f4

             // DOT2
             {matrix_instruction(1, 1, 64, data_type_t::Half), 16}, // V_DOT2_F32_F16
             {matrix_instruction(1, 1, 64, data_type_t::BFloat16), 16}, // V_DOT2_F32_BF16
         }},
        {architecture_t::gfx1200,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 16}, // v_wmma_f16_16x16x16_f16/v_wmma_f32_16x16x16_f16

             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 16}, // v_wmma_bf16_16x16x16_bf16/v_wmma_f32_16x16x16_bf16

             // F8
             {matrix_instruction(16, 16, 16, data_type_t::Float8), 8}, // v_wmma_f32_16x16x16_fp8_fp8

             // F8B8
             {matrix_instruction(16, 16, 16, data_type_t::Float8BFloat8), 8}, // v_wmma_f32_16x16x16_fp8_bf8

             // B8F8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8Float8), 8}, // v_wmma_f32_16x16x16_bf8_fp8

             // B8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8), 8}, // v_wmma_f32_16x16x16_bf8_bf8

             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 8}, // v_wmma_i32_16x16x16_iu8

             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 8}, // v_wmma_i32_16x16x16_iu4
             {matrix_instruction(16, 16, 32, data_type_t::Int4), 8}, // v_wmma_i32_16x16x32_iu4
         }},
        {architecture_t::gfx1201,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 16}, // v_wmma_f16_16x16x16_f16/v_wmma_f32_16x16x16_f16

             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 16}, // v_wmma_bf16_16x16x16_bf16/v_wmma_f32_16x16x16_bf16

             // F8
             {matrix_instruction(16, 16, 16, data_type_t::Float8), 8}, // v_wmma_f32_16x16x16_fp8_fp8

             // F8B8
             {matrix_instruction(16, 16, 16, data_type_t::Float8BFloat8), 8}, // v_wmma_f32_16x16x16_fp8_bf8

             // B8F8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8Float8), 8}, // v_wmma_f32_16x16x16_bf8_fp8

             // B8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8), 8}, // v_wmma_f32_16x16x16_bf8_bf8

             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 8}, // v_wmma_i32_16x16x16_iu8

             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 8}, // v_wmma_i32_16x16x16_iu4
             {matrix_instruction(16, 16, 32, data_type_t::Int4), 8}, // v_wmma_i32_16x16x32_iu4
         }},
        {architecture_t::gfx1170,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 16}, // v_wmma_f16_16x16x16_f16/v_wmma_f32_16x16x16_f16

             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 16}, // v_wmma_bf16_16x16x16_bf16/v_wmma_f32_16x16x16_bf16

             // F8
             {matrix_instruction(16, 16, 16, data_type_t::Float8), 8}, // v_wmma_f32_16x16x16_fp8_fp8

             // F8B8
             {matrix_instruction(16, 16, 16, data_type_t::Float8BFloat8), 8}, // v_wmma_f32_16x16x16_fp8_bf8

             // B8F8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8Float8), 8}, // v_wmma_f32_16x16x16_bf8_fp8

             // B8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8), 8}, // v_wmma_f32_16x16x16_bf8_bf8

             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 8}, // v_wmma_i32_16x16x16_iu8

             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 8}, // v_wmma_i32_16x16x16_iu4
             {matrix_instruction(16, 16, 32, data_type_t::Int4), 8}, // v_wmma_i32_16x16x32_iu4
         }},
        {architecture_t::gfx1171,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 16}, // v_wmma_f16_16x16x16_f16/v_wmma_f32_16x16x16_f16

             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 16}, // v_wmma_bf16_16x16x16_bf16/v_wmma_f32_16x16x16_bf16

             // F8
             {matrix_instruction(16, 16, 16, data_type_t::Float8), 8}, // v_wmma_f32_16x16x16_fp8_fp8

             // F8B8
             {matrix_instruction(16, 16, 16, data_type_t::Float8BFloat8), 8}, // v_wmma_f32_16x16x16_fp8_bf8

             // B8F8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8Float8), 8}, // v_wmma_f32_16x16x16_bf8_fp8

             // B8
             {matrix_instruction(16, 16, 16, data_type_t::BFloat8), 8}, // v_wmma_f32_16x16x16_bf8_bf8

             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 8}, // v_wmma_i32_16x16x16_iu8

             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 8}, // v_wmma_i32_16x16x16_iu4
             {matrix_instruction(16, 16, 32, data_type_t::Int4), 8}, // v_wmma_i32_16x16x32_iu4
         }},
        {architecture_t::gfx1100,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 32},  // v_wmma_f32_16x16x16_f16/v_wmma_f16_16x16x16_f16
             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 32},  // v_wmma_f32_16x16x16_bf16/v_wmma_bf16_16x16x16_bf16
             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 32},  // v_wmma_i32_16x16x16_iu8
             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 16},  // v_wmma_i32_16x16x16_iu4
         }},
        {architecture_t::gfx1101,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 32},  // v_wmma_f32_16x16x16_f16/v_wmma_f16_16x16x16_f16
             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 32},  // v_wmma_f32_16x16x16_bf16/v_wmma_bf16_16x16x16_bf16
             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 32},  // v_wmma_i32_16x16x16_iu8
             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 16},  // v_wmma_i32_16x16x16_iu4
         }},
        {architecture_t::gfx1150,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 32},  // v_wmma_f32_16x16x16_f16/v_wmma_f16_16x16x16_f16
             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 32},  // v_wmma_f32_16x16x16_bf16/v_wmma_bf16_16x16x16_bf16
             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 32},  // v_wmma_i32_16x16x16_iu8
             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 16},  // v_wmma_i32_16x16x16_iu4
         }},
        {architecture_t::gfx1151,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 32},  // v_wmma_f32_16x16x16_f16/v_wmma_f16_16x16x16_f16
             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 32},  // v_wmma_f32_16x16x16_bf16/v_wmma_bf16_16x16x16_bf16
             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 32},  // v_wmma_i32_16x16x16_iu8
             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 16},  // v_wmma_i32_16x16x16_iu4
         }},
        {architecture_t::gfx1152,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 32},  // v_wmma_f32_16x16x16_f16/v_wmma_f16_16x16x16_f16
             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 32},  // v_wmma_f32_16x16x16_bf16/v_wmma_bf16_16x16x16_bf16
             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 32},  // v_wmma_i32_16x16x16_iu8
             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 16},  // v_wmma_i32_16x16x16_iu4
         }},
        {architecture_t::gfx1153,
         {
             // F16
             {matrix_instruction(16, 16, 16, data_type_t::Half), 32},  // v_wmma_f32_16x16x16_f16/v_wmma_f16_16x16x16_f16
             // BF16
             {matrix_instruction(16, 16, 16, data_type_t::BFloat16), 32},  // v_wmma_f32_16x16x16_bf16/v_wmma_bf16_16x16x16_bf16
             // I8
             {matrix_instruction(16, 16, 16, data_type_t::Int8), 32},  // v_wmma_i32_16x16x16_iu8
             // I4
             {matrix_instruction(16, 16, 16, data_type_t::Int4), 16},  // v_wmma_i32_16x16x16_iu4
         }},
        {architecture_t::gfx1250,
         {
             // F64
             // DGEMM: V_WMMA_F64_16x16x4_F64, 16x4 F64 x 4x16 F64 = 16x16 F64
             {matrix_instruction(16, 16, 4, data_type_t::Double), 16},

             // F32
             // SGEMM: V_WMMA_F32_16X16X4_F32, 16x4 F32 x 4x16 F32 = 16x16 F32
             {matrix_instruction(16, 16, 4, data_type_t::Float), 16},

             // CGEMM: same tile shape as SGEMM, 4x real latency
             {matrix_instruction(16, 16, 4, data_type_t::ComplexFloat), 64},

             // ZGEMM: same tile shape as DGEMM, 4x real latency
             {matrix_instruction(16, 16, 4, data_type_t::ComplexDouble), 64},

             // F16
             // HHS: V_WMMA_F16_16X16X32_F16, 16x32 F16 x 32x16 F16 = 16x16 F16
             // HSS: V_WMMA_F32_16X16X32_F16, 16x32 F16 x 32x16 F16 = 16x16 F32
             {matrix_instruction(16, 16, 32, data_type_t::Half), 8},

             // BF16
             // BBS:   V_WMMA_BF16_16X16X32_BF16,    16x32 BF16 x 32x16 BF16 = 16x16 BF16
             // BSS:   V_WMMA_F32_16X16X32_BF16,     16x32 BF16 x 32x16 BF16 = 16x16 F32
             // BBSB?: V_WMMA_BF16F32_16X16X32_BF16, 16x32 BF16 x 32x16 BF16 + 16x16 C F32 = 16x16 D BF16
             {matrix_instruction(16, 16, 32, data_type_t::BFloat16), 8},

             // F8
             // F8SS: V_WMMA_F32_16X16X64_FP8_FP8,  16x64  FP8 x 64x16  FP8 = 16x16 F32
             //       V_WMMA_F32_16X16X128_FP8_FP8, 16x128 FP8 x 128x16 FP8 = 16x16 F32
             // F8HS: V_WMMA_F16_16X16X64_FP8_FP8,  16x64  FP8 x 64x16  FP8 = 16x16 F16
             //       V_WMMA_F16_16X16X128_FP8_FP8  16x128 FP8 x 128x16 FP8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::Float8), 4},
             {matrix_instruction(16, 16, 128, data_type_t::Float8), 8},

             // BF8
             // B8SS: V_WMMA_F32_16X16X64_BF8_BF8,  16x64  BF8 x 64x16  BF8 = 16x16 F32
             //       V_WMMA_F32_16X16X128_BF8_BF8, 16x128 BF8 x 128x16 BF8 = 16x16 F32
             // B8HS: V_WMMA_F16_16X16X64_BF8_BF8,  16x64  BF8 x 64x16  BF8 = 16x16 F16
             //       V_WMMA_F16_16X16X128_BF8_BF8, 16x128 BF8 x 128x16 BF8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::BFloat8), 4},
             {matrix_instruction(16, 16, 128, data_type_t::BFloat8), 8},

             // F8B8
             // F8B8SS: V_WMMA_F32_16X16X64_FP8_BF8,  16x64  FP8 x 64x16  BF8 = 16x16 F32
             //         V_WMMA_F32_16X16X128_FP8_BF8, 16x128 FP8 x 128x16 BF8 = 16x16 F32
             // F8B8HS: V_WMMA_F16_16X16X64_FP8_BF8,  16x64  FP8 x 64x16  BF8 = 16x16 F16
             //         V_WMMA_F16_16X16X128_FP8_BF8  16x128 FP8 x 128x16 BF8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::Float8BFloat8), 4},
             {matrix_instruction(16, 16, 128, data_type_t::Float8BFloat8), 8},

             // B8F8
             // B8F8SS: V_WMMA_F32_16X16X64_BF8_FP8, 16x64 BF8 x 64x16 FP8 = 16x16 F32
             //         V_WMMA_F32_16X16X128_BF8_FP8, 16x128 BF8 x 128x16 FP8 = 16x16 F32
             // B8F8HS: V_WMMA_F16_16X16X64_BF8_FP8, 16x64 BF8 x 64x16 FP8 = 16x16 F16
             //         V_WMMA_F16_16X16X128_BF8_FP8, 16x128 BF8 x 128x16 FP8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::BFloat8Float8), 4},
             {matrix_instruction(16, 16, 128, data_type_t::BFloat8Float8), 8},

             // MXF8  TODO this is same as above?
             // V_WMMA_F32_16x16x128_F8F6F4,  16x128 FP4/6/8 x 128x16 FP4/6/8 = 16x16 F32
             // {matrix_instruction(16, 16, 128, data_type_t::Float8), 8},

             // F6
             // V_WMMA_F32_16x16x128_F8F6F4,  16x128 FP4/6/8 x 128x16 FP4/6/8 = 16x16 F32
             {matrix_instruction(16, 16, 128, data_type_t::Float6), 8},

             // F4
             // V_WMMA_F32_16x16x128_F8F6F4,  16x128 FP4/6/8 x 128x16 FP4/6/8 = 16x16 F32
             // V_WMMA_F32_32x16x128_F4
             {matrix_instruction(16, 16, 128, data_type_t::Float4), 4},
             {matrix_instruction(32, 16, 128, data_type_t::Float4), 8},

             // I8
             // V_WMMA_I32_16X16X64_IU8, 16x64 IU8 x 64x16 IU8 = 16x16 I32
             {matrix_instruction(16, 16, 64, data_type_t::Int8), 8},

             // XF32
             // x3 emulation: 3 x V_WMMA_BF16_16X16X32_BF16
             {matrix_instruction(16, 16, 32, data_type_t::XFloat32), 8 * 3},

             // TODO:
             // BF6
             // DOT2
         }},
        {architecture_t::gfx1251,
         {
             // F64
             // DGEMM: V_WMMA_F64_16x16x4_F64, 16x4 F64 x 4x16 F64 = 16x16 F64
             {matrix_instruction(16, 16, 4, data_type_t::Double), 16},

             // F32
             // SGEMM: V_WMMA_F32_16X16X4_F32, 16x4 F32 x 4x16 F32 = 16x16 F32
             {matrix_instruction(16, 16, 4, data_type_t::Float), 16},

             // F16
             // HHS: V_WMMA_F16_16X16X32_F16, 16x32 F16 x 32x16 F16 = 16x16 F16
             // HSS: V_WMMA_F32_16X16X32_F16, 16x32 F16 x 32x16 F16 = 16x16 F32
             {matrix_instruction(16, 16, 32, data_type_t::Half), 16},

             // BF16
             // BBS:   V_WMMA_BF16_16X16X32_BF16,    16x32 BF16 x 32x16 BF16 = 16x16 BF16
             // BSS:   V_WMMA_F32_16X16X32_BF16,     16x32 BF16 x 32x16 BF16 = 16x16 F32
             // BBSB?: V_WMMA_BF16F32_16X16X32_BF16, 16x32 BF16 x 32x16 BF16 + 16x16 C F32 = 16x16 D BF16
             {matrix_instruction(16, 16, 32, data_type_t::BFloat16), 16},

             // F8
             // F8SS: V_WMMA_F32_16X16X64_FP8_FP8,  16x64  FP8 x 64x16  FP8 = 16x16 F32
             //       V_WMMA_F32_16X16X128_FP8_FP8, 16x128 FP8 x 128x16 FP8 = 16x16 F32
             // F8HS: V_WMMA_F16_16X16X64_FP8_FP8,  16x64  FP8 x 64x16  FP8 = 16x16 F16
             //       V_WMMA_F16_16X16X128_FP8_FP8  16x128 FP8 x 128x16 FP8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::Float8), 16},
             {matrix_instruction(16, 16, 128, data_type_t::Float8), 32},

             // BF8
             // B8SS: V_WMMA_F32_16X16X64_BF8_BF8,  16x64  BF8 x 64x16  BF8 = 16x16 F32
             //       V_WMMA_F32_16X16X128_BF8_BF8, 16x128 BF8 x 128x16 BF8 = 16x16 F32
             // B8HS: V_WMMA_F16_16X16X64_BF8_BF8,  16x64  BF8 x 64x16  BF8 = 16x16 F16
             //       V_WMMA_F16_16X16X128_BF8_BF8, 16x128 BF8 x 128x16 BF8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::BFloat8), 16},
             {matrix_instruction(16, 16, 128, data_type_t::BFloat8), 32},

             // F8B8
             // F8B8SS: V_WMMA_F32_16X16X64_FP8_BF8,  16x64  FP8 x 64x16  BF8 = 16x16 F32
             //         V_WMMA_F32_16X16X128_FP8_BF8, 16x128 FP8 x 128x16 BF8 = 16x16 F32
             // F8B8HS: V_WMMA_F16_16X16X64_FP8_BF8,  16x64  FP8 x 64x16  BF8 = 16x16 F16
             //         V_WMMA_F16_16X16X128_FP8_BF8  16x128 FP8 x 128x16 BF8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::Float8BFloat8), 16},
             {matrix_instruction(16, 16, 128, data_type_t::Float8BFloat8), 32},

             // B8F8
             // B8F8SS: V_WMMA_F32_16X16X64_BF8_FP8, 16x64 BF8 x 64x16 FP8 = 16x16 F32
             //         V_WMMA_F32_16X16X128_BF8_FP8, 16x128 BF8 x 128x16 FP8 = 16x16 F32
             // B8F8HS: V_WMMA_F16_16X16X64_BF8_FP8, 16x64 BF8 x 64x16 FP8 = 16x16 F16
             //         V_WMMA_F16_16X16X128_BF8_FP8, 16x128 BF8 x 128x16 FP8 = 16x16 F16
             {matrix_instruction(16, 16, 64, data_type_t::BFloat8Float8), 16},
             {matrix_instruction(16, 16, 128, data_type_t::BFloat8Float8), 32},

             // MXF8  TODO this is same as above?
             // V_WMMA_F32_16x16x128_F8F6F4,  16x128 FP4/6/8 x 128x16 FP4/6/8 = 16x16 F32
             // {matrix_instruction(16, 16, 128, data_type_t::Float8), 8},

             // F6
             // V_WMMA_F32_16x16x128_F8F6F4,  16x128 FP4/6/8 x 128x16 FP4/6/8 = 16x16 F32
             {matrix_instruction(16, 16, 128, data_type_t::Float6), 32},

             // F4
             // V_WMMA_F32_16x16x128_F8F6F4,  16x128 FP4/6/8 x 128x16 FP4/6/8 = 16x16 F32
             // V_WMMA_F32_32x16x128_F4
             {matrix_instruction(16, 16, 128, data_type_t::Float4), 16},
             {matrix_instruction(32, 16, 128, data_type_t::Float4), 32},

             // I8
             // V_WMMA_I32_16X16X64_IU8, 16x64 IU8 x 64x16 IU8 = 16x16 I32
             {matrix_instruction(16, 16, 64, data_type_t::Int8), 32},

             // XF32
             // x3 emulation: 3 x V_WMMA_BF16_16X16X32_BF16
             {matrix_instruction(16, 16, 32, data_type_t::XFloat32), 16 * 3},

             // TODO:
             // ComplexFloat
             // ComplexDouble
             // BF6
             // DOT2
         }}};
  // clang-format on

  // ---------------------------------------------------------------------------
  // Data members
  // ---------------------------------------------------------------------------

  architecture_t arch;  ///< GPU architecture type
  size_t N_CU;          ///< Number of Compute Units
  size_t lds_capacity;  ///< Capacity of Local Data Share (LDS) in bytes
  size_t rf_capacity;   ///< Capacity of Register File (RF) in bytes

  double mem1_perf_ratio;  ///< L1/shared memory performance ratio (microbenchmarked)
  double mem2_perf_ratio;  ///< L2 cache performance ratio (microbenchmarked)
  double mem3_perf_ratio;  ///< MALL/HBM performance ratio (microbenchmarked)

  size_t L2_capacity;   ///< Capacity of one L2 cache (one XCD's on CDNA, one AID's on gfx1250) in bytes
  size_t l1_capacity;   ///< Capacity of L1 data cache per CU in bytes (shared across all SIMDs in a CU)
  size_t CU_per_L2;     ///< Compute units per L2 cache domain (derived: N_CU / NUM_XCD)

  double compute_clock_ghz;  ///< Compute clock frequency in GHz
  size_t parallel_mi_cu;     ///< Calibrated parallel matrix-instruction throughput per CU
  std::tuple<double, double, double>
      mem_bw_per_wg_coefficients;  ///< Memory bandwidth coefficients per workgroup (microbenchmarked)
  size_t NUM_XCD;                  ///< Number of XCDs (XGMI Complex Die)
  std::optional<int> pci_chip_id{};  ///< PCI chip ID for gfx950 memory model row (if set)
  /// Most operand bytes per cycle that a kernel can read for the first time with every CU
  /// active (architecture_constants::operand_stream_bw_fraction of mem3_perf_ratio).  0 = the
  /// architecture has no measured value and gemm::compute_total_latency applies no floor; a
  /// hardware_t built from explicit parameters has none either.
  double operand_stream_bw = 0.0;

  // ---------------------------------------------------------------------------
  // Constructors
  // ---------------------------------------------------------------------------

  /**
   * @brief Construct hardware_t with explicit parameters.
   *
   * @param arch GPU architecture type
   * @param N_CU Number of compute units
   * @param lds_capacity LDS capacity in bytes
   * @param rf_capacity RF capacity in bytes
   * @param NUM_XCD Number of XCDs
   * @param mem1_perf_ratio Memory level 1 performance ratio
   * @param mem2_perf_ratio Memory level 2 performance ratio
   * @param mem3_perf_ratio Memory level 3 performance ratio
   * @param L2_capacity L2 cache capacity in bytes
   * @param compute_clock_ghz Compute clock frequency in GHz
   * @param parallel_mi_cu Number of parallel matrix instructions per CU
   * @param mem_bw_per_wg_coefficients Memory bandwidth coefficients per workgroup
   * @param pci_chip_id Optional PCI chip ID stored on this object (default none)
   */
  hardware_t(architecture_t arch,
             size_t N_CU,
             size_t lds_capacity,
             size_t rf_capacity,
             size_t NUM_XCD,
             double mem1_perf_ratio,
             double mem2_perf_ratio,
             double mem3_perf_ratio,
             size_t L2_capacity,
             double compute_clock_ghz,
             size_t parallel_mi_cu,
             std::tuple<double, double, double> mem_bw_per_wg_coefficients,
             std::optional<int> pci_chip_id = std::nullopt);

  /**
   * @brief Construct hardware_t using architecture constants and a clock frequency.
   *
   * Computes memory performance ratios from the provided architecture constants
   * and compute clock, then delegates to the full constructor.
   *
   * @param arch GPU architecture type
   * @param N_CU Number of compute units
   * @param lds_capacity LDS capacity in bytes
   * @param rf_capacity RF capacity in bytes
   * @param constants Architecture-specific constants
   * @param num_xcds Number of XCDs — provided separately from constants so that
   *                 it can come from a runtime query or a known-architecture table
   * @param L2_capacity L2 cache capacity in bytes
   * @param compute_clock_ghz Compute clock frequency in GHz
   * @param memory_clock_ghz Memory clock frequency in GHz
   * @param pci_chip_id Optional PCI chip ID stored on this object (default none)
   */
  hardware_t(architecture_t arch,
             size_t N_CU,
             size_t lds_capacity,
             size_t rf_capacity,
             const architecture_constants& constants,
             size_t num_xcds,
             size_t L2_capacity,
             double compute_clock_ghz,
             double memory_clock_ghz,
             std::optional<int> pci_chip_id = std::nullopt);

  /**
   * @brief Construct hardware_t from HIP device properties.
   *
   * Automatically determines architecture and extracts hardware parameters
   * from the provided HIP device properties structure. Delegates to
   * @ref get_hardware_for_properties with no XCD override.
   *
   * This constructor does **not** call HIP to discover PCI identifiers. If you need
   * gfx950 memory-constant selection from PCI (e.g. low 16 bits @c 0x75a8 for the \c id75a8
   * row), pass @p pci_chip_id explicitly (for example from @c hipDeviceGetAttribute with
   * @c hipDeviceAttributePciChipId). When @p pci_chip_id is @c std::nullopt, gfx950 uses
   * the default \c id75a0 row and the \c pci_chip_id field on this object is unset.
   *
   * @param properties HIP device properties structure
   * @param pci_chip_id Optional PCI chip id forwarded to @ref get_arch_constants for gfx950;
   *                    Origami does not query HIP when omitted.
   */
  hardware_t(hipDeviceProp_t properties, std::optional<int> pci_chip_id = std::nullopt);

  /**
   * @brief Copy constructor.
   *
   * @param other Another hardware_t instance to copy from
   */
  hardware_t(const hardware_t& other);

  /**
   * @brief Create hardware_t instance from HIP device properties.
   *
   * @param properties HIP device properties structure
   * @param num_xcds_override If non-zero, use this XCD count instead of
   *                          the hardcoded default. Passed by
   *                          get_hardware_for_device() after a runtime query.
   * @param pci_chip_id Optional PCI chip ID (e.g. from @c hipDeviceAttributePciChipId).
   *                    For gfx950, @c 0x75a8 (low 16 bits) maps to @ref id75a8; @c std::nullopt
   *                    and other values use @ref id75a0. Origami does not query HIP for this.
   * @return hardware_t Configured hardware instance
   */
  static hardware_t get_hardware_for_properties(
      hipDeviceProp_t properties,
      size_t num_xcds_override           = 0,
      std::optional<int> pci_chip_id = std::nullopt);

  // ---------------------------------------------------------------------------
  // Static factory methods (construct hardware_t from device / arch / props)
  // ---------------------------------------------------------------------------

  /**
   * @brief Create hardware_t instance for a specific HIP device.
   *
   * Queries the specified HIP device and creates a hardware_t instance
   * with the appropriate architecture and parameters.
   *
   * @param deviceId HIP device ID
   * @return hardware_t Configured hardware instance for the device
   */
  static hardware_t get_hardware_for_device(int deviceId);

  /**
   * @brief Create hardware_t instance for a specific HIP device using
   *        caller-provided properties.
   *
   * Same as @ref get_hardware_for_device(int) but uses the supplied
   * `hipDeviceProp_t` instead of re-querying via `hipGetDeviceProperties`.
   * Callers that have already adjusted fields on `prop` (for example,
   * overriding `multiProcessorCount` with
   * `hipDeviceAttributePhysicalMultiProcessorCount` on multi-XCC
   * architectures) should use this overload so those adjustments are
   * preserved. The runtime XCC query
   * (`hipDeviceAttributeNumberOfXccs` on HIP 7+) is still performed
   * against `deviceId`.
   * Accepts a caller-supplied PCI chip ID (e.g. from
   * `hipDeviceAttributePciChipId` upstream). When @p pci_chip_id is
   * `std::nullopt`, PCI chip ID is queried at runtime on HIP 7+ for gfx950.
   *
   * @param deviceId HIP device ID used to query the XCC count
   * @param prop     Caller-owned device properties to model from
   * @param pci_chip_id Optional PCI chip ID for gfx950 memory-constant selection
   * @return hardware_t Configured hardware instance for the device
   */
  static hardware_t get_hardware_for_device(
      int deviceId,
      hipDeviceProp_t const& prop,
      std::optional<int> pci_chip_id = std::nullopt);

  /**
   * @brief Create hardware_t instance for a specific architecture with specified parameters.
   *
   * Creates a hardware instance using the specified architecture and hardware parameters.
   * Useful for analytical modeling when actual hardware is not available.
   *
   * @param arch Architecture enum value
   * @param N_CU Number of compute units
   * @param lds_capacity LDS capacity in bytes
   * @param rf_capacity rf capacity in bytes
   * @param L2_capacity L2 cache capacity in bytes
   * @param compute_clock_khz Compute clock in KHz
   * @param pci_chip_id Optional PCI chip ID for gfx950 memory-constant selection; see
   *                    @ref get_hardware_for_properties.
   * @return hardware_t Configured hardware instance
   * @throws std::runtime_error if architecture is not supported
   */
  static hardware_t get_hardware_for_arch(
      architecture_t arch,
      size_t N_CU,
      size_t lds_capacity,
      size_t rf_capacity,
      size_t L2_capacity,
      int compute_clock_khz,
      std::optional<int> pci_chip_id = std::nullopt);

  // ---------------------------------------------------------------------------
  // Static query methods (arch-keyed lookups, no hardware_t instance needed)
  // ---------------------------------------------------------------------------

  /**
   * @brief Get the default (hardcoded) XCD count for a known architecture.
   *
   * Legacy fallback table for architectures that predate the runtime XCC
   * query (hipDeviceAttributeNumberOfXccs, HIP 7.0+). Do NOT add new
   * architectures here — new hardware should rely solely on the runtime
   * query via get_hardware_for_device(). Throws for architectures not in
   * the table.
   *
   * @param arch Architecture enum value
   * @return Number of XCDs for the architecture
   * @throws std::runtime_error if the architecture has no hardcoded default
   */
  static size_t get_default_num_xcds(architecture_t arch);

  /**
   * @brief Get the default L2 cache-line size (in bytes) for an architecture.
   *
   * Returns the per-arch L2 cache-line size used for the StreamK per-queue
   * counter stride (currently uniform 128 B across supported archs).
   *
   * @param arch Architecture enum value
   * @return L2 cache-line size in bytes
   */
  static size_t get_default_cache_line_bytes(architecture_t arch);

  /**
   * @brief Return the L1 data cache capacity per CU for a given architecture.
   */
  static constexpr size_t get_l1_capacity(architecture_t arch) noexcept {
    return get_arch_constants(arch).l1_capacity;
  }

  /**
   * @brief Return the LDS read bandwidth per CU in bytes per clock.
   *
   * 32 four-byte banks (128 B/clk) through CDNA3 and on RDNA; CDNA4 doubles the
   * bank count and read bandwidth to 256 B/clk, and gfx1250 keeps 64 banks.
   */
  static constexpr size_t get_lds_read_bytes_per_clk(architecture_t arch) noexcept {
    switch (arch) {
      case architecture_t::gfx950:
      case architecture_t::gfx1250: return 256;
      default: return 128;
    }
  }

  /**
   * @brief Check if the hardware described by properties is supported.
   *
   * Determines whether the GPU architecture represented by the device
   * properties is supported by the analytical model.
   *
   * @param properties HIP device properties structure
   * @return true if the architecture is supported, false otherwise
   */
  static bool is_hardware_supported(hipDeviceProp_t properties);

  // ---------------------------------------------------------------------------
  // Instance query methods (require a constructed hardware_t)
  // ---------------------------------------------------------------------------

  /**
   * @brief Print hardware details to stdout.
   *
   */
  void print() const;

  /**
   * @brief Get matrix instruction latency for given instruction parameters.
   *
   *
   * @param MI_M Matrix instruction M dimension
   * @param MI_N Matrix instruction N dimension
   * @param MI_K Matrix instruction K dimension
   * @param mi_input_type Input data type for the matrix instruction
   * @return size_t Instruction latency in cycles, or 0 if not found
   */
  size_t get_mi_latency(size_t MI_M, size_t MI_N, size_t MI_K, data_type_t mi_input_type) const;

  /**
   * @brief Get valid matrix instruction dimensions for a given datatype.
   *
   * Returns a list of valid matrix instruction dimensions (M, N, K) for
   * the specified datatype on the current hardware architecture. Multiple
   * dimensions may be available for the same datatype.
   *
   * @param mi_input_type Input data type for the matrix instruction
   * @return std::vector<dim3_t> List of valid dimensions for the datatype
   */
  std::vector<dim3_t> get_valid_matrix_instructions(data_type_t mi_input_type) const;

  /**
   * @brief Get recommended matrix instruction dimensions for a given datatype.
   *
   * Returns the single best matrix instruction dimension for the specified datatype
   * based on throughput (M*N*K/latency). If multiple instructions are available,
   * returns the one with the highest throughput.
   *
   * @param mi_input_type Input data type for the matrix instruction
   * @return dim3_t Recommended dimension for the datatype. Returns {0,0,0} if not supported.
   */
  dim3_t get_recommended_matrix_instruction(data_type_t mi_input_type) const;

  /**
   * @brief Check if the architecture has MALL (Memory Attached Last Level).
   *
   * @return true if the architecture has MALL, false otherwise
   */
  bool has_MALL() const;

  /// gfx1250 (CDNA5): the XCDs of an AID share one L2, tensor DMA, no MALL.  Every other
  /// architecture keeps the CDNA model.
  bool is_cdna5() const { return arch == architecture_t::gfx1250; }

  /// Number of L2 domains: on gfx1250 one per AID of up to 4 XCDs, assuming a part with fewer
  /// XCDs spreads them evenly over as few AIDs as hold them; one per XCD on every other
  /// architecture.
  size_t num_l2_domains() const {
    // gfx1250: the XCDs of an AID share one L2.
    constexpr size_t GFX1250_MAX_XCD_PER_L2 = 4;
    const size_t per_l2 = is_cdna5() ? GFX1250_MAX_XCD_PER_L2 : 1;
    return std::max<size_t>((NUM_XCD + per_l2 - 1) / per_l2, 1);
  }

  /// XCDs that share one L2 (the last domain may hold fewer).
  size_t xcd_per_l2_domain() const {
    const size_t domains = num_l2_domains();
    return std::max<size_t>((NUM_XCD + domains - 1) / domains, 1);
  }

  /// XCD that runs the workgroup (or whole cluster) with dispatch id `id`.  Dispatch is
  /// round-robin over the XCDs, starting at XCD 0, or at the last XCD on gfx1250, so id i runs
  /// on XCD (i + NUM_XCD - 1) % NUM_XCD there.
  size_t dispatch_xcd(size_t id) const {
    // Current behaviour: on gfx1250 dispatch id 0 lands on the last XCD (XCC 7 on all GPUs
    // measured).  To be fixed later with ClusterAIDRemapping.
    constexpr bool GFX1250_DISPATCH_STARTS_AT_LAST_XCD = true;
    const size_t n = NUM_XCD > 0 ? NUM_XCD : 1;
    return (is_cdna5() && GFX1250_DISPATCH_STARTS_AT_LAST_XCD) ? (id + n - 1) % n : id % n;
  }

  /// Capacity of one L2 domain in bytes (L2_capacity is one L2's, on every architecture).
  size_t l2_domain_capacity() const { return L2_capacity; }

  /**
   * @brief Check if hardware supports native TF32 matrix instructions.
   *
   * If TF32/XFloat32 is not natively supported, then emulation is required which has some overhead.
   *
   * @return true if the architecture has TF32 matrix instructions
   */
  bool has_native_TF32() const;

 private:
  // ---------------------------------------------------------------------------
  // Private helpers
  // ---------------------------------------------------------------------------

  /**
   * @brief Extract substring before the first colon character.
   *
   * Helper function used for parsing architecture names from device
   * property strings (e.g., extracting "gfx90a" from "gfx90a:...").
   *
   * @param input Input string to parse
   * @return std::string Substring before the first colon, or entire string if no colon found
   */
  static std::string get_before_first_colon(const std::string& input);

  /**
   * @brief True when PCI chip id selects gfx950 id75a8 microbenchmark row.
   *
   * Matches HIP @c hipDeviceAttributePciChipId style encodings: low 16 bits @c 0x75a8
   * (device id as printed in hex, e.g. @c 0x75a8).
   */
  static constexpr bool gfx950_pci_chip_selects_id75a8(
      std::optional<int> pci_chip_id) noexcept {
    if (!pci_chip_id.has_value()) { return false; }
    const unsigned v = static_cast<unsigned>(*pci_chip_id);
    return (v & 0xFFFFu) == 0x75a8u;
  }
};

/**
 * @brief Resolve the number of compute units to model against.
 *
 * Central helper for honoring a caller-supplied CU budget (problem.num_cus).
 * Returns @p requested_num_cus when it is a positive cap below the physical
 * count, otherwise the full hardware count. Used across solution selection and
 * mapping so that a budget of <= 0 preserves the "use all CUs" behaviour.
 *
 * @param requested_num_cus Requested CU budget (<= 0 = use all CUs). A signed
 *                          type so that invalid/negative inputs are absorbed
 *                          here rather than wrapping to a huge unsigned value.
 * @param hardware_num_cus Physical number of compute units (hardware_t::N_CU).
 * @return std::size_t Effective number of usable compute units.
 */
ORIGAMI_EXPORT std::size_t resolve_num_cus(std::int64_t requested_num_cus,
                                           std::size_t hardware_num_cus);
}  // namespace origami
