// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "origami/edit_delta.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "origami/gemm.hpp"
#include "origami/math.hpp"
#include "origami/simulator/tensilelite/formocast_simulator.hpp"

namespace origami::edit_delta {
namespace {

bool usable(double value) { return value > 0 && value < std::numeric_limits<double>::max(); }

const char* analytical_limit(const hardware_t& hardware,
                             const config_t& base,
                             const config_t& edited) {
  auto split = [](const config_t& config) {
    return config.has_tensile_params() ? config.tensile().global_split_u : 1;
  };
  if (split(base) != split(edited))
    return "Stock grid estimation does not read GlobalSplitU; it uses one workgroup per tile.";
  if (base.workgroup_mapping != edited.workgroup_mapping &&
      (!hardware.is_cdna5() || !base.has_tensile_params() || !edited.has_tensile_params()))
    return "Stock estimation does not read WorkGroupMapping here; fixed mapping requires gfx1250 "
           "and TensileLite parameters.";
  return nullptr;
}

double analytical(const problem_t& problem, const hardware_t& hardware, config_t config) {
  config.prediction_mode = prediction_modes_t::estimation;
  const double cycles    = gemm::compute_total_latency(problem, hardware, config);
  return usable(cycles) ? cycles / (hardware.compute_clock_ghz * 1000) : cycles;
}

// Formocast's own table says which architectures it simulates.
Formocast::HardwareConstants simulated_device(const hardware_t& hardware) {
  try {
    return Formocast{}.getHardwareConstants(hardware.arch);
  } catch (const std::runtime_error&) {
    throw std::invalid_argument("unsupported Formocast architecture");
  }
}

double simulation(const problem_t& problem, const hardware_t& hardware, config_t config) {
  const auto constants = simulated_device(hardware);
  // Formocast sizes operands in whole bytes.
  for (auto type : {problem.a_dtype, problem.b_dtype, problem.d_dtype, problem.mi_dtype})
    if (datatype_to_bits(type) % 8)
      throw std::invalid_argument("unsupported data type: Formocast models whole-byte types");
  const auto& params = config.tensile();
  // Without loop clocks Formocast would charge no time for the math.
  if (params.math_clocks_unrolled_loop <= 0)
    throw std::invalid_argument("invalid loop clocks for Formocast");
  if (params.global_split_u > 1 && params.global_accumulation != 2 &&
      params.global_accumulation != 3)
    throw std::invalid_argument("Formocast models GlobalSplitU > 1 only with _GlobalAccumulation "
                                "MultipleBuffer or MultipleBufferSingleKernel");
  const int group = params.workgroup_mapping_xcc_group;
  if ((group > 0 ? group : static_cast<int>(constants.NumCUs)) %
      std::max(params.workgroup_mapping_xcc, 1))
    throw std::invalid_argument("Formocast requires XCC to divide the XCC group");
  if (hardware.N_CU != constants.NumCUs || (problem.num_cus && problem.num_cus != hardware.N_CU))
    throw std::invalid_argument("Formocast requires the full device");
  // Formocast counts the elements of a tile along K in 32 bits.
  const size_t width = std::max<size_t>(std::max(config.mt.m, config.mt.n), 1);
  const size_t split = static_cast<size_t>(std::max<int>(params.global_split_u, 1));
  if (math::safe_ceil_div(problem.size.k, split) >
      std::numeric_limits<std::uint32_t>::max() / width)
    throw std::invalid_argument("invalid problem dimensions for Formocast");
  config.prediction_mode = prediction_modes_t::simulation;
  const double us        = gemm::compute_total_latency(problem, hardware, config);
  if (us == 9999999.9) throw std::invalid_argument("Formocast rejected the launch");
  return us;
}

// The config fields that config_t's equality does not compare.
bool same_launch(const config_t& base, const config_t& edited) {
  return base.index == edited.index && base.occupancy == edited.occupancy &&
         base.grid_selection == edited.grid_selection &&
         base.workspace_size == edited.workspace_size &&
         base.workspace_size_per_elem_c == edited.workspace_size_per_elem_c &&
         base.non_temporal_a_available == edited.non_temporal_a_available &&
         base.non_temporal_b_available == edited.non_temporal_b_available;
}

bool same_incumbent(config_t base, config_t edited) {
  const bool split_changed = base.tensile().global_split_u != edited.tensile().global_split_u;
  if (split_changed && base.workgroup_mapping != edited.workgroup_mapping) return false;
  edited.tensile().global_split_u = base.tensile().global_split_u;
  edited.workgroup_mapping        = base.workgroup_mapping;
  edited.prediction_mode          = base.prediction_mode;
  return base == edited && same_launch(base, edited);
}

void validate(const problem_t& problem, const hardware_t& hardware, const config_t& config) {
  using arch = hardware_t::architecture_t;
  if (static_cast<unsigned>(hardware.arch) >= static_cast<unsigned>(arch::Count) ||
      !hardware.NUM_XCD || hardware.NUM_XCD > 32 || hardware.N_CU < hardware.NUM_XCD ||
      !hardware.parallel_mi_cu || !hardware.CU_per_L2 || !hardware.L2_capacity ||
      !hardware.lds_capacity || !usable(hardware.compute_clock_ghz) ||
      !usable(hardware.mem1_perf_ratio) || !usable(hardware.mem2_perf_ratio) ||
      !usable(hardware.mem3_perf_ratio) || hardware.N_CU / hardware.NUM_XCD >= 128)
    throw std::invalid_argument("invalid or unsupported hardware profile");
  for (auto axis : {problem.size.m, problem.size.n, problem.size.k, problem.batch})
    if (!axis || axis > std::numeric_limits<int>::max() / 16)
      throw std::invalid_argument("invalid problem dimensions");
  // The size check accepts the 4- and 6-bit types.
  for (auto type : {problem.a_dtype, problem.b_dtype, problem.d_dtype, problem.mi_dtype})
    if (datatype_to_bits(type) <= 0) throw std::invalid_argument("unsupported data type");
  for (auto layout : {problem.a_transpose, problem.b_transpose})
    if (layout != transpose_t::N && layout != transpose_t::T)
      throw std::invalid_argument("invalid operand layout");
  if (config.has_tensile_params() && config.tensile().global_accumulation == 4)
    throw std::invalid_argument("PartialsBuffer is a Stream-K reduction, not a grid edit");
  if (!config.is_valid() || config.target != target_t::tensilelite || config.stream_k ||
      config.cluster_dim != dim3_t{1, 1, 1} || config.mt.m > 1024 || config.mt.n > 1024 ||
      config.mt.k > 1024 || config.occupancy > 64)
    throw std::invalid_argument("expected a valid, unclustered TensileLite grid kernel");
  for (auto width : {config.grvw_a,
                     config.grvw_b,
                     config.gwvw_d,
                     static_cast<size_t>(config.vector_width_a),
                     static_cast<size_t>(config.vector_width_b)})
    if (!width || width > 64) throw std::invalid_argument("invalid vector width");
  const auto instructions = hardware.get_valid_matrix_instructions(problem.mi_dtype);
  if (std::find(instructions.begin(), instructions.end(), config.mi) == instructions.end())
    throw std::invalid_argument("unsupported matrix instruction");
  const auto params = config.has_tensile_params() ? config.tensile() : tensile_params_t{};
  const auto wave   = params.wavefront_size ? static_cast<size_t>(params.wavefront_size)
                                            : hardware.wavefront_size();
  if ((wave != 32 && wave != 64) || wave < hardware.wavefront_size() || !params.wave_num ||
      params.wave_num > 1024 / wave || params.wave_group_m <= 0 || params.wave_group_m > 32 ||
      params.wave_group_n <= 0 || params.wave_group_n > 32 || params.local_split_u <= 0 ||
      params.local_split_u > 32 ||
      static_cast<size_t>(params.wave_group_m * params.wave_group_n * params.local_split_u) !=
          params.wave_num)
    throw std::invalid_argument("invalid wave geometry");
  if ((params.depth_u && params.depth_u != config.mt.k) || params.num_loads_coalesced_a <= 0 ||
      params.num_loads_coalesced_a > 1024 || params.num_loads_coalesced_b <= 0 ||
      params.num_loads_coalesced_b > 1024 || params.prefetch_global_read < 0 ||
      params.prefetch_global_read > 16 || params.math_clocks_unrolled_loop < 0 ||
      params.global_accumulation < 0 || params.global_accumulation > 4)
    throw std::invalid_argument("invalid TensileLite parameters");
  const int xcc = params.workgroup_mapping_xcc;
  if (!config.workgroup_mapping || config.workgroup_mapping < -1024 ||
      config.workgroup_mapping > 1024 || xcc <= 0 || xcc > 32 || (xcc & (xcc - 1)) ||
      params.workgroup_mapping_xcc_group < -1 || params.workgroup_mapping_xcc_group > 1023)
    throw std::invalid_argument("invalid or unresolved workgroup mapping");
  if (params.global_split_u <= 0 || params.global_split_u > 1024 ||
      static_cast<size_t>(params.global_split_u) > math::safe_ceil_div(problem.size.k, config.mt.k))
    throw std::invalid_argument("invalid GlobalSplitU for this K and DepthU");
  const size_t rows               = math::safe_ceil_div(problem.size.m, config.mt.m);
  const size_t columns            = math::safe_ceil_div(problem.size.n, config.mt.n);
  constexpr size_t max_workgroups = 1u << 22;
  if (rows > max_workgroups / columns / problem.batch / params.global_split_u)
    throw std::invalid_argument("grid exceeds the scorer's workgroup limit");
}

}  // namespace

// eval_ms_median is a fixed reference for the CPU cost of one comparison. The
// "[edit_delta][latency]" test case prints the median of the host it runs on.
const registry_t& backends() {
  static const registry_t registry{
      {"origami-analytical",
       {"analytical", 0.000811, "not applicable", analytical, analytical_limit}},
      {"formocast", {"simulation", 0.012919, "unmeasured", simulation}}};
  return registry;
}

namespace {

result_t compare(const problem_t& problem,
                 const hardware_t& hardware,
                 const config_t& base,
                 const config_t& edited,
                 const backend_t& model) {
  try {
    if (model.unsupported_reason) {
      if (const auto* reason = model.unsupported_reason(hardware, base, edited))
        return {status_t::unsupported, reason};
    }
    auto evaluate = [&](config_t config) {
      validate(problem, hardware, config);
      const double us = model.evaluate_us(problem, hardware, config);
      if (!usable(us)) throw std::invalid_argument("backend rejected the launch");
      return us;
    };
    const double base_us = evaluate(base);
    const double edit_us = evaluate(edited);
    const double delta   = 100.0 * ((edit_us - base_us) / base_us);
    if (!std::isfinite(delta)) return {status_t::error, "non-finite delta"};
    return {status_t::ok, "", base_us, edit_us, delta};
  } catch (const std::invalid_argument& error) {
    return {status_t::unsupported, error.what()};
  } catch (const std::exception& error) { return {status_t::error, error.what()}; } catch (...) {
    return {status_t::error, "backend evaluation failed"};
  }
}

}  // namespace

result_t score(const problem_t& problem,
               const hardware_t& hardware,
               const config_t& base,
               const config_t& edited,
               std::string_view backend,
               const registry_t& registry) {
  const auto found = registry.find(backend);
  if (found == registry.end()) return {status_t::unsupported, "unknown backend"};
  const auto& model = found->second;
  if (!model.evaluate_us) return {status_t::error, "missing evaluator"};
  if (!base.has_tensile_params() || !edited.has_tensile_params())
    return {status_t::unsupported, "expected TensileLite kernels"};
  if (!same_incumbent(base, edited))
    return {status_t::unsupported, "expected only a GSU or WGM edit on one incumbent"};
  return compare(problem, hardware, base, edited, model);
}

result_t score_kernels(const problem_t& problem,
                       const hardware_t& hardware,
                       const config_t& base,
                       const config_t& edited,
                       std::string_view backend,
                       const registry_t& registry) {
  const auto found = registry.find(backend);
  if (found == registry.end()) return {status_t::unsupported, "unknown backend"};
  const auto& model = found->second;
  if (!model.evaluate_us) return {status_t::error, "missing evaluator"};
  if (!base.has_tensile_params() || !edited.has_tensile_params())
    return {status_t::unsupported, "expected TensileLite kernels"};
  if (!same_launch(base, edited) || base.workgroup_mapping != edited.workgroup_mapping ||
      base.tensile().global_split_u != edited.tensile().global_split_u)
    return {status_t::unsupported, "expected the same launch for both kernels"};
  auto other            = edited;
  other.prediction_mode = base.prediction_mode;
  if (base == other)
    return {status_t::unsupported, "The model reads no field that this edit changes."};
  return compare(problem, hardware, base, edited, model);
}

}  // namespace origami::edit_delta
