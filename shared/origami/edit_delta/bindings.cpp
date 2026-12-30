// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "origami/edit_delta.hpp"
#include "origami/gemm.hpp"
#include "origami/gemm_intermediates.hpp"
#include "origami/origami.hpp"
#include "origami/simulator/tensilelite/formocast_simulator.hpp"
#include "origami/streamk.hpp"
#include "reference_devices.hpp"
#include "rocisa/include/enum.hpp"

namespace nb = nanobind;

namespace {
using namespace origami;
using arch_t = hardware_t::architecture_t;

// The architectures of Origami's hardware table, in enum order.
std::vector<std::string> architecture_names() {
  std::vector<std::string> names;
  for (int index = 0; index < static_cast<int>(arch_t::Count); ++index)
    names.emplace_back(hardware_t::arch_enum_to_name(static_cast<arch_t>(index)));
  return names;
}

[[noreturn]] void no_profile(const std::string& why) {
  const std::string message = "unsupported hardware profile: " + why;
  throw nb::value_error(message.c_str());
}

arch_t architecture(const std::string& name) {
  const auto found = hardware_t::arch_name_to_enum(name);
  if (found != arch_t::Count) return found;
  std::string known;
  for (const auto& item : architecture_names()) known += (known.empty() ? "" : ", ") + item;
  no_profile("Origami's hardware table names no architecture " + name + " (it names " + known +
             ")");
}

long long number(const nb::dict& record, const char* key) {
  if (!record.contains(key) || record[key].is_none())
    no_profile(std::string("the device record has no ") + key);
  try {
    return nb::cast<long long>(record[key]);
  } catch (const std::exception&) {
    no_profile(std::string("the device record's ") + key + " is not an integer");
  }
}

// A count, size or rate of a device. It is at least 1 and fits the field Origami stores it in.
long long positive(const nb::dict& record,
                   const char* key,
                   long long limit = std::numeric_limits<int>::max()) {
  const long long value = number(record, key);
  if (value < 1 || value > limit)
    no_profile(std::string("the device record's ") + key + " is " + std::to_string(value) +
               ", not a value from 1 to " + std::to_string(limit));
  return value;
}

std::optional<int> optional_number(const nb::dict& record, const char* key) {
  if (!record.contains(key) || record[key].is_none()) return std::nullopt;
  const long long value = number(record, key);
  if (value < 0 || value > std::numeric_limits<int>::max())
    no_profile(std::string("the device record's ") + key + " is " + std::to_string(value));
  return static_cast<int>(value);
}

// An attribute the runtime queries from HIP separately, such as the XCC count or the PCI chip
// id. A properties record must state it, as the number HIP reports or as null where HIP reports
// none. With null, Origami's default applies, as in the runtime.
std::optional<int> stated(const nb::dict& record, const char* key, long long least) {
  if (!record.contains(key))
    no_profile(std::string("the device record does not state ") + key +
               " (the value HIP reports, or null where it reports none)");
  if (record[key].is_none()) return std::nullopt;
  const long long value = number(record, key);
  if (value < least || value > std::numeric_limits<int>::max())
    no_profile(std::string("the device record's ") + key + " is " + std::to_string(value));
  return static_cast<int>(value);
}

// The uniform summation order a hipBLASLt handle starts with on the device, 0 or 1.
bool handle_order(const nb::dict& record) {
  const long long value = number(record, "uniformSummationOrder");
  if (value != 0 && value != 1)
    no_profile("the device record's uniformSummationOrder is " + std::to_string(value) +
               ", not 0 or 1");
  return value == 1;
}

// The reference device records of edit_delta/devices.json.
nb::list reference_devices() {
  const auto document =
      nb::module_::import_("json").attr("loads")(origami::edit_delta::reference_devices_json);
  return nb::cast<nb::list>(document["devices"]);
}

// A caller either replays the runtime's ranking or scores an edit of a tuned logic file.
enum class purpose_t { rank, score };

// The reference record of an architecture. Ranking replays the runtime, so it prefers a record
// of device properties. Edit scoring prefers the nominal device that the logic files name. An
// architecture without a record is refused by name.
nb::dict reference_device(const std::string& arch, purpose_t purpose) {
  architecture(arch);
  const char* preferred = purpose == purpose_t::rank ? "properties" : "nominal";
  nb::object fallback   = nb::none();
  for (nb::handle item : reference_devices()) {
    const auto record = nb::cast<nb::dict>(item);
    if (nb::cast<std::string>(record["arch"]) != arch) continue;
    if (nb::cast<std::string>(record["kind"]) == preferred) return record;
    if (fallback.is_none()) fallback = record;
  }
  if (fallback.is_none())
    no_profile("no device record for " + arch +
               ": pass one (kind 'properties' with the hipDeviceProp_t fields "
               "multiProcessorCount, sharedMemPerBlock, regsPerBlock, l2CacheSize, clockRate, "
               "memoryClockRate recorded on the device, or kind 'nominal')");
  return nb::cast<nb::dict>(fallback);
}

// Origami's factories throw for a device they cannot model. They also accept values that give
// no usable model, such as no CUs per XCD or a zero clock. Both are refused with the
// architecture named.
template <typename Factory>
hardware_t build(const std::string& arch, Factory&& factory) {
  try {
    const hardware_t hardware = factory();
    auto usable               = [](double value) { return std::isfinite(value) && value > 0; };
    if (!hardware.N_CU || !hardware.NUM_XCD || hardware.NUM_XCD > hardware.N_CU ||
        !hardware.lds_capacity || !hardware.L2_capacity || !usable(hardware.compute_clock_ghz) ||
        !usable(hardware.mem1_perf_ratio) || !usable(hardware.mem2_perf_ratio) ||
        !usable(hardware.mem3_perf_ratio))
      no_profile("the device record of " + arch +
                 " gives no usable compute units, XCDs, capacities, clock or bandwidth");
    return hardware;
  } catch (const nb::builtin_exception&) { throw; } catch (const std::exception& error) {
    no_profile("Origami cannot build " + arch + ": " + error.what());
  }
}

// Builds a hardware profile from a device record with Origami's own factories. A 'properties'
// record takes the runtime's path, hardware_t::get_hardware_for_properties, with the XCC count
// and the PCI chip id the runtime queries. A 'nominal' record takes
// hardware_t::get_hardware_for_arch, which models an architecture without a device.
hardware_t make_hardware(const std::string& arch, const nb::dict& device) {
  const auto named = architecture(arch);
  if (device.contains("arch") && nb::cast<std::string>(device["arch"]) != arch)
    no_profile("the device record is of " + nb::cast<std::string>(device["arch"]) + ", not " +
               arch);
  if (!device.contains("kind") || device["kind"].is_none())
    no_profile("the device record has no kind");
  const auto kind = nb::cast<std::string>(device["kind"]);
  handle_order(device);
  if (kind == "properties") {
    hipDeviceProp_t properties{};
    std::snprintf(properties.gcnArchName, sizeof(properties.gcnArchName), "%s", arch.c_str());
    // Origami doubles the count where HIP reports WGPs, so the limit leaves room for that.
    properties.multiProcessorCount =
        static_cast<int>(positive(device, "multiProcessorCount", 1 << 20));
    properties.sharedMemPerBlock = static_cast<size_t>(positive(device, "sharedMemPerBlock"));
    properties.regsPerBlock      = static_cast<int>(positive(device, "regsPerBlock", 1 << 28));
    properties.l2CacheSize       = static_cast<int>(positive(device, "l2CacheSize"));
    properties.clockRate         = static_cast<int>(positive(device, "clockRate"));
    properties.memoryClockRate   = static_cast<int>(positive(device, "memoryClockRate"));
    const auto xccs              = stated(device, "numXccs", 1);
    const auto chip              = stated(device, "pciChipId", 0);
    return build(arch, [&] {
      return hardware_t::get_hardware_for_properties(
          properties, xccs ? static_cast<size_t>(*xccs) : 0, chip);
    });
  }
  if (kind == "nominal") {
    const auto units = static_cast<size_t>(positive(device, "compute_units", 1 << 20));
    const auto lds   = static_cast<size_t>(positive(device, "lds_capacity"));
    const auto rf    = static_cast<size_t>(positive(device, "rf_capacity"));
    const auto l2    = static_cast<size_t>(positive(device, "l2_capacity"));
    const auto clock = static_cast<int>(positive(device, "compute_clock_khz"));
    const auto chip  = optional_number(device, "pciChipId");
    return build(arch, [&] {
      return hardware_t::get_hardware_for_arch(named, units, lds, rf, l2, clock, chip);
    });
  }
  no_profile("unknown device record kind " + kind + " (expected properties or nominal)");
}

// A hardware profile with its device record and the launch policy the runtime passes into
// ranking (TensileLite's PredictionLibrary.hpp). The summation order defaults to the record's
// uniformSummationOrder. The CU target and the Stream-K scheduling mode default to 0, the
// runtime's defaults.
struct profile_t {
  std::string arch;
  nb::dict device;
  hardware_t hardware;
  bool uniform_summation_order = false;
  size_t num_cus               = 0;
  int scheduling_mode          = 0;

  // ContractionProblemParameters::cuContentionUnknown.
  bool contention_unknown() const { return scheduling_mode == 2 && num_cus == 0; }
};

profile_t make_profile(const std::string& arch, nb::handle device, purpose_t purpose) {
  const auto record =
      device.is_none() ? reference_device(arch, purpose) : nb::cast<nb::dict>(device);
  profile_t profile{arch, record, make_hardware(arch, record)};
  profile.uniform_summation_order = handle_order(record);
  return profile;
}

profile_t rank_profile(const std::string& arch, nb::handle device, nb::handle policy) {
  auto profile = make_profile(arch, device, purpose_t::rank);
  if (!policy.is_none()) {
    const auto flags = nb::cast<nb::dict>(policy);
    for (nb::handle key : flags.keys()) {
      const auto name   = nb::cast<std::string>(key);
      const auto value  = nb::cast<long long>(nb::int_(flags[key]));
      const auto within = [&](long long most) {
        if (value < 0 || value > most)
          throw nb::value_error(("invalid ranking policy value for " + name).c_str());
      };
      if (name == "uniform_summation_order") {
        within(1);
        profile.uniform_summation_order = value == 1;
      } else if (name == "num_cus") {
        within(std::numeric_limits<int>::max());
        profile.num_cus = static_cast<size_t>(value);
      } else if (name == "stream_k_scheduling_mode") {
        within(2);
        profile.scheduling_mode = static_cast<int>(value);
      } else {
        throw nb::value_error(("invalid ranking policy field " + name).c_str());
      }
    }
  }
  return profile;
}

// A ranking entry point takes a profile or an architecture name. A name selects the reference
// record and the default launch policy.
profile_t resolve(nb::handle profile) {
  if (nb::isinstance<nb::str>(profile))
    return make_profile(nb::cast<std::string>(profile), nb::none(), purpose_t::rank);
  return nb::cast<profile_t>(profile);
}

// Mirrors TensileLite's StreamK::Dynamic::bakedQueueCount and queueUnsupported. A dynamic-queue
// Stream-K kernel is generated for Origami's default XCD count of the architecture. The device
// must have that count, and it must be a power of two.
size_t baked_queue_count(const hardware_t& hardware) {
  try {
    return hardware_t::get_default_num_xcds(hardware.arch);
  } catch (const std::exception&) { return 0; }
}

bool queue_unsupported(const hardware_t& hardware) {
  const size_t baked = baked_queue_count(hardware), xcds = hardware.NUM_XCD;
  return baked == 0 || xcds == 0 || (xcds & (xcds - 1)) != 0 || xcds != baked;
}

nb::dict describe(const std::string& arch, const nb::dict& device, const hardware_t& hardware) {
  nb::dict result;
  result["arch"]              = arch;
  result["N_CU"]              = hardware.N_CU;
  result["NUM_XCD"]           = hardware.NUM_XCD;
  result["CU_per_L2"]         = hardware.CU_per_L2;
  result["compute_clock_ghz"] = hardware.compute_clock_ghz;
  result["lds_capacity"]      = hardware.lds_capacity;
  result["rf_capacity"]       = hardware.rf_capacity;
  result["L2_capacity"]       = hardware.L2_capacity;
  result["wavefront_size"]    = hardware.wavefront_size();
  result["parallel_mi_cu"]    = hardware.parallel_mi_cu;
  result["mem1_perf_ratio"]   = hardware.mem1_perf_ratio;
  result["mem2_perf_ratio"]   = hardware.mem2_perf_ratio;
  result["mem3_perf_ratio"]   = hardware.mem3_perf_ratio;
  result["pci_chip_id"]       = hardware.pci_chip_id ? nb::cast(*hardware.pci_chip_id) : nb::none();
  result["dynamic_queue"]     = !queue_unsupported(hardware);
  result["device"]            = device;
  // Formocast keeps its own table of architectures.
  try {
    const auto constants = Formocast{}.getHardwareConstants(hardware.arch);
    nb::dict simulator;
    simulator["NumCUs"]          = constants.NumCUs;
    simulator["NumXCDs"]         = constants.NumXCDs;
    simulator["L2CacheCapacity"] = constants.L2CacheCapacity;
    simulator["boost_frequency"] = constants.boost_frequency;
    simulator["math_frequency"]  = constants.math_frequency;
    simulator["mem_frequency"]   = constants.mem_frequency;
    result["formocast"]          = simulator;
  } catch (const std::runtime_error&) { result["formocast"] = nb::none(); }
  return result;
}

nb::dict hardware_profile(const std::string& arch, nb::handle device) {
  const auto profile = make_profile(arch, device, purpose_t::score);
  return describe(profile.arch, profile.device, profile.hardware);
}

// What a ranking of `arch` is built from. 'exact' is true for a properties record, which is
// built the way the runtime builds its hardware.
nb::dict runtime_profile_source(const std::string& arch, nb::handle device) {
  const auto profile = make_profile(arch, device, purpose_t::rank);
  nb::dict result;
  result["arch"]        = arch;
  result["kind"]        = profile.device["kind"];
  result["exact"]       = nb::cast<std::string>(profile.device["kind"]) == "properties";
  result["reference"]   = device.is_none();
  result["device"]      = profile.device;
  result["hardware"]    = describe(profile.arch, profile.device, profile.hardware);
  result["constructor"] = nb::cast<bool>(result["exact"])
                              ? "origami::hardware_t::get_hardware_for_properties"
                              : "origami::hardware_t::get_hardware_for_arch";
  return result;
}

int field(const nb::dict& source, const char* name, int fallback = 0) {
  return source.contains(name) ? nb::cast<int>(source[name]) : fallback;
}

// TensileLite's type table (rocisa::DataType) is joined to Origami's (data_type_t) by name.
// The two enums use the same names.
data_type_t origami_named(const std::string& name) {
  for (int index = 0; index < static_cast<int>(data_type_t::Count); ++index)
    if (datatype_to_string(static_cast<data_type_t>(index)) == name)
      return static_cast<data_type_t>(index);
  return data_type_t::None;
}

struct type_row_t {
  int id;
  std::string name;
  data_type_t direct    = data_type_t::None;  // the Origami type of the same name
  data_type_t operand_a = data_type_t::None;  // as the type of A, C, D or the instruction
  data_type_t operand_b = data_type_t::None;  // as the type of B
};

// A mixed type names the type of A and then the type of B, as in "Float8BFloat8". A "_fnuz"
// suffix applies to both.
bool split_mixed(const std::string& name, data_type_t& first, data_type_t& second) {
  const std::string suffix = "_fnuz";
  const bool tagged        = name.size() > suffix.size() &&
                      name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
  const std::string stem = tagged ? name.substr(0, name.size() - suffix.size()) : name;
  for (size_t cut = 1; cut < stem.size(); ++cut) {
    first  = origami_named(stem.substr(0, cut) + (tagged ? suffix : ""));
    second = origami_named(stem.substr(cut) + (tagged ? suffix : ""));
    if (first != data_type_t::None && second != data_type_t::None) return true;
  }
  return false;
}

const std::vector<type_row_t>& type_table() {
  static const std::vector<type_row_t> table = [] {
    std::vector<type_row_t> rows;
    for (int id = 0; id < static_cast<int>(rocisa::DataType::Count); ++id) {
      type_row_t row{id, rocisa::toString(static_cast<rocisa::DataType>(id))};
      row.direct    = origami_named(row.name);
      row.operand_a = row.operand_b = row.direct;
      data_type_t first, second;
      if (split_mixed(row.name, first, second)) {
        row.operand_a = first;
        row.operand_b = second;
      }
      rows.push_back(row);
    }
    return rows;
  }();
  return table;
}

// The Origami type of a TensileLite type id. An id outside the table is refused. So is a type
// without an Origami counterpart, such as a scale type, and the error names it.
data_type_t dtype(int id, bool operand_b = false) {
  const auto& table = type_table();
  if (id < 0 || id >= static_cast<int>(table.size())) {
    const std::string message =
        "unsupported data type: TensileLite's type table has no id " + std::to_string(id);
    throw nb::value_error(message.c_str());
  }
  const auto found = operand_b ? table[id].operand_b : table[id].operand_a;
  if (found == data_type_t::None) {
    const std::string message = "unsupported data type: Origami has no type for TensileLite's " +
                                table[id].name + " (id " + std::to_string(id) + ")";
    throw nb::value_error(message.c_str());
  }
  return found;
}

nb::list data_types() {
  nb::list rows;
  auto named = [](data_type_t type) {
    return type == data_type_t::None ? nb::none() : nb::cast(datatype_to_string(type));
  };
  for (const auto& row : type_table()) {
    nb::dict item;
    item["id"]        = row.id;
    item["name"]      = row.name;
    item["bytes"]     = rocisa::dataTypeToBytes(static_cast<rocisa::DataType>(row.id));
    item["origami"]   = named(row.direct);
    item["operand_a"] = named(row.operand_a);
    item["operand_b"] = named(row.operand_b);
    item["bits"] =
        row.operand_a == data_type_t::None ? nb::none() : nb::cast(datatype_to_bits(row.operand_a));
    rows.append(item);
  }
  return rows;
}

// The TensileLite type id the binding reads as an Origami type, or -1.
int type_id(data_type_t type) {
  for (const auto& row : type_table())
    if (row.operand_a == type) return row.id;
  return -1;
}

// The matrix instructions of a profile by Origami type name. Each entry has the type's
// TensileLite id (None without one), its width in bits and rows of [M, N, K, cycles on one CU].
nb::dict instructions(const std::string& arch, nb::handle device) {
  const auto profile = make_profile(arch, device, purpose_t::rank);
  nb::dict result;
  for (int index = 0; index < static_cast<int>(data_type_t::Count); ++index) {
    const auto type = static_cast<data_type_t>(index);
    nb::list rows;
    for (const auto& mi : profile.hardware.get_valid_matrix_instructions(type)) {
      nb::list row;
      row.append(mi.m);
      row.append(mi.n);
      row.append(mi.k);
      row.append(profile.hardware.get_mi_latency(mi.m, mi.n, mi.k, type));
      rows.append(row);
    }
    if (!nb::len(rows)) continue;
    nb::dict entry;
    const int id                             = type_id(type);
    entry["id"]                              = id < 0 ? nb::none() : nb::cast(id);
    entry["bits"]                            = datatype_to_bits(type);
    entry["instructions"]                    = rows;
    result[datatype_to_string(type).c_str()] = entry;
  }
  return result;
}

// Every type field of a problem type must hold an id of TensileLite's table, or a list of ids.
// Fields that no ranking reads are checked too, so a mistyped scale or storage type is refused.
void check_type_ids(const nb::dict& type) {
  const int count = static_cast<int>(type_table().size());
  auto check      = [count](const std::string& name, nb::handle value) {
    int id = -1;
    if (!PyBool_Check(value.ptr()) && nb::isinstance<nb::int_>(value) &&
        nb::try_cast<int>(value, id) && id >= 0 && id < count)
      return;
    const std::string message = "unsupported data type: " + name +
                                " is not an id of TensileLite's type table (" +
                                nb::cast<std::string>(nb::repr(value)) + ")";
    throw nb::value_error(message.c_str());
  };
  for (auto [key, value] : type) {
    const auto name = nb::cast<std::string>(key);
    if (name.find("DataType") == std::string::npos && name != "F32XdlMathOp") continue;
    if (value.is_none()) continue;
    if (nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value))
      for (auto item : value) check(name, item);
    else
      check(name, value);
  }
}

// An MX block extent of a problem type, as a non-negative integer. TensileLite splits the list
// form of MXBlockA and MXBlockB into the K and free-dimension keys (normalizeMXBlockTile), so a
// list is refused here.
size_t mx_block(const nb::dict& type, const char* name) {
  if (!type.contains(name) || type[name].is_none()) return 0;
  int block = -1;
  if (PyBool_Check(type[name].ptr()) || !nb::isinstance<nb::int_>(type[name]) ||
      !nb::try_cast<int>(type[name], block) || block < 0) {
    const std::string message = std::string("invalid ") + name +
                                ": expected a non-negative integer, not " +
                                nb::cast<std::string>(nb::repr(type[name]));
    throw nb::value_error(message.c_str());
  }
  return static_cast<size_t>(block);
}

// A dimension of a problem. Origami divides by M, N and the batch count, so those are at least
// 1. K may be 0.
size_t dimension(const nb::dict& shape, const char* axis, size_t least) {
  const auto value = nb::cast<size_t>(shape[axis]);
  if (value < least) throw nb::value_error("invalid problem dimensions");
  return value;
}

problem_t make_problem(const nb::dict& shape, const nb::dict& type) {
  check_type_ids(type);
  problem_t problem;
  problem.size  = {dimension(shape, "m", 1), dimension(shape, "n", 1), dimension(shape, "k", 0)};
  problem.batch = dimension(shape, "batch", 1);
  problem.a_transpose = field(type, "TransposeA") ? transpose_t::T : transpose_t::N;
  problem.b_transpose = field(type, "TransposeB") ? transpose_t::T : transpose_t::N;
  const int input     = nb::cast<int>(type["DataType"]);
  const int mac       = field(type, "MacDataTypeA", input);
  problem.a_dtype     = dtype(field(type, "DataTypeA", mac));
  problem.b_dtype     = dtype(field(type, "DataTypeB", field(type, "MacDataTypeB", input)), true);
  problem.c_dtype = problem.d_dtype = dtype(field(type, "DestDataType", input));
  // MacDataTypeA is converted before a TF32 request replaces it, as the runtime converts its
  // compute input type, so a type without an Origami counterpart is refused in both cases.
  const data_type_t compute = dtype(mac);
  const int tf32            = type_id(data_type_t::XFloat32);
  problem.mi_dtype          = field(type, "F32XdlMathOp") == tf32 ? data_type_t::XFloat32 : compute;
  // The elements one scale covers, as the runtime's setOrigamiMXBlockSizes counts them. That is
  // the block along K times the block along the free dimension, which is 1 if not stated.
  const size_t block_a = mx_block(type, "MXBlockA"), free_a = mx_block(type, "MXBlockFreeA");
  const size_t block_b = mx_block(type, "MXBlockB"), free_b = mx_block(type, "MXBlockFreeB");
  problem.a_mx_block_size = block_a * std::max<size_t>(free_a, 1);
  problem.b_mx_block_size = block_b * std::max<size_t>(free_b, 1);
  return problem;
}

// Adds the fields the runtime's ranking problem takes from the launch (PredictionLibrary.hpp).
problem_t make_rank_problem(const nb::dict& shape, const nb::dict& type, const profile_t& profile) {
  auto problem                    = make_problem(shape, type);
  problem.num_cus                 = profile.num_cus;
  problem.contention_unknown      = profile.contention_unknown();
  problem.uniform_summation_order = profile.uniform_summation_order;
  return problem;
}

// The config of a stored solution for edit scoring, from its tile and launch fields. The tensor
// DMA, temporal hint and adaptive GEMM fields of a solution are not carried, so an estimator
// that reads them sees their defaults.
config_t make_config(const nb::dict& solution, const nb::dict& type) {
  config_t config;
  config.index = nb::cast<size_t>(solution["SolutionIndex"]);
  config.mt    = {nb::cast<size_t>(solution["MacroTile0"]),
                  nb::cast<size_t>(solution["MacroTile1"]),
                  nb::cast<size_t>(solution["DepthU"])};
  // A kernel without a matrix instruction (MatrixInstruction [] or [0, 0, 0]) is ranked by the
  // runtime with the dot2 lane widths {1, 1, 64} (TensileLite's makeOrigamiConfig).
  const auto instruction = nb::cast<nb::list>(solution["MatrixInstruction"]);
  if (nb::len(instruction) >= 3)
    config.mi = {nb::cast<size_t>(instruction[0]),
                 nb::cast<size_t>(instruction[1]),
                 nb::cast<size_t>(instruction[2])};
  else if (nb::len(instruction) == 0)
    config.mi = {0, 0, 0};
  else
    throw nb::value_error("expected an empty or complete MatrixInstruction");
  if (config.mi == dim3_t{0, 0, 0}) config.mi = {1, 1, 64};
  config.stream_k                       = field(solution, "StreamK");
  config.grid_selection                 = grid_selection_t::data_parallel;
  config.occupancy                      = field(solution, "CUOccupancy");
  config.workgroup_mapping              = nb::cast<int>(solution["WorkGroupMapping"]);
  config.workspace_size                 = std::numeric_limits<size_t>::max();
  config.workspace_size_per_elem_c      = field(solution, "_WorkspaceSizePerElemC");
  config.hand_optimized_main_loop       = field(solution, "UseCustomMainLoopSchedule") > 0;
  config.subtile                        = field(solution, "UseSubtileImpl");
  config.cache_hints_a                  = field(solution, "NonTemporalA");
  config.cache_hints_b                  = field(solution, "NonTemporalB");
  config.cache_hints_d                  = field(solution, "NonTemporalD");
  config.grvw_a                         = nb::cast<size_t>(solution["GlobalReadVectorWidthA"]);
  config.grvw_b                         = nb::cast<size_t>(solution["GlobalReadVectorWidthB"]);
  config.gwvw_d                         = nb::cast<size_t>(solution["StoreVectorWidth"]);
  config.vector_width_a                 = nb::cast<int>(solution["VectorWidthA"]);
  config.vector_width_b                 = nb::cast<int>(solution["VectorWidthB"]);
  auto& params                          = config.tensile();
  params.depth_u                        = config.mt.k;
  params.global_split_u                 = nb::cast<int16_t>(solution["GlobalSplitU"]);
  params.global_accumulation            = nb::cast<int>(solution["_GlobalAccumulation"]);
  params.global_split_u_coalesced       = field(solution, "GlobalSplitUCoalesced");
  params.global_split_u_wgm_round_robin = field(solution, "GlobalSplitUWorkGroupMappingRoundRobin");
  params.workgroup_mapping_xcc          = field(solution, "WorkGroupMappingXCC", 1);
  params.workgroup_mapping_xcc_group    = field(solution, "WorkGroupMappingXCCGroup", -1);
  params.local_split_u                  = field(solution, "LocalSplitU", 1);
  params.wavefront_size                 = nb::cast<int>(solution["WavefrontSize"]);
  const auto threads                    = nb::cast<size_t>(solution["NumThreads"]);
  if (params.wavefront_size <= 0 || threads % params.wavefront_size)
    throw nb::value_error("expected whole wavefronts per workgroup");
  params.wave_num                  = threads / params.wavefront_size;
  params.wave_group_m              = nb::cast<int>(solution["MIWaveGroup"][0]);
  params.wave_group_n              = nb::cast<int>(solution["MIWaveGroup"][1]);
  params.prefetch_global_read      = nb::cast<int>(solution["PrefetchGlobalRead"]);
  params.buffer_load               = field(solution, "BufferLoad", 1);
  params.buffer_store              = field(solution, "BufferStore", 1);
  params.math_clocks_unrolled_loop = field(solution, "MathClocksUnrolledLoop");
  params.direct_to_vgpr_a          = field(solution, "DirectToVgprA");
  params.direct_to_vgpr_b          = field(solution, "DirectToVgprB");
  params.direct_to_lds_a           = field(solution, "DirectToLdsA");
  params.direct_to_lds_b           = field(solution, "DirectToLdsB");
  params.num_loads_coalesced_a     = field(solution, "NumLoadsCoalescedA", 1);
  params.num_loads_coalesced_b     = field(solution, "NumLoadsCoalescedB", 1);
  params.swizzle_a                 = field(type, "SwizzleTensorA");
  params.swizzle_b                 = field(type, "SwizzleTensorB");
  params.one_lds_buffer            = field(solution, "1LDSBuffer") == 1;
  params.source_swap               = field(solution, "SourceSwap");
  params.unroll_major_lds_a        = field(solution, "UnrollMajorLDSA", -1);
  params.unroll_major_lds_b        = field(solution, "UnrollMajorLDSB", -1);
  params.lds_transpose_read_a      = field(solution, "enableLDSTrA");
  params.lds_transpose_read_b      = field(solution, "enableLDSTrB");
  return config;
}

// The helpers below read a stored solution as the host loads it. The record is the serialized
// size mapping that TensileLite writes (Contractions.SizeMapping.FromOriginalState) and that
// Serialization/ContractionSolution.hpp reads. Beside it the record holds perTileExtraIters of
// the solution's internalArgsSupport and mxScaleFormat of its problem type. The helpers read
// the keys from which the config of a ranking is built and the selection filter is evaluated.
// A missing key among them that the header requires is an error. A missing optional key keeps
// the default of the host struct. A flag may be stored as a bool or an int.

// The value of a key that must be there. The reference is owning, so the value outlives the
// accessor it is read through.
nb::object need(const nb::dict& record, const char* key) {
  if (!record.contains(key) || record[key].is_none()) {
    const std::string message = std::string("the solution record has no ") + key;
    throw nb::value_error(message.c_str());
  }
  return record[key];
}

// A number of a record as Python converts it to an integer. It must fit an int, the narrowest
// type a record value is cast to.
long long integer(nb::handle value) {
  const long long converted = nb::cast<long long>(nb::int_(value));
  if (converted < std::numeric_limits<int>::min() || converted > std::numeric_limits<int>::max())
    throw nb::value_error("invalid integer in the solution record");
  return converted;
}

size_t as_size(long long value) {
  if (value < 0) throw nb::value_error("invalid size in the solution record");
  return static_cast<size_t>(value);
}

// A wave group or local split of a record. The limit keeps the products Origami forms of them
// within an int.
int waves(long long value) {
  if (value < 0 || value > 1024)
    throw nb::value_error("invalid wave geometry in the solution record");
  return static_cast<int>(value);
}

// The truth value of a Python object. An error of its __bool__ is raised.
bool truth(nb::handle value) {
  const int result = PyObject_IsTrue(value.ptr());
  if (result < 0) throw nb::python_error();
  return result == 1;
}

long long required(const nb::dict& record, const char* key) { return integer(need(record, key)); }

long long optional(const nb::dict& record, const char* key, long long fallback) {
  return record.contains(key) && !record[key].is_none() ? integer(record[key]) : fallback;
}

bool flag(const nb::dict& record, const char* key, bool fallback) {
  return record.contains(key) && !record[key].is_none() ? truth(record[key]) : fallback;
}

std::string name(const nb::dict& record, const char* key, const char* fallback) {
  return record.contains(key) && !record[key].is_none() ? nb::cast<std::string>(record[key])
                                                        : std::string(fallback);
}

// The Stream-K code that makeOrigamiConfig derives from SizeMapping::isStreamK,
// hasDynamicAssignment and hasHybridAssignment. It is 0 (not Stream-K), 3 (static grid),
// 4 (dynamic work queue) or 5 (hybrid). The streamK and streamKForceDPOnly selectors, which
// the host converts when it loads a library, are not read.
int stream_k_mode(const nb::dict& record) {
  const auto strategy = name(record, "tileProcessingStrategy", "None");
  if (strategy == "None" || strategy == "DataParallel") return 0;
  const auto assignment = name(record, "workAssignment", "StaticGrid");
  if (strategy == "StreamK" && assignment == "StaticGrid") return 3;
  if (strategy == "StreamK" && assignment == "DynamicWorkQueue") return 4;
  if (strategy == "StreamK" && assignment == "Hybrid") return 5;
  const std::string message = "unknown execution policy " + strategy + " with " + assignment;
  throw nb::value_error(message.c_str());
}

// The config the runtime ranks a solution of an Origami (Prediction) library with. It follows
// TensileLite's makeOrigamiConfig (UtilsOrigami.hpp) field for field over the loaded size
// mapping and adds the two fields the library loader sets (Serialization/PredictionLibrary.hpp).
// Fields that makeOrigamiConfig leaves out keep Origami's defaults, as at run time.
config_t make_runtime_config(const nb::dict& record) {
  config_t config;
  config.index    = as_size(optional(record, "index", 0));
  const auto tile = nb::cast<nb::list>(need(record, "macroTile"));
  if (nb::len(tile) < 2) throw nb::value_error("invalid macroTile in the solution record");
  config.mt = {
      as_size(integer(tile[0])), as_size(integer(tile[1])), as_size(required(record, "depthU"))};
  // A kernel without a matrix instruction ranks with the dot2 lane widths.
  const auto instruction = nb::cast<nb::list>(need(record, "matrixInstruction"));
  config.mi              = {1, 1, 64};
  if (nb::len(instruction) >= 3) {
    const dim3_t mi = {as_size(integer(instruction[0])),
                       as_size(integer(instruction[1])),
                       as_size(integer(instruction[2]))};
    if (!(mi == dim3_t{0, 0, 0})) config.mi = mi;
  } else if (nb::len(instruction) != 0) {
    throw nb::value_error("invalid matrixInstruction: expected none or at least three sizes");
  }
  // SizeMapping::cacheHintA, cacheHintB and cacheHintD.
  const bool hinted               = flag(record, "hasTemporalHint", false);
  const int hint_a                = static_cast<int>(optional(record, "temporalHintA", 0));
  const int hint_b                = static_cast<int>(optional(record, "temporalHintB", 0));
  const int hint_d                = static_cast<int>(optional(record, "temporalHintD", 0));
  config.hand_optimized_main_loop = required(record, "customMainLoopScheduling") > 0;
  config.subtile                  = flag(record, "useSubtileImpl", false);
  config.occupancy                = std::max(static_cast<int>(required(record, "CUOccupancy")), 1);
  config.workgroup_mapping        = static_cast<int>(required(record, "workGroupMapping"));
  config.cache_hints_a            = hinted ? (hint_a == 1 || hint_a == 3 ? 4 : 0)
                                           : static_cast<int>(required(record, "nonTemporalA"));
  config.cache_hints_b            = hinted ? (hint_b == 1 || hint_b == 3 ? 4 : 0)
                                           : static_cast<int>(required(record, "nonTemporalB"));
  config.cache_hints_d =
      hinted ? (hint_d == 1 ? 4 : 0) : static_cast<int>(required(record, "NonTemporalD"));
  config.workspace_size            = std::numeric_limits<size_t>::max();
  config.workspace_size_per_elem_c = as_size(required(record, "workspaceSizePerElemC"));
  config.stream_k                  = stream_k_mode(record);
  config.grvw_a                    = as_size(required(record, "grvwA"));
  config.grvw_b                    = as_size(required(record, "grvwB"));
  config.gwvw_d                    = as_size(required(record, "gwvwD"));
  config.vector_width_a            = static_cast<int>(required(record, "VectorWidthA"));
  config.vector_width_b            = static_cast<int>(required(record, "VectorWidthB"));
  if (record.contains("clusterDim") && !record["clusterDim"].is_none()) {
    const auto cluster = nb::cast<nb::list>(record["clusterDim"]);
    auto axis          = [&](size_t index) {
      return nb::len(cluster) > index ? as_size(integer(cluster[index])) : size_t{1};
    };
    config.cluster_dim = {axis(0), axis(1), axis(2)};
  }
  const auto group = nb::cast<nb::list>(need(record, "WaveGroup"));
  if (nb::len(group) < 2) throw nb::value_error("invalid WaveGroup in the solution record");
  tensile_params_t params;
  params.local_split_u         = waves(required(record, "LocalSplitU"));
  params.direct_to_vgpr_a      = required(record, "DirectToVgprA") != 0;
  params.direct_to_vgpr_b      = required(record, "DirectToVgprB") != 0;
  params.direct_to_lds_a       = required(record, "DirectToLdsA") != 0;
  params.direct_to_lds_b       = required(record, "DirectToLdsB") != 0;
  params.wavefront_size        = static_cast<int>(optional(record, "WavefrontSize", 0));
  params.wave_group_m          = waves(integer(group[0]));
  params.wave_group_n          = waves(integer(group[1]));
  params.prefetch_global_read  = static_cast<int>(required(record, "PrefetchGlobalRead"));
  params.buffer_load           = flag(record, "BufferLoad", true);
  params.buffer_store          = flag(record, "BufferStore", true);
  params.workgroup_mapping_xcc = static_cast<int>(required(record, "workGroupMappingXCC"));
  params.workgroup_mapping_xcc_group =
      static_cast<int>(required(record, "workGroupMappingXCCGroup"));
  params.one_lds_buffer       = flag(record, "OneLDSBuffer", false);
  params.source_swap          = flag(record, "SourceSwap", false);
  params.unroll_major_lds_a   = static_cast<int>(optional(record, "UnrollMajorLDSA", -1));
  params.unroll_major_lds_b   = static_cast<int>(optional(record, "UnrollMajorLDSB", -1));
  params.lds_transpose_read_a = flag(record, "enableLDSTrA", false);
  params.lds_transpose_read_b = flag(record, "enableLDSTrB", false);
  params.tdm_inst             = static_cast<int>(optional(record, "TDMInst", 0));
  params.prefetch_gl2         = static_cast<int>(optional(record, "PrefetchGL2", 0));
  params.prefetch_local_read  = static_cast<int>(optional(record, "PrefetchLocalRead", 1));
  params.half_plr             = static_cast<int>(optional(record, "HalfPLR", 0));
  params.multicast            = optional(record, "Multicast", 0) != 0;
  params.adaptive_gemm        = static_cast<int>(optional(record, "adaptiveGemm", 0));
  params.temporal_hint_a      = hinted ? hint_a : -1;
  params.temporal_hint_b      = hinted ? hint_b : -1;
  params.temporal_hint_d      = hinted ? hint_d : -1;
  params.tdm_fuse             = static_cast<int>(optional(record, "TDMFuse", 0));
  // InternalArgsSupport::perTileExtraIters, set on the config by the library loader.
  params.stream_k_per_tile_extra_iters = flag(record, "perTileExtraIters", false);
  config.backend                       = params;
  return config;
}

// A logic file's CUCount is the count HIP reports (hipDeviceProp_t::multiProcessorCount), in
// units of hardware_t::OCCUPANCY_SIMDS SIMDs. N_CU counts CUs of simds_per_cu() SIMDs, so the
// two are compared in SIMDs. A count too large to scale is of no device.
bool is_device_count(size_t count, const hardware_t& hardware) {
  return count <= std::numeric_limits<size_t>::max() / hardware_t::OCCUPANCY_SIMDS &&
         count * hardware_t::OCCUPANCY_SIMDS == hardware.N_CU * hardware.simds_per_cu();
}

void check_compute_units(const nb::dict& solution, const hardware_t& hardware) {
  if (!solution["CUCount"].is_none() &&
      !is_device_count(nb::cast<size_t>(solution["CUCount"]), hardware))
    throw nb::value_error("logic CU count does not match the hardware profile");
}

void check_record_units(const nb::dict& record, const hardware_t& hardware) {
  if (record.contains("CUCount") && !record["CUCount"].is_none() &&
      !is_device_count(as_size(integer(record["CUCount"])), hardware))
    throw nb::value_error("logic CU count does not match the hardware profile");
}

int estimated_clocks(const problem_t& problem, const hardware_t& hardware, const config_t& config) {
  const auto clocks = gemm::compute_mt_compute_latency(problem, hardware, config);
  if (clocks > std::numeric_limits<int>::max()) throw nb::value_error("invalid loop clock count");
  return static_cast<int>(clocks);
}

nb::dict report(edit_delta::result_t result, std::initializer_list<const char*> notes) {
  const bool ok = result.status == edit_delta::status_t::ok;
  if (ok) {
    for (const char* note : notes) {
      if (!note) continue;
      if (!result.detail.empty()) result.detail += " ";
      result.detail += note;
    }
  }
  const char* status = ok                                                   ? "ok"
                       : result.status == edit_delta::status_t::unsupported ? "unsupported"
                                                                            : "error";
  nb::dict output;
  output["status"]              = status;
  output["detail"]              = result.detail;
  output["base_us"]             = ok ? nb::cast(result.base_us) : nb::none();
  output["edit_us"]             = ok ? nb::cast(result.edit_us) : nb::none();
  output["predicted_delta_pct"] = ok ? nb::cast(result.predicted_delta_pct) : nb::none();
  return output;
}

constexpr const char* floored_occupancy = "Missing or nonpositive CUOccupancy: using 1.";

nb::dict score_edit(const std::string& name,
                    const std::string& arch,
                    const nb::dict& type,
                    const nb::dict& solution,
                    const nb::dict& edit,
                    nb::handle device) {
  const auto hardware = make_profile(arch, device, purpose_t::score).hardware;
  check_compute_units(solution, hardware);
  const auto problem         = make_problem(nb::cast<nb::dict>(edit["problem"]), type);
  auto base                  = make_config(solution, type);
  const bool floor_occupancy = base.occupancy < 1;
  if (floor_occupancy) base.occupancy = 1;
  const bool infer_clocks = name == "formocast" && !base.tensile().math_clocks_unrolled_loop;
  if (infer_clocks)
    base.tensile().math_clocks_unrolled_loop = estimated_clocks(problem, hardware, base);
  auto edited      = base;
  const auto param = nb::cast<std::string>(edit["param"]);
  if (param == "GlobalSplitU")
    edited.tensile().global_split_u = nb::cast<int16_t>(edit["to"]);
  else if (param == "WorkGroupMapping")
    edited.workgroup_mapping = nb::cast<int>(edit["to"]);
  else
    throw nb::value_error("unsupported parameter");
  return report(
      edit_delta::score(problem, hardware, base, edited, name),
      {infer_clocks ? "Missing loop clocks: estimated with compute_mt_compute_latency." : nullptr,
       floor_occupancy ? floored_occupancy : nullptr});
}

// A structural edit builds another kernel, which has no assembled loop to count. The
// simulation therefore estimates the loop clocks of both kernels the same way.
nb::dict score_kernels(const std::string& name,
                       const std::string& arch,
                       const nb::dict& type,
                       const nb::dict& solution,
                       const nb::dict& edited_solution,
                       const nb::dict& shape,
                       nb::handle device) {
  const auto hardware = make_profile(arch, device, purpose_t::score).hardware;
  check_compute_units(solution, hardware);
  const auto problem         = make_problem(shape, type);
  auto base                  = make_config(solution, type);
  auto edited                = make_config(edited_solution, type);
  const bool floor_occupancy = base.occupancy < 1 || edited.occupancy < 1;
  if (base.occupancy < 1) base.occupancy = 1;
  if (edited.occupancy < 1) edited.occupancy = 1;
  const bool simulated = name == "formocast";
  if (simulated) {
    base.tensile().math_clocks_unrolled_loop   = 0;
    edited.tensile().math_clocks_unrolled_loop = 0;
    // Two kernels the model cannot tell apart must stay equal, so estimate only if they differ.
    if (!(base == edited)) {
      const int base_clocks                      = estimated_clocks(problem, hardware, base);
      const int edited_clocks                    = estimated_clocks(problem, hardware, edited);
      base.tensile().math_clocks_unrolled_loop   = base_clocks;
      edited.tensile().math_clocks_unrolled_loop = edited_clocks;
    }
  }
  return report(
      edit_delta::score_kernels(problem, hardware, base, edited, name),
      {simulated ? "Loop clocks of both kernels estimated with compute_mt_compute_latency."
                 : nullptr,
       floor_occupancy ? floored_occupancy : nullptr});
}

// The latency the hipBLASLt runtime ranks a kernel of an Origami (Prediction) library with. It
// is compute_ranked_latency of rank_configs_analytical, which refuses a tile that does not fit
// in LDS and otherwise takes compute_total_latency. The edit scorer's launch checks do not
// apply. The config is the runtime's (make_runtime_config), and the hardware and launch policy
// are the profile's. Inside a library the runtime also marks which tiles have a non-temporal
// sibling. rank_order and rank_picks do that, and this function does not.
nb::dict rank_latency(nb::handle profile,
                      const nb::dict& type,
                      const nb::dict& record,
                      const nb::dict& shape) {
  nb::dict output;
  output["us"]       = nb::none();
  output["mi_known"] = false;
  try {
    const auto resolved  = resolve(profile);
    const auto& hardware = resolved.hardware;
    check_record_units(record, hardware);
    const auto problem = make_rank_problem(shape, type, resolved);
    const auto config  = make_runtime_config(record);
    // An instruction the hardware profile does not list for the type is costed with a
    // placeholder latency, so the score says nothing about the kernel.
    const auto known   = hardware.get_valid_matrix_instructions(problem.mi_dtype);
    output["mi_known"] = std::find(known.begin(), known.end(), config.mi) != known.end();
    if (!gemm::check_lds_capacity(
            hardware, config.mt, gemm::lds_dtype_a(problem, hardware), problem.b_dtype)) {
      output["status"] = "rejected";
      output["detail"] = "LDS capacity exceeded";
      return output;
    }
    const double cycles = gemm::compute_total_latency(problem, hardware, config);
    const double us     = cycles / (hardware.compute_clock_ghz * 1000);
    if (!(cycles > 0) || !std::isfinite(us) || cycles >= std::numeric_limits<double>::max()) {
      output["status"] = "rejected";
      output["detail"] = "the model rejected the launch";
      return output;
    }
    output["status"] = "ok";
    output["detail"] = "";
    output["us"]     = us;
  } catch (const std::exception& error) {
    output["status"] = "unsupported";
    output["detail"] = error.what();
  }
  return output;
}

// The configs of a library's solutions as its loader lists them, one per record in order. The
// loader also memoizes the non-temporal availability over the list.
std::vector<config_t> library_configs(const nb::list& records) {
  std::vector<config_t> configs;
  for (size_t i = 0; i < nb::len(records); ++i) {
    auto config  = make_runtime_config(nb::cast<nb::dict>(records[i]));
    config.index = i;
    configs.push_back(config);
  }
  memoize_non_temporal_availability(configs);
  return configs;
}

// The replay is the analytical ranking, whatever ORIGAMI_INFERENCE_MODE selects.
rank_options_t analytical_ranking() {
  rank_options_t options;
  options.inference = inference_mode_t::analytical;
  return options;
}

// The order in which origami::rank_configs (analytical) lists a library's solutions for one
// problem, with the runtime's configs and the profile's hardware and policy. Each item is an
// index into `records` and the latency rank_configs gives it, in clock cycles.
nb::list rank_order(nb::handle profile,
                    const nb::dict& type,
                    const nb::list& records,
                    const nb::dict& shape) {
  const auto resolved = resolve(profile);
  const auto problem  = make_rank_problem(shape, type, resolved);
  const auto configs  = library_configs(records);
  const auto ranked   = rank_configs(problem, resolved.hardware, configs, analytical_ranking());
  nb::list out;
  for (const auto& result : ranked) {
    nb::list item;
    item.append(result.config.index);
    item.append(result.latency);
    out.append(item);
  }
  return out;
}

// The solution the runtime launches from a library at each shape, or -1. It is the first
// solution in origami::rank_configs' order that the selection filter admits (findTopSolutions).
// `admitted[i][j]` says whether solution i passes the filter at shape j.
nb::list rank_picks(nb::handle profile,
                    const nb::dict& type,
                    const nb::list& records,
                    const nb::list& shapes,
                    const nb::list& admitted) {
  const auto resolved = resolve(profile);
  const auto configs  = library_configs(records);
  if (nb::len(admitted) < nb::len(records))
    throw nb::value_error("invalid admitted: expected a row for each solution");
  for (size_t row = 0; row < nb::len(records); ++row)
    if (nb::len(nb::cast<nb::list>(admitted[row])) < nb::len(shapes))
      throw nb::value_error("invalid admitted: expected an entry for each shape");
  nb::list picks;
  for (size_t column = 0; column < nb::len(shapes); ++column) {
    long long pick = -1;
    if (!configs.empty()) {
      const auto problem = make_rank_problem(nb::cast<nb::dict>(shapes[column]), type, resolved);
      for (const auto& result :
           rank_configs(problem, resolved.hardware, configs, analytical_ranking())) {
        const auto row = nb::cast<nb::list>(admitted[result.config.index]);
        if (truth(row[column])) {
          pick = static_cast<long long>(result.config.index);
          break;
        }
      }
    }
    picks.append(pick);
  }
  return picks;
}

// Mirrors ContractionSolution::streamK5EffectiveDynamic without its debug override. It says
// whether a hybrid Stream-K kernel takes its dynamic sub-path for this problem under the launch
// policy.
bool effective_dynamic(const problem_t& problem, const profile_t& profile, const config_t& config) {
  if (profile.scheduling_mode == 1) return true;
  if (profile.scheduling_mode == 0 && profile.num_cus == 0) return false;
  problem_t asked;
  asked.size               = problem.size;
  asked.batch              = problem.batch;
  asked.num_cus            = profile.num_cus;
  asked.contention_unknown = profile.contention_unknown();
  config_t kernel;
  kernel.mt        = config.mt;
  kernel.occupancy = config.occupancy;
  return streamk::select_hybrid_mode(asked, profile.hardware, kernel, profile.num_cus) ==
         hybrid_mode_t::dynamic;
}

// The host's names for the refusals selection_refusal can return. The '?' markers it also
// returns are not host names and are not listed.
constexpr const char* selection_tokens[] = {"DynamicQueueUnsupported",
                                            "StreamKAtomic",
                                            "UseInitialStridesCD",
                                            "PackedC0Index",
                                            "PackedC1Index",
                                            "WaveSplitK",
                                            "MXScaleFormat",
                                            "MXBlockSize",
                                            "MXMatrixInstK",
                                            "MXScaleSwizzleGranule",
                                            "StreamKGridZero",
                                            "ParallelReductionNotRowUniform",
                                            "StaticSplitNotRowUniform",
                                            "DynamicQueueSKTiles",
                                            "UnknownReduction",
                                            "GlobalAccumulation"};

// Why the host's Prediction library drops a kernel under uniform summation order although its
// problem predicates hold. The checks are ContractionSolution::streamKDynamicQueueSupported and
// then the clauses of uniformSummationOrderLaunchObstacle that a record decides, in their order,
// each with the host's token. The Stream-K launch (grid, reduction, sub-path) is the one Origami
// models for the kernel (gemm::compute_context_launch), and the split arithmetic is Origami's,
// as in the host. The host's checks of handwritten and rocRoller kernels and of the launch
// arguments need more than a record and are not made, and a forced Stream-K scheduling mode
// does not change the modeled launch. With the order off the library applies none of this.
// Returns nullptr when the kernel stays, or a token. A token that starts with '?' marks one of
// two clauses that need a host value the record does not hold, the cluster schedule and an
// adaptive or automatic split. The kernel stays in that case.
const char* selection_refusal(const problem_t& problem,
                              const profile_t& profile,
                              const config_t& config,
                              const nb::dict& record,
                              const nb::dict& type) {
  if (!profile.uniform_summation_order) return nullptr;
  const auto& hardware = profile.hardware;
  const int mode       = config.stream_k;
  if ((mode == 4 || mode == 5) && queue_unsupported(hardware) &&
      (mode == 4 || effective_dynamic(problem, profile, config)))
    return "DynamicQueueUnsupported";

  const size_t depth = config.mt.k;
  const int format   = static_cast<int>(optional(record, "mxScaleFormat", 0));
  // ContractionSolution::skKGranularity, the iterations per scale epoch of a pre-swizzled MX
  // layout.
  constexpr size_t swizzle_k = 256;
  const size_t granularity =
      format == 1 && depth != 0 && depth < swizzle_k && swizzle_k % depth == 0 ? swizzle_k / depth
                                                                               : 1;
  if (mode) {
    const int atomic = static_cast<int>(optional(record, "streamKAtomic", 0));
    if (atomic) return "StreamKAtomic";
    if (flag(type, "UseInitialStridesCD", false)) return "UseInitialStridesCD";
    const auto packed = optional(record, "packBatchDims", 0);
    if (packed & 1) return "PackedC0Index";
    if (packed & 2) return "PackedC1Index";
    const auto threads = nb::cast<nb::list>(need(record, "workGroup"));
    if (nb::len(threads) > 2 && integer(threads[2]) > 1 && config.tensile().local_split_u <= 1)
      return "WaveSplitK";
    const auto block_a = optional(type, "MXBlockA", 0), block_b = optional(type, "MXBlockB", 0);
    if ((block_a || block_b) && format != 2) {
      if (format != 1) return "MXScaleFormat";
      if ((block_a && block_a != 32) || (block_b && block_b != 32)) return "MXBlockSize";
      if (config.mi.k != 128) return "MXMatrixInstK";
      if ((depth * granularity) % swizzle_k) return "MXScaleSwizzleGranule";
    }
    // A clustered Stream-K kernel launches the host's own cluster schedule.
    if (gemm::cluster_size(hardware, config) != 1) return "?ClusterSchedule";
    const gemm::context_t context(problem, hardware, config);
    const auto launch = gemm::compute_context_launch(problem, hardware, config, context);
    if (launch.final_grid == 0) return "StreamKGridZero";
    const bool queue    = mode == 4 || (mode == 5 && effective_dynamic(problem, profile, config));
    const bool two_tile = !queue;
    if (launch.reduction == reduction_t::parallel && queue) {
      // Every tile splits alike and the parts are summed in part order.
    } else if (launch.reduction == reduction_t::parallel) {
      if (!streamk::parallel_reduction_row_uniform(
              launch.reduction, launch.final_grid, launch.tiles, atomic, two_tile))
        return "ParallelReductionNotRowUniform";
    } else if (launch.reduction == reduction_t::tree) {
      if (two_tile) {
        const bool whole = streamk::uniform_order_data_parallel(
            true, true, launch.reduction, 1, launch.final_grid, launch.tiles);
        // One whole tile per workgroup beyond the remainder, as with TENSILE_STREAMK_FULL_TILES
        // unset.
        const auto split = streamk::static_split(
            launch.tiles, launch.iters_per_tile, launch.final_grid, 1, whole, granularity);
        if (!streamk::static_split_row_uniform(split,
                                               launch.tiles,
                                               launch.iters_per_tile,
                                               launch.final_grid,
                                               config.tensile().stream_k_per_tile_extra_iters,
                                               true,
                                               granularity))
          return "StaticSplitNotRowUniform";
      }
      // StreamK::Dynamic::isRowUniform holds when every tile stays whole or every tile splits.
      if (queue) {
        const auto items = streamk::dynamic_items(launch.tiles, launch.iters_per_tile, granularity);
        if (items.sk_tiles != 0 && items.sk_tiles != launch.tiles) return "DynamicQueueSKTiles";
      }
    } else {
      return "UnknownReduction";
    }
  }
  // Accumulation codes 2 to 4 are row-uniform. Codes 0 and 1 are row-uniform only while nothing
  // splits K. The host refuses any other code.
  const auto accumulation = required(record, "globalAccumulation");
  if (accumulation == 0 || accumulation == 1) {
    // An adaptive accumulation and an automatic split are resolved from the device's HIP
    // compute-unit count by the host (getAccumulation, calculateAutoGSU).
    if (optional(record, "adaptiveGemmGSUA", 0) != 0) return "?GlobalAccumulation";
    const auto split = required(record, "globalSplitU");
    if (split == -1) return "?GlobalAccumulation";
    if (split > 1) return "GlobalAccumulation";
  } else if (accumulation != 2 && accumulation != 3 && accumulation != 4) {
    return "GlobalAccumulation";
  }
  return nullptr;
}

// selection_refusal for every solution of a library at every shape. An entry is None where the
// kernel stays selectable and the token otherwise.
nb::list selection_refusals(nb::handle profile,
                            const nb::dict& type,
                            const nb::list& records,
                            const nb::list& shapes) {
  const auto resolved = resolve(profile);
  nb::list out;
  for (size_t row = 0; row < nb::len(records); ++row) {
    const auto record = nb::cast<nb::dict>(records[row]);
    const auto config = make_runtime_config(record);
    nb::list tokens;
    for (size_t column = 0; column < nb::len(shapes); ++column) {
      const auto problem = make_rank_problem(nb::cast<nb::dict>(shapes[column]), type, resolved);
      const char* token  = selection_refusal(problem, resolved, config, record, type);
      tokens.append(token ? nb::cast(std::string(token)) : nb::none());
    }
    out.append(tokens);
  }
  return out;
}

// What the ranking of one kernel at one size is given. It lists, under Origami's own names, the
// fields of the problem and of the config that the runtime fills (TensileLite's
// PredictionLibrary.hpp and UtilsOrigami.hpp), so a caller can check them against the runtime's
// values. The view is of one record. The index is the record's own, and the non-temporal
// availability that a library ranking sets is not part of it.
nb::dict rank_inputs(nb::handle target,
                     const nb::dict& type,
                     const nb::dict& solution,
                     const nb::dict& shape) {
  const auto resolved = resolve(target);
  const auto p        = make_rank_problem(shape, type, resolved);
  const auto c        = make_runtime_config(solution);
  auto triple         = [](const dim3_t& value) {
    nb::list out;
    out.append(value.m);
    out.append(value.n);
    out.append(value.k);
    return out;
  };
  auto layout = [](transpose_t value) { return value == transpose_t::T ? "T" : "N"; };
  // An unbounded workspace is the runtime's "no limit" and is reported as None.
  auto bytes = [](size_t value) {
    return value == std::numeric_limits<size_t>::max() ? nb::none() : nb::cast(value);
  };
  nb::dict problem;
  problem["size"]                    = triple(p.size);
  problem["batch"]                   = p.batch;
  problem["num_cus"]                 = p.num_cus;
  problem["contention_unknown"]      = p.contention_unknown;
  problem["a_transpose"]             = layout(p.a_transpose);
  problem["b_transpose"]             = layout(p.b_transpose);
  problem["a_dtype"]                 = datatype_to_string(p.a_dtype);
  problem["b_dtype"]                 = datatype_to_string(p.b_dtype);
  problem["c_dtype"]                 = datatype_to_string(p.c_dtype);
  problem["d_dtype"]                 = datatype_to_string(p.d_dtype);
  problem["mi_dtype"]                = datatype_to_string(p.mi_dtype);
  problem["a_mx_block_size"]         = p.a_mx_block_size;
  problem["b_mx_block_size"]         = p.b_mx_block_size;
  problem["uniform_summation_order"] = p.uniform_summation_order;
  const auto& t                      = c.tensile();
  nb::dict backend;
  backend["local_split_u"]                 = t.local_split_u;
  backend["direct_to_vgpr_a"]              = t.direct_to_vgpr_a;
  backend["direct_to_vgpr_b"]              = t.direct_to_vgpr_b;
  backend["direct_to_lds_a"]               = t.direct_to_lds_a;
  backend["direct_to_lds_b"]               = t.direct_to_lds_b;
  backend["wavefront_size"]                = t.wavefront_size;
  backend["wave_group_m"]                  = t.wave_group_m;
  backend["wave_group_n"]                  = t.wave_group_n;
  backend["prefetch_global_read"]          = t.prefetch_global_read;
  backend["buffer_load"]                   = t.buffer_load;
  backend["buffer_store"]                  = t.buffer_store;
  backend["workgroup_mapping_xcc"]         = t.workgroup_mapping_xcc;
  backend["workgroup_mapping_xcc_group"]   = t.workgroup_mapping_xcc_group;
  backend["one_lds_buffer"]                = t.one_lds_buffer;
  backend["source_swap"]                   = t.source_swap;
  backend["unroll_major_lds_a"]            = t.unroll_major_lds_a;
  backend["unroll_major_lds_b"]            = t.unroll_major_lds_b;
  backend["lds_transpose_read_a"]          = t.lds_transpose_read_a;
  backend["lds_transpose_read_b"]          = t.lds_transpose_read_b;
  backend["tdm_inst"]                      = t.tdm_inst;
  backend["prefetch_gl2"]                  = t.prefetch_gl2;
  backend["prefetch_local_read"]           = t.prefetch_local_read;
  backend["half_plr"]                      = t.half_plr;
  backend["multicast"]                     = t.multicast;
  backend["adaptive_gemm"]                 = t.adaptive_gemm;
  backend["temporal_hint_a"]               = t.temporal_hint_a;
  backend["temporal_hint_b"]               = t.temporal_hint_b;
  backend["temporal_hint_d"]               = t.temporal_hint_d;
  backend["tdm_fuse"]                      = t.tdm_fuse;
  backend["stream_k_per_tile_extra_iters"] = t.stream_k_per_tile_extra_iters;
  nb::dict config;
  config["mt"]                        = triple(c.mt);
  config["mi"]                        = triple(c.mi);
  config["hand_optimized_main_loop"]  = c.hand_optimized_main_loop;
  config["subtile"]                   = c.subtile;
  config["occupancy"]                 = c.occupancy;
  config["workgroup_mapping"]         = c.workgroup_mapping;
  config["cache_hints_a"]             = c.cache_hints_a;
  config["cache_hints_b"]             = c.cache_hints_b;
  config["cache_hints_d"]             = c.cache_hints_d;
  config["workspace_size"]            = bytes(c.workspace_size);
  config["workspace_size_per_elem_c"] = bytes(c.workspace_size_per_elem_c);
  config["stream_k"]                  = c.stream_k;
  config["index"]                     = c.index;
  config["grvw_a"]                    = c.grvw_a;
  config["grvw_b"]                    = c.grvw_b;
  config["gwvw_d"]                    = c.gwvw_d;
  config["vector_width_a"]            = c.vector_width_a;
  config["vector_width_b"]            = c.vector_width_b;
  config["cluster_dim"]               = triple(c.cluster_dim);
  config["backend"]                   = backend;
  nb::dict output;
  output["problem"] = problem;
  output["config"]  = config;
  return output;
}

}  // namespace

NB_MODULE(_origami_edit_delta, module) {
  using namespace nb::literals;
  nb::class_<profile_t>(module, "Profile")
      .def_ro("arch", &profile_t::arch)
      .def_ro("device", &profile_t::device)
      .def_ro("uniform_summation_order", &profile_t::uniform_summation_order)
      .def_ro("num_cus", &profile_t::num_cus)
      .def_ro("stream_k_scheduling_mode", &profile_t::scheduling_mode)
      .def_prop_ro("contention_unknown", &profile_t::contention_unknown)
      .def_prop_ro("hardware", [](const profile_t& profile) {
        return describe(profile.arch, profile.device, profile.hardware);
      });
  module.def("architectures", [] {
    nb::list names;
    for (const auto& name : architecture_names()) names.append(name);
    return names;
  });
  module.def("reference_devices", &reference_devices);
  module.def("profile", &rank_profile, "arch"_a, "device"_a = nb::none(), "policy"_a = nb::none());
  module.def("data_types", &data_types);
  module.def("rank_latency", &rank_latency);
  module.def("rank_order", &rank_order);
  module.def("rank_picks", &rank_picks);
  module.def("selection_refusals", &selection_refusals);
  module.def("selection_tokens", [] {
    nb::list tokens;
    for (const char* token : selection_tokens) tokens.append(token);
    return tokens;
  });
  module.def("rank_inputs", &rank_inputs);
  // Revision of the ranking entry points. It is raised when their inputs or results change, so
  // a caller can refuse a module built from older sources.
  module.attr("RANK_PARITY") = 6;
  module.def("score",
             &score_edit,
             "name"_a,
             "arch"_a,
             "type"_a,
             "solution"_a,
             "edit"_a,
             "device"_a = nb::none());
  module.def("score_kernels",
             &score_kernels,
             "name"_a,
             "arch"_a,
             "type"_a,
             "solution"_a,
             "edited_solution"_a,
             "shape"_a,
             "device"_a = nb::none());
  module.def("hardware_profile", &hardware_profile, "arch"_a, "device"_a = nb::none());
  module.def("runtime_profile_source", &runtime_profile_source, "arch"_a, "device"_a = nb::none());
  module.def("instructions", &instructions, "arch"_a, "device"_a = nb::none());
  module.def("backends", [] {
    nb::dict result;
    for (const auto& [name, backend] : origami::edit_delta::backends()) {
      nb::dict metadata;
      metadata["kind"]           = backend.kind;
      metadata["eval_ms_median"] = backend.eval_ms_median;
      metadata["accuracy_ref"]   = backend.accuracy_ref;
      result[name.c_str()]       = metadata;
    }
    return result;
  });
}
