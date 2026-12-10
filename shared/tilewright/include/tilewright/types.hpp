// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace tilewright {

// Element data type. The integer values are stored in model files (MI-latency
// table keys), so members must never be reordered or inserted.
enum class DataType : int {
  Float              = 0,
  Double             = 1,
  ComplexFloat       = 2,
  ComplexDouble      = 3,
  Half               = 4,
  Int8x4             = 5,
  Int32              = 6,
  BFloat16           = 7,
  Int8               = 8,
  Int4               = 9,
  Int64              = 10,
  XFloat32           = 11,
  Float8_fnuz        = 12,
  BFloat8_fnuz       = 13,
  Float8BFloat8_fnuz = 14,
  BFloat8Float8_fnuz = 15,
  Float8             = 16,
  BFloat8            = 17,
  Float8BFloat8      = 18,
  BFloat8Float8      = 19,
  Float6             = 20,
  BFloat6            = 21,
  Float4             = 22,
  Count              = 23,
  None               = Count
};

enum class Transpose : int { T = 0, N = 1, Count = 2 };

// Storage type of a model's weight matrices.
enum class WeightType : std::uint8_t { Fp32 = 0, Bf16 = 1, Int8 = 2, Int4 = 3 };

struct Dim3 {
  std::size_t m = 0;
  std::size_t n = 0;
  std::size_t k = 0;

  constexpr std::size_t mn() const noexcept { return m * n; }
  constexpr std::size_t mk() const noexcept { return m * k; }
  constexpr std::size_t nk() const noexcept { return n * k; }
};

// A GEMM problem: D = op(A) * op(B) with A MxK, B KxN, batched `batch` times.
//
// The leading dimensions and batch strides are in elements, 0 meaning the
// tight value: lda is K for a transposed A, else M; ldb is N for a transposed
// B, else K; ldc and ldd are M; a batch stride is its matrix's leading
// dimension times its stored columns. Feature catalogs before v5 read none of
// them.
struct Problem {
  Dim3 size{0, 0, 0};
  std::size_t batch = 1;

  Transpose a_transpose = Transpose::N;
  Transpose b_transpose = Transpose::N;

  DataType a_dtype  = DataType::None;
  DataType b_dtype  = DataType::None;
  DataType c_dtype  = DataType::None;
  DataType d_dtype  = DataType::None;
  DataType mi_dtype = DataType::None;

  std::size_t lda      = 0;
  std::size_t ldb      = 0;
  std::size_t ldc      = 0;
  std::size_t ldd      = 0;
  std::size_t stride_a = 0;
  std::size_t stride_b = 0;
  std::size_t stride_c = 0;
  std::size_t stride_d = 0;
};

// A named integer property of a kernel. Feature catalogs read the names they
// know and ignore the rest.
struct Attribute {
  std::string name;
  std::int64_t value = 0;
};

// A candidate kernel. `index` is the caller's identifier for the kernel and is
// not interpreted by the engine.
struct Config {
  Dim3 mt{0, 0, 0};
  Dim3 mi{0, 0, 0};

  int occupancy = -1;

  int cache_hints_a = 0;
  int cache_hints_b = 0;

  std::size_t grvw_a = 1;
  std::size_t grvw_b = 1;
  std::size_t gwvw_d = 1;

  std::size_t index = 0;

  // Further kernel properties, in any order; names must be non-empty and unique.
  std::vector<Attribute> attributes;
};

// A device as its runtime describes it (on HIP, hipDeviceProp_t and the
// device's attributes; the shader-engine layout, memory partitions and
// last-level cache from the kernel driver's topology), read once per device.
// Feature catalog v5 reads its first seven fields, with the usable CUs of the
// ExecutionContext, in place of Hardware's other fields; the catalogs before
// it never read it. A zero field is unknown: a v5 model reads its training
// device's value there (ModelInfo::training_device), and Hardware::N_CU for
// unknown CUs.
//
// wgp_per_se, the largest cluster, in workgroups, the device can place for
// the kernels, also bounds every ranking, of any catalog: a kernel launched
// in clusters needs room for a whole cluster at once, and its launch waits
// where the CUs it may use cannot hold one, so a config whose cluster (the
// product of its cluster_dim_x, cluster_dim_y and cluster_dim_z attributes,
// 1 where it has none) holds more workgroups than a nonzero wgp_per_se is
// never ranked. A caller whose kernels run on a CU mask or beside another
// tenant gives the largest cluster they can place there.
struct DeviceDescriptor {
  std::size_t cus               = 0;  // compute units
  std::size_t xccs              = 0;  // XCCs the CUs are spread over, each with its own L2
  std::size_t lds_bytes         = 0;  // LDS one workgroup may use
  std::size_t l2_bytes          = 0;  // L2 of one XCC
  std::size_t memory_clock_khz  = 0;  // peak memory clock
  std::size_t memory_bus_bits   = 0;  // memory bus width
  std::size_t engine_clock_khz  = 0;  // peak engine clock
  std::size_t se_per_xcc        = 0;  // shader engines per XCC
  std::size_t wgp_per_se        = 0;  // the largest cluster the kernels can place, in workgroups
  std::size_t memory_partitions = 0;  // partitions of the device memory (NUMA nodes per socket)
  std::size_t llc_bytes         = 0;  // last-level cache behind the L2s, of the whole device
};

// Device properties queried at runtime. Constants that a model was trained
// with (matrix-instruction latencies, bandwidth model) live in the model file.
struct Hardware {
  std::size_t N_CU         = 0;
  std::size_t lds_capacity = 0;  // bytes
  std::size_t L2_capacity  = 0;  // bytes
  // What catalog v5 reads of the device (DeviceDescriptor).
  DeviceDescriptor device;
};

// Tile scheduling the caller will use for the ranked kernels.
enum class Schedule : std::uint8_t { Default = 0, Dynamic = 1, Auto = 2 };

// Where the ranked kernels will run. The defaults describe exclusive use of the
// device, launched without a uniform summation order and with a workspace that
// holds every partial tile. No feature reads the summation order or the
// workspace; a LaunchModel may plan with them.
struct ExecutionContext {
  std::size_t cu_budget = 0;  // CUs the kernels may use; 0, or >= Hardware::N_CU, means every CU
  Schedule schedule     = Schedule::Default;
  // The call's effective uniform summation order.
  bool uniform_summation_order = false;
  // The call's workspace in bytes; the maximum means one that holds every
  // partial tile.
  std::size_t workspace_bytes = std::numeric_limits<std::size_t>::max();
};

// How ranking orders configs with equal scores: in input order (PoolOrder) or by
// a caller-supplied prior, then input order (Prior); see CandidateSet::rank.
enum class TieBreak : std::uint8_t { PoolOrder = 0, Prior = 1 };

// How the workgroups that split one output tile's K loop combine their partial
// results: by the workgroups themselves (Tree), by a separate reduction pass
// over a workspace (Parallel), or by atomic adds into the output (Atomic).
enum class PartialReduction : std::uint8_t { None = 0, Tree = 1, Parallel = 2, Atomic = 3 };

// How a kernel is launched for one problem, in terms common to GEMM
// frameworks. The default is a static launch of one workgroup per output tile.
struct LaunchPlan {
  bool dynamic_queue                 = false;  // workgroups take output tiles from a shared queue
  std::size_t grid_wgs               = 0;      // workgroups launched; 0 means one per output tile
  PartialReduction partial_reduction = PartialReduction::None;  // None: no split tile
};

// The integration's launch of its kernels on the device it ranks for.
//
// launch_key() names a config's launch class. Contract: configs with equal
// signature (mt, mi, cache hints), equal attribute-spec values and equal
// launch key get the same plan() for every problem and context. The engine
// never interprets the key; it only compares keys, and configs that differ in
// it are separate candidates of an MLREC_v3 model whose serving options ask
// for launch keys (ModelInfo::launch_keys); other models ignore it. The
// default, 0 for every config, declares that every config of a signature
// launches alike.
//
// Ranking asks plan() only for configs that receive the full score, once per
// group of configs that share a candidate (see CandidateSet), and
// launch_key() once per config when a pool of such a model is grouped. Both
// must be thread-safe when the CandidateSet is shared between threads;
// exceptions they throw propagate out of the call that asked. plan() is on
// the ranking's path: what it needs of a config should be held per config
// (for instance by Config::index, prepared when the pool is built) rather
// than searched for in `attributes` by name on each call.
class LaunchModel {
 public:
  virtual ~LaunchModel()                                         = default;
  virtual LaunchPlan plan(const Config& config,
                          const Problem& problem,
                          const ExecutionContext& context) const = 0;
  virtual std::uint64_t launch_key(const Config&) const { return 0; }
  // Names the launch rule and its version, as the training pipeline records
  // it in an MLREC_v3 model's provenance (launch_model); a CandidateSet
  // refuses a launch model whose id differs from the one its model records.
  // Empty for none.
  virtual std::string id() const { return {}; }
  // Asks the memory system for what plan() will read of `config` (its
  // per-config record, for instance) without waiting for it. In an engine
  // built with TW_LEVER_PREFETCH, a ranking whose first tier is a cell
  // whitelist calls it during the query tower for the first config of each
  // key of that tier, before it plans them, so that the misses of their
  // records overlap. It must not change what plan() or launch_key() return,
  // and must not throw. The default asks for nothing.
  virtual void prefetch(const Config&) const noexcept {}
};

// Fixed per CandidateSet. Without `launch`, every config gets LaunchPlan{}
// and launch key 0.
struct PoolOptions {
  TieBreak tie_break = TieBreak::PoolOrder;
  std::shared_ptr<const LaunchModel> launch;
  // For a model with a device envelope (ModelInfo::device_envelope): on a
  // device outside it, a tier without a whitelist keeps this many keys for the
  // full score where the model's cascade keeps fewer (ModelInfo::cascade_keys).
  // 0 keeps the model's cascade everywhere.
  std::size_t envelope_cascade_keys = 0;
};

// Ranking result for one input config, which is configs[config_index] of the
// ranked list. `score` is meaningful only when `scored` is true; higher is better.
struct Result {
  std::size_t config_index = 0;
  double score             = 0.0;
  bool scored              = false;
};

}  // namespace tilewright
