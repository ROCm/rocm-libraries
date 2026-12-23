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

// The integration's choice, per ranking, of configs its pool offers no
// candidate for: a rule of its framework the engine does not know (for
// instance which of the variants of a kernel suits the problem).
//
// drop() appends to `dropped` the Config::index of every config that the
// ranking of `problem` on `hardware` in `context` (as the caller gives them)
// leaves out, in any order; an index no config of the pool has leaves nothing
// out. The ranking is then the one of the pool without those configs, which
// are unscored: they take no part in a tier, the cascade or min_scored's
// count, and a group of configs the model scores as one candidate is scored,
// planned (LaunchModel::plan) and served with its first config left in. What
// a pool holds as a whole still counts every config: which non-temporal
// variants it holds, its kernel families, the drift fallback's degraded cells
// and the stand-ins. Leaving nothing out ranks exactly as without a filter.
//
// drop() runs once per ranking that reaches a trained cell and must be
// thread-safe; equal arguments must give equal configs, as the re-rank memo
// counts on (a ranking that leaves configs out is not remembered). It must
// not rank with tilewright; exceptions it throws propagate out of the
// ranking.
//
// A filter whose choice depends on nothing but the trained cell a ranking
// reaches (route) says so with by_cell(); cell_drops() then appends the
// Config::index of the configs no ranking of cell `cell` of `model` offers,
// and drop() is not called. A group of configs the model scores as one
// candidate that loses every config stays in the cascade's first pass as far
// as its scale goes (the std of the embedding terms a FirstPassPrior
// multiplies its terms by), so that a prior fit without the filter keeps its
// scale, but is never kept, planned or scored; the other configs it names
// are left out as drop() leaves them out. A CandidateSet asks cell_drops()
// once per cell when it is built, so that its rankings pay nothing for it;
// rankings without one (rank_configs) ask it per ranking, with the same
// result.
class Model;
class ConfigFilter {
 public:
  virtual ~ConfigFilter() = default;
  virtual void drop(const Problem& problem,
                    const Hardware& hardware,
                    const ExecutionContext& context,
                    std::vector<std::size_t>& dropped) const = 0;
  virtual bool by_cell() const { return false; }
  virtual void cell_drops(const Model& model, int cell, std::vector<std::size_t>& dropped) const {
    (void)model;
    (void)cell;
    (void)dropped;
  }
};

// The terms of a FirstPassPrior: closed forms of the problem's sizes M, N, K
// and batch B, a config's macro tile mt.m and mt.n and depth mt.k, its
// cluster_dim_x and cluster_dim_y attributes CX and CY (1 where it has none)
// and the usable CUs U of the ranking's context (as tilewright::supports
// counts them). Every value below 1 counts as 1. With TM = ceil(M / mt.m)
// and TN = ceil(N / mt.n), the problem has T = TM TN B tiles in
// C = ceil(TM / CX) ceil(TN / CY) B clusters of S = CX CY tiles, of which
// P = max(floor(U / S), 1) run at once. Each term is the natural log of
// (every ratio taken as at least 1e-9):
//   LogTileFit                (M N) / (TM mt.m TN mt.n)
//   LogTileWaveEfficiency     T / (ceil(T / U) U)
//   LogKFit                   K / (ceil(K / mt.k) mt.k)
//   LogClusterFill            T / (C S)
//   LogClusterWaveEfficiency  C / (ceil(C / P) P)
//   LogTileAreaOverMn         (mt.m mt.n) / (M N + 1)
//   LogClusterSize            S
// Prior files name them (prior_feature_name), so members must never be
// reordered or inserted.
enum class PriorFeature : std::uint8_t {
  LogTileFit               = 0,
  LogTileWaveEfficiency    = 1,
  LogKFit                  = 2,
  LogClusterFill           = 3,
  LogClusterWaveEfficiency = 4,
  LogTileAreaOverMn        = 5,
  LogClusterSize           = 6,
  Count                    = 7
};

// A model's prior for the first pass of its cascade (ModelInfo::
// cascade_keys). A tier that is not a whitelist keeps its best cascade_keys
// candidates for the full score by their embedding term E alone; with a
// prior, by E + scale * sigma * sum over f of weights[f] * term_f, where
// term_f are the PriorFeature terms of the candidate's first config and
// sigma is the standard deviation of E over the tier's candidates whose E is
// finite (Scale::StdE) or 1 (Scale::Unit). Ties still go to the earlier
// candidate. The full scores, and so the order of what is kept, do not
// change. The other fields name the model the prior was fit for
// (first_pass_prior_fits); one left empty or 0 fits any model.
struct FirstPassPrior {
  enum class Scale : std::uint8_t { StdE = 0, Unit = 1 };
  double weights[static_cast<std::size_t>(PriorFeature::Count)] = {};
  Scale scale_by = Scale::StdE;
  double scale   = 1.0;
  std::string catalog;           // ModelInfo::feature_catalog_hash
  std::uint64_t spec_hash  = 0;  // ModelInfo::feature_spec_hash
  std::size_t trained_keys = 0;  // ModelInfo::trained_keys
  std::string training_data;     // Provenance::training_data_hash
};

// What the first pass of a cascade (ModelInfo::cascade_keys) reads for the
// embedding term E of a candidate outside the cell's whitelist, from a
// CandidateSet's per-cell data: the fp32 item embeddings (Fp32), or a copy of
// them at int8 with one scale per item, its largest magnitude over 127 (Int8).
// With Int8 the candidates' E, sigma and what the cascade keeps follow from
// the int8 copy, and the full score of a kept key reads its fp32 E: keys a
// ranking keeps score as with Fp32. Int8 keeps the copy and a second fp32
// copy of the embeddings per cell. rank_configs, which keeps no per-cell data,
// reads fp32 embeddings either way.
enum class FirstPassRows : std::uint8_t { Fp32 = 0, Int8 = 1 };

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
  // Leaves configs out of each ranking (ConfigFilter); null for none.
  std::shared_ptr<const ConfigFilter> filter;
  // Chooses what the model's cascade keeps (FirstPassPrior); null for none.
  std::shared_ptr<const FirstPassPrior> first_pass_prior;
  // What the first pass of a cascade reads (FirstPassRows).
  FirstPassRows first_pass_rows = FirstPassRows::Fp32;
};

// Ranking result for one input config, which is configs[config_index] of the
// ranked list. `score` is meaningful only when `scored` is true; higher is better.
struct Result {
  std::size_t config_index = 0;
  double score             = 0.0;
  bool scored              = false;
};

}  // namespace tilewright
