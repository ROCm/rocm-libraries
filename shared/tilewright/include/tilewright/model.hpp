// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "tilewright/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tilewright {

class Model;
using ModelPtr = std::shared_ptr<const Model>;

// Where an MLREC_v3 model came from, as its file records it; a field the file
// does not record is empty.
struct Provenance {
  std::string config_id;           // the training configuration
  std::string training_data_hash;  // the data the model was trained on
  std::string source_revision;     // the training pipeline's sources
  std::string date;                // when the model was trained (ISO 8601)
  std::string launch_model;        // LaunchModel::id() of the plans it trained with
};

// An MLREC_v3 serving rule for the layouts with exactly one K-contiguous
// operand: A transposed with B transposed (A is), and neither transposed (B
// is). For a problem whose K exceeds `k_min` and whose K elements of that
// operand fill no whole number of `align_bits`-bit lines (counted in the
// element widths of the non-temporal rule: 32 bits for Float and XFloat32, 8
// for the 8-bit floating types, 16 for any other type), a kernel whose cache
// hint on that operand is the non-temporal one (4) takes no part in the
// ranking, unless no other kernel would; then the problem ranks as without the
// veto. Off unless the model file declares it, and never together with the
// non-temporal rule.
struct AlignmentVeto {
  bool on                  = false;
  std::uint32_t k_min      = 0;
  std::uint32_t align_bits = 0;
};

// The quantities of a device (Hardware::device with the usable CUs of the
// ExecutionContext) of which a v5 model records the range it was trained on,
// its device envelope:
//   UsableCus              the CUs the kernels may use
//   Xccs                   the XCCs of the device
//   CusPerXcc              usable CUs per XCC
//   MemoryBytesPerCuCycle  peak memory bytes per engine clock cycle and usable CU
//   L2BytesPerCu           the L2 of every XCC per usable CU
//   EngineClockKhz         the peak engine clock
//   SePerXcc               shader engines per XCC
//   WgpPerSe               WGPs per shader engine the kernels may use
//   MemoryPartitions       partitions of the device memory
//   LlcBytesPerCu          the last-level cache per usable CU
// Feature catalog v5 reads the first six. On a device outside the envelope a
// ranking clamps CusPerXcc to EngineClockKhz to their ranges before it
// computes the v5 features, so that it ranks for the nearest device the
// model was trained on with the device's own usable CUs; the others are
// recorded and reported, not clamped. The values are stored in model files:
// members must never be reordered or inserted.
enum class DeviceAxis : std::uint8_t {
  UsableCus             = 0,
  Xccs                  = 1,
  CusPerXcc             = 2,
  MemoryBytesPerCuCycle = 3,
  L2BytesPerCu          = 4,
  EngineClockKhz        = 5,
  SePerXcc              = 6,
  WgpPerSe              = 7,
  MemoryPartitions      = 8,
  LlcBytesPerCu         = 9,
  Count                 = 10
};

// The trained range [lo, hi] of one axis of a device envelope.
struct AxisRange {
  DeviceAxis axis = DeviceAxis::UsableCus;
  double lo       = 0.0;
  double hi       = 0.0;
};

// One axis of a model's device envelope on a device and context: the
// device's value, the trained range, the value the v5 features are computed
// with (`served`: clamped to the range on an axis a ranking clamps, else the
// value) and whether the value lies outside the range.
struct DeviceAxisValue {
  DeviceAxis axis = DeviceAxis::UsableCus;
  double value    = 0.0;
  double lo       = 0.0;
  double hi       = 0.0;
  double served   = 0.0;
  bool outside    = false;
};

// The axis's name as device_envelope_check and the training pipeline spell
// it ("usable_cus", "xccs", "cus_per_xcc", "memory_bytes_per_cu_cycle",
// "l2_bytes_per_cu", "engine_clock_khz", "se_per_xcc", "wgp_per_se",
// "memory_partitions", "llc_bytes_per_cu"), or "" for no axis.
const char* device_axis_name(DeviceAxis axis) noexcept;

struct ModelInfo {
  std::string arch;
  std::string feature_catalog_hash;
  WeightType weight_type = WeightType::Fp32;
  std::size_t n_cells    = 0;
  std::size_t n_splits   = 0;

  int format_version              = 2;  // MLREC_v<format_version>
  std::uint64_t feature_spec_hash = 0;  // of the item-attribute spec (MLREC_v3)
  std::size_t query_dim = 0, item_dim = 0, inter_dim = 0;
  // Supported contexts: usable CUs as a fraction of the device's, and a bit
  // per Schedule value.
  double min_cu_fraction = 1.0;
  double max_cu_fraction = 1.0;
  std::uint8_t schedules = 1;
  // MLREC_v3: the fewest usable CUs the model supports on any device (its
  // CU floor), 0 for a model without one.
  std::size_t min_effective_cus = 0;
  // The uniform summation orders the model serves (ExecutionContext::
  // uniform_summation_order), a bit per mode: bit 0 off, bit 1 on. Both for
  // a model whose file declares none (every MLREC_v2 model).
  std::uint8_t uso_modes = 0x3;
  // Serving options.
  std::size_t cascade_keys = 0;
  bool whitelist_tier      = true;
  bool launch_keys         = false;  // the pool is grouped by launch key (MLREC_v3)
  bool small_batched_rule  = true;
  bool dot2_rule           = true;
  bool non_temporal_rule   = true;
  // MLREC_v3: batched problems with K <= 512 that are thin along exactly one
  // of M and N (M <= 32 < N, or 32 < M <= 128 with N <= 32) keep one signature
  // of each kernel family (equal mt and mi) the non-temporal rule rejects
  // whole: its hint-free one, else the one with the lowest (cache_hints_a,
  // cache_hints_b), with every kernel of it whatever its attributes or launch
  // key.
  bool non_temporal_family_rule = false;
  // MLREC_v3: the alignment veto, off for a model whose file has none.
  AlignmentVeto alignment_veto;
  bool clip = false;
  // MLREC_v3: the model was trained on the integration's bank as well as its
  // table, so an integration with a bank serves both. Ranking does not read it.
  bool bank = false;
  // MLREC_v3: only kernels whose view key had training data (the file lists
  // `trained_keys` of them) are scored, unless none of them is feasible for
  // the problem; then every feasible kernel is (CandidateSet::untrained_keys).
  // What the non-temporal rule reads of the pool still counts every kernel.
  bool trained_key_gate    = false;
  std::size_t trained_keys = 0;
  // MLREC_v3 drift fallback: a candidate set that holds fewer than
  // drift_keep_ppm millionths of a cell's whitelisted view keys the model
  // lists as trained serves that cell degraded (CandidateSet::degraded_cells);
  // 0 for a model without it.
  std::uint32_t drift_keep_ppm = 0;
  // MLREC_v3: the model was trained with kernel guards: the integration's
  // guards sidecar offers some kernels only for problems whose free sizes
  // reach a minimum, so an integration serves the model only with that
  // sidecar applied. Ranking does not read it.
  bool kernel_guards = false;
  // MLREC_v3 stand-ins: the records the model lists, each naming up to
  // standin_depth trained view keys, best first, that stand in for one
  // whitelisted view key of a cell on a pool that holds no config of it
  // (CandidateSet::standins); 0 for a model without them.
  std::size_t standin_lists = 0;
  std::size_t standin_depth = 0;
  // Base grid labels with no node in the split tree. An MLREC_v3 model scores
  // their problems through the nearest base label that has a trained cell.
  std::size_t uncovered_base_labels = 0;
  // Catalog v5: the trained range of each device axis the file records (its
  // device envelope), in ascending axis order; empty for other catalogs.
  std::vector<AxisRange> device_envelope;
  // Catalog v5: the descriptor of the device the model was trained on, which
  // stands in for every value a given descriptor leaves unknown (0); all 0
  // for other catalogs. A file without the training device's shader-engine
  // layout, memory partitions or last-level cache leaves those 0.
  DeviceDescriptor training_device;
  // Host memory of the weights: the packed form, held while the model lives,
  // and the fp32 copies of every cell, of which the engine holds those of the
  // cells in use within the cache limit (set_cache_limit). The matrices of the
  // query and item towers are held at the stored precision instead (int4 as
  // int8).
  std::size_t packed_bytes   = 0;
  std::size_t expanded_bytes = 0;
  Provenance provenance;
};

// Feature vectors the scorer computes for one (problem, config) pair, before
// whitening. compute_features returns empty vectors for invalid hardware.
struct Features {
  std::vector<float> query;
  std::vector<float> item;
  std::vector<float> interaction;
};

// Hash of the feature catalog of MLREC_v2 files.
const char* feature_catalog_hash() noexcept;

// Hashes of every feature catalog this engine computes (MLREC_v2, then the
// v3, v4 and v5 catalogs of MLREC_v3). Model files carrying another hash are
// rejected at load.
std::vector<std::string> feature_catalog_hashes();

// Loads a model file. Returns nullptr on any error and stores the reason in
// *error when error is non-null. Loading a path that resolves to an already
// loaded file returns the same model.
ModelPtr load_model(const std::string& path, std::string* error = nullptr) noexcept;

// Loads a model from an in-memory image of a model file. Not cached.
ModelPtr load_model_from_memory(const void* data,
                                std::size_t size,
                                std::string* error = nullptr) noexcept;

// Looks up `logic_stem`, the key of a library's problem type, in
// `<dir>/tilewright_index` and loads the model of the stem's first row
// without a PCI chip ID. Returns nullptr with *error left empty when the
// index file or such a row is absent, and nullptr with *error set when the
// listed model fails to load or a row of the stem is malformed. When
// `model_file` is non-null it receives the name of the model file the chosen
// row lists (as written in the index, relative to `dir`), and is empty when no
// row was chosen; the model's sidecars (`<name up to its first '.'>.tilewright.
// blocklist`, `.guards`, `.prior` and `.veto`) are named after that file.
ModelPtr load_model_by_index(const std::string& logic_stem,
                             const std::string& dir,
                             std::string* error = nullptr,
                             std::string* model_file = nullptr) noexcept;

// As above for a device whose PCI chip ID is `pci_chip_id` (0: unknown): the
// stem's first row naming that chip ID is preferred to its first row without
// one. A plain literal 0 as the third argument is ambiguous with the overload
// above; pass a std::uint32_t (a variable, 0u).
ModelPtr load_model_by_index(const std::string& logic_stem,
                             const std::string& dir,
                             std::uint32_t pci_chip_id,
                             std::string* error = nullptr,
                             std::string* model_file = nullptr) noexcept;

ModelInfo describe(const Model& model);

// Index of the trained cell that scores `problem` (the split-tree leaf, or its
// nearest trained ancestor), or -1 when there is none. When the problem's base
// label has neither, an MLREC_v3 model routes through the nearest base label
// that has one (summed tier distance over M, N, K and batch), so it routes
// every problem.
int route(const Model& model, const Problem& problem) noexcept;

// Label of cell `cell` (as returned by route), or an empty string.
std::string cell_label(const Model& model, int cell);

// For exclusive use of the device (a default ExecutionContext).
Features compute_features(const Model& model,
                          const Problem& problem,
                          const Config& config,
                          const Hardware& hardware);

Features compute_features(const Model& model,
                          const Problem& problem,
                          const Config& config,
                          const Hardware& hardware,
                          const ExecutionContext& context);

// For a config launched as `plan` (MLREC_v2 features ignore it); the overload
// above uses LaunchPlan{}.
Features compute_features(const Model& model,
                          const Problem& problem,
                          const Config& config,
                          const Hardware& hardware,
                          const ExecutionContext& context,
                          const LaunchPlan& plan);

// True when the model declares `context` on `hardware`. v2 models cover
// only every CU (cu_budget 0 or at least hardware.N_CU) with Schedule::Default.
// v3 models cover the schedules and uniform summation orders they list and
// the CU budgets whose usable CUs, as a fraction of hardware.N_CU, lie in
// their range and, for a model with a CU floor, number at least that floor
// (ModelInfo). A ranking for a context outside this only by its CU budget is
// still scored, at the nearest budget the model covers (scoring_context).
// Catalog v5 reads the device's CUs, LDS and L2 from hardware.device in place
// of N_CU, lds_capacity and L2_capacity, here and wherever else it reads them,
// each value the descriptor leaves unknown (0) from the model's training
// device (ModelInfo::training_device; unknown CUs from N_CU first).
bool supports(const Model& model,
              const ExecutionContext& context,
              const Hardware& hardware) noexcept;

// The context a ranking for `context` on `hardware` is scored at: `context`
// itself when supports(model, context, hardware). Otherwise, for a schedule
// and a uniform summation order the model lists and hardware with CUs, the
// context with the usable CUs nearest to the context's that the model
// covers on this device: for fewer CUs than its range, the fewest it covers
// (its CU floor or its smallest CU fraction of hardware.N_CU, whichever is
// more), and for more, the most. On a device with no usable CU count the
// model covers (fewer CUs than the floor, for one), the most its largest
// fraction allows (the whole device for a largest fraction of 1), a context
// supports() rejects. Every CU is returned as cu_budget 0; the returned
// context's other fields are those of `context`. A context supports()
// rejects with a schedule or a uniform summation order the model does not
// list, or on hardware.N_CU 0, gets std::nullopt. The features and launch
// plans (LaunchModel::plan) of
// the ranking are those of the returned context; the caller still
// launches the ranked kernels with its own budget.
std::optional<ExecutionContext> scoring_context(const Model& model,
                                                const ExecutionContext& context,
                                                const Hardware& hardware) noexcept;

// Per axis of the model's device envelope (ModelInfo::device_envelope), its
// value on `hardware` at the usable CUs of `context`'s scoring context, as a
// ranking reads them; empty for a model without an envelope only. For a
// context whose schedule or uniform summation order the model does not
// serve (one it ranks nothing for), the values are those of the same CU
// budget in a mode it serves: the axes do not depend on the mode.
std::vector<DeviceAxisValue> device_envelope_check(const Model& model,
                                                   const Hardware& hardware,
                                                   const ExecutionContext& context);

// Names of the Config attributes the model reads, so callers can leave out
// the others (v2 models read none). A config without one of them is ranked
// as if it had the model's default value.
std::vector<std::string> attribute_names(const Model& model);

// The name prior files give `feature` ("log_tile_fit",
// "log_tile_wave_efficiency", "log_k_fit", "log_cluster_fill",
// "log_cluster_wave_efficiency", "log_tile_area_over_mn",
// "log_cluster_size"), or "" for none.
const char* prior_feature_name(PriorFeature feature) noexcept;

// Reads a first-pass prior (FirstPassPrior) from the text of a prior file:
// lines of blank-separated fields, where blank lines and those starting with
// '#' are skipped. The first line is `tilewright_first_pass_prior 1` (the
// format version); then, each at most once:
//   weight <feature name> <value>    one per feature; a feature without one weighs 0
//   scale std_e <value> | scale unit <value>    FirstPassPrior::Scale; std_e 1 without one
//   catalog <hash>    spec_hash <decimal>    trained_keys <decimal>    training_data <hash>
// It needs at least one weight; every value is finite. Returns nullptr with
// *error set (when non-null) for any other text.
std::shared_ptr<const FirstPassPrior> parse_first_pass_prior(const std::string& text,
                                                             std::string* error = nullptr);

// As above for the file at `path`; nullptr with *error set when it cannot be
// read.
std::shared_ptr<const FirstPassPrior> load_first_pass_prior(const std::string& path,
                                                            std::string* error = nullptr) noexcept;

// Whether `prior` was fit for `model`: each of its model fields that is set
// equals the model's (ModelInfo, Provenance). Otherwise *why, when non-null,
// names the first that differs.
bool first_pass_prior_fits(const Model& model,
                           const FirstPassPrior& prior,
                           std::string* why = nullptr);

// A cell veto: per trained cell of a model, named by its label
// (cell_label), the view-key hashes of the candidates that no ranking
// reaching the cell offers (cell_veto_filter). The other fields name the
// model it was built for (cell_veto_fits); one left empty or 0 fits any
// model.
struct CellVeto {
  std::vector<std::pair<std::string, std::vector<std::uint64_t>>> cells;  // hashes ascending
  std::string catalog;
  std::uint64_t spec_hash  = 0;
  std::size_t trained_keys = 0;
  std::string training_data;
};

// Reads a cell veto from the text of a veto file: lines of blank-separated
// fields, where blank lines and those starting with '#' are skipped. The
// first line is `tilewright_cell_veto 1` (the format version); then, each
// at most once: catalog <hash>, spec_hash <decimal>, trained_keys
// <decimal>, training_data <hash>; and at most once per cell
// `cell <label> <hash> ...`, each hash 16 lowercase hex digits. Returns
// nullptr with *error set (when non-null) for any other text.
std::shared_ptr<const CellVeto> parse_cell_veto(const std::string& text,
                                                std::string* error = nullptr);

// As above for the file at `path`; nullptr with *error set when it cannot be
// read.
std::shared_ptr<const CellVeto> load_cell_veto(const std::string& path,
                                               std::string* error = nullptr) noexcept;

// Whether `veto` fits `model`: each of its catalog, spec_hash, trained_keys
// and training_data that is set equals the model's (as for
// first_pass_prior_fits), and each cell it names is one of the model's.
// Otherwise *why, when non-null, names the first that differs.
bool cell_veto_fits(const Model& model, const CellVeto& veto, std::string* why = nullptr);

// The ConfigFilter that leaves out of every ranking of `model` reaching a
// cell the configs of `configs` whose view key (as the model's feature
// catalog computes it) `veto` names for that cell. It decides by cell
// alone (ConfigFilter::by_cell). Throws std::invalid_argument when the veto
// does not fit the model, for an MLREC_v2 model, and for a config with an
// empty or duplicate attribute name.
std::shared_ptr<const ConfigFilter> cell_veto_filter(ModelPtr model,
                                                     std::shared_ptr<const CellVeto> veto,
                                                     const std::vector<Config>& configs);

// The PriorFeature terms of `config` for `problem` with `usable_cus` usable
// CUs, in PriorFeature order.
std::vector<double> prior_terms(const Problem& problem, const Config& config, std::size_t usable_cus);

// The data rankings build on first use and can build again: the fp32 weights
// of a model's cells and a CandidateSet's per-cell whitelist membership and
// item embeddings. Over every model and candidate set of the process it stays
// in memory while its total is within the cache limit; past it, the least
// recently used parts are released and rebuilt when next needed, with the
// same results. The limit is TILEWRIGHT_CACHE_MB MiB when that is set, else
// 1 GiB. A part in use is kept even when it alone exceeds the limit.
void set_cache_limit(std::size_t bytes) noexcept;
std::size_t cache_limit() noexcept;
// Bytes the cache holds now.
std::size_t cache_usage() noexcept;

// Zeroed memory for data that a ranking reads on every call, such as what a
// LaunchModel's plan() reads of each config: at least `bytes`, 64-byte
// aligned. On Linux it is whole 2 MiB pages at a 2 MiB boundary, backed by
// transparent huge pages unless the system has them off; where the system
// refuses that mapping, and on other systems, it comes from the heap. Throws
// std::bad_alloc only when the heap cannot supply it either. free_huge_pages
// takes it back given the same `bytes`.
void* allocate_huge_pages(std::size_t bytes);
void free_huge_pages(void* p, std::size_t bytes) noexcept;

// A caller's fixed pool of candidate kernels, ranked against one model.
// Per-cell data that depends only on the pool is computed once and reused
// within the cache limit (set_cache_limit): whitelist membership and the item
// embeddings of whitelisted configs on the first rank call that reaches the
// cell, the item embeddings of the other configs on the first rank call that
// scores one of them. Configs the model's feature catalog cannot tell apart
// share that data and their score; for an MLREC_v3 model those are configs
// with equal signature and spec attributes, and equal PoolOptions::launch
// launch key when the model serves launch keys (ModelInfo::launch_keys),
// launched as its plan for the first of them in pool order. Safe to share
// between threads.
class CandidateSet {
 public:
  // Throws std::invalid_argument for a null model, for a config with an
  // empty or duplicate attribute name, when the model's provenance names
  // a launch model (Provenance::launch_model) and options.launch is null or
  // has another id(), or when options.first_pass_prior was fit for another
  // model (first_pass_prior_fits). options.filter names configs by their
  // Config::index.
  CandidateSet(ModelPtr model, std::vector<Config> configs, PoolOptions options = {});
  ~CandidateSet();

  CandidateSet(const CandidateSet&)            = delete;
  CandidateSet& operator=(const CandidateSet&) = delete;

  const Model& model() const noexcept;
  const std::vector<Config>& configs() const noexcept;

  // The groups of configs a model with the trained-key gate
  // (ModelInfo::trained_key_gate) leaves out while a trained one is feasible,
  // and their configs; 0 for any other model.
  std::size_t untrained_keys() const noexcept;
  std::size_t untrained_configs() const noexcept;

  // The cells (indices as route() returns them, ascending) that the model's
  // drift fallback (ModelInfo::drift_keep_ppm) serves degraded: this pool
  // holds no config of too many of their trained whitelisted view keys. Fixed
  // when the set is built; empty for a model without the fallback.
  std::vector<std::size_t> degraded_cells() const;

  // The cells (indices as route() returns them, ascending) whose whitelist
  // stand-ins the model lists (ModelInfo::standin_lists) join on this pool,
  // and the view-key hashes of those of cell `cell`, ascending (empty for
  // any other cell). For each trained whitelisted view key of a cell that
  // this pool holds no config of, in ascending order of the keys, the first
  // stand-in its record names that the pool holds and no earlier missing
  // key took joins. Fixed when the set is built; empty for a model without
  // stand-ins and on a pool that holds every trained whitelisted key.
  std::vector<std::size_t> standin_cells() const;
  std::vector<std::uint64_t> standins(std::size_t cell) const;

  // Ranks for exclusive use of the device (a default ExecutionContext).
  // Returns one Result per config. Scored configs come first: survivors of the
  // cell's whitelist (every feasible config when the whitelist keeps none)
  // best-first, followed (only when min_scored exceeds their count) by the
  // remaining feasible configs best-first; ties keep input order. While the
  // whitelist keeps a feasible config, the cell's stand-ins (standins())
  // rank with its survivors and are not among the remaining configs, and
  // min_scored is still compared with the survivors' count. In a cell
  // the drift fallback serves degraded (degraded_cells()), the remaining
  // feasible configs are scored whatever min_scored and both are ordered
  // together, best-first. Unscored configs, including those whose score is
  // not finite, follow in input order.
  // Invalid hardware (a zero field; for a catalog-v5 model, of the device it
  // is served on, whose unknown values come from its training device, so
  // never) or a problem with no trained cell returns every config unscored.
  // With a nonzero hardware.device.wgp_per_se, the configs whose cluster
  // holds more workgroups (DeviceDescriptor) are left out of the ranking, as
  // if the pool lacked them, and are unscored. So are the configs the pool's
  // filter leaves out of the ranking (PoolOptions::filter, ConfigFilter).
  // The pool's first-pass prior (PoolOptions::first_pass_prior) chooses the
  // candidates a cascade keeps.
  std::vector<Result> rank(const Problem& problem,
                           const Hardware& hardware,
                           std::size_t min_scored = 0) const;

  // As above, for `context`, scored at scoring_context(model(), context,
  // hardware): every config is unscored when that has no value (a schedule
  // the model does not list). With TieBreak::Prior, configs with
  // equal scores are ordered by ascending (*prior)[config position],
  // non-finite last, then by input order; with TieBreak::PoolOrder or a null
  // prior, ties keep input order. A non-null prior must hold one value per
  // config (std::invalid_argument otherwise).
  std::vector<Result> rank(const Problem& problem,
                           const Hardware& hardware,
                           const ExecutionContext& context,
                           std::size_t min_scored           = 0,
                           const std::vector<double>* prior = nullptr) const;

  // The best k configs: the scored results among the first k of
  // rank(problem, hardware, context, k, prior), so fewer than k when fewer
  // are scored. Only these results are ordered and written.
  std::vector<Result> rank_top(const Problem& problem,
                               const Hardware& hardware,
                               const ExecutionContext& context,
                               std::size_t k,
                               const std::vector<double>* prior = nullptr) const;

  // As above, replacing the contents of `out`, whose capacity is reused.
  void rank_top(const Problem& problem,
                const Hardware& hardware,
                const ExecutionContext& context,
                std::size_t k,
                std::vector<Result>& out,
                const std::vector<double>* prior = nullptr) const;

  // Builds now what rankings would build on first use, so that a caller can
  // pay for it at load time: for each cell of `cells` (indices as route()
  // returns them; other values are ignored), its fp32 weights, its whitelist
  // membership and the item embeddings of every config. What it builds is
  // held within the cache limit like the rest, so with a limit below the
  // total the cells prepared first may be released again.
  void prepare(const std::vector<int>& cells) const;

  // As prepare(cells) with every cell of the model, then a copy of what
  // rankings of a cell's whitelist read (every cell's whitelist and tensors,
  // the pool's arrays and, once built, the kernel part of the interaction
  // features) in memory of allocate_huge_pages, which later rankings read.
  // The copy is held as long as the CandidateSet, outside the cache limit;
  // without the memory for it, rankings read the data in place.
  void prepare() const;

  // As prepare(cells) with the cell `problem` routes to, plus the interaction
  // features that depend only on the kernel for problems with the data types
  // of `problem` on `hardware`.
  void prepare(const Problem& problem, const Hardware& hardware) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Same result as CandidateSet::rank for an ad-hoc config list, without caching.
// Throws std::invalid_argument for a config with an empty or duplicate
// attribute name.
std::vector<Result> rank_configs(const Model& model,
                                 const Problem& problem,
                                 const Hardware& hardware,
                                 const std::vector<Config>& configs,
                                 std::size_t min_scored = 0);

// Same result as a CandidateSet of `configs` with PoolOptions{tie_break}
// ranked with these arguments, without caching.
std::vector<Result> rank_configs(const Model& model,
                                 const Problem& problem,
                                 const Hardware& hardware,
                                 const ExecutionContext& context,
                                 const std::vector<Config>& configs,
                                 std::size_t min_scored           = 0,
                                 TieBreak tie_break               = TieBreak::PoolOrder,
                                 const std::vector<double>* prior = nullptr);

// Same result as a CandidateSet of `configs` with `options` ranked with these
// arguments, without caching.
std::vector<Result> rank_configs(const Model& model,
                                 const Problem& problem,
                                 const Hardware& hardware,
                                 const ExecutionContext& context,
                                 const std::vector<Config>& configs,
                                 const PoolOptions& options,
                                 std::size_t min_scored           = 0,
                                 const std::vector<double>* prior = nullptr);

}  // namespace tilewright
