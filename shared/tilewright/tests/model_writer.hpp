// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Writes synthetic MLREC_v2 and MLREC_v3 model images so the tests never
// depend on the shipped weights.

#pragma once

#include "model_impl.hpp"
#include "tilewright/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace tilewright_test {

using Signature = std::array<int, 8>;

// fp32 values of one cell before they are stored at the model's weight type.
struct CellTensors {
  float temperature = 1.0f;
  std::vector<float> q_mean, q_std, i_mean, i_std, x_mean, x_std;
  std::vector<float> q_w0, q_b0, q_w2, q_b2, q_w4, q_b4;
  std::vector<float> i_w0, i_b0, i_w2, i_b2;
  std::vector<float> x_w0, x_b0, x_w2, x_b2;
};

struct CellSpec {
  std::string label;
  std::uint32_t embed_dim    = 8;
  std::uint32_t hidden_dim   = 16;
  std::uint32_t inter_hidden = 8;
  std::vector<Signature> signatures;
  std::vector<std::uint64_t> view_key_hashes;  // MLREC_v3
  // MLREC_v3 with clip: raw feature bounds; empty means unbounded.
  std::vector<float> q_lo, q_hi, i_lo, i_hi, x_lo, x_hi;
  std::uint64_t seed = 1;
  // Applied to the seeded random tensors before they are written.
  std::function<void(CellTensors&)> edit;
};

struct SplitSpec {
  std::string parent;
  char axis              = 'M';
  std::int32_t threshold = 0;
  std::string lo;
  std::string hi;
};

struct MiRow {
  std::uint32_t m, n, k;
  std::int32_t dtype;
  double cycles;
};

// One record of an MLREC_v3 stand-ins section: cell index, the whitelisted
// view key, its stand-ins best first.
struct StandInRecord {
  std::uint32_t cell = 0;
  std::uint64_t key  = 0;
  std::vector<std::uint64_t> standins;
};

// One MLREC_v3 item-attribute spec entry; transform 3 is one-hot over values.
struct AttrSpec {
  std::string name;
  std::int64_t default_value = 0;
  std::uint8_t transform     = 0;
  std::vector<std::int64_t> values;
};

struct ModelSpec {
  int version                        = 2;
  tilewright::WeightType weight_type = tilewright::WeightType::Fp32;
  std::string arch                   = "gfxtest";
  std::string feature_hash           = "e7fe4b524851e895";
  std::uint32_t q_dim                = 55;
  std::uint32_t i_dim                = 12;
  std::uint32_t x_dim                = 37;
  double parallel_mi_cu              = 4.0;
  double bw[3]                       = {0.0, 0.01, 0.0};
  double mi_default_cycles           = 32.0;
  std::uint8_t serving_flags         = 0;
  std::uint16_t cascade_keys         = 0;
  std::vector<MiRow> mi_table;
  std::vector<SplitSpec> splits;
  std::vector<CellSpec> cells;

  // MLREC_v3 header fields.
  std::uint32_t v3_serving_flags = 0;
  std::uint32_t v3_cascade_keys  = 0;
  double min_cu_fraction         = 1.0;
  double max_cu_fraction         = 1.0;
  std::uint8_t schedules         = 1;
  std::uint8_t clip              = 0;
  std::vector<AttrSpec> attributes;
  // The trained-key section, written as given when the serving flags ask
  // for the trained-key gate (0x80).
  std::vector<std::uint64_t> trained_keys;
  // The CU floor, written as given when the serving flags ask for it (0x100).
  std::uint32_t min_effective_cus = 0;
  // The alignment veto's K and line in bits, written as given when the
  // serving flags ask for it (0x200).
  std::uint32_t veto_k_min      = 0;
  std::uint32_t veto_align_bits = 0;
  // The drift fallback's keep_ppm, written as given when the serving flags ask
  // for the fallback (0x400).
  std::uint32_t drift_keep_ppm = 0;
  // The stand-ins section, its records written as given (count first) when
  // the serving flags ask for stand-ins (0x1000).
  std::vector<StandInRecord> standins;
  // The summation-order modes, written as given when the serving flags ask
  // for them (0x2000).
  std::uint8_t uso_modes = 0;
  // The device envelope's ranges, written as given (count first), then the
  // training device's descriptor, when the serving flags ask for it (0x4000).
  std::vector<tilewright::AxisRange> device_envelope;
  tilewright::DeviceDescriptor training_device{128, 4, 65536, 2u << 20, 1000000, 4096, 2000000};
  // The training device's further values (field, value), written as given
  // (count first) when the serving flags ask for them (0x8000).
  std::vector<std::pair<std::uint8_t, std::uint64_t>> device_extras;
  // Written instead of the spec's hash when nonzero.
  std::uint64_t spec_hash_override = 0;
  // MLREC_v3 provenance entries (key, value), written when not empty, then
  // `header_extra` at the end of the header.
  std::vector<std::pair<std::string, std::string>> provenance;
  std::vector<unsigned char> header_extra;
};

// The MLREC_v3 catalog hash and dims before attribute features.
constexpr const char* kV3Hash = "b8b9f4a518add96f";
constexpr std::uint32_t kV3Q  = 59;
constexpr std::uint32_t kV3I  = 8;
constexpr std::uint32_t kV3X  = 44;

// The same for the v4 catalog of MLREC_v3 files.
constexpr const char* kV4Hash = "ed2a43d8dd66ca6c";
constexpr std::uint32_t kV4Q  = 61;
constexpr std::uint32_t kV4I  = 8;
constexpr std::uint32_t kV4X  = 50;

// The same for the v5 catalog of MLREC_v3 files.
constexpr const char* kV5Hash = "b4f03f6e64fd0e40";
constexpr std::uint32_t kV5Q  = 65;
constexpr std::uint32_t kV5I  = 8;
constexpr std::uint32_t kV5X  = 56;

// `attributes` as the engine's attribute spec.
std::vector<tilewright::detail::AttributeFeature> attribute_features(
    const std::vector<AttrSpec>& attributes);

// The feature_spec_hash MLREC_v3 stores for `attributes`, as this engine
// computes it.
std::uint64_t spec_hash(const std::vector<AttrSpec>& attributes);

// The same for an MLREC_v3 file of the catalog whose hash is `catalog_hash`
// (v3 for a hash that names no MLREC_v3 catalog).
std::uint64_t spec_hash(const std::vector<AttrSpec>& attributes, const std::string& catalog_hash);

// Item features `attributes` add.
std::uint32_t attribute_dims(const std::vector<AttrSpec>& attributes);

// `spec` as an MLREC_v3 model with `attributes` (dims set accordingly).
ModelSpec as_v3(ModelSpec spec, std::vector<AttrSpec> attributes = {});

// `spec` as an MLREC_v3 model of the v4 catalog with `attributes`.
ModelSpec as_v4(ModelSpec spec, std::vector<AttrSpec> attributes = {});

// A device envelope of every axis the v5 features read, with ranges no
// device leaves.
std::vector<tilewright::AxisRange> wide_envelope();

// `spec` as an MLREC_v3 model of the v5 catalog with `attributes` and the
// device envelope `envelope` (wide_envelope() when empty), with its serving
// flag (0x4000).
ModelSpec as_v5(ModelSpec spec,
                std::vector<AttrSpec> attributes          = {},
                std::vector<tilewright::AxisRange> envelope = {});

struct Image {
  std::vector<unsigned char> bytes;
  // Byte offset of every written field, e.g. "n_cells", "cell0.q_w0", "split1.axis".
  std::map<std::string, std::size_t> at;
  std::size_t header_size = 0;
};

// The seeded tensors of `cell` (dims from the cell, feature dims from the
// engine) with `cell.edit` applied.
CellTensors tensors_of(const CellSpec& cell);
CellTensors tensors_of(const CellSpec& cell, std::size_t q, std::size_t i, std::size_t x);

Image write_model(const ModelSpec& spec);

// Recomputes the payload CRC after the payload bytes were patched.
void refresh_crc(Image& image);

// An MLREC_v3 model file `bytes` served with the drift fallback at
// `keep_ppm` (serving flag 0x400 and its field, after the trained keys, the CU
// floor and the alignment veto's fields): the header grows by the field, the
// payload is unchanged. Throws std::invalid_argument for a file that has the
// flag, or a serving flag above 0x2000, whose header fields it cannot place the
// field after; without_drift_fallback first gives a file that has the flag
// another share.
std::vector<unsigned char> with_drift_fallback(const std::vector<unsigned char>& bytes,
                                               std::uint32_t keep_ppm);

// `bytes` without the drift fallback (its serving flag and field removed, as
// training_pipeline/lib/mlrec.py's without_drift_fallback removes them): the
// file itself when it is not an MLREC_v3 file or has none.
std::vector<unsigned char> without_drift_fallback(const std::vector<unsigned char>& bytes);

// The bytes of a stand-ins section of `records`, in the order given.
std::vector<unsigned char> standins_section(const std::vector<StandInRecord>& records);

// An MLREC_v3 model file `bytes` with the stand-ins of `records` (serving flag
// 0x1000 and its section, after the drift fallback's field and before the
// summation-order modes and the provenance): the header grows by the section,
// the payload is unchanged. Throws std::invalid_argument for a file that is not
// MLREC_v3, has the flag, or has a serving flag above 0x2000; without_standins
// first gives a file that has the flag other records.
std::vector<unsigned char> with_standins(const std::vector<unsigned char>& bytes,
                                         const std::vector<StandInRecord>& records);

// `bytes` without the stand-ins (their serving flag and section removed, as
// training_pipeline/lib/mlrec.py's without_standins removes them): the file
// itself when it is not an MLREC_v3 file or has none.
std::vector<unsigned char> without_standins(const std::vector<unsigned char>& bytes);

// The stand-in records of the MLREC_v3 file `bytes`, as its section lists
// them; empty without the flag.
std::vector<StandInRecord> standin_records(const std::vector<unsigned char>& bytes);

// Stand-in records for every cell of `model` (an MLREC_v3 model with the
// trained-key gate), chosen without data: for each whitelisted view key a cell
// lists as trained, ascending, up to `depth` trained keys the cell does not
// list, those of `prefer` (ascending) first, from a position the key's place
// in the cell picks, then the trained keys after the key, ascending and
// wrapping around. Valid records the loader accepts; deterministic.
std::vector<StandInRecord> synthetic_standins(const tilewright::Model& model,
                                              const std::vector<std::uint64_t>& prefer = {},
                                              std::size_t depth                        = 2);

void put_u16(Image& image, std::size_t offset, std::uint16_t v);
void put_u32(Image& image, std::size_t offset, std::uint32_t v);
void put_u64(Image& image, std::size_t offset, std::uint64_t v);
void put_f32(Image& image, std::size_t offset, float v);
void put_f64(Image& image, std::size_t offset, double v);

// `spec` with fp32 weights equal to what the engine dequantizes from `spec`'s
// stored weights, so both score identically.
ModelSpec dequantized(const ModelSpec& spec);

// A model with one small cell per base grid label (96 cells, grid order).
ModelSpec grid_model(tilewright::WeightType wt = tilewright::WeightType::Fp32);

std::string base_label(std::size_t m, std::size_t n, std::size_t k, std::size_t batch);

}  // namespace tilewright_test
