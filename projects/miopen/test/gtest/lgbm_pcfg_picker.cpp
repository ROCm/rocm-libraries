// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Unit tests for the per-solver perf-config picker. All but one are CPU-only.
// GPU_LgbmPcfgPickerStrictArch_FP16 needs a HIP device for its MockHandle.
// Three kinds of checks:
//   * a self-contained ranking invariant: ScorePickForTest returns a
//     deterministic permutation of the bucket's real candidate descriptors
//     (nothing invented or dropped), driven off the shipped catalog+metadata,
//   * a golden-vector parity gate: the LightGBM text-model walker (LgbmForest)
//     reproduces LightGBM's own raw scores within a tight tolerance on committed
//     (features -> score) vectors, for each per-solver model, and
//   * the (solver, arch, direction) hold-outs in HeldOutOfPicker, and the default-config score
//     margin in DefaultMargin / KeepAboveDefaultMargin.

#include <gtest/gtest.h>

#include <miopen/config.h>

#if MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK

#include <miopen/conv/heuristics/lgbm_pcfg_pick.hpp>
#include <miopen/conv/heuristics/lgbm_pcfg_metadata.hpp>
#include <miopen/conv/heuristics/lgbm_forest.hpp>
#include <miopen/conv_algo_name.hpp>

#include <miopen/conv/problem_description.hpp>
#include <miopen/convolution.hpp>
#include <miopen/db_path.hpp>
#include <miopen/filesystem.hpp>
#include <miopen/handle.hpp>
#include <miopen/logger.hpp>
#include <miopen/tensor.hpp>

#include "gtest_common.hpp" // DevDescription, MockHandle

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using miopen::ai::lgbm::LgbmForest;
using miopen::ai::lgbm::pcfg::BucketKey;
using miopen::ai::lgbm::pcfg::DefaultMargin;
using miopen::ai::lgbm::pcfg::GfxCode;
using miopen::ai::lgbm::pcfg::HeldOutOfPicker;
using miopen::ai::lgbm::pcfg::KeepAboveDefaultMargin;
using miopen::ai::lgbm::pcfg::kNumBaseProbFeatures;
using miopen::ai::lgbm::pcfg::LgbmPcfgMetadata;
using miopen::ai::lgbm::pcfg::PickConfig;
using miopen::ai::lgbm::pcfg::RankBucketForTest;
using miopen::ai::lgbm::pcfg::RankedConfigs;
using miopen::ai::lgbm::pcfg::ScorePickForTest;

class CPU_LgbmPcfgPicker_NONE : public ::testing::TestWithParam<int>
{
protected:
    const LgbmPcfgMetadata& meta = LgbmPcfgMetadata::Get();

    void SetUp() override
    {
        // This file only builds with MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK, so a missing
        // model asset is a packaging fault and must fail, not skip.
        ASSERT_TRUE(meta.IsReady())
            << "lgbm_pcfg.bin not found in " << miopen::GetSystemDbPath().string();
    }
};

// For every solver+bucket in the shipped catalog, scoring the bucket's
// candidates must return a ranking that:
//   - is non-empty,
//   - is a permutation of the bucket's candidate descriptors (every returned
//     entry is a real catalog desc; none invented, none dropped),
//   - is deterministic (same inputs -> same order on a second call).
// This exercises the metadata load, per-solver predict dispatch, feature-row
// assembly, and the stable argsort -- without any external reference.
TEST_P(CPU_LgbmPcfgPicker_NONE, RanksRealCatalogCandidatesDeterministically)
{
    int solvers_checked = 0;
    int buckets_checked = 0;

    for(const auto& solver : meta.SolverNames())
    {
        const auto* model = meta.Find(solver);
        ASSERT_NE(model, nullptr);
        ++solvers_checked;

        // A fixed, arbitrary problem+GPU prefix of the solver's exact length.
        // Values are irrelevant to the invariants under test (we assert
        // structure/determinism, not a specific pick), so any finite vector
        // works; use 1.0 to stay in-range for log-scaled columns.
        const std::vector<double> prefix(static_cast<std::size_t>(model->prob_feat_count), 1.0);

        for(const auto& bucket : model->buckets)
        {
            std::vector<std::string> descs;
            std::vector<std::vector<double>> args;
            std::unordered_set<std::string> desc_set;
            for(const auto& c : bucket.second)
            {
                // The loaded catalog encodes a missing arg as NaN; map it to a
                // finite 0.0 here so the scores (hence the sort order) stay
                // deterministic for this structural invariant.
                std::vector<double> a = c.args;
                for(auto& x : a)
                    if(std::isnan(x))
                        x = 0.0;
                desc_set.insert(c.desc);
                descs.push_back(c.desc);
                args.push_back(std::move(a));
            }
            if(descs.empty())
                continue;

            const auto ranked = ScorePickForTest(solver, prefix, descs, args);
            ASSERT_EQ(ranked.size(), descs.size())
                << solver << " bucket " << bucket.first << ": ranking size mismatch";

            // Every ranked entry is a real catalog descriptor, and the ranking
            // is a permutation (no dupes) of the input set.
            std::unordered_set<std::string> seen;
            for(const auto& r : ranked)
            {
                EXPECT_TRUE(desc_set.count(r) == 1) << solver << " bucket " << bucket.first
                                                    << ": ranked non-catalog desc \"" << r << "\"";
                EXPECT_TRUE(seen.insert(r).second) << solver << " bucket " << bucket.first
                                                   << ": duplicate ranked desc \"" << r << "\"";
            }

            // Deterministic: a second identical call yields the same order.
            const auto ranked2 = ScorePickForTest(solver, prefix, descs, args);
            EXPECT_EQ(ranked, ranked2)
                << solver << " bucket " << bucket.first << ": ranking not deterministic";

            ++buckets_checked;
        }
    }

    ASSERT_GT(solvers_checked, 0) << "no loaded pcfg solver model";
    ASSERT_GT(buckets_checked, 0) << "no non-empty buckets scored";
}

// PickConfig memoizes each bucket's ranking (descriptors and scores) per feature prefix. For every
// solver (first non-empty bucket), take a base prefix and one variant per prefix element; rank them
// all through the memo first, so a key that dropped any input would serve one prefix's ranking for
// another, then check that each memoized ranking equals the one computed without the memo.
TEST_P(CPU_LgbmPcfgPicker_NONE, MemoizedRankingMatchesComputed)
{
    int buckets_checked = 0;
    for(const auto& solver : meta.SolverNames())
    {
        const auto* model = meta.Find(solver);
        ASSERT_NE(model, nullptr);
        const auto bucket = std::find_if(model->buckets.begin(),
                                         model->buckets.end(),
                                         [](const auto& b) { return !b.second.empty(); });
        if(bucket == model->buckets.end())
            continue;

        const auto n = static_cast<std::size_t>(model->prob_feat_count);
        std::vector<std::vector<double>> prefixes{std::vector<double>(n, 1.0)};
        for(std::size_t i = 0; i < n; ++i)
        {
            auto p = prefixes.front();
            p[i]   = 3.0;
            prefixes.push_back(std::move(p));
        }

        for(const auto& p : prefixes)
            ASSERT_FALSE(RankBucketForTest(solver, bucket->first, p, true).descs.empty())
                << solver << " bucket " << bucket->first;
        for(std::size_t i = 0; i < prefixes.size(); ++i)
        {
            const auto memoized = RankBucketForTest(solver, bucket->first, prefixes[i], true);
            const auto computed = RankBucketForTest(solver, bucket->first, prefixes[i], false);
            EXPECT_EQ(memoized.descs, computed.descs)
                << solver << " bucket " << bucket->first << " prefix variant " << i;
            EXPECT_EQ(memoized.scores, computed.scores)
                << solver << " bucket " << bucket->first << " prefix variant " << i;
        }
        ++buckets_checked;
    }
    ASSERT_GT(buckets_checked, 0) << "no non-empty buckets scored";
}

// A gfx_code solver encodes the live gfx_id as its index in the model's shipped
// vocab. Every arch the catalog has buckets for must be in that vocab; a missing
// one would silently be scored as the unknown-arch (-1) category.
TEST_P(CPU_LgbmPcfgPicker_NONE, GfxVocabCoversEveryBucketArch)
{
    int gfx_solvers = 0;
    for(const auto& solver : meta.SolverNames())
    {
        const auto* model = meta.Find(solver);
        ASSERT_NE(model, nullptr);
        if(!model->has_gfx_code)
        {
            EXPECT_TRUE(model->gfx_vocab.empty()) << solver << ": vocab without gfx_code";
            continue;
        }
        ++gfx_solvers;
        const std::unordered_set<std::string> vocab(model->gfx_vocab.begin(),
                                                    model->gfx_vocab.end());
        EXPECT_EQ(vocab.size(), model->gfx_vocab.size()) << solver << ": duplicate gfx_id";
        for(const auto& bucket : model->buckets)
        {
            const auto gfx_id = bucket.first.substr(0, bucket.first.find('|'));
            EXPECT_TRUE(vocab.count(gfx_id) == 1)
                << solver << ": bucket arch " << gfx_id << " missing from gfx_vocab";
        }
    }
    ASSERT_GT(gfx_solvers, 0) << "no gfx_code solver in the bundle";
}

// gfx1250 parts report their device name as "gfx1250-strict". The bucket keys and the
// gfx_code vocab only have the base name, so a gfx1250-strict problem must land in the same
// bucket, get the same gfx_code and therefore the same ranking as on gfx1250; an arch outside
// the catalog must still find no bucket. The solver is one whose model has a gfx_code feature
// and a gfx1250 bucket, so BucketKey and GfxCode are both exercised.
TEST_P(CPU_LgbmPcfgPicker_NONE, StrictArchSharesBaseArchBucketAndPick)
{
    using miopen::conv::Direction;
    const std::string solver = "ConvHipImplicitGemmGroupFwdXdlops";
    const auto* model        = meta.Find(solver);
    ASSERT_NE(model, nullptr);
    ASSERT_TRUE(model->forest);
    ASSERT_TRUE(model->has_gfx_code) << solver << " is expected to ship a gfx_code feature";

    // Same key for every direction and dtype the key encodes.
    for(const auto dir : {Direction::Forward, Direction::BackwardData, Direction::BackwardWeights})
    {
        for(const auto dt : {miopenHalf, miopenBFloat16, miopenFloat, miopenInt8})
        {
            const auto base = BucketKey("gfx1250", dir, dt);
            EXPECT_TRUE(base.starts_with("gfx1250|")) << base;
            EXPECT_EQ(BucketKey("gfx1250-strict", dir, dt), base);
            EXPECT_EQ(BucketKey("gfx942-strict", dir, dt), BucketKey("gfx942", dir, dt));
            EXPECT_EQ(BucketKey("gfx9999-strict", dir, dt), BucketKey("gfx9999", dir, dt));
        }
    }
    EXPECT_EQ(BucketKey("gfx1250-strict", Direction::Forward, miopenHalf), "gfx1250|1|fp16");

    // The forward bucket for gfx1250 exists, and is found through the strict name.
    const std::string base_key   = BucketKey("gfx1250", Direction::Forward, miopenHalf);
    const std::string strict_key = BucketKey("gfx1250-strict", Direction::Forward, miopenHalf);
    const auto bit               = model->buckets.find(strict_key);
    ASSERT_NE(bit, model->buckets.end()) << solver << " has no bucket " << strict_key;
    ASSERT_EQ(model->buckets.find(base_key), bit);
    ASSERT_FALSE(bit->second.empty());

    // Unknown arch: no bucket and the missing gfx_code, with or without the suffix.
    for(const char* unknown : {"gfx9999", "gfx9999-strict"})
    {
        EXPECT_EQ(model->buckets.find(BucketKey(unknown, Direction::Forward, miopenHalf)),
                  model->buckets.end());
        EXPECT_EQ(GfxCode(*model, unknown), -1);
    }

    // gfx_code of the strict name is the base name's index in the model's vocab.
    const int code = GfxCode(*model, "gfx1250");
    ASSERT_GE(code, 0);
    EXPECT_EQ(model->gfx_vocab[static_cast<std::size_t>(code)], "gfx1250");
    EXPECT_EQ(GfxCode(*model, "gfx1250-strict"), code);
    const int other_code = GfxCode(*model, "gfx942");
    EXPECT_NE(other_code, code);

    // Rank the bucket's candidates the way PickConfig does: prefix + gfx_code, then
    // ScorePickForTest. Strict and base must agree, and be a full ranking.
    std::vector<std::string> descs;
    std::vector<std::vector<double>> args;
    for(const auto& c : bit->second)
    {
        std::vector<double> a = c.args;
        for(auto& x : a)
            if(std::isnan(x))
                x = 0.0;
        descs.push_back(c.desc);
        args.push_back(std::move(a));
    }
    const auto rank = [&](double fill, int gfx_code) {
        std::vector<double> prefix(static_cast<std::size_t>(model->prob_feat_count), fill);
        prefix.back() = static_cast<double>(gfx_code);
        return ScorePickForTest(solver, prefix, descs, args);
    };
    bool gfx_code_matters = false;
    for(const double fill : {1.0, 4.0, 8.0})
    {
        const auto ranked_base = rank(fill, GfxCode(*model, "gfx1250"));
        ASSERT_EQ(ranked_base.size(), descs.size());
        EXPECT_EQ(rank(fill, GfxCode(*model, "gfx1250-strict")), ranked_base);
        // Control: another gfx_code (or the missing category) must be able to change the ranking,
        // or the comparison above would pass whatever GfxCode returned.
        gfx_code_matters = gfx_code_matters || rank(fill, other_code) != ranked_base ||
                           rank(fill, -1) != ranked_base;
    }
    EXPECT_TRUE(gfx_code_matters) << "gfx_code has no effect on any ranking; test is vacuous";
}

// The same check through the production entry point. The test above calls BucketKey and
// GfxCode directly, so it passes even if PickConfig bypasses them for the raw device name.
// A mock handle reports the device name, everything else comes from the real device.
// The problems are fp16 only. The gfx1100 ranking check below needs a gfx1100 bucket, and the
// shipped model has none for fp32.
class GPU_LgbmPcfgPickerStrictArch_FP16 : public CPU_LgbmPcfgPicker_NONE
{
protected:
    static std::unique_ptr<MockHandle> MakeHandle(std::string_view name)
    {
        // gfx1250 is a 32 CU, wave32 part in gtest_common.cpp; every name gets the same values.
        return std::make_unique<MockHandle>(DevDescription{name, 32, 32}, false);
    }

    static miopen::conv::ProblemDescription
    MakeProblem(miopenDataType_t dtype, int n, int c, int k, int hw, int fil, int groups)
    {
        const miopen::TensorDescriptor x(dtype, {n, c, hw, hw});
        const miopen::TensorDescriptor w(dtype, {k, c / groups, fil, fil});
        const miopen::TensorDescriptor y(dtype, {n, k, hw, hw}); // same-size output
        const int pad = fil / 2;
        const miopen::ConvolutionDescriptor conv(
            2, miopenConvolution, miopenPaddingDefault, {pad, pad}, {1, 1}, {1, 1}, {0, 0}, groups);
        return miopen::conv::ProblemDescription(x, w, y, conv, miopen::conv::Direction::Forward);
    }
};

TEST_P(GPU_LgbmPcfgPickerStrictArch_FP16, PickConfigMatchesBaseArch)
{
    std::unique_ptr<MockHandle> base, strict, unseen, unseen_strict, gfx950, gfx950_strict, gfx1100,
        gfx1100_strict;
    try
    {
        base           = MakeHandle("gfx1250");
        strict         = MakeHandle("gfx1250-strict");
        unseen         = MakeHandle("gfx9999");
        unseen_strict  = MakeHandle("gfx9999-strict");
        gfx950         = MakeHandle("gfx950");
        gfx950_strict  = MakeHandle("gfx950-strict");
        gfx1100        = MakeHandle("gfx1100");
        gfx1100_strict = MakeHandle("gfx1100-strict");
    }
    catch(const std::exception& e)
    {
        GTEST_SKIP() << "no HIP device for the mock handle: " << e.what();
    }
    ASSERT_EQ(base->GetDeviceName(), "gfx1250");
    ASSERT_EQ(strict->GetDeviceName(), "gfx1250-strict");

    const auto default_desc = [] { return std::string{}; };

    // ConvHipImplicitGemmGroupFwdXdlops has a gfx_code feature and a gfx1250|1|fp16 bucket, but
    // the two-tower model covers it on gfx1250 (TwoTowerCoversSolver), so PickConfig defers to it
    // and returns nothing, on the base name and on the strict name alike. The bucket exists, so
    // an empty result comes from the deferral and not from a missing bucket. Every other solver
    // with a gfx_code feature and a gfx1250 bucket is covered too, so the ranking path is checked
    // below, on gfx1100, which the two-tower model does not cover.
    const std::string solver = "ConvHipImplicitGemmGroupFwdXdlops";
    const auto* model        = meta.Find(solver);
    ASSERT_NE(model, nullptr);
    ASSERT_TRUE(model->has_gfx_code);
    ASSERT_NE(model->buckets.find("gfx1250|1|fp16"), model->buckets.end());
    const auto strict_key =
        BucketKey("gfx1250-strict", miopen::conv::Direction::Forward, miopenHalf);
    ASSERT_NE(model->buckets.find(strict_key), model->buckets.end());

    // n, c, k, hw, fil, groups
    const std::vector<std::array<int, 6>> shapes = {{16, 64, 64, 56, 3, 2},
                                                    {32, 256, 128, 14, 1, 4},
                                                    {2, 64, 64, 28, 3, 4},
                                                    {8, 128, 256, 7, 3, 8}};
    for(const auto& s : shapes)
    {
        const auto problem = MakeProblem(miopenHalf, s[0], s[1], s[2], s[3], s[4], s[5]);
        EXPECT_TRUE(PickConfig(solver, problem, *base, default_desc).empty())
            << "two-tower must take precedence on gfx1250";
        EXPECT_TRUE(PickConfig(solver, problem, *strict, default_desc).empty())
            << "gfx1250-strict must defer like gfx1250";

        // No bucket for an unknown arch, with or without the suffix: abstain.
        EXPECT_TRUE(PickConfig(solver, problem, *unseen, default_desc).empty());
        EXPECT_TRUE(PickConfig(solver, problem, *unseen_strict, default_desc).empty());

        const auto picked = PickConfig(solver, problem, *gfx1100, default_desc);
        ASSERT_FALSE(picked.empty()) << "gfx1100 bucket must be ranked";
        EXPECT_EQ(PickConfig(solver, problem, *gfx1100_strict, default_desc), picked);

        // ConvHipConv has gfx950 buckets but is held out of the picker on every device name, base
        // and strict.
        for(const auto* handle : {gfx950.get(), gfx950_strict.get(), base.get(), strict.get()})
            EXPECT_TRUE(PickConfig("ConvHipConv", problem, *handle, default_desc).empty());
    }
}

using CPU_LgbmPcfgForest_NONE = ::testing::TestWithParam<int>;

// Golden-vector parity for the per-solver pcfg models: the forest walker must
// reproduce LightGBM's raw score for every committed (features -> expected)
// vector, across all 11 solver models. The fixture includes random+NaN rows so
// the numeric missing_type paths are exercised. Ground truth is produced by the
// LightGBM Python API from the exact models shipped in the tree.
TEST_P(CPU_LgbmPcfgForest_NONE, MatchesGoldenVectors)
{
    const auto& meta = LgbmPcfgMetadata::Get();
    // This file only builds with MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK, so a missing model or
    // fixture is a packaging fault and must fail, not skip.
    ASSERT_TRUE(meta.IsReady()) << "lgbm_pcfg.bin not found in "
                                << miopen::GetSystemDbPath().string();

    const auto gpath = miopen::GetSystemDbPath() / "lgbm_pcfg_golden.json";
    ASSERT_TRUE(miopen::fs::exists(gpath)) << "golden fixture lgbm_pcfg_golden.json not found in "
                                           << miopen::GetSystemDbPath().string();
    nlohmann::json golden;
    std::ifstream(gpath.string()) >> golden;

    const auto& solvers = golden.at("solvers");
    ASSERT_GT(solvers.size(), 0u);

    int solvers_checked = 0;
    double max_abs_err  = 0.0;
    for(auto sit = solvers.begin(); sit != solvers.end(); ++sit)
    {
        const std::string solver = sit.key();
        const auto* model        = meta.Find(solver);
        if(model == nullptr || !model->forest)
            continue; // model not loaded in this build
        const LgbmForest& forest = *model->forest;
        ASSERT_TRUE(forest.IsReady()) << "forest not ready for " << solver;
        ++solvers_checked;

        const auto& block     = sit.value();
        const auto feat_count = block.at("feature_count").get<std::size_t>();
        const auto& rows      = block.at("rows");
        const auto& expected  = block.at("expected");
        ASSERT_EQ(rows.size(), expected.size());

        for(std::size_t r = 0; r < rows.size(); ++r)
        {
            const auto& jrow = rows[r];
            ASSERT_EQ(jrow.size(), feat_count) << solver << " row " << r << " wrong width";
            std::vector<LgbmEntry> row(feat_count);
            for(std::size_t i = 0; i < feat_count; ++i)
            {
                if(jrow[i].is_null())
                    row[i].missing = -1;
                else
                {
                    row[i].missing = 0;
                    row[i].fvalue  = jrow[i].get<double>();
                }
            }
            const double got = forest.Score(row.data(), row.size());
            const double exp = expected[r].get<double>();
            max_abs_err      = std::max(max_abs_err, std::abs(got - exp));
            EXPECT_NEAR(got, exp, 1e-6) << solver << " row " << r << " score mismatch";
        }
    }
    ASSERT_GT(solvers_checked, 0) << "no pcfg model asset was found to check";
    MIOPEN_LOG_I2("lgbm_pcfg golden parity: " << solvers_checked << " solvers, max abs err "
                                              << max_abs_err);
}

// Hand-built solver sections for the metadata parser. They go through
// ParseSolverSectionForTest, the same code Find() runs on a bundle section, so a
// malformed or oversized field must make the parse fail (the picker abstains for
// that solver) instead of allocating what the field claims.
class SectionBytes
{
public:
    SectionBytes& U8(unsigned v)
    {
        bytes.push_back(static_cast<char>(v));
        return *this;
    }
    SectionBytes& U16(unsigned v) { return Le(v, 2); }
    SectionBytes& U32(std::uint32_t v) { return Le(v, 4); }
    SectionBytes& I32(std::int32_t v) { return Le(static_cast<std::uint32_t>(v), 4); }
    SectionBytes& Varint(std::uint64_t v)
    {
        for(; v >= 0x80; v >>= 7)
            U8(static_cast<unsigned>(v & 0x7F) | 0x80);
        return U8(static_cast<unsigned>(v));
    }
    SectionBytes& Repeat(char c, std::size_t n)
    {
        bytes.append(n, c);
        return *this;
    }
    SectionBytes& Chars(const std::string& s)
    {
        bytes += s;
        return *this;
    }

    std::string bytes;

private:
    SectionBytes& Le(std::uint64_t v, unsigned n)
    {
        for(unsigned i = 0; i < n; ++i, v >>= 8)
            U8(static_cast<unsigned>(v & 0xFF));
        return *this;
    }
};

// Section header (no gfx_code) followed by the smallest valid FOREST block: one
// tree with no internal nodes and a single leaf.
SectionBytes SectionPrefix(int arg_count, int feat_count)
{
    SectionBytes s;
    s.I32(feat_count).I32(kNumBaseProbFeatures).I32(arg_count).U8(0);
    s.U32(1).U32(0).U8(1).U8(4);   // 1 tree, 0 thresholds, child width 1, f32 leaves
    s.U16(0);                      // 0 internal nodes
    s.Chars(std::string(4, '\0')); // the one leaf value
    s.U16(0).U16(0);               // no categorical bitset / offsets
    return s;
}

bool Parse(const SectionBytes& s, miopen::ai::lgbm::pcfg::SolverModel& model)
{
    return miopen::ai::lgbm::pcfg::ParseSolverSectionForTest(s.bytes.data(), s.bytes.size(), model);
}

// Catalog with no templates, no candidates and no buckets.
void EmptyCatalog(SectionBytes& s) { s.Varint(0).Varint(0).Varint(0).U8(1); }

using CPU_LgbmPcfgMetadata_NONE = ::testing::TestWithParam<int>;

// A well-formed 2-arg section: four candidates "a0".."a3" (descriptor template
// "a<slot>", the slot taken from arg column 1), and one bucket "k" listing them
// in reverse. Proves the hand-built layout is one the parser accepts, so the
// rejections below are due to the bound and not to a malformed fixture.
TEST_P(CPU_LgbmPcfgMetadata_NONE, ParsesWellFormedSection)
{
    auto s = SectionPrefix(2, kNumBaseProbFeatures + 2);
    s.Varint(4).Varint(1);                                    // 4 candidates, 1 template
    s.Varint(0).Varint(2).Chars("a\x01");                     // template: no shared prefix, 2 bytes
    s.Varint(4);                                              // candidates using that template
    s.Varint(4).U8(0).Varint(2).Varint(2).Varint(2).U8(0xE4); // col 1: 0,1,2,3
    s.Varint(1).Varint(14);                                   // col 2: constant 7
    s.U8(1);                                                  // slot 0 reads arg column 1
    s.Varint(1);                                              // 1 bucket
    s.Varint(0).Varint(1).Chars("k");                         // its key
    s.U8(2);                                                  // bucket index width
    s.Varint(4).U8(0x1B);                                     // candidates 3,2,1,0

    miopen::ai::lgbm::pcfg::SolverModel model;
    ASSERT_TRUE(Parse(s, model));
    ASSERT_EQ(model.buckets.size(), 1u);
    const auto& cands = model.buckets.at("k");
    ASSERT_EQ(cands.size(), 4u);
    for(std::size_t i = 0; i < cands.size(); ++i)
    {
        const int v = 3 - static_cast<int>(i);
        EXPECT_EQ(cands[i].desc, "a" + std::to_string(v));
        ASSERT_EQ(cands[i].args.size(), 2u);
        EXPECT_EQ(cands[i].args[0], v);
        EXPECT_EQ(cands[i].args[1], 7.0);
    }
}

// Every section of the shipped bundle must still parse, with the schema the
// header check enforces.
TEST_P(CPU_LgbmPcfgPicker_NONE, ShippedSectionsParse)
{
    const auto names = meta.SolverNames();
    ASSERT_FALSE(names.empty());
    for(const auto& name : names)
    {
        const auto* model = meta.Find(name);
        ASSERT_NE(model, nullptr) << name << " section failed to parse";
        EXPECT_EQ(model->prob_feat_count, kNumBaseProbFeatures + (model->has_gfx_code ? 1 : 0))
            << name;
        EXPECT_EQ(model->feat_count, model->prob_feat_count + model->arg_count) << name;
        EXPECT_FALSE(model->buckets.empty()) << name;
    }
}

// A section whose arg_count the format cannot express is rejected from the
// header, before any column is allocated. 4096 is the case from review: 65,536
// candidates and 4,096 constant arg columns take 8 KiB of input but would expand
// to 2 GiB of columns and another 2 GiB of candidate args.
TEST_P(CPU_LgbmPcfgMetadata_NONE, RejectsOversizedArgCount)
{
    constexpr int kArgs = 4096;
    auto s              = SectionPrefix(kArgs, kNumBaseProbFeatures + kArgs);
    s.Varint(65536).Varint(1).Varint(0).Varint(1).Chars("x").Varint(65536);
    for(int i = 0; i < kArgs; ++i)
        s.Varint(1).Varint(0); // constant-zero column
    s.Varint(0).U8(1);         // no buckets
    ASSERT_LT(s.bytes.size(), 16u * 1024);

    miopen::ai::lgbm::pcfg::SolverModel model;
    EXPECT_FALSE(Parse(s, model));
}

TEST_P(CPU_LgbmPcfgMetadata_NONE, RejectsInconsistentHeader)
{
    miopen::ai::lgbm::pcfg::SolverModel model;

    // arg_count 2^31-1 (feat_count wraps to match), with an otherwise empty catalog.
    auto huge = SectionPrefix(INT32_MAX, static_cast<int>(INT32_MIN + kNumBaseProbFeatures - 1));
    EmptyCatalog(huge);
    EXPECT_FALSE(Parse(huge, model));

    auto negative = SectionPrefix(-1, kNumBaseProbFeatures - 1);
    EmptyCatalog(negative);
    EXPECT_FALSE(Parse(negative, model));

    // feat_count disagrees with prob_feat_count + arg_count.
    auto mismatch = SectionPrefix(2, kNumBaseProbFeatures + 3);
    EmptyCatalog(mismatch);
    EXPECT_FALSE(Parse(mismatch, model));
}

// The largest arg_count the format allows (255) still must not decode past the
// section's memory budget: 65,536 candidates by 255 constant columns is 133 MB of
// int64 columns plus 133 MB of double args, from 510 bytes of columns.
TEST_P(CPU_LgbmPcfgMetadata_NONE, RejectsColumnsOverDecodedBudget)
{
    constexpr int kArgs = 255;
    auto s              = SectionPrefix(kArgs, kNumBaseProbFeatures + kArgs);
    s.Varint(65536).Varint(1).Varint(0).Varint(1).Chars("x").Varint(65536);
    for(int i = 0; i < kArgs; ++i)
        s.Varint(1).Varint(0);
    s.Varint(0).U8(1);

    miopen::ai::lgbm::pcfg::SolverModel model;
    EXPECT_FALSE(Parse(s, model));
}

// A string stored as "share the previous string's whole prefix, add nothing"
// costs two bytes however long the prefix is. 2,000 templates of 100,000 bytes
// are 200 MB decoded from about 104 KB of input.
TEST_P(CPU_LgbmPcfgMetadata_NONE, RejectsSharedPrefixStringsOverDecodedBudget)
{
    constexpr std::size_t kLen       = 100000;
    constexpr std::uint64_t kStrings = 2000;
    auto s                           = SectionPrefix(0, kNumBaseProbFeatures);
    s.Varint(kStrings).Varint(kStrings);
    s.Varint(0).Varint(kLen).Repeat('a', kLen);
    for(std::uint64_t i = 1; i < kStrings; ++i)
        s.Varint(kLen).Varint(0);
    for(std::uint64_t i = 0; i < kStrings; ++i)
        s.Varint(1); // one candidate per template
    s.Varint(0).U8(1);

    miopen::ai::lgbm::pcfg::SolverModel model;
    EXPECT_FALSE(Parse(s, model));
}

// 200 bucket entries that all copy one 1 MiB descriptor are 200 MB, from a
// 25-byte index.
TEST_P(CPU_LgbmPcfgMetadata_NONE, RejectsBucketEntriesOverDecodedBudget)
{
    constexpr std::size_t kLen = 1u << 20;
    auto s                     = SectionPrefix(0, kNumBaseProbFeatures);
    s.Varint(1).Varint(1).Varint(0).Varint(kLen).Repeat('a', kLen).Varint(1);
    s.Varint(1).Varint(0).Varint(1).Chars("k"); // one bucket "k"
    s.U8(1).Varint(200).Repeat('\0', 25);       // 200 one-bit indices, all 0

    miopen::ai::lgbm::pcfg::SolverModel model;
    EXPECT_FALSE(Parse(s, model));
}

using CPU_LgbmPcfgHoldOut_NONE = ::testing::TestWithParam<int>;

// Pins which (solver, arch, direction) combinations the picker holds out, whether or not
// lgbm_pcfg.bin has buckets for them. ConvHipConv is held out everywhere.
TEST_P(CPU_LgbmPcfgHoldOut_NONE, HeldOutOfPicker)
{
    using miopen::conv::Direction;
    const std::string hipconv = "ConvHipConv";

    for(const auto dir : {Direction::Forward, Direction::BackwardData, Direction::BackwardWeights})
    {
        EXPECT_TRUE(HeldOutOfPicker(hipconv, "gfx950", dir));
        EXPECT_TRUE(HeldOutOfPicker(hipconv, "gfx1250", dir));
        EXPECT_TRUE(HeldOutOfPicker(hipconv, "gfx942", dir));
        EXPECT_FALSE(HeldOutOfPicker("ConvHipImplicitGemmV4R1Fwd", "gfx950", dir));
        EXPECT_FALSE(HeldOutOfPicker("ConvHipImplicitGemmV4R1Fwd", "gfx1250", dir));
    }
}

using CPU_LgbmPcfgDefaultMargin_NONE = ::testing::TestWithParam<int>;

// Pins which (solver, arch, direction) combinations only use a pick that beats the default
// config by a score margin: ConvHipConv on gfx950 backward weights.
TEST_P(CPU_LgbmPcfgDefaultMargin_NONE, DefaultMargin)
{
    using miopen::conv::Direction;
    const std::string hipconv = "ConvHipConv";

    const auto margin = DefaultMargin(hipconv, "gfx950", Direction::BackwardWeights);
    ASSERT_TRUE(margin.has_value());
    EXPECT_GT(*margin, 0.0);
    EXPECT_FALSE(DefaultMargin(hipconv, "gfx950", Direction::Forward).has_value());
    EXPECT_FALSE(DefaultMargin(hipconv, "gfx950", Direction::BackwardData).has_value());
    EXPECT_FALSE(DefaultMargin(hipconv, "gfx1250", Direction::BackwardWeights).has_value());
    EXPECT_FALSE(DefaultMargin(hipconv, "gfx942", Direction::BackwardWeights).has_value());
    EXPECT_FALSE(DefaultMargin("ConvHipImplicitGemmV4R1Fwd", "gfx950", Direction::BackwardWeights)
                     .has_value());
}

// Only candidates scoring above the default's score plus the margin are kept, in ranked order.
TEST_P(CPU_LgbmPcfgDefaultMargin_NONE, KeepAboveDefaultMargin)
{
    const RankedConfigs ranked{{"a", "b", "def", "c"}, {3.0, 2.0, 1.0, -1.0}};

    EXPECT_EQ(KeepAboveDefaultMargin(ranked, "def", 0.5), (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(KeepAboveDefaultMargin(ranked, "def", 1.0), (std::vector<std::string>{"a"}));
    // The bar is exclusive: a score equal to default + margin is not kept.
    EXPECT_EQ(KeepAboveDefaultMargin(ranked, "def", 2.0), std::vector<std::string>{});
    EXPECT_EQ(KeepAboveDefaultMargin(ranked, "def", 9.0), std::vector<std::string>{});
    // A default that is not among the candidates abstains.
    EXPECT_EQ(KeepAboveDefaultMargin(ranked, "missing", 0.5), std::vector<std::string>{});
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_LgbmPcfgPicker_NONE, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Standard, GPU_LgbmPcfgPickerStrictArch_FP16, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Quick, CPU_LgbmPcfgForest_NONE, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Quick, CPU_LgbmPcfgMetadata_NONE, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Quick, CPU_LgbmPcfgHoldOut_NONE, ::testing::Values(0));
INSTANTIATE_TEST_SUITE_P(Quick, CPU_LgbmPcfgDefaultMargin_NONE, ::testing::Values(0));

} // namespace

#endif // MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK
