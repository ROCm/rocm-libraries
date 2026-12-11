// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/BatchnormAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/BatchnormAotTestCatalog.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950BatchnormBwdTestVectors.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950BatchnormFwdTrainTestVectors.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950BatchnormInferTestVectors.hpp"

/**
 * @file TestGfx950BatchnormAotGeometry.cpp
 * @brief The launch plans of hipkernel:Gfx950BatchnormInferAot, hipkernel:Gfx950BatchnormFwdTrainAot
 *        and hipkernel:Gfx950BatchnormBwdAot against the rocKE adapter's own
 *        (rocke/library/builders/common/batchnorm.py, batchnorm_aot_plan): every shipped catalog
 *        instance on every golden problem, plan for plan by digest (and one of each kind in
 *        full), the static default order's scores bit for bit, the contract's refusals by reason, each primary's helper kernels and the kernel
 *        argument order of each kernel kind. The vectors are Gfx950Batchnorm*TestVectors.hpp,
 *        written by IngestorGenerator's make_bn_aot_test_vectors.py. Host-only.
 */
namespace
{

namespace bn = hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot;
namespace support = hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot_test;
namespace infer_vectors
    = hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_infer_test_vectors;
namespace fwd_train_vectors
    = hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_fwd_train_test_vectors;
namespace bwd_vectors
    = hip_kernel_provider::kernel_ingestor_engine::gfx950_batchnorm_bwd_test_vectors;

constexpr std::array<std::string_view, 3> DTYPES{"fp16", "bf16", "fp32"};

template <typename Vectors>
void expectEveryInstanceParses(bn::Op op)
{
    size_t total = 0;
    for(const auto dtype : DTYPES)
    {
        for(const auto& entry : support::catalog(Vectors::catalogInstances(), dtype))
        {
            ASSERT_TRUE(entry.instance) << entry.label;
            EXPECT_EQ(bn::instanceError(*entry.instance, op, bn::GFX950), "") << entry.label;
            EXPECT_EQ(std::string(bn::nameOf(bn::DTYPE_NAMES, entry.instance->dtype)), dtype);
            ++total;
        }
    }
    EXPECT_EQ(total, Vectors::catalogInstances().size());
}

/// Every served row: the same instances serve, their plans fold to the adapter's digest, and
/// the contract's refusal reason is the adapter's. Returns how many plans were compared.
template <typename Vectors>
size_t expectPlansMatchTheAdapter(bn::Op op)
{
    std::map<std::string, std::vector<support::Entry>> catalogs;
    std::map<std::string, bn::LabelOf> labels;
    for(const auto dtype : DTYPES)
    {
        catalogs[std::string(dtype)] = support::catalog(Vectors::catalogInstances(), dtype);
        labels[std::string(dtype)] = support::labelsOf(catalogs[std::string(dtype)]);
    }
    const auto capacity = support::fixedCapacity(Vectors::RO_CAPACITY);
    size_t compared = 0;
    for(const auto& row : Vectors::servedMatrix())
    {
        const auto problem = support::toProblem(row.problem);
        const std::string dtype(bn::nameOf(bn::DTYPE_NAMES, problem.dtype));
        const auto& entries = catalogs[dtype];
        EXPECT_EQ(bn::problemRefusal(problem), row.refusal) << support::describe(problem);
        EXPECT_EQ(std::string_view(row.served).size(), entries.size());
        if(std::string_view(row.served).size() != entries.size())
        {
            continue;
        }
        std::vector<uint64_t> digests;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            const auto& entry = entries[i];
            const auto result = bn::instancePlan(
                *entry.instance, op, problem, bn::GFX950, labels[dtype], capacity);
            EXPECT_EQ(result.plan.has_value(), row.served[i] == '1')
                << entry.label << " on " << support::describe(problem) << ": " << result.why;
            if(result.plan)
            {
                digests.push_back(bn::planDigest(*result.plan));
                ++compared;
            }
        }
        EXPECT_EQ(support::foldDigests(digests), row.digest) << support::describe(problem);
        // The static default order: the scores are the adapter's bit for bit, so is the best.
        const auto scores = support::orderScores(entries, op, problem, labels[dtype], capacity);
        std::vector<uint64_t> bits;
        int64_t best = -1;
        for(size_t i = 0; i < scores.size(); ++i)
        {
            if(!scores[i])
            {
                continue;
            }
            bits.push_back(support::doubleBits(*scores[i]));
            if(best < 0 || *scores[i] > *scores[static_cast<size_t>(best)])
            {
                best = static_cast<int64_t>(i);
            }
        }
        EXPECT_EQ(support::foldDigests(bits), row.scoreDigest) << support::describe(problem);
        EXPECT_EQ(best, row.best) << support::describe(problem);
    }
    return compared;
}

template <typename Vectors>
void expectFullPlansMatchTheAdapter(bn::Op op)
{
    ASSERT_FALSE(Vectors::fullPlans().empty());
    for(const auto& full : Vectors::fullPlans())
    {
        const auto& row = Vectors::servedMatrix()[full.row];
        const auto problem = support::toProblem(row.problem);
        const auto entries = support::catalog(Vectors::catalogInstances(),
                                              bn::nameOf(bn::DTYPE_NAMES, problem.dtype));
        const auto& entry = entries[full.instance];
        SCOPED_TRACE(entry.label + " on " + support::describe(problem));
        const auto result = bn::instancePlan(*entry.instance,
                                             op,
                                             problem,
                                             bn::GFX950,
                                             support::labelsOf(entries),
                                             support::fixedCapacity(Vectors::RO_CAPACITY));
        ASSERT_TRUE(result.plan) << result.why;
        const auto words = bn::serializePlan(*result.plan);
        ASSERT_EQ(words.size(), full.serialized.size());
        for(size_t i = 0; i < words.size(); ++i)
        {
            EXPECT_EQ(static_cast<int64_t>(words[i]), full.serialized[i]) << "word " << i;
        }
    }
}

template <typename Vectors>
void expectHelpersMatchTheAdapter(bn::Op op)
{
    // Every primary with helpers is listed, with its helper labels in launch order.
    std::map<std::pair<std::string, size_t>, std::string> expected;
    for(const auto& row : Vectors::helperRows())
    {
        expected[{row.dtype, row.instance}] = row.helpers;
    }
    size_t primariesWithHelpers = 0;
    for(const auto dtype : DTYPES)
    {
        const auto entries = support::catalog(Vectors::catalogInstances(), dtype);
        const auto labelOf = support::labelsOf(entries);
        for(size_t i = 0; i < entries.size(); ++i)
        {
            const auto& entry = entries[i];
            if(entry.instance->helper != 0)
            {
                continue;
            }
            std::string joined;
            for(const auto& helper : bn::helperInstances(*entry.instance, op))
            {
                const auto label = labelOf(helper);
                ASSERT_TRUE(label) << entry.label << ": helper not in the pack";
                joined += (joined.empty() ? "" : ";") + *label;
            }
            const auto it = expected.find({std::string(dtype), i});
            EXPECT_EQ(joined, it == expected.end() ? std::string() : it->second) << entry.label;
            primariesWithHelpers += joined.empty() ? 0U : 1U;
        }
    }
    EXPECT_EQ(primariesWithHelpers, Vectors::helperRows().size());
}

template <typename Vectors>
void expectArgOrderMatchesTheAdapter()
{
    for(const auto& row : Vectors::argOrderRows())
    {
        const auto family = bn::enumOf<bn::Family>(bn::FAMILY_NAMES, row.kernelFamily);
        const auto mode = bn::enumOf<bn::Mode>(bn::MODE_NAMES, row.mode);
        const auto role = bn::enumOf<bn::Role>(bn::ROLE_NAMES, row.role);
        ASSERT_TRUE(family && mode && role)
            << row.kernelFamily << " " << row.mode << " " << row.role;
        std::string joined;
        for(const auto name : bn::argOrder(*family, *mode, *role))
        {
            joined += (joined.empty() ? "" : ";") + std::string(name);
        }
        EXPECT_EQ(joined, row.args) << row.kernelFamily << " " << row.mode << " " << row.role;
    }
}

/// The vectors of one engine, as the templates above read them.
struct InferVectors
{
    static constexpr int64_t RO_CAPACITY = infer_vectors::RO_CAPACITY;
    static const auto& catalogInstances()
    {
        return infer_vectors::catalogInstances();
    }
    static const auto& servedMatrix()
    {
        return infer_vectors::servedMatrix();
    }
    static const auto& fullPlans()
    {
        return infer_vectors::fullPlans();
    }
    static const auto& helperRows()
    {
        return infer_vectors::helperRows();
    }
    static const auto& argOrderRows()
    {
        return infer_vectors::argOrderRows();
    }
};

struct FwdTrainVectors
{
    static constexpr int64_t RO_CAPACITY = fwd_train_vectors::RO_CAPACITY;
    static const auto& catalogInstances()
    {
        return fwd_train_vectors::catalogInstances();
    }
    static const auto& servedMatrix()
    {
        return fwd_train_vectors::servedMatrix();
    }
    static const auto& fullPlans()
    {
        return fwd_train_vectors::fullPlans();
    }
    static const auto& helperRows()
    {
        return fwd_train_vectors::helperRows();
    }
    static const auto& argOrderRows()
    {
        return fwd_train_vectors::argOrderRows();
    }
};

struct BwdVectors
{
    static constexpr int64_t RO_CAPACITY = bwd_vectors::RO_CAPACITY;
    static const auto& catalogInstances()
    {
        return bwd_vectors::catalogInstances();
    }
    static const auto& servedMatrix()
    {
        return bwd_vectors::servedMatrix();
    }
    static const auto& fullPlans()
    {
        return bwd_vectors::fullPlans();
    }
    static const auto& helperRows()
    {
        return bwd_vectors::helperRows();
    }
    static const auto& argOrderRows()
    {
        return bwd_vectors::argOrderRows();
    }
};

TEST(TestGfx950BatchnormAotGeometry, EveryCatalogInstanceParses)
{
    expectEveryInstanceParses<InferVectors>(bn::Op::INFER);
    expectEveryInstanceParses<FwdTrainVectors>(bn::Op::FWD_TRAIN);
    expectEveryInstanceParses<BwdVectors>(bn::Op::BWD);
}

TEST(TestGfx950BatchnormAotGeometry, InferPlansMatchTheAdapter)
{
    EXPECT_GT(expectPlansMatchTheAdapter<InferVectors>(bn::Op::INFER), 0U);
    expectFullPlansMatchTheAdapter<InferVectors>(bn::Op::INFER);
}

TEST(TestGfx950BatchnormAotGeometry, FwdTrainPlansMatchTheAdapter)
{
    EXPECT_GT(expectPlansMatchTheAdapter<FwdTrainVectors>(bn::Op::FWD_TRAIN), 0U);
    expectFullPlansMatchTheAdapter<FwdTrainVectors>(bn::Op::FWD_TRAIN);
}

TEST(TestGfx950BatchnormAotGeometry, BwdPlansMatchTheAdapter)
{
    EXPECT_GT(expectPlansMatchTheAdapter<BwdVectors>(bn::Op::BWD), 0U);
    expectFullPlansMatchTheAdapter<BwdVectors>(bn::Op::BWD);
}

TEST(TestGfx950BatchnormAotGeometry, HelpersMatchTheAdapter)
{
    expectHelpersMatchTheAdapter<InferVectors>(bn::Op::INFER);
    expectHelpersMatchTheAdapter<FwdTrainVectors>(bn::Op::FWD_TRAIN);
    expectHelpersMatchTheAdapter<BwdVectors>(bn::Op::BWD);
}

TEST(TestGfx950BatchnormAotGeometry, ArgumentOrderMatchesTheAdapter)
{
    expectArgOrderMatchesTheAdapter<InferVectors>();
    expectArgOrderMatchesTheAdapter<FwdTrainVectors>();
    expectArgOrderMatchesTheAdapter<BwdVectors>();
}

} // namespace

TEST(TestGfx950BatchnormAotGeometry, AdjacentMemsetRegionsAreOneFill)
{
    // Layout of a read-once no-saved-statistics plan: the exchange regions are back to back.
    const std::vector<bn::Region> regions{{"sync_stats", 256, 1024},
                                          {"err_stats", 1280, 256},
                                          {"sync", 1536, 1024},
                                          {"err", 2560, 256},
                                          {"scratch", 4096, 512}};
    const auto one = bn::memsetSpans(regions, {"sync_stats", "err_stats", "sync", "err"});
    ASSERT_TRUE(one);
    ASSERT_EQ(one->size(), 1U);
    EXPECT_EQ((*one)[0].first, 256);
    EXPECT_EQ((*one)[0].second, 2560);
    // regions with a gap (or out of order) stay separate fills; an unknown region is refused
    const auto gap = bn::memsetSpans(regions, {"sync", "err", "scratch"});
    ASSERT_TRUE(gap);
    ASSERT_EQ(gap->size(), 2U);
    EXPECT_EQ((*gap)[0].first, 1536);
    EXPECT_EQ((*gap)[0].second, 1280);
    EXPECT_EQ((*gap)[1].first, 4096);
    EXPECT_EQ((*gap)[1].second, 512);
    EXPECT_FALSE(bn::memsetSpans(regions, {"nope"}));
    EXPECT_TRUE(bn::memsetSpans(regions, {})->empty());
}
