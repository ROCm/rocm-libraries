// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "Gfx942AttentionUnified3dTestGraphs.hpp"

/**
 * @file TestGfx942AttentionUnified3dAdmission.cpp
 * @brief The engine's graph match against rocKE's own strided decode admission.
 *
 * Gfx942AttentionUnified3dAdmissionTable.inc holds, per request, what
 * `dispatch.attention.strided_decode.make_candidate().admits(req)` answers at each
 * `kv_block_size` (16, 32, 64); gen_gfx942_attention_unified_3d_admission.py writes it and
 * documents the graph -> request mapping. The build generates it from the rocKE source tree
 * (kernel_ingestor_engine/CMakeLists.txt), so a change to rocKE's admission fails here.
 *
 * For each row this builds the hipDNN graph and asserts:
 *
 *     graph match accepts  <=>  (rocKE admits at SOME kv_block_size) AND not windowed
 *                               AND the catalog ships the (head size, GQA ratio) pair
 *
 * The catalog ships GQA ratios 1-8 and 16 at head sizes 64 and 128, and ratios 1, 2, 4, 8
 * and 16 at head size 256. THE DELIBERATE EXCEPTIONS are shapes rocKE admits that the
 * catalog does not ship, refused at graph match whatever rocKE says:
 *
 *  - the window: rocKE admits a bottom-right sliding window; no shipped variant carries a
 *    sliding_window, and the scorer's split rule holds only without one;
 *  - head size 192, at any GQA ratio;
 *  - GQA ratios 9 to 15, at any head size (the table samples ratio 9 for the range);
 *  - GQA ratios 3, 5, 6 and 7 at head size 256.
 *
 * Those rows are asserted refused. The test also asserts rocKE does admit some of each, so
 * every exception stays visible rather than vacuous, and fails on any row rocKE admits
 * outside both the shipped set and these exceptions.
 *
 * Then, for every row the graph match accepts, kernel match against a synthetic record
 * of the graph's cell at each block size accepts exactly when that block size's row was
 * admitted.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::gfx942_unified_3d
{
namespace
{

enum class AdmissionMask
{
    NO_MASK,
    TOP_LEFT_CAUSAL,
    BOTTOM_RIGHT_CAUSAL,
    WINDOW_128
};

struct AdmissionRow
{
    int64_t batch;
    int64_t hq;
    int64_t hkv;
    int64_t seqLenQ;
    int64_t seqLenKv;
    int64_t headSize;
    std::string_view dtype;
    AdmissionMask mask;
    bool admitted16;
    bool admitted32;
    bool admitted64;
};

const std::vector<AdmissionRow> ADMISSION_TABLE = {
#include "Gfx942AttentionUnified3dAdmissionTable.inc"
};

Mask maskFor(AdmissionMask mask)
{
    switch(mask)
    {
    case AdmissionMask::NO_MASK:
        return Mask::NO_MASK;
    case AdmissionMask::TOP_LEFT_CAUSAL:
        return Mask::TOP_LEFT_CAUSAL;
    case AdmissionMask::BOTTOM_RIGHT_CAUSAL:
        return Mask::BOTTOM_RIGHT_CAUSAL;
    case AdmissionMask::WINDOW_128:
    default:
        return Mask::WINDOW_128;
    }
}

GraphSpec graphFor(const AdmissionRow& row)
{
    GraphSpec spec;
    spec.batch = row.batch;
    spec.numQueryHeads = row.hq;
    spec.numKvHeads = row.hkv;
    spec.seqLenQ = row.seqLenQ;
    spec.seqLenKv = row.seqLenKv;
    spec.headSize = row.headSize;
    spec.dataType
        = row.dtype == "bf16" ? data_objects::DataType::BFLOAT16 : data_objects::DataType::HALF;
    spec.mask = maskFor(row.mask);
    // Contiguous Q/O for the row's own Sq (the Sq = 2 rows are refused on Sq, not layout).
    spec.qStrides = std::vector<int64_t>{
        row.seqLenQ * row.hq * row.headSize, row.headSize, row.hq * row.headSize, 1};
    spec.oStrides = spec.qStrides;
    return spec;
}

std::string describe(const AdmissionRow& row)
{
    return "B" + std::to_string(row.batch) + " Hq" + std::to_string(row.hq) + " Hkv"
           + std::to_string(row.hkv) + " Sq" + std::to_string(row.seqLenQ) + " Skv"
           + std::to_string(row.seqLenKv) + " D" + std::to_string(row.headSize) + " "
           + std::string(row.dtype) + " mask " + std::to_string(static_cast<int>(row.mask));
}

TEST(TestGfx942AttentionUnified3dAdmission, TableCoversThePlannedGrid)
{
    // 3 batches x 11 head pairs x 2 Sq x 5 Skv x 5 D x 2 dtypes x 4 masks.
    EXPECT_EQ(std::size(ADMISSION_TABLE), 3U * 11U * 2U * 5U * 5U * 2U * 4U);
}

int64_t gqaRatio(const AdmissionRow& row)
{
    return row.hq % row.hkv == 0 ? row.hq / row.hkv : 0;
}

/// The (head size, GQA ratio) pairs the catalog ships.
bool shippedByCatalog(const AdmissionRow& row)
{
    const int64_t ratio = gqaRatio(row);
    const bool dividesTile = ratio == 1 || ratio == 2 || ratio == 4 || ratio == 8 || ratio == 16;
    if(row.headSize == 64 || row.headSize == 128)
    {
        return dividesTile || (ratio >= 3 && ratio <= 7);
    }
    return row.headSize == 256 && dividesTile;
}

TEST(TestGfx942AttentionUnified3dAdmission, GraphMatchAgreesWithRocKeExceptForCatalogScope)
{
    std::size_t accepted = 0;
    std::size_t windowedAdmittedByRocKe = 0;
    std::size_t headSize192AdmittedByRocKe = 0;
    std::size_t ratio9To15AdmittedByRocKe = 0;
    std::size_t headSize256OddRatioAdmittedByRocKe = 0;
    for(const auto& row : ADMISSION_TABLE)
    {
        const bool rocKeAdmits = row.admitted16 || row.admitted32 || row.admitted64;
        const bool windowed = row.mask == AdmissionMask::WINDOW_128;
        const bool shipped = shippedByCatalog(row);
        if(windowed && rocKeAdmits)
        {
            ++windowedAdmittedByRocKe;
        }
        if(!windowed && !shipped && rocKeAdmits)
        {
            const int64_t ratio = gqaRatio(row);
            if(row.headSize == 192)
            {
                ++headSize192AdmittedByRocKe;
            }
            else if(ratio >= 9 && ratio <= 15)
            {
                ++ratio9To15AdmittedByRocKe;
            }
            else if(row.headSize == 256 && ratio >= 3 && ratio <= 7)
            {
                ++headSize256OddRatioAdmittedByRocKe;
            }
            else
            {
                ADD_FAILURE() << describe(row)
                              << ": rocKE admits a shape outside the catalog and every "
                                 "documented exception; ship it or document it";
            }
        }
        // Every window and every unshipped shape is refused.
        const bool expected = rocKeAdmits && !windowed && shipped;
        const bool actual = graphMatches(graphFor(row));
        EXPECT_EQ(actual, expected) << describe(row) << " (rocKE admits: " << rocKeAdmits << ")";
        accepted += actual ? 1 : 0;
    }
    EXPECT_GT(accepted, 0U) << "an engine that refuses every row passes nothing";
    EXPECT_GT(windowedAdmittedByRocKe, 0U)
        << "rocKE no longer admits any windowed row: the documented window exception is "
           "vacuous and this test should be revisited";
    EXPECT_GT(headSize192AdmittedByRocKe, 0U)
        << "rocKE no longer admits head size 192: the documented D192 exception is vacuous "
           "and this test should be revisited";
    EXPECT_GT(ratio9To15AdmittedByRocKe, 0U)
        << "rocKE no longer admits any GQA ratio from 9 to 15: the documented ratio exception "
           "is vacuous and this test should be revisited";
    EXPECT_GT(headSize256OddRatioAdmittedByRocKe, 0U)
        << "rocKE no longer admits GQA ratio 3, 5, 6 or 7 at head size 256: the documented "
           "D256 ratio exception is vacuous and this test should be revisited";
}

TEST(TestGfx942AttentionUnified3dAdmission, KernelMatchAgreesPerBlockSize)
{
    for(const auto& row : ADMISSION_TABLE)
    {
        const auto spec = graphFor(row);
        if(!graphMatches(spec))
        {
            continue;
        }
        const std::array<bool, 3> admitted = {row.admitted16, row.admitted32, row.admitted64};
        const std::array<int64_t, 3> blocks = {16, 32, 64};
        for(std::size_t i = 0; i < blocks.size(); ++i)
        {
            KernelSpec kernel;
            kernel.dtype = row.dtype == "bf16" ? "BF16" : "FP16";
            kernel.headSize = row.headSize;
            // graphMatches passed, so hkv divides hq with a supported ratio.
            kernel.numQueriesPerKv = row.hq / row.hkv;
            kernel.blockSize = blocks[i];
            EXPECT_EQ(kernelMatchesGraph(spec, kernel), admitted[i])
                << describe(row) << " block " << blocks[i];
        }
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::gfx942_unified_3d

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
