// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "asm_fmha_v3_fwd_configs.hpp"
#include <gtest/gtest.h>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>

namespace asm_sdpa_engine
{

/// Which set of per-batch lengths the integration fixture writes into a group-mode case's
/// offset and cumulative length tables (the sets live in IntegrationGpuSdpaForward.cpp).
enum class GroupLengths
{
    /// Every batch spans several Q-tiles and has at least as many keys as queries.
    STANDARD,
    /// A batch with more queries than keys (fully masked rows under bottom-right causal), a
    /// batch with no queries and a batch with no keys.
    EDGE,
    /// One batch that spans several Q-tiles and has at least as many keys as queries.
    SINGLE_BATCH,
    /// Non-tile-multiple S_q = 600 (ceil(600/128) = 5 vs floor = 4) with per-batch Q lengths
    /// 599 and 260, exercising the gfx942 hd192x128 causal group kernel's ceil(s_seq_len/128)
    /// tile-count reversal on device.
    NON_TILE_MULTIPLE_SEQ_Q,
};

/**
 * @brief Lightweight, GPU-free parameters for building an SDPA forward graph.
 *
 * The graph is built on demand in the test fixture (buildSdpaFwdGraph) so it and
 * its GPU-backed backend descriptors are destroyed while the HIP runtime is still
 * alive, rather than during GTest's atexit teardown of the static parameter list.
 */
struct GraphTestCase
{
    fmha_v3_fwdConfig config;

    int64_t batch = 2;
    int64_t numHeads = 4;
    /// K/V head count; unset means numHeads (multi-head attention).
    std::optional<int64_t> numHeadsKv;
    int64_t seqQ = 256;
    int64_t seqKv = 128;

    std::optional<float> attnScale;
    bool withStats = false;
    /// The graph's mma_core_mode; the attribute stays unset when this is unset.
    std::optional<hipdnn_frontend::DataType> mmaCoreMode;
    /// Group mode only: Q, K, V and O read one ragged offset table (K_QO_RAGGED_OFFSET_NAME),
    /// so every batch's Q and K/V lengths are equal.
    bool sharedOffsetTable = false;
    /// Group mode only: the graph carries cu_seq_len_q/kv (K_CU_SEQ_LEN_*_NAME) with
    /// padding_mask, so the ragged offset tables hold each batch's physical start and the
    /// cumulative tables its logical length.
    bool cuSeqLens = false;
    /// cuSeqLens only: cu_seq_len_q and cu_seq_len_kv name one table (K_CU_SEQ_LEN_Q_NAME),
    /// so every batch's Q and K/V lengths are equal while K/V keep their own ragged offsets.
    bool sharedCuSeqLen = false;
    /// Group mode only: the per-batch lengths of the offset and cumulative length tables. The
    /// batch count must match the set's.
    GroupLengths groupLengths = GroupLengths::STANDARD;
    /// High logit-magnitude fill for fp8 cases (ALMIOPEN-3392). When set, Q and K are drawn
    /// from U[-absMax, absMax] and V from U[-1, 1], each with its own seed (seed, seed + 1,
    /// seed + 2), and the q and k descales are filled with `descale` (the v descale keeps
    /// its default). Unset: every input is drawn from U[-1, 1] with one shared seed.
    struct QkStress
    {
        float absMax;
        float descale;
    };
    std::optional<QkStress> qkStress;
    /// ASM_SDPA_ENGINE declines this graph while its vendored kernel is defective
    /// (ALMIOPEN-3392, AITER issue #7593). A decline skips the case; once the engine
    /// accepts the graph, its result must match the reference.
    bool mayDeclineForKernelDefect = false;

    std::string name;
    std::string arch;

    GraphTestCase(fmha_v3_fwdConfig cfg, std::string desc, std::string archId)
        : config(std::move(cfg))
        , name(std::move(desc))
        , arch(std::move(archId))
    {
    }

    /**
     * @brief GTest-compatible test name generator.
     *
     * Can be used directly in INSTANTIATE_TEST_SUITE_P as the test name generator:
     * @code
     * INSTANTIATE_TEST_SUITE_P(Suite, Fixture,
     *                          testing::ValuesIn(testCases),
     *                          GraphTestCase::getName);
     * @endcode
     *
     * @param info The test parameter info from GTest
     * @return The test name
     */
    static std::string getName(const testing::TestParamInfo<GraphTestCase>& info)
    {
        return info.param.name;
    }
};

/**
 * @brief A test case with explicit tensor dimensions for shape-sweep tests.
 *
 * Unlike GraphTestCase (which holds a pre-built graph), this struct holds
 * raw dimensions so the test fixture can build the graph itself — enabling
 * shape sweeps, GQA, and asymmetric sequence-length testing.
 */
struct SdpaFwdTestCase
{
    SdpaFwdTestCase(std::vector<int64_t> qDimsIn,
                    std::vector<int64_t> vDimsIn,
                    std::string archIn,
                    int64_t leftBoundIn = -1,
                    int64_t rightBoundIn = -1,
                    bool topLeftAlignmentIn = true);

    std::vector<int64_t> qDims; // [B, H_q, S_q, D_qk]
    std::vector<int64_t> kDims; // derived: [B, H_kv, S_kv, D_qk]
    std::vector<int64_t> vDims; // [B, H_kv, S_kv, D_v]
    std::string arch;
    int64_t leftBound;
    int64_t rightBound;
    bool topLeftAlignment;

    static std::string getName(const testing::TestParamInfo<SdpaFwdTestCase>& info);
};

/**
 * @brief Generates a descriptive string for a kernel config.
 *
 * @param config The kernel configuration
 * @return A human-readable description of the config
 */
std::string getConfigDescription(const fmha_v3_fwdConfig& config);

/**
 * @brief Wraps a kernel config in a GraphTestCase descriptor with default dimensions.
 *
 * @param config The kernel configuration
 * @param withStats When true, sets the withStats flag on the test case
 */
GraphTestCase configToTestCase(const fmha_v3_fwdConfig& config, bool withStats = false);

/// The kpack TOC keys SdpaFwdPlanBuilder resolves @p config to on @p arch: gfx942 ships
/// each forward object once per MI300 and MI308 variant, gfx950 once without a variant.
std::vector<std::string> getFwdKernelTocKeys(const fmha_v3_fwdConfig& config,
                                             const std::string& arch);

/// Names of the INT32 [B+1, 1, 1, 1] token offset tables buildSdpaFwdGraph gives a
/// group-mode graph: Q and O share the first, K and V the second (or the first too, with
/// GraphTestCase::sharedOffsetTable).
inline constexpr const char* K_QO_RAGGED_OFFSET_NAME = "qo_ragged_offset";
inline constexpr const char* K_KV_RAGGED_OFFSET_NAME = "kv_ragged_offset";

/// Names of the INT32 [B+1, 1, 1, 1] cumulative length tables a GraphTestCase::cuSeqLens
/// graph carries (only the first, with GraphTestCase::sharedCuSeqLen).
inline constexpr const char* K_CU_SEQ_LEN_Q_NAME = "cu_seq_len_q";
inline constexpr const char* K_CU_SEQ_LEN_KV_NAME = "cu_seq_len_kv";

/// Names of the INT32 [B, 1, 1, 1] per-batch lengths buildSdpaFwdReferenceGraph gives in
/// place of the cumulative tables (only the first, with GraphTestCase::sharedCuSeqLen).
inline constexpr const char* K_SEQ_LEN_Q_NAME = "seq_len_q";
inline constexpr const char* K_SEQ_LEN_KV_NAME = "seq_len_kv";
/// Names buildSdpaFwdGraph gives the Q, K and V inputs and, for fp8, their per-tensor
/// descales, so the integration fixture can select each by name when filling it.
inline constexpr const char* K_Q_TENSOR_NAME = "q";
inline constexpr const char* K_K_TENSOR_NAME = "k";
inline constexpr const char* K_V_TENSOR_NAME = "v";
inline constexpr const char* K_DESCALE_Q_TENSOR_NAME = "descale_q";
inline constexpr const char* K_DESCALE_K_TENSOR_NAME = "descale_k";
inline constexpr const char* K_DESCALE_V_TENSOR_NAME = "descale_v";

/// An SDPA forward graph together with its STATS output attribute.
struct SdpaFwdGraph
{
    std::shared_ptr<hipdnn_frontend::graph::Graph> graph;
    /// The log-sum-exp output, or null when the test case does not enable stats.
    std::shared_ptr<hipdnn_frontend::graph::TensorAttributes> stats;
};

/// Builds the SDPA forward graph topology described by @p testCase, enabling stats when
/// testCase.withStats is set and returning that output's attribute alongside the graph so
/// callers can address it by identity. Every tensor has a fixed uid. A group-mode stats
/// output is AITER's varlen LSE [H, B * S_q]: element (b, h, s) at qoOffset[b] + h * B * S_q
/// + s, ragged on the Q/O offset table with a multiplier of 1.
SdpaFwdGraph buildSdpaFwdGraph(const GraphTestCase& testCase);

/// Builds the graph the hipDNN CPU reference runs for a GraphTestCase::cuSeqLens case, whose
/// cumulative length tables it does not take: buildSdpaFwdGraph's graph with the same uids,
/// except that seq_len_q/kv (K_SEQ_LEN_*_NAME) replace cu_seq_len_q/kv.
SdpaFwdGraph buildSdpaFwdReferenceGraph(const GraphTestCase& testCase);

} // namespace asm_sdpa_engine
