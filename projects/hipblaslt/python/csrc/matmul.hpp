// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// The solution types heuristic(), matmul() and the solution-index API (ext.cpp) share.
#pragma once

#include "descriptors.hpp"

#include <hipblaslt/hipblaslt.h>
#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hipblaslt_py
{
    struct Algo
    {
        hipblasLtMatmulAlgo_t algo{};
        // The position in heuristic()'s ranked results, or None for a solution found another
        // way. Not hipBLASLt's catalog index.
        std::optional<int> heuristic_rank;
        // hipBLASLt's catalog index (getIndexFromAlgo): good only within one library build.
        int solution_index = -1;
        // The SolutionUID (getUidFromAlgo), the identity to save. 0 means there is none.
        uint64_t solution_uid = 0;
        // The workspace matmul_is_algo_supported() last reported for it, or None if it hasn't
        // been checked or the check said no. matmul() checks the solution against its own
        // problem whatever this says.
        std::optional<size_t> checked_workspace;
    };

    // The problem heuristic() chose a solution for: the descriptor's settings a solution is built
    // around, and each layout's type, order, shape and strides. Each value is named, so a refusal
    // can say which one changed.
    using Problem = std::vector<std::pair<std::string, int64_t>>;

    struct HeuristicResult
    {
        Algo   algo;
        size_t workspace_size = 0;
        float  waves_count    = 0.0f;
        // The problem type heuristic() was asked about; None for a listed solution.
        std::optional<Problem> problem;
    };

    // A result for `raw`, with its catalog index and UID read through `handle`.
    HeuristicResult to_result(Handle&                                 handle,
                              const hipblasLtMatmulHeuristicResult_t& raw,
                              std::optional<int>                      heuristic_rank);

    // Storage for one scalar in the descriptor's scale type.
    struct Scalar
    {
        union
        {
            float   f32;
            double  f64;
            int32_t i32;
        };
        const void* ptr() const
        {
            return this;
        }
    };

    // Lock every object a call uses, in address order, with the GIL released. Hold the result
    // while hipBLASLt uses them; nothing waits for one of these locks while holding the GIL.
    std::vector<std::unique_lock<std::mutex>> lock_all(std::vector<std::mutex*> mutexes);

    // Raise unless alpha and beta are read from the host, as Python numbers have to be.
    void check_pointer_mode(const MatmulDesc& desc, const char* caller);

    // Raise unless the layout is one matmul() supports (STRIDED batches, COL or ROW order for A
    // and B and COL for C and D, non-negative leading dimension and batch stride, valid leading
    // dimension, non-overlapping D batches, and a type whose byte size matmul() can check).
    void check_layout(const MatrixLayout& l,
                      const char*         name,
                      const char*         caller,
                      bool                output = false);

    // Raise unless op(A), op(B), C and D agree on m, n and k.
    void check_dimensions(const MatmulDesc&   desc,
                          const MatrixLayout& la,
                          const MatrixLayout& lb,
                          const MatrixLayout& lc,
                          const MatrixLayout& ld,
                          const char*         caller);

    // Raise if the AUX stride hipBLASLt computes from EPILOGUE_AUX_LD doesn't fit: 32 bits for an
    // epilogue that uses AUX, a signed 64 bits for any other.
    void check_aux_stride(const MatmulDesc& desc, const MatrixLayout& d, const char* caller);

    // Raise unless the descriptor's scale type is the one its compute type reads alpha and beta
    // as.
    void check_scale_type(const MatmulDesc& desc, const char* caller);

    // `value` in `scale_type`, or a TypeError or ValueError naming `name` and `caller`.
    Scalar scalar(nanobind::handle value,
                  hipDataType      scale_type,
                  const char*      name,
                  const char*      caller = "matmul");
} // namespace hipblaslt_py
