/* ************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#ifdef _WIN32
#include <Windows.h>
#include <io.h>
#include <libloaderapi.h>

// Remove defines that conflict locally.
#undef CONST
#else
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <dlfcn.h>
#include <link.h>
#include <unistd.h>
#include <cstring>
#endif

#include "OnlineTuner.hpp"
#include "UserDrivenTuningParser.hpp"
#include "definitions.h"
#include "handle.h"
#include "rocblaslt.h"
#include "rocblaslt_fused_a2a_validate.hpp"
#include "rocblaslt_mat_utils.hpp"
#include "rocroller_host.hpp"
#include "tensile_host.hpp"
#include "utility.hpp"

#include <Tensile/Debug.hpp>
#include <Tensile/LocalKernelIndex.hpp>
#include <Tensile/LongPath.hpp>
#ifdef HIPBLASLT_ENABLE_JIT
#include "../../hipblaslt-jit-heuristic.hpp"
#include "../../hipblaslt-jit-mode.hpp"
#include "../../hipblaslt-jit-rank.hpp"
#include <Tensile/ProviderRows.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#define TO_STR2(x) #x
#define TO_STR(x) TO_STR2(x)

template<typename T>
void _set_value(void* ptr, T value)
{
    *((T*)ptr) = value;
}

// Helper to check if the matrix type is complex
bool is_complex_datatype(hipDataType type)
{
    return type == HIP_C_32F || type == HIP_C_64F;
}

/**
 * \brief Correctly sets alpha and beta to 1.0 (real or complex)
 * * This function now uses both compute_type (for precision) and 
 * matrix_type (for real/complex) to set the values correctly,
 * mimicking the cuBLAS behavior.
 */
inline void assignAlphaBeta1(const rocblaslt_compute_type& compute_type, 
                             hipDataType matrix_type, 
                             void* alpha, 
                             void* beta)
{
    if (is_complex_datatype(matrix_type)) 
    {
        
        if (compute_type == rocblaslt_compute_f64)
        {
            // 64-bit complex compute
            _set_value(alpha, hipblaslt_complex_double(1.0, 0.0));
            _set_value(beta,  hipblaslt_complex_double(1.0, 0.0));
        }
        else
        {
            _set_value(alpha, hipblaslt_complex_float(1.0f, 0.0f));
            _set_value(beta,  hipblaslt_complex_float(1.0f, 0.0f));
        }
    }
    else 
    {
     
        if(compute_type == rocblaslt_compute_f64
           || compute_type == rocblaslt_compute_f64_emulated_fixedpoint)
        {
            _set_value(alpha, (double)1.0);
            _set_value(beta,  (double)1.0);
        }
        else if(compute_type == rocblaslt_compute_i32)
        {
            _set_value(alpha, (int32_t)1);
            _set_value(beta,  (int32_t)1);
        }
        else if(compute_type == rocblaslt_compute_f16)
        {
            _set_value(alpha, (hipblasLtHalf)1.0f);
            _set_value(beta,  (hipblasLtHalf)1.0f);
        }
        else
        {
            _set_value(alpha, (float)1.0f);
            _set_value(beta,  (float)1.0f);
        }
    }
}

inline int64_t* rocblaslt_grouped_hint_field(rocblaslt_matmul_preference            pref,
                                             rocblaslt_matmul_preference_attributes attribute)
{
    switch(attribute)
    {
    case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS:
        return &pref->grouped.avg_rows;
    case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS:
        return &pref->grouped.avg_cols;
    case ROCBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM:
        return &pref->grouped.avg_k;
    case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT:
        return &pref->grouped.max_rows;
    case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT:
        return &pref->grouped.max_cols;
    case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT:
        return &pref->grouped.max_total_rows;
    case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT:
        return &pref->grouped.max_total_cols;
    default:
        return nullptr;
    }
}

inline void heuristicResult_copy(rocblaslt_matmul_heuristic_result* heuristicResultsDest,
                                 rocblaslt_matmul_heuristic_result* heuristicResultsSrc,
                                 size_t&                            maxWorkSpaceBytes,
                                 size_t&                            required_workspace_size)
{
    memcpy(heuristicResultsDest->algo.data,
           heuristicResultsSrc->algo.data,
           sizeof(heuristicResultsDest->algo.data));
    heuristicResultsDest->algo.max_workspace_bytes = maxWorkSpaceBytes;
    heuristicResultsDest->algo.fallback            = false;
    heuristicResultsDest->state                    = rocblaslt_status_success;
    heuristicResultsDest->workspaceSize            = required_workspace_size;
}

inline bool
    heuristicResult_check_duplicated(rocblaslt_matmul_heuristic_result* heuristicResultsArray,
                                     rocblaslt_matmul_heuristic_result* SolutionsResult,
                                     int&                               AlgoCount,
                                     bool                               override_option)
{
    log_api(__func__, "Entering function");

    int index = -1;
    int duplicated_counts = 0;

    for(int i = 0; i < AlgoCount; i++)
    {
        if(*(int*)(heuristicResultsArray[i].algo.data)
           == *(int*)(SolutionsResult->algo.data)) //solution index
        {
            ++duplicated_counts;
            index = i;
        }
    }

    if(override_option && index != -1)
    {
        for(int i = index; i < AlgoCount - 1; i++)
        {
            heuristicResultsArray[i] = heuristicResultsArray[i + 1];
        }
    }

    log_api(__func__, "Done: duplicated counts", duplicated_counts);

    return (index == -1) ? false : true;
}

#ifdef HIPBLASLT_ENABLE_JIT
namespace
{
    bool sameKernel(rocblaslt_handle                         handle,
                    const rocblaslt_matmul_heuristic_result* have,
                    int                                      count,
                    const rocblaslt_matmul_heuristic_result& candidate);
}
#endif

bool topUpWithSizeIndependentSolutions(rocblaslt_handle                  handle,
                                       RocblasltContractionProblem&      prob,
                                       std::shared_ptr<void>             gemmData,
                                       rocblaslt_matmul_heuristic_result heuristicResultsArray[],
                                       int*                              returnAlgoCount,
                                       int                               requestedAlgoCount,
                                       size_t                            maxWorkSpaceBytes)
{
    // If the #-returned < #-requested, we'll call getAll. But in that case we
    // don't need GridBased or Prediction, which are already returned above, so
    // ask for a no-ranking search. This is a per-call argument so that a
    // concurrent get-all on another handle still sees the full row set.
    std::vector<rocblaslt_matmul_heuristic_result> allSolutionsResults;

    const bool read
        = getAllSolutions(prob,
                          handle,
                          allSolutionsResults,
                          maxWorkSpaceBytes,
                          TensileLite::SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING)
          == rocblaslt_status_success;
    if(read)
    {
        int oriReturnAlgoCount = *returnAlgoCount;
        for(int i = 0; *returnAlgoCount < requestedAlgoCount && i < allSolutionsResults.size(); i++)
        {
            size_t required_workspace_size = 0;
            if(heuristicResult_check_duplicated(
                   heuristicResultsArray, &allSolutionsResults[i], oriReturnAlgoCount, false)
#ifdef HIPBLASLT_ENABLE_JIT
               || (hipblaslt_jit::mode() == hipblaslt_jit::Mode::Fallback
                   && sameKernel(
                       handle, heuristicResultsArray, *returnAlgoCount, allSolutionsResults[i]))
#endif
               || rocblaslt_status_success
                      != isSolutionSupported(handle,
                                             prob,
                                             gemmData,
                                             &allSolutionsResults[i].algo,
                                             &required_workspace_size))
                continue;

            //append sol to heuristpicResultsArray
            heuristicResult_copy(&heuristicResultsArray[*returnAlgoCount],
                                 &allSolutionsResults[i],
                                 maxWorkSpaceBytes,
                                 required_workspace_size);
            (*returnAlgoCount)++;
        }
    }

    return read;
}

// Preload problem/solution mappings
namespace
{
    // With no tuning mode set, the file in play is HIPBLASLT_TUNING_OVERRIDE_FILE.
    bool override_file_in_play()
    {
        return TensileLite::TuningModeSingleton::getInstance().mode()
               == TensileLite::TuningMode::Off;
    }

    /**
     * Whether an entry's recorded name still matches what its index resolves to.
     *
     * The index only locates a solution in the running build; the recorded
     * name is what authorizes using it. A row with no name was already accepted
     * or refused on the file's build stamp when it was loaded.
     */
    bool tuned_entry_identity_matches(rocblaslt_handle                         handle,
                                      const TensileLite::ProblemOverride&      key,
                                      const TensileLite::TunedEntry&           entry,
                                      const rocblaslt_matmul_heuristic_result& resolved)
    {
        // Each name is compared against the accessor it was written from. Both
        // give the bare name: getSolutionNameFromData appends GSU/WGM notes when
        // they differ from the solution's defaults, which could never match.
        std::string recorded;
        std::string current;
        if(entry.kernelName)
        {
            recorded = *entry.kernelName;
            current  = getKernelNameFromAlgoIndex(handle, resolved.algo);
        }
        else if(entry.solutionName)
        {
            recorded = *entry.solutionName;
            current  = getSolutionNameFromAlgoIndex(handle, resolved.algo);
        }
        else
        {
            return true;
        }

        if(current == recorded)
            return true;

        auto& counters = TensileLite::TuningCounters::instance();
        if(TensileLite::recordTuningInvalidation(key, entry))
            counters.invalidated++;

        // Replay meets a stale row on every call for its shape, so cache mode
        // reports it once per key.
        if(override_file_in_play())
        {
            if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
            {
                std::ostringstream msg;
                msg << "Ignoring tuning file entry: index " << entry.solutionIndex
                    << " now resolves to '" << current << "', recorded '" << recorded << "'";
                log_info(__func__, msg.str());
            }
        }
        else if(TensileLite::shouldLogTuningKeyEvent(TensileLite::TuningKeyEvent::Invalid, key))
        {
            std::ostringstream msg;
            msg << "tuning-cache: cache-invalid index=" << entry.solutionIndex
                << " now resolves to '" << current << "', recorded '" << recorded << "' ["
                << counters.summary() << "]";
            log_info(__func__, msg.str());
        }
        return false;
    }

    void log_lookup(const char*                         func,
                    const TensileLite::ProblemOverride& key,
                    bool                                matched,
                    int                                 index)
    {
        if(override_file_in_play())
        {
            if(matched)
                log_info(func, "Find solution with index: " + std::to_string(index));
            else
                log_info(func, "No valid solution index found in override file.");
        }
        else if(TensileLite::shouldLogTuningKeyEvent(matched ? TensileLite::TuningKeyEvent::Hit
                                                             : TensileLite::TuningKeyEvent::Miss,
                                                     key))
        {
            if(matched)
                log_info(func, "tuning-cache: cache-hit index=" + std::to_string(index));
            else
                log_info(func, "tuning-cache: cache-miss, no valid entry for this problem");
        }
    }

    /**
     * Count a lookup and report its result: in the override file's historical
     * wording with no tuning mode set, and once per key in cache mode, where
     * replay repeats the same lookup on every call.
     */
    void record_lookup(const char*                         func,
                       const TensileLite::ProblemOverride& key,
                       bool                                matched,
                       int                                 index)
    {
        auto& counters = TensileLite::TuningCounters::instance();
        if(matched)
            counters.hits++;
        else
            counters.misses++;
        TensileLite::recordTuningLookup(key, matched);

        log_lookup(func, key, matched, index);
    }

    /**
     * Every entry for a key: current-schema rows first, then legacy rows,
     * which can only be matched on the fields the legacy format records.
     */
    std::vector<TensileLite::TunedEntry> tuned_entries_for(const TensileLite::ProblemOverride& key)
    {
        const auto& map     = TensileLite::OverrideMap::getMap();
        auto        entries = map.find(key);
        const auto  legacy  = map.findLegacy(key);
        entries.insert(entries.end(), legacy.begin(), legacy.end());
        return entries;
    }
} // namespace

bool problem_override_from_file(rocblaslt_handle&                 handle,
                                RocblasltContractionProblem&      problem,
                                rocblaslt_matmul_desc&            matmul_desc,
                                rocblaslt_matmul_heuristic_result heuristicResultsArray[],
                                const std::string&                file_path,
                                size_t                            max_workspace_bytes)
{

    bool success = false;
    TensileLite::getContractionProblemsFromFile(file_path);
    TensileLite::OverrideMap& m_override = TensileLite::OverrideMap::getMap();

    if(m_override.size() == 0)
    {
        // Still a lookup that fell back, and counted as one, or a cache that
        // loaded nothing would report that nothing was asked. The key is built
        // only in cache mode, where it is tallied.
        TensileLite::TuningCounters::instance().misses++;
        if(!override_file_in_play())
            TensileLite::recordTuningLookup(RocblasltContractionProblem2ProblemOverride(problem),
                                            false);

        if(override_file_in_play())
            log_info(__func__, "No valid entries found in override file.");
        else
            log_lookup(__func__, RocblasltContractionProblem2ProblemOverride(problem), false, -1);
    }
    else
    {
        std::vector<rocblaslt_matmul_heuristic_result> overrideResults;
        std::vector<int>                               solutionIndex(1);
        const TensileLite::ProblemOverride             prob_key
            = RocblasltContractionProblem2ProblemOverride(problem);

        for(const auto& entry : tuned_entries_for(prob_key))
        {
            if(success)
                break;

            solutionIndex[0] = entry.solutionIndex;

            // getSolutionsFromIndex appends, and everything below reads [0].
            overrideResults.clear();

            if(rocblaslt_status_success
                   == getSolutionsFromIndex(
                       handle, solutionIndex, overrideResults, max_workspace_bytes)
               && !overrideResults.empty())
            {
                if(!tuned_entry_identity_matches(handle, prob_key, entry, overrideResults[0]))
                    continue;

                size_t required_workspace_size = 0;
                auto&  tensile_data            = matmul_desc->m_data;

                if(rocblaslt_status_success
                   == isSolutionSupported(handle,
                                          problem,
                                          tensile_data,
                                          &overrideResults[0].algo,
                                          &required_workspace_size))
                {
                    success = true;
                }
                else
                { // there is no solution for xfloat32, fallback comput_type to fp32
                    if(problem.compute_type == rocblaslt_compute_f32_fast_xf32)
                    {
                        problem.compute_type = rocblaslt_compute_f32;
                        if(rocblaslt_status_success
                           == isSolutionSupported(handle,
                                                  problem,
                                                  tensile_data,
                                                  &overrideResults[0].algo,
                                                  &required_workspace_size))
                        {
                            success = true;
                            log_info(__func__, "Use the fallback fp32 solution");
                        }

                        problem.compute_type = rocblaslt_compute_f32_fast_xf32;
                    }
                }

                if(success)
                {

                    heuristicResult_copy(&heuristicResultsArray[0],
                                         &overrideResults[0],
                                         max_workspace_bytes,
                                         required_workspace_size);
                }
            }
        }

        record_lookup(__func__, prob_key, success, solutionIndex[0]);
    }

    return success;
}

bool problem_override_from_file_cpp(
    rocblaslt_handle&                               handle,
    rocblaslt::RocGemmType&                         gemmType,
    std::shared_ptr<void>                           gemmData,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResultsArray,
    const std::string&                              file_path,
    size_t                                          max_workspace_bytes)
{
    // Rows describe single GEMMs, and TensileDataGemm2ProblemOverride reads
    // gemmData as a TensileDataGemm.
    if(gemmType != rocblaslt::RocGemmType::ROCBLASLT_GEMM)
    {
        log_info(__func__, "Grouped GEMM does not use the tuning file.");
        return false;
    }

    bool success = false;
    TensileLite::getContractionProblemsFromFile(file_path);
    TensileLite::OverrideMap& m_override = TensileLite::OverrideMap::getMap();

    if(m_override.size() == 0)
    {
        // Counted for the same reason as the C API. The key is already on the
        // gemm data, so there is nothing to build.
        TensileLite::TuningCounters::instance().misses++;
        TensileLite::recordTuningLookup(TensileDataGemm2ProblemOverride(gemmData), false);

        if(override_file_in_play())
            log_info(__func__, "No valid entries found in override file.");
        else
            log_lookup(__func__, TensileDataGemm2ProblemOverride(gemmData), false, -1);
    }
    else
    {
        std::vector<rocblaslt_matmul_heuristic_result> overrideResults;
        std::vector<int>                               solutionIndex(1);
        const TensileLite::ProblemOverride prob_key = TensileDataGemm2ProblemOverride(gemmData);

        for(const auto& entry : tuned_entries_for(prob_key))
        {
            if(success)
                break;

            solutionIndex[0] = entry.solutionIndex;

            // getSolutionsFromIndex appends, and everything below reads [0].
            overrideResults.clear();

            if(rocblaslt_status_success
                   == getSolutionsFromIndex(
                       handle, solutionIndex, overrideResults, max_workspace_bytes)
               && !overrideResults.empty())
            {
                if(!tuned_entry_identity_matches(handle, prob_key, entry, overrideResults[0]))
                    continue;

                size_t                  required_workspace_size = 0;
                rocblaslt::RocTuningV2* tuning                  = nullptr;

                if(rocblaslt_status_success
                   == isSolutionSupported(handle,
                                          static_cast<const rocblaslt::RocGemmType>(gemmType),
                                          gemmData,
                                          overrideResults[0].algo,
                                          tuning,
                                          required_workspace_size))
                {
                    success = true;
                }
                else
                { // there is no solution for xfloat32, fallback comput_type to fp32
                    auto problem = ExtractProblemGemm(gemmData);
                    if(problem->f32XdlMathOp() == rocisa::DataType::XFloat32)
                    {
                        problem->setF32XdlMathOp(rocisa::DataType::Float);
                        if(rocblaslt_status_success
                           == isSolutionSupported(
                               handle,
                               static_cast<const rocblaslt::RocGemmType>(gemmType),
                               gemmData,
                               overrideResults[0].algo,
                               tuning,
                               required_workspace_size))
                        {
                            success = true;
                            log_info(__func__, "Use the fallback fp32 solution");
                        }
                        else
                        {
                            // Later entries and default selection run on this
                            // same problem.
                            problem->setF32XdlMathOp(rocisa::DataType::XFloat32);
                        }
                    }
                }

                if(success)
                {
                    overrideResults[0].workspaceSize = required_workspace_size;
                    heuristicResultsArray.push_back(overrideResults[0]);
                }
            }
        }

        record_lookup(__func__, prob_key, success, solutionIndex[0]);
    }

    return success;
}

namespace
{
    /**
     * A key's entries that still name the kernel their index resolves to, in
     * the order lookups try them. Neither resolving an index nor comparing
     * names depends on the call, so replay does both once per key, again only
     * after the loaded entries change. Support is still checked on every call:
     * it also depends on values the key leaves out, such as beta and C/D
     * aliasing.
     */
    struct ReplayCandidates
    {
        uint64_t                             generation = 0;
        std::vector<TensileLite::TunedEntry> entries;

        // What the lookup tally has been told about this key: 0 nothing, 1
        // that it fell back, 2 that it matched. Replay asks on every call; the
        // tally only needs to hear when the answer improves.
        std::atomic<int> tallied{0};
    };

    class ReplayCandidatesByKey
    {
    public:
        static ReplayCandidatesByKey& instance()
        {
            static ReplayCandidatesByKey gInstance;
            return gInstance;
        }

        std::shared_ptr<ReplayCandidates> find(rocblaslt_handle                    handle,
                                               const TensileLite::ProblemOverride& key)
        {
            // Read before the entries, so entries added meanwhile leave this
            // result stale rather than missing them.
            const uint64_t generation = TensileLite::OverrideMap::getMap().generation();
            {
                std::shared_lock<std::shared_mutex> lock(m_mutex);
                auto                                found = m_byKey.find(key);
                if(found != m_byKey.end() && found->second->generation == generation)
                    return found->second;
            }

            auto fresh        = std::make_shared<ReplayCandidates>();
            fresh->generation = generation;

            std::vector<rocblaslt_matmul_heuristic_result> resolved;
            std::vector<int>                               index(1);
            for(const auto& entry : tuned_entries_for(key))
            {
                index[0] = entry.solutionIndex;

                // getSolutionsFromIndex appends, and the check below reads [0].
                resolved.clear();
                if(rocblaslt_status_success == getSolutionsFromIndex(handle, index, resolved, 0)
                   && !resolved.empty()
                   && tuned_entry_identity_matches(handle, key, entry, resolved[0]))
                    fresh->entries.push_back(entry);
            }

            std::unique_lock<std::shared_mutex> lock(m_mutex);
            m_byKey[key] = fresh;
            return fresh;
        }

        void clear()
        {
            std::unique_lock<std::shared_mutex> lock(m_mutex);
            m_byKey.clear();
        }

    private:
        std::shared_mutex                                                                   m_mutex;
        std::unordered_map<TensileLite::ProblemOverride, std::shared_ptr<ReplayCandidates>> m_byKey;
    };

    /** Whether an index supports this call within the workspace, filling *algo to launch it. */
    bool index_supports_call(rocblaslt_handle                   handle,
                             int                                index,
                             const RocblasltContractionProblem& problem,
                             std::shared_ptr<void>              gemmData,
                             size_t                             max_workspace_bytes,
                             rocblaslt_matmul_algo*             algo)
    {
        // What getSolutionsFromIndex returns for this index.
        *algo                               = rocblaslt_matmul_algo{};
        *reinterpret_cast<int*>(algo->data) = index;
        algo->max_workspace_bytes           = max_workspace_bytes;

        size_t required = 0;
        if(rocblaslt_status_success
               == isSolutionSupportedInPlace(handle, problem, gemmData, algo, &required)
           && required <= max_workspace_bytes)
            return true;

        // The heuristic replay's XF32 fallback, as a pure probe: the call may
        // go on to launch some other algorithm, which must not find gemmData
        // left in FP32 mode.
        if(problem.compute_type == rocblaslt_compute_f32_fast_xf32)
        {
            RocblasltContractionProblem supportProblem = problem;
            supportProblem.compute_type                = rocblaslt_compute_f32;
            required                                   = 0;
            if(rocblaslt_status_success
                   == isSolutionSupportedNoMutation(
                       handle, supportProblem, gemmData, algo, &required)
               && required <= max_workspace_bytes)
                return true;
        }
        return false;
    }

    /** The first candidate that supports this call, with the algo to launch it, or -1. */
    int first_supported_candidate(rocblaslt_handle                   handle,
                                  const ReplayCandidates&            candidates,
                                  const RocblasltContractionProblem& problem,
                                  std::shared_ptr<void>              gemmData,
                                  size_t                             max_workspace_bytes,
                                  rocblaslt_matmul_algo*             algo)
    {
        for(const auto& entry : candidates.entries)
            if(index_supports_call(
                   handle, entry.solutionIndex, problem, gemmData, max_workspace_bytes, algo))
                return entry.solutionIndex;
        return -1;
    }
} // namespace

bool tuning_cache_entry_is_usable(rocblaslt_handle                    handle,
                                  const TensileLite::ProblemOverride& key,
                                  const TensileLite::TunedEntry&      entry,
                                  const RocblasltContractionProblem&  problem,
                                  std::shared_ptr<void>               gemmData,
                                  size_t                              max_workspace_bytes)
{
    // Matched on the whole identity: after a rebuild two rows can share an
    // index while naming different kernels, and only one of them still holds.
    const auto candidates = ReplayCandidatesByKey::instance().find(handle, key);
    const bool named      = std::any_of(
        candidates->entries.begin(),
        candidates->entries.end(),
        [&](const TensileLite::TunedEntry& valid) { return valid.sameIdentity(entry); });

    rocblaslt_matmul_algo algo;
    return named
           && index_supports_call(
               handle, entry.solutionIndex, problem, gemmData, max_workspace_bytes, &algo);
}

int tuning_cache_find_valid_entry(rocblaslt_handle                    handle,
                                  const TensileLite::ProblemOverride& key,
                                  const RocblasltContractionProblem&  problem,
                                  std::shared_ptr<void>               gemmData,
                                  size_t                              max_workspace_bytes)
{
    const auto            candidates = ReplayCandidatesByKey::instance().find(handle, key);
    rocblaslt_matmul_algo algo;
    return first_supported_candidate(
        handle, *candidates, problem, gemmData, max_workspace_bytes, &algo);
}

int tuning_cache_replay(rocblaslt_handle                    handle,
                        const TensileLite::ProblemOverride& key,
                        const RocblasltContractionProblem&  problem,
                        std::shared_ptr<void>               gemmData,
                        rocblaslt_matmul_algo*              algo,
                        bool                                countMiss)
{
    const auto candidates = ReplayCandidatesByKey::instance().find(handle, key);
    const int  index      = first_supported_candidate(
        handle, *candidates, problem, gemmData, problem.workspaceSize, algo);
    if(index < 0 && !countMiss)
        return index;

    const int tally = index >= 0 ? 2 : 1;
    int       told  = candidates->tallied.load(std::memory_order_relaxed);
    while(told < tally && !candidates->tallied.compare_exchange_weak(told, tally))
    {
    }
    if(told < tally)
        static_cast<void>(TensileLite::recordTuningLookup(key, index >= 0));

    // Calls, in every mode, like hits.
    auto& counters = TensileLite::TuningCounters::instance();
    if(index >= 0)
        counters.hits++;
    else
        counters.misses++;

    log_lookup(__func__, key, index >= 0, index);
    return index;
}

/******************************************************************************
 * construct_rocblaslt_problem creates RocblasltContractionProblem from mat    *
 * layout and descriptor for Tensile's findTopSolutions.                      *
 ******************************************************************************/
RocblasltContractionProblem construct_rocblaslt_problem(rocblaslt_handle            handle,
                                                        const rocblaslt_matmul_desc matmul_descr,
                                                        rocblaslt_matrix_layout     matA,
                                                        rocblaslt_matrix_layout     matB,
                                                        rocblaslt_matrix_layout     matC,
                                                        rocblaslt_matrix_layout     matD,
                                                        const void*                 alpha,
                                                        const void*                 beta,
                                                        size_t maxWorkSpaceBytes)
{
    int8_t      dummy;
    const void* dummy_ptr = &dummy;
    int64_t     m, n, k, lda, ldb, ldc, ldd, lde;
    int64_t     batch_stride_a, batch_stride_b, batch_stride_c, batch_stride_d, batch_stride_e;
    int64_t     batch_offset_a, batch_offset_b, batch_offset_c, batch_offset_d;
    int32_t    bias_stride = matmul_descr->bias_stride;
    hipDataType            bias_type;
    hipDataType            aux_type;
    hipDataType            a_type, b_type, c_type, d_type;
    rocblaslt_compute_type compute_type;
    void *                 bias = nullptr, *scaleAlphaVec = nullptr, *e = nullptr;
    bool                   gradient = false;
    bool swizzleA = matA->order != HIPBLASLT_ORDER_COL && matA->order != HIPBLASLT_ORDER_ROW;
    bool swizzleB = matB->order != HIPBLASLT_ORDER_COL && matB->order != HIPBLASLT_ORDER_ROW;
    hipblasLtBatchMode_t batchMode = matA->batch_mode;
    rocblaslt_status isValid = rocblaslt_matmul_valid_args(matmul_descr,
                                                           dummy_ptr,
                                                           dummy_ptr,
                                                           dummy_ptr,
                                                           dummy_ptr,
                                                           matA,
                                                           matB,
                                                           matC,
                                                           matD,
                                                           alpha,
                                                           beta,
                                                           m,
                                                           n,
                                                           k,
                                                           a_type,
                                                           lda,
                                                           batch_stride_a,
                                                           batch_offset_a,
                                                           b_type,
                                                           ldb,
                                                           batch_stride_b,
                                                           batch_offset_b,
                                                           c_type,
                                                           ldc,
                                                           batch_stride_c,
                                                           batch_offset_c,
                                                           d_type,
                                                           ldd,
                                                           batch_stride_d,
                                                           batch_offset_d,
                                                           lde,
                                                           batch_stride_e,
                                                           bias,
                                                           bias_type,
                                                           scaleAlphaVec,
                                                           e,
                                                           aux_type,
                                                           gradient,
                                                           compute_type,
                                                           swizzleA,
                                                           swizzleB);
    if(isValid != rocblaslt_status_continue)
    {
        m = 0;
        n = 0;
        k = 0;
    }
    if(batchMode == HIPBLASLT_BATCH_MODE_POINTER_ARRAY && isValid == rocblaslt_status_continue)
    {
        // Additional constraints for General Batched GEMM Support
        isValid = validateMatmulArgsForGeneralBatchedGemm(
            matmul_descr->scaleAType, matmul_descr->scaleBType, matmul_descr->epilogue);
    } 
    // Internal assign
    hipblasOperation_t opA           = matmul_descr->op_A;
    hipblasOperation_t opB           = matmul_descr->op_B;
    int                num_batches_a = matA->batch_count;
    rocblaslt_epilogue epilogue      = matmul_descr->epilogue;
    void*              scaleA        = matmul_descr->scaleA;
    void*              scaleB        = matmul_descr->scaleB;
    void*              scaleC        = matmul_descr->scaleC;
    void*              scaleD        = matmul_descr->scaleD;
    void*              scaleE        = matmul_descr->scaleE;
    void*              amaxD         = matmul_descr->amaxD;

    // Others
    constexpr bool strided_batch = true;
    constexpr bool grouped_gemm  = false;

    // If scaleAlphaVec is enabled, we override alpha to 1.0 and rely on scaleAlphaVec instead.
    // IMPORTANT: alpha must not point to stack memory: ASAN caught stack-use-after-return where
    // alpha was set to a stack-local buffer (alpha_1) and then used later during solution search.

    // TODO: Split ComputeInputTypeA/B
    RocblasltContractionProblem problem{opA,
                                        opB,
                                        m,
                                        n,
                                        k,
                                        alpha,
                                        a_type,
                                        nullptr,
                                        nullptr,
                                        lda,
                                        batch_stride_a,
                                        batch_offset_a,
                                        b_type,
                                        nullptr,
                                        nullptr,
                                        ldb,
                                        batch_stride_b,
                                        batch_offset_b,
                                        beta,
                                        c_type,
                                        nullptr,
                                        nullptr,
                                        ldc,
                                        batch_stride_c,
                                        batch_offset_c,
                                        d_type,
                                        nullptr,
                                        nullptr,
                                        ldd,
                                        batch_stride_d,
                                        batch_offset_d,
                                        e,
                                        nullptr,
                                        lde,
                                        batch_stride_e,
                                        num_batches_a,
                                        strided_batch,
                                        grouped_gemm,
                                        gradient,
                                        compute_type,
                                        matmul_descr->scale_type,
                                        bias,
                                        scaleA,
                                        scaleB,
                                        scaleC,
                                        scaleD,
                                        scaleE,
                                        scaleAlphaVec,
                                        matmul_descr->scaleAType,
                                        matmul_descr->scaleBType,
                                        bias_type,
                                        aux_type,
                                        epilogue,
                                        amaxD,
                                        nullptr,
                                        maxWorkSpaceBytes,
                                        matmul_descr->act0,
                                        matmul_descr->act1,
                                        nullptr,
                                        handle->Synchronizer,
                                        swizzleA,
                                        swizzleB,
                                        batchMode,
                                        bias_stride,
                                        matmul_descr->streamk_tile_scheduling_ext,
                                        effective_sm_count_target(handle, matmul_descr, nullptr),
                                        effective_uniform_summation_order(handle, matmul_descr)};

    // Encoding is a solution predicate; set it on every search path.
    problem.int4EncodingA = matmul_descr->int4_encoding_a_ext;
    problem.deviceScalarAlpha = isDeviceScalarAlphaPointerMode(matmul_descr->pointermode);

    if(adaptive_sm_count_applies(handle, matmul_descr))
    {
        problem.sm_count_target   = int32_t(handle->adaptive_sm->queryHint());
        problem.adaptive_sm_count = true;
    }

    if(scaleAlphaVec)
    {
        // Fill owned storage with "1" for the compute type, and repoint alpha into it.
        const void* alphaTmp = problem.alpha;
        std::memset(problem.alpha_owned.data(), 0, problem.alpha_owned.size());
        setTo1(matmul_descr->compute_type, (void*)problem.alpha_owned.data(), &alphaTmp);
        problem.alpha = alphaTmp;
    }

#if HIPBLASLT_HAS_GEMM_A2A_FUSION
    problem.fused_epilogue      = matmul_descr->fused_epilogue;
    problem.fused_prologue      = matmul_descr->fused_prologue;
    problem.fused_a2a_world     = handle ? handle->device_comm_world : 0;
    problem.fused_a2a_rank      = handle ? handle->device_comm_rank : 0;
    problem.fused_a2a_peer_flag = handle ? handle->device_comm_peer_flags : nullptr;
#endif

    return problem;
}

#ifdef HIPBLASLT_ENABLE_JIT
namespace
{
    bool sameKernel(rocblaslt_handle                         handle,
                    const rocblaslt_matmul_heuristic_result* have,
                    int                                      count,
                    const rocblaslt_matmul_heuristic_result& candidate)
    {
        const auto name = getKernelNameFromAlgoIndex(handle, candidate.algo);
        if(name.empty())
            return false;
        for(int i = 0; i < count; ++i)
            if(getKernelNameFromAlgoIndex(handle, have[i].algo) == name)
                return true;
        return false;
    }

    void collectKernels(rocblaslt_handle                         handle,
                        const rocblaslt_matmul_heuristic_result* results,
                        int                                      count,
                        std::vector<std::string>&                names)
    {
        for(int i = 0; i < count; ++i)
        {
            auto name = getKernelNameFromAlgoIndex(handle, results[i].algo);
            if(!name.empty())
                names.push_back(std::move(name));
        }
    }

    rocblaslt_status noteLibraryStatus(rocblaslt_status status, rocblaslt_status& libraryStatus);

    // Mode Forced returns only JIT solutions. Mode Fallback merges Equality rows,
    // then JIT, then the other providers. held is an override result the caller
    // keeps in front of this ranking. best(rows, room) is that caller's
    // getBestSolutions overload.
    struct JitRank
    {
        bool                                           handled = false;
        std::vector<rocblaslt_matmul_heuristic_result> results;
        rocblaslt_status                               status = rocblaslt_status_success;
        // As getBestSolutions reports it, over every row the walks visited.
        bool layoutRuledOut = false;
    };

    struct ProviderSelection
    {
        std::vector<rocblaslt_matmul_heuristic_result> results;
        rocblaslt_status                               status         = rocblaslt_status_success;
        bool                                           layoutRuledOut = false;
    };

    // The provider-row walk rankJitHeuristic asks of the C API's getBestSolutions.
    auto bestSolutionRows(rocblaslt_handle                   handle,
                          RocblasltContractionProblem const& prob,
                          std::shared_ptr<void>              gemmData,
                          size_t                             workspace)
    {
        return [handle, &prob, gemmData, workspace](TensileLite::ProviderRows rows, int room) {
            ProviderSelection selection;
            if(room > 0)
            {
                selection.results.resize(room);
                int                            count = 0;
                TensileLite::ProviderRowsScope scope(rows);
                selection.status = getBestSolutions(prob,
                                                    handle,
                                                    gemmData,
                                                    room,
                                                    selection.results.data(),
                                                    &count,
                                                    workspace,
                                                    SolutionLookup::Heuristic,
                                                    nullptr,
                                                    &selection.layoutRuledOut);
                if(count < 0)
                    count = 0;
                if(count > room)
                    count = room;
                selection.results.resize(count);
            }
            return selection;
        };
    }

    template <class Best>
    JitRank rankJitHeuristic(rocblaslt_handle                         handle,
                             const RocblasltContractionProblem*       problem,
                             size_t                                   workspace,
                             int                                      slots,
                             const rocblaslt_matmul_heuristic_result* held,
                             int                                      heldCount,
                             Best&&                                   best)
    {
        JitRank ranked;
        if(hipblaslt_jit::mode() == hipblaslt_jit::Mode::Forced)
        {
            ranked.handled = true;
            if(problem && slots > 0)
            {
                ranked.results.resize(slots);
                const int count = hipblaslt_jit::appendJitHeuristic(
                    handle, *problem, workspace, {}, ranked.results.data(), slots);
                ranked.results.resize(count);
            }
            return ranked;
        }
        if(!problem || hipblaslt_jit::mode() != hipblaslt_jit::Mode::Fallback)
            return ranked;
        if(!hipblaslt_jit::jitHeuristicLibrary())
        {
            hipblaslt_jit::warnJitHeuristicUnavailable();
            return ranked;
        }

        ranked.handled = true;
        if(heldCount < 0)
            heldCount = 0;
        rocblaslt_status libraryStatus = rocblaslt_status_success;
        const auto       equality      = best(TensileLite::ProviderRows::EqualityOnly, slots);
        noteLibraryStatus(equality.status, libraryStatus);
        const bool libraryMissing = equality.status == rocblaslt_status_invalid_pointer;
        int        filled         = static_cast<int>(equality.results.size());
        bool       layoutRuledOut = equality.layoutRuledOut;

        std::vector<std::string> exclude;
        if(held != nullptr && heldCount > 0)
            collectKernels(handle, held, heldCount, exclude);
        collectKernels(handle, equality.results.data(), filled, exclude);

        std::vector<rocblaslt_matmul_heuristic_result> jit;
        if(filled < slots)
        {
            const int room = slots - filled;
            jit.resize(room);
            const int count = hipblaslt_jit::appendJitHeuristic(
                handle, *problem, workspace, exclude, jit.data(), room);
            jit.resize(count);
            filled += count;
        }

        std::vector<rocblaslt_matmul_heuristic_result> others;
        if(!libraryMissing && filled < slots)
        {
            std::vector<rocblaslt_matmul_heuristic_result> accepted;
            if(held != nullptr && heldCount > 0)
                accepted.assign(held, held + heldCount);
            accepted.insert(accepted.end(), equality.results.begin(), equality.results.end());
            accepted.insert(accepted.end(), jit.begin(), jit.end());
            const int need  = slots - filled;
            auto      fetch = [&](int room) {
                hipblaslt_jit::ProviderPage<rocblaslt_matmul_heuristic_result> page;
                const auto found = best(TensileLite::ProviderRows::ExceptEquality, room);
                noteLibraryStatus(found.status, libraryStatus);
                page.results        = found.results;
                page.layoutRuledOut = found.layoutRuledOut;
                return page;
            };
            auto duplicate = [&](const rocblaslt_matmul_heuristic_result&              candidate,
                                 const std::vector<rocblaslt_matmul_heuristic_result>& unique) {
                if(sameKernel(
                       handle, accepted.data(), static_cast<int>(accepted.size()), candidate))
                    return true;
                for(const auto& kept : unique)
                    if(sameKernel(handle, &kept, 1, candidate))
                        return true;
                return false;
            };
            auto filledUnique = hipblaslt_jit::fillUniqueSlots<rocblaslt_matmul_heuristic_result>(
                fetch, duplicate, need, layoutRuledOut);
            layoutRuledOut = filledUnique.layoutRuledOut;
            others         = std::move(filledUnique.kept);
        }

        ranked.results = equality.results;
        ranked.results.insert(ranked.results.end(), jit.begin(), jit.end());
        ranked.results.insert(ranked.results.end(), others.begin(), others.end());
        size_t equalityCount = equality.results.size();
        size_t otherCount    = others.size();
        size_t jitCount      = jit.size();
        // Both partial walks stayed on xf32. Fall back to FP32 once, across
        // every provider, only when nothing was selected. The fallback rows
        // are prebuilt, so they replace the counts above.
        if(ranked.results.empty() && problem
           && problem->compute_type == rocblaslt_compute_f32_fast_xf32)
        {
            const auto fallback = best(TensileLite::ProviderRows::All, slots);
            noteLibraryStatus(fallback.status, libraryStatus);
            ranked.results = fallback.results;
            equalityCount  = fallback.results.size();
            otherCount     = 0;
            jitCount       = 0;
            layoutRuledOut
                = fallback.results.empty() && (layoutRuledOut || fallback.layoutRuledOut);
        }
        // Emptiness is the prebuilt walks only. A JIT hit must not clear the flag.
        ranked.layoutRuledOut = hipblaslt_jit::layoutRuledOutForQuery(
            layoutRuledOut, equalityCount, otherCount, jitCount);
        ranked.status = (ranked.results.empty() && libraryStatus != rocblaslt_status_success)
                            ? libraryStatus
                            : rocblaslt_status_success;
        return ranked;
    }

    rocblaslt_status noteLibraryStatus(rocblaslt_status status, rocblaslt_status& libraryStatus)
    {
        if(status == rocblaslt_status_invalid_pointer)
            return rocblaslt_status_success;
        if(status != rocblaslt_status_success && libraryStatus == rocblaslt_status_success)
            libraryStatus = status;
        return status;
    }
}

rocblaslt_status selectDefaultContractionAlgo(rocblaslt_handle                    handle,
                                              RocblasltContractionProblem const&  prob,
                                              std::shared_ptr<void>               gemmData,
                                              rocblaslt_matmul_heuristic_result&  result,
                                              int&                                count,
                                              SolutionLookup                      lookup,
                                              const TensileLite::ProblemOverride* tuningKey,
                                              bool*                               layoutRuledOut)
{
    const auto providerRows = bestSolutionRows(handle, prob, gemmData, prob.workspaceSize);
    // One slot: this fills a null-algo matmul, which asks for one algorithm.
    // getAllAlgos does not come here. It lists the prebuilt library for a
    // datatype through getAllSolutions on a dummy 1x1 problem, and does not
    // call the JIT ranker. Heuristic queries that ask for several algorithms
    // pass that count to rankJitHeuristic.
    const auto ranked
        = rankJitHeuristic(handle, &prob, prob.workspaceSize, 1, nullptr, 0, providerRows);
    if(!ranked.handled)
        return getBestSolutions(prob,
                                handle,
                                gemmData,
                                1,
                                &result,
                                &count,
                                prob.workspaceSize,
                                lookup,
                                tuningKey,
                                layoutRuledOut);
    count = ranked.results.empty() ? 0 : 1;
    if(count)
        result = ranked.results.front();
    if(layoutRuledOut)
        *layoutRuledOut = ranked.layoutRuledOut;
    return ranked.status;
}
#endif

extern "C" {

/********************************************************************************
 * \brief Create an emulation descriptor (internal rocblaslt implementation).
 *******************************************************************************/
rocblaslt_status rocblaslt_emulation_desc_create(hipblasLtEmulationDesc_t* desc)
{
    if(desc == nullptr)
        return rocblaslt_status_invalid_value;
    try
    {
        *desc = new hipblasLtEmulationDescriptor();
    }
    catch(...)
    {
        return rocblaslt_status_memory_error;
    }
    return rocblaslt_status_success;
}

rocblaslt_status rocblaslt_emulation_desc_destroy(hipblasLtEmulationDesc_t desc)
{
    delete desc; // delete nullptr is safe
    return rocblaslt_status_success;
}

rocblaslt_status rocblaslt_emulation_desc_set_attribute(hipblasLtEmulationDesc_t          desc,
                                                        hipblasLtEmulationDescAttributes_t attr,
                                                        const void*                        buf,
                                                        size_t                             sizeInBytes)
{
    if(desc == nullptr || buf == nullptr)
        return rocblaslt_status_invalid_value;
    switch(attr)
    {
    case HIPBLASLT_EMULATION_DESC_STRATEGY:
        if(sizeInBytes < sizeof(int32_t))
            return rocblaslt_status_invalid_value;
        {
            int32_t v = 0;
            memcpy(&v, buf, sizeof(int32_t));
            if(v < 0 || v > 2)
                return rocblaslt_status_invalid_value;
            desc->emulation_strategy = static_cast<rocblaslt_emulation_strategy>(v);
        }
        break;
    case HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT:
        if(sizeInBytes < sizeof(int32_t))
            return rocblaslt_status_invalid_value;
        {
            int32_t v = 0;
            memcpy(&v, buf, sizeof(int32_t));
            /* Bitmask (bit 0 = Inf, bit 1 = NaN); DEFAULT = 0xFFFF inherits
             * HIPBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK. Accept any 16-bit
             * mask like CUDA; bits beyond Inf/NaN are ignored by the emulation. */
            if(v < 0 || v > 0xFFFF)
                return rocblaslt_status_invalid_value;
            desc->emulation_sv_support = static_cast<uint32_t>(v);
        }
        break;
    /* Attributes 2, 4 and 5 are not used by the emulation yet.  Their values are
     * stored (without range checks) so Get returns what was set, and so future
     * use does not change the API behaviour. */
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL:
        if(sizeInBytes < sizeof(int32_t))
            return rocblaslt_status_invalid_value;
        memcpy(&desc->emulation_fixedpoint_mantissa_control, buf, sizeof(int32_t));
        break;
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET:
        if(sizeInBytes < sizeof(int32_t))
            return rocblaslt_status_invalid_value;
        memcpy(&desc->emulation_fixedpoint_mantissa_bit_offset, buf, sizeof(int32_t));
        break;
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER:
        /* The pointer value is stored as-is; it is never dereferenced. */
        if(sizeInBytes < sizeof(int32_t*))
            return rocblaslt_status_invalid_value;
        memcpy(&desc->emulation_fixedpoint_mantissa_bit_count_pointer, buf, sizeof(int32_t*));
        break;
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT:
        if(sizeInBytes < sizeof(int32_t))
            return rocblaslt_status_invalid_value;
        {
            int32_t v = 0;
            memcpy(&v, buf, sizeof(int32_t));
            if(v < 0 || v > 52)
                return rocblaslt_status_invalid_value;
            desc->emulation_fixedpoint_max_mantissa_bits = v;
        }
        break;
    default:
        return rocblaslt_status_invalid_value;
    }
    return rocblaslt_status_success;
}

rocblaslt_status rocblaslt_emulation_desc_get_attribute(hipblasLtEmulationDesc_t          desc,
                                                        hipblasLtEmulationDescAttributes_t attr,
                                                        void*                              buf,
                                                        size_t                             sizeInBytes,
                                                        size_t*                            sizeWritten)
{
    if(desc == nullptr || (sizeInBytes != 0 && buf == nullptr))
        return rocblaslt_status_invalid_value;
    const size_t required = (attr == HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER)
                                ? sizeof(int32_t*)
                                : sizeof(int32_t);
    if(sizeWritten)
        *sizeWritten = required;
    if(sizeInBytes < required)
        return rocblaslt_status_invalid_value;
    switch(attr)
    {
    case HIPBLASLT_EMULATION_DESC_STRATEGY:
        memcpy(buf, &desc->emulation_strategy, sizeof(int32_t));
        break;
    case HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT:
        memcpy(buf, &desc->emulation_sv_support, sizeof(int32_t));
        break;
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT:
        memcpy(buf, &desc->emulation_fixedpoint_max_mantissa_bits, sizeof(int32_t));
        break;
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL:
        memcpy(buf, &desc->emulation_fixedpoint_mantissa_control, sizeof(int32_t));
        break;
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET:
        memcpy(buf, &desc->emulation_fixedpoint_mantissa_bit_offset, sizeof(int32_t));
        break;
    case HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER:
        memcpy(buf, &desc->emulation_fixedpoint_mantissa_bit_count_pointer, sizeof(int32_t*));
        break;
    default:
        return rocblaslt_status_invalid_value;
    }
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief rocblaslt_handle is a structure holding the rocblaslt library context.
 * It must be initialized using rocblaslt_create()
 * and the returned handle must be passed
 * to all subsequent library function calls.
 * It should be destroyed at the end using rocblaslt_destroy().
 *******************************************************************************/
rocblaslt_status rocblaslt_create(rocblaslt_handle* handle)
{
    // Check if handle is valid
    if(handle == nullptr)
    {
        log_error(__func__, "invalid handle pointer", handle);
        return rocblaslt_status_invalid_value;
    }
    else
    {
        *handle = nullptr;
        // Allocate
        try
        {
            *handle = new _rocblaslt_handle();
            log_api(__func__, "handle[out]", *handle);
        }
        catch(const rocblaslt_status& status)
        {
            return status;
        }
        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief destroy handle
 *******************************************************************************/
rocblaslt_status rocblaslt_destroy(const rocblaslt_handle handle)
{
    if(handle == nullptr)
    {
        log_error(__func__, "handle", handle);
        return rocblaslt_status_invalid_value;
    }
    log_api(__func__, "handle", handle);
// Destruct
#ifdef HIPBLASLT_USE_ROCROLLER
    if(handle->rocroller_handle)
        rocroller_destroy_handle(handle->rocroller_handle);
#endif
    try
    {
        delete handle;
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief Set the handle-level SM-count-target override.
 *******************************************************************************/
rocblaslt_status rocblaslt_set_sm_count_target(rocblaslt_handle handle,
                                               int32_t          sm_count_target)
{
    if(handle == nullptr)
    {
        log_error(__func__, "handle", handle);
        return rocblaslt_status_invalid_handle;
    }
    if(sm_count_target < 0)
    {
        log_error(__func__, "negative sm_count_target", sm_count_target);
        return rocblaslt_status_invalid_value;
    }
    log_api(__func__, "handle", handle, "sm_count_target", sm_count_target);
    handle->sm_count_target = sm_count_target;
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief Get the handle-level SM-count-target override.
 *******************************************************************************/
rocblaslt_status rocblaslt_get_sm_count_target(rocblaslt_handle handle,
                                               int32_t*         sm_count_target)
{
    if(handle == nullptr)
    {
        log_error(__func__, "handle", handle);
        return rocblaslt_status_invalid_handle;
    }
    if(sm_count_target == nullptr)
    {
        log_error(__func__, "sm_count_target", sm_count_target);
        return rocblaslt_status_invalid_value;
    }
    *sm_count_target = handle->sm_count_target;
    log_api(__func__, "handle", handle, "sm_count_target", *sm_count_target);
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief Set the handle-level uniform-summation-order request.
 *******************************************************************************/
rocblaslt_status rocblaslt_set_uniform_summation_order(rocblaslt_handle handle,
                                                       int32_t          uniform_summation_order)
{
    if(handle == nullptr)
    {
        log_error(__func__, "handle", handle);
        return rocblaslt_status_invalid_handle;
    }
    if(uniform_summation_order < 0 || uniform_summation_order > 1)
    {
        log_error(__func__, "invalid uniform_summation_order", uniform_summation_order);
        return rocblaslt_status_invalid_value;
    }
    log_api(__func__, "handle", handle, "uniform_summation_order", uniform_summation_order);
    handle->uniform_summation_order = uniform_summation_order;
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief Get the handle-level uniform-summation-order request.
 *******************************************************************************/
rocblaslt_status rocblaslt_get_uniform_summation_order(rocblaslt_handle handle,
                                                       int32_t*         uniform_summation_order)
{
    if(handle == nullptr)
    {
        log_error(__func__, "handle", handle);
        return rocblaslt_status_invalid_handle;
    }
    if(uniform_summation_order == nullptr)
    {
        log_error(__func__, "uniform_summation_order", uniform_summation_order);
        return rocblaslt_status_invalid_value;
    }
    *uniform_summation_order = handle->uniform_summation_order;
    log_api(__func__, "handle", handle, "uniform_summation_order", *uniform_summation_order);
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief rocblaslt_matrix_layout is a structure holding the rocblaslt matrix
 * content. It must be initialized using rocblaslt_matrix_layout_create()
 * and the retured handle must be passed
 * to all subsequent library function calls that involve the matrix.
 * It should be destroyed at the end using rocblaslt_matrix_layout_destroy().
 *******************************************************************************/
rocblaslt_status rocblaslt_matrix_layout_create(rocblaslt_matrix_layout* matDescr,
                                                hipDataType              valueType,
                                                uint64_t                 rows,
                                                uint64_t                 cols,
                                                int64_t                  ld)
{
    // Check if matDescr is valid
    if(matDescr == nullptr)
    {
        log_error(__func__, "invalid matDescr pointer", matDescr);
        return rocblaslt_status_invalid_pointer;
    }
    else
    {
        *matDescr = nullptr;
        // Allocate
        try
        {
            *matDescr         = new _rocblaslt_matrix_layout();
            (*matDescr)->m    = rows;
            (*matDescr)->n    = cols;
            (*matDescr)->ld   = ld;
            (*matDescr)->type = valueType;
            log_api(__func__,
                    "matLayout[out]",
                    matDescr,
                    "type",
                    hipDataType_to_string(valueType),
                    "rows",
                    rows,
                    "cols",
                    cols,
                    "ld",
                    ld);
        }
        catch(const rocblaslt_status& status)
        {
            return status;
        }
        return rocblaslt_status_success;
    }
}

rocblaslt_status rocblaslt_grouped_matrix_layout_create(rocblaslt_matrix_layout* matDescr,
                                                        hipDataType              valueType,
                                                        int                      groupCount,
                                                        const void*              rowsArray,
                                                        const void*              colsArray,
                                                        const void*              ldArray)
{
    if(matDescr == nullptr)
    {
        log_error(__func__, "invalid matDescr pointer", matDescr);
        return rocblaslt_status_invalid_pointer;
    }
    *matDescr = nullptr;
    if(groupCount < 0)
    {
        log_error(__func__, "invalid groupCount", groupCount);
        return rocblaslt_status_invalid_value;
    }
    try
    {
        *matDescr               = new _rocblaslt_matrix_layout();
        (*matDescr)->type       = valueType;
        (*matDescr)->batch_mode = HIPBLASLT_BATCH_MODE_GROUPED;
        (*matDescr)->group_count = groupCount;
        (*matDescr)->rows_array  = rowsArray;
        (*matDescr)->cols_array  = colsArray;
        (*matDescr)->ld_array    = ldArray;
        log_api(__func__,
                "matLayout[out]",
                matDescr,
                "type",
                hipDataType_to_string(valueType),
                "groupCount",
                groupCount,
                "rowsArray",
                rowsArray,
                "colsArray",
                colsArray,
                "ldArray",
                ldArray);
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief destroy matrix descriptor
 *******************************************************************************/
rocblaslt_status rocblaslt_matrix_layout_destroy(const rocblaslt_matrix_layout matDescr)
{
    if(matDescr == nullptr)
    {
        log_error(__func__, "matDescr", matDescr);
        return rocblaslt_status_invalid_pointer;
    }
    log_api(__func__, "matLayout", matDescr);
    // Destruct
    try
    {
        delete matDescr;
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief sets the value of the specified attribute belonging to matrix
 *descriptor.
 *******************************************************************************/
rocblaslt_status rocblaslt_matrix_layout_set_attribute(rocblaslt_matrix_layout           matLayout,
                                                       rocblaslt_matrix_layout_attribute attr,
                                                       const void*                       buf,
                                                       size_t sizeInBytes)
{
    // Check if matLayout is valid
    if(matLayout == nullptr)
    {
        log_error(__func__, "invalid matLayout pointer", matLayout);
        return rocblaslt_status_invalid_handle;
    }
    else if(buf == nullptr)
    {
        log_error(__func__, "invalid buf pointer", buf);
        return rocblaslt_status_invalid_pointer;
    }
    else if(sizeInBytes <= 0)
    {
        log_error(__func__, "invalid buf size", sizeInBytes);
        return rocblaslt_status_invalid_value;
    }
    else
    {
        // Allocate
        try
        {
            switch(attr)
            {
            case ROCBLASLT_MATRIX_LAYOUT_BATCH_COUNT:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matLayout->batch_count, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
                if(sizeof(int64_t) <= sizeInBytes)
                    memcpy(&matLayout->batch_stride, buf, sizeof(int64_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_TYPE:
                if(sizeof(uint32_t) <= sizeInBytes)
                    memcpy(&matLayout->type, buf, sizeof(uint32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_ORDER:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matLayout->order, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_ROWS:
                if(sizeof(uint64_t) <= sizeInBytes)
                    memcpy(&matLayout->m, buf, sizeof(uint64_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_COLS:
                if(sizeof(uint64_t) <= sizeInBytes)
                    memcpy(&matLayout->n, buf, sizeof(uint64_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_LD:
                if(sizeof(int64_t) <= sizeInBytes)
                    memcpy(&matLayout->ld, buf, sizeof(int64_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_BATCH_MODE:
                if(sizeof(int32_t) <= sizeInBytes)
                {
                    int32_t mode = 0;
                    memcpy(&mode, buf, sizeof(int32_t));
                    if(mode != HIPBLASLT_BATCH_MODE_STRIDED
                       && mode != HIPBLASLT_BATCH_MODE_POINTER_ARRAY
                       && mode != HIPBLASLT_BATCH_MODE_GROUPED)
                    {
                        log_error(__func__, "invalid batch mode", mode);
                        return rocblaslt_status_invalid_value;
                    }
                    // Grouped layouts come only from rocblaslt_grouped_matrix_layout_create.
                    if((mode == HIPBLASLT_BATCH_MODE_GROUPED)
                       != (matLayout->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED))
                    {
                        log_error(__func__, "batch mode cannot switch to or from grouped", mode);
                        return rocblaslt_status_invalid_value;
                    }
                    matLayout->batch_mode = static_cast<hipblasLtBatchMode_t>(mode);
                }
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATRIX_LAYOUT_OFFSET:
                if(sizeof(int64_t) <= sizeInBytes)
                    memcpy(&matLayout->batch_offset, buf, sizeof(int64_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY:
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY:
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY:
            {
                if(matLayout->batch_mode != HIPBLASLT_BATCH_MODE_GROUPED)
                {
                    log_error(__func__, "attribute requires a grouped layout", attr);
                    return rocblaslt_status_invalid_value;
                }
                if(sizeInBytes < sizeof(const void*))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                const void** dst = attr == ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY
                                       ? &matLayout->rows_array
                                   : attr == ROCBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY
                                       ? &matLayout->cols_array
                                       : &matLayout->ld_array;
                memcpy(dst, buf, sizeof(const void*));
                break;
            }
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH:
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH:
            {
                if(matLayout->batch_mode != HIPBLASLT_BATCH_MODE_GROUPED)
                {
                    log_error(__func__, "attribute requires a grouped layout", attr);
                    return rocblaslt_status_invalid_value;
                }
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                int32_t width = 0;
                memcpy(&width, buf, sizeof(int32_t));
                if(width != HIPBLASLT_INTEGER_WIDTH_32 && width != HIPBLASLT_INTEGER_WIDTH_64)
                {
                    log_error(__func__, "integer width must be HIPBLASLT_INTEGER_WIDTH_32 or HIPBLASLT_INTEGER_WIDTH_64", width);
                    return rocblaslt_status_invalid_value;
                }
                if(attr == ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH)
                    matLayout->rows_cols_int_width = width;
                else
                    matLayout->ld_int_width = width;
                break;
            }
            default:
                log_error(__func__, "invalid attribute", attr);
                return rocblaslt_status_invalid_value;
            }
            log_api(__func__,
                    "matLayout",
                    matLayout,
                    "attr",
                    rocblaslt_matrix_layout_attributes_to_string(attr),
                    "buf",
                    buf,
                    "sizeInBytes",
                    sizeInBytes,
                    "bufData",
                    (void*)(intptr_t)(*(int32_t*)buf));
        }
        catch(const rocblaslt_status& status)
        {
            return status;
        }
        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief Get the value of the specified attribute belonging to matrix
 *descriptor such as number of batches and their stride.
 *******************************************************************************/
rocblaslt_status rocblaslt_matrix_layout_get_attribute(rocblaslt_matrix_layout           matLayout,
                                                       rocblaslt_matrix_layout_attribute attr,
                                                       void*                             buf,
                                                       size_t  sizeInBytes,
                                                       size_t* sizeWritten)

{
    if(matLayout == nullptr)
    {
        log_error(__func__, "invalid matLayout pointer", matLayout);
        return rocblaslt_status_invalid_handle;
    }
    else if(sizeInBytes == 0 && sizeWritten == nullptr)
    {
        log_error(__func__, "invalid pointer: sizeWritten can't be nullptr if sizeInBytes is 0");
        return rocblaslt_status_invalid_pointer;
    }
    else if(sizeInBytes != 0 && buf == nullptr)
    {
        log_error(__func__, "invalid pointer: buf can't be nullptr if sizeInBytes isn't 0");
        return rocblaslt_status_invalid_pointer;
    }
    else
    {
        try
        {
            switch(attr)
            {
            case ROCBLASLT_MATRIX_LAYOUT_BATCH_COUNT:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->batch_count, sizeof(int32_t));
                break;
            case ROCBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
                if(sizeWritten)
                    *sizeWritten = sizeof(int64_t);
                if(sizeInBytes < sizeof(int64_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->batch_stride, sizeof(int64_t));
                break;
            case ROCBLASLT_MATRIX_LAYOUT_TYPE:
                if(sizeWritten)
                    *sizeWritten = sizeof(uint32_t);
                if(sizeInBytes < sizeof(uint32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->type, sizeof(uint32_t));
                break;
            case ROCBLASLT_MATRIX_LAYOUT_ORDER:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->order, sizeof(int32_t));
                break;
            case ROCBLASLT_MATRIX_LAYOUT_ROWS:
                if(sizeWritten)
                    *sizeWritten = sizeof(uint64_t);
                if(sizeInBytes < sizeof(uint64_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->m, sizeof(uint64_t));
                break;
            case ROCBLASLT_MATRIX_LAYOUT_COLS:
                if(sizeWritten)
                    *sizeWritten = sizeof(uint64_t);
                if(sizeInBytes < sizeof(uint64_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->n, sizeof(uint64_t));
                break;
            case ROCBLASLT_MATRIX_LAYOUT_LD:
                if(sizeWritten)
                    *sizeWritten = sizeof(int64_t);
                if(sizeInBytes < sizeof(int64_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->ld, sizeof(int64_t));
                break;
            case ROCBLASLT_MATRIX_LAYOUT_BATCH_MODE:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);       
                if(sizeInBytes != sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->batch_mode, sizeof(int32_t));                         
                break;                
            case ROCBLASLT_MATRIX_LAYOUT_OFFSET:
                if(sizeWritten)
                    *sizeWritten = sizeof(int64_t);
                if(sizeInBytes < sizeof(int64_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matLayout->batch_offset, sizeof(int64_t));
                break;
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY:
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY:
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY:
            {
                if(sizeWritten)
                    *sizeWritten = sizeof(const void*);
                if(sizeInBytes < sizeof(const void*))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                const void* src = attr == ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY
                                      ? matLayout->rows_array
                                  : attr == ROCBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY
                                      ? matLayout->cols_array
                                      : matLayout->ld_array;
                memcpy(buf, &src, sizeof(const void*));
                break;
            }
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH:
            case ROCBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf,
                       attr == ROCBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH
                           ? &matLayout->ld_int_width
                           : &matLayout->rows_cols_int_width,
                       sizeof(int32_t));
                break;
            default:
                log_error(__func__, "invalid attribute", attr);
                return rocblaslt_status_invalid_value;
            }
            log_api(__func__,
                    "matLayout",
                    matLayout,
                    "attr",
                    rocblaslt_matrix_layout_attributes_to_string(attr),
                    "buf",
                    buf,
                    "sizeInBytes",
                    sizeInBytes,
                    "bufData[out]",
                    (void*)(intptr_t)(*(int32_t*)buf));
        }
        catch(const rocblaslt_status& status)
        {
            return status;
        }
        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief
 *******************************************************************************/
rocblaslt_status rocblaslt_matmul_desc_create(rocblaslt_matmul_desc* matmulDesc,
                                              rocblaslt_compute_type computeType,
                                              hipDataType            scaleType)
{
    // Check if matmulDesc is valid
    if(matmulDesc == nullptr)
    {
        log_error(__func__, "invalid matmulDescr pointer", matmulDesc);
        return rocblaslt_status_invalid_pointer;
    }
    else
    {
        *matmulDesc = nullptr;
        // Allocate
        try
        {
            switch(computeType)
            {
            case rocblaslt_compute_f16:
            case rocblaslt_compute_f32:
            case rocblaslt_compute_f32_fast_xf32:
            case rocblaslt_compute_f64:
            case rocblaslt_compute_i32:
            case rocblaslt_compute_f32_fast_f16:
            case rocblaslt_compute_f32_fast_bf16:
            case rocblaslt_compute_f32_fast_f8_fnuz:
            case rocblaslt_compute_f32_fast_bf8_fnuz:
            case rocblaslt_compute_f32_fast_f8bf8_fnuz:
            case rocblaslt_compute_f32_fast_bf8f8_fnuz:
            case rocblaslt_compute_f32_fast_f8:
            case rocblaslt_compute_f32_fast_bf8:
            case rocblaslt_compute_f32_fast_f8bf8:
            case rocblaslt_compute_f32_fast_bf8f8:
            case rocblaslt_compute_f64_emulated_fixedpoint:
            case rocblaslt_compute_f32_emulated_fixedpoint:
                break;
            default:
                log_error(__func__, "invalid compute type", computeType);
                throw rocblaslt_status_invalid_value;
            }

            if(scaleType != HIP_R_32F && scaleType != HIP_R_64F && scaleType != HIP_R_32I && scaleType != HIP_R_16F && scaleType != HIP_C_32F && scaleType != HIP_C_64F)
            {
                log_error(__func__, "invalid scale type", scaleType);
                throw rocblaslt_status_invalid_value;
            }

            *matmulDesc = new _rocblaslt_matmul_desc();

            (*matmulDesc)->compute_type          = computeType;
            (*matmulDesc)->compute_type_original = computeType;
            (*matmulDesc)->scale_type            = scaleType;
            /* Fixed-point emulated compute types initialize the Tensile gemm data
             * with their native compute type (used for the non-emulated fallback). */
            const rocblaslt_compute_type computeTypeNative
                = fixedPointEmulationNativeComputeType(computeType);
            auto computeTypeInit = computeTypeNative == rocblaslt_compute_f32_fast_xf32
                                       ? rocblaslt_compute_f32
                                       : computeTypeNative;
            auto dataType                        = HIP_R_32F;
            if(computeTypeInit == rocblaslt_compute_f64)
                dataType = HIP_R_64F;
            else if(computeType == rocblaslt_compute_i32)
                dataType = HIP_R_32I;

            initTensileGemmData(nullptr,
                                rocblaslt::RocGemmType::ROCBLASLT_GEMM,
                                HIPBLAS_OP_N,
                                HIPBLAS_OP_N,
                                dataType,
                                dataType,
                                dataType,
                                dataType,
                                computeTypeInit,
                                0,
                                (*matmulDesc)->m_data);

            log_api(__func__,
                    "matmulDesc[out]",
                    matmulDesc,
                    "computeType",
                    rocblaslt_compute_type_to_string(computeType),
                    "scaleType",
                    hipDataType_to_string(scaleType));
        }
        catch(const rocblaslt_status& status)
        {
            return status;
        }

        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief destroy matrix multiplication descriptor
 *******************************************************************************/
rocblaslt_status rocblaslt_matmul_desc_destroy(const rocblaslt_matmul_desc matmulDesc)
{
    if(matmulDesc == nullptr)
    {
        log_error(__func__, "invalid matmulDescr pointer", matmulDesc);
        return rocblaslt_status_invalid_pointer;
    }
    log_api(__func__, "matmulDesc", matmulDesc);

    // Destruct
    try
    {
        delete matmulDesc;
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

rocblaslt_compute_type _matmul_desc_determine_compute_type(rocblaslt_matmul_desc matmulDesc)
{
    if(matmulDesc->compute_type_original == rocblaslt_compute_f32)
    {
        auto tciA = matmulDesc->compute_input_typeA;
        auto tciB = matmulDesc->compute_input_typeB;
        if(tciA == tciB && tciA == HIP_R_16F)
            return rocblaslt_compute_f32_fast_f16;
        else if(tciA == tciB && tciA == HIP_R_16BF)
            return rocblaslt_compute_f32_fast_bf16;
        else if(tciA == tciB && tciA == HIP_R_8F_E4M3_FNUZ)
            return rocblaslt_compute_f32_fast_f8_fnuz;
        else if(tciA == tciB && tciA == HIP_R_8F_E5M2_FNUZ)
            return rocblaslt_compute_f32_fast_bf8_fnuz;
        else if(tciA == HIP_R_8F_E4M3_FNUZ && tciB == HIP_R_8F_E5M2_FNUZ)
            return rocblaslt_compute_f32_fast_f8bf8_fnuz;
        else if(tciA == HIP_R_8F_E5M2_FNUZ && tciB == HIP_R_8F_E4M3_FNUZ)
            return rocblaslt_compute_f32_fast_bf8f8_fnuz;
        else if(tciA == tciB && tciA == HIP_R_8F_E4M3)
            return rocblaslt_compute_f32_fast_f8;
        else if(tciA == tciB && tciA == HIP_R_8F_E5M2)
            return rocblaslt_compute_f32_fast_bf8;
        else if(tciA == HIP_R_8F_E4M3 && tciB == HIP_R_8F_E5M2)
            return rocblaslt_compute_f32_fast_f8bf8;
        else if(tciA == HIP_R_8F_E5M2 && tciB == HIP_R_8F_E4M3)
            return rocblaslt_compute_f32_fast_bf8f8;
    }
    return matmulDesc->compute_type_original;
}

/********************************************************************************
 * \brief sets the value of the specified attribute belonging to matrix
 *multiplication descriptor.
 *******************************************************************************/
rocblaslt_status rocblaslt_matmul_desc_set_attribute(rocblaslt_matmul_desc            matmulDesc,
                                                     rocblaslt_matmul_desc_attributes matmulAttr,
                                                     const void*                      buf,
                                                     size_t                           sizeInBytes)
{
    // Check if matmulDesc is valid
    if(matmulDesc == nullptr)
    {
        log_error(__func__, "invalid matmulDescr pointer", matmulDesc);
        return rocblaslt_status_invalid_handle;
    }
    else if(buf == nullptr)
    {
        log_error(__func__, "invalid buf pointer", buf);
        return rocblaslt_status_invalid_pointer;
    }
    else if(sizeInBytes <= 0)
    {
        log_error(__func__, "invalid buf size", sizeInBytes);
        return rocblaslt_status_invalid_value;
    }
    else
    {
        // Allocate
        try
        {
            switch(matmulAttr)
            {
            case ROCBLASLT_MATMUL_DESC_TRANSA:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matmulDesc->op_A, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_TRANSB:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matmulDesc->op_B, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matmulDesc->epilogue, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_BIAS_POINTER:
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->bias, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_A_SCALE_POINTER:
                if(matmulDesc->scaleAType == RocblasltContractionProblem::ScalingFormat::None)
                {
                    matmulDesc->scaleAType = RocblasltContractionProblem::ScalingFormat::Scalar;
                }
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->scaleA, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid scaleA buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_A_SCALE_MODE:
                if(sizeof(hipblasLtMatmulMatrixScale_t) <= sizeInBytes)
                {
                    hipblasLtMatmulMatrixScale_t mode;
                    memcpy(&mode, buf, sizeof(hipblasLtMatmulMatrixScale_t));
                    switch(mode)
                    {
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_BF16;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_64_BF16;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_128_BF16;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_ZP_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_ZP_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_ZP_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_F16;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_64_F16;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_128_F16;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_ZP_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_ZP_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_ZP_EXT:
                        matmulDesc->scaleAType
                            = RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F:
                        matmulDesc->scaleAType = RocblasltContractionProblem::ScalingFormat::Scalar;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F:
                        matmulDesc->scaleAType = RocblasltContractionProblem::ScalingFormat::Vector;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F:
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F:
                    default:
                        log_error(__func__, "invalid A scale mode: ", mode);
                        return rocblaslt_status_invalid_value;
                    }
                }
                else
                {
                    log_error(__func__, "invalid A scale mode buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_B_SCALE_POINTER:
                if(matmulDesc->scaleBType == RocblasltContractionProblem::ScalingFormat::None)
                {
                    matmulDesc->scaleBType = RocblasltContractionProblem::ScalingFormat::Scalar;
                }
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->scaleB, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid scaleB buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_B_SCALE_MODE:
                if(sizeof(hipblasLtMatmulMatrixScale_t) <= sizeInBytes)
                {
                    hipblasLtMatmulMatrixScale_t mode;
                    memcpy(&mode, buf, sizeof(hipblasLtMatmulMatrixScale_t));
                    switch(mode)
                    {
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT:
                        matmulDesc->scaleBType
                            = RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F:
                        matmulDesc->scaleBType = RocblasltContractionProblem::ScalingFormat::Scalar;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F:
                        matmulDesc->scaleBType = RocblasltContractionProblem::ScalingFormat::Vector;
                        break;
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F:
                    case HIPBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F:
                    default:
                        log_error(__func__, "invalid B scale mode: ", mode);
                        return rocblaslt_status_invalid_value;
                    }
                }
                else
                {
                    log_error(__func__, "invalid B scale mode buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_C_SCALE_POINTER:
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->scaleC, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid scaleC buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_D_SCALE_POINTER:
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->scaleD, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid scaleD buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER:
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->scaleE, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid scaleAux buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_POINTER_MODE:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matmulDesc->pointermode, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid pointermode buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_BIAS_DATA_TYPE:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matmulDesc->bias_type, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER:
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->e, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid e buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD:
                if(sizeof(int64_t) <= sizeInBytes)
                    memcpy(&matmulDesc->lde, buf, sizeof(int64_t));
                else
                {
                    log_error(__func__, "invalid lde buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE:
                if(sizeof(int64_t) <= sizeInBytes)
                    memcpy(&matmulDesc->stride_e, buf, sizeof(int64_t));
                else
                {
                    log_error(__func__, "invalid stride_e buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_AMAX_D_POINTER:
                if(sizeof(void*) <= sizeInBytes)
                    memcpy(&matmulDesc->amaxD, buf, sizeof(void*));
                else
                {
                    log_error(__func__, "invalid amax buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE:
                if(sizeof(int32_t) <= sizeInBytes)
                    memcpy(&matmulDesc->aux_type, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE:
                if((sizeof(int32_t) <= sizeInBytes) && (*(int32_t*)buf >= 0))
                    memcpy(&matmulDesc->bias_stride, buf, sizeof(int32_t));
                else
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;                
            case ROCBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT:
                if(sizeof(int32_t) <= sizeInBytes)
                {
                    memcpy(&matmulDesc->compute_input_typeA, buf, sizeof(int32_t));
                    matmulDesc->compute_type = _matmul_desc_determine_compute_type(matmulDesc);
                }
                else
                {
                    log_error(__func__, "invalid compute_input_typeA buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT:
                if(sizeof(int32_t) <= sizeInBytes)
                {
                    memcpy(&matmulDesc->compute_input_typeB, buf, sizeof(int32_t));
                    matmulDesc->compute_type = _matmul_desc_determine_compute_type(matmulDesc);
                }
                else
                {
                    log_error(__func__, "invalid compute_input_typeB buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT:
                if(sizeof(float) <= sizeInBytes)
                    memcpy(&matmulDesc->act0, buf, sizeof(float));
                else
                {
                    log_error(__func__, "invalid act arg0 buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT:
                if(sizeof(float) <= sizeInBytes)
                    memcpy(&matmulDesc->act1, buf, sizeof(float));
                else
                {
                    log_error(__func__, "invalid act arg1 buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_SM_COUNT_TARGET:
                if(sizeof(int32_t) <= sizeInBytes)
                {
                    int32_t requested = 0;
                    memcpy(&requested, buf, sizeof(int32_t));
                    // 0 means "all CUs"; negative values are rejected.
                    if(requested < 0)
                    {
                        log_error(__func__, "negative sm_count_target", requested);
                        return rocblaslt_status_invalid_value;
                    }
                    matmulDesc->sm_count_target = requested;
                }
                else
                {
                    log_error(__func__, "invalid sm_count_target buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE:
            case ROCBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE:
            {
                if(sizeInBytes < sizeof(int64_t))
                {
                    log_error(__func__, "invalid batch stride buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                int64_t stride = 0;
                memcpy(&stride, buf, sizeof(int64_t));
                if(stride != 0 && stride != 1)
                {
                    log_error(__func__, "alpha/beta batch stride must be 0 or 1", stride);
                    return rocblaslt_status_invalid_value;
                }
                if(matmulAttr == ROCBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE)
                    matmulDesc->alpha_batch_stride = stride;
                else
                    matmulDesc->beta_batch_stride = stride;
                break;
            }
            case ROCBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT:
                if(sizeof(int32_t) <= sizeInBytes)
                {
                    int32_t requested = 0;
                    memcpy(&requested, buf, sizeof(int32_t));
                    if(requested < 0 || requested > 2)
                    {
                        log_error(__func__,
                                  "invalid streamk_tile_scheduling_ext mode value",
                                  requested);
                        return rocblaslt_status_invalid_value;
                    }
                    matmulDesc->streamk_tile_scheduling_ext = requested;
                }
                else
                {
                    log_error(__func__,
                              "invalid streamk_tile_scheduling_ext buf size",
                              sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT:
                if(sizeof(int32_t) <= sizeInBytes)
                {
                    int32_t requested = 0;
                    memcpy(&requested, buf, sizeof(int32_t));
                    if(requested < 0 || requested >= HIPBLASLT_INT4_ENCODING_END_EXT)
                    {
                        log_error(__func__, "invalid int4_encoding_a value", requested);
                        return rocblaslt_status_invalid_value;
                    }
                    matmulDesc->int4_encoding_a_ext = requested;
                }
                else
                {
                    log_error(__func__, "invalid int4_encoding_a buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT:
                if(sizeof(int32_t) <= sizeInBytes)
                {
                    int32_t requested = 0;
                    memcpy(&requested, buf, sizeof(int32_t));
                    if(requested < -1 || requested > 1)
                    {
                        log_error(__func__,
                                  "invalid uniform_summation_order value",
                                  requested);
                        return rocblaslt_status_invalid_value;
                    }
                    matmulDesc->uniform_summation_order = requested;
                }
                else
                {
                    log_error(__func__, "invalid uniform_summation_order buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
            case ROCBLASLT_MATMUL_DESC_FUSED_EPILOGUE:
                // Stored as a non-owning handle. The stage-level validation lives in the
                // hipBLASLt C-API layer, which is where the descriptor's contents are visible.
                if(sizeof(const hipblasLtFusionDescriptor*) <= sizeInBytes)
                {
                    const hipblasLtFusionDescriptor* fused = nullptr;
                    memcpy(&fused, buf, sizeof(fused));
                    matmulDesc->fused_epilogue = fused;
                }
                else
                {
                    log_error(__func__, "invalid fused_epilogue buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            case ROCBLASLT_MATMUL_DESC_FUSED_PROLOGUE:
                if(sizeof(const hipblasLtFusionDescriptor*) <= sizeInBytes)
                {
                    const hipblasLtFusionDescriptor* fused = nullptr;
                    memcpy(&fused, buf, sizeof(fused));
                    matmulDesc->fused_prologue = fused;
                }
                else
                {
                    log_error(__func__, "invalid fused_prologue buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
#endif
            case ROCBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR:
                // Stored as a non-owning pointer. The caller's hipblasLtEmulationDesc_t
                // must outlive every matmul call that uses this descriptor.
                if(sizeof(hipblasLtEmulationDesc_t) <= sizeInBytes)
                {
                    hipblasLtEmulationDesc_t emul = nullptr;
                    memcpy(&emul, buf, sizeof(hipblasLtEmulationDesc_t));
                    matmulDesc->emulation_desc = emul;
                }
                else
                {
                    log_error(__func__, "invalid emulation_desc buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                break;
            default:
                log_error(__func__, "invalid attribute", matmulAttr);
                return rocblaslt_status_invalid_value;
            }
            log_api(__func__,
                    "matmulDesc",
                    matmulDesc,
                    "attr",
                    rocblaslt_matmul_desc_attributes_to_string(matmulAttr),
                    "buf",
                    buf,
                    "sizeInBytes",
                    sizeInBytes,
                    "bufData",
                    (void*)(uintptr_t)(*(uint32_t*)buf));
        }
        catch(const rocblaslt_status& status)
        {
            return status;
        }
        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief sets the value of the specified attribute belonging to matrix
 *descriptor such as number of batches and their stride.
 *******************************************************************************/
rocblaslt_status rocblaslt_matmul_desc_get_attribute(rocblaslt_matmul_desc            matmulDesc,
                                                     rocblaslt_matmul_desc_attributes matmulAttr,
                                                     void*                            buf,
                                                     size_t                           sizeInBytes,
                                                     size_t*                          sizeWritten)

{
    // Check if matmulDesc is valid
    if(matmulDesc == nullptr)
    {
        log_error(__func__, "invalid matmulDescr pointer", matmulDesc);
        return rocblaslt_status_invalid_handle;
    }
    else if(sizeInBytes == 0 && sizeWritten == nullptr)
    {
        log_error(__func__, "invalid pointer: sizeWritten can't be nullptr if sizeInBytes is 0");
        return rocblaslt_status_invalid_pointer;
    }
    else if(sizeInBytes != 0 && buf == nullptr)
    {
        log_error(__func__, "invalid pointer: buf can't be nullptr if sizeInBytes isn't 0");
        return rocblaslt_status_invalid_pointer;
    }
    else
    {
        try
        {
            switch(matmulAttr)
            {
            case ROCBLASLT_MATMUL_DESC_TRANSA:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->op_A, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_TRANSB:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->op_B, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->epilogue, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_BIAS_POINTER:
                if(sizeWritten)
                    *sizeWritten = sizeof(void*);
                if(sizeInBytes < sizeof(void*))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->bias, sizeof(void*));
                break;
            case ROCBLASLT_MATMUL_DESC_A_SCALE_POINTER:
                if(sizeWritten)
                    *sizeWritten = sizeof(void*);
                if(sizeInBytes < sizeof(void*))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->scaleA, sizeof(void*));
                break;
            case ROCBLASLT_MATMUL_DESC_A_SCALE_MODE: //TODO: May need to handle default value too.
                if(sizeWritten)
                    *sizeWritten = sizeof(uint32_t);
                if(sizeInBytes < sizeof(uint32_t))
                {
                    log_error(__func__, "invalid scale block A scale mode size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                else
                {
                    hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                    if(matmulDesc->scaleAType
                       == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                    }
                    else if(matmulDesc->scaleAType
                       == RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT;
                    }
                    else if(matmulDesc->scaleAType
                       == RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_BF16)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_64_BF16)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_128_BF16)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_BF16_ZP)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_ZP_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_64_BF16_ZP)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16BF_ZP_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_128_BF16_ZP)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16BF_ZP_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_F16)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_64_F16)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_128_F16)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_F16_ZP)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_ZP_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_64_F16_ZP)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC64_16F_ZP_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Block_128_F16_ZP)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_ZP_EXT;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Scalar)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                    }
                    else if(matmulDesc->scaleAType
                            == RocblasltContractionProblem::ScalingFormat::Vector)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
                    }
                    else
                    {
                        log_error(__func__, "invalid A scale mode", mode);
                        return rocblaslt_status_invalid_value;
                    }
                    memcpy(buf, &mode, sizeof(uint32_t));
                }
                break;
            case ROCBLASLT_MATMUL_DESC_B_SCALE_POINTER:
                if(sizeWritten)
                    *sizeWritten = sizeof(void*);
                if(sizeInBytes < sizeof(void*))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->scaleB, sizeof(void*));
                break;
            case ROCBLASLT_MATMUL_DESC_B_SCALE_MODE: //TODO: May need to handle default value too.
                if(sizeWritten)
                    *sizeWritten = sizeof(uint32_t);
                if(sizeInBytes < sizeof(uint32_t))
                {
                    log_error(__func__, "invalid scale block B scale mode size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                else
                {
                    hipblasLtMatmulMatrixScale_t mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                    if(matmulDesc->scaleBType
                       == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Block_16_UE4M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                    }
                    else if(matmulDesc->scaleBType
                       == RocblasltContractionProblem::ScalingFormat::Block_16_UE8M0)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE8M0_EXT;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_UE4M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE4M3_EXT;
                    }
                    else if(matmulDesc->scaleBType
                       == RocblasltContractionProblem::ScalingFormat::Block_32_UE5M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE5M3_EXT;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Block_16_UE5M3)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE5M3_EXT;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_128_4_EXT)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Block_128_UE8M0)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Scalar)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
                    }
                    else if(matmulDesc->scaleBType
                            == RocblasltContractionProblem::ScalingFormat::Vector)
                    {
                        mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
                    }
                    else
                    {
                        log_error(__func__, "invalid B scale mode", mode);
                        return rocblaslt_status_invalid_value;
                    }
                    memcpy(buf, &mode, sizeof(uint32_t));
                }
                break;
            case ROCBLASLT_MATMUL_DESC_POINTER_MODE:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->pointermode, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_BIAS_DATA_TYPE:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->bias_type, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_AMAX_D_POINTER:
                if(sizeWritten)
                    *sizeWritten = sizeof(void*);
                if(sizeInBytes < sizeof(void*))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->amaxD, sizeof(void*));
                break;
            case ROCBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->aux_type, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->bias_stride, sizeof(int32_t));
                break;                
            case ROCBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->compute_input_typeA, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->compute_input_typeB, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_SM_COUNT_TARGET:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid sm_count_target buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->sm_count_target, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE:
            case ROCBLASLT_MATMUL_DESC_BETA_BATCH_STRIDE:
                if(sizeWritten)
                    *sizeWritten = sizeof(int64_t);
                if(sizeInBytes < sizeof(int64_t))
                {
                    log_error(__func__, "invalid batch stride buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf,
                       matmulAttr == ROCBLASLT_MATMUL_DESC_ALPHA_BATCH_STRIDE
                           ? &matmulDesc->alpha_batch_stride
                           : &matmulDesc->beta_batch_stride,
                       sizeof(int64_t));
                break;
            case ROCBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__,
                              "invalid streamk_tile_scheduling_ext buf size",
                              sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->streamk_tile_scheduling_ext, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid uniform_summation_order buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->uniform_summation_order, sizeof(int32_t));
                break;
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
            case ROCBLASLT_MATMUL_DESC_FUSED_EPILOGUE:
                if(sizeWritten)
                    *sizeWritten = sizeof(const hipblasLtFusionDescriptor*);
                if(sizeInBytes < sizeof(const hipblasLtFusionDescriptor*))
                {
                    log_error(__func__, "invalid fused_epilogue buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->fused_epilogue, sizeof(matmulDesc->fused_epilogue));
                break;
            case ROCBLASLT_MATMUL_DESC_FUSED_PROLOGUE:
                if(sizeWritten)
                    *sizeWritten = sizeof(const hipblasLtFusionDescriptor*);
                if(sizeInBytes < sizeof(const hipblasLtFusionDescriptor*))
                {
                    log_error(__func__, "invalid fused_prologue buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->fused_prologue, sizeof(matmulDesc->fused_prologue));
                break;
#endif
            case ROCBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT:
                if(sizeWritten)
                    *sizeWritten = sizeof(int32_t);
                if(sizeInBytes < sizeof(int32_t))
                {
                    log_error(__func__, "invalid int4_encoding_a buf size", sizeInBytes);
                    return rocblaslt_status_invalid_value;
                }
                memcpy(buf, &matmulDesc->int4_encoding_a_ext, sizeof(int32_t));
                break;
            case ROCBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR:
                if(sizeWritten) *sizeWritten = sizeof(hipblasLtEmulationDesc_t);
                if(sizeInBytes < sizeof(hipblasLtEmulationDesc_t)) { log_error(__func__, "invalid emulation_desc buf size", sizeInBytes); return rocblaslt_status_invalid_value; }
                memcpy(buf, &matmulDesc->emulation_desc, sizeof(hipblasLtEmulationDesc_t));
                break;
            default:
                log_error(__func__, "invalid attribute", matmulAttr);
                return rocblaslt_status_invalid_value;
            }
            log_api(__func__,
                    "matmulDesc",
                    matmulDesc,
                    "attr",
                    rocblaslt_matmul_desc_attributes_to_string(matmulAttr),
                    "buf",
                    buf,
                    "sizeInBytes",
                    sizeInBytes,
                    "bufData[out]",
                    (void*)(uintptr_t)(*(uint32_t*)buf));
        }
        catch(const rocblaslt_status& status)
        {
            return status;
        }
        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief
 *******************************************************************************/
rocblaslt_status rocblaslt_matmul_preference_create(rocblaslt_matmul_preference* pref)
{
    // Check if pref is valid
    if(pref == nullptr)
    {
        log_error(__func__, "invalid pointer", pref);
        return rocblaslt_status_invalid_handle;
    }
    *pref = nullptr;
    // Allocate
    try
    {
        *pref = new _rocblaslt_matmul_preference();
        log_api(__func__, "matmulPref[out]", *pref);
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief destroy matrix multiplication descriptor
 *******************************************************************************/
rocblaslt_status rocblaslt_matmul_preference_destroy(const rocblaslt_matmul_preference pref)
{
    if(pref == nullptr)
    {
        log_error(__func__, "invalid pointer", pref);
        return rocblaslt_status_invalid_pointer;
    }

    log_api(__func__, "matmulPref", pref);
    // Destruct
    try
    {
        delete pref;
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief
 *******************************************************************************/
rocblaslt_status
    rocblaslt_matmul_preference_set_attribute(rocblaslt_matmul_preference            pref,
                                              rocblaslt_matmul_preference_attributes attribute,
                                              const void*                            data,
                                              size_t                                 dataSize)
{
    // Check if pref is valid
    if(data == nullptr || pref == nullptr)
    {
        log_error(__func__, "invalid pointer: data", data, "pref", pref);
        return rocblaslt_status_invalid_pointer;
    }
    else if(dataSize <= 0)
    {
        log_error(__func__, "invalid data size", dataSize);
        return rocblaslt_status_invalid_value;
    }
    else
    {
        switch(attribute)
        {
        case ROCBLASLT_MATMUL_PREF_SEARCH_MODE:
            if(dataSize < sizeof(uint32_t))
            {
                log_error(__func__, "invalid search_mode buf size", dataSize);
                return rocblaslt_status_invalid_value;
            }
            pref->search_mode = *(uint32_t*)data;
            log_api(__func__,
                    "matmulPref",
                    pref,
                    "attr",
                    attribute,
                    "buf",
                    data,
                    "sizeInBytes",
                    dataSize,
                    "data",
                    pref->search_mode);
            break;
        case ROCBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
            if(dataSize < sizeof(uint64_t))
            {
                log_error(__func__, "invalid max_workspace_bytes buf size", dataSize);
                return rocblaslt_status_invalid_value;
            }
            pref->max_workspace_bytes = *(uint64_t*)data;
            log_api(__func__,
                    "matmulPref",
                    pref,
                    "attr",
                    attribute,
                    "buf",
                    data,
                    "sizeInBytes",
                    dataSize,
                    "data",
                    pref->max_workspace_bytes);
            break;
        case ROCBLASLT_MATMUL_PREF_SM_COUNT_TARGET:
        {
            if(dataSize < sizeof(int32_t))
            {
                log_error(__func__, "invalid sm_count_target buf size", dataSize);
                return rocblaslt_status_invalid_value;
            }
            int32_t requested = 0;
            memcpy(&requested, data, sizeof(int32_t));
            // 0 means "all CUs"; negative values are rejected.
            if(requested < 0)
            {
                log_error(__func__, "negative sm_count_target", requested);
                return rocblaslt_status_invalid_value;
            }
            pref->sm_count_target = requested;
            log_api(__func__,
                    "matmulPref",
                    pref,
                    "attr",
                    attribute,
                    "buf",
                    data,
                    "sizeInBytes",
                    dataSize,
                    "data",
                    pref->sm_count_target);
            break;
        }
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS:
        case ROCBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT:
        {
            if(dataSize < sizeof(int64_t))
            {
                log_error(__func__, "invalid grouped hint buf size", dataSize);
                return rocblaslt_status_invalid_value;
            }
            int64_t value = 0;
            memcpy(&value, data, sizeof(int64_t));
            if(value < 0)
            {
                log_error(__func__, "negative grouped hint", value);
                return rocblaslt_status_invalid_value;
            }
            *rocblaslt_grouped_hint_field(pref, attribute) = value;
            log_api(__func__,
                    "matmulPref",
                    pref,
                    "attr",
                    attribute,
                    "buf",
                    data,
                    "sizeInBytes",
                    dataSize,
                    "data",
                    value);
            break;
        }
        default:
            log_error(__func__, "invalid attribute", attribute);
            return rocblaslt_status_invalid_value;
            break;
        }
        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief
 *******************************************************************************/
rocblaslt_status
    rocblaslt_matmul_preference_get_attribute(rocblaslt_matmul_preference            pref,
                                              rocblaslt_matmul_preference_attributes attribute,
                                              void*                                  data,
                                              size_t                                 sizeInBytes,
                                              size_t*                                sizeWritten)
{
    // Check if matmulDesc is valid
    if(data == nullptr || pref == nullptr)
    {
        log_error(__func__, "invalid pointer: data", data, "pref", pref);
        return rocblaslt_status_invalid_pointer;
    }
    else if(sizeInBytes <= 0)
    {
        log_error(__func__, "invalid data size", sizeInBytes);
        return rocblaslt_status_invalid_value;
    }
    else
    {
        switch(attribute)
        {
        case ROCBLASLT_MATMUL_PREF_SEARCH_MODE:
            if(sizeInBytes < sizeof(uint32_t))
            {
                log_error(__func__, "invalid search_mode buf size", sizeInBytes);
                return rocblaslt_status_invalid_value;
            }
            if(sizeWritten)
                *sizeWritten = sizeof(uint32_t);
            *(uint32_t*)data = pref->search_mode;
            log_api(__func__,
                    "matmulPref",
                    pref,
                    "attr",
                    attribute,
                    "buf",
                    data,
                    "sizeInBytes",
                    sizeInBytes,
                    "data[out]",
                    pref->search_mode);
            break;
        case ROCBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES:
            if(sizeInBytes < sizeof(uint64_t))
            {
                log_error(__func__, "invalid max_workspace_bytes buf size", sizeInBytes);
                return rocblaslt_status_invalid_value;
            }
            if(sizeWritten)
                *sizeWritten = sizeof(uint64_t);
            *(uint64_t*)data = pref->max_workspace_bytes;
            log_api(__func__,
                    "matmulPref",
                    pref,
                    "attr",
                    attribute,
                    "buf",
                    data,
                    "sizeInBytes",
                    sizeInBytes,
                    "data[out]",
                    pref->max_workspace_bytes);
            break;
        case ROCBLASLT_MATMUL_PREF_SM_COUNT_TARGET:
            if(sizeInBytes < sizeof(int32_t))
            {
                log_error(__func__, "invalid sm_count_target buf size", sizeInBytes);
                return rocblaslt_status_invalid_value;
            }
            if(sizeWritten)
                *sizeWritten = sizeof(int32_t);
            *(int32_t*)data = pref->sm_count_target;
            log_api(__func__,
                    "matmulPref",
                    pref,
                    "attr",
                    attribute,
                    "buf",
                    data,
                    "sizeInBytes",
                    sizeInBytes,
                    "data[out]",
                    pref->sm_count_target);
            break;
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS:
        case ROCBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_ROWS_EXT:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_COLS_EXT:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_ROWS_EXT:
        case ROCBLASLT_MATMUL_PREF_GROUPED_DESC_D_MAX_TOTAL_COLS_EXT:
            if(sizeInBytes < sizeof(int64_t))
            {
                log_error(__func__, "invalid grouped hint buf size", sizeInBytes);
                return rocblaslt_status_invalid_value;
            }
            if(sizeWritten)
                *sizeWritten = sizeof(int64_t);
            memcpy(data, rocblaslt_grouped_hint_field(pref, attribute), sizeof(int64_t));
            break;
        default:
            return rocblaslt_status_invalid_value;
            break;
        }
        return rocblaslt_status_success;
    }
}

/********************************************************************************
 * \brief
 *******************************************************************************/

rocblaslt_status rocblaslt_matmul_is_algo_supported(rocblaslt_handle        handle,
                                                    rocblaslt_matmul_desc   matmul_descr,
                                                    const void*             alpha,
                                                    rocblaslt_matrix_layout matA,
                                                    rocblaslt_matrix_layout matB,
                                                    const void*             beta,
                                                    rocblaslt_matrix_layout matC,
                                                    rocblaslt_matrix_layout matD,
                                                    rocblaslt_matmul_algo*  algo,
                                                    size_t*                 workspaceSizeInBytes)
{
    // Check if handle is valid
    if(handle == nullptr || matmul_descr == nullptr || matA == nullptr || matB == nullptr
       || matC == nullptr || matD == nullptr)
    {
        log_error(__func__, "invalid handle pointer");
        return rocblaslt_status_invalid_handle;
    }

    // Check if pointer is valid
    if(alpha == nullptr || beta == nullptr || algo == nullptr || workspaceSizeInBytes == nullptr)
    {
        log_error(__func__, "invalid data pointer");
        return rocblaslt_status_invalid_pointer;
    }

    auto alphaTypeStatus = validateDeviceScalarAlphaType(matmul_descr);
    if(alphaTypeStatus != rocblaslt_status_continue)
        return alphaTypeStatus;

    rocblaslt_status status = rocblaslt_status_success;
    try
    {
        hipDataType            a_type       = matA->type;
        hipDataType            b_type       = matB->type;
        hipDataType            c_type       = matC->type;
        hipDataType            d_type       = matD->type;
        rocblaslt_compute_type compute_type = matmul_descr->compute_type;
        auto&                  gemmData     = matmul_descr->m_data;

        void* alphaf = (void*)alpha;
        void* betaf  = (void*)beta;
        auto  prob   = construct_rocblaslt_problem(
            handle, matmul_descr, matA, matB, matC, matD, alphaf, betaf, algo->max_workspace_bytes);
#if HIPBLASLT_HAS_GEMM_A2A_FUSION
        if(auto gate = validate_fused_a2a(handle, prob); gate != rocblaslt_status_success)
            return gate;
        if(auto gate = rocblaslt_validate_fusion_dispatch(handle, matmul_descr, matB, matD);
           gate != rocblaslt_status_success)
            return gate;
        if(fused_a2a_lacks_sdma_queues(prob))
            return rocblaslt_status_invalid_value;
#endif
        status = isSolutionSupported(handle, prob, gemmData, algo, workspaceSizeInBytes);

        if(status != rocblaslt_status_success)
        {
            throw status;
        }
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

/********************************************************************************
 * \brief
 *******************************************************************************/
rocblaslt_status
    rocblaslt_matmul_algo_get_heuristic(rocblaslt_handle                  handle,
                                        rocblaslt_matmul_desc             matmul_desc,
                                        rocblaslt_matrix_layout           matA,
                                        rocblaslt_matrix_layout           matB,
                                        rocblaslt_matrix_layout           matC,
                                        rocblaslt_matrix_layout           matD,
                                        rocblaslt_matmul_preference       pref,
                                        int                               requestedAlgoCount,
                                        rocblaslt_matmul_heuristic_result heuristicResultsArray[],
                                        int*                              returnAlgoCount)
{
    // Check if handle is valid
    if(handle == nullptr || matmul_desc == nullptr || pref == nullptr || matA == nullptr
       || matB == nullptr || matC == nullptr || matD == nullptr || returnAlgoCount == nullptr)
    {
        log_error(__func__, "invalid pointer");
        return rocblaslt_status_invalid_handle;
    }
    *returnAlgoCount = 0;

    if(requestedAlgoCount < 1)
    {
        log_error(__func__, "invalid requested count", requestedAlgoCount);
        return rocblaslt_status_invalid_value;
    }
    auto alphaTypeStatus = validateDeviceScalarAlphaType(matmul_desc);
    if(alphaTypeStatus != rocblaslt_status_continue)
        return alphaTypeStatus;

    if(matA->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED
       || matB->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED
       || matC->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED
       || matD->batch_mode == HIPBLASLT_BATCH_MODE_GROUPED)
        return rocblaslt_grouped_matmul_algo_get_heuristic(handle,
                                                           matmul_desc,
                                                           matA,
                                                           matB,
                                                           matC,
                                                           matD,
                                                           pref,
                                                           requestedAlgoCount,
                                                           heuristicResultsArray,
                                                           returnAlgoCount);
    /* Clamp the workspace limit for native kernel paths (which use 32-bit byte
     * offsets) without affecting the unclamped pref->max_workspace_bytes that
     * emulation callers (e.g. hipblasLtMatmulAlgoGetHeuristic) read directly. */
    size_t native_max_ws = clampWorkspaceSize(__func__, pref->max_workspace_bytes);
    // No algorithm can take these sizes or strides; report none rather than search at all.
    if(!problemFitsKernelArgs(matD->m,
                              matD->n,
                              matmul_desc->op_A == HIPBLAS_OP_N ? matA->n : matA->m,
                              matA->ld,
                              matB->ld,
                              matC->ld,
                              matD->ld,
                              matA->batch_count,
                              matA->batch_stride,
                              matB->batch_stride,
                              matC->batch_stride,
                              matD->batch_stride))
    {
        log_error(__func__,
                  "sizes, leading dimensions and batch strides of 2^32 elements or more are not "
                  "supported");
        return rocblaslt_status_success;
    }
    rocblaslt_status status = rocblaslt_status_success;
    try
    {
        hipDataType            a_type       = matA->type;
        hipDataType            b_type       = matB->type;
        hipDataType            c_type       = matC->type;
        hipDataType            d_type       = matD->type;
        rocblaslt_compute_type compute_type = matmul_desc->compute_type;
        auto&                  tensile_data = matmul_desc->m_data;
        int8_t                 alpha[16]    = {0};
        int8_t                 beta[16]     = {0};
        assignAlphaBeta1(compute_type, matA->type , (void*)alpha, (void*)beta);
        //bias ptr can be set later after getting solution.
        bool dummy_bias_address = false;
        if(matmul_desc->bias == nullptr && is_bias_enabled(matmul_desc->epilogue))
        {
            dummy_bias_address = true;
            matmul_desc->bias  = &dummy_bias_address;
        }
        // If bias_stride is set but batch mode is not strided, it's invalid. 
        if((matmul_desc->bias_stride > 0) && (matA->batch_mode != HIPBLASLT_BATCH_MODE_STRIDED))
        {
            log_error(__func__, "invalid bias_stride", matmul_desc->bias_stride, "for non-strided batch mode\n");
            return rocblaslt_status_invalid_value;
        }
        auto prob = construct_rocblaslt_problem(
            handle, matmul_desc, matA, matB, matC, matD, &alpha, &beta, native_max_ws);

        // Invalid arguments come back with M, N and K zeroed. No algorithm applies to an empty
        // problem, and searching for one is slow and can divide by zero.
        if(prob.m == 0 || prob.n == 0)
        {
            if(dummy_bias_address)
                matmul_desc->bias = nullptr;
            log_api(__func__, "returnAlgoCount", 0);
            return rocblaslt_status_success;
        }

#if HIPBLASLT_HAS_GEMM_A2A_FUSION
        if(auto gate = validate_fused_a2a(handle, prob); gate != rocblaslt_status_success)
        {
            if(dummy_bias_address)
                matmul_desc->bias = nullptr;
            return gate;
        }

        // No match, not an error: the heuristic reports zero algos.
        if(fused_a2a_lacks_sdma_queues(prob))
        {
            if(dummy_bias_address)
                matmul_desc->bias = nullptr;
            *returnAlgoCount = 0;
            return rocblaslt_status_success;
        }
#endif

        // Before the file lookup, so it is reported whether or not a row answers.
        if(rocblaslt::OnlineTuner::getInstance().enabled())
            TensileLite::noteOnlineScopeEvent(TensileLite::OnlineScopeEvent::HeuristicQuery);
#ifdef HIPBLASLT_ENABLE_JIT
        const auto providerRows = bestSolutionRows(handle, prob, tensile_data, native_max_ws);
        // Mode Forced returns before the override file: only the JIT library.
        if(hipblaslt_jit::mode() == hipblaslt_jit::Mode::Forced)
        {
            const auto ranked = rankJitHeuristic(handle,
                                                 &prob,
                                                 native_max_ws,
                                                 requestedAlgoCount,
                                                 nullptr,
                                                 0,
                                                 providerRows);
            const int  count  = static_cast<int>(ranked.results.size());
            for(int i = 0; i < count; ++i)
                heuristicResultsArray[i] = ranked.results[i];
            *returnAlgoCount = count;
            if(dummy_bias_address)
                matmul_desc->bias = nullptr;
            return ranked.status;
        }
#endif

        const auto tuningFile       = TensileLite::selectTuningFile();
        bool       override_success = false;

        // Set before the lookup: a hit for a single-algo request skips
        // getBestSolutions, and the dedup below still reads this count.
        *returnAlgoCount = 0;

        // A rocRoller-routed problem keeps the checked-in walk's pick. A tuning
        // file would put a Tensile-ranked kernel in front of it.
#ifndef HIPBLASLT_USE_ROCROLLER
        const bool routedToRocRoller = useRocRoller(handle, prob);
#else
        const bool routedToRocRoller = false;
#endif
        if(tuningFile.active && !routedToRocRoller)
        {
            override_success = problem_override_from_file(handle,
                                                          prob,
                                                          matmul_desc,
                                                          heuristicResultsArray,
                                                          tuningFile.path,
                                                          native_max_ws);
            if(override_success)
                requestedAlgoCount--;

            log_api(__func__, "OverrideAlgoCount", override_success ? 1 : 0);
        }
        bool layoutRuledOut = false;
        if(requestedAlgoCount > 0)
        {
#ifdef HIPBLASLT_ENABLE_JIT
            // Mode off leaves this unset and getBestSolutions runs as it does without JIT.
            const auto ranked = rankJitHeuristic(handle,
                                                 &prob,
                                                 native_max_ws,
                                                 requestedAlgoCount,
                                                 override_success ? heuristicResultsArray : nullptr,
                                                 override_success ? 1 : 0,
                                                 providerRows);
            if(ranked.handled)
            {
                auto* dest = override_success ? &heuristicResultsArray[1] : heuristicResultsArray;
                const int count = static_cast<int>(ranked.results.size());
                for(int i = 0; i < count; ++i)
                    dest[i] = ranked.results[i];
                *returnAlgoCount = count;
                status           = ranked.status;
                layoutRuledOut   = ranked.layoutRuledOut;
            }
            else
#endif
            {
                status = getBestSolutions(prob,
                                          handle,
                                          tensile_data,
                                          requestedAlgoCount,
                                          override_success ? &heuristicResultsArray[1]
                                                           : heuristicResultsArray,
                                          returnAlgoCount,
                                          native_max_ws,
                                          SolutionLookup::Heuristic,
                                          nullptr,
                                          &layoutRuledOut);
            }
        }

        // Tag the top Tensile result with the hint it was ranked for so a launch
        // under a different adaptive hint can re-select, and give it enough
        // workspace for a re-grid or a re-selection. A tuning-file result is not
        // tagged; the other results and AlgoCheck report the plain size. Nor is a
        // JIT result: the launch binds the JIT library before re-selecting, so a
        // re-selected index would launch through it.
        if(prob.adaptive_sm_count && !override_success && !routedToRocRoller && *returnAlgoCount > 0
           && heuristicResultsArray[0].state == rocblaslt_status_success
           && *(int*)heuristicResultsArray[0].algo.data >= 0
           && !TensileLite::isJitKernelIndex(*(int*)heuristicResultsArray[0].algo.data))
        {
            using namespace rocblaslt::adaptive_sm;
            auto& r0 = heuristicResultsArray[0];
            tagAlgo(r0.algo.data, uint32_t(prob.sm_count_target));
            r0.workspaceSize = std::min(pref->max_workspace_bytes,
                                        std::max(r0.workspaceSize, c_adaptiveWorkspace));
        }

        if(override_success)
        {

            int oriReturnAlgoCount = *returnAlgoCount;
            if(!heuristicResult_check_duplicated(
                   &heuristicResultsArray[1], &heuristicResultsArray[0], oriReturnAlgoCount, true))
            {
                (*returnAlgoCount)++;
            }

            requestedAlgoCount++;
        }

        if(dummy_bias_address)
            matmul_desc->bias = nullptr;
        log_api(__func__, "returnAlgoCount", *returnAlgoCount);

        // Try to get size independent solutions from getAllSolutions(). Its
        // search loads every shard of the operation, so it is skipped when the
        // MX scale layout rule emptied the ranked list.
        // A routed walk already returned every kernel it will serve.
        if(requestedAlgoCount > *returnAlgoCount && !layoutRuledOut && !routedToRocRoller
           && topUpWithSizeIndependentSolutions(handle,
                                                prob,
                                                tensile_data,
                                                heuristicResultsArray,
                                                returnAlgoCount,
                                                requestedAlgoCount,
                                                pref->max_workspace_bytes))
        {
            status = rocblaslt_status_success;
            log_api(__func__, "final returnAlgoCount", *returnAlgoCount);
        }

        if(status != rocblaslt_status_success)
        {
            throw status;
        }
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}
}

void rocblaslt_init_gemmData(rocblaslt_handle       handle,
                             rocblaslt::RocGemmType gemmType,
                             hipblasOperation_t     opA,
                             hipblasOperation_t     opB,
                             hipDataType            typeA,
                             hipDataType            typeB,
                             hipDataType            typeC,
                             hipDataType            typeD,
                             rocblaslt_compute_type typeCompute,
                             size_t                 maxWorkspaceBytes,
                             std::shared_ptr<void>& gemmData)
{
    initTensileGemmData(handle,
                        gemmType,
                        opA,
                        opB,
                        typeA,
                        typeB,
                        typeC,
                        typeD,
                        typeCompute,
                        maxWorkspaceBytes,
                        gemmData);
}

rocblaslt_status rocblaslt_matmul_get_all_algos_cpp(
    rocblaslt_handle                                handle,
    rocblaslt::RocGemmType                          typeGemm,
    hipblasOperation_t                              opA,
    hipblasOperation_t                              opB,
    hipDataType                                     typeA,
    hipDataType                                     typeB,
    hipDataType                                     typeC,
    hipDataType                                     typeD,
    rocblaslt_compute_type                          typeCompute,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults)
{
    // Check if handle is valid
    if(handle == nullptr)
    {
        log_error(__func__, "invalid pointer");
        return rocblaslt_status_invalid_handle;
    }
    // Create dummy
    auto initMat = [](_rocblaslt_matrix_layout& mat, hipDataType type) {
        mat.m    = 1;
        mat.n    = 1;
        mat.ld   = 1;
        mat.type = type;
    };
    _rocblaslt_matmul_desc   matmul_desc;
    _rocblaslt_matrix_layout matA;
    _rocblaslt_matrix_layout matB;
    _rocblaslt_matrix_layout matC;
    _rocblaslt_matrix_layout matD;
    initMat(matA, typeA);
    initMat(matB, typeB);
    initMat(matC, typeC);
    initMat(matD, typeD);
    matmul_desc.op_A                  = opA;
    matmul_desc.op_B                  = opB;
    matmul_desc.compute_type          = typeCompute;
    matmul_desc.scale_type            = typeD;
    rocblaslt_status status           = rocblaslt_status_success;
    size_t           maxWorkspaceSize = std::numeric_limits<size_t>::max();
    try
    {
        int8_t alpha[16] = {0};
        int8_t beta[16]  = {0};
        assignAlphaBeta1(matmul_desc.compute_type, typeA, (void*)alpha, (void*)beta);

        auto prob = construct_rocblaslt_problem(
            handle, &matmul_desc, &matA, &matB, &matC, &matD, &alpha, &beta, maxWorkspaceSize);
        if(typeGemm == rocblaslt::RocGemmType::ROCBLASLT_GEMM)
        {
            status = getAllSolutions(prob, handle, heuristicResults, maxWorkspaceSize);
        }
        else if(typeGemm == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
        {
            std::vector<RocblasltContractionProblem> probs = {prob};
            status = getAllSolutions(probs, handle, heuristicResults, maxWorkspaceSize);
        }
        else
        {
            log_api(__func__, "Invalid gemm type", static_cast<int>(typeGemm));
            status = rocblaslt_status_not_implemented;
        }

        if(status != rocblaslt_status_success)
        {
            throw status;
        }
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

rocblaslt_status rocblaslt_matmul_get_algos_from_index_cpp(
    rocblaslt_handle                                handle,
    std::vector<int>&                               solutionIndex,
    std::vector<rocblaslt_matmul_heuristic_result>& heuristicResults)
{
    rocblaslt_status status = rocblaslt_status_success;
    try
    {
        size_t maxWorkspaceSize = std::numeric_limits<size_t>::max();
        status = getSolutionsFromIndex(handle, solutionIndex, heuristicResults, maxWorkspaceSize);

        log_api(__func__, "returnAlgoCount", heuristicResults.size());
        return status;
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

rocblaslt_status rocblaslt_is_algo_supported_cpp(rocblaslt_handle              handle,
                                                 rocblaslt::RocGemmType        gemmType,
                                                 std::shared_ptr<void>         gemmData,
                                                 rocblaslt_matmul_algo&        algo,
                                                 const rocblaslt::RocTuningV2* tuning,
                                                 size_t&                       workspaceSizeInBytes)
{
    return isSolutionSupported(handle, gemmType, gemmData, algo, tuning, workspaceSizeInBytes);
}

rocblaslt_status
    rocblaslt_algo_get_heuristic_cpp(rocblaslt_handle       handle,
                                     rocblaslt::RocGemmType gemmType,
                                     std::shared_ptr<void>  gemmData,
                                     const size_t           maxWorkspaceBytes,
                                     const int32_t          streamKTileSchedulingMode,
                                     const int32_t          uniformSummationOrder,
                                     const int              requestedAlgoCount,
                                     std::vector<rocblaslt_matmul_heuristic_result>& results)
{
    if(requestedAlgoCount < 1)
    {
        log_error(__func__, "invalid requested count", requestedAlgoCount);
        return rocblaslt_status_invalid_value;
    }
    const size_t workspaceLimit = clampWorkspaceSize(__func__, maxWorkspaceBytes);
    if(gemmType == rocblaslt::RocGemmType::ROCBLASLT_GROUPED_GEMM)
    {
        log_api(
            __func__,
            "will be deprecated for groupedgemm in the future, please use get_all_algos instead");
    }
    // Apply the GemmPreference-supplied StreamK tile scheduling mode onto
    // every contraction problem currently carried by gemmData so the
    // SK5 arg-pack and the heuristic-selection paths see the same
    // mode value. applyStreamKTileSchedulingMode is defined in
    // tensile_host.cpp (its body needs the TensileDataGemm /
    // TensileDataGroupedGemm types).
    applyStreamKTileSchedulingMode(gemmData, gemmType, streamKTileSchedulingMode);
    int32_t uniformSummationOrderEnabled = handle ? handle->uniform_summation_order : 1;
    if(uniformSummationOrder != -1)
        uniformSummationOrderEnabled = uniformSummationOrder;
    applyUniformSummationOrder(gemmData, gemmType, uniformSummationOrderEnabled);
    rocblaslt_status status = rocblaslt_status_success;
    try
    {
#ifdef HIPBLASLT_ENABLE_JIT
        const auto* problem      = gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM
                                       ? savedGemmProblem(gemmData)
                                       : nullptr;
        auto        providerRows = [&](TensileLite::ProviderRows rows, int room) {
            ProviderSelection selection;
            if(room > 0)
            {
                TensileLite::ProviderRowsScope scope(rows);
                selection.status = getBestSolutions(handle,
                                                    gemmType,
                                                    gemmData,
                                                    workspaceLimit,
                                                    room,
                                                    selection.results,
                                                    &selection.layoutRuledOut);
            }
            return selection;
        };
        if(hipblaslt_jit::mode() == hipblaslt_jit::Mode::Forced)
        {
            const auto ranked = rankJitHeuristic(
                handle, problem, workspaceLimit, requestedAlgoCount, nullptr, 0, providerRows);
            results = ranked.results;
            return ranked.status;
        }
#endif
        const auto                                     tuningFile = TensileLite::selectTuningFile();
        bool                                           override_success = false;
        std::vector<rocblaslt_matmul_heuristic_result> override_result;

#ifndef HIPBLASLT_USE_ROCROLLER
        const bool routedToRocRoller = gemmType == rocblaslt::RocGemmType::ROCBLASLT_GEMM
                                       && rocblaslt_routed_to_rocroller(handle, gemmData);
#else
        const bool routedToRocRoller = false;
#endif
        if(tuningFile.active && !routedToRocRoller)
        {
            override_success = problem_override_from_file_cpp(
                handle, gemmType, gemmData, override_result, tuningFile.path, workspaceLimit);

            log_api(__func__, "OverrideAlgoCount", override_success ? 1 : 0);
        }

        bool layoutRuledOut = false;
        if(requestedAlgoCount - override_result.size() > 0)
        {
#ifdef HIPBLASLT_ENABLE_JIT
            const int  slots = requestedAlgoCount - (override_success ? 1 : 0);
            const auto ranked
                = rankJitHeuristic(handle,
                                   problem,
                                   workspaceLimit,
                                   slots,
                                   override_success ? override_result.data() : nullptr,
                                   override_success ? 1 : 0,
                                   providerRows);
            if(ranked.handled)
            {
                results        = ranked.results;
                status         = ranked.status;
                layoutRuledOut = ranked.layoutRuledOut;
            }
            else
#endif
            {
                status = getBestSolutions(handle,
                                          gemmType,
                                          gemmData,
                                          workspaceLimit,
                                          override_success ? requestedAlgoCount - 1
                                                           : requestedAlgoCount,
                                          results,
                                          &layoutRuledOut);
            }
        }

        if(override_success)
        {

            results.insert(results.begin(), override_result[0]);
        }

        log_api(__func__, "returnAlgoCount", results.size());

        int duplicated_counts = 0;

        // Try to get size independent solutions from getAllSolutions(), unless
        // the MX scale layout rule emptied the ranked list, as above.
        // A routed walk already returned every kernel it will serve.
        if(requestedAlgoCount > results.size() && !layoutRuledOut && !routedToRocRoller)
        {
            // If the #-returned < #-requested, we'll call getAll. But in that case we
            // don't need GridBased or Prediction, which are already returned above, so
            // ask for a no-ranking search. This is a per-call argument so that a
            // concurrent get-all on another handle still sees the full row set.
            std::vector<rocblaslt_matmul_heuristic_result> allSolutionsResults;
            size_t                                         workspaceSizeInBytes = 0;
            if(rocblaslt_status_success
               == getAllSolutions(gemmData,
                                  handle,
                                  gemmType,
                                  allSolutionsResults,
                                  workspaceLimit,
                                  TensileLite::SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING))
            {
                status = rocblaslt_status_success;
                int oriReturnAlgoCount = results.size();
                for(int i = 0;
                    results.size() < requestedAlgoCount && i < allSolutionsResults.size();
                    i++)
                {
                    bool duplicated_sol = false;
                    for(int j = 0; j < oriReturnAlgoCount; j++)
                        if(*(int*)(results[j].algo.data)
                           == *(int*)(allSolutionsResults[i].algo.data)) //solution index
                        {
                            ++duplicated_counts;
                            duplicated_sol = true;
                        }
#ifdef HIPBLASLT_ENABLE_JIT
                    duplicated_sol = duplicated_sol
                                     || (hipblaslt_jit::mode() == hipblaslt_jit::Mode::Fallback
                                         && sameKernel(handle,
                                                       results.data(),
                                                       static_cast<int>(results.size()),
                                                       allSolutionsResults[i]));
#endif
                    rocblaslt::RocTuningV2* tuning = nullptr;
                    if(duplicated_sol == true
                       || rocblaslt_status_success
                              != isSolutionSupported(
                                  handle,
                                  static_cast<const rocblaslt::RocGemmType>(gemmType),
                                  gemmData,
                                  allSolutionsResults[i].algo,
                                  tuning,
                                  workspaceSizeInBytes))
                        continue;
                    allSolutionsResults[i].workspaceSize = workspaceSizeInBytes;
                    results.push_back(allSolutionsResults[i]);
                }

                log_api(__func__, "final returnAlgoCount", results.size());
            }
        }

        log_api(__func__, "duplicated counts from getAll", duplicated_counts);

        if(status != rocblaslt_status_success)
        {
            throw status;
        }
    }
    catch(const rocblaslt_status& status)
    {
        return status;
    }
    return rocblaslt_status_success;
}

rocblaslt_status rocblaslt_copy_matmul(rocblaslt_matmul_desc src, rocblaslt_matmul_desc dst)
{
    if(src == nullptr)
    {
        log_error(__func__, "invalid src matmulDescr pointer", src);
        return rocblaslt_status_invalid_pointer;
    }
    if(dst == nullptr)
    {
        log_error(__func__, "invalid dst matmulDescr pointer", dst);
        return rocblaslt_status_invalid_pointer;
    }
    dst->copy(*src);
    return rocblaslt_status_success;
}

/*******************************************************************************
 * GPU architecture-related functions
 ******************************************************************************/

struct ArchName
{
    std::string operator()(const hipDeviceProp_t& prop) const
    {
        // strip out xnack/ecc from name
        std::string gcnArchName(prop.gcnArchName);
        std::string gcnArch = gcnArchName.substr(0, gcnArchName.find(":"));
        return gcnArch;
    }
};

// exported. Get architecture name
std::string rocblaslt_internal_get_arch_name()
{
    int        deviceId = -1;
    hipError_t err      = hipGetDevice(&deviceId);
    if(err != hipSuccess)
        throw std::runtime_error(std::string("hipGetDevice failed: ") + hipGetErrorString(err));
    return rocblaslt_internal_get_arch_name(deviceId);
}

namespace
{
    // The HIP calls ArchNameCache makes; tests substitute fakes.
    struct ArchNameApi
    {
        decltype(&hipGetDeviceCount)      getDeviceCount      = hipGetDeviceCount;
        decltype(&hipGetDeviceProperties) getDeviceProperties = hipGetDeviceProperties;
    };

    // Per-device arch names. A device's properties do not change while the
    // process runs. Only successful queries are kept: a failure throws, and
    // the next lookup retries. Once filled, a lookup takes no lock.
    class ArchNameCache
    {
    public:
        explicit ArchNameCache(ArchNameApi api = {})
            : m_api(api)
        {
        }

        // Throws if deviceId is not a visible device or a HIP query fails.
        const std::string& get(int deviceId)
        {
            if(!m_counted.load(std::memory_order_acquire))
            {
                std::lock_guard<std::mutex> lock(m_fill);
                if(!m_counted.load(std::memory_order_relaxed))
                {
                    int        count = 0;
                    hipError_t err   = m_api.getDeviceCount(&count);
                    if(err != hipSuccess)
                        throw std::runtime_error(std::string("hipGetDeviceCount failed: ")
                                                 + hipGetErrorString(err));
                    m_devices = std::vector<Device>(count);
                    m_counted.store(true, std::memory_order_release);
                }
            }

            if(deviceId < 0 || deviceId >= static_cast<int>(m_devices.size()))
                throw std::runtime_error("Invalid HIP device ID " + std::to_string(deviceId));

            Device& device = m_devices[deviceId];
            if(!device.known.load(std::memory_order_acquire))
            {
                std::lock_guard<std::mutex> lock(m_fill);
                if(!device.known.load(std::memory_order_relaxed))
                {
                    hipDeviceProp_t deviceProperties;
                    hipError_t      err = m_api.getDeviceProperties(&deviceProperties, deviceId);
                    if(err != hipSuccess)
                        throw std::runtime_error(std::string("hipGetDeviceProperties failed: ")
                                                 + hipGetErrorString(err));
                    device.name = ArchName{}(deviceProperties);
                    device.known.store(true, std::memory_order_release);
                }
            }
            return device.name;
        }

    private:
        struct Device
        {
            std::atomic<bool> known{false};
            std::string       name;
        };

        ArchNameApi         m_api;
        std::atomic<bool>   m_counted{false};
        std::vector<Device> m_devices;
        std::mutex          m_fill;
    };
}

const std::string& rocblaslt_internal_get_arch_name(int deviceId)
{
    static ArchNameCache cache;
    return cache.get(deviceId);
}

bool rocblaslt_internal_test_path(const std::string& path)
{
#ifdef _WIN32
    return ((_access(path.c_str(), 4) != -1) || (_access(path.c_str(), 6) != -1));
#else
    return access(path.c_str(), R_OK) == 0;
#endif
}

#ifdef _WIN32
std::string rocblaslt_internal_get_so_path()
{
    HMODULE hModule = NULL;
    if(!GetModuleHandleEx(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                          // Should be the address of code in this library.
                          (LPCTSTR)rocblaslt_internal_get_so_path,
                          &hModule))
    {
        throw std::runtime_error("Cannot get module for function");
    }

    std::string path;
    path.resize(256);
    for(;;)
    {
        auto stored_size = GetModuleFileNameA(hModule, path.data(), path.size());
        if(stored_size < path.size())
        {
            // Success: size to what was stored (which does not include NUL).
            path.resize(stored_size);
            return path;
        }
        // Insufficient size.
        path.resize(path.size() * 2);
    }
}
#else
std::string rocblaslt_internal_get_so_path()
{
    Dl_info info;
    if(dladdr(reinterpret_cast<void*>(&rocblaslt_internal_get_so_path), &info) == 0)
    {
        throw std::runtime_error("Cannot get address of module function");
    }
    if(!info.dli_fname)
    {
        throw std::runtime_error("Containing binary does not have a file system path");
    }
    return std::string(info.dli_fname);
}
#endif

std::optional<std::filesystem::path> rocblaslt_find_library_relative_path(
    const std::optional<std::filesystem::path>& relpath,
    const std::optional<std::filesystem::path>& default_lib_dir)
{
    // Strict semantics:
    //   - When relpath is supplied, the probe MUST resolve to the full file path
    //     (lib_dir / relpath) and that path MUST exist. We never silently fall back
    //     to returning a bare directory when the requested file is missing — that
    //     mode masked file-not-found behind callers that then appended a filename
    //     to a wrong root, producing /opt/rocm/lib/hipblaslt/library/* fallback
    //     loads under the per-base layout.
    //   - When relpath is not supplied, callers want the library root itself; we
    //     return the first candidate directory that exists.
    auto pathIfExists
        = [&](const std::filesystem::path& p) -> std::optional<std::filesystem::path> {
        if(relpath)
        {
            auto full_path = p / (*relpath);
            if(std::filesystem::exists(TensileLite::longPathSafe(full_path.string())))
                return full_path;
            return {};
        }

        if(std::filesystem::exists(TensileLite::longPathSafe(p.string())))
            return p;
        return {};
    };

    auto probeLibDir
        = [&](const std::filesystem::path& lib_dir) -> std::optional<std::filesystem::path> {
        // There are a few fallback locations that have grown over time:
        //   {lib_dir}/hipblaslt/library
        // Legacy:
        //   {lib_dir}/../Tensile/library
        //   {lib_dir}/library
        if(auto p = pathIfExists(lib_dir / "hipblaslt" / "library"))
            return *p;
        if(auto p = pathIfExists(lib_dir.parent_path() / "Tensile" / "library"))
            return *p;
        if(auto p = pathIfExists(lib_dir / "library"))
            return *p;
        return std::nullopt;
    };

    if(default_lib_dir)
    {
        return probeLibDir(*default_lib_dir);
    }

    auto so_path       = std::filesystem::path(rocblaslt_internal_get_so_path()).parent_path();
    bool windows_style = false;
#ifdef _WIN32
    windows_style = true;
#endif

    // If on Windows, probe the sibling lib directory first, as that is non-deprecated.
    // Then fall back to the same-directory (bin) path.
    if(windows_style)
    {
        auto sibling = probeLibDir(so_path.parent_path() / "lib");
        if(sibling)
            return sibling;
    }

    return probeLibDir(so_path);
}

void rocblaslt_log_error(const char* func, const char* var, const char* msg)
{
    log_error(func, var, msg);
}

extern "C" int rocblaslt_matmul_is_tuned(rocblaslt_handle        handle,
                                         rocblaslt_matmul_desc   matmul_descr,
                                         rocblaslt_matrix_layout matA,
                                         rocblaslt_matrix_layout matB,
                                         rocblaslt_matrix_layout matC,
                                         rocblaslt_matrix_layout matD)
{
    if(handle == nullptr || matmul_descr == nullptr || matA == nullptr || matB == nullptr
       || matC == nullptr || matD == nullptr)
    {
        log_error(__func__, "invalid handle pointer");
        return -1;
    }

    if(validateDeviceScalarAlphaType(matmul_descr) != rocblaslt_status_continue)
        return -1;

    hipDataType            a_type              = matA->type;
    hipDataType            b_type              = matB->type;
    hipDataType            c_type              = matC->type;
    hipDataType            d_type              = matD->type;
    rocblaslt_compute_type compute_type        = matmul_descr->compute_type;
    auto&                  gemmData            = matmul_descr->m_data;
    float                  alpha               = 1.f;
    float                  beta                = 0.f;
    constexpr size_t       max_workspace_bytes = 32 * 1024 * 1024;
    void*                  alphaf              = &alpha;
    void*                  betaf               = &beta;
    auto                   prob                = construct_rocblaslt_problem(
        handle, matmul_descr, matA, matB, matC, matD, alphaf, betaf, max_workspace_bytes);
    auto& tensile_data = matmul_descr->m_data;
    auto  sols         = getBestRawSolutions(prob, handle, tensile_data, 1, max_workspace_bytes);

    if(sols.size() && sols.front()->tag == TensileLite::ContractionSolution::MatchingTag::Equal)
    {
        return 1;
    }

    return 0;
}

// Re-reads TENSILE_DB / TENSILE_DB2 / TENSILE_STREAMK5_FORCE_MODE from the
// environment and updates the Debug singleton that lives inside this shared
// library.  Intended for tests that call setenv() in-process after the
// singleton has already been constructed.  Must only be called when no
// concurrent TensileLite operations are in flight.
extern "C" HIPBLASLT_EXPORT void hipblaslt_debug_reload()
{
    TensileLite::Debug::Instance().reloadDebugBitsForTest();
}

// Test support: looks up deviceIds[0..count) in order through one fresh
// ArchNameCache over the given HIP calls, leaving the process cache alone.
// ok[i] is whether lookup i succeeded; on success, the nameSize bytes at
// names + i * nameSize hold its name, truncated and NUL-terminated.
extern "C" HIPBLASLT_EXPORT void
    hipblaslt_arch_name_lookups_for_test(hipError_t (*getDeviceCount)(int*),
                                         hipError_t (*getDeviceProperties)(hipDeviceProp_t*, int),
                                         const int* deviceIds,
                                         size_t     count,
                                         char*      names,
                                         size_t     nameSize,
                                         bool*      ok)
{
    ArchNameCache cache({getDeviceCount, getDeviceProperties});
    for(size_t i = 0; i < count; ++i)
    {
        try
        {
            const std::string& name = cache.get(deviceIds[i]);
            char*              out  = names + i * nameSize;
            size_t             len  = std::min(name.size(), nameSize - 1);
            std::memcpy(out, name.data(), len);
            out[len] = '\0';
            ok[i]    = true;
        }
        catch(const std::exception&)
        {
            ok[i] = false;
        }
    }
}

// Test support, like hipblaslt_debug_reload: the tuning variables are read on
// first use, each file is loaded once per process, and the diagnostics latch
// for the process. Not part of any supported interface.
extern "C" HIPBLASLT_EXPORT void hipblaslt_tuning_reset_for_test()
{
    TensileLite::TuningModeSingleton::getInstance().reloadForTest();
    TensileLite::OverrideMap::getMap().resetForTest();
    OverrideSingleton::getInstance().reloadForTest();
    rocblaslt::OnlineTuner::getInstance().reloadForTest();
    TensileLite::resetTuningDiagnosticsForTest();
    TensileLite::resetReplayLoadForTest();
    ReplayCandidatesByKey::instance().clear();

    auto& counters         = TensileLite::TuningCounters::instance();
    counters.entriesLoaded = 0;
    counters.hits          = 0;
    counters.misses        = 0;
    counters.invalidated   = 0;
    counters.tuned         = 0;
    counters.skipped       = 0;
    counters.attempts      = 0;
    counters.unrecorded    = 0;

    tuningInjectFailureForTest(0);
    static_cast<void>(tuningLastLaunchedIndexForTest());
}

// Make later tuning attempts fail at a chosen stage, so a test can prove each
// failure is handled and latched. See tuningInjectFailureForTest for the
// stages; reset_for_test clears it.
extern "C" HIPBLASLT_EXPORT void hipblaslt_tuning_inject_failure_for_test(int stage)
{
    tuningInjectFailureForTest(stage);
}

// The span tuning gives a tensor it copies or writes, and in *expanded whether
// a stride had to be rounded up to keep it an upper bound. 0 means the span
// cannot be established.
extern "C" HIPBLASLT_EXPORT size_t hipblaslt_tuning_tensor_span_for_test(size_t elementSize,
                                                                         size_t rows,
                                                                         size_t cols,
                                                                         size_t colStride,
                                                                         size_t batchCount,
                                                                         size_t batchStride,
                                                                         int*   expanded)
{
    bool         rounded = false;
    const size_t span    = tuningTensorSpanForTest(
        elementSize, rows, cols, colStride, batchCount, batchStride, &rounded);
    if(expanded)
        *expanded = rounded;
    return span;
}

// The scratch tuning would lay out to measure this matmul, with beta, the
// rotating budget, the cap and the cold and timed launch counts given rather
// than read from the environment. The descriptors are the public ones, with an
// f32 compute type; the pointers are only compared, never dereferenced. Writes
// up to count values, in this order:
//   0 usable, 1 rotation blocks, 2 total bytes
//   3 A, 4 B, 5 C, 6 D, 7 in-place C, 8 E, 9 bias, 10 read bias,
//   11 the caller's extent of the read bias, 12 scale A, 13 scale B,
//   14 alpha vector
//       Each tensor's span in bytes, 0 when the layout has none.
// Returns how many values there are.
extern "C" HIPBLASLT_EXPORT size_t hipblaslt_tuning_scratch_plan_for_test(void*       handle,
                                                                          void*       matmulDesc,
                                                                          void*       matA,
                                                                          void*       matB,
                                                                          void*       matC,
                                                                          void*       matD,
                                                                          const void* A,
                                                                          const void* B,
                                                                          const void* C,
                                                                          void*       D,
                                                                          float       beta,
                                                                          size_t    workspaceBytes,
                                                                          size_t    rotatingBytes,
                                                                          size_t    capBytes,
                                                                          int32_t   coldIters,
                                                                          int32_t   hotIters,
                                                                          uint64_t* values,
                                                                          size_t    count)
{
    const float alpha = 1.0f;
    auto        prob  = construct_rocblaslt_problem(static_cast<rocblaslt_handle>(handle),
                                            static_cast<rocblaslt_matmul_desc>(matmulDesc),
                                            static_cast<rocblaslt_matrix_layout>(matA),
                                            static_cast<rocblaslt_matrix_layout>(matB),
                                            static_cast<rocblaslt_matrix_layout>(matC),
                                            static_cast<rocblaslt_matrix_layout>(matD),
                                            &alpha,
                                            &beta,
                                            workspaceBytes);
    prob.A            = A;
    prob.B            = B;
    prob.C            = C;
    prob.D            = D;
    return tuningScratchPlanForTest(
        prob, rotatingBytes, capBytes, coldIters, hotIters, values, count);
}

// The solution indexes tune mode would measure, under the current tuning
// settings, for the problem hipblasLtMatmulAlgoGetHeuristic builds from these
// descriptors, in order and before the baseline is moved to the front. The
// first count go to indexes. Returns how many there are, 0 when they cannot be
// enumerated.
extern "C" HIPBLASLT_EXPORT size_t hipblaslt_tuning_candidates_for_test(void*  handle,
                                                                        void*  matmulDesc,
                                                                        void*  matA,
                                                                        void*  matB,
                                                                        void*  matC,
                                                                        void*  matD,
                                                                        size_t workspaceBytes,
                                                                        int*   indexes,
                                                                        size_t count)
{
    auto   desc      = static_cast<rocblaslt_matmul_desc>(matmulDesc);
    auto   layoutA   = static_cast<rocblaslt_matrix_layout>(matA);
    int8_t alpha[16] = {0};
    int8_t beta[16]  = {0};
    assignAlphaBeta1(desc->compute_type, layoutA->type, (void*)alpha, (void*)beta);
    auto prob = construct_rocblaslt_problem(static_cast<rocblaslt_handle>(handle),
                                            desc,
                                            layoutA,
                                            static_cast<rocblaslt_matrix_layout>(matB),
                                            static_cast<rocblaslt_matrix_layout>(matC),
                                            static_cast<rocblaslt_matrix_layout>(matD),
                                            &alpha,
                                            &beta,
                                            workspaceBytes);
    return tuningCandidatesForTest(
        prob, static_cast<rocblaslt_handle>(handle), desc->m_data, indexes, count);
}

// The solution the calling thread's last hipblasLtMatmul launched, or -1,
// cleared by reading. The counters say that a lookup matched; only this says
// which kernel ran.
extern "C" HIPBLASLT_EXPORT int hipblaslt_tuning_last_launch_for_test()
{
    return tuningLastLaunchedIndexForTest();
}

// The tallies tests assert on, so they need not scrape log output:
//
//   0 loaded, 1 hits, 2 misses, 3 invalidated
//       The counters, which count lookups.
//   4 shapes, 5 matched, 6 fell back
//       The distinct-shape tally behind the summary line, which is written
//       during static destruction, after any capture a test could install.
//   7 tuned, 8 skipped
//       Tune-mode counters: winners that reached the file, and declines.
//   9 attempts
//       Searches that reached tuning-start, successful or not. The lifecycle
//       lines are bounded per shape, so they cannot show a retry.
//   10 tuned shapes
//       Distinct shapes this process tuned, as the summary line counts them.
//
// Fills up to count values in that order and returns how many there are, so a
// test expecting a different list notices instead of misreading it. New values
// are only ever appended.
extern "C" HIPBLASLT_EXPORT size_t hipblaslt_tuning_stats_for_test(uint64_t* values, size_t count)
{
    const auto& c      = TensileLite::TuningCounters::instance();
    uint64_t    shapes = 0, matched = 0, fellback = 0, tunedShapes = 0;
    TensileLite::tuningLookupTallyForTest(&shapes, &matched, &fellback, &tunedShapes);

    const uint64_t all[] = {c.entriesLoaded.load(),
                            c.hits.load(),
                            c.misses.load(),
                            c.invalidated.load(),
                            shapes,
                            matched,
                            fellback,
                            c.tuned.load(),
                            c.skipped.load(),
                            c.attempts.load(),
                            tunedShapes};

    constexpr size_t known = sizeof(all) / sizeof(all[0]);
    for(size_t i = 0; values && i < count && i < known; i++)
        values[i] = all[i];
    return known;
}

// Test support: the adaptive sm_count_target state of `stream` into `state`,
// a rocblaslt::adaptive_sm::StreamStateForTest of `size` bytes. Returns false
// when adaptive mode is off, the stream has no slot or the size differs.
extern "C" HIPBLASLT_EXPORT bool
    hipblaslt_adaptive_sm_state_for_test(void* handle, hipStream_t stream, void* state, size_t size)
{
    auto*     h    = static_cast<rocblaslt_handle>(handle);
    const int slot = h && h->adaptive_sm ? h->streamSlot(stream) : -1;
    if(slot < 0 || size != sizeof(rocblaslt::adaptive_sm::StreamStateForTest))
        return false;
    *static_cast<rocblaslt::adaptive_sm::StreamStateForTest*>(state)
        = h->adaptive_sm->stateForTest(slot);
    return true;
}

// Test support: an adaptive launch on `stream` with no kernel. `*probe`: the
// launch planned a probe; `*heldBetween`, `*heldAfter`: the slot's lock is
// held while the launch lives and after it ends. Returns false when adaptive
// mode is off or the stream has no slot.
extern "C" HIPBLASLT_EXPORT bool hipblaslt_adaptive_sm_launch_lock_for_test(
    void* handle, hipStream_t stream, bool tiny, bool* probe, bool* heldBetween, bool* heldAfter)
{
    auto*     h    = static_cast<rocblaslt_handle>(handle);
    const int slot = h && h->adaptive_sm ? h->streamSlot(stream) : -1;
    if(slot < 0)
        return false;
    {
        const auto launch = h->adaptive_sm->begin(stream, slot, tiny);
        *probe            = launch.epoch != 0;
        *heldBetween      = launch.holdsLockForTest();
    }
    // This thread no longer holds the lock, so try_lock is well defined.
    *heldAfter = h->adaptive_sm->lockedForTest(slot);
    return true;
}

// Test support: adaptive re-selections memoised for a matmul desc.
extern "C" HIPBLASLT_EXPORT size_t hipblaslt_adaptive_reselections_for_test(void* matmulDesc)
{
    return matmulDesc
               ? adaptiveReselectionCount(static_cast<rocblaslt_matmul_desc>(matmulDesc)->m_data)
               : 0;
}

// Test support: the flag the HIPBLASLT_CHECK_NUMERICS scanner claims with
// atomicCAS, or null when checking is off for the handle.
extern "C" HIPBLASLT_EXPORT void* hipblaslt_check_numerics_flag_for_test(void* handle)
{
    return handle ? static_cast<rocblaslt_handle>(handle)->check_numerics_flag : nullptr;
}
