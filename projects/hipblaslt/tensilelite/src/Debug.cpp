/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <Tensile/Debug.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <mutex>
#include <string>

#ifndef DEBUG_SM
#define DEBUG_SM 0
#endif

#ifndef DEBUG_SM2
#define DEBUG_SM2 0
#endif

namespace TensileLite
{
    std::once_flag debug_init;

    namespace
    {
        int readTilewrightBank()
        {
            const char* bank = std::getenv("TENSILE_TILEWRIGHT_BANK");
            if(!bank)
                return -1;
            return strtol(bank, nullptr, 0) != 0 ? 1 : 0;
        }

        // Kept outside Debug so that the class layout stays the same.
        std::atomic<int>& tilewrightBankSetting()
        {
            static std::atomic<int> setting{readTilewrightBank()};
            return setting;
        }
    }

    bool Debug::printPropertyEvaluation() const
    {
        return m_value & (0x2 | 0x4);
    }

    bool Debug::printDeviceSelection() const
    {
        return m_value & 0x8;
    }

    bool Debug::printPredicateEvaluation() const
    {
        return m_value & 0x10;
    }

    bool Debug::printPredicateEvaluationVerbose() const
    {
        return m_value & 0x40000;
    }

    bool Debug::printCodeObjectInfo() const
    {
        return m_value & 0x20;
    }

    bool Debug::printKernelArguments() const
    {
        return m_value & 0x40;
    }

    bool Debug::printTensorInfo() const
    {
        return m_value & 0x80;
    }

    bool Debug::printTensorModeHex() const
    {
        return m_value & 0x800;
    }

    bool Debug::printDataInit() const
    {
        return m_value & 0x1000;
    }

    bool Debug::printLibraryVersion() const
    {
        return m_value & 0x2000;
    }

    bool Debug::printLookupEfficiency() const
    {
        return m_value & 0x4000;
    }

    bool Debug::printWinningKernelName() const
    {
        return m_value & 0x8000;
    }

    bool Debug::printSolutionSelectionTime() const
    {
        return m_value & 0x10000;
    }

    bool Debug::printLibraryLogicIndex() const
    {
        return m_value & 0x20000;
    }

    bool Debug::printStreamKModeSelection() const
    {
        return m_value & 0x100000;
    }

    bool Debug::printPersistentLaunchSummary() const
    {
        return m_value & 0x200000;
    }

    bool Debug::printStreamKLaunchSummary() const
    {
        return printPersistentLaunchSummary();
    }

    bool Debug::printNoSolutionUniformSummationOrder() const
    {
        return m_value & 0x400000;
    }

    bool Debug::bypassUniformSummationOrderRefusals() const
    {
        return m_usoBypassRefusals;
    }

    bool Debug::naivePropertySearch() const
    {
        return m_naivePropertySearch;
    }

    bool Debug::skipKernelLaunch() const
    {
        return m_value2 & 0x1;
    }

    bool Debug::useStreamKDataParrallel() const
    {
        return m_dataParallel;
    }

    int Debug::streamK5ForceMode() const
    {
        return m_streamK5ForceMode;
    }

    int Debug::useExperimentalSelection() const
    {
        return m_experimentSelection;
    }

    std::string Debug::getMetric() const
    {
        return m_metric;
    }

    bool Debug::getBenchmark() const
    {
        return m_benchmark;
    }

    int Debug::getSolutionIndex() const
    {
        return m_solution_index;
    }

    bool Debug::usePredictionLibrary() const
    {
        return m_predictionLib;
    }

    bool Debug::useTilewright() const
    {
        return m_tilewright;
    }

    int Debug::tilewrightBank() const
    {
        return tilewrightBankSetting().load(std::memory_order_relaxed);
    }

    bool Debug::tilewrightPrepare() const
    {
        static bool const prepare = [] {
            const char* value = std::getenv("TENSILE_TILEWRIGHT_PREPARE");
            return !value || strtol(value, nullptr, 0) != 0;
        }();
        return prepare;
    }

    int Debug::getGridbasedTopSols() const
    {
        return m_gridbasedTopSols;
    }

    bool Debug::gridBasedKDTree() const
    {
        return m_gridbasedKdTree;
    }

    bool Debug::gridBasedBatchExp() const
    {
        return m_gridbasedBatchExp;
    }

    bool Debug::useMeshBasedLibrary() const
    {
        return m_meshbasedLib;
    }

    bool Debug::disableStaggerU() const
    {
        return m_disableStaggerU;
    }

    Debug& Debug::Instance()
    {
        static Debug instance;

        return instance;
    }

    Debug::Debug()
        : m_value(DEBUG_SM)
        , m_value2(DEBUG_SM2)
    {
        const char* db = std::getenv("TENSILE_DB");
        if(db)
            m_value = strtol(db, nullptr, 0);

        const char* db2 = std::getenv("TENSILE_DB2");
        if(db2)
            m_value2 = strtol(db2, nullptr, 0);

        const char* naive = std::getenv("TENSILE_NAIVE_SEARCH");
        if(naive)
            m_naivePropertySearch = strtol(naive, nullptr, 0) != 0;

        const char* exp_streamkDP = std::getenv("TENSILE_STREAMK_DATA_PARALLEL");
        if(exp_streamkDP)
            m_dataParallel = strtol(exp_streamkDP, nullptr, 0) != 0;

        // StreamK=5 hybrid-mode debug override (-1=respect API, 0=static, 1=dynamic).
        // Non-numeric or out-of-range values are ignored (not silently coerced to 0).
        const char* sk5Force = (std::getenv("TENSILE_PERSISTENT_HYBRID_FORCE_MODE") ? std::getenv("TENSILE_PERSISTENT_HYBRID_FORCE_MODE") : std::getenv("TENSILE_STREAMK5_FORCE_MODE"));
        if(sk5Force)
        {
            char* end = nullptr;
            const long val = strtol(sk5Force, &end, 0);
            if(end != sk5Force && *end == '\0' && val >= -1 && val <= 1)
                m_streamK5ForceMode = static_cast<int>(val);
        }

        const char* exp_select = std::getenv("TENSILE_SOLUTION_SELECTION_METHOD");
        if(exp_select)
            m_experimentSelection = strtol(exp_select, nullptr, 0);

        const char* prediction_only = std::getenv("TENSILE_PREDICTION_LIB");
        if(prediction_only)
            m_predictionLib = strtol(prediction_only, nullptr, 0) != 0;

        const char* tilewright = std::getenv("TENSILE_USE_TILEWRIGHT");
        if(tilewright)
            m_tilewright = strtol(tilewright, nullptr, 0) != 0;

        const char* solution_index = std::getenv("TENSILE_SOLUTION_INDEX");
        if(solution_index)
            m_solution_index = strtol(solution_index, nullptr, 0);

        const char* tensile_metric = std::getenv("TENSILE_METRIC");
        if(tensile_metric)
            m_metric = tensile_metric;

        const char* gridbasedTopSols = std::getenv("GRIDBASED_TOPSOLS");
        if(gridbasedTopSols)
            m_gridbasedTopSols = strtol(gridbasedTopSols, nullptr, 0);

        const char* tensile_benchmark = std::getenv("TENSILE_BENCHMARK");
        if(tensile_benchmark)
            m_benchmark = strtol(tensile_benchmark, nullptr, 0) != 0;

        const char* tensile_gridbased_kdtree = std::getenv("TENSILE_GRIDBASED_KDTREE");
        if(tensile_gridbased_kdtree)
            m_gridbasedKdTree = strtol(tensile_gridbased_kdtree, nullptr, 0) != 0;

        const char* tensile_gridbased_batch_exp = std::getenv("TENSILE_GRIDBASED_BATCH_EXP");
        if(tensile_gridbased_batch_exp)
            m_gridbasedBatchExp = strtol(tensile_gridbased_batch_exp, nullptr, 0) != 0;

        const char* tensile_meshbased_lib = std::getenv("TENSILE_USE_MESHBASED");
        if(tensile_meshbased_lib)
            m_meshbasedLib = strtol(tensile_meshbased_lib, nullptr, 0) != 0;

        const char* tensile_marker = std::getenv("TENSILE_ENABLE_MARKER");
        if(tensile_marker)
        {
            m_printMarker = strtol(tensile_marker, nullptr, 0) != 0;
#ifndef Tensile_ENABLE_MARKER
            if(m_printMarker)
                printf("TENSILE_ENABLE_MARKER is not supported in this build. Please rebuild with "
                       "-DTensile_ENABLE_MARKER=ON\n");
#endif
        }

        const char* tensile_disable_staggerU = std::getenv("TENSILE_DISABLE_STAGGERU");
        if(tensile_disable_staggerU)
            m_disableStaggerU = strtol(tensile_disable_staggerU, nullptr, 0) != 0;

        if(const char* bypass = std::getenv("HIPBLASLT_USO_BYPASS_REFUSALS"))
        {
            std::string v(bypass);
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            m_usoBypassRefusals = v == "1" || v == "on" || v == "true";
            if(m_usoBypassRefusals)
                std::fprintf(stderr,
                             "hipBLASLt warning: HIPBLASLT_USO_BYPASS_REFUSALS is set: when "
                             "uniform summation order is on, kernels it refuses are still "
                             "selected and launched, and the guarantee no longer holds\n");
        }
    }

    void Debug::reloadDebugBitsForTest()
    {
        const char* db = std::getenv("TENSILE_DB");
        m_value        = db ? static_cast<int>(strtol(db, nullptr, 0)) : DEBUG_SM;

        const char* db2 = std::getenv("TENSILE_DB2");
        m_value2        = db2 ? static_cast<int>(strtol(db2, nullptr, 0)) : DEBUG_SM2;

        const char* prediction_only = std::getenv("TENSILE_PREDICTION_LIB");
        m_predictionLib             = prediction_only && strtol(prediction_only, nullptr, 0) != 0;

        const char* tilewright = std::getenv("TENSILE_USE_TILEWRIGHT");
        m_tilewright           = tilewright && strtol(tilewright, nullptr, 0) != 0;

        tilewrightBankSetting().store(readTilewrightBank(), std::memory_order_relaxed);

        const char* sk5Force    = (std::getenv("TENSILE_PERSISTENT_HYBRID_FORCE_MODE") ? std::getenv("TENSILE_PERSISTENT_HYBRID_FORCE_MODE") : std::getenv("TENSILE_STREAMK5_FORCE_MODE"));
        m_streamK5ForceMode     = -1;
        if(sk5Force)
        {
            char*      end = nullptr;
            const long val = strtol(sk5Force, &end, 0);
            if(end != sk5Force && *end == '\0' && val >= -1 && val <= 1)
                m_streamK5ForceMode = static_cast<int>(val);
        }

        const char* meshbasedLib = std::getenv("TENSILE_USE_MESHBASED");
        m_meshbasedLib = meshbasedLib ? strtol(meshbasedLib, nullptr, 0) != 0 : true;

        const char* predictionLib = std::getenv("TENSILE_PREDICTION_LIB");
        m_predictionLib = predictionLib ? strtol(predictionLib, nullptr, 0) != 0 : false;
    }

} // namespace TensileLite
