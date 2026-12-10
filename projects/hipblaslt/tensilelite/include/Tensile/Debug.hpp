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

#pragma once

#include <cstdlib>
#include <string>
#include <tensilelitehost/export.h>

#ifdef Tensile_ENABLE_MARKER
#include <roctracer/roctx.h>
#endif

namespace TensileLite
{
    /**
     * @brief Common place for defining flags which enable debug behaviour.
     */
    class TENSILELITEHOST_EXPORT Debug
    {
    public:
        static Debug& Instance();

        bool printPropertyEvaluation() const;
        bool printPredicateEvaluation() const;
        bool printPredicateEvaluationVerbose() const;
        bool printDeviceSelection() const;
        bool printCodeObjectInfo() const;
        bool printKernelArguments() const;
        bool printDataInit() const;
        bool printTensorInfo() const; // print tensor dims, strides, memory sizes
        bool printTensorModeHex() const; // if tensors are printed, use hexadecimal output format
        bool printLibraryVersion() const;
        bool printLookupEfficiency() const;
        bool printWinningKernelName() const;

        // Re-reads TENSILE_DB, TENSILE_DB2, TENSILE_PREDICTION_LIB,
        // TENSILE_USE_TILEWRIGHT, TENSILE_TILEWRIGHT_BANK,
        // TENSILE_STREAMK5_FORCE_MODE and TENSILE_USE_MESHBASED from the
        // environment and updates cached state.  Only these settings are
        // refreshed; all other env-driven
        // settings remain at their initial values.
        // Intended for tests that call setenv() in-process after the singleton has
        // already been constructed.
        //
        // Thread safety: must only be called when no concurrent TensileLite
        // operations are in flight (e.g., between GEMM calls in a serial test).
        void reloadDebugBitsForTest();

        bool usePredictionLibrary() const;

        bool useTilewright() const;

        // TENSILE_TILEWRIGHT_BANK: 1 when tilewright also ranks the problem type's
        // Equality kernels, 0 when it ranks only the Prediction kernels, -1 when
        // unset (the model decides). Re-read by reloadDebugBitsForTest().
        int tilewrightBank() const;

        // TENSILE_TILEWRIGHT_PREPARE=0: a tilewright ranker builds its per-cell
        // data on first use instead of when it is made.
        bool tilewrightPrepare() const;

        bool printLibraryLogicIndex() const;

        // Reports the effective Stream-K (SK5 hybrid) scheduling mode selected at
        // runtime by streamK5EffectiveDynamic(). Gated by TENSILE_DB bit 0x100000.
        bool printStreamKModeSelection() const;

        // Emits the canonical persistent launch summary. Actual StreamK
        // launches also retain their compatibility decision fields. Purely
        // observational; TENSILE_DB bit 0x200000 retains its existing meaning.
        bool printPersistentLaunchSummary() const;
        // Legacy source/ABI accessor for the same diagnostic control.
        bool printStreamKLaunchSummary() const;

        // Reports, on stderr, every problem for which solution selection came
        // back with nothing, together with the uniform-summation-order clauses
        // that eliminated the candidates. Answers "why does my problem have no
        // solution when uniform summation order is on" without requiring the
        // gate to be re-derived from outside the library. Gated by TENSILE_DB
        // bit 0x400000: a dedicated bit, so it can be turned on by itself
        // without also enabling per-call tracing or the StreamK launch summary
        // on 0x200000 above.
        bool printNoSolutionUniformSummationOrder() const;

        // Debug override from HIPBLASLT_USO_BYPASS_REFUSALS (1, on or true): when the uniform
        // summation order is on, its selection filter and launch gate admit every kernel
        // instead of refusing one. The USO launch arguments are unchanged.
        bool bypassUniformSummationOrderRefusals() const;

        bool naivePropertySearch() const;

        bool skipKernelLaunch() const;

        bool useStreamKDataParrallel() const;

        // SK5 hybrid mode debug override.
        // Return value semantics:
        //   -1 -> respect the API attribute / GemmPreference setting
        //    0 -> force the static (SK3) path
        //    1 -> force the dynamic (SK4) path
        // Sourced from the TENSILE_STREAMK5_FORCE_MODE environment variable.
        int streamK5ForceMode() const;

        int useExperimentalSelection() const;

        std::string getMetric() const;

        bool getBenchmark() const;

        int getSolutionIndex() const;

        bool printSolutionSelectionTime() const;

        int getGridbasedTopSols() const;

        bool printStreamKGridInfo() const;

        bool gridBasedKDTree() const;

        bool gridBasedBatchExp() const;

        bool useMeshBasedLibrary() const;

        bool disableStaggerU() const;

        __attribute__((always_inline)) inline void markerStart(const char* name) const
        {
#ifdef Tensile_ENABLE_MARKER
            if(m_printMarker)
            {
                roctxRangePush(name);
            }
#endif
        }

        __attribute__((always_inline)) inline void markerStart(const char*        name,
                                                               const std::string& objPath) const
        {
#ifdef Tensile_ENABLE_MARKER
            if(m_printMarker)
            {
                std::string s = name + std::string(": ") + objPath;
                roctxRangePush(s.c_str());
            }
#endif
        }

        __attribute__((always_inline)) inline void markerStop() const
        {
#ifdef Tensile_ENABLE_MARKER
            if(m_printMarker)
            {
                roctxRangePop();
            }
#endif
        }

    private:
        int         m_value;
        int         m_value2;
        bool        m_naivePropertySearch = false;
        bool        m_dataParallel        = false;
        int         m_experimentSelection = 0;
        int         m_solution_index      = -1;
        bool        m_predictionLib       = false;
        bool        m_tilewright          = false;
        std::string m_metric              = "";
        int         m_gridbasedTopSols    = 1;
        bool        m_benchmark           = false;
        bool        m_gridbasedKdTree     = false;
        bool        m_gridbasedBatchExp   = false;
        bool        m_meshbasedLib        = true;
        bool        m_printMarker         = false;
        bool        m_disableStaggerU     = false;
        bool        m_usoBypassRefusals   = false;
        // -1 = unset (use API attribute); 0 = force static SK3; 1 = force dynamic SK4
        int         m_streamK5ForceMode   = -1;

        Debug();
    };
} // namespace TensileLite
