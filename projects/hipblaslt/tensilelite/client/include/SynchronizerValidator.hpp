// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/*! \file
 * \brief Post-launch dirty-buffer check for the shared Synchronizer buffer.
 *
 * The standalone benchmark client reuses each problem's Synchronizer
 * buffer across solutions. Stream-K uses it for queue counters and fixup
 * flags; GSU MultipleBufferSingleKernel and output-amax use it for
 * synchronization. Each consumer must leave the buffer at zero on exit.
 * Residue is silent -- it corrupts a later launch, not the one that left it --
 * so this listener checks the buffer, fails the run on any nonzero int, and
 * clears it so it is reported once. Buffers declared too narrow to scan in
 * full produce a warning and are skipped.
 *
 * The check OR-reduces the buffer on the GPU, on the client's stream, and
 * reads back the 4-byte result; only a nonzero result reads the whole buffer
 * back to build the diagnostic. Under the FFM emulator (HSA_MODEL_MEMFILE),
 * and when the reduction kernel has no code object for the device, the whole
 * buffer is read back and reduced on the host instead.
 *
 * The check covers every launch of a solution: main calls beginRunIteration()
 * (which takes each device's current inputs) before each run iteration's
 * launches and calls
 * checkRunIteration() at its end (GuardPageAll solutions run two iterations,
 * and the second one places the buffer at a different address), and
 * postSolution() checks launches an exception left unchecked, then reports
 * the solution's verdict.
 *
 * On by default (GlobalParameters CheckSynchronizer); --check-synchronizer=0
 * turns it off. A default must not change what a config does, so the listener
 * is passive and skips solutions known not to use the Synchronizer.
 */

#pragma once

#include "DeviceContext.hpp"
#include "RunListener.hpp"

#include "ProgramOptions.hpp"

#include <Tensile/ContractionProblem.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace TensileLite
{
    namespace Client
    {
        struct SynchronizerResidue
        {
            size_t totalInts   = 0;
            size_t nonzeroInts = 0;
            size_t firstInt    = 0;
        };

        /// Scans *bytes* of *host* for nonzero data. Returns false when clean,
        /// leaving *out* untouched; otherwise fills *out* and returns true.
        bool scanSynchronizerResidue(uint8_t const* host, size_t bytes, SynchronizerResidue& out);

        /// Returns true when the solution might read or write the Synchronizer
        /// buffer (StreamK flags, GSU-MultiBuffer, amax, custom workspace,
        /// post-kernel arguments, FusedA2A).  Returns true conservatively when the
        /// solution is unknown.
        /// Shared by SynchronizerValidator (to decide whether to scan) and
        /// DataInitialization (to decide whether to zero the buffer on a cache hit).
        inline bool solutionMayUseSynchronizer(ContractionSolution const* solution)
        {
            if(solution == nullptr)
                return true;

            auto const& sm               = solution->sizeMapping;
            auto const& ck               = solution->customKernel;
            bool const  partialReduction = sm.requiresPartialReduction();
            bool const  customStreamK    = ck.workspaceType == CustomWorkspaceType::StreamK
                                        || ck.workspaceType == CustomWorkspaceType::StreamKWithReduction
                                        || solution->usesRocRollerStreamK();
            bool const  mbsk             = sm.globalAccumulation == 3 || sm.adaptiveGemmGSUA == 1;
            bool const  handwritten      = !ck.name.empty() && !ck.generated;
            auto const  usesSync         = [](std::vector<CustomArgDefinition> const& args) {
                return std::any_of(args.begin(), args.end(), [](CustomArgDefinition const& a) {
                    return a.semantic == CustomArgSemantic::AddressFlags
                           || a.semantic == CustomArgSemantic::AddressSynchronizer
                           || a.semantic == CustomArgSemantic::AmaxSync;
                });
            };
            bool const customArg
                = handwritten
                  && (usesSync(ck.args)
                      || std::any_of(ck.postKernels.begin(),
                                     ck.postKernels.end(),
                                     [&](CustomPostKernel const& p) { return usesSync(p.args); }));
            return partialReduction || customStreamK || mbsk || customArg
                   || solution->problemType.outputAmaxD
                   || solution->problemType.fusedA2A != FusedA2A::Disabled;
        }

        class ClientProblemFactory;

        class SynchronizerValidator : public RunListener
        {
        public:
            SynchronizerValidator(po::variables_map const& args);
            virtual ~SynchronizerValidator();

            virtual bool needMoreBenchmarkRuns() const override
            {
                return false;
            }
            virtual void preBenchmarkRun() override {}
            virtual void postBenchmarkRun() override {}

            virtual void preProblem(ContractionProblem* const problem) override;
            virtual void postProblem() override {}

            virtual void preSolution(ContractionSolution* const solution) override;
            // Checks launches the end-of-iteration check missed (an exception
            // ended the iteration), then reports. Never throws.
            virtual void postSolution() override;

            /// Takes the inputs the run iteration's kernels are solved with (each
            /// device's inputArr: one per rotating buffer), before its launches.
            void beginRunIteration();

            /// Checks the buffers after the launches of one run iteration,
            /// before the next iteration's input reset. Does nothing if nothing
            /// launched since the last check. Throws on a HIP error (e.g. a
            /// kernel fault surfacing in the readback), after marking the
            /// solution failed.
            void checkRunIteration();

            // Passive: inspect launches other listeners drive, never request
            // one. Configs with NumElementsToValidate 0 and SyncsPerBenchmark 0
            // launch no kernels by design; requesting a run there would cost
            // NumWarmups launches per solution and observe nothing. Where
            // nothing launches there is no residue, so this costs no coverage.
            virtual bool needMoreRunsInSolution() const override
            {
                return false;
            }
            virtual size_t numWarmupRuns() override
            {
                return 0;
            }
            virtual void setNumWarmupRuns(size_t count) override {}
            virtual void preWarmup() override
            {
                m_launchedSinceCheck = true;
            }
            virtual void postWarmup(TimingEvents const& startEvents,
                                    TimingEvents const& stopEvents) override
            {
            }
            // Not a check point: later launches of the iteration would go
            // unobserved (see checkRunIteration()).
            virtual void validateWarmups(std::vector<size_t> const& slots,
                                         TimingEvents const&        startEvents,
                                         TimingEvents const&        stopEvents) override
            {
            }

#if TENSILELITE_CLIENT_ENABLE_ROCPROFSDK
            virtual void preProfiler() override
            {
                m_launchedSinceCheck = true;
            }
#endif

            virtual size_t numSyncs() override
            {
                return 0;
            }
            virtual void setNumSyncs(size_t count) override {}
            virtual void preSyncs() override {}
            virtual void postSyncs() override {}

            virtual size_t numEnqueuesPerSync() override
            {
                return 0;
            }
            virtual void setNumEnqueuesPerSync(size_t count) override {}
            virtual void preEnqueues() override
            {
                m_launchedSinceCheck = true;
            }
            virtual void postEnqueues(TimingEvents const& startEvents,
                                      TimingEvents const& stopEvents) override
            {
            }
            // Checked only with validate-after-enqueues (off by default: the readback
            // synchronizes the stream, perturbing the back-to-back cadence these
            // enqueues exercise). The run iteration's check covers these launches anyway.
            virtual void validateEnqueues(std::vector<size_t> const& slots,
                                          TimingEvents const&        startEvents,
                                          TimingEvents const&        stopEvents) override;

            virtual void finalizeReport() override {}

            virtual int error() const override
            {
                return m_errorsReported;
            }

            void setSplit(ClientProblemFactory const* split)
            {
                m_split = split;
            }

        private:
            // Each enclosing phase needs its own family. TimingRec retains the name pointer,
            // so all names have static storage rather than being assembled during the check.
            struct CheckTimers
            {
                char const* check;
                char const* reduce;
                char const* readback;
                char const* scan;
                char const* inactive;
                char const* noBuffer;
            };
            inline static constexpr CheckTimers runIterationTimers{"synchronizer_check",
                                                                   "synchronizer_reduce",
                                                                   "synchronizer_readback",
                                                                   "synchronizer_scan",
                                                                   "synchronizer_inactive",
                                                                   "synchronizer_no_buffer"};
            inline static constexpr CheckTimers afterEnqueuesTimers{
                "synchronizer_check_after_enqueues",
                "synchronizer_reduce_after_enqueues",
                "synchronizer_readback_after_enqueues",
                "synchronizer_scan_after_enqueues",
                "synchronizer_inactive_after_enqueues",
                "synchronizer_no_buffer_after_enqueues"};
            inline static constexpr CheckTimers postSolutionTimers{
                "synchronizer_check_post_solution",
                "synchronizer_reduce_post_solution",
                "synchronizer_readback_post_solution",
                "synchronizer_scan_post_solution",
                "synchronizer_inactive_post_solution",
                "synchronizer_no_buffer_post_solution"};
            inline static constexpr CheckTimers flagBlockTimers{
                "synchronizer_flag_check_post_solution",
                "synchronizer_flag_reduce_post_solution",
                "synchronizer_flag_readback_post_solution",
                "synchronizer_flag_scan_post_solution",
                nullptr,
                nullptr};

            ContractionProblem* deviceProblem(int deviceId) const;

            /// Checks the launches since the last check, if any (with the
            /// iteration's inputs); marks the solution failed if dirty or if
            /// the check throws, and rethrows.
            void checkLaunches(char const* stage, CheckTimers const& timers);

            /// Checks the iteration's inputs after launches, marking the solution
            /// failed and rethrowing if the check throws. A launch with no captured
            /// inputs is an error: beginRunIteration() was not called.
            void checkAfterLaunch(char const* stage, CheckTimers const& timers);

            /// Checks every distinct Synchronizer buffer reachable from the
            /// iteration's inputs (rotating buffers may share it or not).
            /// `stage` names the launch phase, for the diagnostic.
            void checkInputs(char const* stage, CheckTimers const& timers);

            /// Reads back one buffer, re-zeroing it only when dirty.
            /// Returns false when dirty.
            bool checkBuffer(int                           deviceId,
                             ContractionProblemGemm const& problem,
                             void*                         deviceSynchronizer,
                             char const*                   stage,
                             size_t                        gemmIdx,
                             CheckTimers const&            timers);

            /// Reads back *bytes* at *device*, re-zeroing them only when dirty.
            /// Returns false when dirty.
            bool checkRegion(int                deviceId,
                             void*              device,
                             size_t             bytes,
                             std::string const& what,
                             CheckTimers const& timers);

            /// The stream of the device the validator was given for *deviceId*
            /// (nullptr if it has none).
            hipStream_t streamOf(int deviceId) const;

            /// Pinned host staging buffer of at least *bytes*, grown on demand
            /// and reused across launches.
            uint8_t* stagingBuffer(size_t bytes);

            bool                m_enabled      = false;
            bool                m_validateAfterEnqueues = false;
            // Reduce on the host: under the FFM emulator, or once the reduction
            // kernel turned out to have no code object for a device.
            bool m_hostReduction = false;
            // One narrow-alpha warning per run, not one per solution.
            bool                m_narrowAlphaWarned = false;
            ContractionProblem* m_problem      = nullptr;
            ClientProblemFactory const* m_split = nullptr;
            uint8_t*            m_staging      = nullptr;
            size_t              m_stagingBytes = 0;
            // The current run iteration's inputs per device: their buffer addresses
            // depend on the iteration (GuardPageFront / GuardPageBack).
            struct DeviceInputs
            {
                int                                         deviceId = 0;
                std::vector<std::shared_ptr<ProblemInputs>> inputs;
            };
            std::vector<DeviceInputs> m_iterationInputs;
            // The GPU reduction's result word per device, and its pinned readback target.
            std::map<int, uint32_t*> m_deviceAny;
            uint32_t*                m_hostAny = nullptr;
            // Set by the pre-launch hooks, cleared by a check.
            bool m_launchedSinceCheck = false;

        protected:
            // Keep device transfers overridable for host-only lifecycle tests.
            virtual uint8_t* readBuffer(int deviceId, void* device, size_t bytes);
            virtual void     clearBuffer(int deviceId, void* device, size_t bytes);
            /// ORs the buffer's 32-bit words into a result word on the device and
            /// reads it back. Returns false, leaving *any* untouched and launching
            /// nothing, when the kernel has no code object for the device; throws on
            /// any HIP error.
            virtual bool
                reduceBuffer(int deviceId, void const* device, size_t bytes, uint32_t& any);

            /// Whether the check should do anything right now: switched on, and
            /// the solution in hand may use the Synchronizer.
            bool active() const
            {
                return m_enabled && m_mayUseSynchronizer;
            }

            // Protected so a test-only subclass can drive these without a GPU.
            bool m_failedInSolution = false;
            int  m_errorsReported  = 0;
            // Whether the solution in hand may use the Synchronizer. True for
            // an unknown solution, so an unrecognised launch is scanned rather
            // than silently skipped.
            bool m_mayUseSynchronizer = true;
        };
    } // namespace Client
} // namespace TensileLite
