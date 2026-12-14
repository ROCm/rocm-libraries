/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022 Advanced Micro Devices, Inc. All rights reserved.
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

#include <Tensile/AMDGPU.hpp>
#include <Tensile/LongPath.hpp>
#include <Tensile/ReadMostlyMap.hpp>
#include <Tensile/Tensile.hpp>
#include <hip/hip_runtime.h>
#include <unordered_set>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    namespace hip
    {
        /// Whose failure an unrecordable launch event is. Strict returns it as
        /// the launch's error; BestEffort costs the measurement, not the launch,
        /// and leaves no error behind.
        enum class EventRecording
        {
            Strict,
            BestEffort,
        };

        class TENSILELITEHOST_EXPORT SolutionAdapter : public TensileLite::SolutionAdapter
        {
        public:
            // Keep file-module operations together so load/recovery behavior can
            // be tested without a GPU or process-wide HIP symbol interposition.
            struct ModuleApi
            {
                decltype(&hipModuleLoad)     load         = hipModuleLoad;
                decltype(&hipModuleUnload)   unload       = hipModuleUnload;
                decltype(&hipGetLastError)   getLastError = hipGetLastError;
                decltype(&hipModuleLoadData) loadData     = hipModuleLoadData;
                // Gives the path to open a code object with. When it differs
                // from the path given, hipModuleLoad could not open the file,
                // so the adapter reads it and calls loadData instead.
                decltype(&longPathSafe)         resolvePath = longPathSafe;
                decltype(&hipModuleGetFunction) getFunction = hipModuleGetFunction;
            };

            SolutionAdapter();
            explicit SolutionAdapter(ModuleApi moduleApi);
            SolutionAdapter(bool debug);
            SolutionAdapter(bool debug, std::string const& name);
            ~SolutionAdapter();

            virtual std::string name() const
            {
                return m_name;
            }

            void codeObjectDir(std::string codeObjectDir);

            // Record the normalized helper-code-object location before a
            // primary code-object load can need module-reload recovery.
            void setLazyLoadingContext(std::string architecture, std::string codeObjectDir);

            hipError_t loadCodeObjectFile(std::string const& path);

            hipError_t initializeLazyLoading(std::string architecture, std::string codeObjectDir);

            hipError_t loadCodeObject(const void* image);

            hipError_t loadCodeObjectBytes(std::vector<uint8_t> const& bytes);

            void loadEmbeddedCodeObjects();
            void loadEmbeddedCodeObjects(std::string const& key);

            hipError_t launchKernel(KernelInvocation const& kernel);
            hipError_t launchKernel(KernelInvocation const& kernel,
                                    hipStream_t             stream,
                                    hipEvent_t              startEvent,
                                    hipEvent_t              stopEvent,
                                    bool                    isKernelLoaded = false);

            hipError_t launchKernels(std::vector<KernelInvocation> const& kernels);

            hipError_t launchKernels(std::vector<KernelInvocation> const& kernels,
                                     hipStream_t                          stream,
                                     hipEvent_t                           startEvent,
                                     hipEvent_t                           stopEvent,
                                     bool                                 isKernelLoaded = false);

            // With EventRecording::BestEffort a swallowed start also skips the
            // stop. An overload, because the existing mangled name is part of the
            // installed ABI.
            hipError_t launchKernels(std::vector<KernelInvocation> const& kernels,
                                     hipStream_t                          stream,
                                     hipEvent_t                           startEvent,
                                     hipEvent_t                           stopEvent,
                                     bool                                 isKernelLoaded,
                                     EventRecording                       recording);

            hipError_t launchKernels(std::vector<KernelInvocation> const& kernels,
                                     hipStream_t                          stream,
                                     std::vector<hipEvent_t> const&       startEvents,
                                     std::vector<hipEvent_t> const&       stopEvents);

            bool FindCodeObject(std::string const& codeObjectFile);

#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            // A local code object is named by absolute path and kept apart from
            // the shipped modules: it is loaded at most once per adapter, never
            // retried through out-of-memory recovery, and unloaded only with
            // the adapter. Its kernels resolve only against their own module,
            // so a name shared with a shipped kernel cannot pick the wrong code.
            static bool isLocalCodeObject(std::string const& codeObjectFile);

            hipError_t loadLocalCodeObject(std::string const& path);

            // Loads `path` first if needed. Returns hipErrorNotFound only when
            // the module loaded but does not export `name`.
            hipError_t
                getLocalKernel(hipFunction_t& rv, std::string const& path, std::string const& name);

            size_t localCodeObjectCount();
#endif

            // codeObjectFile, when given, names the code object the kernel is
            // in, so the lookup can start in that module. A helper kernel's
            // lookup starts in the helper code object instead.
            hipError_t initKernel(std::string const& name,
                                  std::string const& codeObjectFile = {},
                                  bool               helperKernel   = false);

            hipError_t initKernels(std::vector<std::string> const& kernelNames);

            // I-cache rotation: load `extraCopies` additional independent
            // hipModule_t handles for `path`. Each call to hipModuleLoad
            // allocates fresh device memory for the code object, so the
            // resulting handles map to distinct device PCs - the prerequisite
            // for I-cache cold misses on rotation. The original handle (if
            // any) is left untouched; this function only appends extras.
            hipError_t loadCodeObjectFileExtraCopies(std::string const& path, int extraCopies);

            // Load extra rotation copies of Kernels.so so each rotation slot
            // mirrors m_modules (main .co + helper bundle). extraCopies==0 uses
            // the count already established by loadCodeObjectFileExtraCopies.
            hipError_t loadHelperKernelExtraCopies(int extraCopies = 0);

            // Select which rotation copy the next launchKernel uses.
            // idx 0 = original m_modules (default). idx>0 selects the
            // matching slot in m_extraModuleCopies[idx - 1].
            void selectRotationCopy(int idx);

            // Total module sets available for rotation
            // (1 = original only, 2 = +1 extra copy, etc.).
            int numRotationModules();

            // Automatic code object rotation, for benchmarks that must start every kernel with
            // a cold instruction cache. With extraCopies > 0, every code object file loaded
            // afterwards is also loaded extraCopies more times at other device addresses, and
            // each kernel launch uses the next copy in turn, so no launch finds its code in the
            // instruction cache. Must be called before the first code object is loaded:
            // hipErrorNotSupported otherwise, and hipErrorInvalidValue for a negative count. 0
            // (the default) disables it. Code objects loaded from memory are not rotated.
            hipError_t setCodeObjectRotation(int extraCopies);
            // The extra copy count set by setCodeObjectRotation; 0 once a failed
            // copy load or an out-of-memory retry has turned rotation off.
            int codeObjectRotation() const;

        private:
            // startSwallowed carries the first kernel's start record to the last
            // kernel's stop. copyIdx is the rotation copy the kernel runs from; every
            // kernel of one launchKernels call gets the same one.
            hipError_t launchKernelMeasured(KernelInvocation const& kernel,
                                            hipStream_t             stream,
                                            hipEvent_t              startEvent,
                                            hipEvent_t              stopEvent,
                                            bool                    isKernelLoaded,
                                            EventRecording          recording,
                                            bool&                   startSwallowed,
                                            int                     copyIdx);

            hipError_t loadCodeObjectFileOnce(std::string const& path);
            hipError_t getKernel(hipFunction_t&     rv,
                                 std::string const& name,
                                 std::string const& codeObjectFile = {},
                                 bool               helperKernel   = false);
            // getKernel from rotation copy copyIdx (0 = the original modules).
            hipError_t getKernelFromCopy(hipFunction_t&     rv,
                                         std::string const& name,
                                         std::string const& codeObjectFile,
                                         bool               helperKernel,
                                         int                copyIdx);
            // The copy the next launch call (one kernel, or all the kernels of one
            // launchKernels call) runs from: the next one in turn under automatic
            // rotation, so a call that always launches the same kernels rotates each of
            // them through every copy; else the one selectRotationCopy chose.
            int nextLaunchCopy();
            // Loads the automatic rotation copies of a code object file that was
            // just loaded. A failure turns automatic rotation off.
            void loadAutomaticRotationCopies(std::string const& path);
            // Cached function for `name`, or null. Takes no lock.
            hipFunction_t cachedKernel(std::string const& name) const;

            ModuleApi  m_moduleApi;
            std::mutex m_access;

            std::vector<hipModule_t> m_modules;
            // Written under m_access, read without it by getKernel(). Null
            // means not loaded: recovery resets entries instead of removing them.
            ReadMostlyMap<std::string, std::atomic<hipFunction_t>> m_kernels;
            bool                                                   m_debug           = false;
            bool                                                   m_debugSkipLaunch = false;
            std::string                                            m_name = "HipSolutionAdapter";
            std::string                                            m_codeObjectDirectory;

            std::vector<std::string> m_loadedModuleNames;
            // Written under m_access, read without it by FindCodeObject().
            // Recovery resets entries to false instead of removing them.
            ReadMostlyMap<std::string, std::atomic<bool>> m_loadedCOFiles;

            // The module each code object file was loaded into, keyed like
            // m_loadedCOFiles, so getKernel can look there first: a lookup in a
            // module that lacks the kernel fails, and the failure replaces an
            // error the caller had pending. Guarded by m_access.
            std::unordered_map<std::string, hipModule_t> m_moduleByCodeObject;

            // Code objects read into memory because their path was too long for
            // hipModuleLoad. HIP keeps using the buffer passed to
            // hipModuleLoadData, so each one lives until its module is unloaded.
            // Shared so the code that loads a module can keep its own reference
            // until the module is recorded here or unloaded.
            std::unordered_map<hipModule_t, std::shared_ptr<const std::vector<char>>>
                m_moduleImages;

            // Extra rotation copies for I-cache cold-miss testing.
            //   m_extraModuleCopies[i] is parallel to m_modules and holds
            //     independent hipModule_t handles, produced by re-loading every
            //     already-loaded .co file once per extra copy.
            //   m_extraKernels[i] is the per-copy hipFunction_t cache, mirroring
            //     m_kernels (avoids calling hipModuleGetFunction on every launch).
            //   m_currentRotationCopy selects which copy the next getKernel uses:
            //     0      -> original m_modules / m_kernels;
            //     k > 0  -> m_extraModuleCopies[k-1] / m_extraKernels[k-1].
            //   std::atomic<int> lets selectRotationCopy() update without locking
            //     and getKernel() snapshot the index without locking; a copy k > 0
            //     is searched under m_access.
            std::vector<std::vector<hipModule_t>>                       m_extraModuleCopies;
            std::vector<std::unordered_map<std::string, hipFunction_t>> m_extraKernels;
            std::atomic<int>                                            m_currentRotationCopy{0};
            // m_moduleByCodeObject for the copies: the module that copy k (k > 0)
            // of a code object file was loaded into, keyed by {k, the file's key},
            // so a lookup from copy k also tries the kernel's own code object
            // first. A map rather than another array parallel to
            // m_extraModuleCopies, so it adds no size invariant. Guarded by m_access.
            std::map<std::pair<int, std::string>, hipModule_t> m_copyModuleByCodeObject;
            // Automatic rotation (setCodeObjectRotation): the extra copies loaded
            // for each code object file, and the launch calls made so far, whose count
            // picks each call's copy. The copy is passed to getKernelFromCopy
            // rather than stored in m_currentRotationCopy, so a launch from another
            // thread cannot change it.
            std::atomic<int>      m_autoRotationCopies{0};
            std::atomic<uint64_t> m_autoRotationLaunches{0};
            // Incremented by the out-of-memory reload, which empties m_extraModuleCopies.
            // loadCodeObjectFileExtraCopies loads a copy without m_access and records it
            // only if this is unchanged, so a copy never lands in a slot the reload
            // removed. Guarded by m_access.
            uint64_t m_moduleGeneration = 0;

            // Record for module reload
            std::string m_lazyLoadArchitecture;
            // Actual path of the loaded helper bundle; m_loadedCOFiles keys have
            // the xnack suffix stripped, so the on-disk name cannot be derived.
            std::string m_helperKernelPath;
            // The helper bundle's key in m_moduleByCodeObject, where getKernel
            // looks a helper kernel up first. Guarded by m_access.
            std::string m_helperCodeObject;

            // One mutex per code object serializes its load, so two threads
            // cannot both load it: keyed by absolute path for a local code
            // object, else by m_loadedCOFiles name. Taken before m_access,
            // never while holding it. This map and the local maps below are
            // guarded by m_access.
            std::unordered_map<std::string, std::shared_ptr<std::mutex>> m_loadMutexes;

#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            std::unordered_map<std::string, hipModule_t>                 m_localModules;
            std::map<std::pair<std::string, std::string>, hipFunction_t> m_localKernels;
#endif

            friend std::ostream& operator<<(std::ostream& stream, SolutionAdapter const& adapter);
        };

        std::ostream& operator<<(std::ostream& stream, SolutionAdapter const& adapter);
        std::ostream& operator<<(std::ostream& stream, std::shared_ptr<SolutionAdapter> const& ptr);
    } // namespace hip
} // namespace TensileLite
