/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
 *******************************************************************************/

// A kernel cache for the JIT of a backend: code objects compiled at run time, kept for the process
// and in files.
//
// An entry is the code object of one kernel for one ISA (architecture with its target features),
// found by its spec key: the backend's exact description of the kernel, every value that changes
// its code. The cache compiles a key once per process (concurrent requests of one key wait for one
// compile) and remembers a key the compiler refused.
//
// Files:
//  - Cache files (hiptensorWriteKernelCacheToFile / hiptensorReadKernelCacheFromFile) hold the
//    entries of one ISA. Reading merges, writing overwrites. Entries compiled by another compiler
//    are kept, and written back, but not served unless HIPTENSOR_KERNEL_CACHE_ACCEPT_STALE is set.
//  - HIPTENSOR_KERNEL_CACHE_DIR keeps one file per entry, shared by processes: a compile reads it
//    first and writes it after.
// A file is read only when the user owns it (or root does) and no one else may write it or its
// directory (a sticky directory such as /tmp excepted). Each entry carries a SHA-256 of its
// contents; a damaged entry is skipped.

#ifndef HIPTENSOR_BACKENDS_KPACK_KERNEL_CACHE_HPP
#define HIPTENSOR_BACKENDS_KPACK_KERNEL_CACHE_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hiptensor/hiptensor_types.h>

namespace hiptensor
{
    namespace kpack
    {
        // What identifies a backend's entries: its name, its kernel ABI (bump it when kernels of
        // a same spec key can change), the prefix of its spec keys, the compiler it compiles
        // with (entries of another are dormant) and the label of its logs.
        struct CacheOwner
        {
            std::string backendName;
            uint32_t    abi = 0;
            std::string specKeyPrefix;
            std::string compilerId;
            std::string logLabel;
        };

        // One compiled kernel.
        struct CacheEntry
        {
            std::string          specKey;
            std::string          isa;
            std::string          compilerId;
            std::string          kernelName; // the symbol of the kernel in the code object
            std::vector<uint8_t> code;
            bool                 fromFile = false;
            bool                 dormant  = false; // another compiler's: kept, not served

            // The kernel on the current device (its module loaded on first use per device);
            // nullptr with `reason` set when it cannot be loaded.
            hipFunction_t function(std::string& reason) const;

        private:
            mutable std::mutex                                 mMutex;
            mutable std::vector<std::pair<int, hipFunction_t>> mFunctions;
        };

        // How a kernel was obtained.
        struct Obtained
        {
            std::shared_ptr<CacheEntry const> entry;
            bool                              compiled  = false; // compiled now
            bool                              fileHit   = false; // read from a cache file
            bool                              dirHit    = false; // read from the cache directory
            double                            compileMs = 0.0;
        };

        // Compiles the kernel of a spec key: fills `entry` (kernelName, code; the cache sets the
        // rest) or returns false with `reason`.
        using CompileFn = std::function<bool(CacheEntry& entry, std::string& reason)>;

        class KernelCache
        {
        public:
            // The cache of a backend (one per backend name).
            static KernelCache& of(CacheOwner const& owner);

            // The kernel of `specKey` for `isa`: from memory, else the cache directory, else
            // compiled now by `compile` when `allowCompile`. False with `reason` when it cannot be
            // had; a refusal of `compile` is remembered.
            bool obtain(std::string const& specKey,
                        std::string const& isa,
                        bool               allowCompile,
                        CompileFn const&   compile,
                        Obtained&          out,
                        std::string&       reason);

            // The cache files of one ISA (see above).
            hiptensorStatus_t write(char const* fileName, std::string const& isa);
            hiptensorStatus_t read(char const* fileName, std::string const& isa);

            // Entries held (any ISA, dormant ones included); for tests and logs.
            size_t size() const;

        private:
            explicit KernelCache(CacheOwner owner);

            struct Impl;
            std::shared_ptr<Impl> mImpl;
        };
    } // namespace kpack
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KPACK_KERNEL_CACHE_HPP
