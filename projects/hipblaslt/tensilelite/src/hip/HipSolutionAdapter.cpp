/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2023 Advanced Micro Devices, Inc. All rights reserved.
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

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Tensile/Debug.hpp>
#include <Tensile/EmbeddedData.hpp>
#include <Tensile/LongPath.hpp>
#include <Tensile/hip/HipSolutionAdapter.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <regex>

// KernelInvocation::dataPrefetch needs HIP headers with hipLaunchAttributeExtDynDataPrefetch, which
// come with this macro, and goes through the same launch call as a cluster.
#if defined(HIP_HAS_CLUSTER_LAUNCH) && defined(HIP_EXT_DYN_DATA_PREFETCH_MAX_REGIONS)
#define TENSILELITE_HAS_DATA_PREFETCH
#endif

namespace TensileLite
{
    namespace hip
    {
        namespace
        {
            using ModuleImage = std::shared_ptr<const std::vector<char>>;

            // A module that has been loaded but not yet recorded by the adapter,
            // and the image HIP may still be reading. If recording fails, the
            // destructor unloads the module before the image is released.
            struct PendingModule
            {
                SolutionAdapter::ModuleApi const& api;
                hipModule_t                       module = nullptr;
                ModuleImage                       image;

                explicit PendingModule(SolutionAdapter::ModuleApi const& moduleApi)
                    : api(moduleApi)
                {
                }

                PendingModule(PendingModule const&)            = delete;
                PendingModule& operator=(PendingModule const&) = delete;

                ~PendingModule()
                {
                    if(module != nullptr)
                        static_cast<void>(api.unload(module));
                }
            };

            // hipModuleLoad opens the file by its narrow path, so it fails for a
            // path Windows will only open in verbatim form (see LongPath.hpp).
            // When resolvePath gives a different path, or the path is already in
            // that form, the file is read and loaded from memory instead, and
            // `pending.image` keeps the buffer. Nothing allocates once a load
            // has succeeded, so `pending` owns the module from that point.
            hipError_t loadModuleFile(PendingModule& pending, std::string const& path)
            {
                SolutionAdapter::ModuleApi const& api    = pending.api;
                hipModule_t                       module = nullptr;

                auto const openPath = api.resolvePath(path);
                if(openPath.native() == std::filesystem::path(path).native()
                   && !isVerbatimPath(openPath))
                {
                    hipError_t error = api.load(&module, path.c_str());
                    if(error == hipSuccess)
                        pending.module = module;
                    return error;
                }

                std::ifstream file(openPath, std::ios::binary | std::ios::ate);
                if(!file)
                    return hipErrorFileNotFound;
                auto const size = file.tellg();
                if(size <= 0)
                    return hipErrorInvalidImage;
                std::vector<char> bytes(static_cast<size_t>(size));
                file.seekg(0);
                file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                if(!file)
                    return hipErrorFileNotFound;
                auto image = std::make_shared<const std::vector<char>>(std::move(bytes));

                hipError_t error = api.loadData(&module, image->data());
                if(error == hipSuccess)
                {
                    pending.image  = std::move(image);
                    pending.module = module;
                }
                return error;
            }

            // Records `pending`: its image in `images`, then its module through
            // `add`, which puts it where the adapter will unload it. The adapter
            // takes ownership only once both have succeeded. If either throws,
            // `pending` still owns the module and unloads it, and `images`
            // holds only a copy of the image reference, so the image outlives
            // the unload.
            template <typename Images, typename Add>
            hipModule_t recordModule(PendingModule& pending, Images& images, Add add)
            {
                if(pending.image)
                    images.insert_or_assign(pending.module, pending.image);
                try
                {
                    add(pending.module);
                }
                catch(...)
                {
                    if(pending.image)
                        images.erase(pending.module);
                    throw;
                }
                return std::exchange(pending.module, nullptr);
            }
        } // namespace

        SolutionAdapter::SolutionAdapter()
            : m_debug(Debug::Instance().printKernelArguments())
            , m_debugSkipLaunch(Debug::Instance().skipKernelLaunch())
        {
        }

        SolutionAdapter::SolutionAdapter(ModuleApi moduleApi)
            : SolutionAdapter()
        {
            m_moduleApi = moduleApi;
        }

        SolutionAdapter::SolutionAdapter(bool debug)
            : m_debug(debug)
        {
            m_debug = debug || Debug::Instance().printKernelArguments();
        }

        SolutionAdapter::SolutionAdapter(bool debug, std::string const& name)
            : m_debug(debug)
            , m_name(name)
        {
            m_debug = debug || Debug::Instance().printKernelArguments();
        }

        SolutionAdapter::~SolutionAdapter()
        {
            Debug::Instance().markerStart("UnloadCodeObjectFiles");
            for(auto module : m_modules)
                HIP_CHECK_PRINT(m_moduleApi.unload(module), [&](hipError_t error) {
                    std::cerr << "hipModuleUnload failed: " << std::endl
                              << " error: " << hipGetErrorString(error) << std::endl;
                });
            // Extra rotation copies are independent hipModule_t handles loaded
            // by loadCodeObjectFileExtraCopies(); they own their own device
            // memory and must be unloaded too or we leak it per copy.
            for(auto const& copyModules : m_extraModuleCopies)
                for(auto module : copyModules)
                    HIP_CHECK_PRINT(m_moduleApi.unload(module), [&](hipError_t error) {
                        std::cerr << "hipModuleUnload failed: " << std::endl
                                  << " error: " << hipGetErrorString(error) << std::endl;
                    });
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            for(auto const& entry : m_localModules)
                HIP_CHECK_PRINT(m_moduleApi.unload(entry.second), [&](hipError_t error) {
                    std::cerr << "hipModuleUnload failed: " << entry.first << std::endl
                              << " error: " << hipGetErrorString(error) << std::endl;
                });
#endif
            Debug::Instance().markerStop();
        }

        std::string removeXnack(std::string coFilename)
        {
            std::string xnackVersion = "xnack"; //Extra character before and after xnack
            size_t      loc          = coFilename.find(xnackVersion);
            if(loc != std::string::npos)
                coFilename.replace(loc - 1, xnackVersion.length() + 2, "");

            return coFilename;
        }

        static void logCodeObjectLoadError(std::string const& path, hipError_t error)
        {
            std::cerr << "hipModuleLoad failed: " << path << std::endl
                      << " error: " << hipGetErrorString(error) << std::endl;
        }

        hipError_t SolutionAdapter::loadCodeObjectFile(std::string const& path)
        {
            hipError_t error = loadCodeObjectFileOnce(path);
            if(error == hipSuccess)
                return error;

            // Out of device memory with rotation copies loaded: the reload below
            // frees the copies, which the originals may fit without.
            bool reclaimsCopies = false;
            if(error == hipErrorOutOfMemory)
            {
                std::lock_guard<std::mutex> guard(m_access);
                reclaimsCopies = !m_copyModuleByCodeObject.empty();
            }
            if(error != hipErrorLaunchFailure && error != hipErrorNoBinaryForGpu && !reclaimsCopies)
            {
                logCodeObjectLoadError(path, error);
                return error;
            }

            std::string lazyArch;
            std::string lazyDir;
            {
                std::lock_guard<std::mutex> guard(m_access);
                lazyArch = m_lazyLoadArchitecture;
                lazyDir  = m_codeObjectDirectory;
            }

            // Without an architecture, helper recovery would probe an invalid
            // name such as Kernels.so-000-.hsaco and hide the primary error.
            if(lazyArch.empty())
            {
                logCodeObjectLoadError(path, error);
                return error;
            }

            // Reset the error code from the failed hipModuleLoad.
            (void)m_moduleApi.getLastError();
            std::cout << "Clearing modules and retrying hipModuleLoad" << std::endl;

            // Taken under the lock every module and cache writer holds, so a
            // concurrent load is neither lost nor unloaded here. Once the
            // caches are reset, a new lookup cannot reach these modules, so
            // they are unloaded after the lock is released. A launch that
            // read a kernel handle before the reset may still use it after
            // the unload.
            std::vector<hipModule_t>              modules;
            std::vector<std::vector<hipModule_t>> extraModuleCopies;
            // In-memory images of those modules, released after the unloads.
            std::vector<ModuleImage> images;
            {
                std::lock_guard<std::mutex> guard(m_access);
                modules.swap(m_modules);
                extraModuleCopies.swap(m_extraModuleCopies);
                auto detachImage = [&](hipModule_t module) {
                    if(auto node = m_moduleImages.extract(module))
                        images.push_back(std::move(node.mapped()));
                };
                for(auto module : modules)
                    detachImage(module);
                for(auto const& copyModules : extraModuleCopies)
                    for(auto module : copyModules)
                        detachImage(module);
                m_loadedModuleNames.clear();
                m_moduleByCodeObject.clear();
                m_loadedCOFiles.forEachValue([](std::atomic<bool>& loaded) {
                    loaded.store(false, std::memory_order_release);
                });
                m_helperKernelPath.clear();
                m_helperCodeObject.clear();
                m_kernels.forEachValue([](std::atomic<hipFunction_t>& kernel) {
                    kernel.store(nullptr, std::memory_order_release);
                });
                m_extraKernels.clear();
                m_copyModuleByCodeObject.clear();
                m_currentRotationCopy.store(0);
                // A copy another thread is loading now must not be recorded into the
                // slots just removed.
                ++m_moduleGeneration;
                // The retry runs short of device memory, so automatic rotation
                // does not load its copies again: it would multiply the memory
                // that ran out.
                m_autoRotationCopies.store(0, std::memory_order_release);
            }

            for(auto module : modules)
            {
                HIP_CHECK_PRINT(m_moduleApi.unload(module), [&](hipError_t error_t) {
                    std::cerr << "hipModuleUnload failed: " << std::endl
                              << " error: " << hipGetErrorString(error_t) << std::endl;
                });
            }

            // Extra rotation copies are not recreated by recovery.
            if(!extraModuleCopies.empty())
            {
                std::cerr << "[icache-rotate] WARNING: out-of-memory retry is dropping "
                          << extraModuleCopies.size()
                          << " rotation copy set(s); I-cache rotation is now disabled "
                          << "until loadCodeObjectFileExtraCopies() is called again, and "
                          << "automatic code object rotation is off." << std::endl;
            }
            for(auto const& copyModules : extraModuleCopies)
            {
                for(auto module : copyModules)
                {
                    HIP_CHECK_PRINT(m_moduleApi.unload(module), [&](hipError_t error_t) {
                        std::cerr << "hipModuleUnload failed: " << std::endl
                                  << " error: " << hipGetErrorString(error_t) << std::endl;
                    });
                }
            }

            hipError_t lazyLoadingError = initializeLazyLoading(lazyArch, lazyDir);
            if(lazyLoadingError != hipSuccess)
            {
                std::cerr << "initializeLazyLoading after module clear failed; preserving "
                             "the original hipModuleLoad error: "
                          << hipGetErrorString(error) << std::endl;
                return error;
            }

            error = loadCodeObjectFileOnce(path);
            if(error != hipSuccess)
                logCodeObjectLoadError(path, error);
            return error;
        }

        hipError_t SolutionAdapter::loadCodeObjectFileOnce(std::string const& path)
        {
            Debug::Instance().markerStart("loadCodeObjectFile", path);
            PendingModule pending(m_moduleApi);

            hipError_t error = loadModuleFile(pending, path);
            if(error != hipSuccess)
            {
                Debug::Instance().markerStop();
                return error;
            }

            if(m_debug)
                std::cout << "loaded code object " << path << std::endl;

            {
                //Isolate filename
                size_t start = path.rfind('/');
                start        = (start == std::string::npos) ? 0 : start + 1;
                std::string fileName(path.begin() + start, path.end());
                std::string key = removeXnack(fileName);

                std::lock_guard<std::mutex> guard(m_access);
                hipModule_t                 module
                    = recordModule(pending, m_moduleImages, [this](hipModule_t module) {
                          m_modules.push_back(module);
                      });
                m_moduleByCodeObject[key] = module;
                m_loadedModuleNames.push_back(concatenate("File ", path));

                if(fileName.rfind("Kernels.so-000-", 0) == 0)
                {
                    m_helperKernelPath = path;
                    m_helperCodeObject = key;
                }
                m_loadedCOFiles.insert(key, true).store(true, std::memory_order_release);
            }
            // After the original is recorded: until a copy slot holds this file,
            // a launch from that slot falls back to the original module.
            loadAutomaticRotationCopies(path);
            Debug::Instance().markerStop();
            return hipSuccess;
        }

        hipError_t SolutionAdapter::loadCodeObjectBytes(std::vector<uint8_t> const& bytes)
        {
            return loadCodeObject(bytes.data());
        }

        hipError_t SolutionAdapter::loadCodeObject(const void* image)
        {
            hipModule_t module;

            HIP_CHECK_RETURN_WITH_LOG(hipModuleLoadData(&module, image),
                [&](hipError_t error) {
                    std::cerr << "hipModuleLoadData failed: " << std::endl
                            << " error: " << hipGetErrorString(error) << std::endl;
                }
            );

            if(m_debug)
                std::cout << "loaded code object data." << std::endl;

            {
                std::lock_guard<std::mutex> guard(m_access);
                m_modules.push_back(module);
                m_loadedModuleNames.push_back("Module from bytes");
            }
            return hipSuccess;
        }

        void SolutionAdapter::loadEmbeddedCodeObjects()
        {
            loadEmbeddedCodeObjects("");
        }

        void SolutionAdapter::loadEmbeddedCodeObjects(std::string const& key)
        {
            auto const& embeddedData = EmbeddedData<TensileLite::SolutionAdapter>::Get(key);

            if(embeddedData.size() == 0)
            {
                if(m_debug || Debug::Instance().printCodeObjectInfo())
                {
                    std::cerr << "Found no embedded code objects";
                    if(key != "")
                        std::cerr << " with the key " << key;

                    std::cerr << "." << std::endl;
                }
                return;
            }

            std::vector<hipModule_t> newModules;
            newModules.reserve(embeddedData.size());

            for(size_t i = 0; i < embeddedData.size(); i++)
            {
                hipModule_t nextModule;
                try
                {
                    auto error = hipModuleLoadData(&nextModule, embeddedData[i].data());

                    if(error == hipErrorUnknown || error == hipErrorSharedObjectInitFailed)
                        continue;
                    newModules.push_back(nextModule);
                    HIP_CHECK_EXC(error);

                    if(m_debug)
                        std::cout << "Loaded code object for key " << key << std::endl;
                }
                catch(std::runtime_error const& exc)
                {
                    std::cout << exc.what() << std::endl;
                }
            }

            {
                std::lock_guard<std::mutex> guard(m_access);
                m_modules.insert(m_modules.end(), newModules.begin(), newModules.end());
                m_loadedModuleNames.push_back(
                    concatenate("Embedded code object ", key, " (", newModules.size(), ")"));
            }
        }

#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
        namespace
        {
            uint64_t readLE(unsigned char const* p, int bytes)
            {
                uint64_t v = 0;
                for(int i = bytes - 1; i >= 0; --i)
                    v = (v << 8) | p[i];
                return v;
            }

            // hipModuleLoad crashes inside the runtime (ROCm 7.2) on a code
            // object whose contents run past the end of the file, as a copy
            // cut short leaves it, so those are rejected before it sees them.
            // This can go once hipModuleLoad returns an error for such files.
            // Only the headers of the ELF, offload bundle and compressed
            // offload bundle layouts are read; any other file is left for
            // hipModuleLoad to judge. It catches a damaged file, not one
            // replaced between this check and the load.
            bool codeObjectFitsInFile(std::string const& path)
            {
                std::ifstream file(longPathSafe(path), std::ios::binary);
                if(!file)
                    return true;
                file.seekg(0, std::ios::end);
                uint64_t const size = static_cast<uint64_t>(file.tellg());
                file.seekg(0);

                auto read = [&](uint64_t offset, uint64_t length) {
                    std::vector<unsigned char> bytes(length);
                    file.seekg(static_cast<std::streamoff>(offset));
                    file.read(reinterpret_cast<char*>(bytes.data()),
                              static_cast<std::streamsize>(length));
                    return bytes;
                };
                auto fits = [size](uint64_t offset, uint64_t count, uint64_t entrySize) {
                    return offset <= size
                           && (entrySize == 0 || count <= (size - offset) / entrySize);
                };
                auto startsWith
                    = [](std::vector<unsigned char> const& bytes, std::string const& magic) {
                          return bytes.size() >= magic.size()
                                 && std::equal(magic.begin(), magic.end(), bytes.begin());
                      };

                constexpr uint64_t headerSize = 64;
                if(size < 4)
                    return true;
                auto header = read(0, std::min(size, headerSize));

                // Compressed offload bundle: the header records the bundle's
                // size from version 2 on.
                if(startsWith(header, "CCOB"))
                {
                    if(size < 8)
                        return false;
                    uint64_t const version = readLE(&header[4], 2);
                    if(version == 2)
                        return size >= 12 && readLE(&header[8], 4) <= size;
                    if(version >= 3)
                        return size >= 16 && readLE(&header[8], 8) <= size;
                    return true;
                }

                if(startsWith(header, "__CLANG_OFFLOAD_BUNDLE__"))
                {
                    if(size < 32)
                        return false;
                    uint64_t const entries = readLE(&header[24], 8);
                    uint64_t       offset  = 32;
                    for(uint64_t i = 0; i < entries; ++i)
                    {
                        if(!fits(offset, 3, 8))
                            return false;
                        auto     entry   = read(offset, 24);
                        uint64_t idBytes = readLE(&entry[16], 8);
                        if(!fits(readLE(&entry[0], 8), readLE(&entry[8], 8), 1)
                           || !fits(offset + 24, idBytes, 1))
                            return false;
                        offset += 24 + idBytes;
                    }
                    return static_cast<bool>(file);
                }

                if(header[0] != 0x7f || header[1] != 'E' || header[2] != 'L' || header[3] != 'F')
                    return true;
                // ELFCLASS64, little-endian: what every AMDGPU code object is.
                if(size < headerSize || header[4] != 2 || header[5] != 1)
                    return false;

                uint64_t const phoff     = readLE(&header[0x20], 8);
                uint64_t const shoff     = readLE(&header[0x28], 8);
                uint64_t const phentsize = readLE(&header[0x36], 2);
                uint64_t const phnum     = readLE(&header[0x38], 2);
                uint64_t const shentsize = readLE(&header[0x3A], 2);
                uint64_t const shnum     = readLE(&header[0x3C], 2);
                if((phnum && phentsize < 56) || (shnum && shentsize < 64)
                   || !fits(phoff, phnum, phentsize) || !fits(shoff, shnum, shentsize))
                    return false;

                for(uint64_t i = 0; i < phnum; ++i)
                {
                    auto ph = read(phoff + i * phentsize, 56);
                    if(!fits(readLE(&ph[8], 8), readLE(&ph[32], 8), 1))
                        return false;
                }
                constexpr uint64_t SHT_NOBITS = 8;
                for(uint64_t i = 0; i < shnum; ++i)
                {
                    auto sh = read(shoff + i * shentsize, 64);
                    if(readLE(&sh[4], 4) != SHT_NOBITS
                       && !fits(readLE(&sh[24], 8), readLE(&sh[32], 8), 1))
                        return false;
                }
                return static_cast<bool>(file);
            }
        } // namespace

        bool SolutionAdapter::isLocalCodeObject(std::string const& codeObjectFile)
        {
            // Runs on every launch, so it avoids building a path where the
            // first character decides.
#ifdef _WIN32
            return !codeObjectFile.empty() && std::filesystem::path(codeObjectFile).is_absolute();
#else
            return !codeObjectFile.empty() && codeObjectFile.front() == '/';
#endif
        }

        hipError_t SolutionAdapter::loadLocalCodeObject(std::string const& path)
        {
            // Loads of one path are serialized so it is loaded once; loads of
            // different paths do not wait for each other.
            std::shared_ptr<std::mutex> pathMutex;
            {
                std::lock_guard<std::mutex> guard(m_access);
                if(m_localModules.count(path) != 0)
                    return hipSuccess;
                auto& slot = m_loadMutexes[path];
                if(!slot)
                    slot = std::make_shared<std::mutex>();
                pathMutex = slot;
            }
            std::lock_guard<std::mutex> loadGuard(*pathMutex);
            {
                std::lock_guard<std::mutex> guard(m_access);
                if(m_localModules.count(path) != 0)
                    return hipSuccess;
            }

            if(!codeObjectFitsInFile(path))
            {
                std::cerr << "hipModuleLoad skipped: " << path << std::endl
                          << " error: code object is truncated or malformed" << std::endl;
                return hipErrorInvalidImage;
            }

            PendingModule pending(m_moduleApi);
            hipError_t    error;
            try
            {
                error = loadModuleFile(pending, path);
            }
            catch(std::exception const& e)
            {
                std::cerr << "hipModuleLoad threw: " << e.what() << std::endl;
                error = hipErrorInvalidImage;
            }
            if(error != hipSuccess)
            {
                (void)m_moduleApi.getLastError();
                logCodeObjectLoadError(path, error);
                return error;
            }

            if(m_debug)
                std::cout << "loaded local code object " << path << std::endl;

            std::lock_guard<std::mutex> guard(m_access);
            recordModule(pending, m_moduleImages, [this, &path](hipModule_t module) {
                m_localModules.emplace(path, module);
            });
            m_loadedModuleNames.push_back(concatenate("Local file ", path));
            return hipSuccess;
        }

        hipError_t SolutionAdapter::getLocalKernel(hipFunction_t&     rv,
                                                   std::string const& path,
                                                   std::string const& name)
        {
            auto key = std::make_pair(path, name);
            {
                std::lock_guard<std::mutex> guard(m_access);
                auto                        it = m_localKernels.find(key);
                if(it != m_localKernels.end())
                {
                    rv = it->second;
                    return hipSuccess;
                }
            }

            hipError_t err = loadLocalCodeObject(path);
            if(err != hipSuccess)
                return err == hipErrorNotFound ? hipErrorFileNotFound : err;

            std::lock_guard<std::mutex> guard(m_access);
            err = m_moduleApi.getFunction(&rv, m_localModules.at(path), name.c_str());
            if(err == hipSuccess)
                m_localKernels.emplace(std::move(key), rv);
            else
                (void)m_moduleApi.getLastError();
            return err;
        }

        size_t SolutionAdapter::localCodeObjectCount()
        {
            std::lock_guard<std::mutex> guard(m_access);
            return m_localModules.size();
        }
#endif

        bool SolutionAdapter::FindCodeObject(std::string const& codeObjectFile)
        {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
            if(isLocalCodeObject(codeObjectFile))
            {
                {
                    std::lock_guard<std::mutex> guard(m_access);
                    if(m_localModules.count(codeObjectFile) != 0)
                        return true;
                }
                static_cast<void>(loadLocalCodeObject(codeObjectFile));
                return false;
            }
#endif
            // If required code object file hasn't yet been loaded, load it now.
            // Loads of one file are serialized so it is loaded once; the key is
            // the m_loadedCOFiles name, shared by its xnack variants.
            std::string const key      = removeXnack(codeObjectFile);
            auto              isLoaded = [this, &key] {
                auto const* entry = m_loadedCOFiles.find(key);
                return entry && entry->load(std::memory_order_acquire);
            };
            if(isLoaded())
                return true;

            std::shared_ptr<std::mutex> fileMutex;
            {
                std::lock_guard<std::mutex> guard(m_access);
                auto&                       slot = m_loadMutexes[key];
                if(!slot)
                    slot = std::make_shared<std::mutex>();
                fileMutex = slot;
            }

            std::lock_guard<std::mutex> loadGuard(*fileMutex);
            bool                        loaded = isLoaded();

            if(!loaded)
            {
                m_access.lock();
                std::string codeObjectDir = m_codeObjectDirectory;
                m_access.unlock();

                //Try other xnack versions
                size_t     loc = codeObjectFile.rfind('.');
                hipError_t err;

                for(auto ver : {"", "-xnack-", "-xnack+"})
                {
                    std::string modifiedCOName = codeObjectFile;
                    modifiedCOName.insert(loc, ver);
                    err = loadCodeObjectFile(codeObjectDir + modifiedCOName);

                    if(err == hipSuccess)
                        break;
                }
                return false;
            }
            return true;
        }

        hipError_t SolutionAdapter::initKernel(std::string const& name,
                                               std::string const& codeObjectFile,
                                               bool               helperKernel)
        {
            hipFunction_t function;
            return getKernel(function, name, codeObjectFile, helperKernel);
        }

        hipError_t SolutionAdapter::initKernels(std::vector<std::string> const& kernelNames)
        {
            hipFunction_t rv;

            for(auto name : kernelNames)
            {
                hipFunction_t function;
                auto result = getKernel(function, name);
                if(result != hipSuccess)
                    return result;
            }

            return hipSuccess;
        }

        hipFunction_t SolutionAdapter::cachedKernel(std::string const& name) const
        {
            auto const* entry = m_kernels.find(name);
            return entry ? entry->load(std::memory_order_acquire) : nullptr;
        }

        hipError_t SolutionAdapter::getKernel(hipFunction_t&     rv,
                                              std::string const& name,
                                              std::string const& codeObjectFile,
                                              bool               helperKernel)
        {
            return getKernelFromCopy(
                rv, name, codeObjectFile, helperKernel, m_currentRotationCopy.load());
        }

        hipError_t SolutionAdapter::getKernelFromCopy(hipFunction_t&     rv,
                                                      std::string const& name,
                                                      std::string const& codeObjectFile,
                                                      bool               helperKernel,
                                                      int                copyIdx)
        {
            if(copyIdx == 0)
            {
                if(hipFunction_t cached = cachedKernel(name))
                {
                    rv = cached;
                    return hipSuccess;
                }
            }

            std::unique_lock<std::mutex> guard(m_access);
            hipError_t                   err = hipErrorNotFound;

            // Defensive: clamp to a loaded slot. The size read happens under
            // m_access so it cannot race with loadCodeObjectFileExtraCopies'
            // resize/push_back. In practice the benchmark client is single-
            // threaded and all rotation copies are loaded before any launch,
            // but the lock keeps this correct regardless. Both parallel arrays are
            // checked, since a copy index reads both.
            if(copyIdx <= 0 || copyIdx > (int)m_extraModuleCopies.size()
               || copyIdx > (int)m_extraKernels.size())
                copyIdx = 0;

            // The kernel's own code object, so a kernel that is there needs no
            // lookup that fails: a failed lookup replaces an error the caller had
            // pending. A helper kernel's is the helper code object, whichever code
            // object its invocation names. Empty when unknown.
            std::string const ownKey
                = helperKernel
                      ? m_helperCodeObject
                      : (codeObjectFile.empty() ? std::string() : removeXnack(codeObjectFile));

            // Looks the kernel up in copy `copy` (0 = the original modules) and
            // caches it there: its own code object first, then every module of
            // the copy in load order.
            auto findInCopy = [&](int copy) -> hipError_t {
                auto cache = [&] {
                    if(copy)
                        m_extraKernels[copy - 1][name] = rv;
                    else
                        m_kernels.insert(name, rv).store(rv, std::memory_order_release);
                };

                if(!ownKey.empty())
                {
                    hipModule_t own = nullptr;
                    if(copy == 0)
                    {
                        auto it = m_moduleByCodeObject.find(ownKey);
                        if(it != m_moduleByCodeObject.end())
                            own = it->second;
                    }
                    else
                    {
                        auto it = m_copyModuleByCodeObject.find({copy, ownKey});
                        if(it != m_copyModuleByCodeObject.end())
                            own = it->second;
                        else if(m_moduleByCodeObject.count(ownKey) != 0)
                            // The copy lacks the file that holds the kernel, so
                            // none of its modules has it: go to the original.
                            return hipErrorNotFound;
                    }
                    if(own)
                    {
                        hipError_t const ownErr = m_moduleApi.getFunction(&rv, own, name.c_str());
                        if(ownErr == hipSuccess)
                            cache();
                        if(ownErr != hipErrorNotFound)
                            return ownErr;
                        (void)m_moduleApi.getLastError(); // clear hipErrorNotFound
                    }
                }

                hipError_t found = hipErrorNotFound;
                for(auto module : copy ? m_extraModuleCopies[copy - 1] : m_modules)
                {
                    found = m_moduleApi.getFunction(&rv, module, name.c_str());
                    if(found == hipSuccess)
                        cache();
                    if(found != hipErrorNotFound)
                        return found;
                    (void)m_moduleApi.getLastError(); // clear hipErrorNotFound
                }
                return found;
            };

            if(copyIdx)
            {
                auto& cache = m_extraKernels[copyIdx - 1];
                auto  it    = cache.find(name);
                if(it != cache.end())
                {
                    rv = it->second;
                    return hipSuccess;
                }
                err = findInCopy(copyIdx);
                if(err != hipErrorNotFound)
                    return err;
                // The copy does not hold the kernel's code object (its copy was
                // not loaded): the original modules still resolve it.
            }

            if(hipFunction_t cached = cachedKernel(name))
            {
                rv = cached;
                return hipSuccess;
            }
            return findInCopy(0);
        }

        hipError_t
            SolutionAdapter::loadCodeObjectFileExtraCopies(std::string const& path,
                                                           int                extraCopies)
        {
            if(extraCopies <= 0)
                return hipSuccess;

            // The key loadCodeObjectFileOnce gives this file in m_moduleByCodeObject.
            size_t const      nameStart = path.rfind('/');
            std::string const key
                = removeXnack(path.substr(nameStart == std::string::npos ? 0 : nameStart + 1));

            // Pre-grow the parallel arrays. getKernelFromCopy indexes both with one
            // copy index, so a failed allocation must not leave them different
            // sizes: shrinking back does not allocate.
            uint64_t generation = 0;
            {
                std::lock_guard<std::mutex> guard(m_access);
                size_t const modulesBefore = m_extraModuleCopies.size();
                size_t const kernelsBefore = m_extraKernels.size();
                try
                {
                    if((int)m_extraModuleCopies.size() < extraCopies)
                        m_extraModuleCopies.resize(extraCopies);
                    if((int)m_extraKernels.size() < extraCopies)
                        m_extraKernels.resize(extraCopies);
                }
                catch(...)
                {
                    m_extraModuleCopies.resize(modulesBefore);
                    m_extraKernels.resize(kernelsBefore);
                    throw;
                }
                generation = m_moduleGeneration;
            }

            // Re-load the same .co N times. Each hipModuleLoad allocates its
            // own device memory for the code object, so the N hipModule_t
            // handles map to N distinct device PCs - the prerequisite for
            // I-cache cold misses on rotation.
            for(int i = 0; i < extraCopies; ++i)
            {
                PendingModule pending(m_moduleApi);
                hipError_t    error = loadModuleFile(pending, path);
                if(error != hipSuccess)
                {
                    std::cerr << "loadCodeObjectFileExtraCopies hipModuleLoad failed: " << path
                              << " (rotation copy " << (i + 1) << ")"
                              << " error: " << hipGetErrorString(error) << std::endl;
                    return error;
                }
                // Print so the user can verify HIP didn't dedup: different
                // hipModule_t handles indicate independent module objects;
                // identical handles would silently break rotation.
                if(m_debug)
                    std::cout << std::endl
                              << "[icache-rotate] loaded rotation copy " << (i + 1) << "/"
                              << extraCopies << " of " << path
                              << " hipModule_t=" << static_cast<void*>(pending.module) << std::endl
                              << std::endl;

                // Record the module in the i-th rotation slot, plus a debug
                // name (printed by operator<<).
                std::lock_guard<std::mutex> guard(m_access);
                // The copy was loaded without m_access. An out-of-memory reload on
                // another thread may have removed the slots meanwhile: then the copy
                // is not recorded, and `pending` unloads it.
                if(m_moduleGeneration != generation || i >= (int)m_extraModuleCopies.size())
                {
                    std::cerr << "[icache-rotate] a module reload removed the rotation copies "
                                 "while copy "
                              << (i + 1) << " of " << path << " was loading" << std::endl;
                    return hipErrorContextIsDestroyed;
                }
                hipModule_t const module
                    = recordModule(pending, m_moduleImages, [this, i](hipModule_t module) {
                          m_extraModuleCopies[i].push_back(module);
                      });
                m_copyModuleByCodeObject[{i + 1, key}] = module;
                m_loadedModuleNames.push_back(
                    concatenate("File ", path, " (rotation copy ", i + 1, ")"));
            }
            return hipSuccess;
        }

        hipError_t SolutionAdapter::loadHelperKernelExtraCopies(int extraCopies)
        {
            std::string path;
            {
                std::lock_guard<std::mutex> guard(m_access);
                if(m_helperKernelPath.empty())
                    return hipSuccess;
                path = m_helperKernelPath;
                if(extraCopies <= 0)
                    extraCopies = (int)m_extraModuleCopies.size();
                if(extraCopies <= 0)
                    return hipSuccess;
                // Each rotation slot should mirror every module in m_modules.
                if(!m_extraModuleCopies.empty()
                   && m_extraModuleCopies[0].size() >= m_modules.size())
                    return hipSuccess;
            }

            hipError_t err = loadCodeObjectFileExtraCopies(path, extraCopies);
            if(err != hipSuccess)
                return err;

            if(m_debug)
                std::cout << "[icache-rotate] loaded " << extraCopies
                          << " extra rotation copies of helper " << path << std::endl;
            return hipSuccess;
        }

        void SolutionAdapter::selectRotationCopy(int idx)
        {
            // Atomic store; no lock needed. Read by getKernel.
            m_currentRotationCopy.store(idx);
        }

        int SolutionAdapter::numRotationModules()
        {
            // Total module sets available = 1 (original m_modules) + extras.
            // m_extraModuleCopies is normally guarded by m_access, but this read
            // is safe without locking because the benchmark client is single-
            // threaded and only calls this after all rotation copies have been
            // loaded.
            std::lock_guard<std::mutex> guard(m_access);
            return 1 + (int)m_extraModuleCopies.size();
        }

        hipError_t SolutionAdapter::setCodeObjectRotation(int extraCopies)
        {
            if(extraCopies < 0)
                return hipErrorInvalidValue;

            // A code object loaded before this has no copies, so its kernels would
            // run from the original module on every launch.
            std::lock_guard<std::mutex> guard(m_access);
            if(!m_modules.empty() || !m_extraModuleCopies.empty())
                return hipErrorNotSupported;
            m_autoRotationCopies.store(extraCopies, std::memory_order_release);
            m_autoRotationLaunches.store(0, std::memory_order_relaxed);
            return hipSuccess;
        }

        int SolutionAdapter::codeObjectRotation() const
        {
            return m_autoRotationCopies.load(std::memory_order_acquire);
        }

        int SolutionAdapter::nextLaunchCopy()
        {
            int const extraCopies = m_autoRotationCopies.load(std::memory_order_acquire);
            if(extraCopies <= 0)
                return m_currentRotationCopy.load();

            // Copy 0 is the original module. getKernelFromCopy falls back to it
            // for a slot that does not hold the kernel's code object.
            uint64_t const launch = m_autoRotationLaunches.fetch_add(1, std::memory_order_relaxed);
            return static_cast<int>(launch % (static_cast<uint64_t>(extraCopies) + 1));
        }

        void SolutionAdapter::loadAutomaticRotationCopies(std::string const& path)
        {
            int const extraCopies = m_autoRotationCopies.load(std::memory_order_acquire);
            if(extraCopies <= 0)
                return;

            hipError_t err = hipSuccess;
            try
            {
                err = loadCodeObjectFileExtraCopies(path, extraCopies);
            }
            catch(...)
            {
                // An allocation failed. loadCodeObjectFileExtraCopies left the copy
                // slots consistent; turn rotation off before the caller sees the
                // failure, so a later launch on this adapter uses the originals.
                m_autoRotationCopies.store(0, std::memory_order_release);
                throw;
            }
            if(err == hipSuccess)
                return;

            // The failed load is reported here; it is not the caller's error.
            (void)m_moduleApi.getLastError();
            // Launches go back to the original modules. The copies already loaded
            // stay; if a later code object load runs out of device memory,
            // loadCodeObjectFile's reload frees them.
            m_autoRotationCopies.store(0, std::memory_order_release);
            std::cerr << "[icache-rotate] WARNING: loading the rotation copies of " << path
                      << " failed (" << hipGetErrorString(err)
                      << "); automatic code object rotation is off." << std::endl;
        }

        // We should update the constructor to set this to avoid
        // avoid separating construction and initialization
        void SolutionAdapter::codeObjectDir(std::string codeObjDir)
        {
            if(!codeObjDir.empty() && codeObjDir.back() != '/')
                codeObjDir += '/';

            std::lock_guard<std::mutex> guard(m_access);
            m_codeObjectDirectory = std::move(codeObjDir);
        }

        void SolutionAdapter::setLazyLoadingContext(std::string arch, std::string codeObjDir)
        {
            if(!codeObjDir.empty() && codeObjDir.back() != '/')
                codeObjDir += '/';

            // Remove xnack and sramecc qualifiers.
            size_t loc = arch.find(":");
            if(loc != std::string::npos)
                arch.resize(loc);

            std::lock_guard<std::mutex> guard(m_access);
            m_lazyLoadArchitecture = std::move(arch);
            m_codeObjectDirectory  = std::move(codeObjDir);
        }

        hipError_t SolutionAdapter::initializeLazyLoading(std::string arch, std::string codeObjDir)
        {
            setLazyLoadingContext(std::move(arch), std::move(codeObjDir));

            std::string lazyArch;
            std::string lazyDir;
            bool        loaded;
            {
                std::lock_guard<std::mutex> guard(m_access);
                lazyArch                     = m_lazyLoadArchitecture;
                lazyDir                      = m_codeObjectDirectory;
                std::string helperKernelName = std::string("Kernels.so-000-") + lazyArch;
                // If required code object file hasn't yet been loaded, load it now.
                auto const* entry = m_loadedCOFiles.find(removeXnack(helperKernelName) + ".hsaco");
                loaded            = entry && entry->load(std::memory_order_acquire);
            }

            if(!loaded)
            {
                hipError_t err;
                //Try xnack variations
                for(auto ver : {"", "-xnack-", "-xnack+"})
                {
                    std::string modifiedCOName = "Kernels.so-000-" + lazyArch + ver + ".hsaco";
                    err                        = loadCodeObjectFileOnce(lazyDir + modifiedCOName);

                    if(err == hipSuccess)
                    {
                        return err;
                    }

                    logCodeObjectLoadError(lazyDir + modifiedCOName, err);
                    if(err == hipErrorFileNotFound)
                    {
                        // We expect that we could fail for cases when we have xnack variations
                        // so clear hipErrorFileNotFound between iterations.
                        (void)m_moduleApi.getLastError();
                    }
                }

                return err;
            }

            return hipSuccess;
        }

        namespace
        {
            // Both launch APIs below take 32-bit grid parameters, but the values
            // handed to them come from dim3, which is vector3<size_t>. A grid that
            // does not fit is narrowed silently rather than rejected: measured on
            // gfx950, a 256-thread kernel at 2^24 + 16 workgroups wraps to a
            // 16-workgroup launch and leaves the other 16,777,216 workgroups' worth
            // of D holding whatever was there before, with no error raised.
            //
            // Solution selection does not rule this out for Stream-K: LaunchLimits
            // exempts it, yet several Stream-K paths still size the grid at one
            // workgroup per output tile (the insufficient-workspace fallback in
            // resolveStreamKSettings(), K == 0, the data-parallel debug knob), and
            // skFixedGrid / skGridMultiplier override it outright. Refusing the
            // launch is what makes those paths loud instead of silent.
            //
            // This covers launches that go through SolutionAdapter, which is not
            // every launch in the library. rocblaslt's rocRoller custom kernels
            // call hipExtModuleLaunchKernel directly (see
            // library/src/amd_detail/rocblaslt/src/rocroller/custom_kernels.cpp)
            // and never reach this function. That path builds its grid from
            // uint32_t tile counts rather than narrowing a 64-bit dim3, so it has
            // a different failure mode than the one guarded here, but it is not
            // protected by this check.
            bool fitsLaunchDim(TensileLite::dim3 const& dim)
            {
                constexpr size_t limit = std::numeric_limits<unsigned int>::max();
                return dim.x <= limit && dim.y <= limit && dim.z <= limit;
            }
        }

        hipError_t SolutionAdapter::launchKernel(KernelInvocation const& kernel)
        {
            return launchKernel(kernel, nullptr, nullptr, nullptr);
        }

        namespace
        {
            // swallowed is set when a best-effort record fails.
            hipError_t recordLaunchEvent(hipEvent_t     event,
                                         hipStream_t    stream,
                                         EventRecording recording,
                                         bool&          swallowed)
            {
                if(event == nullptr)
                    return hipSuccess;

                const bool       bestEffort = recording == EventRecording::BestEffort;
                const hipError_t before     = bestEffort ? hipPeekAtLastError() : hipSuccess;

                const hipError_t status = hipEventRecord(event, stream);
                if(status == hipSuccess || !bestEffort)
                    return status;

                // An error the thread already had is the caller's and stays.
                if(before == hipSuccess)
                    static_cast<void>(hipGetLastError());
                swallowed = true;
                return hipSuccess;
            }

            // Skipped after a swallowed start: a fresh stop against a reused
            // pair's older start would read as a plausible positive duration.
            hipError_t recordStopEvent(hipEvent_t     stopEvent,
                                       hipStream_t    stream,
                                       EventRecording recording,
                                       bool&          startSwallowed)
            {
                if(startSwallowed)
                    return hipSuccess;

                bool stopSwallowed = false;
                return recordLaunchEvent(stopEvent, stream, recording, stopSwallowed);
            }

#ifdef TENSILELITE_HAS_DATA_PREFETCH
            // HIP cannot capture a launch with a data prefetch: it returns an error and
            // invalidates the capture. The null and legacy streams are never captured, and asking
            // about them during another stream's capture leaves an error behind.
            bool mayBeCapturing(hipStream_t stream)
            {
                if(stream == nullptr || stream == hipStreamLegacy)
                    return false;

                hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
                return hipStreamIsCapturing(stream, &status) != hipSuccess
                       || status != hipStreamCaptureStatusNone;
            }
#endif
        }

        hipError_t SolutionAdapter::launchKernel(KernelInvocation const& kernel,
                                                 hipStream_t             stream,
                                                 hipEvent_t              startEvent,
                                                 hipEvent_t              stopEvent,
                                                 bool                    isKernelLoaded)
        {
            bool startSwallowed = false;
            return launchKernelMeasured(kernel,
                                        stream,
                                        startEvent,
                                        stopEvent,
                                        isKernelLoaded,
                                        EventRecording::Strict,
                                        startSwallowed,
                                        nextLaunchCopy());
        }

        hipError_t SolutionAdapter::launchKernelMeasured(KernelInvocation const& kernel,
                                                         hipStream_t             stream,
                                                         hipEvent_t              startEvent,
                                                         hipEvent_t              stopEvent,
                                                         bool                    isKernelLoaded,
                                                         EventRecording          recording,
                                                         bool&                   startSwallowed,
                                                         int                     copyIdx)
        {
#ifdef HIP_HAS_CLUSTER_LAUNCH
            const bool enableCluster = (kernel.clusterDim.x > 1 || kernel.clusterDim.y > 1);
#else
            const bool enableCluster = false;
#endif

            // First thing in the function, ahead of loading the code object: a grid
            // that cannot be expressed is impossible whether or not the kernel
            // loads, so there is no reason to pay for the module load, and this is
            // the last point where the 64-bit values are still intact. It also
            // precedes the m_debugSkipLaunch early return, so that debug knob
            // reports the invalid grid rather than hiding it behind success.
            // The two launch APIs below narrow different quantities, so each is
            // bounded against the one it actually passes.
            if(enableCluster)
            {
                if(kernel.clusterDim.x == 0 || kernel.clusterDim.y == 0)
                {
                    std::cerr << "hipDrvLaunchKernelEx: clusterDim.x and clusterDim.y must be non-zero "
                              << "(got " << kernel.clusterDim.x << ", " << kernel.clusterDim.y
                              << ") for kernel: " << kernel.kernelName << std::endl;
                    return hipErrorInvalidValue;
                }

                // Incomplete clusters can hang in hipDrvLaunchKernelEx. Do not pad
                // here: the work partition and reduction state already use this grid.
                if(kernel.numWorkGroups.x % kernel.clusterDim.x != 0
                   || kernel.numWorkGroups.y % kernel.clusterDim.y != 0)
                {
                    std::cerr << "hipDrvLaunchKernelEx: workgroup grid must be divisible by cluster "
                              << "dimensions (numWorkGroups " << kernel.numWorkGroups
                              << ", clusterDim " << kernel.clusterDim
                              << ") for kernel: " << kernel.kernelName << std::endl;
                    return hipErrorInvalidValue;
                }

                // hipDrvLaunchKernelEx enumerates the grid in workgroups.
                if(!fitsLaunchDim(kernel.numWorkGroups))
                {
                    std::cerr << "hipDrvLaunchKernelEx: workgroup count exceeds the 32-bit grid "
                              << "dimensions (numWorkGroups " << kernel.numWorkGroups
                              << ") for kernel: " << kernel.kernelName << std::endl;
                    return hipErrorInvalidValue;
                }

                // Cluster ids in y and z are 16-bit; more clusters would wrap.
                const size_t clustersY = kernel.numWorkGroups.y / kernel.clusterDim.y;
                const size_t clustersZ = kernel.numWorkGroups.z;
                if(clustersY > KernelInvocation::MaxClusterGridDimYZ
                   || clustersZ > KernelInvocation::MaxClusterGridDimYZ)
                {
                    std::cerr << "hipDrvLaunchKernelEx: cluster count in y/z (" << clustersY
                              << ", " << clustersZ << ") exceeds the cluster launch limit of "
                              << KernelInvocation::MaxClusterGridDimYZ
                              << " clusters (numWorkGroups " << kernel.numWorkGroups
                              << ", clusterDim " << kernel.clusterDim
                              << ") for kernel: " << kernel.kernelName << std::endl;
                    return hipErrorInvalidValue;
                }
            }
            else
            {
                // hipExtModuleLaunchKernel's globalWorkSize is in work items, so
                // the workGroupSize * numWorkGroups product is what has to fit.
                if(!fitsLaunchDim(kernel.numWorkItems))
                {
                    std::cerr << "hipExtModuleLaunchKernel: work-item count exceeds the 32-bit "
                              << "globalWorkSize parameters (numWorkItems " << kernel.numWorkItems
                              << ", from numWorkGroups " << kernel.numWorkGroups
                              << " of workgroup size " << kernel.workGroupSize
                              << ") for kernel: " << kernel.kernelName << std::endl;
                    return hipErrorInvalidValue;
                }
            }

            if(!isKernelLoaded && !kernel.codeObjectFile.empty())
            {
                FindCodeObject(kernel.codeObjectFile);
            }

            if(m_debug)
            {
                std::cout << "Kernel " << kernel.kernelName << std::endl;
                std::cout << " l" << kernel.workGroupSize << " x g" << kernel.numWorkGroups << " = "
                          << kernel.numWorkItems << std::endl;
                std::cout << kernel.args;
                for(auto const& region : kernel.dataPrefetch)
                    if(region.height > 0)
                        std::cout << " data prefetch " << region.address << ": " << region.height
                                  << " x " << region.width << " bytes, stride " << region.stride
                                  << std::endl;
            }
            if(m_debugSkipLaunch)
            {
                std::cout << "DEBUG: Skip kernel execution" << std::endl;
                HIP_CHECK_RETURN(recordLaunchEvent(startEvent, stream, recording, startSwallowed));
                HIP_CHECK_RETURN(recordStopEvent(stopEvent, stream, recording, startSwallowed));
                return hipSuccess;
            }

            hipFunction_t function;
            auto          findKernel = [&]() {
#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
                // Helper kernels carry their solution's code object name, but
                // TensileLite compiles them, as HIP source kernels, only into the
                // helper bundle (Kernels.so-000-<arch>.hsaco). A local payload's
                // code object holds the assembly kernels its shard names, so a
                // local module never has a helper.
                if(!kernel.isHelperKernel && isLocalCodeObject(kernel.codeObjectFile))
                {
                    hipError_t err
                        = getLocalKernel(function, kernel.codeObjectFile, kernel.kernelName);
                    if(err != hipErrorNotFound)
                        return err;
                }
#endif
                return getKernelFromCopy(function,
                                         kernel.kernelName,
                                         kernel.codeObjectFile,
                                         kernel.isHelperKernel,
                                         copyIdx);
            };
            HIP_CHECK_RETURN_WITH_LOG(
                findKernel(), [&](hipError_t error) {
                    std::cerr << "getKernel failed: " << kernel.kernelName << std::endl
                            << " with workgroup size: " << kernel.workGroupSize << std::endl
                            << " with numWorkGroups : " << kernel.numWorkGroups << std::endl
                            << " with numWorkItems : " << kernel.numWorkItems << std::endl
                            << " error: " << hipGetErrorString(error) << std::endl;
                });

            void*  kernelArgs = const_cast<void*>(kernel.args.data());
            size_t argsSize   = kernel.args.size();

            void* hipLaunchParams[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                       kernelArgs,
                                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                       &argsSize,
                                       HIP_LAUNCH_PARAM_END};

#ifndef HIP_HAS_CLUSTER_LAUNCH
            // A non-cluster launch would break cluster barriers and multicast loads.
            if(kernel.clusterDim.x > 1 || kernel.clusterDim.y > 1)
            {
                std::cerr << "Kernel " << kernel.kernelName << " requires workgroup cluster "
                          << kernel.clusterDim.x << "x" << kernel.clusterDim.y
                          << ", but this build has no HIP cluster launch support "
                             "(HIP_HAS_CLUSTER_LAUNCH is not defined)"
                          << std::endl;
                return hipErrorNotSupported;
            }
#endif

#ifdef TENSILELITE_HAS_DATA_PREFETCH
            const bool enablePrefetch
                = kernel.dataPrefetch[0].height > 0 && !mayBeCapturing(stream);
#else
            [[maybe_unused]] const bool enablePrefetch = false;
#endif

            HIP_CHECK_RETURN(recordLaunchEvent(startEvent, stream, recording, startSwallowed));

#ifdef HIP_HAS_CLUSTER_LAUNCH
            // hipExtModuleLaunchKernel takes no attributes, so a prefetch goes this way too.
            if(enableCluster || enablePrefetch)
            {
                HIP_LAUNCH_CONFIG config = {0};
                // The grid dimension is not affected by cluster launch, and is still enumerated
                // using number of blocks.
                // The grid dimension should be a multiple of cluster size.
                config.gridDimX = kernel.numWorkGroups.x;
                config.gridDimY = kernel.numWorkGroups.y;
                config.gridDimZ = kernel.numWorkGroups.z;
                config.blockDimX = kernel.workGroupSize.x;
                config.blockDimY = kernel.workGroupSize.y;
                config.blockDimZ = kernel.workGroupSize.z;

                hipLaunchAttribute attribute[2];
                unsigned int       numAttrs = 0;
                if(enableCluster)
                {
                    attribute[numAttrs].id               = hipLaunchAttributeClusterDimension;
                    attribute[numAttrs].val.clusterDim.x = kernel.clusterDim.x;
                    attribute[numAttrs].val.clusterDim.y = kernel.clusterDim.y;
                    attribute[numAttrs].val.clusterDim.z = 1;
                    ++numAttrs;
                }
#ifdef TENSILELITE_HAS_DATA_PREFETCH
                hipExtDynDataPrefetchConfig prefetch;
                if(enablePrefetch)
                {
                    prefetch.numRegions = 0;
                    prefetch.temporal   = hipExtDynDataPrefetchTemporalRegular;
                    for(auto const& region : kernel.dataPrefetch)
                        if(region.height > 0)
                            prefetch.regions[prefetch.numRegions++]
                                = {const_cast<void*>(region.address),
                                   region.stride,
                                   region.width,
                                   region.height};
                    attribute[numAttrs].id                  = hipLaunchAttributeExtDynDataPrefetch;
                    attribute[numAttrs].val.dynDataPrefetch = &prefetch;
                    ++numAttrs;
                }
#endif
                config.attrs = attribute;
                config.numAttrs = numAttrs;
                config.sharedMemBytes = kernel.sharedMemBytes;
                config.hStream = stream;

                const HIP_LAUNCH_CONFIG *pConfig = &config;
                HIP_CHECK_RETURN_WITH_LOG(hipDrvLaunchKernelEx(pConfig,
                                                               function,
                                                               nullptr,
                                                               (void**)&hipLaunchParams),
                    [&](hipError_t error) {
                        std::cerr << "hipDrvLaunchKernelEx failed: " << kernel.kernelName << std::endl
                                  << " with workgroup size: " << kernel.workGroupSize << std::endl
                                  << " with numWorkGroups : " << kernel.numWorkGroups << std::endl
                                  << " with numWorkItems : " << kernel.numWorkItems << std::endl
                                  << " error: " << hipGetErrorString(error) << std::endl;
                    }
                );
            }
            else
#endif
            {
                HIP_CHECK_RETURN_WITH_LOG(hipExtModuleLaunchKernel(function,
                                                          kernel.numWorkItems.x,
                                                          kernel.numWorkItems.y,
                                                          kernel.numWorkItems.z,
                                                          kernel.workGroupSize.x,
                                                          kernel.workGroupSize.y,
                                                          kernel.workGroupSize.z,
                                                          kernel.sharedMemBytes,
                                                          stream,
                                                          nullptr,
                                                          (void**)&hipLaunchParams,
                                                          nullptr,
                                                          nullptr
                                                          ),
                    [&](hipError_t error) {
                        std::cerr << "hipExtModuleLaunchKernel failed: " << kernel.kernelName << std::endl
                                  << " with workgroup size: " << kernel.workGroupSize << std::endl
                                  << " with numWorkGroups : " << kernel.numWorkGroups << std::endl
                                  << " with numWorkItems : " << kernel.numWorkItems << std::endl
                                  << " error: " << hipGetErrorString(error) << std::endl;
                    }
                );
            }

            HIP_CHECK_RETURN(recordStopEvent(stopEvent, stream, recording, startSwallowed));
            return hipSuccess;
        }

        hipError_t SolutionAdapter::launchKernels(std::vector<KernelInvocation> const& kernels)
        {
            // One copy for the whole call (see nextLaunchCopy).
            int const copyIdx = nextLaunchCopy();
            for(auto const& k : kernels)
            {
                bool startSwallowed = false;
                HIP_CHECK_RETURN_WITH_LOG(launchKernelMeasured(k,
                                                               nullptr,
                                                               nullptr,
                                                               nullptr,
                                                               false,
                                                               EventRecording::Strict,
                                                               startSwallowed,
                                                               copyIdx),
                    [&](hipError_t error) {
                        std::cerr << "launchKernel failed: " << k.kernelName << std::endl
                                << " with workgroup size: " << k.workGroupSize << std::endl
                                << " with numWorkGroups : " << k.numWorkGroups << std::endl
                                << " with numWorkItems : " << k.numWorkItems << std::endl
                                << " error: " << hipGetErrorString(error) << std::endl;
                    }
                );
            }
            return hipSuccess;
        }

        hipError_t SolutionAdapter::launchKernels(std::vector<KernelInvocation> const& kernels,
                                                  hipStream_t                          stream,
                                                  hipEvent_t                           startEvent,
                                                  hipEvent_t                           stopEvent,
                                                  bool                                 isKernelLoaded)
        {
            return launchKernels(
                kernels, stream, startEvent, stopEvent, isKernelLoaded, EventRecording::Strict);
        }

        hipError_t SolutionAdapter::launchKernels(std::vector<KernelInvocation> const& kernels,
                                                  hipStream_t                          stream,
                                                  hipEvent_t                           startEvent,
                                                  hipEvent_t                           stopEvent,
                                                  bool           isKernelLoaded,
                                                  EventRecording recording)
        {
            auto first = kernels.begin();
            auto last  = kernels.end() - 1;

            bool startSwallowed = false;
            // One copy for the whole call (see nextLaunchCopy).
            int const copyIdx = nextLaunchCopy();

            for(auto iter = kernels.begin(); iter != kernels.end(); iter++)
            {
                hipEvent_t kStart = nullptr;
                hipEvent_t kStop  = nullptr;

                if(iter == first)
                    kStart = startEvent;
                if(iter == last)
                    kStop = stopEvent;

                HIP_CHECK_RETURN_WITH_LOG(launchKernelMeasured(*iter,
                                                               stream,
                                                               kStart,
                                                               kStop,
                                                               isKernelLoaded,
                                                               recording,
                                                               startSwallowed,
                                                               copyIdx),
                    [&](hipError_t error) {
                        std::cerr << "launchKernel failed: " << iter->kernelName << std::endl
                                << " with workgroup size: " << iter->workGroupSize << std::endl
                                << " with numWorkGroups : " << iter->numWorkGroups << std::endl
                                << " with numWorkItems : " << iter->numWorkItems << std::endl
                                << " error: " << hipGetErrorString(error) << std::endl;
                    }
                );
            }
            return hipSuccess;
        }

        hipError_t SolutionAdapter::launchKernels(std::vector<KernelInvocation> const& kernels,
                                                  hipStream_t                          stream,
                                                  std::vector<hipEvent_t> const&       startEvents,
                                                  std::vector<hipEvent_t> const&       stopEvents)
        {
            if(kernels.size() != startEvents.size() || kernels.size() != stopEvents.size())
                throw std::runtime_error(concatenate("Must have an equal number of kernels (",
                                                     kernels.size(),
                                                     "), start events (",
                                                     startEvents.size(),
                                                     "), and stop events. (",
                                                     stopEvents.size(),
                                                     ")"));

            // One copy for the whole call (see nextLaunchCopy).
            int const copyIdx = nextLaunchCopy();
            for(size_t i = 0; i < kernels.size(); i++)
            {
                bool startSwallowed = false;
                HIP_CHECK_RETURN_WITH_LOG(launchKernelMeasured(kernels[i],
                                                               stream,
                                                               startEvents[i],
                                                               stopEvents[i],
                                                               false,
                                                               EventRecording::Strict,
                                                               startSwallowed,
                                                               copyIdx),
                    [&](hipError_t error) {
                        std::cerr << "launchKernel failed: " << kernels[i].kernelName << std::endl
                                << " with workgroup size: " << kernels[i].workGroupSize << std::endl
                                << " with numWorkGroups : " << kernels[i].numWorkGroups << std::endl
                                << " with numWorkItems : " << kernels[i].numWorkItems << std::endl
                                << " error: " << hipGetErrorString(error) << std::endl;
                    }
                );
            }
            return hipSuccess;
        }

        std::ostream& operator<<(std::ostream& stream, SolutionAdapter const& adapter)
        {
            stream << "hip::SolutionAdapter";

            if(adapter.m_debug)
            {
                stream << "[" << std::endl;
                for(auto const& name : adapter.m_loadedModuleNames)
                    stream << name << std::endl;

                stream << "]";
            }

            stream << " (" << adapter.name() << ", " << adapter.m_modules.size()
                   << " total modules)" << std::endl;

            return stream;
        }

        std::ostream& operator<<(std::ostream& stream, std::shared_ptr<SolutionAdapter> const& ptr)
        {
            if(ptr)
            {
                return stream << "*" << *ptr;
            }
            else
            {
                return stream << "(nullptr)";
            }
        }
    } // namespace hip
} // namespace TensileLite
