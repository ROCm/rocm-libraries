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

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <thread>

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "kernel_cache.hpp"
#include "logger.hpp"
#include "platform.hpp"
#include "sha256.hpp"

namespace hiptensor
{
    namespace kpack
    {
        namespace
        {
            using Digest = std::array<uint8_t, 32>;

            constexpr char     kMagic[8]   = {'H', 'T', 'K', 'E', 'C', 'A', 'C', 'H'};
            constexpr uint32_t kFormat     = 1;
            constexpr uint32_t kMaxEntries = 1u << 20;
            // the largest string or code object a file may hold
            constexpr uint64_t kMaxField = uint64_t(1) << 31;

            bool envFlag(char const* name)
            {
                auto value = getEnvironmentVariable(name);
                return value && !value->empty() && *value != "0";
            }

            void logCache(CacheOwner const& owner, char const* api, std::string const& msg)
            {
                Logger::instance()->logHeuristics(api, (owner.logLabel + ": " + msg).c_str());
            }

            // ------------------------------------------------------------- byte streams

            struct Writer
            {
                std::vector<uint8_t> bytes;
                void                 u32(uint32_t v)
                {
                    for(int i = 0; i < 4; i++)
                    {
                        bytes.push_back(uint8_t(v >> (8 * i)));
                    }
                }
                void u64(uint64_t v)
                {
                    for(int i = 0; i < 8; i++)
                    {
                        bytes.push_back(uint8_t(v >> (8 * i)));
                    }
                }
                void raw(void const* p, size_t n)
                {
                    auto const* b = static_cast<uint8_t const*>(p);
                    bytes.insert(bytes.end(), b, b + n);
                }
                void str(std::string const& s)
                {
                    u64(s.size());
                    raw(s.data(), s.size());
                }
                void blob(std::vector<uint8_t> const& v)
                {
                    u64(v.size());
                    raw(v.data(), v.size());
                }
            };

            struct Reader
            {
                uint8_t const* p;
                size_t         size;
                size_t         at = 0;
                bool           ok = true;
                bool           need(uint64_t n)
                {
                    if(!ok || n > size - at)
                    {
                        ok = false;
                    }
                    return ok;
                }
                uint32_t u32()
                {
                    uint32_t v = 0;
                    if(need(4))
                    {
                        for(int i = 0; i < 4; i++)
                        {
                            v |= uint32_t(p[at + i]) << (8 * i);
                        }
                        at += 4;
                    }
                    return v;
                }
                uint64_t u64()
                {
                    uint64_t v = 0;
                    if(need(8))
                    {
                        for(int i = 0; i < 8; i++)
                        {
                            v |= uint64_t(p[at + i]) << (8 * i);
                        }
                        at += 8;
                    }
                    return v;
                }
                std::string str()
                {
                    uint64_t const n = u64();
                    if(n > kMaxField || !need(n))
                    {
                        ok = false;
                        return {};
                    }
                    std::string s(reinterpret_cast<char const*>(p + at), size_t(n));
                    at += size_t(n);
                    return s;
                }
                std::vector<uint8_t> blob()
                {
                    uint64_t const n = u64();
                    if(n > kMaxField || !need(n))
                    {
                        ok = false;
                        return {};
                    }
                    std::vector<uint8_t> v(p + at, p + at + n);
                    at += size_t(n);
                    return v;
                }
                Digest digest()
                {
                    Digest d{};
                    if(need(d.size()))
                    {
                        std::memcpy(d.data(), p + at, d.size());
                        at += d.size();
                    }
                    return d;
                }
            };

            // ----------------------------------------------------------- trusted files

#ifndef _WIN32
            // The user id unmapped ids show as inside a user namespace (a container's view of
            // the host's root-owned directories).
            uid_t overflowUid()
            {
                static uid_t const uid = [] {
                    unsigned long value = 65534;
                    if(FILE* f = std::fopen("/proc/sys/kernel/overflowuid", "r"))
                    {
                        if(std::fscanf(f, "%lu", &value) != 1)
                        {
                            value = 65534;
                        }
                        std::fclose(f);
                    }
                    return static_cast<uid_t>(value);
                }();
                return uid;
            }

            // A directory of the user or root (or of an id unmapped in the user namespace) that
            // no one else may write unless it is sticky (/tmp).
            bool trustedDirectory(std::string const& path, std::string& reason)
            {
                auto        slash = path.find_last_of('/');
                std::string dir   = slash == std::string::npos ? std::string(".")
                                    : slash == 0               ? std::string("/")
                                                               : path.substr(0, slash);
                struct stat st;
                if(stat(dir.c_str(), &st) != 0)
                {
                    reason = "cannot stat the directory of " + path;
                    return false;
                }
                bool const owned
                    = st.st_uid == getuid() || st.st_uid == 0 || st.st_uid == overflowUid();
                bool const writable = (st.st_mode & (S_IWGRP | S_IWOTH)) != 0;
                if(!owned || (writable && (st.st_mode & S_ISVTX) == 0))
                {
                    reason = "the directory of " + path
                             + " is not owned by the user or is writable by others";
                    return false;
                }
                return true;
            }

            // A regular file of the user or root that no one else may write.
            bool trustedFile(int fd, std::string const& path, std::string& reason)
            {
                struct stat st;
                if(fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
                {
                    reason = path + " is not a regular file";
                    return false;
                }
                if((st.st_uid != getuid() && st.st_uid != 0)
                   || (st.st_mode & (S_IWGRP | S_IWOTH)) != 0)
                {
                    reason = path + " is not owned by the user or is writable by others";
                    return false;
                }
                return true;
            }
#endif

            // Reads a whole trusted file.
            bool readFile(std::string const& path, std::vector<uint8_t>& out, std::string& reason)
            {
#ifdef _WIN32
                std::ifstream file(path, std::ios::binary);
                if(!file)
                {
                    reason = "cannot open " + path;
                    return false;
                }
                out.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
                return true;
#else
                if(!trustedDirectory(path, reason))
                {
                    return false;
                }
                int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
                if(fd < 0)
                {
                    reason = "cannot open " + path;
                    return false;
                }
                if(!trustedFile(fd, path, reason))
                {
                    close(fd);
                    return false;
                }
                out.clear();
                uint8_t buf[1 << 16];
                for(;;)
                {
                    ssize_t got = read(fd, buf, sizeof(buf));
                    if(got < 0)
                    {
                        reason = "cannot read " + path;
                        close(fd);
                        return false;
                    }
                    if(got == 0)
                    {
                        break;
                    }
                    out.insert(out.end(), buf, buf + got);
                }
                close(fd);
                return true;
#endif
            }

            // Writes a whole file atomically (a temporary file, flushed, then renamed).
            bool writeFile(std::string const&          path,
                           std::vector<uint8_t> const& bytes,
                           std::string&                reason)
            {
                std::string tmp
                    = path + ".tmp."
#ifdef _WIN32
                      + std::to_string(_getpid())
#else
                      + std::to_string(getpid())
#endif
                      + "."
                      + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
#ifdef _WIN32
                {
                    std::ofstream file(tmp, std::ios::binary | std::ios::trunc);
                    if(!file
                       || !file.write(reinterpret_cast<char const*>(bytes.data()),
                                      static_cast<std::streamsize>(bytes.size())))
                    {
                        reason = "cannot write " + tmp;
                        std::remove(tmp.c_str());
                        return false;
                    }
                }
                std::remove(path.c_str());
#else
                if(!trustedDirectory(path, reason))
                {
                    return false;
                }
                int fd
                    = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
                if(fd < 0)
                {
                    reason = "cannot create " + tmp;
                    return false;
                }
                size_t done = 0;
                while(done < bytes.size())
                {
                    ssize_t put = write(fd, bytes.data() + done, bytes.size() - done);
                    if(put <= 0)
                    {
                        reason = "cannot write " + tmp;
                        close(fd);
                        unlink(tmp.c_str());
                        return false;
                    }
                    done += size_t(put);
                }
                if(fsync(fd) != 0 || close(fd) != 0)
                {
                    reason = "cannot flush " + tmp;
                    unlink(tmp.c_str());
                    return false;
                }
#endif
                if(std::rename(tmp.c_str(), path.c_str()) != 0)
                {
                    reason = "cannot rename " + tmp + " to " + path;
                    std::remove(tmp.c_str());
                    return false;
                }
                return true;
            }

            // ------------------------------------------------------------- file format

            // An entry's record: its fields, then the SHA-256 of their bytes.
            void writeEntry(Writer& w, CacheEntry const& e)
            {
                Writer f;
                f.str(e.specKey);
                f.str(e.compilerId);
                f.str(e.kernelName);
                f.blob(e.code);
                w.raw(f.bytes.data(), f.bytes.size());
                auto const sha = digest::sha256Of(f.bytes.data(), f.bytes.size());
                w.raw(sha.data(), sha.size());
            }

            // False when the record is damaged (the reader then stops: its length is unknown).
            bool readEntry(Reader& r, CacheEntry& e, bool& damaged)
            {
                size_t const begin = r.at;
                e.specKey          = r.str();
                e.compilerId       = r.str();
                e.kernelName       = r.str();
                e.code             = r.blob();
                size_t const end   = r.at;
                Digest const sha   = r.digest();
                if(!r.ok)
                {
                    return false;
                }
                damaged = digest::sha256Of(r.p + begin, end - begin) != sha;
                return true;
            }

            // A file: magic, format, backend name, ABI, ISA, entry count, the SHA-256 of these,
            // then the entries.
            std::vector<uint8_t> fileOf(CacheOwner const&                     owner,
                                        std::string const&                    isa,
                                        std::vector<CacheEntry const*> const& entries)
            {
                Writer w;
                w.raw(kMagic, sizeof(kMagic));
                w.u32(kFormat);
                w.str(owner.backendName);
                w.u32(owner.abi);
                w.str(isa);
                w.u32(static_cast<uint32_t>(entries.size()));
                auto const sha = digest::sha256Of(w.bytes.data(), w.bytes.size());
                w.raw(sha.data(), sha.size());
                for(auto const* e : entries)
                {
                    writeEntry(w, *e);
                }
                return w.bytes;
            }

            // The single-entry file of the cache directory for a key.
            std::string dirPathOf(std::string const& dir,
                                  std::string const& isa,
                                  std::string const& specKey)
            {
                std::string const key = isa + "\n" + specKey;
                auto const        sha = digest::sha256Of(key.data(), key.size());
                return dir + "/" + digest::hexOf(sha.data(), 16) + ".htk";
            }
        } // namespace

        // ------------------------------------------------------------------- CacheEntry

        hipFunction_t CacheEntry::function(std::string& reason) const
        {
            int device = 0;
            if(hipGetDevice(&device) != hipSuccess)
            {
                reason = "no current device";
                return nullptr;
            }
            std::scoped_lock lock(mMutex);
            for(auto const& [d, f] : mFunctions)
            {
                if(d == device)
                {
                    return f;
                }
            }
            hipModule_t   module   = nullptr;
            hipFunction_t function = nullptr;
            if(hipModuleLoadData(&module, code.data()) != hipSuccess)
            {
                static_cast<void>(hipGetLastError());
                reason = "cannot load the code object of " + kernelName;
                return nullptr;
            }
            if(hipModuleGetFunction(&function, module, kernelName.c_str()) != hipSuccess)
            {
                static_cast<void>(hipGetLastError());
                static_cast<void>(hipModuleUnload(module));
                reason = "no kernel " + kernelName + " in its code object";
                return nullptr;
            }
            mFunctions.emplace_back(device, function);
            return function;
        }

        // ------------------------------------------------------------------ KernelCache

        struct KernelCache::Impl
        {
            CacheOwner                                         owner;
            mutable std::mutex                                 mutex;
            std::condition_variable                            done;
            std::map<std::string, std::shared_ptr<CacheEntry>> entries; // isa \n specKey
            std::set<std::string>                              inFlight;
            std::map<std::string, std::string>                 refused;

            void insert(std::shared_ptr<CacheEntry> e)
            {
                entries[e->isa + "\n" + e->specKey] = std::move(e);
            }

            // The entries of the cache directory (none without HIPTENSOR_KERNEL_CACHE_DIR).
            std::optional<std::string> directory() const
            {
                auto dir = getEnvironmentVariable("HIPTENSOR_KERNEL_CACHE_DIR");
                if(!dir || dir->empty())
                {
                    return std::nullopt;
                }
                return dir;
            }

            // Parses a file of `isa` into entries; the status of the API.
            hiptensorStatus_t parse(std::vector<uint8_t> const&               bytes,
                                    std::string const&                        path,
                                    std::string const&                        isa,
                                    char const*                               api,
                                    std::vector<std::shared_ptr<CacheEntry>>& out,
                                    int&                                      damaged)
            {
                Reader r{bytes.data(), bytes.size()};
                if(!r.need(sizeof(kMagic))
                   || std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0)
                {
                    logCache(owner, api, path + " is not a kernel cache file");
                    return HIPTENSOR_STATUS_IO_ERROR;
                }
                r.at                      = sizeof(kMagic);
                uint32_t const    format  = r.u32();
                std::string const backend = r.str();
                uint32_t const    abi     = r.u32();
                std::string const fileIsa = r.str();
                uint32_t const    count   = r.u32();
                size_t const      headEnd = r.at;
                Digest const      sha     = r.digest();
                if(!r.ok || digest::sha256Of(bytes.data(), headEnd) != sha || count > kMaxEntries)
                {
                    logCache(owner, api, path + " has a damaged header");
                    return HIPTENSOR_STATUS_IO_ERROR;
                }
                if(format != kFormat || backend != owner.backendName || abi != owner.abi
                   || fileIsa != isa)
                {
                    logCache(owner,
                             api,
                             path + " holds kernels of another format, backend, ABI or device ("
                                 + backend + ", " + fileIsa + ")");
                    return HIPTENSOR_STATUS_INVALID_VALUE;
                }
                bool const acceptStale = envFlag("HIPTENSOR_KERNEL_CACHE_ACCEPT_STALE");
                for(uint32_t i = 0; i < count; i++)
                {
                    auto e   = std::make_shared<CacheEntry>();
                    bool bad = false;
                    if(!readEntry(r, *e, bad))
                    {
                        damaged += int(count - i);
                        break;
                    }
                    if(bad || e->specKey.rfind(owner.specKeyPrefix, 0) != 0)
                    {
                        damaged++;
                        continue;
                    }
                    e->isa      = isa;
                    e->fromFile = true;
                    e->dormant  = e->compilerId != owner.compilerId && !acceptStale;
                    out.push_back(std::move(e));
                }
                return HIPTENSOR_STATUS_SUCCESS;
            }
        };

        KernelCache::KernelCache(CacheOwner owner)
            : mImpl(std::make_shared<Impl>())
        {
            mImpl->owner = std::move(owner);
        }

        KernelCache& KernelCache::of(CacheOwner const& owner)
        {
            static std::mutex                                          mutex;
            static std::map<std::string, std::unique_ptr<KernelCache>> caches;
            std::scoped_lock                                           lock(mutex);
            auto& slot = caches[owner.backendName];
            if(!slot)
            {
                slot.reset(new KernelCache(owner));
            }
            return *slot;
        }

        size_t KernelCache::size() const
        {
            std::scoped_lock lock(mImpl->mutex);
            return mImpl->entries.size();
        }

        bool KernelCache::obtain(std::string const& specKey,
                                 std::string const& isa,
                                 bool               allowCompile,
                                 CompileFn const&   compile,
                                 Obtained&          out,
                                 std::string&       reason)
        {
            auto&             m   = *mImpl;
            std::string const key = isa + "\n" + specKey;
            out                   = Obtained{};
            {
                std::unique_lock lock(m.mutex);
                for(;;)
                {
                    auto found = m.entries.find(key);
                    if(found != m.entries.end() && !found->second->dormant)
                    {
                        out.entry   = found->second;
                        out.fileHit = found->second->fromFile;
                        return true;
                    }
                    auto refused = m.refused.find(key);
                    if(refused != m.refused.end())
                    {
                        reason = refused->second;
                        return false;
                    }
                    if(m.inFlight.count(key) == 0)
                    {
                        break;
                    }
                    m.done.wait(lock);
                }
                m.inFlight.insert(key);
            }
            // this thread obtains the key; the others wait for it
            struct Flight
            {
                Impl&              m;
                std::string const& key;
                ~Flight()
                {
                    {
                        std::scoped_lock lock(m.mutex);
                        m.inFlight.erase(key);
                    }
                    m.done.notify_all();
                }
            } flight{m, key};

            auto const dir = m.directory();
            if(dir)
            {
                std::vector<uint8_t> bytes;
                std::string          why;
                std::string const    path = dirPathOf(*dir, isa, specKey);
                if(readFile(path, bytes, why))
                {
                    std::vector<std::shared_ptr<CacheEntry>> read;
                    int                                      damaged = 0;
                    if(m.parse(bytes, path, isa, "KernelCacheDirectory", read, damaged)
                           == HIPTENSOR_STATUS_SUCCESS
                       && read.size() == 1 && read[0]->specKey == specKey && !read[0]->dormant)
                    {
                        std::scoped_lock lock(m.mutex);
                        m.insert(read[0]);
                        out.entry  = read[0];
                        out.dirHit = true;
                        return true;
                    }
                }
            }
            if(!allowCompile)
            {
                reason = "not in the kernel cache, and compiling is not allowed";
                return false;
            }

            auto       entry = std::make_shared<CacheEntry>();
            auto const t0    = std::chrono::steady_clock::now();
            bool const ok    = compile(*entry, reason);
            out.compileMs
                = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                      .count();
            std::scoped_lock lock(m.mutex);
            if(!ok)
            {
                m.refused[key] = reason;
                return false;
            }
            entry->specKey    = specKey;
            entry->isa        = isa;
            entry->compilerId = m.owner.compilerId;
            m.insert(entry);
            out.entry    = entry;
            out.compiled = true;
            if(dir)
            {
                std::string why;
                if(!writeFile(
                       dirPathOf(*dir, isa, specKey), fileOf(m.owner, isa, {entry.get()}), why))
                {
                    logCache(m.owner, "KernelCacheDirectory", why);
                }
            }
            return true;
        }

        hiptensorStatus_t KernelCache::write(char const* fileName, std::string const& isa)
        {
            auto&                          m = *mImpl;
            std::vector<CacheEntry const*> list;
            std::vector<uint8_t>           bytes;
            {
                std::scoped_lock lock(m.mutex);
                for(auto const& [key, e] : m.entries)
                {
                    if(e->isa == isa)
                    {
                        list.push_back(e.get());
                    }
                }
                bytes = fileOf(m.owner, isa, list);
            }
            std::string reason;
            if(!writeFile(fileName, bytes, reason))
            {
                logCache(m.owner, "hiptensorWriteKernelCacheToFile", reason);
                return HIPTENSOR_STATUS_IO_ERROR;
            }
            logCache(m.owner,
                     "hiptensorWriteKernelCacheToFile",
                     "wrote " + std::to_string(list.size()) + " kernels to " + fileName);
            return HIPTENSOR_STATUS_SUCCESS;
        }

        hiptensorStatus_t KernelCache::read(char const* fileName, std::string const& isa)
        {
            auto&                m   = *mImpl;
            char const*          api = "hiptensorReadKernelCacheFromFile";
            std::vector<uint8_t> bytes;
            std::string          reason;
            if(!readFile(fileName, bytes, reason))
            {
                logCache(m.owner, api, reason);
                return HIPTENSOR_STATUS_IO_ERROR;
            }
            if(bytes.empty())
            {
                return HIPTENSOR_STATUS_SUCCESS;
            }
            std::vector<std::shared_ptr<CacheEntry>> read;
            int                                      damaged = 0;
            auto const status = m.parse(bytes, fileName, isa, api, read, damaged);
            if(status != HIPTENSOR_STATUS_SUCCESS)
            {
                return status;
            }
            int merged = 0, dormant = 0;
            {
                std::scoped_lock lock(m.mutex);
                for(auto& e : read)
                {
                    std::string const key   = e->isa + "\n" + e->specKey;
                    auto              found = m.entries.find(key);
                    // a served entry stays; a file's entry replaces a dormant one
                    if(found != m.entries.end() && !found->second->dormant)
                    {
                        continue;
                    }
                    dormant += e->dormant;
                    merged++;
                    m.insert(e);
                }
            }
            logCache(m.owner,
                     api,
                     "read " + std::to_string(merged) + " kernels from " + fileName + " ("
                         + std::to_string(dormant) + " of another compiler, not used; "
                         + std::to_string(damaged) + " damaged or foreign, dropped)");
            return HIPTENSOR_STATUS_SUCCESS;
        }
    } // namespace kpack
} // namespace hiptensor
