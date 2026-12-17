/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2017 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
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

#include <miopen/binary_cache.hpp>
#include <miopen/handle.hpp>
#include <miopen/md5.hpp>
#include <miopen/errors.hpp>
#include <miopen/env.hpp>
#include <miopen/stringutils.hpp>
#include <miopen/expanduser.hpp>
#include <miopen/filesystem_checker.hpp>
#include <miopen/logger.hpp>
#include <miopen/miopen.h>
#include <miopen/version.h>
#if MIOPEN_ENABLE_SQLITE
#include <miopen/sqlite_db.hpp>
#endif
#include <miopen/kern_db.hpp>
#include <miopen/db.hpp>
#include <miopen/db_path.hpp>
#include <miopen/target_properties.hpp>
#include <miopen/filesystem.hpp>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DISABLE_CACHE)
MIOPEN_DECLARE_ENV_VAR_STR(MIOPEN_CUSTOM_CACHE_DIR)

namespace miopen {

static fs::path ComputeSysCachePath()
{
    auto p = miopen::ExpandUser(GetSystemDbPath());
    if(!fs::exists(p))
        p.clear();
    return p;
}

static fs::path ComputeUserCachePath()
{
#ifdef MIOPEN_CACHE_DIR
    fs::path p;
    /// If MIOPEN_CUSTOM_CACHE_DIR is set in the environment, then
    /// use exactly that path.
    const auto& custom = env::value(MIOPEN_CUSTOM_CACHE_DIR);

    const std::string cache_dir = !custom.empty() ? custom : MIOPEN_CACHE_DIR;
    const std::string version   = std::to_string(MIOPEN_VERSION_MAJOR)       //
                                + "." + std::to_string(MIOPEN_VERSION_MINOR) //
                                + "." + std::to_string(MIOPEN_VERSION_PATCH) //
                                + "." + MIOPEN_STRINGIZE(MIOPEN_VERSION_TWEAK);
    p = miopen::ExpandUser(cache_dir) / version;
    if(GetFilesystemChecker().IsNetworkedFilesystem(p))
    {
#if !MIOPEN_BUILD_DEV
        if(custom.empty())
        {
            const auto fallback = fs::temp_directory_path() / ".cache" / "miopen" / version;
            MIOPEN_LOG_NQ_(miopen::LoggingLevel::Warning,
                           "Kernel cache path '"
                               << p.string() << "' is on a network filesystem. "
                               << "Redirecting to '" << fallback.string()
                               << "'; cached kernels may not persist. "
                               << "Set MIOPEN_CUSTOM_CACHE_DIR to node-local storage.");
            p = fallback;
        }
        else
#endif
        {
            MIOPEN_LOG_NQ_(miopen::LoggingLevel::Warning,
                           "Kernel cache path '"
                               << p.string() << "' is on a network filesystem. "
                               << "This may cause slow algorithm finds or timeouts. "
                               << "Set MIOPEN_CUSTOM_CACHE_DIR to node-local storage.");
        }
    }

    if(!fs::exists(p) && !MIOPEN_DISABLE_USERDB)
        fs::create_directories(p);
    return p;
#else
    return {};
#endif
}

namespace {
struct CachedPath
{
    std::once_flag initialized;
    fs::path value;
};

// Retain path state through process teardown: exit handlers may still query it.
CachedPath& UserCachePathRef()
{
    static auto* const path = new CachedPath;
    return *path;
}

CachedPath& SysCachePathRef()
{
    static auto* const path = new CachedPath;
    return *path;
}

const fs::path& GetUserCachePathInternal()
{
    auto& path = UserCachePathRef();
    std::call_once(path.initialized, [&path] { path.value = ComputeUserCachePath(); });
    return path.value;
}

const fs::path& GetSysCachePathInternal()
{
    auto& path = SysCachePathRef();
    std::call_once(path.initialized, [&path] { path.value = ComputeSysCachePath(); });
    return path.value;
}
} // namespace

fs::path GetCachePath(bool is_system)
{
    if(is_system)
    {
        if(MIOPEN_DISABLE_SYSDB)
            return {};
        else
            return GetSysCachePathInternal();
    }
    else
    {
        if(MIOPEN_DISABLE_USERDB)
            return {};
        else
            return GetUserCachePathInternal();
    }
}

#ifdef MIOPEN_BUILD_TESTING
namespace testing {
void ResetCachedPaths()
{
    auto* user   = &UserCachePathRef();
    auto* system = &SysCachePathRef();
    std::destroy_at(user);
    std::construct_at(user);
    std::destroy_at(system);
    std::construct_at(system);
}
} // namespace testing
#endif

bool IsCacheDisabled()
{
#ifdef MIOPEN_CACHE_DIR
    if(MIOPEN_DISABLE_USERDB && MIOPEN_DISABLE_SYSDB)
        return true;
    else
        return env::enabled(MIOPEN_DISABLE_CACHE);
#else
    return true;
#endif
}

#if MIOPEN_ENABLE_SQLITE_KERN_CACHE
using KDb = DbTimer<MultiFileDb<KernDb, KernDb, false>>;
KDb GetDb(const TargetProperties& target, size_t num_cu)
{
    fs::path user_path;
    if(!IsUserDbDisabled())
    {
        const auto& user_dir = GetUserCachePathInternal();
        if(!user_dir.empty())
            user_path = user_dir / (Handle::GetDbBasename(target, num_cu) + ".ukdb");
    }
    const auto& sys_dir = GetSysCachePathInternal();
    fs::path sys_path   = sys_dir / (Handle::GetDbBasename(target, num_cu) + ".kdb");
    if(!fs::exists(sys_path))
        sys_path = sys_dir / (target.DbId() + ".kdb");
#if !MIOPEN_EMBED_DB
    if(!fs::exists(sys_path))
        sys_path = fs::path{};
#endif
    return {DbKinds::KernelDb, sys_path, user_path};
}
#endif

fs::path GetCacheFile(const std::string& device, const fs::path& name, const std::string& args)
{
    const auto filename = make_object_file_name(name);
    return GetCachePath(false) / miopen::md5(device + ":" + args) / filename;
}

#if MIOPEN_ENABLE_SQLITE_KERN_CACHE
std::vector<char> LoadBinary(const TargetProperties& target,
                             const size_t num_cu,
                             const fs::path& name,
                             const std::string& args)
{
    if(miopen::IsCacheDisabled())
        return {};

    auto db = GetDb(target, num_cu);

    const auto filename = make_object_file_name(name);
    const KernelConfig cfg{filename, args, {}};

    MIOPEN_LOG_I2("Loading binary for: " << filename << "; args: " << args);
    auto record = db.FindRecord(cfg);
    if(record)
    {
        MIOPEN_LOG_I2("Successfully loaded binary for: " << filename << "; args: " << args);
        return *record;
    }
    else
    {
        MIOPEN_LOG_I2("Unable to load binary for: " << filename << "; args: " << args);
        return {};
    }
}

void SaveBinary(const std::vector<char>& hsaco,
                const TargetProperties& target,
                const std::size_t num_cu,
                const fs::path& name,
                const std::string& args)
{
    if(miopen::IsCacheDisabled())
        return;

    auto db = GetDb(target, num_cu);

    const auto filename = make_object_file_name(name);
    KernelConfig cfg{filename, args, hsaco};

    MIOPEN_LOG_I2("Saving binary for: " << filename << "; args: " << args);
    db.StoreRecord(cfg);
}

KernelCacheBatch::KernelCacheBatch() { KernDb::BeginBatch(); }

KernelCacheBatch::~KernelCacheBatch()
{
    if(!active)
        return;
    KernDb::EndBatch();
    try
    {
        KernDb::FlushAll();
    }
    catch(const std::exception& ex)
    {
        MIOPEN_LOG_E(ex.what());
    }
}

void KernelCacheBatch::Commit()
{
    if(!active)
        return;
    active = false;
    // End the batch first so that stores racing with this commit are written through.
    KernDb::EndBatch();
    KernDb::FlushAll();
}

void KernelCacheBatch::FlushExpired() const
{
    if(active)
        KernDb::FlushAll(true);
}
#else
fs::path LoadBinary(const TargetProperties& target,
                    const size_t num_cu,
                    const fs::path& name,
                    const std::string& args)
{
    if(miopen::IsCacheDisabled())
        return {};

    (void)num_cu;
    auto f = GetCacheFile(target.DbId(), name, args);
    if(fs::exists(f))
    {
        return f;
    }
    else
    {
        return {};
    }
}

fs::path SaveBinary(const fs::path& binary_path,
                    const TargetProperties& target,
                    const fs::path& name,
                    const std::string& args)
{
    if(miopen::IsCacheDisabled())
    {
        fs::remove(binary_path);
        return {};
    }
    else
    {
        auto p = GetCacheFile(target.DbId(), name, args);
        fs::create_directories(p.parent_path());
        fs::rename(binary_path, p);
        return p;
    }
}
#endif
} // namespace miopen
