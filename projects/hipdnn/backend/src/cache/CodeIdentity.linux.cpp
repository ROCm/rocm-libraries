// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <iterator>
#include <link.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <system_error>
#include <tuple>
#include <utility>

namespace hipdnn_backend::cache
{

namespace
{

namespace fs = std::filesystem;

// The loader retains the original name even after an atomic upgrade. Its program headers
// still reside in the mapped image, so use their address to identify the backing inode.
struct LoadedObject
{
    fs::path path;
    uintptr_t address;
};

std::vector<LoadedObject> loadedObjects()
{
    std::vector<LoadedObject> objects;
    dl_iterate_phdr(
        [](dl_phdr_info* info, size_t /*size*/, void* data) {
            if(info->dlpi_name != nullptr && info->dlpi_name[0] != '\0')
            {
                static_cast<std::vector<LoadedObject>*>(data)->push_back(
                    {info->dlpi_name, reinterpret_cast<uintptr_t>(info->dlpi_phdr)});
            }
            return 0;
        },
        &objects);
    return objects;
}

/// True for "<stem>.so" followed by a version, such as "libamd_comgr.so.3.0.70100".
bool isVersionedLibrary(const std::string& name, std::string_view stem)
{
    const std::string prefix = std::string(stem) + ".so";
    return name.size() >= prefix.size() && name.compare(0, prefix.size(), prefix) == 0
           && (name.size() == prefix.size() || name[prefix.size()] == '.');
}

std::optional<fs::path> canonicalOf(const fs::path& path)
{
    std::error_code error;
    auto canonical = fs::canonical(path, error);
    if(error)
    {
        return std::nullopt;
    }
    return canonical;
}

std::optional<fs::path> findLoaded(const std::vector<fs::path>& objects, std::string_view stem)
{
    for(const auto& object : objects)
    {
        if(isVersionedLibrary(object.filename().string(), stem))
        {
            return canonicalOf(object);
        }
    }
    return std::nullopt;
}

/// Matches dynamically linked LLVM or clang-cpp shared libraries on distro builds where comgr
/// does not statically link LLVM (e.g. "libLLVM.so.20.1", "libLLVM-20.so", "libclang-cpp.so.20").
std::optional<std::string> dynamicLlvmStem(const std::string& filename)
{
    for(const auto& [prefix, logical] :
        std::array<std::pair<std::string_view, std::string_view>, 2>{
            {{"libLLVM", "llvm"}, {"libclang-cpp", "clang-cpp"}}})
    {
        if(filename.size() > prefix.size() && filename.compare(0, prefix.size(), prefix) == 0
           && (filename[prefix.size()] == '.' || filename[prefix.size()] == '-')
           && filename.find(".so") != std::string::npos)
        {
            return std::string(logical);
        }
    }
    return std::nullopt;
}

/// "<stem>.so.<major>" in @p directory, the name the HIP runtime loads; the highest major
/// if there are several.
std::optional<fs::path> findBeside(const fs::path& directory, std::string_view stem)
{
    const std::string prefix = std::string(stem) + ".so.";
    std::optional<fs::path> best;
    unsigned long bestMajor = 0;
    std::error_code error;
    for(fs::directory_iterator it(directory, error), end; !error && it != end; it.increment(error))
    {
        const auto name = it->path().filename().string();
        if(name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0)
        {
            continue;
        }
        const auto major = name.substr(prefix.size());
        if(!std::all_of(
               major.begin(), major.end(), [](unsigned char c) { return std::isdigit(c); }))
        {
            continue;
        }
        const auto value = std::stoul(major);
        if(!best || value > bestMajor)
        {
            best = it->path();
            bestMajor = value;
        }
    }
    if(!best)
    {
        return std::nullopt;
    }
    return canonicalOf(*best);
}

std::string expandOrigin(std::string runpath, const fs::path& originDir)
{
    const auto origin = originDir.string();
    for(const std::string_view token : {"${ORIGIN}", "$ORIGIN"})
    {
        size_t pos = 0;
        while((pos = runpath.find(token, pos)) != std::string::npos)
        {
            runpath.replace(pos, token.size(), origin);
            pos += origin.size();
        }
    }
    return runpath;
}

std::optional<fs::path> resolveNeededLibrary(const std::string& soname,
                                             const fs::path& ownerBinary,
                                             const std::vector<std::string>& runpaths,
                                             const std::vector<fs::path>& loaded,
                                             const std::vector<fs::path>& toolchainDirs)
{
    for(const auto& object : loaded)
    {
        if(object.filename() == soname)
        {
            if(auto resolved = canonicalOf(object))
            {
                return resolved;
            }
        }
    }
    const auto ownerDir = ownerBinary.parent_path();
    for(const auto& rawDir : runpaths)
    {
        if(auto resolved = canonicalOf(fs::path(expandOrigin(rawDir, ownerDir)) / soname))
        {
            return resolved;
        }
    }
    for(const auto& dir : toolchainDirs)
    {
        if(auto resolved = canonicalOf(dir / soname))
        {
            return resolved;
        }
    }
    const auto ldLibPath = hipdnn_data_sdk::utilities::getSecureEnv("LD_LIBRARY_PATH");
    if(!ldLibPath.empty())
    {
        size_t pos = 0;
        while(pos <= ldLibPath.size())
        {
            const auto end = std::min(ldLibPath.find(':', pos), ldLibPath.size());
            const auto dir = ldLibPath.substr(pos, end - pos);
            if(!dir.empty())
            {
                if(auto resolved = canonicalOf(fs::path(dir) / soname))
                {
                    return resolved;
                }
            }
            pos = end + 1;
        }
    }
    for(const char* sysDir : {"/usr/lib/x86_64-linux-gnu",
                              "/usr/lib/aarch64-linux-gnu",
                              "/usr/lib64",
                              "/usr/lib",
                              "/lib/x86_64-linux-gnu",
                              "/lib/aarch64-linux-gnu",
                              "/lib64",
                              "/lib"})
    {
        if(auto resolved = canonicalOf(fs::path(sysDir) / soname))
        {
            return resolved;
        }
    }
    return std::nullopt;
}

} // namespace

std::optional<FileStamp> stampOf(const fs::path& file)
{
    struct stat info
    {
    };
    if(::stat(file.c_str(), &info) != 0)
    {
        return std::nullopt;
    }
    FileStamp stamp;
    stamp.device = static_cast<uint64_t>(info.st_dev);
    stamp.inode = static_cast<uint64_t>(info.st_ino);
    stamp.size = static_cast<uint64_t>(info.st_size);
    stamp.modifiedNanoseconds = (static_cast<uint64_t>(info.st_mtim.tv_sec) * 1000000000ULL)
                                + static_cast<uint64_t>(info.st_mtim.tv_nsec);
    return stamp;
}

std::optional<FileStamp> mappedLibraryStamp(const fs::path& path, uintptr_t address)
{
    const auto stamp = stampOf(path);
    if(!stamp)
    {
        return std::nullopt;
    }
    // Compare kernel device/inode numbers, not the displayed path (which can be a symlink,
    // escaped, or suffixed with " (deleted)"). Missing procfs also disables persistence.
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while(std::getline(maps, line))
    {
        uintptr_t start = 0;
        uintptr_t end = 0;
        unsigned int deviceMajor = 0;
        unsigned int deviceMinor = 0;
        uint64_t inode = 0;
        if(std::sscanf(line.c_str(),
                       "%" SCNxPTR "-%" SCNxPTR " %*s %*s %x:%x %" SCNu64,
                       &start,
                       &end,
                       &deviceMajor,
                       &deviceMinor,
                       &inode)
               == 5
           && start <= address && address < end)
        {
            if(stamp->device == static_cast<uint64_t>(makedev(deviceMajor, deviceMinor))
               && stamp->inode == inode)
            {
                return stamp;
            }
            break;
        }
    }
    return std::nullopt;
}

std::optional<CompilerInputs>
    compilerFiles(const std::vector<std::filesystem::path>& loadedLibraries)
{
    try
    {
        const auto hip = findLoaded(loadedLibraries, "libamdhip64");
        if(!hip)
        {
            return std::nullopt;
        }
        std::vector<fs::path> candidateDirs;
        const auto addCandidateDir = [&candidateDirs](const fs::path& dir) {
            if(!dir.empty()
               && std::find(candidateDirs.begin(), candidateDirs.end(), dir) == candidateDirs.end())
            {
                candidateDirs.push_back(dir);
            }
        };
        if(const auto loadedHiprtc = findLoaded(loadedLibraries, "libhiprtc"))
        {
            addCandidateDir(loadedHiprtc->parent_path());
        }
        if(const auto loadedComgr = findLoaded(loadedLibraries, "libamd_comgr"))
        {
            addCandidateDir(loadedComgr->parent_path());
        }
        addCandidateDir(hip->parent_path());

        CompilerInputs inputs;
        constexpr std::array<std::pair<std::string_view, std::string_view>, 3> LIBRARIES
            = {{{"libamd_comgr", "amd_comgr"},
                {"libhiprtc", "hiprtc"},
                {"libhiprtc-builtins", "hiprtc-builtins"}}};
        for(const auto& [stem, logicalName] : LIBRARIES)
        {
            auto library = findLoaded(loadedLibraries, stem);
            for(const auto& dir : candidateDirs)
            {
                if(library)
                {
                    break;
                }
                library = findBeside(dir, stem);
            }
            if(!library)
            {
                return std::nullopt;
            }
            addCandidateDir(library->parent_path());
            inputs.libraries.push_back({std::string(logicalName), std::move(*library)});
        }

        // Include dynamically linked libLLVM / libclang-cpp only when declared in DT_NEEDED of
        // the resolved comgr or hiprtc binaries (distro builds), ignoring unrelated host LLVM DSOs.
        std::vector<CompilerLibrary> dynamicLlvm;
        for(size_t idx = 0; idx < 2 && idx < inputs.libraries.size(); ++idx)
        {
            const auto& ownerPath = inputs.libraries[idx].path;
            const auto dynInfo = elfDynamicInfo(ownerPath);
            if(!dynInfo)
            {
                return std::nullopt;
            }
            for(const auto& soname : dynInfo->needed)
            {
                auto logical = dynamicLlvmStem(soname);
                if(!logical)
                {
                    continue;
                }
                auto resolved = resolveNeededLibrary(
                    soname, ownerPath, dynInfo->runpaths, loadedLibraries, candidateDirs);
                if(!resolved)
                {
                    return std::nullopt;
                }
                const bool seen = std::any_of(
                    dynamicLlvm.begin(),
                    dynamicLlvm.end(),
                    [&resolved](const CompilerLibrary& lib) { return lib.path == *resolved; });
                if(!seen)
                {
                    dynamicLlvm.push_back({std::move(*logical), std::move(*resolved)});
                }
            }
        }
        std::sort(dynamicLlvm.begin(),
                  dynamicLlvm.end(),
                  [](const CompilerLibrary& lhs, const CompilerLibrary& rhs) {
                      return std::tie(lhs.logicalName, lhs.path)
                             < std::tie(rhs.logicalName, rhs.path);
                  });
        inputs.libraries.insert(inputs.libraries.end(),
                                std::make_move_iterator(dynamicLlvm.begin()),
                                std::make_move_iterator(dynamicLlvm.end()));

        // Search resolved toolchain directories (comgr, hiprtc, amdhip64) for device bitcode.
        std::optional<DeviceBitcode> chosenBitcode;
        for(const auto& lib : inputs.libraries)
        {
            addCandidateDir(lib.path.parent_path());
        }
        std::vector<fs::path> bitcodeSearchOrder;
        for(size_t idx = 0; idx < 2 && idx < inputs.libraries.size(); ++idx)
        {
            const auto dir = inputs.libraries[idx].path.parent_path();
            if(std::find(bitcodeSearchOrder.begin(), bitcodeSearchOrder.end(), dir)
               == bitcodeSearchOrder.end())
            {
                bitcodeSearchOrder.push_back(dir);
            }
        }
        for(const auto& dir : candidateDirs)
        {
            if(std::find(bitcodeSearchOrder.begin(), bitcodeSearchOrder.end(), dir)
               == bitcodeSearchOrder.end())
            {
                bitcodeSearchOrder.push_back(dir);
            }
        }
        for(const auto& dir : bitcodeSearchOrder)
        {
            auto bitcode = findDeviceBitcode(dir);
            if(!bitcode)
            {
                return std::nullopt;
            }
            if(!chosenBitcode || chosenBitcode->source == "none")
            {
                chosenBitcode = std::move(bitcode);
            }
            if(chosenBitcode && chosenBitcode->source != "none")
            {
                break;
            }
        }
        inputs.bitcode = chosenBitcode ? std::move(*chosenBitcode) : DeviceBitcode{};
        return inputs;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::optional<CompilerInputs> compilerFiles()
{
    try
    {
        const auto objects = loadedObjects();
        std::vector<fs::path> paths;
        paths.reserve(objects.size());
        for(const auto& object : objects)
        {
            paths.push_back(object.path);
        }
        auto inputs = compilerFiles(paths);
        if(!inputs)
        {
            return std::nullopt;
        }
        for(const auto& object : objects)
        {
            const auto name = object.path.filename().string();
            const bool runtime = isVersionedLibrary(name, "libamdhip64");
            const bool compiler = isVersionedLibrary(name, "libamd_comgr")
                                  || isVersionedLibrary(name, "libhiprtc")
                                  || isVersionedLibrary(name, "libhiprtc-builtins");
            if(!runtime && !compiler && !dynamicLlvmStem(name))
            {
                continue;
            }
            // Do not silently switch to a sibling DSO if the loaded path went missing.
            const auto path = canonicalOf(object.path);
            if(!path)
            {
                return std::nullopt;
            }
            const auto library
                = std::find_if(inputs->libraries.begin(),
                               inputs->libraries.end(),
                               [&](const auto& candidate) { return candidate.path == *path; });
            if(!runtime && library == inputs->libraries.end())
            {
                if(compiler)
                {
                    return std::nullopt;
                }
                continue; // Unrelated host LLVM.
            }
            const auto stamp = mappedLibraryStamp(*path, object.address);
            if(!stamp)
            {
                return std::nullopt;
            }
            if(library != inputs->libraries.end())
            {
                library->mappedStamp = stamp;
            }
        }
        return inputs;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

} // namespace hipdnn_backend::cache
