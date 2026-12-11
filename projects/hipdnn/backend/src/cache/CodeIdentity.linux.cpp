// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <iterator>
#include <link.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <tuple>
#include <utility>

namespace hipdnn_backend::cache
{

namespace
{

namespace fs = std::filesystem;

/// The path of every shared object loaded in this process.
std::vector<fs::path> loadedObjects()
{
    std::vector<fs::path> objects;
    dl_iterate_phdr(
        [](dl_phdr_info* info, size_t /*size*/, void* data) {
            if(info->dlpi_name != nullptr && info->dlpi_name[0] != '\0')
            {
                static_cast<std::vector<fs::path>*>(data)->emplace_back(info->dlpi_name);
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
    stamp.modifiedNanoseconds = static_cast<int64_t>(info.st_mtim.tv_sec) * 1000000000
                                + static_cast<int64_t>(info.st_mtim.tv_nsec);
    return stamp;
}

std::optional<CompilerInputs> compilerFiles()
{
    try
    {
        const auto objects = loadedObjects();
        const auto hip = findLoaded(objects, "libamdhip64");
        if(!hip)
        {
            return std::nullopt;
        }
        const auto directory = hip->parent_path();

        CompilerInputs inputs;
        constexpr std::array<std::pair<std::string_view, std::string_view>, 3> LIBRARIES
            = {{{"libamd_comgr", "amd_comgr"},
                {"libhiprtc", "hiprtc"},
                {"libhiprtc-builtins", "hiprtc-builtins"}}};
        for(const auto& [stem, logicalName] : LIBRARIES)
        {
            auto library = findLoaded(objects, stem);
            if(!library)
            {
                library = findBeside(directory, stem);
            }
            if(!library)
            {
                return std::nullopt;
            }
            inputs.libraries.push_back({std::string(logicalName), std::move(*library)});
        }
        // Include dynamically linked libLLVM / libclang-cpp when loaded (distro builds).
        std::vector<CompilerLibrary> dynamicLlvm;
        for(const auto& object : objects)
        {
            if(auto logical = dynamicLlvmStem(object.filename().string()))
            {
                auto resolved = canonicalOf(object);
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

        // Device-library bitcode, when installed; comgr also embeds its own copy, which its
        // identity already covers (RFC 0026 §7.1).
        auto bitcode = findDeviceBitcode(directory);
        if(!bitcode)
        {
            return std::nullopt;
        }
        inputs.bitcode = std::move(*bitcode);
        return inputs;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

} // namespace hipdnn_backend::cache
