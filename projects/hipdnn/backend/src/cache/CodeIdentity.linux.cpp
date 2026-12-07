// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"

#include <algorithm>
#include <cctype>
#include <link.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>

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

std::optional<std::vector<fs::path>> compilerFiles()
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

        std::vector<fs::path> files;
        for(const std::string_view stem : {"libamd_comgr", "libhiprtc", "libhiprtc-builtins"})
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
            files.push_back(std::move(*library));
        }

        // Device-library bitcode, when installed beside the libraries. comgr also embeds its
        // own copy, which its digest already covers.
        std::vector<fs::path> bitcode;
        std::error_code error;
        const auto bitcodeDirectory = directory.parent_path() / "amdgcn" / "bitcode";
        for(fs::directory_iterator it(bitcodeDirectory, error), end; !error && it != end;
            it.increment(error))
        {
            if(it->path().extension() == ".bc")
            {
                bitcode.push_back(it->path());
            }
        }
        std::sort(bitcode.begin(), bitcode.end());
        files.insert(files.end(), bitcode.begin(), bitcode.end());
        return files;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

} // namespace hipdnn_backend::cache
