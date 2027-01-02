// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"

#include "FileOps.hpp"
#include <array>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <system_error>
#include <utility>

namespace hipdnn_backend::cache
{

namespace
{

std::string quoted(const std::filesystem::path& path)
{
    return "'" + path.u8string() + "'";
}

/// Interprets a UTF-8 environment value as a path on every platform.
std::filesystem::path pathFromSetting(const std::string& value)
{
    return std::filesystem::u8path(value);
}

struct RelocatedRoot
{
    std::filesystem::path path;
    FilesystemKind kind;
    DirectoryState state = DirectoryState::MISSING;
};

/// Picks the per-user node-local L1 directory for a shared root (§9.2), or nothing.
std::optional<RelocatedRoot> selectRelocatedRoot(const PlacementInputs& inputs,
                                                 const FilesystemClassifier& classify,
                                                 std::vector<std::string>& warnings)
{
    if(inputs.tmpDir.empty())
    {
        warnings.push_back("no temp directory for the node-local cache (cache root "
                           + quoted(inputs.configuredRoot)
                           + " is on a shared filesystem); persistent cache disabled");
        return std::nullopt;
    }

    auto candidate = pathFromSetting(inputs.tmpDir) / detail::relocatedDirectoryName();
    // The relocated directory is never a symlink or junction, so it cannot point somewhere
    // unexpected, and it must be private: anyone can create it first in a shared temp directory
    // (§9.2, §9.3).
    const auto state = checkRelocatedDirectory(candidate);
    switch(state)
    {
    case DirectoryState::DIRECTORY:
    case DirectoryState::MISSING:
        break;
    case DirectoryState::NOT_A_DIRECTORY:
        warnings.push_back("node-local cache directory " + quoted(candidate)
                           + " is a symlink or not a directory; persistent cache disabled");
        return std::nullopt;
    case DirectoryState::NOT_PRIVATE:
        warnings.push_back("node-local cache directory " + quoted(candidate)
                           + " belongs to another user or is writable by group or others; "
                             "persistent cache disabled");
        return std::nullopt;
    case DirectoryState::FAILED:
    default:
        warnings.push_back("node-local cache directory " + quoted(candidate)
                           + " cannot be inspected; persistent cache disabled");
        return std::nullopt;
    }

    const auto kind = classify(candidate);
    if(kind == FilesystemKind::SHARED)
    {
        warnings.push_back("node-local cache directory " + quoted(candidate)
                           + " is itself on a shared filesystem; persistent cache disabled");
        return std::nullopt;
    }
    return RelocatedRoot{std::move(candidate), kind, state};
}

std::string joinNotes(const std::vector<std::string>& notes)
{
    std::string joined;
    for(const auto& note : notes)
    {
        joined += "; " + note;
    }
    return joined;
}

} // namespace

const char* toString(FilesystemKind kind)
{
    switch(kind)
    {
    case FilesystemKind::LOCAL:
        return "local";
    case FilesystemKind::RAM:
        return "ram";
    case FilesystemKind::SHARED:
        return "shared";
    default:
        return "unknown";
    }
}

const char* toString(DirectoryState state)
{
    switch(state)
    {
    case DirectoryState::DIRECTORY:
        return "directory";
    case DirectoryState::MISSING:
        return "missing";
    case DirectoryState::NOT_A_DIRECTORY:
        return "not a directory";
    case DirectoryState::NOT_PRIVATE:
        return "not private";
    case DirectoryState::FAILED:
        return "failed";
    default:
        return "unknown";
    }
}

DirectoryState checkDirectory(const std::filesystem::path& path, bool allowSymlink)
{
    const auto leaf = detail::leafOf(path);
    const auto fsLeaf = file_ops::filesystemPath(leaf);
    std::error_code error;
    const auto status = allowSymlink ? std::filesystem::status(fsLeaf, error)
                                     : std::filesystem::symlink_status(fsLeaf, error);
    switch(status.type())
    {
    case std::filesystem::file_type::directory:
        return DirectoryState::DIRECTORY;
    case std::filesystem::file_type::not_found:
        return DirectoryState::MISSING;
    case std::filesystem::file_type::none:
        return DirectoryState::FAILED;
    default:
        // Symlinks (when not allowed), junctions, regular files and everything else.
        return error ? DirectoryState::FAILED : DirectoryState::NOT_A_DIRECTORY;
    }
}

DirectoryState createCacheDirectory(const std::filesystem::path& path, bool allowSymlink)
{
    const auto leaf = detail::leafOf(path);
    const auto parent = leaf.parent_path();
    std::error_code ignored;
    if(!parent.empty())
    {
        // A failure here shows up as the leaf's state below.
        std::filesystem::create_directories(file_ops::filesystemPath(parent), ignored);
    }
    const auto fsLeaf = file_ops::filesystemPath(leaf);
    // An existing leaf, and every other failure, are judged by the check that follows.
    if(std::filesystem::create_directory(fsLeaf, ignored))
    {
#if !defined(_WIN32)
        // Only a directory this call created; on Windows TEMP and the profile are per user.
        std::filesystem::permissions(fsLeaf,
                                     std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace,
                                     ignored);
#endif
    }
    return checkDirectory(leaf, allowSymlink);
}

namespace detail
{

std::filesystem::path leafOf(const std::filesystem::path& path)
{
    auto current = path;
    while(!current.empty() && (!current.has_filename() || current.filename() == "."))
    {
        auto parent = current.parent_path();
        if(parent == current)
        {
            break;
        }
        if(parent.empty())
        {
            std::error_code ec;
            auto abs = std::filesystem::absolute(current, ec);
            if(ec || abs == current)
            {
                break;
            }
            current = std::move(abs);
        }
        else
        {
            current = std::move(parent);
        }
    }
    return current;
}

std::filesystem::path nearestExistingAncestor(const std::filesystem::path& path)
{
    std::error_code error;
    auto current = path.empty() ? std::filesystem::current_path(error)
                                : std::filesystem::absolute(path, error);
    if(error)
    {
        current = path;
    }

    while(true)
    {
        std::error_code existsError;
        if(std::filesystem::exists(file_ops::filesystemPath(current), existsError))
        {
            return current;
        }
        auto parent = current.parent_path();
        if(parent.empty() || parent == current)
        {
            return current;
        }
        current = std::move(parent);
    }
}

bool isTruthy(const std::string& value)
{
    const auto lowered
        = hipdnn_data_sdk::utilities::toLower(hipdnn_data_sdk::utilities::trim(value));
    static constexpr std::array<const char*, 6> TRUTHY
        = {"1", "true", "on", "yes", "enable", "enabled"};
    for(const auto* candidate : TRUTHY)
    {
        if(lowered == candidate)
        {
            return true;
        }
    }
    return false;
}

} // namespace detail

Placement resolvePlacement(const PlacementInputs& inputs)
{
    return resolvePlacement(inputs, classifyFilesystem);
}

Placement resolvePlacement(const PlacementInputs& inputs, const FilesystemClassifier& classify)
{
    Placement placement;
    std::vector<std::string> notes;
    if(inputs.secureExecution)
    {
        placement.codeAllowed = false;
        notes.emplace_back("code namespaces memory-only under secure execution");
    }

    const auto disable = [&](const std::string& reason) {
        placement.l1Root.reset();
        placement.relocated = false;
        placement.relocatedFrom.reset();
        placement.summary
            = "persistent cache disabled (" + reason + "); memory only" + joinNotes(notes);
        return placement;
    };

    if(inputs.configuredRoot.empty())
    {
        return disable("no cache root");
    }

    auto chosen = inputs.configuredRoot;
    auto allowSymlink = inputs.explicitRoot;
    auto kind = classify(chosen);

    if(kind == FilesystemKind::SHARED)
    {
        if(inputs.keepSharedL1)
        {
            placement.warnings.push_back(
                "cache root " + quoted(chosen)
                + " is on a shared filesystem and is kept as L1 (HIPDNN_CACHE_SHARED_L1); merges "
                  "are not atomic and nothing bounds the metadata load on the filesystem");
            notes.emplace_back("shared root kept as L1");
        }
        else
        {
            auto relocatedRoot = selectRelocatedRoot(inputs, classify, placement.warnings);
            if(!relocatedRoot)
            {
                return disable("cache root " + quoted(inputs.configuredRoot)
                               + " is on a shared filesystem and no node-local directory is "
                                 "usable");
            }
            placement.warnings.push_back(
                "cache root " + quoted(inputs.configuredRoot)
                + " is on a shared filesystem; L1 relocated to node-local "
                + quoted(relocatedRoot->path)
                + " (set HIPDNN_CACHE_SHARED_L1=1 to keep L1 on the shared root)");
            placement.relocated = true;
            placement.relocatedFrom = inputs.configuredRoot;
            notes.push_back("relocated from " + quoted(inputs.configuredRoot));
            chosen = std::move(relocatedRoot->path);
            kind = relocatedRoot->kind;
            allowSymlink = false;
            if(relocatedRoot->state == DirectoryState::MISSING)
            {
                notes.emplace_back("created on first write");
            }
            placement.summary = "L1 at " + quoted(chosen) + " (" + toString(kind) + " filesystem)"
                                + joinNotes(notes);
            placement.l1Root = std::move(chosen);
            placement.l1Kind = kind;
            return placement;
        }
    }

    switch(checkDirectory(chosen, allowSymlink))
    {
    case DirectoryState::DIRECTORY:
        break;
    case DirectoryState::MISSING:
        // Created by createCacheDirectory() on the first write.
        notes.emplace_back("created on first write");
        break;
    case DirectoryState::NOT_A_DIRECTORY:
        placement.warnings.push_back(
            "cache directory " + quoted(chosen)
            + (allowSymlink ? " is not a directory" : " is a symlink or not a directory")
            + "; persistent cache disabled");
        return disable(quoted(chosen) + " is not a usable directory");
    case DirectoryState::FAILED:
    default:
        placement.warnings.push_back("cache directory " + quoted(chosen)
                                     + " cannot be inspected; persistent cache disabled");
        return disable(quoted(chosen) + " cannot be inspected");
    }

    placement.summary
        = "L1 at " + quoted(chosen) + " (" + toString(kind) + " filesystem)" + joinNotes(notes);
    placement.l1Root = std::move(chosen);
    placement.l1Kind = kind;
    return placement;
}

} // namespace hipdnn_backend::cache
