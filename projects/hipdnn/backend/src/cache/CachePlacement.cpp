// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"

#include <array>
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

std::string ownerSuffix(const std::filesystem::path& path)
{
    const auto owner = detail::describeOwner(path);
    return owner.empty() ? std::string() : " (owned by " + owner + ")";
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
};

/// Picks the per-user node-local L1 directory for a shared root (§9.2), or nothing.
std::optional<RelocatedRoot> selectRelocatedRoot(const PlacementInputs& inputs,
                                                 const FilesystemClassifier& classify,
                                                 std::vector<std::string>& warnings)
{
    std::vector<std::filesystem::path> candidates;
    if(!inputs.tmpDir.empty())
    {
        candidates.push_back(pathFromSetting(inputs.tmpDir) / detail::relocatedDirectoryName());
    }
    if(!inputs.xdgRuntimeDir.empty())
    {
        candidates.push_back(pathFromSetting(inputs.xdgRuntimeDir) / "hipdnn");
    }

    for(const auto& candidate : candidates)
    {
        // The relocated directory may never be a symlink: anyone can plant one in a shared /tmp.
        const auto trust = checkDirectoryTrust(candidate, false);
        if(trust == DirectoryTrust::FOREIGN)
        {
            warnings.push_back("node-local cache directory " + quoted(candidate)
                               + " belongs to another user" + ownerSuffix(candidate)
                               + "; not used");
            continue;
        }
        if(trust == DirectoryTrust::NOT_A_DIRECTORY)
        {
            warnings.push_back("node-local cache directory " + quoted(candidate)
                               + " is a symlink or not a directory" + ownerSuffix(candidate)
                               + "; not used");
            continue;
        }
        if(trust == DirectoryTrust::FAILED)
        {
            warnings.push_back("node-local cache directory " + quoted(candidate)
                               + " cannot be inspected; not used");
            continue;
        }

        const auto kind = classify(candidate);
        if(kind == FilesystemKind::SHARED)
        {
            warnings.push_back("node-local cache directory " + quoted(candidate)
                               + " is itself on a shared filesystem; persistent cache disabled");
            return std::nullopt;
        }
        return RelocatedRoot{candidate, kind};
    }

    warnings.push_back("no usable node-local directory for the persistent cache (cache root "
                       + quoted(inputs.configuredRoot)
                       + " is on a shared filesystem); persistent cache disabled");
    return std::nullopt;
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

const char* toString(DirectoryTrust trust)
{
    switch(trust)
    {
    case DirectoryTrust::PRIVATE:
        return "private";
    case DirectoryTrust::LOOSE:
        return "loose";
    case DirectoryTrust::FOREIGN:
        return "foreign";
    case DirectoryTrust::NOT_A_DIRECTORY:
        return "not a directory";
    case DirectoryTrust::MISSING:
        return "missing";
    case DirectoryTrust::FAILED:
        return "failed";
    default:
        return "unknown";
    }
}

namespace detail
{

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
        if(std::filesystem::exists(current, existsError))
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
    std::string lowered;
    lowered.reserve(value.size());
    for(const auto character : value)
    {
        lowered.push_back(character >= 'A' && character <= 'Z'
                              ? static_cast<char>(character - 'A' + 'a')
                              : character);
    }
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
        }
    }

    switch(checkDirectoryTrust(chosen, allowSymlink))
    {
    case DirectoryTrust::PRIVATE:
        break;
    case DirectoryTrust::MISSING:
        // Created with mode 0700 by ensurePrivateDirectory() on the first write.
        notes.emplace_back("created on first write");
        break;
    case DirectoryTrust::LOOSE:
        if(makeDirectoryPrivate(chosen, allowSymlink)
           && checkDirectoryTrust(chosen, allowSymlink) == DirectoryTrust::PRIVATE)
        {
            placement.warnings.push_back("cache directory " + quoted(chosen)
                                         + " was writable by group or others; mode reset to 0700");
        }
        else
        {
            placement.codeAllowed = false;
            placement.warnings.push_back(
                "cache directory " + quoted(chosen)
                + " is writable by group or others and its mode could not be reset to 0700; code "
                  "namespaces are memory-only");
            notes.emplace_back("code namespaces memory-only: directory writable by others");
        }
        break;
    case DirectoryTrust::FOREIGN:
        placement.warnings.push_back("cache directory " + quoted(chosen)
                                     + " belongs to another user" + ownerSuffix(chosen)
                                     + "; persistent cache disabled");
        return disable(quoted(chosen) + " belongs to another user");
    case DirectoryTrust::NOT_A_DIRECTORY:
        placement.warnings.push_back(
            "cache directory " + quoted(chosen)
            + (allowSymlink ? " is not a directory" : " is a symlink or not a directory")
            + "; persistent cache disabled");
        return disable(quoted(chosen) + " is not a usable directory");
    case DirectoryTrust::FAILED:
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
